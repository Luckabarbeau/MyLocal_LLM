"""Plan, execute, and read unified generation runs without a CLI dependency."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from typing import Callable

from mini_llm.evaluation import EvaluationEngine
from mini_llm.model_sources import ModelSpec

from .metrics.generation_metrics import repetition_metrics


FORMAT_VERSION = '0103G-unified-v1'


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                               allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def prompts_from_file(path: Path, selected: set[str] | None = None) -> tuple[dict, ...]:
    data = json.loads(path.read_text(encoding='utf-8'))
    prompts = data.get('prompts') if isinstance(data, dict) else None
    if not isinstance(prompts, list) or not prompts:
        raise ValueError('Prompt suite must contain a nonempty prompts array')
    seen = set()
    chosen = []
    for record in prompts:
        if not isinstance(record, dict) or any(not isinstance(record.get(k), str) or not record[k]
                                                for k in ('id', 'prompt', 'domain')):
            raise ValueError('Each prompt needs nonempty id, prompt, and domain')
        if record['id'] in seen:
            raise ValueError(f'Duplicate prompt ID: {record["id"]}')
        seen.add(record['id'])
        if selected is None or record['id'] in selected:
            chosen.append(record)
    if selected is not None and (selected - seen):
        raise ValueError(f'Unknown prompt IDs: {sorted(selected - seen)}')
    if not chosen:
        raise ValueError('No prompts selected')
    return tuple(chosen)


def checkpoint_identity(spec: ModelSpec) -> dict:
    """Record source identity, without claiming cryptographic weight integrity.

    The saved file metadata detects ordinary mutations across --resume. It is
    NOT an independent hash of model tensor contents. Snapshot SHA256 manifest
    can be independently checked with verify_checkpoint_0103b.py.
    """
    descriptor = {'model_id': spec.id, 'format': spec.resolved_format(),
                  'execution_policy': spec.execution_policy,
                  'context_length': spec.context_length}
    if spec.resolved_format() == 'remote':
        descriptor['provider_endpoint'] = spec.api_url
        descriptor['provider_model'] = spec.remote_model
        descriptor['identity_strength'] = 'provider_alias_only; upstream weights may change'
    else:
        path = spec.path.resolve()
        descriptor['path'] = str(path)
        if not path.exists():
            raise FileNotFoundError(path)
        files = [path] if path.is_file() else sorted(p for p in path.rglob('*') if p.is_file())
        # No model tensor loads / hashing multi-gigabyte checkpoints.
        stats = []
        for file in files:
            if file.is_symlink():
                continue
            s = file.stat()
            stats.append((str(file.relative_to(path) if path.is_dir() else file.name),
                          s.st_size, s.st_mtime_ns))
        descriptor['source_files_metadata_sha256'] = hashlib.sha256(
            json.dumps(stats, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        descriptor['identity_strength'] = 'file_size_mtime_not_content_hash'
        state = path / 'training_state.json' if path.is_dir() else None
        if state and state.is_file():
            try:
                value = json.loads(state.read_text(encoding='utf-8'))
                descriptor['optimizer_step'] = value.get('step')
                descriptor['supervised_tokens'] = value.get('supervised_tokens_total')
            except (ValueError, OSError):
                descriptor['training_state_readable'] = False
    return descriptor


def _rows(path: Path, valid: set[tuple[str, int]]) -> list[dict]:
    result = []
    seen = set()
    if not path.exists():
        return result
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            row = json.loads(line)  # reject torn writes; never silently skip
            key = (row['prompt_id'], row['seed'])
            if key in seen or key not in valid:
                raise ValueError('Duplicate/unexpected results in resume file')
            seen.add(key)
            result.append(row)
    return result


def _summary(rows: list[dict], expected: int) -> dict:
    grouped = {}
    for row in rows:
        name = row['domain']
        grouped.setdefault(name, []).append(row)
    groups = {}
    for name, items in sorted(grouped.items()):
        rates = [r['performance']['end_to_end_tokens_per_s'] for r in items
                 if r['performance']['end_to_end_tokens_per_s'] is not None]
        groups[name] = {'samples': len(items),
                        'mean_end_to_end_tokens_per_s': statistics.mean(rates) if rates else None,
                        'note': 'E2E includes prompt, sampling, decoding and remote network when applicable.'}
    return {'schema': FORMAT_VERSION, 'completed': len(rows), 'expected': expected,
            'complete': len(rows) == expected, 'domains': groups}


@dataclass(frozen=True)
class GenerationPlan:
    model_spec: ModelSpec
    prompts: tuple[dict, ...]
    output_dir: Path
    settings: dict

    @property
    def expected(self) -> int:
        return len(self.prompts) * len(self.settings['seeds'])


def plan_generation(*, model_spec: ModelSpec, prompts_path: Path, output_dir: Path,
                    prompt_ids: set[str] | None = None, seeds: tuple[int, ...] = (42,),
                    tokens: int = 128, temperature: float = 0.0,
                    top_k: int | None = None, top_p: float = 1.0,
                    remote_mode: str = 'completion') -> GenerationPlan:
    """Resolve inputs without loading a model or creating output files."""
    if tokens <= 0 or temperature < 0 or not math.isfinite(temperature):
        raise ValueError('tokens must be positive; temperature must be finite and nonnegative')
    if not 0 < top_p <= 1 or not math.isfinite(top_p):
        raise ValueError('top_p must be finite in (0,1]')
    if top_k is not None and top_k < 1:
        raise ValueError('top_k must be positive')
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Seeds must be nonempty and unique')
    if remote_mode not in {'completion', 'chat'}:
        raise ValueError('remote_mode must be chat or completion')
    if model_spec.path is not None:
        model_spec = replace(model_spec, path=model_spec.path.resolve())
    prompts_path = prompts_path.resolve()
    prompts = prompts_from_file(prompts_path, prompt_ids)
    if model_spec.resolved_format() == 'remote' and top_k is not None:
        raise ValueError('Remote providers do not share a guaranteed top-k API')
    if model_spec.resolved_format() == 'remote' and model_spec.execution_policy == 'strict-fast':
        raise ValueError('Strict GPU-fast execution cannot be verified for a remote provider')
    suite_hash = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    settings = {'model': checkpoint_identity(model_spec), 'suite_file': str(prompts_path.resolve()),
                'suite_sha256': suite_hash, 'prompt_ids': [p['id'] for p in prompts],
                'seeds': list(seeds), 'max_new_tokens': tokens,
                'sampling': {'temperature': temperature, 'top_p': top_p, 'top_k': top_k},
                'backend_env': os.environ.get('MINI_LLM_BACKEND', 'numpy'),
                'remote_request_style': remote_mode if model_spec.resolved_format() == 'remote' else None,
                'note': 'CPU/GPU backend is process-global until runtime isolation is implemented.'}
    return GenerationPlan(model_spec, prompts, output_dir.resolve(), settings)


def _execute(plan: GenerationPlan, *, resume: bool,
             on_progress: Callable[[dict, int, int], None] | None) -> dict:
    model_spec, prompts, output_dir, settings = (plan.model_spec, plan.prompts,
                                                  plan.output_dir, plan.settings)
    count = plan.expected
    seeds, tokens = settings['seeds'], settings['max_new_tokens']
    sampling = settings['sampling']
    temperature, top_p, top_k = sampling['temperature'], sampling['top_p'], sampling['top_k']
    remote_mode = settings['remote_request_style'] or 'completion'
    manifest = output_dir / 'manifest.json'
    results = output_dir / 'results.jsonl'
    if resume:
        if not manifest.exists():
            raise ValueError('--resume requires a previous manifest')
        prior = json.loads(manifest.read_text(encoding='utf-8'))
        if prior.get('schema') != FORMAT_VERSION or prior.get('settings') != settings:
            raise ValueError('Resume settings or model source metadata changed; refuse to mix results')
    elif manifest.exists() or results.exists():
        raise FileExistsError('Output exists; choose a new output directory or use --resume')
    valid = {(p['id'], seed) for p in prompts for seed in seeds}
    existing = _rows(results, valid) if resume else []
    completed = {(r['prompt_id'], r['seed']) for r in existing}
    if len(existing) == count:
        summary = _summary(existing, count)
        atomic_json(output_dir / 'summary.json', summary)
        return summary

    # Load model only after validating resume compatibility / output paths.
    if checkpoint_identity(model_spec) != settings['model']:
        raise ValueError('Model source changed after planning; create a new plan')
    from mini_llm.serving_models import load_model
    engine = EvaluationEngine(load_model(model_spec), model_id=model_spec.id,
                              strict_fast=model_spec.execution_policy == 'strict-fast',
                              remote_mode=remote_mode)
    if not resume:
        atomic_json(manifest, {'schema': FORMAT_VERSION,
                               'created_utc': datetime.now(timezone.utc).isoformat(),
                               'settings': settings,
                               'metric_conventions': {
                                   'end_to_end_tokens_per_s': 'local count or provider-reported count divided by wall time; not GPU decode throughput',
                                   'prefill_s': 'available for local engine only',
                                   'token_repetition': 'local token IDs only; never inferred from remote text',
                                   'gpu_acceleration': 'only validated when execution report confirms it',
                               }})
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(existing)
    with results.open('a', encoding='utf-8', buffering=1) as fh:
        for prompt in prompts:
            for seed in seeds:
                if (prompt['id'], seed) in completed:
                    continue
                sample = engine.generate(prompt['prompt'], max_new_tokens=tokens,
                                         temperature=temperature, top_k=top_k,
                                         top_p=top_p, seed=seed)
                repetition = repetition_metrics(list(sample.token_ids)) if sample.token_ids is not None else None
                rate = (sample.completion_tokens / sample.wall_s if sample.completion_tokens is not None
                        and sample.wall_s > 0 else None)
                row = {'schema': FORMAT_VERSION, 'prompt_id': prompt['id'], 'domain': prompt['domain'],
                       'seed': seed, 'text': sample.text, 'sample': sample.to_dict(),
                       'quality': {'token_repetition': repetition},
                       'performance': {'end_to_end_wall_s': sample.wall_s,
                                       'end_to_end_tokens_per_s': rate,
                                       'prefill_s': sample.prefill_s,
                                       'decode_s': sample.decode_s,
                                       'decode_tokens_per_s': (sample.completion_tokens / sample.decode_s
                                         if sample.decode_s and sample.completion_tokens is not None else None)}}
                fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                fh.flush()
                os.fsync(fh.fileno())
                rows.append(row)
                if on_progress is not None:
                    on_progress(row, len(rows), count)
    summary = _summary(rows, count)
    atomic_json(output_dir / 'summary.json', summary)
    return summary


@contextmanager
def output_lock(directory: Path):
    """Prevent two local benchmark agents from interleaving JSONL writes.

    Linux/POSIX lock releases automatically on process termination. The lock
    file can remain on disk and does not indicate an active lock by itself.
    """
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / '.benchmark.lock'
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Benchmark output is already in use: {directory}') from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_generation(plan: GenerationPlan, *, resume: bool = False,
                   on_progress: Callable[[dict, int, int], None] | None = None) -> dict:
    """Execute under the writer lock; notify after each durable result row."""
    if os.environ.get('MINI_LLM_BACKEND', 'numpy') != plan.settings['backend_env']:
        raise ValueError('Backend changed after planning; create a new plan')
    with output_lock(plan.output_dir):
        return _execute(plan, resume=resume, on_progress=on_progress)


def read_generation(output_dir: Path) -> dict:
    """Read a completed or stopped run without loading its model or writing files."""
    manifest = json.loads((output_dir / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != FORMAT_VERSION:
        raise ValueError('Unsupported unified generation manifest schema')
    settings = manifest['settings']
    valid = {(prompt, seed) for prompt in settings['prompt_ids'] for seed in settings['seeds']}
    rows = _rows(output_dir / 'results.jsonl', valid)
    return {'manifest': manifest, 'results': rows, 'summary': _summary(rows, len(valid))}


def _run(*, resume: bool, dry_run: bool, on_progress=None, **options) -> dict:
    """Compatibility entry point for the original in-process generation runner."""
    plan = plan_generation(**options)
    if dry_run:
        return {'expected': plan.expected, 'settings': plan.settings}
    return _execute(plan, resume=resume, on_progress=on_progress)
