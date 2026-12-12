"""Run unified generation benchmarks for native, pretrained, or remote models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mini_llm.model_sources import ModelCatalog, ModelSpec
from mini_llm_eval import generation
from mini_llm_eval.generation import (
    FORMAT_VERSION, atomic_json, checkpoint_identity, output_lock, plan_generation, run_generation,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPTS = ROOT / 'benchmarks' / 'generation_prompts_v1.json'
if not DEFAULT_PROMPTS.is_file():
    DEFAULT_PROMPTS = Path(generation.__file__).with_name('generation_prompts_v1.json')


def _parse_seeds(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(s.strip()) for s in value.split(','))
    except ValueError as exc:
        raise ValueError('Seeds must be comma-separated integers') from exc
    if not result or len(result) != len(set(result)):
        raise ValueError('Seeds must be nonempty and unique')
    return result


def print_progress(row: dict, completed: int, expected: int) -> None:
    sample = row['sample']
    print(f'[{completed}/{expected}] {row["prompt_id"]} seed={row["seed"]} '
          f'wall={sample["wall_s"]:.3f}s count={sample["completion_tokens"]}', flush=True)


def run_legacy_suite(*, spec: ModelSpec, suite: Path, output_dir: Path,
                     benchmark_ids: tuple[str, ...] | None = None,
                     runtime_profile: str | None = None, dry_run: bool = False) -> dict:
    """Compatibility bridge to existing live suites without rewriting scorers.

    Existing WikiText, coding, retrieval, and other live-suite task semantics
    remain owned by LiveBenchmarkScheduler. Output files keep their historical
    schema; this only supplies a searchable index and common entrypoint.
    """
    if spec.resolved_format() != 'native':
        raise ValueError('Existing live checkpoint suites require a native checkpoint with weights and tokenizer')
    if spec.execution_policy != 'auto':
        raise ValueError('Legacy suite does not implement --execution-policy; use --runtime-profile or the native benchmark CLI')
    if not suite.is_file():
        raise FileNotFoundError(suite)
    config = json.loads(suite.read_text(encoding='utf-8'))
    jobs = config.get('benchmarks')
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('Legacy benchmark suite requires a benchmarks array')
    if benchmark_ids is not None:
        available = {row['id'] for row in jobs}
        if set(benchmark_ids) - available:
            raise ValueError(f'Unknown legacy benchmark IDs: {sorted(set(benchmark_ids)-available)}')
    identity = checkpoint_identity(spec)
    record = {'schema': FORMAT_VERSION, 'mode': 'existing-live-suite',
              'checkpoint': identity, 'suite_file': str(suite.resolve()),
              'suite_sha256': hashlib.sha256(suite.read_bytes()).hexdigest(),
              'selected_benchmarks': list(benchmark_ids) if benchmark_ids else None,
              'runtime_profile': runtime_profile,
              'note': 'Legacy evaluation output retains its native formats and scoring implementations.'}
    if dry_run:
        return record
    from benchmarks.run_checkpoint_suite import run_checkpoints
    events = run_checkpoints(checkpoints=[spec.path], suite_path=suite,
                             selected=benchmark_ids, output_root=output_dir,
                             runtime_profile=runtime_profile)
    record['events'] = len(events)
    record['completed_events'] = sum(e.get('status') == 'complete' for e in events)
    record['all_reported_events_complete'] = bool(events) and record['completed_events'] == len(events)
    atomic_json(output_dir / 'unified_legacy_index.json', record)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--registry', type=Path, help='Registry containing native, pretrained and remote models')
    group.add_argument('--checkpoint', type=Path, help='Direct native checkpoint path')
    parser.add_argument('--model', help='Registry model id (required with --registry)')
    parser.add_argument('--execution-policy', choices=('auto', 'reference', 'balanced', 'fast', 'strict-fast'))
    parser.add_argument('--prompts', type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument('--legacy-suite', type=Path, help='Run existing LiveBenchmarkScheduler suite (native only)')
    parser.add_argument('--benchmark-ids', help='Comma-separated existing live benchmark IDs')
    parser.add_argument('--runtime-profile', help='Legacy suite runtime profile (existing scheduler only)')
    parser.add_argument('--prompt-ids', help='Comma-separated list of prompt IDs')
    parser.add_argument('--seeds', default='42')
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--remote-mode', choices=('completion', 'chat'), default='completion',
                        help='Text completions preserve raw continuation prompts; chat alters prompt format')
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--top-p', type=float, default=1.0)
    parser.add_argument('--top-k', type=int)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.registry:
        if not args.model:
            parser.error('--model is required with --registry')
        spec = ModelCatalog.from_manifest(args.registry).get(args.model)
        if args.execution_policy:
            from dataclasses import replace
            spec = replace(spec, execution_policy=args.execution_policy)
    else:
        if args.model:
            parser.error('--model requires --registry')
        spec = ModelSpec(id=args.checkpoint.name, path=args.checkpoint.resolve(),
                         format='native', execution_policy=args.execution_policy or 'auto')
    if args.legacy_suite:
        if args.prompt_ids:
            parser.error('--prompt-ids is only valid with generation prompts')
        if args.resume:
            parser.error('--resume applies to generation JSONL only; live suite handles its own outputs')
        if args.registry and spec.resolved_format() != 'native':
            parser.error('--legacy-suite only supports native models')
        if args.dry_run:
            record = run_legacy_suite(spec=spec, suite=args.legacy_suite.resolve(),
                                      output_dir=args.output_dir.resolve(),
                                      benchmark_ids=tuple(args.benchmark_ids.split(',')) if args.benchmark_ids else None,
                                      runtime_profile=args.runtime_profile, dry_run=True)
        else:
            with output_lock(args.output_dir.resolve()):
                record = run_legacy_suite(spec=spec, suite=args.legacy_suite.resolve(),
                                          output_dir=args.output_dir.resolve(),
                                          benchmark_ids=tuple(args.benchmark_ids.split(',')) if args.benchmark_ids else None,
                                          runtime_profile=args.runtime_profile, dry_run=False)
        print(json.dumps(record, indent=2))
        return 0 if args.dry_run or record['all_reported_events_complete'] else 1
    if args.benchmark_ids or args.runtime_profile:
        parser.error('--benchmark-ids and --runtime-profile require --legacy-suite')
    selected = set(args.prompt_ids.split(',')) if args.prompt_ids else None
    plan = plan_generation(model_spec=spec, prompts_path=args.prompts.resolve(),
                   output_dir=args.output_dir.resolve(), prompt_ids=selected,
                   seeds=_parse_seeds(args.seeds), tokens=args.tokens,
                   temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                   remote_mode=args.remote_mode)
    if args.dry_run:
        summary = {'expected': plan.expected, 'settings': plan.settings}
    else:
        summary = run_generation(plan, resume=args.resume, on_progress=print_progress)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
