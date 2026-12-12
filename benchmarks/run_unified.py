#!/usr/bin/env python3
"""Legacy unified command, including the unchanged native checkpoint-suite bridge."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

if __name__ == '__main__' and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apps.benchmark.run_unified import DEFAULT_PROMPTS, ROOT, _parse_seeds, main, print_progress
from mini_llm.model_sources import ModelSpec
from mini_llm_eval import generation
from mini_llm_eval.generation import (FORMAT_VERSION, _rows, _summary, atomic_json,
                                     checkpoint_identity, output_lock, prompts_from_file)


def _run(**options):
    return generation._run(**options, on_progress=print_progress)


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


if __name__ == '__main__':
    raise SystemExit(main())
