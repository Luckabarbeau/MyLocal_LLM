"""Bounded, read-only trained Model B acceptance via the real live scheduler.

No trainer/config changes. Owns only this runner and a unique output directory.
External historical production archive integration remains unverified.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import threading
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

from .native_validation import (DEFAULT_CHECKPOINT, RESULTS, ROOT, atomic_json,
    checkpoint_hashes, deadline, gradients_fingerprint, execution_record)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for raw in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(raw)
    return h.hexdigest()


def historical_inventory():
    """Metadata and actual file sizes only; never load/download historical weights."""
    result = []
    for path in sorted((ROOT / 'checkpoints').iterdir()):
        entry = {'path': str(path.relative_to(ROOT)), 'kind': 'directory' if path.is_dir() else 'file'}
        try:
            if path.is_dir():
                for name in ('training_state.json', 'config.json'):
                    metadata = path / name
                    if metadata.is_file():
                        entry[name] = json.loads(metadata.read_text())
                weights = [p for p in path.rglob('*') if p.is_file() and
                           (p.suffix in ('.npy', '.npz', '.safetensors') or p.name.endswith('.index.json'))
                           and not any(s in p.name.lower() for s in ('optimizer', 'optim_', 'rng'))]
                entry['weight_files'] = [{'path': str(p.relative_to(path)), 'bytes': p.stat().st_size} for p in weights]
                entry['real_weight_files_present'] = bool(weights)
                entry['weight_bytes'] = sum(p.stat().st_size for p in weights)
            elif path.suffix == '.zip':
                with ZipFile(path) as z:
                    members = z.infolist()
                    entry['weight_members'] = [{'path': i.filename, 'bytes': i.file_size} for i in members
                        if i.filename.endswith(('.npy', '.npz', '.safetensors')) and
                        not any(s in i.filename.lower() for s in ('optimizer', 'optim_', 'rng'))]
                    entry['real_weight_files_present'] = bool(entry['weight_members'])
                    entry['weight_bytes'] = sum(i['bytes'] for i in entry['weight_members'])
                    entry['metadata'] = {i.filename: json.loads(z.read(i)) for i in members
                        if Path(i.filename).name in ('config.json', 'training_state.json') and i.file_size < 2_000_000}
            else:
                entry['bytes'] = path.stat().st_size
        except (OSError, ValueError) as exc:
            entry['inspection_error'] = f'{type(exc).__name__}: {exc}'
        result.append(entry)
    return {'scope': 'all immediate checkpoint directories and ZIPs, metadata and weight-file inventory only; no weights loaded',
            'entries': result}


class Resources:
    def __init__(self, cp):
        self.cp = cp
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.peaks = Counter()
        self.samples = 0

    def rss(self, pid):
        total = 0
        try:
            for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    total = int(line.split()[1]) * 1024
            for child in Path(f'/proc/{pid}/task/{pid}/children').read_text().split():
                total += self.rss(int(child))
        except (OSError, ValueError):
            pass
        return total

    def sample(self):
        with self.cp.cuda.Device(0):
            while not self.done.is_set():
                free, total = self.cp.cuda.runtime.memGetInfo()
                values = {'gpu_device_used_bytes': total - free,
                          'cupy_reserved_bytes': self.cp.get_default_memory_pool().total_bytes(),
                          'cupy_used_bytes': self.cp.get_default_memory_pool().used_bytes(),
                          'cpu_process_tree_rss_bytes': self.rss(os.getpid())}
                for key, value in values.items():
                    self.peaks[key] = max(self.peaks[key], int(value))
                self.samples += 1
                self.done.wait(0.05)

    def start(self):
        self.thread.start()

    def finish(self):
        self.done.set(); self.thread.join(timeout=3)
        own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
        return {'sampled_peaks': dict(self.peaks), 'samples': self.samples, 'period_seconds': 0.05,
                'cpu_self_user_seconds': own.ru_utime, 'cpu_self_system_seconds': own.ru_stime,
                'cpu_children_user_seconds': children.ru_utime, 'cpu_children_system_seconds': children.ru_stime,
                'cpu_self_maxrss_bytes': own.ru_maxrss * 1024,
                'note': 'sampled peaks, not exact allocator high-water marks; device usage includes context/other processes'}


@contextmanager
def phase(report, name, out):
    started = time.perf_counter()
    try:
        yield
    finally:
        report.setdefault('phase_seconds', {})[name] = time.perf_counter() - started
        atomic_json(out / 'acceptance.json', report)


def describe_events(events):
    from .statistics import MODES
    result = []
    for event in events:
        data = event['results']
        modes = {}
        for mode in data['protocol']['modes']:
            rows = [c[MODES[mode]] for c in data['cases'] if MODES[mode] in c]
            modes[mode] = {'count': len(rows), 'summary': data['summary']['modes'][mode]}
            if mode in 'BDEF':
                modes[mode].update(stop_counts=dict(Counter(r['stop_reason'] for r in rows)),
                    verification_status_counts=dict(Counter(r['verification']['status'] for r in rows)),
                    examples=[{'case_id': c['id'], 'category': c['category'], 'difficulty': c['difficulty'],
                               'expected': c['expected'], 'raw_text': c[MODES[mode]]['raw_text'],
                               'stop_reason': c[MODES[mode]]['stop_reason'], 'verification': c[MODES[mode]]['verification']}
                              for c in data['cases'] if MODES[mode] in c][:3])
        result.append({'benchmark_id': event['benchmark_id'], 'count': data['count'], 'modes': modes,
                       'elapsed_seconds': event['elapsed_seconds'], 'overall': data['summary']['overall']})
    return result


def archive_checks(out, event_root, required):
    from .archive import create_archive, validate_archive, validate_event_directory
    for item in required:
        validate_event_directory(event_root / item['path'])
    archive = out / 'fast_acceptance.zip'
    manifest = create_archive(event_root, archive, required_events=required)
    validate_archive(archive, required_events=required)
    omitted = next(name for name in manifest['sha256'] if name.endswith('/generated.json'))
    damaged = out / 'intentional_omission_test.zip'
    with ZipFile(archive) as source, ZipFile(damaged, 'w', compression=ZIP_DEFLATED) as target:
        for info in source.infolist():
            if info.filename != omitted:
                target.writestr(info, source.read(info.filename))
    try:
        validate_archive(damaged, required_events=required)
    except ValueError as exc:
        rejection = str(exc)
    else:
        raise RuntimeError('intentional archive omission was not rejected')
    # Test event-inventory omission independently from artifact omission.
    subset = out / 'intentional_event_omission_test.zip'
    create_archive(event_root, subset, required_events=required[:1])
    try:
        validate_archive(subset, required_events=required)
    except ValueError as exc:
        inventory_rejection = str(exc)
    else:
        raise RuntimeError('independent required-event inventory did not reject omission')
    validate_archive(archive, required_events=required)
    return {'path': str(archive), 'sha256': sha(archive), 'bytes': archive.stat().st_size,
            'required_event_count': len(required), 'artifact_count': len(manifest['sha256']),
            'intentional_artifact_omission': {'path': str(damaged), 'omitted': omitted, 'rejected': True, 'error': rejection},
            'intentional_event_omission': {'path': str(subset), 'rejected': True, 'error': inventory_rejection},
            'scope': 'actual local scheduler artifact writer and archive API; external historical production ZIP integration unverified'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=ROOT / 'benchmarks/configs/reasoning_v2_fast.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=1200)
    parser.add_argument('--allow-gpu', action='store_true')
    args = parser.parse_args(argv)
    if not args.allow_gpu or os.environ.get('CUDA_VISIBLE_DEVICES') != '1' or os.environ.get('MINI_LLM_BACKEND') != 'cupy':
        parser.error('requires --allow-gpu CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy')
    if not 1 <= args.seconds <= 1200:
        parser.error('deadline must be between 1 and 1200 seconds')
    out = args.output.resolve()
    if not out.is_relative_to(RESULTS.resolve()) or out == RESULTS.resolve() or out.is_relative_to(DEFAULT_CHECKPOINT):
        parser.error('output must be a NEW validation results directory outside checkpoint')
    out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'command': sys.argv, 'deadline_seconds': args.seconds,
              'checkpoint': str(DEFAULT_CHECKPOINT), 'suite_source': str(args.suite.resolve()),
              'suite_source_sha256': sha(args.suite), 'phase_seconds': {}}
    started = time.perf_counter(); monitor = None; model = None; original_gradients = None
    py_rng = random.getstate()
    try:
        with deadline(args.seconds):
            with phase(report, 'checkpoint_hash_before', out):
                report['snapshot_before'] = checkpoint_hashes(DEFAULT_CHECKPOINT)
            with phase(report, 'historical_inventory', out):
                inventory = historical_inventory()
                atomic_json(out / 'historical_checkpoints.json', inventory)
                report['historical_inventory_entries'] = len(inventory['entries'])
            preflight = {}
            for name, command in [('nvidia_smi', ['nvidia-smi']), ('processes', ['pgrep', '-af', 'python|train|evaluate|validation|acceptance'])]:
                probe = subprocess.run(command, capture_output=True, text=True, timeout=10)
                preflight[name] = {'returncode': probe.returncode, 'stdout': probe.stdout, 'stderr': probe.stderr}
            atomic_json(out / 'preflight.json', preflight)
            import cupy as cp
            from mini_llm.backend import asnumpy
            from benchmarks.live_suite import LiveBenchmarkScheduler, _preserve_global_rng, _reasoning_identity
            from benchmarks.evaluate_generation import load_generator
            from mini_llm.legacy_generation import TextGenerator
            monitor = Resources(cp); monitor.start()
            with _preserve_global_rng():
                with phase(report, 'load', out):
                    generator, info = load_generator(DEFAULT_CHECKPOINT, 2048, 'consumer-gpu', execution_policy='strict-fast')
                    cp.cuda.Stream.null.synchronize()
                    model = generator.model
                    report['loader'] = info
                    report['parameter_arrays'] = len(model.parameters())
                    report['parameter_count'] = sum(int(p.data.size) for p in model.parameters())
                    report['unique_parameter_bytes'] = sum(int(p.data.nbytes) for p in model.parameters())
                original_gradients = [(p, p.grad) for p in model.parameters()]
                before = gradients_fingerprint(model, asnumpy)
                report['gradients_before'] = before
                suite = json.loads(args.suite.read_text())
                if [b['parameters']['modes'] for b in suite['benchmarks']] != [list('ABCDF'), list('ABCDF')]:
                    raise ValueError('acceptance requires the standard ABCDF fast suite')
                suite['output_root'] = str(out / 'events')
                resolved = out / 'resolved_suite.json'; atomic_json(resolved, suite)
                scheduler = LiveBenchmarkScheduler(suite, generator.tokenizer, 51819217718, suite_path=resolved)
                checkpoint_id = hashlib.sha256(json.dumps(report['snapshot_before'], sort_keys=True).encode()).hexdigest()[:16]
                with phase(report, 'expected_inventory', out):
                    identity = scheduler._model_identity(model, 24250, 51819217718.0, checkpoint_id)
                    subdir = f'step_00024250_checkpoint_{checkpoint_id}_suite_{scheduler.config_hash[:12]}'
                    required = [{'path': subdir + '/' + job['id'], 'benchmark_id': job['id'],
                        'evaluation_identity': {'model': identity, 'resolved': _reasoning_identity(job['parameters'], generator.tokenizer)}}
                        for job in suite['benchmarks'] if job.get('enabled', True)]
                    atomic_json(out / 'required_events_before_run.json', required)
                original_generate = TextGenerator.generate
                generation_count = 0
                def observed(self, *a, **kw):
                    nonlocal generation_count
                    call_start = time.perf_counter()
                    value = original_generate(self, *a, **kw)
                    raw_report = asdict(self.last_execution_report) if self.last_execution_report is not None else None
                    row = {'index': generation_count, 'execution_report': raw_report, 'timing': value[1],
                           'prompt': kw.get('prompt', a[0] if a else None), 'budget': kw.get('max_new_tokens'),
                           'elapsed_seconds': time.perf_counter() - call_start}
                    with (out / 'execution_reports.jsonl').open('a') as handle:
                        handle.write(json.dumps(row, sort_keys=True) + '\n')
                    generation_count += 1
                    execution_record(self.last_execution_report)
                    return value
                TextGenerator.generate = observed
                try:
                    with phase(report, 'scheduler_run_selected', out):
                        events = scheduler.run_selected(model, step=24250, supervised_tokens_total=51819217718.0,
                            provenance='measured', checkpoint_id=checkpoint_id, checkpoint_path=str(DEFAULT_CHECKPOINT))
                finally:
                    TextGenerator.generate = original_generate
                report['observed_generation_count'] = generation_count
                with phase(report, 'artifact_validation_and_archive', out):
                    if len(events) != 2 or any(e.get('status') != 'complete' for e in events):
                        raise RuntimeError('scheduler did not complete both required events')
                    report['archive'] = archive_checks(out, out / 'events', required)
                with phase(report, 'summary', out):
                    report['actual_results'] = describe_events(events)
                    atomic_json(out / 'actual_results.json', report['actual_results'])
                report['earlier_checkpoint_run'] = {'performed': False, 'reason': 'optional; no historical checkpoint was loaded or extracted by this latest-checkpoint acceptance run'}
                after = gradients_fingerprint(model, asnumpy)
                report['gradient_values_preserved'] = [None if g is None else (g['shape'], g['sha256']) for g in before] == [None if g is None else (g['shape'], g['sha256']) for g in after]
                for parameter, gradient in original_gradients:
                    parameter.grad = gradient
                report['gradient_objects_restored'] = gradients_fingerprint(model, asnumpy) == before
                if not report['gradient_values_preserved'] or not report['gradient_objects_restored']:
                    raise RuntimeError('gradient preservation failed')
            report['status'] = 'completed'
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    finally:
        random.setstate(py_rng)
        if original_gradients is not None:
            for parameter, gradient in original_gradients:
                parameter.grad = gradient
        if monitor is not None:
            report['resources'] = monitor.finish()
        with phase(report, 'checkpoint_hash_after', out):
            report['snapshot_after'] = checkpoint_hashes(DEFAULT_CHECKPOINT)
        report['snapshot_unchanged'] = report.get('snapshot_before') == report['snapshot_after']
        report['suite_source_unchanged'] = sha(args.suite) == report['suite_source_sha256']
        if not report['snapshot_unchanged'] or not report['suite_source_unchanged']:
            report['status'] = 'failed'
        report['elapsed_seconds'] = time.perf_counter() - started
        atomic_json(out / 'acceptance.json', report)
    print(json.dumps({k: report.get(k) for k in ('status', 'error', 'elapsed_seconds', 'observed_generation_count', 'snapshot_unchanged')}), flush=True)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
