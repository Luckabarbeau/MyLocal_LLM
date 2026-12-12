"""Read-only trained native Model B validation; never imported by training.

Run with .venv/bin/python -m benchmarks.reasoning_v2.native_validation --help.
CPU audit is separate from explicitly opted-in CuPy execution. JSON is evidence,
not a claim that short-budget task accuracy establishes reasoning capability.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import threading
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / 'benchmarks/results/reasoning_v2_validation/checkpoint_step24250'
RESULTS = ROOT / 'benchmarks/results/reasoning_v2_validation'


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def checkpoint_hashes(checkpoint):
    checkpoint = Path(checkpoint)
    files = [checkpoint / name for name in ('config.json', 'tokenizer.json', 'training_state.json')]
    files += sorted(p for p in (checkpoint / 'model_params').rglob('*') if p.is_file())
    if len(files) < 4:
        raise ValueError('checkpoint has no parameter files')
    result = {}
    for path in files:
        h = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        result[str(path.relative_to(checkpoint))] = {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}
    return result


def compare_logits(native, reference, *, atol=0.25, rtol=0.03):
    """BF16 tolerances, not bit equality. Rank disagreements need near-tie evidence.

    A top-ID change is accepted only if both IDs are within twice the measured
    max logit error of the reference maximum AND elementwise tolerance passes.
    Raw arrays are saved separately; top IDs and margins stay in JSON.
    """
    a, b = np.asarray(native, dtype=np.float64).reshape(-1), np.asarray(reference, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {'passed': False, 'reason': 'shape_or_nonfinite', 'native_shape': list(a.shape), 'reference_shape': list(b.shape)}
    error = np.abs(a - b)
    ai, bi = int(a.argmax()), int(b.argmax())
    order_a, order_b = np.argsort(-a, kind='stable'), np.argsort(-b, kind='stable')
    bound = float(2 * error.max())
    close = bool(np.all(error <= atol + rtol * np.abs(b)))
    near = bool(b[bi] - b[ai] <= bound)
    return {'passed': close and (ai == bi or near), 'elementwise_passed': close,
            'atol': atol, 'rtol': rtol, 'max_abs_error': float(error.max()),
            'max_relative_error_floor_1e-8': float((error / np.maximum(np.abs(b), 1e-8)).max()),
            'rms_error': float(np.sqrt(np.mean(error ** 2))), 'native_argmax': ai, 'reference_argmax': bi,
            'exact_argmax_match': ai == bi, 'near_tie_rank_accepted': ai != bi and near and close,
            'near_tie_error_bound': bound, 'reference_gap_to_native_choice': float(b[bi] - b[ai]),
            'native_top_margin': float(a[order_a[0]] - a[order_a[1]]),
            'reference_top_margin': float(b[order_b[0]] - b[order_b[1]]),
            'native_top10': order_a[:10].tolist(), 'reference_top10': order_b[:10].tolist(),
            'native_choice_reference_rank': int(np.sum(b > b[ai]) + 1),
            'reference_choice_native_rank': int(np.sum(a > a[bi]) + 1)}


def execution_record(report):
    if report is None:
        raise RuntimeError('missing generator.last_execution_report; no native claim possible')
    record = asdict(report)
    # The canonical policy gate checks observed execution, not environment intent.
    report.require_fast()
    if record.get('fallbacks'):
        raise RuntimeError('native execution reported fallbacks: ' + repr(record))
    return record


@contextmanager
def deadline(seconds):
    def expired(*_):
        raise TimeoutError(f'validation exceeded {seconds}s bounded execution budget')
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class MemorySampler:
    """Sample device-wide usage (includes context/driver); pool peak is separate."""
    def __init__(self, cp):
        self.cp = cp
        self.done = threading.Event()
        self.samples = []
        self.pool_peak = 0
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        with self.cp.cuda.Device(0):
            while not self.done.is_set():
                free, total = self.cp.cuda.runtime.memGetInfo()
                self.samples.append(int(total - free))
                self.pool_peak = max(self.pool_peak, self.cp.get_default_memory_pool().total_bytes())
                self.done.wait(0.02)

    def start(self):
        self.thread.start()

    def finish(self):
        self.done.set()
        self.thread.join(timeout=2)
        return {'sample_period_seconds': 0.02, 'sample_count': len(self.samples),
                'device_used_peak_sampled_bytes': max(self.samples, default=0),
                'cupy_pool_reserved_peak_sampled_bytes': self.pool_peak,
                'cupy_pool_used_final_bytes': self.cp.get_default_memory_pool().used_bytes(),
                'note': 'sampled peaks, not an exact allocator high-water mark; device usage includes other contexts'}


def gradients_fingerprint(model, asnumpy):
    result = []
    for p in model.parameters():
        grad = getattr(p, 'grad', None)
        result.append(None if grad is None else {'id': id(grad), 'shape': list(grad.shape),
                      'sha256': hashlib.sha256(asnumpy(grad).tobytes()).hexdigest()})
    return result


def run_audit(args, out):
    # This command must run with MINI_LLM_BACKEND=numpy; no model or GPU load.
    from mini_llm.backend import BACKEND_NAME
    if BACKEND_NAME != 'numpy':
        raise RuntimeError('audit requires MINI_LLM_BACKEND=numpy (no GPU)')
    from mini_llm.tokenizer.tokenizer import FastBPETokenizer
    from .population import load_population
    from .controls import audit_bank
    tokenizer = FastBPETokenizer.load(str(args.checkpoint / 'tokenizer.json'))
    records = {}
    for domain in ('math', 'logic'):
        bank = load_population(domain, 'full')
        started = time.perf_counter()
        result = audit_bank(bank, tokenizer=tokenizer)
        result['elapsed_seconds'] = time.perf_counter() - started
        atomic_json(out / f'{domain}_full_population_audit.json', result)
        records[domain] = {'count': result['count'], 'elapsed_seconds': result['elapsed_seconds'],
                           'boundary_counts': result['tokenizer_audit']['boundary_counts']}
    return {'status': 'completed', 'scope': 'full_population_tokenizer_and_static_controls_no_model', 'domains': records}


def parity(generator, args, out, evidence):
    from mini_llm.backend import xp, asnumpy, synchronize
    from mini_llm.generation import GenerationSession, NativeGeneratorAdapter
    from .evaluate import score_choice, _score_ids, choice_summary
    from .population import load_population
    model, tokenizer = generator.model, generator.tokenizer
    cases = [load_population(d, 'fast')['cases'][0] for d in ('math', 'logic')]
    generator._ensure_inference_model(reset=True)
    engine = generator._inference_model
    evidence.update(generation=[], candidates=[])
    original_prefill, original_decode = engine.prefill, engine.decode_one
    captured = []

    def capture(fn):
        def wrapped(*a, **kw):
            value = fn(*a, **kw)
            captured.append(np.asarray(asnumpy(value), dtype=np.float32).reshape(-1).copy())
            return value
        return wrapped

    engine.prefill, engine.decode_one = capture(original_prefill), capture(original_decode)
    try:
        # Same generator, intervening unrelated request: A -> B -> A.
        for request, case in enumerate([cases[0], cases[1], cases[0]]):
            captured.clear()
            prompt = case['completion'].rstrip()
            prefix = list(tokenizer.encode(prompt))
            started = time.perf_counter()
            text, timing = generator.generate(prompt, max_new_tokens=args.max_new_tokens,
                strategy='greedy', seed=42, log_speed=True, return_token_ids=True)
            synchronize()
            report = asdict(generator.last_execution_report) if generator.last_execution_report is not None else None
            ids = timing['generated_token_ids']
            row = {'request': request, 'case_id': case['id'], 'prompt': prompt, 'prompt_ids': prefix,
                   'generated_token_ids': ids, 'raw_text': text, 'timing': timing,
                   'elapsed_seconds': time.perf_counter() - started, 'execution_report': report,
                   'stop_reason': 'eos' if ids and ids[-1] == timing['eos_token_id'] else 'shortbudget',
                   'budget': args.max_new_tokens, 'logits': []}
            evidence['generation'].append(row)
            atomic_json(out / 'parity.json', evidence)
            execution_record(generator.last_execution_report)
            if len(captured) < len(ids):
                raise RuntimeError('not all actual sampler logits were captured')
            for i, token in enumerate(ids):
                reference = model.forward(xp.asarray([prefix + ids[:i]], dtype=xp.int32), return_cache=False)
                ref = np.asarray(asnumpy(reference[0, -1]), dtype=np.float32)
                del reference
                comparison = compare_logits(captured[i], ref, atol=args.atol, rtol=args.rtol)
                comparison.update(position=i, emitted_id=token, emitted_is_native_argmax=token == int(captured[i].argmax()))
                np.savez_compressed(out / f'generation_{request}_{i}.npz', native=captured[i], reference=ref)
                row['logits'].append(comparison)
                atomic_json(out / 'parity.json', evidence)
                if not comparison['passed'] or not comparison['emitted_is_native_argmax']:
                    raise RuntimeError(f'native logits correctness failure request={request} position={i}; see parity.json and raw npz')
        evidence['cache_isolation_exact_ids'] = evidence['generation'][0]['generated_token_ids'] == evidence['generation'][2]['generated_token_ids']
        if not evidence['cache_isolation_exact_ids']:
            raise RuntimeError('A/B/A repeated generated IDs differ')
    finally:
        engine.prefill, engine.decode_one = original_prefill, original_decode

    # Teacher-force the evaluator's EXACT boundary policy, one fresh state per candidate.
    for case in cases:
        prompt = case['completion'].rstrip()
        prefix = list(tokenizer.encode(prompt))
        native_scores, reference_scores = [], []
        for ci, choice in enumerate(case['choices']):
            reference = score_choice(model, tokenizer, prompt, ' ' + choice, args.max_context, 10)
            target = reference['token_ids']
            adapter = NativeGeneratorAdapter(generator)
            state = adapter.create_state(args.max_context)
            logits = adapter.prefill(prefix, state)
            values, ranks, comparisons = [], [], []
            for i, token in enumerate(target):
                actual = np.asarray(asnumpy(logits), dtype=np.float32).reshape(-1)
                full = model.forward(xp.asarray([prefix + target[:i]], dtype=xp.int32), return_cache=False)
                ref = np.asarray(asnumpy(full[0, -1]), dtype=np.float32)
                del full
                check = compare_logits(actual, ref, atol=args.atol, rtol=args.rtol)
                comparisons.append(check)
                np.savez_compressed(out / f'candidate_{case["domain"]}_{ci}_{i}.npz', native=actual, reference=ref)
                z = actual.astype(np.float64) - actual.max()
                z -= np.log(np.exp(z).sum())
                values.append(float(z[token])); ranks.append(int(np.sum(actual > actual[token]) + 1))
                if i + 1 < len(target):
                    logits = adapter.decode_one(token, state)
            native = {'sum_logprob': sum(values), 'mean_logprob': float(np.mean(values)),
                      'token_logprobs': values, 'token_ranks': ranks, 'token_ids': target}
            row = {'case_id': case['id'], 'candidate': choice, 'boundary_policy': reference['tokenization'],
                   'prefix_ids': prefix, 'native': native, 'stateless_reference': reference, 'logits': comparisons}
            evidence['candidates'].append(row)
            atomic_json(out / 'parity.json', evidence)
            if not all(c['passed'] for c in comparisons):
                raise RuntimeError('native teacher-forced candidate logits correctness failure')
            native_scores.append(native); reference_scores.append(reference)
        evidence.setdefault('candidate_summaries', []).append({'case_id': case['id'],
            'native': choice_summary(native_scores, case['correct_choice']),
            'reference': choice_summary(reference_scores, case['correct_choice'])})
    evidence['status'] = 'passed_bounded_parity'
    atomic_json(out / 'parity.json', evidence)
    return evidence


def run_suite(generator, args, out, evidence):
    from .evaluate import _run_population
    from .population import load_population
    from mini_llm.legacy_generation import TextGenerator
    reports = []
    # Evaluator constructs its own generators. Instrument only inside this process;
    # retain last_execution_report, which evaluator timing does not otherwise expose.
    original = TextGenerator.generate
    def observed(self, *a, **kw):
        value = original(self, *a, **kw)
        record = {'execution_report': asdict(self.last_execution_report) if self.last_execution_report is not None else None,
                  'timing': value[1], 'prompt': kw.get('prompt', a[0] if a else None)}
        reports.append(record)
        atomic_json(out / 'execution_reports.json', reports)
        execution_record(self.last_execution_report)
        return value
    suite = {'scope': 'full_fast' if args.full_fast else 'smoke_shortbudget_not_fullfast', 'benchmarks': []}
    for domain in ('math', 'logic'):
        bank = load_population(domain, 'full')
        ids = None if args.full_fast else bank['tier_ids']['fast'][:args.cases_per_domain]
        suite['benchmarks'].append({'type': 'reasoning_v2', 'domain': domain, 'parameters': {
            'tier': 'fast', 'task_ids': ids, 'modes': 'ABCDEF', 'max_context': args.max_context,
            'max_new_tokens': args.max_new_tokens, 'explanation_max_new_tokens': args.max_new_tokens,
            'fewshot_cases': 1, 'explanation_cases': 1, 'fewshot_examples': 2,
            'bootstrap_samples': 100, 'top_k_predictions': 10}})
    atomic_json(out / 'suite.json', suite)
    TextGenerator.generate = observed
    try:
        for job in suite['benchmarks']:
            domain = job['domain']; parameters = dict(job['parameters'])
            parameters.pop('tier')
            started = time.perf_counter()
            result = _run_population(generator.model, generator.tokenizer, load_population(domain, 'full'),
                **parameters, tier='fast', require_native_cuda_graph_decode=True,
                prefer_native_cuda_graph_decode=False)
            result['validation_elapsed_seconds'] = time.perf_counter() - started
            result['validation_scope'] = suite['scope']
            atomic_json(out / f'{domain}_result.json', result)
            evidence[domain] = {'count': result['count'], 'elapsed_seconds': result['validation_elapsed_seconds'],
                                'summary': result['summary']}
            atomic_json(out / 'suite_progress.json', evidence)
    finally:
        TextGenerator.generate = original
    return {'status': 'completed', 'scope': suite['scope'], 'domains': evidence, 'observed_generation_count': len(reports)}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('audit', 'parity', 'smoke'))
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument('--output', type=Path, required=True, help='NEW directory only')
    p.add_argument('--allow-gpu', action='store_true')
    p.add_argument('--seconds', type=int, default=110)
    p.add_argument('--max-context', type=int, default=1024)
    p.add_argument('--max-new-tokens', type=int, default=16)
    p.add_argument('--cases-per-domain', type=int, default=1)
    p.add_argument('--full-fast', action='store_true')
    p.add_argument('--atol', type=float, default=0.25)
    p.add_argument('--rtol', type=float, default=0.03)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if not (1 <= args.seconds <= 3600 and 1 <= args.max_new_tokens <= 128 and
            64 <= args.max_context <= 4096 and 1 <= args.cases_per_domain <= 8 and args.atol >= 0 and args.rtol >= 0):
        raise ValueError('invalid bounded budgets')
    if args.command != 'audit' and (not args.allow_gpu or os.environ.get('CUDA_VISIBLE_DEVICES') != '1' or os.environ.get('MINI_LLM_BACKEND') != 'cupy'):
        raise RuntimeError('GPU requires --allow-gpu CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy')
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_relative_to(RESULTS.resolve()) or checkpoint.name != 'checkpoint_step24250':
        raise ValueError('only the immutable validation snapshot is accepted; never load source trainer checkpoint')
    out = args.output.resolve()
    if not out.is_relative_to(RESULTS.resolve()) or out == RESULTS.resolve() or out.is_relative_to(checkpoint):
        raise ValueError('output must be a new validation results subdirectory outside checkpoint')
    out.mkdir(parents=True, exist_ok=False)
    report = {'command': sys.argv if argv is None else argv, 'checkpoint': str(checkpoint),
              'original_source': 'checkpoints/model_b_65k_supervised_token_mix',
              'source_exposure_user_measured_supervised_tokens': 51819217718,
              'source_exposure_provenance': 'user supplied, not independently measured here',
              'status': 'running', 'tolerances': {'atol': args.atol, 'rtol': args.rtol},
              'environment': {k: v for k, v in os.environ.items() if k.startswith(('MINI_LLM_', 'CUDA_VISIBLE'))}}
    started = time.perf_counter(); monitor = None; model = None; grad_before = None
    evidence = {}
    random_state = random.getstate()
    try:
        report['hashes_before'] = checkpoint_hashes(checkpoint)
        atomic_json(out / 'report.json', report)
        from benchmarks.live_suite import _preserve_global_rng
        with _preserve_global_rng(), deadline(args.seconds):
            if args.command == 'audit':
                report['result'] = run_audit(args, out)
            else:
                import cupy as cp
                from mini_llm.backend import asnumpy
                monitor = MemorySampler(cp); monitor.start()
                from benchmarks.evaluate_generation import load_generator
                loaded = time.perf_counter()
                generator, info = load_generator(checkpoint, args.max_context, 'consumer-gpu', execution_policy='strict-fast')
                cp.cuda.Stream.null.synchronize()
                model = generator.model
                report['load_seconds'] = time.perf_counter() - loaded
                report['loader'] = info
                original_gradients = [(p, p.grad) for p in model.parameters()]
                grad_before = gradients_fingerprint(model, asnumpy)
                report['gradients_before'] = grad_before
                atomic_json(out / 'report.json', report)
                report['result'] = parity(generator, args, out, evidence) if args.command == 'parity' else run_suite(generator, args, out, evidence)
        report['status'] = 'completed'
    except Exception as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(), partial_evidence=evidence)
    finally:
        random.setstate(random_state)
        if monitor is not None:
            report['memory'] = monitor.finish()
        if model is not None and grad_before is not None:
            from mini_llm.backend import asnumpy
            grad_after = gradients_fingerprint(model, asnumpy)
            report['gradients_after_forward'] = grad_after
            report['gradient_values_preserved'] = [None if g is None else {k: v for k, v in g.items() if k != 'id'} for g in grad_after] == [None if g is None else {k: v for k, v in g.items() if k != 'id'} for g in grad_before]
            # PackedProjection.refresh rebinds grads to packed views on first forward.
            # Restore original objects, without concealing any changed gradient values.
            for parameter, original_gradient in original_gradients:
                parameter.grad = original_gradient
            report['gradients_preserved'] = report['gradient_values_preserved'] and gradients_fingerprint(model, asnumpy) == grad_before
            if not report['gradients_preserved']:
                report['status'] = 'failed'
                report['preservation_error'] = 'gradient values changed or original gradient objects could not be restored'
        report['hashes_after'] = checkpoint_hashes(checkpoint)
        report['snapshot_unchanged'] = report.get('hashes_before') == report['hashes_after']
        if not report['snapshot_unchanged']:
            report['status'] = 'failed'
        report['elapsed_seconds_including_hashing'] = time.perf_counter() - started
        atomic_json(out / 'report.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'elapsed_seconds_including_hashing', 'snapshot_unchanged')}), flush=True)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
