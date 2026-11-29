#!/usr/bin/env python3
"""Serial, profile-conditioned 4K/8K/16K prefill scaling (no prefix reuse).

Reuses the production profile harness. Decode windows are sequential 16 + N
forwards, not cumulative endpoints. Deadlines are cooperative between requests
and chunks; use an external process timeout for a hard GPU hang limit.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import profile_qwen4exp_prefill as harness

SNAPSHOT = ROOT / 'benchmarks/source_ring384_snapshot_profiled31_4096_ab_v1.json'
GiB = 1024**3


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate-snapshot', type=Path, default=SNAPSHOT)
    p.add_argument('--model', default=harness.MODEL)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sizes', default='4096,8192,16384')
    p.add_argument('--chunk-size', type=int, choices=[4096], default=4096)
    p.add_argument('--context', type=int, default=17408)
    p.add_argument('--decode-forwards', type=int, default=32,
                   help='Second decode window; first is 16 (0 disables both)')
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--max-seconds', type=float, default=1800)
    p.add_argument('--profiled-host-source-gib', type=float, default=0,
                   help='Optional pinned warm-route union cap, e.g. 28; prepared once')
    p.add_argument('--host-reserve-gib', type=float, default=6)
    p.add_argument('--host-state-budget-gib', type=float, default=48)
    p.add_argument('--cache-gib', default='2.5')
    p.add_argument('--cpu-workers', type=int, default=19)
    p.set_defaults(qsa_state_storage='host')
    return p


def validate(args):
    sizes = [int(s) for s in args.sizes.split(',')]
    if not sizes or len(set(sizes)) != len(sizes) or any(s not in (4096, 8192, 16384) for s in sizes):
        raise ValueError('sizes must be unique members of 4096,8192,16384')
    if args.decode_forwards < 0 or args.decode_forwards > 1024:
        raise ValueError('decode-forwards must be 0..1024')
    decode = 16 + args.decode_forwards if args.decode_forwards else 0
    if not max(sizes) + decode <= args.context <= 17408:
        raise ValueError('context must fit max prompt + both decode windows and be <=17408')
    if not 1 <= args.repeats <= 10 or not 1 <= args.cpu_workers <= 128:
        raise ValueError('repeats must be 1..10 and cpu-workers 1..128')
    for value, low, high, name in (
        (args.max_seconds, 1, 86400, 'max-seconds'),
        (args.profiled_host_source_gib, 0, 40, 'profiled-host-source-gib'),
        (args.host_reserve_gib, 4, 32, 'host-reserve-gib'),
        (args.host_state_budget_gib, 1, 128, 'host-state-budget-gib')):
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'{name} must be finite and within {low}..{high}')
    if args.profiled_host_source_gib >= args.host_state_budget_gib:
        raise ValueError('source cap must leave host budget for context state')
    return sizes


def configure_candidate(snapshot):
    """Use effective variant 1, not the report's pre-A/B environment header."""
    env = snapshot['environment']
    candidates = [t for t in snapshot['trials'] if t['variant'] == 1]
    if not candidates:
        raise ValueError('snapshot has no candidate trials')
    candidate = candidates[0]
    fixed = {k: v for k, v in env.items() if
             k.startswith(('MINI_LLM_PREFILL_', 'MINI_LLM_NATIVE_PREFILL_', 'MINI_LLM_TRITON_')) or
             k in ('MINI_LLM_QSA_PROMPT_ATTN', 'MINI_LLM_QSA_SOURCE_SCORES',
                   'MINI_LLM_QSA_SOURCE_SELECT', 'MINI_LLM_QSA_SOURCE_CHUNK',
                   'MINI_LLM_QSA_SOURCE_SLAB_ROWS', 'MINI_LLM_QSA_SPARSE_PREFILL',
                   'MINI_LLM_QSA_WIDE_SELECT', 'MINI_LLM_GDN_PREFILL',
                   'MINI_LLM_PLE_PREFILL', 'MINI_LLM_EMBED_PREFILL', 'MINI_LLM_Q8_ROW_TILE')}
    fixed.update(MINI_LLM_NATIVE_PREFILL_PIPELINE=candidate['native_pipeline'],
                 MINI_LLM_NATIVE_PREFILL_RING_MIB=str(candidate['pipeline_config']['device_ring_bytes']//1024**2),
                 MINI_LLM_NATIVE_PREFILL_RING_SLOTS=str(candidate['pipeline_config']['capacity']))
    # Decode policies, device selection and CPU library remain parent-owned.
    for key, value in env.items():
        os.environ.setdefault(key, value)
    os.environ.update(fixed)
    return fixed


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('bounded context scaling deadline reached')


def check_ram(reserve_gib):
    snapshot = harness.resources()
    if snapshot['memory_kib']['MemAvailable'] * 1024 < reserve_gib * GiB:
        raise MemoryError('RAM reserve guard: insufficient MemAvailable')
    return snapshot


@contextmanager
def observe_chunks(pipeline_cls, deadline):
    """Observe completed native chunks without wrapping CPU source resolution."""
    records = []
    begin, end = pipeline_cls.begin_chunk, pipeline_cls.end_chunk
    pending = {}

    def begin_chunk(owner, model, token_count, topk=None):
        check_deadline(deadline)
        value = begin(owner, model, token_count, topk=topk)
        pending[id(owner)] = int(token_count)
        return value

    def end_chunk(owner):
        value = end(owner)
        rows = pending.pop(id(owner), None)
        if rows is not None:
            if owner.last_route_counts is None:
                raise RuntimeError('completed chunk has no route counts')
            counts = [[int(l), int(e), int(n)] for l, e, n in owner.last_route_counts if n > 0]
            records.append(dict(rows=rows, routes=counts))
        return value

    with patch.object(pipeline_cls, 'begin_chunk', begin_chunk), patch.object(pipeline_cls, 'end_chunk', end_chunk):
        yield records


def route_union(chunks):
    counts = Counter()
    for chunk in chunks:
        for layer, expert, count in chunk['routes']:
            if count > 0:
                counts[layer, expert] += count
    return counts


def coverage(counts, resident, prepared):
    keys = set(counts)
    covered = keys & (resident | prepared)
    total = sum(counts.values())
    return dict(routed_experts=len(keys), gpu_resident_experts=len(keys & resident),
                prepared_source_experts=len(keys & prepared), uncovered_experts=len(keys-covered),
                routed_rows=total, covered_rows=sum(counts[k] for k in covered),
                covered_row_fraction=sum(counts[k] for k in covered)/total if total else 1.0)


def observed_trial(model, tokens, args, cp, asnumpy, pipeline_cls, deadline, *, references=None):
    """The shared harness remains responsible for states, timing and retirement."""
    original = harness.run_trial
    observations = []

    def run(*a, **kw):
        check_deadline(deadline)
        check_ram(args.host_reserve_gib)
        with observe_chunks(pipeline_cls, deadline) as chunks:
            value = original(*a, **kw)
        if [c['rows'] for c in chunks] != [args.chunk_size] * (len(tokens)//args.chunk_size):
            raise RuntimeError('native chunk coverage does not match the exact full prompt')
        value['actual_chunks'] = chunks
        value['token_sha256'] = harness.digest(tokens.tobytes())
        value['cache_sha256'] = {key: harness.digest(json.dumps(value[key], sort_keys=True).encode())
                                 for key in ('cache_before', 'cache_after_prefill')}
        value['decode_cache_sha256'] = [harness.digest(json.dumps(w['cache'], sort_keys=True).encode())
                                        for w in value['decode_windows']]
        value['resources_after_decode'] = harness.resources()
        check_deadline(deadline)
        observations.append(value)
        return value

    with patch.object(harness, 'run_trial', run):
        if references is None:
            result = harness.run_trial(model, tokens, args.chunk_size, cp, asnumpy,
                                       args.decode_forwards, args.context)
        else:
            result = harness.run_metadata_trial(model, tokens, args.chunk_size, cp, asnumpy,
                args.decode_forwards, args.context, deadline=deadline, references=references)
    if references is not None:
        result['metadata_prime_observation'] = observations[0]
    return result


def run_scaling(model, tokens, sizes, args, cp, asnumpy, pipeline_cls, key_cls, deadline, report, save):
    executor = model.expert_executor
    if executor.cache._admission_limit != 0:
        raise RuntimeError('context scaling requires frozen expert admission')
    warm_counts = {}
    union = Counter()
    for size in sizes:
        warm = observed_trial(model, tokens[:size], args, cp, asnumpy, pipeline_cls, deadline)
        warm_counts[size] = route_union(warm['actual_chunks'])
        union.update(warm_counts[size])
        report['warm_trials'].append(warm)
        save()
    report['warm_route_union'] = [[l, e, n] for (l, e), n in sorted(union.items())]
    owner = model._native_prefill_pipeline
    if args.profiled_host_source_gib:
        check_deadline(deadline)
        check_ram(args.host_reserve_gib)
        keys = tuple(key_cls(executor.model_id, l, e) for l, e in sorted(union))
        report['profiled_host_source'] = owner.prepare_profiled_host_source(executor, keys,
            budget_bytes=int(args.profiled_host_source_gib*GiB), pin=True,
            reserve_bytes=int(args.host_reserve_gib*GiB))
        save()
        if report['profiled_host_source']['pin_error'] is not None:
            raise RuntimeError('profiled host source pinning was incomplete')
    source = getattr(owner, '_prefill_source', None)
    prepared = {(k.layer_id, k.expert_id) for k in source.bundles} if source else set()
    resident = {(k.layer_id, k.expert_id) for k in executor.cache.resident}
    report['source_coverage_by_length'] = {str(s): coverage(warm_counts[s], resident, prepared) for s in sizes}
    report['prepared_source_keys'] = [list(k) for k in sorted(prepared)]
    save()
    references = {}
    for size in sizes:
        for repetition in range(args.repeats):
            value = observed_trial(model, tokens[:size], args, cp, asnumpy, pipeline_cls,
                                   deadline, references=references)
            value['repetition'] = repetition
            value['source_coverage'] = coverage(route_union(value['actual_chunks']), resident, prepared)
            report['trials'].append(value)
            save()


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        sizes = validate(args)
        snapshot = json.loads(args.candidate_snapshot.read_text())
        fixed = configure_candidate(snapshot)
        options = harness.production_options(args, [args.chunk_size])
        options['host_expert_bytes'] = int(args.profiled_host_source_gib*GiB)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    # Reserve the destination atomically. Never overwrite another run's report.
    with args.output.open('x'):
        pass
    deadline = time.monotonic() + args.max_seconds
    report = dict(status='running', arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                  fixed_prefill_environment=fixed, warm_trials=[], trials=[],
                  prefix_reuse=False, source_condition='union_of_all_full_prompt_warm_chunks',
                  deadline_policy='cooperative between requests/chunks; no in-flight kernel cancellation')
    def save():
        harness.write_report(args.output, report)
    try:
        save()
        from mini_llm.backend import xp as cp, asnumpy
        from mini_llm.external.qwen4exp_model import Qwen4ExpGGUFModel
        from mini_llm.external.gguf_tokenizer import load_gguf_tokenizer
        from mini_llm.external.qwen4exp_chat import ChatSession
        from mini_llm.ops.native_prefill_pipeline import NativePrefillPipeline
        from mini_llm.ops.expert_residency import ExpertKey
        import numpy as np
        report['environment'] = {k:v for k,v in os.environ.items() if k.startswith('MINI_LLM_') or k == 'CUDA_VISIBLE_DEVICES'}
        names = set(snapshot['source_sha256']) | {'scripts/benchmark_qwen4exp_context_scaling.py'}
        report['source_sha256'] = {name:harness.digest((ROOT/name).read_bytes()) for name in sorted(names)}
        check_deadline(deadline)
        report['resources_before_open'] = check_ram(args.host_reserve_gib)
        with Qwen4ExpGGUFModel.open(args.model, **options) as model:
            if any(block.moe.router.k != 10 for block in model.blocks):
                raise RuntimeError('scaling benchmark requires all top-10 routes')
            model.expert_executor.reserve_device_slots()
            tokenizer = load_gguf_tokenizer(model.weights.store.metadata, vocab_size=model.config.vocab_size)
            text = 'Numerical validation of causal chunked prefill preserves recurrent memory, attention history, routing, and subsequent decoding. ' * (max(sizes)//8+1)
            tokens = np.asarray(tokenizer.encode(text).ids[:max(sizes)], dtype=np.int64)
            if len(tokens) != max(sizes):
                raise RuntimeError('insufficient exact fixed prompt tokens')
            report['tokens'] = tokens.tolist()
            report['token_sha256'] = harness.digest(tokens.tobytes())
            check_deadline(deadline)
            session = ChatSession(model, tokenizer, args.context, prefill_chunk_size=0)
            for _ in session.generate('Reply with the single word: ready', 16):
                check_deadline(deadline)
            report['startup_warmup'] = dict(session.last_stats)
            session.reset()
            del session
            harness.retire(model, cp)
            model.expert_executor.cache.set_admission_budget(0)
            report['placement'] = harness.placement(model.expert_executor)
            run_scaling(model, tokens, sizes, args, cp, asnumpy, NativePrefillPipeline,
                        ExpertKey, deadline, report, save)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
