#!/usr/bin/env python3
"""Serial, profile-conditioned 4K/8K/16K prefill scaling (no prefix reuse).

Reuses the production profile harness. Decode windows are sequential 16 + N
forwards, not cumulative endpoints. Deadlines are cooperative between requests
and chunks; use an external process timeout for a hard GPU hang limit.
"""
import argparse
import cProfile
import pstats
from collections import Counter
from contextlib import contextmanager, ExitStack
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
    p.add_argument('--chunk-size', type=int, choices=[4096, 8192, 16384], default=4096)
    p.add_argument('--compare-sparse-frontend', action='store_true',
                   help='Scheduling A/B: source selection, sparse frontend capture off/on; exact cross-arm hashes')
    p.add_argument('--context', type=int, default=17408)
    p.add_argument('--decode-forwards', type=int, default=32,
                   help='Second decode window; first is 16 (0 disables both)')
    p.add_argument('--decode-select-policies', default='ggml_cpu,source',
                   help='Unique comma-separated subset of ggml_cpu,source; alternates order each repeat')
    p.add_argument('--kv-cache-mib', type=int, default=512)
    p.add_argument('--decode-cache-gib', type=float, default=0,
                   help='Optional decode-phase total cache ceiling; 0 keeps baseline placement')
    p.add_argument('--decode-cache-reserve-mib', type=int, default=512)
    p.add_argument('--share-host-source', action='store_true',
                   help='Adopt the prepared copy for both prefill and decode')
    p.add_argument('--decode-profile-forwards', type=int, default=0,
                   help='Diagnostic only: profile 0..32 forwards in one prime per length/policy, after 16 forwards')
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
    policies = decode_policies(args.decode_select_policies)
    if getattr(args, 'compare_sparse_frontend', False) and policies != ['source']:
        raise ValueError('compare-sparse-frontend requires decode-select-policies=source')
    if not math.isfinite(args.decode_cache_gib) or not 0 <= args.decode_cache_gib <= 14:
        raise ValueError('decode-cache-gib must be finite and within 0..14')
    if not 0 <= args.decode_cache_reserve_mib <= 16384:
        raise ValueError('decode-cache-reserve-mib must be 0..16384')
    if args.decode_cache_gib and not args.decode_forwards:
        raise ValueError('decode cache growth requires decode forwards')
    if args.share_host_source and args.profiled_host_source_gib <= 0:
        raise ValueError('share-host-source requires a positive profiled host source cap')
    if not 0 <= args.decode_profile_forwards <= min(32, args.decode_forwards):
        raise ValueError('decode-profile-forwards must be 0..32 and fit the second decode window')
    if not 0 <= args.kv_cache_mib <= 16384:
        raise ValueError('kv-cache-mib must be 0..16384')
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


def decode_policies(text):
    policies = [p.strip() for p in text.split(',')]
    if len(set(policies)) != len(policies) or any(p not in ('ggml_cpu', 'source') for p in policies):
        raise ValueError('decode-select-policies must be a unique nonempty subset of ggml_cpu,source')
    return policies


def source_hashes(snapshot):
    names = set(snapshot['source_sha256']) | {
        'scripts/benchmark_qwen4exp_context_scaling.py',
        'mini_llm/external/qwen4exp_attention.py',
        'mini_llm/external/qwen4exp_model.py', 'mini_llm/ops/expert_residency.py',
        'scripts/benchmark_qwen4exp_decode_transition.py',
        'mini_llm/ops/native_qsa_prefill.py', 'mini_llm/ops/native_qsa_prefill.cu',
        'mini_llm/ops/source_qsa_decode.py',
        'mini_llm/external/qwen4exp_qsa_frontend_graph.py'}
    return {name: harness.digest((ROOT/name).read_bytes()) for name in sorted(names)}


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


def progress(phase, size=None, policy=None, *, value=None, seconds=None, faults=None):
    record = dict(phase=phase, size=size, policy=policy)
    if value is not None:
        record.update(seconds=value.get('prefill_seconds'), faults=value.get('major_fault_delta'),
                      decode=[{k: w.get(k) for k in ('forwards', 'seconds', 'forwards_per_second')}
                              for w in value['decode_windows']])
    else:
        record.update(seconds=seconds, faults=faults, decode=[])
    print(json.dumps(record), flush=True)


def profile_decode_prime(call, model, cp, count):
    """Instrument only positions prompt+16 .. prompt+16+count-1 of one prime."""
    from scripts.benchmark_qwen4exp_decode_transition import DecodeTrace
    original = model.decode_one
    trace = DecodeTrace(model, cp)
    profiler = cProfile.Profile()
    diagnostic = dict(diagnostic_only=True, acceptance_rate=False, forwards=count)
    index = 0
    with ExitStack() as scope:
        def decode(tokens, state):
            nonlocal index
            if index == 16:
                diagnostic['start_context'] = state.length
                diagnostic['resources_before'] = harness.resources()
                cp.cuda.get_current_stream().synchronize()
                scope.enter_context(trace.installed())
                diagnostic['started'] = time.perf_counter()
                profiler.enable()
            result = original(tokens, state)
            index += 1
            if index == 16 + count:
                cp.cuda.get_current_stream().synchronize()
                profiler.disable()
                diagnostic['profiled_wall_seconds'] = time.perf_counter()-diagnostic.pop('started')
                diagnostic['end_context'] = state.length
                scope.close()
            return result
        try:
            with patch.object(model, 'decode_one', decode):
                value = call()
        finally:
            profiler.disable()
    if 'end_context' not in diagnostic:
        raise RuntimeError('diagnostic prime did not cover the requested decode positions')
    diagnostic['resources_after'] = harness.resources()
    diagnostic['major_fault_delta'] = (diagnostic['resources_after']['major_faults'] -
                                       diagnostic['resources_before']['major_faults'])
    diagnostic['trace'] = trace.summary(diagnostic['profiled_wall_seconds'])
    stats = pstats.Stats(profiler)
    diagnostic['top30_calls'] = [dict(file=key[0], line=key[1], function=key[2],
        primitive_calls=v[0], total_calls=v[1], self_seconds=v[2], cumulative_seconds=v[3])
        for key, v in sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)[:30]]
    return value, diagnostic


def actual_cache_placement(value):
    phase = value['decode_phase']
    return dict(cache_bytes=phase.get('new_cache_bytes'),
                physical_cache_bytes=phase.get('new_physical_cache_bytes'),
                residents=sorted([list(entry[:3]) for entry in value['cache_after_phase']['residents']]))


def observed_trial(model, tokens, args, cp, asnumpy, pipeline_cls, deadline, *, references=None,
                   prefill_references=None, profile_prime=False, key_cls=None,
                   placement_references=None):
    """The shared harness remains responsible for states, timing and retirement."""
    original = harness.run_trial
    observations = []
    current_chunks = None
    growth_policy = dict(target_cache_bytes=int(args.decode_cache_gib*GiB),
                         reserve_bytes=args.decode_cache_reserve_mib*1024**2,
                         count_source='current_fresh_prefill_all_chunks')

    def decode_phase(owner, state):
        check_deadline(deadline)
        if current_chunks is None or sum(c['rows'] for c in current_chunks) != len(tokens):
            raise RuntimeError('decode phase requires complete current fresh prefill chunk coverage')
        counts = route_union(current_chunks)
        observed = {key_cls(owner.expert_executor.model_id, l, e): n for (l, e), n in counts.items()}
        progress('decode_phase', len(tokens), os.environ['MINI_LLM_QSA_DECODE_SELECT'])
        stats = owner.enter_decode_phase(state,
            target_cache_bytes=growth_policy['target_cache_bytes'],
            reserve_bytes=growth_policy['reserve_bytes'], observed_counts=observed)
        progress('decode_phase_done', len(tokens), os.environ['MINI_LLM_QSA_DECODE_SELECT'],
                 seconds=stats.get('seconds'))
        return stats

    phase_kwargs = dict(decode_phase=decode_phase) if args.decode_cache_gib else {}

    def run(*a, **kw):
        nonlocal current_chunks
        check_deadline(deadline)
        check_ram(args.host_reserve_gib)
        phase = 'warm' if references is None else ('prime' if not observations else 'trial')
        policy = os.environ['MINI_LLM_QSA_DECODE_SELECT']
        progress(phase, len(tokens), policy)
        with observe_chunks(pipeline_cls, deadline) as chunks:
            current_chunks = chunks
            if profile_prime and not observations:
                value, diagnostic = profile_decode_prime(lambda: original(*a, **kw),
                    model, cp, args.decode_profile_forwards)
                value['decode_profile'] = diagnostic
            else:
                value = original(*a, **kw)
        progress(phase + '_done', len(tokens), policy, value=value)
        if args.decode_cache_gib:
            value['decode_cache_growth_policy'] = growth_policy.copy()
            progress('prefill_restore_done', len(tokens), policy,
                     seconds=value['prefill_phase_restore'].get('seconds'))
        expected_chunks = [min(args.chunk_size, len(tokens)-start)
                           for start in range(0, len(tokens), args.chunk_size)]
        if [c['rows'] for c in chunks] != expected_chunks:
            raise RuntimeError('native chunk coverage does not match the exact full prompt')
        value['decode_select_policy'] = os.environ['MINI_LLM_QSA_DECODE_SELECT']
        value['sparse_frontend_graph'] = os.environ.get('MINI_LLM_QSA_SPARSE_FRONTEND_GRAPH', '0')
        value['batched_source_validation'] = os.environ.get('MINI_LLM_QSA_DECODE_BATCH_VALIDATE', '0')
        value['observation_phase'] = phase
        value['actual_chunks'] = chunks
        value['token_sha256'] = harness.digest(tokens.tobytes())
        value['cache_sha256'] = {key: harness.digest(json.dumps(value[key], sort_keys=True).encode())
                                 for key in ('cache_before', 'cache_after_prefill',
                                             'cache_after_phase', 'cache_after_restore') if key in value}
        value['decode_cache_sha256'] = [harness.digest(json.dumps(w['cache'], sort_keys=True).encode())
                                        for w in value['decode_windows']]
        value['resources_after_decode'] = harness.resources()
        observations.append(value)
        if args.decode_cache_gib and placement_references is not None:
            actual = actual_cache_placement(value)
            value['actual_cache_placement'] = actual
            expected = placement_references.setdefault(len(tokens), actual)
            if actual != expected:
                raise RuntimeError(f'actual cache placement differs at {len(tokens)} tokens, '
                    f'policy={policy}: budget {expected["cache_bytes"]} -> {actual["cache_bytes"]}; '
                    'achieved budget/physical bytes/resident IDs must match before comparing hashes')
        if prefill_references is not None:
            expected = prefill_references.setdefault(len(tokens), value['logits_sha256'])
            if value['logits_sha256'] != expected:
                raise RuntimeError(f'Prefill logits differ across decode selector policies at {len(tokens)} tokens')
        check_deadline(deadline)
        return value

    @contextmanager
    def retain_failure():
        try:
            yield
        except Exception as exc:
            exc.scaling_diagnostic = dict(
                observation=observations[-1] if observations else None,
                hash_reference=None if references is None else references.get(len(tokens)),
                prefill_hash_reference=None if prefill_references is None else prefill_references.get(len(tokens)),
                actual_cache_placement_reference=None if placement_references is None else placement_references.get(len(tokens)))
            raise

    with retain_failure(), patch.object(harness, 'run_trial', run):
        if references is None:
            result = harness.run_trial(model, tokens, args.chunk_size, cp, asnumpy,
                                       args.decode_forwards, args.context, **phase_kwargs)
        else:
            result = harness.run_metadata_trial(model, tokens, args.chunk_size, cp, asnumpy,
                args.decode_forwards, args.context, deadline=deadline, references=references, **phase_kwargs)
    if references is not None:
        result['metadata_prime_observation'] = observations[0]
    return result


def run_scaling(model, tokens, sizes, args, cp, asnumpy, pipeline_cls, key_cls, deadline, report, save):
    executor = model.expert_executor
    if executor.cache._admission_limit != 0:
        raise RuntimeError('context scaling requires frozen expert admission')
    policies = decode_policies(args.decode_select_policies)
    compare_frontend = getattr(args, 'compare_sparse_frontend', False)
    if compare_frontend:
        policies = ['source', 'source_frontend']
    scheduling_references = {}
    def configure_policy(policy):
        os.environ['MINI_LLM_QSA_DECODE_SELECT'] = 'source' if policy == 'source_frontend' else policy
        if compare_frontend:
            os.environ['MINI_LLM_QSA_SPARSE_FRONTEND_GRAPH'] = str(int(policy == 'source_frontend'))
    report['host_source_scope'] = ('shared_prefill_decode' if args.share_host_source else
        'profile_conditioned_prefill_only' if args.profiled_host_source_gib else 'canonical_mmap')
    report['decode_select_policies'] = policies
    report['decode_cache_growth_policy'] = dict(target_cache_bytes=int(args.decode_cache_gib*GiB),
        reserve_bytes=args.decode_cache_reserve_mib*1024**2,
        count_source='current_fresh_prefill_all_chunks', enabled=bool(args.decode_cache_gib))
    references = {policy: {} for policy in policies}
    placement_references = {policy: {} for policy in policies}
    prefill_references = {}

    def observe(*a, **kw):
        try:
            value = observed_trial(*a, **kw)
            if compare_frontend:
                for observation in (value.get('metadata_prime_observation'), value):
                    if observation is not None:
                        harness.enforce_scheduling_hashes(scheduling_references, observation)
            return value
        except Exception as exc:
            if hasattr(exc, 'scaling_diagnostic'):
                report['failed_observation'] = exc.scaling_diagnostic
                save()
            raise
    warm_counts = {size: Counter() for size in sizes}
    union = Counter()
    for size in sizes:
        for policy in policies:
            configure_policy(policy)
            warm = observe(model, tokens[:size], args, cp, asnumpy, pipeline_cls, deadline,
                prefill_references=prefill_references, key_cls=key_cls,
                placement_references=placement_references[policy])
            harness.enforce_scheduling_hashes(references[policy], warm)
            counts = route_union(warm['actual_chunks'])
            warm_counts[size].update(counts)
            union.update(counts)
            report['warm_trials'].append(warm)
            save()
    report['warm_route_union'] = [[l, e, n] for (l, e), n in sorted(union.items())]
    owner = model._native_prefill_pipeline
    if args.profiled_host_source_gib:
        check_deadline(deadline)
        check_ram(args.host_reserve_gib)
        keys = tuple(key_cls(executor.model_id, l, e) for l, e in sorted(union))
        progress('prepare', policy='all', size=max(sizes))
        started = time.perf_counter()
        before = harness.resources()
        report['profiled_host_source'] = owner.prepare_profiled_host_source(executor, keys,
            budget_bytes=int(args.profiled_host_source_gib*GiB), pin=True,
            reserve_bytes=int(args.host_reserve_gib*GiB))
        progress('prepare_done', size=max(sizes), policy='all', seconds=time.perf_counter()-started,
                 faults=harness.resources()['major_faults']-before['major_faults'])
        save()
        if report['profiled_host_source']['pin_error'] is not None:
            raise RuntimeError('profiled host source pinning was incomplete')
    if args.share_host_source:
        check_deadline(deadline)
        progress('adopt', size=max(sizes), policy='all')
        started = time.perf_counter()
        before = harness.resources()
        report['shared_host_source'] = model.adopt_prefill_host_source()
        progress('adopt_done', size=max(sizes), policy='all', seconds=time.perf_counter()-started,
                 faults=harness.resources()['major_faults']-before['major_faults'])
        save()
    source = (getattr(executor, '_resident_source', None) if args.share_host_source else
              getattr(owner, '_prefill_source', None))
    prepared = {(k.layer_id, k.expert_id) for k in source.bundles} if source else set()
    resident = {(k.layer_id, k.expert_id) for k in executor.cache.resident}
    report['source_coverage_by_length'] = {str(s): coverage(warm_counts[s], resident, prepared) for s in sizes}
    report['prepared_source_keys'] = [list(k) for k in sorted(prepared)]
    save()
    for size in sizes:
        for repetition in range(args.repeats):
            order = policies if repetition % 2 == 0 else list(reversed(policies))
            for policy in order:
                configure_policy(policy)
                value = observe(model, tokens[:size], args, cp, asnumpy, pipeline_cls,
                    deadline, references=references[policy], prefill_references=prefill_references,
                    profile_prime=bool(args.decode_profile_forwards and repetition == 0), key_cls=key_cls,
                    placement_references=placement_references[policy])
                prime = value['metadata_prime_observation']
                if 'decode_profile' in prime:
                    report.setdefault('decode_profiles', []).append(dict(tokens=size,
                        decode_select_policy=policy, **prime.pop('decode_profile')))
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
        os.environ['MINI_LLM_QSA_KV_GPU_MIB'] = str(args.kv_cache_mib)
        os.environ['MINI_LLM_QSA_DECODE_SELECT'] = decode_policies(args.decode_select_policies)[0]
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
                  decode_select_policies=decode_policies(args.decode_select_policies),
                  kv_cache_mib=args.kv_cache_mib,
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
        report['source_sha256'] = source_hashes(snapshot)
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
            report['startup_warmup'] = dict(session.last_stats,
                decode_select_policy=os.environ['MINI_LLM_QSA_DECODE_SELECT'])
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
