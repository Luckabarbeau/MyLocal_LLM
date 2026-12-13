#!/usr/bin/env python3
"""Fixed-position Python QSA decode transition benchmark (explicit GPU opt-in).

One advancing host-authoritative state; each decode is independently rolled back.
Observation-only profiles are separate from unwrapped timing trials. No native
engine, synthetic attention inputs, rollout timing, or full-state copies.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import math
import os
from pathlib import Path
import sys
import time
import traceback
import weakref
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.profile_qwen4exp_prefill import MemorySampler, PrefillTrace, digest, resources
from apps.experimental.qwen4exp.serve_qwen4exp import BEST_ENV, MODEL
from scripts.validate_qwen4exp_prefill import placement, production_options, retire, write_report

POSITIONS = '1023,1024,1025,2047,2048,2049,2050,2051,2052,2053,3072,4096,8192'
PROFILE_POSITIONS = '1023,2050,2051,4096,8192'
TEXT = ('Numerical validation of causal chunked prefill preserves recurrent memory, '
        'attention history, routing, and subsequent decoding. ')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--positions', default=POSITIONS)
    p.add_argument('--context', type=int, default=16384)
    p.add_argument('--chunk-size', type=int, default=1024)
    p.add_argument('--cache-gib', default='3.5')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--forwards', type=int, default=4,
                   help='Independent fixed-position forwards per repetition, not a rollout')
    p.add_argument('--profile-positions', default=PROFILE_POSITIONS,
                   help='Comma-separated subset of positions; empty disables profiles')
    p.add_argument('--max-seconds', type=float, default=1200)
    p.add_argument('--compare', choices=('none', 'batched', 'residency'), default='none')
    p.add_argument('--kv-cache-mib', type=int, default=0,
                   help='Total bounded FP32 active KV cache budget across all QSA layers')
    p.add_argument('--cpu-workers', type=int, default=19)
    p.add_argument('--host-state-budget-gib', type=float, default=24)
    p.add_argument('--qsa-state-storage', choices=('host',), default='host')
    return p


def position_list(text):
    return [int(v.strip()) for v in text.split(',')] if text.strip() else []


def graphs(model):
    return {str(i): segment.graph_statistics() for i, segment in
            getattr(model, '_qsa_block_segments', {}).items()}


def state_metadata(state):
    """JSON scalars only: do not retain state/array owners in the report."""
    return dict(identity=id(state), length=state.length, max_length=state.max_length,
                failed=state.failed, reserved_bytes=state.reserved_bytes,
                host_reserved_bytes=state.host_reserved_bytes,
                device_reserved_bytes=state.device_reserved_bytes,
                qsa={str(i): dict(length=s.length, storage=s.qsa_state_storage,
                    staged_prefix_length=s.staged_prefix_length,
                    gpu_kv=(s.gpu_kv.statistics() if getattr(s, 'gpu_kv', None) is not None else None),
                    arrays={name: dict(shape=list(a.shape), bytes=int(a.nbytes),
                                       identity=id(a))
                            for name in ('keys', 'values', 'raw_index', 'pooled',
                                         'staged_keys', 'staged_values')
                            if (a := getattr(s, name)) is not None})
                     for i, s in state.qsa.items()})


class DecodeTrace(PrefillTrace):
    """Reuse event/span helpers, but report inclusive, overlapping decode scopes."""
    def __init__(self, model, cp):
        super().__init__(model, cp)
        self.inclusive_wall = Counter()
        self.logical = Counter()
        self.known_sync = Counter()
        self.attention_hook = False

    def observed(self, name, fn):
        timed = self.timed(name, fn, gpu=True)
        def call(*args, **kwargs):
            start = time.perf_counter()
            try:
                return timed(*args, **kwargs)
            finally:
                self.inclusive_wall[name] += time.perf_counter()-start
        return call

    @contextmanager
    def installed(self):
        from mini_llm.external import qwen4exp_attention as qa, qwen4exp_hoststate as hs
        from mini_llm.external.qwen4exp_qsa_block_graph import Qwen4ExpQSABlockGraph
        with ExitStack() as patches:
            def wrap(owner, name, fn):
                patches.enter_context(patch.object(owner, name, fn))
            for name in ('step', '_project', '_rotate'):
                wrap(qa.Qwen4ExpAttention, name,
                     self.observed('qsa.'+name, getattr(qa.Qwen4ExpAttention, name)))
            for name in ('block_scores', 'gather', 'commit'):
                original = getattr(hs, name)
                def host_call(*args, _fn=original, _name=name, **kwargs):
                    result = _fn(*args, **kwargs)
                    if _name == 'commit':
                        self.known_sync['hs.commit.explicit_stream_sync'] += 1
                    return result
                wrap(hs, name, self.observed('hs.'+name, host_call))
            upload, copy_rows, download, select = hs.upload, hs._copy_rows, hs.asnumpy, qa.select_cells
            def host_upload(value):
                if not isinstance(value, self.cp.ndarray):
                    self.qsa_payload['hs.upload_h2d'] += int(value.nbytes)
                result = upload(value)
                self.known_sync['hs.upload.explicit_stream_sync'] += 1
                return result
            def host_copy(source, target):
                if not isinstance(source, self.cp.ndarray):
                    self.qsa_payload['hs._copy_rows_h2d'] += int(source.nbytes)
                result = copy_rows(source, target)
                self.known_sync['hs._copy_rows.explicit_stream_sync'] += 1
                return result
            def host_download(value):
                if isinstance(value, self.cp.ndarray):
                    self.qsa_payload['hs.asnumpy_d2h'] += int(value.nbytes)
                return download(value)
            def host_select(scores, width, policy='ggml_cpu'):
                self.logical['selection_calls'] += 1
                self.logical['selection_score_cells'] += int(scores.size)
                self.logical['selected_cells'] += int(width)
                self.qsa_payload['select_cells_scores_d2h'] += int(scores.nbytes)
                result = select(scores, width, policy)
                self.qsa_payload['select_cells_ids_h2d'] += int(result.nbytes)
                return result
            wrap(hs, 'upload', self.observed('hs.upload', host_upload))
            wrap(hs, '_copy_rows', self.observed('hs._copy_rows', host_copy))
            wrap(hs, 'asnumpy', self.observed('hs.asnumpy', host_download))
            wrap(qa, 'select_cells', self.observed('qa.select_cells', host_select))
            self.attention_hook = hasattr(qa, 'sparse_attention_context')
            if self.attention_hook:
                attention = qa.sparse_attention_context
                def attention_call(q, qg, selected_keys, selected_values, scale):
                    self.logical['attention_query_heads'] += int(q.shape[0])
                    if os.environ['MINI_LLM_QSA_SPARSE_DECODE'] == '0':
                        self.logical['reference_attention_cublas_ops_logical'] += 2*int(q.shape[0])
                    return attention(q, qg, selected_keys, selected_values, scale)
                wrap(qa, 'sparse_attention_context',
                     self.observed('qa.sparse_attention_context', attention_call))
            # Forward-level events are outside capture; do not insert events into
            # a complete-block graph's captured _enqueue body.
            wrap(Qwen4ExpQSABlockGraph, 'forward', self.observed(
                'qsa.complete_block_forward', Qwen4ExpQSABlockGraph.forward))
            yield self

    def summary(self, wall_seconds):
        event_ms = Counter()
        for name, start, end in self.stage_events:
            event_ms[name] += float(self.cp.cuda.get_elapsed_time(start, end))
        return dict(profiled_wall_seconds=wall_seconds,
                    inclusive_host_wall_seconds=dict(self.inclusive_wall),
                    exclusive_host_wall_seconds=dict(self.wall), calls=dict(self.calls),
                    inclusive_cuda_event_span_ms=dict(event_ms),
                    known_qsa_payload_bytes=dict(self.qsa_payload),
                    known_explicit_hoststate_sync_calls=dict(self.known_sync),
                    logical_operations=dict(self.logical), actual_cuda_kernel_launch_count=None,
                    sparse_attention_hook_available=self.attention_hook,
                    notes=[
                        'Inclusive scopes overlap: do not sum events/wall across nested scopes or streams.',
                        'Profiled timings include wrapper/event overhead and are not measured-trial timings.',
                        'Payload counts cover named helpers only, not all bus traffic or implicit CUDA scalars.',
                        'Sync counts cover explicit hs helper synchronization, not implicit asnumpy/scalar fences.',
                        'Reference cuBLAS operations are two logical matvecs per query head, not measured launches.',
                        'Captured graph internals may bypass step/projection hooks; complete-block forward and graph counters are reported.',
                        'Missing sparse_attention_context means inline attention is unobserved, not zero-cost.'
                    ])


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        positions = position_list(args.positions)
        profile_positions = position_list(args.profile_positions)
        if not positions or positions != sorted(set(positions)) or min(positions) < 1:
            raise ValueError('positions must be positive, distinct and increasing')
        if len(profile_positions) != len(set(profile_positions)) or not set(profile_positions) <= set(positions):
            raise ValueError('profile-positions must be a distinct subset of positions')
        if not max(positions)+1 <= args.context <= 262144:
            raise ValueError('context must fit every starting position plus one token, and be <=262144')
        if min(args.repeats, args.forwards, args.chunk_size, args.cpu_workers) < 1:
            raise ValueError('repeats, forwards, chunk-size and workers must be positive')
        if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
            raise ValueError('max-seconds must be finite and positive')
        if not math.isfinite(args.host_state_budget_gib) or args.host_state_budget_gib <= 0:
            raise ValueError('host-state-budget-gib must be finite and positive')
        if args.output.exists() or args.output.with_suffix(args.output.suffix+'.tmp').exists():
            raise ValueError('output must be a new path (including its temporary report path)')
        if args.kv_cache_mib < 0 or (args.compare == 'residency' and args.kv_cache_mib == 0):
            raise ValueError('residency comparison requires a positive --kv-cache-mib')
        options = production_options(args, [args.chunk_size])
    except (ValueError, argparse.ArgumentTypeError) as exc:
        p.error(str(exc))
    for key, value in BEST_ENV.items():
        os.environ.setdefault(key, value)
    os.environ.update(MINI_LLM_Q8_ROW_TILE='4', MINI_LLM_PREFILL_EXPERTS='triton',
                      MINI_LLM_QSA_SPARSE_PREFILL='batched', MINI_LLM_QSA_SPARSE_DECODE='0',
                      MINI_LLM_QSA_KV_GPU_MIB=str(args.kv_cache_mib))
    if os.environ.get('MINI_LLM_NATIVE_PREFILL_PIPELINE') != '0':
        p.error('requires Python orchestration: MINI_LLM_NATIVE_PREFILL_PIPELINE=0')
    if os.environ.get('MINI_LLM_TOKEN_GRAPH') != '0':
        p.error('requires MINI_LLM_TOKEN_GRAPH=0 for scoped decode observation')
    sources = [
        'scripts/benchmark_qwen4exp_decode_transition.py',
        'scripts/profile_qwen4exp_prefill.py', 'scripts/validate_qwen4exp_prefill.py',
        'apps/experimental/qwen4exp/serve_qwen4exp.py', 'mini_llm/external/qwen4exp_model.py',
        'mini_llm/external/qwen4exp_attention.py', 'mini_llm/external/qwen4exp_hoststate.py',
        'mini_llm/external/qwen4exp_prompt_checkpoint.py',
        'mini_llm/external/qwen4exp_qsa_block_graph.py',
        'mini_llm/ops/qsa_sparse_prefill_gpu.py', 'mini_llm/ops/mixed_q8_gpu.py',
        'mini_llm/ops/triton_prefill_experts.py']
    report = dict(status='running', arguments={**vars(args), 'output': str(args.output)},
                  options=options, positions=positions, profile_positions=profile_positions,
                  source_sha256={name: digest((ROOT/name).read_bytes()) for name in sources},
                  environment={k:v for k,v in os.environ.items()
                               if k.startswith(('MINI_LLM_', 'CUDA_', 'HIP_', 'OMP_', 'GGML_'))},
                  cache_history=[], advances=[], cold_initialization=[], warmups=[],
                  trials=[], profiles=[], equality={},
                  timing_contract='Each decode_one([1]) starts at the exact checkpoint length; restore/hash/resource collection are outside timing.',
                  deadline_contract='Cooperative checks between operations; cannot interrupt an in-flight GPU/model call.')
    write_report(args.output, report)
    deadline = time.monotonic()+args.max_seconds
    modes = (['host', 'resident'] if args.compare == 'residency' else
             ['0', 'batched'] if args.compare == 'batched' else ['0'])
    def check_deadline():
        if time.monotonic() >= deadline:
            raise TimeoutError('bounded experiment deadline reached')
    try:
        import numpy as np
        from mini_llm.backend import BACKEND_NAME, xp as cp, asnumpy
        from mini_llm.external.gguf_tokenizer import load_gguf_tokenizer
        from mini_llm.external.qwen4exp_chat import ChatSession
        from mini_llm.external.qwen4exp_model import Qwen4ExpGGUFModel
        from mini_llm.external.qwen4exp_prompt_checkpoint import PromptCheckpoint
        if BACKEND_NAME != 'cupy':
            raise RuntimeError('requires MINI_LLM_BACKEND=cupy; CPU fallback is not a benchmark')
        device = cp.cuda.runtime.getDevice()
        properties = cp.cuda.runtime.getDeviceProperties(device)
        name = properties['name']
        report['gpu'] = dict(device=device, name=name.decode() if isinstance(name, bytes) else name,
                             compute_capability=cp.cuda.Device(device).compute_capability,
                             free_total_bytes=list(cp.cuda.runtime.memGetInfo()),
                             cupy_version=cp.__version__, numpy_version=np.__version__,
                             runtime_version=cp.cuda.runtime.runtimeGetVersion(),
                             driver_version=cp.cuda.runtime.driverGetVersion(),
                             is_hip=bool(cp.cuda.runtime.is_hip))
        report['resources_before_open'] = resources()
        with Qwen4ExpGGUFModel.open(args.model, **options) as model:
            state = checkpoint = None
            state_ref = checkpoint_ref = None
            try:
                report['expert_arena'] = model.expert_executor.reserve_device_slots()
                report['memory_plan'] = model.plan
                tokenizer = load_gguf_tokenizer(model.weights.store.metadata,
                                                vocab_size=model.config.vocab_size)
                text = TEXT * (max(positions)//8+1)
                tokens = tokenizer.encode(text).ids
                while len(tokens) < max(positions):
                    if not tokens:
                        raise RuntimeError('tokenizer produced no prompt tokens')
                    text *= 2
                    tokens = tokenizer.encode(text).ids
                tokens = tokens[:max(positions)]
                report['tokens'] = tokens
                report['token_sha256'] = digest(np.asarray(tokens, np.int64).tobytes())
                report['prompt_text'] = TEXT
                report['cache_history'].append(dict(stage='before_ready_warmup',
                                                     placement=placement(model.expert_executor)))
                check_deadline()
                session = ChatSession(model, tokenizer, args.context, prefill_chunk_size=0)
                try:
                    with MemorySampler(cp) as memory:
                        started = time.perf_counter()
                        for _ in session.generate('Reply with the single word: ready', 16):
                            pass
                        cp.cuda.get_current_stream().synchronize()
                    report['ready_warmup'] = dict(stats=dict(session.last_stats),
                        wall_seconds=time.perf_counter()-started, memory=memory.summary())
                finally:
                    session.reset()
                    del session
                retire(model, cp)
                model.expert_executor.cache.set_admission_budget(0)
                frozen = placement(model.expert_executor)
                report['cache_history'].append(dict(stage='frozen_after_ready16', placement=frozen))
                write_report(args.output, report)
                check_deadline()
                state = model.create_generation_state(max_length=args.context)
                state_ref = weakref.ref(state)
                report['initial_state'] = state_metadata(state)
                logits = None
                expected_hashes = {}

                def cache_record(stage):
                    value = placement(model.expert_executor)
                    if value != frozen:
                        raise RuntimeError('Frozen full expert placement changed: '+stage)
                    # The full frozen inventory is retained once above. Repeating
                    # thousands of pointers in every sample makes incremental
                    # JSON serialization dominate a long experiment.
                    compact = dict(admission_limit=value['admission_limit'],
                                   promotions=value['promotions'], evictions=value['evictions'],
                                   resident_count=len(value['residents']),
                                   resident_bytes=sum(entry[2] for entry in value['residents']),
                                   exact_frozen_inventory_match=True)
                    report['cache_history'].append(dict(stage=stage, placement=compact))
                    return compact

                def restore(prefix):
                    check_deadline()
                    if state.length not in (len(prefix), len(prefix)+1):
                        raise RuntimeError('fixed-position trial advanced beyond one token')
                    consumed = prefix+[1] if state.length == len(prefix)+1 else prefix
                    restored = checkpoint.restore(state, prefix, consumed=consumed)
                    if restored is None or state.length != len(prefix):
                        raise RuntimeError('prompt checkpoint restore rejected exact prefix')
                    # Restore invalidates derived prefix staging. Reconstruct
                    # an all-cell starting cache outside the timed forward, so
                    # rollback traffic is not mistaken for normal decode cost.
                    from mini_llm.external import qwen4exp_hoststate as hs
                    for layer, qstate in state.qsa.items():
                        config = model.blocks[layer].mixer.config
                        if qstate.length <= config.index_topk + config.block_size - 1:
                            hs.stage_prefix(qstate, qstate.length)
                        hs.gpu_kv_prepare(qstate, qstate.length)
                    # Restore can enqueue copies; none may spill into timed work.
                    cp.cuda.get_current_stream().synchronize()

                def forward(prefix, mode, phase, repetition=None, index=None):
                    os.environ['MINI_LLM_QSA_SPARSE_DECODE'] = 'batched' if args.compare == 'residency' else mode
                    os.environ['MINI_LLM_QSA_KV_GPU_ACTIVE'] = '0' if mode == 'host' else '1'
                    restore(prefix)
                    before_cache = cache_record(f'{len(prefix)}:{phase}:{mode}:before')
                    before = resources()
                    before_state = state_metadata(state)
                    before_graphs = graphs(model)
                    counters = dict(model.expert_executor.counters)
                    trace = DecodeTrace(model, cp) if phase == 'profile' else None
                    with MemorySampler(cp) as memory:
                        with (trace.installed() if trace else ExitStack()):
                            cp.cuda.get_current_stream().synchronize()
                            started = time.perf_counter()
                            output = model.decode_one([1], state)
                            cp.cuda.get_current_stream().synchronize()
                            elapsed = time.perf_counter()-started
                    after = resources()
                    # Native device-plan statistics are flushed outside timing.
                    statistics = model.expert_executor.statistics()
                    host = asnumpy(output)
                    value = dict(position=len(prefix), mode=mode, phase=phase,
                        repetition=repetition, forward=index, seconds=elapsed,
                        logits_sha256=digest(host.tobytes()), logits_shape=list(host.shape),
                        logits_dtype=str(host.dtype), resources_before=before, resources_after=after,
                        major_fault_delta=after['major_faults']-before['major_faults'],
                        minor_fault_delta=after['minor_faults']-before['minor_faults'],
                        memory_samples=memory.summary(), state_before=before_state,
                        state_after=state_metadata(state), cache_before=before_cache,
                        cache_after=cache_record(f'{len(prefix)}:{phase}:{mode}:after'),
                        qsa_graphs_before=before_graphs, qsa_graphs_after=graphs(model),
                        counter_delta={k:int(v-counters.get(k,0)) for k,v in model.expert_executor.counters.items()},
                        device_statistics=statistics['device'],
                        cuda_free_total_bytes=list(cp.cuda.runtime.memGetInfo()))
                    if trace:
                        value['profile'] = trace.summary(elapsed)
                    destination = {'cold':'cold_initialization', 'warmup':'warmups',
                                   'trial':'trials', 'profile':'profiles'}[phase]
                    report[destination].append(value)
                    hashes = expected_hashes.setdefault(len(prefix), set())
                    hashes.add(value['logits_sha256'])
                    report['equality'][str(len(prefix))] = dict(
                        bitwise_hash_equal=len(hashes)==1, observed_hashes=sorted(hashes))
                    write_report(args.output, report)
                    if state.length != len(prefix)+1:
                        raise RuntimeError('decode_one did not commit exactly one token')
                    if len(hashes) != 1:
                        raise RuntimeError(f'Bitwise logits mismatch at starting position {len(prefix)}')
                    return value

                for pos in positions:
                    check_deadline()
                    # The preceding position is restored before extending its
                    # canonical token prefix, never extended with the probe [1].
                    if checkpoint is not None:
                        restore(tokens[:checkpoint.length])
                        checkpoint = None
                    os.environ['MINI_LLM_QSA_SPARSE_DECODE'] = '0'
                    start_length = state.length
                    before = resources()
                    before_cache = cache_record(f'advance:{start_length}:{pos}:before')
                    with MemorySampler(cp) as memory:
                        started = time.perf_counter()
                        logits = model.prefill(tokens[state.length:pos], state,
                                               chunk_size=args.chunk_size)
                        cp.cuda.get_current_stream().synchronize()
                        advance_seconds = time.perf_counter()-started
                    if state.length != pos:
                        raise RuntimeError('prefill did not reach exact requested starting length')
                    prefix = tokens[:pos]
                    checkpoint = PromptCheckpoint.capture(state, prefix, logits)
                    if checkpoint is None:
                        raise RuntimeError('actual generation state did not support prompt checkpoint')
                    checkpoint_ref = weakref.ref(checkpoint)
                    report['advances'].append(dict(start_length=start_length, end_length=pos,
                        seconds=advance_seconds, resources_before=before, resources_after=resources(),
                        memory_samples=memory.summary(), cache_before=before_cache,
                        cache_after=cache_record(f'advance:{pos}:after'),
                        checkpoint_host_array_bytes=checkpoint.host_array_bytes,
                        state=state_metadata(state)))
                    write_report(args.output, report)
                    # First decode per policy/position is separate: may include
                    # compilation, plan initialization or capture. Not a cold GPU.
                    for mode in modes:
                        forward(prefix, mode, 'cold')
                    for mode in modes:
                        for index in range(2):
                            forward(prefix, mode, 'warmup', index=index)
                    for repetition in range(args.repeats):
                        order = modes if repetition % 2 == 0 else modes[::-1]
                        for mode in order:
                            for index in range(args.forwards):
                                forward(prefix, mode, 'trial', repetition, index)
                    if pos in profile_positions:
                        for mode in modes:
                            forward(prefix, mode, 'profile')
                    restore(prefix)
                    print(f'position={pos} complete; independent forwards, hashes equal', flush=True)
                report['final_state'] = state_metadata(state)
            finally:
                # Reports/weakrefs/checkpoints must not pin a second full state.
                checkpoint = None
                state = None
                logits = None
                cp.cuda.get_current_stream().synchronize()
                import gc
                gc.collect()
                report['retirement'] = dict(
                    state_weakref_alive=bool(state_ref and state_ref() is not None),
                    checkpoint_weakref_alive=bool(checkpoint_ref and checkpoint_ref() is not None),
                    registered_states=len(model._states))
                if not model._states:
                    retire(model, cp)
                    report['retirement']['retired'] = True
                elif sys.exc_info()[0] is None:
                    raise RuntimeError('state still retained before final retirement')
                else:
                    report['retirement']['retired'] = False
                    report['retirement']['note'] = 'Failing traceback may retain state; no second state allocated.'
                write_report(args.output, report)
        report['status'] = 'completed'
    except Exception as exc:
        report['status'] = 'error'
        report['error'] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        print(report['error']['traceback'], file=sys.stderr)
    report['resources_final'] = resources()
    write_report(args.output, report)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
