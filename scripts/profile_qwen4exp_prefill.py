#!/usr/bin/env python3
"""Bounded full-checkpoint Python prefill diagnosis and interleaved policy A/B.

Profiling uses scoped observation-only wrappers. CUDA event spans on different
streams overlap and are NOT added to host wall time. Uninstrumented A/B trials
are separate from profiles. No cache eviction, page-cache dropping or decoder
backend replacement is performed.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apps.experimental.qwen4exp.serve_qwen4exp import BEST_ENV, MODEL
from scripts.validate_qwen4exp_prefill import production_options, placement, retire, write_report


def resources():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    def fields(path, wanted):
        result = {}
        for line in Path(path).read_text().splitlines():
            parts = line.replace(':', '').split()
            if parts and parts[0] in wanted:
                result[parts[0]] = int(parts[1])
        return result
    return dict(major_faults=usage.ru_majflt, minor_faults=usage.ru_minflt,
                process_kib=fields('/proc/self/status', {'VmRSS', 'VmSwap', 'RssAnon', 'RssFile'}),
                memory_kib=fields('/proc/meminfo', {'MemAvailable', 'SwapFree'}),
                vmstat=fields('/proc/vmstat', {'pswpin', 'pswpout'}))


def digest(value):
    return hashlib.sha256(value).hexdigest()


class MemorySampler:
    def __init__(self, gpu=None):
        self.gpu = gpu
        self.device = gpu.cuda.runtime.getDevice() if gpu is not None else None

    def __enter__(self):
        self.samples = []
        self.stop = threading.Event()
        def sample():
            if self.gpu is not None:
                self.gpu.cuda.Device(self.device).use()
            while not self.stop.is_set():
                value = resources()
                if self.gpu is not None:
                    free, total = self.gpu.cuda.runtime.memGetInfo()
                    value['gpu_used_bytes'] = total-free
                self.samples.append(value)
                self.stop.wait(.1)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()

    def summary(self):
        return dict(samples=len(self.samples),
                    sampled_peak_gpu_used_bytes=max((s.get('gpu_used_bytes', 0) for s in self.samples), default=0),
                    min_available_kib=min((s['memory_kib']['MemAvailable'] for s in self.samples), default=None),
                    max_rss_kib=max((s['process_kib']['VmRSS'] for s in self.samples), default=None),
                    max_anon_kib=max((s['process_kib']['RssAnon'] for s in self.samples), default=None),
                    max_swap_kib=max((s['process_kib']['VmSwap'] for s in self.samples), default=None))


class PrefillTrace:
    def __init__(self, model, cp):
        self.model, self.cp = model, cp
        self.wall = Counter()
        self.calls = Counter()
        self.events = []
        self.stage_events = []
        self.projection_events = []
        self.stack = []
        self.main_thread = threading.get_ident()
        self.kernel_calls = Counter()
        self.policy_calls = Counter()
        self.qsa_payload = Counter()
        self.sources = Counter()
        self.matrix_copies = Counter()
        self.source_addresses = {}
        self.layer_call = -1
        self.ready_events = {}
        self.pending_ready = None
        self.memmove_seconds = 0.
        self.memmove_lock = threading.Lock()

    @contextmanager
    def span(self, name):
        start = time.perf_counter()
        entry = [name, start, 0.]
        self.stack.append(entry)
        self.calls[name] += 1
        try:
            yield
        finally:
            elapsed = time.perf_counter()-start
            self.stack.pop()
            self.wall[name] += elapsed-entry[2]
            if self.stack:
                self.stack[-1][2] += elapsed

    def timed(self, name, fn, gpu=False):
        def call(*args, **kwargs):
            start = self.event() if gpu else None
            try:
                with self.span(name):
                    return fn(*args, **kwargs)
            finally:
                if gpu:
                    end = self.event()
                    self.stage_events.append((name, start, end))
                    if name == 'dense_projection' and fn.__name__ == '_project':
                        weight = getattr(self.model.weights, 'device', {}).get(args[2])
                        self.projection_events.append((args[2], getattr(weight, 'quant_type', 'callback'),
                                                       start, end))
        return call

    def event(self, stream=None):
        event = self.cp.cuda.Event()
        event.record(stream or self.cp.cuda.get_current_stream())
        return event

    @contextmanager
    def installed(self):
        from concurrent.futures import Future, ThreadPoolExecutor
        from mini_llm.external import qwen4exp_prefill as prefill
        from mini_llm.ops import triton_prefill_experts as triton_experts
        from mini_llm.ops import prefill_experts
        from mini_llm.ops.router_inference import RouterInference
        from mini_llm.external.qwen4exp_hyperconnection import Qwen4ExpHyperConnection
        executor = self.model.expert_executor
        with ExitStack() as patches:
            def wrap(owner, name, replacement):
                patches.enter_context(patch.object(owner, name, replacement))
            from mini_llm.ops.native_prefill_pipeline import NativePrefillPipeline
            wrap(NativePrefillPipeline, 'begin_chunk', self.timed('native_pipeline_prepare', NativePrefillPipeline.begin_chunk))
            wrap(NativePrefillPipeline, 'run', self.timed('native_pipeline_run', NativePrefillPipeline.run, gpu=True))
            wrap(NativePrefillPipeline, 'end_chunk', self.timed('native_pipeline_retire', NativePrefillPipeline.end_chunk))
            for name, category in (('_initialize_chunk', 'embedding_chunk'), ('_ple_chunk', 'ple_chunk'),
                                   ('_hc_read', 'dense_hyperconnection'),
                                   ('_project', 'dense_projection'),
                                   ('_project_singletons', 'dense_projection'),
                                   ('_recurrent', 'gated_deltanet'), ('_qsa', 'qsa'),
                                   ('_moe', 'routing_shared_other')):
                wrap(prefill, name, self.timed(category, getattr(prefill, name), gpu=True))
            wrap(RouterInference, 'forward', self.timed('router', RouterInference.forward, gpu=True))
            wrap(Qwen4ExpHyperConnection, 'write', self.timed('dense_hyperconnection', Qwen4ExpHyperConnection.write, gpu=True))
            from mini_llm.ops import gated_delta_prefill
            wrap(gated_delta_prefill, 'try_chunk', self.timed('delta_chunk_core', gated_delta_prefill.try_chunk, gpu=True))
            routed = prefill._routed
            def routed_call(*args, **kwargs):
                self.layer_call += 1
                self.policy_calls['requested_'+os.environ.get('MINI_LLM_PREFILL_EXPERTS', 'decode')] += 1
                with self.span('expert_orchestration'):
                    return routed(*args, **kwargs)
            wrap(prefill, '_routed', routed_call)
            def policy_wrapper(name, fn):
                def call(*args, **kwargs):
                    self.policy_calls[name+'_attempts'] += 1
                    value = fn(*args, **kwargs)
                    self.policy_calls[name+('_ineligible' if value is None else '_executed')] += 1
                    return value
                return call
            wrap(triton_experts, 'try_triton_prefill_experts', policy_wrapper('triton', triton_experts.try_triton_prefill_experts))
            wrap(prefill_experts, 'try_prefill_experts', policy_wrapper('grouped_or_stream', prefill_experts.try_prefill_experts))
            from mini_llm.ops import qsa_prefill_gpu, qsa_sparse_prefill_gpu, mixed_q8_gpu
            wrap(qsa_prefill_gpu, 'try_qsa_chunk', self.timed('qsa_all_cell_dispatch',
                 policy_wrapper('qsa_all_cell', qsa_prefill_gpu.try_qsa_chunk), gpu=True))
            wrap(qsa_sparse_prefill_gpu, 'try_sparse_qsa_chunk', self.timed('qsa_sparse_dispatch',
                 policy_wrapper('qsa_sparse', qsa_sparse_prefill_gpu.try_sparse_qsa_chunk), gpu=True))
            for name, category in (('score_batch', 'qsa_index_selection_scores'),
                                   ('select_batch', 'qsa_index_selection_heap'),
                                   ('gather_batch', 'qsa_kv_gather'),
                                   ('selected_attention_batched', 'qsa_batched_attention')):
                wrap(qsa_sparse_prefill_gpu, name, self.timed(category, getattr(qsa_sparse_prefill_gpu, name), gpu=True))
            wrap(qsa_sparse_prefill_gpu._AttentionBatchGraph, '__init__',
                 self.timed('qsa_graph_build', qsa_sparse_prefill_gpu._AttentionBatchGraph.__init__))
            wrap(qsa_sparse_prefill_gpu._AttentionBatchGraph, 'forward',
                 self.timed('qsa_graph_replay', qsa_sparse_prefill_gpu._AttentionBatchGraph.forward, gpu=True))
            from mini_llm.external.qwen4exp_attention import Qwen4ExpAttention
            from mini_llm.external import qwen4exp_hoststate as hs, qwen4exp_attention as qa
            hs_upload, copy_rows, download, select = hs.upload, hs._copy_rows, hs.asnumpy, qa.select_cells
            def host_upload(value):
                if not isinstance(value, self.cp.ndarray):
                    self.qsa_payload['host_helper_h2d'] += value.nbytes
                return hs_upload(value)
            def host_copy(source, target):
                if not isinstance(source, self.cp.ndarray):
                    self.qsa_payload['host_helper_h2d'] += source.nbytes
                return copy_rows(source, target)
            def host_download(value):
                if isinstance(value, self.cp.ndarray):
                    self.qsa_payload['host_helper_d2h'] += value.nbytes
                return download(value)
            def host_select(scores, width, policy='ggml_cpu'):
                self.qsa_payload['selection_scores_d2h'] += scores.nbytes
                result = select(scores, width, policy)
                self.qsa_payload['selection_ids_h2d'] += result.nbytes
                return result
            wrap(hs, 'upload', host_upload)
            wrap(hs, '_copy_rows', host_copy)
            wrap(hs, 'asnumpy', host_download)
            wrap(qa, 'select_cells', host_select)
            attention_forward = Qwen4ExpAttention.forward
            def attention_fallback(attention, hidden, *args, **kwargs):
                self.policy_calls['qsa_sequential_calls'] += 1
                self.policy_calls['qsa_sequential_rows'] += hidden.shape[0]
                return attention_forward(attention, hidden, *args, **kwargs)
            wrap(Qwen4ExpAttention, 'forward', attention_fallback)
            dense_module = mixed_q8_gpu.module
            observer = self
            class DenseModuleView:
                def __init__(self, module):
                    self.module = module
                def get_function(self, name):
                    function = self.module.get_function(name)
                    def call(*args, **kwargs):
                        start = observer.event()
                        result = function(*args, **kwargs)
                        observer.events.append(('dense_'+name, start, observer.event()))
                        observer.kernel_calls['dense_'+name] += 1
                        return result
                    return call
            wrap(mixed_q8_gpu, 'module', lambda *args, **kwargs: DenseModuleView(dense_module(*args, **kwargs)))
            original_source = executor.cpu_source_weights
            def source(key, *args, **kwargs):
                with self.span('expert_source_resolution'):
                    trio = original_source(key, *args, **kwargs)
                    identity = (self.layer_call, key.layer_id, key.expert_id)
                    self.sources[identity] += 1
                    for index, weight in enumerate(trio):
                        self.source_addresses[int(weight.data.ctypes.data)] = (identity, index)
                    return trio
            wrap(executor, 'cpu_source_weights', source)
            launch = triton_experts._launch
            def kernel(kernel, grid, *args, **kwargs):
                name = kernel.__name__
                start = self.event()
                if self.pending_ready is not None:
                    self.events.append(('weight_ready_and_d2d_gap', self.pending_ready, start))
                    self.pending_ready = None
                with self.span('expert_kernel_issue'):
                    result = launch(kernel, grid, *args, **kwargs)
                end = self.event()
                self.events.append((name, start, end))
                self.kernel_calls[name] += 1
                return result
            wrap(triton_experts, '_launch', kernel)
            ring_type = triton_experts._StageRing
            wrap(ring_type, '__init__', self.timed('expert_workspace_allocation', ring_type.__init__))
            upload = ring_type.upload
            def upload_call(ring, slot):
                self.pending_ready = self.event()
                # Exclude device slot ownership wait from the H2D event span.
                if ring.device_used[slot]:
                    ring.device_stream.wait_event(ring.consumed[slot])
                start = self.event(ring.device_stream)
                with self.span('expert_h2d_issue'):
                    result = upload(ring, slot)
                end = self.event(ring.device_stream)
                self.events.append(('h2d_copy_stream_span', start, end))
                return result
            wrap(ring_type, 'upload', upload_call)
            move = ring_type.memmove
            def memmove(ring, slot, src, nbytes, offset):
                start = time.perf_counter()
                result = move(ring, slot, src, nbytes, offset)
                with self.memmove_lock:
                    self.memmove_seconds += time.perf_counter()-start
                    identity, matrix = self.source_addresses[src]
                    self.matrix_copies[identity+(matrix,)] += 1
                return result
            wrap(ring_type, 'memmove', memmove)
            future_result = Future.result
            def result(future, *args, **kwargs):
                if threading.get_ident() != self.main_thread:
                    return future_result(future, *args, **kwargs)
                with self.span('host_future_wait'):
                    return future_result(future, *args, **kwargs)
            wrap(Future, 'result', result)
            wrap(ThreadPoolExecutor, 'shutdown', self.timed('host_pool_shutdown', ThreadPoolExecutor.shutdown))
            wrap(triton_experts, 'asnumpy', self.timed('expert_route_d2h', triton_experts.asnumpy))
            yield self

    def summary(self, wall_seconds):
        milliseconds = Counter()
        for name, start, end in self.events:
            milliseconds[name] += float(self.cp.cuda.get_elapsed_time(start, end))
        stages = Counter()
        for name, start, end in self.stage_events:
            stages[name] += float(self.cp.cuda.get_elapsed_time(start, end))
        projections = Counter()
        for name, kind, start, end in self.projection_events:
            projections[kind+':'+name.split('.', 2)[-1]] += float(self.cp.cuda.get_elapsed_time(start, end))
        entries = [dict(layer_call=key[0], layer=key[1], expert=key[2],
                        source_resolutions=count,
                        matrix_transfer_counts=[self.matrix_copies[key+(i,)] for i in range(3)])
                   for key, count in sorted(self.sources.items())]
        return dict(exclusive_host_wall_seconds=dict(self.wall), host_calls=dict(self.calls),
                    unclassified_host_wall_seconds=wall_seconds-sum(self.wall.values()),
                    cuda_event_span_ms=dict(milliseconds),
                    inclusive_compute_stream_stage_ms=dict(stages),
                    projection_stream_span_ms=dict(projections),
                    kernel_calls=dict(self.kernel_calls),
                    policy_calls=dict(self.policy_calls), qsa_observed_payload_bytes=dict(self.qsa_payload),
                    missing_experts=entries,
                    unique_missing_layer_experts=len({key[1:] for key in self.sources}),
                    missing_expert_chunk_groups=len(entries),
                    max_transfers_per_missing_matrix=max(self.matrix_copies.values(), default=0),
                    host_memmove_worker_seconds=self.memmove_seconds,
                    notes=['Exclusive host wall categories partition the observed host timeline; asynchronous device time may surface at later synchronization.',
                           'CUDA spans are stream-local intervals, not CUPTI kernel-active time. They include issue gaps and must not be added across streams or to wall time.',
                           'weight_ready_and_d2d_gap includes exposed H2D wait, D2D and CPU issue delay after host fill; future waits are reported separately.',
                           'host_memmove_worker_seconds is summed overlapping worker time, not wall latency.'])


def _phase_restore_state(executor, cache_placement):
    """Restorable ownership, excluding cumulative promotion/eviction counters."""
    return dict(admission_limit=cache_placement['admission_limit'],
                residents=cache_placement['residents'],
                device_budget_bytes=int(executor.cache.device_budget_bytes),
                resident_device_bytes=int(executor.resident_device_bytes))


def _phase_restore_diff(expected, actual):
    diff = {}
    for key in expected:
        if expected[key] == actual[key]:
            continue
        if key == 'residents':
            before, after = expected[key], actual[key]
            entries = []
            for index in range(max(len(before), len(after))):
                a = before[index] if index < len(before) else None
                b = after[index] if index < len(after) else None
                if a != b:
                    entries.append(dict(index=index, expected=repr(a)[:256], actual=repr(b)[:256]))
                    if len(entries) == 3:
                        break
            diff[key] = dict(expected_count=len(before), actual_count=len(after), first_differences=entries)
        else:
            diff[key] = dict(expected=expected[key], actual=actual[key])
    return diff


def run_trial(model, tokens, chunk_size, cp, asnumpy, decode_count, context, profile=False,
              *, decode_phase=None):
    """Fresh-state trial; optional phase transition is outside measured intervals."""
    state = None
    phase_entered = False
    result = None
    executor = model.expert_executor
    before_place = placement(executor)
    before_restore = _phase_restore_state(executor, before_place) if decode_phase is not None else None
    before = resources()
    counters = dict(executor.counters)
    trace = PrefillTrace(model, cp) if profile else None
    try:
        state = model.create_generation_state(max_length=context)
        cp.cuda.get_current_stream().synchronize()
        with MemorySampler(cp) as memory:
            with (trace.installed() if profile else ExitStack()):
                started = time.perf_counter()
                logits = model.prefill(tokens, state, chunk_size=chunk_size)
                cp.cuda.get_current_stream().synchronize()
                seconds = time.perf_counter()-started
        after = resources()
        result = dict(prefill_seconds=seconds, tokens=len(tokens), chunk_size=chunk_size,
                      tokens_per_second=len(tokens)/seconds,
                      logits_sha256=digest(asnumpy(logits).tobytes()),
                      resources_before=before, resources_after=after,
                      major_fault_delta=after['major_faults']-before['major_faults'],
                      minor_fault_delta=after['minor_faults']-before['minor_faults'],
                      memory_samples=memory.summary(),
                      counter_delta={k:int(v-counters.get(k, 0)) for k,v in executor.counters.items()},
                      cache_before=before_place, cache_after_prefill=placement(executor),
                      cuda_free_total_bytes=list(cp.cuda.runtime.memGetInfo()))
        if trace:
            result['profile'] = trace.summary(seconds)
            copy_ms = result['profile']['cuda_event_span_ms'].get('h2d_copy_stream_span', 0)
            transferred = result['counter_delta'].get('prefill_triton_streamed_bytes', 0)
            result['h2d_effective_gb_per_second'] = transferred/(copy_ms*1e6) if copy_ms else None
            result['end_to_end_expert_payload_gb_per_second'] = transferred/(seconds*1e9)
        decode_place = before_place
        if decode_phase is not None:
            if result['cache_after_prefill'] != before_place:
                raise RuntimeError('Frozen prefill placement changed before decode phase')
            # Mark entry before calling: a partially failed transition also needs restoration.
            phase_entered = True
            result['decode_phase'] = decode_phase(model, state)
            cp.cuda.get_current_stream().synchronize()
            decode_place = placement(executor)
            result['cache_after_phase'] = decode_place
        result['decode_windows'] = []
        for count in ([16, decode_count] if decode_count else []):
            prior = dict(executor.counters)
            start = time.perf_counter()
            for index in range(count):
                logits = model.decode_one([1+index % 3], state)
            cp.cuda.get_current_stream().synchronize()
            elapsed = time.perf_counter()-start
            # Flush native statistics outside the measured interval.
            statistics = executor.statistics()
            result['decode_windows'].append(dict(forwards=count, seconds=elapsed,
                forwards_per_second=count/elapsed, end_context=state.length,
                logits_sha256=digest(asnumpy(logits).tobytes()),
                cache=placement(executor), device_statistics=statistics['device'],
                execution_delta={k:int(v-prior.get(k,0)) for k,v in executor.counters.items()}))
        if decode_phase is not None:
            result['phase_placement_validated'] = (
                result['cache_after_prefill'] == before_place and
                all(window['cache'] == decode_place for window in result['decode_windows']))
            result['placement_unchanged'] = (
                result['phase_placement_validated'] and decode_place == before_place)
            if not result['phase_placement_validated']:
                raise RuntimeError('Frozen placement changed within trial phase')
        else:
            result['placement_unchanged'] = all(p == before_place for p in
                [result['cache_after_prefill']]+[window['cache'] for window in result['decode_windows']])
            if not result['placement_unchanged']:
                raise RuntimeError('Frozen placement changed during trial')
        return result
    finally:
        failed = sys.exc_info()[0] is not None
        restore_error = None
        if state is not None and phase_entered:
            try:
                result['prefill_phase_restore'] = model.enter_prefill_phase(state)
                cp.cuda.get_current_stream().synchronize()
                result['cache_after_restore'] = placement(executor)
                restored = _phase_restore_state(executor, result['cache_after_restore'])
                diff = _phase_restore_diff(before_restore, restored)
                result['prefill_phase_restore_diff'] = diff
                if diff:
                    error = RuntimeError(f'Prefill phase restoration did not restore baseline placement: {diff}')
                    error.restoration_diff = diff
                    raise error
            except Exception as exc:
                result['prefill_phase_restore_error'] = dict(type=type(exc).__name__, message=str(exc))
                if not failed:
                    restore_error = exc
                failed = True
        state = None
        if failed:
            # A failing operator's traceback can still retain this poisoned
            # state. Do not mask its error with a second-state admission check.
            if phase_entered:
                try:
                    cp.cuda.get_current_stream().synchronize()
                except Exception:
                    pass  # Preserve the original trial/restore error, even on a poisoned stream.
            else:
                cp.cuda.get_current_stream().synchronize()
        else:
            retire(model, cp)
        if restore_error is not None:
            raise restore_error


def configure_source_qsa():
    """Common native orchestration and source attention/score/radix policies."""
    os.environ.update({
        'MINI_LLM_NATIVE_PREFILL_PIPELINE': '1',
        'MINI_LLM_NATIVE_PREFILL_HOST': 'native',
        'MINI_LLM_QSA_SPARSE_PREFILL': 'batched',
        'MINI_LLM_QSA_PROMPT_ATTN': 'source',
        'MINI_LLM_QSA_SOURCE_SCORES': '1',
        'MINI_LLM_QSA_SOURCE_SELECT': '1',
    })


def configure_source_slabs(variant):
    """Scheduling-only A/B: fixed source arithmetic, 128 versus 512 query rows."""
    configure_source_qsa()
    os.environ['MINI_LLM_QSA_SOURCE_SLAB_ROWS'] = '512' if variant else '128'


def configure_source_chunk(variant):
    """Arithmetic A/B: whole source helper off/on, fixed caller slab setting."""
    configure_source_qsa()
    os.environ['MINI_LLM_QSA_SOURCE_CHUNK'] = str(variant)


def configure_source_early_routes(variant):
    """Scheduling-only A/B; preserve fixed source chunk/slabs and arithmetic."""
    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
    os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] = 'native'
    os.environ['MINI_LLM_NATIVE_PREFILL_EARLY_ROUTES'] = str(variant)


def configure_source_wave_fences(variant):
    """Scheduling-only A/B; caller owns submit, early routes and source policies."""
    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
    os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] = 'native'
    os.environ['MINI_LLM_NATIVE_PREFILL_WAVE_FENCES'] = str(variant)


def configure_source_metadata(variant):
    """Metadata-cache A/B; preserve caller source chunk, wave fences and submit."""
    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
    os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] = 'native'
    os.environ['MINI_LLM_NATIVE_PREFILL_METADATA_CACHE'] = str(variant)


def configure_source_snapshot(variant):
    """Source snapshot A/B with metadata caching enabled in both arms."""
    configure_source_metadata(1)
    os.environ['MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT'] = str(variant)


def recorded_trial_priming_enabled(comparison, requested=False):
    return requested or comparison in ('source_metadata', 'source_snapshot')


def run_metadata_trial(model, tokens, chunk_size, cp, asnumpy, decode_count, context,
                       *, deadline, references, profile=False, decode_phase=None):
    """Profile-conditioned repeated request, not prefix reuse: two fresh states.

    The prime is outside the recorded trial's timing and instrumentation, in BOTH
    arms. Call run_trial directly so priming never recursively primes itself.
    """
    if time.monotonic() >= deadline:
        raise TimeoutError('bounded experiment deadline reached before metadata prime')
    phase_kwargs = {} if decode_phase is None else dict(decode_phase=decode_phase)
    started = time.perf_counter()
    prime = run_trial(model, tokens, chunk_size, cp, asnumpy, decode_count, context,
                      profile=False, **phase_kwargs)
    prime_seconds = time.perf_counter()-started
    enforce_scheduling_hashes(references, prime)
    if time.monotonic() >= deadline:
        raise TimeoutError('bounded experiment deadline reached after metadata prime')
    value = run_trial(model, tokens, chunk_size, cp, asnumpy, decode_count, context,
                      profile=profile, **phase_kwargs)
    enforce_scheduling_hashes(references, value)
    if profile and os.environ.get('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '0') == '1':
        value['source_snapshot_profile_caveat'] = (
            'PrefillTrace wraps executor.cpu_source_weights; the snapshot guard intentionally '
            'falls back. Profile timings do not measure the source snapshot hit path.')
    value['metadata_condition'] = 'immediate_same_policy_prime'
    value['metadata_prime_seconds'] = prime_seconds
    value['metadata_prime_hashes'] = dict(logits_sha256=prime['logits_sha256'],
        decode_windows=[dict(forwards=w['forwards'], logits_sha256=w['logits_sha256'])
                        for w in prime['decode_windows']])
    return value


def enforce_scheduling_hashes(references, value):
    """Check every run, including warmups/profiles and profiles-only captures."""
    size = value['tokens']
    hashes = (value['logits_sha256'], tuple(
        (window['forwards'], window['logits_sha256']) for window in value['decode_windows']))
    reference = references.setdefault(size, hashes)
    if hashes[0] != reference[0]:
        raise RuntimeError(f'Prefill logits differ across scheduling trials at {size} tokens')
    if hashes[1] != reference[1]:
        raise RuntimeError(f'Decode continuation differs across scheduling trials at {size} tokens')


def enforce_source_chunk_hashes(references, value):
    """Different arithmetic may differ across policies, never within a policy."""
    variant = value['variant']
    try:
        enforce_scheduling_hashes(references.setdefault(variant, {}), value)
    except RuntimeError as exc:
        raise RuntimeError(f'Source chunk policy {variant} is not repeatable: {exc}') from exc


def validate_profiled_host_source(args, parser):
    if not args.profiled_host_source_gib:
        return
    allowed = ('source_dma', 'source_priority', 'source_ring', 'source_slabs', 'source_chunk', 'source_early_routes', 'source_wave_fences', 'source_metadata', 'source_snapshot')
    if args.host_source_gib or len(args.sizes.split(',')) != 1 or args.comparison not in allowed:
        parser.error('profiled source requires source_dma/source_priority/source_ring/source_slabs/source_chunk/source_early_routes/source_wave_fences/source_metadata/source_snapshot, '
                     'one size and no initial source')
    if args.chunk_size < int(args.sizes) or not args.pin_host_source:
        parser.error('profiled source requires one full prompt chunk and pin-host-source')
    if args.profiles_only and not args.warm_profiles:
        parser.error('profiled source requires full warmup')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sizes', default='128,1023,4096')
    parser.add_argument('--chunk-size', type=int, default=1024)
    parser.add_argument('--context', type=int, default=8192)
    parser.add_argument('--cache-gib', default='3.5')
    parser.add_argument('--cpu-workers', type=int, default=19)
    parser.add_argument('--host-state-budget-gib', type=float, default=24)
    parser.add_argument('--host-source-gib', type=float, default=0,
                        help='Setup-only anonymous packed expert source, included in host budget')
    parser.add_argument('--pin-host-source', action='store_true')
    parser.add_argument('--profiled-host-source-gib', type=float, default=0,
                        help='Prepare only the preceding full warm chunk routes; profile-conditioned results')
    parser.add_argument('--host-reserve-gib', type=float, default=6)
    parser.add_argument('--qsa-state-storage', default='host', choices=['host'])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--decode-forwards', type=int, default=32)
    parser.add_argument('--max-seconds', type=float, default=1200)
    parser.add_argument('--profiles-only', action='store_true')
    parser.add_argument('--warm-profiles', action='store_true',
                        help='Warm both full-length variants before a profiles-only capture')
    parser.add_argument('--skip-profiles', action='store_true')
    parser.add_argument('--prime-recorded-trials', action='store_true',
                        help='Prime both arms immediately before each recorded trial/profile with a fresh state; '
                             'require exact scheduling hashes including primes (default: off; '
                             'metadata/snapshot comparisons always prime)')
    parser.add_argument('--comparison', choices=['workers', 'q8_rows', 'qsa', 'residency', 'chunks', 'int8_gu', 'wide_select', 'source_dense', 'source_pipeline', 'source_hc_router', 'source_qsa', 'source_bf16', 'source_scores', 'source_gdn', 'source_dma', 'source_routed', 'source_selective', 'source_ring', 'source_host', 'source_ple', 'source_embedding', 'source_radix', 'source_submit', 'source_priority', 'source_slabs', 'source_chunk', 'source_early_routes', 'source_wave_fences', 'source_metadata', 'source_snapshot'], default='q8_rows',
                            help='source_slabs compares source score/radix/attention slabs: 128 vs 512 rows; '
                                 'source_chunk compares whole source helper off/on at fixed slabs (arithmetic A/B); '
                                 'source_early_routes compares early route preparation off/on (scheduling A/B); '
                                 'source_wave_fences compares wave fences off/on (caller supplies native submit); '
                                 'source_metadata compares metadata cache off/on with an immediate same-policy prime '
                                 '(profile-conditioned repeated request, fresh state); '
                                 'source_snapshot compares source snapshot off/on with metadata cache on '
                                 'and an immediate same-policy prime (use --skip-profiles for snapshot hit timings)')
    parser.add_argument('--candidate-chunk-size', type=int, default=2048,
                        help='Candidate for --comparison chunks; --chunk-size is the reference')
    parser.add_argument('--kv-cache-mib', type=int, default=0,
                        help='Explicit bounded FP32 KV cache budget; required for residency comparison')
    parser.add_argument('--profile-variant', type=int, choices=[0, 1], default=0)
    parser.add_argument('--candidate-native-ring-mib', type=int, default=256)
    parser.add_argument('--candidate-native-ring-slots', type=int, default=96)
    args = parser.parse_args()
    prime_recorded_trials = recorded_trial_priming_enabled(args.comparison, args.prime_recorded_trials)
    if not 0 <= args.host_source_gib <= 40 or not 4 <= args.host_reserve_gib <= 32:
        parser.error('host source must be 0..40 GiB and reserve 4..32 GiB')
    if not 0 <= args.profiled_host_source_gib <= 40:
        parser.error('profiled host source must be 0..40 GiB')
    validate_profiled_host_source(args, parser)
    if args.pin_host_source and not (args.host_source_gib or args.profiled_host_source_gib):
        parser.error('pin-host-source requires a positive source budget')
    if args.comparison in ('source_dma', 'source_routed', 'source_selective') and not args.pin_host_source:
        parser.error('source_dma comparison requires a pinned host source')
    if args.comparison == 'source_priority' and not args.profiled_host_source_gib:
        parser.error('source_priority requires a profiled host source budget')
    if args.comparison == 'int8_gu' and os.environ.get('MINI_LLM_TRITON_ARITHMETIC') != 'native_int8':
        parser.error('int8_gu comparison requires MINI_LLM_TRITON_ARITHMETIC=native_int8')
    sizes = [int(s) for s in args.sizes.split(',')]
    if not sizes or min(sizes) < 1 or max(sizes)+16+args.decode_forwards > args.context:
        parser.error('context must fit each prompt and decode windows')
    if not 1 <= args.candidate_native_ring_mib <= 1024 or not 2 <= args.candidate_native_ring_slots <= 512:
        parser.error('candidate ring must be 1..1024 MiB and 2..512 slots')
    if args.repeats < 1 or args.chunk_size < 1:
        parser.error('positive repeats and chunk-size required')
    if not 1 <= args.candidate_chunk_size <= 4096 or args.chunk_size > 4096:
        parser.error('chunk sizes must be within 1..4096')
    if args.kv_cache_mib < 0 or (args.comparison == 'residency' and not args.kv_cache_mib):
        parser.error('residency comparison requires a positive --kv-cache-mib')
    if args.output.exists():
        parser.error('output must be a new path')
    if args.kv_cache_mib:
        os.environ['MINI_LLM_QSA_KV_GPU_MIB'] = str(args.kv_cache_mib)
    for key, value in BEST_ENV.items():
        os.environ.setdefault(key, value)
    os.environ['MINI_LLM_PREFILL_EXPERTS'] = 'triton'
    if os.environ.get('MINI_LLM_NATIVE_PREFILL_PIPELINE') != '0':
        parser.error('diagnosis requires existing Python orchestration, native pipeline off')
    from mini_llm.backend import xp as cp, asnumpy
    from mini_llm.external.qwen4exp_model import Qwen4ExpGGUFModel
    from mini_llm.external.gguf_tokenizer import load_gguf_tokenizer
    from mini_llm.external.qwen4exp_chat import ChatSession
    import numpy as np
    report = dict(status='running', arguments=vars(args).copy(),
        environment={key:value for key,value in os.environ.items()
                             if key.startswith('MINI_LLM_') or key == 'CUDA_VISIBLE_DEVICES'},
        source_sha256={name:digest((ROOT/name).read_bytes()) for name in
            ('mini_llm/ops/mixed_q8_gpu.py', 'mini_llm/ops/triton_prefill_experts.py',
             'mini_llm/external/qwen4exp_prefill.py', 'mini_llm/ops/qsa_sparse_prefill_gpu.py',
             'mini_llm/external/qwen4exp_gguf.py',
             'mini_llm/external/qwen4exp_attention.py', 'mini_llm/external/qwen4exp_hoststate.py',
             'mini_llm/external/qwen4exp_weights.py', 'mini_llm/ops/qsa_prefill_gpu.py',
             'mini_llm/ops/native_prefill_dense.py', 'mini_llm/ops/native_prefill_pipeline.py',
             'mini_llm/ops/resident_expert_source.py',
             'mini_llm/ops/native_prefill_issuer.py', 'mini_llm/ops/native_prefill_issuer.cpp',
             'mini_llm/ops/source_ple_prefill.py', 'mini_llm/ops/source_ple_prefill.cu',
             'mini_llm/ops/native_qsa_prefill.py', 'mini_llm/ops/native_qsa_prefill.cu',
             'mini_llm/ops/source_qsa_chunk.py',
             'mini_llm/ops/gated_delta_prefill.py', 'mini_llm/ops/gated_delta_source_tc.py',
             'mini_llm/ops/gated_delta_source_tc.cu',
             'mini_llm/ops/gated_delta_source_tc.cuh',
             'mini_llm/ops/native_prefill_cuda.py', 'mini_llm/ops/native_prefill_cuda.cu',
             'mini_llm/ops/packed_prefill_gemm.py', 'mini_llm/ops/native_prefill_dense.cu',
             'mini_llm/ops/triton_native_prefill.py', 'scripts/profile_qwen4exp_prefill.py')},
        profiles=[], trials=[])
    report['arguments']['output'] = str(args.output)
    if prime_recorded_trials:
        report['metadata_condition'] = 'immediate_same_policy_prime'
    write_report(args.output, report)
    fixed_q8_rows = os.environ.get('MINI_LLM_Q8_ROW_TILE', '1')
    fixed_ring_mib = os.environ.get('MINI_LLM_NATIVE_PREFILL_RING_MIB', '128')
    fixed_ring_slots = os.environ.get('MINI_LLM_NATIVE_PREFILL_RING_SLOTS', '128')
    deadline = time.monotonic()+args.max_seconds
    scheduling_hashes = {}
    source_chunk_hashes = {}
    try:
        chunk_sizes = [args.chunk_size]
        if args.comparison == 'chunks':
            chunk_sizes.append(args.candidate_chunk_size)
        options = production_options(args, chunk_sizes)
        options['host_expert_bytes'] = int(max(args.host_source_gib, args.profiled_host_source_gib) * 1024**3)
        with Qwen4ExpGGUFModel.open(args.model, **options) as model:
            model.expert_executor.reserve_device_slots()
            if args.host_source_gib:
                print('PREPARE host source (outside timed trials)', flush=True)
                last_progress = [-1]
                def progress(done, total):
                    gib = done//1024**3
                    if gib != last_progress[0]:
                        print(f'HOST_SOURCE {done}/{total} bytes', flush=True)
                        last_progress[0] = gib
                report['host_source'] = model.prepare_host_experts(
                    pin=args.pin_host_source, reserve_bytes=int(args.host_reserve_gib * 1024**3),
                    progress=progress)
                write_report(args.output, report)
                if args.pin_host_source and report['host_source']['pin_error'] is not None:
                    raise RuntimeError(f"Host source registration failed: {report['host_source']['pin_error']}")
            tokenizer = load_gguf_tokenizer(model.weights.store.metadata, vocab_size=model.config.vocab_size)
            text = 'Numerical validation of causal chunked prefill preserves recurrent memory, attention history, routing, and subsequent decoding. ' * (max(sizes)//8+1)
            tokens = np.asarray(tokenizer.encode(text).ids[:max(sizes)], np.int64)
            if len(tokens) != max(sizes):
                raise RuntimeError('insufficient fixed prompt tokens')
            report['tokens'] = tokens.tolist()
            report['token_sha256'] = digest(tokens.tobytes())
            session = ChatSession(model, tokenizer, args.context, prefill_chunk_size=0)
            for _ in session.generate('Reply with the single word: ready', 16):
                pass
            report['warmup'] = dict(session.last_stats)
            session.reset()
            del session
            retire(model, cp)
            model.expert_executor.cache.set_admission_budget(0)
            report['placement'] = placement(model.expert_executor)
            report['hardware'] = dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                                      compute_capability=cp.cuda.Device(0).compute_capability,
                                      total_memory=cp.cuda.runtime.memGetInfo()[1])
            def trial(size, reuse, profiled, measured=False):
                if time.monotonic() >= deadline:
                    raise TimeoutError('bounded experiment deadline reached')
                os.environ['MINI_LLM_TRITON_REUSE_WORKERS'] = str(reuse if args.comparison == 'workers' else 0)
                os.environ['MINI_LLM_Q8_ROW_TILE'] = (str(4 if reuse else 1)
                    if args.comparison == 'q8_rows' else fixed_q8_rows)
                if args.comparison == 'source_slabs':
                    configure_source_slabs(reuse)
                if args.comparison == 'source_chunk':
                    configure_source_chunk(reuse)
                if args.comparison == 'source_early_routes':
                    configure_source_early_routes(reuse)
                if args.comparison == 'source_wave_fences':
                    configure_source_wave_fences(reuse)
                if args.comparison == 'source_metadata':
                    configure_source_metadata(reuse)
                if args.comparison == 'source_snapshot':
                    configure_source_snapshot(reuse)
                if args.comparison == 'source_priority':
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] = 'native'
                    os.environ['MINI_LLM_NATIVE_PREFILL_DIRECT_HOST'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_REGISTERED_FIRST'] = str(reuse)
                if args.comparison in ('source_radix', 'source_submit'):
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] = 'native'
                if args.comparison == 'source_radix':
                    os.environ['MINI_LLM_QSA_SOURCE_SELECT'] = str(reuse)
                if args.comparison == 'source_submit':
                    os.environ['MINI_LLM_NATIVE_PREFILL_SUBMIT'] = str(reuse)
                if args.comparison == 'source_embedding':
                    os.environ['MINI_LLM_EMBED_PREFILL'] = 'source' if reuse else 'reference'
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] = 'native'
                if args.comparison == 'source_ple':
                    os.environ['MINI_LLM_PLE_PREFILL'] = 'source' if reuse else 'reference'
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] = 'native'
                if args.comparison == 'source_host':
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] = 'native' if reuse else 'python'
                if args.comparison == 'source_ring':
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_RING_MIB'] = str(args.candidate_native_ring_mib) if reuse else fixed_ring_mib
                    os.environ['MINI_LLM_NATIVE_PREFILL_RING_SLOTS'] = str(args.candidate_native_ring_slots) if reuse else fixed_ring_slots
                if args.comparison == 'source_selective':
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_DIRECT_HOST'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_ROUTED_STREAM'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_SELECTIVE_UNPINNED'] = str(reuse)
                if args.comparison == 'source_routed':
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_DIRECT_HOST'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_ROUTED_STREAM'] = str(reuse)
                if args.comparison == 'source_dma':
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = '1'
                    os.environ['MINI_LLM_NATIVE_PREFILL_DIRECT_HOST'] = str(reuse)
                if args.comparison == 'source_gdn':
                    os.environ['MINI_LLM_GDN_PREFILL'] = 'source_tc' if reuse else 'reference'
                if args.comparison == 'source_bf16':
                    os.environ['MINI_LLM_PREFILL_BF16_BATCH'] = str(reuse)
                if args.comparison == 'source_scores':
                    os.environ['MINI_LLM_QSA_SOURCE_SCORES'] = str(reuse)
                if args.comparison == 'source_qsa':
                    os.environ['MINI_LLM_QSA_PROMPT_ATTN'] = 'source' if reuse else '0'
                if args.comparison == 'source_hc_router':
                    os.environ['MINI_LLM_PREFILL_HC_ROUTER'] = 'source' if reuse else 'reference'
                if args.comparison == 'source_dense':
                    os.environ['MINI_LLM_PREFILL_DENSE'] = 'source' if reuse else 'reference'
                if args.comparison == 'source_pipeline':
                    os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] = str(reuse)
                if args.comparison == 'wide_select':
                    os.environ['MINI_LLM_QSA_WIDE_SELECT'] = str(reuse)
                if args.comparison == 'int8_gu':
                    os.environ['MINI_LLM_TRITON_INT8_FUSED_GU'] = str(reuse)
                if args.comparison == 'qsa':
                    os.environ['MINI_LLM_QSA_SPARSE_PREFILL'] = 'batched' if reuse else '0'
                if args.comparison == 'residency':
                    os.environ['MINI_LLM_QSA_KV_GPU_ACTIVE'] = str(reuse)
                chunk_size = (args.candidate_chunk_size if reuse else args.chunk_size) if args.comparison == 'chunks' else args.chunk_size
                print(f'{"PROFILE" if profiled else "TRIAL"} tokens={size} {args.comparison} variant={reuse}', flush=True)
                if prime_recorded_trials and (measured or profiled):
                    value = run_metadata_trial(model, tokens[:size], chunk_size, cp, asnumpy,
                        args.decode_forwards, args.context, deadline=deadline,
                        references=scheduling_hashes, profile=profiled)
                else:
                    value = run_trial(model, tokens[:size], chunk_size, cp, asnumpy,
                                      args.decode_forwards, args.context, profile=profiled)
                native_pipeline = getattr(model, '_native_prefill_pipeline', None)
                if native_pipeline is not None:
                    value['pipeline_config'] = dict(host_mode=native_pipeline.host_mode, capacity=native_pipeline.capacity,
                        slot_bytes=native_pipeline.slot_bytes, device_ring_bytes=native_pipeline.device_ring_bytes,
                        host_depth=native_pipeline.host_depth, workers=native_pipeline.workers)
                value['registered_first'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_REGISTERED_FIRST', '0')
                value['native_submit'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_SUBMIT', '0')
                value['source_radix'] = os.environ.get('MINI_LLM_QSA_SOURCE_SELECT', '0')
                value['source_slab_rows'] = int(os.environ.get('MINI_LLM_QSA_SOURCE_SLAB_ROWS', '128'))
                value['source_chunk'] = os.environ.get('MINI_LLM_QSA_SOURCE_CHUNK', '0')
                value['early_routes'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_EARLY_ROUTES', '0')
                value['wave_fences'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '0')
                value['metadata_cache'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '0')
                value['source_snapshot'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '0')
                value['embedding_policy'] = os.environ.get('MINI_LLM_EMBED_PREFILL', 'reference')
                value['ple_policy'] = os.environ.get('MINI_LLM_PLE_PREFILL', 'reference')
                value['selective_unpinned'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_SELECTIVE_UNPINNED', '0')
                value['routed_stream'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_ROUTED_STREAM', '0')
                value['direct_host'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_DIRECT_HOST', '0')
                value['gdn_prefill_policy'] = os.environ.get('MINI_LLM_GDN_PREFILL', 'reference')
                value['source_scores'] = os.environ.get('MINI_LLM_QSA_SOURCE_SCORES', '0')
                value['bf16_batch'] = os.environ.get('MINI_LLM_PREFILL_BF16_BATCH', '0')
                value['qsa_prompt_policy'] = os.environ.get('MINI_LLM_QSA_PROMPT_ATTN', '0')
                value['hc_router_policy'] = os.environ.get('MINI_LLM_PREFILL_HC_ROUTER', 'reference')
                value['dense_policy'] = os.environ.get('MINI_LLM_PREFILL_DENSE', 'reference')
                value['native_pipeline'] = os.environ.get('MINI_LLM_NATIVE_PREFILL_PIPELINE', '0')
                value['variant'] = reuse
                value['comparison'] = args.comparison
                value['reuse_workers'] = int(os.environ['MINI_LLM_TRITON_REUSE_WORKERS'])
                value['q8_row_tile'] = int(os.environ['MINI_LLM_Q8_ROW_TILE'])
                value['qsa_sparse_policy'] = os.environ.get('MINI_LLM_QSA_SPARSE_PREFILL', '0')
                value['kv_gpu_active'] = os.environ.get('MINI_LLM_QSA_KV_GPU_ACTIVE', '1')
                value['kv_cache_mib'] = os.environ.get('MINI_LLM_QSA_KV_GPU_MIB', '0')
                if args.prime_recorded_trials or args.comparison in ('source_slabs', 'source_early_routes', 'source_wave_fences', 'source_metadata', 'source_snapshot'):
                    enforce_scheduling_hashes(scheduling_hashes, value)
                if args.comparison == 'source_chunk':
                    enforce_source_chunk_hashes(source_chunk_hashes, value)
                print(json.dumps(dict(seconds=value['prefill_seconds'], faults=value['major_fault_delta'],
                                      decode=[w['forwards_per_second'] for w in value['decode_windows']])), flush=True)
                return value
            # Warm the GPU kernels, both orchestration policies and decode plans.
            for reuse in (0, 1):
                trial(min(128, min(sizes)), reuse, False)
            for size in sizes:
                if not args.profiles_only or args.warm_profiles:
                    # Warm both policies at this active length before profiles
                    # or measurements; never count graph construction as a win.
                    for reuse in (1, 0):
                        trial(size, reuse, False)
                if args.profiled_host_source_gib:
                    from mini_llm.ops.expert_residency import ExpertKey
                    owner = getattr(model, '_native_prefill_pipeline', None)
                    if owner is None or owner.last_route_counts is None:
                        raise RuntimeError('No completed native full-chunk profile for host preparation')
                    executor = model.expert_executor
                    keys = tuple(ExpertKey(executor.model_id, layer, expert)
                                 for layer, expert, count in owner.last_route_counts if count > 0)
                    print('PREPARE profiled host source (outside timed trials)', flush=True)
                    report['profiled_host_source'] = owner.prepare_profiled_host_source(
                        executor, keys, budget_bytes=int(args.profiled_host_source_gib * 1024**3),
                        pin=True, reserve_bytes=int(args.host_reserve_gib * 1024**3))
                    write_report(args.output, report)
                    if report['profiled_host_source']['pin_error'] is not None:
                        raise RuntimeError('Profiled source pinning was incomplete')
                    for reuse in (1, 0):
                        trial(size, reuse, False)
                if not args.skip_profiles:
                    report['profiles'].append(trial(size, args.profile_variant, True))
                    write_report(args.output, report)
                if not args.profiles_only:
                    # Both policies now touched the same selected mmap pages.
                    for repetition in range(args.repeats):
                        for reuse in ((0, 1) if repetition % 2 == 0 else (1, 0)):
                            value = trial(size, reuse, False, measured=True)
                            value['repetition'] = repetition
                            report['trials'].append(value)
                            write_report(args.output, report)
            for size in sizes:
                group = [value for value in report['trials'] if value['tokens'] == size]
                if args.comparison in ('source_dense', 'source_pipeline', 'source_hc_router', 'source_qsa', 'source_bf16', 'source_scores', 'source_gdn', 'source_ple', 'source_radix', 'source_chunk'):
                    # Precision policies differ; require repeatability within each
                    # policy, not byte parity against a different evaluator.
                    report.setdefault('arithmetic_comparison', {})[str(size)] = dict(
                        cross_policy_prompt_hash_equal=len({v['logits_sha256'] for v in group}) <= 1,
                        numerical_parity_established=False)
                    for variant in (0, 1):
                        own = [v for v in group if v['variant'] == variant]
                        if len({v['logits_sha256'] for v in own}) > 1:
                            raise RuntimeError('Source policy prompt logits are not repeatable')
                        for index in range(2 if args.decode_forwards else 0):
                            if len({v['decode_windows'][index]['logits_sha256'] for v in own}) > 1:
                                raise RuntimeError('Source policy continuation is not repeatable')
                    continue
                if group and len({value['logits_sha256'] for value in group}) != 1:
                    raise RuntimeError(f'Prefill logits differ across paired trials at {size} tokens')
                for index in range(2 if args.decode_forwards else 0):
                    if group and len({value['decode_windows'][index]['logits_sha256'] for value in group}) != 1:
                        raise RuntimeError(f'Decode continuation differs at {size} tokens')
            report['status'] = 'completed'
    except Exception as exc:
        import traceback
        report['status'] = 'error'
        report['error'] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        print(report['error']['traceback'], file=sys.stderr)
    write_report(args.output, report)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
