"""Long-chunk native expert caller, pinned to native_prefill_cuda.REVISION.

Caller CPU -> independent RAM stagers -> independent CUDA copy issuer -> GPU.
The chunk-wide walk visits all experts, in layer/expert order. This is
only the source's long streamed native path: CPU/MMQ/short chunks are NOT
implemented. The default 128 MiB / 128-slot ring is an explicit bounded-memory
policy, NOT the source auto memory planner (which may choose 512 slots).

One instance belongs to one serialized model caller on CUDA device 0. Call
begin_chunk(model, T, topk=None) before attention, run(block.moe.experts, x,
route_weights, ids) in block order, then end_chunk() in a finally clause.
run returns new FP32 [T,D] routed output; shared-expert addition belongs to the
parent. IDs must be valid [0,E), inputs/scales finite (native kernel contract).
No IDs, route weights, or intermediate activations are read on CPU. Optional
routed_stream publishes only <=512 int32 grouping counts per layer to CPU.
end_chunk fences once, retires threads/scopes, and preserves reusable buffers.
close also releases buffers; neither method leaves idle background threads.

Cache admission must already be frozen with set_admission_budget(0). All layer
IDs are dispatch-protected before pointers are taken and until chunk retirement.
The parent must retain its model call lock throughout; changing placements or
using another stream during a chunk is unsupported and checked at run seams.
"""
from collections import Counter
from contextlib import ExitStack
import ctypes
from dataclasses import dataclass
import os
import threading

import numpy as np

from . import native_prefill_cuda as native


_COMBINE = r'''
extern "C" __global__ void group_weights(const int* slot, const float* weights,
    float* grouped, int R) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < R) grouped[slot[j]] = weights[j];
}
extern "C" __global__ void rank_combine(const float* dm, const int* slot,
    const float* weights, float* out, int T, int D, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    int t = i / D, d = i % D;
    float v = 0.0f;
    for (int r = 0; r < K; ++r) {
        int j = t * K + r;
        v = fmaf(weights[j], dm[slot[j] * D + d], v);
    }
    out[i] = v;
}
'''


@dataclass
class _Layer:
    experts: object
    weights: list
    sequences: list
    gu_kind: str
    down_kind: str
    ptrs: object = None
    host_ptrs: object = None
    counts_owner: object = None
    counts: object = None
    counts_event: object = None
    counts_submitted: bool = False
    counts_ready: bool = False
    submission: object = None
    compute_to_original: tuple = ()
    original_to_compute_host: object = None
    original_to_compute: object = None
    mapped_ids: object = None
    order_mode: str = 'identity'
    route_ids: object = None
    route_workspace: object = None
    routes_prepared: bool = False


class NativePrefillPipeline:
    """Persistent per-model owner; configuration is explicit, never auto-sized.

    ring_slots is an upper bound, further capped by device_ring_bytes / largest
    expert blob. It may be 2 for wraparound tests; production defaults exceed
    eight slots, but a byte budget too small for two experts is rejected.
    Counters are cumulative actual weight bytes/reads, not routing estimates.
    direct_host opts into the executor's bounded resident source DMA contract.
    The parent must not close/unregister that source during an active chunk.
    routed_stream skips unissued blobs only after a published zero count. Unknown
    counts retain prefetch. routed_stream_depth bounds outstanding actual copies
    (default 16), not the ring's compute lookahead. Skips still retire ring slots.
    selective_unpinned requires routed_stream and holds non-direct host staging
    until counts are known, touching source bytes only for used experts. Direct
    DMA retains speculative prefetch; run publishes counts before waiting on slots.
    host_mode='native' opts into a lazily built C++ host issuer (Linux CUDA0
    primary context). GPU kernels and borrowed buffer/source lifetimes are shared
    with the default Python mode. Native counters merge at chunk retirement.
    native_submit=True requires host_mode='native' and submits whole layers via
    Driver API GU/down launches; Python still quantizes, groups and combines.
    prioritize_registered partitions each layer's internal compute IDs into
    resident/fully registered first, then unregistered, stable in original ID
    order within each partition. No registered host bundle means identity order
    (including a warm chunk before source preparation). Router IDs, rank order,
    source/cache keys, and exported route profiles always use original IDs.
    prepare_routes(experts, ids) optionally groups/publishes before shared work;
    run must consume the same ID buffer next, without mutating it in between.
    Pending tables and ID owners are retained until chunk retirement.
    MINI_LLM_NATIVE_PREFILL_WAVE_FENCES=1 opts native host mode into one release
    record per consumed wave and generation-safe copy-stream wait deduplication.
    It is sampled at begin_chunk; Python host mode retains per-slot fences.
    MINI_LLM_NATIVE_PREFILL_METADATA_CACHE=1 reuses static preparation metadata
    only after checking current source resolutions, layouts, DMA attestations,
    placement and configuration. Token count is chunk-local: mapped IDs, counts,
    scratch and native plan state stay fresh across different prompt lengths.
    MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT=1 requires metadata caching and binds
    immutable canonical GGUF tuples/owners. Valid guards skip host resolution and
    host-layout rebuilding. Exported canonical/resident-source bytes and array
    headers must remain immutable while bound; replace sources or explicitly
    invalidate the index before setup changes. Custom providers/resolvers,
    including instance-level instrumentation wrappers, keep the conservative path.
    """

    def __init__(self, *, device_ring_bytes=128 * 1024**2, ring_slots=128,
                 host_depth=16, workers=None, stream_min=3072, direct_host=False,
                 routed_stream=False, routed_stream_depth=16, selective_unpinned=False,
                 host_mode='python', native_submit=False, prioritize_registered=False):
        workers = max(2, min(4, (os.cpu_count() or 1) // 4)) if workers is None else workers
        for name, value in (('device_ring_bytes', device_ring_bytes),
                            ('ring_slots', ring_slots), ('host_depth', host_depth),
                            ('workers', workers), ('stream_min', stream_min),
                            ('routed_stream_depth', routed_stream_depth)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if ring_slots < 2:
            raise ValueError('ring_slots must be at least two')
        if not isinstance(direct_host, bool):
            raise TypeError('direct_host must be bool')
        if not isinstance(routed_stream, bool):
            raise TypeError('routed_stream must be bool')
        if not isinstance(selective_unpinned, bool):
            raise TypeError('selective_unpinned must be bool')
        if selective_unpinned and not routed_stream:
            raise ValueError('selective_unpinned requires routed_stream=True')
        if host_mode not in ('python', 'native'):
            raise ValueError("host_mode must be 'python' or 'native'")
        if not isinstance(native_submit, bool):
            raise TypeError('native_submit must be bool')
        if native_submit and host_mode != 'native':
            raise ValueError("native_submit requires host_mode='native'")
        if not isinstance(prioritize_registered, bool):
            raise TypeError('prioritize_registered must be bool')
        # Explicit arithmetic policy: complete down products, unordered FP32 atomics.
        self.weighted_down = os.environ.get('MINI_LLM_NATIVE_PREFILL_WEIGHTED_DOWN', '0') == '1'
        self._group_weights = None
        self.prioritize_registered = prioritize_registered
        self.native_submit = native_submit
        self.host_mode = host_mode
        self._native_issuer = None
        self.wave_fences = False
        self.metadata_cache = False
        self.source_snapshot = False
        self._metadata_cache = None
        self._metadata_cache_hit = False
        self.selective_unpinned = selective_unpinned
        self.direct_host = direct_host
        self.routed_stream, self.routed_stream_depth = routed_stream, routed_stream_depth
        self.device_ring_bytes, self.ring_slots = device_ring_bytes, ring_slots
        self.host_depth, self.workers, self.stream_min = host_depth, workers, stream_min
        self.counters = Counter()
        self._model = None
        self.last_route_counts = None
        self._prefill_source = self._prefill_executor = None
        self._active = self._closed = False
        self._buffers_key = self._workspace_key = None
        self._device = self._host_owner = self._host = None
        self._workspace = None
        self._copy = self._combine = None
        self._threads = []
        self._cv = threading.Condition()

    def prepare_profiled_host_source(self, executor, keys, *, budget_bytes,
                                     pin=True, reserve_bytes=6 * 1024**3):
        """Copy an explicit prior-warm-route selection for this pipeline only.

        Call between requests, outside the model call lock; setup acquires that
        lock non-blockingly. GPU-resident keys are excluded. Budget may cover
        only a subset; inspect returned coverage. This never installs an executor
        source or changes canonical/decode registrations. Results are conditioned
        on the supplied warm-route selection, not general prefill coverage.
        """
        if self._closed or self._active or self._model is None:
            raise RuntimeError('profiled source requires an inactive, open, model-bound pipeline')
        if self._prefill_source is not None:
            raise RuntimeError('pipeline already owns a profiled prefill source')
        lock = getattr(self._model, '_call_lock', None)
        if lock is None or not lock.acquire(blocking=False):
            raise RuntimeError('profiled source setup requires the model call lock')
        try:
            from .expert_residency import ExpertKey
            from .resident_expert_source import ResidentPackedExpertSource
            experts = [b.moe.experts for b in self._model.blocks]
            owned = [ex for ex in experts if ex.expert_executor is executor]
            if not owned:
                raise ValueError('executor does not belong to the bound model')
            if any(ex.expert_executor.cache._admission_limit != 0 for ex in experts):
                raise ValueError('profiled source requires frozen admission')
            keys = tuple(keys)
            if len(keys) > 32768 or len(set(keys)) != len(keys):
                raise ValueError('profiled source keys must be unique and bounded')
            valid = {ExpertKey(executor.model_id, ex.layer_id, e)
                     for ex in owned for e in range(ex.n_experts)}
            if any(not isinstance(key, ExpertKey) or key not in valid for key in keys):
                raise ValueError('profiled source key does not belong to this executor/model')
            selected = tuple(key for key in keys if key not in executor.cache.resident)
            if not selected:
                raise ValueError('profiled source selection has no missing experts')
            with ExitStack() as scopes:
                for ex in owned:
                    scopes.enter_context(executor.dispatch_scope(ex.layer_id, range(ex.n_experts)))
                candidate = ResidentPackedExpertSource(executor.cpu_source_weights, selected,
                    budget_bytes=budget_bytes, pin=pin, reserve_bytes=reserve_bytes)
            self._metadata_cache = None
            self._prefill_source, self._prefill_executor = candidate, executor
            return self.profiled_host_source_statistics()
        finally:
            lock.release()

    def _adopt_profiled_host_source(self, executor):
        """Transfer to executor under the model lock, after all borrowers retire."""
        if (self._closed or self._active or self._prefill_source is None or
                self._prefill_executor is not executor):
            raise RuntimeError('Host source transfer requires an inactive owning pipeline')
        stats = executor._adopt_resident_host_source(self._prefill_source)
        # No fallible work after executor publication: exactly one close owner.
        self._prefill_source = self._prefill_executor = None
        self._metadata_cache = None
        return stats

    def profiled_host_source_statistics(self):
        """Owned selection coverage, or None; complete_complement is selection-local."""
        source = self._prefill_source
        if source is None:
            return None
        stats = source.statistics()
        pinned = [(start, end) for start, end in source.offsets.values()
                  if end <= source.pinned_bytes]
        stats.update(scope='profile_conditioned_prefill_only',
            prepared_experts=len(source.bundles),
            prepared_weight_bytes=sum(end-start for start, end in source.offsets.values()),
            pinned_experts=len(pinned), pinned_weight_bytes=sum(end-start for start, end in pinned))
        return stats

    @property
    def resident_device_bytes(self):
        """Owned device payload, excluding aliases and host staging."""
        size = 0 if self._device is None else self._device.nbytes
        if self._workspace is not None:
            tables, activation, hidden, output = self._workspace
            size += sum(a.nbytes for a in (tables.scratch, tables.slot, tables.src,
                                          activation, hidden, output))
        return int(size)

    def _check_parent(self):
        if threading.get_ident() != self._parent:
            raise RuntimeError('pipeline must be called by its begin_chunk thread')
        if self._cp.cuda.runtime.getDevice() != 0:
            raise RuntimeError('native pipeline requires CUDA device 0')
        if self._cp.cuda.get_current_stream().ptr != self._compute.ptr:
            raise RuntimeError('chunk must stay on its original compute stream')

    @staticmethod
    def _validate_weights(weights, experts, cp, resident):
        if len(weights) != 3:
            raise ValueError('three packed projections required')
        d, f = experts.d_model, experts.d_ff
        for w, shape in zip(weights, ((f, d), (f, d), (d, f))):
            if tuple(w.shape) != shape or w.quant_type not in native.FORMATS:
                raise ValueError('unsupported packed weight shape/format')
            _, qk, qb = native.FORMATS[w.quant_type]
            a = w.data
            cls = cp.ndarray if resident else np.ndarray
            if not isinstance(a, cls) or a.dtype != np.uint8:
                raise TypeError('packed data must be contiguous uint8 host/device bytes')
            if (not a.flags.c_contiguous or shape[1] % qk or
                    a.nbytes != shape[0] * (shape[1] // qk) * qb):
                raise ValueError('invalid packed byte length/alignment')
            if resident and a.device.id != 0:
                raise ValueError('resident packed bytes must be on CUDA device 0')
        kinds = tuple(w.quant_type for w in weights)
        if kinds[0] != kinds[1] or kinds[0] not in native.GU_FORMATS or kinds[2] not in native.DOWN_FORMATS:
            raise ValueError('unsupported gate/up or down formats')
        return kinds[0], kinds[2]

    def _metadata_key(self, moes):
        # Strong owners are retained separately; scalar identity keys avoid array
        # equality and cannot alias recycled objects while a cache entry is live.
        layers = tuple((id(m.experts), id(m.experts.expert_executor),
            m.experts.expert_executor.model_id, m.experts.layer_id,
            m.experts.n_experts, m.experts.d_model, m.experts.d_ff,
            id(getattr(m.experts.expert_executor, 'host_provider', None)),
            id(getattr(m.experts.expert_executor, '_resident_source', None))) for m in moes)
        # Packed layouts, sequence order and ring pointers do not depend on T.
        # K remains a compatibility boundary; token-shaped state is never cached.
        return (layers, id(self._prefill_source), id(self._prefill_executor),
            self._K, self.host_mode, self.native_submit, self.direct_host, self.source_snapshot,
            self.prioritize_registered, self.routed_stream, self.selective_unpinned,
            self.device_ring_bytes, self.ring_slots, self.host_depth,
            id(self._device), 0 if self._device is None else self._device.data.ptr,
            self._compute.ptr)

    def _metadata_signatures(self, layers, *, resolve):
        """Fingerprint metadata, not weight contents; canonical bytes are immutable.

        Unknown providers are deliberately called on every hit check. There is
        no provider generation contract that would justify caching their lookup.
        """
        from .expert_residency import ExpertKey
        signatures, resolved = [], []
        for layer in layers:
            ex = layer.experts
            executor = ex.expert_executor
            snapshot = next(s for e, s in self._snapshots if e is executor)
            bundles = []
            for original in range(ex.n_experts):
                key = ExpertKey(executor.model_id, ex.layer_id, original)
                entry = snapshot.get(key)
                source = None
                if entry is not None:
                    handle = entry[0]
                    weights = (handle.gate, handle.up, handle.down)
                else:
                    source = (self._prefill_source if executor is self._prefill_executor and
                              key in self._prefill_source.bundles else None)
                    if resolve:
                        weights = tuple(source.weights(key) if source is not None else
                                        executor.cpu_source_weights(key))
                    else:
                        weights = layer.weights[layer.original_to_compute_host[original]]
                    source = source if source is not None else getattr(executor, '_resident_source', None)
                pointer = (source.dma_pointer(key) if source is not None and
                           (self.direct_host or self.prioritize_registered) else 0)
                packed = tuple((type(w), tuple(w.shape), w.quant_type, type(w.data),
                    w.data.dtype.str, w.data.shape, w.data.strides, w.data.nbytes,
                    w.data.data.ptr if entry is not None else w.data.ctypes.data,
                    w.data.device.id if entry is not None else None) for w in weights)
                signatures.append((id(entry[0]) if entry is not None else None,
                                   id(source), type(pointer), pointer, packed))
                bundles.append(weights)
            resolved.append(bundles)
        return tuple(signatures), resolved

    def _source_snapshot_guard(self, layers):
        from ..external.qwen4exp_gguf import Qwen4ExpGGUFIndex
        from .expert_residency import HeterogeneousExpertExecutor
        from .resident_expert_source import ResidentPackedExpertSource
        tokens, owners, seen = [], [], set()
        for layer in layers:
            executor = layer.experts.expert_executor
            if id(executor) in seen:
                continue
            seen.add(id(executor))
            provider = getattr(executor, 'host_provider', None)
            index = getattr(provider, '__self__', None)
            if (type(executor) is not HeterogeneousExpertExecutor or
                    getattr(executor.cpu_source_weights, '__func__', None) is not
                    HeterogeneousExpertExecutor.cpu_source_weights or
                    getattr(executor._host_weights, '__func__', None) is not
                    HeterogeneousExpertExecutor._host_weights or
                    type(index) is not Qwen4ExpGGUFIndex or
                    getattr(provider, '__func__', None) is not Qwen4ExpGGUFIndex.provider):
                return None
            token = index.source_snapshot_token()
            if token is None:
                return None
            tokens.append((id(executor), token))
            owners.extend((index, index.store, index.descriptors, *index.store._owners))
            sources = (self._prefill_source if executor is self._prefill_executor else None,
                       executor._resident_source)
            for source in sources:
                if source is None:
                    tokens.append(None)
                    continue
                if type(source) is not ResidentPackedExpertSource:
                    return None
                if source.closed:
                    raise RuntimeError('source snapshot host source is closed')
                # These sources export frozen packed bundles. Inspect table and
                # registration changes, not every projection's array header.
                tokens.append((id(source), id(source.mapping), source.raw.ctypes.data,
                    source.raw.nbytes, source.pinned_bytes, tuple(source.registered),
                    tuple(source.offsets.items()),
                    tuple((key, id(bundle.weights)) for key, bundle in source.bundles.items())))
                owners.append(source)
            snapshot = next(s for e, s in self._snapshots if e is executor)
            residents = []
            for key, entry in snapshot.items():
                handle = entry[0]
                packed = tuple((id(w), tuple(w.shape), w.quant_type, type(w.data),
                    w.data.dtype.str, w.data.shape, w.data.strides, w.data.nbytes,
                    w.data.data.ptr, w.data.device.id) for w in (handle.gate, handle.up, handle.down))
                residents.append((key, id(handle), packed))
                owners.append(handle)
            tokens.append(tuple(residents))
        return tuple(tokens), tuple(owners)

    def _bind_source_snapshot(self, cached):
        from .expert_residency import ExpertKey
        if not self.source_snapshot:
            return
        guarded = self._source_snapshot_guard(cached['layers'])
        if guarded is None:
            self.counters['source_snapshot_fallbacks'] += 1
            return
        host_bundles = lookups = 0
        for layer in cached['layers']:
            executor = layer.experts.expert_executor
            for original, compute in enumerate(layer.original_to_compute_host):
                if layer.sequences[compute] is None:
                    continue
                key = ExpertKey(executor.model_id, layer.experts.layer_id, original)
                host_bundles += 1
                if executor is self._prefill_executor and key in self._prefill_source.bundles:
                    continue
                if executor._resident_source is not None and key in executor._resident_source.bundles:
                    continue
                lookups += 1
        cached['source_snapshot'] = dict(token=guarded[0], owners=guarded[1],
            host_bundles=host_bundles, provider_lookups=lookups)
        self.counters['source_snapshot_binds'] += 1

    def _chunk_layer(self, template, weights=None):
        """Borrow static descriptors, never a previous chunk's routes or plan."""
        layer = _Layer(template.experts, template.weights if weights is None else weights,
            template.sequences, template.gu_kind, template.down_kind,
            ptrs=template.ptrs, host_ptrs=template.host_ptrs,
            compute_to_original=template.compute_to_original,
            original_to_compute_host=template.original_to_compute_host,
            original_to_compute=template.original_to_compute, order_mode=template.order_mode)
        if layer.original_to_compute is not None:
            layer.mapped_ids = self._cp.empty((self._T, self._K), self._cp.int32)
        if self.routed_stream:
            layer.counts_owner = self._cp.cuda.alloc_pinned_memory(layer.experts.n_experts * 4)
            layer.counts = np.frombuffer(layer.counts_owner, np.int32, count=layer.experts.n_experts)
            layer.counts_event = self._cp.cuda.Event(disable_timing=True)
        return layer

    def _restore_metadata(self, moes):
        cached = self._metadata_cache
        if cached is None or cached['key'] != self._metadata_key(moes):
            if cached is not None and cached['source_snapshot'] is not None:
                self.counters['source_snapshot_invalidations'] += 1
            self._metadata_cache = None
            return None
        bound = cached['source_snapshot']
        if self.source_snapshot and bound is not None:
            try:
                guarded = self._source_snapshot_guard(cached['layers'])
            except BaseException:
                self.counters['source_snapshot_invalidations'] += 1
                raise
            if guarded is None or guarded[0] != bound['token']:
                self.counters['source_snapshot_invalidations'] += 1
                self._metadata_cache = None
                return None
            resolved = [None] * len(cached['layers'])
            self.counters['source_snapshot_hits'] += 1
            self.counters['source_snapshot_host_layouts_avoided'] += bound['host_bundles']
            self.counters['source_snapshot_provider_lookups_avoided'] += bound['provider_lookups']
        else:
            if self.source_snapshot:
                self.counters['source_snapshot_fallbacks'] += 1
            signatures, resolved = self._metadata_signatures(cached['layers'], resolve=True)
            if signatures != cached['signatures']:
                self._metadata_cache = None
                return None
        for template, bundles in zip(cached['layers'], resolved):
            # The template contains only immutable placement/pointer metadata.
            # Every route/count/event/launch record starts empty for this chunk.
            layer = self._chunk_layer(template, None if bundles is None else
                                      [bundles[e] for e in template.compute_to_original])
            self._layers.append(layer)
            self._seq.extend(weights for weights, seq in zip(layer.weights, layer.sequences) if seq is not None)
        self._direct = list(cached['direct'])
        self._seq_routes = list(cached['seq_routes'])
        self._source_owners = list(cached['source_owners'])
        self._metadata_cache_hit = True
        self.counters['metadata_cache_hits'] += 1
        return cached['largest']

    def _save_metadata(self, moes, largest):
        templates = tuple(_Layer(layer.experts, layer.weights, tuple(layer.sequences),
            layer.gu_kind, layer.down_kind, ptrs=layer.ptrs, host_ptrs=layer.host_ptrs,
            compute_to_original=layer.compute_to_original,
            original_to_compute_host=layer.original_to_compute_host,
            original_to_compute=layer.original_to_compute, order_mode=layer.order_mode)
            for layer in self._layers)
        signatures, _ = self._metadata_signatures(templates, resolve=False)
        owners = [self._prefill_source]
        for m in moes:
            executor = m.experts.expert_executor
            owners.extend((executor, getattr(executor, 'host_provider', None),
                           getattr(executor, '_resident_source', None)))
        self._metadata_cache = dict(key=self._metadata_key(moes), layers=templates,
            signatures=signatures, direct=tuple(self._direct), seq_routes=tuple(self._seq_routes),
            source_owners=tuple(self._source_owners), owners=owners,
            largest=largest, entries=None, source_snapshot=None)
        self._bind_source_snapshot(self._metadata_cache)
        self.counters['metadata_cache_misses'] += 1

    def begin_chunk(self, model, token_count, topk=None):
        """Snapshot/protect all layers and start staging before the layer loop.

        model.blocks[*].moe.experts supplies d_model/d_ff/n_experts/layer_id and
        expert_executor; topk may instead be derived from every moe.spec.top_k.
        Host sources are resolved ONLY here, on the calling thread, and retained
        through retirement. Returns self. A failed begin retires partial work.
        """
        if self._closed or self._active:
            raise RuntimeError('pipeline is closed or already has an active chunk')
        self.last_route_counts = None
        if self._model is not None and self._model is not model:
            raise RuntimeError('pipeline belongs to a different model')
        if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < self.stream_min:
            raise ValueError(f'long native path requires token_count >= {self.stream_min}; CPU/MMQ is not implemented')
        moes = [b.moe for b in model.blocks]
        if any(getattr(m.experts.expert_executor, '_decode_segment', None) is not None for m in moes):
            raise RuntimeError('Enter prefill phase before allocating pipeline buffers')
        if not moes:
            raise ValueError('model has no MoE layers')
        if topk is None:
            ks = {m.spec.top_k for m in moes}
            if len(ks) != 1:
                raise ValueError('top_k must agree across layers')
            topk = ks.pop()
        if isinstance(topk, bool) or not isinstance(topk, int) or topk < 1:
            raise ValueError('topk must be a positive integer')
        import cupy as cp
        from .expert_residency import ExpertKey
        if cp.cuda.runtime.getDevice() != 0:
            raise RuntimeError('native pipeline requires CUDA device 0')
        if self.host_mode == 'native' and cp.cuda.runtime.is_hip:
            raise RuntimeError('native host issuer requires CUDA, not HIP')
        self.wave_fences = (self.host_mode == 'native' and
                            os.getenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '0') == '1')
        self.metadata_cache = os.getenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '0') == '1'
        self.source_snapshot = os.getenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '0') == '1'
        if self.source_snapshot and not self.metadata_cache:
            self._metadata_cache = None
            raise ValueError('source snapshots require MINI_LLM_NATIVE_PREFILL_METADATA_CACHE=1')
        self._metadata_cache_hit = False
        if not self.metadata_cache:
            self._metadata_cache = None
        self._cp, self._parent = cp, threading.get_ident()
        self._compute = cp.cuda.get_current_stream()
        self._scopes = ExitStack()
        self._layers, self._seq, self._snapshots = [], [], []
        self._direct, self._source_owners = [], []
        self._seq_routes, self._queue_done = [], []
        self._queue_copies = 0
        self._threads = []
        self._stop, self._error = False, None
        self._issued = self._consumed = self._next_job = self._next_layer = 0
        self._active = True
        self._chunk_failed = False
        self._T, self._K = token_count, topk
        try:
            executors = {}
            for m in moes:
                ex = m.experts
                if ex.d_model <= 0 or ex.d_model % 256 or ex.d_ff <= 0 or ex.d_ff % 128:
                    raise ValueError('source geometry requires D%256=0 and F%128=0')
                if not 1 <= topk <= ex.n_experts <= 1024:
                    raise ValueError('require 1 <= topk <= experts <= 1024')
                if self.routed_stream and ex.n_experts > 512:
                    raise ValueError('routed_stream supports at most 512 counts per layer')
                executor = ex.expert_executor
                if executor.cache._admission_limit != 0:
                    raise ValueError('native pipeline requires frozen admission')
                # Enter every scope before reading ANY resident pointer.
                self._scopes.enter_context(executor.dispatch_scope(ex.layer_id, range(ex.n_experts)))
                executors[id(executor)] = executor
            for executor in executors.values():
                self._snapshots.append((executor, dict(executor.cache.resident)))
            restored = self._restore_metadata(moes) if self.metadata_cache else None
            largest = 0 if restored is None else restored
            for m in (moes if restored is None else ()):
                ex, bundles, sequences, formats = m.experts, [], [], set()
                first_sequence = len(self._seq)
                registered = [False] * ex.n_experts
                executor = ex.expert_executor
                snapshot = next(s for e, s in self._snapshots if e is executor)
                for e in range(ex.n_experts):
                    key = ExpertKey(executor.model_id, ex.layer_id, e)
                    entry = snapshot.get(key)
                    if entry is not None:
                        handle = entry[0]
                        weights = (handle.gate, handle.up, handle.down)
                        seq = None
                    else:
                        source = (self._prefill_source if executor is self._prefill_executor and
                                  key in self._prefill_source.bundles else None)
                        weights = tuple(source.weights(key) if source is not None else
                                        executor.cpu_source_weights(key))
                        seq = len(self._seq)
                        self._seq.append(weights)
                    formats.add(self._validate_weights(weights, ex, cp, entry is not None))
                    if entry is None:
                        pointer = 0
                        source = (source if source is not None else
                                  getattr(executor, '_resident_source', None)) if (
                                      self.direct_host or self.prioritize_registered) else None
                        if source is not None:
                            # dma_pointer attests that the COMPLETE blob is registered.
                            # Validate against the exact views captured above, not a
                            # separately resolved bundle or an unchecked integer.
                            pointer = source.dma_pointer(key)
                            if isinstance(pointer, bool) or not isinstance(pointer, int) or pointer < 0:
                                raise ValueError('invalid direct DMA pointer')
                            if pointer:
                                offset = 0
                                for w in weights:
                                    if w.data.ctypes.data != pointer + offset:
                                        raise ValueError('direct DMA pointer requires contiguous G/U/D blob layout')
                                    offset += w.data.nbytes
                                if not any(owner is source for owner in self._source_owners):
                                    self._source_owners.append(source)
                        registered[e] = bool(pointer)
                        self._direct.append(pointer if self.direct_host else 0)
                        self._seq_routes.append((len(self._layers), e))
                    bundles.append(weights)
                    sequences.append(seq)
                    largest = max(largest, sum(w.data.nbytes for w in weights))
                if len(formats) != 1:
                    raise ValueError('each layer requires homogeneous packed formats')
                gu, down = formats.pop()
                order = tuple(range(ex.n_experts))
                if self.prioritize_registered and any(registered):
                    order = tuple(sorted(order, key=lambda e:
                        (sequences[e] is not None and not registered[e], e)))
                inverse = np.empty(ex.n_experts, np.int32)
                inverse[list(order)] = np.arange(ex.n_experts, dtype=np.int32)
                layer = _Layer(ex, bundles, sequences, gu, down,
                    compute_to_original=order, original_to_compute_host=inverse)
                if order != tuple(range(ex.n_experts)):
                    # Source resolution/protection used original keys above. Only
                    # the chunk's internal walk and count indices are permuted.
                    direct = [0 if seq is None else self._direct[seq] for seq in sequences]
                    del self._seq[first_sequence:]
                    del self._direct[first_sequence:]
                    del self._seq_routes[first_sequence:]
                    layer.weights, layer.sequences = [], []
                    for compute, original in enumerate(order):
                        weights = bundles[original]
                        seq = None
                        if sequences[original] is not None:
                            seq = len(self._seq)
                            self._seq.append(weights)
                            self._direct.append(direct[original])
                            self._seq_routes.append((len(self._layers), compute))
                        layer.weights.append(weights)
                        layer.sequences.append(seq)
                    layer.original_to_compute = cp.asarray(inverse)
                    layer.order_mode = 'registered_first'
                self._layers.append(self._chunk_layer(layer))
            # Alignment is ring-slot alignment only, never a change to GGUF blobs.
            stride = (largest + 255) // 256 * 256
            capacity = min(self.ring_slots, self.device_ring_bytes // stride)
            if capacity < 2:
                raise ValueError('device_ring_bytes cannot fit two expert slots')
            self.capacity, self.slot_bytes = capacity, stride
            key = (capacity, stride, self.host_depth)
            if key != self._buffers_key:
                self._device = cp.empty((capacity, stride), cp.uint8)
                self._host_owner = cp.cuda.alloc_pinned_memory(self.host_depth * stride)
                self._host = np.frombuffer(self._host_owner, np.uint8,
                                    count=self.host_depth * stride).reshape(self.host_depth, stride)
                self._copied = [cp.cuda.Event(disable_timing=True) for _ in range(capacity)]
                self._used = [cp.cuda.Event(disable_timing=True) for _ in range(capacity)]
                self._dma = [cp.cuda.Event(disable_timing=True) for _ in range(self.host_depth)]
                self._buffers_key = key
            if self._copy is None:
                self._copy = cp.cuda.Stream(non_blocking=True)
                self._combine = cp.RawKernel(_COMBINE, 'rank_combine', options=('--std=c++17',))
                self._group_weights = cp.RawKernel(_COMBINE, 'group_weights', options=('--std=c++17',))
            if self.routed_stream:
                self._queue_done = [cp.cuda.Event(disable_timing=True)
                                    for _ in range(self.routed_stream_depth)]
            self._ready = [-1] * self.host_depth
            for layer in (() if self._metadata_cache_hit else self._layers):
                table = np.empty((layer.experts.n_experts, 3), np.int64)
                for e, (weights, seq) in enumerate(zip(layer.weights, layer.sequences)):
                    offset = 0
                    for j, w in enumerate(weights):
                        table[e, j] = (w.data.data.ptr if seq is None else
                            self._device.data.ptr + (seq % capacity) * stride + offset)
                        offset += w.data.nbytes
                layer.host_ptrs = table  # Retain async upload owner until the fence.
                layer.ptrs = cp.asarray(table)
            if self.metadata_cache and not self._metadata_cache_hit:
                self._save_metadata(moes, largest)
            self._copy.wait_event(self._compute.record())
            self._model = model
            if self.host_mode == 'native':
                from .native_prefill_issuer import NativePrefillIssuer
                self._native_issuer = NativePrefillIssuer(self)
                return self
            self._threads = [threading.Thread(target=self._stage, name=f'native-stage-{i}')
                             for i in range(self.workers) if any(p == 0 for p in self._direct)]
            self._threads.append(threading.Thread(target=self._issue, name='native-copy-issuer'))
            for thread in self._threads:
                thread.start()
            return self
        except BaseException:
            self._metadata_cache = None
            self.end_chunk()
            raise

    def _fail(self, error):
        if self._native_issuer is not None:
            self._native_issuer.fail(error)
        with self._cv:
            if self._error is None:
                self._error = error
            self._stop = True
            self._cv.notify_all()

    def _raise_error(self):
        if self._native_issuer is not None and self._error is None:
            try:
                self._native_issuer.check()
            except RuntimeError as error:
                self._error = error
        if self._error is not None:
            raise RuntimeError('native prefill background worker failed') from self._error

    def _publish_counts(self, layer, counts):
        """Compute-stream D2H only; publication is not completion."""
        cp = self._cp
        cp.cuda.runtime.memcpyAsync(layer.counts.ctypes.data, counts.data.ptr,
            layer.counts.nbytes, cp.cuda.runtime.memcpyDeviceToHost, self._compute.ptr)
        layer.counts_event.record(self._compute)
        with self._cv:
            layer.counts_submitted = True
            self.counters['route_count_bytes'] += layer.counts.nbytes
            self.counters['route_count_copies'] += 1
            self._cv.notify_all()
        if self._native_issuer is not None:
            self._native_issuer.publish(self._next_layer)

    def _route_status(self, idx):
        """None until counts complete; thereafter True=used, False=unused."""
        if not self.routed_stream:
            return None
        li, expert = self._seq_routes[idx]
        layer = self._layers[li]
        with self._cv:
            if not layer.counts_submitted:
                return None
            if not layer.counts_ready:
                if not layer.counts_event.done:
                    return None
                layer.counts_ready = True
            return bool(layer.counts[expert] > 0)

    def _known_unused(self, idx):
        return self._route_status(idx) is False

    def _stage_one(self, idx):
        """RAM-only seam for synthetic delayed/failing worker tests."""
        offset = 0
        dst = self._host[idx % self.host_depth].ctypes.data
        for w in self._seq[idx]:
            ctypes.memmove(dst + offset, w.data.ctypes.data, w.data.nbytes)
            offset += w.data.nbytes
        with self._cv:
            self.counters['host_copy_bytes'] += offset
            self.counters['host_copies'] += len(self._seq[idx])

    def _stage(self):
        try:
            with self._cp.cuda.Device(0):
                while True:
                    with self._cv:
                        if self._stop or self._next_job >= len(self._seq):
                            return
                        idx = self._next_job
                        self._next_job += 1
                        if self._direct[idx]:
                            continue
                        self._cv.wait_for(lambda: self._stop or self._issued > idx - self.host_depth)
                        if self.selective_unpinned:
                            # No source reads while routing is unknown. Event
                            # completion has no CV notification, so poll without
                            # a blocking CUDA wait; _fail/end_chunk wake aborts.
                            while not self._stop and self._route_status(idx) is None:
                                self._cv.wait(timeout=.001)
                        if self._stop:
                            return
                    # Host memory cannot be overwritten until its prior DMA ends.
                    if idx >= self.host_depth:
                        self._dma[idx % self.host_depth].synchronize()
                    if not self._known_unused(idx):
                        self._stage_one(idx)
                    # Even a skipped bounce entry must publish ready: the issuer
                    # cannot release this host slot while a worker still owns it.
                    with self._cv:
                        self._ready[idx % self.host_depth] = idx
                        self._cv.notify_all()
        except BaseException as exc:
            self._fail(exc)

    def _issue(self):
        try:
            cp = self._cp
            with cp.cuda.Device(0), self._copy:
                for idx, weights in enumerate(self._seq):
                    sl, hs = idx % self.capacity, idx % self.host_depth
                    with self._cv:
                        self._cv.wait_for(lambda: self._stop or (
                            idx < self._consumed + self.capacity and
                            (self._direct[idx] or self._ready[hs] == idx)))
                        if self._stop:
                            return
                    # Query, never synchronize a queue event: stop and newly
                    # published zeros must remain observable while the link waits.
                    if self.routed_stream:
                        while (not self._known_unused(idx) and
                               self._queue_copies >= self.routed_stream_depth and
                               not self._queue_done[self._queue_copies % self.routed_stream_depth].done):
                            with self._cv:
                                if self._stop:
                                    return
                                self._cv.wait(timeout=.001)
                    skip = self._known_unused(idx)
                    if idx >= self.capacity:
                        self._copy.wait_event(self._used[sl])
                    size = sum(w.data.nbytes for w in weights)
                    if not skip:
                        cp.cuda.runtime.memcpyAsync(self._device.data.ptr + sl * self.slot_bytes,
                            self._direct[idx] or self._host[hs].ctypes.data, size,
                            cp.cuda.runtime.memcpyHostToDevice, self._copy.ptr)
                        if not self._direct[idx]:
                            self._dma[hs].record(self._copy)
                        if self.routed_stream:
                            self._queue_done[self._queue_copies % self.routed_stream_depth].record(self._copy)
                            self._queue_copies += 1
                    # A skipped slot still participates in ordered copy/use waits.
                    self._copied[sl].record(self._copy)
                    with self._cv:
                        if skip:
                            self.counters['skipped_bytes'] += size
                            self.counters['skipped_copies'] += 1
                        else:
                            path = 'direct_dma' if self._direct[idx] else 'bounce_dma'
                            self.counters[path + '_bytes'] += size
                            self.counters[path + '_copies'] += 1
                            self.counters['weight_bytes_streamed'] += size
                            self.counters['experts_streamed'] += 1
                        self._issued = idx + 1
                        self._cv.notify_all()
        except BaseException as exc:
            self._fail(exc)

    def _check_snapshot(self):
        for executor, snapshot in self._snapshots:
            current = executor.cache.resident
            if (executor.cache._admission_limit != 0 or current.keys() != snapshot.keys() or
                    any(current[k][0] is not v[0] for k, v in snapshot.items())):
                raise RuntimeError('frozen placement snapshot changed during chunk')

    def _get_workspace(self, ex):
        key = (self._T, self._K, ex.n_experts, ex.d_model, ex.d_ff, self.weighted_down)
        if self._workspace_key != key:
            cp, r = self._cp, self._T * self._K
            self._workspace = (native.allocate_group(r, ex.n_experts, self._K),
                cp.empty((self._T, ex.d_model // 64, 80), cp.uint8),
                cp.empty((r, ex.d_ff // 64, 80), cp.uint8),
                cp.empty((r,), cp.float32) if self.weighted_down else
                cp.empty((r, ex.d_model), cp.float32))
            self._workspace_key = key
        return self._workspace

    def _group_routes(self, layer, ids, tb):
        grouped_ids = ids
        if layer.original_to_compute is not None:
            self._cp.take(layer.original_to_compute, ids, out=layer.mapped_ids)
            grouped_ids = layer.mapped_ids
        native.group(grouped_ids, layer.experts.n_experts, out=tb)
        if self.routed_stream:
            self._publish_counts(layer, tb.counts)

    def prepare_routes(self, experts, ids):
        """Group/publish the next layer once, before independent shared work.

        No activation quantization or expert launch occurs here. The caller must
        pass the same contiguous ID buffer to run and must not mutate it between
        preparation and execution. Any preparation failure aborts this chunk;
        end_chunk still drains all consumers and releases the pending owners.
        """
        try:
            if not self._active:
                raise RuntimeError('begin_chunk is required')
            self._check_parent()
            self._raise_error()
            self._check_snapshot()
            if (self._next_layer >= len(self._layers) or
                    self._layers[self._next_layer].experts is not experts):
                raise ValueError('prepare_routes must follow the chunk layer order exactly')
            native._array(ids, np.int32, 'ids', (self._T, self._K))
            layer = self._layers[self._next_layer]
            if layer.route_workspace is not None or layer.counts_submitted:
                raise RuntimeError('routes already prepared for this layer')
            layer.route_ids = ids
            layer.route_workspace = self._get_workspace(experts)
            self._group_routes(layer, ids, layer.route_workspace[0])
            layer.routes_prepared = True
            self.counters['early_route_preparations'] += 1
            if self.routed_stream:
                self.counters['early_route_publications'] += 1
        except BaseException as error:
            self.last_route_counts = None
            self._chunk_failed = True
            if self._active:
                self._fail(error)
            raise

    def run(self, experts, x, routes, ids):
        try:
            return self._run(experts, x, routes, ids)
        except BaseException:
            self.last_route_counts = None
            self._chunk_failed = True
            raise

    def _run(self, experts, x, routes, ids):
        """Quantize once, group on GPU, execute ordered waves, rank-order fmaf.

        x: contiguous CUDA0 FP32 [T,D]; routes: FP32 [T,K]; ids: INT32 [T,K].
        All metadata uses ALL T*K routes and ALL E experts, never wave counts.
        Output owns its allocation (not overwritten by subsequent run calls).
        """
        if not self._active:
            raise RuntimeError('begin_chunk is required')
        self._check_parent()
        self._raise_error()
        self._check_snapshot()
        if self._next_layer >= len(self._layers) or self._layers[self._next_layer].experts is not experts:
            raise ValueError('run must follow the chunk layer order exactly')
        native._array(x, np.float32, 'x', (self._T, experts.d_model))
        native._array(routes, np.float32, 'routes', (self._T, self._K))
        native._array(ids, np.int32, 'ids', (self._T, self._K))
        layer = self._layers[self._next_layer]
        cp, stream = self._cp, self._compute
        if layer.routes_prepared and ids.data.ptr != layer.route_ids.data.ptr:
            raise ValueError('run must use the same ID buffer as prepare_routes')
        tb, xa, H, Dm = (layer.route_workspace if layer.routes_prepared else
                         self._get_workspace(experts))
        native.quantize(x, out=xa)
        if not layer.routes_prepared:
            self._group_routes(layer, ids, tb)
        launch_options = {}
        if self.weighted_down:
            out = cp.zeros((self._T, experts.d_model), cp.float32)
            self._group_weights(((routes.size + 255) // 256,), (256,),
                (tb.slot, routes, Dm, np.int32(routes.size)))
            launch_options = dict(grouped_weights=Dm, output=out)
            Dm = None
            self.counters['weighted_down_layers'] += 1
            self.counters['weighted_down_materialization_bytes_avoided'] += (
                self._T * self._K * experts.d_model * 4)
        e0 = 0
        if self.native_submit:
            try:
                from .native_prefill_issuer import LayerSubmission
                plan = native.prepare_execute(self._T * self._K, experts.n_experts,
                    layer.ptrs, xa, tb, embd=experts.d_model, ff=experts.d_ff,
                    gu_kind=layer.gu_kind, down_kind=layer.down_kind, H=H, Dm=Dm,
                    **launch_options)
                layer.submission = LayerSubmission(plan, layer.sequences, stream.ptr, self._next_layer)
                result = self._native_issuer.run_layer(layer.submission)
                self._issued, self._consumed = result.issued, result.consumed
                self.counters['batches'] += result.batches
                for weights, seq in zip(layer.weights, layer.sequences):
                    if seq is None:
                        self.counters['resident_reads'] += 1
                        self.counters['resident_weight_bytes'] += sum(w.data.nbytes for w in weights)
                e0 = experts.n_experts
            except BaseException as error:
                self._fail(error)
                self._raise_error()
        while e0 < experts.n_experts:
            e1, streamed = e0, []
            while e1 < experts.n_experts and e1 - e0 < 128:
                seq = layer.sequences[e1]
                if seq is not None:
                    if len(streamed) == max(1, self.capacity // 3):
                        break
                    streamed.append(seq)
                e1 += 1
            if streamed:
                if self._native_issuer is not None:
                    try:
                        self._issued = self._native_issuer.wait_issued(streamed[-1] + 1, stream.ptr)
                    except RuntimeError as error:
                        self._fail(error)
                        self._raise_error()
                else:
                    with self._cv:
                        self._cv.wait_for(lambda: self._error is not None or self._issued > streamed[-1])
                        self._raise_error()
                    stream.wait_event(self._copied[streamed[-1] % self.capacity])
            native.execute_batch(e0, e1, self._T * self._K, experts.n_experts,
                layer.ptrs, xa, tb, embd=experts.d_model, ff=experts.d_ff,
                gu_kind=layer.gu_kind, down_kind=layer.down_kind, H=H, Dm=Dm,
                **launch_options)
            if self._native_issuer is not None:
                if streamed:
                    self._native_issuer.consume(streamed[-1] + 1, stream.ptr)
                    self._consumed = streamed[-1] + 1
            else:
                for seq in streamed:
                    self._used[seq % self.capacity].record(stream)
                if streamed:
                    with self._cv:
                        self._consumed = streamed[-1] + 1
                        self._cv.notify_all()
            for e in range(e0, e1):
                if layer.sequences[e] is None:
                    self.counters['resident_reads'] += 1
                    self.counters['resident_weight_bytes'] += sum(w.data.nbytes for w in layer.weights[e])
            self.counters['batches'] += 1
            e0 = e1
        if not self.weighted_down:
            out = cp.empty((self._T, experts.d_model), cp.float32)
            self._combine(((out.size + 255) // 256,), (256,),
                (Dm, tb.slot, routes, out, np.int32(self._T), np.int32(experts.d_model), np.int32(self._K)))
        self._next_layer += 1
        self.counters['layers'] += 1
        return out

    def end_chunk(self):
        """Stop/join staging and issuance, fence once, release snapshot scopes.

        Legal after a partial chunk or failed run. Background failures propagate
        after cleanup; the owner remains reusable. No per-layer host GPU fences.
        """
        if not self._active:
            return
        self._check_parent()
        self.last_route_counts = None
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        try:
            if self._native_issuer is not None:
                self._native_issuer.stop_join()
                self.counters.update(self._native_issuer.counters())
                try:
                    self._native_issuer.check()
                except RuntimeError as error:
                    if self._error is None:
                        self._error = error
            for thread in self._threads:
                if thread.ident is not None:
                    thread.join()
            if self._copy is not None:
                self._compute.wait_event(self._copy.record())
            self._compute.synchronize()
            if (self.routed_stream and self._error is None and not self._chunk_failed and
                    self._next_layer == len(self._layers) and
                    all(layer.counts_submitted and layer.counts_event.done for layer in self._layers)):
                self.last_route_counts = tuple(
                    (layer.experts.layer_id, original, int(layer.counts[compute]))
                    for layer in self._layers
                    for original, compute in enumerate(layer.original_to_compute_host))
        except BaseException:
            self._metadata_cache = None
            raise
        finally:
            if (self._error is not None or self._chunk_failed or
                    self._next_layer != len(self._layers)):
                self._metadata_cache = None
            if self._native_issuer is not None:
                self._native_issuer.close()
                self._native_issuer = None
            self._scopes.close()
            self._threads = []
            self._layers, self._seq, self._snapshots = [], [], []
            self._direct, self._source_owners = [], []
            self._seq_routes, self._queue_done = [], []
            self._active = False
        self._raise_error()

    def release_device_workspace(self):
        """Model-lock phase seam after fencing; keep the host source and config."""
        if self._closed or self._active:
            raise RuntimeError('Workspace release requires an inactive open pipeline')
        if getattr(self, '_compute', None) is not None:
            self._check_parent()
        released = self.resident_device_bytes
        self._metadata_cache = None
        self._metadata_cache_hit = False
        self._device = self._workspace = None
        self._buffers_key = self._workspace_key = None
        self._host = self._host_owner = None
        self._copied = self._used = self._dma = None
        return released

    def close(self):
        """Retire any chunk and release persistent allocations, even on failure."""
        try:
            self.end_chunk()
        finally:
            self._device = self._host = self._host_owner = self._workspace = None
            self._copy = self._combine = None
            self._copied = self._used = self._dma = None
            self._closed = True
            self._metadata_cache = None
            if self._prefill_source is not None:
                self._prefill_source.close()
                self._prefill_source = self._prefill_executor = None
