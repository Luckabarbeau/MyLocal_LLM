"""Static metadata versus variable-length chunk ownership.

CPU tests never import CuPy. Synthetic GPU checks require both the existing GPU
UUID gate and MINI_LLM_RUN_PREFILL_LENGTH_GPU=1; they never load a model.
"""
from contextlib import ExitStack
from dataclasses import fields
import os
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pytest

from mini_llm.ops import native_prefill_cuda as native
from mini_llm.ops.native_prefill_pipeline import NativePrefillPipeline, _Layer


LENGTHS = (128, 129, 256, 128)
STATIC_FIELDS = {'experts', 'weights', 'sequences', 'gu_kind', 'down_kind',
                 'ptrs', 'host_ptrs', 'compute_to_original',
                 'original_to_compute_host', 'original_to_compute', 'order_mode'}


class CPUArrays:
    """Only the allocation interface needed by chunk metadata, not a GPU mock."""
    empty = staticmethod(np.empty)
    int32, uint8, float32 = np.int32, np.uint8, np.float32
    cuda = NS(alloc_pinned_memory=bytearray, Event=lambda **kwargs: object())


@pytest.fixture
def cpu_cache():
    from mini_llm.ops.expert_residency import ExpertKey

    p = NativePrefillPipeline(stream_min=1, ring_slots=3, host_depth=2,
        direct_host=True, prioritize_registered=True, routed_stream=True,
        selective_unpinned=True)
    p._cp, p._T, p._K = CPUArrays, 128, 3
    p._compute = NS(ptr=17)
    p._device = NS(data=NS(ptr=4096), nbytes=4096)
    p.metadata_cache = True
    calls, sources = [], {}
    executor = NS(model_id='cpu-length-metadata', host_provider=object(), _resident_source=None)

    def lookup(key):
        calls.append(key)
        return sources[key]

    executor.cpu_source_weights = lookup
    ex = NS(expert_executor=executor, layer_id=0, n_experts=4, d_model=256, d_ff=128)
    for e in range(ex.n_experts):
        sources[ExpertKey(executor.model_id, 0, e)] = tuple(
            NS(shape=shape, quant_type=kind, data=np.zeros(size, np.uint8))
            for shape, kind, size in [((128, 256), 'IQ2_S', 10496),
                                      ((128, 256), 'IQ2_S', 10496),
                                      ((256, 128), 'IQ4_NL', 18432)])
    order = (1, 0, 2, 3)
    weights = [sources[ExpertKey(executor.model_id, 0, e)] for e in order]
    layer = _Layer(ex, weights, tuple(range(4)), 'IQ2_S', 'IQ4_NL',
        ptrs=object(), host_ptrs=object(), compute_to_original=order,
        original_to_compute_host=np.array(order, np.int32),
        original_to_compute=np.array(order, np.int32), order_mode='registered_first')
    p._layers, p._snapshots = [layer], [(executor, {})]
    p._seq = list(weights)
    p._direct, p._seq_routes, p._source_owners = [0]*4, [(0, e) for e in range(4)], []
    moes = [NS(experts=ex)]
    p._save_metadata(moes, 40960)
    p._layers, p._seq = [], []
    return p, moes, executor, sources, calls


def test_cpu_static_key_excludes_only_token_count(cpu_cache):
    p, moes, _, _, _ = cpu_cache
    key = p._metadata_key(moes)
    for length in LENGTHS:
        p._T = length
        assert p._metadata_key(moes) == key
    p._K = 2
    assert p._metadata_key(moes) != key


@pytest.mark.parametrize('change', ['ring_slots', 'device_ring_bytes', 'host_depth',
    'direct_host', 'prioritize_registered', 'routed_stream', 'selective_unpinned',
    'native_submit', 'host_mode', 'source_snapshot', 'stream', 'device',
    'device_pointer', 'provider', 'source', 'geometry'])
def test_cpu_static_compatibility_boundaries(cpu_cache, change):
    p, moes, executor, _, _ = cpu_cache
    key = p._metadata_key(moes)
    if change == 'stream':
        p._compute = NS(ptr=18)
    elif change == 'device':
        p._device = NS(data=NS(ptr=4096))
    elif change == 'device_pointer':
        p._device.data.ptr += 4096
    elif change == 'provider':
        executor.host_provider = object()
    elif change == 'source':
        executor._resident_source = object()
    elif change == 'geometry':
        moes[0].experts.d_ff *= 2
    elif change == 'host_mode':
        p.host_mode = 'native'
    else:
        value = getattr(p, change)
        setattr(p, change, not value if isinstance(value, bool) else value + 1)
    p._T = 129
    assert p._metadata_key(moes) != key
    assert p._restore_metadata(moes) is None
    assert p._metadata_cache is None


def test_cpu_variable_lengths_refresh_chunk_state_and_custom_lookups(cpu_cache, monkeypatch):
    p, moes, _, _, calls = cpu_cache
    cached = p._metadata_cache
    template = cached['layers'][0]
    monkeypatch.setattr(native, 'allocate_group', lambda r, e, k: NS(routes=r, experts=e, topk=k))
    previous_workspace = None
    for length in LENGTHS:
        p._T = length
        before = len(calls)
        assert p._restore_metadata(moes) == 40960
        assert len(calls) - before == 4  # Unknown providers still resolve every expert.
        layer = p._layers[0]
        assert layer.ptrs is template.ptrs and layer.host_ptrs is template.host_ptrs
        assert layer.original_to_compute is template.original_to_compute
        assert layer.mapped_ids.shape == (length, 3)
        assert layer.counts.shape == (4,)
        assert layer.route_workspace is None and layer.route_ids is None
        assert layer.submission is None and not layer.routes_prepared
        assert not layer.counts_submitted and not layer.counts_ready
        for field in fields(_Layer):
            if field.name not in STATIC_FIELDS:
                default = field.default
                assert getattr(template, field.name) is default
        workspace = p._get_workspace(moes[0].experts)
        assert workspace is p._get_workspace(moes[0].experts)
        assert workspace is not previous_workspace
        assert workspace[0].routes == length * 3
        assert workspace[1].shape == (length, 4, 80)
        assert workspace[2].shape == (length * 3, 2, 80)
        assert workspace[3].shape == (length * 3, 256)
        previous_workspace = workspace
        owners = [weakref.ref(layer.mapped_ids), weakref.ref(layer.counts)]
        layer.route_workspace, layer.route_ids = workspace, object()
        layer.submission = object()
        layer.counts_ready = layer.counts_submitted = layer.routes_prepared = True
        p._layers, p._seq = [], []
        del layer
        assert all(owner() is None for owner in owners)
        assert p._metadata_cache is cached
    assert p.counters['metadata_cache_hits'] == len(LENGTHS)


def test_cpu_chunk_factory_does_not_copy_transient_fields(cpu_cache):
    p, _, _, _, _ = cpu_cache
    template = p._metadata_cache['layers'][0]
    poisoned = _Layer(**vars(template))
    for field in fields(_Layer):
        if field.name not in STATIC_FIELDS:
            setattr(poisoned, field.name, object())
    layer = p._chunk_layer(poisoned)
    assert layer.mapped_ids.shape == (128, 3)
    assert layer.counts.shape == (4,)
    assert layer.counts_event is not poisoned.counts_event
    assert layer.submission is None and layer.route_ids is None and layer.route_workspace is None
    assert not layer.counts_ready and not layer.counts_submitted and not layer.routes_prepared


def test_cpu_custom_provider_changed_pointer_invalidates_across_lengths(cpu_cache):
    p, moes, _, sources, calls = cpu_cache
    key = next(iter(sources))
    gate, up, down = sources[key]
    sources[key] = (NS(**dict(vars(gate), data=gate.data.copy())), up, down)
    p._T = 129
    assert p._restore_metadata(moes) is None
    assert len(calls) == 4 and p._metadata_cache is None


def test_cpu_snapshot_guard_is_rechecked_across_lengths(cpu_cache, monkeypatch):
    p, moes, _, _, calls = cpu_cache
    p.source_snapshot = True
    token, owner = object(), object()
    monkeypatch.setattr(p, '_source_snapshot_guard', lambda layers: (token, (owner,)))
    p._layers = list(p._metadata_cache['layers'])
    p._save_metadata(moes, 40960)
    cached = p._metadata_cache
    assert owner in cached['source_snapshot']['owners']
    p._layers, p._seq = [], []
    p._T = 129
    assert p._restore_metadata(moes) == 40960
    assert not calls and p.counters['source_snapshot_hits'] == 1
    p._layers, p._seq = [], []
    token = object()
    p._T = 256
    assert p._restore_metadata(moes) is None
    assert p._metadata_cache is None and p.counters['source_snapshot_invalidations'] == 1


@pytest.fixture
def length_gpu(request):
    if os.environ.get('MINI_LLM_RUN_PREFILL_LENGTH_GPU') != '1':
        pytest.skip('deferred: set MINI_LLM_RUN_PREFILL_LENGTH_GPU=1 after GPU reservation ends')
    from test_native_prefill_pipeline import UUID
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        pytest.skip('GPU tests require CUDA_VISIBLE_DEVICES=' + UUID)
    cp = pytest.importorskip('cupy')
    if cp.cuda.runtime.getDeviceCount() != 1:
        pytest.skip('exactly the selected GPU0 required')
    cp.cuda.Device(0).use()
    return cp


@pytest.mark.gpu
@pytest.mark.parametrize('native_submit', [False, True])
@pytest.mark.parametrize('selective', [False, True])
@pytest.mark.parametrize('canonical', [False, True])
def test_gpu_variable_lengths_bitexact_cold_references(length_gpu, monkeypatch,
                                                       native_submit, selective, canonical):
    from test_native_prefill_pipeline import (canonical_snapshot_fixture, profiled_fixture,
                                              inputs, warm_profile, exact)
    from mini_llm.ops.expert_residency import ExpertKey
    from mini_llm.ops.resident_expert_source import ResidentPackedExpertSource

    cp = length_gpu
    if canonical:
        model, executor, index = canonical_snapshot_fixture(cp)
    else:
        model, executor, _, _ = profiled_fixture(cp, existing_source=False)
        index = None
    options = dict(host_mode='native', native_submit=native_submit, stream_min=1,
        ring_slots=3, host_depth=2, workers=2, direct_host=True,
        prioritize_registered=True, routed_stream=True, selective_unpinned=selective,
        routed_stream_depth=1)
    p, cold = NativePrefillPipeline(**options), NativePrefillPipeline(**options)
    source = None
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    try:
        selected = [ExpertKey(executor.model_id, layer, 7) for layer in range(2)]
        with ExitStack() as scopes:
            for block in model.blocks:
                ex = block.moe.experts
                scopes.enter_context(executor.dispatch_scope(ex.layer_id, range(ex.n_experts)))
            source = ResidentPackedExpertSource(executor.cpu_source_weights, selected,
                budget_bytes=1024**2, reserve_bytes=0, pin=True)
        executor._resident_source = source
        if not canonical:
            # The synthetic executor lacks the real executor's resident-source lookup.
            original_lookup = executor.cpu_source_weights
            executor.cpu_source_weights = lambda key: (
                source.weights(key) if key in source.bundles else original_lookup(key))
        cached = static_ptrs = entries = None
        saved_outputs = []
        for iteration, length in enumerate(LENGTHS):
            x, weights, ids, ids_host = inputs(cp, 8, T=length)
            # A new cache each time is the per-length cold reference, not a T=128 oracle.
            cold._metadata_cache = None
            reference = warm_profile(cold, model, x, weights, ids)
            p.begin_chunk(model, length, 3)
            assert p._metadata_cache_hit == (iteration != 0)
            if cached is None:
                cached = p._metadata_cache
                static_ptrs = [layer.ptrs for layer in p._layers]
                entries = p._native_issuer._entries
            assert p._metadata_cache is cached and p._native_issuer._entries is entries
            assert p._native_issuer.statistics()['consumed'] == 0
            owners, outputs = [], []
            for i, (block, layer, ref) in enumerate(zip(model.blocks, p._layers, reference)):
                assert layer.ptrs is static_ptrs[i]
                assert layer.order_mode == 'registered_first'
                assert layer.mapped_ids.shape == (length, 3)
                assert not layer.counts_submitted and not layer.counts_ready
                assert not layer.routes_prepared and layer.route_workspace is None
                assert layer.submission is None and layer.route_ids is None
                owners.extend([weakref.ref(layer.mapped_ids), weakref.ref(layer.counts)])
                p.prepare_routes(block.moe.experts, ids)
                assert layer.route_workspace[0].slot.size == length * 3
                assert layer.route_workspace[3].shape == (length * 3, 256)
                value = p.run(block.moe.experts, x, weights, ids)
                exact(cp, value, ref)
                outputs.append(value)
                if native_submit:
                    assert layer.submission.plan.total_routes == length * 3
            layer = None
            p.end_chunk()
            assert all(owner() is None for owner in owners)
            counts = np.bincount(ids_host.ravel(), minlength=8)
            assert p.last_route_counts == tuple((l, e, int(counts[e]))
                                                for l in range(2) for e in range(8))
            assert p._metadata_cache is cached
            for old_values, old_copies in saved_outputs:
                for old, copied in zip(old_values, old_copies):
                    exact(cp, old, copied)
            saved_outputs.append((outputs, [value.copy() for value in outputs]))
        assert p.counters['metadata_cache_hits'] == 3
        assert p.counters['metadata_cache_misses'] == 1
        assert p.counters['metadata_blob_cache_hits'] == 3
        if canonical:
            assert p.counters['source_snapshot_hits'] == 3
        else:
            assert p.counters['source_snapshot_fallbacks'] > 0
    finally:
        p.close()
        cold.close()
        if canonical:
            executor.close()
            index.store.close()
        elif source is not None:
            source.close()
    assert p._metadata_cache is None


@pytest.mark.gpu
@pytest.mark.parametrize('failure', ['partial', 'prepare', 'reset'])
def test_gpu_length_change_failure_and_reset_invalidate(length_gpu, monkeypatch, failure):
    from test_native_prefill_pipeline import model_fixture, inputs, warm_profile, exact

    cp = length_gpu
    model, executor, _ = model_fixture(cp)
    p = NativePrefillPipeline(host_mode='native', native_submit=True, stream_min=1,
        ring_slots=3, host_depth=2, routed_stream=True, selective_unpinned=True)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '0')
    try:
        x, weights, ids, _ = inputs(cp, 8, T=128)
        expected = warm_profile(p, model, x, weights, ids)
        p.begin_chunk(model, 129, 3)
        assert p._metadata_cache_hit
        if failure == 'prepare':
            _, _, changed_ids, _ = inputs(cp, 8, T=129)
            with monkeypatch.context() as patch:
                def fail_group(*args, **kwargs):
                    raise OSError('variable-length grouping failure')
                patch.setattr(native, 'group', fail_group)
                with pytest.raises(OSError, match='variable-length'):
                    p.prepare_routes(model.blocks[0].moe.experts, changed_ids)
            with pytest.raises(RuntimeError, match='background worker'):
                p.end_chunk()
        else:
            p.end_chunk()  # Incomplete retirement must discard the static cache too.
        assert p._metadata_cache is None and not p._active and not executor.protected
        if failure == 'reset':
            warm_profile(p, model, x, weights, ids)
            p.release_device_workspace()
            assert p._metadata_cache is None and p._workspace is None and p._device is None
        actual = warm_profile(p, model, x, weights, ids)
        assert not p._metadata_cache_hit
        for value, ref in zip(actual, expected):
            exact(cp, value, ref)
    finally:
        p.close()
    assert p._metadata_cache is None
