"""Synthetic caller/stager/issuer tests only; never load or run a model.

Every GPU test is gated to the physical GPU0 UUID, including concurrency tests.
The independent scalar CUDA oracle consumes original route order, not the
pipeline's grouping or pointer tables. CPU collection does not import CuPy.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import weakref
from types import SimpleNamespace as NS

import numpy as np
import pytest

from mini_llm.ops import native_prefill_cuda as native
from mini_llm.ops.native_prefill_pipeline import NativePrefillPipeline
from test_triton_native_prefill import decode_numpy, make_weights, oracle, exact

UUID = 'GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d'


def test_import_is_lazy_and_short_path_is_explicit():
    subprocess.run([sys.executable, '-c',
        'import sys; from mini_llm.ops.native_prefill_pipeline import NativePrefillPipeline; '
        'assert "cupy" not in sys.modules'], check=True,
        env=dict(os.environ, MINI_LLM_BACKEND='numpy'))
    p = NativePrefillPipeline()
    assert p.host_mode == 'python' and p._native_issuer is None
    assert not p.direct_host and not p.routed_stream and not p.selective_unpinned
    assert p.routed_stream_depth == 16
    with pytest.raises(TypeError, match='selective_unpinned'):
        NativePrefillPipeline(routed_stream=True, selective_unpinned=1)
    with pytest.raises(TypeError, match='routed_stream'):
        NativePrefillPipeline(routed_stream=1)
    with pytest.raises(TypeError, match='direct_host'):
        NativePrefillPipeline(direct_host=1)
    assert p.device_ring_bytes == 128 * 1024**2 and p.ring_slots == 128
    assert p.host_depth == 16 and 2 <= p.workers <= 4
    with pytest.raises(ValueError, match='CPU/MMQ'):
        p.begin_chunk(None, 3071)
    with pytest.raises(RuntimeError, match='begin_chunk'):
        p.run(None, None, None, None)
    p.end_chunk()
    p.close()
    with pytest.raises(RuntimeError, match='closed'):
        p.begin_chunk(None, 3072)
    source = Path(sys.modules[NativePrefillPipeline.__module__].__file__).read_text()
    assert 'asnumpy' not in source and '.get(' not in source.replace('snapshot.get(', '')
    assert 'fmaf(weights[j], dm[slot[j] * D + d], v)' in source


@pytest.mark.parametrize('kwargs', [dict(ring_slots=1), dict(workers=0),
    dict(host_depth=True), dict(device_ring_bytes=-1), dict(stream_min=0),
    dict(routed_stream_depth=0), dict(routed_stream_depth=True),
    dict(selective_unpinned=True), dict(host_mode='auto')])
def test_configuration_contract(kwargs):
    with pytest.raises(ValueError):
        NativePrefillPipeline(**kwargs)


@pytest.fixture(scope='module')
def gpu():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        pytest.skip('GPU tests require CUDA_VISIBLE_DEVICES='+UUID)
    cp = pytest.importorskip('cupy')
    if cp.cuda.runtime.getDeviceCount() != 1:
        pytest.skip('exactly the selected GPU0 required')
    cp.cuda.Device(0).use()
    return cp


class Executor:
    def __init__(self):
        self.model_id = 'synthetic-native-pipeline'
        self.cache = NS(_admission_limit=0, resident={})
        self.protected = set()
        self.sources, self.calls, self.scopes = {}, [], []

    @contextmanager
    def dispatch_scope(self, layer_id, ids):
        ids = tuple(ids)
        self.scopes.append((layer_id, ids))
        keys = {(layer_id, e) for e in ids}
        self.protected.update(keys)
        try:
            yield
        finally:
            self.protected.difference_update(keys)

    def cpu_source_weights(self, key):
        assert (key.layer_id, key.expert_id) in self.protected
        self.calls.append((threading.get_ident(), key))
        return self.sources[key]


def model_fixture(cp, *, E=8, layers=2, gu='IQ2_S', down='IQ4_NL', resident=(1, 4)):
    from mini_llm.ops.expert_residency import ExpertKey
    executor = Executor()
    blocks, raw = [], []
    for layer_id in range(layers):
        ex = NS(d_model=256, d_ff=128, n_experts=E, layer_id=layer_id,
                expert_executor=executor)
        blocks.append(NS(moe=NS(experts=ex, spec=NS(top_k=3))))
        all_weights = []
        for e in range(E):
            weights = tuple(NS(data=make_weights(kind, n, k, 911+layer_id*101+e*3+j),
                               shape=(n, k), quant_type=kind)
                for j, (kind, n, k) in enumerate(((gu, 128, 256), (gu, 128, 256), (down, 256, 128))))
            key = ExpertKey(executor.model_id, layer_id, e)
            all_weights.append(weights)
            if e in resident:
                dw = [NS(data=cp.asarray(w.data), shape=w.shape, quant_type=w.quant_type) for w in weights]
                handle = NS(gate=dw[0], up=dw[1], down=dw[2])
                executor.cache.resident[key] = (handle, sum(w.data.nbytes for w in weights))
            else:
                executor.sources[key] = weights
        raw.append(all_weights)
    return NS(blocks=blocks), executor, raw


def inputs(cp, E, T=5):
    rng = np.random.default_rng(765)
    x = cp.asarray(rng.normal(0, .2, (T, 256)).astype(np.float32))
    # Deliberately duplicate IDs, leave many unrouted, and use non-ID rank order.
    ids_host = np.resize(np.array([[E-1, 0, 3], [3, 3, 0], [0, E-1, 3]], np.int32), (T, 3))
    weights = cp.asarray(rng.uniform(-.3, .8, (T, 3)).astype(np.float32))
    return x, weights, cp.asarray(ids_host), ids_host


_ORDERED_ORACLE = r'''
extern "C" __global__ void ordered(const float* d, const float* w, float* y, int K) {
    int t=blockIdx.x, col=threadIdx.x;
    float a=0.f;
    for(int j=0;j<K;++j) a=fmaf(w[t*K+j], d[(t*K+j)*256+col], a);
    y[t*256+col]=a;
}
'''


def scalar_reference(cp, x, weights, ids_host, raw):
    """Independent scalar arithmetic, fully selected experts, original routes."""
    T, K = ids_host.shape
    R, D, F = T*K, 256, 128
    rows = cp.asarray(np.repeat(np.arange(T, dtype=np.int32), K))
    xr = x[rows]
    aq, ax = cp.empty((R, D), cp.int8), cp.empty((R, D//32), cp.float32)
    packed = cp.empty((R, D//64, 80), cp.uint8)
    oracle(cp, 'quant')((R, D//32), (1,), (xr, xr, aq, ax, packed, np.int32(D), np.int32(0)))
    route_d = cp.empty((R, D), cp.float32)
    for e in np.unique(ids_host):
        idx = cp.asarray(np.flatnonzero(ids_host.reshape(-1) == e).astype(np.int32))
        n = idx.size
        G, U = cp.empty((n, F), cp.float32), cp.empty((n, F), cp.float32)
        for w, dest in zip(raw[e][:2], (G, U)):
            c, s = decode_numpy(w.data, w.quant_type, F, D)
            oracle(cp, 'linear')((n, F), (1,), (aq[idx], ax[idx], cp.asarray(c), cp.asarray(s), dest,
                np.int32(n), np.int32(F), np.int32(D), np.int32(w.quant_type == 'IQ2_S')))
        hq, hs = cp.empty((n, F), cp.int8), cp.empty((n, F//32), cp.float32)
        hp = cp.empty((n, F//64, 80), cp.uint8)
        oracle(cp, 'quant')((n, F//32), (1,), (G, U, hq, hs, hp, np.int32(F), np.int32(1)))
        w = raw[e][2]
        c, s = decode_numpy(w.data, w.quant_type, D, F)
        de = cp.empty((n, D), cp.float32)
        oracle(cp, 'linear')((n, D), (1,), (hq, hs, cp.asarray(c), cp.asarray(s), de,
            np.int32(n), np.int32(D), np.int32(F), np.int32(0)))
        route_d[idx] = de
    out = cp.empty((T, D), cp.float32)
    cp.RawKernel(_ORDERED_ORACLE, 'ordered')((T,), (D,), (route_d, weights, out, np.int32(K)))
    return out


@pytest.mark.parametrize('gu', native.GU_FORMATS)
@pytest.mark.parametrize('down', native.DOWN_FORMATS)
def test_scalar_oracle_ring_wrap_and_no_route_readback(gpu, monkeypatch, gu, down):
    cp = gpu
    model, executor, raw = model_fixture(cp, gu=gu, down=down)
    x, weights, ids, ids_host = inputs(cp, 8)
    expected = [scalar_reference(cp, x, weights, ids_host, layer) for layer in raw]
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, host_depth=2, workers=2)
    outputs = []
    launches = []
    execute = native.execute_batch

    def tracked(e0, e1, R, E, *args, **kwargs):
        assert (R, E) == (15, 8)
        launches.append((e0, e1))
        return execute(e0, e1, R, E, *args, **kwargs)

    def no_readback(*args, **kwargs):
        raise AssertionError('host route/weight readback')

    try:
        with monkeypatch.context() as patch:
            patch.setattr(cp, 'asnumpy', no_readback)
            patch.setattr(native, 'execute_batch', tracked)
            p.begin_chunk(model, 5)  # derives K=3, all sources already captured
            assert len(executor.calls) == 12
            assert {thread for thread, _ in executor.calls} == {threading.get_ident()}
            assert len(executor.protected) == 16
            for layer in p._layers:
                for e in (1, 4):
                    assert layer.sequences[e] is None
                    assert layer.host_ptrs[e, 0] == layer.weights[e][0].data.data.ptr
            assert p._device.nbytes <= p.device_ring_bytes
            for b in model.blocks:
                outputs.append(p.run(b.moe.experts, x, weights, ids))
            p.end_chunk()
        for out, ref in zip(outputs, expected):
            exact(cp, out, ref)
        assert p.counters['experts_streamed'] == 12  # includes ALL unrouted experts
        assert p.counters['resident_reads'] == 4
        total = sum(w.data.nbytes for layer in raw for trio in layer for w in trio)
        assert p.counters['weight_bytes_streamed'] + p.counters['resident_weight_bytes'] == total
        assert p.counters['layers'] == 2 and p.counters['batches'] == len(launches)
        assert not executor.protected and not p._threads
        # Ring, pinned owners and same-T workspace survive chunk retirement.
        tb, xa, h, dm = p._workspace
        assert p.resident_device_bytes == sum(a.nbytes for a in
            (p._device, tb.scratch, tb.slot, tb.src, xa, h, dm))
        retained = (p._device, p._host_owner, p._workspace)
        p.begin_chunk(model, 5, 3)
        for b in model.blocks:
            p.run(b.moe.experts, x, weights, ids)
        p.end_chunk()
        assert p._device is retained[0] and p._host_owner is retained[1] and p._workspace is retained[2]
    finally:
        p.close()


@pytest.mark.parametrize('resident', [(), tuple(range(16)), (0, 2, 5, 9, 15)])
def test_cross_layer_lookahead_and_interleaved_input(gpu, resident):
    cp = gpu
    model, executor, raw = model_fixture(cp, E=16, layers=3, resident=resident)
    p = NativePrefillPipeline(stream_min=1, ring_slots=128, device_ring_bytes=2*1024**2,
                              host_depth=2, workers=2)
    staged = []
    stage_one = p._stage_one

    def delayed(idx):
        time.sleep(.001 if idx % 2 else .003)
        stage_one(idx)
        staged.append((idx, threading.current_thread().name))

    p._stage_one = delayed
    x, weights, ids, _ = inputs(cp, 16)
    saved = []
    try:
        p.begin_chunk(model, 5, 3)
        if p._seq:
            # Proves copies issue before attention/run, not inline at first MoE.
            with p._cv:
                assert p._cv.wait_for(lambda: p._issued >= min(len(p._seq), p.capacity), timeout=10)
            if len(resident) < 16:
                first_layer_streamed = 16 - len(resident)
                assert p._issued > first_layer_streamed  # cross-layer lookahead
        for i, b in enumerate(model.blocks):
            # New input is produced between calls, as with real attention.
            x = x * np.float32(.75) + np.float32(.01 * i)
            saved.append(p.run(b.moe.experts, x, weights, ids))
        p.end_chunk()
        assert all(np.isfinite(cp.asnumpy(y)).all() for y in saved)
        assert p.counters['layers'] == 3
        assert p.counters['experts_streamed'] == 3*(16-len(resident))
        assert all(name.startswith('native-stage-') for _, name in staged)
        assert sorted(idx for idx, _ in staged) == list(range(len(staged)))
        assert not executor.protected
    finally:
        p.close()


def test_background_failure_propagates_drains_and_can_reuse(gpu):
    cp = gpu
    model, executor, _ = model_fixture(cp, resident=())
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, host_depth=2, workers=2)
    original = p._stage_one

    def fail(idx):
        if idx == 4:
            raise OSError('synthetic RAM source failure')
        original(idx)

    p._stage_one = fail
    p.begin_chunk(model, 5, 3)
    threads = list(p._threads)
    with pytest.raises(RuntimeError, match='background worker') as error:
        p.run(model.blocks[0].moe.experts, x, w, ids)
    assert isinstance(error.value.__cause__, OSError)
    with pytest.raises(RuntimeError, match='background worker'):
        p.end_chunk()
    assert not executor.protected and not p._active and all(not t.is_alive() for t in threads)
    p._stage_one = original
    p.begin_chunk(model, 5, 3)
    for b in model.blocks:
        p.run(b.moe.experts, x, w, ids)
    p.end_chunk()
    p.close()
    assert p._device is None and p._host_owner is None


def test_frozen_contracts_order_validation_and_partial_close(gpu):
    cp = gpu
    model, executor, _ = model_fixture(cp)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=2)
    executor.cache._admission_limit = None
    with pytest.raises(ValueError, match='frozen admission'):
        p.begin_chunk(model, 5, 3)
    assert not p._active and not executor.protected
    executor.cache._admission_limit = 0
    p.begin_chunk(model, 5, 3)
    threads = list(p._threads)
    with pytest.raises(ValueError, match='layer order'):
        p.run(model.blocks[1].moe.experts, x, w, ids)
    with pytest.raises(TypeError, match='float32'):
        p.run(model.blocks[0].moe.experts, x.astype(cp.float16), w, ids)
    with pytest.raises(ValueError, match='shape'):
        p.run(model.blocks[0].moe.experts, x, w[:, :2].copy(), ids)
    executor.cache.resident = dict(executor.cache.resident)
    key = next(iter(executor.cache.resident))
    old = executor.cache.resident.pop(key)
    with pytest.raises(RuntimeError, match='snapshot changed'):
        p.run(model.blocks[0].moe.experts, x, w, ids)
    executor.cache.resident[key] = old
    p.close()  # partial chunks must wake the ring-blocked issuer and stagers
    assert not executor.protected and all(not t.is_alive() for t in threads)


@pytest.mark.parametrize('defect', ['bytes', 'format', 'geometry', 'budget'])
def test_invalid_weight_preparation_is_transactional(gpu, defect):
    cp = gpu
    model, executor, _ = model_fixture(cp, resident=())
    first = next(iter(executor.sources.values()))
    options = {}
    if defect == 'bytes':
        first[0].data = first[0].data[:-1]
    elif defect == 'format':
        first[0].quant_type = 'IQ4_NL'
    elif defect == 'geometry':
        model.blocks[0].moe.experts.d_model = 128
    else:
        options['device_ring_bytes'] = 1
    p = NativePrefillPipeline(stream_min=1, **options)
    with pytest.raises(ValueError):
        p.begin_chunk(model, 5, 3)
    assert not p._active and not executor.protected and not p._threads
    p.close()


class SmallPinnedSource:
    """Source contract without allocating/registering a model-sized mapping."""
    def __init__(self, cp, executor, direct):
        self.bundles, self.pointers, self.owners = {}, {}, []
        self.pointer_calls = []
        for key, weights in executor.sources.items():
            size = sum(w.data.nbytes for w in weights)
            owner = cp.cuda.alloc_pinned_memory(size)
            raw = np.frombuffer(owner, np.uint8, count=size)
            copied, offset = [], 0
            for w in weights:
                view = raw[offset:offset+w.data.nbytes]
                view[:] = w.data.reshape(-1)
                view.flags.writeable = False
                copied.append(NS(data=view, shape=w.shape, quant_type=w.quant_type))
                offset += w.data.nbytes
            self.owners.append(owner)
            self.bundles[key] = tuple(copied)
            self.pointers[key] = raw.ctypes.data if direct(key) else 0
        executor.sources = dict(self.bundles)
        executor._resident_source = self

    def dma_pointer(self, key):
        self.pointer_calls.append((threading.get_ident(), key))
        return self.pointers[key]


@pytest.mark.parametrize('pattern', ['all', 'none', 'alternating', 'runs'])
@pytest.mark.parametrize('depth', [1, 3])
def test_direct_dma_mixed_order_wraps_and_actual_counters(gpu, monkeypatch, pattern, depth):
    cp = gpu
    model, executor, raw = model_fixture(cp, layers=2, resident=())
    selected = lambda key: (pattern == 'all' or
        (pattern == 'alternating' and key.expert_id % 2 == 0) or
        (pattern == 'runs' and key.expert_id in (0, 1, 2, 6, 7)))
    source = SmallPinnedSource(cp, executor, selected)
    x, w, ids, ids_host = inputs(cp, 8)
    expected = [scalar_reference(cp, x, w, ids_host, layer) for layer in raw]
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, host_depth=depth,
                              workers=3, direct_host=True)
    stage_one, memcpy = p._stage_one, cp.cuda.runtime.memcpyAsync
    staged, issued = [], []
    ordered = list(executor.sources)

    def stage(idx):
        assert not selected(ordered[idx])
        time.sleep(.001 if idx % 2 else .003)
        stage_one(idx)
        staged.append(idx)

    def copy(dst, src, size, kind, stream):
        if p._device is not None and p._device.data.ptr <= dst < p._device.data.ptr+p._device.nbytes:
            idx = len(issued) % len(ordered)
            assert p._issued == idx  # publication stays strictly ordered
            key = ordered[idx]
            if selected(key):
                assert src == source.pointers[key]
            else:
                assert src == p._host[idx % depth].ctypes.data
            issued.append((idx, size, bool(selected(key))))
        return memcpy(dst, src, size, kind, stream)

    p._stage_one = stage
    monkeypatch.setattr(cp.cuda.runtime, 'memcpyAsync', copy)
    try:
        for _ in range(2):
            p.begin_chunk(model, 5, 3)
            if pattern == 'all':
                assert [t.name for t in p._threads] == ['native-copy-issuer']
            for block, ref in zip(model.blocks, expected):
                out = p.run(block.moe.experts, x, w, ids)
                exact(cp, out, ref)
            p.end_chunk()
            assert not executor.protected and not p._source_owners
        direct = [(idx, size) for idx, size, flag in issued if flag]
        bounce = [(idx, size) for idx, size, flag in issued if not flag]
        assert len(issued) == 2*len(ordered)
        assert p.counters['direct_dma_bytes'] == sum(size for _, size in direct)
        assert p.counters['direct_dma_copies'] == len(direct)
        assert p.counters['bounce_dma_bytes'] == sum(size for _, size in bounce)
        assert p.counters['bounce_dma_copies'] == len(bounce)
        assert p.counters['host_copy_bytes'] == p.counters['bounce_dma_bytes']
        assert p.counters['host_copies'] == 3*len(bounce)
        assert sorted(staged) == sorted(idx for idx, _ in bounce)
        assert p.counters['weight_bytes_streamed'] == sum(size for _, size, _ in issued)
        assert {tid for tid, _ in source.pointer_calls} == {threading.get_ident()}
    finally:
        p.close()


@pytest.mark.parametrize('defect', ['offset', 'gap', 'noncontiguous', 'negative', 'bool'])
def test_direct_dma_rejects_invalid_pointer_or_layout(gpu, defect):
    cp = gpu
    model, executor, _ = model_fixture(cp, layers=1, resident=())
    source = SmallPinnedSource(cp, executor, lambda key: True)
    key = next(iter(source.bundles))
    weights = source.bundles[key]
    if defect == 'offset':
        source.pointers[key] += 1
    elif defect == 'gap':
        weights[1].data = weights[1].data.copy()
    elif defect == 'noncontiguous':
        weights[0].data = np.repeat(weights[0].data, 2)[::2]
    elif defect == 'negative':
        source.pointers[key] = -1
    else:
        source.pointers[key] = True
    p = NativePrefillPipeline(stream_min=1, direct_host=True)
    try:
        with pytest.raises(ValueError, match='DMA pointer|packed byte'):
            p.begin_chunk(model, 5, 3)
        assert not p._active and not p._threads and not executor.protected
        assert not p._source_owners
    finally:
        p.close()


def test_direct_dma_is_opt_in_and_missing_source_falls_back(gpu):
    cp = gpu
    model, executor, _ = model_fixture(cp, layers=1, resident=())
    source = SmallPinnedSource(cp, executor, lambda key: True)
    source.pointers = {key: -1 for key in source.pointers}
    x, w, ids, _ = inputs(cp, 8)
    for enabled in (False, True):
        if enabled:
            executor._resident_source = None
        p = NativePrefillPipeline(stream_min=1, ring_slots=2, direct_host=enabled)
        try:
            p.begin_chunk(model, 5, 3)
            p.run(model.blocks[0].moe.experts, x, w, ids)
            p.end_chunk()
            assert p.counters['bounce_dma_copies'] == 8
            assert not p.counters['direct_dma_copies']
            assert not source.pointer_calls
        finally:
            p.close()


@pytest.mark.parametrize('failure', ['stage', 'dma', 'partial'])
def test_direct_dma_owner_retained_through_failure_or_partial_retirement(gpu, monkeypatch, failure):
    cp = gpu
    model, executor, _ = model_fixture(cp, layers=2, resident=())
    source = SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    retained = weakref.ref(source)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, host_depth=1, direct_host=True)
    stage_one, memcpy = p._stage_one, cp.cuda.runtime.memcpyAsync

    def stage(idx):
        if idx == 3:
            raise OSError('synthetic direct pipeline staging failure')
        stage_one(idx)

    def copy(dst, src, size, kind, stream):
        if (p._device is not None and p._device.data.ptr <= dst < p._device.data.ptr+p._device.nbytes
                and p._issued == 4):
            raise OSError('synthetic direct DMA failure')
        return memcpy(dst, src, size, kind, stream)

    if failure == 'stage':
        p._stage_one = stage
    if failure == 'dma':
        monkeypatch.setattr(cp.cuda.runtime, 'memcpyAsync', copy)
    try:
        p.begin_chunk(model, 5, 3)
        threads = list(p._threads)
        executor._resident_source = None
        del source
        assert retained() is not None
        assert p._source_owners == [retained()]
        if failure == 'partial':
            p.end_chunk()
        else:
            with pytest.raises(RuntimeError, match='background worker') as error:
                for block in model.blocks:
                    p.run(block.moe.experts, x, w, ids)
            assert isinstance(error.value.__cause__, OSError)
            with pytest.raises(RuntimeError, match='background worker'):
                p.end_chunk()
        assert not p._active and not executor.protected and not p._source_owners
        assert all(not t.is_alive() for t in threads)
        # Drop worker exception tracebacks before checking owner collection.
        p._error = None
        if failure == 'partial':
            assert retained() is None
        p._stage_one = stage_one
        monkeypatch.setattr(cp.cuda.runtime, 'memcpyAsync', memcpy)
        p.begin_chunk(model, 5, 3)
        for block in model.blocks:
            p.run(block.moe.experts, x, w, ids)
        p.end_chunk()
    finally:
        p.close()


@pytest.mark.parametrize('routing', ['none', 'all', 'skewed'])
@pytest.mark.parametrize('source_mode', ['bounce', 'direct', 'mixed'])
@pytest.mark.parametrize('depth', [1, 3])
@pytest.mark.parametrize('selective', [False, True])
def test_routed_stream_exact_counts_wraps_and_partial_waves(gpu, monkeypatch, routing, source_mode, depth, selective):
    cp = gpu
    # Eleven streamed entries leave a partial final two-entry execution wave.
    E, resident = (12, (0,)) if routing == 'none' else (11, ())
    model, executor, raw = model_fixture(cp, E=E, layers=2, resident=resident)
    source = SmallPinnedSource(cp, executor, lambda key:
        source_mode == 'direct' or (source_mode == 'mixed' and key.expert_id % 2 == 0))
    x, w, ids, ids_host = inputs(cp, E)
    if routing == 'none':
        ids_host = np.zeros((5, 3), np.int32)
    elif routing == 'all':
        ids_host = np.resize(np.arange(E, dtype=np.int32), (5, 3))
    ids = cp.asarray(ids_host)
    expected = [scalar_reference(cp, x, w, ids_host, layer) for layer in raw]
    p = NativePrefillPipeline(stream_min=1, ring_slots=7, host_depth=depth,
        workers=3, direct_host=True, routed_stream=True, routed_stream_depth=2,
        selective_unpinned=selective)
    publish, memcpy, execute = p._publish_counts, cp.cuda.runtime.memcpyAsync, native.execute_batch
    counts, copied, waves, staged = [], [], [], []
    stage_one = p._stage_one

    def publish_ready(layer, device_counts):
        publish(layer, device_counts)
        # Deterministic test publication; production only queries the event.
        layer.counts_event.synchronize()
        counts.append(layer.counts.copy())

    def copy(dst, src, size, kind, stream):
        if kind == cp.cuda.runtime.memcpyDeviceToHost:
            assert size <= 512*4 and stream == p._compute.ptr
            assert any(dst == layer.counts.ctypes.data for layer in p._layers)
        elif p._device is not None and p._device.data.ptr <= dst < p._device.data.ptr+p._device.nbytes:
            copied.append((p._issued, size))
        return memcpy(dst, src, size, kind, stream)

    def batch(e0, e1, R, all_E, *args, **kwargs):
        assert (R, all_E) == (15, E)  # graph-all metadata is never wave-local
        waves.append((e0, e1))
        return execute(e0, e1, R, all_E, *args, **kwargs)

    def stage(idx):
        if selective:
            li, expert = p._seq_routes[idx]
            layer = p._layers[li]
            assert not p._direct[idx]
            assert layer.counts_submitted and layer.counts_event.done
            assert p._route_status(idx) is True and layer.counts[expert] > 0
        time.sleep(.001 if idx % 2 else .002)
        stage_one(idx)
        staged.append(idx)

    p._publish_counts, p._stage_one = publish_ready, stage
    monkeypatch.setattr(cp.cuda.runtime, 'memcpyAsync', copy)
    monkeypatch.setattr(native, 'execute_batch', batch)
    try:
        for _ in range(2):
            p.begin_chunk(model, 5, 3)
            for block, ref in zip(model.blocks, expected):
                out = p.run(block.moe.experts, x, w, ids)
                exact(cp, out, ref)
            assert p._issued == p._consumed == len(p._seq)
            p.end_chunk()
        wanted = np.bincount(ids_host.reshape(-1), minlength=E)
        for count in counts:
            np.testing.assert_array_equal(count, wanted)
        exact(cp, ids, cp.asarray(ids_host))
        if selective:
            wanted_staged = [idx for idx, key in enumerate(executor.sources)
                if not source.pointers[key] and wanted[key.expert_id] > 0]
            assert sorted(staged) == sorted(wanted_staged * 2)
            assert p.counters['host_copies'] == 3 * len(staged)
            assert p.counters['host_copy_bytes'] == p.counters['bounce_dma_bytes']
        for offset in range(0, len(waves), 6):
            assert [e for e0, e1 in waves[offset:offset+6] for e in range(e0, e1)] == list(range(E))
        assert p.counters['route_count_copies'] == 4
        assert p.counters['route_count_bytes'] == 4*E*4
        assert p.counters['experts_streamed'] == len(copied)
        assert p.counters['weight_bytes_streamed'] == sum(size for _, size in copied)
        assert p.counters['direct_dma_copies'] + p.counters['bounce_dma_copies'] == len(copied)
        assert p.counters['skipped_copies'] + len(copied) == 44
        total = 2*sum(w.data.nbytes for trio in executor.sources.values() for w in trio)
        assert p.counters['skipped_bytes'] + p.counters['weight_bytes_streamed'] == total
        if routing == 'all':
            assert not p.counters['skipped_copies']
            assert p.counters['host_copy_bytes'] == p.counters['bounce_dma_bytes']
        else:
            assert p.counters['skipped_copies'] > 0
        if source_mode == 'direct':
            assert not staged and not p.counters['host_copy_bytes']
        elif routing != 'all':
            assert len(staged) < (44 if source_mode == 'bounce' else 24)
        assert not executor.protected
    finally:
        p.close()


def test_routed_stream_unknown_or_delayed_counts_never_skip(gpu):
    cp = gpu
    model, executor, raw = model_fixture(cp, layers=2, resident=())
    SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    x, w, ids, ids_host = inputs(cp, 8)
    expected = [scalar_reference(cp, x, w, ids_host, layer) for layer in raw]
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, host_depth=1,
        direct_host=True, routed_stream=True, routed_stream_depth=1)
    publish = p._publish_counts
    queried = []

    class DelayedEvent:
        @property
        def done(self):
            queried.append(True)
            return False

    class UnreadableCounts:
        def __init__(self, raw):
            self.raw = raw

        def __getitem__(self, key):
            raise AssertionError('counts read before event completion')

    def delayed(layer, counts):
        publish(layer, counts)
        layer.counts_event = DelayedEvent()
        layer.counts = UnreadableCounts(layer.counts)

    p._publish_counts = delayed
    try:
        p.begin_chunk(model, 5, 3)
        for layer in p._layers:
            layer.counts.fill(0)  # Unknown zeros must not be interpreted as routes.
        with p._cv:
            assert p._cv.wait_for(lambda: p._issued == p.capacity, timeout=10)
        assert not p.counters['skipped_copies']
        for block, ref in zip(model.blocks, expected):
            exact(cp, p.run(block.moe.experts, x, w, ids), ref)
        p.end_chunk()
        assert queried and p.counters['experts_streamed'] == 16
        assert not p.counters['skipped_copies']
    finally:
        p.close()


@pytest.mark.parametrize('partial', [False, True])
def test_routed_stream_copy_queue_bound_and_stop(gpu, partial):
    cp = gpu
    model, executor, raw = model_fixture(cp, E=11, layers=1, resident=())
    SmallPinnedSource(cp, executor, lambda key: True)
    x, w, ids, ids_host = inputs(cp, 11)
    ref = scalar_reference(cp, x, w, ids_host, raw[0])
    p = NativePrefillPipeline(stream_min=1, ring_slots=7, direct_host=True,
                              routed_stream=True, routed_stream_depth=1)
    known, publish = p._known_unused, p._publish_counts
    gates = []

    class QueueGate:
        allow = False

        def __init__(self, event):
            self.event = event

        @property
        def done(self):
            return self.allow and self.event.done

        def record(self, stream):
            self.event.record(stream)

    def known_with_queue(idx):
        if not gates:
            gates.append(QueueGate(p._queue_done[0]))
            p._queue_done[0] = gates[0]
        return known(idx)

    def publish_ready(layer, counts):
        publish(layer, counts)
        layer.counts_event.synchronize()
        gates[0].allow = True

    p._known_unused, p._publish_counts = known_with_queue, publish_ready
    try:
        p.begin_chunk(model, 5, 3)
        owner = weakref.ref(p._layers[0].counts)
        threads = list(p._threads)
        with p._cv:
            assert p._cv.wait_for(lambda: p._issued == 1, timeout=10)
            assert not p._cv.wait_for(lambda: p._issued > 1, timeout=.02)
        assert owner() is not None
        if not partial:
            exact(cp, p.run(model.blocks[0].moe.experts, x, w, ids), ref)
        p.end_chunk()
        assert owner() is None
        assert not executor.protected and all(not t.is_alive() for t in threads)
        if not partial:
            assert p.counters['skipped_copies'] > 0
    finally:
        p.close()


@pytest.mark.parametrize('selective', [False, True])
def test_routed_stream_source_failure_drains_and_reuses(gpu, selective):
    cp = gpu
    model, executor, _ = model_fixture(cp, E=11, layers=2, resident=())
    SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    x, w, ids, _ = inputs(cp, 11)  # Expert 3 is routed, so its failure cannot be skipped.
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, host_depth=1,
        direct_host=True, routed_stream=True, routed_stream_depth=1,
        selective_unpinned=selective)
    stage_one = p._stage_one

    def fail(idx):
        if idx == 3:
            raise OSError('routed source failure')
        stage_one(idx)

    p._stage_one = fail
    try:
        p.begin_chunk(model, 5, 3)
        threads = list(p._threads)
        with pytest.raises(RuntimeError, match='background worker') as error:
            p.run(model.blocks[0].moe.experts, x, w, ids)
        assert isinstance(error.value.__cause__, OSError)
        with pytest.raises(RuntimeError, match='background worker'):
            p.end_chunk()
        assert not p._active and not executor.protected
        assert all(not t.is_alive() for t in threads)
        p._stage_one = stage_one
        p.begin_chunk(model, 5, 3)
        for block in model.blocks:
            p.run(block.moe.experts, x, w, ids)
        p.end_chunk()
    finally:
        p.close()


def test_routed_stream_count_bound_is_transactional(gpu):
    model, executor, _ = model_fixture(gpu, layers=1, resident=())
    model.blocks[0].moe.experts.n_experts = 513
    p = NativePrefillPipeline(stream_min=1, routed_stream=True)
    try:
        with pytest.raises(ValueError, match='512 counts'):
            p.begin_chunk(model, 5, 3)
        assert not p._active and not p._threads and not executor.protected
    finally:
        p.close()


@pytest.mark.parametrize('mixed', [False, True])
def test_selective_unpinned_waits_for_submitted_and_completed_counts(gpu, mixed):
    cp = gpu
    model, executor, raw = model_fixture(cp, E=11, layers=2, resident=())
    SmallPinnedSource(cp, executor, lambda key: mixed and key.expert_id % 2 == 0)
    x, w, ids, ids_host = inputs(cp, 11)
    expected = [scalar_reference(cp, x, w, ids_host, layer) for layer in raw]
    p = NativePrefillPipeline(stream_min=1, ring_slots=7, host_depth=3,
        direct_host=True, routed_stream=True, selective_unpinned=True)
    publish, stage_one = p._publish_counts, p._stage_one
    staged = []

    class HeldEvent:
        allow = False

        def __init__(self, event):
            self.event = event

        def record(self, stream):
            self.event.record(stream)

        @property
        def done(self):
            return self.allow and self.event.done

    def stage(idx):
        li, expert = p._seq_routes[idx]
        layer = p._layers[li]
        assert not p._direct[idx]
        assert layer.counts_submitted and layer.counts_event.done
        assert p._route_status(idx) is True and layer.counts[expert] > 0
        stage_one(idx)
        with p._cv:
            staged.append((li, expert))
            p._cv.notify_all()

    def held_publish(layer, counts):
        held = HeldEvent(layer.counts_event)
        layer.counts_event = held
        publish(layer, counts)
        li = p._next_layer
        with p._cv:
            # Submitted alone must not release even experts which are used.
            assert not p._cv.wait_for(lambda: any(l == li for l, _ in staged), timeout=.02)
            assert all(p._route_status(idx) is None
                for idx, (l, _) in enumerate(p._seq_routes) if l == li and not p._direct[idx])
            held.allow = True
            p._cv.notify_all()

    p._publish_counts, p._stage_one = held_publish, stage
    try:
        p.begin_chunk(model, 5, 3)
        with p._cv:
            assert p._cv.wait_for(lambda: p._next_job >= p.workers, timeout=10)
            assert not p._cv.wait_for(lambda: bool(staged), timeout=.02)
            assert all(not layer.counts_submitted for layer in p._layers)
            if mixed:
                assert p._cv.wait_for(lambda: p._issued >= 1, timeout=10)
                assert p.counters['direct_dma_copies'] >= 1  # Still speculative.
            else:
                assert p._issued == 0
        for block, ref in zip(model.blocks, expected):
            exact(cp, p.run(block.moe.experts, x, w, ids), ref)
        p.end_chunk()
        wanted = [(li, int(expert)) for li in range(2) for expert in np.unique(ids_host)
            if not mixed or expert % 2 != 0]
        assert sorted(staged) == sorted(wanted)
        assert p.counters['host_copies'] == 3 * len(wanted)
        assert p.counters['host_copy_bytes'] == p.counters['bounce_dma_bytes']
    finally:
        p.close()


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('abort', ['partial', 'error'])
def test_selective_unpinned_future_layer_wait_is_interruptible(gpu, mixed, abort):
    cp = gpu
    model, executor, raw = model_fixture(cp, layers=2, resident=())
    SmallPinnedSource(cp, executor, lambda key: mixed and key.expert_id % 2 == 0)
    x, w, ids, ids_host = inputs(cp, 8)
    expected = [scalar_reference(cp, x, w, ids_host, layer) for layer in raw]
    p = NativePrefillPipeline(stream_min=1, ring_slots=16, host_depth=16,
        direct_host=True, routed_stream=True, selective_unpinned=True)
    status, stage_one = p._route_status, p._stage_one
    future_waiting = threading.Event()
    staged = []

    def observed_status(idx):
        result = status(idx)
        li, _ = p._seq_routes[idx]
        if (li == 1 and result is None and not p._direct[idx] and
                threading.current_thread().name.startswith('native-stage-')):
            future_waiting.set()
        return result

    def stage(idx):
        assert p._route_status(idx) is True
        staged.append(p._seq_routes[idx])
        stage_one(idx)

    p._route_status, p._stage_one = observed_status, stage
    try:
        p.begin_chunk(model, 5, 3)
        threads = list(p._threads)
        owner = weakref.ref(p._layers[1].counts)
        exact(cp, p.run(model.blocks[0].moe.experts, x, w, ids), expected[0])
        assert future_waiting.wait(timeout=10)
        assert not p._layers[1].counts_submitted
        assert all(li == 0 for li, _ in staged)
        if abort == 'error':
            p._fail(OSError('abort while waiting for future layer counts'))
            with pytest.raises(RuntimeError, match='background worker') as error:
                p.end_chunk()
            assert isinstance(error.value.__cause__, OSError)
        else:
            p.end_chunk()
        assert not p._active and not executor.protected and owner() is None
        assert all(not t.is_alive() for t in threads)
        p.begin_chunk(model, 5, 3)
        for block, ref in zip(model.blocks, expected):
            exact(cp, p.run(block.moe.experts, x, w, ids), ref)
        p.end_chunk()
    finally:
        p.close()


def test_native_host_bridge_import_is_lazy_and_abi_layout():
    subprocess.run([sys.executable, '-c',
        'import sys; from mini_llm.ops import native_prefill_issuer as n; '
        'assert "cupy" not in sys.modules; assert n._LIB is None; '
        'assert n.C.sizeof(n._Blob)==64; assert n.C.sizeof(n._Layer)==24; '
        'assert n.C.sizeof(n._Config)==120'], check=True,
        env=dict(os.environ, MINI_LLM_BACKEND='numpy'))


@pytest.mark.parametrize('ring', [2, 3])
@pytest.mark.parametrize('source_mode', ['bounce', 'direct', 'mixed'])
@pytest.mark.parametrize('routing', ['none', 'all', 'skewed'])
@pytest.mark.parametrize('selective', [False, True])
def test_native_host_issuer_matches_python_repeated_wraps(gpu, ring, source_mode, routing, selective):
    cp = gpu
    E, resident = (12, (0,)) if routing == 'none' else (11, ())
    model, executor, _ = model_fixture(cp, E=E, layers=2, resident=resident)
    source = SmallPinnedSource(cp, executor, lambda key: source_mode == 'direct' or
        (source_mode == 'mixed' and key.expert_id % 2 == 0))
    x, w, ids, ids_host = inputs(cp, E)
    if routing == 'none':
        ids_host = np.zeros((5, 3), np.int32)
    elif routing == 'all':
        ids_host = np.resize(np.arange(E, dtype=np.int32), (5, 3))
    ids = cp.asarray(ids_host)
    options = dict(stream_min=1, ring_slots=ring, host_depth=1 if ring == 2 else 3,
        workers=3, direct_host=True, routed_stream=True, selective_unpinned=selective,
        routed_stream_depth=1 if ring == 2 else 16)
    reference = NativePrefillPipeline(**options)
    expected = []
    try:
        reference.begin_chunk(model, 5, 3)
        for block in model.blocks:
            expected.append(reference.run(block.moe.experts, x, w, ids))
        reference.end_chunk()
    finally:
        reference.close()
    p = NativePrefillPipeline(host_mode='native', **options)

    def no_python_worker(*args):
        raise AssertionError('native host mode called Python per-blob machinery')

    p._stage_one = p._stage = p._issue = p._route_status = no_python_worker
    try:
        for _ in range(2):
            p.begin_chunk(model, 5, 3)
            assert not p._threads
            helper = p._native_issuer
            for block, ref in zip(model.blocks, expected):
                exact(cp, p.run(block.moe.experts, x, w, ids), ref)
            stats = helper.statistics()
            assert stats['issued'] == stats['consumed'] == len(p._seq)
            assert stats['native_copied_records'] == stats['native_used_records'] == len(p._seq)
            p.end_chunk()
            assert helper._handle is None and helper._owner is None
            assert p._native_issuer is None and not executor.protected
        assert p.counters['experts_streamed'] + p.counters['skipped_copies'] == 44
        total = 2 * sum(w.data.nbytes for trio in executor.sources.values() for w in trio)
        assert p.counters['weight_bytes_streamed'] + p.counters['skipped_bytes'] == total
        assert p.counters['native_copied_records'] == p.counters['native_used_records'] == 44
        assert p.counters['native_issue_ns'] > 0 and p.counters['native_wait_issued_ns'] > 0
        if selective:
            wanted = np.bincount(ids_host.reshape(-1), minlength=E)
            staged = [trio for key, trio in executor.sources.items()
                if not source.pointers[key] and wanted[key.expert_id] > 0]
            assert p.counters['host_copies'] == 2 * 3 * len(staged)
            assert p.counters['host_copy_bytes'] == 2 * sum(w.data.nbytes for trio in staged for w in trio)
            assert p.counters['host_copy_bytes'] == p.counters['bounce_dma_bytes']
        if source_mode == 'direct':
            assert not p.counters['host_copy_bytes'] and not p.counters['bounce_dma_bytes']
        elif source_mode == 'bounce':
            assert not p.counters['direct_dma_bytes']
        if routing == 'all':
            assert not p.counters['skipped_copies']
        exact(cp, ids, cp.asarray(ids_host))
    finally:
        p.close()


@pytest.mark.parametrize('resident', [(), tuple(range(8))])
def test_native_host_fullwalk_and_empty_sequence(gpu, resident):
    cp = gpu
    model, executor, raw = model_fixture(cp, layers=2, resident=resident)
    x, w, ids, ids_host = inputs(cp, 8)
    expected = [scalar_reference(cp, x, w, ids_host, layer) for layer in raw]
    p = NativePrefillPipeline(host_mode='native', stream_min=1, ring_slots=2, host_depth=1)
    try:
        p.begin_chunk(model, 5, 3)
        for block, ref in zip(model.blocks, expected):
            exact(cp, p.run(block.moe.experts, x, w, ids), ref)
        p.end_chunk()
        assert p.counters['experts_streamed'] == (0 if resident else 16)
        assert p.counters['host_copies'] == (0 if resident else 48)
        assert not p.counters['skipped_copies'] and not p.counters['route_count_copies']
        assert not p._native_issuer and not executor.protected
    finally:
        p.close()


@pytest.mark.parametrize('phase', ['unpublished', 'submitted', 'future'])
def test_native_host_selective_waits_and_partial_retirement(gpu, phase):
    cp = gpu
    model, executor, raw = model_fixture(cp, layers=2, resident=())
    x, w, ids, ids_host = inputs(cp, 8)
    expected = scalar_reference(cp, x, w, ids_host, raw[0])
    p = NativePrefillPipeline(host_mode='native', stream_min=1, ring_slots=3,
        host_depth=3, routed_stream=True, selective_unpinned=True)
    try:
        p.begin_chunk(model, 5, 3)
        helper = p._native_issuer
        owner = weakref.ref(p._layers[1].counts)
        time.sleep(.02)
        assert helper.statistics()['host_copies'] == 0
        if phase == 'submitted':
            # A recorded D2H event is not publication to the native gate yet.
            counts = cp.ones(8, cp.int32)
            layer = p._layers[0]
            cp.cuda.runtime.memcpyAsync(layer.counts.ctypes.data, counts.data.ptr,
                layer.counts.nbytes, cp.cuda.runtime.memcpyDeviceToHost, p._compute.ptr)
            layer.counts_event.record(p._compute)
            layer.counts_event.synchronize()
            time.sleep(.02)
            assert helper.statistics()['host_copies'] == 0
        elif phase == 'future':
            exact(cp, p.run(model.blocks[0].moe.experts, x, w, ids), expected)
            before = helper.statistics()['host_copies']
            time.sleep(.02)
            assert not p._layers[1].counts_submitted
            assert helper.statistics()['host_copies'] == before
        p.end_chunk()
        assert helper._handle is None and p._native_issuer is None
        if phase == 'submitted':
            layer = None
        assert owner() is None and not executor.protected
    finally:
        p.close()


@pytest.mark.parametrize('failure', ['external', 'generation'])
def test_native_host_failure_wakes_ctypes_waiter_drains_and_reuses(gpu, failure):
    cp = gpu
    model, executor, _ = model_fixture(cp, layers=2, resident=())
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(host_mode='native', stream_min=1, ring_slots=2,
        host_depth=1, routed_stream=True, selective_unpinned=True)
    errors = []
    entered = threading.Event()
    try:
        p.begin_chunk(model, 5, 3)
        helper = p._native_issuer

        def waiter():
            entered.set()
            try:
                helper.wait_issued(1, p._compute.ptr)
            except RuntimeError as error:
                errors.append(str(error))

        thread = threading.Thread(target=waiter)
        thread.start()
        assert entered.wait(timeout=10)
        time.sleep(.02)  # Main Python thread must run while ctypes waits in C++.
        assert thread.is_alive()
        if failure == 'external':
            p._fail(OSError('synthetic native host source failure'))
        else:
            with pytest.raises(RuntimeError, match='invalid consumed generation'):
                helper.consume(1, p._compute.ptr)
        thread.join(timeout=10)
        assert not thread.is_alive() and len(errors) == 1
        with pytest.raises(RuntimeError, match='background worker'):
            p.end_chunk()
        assert helper._handle is None and p._native_issuer is None
        assert not p._active and not executor.protected
        assert p.counters['host_copy_bytes'] == 0
        p.begin_chunk(model, 5, 3)
        for block in model.blocks:
            p.run(block.moe.experts, x, w, ids)
        p.end_chunk()
    finally:
        p.close()


def test_native_host_descriptor_failure_is_transactional(gpu, monkeypatch):
    from mini_llm.ops import native_prefill_issuer as issuer
    model, executor, _ = model_fixture(gpu, layers=1, resident=())
    lib = issuer._load()
    create = lib.npi_create

    def bad_descriptor(config, error, size):
        cfg = issuer.C.cast(config, issuer.C.POINTER(issuer._Config)).contents
        blobs = issuer.C.cast(cfg.entries, issuer.C.POINTER(issuer._Blob))
        blobs[0].host[0] = 0
        return create(config, error, size)

    monkeypatch.setattr(lib, 'npi_create', bad_descriptor)
    p = NativePrefillPipeline(host_mode='native', stream_min=1, ring_slots=2)
    try:
        with pytest.raises(RuntimeError, match='invalid blob pointer/size'):
            p.begin_chunk(model, 5, 3)
        assert not p._active and p._native_issuer is None and not executor.protected
    finally:
        p.close()


def test_native_host_selective_waits_for_actual_cuda_count_event(gpu):
    cp = gpu
    model, executor, _ = model_fixture(cp, layers=1, resident=())
    # A bounded synthetic GPU delay makes the real count event incomplete after
    # native publication. No Python event adapter can stand in for a CUevent.
    delay = cp.RawKernel(r'''
    extern "C" __global__ void delay(unsigned long long duration) {
        unsigned long long start, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); }
        while (now-start < duration);
    }''', 'delay')
    delay.compile()
    counts = cp.ones(8, cp.int32)
    p = NativePrefillPipeline(host_mode='native', stream_min=1, ring_slots=3,
        host_depth=1, routed_stream=True, selective_unpinned=True)
    try:
        p.begin_chunk(model, 5, 3)
        helper = p._native_issuer
        delay((1,), (1,), (np.uint64(500_000_000),))
        p._publish_counts(p._layers[0], counts)
        assert p._layers[0].counts_submitted and not p._layers[0].counts_event.done
        time.sleep(.01)
        assert not p._layers[0].counts_event.done
        assert helper.statistics()['host_copies'] == 0
        helper.wait_issued(1, p._compute.ptr)
        assert p._layers[0].counts_event.done
        assert helper.statistics()['host_copies'] >= 3
        p.end_chunk()
        assert not executor.protected and helper._handle is None
    finally:
        p.close()


def test_native_host_retains_borrowed_source_until_fence_and_rejects_closed_calls(gpu):
    cp = gpu
    model, executor, raw = model_fixture(cp, layers=1, resident=())
    source = SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    owner = weakref.ref(source)
    x, w, ids, ids_host = inputs(cp, 8)
    expected = scalar_reference(cp, x, w, ids_host, raw[0])
    p = NativePrefillPipeline(host_mode='native', stream_min=1, ring_slots=2,
        direct_host=True, routed_stream=True, selective_unpinned=True)
    try:
        p.begin_chunk(model, 5, 3)
        helper = p._native_issuer
        executor._resident_source = None
        del source
        assert owner() is not None
        exact(cp, p.run(model.blocks[0].moe.experts, x, w, ids), expected)
        assert owner() is not None
        p.end_chunk()
        assert owner() is None and helper._owner is None and helper._handle is None
        with pytest.raises(RuntimeError, match='closed'):
            helper.statistics()
        with pytest.raises(RuntimeError, match='closed'):
            helper.wait_issued(1, p._compute.ptr)
        helper.close()  # Idempotent destruction must not touch stale CUDA handles.
    finally:
        p.close()
