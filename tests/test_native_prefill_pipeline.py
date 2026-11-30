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
    assert p.host_mode == 'python' and p._native_issuer is None and not p.native_submit
    assert not p.prioritize_registered
    with pytest.raises(TypeError, match='prioritize_registered'):
        NativePrefillPipeline(prioritize_registered=1)
    with pytest.raises(TypeError, match='native_submit'):
        NativePrefillPipeline(native_submit=1)
    with pytest.raises(ValueError, match='host_mode'):
        NativePrefillPipeline(native_submit=True)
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
    assert 'asnumpy' not in source and '.get(' not in source.replace('snapshot.get(', '').replace('os.environ.get(', '')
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
    return NS(blocks=blocks, _call_lock=threading.Lock()), executor, raw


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


@pytest.mark.parametrize('ring', [2, 3, 6])
@pytest.mark.parametrize('pattern', [(1,), (2, 1, 3), (6,)])
def test_wave_fences_raw_generation_reuse_and_dedup(gpu, monkeypatch, ring, pattern):
    cp = gpu
    model, executor, _ = model_fixture(cp, E=17, layers=3, resident=())
    SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    p = NativePrefillPipeline(host_mode='native', stream_min=1, ring_slots=ring,
        host_depth=2, direct_host=True)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '1')
    try:
        p.begin_chunk(model, 5, 3)
        helper = p._native_issuer
        count = len(p._seq)
        size = sum(weight.data.nbytes for weight in p._seq[0])
        received = cp.empty((count, size), cp.uint8)
        expected = np.stack([np.concatenate([weight.data for weight in weights]) for weights in p._seq])
        release_wave = []
        cursor = wave = 0
        while cursor < count:
            width = min(pattern[wave % len(pattern)], ring, count-cursor)
            end = cursor + width
            helper.wait_issued(end, p._compute.ptr)
            for seq in range(cursor, end):
                cp.cuda.runtime.memcpyAsync(received.data.ptr + seq*size,
                    p._device.data.ptr + (seq % ring)*p.slot_bytes, size,
                    cp.cuda.runtime.memcpyDeviceToDevice, p._compute.ptr)
            helper.consume(end, p._compute.ptr)
            release_wave.extend([wave] * width)
            cursor = end
            wave += 1
        stats = helper.statistics()
        generations = release_wave[:count-ring]
        waits = sum(i == 0 or value != generations[i-1] for i, value in enumerate(generations))
        assert stats['native_used_records'] == stats['native_wave_records'] == wave
        assert stats['native_used_slots'] == stats['consumed'] == count
        assert stats['native_used_waits'] == waits
        assert stats['native_used_waits_deduplicated'] == count-ring-waits
        assert stats['native_wave_fence_reuses'] > 0
        p.end_chunk()  # Partial pipeline, but all raw consumers still must fence.
        np.testing.assert_array_equal(cp.asnumpy(received), expected)
        assert p.last_route_counts is None and not executor.protected
        assert helper._handle is None
    finally:
        p.close()


@pytest.mark.parametrize('native_submit', [False, True])
@pytest.mark.parametrize('selective', [False, True])
@pytest.mark.parametrize('ring', [6, 9])
def test_wave_fences_multi_entry_pipeline_exact(gpu, monkeypatch, native_submit, selective, ring):
    cp = gpu
    model, executor, _ = model_fixture(cp, E=23, layers=3, resident=(1, 4))
    source = SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    x, w, ids, ids_host = inputs(cp, 23)
    options = dict(host_mode='native', native_submit=native_submit, stream_min=1,
        ring_slots=ring, host_depth=2, workers=3, direct_host=True,
        prioritize_registered=True, routed_stream=True, selective_unpinned=selective,
        routed_stream_depth=1)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '0')
    reference = NativePrefillPipeline(**options)
    try:
        expected = warm_profile(reference, model, x, w, ids)
        profile = reference.last_route_counts
    finally:
        reference.close()
    p = NativePrefillPipeline(**options)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '1')
    try:
        for _ in range(2):
            before = p.counters.copy()
            p.begin_chunk(model, 5, 3)
            helper = p._native_issuer
            for block, ref in zip(model.blocks, expected):
                p.prepare_routes(block.moe.experts, ids)
                exact(cp, p.run(block.moe.experts, x, w, ids), ref)
            stats = helper.statistics()
            batches = p.counters['batches'] - before['batches']
            assert stats['native_used_records'] == stats['native_wave_records'] == batches
            assert stats['native_used_slots'] == len(p._seq)
            assert stats['native_used_records'] < stats['native_used_slots']
            assert stats['native_used_waits_deduplicated'] > 0
            assert stats['native_used_waits'] + stats['native_used_waits_deduplicated'] == len(p._seq)-ring
            assert stats['native_wave_fence_reuses'] > 0
            p.end_chunk()
            assert p.last_route_counts == profile
            actual = p.counters - before
            for key in ('resident_reads', 'resident_weight_bytes', 'batches', 'host_copy_bytes'):
                assert actual[key] == reference.counters[key]
            total = sum(weight.data.nbytes for weights in executor.sources.values() for weight in weights)
            assert actual['weight_bytes_streamed'] + actual['skipped_bytes'] == total
            assert helper._handle is None and not executor.protected
        exact(cp, ids, cp.asarray(ids_host))
    finally:
        p.close()


@pytest.mark.parametrize('native_submit', [False, True])
def test_wave_fences_partial_retirement_resamples_flag_and_reuses(gpu, monkeypatch, native_submit):
    cp = gpu
    model, executor, _ = model_fixture(cp, E=23, layers=3)
    SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    x, w, ids, _ = inputs(cp, 23)
    p = NativePrefillPipeline(host_mode='native', native_submit=native_submit, stream_min=1,
        ring_slots=6, host_depth=2, direct_host=True, routed_stream=True, selective_unpinned=True)
    try:
        for enabled in ('1', '0', '1'):
            monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', enabled)
            p.begin_chunk(model, 5, 3)
            assert p.wave_fences == (enabled == '1')
            helper = p._native_issuer
            p.run(model.blocks[0].moe.experts, x, w, ids)
            p.end_chunk()
            assert helper._handle is None and p.last_route_counts is None
            assert not executor.protected and not p._active
        warm_profile(p, model, x, w, ids)
        assert p.last_route_counts is not None
    finally:
        p.close()


@pytest.mark.parametrize('mode', ['python', 'native', 'native_submit'])
@pytest.mark.parametrize('ring', [2, 3, 6])
@pytest.mark.parametrize('selective', [False, True])
def test_metadata_cache_exact_static_only_and_fresh_chunk_state(gpu, monkeypatch, mode, ring, selective):
    cp = gpu
    model, executor, _, _ = profiled_fixture(cp, existing_source=True)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=ring, host_depth=2,
        host_mode='python' if mode == 'python' else 'native', native_submit=mode == 'native_submit',
        direct_host=True, prioritize_registered=True, routed_stream=True, selective_unpinned=selective)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '0')
    try:
        expected = warm_profile(p, model, x, w, ids)
        p.prepare_profiled_host_source(executor, profiled_keys(p, executor),
            budget_bytes=1024**2, reserve_bytes=0)
        monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
        cold_entries = None
        static_ptrs = static_maps = None
        for hit in (False, True, True):
            before_calls = len(executor.calls)
            p.begin_chunk(model, 5, 3)
            assert p._metadata_cache_hit == hit
            metadata = p._metadata_cache
            assert metadata is not None
            if static_ptrs is None:
                static_ptrs = [layer.ptrs for layer in p._layers]
                static_maps = [layer.original_to_compute for layer in p._layers]
                cold_entries = None if p._native_issuer is None else p._native_issuer._entries
            for i, layer in enumerate(p._layers):
                assert layer.ptrs is static_ptrs[i] and layer.original_to_compute is static_maps[i]
                assert not layer.counts_submitted and not layer.counts_ready
                assert not layer.routes_prepared and layer.route_workspace is None
                assert layer.submission is None and layer.route_ids is None
            if p._native_issuer is not None:
                assert p._native_issuer._entries is cold_entries
                assert p._native_issuer.statistics()['consumed'] == 0
                assert p._native_issuer.statistics()['native_used_records'] == 0
            assert p._next_layer == 0
            if hit:
                wanted = set(executor.sources) - set(p._prefill_source.bundles)
                assert {key for _, key in executor.calls[before_calls:]} == wanted
            count_owners = [weakref.ref(layer.counts) for layer in p._layers]
            for template in metadata['layers']:
                assert template.counts is None and template.counts_event is None
                assert template.mapped_ids is None and template.submission is None
                assert template.route_workspace is None and template.route_ids is None
            for block, ref in zip(model.blocks, expected):
                p.prepare_routes(block.moe.experts, ids)
                exact(cp, p.run(block.moe.experts, x, w, ids), ref)
            layer = None
            p.end_chunk()
            assert all(owner() is None for owner in count_owners)
            assert p._metadata_cache is metadata and not executor.protected
        assert p.counters['metadata_cache_hits'] == 2
        assert p.counters['metadata_cache_misses'] == 1
        assert p.counters['metadata_blob_cache_hits'] == (0 if mode == 'python' else 2)
        # A hit must bypass validation and pointer-table reconstruction entirely.
        with monkeypatch.context() as patch:
            patch.setattr(p, '_validate_weights', lambda *args: pytest.fail('validated a cached bundle'))
            warm_profile(p, model, x, w, ids)
        assert p._metadata_cache_hit
    finally:
        p.close()
    assert p._metadata_cache is None


@pytest.mark.parametrize('change', ['host_pointer', 'resident', 'pin_coverage', 'source',
    'geometry', 'ring', 'direct', 'priority', 'stream', 'disabled'])
def test_metadata_cache_fingerprint_invalidation(gpu, monkeypatch, change):
    from mini_llm.ops.quantized_weight import PackedGGUFWeight
    from mini_llm.ops.expert_residency import ExpertKey
    cp = gpu
    model, executor, _, _ = profiled_fixture(cp, existing_source=True)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=3, host_depth=2,
        host_mode='native', native_submit=True, direct_host=True, prioritize_registered=True,
        routed_stream=True, selective_unpinned=True)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    try:
        expected = warm_profile(p, model, x, w, ids)
        assert p._metadata_cache is not None
        p.prepare_profiled_host_source(executor, profiled_keys(p, executor),
            budget_bytes=1024**2, reserve_bytes=0)
        assert p._metadata_cache is None
        warm_profile(p, model, x, w, ids)
        previous = p._metadata_cache
        if change == 'host_pointer':
            key = ExpertKey(executor.model_id, 0, 5)  # Uncovered: must re-resolve its provider.
            weights = executor.sources[key]
            copied = weights[0].data.copy()
            copied.flags.writeable = False
            executor.sources[key] = (PackedGGUFWeight(copied, weights[0].shape, weights[0].quant_type), *weights[1:])
        elif change == 'resident':
            key = ExpertKey(executor.model_id, 0, 2)
            weights = executor.sources[key]
            dw = [NS(data=cp.asarray(weight.data), shape=weight.shape, quant_type=weight.quant_type)
                  for weight in weights]
            executor.cache.resident[key] = (NS(gate=dw[0], up=dw[1], down=dw[2]), sum(w.data.nbytes for w in weights))
        elif change == 'pin_coverage':
            p._prefill_source.pinned_bytes = 0  # Conservative partial-registration attestation.
        elif change == 'source':
            p._prefill_source.close()
        elif change == 'geometry':
            x, w, ids, _ = inputs(cp, 8, T=7)
            warm_profile(p, model, x, w, ids)
            assert p._metadata_cache_hit and p._metadata_cache is previous
            # T is chunk-local; K remains a static compatibility boundary.
            w, ids = w[:, :2].copy(), ids[:, :2].copy()
        elif change == 'ring':
            p.ring_slots = 6
        elif change == 'direct':
            p.direct_host = False
        elif change == 'priority':
            p.prioritize_registered = False
        elif change == 'disabled':
            monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '0')
        stream = cp.cuda.Stream(non_blocking=True) if change == 'stream' else cp.cuda.get_current_stream()
        stream.wait_event(cp.cuda.get_current_stream().record())
        with stream:
            actual = warm_profile(p, model, x, w, ids)
        assert not p._metadata_cache_hit
        assert p._metadata_cache is not previous
        if change != 'geometry':
            for value, ref in zip(actual, expected):
                exact(cp, value, ref)
        assert not executor.protected
    finally:
        p.close()


@pytest.mark.parametrize('failure', ['partial', 'worker', 'prepare', 'descriptor'])
def test_metadata_cache_failure_discards_and_rebuilds(gpu, monkeypatch, failure):
    from mini_llm.ops import native_prefill_issuer as issuer
    cp = gpu
    model, executor, _ = model_fixture(cp)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=3, host_depth=2,
        host_mode='native', native_submit=True, routed_stream=True, selective_unpinned=True)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    try:
        expected = warm_profile(p, model, x, w, ids)
        assert p._metadata_cache is not None
        if failure == 'descriptor':
            p._metadata_cache['entries'][0].host[0] = 0
            with pytest.raises(RuntimeError, match='invalid blob pointer/size'):
                p.begin_chunk(model, 5, 3)
        else:
            p.begin_chunk(model, 5, 3)
            assert p._metadata_cache_hit
            if failure == 'prepare':
                with monkeypatch.context() as patch:
                    def fail_group(*args, **kwargs):
                        raise OSError('cached preparation failure')
                    patch.setattr(native, 'group', fail_group)
                    with pytest.raises(OSError, match='cached preparation'):
                        p.prepare_routes(model.blocks[0].moe.experts, ids)
            else:
                p.run(model.blocks[0].moe.experts, x, w, ids)
                if failure == 'worker':
                    p._fail(OSError('cached worker failure'))
            if failure in ('worker', 'prepare'):
                with pytest.raises(RuntimeError, match='background worker'):
                    p.end_chunk()
            else:
                p.end_chunk()
        assert not p._active and not executor.protected and p._metadata_cache is None
        actual = warm_profile(p, model, x, w, ids)
        assert not p._metadata_cache_hit and p._metadata_cache is not None
        for value, ref in zip(actual, expected):
            exact(cp, value, ref)
    finally:
        p.close()


@pytest.mark.parametrize('resident', [(), tuple(range(8))])
@pytest.mark.parametrize('native_submit', [False, True])
def test_metadata_cache_unrouted_and_empty_stream_sequence(gpu, monkeypatch, resident, native_submit):
    cp = gpu
    model, executor, _ = model_fixture(cp, resident=resident)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(host_mode='native', native_submit=native_submit,
        stream_min=1, ring_slots=3, host_depth=2)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    try:
        expected = warm_profile(p, model, x, w, ids)
        actual = warm_profile(p, model, x, w, ids)
        assert p._metadata_cache_hit and p.last_route_counts is None
        for value, ref in zip(actual, expected):
            exact(cp, value, ref)
        assert not executor.protected
    finally:
        p.close()


@pytest.mark.parametrize('change', ['dtype', 'format', 'shape', 'thawed'])
def test_metadata_cache_rejects_invalid_layout_or_thawed_placement(gpu, monkeypatch, change):
    cp = gpu
    model, executor, _ = model_fixture(cp)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(host_mode='native', native_submit=True,
        stream_min=1, ring_slots=3, host_depth=2)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    try:
        expected = warm_profile(p, model, x, w, ids)
        key = next(iter(executor.sources))
        original = executor.sources[key]
        if change == 'thawed':
            executor.cache._admission_limit = 1
        else:
            gate = original[0]
            invalid = NS(data=gate.data.view(np.uint16) if change == 'dtype' else gate.data,
                shape=(1, 256) if change == 'shape' else gate.shape,
                quant_type='unsupported' if change == 'format' else gate.quant_type)
            executor.sources[key] = (invalid, *original[1:])
        with pytest.raises((ValueError, TypeError)):
            p.begin_chunk(model, 5, 3)
        assert p._metadata_cache is None and not p._active and not executor.protected
        executor.cache._admission_limit = 0
        executor.sources[key] = original
        actual = warm_profile(p, model, x, w, ids)
        assert not p._metadata_cache_hit
        for value, ref in zip(actual, expected):
            exact(cp, value, ref)
    finally:
        p.close()


def canonical_snapshot_fixture(cp):
    from mini_llm.external.gguf_store import MultiShardTensorStore, TensorDescriptor, GGUFFormat
    from mini_llm.external.qwen4exp_gguf import Qwen4ExpGGUFIndex
    from mini_llm.ops.expert_residency import HeterogeneousExpertExecutor
    model, previous, weights = model_fixture(cp)
    store = MultiShardTensorStore()
    store.metadata = {'general.architecture': 'qwen4exp',
        'qwen4exp.block_count': 2, 'qwen4exp.embedding_length': 256,
        'qwen4exp.expert_count': 8, 'qwen4exp.expert_used_count': 3,
        'qwen4exp.expert_feed_forward_length': 128}
    chunks, offset = [], 0
    for layer in range(2):
        for projection, shape in [('gate_inp', (8, 256)), ('gate_exps', (8, 128, 256)),
                                  ('up_exps', (8, 128, 256)), ('down_exps', (8, 256, 128))]:
            if projection == 'gate_inp':
                kind, qk, qb = 'F32', 1, 4
                flat = np.zeros(8*256*4, np.uint8)
            else:
                j = {'gate_exps': 0, 'up_exps': 1, 'down_exps': 2}[projection]
                kind = weights[layer][0][j].quant_type
                _, qk, qb = native.FORMATS[kind]
                flat = np.concatenate([bundle[j].data for bundle in weights[layer]])
            row = shape[-1]//qk*qb
            name = f'blk.{layer}.ffn_{projection}.weight'
            byte_shape = (*shape[:-1], row)
            strides = (shape[-2]*row, row, 1) if len(shape) == 3 else (row, 1)
            store.tensors[name] = TensorDescriptor(name, 0, shape, tuple(reversed(shape)),
                GGUFFormat(0, kind, qk, qb), offset, offset, flat.nbytes, row, byte_shape, strides)
            chunks.append(flat)
            offset += flat.nbytes
    # Immutable bytes backing exercises the real store/index implementations,
    # without a checkpoint or a writable alias to the canonical payload.
    store._owners = [np.frombuffer(np.concatenate(chunks).tobytes(), np.uint8)]
    index = Qwen4ExpGGUFIndex(store, model_id=previous.model_id)
    executor = HeterogeneousExpertExecutor(index.provider, model_id=index.model_id,
        d_model=256, d_ff=128, device_budget_bytes=1024**2,
        compute_dtype='float32', cpu_workers=0)
    executor.cache.set_admission_budget(0)
    executor.cache.resident.update(previous.cache.resident)
    for block in model.blocks:
        block.moe.experts.expert_executor = executor
    return model, executor, index


@pytest.mark.parametrize('native_submit', [False, True])
@pytest.mark.parametrize('ring', [2, 3])
@pytest.mark.parametrize('host_source', ['none', 'owned', 'executor'])
def test_source_snapshot_fast_path_exact_avoids_host_resolution_and_layouts(
        gpu, monkeypatch, native_submit, ring, host_source):
    from mini_llm.ops.expert_residency import ExpertKey
    from mini_llm.ops.resident_expert_source import ResidentPackedExpertSource
    cp = gpu
    model, executor, index = canonical_snapshot_fixture(cp)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(host_mode='native', native_submit=native_submit,
        stream_min=1, ring_slots=ring, host_depth=2, direct_host=True,
        routed_stream=True, selective_unpinned=True, prioritize_registered=True)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '0')
    try:
        expected = warm_profile(p, model, x, w, ids)
        selected = [ExpertKey(executor.model_id, layer, 7) for layer in range(2)]
        if host_source == 'owned':
            p.prepare_profiled_host_source(executor, selected, budget_bytes=1024**2, reserve_bytes=0)
        elif host_source == 'executor':
            executor._resident_source = ResidentPackedExpertSource(executor._host_weights,
                selected, budget_bytes=1024**2, reserve_bytes=0, pin=True)
        monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '1')
        warm_profile(p, model, x, w, ids)
        cached = p._metadata_cache
        bound = cached['source_snapshot']
        assert bound is not None and p.counters['source_snapshot_binds'] == 1
        assert any(owner is index.store._owners[0] for owner in bound['owners'])
        layouts = bound['host_bundles']
        lookups = bound['provider_lookups']
        assert layouts == 12 and lookups == (12 if host_source == 'none' else 10)
        before = p.counters.copy()
        with monkeypatch.context() as patch:
            patch.setattr(p, '_metadata_signatures', lambda *args, **kwargs:
                          pytest.fail('rebuilt host layouts on a valid immutable snapshot'))
            for _ in range(2):
                p.begin_chunk(model, 5, 3)
                assert p._metadata_cache is cached and p._metadata_cache_hit
                assert all(not layer.routes_prepared and not layer.counts_submitted for layer in p._layers)
                for block, ref in zip(model.blocks, expected):
                    p.prepare_routes(block.moe.experts, ids)
                    exact(cp, p.run(block.moe.experts, x, w, ids), ref)
                p.end_chunk()
        delta = p.counters - before
        assert delta['source_snapshot_hits'] == 2
        assert delta['source_snapshot_host_layouts_avoided'] == 2*layouts
        assert delta['source_snapshot_provider_lookups_avoided'] == 2*lookups
        assert delta['metadata_blob_cache_hits'] == 2
        assert not executor.cache._protected
    finally:
        p.close()
        executor.close()
        index.store.close()
    assert p._metadata_cache is None


@pytest.mark.parametrize('change', ['provider', 'resolver', 'store_closed', 'layout',
    'cache_invalidate', 'explicit_invalidate', 'placement', 'pin_coverage', 'source_close',
    'host_source_close', 'pipeline_cache_clear'])
def test_source_snapshot_guard_invalidation(gpu, monkeypatch, change):
    from types import MappingProxyType
    from mini_llm.ops.expert_residency import ExpertKey
    from mini_llm.ops.resident_expert_source import ResidentPackedExpertSource
    cp = gpu
    model, executor, index = canonical_snapshot_fixture(cp)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(host_mode='native', native_submit=True, stream_min=1,
        ring_slots=3, host_depth=2, direct_host=True, routed_stream=True, selective_unpinned=True)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '1')
    try:
        expected = warm_profile(p, model, x, w, ids)
        selected = [ExpertKey(executor.model_id, 0, 7)]
        if change in ('source_close', 'pin_coverage'):
            p.prepare_profiled_host_source(executor, selected, budget_bytes=1024**2, reserve_bytes=0)
            warm_profile(p, model, x, w, ids)
        elif change == 'host_source_close':
            executor._resident_source = ResidentPackedExpertSource(executor._host_weights,
                selected, budget_bytes=1024**2, reserve_bytes=0, pin=True)
            warm_profile(p, model, x, w, ids)
        cached = p._metadata_cache
        assert cached['source_snapshot'] is not None
        if change == 'provider':
            executor.host_provider = lambda key: index.provider(key)
        elif change == 'resolver':
            original = executor.cpu_source_weights
            executor.cpu_source_weights = lambda *args: original(*args)
        elif change == 'store_closed':
            index.store.close()
        elif change == 'layout':
            index.descriptors = MappingProxyType(dict(index.descriptors))
        elif change == 'cache_invalidate':
            index.clear_source_cache()
        elif change == 'explicit_invalidate':
            index.invalidate_source_snapshots()
        elif change == 'placement':
            key, entry = next(iter(executor.cache.resident.items()))
            handle = entry[0]
            executor.cache.resident[key] = (NS(gate=handle.gate, up=handle.up, down=handle.down), entry[1])
        elif change == 'pin_coverage':
            p._prefill_source.pinned_bytes = 0
        elif change == 'source_close':
            p._prefill_source.close()
        elif change == 'host_source_close':
            executor._resident_source.close()
        elif change == 'pipeline_cache_clear':
            p._metadata_cache = None
        if change in ('store_closed', 'source_close', 'host_source_close'):
            with pytest.raises(RuntimeError, match='closed'):
                p.begin_chunk(model, 5, 3)
            assert p._metadata_cache is None and not p._active
        else:
            actual = warm_profile(p, model, x, w, ids)
            assert not p._metadata_cache_hit and p._metadata_cache is not cached
            for value, ref in zip(actual, expected):
                exact(cp, value, ref)
            if change in ('provider', 'resolver'):
                assert p._metadata_cache['source_snapshot'] is None
                before = p.counters['source_snapshot_hits']
                warm_profile(p, model, x, w, ids)
                assert p._metadata_cache_hit and p.counters['source_snapshot_hits'] == before
                assert p.counters['source_snapshot_fallbacks'] > 0
            elif change != 'pipeline_cache_clear':
                assert p.counters['source_snapshot_invalidations'] > 0
        assert not executor.cache._protected
    finally:
        p.close()
        executor.close()
        index.store.close()


def test_source_snapshot_requires_metadata_and_custom_provider_keeps_resolution(gpu, monkeypatch):
    model, executor, _ = model_fixture(gpu)
    x, w, ids, _ = inputs(gpu, 8)
    p = NativePrefillPipeline(host_mode='native', stream_min=1, ring_slots=3)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '0')
    try:
        with pytest.raises(ValueError, match='METADATA_CACHE=1'):
            p.begin_chunk(model, 5, 3)
        assert not p._active and not executor.protected
        monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
        expected = warm_profile(p, model, x, w, ids)
        before = len(executor.calls)
        actual = warm_profile(p, model, x, w, ids)
        assert len(executor.calls) - before == 12
        assert p._metadata_cache_hit and p._metadata_cache['source_snapshot'] is None
        assert p.counters['source_snapshot_hits'] == 0
        assert p.counters['source_snapshot_fallbacks'] == 2
        for value, ref in zip(actual, expected):
            exact(gpu, value, ref)
    finally:
        p.close()


@pytest.mark.parametrize('failure', ['partial', 'prepare', 'worker'])
def test_source_snapshot_failure_clears_pending_and_binding(gpu, monkeypatch, failure):
    model, executor, index = canonical_snapshot_fixture(gpu)
    x, w, ids, _ = inputs(gpu, 8)
    p = NativePrefillPipeline(host_mode='native', native_submit=True, stream_min=1,
        ring_slots=3, routed_stream=True, selective_unpinned=True)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '1')
    try:
        expected = warm_profile(p, model, x, w, ids)
        p.begin_chunk(model, 5, 3)
        assert p._metadata_cache_hit
        p.prepare_routes(model.blocks[0].moe.experts, ids)
        if failure == 'prepare':
            with pytest.raises(RuntimeError, match='already prepared'):
                p.prepare_routes(model.blocks[0].moe.experts, ids)
        elif failure == 'worker':
            p._fail(OSError('snapshot worker failure'))
        if failure == 'partial':
            p.end_chunk()
        else:
            with pytest.raises(RuntimeError, match='background worker'):
                p.end_chunk()
        assert p._metadata_cache is None and not p._active and not executor.cache._protected
        actual = warm_profile(p, model, x, w, ids)
        assert not p._metadata_cache_hit
        for value, ref in zip(actual, expected):
            exact(gpu, value, ref)
    finally:
        p.close()
        executor.close()
        index.store.close()


def test_source_snapshot_retains_backing_through_partial_drain(gpu, monkeypatch):
    import gc
    model, executor, index = canonical_snapshot_fixture(gpu)
    x, w, ids, _ = inputs(gpu, 8)
    p = NativePrefillPipeline(host_mode='native', native_submit=True, stream_min=1,
        ring_slots=3, routed_stream=True, selective_unpinned=True)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '1')
    owner = weakref.ref(index.store._owners[0])
    try:
        expected = warm_profile(p, model, x, w, ids)
        p.begin_chunk(model, 5, 3)
        assert p._metadata_cache_hit
        actual = p.run(model.blocks[0].moe.experts, x, w, ids)
        # Even explicit owner retirement cannot invalidate already exported
        # bytes borrowed by this active chunk. No subsequent chunk may bind it.
        index.clear_source_cache()
        index.store.close()
        gc.collect()
        assert owner() is not None
        p.close()
        exact(gpu, actual, expected[0])
        gc.collect()
        assert owner() is None and p._metadata_cache is None
        assert not executor.cache._protected
    finally:
        p.close()
        executor.close()
        index.store.close()


def test_native_host_bridge_import_is_lazy_and_abi_layout():
    subprocess.run([sys.executable, '-c',
        'import sys; from mini_llm.ops import native_prefill_issuer as n; '
        'assert "cupy" not in sys.modules; assert n._LIB is None; '
        'assert n.C.sizeof(n._Blob)==64; assert n.C.sizeof(n._Layer)==24; '
        'assert n.C.sizeof(n._Config)==128; assert n.C.sizeof(n._Execution)==152; '
        'assert n.C.sizeof(n._Result)==24'], check=True,
        env=dict(os.environ, MINI_LLM_BACKEND='numpy'))


@pytest.mark.parametrize('wave_fences', [False, True])
@pytest.mark.parametrize('native_submit', [False, True])
@pytest.mark.parametrize('ring', [2, 3])
@pytest.mark.parametrize('source_mode', ['bounce', 'direct', 'mixed'])
@pytest.mark.parametrize('routing', ['none', 'all', 'skewed'])
@pytest.mark.parametrize('selective', [False, True])
def test_native_host_issuer_matches_python_repeated_wraps(
        gpu, monkeypatch, ring, source_mode, routing, selective, native_submit, wave_fences):
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '1' if wave_fences else '0')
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
    p = NativePrefillPipeline(host_mode='native', native_submit=native_submit, **options)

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
            assert p.wave_fences == wave_fences
            assert stats['native_used_slots'] == len(p._seq)
            assert stats['native_wave_records'] == (len(p._seq) if wave_fences else 0)
            assert stats['native_used_waits'] == len(p._seq) - p.capacity
            assert stats['native_used_waits_deduplicated'] == 0  # Tiny rings: one streamed entry/wave.
            assert (stats['native_wave_fence_reuses'] > 0) == wave_fences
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


@pytest.mark.parametrize('native_submit', [False, True])
@pytest.mark.parametrize('resident', [(), tuple(range(8))])
def test_native_host_fullwalk_and_empty_sequence(gpu, resident, native_submit):
    cp = gpu
    model, executor, raw = model_fixture(cp, layers=2, resident=resident)
    x, w, ids, ids_host = inputs(cp, 8)
    expected = [scalar_reference(cp, x, w, ids_host, layer) for layer in raw]
    p = NativePrefillPipeline(host_mode='native', native_submit=native_submit,
        stream_min=1, ring_slots=2, host_depth=1)
    try:
        p.begin_chunk(model, 5, 3)
        for block, ref in zip(model.blocks, expected):
            exact(cp, p.run(block.moe.experts, x, w, ids), ref)
        p.end_chunk()
        assert p.counters['experts_streamed'] == (0 if resident else 16)
        assert p.counters['host_copies'] == (0 if resident else 48)
        assert not p.counters['skipped_copies'] and not p.counters['route_count_copies']
        assert p.last_route_counts is None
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


@pytest.mark.parametrize('wave_fences', [False, True])
@pytest.mark.parametrize('failure', ['external', 'generation'])
def test_native_host_failure_wakes_ctypes_waiter_drains_and_reuses(gpu, monkeypatch, failure, wave_fences):
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '1' if wave_fences else '0')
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


@pytest.mark.parametrize('ring', [2, 3])
@pytest.mark.parametrize('routing', ['none', 'all', 'skewed'])
@pytest.mark.parametrize('tokens', [5, 250])
@pytest.mark.parametrize('formats', [('IQ2_S', 'IQ4_NL'), ('IQ3_S', 'Q2_0')])
def test_native_submit_matches_native_host(gpu, monkeypatch, ring, routing, tokens, formats):
    cp = gpu
    E = 11
    model, executor, _ = model_fixture(cp, E=E, layers=2, resident=(0, 1, 4),
        gu=formats[0], down=formats[1])
    source = SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    x, w, ids, ids_host = inputs(cp, E, T=tokens)
    if routing == 'none':
        ids_host.fill(0)  # No streamed expert used.
    elif routing == 'all':
        ids_host[:] = np.resize(np.arange(E, dtype=np.int32), ids_host.shape)
    ids = cp.asarray(ids_host)
    options = dict(host_mode='native', stream_min=1, ring_slots=ring,
        host_depth=1 if ring == 2 else 3, workers=3, direct_host=True,
        routed_stream=True, selective_unpinned=True, routed_stream_depth=1)
    reference = NativePrefillPipeline(**options)
    try:
        reference.begin_chunk(model, tokens, 3)
        expected = [reference.run(b.moe.experts, x, w, ids) for b in model.blocks]
        reference.end_chunk()
    finally:
        reference.close()
    p = NativePrefillPipeline(native_submit=True, **options)
    prepare = native.prepare_execute
    plans = []

    def prepared(*args, **kwargs):
        plan = prepare(*args, **kwargs)
        plans.append(plan)
        return plan

    def forbidden(*args, **kwargs):
        raise AssertionError('whole-layer submission used Python per-wave execute_batch')

    monkeypatch.setattr(native, 'prepare_execute', prepared)
    monkeypatch.setattr(native, 'execute_batch', forbidden)
    try:
        p.begin_chunk(model, tokens, 3)
        helper = p._native_issuer
        for b, ref in zip(model.blocks, expected):
            exact(cp, p.run(b.moe.experts, x, w, ids), ref)
        assert len(plans) == 2
        for layer, plan in zip(p._layers, plans):
            assert layer.submission.plan is plan
            assert plan.kernels[0][2] == 256 // (64 * native.pick_ww(tokens*3, E))
        progress = helper.statistics()
        assert progress['issued'] == progress['consumed'] == len(p._seq)
        p.end_chunk()
        for key in ('batches', 'resident_reads', 'resident_weight_bytes',
                    'native_copied_records', 'native_used_records', 'host_copy_bytes'):
            assert p.counters[key] == reference.counters[key]
        total = sum(a.data.nbytes for trio in executor.sources.values() for a in trio)
        assert p.counters['weight_bytes_streamed'] + p.counters['skipped_bytes'] == total
        assert reference.counters['weight_bytes_streamed'] + reference.counters['skipped_bytes'] == total
        assert not executor.protected and helper._handle is None
    finally:
        p.close()


@pytest.mark.parametrize('E,resident,batches', [
    (260, tuple(range(260)), 3),  # 128 expert boundary, no streamed entries.
    (131, (0, 1, 4), 4),        # capacity 96 / 3 = 32 streamed per wave.
])
def test_native_submit_large_wave_boundaries(gpu, E, resident, batches):
    cp = gpu
    model, executor, _ = model_fixture(cp, E=E, layers=1, resident=resident)
    x, w, ids, _ = inputs(cp, E)
    outputs = []
    for submit in (False, True):
        p = NativePrefillPipeline(host_mode='native', native_submit=submit,
            stream_min=1, ring_slots=96, host_depth=3)
        try:
            p.begin_chunk(model, 5, 3)
            assert p.capacity == 96
            outputs.append(p.run(model.blocks[0].moe.experts, x, w, ids))
            p.end_chunk()
            assert p.counters['batches'] == batches
            assert p.counters['experts_streamed'] == E - len(resident)
            assert not executor.protected
        finally:
            p.close()
    exact(cp, outputs[1], outputs[0])


def profiled_fixture(cp, *, existing_source=False):
    from mini_llm.ops.quantized_weight import PackedGGUFWeight
    model, executor, raw = model_fixture(cp)
    fallback = SmallPinnedSource(cp, executor, lambda key: key.expert_id == 2) if existing_source else None
    for key, weights in executor.sources.items():
        for weight in weights:
            weight.data.flags.writeable = False
        executor.sources[key] = tuple(PackedGGUFWeight(w.data, w.shape, w.quant_type) for w in weights)
    # A synthetic pre-existing decoder plan retains the canonical weights. Source
    # preparation must neither replace it nor clear registrations.
    executor.decoder_registrations = dict(executor.sources)
    executor.clear_registrations = lambda: pytest.fail('decoder registrations changed')
    return model, executor, raw, fallback


def warm_profile(p, model, x, w, ids):
    p.begin_chunk(model, x.shape[0], ids.shape[1])
    expected = [p.run(block.moe.experts, x, w, ids) for block in model.blocks]
    p.end_chunk()
    return expected


def profiled_keys(p, executor):
    from mini_llm.ops.expert_residency import ExpertKey
    return tuple(ExpertKey(executor.model_id, layer, expert)
                 for layer, expert, count in p.last_route_counts if count > 0)


@pytest.mark.parametrize('mode', ['python', 'native', 'native_submit'])
@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('pin', [False, True])
def test_profiled_source_selected_coverage_and_exact_outputs(gpu, mode, partial, pin):
    cp = gpu
    model, executor, _, _ = profiled_fixture(cp)
    canonical = dict(executor.decoder_registrations)
    x, w, ids, ids_host = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=3, host_depth=2,
        host_mode='python' if mode == 'python' else 'native', native_submit=mode == 'native_submit',
        routed_stream=True, selective_unpinned=True)
    try:
        expected = warm_profile(p, model, x, w, ids)
        counts = np.bincount(ids_host.reshape(-1), minlength=8)
        assert p.last_route_counts == tuple((layer, e, int(c)) for layer in range(2)
                                            for e, c in enumerate(counts))
        selected = profiled_keys(p, executor)
        missing = [key for key in selected if key not in executor.cache.resident]
        page = os.sysconf('SC_PAGE_SIZE')
        bundle_bytes = sum(w.nbytes for w in executor.sources[missing[0]])
        stride = (bundle_bytes + page - 1) // page * page
        budget = stride * (2 if partial else len(missing))
        before_calls = len(executor.calls)
        stats = p.prepare_profiled_host_source(executor, selected,
            budget_bytes=budget, pin=pin, reserve_bytes=0)
        source = p._prefill_source
        prepared = missing[:2] if partial else missing
        assert list(source.bundles) == prepared
        assert stats['scope'] == 'profile_conditioned_prefill_only'
        assert stats['requested_experts'] == len(missing)
        assert stats['prepared_experts'] == len(prepared)
        assert stats['private_weight_copy_bytes'] == stride * len(prepared)
        assert stats['prepared_weight_bytes'] == bundle_bytes * len(prepared)
        assert stats['complete_complement'] == (not partial)
        assert stats['pin_error'] is None
        assert stats['pinned_experts'] == (len(prepared) if pin else 0)
        assert stats['pinned_expert_source_bytes'] == (budget if pin else 0)
        assert stats['pinned_weight_bytes'] == (bundle_bytes * len(prepared) if pin else 0)
        assert [key for _, key in executor.calls[before_calls:]] == missing
        assert not hasattr(executor, '_resident_source')
        for key in prepared:
            for actual, original in zip(source.weights(key), canonical[key]):
                np.testing.assert_array_equal(actual.data, original.data)
                assert not np.shares_memory(actual.data, original.data)
        # Both timed A/B arms may use the same copied source; only DMA changes.
        for direct in (False, True):
            p.direct_host = direct
            before_calls = len(executor.calls)
            p.begin_chunk(model, 5, 3)
            assert p.last_route_counts is None
            for layer in p._layers:
                for e, seq in enumerate(layer.sequences):
                    if seq is None:
                        continue
                    from mini_llm.ops.expert_residency import ExpertKey
                    key = ExpertKey(executor.model_id, layer.experts.layer_id, e)
                    if key in source.bundles:
                        assert layer.weights[e][0] is source.weights(key)[0]
                        assert p._direct[seq] == (source.dma_pointer(key) if direct else 0)
                    else:
                        assert layer.weights[e][0] is canonical[key][0]
                        assert p._direct[seq] == 0
            for block, ref in zip(model.blocks, expected):
                exact(cp, p.run(block.moe.experts, x, w, ids), ref)
            p.end_chunk()
            assert {key for _, key in executor.calls[before_calls:]} == set(canonical) - set(prepared)
            assert executor.decoder_registrations == canonical
            for key, weights in canonical.items():
                with executor.dispatch_scope(key.layer_id, (key.expert_id,)):
                    assert executor.cpu_source_weights(key) is weights
    finally:
        p.close()
    assert source.closed and p._prefill_source is None
    assert executor.decoder_registrations == canonical


def test_profiled_source_guards_and_reserve_are_transactional(gpu, monkeypatch):
    from mini_llm.ops import resident_expert_source as resident
    from mini_llm.ops.expert_residency import ExpertKey
    cp = gpu
    model, executor, _, _ = profiled_fixture(cp)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, routed_stream=True, ring_slots=2)
    try:
        with pytest.raises(RuntimeError, match='model-bound'):
            p.prepare_profiled_host_source(executor, (), budget_bytes=1024)
        p.begin_chunk(model, 5, 3)
        with pytest.raises(RuntimeError, match='inactive'):
            p.prepare_profiled_host_source(executor, (), budget_bytes=1024)
        p.end_chunk()
        assert p.last_route_counts is None
        warm_profile(p, model, x, w, ids)
        keys = profiled_keys(p, executor)
        with pytest.raises(ValueError, match='executor'):
            p.prepare_profiled_host_source(Executor(), keys, budget_bytes=1024**2)
        executor.cache._admission_limit = 1
        with pytest.raises(ValueError, match='frozen'):
            p.prepare_profiled_host_source(executor, keys, budget_bytes=1024**2)
        executor.cache._admission_limit = 0
        model._call_lock.acquire()
        try:
            with pytest.raises(RuntimeError, match='call lock'):
                p.prepare_profiled_host_source(executor, keys, budget_bytes=1024**2)
        finally:
            model._call_lock.release()
        lock = model._call_lock
        del model._call_lock
        with pytest.raises(RuntimeError, match='call lock'):
            p.prepare_profiled_host_source(executor, keys, budget_bytes=1024**2)
        model._call_lock = lock
        with pytest.raises(ValueError, match='key'):
            p.prepare_profiled_host_source(executor, [ExpertKey('wrong', 0, 3)], budget_bytes=1024**2)
        with pytest.raises(MemoryError, match='complete bundle'):
            p.prepare_profiled_host_source(executor, keys, budget_bytes=1)
        with monkeypatch.context() as patch:
            patch.setattr(resident, 'host_available_bytes', lambda: 6*1024**3)
            with pytest.raises(MemoryError, match='headroom'):
                p.prepare_profiled_host_source(executor, keys, budget_bytes=1024**2, pin=False)
        assert p._prefill_source is None and not executor.protected and not lock.locked()
        p.prepare_profiled_host_source(executor, keys, budget_bytes=1024**2, pin=False, reserve_bytes=0)
        with pytest.raises(RuntimeError, match='already owns'):
            p.prepare_profiled_host_source(executor, keys, budget_bytes=1024**2)
    finally:
        p.close()


@pytest.mark.parametrize('failure', ['partial', 'run', 'worker'])
def test_route_profile_clears_on_incomplete_or_failed_chunk(gpu, failure):
    model, executor, _, _ = profiled_fixture(gpu)
    x, w, ids, _ = inputs(gpu, 8)
    p = NativePrefillPipeline(stream_min=1, routed_stream=True, ring_slots=2,
        host_mode='native', native_submit=True)
    try:
        warm_profile(p, model, x, w, ids)
        assert p.last_route_counts is not None
        p.begin_chunk(model, 5, 3)
        assert p.last_route_counts is None
        p.run(model.blocks[0].moe.experts, x, w, ids)
        if failure == 'run':
            with pytest.raises(ValueError, match='order'):
                p.run(model.blocks[0].moe.experts, x, w, ids)
            # Even a subsequent complete execution must not publish a failed profile.
            p.run(model.blocks[1].moe.experts, x, w, ids)
        elif failure == 'worker':
            p._fail(OSError('profile failure'))
        if failure == 'worker':
            with pytest.raises(RuntimeError, match='background worker'):
                p.end_chunk()
        else:
            p.end_chunk()
        assert p.last_route_counts is None
        warm_profile(p, model, x, w, ids)
        assert p.last_route_counts is not None
        with pytest.raises(ValueError, match='CPU/MMQ'):
            p.begin_chunk(model, 0, 3)
        assert p.last_route_counts is None
    finally:
        p.close()


@pytest.mark.parametrize('failure', [False, True])
def test_profiled_source_fallback_owner_and_close_after_drain(gpu, monkeypatch, failure):
    cp = gpu
    model, executor, _, fallback = profiled_fixture(cp, existing_source=True)
    canonical = dict(executor.decoder_registrations)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, host_mode='native', native_submit=True,
        routed_stream=True, selective_unpinned=True, direct_host=True, ring_slots=2)
    try:
        warm_profile(p, model, x, w, ids)
        keys = profiled_keys(p, executor)
        p.prepare_profiled_host_source(executor, keys, budget_bytes=1024**2, reserve_bytes=0)
        source = p._prefill_source
        close = source.close
        closed = []

        def checked_close():
            assert not p._active and p._native_issuer is None and not executor.protected
            assert p._compute.done
            closed.append(True)
            close()

        monkeypatch.setattr(source, 'close', checked_close)
        p.begin_chunk(model, 5, 3)
        helper = p._native_issuer
        # Unselected expert 2 still uses the executor source's existing DMA pointer.
        seq = p._layers[0].sequences[2]
        from mini_llm.ops.expert_residency import ExpertKey
        key = ExpertKey(executor.model_id, 0, 2)
        assert p._direct[seq] == fallback.pointers[key] != 0
        assert fallback in p._source_owners and source in p._source_owners
        p.run(model.blocks[0].moe.experts, x, w, ids)
        if failure:
            p._fail(OSError('source retirement failure'))
            with pytest.raises(RuntimeError, match='background worker'):
                p.close()
        else:
            p.close()  # Partial chunk must drain before unregistering owned source.
        assert closed == [True] and source.closed and helper._handle is None
        assert executor._resident_source is fallback
        assert executor.decoder_registrations == canonical
        assert p.last_route_counts is None
    finally:
        p.close()


@pytest.mark.parametrize('mode', ['python', 'native', 'native_submit'])
@pytest.mark.parametrize('coverage', ['full', 'partial', 'mixed'])
@pytest.mark.parametrize('ring,tokens', [(2, 5), (3, 250)])
@pytest.mark.parametrize('direct', [False, True])
def test_registered_priority_exact_identity_and_original_profiles(
        gpu, mode, coverage, ring, tokens, direct):
    from mini_llm.ops.expert_residency import ExpertKey
    cp = gpu
    model, executor, _, fallback = profiled_fixture(cp, existing_source=coverage == 'mixed')
    canonical = dict(executor.decoder_registrations)
    x, w, ids, warm_ids = inputs(cp, 8, T=tokens)
    p = NativePrefillPipeline(stream_min=1, ring_slots=ring, host_depth=2,
        host_mode='python' if mode == 'python' else 'native', native_submit=mode == 'native_submit',
        routed_stream=True, selective_unpinned=True, direct_host=direct,
        prioritize_registered=True)
    try:
        warm_profile(p, model, x, w, ids)
        selected = profiled_keys(p, executor)
        # Put highest original expert first so partial coverage exercises a
        # nontrivial registered prefix, including a different per-layer order.
        selected = tuple(sorted(selected, key=lambda key: (key.layer_id, -key.expert_id)))
        first = next(key for key in selected if key not in executor.cache.resident)
        page = os.sysconf('SC_PAGE_SIZE')
        size = sum(weight.nbytes for weight in executor.sources[first])
        stride = (size + page - 1) // page * page
        p.prepare_profiled_host_source(executor, selected,
            budget_bytes=stride * (2 if coverage == 'partial' else len(selected)),
            pin=True, reserve_bytes=0)
        source = p._prefill_source
        # Route to ALL experts after preparation, not just the warm selection:
        # unregistered experts must retain every contribution too.
        ids_host = np.resize(np.arange(8, dtype=np.int32), (tokens, 3))
        ids = cp.asarray(ids_host)
        raw_routes = cp.asnumpy(w).copy()
        p.prioritize_registered = False
        expected = warm_profile(p, model, x, w, ids)
        expected_counts = p.last_route_counts
        counts = np.bincount(ids_host.reshape(-1), minlength=8)
        assert expected_counts == tuple((layer, e, int(c)) for layer in range(2)
                                        for e, c in enumerate(counts))
        p.prioritize_registered = True
        before = p.counters.copy()
        calls_before = len(executor.calls)
        p.begin_chunk(model, tokens, 3)
        saw_permutation = False
        next_sequence = 0
        for layer in p._layers:
            registered = []
            resident = []
            for original in range(8):
                key = ExpertKey(executor.model_id, layer.experts.layer_id, original)
                resident.append(key in executor.cache.resident)
                owner = source if key in source.bundles else fallback
                registered.append(bool(not resident[-1] and owner is not None and owner.dma_pointer(key)))
            order = tuple(range(8))
            if any(registered):
                order = tuple(sorted(order, key=lambda e: (not resident[e] and not registered[e], e)))
            assert layer.compute_to_original == order
            inverse = np.argsort(order).astype(np.int32)
            np.testing.assert_array_equal(layer.original_to_compute_host, inverse)
            changed = order != tuple(range(8))
            assert layer.order_mode == ('registered_first' if changed else 'identity')
            if changed:
                saw_permutation = True
                np.testing.assert_array_equal(cp.asnumpy(layer.original_to_compute), inverse)
                assert layer.mapped_ids.shape == ids.shape
            else:
                assert layer.original_to_compute is None and layer.mapped_ids is None
            for compute, original in enumerate(order):
                key = ExpertKey(executor.model_id, layer.experts.layer_id, original)
                seq = layer.sequences[compute]
                if resident[original]:
                    assert seq is None
                    handle = executor.cache.resident[key][0]
                    assert layer.weights[compute][0] is handle.gate
                else:
                    assert seq == next_sequence
                    next_sequence += 1
                    assert p._seq_routes[seq] == (layer.experts.layer_id, compute)
                    actual = source.weights(key) if key in source.bundles else canonical[key]
                    assert layer.weights[compute][0] is actual[0]
                    assert bool(p._direct[seq]) == (direct and registered[original])
        assert saw_permutation
        for block, ref in zip(model.blocks, expected):
            exact(cp, p.run(block.moe.experts, x, w, ids), ref)
        # Keep only weak references to owned permutation arrays; layers must hold
        # them through compute completion, then release them on chunk retirement.
        maps = [weakref.ref(layer.original_to_compute) for layer in p._layers
                if layer.original_to_compute is not None]
        mapped = [weakref.ref(layer.mapped_ids) for layer in p._layers if layer.mapped_ids is not None]
        layer = None
        assert all(ref() is not None for ref in maps + mapped)
        p.end_chunk()
        assert all(ref() is None for ref in maps + mapped)
        assert p.last_route_counts == expected_counts
        exact(cp, ids, cp.asarray(ids_host))
        np.testing.assert_array_equal(cp.asnumpy(w), raw_routes)
        assert {key for _, key in executor.calls[calls_before:]} == set(canonical) - set(source.bundles)
        assert executor.decoder_registrations == canonical
        total = sum(weight.nbytes for weights in canonical.values() for weight in weights)
        actual = p.counters - before
        assert actual['weight_bytes_streamed'] + actual['skipped_bytes'] == total
        assert actual['resident_reads'] == 4
        assert not executor.protected
    finally:
        p.close()


@pytest.mark.parametrize('mode', ['python', 'native_submit'])
@pytest.mark.parametrize('source_kind', ['none', 'unpinned'])
def test_registered_priority_without_registered_source_is_identity(gpu, mode, source_kind):
    cp = gpu
    model, executor, _, _ = profiled_fixture(cp)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, routed_stream=True,
        selective_unpinned=True, host_mode='python' if mode == 'python' else 'native',
        native_submit=mode == 'native_submit', direct_host=True, prioritize_registered=True)
    try:
        expected = warm_profile(p, model, x, w, ids)
        if source_kind == 'unpinned':
            p.prepare_profiled_host_source(executor, profiled_keys(p, executor),
                budget_bytes=1024**2, pin=False, reserve_bytes=0)
        p.begin_chunk(model, 5, 3)
        for layer in p._layers:
            assert layer.compute_to_original == tuple(range(8))
            assert layer.order_mode == 'identity'
            assert layer.original_to_compute is None and layer.mapped_ids is None
        for block, ref in zip(model.blocks, expected):
            exact(cp, p.run(block.moe.experts, x, w, ids), ref)
        p.end_chunk()
    finally:
        p.close()


@pytest.mark.parametrize('mode', ['python', 'native_submit'])
def test_registered_priority_direct_prefix_issues_before_unpublished_counts(gpu, mode):
    from mini_llm.ops.expert_residency import ExpertKey
    cp = gpu
    model, executor, _, _ = profiled_fixture(cp)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=3, host_depth=2,
        routed_stream=True, selective_unpinned=True, direct_host=True,
        host_mode='python' if mode == 'python' else 'native', native_submit=mode == 'native_submit')
    try:
        expected = warm_profile(p, model, x, w, ids)
        # Expert 0 is unregistered, while 7 is registered. Identity order blocks
        # on 0; priority order must issue 7 even before this layer publishes counts.
        keys = [ExpertKey(executor.model_id, layer, 7) for layer in range(2)]
        p.prepare_profiled_host_source(executor, keys, budget_bytes=1024**2, reserve_bytes=0)
        for prioritized in (False, True):
            p.prioritize_registered = prioritized
            p.begin_chunk(model, 5, 3)
            assert not p._layers[0].counts_submitted
            if prioritized:
                assert p._layers[0].compute_to_original[:3] == (1, 4, 7)
                if p._native_issuer is not None:
                    # No count publication is required to reach a direct prefix.
                    p._native_issuer.wait_issued(1, p._compute.ptr)
                else:
                    with p._cv:
                        assert p._cv.wait_for(lambda: p._issued >= 1, timeout=10)
            else:
                time.sleep(.02)
                issued = p._native_issuer.statistics()['issued'] if p._native_issuer else p._issued
                assert issued == 0
            for block, ref in zip(model.blocks, expected):
                exact(cp, p.run(block.moe.experts, x, w, ids), ref)
            p.end_chunk()
    finally:
        p.close()


@pytest.mark.parametrize('mode', ['python', 'native', 'native_submit'])
@pytest.mark.parametrize('routing', ['off', 'routed', 'selective'])
@pytest.mark.parametrize('ring', [2, 3])
def test_early_routes_exact_single_group_and_publication(gpu, monkeypatch, mode, routing, ring):
    cp = gpu
    model, executor, _, _ = profiled_fixture(cp)
    x, w, ids, ids_host = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=ring, host_depth=2,
        host_mode='python' if mode == 'python' else 'native', native_submit=mode == 'native_submit',
        routed_stream=routing != 'off', selective_unpinned=routing == 'selective',
        direct_host=True, prioritize_registered=True)
    try:
        # Exercise early grouping with a non-identity registered-first map too.
        warm_profile(p, model, x, w, ids)
        from mini_llm.ops.expert_residency import ExpertKey
        selected = [ExpertKey(executor.model_id, layer, 7) for layer in range(2)]
        p.prepare_profiled_host_source(executor, selected, budget_bytes=1024**2, reserve_bytes=0)
        expected = warm_profile(p, model, x, w, ids)
        expected_counts = p.last_route_counts
        groups, quantizations, publications, workspaces = [], [], [], []
        group, quantize = native.group, native.quantize
        publish, workspace = p._publish_counts, p._get_workspace

        def grouped(*args, **kwargs):
            groups.append(args[0])
            return group(*args, **kwargs)

        def quantized(*args, **kwargs):
            quantizations.append(args[0])
            return quantize(*args, **kwargs)

        def published(*args):
            publications.append(args[0])
            return publish(*args)

        def allocated(ex):
            result = workspace(ex)
            workspaces.append(result)
            return result

        monkeypatch.setattr(native, 'group', grouped)
        monkeypatch.setattr(native, 'quantize', quantized)
        monkeypatch.setattr(p, '_publish_counts', published)
        monkeypatch.setattr(p, '_get_workspace', allocated)
        before = p.counters.copy()
        p.begin_chunk(model, 5, 3)
        for i, (block, ref) in enumerate(zip(model.blocks, expected)):
            layer = p._layers[i]
            assert layer.order_mode == 'registered_first'
            p.prepare_routes(block.moe.experts, ids)
            assert len(groups) == i + 1 and len(quantizations) == i
            assert len(publications) == (i + 1 if routing != 'off' else 0)
            assert layer.routes_prepared and layer.route_ids is ids
            assert layer.route_workspace is workspaces[i]
            assert p._next_layer == i  # Preparation is not layer execution.
            exact(cp, p.run(block.moe.experts, x, w, ids), ref)
            assert len(groups) == len(quantizations) == len(workspaces) == i + 1
        p.end_chunk()
        actual = p.counters - before
        assert actual['early_route_preparations'] == 2
        assert actual['early_route_publications'] == (2 if routing != 'off' else 0)
        assert actual['route_count_copies'] == (2 if routing != 'off' else 0)
        assert actual['route_count_bytes'] == (64 if routing != 'off' else 0)
        assert p.last_route_counts == expected_counts
        exact(cp, ids, cp.asarray(ids_host))
        assert not executor.protected
    finally:
        p.close()


@pytest.mark.parametrize('mode', ['python', 'native_submit'])
@pytest.mark.parametrize('failure', ['pending', 'duplicate', 'group', 'publish', 'wrong_ids'])
def test_early_routes_pending_failure_drains_and_reuses(gpu, monkeypatch, mode, failure):
    cp = gpu
    model, executor, _ = model_fixture(cp)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, host_depth=1,
        routed_stream=True, selective_unpinned=True,
        host_mode='python' if mode == 'python' else 'native', native_submit=mode == 'native_submit')
    try:
        expected = warm_profile(p, model, x, w, ids)
        p.begin_chunk(model, 5, 3)
        helper = p._native_issuer
        layer = p._layers[0]
        prepared_ids = ids.copy()
        owner = weakref.ref(prepared_ids)
        with monkeypatch.context() as patch:
            if failure == 'group':
                def fail_group(*args, **kwargs):
                    raise OSError('early group failure')
                patch.setattr(native, 'group', fail_group)
            elif failure == 'publish':
                publish = p._publish_counts
                def fail_publish(*args):
                    publish(*args)
                    raise OSError('early publication failure')
                patch.setattr(p, '_publish_counts', fail_publish)
            if failure in ('group', 'publish'):
                with pytest.raises(OSError, match='early'):
                    p.prepare_routes(model.blocks[0].moe.experts, prepared_ids)
            else:
                p.prepare_routes(model.blocks[0].moe.experts, prepared_ids)
                if failure == 'duplicate':
                    with pytest.raises(RuntimeError, match='already prepared'):
                        p.prepare_routes(model.blocks[0].moe.experts, prepared_ids)
                elif failure == 'wrong_ids':
                    with pytest.raises(ValueError, match='same ID buffer'):
                        p.run(model.blocks[0].moe.experts, x, w, ids)
        prepared_ids = None
        assert owner() is not None  # Including partially submitted preparation.
        layer = None
        if failure in ('duplicate', 'group', 'publish'):
            with pytest.raises(RuntimeError, match='background worker'):
                p.end_chunk()
        else:
            p.end_chunk()
        assert p.last_route_counts is None
        if failure not in ('duplicate', 'group', 'publish'):
            assert owner() is None
        assert not executor.protected and not p._active and not p._layers
        assert helper is None or helper._handle is None
        p.begin_chunk(model, 5, 3)
        # Sticky failures preserve diagnostic tracebacks until begin resets the
        # error. Their argument owners are not pending records in the new chunk.
        import gc
        gc.collect()
        assert owner() is None
        assert all(not layer.routes_prepared and layer.route_workspace is None for layer in p._layers)
        for block, ref in zip(model.blocks, expected):
            p.prepare_routes(block.moe.experts, ids)
            exact(cp, p.run(block.moe.experts, x, w, ids), ref)
        p.end_chunk()
        assert p.last_route_counts is not None
    finally:
        p.close()


@pytest.mark.parametrize('router_kind', ['capturable', 'source'])
@pytest.mark.parametrize('shared_failure', [False, True])
def test_moe_early_routes_callsite_order_and_cleanup(gpu, monkeypatch, router_kind, shared_failure):
    from mini_llm.external import qwen4exp_prefill as prefill
    from mini_llm.ops import native_prefill_dense
    cp = gpu
    model, executor, _ = model_fixture(cp, layers=1)
    x, w, ids, ids_host = inputs(cp, 8)
    executor.counters = {'prefill_source_router_chunks': 0}
    model.expert_executor = executor
    model._source_prefill_dense_workspace = object() if router_kind == 'source' else None
    monkeypatch.setenv('MINI_LLM_PREFILL_HC_ROUTER', 'source' if router_kind == 'source' else 'reference')
    monkeypatch.setattr(native_prefill_dense, 'route_chunk', lambda *args: (w[None], ids[None]))
    moe = NS(experts=model.blocks[0].moe.experts, scale=.75,
        router=NS(_capturable_logits=True, forward=lambda x: (w[None], ids[None])),
        gate=object(), up=object(), down=object(), shared_graph_decode=False,
        shared_gate=cp.zeros(256, cp.float32))
    events = []
    fail_shared = False

    def project(model, weight, name, hidden):
        events.append('shared')
        if fail_shared:
            raise OSError('synthetic shared failure')
        return cp.full((hidden.shape[0], 256 if weight is moe.down else 128), .125, cp.float32)

    monkeypatch.setattr(prefill, '_project', project)
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, host_depth=1,
        host_mode='native', native_submit=True, routed_stream=True, selective_unpinned=True)
    group, publish, quantize = native.group, p._publish_counts, native.quantize

    def grouped(*args, **kwargs):
        events.append('group')
        return group(*args, **kwargs)

    def published(*args):
        events.append('publish')
        return publish(*args)

    def quantized(*args, **kwargs):
        events.append('quantize')
        return quantize(*args, **kwargs)

    monkeypatch.setattr(native, 'group', grouped)
    monkeypatch.setattr(p, '_publish_counts', published)
    monkeypatch.setattr(native, 'quantize', quantized)
    try:
        monkeypatch.delenv('MINI_LLM_NATIVE_PREFILL_EARLY_ROUTES', raising=False)
        p.begin_chunk(model, 5, 3)
        expected = prefill._moe(model, 0, moe, x, pipeline=p)
        p.end_chunk()
        assert events[:3] == ['shared'] * 3
        assert events[-3:] == ['quantize', 'group', 'publish']
        expected_counts = p.last_route_counts
        events.clear()
        monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_EARLY_ROUTES', '1')
        p.begin_chunk(model, 5, 3)
        fail_shared = shared_failure
        if shared_failure:
            with pytest.raises(OSError, match='shared failure'):
                prefill._moe(model, 0, moe, x, pipeline=p)
            assert events == ['group', 'publish', 'shared']
            p.end_chunk()
            assert p.last_route_counts is None and not p._layers
            fail_shared = False
            events.clear()
            p.begin_chunk(model, 5, 3)
        actual = prefill._moe(model, 0, moe, x, pipeline=p)
        p.end_chunk()
        assert events == ['group', 'publish', 'shared', 'shared', 'shared', 'quantize']
        exact(cp, actual, expected)
        exact(cp, ids, cp.asarray(ids_host))
        assert p.last_route_counts == expected_counts
        assert not executor.protected
    finally:
        p.close()


@pytest.mark.parametrize('wave_fences', [False, True])
@pytest.mark.parametrize('failure', ['descriptor', 'launch'])
def test_native_submit_failure_cleanup_and_reuse(gpu, monkeypatch, failure, wave_fences):
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WAVE_FENCES', '1' if wave_fences else '0')
    from mini_llm.ops import native_prefill_issuer as issuer
    cp = gpu
    model, executor, _ = model_fixture(cp, layers=2, resident=())
    source = SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    x, w, ids, _ = inputs(cp, 8)
    p = NativePrefillPipeline(host_mode='native', native_submit=True, stream_min=1,
        ring_slots=2, host_depth=1, direct_host=True, routed_stream=True,
        selective_unpinned=True)
    original = issuer.NativePrefillIssuer.run_layer

    def fail(self, submission):
        if failure == 'descriptor':
            submission.sequences[0] = -2
        else:
            submission.descriptor.gu_smem = 0xffffffff
        return original(self, submission)

    try:
        p.begin_chunk(model, 5, 3)
        helper = p._native_issuer
        with monkeypatch.context() as patch:
            patch.setattr(issuer.NativePrefillIssuer, 'run_layer', fail)
            with pytest.raises(RuntimeError, match='background worker'):
                p.run(model.blocks[0].moe.experts, x, w, ids)
        helper.stop_join()
        assert helper.statistics()['live_threads'] == 0
        with pytest.raises(RuntimeError, match='background worker'):
            p.end_chunk()
        assert helper._handle is None and not p._active and not executor.protected
        p.begin_chunk(model, 5, 3)
        for b in model.blocks:
            p.run(b.moe.experts, x, w, ids)
        p.end_chunk()
    finally:
        p.close()
