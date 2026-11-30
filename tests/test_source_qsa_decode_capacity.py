"""Bounded logical/physical ownership tests; GPU tests require explicit permission.

CPU simulation checks page placement/lifetimes, not CUDA arithmetic. Enable the
separate kernel parity tests with MINI_LLM_SOURCE_CAPACITY_GPU=1 and CuPy.
"""
from contextlib import contextmanager
import os
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.ops import source_qsa_decode as source
from mini_llm.ops import native_qsa_prefill as native
from mini_llm.ops import source_qsa_decode_kernel as splitk


class DeviceArray(np.ndarray):
    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)

    def set(self, value):
        self[...] = value


class Pool:
    def __init__(self):
        self.live = {}
        self.reserved = self.peak = 0
        self.limit = 0

    def set_limit(self, *, size):
        self.limit = size

    def malloc(self):
        pass

    def track(self, array):
        size = (array.nbytes+511)//512*512
        self.reserved += size
        self.peak = max(self.peak, self.reserved)
        if self.reserved > self.limit:
            raise MemoryError('simulated private allocator exceeded admission')
        key = id(array)
        self.live[key] = size
        weakref.finalize(array, self.live.pop, key, None)
        return array

    def used_bytes(self):
        return sum(self.live.values())

    def total_bytes(self):
        return self.reserved

    def free_all_blocks(self):
        self.reserved = self.used_bytes()


class State:
    pass


@pytest.fixture
def simulated(monkeypatch):
    from mini_llm.ops import finite_checks_gpu as checks
    from mini_llm.external import qwen4exp_hyperconnection as hc
    monkeypatch.setattr(hc, '_sigmoid', lambda a: 1/(1+np.exp(-a)))
    current = [None]
    stream = SimpleNamespace(capturing=False, synchronizations=0)
    stream.is_capturing = lambda: stream.capturing
    def synchronize():
        stream.synchronizations += 1
    stream.synchronize = synchronize
    stream.wait_event = lambda event: None
    event = SimpleNamespace(record=lambda: None, synchronize=synchronize)

    @contextmanager
    def device(_):
        yield

    @contextmanager
    def allocator(malloc):
        current[0] = malloc.__self__
        try:
            yield
        finally:
            current[0] = None

    def array(value):
        return np.asarray(value).view(DeviceArray)

    def empty(shape, dtype):
        result = np.empty(shape, dtype).view(DeviceArray)
        return current[0].track(result) if current[0] is not None else result

    def arange(*args, **kwargs):
        result = np.arange(*args, **kwargs).view(DeviceArray)
        return current[0].track(result) if current[0] is not None else result

    fake = SimpleNamespace(empty=empty, empty_like=lambda a: empty(a.shape, a.dtype),
        arange=arange, ascontiguousarray=lambda a: array(np.ascontiguousarray(a)),
        asnumpy=lambda a: np.asarray(a).copy(), any=np.any, abs=np.abs,
        float32=np.float32, int32=np.int32, uint32=np.uint32,
        cuda=SimpleNamespace(MemoryPool=Pool, using_allocator=allocator, Device=device,
            Event=lambda **kwargs: event, get_current_stream=lambda: stream,
            runtime=SimpleNamespace(getDevice=lambda: 0)))
    monkeypatch.setattr(source, 'xp', fake)
    monkeypatch.setattr(checks, 'all_finite_gpu', lambda *a: all(np.isfinite(x).all() for x in a))
    monkeypatch.setattr(checks, 'finite_status_gpu', lambda *a: np.uint32(
        not all(np.isfinite(x).all() for x in a)))

    def allocate(pages, *, page_table):
        shape = (pages, 2, 4)
        return native.Q8Cache(empty(shape+(256,), np.int8), empty(shape+(256,), np.int8),
            empty(shape+(4,), np.float16), empty(shape+(4,), np.float16), page_table)

    def append(k, v, pos, cache):
        for values, codes, scales in ((k, cache.k, cache.k_scale),
                                      (v, cache.v, cache.v_scale)):
            rows = np.arange(pos, pos+len(values))
            pages = np.asarray(cache.page_table)[rows//4]
            assert (pages >= 0).all()
            blocks = np.asarray(values).reshape(len(values), 2, 4, 64)
            scale = (np.max(np.abs(blocks), axis=-1)/127).astype(np.float16)
            divided = np.divide(blocks, scale[..., None], out=np.zeros_like(blocks),
                                where=scale[..., None] != 0)
            quantized = np.clip(np.rint(divided), -127, 127).astype(np.int8)
            codes[pages, :, rows % 4] = quantized.reshape(len(values), 2, 256)
            scales[pages, :, rows % 4] = scale

    calls = []
    def attend(q, cache, ids, steps, *, out):
        selected = np.asarray(ids[0])
        pages = np.asarray(cache.page_table)[selected//4]
        assert (pages >= 0).all()
        values = cache.v[pages, :, selected % 4].reshape(len(selected), 2, 4, 64)
        scales = cache.v_scale[pages, :, selected % 4]
        decoded = values.astype(np.float32)*scales[..., None].astype(np.float32)
        calls.append((selected.copy(), np.asarray(steps).copy(), decoded.reshape(len(selected), 2, 256)))
        out.fill(0)
        return out

    monkeypatch.setattr(native, 'allocate_cache', allocate)
    monkeypatch.setattr(native, 'kv_append', append)
    monkeypatch.setattr(native, '_array', lambda *args, **kwargs: None)
    monkeypatch.setattr(native, 'prompt_attn_batch', attend)
    monkeypatch.setattr(splitk, 'decode_attn', lambda q, cache, ids, step, *, scratch, out:
        attend(q[None], cache, ids[None], step[None], out=out[None]))
    owners = []
    def create(length, *, capacity=262144, admitted_rows=10922, mode='prompt', writable=False):
        state = State()
        state.max_length, state.length = capacity, length
        shape = (capacity, 2, 256)
        state.keys = np.zeros(shape, np.float32) if writable else np.broadcast_to(np.zeros((1, 2, 256), np.float32), shape)
        state.values = np.zeros(shape, np.float32) if writable else np.broadcast_to(np.ones((1, 2, 256), np.float32), shape)
        state.staged_keys = state.staged_values = array(np.empty((0, 2, 256), np.float32))
        owner = source.SourceDecodeCache(state, admitted_rows, kernel_mode=mode)
        owners.append(owner)
        return state, owner

    def inputs(length):
        return tuple(array(np.full(shape, .125, np.float32)) for shape in
            ((24, 256), (24, 512), (2, 256), (2, 256))) + (
            array(np.linspace(0, length, min(length+1, 2051), dtype=np.int32)),)

    yield SimpleNamespace(create=create, inputs=inputs, calls=calls, stream=stream, array=array)
    for owner in owners:
        owner.close()


@pytest.mark.parametrize('mode', ['prompt', 'splitk'])
@pytest.mark.parametrize('length', [4096, 16384])
def test_logical_262k_small_populated_prefix(simulated, length, mode):
    state, owner = simulated.create(length, mode=mode)
    assert owner.max_rows == 262144
    assert owner.allocated_rows == length+256
    owner.attend(state, *simulated.inputs(length))
    stats = owner.statistics()
    assert stats['logical_capacity'] == 262144
    assert stats['allocated_rows'] == length+256
    assert stats['index_d2h_bytes'] == stats['fallback_calls'] == 0
    assert stats['seeds'] == 1 and owner.valid_length == length
    assert owner._pool.peak <= owner.budget_bytes
    assert (owner._scratch is not None) == (mode == 'splitk')


def test_growth_releases_old_pool_before_reseeding(simulated):
    state, owner = simulated.create(4096)
    owner.attend(state, *simulated.inputs(state.length))
    old_rows = owner.allocated_rows
    old_cache = weakref.ref(owner.cache.k)
    state.length = old_rows
    owner.attend(state, *simulated.inputs(state.length))
    assert old_cache() is None
    assert owner.allocated_rows == old_rows+260
    assert owner.valid_length == state.length
    assert owner.counters['seeds'] == 2
    assert owner._pool.peak <= owner.budget_bytes
    assert owner.counters['growth_d2d_bytes'] == 0


@pytest.mark.parametrize('mode', ['prompt', 'splitk'])
def test_selected_pages_keep_original_far_old_tail_and_current(simulated, mode):
    state, owner = simulated.create(70003, mode=mode)
    q, qg, k, v, ids = simulated.inputs(state.length)
    original_ids = np.asarray(ids).copy()
    owner.attend(state, q, qg, k, v, ids)
    selected, steps, decoded = simulated.calls[-1]
    np.testing.assert_array_equal(selected, original_ids)
    np.testing.assert_array_equal(steps, native.make_steps(state.length, 1))
    # Every selected historical row came from canonical ones; current comes
    # from the speculative device row, never the uncommitted host slot.
    assert np.all(np.abs(decoded[:-1]-1) < .001)
    assert np.all(np.abs(decoded[-1]-.125) < .001)
    assert selected[0] == 0 and selected[-2] > owner.physical_rows
    assert selected[-1] == state.length
    assert owner.valid_length == 0 and owner._mode == 'selected'
    assert owner.counters['index_d2h_bytes'] == ids.nbytes
    assert owner.counters['fallback_pages'] == np.unique(selected//4).size
    owner.commit(state.length, k, v)
    assert owner.valid_length == 0
    assert owner._pool.peak <= owner.budget_bytes


@pytest.mark.parametrize('include_current', [False, True])
@pytest.mark.parametrize('length', [70000, 262143])
def test_fallback_page_identity_mutations_and_partial_final_page(simulated, length, include_current):
    state, owner = simulated.create(length)
    shape = state.values.shape
    rows = np.arange(state.max_length, dtype=np.float32)[:, None, None]/100000+1
    state.values = np.broadcast_to(rows, shape)
    q, qg, k, v, _ = simulated.inputs(length)
    ids = simulated.array(np.linspace(0, length if include_current else length-4,
                                     2051, dtype=np.int32))
    for offset in (0, 3):
        if offset:
            # Replace canonical storage at the same committed length. Overflow
            # must rebuild from it, never reuse the previous working-page image.
            state.values = np.broadcast_to(rows+offset, shape)
        owner.attend(state, q, qg, k, v, ids)
        selected, steps, decoded = simulated.calls[-1]
        expected = np.asarray(state.values[selected]).copy()
        if include_current:
            expected[-1] = v
        np.testing.assert_allclose(decoded, expected, atol=.002, rtol=.001)
        np.testing.assert_array_equal(steps, native.make_steps(length, 1))
    assert owner.counters['fallback_calls'] == 2
    assert owner._pool.peak <= owner.budget_bytes


def test_cross_physical_ceiling_uses_fallback_not_truncated_prefix(simulated):
    state, owner = simulated.create(5)
    state.length = owner.physical_rows-1
    owner.attend(state, *simulated.inputs(state.length))
    assert owner.allocated_rows == owner.physical_rows
    assert owner.counters['fallback_calls'] == 0
    state.length = owner.physical_rows
    owner.attend(state, *simulated.inputs(state.length))
    assert owner.counters['fallback_calls'] == 1
    assert simulated.calls[-1][0][-1] == state.length
    assert owner._pool.peak <= owner.budget_bytes


@pytest.mark.parametrize('mode', ['prompt', 'splitk'])
def test_physical_ceiling_exact_rounded_boundary(mode):
    pages = (262144+3)//4
    budget = source.SourceDecodeCache._allocation_bytes(pages, 2051, mode)
    assert source.SourceDecodeCache.physical_capacity(262144, budget, mode) == 8204
    with pytest.raises(MemoryError, match='exceeds admitted'):
        source.SourceDecodeCache.physical_capacity(262144, budget-1, mode)
    capacity = source.SourceDecodeCache.physical_capacity(262144, 10922*4096, mode)
    assert capacity < 262144 and capacity % 4 == 0
    assert source.SourceDecodeCache._allocation_bytes(pages, capacity//4, mode) <= 10922*4096
    assert source.SourceDecodeCache._allocation_bytes(pages, capacity//4+1, mode) > 10922*4096


@pytest.mark.parametrize('mutation', ['view', 'copyto', 'identity', 'rollback', 'reset'])
def test_prefix_revision_and_rollback_reseed(simulated, mutation):
    state, owner = simulated.create(5, capacity=1024, writable=True)
    q, qg, k, v, ids = simulated.inputs(state.length)
    owner.attend(state, q, qg, k, v, ids)
    state.keys[5], state.values[5] = k, v
    owner.commit(5, k, v)
    state.length = 6
    if mutation == 'view':
        state.values[:2].fill(2)
    elif mutation == 'copyto':
        np.copyto(state.values[:2], np.full((2, 2, 256), 2, np.float32))
    elif mutation == 'identity':
        state.values = np.full(state.values.shape, 2, np.float32)
    elif mutation == 'rollback':
        state.length = 3
        owner.invalidate()
    else:
        state.length = 0
        owner.invalidate()
    owner.attend(state, *simulated.inputs(state.length))
    assert owner.counters['seeds'] == 2
    assert owner.valid_length == state.length


def test_fallback_rollback_restores_prefix_mapping(simulated):
    state, owner = simulated.create(70000)
    owner.attend(state, *simulated.inputs(state.length))
    state.length = 7
    owner.invalidate()
    owner.attend(state, *simulated.inputs(state.length))
    assert owner._mode == 'prefix' and owner.valid_length == 7
    assert owner.counters['fallback_calls'] == 1
    np.testing.assert_array_equal(owner.cache.page_table[:owner.allocated_rows//4],
                                  np.arange(owner.allocated_rows//4))


@pytest.mark.parametrize('fallback', [False, True])
def test_nonfinite_canonical_and_current_fail_without_commit(simulated, fallback):
    length = 70000 if fallback else 5
    state, owner = simulated.create(length)
    state.values = np.broadcast_to(np.full((1, 2, 256), np.nan, np.float32), state.values.shape)
    with pytest.raises(ValueError, match='canonical K/V must be finite'):
        owner.attend(state, *simulated.inputs(length))
    assert owner.valid_length == 0 and owner._pending is None
    state.values = np.broadcast_to(np.ones((1, 2, 256), np.float32), state.values.shape)
    q, qg, k, v, ids = simulated.inputs(length)
    v.fill(np.nan)
    with pytest.raises(ValueError, match='must be finite'):
        owner.attend(state, q, qg, k, v, ids)
    assert state.length == length and owner.valid_length == 0 and owner._pending is None


@pytest.mark.parametrize('length', [5, 70000])
@pytest.mark.parametrize('deferred', [False, True])
def test_range_failure_and_deferred_status_preserve_rejection(simulated, length, deferred):
    state, owner = simulated.create(length)
    q, qg, k, v, ids = simulated.inputs(length)
    v.fill(65504*128)
    if deferred:
        status = np.zeros((), np.uint32)
        # Deliberately invalid deferred inputs can produce nonfinite speculative
        # quantized intermediates; only status rejection is meaningful here.
        with np.errstate(over='ignore', invalid='ignore'):
            owner.attend(state, q, qg, k, v, ids, validation_status=status)
        assert status != 0
        # As in the existing deferred API, the enclosing caller rejects status
        # and invalidates before publishing canonical state.
        owner.invalidate()
    else:
        with pytest.raises(ValueError, match='representable FP16 scales'):
            owner.attend(state, q, qg, k, v, ids)
    assert state.length == length and owner.valid_length == 0 and owner._pending is None


@pytest.mark.parametrize('bad_ids', ['negative', 'future', 'duplicate', 'descending'])
def test_invalid_overflow_ids_invalidate_without_kernel_launch(simulated, bad_ids):
    state, owner = simulated.create(70000)
    q, qg, k, v, ids = simulated.inputs(state.length)
    if bad_ids == 'negative':
        ids[0] = -1
    elif bad_ids == 'future':
        ids[-1] = state.length+1
    elif bad_ids == 'duplicate':
        ids[1] = ids[0]
    else:
        ids = simulated.array(np.asarray(ids)[::-1].copy())
    with pytest.raises(ValueError, match='ascending causal IDs'):
        owner.attend(state, q, qg, k, v, ids)
    assert not simulated.calls and owner.valid_length == 0 and owner._pending is None


def test_capture_rejection_invalidates_without_recording_work(simulated):
    state, owner = simulated.create(5)
    owner.attend(state, *simulated.inputs(5))
    simulated.stream.capturing = True
    before = simulated.stream.synchronizations
    with pytest.raises(RuntimeError, match='capture'):
        owner.attend(state, *simulated.inputs(5))
    assert owner.valid_length == 0 and owner._pending is None
    assert simulated.stream.synchronizations == before
    simulated.stream.capturing = False


@pytest.fixture
def gpu_state(monkeypatch):
    # Test collection and CPU runs must never initialize CUDA during the parent benchmark.
    if os.environ.get('MINI_LLM_SOURCE_CAPACITY_GPU') != '1' or BACKEND_NAME != 'cupy':
        pytest.skip('GPU validation requires explicit MINI_LLM_SOURCE_CAPACITY_GPU=1 permission')
    import test_source_qsa_decode as base
    if xp.cuda.runtime.is_hip:
        pytest.skip('CUDA source kernels required')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_ATTN', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_SELECT', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    a = base.attention(xp)
    owners = []
    original_pool = xp.cuda.MemoryPool

    class MeasuredPool:
        def __init__(self):
            self.pool = original_pool()
            self.peak_reserved_bytes = 0

        def __getattr__(self, name):
            return getattr(self.pool, name)

        def malloc(self, *args, **kwargs):
            result = self.pool.malloc(*args, **kwargs)
            self.peak_reserved_bytes = max(self.peak_reserved_bytes, self.pool.total_bytes())
            return result

    monkeypatch.setattr(xp.cuda, 'MemoryPool', MeasuredPool)

    def create(length, mode):
        monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', mode)
        state = a.create_state(262144)
        # Touch only populated rows. These tests do not claim 262K prefill.
        state.keys[:length] = .1
        state.values[:length] = .2
        state.length = length
        from mini_llm.external.qwen4exp_hoststate import GPUKVCache
        state.gpu_kv = GPUKVCache(10922, (2, 256))
        owner = source.bind(a, state)
        owners.append((owner, length, mode))
        return state, owner, base
    yield create
    for owner, length, mode in owners:
        pool = owner._pool
        stats = owner.statistics()
        peak = pool.peak_reserved_bytes
        owner.close()
        print(f'capacity GPU memory: mode={mode} initial_populated={length} '
              f'logical={stats["logical_capacity"]} '
              f'physical_ceiling={stats["physical_capacity_rows"]} '
              f'allocated_rows={stats["allocated_rows"]} '
              f'peak_private_reserved_bytes={peak} admitted_bytes={stats["admitted_bytes"]} '
              f'fallback_calls={stats["fallback_calls"]} '
              f'index_d2h_bytes={stats["index_d2h_bytes"]}')
        assert peak <= stats['admitted_bytes']
        assert pool.used_bytes() == pool.total_bytes() == 0


@pytest.mark.gpu
@pytest.mark.parametrize('mode', ['prompt', 'splitk'])
@pytest.mark.parametrize('length', [4096, 16384, 70003])
def test_gpu_262k_capacity_prefix_and_selected_page_kernel_parity(gpu_state, mode, length):
    state, owner, base = gpu_state(length, mode)
    q, qg, k, v = base.arrays()
    ids = base.ids_for(length+1)
    selected = asnumpy(ids)
    # Independent compact source pool, same selected rows/order and kernel.
    kh = np.zeros((len(selected), 2, 256), np.float32)
    vh = np.zeros_like(kh)
    old = selected < length
    kh[old], vh[old] = state.keys[selected[old]], state.values[selected[old]]
    kh[~old], vh[~old] = asnumpy(k), asnumpy(v)
    reference = native.allocate_cache((len(selected)+3)//4)
    native.kv_append(xp.asarray(kh), xp.asarray(vh), 0, reference)
    local_ids = xp.arange(len(selected), dtype=xp.int32)
    local_steps = xp.asarray(native.make_steps(len(selected)-1, 1))
    if mode == 'prompt':
        expected = native.prompt_attn_batch(q[None], reference, local_ids[None], local_steps)[0]
    else:
        expected = splitk.decode_attn(q, reference, local_ids, local_steps[0])
    from mini_llm.external.qwen4exp_hyperconnection import _sigmoid
    expected = expected*_sigmoid(qg[:, 256:])
    actual = owner.attend(state, q, qg, k, v, ids)
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
    assert owner.allocated_rows < owner.max_rows
    assert owner._pool.total_bytes() <= owner.budget_bytes
    assert owner.counters['fallback_calls'] == int(length > owner.physical_rows)
    assert owner.counters['index_d2h_bytes'] == (ids.nbytes if length > owner.physical_rows else 0)


@pytest.mark.gpu
@pytest.mark.parametrize('mode', ['prompt', 'splitk'])
def test_gpu_growth_fallback_mutation_rollback_and_nonfinite(gpu_state, mode):
    state, owner, base = gpu_state(4096, mode)
    q, qg, k, v = base.arrays()

    def check():
        ids = base.ids_for(state.length+1)
        selected = asnumpy(ids)
        kh = np.asarray(state.keys[selected]).copy()
        vh = np.asarray(state.values[selected]).copy()
        kh[-1], vh[-1] = asnumpy(k), asnumpy(v)
        expected = base.dense_oracle(q, qg, kh, vh, np.arange(len(selected)))
        got = owner.attend(state, q, qg, k, v, ids)
        np.testing.assert_allclose(asnumpy(got), expected, atol=3e-5, rtol=3e-4)
        assert owner._pool.total_bytes() <= owner.budget_bytes

    check()
    state.length = owner.allocated_rows
    check()
    assert owner.counters['growths'] == 2 and owner.counters['seeds'] == 2
    state.length = owner.physical_rows
    check()
    assert owner._mode == 'selected'
    state.values[0] = .8
    check()  # Same-length tracked mutation must replace the working-page image.
    state.values[0] = np.nan
    with pytest.raises(ValueError, match='canonical K/V must be finite'):
        owner.attend(state, q, qg, k, v, base.ids_for(state.length+1))
    assert owner.valid_length == 0 and owner._pending is None
    state.values[0] = .2
    state.length = 3
    owner.invalidate()
    check()
    assert owner._mode == 'prefix' and owner.valid_length == 3
    state.length = 0
    owner.invalidate()
    check()
    assert owner.valid_length == 0 and owner.counters['index_d2h_bytes'] > 0
