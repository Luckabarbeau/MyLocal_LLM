"""Real CuPy active-prefix cache tests; NumPy collects and skips, never mocks GPU."""
import gc
import json
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.external import qwen4exp_attention as qa
from mini_llm.external import qwen4exp_hoststate as hs
from mini_llm.external.qwen4exp_model import Qwen4ExpGenerationState
from mini_llm.external.qwen4exp_prefill import _qsa
from mini_llm.external.qwen4exp_prompt_checkpoint import PromptCheckpoint
from mini_llm.ops import qsa_sparse_prefill_gpu as sparse
from test_qsa_sparse_batched import _packed_attention, _seed_states, _assert_state_exact

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='Requires real CuPy execution')


def make_state(length=0, max_rows=600, total=900, shape=(2, 3)):
    rng = np.random.default_rng(381)
    keys = rng.normal(size=(total,) + shape).astype(np.float32)
    values = rng.normal(size=(total,) + shape).astype(np.float32)
    return SimpleNamespace(
        length=length, keys=keys, values=values,
        raw_index=np.zeros((total, 4), np.float32), pooled=None,
        staged_keys=xp.empty((total,) + shape, xp.float32),
        staged_values=xp.empty((total,) + shape, xp.float32),
        staged_prefix_length=17, gpu_kv=hs.GPUKVCache(max_rows, shape))


def assert_prefix(state, end):
    cache = state.gpu_kv
    assert cache.valid_length == end
    if end:
        np.testing.assert_array_equal(asnumpy(cache.keys[:end]), state.keys[:end])
        np.testing.assert_array_equal(asnumpy(cache.values[:end]), state.values[:end])
    assert cache.allocated_bytes <= 2 * cache.max_rows * cache._row_bytes
    assert cache.allocated_bytes == (0 if cache.keys is None else
                                   cache.keys.nbytes + cache.values.nbytes)
    json.dumps(cache.statistics())


def test_lazy_zero_and_nonempty_canonical_prepare():
    state = make_state(length=0)
    cache = state.gpu_kv
    assert cache.keys is cache.values is None
    assert cache.allocated_bytes == 0
    hs.gpu_kv_prepare(state, 0)
    assert_prefix(state, 0)
    assert cache.keys is None
    state.length = 700
    hs.gpu_kv_prepare(state, 3)
    assert cache.keys.shape == (256, 2, 3)
    assert cache.keys.dtype == cache.values.dtype == xp.float32
    assert_prefix(state, 3)
    hs.gpu_kv_prepare(state, 257)
    assert cache.keys.shape[0] == 512
    assert_prefix(state, 257)
    hs.gpu_kv_prepare(state, 900)
    assert cache.keys.shape[0] == 600
    assert_prefix(state, 600)
    # Tight replacement budgets bounce the old 3- and 257-row prefixes via
    # FP32 host storage instead of keeping old and new GPU arrays alive.
    assert cache.counters['h2d_bytes'] == (600 + 3 + 257) * 2 * cache._row_bytes
    assert cache.counters['d2h_bytes'] == (3 + 257) * 2 * cache._row_bytes
    before = cache.statistics()
    hs.gpu_kv_prepare(state, 700)
    assert cache.statistics() == before


def test_zero_limit_never_allocates_and_gathers_host_only():
    state = make_state(length=20, max_rows=0)
    hs.gpu_kv_prepare(state, 20)
    k = xp.ones((2, 3), xp.float32)
    hs.gpu_kv_commit(state, 0, k, k)
    assert state.gpu_kv.keys is None
    ids = xp.asarray([0, 3, 19], xp.int64)
    keys, values = hs.gather(state, ids)
    np.testing.assert_array_equal(asnumpy(keys), state.keys[[0, 3, 19]])
    np.testing.assert_array_equal(asnumpy(values), state.values[[0, 3, 19]])
    assert state.gpu_kv.counters['hit_rows'] == 0
    assert state.gpu_kv.counters['miss_rows'] == 3
    assert_prefix(state, 0)


def test_commit_single_multi_overlap_gap_and_cap():
    state = make_state(length=2, max_rows=5)
    cache = state.gpu_kv
    hs.gpu_kv_prepare(state, 2)
    k, v = xp.full((2, 3), 41, xp.float32), xp.full((2, 3), 42, xp.float32)
    hs.gpu_kv_commit(state, 3, k, v)  # never bless a gap
    assert cache.valid_length == 2
    hs.gpu_kv_commit(state, 2, k, v)
    assert cache.valid_length == 3
    np.testing.assert_array_equal(asnumpy(cache.keys[2]), asnumpy(k))
    k = xp.arange(24, dtype=xp.float32).reshape(4, 2, 3)
    v = k + 100
    hs.gpu_kv_commit(state, 1, k, v)
    assert cache.valid_length == 5
    np.testing.assert_array_equal(asnumpy(cache.keys[1:5]), asnumpy(k))
    np.testing.assert_array_equal(asnumpy(cache.values[1:5]), asnumpy(v))
    hs.gpu_kv_commit(state, 4, k, v)  # clip, do not evict prefix
    np.testing.assert_array_equal(asnumpy(cache.keys[4]), asnumpy(k[0]))
    before = cache.statistics()
    hs.gpu_kv_commit(state, 5, k, v)
    assert cache.statistics() == before
    with pytest.raises(ValueError, match='shape'):
        cache.commit(0, xp.zeros((3,), xp.float32), xp.zeros((3,), xp.float32))
    with pytest.raises(TypeError, match='float32'):
        cache.commit(0, k.astype(xp.float16), v.astype(xp.float16))


@pytest.mark.parametrize('host_indices', [False, True])
def test_gather_mixed_hits_tail_payload_and_staging(host_indices):
    state = make_state(length=20, max_rows=8)
    cache = state.gpu_kv
    hs.gpu_kv_prepare(state, 20)
    ids = np.array([0, 2, 7, 8, 19], np.int64)
    before = cache.statistics()
    keys, values = hs.gather(state, ids if host_indices else xp.asarray(ids))
    assert state.staged_prefix_length == 0
    np.testing.assert_array_equal(asnumpy(keys), state.keys[ids])
    np.testing.assert_array_equal(asnumpy(values), state.values[ids])
    after = cache.statistics()
    row_bytes = 2 * cache._row_bytes
    assert after['hit_rows'] - before['hit_rows'] == 3
    assert after['miss_rows'] - before['miss_rows'] == 2
    assert after['h2d_bytes'] - before['h2d_bytes'] == 2 * row_bytes
    assert after['d2d_bytes'] - before['d2d_bytes'] == 3 * row_bytes
    assert after['synchronizations'] > before['synchronizations']
    # Existing staged buffers, not a second persistent gather allocation.
    assert keys.data.ptr == state.staged_keys.data.ptr
    before = cache.statistics()
    keys, values = hs.gather(state, xp.asarray([1, 6], xp.int64))
    np.testing.assert_array_equal(asnumpy(keys), state.keys[[1, 6]])
    assert cache.statistics()['h2d_bytes'] == before['h2d_bytes']
    keys, values = hs.gather(state, xp.asarray([], xp.int64))
    assert keys.shape == values.shape == (0, 2, 3)
    # Preserve request order even when diagnostic IDs are not sorted.
    ids = np.array([19, 2, 8, 0, 2], np.int64)
    keys, values = hs.gather(state, xp.asarray(ids))
    np.testing.assert_array_equal(asnumpy(keys), state.keys[ids])
    np.testing.assert_array_equal(asnumpy(values), state.values[ids])


def test_explicit_rollback_invalidation_replaces_old_branch_without_reallocation():
    state = make_state(length=15, max_rows=20)
    hs.gpu_kv_prepare(state, 15)
    cache = state.gpu_kv
    pointers = (cache.keys.data.ptr, cache.values.data.ptr)
    allocated = cache.allocated_bytes
    state.length = 5
    state.keys[5:15] = -123
    state.values[5:15] = 456
    hs.gpu_kv_invalidate(state)
    assert cache.valid_length == 0 and cache.allocated_bytes == allocated
    state.length = 15  # restored/new branch can have the same length
    hs.gpu_kv_prepare(state, 15)
    assert_prefix(state, 15)
    assert pointers == (cache.keys.data.ptr, cache.values.data.ptr)
    # Same-length snapshot restoration also requires explicit invalidation.
    state.keys[:15] = 77
    hs.gpu_kv_invalidate(state)
    hs.gpu_kv_prepare(state, 15)
    assert_prefix(state, 15)


def test_host_commit_mirrors_and_absent_helpers_preserve_original_path():
    state = make_state(length=2)
    hs.gpu_kv_prepare(state, 2)
    k = xp.full((2, 3), 21, xp.float32)
    v = xp.full((2, 3), 22, xp.float32)
    raw = xp.arange(4, dtype=xp.float32)
    hs.commit(state, k, v, raw, None, 2, 0, cache_prefix=True)
    state.length = 3  # attention caller owns committed length
    assert_prefix(state, 3)
    assert state.staged_prefix_length == 3
    np.testing.assert_array_equal(state.raw_index[2], asnumpy(raw))
    for remove in (False, True):
        state.gpu_kv = None
        if remove:
            del state.gpu_kv
        hs.gpu_kv_prepare(state, 3)
        hs.gpu_kv_commit(state, 2, k, v)
        hs.gpu_kv_invalidate(state)
        keys, values = hs.gather(state, xp.asarray([0, 2], xp.int64))
        np.testing.assert_array_equal(asnumpy(keys), state.keys[[0, 2]])
        np.testing.assert_array_equal(asnumpy(values), state.values[[0, 2]])


def test_private_allocator_released_before_owner_destruction():
    for _ in range(3):
        cache = hs.GPUKVCache(8192, (2, 256))
        cache._grow(8192)
        pool = cache._pool
        assert pool.total_bytes() == 32 * 1024**2
        cache.close()
        assert pool.total_bytes() == 0
        assert cache.keys is cache.values is cache._pool is None
        assert cache.valid_length == 0
        cache.close()  # Explicit cleanup and the destructor are idempotent.

        cache._grow(8192)
        pool = cache._pool
        owner = weakref.ref(cache)
        del cache
        gc.collect()
        assert owner() is None
        assert pool.total_bytes() == 0


def test_repeated_growth_commit_cleanup_on_nondefault_streams():
    streams = [xp.cuda.Stream(non_blocking=True), xp.cuda.Stream(non_blocking=True)]
    for repeat in range(3):
        with streams[0]:
            state = make_state(length=3, max_rows=700)
            hs.gpu_kv_prepare(state, 3)
        for i, end in enumerate((255, 257, 513, 700)):
            with streams[i % 2]:
                # Public commit fences its inputs and old growth allocations.
                start = state.gpu_kv.valid_length
                k = xp.full((end-start, 2, 3), repeat + end, xp.float32)
                v = k + 1
                hs.gpu_kv_commit(state, start, k, v)
                state.keys[start:end] = asnumpy(k)
                state.values[start:end] = asnumpy(v)
                state.length = end
                del k, v
            with streams[(i+1) % 2]:
                keys, values = hs.gather(state, xp.asarray([0, start, end-1], xp.int64))
                np.testing.assert_array_equal(asnumpy(keys), state.keys[[0, start, end-1]])
                np.testing.assert_array_equal(asnumpy(values), state.values[[0, start, end-1]])
                assert_prefix(state, end)
        del keys, values, state
        gc.collect()
    for stream in streams:
        stream.synchronize()


@pytest.fixture
def integrated_cache(monkeypatch):
    if xp.cuda.runtime.is_hip:
        pytest.skip('Batched sparse execution requires CUDA, not HIP')
    for name, value in (
            ('MINI_LLM_QSA_WARP_DOTS', '1'),
            ('MINI_LLM_LINEAR_GPU_Q8', '1'),
            ('MINI_LLM_QSA_NATIVE_SELECT', '0'),
            ('MINI_LLM_QSA_FRONTEND_GRAPH', '0'),
            ('MINI_LLM_QSA_SPARSE_PREFILL', 'batched'),
            ('MINI_LLM_QSA_SPARSE_DECODE', '0'),
            ('MINI_LLM_QSA_KV_GPU_ACTIVE', '1')):
        monkeypatch.setenv(name, value)
    try:
        yield SimpleNamespace(weights=None)
    finally:
        sparse.clear_batched_attention_cache()


def _cache_pair(start, max_rows):
    attention = _packed_attention(256, 4, 'strata')
    reference, cached = _seed_states(attention, start, 5000)
    assert reference.gpu_kv is cached.gpu_kv is None
    cached.gpu_kv = hs.GPUKVCache(max_rows, (2, 256))
    assert cached.gpu_kv.statistics()['allocator_reserved_bytes'] == 0
    return attention, reference, cached


def _hidden_cache_rows(rows, seed=8120):
    return xp.asarray(np.random.default_rng(seed).normal(0, .1, (rows, 256)),
                      dtype=xp.float32)


def _assert_allocator_bound(cache):
    stats = cache.statistics()
    assert stats['row_shape'] == [2, 256]
    budget = 2 * cache.max_rows * 2 * 256 * np.dtype(np.float32).itemsize
    assert stats['allocated_bytes'] <= stats['allocator_reserved_bytes'] <= budget
    assert stats['allocator_reserved_bytes'] == cache._pool.total_bytes()
    json.dumps(stats)


def _with_selected_ids(monkeypatch, run):
    ids = []
    scalar_select, batch_select = qa.select_cells, sparse.select_batch

    def scalar(scores, width, policy='ggml_cpu'):
        result = scalar_select(scores, width, policy)
        ids.append(asnumpy(result).copy())
        return result

    def batched(scores, start, width, block_size, policy):
        result = batch_select(scores, start, width, block_size, policy)
        ids.extend(asnumpy(result).copy())
        return result

    with monkeypatch.context() as patch:
        patch.setattr(qa, 'select_cells', scalar)
        patch.setattr(sparse, 'select_batch', batched)
        output = asnumpy(run()).copy()
    return output, ids


def _assert_output_ids(actual, expected, rows):
    np.testing.assert_array_equal(actual[0], expected[0])
    assert len(actual[1]) == len(expected[1]) == rows
    for got, want in zip(actual[1], expected[1]):
        np.testing.assert_array_equal(got, want)


def _decode_cache_pair(monkeypatch, attention, reference, cached, row, mode):
    with monkeypatch.context() as patch:
        patch.setenv('MINI_LLM_QSA_SPARSE_DECODE', '0')
        expected = _with_selected_ids(
            patch, lambda: attention.step(row, reference, position=reference.length))
    with monkeypatch.context() as patch:
        patch.setenv('MINI_LLM_QSA_SPARSE_DECODE', mode)
        actual = _with_selected_ids(
            patch, lambda: attention.step(row, cached, position=cached.length))
    _assert_output_ids(actual, expected, 1)
    _assert_state_exact(reference, cached)
    assert_prefix(cached, min(cached.length, cached.gpu_kv.max_rows))
    _assert_allocator_bound(cached.gpu_kv)
    return actual[0]


def _prefill_cache_pair(monkeypatch, model, attention, reference, cached, hidden):
    outputs = []
    for chunk in (hidden[:4], hidden[4:9]):
        expected = _with_selected_ids(monkeypatch, lambda: xp.stack([
            attention.step(row, reference, position=reference.length) for row in chunk]))

        def no_fallback(*args, **kwargs):
            pytest.fail('cache integration must execute batched sparse prefill')

        with monkeypatch.context() as patch:
            patch.setattr(attention, 'forward', no_fallback)
            patch.setattr(sparse, 'selected_attention', no_fallback)
            actual = _with_selected_ids(
                patch, lambda: _qsa(model, 0, attention, chunk, cached))
        _assert_output_ids(actual, expected, len(chunk))
        _assert_state_exact(reference, cached)
        assert_prefix(cached, min(cached.length, cached.gpu_kv.max_rows))
        _assert_allocator_bound(cached.gpu_kv)
        outputs.append(actual[0])
    return np.concatenate(outputs)


@pytest.mark.parametrize('mode', ['0', 'batched'], ids=['legacy', 'batched'])
@pytest.mark.parametrize('max_rows', [5000, 1024], ids=['resident', 'partial'])
@pytest.mark.parametrize('start', [2051, 4096])
def test_integrated_sparse_decode_exact(monkeypatch, integrated_cache, mode, max_rows, start):
    attention, reference, cached = _cache_pair(start, max_rows)
    hs.gpu_kv_prepare(cached, start)
    before = cached.gpu_kv.statistics()
    calls = []
    batched_attention = sparse.selected_attention_batched

    def record_batched(*args, **kwargs):
        calls.append(True)
        return batched_attention(*args, **kwargs)

    monkeypatch.setattr(sparse, 'selected_attention_batched', record_batched)
    for row in _hidden_cache_rows(3):
        _decode_cache_pair(monkeypatch, attention, reference, cached, row, mode)
    assert len(calls) == (3 if mode == 'batched' else 0)
    after = cached.gpu_kv.statistics()
    assert after['hit_rows'] > before['hit_rows']
    if max_rows == 5000:
        assert after['miss_rows'] == before['miss_rows']
        assert after['h2d_bytes'] == before['h2d_bytes']
    else:
        assert after['miss_rows'] > before['miss_rows']
        assert after['h2d_bytes'] > before['h2d_bytes']


@pytest.mark.parametrize('max_rows', [5000, 1024], ids=['resident', 'partial'])
def test_integrated_batched_prefill_chunks_and_next_decode(
        monkeypatch, integrated_cache, max_rows):
    attention, reference, cached = _cache_pair(2051, max_rows)
    hidden = _hidden_cache_rows(10)
    _prefill_cache_pair(monkeypatch, integrated_cache, attention, reference, cached, hidden[:9])
    counters = attention.prefill_counters
    assert counters['qsa_prefill_sparse_batched_calls'] == 2
    assert counters['qsa_prefill_sparse_batched_rows'] == 9
    assert counters['qsa_prefill_reference_rows'] == 0
    _decode_cache_pair(monkeypatch, attention, reference, cached, hidden[9], 'batched')
    assert cached.length == reference.length == 2061


@pytest.mark.parametrize('max_rows', [5000, 1024], ids=['resident', 'partial'])
@pytest.mark.parametrize('transition', ['reset', 'checkpoint'])
def test_integrated_reset_and_checkpoint_invalidate_then_replay_exact(
        monkeypatch, integrated_cache, max_rows, transition):
    attention, reference, cached = _cache_pair(2051, max_rows)
    hidden = _hidden_cache_rows(22, seed=8121)
    if transition == 'checkpoint':
        prompt = _prefill_cache_pair(
            monkeypatch, integrated_cache, attention, reference, cached, hidden[:9])
        aggregate = Qwen4ExpGenerationState(
            object(), cached.max_length, {}, {0: cached}, {}, length=cached.length)
        tokens = list(range(aggregate.length))
        checkpoint = PromptCheckpoint.capture(aggregate, tokens, xp.asarray(prompt[-1]))
        assert checkpoint is not None
    # A different branch populates both the cache and canonical tail history.
    _qsa(integrated_cache, 0, attention, hidden[9:12], cached)
    assert cached.gpu_kv.valid_length > 0
    cache = cached.gpu_kv
    allocated = cache.allocated_bytes
    bindings = tuple(id(getattr(cached, name)) for name in ('keys', 'values', 'raw_index', 'pooled'))
    if transition == 'reset':
        attention.reset(cached)
        assert cached.length == 0 and cached.staged_prefix_length == 0
        assert cache.valid_length == 0
        for name in ('keys', 'values', 'raw_index', 'pooled'):
            array = getattr(cached, name)
            assert not asnumpy(array).any()
            # Restore only the canonical seed, never derived cache/staging data.
            array[:] = getattr(reference, name)
        cached.length = reference.length
    else:
        aggregate.length = cached.length
        restored = checkpoint.restore(
            aggregate, tokens + list(range(91000, 91009)), tokens + [90000, 90001, 90002])
        assert restored is not None
        np.testing.assert_array_equal(asnumpy(restored), prompt[-1])
        assert aggregate.length == cached.length == reference.length
        assert cached.staged_prefix_length == 0
    assert cached.gpu_kv is cache and cache.valid_length == 0
    assert cache.allocated_bytes == allocated
    assert bindings == tuple(id(getattr(cached, name))
                             for name in ('keys', 'values', 'raw_index', 'pooled'))
    # The first four replay rows overwrite all three discarded branch rows and
    # their pooled slot before comparing full-capacity canonical histories.
    _prefill_cache_pair(
        monkeypatch, integrated_cache, attention, reference, cached, hidden[12:21])
    _decode_cache_pair(monkeypatch, attention, reference, cached, hidden[21], 'batched')


def test_production_row_private_allocator_growth_and_cleanup(integrated_cache):
    pools = []
    streams = [xp.cuda.Stream(non_blocking=True), xp.cuda.Stream(non_blocking=True)]
    for repeat in range(2):
        with streams[0]:
            state = make_state(length=0, max_rows=5000, total=5000, shape=(2, 256))
        cache = state.gpu_kv
        cache_ref = weakref.ref(cache)
        assert cache.statistics()['allocator_reserved_bytes'] == 0
        for i, end in enumerate((1, 257, 1025, 2051, 4096, 5000)):
            with streams[i % 2]:
                state.length = end
                hs.gpu_kv_prepare(state, end)
                assert_prefix(state, end)
                _assert_allocator_bound(cache)
        pool = cache._pool
        assert all(pool is not previous for previous in pools)
        pools.append(pool)
        del cache, state
        gc.collect()
        assert cache_ref() is None
        assert pool.used_bytes() == 0
        # Explicitly release only this cache's pool, never the global allocator.
        pool.free_all_blocks()
        assert pool.total_bytes() == 0
    for stream in streams:
        stream.synchronize()


@pytest.mark.parametrize('mode', ['0', 'batched'], ids=['legacy', 'batched'])
def test_active_switch_bypasses_gather_but_keeps_commit_mirror(
        monkeypatch, integrated_cache, mode):
    attention, reference, cached = _cache_pair(2051, 5000)
    hs.gpu_kv_prepare(cached, cached.length)
    cache = cached.gpu_kv
    original_copy = hs._copy_rows
    row_payload = 2 * 2 * 256 * np.dtype(np.float32).itemsize
    for active, row in zip(('0', '1'), _hidden_cache_rows(2, seed=8122)):
        with monkeypatch.context() as patch:
            patch.setenv('MINI_LLM_QSA_SPARSE_DECODE', '0')
            expected = _with_selected_ids(
                patch, lambda: attention.step(row, reference, position=reference.length))
        host_payload = []

        def record_host_copy(source, target):
            host_payload.append(int(source.nbytes))
            return original_copy(source, target)

        before = cache.statistics()
        with monkeypatch.context() as patch:
            patch.setenv('MINI_LLM_QSA_KV_GPU_ACTIVE', active)
            patch.setenv('MINI_LLM_QSA_SPARSE_DECODE', mode)
            patch.setattr(hs, '_copy_rows', record_host_copy)
            actual = _with_selected_ids(
                patch, lambda: attention.step(row, cached, position=cached.length))
        _assert_output_ids(actual, expected, 1)
        _assert_state_exact(reference, cached)
        assert_prefix(cached, cached.length)
        _assert_allocator_bound(cache)
        after = cache.statistics()
        assert after['h2d_bytes'] == before['h2d_bytes']
        if active == '0':
            assert len(host_payload) == 2 and sum(host_payload) > 0
            assert after['hit_rows'] == before['hit_rows']
            assert after['miss_rows'] == before['miss_rows']
            assert after['d2d_bytes'] - before['d2d_bytes'] == row_payload
        else:
            assert host_payload == []
            assert after['hit_rows'] > before['hit_rows']
            assert after['miss_rows'] == before['miss_rows']
            assert after['d2d_bytes'] - before['d2d_bytes'] > row_payload
