"""Bounded cross-pool regression using real CuPy allocations, not model runs."""
from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.external import qwen4exp_hoststate as hs


pytestmark = pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='Requires real CuPy pools')


@pytest.mark.parametrize('mode', ['initial', 'd2d', 'host_bounce'])
def test_unused_default_blocks_released_before_private_growth(monkeypatch, mode):
    # Isolate the default-pool role so this test never trims another test's pool.
    default = xp.cuda.MemoryPool()
    private = None
    budget = None
    denied = []
    allocations = []

    def bounded_alloc(size):
        # CuPy includes the pending request in total_bytes before this callback.
        # A shared upstream bound models device pressure without exhausting VRAM.
        reserved = default.total_bytes() + private.total_bytes()
        if budget is not None and reserved > budget:
            denied.append((reserved, size, budget))
            raise MemoryError('bounded cross-pool allocation')
        allocations.append((size, default.free_bytes()))
        return xp.cuda.MemoryPointer(xp.cuda.Memory(size), 0)

    private = xp.cuda.MemoryPool(bounded_alloc)
    monkeypatch.setattr(xp, 'get_default_memory_pool', lambda: default)
    monkeypatch.setattr(xp.cuda, 'MemoryPool', lambda: private)
    cache = hs.GPUKVCache(600 if mode == 'host_bounce' else 1024, (2, 256))
    canonical = np.arange(600 * 2 * 256, dtype=np.float32).reshape(600, 2, 256)
    state = SimpleNamespace(length=3, keys=canonical.copy(), values=-canonical.copy())
    stream = xp.cuda.Stream(non_blocking=True)
    try:
        with stream, xp.cuda.using_allocator(default.malloc):
            live = xp.full(65536, 17, xp.float32)
            pointer = live.data.ptr
            if mode != 'initial':
                cache.prepare(state, 3)
            before = cache.statistics()
            old_rows = before['allocated_rows']
            end = 3 if mode == 'initial' else 257
            new_rows = 256 if mode == 'initial' else 512
            pair_bytes = 2 * cache._row_bytes
            peak = (new_rows + (old_rows if mode == 'd2d' else 0)) * pair_bytes
            budget = default.used_bytes() + peak

            temporary = xp.empty(8 * 1024**2, xp.uint8)
            stream.synchronize()
            del temporary
            retained = default.free_bytes()
            assert retained >= 8 * 1024**2
            # Control: a private allocator cannot reclaim the other pool's cache.
            with pytest.raises(MemoryError, match='bounded cross-pool'):
                private.malloc(new_rows * cache._row_bytes)
            assert len(denied) == 1
            allocations.clear()

            state.length = end
            cache.prepare(state, end)
            after = cache.statistics()
            assert len(denied) == 1  # No allocation failure/retry during growth.
            assert allocations and all(free == 0 for _, free in allocations)
            assert default.free_bytes() == 0
            assert default.used_bytes() == live.nbytes
            assert default.total_bytes() == live.nbytes
            assert live.data.ptr == pointer
            np.testing.assert_array_equal(asnumpy(live), np.full(65536, 17, np.float32))
            np.testing.assert_array_equal(asnumpy(cache.keys[:end]), state.keys[:end])
            np.testing.assert_array_equal(asnumpy(cache.values[:end]), state.values[:end])
            np.testing.assert_array_equal(state.keys, canonical)
            np.testing.assert_array_equal(state.values, -canonical)
            assert cache.max_rows == (600 if mode == 'host_bounce' else 1024)
            assert after['allocated_rows'] == new_rows
            assert after['allocated_bytes'] == new_rows * pair_bytes
            assert after['allocator_reserved_bytes'] == new_rows * pair_bytes
            assert after['valid_length'] == end
            assert after['growths'] - before['growths'] == 1
            bounce = 3 * pair_bytes if mode == 'host_bounce' else 0
            copied = 3 * pair_bytes if mode == 'd2d' else 0
            assert after['h2d_bytes'] - before['h2d_bytes'] == (end - before['valid_length']) * pair_bytes + bounce
            assert after['d2h_bytes'] - before['d2h_bytes'] == bounce
            assert after['d2d_bytes'] - before['d2d_bytes'] == copied
            assert after['growth_d2d_bytes'] - before['growth_d2d_bytes'] == copied
            assert after['synchronizations'] - before['synchronizations'] == (4 if bounce else 2)
            for name in ('index_h2d_bytes', 'index_d2h_bytes', 'hit_rows', 'miss_rows', 'invalidations'):
                assert after[name] == before[name]

            # A capacity hit must neither allocate nor trim the default pool.
            temporary = xp.empty(1024, xp.uint8)
            del temporary
            retained = default.free_bytes()
            allocation_count = len(allocations)
            cache._grow(new_rows)
            cache.prepare(state, end)
            assert default.free_bytes() == retained > 0
            assert len(allocations) == allocation_count
            assert cache.statistics() == after
            del live
        stream.synchronize()
    finally:
        cache.close()
        default.free_all_blocks()
    assert private.total_bytes() == 0
