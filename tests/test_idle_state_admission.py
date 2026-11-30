"""Idle admission reclaims allocator cache, not live or private-pool storage."""
import gc
from types import SimpleNamespace as NS

import pytest

from mini_llm.backend import BACKEND_NAME, xp
from mini_llm.external import qwen4exp_model as runtime
from mini_llm.external import qwen4exp_weights as storage
from test_0229_resident_budget import capacity, built_model


def idle_pool(monkeypatch, model, memory, reclaimed):
    events = []

    def release():
        assert model._call_lock.locked()
        assert not model._states
        events.append('release')
        memory.free += reclaimed

    monkeypatch.setattr(runtime, 'xp', NS(float32=xp.float32,
        get_default_memory_pool=lambda: NS(free_all_blocks=release)))
    return events


def test_idle_cache_released_without_orphaned_graph(capacity, monkeypatch):
    weights, memory, budgets = capacity
    model = built_model(weights, budgets)
    remaining = model.plan['device_reserved_bytes'] - model.plan['device_static_bytes']
    memory.free = remaining - 100
    events = idle_pool(monkeypatch, model, memory, 100)
    # A read is nondestructive and still uses strict physical admission.
    with pytest.raises(MemoryError, match='free device memory'):
        model.memory_plan(1, 16)
    assert events == []
    state = model.create_generation_state(1, 16)
    assert state in model._states and events == ['release']
    assert not model._call_lock.locked()


def test_reclaim_does_not_bypass_physical_guard(capacity, monkeypatch):
    weights, memory, budgets = capacity
    model = built_model(weights, budgets)
    remaining = model.plan['device_reserved_bytes'] - model.plan['device_static_bytes']
    memory.free = remaining - 101
    events = idle_pool(monkeypatch, model, memory, 100)
    with pytest.raises(MemoryError, match=f'need {remaining}, free {remaining-1}'):
        model.create_generation_state(1, 16)
    assert events == ['release'] and not model._states
    assert not model._call_lock.locked()


def test_live_state_prevents_idle_cleanup_and_preserves_aggregate_guard(capacity, monkeypatch):
    weights, memory, budgets = capacity
    model = built_model(weights, budgets)
    first = model.create_generation_state(1, 1)
    graph = NS(bound_arrays=lambda: (),
               close=lambda: pytest.fail('live graph closed'))
    model._pre_moe_segments = {0: NS(graph=graph,
        graph_statistics=lambda: dict(pool_reserved_bytes=0))}
    events = idle_pool(monkeypatch, model, memory, 0)
    with pytest.raises(MemoryError, match='aggregate state reservation'):
        model.create_generation_state(1, 16)
    assert first in model._states and not events
    assert model._pre_moe_segments[0].graph is graph


@pytest.mark.parametrize('operation', ['plan', 'admit'])
def test_nonblocking_lock_rejects_concurrent_access(capacity, monkeypatch, operation):
    weights, memory, budgets = capacity
    model = built_model(weights, budgets)
    events = idle_pool(monkeypatch, model, memory, 0)
    model._call_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match='race|during forward'):
            if operation == 'plan':
                model.memory_plan(1, 16)
            else:
                model.create_generation_state(1, 16)
        assert not events and not model._states
    finally:
        model._call_lock.release()


def test_planning_and_allocation_hold_lock_until_registration(capacity, monkeypatch):
    weights, memory, budgets = capacity
    model = built_model(weights, budgets)
    idle_pool(monkeypatch, model, memory, 0)
    original = weights.memory_plan
    calls = []

    def plan(*args, **kwargs):
        assert model._call_lock.locked()
        with pytest.raises(RuntimeError, match='race'):
            model.memory_plan(1, 16)
        calls.append('plan')
        return original(*args, **kwargs)

    def allocate(length):
        assert model._call_lock.locked() and not model._states
        calls.append('allocate')

    monkeypatch.setattr(weights, 'memory_plan', plan)
    model.blocks[0].mixer.create_state = allocate
    state = model.create_generation_state(1, 16)
    assert state in model._states and calls == ['plan', 'allocate', 'allocate']
    assert not model._call_lock.locked()


def test_pipeline_payload_credit_is_not_activation_reservation(capacity, monkeypatch):
    weights, memory, budgets = capacity
    model = built_model(weights, budgets)
    model._native_prefill_pipeline = NS(resident_device_bytes=128)
    remaining = model.plan['device_reserved_bytes'] - model.plan['device_static_bytes'] - 128
    memory.free = remaining
    assert model.memory_plan(1, 16) == model.plan
    memory.free -= 1
    with pytest.raises(MemoryError, match=f'need {remaining}, free {remaining-1}'):
        model.memory_plan(1, 16)


@pytest.mark.gpu
@pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='Allocation-only CuPy repro')
def test_gpu_discarded_allocation_reclaims_driver_free_without_touching_private_pool(capacity, monkeypatch):
    weights, memory, budgets = capacity
    monkeypatch.setattr(runtime, 'xp', xp)
    monkeypatch.setattr(storage, 'xp', xp)
    pool = xp.get_default_memory_pool()
    pool.free_all_blocks()
    private = xp.cuda.MemoryPool()
    with xp.cuda.using_allocator(private.malloc):
        protected = xp.arange(1024, dtype=xp.float32)
    kept = xp.arange(1024, dtype=xp.float32)
    xp.cuda.get_current_stream().synchronize()
    before, total = xp.cuda.runtime.memGetInfo()
    if before < 256 * 1024**2:
        pytest.skip('Need 256 MiB free for bounded 64 MiB allocation repro')
    budgets.update(activation_bytes=int(before)-32*1024**2, device_budget_bytes=int(total))
    # No weight/model GPU execution: synthetic headers and create_state(None).
    model = built_model(weights, budgets)
    discarded = xp.empty(64*1024**2, xp.uint8)
    del discarded
    gc.collect()
    xp.cuda.get_current_stream().synchronize()
    cached = pool.free_bytes()
    assert cached >= 64*1024**2
    private_reserved = private.total_bytes()
    with pytest.raises(MemoryError, match='free device memory'):
        model.memory_plan(1, 16)
    free_before = int(xp.cuda.runtime.memGetInfo()[0])
    state = model.create_generation_state(1, 16)
    free_after = int(xp.cuda.runtime.memGetInfo()[0])
    assert state in model._states
    assert free_after > free_before + 32*1024**2
    assert private.total_bytes() == private_reserved
    xp.testing.assert_array_equal(protected, xp.arange(1024, dtype=xp.float32))
    xp.testing.assert_array_equal(kept, protected)
    print(dict(cached_bytes=cached, free_before=free_before, free_after=free_after,
               private_reserved_bytes=private_reserved))
