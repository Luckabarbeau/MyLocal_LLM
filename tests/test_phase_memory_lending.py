"""Bounded phase ownership tests; GPU cases use ten tiny packed experts only."""
import gc
import os
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, xp, asnumpy
from mini_llm.external import qwen4exp_model as model_module
from mini_llm.external.qwen4exp_model import Qwen4ExpGGUFModel, Qwen4ExpGenerationState
from mini_llm.ops.expert_residency import HeterogeneousExpertExecutor
from mini_llm.ops.native_prefill_pipeline import NativePrefillPipeline
from test_adopt_prefill_host_source import bank, model_for
from test_0256_ggml_packed_cpu import selected_library

UUID = 'GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d'


def test_workspace_release_keeps_source_and_invalidates_reallocation_keys():
    p = NativePrefillPipeline()
    source = NS(close=Mock())
    p._prefill_source = source
    p._device = np.empty(256, np.uint8)
    tables = NS(scratch=np.empty(10, np.uint8), slot=np.empty(4, np.int32), src=np.empty(4, np.int32))
    p._workspace = (tables, np.empty(32, np.uint8), np.empty(64, np.uint8), np.empty(128, np.uint8))
    p._buffers_key = p._workspace_key = (1, 2)
    p._metadata_cache = object()
    assert p.release_device_workspace() == 522
    assert p.resident_device_bytes == 0
    assert p._buffers_key is p._workspace_key is p._metadata_cache is None
    assert p._prefill_source is source and not p._closed
    source.close.assert_not_called()
    assert p.release_device_workspace() == 0
    p._active = True
    with pytest.raises(RuntimeError, match='inactive'):
        p.release_device_workspace()
    p._active = False
    p.close()
    source.close.assert_called_once()


@pytest.mark.parametrize('free,device_budget,expected', [
    (1024**3, 16*1024**3, 512*1024**2-512),
    (256*1024**2, 16*1024**3, 0),
    (4*1024**3, 13*1024**3, 512*1024**2-512),
])
def test_actual_free_and_approved_budget_cap_growth(monkeypatch, free, device_budget, expected):
    model = Qwen4ExpGGUFModel.from_components(width=1, vocab=1, blocks=[],
        final_hc=None, embedding=None, output=None, max_length=1)
    executor = NS(_decode_segment=None, cache=NS(device_budget_bytes=2*1024**3, _usage={}),
        resident_device_bytes=2*1024**3, model_id='phase', prepare_decode_growth=Mock(return_value=[]))
    growth = dict(added_expert_ids=[], copied_bytes=0, added_slot_bytes=0)
    executor.grow_decode_cache = Mock(return_value=growth)
    model.expert_executor = executor
    model.plan = dict(device_budget_bytes=device_budget)
    model._retire_expert_placement_consumers = Mock()
    model._phase_preflight = Mock(return_value=(executor, None))
    snapshot = dict(driver_free_bytes=free, driver_total_bytes=16*1024**3,
                    pool_used_bytes=1, pool_total_bytes=2)
    model._phase_memory_snapshot = lambda: dict(snapshot)
    pool = NS(free_all_blocks=Mock())
    monkeypatch.setattr(model_module, 'xp', NS(get_default_memory_pool=lambda: pool))
    result = model.enter_decode_phase(object(), observed_counts={})
    assert executor.grow_decode_cache.call_args.kwargs['extra_bytes'] == expected
    assert result['target_cache_bytes'] == 5*1024**3
    assert result['reserve_bytes'] == 512*1024**2
    assert not result['routing_change'] and 'not bitwise' in result['arithmetic_change']
    assert result['before'] == result['after_release'] == result['after']
    assert model._call_lock.acquire(False)
    model._call_lock.release()


def test_phase_lock_and_target_validation_before_retirement():
    model = Qwen4ExpGGUFModel.from_components(width=1, vocab=1, blocks=[],
        final_hc=None, embedding=None, output=None, max_length=1)
    model._phase_preflight = Mock()
    model._call_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match='race'):
            model.enter_decode_phase(object())
    finally:
        model._call_lock.release()
    with pytest.raises(ValueError):
        model.enter_decode_phase(object(), target_cache_bytes=-1)
    model._phase_preflight.assert_not_called()


@pytest.fixture
def gpu():
    if BACKEND_NAME != 'cupy' or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        pytest.skip('tiny CUDA tests require explicit GPU0 UUID and CuPy')
    assert xp.cuda.runtime.getDeviceCount() == 1
    yield xp
    xp.cuda.get_current_stream().synchronize()


def tiny_phase_model(monkeypatch, *, stage_limit=0, native=False):
    weights = bank()
    keys = tuple(weights)
    stride = (sum(w.nbytes for w in weights[keys[0]])+255)//256*256
    executor = HeterogeneousExpertExecutor(weights.__getitem__, model_id='share',
        d_model=256, d_ff=256, compute_dtype='float32', cpu_workers=4 if native else 1,
        cpu_packed_backend='ggml_pool' if native else 'reference', device_expert_plan=native,
        device_budget_bytes=stride, expert_slot_stride_bytes=stride,
        expert_slot_sizes=(stride,), promote_after=1)
    x = xp.asarray(np.random.default_rng(813).normal(0, .1, (1, 256)), xp.float32)
    executor._prepare(0, 9, x)
    xp.cuda.get_current_stream().synchronize()
    executor.cache.set_admission_budget(0)
    from mini_llm.ops.resident_expert_source import ResidentPackedExpertSource
    source = ResidentPackedExpertSource(weights.__getitem__, keys[:6],
        budget_bytes=1024**2, reserve_bytes=0, pin=native)
    model, pipeline = model_for(executor, source)
    # Real source-attention pool: phase cleanup must not reclaim this state owner.
    from test_source_qsa_chunk import attention
    from mini_llm.external.qwen4exp_hoststate import GPUKVCache
    from mini_llm.ops import source_qsa_decode
    a = attention(xp)
    qsa = a.create_state(8)
    qsa.gpu_kv = GPUKVCache(512, (2, 256))
    owner = source_qsa_decode.bind(a, qsa)
    rec = NS(conv=NS(history=xp.arange(32, dtype=xp.float32), length=0),
             delta=NS(memory=xp.arange(64, dtype=xp.float32), length=0))
    model.blocks = (NS(recurrent=True, moe=model.blocks[0].moe, ple=None),
        NS(recurrent=False, mixer=a, ple=None, moe=NS(experts=NS(
            expert_executor=executor, layer_id=1, n_experts=10))))
    state = Qwen4ExpGenerationState(model._owner, 8, {0: rec}, {1: qsa}, {}, 0)
    model._states.add(state)
    return model, pipeline, executor, source, weights, x, state, a, owner, stride


@pytest.mark.parametrize('stage_limit', [0, 1])
def test_gpu_phase_cycle_adoption_top10_and_attention_pool(gpu, selected_library, monkeypatch, stage_limit):
    from test_0293_native_expert_staging import oracle
    for name, value in dict(MINI_LLM_NATIVE_MOE_HANDOFF='1', MINI_LLM_NATIVE_MOE_GRAPH='1',
            MINI_LLM_NATIVE_MOE_SERVICE='1', MINI_LLM_NATIVE_MOE_STAGE_LIMIT=str(stage_limit),
            MINI_LLM_NATIVE_MOE_STAGE_SOURCE='bounce', MINI_LLM_EXPERT_GPU_Q8='1',
            MINI_LLM_GGML_POOL_SCHEDULER='tasks', MINI_LLM_QSA_DECODE_ATTN='source',
            MINI_LLM_QSA_DECODE_SELECT='source', MINI_LLM_QSA_FRONTEND_GRAPH='0').items():
        monkeypatch.setenv(name, value)
    model, pipeline, executor, source, weights, x, state, attention, pool, stride = tiny_phase_model(
        monkeypatch, stage_limit=stage_limit, native=True)
    keys = tuple(weights)
    routes = np.linspace(.01, .1, 10, dtype=np.float32)
    droutes, ids = xp.asarray(routes), xp.arange(10, dtype=xp.int64)
    original = dict(executor.cache.resident)
    base_arena = executor._slot_arena
    qsa = state.qsa[1]
    try:
        baseline = asnumpy(executor.try_forward_device_plan(0, x, droutes, ids, 10)).copy()
        model.adopt_prefill_host_source()
        assert executor._resident_source is source
        # Exercise a real prompt-device ring owner without a large prefill run.
        pipeline._parent = threading.get_ident()
        pipeline._cp, pipeline._compute = xp, xp.cuda.get_current_stream()
        pipeline._device = xp.empty(4096, xp.uint8)
        pipeline._buffers_key = (1, 2, 3)
        pipeline._workspace_key = (4, 5)
        pipeline._metadata_cache = object()
        attention.step(xp.zeros(16, xp.float32), qsa, position=0)
        state.length = state.recurrent[0].conv.length = state.recurrent[0].delta.length = qsa.length
        arrays = (qsa.keys, qsa.values, qsa.raw_index, qsa.pooled,
                  state.recurrent[0].conv.history, state.recurrent[0].delta.memory)
        saved = [asnumpy(v).copy() for v in arrays]
        cache_pool = qsa.gpu_kv
        assert cache_pool is pool
        counts = {keys[i]: 100-i for i in range(9)}
        for cycle in range(2):
            report = model.enter_decode_phase(state, target_cache_bytes=4*stride+512,
                observed_counts=counts)
            assert report['added_expert_ids'] == [[0, 0], [0, 1], [0, 2]]
            assert report['copied_bytes'] == 3*sum(w.nbytes for w in weights[keys[0]])
            assert report['new_cache_bytes'] == 4*stride
            assert report['after']['driver_free_bytes'] >= 512*1024**2
            assert executor.resident_device_bytes == 4*stride
            assert executor._slot_arena is base_arena and executor.cache._admission_limit == 0
            assert pipeline._device is None and pipeline._buffers_key is pipeline._workspace_key is None
            actual = asnumpy(executor.try_forward_device_plan(0, x, droutes, ids, 10)).copy()
            np.testing.assert_array_equal(actual, oracle(executor, x, list(range(10)), routes, stage_limit))
            assert executor._device_expert_plans[0].k == 10
            restored = model.enter_prefill_phase(state)
            assert restored['released_bytes']['decode_segment'] == 3*stride
            assert set(executor.cache.resident) == set(original)
            assert all(executor.cache.resident[k][0] is v[0] and executor.cache.resident[k][1] == v[1]
                       for k, v in original.items())
            assert executor.cache.device_budget_bytes == executor.resident_device_bytes == stride
            np.testing.assert_array_equal(asnumpy(executor.try_forward_device_plan(0, x, droutes, ids, 10)), baseline)
            assert qsa.gpu_kv is cache_pool and not source.closed
            for current, expected in zip(arrays, saved):
                np.testing.assert_array_equal(asnumpy(current), expected)
            assert state.length == qsa.length == 1
        # Attention can continue using the same source pool after both cycles.
        attention.step(xp.zeros(16, xp.float32), qsa, position=1)
        assert qsa.gpu_kv is cache_pool and qsa.length == 2
    finally:
        model.close()
        qsa.gpu_kv.close()
        executor.cache.clear()


def test_gpu_external_lease_blocks_release_and_retry_is_safe(gpu, monkeypatch):
    model, pipeline, executor, source, weights, x, state, attention, pool, stride = tiny_phase_model(monkeypatch)
    try:
        original = dict(executor.cache.resident)
        key = tuple(weights)[0]
        model.enter_decode_phase(state, target_cache_bytes=2*stride+512, observed_counts={key: 1})
        projection = executor.cache.resident[key][0].gate.data[:]
        with pytest.raises(RuntimeError, match='leases'):
            model.enter_prefill_phase(state)
        assert executor._decode_segment is not None
        assert executor._decode_segment['arena'].nbytes == stride
        assert set(executor.cache.resident) == set(original)
        model._open()
        del projection
        gc.collect()
        model.enter_prefill_phase(state)
        assert executor._decode_segment is None and executor.cache.device_budget_bytes == stride
    finally:
        model.close()
        state.qsa[1].gpu_kv.close()
        executor.cache.clear()


def test_gpu_released_pipeline_reallocates_and_replays_all_ten_routes(gpu, monkeypatch):
    from test_native_prefill_pipeline import model_fixture
    model, executor, raw = model_fixture(xp, E=10, layers=1, resident=(1, 4))
    pipeline = NativePrefillPipeline(stream_min=1, device_ring_bytes=1024**2, ring_slots=4)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    rng = np.random.default_rng(991)
    x = xp.asarray(rng.normal(0, .1, (2, 256)), xp.float32)
    ids = xp.asarray(np.tile(np.arange(10, dtype=np.int32), (2, 1)))
    routes = xp.asarray(rng.uniform(.01, .1, (2, 10)), xp.float32)
    try:
        pipeline.begin_chunk(model, 2, topk=10)
        before = asnumpy(pipeline.run(model.blocks[0].moe.experts, x, routes, ids)).copy()
        pipeline.end_chunk()
        assert pipeline._metadata_cache is not None
        released = pipeline.resident_device_bytes
        assert pipeline.release_device_workspace() == released and released > 0
        assert pipeline._metadata_cache is pipeline._buffers_key is pipeline._workspace_key is None
        pipeline.begin_chunk(model, 2, topk=10)
        after = asnumpy(pipeline.run(model.blocks[0].moe.experts, x, routes, ids)).copy()
        pipeline.end_chunk()
        assert pipeline._device is not None and pipeline._workspace is not None
        np.testing.assert_array_equal(after, before)
        assert not executor.protected
    finally:
        pipeline.close()


@pytest.mark.parametrize('guard', ['active', 'unfrozen', 'future', 'foreign', 'capture', 'lock'])
def test_gpu_phase_preflight_is_nondestructive(gpu, monkeypatch, guard):
    from concurrent.futures import Future
    model, pipeline, executor, source, weights, x, state, attention, pool, stride = tiny_phase_model(monkeypatch)
    before = dict(executor.cache.resident)
    retired = Mock(wraps=model._retire_expert_placement_consumers)
    monkeypatch.setattr(model, '_retire_expert_placement_consumers', retired)
    future = Future()
    counts = {next(iter(weights)): 1}
    if guard == 'active': pipeline._active = True
    elif guard == 'unfrozen': executor.cache.set_admission_budget(1)
    elif guard == 'future': executor._cpu_futures.add(future)
    elif guard == 'foreign':
        from mini_llm.ops.expert_residency import ExpertKey
        counts = {ExpertKey('share', 5, 0): 1}
    elif guard == 'capture':
        from mini_llm.ops import expert_residency as module
        monkeypatch.setattr(module.xp.cuda, 'get_current_stream', lambda: NS(is_capturing=lambda: True))
    elif guard == 'lock': model._call_lock.acquire()
    try:
        with pytest.raises((ValueError, RuntimeError)):
            model.enter_decode_phase(state, observed_counts=counts)
        retired.assert_not_called()
        assert executor._decode_segment is None and executor.cache.resident == before
        assert not source.closed
    finally:
        if guard == 'lock': model._call_lock.release()
        monkeypatch.undo()
        pipeline._active = False
        future.set_result(None)
        model.close()
        state.qsa[1].gpu_kv.close()
        executor.cache.clear()


def test_gpu_partial_copy_failure_keeps_complete_bundles_reversible(gpu, monkeypatch):
    from mini_llm.ops.packed_expert_slots import PackedExpertSlotArena
    model, pipeline, executor, source, weights, x, state, attention, pool, stride = tiny_phase_model(monkeypatch)
    materialize = PackedExpertSlotArena.materialize
    calls = []
    def fail_second(arena, bundle):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('injected copy failure')
        return materialize(arena, bundle)
    monkeypatch.setattr(PackedExpertSlotArena, 'materialize', fail_second)
    try:
        keys = tuple(weights)
        with pytest.raises(RuntimeError, match='injected copy'):
            model.enter_decode_phase(state, target_cache_bytes=3*stride+512,
                observed_counts={keys[0]: 2, keys[1]: 1})
        assert set(executor.cache.resident) == {keys[9], keys[0]}
        assert executor.cache._admission_limit == 0
        model.enter_prefill_phase(state)
        assert set(executor.cache.resident) == {keys[9]}
        assert executor.resident_device_bytes == stride
    finally:
        model.close()
        state.qsa[1].gpu_kv.close()
        executor.cache.clear()
