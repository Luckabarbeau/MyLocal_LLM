"""Bounded ownership/retirement tests; no checkpoint or full-model workloads."""
from concurrent.futures import Future
import hashlib
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, xp, asnumpy
from mini_llm.external import qwen4exp_model as model_module
from mini_llm.external.qwen4exp_model import Qwen4ExpGGUFModel
from mini_llm.ops.expert_residency import ExpertKey, HeterogeneousExpertExecutor
from mini_llm.ops.native_prefill_pipeline import NativePrefillPipeline
from mini_llm.ops.resident_expert_source import ResidentPackedExpertSource
from test_0256_ggml_packed_cpu import packed, selected_library


def bank():
    return {ExpertKey('share', 0, i): tuple(packed(fmt, 256, 256, 901+i*3+p)
            for p, fmt in enumerate(('IQ2_S', 'IQ2_S', 'IQ4_NL'))) for i in range(10)}


def model_for(executor, source, layers=1):
    blocks = [NS(moe=NS(experts=NS(expert_executor=executor, layer_id=i,
                                  n_experts=10)), ple=None) for i in range(layers)]
    model = Qwen4ExpGGUFModel.from_components(width=256, vocab=32, blocks=blocks,
        final_hc=None, embedding=None, output=None, max_length=32)
    model.expert_executor, model._owns_executor = executor, True
    model.plan = dict(host_expert_bytes=source.nbytes)
    pipeline = NativePrefillPipeline()
    pipeline._model = model
    pipeline._prefill_source, pipeline._prefill_executor = source, executor
    pipeline._metadata_cache = object()
    model._native_prefill_pipeline = pipeline
    return model, pipeline


@pytest.fixture
def setup_source():
    weights = bank()
    executor = HeterogeneousExpertExecutor(weights.__getitem__, model_id='share',
        d_model=256, d_ff=256, compute_dtype='float32')
    executor.cache.set_admission_budget(0)
    source = ResidentPackedExpertSource(weights.__getitem__, tuple(weights)[:5],
        budget_bytes=1024**2, reserve_bytes=0)
    model, pipeline = model_for(executor, source, layers=3)
    yield model, pipeline, executor, source, weights
    # Ordering mocks deliberately do not implement the native pool destructor.
    executor._device_expert_plans.clear()
    executor._ggml_row_pool = None
    pipeline.close()
    executor.close()


def install_borrowers(monkeypatch, setup_source, fail=None):
    model, pipeline, executor, source, _ = setup_source
    from mini_llm.external import qwen4exp_pre_moe_graph
    events = []

    def close(name):
        def run():
            assert pipeline._prefill_source is source and executor._resident_source is None
            events.append(name)
            if fail == name:
                raise RuntimeError('injected '+name)
        return Mock(side_effect=run)

    def member(layer):
        return NS(complete_block=True, plan=NS(layer=layer), attention_hc=object(),
            mixer=object(), ffn_hc=object(), router=object(), bind_state=True,
            close=close('member'+str(layer)))

    a, b = member(0), member(1)
    chain = NS(complete_block=True, members=(a, b), close=close('chain'))
    qsa = NS(close=close('qsa'))
    model._token_graph = NS(close=close('token'))
    model._pre_moe_segments = {0: chain, 1: b}
    model._qsa_block_segments = {2: qsa}
    monkeypatch.setattr(qwen4exp_pre_moe_graph, 'Qwen4ExpPreMoEGraph',
        lambda a, m, f, r: NS(attention_hc=a, mixer=m, ffn_hc=f, router=r))
    # Mock orchestration on CPU even during the CUDA test invocation.
    monkeypatch.setattr(model_module, 'BACKEND_NAME', 'numpy')
    executor._device_expert_plans = {i: NS(close=close('plan'+str(i))) for i in range(3)}
    executor._ggml_row_pool = NS(_pending=None, _native_service=None,
        clear_registrations=close('registry'))
    return events, a, b, chain


def test_borrowers_before_plans_before_registry_and_single_owner(monkeypatch, setup_source):
    model, pipeline, executor, source, weights = setup_source
    events, a, b, _ = install_borrowers(monkeypatch, setup_source)
    mapping, raw = source.mapping, source.raw
    fingerprint = (dict(executor.cache.resident), dict(executor.cache.counters))
    close = Mock(wraps=source.close)
    monkeypatch.setattr(source, 'close', close)
    result = model.adopt_prefill_host_source()
    assert events == ['token', 'chain', 'member0', 'member1', 'qsa',
                      'plan0', 'plan1', 'plan2', 'registry']
    assert a.close.call_count == b.close.call_count == 1
    assert model._pre_moe_segments[0].bind_state
    assert model._pre_moe_segments[1].bind_state
    assert model._token_graph is None and not model._qsa_block_segments
    assert not executor._device_expert_plans
    assert source.mapping is mapping and source.raw is raw
    assert executor._resident_source is source and pipeline._prefill_source is None
    assert pipeline._prefill_executor is None and pipeline._metadata_cache is None
    assert result['additional_weight_copy_bytes'] == 0
    assert result['scope'] == 'shared_prefill_decode'
    assert fingerprint == (dict(executor.cache.resident), dict(executor.cache.counters))
    for key in source.bundles:
        assert executor.cpu_source_weights(key) is source.weights(key)
    uncovered = tuple(weights)[-1]
    assert executor.cpu_source_weights(uncovered) == weights[uncovered]
    with pytest.raises(RuntimeError, match='owning pipeline'):
        model.adopt_prefill_host_source()
    assert model._call_lock.acquire(blocking=False)
    model._call_lock.release()
    pipeline.close()
    assert close.call_count == 0
    executor._ggml_row_pool = None
    executor.close()
    executor.close()
    assert close.call_count == 1 and source.closed


@pytest.mark.parametrize('failure', ['token', 'chain', 'member0', 'qsa', 'plan0', 'registry'])
def test_retirement_failure_never_transfers_or_resets_early(monkeypatch, setup_source, failure):
    model, pipeline, executor, source, _ = setup_source
    events, _, _, _ = install_borrowers(monkeypatch, setup_source, fail=failure)
    with pytest.raises(RuntimeError, match='injected '+failure):
        model.adopt_prefill_host_source()
    assert events[-1] == failure
    assert ('registry' in events) == (failure == 'registry')
    assert pipeline._prefill_source is source and executor._resident_source is None
    assert not source.closed
    with pytest.raises(RuntimeError, match='close and reload'):
        model._open()
    assert model._call_lock.acquire(blocking=False)
    model._call_lock.release()


@pytest.mark.parametrize('guard', ['lock', 'active', 'dispatch', 'future', 'batch',
                                  'unfrozen', 'budget', 'closed_source', 'foreign_key'])
def test_preflight_does_not_retire_or_poison(setup_source, guard):
    model, pipeline, executor, source, _ = setup_source
    plan = NS(close=Mock())
    executor._device_expert_plans = {0: plan}
    future = Future()
    if guard == 'lock': model._call_lock.acquire()
    elif guard == 'active': pipeline._active = True
    elif guard == 'dispatch': executor._dispatch_depth = 1
    elif guard == 'future': executor._cpu_futures.add(future)
    elif guard == 'batch': executor._ggml_row_pool = NS(_pending=object())
    elif guard == 'unfrozen': executor.cache.set_admission_budget(1)
    elif guard == 'budget': model.plan['host_expert_bytes'] = 1
    elif guard == 'closed_source': source.close()
    elif guard == 'foreign_key': source.bundles[ExpertKey('foreign', 0, 0)] = next(iter(source.bundles.values()))
    try:
        with pytest.raises((RuntimeError, ValueError)):
            model.adopt_prefill_host_source()
        plan.close.assert_not_called()
        assert executor._resident_source is None
        assert not getattr(model, '_host_source_adoption_failed', False)
    finally:
        pipeline._active = False
        executor._dispatch_depth = 0
        if guard == 'lock': model._call_lock.release()
        future.set_result(None)


def test_capture_guard_before_retirement(monkeypatch, setup_source):
    model, _, executor, _, _ = setup_source
    plan = NS(close=Mock())
    executor._device_expert_plans = {0: plan}
    monkeypatch.setattr(model_module, 'BACKEND_NAME', 'cupy')
    monkeypatch.setattr(model_module, 'xp', NS(cuda=NS(
        get_current_stream=lambda: NS(is_capturing=lambda: True))))
    with pytest.raises(RuntimeError, match='capture'):
        model.adopt_prefill_host_source()
    plan.close.assert_not_called()
    assert not getattr(model, '_host_source_adoption_failed', False)


def test_executor_rejects_live_native_clients(setup_source):
    _, _, executor, source, _ = setup_source
    reset = Mock()
    executor._ggml_row_pool = NS(_pending=None, _native_service=NS(clients={1: object()}),
                                clear_registrations=reset)
    with pytest.raises(RuntimeError, match='native plans'):
        executor._adopt_resident_host_source(source)
    reset.assert_not_called()
    assert executor._resident_source is None


def test_native_row_pool_same_bytes_and_hash(selected_library, monkeypatch):
    weights = bank()
    executor = HeterogeneousExpertExecutor(weights.__getitem__, model_id='share',
        d_model=256, d_ff=256, compute_dtype='float32', cpu_workers=4,
        cpu_packed_backend='ggml_pool', device_expert_plan=BACKEND_NAME == 'cupy')
    monkeypatch.setenv('MINI_LLM_NATIVE_MOE_HANDOFF', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_MOE_GRAPH', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_MOE_SERVICE', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_MOE_STAGE_LIMIT', '0')
    monkeypatch.setenv('MINI_LLM_EXPERT_GPU_Q8', '0')
    executor.cache.set_admission_budget(0)
    x = np.random.default_rng(902).normal(0, .1, (1, 256)).astype(np.float32)
    routes = np.linspace(.01, .1, 10, dtype=np.float32)
    ids = xp.arange(10, dtype=xp.int64)
    device_x, device_routes = xp.asarray(x), xp.asarray(routes)

    def forward():
        if BACKEND_NAME == 'cupy':
            value = executor.try_forward_device_plan(0, device_x, device_routes, ids, 10)
            assert value is not None
            return asnumpy(value).copy()
        # Same native row pool/registered source contract without a CUDA handoff.
        pool = executor._ggml_row_pool
        indices = np.asarray([pool.register(k, executor.cpu_source_weights(k)) for k in weights], np.int32)
        out = np.empty((10, 256), np.float32)
        pool._submit_registered(x, indices, out).result()
        return np.sum(out * routes[:, None], axis=0, keepdims=True)

    model = pipeline = source = None
    try:
        before = forward()
        source = ResidentPackedExpertSource(weights.__getitem__, tuple(weights)[:6],
            budget_bytes=1024**2, reserve_bytes=0, pin=BACKEND_NAME == 'cupy')
        model, pipeline = model_for(executor, source)
        pointer, pinned = source.raw.ctypes.data, tuple(source.registered)
        close = Mock(wraps=source.close)
        monkeypatch.setattr(source, 'close', close)
        def placement():
            cache = executor.cache
            return (tuple((k, id(v[0]), v[1]) for k, v in cache.resident.items()),
                    cache.counters['promotions'], cache.counters['evictions'],
                    cache.device_budget_bytes, cache._admission_limit)
        snapshot = placement()
        # Any attempt to allocate another source during adoption fails the test.
        from mini_llm.ops import resident_expert_source as module
        monkeypatch.setattr(module.ResidentPackedExpertSource, '__init__',
                            lambda *a, **k: pytest.fail('Adoption copied weights'))
        model.adopt_prefill_host_source()
        assert snapshot == placement()
        assert source.raw.ctypes.data == pointer and tuple(source.registered) == pinned
        after = forward()
        np.testing.assert_array_equal(after, before)
        assert hashlib.sha256(after.tobytes()).digest() == hashlib.sha256(before.tobytes()).digest()
        for key in weights:
            registered = executor._ggml_row_pool._registered[key][1]
            expected = source.weights(key) if key in source.bundles else weights[key]
            assert all(a is b for a, b in zip(registered, expected))
        if BACKEND_NAME == 'cupy':
            handoff = executor._device_expert_plans[0].native_handoff
            assert handoff.resident_host_registered == 6
        pipeline.close()
        assert close.call_count == 0 and not source.closed
        with pytest.raises(RuntimeError, match='owning pipeline'):
            model.adopt_prefill_host_source()
        model.close()
        model.close()
        assert close.call_count == 1 and source.closed
    finally:
        if model is not None:
            model.close()
        else:
            executor.close()
            if source is not None:
                source.close()
