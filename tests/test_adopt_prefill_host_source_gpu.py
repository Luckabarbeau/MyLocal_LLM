"""Tiny frozen-resident/staging adoption regression, never a checkpoint run."""
from unittest.mock import Mock
import hashlib

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, xp
from mini_llm.ops.expert_residency import HeterogeneousExpertExecutor
from mini_llm.ops.resident_expert_source import ResidentPackedExpertSource
from test_adopt_prefill_host_source import bank, model_for
from test_0256_ggml_packed_cpu import selected_library
from test_0293_native_expert_staging import oracle

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='Actual CUDA handoff/staging')


@pytest.mark.parametrize('stage_limit', [0, 1])
def test_nonempty_placement_and_staging_alias_rebuild(selected_library, monkeypatch, stage_limit):
    for name, value in dict(MINI_LLM_NATIVE_MOE_HANDOFF='1', MINI_LLM_NATIVE_MOE_GRAPH='1',
            MINI_LLM_NATIVE_MOE_SERVICE='1', MINI_LLM_NATIVE_MOE_STAGE_LIMIT=str(stage_limit),
            MINI_LLM_NATIVE_MOE_STAGE_SOURCE='bounce', MINI_LLM_EXPERT_GPU_Q8='1',
            MINI_LLM_GGML_POOL_SCHEDULER='tasks').items():
        monkeypatch.setenv(name, value)
    weights = bank()
    resident_key = tuple(weights)[9]
    executor = HeterogeneousExpertExecutor(weights.__getitem__, model_id='share',
        d_model=256, d_ff=256, compute_dtype='float32', cpu_workers=4,
        cpu_packed_backend='ggml_pool', device_expert_plan=True, promote_after=1,
        device_budget_bytes=sum(w.nbytes for w in weights[resident_key]))
    x = xp.asarray(np.random.default_rng(903).normal(0, .1, (1, 256)).astype(np.float32))
    routes = np.linspace(.01, .1, 10, dtype=np.float32)
    ids = list(range(10))
    droutes, dids = xp.asarray(routes), xp.asarray(ids, dtype=xp.int64)
    model = source = None
    try:
        executor._prepare(0, 9, x)
        executor.cache.set_admission_budget(0)
        assert set(executor.cache.resident) == {resident_key}
        before = executor.try_forward_device_plan(0, x, droutes, dids, 10).get()
        np.testing.assert_array_equal(before, oracle(executor, x, ids, routes, stage_limit))
        old_plan = executor._device_expert_plans[0]
        old_handoff = old_plan.native_handoff
        old_stage = old_handoff.stage
        service = executor._ggml_row_pool._native_service
        source = ResidentPackedExpertSource(weights.__getitem__, tuple(weights)[:6],
            budget_bytes=1024**2, reserve_bytes=0, pin=True)
        assert source.pin_error is None and source.pinned_bytes == source.nbytes
        model, pipeline = model_for(executor, source)
        close = Mock(wraps=source.close)
        monkeypatch.setattr(source, 'close', close)
        resident_handle = executor.cache.resident[resident_key][0]
        fingerprint = old_plan.fingerprint
        registration = tuple(source.registered)
        model.adopt_prefill_host_source()
        assert old_handoff.handle is None and not service.clients
        if old_stage is not None:
            assert old_stage.handle is None
        assert executor.cache.resident[resident_key][0] is resident_handle
        assert executor.cache._admission_limit == 0
        assert tuple(source.registered) == registration
        after = executor.try_forward_device_plan(0, x, droutes, dids, 10).get()
        plan = executor._device_expert_plans[0]
        assert plan is not old_plan and plan.fingerprint == fingerprint
        assert plan.resident[9] is resident_handle and plan.k == 10
        assert plan.native_handoff.service is service and len(service.clients) == 1
        assert plan.native_handoff.resident_host_registered == 6
        np.testing.assert_array_equal(after, before)
        assert hashlib.sha256(after.tobytes()).digest() == hashlib.sha256(before.tobytes()).digest()
        if stage_limit:
            stage = plan.native_handoff.stage
            assert stage is not old_stage
            assert np.all(stage.aliases[:6] != 0) and not np.any(stage.aliases[6:])
            assert stage.arena is old_stage.arena
        # Prefill resolves the adopted source and its registered DMA attestation
        # through the same executor path, with no pipeline-owned copy remaining.
        assert pipeline._prefill_source is None
        for key in source.bundles:
            assert executor.cpu_source_weights(key) is source.weights(key)
            assert source.dma_pointer(key)
        model.close()
        model.close()
        assert close.call_count == 1 and source.closed
        assert service.handle is None and service.stage_arena is None
    finally:
        if model is not None:
            model.close()
        else:
            executor.close()
            if source is not None:
                source.close()
