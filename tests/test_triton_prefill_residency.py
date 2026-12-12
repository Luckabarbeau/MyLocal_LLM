"""CUDA resident-byte reuse under the declared Triton arithmetic policies."""
from collections import Counter
import weakref

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='CuPy required')


@pytest.fixture
def layer(monkeypatch):
    from mini_llm.ops.expert_residency import AdaptiveExpertCache, HeterogeneousExpertExecutor
    from test_qwen4exp_chunked_prefill import gpu_packed
    from types import SimpleNamespace
    monkeypatch.setenv('MINI_LLM_TRITON_WAVE', '2')
    monkeypatch.setenv('MINI_LLM_TRITON_THREADS', '2')
    monkeypatch.setenv('MINI_LLM_TRITON_BM', '16')
    monkeypatch.setenv('MINI_LLM_TRITON_REUSE_WORKERS', '0')
    sources = [(gpu_packed('IQ3_S', 640, 2560, 8100+e),
                gpu_packed('IQ3_S', 640, 2560, 8200+e),
                gpu_packed('IQ4_NL', 2560, 640, 8300+e)) for e in range(14)]
    executor = object.__new__(HeterogeneousExpertExecutor)
    executor.model_id = 'resident-prefill-test'
    executor.execution_mode = 'mixed'
    executor.routing_profiler = None
    executor._dispatch_depth = 0
    executor.cache = AdaptiveExpertCache(sum(w.nbytes for trio in sources for w in trio), promote_after=1)
    executor.cache.set_admission_budget(0)
    executor.counters = Counter()
    resolved = []
    def source(key):
        assert key not in executor.cache.resident, 'resident expert touched host source'
        resolved.append(key.expert_id)
        return sources[key.expert_id]
    executor.cpu_source_weights = source
    experts = SimpleNamespace(expert_executor=executor, layer_id=0, n_experts=14)
    rng = np.random.default_rng(991)
    ids = np.array([rng.choice(14, 10, replace=False) for _ in range(17)], np.int64)
    x = xp.asarray(rng.normal(0, .01, (1, 17, 2560)).astype(np.float32))
    routes = xp.asarray(rng.uniform(.01, .2, (1, 17, 10)).astype(np.float32))
    yield experts, x, routes, xp.asarray(ids[None]), sources, resolved
    xp.cuda.get_current_stream().synchronize()
    executor.cache.clear()


def install(experts, sources, count):
    from mini_llm.ops.expert_residency import ExpertKey
    from mini_llm.ops.quantized_linear import PackedExpertFFNInference, packed_to_device
    executor = experts.expert_executor
    executor.cache.set_admission_budget(None)
    for e in range(count):
        key = ExpertKey(executor.model_id, experts.layer_id, e)
        handle = PackedExpertFFNInference(*(packed_to_device(w) for w in sources[e]))
        assert executor.cache.request(key, sum(w.nbytes for w in sources[e]), lambda: handle) is handle
    executor.cache.set_admission_budget(0)


@pytest.mark.parametrize('policy', ['fp16', 'fused_fp16', 'native_int8'])
@pytest.mark.parametrize('resident_count', [0, 1, 5, 14])
def test_reuses_packed_bytes_without_host_transfer(layer, monkeypatch, policy, resident_count):
    from mini_llm.ops import triton_prefill_experts as module
    experts, x, routes, ids, sources, resolved = layer
    executor = experts.expert_executor
    monkeypatch.setenv('MINI_LLM_TRITON_ARITHMETIC', 'native_int8' if policy == 'native_int8' else 'fp16')
    monkeypatch.setenv('MINI_LLM_TRITON_FUSED_DEQUANT', str(int(policy == 'fused_fp16')))
    # Same policy, all streamed: exact oracle for the cache representation change.
    reference = asnumpy(module.try_triton_prefill_experts(experts, x, routes, ids))
    install(experts, sources, resident_count)
    before = dict(executor.cache.resident)
    executor.counters.clear()
    resolved.clear()
    rings, uploads = [], []
    original_init, original_upload = module._StageRing.__init__, module._StageRing.upload
    def init(ring, *args, **kwargs):
        original_init(ring, *args, **kwargs)
        rings.append(weakref.ref(ring))
    def upload(ring, slot):
        uploads.extend(stop-start for start, stop in ring.upload_ranges[slot])
        if resident_count:
            assert set(before) <= executor.cache._busy_keys()
            with pytest.raises(RuntimeError, match='protected or in-flight'):
                executor.cache.retain_only(())
        return original_upload(ring, slot)
    monkeypatch.setattr(module._StageRing, '__init__', init)
    monkeypatch.setattr(module._StageRing, 'upload', upload)
    for _ in range(2):
        result = asnumpy(module.try_triton_prefill_experts(experts, x, routes, ids))
        np.testing.assert_array_equal(result.view(np.uint32), reference.view(np.uint32))
    assert executor.cache.resident == before
    assert not executor.cache._protected and executor._dispatch_depth == 0
    assert not executor.cache._busy_keys()
    assert all(ref() is None for ref in rings)
    streamed = sum(w.nbytes for trio in sources[resident_count:] for w in trio)
    avoided = sum(w.nbytes for trio in sources[:resident_count] for w in trio)
    assert sum(uploads) == 2*streamed
    assert executor.counters['prefill_triton_streamed_bytes'] == 2*streamed
    assert executor.counters['prefill_triton_avoided_h2d_bytes'] == 2*avoided
    assert executor.counters['prefill_triton_avoided_weight_transfers'] == 2*resident_count*3
    assert executor.counters['prefill_triton_resident_experts'] == 2*resident_count
    assert executor.counters['prefill_triton_rows'] == 2*17*10
    assert resolved == list(range(resident_count, 14))*2


def test_coalesced_misses_exclude_resident_hole_on_nondefault_stream(layer, monkeypatch):
    from mini_llm.ops import triton_prefill_experts as module
    from mini_llm.ops.expert_residency import ExpertKey
    experts, x, routes, ids, sources, _ = layer
    monkeypatch.setenv('MINI_LLM_TRITON_ARITHMETIC', 'fp16')
    monkeypatch.setenv('MINI_LLM_TRITON_FUSED_DEQUANT', '0')
    monkeypatch.setenv('MINI_LLM_TRITON_WAVE', '8')
    expected = asnumpy(module.try_triton_prefill_experts(experts, x, routes, ids))
    install(experts, sources, 4)
    experts.expert_executor.cache.retain_only((ExpertKey(experts.expert_executor.model_id, 0, 3),))
    original = module._StageRing.upload
    observed = []
    def upload(ring, slot):
        observed.append(list(ring.upload_ranges[slot]))
        assert ring.device.nbytes == ring.host.nbytes == 3*8*sum(w.nbytes for w in sources[0])
        return original(ring, slot)
    monkeypatch.setattr(module._StageRing, 'upload', upload)
    ready = xp.cuda.get_current_stream().record()
    with xp.cuda.Stream(non_blocking=True) as stream:
        stream.wait_event(ready)
        actual = asnumpy(module.try_triton_prefill_experts(experts, x, routes, ids))
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    g, u, d = (w.nbytes for w in sources[0])
    assert observed == [[(0, 3*g), (4*g, 8*g+3*u),
                         (8*g+4*u, 8*g+8*u+3*d), (8*g+8*u+4*d, 8*(g+u+d))],
                        [(0, 6*g), (8*g, 8*g+6*u), (8*g+8*u, 8*g+8*u+6*d)]]


def test_sparse_mixed_wave_reduces_ring_capacity(layer, monkeypatch):
    from mini_llm.ops import triton_prefill_experts as module
    experts, x, routes, ids, sources, _ = layer
    monkeypatch.setenv('MINI_LLM_TRITON_ARITHMETIC', 'fp16')
    monkeypatch.setenv('MINI_LLM_TRITON_FUSED_DEQUANT', '0')
    monkeypatch.setenv('MINI_LLM_TRITON_WAVE', '4')
    ids = xp.asarray(np.tile(np.array([[[0, 3]]], np.int64), (1, 17, 1)))
    routes = xp.ascontiguousarray(routes[:, :, :2])
    expected = asnumpy(module.try_triton_prefill_experts(experts, x, routes, ids))
    install(experts, sources, 1)
    original = module._StageRing.upload
    def upload(ring, slot):
        assert ring.wave_experts == 2  # two active IDs, not four ID-space slots
        assert ring.total == 2*sum(w.nbytes for w in sources[0])
        return original(ring, slot)
    monkeypatch.setattr(module._StageRing, 'upload', upload)
    actual = asnumpy(module.try_triton_prefill_experts(experts, x, routes, ids))
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_slot_reuse_observes_new_cache_owner(layer, monkeypatch):
    from mini_llm.ops import triton_prefill_experts as module
    from mini_llm.ops.expert_residency import ExpertKey
    experts, x, routes, ids, sources, _ = layer
    monkeypatch.setenv('MINI_LLM_TRITON_ARITHMETIC', 'fp16')
    monkeypatch.setenv('MINI_LLM_TRITON_FUSED_DEQUANT', '0')
    executor = experts.expert_executor
    install(experts, sources, 1)
    key0 = ExpertKey(executor.model_id, 0, 0)
    handle, size = executor.cache.resident[key0]
    module.try_triton_prefill_experts(experts, x, routes, ids)
    assert executor.cache.retain_only(()) == 1
    # Reuse the same device allocations for a different key and different bytes.
    for device, host in zip((handle.gate, handle.up, handle.down), sources[13]):
        device.data.reshape(-1).set(host.data.reshape(-1))
    key13 = ExpertKey(executor.model_id, 0, 13)
    executor.cache.set_admission_budget(None)
    assert executor.cache.request(key13, size, lambda: handle) is handle
    executor.cache.set_admission_budget(0)
    actual = asnumpy(module.try_triton_prefill_experts(experts, x, routes, ids))
    executor.cache.retain_only(())
    expected = asnumpy(module.try_triton_prefill_experts(experts, x, routes, ids))
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_exception_drains_resources_and_unprotects_cache(layer, monkeypatch):
    from mini_llm.ops import triton_prefill_experts as module
    experts, x, routes, ids, sources, _ = layer
    monkeypatch.setenv('MINI_LLM_TRITON_ARITHMETIC', 'fp16')
    monkeypatch.setenv('MINI_LLM_TRITON_FUSED_DEQUANT', '0')
    install(experts, sources, 5)
    class FailedKernel:
        def warmup(self, *args, **kwargs):
            raise RuntimeError('injected after staging')
    monkeypatch.setattr(module, '_dequant_kernel', FailedKernel())
    with pytest.raises(RuntimeError, match='injected after staging'):
        module.try_triton_prefill_experts(experts, x, routes, ids)
    executor = experts.expert_executor
    assert executor._dispatch_depth == 0 and not executor.cache._protected
    assert not executor.cache._busy_keys()
    assert executor.cache.retain_only(()) == 5
