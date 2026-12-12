"""Bounded mode/admission integration; no full model, benchmark or cross-mode bit parity."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.ops import source_qsa_decode as source
from mini_llm.ops import source_qsa_decode_kernel as splitk
from mini_llm.ops import native_qsa_prefill as native
from test_source_qsa_decode import states  # existing canonical-state fixture, no autouse GPU guard
import test_source_qsa_decode as base
import test_source_qsa_decode_validation as validation

UUID = 'GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d'


@pytest.mark.parametrize('mode', ['', '1', 'SPLITK', 'native'])
@pytest.mark.parametrize('enabled', ['0', 'source'])
def test_invalid_kernel_policy_precedes_device_and_state_access(monkeypatch, mode, enabled):
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', mode)
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_ATTN', enabled)
    with pytest.raises(ValueError, match='MINI_LLM_QSA_DECODE_KERNEL must be prompt or splitk'):
        source.policy(None)
    with pytest.raises(ValueError, match='MINI_LLM_QSA_DECODE_KERNEL'):
        source.bind(None, None)
    with pytest.raises(ValueError, match='MINI_LLM_QSA_DECODE_KERNEL'):
        source.SourceDecodeCache.required_bytes(16)
    with pytest.raises(ValueError, match='MINI_LLM_QSA_DECODE_KERNEL'):
        source.SourceDecodeCache(None, 1)


@pytest.mark.parametrize('capacity', [1, 4, 2051, 4096, 8192, 16384])
def test_default_formula_and_mode_specific_admission_cpu(monkeypatch, capacity):
    monkeypatch.delenv('MINI_LLM_QSA_DECODE_KERNEL', raising=False)
    pages = (capacity+3)//4
    legacy = pages*(4*2*(256*2+4*2*2)+4)+2*256*2*256*4+24*256*4+16
    assert source._kernel_mode() == 'prompt'
    assert source.SourceDecodeCache.required_bytes(capacity) == legacy
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_ATTN', '0')
    assert source.policy(None) is False
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', 'splitk')
    assert source.policy(None) is False
    assert source.SourceDecodeCache.required_bytes(capacity) == legacy+817600
    assert source.SourceDecodeCache.required_bytes(capacity, 'prompt') == legacy
    assert source.SourceDecodeCache.required_bytes(capacity, 'splitk') == legacy+splitk.scratch_floats()*4


@pytest.fixture
def gpu(monkeypatch):
    if BACKEND_NAME != 'cupy' or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        pytest.skip('requires CuPy and explicit RTX 5080 UUID')
    if xp.cuda.runtime.is_hip or xp.cuda.runtime.getDeviceCount() != 1:
        pytest.skip('requires one visible CUDA device')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_ATTN', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_SELECT', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', 'splitk')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    yield
    xp.cuda.get_current_stream().synchronize()


@pytest.mark.gpu
@pytest.mark.parametrize('mode', ['prompt', 'splitk'])
@pytest.mark.parametrize('start', [0, 2051, 4095, 8191, 16383])
def test_dispatch_oracle_repeat_and_private_scratch(gpu, monkeypatch, states, mode, start):
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', mode)
    a = base.attention(xp)
    state = states(a, max(17408, start+2), start)
    owner = source.bind(a, state)
    assert source.bind(a, state) is owner
    q, qg, k, v = base.arrays()
    ids = base.ids_for(start+1)
    expected = base.dense_oracle(q, qg,
        np.concatenate([state.keys[:start], asnumpy(k)[None]]),
        np.concatenate([state.values[:start], asnumpy(v)[None]]), asnumpy(ids))
    calls = []
    original = splitk.decode_attn if mode == 'splitk' else native.prompt_attn_batch
    def observe(query, cache, selected, step, **kwargs):
        assert cache is owner.cache and selected.data.ptr == ids.data.ptr
        if mode == 'splitk':
            assert query.shape == (24, 256) and step.shape == (4,)
            assert kwargs['scratch'] is owner._scratch
            assert kwargs['out'].data.ptr == owner._out.data.ptr
        calls.append(query.shape)
        return original(query, cache, selected, step, **kwargs)
    def forbidden(*args, **kwargs):
        pytest.fail('wrong kernel, gather or ID download in direct-pool integration')
    monkeypatch.setattr(splitk if mode == 'splitk' else native,
                        'decode_attn' if mode == 'splitk' else 'prompt_attn_batch', observe)
    monkeypatch.setattr(native if mode == 'splitk' else splitk,
                        'prompt_attn_batch' if mode == 'splitk' else 'decode_attn', forbidden)
    monkeypatch.setattr(base.hs, 'gather', forbidden)
    scratch_pointer = None if owner._scratch is None else owner._scratch.data.ptr
    reserved = owner._pool.total_bytes()
    with monkeypatch.context() as guard:
        guard.setattr(xp, 'asnumpy', forbidden)
        first = owner.attend(state, q, qg, k, v, ids)
        repeated = owner.attend(state, q, qg, k, v, ids)
    np.testing.assert_array_equal(asnumpy(first), asnumpy(repeated))
    np.testing.assert_allclose(asnumpy(first), expected, atol=3e-5, rtol=3e-4)
    assert first.dtype == xp.float32 and len(calls) == 2
    assert owner._pool.total_bytes() == reserved <= owner.budget_bytes
    assert owner._pool.get_limit() == owner.budget_bytes
    stats = owner.statistics()
    assert stats['kernel_mode'] == mode
    assert stats['source_pin'] == (splitk.SOURCE_PIN if mode == 'splitk' else native.PIN)
    assert stats['kv_source_pin'] == native.PIN
    assert stats['scratch_bytes'] == (817600 if mode == 'splitk' else 0)
    if mode == 'splitk':
        assert owner._scratch.data.ptr == scratch_pointer
        assert owner._scratch.device.id == xp.cuda.runtime.getDevice()
        assert 'splitk' in stats['precision']
    else:
        assert owner._scratch is None
        assert stats['precision'] == 'int8-kv-fp16-scales-fp32-attn-gate'
    assert owner.valid_length == start
    base.finish(state, k, v)
    assert owner.valid_length == start+1
    owner.close()
    assert owner._scratch is None and owner._pool is None and owner.allocated_bytes == 0


@pytest.mark.gpu
@pytest.mark.parametrize('initial,changed', [('prompt', 'splitk'), ('splitk', 'prompt')])
def test_mode_is_sampled_then_bind_rebuilds_without_changing_history(gpu, monkeypatch, states, initial, changed):
    a = base.attention(xp)
    state = states(a, 70, 5)
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', initial)
    old = source.bind(a, state)
    q, qg, k, v = base.arrays()
    first = old.attend(state, q, qg, k, v, base.ids_for(6))
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', changed)
    # Direct owner calls retain the sampled variant until the next bind.
    np.testing.assert_array_equal(asnumpy(old.attend(state, q, qg, k, v, base.ids_for(6))), asnumpy(first))
    before = [np.asarray(getattr(state, name)).copy() for name in ('keys', 'values')]
    replacement = source.bind(a, state)
    assert replacement is not old and replacement.kernel_mode == changed
    assert old._pool is None and old._scratch is None and old.allocated_bytes == 0
    assert (replacement._scratch is not None) == (changed == 'splitk')
    assert replacement.valid_length == 0 and replacement._pending is None
    assert source.bind(a, state) is replacement
    for name, value in zip(('keys', 'values'), before):
        np.testing.assert_array_equal(getattr(state, name), value)
    expected = base.dense_oracle(q, qg,
        np.concatenate([state.keys[:5], asnumpy(k)[None]]),
        np.concatenate([state.values[:5], asnumpy(v)[None]]), asnumpy(base.ids_for(6)))
    actual = replacement.attend(state, q, qg, k, v, base.ids_for(6))
    np.testing.assert_allclose(asnumpy(actual), expected, atol=3e-5, rtol=3e-4)


@pytest.mark.gpu
@pytest.mark.parametrize('kind', ['assignment', 'view', 'fill', 'ufunc', 'copyto', 'identity', 'rollback'])
def test_splitk_canonical_revision_reseeds(gpu, states, kind):
    base.test_same_length_mutation_or_rollback_reseeds(states, kind)


@pytest.mark.gpu
@pytest.mark.parametrize('start', [0, 2051, 4095, 16383])
def test_splitk_batched_validation_exact_within_variant(gpu, monkeypatch, states, start):
    validation.test_batched_validation_exact_continuation(monkeypatch, states, start)


@pytest.mark.gpu
@pytest.mark.parametrize('failure', ['output_exception', 'output_nan', 'input_nan', 'range'])
def test_splitk_step_failure_preserves_pending_and_commit_contract(gpu, monkeypatch, states, failure):
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE', '1')
    base.test_step_failure_invalidates_without_canonical_commit(monkeypatch, states, failure)


@pytest.mark.gpu
@pytest.mark.parametrize('batch', ['0', '1'])
def test_splitk_nonfinite_attention_cannot_be_hidden_by_projection(gpu, monkeypatch, states, batch):
    a = base.attention(xp)
    state = states(a, 16, 5)
    before = np.asarray(state.values).copy()
    def poison(q, cache, ids, step, *, scratch, out):
        out.fill(xp.nan)
        return out
    monkeypatch.setattr(splitk, 'decode_attn', poison)
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE', batch)
    a.projections['output'] = (lambda x: xp.zeros(16, xp.float32), 16)
    with pytest.raises(ValueError, match='finite'):
        a.step(xp.zeros(16, xp.float32), state, position=5)
    assert state.length == 5 and state.gpu_kv.valid_length == 0 and state.gpu_kv._pending is None
    np.testing.assert_array_equal(state.values, before)


@pytest.mark.gpu
def test_prompt_only_grant_rejects_splitk_before_retiring_owner(gpu, monkeypatch, states):
    a = base.attention(xp)
    state = states(a, 64)
    state.gpu_kv.close()
    rows = (source.SourceDecodeCache.required_bytes(64, 'prompt')+4095)//4096+1
    state.gpu_kv = base.hs.GPUKVCache(rows, (2, 256))
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', 'prompt')
    prompt = source.bind(a, state)
    assert prompt._scratch is None
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', 'splitk')
    # Changing admission flags cannot enlarge an already-admitted grant.
    monkeypatch.setenv('MINI_LLM_QSA_KV_GPU_MIB', '1024')
    with pytest.raises(MemoryError, match='exceeds admitted'):
        source.bind(a, state)
    assert state.gpu_kv is prompt and prompt.cache is not None and prompt._scratch is None
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL', 'prompt')
    assert source.bind(a, state) is prompt


@pytest.mark.gpu
def test_private_allocator_limit_enforces_rounded_reservation(gpu, monkeypatch, states):
    a = base.attention(xp)
    state = states(a, 1)
    state.gpu_kv.close()
    need = source.SourceDecodeCache.required_bytes(1, 'splitk')
    rows = (need+4095)//4096
    assert need <= rows*4096 < 1896960  # sum of the ten 512-byte-rounded pool allocations
    state.gpu_kv = base.hs.GPUKVCache(rows, (2, 256))
    pools = []
    original = xp.cuda.MemoryPool
    def record_pool():
        pool = original()
        pools.append(pool)
        return pool
    monkeypatch.setattr(xp.cuda, 'MemoryPool', record_pool)
    with pytest.raises(MemoryError):
        source.bind(a, state)
    assert isinstance(state.gpu_kv, base.hs.GPUKVCache)
    assert state.gpu_kv.allocated_bytes == 0
    # Rounded admission now rejects before creating a private pool, rather
    # than relying on the allocator to discover the same insufficient grant.
    assert source.SourceDecodeCache._allocation_bytes(1, 1, 'splitk') > rows*4096
    assert pools == []


@pytest.mark.gpu
def test_splitk_close_rebind_reset_and_default_restoration(gpu, monkeypatch, states):
    base.test_empty_fp32_prefill_view_and_closed_owner_rebind(states)
    base.test_admission_replaces_fp32_and_toggle_restores_default(monkeypatch, states)
