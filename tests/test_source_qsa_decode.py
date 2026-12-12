"""Focused synthetic GPU tests: pinned Q8 decode, ownership and canonical state."""
from dataclasses import replace
import os

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.external import qwen4exp_attention as qa, qwen4exp_hoststate as hs
from mini_llm.ops import native_qsa_prefill as native, source_qsa_decode as source
from test_source_qsa_chunk import attention, projected, run_projected
from test_native_qsa_prefill import quantize

UUID = 'GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d'
pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def cuda(monkeypatch):
    if BACKEND_NAME != 'cupy' or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        pytest.skip('requires CuPy and the explicitly selected RTX 5080')
    if xp.cuda.runtime.is_hip or xp.cuda.runtime.getDeviceCount() != 1:
        pytest.skip('requires a single visible CUDA device')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_ATTN', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_SELECT', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    yield
    xp.cuda.get_current_stream().synchronize()


@pytest.fixture
def states():
    owners = []
    def create(a, capacity, start=0, seed=731):
        state = a.create_state(capacity)
        state.gpu_kv = hs.GPUKVCache(10922, (2, 256))  # 512 MiB / 12 layers, FP32 grant
        owners.append(state)
        rng = np.random.default_rng(seed)
        for name in ('keys', 'values', 'raw_index'):
            getattr(state, name)[:start] = rng.normal(0, .15, getattr(state, name)[:start].shape).astype(np.float32)
        state.pooled[:start//4] = xp.asarray(rng.normal(0, .1, state.pooled[:start//4].shape), xp.float32)
        state.length = start
        return state
    yield create
    for state in owners:
        state.gpu_kv.close()


def arrays(seed=732):
    rng = np.random.default_rng(seed)
    return tuple(xp.asarray(rng.normal(0, .3, shape), xp.float32) for shape in
                 ((24, 256), (24, 512), (2, 256), (2, 256)))


def ids_for(n):
    # Last cell need not be selected: exercises direct addressing, not tail assumptions.
    return xp.asarray(np.linspace(0, n-1, min(n, 2051), dtype=np.int32))


def dequant(x):
    codes, scales = quantize(x)
    return (codes.reshape(*x.shape[:-1], 4, 64).astype(np.float32)
            * scales.astype(np.float32)[..., None]).reshape(x.shape)


def dense_oracle(q, qg, keys, values, ids):
    kh, vh = dequant(keys)[ids].astype(np.float64), dequant(values)[ids].astype(np.float64)
    qh, gh = asnumpy(q).astype(np.float64), asnumpy(qg[:, 256:]).astype(np.float64)
    output = np.empty((24, 256), np.float64)
    for h in range(24):
        logits = kh[:, h//12] @ qh[h]/16
        prob = np.exp(logits-logits.max())
        prob /= prob.sum()
        output[h] = (prob @ vh[:, h//12])/(1+np.exp(-gh[h]))
    return output


def finish(state, k, v):
    t = state.length
    hs.commit(state, k, v, xp.zeros(128, xp.float32), None, t, (t+1)//4)
    state.length = t+1


@pytest.mark.parametrize('start,capacity', [(0, 8), (3, 8), (2051, 2060),
    (4095, 4110), (8191, 8210), (16383, 16432), (16384, 17408)])
def test_direct_pool_quantized_oracle_reuse_and_bounds(monkeypatch, states, start, capacity):
    a = attention(xp)
    state = states(a, capacity, start)
    owner = source.bind(a, state)
    q, qg, k, v = arrays()
    selected = ids_for(start+1)
    ids_host = asnumpy(selected)
    keys = np.concatenate([np.asarray(state.keys[:start]), asnumpy(k)[None]])
    values = np.concatenate([np.asarray(state.values[:start]), asnumpy(v)[None]])
    expected = dense_oracle(q, qg, keys, values, ids_host)
    original = native.prompt_attn_batch
    calls = []
    def observe(query, cache, ids, steps, **kwargs):
        assert ids.data.ptr == selected.data.ptr
        calls.append(query.shape)
        return original(query, cache, ids, steps, **kwargs)
    monkeypatch.setattr(native, 'prompt_attn_batch', observe)
    def forbidden(*args, **kwargs):
        pytest.fail('direct-pool attention must not gather or download selection IDs')
    monkeypatch.setattr(hs, 'gather', forbidden)
    with monkeypatch.context() as guard:
        guard.setattr(xp, 'asnumpy', forbidden)
        actual = owner.attend(state, q, qg, k, v, selected)
    np.testing.assert_allclose(asnumpy(actual), expected, atol=3e-6, rtol=3e-5)
    assert actual.dtype == xp.float32 and calls == [(1, 24, 256)]
    assert owner.valid_length == start  # current Q8 row is speculative until host commit
    finish(state, k, v)
    assert owner.valid_length == start+1
    cache_identity = id(owner.cache)
    selected = ids_for(state.length+1)
    owner.attend(state, *arrays(734), selected)
    assert owner.counters['seeds'] == 1 and id(owner.cache) == cache_identity
    stats = owner.statistics()
    assert stats['allocator_reserved_bytes'] <= stats['admitted_bytes'] == 10922*4096
    assert stats['allocated_bytes'] <= stats['admitted_bytes']
    assert stats['index_d2h_bytes'] == 0 and stats['max_rows'] == capacity
    assert stats['source_pin'] == native.PIN


def test_exact_existing_source_binding_and_fp32_gate(states):
    a = attention(xp)
    state = states(a, 70, 65)
    owner = source.bind(a, state)
    q, qg, k, v = arrays()
    ids = ids_for(66)
    actual = owner.attend(state, q, qg, k, v, ids)
    reference = native.allocate_cache(18)
    native.kv_append(xp.asarray(state.keys[:65]), xp.asarray(state.values[:65]), 0, reference)
    native.kv_append(k[None], v[None], 65, reference)
    expected = native.prompt_attn_batch(q[None], reference, ids[None], xp.asarray(native.make_steps(65, 1)))[0]
    from mini_llm.external.qwen4exp_hyperconnection import _sigmoid
    expected *= _sigmoid(qg[:, 256:])
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
    assert bool(xp.any(actual != actual.astype(xp.float16).astype(xp.float32)))


@pytest.mark.parametrize('kind', ['assignment', 'view', 'fill', 'ufunc', 'copyto', 'identity', 'rollback'])
def test_same_length_mutation_or_rollback_reseeds(states, kind):
    a = attention(xp)
    state = states(a, 20, 5)
    owner = source.bind(a, state)
    q, qg, k, v = arrays()
    owner.attend(state, q, qg, k, v, ids_for(6))
    finish(state, k, v)
    if kind == 'assignment':
        state.values[:3] = 2
    elif kind == 'view':
        state.values[:3][..., :128] = 2
    elif kind == 'fill':
        state.values[:3].fill(2)
    elif kind == 'ufunc':
        np.add(state.values[:3], 2, out=state.values[:3])
    elif kind == 'copyto':
        np.copyto(state.values[:3], np.full((3, 2, 256), 2, np.float32))
    elif kind == 'identity':
        state.values = np.full(state.values.shape, 2, np.float32)
    else:
        state.length = 3
        hs.gpu_kv_invalidate(state)
        state.values[:3] = 2
    n = state.length+1
    want = dense_oracle(q, qg, np.concatenate([state.keys[:state.length], asnumpy(k)[None]]),
                       np.concatenate([state.values[:state.length], asnumpy(v)[None]]), asnumpy(ids_for(n)))
    got = owner.attend(state, q, qg, k, v, ids_for(n))
    np.testing.assert_allclose(asnumpy(got), want, atol=3e-6, rtol=3e-5)
    assert owner.counters['seeds'] == 2


@pytest.mark.parametrize('start', [0, 2051, 4095, 16383])
def test_step_continuation_canonical_and_no_gather(monkeypatch, states, start):
    a = attention(xp)
    state = states(a, max(16432, start+4), start)
    def forbidden(*args, **kwargs):
        pytest.fail('source decode must not call host gather or reference attention')
    monkeypatch.setattr(hs, 'gather', forbidden)
    monkeypatch.setattr(qa, 'sparse_attention_context', forbidden)
    rows = xp.asarray(np.random.default_rng(733).normal(0, .1, (4, 16)), xp.float32)
    original = native.kv_append
    appends = []
    def observe(k, v, pos, cache, **kwargs):
        appends.append((pos, asnumpy(k).copy(), asnumpy(v).copy()))
        return original(k, v, pos, cache, **kwargs)
    monkeypatch.setattr(native, 'kv_append', observe)
    for row in rows:
        output = a.step(row, state, position=state.length)
        assert output.shape == (16,) and bool(xp.isfinite(output).all())
        assert state.gpu_kv.valid_length == state.length
        np.testing.assert_array_equal(state.keys[state.length-1], appends[-1][1][0])
        np.testing.assert_array_equal(state.values[state.length-1], appends[-1][2][0])
    assert state.gpu_kv.counters['seeds'] == 1
    a.reset(state)
    assert state.length == state.gpu_kv.valid_length == 0
    a.step(rows[0], state, position=0)
    assert state.gpu_kv.counters['seeds'] == 2


@pytest.mark.parametrize('failure', ['output_exception', 'output_nan', 'input_nan', 'range'])
def test_step_failure_invalidates_without_canonical_commit(monkeypatch, states, failure):
    a = attention(xp)
    state = states(a, 32, 5)
    row = xp.ones(16, xp.float32)*.1
    a.step(row, state, position=5)
    owner = state.gpu_kv
    before = [np.asarray(getattr(state, n)).copy() for n in ('keys', 'values', 'raw_index')]
    position = state.length
    original = a.projections['output']
    if failure == 'output_exception':
        def fail(x):
            raise RuntimeError('output failed')
        a.projections['output'] = (fail, 16)
    elif failure == 'output_nan':
        a.projections['output'] = (lambda x: xp.full(16, xp.nan, xp.float32), 16)
    elif failure == 'input_nan':
        row[0] = xp.nan
    else:
        a.projections['value'] = (lambda x: xp.full(512, 1e9, xp.float32), 512)
    with pytest.raises((ValueError, RuntimeError)):
        a.step(row, state, position=position)
    assert owner.valid_length == 0 and owner._pending is None and state.length == position
    for name, want in zip(('keys', 'values', 'raw_index'), before):
        np.testing.assert_array_equal(state.__dict__[name], want)
    if failure in ('output_exception', 'output_nan'):
        a.projections['output'] = original
        a.step(row, state, position=position)
        assert owner.valid_length == position+1


def test_native_chunk_then_decode_then_another_chunk(states):
    a = attention(xp)
    state = states(a, 40)
    inputs = projected(xp, 7)
    run_projected(xp, a, state, inputs)
    canonical = [np.asarray(getattr(state, n)).copy() for n in ('keys', 'values', 'raw_index')]
    a.step(xp.ones(16, xp.float32)*.1, state, position=7)
    for name, want in zip(('keys', 'values', 'raw_index'), canonical):
        np.testing.assert_array_equal(getattr(state, name)[:7], want[:7])
    owner = state.gpu_kv
    run_projected(xp, a, state, projected(xp, 3, 938))
    assert state.length == 11 and owner.valid_length == 0
    a.step(xp.ones(16, xp.float32)*.2, state, position=11)
    assert owner.counters['seeds'] == 2 and owner.valid_length == 12


def test_checkpoint_same_length_replaced_prefix_invalidates(states):
    from mini_llm.external.qwen4exp_model import Qwen4ExpGenerationState
    from mini_llm.external.qwen4exp_prompt_checkpoint import PromptCheckpoint
    a = attention(xp)
    state = states(a, 32, 6)
    row = xp.ones(16, xp.float32)*.1
    a.step(row, state, position=6)
    aggregate = Qwen4ExpGenerationState(object(), 32, {}, {0: state}, {}, length=7)
    prefix = list(range(7))
    checkpoint = PromptCheckpoint.capture(aggregate, prefix, xp.zeros(2, xp.float32))
    assert checkpoint is not None
    # A same-length restore must invalidate, even with unchanged canonical identities.
    assert checkpoint.restore(aggregate, prefix, consumed=prefix) is not None
    assert state.gpu_kv.valid_length == 0
    a.step(row, state, position=7)
    assert state.gpu_kv.counters['seeds'] == 2


def test_admission_replaces_fp32_and_toggle_restores_default(monkeypatch, states):
    a = attention(xp)
    state = states(a, 17408, 4)
    old = state.gpu_kv
    old.prepare(state, 4)
    assert old.allocated_bytes > 0
    owner = source.bind(a, state)
    assert old.allocated_bytes == 0 and old.statistics()['allocator_reserved_bytes'] == 0
    assert owner.statistics()['allocator_reserved_bytes'] <= old.max_rows*4096
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_ATTN', '0')
    a.step(xp.zeros(16, xp.float32), state, position=4)
    assert isinstance(state.gpu_kv, hs.GPUKVCache)
    assert owner.allocated_bytes == 0


def test_missing_and_insufficient_admission_rejected(states):
    a = attention(xp)
    state = a.create_state(17408)
    with pytest.raises(MemoryError, match='admitted GPUKVCache'):
        a.step(xp.zeros(16, xp.float32), state, position=0)
    state = states(a, 17408)
    state.gpu_kv.close()
    state.gpu_kv = hs.GPUKVCache(256, (2, 256))
    with pytest.raises(MemoryError, match='exceeds admitted'):
        a.step(xp.zeros(16, xp.float32), state, position=0)
    assert state.length == 0 and state.gpu_kv.allocated_bytes == 0


@pytest.mark.parametrize('name,value', [('MINI_LLM_QSA_DECODE_ATTN', 'invalid'),
                                       ('MINI_LLM_QSA_DECODE_SELECT', 'ggml_cpu')])
def test_invalid_policy_rejected(monkeypatch, states, name, value):
    a = attention(xp)
    state = states(a, 8)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        a.step(xp.zeros(16, xp.float32), state, position=0)
    assert state.length == 0


def test_empty_fp32_prefill_view_and_closed_owner_rebind(states):
    a = attention(xp)
    state = states(a, 40, 5)
    owner = source.bind(a, state)
    q, qg, k, v = arrays()
    owner.attend(state, q, qg, k, v, ids_for(6))
    finish(state, k, v)
    owner.prepare(state, state.length)
    assert owner.valid_length == 0
    assert owner.keys.shape == owner.values.shape == (0, 2, 256)
    assert owner.keys.dtype == xp.float32
    owner.close()
    replacement = source.bind(a, state)
    assert replacement is not owner and replacement.cache is not None
    replacement.attend(state, q, qg, k, v, ids_for(state.length+1))
    assert replacement.counters['seeds'] == 1


def test_nonfinite_kernel_output_rejected_before_projection(monkeypatch, states):
    a = attention(xp)
    state = states(a, 16, 5)
    def poisoned(q, cache, ids, steps, *, out, **kwargs):
        out.fill(xp.nan)
        return out
    monkeypatch.setattr(native, 'prompt_attn_batch', poisoned)
    # A callback hiding a bad attention result must not allow state publication.
    a.projections['output'] = (lambda x: xp.zeros(16, xp.float32), 16)
    with pytest.raises(ValueError, match='attention and gate must be finite'):
        a.step(xp.zeros(16, xp.float32), state, position=5)
    assert state.length == 5 and state.gpu_kv.valid_length == 0


def test_state_retirement_releases_private_pool(monkeypatch):
    import gc
    import weakref
    a = attention(xp)
    state = a.create_state(16)
    state.gpu_kv = hs.GPUKVCache(10922, (2, 256))
    a.step(xp.ones(16, xp.float32)*.1, state, position=0)
    retired = []
    original = source.SourceDecodeCache.close
    def close(owner):
        original(owner)
        retired.append(owner.allocated_bytes)
    monkeypatch.setattr(source.SourceDecodeCache, 'close', close)
    reference = weakref.ref(state.gpu_kv)
    del state
    gc.collect()
    assert reference() is None and retired == [0]


@pytest.mark.parametrize('change', [{'n_q_heads': 12}, {'attention_scale': .2}])
def test_unsupported_geometry_is_explicit(states, change):
    a = attention(xp)
    a.config = replace(a.config, **change)
    with pytest.raises(NotImplementedError, match='requires fast host-state'):
        source.policy(a)


def test_default_never_allocates_source(monkeypatch, states):
    a = attention(xp)
    state = states(a, 8)
    monkeypatch.delenv('MINI_LLM_QSA_DECODE_ATTN')
    def forbidden(*args, **kwargs):
        pytest.fail('default must not allocate source cache')
    monkeypatch.setattr(source, 'bind', forbidden)
    a.step(xp.zeros(16, xp.float32), state, position=0)
    assert isinstance(state.gpu_kv, hs.GPUKVCache)
