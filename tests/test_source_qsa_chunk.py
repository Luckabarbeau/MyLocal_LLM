"""Bounded synthetic source mixer tests; no checkpoint or full-model benchmark."""
import os
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.ops import native_qsa_prefill as native
from mini_llm.ops import source_qsa_chunk as source

UUID = 'GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d'
pytestmark = pytest.mark.gpu


@pytest.fixture
def cp():
    if BACKEND_NAME != 'cupy' or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        pytest.skip('requires MINI_LLM_BACKEND=cupy and CUDA_VISIBLE_DEVICES='+UUID)
    cp = pytest.importorskip('cupy')
    cp.cuda.Device(0).use()
    yield cp
    cp.cuda.get_current_stream().synchronize()


def attention(cp, **config):
    from mini_llm.external.qwen4exp_attention import QSAConfig, Qwen4ExpAttention
    c = QSAConfig(d_model=16, **config)
    rng = cp.random.RandomState(13)
    def weight(n, k):
        return (rng.standard_normal((n, k))*0.04).astype(cp.float32)
    return Qwen4ExpAttention(c, query_gate=weight(12288, 16), key=weight(512, 16),
        value=weight(512, 16), output=weight(16, 6144), index_query=weight(512, 16),
        index_key=weight(128, 16), gamma_q=cp.linspace(.8, 1.2, 256, dtype=cp.float32),
        gamma_k=cp.linspace(.7, 1.1, 256, dtype=cp.float32),
        gamma_index_q=cp.linspace(.9, 1.1, 128, dtype=cp.float32),
        gamma_index_k=cp.linspace(.6, 1.3, 128, dtype=cp.float32),
        fast_decode=True, qsa_state_storage='host')


def projected(cp, rows, seed=3):
    rng = cp.random.RandomState(seed)
    return tuple((rng.standard_normal(shape)*.17).astype(cp.float32) for shape in
                 ((rows, 24, 512), (rows, 2, 256), (rows, 2, 256),
                  (rows, 4, 128), (rows, 128)))


def equal(cp, a, b):
    np.testing.assert_array_equal(cp.asnumpy(a), cp.asnumpy(b))


def oracle(cp, a, state, inputs):
    end = state.length + inputs[0].shape[0]
    cache = native.allocate_cache((end+3)//4)
    idx = native.allocate_indexer(end)
    g = [n.gamma for n in a.norms]
    if state.length:
        native.kv_append(cp.asarray(state.keys[:state.length]),
                         cp.asarray(state.values[:state.length]), 0, cache)
        native.index_append(cp.asarray(state.raw_index[:state.length]), g[3], 0, idx)
    chunk = native.qsa_chunk(*inputs, pos0=state.length, cache=cache, indexer=idx,
                             q_gamma=g[0], k_gamma=g[1], iq_gamma=g[2], ik_gamma=g[3])
    output = chunk.gated.astype(cp.float32).reshape(-1, 6144) @ a.projections['output'][0].T
    return output, chunk, idx


def committed_oracle(cp, a, state, inputs, chunk, idx):
    expected = a.create_state(state.max_length)
    start, end = state.length, state.length+inputs[0].shape[0]
    expected.keys[:start] = state.keys[:start]
    expected.values[:start] = state.values[:start]
    expected.raw_index[:start] = state.raw_index[:start]
    expected.keys[start:end] = cp.asnumpy(chunk.key)
    expected.values[start:end] = cp.asnumpy(inputs[2])
    expected.raw_index[start:end] = cp.asnumpy(inputs[4])
    expected.pooled[:end//4] = idx.pooled[:end//4]
    expected.dead_index = idx.dead.copy()
    expected.length = end
    return expected


def run_projected(cp, a, state, inputs):
    return source.source_chunk_projected(a, state, *inputs,
        project_output=lambda x: x @ a.projections['output'][0].T)


@pytest.mark.parametrize('start,rows', [(0, 1), (0, 9), (3, 6), (7, 2), (2050, 5)])
def test_native_oracle_and_canonical_commit(cp, start, rows):
    a = attention(cp)
    state = a.create_state(start+rows+2)
    if start:
        history = projected(cp, start, 9)
        run_projected(cp, a, state, history)
    inputs = projected(cp, rows)
    out, chunk, idx = oracle(cp, a, state, inputs)
    expected = committed_oracle(cp, a, state, inputs, chunk, idx)
    actual = run_projected(cp, a, state, inputs)
    equal(cp, actual, out)
    for name in ('keys', 'values', 'raw_index', 'pooled', 'dead_index'):
        equal(cp, getattr(state, name), getattr(expected, name))
    assert state.length == start+rows
    n = state.staged_prefix_length
    assert n == min(state.length, 2051)
    equal(cp, state.staged_keys[:n], state.keys[:n])
    equal(cp, state.staged_values[:n], state.values[:n])
    # Raw is unrounded FP32, while the source pools FP16-rounded raw values.
    equal(cp, state.raw_index[start:state.length], inputs[4])
    assert bool(cp.any(inputs[4] != inputs[4].astype(cp.float16).astype(cp.float32)))
    if start < 10:
        hidden = cp.linspace(-.4, .5, 16, dtype=cp.float32)
        # Existing decode consumes the committed canonical interface, not a
        # source shadow cache. Its precision is deliberately the decode policy.
        equal(cp, a.step(hidden, state, position=state.length),
              a.step(hidden, expected, position=expected.length))


def test_source_half_raw_pool_and_dead(cp):
    a = attention(cp)
    state = a.create_state(8)
    inputs = projected(cp, 5)
    run_projected(cp, a, state, inputs)
    idx = native.allocate_indexer(5)
    native.index_append(inputs[4], a.norms[3].gamma, 0, idx)
    equal(cp, state.pooled[:1], idx.pooled[:1])
    equal(cp, state.dead_index, idx.dead)
    # FP32 raw pooling is a genuinely different state, not the source oracle.
    raw_pool = inputs[4][:4].sum(axis=0)/cp.float32(4)
    wrong = native.norm_rope(raw_pool.reshape(1, 1, 128), a.norms[3].gamma, 0)[0, 0]
    assert float(cp.max(cp.abs(state.pooled[0]-wrong))) > 1e-5


def test_reset_rollback_and_gpu_prefix(cp):
    from mini_llm.external.qwen4exp_hoststate import GPUKVCache
    a = attention(cp)
    state = a.create_state(20)
    state.gpu_kv = GPUKVCache(20, (2, 256))
    try:
        run_projected(cp, a, state, projected(cp, 7))
        assert state.gpu_kv.valid_length == 7
        state.length, state.staged_prefix_length = 3, 3
        inputs = projected(cp, 3, 31)
        out, chunk, idx = oracle(cp, a, state, inputs)
        expected = committed_oracle(cp, a, state, inputs, chunk, idx)
        equal(cp, run_projected(cp, a, state, inputs), out)
        assert state.gpu_kv.valid_length == 6
        assert state.gpu_kv.counters['invalidations'] >= 1
        for name in ('keys', 'values'):
            equal(cp, getattr(state.gpu_kv, name)[:6], getattr(expected, name)[:6])
        equal(cp, state.pooled, expected.pooled)
        a.reset(state)
        assert state.gpu_kv.valid_length == 0
        inputs = projected(cp, 2, 91)
        fresh = a.create_state(20)
        equal(cp, run_projected(cp, a, state, inputs), run_projected(cp, a, fresh, inputs))
        equal(cp, state.dead_index, fresh.dead_index)
    finally:
        state.gpu_kv.close()


def test_invalid_output_is_not_committed(cp):
    a = attention(cp)
    state = a.create_state(8)
    run_projected(cp, a, state, projected(cp, 3))
    before = {n: getattr(state, n).copy() for n in
              ('keys', 'values', 'raw_index', 'pooled', 'dead_index', 'staged_keys')}
    with pytest.raises(ValueError, match='finite'):
        source.source_chunk_projected(a, state, *projected(cp, 2),
            project_output=lambda x: cp.full((2, 16), cp.nan, cp.float32))
    assert state.length == 3 and state.staged_prefix_length == 3
    for n, value in before.items():
        equal(cp, getattr(state, n), value)


@pytest.mark.parametrize('change', ['rope', 'geometry', 'capacity', 'budget', 'range', 'dtype'])
def test_explicit_constraints(cp, change):
    a = attention(cp)
    state = a.create_state(2)
    inputs = list(projected(cp, 1))
    error = (ValueError, NotImplementedError, TypeError)
    if change == 'rope':
        a.config = replace(a.config, rope_base=1e6)
    elif change == 'geometry':
        a.config = replace(a.config, index_topk=1024)
    elif change == 'capacity':
        state.length = 2
    elif change == 'budget':
        state = a.create_state(16385)
        state.length = 16384
    elif change == 'range':
        inputs[4].fill(65520)
    elif change == 'dtype':
        inputs[4] = inputs[4].astype(cp.float16)
    with pytest.raises(error):
        run_projected(cp, a, state, inputs)


def test_bf16_source_owner_six_whole_chunk_products(cp, monkeypatch):
    from mini_llm.ops.native_prefill_dense import projection_workspace
    from mini_llm.external.qwen4exp_prefill import _project
    a = attention(cp)
    rows = 5
    hidden = cp.linspace(-.5, .6, rows*16, dtype=cp.float32).reshape(rows, 16)
    tensors, payloads = {}, {}
    for key, (w, width) in list(a.projections.items()):
        name = f'blk.0.{source._NAMES[key]}.weight'
        host = cp.asnumpy(w)
        bits = host.view(np.uint32)
        bf16 = ((bits+np.uint32(32767)+((bits >> 16) & 1)) >> 16).astype(np.uint16)
        payloads[name] = bf16.view(np.uint8).reshape(-1).copy()
        tensors[name] = SimpleNamespace(shape=w.shape, quant_type='BF16')
        def vector_only(x):
            raise AssertionError('vector projection must never be called')
        a.projections[key] = (vector_only, width)
    calls = []
    monkeypatch.setenv('MINI_LLM_PREFILL_BF16_BATCH', '1')
    with projection_workspace(rows*6144) as owner:
        class CountOwner:
            def project_into(self, x, raw, kind, out):
                calls.append((x.shape, out.shape, kind))
                owner.project_into(x, raw, kind, out)
        model = SimpleNamespace(_source_prefill_dense_workspace=CountOwner(),
            weights=SimpleNamespace(device={}, store=SimpleNamespace(
                tensors=tensors, tensor_bytes=lambda name: payloads[name])),
            expert_executor=SimpleNamespace(counters=Counter()))
        def project(key, x):
            return _project(model, a.projections[key][0],
                            f'blk.0.{source._NAMES[key]}.weight', x)
        inputs = (project('query_gate', hidden).reshape(rows, 24, 512),
                  project('key', hidden).reshape(rows, 2, 256),
                  project('value', hidden).reshape(rows, 2, 256),
                  project('index_query', hidden).reshape(rows, 4, 128),
                  project('index_key', hidden))
        state = a.create_state(8)
        cache, idx = native.allocate_cache(2), native.allocate_indexer(rows)
        g = [n.gamma for n in a.norms]
        chunk = native.qsa_chunk(*inputs, pos0=0, cache=cache, indexer=idx,
            q_gamma=g[0], k_gamma=g[1], iq_gamma=g[2], ik_gamma=g[3])
        expected = project('output', chunk.gated.astype(cp.float32).reshape(rows, 6144))
        calls.clear()
        from mini_llm.external.qwen4exp_prefill import _qsa
        from mini_llm.ops import qsa_prefill_gpu, qsa_sparse_prefill_gpu
        def no_legacy(*args, **kwargs):
            raise AssertionError('source chunk must bypass both legacy paths')
        monkeypatch.setattr(qsa_prefill_gpu, 'try_qsa_chunk', no_legacy)
        monkeypatch.setattr(qsa_sparse_prefill_gpu, 'try_sparse_qsa_chunk', no_legacy)
        monkeypatch.setenv('MINI_LLM_QSA_SOURCE_CHUNK', '1')
        equal(cp, _qsa(model, 0, a, hidden, state), expected)
        assert model.expert_executor.counters['qsa_prefill_source_chunk_calls'] == 1
        assert model.expert_executor.counters['qsa_prefill_source_chunk_rows'] == rows
        assert model.expert_executor.counters['prefill_source_bf16_products'] == 12
        assert model.expert_executor.counters['qsa_prefill_reference_calls'] == 0
        assert len(calls) == 6
        assert all(x[0][0] == rows and x[2] == 'BF16' for x in calls)
        assert sorted(x[1][1] for x in calls) == [16, 128, 512, 512, 512, 12288]
        equal(cp, state.keys[:rows], chunk.key)
        equal(cp, state.raw_index[:rows], inputs[4])
        equal(cp, state.pooled[:rows//4], idx.pooled[:rows//4])


def test_no_silent_dense_fallback(cp, monkeypatch):
    a = attention(cp)
    state = a.create_state(2)
    hidden = cp.zeros((1, 16), cp.float32)
    with pytest.raises(NotImplementedError, match='dense owner'):
        source.source_chunk(SimpleNamespace(), 0, a, hidden, state)
    monkeypatch.setenv('MINI_LLM_PREFILL_BF16_BATCH', '1')
    a.projections['query_gate'] = (lambda x: x, 12288)
    with pytest.raises(NotImplementedError, match='projection handle'):
        source.source_chunk(SimpleNamespace(_source_prefill_dense_workspace=object()),
                            0, a, hidden, state)
    assert state.length == 0
