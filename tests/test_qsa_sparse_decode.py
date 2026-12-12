"""Exact opt-in singleton sparse decode contracts; no numerical tolerances."""
import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.external import qwen4exp_attention as qa
from mini_llm.external.qwen4exp_model import Qwen4ExpGenerationState
from mini_llm.external.qwen4exp_prompt_checkpoint import PromptCheckpoint
from mini_llm.ops import qsa_sparse_prefill_gpu as sparse
from test_qsa_sparse_batched import _assert_state_exact, _packed_attention, _seed_states


@pytest.fixture
def cuda_decode(monkeypatch):
    if BACKEND_NAME != 'cupy':
        pytest.skip('CUDA/CuPy required')
    if xp.cuda.runtime.is_hip:
        pytest.skip('Batched sparse decode requires CUDA, not HIP')
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '1')
    monkeypatch.setenv('MINI_LLM_LINEAR_GPU_Q8', '1')
    monkeypatch.setenv('MINI_LLM_QSA_NATIVE_SELECT', '0')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', '0')
    try:
        yield
    finally:
        sparse.clear_batched_attention_cache()


def _hidden(rows, d_model=256):
    return xp.asarray(np.random.default_rng(7310).normal(0, .1, (rows, d_model)),
                      dtype=xp.float32)


def _observe_step(monkeypatch, attention, state, hidden, mode, diagnostics=False):
    selections, graphs = [], []
    select = qa.select_cells
    batched = sparse.selected_attention_batched

    def selected(scores, width, policy='ggml_cpu'):
        assert policy == attention.config.tie_policy
        ids = select(scores, width, policy)
        selections.append((asnumpy(scores).copy(), width, policy, asnumpy(ids).copy()))
        return ids

    def graph(q, qg, keys, values, scale):
        assert mode == 'batched', 'default/reference decode must not dispatch a graph'
        assert q.shape == (1, attention.config.n_q_heads, attention.config.head_dim)
        assert qg.shape == (1, attention.config.n_q_heads, 2 * attention.config.head_dim)
        assert keys.shape == values.shape
        assert keys.shape[:2] == (1, attention.config.n_kv_heads)
        assert keys.shape[-1] == attention.config.head_dim
        graphs.append(keys.shape[2])
        return batched(q, qg, keys, values, scale)

    with monkeypatch.context() as patch:
        patch.setenv('MINI_LLM_QSA_SPARSE_DECODE', mode)
        patch.setattr(qa, 'select_cells', selected)
        patch.setattr(sparse, 'selected_attention_batched', graph)
        result = attention.step(hidden, state, position=state.length, diagnostics=diagnostics)
    if diagnostics:
        output, info = result
        info = {key: asnumpy(value).copy() if hasattr(value, 'shape') else value
                for key, value in info.items()}
    else:
        output, info = result, None
    return asnumpy(output).copy(), info, selections, graphs


def _pair(monkeypatch, attention, a, b, hidden, diagnostics=False):
    expected = _observe_step(monkeypatch, attention, a, hidden, '0', diagnostics)
    actual = _observe_step(monkeypatch, attention, b, hidden, 'batched', diagnostics)
    np.testing.assert_array_equal(actual[0], expected[0])
    if diagnostics:
        assert actual[1].keys() == expected[1].keys()
        for name in expected[1]:
            np.testing.assert_array_equal(actual[1][name], expected[1][name], err_msg=name)
    assert len(actual[2]) == len(expected[2])
    for got, want in zip(actual[2], expected[2]):
        np.testing.assert_array_equal(got[0], want[0], err_msg='selection input scores')
        assert got[1:3] == want[1:3]
        np.testing.assert_array_equal(got[3], want[3], err_msg='selected IDs')
    width = attention.config.index_topk + attention.config.block_size - 1
    sparse_step = diagnostics or a.length > width
    assert len(expected[2]) == int(sparse_step)
    assert expected[3] == []
    assert actual[3] == ([min(a.length, width)] if sparse_step else [])
    assert a.max_length == b.max_length
    assert a.qsa_state_storage == b.qsa_state_storage == 'host'
    _assert_state_exact(a, b)
    return actual[0]


_CASES = [(start, 256, 4) for start in (
    2047, 2048, 2049, 2050, 2051, 2052, 2053, 4095, 4096, 4097, 8192,
)] + [(2051, 2560, 24), (4096, 2560, 24)]


@pytest.mark.gpu
@pytest.mark.parametrize('policy', ['ggml_cpu', 'strata'])
@pytest.mark.parametrize('diagnostics', [False, True])
@pytest.mark.parametrize('start,d_model,heads', _CASES)
def test_sparse_decode_exact(monkeypatch, cuda_decode, policy, diagnostics,
                             start, d_model, heads):
    attention = _packed_attention(d_model, heads, policy)
    a, b = _seed_states(attention, start, start + 3)
    assert a.length == b.length == start > 0
    _assert_state_exact(a, b)
    for row in _hidden(3, d_model):
        _pair(monkeypatch, attention, a, b, row, diagnostics)
    assert a.length == b.length == start + 3


@pytest.mark.gpu
@pytest.mark.parametrize('policy', ['ggml_cpu', 'strata'])
def test_all_cells_does_not_dispatch_sparse_graph(monkeypatch, cuda_decode, policy):
    attention = _packed_attention(256, 4, policy)
    a, b = _seed_states(attention, 2047, 2051)

    def unexpected(*args, **kwargs):
        pytest.fail('all-cells decode must not dispatch selected_attention_batched')

    monkeypatch.setattr(sparse, 'selected_attention_batched', unexpected)
    for row in _hidden(4):
        _pair(monkeypatch, attention, a, b, row)
    assert a.length == b.length == 2051


@pytest.mark.gpu
@pytest.mark.parametrize('policy', ['ggml_cpu', 'strata'])
def test_sparse_decode_reset_replay(monkeypatch, cuda_decode, policy):
    attention = _packed_attention(256, 4, policy)
    a, b = _seed_states(attention, 2051, 2054)
    hidden = _hidden(3)
    first = [_observe_step(monkeypatch, attention, b, row, 'batched')[0]
             for row in hidden]
    attention.reset(b)
    assert b.length == 0
    assert b.dead_index is None
    assert b.staged_prefix_length == 0
    for name in ('keys', 'values', 'raw_index', 'pooled'):
        array = getattr(b, name)
        np.testing.assert_array_equal(asnumpy(array), np.zeros(array.shape, dtype=np.float32))
        # Restore only the original canonical seed, not any derived staging cache.
        array[:] = getattr(a, name)
    b.length = a.length
    for row, expected in zip(hidden, first):
        actual = _pair(monkeypatch, attention, a, b, row)
        np.testing.assert_array_equal(actual, expected)
    assert a.length == b.length == 2054


@pytest.mark.gpu
@pytest.mark.parametrize('policy', ['ggml_cpu', 'strata'])
def test_sparse_decode_prompt_checkpoint_rollback(monkeypatch, cuda_decode, policy):
    attention = _packed_attention(256, 4, policy)
    a, b = _seed_states(attention, 2052, 2057)
    hidden = _hidden(7)
    prompt_logits = _pair(monkeypatch, attention, a, b, hidden[0])
    aggregate = Qwen4ExpGenerationState(object(), b.max_length, {}, {0: b}, {},
                                       length=2053)
    tokens = list(range(2053))
    checkpoint = PromptCheckpoint.capture(aggregate, tokens, xp.asarray(prompt_logits))
    assert checkpoint is not None
    bindings = tuple(id(getattr(b, name)) for name in ('keys', 'values', 'raw_index', 'pooled'))
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_DECODE', 'batched')
    for row in hidden[1:4]:
        _observe_step(monkeypatch, attention, b, row, 'batched')
        aggregate.length = b.length
    assert aggregate.length == 2056  # Discarded branch completed a pooled block.
    restored = checkpoint.restore(aggregate, tokens + [91001, 91002, 91003],
                                  tokens + [90001, 90002, 90003])
    assert restored is not None
    np.testing.assert_array_equal(asnumpy(restored), prompt_logits)
    assert aggregate.length == a.length == b.length == 2053
    assert b.staged_prefix_length == 0
    assert bindings == tuple(id(getattr(b, name))
                             for name in ('keys', 'values', 'raw_index', 'pooled'))
    # Overwrite every discarded row and its pooled slot before full-capacity comparison.
    for row in hidden[4:]:
        expected = _observe_step(monkeypatch, attention, a, row, '0')
        actual = _observe_step(monkeypatch, attention, b, row, 'batched')
        np.testing.assert_array_equal(actual[0], expected[0])
        assert len(expected[2]) == len(actual[2]) == 1
        np.testing.assert_array_equal(actual[2][0][0], expected[2][0][0])
        assert actual[2][0][1:3] == expected[2][0][1:3]
        np.testing.assert_array_equal(actual[2][0][3], expected[2][0][3])
        assert expected[3] == []
        assert actual[3] == [2051]
        aggregate.length = b.length
    assert aggregate.length == a.length == b.length == 2056
    _assert_state_exact(a, b)
    _pair(monkeypatch, attention, a, b, hidden[0], diagnostics=True)


@pytest.mark.gpu
def test_sparse_decode_default_is_legacy_reference(monkeypatch, cuda_decode):
    rng = np.random.default_rng(7311)
    q, qg, keys, values = [xp.asarray(rng.normal(size=shape), dtype=xp.float32)
                           for shape in ((4, 256), (4, 512), (2, 17, 256), (2, 17, 256))]
    expected = xp.empty_like(q)
    sparse._reference_attention(q[None], qg[None], keys[None], values[None],
                                .0625, expected[None])
    reference = sparse._reference_attention
    calls = []

    def record(*args):
        calls.append(args[0].shape)
        return reference(*args)

    def unexpected(*args, **kwargs):
        pytest.fail('unset/0 sparse decode must use the legacy reference')

    monkeypatch.setattr(sparse, '_reference_attention', record)
    monkeypatch.setattr(sparse, 'selected_attention_batched', unexpected)
    for mode in (None, '0'):
        if mode is None:
            monkeypatch.delenv('MINI_LLM_QSA_SPARSE_DECODE', raising=False)
        else:
            monkeypatch.setenv('MINI_LLM_QSA_SPARSE_DECODE', mode)
        actual = qa.sparse_attention_context(q, qg, keys, values, .0625)
        np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
    assert calls == [(1, 4, 256), (1, 4, 256)]


@pytest.mark.parametrize('policy', ['', '1', 'true', 'invalid', 'BATCHED'])
def test_sparse_decode_invalid_policy(monkeypatch, policy):
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_DECODE', policy)
    with pytest.raises(ValueError, match='MINI_LLM_QSA_SPARSE_DECODE must be 0 or batched'):
        qa.sparse_attention_context(None, None, None, None, .0625)


@pytest.mark.parametrize('backend', ['numpy', 'unsupported'])
def test_sparse_decode_unsupported_backend(monkeypatch, backend):
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_DECODE', 'batched')
    monkeypatch.setattr(qa, 'BACKEND_NAME', backend)

    def unexpected(*args, **kwargs):
        pytest.fail('unsupported backend must reject before graph dispatch')

    monkeypatch.setattr(sparse, 'selected_attention_batched', unexpected)
    q = np.zeros((4, 256), dtype=np.float32)
    qg = np.zeros((4, 512), dtype=np.float32)
    kv = np.zeros((2, 3, 256), dtype=np.float32)
    with pytest.raises(NotImplementedError, match='requires CUDA/CuPy'):
        qa.sparse_attention_context(q, qg, kv, kv, .0625)
