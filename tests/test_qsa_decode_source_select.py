"""Bounded singleton GPU selection/continuation contracts; no full-model runs."""
from dataclasses import replace
import os

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.external import qwen4exp_attention as qa
from mini_llm.ops import native_qsa_prefill as native


UUID = 'GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d'
pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def cuda_policy(monkeypatch):
    if BACKEND_NAME != 'cupy' or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        pytest.skip('requires CuPy and the explicitly selected RTX 5080 UUID')
    if xp.cuda.runtime.is_hip or xp.cuda.runtime.getDeviceCount() != 1:
        pytest.skip('requires one visible CUDA GPU')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_SELECT', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    monkeypatch.setenv('MINI_LLM_QSA_NATIVE_SELECT', '0')
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_DECODE', '0')


def config():
    return qa.QSAConfig(7, n_q_heads=4, head_dim=8, rotary_dim=4,
                        sections=(1, 1, 0, 0))


def oracle_cells(scores, width):
    # Independent cell-level full ordering; no source radix or native heap.
    ids = np.arange(scores.size, dtype=np.int64)
    return np.sort(np.lexsort((ids, -scores))[:width])


def oracle_blocks(scores, n):
    cells = np.repeat(scores, 4)[:n].copy()
    cells[(n // 4) * 4:] += np.float32(1e9)
    return oracle_cells(cells, min(n, 2051))


def forbidden(*args, **kwargs):
    pytest.fail('source singleton selection must not download scores or use CPU selection')


@pytest.mark.parametrize('n', [1, 4, 2050, 2051, 2052, 2053,
                              4095, 4096, 4097, 4098, 4099,
                              8191, 8192, 8193, 8194, 8195,
                              16383, 16384, 16385, 16386, 16387])
@pytest.mark.parametrize('kind', ['random', 'ties', 'near_ties', 'signed_zero', 'extremes'])
def test_source_ids_independent_oracle_and_no_download(monkeypatch, n, kind):
    rng = np.random.default_rng(914 + n)
    count = (n + 3) // 4
    if kind == 'random':
        scores = rng.normal(size=count).astype(np.float32)
    elif kind == 'ties':
        scores = rng.integers(-2, 3, count).astype(np.float32)
    elif kind == 'near_ties':
        one = np.float32(1)
        scores = rng.choice([np.nextafter(one, np.float32(0)), one,
                             np.nextafter(one, np.float32(2))], count).astype(np.float32)
    elif kind == 'signed_zero':
        scores = np.zeros(count, np.float32)
        scores[::2] = np.float32(-0.0)
    else:
        scores = rng.choice(np.array([-np.inf, -2e9, 0, 2e9, np.inf], np.float32), count)
    expected = oracle_blocks(scores, n)
    device = xp.asarray(scores)
    original = device.copy()
    with monkeypatch.context() as guard:
        guard.setattr(qa, 'asnumpy', forbidden)
        guard.setattr(xp, 'asnumpy', forbidden)
        guard.setattr(qa, 'select_cells', forbidden)
        actual = qa._source_select_cells(device, n, config())
    got = asnumpy(actual)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(asnumpy(device), asnumpy(original))
    assert actual.dtype == xp.int32
    assert got.size == min(n, 2051)
    assert np.all(np.diff(got) > 0) and got[0] >= 0 and got[-1] < n
    if kind != 'extremes':
        assert np.all(np.isin(np.arange((n // 4) * 4, n), got))


def test_source_dispatch_uses_original_kernel_on_current_stream(monkeypatch):
    calls = []
    original = native.block_select

    def observed(scores, steps, **kwargs):
        calls.append((scores.shape, steps.copy(), kwargs))
        return original(scores, steps, **kwargs)

    monkeypatch.setattr(native, 'block_select', observed)
    stream = xp.cuda.Stream(non_blocking=True)
    with stream:
        scores = xp.zeros(1024, xp.float32)
        actual = qa._source_select_cells(scores, 4096, config()).copy()
    stream.synchronize()
    np.testing.assert_array_equal(asnumpy(actual), np.arange(2051))
    assert len(calls) == 1 and calls[0][0] == (1, 1025)
    np.testing.assert_array_equal(asnumpy(calls[0][1]), [[4095, 4096, 1024, 2051]])
    assert calls[0][2] == {'cap': 2051}


def make_attention():
    c = config()
    rng = np.random.default_rng(922)
    shapes = dict(query_gate=(64, 7), key=(16, 7), value=(16, 7),
                  output=(7, 32), index_query=(512, 7), index_key=(128, 7))
    weights = {name: xp.asarray(rng.normal(0, .1, shape), dtype=xp.float32)
               for name, shape in shapes.items()}
    return qa.Qwen4ExpAttention(c, **weights, gamma_q=xp.ones(8, xp.float32),
        gamma_k=xp.ones(8, xp.float32), gamma_index_q=xp.ones(128, xp.float32),
        gamma_index_k=xp.ones(128, xp.float32), fast_decode=True,
        qsa_state_storage='host')


def seed_states(attention, start, count):
    a, b = [attention.create_state(start + count) for _ in range(2)]
    rng = np.random.default_rng(923 + start)
    for name in ('keys', 'values', 'raw_index', 'pooled'):
        target = getattr(a, name)
        values = rng.normal(0, .1, target.shape).astype(np.float32)
        target[:] = xp.asarray(values) if isinstance(target, xp.ndarray) else values
        getattr(b, name)[:] = target
    a.length = b.length = start
    return a, b


@pytest.mark.parametrize('start', [2050, 4094, 8190, 16382])
@pytest.mark.parametrize('diagnostics', [False, True])
def test_source_step_next_decode_exact_against_cell_oracle(monkeypatch, start, diagnostics):
    attention = make_attention()
    a, b = seed_states(attention, start, 5)
    rows = xp.asarray(np.random.default_rng(924).normal(0, .1, (5, 7)), dtype=xp.float32)
    source = qa._source_select_cells
    selections = []

    def reference(scores, width, policy):
        assert policy == 'ggml_cpu'  # Source opt-in overrides config, not config mutation.
        return xp.asarray(oracle_cells(asnumpy(scores), width), dtype=xp.int64)

    def checked_source(*args):
        with monkeypatch.context() as guard:
            guard.setattr(xp, 'asnumpy', forbidden)
            result = source(*args)
        selections.append(asnumpy(result))
        return result

    for row in rows:
        with monkeypatch.context() as control:
            control.setenv('MINI_LLM_QSA_DECODE_SELECT', 'ggml_cpu')
            control.setattr(qa, 'select_cells', reference)
            expected = attention.step(row, a, position=a.length, diagnostics=diagnostics)
        with monkeypatch.context() as candidate:
            candidate.setenv('MINI_LLM_QSA_DECODE_SELECT', 'source')
            candidate.setattr(qa, 'select_cells', forbidden)
            candidate.setattr(qa, 'asnumpy', forbidden)
            candidate.setattr(qa, '_source_select_cells', checked_source)
            actual = attention.step(row, b, position=b.length, diagnostics=diagnostics)
        if diagnostics:
            for key in ('selected_ids', 'cell_scores', 'block_scores', 'tail_start'):
                np.testing.assert_array_equal(asnumpy(actual[1][key]), asnumpy(expected[1][key]))
            actual, expected = actual[0], expected[0]
        np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
        assert a.length == b.length
        for name in ('keys', 'values', 'raw_index', 'pooled'):
            np.testing.assert_array_equal(asnumpy(getattr(a, name)), asnumpy(getattr(b, name)))
    assert a.length == start + 5 and selections
    assert attention.config.tie_policy == 'ggml_cpu'


@pytest.mark.parametrize('tie_policy', ['ggml_cpu', 'strata'])
@pytest.mark.parametrize('policy', [None, 'ggml_cpu'])
def test_default_preserves_config_selection(monkeypatch, tie_policy, policy):
    attention = make_attention()
    attention.config = replace(attention.config, tie_policy=tie_policy)
    state, _ = seed_states(attention, 2051, 1)
    if policy is None:
        monkeypatch.delenv('MINI_LLM_QSA_DECODE_SELECT')
    else:
        monkeypatch.setenv('MINI_LLM_QSA_DECODE_SELECT', policy)
    calls = []
    original = qa.select_cells

    def observed(scores, width, chosen):
        calls.append(chosen)
        return original(scores, width, chosen)

    monkeypatch.setattr(qa, 'select_cells', observed)
    monkeypatch.setattr(native, 'block_select', forbidden)
    attention.step(xp.zeros(7, xp.float32), state, position=2051)
    assert calls == [tie_policy]


@pytest.mark.parametrize('policy', ['', '0', 'SOURCE', 'invalid'])
def test_invalid_policy_does_not_commit(monkeypatch, policy):
    attention = make_attention()
    state = attention.create_state(4)
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_SELECT', policy)
    with pytest.raises(ValueError, match='MINI_LLM_QSA_DECODE_SELECT'):
        attention.step(xp.zeros(7, xp.float32), state, position=0)
    assert state.length == 0


@pytest.mark.parametrize('change', [{'block_size': 2}, {'index_topk': 1024}])
def test_unsupported_geometry_rejected(monkeypatch, change):
    with pytest.raises(ValueError, match='block_size=4 and index_topk=2048'):
        qa._source_select_cells(xp.zeros(1024, xp.float32), 4096, replace(config(), **change))


@pytest.mark.parametrize('backend', ['numpy', 'unsupported', 'hip'])
def test_unsupported_backend_rejected(monkeypatch, backend):
    if backend == 'hip':
        monkeypatch.setattr(xp.cuda.runtime, 'is_hip', True)
    else:
        monkeypatch.setattr(qa, 'BACKEND_NAME', backend)
    with pytest.raises(NotImplementedError, match='requires CUDA/CuPy'):
        qa._source_select_cells(None, 4096, config())


def test_nan_and_invalid_shape_rejected_before_kernel(monkeypatch):
    monkeypatch.setattr(native, 'block_select', forbidden)
    with pytest.raises(ValueError, match='NaNs'):
        qa._source_select_cells(xp.full(1024, xp.nan, xp.float32), 4096, config())
    with pytest.raises(ValueError, match='causal blocks'):
        qa._source_select_cells(xp.zeros(1025, xp.float32), 4096, config())
    with pytest.raises(ValueError, match='INT32'):
        qa._source_select_cells(None, 2**31, config())
