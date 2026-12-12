"""Device-batched checks preserve source decode output and commit semantics."""
import numpy as np
import pytest

from mini_llm.backend import asnumpy, xp
from mini_llm.external import qwen4exp_attention as qa
from mini_llm.ops import finite_checks_gpu as checks
from test_source_qsa_decode import attention, arrays, cuda, ids_for, source, states


@pytest.mark.parametrize('start', [0, 2051, 4095, 8191, 16383])
def test_batched_validation_exact_continuation(monkeypatch, states, start):
    a = attention(xp)
    sync = states(a, 17408, start)
    batch = states(a, 17408, start)
    rows = xp.asarray(np.random.default_rng(981).normal(0, .1, (3, 16)), xp.float32)
    for row in rows:
        monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE', '0')
        expected = a.step(row, sync, position=sync.length)
        monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE', '1')
        with monkeypatch.context() as guard:
            def forbidden(*args, **kwargs):
                pytest.fail('batched source attention must not call synchronous finite checks')
            guard.setattr(checks, 'all_finite_gpu', forbidden)
            actual = a.step(row, batch, position=batch.length)
        np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
        assert batch.length == sync.length
        for name in ('keys', 'values', 'raw_index', 'pooled'):
            np.testing.assert_array_equal(asnumpy(getattr(batch, name)), asnumpy(getattr(sync, name)))


@pytest.mark.parametrize('kind', ['nan', 'range'])
def test_helper_device_status_retains_failure_without_host_fence(states, kind):
    a = attention(xp)
    state = states(a, 24, 5)
    owner = source.bind(a, state)
    q, qg, k, v = arrays()
    v.fill(xp.nan if kind == 'nan' else 65504*128)
    status = xp.zeros((), xp.uint32)
    owner.attend(state, q, qg, k, v, ids_for(6), validation_status=status)
    assert int(status.item()) != 0
    assert state.length == 5
    # A direct deferred caller owns rejection; the enclosing attention.step
    # performs this invalidation automatically before permitting continuation.
    owner.invalidate()
    assert owner.valid_length == 0


@pytest.mark.parametrize('start', [0, 2051, 4095])
def test_nonfinite_projection_cannot_commit_batched_state(monkeypatch, states, start):
    a = attention(xp)
    state = states(a, 4110, start)
    before = [asnumpy(getattr(state, name)).copy() for name in ('keys', 'values', 'raw_index', 'pooled')]
    original = a._project
    def poisoned(name, hidden, **kwargs):
        value = original(name, hidden, **kwargs)
        if name == 'value':
            value = value.copy()
            value.fill(xp.nan)
        return value
    monkeypatch.setattr(a, '_project', poisoned)
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE', '1')
    with pytest.raises(ValueError, match='finite'):
        a.step(xp.zeros(16, xp.float32), state, position=start)
    assert state.length == start
    assert state.gpu_kv.valid_length == 0
    for name, expected in zip(('keys', 'values', 'raw_index', 'pooled'), before):
        np.testing.assert_array_equal(asnumpy(getattr(state, name)), expected)


def test_deferred_selector_preserves_existing_error_status(monkeypatch):
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_SELECT', 'source')
    config = attention(xp).config
    scores = xp.ones(514, xp.float32)
    scores[0] = xp.nan
    status = xp.asarray(2, xp.uint32)
    ids = qa._source_select_cells(scores, 2053, config, validation_status=status)
    assert ids.shape == (2051,)
    assert int(status.item()) == 3
