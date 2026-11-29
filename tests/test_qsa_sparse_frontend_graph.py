"""Runtime-position QSA frontend capture is independent of sparse selection."""
import numpy as np
import pytest

from mini_llm.backend import asnumpy, xp
from test_source_qsa_decode import attention, cuda, states


@pytest.mark.parametrize('start', [2051, 4095, 8191, 16383])
def test_sparse_frontend_exact_state_and_runtime_position(monkeypatch, states, start):
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '1')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE', '1')
    a = attention(xp)
    assert a._frontend_graph_enabled
    eager = states(a, 17408, start)
    captured = states(a, 17408, start)
    rows = xp.asarray(np.random.default_rng(334).normal(0, .1, (3, 16)), xp.float32)
    for row in rows:
        monkeypatch.setenv('MINI_LLM_QSA_SPARSE_FRONTEND_GRAPH', '0')
        expected = a.step(row, eager, position=eager.length)
        monkeypatch.setenv('MINI_LLM_QSA_SPARSE_FRONTEND_GRAPH', '1')
        actual = a.step(row, captured, position=captured.length)
        np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
        assert eager.length == captured.length
        for name in ('keys', 'values', 'raw_index', 'pooled'):
            np.testing.assert_array_equal(asnumpy(getattr(eager, name)), asnumpy(getattr(captured, name)))
    assert a._frontend_graph.statistics()['calls'] == 3
