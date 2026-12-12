"""Focused _qsa policy tests; GPU arithmetic is in test_source_qsa_chunk."""
from collections import Counter
from types import SimpleNamespace

import pytest

from mini_llm.backend import xp
from mini_llm.external.qwen4exp_prefill import _qsa
from mini_llm.ops import qsa_prefill_gpu, qsa_sparse_prefill_gpu, source_qsa_chunk


def fixture(start):
    counters = Counter(existing=17)
    model = SimpleNamespace(expert_executor=SimpleNamespace(counters=counters))
    attention = SimpleNamespace(config=SimpleNamespace(index_topk=2048, block_size=4))
    state = SimpleNamespace(length=start)
    return model, attention, state, counters


def forbidden(*args, **kwargs):
    raise AssertionError('unexpected QSA path')


@pytest.mark.parametrize('start', [0, 2050, 2053])
def test_enabled_dispatches_original_whole_chunk(monkeypatch, start):
    model, attention, state, counters = fixture(start)
    # Dispatch must not inspect geometry, slice hidden, or split at cell 2051.
    hidden = SimpleNamespace(shape=(5, 16))
    expected = object()
    calls = []
    def whole(m, layer, a, x, s):
        assert m is model and layer == 7 and a is attention
        assert x is hidden and s is state
        calls.append(s.length)
        s.length += x.shape[0]
        return expected
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_CHUNK', '1')
    monkeypatch.setattr(source_qsa_chunk, 'source_chunk', whole)
    monkeypatch.setattr(qsa_prefill_gpu, 'try_qsa_chunk', forbidden)
    monkeypatch.setattr(qsa_sparse_prefill_gpu, 'try_sparse_qsa_chunk', forbidden)
    attention.forward = forbidden
    assert _qsa(model, 7, attention, hidden, state) is expected
    assert calls == [start] and state.length == start+5
    assert counters == Counter(existing=17, qsa_prefill_source_chunk_calls=1,
                               qsa_prefill_source_chunk_rows=5)


@pytest.mark.parametrize('policy', [None, '0'])
def test_default_retains_legacy_split_and_counters(monkeypatch, policy):
    if policy is None:
        monkeypatch.delenv('MINI_LLM_QSA_SOURCE_CHUNK', raising=False)
    else:
        monkeypatch.setenv('MINI_LLM_QSA_SOURCE_CHUNK', policy)
    model, attention, state, counters = fixture(2050)
    hidden = xp.arange(5*16, dtype=xp.float32).reshape(5, 16)
    calls = []
    def prefix(m, layer, a, x, s):
        calls.append(('prefix', s.length, x.shape[0]))
        s.length += x.shape[0]
        return x+1
    def sparse(m, layer, a, x, s):
        calls.append(('sparse', s.length, x.shape[0]))
        s.length += x.shape[0]
        return x+2
    monkeypatch.setattr(source_qsa_chunk, 'source_chunk', forbidden)
    monkeypatch.setattr(qsa_prefill_gpu, 'try_qsa_chunk', prefix)
    monkeypatch.setattr(qsa_sparse_prefill_gpu, 'try_sparse_qsa_chunk', sparse)
    attention.forward = forbidden
    result = _qsa(model, 0, attention, hidden, state)
    assert bool(xp.all(result[:1] == hidden[:1]+1))
    assert bool(xp.all(result[1:] == hidden[1:]+2))
    assert calls == [('prefix', 2050, 1), ('sparse', 2051, 4)]
    assert state.length == 2055 and counters == Counter(existing=17)


@pytest.mark.parametrize('policy', ['', 'true', '2'])
def test_invalid_policy_is_explicit_error(monkeypatch, policy):
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_CHUNK', policy)
    model, attention, state, counters = fixture(0)
    monkeypatch.setattr(source_qsa_chunk, 'source_chunk', forbidden)
    monkeypatch.setattr(qsa_prefill_gpu, 'try_qsa_chunk', forbidden)
    with pytest.raises(ValueError, match='MINI_LLM_QSA_SOURCE_CHUNK must be 0 or 1'):
        _qsa(model, 0, attention, SimpleNamespace(shape=(5, 16)), state)
    assert counters == Counter(existing=17) and state.length == 0


def test_unsupported_source_propagates_without_fallback_or_success_counts(monkeypatch):
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_CHUNK', '1')
    model, attention, state, counters = fixture(0)
    def unsupported(*args):
        raise NotImplementedError('unsupported source geometry')
    monkeypatch.setattr(source_qsa_chunk, 'source_chunk', unsupported)
    monkeypatch.setattr(qsa_prefill_gpu, 'try_qsa_chunk', forbidden)
    monkeypatch.setattr(qsa_sparse_prefill_gpu, 'try_sparse_qsa_chunk', forbidden)
    attention.forward = forbidden
    with pytest.raises(NotImplementedError, match='unsupported source geometry'):
        _qsa(model, 0, attention, SimpleNamespace(shape=(5, 16)), state)
    assert counters == Counter(existing=17) and state.length == 0
