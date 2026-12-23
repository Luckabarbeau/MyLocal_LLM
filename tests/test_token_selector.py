from types import SimpleNamespace
import numpy as np
import pytest

from mini_llm.generation import NativeGeneratorAdapter, GenerationSession
from mini_llm.token_selector import TokenSelector
from research.selector_training import build_dataset, fit, split


class Teacher:
    max_context = 12
    tokenizer = SimpleNamespace(encode=lambda text: [int(text)])

    def _get_eos_id(self):
        return 2

    def _ensure_inference_model(self, reset):
        assert reset
        self._state = {}
        self._inference_model = self

    def prefill(self, tokens, state):
        assert state is self._state and not state and tokens.dtype == np.int32
        state['used'] = True
        return np.log([[.6, .3, .1]])


def test_neural_selector_validation(tmp_path):
    from research.selector_training import evaluate
    session = GenerationSession(NativeGeneratorAdapter(Teacher()))
    data = build_dataset(session, ['0', '1'], candidates=3, horizon=2, samples=32)
    train, val = split(data)
    model = fit(data, train, hidden_units=8, target='search_best')
    path = tmp_path / 'mlp.npz'
    model.save(path)
    restored = TokenSelector.load(path)
    np.testing.assert_array_equal(restored.hidden, model.hidden)
    metrics = evaluate(restored, data, val)
    assert metrics['search_best']['mae'] < .1
    assert metrics['search_best']['regret'] == 0
    assert metrics['search_best']['agreement'] == 1


def test_frozen_targets_and_split():
    session = GenerationSession(NativeGeneratorAdapter(Teacher()))
    data = build_dataset(session, ['0', '1', '0'], candidates=3, horizon=2, samples=64)
    assert data['ids'].tolist() == [[0, 1, 2]] * 2
    np.testing.assert_allclose(data['search_best'][:, :2], np.log(.6))
    assert np.all(data['expectation'][:, :2] < np.log(.6))
    for target in ('expectation', 'search_best'):
        assert not data[target][:, 2].any()
    train, val = split(data)
    assert sorted([*train, *val]) == [0, 1]


@pytest.mark.parametrize('target', ['expectation', 'search_best'])
def test_fit_and_reload(tmp_path, target):
    session = GenerationSession(NativeGeneratorAdapter(Teacher()))
    data = build_dataset(session, ['0', '1'], candidates=3, horizon=3)
    train, val = split(data)
    model = fit(data, train, target=target)
    data[target][val] = -100
    np.testing.assert_array_equal(fit(data, train, target=target).weights, model.weights)
    regression = fit(data, train, target=target, ranking_weight=0)
    assert not np.allclose(model.weights, regression.weights)
    path = tmp_path / 'selector'
    model.save(path)
    loaded = TokenSelector.load(path)
    assert loaded.target == target
    z = np.log([.6, .3, .1])
    pred = model.predict(z, [0, 1, 2], 3)
    assert pred[0] < pred[2] <= 0
    np.testing.assert_allclose(loaded.predict(z + 100, [2, 0, 0], 3), pred[[2, 0, 0]], atol=1e-10)
    np.testing.assert_array_equal(loaded.predict(z, [1, 0], 1), [0, 0])
    with pytest.raises(ValueError):
        loaded.predict(z[None], [0], 2)
    with pytest.raises(ValueError):
        loaded.predict(z, [-1], 2)
