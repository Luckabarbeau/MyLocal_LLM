import json
from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.generation import NativeGeneratorAdapter
from research.model_d.phase2_teacher import _collect_dev, annotate, collect, estimates, prefill_with_residual


class Engine:
    is_model_d = True
    vocab_size = 4
    table = np.arange(8, dtype=np.float32).reshape(4, 2)
    transition = np.array([[.1, .2, .3, .4], [.4, .1, .4, .1],
                           [.2, .2, .1, .5], [.3, .4, .2, .1]])

    def __init__(self):
        self.final_norm = SimpleNamespace(forward=lambda x: x * 2)
        self.calls = []

    def _embedding_lookup(self, ids):
        return self.table[ids]

    def create_generation_state(self, batch, length):
        return SimpleNamespace(length=0, model_d_layer_caches=[], has_capacity=lambda n: n <= 8)

    def prefill(self, ids, state):
        self.calls.append(ids.shape)
        state.length += ids.shape[1]
        self.final_norm.forward(self.table[ids])
        return 1000 + np.log(self.transition[ids[:, -1]])


def test_native_sampled_teacher(monkeypatch):
    monkeypatch.delenv('MINI_LLM_MODEL_D_SUFFIX_ATTENTION', raising=False)
    engine = Engine()
    live = engine.create_generation_state(1, 10)
    adapter = NativeGeneratorAdapter(SimpleNamespace(_inference_model=engine, _state=live,
                                                      max_context=10, _get_eos_id=lambda: 3))
    original = engine.final_norm.forward
    logits = prefill_with_residual(adapter, [2, 0], live)
    assert engine.final_norm.forward is original
    opts = dict(width=2, samples=512, horizon=3, seed=77)
    r = collect(adapter, logits, **opts)
    assert all(isinstance(v, np.ndarray) for v in r.values())
    assert engine.calls == [(1, 2), (2, 1), (1024, 2), (1024, 3)]
    assert live.length == 2 and r['target_kind'] == 'sampled'
    np.testing.assert_array_equal(r['ids'], [3, 2])
    np.testing.assert_array_equal(r['root_logits'], logits[0])
    np.testing.assert_array_equal(r['logits'], logits[0, [3, 2]])
    np.testing.assert_allclose(r['probabilities'], [.4, .3])
    np.testing.assert_allclose(r['candidate_mass'], .7)
    p = engine.transition[0]
    np.testing.assert_allclose(r['entropy'], -p @ np.log(p))
    np.testing.assert_array_equal(r['embeddings'], engine.table[[3, 2]])
    np.testing.assert_array_equal(r['final_residual'], engine.table[0])
    paths = r['paths']
    assert paths.shape == (2, 512, 4)
    assert (paths[:, :, 0] == r['ids'][:, None]).all()
    assert (paths[0] == 3).all() and (r['scores'][0] == 0).all()
    freq = np.bincount(paths[1, :, 1], minlength=4) / 512
    np.testing.assert_allclose(freq, engine.transition[2], atol=.07)
    finished = np.logical_or.accumulate(paths[..., :-1] == 3, axis=-1)
    assert (paths[..., 1:][finished] == 3).all()
    assert (r['future_log_probs'][finished] == 0).all()
    logs = np.log(engine.transition[paths[..., :-1], paths[..., 1:]])
    logs[finished] = 0
    np.testing.assert_allclose(r['future_log_probs'], logs)
    scores = logs.sum(axis=2)
    np.testing.assert_allclose(r['scores'], scores)
    for key, op in [('expectation', np.mean), ('variance', np.var), ('max', np.max)]:
        np.testing.assert_allclose(r[key], op(scores, axis=1))
    np.testing.assert_array_equal(collect(adapter, logits, **opts)['paths'], paths)
    assert not collect(adapter, logits.copy(), **opts)['final_residual'].size
    labeled = annotate(r, candidate_correct=[False, True], path_correct=paths[..., -1] == 0)
    assert 'candidate_correct' not in r and labeled['candidate_correct'][1]
    np.testing.assert_array_equal(labeled['path_correct'], paths[..., -1] == 0)
    with pytest.raises(ValueError):
        annotate(r, path_correct=[True, False])
    for invalid in (dict(width=5), dict(horizon=9), dict(samples=0)):
        with pytest.raises(ValueError):
            collect(adapter, logits, **(opts | invalid))


def test_dev_archives(tmp_path, monkeypatch):
    from research.model_d.phase2_bank import cases

    monkeypatch.delenv('MINI_LLM_MODEL_D_SUFFIX_ATTENTION', raising=False)
    engine = Engine()
    engine.vocab_size = 10
    engine.table = np.arange(20, dtype=np.float32).reshape(10, 2)
    engine.transition = np.full((10, 10), .1)
    generator = SimpleNamespace(_inference_model=engine, max_context=10, _get_eos_id=lambda: 3,
                                tokenizer=SimpleNamespace(encode=lambda text: [2, 0]))
    generator._ensure_inference_model = lambda reset: setattr(
        generator, '_state', engine.create_generation_state(1, 10))
    adapter = NativeGeneratorAdapter(generator)
    metadata = dict(checkpoint='/frozen/model_D', step=123, backend='numpy')
    _collect_dev(adapter, tmp_path, **metadata)
    dev = cases('dev')
    assert {p.stem for p in tmp_path.glob('*.npz')} == {case['id'] for case in dev}
    path = tmp_path / (dev[0]['id'] + '.npz')
    with np.load(path, allow_pickle=False) as record:
        assert json.loads(record['case_json'].item()) == dev[0]
        for key, value in metadata.items():
            assert record[key] == value
        assert record['decision_index'] == 0 and record['seed'] == 42
        assert record['paths'].shape == (10, 16, 5)
        assert record['future_log_probs'].shape == (10, 16, 4)
        np.testing.assert_array_equal(record['prompt_ids'], [2, 0])
        np.testing.assert_array_equal(record['final_residual'], engine.table[0])
        for key, value in estimates(record['scores']).items():
            np.testing.assert_array_equal(record['estimate_' + key], value)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        _collect_dev(adapter, tmp_path, **metadata)
    assert path.read_bytes() == before


def test_estimates():
    x = np.array([[0., 4., 2.], [-10005., -10001., -10003.]])
    e = estimates(x, temperature=2, alpha=.25)
    for key, expected in [('max', 4), ('mean', 2), ('median', 2), ('best_n_mean', 3),
                          ('risk_adjusted', 2 - .25 * np.sqrt(8 / 3)),
                          ('logmeanexp', 2 * np.log((1 + np.exp(2) + np.e) / 3))]:
        np.testing.assert_allclose(e[key], [expected, expected - 10005])
    for v in estimates([[3]]).values():
        np.testing.assert_array_equal(v, [3])
    for bad in ([], [[]], [[np.nan]]):
        with pytest.raises(ValueError):
            estimates(bad)
    with pytest.raises(ValueError):
        estimates(x, temperature=0)
