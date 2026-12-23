import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.generation import GenerationSession

from mini_llm.decoding import (
    branching_search,
    exhaustive_search,
    greedy_rollout_search,
)


def _tree(table):
    def logits(prefix):
        key = tuple(prefix)
        return np.asarray(table[key], dtype=np.float64)
    return logits


@pytest.mark.parametrize('mode,gamma,scale', [('normalized', 1., 1.), ('discounted', .5, 1.5), ('cumulative', 1., 2.)])
def test_phase2_scores_and_trace(mode, gamma, scale):
    from mini_llm.decoding import SearchOptions
    stats = {}
    result = branching_search(lambda _: np.log([.8, .2]), (), horizon=3, stats=stats,
                              options=SearchOptions(scoring=mode, gamma=gamma, trace=True))
    assert result.score == pytest.approx((1 + scale) * np.log(.8))
    assert stats['levels'][-1]['winner'] == (0, 0, 0)
    assert dict(stats['edges'])[(0, 0)] == pytest.approx(np.log(.8))


def test_stability_commit_and_absorbing_eos():
    from mini_llm.decoding import SearchOptions
    stats = {}
    def predict(path):
        return np.log([.99, .01] if len(path) < 2 else [.6, .4])
    result = branching_search(predict, (), horizon=5, stats=stats,
                              options=SearchOptions(progressive_margin=.5, trace=True))
    assert result.tokens == (0, 0) and stats['stop_search'] == 'stable'
    branching_search(predict, (), horizon=3, stats=stats, options=SearchOptions(commit_probability=.98))
    assert stats['supported_commit'] == 2
    eos = branching_search(predict, (), horizon=3, eos_ids=[0], options=SearchOptions(scoring='normalized'))
    assert eos.tokens == (0,) and eos.score == pytest.approx(np.log(.99))
    with pytest.raises(ValueError):
        SearchOptions(gamma=-.1)


def test_partition_order_matches_stable_sort():
    from mini_llm.decision_policy import _top_ids
    rng = np.random.default_rng(32)
    for size in (5, 32768):
        scores = rng.integers(-20, 20, size=size).astype(float)
        for k in (1, 2, 5, 10):
            np.testing.assert_array_equal(_top_ids(scores, k), np.argsort(-scores, kind='stable')[:k])


def test_horizon_one_and_zero_future_weight_are_greedy():
    fn = _tree({(): [2.0, 1.0], (0,): [0.0, 0.0]})
    for search in (exhaustive_search, greedy_rollout_search, branching_search):
        assert search(fn, (), horizon=1).tokens == (0,)
        assert search(fn, (), horizon=4, future_weight=0).tokens == (0,)


def test_exhaustive_finds_lower_probability_root_with_better_continuation():
    # P(0) > P(1), but token 1 has a much more likely continuation.
    fn = _tree({(): [1.1, 1.0], (0,): [0.0, 0.0], (1,): [5.0, 0.0]})
    result = exhaustive_search(fn, (), horizon=2)
    assert result.tokens == (1, 0)
    assert result.exact
    assert result.explored == 3


def test_greedy_rollouts_and_branching_match_exhaustive_on_small_tree():
    fn = _tree({
        (): [1.2, 0.9],
        (0,): [0.0, 0.3], (1,): [0.2, -0.1],
        (0, 0): [0.2, 0.0], (0, 1): [0.0, 0.4],
        (1, 0): [0.1, 0.5], (1, 1): [0.6, -0.2],
    })
    exact = exhaustive_search(fn, (), horizon=3)
    beam = branching_search(fn, (), horizon=3, root_candidates=2, beam_width=8)
    rollout = greedy_rollout_search(fn, (), horizon=3, root_candidates=2)
    assert beam.tokens == exact.tokens
    assert np.isclose(beam.score, exact.score)
    assert rollout.tokens[0] == exact.tokens[0]
    assert not beam.exact and not rollout.exact


def test_eos_terminates_continuation_and_is_scored():
    def logits(prefix):
        assert 0 not in prefix
        return [0.0, 2.0] if not prefix else [0.0, 0.0]

    result = exhaustive_search(logits, (), horizon=4, eos_ids={0})
    assert result.tokens == (1, 0)
    assert np.isclose(result.score, -np.log1p(np.exp(-2)) - np.log(2))


def test_prunes_only_below_finished_bound():
    def logits(prefix):
        assert not prefix
        return [0, 2]
    stats = {}
    assert branching_search(logits, (), horizon=4, eos_ids={1}, stats=stats).tokens == (1,)
    assert stats['pruned'] == 1


class Tree:
    context_length = 12
    stop_ids = set()

    def encode(self, prompt):
        return [2]

    def decode(self, ids):
        return ''.join(map(str, ids))

    def create_state(self, size):
        return []

    def prefill(self, ids, state):
        state.extend(ids)
        return np.array([1.1, 1.])

    def decode_one(self, token, state):
        state.append(token)
        return np.array([5., 0.]) if token else np.zeros(2)

    def branch_logits(self, prefixes):
        return np.stack([self.decode_one(p[-1], []) for p in prefixes])


@pytest.mark.skipif(BACKEND_NAME not in ('numpy', 'cupy'), reason='native search')
@pytest.mark.parametrize('values,cap,width,met', [([7, 0, 0, 0, 0], 5, 2, True),
    ([0] * 5, 5, 5, True), ([0] * 10, 5, 5, False), ([0] * 10, 10, 9, True)])
def test_mass_width(values, cap, width, met):
    from mini_llm.backend import xp

    class MassTree(Tree):
        def prefill(self, ids, state):
            return xp.asarray(values, dtype=xp.float32)

        def branch_logits(self, prefixes):
            self.batch = [p[-1] for p in prefixes]
            return xp.zeros((len(prefixes), len(values)), dtype=xp.float32)

        def decode_one(self, token, state):
            return self.prefill([], state)

    session = GenerationSession(MassTree())
    opts = dict(max_tokens=2, decoding_strategy='adaptive', root_probability_mass=.9,
                root_candidates=10, beam_width=cap, lookahead_depth=3)
    session.generate('x', **opts)
    assert session.model.batch == list(range(width))
    first, last = session.decisions
    assert first['root_width'] == first['explored'] == width
    assert first['mass_target_met'] is met
    assert first['root_mass'] == pytest.approx(np.exp(values[:width]).sum() / np.exp(values).sum())
    assert last['explored'] == 0
    with pytest.raises(ValueError, match='at least two'):
        session.generate('x', **dict(opts, beam_width=1))


@pytest.mark.skipif(BACKEND_NAME not in ('numpy', 'cupy'), reason='native search')
def test_ngram_cost_scores_and_branch_isolation():
    from mini_llm.backend import xp

    class RepeatTree(Tree):
        def encode(self, prompt):
            return [1, 0, 1, 0, 2]

        def prefill(self, ids, state):
            state.extend(ids)
            return xp.array([1.1, 1., -100.], dtype=xp.float32)

        def decode_one(self, token, state):
            state.append(token)
            return xp.array([5. if token else 0., 0., -100.], dtype=xp.float32)

        def branch_logits(self, prefixes):
            return xp.stack([self.decode_one(p[-1], []) for p in prefixes])

    session = GenerationSession(RepeatTree())
    opts = dict(max_tokens=2, decoding_strategy='lookahead', lookahead_depth=2,
                beam_width=2, root_candidates=2, branch_width=1, ngram_size=2)
    assert session.generate('x', **opts).token_ids == (1, 0)
    baseline = session.decisions[0]
    assert session.generate('x', ngram_penalty=.2, **opts).token_ids == (1, 0)
    assert session.decisions[0]['score'] == pytest.approx(baseline['score'] - .2, abs=1e-6)
    assert session.decisions[0]['logp'] == baseline['logp']
    assert session.generate('x', ngram_penalty=1., **opts).token_ids == (0, 0)
    assert session.generate('x', ngram_penalty=1., repetition_window=2, **opts).token_ids == (1, 0)
    session.model.stop_ids = {0}
    assert session.generate('x', ngram_penalty=10., **opts).reason == 'stop'
    with pytest.raises(ValueError, match='ngram_size'):
        session.generate('x', ngram_penalty=1., repetition_window=1, **opts)


@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU policy')
def test_only_committed_tokens_and_adaptive_budget():
    session = GenerationSession(Tree())
    for strategy in ('lookahead', 'rollout', 'beam', 'adaptive'):
        result = session.generate('x', max_tokens=2, decoding_strategy=strategy,
                                  temperature=100, beam_width=2, max_search_budget=2)
        assert result.token_ids == (1, 0)
        assert session.state == [2, 1]
        assert session.decisions[0]['explored'] == 2
    for options in ({'lookahead_depth': 1}, {'future_weight': 0},
                    {'adaptive_search': True, 'max_search_budget': 0}):
        result = session.generate('x', max_tokens=3, decoding_strategy='lookahead', **options)
        assert result.token_ids == (0, 0, 0)
    session.model.stop_ids = {1}
    result = session.generate('x', max_tokens=5, decoding_strategy='lookahead', commit_tokens=3)
    assert result.reason == 'stop' and result.token_ids == () and session.state == [2]


@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='Native CPU parity')
@pytest.mark.parametrize('family', ['B', 'D'])
def test_native_branch_isolation_and_pipeline(family, tmp_path, monkeypatch):
    from test_matrix_pool_dual_resolution_0102o import _tiny_model
    from test_model_d import _tiny
    from mini_llm import Model
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from research.decoding_benchmark import run_benchmark, STRATEGIES
    from research.selector_training import build_dataset, fit, split

    monkeypatch.setenv('MINI_LLM_DUAL_RESOLUTION_FAST_PROJECTIONS', '0')
    if family == 'B':
        _, native = _tiny_model()
    else:
        native = DecoderLanguageModel(_tiny(), rng_seed=42, dtype='float64')
        rng = np.random.default_rng(42)
        for block in native.blocks:
            w = block.conv.W_temporal
            w.data[...] = rng.normal(size=w.shape)

    class Tokenizer:
        eos_token = 'eos'

        def encode(self, text):
            return [0] if text == 'eos' else [1, 2, 3, 4, 5, 6, 7, int(text)]

        def decode(self, ids):
            return ','.join(map(str, ids))

    model = Model.wrap_native(native, tokenizer=Tokenizer())
    adapter = model.session().model
    state = adapter.create_state(12)
    prompt = adapter.encode('8')
    adapter.prefill(prompt, state)
    paths = [prompt + [i, 4] for i in (1, 2, 3)]
    batch = adapter.branch_logits(paths)
    if family == 'D':
        for length in (1, 3, 7, 8, 11, 17):
            state = adapter.create_state(32)
            base = list(range(1, length + 1))
            adapter.prefill(base, state)
            for depth in (1, 2, 5, 9):
                suffixes = rng.integers(1, 30, size=(3, depth)).tolist()
                reference = adapter.branch_logits([base + path for path in suffixes])
                actual = adapter.model_d_suffix_logits(suffixes)
                np.testing.assert_allclose(actual, reference, rtol=3e-11, atol=3e-12)
                assert state.length == length
            np.testing.assert_allclose(adapter.decode_one(3, state), adapter.branch_logits([base + [3]]),
                                       rtol=3e-11, atol=3e-12)
        session = model.session()
        options = dict(max_tokens=6, decoding_strategy='lookahead', lookahead_depth=4,
                       root_candidates=3, branch_width=2, beam_width=4)
        expected = session.generate('8', **options)
        replay = session.decisions
        assert session.generate('8', model_d_shared_prefix=True, **options) == expected
        assert sum(d['evaluated_tokens'] for d in session.decisions) < sum(d['evaluated_tokens'] for d in replay)
        assert [d['explored'] for d in session.decisions] == [d['explored'] for d in replay]
        state = adapter.create_state(12)
        adapter.prefill(prompt, state)
    for row, path in zip(batch, paths):
        ref = native.forward(np.array([path], dtype=np.int32), return_cache=False)
        np.testing.assert_allclose(row, ref[0, -1], rtol=3e-11, atol=3e-12)
    assert state.length == len(prompt)
    adapter.decode_one(2, state)
    np.testing.assert_allclose(adapter.decode_one(4, state)[0], batch[1], rtol=3e-11, atol=3e-12)
    data = build_dataset(model.session(), ['8', '9'], horizon=2, candidates=2,
                         samples=2, generated_steps=1, checkpoint_id=family)
    train, val = split(data)
    assert set(data['prefixes'][train]).isdisjoint(data['prefixes'][val])
    np.testing.assert_allclose(data['variance'], data['draws'].var(-1))
    path = tmp_path / 'selector.npz'
    fit(data, train).save(path)
    report = run_benchmark(model, [{'id': 'example', 'prompt': '8'}], strategies=STRATEGIES,
                           max_tokens=3, selector_checkpoint=path, root_candidates=2,
                           lookahead_depth=2, branch_width=1, beam_width=2)
    assert len(report['runs']) == 8
    assert report['summary']['learned']['explored'] == 0
    assert report['summary']['lookahead']['tokens'] <= 3
    model.generate('8', strategy='lookahead', max_new_tokens=2, root_candidates=2)
