import json
from types import SimpleNamespace

import pytest

from research.decoding_benchmark import STRATEGIES, main, run_benchmark


@pytest.fixture
def model():
    calls = []

    class Session:
        def stream(self, prompt, **kwargs):
            assert not hasattr(self, 'decisions')
            calls.append((prompt, kwargs))
            self.generated_ids = []
            self.decisions = []
            yield {'kind': 'prefill', 'count': 5}
            if prompt == 'long':
                self.generated_ids.extend([7, 7])
                for _ in self.generated_ids:
                    self.decisions.append(dict(logp=-1., rank=2, explored=3,
                                               evaluated_tokens=9, depth=3, pruned=2,
                                               score=-1., greedy_score=-1.5))
                    yield {'kind': 'content', 'text': 'a'}
            self.decisions.append(dict(logp=-0.5, rank=1, explored=0,
                                       evaluated_tokens=0, depth=1, pruned=0,
                                       score=None, greedy_score=None))
            yield {'kind': 'done', 'reason': 'stop', 'count': len(self.generated_ids)}

    return SimpleNamespace(session=Session, calls=calls)


PROMPTS = [{'id': 'a', 'prompt': 'long'}, {'id': 'b', 'prompt': 'short'}]


def test_matched_trials_and_eos_weighting(model):
    def run():
        return run_benchmark(model, PROMPTS, strategies=STRATEGIES, seeds=[5, 8],
                             selector_checkpoint='fixture', max_tokens=7, temperature=.6,
                             lookahead_depth=2, root_candidates=5, branch_width=3,
                             beam_width=6, clock=iter(range(64)).__next__)

    report = run()
    assert model.calls == [(p['prompt'], dict(seed=seed, decoding_strategy=s,
                            selector_checkpoint='fixture', max_tokens=7, temperature=.6,
                            lookahead_depth=2, root_candidates=5, branch_width=3, beam_width=6))
                           for p in PROMPTS for seed in (5, 8) for s in STRATEGIES]
    assert report == run()
    assert report['runs'][0]['text'] == 'aa'
    assert report['runs'][-1]['metrics']['mean_score_gain'] is None
    for metrics in report['summary'].values():
        assert metrics == dict(requests=4, tokens=8, seconds=4, tokens_per_second=2,
                               ms_per_token=500, total_logp=-6, mean_logp=-.75,
                               mean_rank=1.5, non_greedy_rate=.5, mean_depth=2,
                               scored_pairs=4, mean_score_gain=.5, repeat_token_rate=.5,
                               explored=12, evaluated_tokens=36, pruned=8)


def test_missing_selector(model):
    with pytest.raises(ValueError, match='selector'):
        run_benchmark(model, PROMPTS, strategies=['hybrid'])
    assert not model.calls


def test_cpu_cli(model, monkeypatch, tmp_path):
    import mini_llm

    def load(path, *, backend, device):
        assert (path, backend, device) == ('fixture', 'numpy', 'cpu')
        return model

    monkeypatch.setattr(mini_llm.Model, 'load', staticmethod(load))
    bank = tmp_path / 'bank.json'
    bank.write_text(json.dumps({'prompts': PROMPTS}))
    output = tmp_path / 'result.json'
    main(['--checkpoint', 'fixture', '--prompts', str(bank), '--output', str(output),
          '--strategies', 'sampling', '--seeds', '17'])
    report = json.loads(output.read_text())
    assert report['runtime']['device'] == 'cpu'
    assert report['summary']['sampling']['tokens'] == 4
    assert report['seeds'] == [17]
