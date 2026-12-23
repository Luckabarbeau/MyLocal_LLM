"""0094: generation must match the established fast CUDA graph benchmark."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import live_suite


ROOT = Path(__file__).resolve().parents[1]


def test_full_generation_matches_production_cli():
    suite = json.loads((ROOT / 'benchmarks/configs/foundation_capabilities_0094_fast_generation.json').read_text())
    entries = [b for b in suite['benchmarks'] if b['id'] == 'generation_full']
    assert len(entries) == 1
    p = entries[0]['parameters']
    assert p['prompt_suite'] == 'benchmarks/generation_prompts_v1.json'
    assert 'prompt_ids' not in p
    assert p['seeds'] == [42, 123, 879]
    assert p['strategies'] == ['greedy', 'top-k']
    assert p['max_new_tokens'] == 128
    assert p['max_context'] == 512
    assert p['top_k'] == 40
    assert p['temperature'] == 0.8
    assert p['use_kv_cache'] is True
    assert p['require_native_cuda_graph_decode'] is True
    assert p['print_generations'] is True
    prompts = json.loads((ROOT / p['prompt_suite']).read_text())['prompts']
    assert len(prompts) * len(p['seeds']) * len(p['strategies']) == 144
    live_suite.LiveBenchmarkScheduler(suite, object(), 0,
        suite_path=ROOT / 'benchmarks/configs/foundation_capabilities_0094_fast_generation.json')


def test_model_d_live_lookahead_suite(tmp_path):
    from mini_llm.backend import BACKEND_NAME
    if BACKEND_NAME != 'numpy':
        pytest.skip('CPU live scheduler contract')
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from test_model_d import _tiny

    configs = ROOT / 'benchmarks/configs'
    path = configs / 'foundation_capabilities_0097_model_d_8k.json'
    suite = json.loads(path.read_text())
    assert suite['output_root'] == './benchmarks/results/model_d_8k_500m'
    entry = next(b for b in suite['benchmarks'] if b['id'] == 'generation_quick')
    params = entry['parameters']
    assert params['strategies'] == ['greedy', 'top-k', 'lookahead']
    assert params['lookahead']['model_d_shared_prefix']
    assert params['lookahead']['ngram_penalty'] == 2.0
    assert len(params['prompt_ids']) == 5
    assert params['top_k'] == 40 and params['max_new_tokens'] == 128
    assert entry['every_supervised_tokens'] == 500_000_000

    model = DecoderLanguageModel(_tiny(), rng_seed=42, dtype='float64')
    tokenizer = SimpleNamespace(eos_token='eos', encode=lambda text: [0] if text == 'eos' else [1, 2, 3],
                                decode=lambda ids: str(list(ids)))
    params.update(prompt_suite=str(ROOT / params['prompt_suite']), max_new_tokens=4, max_context=32)
    baseline = live_suite.run_generation(model, tokenizer, **dict(params, strategies=['greedy', 'top-k'], lookahead=None))
    suite.update(benchmarks=[entry], output_root=str(tmp_path))
    previous = suite['previous_suite_hash']
    old_path = tmp_path / f'scheduler_{previous}.json'
    old_state = dict(suite_hash=previous, pending={'generation_quick': {}},
                     next_due={'generation_quick': dict(unit='supervised_tokens', value=17_500_000_000)})
    old_path.write_text(json.dumps(old_state))
    with pytest.raises(ValueError, match='pending benchmarks'):
        live_suite.LiveBenchmarkScheduler(suite, tokenizer, 17_500_000_001, suite_path=path)
    old_state['pending'] = {}
    old_path.write_text(json.dumps(old_state))
    old_event = tmp_path / 'step_0' / 'generation_quick' / 'result.json'
    old_event.parent.mkdir(parents=True)
    old_event.write_text(json.dumps(dict(suite_hash=previous, status='complete', optimizer_step=0,
                                        benchmark_id='generation_quick', benchmark_type='generation')))
    scheduler = live_suite.LiveBenchmarkScheduler(suite, tokenizer, 17_500_000_001, suite_path=path)
    assert scheduler.next_due[entry['id']]['value'] == 17_500_000_000
    trainer = SimpleNamespace(model=model, step=1, supervised_tokens_total=17_500_000_001,
                              supervised_tokens_provenance='measured')
    scheduler.resume_before_training(trainer)
    assert json.loads(old_path.read_text()) == old_state
    csv = (tmp_path / 'metrics.csv').read_text()
    assert previous in csv and scheduler.config_hash in csv
    event, = set(tmp_path.glob('step_*/**/result.json')) - {old_event}
    result = json.loads(event.read_text())['results']
    assert result['timing']['generations'] == 15
    assert {k: v['count'] for k, v in result['summary']['by_strategy'].items()} == {
        'greedy': 5, 'top-k': 5, 'lookahead': 5}
    assert [r['generated_token_ids'] for r in result['records'] if r['decoding']['strategy'] != 'lookahead'] == [
        r['generated_token_ids'] for r in baseline['records']]
    for record in result['records'][2::3]:
        assert record['decoding']['lookahead'] == params['lookahead']
        assert record['decoding']['temperature'] is None
    resumed = live_suite.LiveBenchmarkScheduler(suite, tokenizer, trainer.supervised_tokens_total, suite_path=path)
    assert resumed.next_due[entry['id']]['value'] == 18_000_000_000
    assert not resumed.pending


def test_live_generation_passes_context_and_logging(monkeypatch, tmp_path, capsys):
    path = tmp_path / 'prompts.json'
    path.write_text(json.dumps({'prompts': [{'id':'a', 'prompt': 'Once upon a time', 'domain':'story', 'length':'short', 'topic':'fiction', 'format':'prose'}]}))
    fake = SimpleNamespace()
    fake.calls = []
    fake._state = SimpleNamespace(_native_cuda_graph=object())
    def generate(**kwargs):
        fake.calls.append(kwargs)
        return 'story', {'generated_token_ids':[5,6], 'eos_token_id':7,
                         'total_time_s':0.5,'tokens_per_sec':4.0}
    fake.generate = generate
    contexts = []
    def mock_generator(model, tokenizer, *, max_context=None):
        contexts.append(max_context)
        return fake
    monkeypatch.setattr(live_suite, '_generator', mock_generator)
    result = live_suite.run_generation(object(), object(), prompt_suite=path,
        seeds=[42,123,879], strategies=['greedy','top-k'], max_context=512)
    assert contexts == [512]
    assert len(result['records']) == 6
    assert [c['seed'] for c in fake.calls] == [42,42,123,123,879,879]
    assert all(c['use_kv_cache'] and c['log_speed'] for c in fake.calls)
    assert result['records'][0]['timing']['tokens_per_sec'] == 4.0
    assert result['records'][0]['timing']['native_cuda_graph_decode'] is True
    assert result['timing']['generated_tokens'] == 12
    assert result['timing']['decode_tokens_per_sec'] == 4.0
    assert result['timing']['request_tokens_per_sec'] == 4.0
    assert result['timing']['native_cuda_graph_generations'] == 6
    output = capsys.readouterr().out
    assert output.count('Speed prompt=') == 6
    assert 'Speed prompt=a seed=42 strategy=greedy tokens=2' in output
    assert 'decode=0.00 tok/s' in output
    assert 'request=4.00 tok/s' in output
    assert 'native_graph=yes' in output


def test_generation_speed_output_includes_decode_and_graph_count(capsys):
    live_suite._print_generation_speed('generation_full', {'timing': {
        'decode_tokens_per_sec': 620.25,
        'request_tokens_per_sec': 81.5,
        'prefill_time_s': 0.343,
        'native_cuda_graph_generations': 144,
        'generations': 144,
    }})
    output = capsys.readouterr().out
    assert 'decode=620.25 tok/s' in output
    assert 'request=81.50 tok/s' in output
    assert 'native_graph=144/144' in output


def test_graph_requirement_refuses_slow_cpu_fallback(tmp_path):
    path = tmp_path / 'prompts.json'
    path.write_text(json.dumps({'prompts': [{'id':'a', 'prompt': 'hello', 'domain':'story', 'length':'short', 'topic':'fiction', 'format':'prose'}]}))
    with pytest.raises(RuntimeError, match='MINI_LLM_BACKEND=cupy'):
        live_suite.run_generation(object(), object(), prompt_suite=path,
            require_native_cuda_graph_decode=True)


def test_preferred_graph_allows_unsupported_fallback(monkeypatch):
    import os
    monkeypatch.delenv('MINI_LLM_NATIVE_CUDA_GRAPH_DECODE', raising=False)
    monkeypatch.setenv('MINI_LLM_NATIVE_CUDA_GRAPH_DECODE_STRICT', '1')
    from benchmarks.live_suite import _strict_graph_decode_for_generation
    with _strict_graph_decode_for_generation(False, True):
        assert os.environ['MINI_LLM_NATIVE_CUDA_GRAPH_DECODE'] == '1'
        assert os.environ['MINI_LLM_NATIVE_CUDA_GRAPH_DECODE_STRICT'] == '0'
    assert 'MINI_LLM_NATIVE_CUDA_GRAPH_DECODE' not in os.environ
    assert os.environ['MINI_LLM_NATIVE_CUDA_GRAPH_DECODE_STRICT'] == '1'


def test_scoped_graph_flags_restored(monkeypatch):
    import os
    monkeypatch.delenv('MINI_LLM_NATIVE_CUDA_GRAPH_DECODE', raising=False)
    monkeypatch.setenv('MINI_LLM_NATIVE_CUDA_GRAPH_DECODE_STRICT', '0')
    from benchmarks.live_suite import _strict_graph_decode_for_generation
    try:
        with _strict_graph_decode_for_generation(True):
            assert os.environ['MINI_LLM_NATIVE_CUDA_GRAPH_DECODE'] == '1'
            assert os.environ['MINI_LLM_NATIVE_CUDA_GRAPH_DECODE_STRICT'] == '1'
    except RuntimeError as exc:
        # CPU backend intentionally cannot satisfy the graph requirement.
        assert 'MINI_LLM_BACKEND=cupy' in str(exc)
    assert 'MINI_LLM_NATIVE_CUDA_GRAPH_DECODE' not in os.environ
    assert os.environ['MINI_LLM_NATIVE_CUDA_GRAPH_DECODE_STRICT'] == '0'
