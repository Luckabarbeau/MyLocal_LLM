"""CPU-only scheduler envelope comparison contracts; no models are loaded."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import zipfile

import pytest

from benchmarks.reasoning_v2.compare import (
    build_report, digest, load_result, main, metadata, reference_diagnostics,
    report_html, write_report,
)
from benchmarks.reasoning_v2.statistics import paired_checkpoint_ci


def envelope(correct=False):
    cases = []
    for i in range(4):
        cases.append({'id': f'case{i}', 'family_id': f'family{i // 2}',
                      'category': 'arithmetic', 'difficulty': i % 2 + 1,
                      'expected': 'é', 'formal': {'kind': 'fixture'},
                      'question': '<script>prompt</script>', 'completion': 'Answer:',
                      'choices': ['é', 'no'], 'correct_choice': 0,
                      'completion_prompt': 'Answer:',
                      'completion_candidates': {
                          'scores': [{'sum_logprob': -6., 'mean_logprob': -3.,
                                      'token_ids': [1, 2], 'target_tokens': 2,
                                      'token_ranks': [4, 1], 'tokenization': 'joined'},
                                     {'sum_logprob': -7., 'mean_logprob': -7.,
                                      'token_ids': [3], 'target_tokens': 1}],
                          'mean_logprob': {'correct': True, 'correct_rank': 1}},
                      'open_free': {'prompt': '<script>prompt</script>\nAnswer:',
                                    'budget': 32, 'raw_text': '<img src=x onerror=alert(1)>',
                                    'generated_token_ids': [8], 'stop_reason': 'eos',
                                    'verification': {'correct': correct, 'status': 'correct' if correct else 'incorrect'}}})
    p = {'version': 3, 'tasks_sha256': 'bank', 'selected_case_ids': [c['id'] for c in cases],
         'modes': ['A', 'D'], 'max_context': 2048, 'max_new_tokens': 32,
         'sources': {'evaluate.py': 'frozen'}, 'fewshot_case_ids': [], 'explanation_case_ids': []}
    return {'status': 'complete', 'benchmark_type': 'reasoning_v2',
            'checkpoint_id': 'checkpoint', 'checkpoint_path': '/fixture/checkpoint',
            'optimizer_step': 42, 'supervised_tokens_total': 1000,
            'supervised_tokens_provenance': 'measured',
            'evaluation_identity': {'model': {'weights_sha256': 'weights'}},
            'results': {'family': 'reasoning_v2', 'domain': 'math', 'tier': 'fast',
                        'count': len(cases), 'tasks_sha256': 'bank', 'protocol': p,
                        'protocol_sha256': digest(p), 'tokenizer_identity': {'sha256': 'native'},
                        'cases': cases}}


def load(tmp_path, event=None, label='model', name='result.json'):
    path = tmp_path / name
    path.write_text(json.dumps(event or envelope()))
    return load_result(path, label)


def test_deterministic_paired_ci_uses_existing_helper(tmp_path):
    a = load(tmp_path, label='before')
    b = load(tmp_path, envelope(True), 'after', 'after.json')
    # Different native tokenizers must not invalidate semantic pairing.
    b['result']['tokenizer_identity'] = {'sha256': 'other'}
    expected = paired_checkpoint_ci(a['result'], b['result'], 'D', samples=70, seed=7)
    report = build_report([a, b], samples=70, seed=7)
    delta = next(p for p in report['paired'] if p['mode'] == 'D')
    assert {k: delta[k] for k in expected} == expected
    assert delta['estimate'] == delta['low'] == delta['high'] == 1
    assert build_report([a, b], samples=70, seed=7) == report
    assert delta['resampling_unit'] == 'family_id'


@pytest.mark.parametrize('change', ['budget', 'sources', 'tasks', 'modes', 'semantics', 'prompt', 'domain'])
def test_mismatch_rejected_no_pooling(tmp_path, change):
    a = load(tmp_path, label='a')
    b = deepcopy(a); b['label'] = 'b'
    r = b['result']
    if change in ('budget', 'sources', 'tasks', 'modes'):
        key = {'budget': 'max_new_tokens', 'sources': 'sources', 'tasks': 'tasks_sha256', 'modes': 'modes'}[change]
        r['protocol'][key] = 'different'
        r['protocol_sha256'] = digest(r['protocol'])
    elif change == 'semantics':
        r['cases'][0]['question'] = 'different'
    elif change == 'prompt':
        r['cases'][0]['open_free']['prompt'] = 'different'
    else:
        r['domain'] = 'logic'
    with pytest.raises(ValueError, match='mismatch'):
        build_report([a, b], samples=10)


@pytest.mark.parametrize('change', ['failed', 'summary', 'case', 'mode', 'verification', 'duplicate', 'hash'])
def test_incomplete_results_never_fabricated(tmp_path, change):
    event = envelope(); r = event['results']
    if change == 'failed':
        event['status'] = 'failed'
    elif change == 'summary':
        event = {'accuracy': 0.9, 'count': 300}
    elif change == 'case':
        r['cases'].pop(); r['count'] -= 1
    elif change == 'mode':
        del r['cases'][0]['open_free']
    elif change == 'verification':
        del r['cases'][0]['open_free']['verification']['correct']
    elif change == 'duplicate':
        r['cases'][1]['id'] = r['cases'][0]['id']
    else:
        r['protocol_sha256'] = 'bad'
    with pytest.raises(ValueError):
        load(tmp_path, event)


def test_inventory_exposure_and_escaped_outputs(tmp_path):
    run = load(tmp_path, label='=<script>model</script>')
    report = build_report([run], samples=10)
    assert report['model_count'] == 1 and report['paired'] == []
    info = report['inventory'][run['label']]
    assert info['parameter_count'] is None and info['training_tokens'] == 1000
    assert 'not a causal' in report['notice']
    text = report_html(report)
    assert '<script>' not in text and '<img src=x' not in text
    assert '&lt;script&gt;' in text and '&lt;img src=x' in text
    write_report(report, tmp_path / 'report')
    assert json.loads((tmp_path / 'report/comparison.json').read_text()) == report
    with (tmp_path / 'report/comparison.csv').open() as f:
        row = next(csv.DictReader(f))
    assert row['label'].startswith("'=") and row['parameter_count'] == 'unknown'
    assert any(r['grouping'] == 'difficulty' for r in report['rows'])
    generation = next(e for e in report['examples'] if e['mode'] == 'D')
    assert generation['evidence']['raw_text'] == '<img src=x onerror=alert(1)>'


def test_unknown_hf_exposure_zero_is_not_measured(tmp_path):
    event = envelope()
    event.update(supervised_tokens_total=0, supervised_tokens_provenance='unknown_local_model_exposure')
    run = load(tmp_path, event)
    assert metadata(run)['training_tokens'] is None
    manifest = {'local_path': '/fixture/checkpoint', 'parameters_actual_loaded': 123,
                'manifest_entry': {'commit': 'checkpoint', 'training_exposure': {
                    'actual_tokens': 25000, 'confidence': 'documented_step_product', 'source': 'citation'}}}
    info = metadata(run, manifest)
    assert info['parameter_count'] == 123 and info['training_tokens'] == 25000
    assert info['exposure_source'] == 'citation'
    manifest['manifest_entry']['commit'] = 'wrong'
    with pytest.raises(ValueError, match='identity mismatch'):
        metadata(run, manifest)


def test_reference_nll_utf8_uses_native_score_and_leading_space(tmp_path):
    run = load(tmp_path)
    ref = reference_diagnostics(run['result']['cases'][0])
    assert ref['reference_text'] == ' é' and ref['reference_utf8_bytes'] == 3
    assert ref['sequence_nll'] == 6 and ref['nll_per_reference_utf8_byte'] == 2
    assert ref['native_score']['mean_logprob'] == -3


def test_cli_inspect_zip_and_compare(tmp_path, capsys):
    event = envelope()
    archive = tmp_path / 'results.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('event/result.json', json.dumps(event))
    source = str(archive) + '::event/result.json'
    assert main(['inspect', '--result', source, '--case-id', 'case0']) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected['case'] == event['results']['cases'][0]
    assert 'token_ids' in inspected['reference']['native_score']
    assert main(['compare', '--result', source, '--label', 'model',
                 '--output-dir', str(tmp_path / 'out'), '--samples', '10']) == 0
    assert 'model' in capsys.readouterr().out
    assert (tmp_path / 'out/comparison.html').exists()


def test_single_checkpoint_two_domains_not_two_models(tmp_path):
    a = load(tmp_path)
    b = deepcopy(a); b['result']['domain'] = 'logic'
    report = build_report([a, b], samples=10)
    assert report['model_count'] == 1 and len(report['coverage']) == 2
    assert report['paired'] == []
    with pytest.raises(ValueError, match='duplicate'):
        build_report([a, a])
    b['event']['supervised_tokens_total'] += 1
    with pytest.raises(ValueError, match='one model/exposure'):
        build_report([a, b])
