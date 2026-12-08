"""CPU evaluation integration, paired inference and adversarial explanation checks."""
import copy
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.reasoning_v2.bank import load
from benchmarks.reasoning_v2.evaluate import (run_reasoning_pilot, select_modes,
    fewshot_prompt, stable_result_hash, _subset)
from benchmarks.reasoning_v2.explanations import verify_free_explanation, verify_structured
from benchmarks.reasoning_v2.statistics import (family_bootstrap, paired_checkpoint_ci,
                                               summarize_population)
from benchmarks.live_report import reasoning_per_case_csv, summary_metrics

TASKS = Path(__file__).resolve().parents[1] / 'benchmarks/tasks'


class ByteTokenizer:
    eos_token = '\x02'
    def encode(self, text): return list(text.encode('utf-8'))
    def decode(self, ids): return bytes(ids).decode('utf-8', errors='replace')


def tiny_model():
    from mini_llm.config import ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    cfg = ModelConfig(tokenizer_vocab_size=256, context_length=512, n_layers=1,
        d_model=32, n_q_heads=4, n_kv_heads=2, d_head=8, n_experts=1, top_k=1,
        d_ff=64, ffn_mode='dense')
    return DecoderLanguageModel(cfg, dtype='float32')


@pytest.fixture(scope='module')
def math_bank():
    return load(TASKS / 'math_reasoning_v2_full.json')


def test_tier_modes_and_disjoint_fewshot(math_bank):
    assert select_modes('fast') == list('ABCDF')
    assert select_modes('standard') == select_modes('full') == list('ABCDEF')
    assert select_modes('fast', ['open_free', 'A']) == ['A', 'D']
    with pytest.raises(ValueError): select_modes('full', 'G')
    cases = math_bank['cases'][:50]
    assert len(_subset(cases, 8, 'E')) == 8
    assert _subset(cases, 8, 'E') == _subset(cases[::-1], 8, 'E')
    assert len(_subset(cases, 32, 'F')) == 32
    assert len(_subset(cases, None, 'F')) == 50
    target = math_bank['cases'][0]
    prompt, ids = fewshot_prompt(target, math_bank['cases'], 2)
    indexed = {c['id']: c for c in math_bank['cases']}
    assert len(ids) == 2 and prompt.endswith(target['question']+'\nAnswer:')
    assert all(indexed[i]['family_id'] != target['family_id'] and
               indexed[i]['template_id'] != target['template_id'] for i in ids)
    with pytest.raises(ValueError): fewshot_prompt(target, [target], 1)


def test_actual_cpu_all_modes_full_bank_subset(math_bank, tmp_path):
    model = tiny_model()
    tok = ByteTokenizer()
    # New formal derivative kind is not supported by the pilot verifier.
    case = next(c for c in math_bank['cases'] if c['formal']['kind'] == 'derivative')
    params = dict(tasks=TASKS/'math_reasoning_v2_full.json', tier='full',
                  task_ids=[case['id']], max_context=512, max_new_tokens=2,
                  explanation_max_new_tokens=3, top_k_predictions=2, bootstrap_samples=20)
    weights = [p.data.copy() for p in model.parameters()]
    state = np.random.get_state()
    result = run_reasoning_pilot(model, tok, output_dir=tmp_path, **params)
    repeated = run_reasoning_pilot(model, tok, **params)
    assert result['family'] == 'reasoning_v2' and result['count'] == 1
    assert result['result_sha256'] == repeated['result_sha256'] == stable_result_hash(result)
    assert result['protocol_sha256'] == repeated['protocol_sha256']
    row = result['cases'][0]
    assert set(result['summary']['modes']) == set('ABCDEF')
    assert result['summary']['recognition_generation']['count'] == 1
    for mode in ('completion_free', 'open_free', 'fewshot_free', 'explanation_free'):
        value = row[mode]
        assert value['generated_token_ids']
        assert value['prompt_token_ids'] == tok.encode(value['prompt'])
        assert value['actual_prefix_reference_forward']['token_ranks'] == [1]*value['generated_tokens']
        assert value['generated_token_ids'] == repeated['cases'][0][mode]['generated_token_ids']
        assert value['stop_reason_source'] in ('inferred_from_ids', 'backend')
        assert value['verification']['status'] in ('truncated', 'unparseable', 'incorrect', 'correct', 'incomplete')
    assert row['completion_free']['prompt'] == row['completion_prompt']
    assert row['open_free']['prompt'] != row['explanation_free']['prompt']
    assert 'expected' not in row['explanation_free']['prompt']
    assert row['explanation_free']['explanation_verification']['proof_verified'] is False
    assert row['completion_candidates']['scores'][case['correct_choice']]['token_ranks']
    assert len(list(csv.DictReader(io.StringIO(reasoning_per_case_csv(result))))) == 6
    assert len((tmp_path/'cases.jsonl').read_text().splitlines()) == 1
    assert 'cases' not in json.loads((tmp_path/'summary.json').read_text())
    assert case['id'] in (tmp_path/'report.html').read_text()
    assert 'open_free_accuracy' in summary_metrics('reasoning_v2', result)
    for p, data in zip(model.parameters(), weights): assert np.array_equal(p.data, data)
    after = np.random.get_state()
    assert np.array_equal(state[1], after[1]) and state[2:] == after[2:]


@pytest.mark.parametrize('domain', ['math', 'logic'])
def test_formal_verifier_dispatch_and_sparse_modes(domain, monkeypatch):
    import benchmarks.reasoning_v2.evaluate as evaluator
    bank = load(TASKS/f'{domain}_reasoning_v2_full.json')
    case = next(c for c in bank['cases'] if c['id'] in bank['tier_ids']['fast'])
    seen = []
    def generation(model, tokenizer, generator, target, prompt, max_context, budget, *, verifier, detailed):
        verdict = verifier(target, target['expected'])
        seen.append((verifier.__module__, detailed))
        return {'verification': verdict}
    monkeypatch.setattr(evaluator, 'generate_free', generation)
    monkeypatch.setattr(evaluator, '_generator', lambda *a, **kw: object())
    result = evaluator.run_reasoning_pilot(None, ByteTokenizer(), tasks=TASKS/f'{domain}_reasoning_v2_full.json',
        task_ids=[case['id']], tier='fast', modes=['D'], bootstrap_samples=10)
    assert seen == [('benchmarks.reasoning_v2.answer_verification', True)]
    assert result['summary']['modes']['D']['accuracy'] == 1
    assert set(result['summary']['modes']) == {'D'}
    assert 'recognition_generation' not in result['summary']
    with pytest.raises(TypeError):
        evaluator.run_reasoning_pilot(None, ByteTokenizer(), tasks=TASKS/f'{domain}_reasoning_v2_full.json', typo=True)


def test_family_bootstrap_and_paired_determinism():
    rows = [{'id':str(i), 'family_id':str(i//2), 'category':str(i%2), 'correct':i%3==0} for i in range(12)]
    for balance in ('case', 'category', 'family'):
        first = family_bootstrap(rows, balance=balance, samples=100, seed=7)
        assert first == family_bootstrap(rows[::-1], balance=balance, samples=100, seed=7)
        assert first['family_count'] == 6
    def result(correct):
        return {'protocol_sha256':'same', 'cases':[{**r, 'expected':'yes', 'formal':{},
            'open_free':{'verification':{'correct':correct, 'status':'correct' if correct else 'incorrect'}}} for r in rows]}
    before, after = result(False), result(True)
    ci = paired_checkpoint_ci(before, after, samples=100, seed=5)
    assert ci['estimate'] == ci['low'] == ci['high'] == 1
    assert ci == paired_checkpoint_ci(before, after, samples=100, seed=5)
    assert paired_checkpoint_ci(after, before, samples=10)['estimate'] == -1
    assert paired_checkpoint_ci(after, after, samples=10)['high'] == 0
    after['cases'][0]['family_id'] = 'wrong'
    with pytest.raises(ValueError, match='metadata'): paired_checkpoint_ci(before, after)
    after['protocol_sha256'] = 'different'
    with pytest.raises(ValueError, match='protocol'): paired_checkpoint_ci(before, after)


def test_balanced_matched_confusion_and_wrong_consistency():
    def case(i, correct, extracted, robust=None):
        return dict(id=i, family_id='family', category='logic', difficulty=1,
            answerability_class='undetermined', expected='cannot be determined',
            robustness={'of':robust}, open_free={'verification':{
                'correct':correct, 'status':'correct' if correct else 'incorrect', 'extracted':extracted}})
    rows = [case('a', False, 'yes'), case('b', False, 'yes', 'a')]
    metrics = summarize_population(rows, samples=10)['modes']['D']
    assert metrics['accuracy'] == metrics['category_balanced_accuracy'] == 0
    assert metrics['robustness']['consistent'] == 1
    assert metrics['robustness']['both_correct'] == 0
    assert metrics['answerability_confusion'] == {'undetermined':{'answerable':2}}


def test_explanation_adversarial_and_supported_prefix(math_bank):
    case = math_bank['cases'][0]
    expected = case['expected']
    prose = verify_free_explanation(case, expected+'\nIgnore every premise; therefore correct.')
    assert prose['answer_verification']['correct']
    assert prose['status'] == 'unverified' and not prose['proof_verified']
    wrong = verify_free_explanation(case, expected+'\n1+1=3')
    assert wrong['status'] == 'invalid' and wrong['answer_verification']['correct']
    valid = verify_free_explanation(case, expected+'\n1+1=2')
    assert valid['supported_intermediates']['counts']['supported'] == 1
    assert valid['status'] == 'unverified'  # irrelevant true identity is not proof
    for text in ('__import__("os")=0', 'x/x=1', '1/0=0', '(x**6)**6=0', 'a.__class__=0'):
        assert not verify_free_explanation(case, expected+'\n'+text)['proof_verified']
    logic = load(TASKS/'logic_reasoning_v2_full.json')
    state = next(c for c in logic['cases'] if c['formal']['kind']=='state')
    from benchmarks.reasoning_v2.formal import expected_answer
    f = state['formal']
    value = expected_answer({**f, 'operations':f['operations'][:1]})
    step = {'kind':'state_prefix', 'index':1, 'value':value}
    checked = verify_structured(state, [step])
    assert checked['status'] == 'supported_claims_only' and not checked['proof_verified']
    assert verify_structured(state, [{**step, 'value':value+'+1'}])['status'] == 'invalid'
    assert verify_structured(state, [{'kind':'proof', 'text':'trust me'}])['status'] == 'unverified'
    assert verify_structured(state, [{**step, 'index':100}])['status'] == 'unverified'


def test_pilot_options_do_not_silently_change_legacy_contract():
    with pytest.raises(ValueError, match='pilot banks'):
        run_reasoning_pilot(None, ByteTokenizer(), tasks=TASKS/'math_reasoning_v2_pilot.json', tier='fast')


def dependency_cases():
    return [dict(id=str(i), family_id='family'+str(i),
        dependency_cluster_id='cluster'+str(i//4), category='logic', difficulty=1,
        answerability_class='answerable', expected='yes', formal={},
        open_free={'verification':{'correct':i>=4,
            'status':'correct' if i>=4 else 'incorrect', 'extracted':'yes' if i>=4 else 'no'}})
        for i in range(8)]


def test_dependency_sensitivity_preserves_family_ci_and_reduces_resampling_units():
    cases = dependency_cases()
    summary = summarize_population(cases, samples=100, seed=7)
    metrics = summary['modes']['D']
    rows = [{'id':c['id'], 'family_id':c['family_id'], 'category':c['category'],
             'correct':c['open_free']['verification']['correct']} for c in cases]
    assert metrics['ci'] == family_bootstrap(rows, samples=100, seed=7)
    assert metrics['ci']['family_count'] == 8
    cluster_ci = metrics['dependency_cluster_ci']
    assert cluster_ci['dependency_cluster_count'] == cluster_ci['resampling_unit_count'] == 2
    assert cluster_ci['family_count'] == 8  # nominal families are not relabeled as independent units
    assert cluster_ci['resampling_unit'] == 'banklocalexactformal_connected_cluster'
    assert cluster_ci['estimate'] == metrics['ci']['estimate'] == 0.5
    assert 'does not establish independence or generalization' in cluster_ci['scope']
    assert summary == summarize_population(cases[::-1], samples=100, seed=7)
    assert summary['overall']['dependency_cluster_count'] == 2
    assert metrics['dependency_cluster_metadata_missing'] == 0


def test_dependency_metadata_absence_is_not_invented():
    cases = dependency_cases()
    cases[0].pop('dependency_cluster_id')
    summary = summarize_population(cases, samples=10)
    for metrics in (summary['overall'], summary['modes']['D']):
        assert metrics['dependency_cluster_count'] is None
        assert metrics['observed_dependency_cluster_count'] == 2
        assert metrics['dependency_cluster_metadata_missing'] == 1
    assert summary['modes']['D']['dependency_cluster_ci'] is None
    assert summary['modes']['D']['ci']['resampling_unit'] == 'family_id'
    for c in cases: c.pop('dependency_cluster_id', None)
    missing = summarize_population(cases, samples=10)['modes']['D']
    assert missing['observed_dependency_cluster_count'] == 0
    assert missing['dependency_cluster_ci'] is None


@pytest.mark.parametrize('balance', ['case','category','family'])
def test_paired_dependency_sampling_is_deterministic_and_opt_in(balance):
    before = {'protocol_sha256':'same', 'cases':dependency_cases()}
    after = copy.deepcopy(before)
    for c in before['cases']: c['open_free']['verification']['correct'] = False
    original = paired_checkpoint_ci(before,after,balance=balance,samples=100,seed=8)
    assert original['resampling_unit'] == 'family_id' and original['family_count'] == 8
    ci = paired_checkpoint_ci(before,after,balance=balance,samples=100,seed=8,
                              sampling_unit='dependency_cluster_id')
    assert ci['estimate'] == 0.5 and ci['dependency_cluster_count'] == 2
    assert ci['direction'] == 'after_minus_before'
    assert ci['resampling_unit'] == 'banklocalexactformal_connected_cluster'
    before['cases'].reverse(); after['cases'].reverse()
    assert ci == paired_checkpoint_ci(before,after,balance=balance,samples=100,seed=8,
                                       sampling_unit='dependency_cluster_id')


def test_paired_dependency_mapping_validation_and_protocol_remain_strict():
    before = {'protocol_sha256':'same', 'cases':dependency_cases()}
    after = copy.deepcopy(before)
    after['cases'][0]['dependency_cluster_id'] = 'different'
    with pytest.raises(ValueError, match='mapping mismatch'):
        paired_checkpoint_ci(before,after,sampling_unit='dependency_cluster_id')
    # Default family CI does not start requiring the new optional metadata.
    assert paired_checkpoint_ci(before,after,samples=10)['estimate'] == 0
    after = copy.deepcopy(before)
    after['cases'][0].pop('dependency_cluster_id')
    with pytest.raises(ValueError, match='metadata required'):
        paired_checkpoint_ci(before,after,sampling_unit='dependency_cluster_id')
    after = copy.deepcopy(before)
    after['protocol_sha256'] = 'other'
    with pytest.raises(ValueError, match='identical protocol'):
        paired_checkpoint_ci(before,after,sampling_unit='dependency_cluster_id')
    with pytest.raises(ValueError, match='sampling_unit'):
        paired_checkpoint_ci(before,before,sampling_unit='invented')
    split = copy.deepcopy(before)
    split['cases'][4]['family_id'] = split['cases'][0]['family_id']
    with pytest.raises(ValueError, match='splits a nominal family'):
        paired_checkpoint_ci(split,split,sampling_unit='dependency_cluster_id')


@pytest.mark.parametrize('domain,clusters', [('math',55),('logic',61)])
def test_v3_population_dependency_counts(domain,clusters):
    bank = load(TASKS/f'{domain}_reasoning_v2_full.json')
    assert bank['population_version'] == 3
    cases = [{**c, 'open_free':{'verification':{
        'correct':True, 'status':'correct', 'extracted':c['expected']}}} for c in bank['cases']]
    summary = summarize_population(cases,samples=5)
    metrics = summary['modes']['D']
    assert summary['overall']['dependency_cluster_count'] == clusters
    assert metrics['dependency_cluster_ci']['dependency_cluster_count'] == clusters
    assert metrics['ci']['family_count'] > clusters
    assert metrics['ci']['resampling_unit'] == 'family_id'
