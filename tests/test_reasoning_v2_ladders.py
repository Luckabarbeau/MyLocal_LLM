"""Separate ladder bank, control semantics, and real tiny NumPy CPU decoding."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.reasoning_v2.bank import digest
from benchmarks.reasoning_v2.formal import expected_answer, verify_answer
from benchmarks.reasoning_v2.ladders import (
    build_ladders, validate_ladders, evaluate_ladders, summarize_ladders,
)
from benchmarks.reasoning_v2.controls import (
    STATIC_CONTROLS, MODEL_CONTROLS, audit_bank, tokenizer_audit,
    shortcut_prediction, control_case, evaluate_controls,
)


class ByteTokenizer:
    eos_token = '\x02'

    def encode(self, text):
        return list(text.encode('utf-8'))

    def decode(self, ids):
        return bytes(ids).decode('utf-8', errors='replace')


@pytest.fixture(scope='module')
def bank():
    return build_ladders()


def test_fixed_bank_formal_oracles_and_disjoint_population(bank):
    summary = validate_ladders(bank)
    assert summary['count'] == 192 and summary['families'] == 4
    assert bank == build_ladders()
    assert bank['cases_sha256'] == digest(bank['cases'])
    ids = {c['id'] for c in bank['cases']}
    assert len(ids) == 192
    tasks = Path(__file__).resolve().parents[1]/'benchmarks/tasks'
    for domain in ('math', 'logic'):
        population = json.loads((tasks/f'{domain}_reasoning_v2_full.json').read_text())
        assert ids.isdisjoint(c['id'] for c in population['cases'])
        assert {c['family_id'] for c in bank['cases']}.isdisjoint(c['family_id'] for c in population['cases'])
    for case in bank['cases']:
        assert expected_answer(case['formal']) == case['expected']
        assert verify_answer(case, case['expected'])['correct']
        assert case['choices'][case['correct_choice']] == case['expected']
        assert case['operation_count'] == (1 if case['track']=='independent' else case['stage'])
        assert case['completion'] == case['question']+'\nAnswer:'
    mutated = copy.deepcopy(bank)
    mutated['cases'][0]['expected'] = '999'
    with pytest.raises(ValueError, match='fixed'):
        validate_ladders(mutated)


def test_cumulative_is_original_problem_not_teacher_forcing(bank):
    for scenario in sorted({c['scenario_id'] for c in bank['cases']}):
        cumulative = sorted((c for c in bank['cases'] if c['scenario_id']==scenario and c['track']=='cumulative'), key=lambda c:c['stage'])
        independent = sorted((c for c in bank['cases'] if c['scenario_id']==scenario and c['track']=='independent'), key=lambda c:c['stage'])
        assert [c['stage'] for c in cumulative] == list(range(1, 7))
        for a, b in zip(cumulative, independent):
            assert a['expected'] == b['expected']
            if a['domain']=='logic':
                # Only original P0 facts and unreduced links; no later truth facts.
                constraints = a['formal']['constraints']
                assert all(x=='P0' or (x[0]=='not' and x[1]=='P0') or x[0]=='iff' for x in constraints)
                assert sum(isinstance(x, list) and x[0]=='iff' for x in constraints) == a['stage']
            else:
                assert a['formal']['expression'].count('(') == a['stage']
                assert b['formal']['expression'].count('(') == 1
        assert cumulative[-1]['stage'] == 6  # full original problem, not a separate solved prompt


def _observations(cases):
    rows = []
    for case in cases:
        generation_ok = case['stage'] != 3
        recognized = case['stage'] != 5
        rows.append({**case, 'recognition_sum': {'correct': recognized},
                     'recognition_mean': {'correct': recognized},
                     'generation': {'correct': generation_ok, 'status': 'correct' if generation_ok else 'unparseable'}})
    return rows


def test_metrics_first_failure_prefix_complete_and_partial(bank):
    summary = summarize_ladders(_observations(bank['cases']))
    for track in ('independent', 'cumulative'):
        result = summary[track]
        generation = result['generation']
        assert generation['complete_ladder_count'] == 16
        assert generation['complete_ladder_accuracy'] == 0
        assert generation['mean_passed_prefix'] == 2
        assert generation['stage_accuracy']['3'] == 0
        assert generation['stage_accuracy']['6'] == 1
        assert all(s['first_failed_stage']==3 for s in generation['ladders'])
        assert result['recognition_mean']['mean_passed_prefix'] == 4
        assert result['recognition_generation'] == {'both':64, 'recognition_only':16, 'generation_only':16}
        assert result['generation_failure_types'] == {'unparseable':16}
    partial = summarize_ladders(_observations(bank['cases'][:1]))['independent']['generation']
    assert partial['complete_ladder_count'] == 0 and partial['complete_ladder_accuracy'] is None
    duplicates = _observations([bank['cases'][0], bank['cases'][0]])
    with pytest.raises(ValueError, match='Duplicate'):
        summarize_ladders(duplicates)


def test_static_controls_deterministic_order_independent_and_coverage(bank):
    before = digest(bank)
    first = audit_bank(bank, tokenizer=ByteTokenizer())
    assert digest(bank) == before
    repeated = audit_bank({**bank, 'cases':list(reversed(bank['cases']))})
    assert first['baselines'] == repeated['baselines']
    assert first['family_correlations'] == repeated['family_correlations']
    assert set(first['baselines']) == set(STATIC_CONTROLS)
    assert first['baselines']['first']['accuracy'] == 0.25
    assert first['baselines']['last']['accuracy'] == 0.25
    assert first['baselines']['always_unknown']['accuracy'] == 0.125
    assert first['baselines']['first_mentioned_entity']['coverage'] == 0.5
    assert first['baselines']['first_mentioned_entity']['accuracy'] == 0
    assert first['tokenizer_audit']['boundary_counts'] == {'joined': 768}
    assert first['tokenizer_audit']['shortest_token_accuracy'] is not None
    assert first['family_count'] == 4
    case = {**bank['cases'][0], 'question':'Bob then Alice then Bob.',
            'formal': {'entities':['Alice', 'Bob']}}
    assert shortcut_prediction(case, 'first_mentioned_entity') == 'Bob'
    assert shortcut_prediction(case, 'last_mentioned_entity') == 'Bob'
    with pytest.raises(ValueError):
        shortcut_prediction(case, 'unsupported')


def test_tokenizer_boundary_fallback(bank):
    class MergingTokenizer(ByteTokenizer):
        def encode(self, text):
            return super().encode(text.replace(': ', '~'))
    result = tokenizer_audit(bank['cases'][:2], MergingTokenizer())
    assert result['boundary_counts'] == {'separate_boundary': 8}
    assert result['tokenizer']['kind'] == 'probe_sha256'


def test_valid_removed_and_invalid_shuffled_control_semantics(bank):
    case = next(c for c in bank['cases'] if c['domain']=='logic' and c['stage']==6 and c['track']=='cumulative')
    before = copy.deepcopy(case)
    removed, prompt, semantics = control_case(case, 'premise_removed')
    assert removed['expected'] == 'cannot be determined' != case['expected']
    assert removed['formal']['constraints'] == [] and '(none)' in prompt
    assert semantics == 'valid_recomputed_target_not_original_accuracy'
    shuffled, prompt, semantics = control_case(case, 'premise_shuffled')
    assert shuffled['formal']['constraints'] != case['formal']['constraints']
    assert expected_answer(shuffled['formal']) == case['expected']
    assert semantics == 'valid_truth_preserving_conjunction_permutation'
    assert control_case(case, 'premise_shuffled') == (shuffled, prompt, semantics)
    _, invalid_prompt, semantics = control_case(case, 'invalid_shuffled_words')
    assert semantics == 'invalid_no_accuracy_target'
    assert invalid_prompt != case['completion']
    assert case == before
    assert control_case(bank['cases'][0], 'premise_removed')[0] is None


def _tiny_model():
    from mini_llm.backend import BACKEND_NAME
    assert BACKEND_NAME == 'numpy', 'Run these tests with MINI_LLM_BACKEND=numpy'
    from mini_llm.config import ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    config = ModelConfig(tokenizer_vocab_size=256, context_length=1024, n_layers=1,
                         d_model=16, n_q_heads=2, n_kv_heads=1, d_head=8,
                         n_experts=1, top_k=1, d_ff=32, ffn_mode='dense')
    return DecoderLanguageModel(config, dtype='float32')


def test_actual_cpu_ladder_generation_fresh_state_and_reference_scores(bank, monkeypatch):
    from benchmarks.reasoning_v2 import evaluate as ev
    model, tok = _tiny_model(), ByteTokenizer()
    cases = [c for c in bank['cases'] if c['variant_id']==0 and c['category'] in ('affine', 'equivalence') and c['stage'] in (1, 6)]
    assert len(cases) == 8
    generators = []
    factory = ev._generator
    def observed_factory(*args, **kwargs):
        generator = factory(*args, **kwargs)
        generators.append(generator)
        return generator
    monkeypatch.setattr(ev, '_generator', observed_factory)
    weights = [p.data.copy() for p in model.parameters()]
    rng = np.random.get_state()
    options = dict(task_ids=[c['id'] for c in cases], max_context=1024, max_new_tokens=2)
    first = evaluate_ladders(model, tok, **options)
    second = evaluate_ladders(model, tok, **options)
    assert len(generators) == len({id(g) for g in generators}) == 16
    assert first['protocol_sha256'] == second['protocol_sha256']
    for a, b in zip(first['cases'], second['cases']):
        free = a['free']
        assert free['generated_token_ids'] == b['free']['generated_token_ids']
        assert free['generated_tokens'] > 0
        assert free['prompt_token_ids'] == tok.encode(a['completion'])
        assert free['actual_prefix_reference_forward']['token_ranks'] == [1]*free['generated_tokens']
        assert free['verification']['status'] in ('correct', 'incorrect', 'truncated', 'unparseable', 'incomplete')
        assert a['candidate_scores']['scores'][0]['token_logprobs']
    for parameter, value in zip(model.parameters(), weights):
        assert np.array_equal(parameter.data, value)
    after = np.random.get_state()
    assert np.array_equal(rng[1], after[1]) and rng[2:] == after[2:]
    with pytest.raises(ValueError, match='task_ids'):
        evaluate_ladders(model, tok, task_ids=['missing'])


def test_actual_cpu_controls_scoring_and_generation(bank):
    model, tok = _tiny_model(), ByteTokenizer()
    cases = [bank['cases'][0], next(c for c in bank['cases'] if c['domain']=='logic')]
    result = evaluate_controls(model, tok, {'cases':cases}, generation=True, max_context=1024, max_new_tokens=2)
    assert len(result['cases']) == 8
    assert set(result['summary']) == set(MODEL_CONTROLS)
    assert result['summary']['candidate_only']['accuracy_eligible'] == 2
    assert result['summary']['premise_removed']['accuracy_eligible'] == 1
    assert result['summary']['premise_shuffled']['accuracy_eligible'] == 1
    assert result['summary']['invalid_shuffled_words']['accuracy'] is None
    for row in result['cases']:
        if not row['eligible']:
            continue
        assert row['free']['generated_token_ids']
        if row['control']=='candidate_only':
            assert row['prompt'] == 'Answer:'
        if row['control']=='invalid_shuffled_words':
            assert 'correct' not in row['candidate_scores']['mean_logprob']
            assert row['target_expected'] is None
            assert row['free']['verification']['correct'] is None
        else:
            assert len(row['candidate_scores']['scores']) == 4
    with pytest.raises(ValueError, match='controls'):
        evaluate_controls(model, tok, {'cases':cases}, controls=['invalid'])
