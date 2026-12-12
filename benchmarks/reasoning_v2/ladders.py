"""Disjoint six-operation ladders; no edits to the frozen population banks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

from .bank import digest, make_case
from .formal import validate_case, verify_answer
from mini_llm_eval.metrics.progression_0097 import summarize_progression

LABELS = ['yes', 'no', 'cannot be determined', 'inconsistent premises']
RECIPES = {'affine': [('add', 3), ('multiply', 2), ('add', -5),
                      ('multiply', 3), ('add', 7), ('multiply', 2)],
           'rational': [('multiply', 3), ('add', -2), ('divide', 2),
                        ('add', 5), ('multiply', 2), ('divide', 3)]}


def _apply(value, operation):
    op, arg = operation
    return {'add': lambda: value + arg, 'multiply': lambda: value * arg,
            'divide': lambda: value / arg}[op]()


def _expression(value, operations):
    for op, arg in operations:
        value = f'({value})' + {'add': '+', 'multiply': '*', 'divide': '/'}[op] + str(arg)
    return value


def _boolean_text(node):
    if isinstance(node, str):
        return node
    if node[0] == 'not':
        return f'not ({_boolean_text(node[1])})'
    return '(' + f' {node[0]} '.join(_boolean_text(x) for x in node[1:]) + ')'


def render_formal(formal):
    """Canonical problem text for the two supported ladder formal languages."""
    if formal['kind'] == 'calculation':
        return 'Compute exactly: ' + formal['expression'] + '.'
    if formal['kind'] == 'boolean':
        premises = '; '.join(_boolean_text(x) for x in formal['constraints']) or '(none)'
        return ('Classical Boolean premises: ' + premises + '. Query: ' +
                _boolean_text(formal['query']) + '. Answer yes if entailed, no if its negation '
                'is entailed, cannot be determined otherwise; inconsistent premises takes priority.')
    raise ValueError('unsupported ladder formal kind')


def _truth(seed, flips):
    if seed == 2:
        return LABELS[2]
    if seed == 3:
        return LABELS[3]
    return 'yes' if (seed == 0) != bool(flips % 2) else 'no'


def _facts(name, status):
    return {'yes': [name], 'no': [['not', name]], 'cannot be determined': [],
            'inconsistent premises': [name, ['not', name]]}[status]


def build_ladders():
    """192 fixed cases, 16 scenarios, four correlated recipe families."""
    cases = []
    for domain, recipes in [('math', list(RECIPES)), ('logic', ['equivalence', 'negation'])]:
        for recipe in recipes:
            for variant in range(4):
                scenario = f'ladder_v1.{domain}.{recipe}.{variant}'
                value = Fraction(variant + 2)
                for stage in range(1, 7):
                    if domain == 'math':
                        operations = RECIPES[recipe]
                        previous = value
                        value = _apply(value, operations[stage - 1])
                        expected = str(value)  # Fraction arithmetic, independent of SymPy oracle
                        formals = {
                            'independent': {'kind': 'calculation', 'expression': _expression(str(previous), operations[stage-1:stage])},
                            'cumulative': {'kind': 'calculation', 'expression': _expression(str(variant+2), operations[:stage])}}
                    else:
                        flip = recipe == 'negation'
                        names = [f'P{i}' for i in range(stage + 1)]
                        expected = _truth(variant, stage if flip else 0)
                        links = [['iff', names[i+1], ['not', names[i]] if flip else names[i]] for i in range(stage)]
                        formals = {
                            'independent': {'kind': 'boolean', 'entities': names[-2:],
                                'constraints': _facts(names[-2], _truth(variant, stage-1 if flip else 0)) + links[-1:], 'query': names[-1]},
                            'cumulative': {'kind': 'boolean', 'entities': names,
                                'constraints': _facts(names[0], _truth(variant, 0)) + links, 'query': names[-1]}}
                    for track, formal in formals.items():
                        question = render_formal(formal)
                        answers = ([expected] + [str(value + offset) for offset in (1, -1, 2)]
                                   if domain == 'math' else [expected] + [x for x in LABELS if x != expected])
                        case = make_case(domain, f'ladder_v1.{recipe}', variant, recipe, stage,
                                         formal, question, question+'\nAnswer:', answers,
                                         'expression' if domain == 'math' else 'label')
                        case.update(id=f'{scenario}.{track}.{stage}', scenario_id=scenario,
                                    stage=stage, track=track, operation_count=1 if track=='independent' else stage,
                                    template_id=f'ladder_v1.{domain}.{recipe}',
                                    difficulty_basis='designed_operation_depth_not_calibrated')
                        cases.append(case)
    return {'schema_version': 1, 'ladder_version': 1, 'cases': cases,
            'cases_sha256': digest(cases), 'sampling_unit': 'family_id'}


def validate_ladders(bank):
    canonical = build_ladders()
    if bank != canonical:
        raise ValueError('ladder bank differs from fixed v1 specification')
    for case in bank['cases']:
        validate_case(case)  # independent SymPy / exhaustive Boolean truth-table oracle
    return {'count': len(bank['cases']), 'scenarios': 16, 'families': 4,
            'tracks': ['independent', 'cumulative'], 'levels': list(range(1, 7)),
            'cases_sha256': bank['cases_sha256']}


def _mean(values):
    values = list(values)
    return sum(values)/len(values) if values else None


def summarize_ladders(rows):
    """Summarize observed stages without treating partial ladders as complete."""
    result = {}
    for track in sorted({r['track'] for r in rows}):
        selected = [r for r in rows if r['track'] == track]
        metrics = {}
        for mode in ('recognition_sum', 'recognition_mean', 'generation'):
            records = [{**r, 'correct': r[mode]['correct']} for r in selected]
            summary = summarize_progression(records)
            complete = [s for s in summary['ladders'] if [r['stage'] for r in s['stages']] == list(range(1, 7))]
            summary['complete_ladder_count'] = len(complete)
            summary['complete_ladder_accuracy'] = _mean(s['all_passed'] for s in complete)
            summary['stage_accuracy'] = {str(i): _mean(r['correct'] for r in records if r['stage']==i) for i in range(1, 7)}
            summary['note'] = ('Independent probes are separately prompted single operations; cumulative probes '
                               'start from original premises. Neither certifies an internal chain of thought.')
            metrics[mode] = summary
        metrics['recognition_generation'] = dict(Counter(
            'both' if r['recognition_mean']['correct'] and r['generation']['correct'] else
            'recognition_only' if r['recognition_mean']['correct'] else
            'generation_only' if r['generation']['correct'] else 'neither' for r in selected))
        metrics['generation_failure_types'] = dict(Counter(r['generation']['status'] for r in selected if not r['generation']['correct']))
        metrics['by_family'] = {family: {
            mode: _mean(r[mode]['correct'] for r in selected if r['family_id']==family)
            for mode in ('recognition_sum', 'recognition_mean', 'generation')}
            for family in sorted({r['family_id'] for r in selected})}
        result[track] = metrics
    return result


def evaluate_ladders(model, tokenizer, *, bank=None, task_ids=None, max_context=1024, max_new_tokens=32):
    """Model/Tokenizer adapter API; fresh backend generator for EACH prompt."""
    from . import evaluate as ev
    bank = build_ladders() if bank is None else bank
    validate_ladders(bank)
    if max_context < 1 or max_new_tokens < 1:
        raise ValueError('invalid budgets')
    cases = bank['cases']
    if task_ids is not None:
        selected = set(task_ids)
        cases = [c for c in cases if c['id'] in selected]
        if not cases or {c['id'] for c in cases} != selected:
            raise ValueError('invalid task_ids')
    rows = []
    with ev._preserve_global_rng():
        for case in cases:
            prompt = case['completion']
            scores = [ev.score_choice(model, tokenizer, prompt, ' '+c, max_context) for c in case['choices']]
            choice = ev.choice_summary(scores, case['correct_choice'])
            generator = ev._generator(model, tokenizer, max_context=max_context)
            try:
                if int(getattr(generator, 'max_context', max_context)) < max_context:
                    raise ValueError('configured context exceeds generator horizon')
                generated = ev.generate_free(model, tokenizer, generator, case, prompt,
                    max_context, max_new_tokens, verifier=verify_answer, detailed=True)
            finally:
                del generator
            rows.append({**case, 'candidate_scores': choice, 'free': generated,
                         'recognition_sum': choice['sum_logprob'], 'recognition_mean': choice['mean_logprob'],
                         'generation': generated['verification']})
    protocol = {'bank_sha256': bank['cases_sha256'], 'selected_ids': [c['id'] for c in cases],
                'max_context': max_context, 'max_new_tokens': max_new_tokens, 'seed': 42,
                'fresh_generator_per_prompt': True, 'tokenizer': ev.tokenizer_identity(tokenizer)}
    return {'family': 'reasoning_v2_ladders', 'protocol': protocol, 'protocol_sha256': digest(protocol),
            'count': len(rows), 'summary': summarize_ladders(rows), 'cases': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['bank'])
    parser.add_argument('--check', action='store_true', help='validate fixed specification; never write files')
    parser.add_argument('--output', type=Path, help='optional separate JSON artifact (not with --check)')
    args = parser.parse_args()
    if args.check and args.output:
        parser.error('--check cannot write --output')
    bank = build_ladders()
    summary = validate_ladders(bank)
    if args.output:
        args.output.write_text(json.dumps(bank, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print(json.dumps(summary, sort_keys=True))


if __name__ == '__main__':
    main()
