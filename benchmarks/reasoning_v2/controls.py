"""Shortcut diagnostics, not new reasoning tasks or proof of premise use."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import random
import re

from .bank import digest
from .formal import expected_answer, verify_answer
from .ladders import LABELS, build_ladders, render_formal

STATIC_CONTROLS = ('random', 'first', 'last', 'shortest', 'first_mentioned_entity',
                   'last_mentioned_entity', 'always_unknown')
MODEL_CONTROLS = ('candidate_only', 'premise_removed', 'premise_shuffled', 'invalid_shuffled_words')


def _rng(seed, identity):
    key = hashlib.sha256(f'{seed}:{identity}'.encode()).digest()
    return random.Random(int.from_bytes(key, 'big'))


def shortcut_prediction(case, control, *, seed=97):
    """None means inapplicable (not an arbitrary fallback candidate)."""
    choices = case['choices']
    if control == 'random':
        return choices[_rng(seed, case['id']).randrange(len(choices))]
    if control == 'first':
        return choices[0]
    if control == 'last':
        return choices[-1]
    if control == 'shortest':
        return min(enumerate(choices), key=lambda p: (len(p[1]), p[0]))[1]
    if control == 'always_unknown':
        return 'cannot be determined'
    if control in ('first_mentioned_entity', 'last_mentioned_entity'):
        text = case['question']
        entities = case['formal'].get('entities', [])
        mentions = [(m.start(), entity) for entity in entities
                    for m in re.finditer(r'(?<!\w)'+re.escape(entity)+r'(?!\w)', text)]
        if not mentions:
            return None
        return sorted(mentions)[0 if control.startswith('first') else -1][1]
    raise ValueError('unknown static control: '+control)


def _mean(values):
    values = list(values)
    return sum(values)/len(values) if values else None


def _metrics(rows):
    scored = [r for r in rows if r['prediction'] is not None]
    return {'count': len(rows), 'eligible': len(scored),
            'coverage': len(scored)/len(rows) if rows else None,
            'accuracy': _mean(r['correct'] for r in scored),
            'by_family': {f: {'count': sum(r['family_id']==f for r in scored),
                             'accuracy': _mean(r['correct'] for r in scored if r['family_id']==f)}
                          for f in sorted({r['family_id'] for r in rows})}}


def _family_correlations(reports):
    """Pearson correlations of family means, not pseudo-independent case counts."""
    result = {}
    for i, a in enumerate(sorted(reports)):
        for b in sorted(reports)[i+1:]:
            fa, fb = reports[a]['by_family'], reports[b]['by_family']
            common = sorted(f for f in fa.keys() & fb.keys()
                            if fa[f]['accuracy'] is not None and fb[f]['accuracy'] is not None)
            x = [fa[f]['accuracy'] for f in common]
            y = [fb[f]['accuracy'] for f in common]
            mx, my = _mean(x), _mean(y)
            covariance = sum((u-mx)*(v-my) for u, v in zip(x, y))
            scale = math.sqrt(sum((u-mx)**2 for u in x)*sum((v-my)**2 for v in y))
            result[a+' / '+b] = {'family_count': len(common), 'pearson': covariance/scale if scale else None}
    return result


def tokenizer_audit(cases, tokenizer):
    """Measure actual continuation boundaries using score_choice's exact policy."""
    from .evaluate import tokenizer_identity
    rows = []
    for case in cases:
        prompt = case['completion'].rstrip()
        prefix = list(tokenizer.encode(prompt))
        counts, policies = [], []
        for choice in case['choices']:
            target = ' '+choice
            joined = list(tokenizer.encode(prompt+target))
            stable = joined[:len(prefix)] == prefix and len(joined) > len(prefix)
            ids = joined[len(prefix):] if stable else list(tokenizer.encode(target))
            counts.append(len(ids))
            policies.append('joined' if stable else 'separate_boundary')
        shortest = min(range(len(counts)), key=lambda i: (counts[i], i))
        rows.append({'id': case['id'], 'family_id': case['family_id'], 'prompt_tokens': len(prefix),
                     'candidate_tokens': counts, 'boundary_policies': policies,
                     'correct_tokens': counts[case['correct_choice']],
                     'distractor_tokens': [n for i, n in enumerate(counts) if i!=case['correct_choice']],
                     'shortest_token_correct': shortest==case['correct_choice']})
    return {'tokenizer': tokenizer_identity(tokenizer), 'cases': rows,
            'boundary_counts': dict(Counter(p for r in rows for p in r['boundary_policies'])),
            'mean_correct_tokens': _mean(r['correct_tokens'] for r in rows),
            'mean_distractor_tokens': _mean(n for r in rows for n in r['distractor_tokens']),
            'shortest_token_accuracy': _mean(r['shortest_token_correct'] for r in rows)}


def audit_bank(bank, *, tokenizer=None, seed=97):
    """Works on separate ladders or existing population dictionaries, without writes."""
    cases = bank['cases']
    reports, predictions = {}, {}
    for control in STATIC_CONTROLS:
        rows = []
        for case in cases:
            prediction = shortcut_prediction(case, control, seed=seed)
            rows.append({'id': case['id'], 'family_id': case['family_id'], 'prediction': prediction,
                         'correct': verify_answer(case, prediction)['correct'] if prediction is not None else False})
        predictions[control] = rows
        reports[control] = _metrics(rows)
    return {'seed': seed, 'cases_sha256': digest(cases), 'count': len(cases),
            'family_count': len({c['family_id'] for c in cases}),
            'sampling_unit': 'family_id', 'baselines': reports, 'predictions': predictions,
            'family_correlations': _family_correlations(reports),
            'tokenizer_audit': tokenizer_audit(cases, tokenizer) if tokenizer is not None else None,
            'notes': ['Shortest uses character length, ties go to first; tokenizer audit separately measures token length.',
                      'Mention controls output entity names even when these are not valid answer labels.',
                      'Random is a seeded draw per ID, not an asserted 25% measured accuracy.',
                      'Related stages and variants are correlated; do not use case-level binomial confidence intervals.',
                      'Candidate-only likelihood requires actual model scoring; it is not a static heuristic.']}


def control_case(case, control, *, seed=97):
    """Return (target, prompt, semantics); None target means unsupported transform.

    Valid Boolean permutations preserve conjunction semantics. Word shuffles do
    NOT define a formal problem: they have no accuracy target, only diagnostics.
    """
    target = copy.deepcopy(case)
    if control == 'candidate_only':
        return target, 'Answer:', 'no_problem_original_target_shortcut'
    if control == 'invalid_shuffled_words':
        words = case['question'].split()
        _rng(seed, case['id']+control).shuffle(words)
        return target, ' '.join(words)+'\nAnswer:', 'invalid_no_accuracy_target'
    if control not in ('premise_removed', 'premise_shuffled'):
        raise ValueError('unknown model control: '+control)
    if case['formal']['kind'] != 'boolean':
        return None, None, 'unsupported_formal_transform'
    if control == 'premise_removed':
        target['formal']['constraints'] = []
        target['expected'] = expected_answer(target['formal'])
        target['aliases'] = []
        target['choices'] = list(LABELS)
        target['correct_choice'] = target['choices'].index(target['expected'])
        semantics = 'valid_recomputed_target_not_original_accuracy'
    else:
        _rng(seed, case['id']+control).shuffle(target['formal']['constraints'])
        if expected_answer(target['formal']) != case['expected']:
            raise ValueError('premise permutation changed truth')
        semantics = 'valid_truth_preserving_conjunction_permutation'
    target['question'] = render_formal(target['formal'])
    target['completion'] = target['question']+'\nAnswer:'
    return target, target['completion'], semantics


def evaluate_controls(model, tokenizer, bank, *, controls=MODEL_CONTROLS, seed=97,
                      max_context=1024, max_new_tokens=32, generation=False):
    """Actual score_choice adapter; optional actual generate_free, fresh per call."""
    from . import evaluate as ev
    if max_context < 1 or max_new_tokens < 1:
        raise ValueError('invalid budgets')
    controls = tuple(controls)
    if not controls or len(set(controls))!=len(controls) or set(controls)-set(MODEL_CONTROLS):
        raise ValueError('invalid model controls')
    rows = []
    with ev._preserve_global_rng():
        for case in bank['cases']:
            for control in controls:
                target, prompt, semantics = control_case(case, control, seed=seed)
                if target is None:
                    rows.append({'id': case['id'], 'family_id': case['family_id'],
                                 'control': control, 'semantics': semantics, 'eligible': False})
                    continue
                scores = [ev.score_choice(model, tokenizer, prompt, ' '+a, max_context) for a in target['choices']]
                summary = ev.choice_summary(scores, target['correct_choice'])
                valid = semantics != 'invalid_no_accuracy_target'
                # Invalid text retains raw candidate scores/predictions, never correctness/ranks/margins.
                choice = summary if valid else {'scores': scores, **{
                    key: {'prediction': summary[key]['prediction']} for key in ('sum_logprob', 'mean_logprob')}}
                row = {'id': case['id'], 'family_id': case['family_id'], 'control': control,
                       'semantics': semantics, 'eligible': True, 'accuracy_eligible': valid,
                       'prompt': prompt, 'target_expected': target['expected'] if valid else None,
                       'candidate_scores': choice}
                if generation:
                    generator = ev._generator(model, tokenizer, max_context=max_context)
                    try:
                        verifier = verify_answer if valid else lambda c, t: {
                            'status': 'invalid_control', 'correct': False, 'extracted': None}
                        generated = ev.generate_free(model, tokenizer, generator, target, prompt,
                            max_context, max_new_tokens, verifier=verifier, detailed=True)
                    finally:
                        del generator
                    if not valid:
                        generated['verification'] = {'status': 'invalid_control', 'correct': None, 'extracted': None}
                    row['free'] = generated
                rows.append(row)
    reports = {}
    for control in controls:
        subset = [r for r in rows if r['control']==control]
        eligible = [r for r in subset if r['eligible'] and r['accuracy_eligible']]
        metric_rows = [{'prediction': r['candidate_scores']['mean_logprob']['prediction'],
                        'family_id': r['family_id'], 'correct': r['candidate_scores']['mean_logprob']['correct']} for r in eligible]
        reports[control] = {**_metrics(metric_rows), 'requested': len(subset),
                            'scored': sum(r['eligible'] for r in subset), 'accuracy_eligible': len(eligible)}
    return {'seed': seed, 'cases_sha256': digest(bank['cases']), 'cases': rows, 'summary': reports,
            'family_correlations': _family_correlations(reports), 'sampling_unit': 'family_id',
            'tokenizer': ev.tokenizer_identity(tokenizer), 'max_context': max_context,
            'max_new_tokens': max_new_tokens, 'generation': generation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--population', choices=['math', 'logic'])
    parser.add_argument('--tier', choices=['fast', 'standard', 'full', 'unseen'], default='full')
    parser.add_argument('--seed', type=int, default=97)
    args = parser.parse_args()
    if args.population:
        from .population import load_population
        bank = load_population(args.population, args.tier)
    else:
        bank = build_ladders()
    result = audit_bank(bank, seed=args.seed)
    result.pop('predictions')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
