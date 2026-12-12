"""Separate immutable-output v3 tokenizer/static audit and small candidate-only probe.

No changes to native acceptance, evaluator, statistics, trainer, or task sources.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback

from .native_validation import (ROOT, RESULTS, DEFAULT_CHECKPOINT, atomic_json,
    checkpoint_hashes, deadline, gradients_fingerprint)


def sources():
    paths = list((ROOT / 'benchmarks/reasoning_v2').glob('*.py'))
    paths += [ROOT / 'benchmarks/live_suite.py', ROOT / 'benchmarks/live_report.py',
              ROOT / 'benchmarks/configs/reasoning_v2_fast.json']
    paths += list((ROOT / 'benchmarks/tasks').glob('*_reasoning_v2_*.json'))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def shortest_details(bank, audit):
    rows = []
    for case, measured in zip(bank['cases'], audit['tokenizer_audit']['cases']):
        if case['id'] != measured['id']:
            raise ValueError('tokenizer audit order mismatch')
        lengths = measured['candidate_tokens']
        minimum = min(lengths)
        shortest = [i for i, n in enumerate(lengths) if n == minimum]
        rows.append({'id': case['id'], 'category': case['category'], 'difficulty': case['difficulty'],
            'correct_choice': case['correct_choice'], 'candidate_tokens': lengths,
            'minimum_token_indices': shortest, 'first_tie_prediction': shortest[0],
            'correct_among_shortest': case['correct_choice'] in shortest,
            'unique_shortest': len(shortest) == 1, 'correct': shortest[0] == case['correct_choice']})
    def metrics(items):
        return {'count': len(items), 'first_tie_accuracy': sum(x['correct'] for x in items) / len(items),
            'correct_among_shortest_fraction': sum(x['correct_among_shortest'] for x in items) / len(items),
            'unique_shortest_fraction': sum(x['unique_shortest'] for x in items) / len(items),
            'correct_position_counts': dict(Counter(x['correct_choice'] for x in items))}
    return {'overall': metrics(rows), 'by_category': {c: metrics([x for x in rows if x['category'] == c])
            for c in sorted({x['category'] for x in rows})}, 'cases': rows,
            'note': 'Measured shortest-token residual; first-index tie break matches existing tokenizer_audit. Not a model score.'}


def audit(out):
    from mini_llm.backend import BACKEND_NAME
    if BACKEND_NAME != 'numpy':
        raise RuntimeError('CPU audit requires MINI_LLM_BACKEND=numpy')
    from mini_llm.tokenizer.tokenizer import FastBPETokenizer
    from .population import load_population
    from .controls import audit_bank
    tok = FastBPETokenizer.load(str(DEFAULT_CHECKPOINT / 'tokenizer.json'))
    summaries = []
    for domain in ('math', 'logic'):
        for tier in ('fast', 'full'):
            bank = load_population(domain, tier)
            if bank.get('population_version') != 3:
                raise ValueError('v3 diagnostics require population_version=3')
            start = time.perf_counter()
            result = audit_bank(bank, tokenizer=tok)
            result.update(domain=domain, tier=tier, population_version=3,
                          shortest_token_residual=shortest_details(bank, result))
            atomic_json(out / f'{domain}_{tier}_audit.json', result)
            summaries.append({'domain': domain, 'tier': tier, 'count': result['count'],
                'elapsed_seconds': time.perf_counter() - start,
                'shortest_token': result['shortest_token_residual']['overall'],
                'mean_correct_tokens': result['tokenizer_audit']['mean_correct_tokens'],
                'mean_distractor_tokens': result['tokenizer_audit']['mean_distractor_tokens'],
                'boundary_counts': result['tokenizer_audit']['boundary_counts'],
                'static_controls': {k: {'accuracy': v['accuracy'], 'coverage': v['coverage']} for k, v in result['baselines'].items()}})
    return {'scope': 'CPU ModelB tokenizer and static controls, v3 fast and full populations; no model loaded', 'audits': summaries}


def candidates(out, acceptance):
    from mini_llm.backend import asnumpy
    from benchmarks.live_suite import _preserve_global_rng
    from benchmarks.evaluate_generation import load_generator
    from .controls import evaluate_controls
    from .population import load_population
    from .bank import digest
    from .acceptance import Resources
    import cupy as cp
    accepted = json.loads((acceptance / 'acceptance.json').read_text())
    if accepted['status'] != 'completed' or not accepted['snapshot_unchanged']:
        raise ValueError('candidate probe requires completed unchanged-snapshot acceptance')
    selected_banks = []
    normal = {}
    for path in (acceptance / 'events').rglob('result.json'):
        event = json.loads(path.read_text())
        for case in event['results']['cases']:
            normal[case['id']] = case['completion_candidates']
    for domain in ('math', 'logic'):
        bank = load_population(domain, 'fast')
        groups = defaultdict(list)
        for case in bank['cases']:
            groups[case['category']].append(case)
        cases = [min(groups[c], key=lambda x: (digest(['candidate_only_v3', x['id']]), x['id'])) for c in sorted(groups)]
        if any(c['id'] not in normal for c in cases):
            raise ValueError('selected candidate-only IDs absent from actual fast acceptance')
        selected_banks.append({**bank, 'cases': cases})
    count = sum(len(b['cases']) for b in selected_banks)
    if count > 24:
        raise ValueError('balanced category subset exceeds 24 tasks')
    atomic_json(out / 'selection_before_run.json', {'scope': 'one task per category across both domains, maximum 24 total',
        'count': count, 'cases': [{'id': c['id'], 'domain': c['domain'], 'category': c['category'], 'difficulty': c['difficulty']}
                                for b in selected_banks for c in b['cases']]})
    monitor = Resources(cp); monitor.start()
    original_gradients = None
    result = {'scope': 'small category-balanced candidate-only likelihood control; not full coverage, no generation', 'count': count, 'domains': []}
    try:
        with _preserve_global_rng():
            start = time.perf_counter()
            generator, info = load_generator(DEFAULT_CHECKPOINT, 2048, 'consumer-gpu', execution_policy='strict-fast')
            result['loader'] = info; result['load_seconds'] = time.perf_counter() - start
            model = generator.model
            original_gradients = [(p, p.grad) for p in model.parameters()]
            before = gradients_fingerprint(model, asnumpy)
            for bank in selected_banks:
                start = time.perf_counter()
                control = evaluate_controls(model, generator.tokenizer, bank, controls=('candidate_only',),
                                            max_context=2048, generation=False)
                pairs = []
                for case, row in zip(bank['cases'], control['cases']):
                    pair = {'id': case['id'], 'category': case['category'], 'difficulty': case['difficulty'],
                        'expected': case['expected'], 'correct_choice': case['correct_choice'],
                        'actual_normal_completion_candidates': normal[case['id']], 'candidate_only': row}
                    pairs.append(pair)
                comparison = {}
                for key in ('sum_logprob', 'mean_logprob'):
                    n = len(pairs)
                    comparison[key] = {'count': n,
                        'normal_correct': sum(p['actual_normal_completion_candidates'][key]['correct'] for p in pairs),
                        'candidate_only_correct': sum(p['candidate_only']['candidate_scores'][key]['correct'] for p in pairs),
                        'same_prediction': sum(p['actual_normal_completion_candidates'][key]['prediction'] == p['candidate_only']['candidate_scores'][key]['prediction'] for p in pairs),
                        'candidate_only_prediction_positions': dict(Counter(p['candidate_only']['candidate_scores'][key]['prediction'] for p in pairs))}
                domain = {'domain': bank['domain'], 'count': len(pairs), 'elapsed_seconds': time.perf_counter() - start,
                          'comparison': comparison, 'raw_pairs': pairs, 'control_summary': control['summary']}
                atomic_json(out / f'{bank["domain"]}_candidate_only.json', domain)
                result['domains'].append({k: v for k, v in domain.items() if k != 'raw_pairs'})
            after = gradients_fingerprint(model, asnumpy)
            result['gradient_values_preserved'] = [None if g is None else (g['shape'], g['sha256']) for g in before] == [None if g is None else (g['shape'], g['sha256']) for g in after]
            for p, grad in original_gradients:
                p.grad = grad
            result['gradient_objects_restored'] = gradients_fingerprint(model, asnumpy) == before
            if not result['gradient_values_preserved'] or not result['gradient_objects_restored']:
                raise RuntimeError('candidate probe gradient preservation failed')
    finally:
        if original_gradients is not None:
            for p, grad in original_gradients:
                p.grad = grad
        result['resources'] = monitor.finish()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('audit', 'candidate-only'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--acceptance', type=Path)
    p.add_argument('--allow-gpu', action='store_true')
    p.add_argument('--seconds', type=int, default=120)
    a = p.parse_args()
    if not 1 <= a.seconds <= 300:
        p.error('deadline must be 1..300 seconds')
    if a.command == 'candidate-only' and (not a.allow_gpu or a.acceptance is None or os.environ.get('CUDA_VISIBLE_DEVICES') != '1' or os.environ.get('MINI_LLM_BACKEND') != 'cupy'):
        p.error('candidate-only requires --acceptance --allow-gpu CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy')
    out = a.output.resolve()
    if not out.is_relative_to(RESULTS.resolve()) or out == RESULTS.resolve() or out.is_relative_to(DEFAULT_CHECKPOINT):
        p.error('output must be a NEW results directory outside snapshot')
    out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'command': a.command, 'sources_before': sources()}
    started = time.perf_counter(); rng = random.getstate()
    try:
        report['snapshot_before'] = checkpoint_hashes(DEFAULT_CHECKPOINT)
        with deadline(a.seconds):
            report['result'] = audit(out) if a.command == 'audit' else candidates(out, a.acceptance.resolve())
        report['status'] = 'completed'
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    finally:
        random.setstate(rng)
        report['sources_after'] = sources()
        report['sources_unchanged'] = report['sources_before'] == report['sources_after']
        report['snapshot_after'] = checkpoint_hashes(DEFAULT_CHECKPOINT)
        report['snapshot_unchanged'] = report.get('snapshot_before') == report['snapshot_after']
        if not report['sources_unchanged'] or not report['snapshot_unchanged']:
            report['status'] = 'failed_source_or_snapshot_guard'
        report['elapsed_seconds'] = time.perf_counter() - started
        atomic_json(out / 'diagnostics.json', report)
    print(json.dumps({k: report.get(k) for k in ('status', 'error', 'elapsed_seconds', 'sources_unchanged', 'snapshot_unchanged')}))
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
