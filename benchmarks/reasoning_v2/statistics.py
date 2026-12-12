"""Family-cluster inference. Intervals describe this bank, not a target population."""
from collections import Counter, defaultdict
import numpy as np

MODES = {'A': 'completion_candidates', 'B': 'completion_free', 'C': 'explicit_mcq',
         'D': 'open_free', 'E': 'fewshot_free', 'F': 'explanation_free'}


def outcome(case, mode):
    value = case.get(MODES.get(mode, mode))
    if value is None:
        return None
    if mode in ('A', 'completion_candidates'):
        return bool(value['mean_logprob']['correct'])
    if mode in ('C', 'explicit_mcq'):
        return bool(value['sum_logprob']['correct'])
    return bool(value['verification']['correct'])


def _estimate(rows, balance):
    if balance == 'case':
        return float(np.mean([r['correct'] for r in rows]))
    if balance not in ('category', 'family'):
        raise ValueError('balance must be case, category or family')
    groups = defaultdict(list)
    for r in rows:
        groups[r[balance + '_id' if balance == 'family' else balance]].append(r['correct'])
    return float(np.mean([np.mean(v) for v in groups.values()]))


def family_bootstrap(rows, *, balance='case', samples=2000, confidence=0.95, seed=42):
    """Rows contain id, family_id, category, correct (also accepts signed deltas).

    Resample whole families with replacement, keeping multiplicity. Category
    balance is recomputed within each draw; absent categories are not invented.
    One-family intervals are degenerate, not evidence of independent replication.
    """
    rows = sorted(rows, key=lambda r: r['id'])
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('need nonempty unique case IDs')
    if int(samples) != samples or samples < 1 or not 0 < confidence < 1:
        raise ValueError('invalid bootstrap settings')
    if not all(np.isfinite(float(r['correct'])) for r in rows):
        raise ValueError('nonfinite outcome')
    estimate = _estimate(rows, balance)
    groups = defaultdict(list)
    for r in rows:
        groups[r['family_id']].append(r)
    families = sorted(groups)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(int(samples)):
        sampled = []
        for slot, i in enumerate(rng.integers(len(families), size=len(families))):
            sampled.extend({**r, 'family_id': str(slot)} for r in groups[families[i]])
        draws.append(_estimate(sampled, balance))
    alpha = (1-confidence)/2
    lo, hi = np.quantile(draws, [alpha, 1-alpha])
    return {'estimate': estimate, 'low': float(lo), 'high': float(hi),
            'confidence': confidence, 'samples': int(samples), 'seed': seed,
            'case_count': len(rows), 'family_count': len(families), 'balance': balance,
            'resampling_unit': 'family_id', 'method': 'percentile_family_cluster'}


def _dependency_counts(rows):
    observed = set()
    missing = 0
    mapping = {}
    for row in rows:
        cluster = row.get('dependency_cluster_id')
        if not isinstance(cluster, str) or not cluster.strip():
            missing += 1
            continue
        observed.add(cluster)
        family = row['family_id']
        if family in mapping and mapping[family] != cluster:
            raise ValueError('dependency cluster mapping splits a nominal family')
        mapping[family] = cluster
    return {'dependency_cluster_count': len(observed) if not missing else None,
            'observed_dependency_cluster_count': len(observed),
            'dependency_cluster_metadata_missing': missing}


def _dependency_bootstrap(rows, **settings):
    counts = _dependency_counts(rows)
    if counts['dependency_cluster_metadata_missing']:
        raise ValueError('dependency_cluster_id metadata required for every matched case')
    clustered = [{**row, 'family_id': row['dependency_cluster_id']} for row in rows]
    ci = family_bootstrap(clustered, **settings)
    return {**ci, 'family_count': len({row['family_id'] for row in rows}),
            'dependency_cluster_count': counts['dependency_cluster_count'],
            'resampling_unit_count': counts['dependency_cluster_count'],
            'resampling_unit': 'banklocalexactformal_connected_cluster',
            'sampling_unit': 'dependency_cluster_id',
            'method': 'percentile_dependency_cluster',
            'scope': 'Bank-local exact-formal connected-cluster sensitivity only; '
                     'does not establish independence or generalization beyond this bank.'}


def paired_checkpoint_ci(before, after, mode='D', *, balance='case', samples=2000,
                         confidence=0.95, seed=42, sampling_unit='family_id'):
    """Matched after-minus-before CI; rejects protocol/coverage/truth mismatches.

    Inputs are evaluator result dictionaries, not independent aggregate scores.
    Sparse E/F selections must match exactly. Checkpoint identity is deliberately
    not part of the evaluation protocol. Optional dependency-cluster sampling
    requires complete, matching bank-local mappings. With balance='family', the
    opt-in estimate balances dependency clusters rather than nominal families.
    Neither sampling choice establishes target-population generalization.
    """
    if sampling_unit not in ('family_id', 'dependency_cluster_id'):
        raise ValueError('sampling_unit must be family_id or dependency_cluster_id')
    if before['protocol_sha256'] != after['protocol_sha256']:
        raise ValueError('paired comparison requires identical protocol')
    def index(result):
        rows = result['cases']
        if len({c['id'] for c in rows}) != len(rows):
            raise ValueError('duplicate case IDs')
        return {c['id']: c for c in rows}
    left, right = index(before), index(after)
    if left.keys() != right.keys():
        raise ValueError('paired case coverage mismatch')
    if sampling_unit == 'dependency_cluster_id':
        for indexed in (left, right):
            if _dependency_counts(list(indexed.values()))['dependency_cluster_metadata_missing']:
                raise ValueError('dependency_cluster_id metadata required for every matched case')
    rows = []
    for key in sorted(left):
        a, b = left[key], right[key]
        for field in ('family_id', 'category', 'expected', 'formal'):
            if a[field] != b[field]:
                raise ValueError('paired case metadata mismatch: ' + field)
        if sampling_unit == 'dependency_cluster_id' and a['dependency_cluster_id'] != b['dependency_cluster_id']:
            raise ValueError('paired dependency cluster mapping mismatch')
        av, bv = outcome(a, mode), outcome(b, mode)
        if (av is None) != (bv is None):
            raise ValueError('paired mode coverage mismatch')
        if av is not None:
            rows.append({'id': key, 'family_id': a['family_id'], 'category': a['category'],
                         'correct': int(bv)-int(av),
                         'dependency_cluster_id': a.get('dependency_cluster_id')})
    bootstrap = _dependency_bootstrap if sampling_unit == 'dependency_cluster_id' else family_bootstrap
    return {**bootstrap(rows, balance=balance, samples=samples,
                        confidence=confidence, seed=seed),
            'mode': mode, 'direction': 'after_minus_before'}


def summarize_population(cases, *, samples=1000, seed=42):
    indexed = {c['id']: c for c in cases}
    result = {'overall': {'count': len(cases), 'family_count': len({c['family_id'] for c in cases}),
                          **_dependency_counts(cases)}, 'modes': {}}
    for mode, name in MODES.items():
        selected = [c for c in cases if outcome(c, mode) is not None]
        if not selected:
            continue
        rows = [{'id': c['id'], 'family_id': c['family_id'], 'category': c['category'],
                 'correct': outcome(c, mode),
                 'dependency_cluster_id': c.get('dependency_cluster_id')} for c in selected]
        def grouped(field):
            groups = defaultdict(list)
            for c in selected:
                groups[str(c[field])].append(outcome(c, mode))
            return {k: {'count': len(v), 'accuracy': float(np.mean(v))} for k,v in sorted(groups.items())}
        metrics = {'count': len(rows), 'accuracy': _estimate(rows, 'case'),
                   'category_balanced_accuracy': _estimate(rows, 'category'),
                   'family_balanced_accuracy': _estimate(rows, 'family'),
                   'by_category': grouped('category'), 'by_family': grouped('family_id'),
                   'by_difficulty': grouped('difficulty'), 'by_answerability': grouped('answerability_class'),
                   'ci': family_bootstrap(rows, samples=samples, seed=seed)}
        metrics.update(_dependency_counts(rows))
        metrics['dependency_cluster_ci'] = (
            _dependency_bootstrap(rows, samples=samples, seed=seed)
            if not metrics['dependency_cluster_metadata_missing'] else None)
        result['overall'][name + '_accuracy'] = metrics['accuracy']
        if mode not in ('A', 'C'):
            metrics['status_counts'] = dict(Counter(c[name]['verification']['status'] for c in selected))
            confusion = defaultdict(Counter)
            for c in selected:
                v = c[name]['verification']
                extracted = str(v.get('extracted', '')).strip().lower().rstrip('.')
                predicted = {'cannot be determined': 'undetermined', 'inconsistent premises': 'inconsistent'}.get(extracted, 'answerable')
                if v['status'] in ('unparseable', 'incomplete', 'truncated'):
                    predicted = v['status']
                confusion[c['answerability_class']][predicted] += 1
            metrics['answerability_confusion'] = {k: dict(v) for k,v in confusion.items()}
        robust, counter = [], []
        for c in selected:
            for dest, source in ((robust, c.get('robustness', {}).get('of')),
                                 (counter, c.get('counterfactual_of'))):
                base = indexed.get(source)
                if base is not None and outcome(base, mode) is not None:
                    dest.append((base, c))
        def pairs(values):
            return {'count': len(values), 'both_correct': float(np.mean([outcome(a,mode) and outcome(b,mode) for a,b in values])) if values else None}
        metrics['counterfactual'] = pairs(counter)
        metrics['robustness'] = pairs(robust)
        # Consistency is semantic equality, including consistently wrong answers.
        def answer(c):
            if mode in ('A', 'C'):
                key = 'mean_logprob' if mode == 'A' else 'sum_logprob'
                return c['choices'][c[name][key]['prediction']]
            v = c[name]['verification']
            if v['status'] not in ('correct', 'incorrect'):
                return None
            if v['correct']:
                return c['expected']
            return str(v['extracted']).strip().lower().rstrip('.')
        comparable = [(a,b) for a,b in robust if answer(a) is not None and answer(b) is not None]
        metrics['robustness'].update(comparable_count=len(comparable), consistent=float(np.mean([answer(a)==answer(b) for a,b in comparable])) if comparable else None,
                                     consistency_policy='canonical correct answer; exact normalized wrong text; invalid outputs excluded')
        result['modes'][mode] = metrics
    matched = [c for c in cases if outcome(c,'A') is not None and outcome(c,'B') is not None]
    if matched:
        result['recognition_generation'] = {'count': len(matched),
            'gap': float(np.mean([int(outcome(c,'A'))-int(outcome(c,'B')) for c in matched])),
            'matched': {label: sum(outcome(c,'A')==a and outcome(c,'B')==b for c in matched)
                        for label,a,b in [('both',True,True),('choice_only',True,False),('generation_only',False,True),('neither',False,False)]}}
    return result
