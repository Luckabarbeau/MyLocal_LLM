"""Offline reports for matched-target natural long-context scoring.

``summarize`` accepts one record per document: document_id, domain, subcategory,
contamination_status (strings), positions and target_ids (1-D integer arrays),
optional target_bytes (UTF-8 bytes of the scored span, or None), nll (context ->
1-D finite NLL in nats), optional ranks (context -> 1-based target ranks), and
optional counterfactuals (context -> {'shuffled': NLL, 'unrelated': NLL}; either
control may be absent). All arrays in a document share the same token order.
Optional reference is informational JSON metadata, not an additional score.
Optional string independence_group, work_id and repository_url link documents
for cluster resampling; these fields travel in JSON, not the NPZ token arrays.

``write_report`` emits a pickle-free token_metrics.npz: document_ids (strings),
offsets (n_docs+1), positions, target_ids, contexts, nll [context, flat token],
target_bytes [document] (-1 means unknown), optional ranks (0 means absent), and
optional shuffled_nll/unrelated_nll (NaN for an unscored document/context).
Document strata are in the report's ``documents`` metadata. The comparison CLI
accepts scheduler event directories or their result.json files. ``results`` (or
``results.summary``) supplies protocol_hash, corpus_hash and document metadata;
NPZ defaults to a sibling, or can be named by token_metrics_path or
report_paths['token_metrics']. Raw controls may also be provided inline as
counterfactuals[document_id][context][control] in results or report metadata.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


_CONTROLS = ('shuffled', 'unrelated')
_REFERENCE_CONTEXT = 4096
_HISTORICAL_CONTEXT = 8192
_EFFECTIVE_ANCHORS = (512, _HISTORICAL_CONTEXT)
_EFFECTIVE_PERCENTILES = (50, 90, 95)
_TABLES = ('context_metrics', 'context_deltas', 'counterfactual_metrics',
           'curve_monotonicity', 'effective_context')
_CLUSTER_FIELDS = ('independence_group', 'work_id', 'repository_url')
_STRATA = ('contamination_status', 'domain', 'subcategory')
_QUANTILES = (5, 10, 25, 50, 75, 90, 95, 99)
_META = ('document_id', 'domain', 'subcategory', 'contamination_status', 'target_bytes')


def _contexts(contexts):
    values = list(contexts)
    if (not values or any(not isinstance(c, (int, np.integer)) or isinstance(c, bool)
                          or c < 0 for c in values) or len(set(values)) != len(values)):
        raise ValueError('contexts must be distinct nonnegative integers')
    return tuple(map(int, values))


def _integer_vector(value, name, size=None):
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype.kind not in 'iu' or (size is not None and array.size != size):
        raise ValueError(f'{name}: expected a one-dimensional integer array of size {size}')
    return array


def _nll_vector(value, name, size):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f'{name}: expected {size} finite NLL values')
    return array


def _metadata(doc):
    row = {key: doc[key] for key in _META}
    row.update({key: doc[key] for key in ('reference', *_CLUSTER_FIELDS) if doc.get(key) is not None})
    return row


def _documents(documents, contexts):
    normalized = []
    seen = set()
    for raw in documents:
        doc = dict(raw)
        for key in _META[:-1]:
            if not isinstance(doc.get(key), str) or not doc[key]:
                raise ValueError(f'document {doc.get("document_id")!r}: missing or invalid {key}')
        doc_id = doc['document_id']
        if doc_id in seen:
            raise ValueError(f'duplicate document ID: {doc_id!r}')
        seen.add(doc_id)
        for key in _CLUSTER_FIELDS:
            value = doc.get(key)
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f'{doc_id}: {key} must be a nonempty string or None')
                doc[key] = value.strip()
        positions = doc['positions'] = _integer_vector(doc['positions'], f'{doc_id} positions')
        size = positions.size
        if not size or positions[0] < 0 or np.any(positions[1:] <= positions[:-1]):
            raise ValueError(f'{doc_id}: positions must be nonempty, nonnegative and strictly increasing')
        doc['target_ids'] = _integer_vector(doc['target_ids'], f'{doc_id} target_ids', size)
        if np.any(doc['target_ids'] < 0):
            raise ValueError(f'{doc_id}: target_ids must be nonnegative')
        target_bytes = doc.get('target_bytes')
        if target_bytes is not None and (not isinstance(target_bytes, (int, np.integer))
                                         or isinstance(target_bytes, bool) or target_bytes < 0):
            raise ValueError(f'{doc_id}: target_bytes must be a nonnegative integer or None')
        doc['target_bytes'] = None if target_bytes is None else int(target_bytes)
        if set(doc.get('nll', ())) != set(contexts):
            raise ValueError(f'{doc_id}: NLL contexts must match the requested contexts')
        doc['nll'] = {c: _nll_vector(doc['nll'][c], f'{doc_id} context {c}', size) for c in contexts}
        doc['ranks'] = {c: _integer_vector(v, f'{doc_id} context {c} ranks', size)
                        for c, v in (doc.get('ranks') or {}).items()}
        if any(c not in contexts or np.any(v < 1) for c, v in doc['ranks'].items()):
            raise ValueError(f'{doc_id}: ranks must be positive and use scored contexts')
        controls = {}
        for c, values in (doc.get('counterfactuals') or {}).items():
            if c not in contexts or set(values) - set(_CONTROLS):
                raise ValueError(f'{doc_id}: invalid counterfactual context or control')
            controls[c] = {k: _nll_vector(v, f'{doc_id} context {c} {k}', size)
                           for k, v in values.items()}
        doc['counterfactuals'] = controls
        normalized.append(doc)
    return sorted(normalized, key=lambda d: d['document_id'])


def _groups(documents):
    groups = defaultdict(list)
    for i, doc in enumerate(documents):
        status, domain, subcategory = (doc[k] for k in _STRATA)
        for group in ((status, '', ''), (status, domain, ''), (status, domain, subcategory)):
            groups[group].append(i)
    return [({'scope': 'subcategory' if sub else 'domain' if domain else 'status',
              'contamination_status': status, 'domain': domain or None, 'subcategory': sub or None},
             np.asarray(indices)) for (status, domain, sub), indices in sorted(groups.items())]


def _cluster_ids(documents):
    if not any(doc.get(key) for doc in documents for key in _CLUSTER_FIELDS):
        return None
    parents = list(range(len(documents)))

    def root(i):
        while parents[i] != i:
            parents[i] = i = parents[parents[i]]
        return i

    seen = {}
    for i, doc in enumerate(documents):
        for key in _CLUSTER_FIELDS:
            if doc.get(key):
                identity = (doc['contamination_status'], key, doc[key])
                parents[root(i)] = root(seen.setdefault(identity, i))
    return np.asarray([root(i) for i in range(len(documents))])


def _bootstrap_weights(groups, size, samples, seed, cluster_ids=None):
    if not isinstance(samples, (int, np.integer)) or isinstance(samples, bool) or samples < 0:
        raise ValueError('bootstrap_samples must be a nonnegative integer')
    rng = np.random.default_rng(seed)
    weights = np.empty((samples, size), dtype=np.int64)
    if cluster_ids is None:
        for group, indices in groups:
            if group['scope'] == 'subcategory':
                n = len(indices)
                weights[:, indices] = rng.multinomial(n, np.full(n, 1 / n), size=samples)
        return weights

    members, strata = defaultdict(list), defaultdict(list)
    for group, indices in groups:
        if group['scope'] == 'domain':
            stratum = tuple(group[key] for key in _STRATA[:2])
            for i in indices:
                cluster = cluster_ids[i]
                members[cluster].append(i)
                if not strata[cluster] or strata[cluster][-1] != stratum:
                    strata[cluster].append(stratum)
    # A cluster spanning subcategories/domains is drawn as one unit. Stratify
    # by its entire coverage signature so every draw retains observed strata.
    by_signature = defaultdict(list)
    for cluster, signature in strata.items():
        by_signature[tuple(signature)].append(cluster)
    for clusters in by_signature.values():
        n = len(clusters)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=samples)
        for j, cluster in enumerate(clusters):
            weights[:, members[cluster]] = draws[:, j, None]
    return weights


def _coverage(docs, cluster_ids):
    return {'scored_independent_groups': len(docs) if cluster_ids is None else len(set(cluster_ids)),
            'scored_works': len({d['work_id'] for d in docs if d.get('work_id')}),
            'scored_projects': len({d['repository_url'] for d in docs if d.get('repository_url')})}


def _divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(denominator.shape, np.nan),
                     where=denominator > 0)


def _weighted_means(weights, sums, counts, domain_indices):
    micro = _divide(np.einsum('ij,j->i', weights, sums), np.einsum('ij,j->i', weights, counts))
    means = sums / counts
    macro = _divide(np.einsum('ij,j->i', weights, means), weights.sum(axis=1))
    estimates = {'': micro, 'macro_': macro}
    if domain_indices:
        domain_macros = []
        for indices in domain_indices:
            domain_weights = weights[:, indices]
            domain_macros.append(_divide(np.einsum('ij,j->i', domain_weights, means[indices]),
                                         domain_weights.sum(axis=1)))
        # A draw missing an observed domain cannot estimate the same balanced mean.
        estimates['domain_balanced_macro_'] = np.mean(domain_macros, axis=0)
    return estimates


def _estimate_fields(name, values):
    valid_draws = values[1:][np.isfinite(values[1:])]
    return {name: float(values[0]) if np.isfinite(values[0]) else None,
            f'{name}_ci95': np.percentile(valid_draws, [2.5, 97.5]).tolist() if valid_draws.size else None}


def _exp(value):
    return math.exp(value) if value <= math.log(np.finfo(np.float64).max) else None


def _stats(blocks, weights, name, *, domains=None, reference=None, split_gain=False):
    tokens = np.concatenate(blocks)
    counts = np.asarray([len(values) for values in blocks])
    stats = {'scored_documents': len(blocks), 'scored_tokens': int(counts.sum()),
             'token_stddev': float(tokens.std()),
             'token_quantiles': {f'p{q:02}': value for q, value in
                                 zip(_QUANTILES, np.percentile(tokens, _QUANTILES).tolist())}}
    domain_indices = defaultdict(list)
    if domains is not None:
        for i, domain in enumerate(domains):
            domain_indices[domain].append(i)
        stats['scored_domains'] = len(domain_indices)
    domain_indices = list(domain_indices.values())
    # Row zero is the observed sample; later rows are the paired bootstrap draws.
    draws = np.concatenate((np.ones((1, len(blocks)), dtype=weights.dtype), weights))
    sums = np.asarray([v.sum() for v in blocks])
    stats['document_mean_variance'] = float((sums / counts).var())
    estimates = _weighted_means(draws, sums, counts, domain_indices)
    baselines = (_weighted_means(draws, np.asarray([v.sum() for v in reference]), counts, domain_indices)
                 if reference is not None else {})
    for prefix, values in estimates.items():
        stats.update(_estimate_fields(f'{prefix}mean_{name}', values))
        if prefix in baselines:
            stats.update(_estimate_fields(f'{prefix}relative_{name}_percent',
                                          _divide(100 * values, baselines[prefix])))
    if split_gain:
        for sign, clip in (('positive', np.maximum), ('negative', np.minimum)):
            parts = np.asarray([clip(v, 0).sum() for v in blocks])
            for prefix, values in _weighted_means(draws, parts, counts, domain_indices).items():
                stats.update(_estimate_fields(f'{prefix}mean_{sign}_delta_nll', values))
                if sign == 'negative':
                    stats.update(_estimate_fields(f'{prefix}mean_degradation_nll', -values))
    return stats, tokens


def _gain_stats(blocks, weights, tolerance, *, domains=None, reference=None):
    stats, tokens = _stats(blocks, weights, 'delta_nll', domains=domains, reference=reference,
                           split_gain=True)
    improved = tokens > tolerance
    worsened = tokens < -tolerance
    return dict(stats, fraction_improved=float(improved.mean()),
                fraction_worsened=float(worsened.mean()),
                fraction_unchanged=float((~(improved | worsened)).mean()),
                perplexity_ratio=_exp(-stats['mean_delta_nll']))


def _context_stats(docs, weights, context, domains):
    blocks = [d['nll'][context] for d in docs]
    stats, _ = _stats(blocks, weights, 'nll', domains=domains)
    if domains is not None:
        stats['domain_balanced_macro_perplexity'] = _exp(stats['domain_balanced_macro_mean_nll'])
    known = [(d['target_bytes'], values) for d, values in zip(docs, blocks) if d['target_bytes']]
    target_bytes = sum(byte_count for byte_count, _ in known)
    bpb = sum(float(values.sum()) for _, values in known) / (math.log(2) * target_bytes) if known else None
    stats.update(perplexity=_exp(stats['mean_nll']), macro_perplexity=_exp(stats['macro_mean_nll']),
                 bits_per_byte=bpb, target_bytes=target_bytes if known else None,
                 bpb_scored_documents=len(known), bpb_scored_tokens=sum(len(v) for _, v in known))
    ranked = [d['ranks'][context] for d in docs if context in d['ranks']]
    stats['ranked_tokens'] = sum(map(len, ranked))
    ranks = np.concatenate(ranked) if ranked else None
    for k in (1, 5, 10):
        stats[f'top{k}_accuracy'] = float((ranks <= k).mean()) if ranked else None
    stats['mean_rank'] = float(ranks.mean()) if ranked else None
    stats['mean_reciprocal_rank'] = float((1 / ranks).mean()) if ranked else None
    return stats


def _context_pairs(contexts):
    available = set(contexts)
    baselines = available & {contexts[0], _REFERENCE_CONTEXT, _HISTORICAL_CONTEXT}
    return sorted(set(zip(contexts, contexts[1:]))
                  | {(a, c) for a in baselines for c in contexts if a < c}
                  | {(_HISTORICAL_CONTEXT, c) for c in contexts
                     if c < _HISTORICAL_CONTEXT and _HISTORICAL_CONTEXT in available}
                  | {(c // 2, c) for c in contexts if c > 0 and c % 2 == 0 and c // 2 in available})


def _pair_fields(before, after):
    return {'baseline_context': before, 'context': after,
            'is_4096_baseline': before == _REFERENCE_CONTEXT,
            'is_historical_baseline': before == _HISTORICAL_CONTEXT,
            'is_c_over_2_increment': 2 * before == after}


def _headline_pair(row):
    return row['is_4096_baseline'] or row['is_historical_baseline'] or row['is_c_over_2_increment']


def _headlines(result):
    fields = ('contamination_status', 'checkpoint_index', 'baseline_context', 'context',
              'is_4096_baseline', 'is_historical_baseline', 'is_c_over_2_increment',
              'scored_domains', 'scored_documents', 'scored_tokens', 'scored_independent_groups',
              'scored_works', 'scored_projects', 'document_mean_variance',
              *(f'{prefix}{metric}{suffix}' for prefix in ('', 'macro_', 'domain_balanced_macro_')
                for metric in ('mean_delta_nll', 'mean_positive_delta_nll', 'mean_negative_delta_nll',
                               'mean_degradation_nll', 'relative_delta_nll_percent') for suffix in ('', '_ci95')))
    return [dict(metric=key, **{field: row[field] for field in fields if field in row})
            for key in ('context_deltas', 'checkpoint_context_gain_deltas') for row in result.get(key, [])
            if row['scope'] == 'status' and (_headline_pair(row) or
                 row['baseline_context'] == result['baseline_context'])]


def _curve_stats(docs, scores, contexts, tolerance):
    doc_curves = np.asarray([[d['nll'][c].mean() for c in contexts] for d in docs])
    doc_steps = np.diff(doc_curves, axis=1)
    violations = doc_steps > tolerance
    doc_totals = np.maximum(doc_steps, 0).sum(axis=1)
    counts = np.asarray([len(d['positions']) for d in docs])
    domains = sorted({d['domain'] for d in docs})
    domain_means = [np.mean([total for d, total in zip(docs, doc_totals) if d['domain'] == domain])
                    for domain in domains]
    monotonicity = {'scored_documents': len(docs), 'adjacent_steps': len(contexts) - 1,
                    'weighted_document_violation_nll': float(np.average(doc_totals, weights=counts)),
                    'macro_weighted_document_violation_nll': float(doc_totals.mean()),
                    'domain_balanced_macro_weighted_document_violation_nll': float(np.mean(domain_means)),
                    'document_step_violations': int(violations.sum()),
                    'documents_with_violations': int(violations.any(axis=1).sum()),
                    'largest_document_increase_nll': 0.0, 'largest_document_increase_id': None,
                    'largest_document_increase_from': None, 'largest_document_increase_to': None}
    if violations.any():
        doc, step = np.unravel_index(doc_steps.argmax(), doc_steps.shape)
        monotonicity.update(largest_document_increase_nll=float(doc_steps[doc, step]),
                            largest_document_increase_id=docs[doc]['document_id'],
                            largest_document_increase_from=contexts[step],
                            largest_document_increase_to=contexts[step + 1])
    effective = {anchor: {'baseline_context': anchor, 'scored_documents': len(docs)}
                 for anchor in _EFFECTIVE_ANCHORS if anchor in contexts}
    for prefix in ('', 'macro_', 'domain_balanced_macro_'):
        metric = f'{prefix}mean_nll'
        if metric not in scores[0]:
            continue
        curve = np.asarray([r[metric] for r in scores])
        steps = np.diff(curve)
        count = int((steps > tolerance).sum())
        step = int(steps.argmax()) if count else None
        positive = steps > 0
        exact_step = int(steps.argmax()) if positive.any() else None
        doubling = sum(gain > 0 and after == 2 * before
                       for gain, before, after in zip(steps, contexts, contexts[1:]))
        monotonicity.update({f'{prefix}aggregate_step_violations': count,
                             f'{prefix}aggregate_violation_nll': float(np.maximum(steps, 0).sum()),
                             f'{prefix}doublings_with_increased_nll': int(doubling),
                             f'{prefix}largest_positive_step_nll': float(steps[exact_step]) if exact_step is not None else 0.,
                             f'{prefix}largest_positive_step_from': contexts[exact_step] if exact_step is not None else None,
                             f'{prefix}largest_positive_step_to': contexts[exact_step + 1] if exact_step is not None else None,
                             f'{prefix}largest_aggregate_increase_nll': float(steps[step]) if count else 0.0,
                             f'{prefix}largest_aggregate_increase_from': contexts[step] if count else None,
                             f'{prefix}largest_aggregate_increase_to': contexts[step + 1] if count else None})
        for anchor, row in effective.items():
            start = contexts.index(anchor)
            gains = curve[start] - curve[start:]
            best = int(gains.argmax())
            maximum = float(gains[best])
            row.update({f'{prefix}best_context': contexts[start + best],
                        f'{prefix}max_gain_nll': maximum})
            for p in _EFFECTIVE_PERCENTILES:
                hits = np.flatnonzero(gains >= p / 100 * maximum) if maximum > 0 else ()
                row[f'{prefix}effective_context_{p}'] = contexts[start + hits[0]] if len(hits) else None
    return monotonicity, effective.values()


def _group_tables(docs, weights, contexts, tolerance, group, cluster_ids):
    scores, deltas, controls = [], [], []
    domains = [d['domain'] for d in docs] if group['scope'] == 'status' else None
    common = dict(group, **_coverage(docs, cluster_ids))
    for c in contexts:
        scores.append(dict(common, context=c, **_context_stats(docs, weights, c, domains)))
        for control in _CONTROLS:
            indices = [i for i, d in enumerate(docs) if control in d['counterfactuals'].get(c, {})]
            if indices:
                alternate = [docs[i]['counterfactuals'][c][control] for i in indices]
                factual = [docs[i]['nll'][c] for i in indices]
                stats = _gain_stats([a - b for a, b in zip(alternate, factual)], weights[:, indices], tolerance,
                                    domains=[domains[i] for i in indices] if domains is not None else None,
                                    reference=alternate)
                coverage = _coverage([docs[i] for i in indices],
                                     cluster_ids[indices] if cluster_ids is not None else None)
                controls.append(dict(group, context=c, control=control, **coverage, **stats,
                                     mean_control_nll=float(np.concatenate(alternate).mean()),
                                     mean_factual_nll=float(np.concatenate(factual).mean())))
    for before, after in _context_pairs(contexts):
        baseline = [d['nll'][before] for d in docs]
        stats = _gain_stats([a - d['nll'][after] for a, d in zip(baseline, docs)], weights, tolerance,
                            domains=domains, reference=baseline)
        deltas.append(dict(common, **_pair_fields(before, after), **stats))
    monotonicity, effective = _curve_stats(docs, scores, contexts, tolerance)
    return scores, deltas, controls, [dict(common, **monotonicity)], [dict(common, **r) for r in effective]


def _tables(documents, groups, weights, contexts, tolerance, cluster_ids):
    tables = {key: [] for key in _TABLES}
    document_groups = [(dict({key: doc[key] for key in _META[:-1]}, scope='document'), np.array([i]))
                       for i, doc in enumerate(documents)]
    for group, indices in [*groups, *document_groups]:
        draws = weights[:0, indices] if group['scope'] == 'document' else weights[:, indices]
        rows = _group_tables([documents[i] for i in indices], draws, contexts, tolerance, group,
                             cluster_ids[indices] if cluster_ids is not None else None)
        for key, values in zip(tables, rows):
            tables[key].extend(values)
    return tables


def _settings(contexts, bootstrap_samples, seed, tolerance, *, clustered):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('unchanged_tolerance must be finite and nonnegative')
    bootstrap = {'unit': 'cluster' if clustered else 'document',
                 'strata': list(_STRATA[:2] if clustered else _STRATA),
                 'paired': True, 'samples': int(bootstrap_samples), 'seed': int(seed),
                 'confidence': 0.95, 'method': 'percentile'}
    if clustered:
        bootstrap.update(cluster_fields=list(_CLUSTER_FIELDS), cluster_strata='coverage_signature')
    return {'schema_version': 2 if clustered else 1, 'contexts': list(contexts),
            'baseline_context': contexts[0], 'unchanged_tolerance': float(tolerance), 'bootstrap': bootstrap}


def summarize(documents, contexts, *, bootstrap_samples=1000, seed=42, unchanged_tolerance=0.001):
    """Summarize NLL and paired gains; positive deltas favor the compared context.

    Scope ``status`` is the broadest aggregation; no rows pool contamination
    statuses. Micro means weight tokens; macro means weight documents; the
    domain-balanced macro at status scope weights each domain's document macro
    equally. Relative reductions divide a paired gain by its equally weighted
    baseline NLL. BPB uses only documents with positive byte counts. Partial
    controls use paired documents only; draws missing needed coverage are omitted.
    A zero sample count disables CIs. Numeric definitions also appear in HTML.
    """
    contexts = tuple(sorted(_contexts(contexts)))
    documents = _documents(documents, contexts)
    groups = _groups(documents)
    cluster_ids = _cluster_ids(documents)
    weights = _bootstrap_weights(groups, len(documents), bootstrap_samples, seed, cluster_ids)
    result = dict(_settings(contexts, bootstrap_samples, seed, unchanged_tolerance,
                            clustered=cluster_ids is not None),
                  documents=[_metadata(d) for d in documents],
                  **_tables(documents, groups, weights, contexts, unchanged_tolerance, cluster_ids))
    result['headlines'] = _headlines(result)
    return result


def _write_npz(path, documents, contexts):
    sizes = [d['positions'].size for d in documents]
    def pack(get, dtype):
        return np.concatenate([get(d) for d in documents]) if documents else np.empty(0, dtype=dtype)
    arrays = dict(document_ids=np.asarray([d['document_id'] for d in documents], dtype=str),
                  offsets=np.cumsum([0, *sizes], dtype=np.int64),
                  positions=pack(lambda d: d['positions'], np.int64),
                  target_ids=pack(lambda d: d['target_ids'], np.int64), contexts=np.asarray(contexts),
                  target_bytes=np.asarray([-1 if d['target_bytes'] is None else d['target_bytes']
                                           for d in documents], dtype=np.int64),
                  nll=np.stack([pack(lambda d: d['nll'][c], np.float64) for c in contexts]))
    if any(d['ranks'] for d in documents):
        arrays['ranks'] = np.stack([pack(lambda d: d['ranks'].get(c, np.zeros(d['positions'].size, dtype=np.int64)),
                                        np.int64) for c in contexts])
    for control in _CONTROLS:
        if any(control in scores for d in documents for scores in d['counterfactuals'].values()):
            arrays[f'{control}_nll'] = np.stack([
                pack(lambda d: d['counterfactuals'].get(c, {}).get(control, np.full(d['positions'].size, np.nan)),
                     np.float64) for c in contexts])
    np.savez_compressed(path, **arrays)


def _write_token_csv(path, checkpoints, contexts, tolerance):
    fields = [*_META[:-1], 'checkpoint_index', 'context', 'position', 'target_id', 'nll',
              'target_probability', 'target_rank', 'gain_vs_shortest', 'gain_vs_previous',
              'effect_vs_shortest', 'gain_vs_first_checkpoint',
              'gain_vs_4096', 'gain_vs_8192', 'gain_vs_half_context',
              *(f'{name}_{stat}' for name in _CONTROLS for stat in ('nll', 'penalty'))]
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        first = checkpoints[0]
        for checkpoint, documents in enumerate(checkpoints):
            for doc, base_doc in zip(documents, first):
                prefix = [doc[k] for k in _META[:-1]] + [checkpoint]
                for j, c in enumerate(contexts):
                    factual = doc['nll'][c]
                    shortest = doc['nll'][contexts[0]] - factual
                    prev = doc['nll'][contexts[max(0, j - 1)]] - factual
                    checkpoint_gain = base_doc['nll'][c] - factual
                    anchors = (_REFERENCE_CONTEXT, _HISTORICAL_CONTEXT, c // 2 if c % 2 == 0 else None)
                    anchored = [doc['nll'][a] - factual if a in doc['nll'] and (a < c or
                                a == _HISTORICAL_CONTEXT != c) else None for a in anchors]
                    controls = doc['counterfactuals'].get(c, {})
                    ranks = doc['ranks'].get(c)
                    for i, nll in enumerate(factual):
                        effect = ('improved' if shortest[i] > tolerance else
                                  'worsened' if shortest[i] < -tolerance else 'unchanged')
                        row = [*prefix, c, doc['positions'][i], doc['target_ids'][i], nll, _exp(-nll),
                               ranks[i] if ranks is not None else None, shortest[i], prev[i], effect,
                               checkpoint_gain[i], *(v[i] if v is not None else None for v in anchored)]
                        for control in _CONTROLS:
                            alt = controls[control][i] if control in controls else None
                            row.extend((alt, None if alt is None else alt - nll))
                        writer.writerow(row)


def _flatten(row):
    flat = {}
    for key, value in row.items():
        if isinstance(value, dict):
            flat.update({f'{key}_{k}': v for k, v in value.items()})
        elif key.endswith('_ci95'):
            low, high = value or (None, None)
            flat.update({f'{key}_low': low, f'{key}_high': high})
        else:
            flat[key] = value
    return flat


def _table_rows(result):
    return [dict(metric=kind, **_flatten(row)) for kind in (
        *_TABLES, 'checkpoint_deltas', 'checkpoint_context_gain_deltas') for row in result.get(kind, [])]


def _columns(rows):
    return list(dict.fromkeys(key for row in rows for key in row)) or ['metric']


def _svg(path, title, xlabel, ylabel, series, *, xticks=None):
    if not series:
        return False
    esc = html.escape
    xs, ys = zip(*(point for _, points in series for point in points))
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if ymin == ymax:
        pad = max(abs(ymin) * 0.05, 0.01)
        ymin, ymax = ymin - pad, ymax + pad
    left, right, top, bottom = 100, 760, 52, 340
    def x(v):
        return (left + right) / 2 if xmin == xmax else left + (v - xmin) / (xmax - xmin) * (right - left)
    def y(v):
        return bottom - (v - ymin) / (ymax - ymin) * (bottom - top)
    width = max(980, 800 + 8 * max(len(label) for label, _ in series))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {max(420, 64 + len(series) * 21)}" role="img">',
             f'<title>{esc(title)}</title><rect width="100%" height="100%" fill="white"/>',
             '<g fill="#1d2939" font-family="system-ui,sans-serif" font-size="13">',
             f'<text x="{left}" y="28" font-size="19">{esc(title)}</text>',
             f'<text x="430" y="401" text-anchor="middle">{esc(xlabel)}</text>',
             f'<text transform="translate(20 195) rotate(-90)" text-anchor="middle">{esc(ylabel)}</text>',
             f'<path d="M{left} {top} V{bottom} H{right}" fill="none" stroke="#475467"/>']
    for tick in np.linspace(ymin, ymax, 5):
        yy = y(tick)
        parts.append(f'<path d="M{left} {yy} H{right}" stroke="#e4e7ec"/>'
                     f'<text x="{left - 6}" y="{yy + 4}" text-anchor="end">{tick:.4g}</text>')
    ticks = dict.fromkeys(sorted(set(xs))) if xticks is None else xticks
    stride = max(1, math.ceil(len(ticks) / 9))
    for i, (tick, label) in enumerate(ticks.items()):
        if i % stride == 0:
            parts.append(f'<text x="{x(tick)}" y="{bottom + 23}" text-anchor="middle">'
                         f'{esc(str(tick) if label is None else str(label))}</text>')
    colors = ('#175cd3', '#b42318', '#027a48', '#6938ef', '#b54708', '#0e7090')
    for i, (label, points) in enumerate(series):
        color = colors[i % len(colors)]
        dash = '' if i < len(colors) else ' stroke-dasharray="5 4"'
        coords = ' '.join(f'{x(xx):.2f},{y(yy):.2f}' for xx, yy in points)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        parts.extend(f'<circle cx="{x(xx):.2f}" cy="{y(yy):.2f}" r="3" fill="{color}">'
                     f'<title>{esc(label)}: {yy:.6g}</title></circle>' for xx, yy in points)
        parts.append(f'<text x="780" y="{67 + i * 21}" fill="{color}">{esc(label)}</text>')
    path.write_text(''.join(parts) + '</g></svg>\n', encoding='utf-8')
    return True


def _plots(dest, result):
    paths = {}
    tables = {key: [r for r in result.get(key, []) if r['scope'] == 'status']
              for key in ('context_metrics', 'context_deltas', 'counterfactual_metrics',
                          'checkpoint_context_gain_deltas')}
    checkpoints = result.get('checkpoints', [])
    prefix = 'checkpoint_' if checkpoints else ''
    evolution = ' across checkpoints' if checkpoints else ''
    definitions = [
        ('context_nll' if not checkpoints else 'nll', 'Context NLL' + evolution,
         'Mean NLL (nats/token)', 'context_metrics', 'mean_nll'),
        ('context_gain', 'Context gain by baseline' + evolution,
         'Micro gain (nats/token)', 'context_deltas', 'mean_delta_nll'),
        ('domain_balanced_context_gain', 'Domain-balanced context gain' + evolution,
         'Domain-balanced gain (nats/token)', 'context_deltas', 'domain_balanced_macro_mean_delta_nll'),
        ('relative_context_gain', 'Relative context gain' + evolution,
         'Baseline NLL reduction (%)', 'context_deltas', 'relative_delta_nll_percent'),
        ('counterfactual', 'Counterfactual penalty' + evolution,
         'Control − true NLL (nats/token)', 'counterfactual_metrics', 'mean_delta_nll'),
    ]
    if checkpoints:
        definitions.append(('context_gain_change', 'Paired change in context gain from first checkpoint',
                            'Micro gain change (nats/token)', 'checkpoint_context_gain_deltas', 'mean_delta_nll'))
    for name, title, ylabel, key, metric in definitions:
        name = prefix + name
        series = defaultdict(list)
        for row in tables[key]:
            if row.get(metric) is None:
                continue
            label = row['contamination_status']
            if 'baseline_context' in row:
                before, after = row['baseline_context'], row['context']
                fixed = before in (result['baseline_context'], _REFERENCE_CONTEXT, _HISTORICAL_CONTEXT)
                doubling = row.get('is_c_over_2_increment', 2 * before == after)
                if not (fixed or doubling):
                    continue
                if checkpoints:
                    label += f' · {before} → {after}'
                elif fixed:
                    label += f' · vs {before}'
                else:
                    label += ' · C/2 → C'
            elif checkpoints:
                label += f' · C={row["context"]}'
            if 'control' in row:
                label += f' · {row["control"]}'
            x = row['checkpoint_index'] if checkpoints else row['context']
            series[label].append((x, row[metric]))
        path = dest / f'{name}.svg'
        if _svg(path, title, 'Checkpoint index (see table)' if checkpoints else 'Context tokens', ylabel,
                [(label, sorted(points)) for label, points in sorted(series.items())]):
            paths[name] = path
    if not checkpoints:
        series = [(f'{r["contamination_status"]} · C={r["context"]}',
                   [(q, r['token_quantiles'][f'p{q:02}']) for q in _QUANTILES])
                  for r in tables['context_deltas'] if r['baseline_context'] == result['baseline_context']]
        path = dest / 'token_gain_quantiles.svg'
        if _svg(path, 'Distribution of token gains', 'Percentile', 'Gain over shortest (nats/token)', series):
            paths['token_gain_quantiles'] = path
    series = defaultdict(list)
    for row in result.get('effective_context', []):
        if row['scope'] != 'status':
            continue
        for p in _EFFECTIVE_PERCENTILES:
            value = row[f'effective_context_{p}']
            if value is not None:
                label = f'{row["contamination_status"]} · {p}%'
                if checkpoints:
                    label += f' · from {row["baseline_context"]}'
                x = row['checkpoint_index'] if checkpoints else row['baseline_context']
                series[label].append((x, value))
    name = prefix + 'effective_context'
    path = dest / f'{name}.svg'
    if _svg(path, 'Effective context (micro)' + evolution,
            'Checkpoint index (see table)' if checkpoints else 'Anchor context (tokens)',
            'First tested context reaching target (tokens)',
            [(label, sorted(points)) for label, points in sorted(series.items())]):
        paths[name] = path
    return paths


def _html_table(rows):
    fields = _columns(rows)
    def cell(value):
        if value is None:
            return ''
        return html.escape(f'{value:.6g}' if isinstance(value, float) else str(value))
    return ('<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{cell(k)}</th>' for k in fields)
            + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{cell(row.get(k))}</td>' for k in fields)
                                                + '</tr>' for row in rows) + '</tbody></table></div>')


def _domain_ce_rows(result):
    contexts = (4096, 8192, 16384, 32768, 65536)

    def key(row):
        return row.get('checkpoint_index', -1), row['contamination_status'], row['domain']

    scores = defaultdict(dict)
    for row in result['context_metrics']:
        if row['scope'] == 'domain' and row['context'] in contexts:
            scores[key(row)][row['context']] = row['mean_nll']
    gains = {key(row): row for row in result['context_deltas'] if row['scope'] == 'domain'
             and row['baseline_context'] == 8192 and row['context'] == 65536}
    rows = []
    for (checkpoint, status, domain), ce in sorted(scores.items()):
        gain = gains.get((checkpoint, status, domain), {})
        negative = gain.get('mean_degradation_nll')
        if negative is None and gain.get('mean_negative_delta_nll') is not None:
            negative = -gain['mean_negative_delta_nll']
        row = {'Domain': domain, 'Contamination status': status}
        if checkpoint >= 0:
            row['Checkpoint'] = result['checkpoints'][checkpoint].get('optimizer_step')
        row.update({f'CE@{label}K': ce.get(c) for c, label in zip(contexts, (4, 8, 16, 32, 65))})
        row.update({'Historical gain': gain.get('mean_delta_nll'),
                    'Positive gain': gain.get('mean_positive_delta_nll'), 'Negative gain': negative})
        rows.append(row)
    return rows


def _write_tables(dest, result, *, comparison=False, token_csv=True):
    dest.mkdir(parents=True, exist_ok=True)
    stem = 'comparison' if comparison else 'report'
    paths = {'json': dest / f'{stem}.json', 'csv': dest / f'{stem}.csv', 'html': dest / f'{stem}.html'}
    if token_csv:
        paths['tokens_csv'] = dest / 'token_metrics.csv'
    rows = _table_rows(result)
    doc_rows = [row for row in rows if row['scope'] == 'document']
    rows = [row for row in rows if row['scope'] != 'document']
    def write_csv(path, values):
        with path.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=_columns(values))
            writer.writeheader()
            writer.writerows(values)
    write_csv(paths['csv'], rows)
    domain_ce = _domain_ce_rows(result)
    if domain_ce:
        paths['domain_ce_csv'] = dest / 'domain_ce.csv'
        write_csv(paths['domain_ce_csv'], domain_ce)
    headlines = [_flatten(row) for row in result.get('headlines', [])]
    if headlines:
        paths['headlines_csv'] = dest / 'headline_metrics.csv'
        write_csv(paths['headlines_csv'], headlines)
    if doc_rows or not comparison:
        paths['documents_csv'] = dest / 'document_metrics.csv'
        write_csv(paths['documents_csv'], doc_rows)
    with paths['json'].open('w', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    plots = _plots(dest, result)
    title = 'Natural long-context checkpoint comparison' if comparison else 'Natural long-context report'
    parts = [f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>',
             '<style>body{font:15px system-ui;margin:2rem;color:#182230}.scroll{overflow:auto}'
             'table{border-collapse:collapse}th,td{border:1px solid #ddd;padding:.35rem;white-space:nowrap}'
             'img{max-width:980px;width:100%}</style>', f'<h1>{title}</h1>',
             '<p>No estimate pools different contamination statuses. Unverified rows are descriptive, '
             'not evidence of decontamination. Positive gains mean lower NLL at the compared context '
             '(even if shorter), for true rather than altered context, or at the later checkpoint. '
             'Positive and negative parts average max(gain, 0) and min(gain, 0) over all matched tokens '
             'and sum to net gain under each weighting. Micro weights tokens; macro weights documents. '
             'The domain-balanced macro equally weights domain means and equals the macro in a single '
             'domain. Relative reductions divide gain by the same-weighted baseline NLL (if positive). '
             'A C/2 increment uses the exact half-context. Historical comparisons use 8192 tokens.</p>'
             '<p>Monotonicity counts adjacent increases above the unchanged tolerance separately on '
             'aggregate CE curves and on document-mean CE curves. Effective context is the first tested '
             'length to reach the given fraction of the best observed CE gain from 512 or 8192 tokens, '
             'with no estimate if there is no positive gain. Document variance is the population '
             'variance of document means. Work and project counts cover identified IDs and repository '
             'URLs only. Independent-group counts treat unlinked documents as singletons.</p>'
             '<p>BPB covers documents with known positive byte counts. Paired 95% percentile intervals '
             'resample documents within status/domain/subcategory if linkage metadata is absent. '
             'Otherwise, documents within a status linked by any shared group, work, or repository ID '
             'move together, resampled among clusters with the same contamination-status and domain coverage. '
             'Intervals are conditional on their strata, not adjusted for multiple comparisons; '
             'singleton strata contribute no bootstrap variation.</p>',
             ' · '.join(f'<a href="{p.name}">{p.name}</a>' for k, p in paths.items() if k != 'html')]
    if comparison:
        parts.extend(('<h2>Checkpoints</h2>', _html_table(result['checkpoints'])))
    if domain_ce:
        parts.extend(('<h2>Domain cross-entropy and historical gain</h2>',
                      '<p>Token-weighted nats/token within each domain and contamination status. '
                      'Gains compare 8K to 65K; negative gain is a nonnegative degradation magnitude. '
                      'Blank cells indicate an unevaluated context or unavailable gain.</p>', _html_table(domain_ce)))
    if headlines:
        parts.extend(('<h2>Headline context gains by contamination status</h2>', _html_table(headlines)))
    parts.extend(f'<img src="{path.name}" alt="{key.replace("_", " ")}">' for key, path in plots.items())
    parts.extend(('<h2>Aggregate metrics</h2>', _html_table(rows), '</html>\n'))
    paths['html'].write_text('\n'.join(parts), encoding='utf-8')
    return dict(paths, **plots)


def write_report(dest, result, documents, *, token_csv=True):
    """Write JSON, aggregate/document CSV, HTML, SVG and NPZ; token CSV is optional."""
    dest = Path(dest)
    contexts = tuple(sorted(_contexts(result['contexts'])))
    documents = _documents(documents, contexts)
    if [d['document_id'] for d in documents] != [d['document_id'] for d in result['documents']]:
        raise ValueError('report summary and token documents do not align')
    paths = _write_tables(dest, result)
    paths['token_metrics'] = dest / 'token_metrics.npz'
    _write_npz(paths['token_metrics'], documents, contexts)
    token_path = paths.pop('tokens_csv')
    if token_csv:
        _write_token_csv(token_path, [documents], contexts, result['unchanged_tolerance'])
        paths['tokens_csv'] = token_path
    return {key: str(path) for key, path in paths.items()}


def _load_event(path):
    event = json.loads(path.read_text(encoding='utf-8'))
    if event.get('status') != 'complete' or not isinstance(event.get('results'), dict):
        raise ValueError(f'{path}: expected a completed scheduler result')
    results = event['results']
    summary = results.get('summary') or {}
    def setting(key):
        return results.get(key, summary.get(key, event.get(key)))
    hashes = tuple(setting(key) for key in ('protocol_hash', 'corpus_hash'))
    if not all(isinstance(value, str) and value.strip() for value in hashes):
        raise ValueError(f'{path}: protocol_hash and corpus_hash are required')
    report_paths = setting('report_paths') or setting('report') or {}
    archive = Path(setting('token_metrics_path') or report_paths.get('token_metrics', 'token_metrics.npz'))
    if not archive.is_absolute():
        archive = next((p for p in (path.parent / archive, path.parent / archive.name, archive)
                        if p.is_file()), path.parent / archive)
    report = {}
    report_json = report_paths.get('json')
    if report_json:
        named = Path(report_json)
        report_path = next((p for p in (path.parent / named, archive.parent / named.name, named)
                            if p.is_file()), None)
        if report_path is not None:
            report = json.loads(report_path.read_text(encoding='utf-8'))
    elif (archive.parent / 'report.json').is_file():
        report = json.loads((archive.parent / 'report.json').read_text(encoding='utf-8'))
    report_meta = report.get('documents') or []
    raw_meta = setting('documents') or report_meta
    metadata = {row['document_id']: row for row in raw_meta}
    report_metadata = {row['document_id']: row for row in report_meta}
    if len(metadata) != len(raw_meta):
        raise ValueError(f'{path}: duplicate document metadata IDs')
    inline_controls = setting('counterfactuals') or report.get('counterfactuals') or {}
    with np.load(archive, allow_pickle=False) as arrays:
        ids = arrays['document_ids']
        if ids.ndim != 1 or ids.dtype.kind not in 'US' or not len(ids):
            raise ValueError(f'{archive}: expected a nonempty string vector of document IDs')
        ids = ids.astype(str).tolist()
        if len(set(ids)) != len(ids) or (metadata and set(metadata) != set(ids)):
            raise ValueError(f'{archive}: document IDs are duplicated or do not match metadata')
        if set(inline_controls) - set(ids):
            raise ValueError(f'{archive}: counterfactuals reference unknown document IDs')
        contexts = _contexts(_integer_vector(arrays['contexts'], 'contexts'))
        offsets = _integer_vector(arrays['offsets'], 'offsets', len(ids) + 1)
        positions = _integer_vector(arrays['positions'], 'positions')
        targets = _integer_vector(arrays['target_ids'], 'target_ids', len(positions))
        if offsets[0] != 0 or offsets[-1] != len(positions) or np.any(offsets[1:] <= offsets[:-1]):
            raise ValueError(f'{archive}: invalid document offsets')
        byte_counts = (_integer_vector(arrays['target_bytes'], 'target_bytes', len(ids))
                       if 'target_bytes' in arrays else None)
        if byte_counts is not None and np.any(byte_counts < -1):
            raise ValueError(f'{archive}: invalid target_bytes sentinel')
        matrix = {k: arrays[k] for k in ('nll', 'ranks', *(f'{control}_nll' for control in _CONTROLS))
                  if k in arrays}
        if 'nll' not in matrix or any(a.shape != (len(contexts), len(positions)) for a in matrix.values()):
            raise ValueError(f'{archive}: score matrices must have shape [context, flat token]')
        docs = []
        for i, doc_id in enumerate(ids):
            meta = metadata.get(doc_id, {})
            target_bytes = meta.get('target_bytes')
            if byte_counts is not None and byte_counts[i] >= 0:
                if target_bytes is not None and target_bytes != byte_counts[i]:
                    raise ValueError(f'{archive}: target_bytes disagree for {doc_id}')
                target_bytes = int(byte_counts[i])
            span = slice(int(offsets[i]), int(offsets[i + 1]))
            doc = dict(document_id=doc_id, domain=meta.get('domain', 'unknown'),
                       subcategory=meta.get('subcategory', 'unknown'),
                       contamination_status=meta.get('contamination_status', 'unverified'),
                       target_bytes=target_bytes, positions=positions[span], target_ids=targets[span],
                       nll={}, ranks={}, counterfactuals={}, reference=meta.get('reference'))
            for key in _CLUSTER_FIELDS:
                value = meta.get(key)
                if value is None:
                    value = report_metadata.get(doc_id, {}).get(key)
                if value is not None:
                    doc[key] = value
            controls = {int(c): dict(v) for c, v in
                        (inline_controls.get(doc_id) or meta.get('counterfactuals') or {}).items()}
            for j, c in enumerate(contexts):
                doc['nll'][c] = matrix['nll'][j, span]
                if 'ranks' in matrix and np.any(matrix['ranks'][j, span] != 0):
                    doc['ranks'][c] = matrix['ranks'][j, span]
                for control in _CONTROLS:
                    key = f'{control}_nll'
                    if key in matrix and not np.isnan(matrix[key][j, span]).all():
                        controls.setdefault(c, {})[control] = matrix[key][j, span]
            doc['counterfactuals'] = controls
            docs.append(doc)
    return event, hashes, tuple(sorted(contexts)), _documents(docs, contexts)


def _aligned(before, after, path):
    if [d['document_id'] for d in before] != [d['document_id'] for d in after]:
        raise ValueError(f'{path}: checkpoint document IDs do not align')
    for a, b in zip(before, after):
        for key in ('domain', 'subcategory', 'contamination_status', 'positions', 'target_ids'):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f'{path}: {key} do not align for document {a["document_id"]!r}')
        if a['target_bytes'] is not None and b['target_bytes'] is not None and a['target_bytes'] != b['target_bytes']:
            raise ValueError(f'{path}: target_bytes do not align for document {a["document_id"]!r}')


def _align_cluster_metadata(document_sets, order, paths):
    # Old events may lack metadata that another event has for the same corpus.
    # Use one clustering for the entire trajectory, but do not merge conflicts.
    ordered = [document_sets[i] for i in order]
    for docs in zip(*ordered):
        for key in _CLUSTER_FIELDS:
            value = None
            for i, doc in zip(order, docs):
                other = doc.get(key)
                if other is not None:
                    if value is not None and other != value:
                        raise ValueError(f'{paths[i]}: {key} does not align for document {doc["document_id"]!r}')
                    value = other
            if value is not None:
                for doc in docs:
                    doc[key] = value


def _checkpoint_order(events):
    # Use a common unit across the trajectory; never compare token counts with steps.
    for key in ('supervised_tokens_total', 'optimizer_step'):
        if all(isinstance(event.get(key), (int, float)) and math.isfinite(event[key]) for event in events):
            return sorted(range(len(events)), key=lambda i: events[i][key])
    return list(range(len(events)))


def compare_results(paths, dest, *, bootstrap_samples=1000, seed=42, unchanged_tolerance=0.001,
                    token_csv=True):
    """Compare two or more completed events; the earliest checkpoint is the paired baseline."""
    paths = [Path(p) for p in paths]
    paths = [p / 'result.json' if p.is_dir() else p for p in paths]
    if len(set(p.resolve() for p in paths)) != len(paths) or len(paths) < 2:
        raise ValueError('provide at least two distinct completed scheduler results')
    events, hashes, grids, document_sets = zip(*(_load_event(p) for p in paths))
    order = _checkpoint_order(events)
    baseline = order[0]
    contexts = grids[baseline]
    first = document_sets[baseline]
    for i in order[1:]:
        for key, a, b in zip(('protocol_hash', 'corpus_hash'), hashes[i], hashes[baseline]):
            if a != b:
                raise ValueError(f'{paths[i]}: {key} differs from the baseline')
        if grids[i] != contexts:
            raise ValueError(f'{paths[i]}: contexts differ from the baseline')
        _aligned(first, document_sets[i], paths[i])
    _align_cluster_metadata(document_sets, order, paths)
    cluster_ids = _cluster_ids(first)
    settings = _settings(contexts, bootstrap_samples, seed, unchanged_tolerance, clustered=cluster_ids is not None)
    groups = _groups(first)
    weights = _bootstrap_weights(groups, len(first), bootstrap_samples, seed, cluster_ids)
    result = dict(settings, protocol_hash=hashes[baseline][0], corpus_hash=hashes[baseline][1],
                  documents=[_metadata(d) for d in first], checkpoints=[], checkpoint_deltas=[],
                  checkpoint_context_gain_deltas=[], **{key: [] for key in _TABLES})
    for checkpoint, i in enumerate(order):
        docs = document_sets[i]
        event = events[i]
        result['checkpoints'].append(dict(checkpoint_index=checkpoint, result_path=str(paths[i]), **{
            key: event.get(key) for key in ('checkpoint_id', 'optimizer_step', 'supervised_tokens_total')}))
        for key, rows in _tables(docs, groups, weights, contexts, unchanged_tolerance, cluster_ids).items():
            result[key].extend(dict(row, checkpoint_index=checkpoint) for row in rows)
        if checkpoint == 0:
            continue
        for group, indices in groups:
            draws = weights[:, indices]
            coverage = _coverage([docs[j] for j in indices], cluster_ids[indices] if cluster_ids is not None else None)
            prefix = dict(group, checkpoint_index=checkpoint, baseline_checkpoint_index=0, **coverage)
            domains = [docs[j]['domain'] for j in indices] if group['scope'] == 'status' else None
            for c in contexts:
                reference = [first[j]['nll'][c] for j in indices]
                gains = [a - docs[j]['nll'][c] for a, j in zip(reference, indices)]
                result['checkpoint_deltas'].append(dict(prefix, context=c,
                    **_gain_stats(gains, draws, unchanged_tolerance, domains=domains, reference=reference)))
            for a, b in _context_pairs(contexts):
                gains = [(docs[j]['nll'][a] - docs[j]['nll'][b]) -
                         (first[j]['nll'][a] - first[j]['nll'][b]) for j in indices]
                result['checkpoint_context_gain_deltas'].append(dict(prefix, **_pair_fields(a, b),
                    **_gain_stats(gains, draws, unchanged_tolerance, domains=domains)))
    result['headlines'] = _headlines(result)
    output = _write_tables(Path(dest), result, comparison=True, token_csv=token_csv)
    if token_csv:
        _write_token_csv(output['tokens_csv'], [document_sets[i] for i in order], contexts, unchanged_tolerance)
    return result, {key: str(path) for key, path in output.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument('results', nargs='+', type=Path, help='Completed event directories or result.json files')
    parser.add_argument('--output-dir', '-o', type=Path, required=True)
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--unchanged-tolerance', type=float, default=0.001)
    parser.add_argument('--no-token-csv', action='store_true', help='Skip the large per-token comparison CSV')
    args = parser.parse_args(argv)
    try:
        _, outputs = compare_results(args.results, args.output_dir, bootstrap_samples=args.bootstrap_samples,
                                     seed=args.seed, unchanged_tolerance=args.unchanged_tolerance,
                                     token_csv=not args.no_token_csv)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(os.linesep.join(outputs.values()))


if __name__ == '__main__':
    main()
