"""Offline FP64 population diagnostics. Input order: A, B, then available negatives."""
from collections import defaultdict

import numpy as np


EPS = 1e-12


def distribution(x):
    if not len(x):
        return {'n': 0}
    q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99])
    return dict(n=len(x), mean=float(np.mean(x)), std=float(np.std(x)),
                **dict(zip(('p01', 'p05', 'p25', 'median', 'p75', 'p95', 'p99'), q.tolist())))


def unit(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def spectrum(eigenvalues):
    values = np.maximum(eigenvalues, 0.)
    p = values[values > 0]
    if len(p):
        p = p / p.sum()
    sizes = {str(k): int(np.searchsorted(p.cumsum(), k / 100)) + 1 if len(p) else 0
             for k in (90, 95, 99)}
    return dict(top=eigenvalues[:10].tolist(), dimensions=sizes,
                effective_rank=float(np.exp(-p @ np.log(p))) if len(p) else 0.,
                participation_ratio=float(1 / (p @ p)) if len(p) else 0.)


def penalty(matrix):
    upper = matrix[np.triu_indices(len(matrix), 1)]
    return float(2 * (upper @ upper) / len(matrix))


def population(z, arrays, name):
    z = np.asarray(z, np.float64)
    mean = z.mean(axis=0)
    x = z - mean
    cov = x.T @ x / (len(z) - 1)
    var = cov.diagonal()
    corr = cov / np.sqrt(np.outer(var, var) + EPS)
    eigen = np.linalg.eigvalsh(cov)[::-1]
    corr_eigen = np.linalg.eigvalsh(corr)[::-1]
    arrays.update({name + '_' + k: value for k, value in dict(
        mean=mean, std=np.sqrt(var), covariance=cov, correlation=corr,
        eigenvalues=eigen, correlation_eigenvalues=corr_eigen).items()})
    raw = penalty(cov)
    return dict(norm=distribution(np.linalg.norm(z, axis=1)), mean_norm=float(np.linalg.norm(mean)),
                coordinate_std=distribution(np.sqrt(var)), mean_variance=float(var.mean()),
                near_zero=int(np.count_nonzero(var <= EPS)), covariance=raw,
                normalized_covariance=float(raw / (var.mean()**2 + EPS)), correlation=penalty(corr),
                correlation_top=corr_eigen[:10].tolist(), **spectrum(eigen))


def local_stats(z, n, size, target, epsilon):
    """Separate A/B, intact equal-size groups in bank order, no negatives."""
    blocks = n // size
    if not blocks:
        return {'blocks': 0, 'remaining_pairs': n}
    values = []
    for view in (z[:n], z[n:2*n]):
        for group in np.split(view[:blocks*size], blocks):
            x = group - group.mean(axis=0)
            cov = x.T @ x / (size - 1)
            var = cov.diagonal()
            raw = penalty(cov)
            values.append([np.maximum(target - np.sqrt(var + epsilon), 0).mean(), raw,
                           raw / (var.mean()**2 + EPS)])
    return dict(size=size, blocks=blocks, remaining_pairs=n % size,
                **dict(zip(('variance_loss', 'covariance', 'normalized_covariance'),
                           np.mean(values, axis=0).tolist())))


def mismatch(keys):
    # A rotation by the largest group size avoids every known match, including duplicates.
    _, ids, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if counts.max() * 2 > len(keys):
        raise ValueError('cannot permute unrelated situations without reuse')
    order = np.argsort(ids, kind='stable') if counts.max() > 1 else np.random.default_rng(609).permutation(len(keys))
    result = np.empty_like(order)
    result[order] = np.roll(order, counts.max())
    return result


def retrieval(a, b, keys, order, size, negative=None, present=None):
    """Pessimistic first-valid rank; hard pools swap one distractor for the query's C."""
    ranks, injected = [], 0
    for offset in range(0, len(order) - size + 1, size):
        idx = order[offset:offset+size]
        scores = a[idx] @ b[idx].T
        valid = keys[idx, None] == keys[None, idx]
        best = np.where(valid, scores, -np.inf).max(axis=1)
        wrong = ~valid & (scores >= best[:, None] - EPS)
        if negative is not None:
            selected = np.flatnonzero(present[idx] & (~valid).any(axis=1))
            column = (~valid[selected]).argmax(axis=1)
            wrong[selected, column] = negative[idx[selected]] >= best[selected] - EPS
            injected += len(selected)
        ranks.extend((1 + wrong.sum(axis=1)).tolist())
    ranks = np.asarray(ranks)
    return dict(queries=len(ranks), injected=injected, mrr=float(np.mean(1 / ranks)),
                **{f'recall@{k}': float(np.mean(ranks <= k)) for k in (1, 5, 10)})


def geometry(z):
    """Pooled A/B only. Zero vectors contribute zero to Q but count toward M."""
    z = np.asarray(z, np.float64)
    norms = np.linalg.norm(z, axis=1)
    energy = float(np.mean(norms**2))
    mean = z.mean(axis=0)
    v = unit(z)
    direction = v.mean(axis=0)

    def describe(x, divisor):
        gram = (x.T @ x if x.shape[1] <= len(x) else x @ x.T) / divisor
        eigen = np.maximum(np.linalg.eigvalsh(gram)[::-1], 0.)
        eigen = np.pad(eigen, (0, z.shape[1] - len(eigen)))
        total = eigen.sum()
        return dict(eigenvalues=eigen.tolist(), top_energy_fraction=float(eigen[0]/total) if total else None,
                    **spectrum(eigen))

    q = describe(v, len(v))
    square = float(np.sum(np.square(q['eigenvalues'])))
    q['inverse_trace_square'] = 1/square if square else None
    return dict(norm=dict(mean=float(norms.mean()), rms=float(np.sqrt(energy)),
                          min=float(norms.min()), max=float(norms.max())),
                common_energy=float(mean @ mean / energy) if energy else None,
                concentration=float(np.linalg.norm(direction)), directional=q,
                centered_normalized_covariance=describe(v - direction, len(v)-1),
                centered_directional=describe(unit(z - mean), len(z)))


def bank_cosine(a, b, keys, families):
    """Every ordered A-to-B comparison except equal groundings, in bounded tiles."""
    totals = np.zeros((3, 3))
    for start in range(0, len(a), 256):
        idx = slice(start, start+256)
        scores = a[idx] @ b.T
        other = keys[idx, None] != keys[None, :]
        same = families[idx, None] == families[None, :]
        for slot, mask in enumerate((other & same, other & ~same), 1):
            values = scores[mask]
            totals[slot] += (values.size, values.sum(), values @ values)
    totals[0] = totals[1] + totals[2]
    result = {}
    for label, (count, total, squares) in zip(('all', 'within_family', 'across_family'), totals):
        result[label] = dict(n=int(count))
        if count:
            mean = total/count
            result[label].update(mean=float(mean), std=float(np.sqrt(max(0., squares/count - mean**2))))
    return result


def discrimination(z, rows, *, detailed=True):
    n = len(rows)
    keys = np.array([r['grounding'] for r in rows])
    present = np.array([r['negative'] is not None for r in rows])
    u = unit(z)
    a, b, c = u[:n], u[n:2*n], u[2*n:]
    pos = (a * b).sum(axis=1)
    unrelated = (a * b[mismatch(keys)]).sum(axis=1)
    neg = np.zeros(n)
    neg[present] = (a[present] * c).sum(axis=1)
    margin = pos - neg

    def summary(idx):
        sub = idx[present[idx]]
        delta = margin[sub]
        return dict(positive=distribution(pos[idx]), unrelated=distribution(unrelated[idx]),
                    separation=float((pos[idx] - unrelated[idx]).mean()) if len(idx) else None,
                                        negative=distribution(neg[sub]),
                    margin=distribution(delta), ties=int(np.count_nonzero(delta == 0)),
                    near_ties=int(np.count_nonzero(abs(delta) <= 1e-6)),
                    accuracy=float(np.mean(delta > 0)) if len(delta) else None)

    result = summary(np.arange(n))
    result['zero_norm'] = int(np.count_nonzero(~u.any(axis=1)))
    if not detailed:
        return result
    groups = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        for field in ('family', 'section', 'facts', 'depth', 'mutation', 'classification'):
            if r[field] is not None:
                groups[field][str(r[field])].append(i)
        length = max(len(r['a']), len(r['b']))
        groups['max_view_length'][str(1 << (length - 1).bit_length())].append(i)
    result['groups'] = {field: {label: summary(np.array(idx)) for label, idx in values.items()}
                        for field, values in groups.items()}
    result['bank_unrelated'] = bank_cosine(a, b, keys, np.array([r['family'] for r in rows]))
    eligible = np.array([i for i in np.flatnonzero(present)
                         if rows[i]['mutation'] not in ('remove_fact', 'constraint_removal')], dtype=int)
    length = np.array([len(rows[i]['b']) == len(rows[i]['negative']) for i in eligible], bool)
    vocab = np.array([set(rows[i]['b']) == set(rows[i]['negative']) for i in eligible], bool)
    result['negative_subsets'] = dict(excluding_removals=summary(eligible),
                                      matched_length=summary(eligible[length]),
                                      matched_vocabulary=summary(eligible[vocab]),
                                      matched_both=summary(eligible[length & vocab]))
    result['within_family_retrieval'] = {}
    for family, members in groups['family'].items():
        idx = np.asarray(members)
        if len(np.unique(keys[idx])) > 1:
            size = min(len(idx), 1024)
            result['within_family_retrieval'][family] = dict(
                pool_size=size, **retrieval(a, b, keys, idx, size))
    orders = dict(random=np.random.default_rng(941).permutation(n),
                  hard=np.array(sorted(range(n), key=lambda i: (rows[i]['family'], rows[i]['names'],
                                                                sorted(set(rows[i]['a']))))))
    result['retrieval'] = {name: {str(k): retrieval(a, b, keys, order, k,
                            neg if name == 'hard' else None, present)
                            for k in (32, 128, 512, 1024) if k <= n} for name, order in orders.items()}
    return result


def analyze(z, rows, arrays, *, size=32, target=1., epsilon=1e-4):
    n = len(rows)
    z = np.asarray(z, np.float64)
    if (n < 2 or z.ndim != 2 or len(z) != 2*n + sum(r['negative'] is not None for r in rows)
            or not np.isfinite(z).all()):
        raise ValueError('invalid embedding bank')
    populations = {key: population(x, arrays, key) for key, x in
                   [('a', z[:n]), ('b', z[n:2*n]), ('pooled', z[:2*n])]}
    return dict(populations=populations, geometry=geometry(z[:2*n]), local=local_stats(z, n, size, target, epsilon),
                raw=discrimination(z, rows), centered=discrimination(z - arrays['pooled_mean'], rows))
