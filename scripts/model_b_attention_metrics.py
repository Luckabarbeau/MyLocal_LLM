"""Float64, CPU structural diagnostics shared by the Model B evolution study."""

from itertools import combinations
import math

import numpy as np

from scripts.analyze_model_b_kv_specialization import cosine_matrix, gram_inner, rank_stats, stats, subspace


ZERO_RTOL = 1e-12
SVD_RTOL = 1e-10
LEADING_RANKS = (8, 16, 32, 64)


def cosine(dot, n, m):
    return float(np.clip(dot / (n*m), -1, 1)) if n > 0 and m > 0 else None


def sizes(old_sq, new_sq, d_sq, dot):
    a, b, d = (math.sqrt(max(0, x)) for x in (old_sq, new_sq, d_sq))
    return dict(old_norm=a, new_norm=b, absolute_change=d,
                relative_change=d/a if a else None, norm_ratio=b/a if a else None,
                weight_cosine=cosine(dot, a, b))


def directional(old_sq, recovery_sq, dot, old_scale, recovery_scale):
    a, b = math.sqrt(max(0, old_sq)), math.sqrt(max(0, recovery_sq))
    if a <= ZERO_RTOL * old_scale or b <= ZERO_RTOL * recovery_scale:
        return dict(cosine=None, parallel=None, orthogonal=None, parallel_fraction=None)
    c = cosine(dot, a, b)
    return dict(cosine=c, parallel=b*c, orthogonal=b*math.sqrt(max(0, 1-c*c)), parallel_fraction=c)


def reversal(boot_sq, recovery_sq, dot, scale):
    a, b = math.sqrt(max(0, boot_sq)), math.sqrt(max(0, recovery_sq))
    if a <= ZERO_RTOL * scale:
        return None
    ratio = -dot / boot_sq
    orth = math.sqrt(max(0, recovery_sq - (dot/a)**2))
    return dict(coefficient=ratio, orthogonal_norm=orth, orthogonal_over_boot_norm=orth/a,
                recovery_norm=b, remaining_norm=math.hypot((1-ratio)*a, orth),
                remaining_over_boot_norm=math.hypot(1-ratio, orth/a))


def inner(x, y):
    return float(np.vdot(x, y))


def matrix_metrics(arrays, intervals, *, boot=False, chunk_rows=256):
    """Stream row tiles (including tied embeddings); references are already shape-aligned."""
    rows = next(iter(arrays.values())).shape[0]
    norm = dict.fromkeys(arrays, 0.0)
    disp = dict.fromkeys(intervals, 0.0)
    dots = dict.fromkeys(intervals, 0.0)
    direction_dot = boot_dot = 0.0
    for lo in range(0, rows, chunk_rows):
        x = {k: np.asarray(v[lo:lo+chunk_rows], dtype=np.float64) for k, v in arrays.items()}
        for k, v in x.items():
            norm[k] += inner(v, v)
        for interval, (a, b) in intervals.items():
            change = x[b] - x[a]
            disp[interval] += inner(change, change)
            dots[interval] += inner(x[a], x[b])
        recovery = x['E'] - x['C']
        direction_dot += inner(x['B']-x['A'], recovery)
        if boot:
            boot_dot += inner(x['C']-x['B'], recovery)
    results = {label: sizes(norm[a], norm[b], disp[label], dots[label]) for label, (a, b) in intervals.items()}
    ref_a, ref_c = math.sqrt(norm['A']), math.sqrt(norm['C'])
    direction = directional(disp['A_B'], disp['C_E'], direction_dot, ref_a, ref_c)
    rev = reversal(disp['B_C'], disp['C_E'], boot_dot, math.sqrt(norm['B'])) if boot else None
    return results, direction, rev


def lowrank_inner(a, b):
    return gram_inner(*a, *b)


def operator_delta(old, new):
    a, b = old
    c, d = new
    # (c-a)dᵀ + a(d-b)ᵀ: stable when snapshots are similar or identical.
    return np.concatenate([c-a, a], axis=1), np.concatenate([d, d-b], axis=1)


def operator_metrics(old, new):
    a, b = old
    c, d = new
    x, y = c-a, d-b
    terms = ((x, b), (a, y), (x, y))
    g = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(i, 3):
            g[i, j] = g[j, i] = lowrank_inner(terms[i], terms[j])
    baseline = lowrank_inner(old, old)
    result = sizes(baseline, lowrank_inner(new, new), float(g.sum()), lowrank_inner(old, new))
    norms = np.sqrt(np.maximum(0, g.diagonal()))
    orig = result['old_norm']
    for name, size in zip(('left_only', 'right_only', 'interaction'), norms):
        result[name+'_absolute'] = float(size)
        result[name+'_relative'] = float(size/orig) if orig else None
    result['component_inner_products'] = g.tolist()
    result['component_pair_cosine'] = [[cosine(g[i, j], norms[i], norms[j]) for j in range(3)] for i in range(3)]
    # The differences to these counterfactuals are the individual contributions above.
    result['mixed_operator_norms'] = {
        'new_left_old_right': math.sqrt(max(0, lowrank_inner((c,b),(c,b)))),
        'old_left_new_right': math.sqrt(max(0, lowrank_inner((a,d),(a,d)))),
    }
    return result


def operator_directions(factors):
    ordinary = operator_delta(factors['A'], factors['B'])
    boot = operator_delta(factors['B'], factors['C'])
    recovery = operator_delta(factors['C'], factors['E'])
    ordinary_sq, boot_sq, recovery_sq = (lowrank_inner(v,v) for v in (ordinary, boot, recovery))
    scale = [math.sqrt(max(0,lowrank_inner(factors[k],factors[k]))) for k in 'ABC']
    return (directional(ordinary_sq,recovery_sq,lowrank_inner(ordinary,recovery),scale[0],scale[2]),
            reversal(boot_sq,recovery_sq,lowrank_inner(boot,recovery),scale[1]))


def rope_left(x, distance, base):
    """Q-side factors for q at p, k at p-distance; repository's interleaved RoPE."""
    angle = distance * base ** (-np.arange(0, x.shape[1], 2, dtype=np.float64)/x.shape[1])
    c, s = np.cos(angle), np.sin(angle)
    result = np.empty_like(x, dtype=np.float64)
    a, b = x[:,0::2], x[:,1::2]
    result[:,0::2] = a*c-b*s
    result[:,1::2] = a*s+b*c
    return result / math.sqrt(x.shape[1])


def sparse_independence(sparse, others):
    # Direct SVD, not eigenvalues of a squared-condition Gram matrix: duplicated
    # migration columns must not manufacture spurious directions.
    u, s, _ = np.linalg.svd(np.concatenate(others, axis=1), full_matrices=False)
    ranks = dict(full=int(np.count_nonzero(s > s[0]*SVD_RTOL)), thresholded=int(np.count_nonzero(s > s[0]*1e-2)))
    ranks.update({f'leading{k}': min(k,ranks['full']) for k in (32,64,128)})
    n = inner(sparse,sparse)
    result = dict(sibling_ranks=ranks)
    for name,r in ranks.items():
        basis = u[:,:r]
        residual = sparse-basis@(basis.T@sparse)
        result[name+'_energy'] = inner(residual,residual)/n if n else None
    return result


def specialization(weights, original, labels, *, sparse_head):
    """Extend the existing sibling diagnostics without rereading Q/O or momentum."""
    cos = cosine_matrix(weights)
    factors = [np.linalg.svd(w, full_matrices=False)[:2] for w in weights]
    norms = [math.sqrt(inner(w,w)) for w in weights]
    head_rows = []
    for i,(u,s) in enumerate(factors):
        before = original[i//4]
        denom = math.sqrt(inner(before,before))
        head_rows.append(dict(head=i,pattern=labels[i],legacy_group=i//4,spectrum=rank_stats(s),
                              relative_to_migration=float(np.linalg.norm(weights[i]-before))/denom))
    groups = []
    for g in range(4):
        ids = range(4*g,4*g+4)
        s = np.linalg.svd(np.concatenate([weights[i] for i in ids], axis=1), compute_uv=False)
        r = rank_stats(s)
        r['energy_outside_leading_64'] = float(np.sum(s[64:]**2)/np.sum(s*s))
        groups.append(dict(legacy_group=g,current=r))
    siblings, cross = [], []
    for i,j in combinations(range(16),2):
        d = float(2*np.linalg.norm(weights[i]-weights[j])/(norms[i]+norms[j]))
        record = dict(heads=[i,j],divergence=d,weight_cosine=cos[i][j])
        if i//4 != j//4:
            cross.append(record)
            continue
        r = min(head_rows[h]['spectrum']['numerical_rank_rtol_1e_10'] for h in (i,j))
        record['legacy_group'] = i//4
        record['subspaces'] = {str(k):subspace(factors[i][0],factors[j][0],k) if k <= r else None for k in LEADING_RANKS}
        record['subspaces']['full'] = subspace(factors[i][0],factors[j][0],r) if r else None
        siblings.append(record)
    independence = None
    if sparse_head is not None:
        g = sparse_head//4
        independence = sparse_independence(weights[sparse_head],[weights[i] for i in range(g*4,g*4+4) if i!=sparse_head])
    return dict(heads=head_rows, weight_cosine=cos, sibling_pairs=siblings, cross_group_pairs=cross,
                collective=groups, independence=independence)


def aggregate(rows, fields):
    result = dict(count=len(rows), parameter_count=sum(r.get('numel',0) for r in rows))
    result.update({f:stats(r.get(f) for r in rows) for f in fields})
    n = math.fsum(r['old_norm']**2 for r in rows)
    d = math.fsum(r['absolute_change']**2 for r in rows)
    result['pooled_relative'] = math.sqrt(d/n) if n else None
    for key, field in (('parameter_count_weighted_relative','relative_change'),
                       ('parameter_count_weighted_relative_per_billion','relative_per_billion')):
        usable = [r for r in rows if r.get(field) is not None and r.get('numel',0)]
        numel = sum(r['numel'] for r in usable)
        result[key] = math.fsum(r[field]*r['numel'] for r in usable)/numel if numel else None
    return result
