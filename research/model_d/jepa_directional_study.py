"""Independent FP64 directional loss oracle and CPU-only characterization."""
import argparse
import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Config:
    alignment: str = 'cosine'
    normalization_epsilon: float = 1e-16
    alignment_weight: float = .1
    directional_first_weight: float = .1
    directional_second_weight: float = .1


TERMS = ('alignment', 'directional_first', 'directional_second')
GRID = tuple(product((.01, .03, .1, .3), (.1, .3, 1., 3.)))
RANKS = (2, 8, 16, 32, 64, 128, 256, 512)
CACHES = {'A100': 'control-90-100', 'C100': 'centered-90-100', 'B500': 'gpu-490-500'}


def normalize(x, eps=1e-16):
    radius = np.sqrt((x*x).sum(axis=1, keepdims=True) + eps)
    u = x / radius

    def pullback(g):
        return (g - u * (g*u).sum(axis=1, keepdims=True)) / radius

    return u, pullback


def components(z, config, equivalence_ids=None):
    x = np.asarray(z, dtype=np.float64)
    if x.ndim != 2 or not len(x) or len(x) % 2 or not x.shape[1]:
        raise ValueError('expected stacked A/B rows')
    m = len(x)
    b = m // 2
    ids = np.arange(b) if equivalence_ids is None else np.asarray(equivalence_ids)
    if ids.shape != (b,) or ids.dtype.kind not in 'iu':
        raise ValueError('expected one integer per pair')
    labels = np.tile(ids, 2)
    u, back = normalize(x, config.normalization_epsilon)
    positive = (u[:b]*u[b:]).sum(axis=1).mean()
    if config.alignment == 'centered_cosine':
        v, align_back = normalize(x - x.mean(axis=0), config.normalization_epsilon)
    elif config.alignment == 'cosine':
        v, align_back = u, back
    else:
        raise ValueError(config.alignment)
    alignment = (1 - (v[:b]*v[b:]).sum(axis=1)).mean()
    ga = align_back(-np.roll(v, b, axis=0) / b)
    if config.alignment == 'centered_cosine':
        ga -= ga.mean(axis=0)

    mean = u.mean(axis=0)
    first = mean @ mean
    gf = back(2 * mean / m)
    excluded = labels[:, None] == labels[None, :]
    count = m*m - np.count_nonzero(excluded)
    gram = u @ u.T
    gram[excluded] = 0
    # Both endpoints contribute, and both orderings occur in the denominator.
    second = np.sum(gram*gram) / max(count, 1)
    gs = back((4 / max(count, 1)) * (gram @ u))
    return np.array([alignment, first, second]), np.stack([ga, gf, gs]), positive, count


def reference(z, config, scale=1., equivalence_ids=None):
    values, grads, positive, count = components(z, config, equivalence_ids)
    weights = scale * np.array([getattr(config, k + '_weight') for k in TERMS])
    metrics = dict(zip(TERMS, values))
    metrics.update(('weighted_' + k, w*v) for k, w, v in zip(TERMS, weights, values))
    metrics.update(positive_cosine=positive, semantic_loss=weights @ values,
                   comparison_count=count)
    return np.einsum('i,ijk->jk', weights, grads), metrics


def sample(rng, m, kind, duplicate):
    n = m//2 if duplicate else m
    if kind in ('identical', 'opposite'):
        x = np.ones((n, 1))
        if kind == 'opposite':
            x[::2] = -1
            rng.shuffle(x)
    else:
        x = normalize(rng.normal(size=(n, kind)))[0]
    return np.tile(x, (2, 1)) if duplicate else x


def measure(x):
    values, grads, _, _ = components(x, Config())
    flat = grads.reshape(3, -1)
    return values, flat @ flat.T, flat @ x.ravel()


def describe(stats, first=.1, second=.1):
    values, gram, radial = stats
    w = np.array([.1, first, second])
    norms = np.sqrt(np.diag(gram))
    result = dict(zip(TERMS, values))
    result.update(loss=w @ values, grad_norm=np.sqrt(max(0., w @ gram @ w)),
                  log_scale_derivative=w @ radial, alignment_norm=.1*norms[0])
    for i, name in enumerate(('first', 'second'), 1):
        denom = norms[i]*norms[0]
        result[name+'_norm'] = w[i]*norms[i]
        result[name+'_loss'] = w[i]*values[i]
        result[name+'_cos_alignment'] = gram[i, 0]/denom if denom else np.nan
    result['descent_dot_alignment'] = w @ gram[:, 0] * .1
    return result


def summary(rows):
    out = {}
    for key in rows[0]:
        vals = np.array([row[key] for row in rows])
        vals = vals[np.isfinite(vals)]
        out[key] = vals.mean() if vals.size else np.nan
        out[key+'_std'] = vals.std() if vals.size else np.nan
    return out


def distributions(rng, repeats):
    for m, kind, dup in product((16, 32, 64, 128, 256, 512, 1024),
                                ('identical', 'opposite', *RANKS), (False, True)):
        rows = [describe(measure(sample(rng, m, kind, dup))) for _ in range(repeats)]
        yield dict(m=m, distribution=kind, duplicate=dup, **summary(rows))


def screen(rng, repeats, cache):
    def grid(name, stats):
        for f, s in GRID:
            rows = [describe(t, f, s) for t in stats]
            yield dict(source=name, batches=len(rows), first=f, second=s, **summary(rows))

    for kind, dup in product(('identical', 'opposite', *RANKS), (False, True)):
        name = str(kind) + ('_duplicate' if dup else '_independent')
        yield from grid(name, [measure(sample(rng, 64, kind, dup)) for _ in range(repeats)])
    for name, folder in CACHES.items():
        path = cache / name / 'arrays.npz'
        with np.load(path if path.exists() else cache / folder / '001/arrays.npz') as data:
            x = data['embeddings'][:8192].astype(np.float64).reshape(2, 128, 32, 512)
        yield from grid(name, [measure(batch.reshape(64, 512)) for batch in x.transpose(1, 0, 2, 3)])


def probes(rng):
    for dup in (False, True):
        base = np.pad(sample(rng, 64, 64, dup), ((0, 0), (0, 1)))
        for axis, levels in [('scale', (0., 1e-12, 1e-10, 1e-8, 1e-6, .01, 1., 100.)),
                             ('common', (0., .01, .1, .3, 1., 3., 10., 100.))]:
            for level in levels:
                x = base.copy()
                if axis == 'scale':
                    x *= level
                    tangent = base
                else:
                    x[:, -1] = level
                    tangent = np.zeros_like(x)
                    tangent[:, -1] = 1
                g, metrics = reference(x, Config())
                u, _ = normalize(x)
                valid = np.arange(len(x)) % (len(x)//2)
                unrelated = (u @ u.T)[valid[:, None] != valid[None, :]].mean()
                yield dict(axis=axis, level=level, duplicate=dup, unrelated_cosine=unrelated,
                           derivative=(g*tangent).sum(),
                           norm=np.linalg.norm(g), **metrics)


def recovery(rng):
    exact = np.zeros((64, 64))
    exact[:, 0] = 1
    opposite = exact.copy()
    opposite[::2] *= -1
    healthy = sample(rng, 64, 64, False)
    noise = .001 * healthy
    low = np.pad(sample(rng, 64, 2, True), ((0, 0), (0, 62)))
    cases = dict(exact=exact, perturbed=exact+noise, antipodal=opposite,
                 antipodal_noise=opposite+noise, anisotropic=healthy+2*exact,
                 healthy=healthy, low_rank=low, low_rank_noise=low+noise)
    for name, initial in cases.items():
        x = normalize(initial)[0]
        for step in range(501):
            g, metrics = reference(x, Config())
            if step in (0, 1, 10, 50, 100, 250, 500):
                spectrum = np.linalg.svd(x, compute_uv=False)**2
                yield dict(case=name, step=step, norm=np.linalg.norm(g),
                           participation=spectrum.sum()**2/(spectrum@spectrum), **metrics)
            if step < 500:
                x = normalize(x - 16*g)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--repeats', type=int, default=12)
    parser.add_argument('--cache', type=Path, default=Path(__file__).parent/'artifacts/jepa_evaluation')
    parser.add_argument('--output', type=Path, required=True, help='fresh study directory')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('positive repeats required')
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(exist_ok=False)
    for name, rows in [('distributions', distributions(rng, args.repeats)),
                       ('screen', screen(rng, args.repeats, args.cache)),
                       ('probes', probes(rng)), ('recovery', recovery(rng))]:
        with (args.output / (name+'.csv')).open('x', newline='') as stream:
            for i, row in enumerate(rows):
                if not i:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
        print(name, i+1, 'rows')


if __name__ == '__main__':
    main()
