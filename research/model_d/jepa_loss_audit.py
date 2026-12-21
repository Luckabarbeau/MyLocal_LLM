"""Synthetic CPU audit: python -m research.model_d.jepa_loss_audit (no model/data I/O)."""
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

if os.environ.get('MINI_LLM_BACKEND', 'numpy').lower() != 'numpy':
    raise RuntimeError('This audit requires MINI_LLM_BACKEND=numpy')
if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from mini_llm.backend import xp
from mini_llm.jepa_loss import LossConfig, semantic_loss

if xp is not np:
    raise RuntimeError('A non-NumPy backend is already loaded')

SEED = 7319
TRIALS = 16
BATCHES = (16, 32, 64, 128, 256, 512, 1024, 2048)
DIMS = (64, 128, 256, 512, 1024)
SCALES = (.01, .1, .25, .5, 1., 2., 4.)
TERMS = ('alignment', 'variance', 'covariance')
DEFAULT = LossConfig()
ISOLATED = {name: LossConfig(*(float(i == j) for j in range(3)))
            for i, name in enumerate(TERMS)}


def reference(z, config=DEFAULT, scale=1.):
    """FP64 objective and VJP. Count each unordered covariance pair once per view."""
    raw = np.asarray(z, dtype=np.float64)
    n, d = len(raw) // 2, raw.shape[1]
    centered = config.alignment == 'centered_cosine'
    a, b = np.split(raw - raw.mean(axis=0) if centered else raw, 2)
    aa = np.einsum('ij,ij->i', a, a) + 1e-16
    bb = np.einsum('ij,ij->i', b, b) + 1e-16
    denom = np.sqrt(aa * bb)
    cos = np.einsum('ij,ij->i', a, b) / denom
    da = a * (cos / aa)[:, None] - b / denom[:, None]
    db = b * (cos / bb)[:, None] - a / denom[:, None]
    grad = np.stack((da, db)) * (config.alignment_weight / n)
    if centered:
        grad -= grad.reshape(2*n, d).sum(axis=0) / (2*n)
    variance = covariance = 0.
    for view, g in zip(np.split(raw, 2), grad):
        std = np.sqrt(view.var(axis=0, ddof=1) + config.epsilon)
        variance += np.maximum(config.variance_target - std, 0.).sum() / (2 * d)
        upper = np.triu(np.atleast_2d(np.cov(view.T, ddof=1)), k=1)
        covariance += np.sum(upper ** 2) / d
        # Differentiate with respect to each centered observation. Both terms
        # already sum to zero over observations in exact arithmetic.
        x = view - view.mean(axis=0)
        g -= config.variance_weight * x * (std < config.variance_target) / (2 * d * (n - 1) * std)
        g += (2 * config.covariance_weight / (d * (n - 1))) * (x @ (upper + upper.T))
    units = raw / np.sqrt((raw**2).sum(axis=1, keepdims=True) + 1e-16)
    metrics = dict(positive_cosine=(units[:n] * units[n:]).sum(axis=1).mean(), alignment=1. - cos.mean(),
                   variance=variance, covariance=covariance)
    for name in TERMS:
        metrics['weighted_' + name] = metrics[name] * getattr(config, name + '_weight') * scale
    metrics['semantic_loss'] = sum(metrics['weighted_' + name] for name in TERMS)
    return grad.reshape(z.shape) * scale, metrics


def gradient_error(actual, expected):
    actual = actual.astype(np.float64)
    difference = actual - expected
    norm = np.linalg.norm(expected)
    return dict(norm=np.linalg.norm(actual), reference_norm=norm,
                max_abs=np.abs(difference).max(),
                relative_l2=np.linalg.norm(difference) / norm if norm else None)


def compare(z, config=DEFAULT, scale=1.):
    expected, metrics = reference(z, config, scale)
    actual, values = semantic_loss(z, config, scale=scale)
    return dict(config=asdict(config), scale=scale, shape=list(z.shape),
                production={k: float(v) for k, v in values.items()}, reference=metrics,
                abs_error={k: abs(float(values[k]) - v) for k, v in metrics.items()},
                gradient=gradient_error(actual, expected))


def differences(z, config, scale, step):
    """Central differences of the FP64 scalar, never the rounded production output."""
    z = z.astype(np.float64)
    analytical, _ = reference(z, config, scale)
    production, _ = semantic_loss(z, config, scale=scale)
    numerical = np.empty_like(z)
    for index in np.ndindex(z.shape):
        original = z[index]
        z[index] = original + step
        plus = reference(z, config, scale)[1]['semantic_loss']
        z[index] = original - step
        minus = reference(z, config, scale)[1]['semantic_loss']
        z[index] = original
        numerical[index] = (plus - minus) / (2 * step)
    worst = np.unravel_index(np.abs(analytical - numerical).argmax(), z.shape)
    return dict(step=step, analytical=analytical[worst], numerical=numerical[worst],
                index=list(map(int, worst)), fp64=gradient_error(analytical, numerical),
                production=gradient_error(production, numerical))


def examples():
    rng = np.random.default_rng(SEED)
    z = rng.standard_normal((32, 8))
    rank_one = rng.standard_normal((32, 1)) @ rng.standard_normal((1, 8))
    correlated = rank_one + .01 * z
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    return dict(gaussian=z, identical_positives=np.tile(z[:16], (2, 1)),
                constant=np.ones_like(z), zero=np.zeros_like(z), rank_one=rank_one,
                highly_correlated=correlated, rotated=correlated @ q, tiny=z * 1e-10)


def collapse():
    rows = []
    config = ISOLATED['variance']
    # Balanced signs make the center exact in FP64, with a known gradient direction.
    signs = np.tile([[1., -1.], [-1., 1.]], (16, 4))
    for center in (0., 1.):
        for amplitude in (0., 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
            z = center + amplitude * signs
            result = compare(z, config)
            dz, _ = semantic_loss(z, config)
            rounded, _ = reference(z.astype(np.float32), config)
            rows.append(dict(center=center, amplitude=amplitude, **result,
                             rounded_input_reference_norm=np.linalg.norm(rounded),
                             gradient_dot_perturbation=np.sum(dz * (z - center))))
    return rows


def gaussian_view(view):
    """Return one view's variance hinge and covariance penalty; consumes view in place."""
    n, d = view.shape
    view -= view.mean(axis=0)
    diagonal = np.einsum('ij,ij->j', view, view) / (n - 1)
    variance = np.maximum(DEFAULT.variance_target - np.sqrt(diagonal + DEFAULT.epsilon), 0).mean()
    if n < d:
        # ||X'X||_F² = ||XX'||_F². Subtract the feature diagonal, not the row diagonal.
        gram = view @ view.T
        off = np.einsum('ij,ij->', gram, gram) / (n - 1)**2 - diagonal @ diagonal
    else:
        cov = (view.T @ view) / (n - 1)
        np.fill_diagonal(cov, 0.)
        off = np.einsum('ij,ij->', cov, cov)
    return variance, off / d


def noise_cell(n, d, trials=TRIALS):
    rng = np.random.default_rng([SEED, n, d])
    samples = []
    for _ in range(trials):
        a = rng.standard_normal((n, d))
        b = rng.standard_normal((n, d))
        norm2_a = np.einsum('ij,ij->i', a, a) + 1e-16
        norm2_b = np.einsum('ij,ij->i', b, b) + 1e-16
        alignment = 1 - (np.einsum('ij,ij->i', a, b) / np.sqrt(norm2_a * norm2_b)).mean()
        local = None
        if d == 512 and n >= 32:
            # Same rows, separately re-centered in each 32-pair microbatch.
            local = np.mean([gaussian_view(chunk.copy())[1] for view in (a, b)
                             for chunk in np.split(view, n // 32)])
        variance, covariance = np.mean([gaussian_view(a), gaussian_view(b)], axis=0)
        samples.append((alignment, variance, covariance, local))
        del a, b
    row = dict(B=n, d=d, trials=trials, expected_covariance=(d - 1) / (n - 1))
    for key, values in zip((*TERMS, 'local_covariance'), zip(*samples)):
        if values[0] is None:
            continue
        row[key] = np.mean(values)
        row[key + '_sd'] = np.std(values, ddof=1)
        row[key + '_se'] = row[key + '_sd'] / np.sqrt(trials)
        if key in TERMS:
            row['weighted_' + key] = row[key] * getattr(DEFAULT, key + '_weight')
    row['semantic_loss'] = sum(row['weighted_' + key] for key in TERMS)
    if 'local_covariance' in row:
        row.update(microbatches=n // 32, expected_local_covariance=(d - 1) / 31,
                   local_to_global=row['local_covariance'] / row['covariance'])
    return row


def accumulation(z, count):
    """Compare production covariance losses and input VJPs in original A/B order."""
    config = ISOLATED['covariance']
    pooled, metrics = semantic_loss(z, config)
    views = z.reshape(2, len(z) // 2, -1)
    local = np.empty_like(views, dtype=np.float64)
    total = 0.
    for batch, out in zip(np.split(views, count, axis=1), np.split(local, count, axis=1)):
        dz, values = semantic_loss(batch.reshape(-1, z.shape[1]), config, scale=1. / count)
        out[:] = dz.reshape(batch.shape)
        total += float(values['semantic_loss'])
    pooled = pooled.astype(np.float64).reshape(views.shape)
    return dict(microbatches=count, pairs_per_batch=views.shape[1] // count, d=z.shape[1],
                local=total, pooled=float(metrics['semantic_loss']),
                local_gradient_norm=np.linalg.norm(local), pooled_gradient_norm=np.linalg.norm(pooled),
                gradient_cosine=np.vdot(local, pooled) / (np.linalg.norm(local) * np.linalg.norm(pooled)))


def main():
    start = time.monotonic()
    output = Path(tempfile.mkdtemp(prefix='jepa-loss-audit-', dir='/tmp'))
    rng = np.random.default_rng(SEED + 1)
    small = rng.standard_normal((12, 5))
    mixed = LossConfig(.37, .23, .019, variance_target=1.2, epsilon=.002)
    configs = {**ISOLATED, 'default': DEFAULT, 'mixed': mixed}
    cases = {key: {name: compare(z, cfg, .7) for name, cfg in configs.items()}
             for key, z in examples().items()}
    finite = {name: [differences(small, cfg, .7, h) for h in (1e-4, 1e-5, 1e-6)]
              for name, cfg in configs.items()}
    base = rng.standard_normal((64, 512))
    scaling = {str(c): {name: compare(c * base, cfg) for name, cfg in configs.items() if name != 'mixed'}
               for c in SCALES}
    result = dict(seed=SEED, numpy=np.__version__, trials=TRIALS, default=asdict(DEFAULT),
                  cases=cases, finite_differences=finite, collapse=collapse(), scaling=scaling,
                  loss_scale=[compare(small, mixed, s) for s in (0., .125, 1., 2.)],
                  accumulation=accumulation(rng.standard_normal((512, 512)), 8))
    rows = [noise_cell(n, d) for n in BATCHES for d in DIMS]
    with (output / 'gaussian.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    result.update(seconds=time.monotonic() - start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (output / 'audit.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(output)


if __name__ == '__main__':
    main()
