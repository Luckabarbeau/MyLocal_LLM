"""FP32 symmetric semantic objective and held-out diagnostics, independent of Model D."""
from dataclasses import dataclass
import math

import numpy as np

from .backend import asnumpy, xp


@dataclass(frozen=True)
class LossConfig:
    alignment_weight: float = 0.1
    variance_weight: float = 0.1
    covariance_weight: float = 0.01
    variance_target: float = 1.0
    epsilon: float = 1e-4
    alignment: str = 'cosine'
    regularization: str = 'vicreg'
    directional_first_weight: float = .1
    directional_second_weight: float = .1
    normalization_epsilon: float = 1e-16

    def __post_init__(self):
        if self.alignment not in ('cosine', 'centered_cosine'):
            raise ValueError('alignment must be cosine or centered_cosine')
        if self.regularization not in ('vicreg', 'directional_moments'):
            raise ValueError('unknown semantic regularization')
        if not np.finfo(np.float32).tiny <= self.normalization_epsilon <= np.finfo(np.float32).max:
            raise ValueError('normalization_epsilon must be positive and normal in FP32')
        if not all(math.isfinite(v) and v >= 0 for k, v in vars(self).items()
                   if k not in ('alignment', 'regularization')):
            raise ValueError('JEPA loss settings must be finite and nonnegative')
        if not self.epsilon or not self.variance_target:
            raise ValueError('variance_target and epsilon must be positive')


def _normalize(z, epsilon=1e-16):
    inv = 1 / xp.sqrt(xp.sum(z * z, axis=-1, keepdims=True) + xp.float32(epsilon))
    return z * inv, inv


def _directional(raw, unit, inv, centered_unit, config, equivalence_ids):
    _, b, d = raw.shape
    v = unit.reshape(2*b, d)
    labels = xp.arange(b) if equivalence_ids is None else xp.asarray(equivalence_ids)
    if labels.shape != (b,) or labels.dtype.kind not in 'iu':
        raise ValueError('expected one integer equivalence ID per pair')
    labels = xp.tile(labels, 2)
    valid = labels[:, None] != labels[None, :]
    # No host read of the count. Empty masks have zero numerator and VJP.
    count = xp.maximum(valid.sum(dtype=xp.float32), xp.float32(1))
    gram = (v @ v.T) * valid
    mean = v.mean(axis=0)
    # Symmetric ordered mask: both Gram operands contribute equally.
    g = (gram @ v) * (4 * config.directional_second_weight / count)
    g += mean * (config.directional_first_weight / b)
    grad = (g - v * (g*v).sum(axis=1, keepdims=True)).reshape(raw.shape) * inv

    c = centered_unit.reshape(2*b, d)
    energy = (raw*raw).sum(axis=-1)
    norms = xp.sqrt(energy)
    avg = raw.mean(axis=(0, 1))
    metrics = dict(directional_first=(mean*mean).sum(), directional_second=(gram*gram).sum()/count,
                   centered_positive_cosine=(centered_unit[0]*centered_unit[1]).sum(axis=1).mean(),
                   unrelated_cosine=gram.sum()/count, centered_unrelated_cosine=((c @ c.T)*valid).sum()/count,
                   mean_norm=norms.mean(), mean_squared_norm=energy.mean(), min_norm=norms.min(),
                   max_norm=norms.max(), coordinate_variance=((raw-avg)**2).mean(),
                   common_energy=(avg*avg).sum()/xp.maximum(energy.mean(), xp.float32(config.normalization_epsilon)))
    return grad, metrics


def semantic_loss(z, config=LossConfig(), *, scale=1.0, equivalence_ids=None):
    """Input rows A[0:B], B[0:B]. Return weighted VJP and scalar device metrics.

    VICReg uses separate unbiased covariances; directional moments pool views. No pair or token count
    outside this microbatch enters these statistics.
    """
    if z.ndim != 2 or len(z) % 2 or len(z) < 4 or not z.shape[1]:
        raise ValueError('expected two equal views of at least two pairs')
    b, d = len(z) // 2, z.shape[1]
    raw = z.astype(xp.float32, copy=False).reshape(2, b, d)
    centered = config.alignment == 'centered_cosine'
    aligned = raw - raw.mean(axis=(0, 1), keepdims=True) if centered else raw
    unit, inv = _normalize(aligned, config.normalization_epsilon)
    cosine = (unit[0] * unit[1]).sum(axis=-1)
    alignment = (1 - cosine).mean()
    grad = (unit * cosine[None, :, None] - unit[::-1]) * inv * (config.alignment_weight / b)

    if centered:
        # The joint centering matrix I - 11ᵀ/(2B) is its own transpose.
        grad -= grad.mean(axis=(0, 1), keepdims=True)
        raw_unit, raw_inv = _normalize(raw, config.normalization_epsilon)
        positive = (raw_unit[0] * raw_unit[1]).sum(axis=-1)
    else:
        positive = cosine
        raw_unit, raw_inv = unit, inv

    if config.regularization == 'directional_moments':
        centered_unit = unit if centered else _normalize(
            raw - raw.mean(axis=(0, 1), keepdims=True), config.normalization_epsilon)[0]
        reg, metrics = _directional(raw, raw_unit, raw_inv, centered_unit, config, equivalence_ids)
        metrics.update(alignment=alignment, positive_cosine=positive.mean())
        terms = ('alignment', 'directional_first', 'directional_second')
        for key in terms:
            metrics['weighted_' + key] = metrics[key] * (scale * getattr(config, key + '_weight'))
        metrics['semantic_loss'] = sum(metrics['weighted_' + k] for k in terms)
        return ((grad + reg) * scale).reshape(z.shape), metrics

    x = raw - raw.mean(axis=1, keepdims=True)
    cov = (x.transpose(0, 2, 1) @ x) / (b - 1)
    j = xp.arange(d)
    std = xp.sqrt(cov[:, j, j] + config.epsilon)
    variance = xp.maximum(0, config.variance_target - std).mean()
    cov[:, j, j] = 0
    covariance = (cov * cov).sum() / (2 * d)
    # d||offdiag(C)||²/dX = 4 X offdiag(C)/(B-1); center both VJPs.
    reg = (x @ cov) * (4 * config.covariance_weight)
    reg -= x * (config.variance_weight * (std < config.variance_target) / std)[:, None, :]
    grad += (reg - reg.mean(axis=1, keepdims=True)) / (2 * d * (b - 1))
    metrics = dict(alignment=alignment, variance=variance, covariance=covariance,
                   positive_cosine=positive.mean())
    for key in ('alignment', 'variance', 'covariance'):
        metrics['weighted_' + key] = metrics[key] * (scale * getattr(config, key + '_weight'))
    metrics['semantic_loss'] = sum(metrics['weighted_' + k] for k in ('alignment', 'variance', 'covariance'))
    return (grad * scale).reshape(z.shape), metrics


def embedding_metrics(z, pairs):
    """Evaluation only: positives followed by available negatives in pair order."""
    n = len(pairs)
    indices = [i for i, pair in enumerate(pairs) if pair.negative is not None]
    if n < 2 or len(z) != 2 * n + len(indices):
        raise ValueError('evaluation rows must match pairs and their available negatives')
    unit, _ = _normalize(z.astype(xp.float32, copy=False))
    a, b, c = np.split(asnumpy(unit), [n, 2 * n])
    all_rows = asnumpy(z).astype(np.float32, copy=False)
    raw = all_rows[:2*n]
    mean = raw.mean(axis=0)
    # Apply the positive population mean to C as well, never fit it on C.
    centered = all_rows - mean
    x = centered[:2*n]
    normalized = centered / np.sqrt((centered ** 2).sum(axis=1, keepdims=True) + np.float32(1e-16))
    ca, cb, cc = np.split(normalized, [n, 2*n])
    centered_pos = (ca * cb).sum(axis=1)
    other = (ca.sum(axis=0) @ cb.sum(axis=0) - centered_pos.sum()) / (n * (n-1))
    energy = float((raw ** 2).sum(axis=1).mean())
    direction = (a.sum(axis=0) + b.sum(axis=0)) / (2*n)
    # The smaller Gram matrix has exactly the nonzero covariance spectrum.
    gram = x @ x.T if len(x) < x.shape[1] else x.T @ x
    eigen = np.maximum(np.linalg.eigvalsh(gram / (len(x) - 1)), 0)[::-1]
    eigen = np.pad(eigen, (0, x.shape[1] - len(eigen)))
    mass = eigen[eigen > 0]
    if mass.size:
        mass /= mass.sum()
    pos = (a * b).sum(axis=1)
    result = dict(embedding_norm=float(np.linalg.norm(raw, axis=1).mean()),
                  common_energy=float(mean @ mean) / energy if energy else 0.,
                  directional_concentration=float(direction @ direction),
                  centered_positive_cosine=float(centered_pos.mean()), centered_unrelated_cosine=float(other),
                  centered_cosine_gap=float(centered_pos.mean() - other),
                  dimension_std=raw.std(axis=0, ddof=1).tolist(), covariance_spectrum=eigen.tolist(),
                  effective_rank=float(np.exp(-np.sum(mass * np.log(mass)))) if mass.size else 0.,
                  positive_cosine=float(pos.mean()), negative_count=len(indices),
                  unrelated_cosine=float((a.sum(axis=0) @ b.sum(axis=0) - pos.sum()) / (n * (n-1))))
    if indices:
        margin = pos[indices] - (a[indices] * c).sum(axis=1)
        labels = np.array([pairs[i].classification or 'unclassified' for i in indices])

        def summary(values):
            return dict(count=len(values), discrimination_accuracy=float((values > 0).mean()),
                        positive_negative_margin=float(values.mean()))

        result.update(summary(margin))
        centered_margin = centered_pos[indices] - (ca[indices] * cc).sum(axis=1)
        result.update(centered_discrimination_accuracy=float((centered_margin > 0).mean()),
                      centered_positive_negative_margin=float(centered_margin.mean()))
        result['by_classification'] = {str(k): summary(margin[labels == k]) for k in np.unique(labels)}
    return result
