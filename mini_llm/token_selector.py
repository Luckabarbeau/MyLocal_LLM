"""Independent NumPy future-value estimator; no decoder parameters or state."""
from dataclasses import dataclass
import numpy as np


TARGETS = ('expectation', 'search_best')


def features(logits, ids, horizon):
    z = np.asarray(logits, dtype=np.float64)
    ids = np.asarray(ids)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all():
        raise ValueError('expected one finite raw vocabulary logit vector')
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in 'iu' or
                                     ids.min() < 0 or ids.max() >= z.size)):
        raise ValueError('invalid candidate ids')
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('expected positive integer horizon')
    ids = ids.astype(np.intp)
    gap = z - z.max()
    lp = gap - np.log(np.exp(gap).sum())
    p = np.exp(lp)
    entropy = -p @ lp
    return np.column_stack(np.broadcast_arrays(
        p[ids], lp[ids], gap[ids], entropy, p.max(), entropy * p[ids],
        np.log(float(horizon)), p[ids] * np.log(float(horizon))))


@dataclass
class TokenSelector:
    target: str
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    hidden: np.ndarray | None = None

    def __post_init__(self):
        if self.target not in TARGETS:
            raise ValueError('unknown selector target')
        if self.hidden is not None and (self.hidden.ndim != 2 or self.hidden.shape[0] != 9
                                        or not np.isfinite(self.hidden).all()):
            raise ValueError('invalid hidden layer')
        size_out = 9 if self.hidden is None else self.hidden.shape[1] + 1
        for a, size in ((self.center, 8), (self.scale, 8), (self.weights, size_out)):
            if a.shape != (size,) or not np.isfinite(a).all():
                raise ValueError('invalid selector parameters')
        if np.any(self.scale <= 0):
            raise ValueError('invalid selector scale')

    def predict(self, logits, ids, horizon):
        x = (features(logits, ids, horizon) - self.center) / self.scale
        if self.hidden is not None:
            x = np.tanh(x @ self.hidden[:-1] + self.hidden[-1])
        rate = x @ self.weights[:-1] + self.weights[-1]
        return (int(horizon) - 1) * np.minimum(rate, 0.)

    def save(self, path):
        with open(path, 'wb') as out:
            params = dict(target=self.target, center=self.center, scale=self.scale, weights=self.weights)
            if self.hidden is None:
                np.savez(out, version=1, **params)
            else:
                np.savez(out, version=2, hidden=self.hidden, **params)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            version = data['version'].item()
            if version not in (1, 2):
                raise ValueError('unsupported selector version')
            return cls(data['target'].item(), data['center'], data['scale'], data['weights'],
                       data['hidden'] if version == 2 else None)
