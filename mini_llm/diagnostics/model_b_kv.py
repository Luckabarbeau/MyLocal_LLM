"""JSON-ready measurements for token-level KV sharing and specialization."""

import numpy as np

from mini_llm.checkpoint.model_b_kv import token_kv_names


_PHASES = (0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15)


def host(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


def _vectors(array, heads, head_dim):
    array = np.asarray(host(array), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != heads * head_dim:
        raise ValueError(f"Expected [input_width, {heads * head_dim}], got {array.shape}")
    return array.reshape(-1, heads, head_dim).transpose(1, 0, 2).reshape(heads, -1)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def _cos(x, y, nx, ny):
    val = _ratio(np.dot(x, y), nx * ny)
    return None if val is None else float(np.clip(val, -1, 1))


def _matrix(rows, norms, comparison):
    return [[comparison(a, b, na, nb) for b, nb in zip(rows, norms)]
            for a, na in zip(rows, norms)]


def head_schedule(config):
    dual = config.dual_resolution
    for layer in range(config.n_layers):
        phase = (_PHASES[dual.sparse_retrieval_layers.index(layer)]
                 if dual.sparse_retrieval_stride and layer in dual.sparse_retrieval_layers
                 else dual.sparse_retrieval_phase)
        labels = ["extended_local" if h < dual.long_local_heads else "short_local"
                  for h in range(config.n_q_heads)]
        if dual.sparse_retrieval_stride and phase >= 0:
            labels[dual.sparse_retrieval_head] = "sparse_history"
        yield phase, labels


def _groups(config, arrays):
    if (config.n_q_heads, config.n_kv_heads) != (16, 16):
        raise ValueError("Expected expanded Model B with 16 independent heads")
    for layer, (phase, labels) in enumerate(head_schedule(config)):
        for kind, name in zip(("K", "V"), token_kv_names(config.n_layers)[2 * layer:2 * layer + 2]):
            vectors = _vectors(arrays[name], 16, config.d_head)
            for group in range(4):
                start = group * 4
                yield name, vectors[start:start + 4], dict(
                    layer=layer, phase=phase, projection=kind, legacy_group=group,
                    heads=list(range(start, start + 4)), patterns=labels[start:start + 4],
                )


def gradient_interference(config, gradients, *, updates=None, original_updates=None, weights=None):
    """Aggregate raw pre-clip gradients; optional updates are descent steps (old − new)."""
    report = []
    last = None
    for name, rows, record in _groups(config, gradients):
        if name != last:
            independent = None if updates is None else _vectors(updates[name], 16, config.d_head)
            original = None if original_updates is None else _vectors(original_updates[name], 4, config.d_head)
            current_weight = None if weights is None else _vectors(weights[name], 16, config.d_head)
            last = name
        group = record["legacy_group"]
        norms = np.linalg.norm(rows, axis=1)
        shared = rows.sum(axis=0)
        shared_norm = np.linalg.norm(shared)
        total = norms.sum()
        fraction = _ratio(shared_norm, total)
        record.update(norms=norms.tolist(), shared_norm=float(shared_norm),
                      cosine=_matrix(rows, norms, _cos),
                      cancellation=None if fraction is None else float(np.clip(1 - fraction, 0, 1)),
                      dominance=[_ratio(n, total) for n in norms],
                      shared_alignment=[_cos(x, shared, n, shared_norm) for x, n in zip(rows, norms)])
        if independent is not None:
            change = independent[record["heads"]]
            magnitudes = np.linalg.norm(change, axis=1)
            record["update_norm"] = magnitudes.tolist()
            record["update_alignment"] = [_cos(g, u, n, m) for g, u, n, m in zip(rows, change, norms, magnitudes)]
            if current_weight is not None:
                record["relative_update_norm"] = [_ratio(m, w) for m, w in zip(
                    magnitudes, np.linalg.norm(current_weight[record["heads"]], axis=1))]
        if original is not None:
            u = original[group]
            size = np.linalg.norm(u)
            record["original_update_alignment"] = [_cos(g, u, n, size) for g, n in zip(rows, norms)]
        report.append(record)
    return report


def weight_specialization(config, weights, baseline):
    """Compare siblings and their original shared weight (e.g. at a token milestone)."""
    report = []
    last = None
    for name, rows, record in _groups(config, weights):
        if name != last:
            original = _vectors(baseline[name], 4, config.d_head)
            last = name
        old = original[record["legacy_group"]]
        old_norm = np.linalg.norm(old)
        norms = np.linalg.norm(rows, axis=1)
        record.update(cosine=_matrix(rows, norms, _cos),
                      divergence=_matrix(rows, norms, lambda a, b, na, nb:
                                         _ratio(np.linalg.norm(a - b), (na + nb) / 2)),
                      relative_to_baseline=[_ratio(np.linalg.norm(x - old), old_norm) for x in rows])
        report.append(record)
    return report


def errors(actual, expected):
    """Report max absolute, RMS and reference-normalized Frobenius errors."""
    a, b = (np.asarray(host(t), dtype=np.float64) for t in (actual, expected))
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Cannot compare nonfinite values or different shapes")
    diff = a - b
    return dict(max_abs=float(np.max(np.abs(diff))), rms=float(np.sqrt(np.mean(diff * diff))),
                relative_l2=_ratio(np.linalg.norm(diff.ravel()), np.linalg.norm(b.ravel())))
