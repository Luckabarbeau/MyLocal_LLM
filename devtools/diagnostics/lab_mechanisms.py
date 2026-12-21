"""Small, in-memory mechanism probes for an exclusively owned NumPy decoder."""
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from .lab_points import native_points
from .model_lab import components


def _hook(module, transform):
    original = module.forward

    def run(*args, **kwargs):
        result = original(*args, **kwargs)
        if isinstance(result, tuple):
            return (transform(result[0]), *result[1:])
        return transform(result)

    return patch.object(module, 'forward', run)


def _fit(x, width, steps, seed):
    center = x.mean(0)
    scale = np.sqrt(np.square(x - center).sum() / len(x))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('need varying discovery activations')
    inputs = (x - center) / scale
    decoder = np.random.default_rng(seed).normal(size=(width, x.shape[1]))
    decoder /= np.linalg.norm(decoder, axis=1, keepdims=True)
    encoder = decoder.T.copy()
    bias = np.zeros(width)
    for step in range(steps + 1):
        codes = np.maximum(inputs @ encoder + bias, 0)
        residual = codes @ decoder - inputs
        objective = float((.5 * np.square(residual).sum() + .02 * codes.sum()) / len(x))
        if step == 0:
            initial = objective
        if step == steps:
            break
        grad = (residual @ decoder.T + .02) * (codes > 0)
        rate = .05 / len(x)
        encoder -= rate * (inputs.T @ grad)
        bias -= rate * grad.sum(0)
        decoder -= rate * (codes.T @ residual)
        decoder /= np.linalg.norm(decoder, axis=1, keepdims=True)
    feature = int(codes.mean(0).argmax())
    stats = dict(initial_objective=initial, objective=objective, steps=steps, width=width,
                 feature=feature, dead_features=int((codes.max(0) == 0).sum()))

    def reconstruct(y):
        z = np.maximum((y - center) / scale @ encoder + bias, 0)
        return center + scale * (z @ decoder), scale * z[:, feature, None] * decoder[feature], z

    return reconstruct, stats


def analyze(model, ids, *, donor=None, layer=0, seed=42, **kwargs):
    """Passing donor asserts independent prompt-family provenance; see docs/lab_mechanisms.md."""
    from mini_llm.backend import BACKEND_NAME

    if BACKEND_NAME != 'numpy':
        raise ValueError('requires NumPy CPU backend')
    if donor is None:
        raise ValueError('independent donor family required')
    cfg = model.config
    ids, donor = np.asarray(ids), np.asarray(donor)
    for data in (ids, donor):
        if (data.ndim != 2 or not 1 <= len(data) <= 8 or not 2 <= data.shape[1] <= 129
                or data.dtype.kind not in 'iu' or data.min() < 0 or data.max() >= cfg.tokenizer_vocab_size):
            raise ValueError('expected valid integer token rows [batch,T+1]')
    batch, length = len(ids), ids.shape[1] - 1
    if (donor.shape != ids.shape or not 2 <= batch * length <= 256 or length > cfg.context_length
            or cfg.d_model > 4096 or cfg.n_layers > 64 or batch * length * cfg.vocab_size > 20000000):
        raise ValueError('shape mismatch or probe budget exceeded')
    if set(map(tuple, ids[:, :-1])).intersection(map(tuple, donor[:, :-1])):
        raise ValueError('independent donor required: overlapping input rows')
    native_points(model, batch, length)
    modules = {k: v for k, v in components(model) if k.startswith(f'{layer}.')}
    site = f'{layer}.ffn'
    if site not in modules:
        raise ValueError('invalid layer')
    width = kwargs.pop('width', min(64, 2 * cfg.d_model))
    steps = kwargs.pop('steps', 40)
    top_k = kwargs.pop('top_k', 2)
    if kwargs or any(type(v) is not int or not 1 <= v <= limit for v, limit in
                     ((width, 128), (steps, 200), (top_k, len(modules)))):
        raise ValueError('unknown option or invalid width, steps or top_k')

    def run(data, gates=None, capture=None, replacement=None):
        seen = set()

        def transform(name, value):
            if name in seen or value.shape != (batch, length, cfg.d_model):
                raise RuntimeError(f'unexpected branch execution: {name}')
            seen.add(name)
            if capture is not None:
                capture.append(value.reshape(-1, cfg.d_model).astype(np.float64))
                return value
            if replacement is not None:
                return replacement.reshape(value.shape).astype(value.dtype)
            return value * gates[name]

        names = gates if gates is not None else ([site] if capture is not None or replacement is not None else [])
        with ExitStack() as stack:
            for name in names:
                stack.enter_context(_hook(modules[name], lambda x, key=name: transform(key, x)))
            logits = model.forward(data[:, :-1].astype(np.int64), return_cache=False)
        if seen != set(names):
            raise RuntimeError('inactive intervention')
        ce = float(model.compute_loss(logits, data[:, 1:].astype(np.int64))[0])
        if not np.isfinite(ce):
            raise FloatingPointError('nonfinite cross entropy')
        return ce, logits.argmax(-1)

    captured = []
    base, _ = run(ids, capture=captured)
    reconstruct, stats = _fit(captured.pop(), width, steps, seed)
    estimates = {}
    for name in modules:
        estimates[name] = (run(ids, {name: .98})[0] - run(ids, {name: 1.02})[0]) / .04
    ranked = sorted(modules, key=lambda key: -abs(estimates[key]))
    selected = ranked[:top_k]
    held, top = run(donor, capture=captured)
    y = captured.pop()
    rebuilt, contribution, codes = reconstruct(y)
    error = np.square(rebuilt - y).sum()
    variance = np.square(y - y.mean(0)).sum()
    stats.update(component=site, seed=int(seed), train_tokens=batch * length, held_tokens=len(y),
                 mse=float(error / y.size), explained_variance=float(1 - error / variance) if variance else None,
                 mean_l0=float((codes > 0).sum(1).mean()), firing_rate=float((codes[:, stats['feature']] > 0).mean()))
    interventions = []
    for kind, value in [('reconstruction', rebuilt), ('remove_feature', y - contribution)]:
        ce, predictions = run(donor, replacement=value)
        interventions.append(dict(intervention=kind, baseline_ce=held, ce=ce, delta_ce=ce-held,
                                  top1_changed=float((predictions != top).mean())))
    attribution, circuit = [], []
    for family, data, reference in [('discovery', ids, base), ('validation', donor, held)]:
        effects = {}
        for rank, name in enumerate(ranked, 1):
            delta = run(data, {name: 0.})[0] - reference
            effects[name] = delta
            attribution.append(dict(family=family, component=name, rank=rank, selected=name in selected,
                                    discovery_estimate=estimates[name], exact_delta_ce=delta,
                                    absolute_error=abs(delta - estimates[name])))
        joint = run(data, dict.fromkeys(selected, 0.))[0] - reference
        complement = run(data, {k: 0. for k in ranked[top_k:]})[0] - reference
        circuit.append(dict(family=family, components='+'.join(selected), baseline_ce=reference,
                            joint_delta_ce=joint, complement_delta_ce=complement,
                            interaction_ce=joint - sum(effects[k] for k in selected)))
    return dict(sae=[stats], interventions=interventions, attribution=attribution, circuit=circuit)
