"""Local embedding sensitivity for a private NumPy decoder."""
import math

import numpy as np

from .lab_points import native_points


def _ce(z, targets):
    shifted = z - z.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    total = exp.sum(axis=-1, keepdims=True)
    index = (np.arange(len(targets)), targets)
    loss = np.mean(np.log(total[:, 0]) - shifted[index])
    grad = exp / total
    grad[index] -= 1
    return float(loss), grad / len(targets)


def _measure(forward, transpose, x, targets, rng, steps, epsilon, iterations, directions):
    base = forward(x)
    loss, cotangent = _ce(base, targets)
    gradient = transpose(cotangent)
    rows = dict(step_sweep=[], directional_derivatives=[], jacobian=[], propagation=[])

    def unit():
        v = rng.standard_normal(x.shape)
        return v / np.linalg.norm(v)

    def pair(v, h):
        plus, minus = forward(x + h*v), forward(x - h*v)
        return plus, minus, (plus - minus) / (2*h)

    for i in range(directions):
        v = unit()
        analytical = float(gradient @ v)
        for h in steps:
            plus, minus, _ = pair(v, h)
            numerical = (_ce(plus, targets)[0] - _ce(minus, targets)[0]) / (2*h)
            error = abs(analytical - numerical)
            rows['step_sweep'].append(dict(direction=i, step=h, analytical=analytical,
                numerical=numerical, absolute_error=error,
                relative_error=error / max(abs(analytical), abs(numerical), 1e-30)))
        plus, _, jv = pair(v, epsilon)
        rows['directional_derivatives'].append(dict(direction=i, step=epsilon, loss=loss,
            gradient_norm=float(np.linalg.norm(gradient)), analytical=analytical,
            projected_jvp=float(np.sum(cotangent * jv)), jvp_norm=float(np.linalg.norm(jv))))
        for t, (delta, tangent) in enumerate(zip(plus - base, jv)):
            norm = float(np.linalg.norm(delta))
            rows['propagation'].append(dict(direction=i, token=t, step=epsilon,
                logit_delta_norm=norm, gain=norm/epsilon,
                linearization_error=float(np.linalg.norm(delta - epsilon*tangent))))

    v = unit()
    for k in range(iterations):
        _, _, jv = pair(v, epsilon)
        sigma = float(np.linalg.norm(jv))
        w = transpose(jv / sigma) if sigma else np.zeros_like(v)
        scale = float(np.linalg.norm(w))
        rows['jacobian'].append(dict(iteration=k+1, step=epsilon, sigma=sigma,
            residual=float(np.linalg.norm(w - sigma*v))))
        if not scale:
            break
        v = w / scale
    if not all(math.isfinite(value) for table in rows.values() for row in table for value in row.values()):
        raise FloatingPointError('nonfinite sensitivity result')
    return rows


def analyze(model, ids, *, position=0, seed=42, steps=(1e-2, 1e-3, 1e-4, 1e-5),
            epsilon=1e-3, iterations=4, directions=2):
    """Probe one continuous input occurrence; see docs/lab_sensitivity.md."""
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.model.decoder_lm import DecoderLanguageModel

    if BACKEND_NAME != 'numpy' or not isinstance(model, DecoderLanguageModel):
        raise ValueError('requires a private native NumPy decoder')
    ids = np.asarray(ids)
    if (ids.ndim != 2 or len(ids) != 1 or not 2 <= ids.shape[1] <= model.config.context_length + 1
            or not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0
            or ids.max() >= model.config.tokenizer_vocab_size or type(position) is not int
            or not 0 <= position < ids.shape[1]-1):
        raise ValueError('expected valid [1,T+1] integer ids and input position')
    steps = tuple(map(float, steps))
    epsilon = float(epsilon)
    if (not steps or not all(math.isfinite(h) and h > 0 for h in (*steps, epsilon))
            or any(type(n) is not int or n < 1 for n in (iterations, directions))):
        raise ValueError('positive finite steps and positive integer counts required')
    tokens = ids[:, :-1].astype(np.int64)
    native_points(model, 1, tokens.shape[1])
    embeddings, _ = model.embedding.forward(tokens)
    x = embeddings[0, position].astype(np.float64)

    def forward(value):
        inputs = embeddings.copy()
        inputs[0, position] = value
        return model.forward(tokens, input_embeddings=inputs, return_cache=False)[0].astype(np.float64)

    def transpose(u):
        _, cache = model.forward(tokens, input_embeddings=embeddings.copy(), return_cache=True)
        model.zero_grad()
        dx = model.backward(u[None].astype(model.dtype), cache)
        return dx[0, position].astype(np.float64)

    rng = np.random.default_rng(seed)
    saved = [(p, p.grad) for p in model.parameters()]
    try:
        for p, _ in saved:
            p.grad = np.zeros_like(p.data)
        result = _measure(forward, transpose, x, ids[0, 1:].astype(np.int64), rng,
                          steps, epsilon, iterations, directions)
        for table in result.values():
            for row in table:
                row['position'] = position
        return result
    finally:
        for p, grad in saved:
            p.grad = grad
