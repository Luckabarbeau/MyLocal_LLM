"""Frozen, single-sequence Model D convolution probes."""
from unittest.mock import patch

import numpy as np

from mini_llm.backend import BACKEND_NAME


def analyze(model, ids, *, layer=0, position=0, lag=1, group=0, **kwargs):
    if BACKEND_NAME != 'numpy' or not model.config.is_model_d or any(
            p.data.dtype != np.float32 for p in model.parameters()):
        raise ValueError('requires NumPy FP32 Model D')
    if (not isinstance(ids, np.ndarray) or ids.ndim != 2 or ids.shape[0] != 1
            or ids.shape[1] < 2 or ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer ids [1,T+1]')
    tokens = ids[:, :-1]
    size = tokens.shape[1]
    if not 0 <= layer < len(model.blocks) or not 0 <= position < size:
        raise ValueError('invalid layer or position')
    conv = model.blocks[layer].conv
    if not 1 <= lag < conv.window or not 0 <= group < conv.groups:
        raise ValueError('invalid lag or group')
    target = int(ids[0, position + 1])
    name = f'{layer}.conv'
    native = conv._apply_projected
    captured = []

    def capture(x, qk, documents, valid, **options):
        captured.append((x, qk, documents, valid))
        return native(x, qk, documents, valid, **options)

    def predict():
        return model.forward(tokens.copy(), return_cache=False)[0, position].astype(np.float64)

    with patch.object(conv, '_apply_projected', capture):
        baseline = predict()
    (x, qk, docs, valid), = captured
    h = conv._group_values(x)
    weights = conv._group_values(conv.W_temporal.data)
    columns = {f'lag_{i}': None for i in range(1, conv.window)}
    token_map = [dict(component=f'token_{i}', **columns) for i in range(size)]
    group_map = [dict(component=f'group_{i}', **columns) for i in range(conv.groups)]
    taps = np.zeros((conv.window, conv.group_width), np.float64)
    terms = np.zeros((conv.window, conv.groups, conv.group_width), np.float32)
    for k, current, past, gates, mask in conv._offsets(qk[:, :, 0], qk[:, :, 1], docs, valid):
        term = gates[..., None] * h[:, past] * weights[k - 1]
        energy = np.square(term[0], dtype=np.float64).sum(axis=-1) * conv.value_scale**2
        active = np.ones(size - k, bool) if mask is None else mask[0, :, 0]
        key = f'lag_{k}'
        for i in np.flatnonzero(active):
            token_map[i + k][key] = float(energy[i].sum())
        if active.any():
            for row, value in zip(group_map, energy[active].mean(axis=0)):
                row[key] = float(value)
        if position >= k and active[position - k]:
            taps[k] = gates[0, position - k, group] * weights[k - 1, group] * conv.value_scale
            terms[k] = term[0, position - k]

    n = 2 * conv.window
    gain = np.sqrt(np.mean(abs(np.fft.rfft(taps, n=n, axis=0))**2, axis=1))
    frequency = [dict(component=name, position=position, group=group, cycles_per_token=i/n,
                      rms_gain=float(value), supported=token_map[position]['lag_1'] is not None)
                 for i, value in enumerate(gain)]

    def nll(z):
        return np.logaddexp.reduce(z) - z[target]

    def measure(kind, method, replacement, distance, **fields):
        with patch.object(conv, method, replacement):
            changed = predict()
        return dict(component=name, intervention=kind, position=position, lag=distance,
                    logit_l2=float(np.linalg.norm(changed - baseline)),
                    delta_nll=float(nll(changed) - nll(baseline)), **fields)

    interventions = []
    for kind in ('lag', 'group', 'lag_group'):
        kept = terms.copy()
        kept[slice(None) if kind == 'group' else lag,
             slice(None) if kind == 'lag' else group] = 0
        total = np.zeros_like(kept[0])
        for term in kept[1:]:
            total += term

        def mute(*args, **options):
            out = native(*args, **options)
            out[0, position] = total.reshape(-1) * conv.value_scale
            return out

        distance = None if kind == 'group' else lag
        interventions.append(measure(kind, '_apply_projected', mute, distance,
                                     group=None if kind == 'lag' else group,
                                     supported=token_map[position][f'lag_{distance or 1}'] is not None))

    forward = conv.forward
    receptive = []
    for distance in range(min(position, conv.window - 1) + 1):
        source = position - distance

        def remove(values, **options):
            altered = values.copy()
            altered[0, source] = 0
            return forward(altered, **options)

        receptive.append(measure('zero_input', 'forward', remove, distance, source=source))
    if not np.array_equal(predict(), baseline):
        raise RuntimeError('unpatched prediction changed after convolution probes')
    return dict(token_lag_heatmap=token_map, group_lag_heatmap=group_map,
                frequency_response=frequency, interventions=interventions,
                receptive_field=receptive)
