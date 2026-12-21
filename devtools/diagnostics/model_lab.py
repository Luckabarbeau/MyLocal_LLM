"""Scoped instrumentation for short, unpadded, FP32 native decoder probes."""
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np


def spectrum(matrix):
    """Squared singular values, using the smaller Gram matrix."""
    x = matrix if matrix.shape[0] <= matrix.shape[1] else matrix.T
    x = x.astype(np.float64, copy=False)
    values = np.linalg.eigvalsh(x @ x.T).clip(min=0)[::-1]
    if not values.sum():
        return dict(stable_rank=0, spectral_pr=0, top_share=None, dimensions_90=0)
    shares = values / values.sum()
    return dict(stable_rank=float(1/shares[0]), spectral_pr=float(1/(shares @ shares)),
                top_share=float(shares[0]), dimensions_90=int(np.searchsorted(shares.cumsum(), .9)+1))


def components(model):
    for i, block in enumerate(model.blocks):
        if model.config.is_model_d:
            yield f'{i}.conv', block.conv
            yield f'{i}.ffn_a', block.conv_ffn
        yield f'{i}.attention', block.attention
        yield f'{i}.ffn', block.moe


def ffn_profile(name, module, x):
    from mini_llm.blocks.packed_dense_ffn import _swiglu
    x = x.reshape(-1, x.shape[-1])
    if hasattr(module, 'expert'):
        gate = x @ module.expert.W_gate.data
        up = x @ module.expert.W_up.data
    else:
        gate, up = module._split(x @ module.W_gate_up.data)
    hidden = _swiglu(gate, up)
    rms = np.sqrt(np.mean(hidden**2, axis=0, dtype=np.float64))
    energy = rms**2
    total = energy.sum()
    top = max(1, int(np.ceil(.01*len(rms))))
    return dict(component=name, neurons=len(rms), activation_rms=float(np.sqrt(energy.mean())),
                sigmoid_below_01=float((gate < -np.log(99)).mean()),
                sigmoid_above_99=float((gate > np.log(99)).mean()),
                zero_neurons=int((rms == 0).sum()),
                below_1pct_layer_rms=int((rms < .01*np.sqrt(energy.mean())).sum()),
                top_1pct_energy=float(np.sort(energy)[-top:].sum()/total) if total else None,
                neuron_pr=float(total**2/(energy @ energy)) if total else 0,
                strongest_neuron=int(rms.argmax()) if total else None)


def head_stats(q, k, v, context, allowed, distance, scale, *, selected=None, positions=None, component=None):
    """Inactive queries are not uniform attention and must not dilute the means."""
    active = allowed.any(axis=-1)
    row = dict(active_queries=int(active.sum()), coverage=float(active.mean()),
               context_rms=float(np.sqrt(np.mean(context**2))))
    if selected is not None:
        row['selected_positions'] = len(selected)
    if not active.any():
        if context.any():
            raise ValueError('nonzero context on an empty attention set')
        return row
    scores = (q @ k.swapaxes(-1, -2))*scale
    scores = np.where(allowed, scores, -np.inf)
    scores[~active] = 0
    p = np.exp(scores - scores.max(-1, keepdims=True)) * allowed
    p /= np.where(active, p.sum(-1), 1)[..., None]
    # Catch a wrong mask, head mapping or position convention before reporting statistics.
    rebuilt = p @ v
    if not np.allclose(rebuilt, context, atol=2e-5, rtol=2e-4):
        raise ValueError('reconstructed attention disagrees with native context')
    # Sum norms before vector addition: cancellation is invisible to mass alone.
    transport = p * np.linalg.norm(v, axis=-1)[:, None, :]
    budget = transport.sum(-1)
    total = float(budget.sum(dtype=np.float64))
    row.update(transport_mean=float(budget[active].mean()),
               cancellation=1 - float(np.linalg.norm(context, axis=-1).sum(dtype=np.float64))/total if total else None,
               transport_distance=float((transport*distance).sum()/total) if total else None,
               reconstruction_max_abs=float(np.abs(rebuilt-context).max()))
    if selected is not None and positions is not None:
        for j, pos in enumerate(selected):
            amount = float(transport[..., j].sum(dtype=np.float64))
            positions.append(dict(component=component, position=int(pos),
                                  eligible_queries=int(allowed[..., j].sum()),
                                  mass=float(p[..., j].sum(dtype=np.float64)/active.sum()),
                                  transport=amount, transport_share=amount/total if total else None))
    entropy = -(p*np.log(np.maximum(p, np.finfo(p.dtype).tiny))).sum(-1)[active]
    first = np.take_along_axis(p, allowed.argmax(-1)[..., None], axis=-1)[..., 0]
    row.update(entropy=float(entropy.mean()), effective_keys=float(np.exp(entropy).mean()),
               eligible_keys=float(allowed.sum(-1)[active].mean()),
               mean_distance=float((p*distance).sum(-1)[active].mean()),
               first_eligible_mass=float(first[active].mean()), peak_mass=float(p.max(-1)[active].mean()))
    return row


def attention_profile(name, module, cache, is_d, positions=None):
    q, k, v = (cache[key] for key in ('q', 'k', 'v'))
    docs = cache['docs'] if is_d else cache['metadata']['document_ids']
    contexts = cache['out' if is_d else 'local_context']
    pos = np.arange(q.shape[1])
    local_grid = None
    for h in range(q.shape[2]):
        sparse = h >= module.n_local_heads if is_d else module.sparse_enabled and h == module.sparse_head
        if sparse:
            phase = module.sparse_phases[h-module.n_local_heads] if is_d else module.sparse_phase
            keys = slice(phase, None, module.sparse_stride)
            distance = pos[:, None] - pos[None, keys]
            mask = (distance >= 0) & (docs[:, :, None] == docs[:, None, keys])
            kind = 'sparse'
        else:
            keys = slice(None)
            if local_grid is None:
                distance = pos[:, None] - pos[None, :]
                local_grid = distance, (distance >= 0) & (docs[:, :, None] == docs[:, None, :])
            distance, causal = local_grid
            long = h < module.long_local_heads
            mask = causal & (distance < (module.long_local_window if long else module.local_window))
            kind = 'long_local' if long else 'local'
        kv = h if is_d else h // module.group_size
        yield dict(component=f'{name}.{h}', kind=kind, **head_stats(
            q[:, :, h], k[:, keys, kv], v[:, keys, kv], contexts[:, :, h], mask, distance, module.scale,
            selected=pos[keys] if sparse else None, positions=positions, component=f'{name}.{h}'))
    if is_d or cache['global'] is None:
        return
    glob = cache['global']
    meta = glob['summary_meta']
    distance = cache['metadata']['position_ids'][:, :, None] - meta['ends'][:, None, :]
    mask = (distance > 0) & meta['valid'][:, None, :] & (docs[:, :, None] == meta['documents'][:, None, :])
    contexts = glob['global_compute'].reshape(glob['qg'].shape)
    for h in range(contexts.shape[2]):
        yield dict(component=f'{name}.global.{h}', kind='pooled', **head_stats(
            glob['qg'][:, :, h], glob['kg'][:, :, h], glob['vg'][:, :, h],
            contexts[:, :, h], mask, distance, module.scale))


def convolution_profile(name, module, x, qk, documents, valid, output, report):
    h = module._group_values(x)
    weights = module._group_values(module.W_temporal.data)
    rebuilt = np.zeros_like(h)
    budget = np.zeros(h.shape[:2], dtype=np.float64)
    scale = module.value_scale
    for lag, current, past, gates, mask in module._offsets(qk[:, :, 0], qk[:, :, 1], documents, valid):
        w = weights[lag-1]
        # Preserve native FP32 multiplication order and apply scale after accumulation.
        term = gates[..., None] * h[:, past] * w
        rebuilt[:, current] += term
        energy = np.square(term, dtype=np.float64).sum(axis=(-2, -1)) * scale**2
        budget[:, current] += np.sqrt(energy)
        active = gates if mask is None else gates[mask[..., 0]]
        if active.size:
            kernel = active[..., None] * w * scale
            report['convolution'].append(dict(component=name, lag=lag,
                active_pairs=int(active.size // module.groups), gate_mean=float(active.mean()),
                gate_rms=float(np.sqrt(np.mean(active**2))), saturated=float((np.abs(active) > .99).mean()),
                kernel_mean=float(kernel.mean()), kernel_rms=float(np.sqrt(np.mean(kernel**2))),
                kernel_negative_fraction=float((kernel < 0).mean()), output_energy=float(energy.sum())))
    result = rebuilt.reshape(x.shape) * scale
    if not np.array_equal(result, output):
        raise ValueError('reconstructed convolution disagrees with native output')
    energy = np.square(output, dtype=np.float64).sum(axis=-1)
    report['convolution_outputs'].append(dict(component=name, reconstructed=True,
        output_energy=float(energy.sum()), cancellation=float(1 - np.sqrt(energy).sum()/budget.sum())
        if budget.any() else None))


def instrument(stack, model, report):
    """Collect native forward values without retaining a full backward tape."""
    report.update(heads=[], feed_forward=[], convolution=[], convolution_outputs=[], sparse_positions=[])

    def attention(name, module, original):
        def run(x, *args, **kwargs):
            keep = kwargs.get('return_cache', True)
            kwargs['return_cache'] = True
            y, cache = original(x, *args, **kwargs)
            report['heads'].extend(attention_profile(name, module, cache, model.config.is_model_d,
                                                                 report['sparse_positions']))
            return (y, cache) if keep else y
        return run

    def ffn(name, module, original):
        def run(x, *args, **kwargs):
            report['feed_forward'].append(ffn_profile(name, module, x))
            return original(x, *args, **kwargs)
        return run

    def projected(name, module, original):
        def run(x, qk, documents, valid, **kwargs):
            output = original(x, qk, documents, valid, **kwargs)
            convolution_profile(name, module, x, qk, documents, valid, output, report)
            return output
        return run

    for name, module in components(model):
        if name.endswith('.conv'):
            stack.enter_context(patch.object(module, '_apply_projected',
                                             projected(name, module, module._apply_projected)))
        else:
            wrap = attention if name.endswith('.attention') else ffn
            stack.enter_context(patch.object(module, 'forward', wrap(name, module, module.forward)))


def mute(module, method, heads):
    original = getattr(module, method)

    def run(*args, **kwargs):
        result = original(*args, **kwargs)
        x = result[0] if isinstance(result, tuple) else result
        if heads:
            y = x.copy()
            y[:, :, heads, :] = 0
        else:
            y = np.zeros_like(x)
        return (y, *result[1:]) if isinstance(result, tuple) else y
    return patch.object(module, method, run)


def ablate(model, ids, baseline, requests, head_rows):
    """Compare paired losses and verify unpatched logits after each trial."""
    modules = dict(components(model))
    available = {r['component'] for r in head_rows if r['active_queries']}
    if len(requests) > 8 or len(set(requests)) != len(requests):
        raise ValueError('request up to eight distinct ablations')
    targets = ids[:, 1:].copy()
    reference_ce = float(model.compute_loss(baseline, targets)[0])
    reference_top = baseline.argmax(-1)
    rows = []
    for request in requests:
        groups = {}
        for key in request.split('+'):
            if key in modules:
                groups[key, 'forward'] = []
            elif key in available:
                layer, _, *indices = key.split('.')
                name = f'{layer}.attention'
                method = '_reference' if model.config.is_model_d else (
                    '_global_forward' if len(indices) == 2 else '_local_forward')
                groups.setdefault((name, method), []).append(int(indices[-1]))
            else:
                raise ValueError(f'unknown or inactive component: {key}')
        with ExitStack() as stack:
            for (name, method), heads in groups.items():
                stack.enter_context(mute(modules[name], method, heads))
            logits = model.forward(ids[:, :-1].copy(), return_cache=False)
        if not np.isfinite(logits).all():
            raise FloatingPointError(f'nonfinite logits after muting {request}')
        ce = float(model.compute_loss(logits, targets)[0])
        if not np.array_equal(model.forward(ids[:, :-1].copy(), return_cache=False), baseline):
            raise RuntimeError(f'baseline not restored after muting {request}')
        rows.append(dict(component=request, restored=True, ce=ce, delta_ce=ce-reference_ce,
                         top1_changed=float((logits.argmax(-1) != reference_top).mean())))
    effects = {row['component']: row['delta_ce'] for row in rows}
    for row in rows:
        parts = row['component'].split('+')
        if len(parts) == 2 and all(k in effects for k in parts):
            row['interaction_ce'] = row['delta_ce'] - sum(effects[k] for k in parts)
    return rows
