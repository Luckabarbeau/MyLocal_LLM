"""Readouts for an already loaded native Model D and its paired semantic head.

No loading, sampling, optimizer, or device selection. Pair contents are the
exported content IDs (no BOS); only the optional structural EOS is appended.
"""
from dataclasses import replace
import math

import numpy as np

from mini_llm.backend import asnumpy, xp
from mini_llm.jepa import backward_batch, pair_batch
from mini_llm.jepa_loss import semantic_loss



_PROJECTIONS = dict(W_Q='query', W_K='key', W_V='value', W_O='out', W_P='proj')


def _batch(model, head, config, pairs, eos):
    if not model.config.is_model_d or config.semantic_head != head.config:
        raise ValueError('expected Model D and the configured semantic head')
    if len(pairs) != config.pairs_per_batch:
        raise ValueError('expected one complete pairs_per_batch microbatch')
    return pair_batch(pairs, eos, model.config.context_length, include_eos=not head.config.exclude_eos)


def _semantic_vjp(model, head, batch, loss, scale):
    # Model D consumes its tape on backward. Replay a fresh graph for each
    # objective, never subtract two mixed gradients to estimate a small term.
    h, tape = model.forward_body(xp.asarray(batch.inputs), activation_checkpoint=True)
    mask = batch.mask
    if not head.config.exclude_eos:
        mask = np.arange(h.shape[1]) <= mask.sum(axis=1, keepdims=True)
    z, cache, _ = head.forward(h, xp.asarray(mask))
    dz, metrics = semantic_loss(z, loss, scale=scale, equivalence_ids=batch.equivalence_ids)
    dh = head.backward(dz, cache)
    model.backward_body(dh.astype(h.dtype, copy=False), tape)
    return float(metrics['semantic_loss'])


def _dot(a, b):
    # Accumulate in double without making a double copy of either full matrix.
    return float(np.einsum('i,i->', a.ravel(), b.ravel(), dtype=np.float64))


def _compare_gradients(params, reference, ce_norm):
    squared = dot = 0.
    for p in params:
        grad = asnumpy(p.grad)
        squared += _dot(grad, grad)
        if reference is not None:
            dot += _dot(grad, reference[p.name])
    norm = math.sqrt(squared)
    if not math.isfinite(norm):
        raise FloatingPointError('nonfinite semantic gradient')
    return dict(norm=norm, ratio_to_ce=norm / ce_norm if ce_norm else None,
                cosine_with_ce=dot / (norm * ce_norm) if norm and ce_norm else None)


def gradient_report(model, head, config, pairs, eos, *, scale):
    """Five independent, pre-clip VJPs for one positive-only microbatch.

    `scale` already includes warmup and cost ratio. Losses and gradients for
    individual terms include both scale and their configured weight. CE is per
    supervised token. Uses and clears the supplied gradient buffers (including
    on exit); do not call during accumulation. Parameter values are untouched.

    Each layer group is the concatenation of *all* parameters of one active
    Model D convolution/attention block pair, including both FFNs and norms.
    Only selected backbone CE gradients are copied to host, once per unique
    block plus final RMSNorm. No embedding, LM projection or other blocks are
    reported. Head groups are projection weights only; CE has no path to them.
    Undefined ratios/cosines are null. The semantic total is its own VJP.
    """
    if isinstance(scale, bool) or not math.isfinite(scale) or scale < 0:
        raise ValueError('scale must be finite and nonnegative')
    scale = float(scale)
    batch = _batch(model, head, config, pairs, eos)
    depth = model.active_layers
    layers = dict(first=0, middle=depth // 2, last=depth - 1)
    backbone = {'final_norm': model.final_norm.parameters()}
    for i in sorted(set(layers.values())):
        backbone[f'blocks.{i}'] = model.blocks[i].parameters()
    projections = {key: [getattr(head, attr).W] for key, attr in _PROJECTIONS.items()
                   if hasattr(head, attr)}
    selected = backbone | projections
    params = model.parameters() + head.parameters()
    if any(p.grad is None for p in params):
        raise ValueError('gradient_report requires allocated gradient buffers')

    def clear():
        for p in params:
            p.zero_grad()

    try:
        clear()
        ce = backward_batch(model, batch, normalizer=batch.tokens, chunk=256, checkpoint=True)
        losses = {'ce': float(ce['ce'])}
        reference = {p.name: asnumpy(p.grad).copy() for group in backbone.values() for p in group}
        groups = {}
        for key, group in selected.items():
            ce_norm = math.sqrt(sum(_dot(reference[p.name], reference[p.name]) for p in group)) if key in backbone else 0.
            if not math.isfinite(ce_norm):
                raise FloatingPointError(f'nonfinite CE gradient in {key}')
            groups[key] = dict(parameters=sum(p.size for p in group), ce_norm=ce_norm)

        terms = (('alignment', 'directional_first', 'directional_second')
                 if getattr(config.loss, 'regularization', None) == 'directional_moments'
                 else ('alignment', 'variance', 'covariance'))
        for term in (*terms, 'semantic'):
            clear()
            loss = config.loss
            if term != 'semantic':
                loss = replace(loss, **{k + '_weight': 0. for k in terms if k != term})
            losses[term] = _semantic_vjp(model, head, batch, loss, scale)
            for key, group in selected.items():
                groups[key][term] = _compare_gradients(
                    group, reference if key in backbone else None, groups[key]['ce_norm'])
        if not all(math.isfinite(v) for v in losses.values()):
            raise FloatingPointError('nonfinite probe loss')
        return dict(scale=scale, pairs=len(pairs), supervised_tokens=batch.tokens, losses=losses,
                    groups=groups, coverage=dict(active_layers=depth, layer_indices=layers,
                    missing_projections=sorted(_PROJECTIONS.keys() - projections.keys()),
                    ce_capture_bytes=sum(a.nbytes for a in reference.values())))
    finally:
        clear()


def _read_views(model, head, views, starts, width, pad, *, packed):
    """Force the physical layout: best-fit packing may reorder or fall back.

    The first logical view is the probe, not necessarily first on the row.
    Gather and mask like JEPA training, including -1 for semantic padding.
    """
    ids = np.full((1, width), pad, np.int32)
    docs = np.full_like(ids, -1)
    positions = np.zeros_like(ids)
    rows = np.full((len(views), max(map(len, views))), -1, np.int32)
    for i, (view, start) in enumerate(zip(views, starts, strict=True)):
        pos = np.arange(len(view))
        rows[i, :len(view)] = start + pos
        ids[0, start + pos] = view
        docs[0, start + pos] = i
        positions[0, start + pos] = pos
    options = {}
    if packed:
        options = dict(position_ids=xp.asarray(positions),
                       dual_resolution_metadata={'document_ids': xp.asarray(docs)})
    h = model.forward_body(xp.asarray(ids), return_cache=False, **options)
    logical = h[0, xp.asarray(rows)]
    z, _, _ = head.forward(logical, xp.asarray(rows >= 0))
    return asnumpy(logical[0, :len(views[0])]).copy(), asnumpy(z[0]).copy()


def _errors(actual, reference, window, phases, stride):
    h, z = actual
    ref_h, ref_z = reference
    delta = h.astype(np.float64) - ref_h
    dz = z.astype(np.float64) - ref_z
    if not np.isfinite(delta).all() or not np.isfinite(dz).all():
        raise FloatingPointError('nonfinite isolation readout')
    return dict(hidden_max_abs=float(np.abs(delta).max()), embedding_max_abs=float(np.abs(dz).max()),
                hidden_l2=float(np.linalg.norm(delta)), embedding_l2=float(np.linalg.norm(dz)),
                boundary_max_abs=float(np.abs(delta[:window - 1]).max()),
                phase_max_abs={str(p): float(np.abs(delta[p::stride]).max())
                               for p in phases if p < len(h)})


def isolation_report(model, head, config, pairs, eos):
    """Compare one intact A view's final hidden rows and raw embedding to alone.

    Prefer an A with a verified incompatible negative. 'Unrelated' means a B
    from a different pair index, not a verified semantic judgement. No negatives
    are synthesized. Neighbours precede A so causal leakage can be observed.
    Coverage describes geometry, not instrumented internal activations: boundary
    errors cover the first window-1 queries; phase errors sample hidden states
    at the configured sparse key positions. No truncation or implicit fallback.
    """
    _batch(model, head, config, pairs, eos)
    block = model.blocks[0]
    stride, phases = block.attention.sparse_stride, block.attention.sparse_phases
    window, limit = block.conv.window, model.config.context_length
    suffix = () if head.config.exclude_eos else (eos,)

    def aligned(n):
        return (n + stride - 1) // stride * stride

    verified = [p for p in pairs if p.classification == 'incompatible' and p.negative]

    def priority(p):
        size = len(p.a) + len(suffix)
        available = limit - size
        return (bool(p.negative and aligned(len(p.negative) + len(suffix)) <= available),
                aligned(len(p.b) + len(suffix)) <= available, available >= 2 * stride, size)

    pair = max(verified or pairs, key=priority)
    other = min((p for p in pairs if p.index != pair.index), key=lambda p: len(p.b))
    anchor = pair.a + suffix
    n = len(anchor)
    partner = pair.b + suffix
    unrelated = other.b + suffix
    cases, skipped = {}, {}

    def alone(view):
        return _read_views(model, head, [view], [0], len(view), eos, packed=False)

    reference = alone(anchor)
    alone(unrelated)
    cases['after_intervening'] = dict(start=0, width=n, errors=_errors(
        alone(anchor), reference, window, phases, stride))

    def probe(name, start, neighbour=(), pad=eos, control=None):
        width = aligned(start + n)
        if width > limit:
            skipped[name] = f'needs {width} positions, context is {limit}'
            return None
        views, starts = [anchor], [start]
        if neighbour:
            views.append(neighbour)
            starts.append(0)
        actual = _read_views(model, head, views, starts, width, pad, packed=True)
        gap = start - len(neighbour)
        case = dict(start=start, width=width, neighbour_tokens=len(neighbour), prefix_pad=gap,
                    trailing_pad=width - start - n,
                    conv_neighbour_in_range=bool(neighbour and gap < window - 1),
                    neighbour_sparse_phases=[p for p in phases if p < len(neighbour)],
                    errors=_errors(actual, reference, window, phases, stride))
        if control is not None:
            case['change_errors'] = _errors(actual, control, window, phases, stride)
        cases[name] = case
        return actual

    start = aligned(len(partner))
    original = probe('partner', start, partner)
    # Mutate content only, keeping the same layout and any structural EOS.
    replacement = next((t for t in anchor + unrelated + partner if t != eos), None)
    modified = tuple(eos if t == replacement else replacement for t in pair.b) + suffix
    if replacement is None or modified == partner:
        skipped['modified_neighbour'] = 'no distinct content token'
    else:
        probe('modified_neighbour', start, modified, control=original)
    probe('shifted_partner', start + stride, partner)
    probe('unrelated', aligned(len(unrelated)), unrelated)
    if verified:
        negative = pair.negative + suffix
        probe('incompatible', aligned(len(negative)), negative)
    else:
        skipped['incompatible'] = 'no verified incompatible negative'
    padded = probe('pad', stride)
    if replacement is not None:
        probe('changed_pad', stride, pad=replacement, control=padded)
    else:
        skipped['changed_pad'] = 'no non-EOS content token'
    probe('shifted_pad', 2 * stride)
    coverage = dict(pair_index=int(pair.index), view='a', unrelated_index=int(other.index),
                    verified_incompatible=len(verified), anchor_tokens=n, include_eos=bool(suffix),
                    stride=stride, convolution_window=window, max_internal_conv_lag=min(window, n) - 1,
                    sparse_key_counts={str(p): len(range(p, n, stride)) for p in phases},
                    packed_starts=sorted({c['start'] for c in cases.values() if c['start']}))
    return dict(coverage=coverage, cases=cases, skipped=skipped)
