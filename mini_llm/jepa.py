"""Opt-in, single-device Model D paired training. No inference dependencies."""
from dataclasses import dataclass
import math
import os

import numpy as np

from .backend import BACKEND_NAME, asnumpy, xp
from .jepa_loss import LossConfig, embedding_metrics, semantic_loss
from .model.semantic_head import SemanticHeadConfig
from .optim.grad_clip import clip_grad_global_norm


@dataclass(frozen=True)
class JepaConfig:
    semantic_head: SemanticHeadConfig = SemanticHeadConfig()
    loss: LossConfig = LossConfig()
    pairs_per_batch: int = 32
    semantic_warmup_steps: int = 0
    head_lr_multiplier: float = 1.
    jepa_cost_ratio: float = 1.

    def __post_init__(self):
        if type(self.pairs_per_batch) is not int or self.pairs_per_batch < 2:
            raise ValueError('VICReg requires at least two distinct pairs per microbatch')
        if type(self.semantic_warmup_steps) is not int or self.semantic_warmup_steps < 0:
            raise ValueError('semantic_warmup_steps must be a nonnegative integer')
        if (type(self.jepa_cost_ratio) not in (int, float) or not math.isfinite(self.jepa_cost_ratio)
                or self.jepa_cost_ratio < 0):
            raise ValueError('jepa_cost_ratio must be finite and nonnegative')
        if not math.isfinite(self.head_lr_multiplier) or self.head_lr_multiplier <= 0:
            raise ValueError('head_lr_multiplier must be finite and positive')

    @classmethod
    def from_dict(cls, *, semantic_head=None, loss=None, **kwargs):
        return cls(SemanticHeadConfig(**(semantic_head or {})), LossConfig(**(loss or {})), **kwargs)


@dataclass
class PackedViews:
    documents: np.ndarray
    positions: np.ndarray
    # Logical [A..., B...] -> physical flat row. -1 marks semantic padding.
    rows: np.ndarray
    stride: int
    active_rows: np.ndarray | None = None


@dataclass
class Batch:
    indices: tuple
    inputs: np.ndarray
    targets: np.ndarray
    mask: np.ndarray
    tokens_a: int
    tokens_b: int
    packed: PackedViews | None = None
    equivalence_ids: np.ndarray | None = None

    @property
    def tokens(self):
        return self.tokens_a + self.tokens_b


def _equivalence_ids(pairs):
    """Connect pairs sharing an entire positive token sequence on either side."""
    parent = list(range(len(pairs)))
    seen = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, pair in enumerate(pairs):
        for view in (pair.a, pair.b):
            left, right = root(i), root(seen.setdefault(tuple(view), i))
            parent[max(left, right)] = min(left, right)
    return np.array([root(i) for i in range(len(pairs))], dtype=np.int32)


def _rows(views, eos, context, include_eos):
    # As in document-first AR, EOS is a target. Optionally expose that last
    # hidden state to the auxiliary branch without supervising EOS -> padding.
    lengths = np.array([len(v) for v in views])
    width = int(lengths.max()) + int(include_eos)
    if lengths.min() < 1 or width > context:
        raise ValueError(f'empty or overlong view (width={width}, context={context}); never truncate a pair')
    ids = np.full((len(views), width + 1), eos, dtype=np.int32)
    for row, view in enumerate(views):
        ids[row, :len(view)] = view
    return ids, lengths


def _pack(batch, lengths, width, stride, eos, include_eos):
    # Best-fit decreasing changes only physical placement, never pair order.
    # Model D's sparse phases are physical indices, independent of RoPE.
    sizes = lengths + int(include_eos)
    if width < sizes.max() or width % stride:
        return batch
    starts = np.empty(len(sizes), dtype=np.int32)
    free = []
    for i in np.argsort(-sizes, kind='stable'):
        size = int((sizes[i] + stride - 1) // stride * stride)
        row = min((j for j, space in enumerate(free) if space >= size),
                  key=free.__getitem__, default=len(free))
        if row == len(free):
            free.append(width)
        starts[i] = (row + 1) * width - free[row]
        free[row] -= size
    if len(free) * width >= batch.inputs.size:
        return batch
    shape = (len(free), width)
    doc, pos = np.nonzero(np.arange(batch.inputs.shape[1]) < sizes[:, None])
    dest = starts[doc] + pos
    rows = np.full(batch.inputs.shape, -1, dtype=np.int32)
    rows[doc, pos] = dest
    documents = np.full(shape, -1, dtype=np.int32)
    positions = np.zeros(shape, dtype=np.int32)
    documents.flat[dest] = doc
    positions.flat[dest] = pos
    # Padding has its own document ID, so no valid query or convolution can
    # read it. Copy the shifted targets too, never shift across packed views.
    inputs = np.full(shape, eos, dtype=np.int32)
    targets = inputs.copy()
    mask = np.zeros(shape, dtype=bool)
    inputs.flat[dest] = batch.inputs[doc, pos]
    targets.flat[dest] = batch.targets[doc, pos]
    mask.flat[dest] = batch.mask[doc, pos]
    return Batch(batch.indices, inputs, targets, mask, batch.tokens_a, batch.tokens_b,
                 PackedViews(documents, positions, rows, stride))


def pair_batch(pairs, eos, context, *, include_eos=False, pack_width=0, stride=16, compact_ffn=False):
    indices = tuple(p.index for p in pairs)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError('expected distinct pair indices')
    views = [p.a for p in pairs] + [p.b for p in pairs]
    ids, lengths = _rows(views, eos, context, include_eos)
    a, b = np.split(lengths, 2)
    mask = np.arange(ids.shape[1] - 1) < lengths[:, None]
    batch = Batch(indices, ids[:, :-1].copy(), ids[:, 1:].copy(), mask, int(a.sum()), int(b.sum()))
    if pack_width:
        batch = _pack(batch, lengths, min(context, pack_width), stride, eos, include_eos)
    batch.equivalence_ids = _equivalence_ids(pairs)
    if compact_ffn and batch.packed is not None:
        # Keep structural EOS even when it has no CE target. Round the GEMM
        # up with isolated padding rows to preserve aligned fused FFN tiles.
        keep = batch.packed.documents.ravel() >= 0
        padding = (-int(keep.sum())) % 128
        if padding < keep.size - keep.sum():
            keep[np.flatnonzero(~keep)[:padding]] = True
            batch.packed.active_rows = np.flatnonzero(keep).astype(np.int32)
    return batch


def _scalars(metrics):
    values = asnumpy(xp.stack(list(metrics.values()))).tolist()
    return dict(zip(metrics, values))


def evaluate(model, head, pairs, eos, context, *, chunk=512):
    views = [p.a for p in pairs] + [p.b for p in pairs] + [p.negative for p in pairs if p.negative is not None]
    extra = int(not head.config.exclude_eos)
    ids, lengths = _rows(views, eos, context, extra)
    hidden = model.forward_body(xp.asarray(ids[:, :-1].copy()), return_cache=False)
    mask = xp.asarray(np.arange(hidden.shape[1]) < (lengths + extra)[:, None])
    z, _, iterations = head.forward(hidden, mask, diagnostics=True)
    metrics = embedding_metrics(z, pairs) | (_scalars(iterations) if iterations else {})
    # Only A/B predict next tokens, including EOS as a target but never EOS -> padding.
    n = 2 * len(pairs)
    valid = np.arange(hidden.shape[1]) < lengths[:n, None]
    ce, _ = model.chunked_lm_head_loss_forward(hidden[:n], ids[:n, 1:], chunk_tokens=chunk, loss_mask=valid)
    metrics.update(ce=ce, supervised_tokens=int(lengths[:n].sum()),
                   cosine_gap=metrics['positive_cosine'] - metrics['unrelated_cosine'])
    return metrics


def backward_batch(model, batch, *, normalizer, chunk, checkpoint=False, head=None,
                   loss=LossConfig(), semantic_scale=1., diagnostics=None, mark=None):
    """One tape per microbatch. The optional mark callback is for CUDA benchmarks only."""
    layout = batch.packed
    options = {}
    if layout is not None:
        if not model.config.is_model_d or model.config.dual_resolution.sparse_retrieval_stride != layout.stride:
            raise ValueError('packed views require the matching Model D sparse stride')
        docs = xp.asarray(layout.documents)
        positions = xp.asarray(layout.positions)
        metadata = {'document_ids': docs}
        if layout.active_rows is not None:
            metadata['dense_ffn_active_rows'] = xp.asarray(layout.active_rows)
        options = dict(position_ids=positions, dual_resolution_metadata=metadata)
    hidden, tape = model.forward_body(xp.asarray(batch.inputs), activation_checkpoint=checkpoint, **options)
    mask = xp.asarray(batch.mask)
    ce, dx = model.chunked_lm_head_loss_and_backward(
        hidden, batch.targets, chunk_tokens=chunk, loss_mask=mask, normalizer_count=normalizer)
    metrics = {'ce': ce}
    if head is not None:
        semantic_input = hidden
        if layout is not None:
            rows = xp.asarray(layout.rows)
            mask = rows >= 0
            semantic_input = hidden.reshape(-1, hidden.shape[-1])[rows]
        elif not head.config.exclude_eos:
            mask = xp.arange(hidden.shape[1])[None, :] <= mask.sum(axis=1)[:, None]
        if mark:
            mark('forward_start')
        z, cache, _ = head.forward(semantic_input, mask)
        if mark:
            mark('forward_end')
        kwargs = {}
        if getattr(loss, 'regularization', None) == 'directional_moments':
            kwargs['equivalence_ids'] = batch.equivalence_ids
        dz, values = semantic_loss(z, loss, scale=semantic_scale, **kwargs)
        metrics.update(values)
        if mark:
            mark('backward_start')
        ds = head.backward(dz, cache)
        if mark:
            mark('backward_end')
        if layout is not None:
            # Inverse gather (including an explicit zero for padding), without
            # repeated-index writes, atomics or a device nonzero synchronization.
            ds = xp.where((docs >= 0)[..., None], ds[docs, positions], 0.)
        if diagnostics is not None:
            # Exact branch-specific parameter VJPs for the backbone final RMSNorm
            # scale, before clipping. No replay or additional decoder pass.
            norm = tape['final_norm_cache']
            normalized = norm['x'].astype(xp.float32, copy=False) * norm['inv_rms']
            for label, gradient in [('ce', dx), ('semantic', ds)]:
                diagnostics[label] += (normalized * gradient.astype(xp.float32, copy=False)).sum((0, 1))
        dx = (dx.astype(xp.float32, copy=False) + ds).astype(hidden.dtype, copy=False)
        del ds, cache
    if BACKEND_NAME == 'cupy' and os.environ.get('MINI_LLM_ORDERED_PARAMETER_REDUCTIONS') == '1':
        # IDs are still on the host. Avoid a synchronizing device unique/count.
        ids = batch.inputs.ravel()
        rows = np.argsort(ids, kind='stable').astype(np.int32)
        sorted_ids = ids[rows]
        offsets = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1, ids.size].astype(np.int32)
        tape['embed_cache']['ordered_groups'] = tuple(xp.asarray(a) for a in (sorted_ids[offsets[:-1]], offsets, rows))
    model.backward_body(dx, tape)
    return metrics


def _merge_metrics(totals, metrics, n=1):
    # Peer partials already use global denominators; merge them with n=1.
    for key, value in metrics.items():
        if key in ('min_norm', 'max_norm'):
            op = xp.minimum if key == 'min_norm' else xp.maximum
            totals[key] = op(totals[key], value) if key in totals else value
        else:
            if n != 1 and key not in ('ce', 'semantic_loss') and not key.startswith('weighted_'):
                value = value / n
            totals[key] = totals.get(key, 0.) + value


def accumulate_batches(model, head, batches, config, *, total, n, factor, chunk, checkpoint,
                       resident_rows, diagnostics, mark=None):
    """Accumulate a replica's contribution using both global denominators."""
    probes = {}
    if head is not None and diagnostics:
        probes = {k: xp.zeros(model.config.d_model, dtype=xp.float32) for k in ('ce', 'semantic')}
    totals = {}
    for batch in batches:
        replay = checkpoint and batch.inputs.size > resident_rows
        metrics = backward_batch(model, batch, normalizer=total, chunk=chunk, checkpoint=replay,
                                 head=head, loss=config.loss, semantic_scale=factor / n,
                                 diagnostics=probes or None, mark=mark)
        _merge_metrics(totals, metrics, n)
    return totals, probes


def train_step(model, head, optim, head_optim, batches, config, *, lr, grad_clip=1.,
               chunk=1024, checkpoint=False, diagnostics=False, mark=None, resident_rows=0, peer=None):
    """Combine CE per token and regularized semantic losses per equal-size microbatch."""
    n = len(batches)
    if not n or any(len(b.indices) != config.pairs_per_batch for b in batches):
        raise ValueError('each accumulation microbatch must have pairs_per_batch pairs')
    warmup = config.semantic_warmup_steps
    factor = min(1., (head_optim.step_index + 1) / warmup) if head is not None and warmup else 1.
    # Send the same effective scale to both replicas, before microbatch averaging.
    factor *= config.jepa_cost_ratio
    options = dict(total=sum(b.tokens for b in batches), n=n, factor=factor, chunk=chunk,
                   checkpoint=checkpoint, resident_rows=resident_rows, diagnostics=diagnostics)
    if peer is not None:
        if head is None or mark or not 0 < peer.count < n:
            raise ValueError('paired peer requires owner and peer batches and a semantic head')
        peer.begin(batches[-peer.count:], options)
        batches = batches[:-peer.count]
    optim.zero_grad()
    if head is not None:
        head_optim.zero_grad()
    totals, probes = accumulate_batches(model, head, batches, config, **options, mark=mark)
    if peer is not None:
        peer.reduce(totals, probes)
    if 'mean_squared_norm' in totals:
        totals['rms_norm'] = xp.sqrt(totals.pop('mean_squared_norm'))
    totals['loss'] = totals['ce'] + totals.get('semantic_loss', 0.)
    if probes:
        for name, value in probes.items():
            totals[name + '_final_norm_grad'] = xp.linalg.norm(value)
        denom = totals['ce_final_norm_grad'] * totals['semantic_final_norm_grad']
        totals['ce_semantic_cosine'] = xp.dot(probes['ce'], probes['semantic']) / xp.where(denom == 0, 1., denom)
    params = optim.parameters + (head_optim.parameters if head is not None else [])
    norm, _, finite = clip_grad_global_norm(params, max_norm=grad_clip)
    if not finite:
        raise FloatingPointError('nonfinite gradient before JEPA update')
    totals['grad_norm'] = norm
    results = _scalars(totals)
    if head is not None:
        results.update(jepa_cost_ratio=config.jepa_cost_ratio, jepa_effective_scale=factor)
    if not math.isfinite(results['loss']):
        raise FloatingPointError('nonfinite JEPA loss')
    optim.step(lr=lr)
    if head is not None:
        head_optim.step(lr=lr * config.head_lr_multiplier)
    model.refresh_compute_buffers()
    return results
