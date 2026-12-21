"""Private CPU diagnostic bindings. No hooks are installed during discovery."""
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from .model_lab import components, mute


@dataclass(frozen=True)
class Point:
    architecture: str
    component: str
    tensor: str
    module: object
    shape: tuple
    positions: tuple
    intervention: bool = False

    def metadata(self):
        layer, _, operator = self.component.partition('.')
        return dict(identifier=f'{self.component}.{self.tensor}', architecture=self.architecture,
                    adapter_version=1, layer=int(layer) if operator else None,
                    operator=operator or layer, tensor=self.tensor, shape=self.shape,
                    axes='batch,token,channel', dtype='float32', positions=self.positions,
                    capture=True, intervention=self.intervention, gradients=False, materialized=True,
                    bytes_per_position=4*self.shape[0]*self.shape[2],
                    full_bytes=4*self.shape[0]*self.shape[1]*self.shape[2])


def native_points(model, batch, length, positions=()):
    cfg = model.config
    if cfg.progressive_depth or not (cfg.is_model_d or (not cfg.is_model_c and cfg.dual_resolution.enabled
            and cfg.dual_resolution.compression_mode == 'matrix_pool' and cfg.ffn_mode == 'dense')):
        raise ValueError('unsupported instrumentation architecture')
    if np.dtype(model.dtype) != np.float32:
        raise ValueError('instrumentation requires FP32')
    family = 'D' if cfg.is_model_d else 'B'
    shape = (batch, length, cfg.d_model)
    names = dict(conv='conv_norm', ffn_a='conv_ffn_norm', attention='norm1', ffn='norm2')
    result = []
    for name, module in components(model):
        layer, operator = name.split('.')
        norm = getattr(model.blocks[int(layer)], names[operator])
        result.append(Point(family, name, 'residual_in', norm, shape, positions))
        result.append(Point(family, name, 'branch_out', module, shape, (), True))
    result.append(Point(family, 'final_norm', 'residual_in', model.final_norm, shape, positions))
    return result


def feature_spectrum(states):
    """Exact centered PCA over selected positions; no claim of semantic axes."""
    rows = []
    for name, state in states:
        x = state[0].astype(np.float64)
        x -= x.mean(axis=0)
        energy = np.linalg.svd(x, compute_uv=False)**2
        total = float(energy.sum())
        rows.append(dict(component=name, samples=len(x), centered_energy=total,
                         pc1_fraction=float(energy[0]/total) if total else None,
                         participation_ratio=float(total**2/(energy @ energy)) if total else None))
    return rows


def patch_trial(model, points, ids, baseline, source, component, position):
    """Replace a single branch contribution, not its skip path, on aligned sequences."""
    modules = {p.component: p.module for p in points if p.intervention}
    if (component not in modules or type(position) is not int or not 0 <= position < ids.shape[1]-1
            or source is None or len(ids) != 1 or source.shape != ids.shape
            or not np.issubdtype(source.dtype, np.integer) or source.min() < 0
            or source.max() >= model.config.tokenizer_vocab_size):
        raise ValueError('patch requires a branch, valid position and aligned single-sequence donor IDs')
    module = modules[component]
    original = module.forward
    captured = []

    def run(tokens, replacement=None):
        captured.clear()

        def hook(*args, **kwargs):
            result = original(*args, **kwargs)
            y = result[0] if isinstance(result, tuple) else result
            if y.shape != (1, ids.shape[1]-1, model.config.d_model):
                raise ValueError('unsupported branch shape')
            captured.append(y[:, position].copy())
            if replacement is None:
                return result
            out = y.copy()
            out[:, position] = replacement
            return (out, *result[1:]) if isinstance(result, tuple) else out

        with patch.object(module, 'forward', hook):
            logits = model.forward(tokens[:, :-1].astype(np.int64), return_cache=False)
        if len(captured) != 1 or not np.isfinite(logits).all():
            raise RuntimeError('invalid activation patch execution')
        return logits, captured[0]

    def loss(logits):
        z = logits[0, position].astype(np.float64)
        return float(np.logaddexp.reduce(z)-z[ids[0, position+1]])

    try:
        donor, vector = run(source)
        donor_ce = loss(donor)
        del donor
        changed, _ = run(ids, vector)
        if not np.array_equal(changed[:, :position], baseline[:, :position]):
            raise RuntimeError('patch changed an earlier prediction')
        before, after = loss(baseline), loss(changed)
        gap = before-donor_ce
        small = abs(gap) <= 1e-6*max(1, abs(before), abs(donor_ce))
        return dict(component=component, position=position, target_id=int(ids[0, position+1]),
                    recipient_ce=before, donor_ce=donor_ce, patched_ce=after, delta_ce=after-before,
                    near_zero_gap=small, restoration=None if small else (before-after)/gap, restored=True)
    finally:
        if not np.array_equal(model.forward(ids[:, :-1].copy(), return_cache=False), baseline):
            raise RuntimeError('baseline not restored after patch')


def circuit_trial(model, points, ids, baseline, circuit):
    """Exact branch-subset disruption and retention, not edge discovery."""
    modules = {p.component: p.module for p in points if p.intervention}
    names = circuit.split('+')
    selected = set(names)
    if not selected < modules.keys() or len(names) != len(selected):
        raise ValueError('choose a proper subset of distinct branch names')
    targets = ids[:, 1:].copy()
    reference = float(model.compute_loss(baseline, targets)[0])
    rows = []
    for condition, removed in [('disrupt', selected), ('retain', modules.keys()-selected),
                               ('all_muted', modules.keys())]:
        try:
            with ExitStack() as stack:
                for name in sorted(removed):
                    stack.enter_context(mute(modules[name], 'forward', []))
                logits = model.forward(ids[:, :-1].copy(), return_cache=False)
            ce = float(model.compute_loss(logits, targets)[0])
            if not np.isfinite(ce):
                raise FloatingPointError('nonfinite circuit CE')
            rows.append(dict(component=circuit, condition=condition, muted=len(removed),
                             reference_ce=reference, ce=ce, delta_ce=ce-reference, restored=True))
        finally:
            if not np.array_equal(model.forward(ids[:, :-1].copy(), return_cache=False), baseline):
                raise RuntimeError('baseline not restored after circuit intervention')
    return rows
