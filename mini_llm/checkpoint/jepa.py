"""Native backbone checkpoint plus an opt-in, transactionally published head."""
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import load_checkpoint, save_checkpoint
from ..backend import xp


_GROUPS = ('master_weights', 'm', 'v')


def _groups(optimizer):
    return {name: {p.name: value for p, value in zip(optimizer.parameters, getattr(optimizer, name))}
            for name in _GROUPS}


def save_paired(path, model, optimizer, head_optimizer, state):
    if state['jepa']['steps'] != head_optimizer.step_index:
        raise ValueError('inconsistent semantic optimizer step')
    state = dict(state, optimizer_kind='adamw', optimizer_parameter_birth_steps=optimizer.parameter_birth_step_state(),
                 adamw_hyperparameters=dict(beta1=optimizer.beta1, beta2=optimizer.beta2, eps=optimizer.eps),
                 unembedding_lr_ratio=optimizer.unembedding_lr_ratio)
    auxiliary = {group + '.' + key: value for group, values in _groups(head_optimizer).items()
                 for key, value in values.items()}
    # Save compute tensors too: at step zero they need not be casts of an
    # updated master. FP32 is lossless for BF16 and avoids NumPy void dtypes.
    auxiliary.update({'weight.' + p.name: p.data.astype(xp.float32, copy=False)
                      for p in head_optimizer.parameters})
    save_checkpoint(path, {p.name: p.data for p in model.parameters()},
                    dict(step=optimizer.step_index, **_groups(optimizer)), state,
                    auxiliary_optimizer_arrays=auxiliary)


def _restore(optimizer, weights, groups, step, births):
    names = {p.name for p in optimizer.parameters}
    if set(weights) != names or any(set(groups.get(k, {})) != names for k in _GROUPS):
        raise ValueError('incomplete or unexpected parameters or AdamW state')
    optimizer.step_index = int(step)
    optimizer.restore_parameter_birth_steps(births)
    for i, p in enumerate(optimizer.parameters):
        weight = weights.pop(p.name)
        master, m, v = (groups[k].pop(p.name) for k in _GROUPS)
        if (weight.shape != p.shape or any(x.dtype != np.float32 for x in (master, m, v))
                or not optimizer.restore_master_weight(i, master) or not optimizer.restore_moments(i, m, v)):
            raise ValueError(f'incompatible checkpoint tensor: {p.name}')
        p.data[...] = xp.asarray(weight)


def normalized_paired_config(saved):
    """Expand historical loss defaults without borrowing requested resume values."""
    from ..jepa_loss import LossConfig

    loss = asdict(LossConfig(**saved['loss']))
    return {'jepa_cost_ratio': 1., **saved, 'loss': loss}


def restore_paired(path, model, optimizer, head_optimizer, config):
    weights, groups, state = load_checkpoint(path, optimizer_on_host=True)
    if (not state or state.get('optimizer_kind') != 'adamw' or not groups or
            set(groups) != {'step', *_GROUPS} or state.get('prediction_objective', 'ar') != 'ar'):
        raise ValueError('requires a complete native AR AdamW checkpoint')
    _restore(optimizer, weights, groups, groups['step'], state.get('optimizer_parameter_birth_steps'))
    model.refresh_compute_buffers()
    if 'jepa' in state:
        info = state['jepa']
        if normalized_paired_config(info['config']) != asdict(config):
            raise ValueError('JEPA configuration differs from checkpoint')
        with np.load(Path(path) / 'optimizer_state' / 'auxiliary.npz', allow_pickle=False) as archive:
            names = [p.name for p in head_optimizer.parameters]
            expected = {k + '.' + name for k in ('weight', *_GROUPS) for name in names}
            if set(archive.files) != expected:
                raise ValueError('incomplete semantic checkpoint')
            groups = {k: {name: archive[k + '.' + name] for name in names} for k in ('weight', *_GROUPS)}
        _restore(head_optimizer, groups.pop('weight'), groups, info['steps'], {})
    return state
