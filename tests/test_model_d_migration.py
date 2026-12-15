"""Check the optimizer age and payload of a one-way Model D migration."""
from dataclasses import asdict
import json

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.checkpoint import load_checkpoint, save_checkpoint
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.optim.adamw import AdamW
from ops.checkpoints.migrate_model_d import migrate, signature
from tests.test_model_d import _tiny


@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='offline CPU migration')
def test_migrate_temporal_adam_age_and_state(tmp_path):
    source, stage = tmp_path / 'original', tmp_path / 'migrated'
    cfg = _tiny()
    model = DecoderLanguageModel(cfg, rng_seed=42, dtype='float32')
    params = model.parameters()
    old = [p for p in params if not p.name.endswith('.W_temporal')]
    weights = {p.name: p.data for p in old}
    state = dict(step=1030, optimizer_kind='adamw', production_schedule_step=1030,
                 training_resume_contract=dict(parameter_signature_sha256=signature(old), scheduler={'warmup_steps': 2000}),
                 heterogeneous_state={'peer_sampler': {'slot': 7}}, train_rng_state=[1, 2],
                 optimizer_parameter_birth_steps={p.name: 0 for p in old})
    opt = dict(step=1030, master_weights=weights, m={k: v + 1 for k, v in weights.items()},
               v={k: v ** 2 for k, v in weights.items()})
    save_checkpoint(source, weights, opt, state)
    config = dict(asdict(cfg), dtype='float32', convolution_residual_scale=1.0)
    (source / 'config.json').write_text(json.dumps(config))
    assert migrate(source, stage) == (1030, cfg.n_layers * 15 * cfg.d_model)
    assert 'convolution_residual_scale' not in json.loads((stage / 'config.json').read_text())
    assert json.loads((source / 'config.json').read_text())['convolution_residual_scale'] == 1.0
    data, saved, resumed = load_checkpoint(stage)
    assert set(data) == {p.name for p in params}
    assert resumed['training_resume_contract']['parameter_signature_sha256'] == signature(params)
    for key in ('heterogeneous_state', 'production_schedule_step', 'train_rng_state'):
        assert resumed[key] == state[key]
    for p in old:
        np.testing.assert_array_equal(data[p.name], p.data)
        for key in ('master_weights', 'm', 'v'):
            np.testing.assert_array_equal(saved[key][p.name], opt[key][p.name])
    adam = AdamW(params, lr=0.0005155, beta2=0.95, weight_decay=0.1)
    adam.step_index = saved['step']
    assert adam.restore_parameter_birth_steps(resumed['optimizer_parameter_birth_steps']) == len(params)
    for i, p in enumerate(params):
        adam.restore_master_weight(i, saved['master_weights'][p.name])
        adam.restore_moments(i, saved['m'][p.name], saved['v'][p.name])
        if p.name not in weights:
            np.testing.assert_array_equal(data[p.name], np.float32(1 / np.sqrt(4 * cfg.n_layers)))
            np.testing.assert_array_equal(adam.m[i], 0)
            np.testing.assert_array_equal(adam.v[i], 0)
            p.grad.fill(1)
    adam.step()
    for block in model.blocks:
        p = block.conv.W_temporal
        np.testing.assert_allclose(p.data, data[p.name] - 0.0005155, atol=3e-8, rtol=0)
    with pytest.raises(ValueError, match='unmigrated'):
        migrate(stage, tmp_path / 'duplicate')
