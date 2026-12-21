"""Exercise the actual training entry point with isolated, tiny local assets."""
import csv
from dataclasses import replace
import json
import os
import sys

import numpy as np
import pytest

import train_model
from mini_llm.backend import BACKEND_NAME
from mini_llm.checkpoint import load_checkpoint
from mini_llm.model_loading import load_native_checkpoint
from tests.test_jepa_data import campaign, publish
from tests.test_model_d import _tiny


@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='small CPU CLI transition')
@pytest.mark.parametrize('regularization', ['vicreg', 'directional_moments'])
def test_paired_phase_cli(campaign, monkeypatch, regularization):
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    publish(campaign)
    publish(campaign, first=106)  # Leave a full training batch after reserving two pairs.
    tokenizer = campaign / 'tokenizer.json'
    for split in ('train', 'val'):
        np.array(([4, 5, 6, 7] * 8 + [1]) * 5, np.uint16).tofile(campaign / f'{split}_shard_000.bin')
    cfg = replace(_tiny(), tokenizer_vocab_size=8)
    monkeypatch.setattr(train_model, 'model_config_from_name', lambda _: cfg)
    standard, paired, returned = [campaign / name / 'model_D' for name in ('start', 'paired', 'return')]
    off, on = campaign / 'off.json', campaign / 'on.json'
    off.write_text(json.dumps(dict(enabled=False)))
    on.write_text(json.dumps(dict(enabled=True, dataset='.', pairs_per_batch=2, jepa_cost_ratio=.5,
                                      loss=dict(regularization=regularization),
                                  semantic_head=dict(state_dim=24, embedding_dim=8, value_dim=16, query_key_dim=8))))

    def invoke(destination, *argv):
        monkeypatch.setattr(sys, 'argv', ['train_model.py', '--tokenizer-path', str(tokenizer),
                            '--max-run-steps', '1', '--checkpoint-dir', str(destination), *map(str, argv)])
        train_model.main()

    invoke(standard, '--model', 'model-d', '--precision', 'float32', '--jepa-config', off,
           '--shard-dir', campaign, '--batch-size', 1, '--grad-accum-steps', 1,
           '--context-length', 16, '--warmup-steps', 2, '--total-steps', 10, '--val-interval', 10)
    log = campaign / 'history' / 'model_D.csv'
    invoke(paired, '--resume-from', standard, '--jepa-config', on, '--lm-head-chunk', 8, '--log-file', log,
           '--runtime-profile', 'reference', '--jepa-pack-width', 16, '--jepa-resident-rows', 12,
           '--no-compact-grouped-ffn-padding', '--model-d-split-replay-mib', 0)
    assert load_checkpoint(paired)[2]['jepa']['config']['jepa_cost_ratio'] == .5
    with pytest.raises(ValueError, match='runtime settings changed'):
        invoke(paired, '--resume-from', paired, '--jepa-config', on, '--jepa-pack-width', 0)
    invoke(paired, '--resume-from', paired, '--jepa-config', on, '--jepa-cost-ratio', 2)
    with log.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert [(r['step'], r['start_step'], r['jepa_cost_ratio']) for r in rows] == [('2', '1', '0.5'), ('3', '2', '2.0')]
    assert all(not r['val_ce'] and not r['evaluation_json'] for r in rows)
    if regularization == 'directional_moments':
        for row in rows:
            assert row['regularization'] == regularization and not row['variance']
            assert float(row['semantic_loss']) == pytest.approx(sum(float(row['weighted_' + k])
                for k in ('alignment', 'directional_first', 'directional_second')))
            assert float(row['min_norm']) <= float(row['rms_norm']) <= float(row['max_norm'])
    paired_environment = os.environ.copy()
    weights, adam, state = load_checkpoint(paired)
    assert state['jepa']['config']['jepa_cost_ratio'] == 2
    assert state['jepa']['contract']['config'] == state['jepa']['config']
    with pytest.raises(ValueError, match='enabled --jepa-config'):
        invoke(returned, '--jepa-config', off, '--jepa-cost-ratio', 0)
    runtime = state['jepa']['runtime']
    assert runtime['profile'] == 'reference' and runtime['pack_width'] == 16
    assert runtime['resident_rows'] == 12
    assert runtime['environment']['MINI_LLM_COMPACT_GROUPED_FFN_PADDING'] == '0'
    assert runtime['environment']['MINI_LLM_LM_HEAD_CHUNK_TOKENS'] == '8'
    assert adam['step'] == state['step'] == 3
    assert state['jepa']['steps'] == 2 and state['jepa']['processed_pairs'] == 4
    assert state['jepa']['supervised_tokens_a'] == 8 and state['jepa']['supervised_tokens_b'] == 4
    assert set(weights) == set(adam['master_weights'])
    model = load_native_checkpoint(paired).model
    inputs = np.asarray([[4, 5]], dtype=np.int32)
    logits = model.forward(inputs, return_cache=False)
    assert logits.shape == (1, 2, 8) and np.isfinite(logits).all()
    invoke(returned, '--resume-from', paired, '--shard-dir', campaign)
    new, updated, state = load_checkpoint(returned)
    assert updated['step'] == state['step'] == 4 and set(new) == set(weights)
    assert not (returned / 'optimizer_state' / 'auxiliary.npz').exists()
    assert (paired / 'optimizer_state' / 'auxiliary.npz').is_file()

    if regularization == 'directional_moments':
        # The CE transition above changes process-wide runtime flags. Resume the
        # paired checkpoint in its own environment, as a fresh CLI would.
        monkeypatch.setattr(os, 'environ', paired_environment)
        resume = ('--resume-from', paired, '--jepa-config', on)
        with pytest.raises(ValueError, match='paired resume settings changed'):
            invoke(paired, *resume, '--total-steps', 6, '--grad-accum-steps', 2)
        invoke(paired, *resume, '--total-steps', 6)
        invoke(paired, *resume)
        invoke(paired, *resume, '--total-steps', 6)
        _, adam, final = load_checkpoint(paired)
        info = final['jepa']
        assert final['step'] == adam['step'] == info['contract']['total_steps'] == 6
        assert info['steps'] == 5 and info['processed_pairs'] == 10
        assert info['cooldown']['start_step'] == 3 and info['cooldown']['original_total_steps'] == 10
        with log.open(newline='') as f:
            history = list(csv.DictReader(f))
        floor = info['contract']['peak_lr'] * info['contract']['min_lr_ratio']
        initial = float(rows[-1]['lr'])
        np.testing.assert_allclose([float(r['lr']) for r in history[-3:]],
                                   floor + (initial-floor)*np.array([.75, .25, 0.]), rtol=1e-12)


@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU checkpoint fork')
def test_random_validation_fork(campaign, monkeypatch):
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    publish(campaign)
    publish(campaign, 106)
    model = replace(_tiny(), tokenizer_vocab_size=8)
    monkeypatch.setattr('apps.training.jepa.ModelConfig.model_d', lambda: model)
    source, dest = [campaign / folder / 'model_D' for folder in ('original', 'fork')]
    config = campaign / 'jepa.json'
    settings = dict(enabled=True, dataset='.', pairs_per_batch=2,
                    semantic_head=dict(state_dim=24, embedding_dim=8, value_dim=16, query_key_dim=8))
    def invoke(out, *args):
        argv = ['train_model.py', '--tokenizer-path', campaign/'tokenizer.json', '--jepa-config', config,
                '--checkpoint-dir', out, '--max-run-steps', 1, *args]
        monkeypatch.setattr(sys, 'argv', list(map(str, argv)))
        train_model.main()
    config.write_text(json.dumps(dict(settings, validation_split='structure')))
    invoke(source, '--model', 'model-d', '--precision', 'float32', '--grad-accum-steps', 1,
           '--warmup-steps', 1, '--total-steps', 10, '--val-interval', 1, '--save-interval', 1)
    invoke(source, '--resume-from', source, '--total-steps', 5)
    config.write_text(json.dumps(settings))
    invoke(dest, '--resume-from', source, '--total-steps', 10, '--jepa-random-validation-fork')
    invoke(dest, '--resume-from', dest)
    _, adam, state = load_checkpoint(dest)
    info = state['jepa']
    assert state['step'] == adam['step'] == 4 and info['processed_pairs'] == 8
    assert info['holdout_after'] == 4 and info['validation_split'] == 'random'
    assert 'cooldown' not in info and info['previous_cooldown']['stopped_at'] == 2
    assert info['contract']['total_steps'] == 10
    assert load_checkpoint(source)[2]['step'] == 2


def test_directional_cooldown_schedule():
    from apps.training.jepa import _resume_schedule
    from mini_llm.optim.schedule import WarmupCosineSchedule
    original = WarmupCosineSchedule(.001, 2000, 100000, .03)
    target = WarmupCosineSchedule(.001, 2000, 3000, .03)
    info = dict(contract=dict(total_steps=100000, min_lr_ratio=.03))
    contract = dict(total_steps=3000, min_lr_ratio=.03)
    for start, explicit in [(1999, contract), (2680, {}), (3000, contract)]:
        with pytest.raises(ValueError, match='paired resume settings changed'):
            _resume_schedule(info, contract, explicit, start, target)
    curve = _resume_schedule(info, contract, contract, 2680, target)
    assert curve(2679) == pytest.approx(original(2679))
    assert curve(2680) > .000999 and curve(2999) == pytest.approx(.00003)
    assert all(curve(i) > curve(i+1) for i in range(2679, 2999))
    info['contract'] = contract
    resumed = _resume_schedule(info, contract, {}, 2840, target)
    assert all(resumed(i) == curve(i) for i in range(2840, 3000))


@pytest.mark.parametrize('include_eos', [False, True])
@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU reference')
def test_validation_ce_positive_targets_only(include_eos):
    from mini_llm.jepa import evaluate
    from mini_llm.model.semantic_head import SemanticHead
    from tests.test_jepa_probes import _setup, PAIRS, EOS

    model, head, _ = _setup()
    head = SemanticHead(replace(head.config, exclude_eos=not include_eos))
    result = evaluate(model, head, PAIRS, EOS, 96, chunk=7)
    total = count = 0
    for pair in PAIRS:
        for v in (pair.a, pair.b):
            logits = model.forward(np.array([v], np.int32), return_cache=False)[0].astype(np.float64)
            total += (np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(v)), v[1:] + (EOS,)]).sum()
            count += len(v)
    assert result['supervised_tokens'] == count
    assert result['ce'] == pytest.approx(total / count, rel=1e-6)


def test_paired_runtime_policy(monkeypatch):
    from mini_llm.config import ModelConfig
    from mini_llm.runtime_defaults import apply_jepa_defaults
    device = 'NVIDIA GeForce RTX 5070 Ti'
    def resolve(profile=None, *, gpu=device, free=15700, accumulation=2, **overrides):
        env = {'MINI_LLM_' + k: v for k, v in overrides.items()}
        monkeypatch.setattr(os, 'environ', env)
        settings = apply_jepa_defaults(profile, config=ModelConfig.model_d(), backend_name='cupy',
                                       precision='bf16-mixed', pairs=32, device=gpu, free_mib=free,
                                       accumulation=accumulation)
        return settings, env
    for settings, env in (resolve('reference'), resolve(gpu='other')):
        assert settings == ('reference', 0, 0) and env == {}
    settings, env = resolve()
    assert settings == ('consumer-gpu', 256, 0)
    assert env['MINI_LLM_OPTIMIZER_OFFLOAD'] == 'none'
    assert env['MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB'] == '256'
    assert env['MINI_LLM_ACTIVATION_CHECKPOINT'] == 'block'
    assert resolve(accumulation=32, OPTIMIZER_OFFLOAD='none')[1]['MINI_LLM_OPTIMIZER_OFFLOAD'] == 'none'
    for settings, env in (resolve(OPTIMIZER_OFFLOAD='full'), resolve(free=14000), resolve(accumulation=32)):
        assert settings == ('consumer-gpu', 256, 4096)
        assert env['MINI_LLM_OPTIMIZER_OFFLOAD'] == 'full'
        assert env['MINI_LLM_SHORT_BATCH_TOKENS'] == '4096'
    settings, env = resolve(OPTIMIZER_OFFLOAD='full', ACTIVATION_CHECKPOINT='block', LM_HEAD_CHUNK_TOKENS='512')
    assert settings == ('consumer-gpu', 256, 0)
    assert env['MINI_LLM_LM_HEAD_CHUNK_TOKENS'] == '512'


def test_legacy_paired_runtime(monkeypatch):
    from apps.training.jepa import _runtime
    from mini_llm.jepa import JepaConfig
    monkeypatch.setattr(os, 'environ', {})
    args = train_model.parse_args([])
    args.activation_checkpoint, args.lm_head_chunk = 'block', 64
    saved = _runtime(args, {}, train_model._RUNTIME_OPTIONS, _tiny(), JepaConfig(), {'steps': 1})
    assert saved['profile'] == 'reference' and saved['pack_width'] == saved['resident_rows'] == 0
    assert (args.activation_checkpoint, args.lm_head_chunk) == ('block', 64)


def test_zero_residency_still_replays_on_resume(monkeypatch):
    from apps.training.jepa import _runtime
    from mini_llm.jepa import JepaConfig
    monkeypatch.setattr(os, 'environ', {})
    args = train_model.parse_args([])
    explicit = dict(runtime_profile='reference', activation_checkpoint='none', jepa_resident_rows=0)
    inputs = train_model._RUNTIME_OPTIONS, _tiny(), JepaConfig()
    runtime = _runtime(args, explicit, *inputs, None)
    assert runtime['checkpoint'] and runtime['resident_rows'] == 0
    assert _runtime(args, {}, *inputs, {'runtime': runtime}) == runtime
