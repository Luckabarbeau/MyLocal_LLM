"""Run the paired owner and a real subprocess over tiny CPU fixtures."""
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import train_model
from apps.training.jepa_output import sampling
from mini_llm.backend import BACKEND_NAME
from mini_llm.checkpoint import load_checkpoint
from mini_llm.data.jepa import Pair
from mini_llm.jepa import pair_batch, train_step
from mini_llm.jepa_peer import paired_peer, peer_config
from tests.test_jepa_data import campaign, publish
from tests.test_model_d import _tiny
from tests.test_model_d_jepa import CFG, DIRECTIONAL, PAIRS, setup


pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='two-process CPU reference')


def profile(root):
    path = root / 'peer.json'
    path.write_text(json.dumps(dict(python=sys.executable, backend='numpy', work_dir=str(root),
                                    log_file=str(root / 'peer.log'), jepa_microbatches=1, timeout_s=30)))
    return path


@pytest.mark.parametrize('directional', [False, True])
def test_peer_matches_global_ce_and_pair_mean(tmp_path, directional):
    path = profile(tmp_path)
    with pytest.raises(ValueError, match='acknowledge'):
        peer_config(path, None, False)
    settings = peer_config(path, None, True)
    with pytest.raises(ValueError, match='same heterogeneous'):
        peer_config(None, {'peer': settings}, False)
    serial, parallel = setup(), setup()
    short = [Pair(71, (7,), (5, 3)), Pair(72, (3, 8), (9, 6, 5))]
    # With stride 16, lengths 26/2/12/31 fit three 32-row bins rather than 4x31.
    long = [replace(PAIRS[0], b=PAIRS[0].b[:12]), PAIRS[1]]
    batches = [pair_batch(short, 1, 32), pair_batch(long, 1, 32, pack_width=32)]
    assert batches[0].tokens != batches[1].tokens and batches[1].packed is not None
    loss = replace(CFG.loss, **DIRECTIONAL) if directional else CFG.loss
    cfg = replace(CFG, jepa_cost_ratio=2.5, loss=loss)
    with paired_peer(settings, *parallel[:2], cfg) as peer:
        for replay in (True, False):
            options = dict(lr=1e-4, chunk=11, diagnostics=True, checkpoint=replay)
            expected = train_step(*serial, batches, cfg, **options)
            actual = train_step(*parallel, batches, cfg, peer=peer, **options)
            assert actual == pytest.approx(expected, rel=2e-5, abs=2e-6)
            assert peer.tokens == batches[-1].tokens
            for left, right in zip(serial[2:], parallel[2:]):
                assert left.step_index == right.step_index
                for a, b in zip(left.parameters, right.parameters, strict=True):
                    np.testing.assert_allclose(a.grad, b.grad, rtol=2e-5, atol=1e-6)
                for key in ('master_weights', 'm', 'v'):
                    for a, b in zip(getattr(left, key), getattr(right, key), strict=True):
                        np.testing.assert_allclose(a, b, rtol=2e-5, atol=1e-6)
            batches.reverse()
    assert not list(tmp_path.glob('jepa-*'))


def test_checked_in_cuda_peer_profile(monkeypatch):
    from apps.training import jepa
    from mini_llm import jepa_peer
    from mini_llm.config import ModelConfig
    from mini_llm.jepa import JepaConfig
    path = Path(__file__).resolve().parents[1] / 'ops/training/heterogeneous/configs/model_d_5070ti_peer_jepa.json'
    config = json.loads(path.read_text())
    profile = json.loads(path.with_name('model_d_5070ti_peer_dclm_4k.json').read_text())
    assert config['env']['CUDA_VISIBLE_DEVICES'] == profile['env']['CUDA_VISIBLE_DEVICES']
    monkeypatch.setattr(os, 'environ', {'CUDA_VISIBLE_DEVICES': config['owner_cuda_uuid']})
    runtime = SimpleNamespace(is_hip=False, getDevice=lambda: 0, memGetInfo=lambda: (14500*2**20, 16*2**30),
                              getDeviceProperties=lambda _: {'name': b'NVIDIA GeForce RTX 5080'})
    for module in (jepa_peer, jepa):
        monkeypatch.setattr(module, 'BACKEND_NAME', 'cupy')
        monkeypatch.setattr(module, 'xp', SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    settings = peer_config(path, None, True)
    assert settings['jepa_microbatches'] == 32
    args = train_model.parse_args(['--precision', 'bf16-mixed', '--grad-accum-steps', '32'])
    selected = jepa._runtime(args, {}, train_model._RUNTIME_OPTIONS, ModelConfig.model_d(),
                             JepaConfig(), None, settings['jepa_runtime'])
    assert selected['profile'] == 'consumer-gpu' and selected['pack_width'] == 256
    assert selected['checkpoint'] and selected['resident_rows'] == 4096
    assert args.lm_head_chunk == 1024 and selected['environment']['MINI_LLM_OPTIMIZER_OFFLOAD'] == 'full'
    assert selected['environment']['MINI_LLM_ORDERED_PARAMETER_REDUCTIONS'] == '1'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config['env']['CUDA_VISIBLE_DEVICES'])
    with pytest.raises(ValueError, match='distinct owner'):
        peer_config(path, None, True)


def test_sampling_progress(capsys):
    for draw in range(1, 182):
        sampling(12849, 'Owner', draw, 181, 32)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    for line, draw in zip(lines, (64, 128, 181)):
        assert line.startswith(f'Owner sampling step=12849 draw={draw}/181 pairs=')


@pytest.mark.parametrize('mode', ['cosine', 'centered_cosine'])
@pytest.mark.parametrize('directional', [False, True])
def test_paired_cli_output_and_exact_peer_resume(campaign, monkeypatch, capsys, mode, directional):
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    def vary(i, positive, row):
        positive['ids_b'] = [4, 5] * (1+i)
    publish(campaign, change=vary)
    publish(campaign, first=106)
    model = replace(_tiny(), tokenizer_vocab_size=8)
    monkeypatch.setattr('apps.training.jepa.ModelConfig.model_d', lambda: model)
    peer = profile(campaign)
    cfg = campaign / 'jepa.json'
    cfg.write_text(json.dumps(dict(enabled=True, dataset='.', pairs_per_batch=2,
                                   loss=DIRECTIONAL if directional else {},
                                   semantic_head=dict(state_dim=24, embedding_dim=8, value_dim=16, query_key_dim=8))))
    run = campaign / 'continuous/model_D'
    restart = campaign / 'restart/model_D'

    def invoke(out, *args):
        argv = ['train_model.py', '--tokenizer-path', campaign/'tokenizer.json', '--jepa-config', cfg,
                '--checkpoint-dir', out, '--heterogeneous-peer-config', peer, *args]
        monkeypatch.setattr(sys, 'argv', list(map(str, argv)))
        train_model.main()
        return capsys.readouterr().out

    text = invoke(run, '--model', 'model-d', '--precision', 'float32', '--total-steps', 5,
                  '--grad-accum-steps', 1, '--warmup-steps', 1, '--max-run-steps', 2,
                  '--save-interval', 1, '--val-interval', 1, '--acknowledge-heterogeneous-fork',
                  '--jepa-cost-ratio', .75, '--jepa-alignment', mode)
    for field in ('Owner sampling step=1 draw=1/1', 'Peer sampling step=1 draw=1/1',
                  'HETEROGENEOUS step=1 owner_microbatches=1 peer_microbatches=1', 'peer_drain_s=',
                  'Step 1/5: loss=', 'supervised_tok/s=', 'JEPA: CE=', 'positive_cosine=',
                  'JEPA losses (raw / weighted): alignment=', 'pairs_total=8', 'physical_fill=',
                  'jepa_cost_ratio=0.75', 'Final RMSNorm gradients:', 'Validation step=2 JEPA:'):
        assert field in text
    assert 'covariance_spectrum' not in text
    assert 'common_energy=' in text and 'Centered: positive=' in text
    if mode == 'centered_cosine':
        with pytest.raises(ValueError, match='cannot change JEPA alignment'):
            invoke(run, '--resume-from', run, '--jepa-alignment', 'cosine', '--max-run-steps', 1)
    raw = invoke(restart, '--resume-from', run.with_name('model_D.previous'), '--max-run-steps', 1,
                 '--jepa-log-format', 'json')
    assert 'Owner sampling' not in raw
    metrics = [json.loads(line) for line in raw.splitlines() if line.startswith('{')][-1]
    assert metrics['step'] == 2 and metrics['pairs_total'] == 8 and metrics['peer_pairs'] == 2
    assert metrics['tokens_a'] + metrics['tokens_b'] == metrics['supervised_tokens']
    assert metrics['jepa_cost_ratio'] == metrics['jepa_effective_scale'] == .75
    assert 'covariance_spectrum' in metrics['evaluation']
    for folder, steps in [(run.parent, ['1', '2']), (restart.parent, ['2'])]:
        with (folder / 'model_D.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert [r['step'] for r in rows] == steps
        row = rows[-1]
        assert float(row['ce']) == metrics['ce'] and int(row['peer_pairs']) == 2
        assert row['alignment_mode'] == metrics['alignment_mode'] == mode
        assert float(row['alignment_cosine']) == 1 - metrics['alignment']
        assert float(row['semantic_to_ce_grad']) == metrics['semantic_final_norm_grad'] / metrics['ce_final_norm_grad']
        assert float(row['val_common_energy']) == metrics['evaluation']['common_energy']
        assert float(row['val_ce']) == metrics['evaluation']['ce']
        assert float(row['val_cosine_gap']) == float(row['val_positive_cosine']) - float(row['val_unrelated_cosine'])
        assert json.loads(row['evaluation_json']) == metrics['evaluation']
    left, right = load_checkpoint(run), load_checkpoint(restart)
    assert left[2] == right[2]
    assert left[2]['jepa']['peer'] == json.loads(peer.read_text())
    if directional:
        saved = left[2]['jepa']['config']['loss']
        assert {key: saved[key] for key in DIRECTIONAL} == DIRECTIONAL
        for term in ('directional_first', 'directional_second'):
            assert metrics['weighted_' + term] == pytest.approx(.75 * saved[term + '_weight'] * metrics[term])
    assert left[2]['supervised_tokens_total'] == metrics['supervised_total']
    for group in (None, 'master_weights', 'm', 'v'):
        a, b = [data[1][group] if group else data[0] for data in (left, right)]
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    archive = Path('optimizer_state/auxiliary.npz')
    with np.load(run/archive) as a, np.load(restart/archive) as b:
        assert a.files == b.files
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
