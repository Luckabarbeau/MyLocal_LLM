import fcntl
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from devtools.diagnostics.model_health import frozen, main, training
from devtools.diagnostics.model_snapshot import geometry, inspect, movement, probe
from devtools.diagnostics.model_lab import head_stats, spectrum
from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel


def test_log_restart_partial_tail_and_sidecars(tmp_path):
    path = tmp_path / 'model_D.csv'
    path.write_text('step,train_loss,lr,grad_norm,val_loss,steps_per_sec,supervised_tokens_step,supervised_tokens_total\n'
                    '1,3,.1,1,,1,10,10\n2,2,.1,1,,1,10,20\n3,9,.1,1,,1,10,30\n'
                    '3,1,.1,1,,1,10,30\n4,5,.1,4,3,.5,30,60\n5,nan,.1,1,,1,10,70\n6,')
    path.with_suffix('.sources.csv').write_text('step,scope,source,loss_nll_sum,supervised_token_weight\n'
                                               '3,interval,x,6,2\n4,interval,x,2,2\n4,cumulative,x,999,1\n')
    path.with_suffix('.gpu_memory.csv').write_text('step,phase,device_free_mib,cupy_live_mib,cupy_reserved_mib\n'
                                                  '3,ffn,40,10,20\n4,ffn,35,12,25\n')
    r = training(path, 2)
    assert r['windows'][1]['ce'] == 4
    assert r['windows'][1]['tokens_per_second'] == 40/3
    assert r['memory_samples'][0]['min_free_mib'] == 35
    assert r['sources'][0]['ce'] == 2
    assert r['validation'] == [{'step': 4, 'ce': 3}]
    assert any('duplicate' in x for x in r['flags']) and any('nonfinite' in x for x in r['flags'])


def test_vocabulary_degenerate_and_isotropic():
    assert geometry(np.zeros((4, 2)))['common_energy'] is None
    assert geometry(np.ones((4, 2)))['common_energy'] == pytest.approx(1)
    centered = geometry(np.vstack([np.eye(3), -np.eye(3)]))
    assert centered['common_energy'] == 0
    assert centered['centered_pr'] == pytest.approx(3)
    assert centered['effective_rank'] == pytest.approx(3)


def test_locked_root_and_previous(tmp_path):
    with (tmp_path/'model_D.supervise.lock').open('w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        for name in ('model_D', 'model_D.previous'):
            path = tmp_path/name
            path.mkdir()
            with pytest.raises(BlockingIOError), frozen(path):
                pass


@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU reference')
@pytest.mark.parametrize('family', ['B', 'D'])
def test_snapshot_and_probe(tmp_path, family, monkeypatch):
    monkeypatch.setenv('MINI_LLM_BACKEND', 'numpy')
    if family == 'D':
        base = ModelConfig.model_d()
        dual = replace(base.dual_resolution, block_size=2, local_window=4, long_local_window=8)
        cfg = replace(base, tokenizer_vocab_size=37, context_length=32, n_layers=2, d_model=24,
                      n_q_heads=6, n_kv_heads=6, d_head=4, d_ff=36, convolution_groups=3,
                      convolution_projection_dim=4, dense_ffn_chunk_tokens=5, dual_resolution=dual)
    else:
        base = ModelConfig.model_b()
        dual = replace(base.dual_resolution, block_size=4, local_window=4, long_local_window=8,
                       global_head_dim=64, max_blocks=8, global_query_chunk=4, sparse_retrieval_layers=(1,))
        cfg = replace(base, tokenizer_vocab_size=37, context_length=32, n_layers=2, d_model=256,
                      n_q_heads=4, n_kv_heads=4, d_head=64, d_ff=32, dual_resolution=dual)
    model = DecoderLanguageModel(cfg, rng_seed=13, dtype='float32')
    ids = np.arange(13)[None, :]
    logits, cache = model.forward(ids[:, :-1].copy())
    ce, loss = model.compute_loss(logits, ids[:, 1:].copy())
    model.backward(model.backward_loss(loss), cache)
    grads = {p.name: p.grad.copy() for p in model.parameters()}
    root = tmp_path/'snap'
    (root/'model_params').mkdir(parents=True)
    (root/'config.json').write_text(json.dumps(asdict(cfg)))
    (root/'training_state.json').write_text('{"step": 20}')
    (root/'tokenizer.json').write_text('{}')
    for p in model.parameters():
        np.save(root/'model_params'/f'{p.name}.npy', p.data)
    np.save(tmp_path/'ids.npy', ids)
    dest = tmp_path/'report'
    main(['--output', str(dest), 'snapshot', str(root), '--frozen', '--tokens', str(tmp_path/'ids.npy'),
          '--lens', '0', '11', '--gradients', '--baseline', str(root), '--details', '--spectra',
          '--ablate', '0.attention', '--ablate', '0.ffn', '--ablate', '0.attention+0.ffn',
          '--ablate', '0.attention.0', '--ablate', '0.conv' if family == 'D' else '0.attention.global.0'])
    r = json.loads((dest/'report.json').read_text())
    assert not r['flags'] and (dest/'index.html').exists()
    assert r['prediction']['ce'] == pytest.approx(float(ce))
    assert len(r['branches']) == (8 if family == 'D' else 4)
    assert all(x['relative_change'] in (0, None) for x in r['tensors'])
    for row in r['gradients']:
        assert row['rms'] == pytest.approx(np.mean(grads[row['name']].astype(float)**2)**.5, abs=1e-8)
    assert {'sparse', 'long_local', 'local'} <= {h['kind'] for h in r['heads']}
    assert any(h['kind'] == 'pooled' for h in r['heads']) == (family == 'B')
    assert len(r['feed_forward']) == (4 if family == 'D' else 2)
    assert bool(r['convolution']) == (family == 'D')
    assert any('stable_rank' in row for row in r['tensors'])
    assert r['reference_verified'] and all(row['restored'] for row in r['ablations'])
    assert len(r['lens']) == 2*(len(r['branches'])+1)
    for row, t in zip(r['lens'][-2:], (0, 11)):
        assert row['component'] == 'final_norm' and row['target_id'] == t+1
        z = logits[0, t].astype(float)
        assert row['top_id'] == z.argmax()
        assert row['target_rank'] == 1 + (z > z[t+1]).sum()
        assert row['ce_nats'] == pytest.approx(np.logaddexp.reduce(z)-z[t+1], abs=2e-6)
        assert abs(row['kl_final_to_lens_nats']) < 1e-10
    for bad in ((12,), (-1,), (1, 1), tuple(range(9))):
        with pytest.raises(ValueError, match='lens'):
            probe(model, ids, lens=bad)
    a, b, pair, head, extra = r['ablations']
    assert pair['interaction_ce'] == pytest.approx(pair['delta_ce'] - a['delta_ce'] - b['delta_ce'])
    assert head['top1_changed'] >= 0 and extra['component']
    assert len(r['instrumentation']) == 2*len(r['branches'])+1
    assert r['instrumentation'][0]['full_bytes'] == 12*cfg.d_model*4
    assert r['instrumentation'][-1]['identifier'] == 'final_norm.residual_in'
    assert r['features'][0]['participation_ratio'] == pytest.approx(1)
    identity = probe(model, ids, patch_ids=ids, patch_point='0.ffn', patch_position=2)['patching'][0]
    assert identity['delta_ce'] == 0 and identity['near_zero_gap'] and identity['restoration'] is None
    donor = ids.copy()
    donor[0, 2] = 17
    trial = probe(model, ids, patch_ids=donor, patch_point='0.ffn', patch_position=2)['patching'][0]
    assert trial['restored'] and trial['delta_ce'] != 0 and trial['target_id'] == 3
    with pytest.raises(ValueError, match='patch requires'):
        probe(model, ids, patch_ids=donor, patch_point='0.ffn', patch_position=12)
    direct = probe(model, ids, ablations=['0.ffn'])
    assert direct['prediction']['ce'] == pytest.approx(float(ce))
    assert direct['ablations'][0]['ce'] == pytest.approx(b['ce'])
    np.save(tmp_path/'donor.npy', donor)
    main(['--output', str(tmp_path/'original'), 'snapshot', str(root), '--frozen', '--manifest',
          '--tokens', str(tmp_path/'ids.npy'), '--circuit', '0.ffn', '--patch-source', str(tmp_path/'donor.npy'),
          '--patch-position', '2', '--patch-point', '0.ffn', '--lens', '0', '2'])
    original = tmp_path/'original/report.json'
    main(['--output', str(tmp_path/'replayed'), 'replay', str(original), '--frozen'])
    saved = json.loads(original.read_text())
    replay = json.loads((tmp_path/'replayed/report.json').read_text())
    for key in ('manifest', 'lens', 'features', 'circuit', 'patching'):
        assert saved[key] == replay[key]
    disruption, retained, muted = saved['circuit']
    assert disruption['ce'] == pytest.approx(b['ce'])
    assert retained['muted']+1 == muted['muted'] == len(r['branches'])
    assert saved['patching'] == [trial]
    with pytest.raises(ValueError, match='unknown or inactive'):
        probe(model, ids, ablations=['99.attention'])
    np.testing.assert_array_equal(model.forward(ids[:, :-1].copy(), return_cache=False), logits)
    with pytest.raises(ValueError):
        probe(model, np.array([[-1, 1]]))
    path = root/'model_params'/'embedding.W.npy'
    x = np.load(path)
    x[0, 0] = np.nan
    np.save(path, x)
    assert 'nonfinite' in inspect(root)['flags'][0]


def test_uniform_attention_and_inactive_rows():
    q = np.zeros((1, 3, 1), dtype=np.float32)
    v = np.array([[[1.], [2.], [3.]]])
    mask = np.array([[[False, False, False], [True, False, False], [True, True, False]]])
    dist = np.arange(3)[:, None] - np.arange(3)
    context = np.array([[[0.], [1.], [1.5]]])
    row = head_stats(q, q, v, context, mask, dist, 1.)
    assert row['active_queries'] == 2
    assert row['entropy'] == pytest.approx(np.log(2)/2)
    assert row['effective_keys'] == pytest.approx(1.5)
    assert row['mean_distance'] == pytest.approx(1.25)
    assert row['first_eligible_mass'] == .75
    with pytest.raises(ValueError, match='native context'):
        head_stats(q, q, v, context+1, mask, dist, 1.)


def test_spectrum_and_movement():
    assert spectrum(np.eye(3))['stable_rank'] == 3
    assert spectrum(np.ones((3, 4)))['spectral_pr'] == pytest.approx(1)
    assert spectrum(np.zeros((2, 4)))['stable_rank'] == 0
    d = movement(np.array([2., 3.]), np.array([1., 0.]))
    assert d['radial'] == 1 and d['orthogonal'] == 3


def test_constant_features():
    from devtools.diagnostics.lab_points import feature_spectrum
    row, = feature_spectrum([('constant', np.ones((1, 3, 4)))])
    assert row['pc1_fraction'] is None and row['participation_ratio'] is None
