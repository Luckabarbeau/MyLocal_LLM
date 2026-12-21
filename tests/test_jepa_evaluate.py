"""Contracts for the offline study. Only tiny, private NumPy snapshots."""
from dataclasses import asdict, replace
import hashlib
import json

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.checkpoint.jepa import save_paired
from mini_llm.data.jepa import Pair, _digest
from mini_llm.jepa import pair_batch, train_step
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model.semantic_head import SemanticHead
from mini_llm.optim.adamw import AdamW
from research.model_d import jepa_evaluate as evaluator
from research.model_d.jepa_metrics import analyze, discrimination, mismatch, population, retrieval
from tests.test_jepa_data import campaign
from tests.test_model_d import _tiny
from tests.test_model_d_jepa import CFG

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='offline reference')


def rows(n):
    return [dict(index=i, a=[4, 5] * (1+i % 3), b=[6, 7, 5], negative=[4, 6],
                 classification='incompatible', mutation='swap', family='test', section='test',
                 names=['x'], facts=1, depth=2, grounding=str(i)) for i in range(n)]


def test_transfer_access_groups_and_labels():
    from research.model_d.jepa_fact_access import examples, probe
    from types import SimpleNamespace
    data = rows(2)
    data[0].update(family='inventory_gap', a='A sent 18 items. After the transfer, B had 56 more.',
                   b='Before the transfer, B had 20 more. B received 18 items.')
    a, b, labels, _ = examples(data, SimpleNamespace(decode=str))
    assert (a.tolist(), b.tolist(), labels.tolist()) == ([2], [0], [18])
    data[0]['a'] = 'A sent 17 items.'
    with pytest.raises(ValueError, match='unverified'):
        examples(data, SimpleNamespace(decode=str))
    labels = np.tile(np.arange(4), 20)
    x = np.eye(4)[labels]
    result = probe(x, x, labels, np.arange(80))
    assert result['correct'] == 80 > result['majority_correct']
    # A per-grounding lookup cannot generalize to entirely held-out groups.
    ids = np.repeat(np.arange(20), 2)
    x = np.eye(20)[ids]
    assert probe(x, x, ids, ids)['correct'] == 0


def test_geometry_and_directional_shortcut():
    rng = np.random.default_rng(6083)
    a, b, c = rng.standard_normal((3, 64, 8))
    z = np.vstack((a, .5*a + np.sqrt(.75)*b, c))
    arrays = {}
    base = analyze(z, rows(64), arrays)
    shifted = analyze(z + 100, rows(64), {})
    assert base['raw']['separation'] > .3
    assert shifted['raw']['positive']['mean'] > .999 and shifted['raw']['unrelated']['mean'] > .999
    assert shifted['centered']['separation'] == pytest.approx(base['centered']['separation'])
    cov = np.cov(z[:128].T)
    np.testing.assert_allclose(arrays['pooled_covariance'], cov)
    np.testing.assert_allclose(arrays['pooled_std'], z[:128].std(axis=0, ddof=1))
    np.testing.assert_allclose(arrays['pooled_correlation'], np.corrcoef(z[:128].T), atol=1e-11)
    q = np.linalg.qr(rng.standard_normal((8, 8)))[0]
    rotated = {}
    population(z[:128] @ q, rotated, 'x')
    np.testing.assert_allclose(rotated['x_eigenvalues'], arrays['pooled_eigenvalues'], atol=1e-12)
    for c in (.01, .1, .25, .5, 1., 2., 4.):
        scaled = population(c*z[:128], {}, 'z')
        ref = base['populations']['pooled']
        assert scaled['covariance'] == pytest.approx(c**4 * ref['covariance'], rel=1e-12, abs=1e-20)
        assert scaled['normalized_covariance'] == pytest.approx(
            scaled['covariance'] / (c**4 * ref['mean_variance']**2 + 1e-12))
    rank_one = population(a[:, :1] @ a[:1], {}, 'z')
    assert rank_one['effective_rank'] == pytest.approx(1.)
    assert rank_one['participation_ratio'] == pytest.approx(1.)
    assert set(rank_one['dimensions'].values()) == {1}


def test_full_bank_geometry_and_subsets():
    bank = rows(6)
    bank[1]['grounding'] = '0'
    for r in bank[3:]:
        r['family'] = 'second'
    bank[0]['mutation'] = 'remove_fact'
    bank[1]['mutation'] = 'constraint_removal'
    bank[2]['negative'] = [5, 7, 6]
    bank[3]['negative'] = [4, 5, 6]
    bank[4]['negative'] = [6, 7, 5, 5]
    z = np.random.default_rng(31).normal(size=(18, 4))
    z[0] = 0
    result = analyze(z, bank, {})
    g = result['geometry']
    x = z[:12]
    norms = np.linalg.norm(x, axis=1)
    v = x / np.where(norms, norms, 1)[:, None]
    q = v.T @ v / len(v)
    np.testing.assert_allclose(g['directional']['eigenvalues'], np.linalg.eigvalsh(q)[::-1])
    assert g['directional']['inverse_trace_square'] == pytest.approx(1/np.trace(q @ q))
    cov = np.cov(v.T)
    np.testing.assert_allclose(g['centered_normalized_covariance']['eigenvalues'], np.linalg.eigvalsh(cov)[::-1])
    assert g['centered_normalized_covariance']['top_energy_fraction'] == pytest.approx(np.linalg.eigvalsh(cov)[-1]/np.trace(cov))
    assert g['common_energy'] == pytest.approx(np.sum(x.mean(0)**2)/np.mean(norms**2))
    assert g['concentration'] == pytest.approx(np.linalg.norm(v.mean(0)))
    assert g['norm']['rms'] == pytest.approx(np.sqrt(np.mean(norms**2)))
    for mode, vectors in [('raw', v), ('centered', x-x.mean(0))]:
        if mode == 'centered':
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        d = result[mode]
        for label, same in [('within_family', True), ('across_family', False)]:
            scores = [vectors[i] @ vectors[6+j] for i, a in enumerate(bank) for j, b in enumerate(bank)
                      if a['grounding'] != b['grounding'] and (a['family'] == b['family']) == same]
            assert d['bank_unrelated'][label] == pytest.approx(dict(n=len(scores), mean=np.mean(scores), std=np.std(scores)))
        assert d['within_family_retrieval']['test']['queries'] == 3
        assert {k: s['margin']['n'] for k, s in d['negative_subsets'].items()} == dict(
            excluding_removals=4, matched_length=2, matched_vocabulary=2, matched_both=1)


@pytest.mark.parametrize('legacy', [True, False])
def test_arrays_only(tmp_path, monkeypatch, legacy):
    bank = rows(32)
    bank[-1].update(negative=None, classification=None, mutation=None)
    file = tmp_path / 'bank.json'
    file.write_text(json.dumps(dict(version=1, records_sha256=_digest(bank), rows=bank)))
    projected = np.random.default_rng(42).normal(size=(2, 95, 3))
    archive = tmp_path / 'arrays.npz'
    extra = {} if legacy else dict(backbone=projected[0])
    np.savez(archive, indices=np.arange(32), negative_indices=np.arange(31), states=projected[:, :64],
             projected=projected, embeddings=projected[-1], **extra)
    before = archive.read_bytes()
    monkeypatch.setattr(evaluator, 'load_snapshot', lambda *args: pytest.fail('loaded model'))
    output = tmp_path / 'analysis'
    args = ['--arrays', str(archive), '--bank', str(file), '--output', str(output)]
    evaluator.main(args)
    assert archive.read_bytes() == before
    report = json.loads((output / 'report.json').read_text())
    assert report['backbone']['missing_negative_states'] is legacy
    assert report['backbone']['raw']['negative']['n'] == (0 if legacy else 31)
    assert len(report['iterations']) == 2
    for item in report['iterations']:
        assert item['geometry']['directional']['inverse_trace_square'] > 0
        for mode in ('raw', 'centered'):
            assert item[mode]['retrieval']['hard']['32']['injected'] == 31
    with pytest.raises(SystemExit):
        evaluator.main(args)
    with pytest.raises(ValueError, match='order'):
        evaluator.saved_report(archive, dict(rows=bank[::-1]))


def test_encode_backbone_includes_negatives(monkeypatch):
    from types import SimpleNamespace
    model = SimpleNamespace(config=SimpleNamespace(context_length=16),
                            forward_body=lambda ids, **kw: ids[..., None],
                            chunked_lm_head_loss_forward=lambda *args, **kw: (0., None))
    head = SimpleNamespace(config=SimpleNamespace(iterations=0, pooling='last', state_dim=1,
                                                 embedding_dim=1, exclude_eos=True))
    def fake_readouts(head, h, mask):
        s = h[np.arange(len(h)), mask.sum(1)-1][None]
        return s, s, []
    monkeypatch.setattr(evaluator, 'readouts', fake_readouts)
    views = [[3], [4, 7], [5], [6, 7], [3, 4, 5], [8]]
    arrays = {}
    evaluator.encode(model, head, views, 2, 1, 3, arrays)
    np.testing.assert_allclose(arrays['backbone'][:, 0], [np.mean(v) for v in views])
    assert arrays['states'].shape == (1, 4, 1)


def test_ties_hard_distractors_and_multiple_answers():
    bank = rows(32)
    eye = np.eye(32)
    z = np.vstack((eye, eye, -eye))
    perfect = discrimination(z, bank)
    assert perfect['accuracy'] == perfect['retrieval']['hard']['32']['recall@1'] == 1
    z[32] = -eye[0]
    z[64] = eye[0]
    assert discrimination(z, bank)['accuracy'] == 31/32
    flat = analyze(np.ones_like(z), bank, {})
    assert flat['populations']['pooled']['effective_rank'] == 0
    for mode in ('raw', 'centered'):
        assert flat[mode]['ties'] == 32 and flat[mode]['accuracy'] == 0
        assert flat[mode]['retrieval']['hard']['32']['mrr'] == 1/32
    keys = np.arange(32) // 2
    assert (keys[mismatch(keys)] != keys).all()
    result = retrieval(eye, eye[np.arange(32) ^ 1], keys, np.arange(32), 32)
    assert result['recall@1'] == 1


@pytest.mark.parametrize('iterations,update,probes', [(0, 'replacement', False), (3, 'replacement', True),
                                                      (3, 'residual', True)])
def test_saved_snapshot_end_to_end(campaign, iterations, update, probes):
    path = campaign / 'model_D'
    path.mkdir()
    token = (campaign / 'tokenizer.json').read_bytes()
    digest = hashlib.sha256(token).hexdigest()
    (path / 'tokenizer.json').write_bytes(token)
    arch = replace(_tiny(), tokenizer_vocab_size=8, context_length=96, dtype='float32')
    (path / 'config.json').write_text(json.dumps(asdict(arch)))
    cfg = replace(CFG, semantic_head=replace(CFG.semantic_head, iterations=iterations, update=update,
                                            exclude_eos=not probes))
    model, head = DecoderLanguageModel(arch, rng_seed=22), SemanticHead(cfg.semantic_head)
    opt, aux = AdamW(model.parameters()), AdamW(head.parameters())
    bank = rows(4)
    batch = pair_batch([Pair(40, (5, 4, 6), (4, 5)), Pair(41, (7,), (6, 5, 5))], 1, 96,
                       include_eos=not cfg.semantic_head.exclude_eos)
    train_step(model, head, opt, aux, [batch], cfg, lr=1e-4)
    cursor = dict(campaign='test', seed=42)
    info = dict(enabled=True, config=asdict(cfg), steps=1, processed_pairs=2, train_cursor=cursor,
                supervised_tokens_a=batch.tokens_a, supervised_tokens_b=batch.tokens_b)
    save_paired(path, model, opt, aux, dict(step=1, jepa=info, data_provenance=dict(tokenizer_sha256=digest)))
    metadata = dict(version=1, records_sha256=_digest(bank), rows=bank, tokenizer_sha256=digest,
                    screened=dict(**cursor, pairs=2))
    file = campaign / 'bank.json'
    file.write_text(json.dumps(metadata))
    output = campaign / 'analysis'
    args = ['--snapshot', str(path), '--bank', str(file), '--output', str(output)]
    with pytest.raises(SystemExit):
        evaluator.main(args)
    assert not output.exists()

    def contents():
        return {p: p.read_bytes() for p in path.rglob('*') if p.is_file()}

    before = contents()
    evaluator.main(args + ['--confirm-inactive', '--batch-size', '3'] + (['--probes'] if probes else []))
    assert contents() == before
    report = json.loads((output / '000/report.json').read_text())
    assert report['screened_prefix_covers_checkpoint'] and report['phase_step'] == 1
    assert len(report['iterations']) == iterations + 1
    if probes:
        assert report['gradients']['scale'] == .5
        assert 'incompatible' in report['isolation']['cases']
        assert max(v['errors']['embedding_max_abs'] for v in report['isolation']['cases'].values()) < 1e-5
    total = count = 0
    with np.load(output / '000/arrays.npz') as arrays:
        for i, side in enumerate(('a', 'b', 'negative')):
            for j, r in enumerate(bank):
                v = r[side]
                ids = np.array([v + ([] if cfg.semantic_head.exclude_eos else [1])], np.int32)
                h = model.forward_body(ids, return_cache=False)
                z = head.forward(h, np.ones_like(ids, bool))[0][0]
                np.testing.assert_allclose(arrays['embeddings'][4*i+j], z, atol=4e-6, rtol=2e-5)
                if i < 2:
                    logits = h[0, :len(v)].astype(np.float64) @ model.output_proj.W.data
                    total += (np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(v)), v[1:] + [1]]).sum()
                    count += len(v)
    assert report['supervised_tokens'] == count and report['ce'] == pytest.approx(total/count, rel=1e-6)
    metadata['rows'][0]['a'][0] = 6
    file.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='identity'):
        evaluator.bank_data(file)
