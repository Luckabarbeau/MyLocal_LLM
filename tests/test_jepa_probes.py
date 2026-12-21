"""Tiny, in-memory native Model D probes; no checkpoint or dataset access."""
from dataclasses import replace
import json

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.data.jepa import Pair
from mini_llm.jepa import JepaConfig, backward_batch, pair_batch
from mini_llm.jepa_loss import LossConfig, semantic_loss
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model.semantic_head import SemanticHead, SemanticHeadConfig
from research.model_d.jepa_probes import gradient_report, isolation_report
from tests.test_model_d import _tiny

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU probe contracts')
EOS = 1
PAIRS = [Pair(10, (8, 9), (7, 8, 9), (32, 33), 'partial_compatibility'),
         Pair(20, tuple(range(3, 29)), tuple(range(4, 19)), tuple(range(6, 24)), 'incompatible')]


def _setup(*, iterations=2, context=96):
    model = DecoderLanguageModel(replace(_tiny(), n_layers=3, context_length=context), rng_seed=35)
    head = SemanticHead(SemanticHeadConfig(24, 8, 16, 8, iterations=iterations, update='residual',
                                           exclude_eos=False), rng_seed=36)
    cfg = JepaConfig(head.config, LossConfig(.3, .2, .04, variance_target=2.),
                     pairs_per_batch=2, jepa_cost_ratio=4., semantic_warmup_steps=100)
    return model, head, cfg


def _flat(params):
    return np.concatenate([p.grad.ravel() for p in params]).astype(np.float64)


def test_gradient_report_matches_native_branches_and_mixed_vjp():
    model, head, cfg = _setup()
    params = model.parameters() + head.parameters()
    before = [p.data.copy() for p in params]
    scale = .375
    report = gradient_report(model, head, cfg, PAIRS, EOS, scale=scale)
    json.dumps(report, allow_nan=False)
    for p, value in zip(params, before, strict=True):
        np.testing.assert_array_equal(p.data, value)
        assert not np.any(p.grad)
    batch = pair_batch(PAIRS, EOS, 96, include_eos=True)
    assert report['supervised_tokens'] == batch.tokens
    assert report['coverage']['layer_indices'] == dict(first=0, middle=1, last=2)
    groups = {'final_norm': model.final_norm.parameters(),
              **{f'blocks.{i}': block.parameters() for i, block in enumerate(model.blocks)}}
    assert report['coverage']['ce_capture_bytes'] == sum(p.grad.nbytes for g in groups.values() for p in g)
    groups.update({f'W_{k}': [op.W] for k, op in zip('QKVOP', (head.query, head.key, head.value,
                                                            head.out, head.proj), strict=True)})
    ce = backward_batch(model, batch, normalizer=batch.tokens, chunk=256)
    assert report['losses']['ce'] == pytest.approx(float(ce['ce']))
    reference = {k: _flat(g) for k, g in groups.items()}
    for p in params:
        p.zero_grad()
    mixed = backward_batch(model, batch, normalizer=batch.tokens, chunk=256, head=head,
                           loss=cfg.loss, semantic_scale=scale)
    assert report['losses']['semantic'] == pytest.approx(float(mixed['semantic_loss']))
    for key, group in groups.items():
        actual = report['groups'][key]
        c = reference[key]
        s = _flat(group) - c
        cn, sn = np.linalg.norm(c), np.linalg.norm(s)
        assert actual['ce_norm'] == pytest.approx(cn)
        assert sn > 0
        assert actual['semantic']['norm'] == pytest.approx(sn, rel=2e-5)
        if cn:
            assert actual['semantic']['ratio_to_ce'] == pytest.approx(sn / cn, rel=2e-5)
            assert actual['semantic']['cosine_with_ce'] == pytest.approx(c @ s / (cn * sn), abs=2e-5)
        else:
            assert key.startswith('W_')
            assert actual['semantic']['ratio_to_ce'] is actual['semantic']['cosine_with_ce'] is None

    # Independent weighted term checks at the projection, final norm and blocks.
    for term in ('alignment', 'variance', 'covariance'):
        for p in params:
            p.zero_grad()
        h, tape = model.forward_body(batch.inputs)
        z, cache, _ = head.forward(h, np.arange(h.shape[1]) <= batch.mask.sum(1)[:, None])
        loss = LossConfig(**{k + '_weight': float(k == term) for k in ('alignment', 'variance', 'covariance')},
                          variance_target=cfg.loss.variance_target)
        dz, _ = semantic_loss(z, loss)
        model.backward_body(head.backward(dz, cache), tape)
        assert report['losses'][term] == pytest.approx(float(mixed['weighted_' + term]))
        for key, group in groups.items():
            expected = scale * getattr(cfg.loss, term + '_weight') * np.linalg.norm(_flat(group))
            assert report['groups'][key][term]['norm'] == pytest.approx(expected, rel=2e-5, abs=1e-9)


def test_zero_scale_and_no_attention_projections():
    model, head, cfg = _setup(iterations=0)
    report = gradient_report(model, head, cfg, PAIRS, EOS, scale=0.)
    json.dumps(report, allow_nan=False)
    assert report['coverage']['missing_projections'] == ['W_K', 'W_O', 'W_Q', 'W_V']
    assert report['groups']['W_P']['semantic']['norm'] == 0
    assert report['groups']['final_norm']['semantic'] == dict(norm=0., ratio_to_ce=0., cosine_with_ce=None)
    with pytest.raises(ValueError, match='scale'):
        gradient_report(model, head, cfg, PAIRS, EOS, scale=float('nan'))


def test_isolation_layout_and_real_negative(monkeypatch):
    model, head, cfg = _setup()
    forward = model.forward_body
    prefixes = []

    def record(ids, **kwargs):
        if 'dual_resolution_metadata' in kwargs:
            docs = kwargs['dual_resolution_metadata']['document_ids'][0]
            target = np.flatnonzero(docs == 0)
            np.testing.assert_array_equal(ids[0, target], PAIRS[1].a + (EOS,))
            np.testing.assert_array_equal(kwargs['position_ids'][0, target], np.arange(len(target)))
            assert target[0] % 16 == 0
            prefixes.append(tuple(ids[0, docs == 1]))
        return forward(ids, **kwargs)

    monkeypatch.setattr(model, 'forward_body', record)
    report = isolation_report(model, head, cfg, PAIRS, EOS)
    json.dumps(report, allow_nan=False)
    assert PAIRS[1].negative + (EOS,) in prefixes and PAIRS[0].negative + (EOS,) not in prefixes
    assert not report['skipped']
    coverage = report['coverage']
    assert coverage['pair_index'] == 20 and coverage['packed_starts'] == [16, 32]
    assert coverage['max_internal_conv_lag'] == 15
    assert coverage['sparse_key_counts'] == {'4': 2, '9': 2, '15': 1}
    cases = report['cases']
    assert set(cases) == {'partner', 'unrelated', 'incompatible', 'modified_neighbour', 'shifted_partner',
                          'pad', 'changed_pad', 'shifted_pad', 'after_intervening'}
    assert cases['partner']['conv_neighbour_in_range']
    assert cases['partner']['neighbour_sparse_phases'] == [4, 9, 15]
    for case in cases.values():
        assert case['errors']['hidden_max_abs'] < 1e-5
        assert case['errors']['embedding_max_abs'] < 1e-5
    for name in ('modified_neighbour', 'changed_pad'):
        assert cases[name]['change_errors']['hidden_max_abs'] == 0
        assert cases[name]['change_errors']['embedding_max_abs'] == 0


def test_isolation_reports_missing_coverage_and_detects_leak(monkeypatch):
    model, head, cfg = _setup(context=32)
    pairs = [PAIRS[0], Pair(11, (4, 6), (5, 7))]
    forward = model.forward_body

    def leak(ids, **kwargs):
        h = forward(ids, **kwargs)
        if 'dual_resolution_metadata' in kwargs:
            h[0, 16, 0] += 1.
        return h

    monkeypatch.setattr(model, 'forward_body', leak)
    report = isolation_report(model, head, cfg, pairs, EOS)
    assert 'incompatible' in report['skipped'] and 'incompatible' not in report['cases']
    assert 'shifted_partner' in report['skipped']
    assert not any(report['coverage']['sparse_key_counts'].values())
    errors = report['cases']['partner']['errors']
    assert errors['boundary_max_abs'] == pytest.approx(1., abs=1e-5)
    assert errors['embedding_max_abs'] > 0
    assert errors['phase_max_abs'] == {}
