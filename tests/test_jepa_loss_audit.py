import os

import numpy as np
import pytest

if os.environ.get('MINI_LLM_BACKEND', 'numpy').lower() != 'numpy':
    pytest.skip('NumPy-only JEPA audit', allow_module_level=True)

from research.model_d import jepa_loss_audit as audit


@pytest.mark.parametrize('config', [*audit.ISOLATED.values(), audit.DEFAULT,
                                    audit.LossConfig(.37, .23, .019, 1.2, .002)])
def test_fp64_vjp_and_production(config):
    z = np.random.default_rng(audit.SEED + 1).standard_normal((12, 5))
    check = audit.differences(z, config, .7, 1e-5)
    assert check['fp64']['max_abs'] < 1e-9, check
    assert check['production']['relative_l2'] < 2e-6, check
    for key, z in audit.examples().items():
        expected, metrics = audit.reference(z, config, .7)
        actual, values = audit.semantic_loss(z, config, scale=.7)
        assert actual.dtype == np.float32 and expected.dtype == np.float64
        assert values.keys() == metrics.keys()
        for name, value in values.items():
            assert float(value) == pytest.approx(metrics[name], rel=3e-6, abs=2e-7), (key, name)
        # Absolute floor for cancellation at identical positives, relative norm
        # for the large alignment VJP when row norms are below the stabilizer.
        assert np.linalg.norm(actual - expected) <= 2e-7 + 3e-6 * np.linalg.norm(expected), key


def test_scale_and_weighting():
    z = audit.examples()['gaussian']
    cfg = audit.LossConfig(.3, .07, .021)
    parts = [audit.semantic_loss(z, c)[0].astype(np.float64) for c in audit.ISOLATED.values()]
    weights = [getattr(cfg, k + '_weight') for k in audit.TERMS]
    _, raw = audit.reference(z)
    for scale in (0., .125, 1., 2.):
        dz, metrics = audit.semantic_loss(z, cfg, scale=scale)
        expected = sum(w * g for w, g in zip(weights, parts)) * scale
        np.testing.assert_allclose(dz, expected, rtol=2e-6, atol=2e-8)
        total = 0.
        for name, weight in zip(audit.TERMS, weights):
            assert metrics[name] == pytest.approx(raw[name], rel=2e-6)
            term = raw[name] * weight * scale
            assert metrics['weighted_' + name] == pytest.approx(term, rel=2e-6)
            total += term
        assert metrics['semantic_loss'] == pytest.approx(total, rel=2e-6)


def test_embedding_scale_and_rotation():
    cases = audit.examples()
    z = cases['gaussian']
    cfg = audit.ISOLATED['covariance']
    grad, base = audit.semantic_loss(z, cfg)
    for c in audit.SCALES:
        dz, values = audit.semantic_loss(z * c, cfg)
        assert values['alignment'] == pytest.approx(base['alignment'], abs=2e-7)
        assert values['covariance'] == pytest.approx(c**4 * base['covariance'], rel=2e-6)
        np.testing.assert_allclose(dz, c**3 * grad, rtol=3e-6, atol=c**3 * 1e-7)
    before, after = [audit.reference(cases[k])[1] for k in ('highly_correlated', 'rotated')]
    assert before['alignment'] == pytest.approx(after['alignment'], abs=1e-14)
    for name in ('variance', 'covariance'):
        assert not np.isclose(before[name], after[name])


def test_variance_collapse():
    for row in audit.collapse():
        norm = row['gradient']['norm']
        if not row['amplitude']:
            assert row['production']['variance'] == pytest.approx(.99)
            assert norm == row['gradient']['reference_norm'] == 0
        else:
            assert row['gradient']['reference_norm'] > 0
            if row['rounded_input_reference_norm'] == 0:
                assert norm == 0
            else:
                assert norm == pytest.approx(row['rounded_input_reference_norm'], rel=2e-6, abs=1e-15)
                assert row['gradient_dot_perturbation'] < 0


@pytest.mark.parametrize('n,d', [(4, 23), (9, 9), (19, 5)])
def test_noise_statistic_matches_dense(n, d):
    z = np.random.default_rng(8).standard_normal((2 * n, d))
    values = np.mean([audit.gaussian_view(v.copy()) for v in np.split(z, 2)], axis=0)
    _, ref = audit.reference(z)
    np.testing.assert_allclose(values, [ref['variance'], ref['covariance']], rtol=1e-12, atol=1e-14)


def test_accumulation_is_not_pooled():
    rng = np.random.default_rng(2)
    z = rng.standard_normal((32, 12))
    result = audit.accumulation(z, 4)
    cfg = audit.ISOLATED['covariance']
    views = z.reshape(2, 16, 12)
    parts = [audit.reference(batch.reshape(-1, 12), cfg, .25)
             for batch in np.split(views, 4, axis=1)]
    expected = np.concatenate([g.reshape(2, 4, 12) for g, _ in parts], axis=1)
    assert result['local'] == pytest.approx(sum(m['semantic_loss'] for _, m in parts), rel=2e-6)
    assert result['local_gradient_norm'] == pytest.approx(np.linalg.norm(expected), rel=2e-6)
    assert result['pooled'] == pytest.approx(audit.reference(z, cfg)[1]['covariance'], rel=2e-6)
    assert result['gradient_cosine'] < .95
    row = audit.noise_cell(128, 512, trials=6)
    assert row['covariance'] == pytest.approx(511 / 127, rel=.05)
    assert row['local_covariance'] == pytest.approx(511 / 31, rel=.05)
    assert row['local_to_global'] == pytest.approx(127 / 31, rel=.05)
    assert row['covariance_se'] == pytest.approx(row['covariance_sd'] / np.sqrt(6))
