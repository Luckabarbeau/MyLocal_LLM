import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.data.jepa import Pair
from mini_llm.jepa_loss import LossConfig, embedding_metrics, semantic_loss

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='NumPy reference')


@pytest.mark.parametrize('mode', ['cosine', 'centered_cosine'])
@pytest.mark.parametrize('weights', [(1, 0, 0), (0, 1, 0), (0, 0, 1), (.1, .1, .1)])
@pytest.mark.parametrize('ids', [None, [0, 0, 2, 3], [1]*4])
def test_directional_reference(mode, weights, ids):
    from research.model_d.jepa_directional_study import reference as oracle
    cfg = LossConfig(alignment=mode, regularization='directional_moments', alignment_weight=weights[0],
                     directional_first_weight=weights[1], directional_second_weight=weights[2])
    z = np.random.default_rng(45).normal(size=(8, 7))
    grad, metrics = semantic_loss(z, cfg, scale=.37, equivalence_ids=ids)
    expected, logs = oracle(z, cfg, .37, ids)
    assert logs.pop('comparison_count') == (48 if ids is None else 40 if ids[0] == 0 else 0)
    for key, value in logs.items():
        assert metrics[key] == pytest.approx(value, abs=3e-7)
    assert 'covariance' not in metrics and grad.dtype == np.float32
    np.testing.assert_allclose(grad, expected, atol=3e-8, rtol=3e-5)
    for index in np.ndindex(z.shape):
        delta = np.zeros_like(z)
        delta[index] = 1e-5
        plus, minus = [oracle(x, cfg, .37, ids)[1]['semantic_loss'] for x in (z+delta, z-delta)]
        assert grad[index] == pytest.approx((plus-minus)/2e-5, abs=3e-8, rel=3e-5)


@pytest.mark.parametrize('mode', ['cosine', 'centered_cosine'])
def test_directional_scale(mode):
    from research.model_d.jepa_directional_study import reference as oracle
    cfg = LossConfig(regularization='directional_moments', alignment=mode)
    z = np.random.default_rng(77).normal(size=(64, 512)).astype(np.float32)
    base, logs = semantic_loss(z, cfg)
    for scale in (.0001, .01, .1, .25, .5, 1, 2, 4, 100):
        grad, metrics = semantic_loss(scale*z, cfg)
        for key in ('alignment', 'directional_first', 'directional_second', 'semantic_loss'):
            assert metrics[key] == pytest.approx(logs[key], abs=3e-7)
        np.testing.assert_allclose(scale*grad, base, atol=1e-10, rtol=3e-5)
    for x in (z*0, z*1e-10, np.ones_like(z), np.sign(z[:, :1])*np.ones_like(z)):
        grad, metrics = semantic_loss(x, cfg)
        expected, ref = oracle(x, cfg)
        assert np.isfinite(grad).all() and np.isfinite(list(metrics.values())).all()
        assert metrics['semantic_loss'] == pytest.approx(ref['semantic_loss'], abs=3e-7)
        assert np.linalg.norm(grad-expected) <= 2e-6 * max(1., np.linalg.norm(expected))


def reference(z, cfg):
    a, b = np.split(z, 2)
    mean = z.mean(axis=0) if cfg.alignment == 'centered_cosine' else 0.
    u, v = a - mean, b - mean
    positive = (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
    align = (1 - positive).mean()
    var = cov = 0
    for view in (a, b):
        std = np.sqrt(np.var(view, axis=0, ddof=1) + cfg.epsilon)
        var += np.maximum(0, cfg.variance_target - std).mean() / 2
        c = np.cov(view.T)
        np.fill_diagonal(c, 0)
        cov += (c**2).sum() / (2 * len(c))
    return align, var, cov


@pytest.mark.parametrize('weights', [(1, 0, 0), (0, 1, 0), (0, 0, 1), (.1, .1, .01)])
@pytest.mark.parametrize('mode', ['cosine', 'centered_cosine'])
def test_semantic_gradient(weights, mode):
    cfg = LossConfig(*weights, variance_target=1.5, alignment=mode)
    z = np.random.default_rng(92).normal(size=(12, 5))
    dz, metrics = semantic_loss(z, cfg, scale=.7)
    assert dz.dtype == np.float32
    np.testing.assert_allclose([metrics[k] for k in ('alignment', 'variance', 'covariance')],
                               reference(z, cfg), rtol=2e-6)
    for view in np.split(dz, 2):
        assert np.linalg.norm(view) > 0
    for ix in np.ndindex(z.shape):
        step = np.zeros_like(z)
        step[ix] = 1e-5
        delta = np.subtract(reference(z + step, cfg), reference(z - step, cfg))
        assert dz[ix] == pytest.approx(.7 * np.dot(weights, delta) / 2e-5, abs=3e-7)


def test_shared_center_and_raw_metrics():
    z = np.random.default_rng(37).integers(-8, 8, (64, 512)).astype(np.float32)
    cfg = LossConfig(alignment='centered_cosine')
    grad, stats = semantic_loss(z, cfg)
    shifted, other = semantic_loss(z + 64, cfg)
    np.testing.assert_array_equal(grad, shifted)
    np.testing.assert_allclose(grad.sum(axis=0), 0, atol=1e-6)
    assert stats['alignment'] == other['alignment']
    assert other['positive_cosine'] > .98 > stats['positive_cosine']
    raw = semantic_loss(z)[1]
    for k in ('variance', 'covariance', 'positive_cosine'):
        assert raw[k] == stats[k]
    constant, values = semantic_loss(np.ones_like(z), cfg)
    assert values['alignment'] == 1 and not constant.any()
    with pytest.raises(ValueError, match='alignment'):
        LossConfig(alignment='unknown')


def test_centered_validation_excludes_negatives_from_mean():
    pairs = [Pair(i, (3,), (4,), (5,), 'incompatible') for i in range(2)]
    z = np.array([[1, 2], [-1, 2], [1, 2], [-1, 2], [-500, 2], [1, 2]], np.float32)
    stats = embedding_metrics(z, pairs)
    assert stats['common_energy'] == pytest.approx(.8)
    assert stats['directional_concentration'] == pytest.approx(.8)
    assert stats['centered_positive_cosine'] == 1
    assert stats['centered_unrelated_cosine'] == -1
    assert stats['centered_cosine_gap'] == 2
    assert stats['centered_discrimination_accuracy'] == 1
    assert stats['centered_positive_negative_margin'] == 2


def test_collapse_and_discrimination():
    pairs = [Pair(i, (3,), (4,), (5,), label) for i, label in enumerate(('different', 'inconsistent'))]
    for v in (0., 1.):
        z = np.full((6, 3), v, dtype=np.float32)
        dz, metrics = semantic_loss(z[:4])
        assert np.isfinite(dz).all() and metrics['variance'] == pytest.approx(.99)
        assert metrics['covariance'] == 0
        assert embedding_metrics(z, pairs)['effective_rank'] == 0
    z = np.array([[1, 0], [-1, 0], [1, 0], [-1, 0], [-1, 0], [-1, 0]], np.float32)
    stats = embedding_metrics(z, pairs)
    assert stats['effective_rank'] == pytest.approx(1)
    assert stats['discrimination_accuracy'] == .5 and stats['positive_negative_margin'] == 1
    assert stats['by_classification']['different']['discrimination_accuracy'] == 1
    assert stats['unrelated_cosine'] == -1
    with pytest.raises(ValueError):
        semantic_loss(z[:2])
