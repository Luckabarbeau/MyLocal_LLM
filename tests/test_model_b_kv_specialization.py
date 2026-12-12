import numpy as np
import pytest

from research.model_b_kv.analyze_model_b_kv_specialization import cosine_matrix, gram_inner, operator, rank_stats, subspace


def test_low_rank_operator_diagnostics_follow_materialized_products():
    rng = np.random.default_rng(222)
    a0, b0 = rng.normal(size=(7, 3)), rng.normal(size=(9, 3))
    a, b = a0 + rng.normal(size=a0.shape)/8, b0 + rng.normal(size=b0.shape)/5
    expected, orig = a @ b.T, a0 @ b0.T
    sq = np.sum(orig**2)
    terms = np.stack([x.ravel() for x in ((a-a0) @ b0.T, a0 @ (b-b0).T, (a-a0) @ (b-b0).T)])
    assert gram_inner(a,b,a0,b0) == pytest.approx(np.vdot(expected, orig))
    measured = operator(a,b,a0,b0)
    assert measured['absolute_change'] == pytest.approx(np.linalg.norm(expected-orig))
    assert measured['relative_change'] == pytest.approx(np.linalg.norm(expected-orig)/np.sqrt(sq))
    np.testing.assert_allclose(measured['component_gram_relative_to_initial_squared'], terms @ terms.T/sq)
    assert operator(a0,b0,a0,b0)['relative_change'] == 0.


def test_subspace_angles_and_rank_invariance_of_exact_repeats():
    left = np.eye(5)[:, :2]
    right = np.column_stack((left[:,0], np.eye(5)[:,2]))
    assert subspace(left,right,2)['overlap'] == pytest.approx(.5)
    np.testing.assert_allclose(subspace(left,right,2)['angles_deg'], [0,90], atol=1e-6)
    w = left * [3,1]
    original = rank_stats(np.linalg.svd(w, compute_uv=False))
    repeated = rank_stats(np.linalg.svd(np.concatenate([w]*4, axis=1), compute_uv=False))
    for k in ('stable_rank','effective_rank','energy_rank_99','numerical_rank_rtol_1e_10'):
        assert repeated[k] == pytest.approx(original[k])
    cosine = cosine_matrix([w, 0*w])
    assert cosine[0][0] == pytest.approx(1.)
    assert cosine[0][1] is None and cosine[1] == [None, None]
