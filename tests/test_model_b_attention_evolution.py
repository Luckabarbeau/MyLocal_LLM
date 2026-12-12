"""Numerical invariants for the read-only attention checkpoint study."""

import json

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, xp
from mini_llm.ops.rope import rope_forward
from research.model_b_kv.model_b_attention_metrics import (matrix_metrics, operator_directions, operator_metrics,
                                                rope_left, sparse_independence)
from research.model_b_kv.pin_model_b_attention_checkpoint import sha256, snapshot


def test_operator_decomposition_and_reversal_against_dense():
    rng = np.random.default_rng(552)
    stages = {k:(rng.normal(size=(12,4)),rng.normal(size=(9,4))) for k in 'ABCE'}
    dense = {k:a@b.T for k,(a,b) in stages.items()}
    for start, end in [('A','B'),('B','C'),('C','E'),('A','E')]:
        a,b = stages[start]
        c,d = stages[end]
        terms = [(c-a)@b.T,a@(d-b).T,(c-a)@(d-b).T]
        got = operator_metrics((a,b),(c,d))
        np.testing.assert_allclose(sum(terms),dense[end]-dense[start],atol=1e-13)
        np.testing.assert_allclose(got['component_inner_products'],[[np.vdot(x,y) for y in terms] for x in terms])
        assert got['absolute_change'] == pytest.approx(np.linalg.norm(dense[end]-dense[start]))
        assert got['mixed_operator_norms']['old_left_new_right'] == pytest.approx(np.linalg.norm(a@d.T))
        assert got['mixed_operator_norms']['new_left_old_right'] == pytest.approx(np.linalg.norm(c@b.T))
    direction, rev = operator_directions(stages)
    x,y,z = dense['B']-dense['A'],dense['C']-dense['B'],dense['E']-dense['C']
    assert direction['cosine'] == pytest.approx(np.vdot(x,z)/(np.linalg.norm(x)*np.linalg.norm(z)))
    assert rev['coefficient'] == pytest.approx(-np.vdot(y,z)/np.vdot(y,y))
    assert rev['remaining_norm'] == pytest.approx(np.linalg.norm(dense['E']-dense['B']))
    stages['C'] = stages['B']
    assert operator_directions(stages)[1] is None


def test_weight_metrics_chunked_and_signed_reversal():
    b = np.ones((8,2),dtype=np.float32)
    boot = np.arange(b.size,dtype=np.float32).reshape(b.shape)
    a, c, e = b*0.5, b+boot, b+boot*.75
    x, d, reverse = matrix_metrics(dict(A=a,B=b,C=c,E=e),
                                   {'A_B':('A','B'),'B_C':('B','C'),'C_E':('C','E')},
                                   boot=True,chunk_rows=3)
    assert x['C_E']['absolute_change'] == pytest.approx(np.linalg.norm(c-e))
    assert reverse['coefficient'] == pytest.approx(.25)
    assert reverse['orthogonal_norm'] == pytest.approx(0.0,abs=1e-7)
    assert reverse['remaining_over_boot_norm'] == pytest.approx(.75)
    assert -1 < d['cosine'] < 0


@pytest.mark.skipif(BACKEND_NAME!='numpy',reason='CPU RoPE reference')
def test_rope_away_from_zero_against_actual_rotary():
    rng = np.random.default_rng(8)
    q,k = rng.normal(size=(9,8)),rng.normal(size=(9,8))
    base = 1e6
    for p,t in [(219,91),(65000,63001),(65535,32658)]:
        qr,_ = rope_forward(xp.asarray(q[:,None,None,:]),base,xp.array([p]))
        kr,_ = rope_forward(xp.asarray(k[:,None,None,:]),base,xp.array([t]))
        expected = qr[:,0,0]@kr[:,0,0].T / np.sqrt(q.shape[1])
        np.testing.assert_allclose(rope_left(q,p-t,base)@k.T,expected,atol=2e-4,rtol=2e-4)


def test_sparse_independence_duplicate_basis_and_orthogonal_component():
    basis = np.eye(32)[:,:5]
    a = basis.copy()
    a[:,0] = np.eye(32)[:,6]
    got = sparse_independence(a,[basis]*3)
    assert got['sibling_ranks']['full'] == 5
    assert got['full_energy'] == pytest.approx(.2)
    assert got['thresholded_energy'] == pytest.approx(.2)
    assert sparse_independence(basis,[basis]*3)['full_energy'] < 1e-28


def test_snapshot_keeps_independent_bytes(tmp_path):
    source = tmp_path/'source'
    source.mkdir()
    (source/'optimizer_state').mkdir()
    (source/'training_state.json').write_text(json.dumps({'step':7}))
    (source/'config.json').write_text('{}')
    (source/'optimizer_state/scalars.json').write_text('{"step":8}')
    dest = tmp_path/'saved'
    result = snapshot(source,dest)
    assert result['step'] == 7
    assert sha256(dest/'training_state.json') == result['state_sha256']
    (source/'training_state.json').write_text('{"step":9}')
    assert json.loads((dest/'training_state.json').read_text())['step'] == 7
    assert (dest/'training_state.json').stat().st_mode & 0o222 == 0
    with pytest.raises(ValueError,match='new destination'):
        snapshot(source,dest)
