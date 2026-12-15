"""CPU contracts for Model D's standalone grouped dynamic convolution."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream
from mini_llm.ops.grouped_dynamic_convolution import GroupedDynamicCausalConvolution
from mini_llm.optim import hybrid_muon
from mini_llm.parameter import Parameter


pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU reference contracts')


def make_op(window=4, groups=3, dtype='float64'):
    return GroupedDynamicCausalConvolution(6, groups, 2, window, 0.25, RandomStream(811),
                                            'blocks.0.convolution', dtype)


def oracle(x, weight, bias, temporal, documents, valid):
    expected = np.zeros_like(x)
    groups = bias.shape[1]
    width = x.shape[-1] // groups
    p = weight.shape[1] // (2 * groups)
    for b, t in np.ndindex(x.shape[:2]):
        for j in range(1, min(t, bias.shape[0]) + 1):
            if documents is not None and documents[b, t] != documents[b, t-j]:
                continue
            if valid is not None and not (valid[b, t] and valid[b, t-j]):
                continue
            for g in range(groups):
                values = slice(g * width, (g + 1) * width)
                q_cols = slice(g * p, (g + 1) * p)
                k_cols = slice((groups + g) * p, (groups + g + 1) * p)
                q = x[b, t] @ weight[:, q_cols]
                k = x[b, t-j] @ weight[:, k_cols]
                a = np.tanh((q @ k) / np.sqrt(p) + bias[j-1, g])
                expected[b, t, values] += a * temporal[j-1, values] * x[b, t-j, values] / np.sqrt(bias.shape[0])
    return expected


@pytest.mark.parametrize('use_documents,use_valid', [(True, True), (True, False),
                                                     (False, True), (False, False)])
def test_forward_matches_scalar_oracle(use_documents, use_valid):
    rng = np.random.default_rng(812)
    op = make_op()
    weight, bias, temporal = op.parameters()
    assert not temporal.decay and not hybrid_muon.muon_eligible(temporal)
    temporal.data[...] = rng.normal(size=temporal.shape)
    assert (weight.name, weight.shape, weight.decay) == ('blocks.0.convolution.W_qk', (6, 12), True)
    assert (bias.name, bias.shape, bias.decay) == ('blocks.0.convolution.bias', (3, 3), False)
    assert weight.muon_column_splits == (6, 6)
    assert not hybrid_muon.muon_eligible(bias)
    bias.data[...] = rng.normal(scale=0.3, size=bias.shape)
    x = rng.normal(size=(2, 8, 12))[..., ::2]
    documents = np.array([[0, 0, 1, 1, 1, 1, 2, 2], [0, 0, 0, 0, 1, 1, 1, 1]])
    valid = np.array([[1, 0, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 0, 0]], dtype=bool)
    documents = documents if use_documents else None
    valid = valid if use_valid else None
    actual, cache = op.forward(x, documents=documents, valid=valid)
    assert cache[0] is x and cache[1] is documents and cache[2] is valid
    expected = oracle(x, weight.data, bias.data, temporal.data, documents, valid)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-13)
    np.testing.assert_array_equal(op.forward(x, documents=documents, valid=valid,
                                             return_cache=False), actual)


def test_analytical_gradients_and_accumulation():
    rng = np.random.default_rng(813)
    op = make_op(window=5)
    weight, bias, temporal = op.parameters()
    temporal.data[...] = rng.normal(size=temporal.shape)
    bias.data[...] = rng.normal(scale=0.3, size=bias.shape)
    x, dy = rng.normal(size=(2, 2, 4, 6))
    documents = np.array([[0, 0, 1, 1], [0, 0, 0, 0]])
    valid = np.array([[1, 1, 1, 0], [1, 0, 1, 1]], dtype=bool)
    _, cache = op.forward(x, documents=documents, valid=valid)
    dx = op.backward(dy, cache)
    dw, db, dt = weight.grad.copy(), bias.grad.copy(), temporal.grad.copy()

    def objective():
        return (op.forward(x, documents=documents, valid=valid, return_cache=False) * dy).sum()

    eps = 1e-5
    for data, analytical in ((x, dx), (weight.data, dw), (bias.data, db), (temporal.data, dt)):
        numeric = np.zeros_like(data)
        for index in np.ndindex(data.shape):
            value = data[index]
            data[index] = value + eps
            plus = objective()
            data[index] = value - eps
            minus = objective()
            data[index] = value
            numeric[index] = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(analytical, numeric, atol=2e-9, rtol=2e-6)
    np.testing.assert_array_equal(dx[~valid], 0)
    np.testing.assert_array_equal(db[-1], 0)  # offset four is beyond this sequence

    np.testing.assert_array_equal(op.backward(dy, cache, accumulate_parameter_grads=False), dx)
    np.testing.assert_array_equal(weight.grad, dw)
    np.testing.assert_array_equal(bias.grad, db)
    np.testing.assert_array_equal(temporal.grad, dt)
    np.testing.assert_array_equal(op.backward(dy, cache), dx)
    np.testing.assert_array_equal(temporal.grad, 2 * dt)
    np.testing.assert_array_equal(weight.grad, 2 * dw)
    np.testing.assert_array_equal(bias.grad, 2 * db)


def test_group_isolation_with_dense_projection():
    rng = np.random.default_rng(814)
    op = make_op()
    x = rng.normal(size=(2, 5, 6))
    weight, bias, _ = op.parameters()
    before = op.forward(x, return_cache=False)
    weight.data[:, 2:4] += 0.3  # middle group's Q
    weight.data[:, 8:10] -= 0.2  # middle group's K
    bias.data[:, 1] += 0.4
    after, cache = op.forward(x)
    np.testing.assert_array_equal(before[..., [0, 1, 4, 5]], after[..., [0, 1, 4, 5]])
    assert np.max(np.abs(before[..., 2:4] - after[..., 2:4])) > 1e-3

    dy = np.zeros_like(x)
    dy[..., 2:4] = rng.normal(size=dy[..., 2:4].shape)
    dx = op.backward(dy, cache)
    np.testing.assert_array_equal(weight.grad[:, [0, 1, 4, 5, 6, 7, 10, 11]], 0)
    np.testing.assert_array_equal(bias.grad[:, [0, 2]], 0)
    # The scores still depend on all input channels through the dense Q/K projection.
    assert np.max(np.abs(dx[..., [0, 1, 4, 5]])) > 1e-3


@pytest.mark.parametrize('window,groups', [(2, 3), (4, 3), (12, 1)])
def test_decode_matches_forward_with_independent_document_resets(window, groups):
    rng = np.random.default_rng(815)
    op = make_op(window, groups)
    x = rng.normal(size=(2, 8, 6))
    op.bias.data[...] = rng.normal(scale=0.3, size=op.bias.shape)
    op.W_temporal.data[...] = rng.normal(size=op.W_temporal.shape)
    documents = np.array([[0, 0, 1, 1, 1, 1, 2, 2], [0, 0, 0, 0, 0, 1, 1, 1]])
    packed = op.forward(x, documents=documents, return_cache=False)
    unpacked = op.forward(x, return_cache=False)
    packed_cache = cache = None
    positions = np.zeros(x.shape[0], dtype=int)
    for t in range(x.shape[1]):
        if t:
            positions = np.where(documents[:, t] == documents[:, t-1], positions + 1, 0)
        y, packed_cache = op.decode_one(x[:, t], packed_cache, document_positions=positions)
        np.testing.assert_allclose(y, packed[:, t], atol=1e-14, rtol=1e-13)
        y, cache = op.decode_one(x[:, t], cache)
        np.testing.assert_allclose(y, unpacked[:, t], atol=1e-14, rtol=1e-13)
        history = min(t + 1, window - 1)
        assert packed_cache[0].shape == (2, history, 6)
        assert packed_cache[1].shape == (2, history, groups, 2)
        np.testing.assert_array_equal(packed_cache[0], x[:, t+1-history:t+1])
    reset, _ = op.decode_one(x[:, -1], cache=None)
    np.testing.assert_array_equal(reset, 0)


@pytest.mark.skipif(not hasattr(hybrid_muon, '_muon_column_slices'),
                    reason='optimizer does not support logical column splits')
def test_packed_muon_matches_two_independent_updates():
    rng = np.random.default_rng(817)
    packed, bias, temporal = make_op(groups=2, dtype='float32').parameters()
    q = Parameter(packed.data[:, :4].copy(), 'blocks.0.convolution.W_q')
    k = Parameter(packed.data[:, 4:].copy(), 'blocks.0.convolution.W_k')
    kwargs = dict(lr=0.02, beta1=0.9, beta2=0.99, eps=1e-8, weight_decay=0.1,
                  muon_matmul_precision='fp32')
    packed_optimizer = hybrid_muon.HybridMuonAdamW([packed, bias, temporal], **kwargs)
    split_optimizer = hybrid_muon.HybridMuonAdamW([q, k], **kwargs)
    assert packed_optimizer.muon_names == {packed.name}
    assert split_optimizer.muon_names == {q.name, k.name}
    for _ in range(2):
        packed.grad[...] = rng.normal(size=packed.shape)
        q.grad[...], k.grad[...] = packed.grad[:, :4], packed.grad[:, 4:]
        packed_optimizer.step()
        split_optimizer.step()
        np.testing.assert_allclose(packed.data, np.concatenate((q.data, k.data), axis=1),
                                   atol=2e-7, rtol=2e-6)


def test_degenerate_logical_matrices_do_not_opt_into_muon():
    op = GroupedDynamicCausalConvolution(6, 1, 1, 4, 0.25, RandomStream(811),
                                         'blocks.0.convolution', 'float32')
    assert not hybrid_muon.muon_eligible(op.W_qk)


def test_low_precision_work_and_accumulation_are_fp32():
    rng = np.random.default_rng(816)
    op = make_op(dtype='float16')
    x = rng.normal(size=(2, 4, 6)).astype('float16')
    y, cache = op.forward(x)
    dx = op.backward(np.ones_like(x), cache)
    assert y.dtype == dx.dtype == np.float32
    assert all(p.data.dtype == np.float16 and p.grad.dtype == np.float32 for p in op.parameters())
    y1, _ = op.decode_one(x[:, 0])
    assert y1.dtype == np.float32
    assert np.isfinite(y).all() and np.isfinite(dx).all()


@pytest.mark.parametrize('d_model,groups,projection_dim,window', [(5, 2, 2, 4), (6, 0, 2, 4),
                                                                  (0, 3, 2, 4), (6, 3, 0, 4),
                                                                  (6, 3, 2, 1)])
def test_invalid_geometry(d_model, groups, projection_dim, window):
    with pytest.raises(ValueError):
        GroupedDynamicCausalConvolution(d_model, groups, projection_dim, window, 0.25,
                                         RandomStream(811), 'conv', 'float64')
