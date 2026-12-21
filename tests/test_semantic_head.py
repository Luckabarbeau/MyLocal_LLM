"""CPU oracle for the independent semantic readout and its shared unroll."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.model.semantic_head import SemanticHead, SemanticHeadConfig
from mini_llm.parameter import Parameter


pytestmark = pytest.mark.skipif(BACKEND_NAME != "numpy", reason="NumPy reference tests")


def _case(iterations, update="replacement", pooling="mean", dtype="float32"):
    config = SemanticHeadConfig(
        state_dim=4, query_key_dim=3, value_dim=5, embedding_dim=2,
        iterations=iterations, update=update, pooling=pooling,
    )
    head = SemanticHead(config, rng_seed=17, dtype=dtype)
    hidden = np.random.default_rng(31).normal(size=(3, 5, 4)).astype(np.float32)
    mask = np.array([[1, 0, 1, 1, 0], [0, 1, 0, 0, 0], [0, 1, 1, 0, 1]], dtype=bool)
    return head, hidden, mask


def _weights(head):
    return {p.name.removeprefix("semantic."): p.data.astype(np.float64) for p in head.parameters()}


def _reference(config, weights, hidden, mask):
    """Float64, one view at a time; physically discard excluded tokens."""
    def normalize(x, name):
        return weights[name + ".gamma"] * x / np.sqrt(x.dot(x) / x.size + 1e-6)

    result, metrics = [], {}
    for row, valid in zip(hidden, mask):
        x = row[valid].astype(np.float64)
        s = x.mean(axis=0) if config.pooling == "mean" else x[-1]
        for i in range(config.iterations):
            prev = s
            q = normalize(s, "query_norm") @ weights["query.W"]
            logits = (q @ (x @ weights["key.W"]).T) / np.sqrt(config.query_key_dim)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            read = sum(a * (token @ weights["value.W"]) for a, token in zip(p, x))
            s = read @ weights["out.W"]
            if config.update == "residual":
                s = prev + weights["alpha"] * s
            norm = np.linalg.norm(s)
            stats = {
                "attention_entropy": -p.dot(np.log(p)),
                "state_change": np.linalg.norm(s - prev),
                "state_cosine": s.dot(prev) / max(norm * np.linalg.norm(prev), 1e-30),
                "state_norm": norm,
            }
            for name, value in stats.items():
                metrics.setdefault(f"iteration_{i + 1}.{name}", []).append(value)
        result.append(normalize(s, "final_norm") @ weights["proj.W"])
    return np.stack(result), {k: np.mean(v) for k, v in metrics.items()}


@pytest.mark.parametrize("iterations", [0, 1, 3, 5])
@pytest.mark.parametrize("update", ["replacement", "residual"])
@pytest.mark.parametrize("pooling", ["mean", "last"])
def test_forward_and_diagnostics(iterations, update, pooling):
    head, hidden, mask = _case(iterations, update, pooling)
    z, tape, metrics = head.forward(hidden, mask, diagnostics=True)
    expected, stats = _reference(head.config, _weights(head), hidden, mask)
    assert z.shape == (3, 2) and z.dtype == np.float32
    np.testing.assert_allclose(z, expected, rtol=2e-5, atol=2e-6)
    assert metrics.keys() == stats.keys()
    for key, value in metrics.items():
        assert value.shape == () and value.dtype == np.float32
        np.testing.assert_allclose(value, stats[key], rtol=2e-5, atol=2e-6)

    hidden[~mask] = np.nan
    masked_z, _, disabled = head.forward(hidden, mask)
    assert disabled == {}
    np.testing.assert_array_equal(masked_z, z)
    dx = head.backward(np.ones_like(z), tape)
    assert dx.shape == hidden.shape and dx.dtype == np.float32
    np.testing.assert_array_equal(dx[~mask], 0)


@pytest.mark.parametrize("iterations, update, pooling", [
    (0, "residual", "last_valid"), (1, "replacement", "mean"),
    (3, "replacement", "last"), (3, "residual", "mean"), (5, "residual", "last"),
])
def test_unrolled_gradients(iterations, update, pooling):
    head, hidden, mask = _case(iterations, update, pooling)
    for param in head.parameters():
        if param.name.endswith(".gamma"):
            param.data[:] = [0.7, 0.9, 1.1, 1.3]
    dz = np.random.default_rng(52).normal(size=(3, 2)).astype(np.float32)
    _, tape, _ = head.forward(hidden, mask)
    dx = head.backward(dz, tape)
    weights = _weights(head)
    x = hidden.astype(np.float64)

    def loss():
        z, _ = _reference(head.config, weights, x, mask)
        return (z * dz).sum()

    # Perturb each shared weight once in the oracle, affecting every iteration.
    def check(name, data, grad):
        eps = 1e-5
        numerical = np.empty_like(data)
        for idx in np.ndindex(data.shape):
            old = data[idx]
            data[idx] = old + eps
            plus = loss()
            data[idx] = old - eps
            minus = loss()
            data[idx] = old
            numerical[idx] = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(grad, numerical, rtol=2e-4, atol=4e-6, err_msg=name)

    check("hidden", x, dx)
    for param in head.parameters():
        check(param.name, weights[param.name.removeprefix("semantic.")], param.grad)
    previous = [p.grad.copy() for p in head.parameters()]
    np.testing.assert_array_equal(head.backward(dz, tape), dx)
    for p, grad in zip(head.parameters(), previous):
        np.testing.assert_allclose(p.grad, 2 * grad, rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("iterations, update", [(0, "residual"), (3, "replacement"), (5, "residual")])
def test_parameters(iterations, update):
    head, _, _ = _case(iterations, update)
    params = head.parameters()
    assert isinstance(params, list) and all(isinstance(p, Parameter) for p in params)
    expected = {"semantic.final_norm.gamma": (4,), "semantic.proj.W": (4, 2)}
    if iterations:
        expected.update({
            "semantic.query_norm.gamma": (4,), "semantic.query.W": (4, 3),
            "semantic.key.W": (4, 3), "semantic.value.W": (4, 5), "semantic.out.W": (5, 4),
        })
        if update == "residual":
            expected["semantic.alpha"] = ()
            assert not head.alpha.decay
            np.testing.assert_allclose(head.alpha.data, 1 / iterations)
    assert len(params) == len(expected)
    assert {p.name: p.shape for p in params} == expected


def test_mean_permutation_invariance_and_zero_state():
    head, x, mask = _case(3)
    z, _, _ = head.forward(x, mask)
    order = [2, 4, 3, 0, 1]
    permuted, _, _ = head.forward(x[:, order], mask[:, order])
    np.testing.assert_allclose(permuted, z, rtol=1e-5, atol=1e-6)
    zero, _, metrics = head.forward(np.zeros_like(x), mask, diagnostics=True)
    np.testing.assert_array_equal(zero, 0)
    assert all(np.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("dtype", ["float32", "bf16"])
def test_bf16_hidden_fp32_reductions(dtype):
    bf16 = pytest.importorskip("ml_dtypes").bfloat16
    head, hidden, mask = _case(3, "residual", dtype=dtype)
    x = hidden.astype(bf16)
    z, tape, metrics = head.forward(x, mask, diagnostics=True)
    expected, _ = _reference(head.config, _weights(head), x, mask)
    np.testing.assert_allclose(z, expected, atol=0.02 if dtype == "bf16" else 2e-6)
    dx = head.backward(np.ones_like(z), tape)
    assert z.dtype == dx.dtype == np.float32
    assert all(v.dtype == np.float32 for v in metrics.values())
    assert all(p.grad.dtype == np.float32 and np.isfinite(p.grad).all() for p in head.parameters())
    np.testing.assert_array_equal(dx[~mask], 0)


def test_invalid_config_and_inputs():
    for kwargs in ({"heads": 2}, {"iterations": -1}, {"pooling": "max"}, {"update": "other"}):
        with pytest.raises(ValueError):
            SemanticHeadConfig(**kwargs)
    head, x, mask = _case(1)
    with pytest.raises(ValueError, match="state_dim"):
        head.forward(x[..., :-1], mask)
    for invalid in (mask[:, :-1], mask.astype(np.int32), np.zeros_like(mask)):
        with pytest.raises(ValueError, match="mask"):
            head.forward(x, invalid)
    _, tape, _ = head.forward(x, mask)
    with pytest.raises(ValueError, match="dz"):
        head.backward(x, tape)
