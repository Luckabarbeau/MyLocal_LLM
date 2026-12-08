"""Regression tests for Model B direct shared-input local/global attention."""

from dataclasses import replace
import weakref

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream, asnumpy, xp
from mini_llm.config import ModelConfig
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
from mini_llm.ops.matrix_pool_dual_resolution_attention import MatrixPoolDualResolutionAttention
from mini_llm.ops import matrix_pool_dual_resolution_attention as pool_module


def _attention(monkeypatch, mode, dtype="float64"):
    # Branch topology is architectural state carried by the configuration, not
    # an ambient environment knob: the operator reads config.attention_branch_mode.
    monkeypatch.delenv("MINI_LLM_MATRIX_POOL_PARALLEL_BRANCHES", raising=False)
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_FAST_PROJECTIONS", "0")
    base = ModelConfig.dual_resolution_matrix_pool_1024_20l().dual_resolution
    config = replace(
        base, block_size=4, local_window=4, long_local_window=8,
        long_local_heads=1, summaries_per_block=2, global_heads=2,
        global_head_dim=4, max_blocks=8, global_query_chunk=4,
        attention_branch_mode="parallel" if mode else "legacy",
    )
    return MatrixPoolDualResolutionAttention(
        d_model=16, n_q_heads=4, n_kv_heads=2, d_head=4,
        input_std=0.08, output_std=0.06, rng=RandomStream(4301),
        dtype=dtype, config=config,
    )


def _fixture():
    rng = np.random.default_rng(4302)
    x = rng.normal(scale=0.35, size=(1, 9, 16))
    residual = rng.normal(scale=0.5, size=x.shape)
    dy = rng.normal(size=x.shape)
    metadata = build_dual_resolution_metadata(
        np.arange(x.shape[1], dtype=np.int64)[None, :],
        eos_token_id=99, block_size=4,
    )
    return x, residual, dy, metadata


@pytest.mark.skipif(BACKEND_NAME != "numpy", reason="CPU float64 numerical test")
def test_parallel_global_is_independent_of_residual_and_legacy_is_not(monkeypatch):
    x, residual, _dy, metadata = _fixture()
    parallel = _attention(monkeypatch, True)
    assert parallel.parallel_branches
    p1 = parallel.forward(
        x, residual_input=residual, dual_resolution_metadata=metadata,
        return_cache=False,
    )
    p2 = parallel.forward(
        x, residual_input=residual * 9 + 1,
        dual_resolution_metadata=metadata, return_cache=False,
    )
    np.testing.assert_array_equal(p1, p2)

    legacy = _attention(monkeypatch, False)
    assert not legacy.parallel_branches
    s1 = legacy.forward(
        x, residual_input=residual, dual_resolution_metadata=metadata,
        return_cache=False,
    )
    s2 = legacy.forward(
        x, residual_input=residual * 9 + 1,
        dual_resolution_metadata=metadata, return_cache=False,
    )
    assert np.max(np.abs(s1 - s2)) > 1e-8


@pytest.mark.skipif(BACKEND_NAME != "numpy", reason="CPU float64 numerical test")
def test_parallel_backward_matches_input_finite_differences(monkeypatch):
    x, residual, dy, metadata = _fixture()
    operator = _attention(monkeypatch, True)
    output, cache = operator.forward(
        x, residual_input=residual, dual_resolution_metadata=metadata,
    )
    operator.zero_grad()
    dx, dr = operator.backward(dy, cache)
    np.testing.assert_array_equal(dr, np.zeros_like(dr))
    assert np.linalg.norm(operator.W_global_q.grad) > 0
    assert np.linalg.norm(operator.W_pool_score.grad) > 0

    eps = 2e-6
    for index in [(0, 0, 0), (0, 3, 7), (0, 5, 3), (0, 7, 15)]:
        plus, minus = x.copy(), x.copy()
        plus[index] += eps
        minus[index] -= eps
        pos = operator.forward(
            plus, residual_input=residual, dual_resolution_metadata=metadata,
            return_cache=False,
        )
        neg = operator.forward(
            minus, residual_input=residual, dual_resolution_metadata=metadata,
            return_cache=False,
        )
        numeric = np.sum((pos - neg) * dy) / (2 * eps)
        np.testing.assert_allclose(dx[index], numeric, rtol=3e-4, atol=1e-5)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("length", [3, 9])
def test_matrix_pool_can_omit_only_structurally_zero_residual_gradient(monkeypatch, parallel, length):
    operator = _attention(monkeypatch, parallel, dtype="float32")
    x, residual, dy = (xp.asarray(a[:, :length], dtype="float32") for a in _fixture()[:3])
    _, cache = operator.forward(x, residual_input=residual)
    dx, dr = operator.backward(dy, cache, accumulate_parameter_grads=False)
    lean_dx, lean_dr = operator.backward(
        dy, cache, accumulate_parameter_grads=False, materialize_zero_residual=False,
    )
    xp.testing.assert_array_equal(lean_dx, dx)
    if parallel or length < operator.block_size:
        assert lean_dr is None
        assert not bool(xp.any(dr))
    else:
        assert bool(xp.any(dr))
        xp.testing.assert_array_equal(lean_dr, dr)


@pytest.mark.skipif(BACKEND_NAME != "numpy", reason="CPU tensor lifetime instrumentation")
def test_local_attention_scratch_is_released_before_qkv_packing(monkeypatch):
    operator = _attention(monkeypatch, True)
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_FAST_PROJECTIONS", "1")
    x, residual, dy, metadata = _fixture()
    _, cache = operator.forward(x, residual_input=residual, dual_resolution_metadata=metadata)
    scratch = []
    local_backward = operator._local_backward
    packed_backward = operator._packed_main.backward

    def tracked_local(dout, *args, **kwargs):
        result = local_backward(dout, *args, **kwargs)
        scratch.extend(weakref.ref(value) for value in (dout, result[0], result[1]))
        return result

    def checked_packed(*args, **kwargs):
        assert len(scratch) == 3
        assert all(reference() is None for reference in scratch)
        return packed_backward(*args, **kwargs)

    monkeypatch.setattr(operator, "_local_backward", tracked_local)
    monkeypatch.setattr(operator._packed_main, "backward", checked_packed)
    operator.backward(dy, cache)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64", "bfloat16"])
def test_parallel_gradient_sum_reuses_owned_output_and_preserves_cache(monkeypatch, packed, dtype):
    if dtype == "bfloat16" and BACKEND_NAME != "cupy":
        pytest.skip("GPU BF16 projection arithmetic")
    operator = _attention(monkeypatch, True, dtype=dtype)
    monkeypatch.setenv("MINI_LLM_MATRIX_POOL_FUSED_BACKWARD", "0")
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_FAST_PROJECTIONS", str(int(packed)))
    x, residual, dy, metadata = _fixture()
    x = xp.asarray(x, dtype=dtype)
    residual = xp.asarray(residual, dtype=dtype)
    dy = xp.asarray(dy, dtype=dtype)
    _, cache = operator.forward(x, residual_input=residual, dual_resolution_metadata=metadata)
    original_x = asnumpy(x).copy()
    original_dy = asnumpy(dy).copy()
    backend = xp
    in_place = False
    calls = []

    class BackendProxy:
        def __getattr__(self, name):
            return getattr(backend, name)

        def add(self, a, b, *, out=None):
            assert out is (a if a.dtype == xp.dtype("float64") else b)
            calls.append(a.shape)
            # The old path first promoted local gradients, then allocated the sum.
            if in_place:
                return backend.add(a, b, out=out)
            work = a.astype("float32") if str(a.dtype) in {"bfloat16", "float16"} else a
            out[...] = backend.add(work, b)
            return out

    monkeypatch.setattr(pool_module, "xp", BackendProxy())
    results = []
    for in_place in (False, True):
        operator.zero_grad()
        dx, dr = operator.backward(dy, cache)
        results.append([asnumpy(value).copy() for value in
                        (dx, dr, *(p.grad for p in operator.parameters()))])
    assert calls == [x.shape, x.shape]
    for actual, expected in zip(results[1], results[0]):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(asnumpy(x), original_x)
    np.testing.assert_array_equal(asnumpy(dy), original_dy)
    np.testing.assert_array_equal(asnumpy(cache["x"]), original_x)
