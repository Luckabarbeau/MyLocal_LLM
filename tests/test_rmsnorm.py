import numpy as np
import pytest
from mini_llm.backend import BACKEND_NAME, xp
from mini_llm.ops.rmsnorm import RMSNorm


@pytest.mark.parametrize('branch_dtype', ['float32', 'bfloat16'])
def test_residual_gradient_only_affects_dx(monkeypatch, branch_dtype):
    if BACKEND_NAME != 'cupy' and branch_dtype == 'bfloat16':
        pytest.skip('CUDA BF16 path')
    monkeypatch.setenv('MINI_LLM_FUSED_BF16_RMSNORM', '1')
    rng = np.random.default_rng(193)
    dtype = 'bfloat16' if BACKEND_NAME == 'cupy' else 'float32'
    norm = RMSNorm(1024, dtype=dtype)
    x, skip, branch = [xp.asarray(rng.standard_normal((2, 193, 1024), dtype=np.float32)) for _ in range(3)]
    branch = branch.astype(branch_dtype)
    _, tape = norm.forward_compute(x, norm.gamma.data.dtype)
    if BACKEND_NAME == 'cupy':
        assert norm._can_use_fused_bf16_backward(branch, tape)
    expected = skip + norm.backward(branch, tape)
    dg = norm.gamma.grad.copy()
    actual = norm.backward_residual(branch, tape, residual_grad=skip)
    xp.testing.assert_array_equal(actual, expected)
    xp.testing.assert_allclose(norm.gamma.grad, 2 * dg, rtol=2e-6, atol=2e-5)
    before = norm.gamma.grad.copy()
    frozen = norm.backward_residual(branch, tape, residual_grad=skip, accumulate_parameter_grads=False)
    xp.testing.assert_array_equal(frozen, expected)
    xp.testing.assert_array_equal(norm.gamma.grad, before)
    fallback = norm.backward_residual(branch, tape, residual_grad=skip[:, ::-1])
    xp.testing.assert_array_equal(fallback, skip[:, ::-1] + norm.backward(branch, tape))


@pytest.mark.parametrize('rows', [1554, 4096])
@pytest.mark.parametrize('branch_dtype', ['float32', 'bfloat16'])
def test_cuda_short_norm_tiles(monkeypatch, rows, branch_dtype):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    monkeypatch.setenv('MINI_LLM_FUSED_BF16_RMSNORM', '1')
    rng = np.random.default_rng(389)
    x, skip, branch = [xp.asarray(rng.standard_normal((1, rows, 1024), dtype=np.float32)) for _ in range(3)]
    branch = branch.astype(branch_dtype)
    layer = RMSNorm(1024, dtype='bfloat16', short_wgrad_tiles=True)
    _, tape = layer.forward_compute(x, layer.gamma.data.dtype)
    assert layer._can_use_fused_bf16_backward(branch, tape)
    actual = layer.backward_residual(branch, tape, residual_grad=skip)
    tuned = layer.gamma.grad.copy()
    layer.gamma.zero_grad()
    layer.short_wgrad_tiles = False
    xp.testing.assert_array_equal(actual, skip + layer.backward(branch, tape))
    # Only the order of FP32 scale reductions changes. Avoid per-channel
    # relative errors near zero by comparing both to the FP64 vector norm.
    x64 = x.astype(xp.float64)
    ref = (branch.astype(xp.float64) * x64 / xp.sqrt((x64**2).mean(-1, keepdims=True) + layer.eps)).sum((0, 1))
    for grad in (tuned, layer.gamma.grad):
        error = float(xp.linalg.norm(grad - ref) / xp.linalg.norm(ref))
        assert error < 2e-6, error


def test_rmsnorm_backward_direction():
    layer = RMSNorm(5, eps=1e-8, dtype="float64")
    x = xp.asarray(np.random.default_rng(1).normal(size=(2,3,5)), dtype="float64")
    dy = xp.asarray(np.random.default_rng(2).normal(size=x.shape), dtype="float64")
    _, cache = layer.forward(x)
    dx = layer.backward(dy, cache)

    v = xp.asarray(np.random.default_rng(3).normal(size=x.shape), dtype="float64")
    v /= xp.sqrt(xp.sum(v*v))
    eps = 1e-6

    def objective(z):
        out, _ = layer.forward(z)
        return float(xp.sum(out*dy))

    fd = (objective(x+eps*v)-objective(x-eps*v))/(2*eps)
    an = float(xp.sum(dx*v))
    rel = abs(fd-an)/(abs(fd)+abs(an)+1e-12)
    assert rel < 1e-7


def test_rmsnorm_output_dtype_hint_preserves_reference_semantics_without_fusion():
    """The optimization hint must not change the portable/reference path."""
    layer = RMSNorm(8, eps=1e-6, dtype="float32")
    x = xp.asarray(np.random.default_rng(7).normal(size=(2, 4, 8)), dtype="float32")
    y_default, cache_default = layer.forward(x)
    y_hint, cache_hint = layer.forward(x, output_dtype="float16")
    assert y_hint.dtype == y_default.dtype
    np.testing.assert_allclose(y_hint, y_default, rtol=0, atol=0)
    np.testing.assert_allclose(cache_hint["inv_rms"], cache_default["inv_rms"], rtol=0, atol=0)
