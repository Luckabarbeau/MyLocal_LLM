"""Direct CUDA wgrad accumulation for Model D's packed FFNs."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream, asnumpy, xp
from mini_llm.blocks.packed_dense_ffn import PackedDenseFFN


def test_cuda_packed_wgrad_fp32_accumulation(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.ops.cublas_fp16_gemm import bf16_wgrad_accumulate, prepare_fp16_gemm_context

    rng = np.random.default_rng(214)
    x = xp.asarray(rng.normal(size=(128, 16)).astype(np.float32)).astype('bfloat16')
    dy = xp.asarray(rng.normal(size=(128, 32)).astype(np.float32)).astype('bfloat16')
    out = xp.full((16, 32), .5, dtype=xp.float32)
    ctx = prepare_fp16_gemm_context(xp.cuda.get_current_stream())
    for step in (1, 2):
        bf16_wgrad_accumulate(x, dy, out, context=ctx)
        reference = asnumpy(x).astype(np.float64).T @ asnumpy(dy).astype(np.float64)
        np.testing.assert_allclose(asnumpy(out), .5 + step * reference, rtol=2e-5, atol=3e-5)

    monkeypatch.setenv('MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD', '1')
    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU', '1')
    ffn = PackedDenseFFN(16, 32, .08, .07, RandomStream(215), dtype='bfloat16', chunk_tokens=64)
    assert ffn.direct_wgrad
    y, cache = ffn.forward(x)
    dx = ffn.backward(x, cache)
    gradients = [asnumpy(p.grad) for p in ffn.parameters()]
    ffn.zero_grad()
    ffn.direct_wgrad = False
    np.testing.assert_array_equal(asnumpy(y), asnumpy(ffn.forward(x, return_cache=False)))
    np.testing.assert_array_equal(asnumpy(dx), asnumpy(ffn.backward(x, cache)))
    for actual, p in zip(gradients, ffn.parameters()):
        expected = asnumpy(p.grad)
        assert np.linalg.norm(actual - expected) / np.linalg.norm(actual) < .003


@pytest.mark.parametrize('rows', (48, 128))
def test_cuda_packed_swiglu_gradients_match_unpacked(rows, monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU', '1')
    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU_STRICT', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD', '1')
    rng = np.random.default_rng(441)
    x, dy = (xp.asarray(rng.normal(size=(rows, 16)).astype(np.float32)).astype('bfloat16')
             for _ in range(2))
    ffn = PackedDenseFFN(16, 32, .08, .07, RandomStream(441), dtype='bfloat16', chunk_tokens=64)
    _, cache = ffn.forward(x)
    assert ('gate_up' in cache) == (rows <= ffn.chunk_tokens)
    if 'gate_up' in cache:
        original_gate_up = asnumpy(cache['gate_up']).copy()
    assert ffn.packed_swiglu_bwd
    for _ in range(2):
        actual = asnumpy(ffn.backward(dy, cache))
    gradients = [asnumpy(p.grad).copy() for p in ffn.parameters()]
    if 'gate_up' in cache:
        np.testing.assert_array_equal(asnumpy(cache['gate_up']), original_gate_up)
    ffn.zero_grad()
    ffn.packed_swiglu_bwd = False
    for _ in range(2):
        expected = asnumpy(ffn.backward(dy, cache))
    np.testing.assert_array_equal(actual, expected)
    for gradient, p in zip(gradients, ffn.parameters()):
        np.testing.assert_array_equal(gradient, asnumpy(p.grad))
