"""Direct CUDA wgrad accumulation for Model D's packed FFNs."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream, asnumpy, xp
from mini_llm.blocks.packed_dense_ffn import PackedDenseFFN


def test_cuda_tuned_model_d_backward_accumulates_twice(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip or xp.cuda.Device().compute_capability != '120':
        pytest.skip('requires CUDA SM120')
    import ctypes
    from unittest.mock import Mock
    from mini_llm.ops import cublaslt_ffn as lt

    try:
        lib = ctypes.CDLL('libcublasLt.so.13')
    except OSError:
        pytest.skip('requires CUDA 13 cuBLASLt')
    lib.cublasLtGetVersion.restype = ctypes.c_size_t
    if lib.cublasLtGetVersion() != 130800:
        pytest.skip('not the tuned cuBLASLt version')
    for flag in ('MINI_LLM_FUSED_SWIGLU', 'MINI_LLM_FUSED_SWIGLU_STRICT',
                 'MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD', 'MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD',
                 'MINI_LLM_MODEL_D_FUSED_PACKED_SWIGLU', 'MINI_LLM_MODEL_D_TUNED_FFN_BACKWARD'):
        monkeypatch.setenv(flag, '1')
    plans = lt._plans(xp.cuda.runtime.getDevice())
    assert plans is not None
    calls = tuple(Mock(wraps=plan) for plan in plans)
    monkeypatch.setattr(lt, '_plans', lambda device: calls)
    layer = PackedDenseFFN(1024, 6144, .02, .003, RandomStream(719), dtype='bfloat16', chunk_tokens=4096)
    assert layer.tuned_backward
    rng = np.random.default_rng(719)
    x, dy = [xp.asarray(rng.standard_normal((4096, 1024), dtype=np.float32)) for _ in range(2)]
    x = x.astype('bfloat16')
    _, tape = layer.forward(x)
    args = (x, tape['gate_up'], layer.W_down.data, layer.W_gate_up.grad)
    assert lt.backward_plans(x[:-1], *args) is None
    assert lt.backward_plans(x[:, ::-1], *args) is None

    def run(tuned):
        layer.tuned_backward = tuned
        layer.zero_grad()
        values = []
        for upstream in (dy, dy * .375):
            y, cache = layer.forward(x)
            dx = layer.backward(upstream, cache, consume_cache=True)
            values.extend((y, dx, *(p.grad.copy() for p in layer.parameters())))
        return values

    baseline = run(False)
    actual = run(True)
    assert [call.call_count for call in calls] == [2, 2]
    for got, want in zip(actual, baseline):
        assert bool(xp.all(got == want))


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
@pytest.mark.parametrize('fused', ('0', '1'))
def test_cuda_packed_swiglu_gradients_match_unpacked(rows, fused, monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU', '1')
    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU_STRICT', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_FUSED_PACKED_SWIGLU', fused)
    monkeypatch.setenv('MINI_LLM_MODEL_D_DIRECT_FFN_TILE_OUTPUT', fused)
    rng = np.random.default_rng(441)
    x, dy = (xp.asarray(rng.normal(size=(rows, 16)).astype(np.float32)).astype('bfloat16')
             for _ in range(2))
    ffn = PackedDenseFFN(16, 32, .08, .07, RandomStream(441), dtype='bfloat16', chunk_tokens=64)
    y, cache = ffn.forward(x)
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
    ffn.fused_packed_swiglu = False
    ffn.direct_tile_output = False
    np.testing.assert_array_equal(asnumpy(y), asnumpy(ffn.forward(x, return_cache=False)))
    for _ in range(2):
        expected = asnumpy(ffn.backward(dy, cache))
    np.testing.assert_array_equal(actual, expected)
    for gradient, p in zip(gradients, ffn.parameters()):
        np.testing.assert_array_equal(gradient, asnumpy(p.grad))


@pytest.mark.parametrize('fused', ('0', '1'))
def test_cuda_consuming_single_tile_reuses_projection_with_equal_gradients(monkeypatch, fused):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    for flag in ('MINI_LLM_FUSED_SWIGLU', 'MINI_LLM_FUSED_SWIGLU_STRICT',
                 'MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD', 'MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD'):
        monkeypatch.setenv(flag, '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_FUSED_PACKED_SWIGLU', fused)
    rng = np.random.default_rng(771)
    x, dy = (xp.asarray(rng.normal(size=(64, 16)).astype(np.float32)).astype('bfloat16')
             for _ in range(2))
    ffn = PackedDenseFFN(16, 32, .08, .07, RandomStream(773), dtype='bfloat16', chunk_tokens=64)
    for rows in (None, xp.arange(0, 64, 2, dtype=xp.int32)):
        ffn.zero_grad()
        _, reference = ffn.forward(x, active_rows=rows)
        dx = asnumpy(ffn.backward(dy, reference))
        gradients = [asnumpy(p.grad).copy() for p in ffn.parameters()]
        ffn.zero_grad()
        _, scratch = ffn.forward(x, active_rows=rows)
        packed = scratch['gate_up']
        np.testing.assert_array_equal(asnumpy(ffn.backward(dy, scratch, consume_cache=True)), dx)
        assert 'gate_up' not in scratch
        assert bool(xp.any(packed != reference['gate_up']))
        for expected, p in zip(gradients, ffn.parameters()):
            np.testing.assert_array_equal(asnumpy(p.grad), expected)


@pytest.mark.parametrize('fused', (False, True))
@pytest.mark.parametrize('limited', (False, True))
def test_cuda_retained_tiles_match_replay_with_compaction(fused, limited, monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    for flag in ('MINI_LLM_FUSED_SWIGLU', 'MINI_LLM_FUSED_SWIGLU_STRICT',
                 'MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD', 'MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD'):
        monkeypatch.setenv(flag, '1')
    rng = np.random.default_rng(271)
    x, dy = (xp.asarray(rng.normal(size=(131, 16)).astype(np.float32)).astype('bfloat16')
             for _ in range(2))
    rows = xp.arange(x.shape[0], dtype=xp.int32)
    rows = rows[rows % 4 != 3]
    ffn = PackedDenseFFN(16, 32, .08, .07, RandomStream(272), dtype='bfloat16', chunk_tokens=64)
    want, original = ffn.forward(x, active_rows=rows)
    expected_dx = asnumpy(ffn.backward(dy, original))
    grads = [asnumpy(p.grad).copy() for p in ffn.parameters()]
    ffn.zero_grad()
    ffn.fused_packed_swiglu = fused
    actual, cache = ffn.forward(x, active_rows=rows, retain_tiled_gate_up=not limited,
                                tiled_gate_up_budget_bytes=64 * 64 * x.dtype.itemsize if limited else 0)
    retained = cache['tiled_gate_up']
    assert [None if a is None else a.shape[0] for a in retained] == [64, None if limited else rows.size - 64]
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(want))
    np.testing.assert_array_equal(asnumpy(ffn.backward(dy, cache)), expected_dx)
    assert 'tiled_gate_up' not in cache and all(a is None for a in retained)
    for reference, p in zip(grads, ffn.parameters()):
        np.testing.assert_array_equal(reference, asnumpy(p.grad))
