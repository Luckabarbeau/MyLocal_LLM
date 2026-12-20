"""Direct CUDA wgrad accumulation for Model D's packed FFNs."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream, asnumpy, xp
from mini_llm.blocks.packed_dense_ffn import PackedDenseFFN


@pytest.mark.parametrize('rows', [2048, 2176, 3072, 3456, 3840, 3968, 4096])
def test_cuda_tuned_model_d_backward_accumulates_twice(monkeypatch, rows):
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
    device = xp.cuda.runtime.getDevice()
    plans = lt._plans(device, rows)
    assert plans is not None
    calls = tuple(Mock(wraps=plan) for plan in plans)
    lookup = Mock(return_value=calls)
    monkeypatch.setattr(lt, '_plans', lookup)
    layer = PackedDenseFFN(1024, 6144, .02, .003, RandomStream(719), dtype='bfloat16', chunk_tokens=4096)
    assert layer.tuned_backward
    rng = np.random.default_rng(719)
    x, dy = [xp.asarray(rng.standard_normal((rows, 1024), dtype=np.float32)) for _ in range(2)]
    x = x.astype('bfloat16')
    _, tape = layer.forward(x)
    args = (x, tape['gate_up'], layer.W_down.data, layer.W_gate_up.grad)
    for n in (1920, rows - 1):
        assert lt.backward_plans(x[:n], x[:n], tape['gate_up'][:n], *args[2:]) is None
    assert lt.backward_plans(x[:, ::-1], *args) is None
    lookup.assert_not_called()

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
    lookup.assert_called_with(device, rows)
    assert [call.call_count for call in calls] == [2, 2]
    for got, want in zip(actual, baseline):
        assert bool(xp.all(got == want))

    pytest.importorskip('triton')
    from mini_llm.ops import triton_packed_dense_ffn as kernels
    gate_up = Mock(wraps=kernels.gate_up)
    monkeypatch.setattr(kernels, 'gate_up', gate_up)
    layer.fused_gate_up = True
    layer.fused_down_swiglu = True
    _, fused_tape = layer.forward(x)
    assert bool(xp.all(fused_tape['gate_up'] == tape['gate_up']))
    fused = run(True)
    assert gate_up.call_count == 3
    # The epilogue replaces dH, not the accumulating dWgu plan.
    assert [call.call_count for call in calls] == [2, 4]
    for got, want in zip(fused, baseline):
        assert bool(xp.all(got == want))
    layer.wide_down_backward = True
    for got, want in zip(run(True), baseline):
        assert bool(xp.all(got == want))


@pytest.mark.parametrize('rows', [1920, 2048, 3191, 3200, 4096])
def test_model_d_4k_tape_storage_only(monkeypatch, rows):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip or xp.cuda.Device().compute_capability != '120':
        pytest.skip('requires CUDA SM120')
    pytest.importorskip('triton')
    monkeypatch.setenv('MINI_LLM_SHORT_BATCH_TOKENS', '4096')
    monkeypatch.setenv('MINI_LLM_ACTIVATION_CHECKPOINT', 'none')
    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_FUSED_FFN_TAIL', '0')
    for flag in ('FUSED_PACKED_SWIGLU', 'FUSED_GATE_UP', 'DIRECT_FFN_WGRAD', 'PACKED_SWIGLU_BWD'):
        monkeypatch.setenv('MINI_LLM_MODEL_D_' + flag, '1')
    layer = PackedDenseFFN(1024, 6144, .02, .003, RandomStream(724), dtype='bfloat16')
    assert layer.bucket_4k_tape
    rng = np.random.default_rng(724)
    x, dy = [xp.asarray(rng.standard_normal((4096, 1024), dtype=np.float32)).astype('bfloat16')
             for _ in range(2)]
    active = xp.arange(rows, dtype=xp.int32) if rows < 4096 else None

    def run(bucket):
        layer.bucket_4k_tape = bucket
        layer.zero_grad()
        y, cache = layer.forward(x, active_rows=active)
        tape = cache['gate_up']
        assert tape.shape == (rows, 12288) and tape.flags.c_contiguous
        capacity = 4096 if bucket and rows >= 2048 else rows
        assert tape.data.mem.size == capacity * 12288 * 2
        saved = tape.copy()
        dx = layer.backward(dy, cache, consume_cache=True)
        return y, saved, dx, *(p.grad.copy() for p in layer.parameters())

    for actual, expected in zip(run(True), run(False)):
        assert bool(xp.all(actual == expected))


def test_cuda_full_tile_no_tape_replay(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip or xp.cuda.Device().compute_capability != '120':
        pytest.skip('requires CUDA SM120')
    pytest.importorskip('triton')
    from unittest.mock import Mock
    from mini_llm.ops import triton_packed_dense_ffn as kernels

    for flag in ('FUSED_SWIGLU', 'MODEL_D_FUSED_PACKED_SWIGLU', 'MODEL_D_FUSED_GATE_UP',
                 'MODEL_D_FUSED_GATE_UP_NO_TAPE', 'MODEL_D_DIRECT_FFN_TILE_OUTPUT'):
        monkeypatch.setenv('MINI_LLM_' + flag, '1')
    layer = PackedDenseFFN(1024, 6144, .02, .003, RandomStream(812), dtype='bfloat16')
    assert layer.fused_gate_up_no_tape
    rng = np.random.default_rng(812)
    x, dy = [xp.asarray(rng.standard_normal((4224, 1024), dtype=np.float32)).astype('bfloat16')
             for _ in range(2)]
    layer.fused_gate_up_no_tape = False
    expected, tape = layer.forward(x)
    dx = layer.backward(dy, tape)
    grads = [p.grad.copy() for p in layer.parameters()]
    layer.zero_grad()
    layer.fused_gate_up_no_tape = True
    dispatch = Mock(wraps=kernels.gate_up)
    monkeypatch.setattr(kernels, 'gate_up', dispatch)
    xp.cuda.get_current_stream().synchronize()
    with xp.cuda.Stream(non_blocking=True) as stream:
        actual, tape = layer.forward(x)
        got_dx = layer.backward(dy, tape)
    stream.synchronize()
    assert dispatch.call_count == 1 and not dispatch.call_args.kwargs['store_packed']
    assert bool(xp.all(actual == expected)) and bool(xp.all(got_dx == dx))
    for p, want in zip(layer.parameters(), grads):
        assert bool(xp.all(p.grad == want))


def test_cuda_fused_ffn_nonblocking_stream():
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip or xp.cuda.Device().compute_capability != '120':
        pytest.skip('requires CUDA SM120')
    pytest.importorskip('triton')
    from mini_llm.ops import triton_packed_dense_ffn as kernels

    layer = PackedDenseFFN(1024, 6144, .02, .003, RandomStream(721), dtype='bfloat16', chunk_tokens=4096)
    rng = np.random.default_rng(721)
    x, dy = [xp.asarray(rng.standard_normal((2048, 1024), dtype=np.float32)).astype('bfloat16')
             for _ in range(2)]

    def run():
        tape, act = kernels.gate_up(x, layer.W_gate_up.data)
        rebuilt = kernels.consume_down_swiglu(dy, layer.W_down.data, tape, wide=True)
        return act, rebuilt, tape

    expected = run()
    xp.cuda.get_current_stream().synchronize()
    with xp.cuda.Stream(non_blocking=True) as stream:
        actual = run()
    stream.synchronize()
    for got, want in zip(actual, expected):
        assert bool(xp.all(got == want))


@pytest.mark.parametrize('rows', [2047, 2049, 2112, 3104, 3399, 4095])
def test_cuda_model_d_compact_tail_preserves_active_rows(monkeypatch, rows):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip or xp.cuda.Device().compute_capability != '120':
        pytest.skip('requires CUDA SM120')
    pytest.importorskip('triton')
    from unittest.mock import Mock
    from mini_llm.ops import triton_packed_dense_ffn as kernels

    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU', '1')
    for flag in ('DIRECT_FFN_WGRAD', 'PACKED_SWIGLU_BWD', 'FUSED_PACKED_SWIGLU', 'TUNED_FFN_BACKWARD',
                 'FUSED_GATE_UP', 'FUSED_DOWN_SWIGLU', 'FUSED_FFN_TAIL'):
        monkeypatch.setenv('MINI_LLM_MODEL_D_' + flag, '1')
    layer = PackedDenseFFN(1024, 6144, .02, .003, RandomStream(719), dtype='bfloat16', chunk_tokens=4096)
    assert layer.fused_ffn_tail
    rng = np.random.default_rng(719)
    indices = xp.asarray(np.sort(rng.choice(4096, rows, replace=False)).astype(np.int32))
    x, dy = [xp.asarray(rng.standard_normal((4096, 1024), dtype=np.float32)).astype('bfloat16') for _ in range(2)]
    fwd = Mock(wraps=kernels.gate_up)
    bwd = Mock(wraps=kernels.consume_down_swiglu)
    monkeypatch.setattr(kernels, 'gate_up', fwd)
    monkeypatch.setattr(kernels, 'consume_down_swiglu', bwd)

    def run(enabled):
        layer.fused_ffn_tail = enabled
        layer.zero_grad()
        y, cache = layer.forward(x, active_rows=indices)
        tape = cache['gate_up'].copy()
        reusable = layer.backward(dy, cache)
        assert bool(xp.all(cache['gate_up'] == tape))
        dx = layer.backward(dy, cache, consume_cache=True)
        return y, tape, reusable, dx, *(p.grad.copy() for p in layer.parameters())

    reference = run(False)
    actual = run(True)
    assert fwd.call_count == bwd.call_count == int(rows >= 2048)
    for got, want in zip(actual, reference):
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
