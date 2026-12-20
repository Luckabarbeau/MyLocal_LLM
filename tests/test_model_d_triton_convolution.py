"""CUDA parity of compact grouped convolution against the offset oracle."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream, asnumpy, xp
from mini_llm.ops.grouped_dynamic_convolution import GroupedDynamicCausalConvolution


@pytest.mark.parametrize('dtype,groups,width,proj,length', [
    ('float32', 3, 11, 7, 19), ('bfloat16', 16, 64, 16, 257),
    ('bfloat16', 8, 128, 16, 1),
])
def test_grouped_cuda_parity(monkeypatch, dtype, groups, width, proj, length):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    pytest.importorskip('triton')
    monkeypatch.setenv('MINI_LLM_MODEL_D_GROUPED_CONV_TRITON', '1')
    rng = np.random.default_rng(133)
    dim = groups * width
    x = xp.asarray(rng.standard_normal((2, length, dim), dtype=np.float32)).astype(dtype)
    dy = xp.asarray(rng.standard_normal(x.shape, dtype=np.float32))
    t = xp.arange(length)[None, :]
    docs = xp.broadcast_to(t // 17, x.shape[:2])
    valid = t < xp.asarray([[length], [max(0, length - 3)]])
    op = GroupedDynamicCausalConvolution(dim, groups, proj, 16, .04, RandomStream(134), 'conv', dtype)
    op.bias.data[...] = xp.asarray(rng.normal(scale=.2, size=(15, groups)).astype(np.float32))
    temporal = rng.uniform(0.05, 1.5, size=op.W_temporal.shape).astype(np.float32)
    temporal[:, ::2] *= -1
    op.W_temporal.data[...] = xp.asarray(temporal)
    assert op.triton

    def run():
        y, tape = op.forward(x, documents=docs, valid=valid)
        dx = op.backward(dy, tape)
        values = asnumpy(y), asnumpy(dx), *(asnumpy(p.grad) for p in op.parameters())
        for p in op.parameters():
            p.zero_grad()
        return values

    op.retain_rows = 2 * length - 1
    actual = run()
    op.retain_rows = 2 * length
    with monkeypatch.context() as patch:
        from mini_llm.ops import triton_grouped_dynamic_convolution as kernels
        from unittest.mock import Mock
        project = Mock(wraps=op._project)
        scores = Mock(wraps=kernels._coefficients)
        patch.setattr(op, '_project', project)
        patch.setattr(kernels, '_coefficients', scores)
        retained = run()
        assert project.call_count == scores.call_count == 1
    for got, want in zip(retained, actual):
        np.testing.assert_array_equal(got, want)
    op.triton = False
    reference = run()
    for got, want in zip(actual, reference):
        abs_error = float(np.max(np.abs(got - want)))
        rel_error = float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-8))
        assert rel_error < 4e-6, (abs_error, rel_error)
    np.testing.assert_array_equal(actual[0][:, ::17], 0)
    np.testing.assert_array_equal(actual[0][~asnumpy(valid)], 0)


@pytest.mark.parametrize('batch,length', [(1, 4096), (2, 777)])
def test_cuda_tiled_convolution_bias(monkeypatch, batch, length):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    pytest.importorskip('triton')
    from mini_llm.ops import triton_grouped_dynamic_convolution as kernels

    monkeypatch.setenv('MINI_LLM_MODEL_D_GROUPED_CONV_TRITON', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_TILED_CONV_BIAS', '1')
    op = GroupedDynamicCausalConvolution(1024, 16, 16, 16, .02, RandomStream(178), 'conv', 'bfloat16')
    assert op.triton and op.tiled_bias_grad
    op.retain_rows = batch * length
    rng = np.random.default_rng(178)
    x, dy = [xp.asarray(rng.standard_normal((batch, length, 1024), dtype=np.float32)) for _ in range(2)]
    x = x.astype('bfloat16')
    t = xp.arange(length)[None, :]
    docs = xp.broadcast_to(t // 133, (batch, length))
    valid = t < (length - 3 - xp.arange(batch)[:, None])
    y, tape = op.forward(x, documents=docs, valid=valid)
    dx = op.backward(dy, tape)
    grads = [p.grad.copy() for p in op.parameters()]
    for p in op.parameters():
        p.zero_grad()
    op.tiled_bias_grad = False
    y0, tape = op.forward(x, documents=docs, valid=valid)
    xp.testing.assert_array_equal(y, y0)
    xp.testing.assert_array_equal(dx, op.backward(dy, tape))
    for grad, p in zip(grads, op.parameters()):
        if p is op.bias:
            assert float(xp.linalg.norm(grad - p.grad) / xp.linalg.norm(p.grad)) < 4e-6
        else:
            xp.testing.assert_array_equal(grad, p.grad)

    ds = rng.standard_normal((batch * length, 15, 16), dtype=np.float32)
    device_ds = xp.asarray(ds)
    db = xp.empty((15, 16), dtype=xp.float32)
    kernels.triton_on_current_stream(kernels._bias_grad, (60,))(
        kernels._ptr(device_ds), kernels._ptr(db), ds.shape[0], 240, 256, 4, num_warps=4)
    ref = ds.sum(axis=0, dtype=np.float64)
    assert np.linalg.norm(asnumpy(db) - ref) / np.linalg.norm(ref) < 1e-6


@pytest.mark.parametrize('rows', [2048, 3840, 4096])
def test_cuda_direct_conv_dx_adds_both_paths(monkeypatch, rows):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip or xp.cuda.Device().compute_capability != '120':
        pytest.skip('requires CUDA SM120')
    from cupy import cublas
    from unittest.mock import patch

    monkeypatch.setenv('MINI_LLM_MODEL_D_GROUPED_CONV_TRITON', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_DIRECT_CONV_DX', '1')
    op = GroupedDynamicCausalConvolution(1024, 16, 16, 16, .02, RandomStream(417), 'conv', 'bfloat16')
    rng = np.random.default_rng(417)
    x, dh, dqk = [xp.asarray(rng.standard_normal((1, rows, d), dtype=np.float32)) for d in (1024, 1024, 512)]
    x = x.astype('bfloat16')
    with xp.cuda.Stream(non_blocking=False) as stream:
        with patch.object(cublas, 'gemm', wraps=cublas.gemm) as submit:
            actual = op._projection_backward(x, dh.copy(), dqk, False)
            assert submit.call_count == int(rows != 3840)
        op.direct_conv_dx = False
        expected = op._projection_backward(x, dh.copy(), dqk, False)
    stream.synchronize()
    xp.testing.assert_array_equal(actual, expected)
    assert not bool(xp.any(op.W_qk.grad))


@pytest.mark.parametrize('fused', [False, True])
def test_cuda_grouped_conv_nonblocking_stream(fused):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    pytest.importorskip('triton')
    from unittest.mock import patch
    from mini_llm.ops import triton_grouped_dynamic_convolution as kernels

    rng = np.random.default_rng(315)
    h, dy, qk, bias, temporal = [xp.asarray(rng.standard_normal(shape, dtype=np.float32))
                                 for shape in ((1, 2048, 1024), (1, 2048, 1024),
                                               (1, 2048, 2, 16, 16), (15, 16), (15, 1024))]
    h, qk = h.astype('bfloat16'), qk.astype('bfloat16')
    rows = xp.arange(2048, dtype=xp.int32)[None, :]
    args = (qk, bias, temporal, rows // 109, rows % 53 != 7, .25, .125)

    def run():
        dw = xp.zeros_like(temporal)
        y, a = kernels.forward(h, *args, return_coefficients=True)
        grads = kernels.backward(h, dy, *args, coefficients=a, temporal_grad=dw,
                                 tiled_bias_grad=True, fused_temporal_grad=fused)
        return y, *grads, dw

    expected = run()
    xp.cuda.get_current_stream().synchronize()
    with xp.cuda.Stream(non_blocking=True) as stream:
        with patch.object(kernels, 'triton_on_current_stream', wraps=kernels.triton_on_current_stream) as launch:
            actual = run()
    stream.synchronize()
    dispatched = [call.args[0] for call in launch.call_args_list]
    required = (kernels._delta_temporal,) if fused else (kernels._delta, kernels._temporal_partials)
    for kernel in (*required, kernels._qk_grad, kernels._bias_grad):
        assert kernel in dispatched
    for got, want in zip(actual, expected):
        xp.testing.assert_array_equal(got, want)


@pytest.mark.parametrize('batch,length', [(1, 4096), (3, 1280), (2, 777)])
def test_cuda_fused_temporal_grad(monkeypatch, batch, length):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    pytest.importorskip('triton')
    from unittest.mock import patch
    from mini_llm.ops import triton_grouped_dynamic_convolution as kernels

    monkeypatch.setenv('MINI_LLM_MODEL_D_GROUPED_CONV_TRITON', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_FUSED_TEMPORAL_GRAD', '1')
    op = GroupedDynamicCausalConvolution(1024, 16, 16, 16, .02, RandomStream(313), 'conv', 'bfloat16')
    assert op.triton and op.fused_temporal_grad
    op.retain_rows = batch * length
    rng = np.random.default_rng(314)
    x, dy = [xp.asarray(rng.standard_normal((batch, length, 1024), dtype=np.float32)) for _ in range(2)]
    x = x.astype('bfloat16')
    t = xp.arange(length)[None, :]
    valid = (t < length - xp.arange(batch)[:, None] - 1) & (t % 53 != 7)
    docs = xp.broadcast_to(t // 111, (batch, length))
    _, tape = op.forward(x, documents=docs, valid=valid)
    op.fused_temporal_grad = False
    dx = op.backward(dy, tape)
    ref = [p.grad.copy() for p in op.parameters()]
    for p in op.parameters():
        p.zero_grad()
    op.fused_temporal_grad = True
    with patch.object(kernels, 'triton_on_current_stream', wraps=kernels.triton_on_current_stream) as launch:
        xp.testing.assert_array_equal(op.backward(dy, tape), dx)
        used = any(call.args[0] is kernels._delta_temporal for call in launch.call_args_list)
        assert used == (length != 777)
    for p, grad in zip(op.parameters(), ref):
        if p is op.W_temporal:
            assert float(xp.linalg.norm(p.grad - grad) / xp.linalg.norm(grad)) < 1e-6
        else:
            xp.testing.assert_array_equal(p.grad, grad)
