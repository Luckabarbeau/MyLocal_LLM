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
