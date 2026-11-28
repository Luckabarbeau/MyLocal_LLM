"""Multirow packed Q8 projections preserve the established row-dot bit graph."""
import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='CuPy required')


@pytest.mark.parametrize('kind', ['IQ2_S', 'IQ3_S', 'IQ3_XXS', 'IQ4_NL', 'IQ4_XS',
                                  'Q2_0', 'Q4_K', 'Q5_K', 'Q6_K', 'Q8_0'])
@pytest.mark.parametrize('rows', [1, 3, 4, 5, 17, 1023])
def test_multirow_is_bitwise_row_dot(monkeypatch, kind, rows):
    from mini_llm.ops.quantized_weight import BLOCK_FORMATS, PackedGGUFWeight
    from mini_llm.ops.quantized_linear import packed_to_device
    from mini_llm.ops import mixed_q8_gpu
    qk, qb = BLOCK_FORMATS[kind]
    rng = np.random.default_rng(5221)
    n, k = 129, 2560
    raw = rng.integers(0, 256, (n*k//qk, qb), np.uint8)
    scale = np.frombuffer(np.float16(1/1024).tobytes(), np.uint8)
    raw[:, :2] = scale
    if kind in ('Q4_K', 'Q5_K'):
        raw[:, 2:4] = scale
    if kind == 'Q6_K':
        raw[:, -2:] = scale
    weight = packed_to_device(PackedGGUFWeight(raw, (n, k), kind))
    x = xp.asarray(rng.normal(0, .1, (rows, k)).astype(np.float32))
    from mini_llm.ops.q8_1_gpu import quantize_q8_1
    packed = quantize_q8_1(x)
    monkeypatch.setenv('MINI_LLM_Q8_ROW_TILE', '1')
    expected = asnumpy(mixed_q8_gpu.linear_packed(packed, weight))
    monkeypatch.setenv('MINI_LLM_Q8_ROW_TILE', '4')
    ready = xp.cuda.get_current_stream().record()
    with xp.cuda.Stream(non_blocking=True) as stream:
        stream.wait_event(ready)
        result = asnumpy(mixed_q8_gpu.linear_packed(packed, weight))
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))


def test_q6_scratch_is_one_bounded_byte_per_weight(monkeypatch):
    from mini_llm.ops import mixed_q8_gpu
    from mini_llm.ops.quantized_weight import PackedGGUFWeight
    from mini_llm.ops.quantized_linear import packed_to_device
    n, k = 5120, 2560
    raw = np.zeros((n*k//256, 210), np.uint8)
    raw[:, -2:] = np.frombuffer(np.float16(.01).tobytes(), np.uint8)
    weight = packed_to_device(PackedGGUFWeight(raw, (n, k), 'Q6_K'))
    scratch = []
    empty = xp.empty
    def allocation(shape, dtype=float, *args, **kwargs):
        if np.dtype(dtype) == np.dtype(np.int32) and len(shape) == 3:
            scratch.append(int(np.prod(shape))*4)
        return empty(shape, dtype, *args, **kwargs)
    monkeypatch.setattr(xp, 'empty', allocation)
    monkeypatch.setenv('MINI_LLM_Q8_ROW_TILE', '4')
    x = xp.ones((17, k), xp.float32)
    for _ in range(3):
        value = mixed_q8_gpu.linear(x, weight)
    xp.cuda.get_current_stream().synchronize()
    assert bool(xp.isfinite(value).all())
    assert scratch == [n*k]*3 and max(scratch) <= 64*1024**2


def test_singleton_never_uses_multirow_kernel(monkeypatch):
    from mini_llm.ops import mixed_q8_gpu
    from mini_llm.ops.quantized_linear import packed_to_device
    from test_qwen4exp_chunked_prefill import gpu_packed
    weight = packed_to_device(gpu_packed('IQ3_S', 640, 2560, 911))
    module = mixed_q8_gpu.module
    names = []
    class ModuleView:
        def __init__(self, real):
            self.real = real
        def get_function(self, name):
            names.append(name)
            return self.real.get_function(name)
    monkeypatch.setattr(mixed_q8_gpu, 'module', lambda *args: ModuleView(module(*args)))
    monkeypatch.setenv('MINI_LLM_Q8_ROW_TILE', '4')
    mixed_q8_gpu.linear(xp.zeros((1, 2560), xp.float32), weight)
    assert len(names) == 1 and names[0].startswith('q8_linear<')
