import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='requires CUDA/CuPy')


@pytest.mark.parametrize('kind,scale_offsets', [
    ('Q4_K', (0, 2)), ('Q5_K', (0, 2)), ('Q6_K', (208,)),
    ('Q8_0', (0,)), ('IQ4_NL', (0,)), ('IQ4_XS', (0,)), ('BF16', ()),
])
def test_packed_projection_matches_declared_operand_policy(kind, scale_offsets):
    import cupy as cp
    from mini_llm.ops.packed_prefill_gemm import PackedPrefillGemm
    from mini_llm.ops.quantized_weight import BLOCK_FORMATS, PackedGGUFWeight

    rng = np.random.default_rng(23118)
    t, n, k = 19, 17, 256
    x = rng.normal(0, .5, (t, k)).astype(np.float32)

    def bf16_bits(a):
        b = a.view(np.uint32)
        return ((b + 0x7fff + ((b >> 16) & 1)) >> 16).astype(np.uint16)

    def bf16_values(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32)

    if kind == 'BF16':
        raw = bf16_bits(rng.normal(0, .1, (n, k)).astype(np.float32)).view(np.uint8)
        weight = bf16_values(raw.view(np.uint16))
        lhs = bf16_values(bf16_bits(x))
    else:
        qk, qb = BLOCK_FORMATS[kind]
        raw = rng.integers(0, 256, (n*k//qk, qb), dtype=np.uint8)
        for offset in scale_offsets:
            raw[:, offset:offset+2] = np.float16(1/1024).tobytes()[0], np.float16(1/1024).tobytes()[1]
        weight = PackedGGUFWeight(raw.ravel(), (n, k), kind).dequantize_reference().astype(np.float16)
        lhs = x.astype(np.float16).astype(np.float32)
    with cp.cuda.Stream(non_blocking=True):
        payload = cp.asarray(raw.ravel())
        hidden = cp.asarray(x)
        out = cp.empty((t, n), dtype=cp.float32)
        with PackedPrefillGemm(activation_elements=t*k, weight_bytes=n*k*2) as gemm:
            if kind != 'BF16':
                np.testing.assert_array_equal(gemm.unpack(payload, (n, k), kind).get(), weight)
            other = cp.empty_like(out)
            gemm.project_group_into(hidden, ((payload, kind, out), (payload, kind, other)))
            actual = out.get()
            np.testing.assert_array_equal(other.get(), actual)
            gemm.project_into(-hidden, payload, kind, other)
            np.testing.assert_allclose(other.get(), -actual, atol=2e-6, rtol=2e-5)
    expected = (lhs.astype(np.float64) @ weight.astype(np.float64).T).astype(np.float32)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)


def test_rejects_unbounded_unpack_and_stream_mismatch():
    import cupy as cp
    from mini_llm.ops.packed_prefill_gemm import PackedPrefillGemm

    with cp.cuda.Stream(non_blocking=True):
        raw = cp.zeros(210, cp.uint8)
        with PackedPrefillGemm(activation_elements=256, weight_bytes=510) as gemm:
            with pytest.raises(ValueError, match='bounded FP16'):
                gemm.unpack(raw, (1, 256), 'Q6_K')
            with cp.cuda.Stream(non_blocking=True), pytest.raises(RuntimeError, match='device/stream'):
                gemm.unpack(raw, (1, 256), 'Q6_K')
        with pytest.raises(RuntimeError, match='closed'):
            gemm.unpack(raw, (1, 256), 'Q6_K')
