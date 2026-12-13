"""CUDA parity for Model C's runtime-length attention launch policy."""

import pytest

from mini_llm.backend import BACKEND_NAME, xp


def _close(observed, expected):
    delta = observed - expected
    assert float(xp.max(xp.abs(delta))) < 4e-4
    # Runtime bounds change code generation before BF16 dot operands are
    # rounded. Bound the resulting small discrepancy in the FP32 gradients.
    assert float(xp.linalg.norm(delta.ravel())) <= 3e-5 * float(xp.linalg.norm(expected.ravel())) + 1e-7


@pytest.mark.parametrize('width,phase', [(193, 0), (273, 8), (329, 7)])
def test_runtime_length_matches_specialized_cuda(width, phase):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    pytest.importorskip('triton')
    from mini_llm.ops import triton_dual_resolution_dense as dense
    from mini_llm.ops import triton_dual_resolution_local as local

    docs = xp.broadcast_to(xp.arange(width, dtype=xp.int32) // 170, (3, width)).copy()
    rng = xp.random.default_rng(813)

    def states(heads):
        return tuple((.3 * rng.standard_normal((3, width, heads, 64), dtype=xp.float32)).astype('bfloat16')
                     for _ in range(3))

    def compare(forward, backward, args, kwargs):
        ref, tape = forward(*args, **kwargs)
        grads = backward(args[0], tape)
        result, tape = forward(*args, **kwargs, runtime_length=True)
        actual_grads = backward(args[0], tape)
        xp.testing.assert_allclose(result, ref, atol=2e-7, rtol=2e-6)
        for value, expected in zip(actual_grads, grads):
            _close(value, expected)

    compare(local.local_attention_forward, local.local_attention_backward, (*states(16), docs),
            dict(long_window=4096, long_heads=1))
    q, k, v = states(1)
    qpos = xp.broadcast_to(xp.arange(width, dtype=xp.int32), (3, width)).copy()
    compare(dense.forward, dense.backward, (q, k[:, phase::16], v[:, phase::16]),
            dict(scale=.125, documents=docs, sparse_stride=16, sparse_phase=phase,
                 bounded_causal=True))
    q, k, v = states(4)
    indices = xp.arange(127, width, 16)
    compare(dense.forward, dense.backward, (q, k[:, indices], v[:, indices]),
            dict(scale=.125, documents=docs, positions=qpos, block_documents=docs[:, indices],
                 block_ends=qpos[:, indices], block_valid=xp.ones((3, indices.size), dtype=bool)))


def test_model_c_tuned_global_kv_matches_legacy_launch():
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    pytest.importorskip('triton')
    from mini_llm.ops import triton_dual_resolution_dense as dense

    rng = xp.random.default_rng(413)
    width, summaries = 8193, (8193 // 128) * 8
    q = rng.standard_normal((1, width, 4, 64), dtype=xp.float32).astype('bfloat16')
    k, v = (rng.standard_normal((1, summaries, 4, 64), dtype=xp.float32).astype('bfloat16')
            for _ in range(2))
    positions = xp.arange(width, dtype=xp.int32)[None, :]
    ends = (xp.arange(summaries, dtype=xp.int32)[None, :] // 8 + 1) * 128 - 1
    y, cache = dense.forward(q, k, v, scale=.125, documents=xp.zeros_like(positions),
                             positions=positions, block_documents=xp.zeros_like(ends),
                             block_ends=ends, block_valid=xp.ones_like(ends, dtype=bool),
                             bounded_causal=True, history_block_size=128, summaries_per_block=8,
                             runtime_length=True)
    dy = rng.standard_normal(y.shape, dtype=xp.float32)
    reference = dense.backward(dy, cache)
    tuned = dense.backward(dy, cache, tune_global_kv=True)
    for actual, expected in zip(tuned, reference):
        assert bool(xp.array_equal(actual, expected))
