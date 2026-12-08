import numpy as np
import pytest
from mini_llm.backend import BACKEND_NAME, xp
from mini_llm.ops.loss import cross_entropy_forward, cross_entropy_backward


def test_cross_entropy_backward_direction():
    logits = xp.asarray(np.random.default_rng(21).normal(size=(2,3,5)), dtype="float64")
    targets = xp.asarray([[1,2,3],[0,4,1]], dtype="int64")
    _, cache = cross_entropy_forward(logits, targets)
    grad = cross_entropy_backward(cache)

    v = xp.asarray(np.random.default_rng(22).normal(size=logits.shape), dtype="float64")
    v /= xp.sqrt(xp.sum(v*v))
    eps = 1e-6

    lp, _ = cross_entropy_forward(logits+eps*v, targets)
    lm, _ = cross_entropy_forward(logits-eps*v, targets)
    fd = (lp-lm)/(2*eps)
    an = float(xp.sum(grad*v))
    rel = abs(fd-an)/(abs(fd)+abs(an)+1e-12)
    assert rel < 1e-7


def test_cross_entropy_fp16_workspace_matches_reference():
    rng = np.random.default_rng(123)
    logits_np = rng.normal(size=(3, 4, 17)).astype(np.float16)
    targets_np = rng.integers(0, 17, size=(3, 4), dtype=np.int64)

    logits = xp.asarray(logits_np)
    targets = xp.asarray(targets_np)
    loss, cache = cross_entropy_forward(logits, targets)
    grad = cross_entropy_backward(cache)

    z = logits_np.astype(np.float32).reshape(-1, 17)
    t = targets_np.reshape(-1)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shift)
    probs = exp_z / np.sum(exp_z, axis=-1, keepdims=True)
    expected_loss = np.mean(
        np.log(np.sum(exp_z, axis=-1)) - z_shift[np.arange(len(t)), t]
    )
    expected_grad = probs
    expected_grad[np.arange(len(t)), t] -= 1.0
    expected_grad /= len(t)
    expected_grad = expected_grad.reshape(logits_np.shape).astype(np.float32)

    # Loss and dL/dlogits stay in FP32 even when model logits are FP16.
    # This avoids throwing away information before dynamic/static loss scaling.
    assert abs(loss - float(expected_loss)) < 1e-5
    assert grad.dtype == xp.float32
    np.testing.assert_allclose(
        np.asarray(grad), expected_grad, rtol=2e-5, atol=2e-7
    )


def test_cross_entropy_fp16_cache_reuses_single_probability_workspace():
    logits = xp.asarray(np.zeros((2, 3, 11), dtype=np.float16))
    targets = xp.asarray(np.zeros((2, 3), dtype=np.int64))
    _, cache = cross_entropy_forward(logits, targets)
    assert "probs_f32" in cache
    assert cache["probs_f32"].dtype == "float32"
    assert "shifted" not in cache
    assert "exp_logits" not in cache


def test_cross_entropy_fp16_backward_preserves_tiny_non_target_gradients():
    # Match the production microbatch scale: 8 * 512 = 4096 tokens. With a
    # 16k vocabulary, typical non-target CE gradients are ~1.5e-8, which
    # underflow if dL/dlogits is cast to FP16 before trainer loss scaling.
    n = 4096
    vocab = 16384
    logits = xp.asarray(np.zeros((n, 1, vocab), dtype=np.float16))
    targets = xp.asarray(np.zeros((n, 1), dtype=np.int64))

    _, cache = cross_entropy_forward(logits, targets)
    grad = cross_entropy_backward(cache)

    grad_np = np.asarray(grad)
    assert grad.dtype == xp.float32
    assert np.isfinite(grad_np).all()

    # A representative non-target gradient must survive and remain positive.
    expected_non_target = 1.0 / (vocab * n)
    assert grad_np[0, 0, 1] > 0.0
    np.testing.assert_allclose(
        grad_np[0, 0, 1], expected_non_target, rtol=2e-5, atol=1e-12
    )

    # Softmax cross-entropy gradients should sum to approximately zero per row.
    row_sums = grad_np[:, 0, :].sum(axis=-1)
    np.testing.assert_allclose(row_sums, 0.0, atol=2e-10)


def test_bfloat16_cross_entropy_uses_compact_bf16_cache_and_gradient():
    """BF16 keeps stable FP32 math but stores full-vocab state in BF16."""
    import ml_dtypes
    from mini_llm.ops.loss import cross_entropy_forward, cross_entropy_backward

    logits = xp.zeros((2, 4, 16), dtype=ml_dtypes.bfloat16)
    targets = xp.zeros((2, 4), dtype="int64")
    loss, cache = cross_entropy_forward(logits, targets)
    grad = cross_entropy_backward(cache)

    assert "probs_bf16" not in cache  # backward consumes/reuses the cache buffer
    assert str(np.dtype(grad.dtype)).lower() == "bfloat16"
    assert bool(xp.all(xp.isfinite(grad)))
    assert loss > 0.0

    grad_f32 = np.asarray(grad, dtype=np.float32)
    expected_target = (1.0 / 16.0 - 1.0) / 8.0
    expected_other = (1.0 / 16.0) / 8.0
    np.testing.assert_allclose(grad_f32[0, 0, 0], expected_target, rtol=1e-2, atol=1e-4)
    np.testing.assert_allclose(grad_f32[0, 0, 1], expected_other, rtol=1e-2, atol=1e-4)


def test_bfloat16_cross_entropy_cache_is_half_fp32_size_before_backward():
    import ml_dtypes

    logits = xp.zeros((4, 8, 257), dtype=ml_dtypes.bfloat16)
    targets = xp.zeros((4, 8), dtype="int64")
    _, cache = cross_entropy_forward(logits, targets)

    assert "probs_bf16" in cache
    probs = cache["probs_bf16"]
    assert str(np.dtype(probs.dtype)).lower() == "bfloat16"
    assert probs.nbytes == logits.size * 2
    assert probs.nbytes * 2 == logits.size * 4


def test_bfloat16_cross_entropy_can_reuse_logits_storage(monkeypatch):
    """0055A in-place BF16 CE should avoid a second full-vocab BF16 buffer."""
    import ml_dtypes

    monkeypatch.setenv("MINI_LLM_INPLACE_BF16_CE", "1")
    logits = xp.asarray(
        np.random.default_rng(140).normal(size=(2, 3, 17)).astype(np.float32),
        dtype=ml_dtypes.bfloat16,
    )
    targets = xp.asarray([[1, 2, 3], [4, 5, 6]], dtype="int64")
    original_shape = logits.shape

    _, cache = cross_entropy_forward(logits, targets)
    probs = cache["probs_bf16"]
    assert cache.get("inplace_bf16_ce") is True
    assert probs.size == logits.size
    assert bool(xp.shares_memory(probs, logits))

    grad = cross_entropy_backward(cache)
    assert bool(xp.shares_memory(grad, logits))
    assert bool(xp.all(xp.isfinite(grad)))


def test_0056_chunked_loss_and_recomputed_grad_match_bf16_cache_path():
    import ml_dtypes
    from mini_llm.ops.loss import (
        chunked_bf16_cross_entropy_loss,
        chunked_bf16_cross_entropy_grad_inplace,
    )

    rng = np.random.default_rng(141)
    logits_np = rng.normal(size=(7, 31)).astype(np.float32)
    targets_np = rng.integers(0, 31, size=(7,), dtype=np.int64)

    logits_ref = xp.asarray(logits_np, dtype=ml_dtypes.bfloat16)
    logits_new = logits_ref.copy()
    targets = xp.asarray(targets_np, dtype="int64")

    loss_ref, cache = cross_entropy_forward(logits_ref.copy(), targets)
    grad_ref = cross_entropy_backward(cache)

    loss_new = chunked_bf16_cross_entropy_loss(
        logits_new, targets, normalizer_count=7.0
    )
    grad_new = chunked_bf16_cross_entropy_grad_inplace(
        logits_new, targets, normalizer_count=7.0
    )

    assert abs(float(loss_new) - float(loss_ref)) < 2e-3
    np.testing.assert_allclose(
        np.asarray(grad_new, dtype=np.float32),
        np.asarray(grad_ref, dtype=np.float32),
        rtol=1e-2,
        atol=2e-4,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("use_mask", [False, True])
def test_streamed_bf16_tile_matches_separate_ce_passes(monkeypatch, use_mask):
    if BACKEND_NAME != "cupy":
        pytest.skip("requires the native GPU backend")
    monkeypatch.setenv("MINI_LLM_FUSED_BF16_CE", "1")
    monkeypatch.setenv("MINI_LLM_FUSED_BF16_CE_STRICT", "1")
    from mini_llm.ops.loss import (
        chunked_bf16_cross_entropy_loss, chunked_bf16_cross_entropy_grad_inplace,
    )

    rng = np.random.default_rng(163)
    logits = xp.asarray(rng.normal(size=(11, 32768)), dtype="bfloat16")
    # Vary the target's owning lane and include both ends of the vocabulary.
    targets = xp.asarray([0, 31, 32, 99, 255, 256, 1009, 1234, 32501, 32766, 32767])
    kwargs = dict(loss_mask=xp.asarray([1, 0, 1, .25, 1, .5, 1, 1, 0, 1, 1])
                  if use_mask else None, normalizer_count=137.5)
    reference_loss = chunked_bf16_cross_entropy_loss(logits, targets, **kwargs)
    reference_grad = chunked_bf16_cross_entropy_grad_inplace(
        logits.copy(), targets, grad_scale=.125, **kwargs,
    )
    grad, loss = chunked_bf16_cross_entropy_grad_inplace(
        logits, targets, grad_scale=.125, return_loss=True, **kwargs,
    )
    assert grad.data.ptr == logits.data.ptr
    assert float(loss) == float(reference_loss)
    xp.testing.assert_array_equal(grad.view(xp.uint16), reference_grad.view(xp.uint16))


@pytest.mark.parametrize("cache_logits,frozen", [("0", False), ("1", False), ("1", True)])
def test_streamed_lm_head_matches_two_pass_loss_and_gradients(monkeypatch, cache_logits, frozen):
    from mini_llm.config import ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel

    monkeypatch.setenv("MINI_LLM_LM_HEAD_CACHE_LOGITS", cache_logits)
    monkeypatch.setenv("MINI_LLM_LM_HEAD_CACHE_LOGITS_MAX_ROWS", "0")
    monkeypatch.setenv("MINI_LLM_FUSED_BF16_CE", "1")
    monkeypatch.setenv("MINI_LLM_FUSED_BF16_CE_STRICT", "1")
    dtype = "bfloat16" if BACKEND_NAME == "cupy" else "float32"
    model = DecoderLanguageModel(ModelConfig(
        d_model=32, d_ff=64, n_layers=1, n_q_heads=4, n_kv_heads=2, d_head=8,
        context_length=16, tokenizer_vocab_size=257, tie_embeddings=True, dtype=dtype,
    ), rng_seed=11, dtype=dtype)
    head = xp.asarray(np.random.default_rng(6).normal(size=(2, 9, 32)), dtype=dtype)
    targets = np.arange(18).reshape(2, 9) + 17
    mask = np.ones((2, 9), dtype=np.float32)
    mask[:, -2:] = (0.0, 0.5)
    weight = model.output_proj.W
    weight.grad[...] = .25  # Test accumulation into an existing transpose view.
    args = dict(chunk_tokens=7, loss_mask=mask)
    grad_args = dict(grad_scale=.125, frozen_output_projection=frozen)

    expected_loss, cache = model.chunked_lm_head_loss_forward(
        head, targets, return_device_loss=True, **args,
    )
    assert (cache["logits_chunks"] is not None) == (cache_logits == "1")
    expected_dx = model.chunked_lm_head_backward(cache, **grad_args)
    expected_grad = weight.grad.copy()
    weight.grad[...] = .25
    loss, dx = model.chunked_lm_head_loss_and_backward(
        head, targets, normalizer_count=float(mask.sum()), **args, **grad_args,
    )
    assert float(loss) == float(expected_loss)
    xp.testing.assert_array_equal(dx, expected_dx)
    xp.testing.assert_array_equal(weight.grad, expected_grad)
    if frozen:
        assert bool(xp.all(weight.grad == .25))
