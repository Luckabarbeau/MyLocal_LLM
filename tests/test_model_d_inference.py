from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.backend import asnumpy, xp
from mini_llm.inference_model import InferenceModel


class _Pair:
    """Stand-in for the ModelDPair decode contract, independent of training integration."""

    def __init__(self, scale):
        self.scale = scale

    def decode_one(self, x, position, cache=None):
        assert x.shape == (2, 1, 2)
        if cache is None:
            cache = SimpleNamespace(owner=self, next_position=0, previous=0)
        assert cache.owner is self and cache.next_position == position
        residual = x + self.scale * cache.previous
        cache.previous = x
        cache.next_position += 1
        return residual, cache


def test_model_d_serving_uses_pair_caches_for_prefill_decode_and_reset():
    config = SimpleNamespace(
        is_model_d=True, dtype="float32", attention_layers=None,
        dual_resolution=SimpleNamespace(enabled=True, compression_mode="local_sparse"),
        full_history_layers=(), n_layers=3, n_kv_heads=1, d_head=2, d_model=2,
        vocab_size=4, rms_eps=1e-5,
    )
    pairs = [_Pair(1), _Pair(2), object()]
    table = xp.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=xp.float32)
    training = SimpleNamespace(
        active_layers=2, blocks=pairs, embedding=SimpleNamespace(W=SimpleNamespace(data=table)),
        final_norm=SimpleNamespace(gamma=SimpleNamespace(data=xp.ones(2, dtype=xp.float32))),
        output_proj=SimpleNamespace(W=SimpleNamespace(data=table.T)),
    )
    engine = InferenceModel(config)
    engine.set_weights(training)
    assert engine.blocks == pairs[:2]

    with pytest.raises(NotImplementedError, match="EOS-triggered row resets"):
        engine.create_generation_state(2, 3, eos_token_id=0)
    state = engine.create_generation_state(2, 3)
    assert state.k_cache is state.v_cache is state.dual_summary_k_cache is None
    assert state.dual_incomplete_hidden is None
    assert state.model_d_layer_caches == [None, None]

    ids = xp.asarray([[1, 2, 3], [2, 1, 3]], dtype=xp.int32)
    engine.prefill(ids[:, :2], state)
    logits = engine.decode_one(ids[:, 2], state)
    # For inputs a, b, c, the two pairs give c + 3b + 2a at position 2.
    hidden = np.array([[3, 4], [4, 3]], dtype=np.float32)
    expected = hidden / np.sqrt((hidden**2).mean(axis=-1, keepdims=True) + config.rms_eps)
    np.testing.assert_allclose(asnumpy(logits), expected @ asnumpy(table.T), rtol=1e-6)
    assert state.length == 3 and state.remaining_capacity() == 0
    with pytest.raises(ValueError, match="remaining capacity"):
        engine.prefill(ids[:, :1], state)
    with pytest.raises(ValueError, match="No capacity remaining"):
        engine.decode_one(ids[:, 2], state)

    state.reset()
    assert state.length == 0 and state.model_d_layer_caches == [None, None]
    engine.prefill(ids[:, :1], state)
    np.testing.assert_allclose(asnumpy(engine.prefill(ids[:, 1:], state)), asnumpy(logits))


def test_model_d_cuda_defaults_without_training_flags(monkeypatch):
    from dataclasses import replace
    import os
    from mini_llm.backend import BACKEND_NAME
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.config import ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.inference_policy import observe_execution
    from mini_llm.ops.experts import _fused_swiglu_enabled
    from mini_llm.parameter import no_parameter_grad_allocation
    for name in tuple(os.environ):
        if name.startswith(('MINI_LLM_MODEL_D_', 'MINI_LLM_FUSED_', 'MINI_LLM_NATIVE_CUDA_GRAPH')):
            monkeypatch.delenv(name)
    cfg = replace(ModelConfig.model_d(), n_layers=1, tokenizer_vocab_size=64,
                  dense_ffn_chunk_tokens=256)
    with no_parameter_grad_allocation():
        model = DecoderLanguageModel(cfg, rng_seed=24, dtype='bfloat16')
    engine = InferenceModel(cfg, dtype=model.dtype)
    engine.set_weights(model)
    ids = xp.arange(530, dtype=xp.int32)[None] % cfg.vocab_size
    state = engine.create_generation_state(1, 530)
    for length in (11, 319, 529):
        state.reset()
        engine.prefill(ids[:, :length], state)
        logits = engine.decode_one(ids[:, length], state)
        assert observe_execution(engine, state).acceleration_verified
        assert bool(xp.isfinite(logits.astype(xp.float32)).all())
    assert 'MINI_LLM_FUSED_SWIGLU' not in os.environ
    assert not _fused_swiglu_enabled(model.dtype)
    for flag in ('MINI_LLM_MODEL_D_CUDA_GRAPH', 'MINI_LLM_FUSED_SWIGLU'):
        with monkeypatch.context() as patch:
            patch.setenv(flag, '0')
            state.reset()
            engine.prefill(ids[:, :3], state)
            assert getattr(state, '_native_cuda_graph', None) is None
    engine.model_d_reference = True
    state.reset()
    engine.prefill(ids[:, :3], state)
    assert getattr(state, '_native_cuda_graph', None) is None


def test_model_d_graph_prompt_decode_wrap_and_reset(monkeypatch):
    from dataclasses import replace
    from mini_llm.backend import BACKEND_NAME
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.config import ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.parameter import no_parameter_grad_allocation
    for flag in ('FUSED_SWIGLU', 'FUSED_BF16_RMSNORM', 'FUSED_QKV_ROPE_FORWARD',
                 'MODEL_D_FUSED_DECODE', 'NATIVE_CUDA_GRAPH_DECODE', 'NATIVE_CUDA_GRAPH_DECODE_STRICT'):
        monkeypatch.setenv('MINI_LLM_' + flag, '1')
    cfg = replace(ModelConfig.model_d(), n_layers=2, tokenizer_vocab_size=512)
    with no_parameter_grad_allocation():
        model = DecoderLanguageModel(cfg, rng_seed=716, dtype='bfloat16')
    for block in model.blocks:
        w = block.conv.W_temporal
        w.data[...] = xp.where(xp.arange(w.size).reshape(w.shape) % 3, 0.125, -0.25)
    engine = InferenceModel(cfg, dtype=model.dtype)
    engine.set_weights(model)
    ids = xp.asarray(np.random.default_rng(303).integers(0, 512, size=(1, 4128), dtype=np.int32))
    captured = engine.create_generation_state(1, 4128)
    graph = None
    for length in (3, 127, 507, 4095, 1, 16):
        monkeypatch.setenv('MINI_LLM_MODEL_D_CUDA_GRAPH', '0')
        ref = engine.create_generation_state(1, 4128)
        expected = [engine.prefill(ids[:, :length], ref)]
        for j in range(length, length+18):
            expected.append(engine.decode_one(ids[:, j], ref))
        monkeypatch.setenv('MINI_LLM_MODEL_D_CUDA_GRAPH', '1')
        captured.reset()
        actual = [engine.prefill(ids[:, :length], captured)]
        assert captured._native_cuda_graph_failure is None
        if graph is not None:
            assert captured._native_cuda_graph is graph
        graph = captured._native_cuda_graph
        for j in range(length, length+18):
            actual.append(engine.decode_one(ids[:, j], captured))
        assert captured.length == ref.length and captured._cuda_graph_decode_count >= 18
        a, b = (asnumpy(xp.concatenate(values).astype(xp.float32)) for values in (actual, expected))
        assert np.isfinite(a).all()
        relative = np.linalg.norm(a-b, axis=1) / np.linalg.norm(b, axis=1)
        assert relative.max() < 0.025, (length, relative)
        # Chunk appends must advance the same device position as single-token calls.
        chunk = ids[:, length+18:length+22]
        got = engine.prefill(chunk, captured)
        for j in range(4):
            want = engine.decode_one(chunk[:, j], ref)
        assert captured.length == ref.length
        diff = asnumpy(got.astype(xp.float32) - want.astype(xp.float32))
        assert np.linalg.norm(diff) < 0.025 * np.linalg.norm(asnumpy(want.astype(xp.float32)))
