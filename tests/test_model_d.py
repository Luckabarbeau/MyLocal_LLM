"""Native Model D registration, pair replay and generation contracts."""
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from apps.training.presets import model_config_from_name
from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.inference_model import InferenceModel
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata

pytestmark = pytest.mark.skipif(BACKEND_NAME != "numpy", reason="CPU Model D graph contract")


def _tiny():
    preset = ModelConfig.model_d()
    dual = replace(preset.dual_resolution, block_size=2, local_window=4, long_local_window=8)
    return replace(preset, tokenizer_vocab_size=37, context_length=32, n_layers=2, d_model=24,
                   n_q_heads=6, n_kv_heads=6, d_head=4, d_ff=36, convolution_groups=3,
                   convolution_projection_dim=4, dense_ffn_chunk_tokens=5, dual_resolution=dual)


def test_preset_geometry_count_and_roundtrip():
    cfg = model_config_from_name("model-d")
    assert cfg.is_model_d and not cfg.is_model_c
    assert (cfg.n_layers, cfg.n_q_heads, cfg.n_kv_heads, cfg.d_ff) == (16, 16, 16, 6144)
    assert (cfg.convolution_groups, cfg.convolution_projection_dim) == (16, 16)
    assert cfg.sparse_attention_phases == (4, 9, 15)
    assert not cfg.dual_resolution.global_enabled
    assert cfg.estimated_parameter_count() == 713_102_080
    assert ModelConfig(**json.loads(json.dumps(asdict(cfg)))) == cfg


@pytest.mark.parametrize('keep_replayed_conv', ['0', '1'])
@pytest.mark.parametrize('split_budget_mib', ['0', '1'])
def test_pair_replay_gradient_equivalence_and_order(monkeypatch, keep_replayed_conv, split_budget_mib):
    monkeypatch.setenv('MINI_LLM_MODEL_D_RETAIN_REPLAYED_CONV', keep_replayed_conv)
    monkeypatch.setenv('MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB', split_budget_mib)
    cfg = _tiny()
    model = DecoderLanguageModel(cfg, rng_seed=9)
    params = model.parameters()
    assert sum(p.data.size for p in params) == cfg.estimated_parameter_count()
    assert all("pool" not in p.name and "router" not in p.name for p in params)
    tokens = np.arange(26, dtype=np.int32).reshape(2, 13)
    tokens[:, 5] = 36
    meta = build_dual_resolution_metadata(tokens, eos_token_id=36, block_size=2)
    meta["token_valid_mask"] = np.arange(13)[None, :] < np.array([10, 11])[:, None]
    meta["dense_ffn_active_rows"] = np.flatnonzero(meta["token_valid_mask"])
    calls = []
    for tag, op in zip(("conv", "conv_ffn", "attention", "attention_ffn"),
                       (model.blocks[0].conv, model.blocks[0].conv_ffn,
                        model.blocks[0].attention, model.blocks[0].moe)):
        original = op.forward
        def logged(*args, original=original, tag=tag, **kwargs):
            calls.append(tag)
            return original(*args, **kwargs)
        monkeypatch.setattr(op, "forward", logged)
    logits, tape = model.forward(tokens, dual_resolution_metadata=meta)
    assert calls == ["conv", "conv_ffn", "attention", "attention_ffn"]
    upstream = np.random.default_rng(59).normal(size=logits.shape).astype(logits.dtype)
    upstream[~meta["token_valid_mask"]] = 0
    model.backward(upstream, tape)
    grads = [p.grad.copy() for p in params]
    model.zero_grad()
    replay_logits, replay = model.forward(tokens, activation_checkpoint=True, dual_resolution_metadata=meta)
    np.testing.assert_array_equal(replay_logits, logits)
    assert len(replay["block_checkpoints"]) == cfg.n_layers
    split = split_budget_mib == '1'
    saved = replay.get("model_d_attention_inputs", {})
    assert len(saved) == (cfg.n_layers if split else 0)
    calls.clear()
    model.backward(upstream, replay)
    assert not saved
    assert calls.count("conv") == (1 if split or keep_replayed_conv == '1' else 2)
    assert calls.count("conv_ffn") == (0 if split else 1)
    for p, want in zip(params, grads):
        assert np.isfinite(p.grad).all() and np.any(p.grad)
        np.testing.assert_allclose(p.grad, want, rtol=2e-5, atol=1e-7)


def test_native_generation_parity():
    cfg = _tiny()
    model = DecoderLanguageModel(cfg, rng_seed=21)
    tokens = (np.arange(27, dtype=np.int32) % cfg.vocab_size)[None]
    logits = model.forward(tokens, return_cache=False)
    engine = InferenceModel(cfg)
    engine.set_weights(model)
    state = engine.create_generation_state(1, cfg.context_length)
    for start, end in [(0, 3), (3, 9), (9, 17), (17, 26)]:
        actual = engine.prefill(tokens[:, start:end], state)
        np.testing.assert_allclose(actual, logits[:, end - 1], rtol=1e-4, atol=2e-7)
    actual = engine.decode_one(tokens[:, -1:], state)
    np.testing.assert_allclose(actual, logits[:, -1], rtol=1e-4, atol=2e-7)
