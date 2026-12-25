"""Native Model D registration, pair replay and generation contracts."""
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from apps.training.presets import model_config_from_name
from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.inference_model import InferenceModel
from mini_llm.model.decoder_lm import DecoderLanguageModel, _model_d_split_replay_count
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata

pytestmark = pytest.mark.skipif(BACKEND_NAME != "numpy", reason="CPU Model D graph contract")


def _tiny():
    preset = ModelConfig.model_d()
    dual = replace(preset.dual_resolution, block_size=2, local_window=4, long_local_window=8)
    return replace(preset, tokenizer_vocab_size=37, context_length=32, n_layers=2,
                   sparse_attention_phase_schedule=preset.sparse_attention_phase_schedule[:2],
                   d_model=24, n_q_heads=6, n_kv_heads=6, d_head=4, d_ff=36,
                   convolution_groups=3, convolution_projection_dim=4,
                   dense_ffn_chunk_tokens=5, dual_resolution=dual)


def test_model_d_weights_only_transfer_guard(tmp_path):
    from argparse import Namespace
    from train_model import _validate_model_d_transfer

    source = tmp_path / 'jepa' / 'model_D'
    source.mkdir(parents=True)
    cfg = _tiny()
    (source / 'config.json').write_text(json.dumps(asdict(cfg)))
    (source / 'tokenizer.json').write_bytes(b'original')
    tokenizer = tmp_path / 'tokenizer.json'
    tokenizer.write_bytes(b'original')
    dest = tmp_path / 'ar' / 'model_D'
    args = Namespace(init_from=source, checkpoint_dir=dest, log_file=None, objective='ar')
    _validate_model_d_transfer(args, cfg, tokenizer)
    assert not dest.exists()
    with pytest.raises(ValueError, match='configuration'):
        _validate_model_d_transfer(args, replace(cfg, d_ff=48), tokenizer)
    tokenizer.write_bytes(b'different')
    with pytest.raises(ValueError, match='tokenizer'):
        _validate_model_d_transfer(args, cfg, tokenizer)
    args.checkpoint_dir = source
    with pytest.raises(ValueError, match='fresh'):
        _validate_model_d_transfer(args, cfg, tokenizer)


def test_preset_geometry_count_and_roundtrip():
    cfg = model_config_from_name("model-d")
    assert cfg.is_model_d and not cfg.is_model_c
    assert (cfg.n_layers, cfg.n_q_heads, cfg.n_kv_heads, cfg.d_ff) == (16, 16, 16, 6144)
    assert (cfg.convolution_groups, cfg.convolution_projection_dim) == (16, 16)
    assert cfg.sparse_attention_phases == (4, 9, 15)
    model_b_phase_order = (0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15)
    expected = tuple(
        tuple(model_b_phase_order[(layer + head_offset) % 16] for head_offset in range(3))
        for layer in range(16)
    )
    assert cfg.sparse_attention_phase_schedule == expected
    for head in range(3):
        assert {row[head] for row in cfg.sparse_attention_phase_schedule} == set(range(16))
    assert 'convolution_residual_scale' not in asdict(cfg)
    assert not cfg.dual_resolution.global_enabled
    assert cfg.estimated_parameter_count() == 713_347_840
    assert ModelConfig(**json.loads(json.dumps(asdict(cfg)))) == cfg


def test_model_d_rotates_sparse_phases_per_layer_and_upgrades_legacy_config():
    cfg = _tiny()
    model = DecoderLanguageModel(cfg, rng_seed=23)
    assert tuple(block.attention.sparse_phases for block in model.blocks) == cfg.sparse_attention_phase_schedule

    legacy_data = json.loads(json.dumps(asdict(cfg)))
    model_b_phase_order = (0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15)
    stale_schedule = tuple(
        tuple((phase + layer) % 16 for phase in (4, 9, 15))
        for layer in range(2)
    )
    legacy_data['sparse_attention_phase_schedule'] = stale_schedule
    legacy = ModelConfig(**legacy_data)
    expected = tuple(
        tuple(model_b_phase_order[(layer + head_offset) % 16] for head_offset in range(3))
        for layer in range(2)
    )
    assert legacy.sparse_attention_phase_schedule == expected
    legacy_model = DecoderLanguageModel(legacy, rng_seed=23)
    assert tuple(block.attention.sparse_phases for block in legacy_model.blocks) == expected


@pytest.mark.parametrize('keep_replayed_conv', ['0', '1'])
@pytest.mark.parametrize('split_budget_mib', ['0', '1'])
@pytest.mark.parametrize('resident_tail', [False, True])
def test_pair_replay_gradient_equivalence_and_order(monkeypatch, keep_replayed_conv, split_budget_mib, resident_tail):
    monkeypatch.setenv('MINI_LLM_MODEL_D_RETAIN_REPLAYED_CONV', keep_replayed_conv)
    monkeypatch.setenv('MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB', split_budget_mib)
    cfg = _tiny()
    model = DecoderLanguageModel(cfg, rng_seed=9)
    params = model.parameters()
    assert sum(p.data.size for p in params) == cfg.estimated_parameter_count()
    assert all("pool" not in p.name and "router" not in p.name for p in params)
    tokens = np.arange(26, dtype=np.int32).reshape(2, 13)
    tokens[:, 5] = 36
    monkeypatch.setenv('MINI_LLM_MODEL_D_RESIDENT_TAIL_ROWS', str(tokens.size))
    monkeypatch.setenv('MINI_LLM_MODEL_D_RESIDENT_TAIL_PAIR_ROWS', str(tokens.size * resident_tail))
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
    assert len(replay["block_checkpoints"]) == cfg.n_layers - resident_tail
    tail = replay.get("model_d_resident_tail", [])
    assert len(tail) == resident_tail
    split = split_budget_mib == '1'
    saved = replay.get("model_d_attention_inputs", {})
    assert set(saved) == set(range(cfg.n_layers - resident_tail)) if split else not saved
    calls.clear()
    model.backward(upstream, replay)
    assert not saved and not tail
    assert calls.count("conv") == (1 if split or keep_replayed_conv == '1' else 2)
    assert calls.count("conv_ffn") == (0 if split else 1)
    for p, want in zip(params, grads):
        assert np.isfinite(p.grad).all() and np.any(p.grad)
        np.testing.assert_allclose(p.grad, want, rtol=2e-5, atol=1e-7)


def test_65k_split_replay_budget_tracks_actual_offload(monkeypatch):
    cfg = ModelConfig.model_d()
    size = 65536 * cfg.d_model * np.dtype(np.float32).itemsize
    key = 'MINI_LLM_MODEL_D_OFFLOADED_SPLIT_REPLAY_MIB'
    monkeypatch.setenv('MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB', '1024')
    monkeypatch.delenv(key, raising=False)
    assert _model_d_split_replay_count(16, size, offloaded=True) == 4
    monkeypatch.setenv(key, '4096')
    assert _model_d_split_replay_count(16, size, offloaded=True) == 16
    assert _model_d_split_replay_count(15, size, offloaded=True) == 15
    assert _model_d_split_replay_count(16, size, offloaded=False) == 4
    monkeypatch.setenv(key, '0')
    assert _model_d_split_replay_count(16, size, offloaded=True) == 0
    assert _model_d_split_replay_count(16, size, offloaded=False) == 4


def test_resident_ffn_budget_keeps_only_deepest_pair(monkeypatch):
    cfg = replace(_tiny(), d_ff=2048)
    model = DecoderLanguageModel(cfg, rng_seed=34)
    tokens = np.arange(26, dtype=np.int32).reshape(2, 13)
    monkeypatch.setenv('MINI_LLM_MODEL_D_RESIDENT_FFN_MIB', '0')
    expected, tape = model.forward(tokens)
    upstream = np.random.default_rng(59).normal(size=expected.shape).astype(expected.dtype)
    model.backward(upstream, tape)
    grads = [p.grad.copy() for p in model.parameters()]
    model.zero_grad()

    monkeypatch.setenv('MINI_LLM_MODEL_D_RESIDENT_FFN_MIB', '1')
    actual, tape = model.forward(tokens)
    np.testing.assert_array_equal(actual, expected)
    first, last = tape['block_caches']
    assert all('tiled_gate_up' not in first[branch][-1] for branch in ('attention', 'convolution'))
    retained = [last[branch][-1]['tiled_gate_up'] for branch in ('attention', 'convolution')]
    assert sum(a.nbytes for tiles in retained for a in tiles) <= 2**20
    model.backward(upstream, tape)
    assert all(all(a is None for a in tiles) for tiles in retained)
    for p, want in zip(model.parameters(), grads):
        np.testing.assert_array_equal(p.grad, want)


def test_replayed_convolution_retains_only_budgeted_gate_up_tile():
    cfg = _tiny()
    pair = DecoderLanguageModel(cfg, rng_seed=5).blocks[0]
    pair.retain_replayed_convolution = True
    rng = np.random.default_rng(23)
    x, dy = (rng.normal(size=(1, 12, cfg.d_model)).astype(np.float32) for _ in range(2))
    _, ordinary = pair.forward(x, allow_dense_ffn_cache_only=True)
    expected = pair.backward(dy, ordinary)
    gradients = [p.grad.copy() for p in pair.parameters()]
    for p in pair.parameters():
        p.zero_grad()
    pair.replay_ffn_tile_bytes = cfg.dense_ffn_chunk_tokens * 2 * cfg.d_ff * x.dtype.itemsize
    _, retained = pair.forward(x, allow_dense_ffn_cache_only=True)
    projection_tiles = retained['convolution'][-1]['tiled_gate_up']
    assert [None if v is None else v.shape[0] for v in projection_tiles] == [5, None, None]
    np.testing.assert_array_equal(pair.backward(dy, retained), expected)
    assert all(value is None for value in projection_tiles)
    for p, reference in zip(pair.parameters(), gradients):
        np.testing.assert_array_equal(p.grad, reference)


@pytest.mark.parametrize('depth', [2, 16])
def test_temporal_filter_initialization(depth):
    cfg = replace(
        _tiny(), n_layers=depth,
        sparse_attention_phase_schedule=tuple(
            tuple((0, 8, 4, 12, 2, 10, 6, 14,
                   1, 9, 5, 13, 3, 11, 7, 15)[(layer + head_offset) % 16]
                  for head_offset in range(3))
            for layer in range(depth)
        ),
    )
    model = DecoderLanguageModel(cfg, rng_seed=8, dtype='float64')
    for block in model.blocks:
        conv = block.conv
        assert conv.W_temporal.shape == (15, cfg.d_model)
        assert conv.value_scale == 1 / np.sqrt(15)
        np.testing.assert_array_equal(conv.W_temporal.data, 1 / np.sqrt(4 * depth))
    model.blocks[0].conv.W_temporal.data[0, 0] = -2
    assert model.blocks[1].conv.W_temporal.data[0, 0] > 0


@pytest.mark.parametrize('prefix', [2, 8, 11, 21, 27])
def test_parallel_prefill_seeds_wrapped_and_sparse_caches(prefix, monkeypatch):
    cfg = _tiny()
    model = DecoderLanguageModel(cfg, rng_seed=42, dtype='float64')
    rng = np.random.default_rng(45)
    for block in model.blocks:
        w = block.conv.W_temporal
        w.data[...] = rng.normal(size=w.shape)
    ids = np.random.default_rng(33).integers(cfg.vocab_size, size=(2, 32), dtype=np.int32)
    expected = model.forward(ids, return_cache=False)
    engine = InferenceModel(cfg, dtype=model.dtype)
    engine.set_weights(model)
    state = engine.create_generation_state(2, 32)
    def unexpected_decode(*args):
        pytest.fail('fresh prompt was decoded token by token')
    with monkeypatch.context() as patch:
        for block in engine.blocks:
            patch.setattr(block, 'decode_one', unexpected_decode)
        actual = engine.prefill(ids[:, :prefix], state)
    np.testing.assert_allclose(actual, expected[:, prefix - 1], atol=1e-12, rtol=1e-11)
    assert state.length == prefix
    for layer_idx, ((h, k), attention) in enumerate(state.model_d_layer_caches):
        assert h.shape[1] == k.shape[1] == min(prefix, cfg.convolution_window - 1)
        assert attention.next_position == prefix
        assert [s.count for s in attention.local] == [min(prefix, 8), min(prefix, 4)]
        phases = cfg.sparse_attention_phase_schedule[layer_idx]
        assert attention.owner.sparse_phases == phases
        assert [s.count for s in attention.sparse] == [len(range(p, prefix, 16)) for p in phases]
    for pos in range(prefix, 32):
        actual = engine.decode_one(ids[:, pos], state)
        np.testing.assert_allclose(actual, expected[:, pos], atol=1e-12, rtol=1e-11)
    state.reset()
    np.testing.assert_allclose(engine.prefill(ids, state), expected[:, -1], atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_prompt_append_batches_ffns_and_preserves_next_decode(monkeypatch, dtype):
    cfg = _tiny()
    model = DecoderLanguageModel(cfg, rng_seed=771, dtype=dtype)
    ids = np.random.default_rng(77).integers(cfg.vocab_size, size=(2, 32), dtype=np.int32)
    expected = model.forward(ids, return_cache=False)
    engine = InferenceModel(cfg, dtype=model.dtype)
    engine.set_weights(model)
    state = engine.create_generation_state(2, 32)
    calls = []
    for block in model.blocks:
        for ffn in (block.conv_ffn, block.moe):
            def record(x, *args, original=ffn.forward, **kwargs):
                calls.append(x.shape[1])
                return original(x, *args, **kwargs)
            monkeypatch.setattr(ffn, 'forward', record)
    for start, end in [(0, 3), (3, 19), (19, 23), (23, 31)]:
        calls.clear()
        actual = engine.prefill(ids[:, start:end], state)
        assert calls == [end - start] * 3 + [1]
        assert state.length == end
        np.testing.assert_allclose(actual, expected[:, end - 1], rtol=1e-4, atol=3e-7)
    actual = engine.decode_one(ids[:, -1], state)
    np.testing.assert_allclose(actual, expected[:, -1], rtol=1e-4, atol=3e-7)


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
