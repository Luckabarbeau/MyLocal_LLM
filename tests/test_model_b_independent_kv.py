from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, xp
from mini_llm.checkpoint import load_checkpoint, save_checkpoint
from mini_llm.checkpoint.model_b_kv import MANIFEST, expand_projection, migrate
from mini_llm.config import ModelConfig
from mini_llm.diagnostics.model_b_kv import gradient_interference, weight_specialization
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model_registry import registry
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
from mini_llm.optim.hybrid_muon import HybridMuonAdamW


def test_default_and_legacy_configs():
    from train_model import model_config_from_name, parse_args
    legacy = registry.config("model_b_348m_sparse16")
    expanded = registry.config("model_b")
    assert model_config_from_name(parse_args([]).model) == expanded
    assert model_config_from_name("dual-resolution-matrix-pool-sparse-1024-20l") == legacy
    assert replace(expanded, n_kv_heads=4) == legacy
    assert expanded.estimated_parameter_count() == 379_718_656


def test_research_selection_is_explicit_without_changing_saved_model_names():
    from train_model import parse_args, resolve_training_options

    name = 'ensemble-1024-16l-dense-historical-hybrid-64k'
    with pytest.raises(SystemExit):
        parse_args(['--model', name])
    with pytest.raises(SystemExit):
        parse_args(['--model', 'model-b', '--research-model', name])
    parsed = parse_args(['--research-model', name], capture_explicit=True)
    assert parsed._explicit == {'model': name}
    assert parse_args(['--research-model', name]).model == name
    from_checkpoint, provenance, _ = resolve_training_options(
        parse_args([], capture_explicit=True), {'training_options': {'model': name}})
    assert from_checkpoint.model == name and provenance['model'] == 'checkpoint'


def tiny_config():
    base = ModelConfig.dual_resolution_matrix_pool_sparse_1024_20l()
    return replace(base, d_ff=48, n_layers=2,
                   context_length=128, tokenizer_vocab_size=32, dtype="float32",
                   dual_resolution=replace(base.dual_resolution, block_size=4,
                                           local_window=4, long_local_window=8,
                                           sparse_retrieval_layers=(0, 1)))


def _model(config):
    return DecoderLanguageModel(config, rng_seed=142, dtype=config.dtype)


def _optimizer(model):
    return HybridMuonAdamW(list(model.optimization_parameters()), lr=1e-4,
                           beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1)


@pytest.mark.skipif(BACKEND_NAME != "numpy", reason="CPU checkpoint fixture")
@pytest.mark.parametrize("strategy", ["duplicate", "reset"])
def test_migration_state_and_fp32_training_parity(tmp_path, strategy):
    config = tiny_config()
    old = _model(config)
    optimizer = _optimizer(old)
    optimizer.step_index = 49
    for i, m in enumerate(optimizer.muon.m):
        m[...] = np.arange(m.size, dtype=np.float32).reshape(m.shape) * (i + 1) / m.size
    state = optimizer.checkpoint_state()
    training = dict(step=43, tokens_processed=1000, supervised_tokens_total=760,
                    optimizer_kind="hybrid-muon", muon_hyperparameters={"group_names": sorted(optimizer.muon_names)},
                    train_rng_state={"seed": 311}, source_sampling={"draw": 333},
                    training_options={"model": "dual-resolution-matrix-pool-sparse-1024-20l", "peak_lr": 0.0001})
    src, dst = tmp_path / "old", tmp_path / "new"
    save_checkpoint(src, {p.name: p.data for p in old.parameters()}, state, training)
    (src / "config.json").write_text(json.dumps(asdict(config)))
    (src / "tokenizer.json").write_text("identical auxiliary file")
    before = (src / "config.json").read_bytes()
    manifest = migrate(src, dst, optimizer_state=strategy)
    assert len(manifest["tensors"]) == 12
    assert manifest == json.loads((dst / MANIFEST).read_text())
    assert manifest["source_sha256"] != manifest["destination_sha256"]
    assert (src / "config.json").read_bytes() == before
    assert (dst / "tokenizer.json").read_bytes() == (src / "tokenizer.json").read_bytes()
    with pytest.raises(FileExistsError):
        migrate(src, dst, optimizer_state=strategy)

    weights, migrated, migrated_training = load_checkpoint(dst)
    assert migrated_training["training_options"]["model"] == "model-b"
    migrated_training["training_options"]["model"] = training["training_options"]["model"]
    assert migrated_training == training
    assert migrated["step"] == state["step"] == 49
    assert ModelConfig(**json.loads((dst / "config.json").read_text())) == replace(config, n_kv_heads=16)
    new = _model(replace(config, n_kv_heads=16))
    for before_param, after_param in zip(old.parameters(), new.parameters()):
        name = before_param.name
        assert name == after_param.name
        expanded = before_param.shape != after_param.shape
        expected = expand_projection(before_param.data, config.d_head) if expanded else before_param.data
        np.testing.assert_array_equal(weights[name], expected)
        after_param.data[...] = weights[name]
        for component in ("master_weights", "m", "v", "muon_m"):
            if name not in state[component]:
                assert name not in migrated[component]
                continue
            expected = state[component][name]
            if expanded:
                expected = expand_projection(expected, config.d_head)
                if strategy == "reset" and component != "master_weights":
                    expected = np.zeros_like(expected)
            np.testing.assert_array_equal(migrated[component][name], expected)
    assert _optimizer(new).restore_checkpoint(migrated, from_hybrid=True)[0] == len(weights)

    rng = np.random.default_rng(1207)
    tokens = rng.integers(1, 31, size=(2, 39))
    tokens[0, 12] = 0
    tokens[1, 30:] = 0
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    mask = np.ones(inputs.shape, dtype=np.float32)
    mask[0, 11:13] = 0
    mask[1, 29:] = 0
    meta = build_dual_resolution_metadata(inputs, 0, 4)
    for replay in (False, True):
        values = []
        for model in (old, new):
            model.zero_grad()
            logits, cache = model.forward(inputs, dual_resolution_metadata=meta,
                                          activation_checkpoint=replay)
            loss, loss_cache = model.compute_loss(logits, targets, loss_mask=mask)
            model.backward(model.backward_loss(loss_cache), cache)
            values.append((logits, loss))
        np.testing.assert_allclose(values[0][0], values[1][0], atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(values[0][1], values[1][1], atol=1e-8)
        for a, b in zip(old.parameters(), new.parameters()):
            gradient = b.grad
            if a.shape != b.shape:
                gradient = gradient.reshape(config.d_model, 4, 4, config.d_head).sum(axis=2).reshape(a.shape)
            np.testing.assert_allclose(gradient, a.grad, atol=2e-7, rtol=3e-5, err_msg=a.name)
    interference = gradient_interference(new.config, {p.name: p.grad for p in new.parameters()})
    assert len(interference) == 16
    assert interference[0]["patterns"] == ["extended_local", "sparse_history", "short_local", "short_local"]
    assert np.isclose(sum(interference[0]["dominance"]), 1)
    baseline = {p.name: p.data for p in old.parameters()}
    specialized = weight_specialization(new.config, weights, baseline)
    assert all(record["relative_to_baseline"] == [0, 0, 0, 0] for record in specialized)


def test_block_replay_modes_match_per_layer_replay(monkeypatch):
    config = replace(tiny_config(), n_layers=6, n_kv_heads=16)
    model = _model(config)
    tokens = np.random.default_rng(409).integers(1, 31, size=(2, 20))
    tokens[0, 9] = 0
    inputs, targets = map(xp.asarray, (tokens[:, :-1], tokens[:, 1:]))
    metadata = build_dual_resolution_metadata(tokens[:, :-1], 0, 4)
    baseline = None
    cases = [(0, 0, 2, 6, []), (19, 0, 2, 2, []), (20, 0, 2, 6, []), (19, 20, 4, 2, [])]
    if BACKEND_NAME == "cupy" and not xp.cuda.runtime.is_hip:
        cases.extend([(19, 19, 2, 6, [1, 2, 3, 4]), (19, 19, 4, 6, [1, 2]),
                      (19, 19, 5, 6, [1]), (19, 19, 6, 2, [])])
    for threshold, offload_threshold, keep, checkpoint_count, host_layers in cases:
        monkeypatch.setenv("MINI_LLM_BLOCK_REPLAY_SEGMENT_THRESHOLD", str(threshold))
        monkeypatch.setenv("MINI_LLM_BLOCK_REPLAY_OFFLOAD_THRESHOLD", str(offload_threshold))
        monkeypatch.setenv("MINI_LLM_BLOCK_REPLAY_OFFLOAD_KEEP_LAYERS", str(keep))
        model.zero_grad()
        head, cache = model.forward_body(inputs, activation_checkpoint=True,
                                         dual_resolution_metadata=metadata)
        assert len(cache["block_checkpoints"]) == checkpoint_count
        assert [i for i, value in enumerate(cache["block_checkpoints"])
                if not isinstance(value, xp.ndarray)] == host_layers
        loss, loss_cache = model.chunked_lm_head_loss_forward(head, targets)
        dx = model.chunked_lm_head_backward(loss_cache)
        model.backward_body(dx, cache)
        if baseline is None:
            baseline = loss, [p.grad.copy() for p in model.parameters()]
        else:
            assert loss == baseline[0]
            for param, want in zip(model.parameters(), baseline[1]):
                if BACKEND_NAME == "cupy":
                    # Repeated token IDs can change the order of FP32 atomic sums.
                    xp.testing.assert_allclose(param.grad, want, atol=3e-8, rtol=1e-6, err_msg=param.name)
                else:
                    xp.testing.assert_array_equal(param.grad, want, err_msg=param.name)


@pytest.mark.skipif(BACKEND_NAME != "cupy", reason="CUDA Triton local-attention regression")
def test_triton_local_gradients_reduce_to_gqa():
    from mini_llm.ops.triton_dual_resolution_local import local_attention_forward, local_attention_backward
    rng = np.random.default_rng(915)
    def random(shape):
        return xp.asarray(rng.normal(0, 0.2, size=shape), dtype="bfloat16")
    length = 641
    q = random((2, length, 16, 64))
    k = random((2, length, 4, 64))
    v = random(k.shape)
    upstream = random(q.shape).astype(xp.float32)
    documents = xp.zeros(q.shape[:2], dtype=xp.int32)
    documents[1, 129:] = 1
    old, old_cache = local_attention_forward(q, k, v, documents, long_window=4096, long_heads=1, skip_head=1)
    new, new_cache = local_attention_forward(q, xp.repeat(k, 4, axis=2), xp.repeat(v, 4, axis=2),
                                             documents, long_window=4096, long_heads=1, skip_head=1)
    kept = [0, *range(2, 16)]
    xp.testing.assert_array_equal(old[:, :, kept], new[:, :, kept])
    a, b = local_attention_backward(upstream, old_cache), local_attention_backward(upstream, new_cache)
    xp.testing.assert_array_equal(a[0][:, :, kept], b[0][:, :, kept])
    for shared, independent in zip(a[1:], b[1:]):
        xp.testing.assert_allclose(shared, independent.reshape(2, length, 4, 4, 64).sum(axis=3),
                                   rtol=2e-5, atol=2e-6)
        assert bool(xp.all(independent[:, :, 1] == 0))
