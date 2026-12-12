"""Model B selective VJP, native peer reduction, and real CLI checkpoint transitions."""

from dataclasses import replace
import hashlib
import json
import os
import sys

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, xp
from mini_llm.checkpoint import load_checkpoint
from mini_llm.checkpoint.model_b_kv import token_kv_names
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
from mini_llm.optim.kv_adaptation import KVAdaptation, set_kv_momentum
from mini_llm.optim.schedule import WarmupCosineSchedule
from mini_llm.train_extended import ExtendedTrainer
from test_heterogeneous_production import native, _session
from test_model_b_independent_kv import tiny_config


cpu_only = pytest.mark.skipif(BACKEND_NAME != "numpy", reason="NumPy checkpoint and peer fixture")


def config(**kwargs):
    return replace(tiny_config(), n_kv_heads=16, **kwargs)


@pytest.mark.parametrize("replay,head_mode,chunk", [
    (False, "logits", 0), (False, "chunked", 7), (True, "chunked", 0),
    (True, "streamed", 7),
])
def test_selective_backward_preserves_kv_gradients(monkeypatch, replay, head_mode, chunk):
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_PACKED_BACKWARD_CHUNK_TOKENS", str(chunk))
    monkeypatch.setenv("MINI_LLM_BLOCK_REPLAY_SEGMENT_THRESHOLD", "1")
    monkeypatch.setenv("MINI_LLM_DENSE_FFN_CACHE_ONLY_REPLAY", "1")
    c = config(n_layers=5, dtype="bfloat16" if BACKEND_NAME == "cupy" else "float32")
    model = DecoderLanguageModel(c, rng_seed=426, dtype=c.dtype)
    ids = np.random.default_rng(583).integers(1, 31, size=(2, 43))
    ids[0, 11] = 0
    ids[1, 32:] = 0
    metadata = build_dual_resolution_metadata(ids[:, :-1], 0, 4)
    weights = ((ids[:, 1:] != 0) & (ids[:, :-1] != 0)).astype(np.float32)
    weights[0, 4:9] = 0
    inputs, targets, mask = map(xp.asarray, (ids[:, :-1], ids[:, 1:], weights))
    names = set(token_kv_names(c.n_layers))
    expected_grads = {}
    for selective in (False, True):
        model.zero_grad()
        if head_mode == "logits":
            output, cache = model.forward(inputs, dual_resolution_metadata=metadata, activation_checkpoint=replay)
            ce, loss_cache = model.compute_loss(output, targets, loss_mask=mask)
            model.backward(model.backward_loss(loss_cache), cache, token_kv_only=selective)
        else:
            output, cache = model.forward_body(inputs, dual_resolution_metadata=metadata, activation_checkpoint=replay)
            if head_mode == "streamed":
                ce, dx = model.chunked_lm_head_loss_and_backward(
                    output, targets, chunk_tokens=23, normalizer_count=float(weights.sum()),
                    loss_mask=mask, frozen_output_projection=selective,
                )
            else:
                ce, loss_cache = model.chunked_lm_head_loss_forward(output, targets, loss_mask=mask, chunk_tokens=23)
                dx = model.chunked_lm_head_backward(loss_cache, frozen_output_projection=selective)
            model.backward_body(dx, cache, token_kv_only=selective)
        if not selective:
            expected_output, expected_ce = output.copy(), float(ce)
            expected_grads = {p.name: p.grad.copy() for p in model.parameters() if p.name in names}
            assert all(bool(xp.any(g)) for g in expected_grads.values())
        else:
            xp.testing.assert_array_equal(output, expected_output)
            assert float(ce) == expected_ce
            for p in model.parameters():
                if p.name in names:
                    if BACKEND_NAME == "cupy":
                        a, b = p.grad, expected_grads[p.name]
                        assert float(xp.linalg.norm(a-b)) <= 0.025 * float(xp.linalg.norm(b)), p.name
                    else:
                        np.testing.assert_allclose(p.grad, expected_grads[p.name], rtol=1e-5, atol=5e-8, err_msg=p.name)
                else:
                    assert not bool(xp.any(p.grad)), p.name


@cpu_only
@pytest.mark.parametrize("switch_to_adamw", [False, True])
def test_cli_adaptation_resume_and_return(tmp_path, monkeypatch, switch_to_adamw):
    import train_model
    from mini_llm.tokenizer.tokenizer import SimpleBPETokenizer

    monkeypatch.setattr(os, "environ", dict(os.environ))
    tokenizer = SimpleBPETokenizer()
    tokenizer.train(["abcd " * 50], vocab_size=16)
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    eos = tokenizer.token_to_id[tokenizer.eos_token]
    ids = np.asarray(([3, 4, 5, 6] * 8 + [eos]) * 12, dtype=np.uint16)
    for split in ("train", "val"):
        ids.tofile(tmp_path / f"{split}_shard_000.bin")
    monkeypatch.setattr(train_model, "model_config_from_name", lambda _: config())
    source, branch, returned = [tmp_path / name for name in ("source", "adaptation", "returned")]
    log, return_log = tmp_path / "adaptation.csv", tmp_path / "returned.csv"

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["train_model.py", *map(str, args)])
        train_model.main()

    run("--precision=float32", "--optimizer=hybrid-muon", "--muon-matmul-precision=fp32",
        "--muon-ns-steps=2", "--shard-dir", tmp_path, "--context-length=16", "--batch-size=1",
        "--grad-accum-steps=2", "--gradient-accumulation-weighting=supervised_tokens",
        "--warmup-steps=0", "--total-steps=10", "--peak-lr=0.00015", "--weight-decay=0.1",
        "--val-interval=99", "--save-interval=99", "--max-run-steps=1", "--checkpoint-dir", source)
    scalars = source / "optimizer_state/scalars.json"
    scalars.write_text(json.dumps({"step": 51}))  # Preserve the production trainer/optimizer offset.
    state_file = source / "training_state.json"
    source_digest = hashlib.sha256(state_file.read_bytes()).hexdigest()
    original_weights, original_opt, original_state = load_checkpoint(source)
    names = set(token_kv_names(2))
    common = ("--allow-nonexact-resume", "--checkpoint-dir", branch, "--log-file", log)
    run("--resume-from", source, *common, "--trainable-parameters=token-kv-only", "--grad-accum-steps=1",
        "--kv-adaptation-warmup=2", "--kv-adaptation-intensive=1", "--kv-adaptation-stabilization=2",
        "--kv-adaptation-token-budget=1", "--kv-adaptation-diagnostic-interval=1")
    _, intermediate_opt, intermediate = load_checkpoint(branch)
    assert intermediate["kv_adaptation"]["status"] == "intermediate_token_budget"
    assert intermediate["kv_adaptation"]["updates"] == 1
    with pytest.raises(ValueError, match="Token cap"):
        run("--resume-from", branch, *common)
    with pytest.raises(ValueError, match="finish stabilization"):
        run("--resume-from", branch, "--checkpoint-dir", returned, "--trainable-parameters=all")
    with pytest.raises(ValueError, match="fresh checkpoint directory"):
        run("--resume-from", branch, "--checkpoint-dir", source, "--kv-adaptation-token-budget=0")
    if switch_to_adamw:
        with pytest.raises(ValueError, match="fresh checkpoint directory"):
            run("--resume-from", branch, *common, "--kv-adaptation-token-budget=0", "--kv-adaptation-adamw-lr=.0002")
        muon_branch = branch
        branch, log = tmp_path / "adaptation-adamw", tmp_path / "adamw.csv"
        common = ("--allow-nonexact-resume", "--checkpoint-dir", branch, "--log-file", log)
        run("--resume-from", muon_branch, *common, "--kv-adaptation-token-budget=0", "--kv-adaptation-adamw-lr=.0002",
            "--grad-accum-steps=3", "--max-run-steps=1")
        assert load_checkpoint(muon_branch)[2]["kv_adaptation"]["updates"] == 1
        _, adam_opt, adam_state = load_checkpoint(branch)
        assert adam_opt["kv_adam_step"] == 1
        assert adam_state["training_options"]["grad_accum_steps"] == 3
        with pytest.raises(ValueError, match="Changing KV adaptation accumulation"):
            run("--resume-from", branch, *common, "--grad-accum-steps=2")
        retuned, retuned_log = tmp_path / "retuned", tmp_path / "retuned.csv"
        run("--resume-from", branch, "--checkpoint-dir", retuned, "--log-file", retuned_log,
            "--allow-nonexact-resume", "--kv-adaptation-adamw-lr=.00025", "--max-run-steps=1")
        assert load_checkpoint(branch)[1]["kv_adam_step"] == 1
        new_weights, new_opt, new_state = load_checkpoint(retuned)
        assert new_opt["kv_adam_step"] == 2
        assert new_state["kv_adaptation"]["adamw_start_update"] == 1
        assert new_state["production_schedule_step"] == original_state["step"]
        row = json.loads(retuned_log.with_suffix(".kv_adaptation.jsonl").read_text())
        assert row["learning_rate"] == .00025
        run("--resume-from", branch, *common, "--max-run-steps=1")
        old_weights, old_opt, _ = load_checkpoint(branch)
        for group in ("kv_adam_m", "kv_adam_v"):
            for name in names:
                np.testing.assert_array_equal(new_opt[group][name], old_opt[group][name])
        assert any(not np.array_equal(new_weights[n], old_weights[n]) for n in names)
    else:
        run("--resume-from", branch, *common, "--kv-adaptation-token-budget=0", "--max-run-steps=2")
    run("--resume-from", branch, *common)
    weights, opt, state = load_checkpoint(branch)
    phase = KVAdaptation.restore(state["kv_adaptation"])
    assert (phase.status, phase.updates, phase.token_budget) == ("complete", 5, 0)
    assert phase.source_state_sha256 == source_digest
    assert hashlib.sha256(state_file.read_bytes()).hexdigest() == source_digest
    assert state["production_schedule_step"] == original_state["step"] == 1
    assert state["step"] == 6 and opt["step"] == 56 and opt["adam_step"] == 51
    assert state["supervised_tokens_total"] - original_state["supervised_tokens_total"] == phase.supervised_tokens
    assert state["executed_tokens_total"] - original_state["executed_tokens_total"] == phase.executed_tokens
    assert state["optimizer_parameter_birth_steps"] == original_state["optimizer_parameter_birth_steps"]
    for name, value in weights.items():
        if name in names:
            assert not np.array_equal(value, original_weights[name])
            np.testing.assert_array_equal(value, opt["master_weights"][name])
        else:
            assert value.tobytes() == original_weights[name].tobytes(), name
    for group in ("master_weights", "muon_m", "m", "v"):
        assert opt[group].keys() == original_opt[group].keys()
        for name, value in opt[group].items():
            if name not in names:
                assert value.tobytes() == original_opt[group][name].tobytes(), (group, name)
    rows = [json.loads(line) for line in log.with_suffix(".kv_adaptation.jsonl").read_text().splitlines()]
    base_lr = WarmupCosineSchedule(0.00015, 0, 10)(1)
    if switch_to_adamw:
        assert phase.adamw_start_update == 1 and opt["kv_adam_step"] == 4
        for group in ("kv_adam_m", "kv_adam_v"):
            assert opt[group].keys() == names and all(np.any(v) for v in opt[group].values())
        for name, value in opt["muon_m"].items():
            np.testing.assert_array_equal(value, intermediate_opt["muon_m"][name])
        assert [row["learning_rate"] for row in rows] == pytest.approx([base_lr, .0002, (.0002+base_lr)/2, base_lr])
        assert all(row["kv_optimizer"] == "adamw" for row in rows)
    else:
        assert [row["learning_rate"] for row in rows] == pytest.approx([base_lr, .0003, .0003, (.0003+base_lr)/2, base_lr])
    assert all(len(row["heads"]) == 64 and row["batches"] for row in rows)
    archive = branch.with_name(branch.name + ".kv-update-0005")
    assert (archive / "training_state.json").read_bytes() == (branch / "training_state.json").read_bytes()
    with pytest.raises(ValueError, match="fresh checkpoint directory"):
        run("--resume-from", branch, "--checkpoint-dir", archive, "--trainable-parameters=all")
    run("--resume-from", branch, "--checkpoint-dir", returned, "--log-file", return_log,
        "--trainable-parameters=all", "--allow-nonexact-resume", "--max-run-steps=2", "--log-interval=1")
    restored_weights, restored_opt, restored_state = load_checkpoint(returned)
    assert restored_state["step"] == 8 and restored_state["production_schedule_step"] == 3
    assert restored_opt["step"] == 58 and restored_opt["adam_step"] == 53
    assert "kv_adam_step" not in restored_opt
    assert restored_state["training_options"]["grad_accum_steps"] == 2
    assert restored_state["kv_adaptation"]["return_momentum"] == "reset"
    assert restored_state["supervised_tokens_total"] > state["supervised_tokens_total"]
    assert any(not np.array_equal(value, restored_weights[name]) for name, value in weights.items() if name not in names)
    import csv
    with return_log.open() as handle:
        assert [float(row["lr"]) for row in csv.DictReader(handle)] == pytest.approx(
            [WarmupCosineSchedule(.00015, 0, 10)(s) for s in (1, 2)], rel=5e-5)


@cpu_only
def test_peer_update_matches_serial_kv_mean(native, tmp_path):
    from mini_llm.optim.grad_clip import clip_grad_global_norm

    c = config(tokenizer_vocab_size=64, context_length=32)
    tiny_peer = (c, *native[1:])

    def make(name, *, peer=False):
        return ExtendedTrainer(
            DecoderLanguageModel(c, rng_seed=422, dtype=c.dtype),
            train_shard_paths=[native[1][0]], val_shard_paths=[native[1][1]],
            batch_size=2 if peer else 1, seq_length=5 if peer else 9,
            grad_accum_steps=1 if peer else 2, gradient_accumulation_weighting="supervised_tokens",
            optimizer_kind="hybrid-muon", optimizer_enabled=not peer, muon_ns_steps=2,
            rng_seed=104729 if peer else 42, eos_token_id=63, warmup_steps=0,
            grad_clip=.1, total_steps=100, token_kv_only=True, log_file=tmp_path / f"{name}.csv",
        )

    owner, serial, sampler = make("owner"), make("serial"), make("sampler", peer=True)
    owner.kv_adaptation = KVAdaptation(0, 2, 8e-5, 3e-4, 8e-5, 2, 2, 2, 0, "preserve", "test")
    batches = [s.get_train_batch(return_metadata=True) for s in (serial, serial, sampler)]
    total = float(sum(meta["target_loss_mask"].sum() for _, _, meta in batches))
    loss = 0.0
    for x, y, meta in batches:
        logits, cache = serial.model.forward(x, dual_resolution_metadata=meta["dual_resolution_metadata"])
        ce, loss_cache = serial.model.compute_loss(logits, y, loss_mask=meta["target_loss_mask"])
        weight = float(meta["target_loss_mask"].sum()) / total
        serial.model.backward(serial.model.backward_loss(loss_cache) * weight, cache, token_kv_only=True)
        loss += float(ce) * weight
    norm, _, finite = clip_grad_global_norm(serial.token_kv_parameters, serial.grad_clip)
    assert finite
    names = {p.name for p in owner.token_kv_parameters}
    before = {p.name: p.data.copy() for p in owner.model.parameters() if p.name not in names}
    serial.optimizer.step(lr=8e-5, active_parameter_names=names, freeze_adam_clock=True)
    with _session(owner, tiny_peer) as peer:
        assert set(peer.buffers) == {"peer-gradient", "weights"}
        assert peer.buffers["weights"].size == sum(p.size for p in owner.token_kv_parameters)
        actual_loss, actual_norm = owner.train_step()
        assert actual_loss == pytest.approx(loss, rel=2e-6)
        assert actual_norm == pytest.approx(float(norm), rel=4e-5)
        assert peer.last_report["batch_trace"][0]["draws"] == 1
        assert owner._last_step_supervised_tokens == total
    expected = {p.name: p.data for p in serial.model.parameters()}
    for p in owner.model.parameters():
        if p.name in names:
            np.testing.assert_allclose(p.data, expected[p.name], rtol=3e-4, atol=2e-6, err_msg=p.name)
        else:
            np.testing.assert_array_equal(p.data, before[p.name], err_msg=p.name)


@cpu_only
def test_kv_momentum_preserve_reset_restore(tmp_path):
    from mini_llm.checkpoint import save_checkpoint
    from test_model_b_independent_kv import _optimizer
    from mini_llm.optim.kv_adaptation import select_token_kv

    model = DecoderLanguageModel(config(), rng_seed=5, dtype="float32")
    opt = _optimizer(model)
    parameters = select_token_kv(model)
    names = {p.name for p in parameters}
    for i, m in enumerate(opt.muon.m, start=1):
        m.fill(i * .001)
    path = tmp_path / "checkpoint"
    save_checkpoint(path, {}, opt.checkpoint_state(), {"step": 12})
    digest = hashlib.sha256((path / "training_state.json").read_bytes()).hexdigest()
    orig = [m.copy() for m in opt.muon.m]
    set_kv_momentum(opt, parameters, "preserve")
    for m, want in zip(opt.muon.m, orig):
        np.testing.assert_array_equal(m, want)
    set_kv_momentum(opt, parameters, "reset")
    for p, m, want in zip(opt.muon.parameters, opt.muon.m, orig):
        np.testing.assert_array_equal(m, np.zeros_like(want) if p.name in names else want)
    with pytest.raises(ValueError, match="does not match"):
        set_kv_momentum(opt, parameters, "restore", reference=path, state_sha256="wrong")
    set_kv_momentum(opt, parameters, "restore", reference=path, state_sha256=digest)
    for m, want in zip(opt.muon.m, orig):
        np.testing.assert_array_equal(m, want)
