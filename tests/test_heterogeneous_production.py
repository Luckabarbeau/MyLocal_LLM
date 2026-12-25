"""CPU production-peer integration and isolated CUDA owner reduction checks."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_train_extended import create_dummy_shard


@pytest.fixture
def native(tmp_path, monkeypatch):
    monkeypatch.setenv("MINI_LLM_BACKEND", "numpy")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.model_registry import registry

    assert BACKEND_NAME == "numpy", "run these tests with MINI_LLM_BACKEND=numpy"
    base = registry.config("model_b_348m_sparse16")
    model_config = replace(
        base, dtype="float32", tokenizer_vocab_size=64, context_length=32,
        n_layers=2, d_model=256, n_q_heads=4, n_kv_heads=2, d_head=64, d_ff=128,
        dual_resolution=replace(
            base.dual_resolution, block_size=4, local_window=4, long_local_window=8,
            long_local_heads=1, max_blocks=8, summaries_per_block=2,
            global_heads=2, global_head_dim=64, sparse_retrieval_layers=(0, 1)),
    )
    shards = []
    for name in ("train", "val"):
        path = tmp_path / f"{name}_shard_00000.bin"
        create_dummy_shard(path, num_tokens=1024)
        # The repository helper writes headerless uint16 tokens. Keep IDs inside
        # the tiny vocabulary and reserve EOS=63, so every sampled target is valid.
        tokens = np.fromfile(path, dtype=np.uint16) % 63
        tokens.tofile(path)
        shards.append(str(path))
    config = {
        "python": sys.executable, "backend": "numpy", "batch_size": 2,
        "context_length": 5, "max_microbatches": 1, "warmup_microbatches": 1,
        "seed": 104729, "timeout_s": 30, "work_dir": str(tmp_path),
        "log_file": str(tmp_path / "peer.log"),
    }
    config_path = tmp_path / "peer.json"
    config_path.write_text(json.dumps(config))
    return model_config, shards, config_path


def _trainer(native, tmp_path, *, peer=False, optimizer_kind="hybrid-muon", owner_context=9):
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.train_extended import ExtendedTrainer

    config, shards, _ = native
    return ExtendedTrainer(
        DecoderLanguageModel(config, rng_seed=42, dtype="float32"),
        train_shard_paths=[shards[0]], val_shard_paths=[shards[1]],
        batch_size=2 if peer else 1, seq_length=5 if peer else owner_context,
        grad_accum_steps=1 if peer else 2,
        gradient_accumulation_weighting="supervised_tokens",
        optimizer_kind=optimizer_kind, optimizer_enabled=not peer,
        rng_seed=104729 if peer else 42, eos_token_id=63,
        total_steps=2000, warmup_steps=0, grad_clip=0.1,
        checkpoint_dir=str(tmp_path / "checkpoint"),
        log_file=str(tmp_path / "owner.csv"),
    )


@contextmanager
def _session(trainer, native, training_state=None, *, allow_nonexact_resume=False):
    from mini_llm.heterogeneous_production import ProductionPeerSession

    config_path = native[2]
    log_path = json.loads(config_path.read_text())["log_file"]
    session = None
    try:
        session = ProductionPeerSession(
            trainer, config_path=config_path, training_state=training_state or {},
            acknowledge_fork=True, tokenizer_path=None, allow_nonexact_resume=allow_nonexact_resume,
        )
        trainer.accumulation_peer = session
        yield session
    except Exception as exc:
        log = Path(log_path)
        if log.exists():
            exc.add_note(f"native peer subprocess log:\n{log.read_text()}")
        raise
    finally:
        if session is not None:
            session.close()
            trainer.accumulation_peer = None


@pytest.fixture(params=["simulated", pytest.param("cuda", marks=pytest.mark.gpu)])
def peer_reducer(request, monkeypatch):
    """Exercise the same tile dispatch on CPU, or the actual kernel under CuPy."""
    from mini_llm import backend, heterogeneous_production as production

    if request.param == "cuda":
        if backend.BACKEND_NAME != "cupy" or backend.xp.cuda.runtime.is_hip:
            pytest.skip("requires MINI_LLM_BACKEND=cupy on CUDA")
    else:
        if backend.BACKEND_NAME != "numpy":
            pytest.skip("CPU dispatch simulation requires NumPy")

        class Array(np.ndarray):
            def set(self, source):
                self[...] = source

            def get(self):
                return np.asarray(self)

        def simulate(grid, block, args):
            owner, peer, n, a, b, counts, index = args
            assert 0 < n <= grid[0] * block[0]
            counts[index, 0] += np.isnan(peer[:n]).sum()
            counts[index, 1] += np.isinf(peer[:n]).sum()
            owner[:n] = owner[:n] * a + peer[:n] * b

        monkeypatch.setattr(backend, "BACKEND_NAME", "cupy")
        monkeypatch.setattr(backend, "xp", SimpleNamespace(
            cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=False)),
            ndarray=np.ndarray, asarray=np.asarray,
            empty=lambda *a, **kw: np.empty(*a, **kw).view(Array),
            zeros=lambda *a, **kw: np.zeros(*a, **kw).view(Array)))
        monkeypatch.setattr(production, "_peer_reduce_kernel", lambda: simulate)

    monkeypatch.setenv("MINI_LLM_MODEL_D_FUSED_PEER_REDUCE", "1")
    monkeypatch.setattr(production, "_PEER_REDUCE_TILE", 521)
    calls = []
    reduce = production._fused_peer_reduce

    def tracked(*args):
        calls.append(True)
        return reduce(*args)

    monkeypatch.setattr(production, "_fused_peer_reduce", tracked)
    return backend.xp, calls


def _reduction_session(tmp_path, xp):
    from mini_llm.heterogeneous_production import SAMPLER_FIELDS, ProductionPeerSession, sampler_state

    trainer = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(is_model_d=True)),
                              step=3, grad_accum_steps=2, batch_size=1, target_seq_length=9,
                              train_rng=np.random.default_rng(42), **dict.fromkeys(SAMPLER_FIELDS, 0))
    trainer.tokens_processed = 100
    session = object.__new__(ProductionPeerSession)
    session.diagnostics = session.pending_replay = None
    session.round_sampler = sampler_state(trainer)
    session.replay_budget = 1
    session.channel = SimpleNamespace(send=lambda **message: None)
    session._expect = lambda event: dict(step=3, avg_loss=4., supervised_tokens=10,
                                         microbatches=7, executed_tokens=13, nominal_tokens=14,
                                         source_metrics={})
    rng = np.random.default_rng(100)
    session.parameters = []
    for name, shape in (("first", (3,)), ("middle", (37, 31)), ("last", (9,))):
        grad = xp.empty(shape, dtype=np.float32)
        grad[...] = xp.asarray(rng.standard_normal(shape, dtype=np.float32))
        session.parameters.append(SimpleNamespace(name=name, grad=grad, size=grad.size))
    count = sum(p.size for p in session.parameters)
    peer = np.memmap(tmp_path / "peer", mode="w+", dtype=np.float32, shape=(count,))
    peer[:] = rng.standard_normal(count, dtype=np.float32)
    session.buffers = {"peer-gradient": peer}
    return session, trainer, peer


def test_model_d_fused_peer_reduce_fallbacks(tmp_path, monkeypatch):
    from mini_llm import backend, heterogeneous_production as production

    assert backend.BACKEND_NAME == "numpy"
    session, trainer, peer = _reduction_session(tmp_path, np)
    monkeypatch.setattr(production, "_fused_peer_reduce", lambda *args: pytest.fail("unexpected fusion"))
    monkeypatch.setenv("MINI_LLM_MODEL_D_FUSED_PEER_REDUCE", "1")
    session._reduce_peer_gradients(trainer, 0.5, 0.5)  # NumPy
    runtime = SimpleNamespace(is_hip=True)
    monkeypatch.setattr(backend, "BACKEND_NAME", "cupy")
    monkeypatch.setattr(backend, "xp", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime),
                                                       ndarray=np.ndarray, asarray=np.asarray))
    session._reduce_peer_gradients(trainer, 0.5, 0.5)  # HIP
    runtime.is_hip = False
    trainer.model.config.is_model_d = False
    session._reduce_peer_gradients(trainer, 0.5, 0.5)
    trainer.model.config.is_model_d = True
    monkeypatch.delenv("MINI_LLM_MODEL_D_FUSED_PEER_REDUCE")
    session._reduce_peer_gradients(trainer, 0.5, 0.5)
    monkeypatch.setenv("MINI_LLM_MODEL_D_FUSED_PEER_REDUCE", "1")
    middle = session.parameters[1]
    middle.grad = middle.grad.T
    before = middle.grad.copy()
    session._reduce_peer_gradients(trainer, 0.5, 0.5)
    np.testing.assert_array_equal(middle.grad, before * 0.5 + peer[3:-9].reshape(before.shape) * 0.5)
    middle.grad = middle.grad.astype(np.float64, order="C")
    session._reduce_peer_gradients(trainer, 0.5, 0.5)


def test_model_d_fused_peer_reduce_bitwise(peer_reducer, tmp_path, monkeypatch):
    from mini_llm.backend import asnumpy

    xp, calls = peer_reducer
    session, trainer, peer = _reduction_session(tmp_path, xp)
    # Subnormals, signed zero and random cancellation across unaligned tile boundaries.
    session.parameters[0].grad[:] = xp.asarray(np.array([-0., 1.e-38, -1.], np.float32))
    peer[:3] = [-0., 1.e-38, 1.8]
    original = [p.grad.copy() for p in session.parameters]
    export = peer.copy()
    monkeypatch.delenv("MINI_LLM_MODEL_D_FUSED_PEER_REDUCE")
    assert session._reduce_peer_gradients(trainer, 18 / 28, 10 / 28) == []
    expected = [asnumpy(p.grad).copy() for p in session.parameters]
    assert not calls
    for p, grad in zip(session.parameters, original):
        p.grad[...] = grad
    monkeypatch.setenv("MINI_LLM_MODEL_D_FUSED_PEER_REDUCE", "1")
    result = session.synchronize_gradients(trainer, avg_loss=2., supervised_tokens=18,
                                           executed_tokens=20, microbatches=2, source_observations=[])
    assert len(calls) == 1
    assert result == dict(loss=76 / 28, supervised_tokens=28, executed_tokens=33, nominal_tokens=32)
    assert trainer.tokens_processed == 113
    for p, ref in zip(session.parameters, expected):
        np.testing.assert_array_equal(asnumpy(p.grad).view(np.uint32), ref.view(np.uint32))
    np.testing.assert_array_equal(peer, export)


def test_model_d_fused_peer_reduce_replay(peer_reducer, tmp_path):
    xp, calls = peer_reducer
    session, trainer, peer = _reduction_session(tmp_path, xp)
    stats = dict(avg_loss=2., supervised_tokens=18, executed_tokens=20,
                 microbatches=2, source_observations=[])
    trainer.tokens_processed += 20
    peer.fill(-5.)
    peer[[0, 520, 521, 1042, -1]] = [np.inf, np.nan, -np.inf, np.nan, -np.inf]
    result = session.synchronize_gradients(trainer, **stats)
    assert len(calls) == 1
    assert result["rejected"] == dict(reason="peer_nonfinite_export", replay_queued=True, parameters=[
        dict(name="first", nonfinite=1, nan=0, inf=1, max_finite_abs=5.),
        dict(name="middle", nonfinite=3, nan=2, inf=1, max_finite_abs=5.),
        dict(name="last", nonfinite=1, nan=0, inf=1, max_finite_abs=5.),
    ])
    assert trainer.tokens_processed == 100
    assert session.pending_replay["peer_microbatches"] == 7
    assert session.pending_replay["peer_supervised_tokens"] == 10
    peer.fill(1.)
    for p in session.parameters:
        p.grad.fill(0.)
    # The combined-gradient audit, not peer replay, owns bad local gradients.
    session.parameters[0].grad[0] = np.inf
    assert session.synchronize_gradients(trainer, **stats)["supervised_tokens"] == 28
    assert session.pending_replay is None and trainer.tokens_processed == 113
    assert len(calls) == 2


def test_peer_survives_owner_idle_longer_than_round_timeout(native, tmp_path):
    config_path = native[2]
    config = json.loads(config_path.read_text())
    config["timeout_s"] = 3
    config_path.write_text(json.dumps(config))
    owner = _trainer(native, tmp_path)

    with _session(owner, native) as session:
        owner.train_step()
        time.sleep(config["timeout_s"] + 0.25)
        assert session.process.poll() is None
        owner.train_step()
        assert owner.step == owner.optimizer.step_index == 2


def _weights(trainer):
    return {p.name: p.data.copy() for p in trainer.model.parameters()}


def _assert_tree_equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tree_equal(actual[key], expected[key])
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


def _serial_update(owner, peer):
    """Independent full-logit backward, globally normalized before one clip/update."""
    from mini_llm.optim.grad_clip import clip_grad_global_norm

    batches = []
    for sampler, count in ((owner, 2), (peer, 1)):
        for _ in range(count):
            batches.append(sampler.get_train_batch(return_metadata=True))
    total = sum(float(meta["target_loss_mask"].sum()) for _, _, meta in batches)
    owner.model.zero_grad()
    loss = 0.0
    for inputs, targets, meta in batches:
        logits, cache = owner.model.forward(
            inputs, dual_resolution_metadata=meta["dual_resolution_metadata"],
        )
        ce, loss_cache = owner.model.compute_loss(
            logits, targets, loss_mask=meta["target_loss_mask"],
        )
        weight = float(meta["target_loss_mask"].sum()) / total
        loss += float(ce) * weight
        owner.model.backward(owner.model.backward_loss(loss_cache) * weight, cache)
    norm, _, finite = clip_grad_global_norm(owner.optimization_parameters, owner.grad_clip)
    assert finite
    assert float(norm) > owner.grad_clip, "exercise clipping after global reduction"
    owner.optimizer.step(lr=owner.scheduler(owner.step))
    owner.model.refresh_compute_buffers()
    owner.optimizer.zero_grad()
    return loss, float(norm), total


@pytest.mark.parametrize("optimizer_kind", ["hybrid-muon", "adamw"])
def test_shared_update_matches_serial_native_global_token_mean(native, tmp_path, optimizer_kind):
    owner = _trainer(native, tmp_path, optimizer_kind=optimizer_kind)
    serial = _trainer(native, tmp_path / "serial", optimizer_kind=optimizer_kind)
    peer_sampler = _trainer(native, tmp_path / "serial-peer", peer=True,
                            optimizer_kind=optimizer_kind)
    assert owner.optimizer.kind == optimizer_kind
    expected_loss, expected_norm, total = _serial_update(serial, peer_sampler)

    with _session(owner, native) as session:
        loss, norm = owner.train_step()
        assert session.process.pid != __import__("os").getpid()
        assert session.process.poll() is None
        assert session.last_report["microbatches"] == 1
        assert session.last_report["supervised_tokens"] == 10
        assert owner.step == owner.optimizer.step_index == 1
        assert owner._last_step_supervised_tokens == total == 28
        assert owner.tokens_processed == 28
        assert sum(r["supervised_tokens"] for r in owner.source_metrics.values()) == total
        assert sum(r["microbatches"] for r in owner.source_metrics.values()) == 3
        assert loss == pytest.approx(expected_loss, rel=2e-6, abs=2e-6)
        assert norm == pytest.approx(expected_norm, rel=3e-5, abs=3e-6)
        for name, value in _weights(owner).items():
            np.testing.assert_allclose(
                value, _weights(serial)[name], rtol=3e-4, atol=3e-6, err_msg=name,
            )
    assert session.process.poll() == 0
    assert not list(tmp_path.glob("production-peer-*"))


def test_token_budget_peer_counts_original_draws(native, tmp_path, monkeypatch):
    monkeypatch.setenv("MINI_LLM_SHORT_BATCH_TOKENS", "24")
    monkeypatch.setenv("MINI_LLM_SHORT_BATCH_WINDOW", "512")
    from mini_llm.heterogeneous_production import _PeerHooks
    assert _PeerHooks.short_batch_window_limit == 128
    config = json.loads(native[2].read_text())
    config.update(batch_size=1, context_length=9, max_microbatches=4, warmup_microbatches=0)
    native[2].write_text(json.dumps(config))
    owner = _trainer(native, tmp_path)
    owner.grad_accum_steps = 4
    with _session(owner, native) as session:
        loss, norm = owner.train_step()
        assert np.isfinite(loss) and np.isfinite(norm)
        assert session.last_report["microbatches"] == 4
        assert session.last_report["supervised_tokens"] == 36
        assert owner._last_step_supervised_tokens == 72
        assert owner.tokens_processed == 72
        assert sum(r["microbatches"] for r in owner.source_metrics.values()) == 8
        assert sum(r["samples"] for r in owner.source_metrics.values()) == 8
        assert owner.step == owner.optimizer.step_index == 1


def test_peer_draw_pool_stops_between_groups_refills_and_reconstructs(native, tmp_path, monkeypatch):
    import socket
    from mini_llm.heterogeneous_production import _PeerHooks, sampler_state, restore_sampler
    from train_heterogeneous import Channel

    monkeypatch.setenv("MINI_LLM_SHORT_BATCH_TOKENS", "24")
    owner = _trainer(native, tmp_path)
    config = {"draw_pool": {"initial": 6, "refill": 2}, "timeout_s": 1}
    left, right = socket.socketpair()
    with left, right:
        owner_channel = Channel(left)
        hooks = _PeerHooks(Channel(right), {"config": config}, {})
        owner.accumulation_peer = hooks
        hooks.begin_step(owner)
        groups = owner._token_budget_batches(hooks.microsteps(owner))
        first = next(groups)
        assert first[1].shape == (2, 9)
        assert owner.tokens_processed == 0
        owner_channel.send(command="finish")
        assert list(groups) == []
        assert owner.tokens_processed == 18
        assert hooks.pool_report["pending"] == 4
        assert hooks.pool_report["new_draws"] == 6

        pending = [draw for draw, _ in hooks.draw_pool]
        state = sampler_state(owner)
        fresh = _PeerHooks(Channel(right), {"config": config, "pending_draws": pending}, {})

        def finish_next_round(hook):
            owner.accumulation_peer = hook
            hook.begin_step(owner)
            groups = owner._token_budget_batches(hook.microsteps(owner))
            batch = next(groups)
            owner_channel.send(command="finish")
            assert list(groups) == []
            return batch[1].copy(), [draw for draw, _ in hook.draw_pool]

        expected, expected_pending = finish_next_round(hooks)
        restore_sampler(owner, state)
        actual, actual_pending = finish_next_round(fresh)
        np.testing.assert_array_equal(actual, expected)
        assert actual_pending == expected_pending
        assert fresh.pool_report["carried_in"] == 4
        assert fresh.pool_report["new_draws"] == 2

        fresh.begin_step(owner)
        groups = owner._token_budget_batches(fresh.microsteps(owner))
        for _ in range(4):  # Three groups from the initial pool, one refill.
            next(groups)
        owner_channel.send(command="finish")
        assert list(groups) == []
        assert fresh.pool_report["refills"] == 1
        assert fresh.pool_report["new_draws"] == 4
        assert fresh.pool_report["pending"] == 0
        assert owner.tokens_processed == (2 + 2 + 8) * 9


@pytest.mark.parametrize("suffix", ["", "_pool256"])
def test_model_d_peer_profiles_inherit_context(suffix):
    profiles = Path(__file__).resolve().parents[1] / "ops/training/heterogeneous/configs"
    profile = profiles / f"model_d_5070ti_peer_dclm_4k{suffix}.json"
    assert "context_length" not in json.loads(profile.read_text())


def test_peer_pool_inherits_larger_context_without_resampling(native, tmp_path, monkeypatch):
    monkeypatch.setenv("MINI_LLM_SHORT_BATCH_TOKENS", "24")
    monkeypatch.setenv("NATIVE_GPU_LOG", "0")
    config = json.loads(native[2].read_text())
    config.update(batch_size=1, context_length=9, draw_pool={"initial": 5, "refill": 2})
    native[2].write_text(json.dumps(config))
    owner = _trainer(native, tmp_path)
    with _session(owner, native) as session:
        owner.train_step()
        state = session.state_dict(owner)
    saved = {"heterogeneous_state": state}
    pending = state["peer_pending_draws"]
    assert [draw["span"][3] for draw in pending] == [9] * 4
    del config["context_length"]
    native[2].write_text(json.dumps(config))
    grown = _trainer(native, tmp_path / "grown", owner_context=18)
    grown.step = owner.step
    with pytest.raises(ValueError, match="--allow-nonexact-resume"), _session(grown, native, saved):
        pass
    with _session(grown, native, saved, allow_nonexact_resume=True) as session:
        assert session.contract["peer"]["context_length"] == 18
        before = session.state_dict(grown)
        _assert_tree_equal(before["peer_sampler"], state["peer_sampler"])
        assert before["peer_pending_draws"] == pending
        grown.train_step()
        after = session.state_dict(grown)
        assert session.last_report["supervised_tokens"] == 9
        assert session.last_report["draw_pool"]["new_draws"] == 1
        assert after["peer_pending_draws"][:-1] == pending[1:]
        assert after["peer_pending_draws"][-1]["span"][3] == 18

    with pytest.raises(ValueError, match="context growth"), _session(
        owner, native, {"heterogeneous_state": after}, allow_nonexact_resume=True
    ):
        pass
    for pool in (None, {"initial": 3, "refill": 2}):
        config.pop("draw_pool", None)
        if pool:
            config["draw_pool"] = pool
        native[2].write_text(json.dumps(config))
        with pytest.raises(ValueError, match="cannot discard"), _session(
            grown, native, saved, allow_nonexact_resume=True
        ):
            pass


def test_pending_draw_mixture_reconciliation_keeps_active_shards_and_reindexes(tmp_path):
    from mini_llm.heterogeneous_production import _reconcile_pending_peer_draws

    old_path, new_path = str(tmp_path / "old.bin"), str(tmp_path / "new.bin")
    trainer = SimpleNamespace(
        train_source_shards={"kept": [new_path, old_path], "disabled": [old_path]},
        source_weights={"kept": 1.0, "disabled": 0.0},
        train_rng=np.random.default_rng(42),
        train_source_batch_counts={"kept": 7, "removed": 3},
    )
    base = dict(source="kept", shard_index=0, shard_path=old_path,
                shape_bucket="fine", span=[0, 16, 2, 9])
    pending = [base, dict(base, source="removed"), dict(base, source="disabled"),
               dict(base, shard_path=str(tmp_path / "missing.bin"))]
    original = deepcopy(pending)
    rng = deepcopy(trainer.train_rng.bit_generator.state)
    retained, discarded = _reconcile_pending_peer_draws(trainer, pending)
    assert retained == [dict(base, shard_index=1)]
    assert discarded == original[1:]
    assert pending == original
    assert retained[0]["span"] is not pending[0]["span"]
    assert trainer.train_rng.bit_generator.state == rng
    assert trainer.train_source_batch_counts == {"kept": 7, "removed": 3}


def test_pending_draw_mixture_reconciliation_supports_local_source(tmp_path):
    from mini_llm.heterogeneous_production import _reconcile_pending_peer_draws

    path = str(tmp_path / "train.bin")
    trainer = SimpleNamespace(train_source_shards=None, train_shard_paths=[path])
    draw = dict(source="local", shard_index=3, shard_path=path,
                shape_bucket="fine", span=[0, 16, 2, 9])
    retained, discarded = _reconcile_pending_peer_draws(trainer, [draw])
    assert retained == [dict(draw, shard_index=0)]
    assert discarded == []


@pytest.mark.parametrize("discarded_count", [0, 1, 4])
def test_peer_pending_mixture_change_requires_nonexact_and_records_transition(
        native, tmp_path, monkeypatch, capsys, discarded_count):
    monkeypatch.setenv("MINI_LLM_SHORT_BATCH_TOKENS", "24")
    monkeypatch.setenv("NATIVE_GPU_LOG", "0")
    config = json.loads(native[2].read_text())
    config.update(batch_size=1, context_length=9, max_microbatches=1,
                  warmup_microbatches=0, draw_pool={"initial": 5, "refill": 2})
    native[2].write_text(json.dumps(config))
    owner = _trainer(native, tmp_path)
    owner.local_mixture_manifest_sha256 = "old-mixture"
    with _session(owner, native) as session:
        owner.train_step()
        state = session.state_dict(owner)
    assert len(state["peer_pending_draws"]) == 4
    for draw in state["peer_pending_draws"][:discarded_count]:
        draw["source"] = "removed"
    saved = {"heterogeneous_state": state}
    original = deepcopy(saved)
    owner.local_mixture_manifest_sha256 = "new-mixture"
    with pytest.raises(ValueError, match="--allow-nonexact-resume"), _session(owner, native, saved):
        pass
    step, clock = owner.step, owner.optimizer.step_index
    rng = deepcopy(owner.train_rng.bit_generator.state)
    with _session(owner, native, saved, allow_nonexact_resume=True) as session:
        before = session.state_dict(owner)
        assert before["peer_pending_draws"] == state["peer_pending_draws"][discarded_count:]
        _assert_tree_equal(before["peer_sampler"], state["peer_sampler"])
        assert owner.step == step and owner.optimizer.step_index == clock
        assert owner.train_rng.bit_generator.state == rng
        event = before["history"][-1]
        assert event["change"] == "pending_peer_draws_mixture_transition"
        assert event["previous_mixture_sha256"] == "old-mixture"
        assert event["mixture_sha256"] == "new-mixture"
        assert event["retained_pending_draws"] == 4 - discarded_count
        assert event["discarded_pending_draws"] == state["peer_pending_draws"][:discarded_count]
        assert event["optimizer_state_preserved"]
        assert not event["bitwise_trajectory_preserved"]
        owner.train_step()
        assert owner.step == step + 1 and owner.optimizer.step_index == clock + 1
        assert session.last_report["draw_pool"]["carried_in"] == 4 - discarded_count
        owner.save()
        checkpoint = json.loads((Path(owner.checkpoint_dir) / "training_state.json").read_text())
        assert checkpoint["heterogeneous_state"]["history"][-1] == event
    assert saved == original
    assert f"retained {4-discarded_count} pending draws, discarded {discarded_count}" in capsys.readouterr().out


def test_peer_draw_pool_checkpoint_and_rejection_keep_pending_draws(native, tmp_path, monkeypatch):
    from mini_llm.checkpoint import load_checkpoint

    monkeypatch.setenv("MINI_LLM_SHORT_BATCH_TOKENS", "24")
    monkeypatch.setenv("NATIVE_GPU_LOG", "0")
    config = json.loads(native[2].read_text())
    config.update(batch_size=1, context_length=9, max_microbatches=1,
                  draw_pool={"initial": 5, "refill": 2})
    native[2].write_text(json.dumps(config))
    owner = _trainer(native, tmp_path)
    with _session(owner, native) as session:
        owner.train_step()
        owner.save()
        names = [p.name for p in owner.model.parameters()]
        params, optimizer_state, saved = load_checkpoint(owner.checkpoint_dir, param_names=names)
        state = saved["heterogeneous_state"]
        assert len(state["peer_pending_draws"]) == 4
        assert state["peer_sampler"]["tokens_processed"] == 9
        owner.train_step()
        expected_state = session.state_dict(owner)
        expected_weights = _weights(owner)

    restored = _trainer(native, tmp_path / "restored")
    for parameter in restored.model.parameters():
        parameter.data[...] = params[parameter.name]
    restored.model.refresh_compute_buffers()
    restored.optimizer.restore_checkpoint(optimizer_state, from_hybrid=True)
    restored.step = saved["step"]
    from mini_llm.heterogeneous_production import restore_sampler
    restore_sampler(restored, saved)
    restored.restore_source_metrics(saved["source_metrics"])
    # An inherited context must match the older explicit same-length contract.
    del config["context_length"]
    native[2].write_text(json.dumps(config))
    with _session(restored, native, saved) as session:
        assert session.contract == state["contract"]
        original = session._expect
        injected = False

        def bad_export(event):
            nonlocal injected
            result = original(event)
            if event == "exported" and not injected:
                injected = True
                session.buffers["peer-gradient"][0] = np.inf
            return result

        monkeypatch.setattr(session, "_expect", bad_export)
        with np.errstate(over="ignore", invalid="ignore"):
            _, norm = restored.train_step()
        assert injected and np.isnan(norm)
        assert restored.step == 1
        retry_state = session.state_dict(restored)
        assert retry_state["peer_pending_draws"] == state["peer_pending_draws"]
        _assert_tree_equal(retry_state["peer_sampler"], state["peer_sampler"])

        restored.train_step()
        assert restored.step == 2
        _assert_tree_equal(session.state_dict(restored), expected_state)
        _assert_tree_equal(_weights(restored), expected_weights)
        assert session.last_report["draw_pool"]["new_draws"] == 1
        assert sum(r["microbatches"] for r in restored.source_metrics.values()) == 6


def test_checkpoint_restores_peer_membership_and_next_full_update(native, tmp_path, capsys):
    from mini_llm.checkpoint import load_checkpoint
    from mini_llm.heterogeneous_production import restore_sampler, sampler_state

    owner = _trainer(native, tmp_path)
    with _session(owner, native) as session:
        owner.train_step()
        owner.save()
        names = [p.name for p in owner.model.parameters()]
        params, optimizer_state, saved = load_checkpoint(owner.checkpoint_dir, param_names=names)
        heterogeneous = saved["heterogeneous_state"]
        assert heterogeneous["contract"] == session.contract
        assert heterogeneous["contract"]["normalization"] == "global_supervised_tokens"
        assert heterogeneous["step"] == 1
        assert heterogeneous["parent_step"] == 0
        assert heterogeneous["history"][0]["optimizer_state_preserved"] is True
        peer_before = heterogeneous["peer_sampler"]
        assert peer_before["tokens_processed"] == 10
        assert sum(peer_before["train_source_supervised_tokens"].values()) == 10
        assert "train_rng_state" in peer_before
        assert optimizer_state["step"] == 1
        assert all(optimizer_state[group] for group in ("master_weights", "m", "v", "muon_m"))
        owner_before = sampler_state(owner)
        uninterrupted_result = owner.train_step()
        uninterrupted_weights = _weights(owner)
        uninterrupted_optimizer = deepcopy(owner.optimizer.checkpoint_state())
        uninterrupted_sampler = sampler_state(owner)
        uninterrupted_peer = session.state_dict(owner)["peer_sampler"]
        assert session.last_report["microbatches"] == 1

    restored = _trainer(native, tmp_path / "restored")
    for parameter in restored.model.parameters():
        parameter.data[...] = params[parameter.name]
    restored.model.refresh_compute_buffers()
    restored.optimizer.restore_checkpoint(optimizer_state, from_hybrid=True)
    restored.step = saved["step"]
    restore_sampler(restored, saved)
    restored.restore_source_metrics(saved["source_metrics"])
    _assert_tree_equal(sampler_state(restored), owner_before)

    # Reuse exactly the saved config, including log/work paths, sequentially.
    with _session(restored, native, saved) as session:
        _assert_tree_equal(session.state_dict(restored)["peer_sampler"], peer_before)
        resumed_result = restored.train_step()
        assert session.last_report["microbatches"] == 1
        assert restored.step == restored.optimizer.step_index == 2
        assert resumed_result == pytest.approx(uninterrupted_result, rel=1e-7, abs=1e-7)
        _assert_tree_equal(_weights(restored), uninterrupted_weights)
        _assert_tree_equal(restored.optimizer.checkpoint_state(), uninterrupted_optimizer)
        _assert_tree_equal(sampler_state(restored), uninterrupted_sampler)
        _assert_tree_equal(session.state_dict(restored)["peer_sampler"], uninterrupted_peer)
        assert restored.tokens_processed == 56
        assert sum(r["supervised_tokens"] for r in restored.source_metrics.values()) == 56

    changed = json.loads(native[2].read_text())
    changed["max_microbatches"] = 2
    native[2].write_text(json.dumps(changed))
    with _session(restored, native, saved) as changed_session:
        assert changed_session.contract["peer"]["max_microbatches"] == 2
        assert changed_session.contract != heterogeneous["contract"]
    assert "WARNING: heterogeneous topology/data contract changed" in capsys.readouterr().out
    assert not list(tmp_path.glob("production-peer-*"))


def test_warmup_preserves_sampler_weights_and_owner_optimizer_peer_has_no_masters(native, tmp_path):
    from mini_llm.heterogeneous_production import sampler_state, warmup
    from mini_llm.train_extended import _AccumulationOnlyOptimizer

    owner = _trainer(native, tmp_path)
    peer = _trainer(native, tmp_path / "peer", peer=True)
    assert isinstance(peer.optimizer, _AccumulationOnlyOptimizer)
    assert not peer.optimizer_enabled
    for name in ("master_weights", "m", "v", "muon_m", "adam", "muon"):
        assert not hasattr(peer.optimizer, name)
    for trainer in (owner, peer):
        before_sampler = sampler_state(trainer)
        before_weights = _weights(trainer)
        before_metrics = deepcopy(trainer.source_metrics)
        before_optimizer = (
            deepcopy(trainer.optimizer.checkpoint_state()) if trainer is owner else None
        )
        warmup(trainer, 1)
        assert trainer.step == trainer.optimizer.step_index == 0
        assert trainer.optimizer_enabled is (trainer is owner)
        assert getattr(trainer, "accumulation_peer", None) is None
        _assert_tree_equal(sampler_state(trainer), before_sampler)
        _assert_tree_equal(_weights(trainer), before_weights)
        _assert_tree_equal(trainer.source_metrics, before_metrics)
        assert all(not np.any(p.grad) for p in trainer.model.parameters())
        if trainer is owner:
            _assert_tree_equal(trainer.optimizer.checkpoint_state(), before_optimizer)
    with pytest.raises(RuntimeError, match="accumulation-only peers cannot update"):
        peer.optimizer.step()
