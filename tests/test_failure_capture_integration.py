"""Capture real native trainer failures without production data or GPU allocation."""
import json

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.diagnostics.failure_capture import load_failure_capture
from test_checkpoint_reproducibility_and_components import _model, _shard, _trainer
from test_heterogeneous_production import native, _session

pytestmark = pytest.mark.skipif(BACKEND_NAME != "numpy", reason="CPU fault injection")


def _enable(monkeypatch, directory):
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_DIR", str(directory))
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_MAX_MIB", "32")
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_MAX_BATCHES", "8")
    monkeypatch.setenv("NATIVE_GPU_LOG", "0")


@pytest.mark.parametrize("grouped", [False, True])
def test_trainer_captures_actual_failed_execution_with_gpu_logging_off(tmp_path, monkeypatch, grouped):
    directory = tmp_path / "captures"
    _enable(monkeypatch, directory)
    shard = _shard(tmp_path / "tokens.bin")
    trainer = _trainer(_model(), shard, tmp_path / "checkpoint", grad_accum_steps=4)
    trainer.lm_head_chunk_tokens = 8
    trainer.failure_capture_role = "owner-test"
    trainer.failure_capture_run_id = "fault-injection"
    if grouped:
        trainer.short_batch_tokens = 16
        trainer.short_batch_window = 2
    observed = []
    forward = trainer.model.forward_body
    backward = trainer.model.backward_body
    calls = 0

    def recorded_forward(inputs, *args, **kwargs):
        observed.append(np.array(inputs, copy=True))
        return forward(inputs, *args, **kwargs)

    def fail_after_backward(*args, **kwargs):
        nonlocal calls
        result = backward(*args, **kwargs)
        calls += 1
        if calls == 2:
            raise MemoryError("integration injected OOM")
        return result

    monkeypatch.setattr(trainer.model, "forward_body", recorded_forward)
    monkeypatch.setattr(trainer.model, "backward_body", fail_after_backward)
    with pytest.raises(MemoryError, match="integration injected OOM") as failure:
        trainer.train_step()
    bundles = list(directory.glob("*.failure-*"))
    assert len(bundles) == 1
    manifest, batches = load_failure_capture(bundles[0])
    assert manifest["role"] == "owner-test"
    assert manifest["run_id"] == "fault-injection"
    assert not manifest["numerical_replay_ready"]
    assert manifest["batch_payloads_complete"]
    assert manifest["current_failure"]["retained"]
    assert len(batches) == len(observed) == 2
    assert batches[-1]["execution_batch"] == 2
    assert batches[-1]["phase"] == "training"
    for captured, actual in zip(batches, observed):
        np.testing.assert_array_equal(captured["inputs"], actual)
        assert captured["targets"].shape == actual.shape
        assert captured["loss_mask"].shape == actual.shape
        assert captured["source"] == "local"
    assert any(str(bundles[0]) in note for note in failure.value.__notes__)
    assert trainer.step == trainer.optimizer.step_index == 0
    assert not list((tmp_path / "checkpoint").glob("training_state.json"))
    with pytest.raises(ValueError, match="missing weights"):
        load_failure_capture(bundles[0], require_numerical=True)


def test_enabled_capture_does_not_change_a_successful_update(tmp_path, monkeypatch):
    from mini_llm.heterogeneous_production import sampler_state
    from test_heterogeneous_production import _assert_tree_equal

    monkeypatch.delenv("MINI_LLM_FAILURE_CAPTURE_DIR", raising=False)
    shard = _shard(tmp_path / "tokens.bin")
    baseline = _trainer(_model(), shard, tmp_path / "baseline")
    captured = _trainer(_model(), shard, tmp_path / "captured")
    expected = baseline.train_step()
    directory = tmp_path / "captures"
    _enable(monkeypatch, directory)
    actual = captured.train_step()
    np.testing.assert_array_equal(actual, expected)
    for a, b in zip(captured.model.parameters(), baseline.model.parameters()):
        np.testing.assert_array_equal(a.data, b.data)
    _assert_tree_equal(captured.optimizer.checkpoint_state(), baseline.optimizer.checkpoint_state())
    _assert_tree_equal(sampler_state(captured), sampler_state(baseline))
    assert not directory.exists()  # No bundle is written on a healthy update.


def test_owner_and_peer_failure_bundles_share_identity_without_gpu_logging(native, tmp_path, monkeypatch):
    from test_heterogeneous_production import _trainer as peer_trainer

    directory = tmp_path / "captures"
    _enable(monkeypatch, directory)
    owner = peer_trainer(native, tmp_path)

    def fail(*args, **kwargs):
        raise MemoryError("owner injected OOM with peer active")

    with pytest.raises(MemoryError, match="owner injected OOM"):
        with _session(owner, native):
            monkeypatch.setattr(owner.model, "backward_body", fail)
            owner.lm_head_chunk_tokens = 8
            owner.train_step()
    manifests = [load_failure_capture(path)[0] for path in directory.glob("*.failure-*")]
    assert len(manifests) == 2
    assert {manifest["role"] for manifest in manifests} == {"owner-numpy", "peer-numpy"}
    assert len({manifest["run_id"] for manifest in manifests}) == 1
    assert all(not manifest["numerical_replay_ready"] for manifest in manifests)
