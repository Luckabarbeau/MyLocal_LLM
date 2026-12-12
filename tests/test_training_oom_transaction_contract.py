"""Deterministic pre-update OOM contract and a test-only rollback oracle.

These tests do not add or claim automatic OOM recovery in production. A real
CUDA OOM additionally needs allocator and heterogeneous protocol validation.
"""
from copy import deepcopy
import hashlib

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.heterogeneous_production import restore_sampler, sampler_state
from mini_llm import train_extended
from test_checkpoint_reproducibility_and_components import _model, _shard, _trainer

pytestmark = pytest.mark.skipif(BACKEND_NAME != "numpy", reason="deterministic CPU recovery oracle")


def _assert_tree_equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tree_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _assert_tree_equal(a, b)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


def _sample_trace(trainer, monkeypatch):
    original = trainer.get_train_batch
    trace = []

    def sampled(*args, **kwargs):
        result = original(*args, **kwargs)
        inputs, targets, metadata = result
        digest = hashlib.sha256()
        for value in (inputs, targets, metadata["target_loss_mask"],
                      metadata["target_valid_lengths"], metadata["document_starts"]):
            array = np.ascontiguousarray(value)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(memoryview(array).cast("B"))
        trace.append(digest.hexdigest())
        return result

    monkeypatch.setattr(trainer, "get_train_batch", sampled)
    return trace


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("checkpoint_blocks", [False, True])
def test_partial_backward_abort_and_whole_round_recompute_match_baseline(
        tmp_path, monkeypatch, grouped, checkpoint_blocks):
    monkeypatch.setenv("MINI_LLM_ACTIVATION_CHECKPOINT", "block" if checkpoint_blocks else "none")
    monkeypatch.setenv("MINI_LLM_SHORT_BATCH_TOKENS", "0")
    shard = _shard(tmp_path / "tokens.bin")
    baseline = _trainer(_model(), shard, tmp_path / "baseline", grad_accum_steps=4)
    interrupted = _trainer(_model(), shard, tmp_path / "interrupted", grad_accum_steps=4)
    for trainer in (baseline, interrupted):
        trainer.lm_head_chunk_tokens = 8
        if grouped:
            trainer.short_batch_tokens = 16
            trainer.short_batch_window = 2
    baseline_trace = _sample_trace(baseline, monkeypatch)
    interrupted_trace = _sample_trace(interrupted, monkeypatch)
    start_sampler = sampler_state(interrupted)
    start_optimizer = deepcopy(interrupted.optimizer.checkpoint_state())
    start_weights = {p.name: p.data.copy() for p in interrupted.model.parameters()}
    start_tokens = interrupted.supervised_tokens_total

    # Independently retain the normalized gradient before clipping/optimizer use.
    normalized_gradients = []
    clip = train_extended.clip_grad_global_norm

    def observed_clip(parameters, *args, **kwargs):
        parameters = list(parameters)
        normalized_gradients.append({p.name: p.grad.copy() for p in parameters})
        return clip(parameters, *args, **kwargs)

    monkeypatch.setattr(train_extended, "clip_grad_global_norm", observed_clip)
    expected_result = baseline.train_step()
    expected_trace = baseline_trace.copy()
    assert len(expected_trace) == 4
    assert len(normalized_gradients) == 1

    # Fail after an actual block backward has already mutated gradients, on
    # execution batch two. Earlier LM-head/final-norm work also stays partial.
    block = interrupted.model.blocks[-1]
    backward = block.backward
    calls = 0

    def injected(*args, **kwargs):
        nonlocal calls
        result = backward(*args, **kwargs)
        calls += 1
        if calls == 2:
            raise MemoryError("injected OOM after partial backward")
        return result

    monkeypatch.setattr(block, "backward", injected)
    with pytest.raises(MemoryError, match="injected OOM"):
        interrupted.train_step()
    assert calls == 2  # The trainer did not automatically retry.
    assert interrupted.step == interrupted.optimizer.step_index == 0
    assert interrupted.supervised_tokens_total == start_tokens
    _assert_tree_equal(interrupted.optimizer.checkpoint_state(), start_optimizer)
    for parameter in interrupted.model.parameters():
        np.testing.assert_array_equal(parameter.data, start_weights[parameter.name])
    assert sampler_state(interrupted) != start_sampler
    assert any(np.any(p.grad != 0) for p in interrupted.model.parameters())
    assert len(normalized_gradients) == 1  # Failure happened before clipping.
    assert interrupted_trace == expected_trace[:len(interrupted_trace)]

    # Explicit test-only rollback: clear ALL partial gradients, restore the
    # round-start sampler, and regenerate forward caches for the entire round.
    # Never retry a destructively consumed backward tape.
    monkeypatch.setattr(block, "backward", backward)
    interrupted.optimizer.zero_grad()
    restore_sampler(interrupted, start_sampler)
    interrupted_trace.clear()
    actual_result = interrupted.train_step()
    assert interrupted_trace == expected_trace
    np.testing.assert_array_equal(actual_result, expected_result)
    _assert_tree_equal(normalized_gradients[1], normalized_gradients[0])
    _assert_tree_equal(interrupted.optimizer.checkpoint_state(), baseline.optimizer.checkpoint_state())
    _assert_tree_equal(sampler_state(interrupted), sampler_state(baseline))
    _assert_tree_equal(interrupted.source_metrics, baseline.source_metrics)
    assert interrupted.step == baseline.step == 1
    for a, b in zip(interrupted.model.parameters(), baseline.model.parameters()):
        np.testing.assert_array_equal(a.data, b.data)

    # A second successful update catches delayed optimizer/sampler divergence.
    np.testing.assert_array_equal(interrupted.train_step(), baseline.train_step())
    _assert_tree_equal(interrupted.optimizer.checkpoint_state(), baseline.optimizer.checkpoint_state())
    _assert_tree_equal(sampler_state(interrupted), sampler_state(baseline))
    assert interrupted.step == baseline.step == 2
