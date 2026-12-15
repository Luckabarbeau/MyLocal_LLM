"""0102X: document-first length grouping, mask safety, optimizer parity."""
import collections
import weakref

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.data.dual_resolution_length_buckets import (
    regroup_dual_resolution_document_batches,
)
from mini_llm.ops.dual_resolution_attention import (
    build_dual_resolution_metadata, dual_resolution_loss_mask,
)

EOS = 99


def _batches(lengths, *, batch=2, cap=24, source="fineweb", shape_bucket="none"):
    results = []
    for j in range(0, len(lengths), batch):
        chosen = lengths[j:j + batch]
        width = max(chosen)
        if shape_bucket == "geometric":
            from mini_llm.data.token_shards import _dual_resolution_geometric_length
            width = _dual_resolution_geometric_length(width, cap)
        elif shape_bucket == "fine":
            from mini_llm.data.token_shards import _dual_resolution_fine_length
            width = _dual_resolution_fine_length(width, cap)
        x = np.full((batch, width), EOS, dtype=np.uint16)
        y = np.full_like(x, EOS)
        mask = np.zeros(x.shape, dtype=np.float32)
        for i, n in enumerate(chosen):
            token = j + i + 1
            x[i, :n] = token
            y[i, :n] = token + 20
            mask[i, :n] = 1
        meta = {
            "document_sampling_policy": "document_first_full_sequence",
            "document_aware": True,
            "document_starts": np.arange(j, j + batch, dtype=np.int64) * 1000,
            "document_ends": np.arange(j, j + batch, dtype=np.int64) * 1000 + 100,
            "target_source_starts": np.arange(j, j + batch, dtype=np.int64) * 1000,
            "target_valid_lengths": np.asarray(chosen, dtype=np.int64),
            "target_loss_mask": mask,
            "executed_sequence_length": width,
            "context_capacity": cap,
            "shape_bucket": shape_bucket,
            "dual_resolution_metadata": {"stale": True},
        }
        results.append((source, x, y, meta))
    return results


def _row_signatures(batches):
    rows = []
    for source, x, y, md in batches:
        for row, length in enumerate(md["target_valid_lengths"]):
            n = int(length)
            rows.append((source, n, tuple(x[row, :n]), tuple(y[row, :n]),
                         tuple(md["target_loss_mask"][row, :n]),
                         int(md["document_starts"][row]),
                         int(md["document_ends"][row]),
                         int(md["target_source_starts"][row])))
    return collections.Counter(rows)


@pytest.mark.parametrize("shape_bucket", ["none", "geometric", "fine"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_cost_aware_preserves_stable_rows_and_draws(shape_bucket, batch_size):
    lengths = [512, 4096, 512, 2048, 512, 4096, 512, 2048, 512, 512, 512, 512]
    batches = _batches(lengths, batch=batch_size, cap=4096, shape_bucket=shape_bucket)
    batches[0][1][0, 6] = EOS
    batches[0][3]["target_loss_mask"][0, 6] = 0
    kwargs = dict(batch_size=batch_size, context_length=4096, eos_token_id=EOS,
                  target_batch_tokens=8192, return_draw_indices=True)
    greedy, baseline = regroup_dual_resolution_document_batches(batches, **kwargs)
    state = np.random.get_state()
    result, stats = regroup_dual_resolution_document_batches(batches, cost_aware=True, **kwargs)
    np.testing.assert_equal(np.random.get_state(), state)
    assert _row_signatures(batches) == _row_signatures(result)
    assert [x.shape for _, x, _, _ in result] == [(2, 4096), (2, 2048), (8, 512)]
    assert stats["bucketed_rows"] == sum(lengths) < baseline["bucketed_rows"]
    assert stats["genuine_rows"] == sum(lengths) - 1
    assert stats["microbatches"] == len(greedy) == 3
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    assert [i for *_, md in result for i in md["draw_indices"]] == [
        i // batch_size for i in order]
    assert [i for *_, md in result for i in md["document_starts"]] == [
        i * 1000 for i in order]
    for _, x, _, md in result:
        assert md["sampled_microbatches"] == len(md["draw_indices"]) == len(x)
        assert "dual_resolution_metadata" not in md


@pytest.mark.parametrize("short, expected", [
    (1024, [(2, 2048), (2, 1024)]),  # substantial savings pay for one launch
    (1920, [(4, 2048)]),             # small savings do not
    (128, [(4, 2048)]),              # avoid a tiny new tail
])
def test_cost_aware_launch_tradeoff(short, expected):
    batches = _batches([2048, short, 2048, short], batch=1, cap=2048)
    kwargs = dict(batch_size=1, context_length=2048, eos_token_id=EOS,
                  target_batch_tokens=8192)
    for options in ({}, {"cost_aware": False}, {"cost_aware": True}):
        result, _ = regroup_dual_resolution_document_batches(batches, **kwargs, **options)
        shapes = [x.shape for _, x, _, _ in result]
        assert shapes == (expected if options.get("cost_aware") else [(4, 2048)])
        assert all("draw_indices" not in md for *_, md in result)


def test_cost_aware_rounded_width_strata_oversize_and_ties_across_groups():
    batches = _batches([2048, 2049, 2048, 2049], batch=1, cap=10000, shape_bucket="fine")
    batches.insert(1, _batches([9000], batch=1, cap=10000)[0])
    batches.extend(_batches([4096] * 3, batch=1, source="other", cap=10000,
                            shape_bucket="fine"))
    kwargs = dict(batch_size=1, context_length=10000, eos_token_id=EOS,
                  target_batch_tokens=8192, cost_aware=True, return_draw_indices=True)
    for _ in range(2):
        result, stats = regroup_dual_resolution_document_batches(batches, **kwargs)
        assert stats["strata"] == 3
        assert _row_signatures(result) == _row_signatures(batches)
        assert [(src, md["shape_bucket"], x.shape, md["draw_indices"])
                for src, x, _, md in result] == [
            ("fineweb", "fine", (2, 2176), [2, 4]),
            ("fineweb", "fine", (2, 2048), [0, 3]),
            ("fineweb", "none", (1, 9000), [1]),
            ("other", "fine", (2, 4096), [5, 6]),
            ("other", "fine", (1, 4096), [7]),
        ]


def test_cost_aware_without_token_budget_keeps_fixed_batches():
    batches = _batches([24, 2, 23, 3])
    kwargs = dict(batch_size=2, context_length=24, eos_token_id=EOS, return_draw_indices=True)
    default, baseline = regroup_dual_resolution_document_batches(batches, **kwargs)
    result, stats = regroup_dual_resolution_document_batches(batches, cost_aware=True, **kwargs)
    assert stats == baseline
    np.testing.assert_equal(result, default)


def test_repacking_preserves_all_documents_and_reduces_padding():
    batches = _batches([24, 2, 23, 3, 22, 4, 21, 5], cap=24)
    repacked, stats = regroup_dual_resolution_document_batches(
        batches, batch_size=2, context_length=24, eos_token_id=EOS)
    assert _row_signatures(batches) == _row_signatures(repacked)
    assert len(repacked) == len(batches)
    assert stats["original_rows"] == 2 * (24 + 23 + 22 + 21)
    assert stats["bucketed_rows"] == 2 * (24 + 22 + 5 + 3)
    assert stats["padding_saved_rows"] == stats["original_rows"] - stats["bucketed_rows"]
    assert stats["genuine_rows"] == sum([24, 2, 23, 3, 22, 4, 21, 5])
    for _, x, _, md in repacked:
        assert x.shape[1] == max(md["target_valid_lengths"])
        np.testing.assert_array_equal(
            dual_resolution_loss_mask(x, EOS, md["target_loss_mask"]),
            md["target_loss_mask"])
        for row, length in enumerate(md["target_valid_lengths"]):
            assert np.all(x[row, length:] == EOS)


def test_source_strata_no_cross_source_mixing():
    batches = (_batches([24, 2, 23, 3], source="github")
               + _batches([20, 4, 19, 5], source="finepdfs"))
    result, stats = regroup_dual_resolution_document_batches(
        batches, batch_size=2, context_length=24, eos_token_id=EOS)
    assert _row_signatures(batches) == _row_signatures(result)
    assert stats["strata"] == 2
    assert [item[0] for item in result] == ["github", "github", "finepdfs", "finepdfs"]


def test_batch_three_preserves_all_sampled_targets():
    batches = _batches([24, 1, 13, 23, 2, 14, 22, 3, 15], batch=3, cap=24)
    result, stats = regroup_dual_resolution_document_batches(
        batches, batch_size=3, context_length=24, eos_token_id=EOS)
    assert len(result) == 3
    assert _row_signatures(result) == _row_signatures(batches)
    assert stats["bucketed_rows"] < stats["original_rows"]


def test_geometric_padding_and_unscored_internal_eos():
    batches = _batches([13, 2, 11, 3], cap=24, shape_bucket="geometric")
    batches[0][1][0, 6] = EOS
    batches[0][3]["target_loss_mask"][0, 6] = 0
    result, _ = regroup_dual_resolution_document_batches(
        batches, batch_size=2, context_length=24, eos_token_id=EOS)
    assert _row_signatures(batches) == _row_signatures(result)
    for _, x, _, md in result:
        loss = dual_resolution_loss_mask(x, EOS, md["target_loss_mask"])
        np.testing.assert_array_equal(loss, md["target_loss_mask"])
        dual = build_dual_resolution_metadata(x, EOS, block_size=4)
        ends = dual["block_indices"][:, :, -1]
        if dual["block_valid"].size:
            dual["block_valid"] &= ends < md["target_valid_lengths"][:, None]
            for row, length in enumerate(md["target_valid_lengths"]):
                assert np.all(ends[row, dual["block_valid"][row]] < length)


def test_rejects_mask_that_scores_padding():
    batches = _batches([3, 7])
    batches[0][3]["target_loss_mask"][0, 5] = 1
    with pytest.raises(ValueError, match="padding"):
        regroup_dual_resolution_document_batches(
            batches, batch_size=2, context_length=24, eos_token_id=EOS)


@pytest.mark.parametrize("shape_bucket", ["none", "geometric", "fine"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_token_budget_bounds_padded_rows_and_preserves_documents(shape_bucket, batch_size):
    batches = _batches([2000, 7, 1900, 11, 1800, 13, 1700, 17],
                       batch=batch_size, cap=4096, shape_bucket=shape_bucket)
    # A genuine internal EOS is unscored, but its row must otherwise survive.
    batches[0][1][0, 6] = EOS
    batches[0][3]["target_loss_mask"][0, 6] = 0
    result, stats = regroup_dual_resolution_document_batches(
        batches, batch_size=batch_size, context_length=4096,
        eos_token_id=EOS, target_batch_tokens=8192)
    assert _row_signatures(result) == _row_signatures(batches)
    assert sum(x.shape[0] for _, x, _, _ in result) == 8
    assert len(result) != len(batches)
    assert stats["microbatches"] == len(result)
    assert stats["bucketed_rows"] == sum(x.size for _, x, _, _ in result)
    assert stats["genuine_rows"] == sum(
        np.count_nonzero(md["target_loss_mask"]) for _, _, _, md in batches)
    for _, x, y, md in result:
        assert x.size <= 8192
        assert md["sampled_microbatches"] == x.shape[0]
        assert md["executed_sequence_length"] == x.shape[1]
        assert "dual_resolution_metadata" not in md
        np.testing.assert_array_equal(
            dual_resolution_loss_mask(x, EOS, md["target_loss_mask"]),
            md["target_loss_mask"])
        for row, length in enumerate(md["target_valid_lengths"]):
            assert np.all(x[row, length:] == EOS)
            assert np.all(y[row, length:] == EOS)
            assert np.all(md["target_loss_mask"][row, length:] == 0)
    if batch_size == 1:
        assert stats["bucketed_rows"] > stats["original_rows"]
        assert stats["padding_saved_rows"] < 0


@pytest.mark.parametrize("shape_bucket", ["none", "geometric", "fine"])
def test_token_budget_keeps_long_documents_solo_and_ties_stable(shape_bucket):
    batches = _batches([3, 9000, 3, 5], batch=1, cap=10000,
                       shape_bucket=shape_bucket)
    result, _ = regroup_dual_resolution_document_batches(
        batches, batch_size=1, context_length=10000,
        eos_token_id=EOS, target_batch_tokens=8192)
    assert _row_signatures(result) == _row_signatures(batches)
    assert len(result) == 2
    assert result[0][1].shape[0] == 1
    np.testing.assert_array_equal(result[0][3]["target_valid_lengths"], [9000])
    np.testing.assert_array_equal(result[1][3]["target_valid_lengths"], [5, 3, 3])
    np.testing.assert_array_equal(result[1][3]["document_starts"], [3000, 0, 2000])
    for _, x, _, md in result:
        assert x.size <= 8192 or x.shape[0] == 1
        assert md["sampled_microbatches"] == x.shape[0]


def test_token_budget_keeps_source_and_shape_policy_strata_separate():
    batches = (_batches([20, 3], batch=1, source="github")
               + _batches([18, 2], batch=1, source="finepdfs")
               + _batches([19, 4], batch=1, source="github", shape_bucket="fine"))
    result, stats = regroup_dual_resolution_document_batches(
        batches, batch_size=1, context_length=24, eos_token_id=EOS,
        target_batch_tokens=64)
    assert _row_signatures(result) == _row_signatures(batches)
    assert stats["strata"] == 3
    assert [(source, md["shape_bucket"]) for source, _, _, md in result] == [
        ("github", "none"), ("finepdfs", "none"), ("github", "fine")]
    assert all(x.shape[0] == 2 for _, x, _, _ in result)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_default_matches_explicit_zero_budget(batch_size):
    batches = _batches([24, 2, 23, 3], batch=batch_size)
    kwargs = dict(batch_size=batch_size, context_length=24, eos_token_id=EOS)
    default, default_stats = regroup_dual_resolution_document_batches(batches, **kwargs)
    zero, zero_stats = regroup_dual_resolution_document_batches(
        batches, **kwargs, target_batch_tokens=0)
    assert default_stats == zero_stats
    assert len(default) == len(zero) == len(batches)
    assert default_stats["bucketed_rows"] <= default_stats["original_rows"]
    for (source_a, x_a, y_a, md_a), (source_b, x_b, y_b, md_b) in zip(default, zero):
        assert source_a == source_b
        np.testing.assert_array_equal(x_a, x_b)
        np.testing.assert_array_equal(y_a, y_b)
        assert x_a.shape[0] == batch_size
        assert md_a.keys() == md_b.keys()
        assert "sampled_microbatches" not in md_a
        for key in md_a:
            np.testing.assert_equal(md_a[key], md_b[key])


def test_grouping_releases_completed_device_metadata_before_next_group():
    from mini_llm.train_extended import ExtendedTrainer

    class DeviceMarker:
        pass

    trainer = ExtendedTrainer.__new__(ExtendedTrainer)
    trainer.short_batch_window = 1
    trainer.short_batch_tokens = 16
    trainer.seq_length = 24
    trainer.eos_token_id = EOS
    trainer.tokens_processed = 0
    trainer._last_train_batch_source = "fineweb"
    sampled = iter(_batches([3, 4], batch=1))
    trainer.get_train_batch = lambda **kwargs: next(sampled)[1:]
    trainer._dual_resolution_batch_metadata = lambda inputs: {
        "target_loss_mask": np.ones(inputs.shape, dtype=np.float32),
        "dual_resolution_metadata": {
            "block_indices": np.empty((inputs.shape[0], 0, 4), dtype=np.int64),
            "device_marker": DeviceMarker(),
        },
    }
    groups = trainer._token_budget_batches(range(2))
    group = next(groups)
    previous = weakref.ref(group[3]["dual_resolution_metadata"]["device_marker"])
    del group
    group = next(groups)
    assert previous() is None
    final = weakref.ref(group[3]["dual_resolution_metadata"]["device_marker"])
    del group
    with pytest.raises(StopIteration):
        next(groups)
    assert final() is None


def test_grouped_backward_failure_reports_execution_shape_and_draw_count(tmp_path, monkeypatch):
    from test_dual_resolution_document_sampling_0102e import _trainer
    trainer = _trainer(tmp_path, documents=[[1, 2, 3, 4, 5]], cap=24, batch=1)
    trainer.grad_accum_steps = 4
    trainer.gradient_accumulation_weighting = "supervised_tokens"
    trainer.short_batch_tokens = 24
    trainer.lm_head_chunk_tokens = 8

    def fail(*args, **kwargs):
        raise RuntimeError("test backward failure")

    monkeypatch.setattr(trainer.model, "backward_body", fail)
    with pytest.raises(RuntimeError, match="test backward failure") as caught:
        trainer.train_step()
    notes = " ".join(caught.value.__notes__)
    assert "execution_batch=1" in notes
    assert "shape=(4, 5)" in notes
    assert "completed_draws=0" in notes
    assert "current_draws=4" in notes


def test_grouped_trainer_drops_head_and_completed_prepared_metadata(tmp_path, monkeypatch):
    from test_dual_resolution_document_sampling_0102e import _trainer

    class Marker:
        pass

    trainer = _trainer(tmp_path, documents=[[1, 2, 3, 4, 5]], cap=24, batch=1)
    trainer.grad_accum_steps = 4
    trainer.gradient_accumulation_weighting = "supervised_tokens"
    trainer.short_batch_tokens = 16
    trainer.short_batch_window = 1
    trainer.lm_head_chunk_tokens = 8
    forward = trainer.model.forward_body
    backward = trainer.model.backward_body
    heads = []
    prepared_markers = []

    def observed_forward(*args, **kwargs):
        assert all(reference() is None for reference in prepared_markers)
        result = forward(*args, **kwargs)
        heads.append(weakref.ref(result[0]))
        metadata = kwargs["dual_resolution_metadata"]
        prepared = metadata["_dual_resolution_device_metadata_0102f"][1]
        prepared["test_marker"] = marker = Marker()
        prepared_markers.append(weakref.ref(marker))
        return result

    def observed_backward(*args, **kwargs):
        assert heads[-1]() is None
        return backward(*args, **kwargs)

    monkeypatch.setattr(trainer.model, "forward_body", observed_forward)
    monkeypatch.setattr(trainer.model, "backward_body", observed_backward)
    trainer.train_step()
    assert len(heads) == 4
    assert all(reference() is None for reference in heads + prepared_markers)


def test_rejects_negative_token_budget():
    with pytest.raises(ValueError, match="target_batch_tokens"):
        regroup_dual_resolution_document_batches(
            _batches([3], batch=1), batch_size=1, context_length=24,
            eos_token_id=EOS, target_batch_tokens=-1)


@pytest.mark.skipif(BACKEND_NAME != "numpy", reason="CPU optimizer parity only")
def test_real_trainer_optimizer_parity_and_executed_token_accounting(monkeypatch, tmp_path):
    from test_dual_resolution_document_sampling_0102e import _trainer
    # The two trainers see identical RNG/shard draws. Grouping changes the
    # microbatch order but not the set of training targets or their weights.
    docs = [list(range(1, 23)), [30, 31], list(range(40, 58)), [60, 61, 62],
            list(range(65, 75))]
    (tmp_path / "original").mkdir()
    (tmp_path / "bucketed").mkdir()
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_ACCUM_LENGTH_BUCKETS", "0")
    a = _trainer(tmp_path / "original", documents=docs, cap=24, batch=2)
    b = _trainer(tmp_path / "bucketed", documents=docs, cap=24, batch=2)
    b.dual_accum_length_buckets = True
    for trainer in (a, b):
        trainer.grad_accum_steps = 4
        trainer.gradient_accumulation_weighting = "supervised_tokens"
    loss_a, norm_a = a.train_step()
    loss_b, norm_b = b.train_step()
    assert np.isfinite(loss_a) and np.isfinite(loss_b)
    assert abs(loss_a - loss_b) < 2e-4
    assert abs(float(norm_a) - float(norm_b)) < 2e-3
    assert a._last_step_supervised_tokens == b._last_step_supervised_tokens
    assert b._last_step_executed_tokens <= a._last_step_executed_tokens
    assert a.tokens_processed == a._last_step_executed_tokens
    assert b.tokens_processed == b._last_step_executed_tokens
    assert b._last_step_dual_bucket["padding_saved_rows"] == (
        a._last_step_executed_tokens - b._last_step_executed_tokens)
    assert a.train_source_supervised_tokens == b.train_source_supervised_tokens
    assert a._last_step_source_metrics["local"]["supervised_tokens"] == (
        b._last_step_source_metrics["local"]["supervised_tokens"]
    )
    for pa, pb in zip(a.model.parameters(), b.model.parameters()):
        np.testing.assert_allclose(np.asarray(pa.data), np.asarray(pb.data), atol=2e-4, rtol=2e-4)


@pytest.mark.skipif(BACKEND_NAME != "numpy", reason="CPU optimizer parity only")
@pytest.mark.parametrize("window", [1, 7, 128, 512])
def test_token_budget_trainer_preserves_draws_gradient_and_sampling_state(monkeypatch, tmp_path, window):
    from test_dual_resolution_document_sampling_0102e import _trainer
    docs = [list(range(1, 23)), [30, 31], list(range(40, 58)), [60, 61, 62], list(range(65, 75))]
    trainers = []
    for name in ("original", "budget"):
        path = tmp_path / name
        path.mkdir()
        trainers.append(_trainer(path, documents=docs, cap=24, batch=1))
    a, b = trainers
    for trainer in trainers:
        trainer.grad_accum_steps = 16
        trainer.gradient_accumulation_weighting = "supervised_tokens"
    b.short_batch_tokens = 16
    b.short_batch_window = window
    loss_a, norm_a = a.train_step()
    loss_b, norm_b = b.train_step()
    assert loss_b == pytest.approx(loss_a, abs=2e-5)
    assert norm_b == pytest.approx(norm_a, abs=2e-4)
    assert a.train_rng.bit_generator.state == b.train_rng.bit_generator.state
    assert a.current_train_shard_idx == b.current_train_shard_idx
    assert a.train_source_batch_counts == b.train_source_batch_counts
    assert a.train_source_supervised_tokens == b.train_source_supervised_tokens
    assert a._last_step_supervised_tokens == b._last_step_supervised_tokens
    for trainer in trainers:
        assert trainer.tokens_processed == trainer._last_step_executed_tokens
        assert trainer._last_step_source_metrics["local"]["microbatches"] == 16
        assert trainer._last_step_source_metrics["local"]["samples"] == 16
    for pa, pb in zip(a.model.parameters(), b.model.parameters()):
        np.testing.assert_allclose(pa.grad, pb.grad, atol=2e-5, rtol=2e-4)
        np.testing.assert_allclose(pa.data, pb.data, atol=2e-4, rtol=2e-4)
