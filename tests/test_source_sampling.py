"""Source-mix calibration and CPU integration on synthetic packed shards."""

from collections import Counter
from copy import deepcopy
import json
import os

import numpy as np
import pytest

from mini_llm.data.source_sampling import (
    calibrate_source_sampling,
    corrected_source_probabilities,
    validate_source_sampling_resume,
)
from test_heterogeneous_production import _session, native


EOS = 63
CAP = 24
WEIGHTS = {"short": 2.0, "long": 1.0}


def _write_shard(path, *span_lengths, token=11, tail=0):
    """Lengths include EOS; a one-token span is EOS alone."""
    tokens = np.full(sum(span_lengths) + tail, token, dtype=np.uint16)
    tokens[np.cumsum(span_lengths, dtype=np.int64) - 1] = EOS
    tokens.tofile(path)
    return path


def _calibrate(paths, weights, *, context_length=CAP, eos_token_id=EOS, **kwargs):
    return calibrate_source_sampling(
        paths, weights, context_length=context_length, eos_token_id=eos_token_id, **kwargs,
    )


@pytest.mark.parametrize(
    "weights,means,expected",
    [
        ({"a": 1, "b": 1}, {"a": 5, "b": 5}, {"a": 0.5, "b": 0.5}),
        ({"a": 1, "b": 3}, {"a": 5, "b": 5}, {"a": 0.25, "b": 0.75}),
        ({"a": 1, "b": 1}, {"a": 2, "b": 8}, {"a": 0.8, "b": 0.2}),
        ({"a": 3, "b": 2}, {"a": 2, "b": 8}, {"a": 6 / 7, "b": 1 / 7}),
    ],
)
def test_corrected_draws_deliver_requested_token_weights(weights, means, expected):
    probabilities = corrected_source_probabilities(weights, means)
    assert probabilities == pytest.approx(expected)
    tokens = {name: p * means[name] for name, p in probabilities.items()}
    assert {name: n / sum(tokens.values()) for name, n in tokens.items()} == pytest.approx(
        {name: w / sum(weights.values()) for name, w in weights.items()}
    )


def test_temporary_coding_cap_preserves_gaps_and_exact_calibration(tmp_path):
    from mini_llm.data.source_sampling import source_sampling_document_index
    from mini_llm.data.token_shards import _sample_document_span

    path = _write_shard(tmp_path / 'capped.bin', 3, 4, 9001, 7, 5)
    index = source_sampling_document_index(
        path, np.fromfile(path, dtype=np.uint16), EOS,
        trust_existing_indices=False, max_content_tokens=8192)
    assert [index.span(i) for i in range(index.document_count)] == [(3, 7), (9008, 9015)]
    assert index.sampling_token_count == 11
    rng = np.random.default_rng(42)
    assert {_sample_document_span(index, rng) for _ in range(100)} == {(3, 7), (9008, 9015)}
    stats = _calibrate({'codenet_accepted': [path], 'taco_train': [path]},
                       {'codenet_accepted': 1, 'taco_train': 1})
    assert stats['source_length_limits'] == {'codenet_accepted': 8192, 'taco_train': 8192}
    assert stats['exclude_shard_edge_fragments']
    for record in stats['sources'].values():
        assert record['mean'] == pytest.approx((4*3 + 7*6)/11)
        assert record['documents'] == 2
        assert record['probability'] == .5
    plain = _calibrate({'plain': [path]}, {'plain': 1})
    assert 'source_length_limits' not in plain
    with pytest.raises(ValueError, match='--allow-nonexact-resume'):
        validate_source_sampling_resume(plain, stats)


def test_temporary_cap_is_cached_and_keeps_validation_unchanged(tmp_path):
    from collections import OrderedDict
    from types import SimpleNamespace
    from mini_llm.train_extended import ExtendedTrainer

    path = _write_shard(tmp_path / 'cached.bin', 3, 4, 9001, 7, 5)
    data = np.fromfile(path, dtype=np.uint16)
    cache = OrderedDict()
    owner = SimpleNamespace(
        source_sampling={'mode': 'supervised_tokens', 'trust_existing_indices': False,
                         'source_length_limits': {'codenet_accepted': 8192}},
        eos_token_id=EOS, document_indices=cache, document_index_cache_size=8)
    get = ExtendedTrainer._get_document_index
    index = get(owner, cache, ('codenet_accepted', 0), path, data)
    assert get(owner, cache, ('codenet_accepted', 0), path, data) is index
    validation = get(owner, OrderedDict(), ('codenet_accepted', 0), path, data)
    assert validation.document_count == 5
    assert index.document_count == 2


def test_pending_coding_draws_obey_new_cap_without_advancing_rng(tmp_path):
    from types import SimpleNamespace
    from mini_llm.heterogeneous_production import _reconcile_pending_peer_draws

    path = _write_shard(tmp_path / 'pending.bin', 3, 4, 9001, 7, 5)
    owner = SimpleNamespace(
        train_source_shards={'codenet_accepted': [str(path)]},
        source_weights={'codenet_accepted': 1}, eos_token_id=EOS,
        source_sampling={'source_length_limits': {'codenet_accepted': 8192},
                         'trust_existing_indices': False}, train_rng=np.random.default_rng(42))
    base = dict(source='codenet_accepted', shard_path=str(path), shard_index=0,
                shape_bucket='none')
    pending = [dict(base, span=[3, 7, 3, 3]), dict(base, span=[7, 9008, 7, 24]),
               dict(base, span=[0, 3, 0, 2])]
    rng = deepcopy(owner.train_rng.bit_generator.state)
    kept, discarded = _reconcile_pending_peer_draws(owner, pending)
    assert kept == pending[:1] and discarded == pending[1:]
    assert owner.train_rng.bit_generator.state == rng


def test_zero_rare_and_single_source_probabilities():
    assert corrected_source_probabilities({"only": 21}, {"only": 13}) == {"only": 1.0}
    probabilities = corrected_source_probabilities(
        {"common": 1.0, "rare": 1e-10, "disabled": 0.0},
        {"common": 2, "rare": 10, "disabled": 1},
    )
    assert probabilities["disabled"] == 0.0
    assert probabilities["rare"] == pytest.approx(2e-11 / (1 + 2e-11), rel=1e-12, abs=0)
    assert sum(probabilities.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "weights,means",
    [
        ({}, {}),
        ({"a": 0}, {"a": 2}),
        ({"a": 1, "b": -1}, {"a": 2, "b": 2}),
        ({"a": float("nan")}, {"a": 2}),
        ({"a": float("inf")}, {"a": 2}),
        ({"a": 1}, {"a": 0}),
        ({"a": 1}, {"a": -2}),
        ({"a": 1}, {"a": float("nan")}),
        ({"a": 1}, {"a": float("inf")}),
        ({"a": 1}, {"b": 2}),
    ],
)
def test_invalid_source_probability_inputs(weights, means):
    with pytest.raises(ValueError):
        corrected_source_probabilities(weights, means)


def test_exact_index_calibration_is_token_weighted_within_shard_and_round_robin_across_shards(tmp_path):
    large = _write_shard(tmp_path / "large.bin", 2, 6, 12)
    fragment = _write_shard(tmp_path / "fragment.bin", tail=4)
    fixed = _write_shard(tmp_path / "fixed.bin", 3)
    stats = _calibrate(
        {"mixed": [large, fragment], "fixed": [fixed]},
        {"mixed": 3, "fixed": 1}, context_length=8,
    )
    assert stats["mode"] != "documents"
    assert stats["identity"] and stats["method"]
    assert stats["context_length"] == 8
    assert json.loads(json.dumps(stats, allow_nan=False)) == stats

    # Shard 1 outcomes are 1, 5, 8 pairs, drawn with masses 2, 6, 12.
    # Shard 2 yields 3 pairs. Its entire shard has a 1/2 chance, not 4/24.
    large_mean = (2 * 1 + 6 * 5 + 12 * 8) / 20
    large_second_moment = (2 * 1 + 6 * 5**2 + 12 * 8**2) / 20
    mixed_mean = (large_mean + 3) / 2
    probability = (0.75 / mixed_mean) / (0.75 / mixed_mean + 0.25 / 2)
    assert stats["sources"]["mixed"] == pytest.approx({
        "weight": 0.75, "probability": probability, "mean": mixed_mean,
        "variance": (large_second_moment + 3**2) / 2 - mixed_mean**2,
        "between_shard_variance": (large_mean - 3)**2 / 4,
        "documents": 4, "shards": 2,
    })
    assert stats["sources"]["fixed"] == pytest.approx({
        "weight": 0.25, "probability": 1 - probability, "mean": 2,
        "variance": 0, "between_shard_variance": 0, "documents": 1, "shards": 1,
    })
    assert stats["original_mean"] == pytest.approx(0.75 * mixed_mean + 0.25 * 2)
    assert stats["corrected_mean"] == pytest.approx(probability * mixed_mean + (1 - probability) * 2)


def test_calibration_counts_the_one_token_rejection_and_32_attempt_fallback(tmp_path):
    # A high singleton fraction makes the fallback material; its mass goes
    # to the first usable span, not to a zero-pair outcome or the longest span.
    shard = _write_shard(tmp_path / "singletons.bin", 1, 2, 6, *([1] * 999))
    entry = _calibrate({"only": [shard]}, {"only": 1})["sources"]["only"]
    long_probability = (1 - (1000 / 1008)**32) * 6 / 8
    assert entry["probability"] == 1.0
    assert entry["mean"] == pytest.approx(1 + 4 * long_probability)
    assert entry["variance"] == pytest.approx(4**2 * long_probability * (1 - long_probability))
    assert entry["between_shard_variance"] == pytest.approx(0)


@pytest.mark.parametrize("invalid", ["no_packed_paths", "no_next_token_pair", "unknown_source"])
def test_calibration_rejects_unusable_positive_weight_sources(tmp_path, invalid):
    shard = _write_shard(tmp_path / "good.bin", 3)
    unusable = _write_shard(tmp_path / "singletons.bin", 1, 1, 1)
    paths = {
        "no_packed_paths": {"good": [shard], "bad": []},
        "no_next_token_pair": {"good": [shard], "bad": [unusable]},
        "unknown_source": {"good": [shard]},
    }[invalid]
    with pytest.raises(ValueError):
        _calibrate(paths, {"good": 1, "bad": 1})


@pytest.mark.parametrize("context_length", [1024, 8192, 32768, 65536])
def test_calibration_clips_supervised_pairs_not_anchor_mass(tmp_path, context_length):
    shard = _write_shard(tmp_path / "lengths.bin", 7, 70001)
    stats = _calibrate({"only": [shard]}, {"only": 1}, context_length=context_length)
    expected = (7 * 6 + 70001 * context_length) / 70008
    assert stats["context_length"] == context_length
    assert stats["sources"]["only"]["mean"] == pytest.approx(expected)
    assert stats["original_mean"] == stats["corrected_mean"] == pytest.approx(expected)


@pytest.mark.parametrize("change", ["context", "manifest", "tokenizer", "eos", "shard_mtime", "shard_size"])
def test_calibration_cache_fingerprint_invalidates_changed_inputs(tmp_path, change):
    shard = _write_shard(tmp_path / "data.bin", 2, 8)
    paths, weights = {"only": [shard]}, {"only": 1}
    cache = tmp_path / "cache"
    kwargs = dict(context_length=16, eos_token_id=EOS,
                  manifest_sha256="a" * 64, tokenizer_sha256="b" * 64)
    first = _calibrate(paths, weights, cache_dir=cache, **kwargs)
    assert any(path.is_file() for path in cache.rglob("*"))
    assert _calibrate(paths, weights, cache_dir=cache, **kwargs) == first

    if change == "context":
        kwargs["context_length"] = 4
    elif change == "manifest":
        kwargs["manifest_sha256"] = "c" * 64
    elif change == "tokenizer":
        kwargs["tokenizer_sha256"] = "d" * 64
    elif change == "eos":
        kwargs["eos_token_id"] = EOS - 1  # no boundary until the physical shard end
    elif change == "shard_mtime":
        stat = shard.stat()
        os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    else:
        _write_shard(shard, 2, 14)

    changed = _calibrate(paths, weights, cache_dir=cache, **kwargs)
    fresh = _calibrate(paths, weights, **kwargs)
    assert changed == fresh
    assert changed["identity"] != first["identity"]
    expected = {"context": 3.4, "eos": 9.0, "shard_size": 11.5}.get(change, 5.8)
    assert changed["sources"]["only"]["mean"] == pytest.approx(expected)


def test_resume_contract_allows_only_exact_match_or_explicit_fork(tmp_path):
    shard = _write_shard(tmp_path / "resume.bin", 2, 30)
    original = _calibrate({"only": [shard]}, {"only": 1})
    saved = json.loads(json.dumps(original))
    changed = _calibrate({"only": [shard]}, {"only": 1}, context_length=16)
    documents = {"mode": "documents"}
    for before, after in [(saved, original), (None, None), (None, documents), (documents, None)]:
        assert validate_source_sampling_resume(before, after) is None
    for before, after in [(saved, changed), (documents, original), (saved, documents)]:
        with pytest.raises(ValueError):
            validate_source_sampling_resume(before, after)
        fork = validate_source_sampling_resume(before, after, allow_changes=True)
        assert isinstance(fork, dict) and fork


@pytest.fixture
def cpu_trainer(monkeypatch):
    from mini_llm.backend import BACKEND_NAME

    if BACKEND_NAME != "numpy":
        pytest.skip("CPU trainer integration requires the NumPy backend")
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_ACCUM_LENGTH_BUCKETS", "0")
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET", "none")
    monkeypatch.setenv("NATIVE_GPU_LOG", "0")


def _make_trainer(tmp_path, paths, *, stats=None, val_paths=None, seed=42,
                  cap=CAP, batch_size=2, grad_accum_steps=1, config=None, **kwargs):
    from mini_llm.config import DualResolutionConfig, ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.train_extended import ExtendedTrainer

    if config is None:
        config = ModelConfig(
            tokenizer_vocab_size=64, context_length=cap, n_layers=2,
            d_model=32, d_ff=64, n_q_heads=4, n_kv_heads=2, d_head=8,
            ffn_mode="dense", n_experts=1, top_k=1, dtype="float32",
            dual_resolution=DualResolutionConfig(
                enabled=True, block_size=8, local_window=16, compression_dim=16,
                compression_heads=2, max_blocks=8, global_query_chunk=16,
            ),
        )
    return ExtendedTrainer(
        DecoderLanguageModel(config, rng_seed=12, dtype="float32"),
        train_shard_paths=[], val_shard_paths=[], train_source_shards=paths,
        val_source_shards=paths if val_paths is None else val_paths, source_weights=WEIGHTS,
        source_sampling_stats=stats, batch_size=batch_size, seq_length=cap,
        grad_accum_steps=grad_accum_steps, gradient_accumulation_weighting="supervised_tokens",
        eos_token_id=EOS, rng_seed=seed, total_steps=kwargs.pop("total_steps", 4), warmup_steps=0, val_steps=1,
        checkpoint_dir=str(tmp_path / "ckpt"), log_file=str(tmp_path / "train.csv"), **kwargs,
    )


def _two_sources(tmp_path, *, short=2, long=8):
    return {
        "short": [_write_shard(tmp_path / "short.bin", short + 1, token=11)],
        "long": [_write_shard(tmp_path / "long.bin", long + 1, token=22)],
    }


@pytest.fixture
def varied_paths(tmp_path):
    return {
        "short": [_write_shard(tmp_path / "short0.bin", 3, 9, token=11),
                  _write_shard(tmp_path / "short1.bin", 5, 11, token=12)],
        "long": [_write_shard(tmp_path / "long0.bin", 12, 20, token=21),
                 _write_shard(tmp_path / "long1.bin", 14, 23, token=22)],
    }


def _draw(trainer):
    inputs, targets, meta = trainer.get_train_batch(
        return_metadata=True, prepare_dual_resolution_metadata=False,
    )
    return trainer._last_train_batch_source, inputs, targets, meta


@pytest.mark.integration
def test_empirical_document_and_corrected_token_mixes_use_independent_rngs(tmp_path, cpu_trainer):
    paths = _two_sources(tmp_path)
    stats = _calibrate(paths, WEIGHTS)
    legacy = _make_trainer(tmp_path / "legacy", paths, seed=101)
    corrected = _make_trainer(tmp_path / "corrected", paths, stats=stats, seed=202)
    legacy_start = deepcopy(legacy.train_rng.bit_generator.state)
    corrected_start = deepcopy(corrected.train_rng.bit_generator.state)
    assert legacy_start != corrected_start
    draws = 3000
    for trainer, batch_fraction, token_fraction in [(corrected, 1 / 9, 1 / 3), (legacy, 1 / 3, 2 / 3)]:
        counts, supervised = Counter(), Counter()
        for _ in range(draws):
            source, _, _, meta = _draw(trainer)
            counts[source] += 1
            supervised[source] += int(meta["target_loss_mask"].sum())
        assert counts["long"] / draws == pytest.approx(batch_fraction, abs=0.025)
        assert supervised["long"] / sum(supervised.values()) == pytest.approx(token_fraction, abs=0.045)
        assert trainer.train_source_batch_counts == dict(counts)
        assert trainer.train_source_supervised_tokens == dict(supervised)
        if trainer is corrected:
            assert legacy.train_rng.bit_generator.state == legacy_start


@pytest.mark.integration
def test_corrected_training_leaves_held_validation_weights_and_state_unchanged(tmp_path, cpu_trainer, monkeypatch):
    paths = _two_sources(tmp_path)
    stats = _calibrate(paths, WEIGHTS)
    legacy = _make_trainer(tmp_path / "legacy", paths, batch_size=1, val_fixed_mixed_steps=64)
    corrected = _make_trainer(tmp_path / "corrected", paths, stats=stats, batch_size=1,
                              val_fixed_mixed_steps=64)
    for _ in range(5):
        _draw(corrected)
    assert corrected.source_weights == pytest.approx({"short": 2 / 3, "long": 1 / 3})
    for _ in range(32):
        expected = legacy.get_val_batch()
        actual = corrected.get_val_batch()
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
    assert corrected.val_source_batch_counts == legacy.val_source_batch_counts
    assert 0 < corrected.val_source_batch_counts["long"] < 32

    from mini_llm.heterogeneous_production import sampler_state

    def validation_state(trainer):
        return deepcopy((trainer.val_rng.bit_generator.state, trainer.current_val_source_shard_idx,
                         trainer.val_source_batch_counts))

    def fixed_mix(trainer):
        sources = []
        get_val_batch = trainer.get_val_batch

        def record(*args, **kwargs):
            sources.append(kwargs["source_override"])
            return get_val_batch(*args, **kwargs)

        before = sampler_state(trainer), validation_state(trainer)
        monkeypatch.setattr(trainer, "get_val_batch", record)
        monkeypatch.setattr(trainer, "_validation_batch_loss",
                            lambda x, y, md: (1.0, y, md["target_loss_mask"]))
        result = trainer.compute_val_loss_fixed_mixed()
        assert (sampler_state(trainer), validation_state(trainer)) == before
        return result, sources

    legacy_result, legacy_sources = fixed_mix(legacy)
    corrected_result, corrected_sources = fixed_mix(corrected)
    rng = np.random.default_rng(corrected.val_fixed_mixed_seed)
    expected = []
    for _ in range(corrected.val_fixed_mixed_steps):
        source = rng.choice(["long", "short"], p=[1 / 3, 2 / 3])
        expected.append(source)
        rng.integers(0, 9 if source == "long" else 3)  # one anchor, no window crop
    assert corrected_sources == legacy_sources == expected
    assert corrected_result["sample_sha256"] == legacy_result["sample_sha256"]


@pytest.mark.integration
def test_corrected_checkpoint_restores_sampler_and_next_packed_windows(tmp_path, cpu_trainer, varied_paths):
    from mini_llm.checkpoint import load_checkpoint
    from mini_llm.heterogeneous_production import restore_sampler, sampler_state

    stats = _calibrate(varied_paths, WEIGHTS)
    original = _make_trainer(tmp_path / "original", varied_paths, stats=stats)
    for _ in range(7):
        _draw(original)
    before = sampler_state(original)
    assert any(before["current_train_source_shard_idx"].values())
    original.save()
    _, _, saved = load_checkpoint(original.checkpoint_dir, skip_optimizer=True)
    saved_contract = saved.get("source_sampling", saved["training_resume_contract"].get("source_sampling"))
    assert saved_contract == original.source_sampling
    assert saved_contract["mode"] == stats["mode"]

    restored = _make_trainer(tmp_path / "restored", varied_paths, stats=stats, seed=999)
    assert validate_source_sampling_resume(saved_contract, restored.source_sampling) is None
    restore_sampler(restored, saved)
    assert sampler_state(restored) == before
    for _ in range(12):
        source_a, x_a, y_a, meta_a = _draw(original)
        source_b, x_b, y_b, meta_b = _draw(restored)
        assert source_a == source_b
        for a, b in [(x_a, x_b), (y_a, y_b)] + [
            (meta_a[key], meta_b[key]) for key in ("target_loss_mask", "target_source_starts", "document_ends")
        ]:
            np.testing.assert_array_equal(a, b)
    assert sampler_state(restored) == sampler_state(original)


@pytest.mark.integration
def test_corrected_mix_survives_accumulation_length_bucketing(tmp_path, cpu_trainer, varied_paths):
    stats = _calibrate(varied_paths, WEIGHTS)
    plain = _make_trainer(tmp_path / "plain", varied_paths, stats=stats, grad_accum_steps=8)
    bucketed = _make_trainer(tmp_path / "bucketed", varied_paths, stats=stats, grad_accum_steps=8)
    bucketed.dual_accum_length_buckets = True
    plain_loss, plain_norm = plain.train_step()
    bucket_loss, bucket_norm = bucketed.train_step()
    assert bucket_loss == pytest.approx(plain_loss, abs=2e-4)
    assert bucket_norm == pytest.approx(plain_norm, abs=2e-3)
    assert bucketed.train_rng.bit_generator.state == plain.train_rng.bit_generator.state
    assert bucketed.train_source_batch_counts == plain.train_source_batch_counts
    assert bucketed.train_source_supervised_tokens == plain.train_source_supervised_tokens
    assert bucketed._last_step_supervised_tokens == plain._last_step_supervised_tokens
    assert bucketed._last_step_executed_tokens <= plain._last_step_executed_tokens
    for a, b in zip(plain.model.parameters(), bucketed.model.parameters()):
        np.testing.assert_allclose(a.data, b.data, atol=2e-4, rtol=2e-4)


@pytest.mark.integration
def test_corrected_native_cpu_peer_uses_same_context_with_different_batch_size(tmp_path, cpu_trainer, native):
    paths = _two_sources(tmp_path, short=1, long=5)
    stats = _calibrate(paths, WEIGHTS, context_length=5)
    owner = _make_trainer(tmp_path, paths, stats=stats, seed=3, cap=5, batch_size=1,
                          total_steps=2000, config=native[0])
    # The peer's first source draw (seed 104729) lies between the corrected
    # and document long-source probabilities (1/11 and 1/3, sorted long first).
    # If the peer silently reverts to document weights it scores 10, not 2.
    with _session(owner, native) as session:
        loss, norm = owner.train_step()
        assert np.isfinite(loss) and np.isfinite(norm)
        assert session.last_report["microbatches"] == 1
        assert session.last_report["supervised_tokens"] == 2
        assert owner._last_step_supervised_tokens == 7
        peer = session.state_dict(owner)["peer_sampler"]
        assert peer["train_source_batch_counts"] == {"short": 1, "long": 0}

    config_path = native[2]
    config = json.loads(config_path.read_text())
    config["context_length"] = 6
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="(?i)context"), _session(owner, native):
        pytest.fail("corrected native peer accepted a different context")
