#!/usr/bin/env python3
"""Compare document and supervised-token source sampling without training."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODES = ("documents", "supervised_tokens")
Z95 = 1.95996398454
UNCERTAINTY = (
    "Draw-frequency intervals are Wilson 95%; token-share intervals are approximate "
    "95% ratio intervals treating rows as independent (no round-robin shard or "
    "calibration uncertainty). Token intervals are omitted when either group has <10 draws."
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def make_trainer(train, val, weights, context, eos, seed, stats):
    from mini_llm.config import DualResolutionConfig, ModelConfig
    from mini_llm.data.token_shards import load_or_build_packed_document_index
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.train_extended import ExtendedTrainer

    class SamplingTrainer(ExtendedTrainer):
        def _get_document_index(self, cache, cache_key, path, shard_data):
            if stats is not None:
                return super()._get_document_index(cache, cache_key, path, shard_data)
            # Keep the production index loader and bounded cache, without creating
            # sidecars in the dataset if they are missing.
            if shard_data.ndim != 1:
                return None
            if cache_key in cache:
                cache.move_to_end(cache_key)
                return cache[cache_key]
            index = load_or_build_packed_document_index(
                path, shard_data, self.eos_token_id, write_sidecar=False,
            )
            cache[cache_key] = index
            if len(cache) > self.document_index_cache_size:
                cache.popitem(last=False)
            return index

    config = ModelConfig(
        tokenizer_vocab_size=8, context_length=context, n_layers=2,
        d_model=16, d_ff=32, n_q_heads=4, n_kv_heads=2, d_head=4,
        ffn_mode="dense", n_experts=1, top_k=1, dtype="float32",
        dual_resolution=DualResolutionConfig(
            enabled=True, block_size=8, local_window=16,
            compression_dim=8, compression_heads=2, max_blocks=(context + 7) // 8,
        ),
    )
    # Tokens are never used for embedding lookup; only the sampler sees them.
    with redirect_stdout(sys.stderr):
        return SamplingTrainer(
            model=DecoderLanguageModel(config, rng_seed=0),
            train_shard_paths=[path for paths in train.values() for path in paths],
            val_shard_paths=[path for paths in val.values() for path in paths],
            train_source_shards=train, val_source_shards=val, source_weights=weights,
            source_sampling_stats=stats,
            local_mixture_manifest_sha256=stats["manifest_sha256"] if stats is not None else None,
            batch_size=1, seq_length=context,
            eos_token_id=eos, rng_seed=seed, optimizer_enabled=False,
        )


def observation(group, overall):
    count, tokens, squares = group
    n, total, all_squares = overall
    freq, share = count / n, tokens / total
    z2 = Z95**2
    center = (freq + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(freq * (1 - freq) / n + z2 / (4 * n**2)) / (1 + z2 / n)
    token_ci = None
    if min(count, n - count) >= 10:
        # Sum of (row_tokens * (indicator_for_group - share))**2.
        residual_squares = (1 - share)**2 * squares + share**2 * (all_squares - squares)
        half_token = Z95 * math.sqrt(residual_squares * n / (n - 1)) / total
        token_ci = [max(0.0, share - half_token), min(1.0, share + half_token)]
    return {
        "draws": count,
        "draw_frequency": freq,
        "draw_frequency_ci95": [max(0.0, center - half), min(1.0, center + half)],
        "supervised_tokens": tokens,
        "mean_per_row": tokens / count if count else None,
        "token_share": share,
        "token_share_ci95": token_ci,
    }


def sample(trainer, sources, long_sources, samples, seed):
    # Keep count, sum and sum of squares without retaining individual batches.
    moments = {name: [0, 0.0, 0.0] for name in sources}
    start = perf_counter()
    try:
        for _ in range(samples):
            inputs, targets, metadata = trainer.get_train_batch(
                return_metadata=True, prepare_dual_resolution_metadata=False,
            )
            mask = metadata["target_loss_mask"]
            # Same EOS-input exclusion as the full dual-resolution metadata path.
            mask *= inputs != trainer.eos_token_id
            tokens = trainer._supervised_token_weight(targets, mask)
            counts = moments[trainer._last_train_batch_source]
            counts[0] += 1
            counts[1] += tokens
            counts[2] += tokens**2
        elapsed = perf_counter() - start
    finally:
        for shard in trainer.shards.values():
            trainer._close_mapped_shard(shard)
        trainer.shards.clear()
        trainer.document_indices.clear()

    overall = tuple(map(sum, zip(*moments.values())))
    long_total = tuple(sum(moments[name][i] for name in long_sources) for i in range(3))
    return {
        "seed": seed, "sample_seconds": elapsed, "draws_per_second": samples / elapsed,
        "draws": samples, "supervised_tokens": overall[1], "mean_per_row": overall[1] / samples,
        "long_total": observation(long_total, overall),
        "sources": {name: observation(moment, overall) for name, moment in moments.items()},
    }


def predictions(stats, weights, long_sources):
    result = {}
    for name, weight in sorted(weights.items()):
        source = stats["sources"][name]
        mean, probability = source["mean"], source["probability"]
        result[name] = {
            "desired_weight": weight,
            "corrected_draw_probability": probability,
            "mean_per_row": mean,
            "original_token_share": weight * mean / stats["original_mean"],
            "corrected_token_share": probability * mean / stats["corrected_mean"],
        }
    long_total = {
        key: sum(result[name][key] for name in long_sources)
        for key in ("desired_weight", "corrected_draw_probability", "original_token_share",
                    "corrected_token_share")
    }
    return result, long_total


def print_context(context, report):
    def share(value, interval):
        ci = "" if interval is None else f" [{interval[0]:.3%}, {interval[1]:.3%}]"
        return f"{value:.3%}{ci}"

    stats = report["calibration"]
    print(f"\nContext {context:,} | calibration ({stats['method']}): "
          f"cold {report['calibration_cold_seconds']:.3f}s / warm "
          f"{report['calibration_warm_seconds']:.3f}s | predicted mean tokens/row: "
          f"original {stats['original_mean']:,.1f}, corrected {stats['corrected_mean']:,.1f}")
    print(f"{'Source':25} {'Desired wt':>11} {'Mean/row':>11} {'Corrected P':>11} "
          f"{'Orig tok %':>11} {'Corr tok %':>11}")
    for name, row in [*report["predictions"].items(), ("LONG TOTAL (long_*)", report["long_total"])]:
        mean = f"{row['mean_per_row']:,.1f}" if "mean_per_row" in row else "—"
        print(f"{name:25} {row['desired_weight']:11.3%} {mean:>11} "
              f"{row['corrected_draw_probability']:11.3%} {row['original_token_share']:11.3%} "
              f"{row['corrected_token_share']:11.3%}")

    for mode, run in report["modes"].items():
        print(f"\n{mode}: {run['draws']:,} rows, {run['supervised_tokens']:,.0f} supervised tokens "
              f"({run['mean_per_row']:,.1f}/row) in {run['sample_seconds']:.3f}s "
              f"({run['draws_per_second']:,.0f} rows/s; seed {run['seed']})")
        print(f"{'Source':25} {'Draws':>8} {'Draw frequency [95% CI]':>29} "
              f"{'Tokens':>14} {'Mean/row':>11} {'Token share [95% CI]':>29}")
        for name, row in [*run["sources"].items(), ("LONG TOTAL (long_*)", run["long_total"])]:
            freq = share(row["draw_frequency"], row["draw_frequency_ci95"])
            tok_share = share(row["token_share"], row["token_share_ci95"])
            mean = f"{row['mean_per_row']:,.1f}" if row["mean_per_row"] is not None else "—"
            print(f"{name:25} {row['draws']:8,d} {freq:>29} {row['supervised_tokens']:14,.0f} "
                  f"{mean:>11} {tok_share:>29}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "token_shards_ensemble_32k_mixed")
    parser.add_argument("--contexts", type=positive_int, nargs="+", default=[8192, 65536])
    parser.add_argument("--samples", type=positive_int, default=10_000,
                        help="draws per context and mode (default: %(default)s; rare sources may need more)")
    parser.add_argument("--seed", type=int, default=42, help="base seed (default: %(default)s)")
    parser.add_argument("--cache-dir", type=Path,
                        help="parent for a fresh, temporary calibration cache (default: system temp)")
    parser.add_argument("--json-output", type=Path, help="also write the full report as JSON")
    args = parser.parse_args()
    if args.seed < 0 or len(set(args.contexts)) != len(args.contexts):
        parser.error("seed must be nonnegative and contexts must be unique")

    os.environ["MINI_LLM_BACKEND"] = "numpy"
    os.environ["MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET"] = "none"
    os.environ["MINI_LLM_DUAL_RESOLUTION_ACCUM_LENGTH_BUCKETS"] = "0"
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from mini_llm.data.mixed_shards import (
        load_weighted_shard_sources, source_paths_by_split, source_weight_dict,
    )
    try:
        from mini_llm.data.source_sampling import calibrate_source_sampling
    except ModuleNotFoundError as exc:
        if exc.name != "mini_llm.data.source_sampling":
            raise
        parser.error("mini_llm.data.source_sampling is required for calibration")
    from train_model import load_tokenizer_file, tokenizer_eos_id

    root = args.dataset_root.expanduser().resolve()
    sources, manifest = load_weighted_shard_sources(root)
    train, val = (source_paths_by_split(sources, split) for split in ("train", "val"))
    weights = source_weight_dict(sources)
    names = sorted(weights)
    long_sources = [name for name in names if name.startswith("long_")]
    tokenizer_path = root / "tokenizer.json"
    eos = tokenizer_eos_id(load_tokenizer_file(tokenizer_path))
    manifest_sha = hashlib.sha256((root / "mixture_manifest.json").read_bytes()).hexdigest()
    tokenizer_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    report = {
        "dataset_root": str(root), "eos_token_id": eos, "manifest_sha256": manifest_sha,
        "tokenizer_sha256": tokenizer_sha, "samples_per_mode": args.samples,
        "base_seed": args.seed, "long_sources": long_sources, "uncertainty": UNCERTAINTY,
        "contexts": {},
    }
    cache_parent = args.cache_dir.expanduser() if args.cache_dir else None
    if cache_parent is not None:
        cache_parent.mkdir(parents=True, exist_ok=True)
    print(f"Dataset: {root}\nManifest SHA-256: {manifest_sha}\n{UNCERTAINTY}")
    print("Cold/warm refers to the calibration cache, not the OS page cache.", flush=True)
    with TemporaryDirectory(prefix="validate-source-sampling-", dir=cache_parent) as cache:
        for context in args.contexts:
            kwargs = dict(context_length=context, eos_token_id=eos, manifest_sha256=manifest_sha,
                          tokenizer_sha256=tokenizer_sha, manifest_eos_token_id=manifest.get("eos_token_id"),
                          cache_dir=Path(cache))
            print(f"Calibrating context {context:,}…", file=sys.stderr, flush=True)
            start = perf_counter()
            stats = calibrate_source_sampling(train, weights, **kwargs)
            cold = perf_counter() - start
            start = perf_counter()
            warm_stats = calibrate_source_sampling(train, weights, **kwargs)
            warm = perf_counter() - start
            if any(stats[key] != warm_stats[key] for key in
                   ("identity", "sources", "original_mean", "corrected_mean")):
                raise ValueError(f"cold and warm calibration disagree at context {context}")
            per_source, long_total = predictions(stats, weights, long_sources)
            result = report["contexts"][context] = {
                "calibration": stats, "calibration_cold_seconds": cold, "calibration_warm_seconds": warm,
                "predictions": per_source, "long_total": long_total, "modes": {},
            }
            for mode_index, mode in enumerate(MODES):
                seed = int(np.random.SeedSequence([args.seed, context, mode_index]).generate_state(1, dtype=np.uint64)[0])
                trainer = make_trainer(train, val, weights, context, eos, seed,
                                       stats if mode == "supervised_tokens" else None)
                result["modes"][mode] = sample(trainer, names, long_sources, args.samples, seed)
            print_context(context, result)
    if args.json_output is not None:
        args.json_output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
