"""Exact supervised-token exposure for the local packed dual-resolution AR sampler."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .token_shards import (
    DOCUMENT_SPAN_ANCHOR_ATTEMPTS,
    build_packed_document_index,
    document_index_sidecar_path,
    load_or_build_packed_document_index,
    map_token_shard,
)

_VERSION = 1  # Bump when the sampler/mask contract or calibration changes.
_METHOD = "exact_packed_eos_span_moments"


def _normalize(values):
    if not values or any(not math.isfinite(v) or v < 0 for v in values.values()):
        raise ValueError("source weights must be finite and non-negative")
    largest = max(values.values())
    if largest == 0:
        raise ValueError("at least one source weight must be positive")
    scaled = {name: value / largest for name, value in values.items()}
    total = math.fsum(scaled.values())
    return {name: value / total for name, value in scaled.items()}


def corrected_source_probabilities(weights, means):
    """Return one source-draw probability per desired token weight."""
    weights = _normalize({name: float(weight) for name, weight in weights.items()})
    rates = {}
    for name, weight in weights.items():
        if weight == 0:
            rates[name] = 0.0
            continue
        mean = float(means.get(name, 0.0))
        if not math.isfinite(mean) or mean <= 0:
            raise ValueError(f"source {name!r} has no positive finite supervised-token mean")
        rates[name] = weight / mean
    return _normalize(rates)


def _stamp(stat):
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev)


def _usable_index_stamp(path, shard_stat, trust_existing_indices):
    if not trust_existing_indices:
        return None
    try:
        sidecar_stat = document_index_sidecar_path(path).stat()
    except FileNotFoundError:
        return None
    if sidecar_stat.st_mtime_ns < shard_stat.st_mtime_ns:
        return None
    return _stamp(sidecar_stat)


def source_sampling_document_index(path, shard, eos_token_id, *, trust_existing_indices,
                                   max_content_tokens=None):
    """Use a current dataset sidecar only when its EOS is bound by the manifest.

    Legacy sidecars contain offsets but no EOS ID. With unknown EOS provenance,
    missing offsets, or a newer shard, derive boundaries from the actual stream.
    Do not write an unversioned sidecar that might belong to another tokenizer.
    """
    path = Path(path)
    if _usable_index_stamp(path, path.stat(), trust_existing_indices) is not None:
        index = load_or_build_packed_document_index(path, shard, eos_token_id, write_sidecar=False)
    else:
        index = build_packed_document_index(shard, eos_token_id)
    if max_content_tokens is not None:
        from .document_filter import capped_document_index
        return capped_document_index(index, max_content_tokens)
    return index


def _shard_moments(index, context):
    lengths = (index.ends - index.starts if hasattr(index, 'starts')
               else np.diff(index.ends, prepend=0))
    eligible = lengths > 1
    if not np.any(eligible):
        raise ValueError("packed shard contains no document fragment with a next-token pair")
    mass = lengths[eligible].astype(np.float64)
    pairs = np.minimum(mass - 1, context)
    # One-token spans consume an attempt, not a microbatch. After the last
    # rejection the first eligible span is used, with its ordinary crop rule.
    sampling_tokens = getattr(index, 'sampling_token_count', index.token_count)
    fallback = (np.count_nonzero(~eligible) / sampling_tokens) ** DOCUMENT_SPAN_ANCHOR_ATTEMPTS
    mass *= (1 - fallback) / mass.sum()
    mass[0] += fallback
    return (float(np.sum(mass * pairs)), float(np.sum(mass * pairs * pairs)),
            index.document_count)


def calibrate_source_sampling(
    train_source_shards, weights, *, context_length, eos_token_id,
    manifest_sha256=None, tokenizer_sha256=None, manifest_eos_token_id=None,
    cache_dir=None,
):
    """Compute exact per-row moments over round-robin shards, without RNG/model/GPU.

    A source draw controls an entire microbatch on one shard. For B rows its
    expected count is B times the calibrated mean, so B cancels in the source
    probabilities (also on a peer with a different constant B).
    """
    context = int(context_length)
    if context <= 0 or eos_token_id is None or not 0 <= int(eos_token_id) <= 65535:
        raise ValueError("source calibration requires a positive context and a packed uint16 EOS ID")
    eos = int(eos_token_id)
    if manifest_eos_token_id is not None and int(manifest_eos_token_id) != eos:
        raise ValueError("source calibration tokenizer EOS differs from the dataset manifest EOS")
    trust_indices = manifest_eos_token_id is not None
    weights = _normalize({name: float(weights[name]) for name in sorted(weights)})
    if set(train_source_shards) != set(weights):
        raise ValueError("source calibration shards and weights must use the same source names")
    paths = {name: [Path(p).resolve() for p in train_source_shards[name]]
             for name, weight in weights.items() if weight > 0}
    if any(not shards for shards in paths.values()):
        raise ValueError("every positive-weight source needs at least one packed training shard")
    from .document_filter import CODING_DOCUMENT_LIMITS
    limits = {name: CODING_DOCUMENT_LIMITS[name] for name in paths if name in CODING_DOCUMENT_LIMITS}
    metadata = {
        "version": _VERSION, "mode": "supervised_tokens", "method": _METHOD,
        "context_length": context, "eos_token_id": eos,
        "manifest_sha256": manifest_sha256, "tokenizer_sha256": tokenizer_sha256,
        "trust_existing_indices": trust_indices, "objective": "ar",
        "sampling_policy": "round_robin_shard, token_anchor_document_first_full_sequence",
        "mask_policy": "valid_next_token_pairs, no EOS inputs or padding",
        "anchor_attempts": DOCUMENT_SPAN_ANCHOR_ATTEMPTS,
    }
    if limits:
        metadata['source_length_limits'] = limits
        metadata['exclude_shard_edge_fragments'] = True

    def fingerprint():
        files = {}
        for name, shards in paths.items():
            files[name] = []
            for path in shards:
                stat = path.stat()
                files[name].append((str(path), _stamp(stat), _usable_index_stamp(path, stat, trust_indices)))
        encoded = json.dumps([metadata, weights, files], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()

    identity = fingerprint()
    cache_path = Path(cache_dir) / f"{identity}.json" if cache_dir is not None else None
    if cache_path is not None and cache_path.is_file():
        try:
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
            stats = saved["sources"]
            means = {name: entry["mean"] for name, entry in stats.items()}
            if (saved["identity"] == identity
                    and all(saved[key] == value for key, value in metadata.items())
                    and {name: entry["weight"] for name, entry in stats.items()} == weights
                    and saved == _source_statistics(metadata, identity, stats, weights, means)):
                return saved
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    sources = {}
    for name, weight in weights.items():
        entries = []
        for path in paths.get(name, []):
            shard = None
            try:
                shard = map_token_shard(path, seq_length=context)
                if shard.ndim != 1:
                    raise ValueError("expected a 1D packed training shard")
                index = source_sampling_document_index(
                    path, shard, eos, trust_existing_indices=trust_indices,
                    max_content_tokens=limits.get(name))
                entries.append(_shard_moments(index, context))
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot calibrate source {name!r}, shard {path}: {exc}") from exc
            finally:
                if shard is not None:
                    shard._mmap.close()
        m = math.fsum(entry[0] for entry in entries) / len(entries) if entries else 0.0
        second = math.fsum(entry[1] for entry in entries) / len(entries) if entries else 0.0
        between = math.fsum((entry[0] - m)**2 for entry in entries) / len(entries) if entries else 0.0
        sources[name] = {
            "weight": weight, "mean": m, "variance": max(0.0, second - m*m),
            "between_shard_variance": between, "shards": len(entries),
            "documents": sum(entry[2] for entry in entries),
        }
    if fingerprint() != identity:
        raise ValueError("packed dataset changed during source calibration; retry on a stable dataset")
    stats = _source_statistics(metadata, identity, sources, weights,
                               {name: row["mean"] for name, row in sources.items()})
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_path.parent, delete=False) as handle:
                tmp = Path(handle.name)
                json.dump(stats, handle, sort_keys=True, allow_nan=False)
            tmp.replace(cache_path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return stats


def _source_statistics(metadata, identity, sources, weights, means):
    probabilities = corrected_source_probabilities(weights, means)
    return {
        **metadata, "identity": identity,
        "sources": {name: {**row, "probability": probabilities[name]} for name, row in sources.items()},
        "original_mean": math.fsum(weights[name] * means[name] for name in weights),
        "corrected_mean": math.fsum(probabilities[name] * means[name] for name in weights),
    }


def validate_source_sampling_resume(saved, current, *, allow_changes=False):
    """Legacy absence means documents; a changed calibrated contract is a fork."""
    saved = saved or {"mode": "documents"}
    current = current or {"mode": "documents"}
    if saved == current:
        return None
    if not allow_changes:
        raise ValueError("source sampling contract changed; pass --allow-nonexact-resume to start a new sampling phase")
    return {"field": "source_sampling", "checkpoint": saved, "current": current}


def print_source_sampling_report(stats, *, batch_size, grad_accum_steps, peer=None):
    """Report estimated exposure and batch effects without changing accumulation."""
    print(f"Source sampling: {stats['mode']}, context={stats['context_length']:,}, "
          f"method={stats['method']}, cache identity={stats['identity']}")
    print("  Source                         Desired   Mean/event    P(draw)   E[token]   SD/event    Spans (shards)")
    for name, row in stats["sources"].items():
        mean, p = row["mean"], row["probability"]
        q = p * mean / stats["corrected_mean"]
        var = batch_size * row["variance"] + batch_size * (batch_size - 1) * row["between_shard_variance"]
        print(f"  {name:27s} {row['weight']:9.4%} {mean * batch_size:12,.1f} {p:9.4%} {q:9.4%} "
              f"{math.sqrt(var):11,.1f} {row['documents']:10,} ({row['shards']:,})")
    rows = stats["sources"]
    print(f"  Total desired={sum(row['weight'] for row in rows.values()):.6f}, "
          f"total draw probability={sum(row['probability'] for row in rows.values()):.6f}. "
          "Exact index moments; no Monte Carlo calibration error. SD is event variability.")
    original, corrected = stats["original_mean"], stats["corrected_mean"]
    long_rows = [row for name, row in rows.items() if name.startswith("long_")]
    nominal_rows = batch_size * grad_accum_steps
    print(f"  Explicit long_* token share: {sum(row['weight'] * row['mean'] for row in long_rows) / original:.3%} "
          f"→ {sum(row['weight'] for row in long_rows):.3%}")
    print(f"  Owner: {grad_accum_steps:,} source draws/update, {nominal_rows:,} sequences/update; "
          f"mean tokens/draw {original * batch_size:,.1f} → {corrected * batch_size:,.1f}; "
          f"tokens/update {original * nominal_rows:,.0f} → {corrected * nominal_rows:,.0f}.")
    if peer is not None:
        print(f"  Peer adds a timing-dependent number of draws (cap={peer.get('max_microbatches')}); "
              f"mean tokens/additional draw {original * peer.get('batch_size', batch_size):,.1f} "
              f"→ {corrected * peer.get('batch_size', batch_size):,.1f}.")
    print(f"  Preserving effective batch calls for {original / corrected:.3f}× as many sequences "
          "across all devices; accumulation is unchanged.")
