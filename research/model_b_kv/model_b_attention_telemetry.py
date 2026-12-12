"""Read-only Model B training telemetry. No model, backend, or evaluator imports."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


WINDOW_STEPS = (25, 50)
CLIP_THRESHOLD = 1.0
# Competitive/algorithmic problem sources, not all code or technical text.
ALGORITHMIC_PROGRAMMING_SOURCES = ("apps_train", "codenet_accepted", "opencoder_algorithmic", "taco_train")
_FIXED_POPULATION = (
    "sample_sha256", "mixture_manifest_sha256", "tokenizer_sha256", "fixed_seed",
    "validation_batches", "target_capacity_tokens", "supervised_token_weight",
)
_SOURCE_POPULATION = (*_FIXED_POPULATION, "schema_version", "memory_mode", "supervised_tokens")
# A matching configuration is not enough: paths can retain their name while
# datasets, prompts, or the resolved scoring protocol change.
_PROTOCOL_FIELDS = {
    "wikitext": ("dataset_sha256", "context_length", "stride", "document_mode", "memory_mode", "scored_tokens"),
    "corpus": ("dataset_sha256", "context_length", "stride", "data_format", "memory_mode", "scored_tokens"),
    "lambada": ("dataset_sha256", "context_length", "memory_mode"),
    "generation": ("prompt_suite_sha256",),
    "reference_continuation": ("references_sha256",),
    "natural_long_context_utilization": ("corpus_hash", "protocol_hash", "tokenizer_hash", "contexts"),
    "long_retrieval": ("tasks_sha256", "mode", "training_context_length", "evaluation_horizon",
                       "requested_distances", "repetitions", "count"),
    "reasoning_v2": ("tasks_sha256", "protocol_identity_sha256", "tier", "population", "modes"),
    **{kind: ("tasks_sha256", "count") for kind in ("math", "logic", "narrative", "terminal", "python_code", "cpp_code")},
}


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _diff(new, old):
    return new - old if new is not None and old is not None else None


def _read_rows(path, start, stop, *, keys=(), scope=None):
    """Read completed lines only; do not silently merge conflicting replay rows."""
    rows = {}
    try:
        handle = path.open(newline="", encoding="utf-8")
    except FileNotFoundError:
        return rows
    with handle:
        reader = csv.DictReader(line for line in handle if line.endswith("\n"))
        if not reader.fieldnames:
            return rows
        required = {"step", *keys, *(["scope"] if scope else [])}
        if not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing CSV fields in {path}: {sorted(required - set(reader.fieldnames))}")
        for row in reader:
            if row["step"] == "step" or (scope and row["scope"] != scope):
                continue
            step = int(row["step"])
            if not start < step <= stop:
                continue
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row in {path} at step {step}")
            key = (step, *(row[field] for field in keys)) if keys else step
            if key in rows and rows[key] != row:
                raise ValueError(f"Conflicting CSV rows in {path} for {key}")
            rows[key] = row
    return dict(sorted(rows.items()))


def _describe(values):
    observed = [value for value in values if value is not None]
    return {"observations": len(observed), "missing_or_nonfinite": len(values) - len(observed),
            "first": observed[0] if observed else None, "last": observed[-1] if observed else None,
            "min": min(observed, default=None), "max": max(observed, default=None),
            "mean": statistics.mean(observed) if observed else None,
            "median": statistics.median(observed) if observed else None}


def _window(train, source_rows, weights, lo, hi):
    train_rows = list(train.values())
    train_weights = [_number(row.get("supervised_tokens_step")) for row in train_rows]
    train_ce = [_number(row.get("train_loss")) for row in train_rows]
    train_pairs = [(ce, w) for ce, w in zip(train_ce, train_weights) if ce is not None and w is not None and w > 0]
    norms = [_number(row.get("grad_norm")) for row in train_rows]
    norm_stats = _describe(norms)
    clipped = sum(value is not None and value > CLIP_THRESHOLD for value in norms)
    pooled = defaultdict(lambda: [0.0, 0.0])
    invalid_source_rows = 0
    for row in source_rows:
        nll, weight = _number(row.get("loss_nll_sum")), _number(row.get("supervised_token_weight"))
        if nll is None or weight is None or weight <= 0:
            invalid_source_rows += 1
            continue
        entry = pooled[row["source"]]
        entry[0] += nll
        entry[1] += weight
    ce_by_source = {name: nll / weight for name, (nll, weight) in sorted(pooled.items())}

    def adjusted(excluded):
        eligible = {name: weight for name, weight in weights.items() if name not in excluded and weight > 0}
        covered = {name: weight for name, weight in eligible.items() if name in ce_by_source}
        mass = math.fsum(covered.values())
        ce = _ratio(math.fsum(ce_by_source[name] * weight for name, weight in covered.items()), mass)
        return ce, _ratio(mass, math.fsum(eligible.values())), sorted(eligible.keys() - covered.keys())

    ce, coverage, missing = adjusted(())
    ce_no_algo, coverage_no_algo, missing_no_algo = adjusted(ALGORITHMIC_PROGRAMMING_SOURCES)
    return {
        "start_step": lo, "end_step": hi, "train_steps": len(train_rows),
        "supervised_tokens": _number(train.get(hi, {}).get("supervised_tokens_total")),
        "logged_supervised_tokens": math.fsum(w for w in train_weights if w is not None),
        "train_ce": _ratio(math.fsum(ce * w for ce, w in train_pairs), math.fsum(w for _, w in train_pairs)),
        "train_ce_steps": len(train_pairs),
        "source_adjusted_ce": ce, "source_adjusted_ce_without_algorithmic": ce_no_algo,
        "source_weight_coverage": coverage, "source_weight_coverage_without_algorithmic": coverage_no_algo,
        "uncovered_sources": missing, "uncovered_sources_without_algorithmic": missing_no_algo,
        "source_loss_weight": math.fsum(weight for _, weight in pooled.values()),
        "invalid_source_rows": invalid_source_rows,
        "grad_norm": {**norm_stats, "clip_threshold": CLIP_THRESHOLD, "clipped_steps": clipped,
                      "clipped_fraction": _ratio(clipped, norm_stats["observations"])},
        "lr": _describe([_number(row.get("lr")) for row in train_rows]),
    }, {name: {"ce": ce_by_source[name], "supervised_token_weight": weight,
               "loss_nll_sum": nll, "fixed_weight": weights.get(name)}
        for name, (nll, weight) in sorted(pooled.items())}


def _validation(path, start, stop, train, *, by_source=False):
    raw = _read_rows(path, start, stop, keys=("source",) if by_source else ())
    grouped = defaultdict(list)
    for key, row in raw.items():
        step, source = key if by_source else (key, "mixed")
        fields = _SOURCE_POPULATION if by_source else _FIXED_POPULATION
        population = {field: row.get(field) for field in fields}
        weight = _number(population["supervised_token_weight"])
        point = {"step": step, "supervised_tokens": _number(train.get(step, {}).get("supervised_tokens_total")),
                 "ce": _number(row.get("ce_nats_per_target")), "population": population}
        grouped[source].append((point, all(population.values()) and weight is not None and weight > 0))
    out = {}
    for source, group in grouped.items():
        points = [point for point, _ in group]
        first, last = points[0], points[-1]
        matched = (len(points) >= 2 and all(valid and point["ce"] is not None
                   and point["population"] == first["population"] for point, valid in group))
        out[source] = {"status": "verified" if matched else "unverified", "points": points,
                       "delta_ce": _diff(last["ce"], first["ce"]) if matched else None}
    return {"path": str(path), "series": out}


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def _latest_benchmarks(config_path, root, lo, hi, token_lo, token_hi):
    config_raw = config_path.read_bytes()
    configs = {row["id"]: row for row in json.loads(config_raw)["benchmarks"]}
    config_sha = _sha256(config_raw)
    snapshots = []
    for path in root.glob("step_*"):
        suffix = path.name.removeprefix("step_")
        if path.is_dir() and suffix.isdecimal() and lo < int(suffix) <= hi:
            snapshots.append((int(suffix), path))
    latest = {}
    for step, snapshot in sorted(snapshots, reverse=True):
        for path in sorted(snapshot.glob("*/result.json")):
            name = path.parent.name
            if name in latest:
                continue
            try:
                raw = path.read_bytes()
                result = json.loads(raw)
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            tokens = _number(result.get("supervised_tokens_total"))
            if result.get("status") != "complete" or tokens is None or not token_lo < tokens <= token_hi:
                continue
            marker_path = path.with_name("completion.json")
            try:
                marker = json.loads(marker_path.read_bytes())
            except (FileNotFoundError, json.JSONDecodeError):
                marker = {}
            checks = {
                "result_identity": result.get("optimizer_step") == step and result.get("benchmark_id") == name,
                "source_config": name in configs and result.get("suite_hash") == config_sha
                and result.get("configuration") == configs[name] and result.get("benchmark_type") == configs[name].get("type"),
                "completion_marker": marker.get("status") == "complete"
                and marker.get("sha256", {}).get(path.name) == _sha256(raw)
                and marker.get("evaluation_identity") == result.get("evaluation_identity"),
            }
            metrics = {key: _number(value) for key, value in result.get("summary_metrics", {}).items()
                       if isinstance(value, (int, float)) and not isinstance(value, bool) or value is None}
            latest[name] = ({"result_path": str(path), "completion_path": str(marker_path),
                             "step": step, "supervised_tokens": tokens,
                             "threshold_crossed": result.get("threshold_crossed"),
                             "benchmark_type": result.get("benchmark_type"), "artifact_checks": checks,
                             "metrics": metrics}, result)
    return {"config_path": str(config_path), "config_sha256": config_sha, "results_root": str(root)}, latest


def _protocol(result):
    kind = result.get("benchmark_type")
    fields = _PROTOCOL_FIELDS.get(kind, ())
    resolved = (result.get("evaluation_identity") or {}).get("resolved") or {}
    payload = result.get("results") or {}
    protocol = {key: payload.get(key, resolved.get(key)) for key in fields}
    if kind == "long_retrieval":
        case_fields = ("id", "measured_distance_tokens", "history_path_active", "fact_in_historical_store", "model_b_full_sequence", "choices")
        cases = payload.get("cases") or []
        protocol["measured_cases_sha256"] = None
        if cases and all(all(key in case for key in case_fields) for case in cases):
            identities = [[case[key] for key in case_fields] for case in sorted(cases, key=lambda case: case["id"])]
            protocol["measured_cases_sha256"] = _sha256(json.dumps(identities).encode())
    return protocol


def _compare_benchmarks(pairs, start, stop, start_tokens, stop_tokens):
    if not pairs:
        return {"runs": [], "comparisons": []}
    if len(pairs) != 2:
        raise ValueError("benchmark_pairs must be empty or contain baseline and new (config, results root) pairs")
    baseline, before = _latest_benchmarks(*pairs[0], -1, start, -1, start_tokens)
    new, after = _latest_benchmarks(*pairs[1], start, stop, start_tokens, stop_tokens)
    comparisons = []
    for name in sorted(before.keys() | after.keys()):
        a, raw_a = before.get(name, (None, None))
        b, raw_b = after.get(name, (None, None))
        reasons, deltas, suppressed = [], {}, []
        protocols = [_protocol(result) if result else {} for result in (raw_a, raw_b)]
        if a is None or b is None:
            reasons.append("missing baseline result" if a is None else "missing new result")
        else:
            for side, snapshot in (("baseline", a), ("new", b)):
                reasons.extend(f"{side}: {check}" for check, ok in snapshot["artifact_checks"].items() if not ok)
            if raw_a.get("configuration") != raw_b.get("configuration"):
                reasons.append("benchmark configurations differ")
            if not all(p and all(value is not None and value != "" for value in p.values()) for p in protocols):
                reasons.append("missing recorded protocol or population metadata")
            elif protocols[0] != protocols[1]:
                reasons.append("recorded protocols or populations differ")
            if not reasons:
                for key, value in a["metrics"].items():
                    delta = _diff(b["metrics"].get(key), value)
                    if delta is None:
                        continue
                    denominator = {"syntax_or_compile_rate": "syntax_or_compile_evaluated",
                                   "unit_test_pass_rate": "unit_tests_evaluated"}.get(key)
                    if denominator and (a["metrics"].get(denominator) is None
                                        or a["metrics"].get(denominator) != b["metrics"].get(denominator)):
                        suppressed.append(key)
                    else:
                        deltas[key] = delta
        comparisons.append({"benchmark_id": name, "protocol_status": "unverified" if reasons else "verified",
                            "reasons": reasons, "baseline": a, "new": b,
                            "baseline_protocol": protocols[0], "new_protocol": protocols[1],
                            "metric_deltas": deltas, "suppressed_rate_deltas": suppressed})
    return {"runs": [baseline, new], "comparisons": comparisons}


def collect_telemetry(log_stem: Path, handoff: dict, end: dict,
                      benchmark_pairs: list[tuple[Path, Path]]) -> dict:
    """Summarize production steps (handoff.step, end.step] from saved artifacts.

    Endpoints supply cumulative ``supervised_tokens``; ``handoff.source_weights``
    is the checkpoint's ``data_provenance.effective_weights``. ``benchmark_pairs``
    is either empty or two (suite config JSON, results root) tuples, baseline
    first. The latest completed snapshot per benchmark ID on each side of the
    handoff is bounded by the supplied steps and token totals.

    Windows are nonoverlapping within each ``window_steps`` series, anchored
    at the handoff, and retain an explicitly flagged short final window.
    CE is in nats/target, coverage is a fraction of the eligible fixed weights,
    and ``supervised_tokens`` is cumulative at the window end (null if absent).
    """
    start, stop = int(handoff["step"]), int(end["step"])
    start_tokens, stop_tokens = _number(handoff["supervised_tokens"]), _number(end["supervised_tokens"])
    weights = {name: _number(value) for name, value in sorted(handoff["source_weights"].items())}
    if not 0 <= start <= stop or start_tokens is None or stop_tokens is None or not 0 <= start_tokens <= stop_tokens:
        raise ValueError("Expected ordered, nonnegative handoff/end steps and supervised token totals")
    if not weights or any(value is None or value < 0 for value in weights.values()) or not any(weights.values()):
        raise ValueError("Expected finite, nonnegative source weights with positive total mass")

    def path(suffix):
        return log_stem.with_name(log_stem.name + suffix)

    main_path, source_path = path(".csv"), path(".sources.csv")
    train = _read_rows(main_path, start, stop)
    source = _read_rows(source_path, start, stop, keys=("source",), scope="interval")
    source_by_step = defaultdict(list)
    for (step, _), row in source.items():
        source_by_step[step].append(row)

    summary, source_totals = _window(train, source.values(), weights, start + 1, stop)
    windows = []
    for size in WINDOW_STEPS:
        for lo in range(start + 1, stop + 1, size):
            hi = min(lo + size - 1, stop)
            row, _ = _window({step: train[step] for step in range(lo, hi + 1) if step in train},
                             (entry for step in range(lo, hi + 1) for entry in source_by_step.get(step, ())),
                             weights, lo, hi)
            windows.append({**row, "window_steps": size, "partial": hi - lo + 1 < size})

    paired_steps = train.keys() & source_by_step.keys()
    token_errors, ce_errors = [], []
    for step in paired_steps:
        expected = _number(train[step].get("supervised_tokens_step"))
        ce = _number(train[step].get("train_loss"))
        rows = [(_number(row.get("loss_nll_sum")), _number(row.get("supervised_token_weight")))
                for row in source_by_step[step]]
        if any(nll is None or weight is None or weight <= 0 for nll, weight in rows):
            continue
        observed = math.fsum(weight for _, weight in rows)
        if expected is not None:
            token_errors.append(abs(observed - expected))
        if ce is not None:
            ce_errors.append(abs(math.fsum(nll for nll, _ in rows) / observed - ce))
    return {
        "schema_version": 1, "log_stem": str(log_stem),
        "paths": {"train": str(main_path), "sources": str(source_path)},
        "handoff": {"step": start, "supervised_tokens": start_tokens, "source_weights": weights},
        "end": {"step": stop, "supervised_tokens": stop_tokens},
        "algorithmic_programming_sources": list(ALGORITHMIC_PROGRAMMING_SOURCES),
        "summary": {**summary, "checkpoint_supervised_tokens_delta": stop_tokens - start_tokens,
                    "logged_minus_checkpoint_token_delta": summary["logged_supervised_tokens"] - (stop_tokens - start_tokens),
                    "tokens_processed_end": _number(train.get(stop, {}).get("tokens_processed"))},
        "windows": sorted(windows, key=lambda row: (row["end_step"], row["window_steps"])),
        "training_sources": source_totals,
        "fixed_population_ce": _validation(path(".val_fixed_mixed.csv"), start, stop, train),
        "held_out_by_source": _validation(path(".val_sources.csv"), start, stop, train, by_source=True),
        "benchmarks": _compare_benchmarks(benchmark_pairs, start, stop, start_tokens, stop_tokens),
        "diagnostics": {
            "missing_train_steps": [step for step in range(start + 1, stop + 1) if step not in train],
            "train_steps_without_source_rows": sorted(train.keys() - source_by_step.keys()),
            "source_steps_without_train_row": sorted(source_by_step.keys() - train.keys()),
            "sources_without_fixed_weight": sorted(source_totals.keys() - weights.keys()),
            "source_token_steps_compared": len(token_errors),
            "source_token_max_absolute_error": max(token_errors, default=None),
            "source_ce_steps_compared": len(ce_errors),
            "source_vs_train_ce_max_absolute_error": max(ce_errors, default=None),
            "end_counter_minus_checkpoint_tokens": _diff(summary["supervised_tokens"], stop_tokens),
        },
    }
