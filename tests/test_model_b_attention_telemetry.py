import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from research.model_b_kv.model_b_attention_telemetry import collect_telemetry


def _csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def _benchmark(root, side, step, tokens, dataset, ce, *, result_config_override=None):
    name = "wiki"
    entry = {"id": name, "type": "wikitext", "parameters": {"context_length": 1024}}
    config = root / f"{side}.json"
    config.write_text(json.dumps({"benchmarks": [entry], "output_root": side}), encoding="utf-8")
    result = {
        "benchmark_id": name, "benchmark_type": "wikitext", "status": "complete",
        "optimizer_step": step, "supervised_tokens_total": tokens,
        "suite_hash": hashlib.sha256(config.read_bytes()).hexdigest(),
        "configuration": entry if result_config_override is None else result_config_override,
        "evaluation_identity": {"model": {"optimizer_step": step}},
        "results": {"dataset_sha256": dataset, "context_length": 1024, "stride": 1024,
                    "document_mode": "continuous", "memory_mode": "plain", "scored_tokens": 50},
        "summary_metrics": {"cross_entropy": ce, "missing": float("nan")},
    }
    dest = root / side / f"step_{step:08d}" / name
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "result.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    (dest / "completion.json").write_text(json.dumps({
        "status": "complete", "evaluation_identity": result["evaluation_identity"],
        "sha256": {"result.json": hashlib.sha256(path.read_bytes()).hexdigest()},
    }), encoding="utf-8")
    return config, root / side


class TestModelBAttentionTelemetry(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.stem = self.root / "production"
        self.handoff = {"step": 10, "supervised_tokens": 100,
                        "source_weights": {"prose": .25, "taco_train": .25, "rare": .5}}
        self.end = {"step": 37, "supervised_tokens": 150}

    def collect(self, pairs=()):
        data = collect_telemetry(self.stem, self.handoff, self.end, list(pairs))
        json.dumps(data, allow_nan=False)
        return data

    def test_interval_pooling_coverage_and_clipping(self):
        fields = ("step", "train_loss", "grad_norm", "lr", "supervised_tokens_step", "supervised_tokens_total")
        _csv(self.stem.with_suffix(".csv"), fields, [
            (10, 100, 100, .2, 100, 100), (11, 3, 1.2, .1, 10, 110), (12, 5, 1, .08, 30, 140),
            (35, 1, .4, .07, 2, 142), (37, 2, "nan", .06, 8, 150), (38, 100, 100, .2, 100, 250),
        ])
        _csv(self.stem.with_suffix(".sources.csv"),
             ("step", "scope", "source", "loss_nll_sum", "supervised_token_weight"), [
                 (10, "interval", "prose", 1000, 10), (11, "interval", "prose", 30, 10),
                 (12, "interval", "prose", 60, 10), (12, "interval", "taco_train", 90, 20),
                 (12, "cumulative_since_patch", "prose", 50000, 1000),
                 (35, "interval", "taco_train", 2, 2), (37, "interval", "rare", 16, 8),
                 (38, "interval", "prose", 1000, 10),
             ])
        data = self.collect()
        first, partial, wide = data["windows"]
        self.assertEqual((first["end_step"], first["supervised_tokens"], first["window_steps"]), (35, 142, 25))
        self.assertAlmostEqual(first["train_ce"], 182 / 42)
        self.assertAlmostEqual(first["source_adjusted_ce"], (4.5 + 92 / 22) / 2)
        self.assertAlmostEqual(first["source_adjusted_ce_without_algorithmic"], 4.5)
        self.assertEqual(first["source_weight_coverage"], .5)
        self.assertAlmostEqual(first["source_weight_coverage_without_algorithmic"], 1 / 3)
        self.assertEqual(first["grad_norm"]["clipped_steps"], 1)
        self.assertEqual(partial["grad_norm"]["missing_or_nonfinite"], 1)
        self.assertTrue(partial["partial"])
        self.assertEqual((wide["window_steps"], wide["source_weight_coverage"]), (50, 1))
        self.assertEqual(data["summary"]["logged_minus_checkpoint_token_delta"], 0)
        self.assertEqual(data["diagnostics"]["source_token_max_absolute_error"], 0)
        self.assertIn(36, data["diagnostics"]["missing_train_steps"])

    def test_validation_refuses_changed_population(self):
        fields = ("step", "ce_nats_per_target", "sample_sha256", "mixture_manifest_sha256", "tokenizer_sha256",
                  "fixed_seed", "validation_batches", "target_capacity_tokens", "supervised_token_weight")
        points = [(11, 3, "a", "m", "t", 0, 4, 15, 10), (12, 2, "a", "m", "t", 0, 4, 15, 10)]
        _csv(self.stem.with_suffix(".val_fixed_mixed.csv"), fields, points)
        _csv(self.stem.with_suffix(".val_sources.csv"), (*fields, "source", "schema_version", "memory_mode", "supervised_tokens"),
             [(*points[0], "prose", 1, "plain", 10), (*points[1], "prose", 1, "plain", 10),
              (*points[0], "rare", 1, "plain", 10), (12, 2, "b", "m", "t", 0, 4, 15, 10, "rare", 1, "plain", 10)])
        data = self.collect()
        self.assertEqual(data["fixed_population_ce"]["series"]["mixed"]["delta_ce"], -1)
        self.assertEqual(data["held_out_by_source"]["series"]["prose"]["status"], "verified")
        self.assertIsNone(data["held_out_by_source"]["series"]["rare"]["delta_ce"])

    def test_benchmark_bounds_and_protocol_evidence(self):
        before = _benchmark(self.root, "before", 9, 90, "original", 3)
        after = _benchmark(self.root, "after", 15, 120, "original", 2)
        _benchmark(self.root, "after", 38, 160, "different", 1)
        verified, = self.collect([before, after])["benchmarks"]["comparisons"]
        self.assertEqual(verified["new"]["step"], 15)
        self.assertEqual(verified["protocol_status"], "verified")
        self.assertEqual(verified["metric_deltas"], {"cross_entropy": -1})
        _benchmark(self.root, "after", 16, 122, "different", 1)
        mismatch, = self.collect([before, after])["benchmarks"]["comparisons"]
        self.assertEqual(mismatch["protocol_status"], "unverified")
        self.assertIn("recorded protocols or populations differ", mismatch["reasons"])
        self.assertEqual(mismatch["metric_deltas"], {})
        _benchmark(self.root, "after", 17, 124, "original", 1, result_config_override={})
        wrong_config, = self.collect([before, after])["benchmarks"]["comparisons"]
        self.assertIn("new: source_config", wrong_config["reasons"])
        self.assertEqual(wrong_config["metric_deltas"], {})
