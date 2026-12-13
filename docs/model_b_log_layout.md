# Model B training logs

`logs/model_b/` holds the local, Git-ignored Model B lineage exports and relocation ledgers. It is separate from `legacy/logs/` (older models) and from external-model inference logs. Neither the export nor the archive is a trainer input or a production resume location.

| Location | Contents |
| --- | --- |
| `logs/model_b/current_model_b_training_history.csv` | Consolidated update history for the latest local Model B lineage. See the snapshot and selection rules below. |
| `logs/model_b/current_model_b_sidecars/` | Matching source, validation, adaptation, and runtime exports; `coverage.csv` and `artifact_index.csv` explain what matched and what remains raw. |
| `devtools/perf/model_b/artifacts/completed-trials/` | Non-lineage Model B training trials, with their sidecars. |
| `research/rocm_model_b/artifacts/` | R9700 performance evidence, matched RTX 5080 references, optimizer investigations, and bounded training probes. |
| `research/native_engine/artifacts/`, `research/qwen4exp/artifacts/` | External-inference diagnostics and serving experiments. |
| `apps/data/artifacts/common-pile/` | Dataset download and tokenization logs. |
| `logs/model_b/non-production-log-relocation.csv` | Later move ledger for non-production evidence, including bundles deliberately left in place. |
| `devtools/perf/model_b/artifacts/diagnostics/performance/` | Standalone CUDA training profile, kernel, and memory measurements. |
| `devtools/perf/model_b/artifacts/diagnostics/source-sampling/` | Source-sampling validation reports. |
| [`research/model_b_kv/`](../research/model_b_kv/) | KV study code, reports, and raw evidence. Production and resume logs remain in `logs/`. |
| `logs/model_b/moves-2026-12-12.csv` | Local relocation ledger: original path, archive path, byte count, and SHA-256 for each of the 129 files in that move. The later KV relocation is recorded in the [study index](../research/model_b_kv/README.md). |

## What stayed at its original path

- Production and resume paths: the `logs/model_b_65k_supervised_token_mix*` family (including the current post-adaptation run), `logs/model_b_65k_speed_trial*`, the heterogeneous launcher/peer logs, the parallel-fork reproduction, and the original 8K continuation logs. Use the [strict resume guide](USER_GUIDE.md#6-strict-model-b-resume) and the owning launcher or peer config, not an archive path.
- Bundles that contain checkpoints, rollback state, or replay inputs, along with shared failure captures, GPU diagnostics, and logs whose owner is uncertain. A `checkpoint` directory under `logs/` is still checkpoint state, not a log.

Group raw run files without concatenating or deduplicating them. Restarts and forks can legitimately repeat step numbers; source and validation tables also have different row meanings. Preserve row order, filenames, and captured commands. An archived file can still mention the path used during the original run. Give new reproductions a fresh output location rather than overwriting evidence. Same-filesystem moves do not reclaim disk space.

## Consolidated history snapshot: 2026-12-12

No local trainer was running when this snapshot was taken. The latest saved Model B was `checkpoints/model_b_65k_supervised_token_mix_extended_kv_offload_after_kv_adapt/` (20 layers, 16 KV heads, 65,536-token context). The saved state is step **37,285** with **75,972,205,361** supervised tokens. The CSV also includes logged step **37,286**, marked `logged_after_checkpoint`, so it is not mistaken for a saved update.

The export has one row for every step from 1 through 37,286, drawn from 14 trainer CSVs. `source_csv` and `source_csv_line` point to the raw record. The original training loss, learning rate, gradient norm, ordinary validation loss, throughput, and token counters are preserved. `steps_per_sec` is the trainer's session-relative rate, not a globally recomputed rate. Fixed-population validation is added only when a source file has exactly one ordinary validation-bearing update and one fixed validation record at that step. Its `fixed_val_*` columns keep the sample, mixture, and tokenizer identifiers; do not compare validation scores across changed populations as if they were the same measurement. Per-source telemetry and benchmark artifacts are not update rows and remain separate.

The lineage follows the checkpoint's recorded parent changes and is traced backward using `supervised_tokens_total - supervised_tokens_step` at every update. For the same source file, only rows preceding the selected successor in file order are eligible. If multiple eligible rows have the same step and token total but different recorded values, the latest eligible row is used and marked `latest_counter_match` (457 rows); matching token counts do not prove identical batches or weights. No gaps were interpolated. Some non-obvious handoffs that a filename-only sweep misses:

| Steps | Evidence |
| --- | --- |
| 1–23,950 | Original 8K run through 18,150, then the parallel fork, including its switch to 65K after 23,250. |
| 24,501–24,545 | `logs/bounded_qkv_production_fxjfn4y1/trainer.csv` reconnects the 65K stream at 24,546; the primary CSV contains an overlapping attempt. |
| 27,201–28,300 | The speed trial supplies the branch that rejoins the 65K supervised mix at 28,301. Its later updates are not ancestors. |
| 29,151–29,153 and 29,276 | The OOM-retry, segmented replay, and async-offload smoke logs supply the updates inherited by later checkpoints. |
| 30,086–35,950 | KV adaptation: the Muon run through 32,300, AdamW through 32,800, and retuned AdamW through the handoff at 35,950. The separate AdamW `1e-4` attempt is not on this lineage. |

### Matching sidecars

The companion files use `history_step` and the selected trainer path and line to join to the main CSV. They also retain the raw sidecar path, line, and matching method. `coverage.csv` gives a status for each sidecar at each update. `.csv.gz` files are ordinary CSVs compressed with gzip.

| File | Coverage and interpretation |
| --- | --- |
| `supervised.csv` | All 37,286 updates, matched to recorded step and token counters. |
| `sources.csv.gz` | All 37,286 updates. Each interval's per-source supervised weights sum to the selected trainer row's supervised count. Cumulative rows are original counter snapshots, not new updates or recomputed lineage totals. |
| `source_sampling.csv.gz` | 13,336 updates beginning at step 23,951. Preserves recorded trailing and cumulative scopes; neither should be summed over updates. |
| `val_sources.csv`, `val_fixed_mixed.csv` | 543 per-source validation events and 529 fixed-mixed events. The files have different matching rules; 14 ambiguous fixed-mixed joins are left out and flagged. |
| `kv_adaptation.csv` | Scalar diagnostics for all 5,865 lineage adaptation updates. Full batch and head details remain in the referenced JSONL records. |
| `runtime.log`, `artifact_index.csv` | Console, peer, and benchmark text retained byte-for-byte in labeled sections. These logs can include discarded attempts; step ranges describe associated trainer CSVs, not individual log lines. The index also points to original runtime configs, component diagnostics, and benchmark artifacts that cannot be joined safely per update. |

To refresh the exports, re-identify the checkpoint and its parents, trace logged rows backward from a checkpoint-matched endpoint, and review transitions and repeated steps before publishing a new snapshot. Don't append by filename or keep the last occurrence of each step globally.
