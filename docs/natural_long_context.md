# Natural long-context utilization

This benchmark measures how supplied history changes next-token log loss on the **same token IDs and document positions**. It is a separate protocol from the historical PG19 4K evaluation and the synthetic `long_retrieval` suite. It does not change training, model architecture, or sampling.

## Run it

From the repository root, with the checkpoint tokenizer, project virtual environment and CuPy available:

```sh
# Rebuild in benchmarks/data/builds/natural_long_context (or pass --output):
MINI_LLM_BACKEND=numpy .venv/bin/python -m apps.data.benchmark_datasets.prepare_natural_long_context
# On a new machine, fetch missing pinned assets; PDF extraction needs pdftotext:
MINI_LLM_BACKEND=numpy .venv/bin/python -m apps.data.benchmark_datasets.prepare_natural_long_context --download

# One document per domain; 4K, 8K and 65K:
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m benchmarks.run_checkpoint_suite \
  --checkpoint checkpoints/model_b_parallel_fork_migration_long \
  --suite benchmarks/configs/natural_long_context_utilization.json --benchmarks natural_smoke

# Eight lengths, 512 targets per document:
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m benchmarks.run_checkpoint_suite \
  --checkpoint checkpoints/model_b_parallel_fork_migration_long \
  --suite benchmarks/configs/natural_long_context_utilization.json --benchmarks natural_standard

# Eight lengths, 2,048 targets per document and correct-token ranks:
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m benchmarks.run_checkpoint_suite \
  --checkpoint checkpoints/model_b_parallel_fork_migration_long \
  --suite benchmarks/configs/natural_long_context_utilization.json --benchmarks natural_full
```

Use `--benchmarks natural_reference,natural_controls` for the exact-token check and 32K/65K counterfactuals. Select a free CUDA device; use `CUDA_VISIBLE_DEVICES=0` on a single-GPU machine. `--runtime-profile` follows the existing checkpoint runner. For other settings, copy the [suite](../benchmarks/configs/natural_long_context_utilization.json) and set `contexts`, `domains`, `block_size` (a divisor of 128), or `contamination_statuses`. Keep the same suite, device and fast-path settings for comparisons. Standard and full are explicit opt-ins, not on by default in the shared scheduler. Replication on new machines uses the pinned asset byte hashes; rebuilding also records the tokenizer and PDF extractor versions. The original evaluation arrays and raw downloads are local artifacts, not prerequisites for reading the checked-in metadata.

### Retrospective evaluation

Extract only the loadable files from the actual checkpoint ZIPs, not the optimizer or benchmark-report archives:

```sh
unzip -n checkpoints/model_b_parallel_fork_migration_long.zip \
  '*/config.json' '*/tokenizer.json' '*/training_state.json' '*/model_params/*' \
  -d checkpoints/natural_long_context_pre65k
unzip -n checkpoints/model_b_parallel_fork_migration_long_23500.zip \
  '*/config.json' '*/tokenizer.json' '*/training_state.json' '*/model_params/*' \
  -d checkpoints/natural_long_context_23500

CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m benchmarks.run_checkpoint_suite \
  --checkpoint checkpoints/natural_long_context_pre65k/model_b_parallel_fork_migration_long \
  --checkpoint checkpoints/natural_long_context_23500/model_b_parallel_fork_migration_long \
  --checkpoint checkpoints/model_b_parallel_fork_migration_long \
  --suite benchmarks/configs/natural_long_context_utilization.json --benchmarks natural_standard

.venv/bin/python -m mini_llm_eval.reporting.natural_long_context_report \
  benchmarks/results/natural_long_context_utilization/step_*/natural_standard/result.json \
  -o benchmarks/results/natural_long_context_utilization/standard_comparison
```

The baseline is step **23,250** (48,782,081,516 supervised tokens); training at 65,536 begins after that step. Steps 23,164 (48,500,063,106), 23,492 (49,501,858,766), 23,657 (50,000,898,366), and 23,823 (50,502,423,219) are recorded in the legacy benchmark results; no matching loadable weights were found. Step 23,950 is the latest restorable checkpoint found. The corrected-sampling run has newer log rows but no newer loadable checkpoint. See the [training-data and checkpoint audit](natural_long_context_data_audit.md).

## Corpus and contamination

The checked-in manifest and audit records are separate from the local arrays and downloads. Existing arrays and source downloads live under `benchmarks/data/`. The scorer still accepts the historical manifest names in frozen suites even though root `data/` is gone. To evaluate a rebuild, point a copy of the suite at the rebuilt manifest; do not replace the published files or edit a live suite in place.

The [manifest](../benchmarks/datasets/natural_long_context/v1/manifest.json) contains **20 natural documents, 4,499,653 tokens**, with a range of **81,043–735,233** tokens using the exact 32,768-token checkpoint tokenizer. Every document meets the conservative minimum of 67,584 tokens, enough for all targets to support the exact 65K reference. Each sequence is one natural work or source file. The two SQLite examples are single non-amalgamated C files from a pinned distribution; the benchmark does not mix them with a repository-serialization category. Extracted PDF text preserves full document order but does not represent complex page layout or mathematical typesetting losslessly.

| Domain in reports | Docs | Min–max tokens | Document IDs |
|---|---:|---:|---|
| LongCode | 2 | 117,403–141,016 | `sqlite-35102-btree`, `sqlite-35102-vdbe` |
| LongScience | 1 | 220,748 | `usgs-mcs-2026` |
| LongFantasy | 1 | 96,044 | `se-charwomans-shadow` |
| LongNovel (LongFiction) | 5 | 81,043–147,981 | `se-maltese-falcon`, `se-strong-poison`, `se-murder-at-the-vicarage`, `se-last-and-first-men`, `se-as-i-lay-dying` |
| LongJournal | 1 | 119,521 | `se-storm-of-steel` |
| LongTechnical | 4 | 94,155–176,056 | `nasa-sp-2016-6105`, `gnu-bash-5-3-reference`, `rfc9110`, `rfc9000` |
| LongEducation | 1 | 169,228 | `forallx-calgary` |
| LongHistory | 1 | 295,323 | `nasa-sp-4214` |
| LongGovernment | 4 | 205,669–735,233 | `us-pl117-169`, `us-pl117-58`, `us-j6-report`, `us-erp-2025` |

The audit found all nine initially selected PG19 test books in indexed Gutenberg training, including exact or normalized matches in target regions. [The overlap records](../benchmarks/datasets/natural_long_context/v1/training_overlap.json) exclude them before tier selection. The retained sources are not established holdouts: they all have **unknown** training overlap, particularly in web, PDF and code sources without complete searchable provenance. These are preliminary diagnostic scores, not a clean estimate of out-of-sample generalization. The [candidate pins](../benchmarks/datasets/natural_long_context/natural_long_context_candidates.json) record source and license information. The generated [validation exclusions](../benchmarks/datasets/natural_long_context/v1/validation_exclusions.json) are for future dataset builders; this benchmark does not modify the sampler or automatically filter existing data. Match identities and overlapping editions/excerpts, not just hashes.

The tiers are nested by both document and target position: smoke has **9** documents × **128** targets, standard **10** × **512**, and full **20** × **2,048**. This is smaller than the requested production-scale corpus; most domains currently have too few documents to support strong conclusions about the domain. Candidate additions must pass the same length and provenance checks without padding. Books of different genres, scientific dissertations and monographs, and non-SQLite code are useful priorities.

## Protocol and implementation

- Preprocess before tokenizing each complete document once. Persist token IDs, exact per-token UTF-8 byte counts when verified, and 16 block-aligned starts spread over the suffix beginning at token 65,536. The manifest orders the starts by tier priority. Scoring sorts the chosen starts; if the block size is reduced, subdivide the original blocks rather than changing the target population. Uniform placement can encounter an index or a table in an otherwise valid document; positions are not filtered using predictions.
- For block start `s`, width `B`, and maximum input length `C`, score `ids[s:s+B]` against the final `B` output rows of `ids[s+B-1-C:s+B-1]`. The effective history is `C-B+1` through `C`, mean `C-(B-1)/2`. With `B=128`, a 512-token condition actually spans 385–512 history tokens. Exact reference mode separately scores a deterministic selection of positions with both the exact `C`-token history and the effective same-prefix history used by the block.
- Native evaluation uses `forward_body(return_cache=False)` on a fresh batch of size 1 and vocabulary projection only on scored rows. It retains no decoder or matrix-pool state between windows. Stable token log loss is computed in FP32, with FP64 host aggregation. Optional ranks count the number of logits strictly greater than the target logit, so ties are optimistic. Next-token probabilities can be recovered from the saved NLL.
- The standard protocol adds no BOS and restarts window coordinates at zero. Cutting a window changes RoPE coordinates as well as historical pooling/routing alignment. The checkpoint uses 128-token pooling blocks, four summaries per block, 512-token local attention with a 4,096-token long-local head, and stride-16 sparse retrieval on selected layers. The canonical context sizes are aligned to those strides; nonaligned contexts may shift both. An explicit RoPE offset alone would not restore pool/routing alignment, so no position-aligned or disabled-history ablation is claimed. Pre-65K evaluation is explicitly permitted at the native matrix-pool capacity (`512 × 128`); it is **length extrapolation**, not a training-time context override.
- Shuffled and unrelated conditions change only the older prefix and leave each 8,192-token input suffix, prediction positions and targets intact. Donors are selected from the same domain and overlap status where possible; the smoke control donors were cross-domain and are labeled in the result. Treat these as perturbation diagnostics, not as a decomposition of historical attention or evidence independent of distribution shift.
- Reports keep contamination statuses separate, and include token-weighted, document-weighted, and domain-balanced statistics. Confidence intervals bootstrap **paired documents**, not tokens, with a fixed seed and fixed strata by status, domain and subcategory. Singleton strata yield no variation. In particular, the standard run's narrow or collapsed intervals are conditional on the tiny set of available documents and should not be interpreted as population confidence. Token improve/degrade uses ±0.001 nats; threshold tails and quantiles are also emitted.
- Existing per-checkpoint directories contain event JSON, the corpus manifest snapshot, runtime JSON, compressed loss/rank/target arrays, CSV, HTML and SVG. Partial results are atomic and checksum-verified, with checkpoint, corpus, protocol and runtime identities. Resume using the same command and output root; it skips completed windows. Use a separate output root to force a fresh run, and one writer per result directory. The comparisons reject mismatched corpus/protocol hashes or unaligned target arrays. They report both `CE_A(C) − CE_B(C)` and `G_B(C) − G_A(C)`.

## Measured results

Standard tier, **domain-balanced CE in nats**, same RTX 5070 Ti and CuPy/BF16 runtime for every checkpoint:

| Step | Supervised tokens | CE@4K | CE@8K | CE@32K | CE@65K | Gain 8K→65K |
|---:|---:|---:|---:|---:|---:|---:|
| 23,250 | 48,782,081,516 | 2.21984 | 2.20068 | 2.64379 | 3.73770 | −1.53702 |
| 23,500 | 49,524,840,661 | 2.22167 | 2.20051 | 2.19631 | 2.19918 | +0.00133 |
| 23,950 | 50,876,202,405 | 2.22110 | 2.20085 | 2.19203 | 2.19245 | +0.00840 |

Baseline to latest: `I(8K) = −0.00018`, `I(65K) = +1.54525`, and `ΔG(8K→65K) = +1.54542` nats. The main measured change was removal of the large extrapolation penalty, not broad improvement in 4K or 8K language modeling. Latest 32K→65K gain was **−0.00042** nats. For 8K→65K, **42.27%** of tokens improved, **39.80%** degraded, and the rest were within tolerance. Individual domains differ substantially; most standard domains contribute just one document. The latest smoke score used a different (nested) position population and measured **+0.00628** nats at 8K→65K.

The exact-reference run on SQLite checked the first and last positions in its smoke block at both 8K and 65K. Max absolute difference between block NLL and exact **same-prefix** NLL was **1.20e−7** nats. The two first positions differed from full exact-`C` NLL by **0.00035** and **0.00013** nats, respectively; the last positions already had the exact history. This checks the implementation at those positions, not the approximation error across the full corpus. A fresh same-GPU smoke repeat was bitwise identical. The RTX 5080 repeat differed at 4K/8K (max individual NLL difference 0.1805 nats), so do not compare across devices as if they had identical numerical execution.

Each standard run processed 5,222,400 input tokens in 320 forwards, with 5,120 targets per context; latest forward + loss throughput was approximately 85,000 input tokens/s. Standard took **61–62 seconds after checkpoint load** and observed at most **6.67 GiB device-wide CUDA memory** and **1.12 GiB process peak RSS**. The latest smoke took **8.34 seconds** (corpus loading 0.077 s) and observed **6.65 GiB** device memory. The RTX 5080 baseline smoke observed **7.64 GiB**, including its different starting usage. Device usage is sampled at the benchmark start and CuPy allocations and includes other CUDA users, not just the benchmark; process RSS is the process high-water mark. Full is 2,560 forwards; extrapolating measured standard throughput gives **about eight minutes per checkpoint**, before extra rank/report overhead. Full was not run.

- [Standard comparison](../benchmarks/results/natural_long_context_utilization/standard_comparison/comparison.html) and [checkpoint evolution plot](../benchmarks/results/natural_long_context_utilization/standard_comparison/checkpoint_context_gain.svg)
- [Latest standard report](../benchmarks/results/natural_long_context_utilization/step_00023950_checkpoint_88d68d7b990457d3_suite_e2184a9eade8/natural_standard/report.html)
- [32K/65K counterfactual plot](../benchmarks/results/natural_long_context_utilization/step_00023950_checkpoint_88d68d7b990457d3_suite_e2184a9eade8/natural_controls/counterfactual.svg)

## Validation

```sh
MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q \
  tests/test_natural_long_context.py tests/test_natural_long_context_report.py \
  tests/test_live_benchmark_0092.py tests/test_capability_benchmarks_0093.py \
  tests/test_progressive_benchmarks_0097.py tests/test_unified_benchmark_0103g.py

CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy \
  MINI_LLM_NATURAL_GPU_TEST_CHECKPOINT=checkpoints/model_b_parallel_fork_migration_long \
  .venv/bin/python -m pytest -q tests/test_natural_long_context_gpu.py
```

The CPU suite passed 69 tests, including alignment, causality, loss/rank math, context isolation, actual corpus integrity, checkpoint gains, counterfactual suffix preservation and resume validation. The opt-in GPU test passed the 65K forward, causality under modification of later input tokens, and short→long→short isolation checks on actual Model B weights.
