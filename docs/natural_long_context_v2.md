# Natural long-context utilization: expanded corpus (v2)

V2 adds a separate corpus without changing the [legacy configuration or results](natural_long_context.md). The [progressive training suite](../benchmarks/configs/foundation_capabilities_0097_progressive.json) schedules `natural_standard_v2`, `natural_full_v2`, and the legacy `natural_standard` every 500 million supervised tokens. The standalone v2 suite still supports explicit checkpoint runs. All 20 retained v1 sequences carry over with identical token arrays and target positions.

## Corpus

**90 documents, 89 independent clusters, 20,802,272 tokens.** Lengths are measured with the exact 32,768-token Model B tokenizer after extraction. A qualifying document has at least 67,584 tokens. The shortest retained one has 72,067. The [inventory](../benchmarks/datasets/natural_long_context/v2/inventory.csv), [domain statistics](../benchmarks/datasets/natural_long_context/v2/domain_statistics.csv), and [manifest](../benchmarks/datasets/natural_long_context/v2/manifest.json) identify each work, its revision and license where applicable, and the source, processed-text, and token hashes. Raw downloads and reusable NPY arrays are local; they are not distributed in Git.

| Domain | Documents | Works / independent clusters | Total tokens | Min | Median | Max | Standard v2 docs |
|---|---:|---:|---:|---:|---:|---:|---:|
| LongCode | 20 | 20 / 19 | 2,775,975 | 72,218 | 138,954 | 258,635 | 7 |
| LongScience | 9 | 9 / 9 | 1,736,346 | 116,936 | 158,283 | 302,755 | 7 |
| LongFantasy | 8 | 8 / 8 | 867,657 | 76,012 | 106,745 | 163,725 | 7 |
| LongNovel | 11 | 11 / 11 | 1,727,878 | 81,043 | 139,630 | 324,751 | 7 |
| LongJournal | 9 | 9 / 9 | 1,560,552 | 72,067 | 165,952 | 328,772 | 6 |
| LongTechnical | 12 | 12 / 12 | 4,947,933 | 94,155 | 190,929 | 1,928,713 | 6 |
| LongEducation | 2 | 2 / 2 | 569,035 | 169,228 | 284,517.5 | 399,807 | 2 |
| LongHistory | 10 | 10 / 10 | 2,937,391 | 78,781 | 277,792.5 | 903,281 | 6 |
| LongGovernment | 9 | 9 / 9 | 3,679,505 | 73,876 | 386,437 | 735,233 | 6 |

Code spans 19 distinct projects and 14 languages, including CPython, pandas, PostgreSQL, Godot, GNAT, GHC, and YJIT. SQLite is the only project contributing two files. The science additions include planetary science, engineering, ecology, and geology. Science remains six below target: short reports, problematic PDF extraction, or unclear reuse terms limited selection. Fantasy is two below target and journal one below: long independent early editions with reliable transcriptions were scarce. Government is one below after restricting selection to coherent reports and checking reuse quality. Education fell eight below: two of the qualifying textbooks were excluded for confirmed training overlap; only one new textbook survived the available acquisition and audit. The standard tier prioritizes independent clusters and fills by domain round-robin; it cannot make up for the education shortfall.

### Contamination

The [audit](natural_long_context_v2_audit.md) scanned 12 source provenance indexes, three smaller packed training sources, and targeted train passages for matched long-form records. Two OpenStax Physics volumes were **known overlaps** and removed. The original nine overlapping PG19 works remain excluded and are not counted as v2 candidates. All 90 v2 documents are **unknown**, with **zero verified or probable holdouts** in every domain. Incomplete indexes for FineWeb, FineWeb-Edu, FinePDFs, PeS2o and GitHub prevent a clean validation claim; recent source revisions can preserve old passages. The [v2 validation exclusions](../benchmarks/datasets/natural_long_context/v2/validation_exclusions.json) give future dataset builders document/work identities and hashes to check against, not a change to the active training pipeline.

## Reproduce and run

From the repository root. The v2 builder reuses, but does not write to, the pinned v1 corpus. If the local v1 arrays are not present, first prepare v1 using the [legacy instructions](natural_long_context.md), then pass `--legacy benchmarks/data/builds/natural_long_context/manifest.json` to the v2 builder. V2 output defaults to `benchmarks/data/builds/natural_long_context_v2`; select that rebuilt manifest explicitly in a copied suite to evaluate it. Use the same checkpoint tokenizer and extractor versions recorded in the manifest (including `pdftotext` for PDFs); a changed pinned asset fails verification. The local builds used `tokenizers` 0.23.2.

```sh
# Reuse the checked-in audit overlay; use --download if the build cache is empty:
MINI_LLM_BACKEND=numpy .venv/bin/python -m apps.data.benchmark_datasets.prepare_natural_long_context_v2
# Fetch any missing v2 source assets on another machine:
MINI_LLM_BACKEND=numpy .venv/bin/python -m apps.data.benchmark_datasets.prepare_natural_long_context_v2 --download
```

To repeat contamination screening from local training data, follow the [pre-audit, audit, and rebuild commands](natural_long_context_v2_audit.md#rerun-after-preparation). A fresh offline v2 build produced a byte-identical manifest. The v1 manifest was byte-identical before and after.

```sh
# Fast (unchanged v1), 10 docs × 512 targets:
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m benchmarks.run_checkpoint_suite \
  --checkpoint checkpoints/model_b_parallel_fork_migration_long \
  --suite benchmarks/configs/natural_long_context_utilization.json --benchmarks natural_standard

# Expanded standard, 54 docs × 1,024 targets:
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m benchmarks.run_checkpoint_suite \
  --checkpoint checkpoints/model_b_parallel_fork_migration_long \
  --suite benchmarks/configs/natural_long_context_utilization_v2.json --benchmarks natural_standard_v2

# Expanded full, 90 docs × 2,048 targets; rank diagnostics enabled:
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m benchmarks.run_checkpoint_suite \
  --checkpoint checkpoints/model_b_parallel_fork_migration_long \
  --suite benchmarks/configs/natural_long_context_utilization_v2.json --benchmarks natural_full_v2
```

Both v2 tiers use lengths 512 through 65,536 on the eight-point legacy grid. Standard uses the first eight distributed 128-token blocks; full uses all sixteen. The fixed-target evaluator, FP32 NLL, FP64 aggregation, fresh independent forwards, scored-row-only output projection, and atomic resume are unchanged. For a block at context `C`, scored tokens receive `C−127…C` preceding tokens. V2 keeps per-token NLLs and optional ranks in compressed NPZ rather than routinely emitting a redundant long token CSV. The optional contiguous and repeated-expression diagnostic subsets were not added.

For a later retrospective, use the working checkpoints extracted as in the [legacy guide](natural_long_context.md#retrospective-evaluation), with the same GPU as the latest run:

```sh
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m benchmarks.run_checkpoint_suite \
  --checkpoint checkpoints/natural_long_context_pre65k/model_b_parallel_fork_migration_long \
  --checkpoint checkpoints/natural_long_context_23500/model_b_parallel_fork_migration_long \
  --suite benchmarks/configs/natural_long_context_utilization_v2.json --benchmarks natural_standard_v2

.venv/bin/python -m mini_llm_eval.reporting.natural_long_context_report --no-token-csv \
  benchmarks/results/natural_long_context_utilization_v2/step_*/natural_standard_v2/result.json \
  -o benchmarks/results/natural_long_context_utilization_v2/standard_comparison
```

Step 23,250 was stopped on request; its 219 already-completed blocks are resumable. Step 23,500 was not run. No newer corrected-sampling checkpoint weights were found in the previously audited checkpoint location; its logs are not restorable model weights. V1 comparisons remain valid as v1 results; do not compare scores across versions as if they were paired.

## Model B measured result

Step **23,950**, 50,876,202,405 supervised tokens, `natural_standard_v2`, RTX 5070 Ti, CuPy/BF16. CE in nats/token, domain-balanced:

| CE@512 | CE@1K | CE@2K | CE@4K | CE@8K | CE@16K | CE@32K | CE@65K |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.44172 | 2.34400 | 2.28280 | 2.24081 | 2.22855 | 2.22253 | 2.22180 | 2.22228 |

| Gain 8K→16K | Gain 16K→32K | Gain 32K→65K | Gain 8K→65K | Monotonicity violation (aggregate curve) | Mean document violation (domain-balanced) |
|---:|---:|---:|---:|---:|---:|
| +0.00602 | +0.00073 | −0.00048 | +0.00628 | 0.00048 | 0.00313 |

The paired, domain-stratified cluster bootstrap interval for the 8K→65K gain is **[0.00391, 0.00875]** nats; this is conditional on the sampled works and does not establish holdout independence. The positive component is **0.04087** nats and the degradation magnitude **0.03459** nats. Their difference yields the net gain, not a decomposition of retrieval or interference. About **43.43%** of tokens improved, **41.45%** degraded, and **15.12%** were within ±0.001 nats. The aggregate CE increase from 32K to 65K is counted in the exact monotonicity diagnostic even though it is smaller than 0.001. Effective 50%/90%/95% context from the 512 reference is **2K / 4K / 8K**, and from the 8K reference it is **16K / 32K / 32K**. These are grid-based diagnostics; the observed minimum CE was at 32K.

### Per-domain cross-entropy and historical gain

Token-weighted nats/token within each domain, all with unknown training overlap. Historical gain is `CE@8K − CE@65K`; negative gain is the nonnegative degradation magnitude, subtracted from positive gain. The components can differ from the displayed net by a rounding unit. The [CSV](../benchmarks/results/natural_long_context_utilization_v2/step_00023950_checkpoint_88d68d7b990457d3_suite_014a3ef33d4b/natural_standard_v2/domain_ce.csv) retains full precision.

| Domain | CE@4K | CE@8K | CE@16K | CE@32K | CE@65K | Historical gain | Positive gain | Negative gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LongCode | 1.40477 | 1.38902 | 1.38258 | 1.38161 | 1.38342 | +0.00560 | 0.04894 | 0.04334 |
| LongScience | 2.33718 | 2.31934 | 2.31299 | 2.31526 | 2.31458 | +0.00476 | 0.04367 | 0.03890 |
| LongFantasy | 2.88055 | 2.86755 | 2.85987 | 2.85822 | 2.85860 | +0.00895 | 0.04096 | 0.03201 |
| LongNovel | 2.72096 | 2.71107 | 2.70524 | 2.70285 | 2.70276 | +0.00831 | 0.03857 | 0.03026 |
| LongJournal | 2.75680 | 2.74883 | 2.73936 | 2.73974 | 2.74098 | +0.00786 | 0.03940 | 0.03154 |
| LongTechnical | 2.05631 | 2.05068 | 2.04301 | 2.04014 | 2.03917 | +0.01151 | 0.04394 | 0.03244 |
| LongEducation | 1.82012 | 1.80590 | 1.80566 | 1.80819 | 1.80924 | −0.00334 | 0.03191 | 0.03525 |
| LongHistory | 2.42677 | 2.41121 | 2.40552 | 2.40251 | 2.40290 | +0.00831 | 0.04528 | 0.03697 |
| LongGovernment | 1.76384 | 1.75337 | 1.74855 | 1.74766 | 1.74884 | +0.00453 | 0.03513 | 0.03060 |

The standard run completed **3,456 forwards**, using **56,401,920 input tokens** and **55,296 matched targets per context**. It took **662.8 seconds** after checkpoint loading (85.5K input tokens/s), with **6.67 GiB** observed device-wide CUDA memory and **1.00 GiB** process peak RSS. The 90-document full tier is **11,520 forwards** and **188,006,400 input tokens**, an estimated **37 minutes** at measured throughput before rank/report overhead. It was not run.

- [Latest expanded report](../benchmarks/results/natural_long_context_utilization_v2/step_00023950_checkpoint_88d68d7b990457d3_suite_014a3ef33d4b/natural_standard_v2/report.html)
- [Domain CE curves](../benchmarks/results/natural_long_context_utilization_v2/step_00023950_checkpoint_88d68d7b990457d3_suite_014a3ef33d4b/natural_standard_v2/context_nll.svg) and [gain curves](../benchmarks/results/natural_long_context_utilization_v2/step_00023950_checkpoint_88d68d7b990457d3_suite_014a3ef33d4b/natural_standard_v2/context_gain.svg)

## Implementation and validation

- `apps/data/benchmark_datasets/prepare_natural_long_context_v2.py`, `benchmarks/natural_v2_{code,literary,science,technical}_candidates.json`: pinned acquisition, length checks, immutable legacy reuse, independent tier selection, inventory and exclusions.
- `research/natural_long_context/audit_natural_long_context_v2.py`: reproducible index/shard audit and checkpoint-source provenance.
- `benchmarks/natural_long_context.py`, `mini_llm_eval/reporting/natural_long_context_report.py`: versioned tier dispatch, positive/degradation gains, exact monotonicity, effective context, group-aware bootstrap, and comparisons from saved arrays.
- `benchmarks/configs/natural_long_context_utilization_v2.json` and `benchmarks/datasets/natural_long_context/v2/`: opt-in configuration, versioned manifest, audit overlay, inventory, statistics and exclusions.

Validated with **86 CPU tests**, including v1 version boundaries, actual v2 array hashes and alignment, deterministic balanced selection, known-overlap filtering, gain/monotonicity/effective-context arithmetic, cluster bootstrap and resume behavior. The production v2 standard run independently verified Model B's 65K GPU execution across the expanded selection.
