# Model D: current-mixture exposure and content-quality audit

## Scope and verified state

- Saved checkpoint: **step 18420**, measured cumulative counters including both workers.
- Current on-disk mixture: **26 active sources**, APPS excluded, full 100-file DCLM export included.
- The checkpoint still records the previous mixture. This audit does not imply that the new mixture has been loaded by training.
- Current manifest SHA-256: `55c4ca0bdd4bd107227a78efbc1d7240ab0825bb7fe99a8a864aed8a25d30ce0`.
- Checkpoint mixture SHA-256: `0cb4ec3e3f2abce863278ad44dd63d18ec2b2f9b3c2daaeeffd579a76254a8d1`.
- All data reads were training-only and CPU-only. No sources, weights, payloads, checkpoints or training settings were changed.

## 1. Recorded exposure

Equivalent passes = cumulative supervised tokens from source / stored training tokens in source. These count repeated target exposure, **not unique coverage**, and use stored-token counts including EOS as the denominator. They are not evidence that every example has been seen. An exposure above 1 is not by itself a quality defect or a reason to remove a useful source.

| Active source | Equivalent passes |
|---|---:|
| long_pressbooks | **1.517** |
| jupyter_explained | **1.293** |
| taco_train | 0.422 |
| long_usgpo | 0.369 |
| long_uk_hansard | 0.335 |
| long_doab | 0.317 |
| opencoder_algorithmic | 0.264 |
| cpp_edu | 0.259 |
| technical_docs | 0.253 |
| python_edu | 0.251 |
| codesearchnet | 0.250 |
| c_edu | 0.216 |
| long_project_gutenberg | 0.188 |
| fineweb_edu | 0.156 |
| opencoder_snippets | 0.155 |
| wikipedia | 0.133 |
| github | 0.127 |
| long_pre_1929_books | 0.108 |
| finemath_4plus | 0.080 |
| dclm, divided by new full corpus | 0.050 |
| openwebmath | 0.041 |
| codenet_accepted | 0.037 |
| fineweb | 0.037 |
| finepdfs | 0.031 |
| cosmopedia_v2 | 0.025 |
| pes2o | 0.019 |

Pressbooks has 198,276,630 supervised tokens against 130,739,504 stored training tokens. Jupyter has 162,585,641 against 125,737,402. APPS is no longer active; its historical ratio was 1.751.

**DCLM denominator caveat:** the 5,883,336,323 recorded targets were drawn from the old 21,211,471,948-token subset, approximately **0.277 passes of that subset**. Dividing them by the newly published 118,801,806,236-token corpus gives **0.0495**, but is not evidence of prior sampling from the additional 80 files.

`exposure.csv` contains exact counts, ratios against both historical/current corpus sizes, weights and prospective pass increments per billion mixture targets.

## 2. Content survey methodology

- **128 training-law sampled windows per source: 3328 windows total.**
- Windows represent 61,693,740 sampled target positions; start/middle/end probes decoded **11,800,121 token visits**, including overlaps and repeated samples.
- Separately inspected bounded probes of the **eight longest indexed fragments per source: 208 targeted fragments**.
- All shard indexes were examined for length-based sampling concentration; expected means agree with the canonical current sampler calibration.
- Heuristics flag numeric-table-like text, very heavily repeated lines/chunks, or extreme low-diversity compressed material. Compression alone does not flag text.
- A source/window flag is not a semantic quality verdict. Longest-fragment selection is intentionally biased and cannot estimate general prevalence.
- For quality-survey fractions, a full sampled window is marked if any bounded probe flags. Those fractions are **not estimates of individual bad-token prevalence**.
- No comprehensive cross-document or cross-source near-duplicate search, factual evaluation, or model-loss evaluation was performed.

## 3. Most actionable finding: TACO contains related prime-table material

The eight longest TACO fragments are **all eight fragments longer than 65,536 tokens**. Five show numeric-table-heavy content:

| TACO provenance ID | Tokens including EOS | Problem | Expected share of TACO supervised targets |
|---|---:|---|---:|
| `5694:solution:2` | 351178 | Smallest multiplier making an integer a square | 3.436% |
| `3906:solution:35` | 316473 | **Gap in Primes** | 3.096% |
| `23133:solution:10` | 316034 | Integral solutions involving `N!` | 5.320% |
| `22177:solution:5` | 202902 | Harshad numbers / Project Euler 387 | 3.416% |
| `25123:solution:3` | 85793 | Product-sum numbers | 1.444% |
| **Combined** | | | **16.712%** |

The Gap in Primes record identifies the **same Codewars problem URL** as the removed APPS example: `https://www.codewars.com/kata/561e9c843a2ef5a40c0000a4`. Its decoded content includes the same problem statement, a large prime table and `def gap(...)`. This establishes **related cross-source content**, not byte-identical documents or proof that every listed value is identical.

Example of the table material: `487099, 487111, 487133, 487177, 487183, 487187, ...`.

These are strong candidates for targeted review/exclusion. Removing the APPS source did not eliminate this pattern from training. TACO has only 0.422 corpus-equivalent exposure on average, showing why a source-average ratio can hide individual outliers.

**Expected-share derivation:** for fragment length L on shard s with T_s tokens, N round-robin shards, and source expected targets per draw mu:

`expected target share = (L / T_s) * min(L - 1, 65536) / (N * mu)`.

These are current-policy expectations, not measured historical per-document counts. The five fragments together represent about **0.174% of expected targets in the full current mixture**, given TACO's current 1.039% token weight.

## 4. Other evidenced concerns

| Source | Observed content | Assessment |
|---|---|---|
| codenet_accepted | A 545929-token accepted solution (`s382631363`, problem `p00642`) contains a massive decimal lookup table. Two sampled windows also flagged as numeric-table-like. | Accepted status does not rule out hardcoded tables. Review records rather than rejecting CodeNet wholesale. This single longest flagged record is only about 0.033% of expected CodeNet targets. |
| opencoder_snippets | Seven of eight longest records flag; several C# examples repeat `using` directives heavily. Another repeats Java imports with very low diversity. | Concrete padding/repetition examples. These seven account for approximately 0.583% of expected source targets. |
| opencoder_algorithmic | Four of eight longest records flag: repeated lines in three records, numerical enumeration in another. | Candidate generation/repetition artifacts; inspect and filter particular records. Combined expected source share approximately 0.391%. |
| cosmopedia_v2 | Six of eight longest records flag; examples include repeated `&nbsp;`, repeated escape sequences/symbols and large emoji runs. | Concrete generation/format artifacts, not grounds to call the full synthetic corpus bad. These six outliers have only about 0.0004% expected source-target share. |
| openwebmath | Long records contain coordinate/color arrays, plot-path data, hex dumps and low-diversity scraped material. One sampled numeric window flagged. | Extraction/filtering concern. Some tables are legitimate, so numeric density alone is insufficient for automatic deletion. Six flagged longest records total approximately 0.132% of expected source targets. |
| github | A longest-fragment outlier contains a large geographic coordinate array. | Could be legitimate structured data; lower value for general code learning than explanatory code, but not established corruption. |
| jupyter_explained | One longest record contains a large sparse binary matrix dump. | Concrete numeric-output concern plus above-1x aggregate exposure; review notebook outputs/embedded matrices. |
| dclm | Three longest records are very large Gene Ontology mapping tables, including similar-looking versions. | Real scientific data, not necessarily garbage. Very small individual expected share (~0.011% combined); overlap is a review lead, not measured duplication. |

In the 128-window/source survey, numeric flags occurred in CodeNet (2), FineMath (1), and OpenWebMath (1). No other rules triggered in that random survey. **This is not a clean bill of health:** the strongest TACO outliers are rare document draws but large token contributions. The targeted length screen found them despite their absence from 128 random draws.

No strong low-information flags appeared in the inspected Pressbooks probes. It is above 1x exposure, but that does not establish poor content quality. Likewise, zero flags on a source is not proof that no bad records exist.

## 5. Provenance / general dataset risks

These are preparation facts and risks, not additional measured prevalence:

- New coding manifests describe exact newline-normalized hashing, while lexical SimHash near-duplicate detection is **audit-only**. Exact dedup does not remove related solutions with changed wrappers/literals. CodeNet reports Accepted-only selection; TACO records evaluation-group exclusions.
- OpenCoder algorithmic and synthetic-code-snippet exports come from the same annealing collection, not necessarily independent corpora. Generated examples should be checked for repeated/padded outputs.
- Cosmopedia is synthetic; factual errors and recurring templates are additional risks not measured by this surface screen.
- Long-form exact-text dedup spans the six configured long-form sources, not every source in the mixture. Changed editions, OCR variants, excerpts, scientific PDFs and mirrored text can still overlap.
- Some older sources have weaker recorded build provenance. In particular the source called `github` references `gharchive-dolma-*.json`; its coding classification should not be assumed equivalent to a clean repository-file export.
- Long documents can be good books. Do not apply a universal length cutoff to all source types.

## 6. Recommended priorities

1. **Target TACO's giant lookup-table records first**, including the surviving Gap in Primes example. Preserve algorithms and explanations; remove or exclude numerical answer dumps, not entire mathematical topics.
2. Inspect/filter CodeNet lookup tables and OpenCoder repeated-padding examples using source-specific rules. Never silently truncate documents and splice unrelated content.
3. Review Jupyter output/matrix dumps. Consider reducing Jupyter and Pressbooks sampling weights if repeated exposure is not intended, but do not remove solely because the ratio exceeds 1.
4. For web/math/synthetic data, measure the broader frequency of the flagged patterns before changing whole-source weights. Treat numeric/symbol screens as review queues, not automatic truth.
5. Audit cross-source near-duplicates, especially algorithm-problem overlap, separately. The same problem surviving in TACO makes this a concrete priority.

No recommendations were applied. The existing pending-peer-draw resume blocker also remains unchanged.

## Artifacts and validation

- `audit.json`: checkpoint/mixture identities and exposure summary.
- `exposure.csv`: all active sources, exact exposure calculations.
- `<source>.json`: sampled-window metrics/examples and the eight longest fragment probes, including exact shard offsets for follow-up.
- `research/model_d/data_exposure_audit.py`: read-only orchestration and length/exposure audit.
- `research/model_d/data_quality_screen.py`: bounded content heuristics and sampler.

Executed successfully:

```sh
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 .venv/bin/python -m research.model_d.data_exposure_audit --root token_shards_ensemble_32k_mixed --checkpoint checkpoints/model_D --output research/model_d/artifacts/data_audit --draws 128

MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest tests/test_data_quality_screen.py tests/test_source_sampling.py tests/test_mixed_shards.py -q
```

Audit completed in 8.2 seconds; **68 focused tests passed**. Use a fresh output directory for another run.
