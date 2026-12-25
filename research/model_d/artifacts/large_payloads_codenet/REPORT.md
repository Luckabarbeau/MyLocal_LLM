# CodeNet Accepted large-payload census

## Meaning of the result

**6,271 candidate records carry 70.30288910259881% of expected CodeNet training-target weight, but only 10.511147004211718% of raw CodeNet training tokens.** This is a **candidate-record expected source training-target share**, NOT actual bad-token share. Ordinary problem statements and useful code inside candidate records receive that record's weight too. No removal is recommended or performed.

The ratio of expected target share to raw corpus-token share is **6.688412698864272×**. Current token-anchor document sampling weights a record by length; expected target count adds another length factor until the 65,536-target cap, making very long records disproportionately influential.

## Inventory and method

- Current manifest SHA-256: `1374b4ffe02f34aff803caee26c4083874f22a05ecf526300d33d8d13ab33614` (24 sources).
- CodeNet training inventory: **82 shards**, **7,068,358 indexed physical fragments**, **11,003,274,662 tokens**. Fragment count exceeds manifest original-document count because physical shard boundaries split documents. No one-token fragments were present.
- Screened every one of **13,430 fragments >=16,384 tokens**; **7,126** are >=65,536 tokens. Four deterministic spaced nonoverlapping 2,048-token probes per fragment, using the unmodified common `screen_region` helper.
- **53,720 probes / 110,018,560 probed tokens**, or 7.632761828789159% of tokens in the screened long fragments. A candidate requires at least two flagged probes. Exactly **4** noncandidates had one flagged probe.
- Matching 65,536-context calibration: `token_shards_ensemble_32k_mixed/.source_sampling_stats/6b8afdcf7557dd8b987e9845129c0695d95eaf14b0c45d86e4b45db99b7b8c66.json`.
- Cached and recomputed source mean both equal **9754.529572166075 targets/draw**.
- Per-fragment weight: `L / eligible_shard_token_mass * min(L-1,65536) / 82 / source_mu`. Sum across all eligible source fragments is **1.0**.
- All shares below are conditional on CodeNet, not the entire 24-source mixture. The calibrated CodeNet mixture target weight is `0.021169832214804427`.

## Threshold comparison

| Minimum fragment tokens | All fragments | All-fragment raw tokens | All-fragment expected source target share | Candidates | Candidate raw tokens | Candidate raw source token share | Candidate expected source target share |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 13,430 | 1,441,399,096 | 82.641276% | 6,271 | 1,156,570,375 | 10.511147% | 70.302889% |
| 32,768 | 8,957 | 1,342,621,763 | 80.543041% | 6,036 | 1,151,505,858 | 10.465120% | 70.199043% |
| 65,536 | 7,126 | 1,259,629,724 | 76.914205% | 5,895 | 1,145,431,460 | 10.409914% | 69.941540% |

Raising the cutoff from 16,384 to 65,536 excludes 376 candidates but changes candidate-record expected source target share by only about 0.361349 percentage points. Within the >=65,536 subset, candidates account for **90.934490%** of expected targets.

The 7,159 noncandidate long fragments contribute **12.338387342126578%** of expected source targets. Fragments below 16,384 contribute **17.358723555274613%** and were not screened by this study.

## Categories

| Candidate flag | Records | Raw tokens in candidate records | Raw source token share | Expected source target share |
|---|---:|---:|---:|---:|
| `large_opaque_payload` | 5,773 | 1,117,100,736 | 10.152439% | 68.172439% |
| `large_numeric_payload` | 498 | 39,469,639 | 0.358708% | 2.130450% |

No candidate had both categories in this run. Category names describe surface patterns, not encoding identity, security properties, or semantic usefulness. No encoded content was reconstructed or analyzed.

## Bounded recognizable examples

The first 512 tokens were decoded only for the top 20 candidates and top 10 noncandidate examples; stored sanitized beginnings are at most 160 characters. Complete text was never decoded.

- Largest candidate: `train_shard_00031.bin:[84282018,84827947)`, 545,929 tokens, numeric. Beginning identifies **Problem F: Ben Toh**. Three later probes contain long decimal lists such as `21893.82, 21894.44, 21895.06` and `42172.85, 42173.48, 42174.10`. These probes contain 341–410 numeric items each.
- Numeric candidate `train_shard_00001.bin:[93561468,93889663)`, 328,195 tokens: later probes contain extended integer-array assignments such as `a[9118]=335375775; a[9119]=335375777`.
- Leading opaque candidate `train_shard_00028.bin:[31354670,31719771)`, 365,101 tokens: beginning asks about an analog clock. Later probe opaque-character fractions are approximately **0.99546, 1.0, 0.77891**; opaque strings are redacted in saved excerpts.
- Longest noncandidate `train_shard_00051.bin:[133356432,133800013)`, 443,581 tokens: begins with a 200-point problem about a string S; no probes flag. Other noncandidate beginnings mention a KEYENCE string and a staircase. A noncandidate is not proof that its full text is clean.

### Top 20 candidates by expected source target share

Exact weights, probe metrics, sanitized beginnings, absolute paths and span indices are in `summary.json`; all candidate records are in `candidates.jsonl`.

| Rank | Shard suffix | Token span [start,end) | Tokens | Flag |
|---:|---:|---|---:|---|
| 1 | 00031 | [84282018,84827947) | 545,929 | numeric |
| 2 | 00028 | [31354670,31719771) | 365,101 | opaque |
| 3 | 00023 | [126567792,126917928) | 350,136 | opaque |
| 4 | 00048 | [73736592,74074067) | 337,475 | opaque |
| 5 | 00013 | [15975748,16304559) | 328,811 | opaque |
| 6 | 00040 | [83750899,84079707) | 328,808 | opaque |
| 7 | 00001 | [93561468,93889663) | 328,195 | numeric |
| 8 | 00040 | [82756307,83084150) | 327,843 | opaque |
| 9 | 00028 | [31916276,32240887) | 324,611 | opaque |
| 10 | 00077 | [36967469,37291889) | 324,420 | opaque |
| 11 | 00019 | [75067385,75391166) | 323,781 | opaque |
| 12 | 00019 | [78805759,79129284) | 323,525 | opaque |
| 13 | 00019 | [74193823,74517188) | 323,365 | opaque |
| 14 | 00060 | [29711250,30033313) | 322,063 | opaque |
| 15 | 00074 | [103571577,103892832) | 321,255 | opaque |
| 16 | 00074 | [103226009,103545891) | 319,882 | opaque |
| 17 | 00019 | [73357647,73676901) | 319,254 | opaque |
| 18 | 00019 | [80602726,80921860) | 319,134 | opaque |
| 19 | 00029 | [98653933,98972252) | 318,319 | opaque |
| 20 | 00001 | [117552869,117870503) | 317,634 | numeric |

## Previously sampled 235,471-token blob

**Included and classified as a candidate.** Exact identity: `train_shard_00029.bin`, span index **44393**, `[76824203,77059674)`.

- Flag: `large_opaque_payload`.
- Fragment-relative probe starts: **0, 77807, 155615, 233423**.
- Only the two interior probes flag, with opaque-character fractions **0.9851503078594712** and **0.9846499438412579**.
- Candidate-record expected source target share: **0.00014374319501486357**, or **0.014374319501486358%** of CodeNet targets.

## Validation and preservation

Run with a **180-second tool timeout**; scan finished in **14.82037931800005 seconds** before artifact serialization. Command:

```sh
PYTHONDONTWRITEBYTECODE=1 MINI_LLM_BACKEND=numpy TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' .venv/bin/python -B -m research.model_d.codenet_payload_census --workers 4
```

All embedded inventory, calibration, probe-boundary, known-record and [0,1] share assertions passed. Independent checks on the serialized JSONL also passed: 6,271 distinct candidate spans, four probes each, valid span lengths, total candidate tokens exactly 1,156,570,375, and summed expected shares matching the summary at relative tolerance 1e-12. No corrective edits were required.

Before/after size, mtime, ctime and inode matched for **171 input files**: training shards and indices, manifest, tokenizer, calibration and study/helper sources. SHA-256 checks additionally confirmed unchanged study/helper source files and manifest. These are metadata checks, **not full shard-content hashes**; access times are intentionally excluded. No validation payloads, model weights or GPUs were accessed; no production, common-helper, dataset or sidecar files were written.

## Files

- `candidates.jsonl`: all 6,271 candidates, exact absolute paths and bounds, size, flags, expected share, four probes with metrics and short sanitized excerpts; no full text.
- `summary.json`: exact aggregate masses, thresholds, categories, known blob, top 20 candidates and top 10 noncandidate long examples with bounded beginnings.
- `shards.json`: all 82 per-shard inventories and masses.
- `input_state.json`: before/after preservation evidence and source hashes.

## Caveats

Four spaced probes can miss localized payloads, and a flag can include legitimate tables, generated code or other useful material. Neither candidates nor noncandidates are definitive semantic labels. Expected shares assume the current AR sampling contract and context, not observed training counters. The requested formula omits finite anchor-rejection fallback; there are no one-token fragments here and cached/recomputed source means agree exactly. Sanitization is best effort, not a general secret/PII guarantee. This study performs no removal and makes no claim about actual bad-token prevalence.
