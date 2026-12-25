# Large training payloads: targeted follow-up

## Main result

**There are significant additional large-payload cases. The largest confirmed structural issue is CodeNet's generated executable-embedding wrappers, not just prime tables.** This deeper investigation materially changes the earlier, limited assessment of CodeNet's outliers.

No datasets, mixture entries, weights, checkpoints or running training were modified. All study execution was CPU-only and read training shards, not held-out data. Encoded executables were never reconstructed, decoded, decompressed, compiled or executed.

Current 24-source mixture SHA-256: `1374b4ffe02f34aff803caee26c4083874f22a05ecf526300d33d8d13ab33614`.

## 1. CodeNet: thousands of generated binary-embedding wrappers

The census examined all **13,430 indexed CodeNet fragments >=16,384 tokens** across 82 training shards. Four spaced nonoverlapping 2,048-token probes were examined per fragment. A candidate requires at least two payload-like probes.

| Category | Candidate records | Expected CodeNet supervised-target weight of those records |
|---|---:|---:|
| Large opaque payloads | 5,773 | 68.1724% |
| Large numeric payloads | 498 | 2.1305% |
| **Combined** | **6,271** | **70.3029%** |

The candidate records contain **1,156,570,375 stored tokens**, or **10.5111% of CodeNet's corpus**. The length-biased sampler amplifies their expected target contribution to about 70.3% of that source.

**These are whole-record candidate weights, not a claim that 70.3% of CodeNet targets are individually bad.** The records also contain problem statements and sometimes original algorithm source.

### What the opaque material actually is

Bounded source inspection establishes that the three leading opaque candidates are generated Rust wrappers containing an encoded executable in a large string. Visible source includes:

- A `cargo-atcoder` generated-code comment and commented original source.
- Constants named `TBL` and `BIN`.
- A wrapper writing the result of `decode(BIN)` to a file and invoking it through `std::process::Command::new`.

Only those visible source operations were inspected; none was run, and the decoding function's implementation was not analyzed.

Across all opaque candidates, bounded heads identify:

- **5,524 explicitly Rust-labelled records (95.69%).**
- **5,362** with the `cargo-atcoder` marker.
- **4,646 Rust-labelled records** with `decode(BIN)`, `write_all` and `Command::new` all visible within the bounded head.

Those marker counts are lower bounds, not an assertion that every opaque candidate is an executable wrapper. Other-language opaque examples include a Bash quoted blob and a C++ long character string whose purpose was not established.

For the user's objective, enormous encoded executable strings are not useful substitutes for learning source algorithms. Original source comments may be worth retaining where cleanly separable; the bulk embedding is a clear cleanup priority.

### Numeric examples

- **545,929-token** record: huge decimal lookup table in “Problem F: Ben Toh.”
- **328,195-token** record: many precomputed assignments such as `a[9118]=335375775; a[9119]=335375777`.
- The previously sampled **235,471-token opaque record** was included and flagged by both interior probes.

Full census evidence: `../large_payloads_codenet/REPORT.md`, `candidates.jsonl`, `summary.json`. Additional wrapper diagnosis: `../large_payloads_codenet/REPORT_opaque_addendum.md` and `opaque_diagnosis.json`.

## 2. TACO: many more numerical/opaque dump records

All **60 TACO fragments >=16,384 tokens** were probed, not just its eight longest records.

- **36 large-payload candidates**.
- **2,078,687 stored tokens** in candidate records: **0.4325%** of the source's stored tokens.
- **20.4280% of expected TACO supervised-target weight** belongs to those candidate records.

Recognizable large records include:

| Fragment length | Problem / content | Expected TACO target share of record |
|---:|---|---:|
| 316,034 | Factorial-equation answer data | 5.320% |
| 351,178 | Smallest multiplier making a square; large numeric material | 3.436% |
| 202,902 | Harshad-number answer lists | 3.416% |
| 316,473 | **Gap in Primes**, same original problem URL as the APPS case | 3.096% |
| 85,793 | Product-sum answer data | 1.444% |

Other candidates include partition-related tables and opaque literals. Exact shard offsets and probe metrics are in `taco_candidates.jsonl`; human-recognizable beginnings and highest-weight records are in `summary.json` under `taco_long_record_census`.

The separate random survey saw six candidate windows in 1,024 TACO draws; three windows came from the same large numerical document. These are **not six independent bad documents**. The census is the stronger record-level result.

## 3. Current-mixture impact

Current source target weights are approximately **2.117% CodeNet** and **1.0585% TACO**.

| Census candidate set | Expected share of all current-mixture targets drawn from candidate records |
|---|---:|
| CodeNet candidates | **1.4883%** |
| TACO candidates | **0.2162%** |
| **Combined** | **1.7045%** |

This is enough to prioritize cleanup, especially given the opportunity cost of learning long binary representations. It is **not** a measured 1.7045% bad-token rate: whole-record weights include useful parts, probes can miss local payloads, and some numerical data can be legitimate. Other sources' additional cases are not included in this census total.

Expected record target share under the current sampler:

`L / eligible_shard_token_mass * min(L - 1, 65536) / shard_count / expected_source_targets_per_draw`.

These are expected current-policy shares, not historical per-record counts.

## 4. Other sources: bigger bounded survey and manual checks

Surveyed **1,024 sampled training windows per source** for the 23 sources other than CodeNet: **23,552 windows** total. Four probes are used only for sampled windows >=16,384 tokens. Short windows and small result tables are intentionally outside the large-payload classification.

| Source | Candidate windows / sampled windows | Share of sampled target weight in candidate windows | What was observed |
|---|---:|---:|---|
| FineMath 4+ | 5 / 1024 | 3.04% | Three opaque examples are raw notebook JSON. Two have `image/png` visible in their bounded heads; other numeric flags include a calculator-style instruction listing and a large numerical table. |
| OpenWebMath | 4 / 1024 | 2.10% | Long hexadecimal dump listings and opaque dumped text. Three examples have unmistakable address/hex/ASCII rows. |
| Python Edu | 1 / 1024 | 2.67% | A large opaque window within an exported Python machine-learning tutorial; `base64` is visible in the bounded head. |
| USGPO | 4 / 1024 | 0.395% | Extended coordinate lists and regulatory/payment tables. Two sampled windows overlap the same document. |

These are **sample-target-weight fractions in candidate windows**, not reliable census prevalence or individual bad-token fractions. In particular, the Python estimate is driven by one long window and is unstable. Numerical calculator instructions may be useful code, not junk; this is a concrete reason not to delete every flag automatically.

The remaining surveyed sources, including full DCLM, FineWeb/Edu, scientific papers and major book sources, did not have a window meeting the two-probe candidate criterion in this run. A few had one flagged probe. This is **not proof those corpora are clean**, nor does it rule out tables smaller than the selected scope or localized dumps missed by the probes.

## 5. Large dumps versus small useful tables

The common screen requires:

1. Fragment/window length >=16,384 tokens.
2. At least two distinct nonoverlapping 2,048-token probes that look numeric-dump-like or overwhelmingly opaque-string-like.
3. Numeric minimum sizes/counts and density criteria; not merely seeing a number or a short array.

Thus a short results table inside an otherwise ordinary article is not enough to classify a whole window. This remains a surface heuristic and is intended to produce a review queue, not a universal deletion rule. Long texts, equations, normal algorithm code and even some structured numerical listings can be valuable.

## 6. Recommended next change, not performed

1. **Prioritize CodeNet generated executable embeddings and enormous hardcoded tables.** Preserve clean source algorithms where separation is unambiguous; otherwise exclude pathological records from the training view rather than deleting raw data.
2. **Exclude/review TACO's large precomputed-answer records**, including the surviving prime-table material.
3. For notebooks and exported tutorials, strip encoded image/output payloads while retaining narrative and source cells, where structure permits. Do not reject all FineMath or Python educational data.
4. Review large hex/coordinate dumps separately from short useful result tables.
5. Publish any filtered view as an explicit dataset transition with updated counts, calibration and provenance. Do not edit active shards under a running trainer. Do not splice separated text fragments into false next-token adjacency.

No filtering, payload deletion, source removal, mixture change or training restart was performed.

## Validation and artifacts

- CodeNet census inventory/calibration/preservation assertions and serialized-candidate checks passed.
- CodeNet wrapper-diagnosis counts and unchanged-input checks passed.
- TACO census mean matched canonical calibration; its >=16K count was exactly 60.
- Current manifest bytes were unchanged after the main survey.
- **75 focused tests passed**: large-payload/quality tests, source-sampling tests and mixture-loader tests.
- `git diff --check` passed.
- Scope tests explicitly preserve ordinary code/prose/small tables and require multiple separated probes for large-window candidates.

Scripts: `research/model_d/large_payload_screen.py`, `large_payload_audit.py`, and `codenet_payload_census.py`.

Artifacts here:
- `summary.json`: survey summaries and TACO census.
- `sample_candidates.jsonl`: sampled-window candidates with exact paths/offsets and bounded sanitized evidence.
- `taco_candidates.jsonl`: all TACO long-fragment candidates.
- `<source>.json`: per-source sampled metrics and examples.

Main survey completed in 42.3 seconds. CodeNet census completed in 14.8 seconds; study outputs and the bounded diagnosis are separate. No source dataset was fully re-encoded or content-hashed.
