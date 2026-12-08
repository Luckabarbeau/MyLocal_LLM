# Reasoning V2 scheduler-result comparison

`python -m benchmarks.reasoning_v2.compare` is an **offline report consumer** of the existing native/HF scheduler `result.json` envelope. It does not load weights, tokenize new text, launch generation, download models, or introduce another evaluation framework. HF evaluation continues to use `benchmarks.reasoning_v2.models run` and the existing scheduler.

## Commands

From the repository root:

```sh
python -m benchmarks.reasoning_v2.compare compare \
  --result path/to/model_b/math/result.json --label ModelB \
  --result path/to/model_b/logic/result.json --label ModelB \
  --result path/to/hf/math/result.json --label HF-base \
  --result path/to/hf/logic/result.json --label HF-base \
  --manifest HF-base=path/to/hf_model.json \
  --output-dir benchmarks/results/reasoning_v2_comparison

python -m benchmarks.reasoning_v2.compare inspect \
  --result path/to/result.json --case-id math_arithmetic_t0_g0_0
```

Supply one `--label` per `--result`, in the same order. Reuse a label only for different domains of the **same checkpoint and exposure**. One checkpoint alone is a valid inventory/report; it produces no invented comparator or paired interval. `--samples` (default 2000), `--seed` (42), and `--examples` (3 per domain/mode, ID-sorted rather than representative) configure reporting only.

Inputs may also use `archive.zip::exact/member/result.json`. Members are read directly, without extraction. Aggregate `actual_results.json` and `acceptance.json` are not substitute case-level envelopes. A complete scheduler event and case evidence are required; failed, summary-only, missing-case, missing-mode, and missing-verification inputs are rejected rather than filled with fabricated results or zeros.

`inspect` prints the complete recorded case as JSON: semantic task, prompts, choices, candidate scores, native tokens/logprobs/ranks/top-token diagnostics, actual generated tokens and raw text, budgets, stop details, answer verification and explanation verification where present. It also prints the result protocol and canonical reference diagnostics. Missing recorded fields are not reconstructed by running a model.

## Matching contract

* Each label must cover exactly the same domains as every other label. Math and logic remain separate rows and separate paired analyses, never one pooled score.
* Per-domain result protocols must be identical, including task hash, selected IDs, modes, sparse E/F selections, budgets, verifier limits and source hashes. The stored protocol hash is checked against its contents. Source identities are compared **between recorded results**, not against today's source files.
* All task-semantic fields must match, as must recorded prompts, few-shot example IDs and generation budgets. Case and per-mode coverage must be exact. Different budgets, tiers or source versions are rejected; there is no intersection-only fallback.
* `result_protocol` in report coverage is the evaluator's token-independent protocol, not the scheduler's model/tokenizer/cache identity. Current population evaluator protocols do not include tokenizer identity. Different tokenizer fingerprints are therefore allowed without weakening task/protocol matching.
* Pairwise after-minus-before accuracy intervals call the existing `statistics.paired_checkpoint_ci`, with its family-cluster percentile bootstrap. Every pair of distinct labels is reported separately for every populated mode/domain. Intervals describe this bank, not a representative reasoning population. One-family intervals can be degenerate. No self-pair or cross-domain pairing is made.

## Cross-tokenizer interpretation

Primary outcomes are free-answer verification accuracy (B/D/E/F) and **semantic candidate rank** within the same task's candidates (A uses the existing mean-logprob rank; C uses sum-logprob rank). Accuracy and mean candidate rank appear overall, by category and by designed difficulty. Designed difficulty is not empirical calibration. Rank avoids equating native token IDs/ranks, but candidate ranking can still depend on the evaluator's length normalization. No new ranking/scoring policy replaces the existing raw score.

For every available A case the JSON retains the canonical reference text (`' ' + choices[correct_choice]`), its UTF-8 byte count, native-tokenized reference sequence NLL `-sum_logprob`, and `NLL / reference_utf8_bytes`. The leading separator space is included because the evaluator scores it. The entire original native score remains beside these values, including tokenization boundary policy, token IDs, mean logprob and any top-token diagnostics. Aliases and all other candidate details remain available through `inspect` and selected examples.

These are **recorded native-tokenized continuations**, not retokenization by a common tokenizer. Separate-boundary fallback remains labeled; byte normalization does not make likelihood tokenizer-invariant. Token mean logprob, first-token probability and vocabulary token ranks are diagnostics, not a cross-tokenizer leaderboard. Generated-prefix rescoring is not a canonical-reference NLL or proof of decode parity.

## Metadata and interpretation

Optional repeated `--manifest LABEL=PATH` accepts existing `hf_model.json`, a base-HF inventory (`models`, matched by exact checkpoint commit), native `acceptance.json`, or an explicit metadata object. HF local paths / manifest commits and native acceptance checkpoint paths must match the envelope. Supplied metadata is retained verbatim for audit. Useful explicit fields are `parameter_count` and `training_exposure: {actual_tokens, confidence, source}`; HF `parameters_actual_loaded` and `manifest_entry.training_exposure` are consumed directly.

Without metadata, parameter count is unknown. Envelope exposure is used only when provenance is `measured`; explicit manifest exposure retains its confidence/source. An unknown HF adapter exposure with a scheduler placeholder zero stays unknown, not a measured zero. Optimizer step is never converted into exposure. Metadata omission does not silently turn a model label into an architectural identity.

Parameter count and training exposure are **distinct reported axes**, not controlled variables. Comparisons are uncontrolled observational descriptions: architecture, data quality/mixture, tokenization, compute, contamination and other training differences remain confounded even when token exposure matches. Do not claim causal parameter scaling or exposure effects. No regression or causal estimate is fitted.

## Outputs and escaping

`--output-dir` contains:

* `comparison.json`: inventory, exact coverage/protocols, all aggregate rows, paired intervals, selected actual examples and canonical-reference diagnostics for every A case. Unknown numeric metadata is JSON null.
* `comparison.csv`: overall/category/difficulty rows, with unknown metadata marked `unknown`. Formula-leading string cells are apostrophe-prefixed for spreadsheet safety.
* `comparison.html`: escaped inventory, tables, paired intervals, actual examples and coverage/protocol audit. No model output or metadata is inserted as executable HTML.

An overall tab-separated table is also printed to stdout. Reports contain actual prompts/generations and local paths; review before sharing externally. No network access or GPU work is performed.

## Current actual ModelB acceptance: immutable v3

The current scientific acceptance is `benchmarks/results/reasoning_v2_validation/acceptance_fast_v3/HANDOFF_V3.md`. It supersedes the v2-bank acceptance below. **Tasks and prompts changed: do not pair v2 with v3 or interpret their scores as a matched checkpoint delta.** The current report contains only the two v3 domain events for one checkpoint; no external model or paired comparison is invented.

Parent handoff links:

* [Current v3 HTML report](../benchmarks/results/reasoning_v2_comparison/acceptance_fast_v3/comparison.html)
* [Current v3 JSON evidence](../benchmarks/results/reasoning_v2_comparison/acceptance_fast_v3/comparison.json)
* [Current v3 CSV table](../benchmarks/results/reasoning_v2_comparison/acceptance_fast_v3/comparison.csv)
* [Immutable v3 acceptance handoff](../benchmarks/results/reasoning_v2_validation/acceptance_fast_v3/HANDOFF_V3.md)

Exact current HTML path: `benchmarks/results/reasoning_v2_comparison/acceptance_fast_v3/comparison.html`.

Inventory: checkpoint `0225276eae3453b2`, step **24,250**, **348,261,376** measured parameters, **51,819,217,718** measured supervised tokens. Math fast covers **140** cases, logic fast **160**; modes ABCDF, F **8/domain**, no E. Context is **2048**. **Ordinary B/D budgets are math 64 and logic 32; F is 128 in both domains.** A universal B/D budget of 32 does not describe current v3.

| Domain | A candidate | B free completion | C MCQ | D free question | F answer with explanation |
|---|---:|---:|---:|---:|---:|
| Math | 34/140 = 0.242857 | 3/140 = 0.021429 | 38/140 = 0.271429 | 5/140 = 0.035714 | 0/8 = 0.000000 |
| Logic | 35/160 = 0.218750 | 1/160 = 0.006250 | 55/160 = 0.343750 | 0/160 = 0.000000 | 0/8 = 0.000000 |

F measures final-answer verification, not proof correctness. All **616** actual generations exhausted their configured budgets; there is no EOS-stop claim. Across B/D/F, **9** answers were verified correct and **607** failed verification, with incorrect/truncated/unparseable statuses retained rather than reclassified.

The report was generated with the existing frozen CLI directly from the v3 ZIP, without extraction, GPU work, source changes, or test reruns. Verified **10/10** overall mode/domain accuracy values exactly against v3 `actual_results.json`, and **30/30** selected examples against their complete ZIP case evidence. The ID-sorted generation examples contain **6 incorrect and 12 unparseable** outputs, no correct examples; they are actual failures, not representative samples or fabricated successes. Correct answers remain accounted for in the complete case records and aggregates. The ZIP SHA256 matches the handoff: `a91c34424103d5bd6578e759060e35d4b114952d6976c6c7f9873da2dc9e0cf9`. `compare.py` was hash-verified unchanged during report generation.

Reproduce the current standalone report with the existing CLI:

```sh
.venv/bin/python -m benchmarks.reasoning_v2.compare compare \
  --result benchmarks/results/reasoning_v2_validation/acceptance_fast_v3/fast_acceptance.zip::step_00024250_checkpoint_0225276eae3453b2_suite_24fd4a28dc69/math_reasoning_v2_fast/result.json --label ModelB-step24250 \
  --result benchmarks/results/reasoning_v2_validation/acceptance_fast_v3/fast_acceptance.zip::step_00024250_checkpoint_0225276eae3453b2_suite_24fd4a28dc69/logic_reasoning_v2_fast/result.json --label ModelB-step24250 \
  --manifest ModelB-step24250=benchmarks/results/reasoning_v2_validation/acceptance_fast_v3/acceptance.json \
  --output-dir benchmarks/results/reasoning_v2_comparison/acceptance_fast_v3
```

## Superseded actual ModelB v2 acceptance — preserved historical evidence

This earlier v2 report and its inputs remain intact. It is not the current v3 result and must not be paired with v3. [Preserved v2 HTML report](../benchmarks/results/reasoning_v2_comparison/acceptance_fast_20261201_2120/comparison.html).

Inspected source: `benchmarks/results/reasoning_v2_validation/acceptance_fast_20261201_2120/{actual_results.json,acceptance.json,fast_acceptance.zip}`. The loose `events/` directory is empty; the ZIP retains complete scheduler envelopes and case evidence. There is **one actual checkpoint**, not an external comparison:

* checkpoint ID `0225276eae3453b2`, step **24,250**;
* **348,261,376** parameters (acceptance measurement);
* **51,819,217,718** supervised tokens (scheduler provenance: measured);
* math fast: **140** cases; logic fast: **160** cases;
* modes A/B/C/D plus **8 F cases per domain**, no E;
* historical v2 context **2048**, B/D budget **32** in both archived domain events, F budget **128**. These are the old recorded settings, not current v3's math **64** / logic **32** B/D budgets.

Recorded aggregate accuracies:

| Domain | A candidate | B free completion | C MCQ | D free question | F answer with explanation |
|---|---:|---:|---:|---:|---:|
| Math | 0.221429 | 0.050000 | 0.278571 | 0.050000 | 0.000000 |
| Logic | 0.112500 | 0.000000 | 0.381250 | 0.000000 | 0.125000 |

F is answer verification on a sparse subset, not proof correctness or directly comparable full-domain coverage. No earlier-checkpoint acceptance run or external HF measurement is invented.

Reproduce the single-checkpoint, two-domain report (no extraction):

```sh
python -m benchmarks.reasoning_v2.compare compare \
  --result benchmarks/results/reasoning_v2_validation/acceptance_fast_20261201_2120/fast_acceptance.zip::step_00024250_checkpoint_0225276eae3453b2_suite_0b4b8ccc22d9/math_reasoning_v2_fast/result.json --label ModelB-step24250 \
  --result benchmarks/results/reasoning_v2_validation/acceptance_fast_20261201_2120/fast_acceptance.zip::step_00024250_checkpoint_0225276eae3453b2_suite_0b4b8ccc22d9/logic_reasoning_v2_fast/result.json --label ModelB-step24250 \
  --manifest ModelB-step24250=benchmarks/results/reasoning_v2_validation/acceptance_fast_20261201_2120/acceptance.json \
  --output-dir benchmarks/results/reasoning_v2_comparison/acceptance_fast_20261201_2120
```

## Focused validation

```sh
.venv/bin/python -m pytest -q tests/test_reasoning_v2_comparison.py
```

Tests cover deterministic reuse of the existing paired bootstrap, cross-tokenizer pairing, mismatch rejection, incomplete results without fabricated outcomes, unknown exposure, metadata identity, UTF-8 reference normalization, escaped HTML/CSV, ZIP/inspect CLI and single-checkpoint domain inventory.
