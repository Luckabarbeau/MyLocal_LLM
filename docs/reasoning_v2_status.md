# Reasoning V2 implementation status — 2026-12-01

## Release decision

**Substantial implementation and actual Model B fast-tier validation completed; the full original P0/P1/P2 mandate is NOT complete and production activation is NOT approved.** The active foundation configuration was deliberately not changed. External packaging identity, model-store write access, dependencies, broader scientific coverage, and remaining evaluation/integration gates are unresolved.

The supplied extracted groundwork was integrated after exact compatibility-hash matches and `git apply --check`. Original pilot banks remain reproducible. Superseded population-v2 measurements are retained, never relabelled as v3 measurements.

## Verified current population

| Property | Mathematics | Logic |
|---|---:|---:|
| Full cases | 1,300 | 1,500 |
| Standard cases | 460 | 540 |
| Fast cases | 140 | 160 |
| Separate unseen-template cases | 132 | 144 |
| Full template identities | 55 | 60 |
| Nominal full family identities | 335 | 390 |
| Exact-formal connected dependency clusters | 55 | 61 |
| Recorded paraphrase pairs | 650 | 750 |
| Recorded single-formal-field links | 616 | 678 |

Counts match the requested category allocations. Version 3 tiers are nested and have exactly balanced answer positions: Fast 35/40 per position, Standard 115/135, Full 325/375. Fast covers all categories/templates and all six design-labelled difficulty levels; it includes 15 inconsistent-premise logic cases. Natural-completion and question-answer prompts are distinct. Full distributions and methodological limitations are in `reasoning_v2_release_audit.md` and machine-readable `benchmarks/results/reasoning_v2_validation/release_audit.json`.

Nominal families are **not independent samples**. Exact formal duplicates connect families; additional cluster CIs report sensitivity alongside required family CIs. These bank-local clusters do not certify semantic independence. Robustness coverage remains mainly response-instruction paraphrases, not the full requested renaming/reordering/cross-domain suite.

## Implementation and validation matrix

| Original priority / capability | Implemented evidence | Remaining boundary |
|---|---|---|
| P0 groundwork and legacy preservation | Exact pilot reproduction and regressions | Full live-training continuation not exercised |
| P0 2,800-case population and frozen tiers | Counts, formal oracles, candidates, hashes, balanced tiers tested | Difficulty designed, not calibrated; formal/template diversity remains limited |
| P0 recognition and actual generation A–D | All 300 Fast cases on trained BF16 Model B | Standard/Full not executed |
| P0 assumptions, partial orders, contradictions, uncertainty | Bounded exact verification, answerability metadata/tests | Broad conditional systems/solution sets/domains are not fully implemented |
| P0 Model B native GPU path | 18 bounded parity comparisons; 616 native calls in v3 acceptance | Not all checkpoints/long-context/EOS paths |
| P0 scheduler and archive safety | Retry identities, due inventory, receipts, omissions, actual local ZIP | External production packager not identified; active config not enabled |
| P1 token diagnostics | Candidate total/mean scores, reference ranks/probabilities, emitted-ID rescoring | Rescoring is not native-kernel probability measurement |
| P1 ladders | Separate 192-case independent/cumulative API and actual tiny CPU generation | No trained-model ladder run; not scheduled with main tiers |
| P1 generalization/statistics | Holdout templates, limited variants, family and dependency-cluster CIs, paired API | Full requested robustness transformations and broad independent families incomplete |
| P1 math/logical categories | All requested category counts; independent finite/exact oracles | Limited operations per category; not unrestricted mathematical competence |
| P1 historical comparisons | Actual weight inventory and existing checkpoint runner | No earlier checkpoint evaluated |
| P1 external comparisons | Verified Hub identifiers/revisions; registry/download/offline adapter code; tests | No base weights downloaded; Transformers unavailable; sibling writes refused |
| P2 few-shot E | Disjoint family/template demos; actual tiny CPU generation | No trained Model B E run; Standard/Full pending |
| P2 explanation F | Actual free generation; bounded final/intermediate checks; explicit unverified output | Arbitrary prose, proof completeness and broad derivations not certified |
| P2 formulation/numerical/causal tasks | Cases, exact checks, coverage tests | Breadth limited; no tool-use training added |
| P2 reports/failure analysis | Per-case artifacts, HTML/CSV/JSON, offline comparison and inspection | No external or historical result tables to populate |
| Cross-tier reuse and resume | Whole-event compatible reuse; failed identities retained | No per-case atomic resume or overlapping-tier case-result reuse |

## Actual trained Model B result (population v3)

Checkpoint source: `checkpoints/model_b_65k_supervised_token_mix`; evaluation used a separate immutable snapshot under `benchmarks/results/reasoning_v2_validation/checkpoint_step24250`. Step **24,250**, **348,261,376 parameters**, metadata **51,819,217,718 measured supervised tokens**.

| Mode | Math | Logic |
|---|---:|---:|
| A natural candidate, mean-token likelihood | 34/140 (24.29%) | 35/160 (21.88%) |
| B natural free generation | 3/140 (2.14%) | 1/160 (0.63%) |
| C explicit MCQ label, total likelihood | 38/140 (27.14%) | 55/160 (34.38%) |
| D question-answer free generation | 5/140 (3.57%) | 0/160 (0%) |
| F answer with free explanation | 0/8 | 0/8 |

**All 616 generation calls exhausted their budgets** (math 64, logic 32, explanation 128; context 2048). Unparseable, incorrect and truncated answers remain failures. Complete first-line answers may be graded while later output reaches the budget; full raw output and termination flags remain inspectable. F correctness is not proof validity. These results do not support a causal architectural diagnosis.

Actual v3 HTML report: `benchmarks/results/reasoning_v2_comparison/acceptance_fast_v3/comparison.html`; adjacent CSV/JSON include category/difficulty results, reference diagnostics, and actual prediction examples. `compare inspect` exposes complete recorded cases rather than reconstructing predictions.

### Bias diagnostics

With the actual Model B tokenizer, shortest-token accuracy is **25.71% math Fast / 27.38% math Full**, **42.50% logic Fast / 49.53% logic Full**. Character-shortest math decreased from the flawed initial 93.77% to 30.71% Fast / 27.31% Full after canonical candidate construction and balanced tier selection. Logic token-length bias remains significant.

A trained-model candidate-only control evaluated **23 tasks, one per category**, not the full bank. Total likelihood selected among shortest candidates on 23/23, and selected logic total-likelihood predictions matched the corresponding normal prompts on 12/12. This is bounded bias evidence, not a full-bank premise-use conclusion. Both normalizations remain reported.

### Runtime and resources

V3 Fast: **291.354 s total**, **282.570 s scheduler**, math **114.713 s**, logic **165.578 s**. Sampled GPU device peak **3,046,375,424 bytes**; CuPy reserved **2,786,091,008 bytes**; CPU process-tree RSS **3,285,532,672 bytes**. These are sampled peaks, not exact allocator high-water marks. Standard/Full runtimes, isolated verification/scoring throughput, and comparable external-model measurements are **not measured**.

Earlier native parity: maximum absolute logit difference 0.125 under declared atol 0.25/rtol 0.03; 18 comparisons passed and argmaxes matched. This bounded check is not complete-vocabulary-rank or all-prefix equivalence.

## Archive evidence and production state

Actual v3 artifact ZIP:
`benchmarks/results/reasoning_v2_validation/acceptance_fast_v3/fast_acceptance.zip`

- Size: **3,970,408 bytes**.
- SHA-256: `a91c34424103d5bd6578e759060e35d4b114952d6976c6c7f9873da2dc9e0cf9`.
- Independent two-event inventory written before evaluation; 16 required artifact hashes validated.
- Separate missing-artifact and missing-event ZIPs rejected; originals untouched.
- 616/616 observed native generation reports, no reported fallback.
- Snapshot/config/source guards unchanged; gradient values and original gradient objects preserved.

This validates the **local scheduler and local archive API**, not the unidentified historical production ZIP writer. The standalone Fast run does not schedule natural-context evaluations and therefore contains no natural V2 result.

Repository launch scripts select `benchmarks/configs/foundation_capabilities_0097_progressive.json`; it remains unchanged and does not enable reasoning V2. Natural standard/full V2 remain enabled at **500M** tokens, with **54×1,024=55,296** and **90×2,048=184,320** scored targets per context. Scheduler loads configuration at startup; do not assume a running trainer reloads edits. No trainer restart/reload was attempted.

Standalone reasoning intervals are **500M / 2B / 5B**; Fast ABCDF with F8/domain, Standard ABCDEF with E32/F32, Full ABCDEF all cases. Production activation, natural+reasoning combined archive acceptance, and live optimizer continuation remain release gates.

## External models and historical weights

No base weights were downloaded and no external model was evaluated. `../pretrained_models/SmolLM2-360M-Instruct-F16.gguf` is not a base model and was not reused. Both parent and delegate attempts to create the designated sibling subdirectory were refused by the file tool; no alternate write mechanism bypassed the refusal.

`models.py` provides pinned metadata resolution, resumable single-format downloading, manifest integrity checks and offline local loading. Exact observed model IDs/commits/licenses and Pythia 10/25/50/100B milestones are documented in `reasoning_v2_models.md`. The priority Pythia-410M ref is step24000 (50,331,648,000 tokens), commit `b67e8cedf0725aa349effead8805838db9266721`. Metadata research is not a successful download/load.

Historical inventory has 82 immediate checkpoint entries, 63 with candidate model-weight files; inventory file-size classification can also encounter optimizer arrays and must not be mistaken for verified model parameter bytes. No historical weight was evaluated. The pre-64K step23250 checkpoint has not been verified loadable in this work.

## Tests actually executed

Initial integrated baseline: **35 passed**. Final combined suite: **289 passed, 2 skipped in 119.22 s**. Skips cover optional real HF/native GPU pytest paths; real GPU validation was separately executed through the CLIs.

The first attempted final command included nonexistent `tests/test_natural_long_context_0097.py` and exited 4 before collecting tests. The corrected command below passed; no production code was changed to address that command error.

```sh
MINI_LLM_BACKEND=numpy \
PYTHONPATH=.venv-0089b-torch/lib/python3.12/site-packages \
.venv/bin/python -m pytest -q \
  tests/test_reasoning_v2_pilot.py tests/test_reasoning_v2_population.py \
  tests/test_reasoning_v2_evaluation.py tests/test_reasoning_v2_answers.py \
  tests/test_reasoning_v2_production.py tests/test_reasoning_v2_models.py \
  tests/test_reasoning_v2_ladders.py tests/test_reasoning_v2_native.py \
  tests/test_reasoning_v2_comparison.py tests/test_capability_benchmarks_0093.py \
  tests/test_progressive_benchmarks_0097.py tests/test_generation_benchmark.py \
  tests/test_live_benchmark_0092.py tests/test_natural_long_context.py \
  tests/test_natural_long_context_report.py tests/test_natural_long_context_v2.py
```

Both frozen-bank checks and `git diff --check` passed. Existing training processes were not killed or altered; GPU 1 was rechecked idle before each run and returned idle afterward. No commits or branches were created.

## Reproduction

Run from the repository root. Never evaluate a checkpoint while it is being written. GPU commands require a fresh occupancy check and new output directories. The commands for external models are **blocked/not executed** until workspace access, network and dependencies are available.

```sh
# Reproduce/verify expanded banks (do not regenerate during scheduled evaluation).
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.population
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.population --check
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.bank --check
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.ladders bank --check

# CPU tokenizer/shortcut audit, no weights loaded.
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.v3_diagnostics audit \
  --seconds 120 --output benchmarks/results/reasoning_v2_validation/audit_REPRO

# Short trained native smoke (not Fast coverage).
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python \
  -m benchmarks.reasoning_v2.native_validation smoke --allow-gpu --seconds 110 \
  --output benchmarks/results/reasoning_v2_validation/smoke_REPRO

# Actual configured Fast, scheduler artifacts, local ZIP and omission probes.
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python \
  -m benchmarks.reasoning_v2.acceptance --allow-gpu --seconds 1200 \
  --suite benchmarks/configs/reasoning_v2_fast.json \
  --output benchmarks/results/reasoning_v2_validation/acceptance_REPRO

# Standard / Full / historical runner: immutable snapshot, no model writes.
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python \
  -m benchmarks.run_checkpoint_suite \
  --checkpoint benchmarks/results/reasoning_v2_validation/checkpoint_step24250 \
  --suite benchmarks/configs/reasoning_v2_standard.json --runtime-profile consumer-gpu \
  --output-root benchmarks/results/reasoning_v2_standard_REPRO
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python \
  -m benchmarks.run_checkpoint_suite \
  --checkpoint benchmarks/results/reasoning_v2_validation/checkpoint_step24250 \
  --suite benchmarks/configs/reasoning_v2_full.json --runtime-profile consumer-gpu \
  --output-root benchmarks/results/reasoning_v2_full_REPRO
# For retrospective comparisons repeat --checkpoint with independently verified
# immutable directories; use their metadata, not a fabricated token override.

# Blocked external acquisition: pins + manifest, then priority resumed download.
.venv/bin/python -m benchmarks.reasoning_v2.models resolve --model pythia-410m --timeout 10
.venv/bin/python -m benchmarks.reasoning_v2.models download \
  --model pythia-410m-step24000 --max-gb 2
.venv/bin/python -m benchmarks.reasoning_v2.models resolve \
  --model pythia-160m --model smollm2-135m --model smollm2-360m --model qwen2.5-0.5b
.venv/bin/python -m benchmarks.reasoning_v2.models verify \
  --manifest ../pretrained_models/reasoning_v2/manifest.json
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.models run \
  --manifest ../pretrained_models/reasoning_v2/manifest.json \
  --model pythia-410m-step24000 --device cpu \
  --suite benchmarks/configs/reasoning_v2_fast.json \
  --output-root benchmarks/results/hf_pythia410_50B_fast_REPRO
```

Exact v3 ZIP member names and commands for comparison/case inspection are in `reasoning_v2_comparison.md`. Archive construction/independent-inventory validation APIs are in `reasoning_v2_production.md`; an actual external production verification command cannot be supplied until its caller and due inventory are identified.

## Changed and new implementation files

Modified existing: `benchmarks/live_suite.py`, `benchmarks/live_report.py`, `benchmarks/compare_foundation_hf.py`, `pyproject.toml`.

Added under `benchmarks/reasoning_v2/`: `__init__.py`, `bank.py`, `verify.py`, `evaluate.py`, `population.py`, `formal.py`, `answer_verification.py`, `explanations.py`, `statistics.py`, `ladders.py`, `controls.py`, `models.py`, `archive.py`, `compare.py`, `native_validation.py`, `acceptance.py`, `v3_diagnostics.py`.

Added frozen task files: `benchmarks/tasks/{math,logic}_reasoning_v2_{pilot,full,unseen}.json`. Added configs: `benchmarks/configs/reasoning_v2_{pilot,fast,standard,full}.json`. Added tests: `tests/test_reasoning_v2_{pilot,population,evaluation,answers,production,models,ladders,native,comparison}.py`.

Added documentation: this status report and `docs/reasoning_v2_{production,models,ladders,comparison,release_audit}.md`. Local measured artifacts are under `benchmarks/results/reasoning_v2_validation/` and `benchmarks/results/reasoning_v2_comparison/`; these may be ignored by Git and require deliberate retention.

## Operator input needed next

1. Add `/home/lucka/Documents/my_local_LLM/pretrained_models` as an allowed writable workspace location. The current file tool refuses creation there.
2. Provide the exact production benchmark ZIP creation command/tool/service, retention/filter rules, and a representative immutable ZIP with its independently retained due-event inventory. If ZIPs are made manually in File Roller, state that explicitly.
3. Provide a working Transformers installation/network route in the project environment (or permission to use a compatible existing environment with Transformers). Current mocked tests do not replace real HF loading.

After those inputs: acquire pinned base checkpoints, validate real adapters, run matched external/historical and Standard/Full/E/ladder evaluations, broaden remaining robustness/proof coverage, resolve residual candidate bias, then approve and test the real production configuration/archive path. Do not interpret this handoff as completion of those gates.
