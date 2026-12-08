# Reasoning V2 release audit — current population V3, 2026-12-01

## Decision and scope

**Not a release approval, production activation, or declaration of completed requirements.** Local Fast execution and local artifact packaging are demonstrated; scientific independence, broader validation, live-trainer acceptance, and external production packaging remain partial or blocked. This audit updates only this document and `benchmarks/results/reasoning_v2_validation/release_audit.json`.

Read-only inspection and standard-library calculations only: no tests rerun, GPU/model load, training, downloads, extraction, source/config changes, or external directory access. Existing modified/untracked work was preserved. Ignored local natural-V2 data was readable through the terminal even though the editor directory tool reported its directory missing; the manifest counts below were calculated from the actual file, not inferred from that tool error. One optional search command failed because `rg` is unavailable; a bounded Python source search supplied the needed evidence instead.

The user's original P0/P1/P2 priorities are not redefined or remapped here. The inventory below is **capability status**, not a replacement requirements hierarchy. **Implemented** means a bounded mechanism exists with cited evidence, **partial** means only part of its intended claim is supported, and **blocked** means required evidence or external access is unavailable.

Current authority: `benchmarks/results/reasoning_v2_validation/acceptance_fast_v3/HANDOFF_V3.md`, its machine artifacts, and current `population_version=3` banks. V3 supersedes the V2-bank acceptance scientifically; retained V2 findings below are history, not current defects. No V2→V3 score-change claim is made because the banks/prompts/tier selections changed.

## Capability inventory (not a P0/P1/P2 remapping)

| Capability / gate | Current status | Evidence and remaining boundary |
|---|---|---|
| Frozen V3 banks and nested balanced tiers | Implemented, bounded | 1,300 math / 1,500 logic; exact four-position balance in every tier, six difficulty levels and answerability coverage. Not independent trials. |
| Distinct B completion / D open prompts | Implemented | Distinct on all 2,800 current cases and all 300 actual Fast cases; already specified and fixed, no further owner decision needed. |
| Dependency-aware statistics | Implemented, bounded | Full bank 55 math / 61 logic connected clusters; additional dependency-cluster CIs alongside retained family CIs. Exact-formal bank-local sensitivity, not semantic independence certification. |
| Trained native Fast execution | Implemented, bounded | V3 step-24250 run: 140 math + 160 logic, ABCDF/F8, 616/616 native calls, no fallback. Not Standard/Full/E/unseen or live-training continuation. |
| Candidate-only trained-model control | Implemented, bounded | Actual 23 tasks (11 math + 12 logic), normal-prompt pairing from same V3 acceptance; no generation, not a full-bank premise-ablation study. |
| Conservative answer verification | Implemented, bounded | Exact bounded arithmetic/finite-world checks with isolated answer extraction. High unparseable rates remain genuine outcomes, not runtime defects. |
| Explanation certification | Partial | F final-answer verification and limited intermediate checks; no arbitrary proof/prose certification. |
| Robustness / counterfactual interpretation | Partial | Instruction-preface variants only; changed and unchanged answers recorded. Tier pairing requires both IDs and has sparse counterfactual coverage. |
| Scheduler retry identity and local archive | Implemented, bounded | Due-inventory/receipt guards and actual two-event ZIP evidence. Single-writer, no automatic recovery of lost original live weights. |
| Live optimizer continuation | Partial | Checkpoint gradient values/objects and snapshot preserved; no actual before/after optimizer continuation gate demonstrated by this acceptance. |
| Broader tiers, E, unseen, ladders and historical comparisons | Partial | APIs/configs/CPU coverage available, current real acceptance Fast only. Separate 192-case ladders have four recipe families. |
| External-model comparison/reporting | Partial / blocked acquisition | Offline comparison consumer and adapters exist; permitted external store, Transformers environment, actual base weights and comparisons remain incomplete. |
| Natural V2 preservation | Implemented, bounded | 54×1,024=55,296 and 90×2,048=184,320 targets/context; foundation entries enabled at 500M. No combined reasoning+natural archive acceptance. |
| Foundation production activation | Not approved | Reasoning absent from foundation; standalone reasoning is not an automatic additive overlay. Running-process activation not established. |
| External production ZIP integration | Blocked on information | Need actual packager command, immutable ZIP, filter/retention rules and independently retained due inventory. Local writer is not that external caller. |
| Operational cost/provenance | Partial | V3 source/task guard stable; end-to-end costs measured, isolated parameter/gradient hash cost unmeasured. |

## Current V3 population calculations

Computed from current full JSON banks and their frozen `tier_ids`. Formal digest means SHA-256 of sorted compact JSON for `formal`, without semantic canonicalization. Dependency clusters connect nominal families sharing exact formal objects; they are not a count of distinct formal digests.

| Domain / tier | Cases | Family IDs | Unique formal digests | Dependency clusters | Correct positions A/B/C/D | Distinct B/D prompts |
|---|---:|---:|---:|---:|---|---:|
| Math Fast | 140 | 83 | 81 | 55 | 35/35/35/35 | 140 |
| Math Standard | 460 | 195 | 201 | 55 | 115/115/115/115 | 460 |
| Math Full | 1,300 | 335 | 370 | 55 | 325/325/325/325 | 1,300 |
| Logic Fast | 160 | 93 | 73 | 51 | 40/40/40/40 | 160 |
| Logic Standard | 540 | 247 | 135 | 59 | 135/135/135/135 | 540 |
| Logic Full | 1,500 | 390 | 170 | 61 | 375/375/375/375 | 1,500 |

V3 has **exact position balance in every tier** and distinct completion/open cues. Full retains 725 nominal families and 540 distinct formal objects, now with **116 bank-local dependency clusters (55 math / 61 logic)**. The additional `dependency_cluster_ci` uses `percentile_dependency_cluster`, `sampling_unit=dependency_cluster_id`; legacy family CIs remain available. Paired checkpoint statistics support explicit dependency-cluster sampling and reject mismatched mappings. This addresses the previously missing cross-family exact-duplicate sensitivity. It does not remove semantic/isomorphic or cross-bank dependence, nor establish broad population generalization.

Actual Fast A dependency-cluster 95% CIs (1,000 draws, seed 42): math estimate 0.242857, interval **[0.141844, 0.355097]**, 55 clusters / 83 families; logic estimate 0.218750, interval **[0.143728, 0.292820]**, 51 clusters / 93 families. These are bank-conditional sensitivity intervals, not independent replication certificates.

### Categories, difficulty and answerability

Full category totals are unchanged: math arithmetic 50; algebra 200; symbolic/proportionality/validity each 150; functions/calculus/linear/probability/formulation/numerical each 100. Logic comparative/transitive/partial/deduction/contradiction/insufficient each 150; spatial/temporal/negation/state/constraint/causal each 100. Five population templates/category, structural t5 holdout; designed difficulty remains **not empirically calibrated**.

All current tiers contain all six levels. Counts by level 1–6:
- Math Fast **26,27,27,27,17,16**; Standard **90,90,90,91,50,49**; Full **260,260,260,260,146,114**.
- Logic Fast **31,31,31,31,18,18**; Standard **108,108,108,108,54,54**; Full **300,300,300,300,168,132**.

| Domain / tier | Answerability counts |
|---|---|
| Math Fast | answerable 126; no_solution 5; infinite_solutions/unique_solution/multiple_solutions each 3 |
| Math Standard | answerable 416; no_solution 18; infinite_solutions 8; unique_solution/multiple_solutions each 9 |
| Math Full | answerable 1,150; no_solution 60; each other solution class 30 |
| Logic Fast | answerable **109**, undetermined **36**, inconsistent **15** |
| Logic Standard | answerable 379; undetermined 116; inconsistent 45 |
| Logic Full | answerable 1,152; undetermined 268; inconsistent 80 |

`answerable` includes multiple inference classes, not just “yes”. V3 Fast now actually evaluates inconsistent-premise cases and difficulty six; their previously absent coverage is fixed.

### Remaining robustness/counterfactual scope

Robustness remains the instruction preface, not entity renaming or general linguistic invariance. Full has 650 math / 750 logic robustness pairs and unchanged counterfactual totals: math **616 (550 answer-changing / 66 unchanged)**, logic **678 (604 / 74)**. Current Fast observed pairs: robustness math 55 / logic 60; counterfactual math **2 (2 / 0)**, logic **7 (5 / 2)**. Standard counterfactuals: math **81 (69 / 12)**, logic **82 (64 / 18)**. V3 stratified subsets may omit partners; report only pairs with both IDs present. These are genuine remaining coverage limits, not a demand to redo resolved tier-position or prompt fixes.

## Current V3 static and actual-model controls

Primary evidence: `benchmarks/results/reasoning_v2_validation/audit_modelb_v3_fastfull/` and `candidate_only_modelb_v3_23/`, referenced by `acceptance_fast_v3/HANDOFF_V3.md`. The audit directory was readable through the terminal despite the editor listing it as empty. CPU audits separately cover Fast and Full, not a projection of V2 results. Uniform four-choice expected chance is **25%**; observed seeded random accuracy is distinct. Exact position balance makes first/last-candidate accuracy 25% in each tier but does **not** remove token-length effects.

| V3 population | Shortest real tokens (first-index tie break) | Shortest characters | Mean correct/distractor tokens | Unique-shortest fraction |
|---|---:|---:|---|---:|
| Math Fast | 25.71% | 30.71% | 3.043 / 3.229 | 16.43% |
| Math Full | 27.38% | 27.31% | 3.132 / 3.265 | 23.23% |
| Logic Fast | **42.50%** | 30.63% | 1.544 / 1.719 | 2.50% |
| Logic Full | **49.53%** | 30.60% | 1.411 / 1.754 | 0.67% |

Most logic shortest lengths tie; correct answer is among shortest in 68.13% Fast / 76.80% Full. These rates are not a unique-shortest oracle. All completion boundaries joined-prefix stable: math 560/5,200 and logic 640/6,000 Fast/Full. CPU audit elapsed 4.768 s; source/snapshot guards passed.

**Actual candidate-only probe completed:** 23 deterministic Fast IDs, one/category (11 math + 12 logic), selection persisted before model scoring, `evaluate_controls(... controls=('candidate_only',), generation=False)`, prompt `Answer:`. Normal scores are paired from the SAME IDs in actual V3 acceptance. Stateless CuPy scoring is not native CUDA-graph generation evidence. Completed in 8.872 s; source/snapshot/gradient guards passed.

| Domain / normalization | Normal correct | Candidate-only correct | Identical predictions |
|---|---:|---:|---:|
| Math n=11 / mean | 4/11 | 3/11 | 4/11 |
| Math n=11 / sum | 3/11 | 1/11 | 9/11 |
| Logic n=12 / mean | 3/12 | 3/12 | 10/12 |
| Logic n=12 / sum | 4/12 | 4/12 | 12/12 |

Candidate-only sum predictions choose among shortest-token candidates on **23/23**; mean on **2/23**. Unique shortest exists on 5/11 selected math and 1/12 logic cases. This is direct bounded evidence of normalization/length sensitivity and unchanged selected logic sum choices without premises—not proof that the model ignores premises across the bank. Broader actual premise-removal/shuffling coverage is not established; invalid word shuffles have no semantic correctness target.

## Current V3 native acceptance and source stability

Primary evidence: `benchmarks/results/reasoning_v2_validation/acceptance_fast_v3/{HANDOFF_V3.md,acceptance.json,independent_v3_checks.json,source_guard.json,required_events_before_run.json,execution_reports.jsonl,fast_acceptance.zip}`.

Actual step-24250 immutable Model B snapshot, 348,261,376 parameters / 302 arrays / 696,522,752 parameter bytes; measured metadata exposure 51,819,217,718 supervised tokens. Existing scheduler `run_selected`, context 2048, ABCDF, math ordinary budget 64 / logic 32 / F128 on 8/domain, no E. All frozen V3 Fast IDs independently checked; **616/616 actual generation calls native-verified with canonical require_fast and no fallback**.

| Mode | Math | Logic |
|---|---:|---:|
| A mean-logprob candidates | 34/140 (24.29%) | 35/160 (21.88%) |
| B completion free | 3/140 (2.14%) | 1/160 (0.625%) |
| C sum-logprob MCQ | 38/140 (27.14%) | 55/160 (34.375%) |
| D open free | 5/140 (3.57%) | 0/160 |
| F final answer | 0/8 | 0/8 |

All **616 generations exhausted budgets**; no EOS-stop coverage. Math B: correct 3 / incorrect 12 / truncated 1 / unparseable 124; D: 5 / 15 / 8 / 112; F: truncated 1 / unparseable 7. Logic B: correct 1 / incorrect 4 / unparseable 155; D: incorrect 1 / truncated 7 / unparseable 152; F unparseable 8. Distinct B/D prompts verified on all 300 actual cases. F is final-answer verification, not proof verification.

Measured total **291.354 s** (wrapper 291.683), scheduler **282.570 s**; math event **114.713 s**, logic **165.578 s**. Sampled peaks: GPU device **3,046,375,424 bytes**, CuPy reserved **2,786,091,008**, used **2,688,817,152**, CPU tree RSS **3,285,532,672**. 50 ms sampling / 5,681 samples, not exact allocator high-water marks. No deadline reached.

**No source/task drift during V3 acceptance:** source guard status `stable_completed`, changed paths empty; before/after hashes include banks, reasoning Python files, live scheduler/reporter and Fast config. Statistics hash `35a000271f645f6e28b011f779f8c0b4cdfbc909eb9bf8ff1123a477da9b546c`. All guarded current files also match the recorded after hashes on this audit's read-only check. Snapshot unchanged, gradient values preserved and original objects restored. No production activation or earlier-checkpoint evaluation. This is not a live optimizer-continuation acceptance.

Earlier bounded numerical parity remains historical evidence: 18 comparisons, max absolute logit error 0.125, atol 0.25 / rtol 0.03, short A→B→A cache-isolation requests. It does not establish all-task/long-context/EOS parity. V3 actual execution evidence must not be described as a fresh exhaustive numerical-parity run.

## Scheduling, training wiring, archives and cost

`train_model.py:2758–2766` installs `LiveBenchmarkScheduler` when `--benchmark-suite` is supplied (AR objective required). `mini_llm/train_extended.py:4507–4508` calls it synchronously before checkpoint-save handling. `scripts/resume_model_b_heterogeneous.sh` and `scripts/run_model_b_heterogeneous_trial.sh` select `foundation_capabilities_0097_progressive.json`. This is repository wiring evidence, not inspection of a running trainer.

Foundation has no Reasoning V2 entries. It retains legacy math/logic/ladders and **enabled** natural_standard_v2/full_v2 at **500,000,000 supervised tokens**. Standalone reasoning Fast/Standard/Full schedule math+logic at **500M / 2B / 5B** respectively; Fast ABCDF/F8, Standard ABCDEF/E32/F32, Full ABCDEF/all. They are not additive overlays automatically merged with foundation. Natural standalone V2 entries are disabled for opt-in explicit checkpoint selection; this differs from their enabled foundation entries.

`required_events_before_run.json` contains exactly **math_reasoning_v2_fast and logic_reasoning_v2_fast**. This is a manual `run_selected` inventory, not evidence of live `maybe_run` due-event persistence. The preserved actual ZIP's SHA-256 is `a91c34424103d5bd6578e759060e35d4b114952d6976c6c7f9873da2dc9e0cf9`, size **3,970,408 bytes** (current V3 archive). All 16 declared artifact hashes and the exact independent inventory match on read-only recheck. It has no natural V2 event, appropriately for this standalone suite. Missing artifact/event negative results are preserved. Natural archive tests use synthetic fixtures; do not claim actual combined production archival from them.

The earlier audit's bounded search of 99 script/workflow/root-entry files found the two foundation launch references and no ZIP writer. The documented broader audit found third-party Strata distribution/feed writers, not a demonstrated Model B benchmark packager. The local `archive.py` API is real; its external production caller remains unknown. Hashes establish internal byte consistency, not signatures or proof that a producer's self-reported inventory includes every due event. Validate against independently retained due inventory, including natural V2 when it is due.

**Concrete overhead path:** `_model_identity` copies every exposed parameter through `asnumpy`, contiguous conversion and `tobytes`/SHA-256. `_evaluate_one` repeats this per event; `maybe_run` also hashes at inventory creation and again before each event. Gradient guard fingerprints before/after and checks retained original buffers. For this model, each parameter traversal reads about **696.5 MB**; two scheduled events imply five parameter traversals from the visible call graph (one inventory + two per event), before gradient hashing. This is a static byte-work calculation, not measured transfer latency. The acceptance timings include real overhead but do not isolate hashing; V3 checkpoint-file hash timings (0.234/0.215 s) are disk snapshot timings, not GPU model-hash timings. A next authorized performance measurement should isolate each phase without weakening retry identity or gradient guards.

## Natural V2: actual manifest/config check

Read `data/natural_long_context_v2/manifest.json` and `benchmarks/natural_long_context.py` (`canonical_block_size=128`; Standard V2 8 blocks / Full V2 16). All 90 documents have 16 available target positions. Selected manifest tiers:

| Tier | Docs | Clusters | Targets/doc | Matched targets/context |
|---|---:|---:|---:|---:|
| standard_v2 | **54** | 54 | **1,024** | **55,296** |
| full_v2 | **90** | 89 | **2,048** | **184,320** |

The eight context points are 512 through 65,536. Counts are per context, not multiplied observations that become independent trials. Corpus hash `888c6b068346a440a7fca5d6b83289f270c21741c2af3fdf32eee1942c287d17`. All **90 contamination labels are unknown**, not verified/probable holdout. Prior documented Standard V2 step-23950 run is distinct evidence from latest Reasoning Fast acceptance; prior Full V2 is documented as unrun. No natural arrays or prior natural numerical result were recomputed here. Missing production-combined coverage is not evidence that natural V2 functionality is absent.

## Latest parent validation (not rerun by this audit)

Parent reports the exact corrected final command below passed: **289 passed, 2 skipped in 119.22 s**. Nine reasoning files + three legacy capability/progression/generation files + live scheduler + three natural files. This supersedes earlier 190/119/87/39/10-test records as the latest combined baseline; overlapping counts are not added.

```sh
MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q \
  tests/test_reasoning_v2_answers.py \
  tests/test_reasoning_v2_comparison.py \
  tests/test_reasoning_v2_evaluation.py \
  tests/test_reasoning_v2_ladders.py \
  tests/test_reasoning_v2_models.py \
  tests/test_reasoning_v2_native.py \
  tests/test_reasoning_v2_pilot.py \
  tests/test_reasoning_v2_population.py \
  tests/test_reasoning_v2_production.py \
  tests/test_capability_benchmarks_0093.py \
  tests/test_progressive_benchmarks_0097.py \
  tests/test_generation_benchmark.py \
  tests/test_live_benchmark_0092.py \
  tests/test_natural_long_context.py \
  tests/test_natural_long_context_report.py \
  tests/test_natural_long_context_v2.py
```

The first attempted command named nonexistent `tests/test_natural_long_context_0097.py`: **exit 4, no tests ran**. It was corrected to the three actual natural files above; the corrected run passed. The first invocation is not a failed implementation test or a remaining verification failure. Parent also reports pilot/population frozen checks and `git diff --check` passed. Provenance: parent-supplied final validation, not an independent rerun by this audit. V3 handoff separately records actual acceptance/diagnostics and source stability.

### Superseded V2 findings — history only

Original V2 acceptance remains under `acceptance_fast_20261201_2120/`; original static audit under `audit_20261201_2054/`. V2 had identical B/D on 2,800 population cases and all 300 Fast generated-ID pairs, Fast correct positions math 55/55/30/0 and logic 60/60/40/0, no Fast level six or inconsistent-premise cases, and logic shortest-token rates 79.375% Fast / 51.133% Full. These are **not current V3 findings**. V3 distinct prompts, balanced tiers, six-level and inconsistent coverage, dependency-cluster CIs and actual 23-task candidate-only run supersede the associated missing-capability findings.

V2 acceptance scores A/B/C/D/F: math 31/140, 7/140, 39/140, 7/140, 0/8; logic 18/160, 0/160, 61/160, 0/160, 1/8. V2 total 270.657 s; ZIP 2,532,830 bytes, SHA256 `a1ba28658ca549be69bb05ec34d781ba5d33b5fee0012c95fad22a6f4461d238`. Preserve these records; do not turn the changed protocol into a paired improvement claim. The machine audit retains the complete earlier audit snapshot under `superseded_history.v2_audit`.

Historical tests: user-supplied 190 passed/1 skipped; documented scheduler-focused 39 passed and broad 119 passed; older native combined 87 passed/1 skipped; archive selection 10 passed. Those records establish their own earlier tested states, not the latest total. No tests or GPU work were rerun for this audit update.

## Specific next actions and required external input

1. **Obtain external access/information first:** allowed sibling model-store workspace/write permission; working Transformers/Torch inference environment and authorized weight-transfer route; actual production launch/ZIP command, accessible directories, filter/retention rules, immutable representative ZIP and independent due-event inventory. Acquisition/weights and external packaging remain incomplete; do not bypass workspace permissions.
2. **Then acquire pinned base checkpoints:** resolve/download/verify the documented Pythia-410M near-50B milestone first, then staged remaining base-model inventory. Metadata research, mocked adapters and offline report consumers are not acquired weights or real model comparisons. Preserve model-specific exposure uncertainty.
3. **Stage real evaluations:** use the frozen V3 protocol for external Fast runs, then Standard/E, Full, unseen, disjoint ladders and selected historical checkpoints within approved budgets. Pair only matching protocols/coverage; report dependency-cluster sensitivity and tokenizer-normalization controls. The 23-task candidate probe is useful bounded evidence, not bank-wide premise-ablation coverage.
4. **Close actual production gates:** validate the external ZIP against independently retained due inventory including all due natural V2 events, and run the authorized live-continuation gate before any foundation activation. Preserve natural entries; local two-event reasoning ZIP acceptance is not combined production coverage.
5. **Retain genuine scientific/operational limits:** designed difficulty is uncalibrated; exact-formal clusters miss semantic dependence; robustness is preface-only; paired subsets are sparse; F is not proof certification; every acceptance generation hit budget. Any separately authorized EOS/stop and hash-cost measurements must retain existing semantics/guards, not silently regrade outcomes or weaken identities. No further B/D-definition, position-balancing or missing-Fast-coverage decision is outstanding.

No edits or extra runs are proposed speculatively here. The audit deliverables are evidence and release boundaries; the release itself remains **not approved**.
