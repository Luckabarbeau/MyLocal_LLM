# MyLocal_LLM repository organization

## Status and instructions for agents

**This is the target layout and migration plan.** Existing imports, entry points, and on-disk paths remain authoritative unless the migration status below says otherwise. Do not create directories, move files, change a launch profile, or retire assets merely because this document names a target. A task to document or plan the reorganization does not authorize executing it.

Before adding or moving a file:

1. Classify it by its **consumer and purpose**, not by its name, extension, age, or whether it is run on a GPU. Check callers in Python, shell, subprocess invocations, CMake, suite manifests, tests, CI, and docs. `benchmark`, `production`, `probe`, and version numbers are not ownership decisions.
2. Use the ownership table below. Extend an existing owner when possible. If the target hasn't been introduced and the request is not a migration, use the current equivalent owner for the smallest safe change. Don't introduce an empty hierarchy or add unrelated files to `scripts/` just to avoid that decision.
3. For a move, record the old and new paths, consumers, compatibility strategy, and verification before editing. Keep one canonical implementation. Update this plan when ownership or migration status changes.

## Migration status

**Use canonical paths directly.** When a file moves, update all in-repository callers, tests, and current documentation in the same change. Remove the former path; do not leave forwarding modules, shell wrappers, or symlinks just to preserve obsolete paths. This does not authorize deleting substantive code or runtime data. The remaining source move map lists historical names for discovery, not usable entry points.

- Unified benchmarks: `apps/benchmark/run_unified.py` owns both generation CLI parsing and checkpoint-suite dispatch. `mini_llm_eval/generation.py` owns plan/run/read, and `mini_llm_eval/metrics/` and `mini_llm_eval/reporting/` own moved metrics and reports. The published prompt bank is `benchmarks/generation_prompts_v1.json`; the resource link under `mini_llm_eval/` packages its exact bytes, not an obsolete entry point.
- Benchmark data: `apps/data/benchmark_datasets/` owns the preparation commands; `benchmarks/datasets/natural_long_context/` owns the candidates and published v1/v2 metadata. Ignored `benchmarks/data/` owns the local payloads and rebuilds. Do not recreate root `data/`. The scorer resolves historical manifest names from frozen suites without rewriting suite files.
- Training data and ops: `apps/data/` owns the Common Pile and ensemble workflows and their recipes under `apps/data/configs/`. Worker profiles live in `ops/training/heterogeneous/configs/`. Root `configs/` is retired. The pinned training launchers refer to the relocated, byte-identical peer configuration.
- Apps, operations, and developer tools: use `apps.inference`, `apps.serve`, the specialist app, `ops/preflight/`, `ops/toolchains/rocm/`, `ops/checkpoints/`, and `devtools/` directly. Former `scripts/benchmark_support/` code belongs to the dedicated owners in the map. No old support directory or forwarding files remain.
- Model B is the only production foundation. `apps/training/presets.py` separates the Model B `--model` identifiers from the historical `--research-model` catalog. Keep checkpoint deserialization independent of CLI model selection; both flags write the same `model` option and old saved names remain readable.
- `legacy/` is for **older-model training**: historical demos, block proposal (including the explicit 0080I evaluation adapter), predictive refinement, and probability fusion. See `legacy/README.md`. Keep shared primitives in `mini_llm/` and maintained checks in `tests/`. Do not retire historical factories just because they are excluded from the production selector.
- **External-model inference is a separate workstream, not legacy training.** Keep external loaders, serving, native-engine and Qwen/Strata investigations, reference tooling, reports, and evidence outside `legacy/`, even when they do not use Model B.
- Production entry points, scheduler placement, published suites, and stored artifacts remain pinned. `benchmarks/live_suite.py` now imports the same helpers directly; its source fingerprint may change in diagnostics, but its state and suite formats are unchanged. Do not move it or `benchmarks/live_report.py` without accounting for the Reasoning V2 source inventory and the scheduler's resume contract.

## Target ownership

| Destination | Put here | Keep out |
| --- | --- | --- |
| `mini_llm/` | Reusable model and training APIs, model loading, generation, tokenizer and data APIs, checkpoint I/O, backends and kernels, reusable serving and provider code | App arguments, production launch policy, suite assets, one-off research, run output |
| `mini_llm_eval/` | Proposed optional evaluation code: suite validation and dispatch, reusable scorers and metrics, run/result handling, the live-training adapter | CLI parsing, experiment orchestration, machine paths, downloads as a side effect, weights or output files |
| `apps/` | Thin user entry points for inference, serving, training, benchmarks, and data preparation; guarded model-specific apps in `apps/experimental/` | A second model registry, duplicated loaders/scorers, tests, raw captures |
| `benchmarks/` | Versioned suite definitions, task banks, prompt sets, and small reproducible dataset manifests or build inputs | Canonical runner implementations and new run outputs; existing implementations may remain during migration |
| `ops/` | Supported launch and resume commands, deployment configs, preflights, toolchain setup, opt-in real-environment acceptance checks | Research A/Bs and studies, generic library numerics, default pytest jobs that require a real deployment |
| `devtools/` | CI entry points, reusable developer performance harnesses and independent test/reference tooling | Production launch flows, release artifacts, private result directories |
| `research/<study>/` | Study-specific experiments, ablations, analysis, plotting, diagnostic builds, and reproduction recipes; study manifests and small evidence where useful | A dependency of supported production code; sole copies of reusable scorers or state needed for exact resume |
| `tests/` | Maintained checks and small fixtures. Keep one pytest collection root and preserve filename-based markers and shared helpers. Research-origin contracts may still deserve maintained tests. | Manual benchmarks, raw outputs, real production state |
| `legacy/` | Older-model training experiments, demos, reports, and selectively relocated local evidence | External-model inference, shared source, live state, or new production outputs |
| `examples/`, `docs/`, `references/` | Small runnable demonstrations; user/developer guides and reproducibility reports; pinned external reference source with license and provenance | Model caches, raw profiler traces by default, or the only copy of a runnable production entry point |
| External workspace | Dataset payloads, token shards, tokenizer assets, local model registry, pretrained weights, checkpoints, logs, profiler/build artifacts, benchmark results, environment caches | Source code and small manifests needed to explain or reproduce the workflow |

Dependency direction: `mini_llm` does not import app, study, or operations code. Shared evaluation can use `mini_llm`; apps and ops call the relevant supported API. Research and developer tools may consume supported code, not the reverse. The current training entry point's dependency on live benchmark scheduling is supported: preserve it through an adapter rather than treating it as a research import. Keep environment selection and checkpoint/model ownership with the component that already owns them.

A **test** asserts a contract. A **benchmark** measures quality or performance and records the inputs and methodology. An **acceptance check** asks whether a particular deployment or checkpoint is ready and is explicitly invoked. A **study** tests a hypothesis or reproduces a historical result. A script can contain more than one of these: keep its CLI with the primary owner and extract reusable pieces only when they have real consumers.

## Benchmark execution boundary

Use the existing `ModelCatalog` / `ModelSpec`, canonical loaders, generation sessions, and `EvaluationEngine` from `mini_llm/`. Do not create a parallel registry or replace established specialist scorers to fit the unified runner. Put three callable operations behind the CLI and any future GUI:

- **Plan:** resolve the suite, model source, compatible tokenizer or provider capabilities, dataset version, sampling/execution settings, and output destination. Support validation without loading weights, allocating GPU memory, or implicitly downloading assets. A remote completion source may not provide token IDs, logits, local timing, or guaranteed sampling controls; reject unsupported combinations rather than pretending they work.
- **Run:** execute the resolved plan, expose progress, preserve source identity, and write the existing manifest and results contract. Keep credentials in environment/configuration references, not tracked manifests.
- **Read:** inspect completed manifests, metrics, and results without loading a model. A GUI should call this boundary, not assemble shell commands or parse progress from human-readable console logs.

For new definitions, resolve assets relative to their manifest or a deliberate workspace root, not whichever directory a process started in. Keep legacy suite paths and existing registry-relative paths working. Keep scientific choices (suite, task data, sampling, scorer) distinguishable from machine policy (device, placement, paths). Live scoring stays in the trainer process against its current model after a successful update. Standalone checkpoint scoring remains a separate adapter; do not substitute one for the other.

## Source move map

These selectors describe the tracked files at the time of planning. Wildcards group existing files; they do not decide ownership for future files. Destinations name owners, not mandatory module renames. When a row splits a file, migrate its consumers to the new callable or CLI in the same batch. This map does not apply to ignored data or artifacts.

### Benchmark definitions and code

| Current path or pattern | Proposed owner | Migration note |
| --- | --- | --- |
| `benchmarks/README.md` `benchmarks/configs/*.json` `benchmarks/tasks/*.json` `benchmarks/generation_prompts_v1.json` | `benchmarks/` | Keep current paths and bytes first. Index supported, historical, and study-specific suites; do not infer status from version. |
| `benchmarks/natural_long_context_candidates.json` `benchmarks/natural_v2_*_candidates.json` | `benchmarks/datasets/natural_long_context/` | Corpus build inputs. Migrate with builder defaults and globs. Published v1/v2 manifests and audit metadata now live next to the candidates. Preserve loader compatibility with the old manifest paths embedded in progressive suites. |
| `benchmarks/run_unified.py` `benchmarks/run_checkpoint_suite.py` | `apps/benchmark/` | Keep generation and checkpoint-suite behavior distinct when moving entry points. Their resume and reuse contracts differ. |
| `benchmarks/evaluate_generation.py` `benchmarks/evaluate_corpus.py` `benchmarks/evaluate_lambada.py` `benchmarks/evaluate_wikitext.py` | CLI → `apps/benchmark/`; imported helpers → `mini_llm_eval/` or existing `mini_llm` loaders | Live scheduling, test code, and support modules import these files. Move CLI and core separately; preserve legacy evaluator semantics and loader options. |
| `benchmarks/capability_suite.py` `benchmarks/long_retrieval_0097.py` `benchmarks/natural_long_context.py` `benchmarks/reference_continuation.py` | `mini_llm_eval/scorers/` | Existing implementations remain authoritative. |
| `benchmarks/generation_metrics.py` `benchmarks/progression_0097.py` `benchmarks/reference_diagnostics.py` | `mini_llm_eval/metrics/` | Keep metrics callable without a runner. |
| `benchmarks/live_report.py` `benchmarks/natural_long_context_report.py` | `mini_llm_eval/reporting/` | Render existing results without loading weights. |
| `benchmarks/live_suite.py` | Shared suite logic → `mini_llm_eval/`; scheduling and trainer integration → `mini_llm_eval/live/` | Extract shared helpers before moving callers: scorers also import helpers from the scheduler module today. |
| `benchmarks/compare_foundation_hf.py` `benchmarks/evaluate_external_long_retrieval.py` | `apps/benchmark/comparisons/`; reusable external-scoring adapters → `mini_llm_eval/` | Preserve optional dependencies and move the HF adapters beneath both callers, not inside one comparison CLI. |
| `benchmarks/prepare_external_benchmarks.py` `benchmarks/prepare_natural_long_context.py` `benchmarks/prepare_natural_long_context_v2.py` | `apps/data/benchmark_datasets/` | Explicit preparation commands. The v2 builder imports v1 helpers. |
| `benchmarks/audit_natural_long_context_v2.py` | `research/natural_long_context/` | Corpus provenance audit. |
| `benchmarks/generate_challenge_banks_0097.py` | `research/challenge_banks_0097/` | Reproduction command, not a dependency of scoring a frozen bank. |
| `benchmarks/sandbox_diagnostics.py` | `ops/preflight/benchmark/` | Use the evaluator's actual sandbox configuration without changing defaults. |
| `benchmarks/reasoning_v2/__init__.py` `benchmarks/reasoning_v2/evaluate.py` `benchmarks/reasoning_v2/answer_verification.py` `benchmarks/reasoning_v2/explanations.py` `benchmarks/reasoning_v2/formal.py` `benchmarks/reasoning_v2/verify.py` `benchmarks/reasoning_v2/statistics.py` `benchmarks/reasoning_v2/bank.py` `benchmarks/reasoning_v2/population.py` `benchmarks/reasoning_v2/archive.py` | `mini_llm_eval/reasoning_v2/` | Move the scorer and its source-hashed sibling modules together. Keep runtime bank validation and event artifact sealing with the scorer. |
| `benchmarks/reasoning_v2/models.py` `benchmarks/reasoning_v2/compare.py` | `apps/benchmark/comparisons/` | Study-specific model inventory, downloads, and comparisons; share the HF adapter with the other comparison commands. |
| `benchmarks/reasoning_v2/acceptance.py` `benchmarks/reasoning_v2/native_validation.py` | `ops/acceptance/reasoning_v2/` | Move together; acceptance imports validation helpers. These are explicitly invoked real-checkpoint checks. |
| `benchmarks/reasoning_v2/controls.py` `benchmarks/reasoning_v2/ladders.py` `benchmarks/reasoning_v2/v3_diagnostics.py` | `research/reasoning/` | Preserve shortcut controls, ladder construction, and candidate diagnostics separately from the supported evaluator. |

### Operations, tools, apps, and studies currently in `scripts/`

| Current path or pattern | Proposed owner | Migration note |
| --- | --- | --- |
| `scripts/0105_model_b_profile.env` `scripts/audit_0105_training_profile.py` `scripts/resume_model_b_heterogeneous.sh` | `ops/training/model_b/` | Keep the existing profile and launch paths pinned initially. The Python profile at `mini_llm/production_profile_0105.py` and its shell mirror must not drift. |
| `scripts/audit_0107k_production_resume.py` `scripts/run_model_b_heterogeneous_trial.sh` | `ops/acceptance/model_b/` | Guarded acceptance commands, not default training or CI. |
| `scripts/preflight_heterogeneous.py` `scripts/probe_heterogeneous_production.py` | `ops/preflight/heterogeneous/` | Worker discovery and bounded CUDA/HIP bridge validation. |
| `scripts/run_r9700_preflight.sh` `scripts/probe_0107a_r9700.py` `scripts/probe_0107b_amd_bf16.py` | `ops/preflight/rocm/` | Move together: the launcher calls both probes by path. |
| `scripts/build_rocm_cupy_blas.py` | `ops/toolchains/rocm/` | Build/setup, not a preflight. |
| `scripts/run_0103a_regressions.py` | `devtools/ci/` | Preserve the CI workflow invocation and exact test selectors or update them together. |
| `scripts/benchmark_dual_resolution_full_model_0102d.py` | `devtools/perf/model_b/` | Performance harness already used by tests and a ROCm probe. |
| `scripts/download_common_pile_longform.sh` `scripts/validate_source_sampling.py` | `apps/data/` | Dataset staging and sampling diagnostics. |
| `scripts/serve_qwen4exp.py` `scripts/chat_qwen4exp.py` | `apps/experimental/qwen4exp/` | Specialized runnable apps, not the generic server. Preserve imports and default behavior during moves; do not promote machine-local defaults to the general model catalog. |
| `scripts/train_0105_specialist.py` | `apps/experimental/specialist/` | Documented guarded training CLI. |
| `scripts/build_native_decode_diagnostic.py` `scripts/profile_native_qwen_decode.py` `scripts/diagnose_native_placement_trajectory.py` `scripts/validate_native_resource_bounded.py` | `research/native_engine/` | Diagnostic build and validation harnesses; retain maintained tests without making the probes default CI jobs. |
| `scripts/probe_0106f_qwen3next_gguf.py` | `research/qwen3next/` | Model compatibility investigation. |
| `scripts/probe_0107d_model_b_rocm.py` `scripts/probe_0107j_amd_fastpaths.py` `scripts/probe_0107z_*.py` | `research/rocm_model_b/` | Performance, optimizer, and gradient investigations, distinct from boot preflights. |
| `scripts/analyze_model_b_*.py` `scripts/audit_model_b_kv_adaptation.py` `scripts/evaluate_model_b_kv.py` `scripts/model_b_attention_*.py` `scripts/pin_model_b_attention_checkpoint.py` `scripts/plot_model_b_*.py` `scripts/probe_model_b_kv.py` `scripts/validate_model_b_kv_adaptation.py` | `research/model_b_kv/` | One study with shared metrics, telemetry, plots, validation, and checkpoint pinning. |
| `scripts/parallel_fork_migration_from_norecompute_long.sh` | `research/model_b_parallel_fork/` | Reproduction of a deliberate architecture and effective-batch fork, not a general resume command. |
| `scripts/probe_02*.py` `scripts/probe_03*.py` `scripts/analyze_0*.py` | `research/qwen4exp/` (planned; currently `scripts/`) | Numbered campaign probes and analyses. Keep the study together initially. |
| `scripts/benchmark_qwen4exp_serving.py` `scripts/run_qwen4exp_serving_benchmark.py` `scripts/benchmark_original_policy_mylocal.py` `scripts/benchmark_production_commit_batch.py` `scripts/run_strata_production_comparison.py` `scripts/probe_production_route_opportunity.py` | `research/qwen4exp/` (planned; currently `scripts/`) | Serving comparisons; some launch the server and clients by literal paths or import server settings. The root `strata_launch_bench_capture.sh` also belongs with this study eventually; it restarts a server and leaves it running, so document it as a stateful recipe. |
| `scripts/benchmark_qwen4exp_context_scaling.py` `scripts/benchmark_qwen4exp_decode_transition.py` `scripts/profile_qwen4exp_prefill.py` `scripts/validate_qwen4exp_prefill.py` `scripts/probe_packed_prefill_gemm.py` `scripts/qwen4exp_memory_census.py` `scripts/qwen4exp_profile_input.py` | `research/qwen4exp/` (planned; currently `scripts/`) | Prefill, context, validation, tracing, and memory. Keep this dependency cluster together. |
| `scripts/run_0290_isolated_benchmark.py` `scripts/build_0335_strata_q2.py` `scripts/native_0335_*.cpp` | `research/qwen4exp/` (planned; currently `scripts/`) | Campaign isolation and diagnostic builds. Preserve build source paths and ownership guards. |

### `scripts/benchmark_support/`

| Current path or pattern | Proposed owner | Migration note |
| --- | --- | --- |
| `scripts/benchmark_support/cudnn_sdpa_0086c.py` `scripts/benchmark_support/reference_0087b_torch_attention.py` `scripts/benchmark_support/reference_0089b_torch_block.py` `scripts/benchmark_support/reference_0089d_torch_lm_head.py` `scripts/benchmark_support/reference_0106q_llama_logits.cpp` `scripts/benchmark_support/reference_fused_attention_oracle.py` `scripts/benchmark_support/export_0089b_block_fixture.py` `scripts/benchmark_support/export_0089d_lm_head_fixture.py` `scripts/benchmark_support/fixture_0106q_qwen_reference.py` | `devtools/reference/` | Independent references and fixture generators shared by tests and developer workloads. |
| `scripts/benchmark_support/analyze_0087a_nsys.py` `scripts/benchmark_support/profile_0087a_training.py` `scripts/benchmark_support/compare_0089a_training.py` `scripts/benchmark_support/benchmark_0088a_custom_attention.py` `scripts/benchmark_support/benchmark_0089b_block.py` `scripts/benchmark_support/benchmark_0089d_lm_head.py` `scripts/benchmark_support/benchmark_0089e_block_stack.py` `scripts/benchmark_support/benchmark_0106d_heterogeneous_moe.py` `scripts/benchmark_support/benchmark_0106j_async_parity.py` `scripts/benchmark_support/benchmark_0106n_attention_gpu.py` `scripts/benchmark_support/benchmark_0106n_recurrent_gpu.py` `scripts/benchmark_support/benchmark_0106q_reference.py` | `devtools/perf/` | Kernel, training, and backend measurements. Check cross-imports and tests before splitting commands from helpers. |
| `scripts/benchmark_support/audit_block_proposal_*.py` `scripts/benchmark_support/audit_decoder_checkpoint_discontinuity.py` `scripts/benchmark_support/evaluate_block_proposal_production.py` | `legacy/research/block_proposal/validation/` | Architecture-specific validation despite the word `production`. Keep regression test callers working; promote a general oracle separately only if it has supported consumers. |
| `scripts/benchmark_support/evaluate_probability_fusion_checkpoint_0082s.py` | `legacy/research/probability_fusion/validation/` | Study-specific checkpoint scorer with regression tests. |
| `scripts/benchmark_support/evaluate_external_wikitext.py` | `apps/benchmark/comparisons/` | External-model WikiText comparison. |
| `scripts/benchmark_support/try_external_gguf.py` | `devtools/diagnostics/` | Loader and tokenizer diagnostics with test callers. |

The remaining root `train_model.py` and `train_heterogeneous.py` commands are production entry points. Root model-registry examples are app configuration examples; keep their paths until the documentation and manifest-relative resolution are updated together. Put new deployment settings under ops, dataset recipes with data workflows, and benchmark definitions in `benchmarks/`. Do not move `examples/`, `experimental/`, or native source/build trees wholesale. Inventory them separately before any move.

## Compatibility, validation, and migration order

- **Pin production and research identities.** Keep `benchmarks/configs/foundation_capabilities_0097_progressive.json`, its referenced assets, production profile, launch paths, checkpoints, and existing run output roots unchanged initially. The live scheduler uses suite file SHA-256 in its state identity, including when only a relative path changes. Reasoning V2 additionally includes source hashes for neighboring modules in its protocol. A wrapper or import rewrite can change an identity even when scores look unchanged. Verify resume and artifact reuse specifically; do not silently reinterpret old results.
- **Preserve supported behavior.** Check documented commands, imports, subprocess paths, fixture lookups, cwd assumptions, output schemas and writer locks, and executable/build paths. For live evaluation, preserve post-update scheduling, supervised-token counters and provenance, RNG restoration, failure policy, and checkpoint handoff semantics. Keep the tests that protect these contracts. Point callers to the canonical entry point; do not recreate retired aliases. If moving to an importable app or evaluator, verify packaging and required assets in an installed environment outside the checkout, not just editable imports with `PYTHONPATH=.`.
- **Sequence small changes.** (1) Prove the portable unified generation path with CPU dry run and existing unified generation/loading tests. (2) Relocate one coherent research study, such as Model B KV, with focused tests. (3) Separate shared scoring from the live scheduler and test the live and checkpoint paths before moving suite assets. (4) Migrate the remaining app, ops, tool, and study groups with direct caller updates. Keep the CI runner's selectors, shared test imports, and collection behavior intact; run the existing CPU gate after the changes.
- **Use safe validation.** Start with focused tests and `MINI_LLM_BACKEND=numpy`, then collection and the CPU CI gate as relevant. Use temporary outputs and test fixtures. Do not run GPU benchmarks, real-checkpoint acceptance, or server-launch recipes as a side effect of moving or documenting source. Verify device ownership and get approval before any real-run validation that could affect an active job.

## Storage and retention are separate work

For a future storage migration, direct **new** runs to a configurable workspace first. Keep small tracked definitions and manifests in Git, not a library dependency on local payload trees. Inventory existing files as **active/protected**, **durable evidence**, **verified rebuildable**, or **unknown**. Unknown means keep. Git-ignored does not mean disposable: shards, tokenizers, checkpoint directories (including `.previous`), optimizer state, live scheduler state, profiler traces, and failure captures may be the only copies. `benchmarks/data/` contains local benchmark payloads; native trees mix source and generated dependencies.

Do not hash, copy, relocate, or reuse paths belonging to an active run. For completed assets, copy only in an approved storage task; verify integrity, references, and usability at the destination before requesting separate approval to retire the original. Moving within the same filesystem does not free space. Do not run blanket cleanup or Git history maintenance as part of a source reorganization; `.git` and registered worktrees have their own lifecycle. Prefer recording the command, source revision, input identity, and headline metrics in a tracked report rather than adding new large raw outputs to Git.
