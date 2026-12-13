# Native engine implementation status

Updated 2026-11-24. The user-supplied WP0–WP11 specification is authoritative. Existing Python Qwen and Model B/C infrastructure are unchanged by native-engine work. No production backend selection changed. The experimental engine now executes the full native model, but strict whole-model numerical acceptance remains OPEN. All current GPU validation uses physical GPU 1 only, exposed as device 0 through `CUDA_VISIBLE_DEVICES=GPU-e961516f-d77d-813c-98e9-2f5403f71631`; GPU 0 and running training jobs must not be used or stopped.

## Strata-aligned arithmetic — authoritative contract, 2026-11-25

The latest engineering decision supersedes the earlier proposal to accept an
independently chosen placement-dependent policy. **Pinned Strata operations are
now authoritative**, not the existing all-CPU or FP32-GPU graph. Prior diagnostic
results remain valid evidence but are not Strata acceptance. The optimized
existing runtime, shared CPU service, parallel router and all prior regression
and performance evidence are preserved; no runtime arithmetic changed here.

### Reference identity and operation audit

- Installed engine **0.1.59**, manifest build **712fec6b4297+cuda13.0**, executable
  SHA256 `0ba914b28df1c8e09c0b5209c2ca6040c75fb650a7408ff3d9ef3ad159a13eb9`:
  current hash matches retained manifest/benchmark identity. Requested source
  `712fec6b4297c9cfd32ab43daaa2979a9aa01edf` is the supported pin. Independent
  reproducible-build proof and complete historical launch environments remain
  **UNVERIFIED**; this is not a claim to have reconstructed the shipped build.
- The external Strata Git checkout is clean at `c775728...`, a DIFFERENT version;
  it was NOT used for arithmetic. The pinned snapshot in
  `native_cpp/third_party/strata-712fec6b4297` was used. All 23 files cited by the
  audit match their recorded per-file provenance hashes; 65 citation bounds
  checked. No runtime linking/delegation to Strata was introduced.
- Checkpoint full SHA256 records: shard1
  `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`,
  shard2 `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`.
  Current device/inode/size/mtime/ctime match those recorded after full hashing;
  83.6 GB was not rehashed in this investigation.
- Controlled historical `0310` full-routing/no-drafting evidence is distinct
  from speculative/tail-omitting `0243/0324` emitted-token benchmarks. The retained
  production HTTP bundle failed preflight and completed zero requests. Do not
  mix these configurations or infer unrecorded expert dispatch environments.

Reference/config/placement/omission details:
[`perf_recovery/STRATA_REFERENCE_IDENTITY.json`](perf_recovery/STRATA_REFERENCE_IDENTITY.json).
Per-format operation contract with source/function/commit, exact producer and
format dispatch, routing/combination/shared differences, kernel geometry and TU
flags:
[`perf_recovery/STRATA_ARITHMETIC_CONTRACT.md`](perf_recovery/STRATA_ARITHMETIC_CONTRACT.md).
Source-level verification is NOT GPU or CPU numerical parity.

Confirmed mismatches: local FP32 resident experts omit Strata Q8_1 activation
and hidden quantization and integer IQ dots; local ID-sorted separately rounded
combination differs from native Strata rank-order FMA; native router reductions
and shared expert arithmetic differ; CPU Q2_0 down uses Strata FP32-scale ActQ,
not our GGML half-scale Q8_0. Resident/streamed source calls share the grouped API
but striding can force mode0, and optional resident nibble conversion differs.
Those distinctions and per-TU fast-math flags must be preserved explicitly.

### New implementation and concrete verification blocker

`STATIC_ONLY`: new `native_cpp/moe_q8.{h,cu}` and `moe_q8_formats.cuh` implement a
bounded independent Q8_1 expert primitive for the prospective grouped-CUDA mode0
SM120 D2560/F640 raw-GGUF contract. GU types 18/21/22/23, down20/42; no full FP32
matrix expansion; diagnostics expose input Q8 bytes, gate/up, SwiGLU, hidden Q8
and unweighted expert rows. Normal workspace 35,680 bytes, diagnostics 86,880
bytes (layout arithmetic, not GPU high-water measurements; outputs separate).
The original FP32 kernel remains intact. **The new primitive is NOT added to
CMake/runtime/bindings or selected for inference.** Router/shared/combine/CPU
changes are not part of this primitive and are still required for integration.

New test-only standalone original-source oracle:
`tests/native_strata_expert_oracle.py`; comparison:
`tests/test_native_moe_strata_gpu.py`. Native primitive and independent pinned
oracle compiled successfully with nvcc13.4, SM120, fmad=true and precise grouped
quantizer division (not globally applied fast math). Runtime does not include or
link Strata; only the separate test oracle extracts pinned functions.

Command:

```sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest -q tests/test_native_moe_strata_gpu.py -x
```

Initial failure was oracle extraction `ValueError: substring not found`: the
pinned SwiGLU kernel declaration inserts `__launch_bounds__(256)` between `void`
and the function name. One localized extractor correction preserved the qualifier
and fixed that defect. Retest compiled both libraries, then **FAILED before GPU
execution**: `TypeError: this function takes at least 17 arguments (16 given)`
at test line122. Its `native.run.argtypes` declares 12 trailing pointers, but the
wrapper takes 11; the oracle declaration likewise declares 9 rather than 8.
**Stopped after that correction/retest, per the user's execution limit.** No
kernel math change is justified by this API failure. Next single localized
change to investigate: correct those two ctypes counts (test lines68-71), then
rerun the exact same test. No numerical differences, resource timings, parity,
Compute Sanitizer results or speedup are claimed for the unexecuted new path.

| Acceptance status | Current result |
|---|---|
| `CPU_STRATA_PARITY` | UNVERIFIED; source-level Q2 mismatch identified, direct CPU comparison not run |
| `GPU_STRATA_PARITY` | BLOCKED on test-harness ctypes signature before parity execution |
| `STREAMED_GPU_STRATA_PARITY` | UNVERIFIED / not implemented |
| `HETEROGENEOUS_STRATA_PARITY` | UNVERIFIED / not executed |
| `FULL_MODEL_STRATA_PARITY` | UNVERIFIED / component prerequisite not met |
| `PRODUCTION_PERFORMANCE_VALIDATED` | UNVERIFIED; no new Strata-aligned runtime benchmark |

Machine-readable handoff:
[`perf_recovery/STRATA_PARITY_STATUS.json`](perf_recovery/STRATA_PARITY_STATUS.json).
No new production speedup or accepted placement-dependent policy. CPU-only
regressions and previous 100.61 ms measurement retain their original scope, not
Strata parity. Streaming/KV/QSA/graph work remains gated behind arithmetic.

## GPU-resident MoE numerical investigation — 2026-11-25

**Current priority result: supported diagnosis; numerical acceptance remains
`BLOCKED`.** This section supersedes the recovery section's earlier pending
identical-input experiment. Production arithmetic, shared CPU workers, parallel
routing and earlier performance evidence were preserved unchanged.

Full diagnosis, exact commands and the proposed (not adopted) acceptance
procedure: [`perf_recovery/MOE_PLACEMENT_DIAGNOSIS.md`](perf_recovery/MOE_PLACEMENT_DIAGNOSIS.md).

| Scope | Status | Evidence |
|---|---|---|
| Expert arithmetic boundaries | `IMPLEMENTED`, `GPU_COMPONENT_VALIDATED` | New test-only `tests/native_moe_arithmetic_probe.py` and test. Seven production-size format triples. Input is identical; CPU inserts Q8_K before gate/up and Q8_0 before down, GPU does not quantize activations. First differing projection is gate. CPU decomposition equals actual bridge/native pool exactly; GPU probe hidden equals native gate_up exactly. |
| Controlled mixed placement | `IMPLEMENTED`, `GPU_COMPONENT_VALIDATED` | `tests/native_moe_placement_probe.py`, `test_native_moe_placement_probe.py`: identical activations, router and weights, 0/1/2/10 selected experts resident across seven triples. Every weighted term, routed sum and complete MoE output reconstructs exactly from path-specific expert rows. No combination/order/weighting defect found in tested cases. |
| Actual first divergence | `GPU_COMPONENT_VALIDATED`, `PRODUCTION_VALIDATION_PENDING` | `tests/test_native_actual_placement_probe.py`: real layer-0 weights and captured hidden reproduce both full-model first-boundary outputs exactly. Expert 5 gate maxabs=0.0075854808; down=0.0011362154. Reconstructing actual CPU Q8 input on GPU reduces gate discrepancy to 2.38418579e-7. Complete MoE difference for one promoted expert=2.88411975e-5; shared/router/IDs/weights unchanged. |
| 48-layer placement trajectory | `IMPLEMENTED`, `PRODUCTION_VALIDATION_PENDING` | `research/native_engine/diagnose_native_placement_trajectory.py`, `tests/test_native_placement_trajectory.py`. Token 1 first trace difference L0 post_moe; first tolerance failure L2 hc_attention_read; first route change L15 (290 -> 200; CPU rank10/11 logit margin=0.0001373291). Later positions' first route changes L31/L10/L3. Both configurations reset/replay exactly. |
| Full-model placement acceptance | `BLOCKED` | Declared cpu_ggml_q8_gpu_reference_fp32 policy evaluates placement-dependent arithmetic. Existing rtol=atol=2e-4 is unchanged and still fails. Primitive correctness and deterministic replay do not establish placement equivalence or quality acceptance. No specific production defect identified, so no unsupported correction. |
| GPU-residency rebenchmark / subsequent roadmap | `BLOCKED` on acceptance | No new performance claim against the validated 100.61 ms sample. No streaming, graph, KV/QSA or further scheduling/tuning work started. |

New evidence: `perf_recovery/{EXPERT_ARITHMETIC,CONTROLLED_PLACEMENT,ACTUAL_FIRST_PLACEMENT_DIVERGENCE,PLACEMENT_TRAJECTORY}.json`.
The latter's original parent-replay flags record the capture stage; actual layer-0
replay is now executed and proven by `ACTUAL_FIRST_PLACEMENT_DIVERGENCE.json`.
Raw activations/quantization bytes/scales remain gitignored under
`research/native_engine/artifacts/native_validation/placement_trajectory/20261125T194404/`.

Validation: unchanged native C++/CUDA build passed; **400 component tests passed,
1 optional benchmark skipped**; **24 tests passed under Compute Sanitizer with
zero errors**; complete original-SM120-native baseline regression **passed with
468 arrays exactly equal and exact reset/replay**; **102 CPU-only tests passed**.
Actual standalone probe uses <=34,998,624 engine bytes. Full capture RSS peaks
6.69/8.15 GiB and sampled global VRAM 9.11/10.73 GiB for CPU/static placement;
major faults 0/437. These are correctness/resource measurements, not benchmarks.

**Next actionable decision, not a speculative edit:** retain strict all-CPU
compatibility (requiring a separately declared compatible GPU Q8/dot mode), or
explicitly evaluate the current placement-dependent policy against a same-
placement Python reference plus independently justified model-quality criteria.
The diagnosis document proposes this review procedure, not relaxed thresholds.
Neither contract change nor production acceptance was introduced. Reconstructing
Q8 inputs alone is not proof of strict compatibility because residual rounding
and threshold sensitivity remain.

## Performance recovery — 2026-11-25

This section is the current recovery status; earlier work-package entries below
are retained as historical evidence. The user's current authorization supersedes
the old GPU0 restriction and 25 GiB host-RAM assumption: resource detection found
62 GiB physical RAM, **54 GiB available**, GPU0 RTX 5080 with 14593 MiB free,
and GPU1 RTX 5070 Ti with 15822 MiB free. Tests here used **GPU0 only**; no other
processes were stopped and no page-cache/swap configuration was changed.

### Implemented and verified

| Scope | Status | Correction and evidence |
|---|---|---|
| A: packed placement/factory | `IMPLEMENTED`, `CPU_VALIDATED`, `GPU_COMPONENT_VALIDATED` | `native/placement.py`, `native/decoder.py`. Exact gate/up/down packed costs, explicit none/static/profile/explicit placement and preflight integrated into the full factory. Fixed profile fallback stopping prematurely on already-selected candidates. 71 planner CPU tests pass, including actual descriptor budgets 256/512/1024/2048 MiB. |
| A: production-size resident experts | `GPU_COMPONENT_VALIDATED` | `tests/test_native_moe_residency.py`: D=2560, F=640, all seven packed triples, 1/5/10 resident experts. Sparse mmap-backed synthetic banks, mixed CPU/GPU references, repeat/reset/destruction/allocation-failure rollback. 21 passed. Worst maxabs 9.536743e-7, relL2 2.4250e-7. Native allocation peak <=66,997,336 bytes, CuPy reservation <=34,823,168 bytes; combined tracked allocations <98 MiB. |
| B1: routing | `IMPLEMENTED`, `GPU_COMPONENT_VALIDATED` | `native_cpp/moe.cu`: 512-lane CUDA routing, warp/block top-10, lower-ID ties; full softmax and selected sums retain serial FP32 order. Original serial kernel retained as test oracle. 176 finite routing/scale cases compare output bits exactly; nonfinite and sticky-status cases pass. Event batches initially measured 284.75 us serial vs 8.20 us parallel on RTX 5080; includes submission gaps, not an isolated launch-free throughput claim. |
| C: shared CPU workers | `IMPLEMENTED`, `GPU_COMPONENT_VALIDATED` | `runtime.cpp`, `cpu_expert_runtime.inc`, `moe_runtime.inc`: one compatible MoE worker service per engine, global descriptor registrations, bounded single-flight execution and job generations. No packed-weight copies. Six tests cover multiple owners/banks, output association, reverse completion, reset/close/error/mmap lifetimes, configuration rejection and bounded worker count. Standalone CPU pools keep their existing API/semantics. |
| D: readback barrier | `IMPLEMENTED`, `GPU_COMPONENT_VALIDATED` (partial phase) | `moe_runtime.inc`: device activation readback joins route-metadata readback, removing the second explicit routing/input stream synchronization per eligible layer. Existing CPU/GPU overlap and status barriers remain. Additional streams, compact pinned route metadata and event scheduling are NOT implemented here. |
| Validation reporting | `IMPLEMENTED`, `CPU_VALIDATED` | `research/native_engine/validate_native_resource_bounded.py`, `tests/test_native_resource_validation.py`: unchanged rtol=2e-4/atol=2e-4 enforced on logits and requested boundaries, finite/shape checks, failed-stage nonzero exit, safe smoke cleanup, step timing excludes diagnostics. Unimplemented residency stage reports BLOCKED instead of success. 28 CPU tests pass. |
| Native baseline regression | `IMPLEMENTED`, `PRODUCTION_VALIDATION_PENDING` | `tests/test_native_recovery_checkpoint.py`: original 48-layer checkpoint, CPU expert placement, tokens (1,7,1,7), both builds reset/replay exactly. All **468 captured arrays exactly equal**, maxabs=0: logits, five sampled layers' four boundaries, and every layer's route IDs/weights. This is NOT Python-reference or GPU-placement acceptance. |
| I: Python/full-placement numerical acceptance | `BLOCKED` | Existing WP7 failure remains open. Initial CPU/static full-model smoke also showed logit relL2 0.0133–0.1475; same top1 is insufficient. Arithmetic-path differences are a hypothesis, not a completed diagnosis. Tolerances unchanged. |

The old `/tmp/baseline_libmini_llm_native.so` was inspected with `cuobjdump` and
contains SM75 cubins: it is **not** the validated SM120 baseline. A clean baseline
was rebuilt from commit `546cb2a` in `research/native_engine/artifacts/native_recovery_baseline/`, leaving all
working-tree/user changes intact. Both compared builds target SM120 with the same
precise CUDA arithmetic flags. The retained serial oracle causes an expected
unused-function warning in the production build; no kernel was deleted.

### Commands and results

Run from the repository root. These commands also form the workstation regression
package; checkpoint location is read from `WP2_GGUF_INVENTORY.json` and must exist.
The checkpoint is never downloaded or overwritten.

```sh
cmake -S mini_llm/native_cpp -B /tmp/mini-llm-native-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build /tmp/mini-llm-native-build -j 4
export MINI_LLM_NATIVE_LIBRARY=/tmp/mini-llm-native-build/libmini_llm_native.so
export MINI_LLM_GGML_CPU_LIBRARY=/home/lucka/Documents/my_local_LLM/qwen4exp-references/llama-no-prefetch/build-cpu/bin/libggml-cpu.so
export CUDA_VISIBLE_DEVICES=0 MINI_LLM_BACKEND=cupy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH=.:tests PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
MINI_LLM_ROUTE_BENCHMARK=1 .venv/bin/python -m pytest -q -s tests/test_native_moe_parallel_route.py tests/test_native_moe_residency.py tests/test_native_moe_shared_workers.py tests/test_native_expert_placement.py tests/test_native_resource_validation.py tests/test_native_engine_moe.py tests/test_native_engine_cpu_experts.py tests/test_native_engine_moe_chaining.py
MINI_LLM_MOE_CHECKPOINT=1 .venv/bin/python -m pytest -q tests/test_native_engine_moe.py tests/test_native_engine_cpu_experts.py tests/test_native_engine_moe_chaining.py tests/test_native_moe_shared_workers.py tests/test_native_engine_chaining.py
compute-sanitizer --tool memcheck --error-exitcode 99 .venv/bin/python -m pytest -q tests/test_native_moe_parallel_route.py tests/test_native_moe_shared_workers.py
MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q tests/test_native_expert_placement.py tests/test_native_resource_validation.py
```

Results respectively: **build passed; 374 passed/22 skipped (10.02s);
98 passed (19.23s); 198 passed/1 optional benchmark skipped with zero sanitizer
errors (54.24s); 99 CPU-only passed (0.23s)**. Checkpoint-gated tests were enabled
in the 98-test run; the 22 skips in the combined run were explicit opt-in cases.

Rebuild the untouched baseline and run the opt-in complete native regression:

```sh
mkdir -p research/native_engine/artifacts/native_recovery_baseline
git --no-pager archive 546cb2a mini_llm/native_cpp mini_llm/ops/ggml_packed_cpu.h | tar -x -C research/native_engine/artifacts/native_recovery_baseline
cmake -S research/native_engine/artifacts/native_recovery_baseline/mini_llm/native_cpp -B research/native_engine/artifacts/native_recovery_baseline/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build research/native_engine/artifacts/native_recovery_baseline/build -j 4
MINI_LLM_DECODER_CHECKPOINT=1 MINI_LLM_NATIVE_BASELINE=research/native_engine/artifacts/native_recovery_baseline/build/libmini_llm_native.so MINI_LLM_RECOVERY_WARMUPS=3 MINI_LLM_RECOVERY_REPORT=docs/native_engine/perf_recovery/NATIVE_WARM_BENCHMARK.json .venv/bin/python -m pytest -q -s tests/test_native_recovery_checkpoint.py
```

Full regression: **1 passed**, initially 9.02s and warmed 10.42s. Reports:
`perf_recovery/NATIVE_BASELINE_REGRESSION.json` and
`perf_recovery/NATIVE_WARM_BENCHMARK.json`. Three warmup trajectories preceded
four measured forwards. Baseline: 121.88/135.90/125.71/128.53 ms;
candidate: 99.95/96.91/100.81/104.78 ms. Baseline measured-step major faults=1,
candidate=0. Mean forward latency: 128.00 -> 100.61 ms (21.4% lower in this
four-forward sample). This is a **short, fixed-trajectory, CPU-placement native comparison**,
not production/HTTP throughput or a Strata comparison. Separate ablations are
still required to attribute the combined routing/worker/barrier effect.

Process threads: **196 -> 8** while open (four workers instead of 48 x four);
both return to four after close. Warm process peak RSS ~6.68 GiB for both.
Device-global sampled used VRAM ~8.88 GiB, including context/other processes;
this is not a measured application allocation high-water mark. The requested
engine allocation budget was 10 GiB; source files remain mmap-backed (77.88 GiB
virtual file size does not imply that much RSS). Resource measurements belong to
this actual machine, not the earlier 25 GiB-constrained environment.

### Remaining limitations and next work

- `PRODUCTION_VALIDATION_PENDING`: no accepted Python parity, Strata comparison,
  HTTP performance, 262K complete-model trajectory or general quality result.
- Shared CPU registration is metadata-only but has **no per-owner unregister**.
  Leases live until the final service owner/job releases them; repeated owner
  recreation can exhaust 32768 registrations and fails explicitly. Fixed 48-layer
  construction fits (24576 registrations). No unbounded execution queue.
- Worker geometry/thread/library-path mismatches fail explicitly; path aliases
  are not canonicalized. Runtime calls retain existing serialized API ownership.
- Placement budgets use exact packed sizes plus conservative workspace preflight,
  but automatic global RAM/VRAM headroom admission and complete pinned/graph/
  staging/KV shared planning are not yet implemented. Do not treat the validation
  entry point as an enforced resident-memory watchdog.
- B2/B3 expert arithmetic tuning, remaining D event/multi-stream scheduling,
  E streamed experts, F KV residency/asynchronous paging/pool-prefix copying,
  G parallel QSA selection and H graph segments remain pending. Inspected QSA
  source is unchanged. Next concrete scheduling work is bounded pinned route
  metadata and event-ordered transfers, after adding synchronization counters.
- Strict placement gate was rerun on the corrected validation entry point:
  `--stages full-model-compare --placement static --expert-budget 1610612736
  --tokens 1 --trace-layers 0 6 23 --allow-full-model` (the explicit local GGUF
  checkpoint and output directory were supplied). **Exit 1, accepted=false**:
  logits maxabs=0.2430346012, relL2=0.01331383796; layer 6 post-MoE
  maxabs=0.0009658337, relL2=0.00132472577. FP32, rtol=atol=2e-4,
  no finite differences. Report: `perf_recovery/PLACEMENT_STRICT_GATE.json`.
  This matches the earlier placement discrepancy; the new gate no longer
  reports it as success. No evidence-supported production arithmetic correction
  has been identified. Numerical edits stopped without tolerance relaxation.
  Next diagnostic experiment: capture the first differing routed contribution
  and compare CPU and GPU expert paths on identical hidden input, separating
  activation quantization from router/combination arithmetic.
- Strict numerical diagnosis must use identical-input boundaries and unchanged
  tolerance; do not infer a defect merely from lineage-amplified Q8 differences.
- No Strata execution/dependency was introduced. Existing user edits/deletions
  remain untouched. No commits or branches were created.

## Work packages

| Package | Status | Evidence / remaining gate |
|---|---|---|
| WP0 Reference baseline | in progress | `native_reference_manifest.json`, `REUSE_AND_BASELINE.md`, `WP0_QSA_reference_run.json`; bounded CPU QSA reference tests 11 passed/11 deselected. Full checkpoint payload hashes completed in `WP0_CHECKPOINT_HASHES.json` (83,617,662,656 bytes, stable file identities). Matched model fixtures, effective baseline configs and new throughput/resource runs remain outstanding. Authoritative checkpoint revision and shipped Strata build provenance are external dependencies. |
| WP1 Runtime foundation | completed | `mini_llm/native_cpp/{CMakeLists.txt,runtime.h,runtime.cpp,README.md}`, `mini_llm/native/__init__.py`, `tests/test_native_engine_runtime.py`; C++20 CUDA-runtime library builds; all 8 foundation tests pass within latest combined run. Synthetic token copies only. Allocation accounting covers requested session buffers, not CUDA context/allocator overhead; no claim of leak-detector validation. |
| WP2 Model loading | completed | All 1,224 descriptors/13 checkpoint formats match Python; immutable mmap leases, exact payload hashes, bounded dense uploads, packed expert sources, architecture/schema validation and whole-model binding are implemented. `native/decoder.py` binds every layer with budget preflight; the actual 48-layer model has executed and reset/replayed. This closes the loader/descriptor/resource gate only, NOT strict whole-model numerical parity (WP7). Standalone C++ metadata interpretation is not duplicated. |
| WP3 Native FP32 QSA | completed | Native complete-layer hidden->projections/norm/RoPE/pool->GPU token selection->GQA/gate->output->transactional state commit. Both policies; synthetic boundary/state tests through16K; all12checkpoint layers×2policies×9steps pass. 14 actual layer3 long-context benchmark cases validated vs unchanged CuPy. Details `WP3_COMPLETE_QSA_VALIDATION.md` and JSON; component acceptance, not full-model throughput. |
| WP4 Recurrent/HC/PLE | completed | Native HC, recurrent/GDN and sparse leased-table PLE ownership/math/reset/checkpoint validation; direct HC read->QSA/GDN->HCwrite chaining and PLE-first order pass. CUDA memcheck clean for these focused suites. See `WP4_HC_INTEGRATION.md`, `WP4_RECURRENT.md`, `WP4_PLE.md`, `WP4_NATIVE_CHAINING.md`. FFN/MoE and full decoder remainWP5/WP7. |
| WP5 Native MoE | completed | Native mixed-placement owner, full routing/shared branch, ordered CPU/GPU combination and HC FFN chaining pass synthetic and actual-checkpoint CPU/GPU/mixed checks. Explicit `cpu_ggml_q8_gpu_reference_fp32` policy, leased mmap sources and static placement; no Python expert dispatch. See `WP5_MOE.md`, chaining validation/benchmark JSON. Current GGML unload/reload abort fixed at native loader with explicit process-resident GGML mapping; worker arithmetic unchanged (`WP5_GGML_LIBRARY_LIFETIME.md`). |
| WP6 Paged/quantized KV | in progress | GPU page tables, bounded host backing, stable GPU slots/generations, native compact misses, chunked selected gather and explicit FP32/INT8 policies integrated into complete QSA. Populated single-layer 64K/128K/262K gates now pass both formats and selection policies; snapshot fixtures use actual layer-3 weights, NOT a 262K-token model trajectory. Quantized model quality, full-model long conversations and fault-injection acceptance remain open. See `WP6_FULL_CAPACITY.md` and evidence JSON. |
| WP7 Complete decoder | blocked | Implemented native 48-layer execution, embedding, PLE, HC, GDN/QSA, MoE and vocabulary projection, retained ownership, failed-session quarantine and reset/replay. Strict synthetic and actual full-model comparisons FAIL. Identical-input diagnostics show correct MoE/GDN execution but upstream FP32 roundoff crosses CPU Q8 thresholds, amplifying into recurrent histories. No supported production-equation defect or accepted quality envelope has been established; no tolerances changed. See `WP7_DECODER.md`, `WP7_DIVERGENCE.md`, `WP7_FULL_MODEL_DIAGNOSTICS.json`. |
| WP8 Generation/serving | in progress | Experimental native greedy/stochastic sampler, resident-logit path, C++ generation worker, bounded token queue/backpressure, cancellation and drain/join are implemented and independently tested. Native replay is not Python-model parity. Production HTTP integration, prefix caching and acceptance remain gated on WP7; no serving behavior changed. See `WP8_SAMPLER.md`, `WP8_SAMPLER_OPTIMIZATION.md`, `WP8_GENERATION.md`. |
| WP9 Production validation | pending | No new native model throughput claim. |
| WP10 Native prefill | pending | Existing prefill components retained, not completion of new engine gate. |
| WP11 Speculation | pending | No speculative arithmetic introduced. |

## Verified state

Build directory: `/tmp/mini-llm-wp1-build` (ephemeral, rebuild using README).

```
cmake -S mini_llm/native_cpp -B /tmp/mini-llm-wp1-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=/usr/local/cuda
cmake --build /tmp/mini-llm-wp1-build
MINI_LLM_NATIVE_LIBRARY=/tmp/mini-llm-wp1-build/libmini_llm_native.so .venv/bin/python -m pytest -q tests/test_native_engine_gguf.py tests/test_native_engine_runtime.py
```

Prior verified combined execution: **28 passed in 0.54s**, no skips (preserved). CUDA toolkit 13.4.92 / GCC 13.3. Three misleading-indentation compiler warnings are documented, not test failures.

Actual checkpoint header parity: **passed in 4.95s**; 1,224 descriptors, 83,606,638,080 tensor bytes, 83,617,662,656 file bytes; unchanged stat identities. This is header/descriptor parity, not tensor payload hash or decoded numerical parity.

Bounded existing CPU QSA selection/reference tests: **11 passed, 11 deselected**, no skips; exact invocation and limits are in `WP0_QSA_reference_run.json`. Historical benchmark numbers in the reuse inventory were not rerun and are not new performance results.

## WP2 bounded required-tensor/layer milestone

`GGUFStore.validate_qwen4exp()` refreshes metadata/descriptors from the live native owner under its lock, adapts storage format identity using the existing GGUF registry, and calls unchanged `Qwen4ExpGGUFIndex` and `qwen4exp_weights.inspect_headers`. Those remain the sole architecture/schema authority: recurrent/QSA schedule, PLE placement/configuration, HC grouped-norm aliases, routing restrictions, required names/shapes, dense controls and packed experts are not independently redefined in C++. The resolved exact schema is checked against the native owner's descriptors by `ml_gguf_validate_schema`, including missing/extra names, duplicate requirements, ranks, shapes and type identity. The generic C ABI is not independently sufficient to certify Qwen architecture; callers must use the authoritative binding. No validated-model handle, payload lease, payload pointer, GPU allocation or upload is added.

Exact latest verification:

```
cmake --build /tmp/mini-llm-wp1-build
MINI_LLM_NATIVE_LIBRARY=/tmp/mini-llm-wp1-build/libmini_llm_native.so .venv/bin/python -m pytest -q tests/test_native_engine_qwen_contract.py tests/test_native_engine_gguf.py tests/test_native_engine_runtime.py
MINI_LLM_NATIVE_LIBRARY=/tmp/mini-llm-wp1-build/libmini_llm_native.so .venv/bin/python -m docs.native_engine.probe_qwen_contract /home/lucka/softwares/local_llm_lab_north_v7/local_llm_lab/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf docs/native_engine/WP2_QWEN_CONTRACT.json
```

Build completed. Latest combined tests: **47 passed in 0.70s**, no skips: prior 28 plus 19 contract cases. Synthetic cases reuse `TinyStore` from the existing Python model tests and cover recurrent/QSA schemas, flat/grouped HC gamma aliases, closed owners, detached-snapshot tampering, architecture/missing/extra/layer-count/compression/routing/HC/PLE/control/embedding rejection, and direct native schema failures. Initial execution was 46 passed / 1 failed because a changed quantization fixture retained the old payload size and overlapped ranges; one localized fixture-size correction was made, then the exact combined retest passed. No production correction was needed.

Actual checkpoint probe: **passed in 0.459s**, 1,224 required tensors, width 2560, vocabulary 248320, context 262144, HC rank 320, 48 layers (36 recurrent, QSA `3,7,...,47`), PLE layer 1. Shard stat identities unchanged. Evidence includes schema/source/library hashes in `WP2_QWEN_CONTRACT.json`. This is descriptor/architecture compatibility only, not payload hashing, decoded numerical parity, or independent end-to-end model validation. Prior descriptor parity and QSA reference evidence below/above remain historical verified states, not newly rerun claims.

## Next actionable task

WP6 populated-capacity gate is now verified; preserve its current results and extend only remaining quality/full-model long-context gates. WP7 strict acceptance is the critical blocker: inspect the recorded full-model identical-input/Q8-threshold evidence before any production numerical edit; do not rederive it or relax tolerances solely to make tests pass. A reference-arithmetic compatibility change needs a specific supported incorrect operation, or an explicitly accepted measured quality envelope for the documented mixed arithmetic. HTTP production integration and accepted performance benchmarks stay gated. Native sampler/worker can be exercised independently without claiming model acceptance. User explicitly removed the old one-correction/retest stop limit; continue evidence-supported localized debugging, not speculative rewrites.

## Continued execution results

- Payload leases: existing 47 plus 24 new cases, **71 passed**. Native leases keep maps alive independently of store handles; bounded reads expose no raw pointers.
- Exact-storage CUDA uploads: **110 passed**, including all 20 supported storage descriptor types and device 1; no implicit weight decode or activation conversion. Pageable mmap source transfers may block host return; no asynchronous-host-return promise.
- GPU QSA scoring and selection: **170 passed**. Both `ggml_cpu` and `strata` token membership conventions tested; boundary positions through 16384 and explicit GPU diagnostics. Serial reference heap is correct but slow; no model throughput improvement claimed (`WP3_SELECTION.md`, raw benchmark JSON).
- Selected QSA attention: **247 passed, 1 optional skipped**. Optional benchmark also ran separately and passed. A measured redundant full-history finite scan was moved from every head into one shared parallel pass without removing checks: n=16384 ggml_cpu attention-only median 15.338458 -> 0.626294 ms, selection+attention 26.591709 -> 6.942007 ms. These are separate-run component measurements, not full-model speedups (`WP3_ATTENTION.md`, before/after JSON).
- Native QSA output projection: **257 passed, 2 optional skipped**; actual-checkpoint projection validation separately passed all 12 QSA weights (Q4_K layer 3, Q6_K remaining layers). Largest observed absolute output error 1.5497207641601562e-6. See `WP3_PROJECTION.md` for exact commands, tolerances, budgets and timings.
- Projected-input norm/RoPE/pool frontend: latest combined **337 passed, 2 optional skipped**; focused **80 passed**. Converted gamma used directly; pooling preserves left-to-right raw FP32 additions before normalization/RoPE. Gate/n/pool flags are exact; normalized/rotated outputs use explicit componentwise FP32 error bounds. Maximum observed rotated discrepancy 0.000641822815 at n=16384; this is not bitwise reference parity or full-layer acceptance (`WP3_FRONTEND.md`). No tolerance relaxation followed numerical failures.

Latest combined command:

```
MINI_LLM_BACKEND=numpy MINI_LLM_NATIVE_LIBRARY=/tmp/mini-llm-wp1-build/libmini_llm_native.so .venv/bin/python -m pytest -q tests/test_native_engine_*.py
```

- Hidden-to-frontend packed projections: prior verified state **353 passed, 3 optional skipped**. Added Q5_K/IQ4_XS based on actual tensor inventory, no activation quantization. All 12 actual layer frontend boundary comparisons passed; peak tracked payload ~29.9 MiB. See `WP3_HIDDEN_FRONTEND.md`.
- Complete state-owning QSA layer: build passed; most recent focused run **16 passed, 1 failed in 8.00s**. All 16 trajectory cases passed both executions, including n=4/8 pooling, 2051/2052/2053 and reaching full 4K/16K capacity, both policies, exact controlled selected IDs and output/state comparisons. One localized diagnostic test correction succeeded; retest then hit invalid `r.engine(budget_bytes=1)` fixture before cross-engine assertion. No second correction was made. Prior 353-pass state predates these integration edits and is NOT verification of current broader regressions. Details and exact failing command: `WP3_COMPLETE_QSA.md`. Current full-layer optional checkpoint parity, later admission tests and benchmarks remain unexecuted. `git diff --check` passed after integration.

## Verification resumed after user correction-limit override

The user explicitly removed the old fixed correction-count stop rule. The test fixture budget changed from1to12bytes; no production admission rule changed. Focused QSA layer suite **19passed,1optional skipped**; actual layer3checkpoint9steps **1passed**, maxabs2.2351741790771484e-7; broad native **372passed,4optional skipped**.

Further WP3 gates passed: actual12layers×bothpolicies×9steps **24passed**; full native **396passed,3optional skipped**. Maximum actualcheckpoint output error3.5762787e-7. Reproducible benchmark14cases(layer3,n128/2051/2052/2053/4096/8192/16384×bothpolicies) validates outputs, states, exactIDs with fresh matched history against unchangedCuPy. Maxerror1.3783574e-7; measured combined native+CuPyreserved payload424.61MiB. See `WP3_COMPLETE_QSA_VALIDATION.md`, `WP3_COMPLETE_QSA_VALIDATION.json`, `WP3_COMPLETE_QSA_BENCHMARK.json`, `benchmarks/benchmark_native_qsa_layer.py`. No complete-model speedup claim.

WP4 HC integration **52focusedpassed**, full **448passed,3skipped** withQSAcheckpoint; HCmemcheck0errors. Recurrentfullstep **24focusedpassed**, full **472passed,3skipped**, recurrentmemcheck0errors; actual layer0steps16+reset+4 maxoutputerror3.54e-8. PLEruntime full **480passed,3skipped**, PLEmemcheck6passed0errors; actual32stepsreset/replay maxoutputerror1.19e-7,maxhistoryerror3.34e-6,peak63.89MiB. NativeHCbranchchaining full **495passed,3skipped**, focused15memcheckpassed0errors. No full decoder claim.

WP5 CPU caller: existingbridge declarations extracted tosharedheader withoutworkerarithmeticchange; cache digest includesheader. Explicitdynamiclibrariesandtraitsvalidated. Caller+0256/0259/0271regressions **60passed,3skipped**; full native latest **505passed,3skipped** withQSAcheckpoint/PLECUDAflags. NativeCPUarithmetic is explicitlyggml_q8,notrefFP32. See `WP5_CPU_POOL.md`. GPUstandaloneprimitives **451comparisons**, **315memcheckcomparisons0errors**, all7routedtriples/8sharedcombinations; routedterm/orderedcombine bitwiseequalexistingPythonwarporacle. See `WP5_GPU_PRIMITIVES.md`; runtimeintegrationnotyetaccepted.

All optional benchmark/checkpoint executions and raw artifact limitations are described in their milestone documents. Earlier failure paragraphs are historical evidence, superseded by the passing gates above. WP3/WP4 component acceptance does not certify full decoder or production performance.

## Latest GPU1 continuation — 2026-11-24

### WP6 populated-capacity verification

`tests/test_native_engine_qsa_full_capacity.py`: **6 passed in 22.61s**. Four cases cover FP32/INT8 × ggml_cpu/strata, each progressively populated to 65,536, 131,072 and 262,144 positions. All execute the final legal step and reject overflow without changing state. History is a controlled prepared snapshot using actual layer-3 projection weights, not 262K sequential checkpoint tokens. Full-capacity tracked layer device bytes: 85,186,704 FP32 / 78,960,784 INT8; final host backing+metadata: 1,073,776,728 / 276,858,968 bytes. One physical cache slot safely handles 3–6 selected historical pages per measured step. INT8 decoded-oracle errors (~1e-7) are separate from its measured ~1e-3 FP32 storage-policy difference. Raw evidence: `research/native_engine/artifacts/wp6_full_capacity_gpu1/`; summary `WP6_FULL_CAPACITY.md` and `WP6_FULL_CAPACITY_EVIDENCE.json`. Reduced-capacity memcheck: **6 passed, zero errors**. Capture hashes identify that build, not subsequent rebuilds.

### WP8 independent sampler and generation

Sampler: **64 focused tests passed**, including original47 unchanged; optimization pre/post IDs, probabilities, CDF and metadata compare bitwise. Top-k=50 measured sampler wall median improved 197.598 -> 2.303ms on GPU1 under concurrent training; not a model speedup. Full-vocabulary stochastic CDF order remains unchanged; no approximation. Sampler memcheck: **8 passed, zero errors**. `WP8_SAMPLER_OPTIMIZATION.md` contains raw before/after and bitwise evidence.

Native generation worker: **12 focused tests passed**; bounded native queue, backpressure, atomic cancellation independent of the registry/GPU lock, exclusive session ownership, EOS/capacity/max termination and drain/join lifecycle. Events distinguish committed position from pending unconsumed sampled token. Native manual-loop replay is bitwise, NOT Python-model parity. Focused memcheck **4 passed, zero errors**. No production server enablement (`WP8_GENERATION.md`).

### Correctness fixes found by combined regressions

1. MoE checkpoint memory test counted unused CuPy blocks retained by earlier tests. Added synchronize/GC/free-unused-pool at the bounded test boundary; no runtime budget or tolerance change. Same WP4/WP5 combined command: initially9 memory-assertion failures/153 passes, then **162 passed in39.41s**.
2. Real native library lifetime defect: last-owner GGML `dlclose` followed by reload aborted in its process-global terminate-handler initializer. Native loader now requests explicit `RTLD_NODELETE` for GGML only, with balanced per-owner `dlclose`; worker, weights, jobs, streams and engine cleanup unchanged. Original subprocess: exit134 -> exit0. Four new fresh-child regressions cover native reopen, CDLL reload, Python pools and MoE owners. GGML code/library dependencies remain mapped until process exit; this deliberate exception is documented in `WP5_GGML_LIBRARY_LIFETIME.md`.

### Latest split regression results

All commands use the physical-GPU1 UUID mask, one visible CUDA device, BLAS/OMP threads1 and disabled pytest plugin autoload. Build and `git diff --check` passed.

| Group | Backend oracle | Result |
|---|---|---|
| Runtime/GGUF/schema/payload/upload/CPU experts, after loader fix | CuPy | **123 passed, 1 skipped** (two-device restoration cannot run with GPU0 hidden) |
| HC/GDN/PLE/chaining/MoE, checkpoint + PLE opt-ins | CuPy | **162 passed** |
| QSA selection/attention/frontend/projection/hidden frontend, all opt-ins | CuPy | **246 passed** |
| QSA layer/paged layer/GPU pages/host-INT8 pages, checkpoint opt-in | NumPy; native computations still CUDA GPU1 | **93 passed in64.10s** |
| QSA all12 checkpoint layers × both policies, additional separate run | CuPy | **24 passed,19 deselected** |
| Sampler/optimization/generation/divergence/decoder safety, after loader fix | CuPy | **87 passed,2 explicitly deselected** |
| Fully populated QSA gate, separate run | NumPy; native CUDA GPU1 | **6 passed** |

The two explicitly deselected strict tests are `test_synthetic_all48_reference_replay_lifetime` and `test_actual_all48_two_steps_reset`; their recorded failures are NOT fixed/hidden/xfail or counted as passes. There is no green complete-suite or WP7 acceptance claim. The CuPy long-history group timed out at120s during Python-oracle preparation; the subsequent NumPy-oracle93-case command and separate24-case CuPy checkpoint command passed. Earlier broad/sanitizer timeout attempts remain incomplete, not passes. JUnit outputs for parent split runs are `/tmp/native-gpu1-*-final.xml` (ephemeral).

### Remaining critical blocker

Strict full-model gate remains unchanged and failing. Retained two-token actual full-model diagnostics (`WP7_FULL_MODEL_DIAGNOSTICS.json`) show final-logit relative L2 errors1.16%/3.78%, maxabs0.15479/0.41911; top1 agrees and top10 overlap10/10 for these two samples only. Same-input CPU experts are bit-identical, dense HC starts with4.768e-7 roundoff, Q8_K crosses a28->29 threshold, and later recurrent-state differences follow prior input history. No specific incorrect production equation was established. These measurements do not establish model quality. Do not enable HTTP production or declare WP7/WP9 accepted; further arithmetic-compatibility work requires a supported defect or explicit quality acceptance policy, not speculative precision changes. GPU1 currently also hosts training; full-model 10GiB+headroom tests must preflight available memory and must not borrow GPU0.

## Preservation

Pre-existing changes in `mini_llm/heterogeneous_production.py`, its `.bak`, and `strata_launch_bench_capture.sh` were left untouched. No agent-created commits. The repository HEAD changed externally during execution; existing source work was preserved. No protected runtime data, checkpoint files, or training contracts were modified.
