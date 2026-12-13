# GPU-resident MoE placement divergence — supported diagnosis

Date: 2026-11-25. **Diagnosis complete; cross-placement numerical acceptance BLOCKED.**
No production kernels, CPU workers, router, memory placement algorithm, reference
arithmetic or tolerances were changed during this investigation. No new policy
was enabled. The previous 100.61 ms measurement remains historical, not a new
benchmark or a quality-accepted result.

## Conclusion

The first semantic difference is **activation quantization before the gate/up
projections**. The first differing projection output is **gate**. The declared
`cpu_ggml_q8_gpu_reference_fp32` policy intentionally has different graphs:

```
CPU: x -> Q8_K(x) -> packed-weight integer dots -> gate/up
        -> (gate / (1 + exp(-gate))) * up -> Q8_0(hidden)
        -> packed down integer dot -> individual contribution
GPU: x -> packed weights decoded per lane -> FP32 gate/up dots
        -> (gate / (1 + exp(-gate))) * up
        -> decoded packed down FP32 dot -> individual contribution
```

Both operate on the same original packed weights, but CPU consumes quantized
activations and GPU consumes the original FP32 activations. This is not simply
FP32 reduction roundoff or an error when adding CPU/GPU results. A placement
change changes the approximation being evaluated. Matching all-CPU results
requires changing at least one arithmetic path; doing so silently would violate
the declared policy.

Evidence is stronger than comparing final logits:

1. Seven production-sized packed-format triples were decomposed using the actual
   pinned GGML quantizers/dots and actual native CUDA `gate_up`/`down` kernels.
2. CPU decomposition matches both the bridge single expert and native CPU pool
   **exactly**. The GPU probe's hidden matches actual `gate_up` **exactly**.
3. Feeding GPU the **reconstructed actual CPU Q8 input** largely removes gate/up
   discrepancy. Reconstructing CPU Q8 hidden similarly removes down discrepancy.
   These are explicitly counterfactual diagnostics, NOT new production paths.
4. Full native MoE outputs for 0/1/2/10 selected GPU experts reconstruct **exactly**
   from per-path individual rows, native weights and ascending-ID FP32 sums.
5. The first differing actual checkpoint layer reproduces both original captured
   CPU and static-GPU MoE outputs exactly on a single identical hidden input.

Machine-readable evidence:

- `EXPERT_ARITHMETIC.json`: seven synthetic triples, primitive decomposition and
  quantization counterfactuals, source/library hashes and build commands.
- `CONTROLLED_PLACEMENT.json`: all seven triples, ten distinct experts each,
  production D=2560/F=640, 0/1/2/10 selected experts resident.
- `ACTUAL_FIRST_PLACEMENT_DIVERGENCE.json`: real layer-0 weights, captured actual
  input, exact first-drift reproduction and the same four placement controls.
- `PLACEMENT_TRAJECTORY.json`: both full native trajectories through all 48
  layers and four tokens; every boundary/route metric and relevant score margins.

Raw activation/byte/scale snapshots are gitignored, not model weight copies:
`research/native_engine/artifacts/native_validation/placement_trajectory/20261125T194404/`.
The actual per-expert boundary/quantizer arrays are in
`actual_first_boundaries.npz`. Regenerate the trajectory before actual replay if
these local artifacts are absent.

## All requested boundaries: actual token 1, layer 0, selected expert 5

All arrays are FP32 unless a quantized field is explicitly identified. These
primitive errors compare CPU with GPU; primitive relative L2 uses the GPU norm.
Mixed-output errors below use the all-CPU norm. No finite differences are used.

| Boundary | Evidence / max absolute discrepancy |
|---|---|
| Input before quantization | Exactly equal, maxabs 0 |
| Quantized activation bytes/scales | CPU uses actual Q8_K input and Q8_0 hidden; GPU has **no activation encoding/scales**, so byte equality is N/A, not zero. Input reconstruction maxabs **0.0073880833**, relL2 **0.0092918364** |
| Router logits and all 512 probabilities | Exactly equal on the controlled identical input |
| Ten selected expert IDs / order | Exactly equal: `[5,48,157,199,215,269,329,396,476,480]` |
| Selected expert weights | Exactly equal; scale applied once |
| Gate | **0.0075854808**, relL2 **0.0072161637** — first differing projection |
| Up | **0.0062069595**, relL2 **0.0079225359** |
| SwiGLU | **0.0040857494**, relL2 **0.0083786854** |
| Down | **0.0011362154**, relL2 **0.0121062638** |
| Individual contribution | Same as unweighted down, **0.0011362154** |
| Weighted contribution | **2.88397423e-5** for the one promoted expert |
| Accumulated routed output | **2.88411975e-5**; exact reconstruction from path-specific weighted rows |
| Shared contribution | Exactly equal, maxabs 0 |
| Complete MoE output | **2.88411975e-5**, relL2 **0.0001463366**; reconstructs exactly |

Only expert 5 of the layer-0 selected set is resident under the actual initial
static placement. Promoting it alone recreates the original layer-0 static MoE
capture exactly; the all-CPU replay likewise recreates its capture exactly.
The subsequent HC write transforms this MoE discrepancy into the observed first
`post_moe` stream difference, maxabs **1.22729689e-5**, relL2 **0.0001011320**.

A concrete input quantization sample: original input coordinate 496 is
`-0.022193627431988716`. Its Q8_K block 1 uses scale
`-0.014805544167757034` and signed code `1`, reconstructing
`-0.014805544167757034` (absolute error `0.007388083264231682`). GPU consumes the
original value, not the reconstruction. The actual bytes and scales are saved;
no alternative quantizer was substituted to produce this example.

## Controlled isolation: same actual hidden, router and original packed weights

| Resident selected experts | Raw contribution maxabs vs CPU | Weighted contribution maxabs | Routed maxabs | Complete MoE maxabs / relL2 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 / 0 |
| 1 | 0.0011362154 | 2.88397423e-5 | 2.88411975e-5 | 2.88411975e-5 / 0.0001463366 |
| 2 | 0.0011362154 | 3.51099297e-5 | 6.24433160e-5 | 6.24433160e-5 / 0.0002498591 |
| 10 | 0.0020542145 | 0.0004928764 | 0.0005442062 | 0.0005442072 / 0.0035040085 |

For every row, the routed contribution is reconstructed in **ascending expert-ID
order**, not sorted by score or execution location. The native route, shared
branch, weighted terms, routed sum, and complete output pass exact reconstruction
assertions. This excludes misplaced slots, duplicated/omitted experts, incorrect
weighting, or CPU/GPU completion order as the cause in the investigated cases.
The same invariants hold across all seven synthetic production-shape triples.

## Quantization, packed interpretation and residual arithmetic

### Actual CPU encodings

The helper calls the selected GGML library's `quantize_row_q8_K/0` and
`dequantize_row_q8_K/0`; it does not approximate their rounding rules in Python.
Repeated encodings are byte-identical. Parsed signed codes, scales and Q8_K
16-element block sums are checked against the actual dequantizer and integer
sums. Gate/up encodings are byte-identical because they share the same input and
quantizer; down uses the actual CPU SwiGLU output.

Pinned x86 source inspected in the existing reference tree:
`ggml/src/ggml-cpu/arch/x86/quants.c`:

- `quantize_row_q8_K` forwards to `quantize_row_q8_K_ref` in
  `ggml/src/ggml-quants.c`. Each 256-element block retains the signed first
  strict absolute maximum; `iscale=-127/max`, codes use `nearest_int` and upper
  clamping to 127, FP32 `d=1/iscale`, and signed 16-bit sums of each 16 codes.
  `nearest_int` uses the source's FP32 add/bit-extraction implementation rather
  than a Python rounding function.
- The x86 AVX Q8_0 path uses 32-element abs maxima, FP32 multiplier
  `127/maxAbs`, round-nearest intrinsics, signed integer packing, and stores
  `maxAbs/127` as FP16 scale. The executed symbol, not an assumed reference
  rounding routine, generated all reported bytes.

GPU `moe.cu` has neither of these activation quantizers. Assigning it artificial
Q8 bytes in a report would conceal the first graph difference.

### Counterfactual magnitude on actual expert 5

| Comparison | Gate maxabs | Up maxabs |
|---|---:|---:|
| CPU vs normal GPU | 0.0075854808 | 0.0062069595 |
| CPU vs GPU given reconstructed CPU Q8 input | **2.38418579e-7** | **1.49011612e-7** |

On down, normal CPU/GPU error is `0.0011362154`. With identical CPU hidden input,
the measured GPU hidden-path effect is `0.0006645508`; subsequently reconstructing
CPU Q8_0 hidden contributes `0.0007063262`. The remaining CPU-vs-GPU difference
on reconstructed CPU Q8_0 hidden is **1.30385160e-8**. These vector errors are not
scalars that can be added as independent norm contributions.

### What is and is not established

- Three complete rows (first/middle/last) per packed matrix decode exactly like
  pinned GGML for all seven synthetic triples and the actual experts examined.
  This is sampled-row evidence, not a proof of every decoder bit for every row.
- CUDA accumulates explicit FP32 products and warp-tree sums with `--fmad=false`.
  CPU uses GGML integer dot products with scale/FP32 SIMD accumulation. Residual
  differences on Q8-reconstructed inputs include scale application, reduction
  order and rounding; they have **not** been attributed solely to FMA or to a
  specific defective operation.
- Routed CPU and GPU SwiGLU share `(g/(1+exp(-g)))*u` evaluation order. CPU
  `std::exp(float)` versus GPU `expf` on identical gate/up produces a measured
  actual-expert max difference **2.98023224e-8**, far below the normal-path hidden
  discrepancy. This does not erase quantizer threshold sensitivity downstream.
- Shared experts and routing are unchanged and exact across controlled native
  placements. Their correctness is not inferred from top-1 logits.

## Full-model trajectory: drift first, discrete routing changes later

Tokens `(1,7,1,7)`, positions/layers zero-based, capacity 8, 48 original layers.
The static expert budget is 1.5 GiB; captures used separate sequential processes.

| Position / token | First exact trace drift | First componentwise tolerance failure | First route membership change | Baseline / static logit margin at rank 10/11 |
|---|---|---|---|---|
| 0 / 1 | L0 `post_moe` | L2 `hc_attention_read` | L15: 290 replaced by 200 | 0.0001373291 / 0.0023431778 |
| 1 / 7 | L1 `post_mixer` | L2 `hc_attention_read` | L31: 289 replaced by 488 | 0.0151729584 / 0.0006113052 |
| 2 / 1 | L1 `post_mixer` | L2 `hc_attention_read` | L10: 184 replaced by 18 | 0.0080890656 / 0.0009374619 |
| 3 / 7 | L1 `hc_attention_read` | L2 `hc_attention_read` | L3: 220 replaced by 378 | 0.0018978119 / 0.0008020401 |

The report includes both score-ranked top 11 sets, their logits/probabilities,
selected IDs, MoE inputs/outputs, HC streams and next-layer hidden at every layer.
At the first token, layer-0 routing is identical with rank-10/11 margin
`0.0231719017`. Thus the first placement drift is **not** caused by a router
selection change. First exact divergence and first tolerance failure are
separate findings. Later recurrent histories and changing inputs can make drift
appear before the first differing current-token expert. The data shows both
continuous numerical drift and later discrete route changes, not merely smooth
accumulation through a fixed graph.

All reported values are finite. Both configurations reset and replay exactly.
The unchanged componentwise `rtol=2e-4, atol=2e-4` gate still fails. In particular,
first-token logits have maxabs `0.2430346012`, relL2 `0.01331383796`. Subsequent
four-token logit relL2 values reach ~0.1475. Determinism/top-1 agreement does not
justify accepting those errors.

## Validation and resources

Use repository-root environment:

```sh
export MINI_LLM_NATIVE_LIBRARY=/tmp/mini-llm-native-build/libmini_llm_native.so
export MINI_LLM_GGML_CPU_LIBRARY=/home/lucka/Documents/my_local_LLM/qwen4exp-references/llama-no-prefetch/build-cpu/bin/libggml-cpu.so
export CUDA_VISIBLE_DEVICES=0 MINI_LLM_BACKEND=cupy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH=.:tests PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
cmake --build /tmp/mini-llm-native-build -j 4
MINI_LLM_ARITHMETIC_REPORT=docs/native_engine/perf_recovery/EXPERT_ARITHMETIC.json .venv/bin/python -m pytest -q tests/test_native_moe_arithmetic_probe.py
MINI_LLM_PLACEMENT_PROBE_REPORT=docs/native_engine/perf_recovery/CONTROLLED_PLACEMENT.json .venv/bin/python -m pytest -q tests/test_native_moe_placement_probe.py
.venv/bin/python -m research.native_engine.diagnose_native_placement_trajectory
MINI_LLM_DECODER_CHECKPOINT=1 MINI_LLM_ACTUAL_PLACEMENT_REPORT=docs/native_engine/perf_recovery/ACTUAL_FIRST_PLACEMENT_DIVERGENCE.json .venv/bin/python -m pytest -q tests/test_native_actual_placement_probe.py
MINI_LLM_MOE_CHECKPOINT=1 .venv/bin/python -m pytest -q tests/test_native_engine_moe.py tests/test_native_engine_cpu_experts.py tests/test_native_engine_moe_chaining.py tests/test_native_moe_parallel_route.py tests/test_native_moe_residency.py tests/test_native_moe_shared_workers.py tests/test_native_moe_arithmetic_probe.py tests/test_native_moe_placement_probe.py tests/test_native_placement_trajectory.py tests/test_native_expert_placement.py tests/test_native_resource_validation.py
MINI_LLM_DECODER_CHECKPOINT=1 compute-sanitizer --tool memcheck --error-exitcode 99 .venv/bin/python -m pytest -q tests/test_native_moe_arithmetic_probe.py tests/test_native_moe_placement_probe.py tests/test_native_actual_placement_probe.py tests/test_native_moe_residency.py
MINI_LLM_DECODER_CHECKPOINT=1 MINI_LLM_NATIVE_BASELINE=research/native_engine/artifacts/native_recovery_baseline/build/libmini_llm_native.so .venv/bin/python -m pytest -q tests/test_native_recovery_checkpoint.py
MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q tests/test_native_expert_placement.py tests/test_native_resource_validation.py tests/test_native_placement_trajectory.py
```

Actual results:

- Native build: passed (`ninja: no work to do`, production unchanged).
- Synthetic primitive decomposition: **1 passed in 2.39s**, covers seven triples.
- Controlled synthetic placement: **1 passed in 3.22s**, covers seven triples x four placements.
- Actual identical-input replay: **1 passed in 2.61s**; both original first-boundary captures reproduced exactly.
- Combined components/checkpoint-MoE tests: **400 passed, 1 optional benchmark skipped in 24.81s**.
- Compute Sanitizer: **24 passed in 200.56s; ERROR SUMMARY: 0 errors**.
- Original SM120 complete native-baseline regression: **1 passed in 4.80s**;
  468 arrays exact and reset/replay exact. This is baseline preservation, not
  CPU/GPU placement or Python full-model acceptance.
- CPU-only planner/reporting/trajectory-analysis tests: **102 passed in 0.35s**.

Both GPU0/1 were available; tests used GPU0 only. Primitive GPU pool reservation
was ~5.98 MiB (sampled free-memory delta ~1.5 MiB). Actual standalone four-owner
engine allocation peak was **34,998,624 bytes**. Full-model capture process peak
RSS was **6.69 GiB CPU placement / 8.15 GiB static**; sampled global used VRAM
**9.11 / 10.73 GiB**; major faults **0 / 437**. VRAM includes other processes and
context; samples are not an allocation profiler. Mmap virtual size is not RSS.
No complete expert bank was loaded into ordinary RAM.

## Proposed acceptance decision — NOT implemented or adopted

Do **not** enlarge the cross-placement tolerance to the measured discrepancy.
Seven synthetic triples and four actual tokens establish an arithmetic mechanism,
not model quality over long trajectories or prompts. There is no supported new
numeric threshold to adopt from these data.

Two separate contracts are possible; they must not be conflated:

1. **Strict all-CPU compatibility remains required.** Keep the present strict
   gate. A future explicitly named CPU-compatible GPU mode would have to execute
   the pinned Q8_K and Q8_0 quantizers and compatible packed-dot scale/reduction
   semantics, then pass the existing gate and long-context/state tests. Simply
   feeding reconstructed Q8 floats to the GPU is not sufficient evidence of
   exact compatibility, because measured residuals and threshold sensitivity
   remain. This would be a separate arithmetic implementation, not a patch to
   the existing `reference_fp32` kernel.
2. **The declared heterogeneous policy is accepted as placement-dependent.**
   Proposed review procedure: first compare each fixed native placement against
   the unchanged Python heterogeneous reference at the SAME placement using
   existing tolerances and full boundary/state trajectories. Separately evaluate
   quality relative to CPU-only reference with deterministic long sequences,
   route changes, teacher-forced losses, output distributions and representative
   task quality. Agree on quality criteria from that independent evidence before
   enabling production use. The current component diagnostics satisfy only the
   within-path/decomposition portion, not this acceptance procedure.

No new mode or quality acceptance has been authorized by these measurements.
Therefore no corrected-GPU-residency rebenchmark against 100.61 ms was performed;
no GPU streaming, graph, KV/QSA or additional tuning work was started. The next
concrete decision is which of these two contracts GPU residency must satisfy.
