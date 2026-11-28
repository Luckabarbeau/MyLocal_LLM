# Strata arithmetic contract: pinned source audit

Audit date: 2026-11-25. **SOURCE_LEVEL_VERIFIED; GPU_PARITY_NOT_RUN; HISTORICAL_KERNEL_SELECTION_UNVERIFIED.**

## Authority and scope

This is a read-only source audit, not a Strata execution, benchmark, build, or numerical parity result. Only this new contract and its optional companion `STRATA_DISPATCH_AUDIT.json` are owned by this task. Existing production changes, tests, status documents, and prior reports are not replaced.

**Every `S:` citation below means the FULL source tree `mini_llm/native_cpp/third_party/strata-712fec6b4297/`, at recorded commit `712fec6b4297c9cfd32ab43daaa2979a9aa01edf`.** Paths following `S:` are relative to that tree; ranges are inclusive source lines. This convention supplies the path, line, and commit for each table entry. `O:` means the current local working-tree file under `mini_llm/`, not an upstream commit. This working tree already contained production edits when inspected; these comparisons are a snapshot, not a claim about a released native binary.

The identity authority remains [STRATA_REFERENCE_IDENTITY.json](STRATA_REFERENCE_IDENTITY.json): installed engine 0.1.59, build ID `712fec6b4297+cuda13.0`, executable SHA256 `0ba914b28df1c8e09c0b5209c2ca6040c75fb650a7408ff3d9ef3ad159a13eb9`. The report verified the executable hash against its component manifest. **No independent reproducible-build proof ties every compiler input to that executable.** The source tree has no standalone Git metadata; the recorded pin and per-file hashes come from `mini_llm/native_cpp/strata_production/source_provenance.json`. The companion audit checks a bounded set of cited files against that manifest, not the entire tree or upstream authenticity.

The external `qwen4exp-references/Strata` checkout at `c775...` is **not** the reference and was not used for arithmetic. Header comments, benchmark claims, and docs are not treated as proof of dispatch: the call sites and executable branches below are the evidence.

## 1. Executable call graph, not just a kernel inventory

### Native preset and router/shared/combine

`S:src/program/generate.cpp:4411-4415` makes `--native` enable streaming-token execution, native BF16 projections and extra BF16 projections, native MoE combine, and native router. `:5310-5316` installs those choices into the actual setters. This overrides the initial `false` declarations in individual implementation files. It does **not** prove every environment setting inherited by a historical process.

| Stage | Actual call/selection | Source citation |
|---|---|---|
| Router projection | `moe_route` → `project_bf16` → `bf16_gemv_fp32_mmvf` when native BF16 is enabled; otherwise BF16 activation conversion and legacy projection | `S:src/core/layer.cpp:103-113,405-423` |
| Router top-10 | native enabled + 512 experts + k=10 → `native_router_top10`; otherwise `router_top10` | `S:src/core/layer.cpp:420-423` |
| Window routing | batched legacy-router path only when native BF16 is on, native canonical router is not on, and `STRATA_ROUTE_PER_TOKEN` is absent; otherwise per-token `moe_route` | `S:src/core/layer.cpp:443-465` |
| Shared expert | `moe_shared` constructs `NativeSharedWeights`, passes actual native tensor pointers to `shared_expert`; verify window calls `shared_expert_multi` | `S:src/core/layer.cpp:468-507`; `S:src/core/verify.cpp:2290-2305` |
| Combine | `moe_combine_parts` checks `native_moe_combine_enabled`, calls native or legacy combine; verify post has gated, hits-added, multi, and per-token branches | `S:src/core/layer.cpp:514-525`; `S:src/core/verify.cpp:2447-2479` |

### GPU experts: resident and streamed

In the native verify path, `S:src/core/verify.cpp:2316-2326` prepares the expert input with `quantize_q8_1_rows` unless an eligible fused/deduplicated image already exists. The post lambda's `grouped` at `:2361-2376` constructs the layer's actual layout from `lay.fmt[l]` and **calls `native_expert_grouped`** with Q8_1 input and the selected device blob pointers.

* All resident: `:2383-2386` → `grouped(..., grid_groups=0, parts_out, vram=true)`.
* Partial residency, GPU hits: `:2404-2405` → `grouped(..., 0, hit_out, true)`.
* PCIe share after staging/mapping: `:2411-2421` fetches/rebases where needed, then → `grouped(..., kPcieGroupRows, hit_out, false)`. `kPcieGroupRows=4` in `S:include/strata/core/verify.hpp:758`.
* CPU rows arrive separately; `:2423-2452` copies them and adds GPU hits (or defers that add to combine).

**Same primary API and arithmetic family, not unconditionally the same kernel.** In ordinary raw-GGUF CUDA mode 0 with the same shape/types, resident and streamed calls reach the same launcher families. Their `grid.y` differs. A striding CUDA call with `0 < grid_groups < cap_groups` forces `em0=0` (`S:src/kernels/cuda/iq_kernels.cu:6369-6374`), while the unstrided resident call may use another architecture/env mode. Also `STRATA_EXPERT_NIBBLE` can supply converted resident gate/up slots, but never converted streamed blobs (`S:src/core/verify.cpp:2357-2372`). Neither exception should be erased by a blanket “same kernel” claim.

### CPU experts: native IQ path is not the old all-Q2 pack

`drive_pool_multi_impl` calls `expert_pool_dispatch_multi` (`S:src/program/generate.cpp:1420-1447`). That dispatcher quantizes native input (`S:src/core/expert_source.cpp:5199`) and invokes `run_split_multi_native` (`:5330,5375`). Pool phase 5 calls `native_gu_rows` (or its window-invariant variant); then hidden activations are quantized; phase 6 calls native down rows, **except Q2_0 down which explicitly uses `q2_rows_any`** (`S:src/kernels/cpu/pool.cpp:1218-1250,1365-1386`).

`native_fmt` obtains activation types and function pointers from actual GGML CPU traits (`S:src/kernels/cpu/native_expert.cpp:257-290`). IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS gate/up use Q8_K; IQ4_NL down uses Q8_0. Q2_0's pool path instead uses Strata `ActQ`, with FP32 scales, through `act_quant_any`. Calling both of those “Q8 CPU” hides an important difference.

## 2. Quantizers and operation boundaries

| Image | Block, scale, code rounding | Consumer and evidence |
|---|---|---|
| CUDA Q8_1 standalone native | 32 FP32 values; XOR max and sum at offsets 16,8,4,2,1; `d=finite(amax/127)`; code `roundf(x/d)`, clamp [-127,127], zero block → zero codes. Codes use FP32 d **before** half rounding. Store half d and half original-input sum; 36 bytes/block | `native_quantize_q8_1_kernel`, `S:src/kernels/cuda/native_mmvq.cu:158-172`; finite/round helpers `S:include/strata/kernels/q8_1_finite.hpp:22-47`. TU has fast math |
| CUDA IQ/grouped Q8_1 | Same block layout and XOR ordering in `q8_1_store`; ordinary division in this TU, **not automatically the standalone producer's fast division** | `S:src/kernels/cuda/iq_kernels.cu:2822-2841,5361-5365`. This TU is not in the per-TU fast-math list |
| CPU IQ Q8_K | 256 values; signed first maximum-magnitude element `mx`; `iscale=-127/mx`, separately rounded FP32 product followed by magic-bias integer rounding; stored FP32 `d=1/iscale`, int8 codes and 16-value bsums. Zero block sets d and codes to zero | `q8k_quant_avx2`, `S:src/kernels/cpu/iq_avx2.cpp:394-454`; selection in `S:src/kernels/cpu/native_expert.cpp:315-323,409-432` |
| CPU IQ4_NL hidden | GGML Q8_0 via `traits(f.d_act)->from_float`: 32-value block, half scale. Quantizer implementation depends on the linked GGML build/ISA; do not replace with CUDA Q8_1 or Strata ActQ | `S:src/kernels/cpu/native_expert.cpp:270-273,422-432`; `S:src/kernels/cpu/iq_avx2_rows.inl:607-644` |
| CPU Q2_0 hidden | `ActQ`, 32-value chunks; positive FP32 `s=amax/127`; codes from `x*(1/s)`, ±0.5 then truncation, clamp [-127,127]; stores FP32 scale, sum of codes and `hx=s*sum`. Not a packed CUDA Q8_1 image and not a half-scale Q8_0 image | `act_quant_q8_1_avx2`, `S:src/kernels/cpu/q2_avx2.cpp:229-268`; dispatch `S:src/kernels/cpu/expert_layout.cpp:481-485` |
| Our resident path | No activation quantization, either input or hidden; packed weights decoded per scalar, FP32 products | `O:native_cpp/moe.cu:166-205` |
| Our reusable codec | `q8_1_gpu.quantize_q8_1(arithmetic="native")` uses fast math; explicit `"ieee"` control does not. 256 threads, ceil(total/256) blocks | `O:ops/q8_1_gpu.py:30-67,98-117` |

The two CUDA producer TUs have the same representation but their compilation is not interchangeable. The pinned helper explicitly warns that fast division can change a code near a rounding boundary (`q8_1_finite.hpp:22-35`). A source comment in verify says the images are the same; **that is not GPU evidence for every finite input**. Match the producer actually selected, including QFUSE/QDEDUP, rather than asserting byte parity from the shared type name.

## 3. Per-format gate/up operation comparison

Notation: `dw` is FP32-converted weight half scale, `dx` FP32-converted stored Q8_1 half scale. `I`, `I0`, `I1` are signed integer codebook/code dot sums. Integer divisions below are C++ signed integer divisions (truncate toward zero), not floating-point dequantization. All four routed GU types have 256-value weight blocks; activation blocks remain 32 values.

| Gate/up format (GGML ID) | Pinned CUDA dot, scale and rounding | CPU call family | Our current/reusable implementation |
|---|---|---|---|
| IQ2_S (22) | Split 32-value contribution into 16-value sums I0,I1; `J=(I0*l0 + I1*l1 + (I0+I1)/2)/4`; float tail `(dw*dx)*J`. Retain **both** integer divisions | Q8_K → GGML singleton or `iq256_gu_rows`/`iq512_gu_rows` depending group/ISA | Resident: dequantized scalar FP32, **different graph**. Reusable `mixed_q8_gpu.part<0>` retains integer divisions |
| IQ3_XXS (18) | Reconstruct grid + parity signs; scale nibble l; `J=(l*I + I/2)/2`; `(dw*dx)*J` | Q8_K → singleton/multi/native exact-one selection | Resident: scalar FP32, no Q8_1. Reusable `part<2>` retains divisions |
| IQ3_S (21) | Grid + explicit signs; integer `J=I*(1+2*l)`; `(dw*dx)*J` | Q8_K → singleton/multi; optional `STRATA_IQ3S_MT1` changes singleton selection | Resident: scalar FP32. Reusable `part<1>` applies odd subscale in integer domain |
| IQ4_XS (23) | IQ4_NL value table; signed 6-bit subscale `l-32`; integer `J=I*(l-32)`; `(dw*dx)*J` | Q8_K → GGML singleton / AVX2 multi; eligible AVX512 reference-order rows also available | Resident: scalar FP32. Reusable `part<4>` preserves integer subscale |

Source/commit citations for the table:

* IQ2_S: `S:src/kernels/cuda/iq_kernels.cu:167-197,974-995,1023-1049` (`vec_dot_iq2_s_q8_1`, `SplitLs2::apply`, `Split<22>`).
* IQ3_XXS: same file `:200-223,1051-1075` (`vec_dot_iq3_xxs_q8_1`, `Split<18>`).
* IQ3_S: same file `:226-250` (`vec_dot_iq3_s_q8_1`).
* IQ4_XS: same file `:302-321` (`vec_dot_iq4_xs_q8_1`).
* CPU dispatch for all rows: `S:src/kernels/cpu/native_expert.cpp:435-451,455-522,549-594`; actual AVX2 type switch `S:src/kernels/cpu/iq_avx2_rows.inl:578-586`.
* Our scalar path: `O:native_cpp/moe.cu:166-184`; reusable integer dots `O:ops/mixed_q8_gpu.py:143-189`.

**For every format**, the rest of the forward graph is:

| Operation | Pinned grouped CUDA | Pinned CPU | Ours |
|---|---|---|---|
| Gate/up accumulation | Each float contribution accumulated in lane-strided order, XOR tree. At D=2560 the optimized 16-lane path preserves the 32-lane tree by separately accumulating the lane+16 half and combining it before offsets 8,4,2,1 | Singleton GGML dot or format-specific multi rows; ISA/group width can change FP32 rounding | Resident `__fmul_rn` + `__fadd_rn`, col stride 32, shfl-down tree; reusable mixed path uses dot-part stride32 and XOR tree |
| SwiGLU | `h=(g/(1+__expf(-g)))*u`; product explicitly rounded separately in fused quantizer | `(g/(1.f+std::exp(-g)))*u`; backend-specific row reductions precede it | Resident uses `expf` and explicit final multiply; mixed reusable uses `expf`, not `__expf`, under `--fmad=false` |
| Hidden quant | Q8_1 before down, even when GU/SwiGLU/quantization fused | IQ4_NL → Q8_0; Q2_0 → FP32-scale ActQ | Resident none; mixed reusable requires separate Q8_1 codec call |
| Down output | Unweighted FP32 expert row, scattered by `ent_dst` | Unweighted FP32 expert row | Resident and reusable `q8_down` multiply by route weight **before** materializing terms |
| Route weighting and accumulate | First rank product rounded, then rank1..9 FMA, shared added last in aligned native combine | Same GPU combine after CPU row upload | All 10 products rounded separately, then serial adds in expert-ID order starting from zero, shared last |

Evidence: `S:src/kernels/cuda/iq_kernels.cu:869-878,1667-1700,2196-2202,2822-2868`; `S:src/kernels/cpu/pool.cpp:1377-1386`; `S:src/kernels/cuda/native_moe.cu:70-100`; `O:native_cpp/moe.cu:50-54,177-184,200-212`; `O:ops/mixed_q8_gpu.py:185-190,239-250,267-268`.

## 4. Per-format down operation comparison

| Down format | Weight / dot / scale | CUDA launch family at F=640, mode0 | CPU runtime selection | Ours |
|---|---|---|---|---|
| IQ4_NL (20) | 32 weights, half d + 16 nibble bytes; nonlinear signed table. Each dot call consumes 16 values; signed DP4A; `(dw*dx)*I`. Two calls per weight block | `native_down_multi_kernel<20,true,false>`; 8-lane rows, 32 output rows/block, 256 threads | `native_down_rows`: Q8_0 trait quantization; singleton GGML or AVX2 IQ4_NL multi from threshold, `STRATA_NO_IQ4NL` disables multi | Resident scalar table dequantization × unquantized hidden, warp tree, separate route multiply. Reusable mixed `part<3>` preserves two 16-value contributions but weights output early |
| Q2_0 (42) | 64 weights, half d + 16 code bytes; code domain {-1,0,1,2}; one dot call consumes a 32-value Q8_1 block. Two calls/weight block, `(dw*dx)*I` | `native_down_multi_kernel<42,true,false>`; 16 output rows/block, 256 threads | Pool bypasses `native_down_rows`, uses `act_quant_any` + `q2_rows_any`: zmm if eligible, otherwise AVX2 then older fallback. FP32 activation scales, not CUDA half d | Our runtime traits select GGML `quantize_row_q8_0` + `ggml_vec_dot_q2_0_q8_0`; unlike pinned ActQ path. Reusable CUDA `part<5>` uses Q8_1 but still early route multiply |

Citations: `S:src/kernels/cuda/iq_kernels.cu:87-107,286-299,2237-2249,2300-2337,4297-4311,6485-6487`; `S:src/kernels/cpu/pool.cpp:1238-1250,1379-1382`; `S:src/kernels/cpu/native_expert.cpp:636-644`; `S:src/kernels/cpu/expert_layout.cpp:465-485`; `O:native_cpp/cpu_expert_runtime.inc:58-68`; `O:ops/mixed_q8_gpu.py:143-183,243-250`.

`STRATA_CPU_YMM` is a **presence** test: even `STRATA_CPU_YMM=0` makes `kZmm=false` in `S:src/kernels/cpu/expert.cpp:152`. It is not a universal switch for all IQ GU kernels. `q2_rows_any` respects `q2_rows_512_ok` before AVX2 (`S:src/kernels/cpu/expert_layout.cpp:465-471`). Q2 AVX2 bitplane rows are opt-in via `STRATA_Q2_BITPLANE` first character '1'; otherwise legacy AVX2 rows run (`S:src/kernels/cpu/q2_avx2.cpp:146-189`). Zmm's optional oracle Q8_0 quantizer is a further arithmetic choice (`S:src/kernels/cpu/expert.cpp:76-99,385-416`); do not infer its use from a Q8 name.

Our native pool setup explicitly resolves GGML quantizer/dot symbols (`O:native_cpp/cpu_expert_runtime.inc:49-68`), and its bridge actually calls those projections, computes SwiGLU, then quantizes hidden (`O:ops/ggml_packed_cpu.cpp:140-147,262-303`). That bridge supports optional marker/pair functions, but these setup pointers are the GGML symbols, not evidence that those optional kernels ran. Different linked GGML builds can also change singleton rounding; matching type IDs alone does not establish CPU bit parity.

## 5. Router representation, top-k, scale, shared branch, combine

| Item | Pinned native execution | Current local native execution |
|---|---|---|
| BF16 representation | Router weight pointer is **uint16 BF16**, converted exactly to FP32 inside dot. Native preset feeds original FP32 x; **does not first round x to BF16**. Legacy branch does round x | `type==30` decodes BF16 weights by shifting bits into FP32. Input remains FP32 |
| Projection reduction | `bf16_gemv_fp32_mmvf`, D=2560 → 256 threads per output row; two ordered `__fmaf_rn` operations per weight pair, five iterations/thread; XOR warp sums then block reduction | `ml_qsa_projection_launch` → 128-thread row kernel, scalar stride128, separate products/adds under native build flags, shared tree64..1 |
| Softmax | Native: 16 values/lane in 32-lane warp; FP32 fast exp, per-lane sequential sum then XOR tree, reciprocal multiply | FP32 `expf`; 512 values then one serial ascending total; direct divisions |
| Selection | Descending **probability**, lower index breaks ties; selected probabilities accumulated by winning **expert lane**, XOR sum, clamp 2^-14, reciprocal multiply; return in rank order | Select by raw logits, then normalize in selection order with serial FP32 sum; **sort IDs ascending**, move weights with them |
| Router scale | Native router APIs have no external route-scale argument and the audited caller applies no extra multiplier | Route API multiplies weights by caller's scale. For this comparison require scale=1 unless an independently established model contract demands another value |
| Shared native projections | Native tensor pointers choose Q8_1 + `native_mmvq` for gate/up/down; hidden has native FP32 fast SwiGLU then Q8_1. Scalar gate uses BF16 weights with native FP32 MMVF when enabled; sigmoid fast, down output scaled separately | Shared G/U uses `ml_qsa_projection_launch`, hidden has FP32 sigmoid/multiply, scalar BF16 decoded to FP32 vector, down has no activation quantization; separate score sigmoid scale |
| Combine | Rank-order unweighted parts + weights. Aligned k10 vec4 kernel: rounded product0 then explicit `fmaf` for ranks1..9, shared added plain last. Hit variants can add `0+hit` before weighting; gated variant applies scalar sigmoid/rounded shared scale | Weighted per-expert terms, ID order; `__fadd_rn` ten terms starting zero, then `__fadd_rn(shared)`; **not equivalent rounding/order** |

Citations: `S:src/core/layer.cpp:103-113,405-423`; `S:src/kernels/cuda/native_bf16.cu:70-110,372-385,478-500`; `S:src/kernels/cuda/native_router.cu:44-98,217-234`; `S:src/kernels/cuda/shared_expert.cu:65-71,137-143,207-264`; `S:src/kernels/cuda/native_moe.cu:41-100,154-176,214-229`; `O:native_cpp/qsa_projection.cu:32-48,77-100,129-145`; `O:native_cpp/moe.cu:101-157,207-237,286-304`; `O:native_cpp/moe_runtime.inc:206-208,231-237`.

The generic fallback router is **not** the native arithmetic oracle: `router_top10_kernel` uses FP64 exponentials, serial FP64 total, FP32 inverse and probabilities, FP64 selected sum/divide (`S:src/kernels/cuda/router_top10.cu:103-127,145-185`). Do not implement its comments as if that path were selected by `--native`.

## 6. Exact primary CUDA APIs and launch geometry for the parent

All APIs are in `strata::kernels`; stream arguments below are `void*` wrapping the CUDA stream, not default-stream permission.

```cpp
void quantize_q8_1_rows(const float* x, int64_t rows, int64_t cols,
                        void* packed, void* stream);
void native_quantize_q8_1(const float* x, void* packed, int n_in,
                          int ncols, void* stream);
NativeExpertLayout native_expert_layout(int gu_type, int d_type,
                                        int64_t n_embd, int64_t n_ff);
size_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);
void native_expert_grouped(const NativeExpertLayout& L,
    const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
    void* scratch, float* out, void* stream, int64_t grid_groups = 0);
void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream);
void native_router_top10(const float* logits, int32_t* ids,
                         float* weights, void* stream);
void native_moe_combine(const float* parts, const float* weights,
    const float* shared, float* output, int64_t n_embd, int64_t k,
    void* stream);
```

The blob is contiguous `[gate | up | down]` raw GGUF rows; `grp_start` has a sentinel, `*n_groups` is device-side count; `ent_tok[e]` indexes input rows and `ent_dst[e]` indexes **unweighted** output rows. A group's repeated-token rows are processed up to four at a time. Scratch consists of aligned gate/up/hidden FP32 regions plus packed hidden Q8_1; use the sizing function rather than assuming only an F32 hidden buffer. Layout/API authority: `S:include/strata/kernels/iq_kernels.hpp:22-26,43-87`; implementation `S:src/kernels/cuda/iq_kernels.cu:6268-6283`.

For D=2560, F=640, raw listed IQ formats, no overrides, CUDA sm_120:

| Step | Selected kernel/geometry | Citation |
|---|---|---|
| Input grouped quantizer | `quantize_q8_1_kernel`, block256, grid ceil(rows*D/256) | `S:src/kernels/cuda/iq_kernels.cu:5361-5365` |
| GU + SwiGLU + hidden Q8_1 | Default `STRATA_GU_SWIGLU` on for eligible sm_120; `native_gu_swiglu_kernel<TG,stage>` block512, grid `(F/32=20, gy)`. IQ2_S stages codebook by default; IQ3 tables opt-in; IQ4_XS no staged grid | same file `:3420-3450,4253-4292,6389-6401` |
| GU fallback with fusion off | `native_gu_multi_kernel<TG,stage,true>`, block256, grid `(ceil(2F/16)=80, gy)`; then `swiglu_q8_1_entries_kernel` block256, grid ceil(cap_entries*F/256). Old/grouped-v1 can separate SwiGLU and quantizer | same file `:4217-4245,6357-6361,6460-6482` |
| IQ4_NL down | block256, grid `(ceil(D/32)=80, gy)` | same file `:4297-4311,6485-6487` |
| Q2_0 down | block256, grid `(ceil(D/16)=160, gy)` | same |
| Router projection | 512 blocks ×256 threads | `S:src/kernels/cuda/native_bf16.cu:372-385,478-500` |
| Native router | 1 block `dim3(32,8)`; only row0 active. Multi API uses ceil(tokens/8) such blocks | `S:src/kernels/cuda/native_router.cu:219-234` |
| Aligned k10 combine | ceil((D/4)/128)=5 blocks ×128 threads; multi grid.y=tokens | `S:src/kernels/cuda/native_moe.cu:168-176,197-209` |

`gy=cap_groups` for resident default; streamed uses min-valid grid choice 4 when cap>=4. The effective `gy` calculation also honors `STRATA_GROUPED_V1` (`S:src/kernels/cuda/iq_kernels.cu:6356-6357`). Nonmatching shape, old kernel and split flags must use their actual launcher geometry, not these constants.

## 7. Defaults and alternatives that must not be conflated

| Control | Source default and effect (not historical observation) |
|---|---|
| `STRATA_EXPERT_V2` | Off absent env in CUDA kernel. Only first char '1' plus GU21/down20/D2560/F640 and non-nibble selects `s26_launch_l`; otherwise falls through. gfx1151 architecture table sets it to 1; that table is not CUDA default evidence. `S:src/kernels/cuda/iq_kernels.cu:6293-6306`; `S:src/core/arch_defaults.cpp:63-84` |
| `STRATA_EXP_MODE` / setter | Explicit nonnegative env mode or bench setter wins. CUDA default mode0 on sm_120; mode8 default on eligible sm60/sm61/sm121, sm70 opt-in, sm75 mode4 behind architecture switches. `S:src/kernels/cuda/iq_kernels.cu:6167-6222` |
| Mode8 | Fused GU/SwiGLU/Q8_1, block256, `(F/32,cap_groups)`, dynamic shared input image; alternate down LDS kernel when eligible. Modes1/2/4 use alternate grouped row layouts; 5/6/7 use LDS paths with fallback rules. `S:src/kernels/cuda/iq_kernels.cu:6375-6387,6415-6441,6496-6527` |
| `STRATA_GU_SWIGLU` | Architecture-dependent, on eligible sm_120, explicit atoi override; disabled by old/sub16/split/shape, nibble, grouped-v1 or competing EXPDEC selections. `S:src/kernels/cuda/iq_kernels.cu:4253-4292,6389-6401` |
| `STRATA_EXPDEC` | Off absent env in dispatcher; explicit on can supersede separate GU/down launchers when eligible. gfx12 architecture table enables it; not sm120 evidence. `S:src/kernels/cuda/iq_kernels.cu:4082,4176,4208,6449,6533`; `S:src/core/arch_defaults.cpp:49-54` |
| Old/sub16/staging | `STRATA_OLD_IQ_MMVQ`, `STRATA_NO_SUB16_GU` off absent env. Grid staging default on, MMVQ staging off unless requested; IQ3 grouped tables off unless requested. `S:src/kernels/cuda/iq_kernels.cu:3420-3450` |
| CPU IQ grouping | `STRATA_IQ_MT_MIN` default2; >=threshold can call IQ multi rows; opt-in `STRATA_IQ3S_MT1` can lower IQ3_S threshold. `STRATA_NO_IQ512`, `STRATA_NO_IQ256`, `STRATA_NO_IQ128`, exact-one and reference/fused row gates further select implementation. `S:src/kernels/cpu/native_expert.cpp:435-594` |
| CPU YMM | Presence disables Q2 zmm choice; does not globally force IQ GU256. See section4 |
| Shared fusion | `STRATA_FUSED_SWIGLU_Q81` on absent env; `STRATA_LFUSE` can defer shared sigmoid/scale into combine. `S:src/kernels/cuda/shared_expert.cu:207-242`; `S:src/core/verify.cpp:2459-2463` |

Historical 0310 records full-routing override `STRATA_ROUTE_TAIL_SKIP=0` and `--pcie-frac 0`; thus do not assert it exercised nonempty streamed GPU groups. Retained logs report AVX-2. Neither fact proves `EXP_MODE`, V2, GU fusion, CPU threshold, YMM or singleton/multi choices for each request. **Those historical runtime choices remain UNVERIFIED.** Later sessions with tail-skip7 and drafting are different computations, not parity evidence. Source route-residency substitution, nibble conversion, tail omission and fused input producers require explicit exclusion/capture in any future local comparison.

## 8. Translation-unit flags and architecture fallback

* `S:cmake/strata_gpu_engine.cmake:234-249` explicitly gives **`--use_fast_math`** to `native_mmvq.cu`, `native_bf16.cu`, `native_moe.cu`, `native_router.cu` (and the other named native adapter TUs). This affects exp/division, FTZ and contraction; the native quantizer is in that set.
* **`iq_kernels.cu` and `shared_expert.cu` are not in that fast-math list.** Keep ordinary division for the grouped quantizer/SwiGLU where written; retain explicit `__expf`, `__fmul_rn`, `__fadd_rn` and shared native `__fdividef` operations. Do not blanket-enable fast math for all copied code to approximate the upstream build. Conversely, do not inherit the current native library's blanket `--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true` (`O:native_cpp/CMakeLists.txt:11`) for upstream native router/combine.
* `O:ops/mixed_q8_gpu.py:267-268` uses `--fmad=false`; `q8_1_gpu.py:62-67` enables fast math only for its native codec. Reusing them preserves implementation assets, **not automatic exact kernel parity**: mixed SwiGLU currently calls `expf` and down weights terms early.
* Match mode0 row-reduction association, not a generic parallel sum: sub16 GU is the explicit two-half tree in `S:src/kernels/cuda/iq_kernels.cu:1667-1700`. Full-warp fallback is `:869-878`. Small down rows similarly preserve partitioned sums. Do not substitute the current resident shfl-down scalar accumulation.
* CUDA architecture affects more than instruction availability: sm120 GU fusion, sm60/sm61/sm121 mode8, optional sm70, and sm75 down-mode reversion for larger groups are source branches, not documentation guesses (`:6167-6222`). CPU fallback likewise depends on hardware and group size; Q2 YMM and IQ multi selection are separate gates. Reproduce the target path first; do not claim other architecture paths are identical without testing.
* These are **source build requirements**, not a recovered shipped compiler command line. Identity metadata's CUDA13.0/arch list does not establish compiler patch level, optimization flags, linked GGML ISA or historical resolved libraries.

## 9. Narrow next actions, not a roadmap

1. **Do not relabel `cpu_ggml_q8_gpu_reference_fp32` as Strata arithmetic.** Its current resident graph demonstrably omits activation and hidden quantization and uses a different combine. Preserve it as the explicit existing policy.
2. For one local D2560/F640 expert fixture per listed GU format and each down type, reuse the existing integer-dot bodies in `mixed_q8_gpu`, but expose **unweighted** down rows; use the correct producer TU/division policy, `__expf` SwiGLU and pinned lane tree. Compare input packed bytes, GU, hidden packed bytes and raw down separately. This is a focused standalone kernel test, not Strata inference/full-model startup.
3. Independently exercise `bf16_gemv_fp32_mmvf`-order router projection, `native_router_top10` lane-order normalization, **rank-order** unweighted parts and native FMA combine on fixed arrays. Keep route-scale1. Sorting IDs before combine or premultiplying all terms prevents exact native combine arithmetic even if every expert dot agrees.
4. Before claiming historical parity, obtain the missing launch environment/dispatch evidence (especially producer, GU fusion, CPU group threshold and Q2 ActQ path). If unavailable, pin an explicit prospective source contract and label it prospective; do not infer historical settings from today's defaults or an AVX-2 log line.

Validation of this source audit is bounded citation/provenance checking only. No Strata executable was launched or broad model/source build run for the audit. Numerical tolerances and GPU equality are deliberately not assigned from source inspection.

## 10. Implementation follow-up and current gate

Following the audit, independent new `O:native_cpp/moe_q8.{h,cu}` and
`moe_q8_formats.cuh` were written for the prospective raw-GGUF grouped mode0
SM120 D2560/F640 expert-only contract. They expose caller-budgeted Q8_1 input,
gate/up, hidden/Q8_1 hidden and unweighted expert rows. This is `STATIC_ONLY`,
not a replacement selected by the runtime. Existing FP32 kernels are preserved;
router, shared expert, weighting/combine and CPU corrections remain separate.

Native and independent test-oracle CUDA shared libraries compiled. The test
`tests/test_native_moe_strata_gpu.py` is **not passing**: after fixing an oracle
extractor declaration pattern once, retest reaches a ctypes arity mismatch before
GPU execution. The native wrapper takes 11 trailing pointers but the declaration
specifies 12; oracle wrapper takes 8 but declaration specifies 9. The correction/
retest limit was reached, so no further correction or parity run was attempted.
No byte comparison, floating-point comparison, sanitizer result or benchmark is
established for the new primitive. Correcting those two test declarations is the
single next verification action; changing kernel arithmetic would be unsupported.

[STRATA_PARITY_STATUS.json](STRATA_PARITY_STATUS.json) records the independent
CPU/GPU/streamed/heterogeneous/full-model/performance gates. All remain unverified
or blocked. The installed binary's exact historical dispatch still needs missing
launch evidence; this implementation must not be represented as proof of
historical or shipped-binary numerical equivalence.
