# Mixed-length Model C throughput, 2026-12-12

The native owner/peer probe uses the local `token_shards_ensemble_32k_mixed` manifest, document-first supervised-token sampling, the actual Model B peer-window-32 JSON as a template, 512 pre-sampled owner draws, same-source short-document regrouping to at most 8,192 padded rows, and `MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET=fine`. The native trainer streams the language-model head and uses supervised-token-weighted accumulation and owner-only Hybrid Muon. Training and peer output paths are temporary, and disk-backed peer staging is used to bound host RAM usage. Do not confuse `executed_tok/s` or nominal `capacity_tok/s` with useful `supervised_tok/s`.

## Results

| Model and run | Buckets | Owner/peer draws | Supervised tokens | Update seconds | Supervised tok/s |
|---|---|---:|---:|---:|---:|
| Model B, fresh probe | Geometric | 512/672 | 3,854,422 | 113.404 | 33,988 |
| Model B, fresh probe | Fine | 512/672 | 3,854,422 | 99.171 | 38,866 |
| Model C, grouped MoE, compact BF16 weight broadcast | Geometric | 512/672 | 3,854,422 | 298.140 | 12,928 |
| Model C, same options plus runtime-length attention | Fine | 512/640 | 3,684,796 | 254.973 | 14,452 |

Each is a single bounded update, not a sustained training rate. The peer stops adaptively; the final two fine runs have the same owner draws but different peer counts. The checkpoint-free probes are not exact Model B production resumes. The last 20 rows of `logs/model_b_65k_supervised_token_mix_extended_kv_offload_after_kv_adapt.csv` (steps 37382–37401) report an arithmetic mean of **42,421 supervised tok/s** and a median of **40,451**, derived row by row as `supervised_tokens_step * steps_per_sec`. The last 100 rows average 41,836 tok/s. The historical log measures a warmed production run, not the cold probe.

The first fine-bucket Model C probe with specialized attention timed out after 525 s; it is not a throughput sample. The runtime-length kernels reuse compiled shapes across bucket widths and sparse phases. In the local BF16 operator check, forward and dV matched exactly; across representative fine widths, dQ and dK relative L2 differences stayed below 6e-6. The runtime-length dense sparse and pooled checks showed relative L2 differences below 8e-8. Legacy launches pass length and batch strides as explicit Triton constants. Model B's default execution policy and saved lineage are unchanged.

On the final Model C round, peer gradient reduction and weight publishing took 0.860 s and 1.190 s, respectively. Even eliminating both in that round would produce only about 14.6K tok/s. Reaching 40K at its observed token count would require reducing the update to **92.1 s**, versus **255.0 s** measured. This rules out a synchronization-only fix for the tested path; it does **not** establish a hardware limit. The large remaining work is the compute path, especially expert backward and replay.

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
MINI_LLM_MODEL_C_MOE_DISPATCH=grouped \
MINI_LLM_MODEL_C_GROUPED_MAX_ROWS=65536 \
MINI_LLM_MODEL_C_RESIDENT_ROWS=4096 \
MINI_LLM_MODEL_C_COMPACT_PEER_WEIGHTS=1 \
MINI_LLM_MODEL_C_BENCH_EXCHANGE=1 \
MINI_LLM_MODEL_C_RUNTIME_LOCAL_LENGTH=1 \
.venv/bin/python -u -m research.model_c.benchmark_mixed \
  --model model-c --data token_shards_ensemble_32k_mixed \
  --peer-device 1 --draws 512 --shape-bucket fine --timeout 400
```

For Model B use `--model model-b`; the C-specific runtime overrides are not needed. `--peer-plan pool512` selects the repository's carry/refill presampling profile as a separate experiment. It is not the window-32 profile from the supplied launch command and was not used for this comparison.

The grouped MoE path, 4,096-row resident tapes, compact BF16 wire format and runtime-length kernels are opt-in. Grouped standalone block gradients pass against sorted dispatch. The full depth fixed-input trajectory is not bitwise equivalent between the two GEMM schedules; observed scratch gradient norms can differ. Do not promote grouped dispatch to a canonical numerical default without resolving that run-level sensitivity. The 8,192-token MoE chunk option passed an isolated 65K test on the 5070 Ti and consumed more device memory for a small speed gain, so the full mixed comparison kept the tested 4,096-token chunk.

## Asynchronous checkpoint replay A/B

The new opt-in split replay stores the residual immediately after the convolution MoE. It shares the existing pinned arena, events and two CUDA restore slots with pair-input checkpointing. During attention backward it prefetches the same pair's convolution input, and during convolution backward it prefetches the preceding pair's next-needed input. Saving every second attention input trades fewer convolution MoE replays for 2.5 GiB of additional pinned checkpoints per replica at 65K. Saving every input adds 5.0 GiB. Neither policy changes the saved residual precision or stores expert weight copies.

The native flags are `--model-c-resident-rows 4096`, `--model-c-split-replay-threshold 16384` and `--model-c-split-replay-stride 2`. The threshold only applies where normal CUDA block checkpoint offload is also enabled. The resident limit counts **total padded rows**, not just sequence width. Use the 4,096-row cutoff in these comparisons, not Model B's dense 16K cutoff. On the RTX 5080, a separate warmed 5,120-row probe saw full tapes reserve 13.84 GiB, versus about 10.53 GiB for pair replay, before accounting for unrelated device allocations. Grouped MoE now reuses private gate and activation-gradient buffers via the existing SwiGLU kernel.

| Comparison | Pair replay | Split/hybrid replay |
|---|---:|---:|
| RTX 5080, warmed 65K synthetic update, save every input | 10.557 s | 10.220 s |
| RTX 5070 Ti, warmed 65K synthetic update, save every second input | 11.433 s | 11.280 s |
| Dual GPU, fine buckets, 64 owner draws, first update excluded | 10,941 tok/s | 11,148 tok/s |

The two timed mixed updates had matched owner/peer draws and identical supervised-token counts (998,558 total in each arm). Add `--draws 64 --settle-updates 1 --steps 2 --model-c-resident-rows 4096 --model-c-split-replay-threshold 16384 --model-c-split-replay-stride 2` to the benchmark invocation for the hybrid arm; use threshold `0` for the control. The first update is reported but excluded from the weighted summary. New bucket shapes appearing on later updates can still trigger compilation; exclusion is not a claim that all kernels were warm.

A separate 65K dual-GPU smoke test completed training, validation, save and resume. Only the initial launch received the split-replay flags; the second invocation retrieved both values from the checkpoint. The hybrid policy remains opt-in: the observed wall-clock gain was about 1.9%, and the additional pinned memory is not free. These earlier runs had no per-update compiler trace, so this is not a compile-free A/B. This experiment does not qualify the 40K target.

## Verify compilation separately

`benchmark_mixed` now traces actual Triton builds, Triton disk-cache hits, and CuPy NVRTC builds in each worker. Include `--require-warm` to reject an update if either worker compiled a kernel inside the measured interval (or if one worker did not report). A settling update alone does not verify that later buckets are warm. `--keep-log` also writes the per-worker, per-update summary to a `.compiler.json` sidecar. Build times are reported per worker and are not subtracted from wall-clock throughput: the workers overlap.

A cold/disk-warmed control with temporary caches detected **6 Triton and 9 NVRTC builds** on the first run, then **6 Triton disk-cache hits and zero builds** on the second. On one later 32-draw real mixed-shard probe (runtime-length attention enabled, one settling update), the measured second update ran at **11,154 supervised tok/s** with **zero observed Triton or NVRTC builds** on both workers. The owner saw five Triton disk-cache hits. A separate 512-draw, fine-bucket run with `--require-warm`, grouped MoE, 4,096 resident rows and hybrid replay (threshold 16,384, stride 2) completed at **14,120 supervised tok/s**: 3,854,422 supervised tokens in 272.97 seconds. Both workers reported zero builds and five Triton disk-cache hits. The observation does not identify other sources of GPU idle time such as CPU submission, sampling, synchronization, or driver module loading.

## Resident tail tapes and grouped expert kernels

`--model-c-resident-tail-layers 8 --model-c-resident-tail-rows 8192` retains the last eight pair tapes on checkpointed microbatches with at most 8,192 total padded rows. It is separate from `--model-c-resident-rows 4096`, which retains all tapes for smaller microbatches. The last tapes are consumed first in backward. Longer checkpointed batches still replay, and any batch using the pinned checkpoint arena skips resident tails. At 8,192 rows on the RTX 5080, warmed standalone forward/loss/backward dropped from **0.933 to 0.890 s** for one row and **0.903 to 0.860 s** for two 4,096-token rows. CuPy reservation at the sampled boundary increased from **10.93 to 12.83 GiB**, with **1.81 GiB device free** in the latter probe. Do not use the same number of resident tapes at 65K.

The opt-in `MINI_LLM_MODEL_C_GROUPED_WGRAD=triton` computes grouped BF16-input expert weight gradients and adds the BF16-rounded products directly into the persistent FP32 gradients. It avoids temporary per-expert products and their separate accumulation pass. `MINI_LLM_MODEL_C_FUSED_EXPERT_IO=1` fuses grouped expert packing, weighted activation/gradient routing, and output reduction for chunks with at least 2,048 valid rows. The lower cutoff avoids the measured small-chunk regression. These options require grouped dispatch on CUDA. At 65K on the 5070 Ti, the fused expert path, direct weight gradients and split replay completed two Hybrid Muon updates. On the second update the elapsed interval was **10.05 s**, versus **11.28 s** for the earlier split-replay probe without those expert changes. The final sampled pool reservation was **13.70 GiB**.

| 512-draw fine-bucket run, no observed Triton/NVRTC builds | Supervised tokens | Update seconds | Supervised tok/s |
|---|---:|---:|---:|
| Hybrid replay, grouped cuBLAS | 3,854,422 | 272.971 | 14,120 |
| + eight resident tail pairs and Triton expert weight gradients | 3,854,422 | 253.615 | 15,198 |
| + fused expert packing and reduction | 3,854,422 | 232.184 | **16,601** |

All three used 512 owner and 672 peer draws, the same 65K cap and 32-draw peer window, and 4,096 fully resident rows. The third run additionally used the two expert environment switches and the two resident-tail arguments above; use `--require-warm --timeout 375` with the original 512-draw benchmark. The reported grad norm changed across the fused-I/O A/B (54.67 to 57.72), while the logged loss was 11.0236 vs. 11.0237. The paths remain opt-in; CUDA operator parity passed, but full-depth training is not bitwise equivalent.

Nsight Systems on a prewarmed 8,192-row RTX 5080 microbatch before expert-I/O fusion reported **767.6 ms device-active time over an 840.3 ms device timeline**. The largest entries were cuBLAS GEMMs (~275 ms) and the direct weight-gradient kernel (~68 ms); gathers, scatters, casts and arithmetic kernels also took measurable time. This sample describes one shape, not the full mixed trace. The final mixed update still spent only about two seconds in owner gradient reduction and broadcast. At the same token count, 40K means **96.36 s per update**, so the next major opportunity is reducing expert GEMM and data-movement work on the GPU rather than further tuning the transfer boundary alone.

## Fused router and gate/up projection

`MINI_LLM_MODEL_C_FUSED_ROUTER=1` computes the BF16-input router projection with FP32 accumulation, stable lower-ID tie-breaking and selected softmax in one kernel. It falls back for grouped migration routing and unsupported geometry. `MINI_LLM_MODEL_C_FUSED_GATE_UP=1` fuses grouped gate/up with SwiGLU while preserving the two BF16 projection-rounding boundaries. Forward doesn't write gate tapes; backward replay uses fusion only through 512 valid rows, since larger replay chunks with both tapes were faster on cuBLAS. Unpadded grouped chunks use contiguous views instead of an identity gather. On the RTX 5080, isolated routing was about 0.016 ms versus 0.15 ms, and 16-expert forward for a 4,096-row chunk changed from 1.862 to 1.558 ms with both switches. The backward timing did not improve at every size.

With those two switches added to the `16,601 tok/s` configuration, the matched 512-owner / 672-peer run reached **17,849 tok/s** (+7.5%): 3,854,422 supervised tokens in 215.944 seconds. The trace reported **zero Triton or NVRTC builds** (seven owner and 19 peer disk hits). The first candidate run had two owner `_gate_up` builds and was rejected by `--require-warm`. A subsequent mixed rerun hit a 256 MiB residual-gradient allocation at 65K. Model C now reuses the private RMSNorm gradient buffer for that sum, and the exact command passed on retest. Model B keeps its original addition.

The RTX 5070 Ti also completed two standalone 65K updates with the fused kernels. Its second update took 9.59 s, versus 10.05 s in the earlier fused-I/O probe. The optimizations are opt-in: operator-level parity and deterministic ties pass, but small BF16 differences may alter selected experts at full depth. The matched mixed run's loss changed from 11.0237 to 11.0233 and aggregate gradient norm from 57.72 to 37.39; this is not evidence of equivalent training trajectories. The next operator to isolate is the expert-down backward projection: it currently repeats a down GEMM to reconstruct the expert output for the router gradient. A shared contraction could remove that GEMM, but its BF16 rounding and router-gradient differences need a dedicated A/B before use.

## Small-bucket residency and the 65K memory limit

RTX 5080, full-size BF16 model, staged Hybrid Muon state, 4,096-row streamed head. These are medians of three warmed forward/loss/backward repeats, excluding the optimizer update. Reservation and free memory were sampled after backward, not measured peaks. Compiler tracing observed no builds in the timed repeats.

| Shape and policy | Median | CuPy reserved | Device free |
|---|---:|---:|---:|
| 2,048 rows, all pair tapes, recompute experts | 195.9 ms | 11.22 GiB | 3.12 GiB |
| 2,048 rows, all pair tapes, retain both expert tapes per pair | 168.2 ms | 13.07 GiB | 1.27 GiB |
| 8,192 rows, eight resident tail pairs | 697.3 ms | 12.81 GiB | 1.53 GiB |
| 8,192 rows, ten resident tail pairs | 689.3 ms | 13.32 GiB | 1.01 GiB |

The probe asserted that all 20 eligible pairs held both expert tapes. At 2,048 rows the forward live allocation increased by 1.88 GiB. The two retention policies together (`--model-c-resident-expert-rows 2048 --model-c-resident-tail-layers 10`) completed a 64-owner / 192-peer-draw mixed smoke at 14,786 supervised tok/s with zero observed builds. That workload is not comparable to the 512-draw baseline. At 512 owner draws the same policies failed on both GPUs at 65K in the local-attention `dV` allocation.

Model C replay now accumulates the post-MoE residual gradient in its owned FP32 input buffer, releasing one full-width RMSNorm gradient before local-attention backward. This preserves the sum and passed the CUDA comparison against the preserved-input path. The exact 512-draw retry still failed on the peer at the 256 MiB `dV` allocation after 586 peer draws. At failure CuPy reported 13,563,972,096 live bytes and 16,121,020,416 reserved bytes. This is about 256 MiB less live memory than the earlier peer failure (at a different batch), but 2.38 GiB remained reserved outside live allocations. The next diagnostic is to record size classes and CUDA free memory at the incoming 65K boundary and immediately before `dQ`/`dK`/`dV`, to distinguish fragmented reservations from a true live-memory peak. Do not recommend the combined residency flags for sustained 65K training based on the smoke. The then-best verified 512-owner / 672-peer run remained **17,849 tok/s**.

## Budgeted tail-retention curve

`--model-c-resident-tail-pair-rows 65536 --model-c-resident-tail-layers 16 --model-c-resident-tail-rows 8192` limits the tail to `min(16, floor(65536 / padded_rows))` pairs, leaving at least one replayed pair. Above 8,192 rows it retains no tail tapes. The cap is a proxy for tape memory, not a GPU byte guarantee. It applies only to GPU-only block replay. Use `--model-c-resident-rows 4096` for full pair tapes, `--model-c-resident-expert-rows 1024` for the more conservative expert-tape limit, and keep stride-2 split offload from 16,384 rows for this configuration.

| Warm RTX 5070 Ti forward/loss/backward | Fixed eight pairs | Budgeted curve | Device free with curve |
|---|---:|---:|---:|
| 5,120 rows | 512.61 ms | 501.73 ms (12 pairs) | 2.66 GiB |
| 6,144 rows | 577.09 ms | 568.23 ms (10 pairs) | 2.42 GiB |

Medians of four timed repeats, each with zero observed builds. The sampled free memory is after backward. Initial model, input, optimizer staging, and streamed head were the same in both arms. At 8,192 rows the budget still allows eight pairs.

| Dual-GPU 65K mixed run | Owner/peer draws | Supervised tokens | Update seconds | Supervised tok/s |
|---|---:|---:|---:|---:|
| Fixed eight, 1,024 expert rows, stride-1 split | 512/672 | 3,854,422 | 225.863 | 17,065 |
| Budgeted curve, stride-2 split, adaptive peer | 512/640 | 3,684,796 | 197.897 | 18,620 |
| Fixed eight, 1,024 expert rows, stride-2 split, peer capped at 640 | 512/640 | 3,684,796 | 198.540 | 18,559 |
| Budgeted curve, same stride-2 settings and peer cap | 512/640 | 3,684,796 | 195.491 | **18,849** |

All four updates recorded no Triton or NVRTC builds on either worker. The last two are a matched A/B; use `--peer-max-draws 640` with `benchmark_mixed`, and verify actual draws and supervised tokens in both reports. The cap is benchmark-only and does not replace the production 32-draw regrouping window or its adaptive scheduling. Loss (11.0248) and gradient norm (38.6751) matched at the printed precision. The 1.6% end-to-end gain includes exchange variance: peer compute/export decreased by 1.04 s (192.403 to 191.368 s), while the combined reduction and broadcast interval decreased by 1.98 s. The standalone shape A/Bs isolate the compute gain more directly. One update per arm is not a sustained throughput qualification. The 40K target remains open; the measured effect of this curve does not support chasing substantially higher tape counts as the main route to it.

## Expert backward experiments and current device profile

Both switches below are experimental and default off. The matched workload is the same 512 owner / 640 peer draws and 3,684,796 supervised tokens as the budgeted-curve control. The peer window stays 32. Compile tracing reported no builds in the timed runs shown below.

| 65K mixed experiment | Update seconds | Supervised tok/s |
|---|---:|---:|
| Budgeted-curve control | 195.491 | **18,849** |
| `MINI_LLM_MODEL_C_REUSE_DOWN_FOR_ROUTER=1` | 196.685 | 18,734 |
| `MINI_LLM_MODEL_C_FUSED_GATE_UP_DX=1` (router reuse off) | 205.558 | 17,926 |

The router experiment computes `h · dH = p * (G · Y)` and centers it without dividing by the routing probability. It skips one expert down GEMM for nonresident, unrestricted groups, but BF16 rounding moves across the contraction. In 1,024-wide isolated RTX 5080 tests it reduced MoE backward by about 6–13%; relative L2 error was 0.28–0.31% on router gradients and 0.08–0.10% on input gradients. Isolated expert weight gradients were bitwise unchanged in the parity tests. The full update did not improve, so leave it disabled in production.

The fused gate/up input gradient forms two independently BF16-rounded products inside one Triton tile and writes only their BF16 sum. On the 5070 Ti this matched cuBLAS exactly in the 1,024-wide microprobe and was faster at 384 and 1,024 token rows. Large top-4 chunks were slower, so the flag falls back beyond 1,024 rows. The first mixed attempt detected one owner `_gate_up_dx` build and was rejected; the warm retry above did not improve on control. A packed grouped GEMM was also slower once packing was included (top-4, 4,096 rows: 1.075 ms for separate grouped products and add, 0.897 ms prepacked, 1.283 ms including packing), so no packed weight replica is required. Direct cuBLAS calls improved some intermediate sizes, but regressed at 384 rows.

A warmed RTX 5070 Ti Nsight Systems capture of the baseline, using synthetic 8,192- and 65,536-row microbatches, measured kernel activity of **671.7 ms of 750.3 ms** and **6,199.6 ms of 7,031.1 ms**, respectively. The SM80-style cuBLAS grouped BF16 kernel accounted for ~1,669 ms summed across those shapes. At 65K the direct expert weight-gradient kernel accounted for ~540 ms and the fused expert gate/up kernel ~504 ms. Host scope times for segment construction include waiting for preceding GPU work and must not be added to those device times. An eight-tile sweep of direct weight gradients at 64, 256 and 1,024 routed rows/expert found no meaningful win over the current 64×64×32 tile. At 64 rows/expert, the paired gate/up gradient writeback alone moves about 256 MiB per call at the default expert count, consistent with the nearly flat timings around 0.37 ms.

At the matched token count, 40K needs a **92.12 s** update versus the measured **195.49 s**. Removing the measured ~2 s of exchange, or host gaps alone in the profiled GPU batches, cannot close that gap. The next substantial experiment is to compare GPU-built expert schedules and a Blackwell-native grouped path against the current host-synchronized grouped cuBLAS execution, charging dispatch, packing and accumulation to both. These measurements are not a hardware upper bound.

## Component timing and tile tuning

A follow-up Nsight Systems capture on the RTX 5070 Ti correlated CUDA launches with module-level NVTX ranges. It used the current budgeted residency and stride-2 replay, and deliberately captured only warmed synthetic forward/loss/backward. The recorded GPU kernel durations below include replay. They exclude most host work; the residual adds outside these scopes are not attributed to the convolution operator.

| GPU time by component | 8,192 rows | 65,536 rows |
|---|---:|---:|
| Dynamic convolution, including projections and backward | 22.24 ms | 205.62 ms |
| Convolution MoE | 144.92 ms | 1,133.38 ms |
| Attention MoE | 241.76 ms | 1,939.59 ms |
| Parallel multiresolution attention | 189.83 ms | 2,268.53 ms |
| Streamed vocabulary head | 23.12 ms | 185.90 ms |
| All GPU kernel activity (union) | 670.10 ms | 6,188.16 ms |
| Wall clock | 749.85 ms | 7,016.95 ms |

The 65K capture had 50 convolution forwards and 40 attention forwards for 20 pairs, including replay. Of the ~2.27 s of attention kernel time, the four-head compressed global `dK/dV` kernel accounted for **525.69 ms**. The sparse forward kernels inside recorded split-attention replay averaged about **0.74 ms** each; caching four of those heads would save at most ~3 ms per 65K synthetic batch before copies, so it was not implemented.

The production-width BF16 convolution now processes all 15 coefficient gradients in one thread block per target row, uses wider forward gather tiles for long batches, and reuses each FP32 hidden-state cast across the Q and K weight-gradient GEMMs. Backward gathers keep the original channel tile. The isolated 65K coefficient-gradient kernel changed **1.829 → 0.663 ms** on the 5080 and **1.949 → 0.766 ms** on the 5070 Ti. The following CUDA-event measurements include the entire convolution operator and use medians of six interleaved repeats per arm; outputs, input gradients, and parameter gradients were bitwise identical in these cases.

| Accelerator and rows | Original convolution F+B | Tuned convolution F+B |
|---|---:|---:|
| RTX 5080, 8,192 | 0.968 ms | 0.809 ms |
| RTX 5080, 65,536 | 8.567 ms | 6.576 ms |
| RTX 5070 Ti, 8,192 | 1.156 ms | 0.921 ms |
| RTX 5070 Ti, 65,536 | 9.001 ms | 6.979 ms |

`MINI_LLM_MODEL_C_GLOBAL_KV_TUNED=1` selects a 64-query × 32-key, one-stage `dK/dV` launch only for the tested CUDA BF16 four-head, eight-summary, bounded pooled-global geometry at 8,192 tokens and up. It does not change Model B, token-level attention, `dQ`, or attention forward. The direct 65K kernel changed **22.29 → 8.37 ms** (5080) and **25.86 → 7.90 ms** (5070 Ti), with bitwise-identical outputs in the comparison. In full-size interleaved 5070 Ti microbatches, changing the convolution tile and global KV launches together improved the warmed median from **741.4 to 719.8 ms** (8K) and **6.964 to 6.583 s** (65K). The test counted all 20 expected global KV launches per arm; loss and sampled free device memory matched. The projection cast reuse was active in both of those full-model arms.

A separate MoE projection sweep found that two pipeline stages consistently beat three for the fused 1,024-wide gate/up kernel on both boards. For 4,096 routed input tokens with top-4 routing, time was **0.779 → 0.730 ms** (5080) and **0.900 → 0.843 ms** (5070 Ti), and the kernel preserved the BF16 intermediates in the tested save and no-save modes. This retune is for the default tile and width only, within the existing opt-in fused path.

The combined configuration completed a compile-free **18,225 supervised tok/s** mixed update (3,684,796 tokens, 512/640 draws). Before the two-stage gate/up change it completed at **18,350 tok/s**. Both new kernel variants needed an extra warm run to eliminate specialization builds. A fresh otherwise-matched control with the global-KV switch off ran out of VRAM at a 256 MiB allocation on the owner's last 65K microbatch, so there is no clean contemporaneous mixed A/B. At this point, the historical **18,849 tok/s** was still the fastest verified mixed run. The fixed-shape gains are real; sustained and mixed-workload gains are not yet established. The largest remaining cost in this capture is expert execution, not convolution.

## What the measurements bound

On the best compile-verified mixed update, 40,000 supervised tok/s would require **92.120 s**, versus **195.491 s** observed. Even removing all **2.010 s** of measured reduction and broadcast from that update would produce only **19,045 tok/s**, holding everything else fixed. The standalone 65K trace was **88.2% kernel-active**. That limits what eliminating host-side gaps can save on that captured kernel schedule; it is not a measured utilization figure for the entire mixed update.

A short concurrent BF16 compute probe, with a separate CUDA stream on each board and no Model C replica loaded, measured:

| Accelerator | Dense 8,192-square GEMM | Grouped BF16 projection |
|---|---:|---:|
| RTX 5080 | 101.52 TFLOP/s | 83.10 TFLOP/s |
| RTX 5070 Ti | 98.92 TFLOP/s | 78.27 TFLOP/s |
| Sum of concurrent medians | 200.44 TFLOP/s | 161.37 TFLOP/s |

Both tests used BF16 operands and output with preallocated buffers. The grouped probe used 16 independent 1,024-wide matrices with about 1,024 routed rows each; its grouped calls included submission but excluded routing, packing, and backward accumulation. On each board the reported rate is the median of three CUDA-event batches after eight warmup calls. These are achieved rates for isolated operations, not upper bounds for training or predictions of achievable model throughput.

For the conventional GEMM graph, the 20 pairs activate `20 × (2 + 4) × 3 × 1024²` expert weights per valid token. Counting two operations per multiply-add and three projection passes (forward, input gradient, and weight gradient) gives about **90.6 TFLOP/s of expert projection work** at 40K supervised tok/s. Adding token-attention projections, global Q/output projections, convolution Q/K projections, and the tied vocabulary projection gives **121.9 TFLOP/s** before attention score/value products, global summary K/V, replay, routing or data movement. This work estimate is not a hardware lower-bound proof. The isolated achieved GEMM rates sit above the partial arithmetic requirement, so these measurements neither establish that 40K is feasible nor prove it is impossible. They rule out an exchange-only optimization and identify the need to time a complete expert block with dispatch, packing, gradients and replay included.

## Stable expert dispatch and fused gradient reduction

At 65K on the 5070 Ti, the warmed NVTX trace attributed **1,236.79 ms** to grouped BF16 GEMMs inside MoE backward and **540.23 ms** to direct expert weight gradients. Stable sorting and counting contributed **121.92 ms** of device time across forward, replay and backward. The ~4.7 seconds of host time around the dispatch count read includes waiting for earlier GPU operations; it is not independent, removable overhead. Substituting direct BF16 GEMMs for grouped jobs didn't improve the large top-4 complete-MoE tests on the 5070 Ti, even where isolated GEMMs were faster.

`MINI_LLM_MODEL_C_COUNTING_EXPERT_ORDER=1` uses a Triton histogram, prefix scan, and stable scatter for up to 32 experts and 32,768 assignments per chunk. It replaces the generic radix sort and broadcast count reduction, preserves within-expert order, and still copies the small count vector to the CPU for grouped cuBLAS. There is no change to the active expert count, expert capacity, or projection arithmetic. A 4,096-row top-4 5070 Ti test reduced complete MoE forward/backward from **6.617 to 6.353 ms**; 8,192 rows in two chunks changed from **12.954 to 12.398 ms**. Outputs, input gradients, and router gradients were bitwise identical in the standalone A/B.

With the existing fused expert I/O path, the backward route reducer now consumes the two BF16 input-gradient products directly. It preserves the intermediate BF16 rounding before accumulating selected contributions in FP32 and eliminates a full intermediate write. This changed the 4,096-row top-4 backward median from **4.756 to 4.680 ms** on the 5070 Ti, with bitwise-identical input and router gradients.

| Warm 5070 Ti full-model synthetic A/B | Previous dispatch and add | Counting and fused add |
|---|---:|---:|
| 8,192 rows | 715.9 ms | 689.4 ms |
| 65,536 rows | 6.551 s | 6.357 s |

Three interleaved measured repeats per arm after prewarming, forward through backward only, with no observed builds. Loss and sampled device-free memory matched. Both arms used identical tuned convolution and global KV launches.

| Warm dual-GPU mixed run, 512/640 draws | Update seconds | Supervised tok/s |
|---|---:|---:|
| Tuned convolution/global KV and two-stage gate/up, old dispatch and separate add | 202.186 | 18,225 |
| Add stable counting dispatch only | 194.379 | 18,957 |
| Also fuse the backward add into the reducer | 185.440 | **19,871** |

All three processed 3,684,796 supervised tokens with the same fine buckets, 32-draw peer window, and zero Triton/NVRTC builds. The logged loss and gradient norm were unchanged at the displayed precision (11.0248 and 38.6751). The total gain over the immediately preceding path was **9.0%** in these single-update runs; the interleaved fixed-shape A/B isolates the device-path savings more directly. Counting dispatch remains opt-in. These results improve the mixed record but do not qualify sustained training or the 40K target. The next larger target is grouped expert projection/replay, not convolution-attention fusion.
