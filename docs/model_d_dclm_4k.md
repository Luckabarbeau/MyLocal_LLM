# Model D: from-scratch 4K DCLM-enriched launch

Run from the repository root. The RTX 5080 owns AdamW and publishes updated weights; the RTX 5070 Ti accumulates gradients on a separate replica. The [peer profile](../ops/training/heterogeneous/configs/model_d_5070ti_peer_dclm_4k.json) uses this host's CUDA UUIDs and **has no draw cap**. Check the UUIDs and device availability with `nvidia-smi -L` before launch. Keep the peer profile and dataset manifest unchanged on resume. Use separate output paths from Model B and from any smoke run.

## Scratch and resume commands

Define the function from the repository root. These commands use the existing tied 32,768-token tokenizer, BF16 mixed precision, and 4,096-token training context. The production validation/checkpoint intervals are 100/10. Use the current indexed DCLM shards and the same mixture and peer profile on resume.

```sh
train_model_d() {
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NATIVE_GPU_LOG=0 \
  MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET=fine \
  MINI_LLM_MODEL_D_RESIDENT_FFN_MIB=3072 \
  MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD=1 MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD=1 \
  MINI_LLM_MODEL_D_BF16_CONTEXT_GRAD=1 MINI_LLM_MODEL_D_TUNED_SPARSE_KV=1 \
  MINI_LLM_MODEL_D_REUSE_SPARSE_DELTA=1 MINI_LLM_MODEL_D_FUSED_PACKED_SWIGLU=1 \
  MINI_LLM_MODEL_D_DIRECT_FFN_TILE_OUTPUT=1 MINI_LLM_MODEL_D_FUSE_RESIDUAL_NORM=1 \
  MINI_LLM_MODEL_D_FUSED_QKV_GRAD=1 \
  .venv/bin/python -u train_model.py \
    --backend cupy --model model-d --objective ar --precision bf16-mixed \
    --runtime-profile consumer-gpu --auto-context-runtime \
    --context-length 4096 --batch-size 1 --grad-accum-steps 262 \
    --short-batch-tokens 4096 --short-batch-window 512 --compact-grouped-ffn-padding \
    --activation-checkpoint none --dual-resolution-checkpoint-threshold 10240 \
    --streamed-lm-head-training --no-lm-head-cache-logits --lm-head-chunk 4096 \
    --mixed-shard-root ./token_shards_ensemble_32k_mixed \
    --source-sampling-weighting supervised_tokens \
    --gradient-accumulation-weighting supervised_tokens \
    --optimizer adamw --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8 \
    --weight-decay 0.1 --grad-clip 1.0 --optimizer-offload full \
    --peak-lr 1e-3 --min-lr-ratio 0.03 --warmup-steps 2000 --total-steps 100000 \
    --val-interval 100 --val-steps 4 --save-interval 10 --log-interval 1 \
    --seed 42 --gpu-memory-audit \
    --heterogeneous-peer-config ./ops/training/heterogeneous/configs/model_d_5070ti_peer_dclm_4k.json \
    --model-d-compact-peer-weights --model-d-direct-peer-grad-export \
    --benchmark-suite ./benchmarks/configs/foundation_capabilities_0097_model_d_4k.json \
    --checkpoint-dir ./checkpoints/model_D --log-file ./logs/model_D.csv "$@"
}
```

Start from scratch only when the checkpoint path is new:

```sh
test ! -e ./checkpoints/model_D && train_model_d --acknowledge-heterogeneous-fork
```

Resume an **unforked** production checkpoint with the same function and paths. For the temporal-filter continuation below, use its own suite and log instead:

```sh
train_model_d --resume-from ./checkpoints/model_D
```

The [basic 4K suite](../benchmarks/configs/foundation_capabilities_0097_model_d_4k.json) enables 16 checks: WikiText (1K and 4K), PTB, PG-19, C4, LAMBADA, quick generation, two reference-continuation checks, Python syntax and correctness, C++, basic math, logic, terminal and narrative. Both Reasoning V2 banks, advanced challenges, long retrieval and natural long-context utilization are disabled. PG-19 and C4 are rolling language-model loss checks.

The suite runs after the first completed optimizer update crossing each **500M cumulative supervised-token** milestone. An already running trainer retains its loaded suite. Switch on resume by explicitly passing the basic suite as above, without the previous `--benchmark-output-root`. Its separate history under `benchmarks/results/model_d_4k_500m/` starts at the next threshold above the loaded counter, without backfilling. This leaves the [larger suite](../benchmarks/configs/foundation_capabilities_0097_model_d_4k_no_retrieval.json) and any pending Reasoning V2 attempts intact.

## Temporal-filter continuation (step 1,030)

The grouped convolution now requires `W_temporal` in every pair. To migrate an **idle, pre-change AdamW** checkpoint to a new staging directory, run `MINI_LLM_BACKEND=numpy .venv/bin/python -m ops.checkpoints.migrate_model_d SOURCE NEW_STAGE`. This is a one-way architecture change, not a weights-only restart. Compare the staged checkpoint with the original before publishing; retain the original independently of `.previous` rotation. The original `checkpoints/model_D.pre_temporal_step1030` needs the pre-change code (`9adbae2`). Do not migrate the current `checkpoints/model_D` again.

The original step-1,033 benchmark had unfinished work tied to different weights. Its scheduler and results are not reusable. The historical local suite `benchmarks/results/model_d_temporal_4k_500m.json` is a byte copy of the larger no-retrieval suite with only `./benchmarks/results/model_d_4k_no_retrieval_500m` replaced by `./benchmarks/results/model_d_temporal_4k_500m` (new suite SHA-256 `169b2f281fcf13b058ceebab5d3ffafc5e98af62fcd546b1a9917bdc7058108b`). Keep this file with the continuation. Never run a second trainer while `model-d-temporal-1100.service` is active or reuse a pending benchmark with different weights.

```sh
# Resume only after a clean stop; explicitly override automatic context defaults.
train_model_d --resume-from ./checkpoints/model_D \
  --log-file ./logs/model_D_temporal.csv \

  --activation-checkpoint none --dual-resolution-checkpoint-threshold 10240 --lm-head-chunk 4096

# Rolling supervised-token-weighted CE and per-source CE from logs (no model load).
.venv/bin/python -m research.model_d.readjustment logs/model_D_temporal.csv --window 10

# Only on an idle GPU and an inactive checkpoint. Uses the saved runtime settings.
CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
  .venv/bin/python -m research.model_d.temporal_probe checkpoints/model_D \
  token_shards_ensemble_32k_mixed/dclm/file_00000/val_shard_00000.bin
```

The fixed probe uses 4,092 supervised targets from the first 4,096 packed rows, excluding predictions across EOS. It reports per-pair branch and residual RMS, valid-edge fraction with `abs(tanh) > 0.99`, gradient norms and temporal-weight statistics. Timing is the median of five synchronized, warmed full-logits forward/CE/backward passes (no optimizer or peer exchange). At migration, sample CE changed **4.04426 → 4.36184**, first convolution RMS **0.62644 → 0.07830**, final residual RMS **5.03535 → 4.33774**, gradient norm **1.560 → 3.275**, median RTX 5080 time **267.7 → 259.8 ms**. These are diagnostic measurements, not a sustained speedup or a quality comparison. Steps 1,031–1,032 used automatic block replay and 8,192-row head chunks; the continuation from 1,032 restores the original production settings explicitly.

### Recovering an interrupted milestone

Model D saves the complete crossing update before a due live benchmark, even between regular saves. This includes the heterogeneous sampler and pending draws. When an interrupted event matches the loaded checkpoint, the trainer retries it **before** starting the peer or taking another optimizer step. Matching the step number alone is insufficient: supervised tokens, weights and evaluation identity must also match. Completed events are not rescored on an exact retry.

If the original crossing checkpoint is unavailable, replaying the preceding step with an uncapped peer can produce a different batch. Do not delete `pending` or reuse prior receipts. To explicitly start an independent evaluation history, keep the existing training resume command and set both options below, using a previously unused root on the first recovery:

```sh
  --benchmark-suite ./benchmarks/configs/foundation_capabilities_0097_model_d_4k.json \
  --benchmark-output-root ./benchmarks/results/model_d_4k_basic_recovery_500m
```

The suite bytes and the old results remain untouched. The new history starts at the first threshold above the **loaded** token counter. For a checkpoint at 999,679,822 tokens, all 16 basic checks run at the 1B crossing. Retain the same new root on subsequent resumes; the checkpoint also stores the override. A fresh root does not backfill earlier milestones.

## Sampling and memory policy

- Reuses Model B's fine buckets, same-source regrouping, 512-draw owner window and 32-draw peer window. The peer keeps working until the owner's finish signal and drains the already sampled group work. The grouping **window** is not an update cap. The row **budget** is reduced from Model B's 8,192 to 4,096 to retain Model D's wider FFN activations and avoid block replay. Do not import the 65K host activation offload policy into this launch.
- Weights and accumulated gradients occupy about 3.98 GiB per replica. Full offload places AdamW moments and FP32 master weights in about 7.97 GiB of pinned host memory on the owner. The default 32 MiB AdamW staging tile uses four GPU buffers (128 MiB total). `/dev/shm` is used by the peer exchange; leave sufficient space. No GPU memory is shared across replicas.
- Exact packed-document calibration at 4,096 rows gives 1,917.46 expected supervised tokens/draw. The production owner takes 262 draws; the uncapped peer's contribution is timing-dependent. Production measured about 0.97M combined supervised tokens/update, not an exact token budget.
- Expected **supervised-token** mix: DCLM 30%, FineWeb 2%, FineWeb-Edu 8%, coding 20%, math 7%, long-form/scientific 26%, and Wikipedia/Cosmopedia 7%. The manifest intentionally uses the first 20 of 100 DCLM input files. These are expected token shares, not source-draw probabilities. Keep the tokenizer and manifest fixed on resume.
- This is DCLM-inspired, not a recipe reproduction. Native Model D has pre-RMSNorm and RoPE but no per-head Q/K normalization, and the native streamed objective is masked next-token cross-entropy without a z-loss term. Neither was added.

## Production-shaped peer exchange

`--model-d-compact-peer-weights` reuses the native BF16 wire format for publishing weights, without changing FP32 gradients, AdamW masters, sampler state, or the peer profile. Pass the CLI switch when resuming an older checkpoint; an environment-only override is discarded by runtime restoration.

In four interleaved scratch runs (FP32/BF16/BF16/FP32) at 262 owner draws on the indexed mixture, the four warmed updates per arm processed the same 4,010,825 supervised tokens. Weight publication dropped from **0.699 s to 0.146 s/update**; aggregate warmed throughput rose from **27,262 to 27,701 supervised tok/s (+1.6%)**. There were no detected compiler builds. In the matched checkpoint pairs, one was bitwise equal across all 194 tensors; the other differed by one BF16 embedding element (absolute difference `4.66e-10`). A separate FP32-to-BF16 transport resume completed update 4 and retained the new setting.

`--model-d-direct-peer-grad-export` then removes an intermediate host array when the peer exports contiguous FP32 gradients. It is a synchronous, bitwise copy into the existing shared buffer, not a change to gradient weighting, validation or precision. The isolated 713M-parameter transfer on the 5070 Ti fell from **0.381 to 0.175 s**; a matched dual-GPU A/B with both warmed updates increased throughput from **28.09K to 28.24K** with compact weight transport enabled. Both flags were verified together on checkpoint resume. These bounded A/Bs do not establish a new sustained rate.

A bounded resume with both flags used the production ten-update save interval, wrote the step-10 checkpoint, and reached step 11. Steps 5–11 averaged **28.48K supervised tok/s** in the trainer's update timer and **28.14K** when charging the measured **2.82 s** step-10 save. Minimum sampled free VRAM was **1,588 MiB** on the owner and **4,627 MiB** on the peer, with no compiler builds reported in the update windows. Sampling and batch metadata preparation took about **0.2–0.3 s/update per GPU** in this indexed run. No asynchronous checkpoint or sampler change was made.

The peer's 32-draw window remains the launch setting. A single 64-draw trial improved from **28.09K to 28.37K** at the same token counts, but this was not repeated across data windows and can change the amount of work drained at the end of an update. `MINI_LLM_MODEL_D_CONSUME_FFN_CACHE=1` consumes the FFN gate/up tape in place. It preserved CUDA gradients bitwise and reduced sampled peer memory by 256 MiB in one trial, but was effectively flat on throughput (**28.09K → 28.11K**); it is not enabled in the launch command. An isolated direct FP32 attention weight-gradient accumulation probe saved only about **0.03 ms per 4K layer** on the 5070 Ti. No production attention change was made.

## Optional 4K training optimizations (bounded dual-GPU trials)

The fixed-window profile above remains the baseline. To opt into the measured alternative **replace** its `--heterogeneous-peer-config` line with the following lines in the same command (including on resume):

```sh
    --heterogeneous-peer-config ./ops/training/heterogeneous/configs/model_d_5070ti_peer_dclm_4k_pool256.json \
    --model-d-retain-conv-rows 4096 --model-d-fuse-norm-backward --model-d-consume-ffn-cache \
```

The [256/64 profile](../ops/training/heterogeneous/configs/model_d_5070ti_peer_dclm_4k_pool256.json) selects the **existing** carry-over scheduler. The initial 256 draws are a grouping pool, **not a cap**. The peer refills with 64 more as needed and stops between groups on the owner's finish signal. This supersedes normal peer window grouping. Owner accumulation stays at 262. The optimizer, supervised-token weighting and mixture stay unchanged, but the membership and size of each update change. Switching from the original profile is a deliberate scheduling change, not bitwise trajectory continuation. Expect a topology warning on transition. **Keep the pool profile on subsequent resumes:** the trainer rejects switching back to a non-pool profile while unconsumed draws are pending. Never edit out pending draws.

The three independent CLI switches override saved runtime settings. At 4,096 physical rows the first retains 64 MiB of BF16 convolution Q/K plus 60 MiB of FP32 coefficients across 16 layers. Above the limit it recomputes them. The second adds the FP32 skip gradient in RMSNorm's input-gradient kernel, not in the scale gradient. The third reuses the single-use FFN tape. Disable them with `--model-d-retain-conv-rows 0 --no-model-d-fuse-norm-backward --no-model-d-consume-ffn-cache`. These switches do not change stored parameters or inference cache formats.

Measurements on the RTX 5080 + RTX 5070 Ti used temporary runs, the indexed mixture, both transport optimizations and the 4K command's optimizer and grouping settings. First update after each launch excluded. No detected Triton/NVRTC builds in the timed windows. Results below are aggregate supervised tokens / trainer step seconds, excluding saves, validation and benchmarks.

| Comparison | Warm updates per arm | Control tok/s | Candidate tok/s |
|---|---:|---:|---:|
| Fixed window, three switches off/on, A/B/B/A | 4 | 27,848 | 27,943 |
| Fixed window vs 256/64, switches on, two starts each | 8 | 27,528 | 29,723 |
| Continuing separate runs, steps 7–13 | 7 | 28,482 | 28,512 |
| Starting from the same fixed-window step-5 checkpoint, steps 7–13 | 7 | 28,548 | 29,711 |

The three-switch trial matched 4,010,825 supervised tokens per arm and gained only 0.34%. Both matched checkpoint pairs had 194/194 identical BF16 tensors. FP32 optimizer arrays differed (449/582 bitwise identical per pair; maximum absolute difference 3.73e-9). The isolated 4K pair probe showed no clear speedup. The scheduling comparisons have different peer samples, not matched gradient trajectories. **Do not extrapolate the early 8% to sustained training.** In the common-start trial the 256/64 pool averaged 960,665 supervised tokens/update versus 980,506 fixed; including the scheduled step-10 save gave 29,511 vs 28,362 tok/s. A 512/64 pool reached 29,789 before the save but retained 278 pending draws at step 13 instead of 17. The 256/64 pooled continuation restored 23 pending draws, executed up to 281 peer draws in an update, and saved 51 pending draws at step 10. Minimum sampled free memory across the two pooled starts was 810 MiB owner / 3,143 MiB peer. These are samples, not peak allocation guarantees. The full live benchmark suite was not run in these trials.

## Second 4K trial: grouped attention, AdamW and gradient reduction

For the faster tested configuration, use the function above with the **256/64 profile and three tape switches** from the preceding section. Keep both transport flags. Add these four explicit runtime switches, including when first resuming a checkpoint that predates them:

```sh
train_model_d --resume-from ./checkpoints/model_D \
  --model-d-group-sparse-heads --model-d-group-local-heads \
  --model-d-pipeline-adamw --model-d-fused-peer-reduce
```

This invocation assumes the profile and tape lines in the function have already been replaced as described above. The four new flags do not select a pool. They are also usable with the original fixed window, but the figures below are for the pool only. Keep the peer uncapped. Disable individual switches with `--no-model-d-...`; disabling them does not change the pool or discard pending draws. The single-device optimizer pipeline requires full CUDA offload; two staging slots increase GPU staging from 128 to 224 MiB at the default 32 MiB tile. Neither device needs an additional model replica.

The sparse grid handles three heads at lengths divisible by the sampling stride, using each head's absolute phase for K, V, document IDs and gradient writes. Other shapes use the existing per-head kernels. Long and short local heads share a grid but retain their own windows. No change to RoPE, document masks, optimizer equations, model weights, or inference storage. The fused peer path keeps FP32 multiply then add and the existing rejection and retry checks.

Control = pool + tape + transports. Candidate = control + the four switches. Two scratch runs per arm, one continuation per arm, 262 owner draws, indexed mixture. Excluded the first update after every launch. Compiler tracing on both processes detected zero builds in measured windows. Times use summed trainer step seconds, not the mean of rates. Uncapped peer membership varied, so these are not identical sample trajectories.

| Warmed comparison | Updates per arm | Control supervised tok/s | Candidate supervised tok/s |
|---|---:|---:|---:|
| Two starts, steps 2–5 | 8 | 29,211 | 30,402 |
| Separate resumes, steps 7–13 | 7 | 28,552 | 30,521 |
| Combined, update time | 15 | 28,897 | 30,457 |
| Combined, including the scheduled step-10 save | 15 | 28,812 | 30,361 |

Control: 14,849,629 supervised tokens / 513.8828 s. Candidate: 14,662,975 / 481.4289 s (**+5.4%**), 15,422,544 executed rows, 95.1% supervised. At the same approximate 4.278 GFLOP per supervised token, useful projection throughput is **123.6 → 130.3 TFLOP/s**, or 129.9 for the candidate with the scheduled save. This is a projection proxy, not measured full MFU or replay-inclusive HFU. Excludes scratch shutdown saves, startup, validation and live benchmarks. The two candidate starts individually averaged 31,074 and 29,783 tok/s; do not extrapolate the faster run to sustained throughput.

The candidate resumed from step 5 with all four settings restored from checkpoint, carried in 20 pending peer draws, saved at step 10 (1.53 s) and finished step 13. Loss and gradient norms remained finite. Minimum sampled free space across candidate launches: 877 MiB owner / 2,887 MiB peer / 34,090 MiB host available; not allocator high-water guarantees. Median owner peer reduction fell from 308 to 142 ms. Owner AdamW calls averaged about 0.69–0.70 s vs 0.51–0.52 s per update by launch.

On the 5070 Ti, median isolated attention forward + backward at 1×4096 went from 1.441 to 0.898 ms, 2×2048 from 1.007 to 0.723 ms, and 4×1024 from 0.763 to 0.604 ms. The entire 4K pair with packed documents and resident FFN tape went from 16.203 to 15.612 ms. Outputs, input gradients and all eight non-norm parameter gradients matched exactly. Four FP32 RMSNorm scale gradients differed by at most 1.19e-7, also seen between baseline repeats (atomic reduction; existing rtol 2e-6, atol 2e-5).

**Not recommended by these trials:**

- `--model-d-cost-aware-grouping`: 31,170 tok/s in one four-update sample. Same owner draws, 101,924 → 72,548 padded rows but 603 → 619 launches of grouped batches. The difference is smaller than between-start variation.
- `--model-d-direct-head-wgrad`: 28.81 → 26.81 ms isolated streamed head, 30,911 tok/s in one four-update trial. This skips intermediate BF16 weight-gradient rounding and is a separate numerical experiment.
- `--model-d-local-tile-max`: 0.898 → 0.905 ms at 4K with both grids grouped. Keep the existing row-validity reduction.
- No production CUDA Graph capture. The isolated fixed-buffer graph required binding Triton to the CuPy capture stream; their default streams differed. With aligned streams it passed changed-input parity but saved only 0.012 ms per 4K interaction, using a 64.5 MiB private pool. An isolated no-document-comparison variant saved 0.057 ms on eligible 4K rows; only 58% of executed rows were in fully valid single-document batches. Neither probe changes training masks or dispatch.

## Third 4K trial: temporal Model D, backward kernels and tied head

These four optimizations are **on by default** for Model D CUDA BF16 training with `consumer-gpu` or `gpu-fast` (including `auto`). Keep the second trial's pool256/64, tape, transport, attention, AdamW and peer-reduction settings. No extra flags are needed on fresh launches or when resuming a checkpoint that lacks these settings. The first such resume can report the new runtime keys as a non-exact resume; the next checkpoint records them.

Explicitly saved settings take precedence over defaults. To re-enable a previously disabled optimization, pass its positive switch:

```sh
  --model-d-short-norm-tiles --model-d-tiled-conv-bias \
  --model-d-tuned-ffn-backward --model-d-contiguous-head-wgrad
```

Use the corresponding `--no-model-d-...` options to opt out, including on resume. Do not enable `--model-d-direct-head-wgrad` for this comparison: it takes precedence and skips the BF16 product rounding. No new weights, optimizer state, checkpoint migration, peer cap or change to sampling is required.

- Short tiles increase parallelism for the four pair RMSNorm scale gradients at 512–4,096 rows. The tiled convolution bias reduction uses a single writer per output at 1,024–4,096 rows. Both retain FP32 reductions but change summation order.
- The FFN option uses two zero-workspace cuBLASLt plans for 4,096-row private packed tiles: down input gradient and accumulated gate/up weight gradient. Requires SM120, cuBLASLt 130800, aligned contiguous operands and the existing direct and fused packed paths. Unsupported configurations retain the previous GEMMs. Public algorithm/tile/stage/split-K attributes: 21/15/12/1.
- The head computes `d_logits.T @ X` in the contiguous embedding layout rather than adding `X.T @ d_logits` into a strided transpose. This preserves the BF16 tile product before FP32 accumulation. At 4,096 rows the product plus add took 4.91 → 3.24 ms on the 5070 Ti and 4.54 → 3.02 ms on the 5080. The add previously cost about 2 ms even for 512 rows on the 5070 Ti.

**Measurement:** 713,347,840 parameters with learned temporal filters. Six independent five-update scratch launches on the indexed mixture, seed 42, 262 owner draws, uncapped 5070 Ti peer. Order A/B/B/A/C/C. Exclude update 1 per launch; sum supervised tokens and trainer update seconds across updates 2–5. No detected Triton/NVRTC builds on either process. Excludes startup, saves, validation and live benchmarks. The peer's finish signal is timing-dependent; these are not matched gradient trajectories or sustained rates.

| Configuration | Supervised tokens | Seconds | Supervised tok/s | Useful projection TFLOP/s | Min sampled free MiB (5080 / 5070 Ti) |
|---|---:|---:|---:|---:|---:|
| A: second trial settings, fresh control | 7,655,431 | 249.2091 | 30,719 | 131.42 | 932 / 3,141 |
| B: A + norm, convolution bias and FFN | 7,658,774 | 243.7403 | 31,422 | 134.42 | 1,188 / 3,141 |
| C: B + contiguous head | 7,678,638 | 243.5455 | 31,529 | 134.88 | 1,069 / 3,141 |

B improved 2.29% over A, C improved 2.64%. The C starts reached 31,665 and 31,394 tok/s; the incremental 0.34% over B is smaller than the spread between starts. C had finite loss and gradient norms, 8,071,040 executed rows (95.14% supervised), and 228–245 peer draws/update in the timed windows. Memory samples are not allocator high-water marks. Use **4.278 GFLOP per supervised token** only, excluding replay. C is 67.27% of the measured 200.5 TFLOP/s dense reference, not theoretical MFU or HFU.

**Numerics:** both tuned FFN plans ran twice on each GPU; outputs, input gradients and both accumulated gradients matched exactly. The RMSNorm and convolution reductions passed FP64 reference checks (relative L2 limits `2e-6` and `1e-6` respectively). A 5070 Ti whole-model A/C check accumulated three masked batches (1×4096, 3×1280, 2×777) from identical random weights. Losses matched exactly; 128/210 gradient tensors were bitwise equal. Maximum per-tensor relative L2 difference `4.65e-7` (limit `4e-6`), maximum absolute difference `1.86e-8`. The tied head matched exactly before embedding scatter. Repeating the unchanged input embedding scatter alone varied by up to `1.86e-9`.

**Gap to 150:** the target requires 35,063 supervised tok/s, or 3.07 s less per C update at the same token count. Peer drain, reduction and weight publication together accounted for about 1.38% of update time. In a separate all-supervised synthetic test, both GPUs concurrently ran independent complete replicas with the streamed head, accumulating gradients without AdamW or exchange. Sum of per-card rates from ten timed passes after three warmups: 1×4096 **142.07**, 2×2048 **143.84**, 4×1024 **144.86** useful projection TFLOP/s. These are diagnostics, not hard ceilings. Even those dense shapes need faster model computation. At 1×4096, backward alone took 159.1 of 237.9 ms on the 5080 and 171.5 of 256.2 ms on the 5070 Ti. Keep the FP32 attention projection gradients: on the 5070 Ti, a single BF16 QKV weight product had `1.66e-3` relative L2 error versus FP32, and a three-product decomposition took 808 vs 845 µs before charging for splitting.

## Initial bounded dual-GPU validation (140 owner draws, before DCLM indexing)

Three scratch updates and one checkpoint-resumed update used the prepared mixture and the uncapped peer. Scratch update 1 is shown separately from the warmed update estimate. Both compiler traces were active and observed no Triton or NVRTC builds in the measured update windows.

| Update | Owner draws | Peer draws | Global supervised tokens | Supervised tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 140 | 192 | 651,517 | 21,054 |
| 2 | 140 | 160 | 539,682 | 19,782 |
| 3 | 140 | 128 | 513,452 | 21,863 |
| 4 (resumed) | 140 | 160 | 576,055 | 19,683 |

Updates 2–3 averaged **526,567 supervised tokens/update** and **20.7K supervised tokens/s** (total tokens divided by total update time). This is not a sustained throughput or isolated single-to-dual scaling measurement. Training losses and gradient norms stayed finite. The scheduler test verified update 1 at `5e-7`, update 2,000 at `1e-3`, and update 100,000 at `3e-5`. The resumed run inherited the floor without passing `--min-lr-ratio`, restored the optimizer and peer checkpoint, and ran update 4 at `2e-6`.

Across scratch and resume, sampled maximum device usage was **13,997 MiB** (RTX 5080, including desktop use) and **11,176 MiB** (RTX 5070 Ti); minimum sampled free memory was **1,835 MiB** and **4,665 MiB**, respectively. Minimum sampled system `MemAvailable` was **33.8 GiB**. Samples are not allocator high-water marks. Smoke artifacts are local to `/tmp/model-d-dclm-4k-140-ieh8s2as/`. The production command was not started.
