# Model D: from-scratch 4K DCLM-enriched launch

Run from the repository root. The RTX 5080 owns AdamW and publishes updated weights; the RTX 5070 Ti accumulates gradients on a separate replica. The [peer profile](../ops/training/heterogeneous/configs/model_d_5070ti_peer_dclm_4k.json) uses this host's CUDA UUIDs and **has no draw cap**. Check the UUIDs and device availability with `nvidia-smi -L` before launch. Keep the peer profile and dataset manifest unchanged on resume. Use separate output paths from Model B and from any smoke run.

Both Model D peer profiles inherit the owner's `--context-length` despite the `4k` filenames. No peer edit is needed. For a deliberate 4K → 8K transition, keep the same profile and dataset and use `--context-length 8192 --allow-nonexact-resume`. Once the checkpoint records the new context, omit `--allow-nonexact-resume` for ordinary resumes. The 256/64 pool retains pending windows at their original offsets and lengths; only fresh draws use the larger sampling limit. Shrinking context with pending draws is rejected.

The 4,096-token short-batch budget can stay unchanged: longer windows run alone. Tokens per update can change even at 262 owner draws. The 4K trials below do not establish 8K VRAM headroom on either GPU.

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

### 8K training with synthetic retrieval and natural text

For the 8K run, replace only the `--benchmark-suite` argument with `--benchmark-suite ./benchmarks/configs/foundation_capabilities_0097_model_d_8k.json`. Do not override the output root with a previous run's path. Switch at a clean resume with no unfinished benchmark event. The new suite starts at the next 500M supervised-token crossing and writes to `benchmarks/results/model_d_8k_500m/`. The original evaluation windows are unchanged. `generation_quick` now compares greedy, top-k and shared-prefix lookahead on the same five prompts. Existing 8K runs keep their command and next saved threshold; finish any pending event before updating.

`long_retrieval_0097` uses the original eight synthetic project/word facts with two deterministic associations each at 1,000, 4,000, 8,000, 16,000, 24,000 and 32,000 tokens from fact end to query end (96 forward passes). At each distance it covers all 16 source positions modulo the sparse stride. It projects only the last hidden state. The exhaustive and counterfactual checks remain disabled.

[`natural_smoke`](natural_long_context.md) scores the same 128 target tokens in each of nine v1 documents at 4,096, 8,192 and 65,536 tokens of input (27 forward passes). Compare domain-balanced `natural_unknown_ce_4096`, `natural_unknown_ce_8192` and `natural_unknown_ce_65536` in `metrics.csv`. Training overlap is unknown. No standard, full or expanded v2 run is scheduled. This small sample still requires a 65,536-token forward pass; evaluation beyond the training window measures extrapolation, not a change in training context.

In `metrics.csv`, compare `retrieval_ce_8000` (mean negative log probability of the correct answer token over the **full vocabulary**, in nats; lower is better), `retrieval_accuracy_8000` (four choices; chance 25%) and `retrieval_vocab_top1_8000` (full-vocabulary rank 1). Replace `8000` with the desired distance for the other columns. CE is not averaged over filler. Each accuracy changes in increments of 1/16; use multiple milestones to assess trends. The event also includes `report.html`, `retrieval_by_case.csv` and `result.json`.

## Bounded restart on failure (Linux, existing checkpoint only)

Use `train_model.py` directly. Append `--max-restarts 3 --restart-delay 60` to your **full working resume command**. No wrapper, separator or extra trainer process is needed. For the optimized 262-draw run, first use the [256/64 profile and tape switches](#optional-4k-training-optimizations-bounded-dual-gpu-trials) in the function above, then:

```sh
train_model_d --resume-from ./checkpoints/model_D \
  --model-d-group-sparse-heads --model-d-group-local-heads \
  --model-d-pipeline-adamw --model-d-fused-peer-reduce \
  --model-d-fused-gate-up --model-d-fused-down-swiglu --model-d-fused-temporal-grad \
  --max-restarts 3 --restart-delay 60
```

Keep `--activation-checkpoint none --dual-resolution-checkpoint-threshold 10240 --lm-head-chunk 4096` from the full function. Block replay retains fewer activations but costs an extra forward pass. A same-context, same-backend Model D resume with inherited automatic runtime now respects saved overrides; explicitly requesting automatic configuration still recalculates defaults before applying explicit flags.

- Restarts are off by default. A positive limit requires matching `--resume-from` and `--checkpoint-dir` and a separate `--log-file`. The example allows three additional attempts, waiting 60 seconds each. The budget is per invocation and is never saved in the checkpoint.
- On an exception during training or final saving, the trainer closes its peer and streaming cache, checks the checkpoint, then replaces its own interpreter via `execve` (same PID, fresh Python/CUDA state, identical arguments). The native loader restores the latest published checkpoint; unsaved steps may be replayed and CSVs are not trimmed. Missing or damaged metadata, setup or cleanup errors, intentional stops, hangs and hard process crashes are not retried. No device reset or power changes.
- With `--log-file ./logs/model_D.csv`, `logs/model_D.restarts.jsonl` records UTC events, attempts, PID, step and best-effort recent kernel watchdog/Xid messages. `logs/model_D.stderr.log` appends failure tracebacks. Peer output stays in its configured log. The sibling `.supervise.lock` excludes other retry-enabled trainers, not a second ordinary launch.

### December 15–16 watchdog investigation

The recorded 7 s Xid 8 timeouts were on PCI `02:00` (peer, 23:02:12), `04:00` (owner, 23:38:59) and `04:00` (owner, 09:33:57 the next day; step 4726, last recorded save 4720). The first followed the fourth/fifth trial files' modification time by 9m35s. This is correlation, not proof of the loaded code or a particular faulting kernel. The last error surfaced during a GPU-to-host RoPE validity check; asynchronous errors can surface after the faulty launch. No corresponding thermal slowdown or hardware power-brake counter increment was observed. The last timeout recurred with the lower peer power setting and stock owner clocks reported by the operator.

Static review found no definite out-of-bounds access or overlap in the aligned fused FFN tiles, temporal gradients, direct GEMMs or compact QKV path. Grouped convolution now routes `_delta`, `_qk_grad` and `_temporal_partials` through the same CuPy current-stream launcher as the fused temporal producer. The launcher pads 1D and 2D grids to the three dimensions required by Triton 3.8's compiled launcher and preserves 3D grids. The previous grid handling predicts a host indexing error, not a timeout. Neither issue is confirmed as the Xid cause: no nondefault model compute stream was established for the failed runs; AdamW's copy streams have event dependencies.

For an approved, isolated endurance control, keep power, topology, shapes, optimizer and data policy fixed. Disable the seven fourth/fifth trial switches **and** `--no-model-d-tuned-ffn-backward` (the existing switch now covers 17 row counts instead of one). This is a conservative control, not a bitwise rollback. Compare time to first Xid over comparable GPU-hours, with automatic retries disabled for the measurement. Record the last completed phase/shape per worker; short parity tests cannot establish endurance. Do not run the experiment against active production paths.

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

### Low VRAM headroom on the desktop GPU

For a controlled launch, prefix the **full** resume command with `MINI_LLM_GPU_MEMORY_TRIM_BELOW_MIB=1024` and keep `--gpu-memory-audit`. The environment setting defaults to `0` (off); it is inherited by the peer unless overridden in its environment. It is not a hard pool limit. The example threshold is below the observed normal ~4 GiB free and above the low-headroom episodes (<512 MiB).

The guard checks driver-free bytes after successful updates on each GPU, not during forward/backward. The owner also checks around the Model D pending-benchmark resume check, at training entry, after validation/checkpointing and after the live suite. Below the threshold, it asks CuPy to release idle device blocks once and measures the result. `still low` means headroom was not restored; live arrays, split blocks with live siblings and other GPU users can limit recovery. The guard cannot prevent a peak OOM inside an update or evaluator. Do not combine it with periodic trims for the initial comparison: a scheduled trim takes precedence.

Compare `before_benchmark_resume_check`, `after_benchmark_resume_check`, `before_training`, `before_live_benchmark`, `after_live_benchmark` and the next `after_training_step` rows in the existing `.gpu_memory.csv`. A `_pressure_trimmed` row is the immediate post-trim reading; compare **reserved** and **live** deltas separately from driver-free bytes. Console audit lines include UTC. With the guard off, `MINI_LLM_GPU_MEMORY_AUDIT_TRAIN_INTERVAL=1` plus `--gpu-memory-audit` collects owner update samples without pressure trims. Checks synchronize at boundaries; pool rebuilding can cost time. Neither setting changes an already running interpreter.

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

The [256/64 profile](../ops/training/heterogeneous/configs/model_d_5070ti_peer_dclm_4k_pool256.json) selects the **existing** carry-over scheduler. The initial 256 draws are a grouping pool, **not a cap**. The peer refills with 64 more as needed and stops between groups on the owner's finish signal. This supersedes normal peer window grouping. Owner accumulation stays at 262. The optimizer, supervised-token weighting and mixture stay unchanged, but the membership and size of each update change. Switching from the original profile is a deliberate scheduling change, not bitwise trajectory continuation. Expect a topology warning on transition. **Keep the pool profile on subsequent resumes:** the trainer rejects switching back to a non-pool profile while unconsumed draws are pending. Never edit out pending draws. For an intentional mixture change, pass `--allow-nonexact-resume`: queued windows from still-active source/shard paths are retained, while draws from removed or disabled sources/shards are discarded with a warning and recorded in the peer's checkpoint history. Sampler RNG state and historical counters are preserved; pool-size and context restrictions still apply.

**Temporary coding-source guard:** supervised-token AR sampling excludes CodeNet Accepted and TACO document spans above 8,192 content tokens. Eligibility is built once per cached shard; no per-draw text decoding or content inspection is performed. First/last shard fragments are conservatively excluded so short tails of oversized documents cannot bypass the cap. Calibration uses the same eligible spans; validation and all other sources are unchanged. The first resume after this change requires `--allow-nonexact-resume`; ineligible pending peer windows are dropped with the recorded transition. This is a temporary length-only guard, not the deferred content filter.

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

## Fourth 4K trial: fused FFN and temporal gradients

Keep the third trial's settings, including the uncapped pool256/64 peer, resident tape, private cache consumption, direct FP32 FFN weight-gradient accumulation and tuned backward. The existing tuned option now covers 17 aligned buckets (2,048 through 4,096 rows at intervals of 128) on SM120 with cuBLASLt 130800. It does not force a gate/up input-gradient algorithm. These three fusions and the four fifth-trial optimizations below are **on by default** for Model D CUDA BF16 training with `consumer-gpu`, `gpu-fast` or `auto`. Keep the existing tape and transport settings; the kernels still check device, shape and tape eligibility. No additional flags are needed unless a saved setting disabled an optimization. To re-enable the three fusions explicitly:

```sh
  --model-d-fused-gate-up --model-d-fused-down-swiglu --model-d-fused-temporal-grad
```

Leave `--model-d-split-qkv-wgrad` and `--model-d-fused-ffn-tail` off. If a checkpoint enabled either, explicitly pass the corresponding `--no-model-d-...` switch. No changes to the production launcher, architecture, sampling, AdamW or live suite.

- The resident gate/up GEMM writes the BF16 tape and computes SwiGLU from the rounded values without rereading them. The down-gradient GEMM rounds `dH` to BF16 in registers and reconstructs the activation and both derivatives. Only private tapes can be overwritten. At 4,096 rows this avoids writing and rereading 48 MiB of `dH` per FFN. The aligned forward and backward fusions target SM120; unsupported paths keep the existing operators.
- The convolution backward shares the upstream × historical-input product across coefficient and temporal-filter gradients. It retains the document masks and changes FP32 temporal summation order. Eligible physical row counts are multiples of 64 from 2,048 through 4,096.

**Dual-GPU updates.** Two five-update scratch starts per arm, 262 owner draws, indexed mixture, full CPU-offloaded AdamW. Order A/B/B/A, C/D/D/C, E/F/F/E. Exclude the first update of each start. No Triton/NVRTC builds detected in timed windows. Sum supervised tokens and trainer update seconds, excluding startup, saves, validation and live benchmarks. Peer membership varies with timing. Free memory is sampled, not an allocator guarantee.

| Configuration | Supervised tokens | Seconds | Supervised tok/s | Useful projection TFLOP/s | Min free MiB (5080 / 5070 Ti) |
|---|---:|---:|---:|---:|---:|
| A: expanded aligned plans | 7,683,854 | 243.4314 | 31,565 | 135.03 | 1,065 / 3,141 |
| B: A + split QKV | 7,698,968 | 239.2515 | 32,179 | 137.66 | 1,038 / 3,141 |
| C: A + fused down and temporal gradients | 7,648,228 | 233.5717 | 32,745 | 140.08 | 1,098 / 2,885 |
| D: C + split QKV | 7,657,068 | 229.1696 | 33,412 | 142.94 | 1,053 / 3,141 |
| **E: C + fused gate/up** | **7,645,324** | **228.6957** | **33,430** | **143.01** | **876 / 3,141** |
| F: E + split QKV (experimental) | 7,663,180 | 224.7501 | 34,096 | 145.86 | 876 / 2,885 |

E is **6.03% faster** than the third trial's 31,529 tok/s; A alone is within run variation. E had 95.16% supervised density and reached 71.3% of the **measured** 200.5 TFLOP/s dense reference. This is not theoretical MFU or sustained production throughput. Only supervised tokens count at 4.278 GFLOP each; padding and replay do not. Reaching 150 requires about 35,064 tok/s or **1.33 s less per E update** at the same token count. Drain, reduction and publication together averaged about 0.465 s/update, insufficient even if completely hidden.

**Full-model checks.** With the standard QKV path and the same random weights, three accumulated masked batches (1×4096, 3×1280, 2×777) gave identical losses with all three fusions off/on. Of 210 gradients, 128 matched bitwise, including all FFN and attention projections. Maximum per-tensor relative L2 difference `1.99e-7` (limit `4e-6`), maximum absolute difference `7.68e-9`. Differences were confined to RMSNorm scales, temporal filters and the tied embedding. A separate one-update dual-GPU scratch save and one-update resume restored all three flags without resupplying them, carried over all 19 pending peer draws, advanced LR from `5e-7` to `1e-6` and advanced supervised total from 920,441 to 1,860,334. Both updates had finite loss and gradient norm. This checks continuation, not bitwise identity of timing-dependent peer workloads.

**Experimental split QKV.** The inverse-RoPE kernel emits a BF16 high part and BF16 residual. Two BF16 products accumulate into FP32 `dWqkv`; `dX` still uses the original high part. Input gradients matched for fixed inputs, but weight gradients differed by `4.47e-6` relative L2. Against sampled FP64, split error was about `4.41e-6` versus `3–4e-7` standard. In a three-update matched synthetic AdamW trial, 6, 2,925 and 38,327 BF16 QKV elements differed after successive updates. By update 3 the maximum layer QKV gradient relative difference was 0.03956 and maximum loss difference `4.97e-4`. No quality equivalence established. F is not a drop-in precision-preserving speedup.

**Model-only diagnostic, E.** Concurrent independent complete replicas, random fully supervised inputs, streamed head and accumulated gradients. CUDA events, three warmups then ten passes per shape. Combined rate is the sum of per-card rates from median total times; stage medians need not sum to the total. No optimizer, sampling or exchange. These figures do not demonstrate 150 TFLOP/s in training.

| Shape | 5080 forward / head / backward / total ms | 5070 Ti forward / head / backward / total ms | Combined useful TFLOP/s |
|---|---:|---:|---:|
| 1×4096 | 57.48 / 8.70 / 137.64 / 203.82 | 67.31 / 10.04 / 160.44 / 237.79 | 159.66 |
| 2×2048 | 56.88 / 8.70 / 135.56 / 201.14 | 66.72 / 10.04 / 158.36 / 235.13 | 161.64 |
| 4×1024 | 56.45 / 8.70 / 134.17 / 199.32 | 66.58 / 10.09 / 157.49 / 234.16 | 162.74 |

**Irregular FFN tails, not recommended yet.** `--model-d-fused-ffn-tail` extends the enabled FFN fusions to irregular 2,048–4,096 row counts, masking the final 64-row tile as needed. It does not round up weight-gradient reduction lengths or add cuBLASLt descriptors. Both cards passed exact output, tape, input-gradient and repeated weight-gradient checks. Replaying eligible compacted shapes with synthetic indices reduced isolated FFN time 9.4% on the owner and 9.7% on the peer. But a fresh E/tail/tail/E comparison (eight warm updates each, no detected builds) measured **33,404 vs 33,235 tok/s** (142.90 vs 142.18 TFLOP/s). Both arms had 4,116,408 owner supervised tokens, but the peer contributed 3,535,228 vs 3,621,922. Do not infer an end-to-end win.

A separate instrumented pair of starts gave 33,489 vs 33,639 tok/s over three warm updates each. Across the same 453 owner shapes, 54 eligible batches fell from 9.227 to 8.769 s, while 251 unchanged 4,096-row batches rose from 52.105 to 52.493 s. Total owner model time fell only 82.306 → 82.249 s. This does not attribute the variation in unaffected shapes to the tail kernel. The control's backward body accounted for 54.652 s of 86.221 s of trainer time. Prioritize these common shapes over further small-tail tuning.

## Fifth 4K trial: backward kernels and synchronization

Control = fourth trial E, **standard FP32 QKV weight gradients**, no masked FFN tails. The four candidate switches below now default on under the same Model D training profiles as the fourth trial. Resuming an older checkpoint fills only missing settings and may report a non-exact runtime resume once. Saved disables remain in effect unless overridden explicitly. Use `--no-model-d-...` to disable individual optimizations, or all four below to reproduce the fourth-trial control. The positive switches are:

```sh
  --model-d-wide-down-backward --model-d-shallow-local-dq \
  --model-d-compact-qkv-dx --model-d-direct-conv-dx
```

- Eight warps instead of four in the fused down/SwiGLU backward for aligned tuned tiles. The private tape and BF16 rounding points stay the same. The existing 4K down weight-gradient GEMM was already within 1 µs of the best tested cuBLASLt plan on the 5070 Ti.
- One pipeline stage for the local query gradient on SM120 at 2,048–4,096 physical rows. The local K/V and historical kernels, document checks and attention windows are unchanged.
- Write the already BF16-rounded QKV input-gradient GEMM result straight to the BF16 input of the fused residual RMSNorm backward. The norm still reduces in FP32. This is not the experimental split weight gradient. Ordinary attention callers still receive FP32 input gradients.
- Add the dense convolution gradient to the historical-path gradient via FP32 `gemm` with `beta=1`. Restrict to the measured SM120 2,048 and 4,096 row shapes. At 3,840 rows a separate 5080 probe found a relative L2 difference of `4.36e-8`; that shape retains the separate add.

**Numerics.** On the 5070 Ti, the complete model accumulated four masked batches (1×4096, 3×1280, 2×1024, 2×777) from identical weights. All losses and projection gradients matched exactly. 144/210 tensors matched bitwise. Only norm scales and the tied embedding differed, with maximum per-tensor relative L2 `2.11e-7` (limit `4e-6`) and maximum absolute difference `1.12e-8`. Pair input gradients matched exactly on both cards at the three largest shapes.

**Model-only comparison.** Independent concurrent replicas, identical fully supervised inputs, streamed head, no optimizer or exchange. Three warmups and 12 timed passes per arm, alternating order. Medians from CUDA events. Use the same 4.278 GFLOP per supervised token as above.

| Shape | 5080 backward ms, control → candidate | 5070 Ti backward ms | Combined useful TFLOP/s |
|---|---:|---:|---:|
| 1×4096 | 137.97 → 136.53 | 161.71 → 160.07 | 158.97 → 160.06 |
| 2×2048 | 136.08 → 134.69 | 160.25 → 158.74 | 160.47 → 161.55 |
| 4×1024 | 134.66 → 133.36 | 159.16 → 157.74 | 161.73 → 162.76 |

**Complete updates.** Indexed mixture, 262 owner draws, uncapped pool256/64 peer, full AdamW offload. A/B/B/A then D/C/C/D, five updates per launch, exclude the first each time. No detected builds in measured windows. Rates use summed tokens / summed update seconds; saves, validation and live benchmarks excluded. Free space is sampled, not guaranteed.

| Arm | Supervised tokens | Seconds | Supervised tok/s | Useful TFLOP/s | Min free MiB (5080 / 5070 Ti) |
|---|---:|---:|---:|---:|---:|
| A: control | 7,645,606 | 228.8130 | 33,414 | 142.95 | 1,009 / 2,885 |
| B: four backward switches | 7,654,542 | 228.4607 | 33,505 | 143.33 | 815 / 3,141 |
| C: separate control | 7,682,839 | 231.4616 | 33,193 | 142.00 | 571 / 3,141 |
| D: switches + 6 MiB optimizer staging chunks | 7,705,928 | 231.4350 | 33,296 | 142.44 | 571 / 3,141 |

B averaged +0.27% over A, but B's starts ranged from 33,356 to 33,656 tok/s and the reversed comparison changed sign. Each arm had 4,116,408 owner supervised tokens; the peer's contribution varied. B was 95.14% supervised and still needs about 1.27 s/update at the same token count to reach 150. A separate isolated 5080 AdamW sweep found 16 → 6 MiB chunks reduced the median optimizer call from 667 to 635 ms and staging allocation from 112 to 42 MiB. D vs C cannot isolate the staging effect. Keep the 16 MiB profile for now.

**Where the two-card time goes.** Separate instrumented candidate launches, 16 MiB staging. Measured owner wall time around `synchronize_gradients`, AdamW `step` and `finish_step`. The printed `peer_drain_s` stops before export completes. Drain and reduction are **inside** the gradient sync time, not additional costs. Peer compute overlaps owner work and must not be charged again.

| Owner draws | Warm updates | Supervised/update | Update s | Gradient sync s | Publish/ack s | AdamW s | Supervised tok/s | Useful TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 262 | 4 | 960,365 | 28.743 | 0.409 | 0.163 | 0.669 | 33,412 | 142.94 |
| 524 | 3 | 1,862,351 | 54.546 | 0.384 | 0.166 | 0.670 | 34,143 | 146.06 |

At 262 draws, gradient sync included 114 ms drain, 143 ms reduction and 152 ms remaining wait/export and bookkeeping. Together with publication this is 1.99% of the update. AdamW is another 2.33%. Subtracting just sync and publication at fixed work gives a hypothetical 145.84 TFLOP/s, not 150. At 524 draws those fixed costs are amortized, but the effective batch and token count per LR step change and the owner had only 354 MiB sampled free. This is a diagnostic, not a production batch recommendation.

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
