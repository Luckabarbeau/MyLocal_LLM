# Model D: native dense hybrid baseline

`model-d` initializes from scratch with the existing 32K tokenizer. It repeats grouped causal convolution → packed dense SwiGLU → independent-KV local/sparse attention → packed dense SwiGLU 16 times, each behind its own pre-RMSNorm and residual addition. It has no summary pooling and no router. The convolution mixes 15 previous valid positions; the residual supplies the current position. RoPE uses document-relative positions; sparse sampling uses absolute indices within each packed row (phases 4, 9 and 15 modulo 16), matching Model B's indexing convention. A sparse head includes its current token when it matches the phase, has no recent-token exclusion, and returns zero if it has no valid keys. Attention and FFN residual-output matrices initialize with `init_std / sqrt(64)`; the convolution uses normally initialized Q/K and zero bias without a zero-output override.

The instantiated model has **713,102,080 unique trainable parameters**, including 603,979,776 dense FFN parameters. Embedding/unembedding share one parameter. Useful projection arithmetic is about **4.278 GFLOP per processed token** for forward and backward, excluding attention interactions, replay, or padding. BF16 weights plus FP32 gradients occupy **3.985 GiB** by element count. Packed gate/up, attention Q/K/V, and convolution Q/K have one stored weight each; Hybrid Muon splits their logical columns before Newton–Schulz and applies decay once to the physical weight.

## Validation so far

- The CPU suite checks grouped convolution and packed attention gradients, packed SwiGLU, logical Muon updates, pair order, resident versus replay gradients, configuration round-trip, and incremental versus full-sequence logits.
- Full-size standalone **RTX 5070 Ti**: 65,536 synthetic rows, resident pair-input checkpoints, streamed 4,096-row loss, full CPU optimizer offload, finite loss and gradients, and one completed optimizer update. Sampled CuPy live/reserved and device-used memory were **8.399/9.988/10.308 GiB** after body forward and **4.149/11.402/11.726 GiB** after the update. The optimizer reported **5,839,315,968 bytes** of host offload state. These are stage samples, not a peak-live measurement.
- Native heterogeneous **RTX 5080 owner + RTX 5070 Ti peer**: one 65K microbatch on each device per update, fully supervised temporary shards, standard validator and saver. Scratch step 1 reported **9,156 supervised tok/s**, saved, and validated at loss **10.6028**. Exact resume restored owner optimizer state and peer synchronization, completed step 2 at **8,903 supervised tok/s**, saved, and validated at loss **10.6003**. Neither update was screened for compilation or intended as a sustained throughput measurement. The checkpoint and temporary shards were removed by the acceptance harness.

## Native launch baseline

Use a new checkpoint directory and a compatible 32K tokenizer. For the bounded acceptance baseline below, use local shards, not an active training directory. The peer profile should select the second CUDA device and set `batch_size: 1`, `context_length: 65536`, `max_microbatches: 1` and `warmup_microbatches: 0` for this bounded test. Use a dedicated peer work directory and log file. For single-GPU execution omit `--heterogeneous-peer-config` and `--acknowledge-heterogeneous-fork`. Resume with the same launch settings and `--resume-from "$CHECKPOINT"`; Model D does not accept weights-only `--init-from`.

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 NATIVE_GPU_LOG=0 \
  .venv/bin/python -u train_model.py --backend cupy --model model-d \
  --objective ar --precision bf16-mixed --runtime-profile consumer-gpu \
  --context-length 65536 --batch-size 1 --grad-accum-steps 1 \
  --streamed-lm-head-training --lm-head-chunk 4096 \
  --gradient-accumulation-weighting supervised_tokens \
  --optimizer hybrid-muon --optimizer-offload full --total-steps 4 --warmup-steps 0 \
  --val-interval 1 --val-steps 1 --save-interval 1 --log-interval 1 --max-run-steps 1 \
  --shard-dir "$SHARDS" --tokenizer-path "$TOKENIZER" \
  --checkpoint-dir "$CHECKPOINT" --log-file "$TRAIN_LOG" \
  --heterogeneous-peer-config "$PEER_CONFIG" --acknowledge-heterogeneous-fork
```

## GPU efficiency: matched mixed-length trials

All mixed trials used fine buckets, owner presampling, the existing 32-draw peer window, same-source regrouping, the streamed vocabulary head and supervised-token weighting. The timed updates had zero observed Triton or NVRTC builds. Throughput is total supervised tokens divided by total timed-update seconds. For continuity with earlier reports, the useful projection proxy multiplies supervised tok/s by **2.25 GFLOP/token** for B or **4.278 GFLOP/token** for D. It does not count attention interactions, padding or activation replay as useful work. Dividing by the combined **200.5 TFLOP/s** rated dense BF16/FP32 Tensor Core peak gives a projection-only percentage, not full MFU or HFU.

| Setup | Owner/peer draws | Updates | Supervised tok/s | Useful projection TFLOP/s |
|---|---:|---:|---:|---:|
| Model B, matched small-window control | 128/128 | 2 | 31,139 | 70.1 |
| Model D, offset-wise convolution | 128/128 | 2 | 9,863 | 42.2 |
| D + grouped Triton convolution | 128/128 | 2 | 15,357 | 65.7 |
| D + resident activations through 8,192 physical rows | 128/128 | 2 | 16,368 | 70.0 |
| D + retain convolution tape during pair replay | 128/128 | 2 | 17,918 | 76.7 |
| Model B, matched first large-window update | 512/640 | 1 | 40,639 | 91.4 |
| D + direct FP32 FFN weight-gradient accumulation, first large-window update | 512/640 | 1 | 21,590 | 92.4 |
| Same D, next two large-window updates | 512/544 | 2 | 21,024 | 89.9 |

The matched 512/640 updates covered **3,684,796 supervised tokens** each in **90.67 s (B)** and **170.67 s (D)**. D led on useful projection work by **about 1%** on that one update, and by **9.4%** on the smaller matched window. The 512/544 continuation has no matched B control here. Neither comparison establishes a sustained lead over the fastest historical B production runs; the 512-draw run also does not isolate the end-to-end contribution of direct accumulation from the window change.

- **Grouped convolution:** reuses the scalar Model C mask helper with compact FP32 `[B*T,15,G]` coefficients and gather-based backward. On the 5070 Ti, interleaved synthetic 65K forward/backward medians improved **10.784 → 6.679 s** at the same pair-checkpoint policy. After tuning, convolution forward and backward scopes together took about **251 ms of 6.52 s** at 65K. Set `MINI_LLM_MODEL_D_GROUPED_CONV_TRITON=0` to use the retained oracle.
- **Residency:** `--dual-resolution-checkpoint-threshold 8192` means *physical microbatch rows* for D, including grouped padding. `MINI_LLM_MODEL_D_RETAIN_REPLAYED_CONV=1` keeps only the current pair's reconstructed convolution tape while attention backpropagates. A 16K full-residency synthetic trial reserved **13.93 GiB** before optimizer/driver overhead; it was not adopted. An 8K FFN tile saved less than 1% at 65K while reserving more GPU memory, so the FFN tile stays at 4K.
- **FFN down projection:** fresh 8,192-row measurements gave **0.667 ms** for 4K-width down-forward on the 5080, versus the archived **1.132 ms**. D's 6K-width down-forward took **1.024 / 1.077 ms** (5080/5070 Ti); switching to direct cuBLAS or a transposed weight layout gave no consistent benefit. `MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD=1` is a separate optimization: it uses cuBLAS FP32 accumulation and `beta=1` directly into the persistent gradient. At 4,096 rows it reduced the 5070 Ti gate/up weight gradient from **1.215 to 1.109 ms**, and the down weight gradient from **0.582 to 0.531 ms**, with no extra BF16 gradient rounding. This option and the replay-tape retention remain opt-in.

To reproduce the optimized mixed-window trial, run the existing comparison harness (on idle, distinct GPUs and a read-only local data mix):

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MINI_LLM_MODEL_D_RETAIN_REPLAYED_CONV=1 MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD=1 \
  .venv/bin/python -u -m research.model_c.benchmark_mixed --model model-d \
  --data "$SHARDS" --peer-device 1 --shape-bucket fine --draws 512 --peer-max-draws 640 \
  --model-d-resident-rows 8192 --settle-updates 1 --steps 2 --require-warm --timeout 720
```

## RTX 5070 Ti: single-GPU optimization and 65K acceptance

Run tuning and full-pipeline comparisons on the 5070 Ti without a peer. The native trainer still uses fine buckets, 512-draw owner presampling, same-source regrouping/compaction, the streamed vocabulary head and full CPU optimizer offload. The harness fingerprints the grouped inputs, targets, masks and valid lengths. `--match-log` checks the fingerprints and counts against a reference log; `--require-warm` rejects observed Triton or NVRTC builds during timed updates. A single-GPU run traces only the training process.

| Setup | Timed updates | Supervised tok/s | Useful projection TFLOP/s | Fraction of 87.9 TFLOP/s |
|---|---:|---:|---:|---:|
| Model B, production-style replay | 2 | 20,691 | 46.6 | 53.0% |
| Model D, tuned below | 2 | 11,283 | 48.3 | 54.9% |

Both timed runs used the same **3,659,064 supervised tokens** in **3,856,688 grouped rows**, after one settling update. Neither timed run compiled kernels. Model D led the useful projection proxy by **3.7%** in this comparison, not in raw tokens/s. These are matched, bounded results, not full MFU/HFU or a claim about sustained dual-GPU throughput.

- `MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD=1`: the existing fused SwiGLU backward writes the packed gradient directly; a private replayed projection can be overwritten after its down weight-gradient consumer. At 4,096 rows on the 5070 Ti, complete FFN backward changed from **5.217 → 4.882 ms** with replay and **4.139 → 3.798 ms** with resident projections. Both CUDA paths matched the original gradients bitwise in focused tests.
- `MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB=1024`: retain up to 1 GiB of exact post-convolution FFN residuals for the deepest pairs. This skips replay of the convolution FFN's output while still reconstructing its backward tape. It uses the ordinary replay path if host offload or segmented replay is active. On a warmed synthetic body-only comparison, **16K improved 1.496 → 1.374 s** (16 retained checkpoints), and **65K improved 6.101 → 5.978 s** (four retained checkpoints).
- `MINI_LLM_MODEL_D_TUNED_SPARSE_KV=1`: reuse the existing sparse K/V backward kernel with one pipeline stage and 16 key columns through 16K, then 32 columns. The three sparse backward calls on the 5070 Ti changed from **3.342 → 1.074 ms at 8K** and **28.370 → 12.523 ms at 65K**. The isolated gradients matched the existing schedule; focused CUDA parity also covered packed documents. Models B and C keep their existing schedules.

The tuned single-GPU setup also completed two 65,536-token train/validate/save updates on temporary shards and an exact resumed third update. Resume restored all five tuning flags, even when omitted from the launch environment. Sampled device use reached **12.37 GiB** (**12.05 GiB CuPy reserved**) on the profiled scratch update, and **12.34 GiB** after resume. These are stage samples, not true allocation peaks. The profiled 65K update spent **2.57 s in combined FFN backward**, **0.92 s in attention backward**, and **0.45 s in convolution forward/backward**. Scopes can include replay and should not be summed with their parent scopes.

Reproduce the mixed run with PCI bus device order (`1` was the RTX 5070 Ti on the tested host; verify the local GPU mapping):

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -u -m research.model_c.benchmark_mixed --single-gpu --model model-b \
  --data "$SHARDS" --shape-bucket fine --draws 512 --settle-updates 1 --steps 2 \
  --require-warm --timeout 430 --keep-log /tmp/model-b-5070ti.log

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MINI_LLM_MODEL_D_RETAIN_REPLAYED_CONV=1 MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD=1 \
  MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD=1 MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB=1024 \
  MINI_LLM_MODEL_D_TUNED_SPARSE_KV=1 \
  .venv/bin/python -u -m research.model_c.benchmark_mixed --single-gpu --model model-d \
  --data "$SHARDS" --shape-bucket fine --draws 512 --model-d-resident-rows 8192 \
  --settle-updates 1 --steps 2 --require-warm --timeout 620 \
  --match-log /tmp/model-b-5070ti.log --keep-log /tmp/model-d-5070ti.log
```

## Remaining production work

- Quantify actual peak-live memory, attention interactions, and replay-inclusive hardware work. The largest remaining optimization opportunity is the FFN backward/tape path, followed by attention backward. Current results do not establish a hardware efficiency limit.
- Inference uses compact per-connectivity caches and a sequential token-loop prefill, which supports successive prompt chunks but is not an optimized parallel prefill. Automatic per-row EOS reset is not supported for Model D; reset the state between independent prompts.
- These runs do not establish learning quality per GPU-hour or the proposed 120–130 useful projection TFLOP/s target.
