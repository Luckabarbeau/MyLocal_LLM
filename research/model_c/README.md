# Model C: native 65K training and validation

Model C is available as `train_model.py --model model-c`. The tested configuration is the full default model, with batch one on each GPU, native CuPy BF16 mixed precision, FP32 gradient buffers, one host-offloaded Hybrid Muon optimizer, supervised-token-weighted gradient aggregation, and 65,536 tokens per microbatch. No Model B checkpoint, scheduler state, or launch profile was modified.

## Architecture and implementation

```text
Tied embeddings → [pre-norm signed causal convolution → pre-norm MoE(8,2)
                  → pre-norm parallel token/global attention → pre-norm MoE(16,4)] × 20
                → RMSNorm → tied vocabulary projection
```

Each of the four operators has its own residual addition. The convolution mixes the previous 15 normalized values via one signed tanh coefficient per offset, with independently projected 64-wide Q/K and a learned offset bias. The current token arrives only through the residual. Both attention branches consume the post-convolution-MoE state. The token branch keeps 16 independent Q/K/V heads of width 64, 512/4096 local windows, and stride-16 sparse history on logical layers 2–17. The global branch uses four independent 64-wide heads and eight independently trainable summaries per completed 128-token block. RoPE base is 1,000,000. Expert width and hidden width are 1024; vocabulary size is 32,768. Dimensions are configurable through `ModelConfig` (or its serialized native checkpoint config); the launch CLI selects the default preset.

| Parameters | Count |
|---|---:|
| Unique/trainable, default (zero frozen) | 1,651,741,996 |
| Expert weights (480 experts) | 1,509,949,440 |
| Router weights | 491,520 |
| Non-expert, including routers | 141,792,556 |
| Tied embedding/output weights, counted once | 33,554,432 |
| Nominal active per token, including 120 expert selections | 519,279,916 |

`mini_llm/blocks/model_c_pair.py` plugs into the canonical decoder layer loop. `dynamic_convolution.py` retains the reference and cached-token operator; `triton_dynamic_convolution.py` computes compact FP32 coefficients, offset gathers, and analytical backward without a `[T,15,1024]` intermediate. `granular_moe.py` reuses `ExpertFFN`; stable expert-major dispatch transfers all segment counts to the host once per chunk. Expert GEMMs are still separate cuBLAS calls, not grouped GEMMs. The CUDA consumer profile defaults to Triton convolution and sorted dispatch; `MINI_LLM_MODEL_C_CONV_KERNEL=reference` and `MINI_LLM_MODEL_C_MOE_DISPATCH=reference` select the comparison paths.

At 65K, pair checkpointing uses the existing `BlockReplayOffload` with two resident layer inputs and asynchronous pinned D2H/H2D replay. Backward drops the convolution tape before attention and reconstructs its inputs afterward, without rerunning the convolution expert outputs. Attention MoE replay keeps only its normalized input. Single-use tapes release MoE and global-attention intermediates before local FP32 Q/K/V gradients are allocated. The attention output weight gradients use chunked reductions, and the vocabulary loss recomputes 1024-row tiles rather than retaining all BF16 logits. **Do not inherit Model B's `--block-replay-offload-keep-layers 12` or enable full LM-logit caching at 65K.**

## Reproduce the tested 65K launch

From the repository root, with both CUDA devices available and a compatible local 32K tokenizer:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  .venv/bin/python -u -m research.model_c.probe_launch \
  --peer-device 1 --owner-microbatches 2 \
  --tokenizer token_shards_ensemble_32k_mixed/tokenizer.json
```

This invokes **the actual `train_model.py` entry point**, not a separate trainer. It generates temporary headerless packed shards, runs two updates with 65,536 tokens per microbatch, validates and saves each step, starts a new owner and peer process, restores the checkpoint, and runs a third update. It verifies the saved supervised-token count. The weights, optimizer state, and `.previous` checkpoint need temporary disk space; the peer bridge maps about 12.31 GiB total in `/dev/shm` by default. Pass `--peer-work-dir` if sizing the shared-memory filesystem differently. Outputs are temporary. `--tokens 8192` selects the 8K probe; `--before-resume-steps 1` shortens it. An independent per-device memory probe is:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/bin/python -u -m research.model_c.probe_training --tokens 65536 --steps 2
```

For a persistent run, keep the tested launch settings and point the canonical trainer at your dataset, new output paths, and a **separate Model C peer JSON**. Use the repository's Model B CUDA peer JSON as a schema reference, not as the config itself: set the peer device, work directory, maximum microbatches, and log paths for this run. The tested option set is:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 NATIVE_GPU_LOG=0 \
  .venv/bin/python -u train_model.py --backend cupy --model model-c \
  --objective ar --precision bf16-mixed --runtime-profile consumer-gpu \
  --streamed-lm-head-training --lm-head-chunk 1024 \
  --context-length 65536 --batch-size 1 --grad-accum-steps 2 \
  --gradient-accumulation-weighting supervised_tokens \
  --optimizer hybrid-muon --optimizer-offload full \
  --shard-dir "$SHARDS" --tokenizer-path "$TOKENIZER" \
  --heterogeneous-peer-config "$PEER_JSON" --acknowledge-heterogeneous-fork \
  --checkpoint-dir "$MODEL_C_CKPT" --log-file "$MODEL_C_LOG" \
  --total-steps 4 --warmup-steps 0 --max-run-steps 1 \
  --val-interval 1 --val-steps 1 --save-interval 1 --log-interval 1
```

Use `--resume-from "$MODEL_C_CKPT"` with the same peer configuration for resume. The command above is deliberately bounded. A longer run or a mixed-shard source policy is a separate operating decision, not part of the smoke test.

### Weights-only upcycling

```bash
.venv/bin/python -m ops.checkpoints.migrate_model_c "$COMPLETED_MODEL_B" "$NEW_MODEL_C_WEIGHTS"
```

Use `--model model-c --init-from "$NEW_MODEL_C_WEIGHTS"` on the **first** training launch, with a different training checkpoint destination. `probe_launch --init-from` also accepts the output. The converter runs on CPU, copies independent token heads and inherited norms without averaging, zeros convolution Q and expert down matrices, expands global Q/K/V with new output slices zero, duplicates pooling columns, and maps dense FFN partitions to expert replicas with down weights scaled by four. The optimizer is fresh. Provenance records the source and inherited token count when available; training saves separate new and combined supervised-token counters. Full-size migration through the public CLI was exercised on a synthetic independent-KV Model B checkpoint; no trained user checkpoint was converted. Tiny float32 tests check logits and greedy equivalence.

Grouped uniform routing is the default for upcycled weights. `--release-model-c-routing` is an explicit one-shot transition from a grouped Model C checkpoint, not an equivalence guarantee. Evaluate the checkpoint before and after releasing it. This implementation does not schedule gradual release or pooling symmetry breaking.

## Measured results

Hardware: RTX 5080 and RTX 5070 Ti on CUDA, with CuPy 14.2.0 and Triton 3.8.0. Reported memory is sampled at phase boundaries, not a tensor-by-tensor peak trace. Device usage includes CUDA runtime and other device allocations; reserved and live CuPy allocations are distinct.

- **65K scratch, final native dual-GPU launch:** two consecutive updates with two owner microbatches and one peer microbatch each, then a third update after restore. Each update used 196,608 supervised tokens; the saved total was 589,824. Update rates were **7,636 / 9,064 / 7,669 supervised tok/s**, with synchronization and optimizer time included, but validation, checkpoint I/O and process setup excluded. Validation losses were finite at all three steps. The one-microbatch-per-worker probe logged 7,111 and 7,157 tok/s under the same optimized profile.
- **65K migration, native dual-GPU launch:** full-size BF16 weights-only initialization, update, checkpoint and resume update. With Triton convolution and reference dispatch, the two synthetic update rates were 6,684 and 6,099 supervised tok/s. This is not a trained Model B equivalence measurement.
- **65K single-device, reference convolution and dispatch:** two updates on each GPU. At the sampled backward boundary: **13.73 GiB CuPy reserved**, **9.44 GiB live** on both; total device use **14.09 GiB on RTX 5070 Ti** and **14.99 GiB on RTX 5080**. The 5080 with Triton convolution and reference dispatch used **13.70 GiB reserved** and **14.83 GiB total** at the same boundary. These are not simultaneous dual-GPU peak measurements.
- **Host memory:** the 65K probes recorded **4.50 GiB actual offloaded activations per GPU**, **12.43 GiB owner optimizer/master storage**, and about **21.8 GiB single-process peak RSS** for the full owner probe. The peer uses no optimizer state. The initial BF16 parameter and FP32 gradient buffers account for approximately **3.08 + 6.15 GiB** per replica, excluding workspaces.
- **Shorter original full-size probes:** 1K on the 5070 Ti (AdamW) and 8K on both GPUs, then 16K and 32K on the 5080 (Hybrid Muon); sampled pool reservations were approximately **9.65 / 11.15 / 11.49 / 13.71 GiB**, respectively. These probes preceded the final lifetime and convolution optimizations; they are not a comparison of final policy across lengths.

### Operator measurements (RTX 5070 Ti, BF16)

Means from five launches per phase after warm-up, measured with synchronized phase boundaries. Compilation is excluded; compilation time was not separately measured. Convolution backward includes parameter and input gradients.

| Tokens | Reference forward/backward (ms) | Triton forward/backward (ms) |
|---:|---:|---:|
| 512 | 0.929 / 2.713 | 0.104 / 0.302 |
| 1,024 | 0.911 / 2.718 | 0.098 / 0.305 |
| 4,096 | 1.765 / 3.440 | 0.107 / 0.423 |
| 8,192 | 5.505 / 8.768 | 0.135 / 1.008 |
| 16,384 | 12.527 / 19.181 | 0.243 / 2.002 |
| 32,768 | 25.072 / 38.538 | 0.502 / 4.015 |
| 65,536 | 50.253 / 76.996 | 0.989 / 7.940 |

At 4,096 tokens with top-4, sorted dispatch reduced the complete reference expert-path forward/backward from **5.01/17.19 ms to 4.57/16.76 ms** at 16 experts and from **8.08/26.30 ms to 6.92/22.49 ms** at 32 experts. This microbenchmark is not a matched Model B throughput comparison.

### Numerical checks

Small-model CPU tests cover float64 convolution and MoE directional derivatives, masked convolution, stable ties, chunk/dispatch equivalence, ordering, FP32 pair checkpoint replay, AdamW updates, weights-only checkpoint publication, migration logits, and packed decode/prefill. CUDA tests compare Triton output, input and all convolution parameter gradients against the CuPy reference; observed relative L2 errors were at most **2.12e-7 (FP32)** and **1.78e-7 (BF16)**. A two-row packed CUDA BF16 decode probe differed by **0.015625 maximum absolute logit error** and **0.00147 relative L2**, with identical greedy predictions.

```bash
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/test_model_c.py tests/test_model_c_triton_convolution.py \
  tests/test_matrix_pool_dual_resolution_0102o.py tests/test_model_b_independent_kv.py \
  tests/test_sparse_stride_history_0102z.py tests/test_runtime_defaults.py \
  tests/test_heterogeneous_production.py

CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m pytest -q \
  tests/test_model_c_triton_convolution.py
```

## Remaining work and operating limits

The bounded native 65K train/validate/save/resume path is demonstrated. This does not qualify arbitrary batch sizes, sustained mixed-shard workloads, real-data convergence, or the published live benchmark suites. No matched Model B rerun was performed. The sustained throughput targets are not met by the measured fixed 65K probes. Remaining optimizations include grouped expert GEMMs, tighter attention-grad workspace reuse, and a measured comparison of pair replay against offloading individual convolution/attention boundaries. Other unimplemented experimental features include auxiliary router losses, new-component and partial-tensor freezing, selective gradient offload, automated routing-transition studies, and component-level production telemetry. Cached prefill uses the existing incremental dual-resolution path rather than a specialized parallel prefill for Model C.
