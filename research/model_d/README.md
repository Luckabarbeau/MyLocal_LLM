# Model D: native dense hybrid baseline

[JEPA collapse investigation](JEPA_INVESTIGATION.md): loss and owner–peer audits, statistical batch size, held-out lexical control, and read-only snapshot evaluation.

## Training vocabulary audit

From the repository root, use a fresh output directory for each run:

```bash
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  .venv/bin/python -m research.model_d.vocabulary_analysis \
  --root token_shards_ensemble_32k_mixed --tokens 10000000 --holdout 1000000 \
  --output research/model_d/artifacts/vocabulary/pilot
```

Only `train_shard_*.bin` payloads are read. Discovery samples complete document-first windows up to `--context` (default 65536), stratified by target supervised-token share. Counts are for sampled input tokens, not a transcript of past updates. Whole windows overshoot quotas; rates per million reweight each source by its manifest share divided by its actual sample size. Distinct spans are shard-local document fragments, not deduplicated works. The holdout excludes discovery spans and shard edges, not duplicate content across independent files. Neither benchmark data nor validation shards are sampled.

`word_frequency.csv` preserves case and one optional preceding space. It reports repeated lexical surfaces (at least two spans, up to 64 characters, ignoring window edges and digit-led terms). Identifier and math categories are heuristics, not parsers. `vocabulary_candidates.csv` ranks multi-token surfaces occurring in at least five spans by frequency × (standalone BPE length − 1). This is an estimate, not an additive compression guarantee. `trial_id` identifies the subset tested as direct two-piece, single-pretoken merges in a temporary in-memory BPE. `vocabulary_efficiency.json` compares actual counts after re-encoding the same decoded holdout windows under both tokenizers. No vocabulary or weights are saved. The text sample is separate: only provenance- and hash-verified USGPO training bills marked Public Domain are exported, with byte offsets and source links (`--bills 0` disables it). Keep these local outputs out of Git.

`model-d` initializes from scratch with the existing 32K tokenizer. It repeats grouped causal convolution → packed dense SwiGLU → independent-KV local/sparse attention → packed dense SwiGLU 16 times, each behind its own pre-RMSNorm and residual addition. It has no summary pooling and no router. The convolution mixes 15 previous valid positions; the residual supplies the current position. RoPE uses document-relative positions; sparse sampling uses absolute indices within each packed row (phases 4, 9 and 15 modulo 16), matching Model B's indexing convention. A sparse head includes its current token when it matches the phase, has no recent-token exclusion, and returns zero if it has no valid keys. Attention and FFN residual-output matrices initialize with `init_std / sqrt(64)`; the convolution uses normally initialized Q/K and zero bias. Each pair has its own signed `W_temporal[15,1024]` trained by AdamW without decay. For each valid offset j and channel c the update adds `tanh(q_t · k_(t-j) / 4 + bias[j,g]) * W_temporal[j,c] * U[t-j,c] / sqrt(15)` using the channel's group g. Depth scaling is only the initial value `1/sqrt(4*n_layers)` (0.125), never a second multiplier. Older Model D checkpoints require offline migration; historical throughput measurements below predate the temporal filters.

Native inference processes fresh multi-token prompts in parallel on NumPy and supported CUDA BF16 models. Each pair retains a convolution tail, windowed K/V rings and stride-selected sparse K/V. Only the last prompt row needs the final pointwise FFN. Eager inference batches appended projections and FFNs; the CUDA graph advances appended chunks one token at a time.

The instantiated model has **713,347,840 unique trainable parameters**, including 245,760 temporal weights and 603,979,776 dense FFN parameters. Embedding/unembedding share one parameter. Useful projection arithmetic is about **4.278 GFLOP per processed token** for forward and backward, excluding attention interactions, replay, or padding. BF16 weights plus FP32 gradients occupy **3.986 GiB** by element count. Packed gate/up, attention Q/K/V, and convolution Q/K have one stored weight each; Hybrid Muon splits their logical columns before Newton–Schulz and applies decay once to the physical weight.

## Paired semantic training on the RTX 5070 Ti

2026-12-20, `cc0a33d` plus working-tree JEPA changes, one 16 GB RTX 5070 Ti,
driver 580.196.11, CuPy 14.2. See [paired training controls](../../docs/model_d_jepa.md).
The baseline bottlenecks were decoder replay, padding and optimizer transfers,
not semantic attention. The first 1,024 real pairs contain 87,200 supervised
tokens; separate rows execute 259,264 rows vs 106,496 with stride-16 packing.
For the shorter matched timing below the corresponding counts were 32,832 →
14,080, with 11,776 FFN rows after alignment. Prewarm observed the first FFN
receiving 2,688 / 2,944 / 3,328 / 2,816 rows and all 16 split checkpoints per
microbatch on the device path. Full-offload resident execution retained no
split checkpoints.

### Matched complete updates

Native 713M Model D, 65,536 architectural context, 4,096 view limit, BF16 mixed,
AdamW LR 1e-6, clipping 1, seed 42, three semantic reads, 32 pairs/microbatch.
Each fresh process prewarmed both updates, then timed the same two batches of
microbatches, synchronizing at update boundaries. No timed Triton/NVRTC builds.
Compare the total supervised tokens divided by summed wall seconds, not padded
capacity or mean step rates. Includes objectives, gradient accumulation, clipping,
optimizer and refresh; excludes pair reading/assembly, validation and saves.
The harness verifies raw pair IDs, token hashes, membership, order, and settings.
Ranges show separate runs, not confidence intervals. The two-step control has
128 pairs and 11,441 supervised tokens (accumulation 2).

| Change from control | Supervised tok/s |
|---|---:|
| Reference, separate rows, replay, full host offload | 1,279–1,283 |
| Consumer profile alone | 3,158–3,160 |
| Profile + packing, replay, full offload | 5,279–5,288 |
| Profile + packing, resident, full offload | 6,147–6,151 |
| Same with 4K backing bucket | 6,150–6,151 |
| Profile + packing, block replay, device AdamW | 8,417–8,441 |
| Same + 256 MiB split replay (single exploratory trial) | 9,190 |
| Final compact, ordered, resident + bucket, full offload | 6,376–6,399 |
| Final compact, ordered, split replay, device AdamW | **9,904–9,911** |

Mean CUDA event ms/update, reference → final device (representative runs):
body forward 645 → 112, backward including replay 2,957 → 316, CE 142 → 20,
semantic forward/backward 1.45/3.90 → 1.43/3.89, optimizer including staging
701 → 102. Events are not the entire wall interval. Fusing or redesigning the
semantic head would not resolve the original bottleneck.

| Accumulation | Supervised tokens / pairs in two updates | Device + split tok/s | Full offload + resident tok/s |
|---:|---:|---:|---:|
| 2 | 11,441 / 128 | 9,904–9,911 | 6,376–6,399 |
| 8 | 43,194 / 512 | 11,661–11,688 | 11,147–11,186 |
| 32 | 175,462 / 2,048 | 12,315–12,316 | 14,029–14,067 |

Final placement trials alternated order (ABBA). Compare **within** a row only:
accumulation changes update semantics. At 32, saving ~1,130 ms of replay in
backward more than offsets ~405 ms extra optimizer time. This motivates switching
placement at 32, not increasing accumulation or claiming a measured crossover
at intermediate sizes. No dual-GPU or subsequent CE learning claim.

### Memory, correctness and rejected choices

At accumulation 2, instrumented warmup peak live MiB / post-update live / reserved /
driver free / pinned optimizer: device 13,058 / 12,295 / 13,376 / 2,135 / 0;
full offload 9,834 / 4,238 / 10,735 / 4,721 / 8,197. Driver samples are not peaks.
Without the backing bucket, uncompressed resident reservation reached 14,338 MiB
vs 10,546 with it, despite similar throughput. Do not promote unbounded residency:
a real 4,352-row batch exceeded the nominal 4K budget. In fresh processes, ran
2,816 → 4,096 → 4,352 and reverse twice each with replay above budget. Live bytes
stayed flat before and after a final diagnostic trim. Reserved MiB before trim
13,488–13,550 device / 10,103–10,518 host; after trim 12,295 / 4,244. No periodic
trimming. These probes used single microbatches with each policy, not timing runs.

`tests/test_jepa_packing.py` compares embeddings, input adjoints, parameter
gradients and accumulated updates. FP32 reference-only FFN tile variation (5 vs
4,096) changed one near-zero-gradient first AdamW update by 8.19e-6, larger than
the packed difference of 5.10e-6. Both follow the analytical first step. Check
that equation against each clipped gradient and compare global update relative
L2 (<3e-4), keeping elementwise output and gradient checks. CUDA checks use a
nonblocking producer and an explicit event; local and dual-resolution Triton
backward launches must follow the caller stream. Repeated ordered BF16 runs
must agree exactly at fixed shape, not across different GEMM shapes.

Rejected unordered scale and embedding scatters for the paired default. Their
9,915–9,929 tok/s was marginally faster but restart differed in 133 files despite
matching metrics (max FP32 master difference 4.66e-10). After ordered reductions,
two scratch train/validate/save cycles (device and full, accumulation 2, validation
and save interval 1, LR 1e-6, warmup 1, schedule 10) each resumed step 1 into a
fresh directory. All **845 files** at step 2 matched uninterrupted execution
byte for byte, including both optimizer states and split cursors. Loss 10.81779957;
only rates differed. No trained checkpoint or bootcamp involved.

### Reproduce

Only on an approved idle device selected by UUID, with a fresh scratch directory
as the working location for logs (replace the two log paths with unused paths).
Run from the repository root with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

```sh
MINI_LLM_BACKEND=cupy MINI_LLM_OPTIMIZER_OFFLOAD=full .venv/bin/python -m research.model_d.benchmark_jepa \
  --dataset ../logical_pair_generator/production/jepa_10m --tokenizer ../logical_pair_generator/tokenizer.json \
  --pairs 32 --steps 2 --accum 2 --profile reference --checkpoint block --keep-log /tmp/jepa-baseline.json
MINI_LLM_BACKEND=cupy MINI_LLM_OPTIMIZER_OFFLOAD=none MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB=256 \
  MINI_LLM_ORDERED_PARAMETER_REDUCTIONS=1 .venv/bin/python -m research.model_d.benchmark_jepa \
  --dataset ../logical_pair_generator/production/jepa_10m --tokenizer ../logical_pair_generator/tokenizer.json \
  --pairs 32 --steps 2 --accum 2 --profile consumer-gpu --checkpoint block --pack-width 256 --compact-ffn \
  --match-log /tmp/jepa-baseline.json --keep-log /tmp/jepa-device.json
```

For the matched resident arm use `MINI_LLM_OPTIMIZER_OFFLOAD=full`, replace the
split budget with `MINI_LLM_SHORT_BATCH_TOKENS=4096` and use `--checkpoint none`
for these known small batches. Create new matched logs per accumulation count.
The CLI, unlike this fixed-mode microbenchmark, guards larger tails with replay.

## Isolated 4K allocator investigation

`python -m research.model_d.pool_growth BUNDLE` validates the complete owner update immediately preceding a captured failure on CPU, including regenerated document boundaries and loss masks. Use a completed 262-draw Model D owner bundle. The failed update is excluded. No production checkpoint, dataset or weights are used.

Only on an approved idle CUDA device, set `CUDA_VISIBLE_DEVICES` to one GPU UUID in a clean environment. In separate fresh processes add `--cuda --order full-first --groups 2 --output full.jsonl` and `--cuda --order short-first --groups 2 --output short.jsonl`. The two arms use identical 4096- and 3200-row groups in opposite order. Omit `--groups` for the full update. `--repeat` defaults to two updates; `--cleanup` optionally exercises just the live-suite cleanup between updates, not the evaluators. Use new output paths outside the repository.

The study uses freshly initialized weights, local AdamW and no peer. It diagnoses allocation patterns, not numerical replay or throughput. JSONL byte counts distinguish actual backing allocations (CuPy 14.2 `alloc_postprocess`, not cache hits) from net reservation at group boundaries. `charged` includes the in-flight request; `idle_before` excludes it. A failed request may be retried after CuPy trims the pool. Driver measurements are synchronized only at setup, update and cleanup boundaries. Compare `update_end` and `final_trim` before interpreting a high reservation as a live leak. Hooks add CPU overhead and are not installed in production.

### 2026-12-18: FFN allocation-order result

On `922f0ea9` plus the local Model D optimizations, CuPy 14.2.0, driver 580.196.11, use completed owner update 8288 from run `ba63628e02204a35a53e184a510eee1e`. The 156 groups represent 262 draws and 534,318 supervised tokens. On the 5070 Ti, starting with 3,200 rows created 32 separate 75 MiB gate/up projections. The following 4,096-row group required **30 new 96 MiB** backing allocations. CuPy cannot join independent smaller allocations. A 4K training tape now backs 2,048–4,095 active BF16 rows with a 96 MiB block and passes only the real rows to forward and backward. This trades more live storage on short groups for less retained memory on mixed sizes; no permanent workspace or periodic trim is required. Applies to the fused SM120 Model D path with `--short-batch-tokens 4096`, 4,096-row FFN tiles and `--activation-checkpoint none`, including its compact matmul fallback.

| Scratch workload | GPU | Before → after (MiB) |
| --- | --- | ---: |
| 2,816 → 3,328 → 4,096 rows | 5070 Ti | 13,854.08 → 10,436.58 reserved |
| 2,304 → 3,200 → 3,840 → 4,096 rows | 5070 Ti | 15,407.11 → 10,602.61 maximum charged |
| All groups, short-first, update 2 | 5070 Ti | 11,949.50 → 10,669.50 reserved |
| All groups, full-first, cleanup before update 2 | 5080 | 10,148 → 10,084 reserved |

For the two ramps, pass `run_cuda` the first captured `(1, width)` group for each listed width in that order, twice without intermediate cleanup. The four-width baseline **failed one backing request** and CuPy trimmed and retried successfully. Its maximum charge includes that pending 96 MiB request, not a successful reservation. The patched run had zero failed requests. Post-update live usage was 4,193.81 MiB. Loss and gradient norm matched the corresponding same-order baselines exactly for every measured update. Do not compare gradients across different orders. On the 5080, original captured order with the hook replaced by `contextlib.nullcontext()` averaged 30.561 → 30.822 s/update over updates 2–3; too few samples to resolve a small throughput change. This is not an Xid diagnosis or a sustained heterogeneous run.

## Batch-one CUDA inference

`mini_llm/native_model_d_cuda_graph.py` supports the standard BF16 geometry on CUDA with the fused SwiGLU profile, Triton convolution and fused decode. It uses one reusable graph per generation state for single-token steps, and captures fresh prompts in 128- and 512-row buckets on first use. Causal right padding never enters the retained histories. Longer fresh prompts use exact-length parallel execution. Reuse the state via `reset()` on the same CUDA stream with the same weight allocations to amortize setup. Do not reuse state across weight replacement.

- No inference optimization flags are required for supported batch-one CUDA BF16 Model D generation. The graph uses fused SwiGLU even without a runtime profile, without changing the training defaults. Explicit reference execution bypasses the graph. Set `MINI_LLM_MODEL_D_CUDA_GRAPH=0` before construction to compare with eager inference. `MINI_LLM_NATIVE_CUDA_GRAPH_DECODE=0`, `MINI_LLM_FUSED_SWIGLU=0` and `MINI_LLM_MODEL_D_FUSED_DECODE=0` also disable graph activation. `MINI_LLM_NATIVE_CUDA_GRAPH_DECODE_STRICT=1` surfaces setup failures rather than falling back. The decoder reads the same temporal filters as training, without adding any token-dependent cache.
- Check `observe_execution(engine, state)` after a decode step, not just after prefill. Unsupported shapes and backends retain their existing paths. The maintained GPU comparison is `MINI_LLM_BACKEND=cupy .venv/bin/python -m pytest -q tests/test_model_d_inference.py::test_model_d_graph_prompt_decode_wrap_and_reset` on an available GPU.
- RTX 5080, full 713M synthetic model (seed 42), batch one, BF16 with fused SwiGLU, packed gate/up, fused RMSNorm, QKV RoPE and residual norms: median of three warmed 32-step runs with host greedy selection at 4,096 rows was **403 generated tokens/s** vs **102** fused eager. Prefill was **59.6K vs 58.8K tokens/s** at 4K and **38.3K vs 8.8K** at 128. The first 128-token request including setup took ~400 ms. At 65,472 rows two warmed trials averaged **55.4K prefill tokens/s and 393 generated tokens/s**. These are inference timings, not training or suite throughput.
- The math is not bitwise identical: full-depth relative logit L2 differences vs eager were approximately 2.2–2.9% across nine synthetic lengths at prefill and after eight identical tokens. All 18 sampled argmaxes agreed, not a guarantee of identical continuations or scores. Keep the execution path fixed for comparisons; trained-checkpoint quality has not been validated.

## Validation so far

- The CPU suite checks grouped convolution and packed attention gradients, packed SwiGLU, logical Muon updates, pair order, resident versus replay gradients, configuration round-trip, and incremental versus full-sequence logits.
- Full-size standalone **RTX 5070 Ti**: 65,536 synthetic rows, resident pair-input checkpoints, streamed 4,096-row loss, full CPU optimizer offload, finite loss and gradients, and one completed optimizer update. Sampled CuPy live/reserved and device-used memory were **8.399/9.988/10.308 GiB** after body forward and **4.149/11.402/11.726 GiB** after the update. The optimizer reported **5,839,315,968 bytes** of host offload state. These are stage samples, not a peak-live measurement.
- Native heterogeneous **RTX 5080 owner + RTX 5070 Ti peer**: one 65K microbatch on each device per update, fully supervised temporary shards, standard validator and saver. Scratch step 1 reported **9,156 supervised tok/s**, saved, and validated at loss **10.6028**. Exact resume restored owner optimizer state and peer synchronization, completed step 2 at **8,903 supervised tok/s**, saved, and validated at loss **10.6003**. Neither update was screened for compilation or intended as a sustained throughput measurement. The checkpoint and temporary shards were removed by the acceptance harness.

## Native launch baseline

For the bounded-validated, from-scratch **4K RTX 5080 + RTX 5070 Ti** AdamW launch, see the [Model D DCLM-enriched launch and resume guide](../../docs/model_d_dclm_4k.md). The recipe below is the separate 65K acceptance baseline.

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
| Model D, first tuning pass | 2 | 11,283 | 48.3 | 54.9% |
| D + 3 GiB tiled FFN tape / 2 GiB split checkpoints | 2 | 11,621 | 49.7 | 56.6% |
| D + direct BF16 attention context gradient | 2 | 11,654 | 49.9 | 56.7% |
| D + full residency through 10,240 physical rows | 2 | 11,704 | 50.1 | 57.0% |
| D + fused packed SwiGLU and shared sparse delta | 2 | 12,037 | 51.5 | 58.6% |
| D + direct FFN tile outputs and fused residual/RMSNorm | 2 | 12,090 | 51.7 | 58.8% |
| D + fused QKV gradient packing and intermediate resident tail | 2 | 12,218 | 52.3 | 59.5% |
| D + 384 MiB transient replay FFN tape | 2 | 12,265 | 52.5 | 59.7% |
| D + asynchronous pair inputs, 4 GiB resident split budget, one resident long pair | 2 | 12,422 | 53.1 | 60.5% |

Each run timed the same **3,659,064 supervised tokens** in **3,856,688 grouped rows**, after one settling update. No kernels compiled in the timed updates. The latest setup improved the useful projection proxy by **6.1%** over the 50.1 TFLOP/s residency baseline and **14.2%** over Model B, not in raw tokens/s. The cutoff-only delta was **0.43%** and has not been replicated. These are matched, bounded results, not full MFU/HFU or a sustained dual-GPU claim.

- `MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD=1`: the existing fused SwiGLU backward writes the packed gradient directly; a private replayed projection can be overwritten after its down weight-gradient consumer. At 4,096 rows on the 5070 Ti, complete FFN backward changed from **5.217 → 4.882 ms** with replay and **4.139 → 3.798 ms** with resident projections. Both CUDA paths matched the original gradients bitwise in focused tests.
- `MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB=1024`: retain up to 1 GiB of exact post-convolution FFN residuals for the deepest pairs. This skips replay of the convolution FFN's output while still reconstructing its backward tape. This first setup used GPU-resident pair inputs; with the later asynchronous combination below, split checkpoints can coexist with host-offloaded pair inputs. Segmented replay still bypasses split checkpoints. On a warmed synthetic body-only comparison, **16K improved 1.496 → 1.374 s** (16 retained checkpoints), and **65K improved 6.101 → 5.978 s** (four retained checkpoints).
- `MINI_LLM_MODEL_D_TUNED_SPARSE_KV=1`: reuse the existing sparse K/V backward kernel with one pipeline stage and 16 key columns through 16K, then 32 columns. The three sparse backward calls on the 5070 Ti changed from **3.342 → 1.074 ms at 8K** and **28.370 → 12.523 ms at 65K**. The isolated gradients matched the existing schedule; focused CUDA parity also covered packed documents. Models B and C keep their existing schedules.

### GPU-resident tapes and attention gradient

- `MINI_LLM_MODEL_D_RESIDENT_FFN_MIB=3072` retains all packed gate/up tiles for selected deep pairs **only in already-resident batches**, counting physical rows conservatively even with padding compaction. Tiles keep their existing 4,096-row GEMM partition and are released as backward consumes them. At 8,192 rows, full body forward/backward improved **0.613 → 0.578 s**, with **11.62 GiB peak CuPy live** and **11.94 GiB observed device use** in the isolated probe.
- `MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB=2048` applies only to replayed batches, so the two budgets do not stack. It retains eight exact attention inputs at 65K instead of four. An interleaved body-only test isolated **5.749 → 5.625 s** at 65K, with **12.50 GiB peak CuPy live** and **14.37 GiB observed device use** at 2 GiB. A 2.5 GiB budget reached **14.74 GiB observed device use** and was not selected. At 10,240 rows, full residency with a 3 GiB tape budget improved **0.811 → 0.737 s** with **13.53 GiB observed device use**. Full residency at 16K reached **14.26 GiB** even without the extra FFN tape, so the tested cutoff stays below 16K.
- `MINI_LLM_MODEL_D_BF16_CONTEXT_GRAD=1` writes the output-projection input gradient directly into BF16 storage. The previous CUDA GEMM already returned BF16 and immediately widened it; the new path does not round an FP32 gradient operand or change the weight-gradient GEMM or FP32 softmax reductions. Per-layer attention backward at 65K improved **53.85 → 52.63 ms**, with identical gradients in the isolated comparison and focused packed-document test. A three-part compensated BF16 weight-gradient candidate was slower than FP32 and was not adopted.

The seven-flag configuration passed two native 65,536-token train/validate/save updates and an exact resumed third on temporary shards. Checkpoint resume restored all seven flags when omitted from the environment. Device use reached **13.62 GiB** (**13.30 GiB CuPy reserved**) on the profiled scratch step and **13.59 GiB** after resume. These are stage samples, separate from the allocation-hook measurements of the isolated body probes above.

### Where the 65K step spends compute

At 4,096 rows the six isolated FFN GEMMs delivered **93–99 TFLOP/s**: gate/up forward **95.1**, down forward **96.5**, down-input gradient **93.4**, gate/up-input gradient **97.7**, down weight gradient **98.5**, and gate/up weight gradient **93.3**. Busy SM clocks in the separate sustained body probe had a median of **2,790 MHz**; scaling the **87.9 TFLOP/s** nominal-clock reference (2,452 MHz) gives a rough **100 TFLOP/s** reference at that observed clock. This is not a measured peak for every update. The main gap is not the large BF16 GEMMs; it is useful work lost to replay and lower-throughput operations around them.

| Component, native 65K profile | Scope time | Estimated useful work / scope time |
|---|---:|---:|
| Both FFNs, forward + backward | 3.766 s | 63.1 TFLOP/s |
| Local and sparse attention + projections | 1.351 s | 29.2 TFLOP/s |
| Dynamic convolution + Q/K projections | 0.458 s | 7.5 TFLOP/s |
| Streamed head and loss | 0.266 s | 49.6 TFLOP/s |
| Optimizer update | 0.928 s | Not included |

This breakdown estimates useful GEMM and temporal-mixing arithmetic for one 65K document. Attention counts allowed causal query/key pairs, not tiled masking or replay; pointwise operations are excluded from the numerator. The recorded scopes include replay and their own non-GEMM work. The single-draw optimizer time is far less amortized than in the 512-draw mixed runs. The profile is diagnostic, not full MFU/HFU.

### Packed epilogues and replay budget

A separate Nsight Systems 64-draw mixed trace recorded **60.9 s of summed kernel time over a 65.5 s kernel span**. Tensor/misc GEMMs occupied 39.3 s, FP32 GEMMs 3.9 s, tiled attention 5.4 s, SwiGLU 4.4 s, array copies/adds/scatters 3.9 s, RMSNorm 1.8 s, and other kernels 2.3 s. The trace includes both updates and startup GPU work; it is diagnostic, not the 512-draw throughput benchmark. At unchanged GEMM time, a 50% improvement in that span would leave only about 0.45 s for all non-GEMM work. This is an Amdahl-style constraint on that trace, not a hardware impossibility proof.

- `MINI_LLM_MODEL_D_FUSED_PACKED_SWIGLU=1` vectorizes aligned packed BF16 inputs. During backward it builds the down weight-gradient operand and packed gate/up gradients in the same pass. Complete 4,096-row FFN forward/backward improved **5.659 → 5.463 ms**; at 512 rows it improved **0.802 → 0.738 ms**. The CUDA tests verify exact agreement, including the compacted and resident paths.
- `MINI_LLM_MODEL_D_REUSE_SPARSE_DELTA=1` reuses the FP32 per-query softmax reduction for sparse K/V backward when the incoming attention gradient is already BF16. It does not round FP32 upstream gradients. The complete 65K attention backward changed **52.522 → 49.631 ms** per layer in the isolated A/B, with identical gradients in that probe. Other local-attention tile/stage settings did not provide a meaningful gain and were not adopted.
- `MINI_LLM_MODEL_D_DIRECT_FFN_TILE_OUTPUT=1` writes eligible dense GEMM results directly into their output slices; compacted rows still scatter. `MINI_LLM_MODEL_D_FUSE_RESIDUAL_NORM=1` reuses the existing residual/RMSNorm kernel where the branch is BF16 and the residual is FP32. These two flags added **about 0.4% together** in the bounded mixed run, not an independently replicated gain.
- A replay-work audit on the first two matching 512-draw updates counted **1.651 and 1.433 PFLOP** in repeated FFN projections (**18.6% and 18.5%** of executed FFN projection arithmetic). At 95 TFLOP/s that represents roughly **17.4 and 15.1 s per update**; it is an arithmetic estimate, not measured removable time. A 65K single-FFN test with the existing pinned stager ran **104.7 ms** with replay, **159.2 ms** with every tile offloaded, **119.5 ms** with every second tile, and **104.6 ms** with every fourth tile. All outputs and gradients matched; host activation offload was not enabled.

The full eleven-flag configuration passed two native 65K train/validate/save updates and a third update after exact resume. Sampled device use reached **14.12 GiB** before resume and **13.71 GiB** after. This **51.7 TFLOP/s** result remained below the **75.1 TFLOP/s** target (50% above 50.1).

### Real-bucket GEMMs and asynchronous residual replay

A tagged 128-draw Nsight trace measured **about 94 TFLOP/s** for the dominant 4K BF16 FFN GEMMs on real batches, including backward replay. Smaller/unaligned tiles used much less total time. The FP32/BF16 attention projection backward GEMMs achieved **47–49 TFLOP/s** in the dominant longer buckets. Direct FP32 accumulation saved little on the 4K packed projection (0.836 → 0.817 ms); CUDA 13 BF16x9 emulation showed no further gain in that probe. Separate-stream FP32/BF16 gradient GEMMs saved about 6% in the isolated 65K projections but almost nothing in 4K calls; neither candidate was adopted.

- `MINI_LLM_MODEL_D_FUSED_QKV_GRAD=1` packs inverse-RoPE Q/K and V into one FP32 tile for weight gradients and a BF16 tile for input gradients. It reuses the scratch across chunks, supports batch-specific positions, and retains the original path for unsupported tables or disabled fused RoPE. The isolated 65K attention backward changed **49.60 → 47.27 ms**, with bitwise-equal gradients in that probe and a packed-position CUDA test.
- `MINI_LLM_MODEL_D_RESIDENT_TAIL_ROWS=24576` and `MINI_LLM_MODEL_D_RESIDENT_TAIL_PAIR_ROWS=98304` keep the deepest complete pair tapes on-device while replaying only the prefix. In the synthetic body test, **12K improved 0.933 → 0.874 s**, **16K 1.248 → 1.187 s**, and **24K 1.889 → 1.840 s**. A 32K trial reached **14.80 GiB observed device use** and was excluded. `MINI_LLM_MODEL_D_REPLAY_FFN_TILE_MIB=384` retains transient gate/up tiles only for the active pair if its convolution FFN output must be replayed.
- With `MINI_LLM_BLOCK_REPLAY_OFFLOAD_THRESHOLD=49152` and `MINI_LLM_BLOCK_REPLAY_OFFLOAD_KEEP_LAYERS=3`, the existing CUDA stager offloads primary pair inputs and prefetches the next one during backward. `MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB=4096` keeps up to sixteen post-convolution attention inputs resident at 65K. In the interleaved body probe, **5.340 → 5.144 s** versus 2 GiB splits without host offload, using **3.25 GiB pinned host memory** and reducing observed device use **13.81 → 12.37 GiB**.
- `MINI_LLM_MODEL_D_OFFLOADED_TAIL_LAYERS=1` keeps one complete long pair resident instead of replaying it, without adding the multi-tile FFN tape to that pair. Two resident pairs improved isolated body time only **5.116 → 5.101 s** over one while reaching **14.59 GiB**; three hit an allocation failure. A separate whole-model prototype offloaded every fourth original gate/up tile (11.25 GiB extra pinned) and improved body time **5.124 → 5.036 s**. That host-memory trade was not added to the trainer.

The final configuration passed native 65K train/validate/save and exact resume, restoring all eighteen tuned settings. Maximum sampled device use was **12.72 GiB** before resume and **12.69 GiB** after. The matched 512-draw measurement moved from **312.64 to 294.56 s** across two updates. The 50% gain requires **208.43 s** on that same work, so about **86 s** still need to be removed. The trace establishes that tuning small tiles and epilogues alone cannot close that gap at unchanged GEMM time; the numbers do not prove a universal throughput limit.

Reproduce the mixed run with PCI bus device order (`1` was the RTX 5070 Ti on the tested host; verify the local GPU mapping):

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -u -m research.model_c.benchmark_mixed --single-gpu --model model-b \
  --data "$SHARDS" --shape-bucket fine --draws 512 --settle-updates 1 --steps 2 \
  --require-warm --timeout 430 --keep-log /tmp/model-b-5070ti.log

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MINI_LLM_MODEL_D_RETAIN_REPLAYED_CONV=1 MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD=1 \
  MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD=1 MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB=4096 \
  MINI_LLM_MODEL_D_RESIDENT_FFN_MIB=3072 MINI_LLM_MODEL_D_BF16_CONTEXT_GRAD=1 \
  MINI_LLM_MODEL_D_TUNED_SPARSE_KV=1 MINI_LLM_MODEL_D_REUSE_SPARSE_DELTA=1 \
  MINI_LLM_MODEL_D_FUSED_PACKED_SWIGLU=1 MINI_LLM_MODEL_D_DIRECT_FFN_TILE_OUTPUT=1 \
  MINI_LLM_MODEL_D_FUSE_RESIDUAL_NORM=1 MINI_LLM_MODEL_D_FUSED_QKV_GRAD=1 \
  MINI_LLM_MODEL_D_RESIDENT_TAIL_ROWS=24576 MINI_LLM_MODEL_D_RESIDENT_TAIL_PAIR_ROWS=98304 \
  MINI_LLM_MODEL_D_REPLAY_FFN_TILE_MIB=384 MINI_LLM_MODEL_D_OFFLOADED_TAIL_LAYERS=1 \
  MINI_LLM_BLOCK_REPLAY_OFFLOAD_THRESHOLD=49152 MINI_LLM_BLOCK_REPLAY_OFFLOAD_KEEP_LAYERS=3 \
  .venv/bin/python -u -m research.model_c.benchmark_mixed --single-gpu --model model-d \
  --data "$SHARDS" --shape-bucket fine --draws 512 --model-d-resident-rows 10240 \
  --settle-updates 1 --steps 2 --require-warm --timeout 620 \
  --match-log /tmp/model-b-5070ti.log --keep-log /tmp/model-d-5070ti.log
```

## Remaining production work

- Trace full-update peak memory and repeat the comparison across more data windows. Approaching the target requires substantially less FFN rematerialization or higher useful projection throughput on the exact matched rows, beyond the tested offload and residency policies. Current results do not establish a hardware efficiency limit.
- Automatic per-row EOS reset is not supported for Model D; reset the state between independent prompts.
- These runs do not establish learning quality per GPU-hour or the proposed 120–130 useful projection TFLOP/s target.
