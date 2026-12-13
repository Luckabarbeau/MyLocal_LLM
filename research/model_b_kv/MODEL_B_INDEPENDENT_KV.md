# Model B independent-KV experiment

## Architecture and compatibility

`train_model.py` defaults to `--model model-b` (registry `model_b`, 16 KV heads).
`--model dual-resolution-matrix-pool-sparse-1024-20l` selects the legacy four-KV
preset. `train_heterogeneous.py` selects the old model with `"model_id":
"model_b_348m_sparse16"` in its JSON. The production peer in `train_model.py`
receives the owner's serialized architecture, and all existing native resumes
use the checkpoint configuration. **Changing a flag does not migrate a saved
checkpoint.** The pinned production launch and existing checkpoints are untouched.

The actual source `model_b_65k_supervised_token_mix` at trainer step 29,150 is
BF16, parallel branches, 20 layers, width 1,024, dense SwiGLU width 4,096,
16 query heads, head dimension 64, tied 32,768-token vocabulary, RoPE base
1,000,000, and horizon 65,536. Compressed history still uses two independent
64-wide heads and four learned matrix-pooled summaries per 128-token block.
Only token K/V widths change: `1024×256 → 1024×1024`, while Q and O remain
`1024×1024`. Actual counts: **348,261,376 → 379,718,656** (+31,457,280; +9.03%).

| Old KV head | Dependent query heads | Pattern |
|---|---|---|
| 0 | 0, 1, 2, 3 | Q0 local 4,096; Q1 sparse in layers 2–17, otherwise local 512; Q2–3 local 512 |
| 1 | 4–7 | Local 512 in every layer |
| 2 | 8–11 | Local 512 in every layer |
| 3 | 12–15 | Local 512 in every layer |

Layer numbers are zero-based. Stride-16 absolute sampling phases in layers
2–17 are `0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15`; EOS/document masking is
unchanged. Group 0 is the only mixed-pattern group. Projection columns
`[g*64:(g+1)*64]` now feed four identical descendants at migration, so each
query consumes identical K/V at initialization. The old gradient is the sum
of descendant gradients before clipping, decay, or optimizer transformations.

Training reference and sparse slicing already use `head // group_size`. The
Triton short/extended local forward, dQ and dK/dV now specialize on that group
size. Packed QKV, chunked projection backward, grouped FFN compaction, block
replay, sparse history and matrix pooling retain their existing algorithms.
The HIP four-head reduction specialization remains for shared GQA; independent
heads need no sibling reduction (HIP hardware not tested). CUDA Graph decode
stores sparse cache entries from the actual KV head for Q1. The separate
non–matrix-pool `triton_mixed_attention` kernel remains four-KV-specific and
is not used here.

## Checkpoint and Muon treatment

The source used hybrid Muon with 220 Muon tensors, 82 AdamW tensors, FP32
master weights, full CPU offload, momentum 0.95, five BF16 Newton–Schulz
iterations, clip 1, weight decay 0.1, and peak LR `1e-4`. The trainer step
29,150 and optimizer step 29,200 have a historical offset; both are preserved,
as are processed/supervised token totals (69,354,419,312 / 67,303,514,497),
LR schedule, sampler/peer state, RNG, tokenizer, and unchanged weights and
optimizer arrays. The original resume signature is historical provenance;
the trainer records the new shape signature and the intentional fork on save.

The utility publishes a new directory and records SHA-256 fingerprints and
all transformed tensors in `model_b_kv_migration.json`. It does not add noise.
Both strategies duplicate all 40 token K/V BF16 tensors and their FP32
masters. `duplicate` replicates the 40 Muon momentum tensors; `reset` zeros
only those buffers, keeping the complete, same-shaped optimizer groups.
For a supported AdamW source, reset zeros K/V moments and resets only their
bias-correction ages. Muon orthogonalizes **whole matrices**, not heads. Its
`0.2*sqrt(max(shape))` scale happens to stay the same here, but its Gram matrix
and the pre-orthogonalization gradients change.

**Advance the reset variant to the pilot**, not production. In the three
fixed programming-batch diagnostic updates, neither strategy had nonfinite
loss/gradients. Reset improved first-update median sparse alignment relative
to duplicate (K: 0.511 vs 0.126; V: 0.304 vs 0.091) and gave slightly larger
same-batch loss reductions on all three steps. It moved less on the first
step (median K/V relative update 0.0305% vs 0.0386%). Both clipped heavily
(first-step scale 0.0419 for either expansion vs 0.0492 in control); this is
**not** a production 512-microbatch clipping measurement. The three updates
are diagnostics, not evidence of a generalization advantage or a reason to
reset the rest of the optimizer. See [update JSON](artifacts/independent-kv/model_b_kv_5080_muon_v2.json).

## Numerical and hardware validation

- FP32 CPU: complete gradient reconstruction, unchanged parameter gradients,
  packed EOS and supervised padding masks, ordinary backward and replay.
- Production BF16: sampled full-vocabulary logits, sampled target log
  probabilities, and loss matched exactly within each pair at all requested
  lengths (128–65,536) on the RTX 5070 Ti. The RTX 5080 corroborated parity at
  512 and 4K–65K. Tests included grouped padding and FFN
  compaction; native threshold replay at 32K and 65K; and forced replay at
  512. This is not a claim that every intermediate or every vocabulary row
  was compared at 65K. Independent GPU architectures need not match each other.
- K/V gradient reconstruction: across tested runs the maximum tensor relative
  L2 error was 1.63% (median approximately 0.6–0.9%, depending on the batch).
  The largest relative error among all gradients in the main parity sweep was
  4.37%, with a 4K maximum elementwise error of `2.67e-4`. On the 512 grouped
  batch, promoting the packed projection backward GEMMs reduced median K/V
  relative error from 0.769% to 0.604% and worst tensor relative error from
  3.01% to 2.39%. BF16 rounds the summed GQA gradient and the independent
  gradients at different points before projection, then propagates that
  difference through earlier layers. This experiment isolates a contribution
  from projection precision; it does not individually attribute all residual
  BF16 differences. The promoted setting was diagnostic only.
- Native CUDA Graph tests compared the captured and fallback decoder,
  including a check that expanded sparse storage reads KV1, not KV0.
- Full-size dual-CUDA production trainer smoke: one update from the same saved
  sampler state per architecture, two owner and two peer microbatches each.
  Both consumed **11,407 supervised / 11,584 executed tokens**, reached trainer
  step 29,151 / optimizer step 29,201 and wrote separate checkpoints. CE was
  1.9373 for both (rounded by the trainer); global norm was 5.4004 control /
  8.5893 expanded. One-shot profiled timings (11.2s / 24.1s) include different
  JIT startup and are not a throughput comparison.

| 65K, single GPU, BF16 with replay | 4 KV | 16 KV |
|---|---:|---:|
| RTX 5080, supervised tokens/s | 24,736 | 23,036 |
| RTX 5070 Ti, supervised tokens/s | 22,035 | 20,517 |
| Both, max observed CuPy reserved GiB | 11.53 | 12.86 |
| RTX 5080, forward / backward including replay | 0.607 / 1.875 s | 0.653 / 2.026 s |
| RTX 5070 Ti, forward / backward including replay | 0.681 / 2.108 s | 0.736 / 2.273 s |

These are single-pass body plus vocabulary timings, not production accumulation
or optimizer throughput. Pool figures are stage-boundary observations, not
instrumented absolute device peaks. The long runs' reported process high-water
RSS was at most 3.75 GiB without an optimizer; it also includes the probe's
host copies of gradients. In a separate RTX 5080 graph run at 65K capacity,
KV cache arrays (including sparse and compressed) were 120 → 360 MiB; only
the local cache grew. A 512-token prefill and 64-token decode measured roughly
350 → 333 prefill tok/s and 210 → 177 decode tok/s, respectively. These are
one-shot inference samples, not a decode throughput distribution.

### Training headroom at the full horizon

The 512-draw production run later hit a 256 MiB `dV` allocation OOM on an
owner batch at 65,536 tokens (11.29 GiB live and 13.71 GiB reserved in the
CuPy pool). The earlier in-place RoPE fix avoids two temporary allocations,
but cannot reduce this earlier attention-backward peak.

Add `--block-replay-segment-threshold 49152` for four-layer segmented replay
on matrix-pool dense training batches at or above 49,152 tokens. Ordinary
replay is unchanged for shorter batches; `0` disables segmentation. The
forward saves segment boundaries and backward reconstructs the other inputs
without retaining more than one full attention/FFN cache at a time. Nothing
is offloaded to host RAM or cast to a lower precision; inference is unchanged.

On the captured failing 65K payload, replayed with an earlier saved checkpoint
and restored optimizer residency, saved residuals fell from 4.875 to 1.125 GiB
and post-backward CuPy reserved memory from **12.01 to 9.01 GiB**. Loss matched
exactly and gradient differences were at FP32 repeat-run roundoff scale.
Warm backward time went from 2.17 to 2.68 s on that single batch. The capture
has no step-29,169 weights, so this is a shape/payload replay, not an exact
numerical replay of the crashed training step. A separate two-update CUDA
trainer smoke with the full 512-draw settings finished at step 29,153 and
saved `checkpoints/model_b_kv_segmented_replay_smoke`. See the
[batch probe](artifacts/independent-kv/model_b_kv_replay_offload_smoke/captured_65k_segment_parity.json)
and [trainer CSV](artifacts/independent-kv/model_b_kv_replay_offload_smoke/train.csv).

### Experimental asynchronous activation offload

`--block-replay-offload-threshold 49152` opts in for long CUDA matrix-pool
batches already using block checkpointing. Keep the segmented threshold in
place as a fallback: eligible offloaded batches use ordinary per-layer replay,
with the first and last inputs resident and the interior inputs stored losslessly
in pinned RAM. A side stream waits on each forward producer before copying to
host. In backward it preloads the next input into one of two alternating GPU
buffers; events fence both the copy and the previous user's backward kernels.
An over-budget or ineligible batch keeps its existing replay policy. The new
flag defaults to `0` (disabled) and does not affect inference.

For a batch-one 65K Model B sequence, the 18 interior inputs need at most
4.5 GiB of pinned RAM **per GPU process** and 9 GiB of round-trip PCIe traffic.
Two FP32 restore buffers total 512 MiB, separate from the first and last
inputs and the live backward workspace. The pinned pool may retain its arena
for reuse. Offload removes the extra segment reconstruction passes but does
not remove the ordinary per-layer replay.

CUDA round-trip, stream-ordering and model parity tests passed. On the
captured 65K batch using the step-29,275 weights, warm forward plus backward
was 3.43 s with segmented replay and 2.91 s with offload (excluding the LM
head in both). CuPy reserved memory after backward fell from 9.01 to 8.01 GiB;
loss was identical and the maximum per-tensor relative L2 gradient error was
1.74e-7. See the [batch probe](artifacts/independent-kv/model_b_kv_replay_offload_smoke/captured_65k_async_offload_29275.json).
A separate full 512-draw, two-GPU update completed at step 29,276, processed
2,468,310 supervised tokens, and saved `checkpoints/model_b_kv_async_offload_smoke_29276`.
That one update establishes compatibility, not a sustained throughput gain.

`--block-replay-offload-keep-layers 4` keeps the first and final three inputs
on GPU for the offload path. The default remains `2`. A count at or above the
active depth leaves no inputs to offload and uses the existing replay policy.
On the captured 65K batch with step-29,276 weights, going from two to four
saved GPU inputs added 512 MiB of reserved CuPy memory after backward
(8.01 → 8.51 GiB) and reduced pinned input storage from 4.5 to 4.0 GiB per
GPU, cutting round-trip traffic from 9 to 8 GiB. Loss matched exactly;
maximum relative L2 gradient error was 1.32e-7. Warm forward plus backward
was 2.92 versus 2.85 s in a single paired probe, not enough to establish a
throughput gain. See the [keep-count probe](artifacts/independent-kv/model_b_kv_replay_offload_smoke/captured_65k_keep_layers_29276.json).

To rerun the GPU regression tests:

```sh
CUDA_VISIBLE_DEVICES=0 MINI_LLM_BACKEND=cupy .venv/bin/python -m pytest -q \
  tests/test_block_replay_offload.py \
  tests/test_model_b_independent_kv.py::test_block_replay_modes_match_per_layer_replay
```

## Scientific observations

Gradient measurements are layer/group-resolved, separately for K and V, and
contain all pairwise cosines, cancellation, dominance and shared alignment.
The per-head raw gradients are captured before clipping or optimization.
At 65K the sparse head's median share of the group-0 sum of head norms was
**0.79% K / 5.10% V**, far below the 25% equal-share reference. Restricting
loss to the final 128 supervised rows of the same document did not increase
this share (0.61% K / 4.85% V). For the two diagnostic-only synthetic
answer targets it was 1.60% / 5.67% at 8K and 1.36% / 5.76% at 32K.
On the full 65K batch, the median sparse-vs-extended cosine was -0.008 K /
-0.066 V; median group cancellation was 0.406 K / 0.666 V. The dominant
observation is unequal contribution magnitude, not uniformly negative
cosine or proof that shared representations limit performance.

At zero added training exposure, all 24 matched 0097 retrieval variants had
identical ranks and predictive scores (four examples per distance, 1K through
64K, no full-vocabulary top-1). Natural V2's two LongEducation documents,
one fixed target block each, matched per target across all eight windows.
For example, CE/BPB were 1.7483/0.7439 at 8K and 1.7580/0.7480 at 65K; 8K→65K
positive and negative contributions were 0.0380 and 0.0477 nats/token
(cancellation 0.887). These are compact parity checks, not population estimates.

The 100M-per-branch experiment, later milestones, secondary predictive suites,
activation similarity/effective rank, and the optional gradient-by-distance
and causal interventions have not been run. There is no measured retrieval
gain or specialization trajectory beyond the three diagnostic updates.
Repeat with equal **added supervised tokens**, not equal wall time or the
absolute saved counter. The production peer's opportunistic scheduling can
change accepted microbatch membership with GPU speed; record each branch's
sampler trace and do not claim sample-identical treatment unless it matches.

## Reproduction and artifacts

Run in a new shell from the repository root. Check that neither GPU is occupied
by a production trainer. Use a read-only completed snapshot for `base`. Use new
output names. The commands below refer to the locally validated run.

```sh
base=checkpoints/model_b_65k_supervised_token_mix
dup=checkpoints/model_b_kv_trial_29150_duplicate
reset=checkpoints/model_b_kv_trial_29150_reset
mkdir -p research/model_b_kv/artifacts/reproductions
out=$(mktemp -d research/model_b_kv/artifacts/reproductions/independent-kv.XXXXXX) || exit 1
.venv/bin/python -m mini_llm.checkpoint.model_b_kv "$base" "$dup" --optimizer-state duplicate
.venv/bin/python -m mini_llm.checkpoint.model_b_kv "$base" "$reset" --optimizer-state reset
export OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID NATIVE_GPU_LOG=0
# GPU 0: RTX 5080, GPU 1: RTX 5070 Ti on the tested workstation.
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m research.model_b_kv.probe_model_b_kv "$base" "$dup" "$reset" \
  --lengths 512 --updates 3 --packed --diagnostics \
  --shard token_shards_ensemble_32k_mixed/python_edu/file_00000/train_shard_00000.bin \
  --output "$out/model_b_kv_5080_muon_v2.json"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m research.model_b_kv.probe_model_b_kv "$base" "$dup" \
  --lengths 128 512 1024 --grouped --packed --diagnostics \
  --shard token_shards_ensemble_32k_mixed/wikipedia/file_00000/train_shard_00000.bin \
  --output "$out/model_b_kv_5070ti_grouped_v1.json"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m research.model_b_kv.probe_model_b_kv "$base" "$dup" \
  --lengths 4096 8192 16384 32768 65536 --diagnostics \
  --shard token_shards_ensemble_32k_mixed/long_uk_hansard/train_shard_00000.bin \
  --output "$out/model_b_kv_5070ti_long_v1.json"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m research.model_b_kv.evaluate_model_b_kv "$base" "$reset" \
  --output "$out/model_b_kv_zero_token_v1.json"
CUDA_VISIBLE_DEVICES=1 MINI_LLM_BACKEND=cupy .venv/bin/python -m pytest -q \
  tests/test_model_b_independent_kv.py::test_triton_local_gradients_reduce_to_gqa \
  tests/test_native_dual_cuda_graph_decode.py tests/test_triton_dual_resolution_local_0102b.py
```

For the paired production smoke, create two copies of
`ops/training/heterogeneous/configs/model_b_5070ti_peer_window32.json` with **new, distinct** `log_file`
values; use `max_microbatches=2`, `warmup_microbatches=1`, `timeout_s=180`. Then
run once per source (`$base`, `$reset`), supplying the corresponding disposable
peer JSON and checkpoint/log destination. Saved options supply the mix and
schedule. These smoke overrides are **not** the 100M continuation settings.

```sh
CUDA_VISIBLE_DEVICES=0 MINI_LLM_MATRIX_POOL_PARALLEL_BRANCHES=1 \
  .venv/bin/python -u train_model.py --backend cupy \
  --resume-from "$source" --checkpoint-dir "$destination" --log-file "$training_csv" \
  --heterogeneous-peer-config "$peer_json" --acknowledge-heterogeneous-fork \
  --allow-nonexact-resume --grad-accum-steps 2 --short-batch-window 2 \
  --benchmark-suite '' --max-run-steps 1 --profile-steps 1
```

For future 25M/50M/100M pilots, retain the user's 512-microbatch launch and
same context distribution/LR horizon, use distinct new checkpoint and peer log
locations, and measure progress by subtracting 67,303,514,497 from the saved
`supervised_tokens_total` at each checkpoint. Run the compact evaluation on
saved milestones, never on example targets used for optimization. Run the
extended suite only after stability and a useful signal are established.

- [65K gradient data](artifacts/independent-kv/model_b_kv_5070ti_long_v1.json), [final-region gradients](artifacts/independent-kv/model_b_kv_5070ti_target_tail_v1.json), [synthetic answer gradient input manifest](artifacts/model_b_kv_synthetic_targets_v1/manifest.json)
- [RTX 5080 timings](artifacts/independent-kv/model_b_kv_5080_long_v1.json), [RTX 5070 Ti timings](artifacts/independent-kv/model_b_kv_5070ti_warm_v1.json), [inference timing and cache bytes](artifacts/independent-kv/model_b_kv_5080_inference_v1.json)
- [Zero-token benchmarks](artifacts/independent-kv/model_b_kv_zero_token_v1.json), [dual-GPU smoke CSVs](artifacts/independent-kv/model_b_kv_dual_cuda_smoke_v1)
- [Plots](artifacts/independent-kv/model_b_kv_figures_v1), regenerated by `python -m research.model_b_kv.plot_model_b_kv --help`. The plots show measured data only, not a fabricated training curve.

Validation: **63 passed, 2 skipped** in focused CPU regressions and **15 passed**
in native CUDA regressions. A broader CPU run had one pre-existing mismatch:
`test_checkpoint_restores_peer_membership_and_next_full_update` expects a
changed peer contract to raise; the existing code warns and continues. The
unchanged test's exact-resume and optimizer equality checks passed before that
stale assertion was reached.
