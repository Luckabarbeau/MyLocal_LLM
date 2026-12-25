# Model B: verified native CUDA + HIP production trial

## Result

A real-data, full-size Model B trial completed one shared optimizer update using
`train_model.py`, the existing production mixture, the saved production optimizer,
and the native CuPy/Triton implementations on both GPUs. No PyTorch training path
was used. The bounded invocation exited successfully; no training job remains
running from this trial.

| Measurement | Observed |
|---|---:|
| Parent trainer step | 15,700 |
| Saved trainer step | 15,701 |
| NVIDIA owner microbatches | 1,024 |
| AMD peer microbatches | 696 |
| Context / batch on both workers | 8,192 / 1 |
| Global supervised tokens | 5,660,340 |
| AMD supervised tokens | 2,332,924 |
| Training loss | 2.310407886 |
| Global gradient norm | 0.292156160 |
| Learning rate | 0.0001425820513 |
| End-to-end training-step time | approximately 153.98 seconds |
| Global supervised tokens/second | approximately 36,760 |

Both workers use document-first variable-length sampling, so the context cap is
not the number of supervised tokens in every sampled document. The AMD worker
kept accumulating until the NVIDIA owner finished; it did not reach its 2,048
microbatch safety cap.

This is a successful production-data training/update/save trial, not a sustained
stability, convergence, or single-GPU speedup benchmark. It intentionally changes
the effective batch and reduction order relative to the parent single-GPU run.

## Preserved production lifecycle

The owner retains the original CLI settings: 100,000-step schedule, 750-step LR
warmup, peak LR 1.5e-4, Hybrid Muon with momentum 0.95 / five NS steps / BF16 matmul,
supervised-token weighting, clipping at 1, weight decay 0.1, unembedding ratio 1,
production mixture, benchmark suite, validation intervals, and component monitor.

The owner alone restores and applies the optimizer. The peer uses an
optimizer-disabled `ExtendedTrainer`, preserving the same mixture sampler and
handwritten backward implementation. Gradients are combined after each local
supervised-token normalization and before one global clipping/update. Peer weights
are refreshed before another round. Peer RNG, shard positions, counters, and the
heterogeneous topology contract are saved with the owner's checkpoint.

The production integration currently keeps the owner's 1,024-microbatch budget
fixed; the experimental runner's adaptive anchor controller is not enabled here.
Warmup is discarded on both devices and restores sampling RNG/counters.

## Checkpoint and logs

Original checkpoint, used read-only:

```text
checkpoints/model_b_batch1_8k_norecompute_long
```

Verified output and continuation checkpoint:

```text
checkpoints/model_b_8k_heterogeneous_trial_15700
```

The directory suffix identifies the **parent** step; the saved state inside is
step **15,701**. It includes config, tokenizer, mixture manifest, 302 model
parameter arrays, 302 FP32 masters, 82 Adam first moments, 82 Adam second moments,
and 220 Muon momentum arrays.

The parent already had an optimizer/trainer step offset of 50. The trial preserved
it rather than renumbering either counter:

```text
trainer:   15,700 -> 15,701
optimizer: 15,750 -> 15,751
```

Post-run checks verified these increments, the preserved offset, peer sampling
state, topology metadata, expected checkpoint assets/group counts, and unchanged
SHA256 hashes for the parent's training state and config. The initial small GPU
probe also verified saved RNG advancement and equality with the live idle peer
sampling state. No claim is made that every full-size saved tensor was scanned.

Logs:

- `logs/model_b_8k_heterogeneous_trial.console.log`
- `logs/model_b_8k_heterogeneous_trial.peer.log`
- `logs/model_b_8k_heterogeneous_trial.csv`
- `logs/model_b_8k_heterogeneous_trial.audit.json`

The component CSV is configured as
`logs/model_b_8k_heterogeneous_trial.components.csv`. No row/file was due at step
15,701: the configured interval is 10, so the next due step is 15,710. Validation
(interval 100) and live benchmark execution were not exercised by this one-update
trial. The final checkpoint was saved explicitly at the bounded invocation's end.

## Commands

The initial, one-shot launch was:

```sh
bash -o pipefail -c 'sh scripts/run_model_b_heterogeneous_trial.sh 2>&1 | tee logs/model_b_8k_heterogeneous_trial.console.log'
```

The trial script deliberately refuses to overwrite an existing trial checkpoint
or its training/peer/component logs. Do not rerun it to continue training.

Continue the verified fork for **10 more updates**:

```sh
sh scripts/resume_model_b_heterogeneous.sh
```

Or choose a larger bounded invocation, for example:

```sh
sh scripts/resume_model_b_heterogeneous.sh --max-run-steps 100
```

The resume helper points both `--resume-from` and `--checkpoint-dir` at the new
heterogeneous checkpoint, retains the production schedule/monitoring options,
and passes the identical peer config. It has been syntax-checked but the
continuation command itself has not yet been executed against the full-size
checkpoint. The original single-GPU parent is never its save destination.

The peer contract is in
`ops/training/heterogeneous/configs/model_b_heterogeneous_production_peer.json`. It includes this machine's
literal ROCm library paths and uses approximately 2.6 GiB of shared host tensor
buffers in `/dev/shm` for this model. Do not edit the peer context, batch, seed,
cap, environment, or contract while calling a continuation exact. Timing-based
peer microbatch membership still prevents a claim of bitwise trajectory
reproducibility; CPU fixed-membership resume tests cover state continuity.

## Validation performed

- Corrected and reran `ops/preflight/heterogeneous/probe_heterogeneous_production.py`: **PASS**, real
  BF16 CUDA+HIP shared update and temporary checkpoint/sampling-state checks.
- Ran `scripts/run_model_b_heterogeneous_trial.sh`: **exit 0**, real checkpoint,
  real mixture, full model, 1,024 owner + 696 peer microbatches, update and save.
- Post-save metadata/inventory/parent-hash audit: **passed**, results in the audit
  JSON above.

- The first post-save inspection incorrectly assumed a component CSV must already
exist. Inspection of the monitor's completed-step cadence established that it is
not due at 15,701; the corrected audit passed without changing the monitor or
training code.

## Streamed vocabulary head: RTX 5080 + RTX 5070 Ti, 65K context

To opt in on the grouped BF16 CUDA production run, add
`--streamed-lm-head-training --lm-head-chunk 4096` to the owner invocation.
The owner passes the resolved runtime settings to its peer. Keep
`NATIVE_GPU_LOG=0` for this throughput mode. Use the CLI on resume: checkpoint
bootstrap clears inherited `MINI_LLM_*` environment flags before loading the
saved runtime, so an environment-only opt-in does not override a checkpoint.

The streamed head projects one tile, computes CE and overwrites the logits in
place with their gradient, and applies the two head backward GEMMs before
moving to the next tile. It skips replay of the vocabulary projection on long
contexts and retains the grouped trainer's original supervised-token
normalization. Validation, finite tracing, and per-GPU diagnostics keep the
existing two-pass path. The production default is unchanged. Remove both trial
settings to roll back. The different long-context tile size changes the order
of BF16 gradient accumulation; this is not a bitwise-equivalent resume.

A bounded real-data A/B resumed both cases from step 27,200. Both executed 512
owner draws, 512 capped peer draws, and 3,151,112 supervised tokens. The live
benchmark scheduler was bypassed in both legs because this checkout lacks
`benchmarks.reasoning_v2`; the production checkpoint was not a save destination.

| Run | Step time | Supervised tok/s |
|---|---:|---:|
| Two-pass, 1,024-row long tiles | 93.13 s | 33,837 |
| Two-pass, 4,096-row tiles | 89.90 s | 35,052 |

A later activation check found that the original environment-only streaming
switch was cleared on resume. This **3.6% gain on one matched update** measures
the tile setting, not the streamed path. The `--alternate-streamed-lm-head` option in
`devtools/perf/model_b/benchmark_dual_resolution_full_model_0102d.py` also permits fixed-shape
A/B runs with all labels scored (`--score-last-k` equal to `--context`).

### Follow-up: dense replay, peer drain, and the checkpoint cutoff

Keep the streamed-head settings above and add `--dense-ffn-cache-only-replay`.
Long-context block replay can then omit the dense FFN output when backward
already recomputes gate/up from its input. This is independent of the LM-head
change. `--alternate-dense-replay-cache` measured **13.4–13.9%** higher fixed-shape
65K throughput. The earlier real-shard replay comparison used environment-only
flags and did not activate the change. See the verified CLI A/B below.

For the peer window, copy the peer JSON to a new trial file, change its log path,
and add `"MINI_LLM_SHORT_BATCH_WINDOW": "32"` to its `env` object. Leave the
owner's `--short-batch-window 512` unchanged. A smaller peer window reduces the
already-sampled work that must drain after the owner finishes. An earlier
three-step A/B with 4,096-row head tiles measured **36,678** supervised tok/s
with the 128-draw peer window and **39,056** with 32. The peer
included fewer draws and the updates are not bitwise comparable.

`--dual-resolution-checkpoint-threshold 16384` keeps block replay above 16K but
skips it for intermediate lengths. This measured about **9%** higher throughput
in fixed 16K runs on both cards. With the 32-draw peer window, a two-update
real-shard A/B processed the same 5,080,768 supervised tokens: **38,407** tok/s at
8K versus **39,052** tok/s at 16K. Sampled device usage with the 16K cutoff reached
14,124 MiB on the RTX 5080 and 13,840 MiB on the RTX 5070 Ti. These are not exact
peaks. The synthetic 24K no-replay case left under 700 MiB on the 5080, so keep
more headroom rather than raising the cutoff further. A separate two-update
trial with a **16-draw** peer window and the 16K cutoff reached **39,781 supervised
tok/s**, with different peer membership. Compare logged batch sizes and
validation before adopting the smaller window for a continuation.

The code now also avoids allocating a zero residual gradient inside Model B
blocks and reuses the packed QKV gradient workspace. Keep the packed backward
chunk at 8,192 rows; 16K and 32K chunks did not improve the fixed 65K pass.
`MINI_LLM_MATRIX_POOL_BF16_LOCAL_UPSTREAM=1` is a separate experimental CUDA
option: it improved the 65K synthetic pass by about 1%, but has small gradient
rounding differences. The environment-only switch did not activate it in the
earlier real-shard resume trials. Leave it off for the recipe above. The existing 64-wide CUDA
local-backward tile beat both tested alternatives; enabling empty-global-tile
skipping was also slower in the 65K case.

These were short A/B runs from the production checkpoint, not sustained
throughput, memory-stability, or convergence tests. Both legs bypassed the
unavailable live benchmark scheduler; production checkpoint metadata was
verified unchanged.

### Follow-up: reuse of long-context SwiGLU scratch

The CUDA BF16 dense FFN backward path now overwrites a private, recomputed gate
activation with its gradient after the last read. There is no new launch flag.
It does not modify retained or routed activations, and the targeted CUDA tests
compared both the hidden and parameter gradients bit for bit. The full-size 65K
A/B measured 512 MiB less live allocation at each SwiGLU backward boundary;
full-model compute throughput was effectively unchanged.

With that change active, two mixed-shard updates from step 27,200 compared the
16K and 20K activation-checkpoint cutoffs on exactly 5,080,768 supervised tokens:

| Cutoff | Training time | Supervised tok/s | Max sampled RTX 5080 memory |
|---|---:|---:|---:|
| `16384` | 130.07 s | 39,062 | 14,432 MiB |
| `20480` | 129.34 s | 39,282 | 14,768 MiB |

The 20K cutoff is an optional test, not a new default: the 0.6% increase comes
with higher sampled VRAM, and the two-update trial does not establish long-run
stability. Keep 16K for more memory headroom. The packed gate/up path was slower
on both GPUs, and FFN backward row tiling did not improve throughput in the
operator screen. Increasing the streamed LM-head tile to 8K or 16K improved
the fixed 65K pass by less than 1%; the real-shard recipe keeps the 4,096-row tile.

### Verified resume flags and short-group FFN padding

Keep `--dual-resolution-checkpoint-threshold 16384` and the 32-draw peer window.
Use the owner flags `--streamed-lm-head-training --dense-ffn-cache-only-replay
--compact-grouped-ffn-padding` with `--lm-head-chunk 4096`. The padding option
skips only trailing padding rows in batched, non-checkpointed Model B FFNs once
padding reaches 10%. Genuine context rows remain even if their CE label is
masked. Attention shapes, source accounting and supervised-token weighting do
not change. GEMM rounding can differ slightly.

| Matched real update | Supervised tok/s |
|---|---:|
| Both fast paths off | 39,790 |
| Streamed head and cache-only replay, verified active | 43,292 |
| Fresh full-FFN control, both fast paths active | 43,359 |
| Same control with padding compaction | 44,402 |

All four cases used 512 owner draws and the same 384 capped peer draws. The
compacted run omitted 70,530 padding rows per owner FFN layer. A separate
three-update run with the production peer cap reached **44,304 supervised tok/s**
across 8,111,849 supervised tokens. Max sampled usage was **14,063 MiB / 13,780
MiB** on the 5080 / 5070 Ti. These samples are not peak guarantees and the
trials did not cover validation. `--benchmark-suite ''` kept the unavailable
live benchmark scheduler off; the production checkpoint was read-only.

### Optional peer draw pool: 512 initial, 16-draw refills

To try the carry-over scheduler, change only `--heterogeneous-peer-config` to
`ops/training/heterogeneous/configs/model_b_5070ti_peer_pool512.json`. Keep the owner at a 512-draw
window and the activation-checkpoint cutoff at `16384`. The peer's
`draw_pool` setting replaces its fixed sampling window, not its execution cap
or the 8,192-row short-batch budget.

The peer regroups carried draws with enough new draws to reach 512 at the start
of each update. Group order favors the oldest pending draw after grouping by
source and length. If all groups finish before the owner, the peer draws 16 more
at a time. The peer checks for `finish` between execution groups and waits for
its CUDA stream before submitting the next one. Unstarted draws carry forward;
only completed groups contribute gradients and counters.

Checkpoints store pending shard offsets in `heterogeneous_state.peer_pending_draws`,
not token arrays or GPU activations. Resume with the matching local dataset and
pool configuration. Switching to the fixed-window peer while draws are pending
is rejected rather than silently dropping them. A mixture change with pending
draws requires `--allow-nonexact-resume`: still-active source/shard paths retain
their saved windows (with shard indexes remapped if needed); removed or disabled
sources and removed shards are discarded with a warning and a checkpointed
`pending_peer_draws_mixture_transition` history entry. RNG state and historical
counters are retained. This does not bypass pool-size or context safety checks.
Rejected-step replay restores both the sampler and its pending queue. Inspect `peer_carried_in`,
`peer_new_draws`, `peer_refills`, `peer_pending`, and `peer_drain_s` in the
`HETEROGENEOUS` log line.

A short real-shard run carried 6 draws into the second update, topped up with
506, and saved 50 pending draws. Resuming from that trial checkpoint restored
all 50 and added exactly 462 new draws. The first two updates averaged 43,757
supervised tok/s versus 44,041 in a previous fixed-32 trial over the same owner
updates, with different peer membership. This verifies the scheduler and real
resume, not a speedup over the fixed window.
