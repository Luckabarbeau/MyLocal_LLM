# Training failure capture/replay: contracts and implementation plan

Status: bounded host failure capture, bundle validation/payload loading, and
deterministic CPU recovery-oracle tests are implemented. **Automatic OOM recovery
and a standalone model/optimizer numerical replay runner are not implemented.**
The remaining sections distinguish the implemented capture from the full replay
contract and planned extensions.

## Enable capture on the next restart

Add these options to the existing native training command:

```sh
--failure-capture-dir ./logs/failure_captures \
--failure-capture-max-mib 256 \
--failure-capture-max-batches 128
```

Capture is independent of `NATIVE_GPU_LOG=0`. Both owner and peer record their
actual execution batches under a shared run ID. Startup prints
`Failure capture enabled [owner-cuda]`; the peer prints its corresponding message
in the configured peer log. On an ordinary training exception, the exception
notes give the saved bundle path. Capture re-raises the original exception; the
trainer's separate `--max-restarts` policy decides whether to retry.

Healthy updates retain a bounded in-memory history; they do not write payload
bundles. The budget is per process and accounts for retained JSON/array payloads,
not total process RSS or the temporary copy of an incoming batch. Payloads can
contain training text/tokens and local paths: keep the directory private.

Each failure is published atomically to a separate role-specific directory with
`manifest.json`, uncompressed `arrays.npz`, and `checksums.json`. Capture errors
must never replace the original training exception. A hard kill, OS OOM kill or
machine crash cannot flush the in-memory history. Owner failure can also produce
a secondary peer-stop bundle; compare roles, exceptions and the common run ID.

Validate a bundle without GPU initialization:

```sh
python -m mini_llm.diagnostics.failure_capture /path/to/saved-bundle
```

### Model D CUDA progress

With failure capture enabled, each Model D CUDA worker keeps a private rolling
history during `train_step`. No extra flag, CUDA event, synchronization or
per-batch disk write is required. Restart with the existing full command to load
new code. At the default budget, up to 512 KiB of the per-process payload budget
is reserved for 1,024 completed checks and 128 FFN attempts. These histories
roll independently of the batch ring and can span updates.

The optional `gpu_progress` section of `manifest.json` distinguishes:

- `completed_syncs`: host observations immediately after a successful nonempty
  RoPE position validity read. This establishes progress on the recorded stream,
  not on every GPU stream. Cached/prepared positions can skip this check.
- `ffn_attempts`: selected host dispatch paths **before** calls, not proof of GPU
  completion. For example, `triton_down_swiglu_wide` followed by `down_wgrad`
  records which producer was selected before attempting the weight gradient.

Records use Unix `time_ns`, `monotonic_ns`, the last completed `trainer_step`
(the in-flight update is one higher), one-based `execution_batch`, zero-based
`blocks.N` pair names, phase, physical and active rows, and stream pointer.
Use the **owner** bundle and matching `krcWatchdog_IMPL` timestamp (including
UTC offset) from the restart log, not the later Xid or exception timestamp:

```sh
MINI_LLM_BACKEND=numpy .venv/bin/python -m mini_llm.diagnostics.failure_capture \
  /path/to/owner-bundle --watchdog-time '2026-12-17T20:56:04.605717-05:00'
```

`sync_to_watchdog_ms` is the signed wall-clock difference (watchdog minus last
observed sync). `sync_to_exception_ms` uses the monotonic clock at capture entry.
Neither measures kernel duration; compare only matching incidents on the same
host, allowing for wall-clock adjustments. A missing sample is not a stall.
Older bundles still load without `--watchdog-time`.

`load_failure_capture(path)` also returns restored immutable NumPy batch payloads
for regression tests. Inputs, targets, effective loss masks, host metadata,
source, execution index, phase and gradient weight are captured before forward.
Pool memory, runtime settings, exception traceback/notes and round-start sampler
state are included when available. Unknown/device metadata is described, never
coerced or copied from a GPU. Evictions, oversized records, recording errors and
unsupported values are explicit. Numerical replay is always marked unavailable
because no weights/optimizer snapshot is captured. The initial checkpoint path
is only a mutable reference, not a pinned numerical state.

This version does not reconstruct all original pre-grouping draws, device router
choices, or allocator contents. It does not reproduce GPU allocation addresses.
Recording can affect timing-dependent peer participation even though it does
not change the tensor calculations. `--failure-capture-dir ''` disables capture
if a checkpoint inherited an enabled directory.

## Established current behavior

The native training path aborts on a backward OOM. It adds execution context to
the exception but does not roll back or retry that update. Before the failure:

- Document draws, RNG, cursors, token counters, and grouping read-ahead may advance.
- Earlier microbatches and part of the current backward can mutate gradients.
- Backward caches are destructively consumed and cannot be reused for a retry.
- An independently accumulating peer can be computing or waiting on the protocol.

For a backward-stage failure, parameter updates and optimizer state updates have
not yet run. This is **not** a general transactional guarantee for exceptions
inside optimizer execution or weight publication.

Nonfinite peer-export rejection has a different bounded-retry mechanism. Its
replay cap is currently an upper bound: an asynchronous finish can stop the peer
before that cap. Counts and supervised-token totals are not complete batch
identity. Therefore current peer replay must not be described as unconditional
same-data recovery, nor as automatic OOM recovery.

## Numerical oracle first

`tests/test_training_oom_transaction_contract.py` injects a `MemoryError` after
real gradient mutation in execution batch two. It covers grouped/ungrouped
accumulation and block checkpointing on/off with the existing Hybrid-Muon trainer.

The tests establish two separate contracts:

1. **Current fail-closed behavior:** the exception escapes, no implicit retry or
   optimizer update occurs, but sampling and partial gradients are dirty.
2. **Test-only whole-update rollback:** clear all partial gradients, restore the
   round-start sampler, regenerate forward caches, and recompute all original
   draws. Compare inputs/targets/masks/document identities, normalized preclip
   gradients, loss/norm, parameters, optimizer state, sampler state and source
   metrics to a fault-free run. Compare the next update as well.

This validates that explicit CPU oracle, not production CUDA allocator recovery,
a heterogeneous rollback protocol, or post-optimizer failure recovery. Numerical
quality benchmarks cannot substitute for these comparisons.

## Recorder contract

Extend the existing per-GPU diagnostics rather than adding a parallel logging
system. Each role needs an independent bounded recorder linked by run ID, update
ID and weight version. Recording must remain opt-in, bounded and local.

### Always-on bounded context when enabled

- Effective runtime/model configuration, code revision and dirty patch identity,
  GPU/runtime/library versions, allocator policy and memory limits.
- Ordered source draws and ordered execution groups, including their mapping.
- Step/optimizer counters, phase and operation, actual shapes, dtypes and strides.
- Pool live/reserved bytes, driver-free bytes, cache census, trimming events.
- Round-start RNG/sampler state and per-batch stochastic seeds.
- Per-role draw count, supervised denominator, stop/sync messages and commit state.

Do not retain device tensors or backward tapes in the recorder. Copy payloads
from already available host data, never from CUDA tensors solely to log them.
Reserve recorder storage before failure; failure handling must not allocate GPU
memory. Bound both retained bytes and entries. Emit explicit truncation/completeness
information rather than silently presenting a truncated capture as exact.

### Replay payload, not just hashes

Store exact host inputs, targets and effective loss masks, or immutable shard
identities plus verified offsets and deterministic reconstruction. Record source
and document provenance, grouping/padding, attention/routing metadata, and all
stochastic decisions needed to reconstruct the forward graph. For Model C,
version the schema to include router selection and expert-dispatch membership.

Hashes verify payload identity; they cannot reconstruct it. Capture files contain
training text/token content and must remain local unless explicitly shared.

### State identity and failure publication

A fresh checkpoint reference alone does not identify the weights of an update
many steps later. A complete numerical replay requires either:

- a verified round-start model/optimizer snapshot; or
- a verified checkpoint plus a complete committed-update log sufficient to
  reconstruct every intervening update, including actual peer membership.

A shape-history replay may use different weights, but must label that limitation.
It is not a numerical reproduction. Do not silently write a partial update into
an ordinary production checkpoint. Publish failure bundles atomically to a
separate destination, preserving the original exception if capture itself fails.
Do not claim a valid snapshot for an exception during a partially applied
optimizer update.

## Two distinct replay modes

### Memory-history replay

Replay the retained shape/allocation/trimming sequence in a fresh process, then
the failing operation. Check payload hashes and role identity. Preserve relevant
live-buffer lifetimes; `empty(shape)` alone is not an equivalent workload. Record
whether weights, preceding history and external memory pressure match. Allocator
addresses and asynchronous scheduling cannot be promised identical across runs.

### Numerical recovery replay

Use an immutable whole-update fixture and pinned membership for every role. Inject
failures after partial backward at multiple positions, then perform a defined
rollback/recompute. Check that every target contributes exactly once and no stale
or duplicate gradient survives. Compare preclip gradients, clipping, parameters,
optimizer moments/master weights/ages, schedule progression, counters and sampler
state. Add a fault-free next-update comparison. GPU low-precision comparisons need
explicit justified tolerances, alongside strict CPU reference tests.

Recovery from backward, local nonfinite gradients, peer nonfinite exports,
optimizer failure and transport failure are separate protocols, not one generic
`except OOM: retry` branch. A peer must acknowledge abort/rollback before a retry;
a count cap must not be mistaken for pinned replay membership.

## Delivery order

1. Deterministic CPU transaction/recompute oracle (included here).
2. Bounded host recorder with schema, budget/eviction, checksums and atomic-failure
   tests; no automatic training retry.
3. Integrate recorder into owner and peer, including capture-failure injection.
4. Standalone replay that refuses incomplete numerical captures and has a distinct
   memory-history mode.
5. GPU fault-injection tests and fixed-membership peer rollback/replay parity.
6. Only then consider an opt-in automatic recovery policy. Keep fail-closed as
   the default until those numerical and protocol contracts are verified.
