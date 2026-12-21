# Model D: opt-in paired semantic training

This is an experimental **single-device or fixed owner/peer** phase, not a change to Model D or its
inference architecture. The question is whether subsequent CE training improves
at a matched token or compute budget. No such transfer result is established.

## Running a bounded trial

Use a new run root and check GPU ownership and disk space first. A full native
checkpoint includes all FP32 AdamW masters and moments and retains a `.previous`
generation. Do not point this at production output. From the repository root,
with one idle CUDA device already selected via `CUDA_VISIBLE_DEVICES`:

```sh
.venv/bin/python train_model.py --model model-d --backend cupy --precision bf16-mixed \
  --objective ar --optimizer adamw \
  --jepa-config research/model_d/jepa.json \
  --tokenizer-path ../logical_pair_generator/tokenizer.json \
  --context-length 4096 --grad-accum-steps 2 --lm-head-chunk 1024 \
  --peak-lr 1e-3 --warmup-steps 2000 --min-lr-ratio 0.03 --total-steps 100000 \
  --val-interval 1 --save-interval 2 --max-run-steps 2 \
  --checkpoint-dir ./checkpoints/paired_trial/model_D
```

The schedule arguments above match the [Model D training notes](model_d_dclm_4k.md);
`--max-run-steps` bounds this invocation, not the schedule. The example batch of
32 pairs is a starting point, **not** a demonstrated memory limit. Reduce it or
use block replay for memory pressure. For a CPU fixture use `--backend numpy
--precision float32`; Model D's native CUDA attention requires BF16. This driver
uses only the switches listed in `apps/training/jepa.py`, not the live benchmark
scheduler or restart supervisor. Do not pass `--batch-size`: a batch
here counts positive pairs, not conventional documents.

### Adjust the semantic loss

Set the top-level `"jepa_cost_ratio": 1.0` in the paired JSON or pass
`--jepa-cost-ratio 2` to double the semantic contribution on both replicas.
For ratio `r` and warmup factor `w`, the default weights give
`total = CE + r × w × (0.1 × alignment + 0.1 × variance + 0.01 × covariance)`.
This scales the loss and semantic gradients before global clipping. It is not
an enforced percentage of the total loss or a learning-rate change. `0.5`
halves the contribution; `1` preserves the original behavior. Use a finite,
nonnegative number. `0` zeroes the semantic objective but keeps the paired
forward, diagnostics and optimizer clocks (including AdamW decay/momentum).
For ordinary CE without the head, omit `--jepa-config` instead.

The CLI flag overrides the JSON on a new run. Paired resume uses the saved
ratio (1 for older checkpoints), not the JSON value. To deliberately change
the objective on resume, pass the flag again with a new value; the next save
records it. For controlled comparisons, use separate fresh destinations.
The log shows `jepa_cost_ratio` and the effective scale after warmup.

### Centered cosine experiment

Use `--jepa-alignment centered_cosine` with the existing JSON, or set
`"alignment": "centered_cosine"` inside `loss`. New runs default to `cosine`;
the CLI overrides the JSON. Resume uses the saved alignment (legacy: `cosine`)
and rejects an explicit switch. Start a separate run for each objective.

For alignment only, subtract one differentiable mean over the 2B positive
embeddings in **each local microbatch** before cosine normalization. Its backward
pass subtracts the same joint mean of the incoming alignment gradients. Neither
negative examples nor other microbatches or replicas contribute. The decoder,
head, CE, per-side raw VICReg statistics and gradient reduction are unchanged.
This removes the benefit of a shared translation; it does not constrain the raw
mean to zero or force logically different examples apart.

`positive_cosine` always measures raw similarity. `alignment_cosine` is one minus
the active alignment loss before weighting. Validation logs both raw and centered
positive/unrelated cosines, gaps, negative margins and strict wins. Centered
negatives use the mean fitted only on A and B. `val_common_energy` is squared
norm of the positive mean divided by mean squared norm; `val_directional_concentration`
is squared norm of the mean unit vector. Both are local estimates, not population
statistics. `semantic_to_ce_grad` is the preclip final RMSNorm gradient norm ratio
(blank when CE norm is zero). Existing CSV headers are retained on resume;
validation details remain in `evaluation_json`.

### Training history, console and sampling

The owner automatically writes `model_D.csv` **beside** the checkpoint (for
example `checkpoints/jepa_dual_trial/model_D.csv`), outside checkpoint rotation.
Use `--log-file /path/to/run/model_D.csv` for another location. Fresh runs and
forks require a fresh log. In-place resume appends to the same file; older
checkpoints without logs start at the next reported step. Each row includes
`checkpoint_dir` and the invocation's `start_step` so replayed steps after a
rollback remain distinguishable. Each reported row is flushed in both console
modes. No peer log is needed to recover the combined update metrics.

`ce` is the training loss component before the update; `val_ce` uses the
post-update model on both positive views of the next eval microbatch, weighted
by valid targets, excluding negatives. `val_cosine_gap` subtracts unrelated
cosine from positive cosine. Validation columns are blank between evaluations;
`evaluation_json` retains the full validation record, including classification
breakdowns, iteration metrics, dimension SDs and spectrum. Validation advances
the eval cursor, so compare the same validation ordinal across matched runs.

Text is the default. `--log-interval 1` reports every update; larger values
report the current step at that interval, at validation and at the final step.
Progress appears every 64 prepared microbatches and at each replica's final draw.
`Step` shows total loss, rates, LR and global gradient norm. The JEPA lines
separate CE, weighted semantic loss, raw / weighted terms and positive cosine.
`Sampling` reports the one verified train source, A/B token totals, average view
length and next cursor (shuffled shard position, not a corpus shard ID). There
is no invented per-source mixture or independent A/B CE. `target_fill` uses
nominal capacity = pairs × 2 × context; `physical_fill` uses actual decoder rows.
Timing includes sampling, packing, exchange and both optimizer steps, not eval
or checkpoint I/O. `--jepa-log-format json` retains machine-readable runtime and
step records, including full evaluation spectra, without sampling progress lines.

### Two GPUs: RTX 5080 owner and RTX 5070 Ti peer

Experimental; verified with two CPU processes, **not yet validated on both GPUs**.
Check `nvidia-smi -L`, both GPUs' availability and `df -h /dev/shm` first. This
[paired profile](../ops/training/heterogeneous/configs/model_d_5070ti_peer_jepa.json)
uses the same UUIDs as the [Model D CE setup](model_d_dclm_4k.md). Select only
the owner in the shell. Allow at least 3 GiB of free shared memory for the
reused FP32 exchange and batch archive, ~8 GiB of pinned owner optimizer state,
and space for two checkpoint generations. Use a fresh destination. The following
is a **bounded two-update trial** from the repository root, not a production run:

```sh
CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python train_model.py --model model-d --backend cupy --precision bf16-mixed \
  --objective ar --optimizer adamw --jepa-config research/model_d/jepa.json \
  --tokenizer-path ../logical_pair_generator/tokenizer.json --context-length 4096 \
  --grad-accum-steps 32 --peak-lr 1e-3 --warmup-steps 2000 --min-lr-ratio 0.03 \
  --total-steps 100000 --max-run-steps 2 --val-interval 2 --save-interval 1 --log-interval 1 \
  --heterogeneous-peer-config ops/training/heterogeneous/configs/model_d_5070ti_peer_jepa.json \
  --acknowledge-heterogeneous-fork --checkpoint-dir ./checkpoints/jepa_dual_trial/model_D
```

`--grad-accum-steps` counts **owner** microbatches. The profile adds exactly
`jepa_microbatches` peer draws: (32 + 32) × 32 = **2,048 pairs/update**. Change
these counts deliberately before starting, not on resume. The fixed split is
not a measured load balance. The profile requests consumer kernels, full owner
AdamW offload, 256-wide packing, 1024-row CE tiles and a 4096-row residency
budget with replay above it. The peer inherits the owner's numerical environment
and writes diagnostics to `logs/jepa/peer/model_D.log`.

One owner `PairStream.take` supplies disjoint, intact microbatches for both
workers. The native CE peer's timing-dependent refill/pending pool is not used:
the global token and pair denominators must both be known **before** backward.
The peer has no optimizer or independent cursor. The owner sends current native
backbone and head weights and the exact prepared batches via local shared files.
Both replicas divide CE by global supervised tokens and semantic terms by global
microbatch count, with VICReg computed within each microbatch. The owner adds
both FP32 gradient sets before one global clip and one update per optimizer.
`peer_drain_s` is the owner's wait for export, not the peer's computation time.
There are no deferred draws. A failed exchange aborts the step, never a silent
owner-only update. Evaluation and checkpoint publication remain owner-only.

To resume, keep the same owner UUID, checkpoint directory, paired JSON, tokenizer
and peer profile, **replace** `--acknowledge-heterogeneous-fork` with
`--resume-from ./checkpoints/jepa_dual_trial/model_D`, and keep the run bounded.
The saved `jepa.peer` contract must match; switching between single and paired
replicas mid-phase is rejected. The CE peer JSON is not a paired profile.

### Execution policy

For a **new** paired phase, `mini_llm/runtime_defaults.py` selects the measured
`consumer-gpu` path on the RTX 5070 Ti with native 16-layer, width-1024, stride-16
Model D, CuPy BF16 and 32 pairs/microbatch. Other automatic configurations keep
the reference path. The 65,536-token architecture, `--context-length` view limit,
`--jepa-pack-width` and physical rows per batch are different quantities.

* Default pack width 256, compact FFN padding, 1024-row CE chunks. Disable
  compaction with `--no-compact-grouped-ffn-padding`. For the original measured
  control use `--runtime-profile reference --jepa-pack-width 0 --optimizer-offload full
  --activation-checkpoint block` in a clean environment.
* Below 32 microbatches/update and with at least 15,360 MiB free before model
  construction, default to device AdamW and block replay, with
  `--model-d-split-replay-mib 256`. This retains intermediate attention inputs,
  not all layer tapes. `--model-d-resident-ffn-mib` remains independently editable.
* At 32 or more microbatches/update or with less free VRAM, default to full
  optimizer offload (~8,197 MiB pinned host state). With at least 12,288 MiB free,
  use a 4K allocation bucket and `--jepa-resident-rows 4096`: retain tapes through
  that **physical** count, replay larger batches. Below that memory gate use
  block replay. These are placement heuristics, not memory guarantees for unseen
  lengths, large custom heads or concurrent GPU users. No automatic batch changes.
* Explicit placement and checkpoint settings win on setup. Explicit
  `--activation-checkpoint none` requests unrestricted residency unless a row limit
  is supplied; avoid this with device AdamW on 16 GiB. `--jepa-resident-rows 0`
  forces replay. Use `--optimizer-offload full` to leave more GPU headroom.
  Startup prints the resolved policy; update metrics include physical rows, FFN
  rows and counts of packed and replayed microbatches.
* The measured profile uses fixed-order FP32 RMSNorm scale reductions and groups
  repeated token IDs in original order for the tied embedding gradient. Disabling
  `MINI_LLM_ORDERED_PARAMETER_REDUCTIONS` sacrifices byte-exact reproducibility.
  This switch is not set by ordinary CE. See the [matched trials and reproduction
  recipe](../research/model_d/README.md#paired-semantic-training-on-the-rtx-5070-ti).

### Phase and restart rules

* Omit `--jepa-config` or use `{"enabled":false}` for standard CE. This option
  is never inherited. No dataset, semantic tensors or semantic code are required
  by the ordinary path. In particular, **omitting the flag on resume means CE**.
* To enter from standard Model D, use `--resume-from` on a complete, inactive
  native AR AdamW checkpoint and a **new** checkpoint destination. Use the same
  precision and tokenizer. Omit schedule overrides to inherit the saved schedule.
  Explicitly set `--grad-accum-steps` for this phase: inherited production draw
  counts can be very large. Training continues from the trainer step and actual
  AdamW step, including FP32 masters, moments and per-parameter birth steps.
  The new head starts at local step zero. No partial `--init-from`, hybrid Muon
  conversion, streaming-source fork or active KV adaptation is supported.
* For a deliberate final cosine cooldown after warmup, explicitly lower `--total-steps`
  on paired resume to an absolute step above the saved step. This changes the schedule,
  unlike `--max-run-steps`. For example, from 2680, `--total-steps 3000` gives 320
  updates from the last saved LR to `peak_lr * min_lr_ratio`. The checkpoint records
  the anchor and original horizon in `jepa.cooldown`; subsequent resumes must keep
  the new horizon (or omit the flag). No second shortening, extension or change to
  warmup, peak or floor is accepted. Optimizer clocks and data cursors continue.
* To fork a structural run before the first train pass ends, use a fresh checkpoint
  directory and `--jepa-random-validation-fork` once, with validation enabled and
  no explicit structural split in the JSON. This checks the old cursor against
  the processed count and reserves a fixed random sample from the unconsumed
  shuffled suffix. Training retains the original order minus those pairs, even
  on wrap. Explicitly passing the pre-cooldown `--total-steps` on this fork
  restores the original curve at the current update (not a new warmup).
  The fork retains optimizer state, not an undo of earlier cooldown updates.
  Subsequent resumes use the fork checkpoint without the fork flag.
* For exact paired resume, repeat the paired command with `--resume-from` pointing
  at the paired directory, retaining the settings, device/backend, offload policy,
  tokenizer, generator files and `--jepa-config`. No dropout or sampled model
  operations are introduced. Both split cursors, seed and inventory fingerprints,
  loss/head config, phase steps, pairs and A/B supervised token counters are in
  `training_state.json` under `jepa`. Its `runtime` record pins the environment,
  packing and replay policy; no fresh device-dependent selection on restart.
  Conflicting paired runtime settings are rejected. Legacy paired checkpoints
  without this record keep their original unprofiled, unpacked execution. The
  paired runtime is not imported as a CE policy on phase exit. The paired loader
  stages FP32 optimizer arrays on the host instead of duplicating them on GPU.
  `--val-interval 0` disables evaluation and
  its stream. The native staged save writes `optimizer_state/auxiliary.npz`
  alongside the ordinary optimizer, never under `model_params/`. It contains
  head compute weights and FP32 masters/moments. The head uses another instance
  of the **same AdamW** so its local bias correction, LR multiplier and archive
  are independent. Matrix decay and no-decay norms/scalar use native Parameters.
* For CE return, use the ordinary Model D command, `--resume-from` the paired
  checkpoint, a **different, new** `--checkpoint-dir`, the desired CE data,
  matching tokenizer, and explicit CE context, batch/accumulation and schedule
  settings. Do not pass the paired config. Use the normal data-transition rules
  (`--allow-nonexact-resume` where required). A phase change is not an exact
  continuation of the CE data stream. The native loader sees only backbone
  weights and AdamW state. No semantic updates occur; retain the source for a
  paired restart. Normal generation uses the same native checkpoint loader.

## Input and isolation

The [example JSON](../research/model_d/jepa.json) resolves `dataset` relative
**to the JSON**. The external `logical_pair_generator/production/README.md`
describes `jepa_10m`: 4,000 published shards, 9,407,620 train and 592,380 eval
rows reported at completion. These are distinct indices, not guaranteed distinct
meanings or a leakage-proof split. `mini_llm/data/jepa.py` inventories only
numbered directories with `verified.json`, checks manifest/tokenizer identity,
checks compressed hashes before reading, validates row identity, structural
split assignment, verification and content IDs, and caches one shard per split.
A seeded, repeatable permutation of shards and rows cycles in a fixed order.
A changed inventory invalidates the cursor. Bad records and overlong views fail
rather than truncating or silently changing the sample.

Training reads **only** `positives.jsonl.gz` train `ids_a` and `ids_b`. No text
retokenization, labels, research fields or negative IDs enter the decoder.
New paired runs with validation enabled default to `"validation_split": "random"`
(top-level JEPA JSON). Before sampling, reserve one fixed `pairs_per_batch` bank
uniformly without replacement from all verified **train** indices, seeded by
`--seed`. Both views stay together, and neither GPU trains on reserved indices.
The export's structural eval rows remain quarantined. This is an index split,
not semantic deduplication. Repeated validation uses the same small bank; its CE
is comparable over time but rare families and negatives may be underrepresented.
`--val-interval 0` reserves no rows. `"validation_split": "structure"` retains the
original rotating out-of-structure evaluation. Resume inherits the saved policy
(legacy checkpoints: structure); changing it requires a new run. The startup
summary and evaluation JSON identify the policy. Random holdout changes the
training cursor identity; a legacy screened prefix is not valid for this stream.

Evaluation joins held-out indices and research identities to `pairs.jsonl.gz`,
selects the negative in the exported representation (including cross-format),
and tokenizes it without structural additions. Reports preserve the generator's
`incompatible`, `partial_compatibility`, `a_entails_b` or `b_entails_a` label.
Missing negatives are excluded from discrimination, not counted as failures.

The reference and evaluation paths give each view a separate row no longer
than the longest actual view, without persistent generation state. Logical rows
`i` and `B+i` share `batch.indices[i]`. Training can instead place complete
views by best-fit decreasing within the **same** microbatch. Each starts at a
multiple of the sparse stride to preserve historical sampling phases. Relative
position IDs restart at zero; document IDs isolate convolution, both local
windows and sparse attention. Shifted labels and masks are copied per view,
never across boundaries. Padding has ID -1. Compact FFNs keep all actual rows
and just enough isolated padding for 128-row alignment. A gather restores
logical order before semantic attention; its backward uses the inverse mapping
and zeroes padding. No token-by-token semantic mask is needed. If a view does
not fit, the capped width is unaligned or packing saves no rows, the complete
microbatch falls back to separate rows. This never truncates a view or changes
which pairs contribute to VICReg. The content mask
excludes all padding, not punctuation. The generator's tokenizer has no BOS;
`exclude_bos` is therefore vacuous. Each content token predicts its successor,
including the final EOS target. `exclude_eos:false` includes one terminal EOS
state in semantic pooling/attention only, with no additional CE label.

## Computation and configuration

`DecoderLanguageModel.forward_body` returns **post-final-RMSNorm** hidden states
before vocabulary projection. `mini_llm/jepa.py` gives those states to the
native streamed CE head and to `mini_llm/model/semantic_head.py`. It adds their
adjoints in FP32 and calls `backward_body` once. Activation checkpoint replay
is the normal optional decoder replay. No separate encoder, predictor, teacher,
detached view, EMA, or inference state is involved.

* Start with a masked FP32 mean (or `pooling: "last"` for last valid token).
  For `iterations > 0`, project K and V once. Each shared read uses
  `softmax(RMSNorm(s) WQ Kᵀ / sqrt(dk)) V WO` over that view only, without
  RoPE. Replace `s` or add the read multiplied by one learned scalar initially
  `1/N`. After exactly N reads, project `RMSNorm(s) WP`. BPTT sums the K/V
  contributions before the two projection backwards. Semantic attention is
  linear in row length per iteration, with no token-by-token attention matrix.
* One head and tied iterations are fixed. `state_dim` must match the backbone
  and output width. Defaults: 1024 state, 128 query/key, 1024 value, 512
  embedding. Matrices total 2,883,584; two RMSNorm scales give 2,885,632,
  plus one scalar for residual updates. N=0 registers only 525,312 parameters.
* Ablations: A ordinary CE; B/C/D/E set `iterations` to 0/1/3/5 with
  `update: "replacement"`; F uses 3 and `update: "residual"`. Use independent
  run roots from the same starting backbone. For a paired-data CE control with
  no branch use the benchmark's `head=None` API, not zero-weight head training.
* The streamed CE denominator is the sum of **all** supervised tokens across
  both views and the optimizer update. Pair counts never scale CE. Cosine
  distance uses `sqrt(sum(z²)+1e-16)` per norm. `mini_llm/jepa_loss.py` uses
  raw projected embeddings, separate centered sample covariance per view
  (`B-1`), mean hinge `max(0,target-sqrt(var+epsilon))`, and squared off-diagonal
  covariance sum divided by embedding width. Average views, then microbatches.
  These reductions, masked means and semantic softmax use FP32. The three
  provisional weights are 0.1/0.1/0.01; target 1, variance epsilon 1e-4.
  `semantic_warmup_steps` ramps all three from the first local update;
  `head_lr_multiplier` affects only the head. Global clipping covers both groups.
* **VICReg uses only the local microbatch**, normally 32 distinct indices per
  view, minimum two for tests. `--grad-accum-steps K` averages K losses, not a
  covariance of 32K embeddings. No embeddings are exchanged between GPUs. B=32 gives
  at most 31 nonzero covariance modes per view; small batches can be noisy.
  Increase actual pairs per batch where memory allows; the optimal size and
  weights are unknown. The regularizer penalizes collapse, not a guarantee of
  informative embeddings. No SIGReg or alternative loss is active.

Training reports unweighted CE (coefficient one), raw/weighted objectives,
positive similarity, total loss, global gradient norm and rates. At validation
intervals the pre-clip `ce_final_norm_grad` and `semantic_final_norm_grad` are
separate L2 norms of the **backbone final RMSNorm scale** gradients accumulated
across microbatches, not whole-model gradient norms. This avoids a second
backward. Held-out metrics after the update include iteration entropy, change,
cosine and norm; positive-view norm, dimensionwise standard deviation, spectrum
and entropy effective rank (zero for zero spectrum); all off-pair A/B cosine;
and strict positive-over-negative accuracy and margin overall and by class.
Spectral diagnostics use the smaller Gram matrix on CPU only at evaluation.

## Bounded measurements and checks

On real training pairs, the optimized path reached **9,904–9,911 supervised
tok/s** vs **1,279–1,283** on the original matched two-microbatch workload.
At 32 microbatches per update, a **different** workload, full offload reached
**14,029–14,067**. These are complete warmed updates excluding data preparation,
validation and checkpoint I/O, not bootcamp throughput. See the linked study
for matched fingerprints, memory, stage times and exact restart checks.

### Original synthetic control (before paired runtime optimization)

RTX 5070 Ti, CuPy 14.2, native 713,347,840-parameter Model D, BF16 mixed,
full host AdamW offload, no block replay. Eight synthetic pairs of equal length,
one microbatch/update, one warm-up and three timed updates per case, synchronized
wall time including clipping and optimizer. CUDA events isolate head work
(exclude the loss). Peak is live **CuPy pool allocations** in the instrumented
warm-up, not total process VRAM, driver workspaces or pinned host memory.

```sh
MINI_LLM_BACKEND=cupy MINI_LLM_OPTIMIZER_OFFLOAD=full OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m research.model_d.benchmark_jepa --pairs 8 --steps 3 --lengths 32 64
```

| Tokens/view | Readout | Supervised tok/s | Pairs/s | Head fwd/bwd ms | Peak MiB |
|---:|---|---:|---:|---:|---:|
|32|CE|614.2|9.60|—|5079|
|32|N=0|613.4|9.58|0.051 / 0.049|5090|
|32|N=1|611.7|9.56|0.141 / 0.215|5111|
|32|N=3|611.0|9.55|0.256 / 0.393|5111|
|32|N=5|611.8|9.56|0.371 / 0.564|5111|
|64|CE|1108.5|8.66|—|5947|
|64|N=0|1108.8|8.66|0.058 / 0.051|5958|
|64|N=1|1103.3|8.62|0.168 / 0.266|5980|
|64|N=3|1104.0|8.63|0.283 / 0.466|5980|
|64|N=5|1102.4|8.61|0.401 / 0.650|5980|

A separate pre-integration native CE loop at 32 tokens/view measured 611.7
and 611.9 tok/s after warm-up. CE rows in the table use the matched native
body, CE and AdamW path with no head; pairs/s there is a workload unit. These
short, offload-heavy timings exclude file I/O, evaluation and checkpointing.
They do not establish production overhead, multi-GPU speed or learning gains.

On eight actual held-out pairs, one full-model BF16 probe of a 55-token view
found relative embedding L2 differences 0.0189–0.0194 (cosine ≥0.99981)
between standalone and different batch shapes. At fixed shape `[2,107]`,
changing the partner, reversing the unrelated neighbor or changing the pad IDs
left both valid hidden states and embeddings bit-identical. Do not expect
bitwise parity across BF16 matrix shapes. CPU isolation uses the tiny Model D
fixture with both local windows, sparse phases and temporal convolution active.

```sh
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/test_jepa*.py tests/test_semantic_head.py tests/test_model_d_jepa.py \
  tests/test_model_d.py tests/test_model_d_inference.py tests/test_model_d_migration.py \
  tests/test_checkpoint_transactions_0104a.py
# Only on an idle selected NVIDIA GPU:
MINI_LLM_BACKEND=cupy .venv/bin/python -m pytest -q tests/test_model_d_jepa.py tests/test_jepa_packing.py tests/test_local_sparse_attention.py -k cuda
```
