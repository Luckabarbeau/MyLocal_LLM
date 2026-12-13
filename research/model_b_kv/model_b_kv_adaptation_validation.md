# Model B KV-only adaptation: workstation validation and pilot runbook

**Status:** validated for a bounded, separate pilot on the production workstation. No adapted checkpoint was promoted. The 525-update pilot has not been run; use a fresh, pinned **post-benchmark** production checkpoint for it. The measured source below was the latest completed checkpoint available for this validation, not a verified post-benchmark release candidate.

## Implementation and measured acceptance

- `--trainable-parameters token-kv-only` updates 40 token K/V matrices (41,943,040 of 379,718,656 model scalars). The forward graph and historical matrix pooling are unchanged. Frozen operations still backpropagate input gradients. Backward omits frozen vocabulary, Q/O, dense FFN, norm, compressed-history and pool weight gradients, and omits the frozen FFN's down-projection input materialization where it is not otherwise needed. The peer imports the whole model once, then exchanges only the active K/V matrices and gradients. Whole-matrix Muon is unchanged; no head-wise Muon mode was used.
- Validation source: trainer step **30085**, optimizer step **30135**, **70,151,548,876** supervised tokens, production LR **8.195445750044673e-5**. The source was copied to `checkpoints/model_b_kv_adaptation_validation/source_30085`. The original production checkpoint and its logs were not modified. Production scratch policy was preserved: 65,536 context; BF16 mixed; 16,384 recomputation threshold; 49,152 segmentation/offload thresholds; 12 resident layer inputs; streamed head, grouped FFN compaction, and full optimizer offload.
- CPU: 42 passed, 3 hardware-specific cases skipped, and one previously known heterogeneous contract test deselected. Small masked/packed BF16 parity: four cases passed on each GPU. On the real checkpoint, full vs. selective backward passed at 128, 512, 4,096, 8,192, 32,768 and 65,536 on both GPUs. Sampled logits, target log probabilities and CE matched exactly within each device; no frozen gradient was nonzero. Worst per-tensor relative K/V gradient L2 error was **0.301%** on RTX 5080 and **0%** on RTX 5070 Ti. These are within-device comparisons, not a bitwise comparison between the two GPUs.
- At 65,536, measured body backward including replay was **2.215 → 1.658 s** on RTX 5080 and **2.272 → 1.742 s** on RTX 5070 Ti. This single-shot probe runs full first and selective second; it is not a steady-state throughput benchmark. The CUDA pool reserved **10.42 GiB** at the measured backward boundary in both modes on both cards. This is a stage-boundary reservation, not exact peak VRAM or proof of a memory reduction. The single-device probe's peak host RSS was approximately 3.40 GiB per process, not the two-GPU trainer peak.
- Two disposable two-GPU runs used owner 32 plus peer cap 32 and a deliberate **2/6/2** stress schedule, not the production pilot's 25/400/100 schedule. Both finished without OOM or nonfinite updates, saw the same logged owner/peer execution-batch content and masks, and consumed **1,879,529 supervised tokens** each. The preserve run was interrupted at update 5 and resumed to completion. This verifies matching execution batches for these two probes only; it does not imply sample-identical comparison to accumulation 512.

| Two-GPU smoke metric | Preserve KV momentum | Reset KV momentum |
|---|---:|---:|
| Mean supervised tokens/update | 187,953 | 187,953 |
| Supervised / executed tokens/s | 34.35k / 38.23k | 35.84k / 39.89k |
| Mean optimizer / peer reduction time | 52 / 21 ms | 52 / 21 ms |
| Clipped updates | 7/10 | 6/10 |
| Largest single head relative update | 0.589% | 0.591% |
| Weighted CE on accepted training batches | 2.15101 | 2.15059 |
| First-update median sparse / short-local K relative change | 0.00744% / 0.04891% | 0.00713% / 0.04819% |
| First-update median sparse / short-local V relative change | 0.01518% / 0.04356% | 0.01315% / 0.04074% |

Rates exclude save/startup time and include the enabled diagnostic checks. The two ordinary full-model return updates ran at approximately 37–40k supervised tokens/s with a different batch distribution. This is not a matched throughput comparison. The audit compared bytes for **262 frozen compute tensors, 262 frozen masters, 180 frozen Muon slots, and 82 pairs of Adam slots** in each adaptation run. All matched the source. All 40 active FP32 masters changed and rounded back to the stored BF16 weights. Both branches paused the Adam clock and production schedule. The preserve checkpoint then completed two ordinary updates with restored accumulation **512** and paused production LR values **8.195445750044673e-5**, **8.195331687594232e-5**. All 262 previously frozen weights changed. Trainer / optimizer / Adam / production-schedule counters at the end were **30097 / 30147 / 30137 / 30087**. Historical executed-token counts lack an exact legacy prefix; the checkpoint identifies that prefix as estimated and counts new execution exactly.

## Functional and specialization limits

Preserve is the conservative entry policy: the probes were both stable, and there is no demonstrated benefit to discarding learned momentum. Reset **only K/V momentum** on return to avoid carrying high-LR, small-batch momentum into full-model training. `retain` and explicit `restore` remain available. Raw gradients and effective updates are in the per-step JSONL. Sparse heads still made smaller moves than ordinary local heads: median drift from adaptation start for preserve was **0.170% K / 0.370% V** on sparse heads versus **1.035% K / 0.969% V** on short local heads. For reset it was **0.163% K / 0.333% V** and **0.969% K / 0.891% V**, respectively. Relative-to-migration artifacts contain the original four sibling groups, collective spectra, and overlaps. The relative-to-adaptation-start artifacts use a one-to-one reference mapping and should only be used for per-head and operator drift, not sibling or collective statistics.

The compact held-out check used 12 synthetic prompts and two Natural V2 LongEducation documents, not the full production benchmark. Natural CE at 65K was **1.781675 → 1.777550** with preserve and **1.785508** with reset. The net 8K→65K gain remained negative (**−0.003331 → −0.003175 / −0.001551** nats/target). At synthetic distance 64K, average correct-target log probability was **−11.0385 → −11.0824 / −11.1771**, and mean target rank **3124.5 → 3541 / 3627.5**. This is mixed evidence, not a retrieval improvement. Short-context Natural 512 CE worsened by about 0.005 on both branches. A broader fixed predictive population and ordinary-training control are still needed for promotion. Do not adjust the objective to maximize divergence, and do not promote based on this smoke test.

Machine-readable outputs: `research/model_b_kv/artifacts/model_b_kv_adaptation_validation/{rtx5080_parity.json,rtx5070ti_parity.json,checkpoint_audit.json,compact_benchmarks.json,specialization_summary.json}` and the per-layer specialization JSON, update JSONL, and per-GPU diagnostics in that directory.

## Launch a post-benchmark pilot

Run from the repository root, only once both production GPUs are free. Select the **completed** post-benchmark checkpoint directory, not a rolling checkpoint that another process may be publishing. Replace the value for `POST_BENCH`, then run the following. Use a new `RUN` name on each fork. The copy, outputs and benchmark reports are separate from production. `--benchmark-suite ''` prevents the adaptation job from inheriting the production benchmark's shared artifact path.

```sh
POST_BENCH=checkpoints/REPLACE_WITH_COMPLETED_POST_BENCHMARK_CHECKPOINT
RUN=model_b_kv_adaptation_pilot_01
CKPT=checkpoints/$RUN
LOG=logs/$RUN
test -f "$POST_BENCH/training_state.json" && test ! -e "$CKPT" && test ! -e "$LOG" && \
  mkdir "$CKPT" "$LOG" && \
  cp -a --reflink=auto "$POST_BENCH" "$CKPT/source"
# Stop here if the copy did not complete. Keep $CKPT/source read-only by convention.
.venv/bin/python - "$LOG" <<'PY'
import json
from pathlib import Path
import sys
log = Path(sys.argv[1])
base = json.loads(Path('ops/training/heterogeneous/configs/model_b_5070ti_peer_window32_extended_kv_offload.json').read_text())
for tag, cap in (('adapt', 32), ('return', base['max_microbatches'])):
    with (log / f'{tag}.peer.json').open('x') as f:
        json.dump({**base, 'max_microbatches': cap, 'log_file': str(log / f'{tag}.peer.log')}, f, indent=2)
PY

# Both devices and the saved consumer runtime were validated. The launcher
# inherits the mixture, optimizer, memory flags, validation seed and LR
# schedule from the pinned checkpoint; only the adaptation knobs below change.
model_b_run() {
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  MINI_LLM_MATRIX_POOL_PARALLEL_BRANCHES=1 NATIVE_GPU_LOG=0 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/python -u train_model.py --backend cupy --objective ar "$@"
}
model_b_run \
  --resume-from "$CKPT/source" --checkpoint-dir "$CKPT/adapt" \
  --log-file "$LOG/adapt.csv" --heterogeneous-peer-config "$LOG/adapt.peer.json" \
  --acknowledge-heterogeneous-fork --allow-nonexact-resume --benchmark-suite '' \
  --trainable-parameters token-kv-only --grad-accum-steps 32 \
  --kv-adaptation-lr 3e-4 --kv-adaptation-warmup 25 --kv-adaptation-intensive 400 \
  --kv-adaptation-stabilization 100 --kv-adaptation-token-budget 100000000 \
  --kv-adaptation-initial-momentum preserve --kv-adaptation-diagnostic-interval 5 \
  --kv-adaptation-max-relative-update 0.02 --save-interval 25 --val-interval 25 \
  --max-run-steps 25
```

At a clean stop, `max-run-steps` saves a resumable checkpoint; it does not relabel unfinished adaptation as stabilized. The 0-update reference is `source`; the 25/100/200/300/400/525 snapshots use sibling directories such as `adapt.kv-update-0025`. The snapshots persist after rolling `adapt` and `adapt.previous` rotate. Use a new output when resuming from a milestone rather than writing over it. For the next review point (update 100), use:

```sh
model_b_run \
  --resume-from "$CKPT/adapt" --checkpoint-dir "$CKPT/adapt" \
  --log-file "$LOG/adapt.csv" --heterogeneous-peer-config "$LOG/adapt.peer.json" \
  --acknowledge-heterogeneous-fork --max-run-steps 75
```

Continue in bounded intervals to the next review point, changing only `--max-run-steps`. The phase configuration, current LR point and both samplers are restored from the checkpoint. A 100M cap is checked **after** an accepted update; it may overshoot by one batch, or the 525 updates may finish below the cap. If the cap fires before stabilization, the result is explicitly `intermediate_token_budget`. To finish the same stabilization schedule after review, resume with an explicitly higher `--kv-adaptation-token-budget` (e.g. `120000000`), or with `0` to use only the update cap. The update schedule cannot be stretched on resume. For a separate ~200M design, choose a longer intensive phase at entry; do not silently change the current experiment.

### Review gates and recovery

- The numerical guard rejects nonfinite loss/gradients; the optional `0.02` relative-update limit rejects excessive per-head updates before checkpoint publication. A post-update rejection does not undo the in-memory operation: restart from the last accepted checkpoint. Raw gradient and update statistics are recorded before/after the appropriate optimizer stages; the relative-update limit incurs diagnostic overhead on every update it protects.
- Use the pinned `source` as the zero-update comparison on identical held-out examples. Before resuming after 25 updates, run the compact evaluation below, check fixed mixed validation CE (same `sample_sha256` across comparisons), and inspect update and clipping trends. At later review points, pause if fixed-population CE is more than 0.03 nats/target worse on two reviews, or if multiple historical continuous metrics show sustained degradation. That CE threshold is a **proposed operator gate**, not an automatic stopping rule or a data-derived significance threshold. A single noisy training batch is not a rollback criterion. If a branch degrades, do not promote it; use the pinned source or a previously accepted milestone.
- The 25-update review is a pilot checkpoint, not automatic approval to run all 525. Compare against a separate full-model continuation from `source` at equal additional supervised-token exposure, not equal step. The matched cap makes the two hands-on smoke trials comparable to each other, not to the opportunistic production peer.

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m research.model_b_kv.evaluate_model_b_kv \
  "$CKPT/source" "$CKPT/adapt.kv-update-0025" \
  --max-documents 2 --max-cases 2 --repetitions 1 --output "$LOG/review_0025.json"
```

### Switch the active token K/V matrices to AdamW

On a fresh fork of an **ongoing** Muon KV-only checkpoint, pass `--kv-adaptation-adamw-lr 1e-4` once (before stabilization). Do not pass `--optimizer adamw`: that would request a change to the saved production optimizer. The switch shares the existing FP32 K/V masters and creates two new AdamW moment slots per K/V matrix, with a separate counter starting at zero. The saved production AdamW state and Muon buffers remain frozen. The new LR ramps from the saved ending LR over up to the original warmup length, then uses the requested peak through the remaining intensive interval. Neither the total adaptation-update budget nor token accounting resets.

For a routine resume from the AdamW fork, omit `--kv-adaptation-adamw-lr`; its schedule, moments, and counter are saved. To change an existing AdamW peak before stabilization, use that option with `--allow-nonexact-resume` and a fresh checkpoint directory. This retains the saved AdamW moments and counter, does not repeat warmup, and permits a different accumulation on the new branch. Return to ordinary training as below, typically with reset of the K/V Muon momentum only. The switch, retune, resumed updates, and full-model return were validated on a disposable CPU fixture.

### Return to ordinary training on a separate branch

After the completed adaptation and a review decision, restore the full model on a fresh path. First verify two ordinary updates, then resume from the resulting `return` directory without the smoke-test step limit. Leave the full live benchmark disabled during this return smoke test. To re-enable it later, use a copy of the suite with a separate `output_root` unless explicitly promoting the run back to production.

```sh
model_b_run \
  --resume-from "$CKPT/adapt.kv-update-0525" --checkpoint-dir "$CKPT/return" \
  --log-file "$LOG/return.csv" --heterogeneous-peer-config "$LOG/return.peer.json" \
  --acknowledge-heterogeneous-fork --allow-nonexact-resume --benchmark-suite '' \
  --trainable-parameters all --grad-accum-steps 512 \
  --kv-adaptation-return-momentum reset --max-run-steps 2
```

The production LR resumes where it was paused; total optimizer updates and consumed tokens remain cumulative. Intermediate return is deliberately blocked unless `--allow-intermediate-kv-transition` is given. Diagnostic `restore` also requires `--kv-adaptation-original-checkpoint "$CKPT/source"` and checks the recorded source training-state fingerprint. Do not use it by default on changed K/V weights.

## Reproduce acceptance checks

```sh
MINI_LLM_BACKEND=numpy CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_model_b_kv_adaptation.py tests/test_model_b_independent_kv.py \
  tests/test_packed_projection_chunk_0102v.py tests/test_hybrid_muon.py tests/test_rmsnorm.py \
  tests/test_heterogeneous_production.py -k 'not checkpoint_restores_peer_membership_and_next_full_update'

CKPT=checkpoints/model_b_kv_adaptation_validation
LOG=research/model_b_kv/artifacts/model_b_kv_adaptation_validation
for device in 0 1; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$device OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/python -m research.model_b_kv.validate_model_b_kv_adaptation "$CKPT/source_30085" \
    --output "$LOG/recheck_device_$device.json"
done
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m research.model_b_kv.audit_model_b_kv_adaptation "$CKPT/source_30085" \
  "$CKPT/preserve.kv-update-0010" "$CKPT/reset.kv-update-0010" \
  --update-logs "$LOG/preserve.kv_adaptation.jsonl" "$LOG/reset.kv_adaptation.jsonl" \
  --return-checkpoint "$CKPT/return" --return-log "$LOG/return.csv" --output "$LOG/recheck_checkpoint_audit.json"
```
