# Model D — Experiment D: raw alignment and directional moments

**Prepared, not trained.** CPU numerical studies and saved-array analyses only. No D checkpoint, full-size gradients, throughput, GPU parity or downstream results yet. See [previous investigation](JEPA_INVESTIGATION.md). Keep the A/C checkpoints and D outputs separate.

## Objective and implementation

`mini_llm/jepa_loss.py` adds `loss.regularization=directional_moments`; omitted means VICReg. [D configuration](jepa_directional.json) differs from `jepa.json` only in `loss`. No change to decoder, head, data, inference, optimizer or scheduler. Both directions receive gradients. No negative, magnitude, variance or covariance term in D.

For FP32 stacked A then B rows, r = sqrt(sum(z²) + 1e-16), v = z/r. The configurable epsilon is inside the root, not added to the norm or used as a clamp. Alignment is mean(1 − dot(vA,vB)); optional `centered_cosine` first subtracts the joint raw mean **only for alignment**, and subtracts the joint mean of its input VJP in reverse. The alignment VJP on normalized rows is −partner/B. Raw moments are L1 = ||mean(v)||² and L2 = sum(P ⊙ G²)/K for G = VVᵀ, K = sum(P). Their normalized-row derivatives are 2 mean(v)/M and 4(P ⊙ G)V/K respectively: both ordered Gram operands contribute. Each normalization pulls g back to (g − v dot(v,g))/r. Apply the respective weights, then the existing scale and global microbatch averaging. CE retains its separate global target denominator.

`mini_llm/jepa.py` groups verified positives transitively when either complete token sequence matches. `mini_llm/jepa_peer.py` transfers those labels with batches. Mask out the whole group (including self and partner), not just the diagonal. Pair identities alone give K=3968 at B=32; no valid comparisons means L2 and its VJP are zero. A canonical template or structural split group does not identify grounded entities. Equivalent paraphrases without a shared sequence or trusted group label may remain. No research-row or negative join in training. The low-level API accepts trusted integer equivalence IDs.

Moments remain local to each 64-row batch; averaging 64 such gradients is **not** estimating moments on 4096 rows. Normalizations and reductions use FP32 arrays. A 64×64 FP32 Gram takes 16 KiB versus 2 MiB for two 512×512 covariances; an additional centered Gram is used for logging. These are individual matrix sizes, not peak memory or speed measurements. No per-batch device count readback. No GPU dispatch or asynchronous-memory claim.

`apps/training/jepa.py`, `jepa_output.py` and `mini_llm/checkpoint/jepa.py` retain prior CSV/resume contracts and default missing legacy loss settings. CSV `directional_first` is squared directional concentration; `directional_second` is mean squared unrelated cosine. Other geometric statistics are local means except global extrema and RMS computed from averaged energy. `common_energy` is squared mean raw norm divided by mean squared norm. Do not confuse these training averages with full-bank geometry. At diagnostic steps the reduced final RMSNorm branch vectors give `semantic_to_ce_grad` and `ce_semantic_cosine` before clipping. Separate VJPs for alignment, each moment, semantic sum and CE are offline in `jepa_probes.py`, not extra training passes.

## Numerical evidence

`tests/test_jepa_loss.py` compares FP32 loss/VJP to `jepa_directional_study.py` NumPy FP64 oracle, individual terms and joint, both modes, external scale .37, nonuniform and empty masks, and every coordinate of an 8×7 matrix by central differences (h=1e-5, absolute tolerance 3e-8, relative 3e-5). Scale tests from 1e−4 to 100 check losses and inverse gradient scaling; zero, tiny, constant and antipodal inputs are included. The oracle uses an explicit partner permutation and independent pullbacks. The peer audit compares unequal-length microbatches with global CE normalization against a serial FP64 loss reference on a tiny NumPy decoder. For D raw without clipping maximum absolute backbone/head gradient differences were 1.19e−7 / 1.68e−8, update differences 3.54e−8 / 1.12e−8. The tiny fixture had CE/semantic cosine −.362, not evidence of conflict in trained Model D. Both alignment modes, replay/clipping, exact peer resume and CLI CSV transitions passed. CPU suite: **171 passed, 3 skipped**.

```bash
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 15 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_jepa*.py tests/test_model_d_jepa.py tests/test_model_d.py tests/test_semantic_head.py --tb=short
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B -m research.model_d.jepa_directional_study --output research/model_d/artifacts/directional_repeat
```

Use a fresh output directory each time. [Selected results](artifacts/directional_selected/) use .1/.1/.1; `artifacts/directional_study/` was exploratory (.3 second weight). Seed 2026, 12 repeats per synthetic cell. `distributions.csv` covers M=16…1024, ranks 2/8/16/32/64/128/256/512, identical and balanced antipodal, independent and duplicate positives. `screen.csv` covers all 16 coefficient combinations and cached populations. Gradient cosines are undefined for zero gradients. `probes.csv` gives scale and common-offset derivatives; `recovery.csv` tracks projected embedding descent, not decoder training.

For independent zero-mean pairs with mean partner cosine ρ, E[L1]=(1+ρ)/M, not zero. E[L2]=1/r for isotropic rank r with independent unrelated pairs, without a floor. At M=64, r=512, independent L1=.01545 ± .00108, L2=.001922 ± .000052; duplicates .03206 ± .00102 and .001922 ± .000093. Rank 2 and 32 independent L2 were .49864 and .03162. Antipodes have L1=0 but L2=1. Single-batch reciprocals are not rank estimates.

**Coefficient choice.** Mean weighted embedding gradient norms over 128 held-out groups of 32 pairs, not CE gradients or training-order replay:

| cached source | .1 alignment | .1 first | .1 second | first/second cosines with alignment |
|---|---:|---:|---:|---:|
| A100 | .000570 | .000529 | .000590 | −.357 / −.351 |
| C100 | .000144 | .000418 | .000723 | −.147 / −.141 |

Use .1 first to counter the .1 alignment incentive toward a shared offset; .03 would leave a larger first-order gain in common energy for unrelated unit inputs. Use the lowest screened second weight .1: .3 would already give about 3.1× the alignment gradient at A and 15× at C. Even .1 exerts strong pressure on C; monitor actual backbone gradients and CE. This is a starting hypothesis, not tuning on D.

Independent unit rows plus an orthogonal common coordinate: offset 0/.1/1/3 gave positive cosine .00176/.01165/.50088/.90018, unrelated .00375/.01361/.50187/.90037 and weighted objective .103281/.103251/.126446/.181258. The small decrease at .1 is real; the derivative is −.000405 there and +.04836 at 1. Large shortcut gains are disfavored, not every small offset. Norm scales .01/1/100 gave gradient norms 2.45746/.024575/.00024575. At 1e−8 the norm reached 1.23e6 and at exact zero it was zero. Watch minimum norms; no magnitude term was added.

After 500 projected steps of size 16 on 64 rows, directional participation stayed 1 for identical and antipodal, 2 for exact low rank. With .001 off-span noise these ended at 30.86, 30.81 and 30.51; anisotropic and healthy ended at 30.92 and 30.94. Exact span restriction or symmetry can prevent recovery. The finite-batch result is not a target dimension for the backbone.

## Matched launch — only after both GPUs are available

From repository root, fresh destination only. No resume; preserve the 100000-step schedule while bounding this invocation. Same seed 42, head seed 43, 32 owner + 32 peer batches of 32 pairs. A100 and C100 original reports both record **204800 pairs and 17527203 targets**. Reject a D comparison if exposure or data order differs. Save cadence rotates current/previous; it does not archive every tenth step. Main CSV: `checkpoints/jepa_directional/model_D.csv`. Existing peer profile appends worker diagnostics to its shared `logs/jepa/peer/model_D.log`, not the training CSV.

```bash
CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python train_model.py \
  --model model-d --backend cupy --precision bf16-mixed --objective ar --optimizer adamw \
  --jepa-config research/model_d/jepa_directional.json --jepa-alignment cosine --jepa-cost-ratio 1 \
  --tokenizer-path ../logical_pair_generator/tokenizer.json --seed 42 \
  --context-length 4096 --grad-accum-steps 32 --peak-lr 1e-3 --warmup-steps 2000 \
  --min-lr-ratio 0.03 --total-steps 100000 --max-run-steps 100 \
  --log-interval 1 --val-interval 100 --save-interval 10 \
  --heterogeneous-peer-config ops/training/heterogeneous/configs/model_d_5070ti_peer_jepa.json \
  --acknowledge-heterogeneous-fork --checkpoint-dir ./checkpoints/jepa_directional/model_D
```

## Evaluation and decision criteria

Only after D100 is frozen and inactive, with an idle approved GPU:

```bash
CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d MINI_LLM_BACKEND=cupy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m research.model_d.jepa_evaluate \
  --bank research/model_d/artifacts/jepa_evaluation/heldout500.json \
  --snapshot checkpoints/jepa_directional/model_D --confirm-inactive --batch-size 32 \
  --output research/model_d/artifacts/jepa_evaluation/D100
```

GPU evaluation is forward-only. For expensive offline gradient and isolation diagnostics use the same arguments with `MINI_LLM_BACKEND=numpy`, `--probes` and fresh output `research/model_d/artifacts/jepa_evaluation/D100_probes`; this also evaluates the full bank. Gradients use one held-out microbatch. No optimizer step. Do not use active paths.

`artifacts/jepa_evaluation/` is persistent local, Git-ignored. A100, C100, historical B500 and lexical each contain original report, arrays and expanded `report.json`. New snapshots produce `history.json` and `000/report.json` plus arrays. Fixed bank: 4096 pairs, 2041 negatives, 18 families, 16 mutation types, 381662 targets; records SHA-256 `7650fd916bc70327a0f32524e3e309738f5c7ba2c8c13362485d5e46aa6ee852`. Do not regenerate or select new candidates. Legacy arrays lack backbone negatives. Iterations 0–3 use the final projection as a diagnostic only.

| baseline | CE | common energy | directional 1/tr(Q²) | centered covariance effective rank / PR | negative accuracy | hard R@1 1024 | backbone random R@1 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A100 | 1.23421 | 60.32% | 2.515 | 25.41 / 8.51 | 51.59% | 1.73% | 7.67% |
| C100 | 1.24638 | 86.31% | 1.332 | 15.49 / 10.44 | 59.14% | 11.74% | 10.38% |

B100 weights unavailable. B500 (99.43% common energy, directional participation 1.011) is historical only. Lexical hard R@1 27.66% exceeds both matched controls. Matched length/vocabulary non-removal accuracy A/C was 38.10/45.71% on only 105 rows.

Evaluate H1 by unrelated vs positive cosine and common energy, H2 by full directional and centered spectra separately, H3 by strict margins excluding removals and by numerical/role mutations, H4 by backbone-only retrieval and negatives, H5 by held-out CE and total supervised targets divided by matched warm update seconds. Avoid claiming speed from Gram size. If geometry improves but facts do not, examine the non-removal errors before a separate controlled intervention. Only matched downstream AR continuations can test preconditioning directly.
