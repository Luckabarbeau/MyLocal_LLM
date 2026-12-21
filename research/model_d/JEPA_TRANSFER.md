# Model D: separating factual access, computation and transfer

The primary outcome is performance of the native decoder after a matched conventional AR continuation. Semantic-head geometry is diagnostic, not an acceptance criterion. A simplified head and an informative backbone can coexist. These experiments do not change training or introduce negative supervision.

## 1. Can the decoder compute an answer from prior context?

`jepa_ar_math.py` uses the native LM logits, not semantic similarity. It changes one operand by one, keeps the rest of the prompt fixed, and swaps the correct and alternative answers across the two prompts. Score both members correctly (`both_exact` and `both_preferred`), not just mean preference: a fixed answer prior cannot win both. Greedy exact includes the period, so also inspect the teacher-forced log probability margin and copy control for formatting failures. Copy supplies the answer and is not arithmetic. Each task/band has 10 counterfactual pairs at the setting below. The four tasks share operand combinations; they are not 80 independent draws. The 320 prompts and 640 candidate continuations passed the campaign tokenizer boundary and round-trip checks.

For a frozen inactive snapshot only, run from the repository root. This CPU-only command recomputes prefixes; do not run on the full model as a side effect of normal training. The snapshot path below is the older local random-holdout checkpoint, **not** the final NVMe model. Select the intended frozen source explicitly and give each output a fresh name.

```bash
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m research.model_d.jepa_ar_math \
  --snapshot checkpoints/jepa_random/model_D --confirm-inactive --pairs 10 \
  --output research/model_d/artifacts/jepa_evaluation/ar_math_local.json
```

Repeat with `--seeded 42` and a different output to get an initialization baseline. The `>60` band is an extrapolation probe, **not verified unseen**: generated derived quantities can exceed 60. To claim novel combinations, reconstruct the actual consumed first-pass prefix including the random validation fork, extract ordered operation/operand tuples plus commutative equivalents, and exclude matches before scoring. Without that audit label exposure unknown. No real native arithmetic scores yet.

A key causal distinction: in a saved inventory example the pre-transfer gap is 20 and the transfer is 18; the partner view describes a gap of 56. A decoder seeing only the latter view need not have seen 20 before predicting 56. Values derived by the generator need not be derivable by the AR model at their token position. Audit operand visibility before interpreting training CE. A later generator-native cloze test should include only targets entailed by the preceding tokens and match answer formatting to the corpus.

## 2. Is the amount accessible to a simple readout?

Offline pilot on the pre-existing screened 4,096-pair bank. A100 and C100 each saw 204,800 pairs / 17,527,203 supervised tokens. A is the zero-cost CE control, C uses centered VICReg. Neither is the current directional D run. `jepa_fact_access.py` selects all 377 inventory-gap pairs, verifies one identical explicit transfer count in both views, and distinguishes before- and after-transfer formulations regardless of A/B order. It fits an exact 60-class linear ridge probe, not a model update. Five deterministic grouped folds (seed 42) keep the same grounding together. Fit mean, label prior and ridge scale on the training fold only. Train on before and evaluate after, then reverse. Both directions reuse the same examples. No regression on head similarity and no negative examples.

```bash
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m research.model_d.jepa_fact_access \
  --bank research/model_d/artifacts/jepa_evaluation/heldout500.json \
  --tokenizer ../logical_pair_generator/tokenizer.json \
  --arrays research/model_d/artifacts/jepa_evaluation/A100/arrays.npz research/model_d/artifacts/jepa_evaluation/C100/arrays.npz research/model_d/artifacts/jepa_evaluation/lexical/arrays.npz \
  --output research/model_d/artifacts/jepa_evaluation/transfer_access_repeat.json
```

Recorded per-example predictions: `artifacts/jepa_evaluation/transfer_access.json` (local). Correct out of 377 in each column:

| Readout | Before → after | After → before |
|---|---:|---:|
| CE mean-pooled backbone | 12 | 8 |
| CE final projection (untrained head) | 9 | 6 |
| Centered JEPA mean-pooled backbone | 5 | 11 |
| Centered JEPA final projection | 11 | 15 |
| Lexical | 112 | 182 |

Uniform guessing expects 6.28 correct, sampling the empirical class frequencies independently expects 7.56, and the training-fold majority rule obtained 2. The most common number has only 12 examples. Sparse support, pooling, and the change in surface order are serious limitations. No clear backbone advantage here; no proof of information loss either. The lexical control shows that the task can be solved in part by retaining tokens. It does not establish binding or computation. Next compare the contextual state at the numeral, a later query position, and pooled decoder and head states on controlled minimal pairs. Include same numbers with swapped roles and unseen entity assignments. Control probe capacity and use separate development and test groundings. The old screened bank does not establish disjointness for the newer directional run.

## 3. Does preconditioning help ordinary AR learning?

Pre-register three starting points: directional JEPA, synthetic CE only matched on initialization, pairs, order, tokenizer, exposure and validation exclusions, and a seed-matched untrained decoder. No matched long CE-only run currently exists in these results. A100 vs a multi-thousand-step D snapshot is not that control. Confirm identical active architecture, discard the head for all AR scoring, use identical fresh optimizer state, LR schedule and native mixed-corpus sampler. Do not inherit JEPA AdamW history in one arm. Freeze the corpus manifest and held-out examples. Record step-zero token-weighted CE by source and length, then 10M/50M/100M/250M/500M/1B AR targets, using common batch boundaries. Track counterfactual exact accuracy, answer preference and copy accuracy separately. Report short versus long context and a distant-fact retrieval task separately from local arithmetic. Compare CE vs downstream tokens and vs total cost including preconditioning. Multiple seeds are needed for strong causal claims. No downstream run was started.
