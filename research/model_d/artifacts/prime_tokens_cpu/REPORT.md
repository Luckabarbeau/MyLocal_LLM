# Model D: per-token audit of the APPS prime table

## Execution and scope

- Frozen snapshot of `checkpoints/model_D`, step **18410**; original log was step 18396.
- Native NumPy CPU reference forward, **FP32 compute using the saved BF16 weights**; no optimizer, gradients, GPU access, or checkpoint writes.
- Source: `token_shards_ensemble_32k_mixed/apps_train/train_shard_00000.bin`.
- Document 77713, provenance `3346:solution:37`, shard token interval `[48182717, 48489423)`.
- Checkpoint tokenizer hash matches the source manifest: `20781a3078c60fd5a7634fba801b0a76943e5f993f0b1eaa61b0a4238922f2ba`.
- Three excerpts, 1024 next-token predictions each, at document token offsets 10000, 135000, 300000.
- Teacher forcing: input token at position j produces logits scored against token j+1. All previous tokens are the correct source tokens, not model-generated tokens.
- Main comparison excludes the first 256 predictions of each excerpt, leaving 768 scored targets per excerpt. Those first predictions are still retained in the CSV.
- Total probe runtime: 25.10 seconds with four BLAS threads, lowered process priority.

This is **not** an exact replay of the original 65536-token sampled window, a full-document evaluation, or a free-running generation test. Excerpts start with fresh context and positional indices. Shorter context, FP32 computation, and the later checkpoint can change CE.

## Results

| Document offset | CE, all 1024 targets | CE, after 256-token burn-in | Top-1 accuracy, after burn-in | Changing/mixed-digit CE | Changing/mixed-digit accuracy |
|---|---:|---:|---:|---:|---:|
| 10000 | 0.20851 | 0.15386 | 93.75% | 0.27865 | 89.08% |
| 135000 | 0.10609 | 0.02545 | 99.48% | 0.04487 | 99.15% |
| 300000 | 1.23356 | 1.18008 | 73.83% | 3.35221 | 28.57% |

Commas have 100% top-1 accuracy in all three post-burn-in excerpts, with CE 0.00082–0.00090. Thus punctuation is extremely easy, but **it is not the sole explanation**: changing digit pieces in the middle excerpt are predicted almost perfectly too. Later in the same table those pieces are much harder.

Numeric roles are a text heuristic, not an exact semantic split: a token wholly inside the common character prefix of consecutive numbers is marked `shared_numeric_prefix`; a digit token extending beyond that shared prefix is `changing_or_mixed_digits`. A token may therefore contain both predictable and changing digits. These are token-level, not whole-prime accuracies.

## Actual predictions

From the middle excerpt, the correct continuation includes:

```text
436309,436313,436343,436357,436399,436417,436427,436439
```

| Document token position | Correct token piece | Model top-1 | Probability of correct piece |
|---|---|---|---:|
| 135259 | `309` | `309` | 98.15% |
| 135263 | `13` | `13` | 99.97% |
| 135267 | `343` | `343` | 99.90% |
| 135271 | `357` | `357` | 76.61% |
| 135275 | `399` | `399` | 99.53% |
| 135279 | `17` | `17` | 96.81% |

Contrast the late excerpt:

| Document token position | Correct token piece | Model top-1 | Probability of correct piece |
|---|---|---|---:|
| 300261 | `77` | `99` | 0.08% |
| 300265 | `79` | `79` | 94.61% |
| 300269 | `91` | `97` | 0.55% |
| 300275 | `149` | `119` | 0.25% |
| 300278 | `151` | `151` | 99.76% |
| 300284 | `179` | `173` | 0.23% |

## Validation

- A prefix-only 128-token forward was compared with the first 128 output rows of the full first excerpt. Removing all later inputs changed logits by at most **4.57763671875e-05**. The comparison passed `atol=1e-3, rtol=1e-4`. This supports causal behavior for the tested CPU path/input; it is not an audit of every training/GPU path.
- All evaluated logits were finite.
- `MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m pytest tests/test_live_benchmark_0092.py -q`: **16 passed**.
- Existing user modifications in `mini_llm/config.py`, `mini_llm/model/decoder_lm.py`, and `tests/test_model_d.py` were not edited.

## Interpretation

Very low loss on the changing number pieces is real for this checkpoint's middle excerpt under causal teacher-forced CPU evaluation. Predictability varies sharply across this one table. This is consistent with memorized or familiar stretches, but does not distinguish memorization from other learned numeric patterns. It does **not** demonstrate that the model can generate unseen primes or calculate primality.

## Artifacts and reproduction

- `tokens.csv`: all 3072 target tokens, source positions, correct-token probabilities, ranks, NLL, numeric roles, top-1 and top-5 predictions.
- `summary.json`: checkpoint identity, source provenance, full excerpts, grouped metrics, and prefix-causality result.
- Probe: `research/model_d/prime_token_probe.py`.

From the repository root, use a **new output directory**:

```sh
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false nice -n 10 .venv/bin/python -m research.model_d.prime_token_probe --checkpoint checkpoints/model_D --source token_shards_ensemble_32k_mixed/apps_train --output research/model_d/artifacts/prime_tokens_cpu_repeat
```

A later invocation on the active checkpoint can load a newer step; its actual step is recorded in `summary.json`.
