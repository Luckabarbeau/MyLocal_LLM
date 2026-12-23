# Model D Phase 2: lookahead scoring and budget study

## Summary and scope

The base checkpoint remained frozen at step **16,510** throughout. It is the native Model D checkpoint (BF16, 16 active layers). The 5070 Ti was used for the bounded scaling, sampled-teacher, development, held-out and generation-benchmark runs. No checkpoint, training configuration, default decoding behavior, or live benchmark suite was changed. Research-only controls are opt-in through `search_options`; raw run output is under ignored `benchmarks/results/`.

The central result is a caution: on the new held-out bank, 5-token likelihood lookahead changed 170 of 2,854 decisions, but produced only **one** answer-verdict improvement versus greedy (8/360 to 9/360). The 95% paired prompt-bootstrap interval for the difference is **+0.28 percentage points [0, +0.83]**. The lone change was punctuation (`No.` to `No`) on a narrative-consistency answer. This is not evidence of improved reasoning accuracy. The bank is an objective smoke test, not a broad quality benchmark, and zero scores on several task classes indicate serious answer-format/competence limitations.

## Reproducibility and commands

Checkpoint: `checkpoints/model_D`, step 16,510. Device: RTX 5070 Ti UUID `GPU-e961516f-d77d-813c-98e9-2f5403f71631`. CUDA CuPy, BF16 fused RMSNorm/SwiGLU, direct Model D suffix attention. The previous 5080 desktop GPU was not selected.

```sh
CUDA_VISIBLE_DEVICES=GPU-e961516f-d77d-813c-98e9-2f5403f71631 \
MINI_LLM_BACKEND=cupy MINI_LLM_FUSED_BF16_RMSNORM=1 \
MINI_LLM_FUSED_SWIGLU=1 MINI_LLM_MODEL_D_SUFFIX_ATTENTION=1 \
.venv/bin/python -u -m research.model_d.phase2_scaling \
  checkpoints/model_D benchmarks/results/phase2_scaling_16510.jsonl

CUDA_VISIBLE_DEVICES=GPU-e961516f-d77d-813c-98e9-2f5403f71631 \
MINI_LLM_BACKEND=cupy MINI_LLM_FUSED_BF16_RMSNORM=1 \
MINI_LLM_FUSED_SWIGLU=1 MINI_LLM_MODEL_D_SUFFIX_ATTENTION=1 \
.venv/bin/python -u -m research.model_d.phase2_teacher \
  checkpoints/model_D benchmarks/results/phase2_teacher_16510

CUDA_VISIBLE_DEVICES=GPU-e961516f-d77d-813c-98e9-2f5403f71631 \
MINI_LLM_BACKEND=cupy MINI_LLM_FUSED_BF16_RMSNORM=1 \
MINI_LLM_FUSED_SWIGLU=1 MINI_LLM_MODEL_D_SUFFIX_ATTENTION=1 \
.venv/bin/python -u -m research.model_d.phase2_screen \
  checkpoints/model_D benchmarks/results/phase2_dev_16510.jsonl \
  --counterfactual --teacher benchmarks/results/phase2_teacher_16510

# Held-out run: configs frozen after development screen
CUDA_VISIBLE_DEVICES=GPU-e961516f-d77d-813c-98e9-2f5403f71631 \
MINI_LLM_BACKEND=cupy MINI_LLM_FUSED_BF16_RMSNORM=1 \
MINI_LLM_FUSED_SWIGLU=1 MINI_LLM_MODEL_D_SUFFIX_ATTENTION=1 \
.venv/bin/python -u -m research.model_d.phase2_screen \
  checkpoints/model_D benchmarks/results/phase2_test_16510.jsonl \
  --split test --configs greedy h5 stable sample42 sample43 sample44 --counterfactual

# Current-checkpoint existing generation-width benchmark; separate artifact
CUDA_VISIBLE_DEVICES=GPU-e961516f-d77d-813c-98e9-2f5403f71631 \
MINI_LLM_BACKEND=cupy MINI_LLM_FUSED_BF16_RMSNORM=1 \
MINI_LLM_FUSED_SWIGLU=1 MINI_LLM_MODEL_D_SUFFIX_ATTENTION=1 \
.venv/bin/python -u -m research.model_d.decoding_width \
  checkpoints/model_D benchmarks/results/current_checkpoint_generation_16510.jsonl \
  --tokens 16 --configs greedy top40 h3_k2 h3_k5 h3_k10 h3_p90 \
  h3_p90_adaptive h5_p90_adaptive
```

A fresh output path is required because research commands use exclusive creation. The screen output contains complete answer text, token IDs, per-decision telemetry, timing, and counterfactuals. The teacher output has 36 development-case NPZ archives. Sampled trajectories and their statistics are **not** search-selected trajectories.

## GPU width scaling

The direct batched suffix path was measured at prompt lengths 128, 2,048 and 8,192; depth 4; five synchronized calls after one warm-up. Reported memory is a stage snapshot, not a peak. Device-utilization samples are sparse, device-wide and not kernel occupancy.

| Prompt tokens | Width 1 median | Width 32 | Width 64 | Width 128 | Reserved pool snapshot |
|---:|---:|---:|---:|---:|---:|
| 128 | 8.49 ms | 8.66 ms | 10.97 ms | 19.74 ms | 2.72 GiB |
| 2,048 | 8.28 ms | 10.47 ms | 18.60 ms | 34.47 ms | 2.72 GiB |
| 8,192 | 8.46 ms | 12.80 ms | 23.05 ms | 42.65 ms | 2.89 GiB |

At width 32, latency relative to width 1 was 1.02x, 1.26x and 1.51x respectively. Width 128 was 2.32x, 4.16x and 5.04x. Batching hides small-width overhead at short contexts, but context-length-dependent attention work dominates as width grows. Width 32 is not “free” for long contexts. These are suffix-kernel measurements, not end-to-end token throughput.

The earlier matched end-to-end reference/direct-suffix result remains relevant: H3 K2 39.04→48.90 tokens/s; adaptive H5 p90 23.04→32.92; H5 K10 15.47→23.66. CUDA optimized/reference parity and Model D regressions were previously validated; this phase did not re-benchmark those pairings.

## Development screen and objectives

The deterministic screen used 36 development prompts, 12 categories. It sampled horizon 2/3/5/8/16, cumulative weights 0/.1/.25/.5/.75/1, caps 5/10/16/32, discounted gamma .5/.75/.9/.95/1 and horizon-normalized scoring. This was a **one-factor representative screen**, not a full Cartesian sweep. Three sampling seeds were recorded. Comparisons use same prompts, generation budgets, stop behavior and repetition penalties; screen output has all rows.

| Configuration | Correct / 36 | Approx generated tok/s | Speculative token evaluations |
|---|---:|---:|---:|
| Greedy | 2 | 82.52 | 0 |
| H2, lambda .25 | 2 | 47.45 | 1,351 |
| H3, lambda .25 | 1 | 40.20 | 3,614 |
| H5, lambda .25 | 2 | 32.55 | 8,468 |
| H8, lambda .25 | 1 | 28.72 | 15,275 |
| H16, lambda .25 | 1 | 24.56 | 24,938 |
| H5 progressive stability | 2 | 39.63 | 4,217 |
| Sampling seeds 42/43/44 | 1/0/0 | about 82 | 0 |

Absolute rates in this screen include whole-call timing and are noisy; use paired raw logs for comparisons. H5 counterfactual intervention analysis was 13 decisions on dev; forcing the greedy root rather than selected root did not change any complete-answer verdict. Dev is too small and low-scoring to select a quality winner.

On the test bank, normalized H3/H5/H8/H16 each scored 2/36 in development. Cumulative H3/H8/H16 dropped to 1/36. Discounted gamma .5/.75/.9/.95 all scored 2/36, as did cumulative H5 weights .1 and .25; weights .5/.75/1 scored 1/36. Width caps 5/10/16/32 all scored 2/36. Maximum sampled continuation scored 2/36; mean, median, best-N mean, risk-adjusted mean and log-mean-exp each scored 1/36 after forcing their chosen root. Their downstream effects are not interchangeable. No variant establishes robust task accuracy.

The exact quality screen is low-powered and the strict-answer benchmark often rejects verbose, partial, or malformed completions. Treat it as a revealed limitation, not as a reliable estimate of broad natural-language quality. Full output is preserved to allow inspection.

## Progressive search and interventions

The optional progressive margin is a **heuristic**, not an admissible bound. It checks whether the leading root is stable and has enough score margin; existing cumulative likelihood bound pruning remains separately labeled. In held-out generation, progressive H5 stopped at mean depth 2.41 versus H5’s 3.11, reduced speculative token evaluations from 88,006 to 45,744 (−48%), and improved end-to-end throughput from 34.17 to 40.89 tokens/s (+20%). But it differed from H5’s output on 16/360 prompts and scored 8/360 versus H5’s 9/360. Versus greedy it had no accuracy gain. This is a useful speed/quality-neutral candidate only for follow-up, not a promoted default.

H5 changed 170/2,854 held-out decisions. Changed positions had mean entropy 4.15 nats, top-two probability gap .038 and selected-token mean original rank 2.48. Unchanged decisions had 1.83 nats, .551 gap and rank 1. These expected descriptive associations show interventions are concentrated in ambiguous distributions; they do not predict correctness. Interventions appeared in all 12 categories. The 170 same-decision-policy counterfactuals yielded 169 incorrect→incorrect and one correct→incorrect when forcing greedy instead: the one apparent advantage was punctuation only. No numerical/logical/code correction was demonstrated. Model confidence and search score remain probability objectives, not external correctness signals.

Adaptive commitment was not promoted. Fixed commits 2 and 3 had 1/36 on dev (versus 2/36 at commit 1); probability-supported commitment often chose one token. Fewer model updates can raise throughput, but evidence for retaining continuation quality is insufficient. Preserve single-token commitment for quality-sensitive runs.

## Held-out bank and generation benchmark

The deterministic bank has 36 development and 360 held-out cases, 30 per category: arithmetic, algebra, word problems, logic, extraction, instruction following, geography, science, Python, C++, narrative consistency, and natural-language completion. Python/C++ use Bubblewrap-isolated functional tests; generated code is not executed outside that sandbox. 360 prompts are not several hundred per requested category, and category templates repeat. The scorer’s exact expected-answer contract is brittle. Reported accuracy is not human-judged quality or broad external task performance.

| Method | Strict correct / 360 | Generated tok/s | Speculative evaluations | Blank outputs |
|---|---:|---:|---:|---:|
| Greedy | 8 | 82.92 | 0 | 95 |
| H5, p90 adaptive width | 9 | 34.17 | 88,006 | 52 |
| Progressive H5 | 8 | 40.89 | 45,744 | 57 |
| Sampling seed 42 | 6 | 82.41 | 0 | 49 |
| Sampling seed 43 | 5 | — | 0 | — |
| Sampling seed 44 | 5 | — | 0 | — |
| Sampling, mean over seeds | 5.33 | 82.72 | 0 | 148/1,080 |

Sampling’s 95% prompt-level paired bootstrap interval versus greedy was −0.74 pp [−1.85, +0.28]; the three seeds were averaged per prompt before resampling. H5 vs greedy is +0.28 pp [0, +0.83]. These intervals are descriptive for this bank and scorer; they are not evidence of generalization. H5 category correct counts: narrative 1, Python 6, science 2; all other categories 0. Greedy: Python 6, science 2; all other categories 0. Sampling averages: narrative 1/3, Python 3.67, science .33, word problems .33; other categories 0. The test’s aggregate score is dominated by two categories; it does not measure balanced capability.

The existing `research/model_d/decoding_width.py` was run against the current checkpoint with 10 established probes and a 16-token budget. Results:

| Method | Prefix checks correct | Tokens/s | Evaluated suffix tokens | Repeated 5-gram rate |
|---|---:|---:|---:|---:|
| Greedy | 5/10 | 88.05 | 0 | 12.5% |
| top-k 40 sampling | 4/10 | 87.40 | 0 | 0% |
| H3 K2 | 5/10 | 46.62 | 612 | 0% |
| H3 K5 | 5/10 | 36.46 | 1,860 | 0% |
| H3 K10 | 5/10 | 35.95 | 3,951 | 0% |
| H3 p90 width | 5/10 | 40.19 | 2,451 | 0% |
| H3 adaptive p90 | 5/10 | 41.92 | 2,186 | 0% |
| H5 adaptive p90 | 7/10 | 33.52 | 5,027 | 0% |

These are **conservative regex prefix checks**, not complete-answer or code pass rates. Only H5 got water and the sum probes beyond the five greedy hits. Lookahead removed the measured 5-gram repetition on these ten prompts, but ten prompts and 16 emitted tokens are insufficient for quality conclusions. This is a diagnostic reproduction on the current checkpoint, not the live benchmark suite. Historical outputs may use different checkpoint state.

## Implementation, correctness and limitations

`mini_llm/decoding.py` keeps cumulative scoring as default and adds optional normalized/discounted future scoring, opt-in path/score trace, progressive stability stopping and a heuristic probability-supported commitment cap. EOS is terminal in search and contributes no fictitious padded future cost; the sampled teacher scores EOS once and assigns zero future cost thereafter. `SearchOptions` validation and synthetic tests cover scoring, greedy H=1/lambda=0, exhaustive reference, lower-probability root with better continuation, EOS, stability and commitment. The interface does not alter default strategy.

The existing search is still a bounded approximate beam search except for the exhaustive synthetic oracle. Search tree/cache work remains request-local and disposable suffix attention; persistent branch-state reuse and speculative CUDA graph capture have **not** been implemented. No GPU-resident frontier, measured peak memory, kernel occupancy, or full performance Pareto study is claimed. Root width scaling alone is not a substitute for end-to-end work accounting.

The teacher collects candidate features (raw logits/probabilities, embeddings, final residual, entropy, sampled paths, future-only log-probability trajectories and max/mean/median/best-N/risk/log-mean-exp estimates) for dev cases with checkpoint and search provenance. It does not train a selector. It does not yet provide independent correctness labels at candidate/path level systematically; sampled expected likelihood and best-search target remain separate future learning objectives. Likelihood is not factual correctness.

The requested full external-quality benchmark (several hundred per category, coding suite breadth, multiple matched stochastic seeds at scale, human/external scientific grading, long-form narrative consistency), confidence-calibrated interventions, CUDA graph capture, and persistent state reuse remain out of scope/unverified. Do not interpret the small bank as demonstrating better reasoning.

## Recommendations

1. Keep greedy as default and preserve explicit opt-in lookahead. Do not promote a new default based on this test.
2. For probability-search experiments, retain H3/H5 with small or mass-adaptive width; the current ten-probe benchmark does not justify wider than 10. Cap width according to available latency budget, particularly at long context.
3. Progressive H5 is a promising throughput experiment (about +20% versus H5 and −48% speculative evaluations in this run), but evaluate larger, balanced, independently authored tasks before adopting it for quality-critical output.
4. Use single-token commitment when decision quality is the priority. Measure fixed/adaptive commits against exact single-token prefixes and complete answer outcomes before trading away re-evaluation.
5. Do not train the selector yet. Expand independent labels first; keep sampled expected future log likelihood, best explicit-search value, and downstream answer correctness as three separate targets. Split by source document/prompt family and report per-category ranking regret.
6. A useful next performance experiment is profiling the high fraction of speculative branch replay and testing a safe persistent incremental Model D state path against independent full passes, with attention and convolution cache rollback parity. Avoid claiming CUDA-graph gains until captured dispatch and parity are verified.

## Validation

- CPU: `MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_lookahead_decoding.py tests/test_phase2_*.py tests/test_decoding_benchmark.py tests/test_model_d_inference.py` — **34 passed, 3 skipped** (GPU-only).
- CUDA, RTX 5070 Ti: `... .venv/bin/python -m pytest -q tests/test_lookahead_decoding.py tests/test_model_d_inference.py` — **19 passed, 3 skipped**.
- Current-checkpoint 10-prompt generation benchmark: all 8 configurations completed, step 16,510.
- Development screen: 36 prompts × representative configurations and three sampling seeds completed.
- Held-out screen: 360 prompts × greedy, H5, progressive H5, and three sampling seeds completed.
- No default/live-suite changes, model updates, generated-code execution outside Bubblewrap, or checkpoint writes.
