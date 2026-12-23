# Matched CPU decoding benchmark

## Native CPU generation

```python
from mini_llm import Model

model = Model.load(checkpoint, backend='numpy', device='cpu')
session = model.session()
result = session.generate('Once upon a time', max_tokens=16,
    decoding_strategy='lookahead', lookahead_depth=3, root_candidates=4,
    branch_width=2, beam_width=8, future_weight=1., commit_tokens=1)
print(result.text, session.decisions)
```

Set `MINI_LLM_BACKEND=numpy` before imports. Omitting `decoding_strategy` retains the prior sampler and skips telemetry. Use `strategy=` on `Model.generate`. Explicit strategies are `greedy`, `sampling` (set positive temperature), `beam` (joint score to remaining length, commit the winning sequence), `rollout` (one greedy continuation per root), `lookahead` (bounded branching), `adaptive`, `learned` and `hybrid` (rerank K roots and search the top `branch_width`). The last two load `selector_checkpoint` once per request. Native sessions support NumPy and CuPy. The benchmark CLI below pins NumPy; use the session API directly for CUDA.

Search maximizes `log p(a) + future_weight * sum(log p(future))` in natural logs with float64 shifted log-softmax. Sampling temperature and filters do not apply. Explicit repetition/frequency/presence penalties modify logits before normalization on each path using the same recent window as sampling; recorded ranks and log probabilities remain unmodified. The horizon includes the candidate, clipped to remaining capacity. EOS is charged once and then absorbing with zero additional log cost. Text stops are checked on emission, not in the search tree. This objective can favor early EOS, repetitive loops and generic high-probability answers. Check length, EOS, repeated n-grams, diversity and independent task judgments before using it. Never substitute generated NLL for frozen-model teacher-forced validation.

Only `mini_llm.decoding.exhaustive_search` is an enumeration oracle (O(V^H) token alternatives). Search limits are approximations. Branching keeps at most `beam_width` active paths, expanding up to `branch_width` children each. A completed score bounds pruning: a partial path no better than it cannot improve with nonpositive future log probabilities and nonnegative weight. `greedy_score` is missing if the greedy path was discarded. Adaptive search uses entropy ≤ `entropy_threshold`, top probability gap ≥ `probability_gap`, and competing root score gap ≥ `score_gap` after expansion. It conservatively caps depth by `max_search_budget` divided by active width, counting speculative prefix rows, not replay tokens. These are heuristics, not certificates.

## Direct speculative suffix attention (CUDA, opt-in)

Set `MINI_LLM_MODEL_D_SUFFIX_ATTENTION=1` before generation with `model_d_shared_prefix=True`. Unset it or set `0` for the reference. Only disposable Model D branch batches with CUDA BF16 fused decode, standard 1×4096 + 12×512 local heads, sparse phases (4, 9, 15) at stride 16, D64 and suffix length ≤512 are eligible. Normal token updates, reusable caches and CPU runs are unchanged. The fast path reads projected suffix K/V directly, launching a single grid over branches, causal query positions and heads per layer. No branch KV survives that call. It still replays suffix projections, convolution and FFNs, and does not capture a CUDA graph. Prefix attention order is oldest surviving local slot first, then private rows; sparse heads read only matching positions. Channel stride stays dynamic to avoid a vectorized reduction that changed FP32 attention values by up to 2.38e-7 in a short diagnostic and occasionally changed BF16 rounding. Recheck exact parity on other Triton versions and devices.

Working tree based on `9237f72`, trained `checkpoints/model_D` step 16510, RTX 5070 Ti, `MINI_LLM_BACKEND=cupy MINI_LLM_FUSED_BF16_RMSNORM=1 MINI_LLM_FUSED_SWIGLU=1`. Profiling `h5_p90_adaptive` on the light prompt showed 4,896 group launches per 16-token request including live decode. To reproduce the A/B, use `research.model_d.decoding_width.run` with one reused native session, `dict(grid())[name]`, length 16, and prompts `PROBES` square, light, water then `PROSE` story. Switch **only** the suffix flag in order 0,1 (warm), 0,1,1,0,0,1 (timed). Compare every token ID and full decision dict against the first run. Three timed passes per path, 192 decisions each, synchronized elapsed time including prefill. All matched. Local timed records: `benchmarks/results/suffix_attention_16510.jsonl` (0/1 mode). Times below are seconds per four-request pass, rates are aggregate decisions/s.

| Configuration | Reference range | Direct range | Reference → direct tok/s | Speedup |
|---|---:|---:|---:|---:|
| h3_k2 | 1.626–1.646 | 1.307–1.310 | 39.04 → 48.90 | 1.25× |
| h5_p90_adaptive | 2.754–2.820 | 1.925–1.966 | 23.04 → 32.92 | 1.43× |
| h5_k10 | 4.113–4.172 | 2.690–2.727 | 15.47 → 23.66 | 1.53× |

Post-pass pool samples for both paths: 1,431,399,424 live and 2,854,223,872 reserved bytes, not peaks. Long-prompt control: prepend `The quick brown fox jumps over the lazy dog. ` repeated 50 or 410 times to water, same alternating procedure, adaptive H5. At 511 prompt tokens: 0.585–0.625 vs 0.441–0.524 s/request (1.27×); at 4111: 0.635–0.751 vs 0.500–0.511 s (1.33×). IDs and decision records matched. These are speed comparisons, not additional quality evidence. Test: `MINI_LLM_BACKEND=cupy .venv/bin/python -m pytest -q tests/test_model_d_inference.py::test_model_d_shared_prefix_cuda` on an idle GPU.

## Probability-mass width — trained Model D step 16510

Use `root_probability_mass=.90, root_candidates=10, beam_width=10` with `decoding_strategy='lookahead'`, `'adaptive'` or `'rollout'`. The default `None` retains fixed-width behavior. At each new search rank tokens by immediate utility (including configured penalties), accumulate original untempered model probability in that order, and take the shortest prefix reaching the target, minimum two, capped by root and beam limits and any adaptive search budget. The active beam also shrinks to this width; `branch_width` still controls per-parent expansion. `adaptive` additionally adjusts depth, but confidence alone does not skip the minimum comparison. H=1, zero future weight and already queued commits do not search. EOS and provably dominated candidates need no extra model call. `session.decisions` records `root_width`, `root_mass` and `mass_target_met` on mass-controlled searches. A cap is not a coverage guarantee.

Reproduction (working tree based on `9237f72`, isolated RTX 5070 Ti, BF16, checkpoint step 16510, 17,233,266,294 supervised tokens). Verify idle device and checkpoint identity first. Use new output paths; files are exclusive-create. No production output or live benchmark parameters are changed.

```sh
export MINI_LLM_BACKEND=cupy MINI_LLM_FUSED_BF16_RMSNORM=1 MINI_LLM_FUSED_SWIGLU=1
.venv/bin/python -m research.model_d.decoding_width checkpoints/model_D benchmarks/results/width_grid.jsonl
.venv/bin/python -m research.model_d.decoding_width checkpoints/model_D benchmarks/results/width_prose.jsonl --prose --tokens 64 --configs greedy top40 h3_k2 h3_k5 h3_k10 h3_p90_c2 h5_k10 h5_p90 h5_p90_adaptive h5_p90_c3
```

38 configurations × ten 16-token completions. Three code expressions, three numerical/scientific facts, two capitals and two arithmetic prompts. See `PROBES` for exact conservative prefix checks. A correct prefix does not validate the rest of the completion; no generated code was executed. First 32 configurations were rescored after accepting `2 + 3 = 5` as well as `5` (four corrected rows). Six follow-ups explored larger caps, commits and adaptive depth. Seed 42, eager shared histories for all strategies, one six-token warmup per configuration. Defaults H as indicated, future weight 0.25, four-gram cost 2, two children per parent, commit one. `p90` caps at ten unless noted. Throughput includes prefill and session decoding. The three starred trials aggregate three passes (first pass then forward and reverse order); other times are single passes. This is tuning, not held-out accuracy.

| Setting | Correct / 10 | tokens/s | Mean root width | Target reached | Speculative input tokens/pass |
|---|---:|---:|---:|---:|---:|
| greedy | 5 | 90.11 | – | – | 0 |
| top-40, T=0.8 | 4 | 89.86 | – | – | 0 |
| H2 K10 | 5 | 45.64 | 10 | – | 1478 |
| H3 K2 | 5 | 38.29 | 2 | – | 612 |
| H3 K2 weight 1 | 6 | 34.94 | 2 | – | 650 |
| H3 K5 | 5 | 29.44 | 5 | – | 1860 |
| H3 K10 | 5 | 29.13 | 10 | – | 3951 |
| H3 p90 commit 2 | 5 | 43.27 | 6.75 | 51.2% | 1470 |
| H5 K2 | 5 | 24.98 | 2 | – | 1328 |
| H5 K5 | 6 | 16.47 | 5 | – | 3980 |
| H5 K10 * | 7 | 15.84 | 10 | – | 9210 |
| H5 p70 | 6 | 21.56 | 4.41 | 76.7% | 4136 |
| H5 p90 * | 7 | 19.78 | 6.11 | 58.7% | 5733 |
| H5 p95 | 7 | 19.15 | 6.97 | 45.3% | 6656 |
| H5 p90 cap 20 | 7 | 19.52 | 9.85 | 66.0% | 10427 |
| H5 p90 cap 32 | 7 | 19.79 | 13.67 | 69.3% | 15536 |
| H5 p90 commit 3 | 6 | 34.99 | 6.16 | 58.0% | 2890 |
| H5 p90 adaptive depth * | 7 | 22.37 | 6.11 | 58.7% | 5027 |

The starred settings emitted identical token IDs on all ten short prompts. Ranges were 15.61–16.23, 19.36–20.02 and 21.73–22.85 tokens/s respectively. H5 p90 chose width 2 on 56/150 searches and width 10 on 64/150; average actual mass was 83.77%. The speedup is a budget change, not a kernel speedup. Stable partial selection preserves tied-ID order; a synthetic NumPy 32,768-score top-10 microbenchmark (seed 1, rounded normal scores) measured 0.033–0.034 ms vs 1.21 ms full stable sort, not an end-to-end claim. Separately, toggling fused SwiGLU at H3 on the light prompt, three paired warmed trials, produced 1.08–1.09× at widths 5 and 10 with matching tokens and explored counts. Exclude width 2 due to a fingerprint mismatch. Post-run live/reserved pool 1,429,686,272 / 2,854,223,872 bytes, not peak.

Quality review: H5 p90 recovered boiling water at 212 °F and `2 + 3 = 5`, but gave 399,792,458 m/s for light, the Sun for Jupiter and called √81 irrational. H3 K2 weight 1 got light speed right. In longer samples H3 fixed widths correctly increased gas pressure at fixed volume, while H5 p90 inverted the relation. All returned `n % 2 == 0` initially, but H5 adaptive wrote an `is_odd` helper returning `n == 0`. Lighthouse continuations often abandoned the mystery for location trivia; H5 had sunshine despite the night premise. No universal quality gain. Local captures under `benchmarks/results/`: `width_16510_scored.jsonl`, `width_16510_extra.jsonl`, `prose_16510.jsonl`, `width_16510_repeat.jsonl`.

## Model D shared-prefix CUDA experiment

Select the device and `MINI_LLM_BACKEND=cupy` before import, load the native BF16 model on CUDA, and pass `model_d_shared_prefix=True` to the session example. For shared-prefix requests only, the engine uses eager histories rather than the batch-one CUDA graph's private buffers. The Triton decode kernel addresses surviving physical ring slots and private suffix slots under one online FP32 softmax. Unfused attention retains the segmented array path. CuPy ranks speculative rows on device and transfers only top IDs and full-distribution log probabilities; root telemetry and tree control still run on CPU. This is **not** graph-captured search. Ordinary generation retains its existing graph policy.

Validation: `MINI_LLM_BACKEND=cupy .venv/bin/python -m pytest -q tests/test_model_d_inference.py tests/test_local_sparse_attention.py` on an isolated RTX 5070 Ti. The test verifies fused dispatch with a wrapped short ring, per-row BF16 relative logit norm error below 2.5% against replay (existing graph/eager budget), bitwise unchanged committed decode versus an independent control, and graph restoration. BF16 reductions can reorder near ties; equal tokens are not guaranteed.

Timing recipe (working tree based on `9237f72`, RTX 5070 Ti only): set `MINI_LLM_MODEL_D_CUDA_GRAPH=0` for both sides to isolate eager replay versus sharing, `MINI_LLM_BACKEND=cupy`, construct `DecoderLanguageModel(ModelConfig.model_d(), rng_seed=716, dtype='bfloat16')` under `no_parameter_grad_allocation()`, wrap with `Model.wrap_native` using a tokenizer returning `[i % 511 for i in range(L)]`, EOS 32767, `decode=str`. Reuse the session, `max_tokens=6`, H=3, roots=4, branch width=2, beam=4, commit=1. Warm both paths once, synchronize the default stream before/after each `generate`, use `time.perf_counter` and order replay/shared/shared/replay/replay/shared. Six emitted IDs and per-step speculative row counts matched in these comparisons. No checkpoint or quality evaluation.

| Strategy | L | Replay ms/request | Shared ms/request | Ratio of total times | Speculative tokens |
|---|---:|---:|---:|---:|---:|
| lookahead | 128 | 210.22–211.25 | 192.02–192.41 | 1.10× | 3804 → 45 |
| lookahead | 512 | 358.69–360.22 | 193.89–194.35 | 1.85× | 14424 → 44 |
| rollout | 2048 | 1451.75–1457.05 | 267.38–268.23 | 5.43× | 65638 → 48 |

Excluded 2048 branching timing: identical tokens but 29 versus 28 speculative rows. Post-trial live/reserved pool bytes after both paths at that length were 1,472,999,424 / 2,120,155,136, not peaks or a per-path memory comparison. On the two-layer, 512-vocabulary fixture, unfused sharing previously lost to replay at 128 and 512 (0.62× and 0.77×); fused sharing reached 1.10× and 1.37× respectively. These results do not compare against ordinary greedy generation or establish pretrained performance. Keep the flag opt-in.

## Trained Model D, step 16480 (2026-12-23)

Local `checkpoints/model_D`, 18,034,956,352 processed tokens, 16 active layers, BF16, working tree based on `9237f72`. RTX 5070 Ti only. Set `MINI_LLM_BACKEND=cupy MINI_LLM_FUSED_BF16_RMSNORM=1` before importing Python modules. Use `Model.load('checkpoints/model_D', backend='cupy', device='cuda')` under `mini_llm.parameter.no_parameter_grad_allocation()` and reuse `model.session()`. No optimizer loaded. For all strategies use `model_d_shared_prefix=True` (eager live state even for greedy), `max_tokens=16`, seed 42 per prompt, sampling temperature 0.8/top-p 0.9, root/beam/branch widths 2, commit 1, default adaptive thresholds. Warm each configuration once with `Warmup`. Synchronize before and after each generate call. This is not a comparison against graph-accelerated greedy.

Prompts in order (Python strings):

```python
prompts = ('The capital of France is', 'The sum of 2 and 3 is',
           'The opposite of hot is', 'def add(a, b):\n    return',
           'The capital of Japan is', 'The largest planet in our solar system is',
           'The square root of 81 is', 'def multiply(a, b):\n    return')
```

Each row is one pass, 128 tokens, no EOS. NLL uses raw model log probabilities on each strategy's own outputs, not teacher-forced loss. Repeat counts completions containing a repeated five-token span per `repetition_metrics`. This small hand-picked sample is diagnostic, not a quality suite.

| Strategy | Generated NLL | tokens/s | Speculative tokens | Repeat / 8 |
|---|---:|---:|---:|---:|
| Greedy | 0.730 | 90.37 | 0 | 2 |
| Sampling | 1.171 | 89.30 | 0 | 0 |
| H2 | 0.687 | 43.02 | 240 | 3 |
| H3 | 0.663 | 32.47 | 519 | 4 |
| H5 | 0.704 | 24.44 | 1048 | 2 |
| Adaptive H5 | 0.704 | 29.62 | 536 | 2 |
| H3 weight 0.25 | 0.692 | 35.54 | 481 | 3 |
| H3 weight 0.25, penalty 1.1 | 0.800 | 35.34 | 482 | 1 |
| H3 weight 1, penalty 1.1 | 0.752 | 31.24 | 521 | 1 |

Adaptive H5 and H5 produced the same visible completions. H3 repeated “of the department” instead of naming Paris. Reducing future weight restored Paris; a repetition penalty reduced loops but allowed topic drift. None gave 5 for the sum, 9 for the square root or Jupiter for the planet. Both code prefixes produced the intended first expression throughout; no code was executed. No evidence of a general accuracy gain.

**RMSNorm experiment:** same GPU and loaded weights, H3 widths 2, eight generated tokens. Compare unfused/fused by switching only the four pair RMSNorm `_fused_bf16_enabled` flags in each layer for the isolated trial, with `MINI_LLM_FUSED_BF16_RMSNORM_STRICT=1`. Warm each once, then alternate A/B, B/A, A/B. For France, add, and `'The quick brown fox jumps over the lazy dog. ' * 50`, respectively: 290.39–291.55 → 223.71–229.20 ms, 307.04–307.89 → 241.48–243.77 ms, 311.29–316.08 → 245.45–248.99 ms. Total-time ratios 1.286×, 1.268×, 1.268×. Generated IDs and explored counts matched. Relative L2 differences on batched full-prefix logits with appended IDs 1 and 2 were 0.393%, 0.178%, 0.464%. Post-trial CuPy live/reserved bytes 1,456,176,128 / 2,854,223,872 (not peaks). Use the environment setting, not private flag mutation, for normal runs. No default changes.

### Repeated phrase cost (step 16480)

Use `session.generate(..., decoding_strategy='lookahead', ngram_size=4, ngram_penalty=2.0)` to subtract two nats whenever a candidate completes a previously seen four-token sequence. This is optional (default cost zero). Applicable to lookahead, rollout, adaptive, beam and hybrid explicit search. For hybrid, the estimator is unchanged. The history is the last `repetition_window` tokens including the prompt and speculative ancestors. Overlapping occurrences count; multiple prior matches trigger only one charge. EOS is exempt. Require `2 <= ngram_size <= repetition_window` when enabled.

Each local score is `log_softmax(adjusted_logits)[token] - penalty * repeat_indicator`, before top-k selection, without renormalizing. Future weight multiplies the entire future contribution; the immediate cost still applies at H=1. Nonnegative costs preserve the partial-score upper bound. Adaptive entropy/gap use the distribution before this cost. Reported token ranks and generated NLL still use unmodified model logits. A search score with costs is not a sequence log probability.

Same eight prompts, GPU, fusion setting, warmup, timing and widths as above, but 32 tokens per request, fixed H3 and `ngram_size=4`. All 256 decisions per setting reached the length limit. Repeat rate averages `repetition_metrics` repeated five-gram fraction on generated IDs, excluding prompt, with 28 five-grams per completion. Timing is one pass per setting; search work differs.

| Future weight | Token penalty | Phrase cost | Repeating completions | Repeat rate | Raw NLL | Tokens/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 7/8 | 36.61% | 0.504 | 31.83 |
| 1 | 1.1 | 0 | 4/8 | 13.39% | 0.666 | 30.69 |
| 1 | 1 | 2 | 2/8 | 2.23% | 0.753 | 30.91 |
| 0.25 | 1 | 2 | 1/8 | 1.79% | 0.732 | 35.06 |

The full-weight phrase cost broke the department loop but did not name Paris. It also replaced some repeated `multiply` calls with undefined `mul` and `div` calls. Weight 0.25 recovered Paris but still failed simple arithmetic. Reducing exact repetition is not evidence of better reasoning or executable code. These are exploratory prompts, not a held-out evaluation; no defaults changed.

## Model D shared-prefix CPU experiment

Pass `model_d_shared_prefix=True` to `session.generate` or `model.generate` with explicit lookahead, rollout, adaptive, hybrid or beam search on native NumPy Model D. Default `False` retains full replay. The committed state must remain unchanged during each speculative batch. Branches broadcast the committed convolution tail, append only to private suffix rings, and mask overwritten physical slots in the original local ring. Sparse histories retain all original keys. A single softmax normalizes prefix and suffix together. Separate value reductions may change floating-point rounding. Each frontier reprocesses its suffix, not the committed prompt. Peak history storage excludes per-branch prompt copies, but attention scores still scale with visible history; GPU graphs are not supported.

CPU smoke results (not production throughput): `MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 PYTHONPATH=tests .venv/bin/python`, `dataclasses.replace(test_model_d._tiny(), context_length=L+8)`, float64 random weights seed 42, EOS 0, prompt IDs `1+i%30` for `i in range(L)`. Eight new tokens, lookahead depth 4, roots 4, branch width 2, beam 4, commit 1. Warm both paths, then time three requests per group in replay/shared/shared/replay/replay/shared order. Times include session generation and prefill. All token IDs and per-step explored row counts matched.

| L | Speculative token evaluations replay → shared | Replay ms/request range | Shared ms/request range | Total time ratio |
|---|---|---|---|---|
| 24 | 1351 → 99 | 29.72–31.12 | 19.51–20.48 | 1.53× |
| 128 | 5951 → 94 | 96.22–96.95 | 20.86–21.04 | 4.61× |
| 512 | 24784 → 99 | 340.74–347.05 | 27.06–27.71 | 12.53× |

Parity check: `MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q tests/test_lookahead_decoding.py tests/test_local_sparse_attention.py`. No real checkpoint, GPU, BF16 or peak-memory measurement. These random models often repeated tokens; speed is not a quality result.

CPU correctness baseline: at most K(H−1) speculative rows for rollouts or B(H−1) for beam width B. Each batch rebuilds complete histories from scratch, costing up to O(BH(context+H)) input token evaluations plus attention cost. Predictions for surviving prefixes are reused; scratch KV and convolution state are not. This can be expensive for long contexts or full-length beam search. No GPU memory, utilization, shared KV or acceleration claim.

Tiny CPU smoke experiment: float64 `test_model_d._tiny()` random weights seed 42, single-token prompts 1–16, EOS 0, one generated step, H=3, K=4, four draws, beam 4, default split and fitting seeds. On five validation contexts the linear and 16-unit search-best selectors both agreed 4/5 with bounded search, with mean regret 0.0447 nats and MAE 0.2044 vs 0.2555. This checks the measurement pipeline only, not pretrained performance or the sufficiency of probability features.

## Benchmark command

Run from the repository root with a native checkpoint containing a tokenizer and a version of `GenerationSession.stream` supporting `decoding_strategy` and `session.decisions`. Older sessions cannot supply these measurements; there is no fallback to ordinary sampling.

```sh
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m research.decoding_benchmark --checkpoint "$CHECKPOINT" \
  --strategies greedy sampling beam rollout lookahead adaptive learned hybrid \
  --selector-checkpoint "$SELECTOR" --seeds 42 123 --temperature 0.8 \
  --max-tokens 32 --lookahead-depth 3 --root-candidates 4 \
  --branch-width 2 --beam-width 4 --output decoding.json
```

Omit both strategy and selector flags for the six non-selector strategies. The default bank is `benchmarks/generation_prompts_v1.json`. For a small trial pass `--prompts` with a JSON file like `{"prompts":[{"id":"a","prompt":"Once upon a time"}]}`. The destination must not exist. The report contains prompt and completion text; keep it private if needed.

Each prompt × seed × strategy gets a new session in that order. The report records the inputs, runtime versions, checkpoint paths, per-request text, token IDs, stop reason, raw decisions, metrics and per-strategy summaries. Preserve the same source revision, immutable checkpoint and selector, prompt order, CPU and thread settings for replay. Wall time varies; repeat with reversed strategy order to check for warm-up bias.

- Timing covers stream consumption including prefill and text emission, excluding loading, session creation and reporting. Throughput divides total decisions (including EOS) by total elapsed seconds. No warm-up is discarded.
- Log probability, one-based rank, non-greedy fraction (rank > 1) and depth are token-weighted. Mean score gain uses only paired non-null `score - greedy_score` values. Search scores are not independent quality judgments.
- `explored` counts speculative prefixes, `evaluated_tokens` counts speculative prefill tokens and `pruned` sums reported pruning. These are not committed token counts.
- Repeat rate counts occurrences after the first of each generated ID within a request, divided by total returned IDs. Unlike decisions these normally exclude EOS. Undefined ratios are null.

`research.decoding_benchmark.sweep(model, prompts)` yields the 30 horizon/width combinations. Width sets all three limits. This repeats baselines and can be very expensive. `first_token_s` ends at the first token decision (including EOS), not the first visible text. `model_tokens` counts prompt, live decode calls and all scratch replay rows. `generated_nll` is on-policy, not teacher-forced cross-entropy. `quality` includes EOS rate, length, completion uniqueness and accuracy by `task` for prompts with `answer` (stripped exact match). Supply `scorer(item, text)` to the Python API for independent specialist judgments, including an approved sandbox for code. The benchmark never executes generated code itself. Compare matched accuracy differences against extra model tokens; the default unlabeled bank cannot establish reasoning gains. Selector ranking and regret require matched contexts; see [selector validation](token_selector.md).

Fixture validation (no weights or GPU): `MINI_LLM_BACKEND=numpy python -m pytest -q tests/test_decoding_benchmark.py`.
