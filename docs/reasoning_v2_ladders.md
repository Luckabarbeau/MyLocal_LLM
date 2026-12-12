# Disjoint reasoning v2 operation ladders and shortcut controls

## Scope and bank

Only `benchmarks/reasoning_v2/ladders.py`, `benchmarks/reasoning_v2/controls.py`,
`tests/test_reasoning_v2_ladders.py`, and this document implement this extension.
The existing 1,300 math + 1,500 logic population, pilot, evaluators, progression
code, configurations, and GPU paths are not changed. This is a separately
versioned diagnostic bank, not additional population coverage or an unseen
holdout: operations overlap the existing task languages.

`build_ladders()` returns a JSON-compatible bank with 192 cases: two domains ×
two recipes × four variants × six levels × two tracks. The recipes are affine
arithmetic, rational arithmetic, Boolean equivalence propagation, and Boolean
negation propagation. Depth 1–6 counts composed operations, not empirical
model difficulty or broad mathematical/logic capability. Four variants rotate
candidate positions. Logic variants cover entailed, contradicted, underdetermined,
and inconsistent premises; inconsistency takes priority under classical semantics.

Each `scenario_id` has two separate six-level tracks:

- **independent:** one operation with the correct input supplied locally. This
  intentionally isolates a component and may supply a reference intermediate.
- **cumulative:** compose the first N operations from the original input/premises.
  Never append a reference answer, expected intermediate, a previous model
  answer, or independent-stage transcript. Stage six is the full original
  problem, evaluated by actual free generation as well as likelihood.

Candidate scores and generation use identical completion prompts. Choices are
not shown to free generation. Independent success is not evidence of a valid
internal reasoning chain, nor does independently passing every stage establish
successful composition. Cumulative probes are also independently prompted: this
is not a multi-turn rollout or teacher-forced solution trace.

References are built with exact Python `Fraction` arithmetic and a Boolean
parity/answerability construction. `validate_ladders(bank)` checks the complete
fixed specification and then calls `formal.validate_case` for every case,
independently using SymPy arithmetic or exhaustive Boolean model enumeration.
It also verifies candidate uniqueness and a unique correct option. The bank
contains a deterministic SHA-256; there is no new checked-in JSON artifact.

```sh
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.ladders bank --check
# Optional artifact at a caller-selected path, never needed by evaluation:
# python -m benchmarks.reasoning_v2.ladders bank --output /tmp/ladders.json
```

`--check` reconstructs and verifies the fixed v1 specification without writing;
it does not compare a separately frozen JSON file. `--check --output` is rejected.

## Evaluation adapter API

```python
from benchmarks.reasoning_v2.ladders import build_ladders, evaluate_ladders

bank = build_ladders()
result = evaluate_ladders(
    model, tokenizer, bank=bank,
    task_ids=None,             # optional exact nonempty subset of IDs
    max_context=1024, max_new_tokens=32,
)
```

Use a loaded repository model with `forward(..., return_cache=False)` and a
tokenizer implementing `encode`/`decode`; the existing `live_suite._generator`
also honors `model.create_benchmark_generator(max_context=...)` for adapters.
No checkpoint loader or GPU launch is added here. Evaluation reuses
`evaluate.score_choice`, `choice_summary`, and `generate_free` with
`formal.verify_answer`, rather than inventing a second decoding implementation.
A **new generator is created for every prompt**, with greedy seed 42; global RNG
state is preserved. Both total and mean candidate log probabilities are retained.
Contexts are never silently truncated. Generator horizon errors and backend
errors propagate rather than becoming model reasoning failures.

Results contain the selected IDs, bank hash, tokenizer identity, budgets,
protocol hash, per-candidate scores, emitted IDs, actual-prefix reference forward
scores, prompts, stop metadata, and formal verdicts. Runtime timings are not
expected to match across repetitions. The protocol hash identifies settings,
not checkpoint identity or a complete source-code provenance manifest; callers
must record checkpoint and source revision separately.

`summarize_ladders(rows)` reuses `progression_0097.summarize_progression` for
first failed stage and passed prefix, separately for recognition sum,
recognition mean, and generation. Reports include stage accuracy, all observed
stages passed, complete-ladder accuracy (only exact stages 1–6), matched
recognition/generation counts, generation failure types, and family means.
A subset passing every observed stage does **not** count as a complete ladder.
`first_failed_stage=None` means no observed failure, not untested-stage success.
Recognition-only failures distinguish generation problems from failure even
with candidates, but do not identify a psychological cause.

Free-answer status follows the existing evaluator: correct, incorrect,
unparseable, incomplete, or potentially truncated. Budget exhaustion without a
completed first answer line is marked truncated even if a short partial answer
happens to match. Later prose is not proof verification. Reference forward
rescoring of emitted IDs does not establish optimized-backend decode parity.

## Static shortcuts and tokenizer audit

```python
from benchmarks.reasoning_v2.controls import audit_bank, tokenizer_audit
report = audit_bank(bank, tokenizer=tokenizer, seed=97)
# Also accepts load_population('math' or 'logic', tier)'s existing dictionary.
```

Static baselines are random, first, last, shortest character string (first-index
tie break), first/last mentioned entity, and always unknown. Random draws are
seeded by `(seed, case ID)`, stable under bank reordering and subsetting, without
touching process RNG state. Unknown always emits `cannot be determined` even
when it is not a candidate. Entity controls locate bounded entity-name mentions
in the actual question; if no entity is mentioned they are inapplicable, not
silently replaced by first candidate. If an entity name is not an answer label,
its prediction fails verification. Report eligibility/coverage alongside accuracy.

The optional tokenizer audit uses **the real supplied tokenizer**, with the same
joined-if-prefix-stable / separate-boundary fallback as `score_choice`. It reports
prompt and candidate token counts, correct versus distractor lengths, boundary
policy counts, and shortest-token baseline accuracy. Character length is not
presented as token length. Without a tokenizer the field is explicitly `None`.
The CLI does not pretend a byte proxy is the model tokenizer:

```sh
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.controls
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.controls --population math --tier fast
```

Static audits can expose candidate-position and length artifacts. They cannot
measure candidate-only model likelihood without a model.

## Actual model controls and shuffled-input semantics

```python
from benchmarks.reasoning_v2.controls import evaluate_controls
controls = evaluate_controls(
    model, tokenizer, bank,
    controls=('candidate_only', 'premise_removed', 'premise_shuffled',
              'invalid_shuffled_words'),
    seed=97, max_context=1024, max_new_tokens=32, generation=True,
)
```

`generation=False` is the default; candidate scores are still **actual** calls to
`score_choice`, not synthetic predictions. Optional generation reuses
`generate_free`, with a fresh generator per eligible control/prompt.

| Control | Meaning and scoring |
|---|---|
| candidate_only | Score answers after only `Answer:`. Original-label accuracy measures answer-prior shortcuts, not solving an empty problem. |
| premise_removed | Remove all Boolean constraints, render the remaining query, recompute formal truth and choices. Score against the **new** underdetermined target, never silently reuse original truth. |
| premise_shuffled | Reorder a conjunction of Boolean premises, re-render the prompt, and check that formal truth is unchanged. Original truth remains a valid target. A one-premise/no-premise shuffle may be an identity. |
| invalid_shuffled_words | Shuffle words in the original question. This is not a defined formal problem or a valid semantic invariance test. Retain likelihoods, predictions, and optional emitted text, but **no accuracy target, correct rank, margin, or correctness boolean**. |

Premise removal and valid premise shuffling are supported only for the explicit
Boolean language, including existing Boolean population cases. Other formal
kinds are reported unsupported with coverage counts; expressions are not
mistakenly treated as unordered premise lists. In particular, permuting state
updates is generally **not** truth-preserving. Invalid word shuffles are explicitly
separated from valid conjunction permutations; their scores cannot establish a
reasoning failure or success. All transformations copy their input. Controls are
diagnostics, not a causal certification that the model used each premise.

Related variants and all depths/tracks share `family_id`; there are just four
recipe families in this bank, not 192 independent trials. Static and actual-model
reports include family means and pairwise Pearson correlations of those means.
Zero-variance/insufficient profiles yield `None`, not a misleading perfect
correlation. These four-family correlations are descriptive and very weak
statistically. Use family-clustered resampling for any later uncertainty analysis;
this extension does not claim confidence intervals or population generalization.

## Focused CPU validation

```sh
MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q tests/test_reasoning_v2_ladders.py
```

Tests cover all 192 formal references, disjoint IDs/families, deterministic bank
construction, corruption rejection, original-premise cumulative graphs,
independent/cumulative equality, partial and full progression summaries,
recognition/generation distinctions, shortcut coverage, real tokenizer boundary
fallback, valid/recomputed/invalid control targets, and input non-mutation.

Real tiny float32 NumPy `DecoderLanguageModel` tests exercise both domains,
both tracks, levels one and six, likelihood scoring, actual generated IDs and
reference rescoring, repeatability, fresh generator identities, weight/RNG
preservation, plus all four actual scorer controls with optional real generation.
These are execution/contract tests on random weights, not demonstrations of
reasoning accuracy. There are no GPU tests or production-checkpoint claims.
