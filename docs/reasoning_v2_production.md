# Reasoning V2: opt-in scheduler and artifact-archive integration

## Status and activation gate

This change integrates the existing population evaluator with the live scheduler. It is **not approval to activate reasoning V2 in production training**. No trained Model B/GPU validation was run. No model, optimizer, training entry point, or GPU implementation was changed by this work.

The actual `benchmarks/configs/foundation_capabilities_0097_progressive.json` was not edited. A local diff check showed no changes to it or `benchmarks/configs/natural_long_context_utilization_v2.json`. The foundation config still has both `natural_standard_v2` and `natural_full_v2` enabled every **500,000,000 supervised tokens**. This is configuration evidence, not evidence that an already-running process has loaded it.

The new standalone configs are deliberately opt-in:

| Config suffix | Math | Logic | Interval (supervised tokens) | Modes | E cases/domain | F cases/domain |
|---|---:|---:|---:|---|---:|---:|
| `reasoning_v2_fast.json` | 140 | 160 | 500M | ABCDF | 0 (disabled) | 8 |
| `reasoning_v2_standard.json` | 460 | 540 | 2B | ABCDEF | 32 | 32 |
| `reasoning_v2_full.json` | 1,300 | 1,500 | 5B | ABCDEF | all | all |

All use the existing full population files and their frozen `tier_ids`, not newly sampled banks. Context is 2,048 tokens for all tiers. Short-answer `max_new_tokens` is **64 for math** and **32 for logic**; `explanation_max_new_tokens` is **128** for both domains in every tier. Fast disables E (`fewshot_cases: 0`) and requests F on eight cases per domain. Standard and Full use two disjoint few-shot demonstrations for E. Native CUDA-graph decoding is preferred, **not required**. These settings are specified policy, not measured latency or memory recommendations. Fast F and Standard E/F counts are deterministic subsets, not full-population E/F measurements. Omitted `modes` resolve through evaluator `select_modes`: Fast defaults to ABCDF and the other tiers to ABCDEF; the scheduler manifest uses that same resolver.

## Evaluator API coordination

`benchmarks/live_suite.py` registers `reasoning_v2` and retains `reasoning_v2_pilot`. Both dispatch the existing `benchmarks.reasoning_v2.evaluate.run_reasoning_pilot`; population dispatch remains inside that evaluator. The new type requires a population bank. Pilot configs and their four-mode semantics remain supported.

The production parameter allowlist comes from the evaluator's installed `PARAMETERS` constant, minus `output_dir`. This avoids maintaining a divergent E/F keyword interface. The observed evaluator contract includes:

- Existing `tasks`, `task_ids`, `max_context`, `max_new_tokens`, `top_k_predictions`, and native-decode flags.
- `tier`: `fast`, `standard`, `full`, or `unseen`, where present in the bank.
- `modes`: A–F or canonical names, normalized by evaluator `select_modes`.
- `fewshot_examples`, `fewshot_cases`, `explanation_cases`, `explanation_max_new_tokens`.
- `bootstrap_samples`, `bootstrap_seed`.

Modes map to `completion_candidates`, `completion_free`, `explicit_mcq`, `open_free`, `fewshot_free`, and `explanation_free`. The evaluator records exact selected case IDs and E/F subset IDs in its protocol. Scheduler validation rejects unknown parameters, invalid tiers/modes, empty or invalid case selections, noninteger/nonpositive main budgets, invalid E/F subset counts, and invalid few-shot/bootstrap sample counts. Subset counts may be zero or null under the evaluator's API; callers wanting nonempty E/F coverage must request a positive count and inspect the recorded subset. The supplied configs request positive subsets for enabled E/F modes (Full uses all); Fast deliberately disables E with zero cases.

`output_dir` is intentionally not a suite parameter: the scheduler owns artifact placement. Production runs use the evaluator/report agent's existing `write_reasoning_reports` API in addition to scheduler-owned token/generation exports. No evaluator implementation was replaced by this work.

## Startup manifest and required IDs

Schedulers print JSON under `[benchmarks] resolved startup manifest:` and expose it as `scheduler.startup_manifest`. Rows contain benchmark ID, enabled flag, type, tier, population count, modes, interval, next due unit/value, selected task hash, source task hash where available, and protocol-identity hash.

Reasoning hashes include settings, tokenizer identity, and local reasoning Python source files; population banks are validated before selection. The startup `protocol_identity_sha256` is an **integration identity**, not the evaluator's `protocol_sha256`. The actual evaluator protocol and its hash are in completed results. The tokenizer identity may be a labeled probe fingerprint rather than a serialized tokenizer hash, depending on the adapter.

Natural-context rows resolve the corpus hash and a settings/source protocol identity. Legacy benchmark families without this resolver have null population/modes/task/protocol fields; null is **unavailable**, never a claimed completed hash. Disabled benchmarks remain visible. `from_file` emits the construction manifest and then a final manifest after resolving optimizer-step startup offsets; the final record is authoritative for step-based schedules.

An optional suite-level list enforces startup presence and enabled state:

```json
"required": ["math_reasoning_v2_fast", "logic_reasoning_v2_fast"]
```

Unknown, disabled, duplicate, or malformed required IDs error. This list does not activate benchmarks or change production config. It is a startup invariant, not a prohibition on explicit manual `run_selected(benchmark_ids=...)` filtering.

## Retry/resume invariant

**A failed event belongs to the original model/step/token/task/protocol identity. Later weights must never be relabeled as that event.**

For scheduled evaluation:

1. Resolve all currently due entries and persist their inventory before starting the first evaluator.
2. Persist `scheduler_<full_suite_hash>.json`, with `next_due`, `pending`, and `required_events`.
3. Write `attempt.json` before evaluation. It records the original evaluation identity and `running` status.
4. Write result/report/diagnostic artifacts, then commit `completion.json` with artifact SHA-256 values.
5. Advance the scheduling threshold only after `_evaluate_one` returns `complete`. Multiple crossed milestones retain the legacy coalescing behavior: one evaluation at current weights, with the next threshold strictly beyond current progress.

Exceptions produce `error.json`; `on_error=raise` rethrows, while `continue` returns an error event without advancing that benchmark. Detected gradient-value mutation is always fatal, including with `on_error=continue`. A subsequent call must use the original identity. `KeyboardInterrupt`/other uncaught interruptions leave an explicit `interrupted` pending state and an attempt record rather than a completed result.

Restarting from the same suite/output directory restores pending thresholds instead of recalculating past them from current tokens. Exposed model parameters are hashed with shape and dtype. A change to parameter bytes, optimizer step, or supervised-token total rejects retry. Task/settings/source/tokenizer identity is checked against an existing attempt before reuse/retry. Completed-result reuse verifies the receipt and required artifact hashes. Missing/partial receipts or artifacts are rejected, not silently treated as success or overwritten with a fresh measurement.

For adapters without `parameters()`, the hash status is explicitly `unavailable`. Unhashed **live** models are session-bound and cannot safely resume across process restarts. Unhashed **checkpoint** adapters may use the existing supplied checkpoint ID across invocations for compatibility. `run_checkpoint_suite._checkpoint_identity` is an immutable-path/size/mtime metadata tag, **not a cryptographic weights hash**. Checkpoint directories must not change during evaluation. The scheduler does not load weights. The Model D trainer now saves the crossing update before live evaluation when checkpointing is configured, and checks for a pending retry on the loaded model before advancing. For an unavailable original identity, see [Model D interruption recovery](model_d_dclm_4k.md#recovering-an-interrupted-milestone).

Operational consequence: with `on_error=continue`, training code might advance after receiving the error. The next scheduler call then raises if those weights/progress differ. This is intentional fail-closed behavior, not a background retry on newer weights. Recovery requires the original model state or an explicitly reviewed new evaluation identity/output location. There is no automatic abandon/relabel operation.

### Gradient-object and RNG preservation

Every scheduler evaluator call is wrapped in `_preserve_parameter_gradients(model)` and `_preserve_global_rng()`. The gradient guard retains original `param.grad` references, including `None`, and SHA-256 fingerprints of their shape, dtype, and bytes. On exit (including evaluator exceptions/interruption), it checks both current gradients and retained original buffers, then restores original references in `finally`. This permits equal-valued packed-view rebinding without changing training gradient object identity. It also detects mutations to detached original buffers.

This addresses the reported native validation guard failure: `_PackedProjection.refresh()` copies gradients into a packed buffer and rebinds parameter gradients to its views on first forward. The inspected `native_validation.main` similarly verifies values separately and restores original references. No packed projection, kernel, optimizer, or architecture code was changed here.

There is no model-sized gradient backup. Fingerprinting transfers/reads arrays one at a time and stores only references plus digests; peak temporary host memory depends on the largest gradient and conversion/serialization overhead, not a retained full-model snapshot. **A value mutation cannot be repaired from fingerprints.** The guard restores references and raises `_BenchmarkGradientMutationError`; the scheduler records failure and rethrows even under `continue`, so training must stop rather than consume potentially damaged gradients. Values are not silently rewritten or claimed recovered.

Python standard-library `random` state is now saved/restored alongside NumPy and the existing CuPy global RNG-object handling. CPU tests cover ordinary exceptions and `KeyboardInterrupt`, equal-valued rebinding, original `None` gradients, transitions to/from `None`, in-place/replacement/detached-original mutations, and actual packed refresh. They do not establish end-to-end trained-GPU continuation safety or parity; separate GPU evidence still needs review before activation.

## Artifacts and local archive API

Existing layout is retained:

```text
<output_root>/
  scheduler_<suite_hash>.json
  step_00000002/<benchmark_id>/
    attempt.json
    result.json
    completion.json
    report.html
    token_diagnostics.json
    generated.json
    summary.json           # population reasoning
    cases.jsonl            # population reasoning
    cases.csv              # population reasoning
```

Manual checkpoint directories keep the existing `step_<step>_checkpoint_<id>_suite_<hash>` naming. `result.json` retains raw cases, generated IDs/text, token log probabilities/ranks, full protocol, and tokenizer/checkpoint metadata. Token/generation JSON exports are projections for explicit archive inclusion; the raw result remains authoritative. Failure archives contain `error.json`, not invented successful diagnostics.

New APIs in `benchmarks/reasoning_v2/archive.py`:

```python
seal_event_directory(directory)
validate_event_directory(directory)
create_archive(root, destination, *, required_events, allow_failures=False)
validate_archive(path, *, required_events=None, allow_failures=False)
```

Each required event has this shape:

```python
{
    "path": "step_00000002/logic",
    "benchmark_id": "logic",
    "evaluation_identity": event["evaluation_identity"],
}
```

For live scheduling, use `scheduler.required_events` or the persisted state field as the expected inventory, including **every due natural V2 entry**. For a specific archive window, select the intended window explicitly from that persisted inventory; never infer the required list by globbing whatever results happen to exist. Manual checkpoint callers must supply their expected event inventory explicitly.

Example after evaluation, with concrete objects already available:

```python
from benchmarks.reasoning_v2.archive import create_archive, validate_archive

create_archive(
    scheduler.output_root,
    archive_path,
    required_events=scheduler.required_events,
)
validate_archive(archive_path, required_events=scheduler.required_events)
```

The archive contains `archive_manifest.json`, the explicit required-event list, outcomes, checkpoint/task/protocol fields, evaluation identities, and per-artifact hashes. Create validates a temporary ZIP before atomic rename. Missing/running/interrupted required events fail. Explicit error events can be archived only with `allow_failures=True`; this is an audit archive, not successful benchmark completion. Validation defaults to rejecting failures even when a ZIP contains them.

Reasoning requires result, receipt, HTML, token JSON, generated JSON, and population report exports. It checks protocol hashes, selected IDs/count, required modes and E/F subsets, and the population semantic result hash. Natural-context events require all evaluator-declared `report_paths`, `corpus_manifest.json`, and `runtime.json`. Their bytes are covered by the completion receipt and ZIP hashes. A required natural V2 event cannot be replaced by an unrelated reasoning event.

Always pass the independently retained `required_events` to `validate_archive` when checking completeness: a self-contained ZIP manifest alone cannot prove that its producer omitted no due event. Hashes detect corruption/inconsistency, not a malicious producer that can rewrite all manifests; there is no signature or external trust service. Relative paths are checked; duplicate ZIP names and escaping source symlinks are rejected. The API validates bytes without extraction.

## Actual local ZIP-writer audit

Evidence collected locally, without accessing external directories:

- Initial search covered **104** `.py`, `.sh`, `.yml`, `.yaml` files under `scripts/`, `.github/`, and root Python entry points. No `ZipFile`, `zipfile`, `make_archive`, shell `zip`, or `7z` call was found there.
- Expanded search covered **1,864** matching source/workflow files under `scripts/`, `.github/`, `mini_llm/`, `benchmarks/`, `experimental/`, and root Python/shell files.
- `research/natural_long_context/audit_natural_long_context_v2.py` imports `ZipFile` at line 17 and reads existing archives near line 193. It is not the benchmark ZIP writer.
- The new `benchmarks/reasoning_v2/archive.py` is a real, locally exercised artifact ZIP writer, but has no demonstrated external production caller.
- Actual other ZIP writers exist under `mini_llm/native_cpp/third_party/strata-712fec6b4297/`: `packaging/package_terminal.py` writes a ZIP near line 314; its module documentation identifies it as a self-contained **Strata Terminal distribution** builder. `packaging/feed_tool.py:_write_archive` writes a ZIP near line 128. These are third-party distribution/feed packaging paths, not evidence of MyLocal_LLM training benchmark archival. Other third-party matches include readers and tests.

**Unknown:** the actual process/command that produces production Model B checkpoint/benchmark ZIPs, its external directories, retention/filtering, execution environment, and whether it includes natural V2 reports. No external directory access was attempted, and no external packaging job was modified. Local archive tests must not be described as proof of that production ZIP path. A regex-based source audit also cannot rule out dynamically invoked tools or packaging outside the searched extensions/trees.

## Verified tests

Latest production and broad baseline commands below were rerun after the gradient-object/RNG preservation change. The narrower 46-test command records the earlier tier-policy validation.

```bash
MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q tests/test_reasoning_v2_production.py
# 39 passed in 20.85s

MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q \
  tests/test_reasoning_v2_pilot.py \
  tests/test_reasoning_v2_population.py \
  tests/test_live_benchmark_0092.py \
  tests/test_capability_benchmarks_0093.py \
  tests/test_progressive_benchmarks_0097.py \
  tests/test_generation_benchmark.py \
  tests/test_natural_long_context.py \
  tests/test_natural_long_context_report.py \
  tests/test_natural_long_context_v2.py
# 119 passed in 68.18s in the current integrated tree

MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q \
  tests/test_live_benchmark_0092.py \
  tests/test_reasoning_v2_pilot.py \
  tests/test_capability_benchmarks_0093.py \
  tests/test_progressive_benchmarks_0097.py \
  tests/test_generation_benchmark.py
# 46 passed in 1.22s after the tier-policy corrections.

MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.population --check
# Passed for math/logic full and unseen banks.

git --no-pager diff --check -- benchmarks/live_suite.py
# Passed.
```

The first broader test run found two integration compatibility failures: case-sensitive legacy `missing report` matching, and session-bound fallback identity preventing unchanged checkpoint adapters from reusing results. Those two localized fixes were applied; the exact broader command and production command then passed. No further rewrite/debug cycle was performed.

The tier-policy assertions verify both domain configs' exact intervals and initial due thresholds, explicit and omitted-mode manifest resolution, context/short-answer/explanation budgets, and disabled Fast E versus F8 (plus Standard/Full subset policy). The active foundation config's SHA-256 before and after these corrections was identical: `0617a7ace1bf3f9c29e7b222f0943eafdc02ee0fe8097d64574837340dc0506a`. Retry logic was not modified for the policy corrections.

The 39 production tests include nine gradient/RNG preservation cases and cover tiny **actual CPU model** evaluation, preserved parameter bytes, failure then same-identity restart/retry, interruption restart, rejection after step/token/weight changes, explicit error-archive policy, tier manifests/counts, parameter/required-ID validation, all required reasoning artifact omissions, ZIP omission/tampering, missing mode rejection, and required natural V2 artifact inclusion. The natural V2 archive fixture is explicitly **synthetic**. Legacy tests separately exercise natural-context functionality; neither implies a real production checkpoint ZIP or GPU smoke run.

## Remaining limitations and release gates

- Real trained-checkpoint/tokenizer alignment, native BF16/GPU decode parity, timing, memory pressure, and immutable-checkpoint retrospective results are not validated here. CPU random-model correctness is plumbing evidence only.
- Full production packaging integration remains unknown. The next useful experiment is to obtain the exact production packaging command/script and an immutable representative ZIP, then validate it against the independently retained due-event inventory.
- No per-case transactional resume: failed evaluation retries the whole event on the same identity. Missing reports/receipts fail closed and require explicit operator recovery; there is no automatic partial-artifact repair or migration of old unsealed results.
- Scheduler persistence is single-writer and per-suite-hash/output root. No interprocess lock, concurrency guarantee, or shared-storage crash-consistency stress test was added. Changing suite content creates a different state filename; operators must review unresolved old-suite inventories rather than assume migration.
- Hashing all exposed model parameters transfers/reads their bytes and can be expensive for large/GPU models; no performance claim is made. Buffers, hidden runtime state, optimizer state, and dataset state are not a cryptographic checkpoint snapshot. Unavailable hashes are explicitly labeled as described above.
- Natural evaluation still uses its established corpus/runtime compatibility checks; its startup integration hash is not a new evaluator protocol/source hash embedded in natural results. Generic legacy events do not gain full task/protocol identity resolution. The archive enforces comprehensive artifact lists for reasoning/natural events; it is not a new completeness schema for every historical benchmark family.
- `attempt.json` is an original running-intent record; terminal state is represented by result/error, the completion receipt, and scheduler pending state. Its running label alone must not override a valid complete receipt.
- Existing evaluator/verifier limitations still apply: bounded exact answer grammars, conservative generation grading, designed rather than empirically calibrated difficulty, correlated families, and restricted explanation certification. A–D case coverage and E/F subset coverage must not be conflated.
- A running trainer loads a suite at startup. Neither editing standalone configs nor this integration proves live-process activation. Only after the real-model gate and actual ZIP-inclusion gate pass should an operator change the active foundation suite and plan a controlled restart while preserving natural V2 entries.
