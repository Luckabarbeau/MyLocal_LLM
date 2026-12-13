# Production HTTP performance recovery — 2026-11-29

## Status

Follow-up: [2026-11-30 weighted-down experiment](WEIGHTED_DOWN_EXPERIMENT_20261130.md)
records the newer 262K-capacity/8K-chunk resident comparison, opt-in memory
reduction, and unresolved 16K production allocation failure. It demonstrates
no throughput gain; the earlier mmap comparison below is not the current
resident performance authority.

**Production targets remain unmet:** roughly2000–3000 fresh prefill tok/s and
40–50 complete decode forwards/s. Full top-10 is retained; no drafting, expert
tail omission, checkpoint replacement, or Strata-runtime linkage was introduced.
Defaults remain unchanged. Private benchmark prompts/responses live under logs/.

This report distinguishes controlled HTTP A/B, component timing, profiles,
static audits and failed resource admission. Gains across separate experiments
must not be multiplied or added.

## 1. Completed same-machine Strata reference

Artifacts: `research/qwen4exp/artifacts/serving/strata_matched_20261129/run_mmap_02/`, including the detailed
`AUDIT.md`, exact `workload.json`, engine identity, attested config, engine/server
logs, telemetry and raw responses. Installed engine0.1.59, one RTX5080, actual
IQ3_S checkpoint; no alternate model was silently substituted.

Resolved conditions:

-17408 context capacity, INT8 KV, `kv_resident=0` (not absent KV).
-4096 prefill cap, one stage, prefill pipeline off; prompt execution borrowed
  927 expert-cache slots /1.79GiB.
-1293 expert slots /2558MiB, all prefilled from its existing expert profile.
-19 workers plus participating/draining host. Strata warns15 is normally preferable
  but retains19, matching the local worker request rather than its recommendation.
-GGUF mmap in place, no pinned arena / `experts.bin` payload.
-Drafting off, MTP max0, suffix and lookup disabled, observed offered/accepted
  proposals0/0. `spec=4` is retained because native-IQ execution requires>=2;
  it is not evidence of active drafting.
-Attested config sets `STRATA_ROUTE_TAIL_SKIP=0`, route prior0, resident bias0.
  Route totals are consistent with10 experts/layer/token. Effective environment
  values were not independently dumped by the engine; no numeric parity claim.
-Prompt and conversation caches disabled; every request reported zero reuse.

| Fresh prompt | Strata prefill tok/s | Strata emitted decode tok/s |
|---|---:|---:|
|128|28.78|16.36|
|1024|171.90|19.39|
|4096|511.94|18.29|

The MyLocal production replay sent **the exact same serialized HTTP bytes**, with
matching128/1024/4096 backend prompt counts, same model ID, no thinking,
temperature1/top_p0.95/top_k20, max256 output, SSE and usage. Artifacts:
`research/qwen4exp/artifacts/serving/production_matched_mmap_20261129/`.

| Fresh prompt | MyLocal prefill tok/s | MyLocal emitted decode tok/s |
|---|---:|---:|
|128|35.25|20.64|
|1024|162.42|19.73|
|4096|466.72|18.98|

This is a current mmap-system diagnostic, **not equivalent arithmetic** or a
historical resident-source reproduction. Natural trajectories and output lengths
differ, as expected; emitted-token and complete-forward denominators are retained
separately. Server-local active timing implementations are not assumed identical
exclusive compute boundaries. There was one sample per size and no HTTP warmup
matrix. Startup filled the GPU profile, preceding sizes warm some files, and the
OS cache was uncontrolled. Strata recorded about27.6–34.4GB storage reads per
request. Neither implementation demonstrated the target in this comparison.

A fully resident Strata attempt (`run_01`) was blocked by its51.84GiB available-RAM
preflight when only about40GiB was available. Guards were not bypassed. The first
mmap attempt (`run_mmap_01`) failed before engine launch because the installed
server requires a private ownership-attestation key. The harness was corrected
against the actual installed API, using a fresh environment-only secret and
verifying telemetry HMAC/instance identity; secrets are not saved. Installed
server controls were not weakened. CPU tests cover the handshake and mmap guards.
The unchanged helper's old2500/75 acceptance gate is not this task's40–50 goal;
its `pending` status and exit codes are not throughput acceptance.

## 2. Variable-length immutable metadata reuse

`mini_llm/ops/native_prefill_pipeline.py` separates static expert metadata from
current token count. Static key still includes top-k, geometry, source/placement,
ring allocation, stream and policy. `_chunk_layer()` creates fresh token-shaped
mapped IDs, route counts/events and submission state. The execution workspace
remains keyed by `(T,K,E,D,F)`. Immutable canonical-source snapshot guards remain;
unknown providers still take the conservative resolver path.

The original production cProfile (`research/qwen4exp/artifacts/serving/production_profile_20261129/`) showed
3956→3957 tokens rebuilding24576 weight validations,23264 provider lookups and
full metadata signatures despite frozen placement. A completed profile fence in
`research/qwen4exp/artifacts/serving/production_metadata_profile_verified_20261129/` proves the second request
now has:

- `_restore_metadata`:1 call, about8.18ms cumulative.
- `_source_snapshot_guard`:1 call, about5.49ms cumulative (nested).
- No `_metadata_signatures`, `_save_metadata`, `_validate_weights`, or
  `cpu_source_weights` calls in that profile.

This is removal of measured repeated work, **not an isolated HTTP wall-time
speedup claim**; file faults and host conditions varied across sessions. An earlier
profiling attempt terminated before its final handler profile file was flushed;
that artifact is retained, and the later explicitly completed capture is authority.

## 3. Dedicated Strata singleton attention port

New `mini_llm/ops/source_qsa_decode_kernel.{py,cu}` ports the64-cell INT8 split-K
pass plus stable chunk merge. The requested file is absent at the existing
712fec6... source pin; this port explicitly identifies the clean external Strata
revision **c77572806996349b49995e4f98d41b5294d36a21**, exact upstream hashes and MIT
notice. It is not a claim of upstream's default5080 dispatch.

Enable `MINI_LLM_QSA_DECODE_KERNEL=splitk` with source decode attention. Default
`prompt` retains the old binding. It reads existing page4 Q8 pools directly,
retains INT8 codes/per64 FP16 scales and FP32 output/gate, and changes the query
and reduction graph. Therefore it is an explicit arithmetic policy, **not
bit-exact prompt-kernel parity**. Switching modes rebuilds the private cache.
817600B scratch/layer is included in admission and allocator-reservation checks;
no hot-path scratch allocation, selected-ID download or new engine link.

Component artifact: `benchmarks/source_qsa_decode_kernel_v1.json`.
At2051 selected cells, paired CUDA-event medians were about151–153us for the
prompt singleton kernel versus30–32us for split-K, ~5x. Small1/128 selections
were slower on split-K. Ordinary-input max attention absolute error was6.72e-7;
FP32-gated max2.87e-7. Tests retain tolerances and conditioning diagnostics for
extreme logits. No independent full-model quality acceptance is implied.

Production HTTP artifact: `research/qwen4exp/artifacts/serving/production_splitk_ab_20261129/`. Separate server
lifetimes, identical fresh3956/3957-token natural prompts,128 output-token budget:
measured prompt mode26.55 versus split-K27.16 complete forwards/s. Prefill4.975
versus4.101s varied for reasons not attributable to a decode kernel. This small,
sequential run does not establish a robust2.3% production gain or5x model gain.

## 4. Causal route-placement opportunity — no mutation

`probe_production_route_opportunity.py` captures a completed real HTTP prefill
and following natural decode heat using existing native counters. It verifies
48 layers ×10 routes ×127 forwards =60960 total routes, excludes private graph
warmup accounting and refuses invalid deltas. It neither mutates placement nor
uses future decode heat to rank experts.

Artifact: `research/qwen4exp/artifacts/serving/production_route_opportunity_20261129/`.

- Actual fixed-cache GPU routes:6230 /60960 (~10.2%).
- Hypothetical same-slot-class placement ranked from that prefill:9932 (~16.3%).
- Saved CPU misses8989 minus displaced hits5287 =3702 net CPU evaluations avoided.
- Only about6.8% of current CPU work removed, for1190 incoming experts and
  2422528000B payload replacement.

This does not justify implementing a risky graph-preserving multi-component
cache refresh now. The result is causal locality evidence, not measured runtime
speedup or proof that every prompt has the same opportunity.

## 5. Token-batched host history publication

New `mini_llm/ops/qsa_host_commit_batch.py` adds a context-scoped, serialized
12-layer transaction. `MINI_LLM_QSA_HOST_COMMIT_BATCH=1` requires host source
attention, device-batched validation and model-deferred validation.

Each QSA layer packs K/V/raw into bounded device storage, enqueues a nonblocking
D2H to owned pinned storage, and accumulates finite/range errors in its existing
status. Canonical NumPy history is published only after the model's global
status and native-service check pass. The source cache commits after canonical
writes; failure fences outstanding copies, invalidates speculative pools and
poisons the generation state. GPU pooled/recurrent history remains speculative
on a failed request, which must not resume. No finite checks were removed.

Workspace is55296B device payload plus a bounded pinned slab (allocator rounding
is handled with an explicit NumPy element count), included in resident accounting
and explicitly released on model close. Default per-layer commit is unchanged.

Controlled artifact: `research/qwen4exp/artifacts/serving/production_commit_batch_ab_20261129_v2/`, one resident
HTTP server with A/B/B/A scheduling policies and alternating fresh prompt identity.
Both warm modes precede measured requests. Same-prompt generated choice objects
were identical across policies; this is not bitwise-logit or quality acceptance.

| Prompt identity | Old commits forwards/s | Token batch forwards/s |
|---|---:|---:|
|A,3956tokens|24.47|26.18|
|B,3957tokens|24.20|25.79|

About6.6–7.0% better complete-forward rate in this paired run. Prefill varied and
is not attributed to this decode change. Both modes use split-K, existing sparse
frontend capture and full top-10. First failed benchmark launch had an argv slice
error before loading; it is retained. The reusable harness fixes that construction
and always stops its owned process.

## 6. Expanded sparse frontend capture — no clear additional gain

`MINI_LLM_QSA_INDEX_FRONTEND_GRAPH=1` adds index-query projection, norm and runtime
RoPE to the existing sparse frontend graph. It must be set before model build
so index projection uses the established capture-ready wrapper. Direct dense
CuPy matvec is not capturable; tests caught that and now compare eager/captured
execution of the **same** capture-ready projection. The default index projection
path is untouched. The flag can require a new arithmetic evaluation for formerly
noncapturable BF16/dense projection paths; bit parity against a different wrapper
is not assumed. Graphs are rebuilt when the frontend structural mode changes.

Artifact: `research/qwen4exp/artifacts/serving/production_index_frontend_ab_20261129/`, one resident server,
fixed token batching and split-K, same capture-ready projection in both modes:

| Prompt identity | Outside graph forwards/s | Captured index forwards/s |
|---|---:|---:|
|A|30.09|30.42|
|B|29.77|29.64|

Generated responses matched across modes, but the result is mixed/no clear
speedup. Do not attribute this session's generally faster baseline to index
capture or add gains across experiments. The flag remains opt-in.

## Verification and remaining work

Latest GPU-compatible regression: **792passed /1skipped** (optional timing).
CPU serving/source/model, placement-opportunity and Strata ownership/guard tests:
**123passed /13skipped /36subtests passed**. Earlier aggregate CUDA invocation
stopped after783passes in a pre-existing NumPy-logit serving fixture calling
CuPy argmax; that fixture was verified in the CPU run, not hidden by a production
change. New token batching and index capture also passed their focused tests.
`git diff --check` passed.

All owned servers are stopped;8095 and8096 are closed. No branches/commits or
unrelated process changes. Existing user work and failed artifacts are preserved.

The next high-leverage measurement is a current production critical-path trace
with token batching enabled: distinguish exposed CPU expert latency from QSA
submission and transfer waits. A full native sparse-QSA computational unit may
be useful, but it needs an explicit state/validation/capture contract; simply
removing the last validation fence or bypassing placement fingerprints is unsafe.
Current results do **not** satisfy2–3K prefill/40–50 decode in the real server.
