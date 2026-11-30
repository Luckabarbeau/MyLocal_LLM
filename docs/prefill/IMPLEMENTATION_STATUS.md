# Python/CuPy prefill implementation status

Updated: 2026-11-29.

## Production HTTP recovery and controlled Strata reference

[PRODUCTION_RECOVERY_20261129.md](PRODUCTION_RECOVERY_20261129.md) records the
latest real-server work. Variable prompt lengths now reuse immutable expert
metadata without stale token-shaped buffers. An explicit Strata split-K attention
port is integrated with bounded scratch. Opt-in token-level host-history commit
batching improved a same-server HTTP A/B from24.2–24.5 to25.8–26.2 complete
forwards/s, with identical generated responses; expanded index frontend capture
showed no clear further gain. Separate sessions near30/s are not additive gains.
The no-drafting/full-routing Strata mmap reference and exact-payload MyLocal replay
both remained storage-sensitive and below target (~512vs467prefill tok/s at4K;
~18.3vs19.0emitted decode tok/s). Resident reference startup was RAM-guard blocked.
Production2–3K prefill/40–50decode remains unmet. Defaults are unchanged and all
servers stopped. Latest relevant GPU regression792passed/1skipped; CPU123passed,
13skipped,36subtests passed; exact scope and failed artifacts are in the report.

## Context scaling and decode follow-up

Full-pipeline8K/16K and advancing continuation runs are now retained in
[CONTEXT_SCALING_AND_DECODE.md](CONTEXT_SCALING_AND_DECODE.md). The fixed-cache
source candidate measured1854–1933tok/s at8K and1950–1952tok/s at16K,
with roughly31–32 complete decode forwards/s in the later64-forward windows.
This uses a complete observed warm-route source, not unseen-prompt acceptance.
GPU source selection, direct INT8 attention, batched validation, sparse frontend
capture and shared expert-source ownership remain explicit opt-ins. The40–50/s
decode target remains unmet. Experimental cache lending restores placement but
regresses prefill and is not recommended. Larger8K prompt chunks hit admission
guards and remain unverified. Combined CUDA regression:1241passed/39skipped;
CPU:246passed/32skipped; explicit-library adoption/lending/slot CUDA:50passed.

## Earlier verified state — 1938–1964 tok/s, conditioned 4K prefill

**The 2000–3000 tok/s target remains unmet.** Latest complete-model artifact:
[`source_ring384_snapshot_profiled31_4096_ab_v1.json`](../../benchmarks/source_ring384_snapshot_profiled31_4096_ab_v1.json).
RTX 5080, actual IQ3_S checkpoint, 4096 fresh token IDs, context8192, one4096
chunk, frozen2.5GiB GPU expert cache,512MiB GPU KV prefix. All ten routed
contributions execute. No Strata engine/server/library is used as the runtime;
source-derived kernels and scheduling are integrated into this framework.

### Operating condition and timing boundary

This is **route-profile-conditioned**, not unseen-prompt acceptance. A prior full
request determines which missing experts to copy into a prefill-only registered
host source. The31GiB cap prepares16264 of16897 selected missing experts:
33,247,590,400 payload bytes /33,284,771,840 page-rounded pinned bytes. Preparation
took36.66s outside timing. Uncovered experts retain the mmap/bounce path. The
source neither changes decoder expert placement nor substitutes resident experts.

Both arms receive an **untimed immediate same-policy prime** before each recorded
trial, to measure valid static-metadata cache hits fairly. Prime duration and
prompt/continuation hashes are retained in the artifact. Each prime and recorded
request starts with fresh generation state and recomputes the entire prompt:
this is weight/metadata warmth, **not prefix reuse**. Rates below divide4096 by
complete prompt-prefill wall time, not kernel-only time or request-plus-setup time.

| Ring | Timed prefill seconds | tok/s | Major faults |
|---|---:|---:|---:|
|192slots /512MiB A|2.11823|1933.69|0|
|384slots /1024MiB B|2.11361|1937.91|0|
|384slots /1024MiB B|2.08531|1964.22|0|
|192slots /512MiB A|2.12280|1929.53|0|

Prompt logits and both forced continuation-window end logits are byte-exact
across arms, primes, and warmups. Candidate continuation is22.18/23.25 forwards/s
for the first window and24.12/23.85 for the next; these are forced complete
forwards, not sampled-output-quality results or short-context decode rates.
Sampled minimum available RAM stayed about7GiB, with the6GiB reserve retained.
The best time is37.31ms (1.82% in time) above the2.048s threshold for2000tok/s.
Do not round this to a demonstrated2K result, or equate this memory policy with
Strata's historical fully registered complement.

### Implemented paths and their contracts

All remain explicit opt-ins; serving defaults are unchanged.

- `MINI_LLM_NATIVE_PREFILL_SUBMIT=1`: C++ whole-layer wave submission using the
  existing GU/down kernels, with descriptor/array ownership through retirement.
- `prepare_profiled_host_source()` and `last_route_counts`: a pipeline-owned,
  bounded prefill-only packed source; original layer/expert IDs are retained.
- `MINI_LLM_NATIVE_PREFILL_REGISTERED_FIRST=1`: registered/resident-first compute
  permutation, original router IDs mapped explicitly, rank-order combine intact.
- `MINI_LLM_QSA_SOURCE_SELECT=1`: source radix selection with lower-cell-index ties.
  This is an explicit membership policy, not old `ggml_cpu` tie parity.
- `MINI_LLM_QSA_SOURCE_SLAB_ROWS=128|256|512`: bounded legacy source score/selection
  slabs. Larger slabs alone have not shown a clear full-pipeline gain.
- `MINI_LLM_QSA_SOURCE_CHUNK=1`: `source_qsa_chunk.py` bypasses the legacy2051-cell
  prefix/sparse split. Six whole-chunk dense products feed source norm/RoPE,
  FP16-rounded raw index pooling,3xTF32/radix selection,INT8 attention,FP16 gate,
  and source output projection. Canonical FP32 host history and next-decode state
  remain supported; validation/projection failure does not commit state. Restricted
  text geometry and the16384-cell/64MiB history bound raise explicitly, not fall
  back silently. This arithmetic differs from the old FP32/reference policy.
- `MINI_LLM_NATIVE_PREFILL_EARLY_ROUTES=1`: publishes grouped counts before shared
  work, reusing preparation once. Correctness tests pass, but no clear paired
  speedup was measured; latest candidate keeps this off.
- `MINI_LLM_NATIVE_PREFILL_WAVE_FENCES=1`: one consumed-wave release event,
  generation-safe pool reuse, deduplicated stream waits. Exact wrap/failure tests
  pass. Event-record reduction is real, but end-to-end gain was not clearly
  isolated; between-session speed changes must not be attributed to this flag.
- `MINI_LLM_NATIVE_PREFILL_METADATA_CACHE=1`: guarded static pointer/layout/blob
  descriptor reuse; route counts, events, scratch and native plan state stay fresh.
- `MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT=1`: requires metadata caching. Restricts
  source-layout reuse to the canonical immutable GGUF provider/read-only store
  and known source owners. Identity, liveness, placement, layout, registration and
  explicit snapshot-token guards invalidate reuse. Custom/overridden providers
  retain conservative lookup. `clear_source_cache()` invalidates snapshot tokens;
  `invalidate_source_snapshots()` is available for explicit setup changes.
  Instrumented resolver wrappers intentionally disable this fast path, so its
  performance experiment uses uninstrumented trials and verifies hit counters.

### Retained paired experiments

All artifacts below are in `benchmarks/`. A/B within a row is the comparison;
**do not add gains across rows or treat separate sessions as controlled pairs**.

| Artifact stem | A to B timed seconds | Evidence/limit |
|---|---|---|
|`source_submit_4096_ab_v1`|3.05–3.10 to2.87–2.95|Native submission; some faults, exact hashes|
|`source_profiled_dma_4096_ab_v1`|2.78–2.82 to2.691|Full conditioned source, bounce to direct DMA; zero timed faults|
|`source_priority_4096_ab_v1`|2.68–2.69 to2.494–2.506|Registered-first;0–2faults, exact hashes|
|`source_ring192_profiled_4096_ab_v1`|2.522–2.558 to2.380–2.396|96 to192slots, conditioned full source; zero faults|
|`source_slabs512_mmap_4096_ab_v1`|3.483/2.831 to2.886/2.819|128 to512rows; fault imbalance, no clear gain|
|`source_chunk_mmap_4096_ab_v1`|2.829 to2.766–2.791|Whole source QSA;11–69faults; changed arithmetic, not cross-policy parity|
|`source_early_routes_profiled28_4096_ab_v1`|2.343–2.371 to2.337–2.351|28GiB source; no clear early-publication gain|
|`source_wave_fences_profiled28_4096_ab_v1`|2.140–2.155 to2.130–2.148|No clear fence gain; both arms faster than preceding session|
|`source_metadata_profiled28_4096_ab_v1`|2.142–2.188 to2.123–2.135|Verified cache hits;0–871faults confound attribution|
|`source_snapshot_profiled28_4096_ab_v1`|2.406–2.408 to2.284–2.289|Zero faults, exact hashes; repeatable~5% gain|
|`source_ring384_snapshot_profiled31_4096_ab_v1`|2.118–2.123 to2.085–2.114|Latest controlled ring pair; zero faults, exact hashes|

Snapshot B avoided23264 host-layout reconstructions and8437 canonical-provider
lookups per timed request; both metadata/blob-cache and snapshot hit counters
were checked. The slower absolute snapshot session is retained, not discarded.

Guard failures are retained as failures, not performance evidence:
`source_slabs512_profiled_4096_ab_v1` and
`source_early_routes_profiled_cache35_4096_ab_v1` could not prepare the full
conditioned pinned source within the6GiB reserve.
`source_early_routes_mmap_cache35_4096_ab_v1` hit device admission before profiling
(need4217100272B, free4213964800B). No reserve/admission guard was bypassed.

### Reproduction and validation

Use the exact `environment` and `arguments` dictionaries plus source hashes in
the latest artifact; GPU UUID is`GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d`.
Profiler additions are `source_slabs`, `source_chunk`, `source_early_routes`,
`source_wave_fences`, `source_metadata`, `source_snapshot`, and
`--prime-recorded-trials`. Metadata/snapshot comparisons always prime both arms;
other comparisons prime only when requested. Scheduling comparisons require
exact hashes, including primes; arithmetic comparisons require per-policy
repeatability and explicitly do not establish cross-policy numerical parity.

Latest combined CUDA command (CuPy backend, single visible5080):

```sh
.venv/bin/python -m pytest -q tests/test_native_prefill_pipeline.py \
 tests/test_native_prefill_cuda.py tests/test_native_prefill_dense.py \
 tests/test_gated_delta_source_tc.py tests/test_qsa_source_prompt_integration.py \
 tests/test_source_qsa_chunk.py tests/test_source_qsa_dispatch.py \
 tests/test_source_ple_prefill.py tests/test_qwen4exp_chunked_prefill.py \
 tests/test_prefill_profile_instrumentation.py \
 tests/test_0264_canonical_source_handles.py --maxfail=1 -rs
```

**829passed /32skipped**. CPU (`MINI_LLM_BACKEND=numpy`) chunked-prefill,
profile-instrumentation, canonical-source-handle and sparse-IQ suites:
**151passed /31skipped**. `git diff --check` passed. Skips are not passes.
These establish a regression-tested implementation state, not independent
full-model quality acceptance of the changed source arithmetic.

Remaining acceptance work: demonstrate≤2.048s repeatedly; isolate residual
submission/setup costs without invalidating snapshot guards; validate unseen
prompts/source coverage and16K history; establish independent full-model
numerical/quality acceptance. Current snapshot bounds do not support a16K prompt
plus additional continuation beyond16384cells. No broader-context or3K claim.

## Earlier baseline: native issuance + source PLE/embedding — 1223–1237 tok/s at fresh 4K

Latest complete-model interleaved A/B:
`benchmarks/source_embedding_4096_ab_v1.json` — identical 4096 token IDs,
context8192, one4096 chunk, 2.5 GiB expert cache, 512 MiB GPU KV prefix,
frozen placement. All other source policies were fixed; only embedding
initialization changed. After warmups, four timed trials (A/B/B/A):

| Policy | Prefill seconds | tok/s | Major faults |
|---|---:|---:|---:|
| Per-token CPU embedding A | 3.76488 | 1087.95 | 0 |
| Selected-row source GPU embedding B | 3.34878 | 1223.13 | 0 |
| Selected-row source GPU embedding B | 3.31080 | 1237.16 | 0 |
| Per-token CPU embedding A | 3.78392 | 1082.47 | 0 |

Prompt logits and both fixed continuation-window end logits were **byte-exact
across all four trials**. Frozen placement was unchanged. This isolates a
same-embedding-arithmetic speedup, not acceptance of all earlier changed source
policies against independent model output. Immediate candidate continuation:
first16 forwards20.32/21.14 forwards/s, next8 forwards21.73/23.05. These are
longer-context forced-forward measurements, not the historical short-context
~40/s rate or sampled-output-quality evidence. ~2052tok/s remains ~1.66x away.

### Implemented production paths (all opt-in)

- `NativePrefillPipeline` now supports `direct_host`, `routed_stream`,
  `selective_unpinned` and `host_mode='native'`. Direct DMA validates complete
  contiguous registered G/U/D bundles and retains source owners. Unregistered
  experts retain bounded bounce storage. Routed mode publishes 512 int32
  counts/layer asynchronously, never route IDs. Only completed known-zero
  counts permit skipping a transfer; selected expert contributions are unchanged.
  Strict unpinned mode waits for counts **before touching file pages**.
- `native_prefill_issuer.{cpp,py}` moves staging workers, memcpy, route-event
  queries and per-blob CUDA event/DMA calls out of Python. Uses a lazy
  source-hashed shared helper, CUDA driver API, GIL-releasing ctypes calls;
  no Strata engine/library, GPU callback or toolkit-header build dependency.
  Python still submits the existing tested GPU arithmetic once per batch.
  Parent publishes consumed progress per batch and retains all sources,
  events, descriptors and arrays through stop/join plus stream retirement.
- Ring settings are explicit: `MINI_LLM_NATIVE_PREFILL_RING_MIB=256` and
  `MINI_LLM_NATIVE_PREFILL_RING_SLOTS=96` give96 actual slots of2662400B,
  versus50 under the old128MiB budget. Host bounce ring16slots,4workers.
- `MINI_LLM_PLE_PREFILL=source` uses `source_ple_prefill.{py,cu}`:
  exact batched uint64/EOS hashing, bounded selected IQ4_NL row reads and
  GPU decode, source BF16 key/value GEMMs, norm/gate and causal dilated
  convolution/history. The16-head table is never uploaded. Activations and
  row buffers are tiled at256tokens. Both BF16 weights resolve from the
  existing store and are retained in the current dense-workspace cache.
  Returned history and predecessors remain the existing immutable PLEState.
  Source convolution taps round toFP16 and reductions/operands differ from
  the old scalar FP32 policy; cross-policy bit parity is not claimed.
- `MINI_LLM_EMBED_PREFILL=source` reuses source `group32<23>` IQ4_XS
  unpack into FP32, deduplicates selected token rows on CPU, uploads only
  packed selected rows, and directly broadcasts to the four HC streams.
  No FP16 weight rounding, no full-vocabulary upload. Component comparison
  against existing FP32 row decode is byte-exact, including duplicates.

### Controlled experiments, including rejected configurations

Each line below is a separate experiment, not an additive speedup chain.
Artifacts are under `benchmarks/`; all finished scheduling-only comparisons
require exact prompt and continuation hashes, not just per-arm repeatability.

| Artifact | A → B timed prefill seconds | Interpretation |
|---|---|---|
| `source_dma_4096_host32_ab_v1.json` | 10.59/10.28 → 9.95/9.68 | Same32GiB pinned source, bounce → direct; avoids32.48GB memcpy but full47.61GB stream still faults heavily |
| `source_routed_4096_host32_ab_v1.json` | 10.10/9.75 → 8.74/8.62 | Skip not-yet-issued unused blobs; still39kmajorfaults, no gain over priorbest |
| `source_selective_4096_host32_ab_v1.json` | 8.37/8.31 → 8.54/8.38 | Waiting for counts before file reads did not fix the footprint; rejected as a speed improvement |
| `source_selective_mmap_4096_ab_v1.json` | 7.34/7.23 → 7.69/7.47 | No private host copy, Triton → native50slot selective; stillslower |
| `source_ring96_selective_4096_ab_v1.json` | 7.42/7.67 → 6.55/6.68 | Native50 →96slots; exact hashes, fewer batch tails |
| `source_pipeline96_vs_triton_4096_ab_v1.json` | 7.74/7.78 → 6.90/6.63 | Native96slots improves complete pipeline over Triton; expert arithmetic families differ |
| `source_host_native_4096_ab_v1.json` | 6.96/7.04 → 5.95/5.96 | Same native kernels, Python →C++host issuer; alltimedfaultszero and exacthashes |
| `source_ple_4096_ab_v1.json` | 6.11/5.98 → 3.89/3.80 | Source batched PLE; faults remain and numerical policy differs |

32GiB source preparation used43.25s outside timing and kept an8GiB reserve;
registration succeeded. It pinned unused experts as well as useful ones,
leaving ~10.5GiB available against a15.12GB unpinned full-walk tail. This caused
persistent file-tier faults. Final fastest configuration **does not allocate
that private source and does not enable direct-host mode**. Direct DMA support
is implemented/tested, but the partial-complement benchmark is not a reason to
enable it. Warmups that incur faults are retained and excluded from timed pairs;
no claim of cold-storage ~1200tok/s is made.

### Profile and validation

Expanded profiling now separately accounts for embedding, PLE, native prepare,
run and retire. Before batched PLE/embedding these unclassified operations were
~2.15s and~0.43s; the earlier stage-only diagnosis was incomplete.
`source_embedding_4096_warm_profile_v1.json`: after both full-length warmups,
**3.230s, zero major faults**,32-forward continuation24.71 forwards/s.
Stream intervals: embedding1.13ms, PLE15.88ms, dense393.04ms,
recurrentcore122.40ms, HC91.56ms, QSA568.73ms, nativeexpertrun1645.51ms.
These scopes nest and include queue/host gaps, not exclusive kernel-active time.

Actual native stats:48layers,763batches,16859uploadedexpertblobs,
**34.676GBH2D**,12931.76MB unused-weight transfer skipped,48countuploads
(98304Btotal),1312residentexpertpointers. Full top10 grouping and rank combine
are unchanged; transfer skips are zero-count experts only. C++host timing
sums (worker copy4.565s and routewait5.914s) overlap across threads and **must
not be added to wall time**. Parent wait-issued0.603s and issue0.052s are
host scopes, not GPU-onlycost. Peak sampled device-wideuse13.29GiB,
processRSS~43.86GiB, processswapzero. Different memory policies are not equated
to historical Strata's fully registered expert arrangement.

Latest combined CUDA regression (single visible5080, `MINI_LLM_BACKEND=cupy`):
`.venv/bin/python -m pytest -q tests/test_native_prefill_pipeline.py
 tests/test_native_prefill_cuda.py tests/test_native_prefill_dense.py
 tests/test_gated_delta_source_tc.py tests/test_qsa_source_prompt_integration.py
 tests/test_source_ple_prefill.py tests/test_qwen4exp_chunked_prefill.py
 tests/test_prefill_profile_instrumentation.py --maxfail=1 -rs`:
**316passed /32skipped**. CPUchunkregression:27passed/19skipped.
Native tests cover2/3-slot wraps, direct/bounce/mixedsources, routecount
readiness, zero-count exclusions, identical outputs, partial teardown,
failures and reuse. SourcePLE tests cover actual production widths,
independent source-policy arithmetic, chunk/state boundaries and EOS semantics.

Next measured target: native expert batching/remaining host issue stalls and
QSA selection/attention. Dense/TC/PLE/embedding are no longer multi-second
bottlenecks. Profile-first; do not spend more memory on an unused expert bank
or infer overall gains from summed thread timings.

Reproduce latest candidate with the prior source-stack environment below plus:

```sh
MINI_LLM_NATIVE_PREFILL_RING_MIB=256
MINI_LLM_NATIVE_PREFILL_RING_SLOTS=96
MINI_LLM_NATIVE_PREFILL_DIRECT_HOST=0
MINI_LLM_NATIVE_PREFILL_ROUTED_STREAM=1
MINI_LLM_NATIVE_PREFILL_SELECTIVE_UNPINNED=1
MINI_LLM_GDN_PREFILL=source_tc
MINI_LLM_QSA_SOURCE_SCORES=1
MINI_LLM_PLE_PREFILL=source
```

Use `--comparison source_embedding --chunk-size 4096 --sizes 4096 --cache-gib 2.5
--kv-cache-mib 512 --skip-profiles --repeats 2 --decode-forwards 8` with a new
output path. This comparison enables the native pipeline and
host issuer in both arms and toggles embedding only. Outside comparison mode,
also set `MINI_LLM_NATIVE_PREFILL_PIPELINE=1`, `MINI_LLM_NATIVE_PREFILL_HOST=native`
and `MINI_LLM_EMBED_PREFILL=source`. Defaults remain unchanged.

## Source tensor-core GatedDelta integrated — 599–606 tok/s at fresh 4K

`MINI_LLM_GDN_PREFILL=source_tc` dispatches the existing recurrent interface
to Strata's NP=3 TC prep/scan in `gated_delta_source_tc.{py,cu,cuh}`. The
pinned header is copied locally and SHA256-checked; no third-party source-tree
lookup, external engine or linked Strata library is required. Existing source
license attribution is retained. The 97808-byte split shared-memory plan is
used; FP16 hi/lo products accumulate in FP32, without lo*lo. Existing FP32
convolution and gated RMS stay in use; the source fused norm is not selected.
The adapter converts state layout `[head,key,value]` ↔ `[key,head,value]`,
retains caller arrays and expands projected Q/K through the existing head map.
It supports single-sequence FP32, key/value width128, SM80+ with sufficient
shared memory; explicit capture/metadata failures raise. All positive lengths
use TC, including short final chunks, without an arithmetic fallback.

Full-checkpoint interleaved A/B (`source_gdn_4096_cache25_ab_v1.json` in
`benchmarks/`): 4096 fresh IDs, 4096 chunk, context8192, 2.5 GiB expert cache,
512 MiB FP32 GPU KV prefix; dense/HC/router/BF16/QSA source policies enabled
in both arms and only recurrence changed. Warmup and 4K warm trials excluded:

| Timed variant | Prefill seconds | tok/s | Major faults | 16 then 8 decode forwards/s |
|---|---:|---:|---:|---:|
| Existing recurrent kernel A | 8.3373 | 491.29 | 122 | 24.37 / 25.74 |
| Source TC B | 6.8365 | 599.14 | 1812 | 24.49 / 25.81 |
| Source TC B | 6.7563 | 606.25 | 9 | 24.41 / 25.76 |
| Existing recurrent kernel A | 8.3536 | 490.33 | 1 | 24.29 / 26.00 |

This paired result is not fault-free, and throughput is not extrapolated from
standalone kernels. All trials retained frozen placement and **1966080 routed
assignments**. Each arithmetic policy repeated its prompt and continuation
hashes exactly. Cross-policy prompt hashes differ: no full-model quality or
independent cross-policy state acceptance is claimed. The target remains
about 3.4x away, not reached.

### Component validation and integrated profile

Source recurrence tests cover nonzero state/history, 1/31/32/33 and
2047/2048/2049 tokens, partitioned calls, sigmoid/SiLU, independent streams,
production 16-key/48-value-head geometry and next decode. Combined tolerance
`atol=rtol=1e-4`: standard boundary output maxabs1.073e-5, state1.342e-7;
weak-decay production case at2049 output1.0353e-4/state2.4110e-5, reaching
82.1% of the pointwise combined tolerance. Convolution history was exact.
This validates the changed chunk arithmetic in tested cases, not bit parity.

Combined CUDA regressions on only the 5080, `MINI_LLM_BACKEND=cupy`:
`.venv/bin/python -m pytest -q tests/test_gated_delta_source_tc.py
 tests/test_native_prefill_dense.py tests/test_native_prefill_pipeline.py
 tests/test_qsa_source_prompt_integration.py tests/test_qsa_sparse_batched.py
 tests/test_qwen4exp_prefill_primitives.py --maxfail=1 -rs`: **261 passed**.

`source_gdn_4096_cache25_profile_v1.json` completed: 7.862 s including22394
major faults (instrumented, not the timed-pair rate). Recurrent core stream
span **0.116 s**, vs1.628s in the preceding source-score profile; complete GDN
incl projections0.338s, dense0.356s, HC0.090s, QSA0.521s, shared/routed MoE
4.286s. Spans nest, and host waits include asynchronous device work; don't
sum them as independent costs. Host fill waits2.683s, coordinator1.345s,
96 routing readbacks,768waves,4896fill waits. Packed expert uploads34.678GB.
Following32decode forwards: **24.57 forwards/s**. Profile peak device-wide
use13.14GiB, RSS~44.95GiB, process swapzero. Different fault/cache conditions
prevent exclusive attribution of the MoE increase to recurrence changes.

Reproduce the paired result using the environment from the source-score
command below and substitute `--comparison source_gdn`, explicitly export
`MINI_LLM_QSA_SOURCE_SCORES=1`, and use a new output path. The harness toggles
`MINI_LLM_GDN_PREFILL` between `reference` and `source_tc`; for non-comparison
candidate use, set `MINI_LLM_GDN_PREFILL=source_tc` directly.

Next production work: source expert-issuer scheduling plus the measured host
residency/direct-pinned upload path. The current issuer uses a bounded bounce
ring and restreams unselected weights; it does not yet exploit a registered
host complement directly. The earlier issuer regression is retained and must
not be treated as a successful optimization or enabled by default.

## Source-derived integrated stack — 495–497 tok/s at fresh 4K, target still unmet

The earlier HC/router compile blocker is **resolved**: native infinity is
constructed using CUDA `__int_as_float(0x7f800000)`, without the unavailable
host math header. The source router returns int32; only the older Triton
expert-dispatch boundary converts IDs to int64. The native expert pipeline
keeps int32. Existing source tests plus the integrated production runs passed.

Implemented in the existing model, without a Strata engine/library dependency:

- `MINI_LLM_PREFILL_DENSE=source`: source GGUF unpack + bounded reusable
  FP16 scratch and cuBLAS handle via `_project`.
- `MINI_LLM_PREFILL_HC_ROUTER=source`: source HC norm/read/mix and BF16
  GEMMs, and source warp-per-token 512-expert normalized top-10. Requires
  source dense. Decoder HC/router objects remain unchanged.
- `MINI_LLM_PREFILL_BF16_BATCH=1`: batch stored BF16 coefficient/indexer
  callback projections; cache only their packed bytes for the prefill call.
  No stale activation cache; successive inputs are projected independently.
- `MINI_LLM_QSA_PROMPT_ATTN=source`: source INT8 KV append and paged
  prompt-attention MMA, including FP16 gate rounding. Covers all-cell prefix
  and sparse tail, without per-query FP32 selected-K/V gathers. Source sparse
  attention operates per selection slab (up to 128 queries), not the old
  gather-sized batches. FP32 host K/V remains authoritative for current decode.
- `MINI_LLM_QSA_SOURCE_SCORES=1`: source 3xTF32 block score kernel on the
  same slabs; existing configured tie policy and selector are retained. Uses
  the existing FP32 pooled/dead keys, not source FP16 raw-key pooling.

These are explicit prompt arithmetic policies; defaults remain unchanged.
The QSA source policy currently requires 24/2 heads, width 256, 4-cell blocks,
2048 top-k, scale 1/16 and host state. Sparse FP32 snapshots are capped at
64 MiB (16384 cells). It rejects unsupported geometry/resources rather than
silently changing arithmetic. Long-context and sampled-quality acceptance
are still pending; this is not complete Strata arithmetic/state equivalence.

### Completed full-model A/Bs on the RTX 5080

Identical 4096 prompt IDs, context 8192, one 4096-token chunk, 512 MiB GPU KV
prefix; frozen placement within each run. Two timed trials per arm, A/B/B/A,
following warmup. Each row is a **separate experiment**, not additive gains:

| Change | Expert cache | Reference seconds | Candidate seconds | Artifact in `benchmarks/` |
|---|---:|---:|---:|---|
| Source HC/router, source dense in both | 3 GiB | 23.462 / 23.317 | 18.799 / 18.688 | `source_hc_router_4096_ab_v2.json` |
| Source QSA attention, source HC/router+dense in both | 3 GiB | 18.696 / 17.798 | 11.674 / 11.900 | `source_qsa_4096_ab_v1.json` |
| Batched BF16 callbacks, above stack in both | 3 GiB | 11.480 / 11.732 | 11.486 / 11.269 | `source_bf16_4096_ab_v1.json` |
| Source score kernel, above stack in both | 2.5 GiB | 10.282 / 10.367 | **8.235 / 8.271** | `source_scores_4096_cache25_ab_v1.json` |

Latest paired rate: **398.37 / 395.09 → 497.41 / 495.22 tok/s**.
All four latest timed trials had **zero major faults and unchanged placement**.
Each executed **1966080 routed assignments = 4096*48*10**, 48 source router
chunks, 97 HC reads (including final collapse), 348 packed products, 108 BF16
products, 204 source attention calls, and 192 source score calls covering
24540 sparse query rows in the candidate. Packed expert H2D was 34.707 GB.
No tail expert was skipped. Latest candidate fixed-token continuation: first
16 forwards **24.39 / 24.28 forwards/s**, next eight **25.66 / 26.07**.
This does not establish natural sampled quality or short-context 40/s parity.
Within each policy, prompt and both continuation-window logit hashes repeated
exactly; cross-policy prompt hashes differ. Benchmark reports explicitly keep
`numerical_parity_established=false` for cross-policy comparisons.

Earlier integration failures are retained: HC/router v1 stopped at the
int32/int64 API mismatch, and source-scores at 3 GiB stopped repeat admission
(~75 MiB less free than the plan required). No valid pair is attributed to
those failures. Latest comparison lowered **both arms** to 2.5 GiB rather
than bypass the memory guard. Earlier pairs had page faults and are labeled
fault-affected, not all warmed zero-fault results.

### Validation and next measured work

Latest combined CUDA command (only 5080 visible, `MINI_LLM_BACKEND=cupy`):
`.venv/bin/python -m pytest -q tests/test_native_prefill_dense.py
 tests/test_native_prefill_pipeline.py tests/test_qsa_source_prompt_integration.py
 tests/test_qsa_sparse_batched.py tests/test_qwen4exp_prefill_primitives.py
 tests/test_qwen4exp_chunked_prefill.py --maxfail=1 -rs`:
**255 passed / 32 skipped**. Coverage includes HC oracle bytes, router ties,
source unpack/GEMM, repeated BF16 callback projection, source attention and
score oracles, causal selections, committed QSA state and next decode for
identical hidden inputs. It is not a full-model cross-policy state oracle.

`source_scores_4096_cache25_profile_v1.json` completed in **8.473 s** with
1755 major faults; its 32-forward continuation was **24.71 forwards/s**.
Stream intervals: dense projections **0.367 s**, HC **0.091 s**, QSA
**0.510 s**, recurrent core **1.628 s**, routed/shared MoE **3.444 s**.
These are nested/stream intervals, not additive kernel-active time. There
remain 96 route readbacks, 768 waves and 4896 fill waits in the Triton expert
path. The next source components to reproduce are the TC GatedDelta chunk
scan and the fully fed native expert issuer/host-residency arrangement; the
previous bounded-mmap issuer experiment was slower and is not enabled.
Profile sampled device-wide use **13.01 GiB**, process RSS ~45.20 GiB,
process swap zero. The finite prefix cache and host placement differ from
historical Strata. The ~2052 tok/s target remains approximately **4.1x away**.

Reproduce latest paired experiment with the existing profile harness:

```sh
env PYTHONPATH=. MINI_LLM_BACKEND=cupy \
 CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
 MINI_LLM_NATIVE_PREFILL_PIPELINE=0 MINI_LLM_PREFILL_DENSE=source \
 MINI_LLM_PREFILL_HC_ROUTER=source MINI_LLM_PREFILL_BF16_BATCH=1 \
 MINI_LLM_QSA_PROMPT_ATTN=source MINI_LLM_QSA_WIDE_SELECT=1 \
 MINI_LLM_QSA_SPARSE_PREFILL=batched MINI_LLM_QSA_SPARSE_DECODE=batched \
 MINI_LLM_TRITON_ARITHMETIC=native_int8 MINI_LLM_TRITON_INT8_FUSED_GU=1 \
 MINI_LLM_Q8_ROW_TILE=4 .venv/bin/python scripts/profile_qwen4exp_prefill.py \
 --output benchmarks/NEW_SOURCE_SCORE_PAIR.json --sizes 4096 --chunk-size 4096 \
 --comparison source_scores --cache-gib 2.5 --kv-cache-mib 512 \
 --skip-profiles --repeats 2 --decode-forwards 8 --max-seconds 420
```

The harness switches only the source scorer between arms; set
`MINI_LLM_QSA_SOURCE_SCORES=1` explicitly when running the complete candidate
outside this comparison. Source files retain the applicable license notices.

## Historical source integration — dense measured; HC/router blocker later resolved

User clarified that copying/adapting Strata source is permitted; linking or
serving via the Strata runtime is not. Source dense unpack now has bounded
reusable scratch and a private reusable cuBLAS handle, connected to the
existing `_project` via `MINI_LLM_PREFILL_DENSE=source`. Defaults unchanged.
Before the subsequent router edit, CUDA validation passed **53 tests / 32
skips** across dense/pipeline/chunked suites, then **39 tests** across the two
native suites. No full-state parity or sampled-quality equivalence is claimed
for the changed prompt precision.

Real 4096-token paired benchmark, same checkpoint / frozen placement, 3 GiB
expert cache, 512 MiB GPU KV prefix, 4096 chunks, source expert pipeline off:
`benchmarks/source_dense_4096_pipeline_ab_v1.json` completed. Reference timed
prefill **34.819 / 34.808 s** (117.64 / 117.67 tok/s), source dense
**24.017 / 23.652 s** (170.55 / 173.18 tok/s). Both policies repeated their
prompt/continuation hashes internally; cross-policy prompt hashes differ as
expected for changed operands/reductions, and numerical parity is NOT
established. Timed major faults: reference **6233 / 2672**, candidate
**6610 / 1338**. This is fault-affected full-model evidence, not a zero-fault
warmed gain. Candidate source-dense counter: **348 products** per prompt;
HC, router and remaining callback projections were still the old path.

`benchmarks/source_pipeline_4096_ab_v1.json` failed second-state admission:
the persistent issuer's device payload was not credited in model residency.
One localized accounting correction now sums owned device ring and group
scratch/slot/src/activation/hidden/down buffers (excluding aliases and pinned
host memory) in `memory_plan`. Retry
`benchmarks/source_pipeline_4096_ab_v2.json` completed, **no measured gain**:
source dense + old experts **22.420 / 22.578 s**, + native issuer
**24.950 / 24.358 s**. Timed major faults **250 / 1657** versus
**46118 / 36000**. Do not enable issuer by default from this result.
It streams unrouted weights too and has no full pinned complement here.

### Historical blocker — resolved by the source-stack work above

HC BF16 GEMMs were connected to the persistent handle and the source
warp-per-token `route_kernel<16>` copied into `native_prefill_dense.cu`,
with `MINI_LLM_PREFILL_HC_ROUTER=source` as a separate opt-in. These newer
changes are **NOT validated or benchmarked**. The CUDA test command
`MINI_LLM_BACKEND=cupy .venv/bin/python -m pytest -q
 tests/test_native_prefill_dense.py tests/test_native_prefill_pipeline.py
 --maxfail=1 -rs` (single visible 5080) first failed NVRTC with `INFINITY`
undefined. The single correction, adding `<math.h>`, failed on retest:
**cannot open source file "math.h"**. Stopped per user correction limit.
The module compiles all entry points together, so **current source dense is
also blocked**, not just router. Default inference does not enable this module.
Earlier measured artifacts are historical verified states, not validation of
the current source module. The next exact correction to investigate is use
NVRTC-supported infinity construction in the copied route kernel without the
unresolvable host math header, then rerun this same test before any model run.
No further corrective source edit was made in this turn.

## Real packed dense replay: isolated gate met; concurrent gate missed

`mini_llm/ops/packed_prefill_gemm.py` reuses the independent local GGUF lane
unpackers, a stream-owned FP16 weight scratch and a private cuBLAS handle.
FP16/BF16 prompt operands and FP32 output are explicit; no serving, prefill
policy, or decode dispatch has been wired to this component. The replay in
`scripts/probe_packed_prefill_gemm.py` uploads 3,631,488,000 checkpoint bytes
once, then times 734 projections at 4096 rows using synthetic activations and
real packed weights. Setup is excluded. Eight CUDA unit tests passed on the
5080 (`MINI_LLM_BACKEND=cupy .venv/bin/python -m pytest -q
 tests/test_packed_prefill_gemm.py --maxfail=1`, single visible GPU).
Each replay verified 600 sampled FP16 unpacked rows exactly against the CPU
oracle. This is not a full-model state or route test.

| RTX 5080 replay, five samples | Activation casts | Median wall | 450 ms dense gate |
|---|---:|---:|---|
| `benchmarks/packed_prefill_gemm_4k_v1.json` | 734 | 478.80 ms | Missed |
| `benchmarks/packed_prefill_gemm_4k_v2.json` | 481 | 442.47 ms | Met in isolation |
| `benchmarks/packed_prefill_gemm_4k_dma_v2.json` | 481 | 530.85 ms | Missed with sustained DMA |

Sharing an activation image is scoped to a single layer, graph input, and
operand precision, never the identity of a scratch pointer across layers.
The concurrent test used a separate copy issuer, 96 pre-pinned slots (243.75
MiB each for the host and device rings), and 17.19 GB per sample. CUDA events
showed a median 530.75 ms of overlapping stream intervals, not a measure
of instruction-active concurrency. The earlier DMA v1 artifact is retained
but overlapped only ~75 ms because it pre-enqueued the entire copy walk.
The sustained-DMA result is 80.85 ms above budget and does not identify how
much of the slowdown is in GEMM versus unpack/cast versus submission.
### GEMM-only control and concurrent rebenchmark

`probe_packed_prefill_gemm.py --preexpanded --resident-mib 8192` stages each
real weight once, verifies sampled decoded rows, and prepares both operand
images outside timing. It calls the same cuBLAS mode and uses the same 734
projection order, FP32 output scratch and threaded copy replay. It uses
7.33 GB of expanded weights versus 3.63 GB of packed weights, so it is a
diagnostic, not a deployment policy. Add `--dma-gib 16` for 17.19 GB of
already-pinned traffic. These are separate process runs, five samples each.

| Artifact in `benchmarks/` | Without DMA | With DMA |
|---|---:|---:|
| `packed_prefill_gemm_4k_preexpanded_v1.json` / `packed_prefill_gemm_4k_preexpanded_dma_v1.json` | 368.80 ms | 464.46 ms |
| `packed_prefill_gemm_4k_control_v3.json` / `packed_prefill_gemm_4k_control_dma_v3.json` | 445.18 ms | 568.53 ms |

The GEMM-only replay exceeded the concurrent 450 ms budget even without
unpack or casts in the timer. Its median copy interval was 619.7 ms with
464.4 ms of stream overlap. The packed concurrent samples ranged from
441.4 to 689.5 ms, so differences between medians are not a precise cost
breakdown. The data rule out attributing all of the slowdown to unpack or
cast kernels; they do not isolate GPU memory contention from submission.
Next experiment: preserve the total copy payload and measure bounded,
phase-aware copy issuance (dense bursts vs attention/recurrent/expert
work) by combined wall time and delivered bytes, not by dense time alone.
No production integration or speedup is claimed. ew

## 5080 kernel plan and feasibility measurements (no runtime change)

[Launch geometry, stream dependencies, memory ownership and acceptance tests](RTX5080_KERNEL_EXECUTION_PLAN.md)
for each production step. Two isolated CUDA probes: resident dense GEMMs at
checkpoint shapes (301.62 ms weighted at 4K, **without unpack**) and pinned
expert-sized H2D (27.69–27.97 GB/s, **without compute or file access**).
The retained Strata log confirms fused INT8 prompt experts and an 8192-token /
96-slot auto plan. Our 3 GiB full-nonresident walk would upload 47.071 GB, not
the 34.243 GB of the current selective walk. Next gate: packed dense replay,
including conversion, unpack, memory limits and concurrent DMA. Neither probe
changes the full-model throughput result below.

## Native INT8 gate/up fusion and wider QSA selection (opt-in)

The existing Triton `native_int8` expert policy can activate
`MINI_LLM_TRITON_INT8_FUSED_GU=1`: gate/up products, FP32 SwiGLU and per-32
hidden quantization stay in the fused kernel. The down projection and rank-order
combine are unchanged. `MINI_LLM_QSA_WIDE_SELECT=1` groups independent heaps
when sparse prefill is `batched`, retaining the original score-call shapes,
causal tie policy and bounded KV-gather tiles. No defaults changed.

Full-checkpoint RTX 5080 results: exact same 4096 prompt IDs, context 8192,
512 MiB GPU KV cache and frozen expert placement within each paired comparison.
Two timed trials per arm in A/B/B/A order, after both warmups. All timed trials
had zero major faults. The rows are **separate** experiments, not a continuous
baseline-to-candidate speedup:

| Change | GPU expert cache | Baseline tok/s | Candidate tok/s | Paired artifact |
|---|---:|---:|---:|---|
| Fuse INT8 gate/up and hidden quantization, 2048 chunks | 3.5 GiB | 101.32 / 101.46 | 103.64 / 103.29 | `benchmarks/native_int8_gateup_4096_ab.json` |
| Wider QSA selection, fused INT8, 2048 chunks | 3.5 GiB | 111.43 / 111.16 | 131.27 / 131.06 | `benchmarks/native_int8_wide_select_4096_ab.json` |
| 2048 → 4096 chunk, both optimizations on | 3.0 GiB | 142.23 / 142.17 | 147.11 / 147.21 | `benchmarks/native_int8_wide_select_chunks_4096_cache3_ab.json` |

Prompt logits and the end logits of both fixed decode windows (16 + 3 forwards)
matched byte-for-byte within each A/B. This is not an independent arithmetic
oracle or full-model state-dump comparison. The QSA boundary regression
separately checks exact QSA state and next-decode output at 256 and 4096 tokens
with wide selection enabled. CUDA regression: `MINI_LLM_BACKEND=cupy
.venv/bin/python -m pytest -q tests/test_qsa_sparse_batched.py
 tests/test_triton_native_prefill.py tests/test_triton_prefill_residency.py`
with only the RTX 5080 visible: **182 passed**.

Fused gate/up executed for 1536 waves at 2048 chunks; wide selection reduced
heap batches from 8184 to 204 without changing 8184 attention batches. At
3.0 GiB, one 4096 chunk halved layer/wave visits and reduced packed H2D from
59.315 to 34.243 GB (42.3%) but lowered wall time only from ~28.80 to ~27.83 s.
Candidate continuation ran ~24.2–24.3 forwards/s in the 16-forward window and
~25.9–26.4 in the very short second window, not a short-context 40/s result.
The earlier 3.5 GiB 4096-chunk attempt is retained as
`benchmarks/native_int8_wide_select_chunks_4096_ab.json`: warmup completed,
then the guard rejected a second state before allocation (required 5193931776
bytes, free 5182586880). No paired 3.5 GiB result, no guard bypass.

The separate `benchmarks/native_int8_wide_select_chunk4096_profile.json`
completed in 29.05 s with all 48 Triton expert layers active. The profiling
sample reached 13.00 GiB device-wide use and ~45.18 GiB process RSS, mostly
file-backed; not a 25 GiB host qualification. Overlapping copy-stream spans
were 1.29 s (~26.52 GB/s). QSA and dense projection inclusive spans were 9.85
and 9.45 s respectively; these nest in model stages and must not be summed
with host waits. The heap span fell to 0.20 s; Q6_K decoded row-dot alone had
4.42 s of stream spans. This points to benchmarking an explicit batched
Q6_K tensor-core policy with `native_prefill_dense` on production dimensions,
including its precision and workspace costs, before enabling any model path.
More heap tuning or transfer reductions alone do not close the remaining gap.

**Strata target remains unmet.** 147 tok/s is about 14× below the historical
2052 tok/s reference, which is not configuration-equivalent.

## 2026-11-27 — Strata execution-contract audit (documentation only)

[Scheduling, memory and comparison contract](STRATA_EXECUTION_CONTRACT.md)
records bounded inspection of pinned Strata prefill/decode source, with
[current source-hash and citation evidence](STRATA_EXECUTION_EVIDENCE.json).
It separates historical 0243 fast prefill (43.12 GiB pinned storage, tail skip
and suffix drafting enabled in capture) from controlled 0310 full-routing
short-context decode. Historical per-layer prefill dispatch remains unverified.
No model, runtime dependency, arithmetic default or inference source changed.
Current resident reuse is preserved, not reimplemented. Next experiment:
measure the existing native-INT8 policy and largest safely bounded chunk,
then attribute transfer-feed gaps before extending native scheduling.
Validation for this audit is source/snapshot hash and citation/link integrity,
not a numerical or performance test; no new throughput is claimed.

## Current status: measured Q6_K prefill optimization validated (opt-in)

The follow-up user directive authorized continuing after failures. The traceback
confirmed Triton 3.8 `CompiledKernel` directly indexes `grid[2]`, unlike the JIT
launcher that previously normalized shorter grids. `_launch()` now pads missing
grid dimensions with ones before warmup/launch, retaining the explicit CuPy
caller stream and unchanged arithmetic/compiler options.

Latest verification: **251 CUDA tests passed, 21 skipped**; CPU accounting/state
suite **35 passed, 19 skipped**. Full-checkpoint Q8 row-policy comparison over
1024 prompt tokens in four 256-token chunks plus three fixed decode tokens
passed with maximum absolute error **0.0** across compared floating arrays and
exact route IDs. Controlled alternating 1K A/B now demonstrates a measured
improvement; details and limitations follow. The previous expanded native suite
had one unrelated source-hash-count assertion failure (9 expected versus 13
entries); it was left untouched and is not claimed fixed. Historical failures
below are execution history, not current FP16 failures.

No new inference engine, decoder migration, Strata dependency, expert skipping,
or arithmetic-policy substitution was introduced. Existing native-engine/server
user modifications were left untouched.

## Latest campaign: complete prefill profiling and controlled optimization

### Measurement implementation and artifacts

`scripts/profile_qwen4exp_prefill.py` uses the existing Python model, existing
production options and warmup, then freezes the cache. It writes exact token
IDs, token hashes, environment, source hashes (in newer reports), full cache
keys/bytes/pointers before prefill, after prefill and after decode windows,
execution deltas, per-expert source/transfer counts, `/proc` resource samples
and CUDA events. Scoped wrappers are removed before decode. No C++ decoder,
new inference backend, global Triton driver replacement, page-cache dropping,
expert skipping or cache eviction was introduced.

Artifacts retained under `benchmarks/`:

- `prefill_profile_20261126_initial_v2.json`: initial 128/1023/4096 full-model
  profiles with host-wall, expert-kernel and copy-stream events.
- `prefill_profile_20261126_stages.json`: baseline dense/HC, GDN, QSA and router
  compute-stream stage events for 128/1023.
- `prefill_profile_20261126_q8_ab.json`: first four-row experiment, no meaningful
  whole-prefill win; not promoted.
- `prefill_profile_20261126_q8_detail.json`: per-projection format attribution.
- `prefill_profile_20261126_workers_ab.json`: existing worker-reuse option A/B;
  inconsistent benefit, not promoted.
- `prefill_profile_20261126_q6_decoded_ab.json`: first successful Q6 code-image
  alternating A/B.
- `prefill_profile_20261126_q6_final.json`: candidate 128/1023/4096 profiles,
  including actual dense kernel names and QSA eligibility/fallback counts.
- `prefill_profile_20261126_q6_bounded_ab.json`: final-source controlled A/B
  after adding the 64 MiB scratch guard; contains source hashes.
- `prefill_profile_20261126_q6_state_bounded.json` and sibling `_arrays/`:
  final-source full-state validation. Earlier `q6_state.json` is also retained.

These use a deterministic repeated numerical-validation text prompt, not the
previous saved coding HTTP payload. Therefore the earlier 8.05-second result
is historical context, not the matched baseline for this campaign.

### Actual execution path verified

| Actual prompt tokens | Triton requested / attempted / executed | Dequant launches | Gate/up launches | Down launches | Combine launches | Expert policy fallback |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 48 / 48 / 48 | 2304 | 768 | 768 | 768 | 0 |
| 1023 | 48 / 48 / 48 | 2304 | 768 | 768 | 768 | 0 |
| 4096, chunk 1024 | 192 / 192 / 192 | 9216 | 3072 | 3072 | 3072 | 0 |

`grouped`, `stream` and retained singleton expert dispatch were not entered.
The native prefill pipeline flag was explicitly off. Triton materialized FP16
expert arithmetic and complete top-10 routing were retained. The candidate
profiles also recorded 128 Q6 unpack + 128 Q6 decoded-linear launches at 128
and 1023 tokens, proving the new dense path actually ran.

QSA: all 12 all-cell chunks executed for 128/1023. At 4096 tokens, 36 all-cell
calls executed; 24 sparse calls declined because
`MINI_LLM_QSA_SPARSE_PREFILL=0`, causing 24 sequential attention calls covering
**24,540 query/layer rows**. This is QSA fallback, not expert-policy fallback.

### Complete latency attribution

Baseline 1023 profile: 7.915 s wall. Inclusive compute-stream spans were
3.062 s dense projections, 0.722 s HC, 2.627 s GDN (including its projections;
only 0.474 s in the chunk recurrence core), 1.250 s QSA, and 2.683 s `_moe`
(including routing/shared/expert work). Dense projections are nested within the
GDN/QSA/MoE spans and MUST NOT be added again. This identified Q6_K projections
as the largest dense-format cost, rather than assuming Python or recurrence
itself was the bottleneck.

Candidate profile, same chunk size and arithmetic:

| Scope, seconds | 128 | 1023 | 4096 |
|---|---:|---:|---:|
| Complete prefill wall | 1.586 | 6.595 | 111.718 |
| HC compute-stream span | 0.077 | 0.597 | 2.391 |
| GDN incl. projections, compute-stream span | 0.245 | 1.941 | 7.771 |
| QSA incl. projections/commit, compute-stream span | 0.070 | 0.964 | 88.447 |
| MoE incl. router/shared/experts, compute-stream span | 1.116 | 2.479 | 10.636 |
| Wall minus these top-level spans | 0.078 | 0.614 | 2.473 |
| Dense projection spans, NESTED diagnostic | 0.286 | 2.223 | 8.005 |
| GDN recurrence core, NESTED diagnostic | 0.050 | 0.407 | 1.627 |
| Router span, NESTED diagnostic | 0.053 | 0.398 | 1.938 |
| Expert dequant + GU + down + combine event spans | 0.345 | 0.596 | 2.190 |
| H2D copy-stream spans, OVERLAPPING | 0.606 | 1.053 | 3.877 |
| Weight-ready + D2D exposed gap, NESTED | 0.188 | 0.289 | 1.509 |

CUDA events are ordered on their respective streams without per-kernel forced
synchronization. They measure stream intervals, including CPU issue gaps, not
CUPTI instruction-active time. The top-level model scopes are disjoint on the
compute stream. Copy-stream time overlaps those scopes and is not added to
latency. The residual includes embedding, PLE, final head, host work and
unclassified gaps; it is not claimed to be all GPU computation.

The separate exclusive HOST-WALL partition (seconds) is:

| Exclusive host category | 128 | 1023 | 4096 |
|---|---:|---:|---:|
| Dense projections + HC issue | 0.027 | 0.107 | 0.209 |
| GDN issue, excluding projections | 0.006 | 0.007 | 0.027 |
| QSA excluding child projection issue | 0.080 | 1.048 | 88.900 |
| Router | 0.047 | 0.370 | 1.730 |
| Expert source resolution + coordinator remainder | 0.489 | 0.689 | 2.937 |
| Expert kernel issue | 0.106 | 0.118 | 0.499 |
| H2D issue | 0.058 | 0.076 | 0.316 |
| Future waits + pool shutdown | 0.365 | 0.929 | 3.866 |
| Route D2H blocked wall | 0.295 | 2.503 | 10.206 |
| Other/shared issue + workspace + unclassified | 0.112 | 0.748 | 3.029 |

Rounding applies. Route readback waits on preceding asynchronous dense, HC and
recurrent work; its blocked duration is NOT pure router computation or PCIe
route-byte cost. Likewise, the expert coordinator remainder includes final
fences, grouping, metadata and D2D issue. Future wait time and event gaps are
reported as nested attribution, not added again to total latency.

### Expert-memory traffic and memory pressure

Candidate profile:

| Metric | 128 | 1023 | 4096, four chunks |
|---|---:|---:|---:|
| Packed expert H2D bytes | 15,587,942,400 | 27,717,017,600 | 101,192,345,600 |
| Resident expert/chunk hits | 1149 | 1409 | 4858 |
| Nonresident expert/chunk misses | 7589 | 13477 | 49087 |
| Unique nonresident (layer, expert) keys | 7589 | 13477 | 16413 |
| Resident routed assignments | 11324 | 70967 | 257101 |
| Maximum matrix transfers per missing layer/chunk expert | 1 | 1 | 1 |
| Payload / copy-stream event span, decimal GB/s | 25.72 | 26.33 | 26.10 |
| Major faults over complete prefill | 0 | 0 | 4177 |
| Minimum MemAvailable, KiB | 53993124 | 53940896 | 53617364 |
| Maximum process anonymous RSS, KiB | 1115372 | 1146184 | 1429536 |
| Maximum process VmSwap, KiB | 0 | 0 | 0 |

Every missing expert transfers each of its three matrices exactly once within
its layer/chunk. The raw reports enumerate every key and matrix count. Across
the four 4K chunks, 3276 keys transfer once, 2047 twice, 2643 three times and
8447 four times. These are intentional revisits across chunks, not duplicate
per-token transfers inside a chunk. The distinct prompt explains different
expert byte totals from the earlier 33.088 GB coding-prompt run.

The 1023 copy-event throughput is about 26 GB/s, while payload / whole-prefill
wall is only about 4.20 GB/s: PCIe is not continuously fed. The corresponding
0.914 s future wait and 0.289 s exposed weight-ready/D2D gap overlap with other
work. First-campaign 1023 had 2326 major faults; warmed final A/B had zero for
both policies. Faults are process-wide, not attributed exclusively to experts.
The final 4K profile observed whole-host pswpin +6536 and pswpout +1258 pages;
these include other processes and do not prove this model swapped. Its own
VmSwap stayed zero. Available RAM remained above about 51 GiB. RSS includes
tens of GiB of file-backed pages, so these workstation results do not qualify
a 25 GiB host-memory limit.

### Implemented correction and arithmetic invariant

`mini_llm/ops/mixed_q8_gpu.py` now provides an opt-in multirow projection path:

- A Q6_K projection unpacks signed codes ONCE into a temporary INT8 code image
  (stored as packed `int32` words), one byte per weight.
- Original packed per-block scales remain canonical. Each activation row uses
  the exact existing integer dots, FP32 multiplication/addition boundaries,
  per-lane part sequence and XOR warp reduction. This is NOT FP16/BF16 GEMM.
- The code-image workspace is bounded to **64 MiB** per projection; larger
  matrices retain the existing non-image path. It is not a persistent dense
  model/cache copy. Singleton decoding never enters this path.
- Other eligible formats use the exact four-row kernel developed in the first
  experiment; its standalone full-prefill effect was negligible. The Q6 code
  image is the measured material improvement.
- Enable with existing environment-based configuration:
  **`MINI_LLM_Q8_ROW_TILE=4`** together with the already-used
  `MINI_LLM_LINEAR_GPU_Q8=1`. Default remains `1` pending broader workstation
  and long-context qualification. Existing serving arguments are unchanged.

Component CUDA event timing, D=2560/N=5120/T=1023, Q6_K packed projection:
legacy 11.289–11.369 ms versus decoded-image 8.716–8.722 ms, including code-image
construction. These component timings alone are not the acceptance evidence;
the controlled full-model result below is.

### Controlled full-model before/after

Final artifact: `prefill_profile_20261126_q6_bounded_ab.json`.
One checkpoint/model instance, RTX 5080, context 8192, chunk 1024, 19 CPU
workers, frozen 3.5 GiB cache, identical saved prompt/forced-continuation IDs,
Triton FP16 experts, no skipping, no sparse-QSA change. Warm both policies and
touch each prompt's selected file pages before recording. Measure orders
AB / BA / AB, three repetitions per policy per size. No profiler wrappers
inside these measured trials. Source hashes and full placement are saved.

| Prompt | Baseline prefill seconds (3) | Candidate seconds (3) | Median baseline → candidate | Median tok/s |
|---:|---|---|---|---|
| 128 | 1.587534, 1.574835, 1.572211 | 1.535464, 1.544081, 1.539644 | 1.574835 → 1.539644 | 81.28 → 83.14 |
| 1023 | 6.833057, 6.827373, 6.802154 | 6.447372, 6.474218, 6.448514 | 6.827373 → 6.448514 | 149.84 → 158.64 |

**1K median prefill latency decreased 5.55%** in this matched experiment.
All twelve measured trials had zero major faults and identical prefill-logit
and fixed-continuation hashes within each prompt size. Placement was unchanged
in every trial. Min available RAM remained about 51 GiB; clocks were not locked,
so these are alternating repeated observations, not a universal hardware claim.
An earlier independent successful pair set showed 6.799 → 6.450 s medians.

Do NOT attribute the entire historical 8.05 → 6.45 s difference to this patch:
prompt tokens, page residency and warmup differ. The profiled 4K observation
121.85 → 111.72 s is also not a controlled speedup claim; no repeated warmed
4K A/B was performed. QSA still dominates that request.

### Decoder preservation and historical ~40/s comparison

Cache before prefill, after prefill and after BOTH decode windows contained the
same **1836 expert keys**, pointers and **3,757,107,200 retained bytes**; admission,
promotion and eviction fingerprints remained unchanged. New projection code
explicitly retains the singleton kernel for one-row decode.

| Context after prompt | Baseline warmed decode median | Candidate warmed decode median |
|---:|---:|---:|
| 128 | 38.385 forwards/s | 38.688 forwards/s |
| 1023 | 36.038 forwards/s | 36.071 forwards/s |

Each trial reports an initial 16-forward window and a subsequent 32-forward
window. The first ever request in a process can be much slower due to graph/
module initialization; warmed repeated 128-token trials are near 38.7/s rather
than the earlier 11.51/s. At 4096 the candidate measured 15.64/s in the second
window; larger-context QSA remains expensive even with unchanged cache.

These use fixed `decode_one` tokens, complete forwards/logits and synchronization,
not a sampled/text-rendered serving loop. The historical **41.438964 / 39.940459**
forwards/s pair in `docs/qwen4exp/0310_0317_results_v2.json` used a 77-token
starting prompt, **7 GiB / 3673 expert slots**, a 75-prompt/128-output-token
warmup and 358-forward forced continuations. Its code also sampled and rendered
text. Therefore it is not a matched 3.5 GiB/1023-context baseline. Hardware is
still the RTX 5080; controlled current A/B gives no material decode regression
and shows no cache displacement by prefill, but does not reproduce that exact
historical experiment.

### Validation and reproduction

- `tests/test_q8_prefill_rows.py`: bitwise baseline/candidate checks for ten
  packed formats and rows 1/3/4/5/17/1023, tails, non-default streams, singleton
  kernel selection and bounded production-size scratch reuse.
- `tests/test_prefill_profile_instrumentation.py`: exclusive nested wall
  accounting, cleanup on exceptions and Linux resource sampling.
- GPU command: Q8 row tests, Q8 primitives, mixed/K Q8 tests, Triton residency,
  worker/native expert tests and Qwen prefill/QSA primitives: **251 passed,
  21 skipped (4.65 s)**. No claim that skipped cases passed.
- CPU instrumentation/chunked-state/policy/lifetime suite: **35 passed,
  19 skipped (0.73 s)**.
- Full checkpoint, final bounded source: `--compare-q8-rows --prompt-length 1024
  --chunk-sizes 256 --context 4096 --cache-gib 3.5`, artifact above:
  **passed**, max floating error 0.0, exact IDs, all recurrent/QSA/PLE states,
  positions and three subsequent decode tokens. No complete 4K state-oracle
  comparison or extended-context acceptance is claimed.

```sh
MINI_LLM_BACKEND=cupy \
CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
.venv/bin/python scripts/profile_qwen4exp_prefill.py \
  --sizes 128,1023 --skip-profiles --comparison q8_rows --repeats 3 \
  --decode-forwards 32 --output benchmarks/NEW_q6_ab.json --max-seconds 600
```

For diagnostic profiles use `--profiles-only --profile-variant 1
--sizes 128,1023,4096` and a new output path. For the rejected existing-worker
experiment use `--comparison workers`; do not promote that setting from the
noisy historical measurements. Existing decoded-image tests and validation are
retained rather than replacing prefill or the decoder.

### Remaining largest bottlenecks / next action

1. 4K QSA fallback is dominant (~89 s); qualify the existing sparse-QSA path
   against the identical policy/state oracle at 2048/2051/2052/2053 and beyond
   before enabling it or changing arithmetic. Do not silently substitute GEMM.
2. Dense projections and HC still take substantial 1K stream time; Q6 code
   images reduce only one part. No new tensor-core arithmetic policy was enabled.
3. Four 1K chunks transfer 101.19 GB in aggregate. Measure a larger existing
   chunk size after QSA qualification; do not infer that larger is always better.
4. Broader dual-GPU/workstation, 25 GiB host and long-context qualification,
   sampled-serving decode comparisons and randomized longer A/B remain pending.

## Hardware and resources actually observed (initial inspection)

- GPU 0: RTX 5080, compute capability 12.0, 16,303 MiB reported by nvidia-smi.
- GPU 1: RTX 5070 Ti, compute capability 12.0, 16,303 MiB.
- GPU 0 UUID: `GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d`.
- GPU 1 UUID: `GPU-e961516f-d77d-813c-98e9-2f5403f71631`.
- Host: 62 GiB RAM, 8 GiB swap; about 1.2 GiB swap occupied at inspection.
- Driver 580.178.04, CUDA driver capability 13.0, CuPy 14.2.0, Triton 3.8.0.
- Both GGUF shards available at the existing server default path, approximately
  52 + 27 GiB. The complete packed model does not fit in host RAM. Loading
  remained file-backed; no whole-model FP32 expansion or pinning was added.

These are workstation observations, not evidence of operation within 25 GiB RAM.

## Inspected execution behavior

- `mini_llm/external/qwen4exp_prefill.py` already implements chunk-major,
  layer-wise traversal, batched projections, HC, recurrence, QSA and direct
  existing-state updates. It was not replaced or edited.
- `mini_llm/ops/prefill_experts.py`: `grouped` and `stream` already group token
  rows per expert and reuse resident packed weights. `grouped` sends misses to
  CPU; `stream` stages misses on GPU under its explicit Q8 arithmetic policy.
- `mini_llm/ops/triton_prefill_experts.py` previously sourced every active expert
  from host, ignoring frozen decoder residency. Its full-slot uploads also
  transferred unused staging bytes and empty waves. This is the P0 change scope.
- Triton already batches rows by expert and uses wave/tile GEMMs. Default FP16
  activation/weight arithmetic with FP32 dot accumulation is distinct from
  `native_int8` and decoder CPU/GPU Q8 arithmetic. Those labels remain distinct.
- The optional native prefill pipeline already snapshots/protects resident
  pointers and streams the complement. It requires actual chunks >=3072 and
  frozen admission; it is not a replacement for general Python prefill.
- `_moe` retains singleton router projection calls when capturable logits are
  unavailable, to preserve GEMV rounding and selected IDs. No unvalidated GEMM
  replacement was made.
- QSA all-cell chunk eligibility depends on active history ending <=2051 cells,
  not configured maximum context. Sparse chunks require host history,
  `MINI_LLM_QSA_SPARSE_PREFILL=1`, and starting history >=2051. Otherwise the
  retained sequential path runs. Sparse scoring/selection still includes
  per-query work and host transfers. No QSA optimization was attempted.
- Gated DeltaNet batches projections and reuses ordered singleton recurrence
  arithmetic through chunk kernels. No recurrence changes were made.
- Reference constraints were inspected in `docs/qwen4exp/reference_contract.md`
  and `docs/qwen4exp/0310_0317_strata_comparison.md`; historical policy and
  benchmark boundaries remain in `docs/production_prefill_recovery.md`.

## Implemented changes

### Resident packed-byte reuse and bounded staging

`mini_llm/ops/triton_prefill_experts.py`:

- Resolve active resident experts from `executor.cache.resident` before touching
  their host source. Check `PackedExpertFFNInference` and canonical contiguous
  `DevicePackedGGUFWeight` representation, format, shape and device eligibility.
- Reuse the exact packed bytes through bounded **D2D** copies into the existing
  wave layout. The decoder's separate matrix allocations cannot simply be
  passed as the contiguous expert-stride wave buffer.
- Only misses fill pinned host staging and incur H2D uploads. Adjacent miss
  ranges coalesce without uploading through resident slots or unused padding.
- Ring capacity uses the maximum active expert count in a wave, rather than
  blindly allocating the full configured ID-space width.
- Retain existing dispatch-scope protection, consumed events, copy/compute
  ordering, worker draining, and final fences. No duplicate persistent resident
  cache or dense FP32 expert cache was added.
- Add counters exposed through existing executor statistics and `/metrics`:
  `prefill_triton_resident_experts`, `prefill_triton_resident_rows`,
  `prefill_triton_avoided_h2d_bytes`,
  `prefill_triton_avoided_weight_transfers`, `prefill_triton_h2d_transfers`.
  Avoided weight transfers count three matrix transfers per resident expert;
  actual H2D transfer calls may coalesce multiple missing matrices/experts.

### Existing native-int8 launcher defect

`mini_llm/ops/triton_native_prefill.py`: supply `BM=16`, `BN=32`, matching the
existing launch grid and required `_linear` signature. The initial GPU baseline
had four failures due to these missing arguments. The localized correction
passed its retest; native-int8 tests also passed in the latest expanded run.

### Correctness tooling

- `tests/test_triton_prefill_residency.py`: production D=2560/F=640 dimensions,
  full top-10 routes, no/one/several/all residents, mixed placement, repeated
  execution, source-access rejection for residents, exact transfer byte counts,
  cache protection, physical allocation reuse for another cache key, exception
  cleanup, sparse staging capacity and non-default caller stream coverage.
- `scripts/validate_qwen4exp_prefill.py`: new
  `--compare-resident-experts` mode uses the same arithmetic and chunk size
  against an all-streamed reference. Only a shallow source-selection view sees
  empty residency; real placement stays protected and decoder execution uses
  its original cache. Existing state/logit/route snapshot and comparison helpers
  are reused. The mode records prefill counter deltas and rejects simultaneous
  sparse-QSA comparison or multiple chunk sizes.

### Explicit-stream correction — initial failure, subsequently resolved

A new non-default-stream test found FP16 Triton kernels launched through the
Triton driver stream while D2D staging and cache fences use the CuPy caller
stream. The attempted correction adds `_launch()` using `kernel.warmup()` and
`CompiledKernel`'s explicit stream argument, preserving FP16 compiler defaults.
The initial helper raised `IndexError: tuple index out of range` for FP16
calls. The follow-up traceback localized this to Triton's `grid[2]` access;
padding the compiled launch grid to three dimensions resolved it. The new
non-default-stream residency test now passes, alongside the existing arithmetic
and lifetime tests.

## Verified states and test results, in execution order

Commands use `.venv/bin/python`, and GPU commands set
`MINI_LLM_BACKEND=cupy` and
`CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d`.

1. Initial GPU tests (`test_triton_prefill_worker_reuse.py`,
   `test_qwen4exp_prefill_primitives.py`, `test_qwen4exp_qsa_prefill.py`):
   **50 passed, 4 failed**. All failures were missing native-int8 BM/BN arguments.
2. After that localized native-int8 correction, the same tests plus
   `test_triton_native_prefill.py`: **75 passed**.
3. CPU (`MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1`):
   `test_qwen4exp_chunked_prefill.py`, `test_qwen4exp_prefill_policy.py`,
   `test_prefill_scratch_lifetime.py`, `test_native_prefill_pipeline.py`:
   **38 passed, 36 skipped** (GPU-only cases skipped).
4. Resident reuse before explicit-stream correction:
   `test_triton_prefill_residency.py`, `test_triton_prefill_worker_reuse.py`,
   `test_triton_native_prefill.py`: **68 passed**. Resident versus all-streamed
   outputs were bitwise equal separately for materialized FP16, fused FP16,
   and native-int8. Byte counts, protection, slot reuse and cleanup passed.
5. Full checkpoint correctness, before explicit-stream correction:

   ```sh
   MINI_LLM_BACKEND=cupy MINI_LLM_PREFILL_EXPERTS=triton \
   CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
   .venv/bin/python scripts/validate_qwen4exp_prefill.py \
     --compare-resident-experts --context 4096 --prompt-length 128 \
     --chunk-sizes 64 --cache-gib 3.5 \
     --output benchmarks/prefill_cache_20261126_state.json
   ```

   **Passed, maximum absolute error 0.0 across compared floating arrays.**
   Final prompt logits, recurrent/convolution state, QSA KV/raw-index/pooled
   state, PLE, lengths, route IDs and three fixed subsequent decode tokens
   matched. This populated two chunks and preserved frozen placement. This
   qualifies byte-source reuse, not independent arithmetic/model quality.
6. Expanded GPU/native tests after adding stream/range/capacity coverage:
   **188 passed, 2 failed**. One was the new non-default FP16 stream test;
   one unrelated failure was `tests/test_native_qsa_prefill.py::test_steps_cpu_contract`
   expecting `len(native.SOURCE_SHA256)==9`, while the module has 13 entries.
7. Expanded command after the initial stream correction (historical failure):

   ```sh
   MINI_LLM_BACKEND=cupy \
   CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
   .venv/bin/python -m pytest -q \
     tests/test_triton_prefill_residency.py \
     tests/test_triton_prefill_worker_reuse.py \
     tests/test_triton_native_prefill.py \
     tests/test_qwen4exp_prefill_primitives.py \
     tests/test_qwen4exp_qsa_prefill.py \
     tests/test_native_prefill_pipeline.py \
     tests/test_native_prefill_cuda.py tests/test_native_prefill_dense.py \
     tests/test_native_qsa_prefill.py
   ```

   **174 passed, 16 failed (89.82 s).** Fifteen FP16 orchestration failures
   raise `IndexError: tuple index out of range` through the new explicit launch
   helper. The sixteenth is the unrelated source-hash-count assertion above.
   Native-int8 cases remain passing. No further corrective edit was made.

8. Follow-up, after padding the compiled launch grid:
   - `test_triton_prefill_residency.py`, `test_triton_prefill_worker_reuse.py`,
     `test_triton_native_prefill.py`: **70 passed (2.77 s)**, including the
     non-default-stream test and all three declared expert arithmetic paths.
   - Expanded command above, additionally using `--tb=short`:
     **189 passed, 1 failed (92.27 s)**. Only the untouched native-QSA source-hash
     count assertion remains failing; no FP16 orchestration failures remain.
   - CPU command from step 3 rerun: **38 passed, 36 skipped**.
   - Full-checkpoint command from step 5 rerun against current source with
     output `benchmarks/prefill_cache_20261126_stream_fixed_state.json`:
     **passed, maximum absolute error 0.0** for compared arrays, same frozen
     placement, 128 prompt tokens in two 64-token chunks, three fixed decode
     tokens. This validates final prompt logits, recurrent/QSA/PLE state,
     lengths, route IDs and subsequent decode under the same arithmetic policy.

## Complete-model measurements — current fixed launch path

`benchmarks/prefill_cache_20261126_stream_fixed/` contains a fresh 2/2 successful
replay of the saved baseline requests using the same runner configuration.
Both requests had zero reused prompt tokens and identical generated text to
the original baseline. This is in addition to the state validation above.

| Actual prompt tokens | Prefill seconds | Client TTFT seconds | Decode forwards/s | Packed H2D bytes | Avoided matrix transfers |
|---:|---:|---:|---:|---:|---:|
| 128 | 2.3299 | 2.4026 | 11.51 | 19,088,742,400 | 4,662 |
| 1,023 | 8.0502 | 8.2315 | 27.61 | 33,088,076,800 | 5,127 |

The 1,023-token case avoided 3,505,536,000 logical packed H2D bytes relative to
the original baseline. These timings are sequential, non-randomized observations
with page-cache/first-use effects, not isolated causal speedup claims. The
original baseline was 10.2548 seconds for that request. No Strata-level
throughput or long-context performance is claimed.

## Historical complete-model measurements — before explicit-stream correction

Artifacts are retained, not overwritten:

- `benchmarks/prefill_cache_20261126_baseline/`: original pre-change source.
- `benchmarks/prefill_cache_20261126_optimized/`: resident reuse, prior to
  explicit-stream correction; identical saved request payload replay.
- `benchmarks/prefill_cache_20261126_profile/`: separate diagnostic cProfile run.
- `benchmarks/prefill_cache_20261126_state.json` and sibling `_arrays/`:
  same-policy state correctness.

Both serving runs used the Python backend, RTX 5080, context 4096, chunk 1024,
Triton materialized FP16, wave 32, BM 64, six local workers, frozen 3.5 GiB
expert cache, host QSA state, no thinking, full top-10, and 16 output tokens.
Each request processed its entire prompt (zero reused prompt tokens).

| Metric | Original 128 | Reuse 128 | Original 1023 | Reuse 1023 |
|---|---:|---:|---:|---:|
| Prefill seconds | 6.1738 | 2.9013 | 10.2548 | 7.7564 |
| Prefill tok/s | 20.73 | 44.12 | 99.76 | 131.89 |
| Logical packed H2D bytes | 22,271,616,000 | 19,088,742,400 | 36,593,612,800 | 33,088,076,800 |
| Resident matrix transfers avoided | — | 4,662 | — | 5,127 |
| Resident expert groups reused | — | 1,554 | — | 1,709 |
| Decode forwards/s (15 forwards) | 7.64 | 11.58 | 24.38 | 28.36 |

The nominal 1024 workload tokenized to **1023** prompt tokens. For that request,
reuse avoided **3,505,536,000 bytes (9.58% of the original logical count)**,
with 73,196 resident routed assignments out of 491,040. Each request still used
768 waves across 48 layers. All selected contributions remained present.
The original counter measures logical expert payload, not old ring padding;
new uploaded ranges also remove unused/padding transfers. Do not infer the
original padded physical traffic from its logical counter.

Identical generated text was observed for both request pairs, but HTTP/text
completion alone is not state validation (the separate validator above is).
Cache counts, promotion/eviction totals, retained bytes and routed expert totals
matched between the two serving runs. No cache placement changes were added.

**Timing limitations:** one sequential baseline/optimized pair, not randomized
or interleaved; source page-cache residency and first-use decode initialization
were different. Therefore these are observed complete-operation timings, not
causal attribution of the entire speedup to the change. They do not establish
Strata-level performance or universal decoder throughput.

One-second sampled peak selected-GPU memory in the 1023 request was
13,092,519,936 bytes baseline and 12,936,282,112 bytes optimized. Sampled process
RSS was 47,867,789,312 and 50,833,760,256 bytes respectively. RSS includes mmap
file-backed pages, not just private allocations; these runs do not establish a
25 GiB host working-set limit. Peaks between samples may be missed. Per-request
major faults, swap deltas, CUDA GPU-only compute time, KV bytes and transfer-wait
events were not captured and must not be fabricated.

### Reprofile result

Separate cProfile artifacts show the 1023-token diagnostic request spending
8.106 s in prefill, 5.974 s cumulative in `_moe`, and 5.487 s in Triton expert
dispatch. Future-result waits account for 4.187 s cumulative and CuPy `.get()`
2.841 s across the whole request. These overlap and **must not be summed**.
Worker-thread profiling has nested/overlapping accounting. This supports keeping
further investigation on expert staging, waits and readbacks before redesigning
QSA/recurrence; it does not provide CUDA kernel-only time or prove thread-pool
reuse is faster. Existing worker-reuse configuration remains opt-in.

## Reproduction and remaining production work

The baseline runner command is retained in each `launch.json`. Equivalent:

```sh
.venv/bin/python scripts/run_qwen4exp_serving_benchmark.py \
  --output benchmarks/UNUSED_OUTPUT_DIRECTORY \
  --gpu-uuid GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
  --context 4096 --chunk-size 1024 --prefill-experts triton \
  --replay-from benchmarks/prefill_cache_20261126_baseline/http \
  --max-output 16 --cache-gib 3.5 --no-thinking --max-requests 2 \
  --port 8097 --startup-timeout 180 --timeout 180 --experiment-timeout 480
```

The current fixed launch path completed this replay successfully; results are
under `benchmarks/prefill_cache_20261126_stream_fixed/`. Use fresh output
directories and the existing runner's `--sizes` / `--replay-from`, `--chunk-size`,
`--gpu-uuid` and `--profile` interfaces. No replacement server or benchmark API
is needed.

Pending: randomized controlled full-pipeline A/B with exact token IDs and fixed
placement; chunk sizes 128/256/512/1024/2048/4096; both GPUs separately;
128/1024/4096/16384/32768/65536/131072/262144 populated prompt tokens in stages;
long-context QSA boundaries 2048/2051/2052/2053; prefix restore/rollback/replay;
major faults/swap and CUDA event telemetry; bounded 25 GiB development-host
qualification; selective versus sequential streaming policy measurements.
No long-context, full production acceptance, or native-int8 full-model quality
claim is made.

## Next actionable performance investigation

The compiled-grid issue is resolved and regression-tested. The worker-reuse
A/B has now been performed (latest campaign above) and did not justify a default
change. The next largest measured bottleneck is the 4K sparse-QSA-ineligible
sequential fallback. Qualify the existing sparse path with identical tokens,
state/selection comparisons and declared arithmetic before optimizing or
enabling it. Preserve decoder arithmetic, complete top-10 computation and the
frozen placement while measuring.

## 2026-11-27 — sparse decode transition and bounded GPU KV prefix cache

This dated update supersedes the preceding next-action statement for this
campaign only; the historical sections and their acceptance limits remain intact.
No default policy changes, LRU eviction, or KV paging are claimed.

### Verified transition and opt-in arithmetic path

The sparse transition is at **`n > 2051`**, not simply at a 2K context reservation.
For a probe starting at `position = state.length = t`, attention evaluates
`n = t + 1`. The all-cell shortcut covers
`n <= index_topk + block_size - 1 = 2051`; starting position 2050 is still
all-cell, whereas position 2051 evaluates `n = 2052` and enters sparse selection.
The transition loses the frontend all-cell shortcut and adds index projection,
score/selection, selected host K/V gather, and reference per-head attention.
Profiles show 12 projections before the transition versus 72 afterward, with
12 selection calls, 12 gather calls, and 288 attention query heads afterward.
The reference attention accounts for 576 logical cuBLAS matvec operations per
full-model forward (12 QSA layers × 24 query heads × 2), **not a measured CUDA
kernel-launch count**.

`MINI_LLM_QSA_SPARSE_DECODE=batched` opts into the existing batched selected-attention
primitive for singleton decode queries on CUDA/CuPy. The default remains `0`;
accepted values are `0|batched`. This addresses the sparse attention arithmetic/
launch overhead without removing sparse selection or canonical host commits.

Completed baseline: `benchmarks/qsa_decode_transition_20261127_baseline.json`.
Median forward latency rose from **29.453 ms at position 2050** to
**66.819 ms at position 2051** (33.952 → 14.966 forwards/s). That baseline had
106 measured trial major faults (maximum 60 in one trial), so use the paired,
zero-trial-major-fault campaigns below for the optimization comparisons.

### Paired decode measurements (two distinct experiments)

RTX 5080, CuPy 14.2.0; context reservation 16,384, largest populated prefix
8,192. Rates below are **reciprocal median independent forward seconds**, with
3 repeats × 4 forwards = 12 trials per mode/position, fixed token `decode_one([1])`,
restored prefixes, and frozen expert placement checked on every call. Restore,
cache preparation/refill, initial all-cell staging, and statistics collection are
outside the forward timer. Profiles are separate instrumented measurements;
these rates are not rollout, cold-start, HTTP, or user-visible generation rates.

Attention A/B, `benchmarks/qsa_decode_transition_20261127_attention_ab_compact.json`:
GPU prefix cache disabled in both modes.

| Starting position | Reference `0`, forwards/s | `batched`, forwards/s |
|---|---:|---:|
| 1023 | 37.610 | 36.873 |
| 2050 | 35.780 | 36.532 |
| 2051 | 15.480 | 20.179 |
| 2052 | 16.379 | 21.974 |
| 2053 | 16.006 | 21.851 |
| 3072 | 15.630 | 21.395 |
| 4096 | 15.882 | 21.427 |
| 8192 | 15.431 | 20.699 |

All 13 tested positions had bitwise-equal observed logits hashes across modes;
measured trials had zero major faults. At position 4096, instrumented
`qa.sparse_attention_context` inclusive host wall time was **18.910 → 0.851 ms**;
the corresponding CUDA event span was **18.763 → 4.046 ms**. These overlapping,
wrapper-instrumented scopes must not be summed or substituted for trial timing.
Host gather remained about 12 ms: selected K/V `_copy_rows` helpers uploaded
100,761,600 bytes (~96.094 MiB) per forward with 24 helper synchronizations,
in addition to selection/commit synchronization.

Residency A/B, `benchmarks/qsa_decode_transition_20261127_residency512_ab.json`:
**both modes use batched sparse decode and the same allocated 512 MiB cache**.
`host` bypasses cache reads with `MINI_LLM_QSA_KV_GPU_ACTIVE=0`; `resident` uses `1`.
This is not an unallocated-cache versus allocated-cache memory comparison.

| Starting position | Host bypass, forwards/s | Resident, forwards/s |
|---|---:|---:|
| 1023 | 35.826 | 36.133 |
| 2050 | 35.792 | 35.822 |
| 2051 | 20.732 | 26.686 |
| 2053 | 22.072 | 29.123 |
| 4096 | 21.148 | 28.315 |
| 8192 | 20.908 | 27.369 |

All six tested positions had bitwise-equal observed logits hashes across modes;
measured trials had zero major faults. Instrumented position-4096 gather host
wall time was **11.864 → 1.744 ms**. Resident D2D gathers replace the selected
host upload helper within the cached prefix (100,761,600 helper H2D bytes in
host mode; that helper is not called in resident mode). This does **not** remove
all transfers: index scores/IDs, canonical host commits, cache fill/growth, and
synchronizations remain. Do not combine the two campaigns into a single paired
reference-to-resident speedup.

### Cache contract, accounting, and current validation

`MINI_LLM_QSA_KV_GPU_MIB=512` enables a bounded, lazily allocated **FP32 contiguous
prefix mirror** shared across QSA layers; its default remains `0` (disabled).
Host history remains authoritative and complete: no truncation, quantization,
eviction policy, LRU, or paging is implemented. The cache requires CuPy and
host-backed QSA state. `MINI_LLM_QSA_KV_GPU_ACTIVE` accepts `0|1`, defaults to `1`,
and bypasses reads when `0` without removing allocations or commit mirroring.
Hits gather D2D; misses gather from host in selected order. Restore/reset/rollback,
including same-length branch changes, invalidate the mirror. Callers must remain
serialized/non-concurrent.

The 512 MiB plan budgets 536,870,912 bytes: capacity is **10,922 rows per layer**,
with 536,838,144 cache bytes across 12 layers. Reported final per-layer cache
allocation was 44,736,512 bytes with 8,192 valid rows. Private-pool allocation,
bounded growth, and transfer event fences preserve the bound; growth uses a host
bounce when old-plus-new device buffers would exceed it. Current prepare/commit
logic reserves one 256-row growth quantum at aligned boundaries, capped by
capacity, avoiding an immediate token-4097 resize after an exact 4K prefix.
The completed speed artifacts above are measurements of their recorded source
hashes, not a new benchmark of this subsequent commit-headroom change.

**Current GPU regression result (reported by the user after the commit-headroom
change): 237 passed** across `tests/test_qsa_gpu_kv_cache.py`,
`tests/test_qsa_sparse_decode.py`, `tests/test_qsa_sparse_batched.py`, and
`tests/test_qwen4exp_qsa_prefill.py`. These tests were not rerun for this doc-only
update. **New full-model residency-state and prefill-chunk tests are running
separately and remain pending here; no results or acceptance are reported yet.**

Source/review pointers (not files changed by this documentation update):
`mini_llm/external/qwen4exp_attention.py`, `qwen4exp_hoststate.py`,
`qwen4exp_model.py`, `qwen4exp_weights.py`, and `qwen4exp_prompt_checkpoint.py`
under `mini_llm/external/`; plus `mini_llm/ops/qsa_prefill_gpu.py` and
`mini_llm/ops/qsa_sparse_prefill_gpu.py` for host-authoritative prefill commits,
cache mirroring, and sparse-prefill prefix reuse.

### Completed older prefill evidence and remaining limits

Separate completed evidence, predating the sparse-decode option:

- `benchmarks/qsa_batched_20261126_final_ab4096.json`: actual 4,096-token prompt,
  1,024-token chunks, A/B/B/A order. Reference prefill **115.534 / 115.499 s**
  (35.453 / 35.464 tokens/s), batched **39.754 / 39.783 s**
  (103.033 / 102.959 tokens/s), about 2.90× faster. Placement was unchanged and
  prefill major faults were zero in every trial. Decode windows remained about
  14.70–15.46 forwards/s: batched prefill alone did not fix the decode cliff.
- `benchmarks/qsa_batched_20261126_final_state4096.json`: **passed**, 4,096-token
  prompt with 1,024-token chunks followed by fixed tokens `[1,2,3]`; maximum
  absolute floating comparison error 0.0, exact route IDs, `atol=rtol=1e-4`.
  Compared recurrent, QSA K/V/raw/pooled, PLE, routes, logits, and decoded state;
  candidate used 24 sparse-batched calls / 24,540 sparse rows and zero reference
  calls/rows. This is agreement with the same chunked Triton reference, **not**
  a singleton/independent-checkpoint oracle, sampled answer-quality result, or
  the pending new residency-state validation.

Memory/fault limits remain material. Final RSS was 48,153,120 KiB in the attention
A/B and **48,322,028 KiB (~46.08 GiB)** in the residency A/B, mostly mmap/file
pages (residency RssFile 46,207,292 KiB; RssAnon 951,472 KiB). Residency planning
reported 905,969,664 host-state bytes, 780,865,536 device-state bytes, and
11,513,129,984 total device-reserved bytes. Final process VmSwap was zero in both
paired runs, but residency process major faults totaled 3 outside measured
trials; final system SwapFree was only 11,772 KiB (MemAvailable 53,486,324 KiB).
Zero trial faults/process swap do not establish system-wide freedom from memory
pressure. The baseline ended with 10,376 KiB process swap. None of these runs
qualifies a bounded **25 GiB development host**, populated 16K/long-context
acceptance, or performance after the finite prefix budget is exhausted.

### Decode-transition reproduction pointers

Use `scripts/benchmark_qwen4exp_decode_transition.py` with **fresh output paths**.
For this machine's recorded GPU, attention A/B can be repeated with:

```sh
CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
MINI_LLM_BACKEND=cupy MINI_LLM_NATIVE_PREFILL_PIPELINE=0 MINI_LLM_TOKEN_GRAPH=0 \
python scripts/benchmark_qwen4exp_decode_transition.py \
  --output benchmarks/qsa_decode_transition_attention_repro.json \
  --compare batched --kv-cache-mib 0 --context 16384 --chunk-size 1024 \
  --cache-gib 3.5 --repeats 3 --forwards 4 --max-seconds 900 \
  --cpu-workers 19 --host-state-budget-gib 24 --qsa-state-storage host \
  --positions 1023,1024,1025,2047,2048,2049,2050,2051,2052,2053,3072,4096,8192 \
  --profile-positions 1023,2050,2051,4096,8192
```

For the baseline use `--compare none --kv-cache-mib 0` and a different fresh
output. For residency use `--compare residency --kv-cache-mib 512`,
`--positions 1023,2050,2051,2053,4096,8192`,
`--profile-positions 2051,4096,8192`, and another fresh output. The script selects
the sparse-decode modes itself, loads its existing best-environment defaults,
and forces batched sparse prefill, Q8 row tile 4, and Triton prefill. Consult each
completed artifact's `arguments`, `options`, `environment`, token hashes, and
`source_sha256` for the exact model/configuration/source provenance. Cache refill
and prefix restoration are outside the timed forward in both residency modes;
cold/advance phases are recorded separately, not included in the paired rates.
