# RTX 5080 context scaling and decode recovery

Updated: 2026-11-29. **16K plus continuation exercised; 40–50 decode/s unmet.**

## Verified full-pipeline results

The actual two-shard IQ3_S checkpoint ran with 4096/8192/16384 populated prompt
cells, context capacity17408,4096-token prefill chunks, and advancing forced
continuations. No prefix reuse or Strata engine/library runtime. All ten actual
routed contributions execute. Reported decode rates are complete forced forwards,
not sampled emitted-token rates or speculative throughput.

Primary paired artifact:
[`context_scaling_sparse_frontend_ab_shared40_v6.json`](../../benchmarks/context_scaling_sparse_frontend_ab_shared40_v6.json).
Its A/B changes only sparse frontend graph use. Source GPU selection, source
INT8 attention and device-batched validation are fixed in both arms. The same
model is retained; ordering is A/B then B/A with an immediate fresh-state prime
before each measured request. Prompt and both decode-window hashes match across
arms, warms and primes at each prompt length. Frozen expert placement is unchanged.

| Prompt | Candidate prefill tok/s, two trials | Candidate later64 forwards/s | Timed prefill major faults |
|---|---:|---:|---:|
|4096|1719.53 /1512.67|31.81 /29.67|0 /0|
|8192|1853.83 /1932.78|31.96 /31.96|0 /0|
|16384|1949.56 /1952.17|31.82 /31.56|1 /0|

The first16 forwards are retained separately, with candidate rates about19.5–27.4/s.
They include cold per-state pool seeding and graph work. Do not advertise only
the later window as whole-request decode performance.

The corresponding reference later64 windows are31.22–31.38/s at4K,
31.32–31.43/s at8K, and31.04–31.33/s at16K. Sparse frontend capture has a small
paired gain at8K/16K; the4K pair is mixed. It does not explain all changes between
sessions. Prefill timing varies even though this flag changes decode only; do not
attribute the prefill differences to frontend capture or cherry-pick the single
reference4K result of2044.20tok/s as a sustained2K achievement.

Exact observed routed-row totals per measured request are:

-4K:1966080 =4096×48×10.
-8K:3932160 =8192×48×10.
-16K:7864320 =16384×48×10.

Thus the near-1.9K prefill range was exercised at8K and16K, not merely reserved
as capacity. This is not32K/262K validation. The16K source prompt helper remains
bounded to16384cells; singleton decode has a separately bounded pool and can
continue beyond that prompt bound. The latest lending test reaches16528cells.

## Resource and warmth conditions

The original scaling run pinned only a28GiB subset of the union of warm routes.
That covered about85% of routed rows and left substantial canonical mmap traffic.
Decode originally did not borrow the prefill-only copy. It produced22k–37k timed
prefill major faults and10–17 decode/s; it is retained as a negative result in
`context_scaling_decode_select_ab_v1.json`.

After host MemAvailable recovered from roughly41GiB to53GiB, the40GiB source cap
could cover the observed union completely. The actual source allocation is
about38.54GB, not40GiB, and the6GiB reserve is unchanged. Preparation and adoption
are outside timing. Selection is conditioned on the prior warm requests at all
measured lengths, not an unseen-prompt guarantee. Every prime and timed request
still recomputes the complete prompt from fresh generation state.

The fixed-cache result uses2.5GiB GPU experts,512MiB admitted GPU KV reservation,
384 streaming slots and a1024MiB ring ceiling. Shared source ownership avoids
separate canonical expert reads for copied decode experts without another weight
copy. Uncovered future routes always retain canonical fallback; none are skipped.

Historical40+ local decode used shorter context and about7GiB GPU experts.
That is not an equivalent baseline for the2.5GiB, host-authoritative4K+ run.
This explains a configuration difference, not a claim that40–50/s cannot be met.

## Implementation

### GPU selection and direct-pool attention

`mini_llm/external/qwen4exp_attention.py`:

- `MINI_LLM_QSA_DECODE_SELECT=source` uses the existing pinned source GPU radix
  selector. Lower cell index wins equal scores, then selected IDs are ascending.
  The incomplete tail retains the existing finite+1e9 bonus. Default GGML tie
  policy remains unchanged. GPU selection does not download scores or IDs.
- `MINI_LLM_QSA_DECODE_ATTN=source` uses
  `mini_llm/ops/source_qsa_decode.py`. It replaces the admitted FP32 GPU mirror
  with a persistent INT8 pool with FP16 per64 scales and bounded seed workspace.
  Direct attention consumes GPU IDs without host gather/materialized selected KV.
  Existing FP32 norm/RoPE, FP32 native attention and FP32 sigmoid gate are retained.
  Requires source selection and sufficient admitted KV bytes; no truncation.
- Canonical host FP32 history stays authoritative. Reset, rollback, tracked
  same-length writes, intervening prefill, failure and owner/capacity changes
  invalidate or reseed the pool. Escaped base-ndarray/raw-pointer writers must
  explicitly invalidate it. State operations remain serialized.
- `MINI_LLM_QSA_DECODE_BATCH_VALIDATE=1` accumulates source score-NaN,
  finite-input/output and representable-scale checks on-device. The existing
  host finite-status check rejects before canonical commit. Speculative pool
  writes are invalidated on failure; standalone helpers still validate eagerly.
  Tests establish exact continuation against the synchronous source policy.
- `MINI_LLM_QSA_SPARSE_FRONTEND_GRAPH=1` reuses the existing captured
  projection/norm/RoPE frontend beyond the all-cell region. Runtime RoPE factors
  are inputs; index query, selection, attention and validation-before-commit
  remain outside it. Exact outputs/state were checked at4K/8K/16K boundaries and
  across full-model A/B. Default sparse dispatch is unchanged.

The reused CUDA source authority remains712fec6b4297c9cfd32ab43daaa2979a9aa01edf,
with existing license attribution. No newer Strata decode kernel is claimed as
ported. INT8 KV and lower-index selection are explicit numerical policies, not
FP32/GGML bit parity. Component FP64-oracle tests over quantized/dequantized KV
use atol3e-6/rtol3e-5. Independent full-model quality acceptance remains open.

### Shared expert source

`model.adopt_prefill_host_source()` is an explicit idle, serialized transition:
retire placement-borrowing graphs before device plans, clear registrations only
after retirement, transfer the existing registered source to executor ownership,
and lazily rebuild borrowers. It preserves GPU placement and does not allocate,
copy or register a second expert payload. Preflight, capture/concurrency guards,
failure poisoning and sole close/unregister ownership are tested.

### Experimental reversible memory lending — not recommended yet

`model.enter_decode_phase(state,target_cache_bytes=...,reserve_bytes=...,
observed_counts=...)` releases inactive prompt ring/grouping workspace, retires
placement borrowers, and allocates a separate removable decode segment ranked by
current-prefix route frequency. Original resident handles remain intact.
`enter_prefill_phase(state)` removes additions after retirement and restores
original placement. Prefill also returns to its phase automatically.

The transition uses actual post-release free memory and keeps admission frozen
within decode. Added CPU-to-GPU experts change arithmetic; no bitwise equivalence
to the original placement is claimed. Phase reports separate transition and
restoration time from prefill and decode timing. Promotion/eviction counters are
cumulative and are not reset to fake restoration. Identity/pointers, admission,
cache budget and physical bytes are checked instead.

`context_scaling_decodecache55_shared40_v10.json` completed with an achieved
5.4994–5.4996GiB cache, validated within-phase freezing and exact original resident
restoration. Later128-forward rates:

| Prompt | Decode forwards/s | Timed prefill seconds |
|---|---:|---:|
|4096|31.69 /34.45|5.138 /5.154|
|8192|31.38 /31.50|9.362 /10.467|
|16384|34.08 /33.88|25.116 /18.879|

Transitions cost about0.51–0.67s; restoration0.14–0.23s. Cold first16 windows
are only11.8–21.0/s. **The prefill regression makes this an unsuitable production
recommendation despite a few higher steady decode rates.** Its cause is not yet
isolated; do not claim the lending path closes the decode gap.

## Retained failures and negative experiments

- `context_scaling_shared28_source_select_v3.json` and
  `context_scaling_shared28_source_attention_v4.json`: source sharing and direct
  attention worked, but the capped complement still faulted. Later direct-pool
  windows reached roughly26–27/s; not40/s.
- `context_scaling_4096_decodecache5_shared28_v1.json`: initial harness restoration
  assertion incorrectly compared cumulative counters. Corrected after a tiny GPU
  reproduction proved inventory/pointers restored. V2 completed but did not
  improve decode.
- The7GiB request was clamped to about6.06GiB in startup warmup. The6GiB request
  later changed from6442383360B to6375157760B. Different achieved placement changes
  expert arithmetic; strict hash acceptance was not relaxed. Failed observations
  now preserve achieved placement and hashes before rejection.
- Larger prompt chunks remain unverified. `context_scaling_chunk8192_shared40_v7`
  failed device budget admission (15138581504B needed,15032385536B budget).
  V8 with384MiB KV failed free-memory admission (7894941184B needed,
  7490437120B free). V9 with2GiB experts still failed after startup warmup
  (7890748928B needed,7863730176B free). Guards were not bypassed and further
  budget guessing stopped. These are not completed8K-chunk benchmarks.

All artifact names above refer to retained JSON files under `benchmarks/`.

## Reproduction

From the repository root, select the5080 by UUID and use the CuPy environment:

```sh
env PYTHONPATH=. MINI_LLM_BACKEND=cupy \
 CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d \
 MINI_LLM_QSA_DECODE_ATTN=source MINI_LLM_QSA_DECODE_BATCH_VALIDATE=1 \
 .venv/bin/python scripts/benchmark_qwen4exp_context_scaling.py \
 --output benchmarks/NEW_UNIQUE_OUTPUT.json --decode-select-policies source \
 --compare-sparse-frontend --profiled-host-source-gib 40 --share-host-source \
 --host-reserve-gib 6 --decode-forwards 64 --repeats 2 --max-seconds 1800
```

The40GiB cap requires sufficient current RAM; retain the guard on other hosts or
under load. Exact model, token IDs, environment, source hashes, actual per-chunk
routes, source coverage, fault counts and phase records are in each artifact.
Outputs are exclusive and never overwrite prior evidence. The deadline is
cooperative between chunks/requests, not a hard interrupt of an in-flight kernel.
Use `--decode-profile-forwards` only for separate diagnostic primes; instrumented
rates are not acceptance rates. The two clean windows are sequential16+N forwards.

## Validation and remaining work

Combined single5080 CuPy regression: **1241passed /39skipped**. CPU harness,
chunk/state, adoption and source tests: **246passed /32skipped**. An additional
CUDA run with the pinned GGML CPU library explicitly configured exercised source
adoption, memory lending and slot tests: **50passed**. Counts are per run, not
additive distinct-test counts. `git diff --check` passed.

No40–50/s acceptance claim. No unseen-prompt,32K/262K or independent full-model
quality claim. Next useful work is to isolate the phase-cycle prefill regression
and remaining steady decode host/CPU-expert critical path, preserving the fixed
cache result rather than enabling lending by default.
