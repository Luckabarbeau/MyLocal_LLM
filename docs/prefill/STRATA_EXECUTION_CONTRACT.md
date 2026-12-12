# Strata 0.1.59: scheduling, memory, and comparable arithmetic

Audit: 2026-11-27. **Static source audit, not a performance or numerical-parity result.**

## Scope and authority

The latest user constraints retain all ten selected expert contributions, allow
explicit precision changes and independently written native kernels/orchestration,
and prohibit using Strata as our implementation/runtime. This document does not
change the existing decoder, serving code, defaults, or checkpoint.

`S:path:lines` below refers to
`mini_llm/native_cpp/third_party/strata-712fec6b4297/`, recorded revision
`712fec6b4297c9cfd32ab43daaa2979a9aa01edf`. The directory is present through the
filesystem although editor file tools omit it. The older external `c775...`
checkout is not this source authority. The retained six prefill source snapshots
under `references/strata-712fec6b4297/` provide an additional hash comparison.
[Audit evidence](STRATA_EXECUTION_EVIDENCE.json) records current source hashes,
line-range checks and snapshot checks; it is not upstream authentication or a
reproducible-build attestation.

The retained [binary identity audit](../native_engine/perf_recovery/STRATA_REFERENCE_IDENTITY.json)
associates engine 0.1.59/build `712fec6b4297+cuda13.0` with executable SHA256
`0ba914b28df1c8e09c0b5209c2ca6040c75fb650a7408ff3d9ef3ad159a13eb9`.
That association was not remeasured here. Source branches establish capabilities
and selection rules, **not the historical branch taken by every request**.

## 1. Three comparisons that must remain separate

| Property | Historical fast prefill (0243) | Controlled decode subset (0310) | Required new full-top-10 comparison |
|---|---|---|---|
| GPU | RTX 5080 | RTX 5080 | Start with one 5080; report second-GPU use separately |
| Capacity / KV | 262144 / INT8 | 1024 / INT8 | Same capacity, active history, placement and scales on both sides |
| Expert host storage | 43.12 GiB page-locked plus file fallback | Bounded mmap | Equal explicit budget; disclose pinned, pageable and mapped bytes separately |
| Effective GPU cache | 5.31 GiB, 2768 slots | 7407 MiB, 3786 slots | Match effective bytes and placement, not just CLI budget |
| CPU workers | 15 | 19 | Match workers and report participating host/affinity |
| Expert omission | Tail skip 7 enabled in capture | Tail skip explicitly off | All ten contributions; no residency-biased routing/substitution |
| Drafting | Model drafter off, suffix drafts accepted | Suffix/model drafting off | All drafting off for single-forward comparison |
| Observed result | 4K 2052.25, 16K 2649.77 prefill tok/s | 36.48 / 49.26 observed decode rates | Not measured yet |

Evidence: [0243 results](../qwen4exp/0243_strata_benchmark_results.md),
[0310 comparison](../qwen4exp/0310_0317_strata_comparison.md),
[0324 residency investigation](../qwen4exp/0324_0325_strata_residency_report.md).
0243 returned nine performance rows but did not finish the sanity suite.
Its omission/drafting settings prevent calling it a full-top-10 oracle; they do
**not** establish how much of its prefill speed came from those features.
Historical per-layer prefill kernel selection, chunk/ring sizes and all inherited
environment overrides are not fully established. Do not fill those gaps with
current source defaults.

Current machine snapshot: RTX 5080 and RTX 5070 Ti, each 16303 MiB, compute 12.0;
62 GiB reported RAM, about 51 GiB available, 7.7/8 GiB swap occupied. This is not
the 25 GiB development-host envelope. No model was loaded during this audit.

## 2. Prefill execution schedule

### Dependencies and overlap

The ordinary path traverses layers within each prompt chunk. Within a layer:
HC read -> batched mixer projections -> recurrent/QSA update -> HC write ->
FFN HC read -> router and shared branch -> grouped routed experts -> combine ->
FFN HC write. Recurrence, PLE and KV remain persistent sequence state, not
independent token batches. See the established
[model graph contract](../qwen4exp/reference_contract.md).

Large-chunk streaming builds an ordered sequence of nonresident expert blobs
across layers before those layers route. Resident and peer-owned blobs are
excluded. Stable pinned sources upload directly; unpinned/transient sources go
through host staging. This lets transfers progress during attention, rather
than waiting for each layer's route readback. Executable plan construction:
`S:src/prefill/prefill.cpp:3748-3807`.

The default-enabled issuer has its own host thread; it is not merely a separate
CUDA stream launched by a host thread blocked on mmap copies. Host publication
uses issued/consumed counters, and the copy stream waits for device-slot release
before refill. `STRATA_PREFILL_ISSUER=0` selects inline issue.
`S:src/prefill/prefill.cpp:3808-3841`, `S:src/prefill/prefill.cpp:3941-3978`.

```mermaid
sequenceDiagram
    participant H as Host staging workers
    participant I as Copy issuer
    participant D as GPU copy stream
    participant C as GPU compute stream
    H->>I: Pinned source ready
    I->>D: Wait prior slot consumption, enqueue H2D
    D->>C: Copied event
    C->>C: Grouped packed products or gather/dequantize
    C->>D: Used event after last packed-byte read
    D->>D: Refill released slot
    Note over D,C: Future weights may transfer while attention computes
```

Two legitimate transfer strategies coexist:

- **Routed-only:** stage the experts actually needed by the current layer; less
  traffic, but the transfer cannot start before routing is known.
- **Stream-ahead:** fixed walk over nonresident experts, including potentially
  unused ones; more traffic can buy continuous transfer overlap. An optional
  routed-stream gate drops not-yet-issued unused entries, with default queue
  depth 16 and eligibility restrictions. It is not expert-contribution omission.

Anchors: `S:src/prefill/prefill.cpp:225-241`,
`S:src/prefill/prefill.cpp:3847-3858`,
`S:src/prefill/prefill.cpp:5657-5685`.

### Grouping and numerical dispatch

MMQ groups contain 16 experts, with many routed activation rows per expert.
MMQ eligibility and the eventual kernel choice are different decisions:

| Path | Arithmetic and selection |
|---|---|
| Native fused IQ | Eligible device/formats plus stream-all/native/no-Hadamard/no-portable-peer conditions; INT8 activations per 32 values, integer tensor-core dots, INT32 dot accumulators, FP32 scaled accumulation/SwiGLU, requantized hidden before down |
| MMQ | Packed weights, ordinary Q8_1 activations; FP32 gate/up and hidden, quantized hidden for down; NVFP4 formats have an explicit FP4 activation exception |
| FP16 fallback | Dequantize bounded expert buffers to FP16; FP16 activations/weights, FP32 GEMM output/compute, FP16 SwiGLU hidden for down |
| Optional F16 fused / WMMA | Separate precision policy; not evidence that the integer path executed |

Anchors: `S:src/prefill/prefill.cpp:1472-1474`,
`S:src/prefill/prefill.cpp:1527-1573`,
`S:src/prefill/prefill.cpp:4729-4747`,
`S:src/prefill/moe_fused_iq.cu:135-156`,
`S:src/prefill/moe_fused_iq.cu:772-812`,
`S:src/prefill/moe_fused_iq.cu:848-874`,
`S:src/prefill/moe_fused_iq.cu:2046-2090`,
`S:src/prefill/prefill.cpp:5960-6021`.
Exact scale storage, code rounding, fusion and accumulation order must be checked
for the selected producer/consumer; the label “INT8” alone is not equivalence.
The existing [decode arithmetic audit](../native_engine/perf_recovery/STRATA_ARITHMETIC_CONTRACT.md)
is useful but must not be substituted for this prompt-specific dispatch.

Other important arithmetic boundaries:

- BF16 dense weights take BF16 prompt activations, whereas native decode can
  consume FP32 activations. Optional BF16X2 adds an activation-residual GEMM;
  default is off. BF16 GEMM requests FP32 compute/output.
  `S:src/prefill/prefill.cpp:469-483`, `S:src/prefill/gemm.cu:1178-1181`.
- QSA selection tries 3xTF32 scoring with FP32 fallback and optional cutoff
  refinement. Prompt attention has FP16 hi/lo or INT8-KV IMMA decompositions with
  FP32 accumulation; it is not accurately described as naïve INT8 attention.
  Unsupported paths fall back to decode attention.
  `S:src/prefill/prefill.cpp:4408-4445`,
  `S:src/prefill/prefill.cpp:4609-4622`,
  `S:src/kernels/cuda/qsa_prompt_attn.cu:2515-2568`.
- The CUDA sequential GatedDelta recurrence keeps FP32 state/reductions/FMA;
  HIP WMMA alternatives are not proof of CUDA execution.
  `S:src/prefill/kernels.cu:642-696`.

These changes can change router membership as well as output error. Validate
routing against the declared arithmetic oracle, not against a higher-precision
policy whose projection inputs differ.

## 3. Memory ownership and retirement contract

| Allocation / representation | Owner and safe reuse point |
|---|---|
| GGUF mappings / ordinary file cache | Source lifetime keeps addresses valid, not physical pages resident; faults remain possible |
| Resident host expert arena/complement | Explicit RAM residency; only registered coverage is pinned; mapped GPU aliases are not VRAM copies |
| Host stager ring | Bounded pinned buffers; reuse only after DMA stops reading the buffer |
| Device packed staging ring | Wait `copied` before consuming; wait `used` before overwrite |
| Gathered MMQ group | Staging slot may retire after gather, but gathered storage must survive its GEMMs |
| FP16 fallback buffers | Two dequantized-expert slots (`DQ=2`), not a model-sized dense copy; packed source retires after dequantization |
| Decode GPU expert cache | Residency/slot lease must remain valid through every reader; prompt lending and cache reconstruction must not silently damage decode |
| Persistent KV/recurrent/PLE state | Session lifetime; no prompt replay or full-history copy should be needed at decode handoff |

Host stager DMA events: `S:src/prefill/prefill.cpp:724-755`,
`S:src/prefill/prefill.cpp:800-817`,
`S:src/prefill/prefill.cpp:888-891`.
Device reuse and gather release: `S:src/prefill/prefill.cpp:3812-3824`,
`S:src/prefill/prefill.cpp:5775-5795`,
`S:src/prefill/prefill.cpp:5994-6009`.
The four-slot general `PinnedRing` is a **different** upload bounce ring, not
this large prefill expert staging ring:
`S:include/strata/core/pinned_ring.hpp:29-99`.

Ring depth is byte-budgeted and depends on format, pinned-source coverage,
chunk size, device, fused-path eligibility and overrides. Source CUDA rules
include 96 slots for a large unpinned share and larger pinned-source budgets;
these are not universal measured settings. Small routed staging uses 8 slots,
or at least 32 storage slots for grouped gathering. Native ring cap is 512;
1024 is not the native IQ ring default. Never turn array capacity into an
allocation/performance claim.
`S:src/prefill/prefill.cpp:225-229`,
`S:src/prefill/prefill.cpp:395-395`,
`S:src/prefill/prefill.cpp:453-468`.

Direct resident MMQ reads are an explicit supported policy, not universal:
`STRATA_MMQ_DIRECT=1` can avoid gathered resident copies where eligible.
Otherwise “resident reuse” may include D2D gathering but should not require H2D.
`S:src/prefill/prefill.cpp:1589-1611`.
Layer-major super-chunks and multi-GPU pipelines/helpers are conditional options,
not established causes of the historical single-5080 numbers.
`S:src/prefill/prefill.cpp:7958-7974`.

### Decode schedule to preserve or deliberately match

Captured verify windows still service host doorbells. Partial residency publishes
three distinct readiness gates: plan/resident work, PCIe weights, CPU rows.
The GPU can run resident groups while staging and CPU expert work proceed, then
wait for each dependency before combining. Shared work has fork/join events.
An all-resident graph path avoids CPU/PCIe expert service entirely.
`S:src/core/expert_source.cpp:5140-5147`,
`S:src/core/verify.cpp:2390-2457`,
`S:src/core/verify.cpp:3435-3532`,
`S:src/core/verify.cpp:1257-1282`.
CPU workers persist across calls and distribute GU/down rows with a hidden
quantization boundary; worker count alone does not reproduce scheduling.
`S:src/kernels/cpu/pool.cpp:923-934`,
`S:src/kernels/cpu/pool.cpp:1365-1386`.

KV placement is independent of format. Mode 0 stores pages on-device, mode 1
uses authoritative pinned/mapped host backing with bounded GPU slots, and mode
2 is a drafter ring plus host backing. Host backing can cover the **whole
configured context**, even if few tokens are active. FP16/INT8/Q4/K8V4 layouts
and scales must be recorded independently of placement.
`S:src/core/layer.cpp:738-755`, `S:src/core/layer.cpp:813-860`,
`S:src/core/layer.cpp:917-935`.

## 4. Full-top-10 comparison: required exclusions and capture

Explicitly disable route-tail skipping and verify effective counters/settings.
Unset is insufficient: serve initialization can install skip rank 7.
Residency-biased routing and resident-expert substitution must also be disabled:
executing ten *different* experts is not the original top ten.
`S:src/core/expert_source.cpp:4876-4886`,
`S:src/program/generate.cpp:12782-12817`,
`S:src/core/verify.cpp:2229-2241`,
`S:src/kernels/cuda/native_router.cu:278-309`.
Disable KVA layer/prefix approximation for this primary comparison; it can omit
MoE execution and associated transfers.
`S:src/prefill/prefill.cpp:3758-3769`.

Capture one configuration record containing:

1. Binary/source identity, checkpoint tensor formats and payload identity policy.
2. Exact prompt IDs, fresh/reused prefix, warmup, chunk/super-chunk sizes,
   active context versus capacity, output count and timing denominators.
3. Per-layer selected kernel policy, compiler math flags, GPU architecture;
   activation/hidden quantizers, KV format/scales and placement.
4. Effective cache placement, resident bytes/slots, source pinning, staging/group
   bytes, lending/restoration, CPU team, GPU count and peer topology.
5. Expert contributions counted against `tokens * 10` for every layer; resident,
   streamed and CPU assignments partition that total. Deduplicate transfers by
   `(chunk, layer, expert, matrix)`, not just token route count.
6. Host/device peak memory, page faults, process swap and host swap deltas;
   transfer/compute overlap, exposed wait and wall time separately. CUDA-event
   intervals can contain host submission gaps and are not kernel-active time.
7. State/logit/route validation, fixed decode continuation, reset/prefix restore,
   then uninstrumented repeated performance runs. Report final errors and route
   changes under the chosen arithmetic policy; no implicit precision switch.

This is a capture contract, **not an untested launcher command**. Do not run
`strata_launch_bench_capture.sh` unchanged: it may restart a service, allocate a
large pinned complement and leave the server running.

## 5. What this means for our next implementation

Resident reuse is already implemented in the current Triton path via bounded
D2D wave copies; the old “every expert restreams” description is historical.
`mini_llm/ops/triton_prefill_experts.py:1-27` declares both materialized FP16 and
opt-in native INT8 policies. Its own documentation identifies host grouping and
pinned rings as intermediate scheduling, not reproduction of Strata's issuer.
Do not implement resident reuse again or silently switch the current default.

The retained local profile reports **101.192 GB H2D for four 1024-token chunks
of a 4096-token prompt**, at about **26 GB/s** while the copy stream is active.
Arithmetic bound (not a benchmark): those transfers alone need about **3.89 s**
on that measured link, versus **2.00 s** for 4096/2052 tok/s. Even perfect
compute overlap cannot make that traffic meet the target at that link rate.
At 1023 tokens the corresponding 27.717 GB costs about 1.07 s, while complete
prefill was 6.595 s: neither “only PCIe” nor “only Python” explains the gap.
Source: [implementation profile](IMPLEMENTATION_STATUS.md), lines 64–172.
These prompts/cache layouts differ from Strata's historical run.

The next controlled implementation slice should therefore measure the existing
native-INT8 policy at the **largest safely bounded chunk**, then separate
arithmetic cost from transfer-feed gaps. Extend the existing pipeline only where
the trace supports it: cross-layer bounded stream-ahead/native issuer, direct
resident reads, or quantized grouped products. A deeper ring alone is not a
substitute for keeping the copy engine fed, and larger chunks trade workspace
against expert-cache capacity. Full pinned-model replication is not acceptable
on a 25 GiB host; bounded mmap mode needs separate fault-inclusive results.

Latest retained 4K sparse-prefill A/B was about 103 tok/s versus 35.45 tok/s,
not a new result from this audit; subsequent work is recorded in the status
ledger. Neither that result nor this source audit establishes Strata-level
performance. Matching scheduling and arithmetic defines a credible experiment,
not a speed guarantee.
