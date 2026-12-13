# Weighted MoE down output and production memory investigation — 2026-11-30

## Result

**Performance targets remain unmet. This experiment does not demonstrate an HTTP throughput gain. The latest four-request production replay is incomplete: both 4K requests completed, the first 16K request failed CUDA allocation, and the second 16K request was not attempted.** All temporary servers were stopped.

The new arithmetic policy remains opt-in through `MINI_LLM_NATIVE_PREFILL_WEIGHTED_DOWN=1`. The default materialized rank-FMA policy is unchanged. No Strata runtime/library was linked. This atomic epilogue is a repository extension, not a claim about the pinned Strata implementation (which materializes grouped down output).

## Implementation and invariant

Files: `mini_llm/ops/native_prefill_cuda.{py,cu}`, `native_prefill_issuer.{py,cpp}`, and `native_prefill_pipeline.py`.

For original route `j=t*K+k` and grouped row `p=slot[j]`:

1. Scatter `grouped_weight[p]=route_weight[j]` on GPU.
2. Preserve existing input quantization, GU, SiLU/product, hidden quantization, and complete down accumulation.
3. Apply the route weight exactly once **after** complete down accumulation.
4. Atomically add the result to `output[src[p],d]`.

All selected contributions execute. Output is zeroed once per layer, never per wave, and independently owned across calls. Registered-first ordering, transfer rings and generation-safe fences remain in use. Native issuer ABI is 3 (execution descriptor 152 bytes).

This uses nondeterministic FP32 summation rather than original-rank FMA. No bitwise/full-model logit parity is claimed. Kernel tests cover isolated ranks and all ten contributions, both down formats, both tile families, and multiple waves. Observed combined-output peak-normalized deviation in the kernel suite was at most 1.79e-7; this is synthetic operator evidence, not model-quality acceptance.

At T=8192, K=10, D=2560, the 800 MiB grouped down matrix is replaced by 0.3125 MiB grouped weights. Net workspace reduction is **799.6875 MiB**, excluding output (present in both policies). The cache planner's activation reservation was deliberately not reduced: an operator reduction does not establish the whole-model peak.

## Local lifecycle fixes and limits

- `mini_llm/external/qwen4exp_hoststate.py`: before private FP32 KV-cache growth, release unused default-pool blocks. Live arrays remain owned. A bounded cross-pool allocation regression reproduces the need for cleanup.
- `mini_llm/ops/gated_delta_source_tc.py`: retire completed previous scratch owners before allocating replacement recurrent scratch, rather than afterward.
- `mini_llm/ops/source_qsa_chunk.py`: retire completed recurrent scratch after existing finite-input validation, before allocating the next source-QSA projection peak. No new synchronization or changed equations.
- `scripts/serve_qwen4exp.py`: log streaming-generation exception tracebacks to server stderr.
- `scripts/benchmark_original_policy_mylocal.py`: optional explicit `--resident-host-source-gib`; omission preserves AUTO.

These changes pass focused tests but **do not resolve production memory admission**. Do not describe them as a completed 16K fix.

## Production evidence

Owned HTTP harness, exact frozen Strata payloads: context capacity 262144, chunks 8192, fresh prompts, full top-10, no drafting/tail omission/prefix reuse. Environment additionally selects layer-bounded BF16 cache and weighted down. AUTO host/GPU budgets vary with available memory; natural output sampling varies too. These are not tightly controlled numerical A/B trials.

All artifacts under `research/qwen4exp/artifacts/serving/mylocal_original_policy_20261129/`:

| Artifact | Outcome |
|---|---|
| `weighted-down-01` | Interrupted by user; preserved |
| `weighted-down-02` | 4K 495.73/1138.34 prefill tok/s, 26.36/28.40 emitted decode tok/s; first 16K failed private KV growth |
| `weighted-down-diagnostic-03` | Traceback reproduction; first 16K failed private KV growth (17,301,504-byte allocation) |
| `weighted-down-poolfix-04` | Startup stopped by host-source RAM reserve guard; no requests |
| `weighted-down-poolfix-host28-05` | Explicit 28 GiB host source; first 16K failed recurrent projected scratch (603,979,776 bytes) |
| `weighted-down-retire-host28-06` | Explicit 28 GiB source; first 16K failed source-QSA gate output (100,663,296 bytes) |
| `weighted-down-crossop-host28-07` | Latest state; explicit 28 GiB source; first 16K failed hyperconnection residual output (335,544,320 bytes) |

Latest completed rows:

| Fresh prompt | Prefill tok/s | Emitted active-decode tok/s | Completion tokens |
|---|---:|---:|---:|
| 4K #1 | 553.64 | 25.98 | 256 |
| 4K #2 | 1138.63 | 25.97 | 164 |

Latest allocation failure: `qwen4exp_hyperconnection.py:193`, `streams + gains[..., :, None] * output[..., None, :]`; requested 335,544,320 bytes with 13,145,224,704 bytes reported allocated by CuPy. The allocation stack identifies the failure point, not a complete decomposition of live versus cached GPU memory. No speculative hyperconnection rewrite was made.

For context only, retained AUTO baseline `serial-run-03` completed all four rows: prefill 584.06/1160.21/1562.91/1580.38 and decode 26.66/28.32/26.94/26.42. Its resident RAM source (~33.6 GiB) exceeds the explicit 28 GiB recovery runs; those differences prevent attributing changes to atomics alone. The restored resident Strata reference remains `research/qwen4exp/artifacts/serving/strata_original_policy_20261129/serial-run-01/` (16K prefill 2548.14/2345.63, decode 40.50/32.97).

## Verified tests

With `PYTHONPATH=. MINI_LLM_BACKEND=cupy CUDA_VISIBLE_DEVICES=GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d` and `.venv/bin/python -m pytest -q`:

- `tests/test_native_prefill_pipeline.py tests/test_native_prefill_weighted_pipeline.py tests/test_native_prefill_weighted_down.py tests/test_native_prefill_cuda.py`: **596 passed**.
- Cross-pool/KV/host-state/batched-commit selection: **49 passed, 12 skipped**.
- Final `tests/test_source_qsa_chunk.py tests/test_source_qsa_dispatch.py tests/test_gated_delta_source_tc.py`: **46 passed**, including new scratch-retirement regression and 21 recurrent tests.

These successful tests establish operator/lifecycle behavior, not production completion. Full-checkpoint numerical acceptance of the atomic policy was not performed.

## Single next useful experiment

Instrument one first-16K reproduction with compact per-layer memory records: driver free bytes, default pool used/total/free bytes, private KV reserved bytes, and completed/in-flight pending-owner bytes. Record immediately before and after the failing HC write. Compare the same records with weighted down disabled under identical fixed residency. This distinguishes retained owners, actual live peaks and allocator fragmentation before changing the activation planner or HC arithmetic.
