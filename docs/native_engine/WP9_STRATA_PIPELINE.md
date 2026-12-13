# WP9: full Strata production pipeline handoff

## Scope and entrypoint

The existing independent `--backend native` C++ decoder is an experimental
reference implementation, **not a Strata-equivalent production pipeline**.
The default `--backend python` and the existing experimental native execution
paths are unchanged by this integration.

`--backend strata-native` in `apps/experimental/qwen4exp/serve_qwen4exp.py` now launches the full
pinned upstream HTTP service with the full source-built upstream engine:

```sh
.venv/bin/python apps/experimental/qwen4exp/serve_qwen4exp.py --backend strata-native --strata-dry-run
# Only once the RAM gate permits production startup:
.venv/bin/python apps/experimental/qwen4exp/serve_qwen4exp.py --backend strata-native --port 8080 \
  --strata-log strata-native-engine.log
```

`--strata-config` defaults to the installed `0.1.59` production profile at
`/home/lucka/.local/share/strata/install/strata-iq3_s.json`. It is read, never
modified. Only the inherited production configuration controls model execution;
Python/reference-backend tuning flags are rejected rather than silently ignored.
This integration currently binds only `127.0.0.1`; `--api-key` is supported.
Use the upstream HTTP request fields for output budgets and sampling.

## Ownership and identity

`mini_llm/native/strata_production.py` is a launch/safety wrapper, not a model,
HTTP proxy, token loop, expert port, speculative decoder, or scheduler.

The child uses the installed runtime Python only as an interpreter/dependency
provider. `-I -B` and explicit pinned-source search paths isolate imports from
this repository's root `apps/serve.py` and installed Strata Python modules. The child
checks that `serve.server` belongs to the vendored source. The matching vendored
`serve.server.main`, `StrataEngine`, tokenizer/template handling, FIFO, prefill,
GEN/T/DONE parser, speculation, SSE delivery, cancellation and engine cleanup own
the actual pipeline. `PYTHONPATH` also names only the vendored root/tools for
normal child processes; the isolated interpreter explicitly inserts those paths.

The engine is exactly:
`mini_llm/native_cpp/strata_production/build/rtx5080-release/upstream/strata`,
with adjacent `libstrata_kq.so`. Both must be regular non-symlink artifacts whose
size/SHA-256 match `build_validation.json`. No installed executable fallback is
allowed. Source pin: `712fec6b4297c9cfd32ab43daaa2979a9aa01edf`.
All 6,112 upstream files, LICENSE and notices remain unmodified. See the build
wrapper README, provenance and `verify_source.py` for source/build identity.

The inherited JSON is passed as a sealed Linux anonymous JSON file descriptor
(`memfd`); it cannot be overwritten, truncated or replaced. The wrapper also
refuses upstream config-save operations and bypasses saved tuning overlays.
These are wrapper-only runtime adaptations, not edits to vendored code.

Physical GPU 0 must match RTX 5080 UUID
`GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d`. Configuration uses `gpu: [0]`, only
role `0: main`. Upstream normally rewrites visibility to numeric indices, so a
wrapper around its `child_env` retains upstream environment handling but enforces
that exact UUID last. No GPU 1, peer tier or layer split is launched. Existing
Strata/MINI_LLM experiment variables are removed from the child environment.

The HTTP child has its own process group, an owner pipe and upstream launch
attestation. The wrapper supervises memory/signals and only terminates that owned
group, with bounded terminate/kill teardown. Upstream orphan-engine cleanup is
disabled at the wrapper boundary: this launcher never stops an existing job.

## Production settings: declarations versus observations

The real installed profile's pack, original two GGUF shards, tokenizer, current
expert-profile path and `cwd` are retained. The CPU-only upstream argument-builder
check preserved these flags:

```text
--pack <installed production pack>
--native <original shard 1> --ple-gguf <original shard 2>
--expert-profile <installed current expert-profile.bin>
--expert-cache auto --prefill auto --spec 4 --max-context 262144
--kv int8 --pool-workers 15 --ram-keep-gib 4
```

`mtp: false` is retained **alongside `--spec 4`**. Upstream explicitly preserves
prompt-lookup speculation without an MTP layer. This is not a declaration that
all speculation is off, nor that MTP or DFlash2 is active. The arena is upstream's
default resident arena; neither `--mmap-experts` nor `--resident-experts` is used.
On a real start the wrapper prints the effective upstream engine argv immediately
before spawning; upstream startup/INFO/READY and actual resident-tier telemetry
must still establish which runtime paths and allocations were activated.

## Safety gates and validation

The comparison runner's headroom rule is retained: at least **51.84 GiB
MemAvailable = 46.84 GiB expected arena + 4 GiB host reserve + 1 GiB startup
allowance**. Swap is not credited. Check before the HTTP launch and again at each
engine spawn. A parent watchdog stops only its owned service if MemAvailable
falls below 4 GiB. There is no reduced-cache/mmap fallback or oversubscription.

Observed during integration:

- Real-profile dry run: 47.94 GiB available, 51.84 GiB required, launch blocked.
- Artifact hashes matched the existing full-source build receipt.
- `verify_source.py`: 6,112 source hashes and all nine reference snapshots passed.
- `.venv/bin/python -m pytest tests/test_strata_production.py -q`: **22 passed**.
  These are small CPU-only configuration/safety tests, isolated upstream help
  and import ownership, upstream synthetic READY/GEN/PP/T/DONE control, and a
  bounded upstream mock HTTP/SSE ready-file/owner-EOF shutdown check. They do
  not load model weights or benchmark performance.
- A CPU-only call to upstream `engine_args` on the real profile (hardware probes
  stubbed to RTX 5080 properties) preserved the production arguments above.
  This is argument-construction evidence, not a model-loaded runtime observation.

**Pending due to RAM:** real model READY, actual arena/cache residency near the
~50 GB host-cache target, actual runtime draft telemetry, natural HTTP responses,
quality checks and fresh full-production HTTP rate gates. Targets remain
2,500–3,000 uncached prefill tokens/s and ~75 **delivered/emitted** decode tokens/s,
not model-forwards/s. No achievement or production acceptance is claimed.
Parent-owned status/acceptance records are not updated by this wrapper.

## Comparison-runner handoff (not changed here)

`scripts/run_strata_production_comparison.py` and
`scripts/benchmark_qwen4exp_serving.py` are owned separately and were not edited.
For the runner owner: an engine-only `--engine` override is insufficient if it
still launches the installed Python server. A candidate run must use this
`strata-native` entrypoint (or this isolated pinned server bootstrap), retain the
same frozen workload and RAM/GPU guards, and record both server and engine source
identity. Keep installed-engine reference and source-built candidate labels
separate. Model-loaded comparison remains blocked until RAM permits it.
