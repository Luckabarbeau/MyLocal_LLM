# MyLocal_LLM

MyLocal_LLM is a local language-model research stack built around explicit
NumPy/CuPy tensors, handwritten forward and backward passes, visible optimizer
state, and architecture experiments designed for consumer hardware.

The project asks a practical question:

> How capable can a language model become when memory, bandwidth, compute, and
> training time are hard constraints?

Those constraints are design inputs. The repository favors inspectable model
mathematics, bounded-memory execution, reproducible checkpoints, and measured
behavior over hidden framework machinery or scale for its own sake.

## Current status

Model D has an [opt-in JEPA paired-training study](docs/model_d_jepa.md)
using the verified logical-pair campaign. The [example configuration](research/model_d/jepa.json)
selects shared recurrent attention, cosine alignment and VICReg. New 32-pair
BF16 runs on the RTX 5070 Ti automatically use the [measured packing and replay
policy](research/model_d/README.md#paired-semantic-training-on-the-rtx-5070-ti).
The [two-GPU paired trial](docs/model_d_jepa.md#two-gpus-rtx-5080-owner-and-rtx-5070-ti-peer)
uses a fixed 5080 owner / 5070 Ti peer split. JEPA prints conventional step and
sampling summaries by default; `--jepa-log-format json` selects detailed records.
Ordinary training and generation use the original decoder without the semantic head.

**Model B is the only production foundation.** The default training preset
(`--model model-b`) has 16 independent KV heads and **379,718,656 parameters**. The production checkpoint lineage uses
four shared KV heads (**348,261,376 parameters**, registry ID
`model_b_348m_sparse16`); select it explicitly with
`--model dual-resolution-matrix-pool-sparse-1024-20l`. Both are 20-layer,
width-1,024 decoders with a 4,096-wide dense FFN, matrix-pooled history, and
deterministic stride-16 sparse retrieval. Resume always follows the saved
architecture; switching the preset is not a checkpoint migration. Older presets
require `--research-model`; see the [research index](research/README.md) for
reproduction commands and study locations.

See [`research/model_b_kv/MODEL_B_INDEPENDENT_KV.md`](research/model_b_kv/MODEL_B_INDEPENDENT_KV.md) for the
migration and validation report, and
[`docs/CURRENT_BASELINE.md`](docs/CURRENT_BASELINE.md) for the pinned four-KV
production baseline. No production checkpoint or launch profile has been changed.

The independent native WP8 generation worker is **experimental**, with **WP7
OPEN** and no HTTP/production enablement. See
[`WP8_GENERATION.md`](docs/native_engine/WP8_GENERATION.md) for ownership,
pending-token semantics, bounded queues, and measured validation limits.

## Philosophy

- **Own the numerics.** Parameters, gradients, attention, loss, optimizer state,
  and inference caches remain visible. NumPy is the readable reference;
  CuPy/Triton executes the same architecture on NVIDIA GPUs.
- **Separate model from execution.** `ModelConfig` defines geometry. Kernels,
  recomputation, bucketing, offload, and chunk sizes may alter performance, not
  model mathematics or checkpoint schema.
- **Measure behavior.** Use numerical tests, gradient checks, cold-load round
  trips, memory/throughput measurements, and held-out loss. CPU correctness does
  not prove GPU speed.
- **Protect durable state.** Exact continuation includes architecture, canonical
  tensors, optimizer, counters, RNG, tokenizer, and data provenance. Active
  checkpoints are operational assets, not test fixtures.

## What the repository provides

- a NumPy reference backend and a CuPy/Triton GPU backend;
- native training with explicit optimizer and checkpoint state;
- strict native checkpoint loading and request-scoped generation;
- GGUF and Hugging Face Safetensors loading for compatible Llama-family models;
- an OpenAI-compatible local server for native, GGUF, Safetensors, and remote
  model sources;
- frozen-foundation residual-specialist training infrastructure; and
- numerical, checkpoint, serving, data, benchmark, and GPU regression suites.

Compatibility is explicit rather than assumed. A recognized file format does
not imply support for every architecture, tokenizer, quantization, prompt
template, or execution policy.

## Setup

Requirements:

- Python 3.10 or newer;
- Linux for the primary development workflow;
- NumPy for CPU/reference work;
- a CUDA-compatible NVIDIA GPU and matching CuPy package for GPU work; and
- enough host RAM and disk for optimizer offload and transactional saves.

Create an environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

CPU/reference development:

```bash
pip install -e ".[dev]"
MINI_LLM_BACKEND=numpy pytest -q -m "unit and not gpu and not slow"
```

CUDA 13 + Triton development:

```bash
pip install -e ".[gpu,triton-attention,dev]"
```

If the local CUDA runtime differs, install the compatible CuPy distribution
instead of assuming `cupy-cuda13x` will work.

## Native quickstart

### Inspect Model B without allocating its weights

```bash
MINI_LLM_BACKEND=numpy python - <<'PY'
from mini_llm.model_registry import registry
from mini_llm.model_contracts import ArchitectureSpec

config = registry.config("model_b_348m_sparse16")
print(config.estimated_parameter_count())
print(ArchitectureSpec.from_config(config))
PY
```

Expected parameter count: `348261376`.

Audit the pinned profile safely on CPU:

```bash
MINI_LLM_BACKEND=numpy pytest -q tests/test_production_profile_0105a.py
```

### Generate from a native checkpoint

Use a completed, approved, immutable checkpoint copy with its matching
`config.json` and tokenizer:

```bash
MINI_LLM_BACKEND=cupy python -m apps.inference \
  --checkpoint /path/to/approved-checkpoint-copy \
  --prompt "A compact language model can" \
  --max-new-tokens 128 \
  --strategy top-p --temperature 0.8 --top-p 0.95
```

`apps/inference.py` accepts native checkpoints. GGUF and Safetensors models use the
external loader, unified benchmark runner, or `apps/serve.py`.

### Experimental native CUDA payload uploads

The isolated `mini_llm.native` API supports native GGUF payload leases and
`Engine.upload(lease) -> UploadedTensor`. Uploads preserve **exact stored bytes**
for dense and packed formats: no implicit decoding or precision conversion.
Completion uses CUDA event `query()` / `wait()`; native shared ownership keeps
source mappings and the engine safe across public close until retirement.
The shared engine budget counts live uploaded device bytes plus session device
and pinned buffers, with peak tracking; uploads use no application-managed pinned
staging. Pageable mmap `cudaMemcpyAsync` may block the host, so host return is **not
guaranteed asynchronous**. No whole-model pinning or production Qwen/training
integration is introduced. This is not model inference or full WP2 completion.

Build, API, accounting exclusions, and the explicit caller-buffer test-only
readback are documented in [`mini_llm/native_cpp/README.md`](mini_llm/native_cpp/README.md)
and [`docs/native_engine/WP2_WEIGHT_UPLOADS.md`](docs/native_engine/WP2_WEIGHT_UPLOADS.md).

## Training safety

The complete launch and resume workflow lives in
[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md). The exact profile lives in
`mini_llm/production_profile_0105.py` and is mirrored for shell use by
`scripts/0105_model_b_profile.env`.

Before any GPU operation:

```bash
nvidia-smi
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

Do not compete with, signal, inspect, hash, relocate, or reuse paths from an
active training run. New runs need new checkpoint and log destinations.
`--resume-from` is strict continuation; `--init-from` is a fresh run initialized
from compatible weights. Read
[`docs/CHECKPOINT_COMPATIBILITY.md`](docs/CHECKPOINT_COMPATIBILITY.md) before
either operation.

For the NumPy/CuPy trainer, restart settings are resolved from built-in defaults,
then runtime profile defaults, then checkpoint settings, then explicit CLI flags.
Older checkpoints can only restore settings they recorded; pass any missing data
paths or run options explicitly. Startup reports setting sources and changes.

Add `--auto-context-runtime` on a fresh run or restart to use the optimized
consumer-GPU path at up to 8192 tokens and block activation recomputation with
lower-memory chunking above 8192. In a long dual-resolution run, block replay
is applied only to microbatches whose actual sequence length exceeds 8192.
`--dual-resolution-checkpoint-threshold 0` replays every microbatch when block
checkpointing is enabled. BF16 Model B batches with at most 8192 total rows
also use the short-context LM head and retain dense gate/up activations;
larger batches keep the low-memory settings. The policy is reapplied after
resolving `--context-length`; explicit runtime flags win. Use
`--no-auto-context-runtime` to stop applying the policy on a later restart.
For long-context BF16 Model B, automatic mode releases idle CuPy pool blocks
after each completed update and before grouped execution batches above 8192
rows, on both owner and peer. The pre-long-batch boundary also addresses pool
fragmentation accumulated within a single update. Live model state and
accumulated gradients are preserved. `--gpu-memory-trim-train-interval 0`
disables step-boundary trimming; `--no-gpu-memory-trim-before-long-batch`
disables the grouped long-batch boundary. `--gpu-memory-audit` logs live,
reserved, and driver-free memory at these safe boundaries.

For dense dual-resolution AR with `--batch-size 1` and supervised-token
accumulation, add `--short-batch-tokens 8192` to group independent short
documents toward 8192 padded token rows per execution batch. The factor is
approximately `floor(8192 / padded_document_length)`, bounded by the documents
available from the same source in each grouping window (default 128 draws).
`--short-batch-window 512` allows better-filled groups at accumulation 512,
without increasing the 8192-row execution budget. Long documents stay
singletons; documents are never concatenated or truncated. Accumulation and
peer caps still count original source draws, not grouped execution batches.
Grouping is opt-in, applies on both GPUs, and may change floating-point reduction
order and timing-dependent peer membership. The peer drains its sampled window
before exporting. Its lookahead is capped at 128 draws even when the owner's
window is larger, to bound end-of-update wait time. `--short-batch-tokens 0` disables it.

### Capture the next training failure

Add `--failure-capture-dir ./logs/failure_captures` to retain bounded host batch
history on both GPUs, independently of `NATIVE_GPU_LOG=0`. Optional limits are
`--failure-capture-max-mib 256` and `--failure-capture-max-batches 128` per process.
On failure, the original exception includes the saved diagnostic bundle path.
No automatic retry or production-checkpoint overwrite is performed. Captures
contain training token data; keep them local/private. They are not numerical
checkpoints and may have truncated history.
See [capture/replay details](docs/training_failure_capture_replay.md).

## Serve native and pretrained models locally

The local OpenAI-compatible server accepts these registry formats:

| Format | Source |
|---|---|
| `native` | Complete MyLocal_LLM checkpoint directory |
| `gguf` | Compatible Llama-family F32, F16, or Q8_0 GGUF |
| `safetensors` | Compatible Hugging Face directory with config, tokenizer, and all shards |
| `remote` | Existing OpenAI-compatible HTTP service |

Install external-model support, copy the canonical mixed registry example, and
edit its placeholder paths:

```bash
source .venv/bin/activate
python -m pip install -e ".[gpu,external,dev]"
cp serving_models.example.json serving_models.local.json
```

The example contains a native Model B copy and SmolLM2 GGUF/Safetensors entries.
The server does not download weights. For the official SmolLM2 download,
GGUF inspection, registry validation, remote providers, streaming, security,
and compatibility limits, see
[`docs/USER_GUIDE.md#8-pretrained-models-and-local-serving`](docs/USER_GUIDE.md#8-pretrained-models-and-local-serving).

Start the localhost-only server on the documented default port:

```bash
MINI_LLM_BACKEND=cupy python -u -m apps.serve \
  --registry ./serving_models.local.json \
  --host 127.0.0.1 \
  --port 8000
```

Models load lazily. In another shell:

```bash
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "smollm2-360m-safetensors",
    "messages": [{"role": "user", "content": "Explain numerical stability briefly."}],
    "max_tokens": 128
  }'
```

IDE clients such as Zed can use `http://127.0.0.1:8000/v1` as a custom
OpenAI-compatible base URL and an ID returned by `/v1/models`.

Keep the default localhost bind. If access beyond localhost is intentional,
require `--api-key` or `MYLOCAL_LLM_API_KEY`, put TLS and network controls in
front of the service, and treat it as a development server rather than a
hardened multi-tenant deployment.

## Repository layout

```text
mini_llm/       models, kernels, training, inference, data, and checkpoints
mini_llm_eval/  shared generation evaluation, metrics, and reporting
apps/           inference, serving, benchmark, and selected data/training CLIs
ops/            deployment preflights; production launch paths are still pinned
devtools/       CPU regression runner and developer performance tools
research/       study-specific code, starting with Model B KV/attention
benchmarks/     versioned suite assets and evaluators not yet migrated
scripts/        pinned operational scripts and unmigrated tools
docs/           user guides, development log, and retained research artifacts
tests/          numerical, integration, checkpoint, and GPU regressions
```

See [`legacy/README.md`](legacy/README.md) for archived studies, examples, and local evidence.
See [`AGENTS.md`](AGENTS.md) for ownership rules, migration status, and the full
move map. Run the app commands as `python -m apps.inference` and `python -m apps.serve`.
`train_model.py` remains the production foundation training entry point.

Generated checkpoints, logs, token shards, downloaded weights, and benchmark
results are runtime state. Do not delete, relocate, repeatedly hash, or reuse
them as test outputs while a process may own them.

## Validation

Run the permanent bounded CPU gate:

```bash
MINI_LLM_BACKEND=numpy .venv/bin/python \
  -m devtools.ci.run_0103a_regressions \
  --mode cpu \
  --report /tmp/model_b_cpu_regressions.json
```

Run GPU tests only when no important training, inference, or serving process
owns the device. CPU correctness does not prove full-model GPU parity,
throughput, or memory headroom.

## Documentation

Each topic has one canonical owner:

- [`docs/CURRENT_BASELINE.md`](docs/CURRENT_BASELINE.md) — exact current model and pinned profile;
- [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) — installation and operational workflows;
- [`docs/MODEL_CENTERED_DEVELOPER_GUIDE.md`](docs/MODEL_CENTERED_DEVELOPER_GUIDE.md) — APIs, ownership, loading, execution, and HTTP semantics;
- [`docs/CHECKPOINT_COMPATIBILITY.md`](docs/CHECKPOINT_COMPATIBILITY.md) — resume, initialization, publication, and specialist binding;
- [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md) — tokenizer, shards, manifests, and Common Pile procedures;
- [`benchmarks/README.md`](benchmarks/README.md) — benchmark commands and result semantics;
- [`tests/README.md`](tests/README.md) — test selection and CPU/GPU safety;
- [`docs/FUTURE_DEVELOPMENT.md`](docs/FUTURE_DEVELOPMENT.md) — prioritized open cleanup and acceptance work; and
- [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md) — completed changes, validation, and negative results.

Start with [`docs/README.md`](docs/README.md) for the complete documentation map.
Do not add standalone patch-report Markdown files; record durable changes in the
development log.

## License

This repository is licensed under the GNU Lesser General Public License v3.0.
See [`LICENCE.TXT`](LICENCE.TXT).
