# Local hidden-state worker (Linux)

Launch a fresh subprocess from the checkout, with a published inactive snapshot and a **new** output directory under an existing trusted parent outside the checkpoint:

```sh
python -m devtools.diagnostics.lab_stream /snapshots/model_D --frozen \
  --tokens /scratch/ids.npy --output /scratch/probe1 --device cpu \
  --max-tokens 65536 --chunk-size 256 --ram-mib 16384 --output-mib 512 --seconds 14400
```

Replace `--tokens /scratch/ids.npy` with `--sample auto|natural|retrieval|synthetic` (choose one). Omitting both selects `auto`. Python accepts `sample=` instead of `tokens=`. Other shown arguments required. Optional `--expected-step INT` pins training step. For an approved idle CUDA device replace `--device cpu` with e.g. `--device cuda:1 --gpu-mib 8192` (logical ordinal after visibility masking; CuPy required, no CPU fallback). CPU requires zero GPU budget. These are illustrative budgets, not measured requirements. Python: `devtools.diagnostics.lab_stream.run(checkpoint, frozen_ack=True, tokens=..., output=..., device='cpu', max_tokens=..., chunk_size=..., ram_mib=..., output_mib=..., seconds=..., gpu_mib=0, expected_step=None, cancelled=lambda: False, progress=callback)` returns the manifest dict. Use a dedicated process: backend, device, allocator and inference policy are process state.

## GUI protocol

Read stdout JSON lines while draining stderr separately. Each saved chunk emits `{ "done": 256, "total": 1024, "chunks": 1 }` (cumulative token and chunk counts). Final line on success equals `manifest.json`. Exit 0 means success; SIGINT/SIGTERM request cancellation (130), other failures nonzero with stderr. Python raises `InterruptedError` on cancellation. Polling occurs between tokens and phases, not inside loading, kernels or writes. Never use progress as a commit signal. Ordinary failures remove the newly created directory; hard kills can leave partial data. Only consume a published manifest; never auto-delete or reuse existing paths.

Manifest v1 fields:

- `kind: "lab_stream"`, `version: 1`, `checkpoint`, `tokens` (absolute file path or null for built-ins), `step` (integer or null), `device`.
- `point: "final_norm"`, `dtype: "float32"`, `shape: [N,D]`, `chunk_size: C`, `chunks: ceil(N/C)`. Read relative files `00000.npy`, `00001.npy`, ... (`f'{i:05d}.npy'`, zero based), shape `[min(C,N-i*C),D]`, rows starting at token offset `i*C`. Use `np.load(..., mmap_mode='r', allow_pickle=False)`.
- `stats: {count, mean, std, rms, min, max}` over all N×D stored scalars, population std, float64 merged moments. No vocabulary scores, attention maps, training activations or layer histories.

- `trajectory`: at most 256 flat records `{token, stop, mean, std, rms, min, max}`. Zero-based half-open token ranges, same scalar reductions as `stats`, grouped by `ceil(chunks/256)` consecutive chunks including the tail.
- `sample.kind`: `tokens`, `natural`, `retrieval` or `synthetic`. Built-ins include `requested`; `query_token` and `evidence_token` are zero-based input starts, null evidence if outside the window. Expected continuation is metadata only, not appended or scored.

## Built-in inputs

`natural` requires local published v2 arrays and a matching native fast tokenizer (canonical serialized tokenizer hash, not just vocabulary size). The benchmark's `load_corpus` validates standard_v2 LongFantasy assets. `window` uses width 1, no BOS, largest benchmark context from 512 through 65536 fitting both limits. In *The Haunted Woman* (`pga-haunted-woman`), block 77952, the five-token cue ending “Five minutes” precedes “later” at document offsets 53418 and 78053. The latter is the held-out target; use at least 32768 for both occurrences. `sample` records document, URL, hashes, window start, absolute target and earlier positions, cue and expected token. This is a repeated phrase in the natural next-token benchmark, **not** a case from the separate synthetic retrieval suite. Hidden activations establish neither prediction nor retrieval success.

`--sample retrieval` explicitly constructs the published `benchmarks.long_retrieval_0097` `archive_00` case (Orion, repeat 0, no phase padding). It selects the largest progressive-suite distance (1000, 4000, 8000, 16000, 24000 or 32000) that fits **in addition to the fact** under both limits. It does not pad to the limit. The worker verifies the encoded fact `[0, fact_end)`, answer at `evidence_token`, query `[query_token, N)` and single-token continuation `expected_id` for `expected` with a leading space. `distance = N - fact_end`, not the gap between markers. Insufficient space or incompatible fast tokenizer fails without fallback. `sample` includes task path, bank version and `tasks_sha256`, `task_id`, project, repeat, lead tokens, fact and query text, canonical `tokenizer_hash`, and `input_sha256` of little-endian int32 IDs. This is one diagnostic input, not a suite run: no logits, ranks, accuracy or inference of retrieval success.

`auto` tries natural first and reports `sample.fallback_reason` on unavailable/incompatible assets or short context. `natural` fails instead. `synthetic` bypasses corpus selection: fill the smaller of context and token limit with ID 3, place `[1,2]` at `(N-4)//4`, end with key 1 (expected 2). Requires at least four positions and four vocabulary entries. No external sample assets, network or text encoding required; the native checkpoint loader still requires its tokenizer. No mode retries failed inference.

## Bounds and scope

Trusted integer NPY `[N]` or `[1,N]`, one continuous sequence without EOS resets; no truncation. `1 <= C <= max_tokens <= 65536`; N must fit both max_tokens and configured context. Fixed-depth native Model D and dense matrix-pool B only. Reference-policy incremental `decode_one` keeps history across chunk files; the worker replaces the projection with an identity and avoids graph replay. One token per call can be slow. No sequence-square attention is requested. Chunk size controls staging and disk layout, not cache horizon. At 65536×1024 the rows alone take 256 MiB plus headers and manifest.

Output budget covers file bytes, not filesystem blocks; preflight reserves header and manifest overhead. Memory admission estimates FP32 weights and chunk workspace, not exact loader copies, cache growth or runtime scratch. RAM is a sampled Linux process peak RSS check, **not** a hard allocation cap. GPU budget limits the default CuPy pool, not driver, libraries or other allocators. Use OS isolation for hard limits. Time is cooperative wall time. `model_health.frozen` checks existing locks, visible trainers and state drift; it cannot guarantee immutability. Keep inputs frozen and output private (activations can reveal input). The short CPU Model D fixture compares incremental hidden-state readouts against ordinary decode. Model B, CUDA, production weights and production-size 65K memory are not validated.

## Full-length CPU smoke check

On 2026-12-21, a temporary random native Model D checkpoint used `tests.test_model_d._tiny()` with `context_length=65536`, `n_layers=1`, `dtype='float32'`, `dual_resolution.max_blocks=32768` (block size 2), width 24 and RNG seed 19. Input `np.arange(65536,dtype=np.int32)%37`, NumPy with one OpenBLAS thread, chunk size 257, limits 2048 MiB RSS / 12 MiB output / 155 seconds. All 65,536 rows were stored in 256 chunks. Independent float64 reductions of the concatenated array matched streaming mean, population standard deviation, RMS, min and max at `atol=rtol=1e-12` (RMS 0.9987568163522245). The final partial chunk is included. This verifies length handling and aggregation, not full-length decoder parity or quality. No production assets were used.
