# Legacy training studies and artifacts

This archive preserves older-model training work for historical reproduction. It is not a production launch recommendation. External-model inference, serving, and native-engine development are separate and do not belong here. Use these paths directly from the repository root. No forwarding files or symlinks were left at the former locations.

| Location | Contents |
| --- | --- |
| `research/` | Block proposal (including the 0080I evaluation adapter), predictive refinement, and probability fusion |
| `docs/` | Historical training reports, including the 0080 research paper |
| `examples/` and `devtools/perf/` | Historical training and inspection demos, and training performance scripts |
| `logs/`, `benchmarks/results/`, `tokenizers/` | Git-ignored local evidence: pre-Model-B training runs, evaluations of those runs, and older tokenizer assets |

The follow-up log pass grouped 29 files under `logs/wide-500m-optimizer/`, `logs/early-training-profiles/`, `logs/memory-training/`, and `logs/shadow-training/`. The memory-training CSV and its sidecars stay together; the shadow metrics match the schema of the archived 0073G trials without being assigned to a specific trial. `logs/older-training-log-relocation.csv` records original paths, archive paths, sizes, and SHA-256 checksums.

Historical result manifests, source hashes, and captured command lines still describe the original run. They may refer to old paths or require local inputs not present in this checkout; do not rewrite them to imply a run used the relocated code. Archive moves do not free disk space on the same filesystem.

The pre-Model-B direct/full-history results moved from root `benchmarks/results/` to `legacy/benchmarks/results/` with their filenames and contents unchanged: `direct_full_history_training_speed_5080.json`, `direct_full_history_training_speed_5080_production_flags.json`, `0101_full8_block_backward_parity.json`, and `0101_full8_production_settling_optimization.json`.

## What remains outside the archive

- Model B training entry points, checkpoints and rollback state, active training inputs, operation profiles, the production suite and its definitions, and Model B studies under [`research/`](../research/).
- External-model inference and serving: Qwen4Exp/Strata, Qwen3Next, native-engine research, GGUF tooling, and their reports and results remain in their existing areas. Shared library APIs, checkpoint readers, portable benchmark and inference interfaces, and maintained tests stay outside the archive. Some regression tests intentionally import historical tools directly; keep one pytest collection root.
- Published benchmark configurations and task banks. These are versioned inputs, not completed outputs, and published paths and content are kept stable for replay and exact resume.
- Logs and data whose producer or dependency is ambiguous, including shared failure captures and GPU diagnostics. Classify them before any later relocation. An ignored path is not permission to delete it.
- `token_shards_coding_instruction_32k/` is a standalone experimental training input, not a result from an older model. Keep it in place pending a separate storage decision. The loader finds the shards by relative paths, but the manifest also records an absolute `source_paths` entry under its current location.
