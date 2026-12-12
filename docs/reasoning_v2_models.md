# Reasoning V2: base HF model inventory and offline adapters

## Actual state of this handoff

Implementation and mocked CPU adapter tests are complete. **Acquisition is blocked, not complete. No base checkpoint weights were downloaded, no resolved acquisition manifest was written, and no real-model comparison was run.**

The existing sibling file `SmolLM2-360M-Instruct-F16.gguf` is not a base model, is not an input to this code, and was not overwritten or modified. The filesystem reported 327 GB available. No GPU job was launched.

Only these owned source/documentation files were changed:

- `benchmarks/compare_foundation_hf.py`
- `benchmarks/reasoning_v2/models.py`
- `tests/test_reasoning_v2_models.py`
- `docs/reasoning_v2_models.md`

The evaluator, scheduler/live suite, task banks and population implementation were not edited. Existing concurrent changes in those files were preserved.

## Dependencies and blockers observed

`pyproject.toml` already declares `huggingface_hub>=0.27` and `safetensors>=0.4` in the `external` extra, but does not declare Torch or Transformers. It was not edited.

- `.venv`: Hub, safetensors and pytest importable; Torch and Transformers initially absent.
- `.venv-0089b-torch`: Torch `2.14.1+cu130` imports; Transformers absent. Tests imported this environment's Torch through `PYTHONPATH` while using `.venv`'s pytest.
- `.venv-rocm`: Torch import fails with `ImportError: libroctx64.so.4: cannot open shared object file`.
- Attempts to install Transformers in the existing environments timed out (120 s and 60 s). Offline installation returned `No matching distribution found for transformers<5,>=4.51`. Do not assume either attempted installation completed.
- `create_directory('/home/lucka/Documents/my_local_LLM/pretrained_models/reasoning_v2')` returned **`Path to create was outside the project`**. No alternative write mechanism was used to bypass that refusal. Add the sibling store as an allowed writable workspace location before acquisition.
- The initial terminal `HfApi.model_info` calls succeeded for all eight IDs below. Subsequent terminal refs/card/config requests timed out at their outer 15–40 s bounds, including a config probe with an explicit 5 s read timeout. The `fetch` tool could independently retrieve public Hub refs/cards/configs. A working fetch route is not proof that a terminal weight transfer works.

The next useful acquisition experiment is one `resolve --model pythia-410m` command after sibling write permission and terminal Hub connectivity are available. Do not start a large batch to diagnose this connectivity issue.

For a CPU inference environment, install a platform-appropriate Torch build, `transformers>=4.51,<5`, `huggingface_hub>=0.27`, safetensors, and pytest. Torch >=2.6 is recommended/required by current Transformers security checks when loading the old Pythia `.bin` checkpoints. Safetensors is preferred automatically when published. No training or Accelerate/device-map dependency is needed by the new local loader.

## Live Hub research

All eight exact IDs resolved through the Hub API and their `cardData.license` was **`apache-2.0`**. These are observations from this task, not promises that mutable `main` refs will remain unchanged. The resolver repeats verification and pins exact commits before any weight download.

| Priority | Repository | Observed main commit | Architecture | Native context | Config vocabulary |
|---|---|---|---|---:|---:|
| required | `EleutherAI/pythia-160m` | `50f5173d932e8e61f858120bcb800b97af589f46` | GPTNeoXForCausalLM | 2,048 | 50,304 |
| required | `EleutherAI/pythia-410m` | `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` | GPTNeoXForCausalLM | 2,048 | 50,304 |
| required | `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | LlamaForCausalLM | 8,192 | 49,152 |
| required | `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | LlamaForCausalLM | 8,192 | 49,152 |
| required | `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | Qwen2ForCausalLM | 32,768 | 151,936 |
| secondary | `allenai/OLMo-2-0425-1B` | `a1847dff35000b4271fa70afc5db10fd29fedbdf` | Olmo2ForCausalLM | 4,096 | 100,352 |
| secondary | `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | LlamaForCausalLM | 8,192 | 49,152 |
| secondary | `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` | Qwen2ForCausalLM | 131,072 | 151,936 |

The OLMo namespace is **allenai**, not an unqualified model ID. Config values, not family-wide marketing context claims, determine supported horizons. Qwen's 0.5B config has 32K positions even though the family card discusses up to 128K.

API/source routes researched:

- `https://huggingface.co/api/models/{repo}`: ID, main commit, license card metadata.
- `https://huggingface.co/api/models/{repo}/refs`: Pythia available branch names and target commits (both sizes checked using fetch).
- `https://huggingface.co/{repo}/raw/{commit}/config.json`: native architecture/context/vocabulary; pinned configs retrieved for both Pythias, OLMo, SmolLM2-360M/1.7B and Qwen-1.5B. SmolLM2-135M and Qwen-0.5B configs were retrieved at main after recording its commit.
- The resolver additionally uses `api/models/{repo}/revision/{commit}?blobs=true` for pinned file sizes, LFS checksums and git blob hashes. This end-to-end resolver path has **not** completed against the live network here.

Pinned base/training evidence:

- [Pythia card and training procedure](https://huggingface.co/EleutherAI/pythia-410m/blob/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f/README.md): explicitly not downstream fine-tuned; total parameters 162,322,944 / 405,334,016 for the two sizes.
- [SmolLM2-135M card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/README.md): distinguishes base from instruct, reports **2T** pretraining tokens (rounded published claim, not an exact step counter).
- [Qwen-0.5B card](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/README.md): explicitly says base model/pretraining; reports rounded 0.49B parameters. Exact training exposure is not stated on this card.
- [OLMo-1B card](https://huggingface.co/allenai/OLMo-2-0425-1B/blob/a1847dff35000b4271fa70afc5db10fd29fedbdf/README.md): separates base/SFT/DPO/Instruct; reports stage 1 approximately **4T** and stage 2 **50B**, with one ingredient, no merging for 1B. The card also describes stage-1 data as 3.9T: these are rounded/source-dependent claims, not a verified exact 4.05T counter.

The automatic manifest deliberately leaves non-Pythia exposure unknown rather than fabricating an exact token count from rounded/family claims. The researched rounded claims above are **not automatically imported** into its `actual_tokens`. SmolLM2-360M/1.7B and Qwen-1.5B exact training exposure remains unverified here. Exposure-matched conclusions require additional model-specific source verification.

## Pythia milestones: requested versus actual

The pinned Pythia card documents **2,097,152 tokens per optimizer step**, checkpoints every 1,000 steps after step512, final step143000, and final 299,892,736,000 tokens. This is the retrained/current suite, not the older v0 batch-size convention.

Both sizes' live refs include the following nearest available milestones. Differences are **actual minus requested**, not a claim of exact matching:

| Requested tokens | Ref | Actual tokens | Difference |
|---:|---|---:|---:|
| 10,000,000,000 | step5000 | 10,485,760,000 | +485,760,000 |
| 25,000,000,000 | step12000 | 25,165,824,000 | +165,824,000 |
| 50,000,000,000 | step24000 | 50,331,648,000 | +331,648,000 |
| 100,000,000,000 | step48000 | 100,663,296,000 | +663,296,000 |
| final (no requested budget) | step143000 | 299,892,736,000 | not applicable |

| Ref | pythia-160m commit | pythia-410m commit |
|---|---|---|
| step5000 | `37f757103d785d3a314240c71e57cbe2408113e5` | `4eecbaebb4033b699fa6ad40f614a035285968c6` |
| step12000 | `8966908f744a05b888ac84ec098afec1467b4a95` | `63a91dd7ed47abd8934276368a6b3250d8e8d916` |
| step24000 | `0e42df784fc5743c2dde2746cff22153b9034850` | `b67e8cedf0725aa349effead8805838db9266721` |
| step48000 | `b4a0a404a63aa5946fbae0fc469426f685b1977b` | `14e4a927ed93cab99c654d1ba024da8271039354` |
| step143000 | `b56d9bee36300031aeea723b73c4d62ac7fa71a2` | `bba6a464f54bbf08fc174cfb351d9794d58af21d` |

The resolver selects nearest milestones from available refs rather than assuming branch names exist. It selects only five refs per Pythia size, not all 154. `main` and `step143000` have different commit IDs but the publisher documents the same final checkpoint; only the final step ref is inventoried, avoiding duplicate final downloads. **Download 410M step24000 first.**

## CLI and manifest contract

Run from the `MyLocal_LLM` repository root. Default storage is strictly the sibling `/home/lucka/Documents/my_local_LLM/pretrained_models`; arbitrary alternate download roots are rejected.

After write permission is available, these commands resolve metadata and download a bounded explicit selection (they were **not successfully executed here**):

```sh
# First connectivity/acquisition check: five metadata-only Pythia refs.
.venv/bin/python -m benchmarks.reasoning_v2.models resolve --model pythia-410m --timeout 10

# Priority: ~50B exposure checkpoint. No automatic all-model downloads.
HF_HUB_DOWNLOAD_TIMEOUT=20 HF_HUB_ETAG_TIMEOUT=15 \
.venv/bin/python -m benchmarks.reasoning_v2.models download \
  --model pythia-410m-step24000 --max-gb 2

# Resolve the other required families, still metadata-only.
.venv/bin/python -m benchmarks.reasoning_v2.models resolve \
  --model pythia-160m --model smollm2-135m --model smollm2-360m --model qwen2.5-0.5b

HF_HUB_DOWNLOAD_TIMEOUT=20 HF_HUB_ETAG_TIMEOUT=15 \
.venv/bin/python -m benchmarks.reasoning_v2.models download \
  --model pythia-160m-step143000 --model pythia-410m-step143000 \
  --model smollm2-135m --model smollm2-360m --model qwen2.5-0.5b --max-gb 6

.venv/bin/python -m benchmarks.reasoning_v2.models verify \
  --manifest /home/lucka/Documents/my_local_LLM/pretrained_models/reasoning_v2/manifest.json
```

Use an outer process/job timeout as well: HTTP timeouts do not bound an entire multi-file command or an OS DNS stall. Download calls use Hub partial-file resume; repeat the same command after interruption. Hub/network retries may outlast an individual request timeout. Public metadata/download requests contact Hugging Face/CDN infrastructure; no inference prompts are uploaded, no paid inference API is used.

Default `resolve` with no `--model` researches all eight families; secondary families are not downloaded implicitly. Download selection uses exact manifest IDs, including the step suffix for Pythia. `--max-gb` checks the **total** selected published file bytes (decimal GB), not a per-file allowance. It does not measure filesystem free space or expanded FP32 runtime RAM.

Manifest format `reasoning_v2_base_hf_v1` records exact repository/ref/commit, license and source, config plus SHA256, architecture/native context/vocabulary/BOS/EOS, selected tokenizer files and policy, actual parameters from Hub safetensors metadata or the published Pythia table (otherwise null), training exposure/confidence/step/requested/actual/difference, local path, per-file hashes and download status. No config hashes are fabricated in this handoff: they will be computed from actual downloaded metadata bytes by `resolve`.

Files are stored as `reasoning_v2/{id}/{commit}/...`. Only one standard weight format is selected: safetensors preferred, otherwise `pytorch_model.bin`. Standard tokenizer/config/license/card files are included; GGUF, optimizer, ONNX and duplicate weight formats are excluded. Hub `local_dir` stores both model bytes and recoverable download metadata in the sibling, not an additional global-cache snapshot. Identical files across distinct training steps are not content-address deduplicated; avoid downloading unneeded milestones. Selected weight shards are bounded to 32.

Statuses: `resolved_not_downloaded` → `downloading` → `complete`, or `partial_or_failed` with an error. A hard kill can leave `downloading`; rerun to recover. Manifest writes are atomic after each model; the underlying Hub downloader owns per-file resume metadata. Do not run concurrent resolve/download writers against one manifest. An existing completed entry is preserved on re-resolution at the same commit. Offline integrity verification checks selected file sizes and hashes; downloads check published LFS SHA256 or git blob identity and record local SHA256. No incomplete checkpoint is accepted through the manifest runner.

## Local inference and frozen tiers

The new entry point reuses `LiveBenchmarkScheduler.run_selected` without editing scheduler/evaluator/population code. Its active-job guard accepts both `reasoning_v2_pilot` and `reasoning_v2`; empty suites and unrelated benchmark types remain rejected. The caller supplies a frozen suite; optional `--tier fast|standard|full|unseen` requires that tier's IDs already exist in its bank. No bank generation, task rewriting, shortening, or synthetic replacement is performed.

After the parent validates the evaluator, use one of the actual standalone configs below. A local path (`--model-path` instead of `--manifest`/`--model`) is an explicit caller provenance assertion: it is not independently certified as base or pinned unless selected through a verified manifest. The existing pilot suite can be used without `--tier`; it is not the final fast tier. **Do not execute full comparisons yet.**

Reproduction from the repository root, **only after** a complete pinned manifest/checkpoint and working Torch/Transformers environment are available (these commands were not run):

```sh
# Fast and standard dispatch use the tiers already frozen in each config.
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.models run \
  --manifest /home/lucka/Documents/my_local_LLM/pretrained_models/reasoning_v2/manifest.json \
  --model pythia-410m-step24000 --device cpu \
  --suite benchmarks/configs/reasoning_v2_fast.json \
  --output-root benchmarks/results/hf_pythia410_step24000_raw_v1_fast

MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.models run \
  --manifest /home/lucka/Documents/my_local_LLM/pretrained_models/reasoning_v2/manifest.json \
  --model pythia-410m-step24000 --device cpu \
  --suite benchmarks/configs/reasoning_v2_standard.json \
  --output-root benchmarks/results/hf_pythia410_step24000_raw_v1_standard

# Full-model suite for the parent to run once the evaluator is ready.
MINI_LLM_BACKEND=numpy .venv/bin/python -m benchmarks.reasoning_v2.models run \
  --manifest /home/lucka/Documents/my_local_LLM/pretrained_models/reasoning_v2/manifest.json \
  --model pythia-410m-step24000 --device cpu \
  --suite benchmarks/configs/reasoning_v2_full.json \
  --output-root benchmarks/results/hf_pythia410_step24000_raw_v1_full
```

All three standalone configs request 2048 context tokens; this fits Pythia's configured native horizon. Individual over-budget prompts still fail rather than being truncated. Reasoning runs use their own raw-policy output directories and must not reuse historical foundation outputs. The foundation runner itself retains its original tokenization semantics and suite identity.

Config, tokenizer and weights load with `local_files_only=True, trust_remote_code=False`. The model path must exist locally; no remote ID fallback or custom model code is allowed. CPU/FP32 is the default, including for BF16/FP16 source weights. This uses more RAM than the on-disk weights. CUDA is opt-in, not a training path, and has not been validated here.

**Raw completion is opt-in for reasoning only.** `models.load_local` explicitly constructs `HFModelAdapter(..., raw_completion=True)`. Only this path wraps the native tokenizer with `HFTokenizerAdapter`: generation and scoring use **no automatic BOS/EOS and no chat template**, with identical prompt IDs. Candidate continuation boundary behavior remains the evaluator's existing joined-if-prefix-stable/otherwise-separate policy. This is a deliberate reasoning protocol, not a claim of native-chat or publisher benchmark parity. Reasoning `hf_model.json` records `tokenizer_policy = raw_completion_no_auto_bos_eos_no_chat_template` and `tokenizer_policy_version = hf_raw_completion_v1`.

**Legacy foundation behavior is restored, not merely labeled incompatible.** `HFModelAdapter` defaults to `raw_completion=False` and retains the exact tokenizer object passed to it. `HFGenerator` then uses `add_special_tokens=True`, as before; scoring uses the original tokenizer's bare `encode()` behavior. `run_hf_model` passes the unwrapped tokenizer to the adapter and scheduler, and pad-token assignment operates on the original tokenizer. The original derived suite name `foundation_capabilities_0097_cross_model_1024` and manifest format `foundation_cross_model_1024_v1` are restored; the previously added raw-policy field is absent from foundation manifests. This supersedes the earlier incompatible-foundation-policy guidance. Tests verify exact legacy scorer result equality for a BOS-sensitive model, BOS-added legacy generator/scorer prompt parity, and raw reasoning parity only when opted in. They retain the assertion that raw versus BOS-sensitive scoring can differ, demonstrating why raw behavior must not become a legacy default.

Context limits are strict: prompt plus requested generation must fit, empty encoded prompts fail, and stateless scoring never truncates. An empty raw reasoning prompt fails; a legacy empty text prompt that encodes to BOS remains accepted. The existing foundation comparison retains its 1024 cap; the new runner accepts the frozen suite's requested horizon only if the model natively supports it. Generation preserves CPU and the selected CUDA device's Torch RNG state using `fork_rng`; the local weight loader also guards Torch CPU initialization RNG. Greedy and sampling do not leave a new global seed behind. Native NumPy/CuPy scorer behavior is unchanged.

Run output adds `hf_model.json` with local config hash, manifest entry, actual loaded parameter count, tokenizer policy, dtype and device, alongside a resolved suite and the existing scheduler's results. Unknown exposure uses numeric zero only as the scheduler API's required placeholder, with explicitly unknown provenance; it is not evidence of zero pretraining. For unpublished local model paths, config identity alone does not identify weights: use a verified pinned manifest for trustworthy cross-checkpoint resume/provenance.

## Validation and verified state

After the localized follow-up restoring legacy defaults and restricting raw completion to the reasoning loader's explicit opt-in, this exact command passed:

```sh
MINI_LLM_BACKEND=numpy \
PYTHONPATH=.venv-0089b-torch/lib/python3.12/site-packages \
.venv/bin/python -m pytest -q tests/test_reasoning_v2_models.py
# 16 passed, 1 skipped
```

Verified files: `benchmarks/compare_foundation_hf.py`, `benchmarks/reasoning_v2/models.py`, and `tests/test_reasoning_v2_models.py`. Tests cover root restriction, nearest available Pythia milestones, duplicate-format exclusion, local corruption detection, explicit BOS policy, mocked offline factory flags/context, model-load RNG guard, generated/scored prompt token parity, greedy argmax parity, generation RNG preservation, and strict no-truncation/error behavior. Integration tests invoke the actual `run_suite` with the repository's pilot/fast/standard/full configs, mock only loading and the scheduler, and assert unchanged suite dispatch, requested horizon, resolved output, and checkpoint/provenance arguments. Additional coverage rejects empty/unrelated suites, verifies legacy scorer result equality and the restored foundation CLI dry-run manifest/suite identity, and invokes the actual `run_hf_model` with mocked HF factories/scheduler to confirm unwrapped tokenizer identity, original pad-token assignment, and BOS-added generation. The generation/scoring parity test covers both default legacy and explicit raw modes; the loader test verifies that reasoning alone opts in.

A real random standard GPT-2/tokenizer save/load/greedy parity test is included, but **skipped because Transformers is unavailable**. No downloaded tiny model, real pretrained model, CUDA parity, live acquisition end-to-end test, or full scheduler/model comparison has passed here. Mock tests do not establish those results.

`python -m py_compile` completed successfully for the three Python files, and the CLI `--help` completed successfully. The initial test run was `1 failed, 6 passed, 1 skipped` due only to the default path resolving one directory too high; one expression was corrected and the exact test command rerun successfully. That established the earlier 7-pass state. The subsequent user-requested integration follow-up made only localized edits, preserved the existing tests, and passed all 14 tests on its first run (one optional real-model test still skipped). The later legacy-preservation request superseded the temporary foundation v2/raw-policy change: localized edits restored v1/original suite identity and legacy tokenizer semantics, made raw completion opt-in, and passed 16 tests on the first run (one real-model test skipped). No implementation rewrite, installation/download retry, network request, or refused out-of-project write was attempted in either follow-up. Acquisition remains blocked for the parent by the previously recorded write-permission, terminal-network, and dependency issues.
