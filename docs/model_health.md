# Model B and D diagnostic laboratory

Run from the repository root. This is an offline developer tool, not a training callback. Every command creates a **new** directory containing `index.html` (standalone, no server) and `report.json` (schema 1). Keep outputs out of checkpoints. `devtools/diagnostics/artifacts/` is ignored. Reports contain local paths and hashes; review them before sharing.

## Qt desktop

From the checkout, install the optional binding once (`.venv/bin/python -m pip install 'PySide6-Essentials>=6.7,<7'` or the `lab` extra). Launch with:

```sh
.venv/bin/python -m devtools.diagnostics.model_gui
```

The library opens the newest `devtools/diagnostics/artifacts/*/report.json`. Pass a report path on launch or use **Open report** (`Ctrl+O`) for other locations. **New analysis** (`Ctrl+N`) runs a log, frozen snapshot or timeline job in a separate CPU process. Results are timestamped under `artifacts/`. Cancel stops only the child diagnostic, never training. Log reports are snapshots: run a new scan to update. For a timeline, drag reports into ascending step order. For snapshots, enter ablation requests separated by commas; `+` combines components within one trial.

Use **Research** (`Ctrl+R`) or **Capture** directly, and `Alt+1` / `Alt+2` / `Alt+3` for training, checkpoints and benchmarks. `Ctrl+B` toggles the searchable library. `Ctrl+F` focuses the data filter (or library when no report is displayed). In chat, `Ctrl+Enter` submits the prompt.

Select **Visual report** in the library to render the displayed data as a new offline `artifacts/visual-*.html` file and open it in your browser. This also works for older JSON reports and capture manifests. No weights are loaded. **Show report folder** opens the original result location. Read chart and section captions and hover table headers for measurement definitions where available.

- Select a metric, hover to inspect a sample, scroll over the chart to zoom, and double-click or choose **Reset** to restore the selected range. **Expand** gives the chart the full results area. With the plot focused use ← / → to inspect neighboring observations and Escape to reset.
- Click a point to open its source table and select the matching record. Chart order follows the report, not the filtered table. A filter hiding the selected row is cleared. Lines represent ordered samples; separate markers compare categories. Causal whiskers represent the reported pointwise paired 95% interval, not a multiple-comparison correction.
- Compact maps show CKA on a fixed 0–1 scale, or RMS/energy from zero to the reported maximum. The CKA view mirrors the saved upper triangle; layer 0 is the first block input. Hover for full values. An unavailable cell is not zero. Select **Values** to switch to a sortable, filterable numeric table.

The UI uses the CLI's limits and safety checks described below. Headless validation: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q tests/test_model_gui.py`.

**Chat → Checkpoint**: choose a native checkpoint folder, enter a prompt and select Generate. The Lab automatically loads a private copy before CPU or GPU inference. Raw prompts are independent by default. Check **Conversation** to replay completed conversation turns as `User:` / `Assistant:` text before each new message. Raw prompts are not added to that history. The worker rebuilds context each turn and stops at a generated newline followed by `User:`. It omits oldest whole turns to reserve output space. **Clear conversation** or changing checkpoints resets history; unloading the worker does not. This is prompt formatting, not instruction tuning. CPU (NumPy) and Greedy are defaults. GPU (CuPy) uses the first visible GPU; check it is idle before generating. Inference settings control CPU thread limits, temperature, Top-K or Top-P cutoff, seed (−1 for Random) and weight retention. Device/thread changes unload the worker; sampling changes reuse weights. Uncheck Keep model loaded to release weights after each prompt. First-token latency runs from the start of generation through sampling the first output token. Tokens/s includes prompt processing and streaming, excluding checkpoint loading. An immediate EOS has no first output token. A report step mismatch blocks loading. **Local server** is a separate, optional conversation and receives no checkpoint prompts automatically.

### Local server Lab agent

**Chat** opens on **Local server**. Local chat defaults to port 8095. After connecting, use **Server settings** to change the port or model. Enter or Ctrl+Enter sends; Shift+Enter inserts a newline. During a request the timer shows elapsed time across tool calls. **Expand** opens the latest formatted answer in a larger window with zoom; **Copy** copies the original Markdown. Model HTML and remote resources are disabled. Model Lab sends the full conversation without setting a completion or reasoning token budget. The server determines context and generation limits. Replies appear when generation finishes; there is no chat inactivity timeout. **Stop** cancels the client request. If the server signals a length limit or returns no final text, the chat flags the incomplete response, preserves any partial answer and restores the prompt without executing actions. The existing `MYLOCAL_LLM_API_KEY` is sent only to port 8000.

Open **Chat → Local server**, enter the port of a trusted OpenAI-compatible server, connect and select an instruction-following model. No checkpoint is required. Enable **Lab agent** to share current workspace labels, metric notes, summary cards, sampled numerical table rows (including the selected row), component labels and chart values. The server may forward messages. Chat history can include earlier analyses; clear it when changing subjects. Ordinary server chat remains separate and switching modes clears history.

**Tools & navigation** is enabled automatically with **Lab agent**. It executes read-only discovery, measurements and navigation, then returns observations to the model in the same investigation. Uncheck it for **review-only mode**: proposed actions require **Apply**, and setup only opens a form. The chat explicitly labels that restricted mode. Neither mode permits arbitrary shell commands or unreviewed costly studies. Samples are sparse, unfiltered and indexed in report order, not sufficient for extrema or significance claims. Always check the underlying measurements.

#### Private background exploration

With **Lab agent → Tools & navigation**, **Pin current report** assigns a session ID (`R1`, `R2`, …) to the displayed training, snapshot, timeline or capture result. Up to four distinct reports can be retained at once. Canonical source paths are deduplicated: inspecting or pinning the same source selects its existing frozen reference without replacing its measurements or cursor, even if the file has since changed. Use `unpin R#` before rereading changed data. Unpinning removes only the private reference, never a report file or RAM model snapshot. Retired IDs are not reused, so old citations cannot silently identify a different report. The first question pins an available completed report, but a report is not required to discover checkpoints or browse the library. To compare, open another report and pin it too. Ask, for example, “Compare R1 and R2 branch scale and tensor RMS. Cite rows and explain what is not comparable.” Each pinned report retains its own table, chart and menu position. Live refresh and switching your own report do not change a pin. Clear to release retained report data and start over.

Use `checkpoints` to discover checkpoint directory names and saved steps, then `load NAME` to snapshot the selected published checkpoint. No model name is hardcoded. `load R1` also requests a private, read-only RAM copy of the published checkpoint referenced by a pinned report. Only checkpoint paths under repository `checkpoints/` are accepted; optimizer state is not copied. The report step is historical, so the loaded source's current step is verified and returned after capture. This loads weights; it does not train or modify them. Private exploration advertises a single OpenAI-compatible `lab_query` function. The client checks every action against its read-only commands and current navigation choices, processes batches sequentially and returns results by call ID. Unsupported commands are logged and returned as errors; a repeated identical protocol rejection stops the investigation. Text JSON actions remain supported, with a fallback when the server explicitly rejects tools (HTTP 400/422). Ordinary chat and reviewed mode do not advertise functions.

Private exploration has no per-question request limit. The agent decides when to finish. Longer investigations accumulate context and may reach the server's context limit. The chat logs navigation; **Stop** interrupts the active investigation. Closing the dock does not stop exploration. Each request can share samples from previously visited views in this question with the selected server. `library` reads a bounded metadata catalog of up to 128 saved reports already available in the application, outside the GUI event loop. Entries include study, step, model family, example ID and saved input/replay fingerprints where present, plus an existing `pinned_as` reference. Reads are capped at 4 MiB per report and 32 MiB in total; unavailable entries are labeled rather than loading weights or referenced assets. Library `L#` IDs are stable within the chat session and denote files, not queryable pins: `inspect L1` returns an `R#` reference. Repeated inspection reuses that reference; if four unique reports are retained, the error lists `unpin R#` recovery actions. `show table` and `show chart` display the selected private report/view in the main window. `workspace training`, `workspace checkpoints` and `workspace benchmarks` change the visible workspace. Other report navigation remains private. Observations and show-action results include `displayed_view` with the actual foreground workspace, pinned report reference where known, recorded step, table and chart. A private `open`, `table` or `chart` selection does not imply it has been displayed. Menu pages summarize available choices but do not limit valid navigation: existing tables/charts and previously visited reports remain selectable. These tools do not accept arbitrary filesystem paths. Loaded checkpoint identity is reported separately from historical analysis identity: loading newer weights does not regenerate old measurements. Application actions such as `library` can be revisited. Identical completed measurement queries reuse their recorded result within an investigation rather than aborting the answer; the chat labels cached results. Checkpoint discovery/loading and weight queries are not cached by this mechanism. Study execution still needs human approval. Private exploration uses report-order samples and local queries, not your foreground filters, zoom or sorting. IDs denote pinned reports, not independently verified model identities.

**Private analysis tools.** Try “Find the five largest branch input RMS values in R1, inspect the winning row and explain the units”, “Correlate branch input and output RMS using all complete pairs” or “Compare R1 and R2 branches by component and report missing pairs”. The chat shows local results separately from model prose. Results and selected row measurements go to the same server. Each tool costs one navigation step. The model must choose a tool; verify a **Lab result** before trusting numerical claims.

The local Python API is `devtools.diagnostics.lab_agent_tools.query(workspace.reports, command)`. `provenance R1` returns allowlisted report identity, example metadata, token shape/hash, study options and recorded replay/input fingerprints, without rehashing a checkpoint or loading a model. It explicitly distinguishes unknown, absent and invalid fields; equal steps or shapes do not establish matching inputs. Wrong library IDs get an `inspect L#` recovery hint, and query errors are not cached as successful measurements. `find R1 all`, `columns R1 branches`, `explain R1 branches input_rms` and `rows R1 branches 0` discover tables, numeric coverage, definitions and up to five rows (first 12 shareable fields each). `stats R1 branches input_rms` uses finite values, float64 population SD and linear percentiles. `rank R1 branches input_rms high` accepts high, low or abs. `correlate R1 branches input_rms output_rms` computes descriptive Pearson correlation on complete pairs, not significance. `compare R1 R2 branches input_rms component` computes second minus first on unique keys; use comma-separated keys for repeated positions. Missing keys, duplicate identities, incompatible report kinds/studies or known conflicting prediction token hashes (except tensors) block comparison. Missing hashes are not verification. Verify architectural correspondence and task settings independently. The scan budget is 250,000 rows per table, not a truncated sample. No expressions, arbitrary paths or shell calls are accepted.

#### Extended research tools

Private exploration can also request these local commands. These are agent action strings; ask the chat in ordinary language.

- `group R1 branches input_rms operator` separates component families. `filter R1 branches input_rms operator eq attention` restricts the summary. Numeric predicates: `eq ne lt le gt ge`. Group results are limited to 32 groups.
- `changepoint R1 history train_loss` searches for a single least-squares change in mean in **report order**. This exploratory split is not a significance test or evidence of a cause.
- `bootstrap R1 R2 TABLE FIELD KEY` estimates a percentile 95% interval for the mean paired change. `permutation` uses two-sided sign flips. Both use seed 0, 4,096 draws and at most 32 million sampled values. Require independent sampling units and, for sign flips, exchangeability under the null. Do not treat layers, adjacent tokens or related variants as independent cases. `adjust R1 TABLE P_FIELD holm` takes a complete prespecified family of finite p-values; alternatives are `bonferroni` and `bh` (FDR under independence or positive dependence). Inspect effect sizes as well as corrected p-values.
- `plot R1 branches row input_rms` or `plot R1 branches input_rms output_rms` adds an SVG scatter plot to the report draft. Up to 128 finite pairs, evenly sampled in source order; extrema may be absent.
- `design causal 0,3,42` or `design geometry default` prepares a study proposal using a built-in example or exact cases. Review the plan, loaded snapshot identity (not necessarily the pinned report), CPU child address-space cap and wall time in **Review proposed CPU study**. Only **Approve and run** starts the analysis. Virtual address space is not peak resident memory. The loaded snapshot and GUI are outside the child budget. Use the normal Cancel button to stop. Pin the new report to analyze it.

Native-tool answers may be full Markdown rather than a forced JSON envelope; no response-length budget is imposed. **Save report** writes the full answer and recorded measurements as JSON and a standalone HTML scientific report in `devtools/diagnostics/artifacts/agent_notebook/`, without copying weights. **Notebook** opens the latest draft and saved entries. Every completed private answer replaces the unsaved draft. Edit interpretation, hypothesis, controls and unresolved questions, then **Save copy** before switching. Saved JSON and standalone **Publish HTML** reports live in `devtools/diagnostics/artifacts/agent_notebook/`. **Publish saved entries** collects persisted copies only. Clear removes session state, not saved files. **Use in next question** explicitly shares up to 1,200 characters per note field with the local server during the next investigation. Saved interpretations are not verified evidence. Review generated text and the underlying results before sharing. No action from model output writes a notebook, opens a browser or approves a run by itself.

## Research studies and long-context capture

In the checkpoint workspace choose **+ Checkpoint analysis → Research study**. Choose the published native checkpoint directory, even during training. The GUI reads the selected RAM generation; it never runs a study against the live directory. Each study runs separately in a worker process. The results table selector opens raw measurements and summaries; hover over curves for values. Changes to model internals are scoped to a private process. No training flags or optimizer steps are used.

| `--study` | Input and controls | Result and interpretation |
| --- | --- | --- |
| [convolution](lab_convolution.md) | D only, one sequence, `--layer 0 --position 5 --lag 2 --group 0` | Token/group × lag energy (linear scale; dash = unavailable), frozen local response, ablations, input occlusion. |
| [geometry](lab_geometry.md) | 3–512 prediction positions; optional `--baseline` with matching config and tokenizer | Cross-layer linear CKA, sample-space principal angles and high-energy channels. Checkpoint comparisons load two decoders. |
| [causal](lab_causal.md) | `--layer 0 --position 3 --seed 42`, optional aligned `--comparison donor.npy` | Single/pair patches, matched controls, paired row bootstrap. Use independent rows. One row gives no CI. |
| [sensitivity](lab_sensitivity.md) | One short sequence, `--position 2 --seed 42` | Directional derivatives, step-size sweep, iterative Jacobian estimate, token-wise logit response. Allow RAM for scratch gradients. |
| [meaning](lab_meaning.md) | Built-in cases. Uses checkpoint tokenizer and optional JEPA auxiliary archive. | Layer-wise quantity, binding and logic contrasts; saved semantic head only when compatible. |
| [mechanisms](lab_mechanisms.md) | `--layer 0 --seed 42 --top-k 1 --comparison heldout.npy` | Discovery-only SAE and branch ranking, held-out reconstruction and exact component tests. Split by prompt family before encoding. |

Except for `meaning`, supply `--example math_general_medium`, `--tokens` with unpadded `[batch,T+1]` integer IDs or `--text` for one document. Short studies are limited to 513 IDs per row, 2048 total, often less (see individual pages). The second dataset must match shape and tokenization. For causal patches it must be aligned; for mechanisms it must be independent. Passing different IDs is not enough to establish independence. The API entry points are `devtools.diagnostics.lab_<study>.analyze`. Option names use underscores in Python.

```sh
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 .venv/bin/python -m devtools.diagnostics.model_health \
  --output devtools/diagnostics/artifacts/conv_study snapshot "$SNAP" --frozen \
  --study convolution --tokens probe.npy --layer 0 --position 5 --lag 2 --group 0
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 .venv/bin/python -m devtools.diagnostics.model_health \
  --output devtools/diagnostics/artifacts/conv_repeat replay devtools/diagnostics/artifacts/conv_study/report.json --frozen
```

Study snapshots always include a version 2 replay recipe (including resolved controls, second dataset identity, and presence/hash of the JEPA archive for meaning). Ordinary version 1 reports remain replayable. Do not combine studies with ordinary checkpoint probe flags. The recipe checks files and settings, not source-code provenance, environment equivalence, dataset independence or scientific validity.

**Long-context capture** is a separate [incremental worker](lab_stream.md), not a way to run the above full-forward studies on 65K inputs. Start on CPU. CUDA requires a positive pool budget, verified idle device and explicit approval. Select one continuous token sequence, configure budgets, and monitor chunk progress. Open the result folder to access the numbered NPY files. The library reads final statistics from `manifest.json` without loading activations. This format is not a replayable short-study report. Treat saved hidden states and input paths as private.

## Shared RAM snapshot (Linux)

Open a checkpoint from the sidebar or start Chat, Checkpoint Analysis, Research, Capture, Replay or a benchmark plan directly. All GUI paths automatically snapshot native weights and reuse the selected generation until **Refresh checkpoint**, **Close checkpoint** or a model switch. Comparison baselines are captured separately for the analysis. Only use this for native checkpoints published by atomic directory replacement, not in-place writers. No trainer integration, restart or extra save is needed.

The Lab pins the published directory at capture time and reads its `.npy` weights, native config, tokenizer and minimal step/depth/token metadata through that handle. For paired JEPA snapshots it keeps only the semantic-head configuration and `weight.*` entries in the auxiliary archive, not optimizer moments or training cursors. A concurrent save may leave the snapshot one generation behind. The Lab waits briefly for publication and retries once if the old generation disappears during copying. In-place changes are rejected; a failed refresh leaves the current RAM snapshot intact. Copying uses host I/O and memory bandwidth. Files are private, read-only and **not resumable**. Check available memory before loading large models. Each copy needs its payload plus 1 GiB reserve in host memory and tmpfs, checked before copying; refresh temporarily needs both versions. This is not a reservation. Budget separately for each consumer, optimizer-free loader temporaries, GPU memory and any cgroup limits. tmpfs can swap.

**Where the RAM goes.** The GUI owns a private request directory at `/dev/shm/mini-llm-<uid>-request-*/<checkpoint>/`. These are read-only files on Linux tmpfs (host RAM, potentially swap), not GPU allocations or a new training checkpoint. Hover the sidebar's checkpoint/RAM summary to see the exact source, private path, copied payload in bytes/GiB and lifecycle. The displayed size covers copied weights, config, tokenizer and optional semantic-head weights, excluding the small generated metadata files; it is not total process RSS or peak memory. Each analysis, benchmark or inference worker can additionally load model arrays and allocate temporary buffers. **Keep model loaded** controls inference-worker weights, not these tmpfs files.

**Copies do not accumulate per prompt or report.** The Lab retains one selected snapshot and reuses it. A successful refresh or model switch deletes the previous selected copy only after the new one is accepted; old and new coexist during capture. A comparison baseline is a separate copy, released when that analysis finishes or on normal Lab exit. A rejected, failed or cancelled request removes only its pending files and keeps the previous valid selection. A request made while capture is already busy is rejected immediately rather than queued. Callers supplying a failure callback receive allocation errors, worker errors, step/busy rejection and explicit cancellation; shutdown discards pending callbacks so they cannot restart private chat work.

The snapshot preselects Chat, checkpoint analyses, research studies, long-context captures and benchmark plans without inactivity prompts. Benchmark definitions still require trust confirmation. Refresh when idle. **Cancel request** stops the pending copy, not training; **Close checkpoint** removes the selected tmpfs copy. Normal Lab exit removes selected, pending and comparison copies. Checkpoint reports and capture manifests identify the original published source, not the disposable RAM path. Replaying requires the matching generation, not just a directory with the same name. A crash or forced kill may leave private tmpfs directories until cleanup or reboot; do not remove directories used by another running Lab.

## Main Model D history

Run `.venv/bin/python -m devtools.diagnostics.model_d_history` to publish or refresh `logs/model_d/model_D.csv` on Linux. Restart Model Lab after first publication. New training analyses default to this snapshot; Follow and opening `model_D` in Benchmarks refresh it from local logs. The trainer must never write to this derived path.

Each update retains the trainer columns plus source CSV and line. The `benchmarks` JSON array holds complete metrics rows with their own provenance. Series stay labeled by suite, not training context. The export traces exact supervised-token predecessors backward through `model_D_65k.csv` and `model_D.csv`, excluding abandoned attempts, temporal and JEPA runs. It joins on step and cumulative targets, not verified weight identity (see the step 1033 caveat in `model_d_dclm_4k.md`). For memory and sampling panels open the original training CSV; sidecars are not duplicated.

## 1. Monitor a training CSV

```sh
.venv/bin/python -m devtools.diagnostics.model_health \
  --output devtools/diagnostics/artifacts/monitor_01 \
  log logs/model_D_65k.csv --window 50
```

For Model B's consolidated history use `logs/model_b/current_model_b_training_history.csv`. This is a point-in-time scan, not a daemon. It never opens the current model. Re-run with a fresh output path. Prefer distinct logs per phase. A historical step number is not a model identity.

Compare consecutive windows of updates. CE is weighted by supervised tokens. Throughput is total supervised tokens divided by the sum of reciprocal logged step rates, not wall-clock throughput including all interruptions. Read the flags before interpreting a graph: unfinished lines are ignored, invalid rows are flagged, last valid duplicate wins, and a gap or counter reset truncates the history to the contiguous suffix. The simple CE increase, 3× gradient spike and 20% rate drop flags are prompts to investigate, not automatic stop rules. Check held-out validation and source composition first. If present, sibling `.sources.csv` and `.gpu_memory.csv` provide interval source weights/losses and sampled phase extrema; these sidecars may lag the CSV. Memory samples are not allocator peaks.

## 2. Standalone CLI: examine an inactive native snapshot

**Do not use the current trainer directory, its rotating `.previous`, or a path used by another writer.** Use separately published immutable snapshots or a completed inactive run. `--frozen` is your explicit confirmation, not a command to pause training. Lock and process checks are additional best-effort safeguards. No snapshots are copied, no optimizer is loaded and no GPU is needed. Set `SNAP` and optionally `BASE` to your own immutable paths. Examples use shell variables, not literal directory names.

```sh
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 \
  nice -n 15 .venv/bin/python -B -m devtools.diagnostics.model_health \
  --output devtools/diagnostics/artifacts/weights_01 \
  snapshot "$SNAP" --frozen --baseline "$BASE" --spectra
```

Omit `--baseline` for a single checkpoint. Baseline config, tokenizer bytes, tensor names and shapes must match. Verify lineage yourself. Static inspection streams compute tensors, not optimizer masters. Vocabulary metrics use uniform row weights, not corpus frequencies. Distinguish absolute centroid norm from `common_energy`: the latter can fall just because centered variance increases. `directional_pr` uses normalized rows, `centered_pr` uses the centered covariance. Missing ratios are undefined, not zero. `--spectra` adds exact smaller-Gram eigenanalysis for other 2D tensors, potentially expensive across all layers. Packed matrices are measured as stored, not as independent logical projections.

For baseline W and displacement D, `relative_change` is ||D||/||W||, `radial` is <D,W>/||W||² and `orthogonal` is ||D − radial W||/||W||. These are endpoint changes. Even for consecutive steps they include rounding; they do not recover momentum, decay or Newton–Schulz contributions.

## 3. Select an analysis sample

An **analysis sample** (previously called a probe) is representative text, not an instruction, generated completion, or auxiliary classifier. The checkpoint tokenizer converts it to IDs. The model reads each prefix; prediction measurements use the next supplied token as the target. No training occurs. For example, in `A B C`, the inputs are A and B and the targets are B and C. Positions refer to tokens, not characters.

**Checkpoint** defaults to a stellar science passage; choose **Weights only** to skip the forward pass. Convolution starts with Python syntax, geometry with longer fantasy prose, causal patching with a mystery passage, sensitivity with a short primes prompt and mechanisms with fluid dynamics. Built-in patch and mechanisms examples can use a second, cross-domain passage aligned by token index, not semantic role. This is a smoke test, not evidence of generalization. **Research** defaults to a ready-to-use benchmark example, except for the built-in meaning study. Preview any of the 24 short, medium or long examples from [generation benchmark v1](../benchmarks/generation_prompts_v1.json). Medium examples appear first: general math and primes, fluid dynamics and stars, Python and C++, fantasy and mystery. They are convenient qualitative checks, not a representative test set or an independent validation family. Use your own matched datasets for causal studies and separate families for circuit validation.

The standalone equivalent is `--example math_general_medium` in place of `--text` or `--tokens`. Reports identify the published sample and its UTF-8 SHA-256. With replay enabled a changed sample fails verification. The checkpoint tokenizer determines the prefix length. Built-in examples can be cropped to fit the study or align paired inputs; check the reported lengths. Supply explicit files for fixed experimental inputs.

### Custom files

Prepare `probe.txt` as **one** short held-out UTF-8 document. Alternatively pass `--tokens probe.npy` with unpadded integer IDs of shape `[batch, length]`, one document per row, no implicit BOS/EOS. Use 2–513 IDs per row (within context plus one) and at most 2,048 total IDs. All adjacent pairs are supervised. The tokenizer and exact ID hashes are recorded. No text is included in the report.

```sh
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 \
  nice -n 15 .venv/bin/python -B -m devtools.diagnostics.model_health \
  --output devtools/diagnostics/artifacts/probe_01 \
  snapshot "$SNAP" --frozen --text probe.txt --details --gradients \
  --ablate 0.attention --ablate 0.ffn --ablate 0.attention+0.ffn
```

The functional path restores the full fixed-depth model in FP32. Ensure sufficient free host RAM (Model D weights alone ~2.7 GiB, gradients approximately as much again, plus caches, logits and temporaries). Start with 32–64 tokens and no gradients. Model B summary attention needs a completed block and a later query. This is not a long-context test. Avoid resource contention with training.

- `branches`: consecutive native pre-norm residuals give each branch's delta, input ratio, global residual cosine, preceding-delta cosine and token RMS p99. These are not attention probabilities.
- `--details`: per-head entropy in nats, mean exp(entropy), eligible keys, peak and first-eligible mass, mean query-to-key distance and coverage. Pooled distances use summary ends; sparse distances use original positions. Statistics exclude empty attention sets. The diagnostic reconstructs probabilities and checks the context against the native FP32 output. A missing global branch or zero coverage means not exercised, not broken.
- `feed_forward`: recompute SwiGLU from normalized inputs. Count sigmoid factors below .01 or above .99; high positive sigmoid does **not** imply a zero SiLU derivative. Neuron participation and top 1% share use mean squared hidden activations before the down projection. Zeros apply only to this sample. Model D `convolution` measures active tanh gate moments and |gate| > .99 by lag, not temporal-weighted output importance.
- `--gradients`: CE backward on this probe only. Ratios are not optimizer steps. No parameter updates occur.
- `--ablate`: use a zero-based component name from `branches` or an active `heads` row. B/D: `0.ffn`, `0.attention`, `0.attention.0`; B pooled: `0.attention.global.0`; D also `0.conv`, `0.ffn_a`. A head is muted before output projection, a whole branch after it. Use distinct nonoverlapping components in combinations. Up to eight trials, two extra forwards per trial including restoration. Positive `delta_ce` means removal hurt this sample. For A, B and A+B supplied together, `interaction_ce = delta(A+B) - delta(A) - delta(B)`. Non-additivity can arise from downstream nonlinearities; it is not proof of redundancy. Repeat on independent documents and lengths before acting.

## Scientific workbench — Phase 0 inventory and integration plan

- `mini_llm/config.py` defines B/C/D presets. Snapshot analysis gates on the saved configuration, not the directory name. `model_snapshot.inspect` reads native config, training state, tokenizer and `model_params/*.npy`, checks inventory and loads a private FP32 decoder. The prompt worker instead uses `load_native_checkpoint`, `TextGenerator` and `GenerationSession`; generation and benchmark runs are not teacher forcing.
- `mini_llm/model/decoder_lm.py` owns body, RMS normalization, vocabulary projection, loss and backward. Observe inputs to native norms, not reconstructed block outputs. Fixed-depth dense matrix-pool B traverses attention → FFN; D traverses grouped causal convolution → FFN A → attention → FFN. `mini_llm/ops/grouped_dynamic_convolution.py` uses tanh matching; gate size alone omits temporal weights and cancellation. `model_lab` checks attention reconstructions against native contexts, separating pooled and sparse positions. No new dense historical matrix is needed.
- `mini_llm/ops` contains separate inference, Triton and CuPy paths. CPU reference measurements do not establish GPU parity. Model C, progressive depth, external loaders, long-context traces and training-only JEPA heads (`mini_llm/jepa.py`) are outside this adapter. No training hooks. Keep `mini_llm_eval` benchmark scores separate from mechanistic evidence.
- Roadmap: verify selected residual readouts and restored branch interventions first; then add a capability registry, checkpoint-content identity and replay, bounded raw capture and aligned comparisons. Require paired controls before interpreting patching; defer feature/circuit claims until validated on independent families. Current reports are not self-contained replay manifests.

### Residual predictions and scientific references

In New analysis → Checkpoint, supply a single probe and **Lens positions** (zero-based, e.g. `0,3`). Or append `--lens 0 3` to the snapshot command above. Python: `model_snapshot.probe(model, ids, lens=(0, 3))`. Keep the same frozen weights, tokenizer, input and options for reruns. Reports expose selected input/target and prediction IDs; treat them as sensitive. Select the position-specific chart for one trajectory; the lens table contains all selected rows.

The [LogitLens baseline](https://github.com/AlignmentResearch/tuned-lens/blob/main/tuned_lens/nn/lenses.py) uses [unembedding after final normalization](https://github.com/AlignmentResearch/tuned-lens/blob/main/tuned_lens/nn/unembed.py). Unlike [Belrose et al.](https://arxiv.org/abs/2303.08112), no affine translators are trained. Apply the native head to the entering residual at each named branch and final norm. Position t predicts ID t+1. Rank is one plus the number strictly above the target; top ID breaks ties by lowest index. CE and entropy use natural logs; KL is final || intermediate. RMS is over channels. These are exploratory readouts, not evidence the model uses a feature. Compare the final row against ordinary prediction; selected-row FP32 GEMM may round differently. Full instrumented and post-ablation logits must match the unpatched forward exactly. This checks behavior on the probe, not parameter identity. Each ablation now costs an additional restoration pass.

## 4. Compare a sequence of saved reports

```sh
.venv/bin/python -m devtools.diagnostics.model_health \
  --output devtools/diagnostics/artifacts/trend_01 timeline \
  devtools/diagnostics/artifacts/probe_01/report.json \
  devtools/diagnostics/artifacts/probe_02/report.json
```

Choose one lineage in increasing step order. The reader checks reported architecture, tensor inventory, tokenizer and probe identity. It cannot prove a common ancestor, unchanged runtime or matching data schedule. Use identical options. The timeline charts vocabulary and prediction trends and ranks consecutive component changes by absolute delta **within each metric**. Coverage changes are flagged. Inspect the source reports for details. No model is loaded.

## Validation

```sh
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -m pytest -q tests/test_model_health.py tests/test_model_timeline.py
```

## Workbench experiments: frozen CPU snapshots

In **New analysis → Checkpoint**, select **Save replay recipe** to record the identity of the RAM generation and inputs. Research studies always save recipes. **Replay frozen report** verifies the selected RAM snapshot, or loads the recorded source into RAM if needed. If training has advanced, a pinned matching generation still works; after release a different generation is rejected. Comparison checkpoints are staged separately. There is no fallback to analyzing the live directory. Reports contain absolute source paths and hashes, not model copies or authenticated signatures. Review paths before sharing. Standalone CLI commands with `--frozen` still require inactive inputs.

Example with a single row of recipient IDs and an aligned donor of exactly the same shape, both with at least five IDs:

```sh
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 .venv/bin/python -m devtools.diagnostics.model_health \
  --output devtools/diagnostics/artifacts/paired_01 snapshot "$SNAP" --frozen --manifest \
  --tokens recipient.npy --lens 0 3 --details --patch-source donor.npy --patch-point 0.ffn \
  --patch-position 3 --circuit 0.conv+0.ffn --semantic
MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 .venv/bin/python -m devtools.diagnostics.model_health \
  --output devtools/diagnostics/artifacts/paired_02 replay devtools/diagnostics/artifacts/paired_01/report.json --frozen
```

- **Instrumentation**: `lab_points.native_points` binds stable branch and norm IDs on supported private decoders. Byte estimates are per FP32 tensor, not total process peaks. Branch outputs support patching; residual inputs support lens readout only. The residual RMS heatmap uses one linear scale from zero to the displayed maximum. Rows follow execution order until manually sorted. `features` is exact float64 PCA via centered SVD over selected positions: PC1 energy fraction and participation ratio `(sum λ)²/sum λ²`, λ = squared singular values. Constant states have undefined ratios. With n samples rank cannot exceed n−1. No SAE, semantic feature identification or independent samples implied.
- **Details**: D lag kernels are native value scale × tanh gate × temporal channel weight. Energy is squared contribution norm, not additive across lags. Cancellation is one minus summed output vector norms divided by summed per-lag vector norms. Exact FP32 reconstruction is required. Sparse head transport is attention probability × value norm before output projection; compare `sparse_positions` against `heads`. Stride-phase selection is not a learned router or evidence of use. These bounded diagnostics are not long-context capture.
- **Patching**: `probe(..., patch_ids=donor, patch_point='0.ffn', patch_position=3)` substitutes the donor branch output only at that position, preserving the recipient skip connection. Downstream operators recompute. Score the recipient's next ID for all conditions. Restoration = (recipient CE − patched CE)/(recipient CE − donor CE), unclipped, undefined for gaps ≤ 1e−6 × max(1, |recipient CE|, |donor CE|). Include an identity donor, swapped direction and matched unrelated donor. Equal length alone does not establish correspondence. See [Zhang & Nanda](https://arxiv.org/abs/2309.16042) on metric and corruption sensitivity.
- **Circuit test**: `probe(..., circuit='0.conv+0.ffn')` tests a user hypothesis: mute the named branches, mute their complement, then mute every branch. Embeddings, residual skips and readout remain. Compare paired mean CE in nats with the unmodified decoder. This is component-level zero ablation, not [ACDC](https://arxiv.org/abs/2304.14997), edge discovery, or proof of a unique mechanism. Test against size-matched random subsets and held-out prompts before generalizing.
- **Arithmetic**: `--semantic` uses the checkpoint tokenizer and `lab_semantic.semantic_probe`. Compare final normalized representations of 32 integer expressions with addition/subtraction centroids versus adjacent-quantity hard negatives on held-out expression families. Accuracy is descriptive, not evidence of arithmetic computation. Control for token length and lexical overlap. No JEPA archive is loaded. For Model B omit `0.conv` from the example.
