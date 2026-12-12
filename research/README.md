# Research and historical models

Model B is the only production foundation. The training CLI defaults to the 16-KV Model B preset; the pinned four-KV Model B checkpoint lineage keeps its existing selector and launch profile. See [Current baseline](../docs/CURRENT_BASELINE.md). Older training studies are in [the legacy training archive](../legacy/README.md), not in the production launch workflow. External-model inference is a separate workstream.

## Historical training presets

Use `python train_model.py --research-model PRESET` to select an older preset explicitly. List those names without opening a checkpoint or creating a model:

```sh
MINI_LLM_BACKEND=numpy python -c 'from apps.training.presets import RESEARCH_PRESETS; print("\n".join(RESEARCH_PRESETS))'
```

The old preset names still work in saved training metadata. A resume uses the saved architecture; selecting a different preset is not a checkpoint migration. Configuration factories and shared numerical components stay in `mini_llm/` while they have checkpoint, benchmark, or regression consumers.

## Studies

| Study | Scope |
| --- | --- |
| [Model B KV](model_b_kv/) and [parallel fork](model_b_parallel_fork/) | KV adaptation, diagnostics, and a deliberate architecture fork |
| [ROCm Model B](rocm_model_b/) | Device, optimizer, and gradient investigations |
| [Native engine](native_engine/) and [Qwen3Next](qwen3next/) | External-model engine diagnostics and model-format investigations |
| [Natural long context](natural_long_context/) and [challenge banks](challenge_banks_0097/) | Dataset provenance and benchmark-bank reproduction |

Historical reports and decisions remain in [the development log](../docs/DEVELOPMENT_LOG.md) and [research reports](../docs/research/). A cleanup should not delete weights, datasets, or recorded evidence. Remove historical code only after checking its remaining consumers and confirming that the results depending on it no longer need reproduction.
