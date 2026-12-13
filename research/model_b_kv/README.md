# Model B KV-head adaptation study

This directory owns the experiments and evidence for expanding Model B’s independent K/V heads, adapting them, and measuring their behavior after the return to ordinary training. Run the study modules from the repository root as `python -m research.model_b_kv.<module>`.

- [Independent-KV design, parity, and performance](MODEL_B_INDEPENDENT_KV.md)
- [Adaptation validation](model_b_kv_adaptation_validation.md) and [AdamW follow-up](model_b_kv_adamw_lr1e3_update275.md)
- [Handoff back to ordinary training](model_b_kv_adaptation_return_step35950.md)
- [Head specialization](model_b_kv_specialization_29680.md) and [attention evolution](model_b_attention_evolution_36635.md)

The tracked analysis manifests are next to their reports. Git-ignored `artifacts/` holds completed study logs, diagnostics, plots, and synthetic study inputs. `artifacts/relocation.csv` maps old and current raw paths; embedded paths in captured evidence still describe the original runs. Put new study outputs in a fresh directory under `artifacts/`, not in the production logs.

The [consolidated Model B training history](../../docs/model_b_log_layout.md) and its companion exports remain in `logs/model_b/`. They reference the relocated raw study rows where the production lineage inherited adaptation or smoke-test updates. Production/resume log paths, benchmark suite identities, and checkpoint payloads stayed in place. This includes the pinned study checkpoint at `logs/model_b_attention_evolution/pinned_E/`: it is model and optimizer state, not a log.
