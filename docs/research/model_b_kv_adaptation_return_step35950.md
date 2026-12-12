# Model B KV adaptation: return to full-model training at step 35,950

The selected checkpoint is `checkpoints/model_b_kv_adapt_adamw_lr3e4_resume/adapt` at trainer step **35,950**, optimizer step **36,000**, and **71.890B** cumulative supervised tokens. Its `training_state.json` SHA-256 is `78e4ef6c540e9007a7115e698c2d8130374ca07c519675c48eead33d4f69cbe8`. It contains **5,865** KV-only updates and **1.738B** supervised tokens since the production pause, including **3,150** updates and **1.201B** tokens after reducing the KV AdamW LR from `1e-3` to `3e-4` and raising accumulation from 32 to 64.

| Observation | Result |
|---|---|
| Fixed held-out CE, same 71,265 targets | 3.610 before the retune → **3.165** at the selected save; last 20 checks median **3.153** |
| Comparison points on the same sample | **3.153** at the AdamW fork; **3.028** in the last comparable production evaluation (step 30,000, not the exact adaptation source) |
| Median sibling divergence, K / V | **102.9% / 84.9%** compared with zero at migration and **107.5% / 90.9%** early after the retune |
| Median collective effective rank, K / V | **226.0 / 214.1** out of 256; **34.4% / 24.4%** of weight energy outside the leading 64 directions |
| Last 100 adaptation updates | **44.3k supervised tokens/s**, **6 clipped**, no nonfinite loss or gradient norms; maximum individual head move **0.526%** |

The retune recovered most of the fixed-CE damage from high-LR AdamW while retaining substantial K/V separation. It did not beat the earlier production CE on this population. No new retrieval or broader predictive benchmarks were run, so the retained specialization is not evidence of a retrieval improvement.

## Production handoff

Return to **all parameters**, Hybrid Muon, **512** owner accumulation, and the original peer settings, including the peer's original cap of **2,048** (not a fixed peer draw count). Keep the original 65K context, data mixture and weighting, BF16, activation replay and asynchronous offload (12 inputs resident), grouped short batches, streamed LM head, and full optimizer offload. Restore the original save/validation intervals of 5/100. The full benchmark suite is unchanged apart from its output root; the peer JSON is unchanged apart from its log path. The benchmark cadence agrees with the old scheduler's next thresholds (**72B** and **75B** supervised tokens); no benchmark was pending. All new outputs are separate from the original production artifacts.

The production cosine schedule resumes at **30,085**, giving first LR **8.195445750044673e-5**, not the adaptation LR and not the LR at trainer step 35,950. Keep adapted K/V weights; reset only their dormant Muon momentum rather than carrying over momentum associated with pre-AdamW weights. KV-only AdamW slots are not used in production. The production Adam clock is still **30,135**, and its per-parameter birth steps are unchanged. Trainer, optimizer, and token counters continue cumulatively. The checkpoint contains the owner RNG and peer sampler state, but peer membership is timing-dependent; this is not a bitwise replay of an unadapted production trajectory. The saved phase is `intermediate`; `--allow-intermediate-kv-transition` explicitly skips its unrun stabilization interval.

A read-only comparison against the pinned step-30,085 production source confirmed identical bytes for **262 frozen compute tensors**, **262 frozen FP32 masters**, **180 frozen Muon slots**, and both Adam slots on **82** tensors. The focused CPU CLI tests for checkpoint/resume/full-model return passed. The selected checkpoint was not modified and no new production job was launched.

[Checkpoint specialization and validation data](../../logs/model_b_kv_adapt_adamw_lr3e4_resume/specialization_status_step_35950.json) · [Full benchmark config with separate output root](../../benchmarks/configs/foundation_capabilities_0097_with_reasoning_v2_full_after_kv_adapt.json) · [Production peer config with separate log](../../ops/training/heterogeneous/configs/model_b_5070ti_peer_window32_after_kv_adapt.json)
