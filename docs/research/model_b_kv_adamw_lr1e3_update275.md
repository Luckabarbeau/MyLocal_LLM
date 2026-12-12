# Model B KV-only AdamW: `1e-4` versus `1e-3`

**Scope.** Both branches started from the same Muon checkpoint at step 32,300. The `1e-3` analysis ends at its saved **275-update** checkpoint (step **32,575**, **55.81M** added supervised tokens). The last saved `1e-4` checkpoint is at **75 updates** (step **32,375**, **14.94M** added supervised tokens), although its log contains 79 accepted updates. The first 79 recorded owner and peer execution batches match between branches, so the 75-update comparison is data-matched. No new synthetic or Natural V2 retrieval evaluation was run.

## Evolution

Weight drift is median relative Frobenius change from the pinned **AdamW fork**, computed from FP32 masters. CE is measured on the same 71,265 held-out targets at all shown checks. Earlier `1e-3` checkpoint drift values were measured in the preceding checks before the rolling saves were replaced.

| AdamW updates | Added supervised tokens | LR | Fixed CE | Sparse K / V drift | Short-local K / V drift |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | — | 3.153 | 0 / 0 | 0 / 0 |
| 75 | 14.94M | `1e-4` | 3.176 | 3.23% / 2.15% | 2.01% / 1.36% |
| 75 | 14.94M | `1e-3` | 3.789 | 27.50% / 19.96% | 15.64% / 12.31% |
| 100 | 20.21M | `1e-3` | 3.654 | 32.54% / 23.07% | 18.10% / 14.52% |
| 200 | 40.53M | `1e-3` | 3.748 | 47.28% / 34.30% | 25.71% / 20.92% |
| 250 | 50.35M | `1e-3` | 3.736 | 51.74% / 38.25% | 28.34% / 22.98% |
| **275** | **55.81M** | **`1e-3`** | **3.641** | **54.56% / 40.68%** | **29.71% / 24.35%** |

### Matched comparison: first 75 updates

| Metric | `1e-4` | `1e-3` |
|---|---:|---:|
| Held-out CE at updates 25 → 50 → 75 | 3.212 → 3.187 → 3.176 | 4.046 → 3.813 → 3.789 |
| Change in held-out CE from the fork at update 75 | +0.023 | +0.636 |
| Token-weighted training CE on the identical batches | 2.303 | 2.813 |
| Updates clipped | 66/75 | 71/75 |
| Largest single-head relative update | 0.446% | 1.423% |
| Supervised tokens/s | 37.0k | 37.4k |

At `1e-4`, held-out CE moved steadily back toward the fork baseline, though it did not beat it. Sparse heads were already moving faster than short-local heads: in updates 51–75, their median per-step FP32 changes were **0.082% vs. 0.056% for K** and **0.065% vs. 0.045% for V**. At update 75, the sparse pre-RoPE query–key and value–output operators had drifted **3.39%** and **2.53%** respectively; collective effective rank was essentially unchanged. Both runs had finite losses and gradients throughout the matched interval. The lower LR retained the sparse-over-local update pattern without the much larger predictive loss.

### Longer trajectory at `1e-3`

- **Predictive quality:** CE improved from 3.748 at update 200 to 3.641 at 275, but the intervening checks moved to 3.577 and back to 3.736. That is not sustained recovery. The update-275 CE was still **+0.488 nats/target** versus the fork.
- **Attention operators:** Query and output projection masters were byte-identical across the analyzed snapshots. With them held fixed, the median sparse pre-RoPE query–key operator drift was **54.43%** and sparse value–output operator drift **45.74%**, versus **31.40%** and **25.73%** for short-local heads. Those are changes to linear projections, not direct evidence of better selection or retrieval.
- **Feature-space expansion:** Despite the large per-head drift, median sibling divergence rose only **103.40% → 105.85% K** and **84.63% → 88.55% V**. Median four-head collective effective rank rose **226.94 → 228.52 K** and **214.50 → 217.81 V** (out of 256). Energy outside the leading 64 directions rose **34.79% → 36.03% K** and **24.10% → 26.44% V**. The main change is how the sparse heads use their existing capacity, not a comparably large increase in collective rank.
- **Stability:** No nonfinite losses or gradient norms through update 275. Clipping fell from **95/100** in updates 1–100 to **82/100** in 101–200 and **49/75** in 201–275 (though **20/25** in the latest window). The largest single-head move was **1.44%** at update 261, below the 2% guard. Latest 25-update median per-step changes remained larger for sparse than short-local heads: **0.680% vs. 0.503% K**, **0.669% vs. 0.483% V**.

**Observation.** The high-LR branch is a useful contrast: it preferentially moves sparse K/V, but on the evidence available it is not the better predictive checkpoint. The next discriminating test is matched synthetic rank/log-probability and Natural V2 long-context gain against the pinned source and the low-LR fork. Until then, treat these weight changes as specialization measurements, not as a functional improvement.

### Follow-up at 400 updates and the `3e-4` fork

The `1e-3` checkpoint at trainer step **32,700** had consumed **80.77M supervised tokens** since the AdamW fork. Held-out CE was **3.619** versus **3.641** at update 275 and **3.153** at the fork. It remains **0.466 nats/target worse** than the source; intervening checks were as high as **3.705**, so the latest change is not a steady recovery. Sparse K/V drift had reached **66.32% / 49.71%**, versus **35.55% / 29.30%** for short-local heads. The last 100 updates had finite losses and gradient norms, 69 clipped steps, and a maximum single-head move of 1.21%, below the 2% guard. The `1e-4` branch still had no saved evaluation beyond update 75.

The planned `3e-4` continuation forks the latest saved `1e-3` AdamW checkpoint, retaining its FP32 weights, AdamW moments, and counters. It keeps the 10,000 cumulative adaptation-update schedule, no token cap, and the 2% guard. The launch uses 64 owner accumulation draws and a peer cap of 64, keeping the physical batch at one. Since this changes both LR and effective batch size after a shared training prefix, it is a continuation study, not a clean comparison among three runs from the same Muon checkpoint. Neither the restart nor a fresh retrieval evaluation was run while both GPUs were busy.

[Matched 75-update telemetry and held-out CE](../../logs/model_b_kv_adapt_adamw_lr1e3/adamw_lr_matched75_comparison.json) · [Checkpoint, per-layer, and telemetry results through update 275](../../logs/model_b_kv_adapt_adamw_lr1e3/specialization_report_data_through_u0275.json) · [Update 400 follow-up data](../../logs/model_b_kv_adapt_adamw_lr1e3/followup_specialization_through_u0400.json)
