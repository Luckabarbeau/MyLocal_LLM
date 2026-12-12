# Model B attention evolution and post-bootcamp recovery

**Analysis cutoff:** pinned checkpoint **E**, trainer step **36,635**, optimizer step **36,685**, **73,968,994,069 supervised tokens**. CPU-only observational study. No architecture, optimizer, training code, original checkpoint, or running job was modified. No new inference or evaluations were run.

## Executive summary

1. **Ordinary training after expansion (A→B):** pooled token Q/O displacement was **7.70% / 6.74%** over **2.848B** supervised tokens. Compressed-history projections moved **7.42%** pooled, pooling **2.79%**, and FFN **6.35%**.
2. **Full-model recovery (C→E):** token Q/O moved **8.06% / 8.31%**, compressed attention **6.97%**, pooling **2.78%**, and FFN **6.43%** in **2.079B** tokens. The recovery is distributed, not attention-only.
3. **Per-token comparison:** pooled token Q/O net displacement rose from **2.70 / 2.37** to **3.88 / 4.00% per billion tokens**. Compressed O rose **2.98 → 4.23**, FFN **2.23 → 3.09**, pooling score **0.93 → 1.31**. No retained full ordinary checkpoint precisely matches the recovery exposure; these are endpoint-normalized comparisons, not time-matched rates or a controlled intervention.
4. **Sparse Q and O differ:** recovery sparse Q moved **7.42%**, slightly less than short-local Q (**8.42%**), but much more than sparse K (**1.68%**). Sparse O moved **38.21%** versus **8.68%** for short-local O, largely because the original sparse O slices are small. In absolute Frobenius units sparse O moved **0.470** vs. **0.518** for short-local O in those same layers. Large *relative* sparse O change was already present in ordinary training (**37.21%**).
5. **Compressed attention is changing too:** global Q/K/V/O moved **6.45% / 6.30% / 7.28% / 8.80%**; pooling score and position bias moved **2.72% / 3.19%**. These are learned-weight changes, not evidence of different memory utilization.
6. **Specialization largely survived:** median K/V sibling divergence **102.95% / 84.88% → 100.88% / 81.15%**. Median sparse energy outside the full span of its three former siblings **47.01% / 42.41% → 46.47% / 41.28%**. The cross-group separation stayed around **141.5% / 141.6%**.
7. **Not a broad reversal:** median bootcamp reversal for sparse K/V weights was **0.0045 / 0.0125**. Short-local K/V reversed somewhat more (**0.0443 / 0.0701**), but retained **96.0% / 93.6%** of their handoff distance from B. No non-KV weight moved during B→C: all **262** were byte-identical in both saved compute and master arrays.
8. **Operator co-adaptation, not restoration:** sparse QK moved **8.96%** from C, dominated by the **8.10% Q-only** term versus **2.05% K-only**. Sparse VO moved **36.93%**, dominated by **36.56% O-only** versus **3.46% V-only**. At E the operators remained **83.11% QK / 88.75% VO** from B; median distances still **98.7% / 99.0%** of the bootcamp-induced distance, computed per head.
9. **Predictive recovery is real on the fixed sample, but broad recovery remains unverified:** fixed mixed CE fell **3.1645 at C → 3.0424 at step 36,600**, near the **3.0277** earlier production check. The saved full suite is only from step **35,986**; it is mixed on synthetic retrieval and worse on several predictive corpora. It cannot establish benchmark performance at E.
10. **Strongest evidence for co-adaptation:** mostly retained sparse K/V features, new sparse Q/O-dominated operator movement, and improved held-out CE in the same recovery interval. The FFN and global branch also changed. These observations do not establish what caused the CE recovery, whether sparse utilization improved, or whether specialized heads are necessary for the recovered behavior.

## Checkpoints and lineage

| Ref. | Trainer / optimizer step | Exact supervised tokens | Source and availability |
|---|---:|---:|---|
| A | 29,150 / 29,200 | 67,303,514,497 | `model_b_65k_supervised_token_mix`; original 4-KV weights |
| M | 29,150 / 29,200 | 67,303,514,497 | `model_b_kv_trial_29150_reset`; exact duplicate-weight migration |
| B | 30,085 / 30,135 | 70,151,548,876 | Verified `model_b_kv_adaptation_validation/source_30085`; state hash matches C’s saved source |
| C | 35,950 / 36,000 | 71,889,864,359 | `model_b_kv_adapt_adamw_lr3e4_resume/adapt`; 5,865 KV-only updates |
| D (partial) | 35,980 / 36,030 and 35,985 / 36,035 | 71,983,101,241 and 71,998,080,296 | Previously measured K/V checkpoint diagnostics only. A separate completed suite is retained at 35,986, not its weights. |
| E | 36,635 / 36,685 | 73,968,994,069 | Isolated, read-only copy of the completed rolling production save; paused production schedule resumed to 30,770 |

The tool measured 15 full snapshots, including two early ordinary points (29,275/29,276), the six bootcamp milestones (25–525 updates), and the optimizer and LR switch points (32,300/32,800). The [inventory](../../logs/model_b_attention_evolution/step_36635/checkpoint_inventory.json) also lists discovered candidate checkpoints, distinguishes candidates from analyzed lineage, and records optimizer clocks, configuration, ancestry, data identities and SHA-256 digests. All four principal references share the same mixture and tokenizer fingerprints. E’s isolated snapshot payload SHA-256 is `c33f392294f7a31d132acbc437c827a798c063f24cd351af248d54d5d76d2258`. Each file digest was compared with the same atomically published source generation, and the analysis revalidated the snapshot manifest. No arrays were borrowed from the rolling `.previous` directory to complete E.

**Unavailable comparisons:** no full D could be found, including in the step-35,986 benchmark archive. Thus C→D and D→E are unavailable for full tensors, Q/O, FFN, pooling, compressed projections and effective operators. The [retained early partial data](../../logs/model_b_attention_evolution/step_36635/early_kv_partial.json) shows that after 30 updates/93.24M tokens, sparse K/V moved **0.167% / 0.213%** versus **0.780% / 0.609%** for short-local; at 35 updates/108.22M, **0.192% / 0.251%** versus **0.891% / 0.711%**. The exact net D→E displacement cannot be reconstructed from norms alone.

## Verified layout

- The architecture is the same across the principal references except A’s four instead of 16 token K/V heads. It uses 20 layers, width 1,024, 16 token queries, 64 features per head, BF16 compute and a 65,536-token horizon. The stored FP32 masters number **302** tensors: **348,261,376** parameters at A and **379,718,656** after expansion. M was verified against the complete A parameter inventory: four legacy contiguous groups `h // 4` are duplicated for K/V only; all other values match.
- Token Q/K/V are input-width × head columns, and O is concatenated head rows × output-width. Q0 uses the 4,096-token extended local pattern. Q1 uses stride-16 sparse historical attention in zero-based layers **2–17**, with the layer phases recorded in the inventory; in layers 0, 1, 18 and 19 it is ordinary local. Q2–Q15 use 512-token local attention. Within-layer comparisons include short-local Q2/Q3, which originally shared group 0.
- Compressed history is a separate parallel branch with **two 64-wide heads**, Q/K/V shaped `1024×128`, O `128×1024`; queries consume token states, while K/V consume summaries. Matrix pooling has a learned `1024×4` score matrix and `128×4` position bias, with four summaries per 128-token block. The checkpoint has no additional token Q/K/V biases, learned Q/K scale/gate or branch-specific normalization. The QK scaling is fixed `1/sqrt(64)`.
- Controls are the separate **SwiGLU gate/up/down** matrices, pre-attention and pre-FFN RMSNorm, final RMSNorm, and the **one tied embedding/unembedding weight**, counted once. The [parameter inventory](../../logs/model_b_attention_evolution/step_36635/parameter_inventory.json) has per-checkpoint shape, count, layer, population and hash, and maps token slices to head indices and patterns. Global heads are enumerated separately in the head/operator tables.

## Weight evolution

These are **pooled Frobenius displacements** `sqrt(sum ||ΔW||² / sum ||W_ref||²)`, not the average head displacement. Rates are ratios of net checkpoint displacement to added supervised-token billions; they do not measure optimization path length or step size.

| Population | A→B % | A→B %/B | C→E % | C→E %/B | C→E vs. A→B direction, median cosine |
|---|---:|---:|---:|---:|---:|
| Token Q | 7.70 | 2.70 | 8.06 | 3.88 | −0.015 |
| Token K | 6.76 | 2.37 | 7.15 | 3.44 | +0.054 |
| Token V | 5.70 | 2.00 | 7.31 | 3.52 | +0.034 |
| Token O | 6.74 | 2.37 | 8.31 | 4.00 | −0.032 |
| Global Q/K/V/O pooled | 7.42 | 2.61 | 6.97 | 3.35 | +0.022 |
| Global O | 8.48 | 2.98 | 8.80 | 4.23 | −0.025 |
| Pooling score | 2.65 | 0.93 | 2.72 | 1.31 | +0.183 |
| Pooling position bias | 3.78 | 1.33 | 3.19 | 1.54 | +0.129 |
| FFN gate / up / down | 6.51 / 6.12 / 6.44 | 2.29 / 2.15 / 2.26 | 6.55 / 6.14 / 6.65 | 3.15 / 2.95 / 3.20 | −0.075 / −0.063 / −0.097 |
| All norms | 0.20 | 0.07 | 0.52 | 0.25 | +0.113 |
| Tied embedding | 3.85 | 1.35 | 3.55 | 1.71 | −0.070 |
| All attention (incl. pooling) | 6.73 | 2.36 | 7.49 | 3.60 | +0.031 |
| Non-attention | 5.32 | 1.87 | 5.34 | 2.57 | −0.068 |

B→C produced **82.51% K / 65.18% V** pooled displacement and zero movement elsewhere. A→E pooled model displacement was **25.06%**, B→E **24.30%**; both include the bootcamp. A→E token Q/O were **11.05% / 10.53%**, global attention **10.33%**, and FFN **8.67%**. The total is not a sum of phase displacements. Small directional cosines across most large populations indicate mostly different directions, rather than simple continuation or reversal of A→B. The tables record signed parallel and orthogonal components, with undefined directions left null. Pooling directions were modestly aligned; this is not a claim of stable pooling behavior.

**Same-layer comparisons matter.** During C→E, short-local Q2/Q3 in sparse layers had median Q/K/V/O drift **8.25% / 7.82% / 6.79% / 9.21%**, versus sparse Q1 **7.42% / 1.68% / 3.16% / 38.21%**. Local Q1 outside those layers had **8.90% / 6.94% / 7.82% / 9.16%**. Sparse output relative change was high even before bootcamp: the C baseline median O norm was **1.24** for sparse vs. **5.96** for short-local in those layers. Sparse Q/O direction cosines were **+0.048 / −0.096**. Absolute sparse Q/O displacements **0.235 / 0.470** were no larger than local **0.528 / 0.518**. This is selective *relative* reorientation, not evidence of larger absolute sparse updates or increasing output gain (median sparse O norm ratio **0.974**).

**Depth.** In sparse layers, C→E median K drift was **1.44% / 1.70% / 2.37%** in shallow (0–5), middle (6–13), deep (14–19) bins, respectively. V drift showed the opposite ordering, **3.52% / 3.12% / 2.53%**. This retains the earlier depth tendency, with exceptions: layer 2 is an outlier for both sparse K (**3.08%**) and V (**5.56%**). Sparse O was strongest in the middle bin by median (**39.60%**, vs. **36.52%** shallow and **33.31%** deep), although the largest individual relative O displacement was at layer 14 (**63.19%**). These are not functional layer assignments.

## Operators and reversal

All numbers below are head medians, percentage relative to the interval’s starting operator norm. Production attention includes RoPE, masks, softmax, contextual inputs and pooling. These products are structural diagnostics, not attention matrices or activations.

| Operator / population | A→B total | C→E total | C→E left-only | C→E right-only | C→E interaction | B→E total |
|---|---:|---:|---:|---:|---:|---:|
| Sparse QK (Q / K) | 6.40 | 8.96 | 8.10 | 2.05 | 0.18 | 83.11 |
| Short-local QK | 11.11 | 11.87 | 8.41 | 7.80 | 0.64 | 77.10 |
| Sparse VO (V / O) | 38.36 | 36.93 | 3.46 | 36.56 | 1.18 | 88.75 |
| Short-local VO | 9.29 | 12.05 | 7.74 | 8.50 | 0.65 | 61.13 |
| Compressed QK (token state ↔ summary) | 8.03 | 7.29 | 5.14 | 5.00 | 0.36 | 7.29 |
| Compressed VO | 11.56 | 11.93 | 7.12 | 8.64 | 0.65 | 11.93 |

The decomposition is exact for each head before rounding. Individual norms are **not additive**; the full Gram of the three terms and mixed-checkpoint operator norms are saved. Sparse QK and VO recovery directions have median cosines **+0.047 / −0.066** with their A→B operator directions. Even sparse O-dominated VO change during ordinary training (**38.41% O-only**) does not predict the recovery direction. The **RoPE-aware** sparse QK C→E medians were **8.63% / 8.52% / 8.38%** around 4K/16K/32K phase-compatible separations (A→B: **6.14% / 6.23% / 6.10%**). We used interleaved even/odd rotations, RoPE base `1e6`, `1/sqrt(64)` logit scaling and ideal float64 trigonometry; distances are adjusted to the layer’s sampled key phase for query position 65,535. Local distances are 128/511 and 512/4,095. This does not model BF16 RoPE rounding or compressed-summary content.

| C→E bootcamp reversal | Median signed reversal `r` | Orthogonal recovery / bootcamp norm | Remaining B→E / bootcamp norm |
|---|---:|---:|---:|
| Sparse K weight | 0.0045 | 2.1% | 99.6% |
| Sparse V weight | 0.0125 | 4.0% | 98.8% |
| Short-local K weight | 0.0443 | 8.8% | 96.0% |
| Short-local V weight | 0.0701 | 10.2% | 93.6% |
| Sparse QK | 0.0198 | 11.1% | 98.7% |
| Sparse VO | 0.1190 | 43.8% | 99.0% |
| Short-local QK | 0.0650 | 14.9% | 94.7% |
| Short-local VO | 0.1025 | 17.4% | 91.6% |

In particular, some sparse VO movement points toward B, but the large orthogonal component offsets that movement in net distance: only **8 of 16** sparse VO operators got closer, whereas all 16 sparse QK operators did so slightly. Global QK/VO and frozen weights have **undefined**, not zero, bootcamp reversal because their B→C displacement was zero. Direct products on eight actual checkpoint head/operator cases matched the low-rank calculation at `rtol=2e-12`, `atol=1e-12`; decomposition closure residuals were below `1.8e-15` in absolute Frobenius norm. The test suite additionally checks direct products, signs, frozen/zero cases, and the RoPE orientation against the repository’s rotation.

## Specialization retention

| Median metric, K / V | A (duplicated reference) | B | C | E |
|---|---:|---:|---:|---:|
| Within-group sibling divergence | 0% / 0% | 10.53% / 8.95% | 102.95% / 84.88% | **100.88% / 81.15%** |
| Sibling feature-space overlap, full common head rank | 1 / 1 | 0.984 / 0.992 | 0.258 / 0.436 | **0.276 / 0.475** |
| Collective effective rank (four 64-wide siblings) | 60.77 / 63.36 | 92.62 / 91.91 | 226.01 / 214.09 | **224.02 / 210.37** |
| Collective stable rank | 21.43 / 35.65 | 21.45 / 35.71 | 30.85 / 48.62 | **30.01 / 46.38** |
| Energy outside leading 64 directions | 0% / 0% | 0.36% / 0.29% | 34.35% / 24.41% | **32.77% / 22.44%** |
| Sparse energy outside all three sibling spaces | ~0% / ~0% | 0.11% / 0.16% | 47.01% / 42.41% | **46.47% / 41.28%** |
| Sparse energy outside sibling leading 64 | ~0% / ~0% | 0.14% / 0.18% | 57.28% / 51.41% | **56.48% / 50.19%** |

At E group 0 sibling divergence was **100.90% / 86.23%**, vs. **100.74% / 80.05%** in groups 1–3. Cross-group divergence remained nearly unchanged from A’s **141.60% / 141.70%**. Most bootcamp separation remains; V has reconverged more than K on these weight-space metrics. Effective rank uses entropy of normalized singular *values*; energy uses squared singular values. Sibling projection uses the input (1024-dimensional) feature orientation and an SVD tolerance `σ > 1e-10 σ_max`; the complementary explicitly thresholded result uses `1e-2 σ_max`, plus leading 32/64/128 versions. The full and 1e-2-median sparse residual energies agree at C/E (all three sibling spectra retain full rank there). Pairwise overlaps/angles are reported for former siblings; full pairwise weight cosines and cross-group distances are also saved.

## Production learning evidence

Across the **685** returned updates all step/source rows reconcile exactly to the **2,079,129,710** checkpoint token delta. Only `scope=interval` source rows were used. Training CE is supervised-token weighted. Source-adjusted CE pools per-source NLL and weights the resulting CEs using C’s fixed **source-mixture weights** (renormalized over measured sources with coverage reported); this is a separate metric, not necessarily comparable to raw CE in level. The exclusion variant omits `apps_train`, `codenet_accepted`, `opencoder_algorithmic`, `taco_train` and leaves all other sources unchanged.

- Entire interval: raw CE **2.103**, source-adjusted **1.4985**, excluding those algorithmic sources **1.8166**. First vs. last complete 50-step windows: raw **2.1395 → 2.0849**, adjusted **1.5515 → 1.4933**, excluding algorithmic **1.8627 → 1.8140**. These are training trends, not a fixed holdout.
- Pre-clip global norm median **0.329**, maximum **2.467**; **5/685** norms above the clip threshold 1.0. LR **8.19545e-5 → 8.11680e-5**. Neither norm nor clipping implies improved optimization geometry.
- The exact same **71,265-target** held-out population measured **3.1645 at C**, **3.0806 at 36,000**, and **3.0424 at 36,600**, the last observed check before E. That’s a **0.1221** drop from C, still **0.0147** above the earlier production step-30,000 evaluation (not a direct evaluation of B).
- Reused only completed, protocol-matched saved full-suite entries: ordinary checkpoint **29,706 / 69.001B** versus early recovery **35,986 / 72.000B**. **32** entries had matching evidence; two Reasoning V2 comparisons lack a new result. Synthetic retrieval overall choice accuracy stayed **47.9%**; 1K fell **100.0% → 43.8%**, 32K rose **12.5% → 43.8%**, 32K mean rank **2619 → 2361**, but correct-answer log-probability **−10.719 → −10.806**. Natural full V2 unknown-split 65K CE worsened **2.2607 → 2.3197**, while the 8K→65K gain edged **0.01861 → 0.01903**. WikiText-4096 CE **2.7338 → 2.8157**, C4-4096 **3.0427 → 3.1130**, PG19-4096 **2.6405 → 2.7050**. These different checkpoints and token exposures are not a causal comparison. There is **no** full-suite result for E.

## Reproduction and artifacts

From the repository root, reproduce on the same pinned E using a fresh output directory:

```sh
MINI_LLM_BACKEND=numpy CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  nice -n 15 .venv/bin/python -u -m research.model_b_kv.analyze_model_b_attention_evolution \
  --inputs docs/research/model_b_attention_evolution_inputs.json \
  --snapshot logs/model_b_attention_evolution/pinned_E \
  --output logs/model_b_attention_evolution/recheck_36635

MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  nice -n 15 /usr/bin/python3 -m research.model_b_kv.plot_model_b_attention_evolution \
  logs/model_b_attention_evolution/recheck_36635

MINI_LLM_BACKEND=numpy CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_model_b_attention_evolution.py \
  tests/test_model_b_attention_telemetry.py tests/test_model_b_kv_specialization.py
```

To study the next production save, omit `--snapshot` and specify a new `--output`: the tool isolates an immutable `pinned_E` copy of one generation there. If a full D is eventually recovered, pass `--early-checkpoint`; the script can also discover it in the configured checkpoint tree. One thread performs float64 accumulation per tensor tile, layer or head; no full models are loaded. Undefined cosines/rates are null; zero-displacement test tolerance is `1e-12` relative to the relevant reference norm. All analyzed parameters used FP32 masters. **10 focused CPU tests passed**, eight real dense operator comparisons passed, and all **12 SVGs** parsed as valid SVG.

- [Checkpoint inventory](../../logs/model_b_attention_evolution/step_36635/checkpoint_inventory.json) · [Parameter inventory](../../logs/model_b_attention_evolution/step_36635/parameter_inventory.json) · [Population and interval aggregates](../../logs/model_b_attention_evolution/step_36635/summary.json)
- [Tensor](../../logs/model_b_attention_evolution/step_36635/tensors.json) · [Head](../../logs/model_b_attention_evolution/step_36635/heads.json) · [Layer](../../logs/model_b_attention_evolution/step_36635/layers.json) · [Operator](../../logs/model_b_attention_evolution/step_36635/operators.json) · [RoPE](../../logs/model_b_attention_evolution/step_36635/rope_operators.json) · [Numerical checks](../../logs/model_b_attention_evolution/step_36635/numerical_validation.json)
- [KV subspaces and spectra](../../logs/model_b_attention_evolution/step_36635/kv_specialization.json) · [Learning and benchmark telemetry](../../logs/model_b_attention_evolution/step_36635/telemetry.json)
- SVGs: [trajectory](../../logs/model_b_attention_evolution/step_36635/plots/01-population-trajectory.svg), [ordinary vs. recovery](../../logs/model_b_attention_evolution/step_36635/plots/02-population-intervals.svg), [layer heatmaps](../../logs/model_b_attention_evolution/step_36635/plots/03-layer-weight-change.svg), [direction](../../logs/model_b_attention_evolution/step_36635/plots/04-layer-update-direction.svg), [compressed/pooling](../../logs/model_b_attention_evolution/step_36635/plots/05-compressed-history-histograms.svg), [controls](../../logs/model_b_attention_evolution/step_36635/plots/06-other-tensor-histograms.svg), [head changes and weight reversal](../../logs/model_b_attention_evolution/step_36635/plots/07-head-patterns.svg), [operator contributions and reversal](../../logs/model_b_attention_evolution/step_36635/plots/08-operator-decomposition.svg), [KV retention](../../logs/model_b_attention_evolution/step_36635/plots/09-kv-specialization.svg), [recovery and CE](../../logs/model_b_attention_evolution/step_36635/plots/10-learning-telemetry.svg), [head/operator trajectories](../../logs/model_b_attention_evolution/step_36635/plots/11-token-head-operator-trajectory.svg), [sparse independence by layer](../../logs/model_b_attention_evolution/step_36635/plots/12-sparse-independence-by-layer.svg).

Next discriminating measurements, when explicitly authorized separately: matched activation/head-output contribution and entropy, counterfactual long-distance retrieval, and read-only sparse-head ablations against pinned C and E. A matched ordinary-training control would be needed for causal attribution.
