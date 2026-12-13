# Model B KV specialization at step 29,680

**Result.** At +1.618B supervised tokens, formerly identical K/V heads are measurably differentiating, but the four original groups still account for most of the separation: siblings are roughly **19× closer for K and 22× closer for V** than the original heads were to one another. Sparse Q1 is distinctive because **its K/V projections move less, not more**. Its value-output operator moves substantially in relative terms, almost entirely because the output slice changes, not because the V projection changes by the same amount. Diversity is still increasing, although its rate per token has slowed. These are weight-space results, not retrieval or activation measurements.

## Checkpoint inventory

The latest completed save when sampled was `model_b_65k_supervised_token_mix_extended_kv_offload` at **trainer 29,680 / optimizer 29,730**. Each complete directory below provided all 80 FP32 token-attention master tensors (Q, K, V and O), and all 40 FP32 token K/V momentum tensors. Calculations use float64 on the saved FP32 values. Neither production process nor any checkpoint was modified.

| Directory under `checkpoints/` | Trainer | Optimizer | Supervised tokens | Added vs. migration | Role |
|---|---:|---:|---:|---:|---|
| `model_b_65k_speed_trial_extended_kv` | 28,300 | 28,350 | 64,728,558,479 | −2,574,956,018 | Separate earlier migration; not part of trend |
| `model_b_65k_supervised_token_mix` | 29,150 | 29,200 | 67,303,514,497 | 0 | Original 4-KV reference |
| `model_b_kv_trial_29150_reset` | 29,150 | 29,200 | 67,303,514,497 | 0 | Initial expanded checkpoint; continuation uses this one |
| `model_b_kv_trial_29150_duplicate` | 29,150 | 29,200 | 67,303,514,497 | 0 | Alternative momentum initialization |
| `model_b_kv_dual_cuda_smoke_reset_v1` | 29,151 | 29,201 | 67,303,525,904 | 11,407 | Separate short smoke; excluded from trend |
| `model_b_kv_65k_oom_retry_smoke` | 29,151 | 29,201 | 67,307,591,625 | 4,077,128 | Continuation ancestor |
| `model_b_kv_segmented_replay_smoke` | 29,153 | 29,203 | 67,313,927,859 | 10,413,362 | Continuation ancestor |
| `model_b_65k_supervised_token_mix_extended_kv.previous` | 29,270 | 29,320 | 67,664,747,951 | 361,233,454 | Intermediate |
| `model_b_65k_supervised_token_mix_extended_kv` | 29,275 | 29,325 | 67,680,434,064 | 376,919,567 | Last segmented-only save |
| `model_b_kv_async_offload_smoke_29276` | 29,276 | 29,326 | 67,682,902,374 | 379,387,877 | Offload continuation ancestor |
| `model_b_65k_supervised_token_mix_extended_kv_offload.previous` | 29,675 | 29,725 | 68,906,627,961 | 1,603,113,464 | Previous production save |
| `model_b_65k_supervised_token_mix_extended_kv_offload` | 29,680 | 29,730 | 68,921,392,902 | 1,617,878,405 | Latest completed save analyzed |

The original and latest `.zip` archives matched their directory counterparts on the training-state SHA-256, optimizer step and KV count; they add no exposure milestones. Four configuration-only recovery directories were excluded, listed in the [inventory JSON](artifacts/model_b_kv_specialization_study/checkpoint_inventory.json). The active and previous directories were pinned by open file descriptors before tensor reads to avoid mixing snapshots during publication. The independent step-28,300 fork is included in the raw data for completeness; its drift is referenced to step 29,150 for consistency, not to its own initialization.

## Drift and attention patterns

The saved geometry and code confirm contiguous GQA: old head `g = h // 4` served Q heads `4g..4g+3`. In the expansion `g = h`. Q0 is always 4,096-local; Q1 is stride-16 sparse in zero-based layers 2–17, with phases `0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15`; Q1 is 512-local in layers 0, 1, 18 and 19, as are Q2–15 in every layer. This audit excludes the separate compressed-history branch. Both migrated checkpoints have exactly the mapped source K/V masters and unchanged Q/O masters. All sibling divergences start at zero.

**Head drift from initialization** (`||W−W₀||F / ||W₀||F`, percent; each cell mean / median / population SD / P10–P90):

| Pattern | K | V |
|---|---:|---:|
| Sparse Q1, 16 layers | 1.14 / **0.99** / 0.44 / 0.73–1.82 | 1.95 / **1.91** / 0.68 / 1.13–2.40 |
| Extended Q0, 20 layers | 4.52 / 4.86 / 1.11 / 3.10–5.74 | 5.28 / 4.66 / 2.18 / 3.53–8.79 |
| Short local, groups 1–3, 240 heads | 5.38 / 5.55 / 0.98 / 4.02–6.67 | 5.26 / 4.60 / 2.36 / 3.41–6.94 |
| Q1 when local, four layers | 5.03 / **5.22** / 0.63 / 4.31–5.59 | 6.38 / **6.40** / 2.62 / 3.74–9.01 |

In **all 16 paired sparse layers**, Q1 moved less than every one of its three old siblings, for both K and V. Sparse heads' median absolute K/V changes were 0.0798/0.1270, current norms 7.77/6.67, and cosine with initialization 0.999962/0.999838. This is not just the result of dividing by larger weights. Internal controls are descriptive; the four non-sparse Q1 layers differ in depth as well as attention pattern.

| Sibling comparison | K median normalized divergence | V median normalized divergence | K/V median full-subspace overlap |
|---|---:|---:|---:|
| Sparse vs. extended local | 4.57% | 5.11% | 0.9970 / 0.9973 |
| Sparse vs. ordinary local | 5.32% | 5.15% | 0.9956 / 0.9971 |
| Extended vs. ordinary local | 7.30% | 7.31% | 0.9924 / 0.9945 |
| Ordinary vs. ordinary, groups 1–3 | 7.97% | 6.69% | 0.9910 / 0.9954 |
| Local Q1 vs. its former siblings | 7.39% | 9.05% | 0.9915 / 0.9905 |
| All sibling pairs (480 per projection) | 7.62% | 6.49% | 0.9917 / 0.9956 |

Across all sibling pairs, mean/SD divergence was 7.28/1.68 percentage points for K and 7.38/3.24 for V. P10–P90 was **5.31–9.33% K** and **4.73–10.35% V**. So K has the higher typical sibling divergence, while V has the wider distribution. Sparse V itself moved nearly twice as far as sparse K. No one measure licenses a blanket claim that either K or V specialized more.

**Depth:** median K sibling divergence reached 8.90–9.03% in layers **13, 15 and 16**. V was most differentiated near the bottom: **19.60% at layer 0**, about 10% at layers 1–2, versus 4.49–5.28% at layers 16–19. Among sparse Q1 alone, K drift was largest at layers 16–17 (2.00–2.10%) and V drift at layer 2 (3.91%); minima were layer 4 for K (0.69%) and layer 14 for V (0.78%). The complete layer data are not averaged away.

### Comparison with the original four KV heads

The right scale for interpreting sibling specialization is the separation that already existed between the four learned KV heads at migration. These are within-layer pairwise medians from the same FP32 master weights used above. Cross-group pairs use the four original heads at step 29,150, and at step 29,680 compare descendants whose original heads differed.

| Pair population | Pairs per projection | K / V normalized divergence | K / V weight cosine | K / V full-subspace overlap |
|---|---:|---:|---:|---:|
| Original heads, step 29,150 | 120 | **141.60% / 141.70%** | 0.00014 / −0.00056 | **11.97% / 9.57%** |
| Different original groups, step 29,680 | 1,920 | 141.61% / 141.70% | 0.00017 / −0.00073 | 11.95% / 9.57% |
| Same original group, step 29,680 | 480 | **7.62% / 6.49%** | 0.99710 / 0.99789 | **99.17% / 99.56%** |

The normalized Frobenius distance is not a percentage change from initialization: two equal-norm orthogonal matrices give `sqrt(2)` (141.4%). The original heads were close to orthogonal as flattened weights, even though their column spaces had some overlap. That separation is almost unchanged across former groups. Within a group, typical sibling separation is only about **1/19 of the original K separation** and **1/22 of the original V separation**. Sparse Q1 is closer still: its divergence from the extended-local sibling is **4.57% K / 5.11% V**. Taken together, the 16 heads still form four distinct families; the new directions within each family are measurable but much weaker than the separation already present at migration.

Median original cross-group overlaps at ranks 8/16/32 were **5.39% / 5.61% / 7.78% for K** and **1.51% / 3.04% / 5.72% for V**. See the [cross-group subspace JSON](artifacts/model_b_kv_specialization_study/cross_group_subspace.json) for per-layer pairs, all four ranks, means, medians, standard deviations and percentiles at both checkpoints. This is a comparison of **variation between heads**, not a comparison with the drift of a four-KV control trained on the same additional 1.618B tokens.

## Subspaces and effective operators

- At the latest save, all 80 concatenated sibling groups per projection measured **numerical rank 256** at `s > 1e-10 × s_max`, up from **64** at initialization. Median singular-value entropy rank rose **60.77 → 84.90 for K** (latest mean 84.16, SD 5.00, P10–P90 78.65–89.72) and **63.36 → 84.98 for V** (mean 87.26, SD 8.30, P10–P90 80.27–94.56). Group 0 rose less: **60.10 → 79.98 K**, **63.46 → 83.60 V**.
- This is mostly a tail of weak new directions. The leading 64 singular values still carry median **99.813% K / 99.847% V** of collective squared singular-value energy. Median 99%-energy ranks remained **61 K / 63 V**, and stable ranks stayed near **21.44 / 35.71**. This is evidence of increasing independent weight-space directions, not four equally strong feature banks.
- Leading subspaces need not behave like the complete column space. For local siblings in groups 1–3, median rank-8/16/32 overlaps were **0.9902/0.9885/0.9917 K** and **0.9881/0.9848/0.9869 V**. V's leading basis rotates more by this measure, although its complete subspace is more aligned. For sparse vs. extended siblings, the median largest full principal angle was **6.96° K and 4.77° V** (ordinary siblings: **11.27° and 5.95°**).
- Token Q/K/V are stored `[input, head channels]`; O has head channels as rows. For Q1 in the sparse layers, the pre-RoPE `Wq @ Wk.T` operator changed **4.65%** from initialization (median K-only **1.20%**, Q-only **4.36%**). The `Wv @ Wo` operator changed **30.47%** (V-only **2.33%**, O-only **30.42%**). The sparse output slice was already small: initial median `||Wo||F` **1.24**, versus current **5.97** for its local siblings. The sparse value-output operator's absolute change (**0.293**) was actually smaller than that of those siblings (**0.383**). The relative number is real but should not be read as evidence of larger sparse V rewriting or a stronger information pathway.

Each operator change is evaluated independently against the migration checkpoint at every exposure. The decomposition uses one-side changes with the other side fixed at initialization plus the bilinear interaction. Those components are not orthogonal; the JSON includes their Gram matrix. Rank statistics use singular-value probabilities `s/sum(s)` for entropy and squared singular values for energy. Principal angles use the left singular vectors (input feature spaces). These linear diagnostics omit RoPE, softmax and contextual activations.

## Trajectory and learning signal

| Added supervised tokens | All-sibling median divergence K / V | Sparse Q1 median drift K / V | Collective median effective rank K / V |
|---|---:|---:|---:|
| 0 | 0 / 0 | 0 / 0 | 60.77 / 63.36 |
| 10.4M | 0.147% / 0.126% | 0.014% / 0.024% | 61.60 / 64.14 |
| 376.9M | 3.35% / 3.02% | 0.39% / 0.81% | 73.07 / 74.48 |
| 1,603.1M | 7.58% / 6.46% | 0.98% / 1.90% | 84.81 / 84.89 |
| 1,617.9M | 7.62% / 6.49% | 0.99% / 1.91% | 84.90 / 84.98 |

The all-sibling median divergence grew at about **8.88 / 8.01 percentage points per billion** through +377M, then **3.44 / 2.80** through +1.618B. The most recent 14.76M-token interval still shows an increase. The available snapshots support **slowing, not stabilization**; the intervening 1.22B gap has no available snapshots, and this is not a matched architecture control.

**Muon:** at step 29,680, sparse Q1 accounts for a median **1.71% of summed K momentum norms** (P10–P90 0.87–3.18%) and **5.37% of V** (3.10–7.75%). The same Q1 when local is **19.61% K / 23.31% V**. In sparse layers, Q0 is **29.31% / 34.41%**, Q2/Q3 pooled **29.41% / 29.95%**. Sparse/short sibling momentum cosines are near zero by median (**−0.013 K / −0.041 V**), compared with **−0.051 / −0.205** among local siblings in groups 1–3. Sparse median absolute momentum norms are `1.09e-5 K / 2.78e-4 V` and momentum-to-weight norm ratios `1.46e-6 K / 4.20e-5 V`.

The large continuation milestones give similar shares (K about **1.7%**, V about **5.1–5.4%**). The earlier *single-document* raw gradient probe gave **0.79% K / 5.10% V**. The saved states confirm a nonzero independent signal, but **do not show that the sparse head now gets a substantially larger gradient share**. Momentum integrates other batches and optimizer history, and Muon orthogonalizes complete projection matrices. Raw gradients, activation similarity, and retrieval performance after training were not measured here.

## Artifacts and reproduction

- [Per-checkpoint inventory](artifacts/model_b_kv_specialization_study/checkpoint_inventory.json) and [aggregate statistics](artifacts/model_b_kv_specialization_study/aggregate.json) include means, medians, population SD, P10/P25/P75/P90 and extrema.
- [Latest per-layer/head data](artifacts/model_b_kv_specialization_study/model_b_65k_supervised_token_mix_extended_kv_offload.json), including all 16×16 cosines, sibling divergence, spectra, principal angles and operator terms. There are 12 per-checkpoint JSONs, including off-lineage controls. Use the filenames in `aggregate.json`.
- Plots: **weight cosine** [K](artifacts/model_b_kv_specialization_study/plots/k-weight-cosine-all-layers.svg) / [V](artifacts/model_b_kv_specialization_study/plots/v-weight-cosine-all-layers.svg); **full subspace** [K](artifacts/model_b_kv_specialization_study/plots/k-sibling-overlap-full.svg) / [V](artifacts/model_b_kv_specialization_study/plots/v-sibling-overlap-full.svg); **layer drift** [K](artifacts/model_b_kv_specialization_study/plots/k-by-layer.svg) / [V](artifacts/model_b_kv_specialization_study/plots/v-by-layer.svg); **sibling-divergence trajectory** [K](artifacts/model_b_kv_specialization_study/plots/k-siblings-vs-tokens.svg) / [V](artifacts/model_b_kv_specialization_study/plots/v-siblings-vs-tokens.svg); [collective rank](artifacts/model_b_kv_specialization_study/plots/collective-rank-vs-tokens.svg), [sparse momentum share](artifacts/model_b_kv_specialization_study/plots/sparse-momentum-vs-tokens.svg). Rank-8/16/32 overlaps and per-pattern drift plots are in the same `plots` directory.

```sh
env MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 10 .venv/bin/python -m research.model_b_kv.analyze_model_b_kv_specialization \
  --inventory research/model_b_kv/model_b_kv_specialization_inventory.json \
  --output research/model_b_kv/artifacts/model_b_kv_specialization_repro
.venv/bin/python -m research.model_b_kv.plot_model_b_kv_specialization research/model_b_kv/artifacts/model_b_kv_specialization_repro
```

This reads the snapshots present at execution time, so rotating production paths may select newer saves. The data files capture the exact selected counters and training-state digest. To reproduce the step-29,680 save specifically, its matching archive is `checkpoints/model_b_65k_supervised_token_mix_extended_kv_offload.zip`; extract only to a separate analysis directory if needed. Verification: six CPU tests passed (one CUDA test skipped), along with a data-schema check across all snapshots and XML parsing of all 18 generated SVGs.
