# Model D JEPA: what does rapid convergence establish?

**Investigation status: objective audit and read-only BF16 checkpoint evaluation complete.** Base `cc0a33d` plus the existing uncommitted JEPA work. Sections 1–9 record the initial audit while the trainer was active; §10 records the later GPU evaluation after the trainer and peer exited. No change to the training graph, coefficients, runtime or checkpoint format.

## Findings and limits

- **Demonstrated incentive:** at the first logged update, halving the raw projection scale would reduce the weighted covariance cost by 0.1710 and increase the variance cost by **at most 0.04593**. The current loss rewards contraction there even if no decorrelation occurs. This is not evidence that the optimizer actually followed that direction.
- **Expected finite-sample effect:** a population with independent unit Gaussian coordinates incurs expected covariance loss **16.484**, not zero, at the actual local batch size. The observed 18.243 is of that order but higher. Treating an accumulated update as one 2,048-example covariance calculation would underestimate this cost about 66-fold.
- **Separate issue:** positive uniform rescaling does **not** explain cosine rising from 0.118 to 0.980. The direction of the embeddings, the examples, or both changed. The regularizers are blind to a shared offset, which can make even unrelated examples nearly parallel. Alternatively, the model may learn genuine equivalences or shared vocabulary/templates. The logs do not distinguish these outcomes.
- **No demonstrated numerical or weighting defect:** independent FP64 losses/gradients and a real two-process CPU update agree with the implementation. A small post-update native decoder passes isolation probes. This is not hardware parity evidence for the running BF16 pair.
- **Discrimination is essential:** a deliberately order-blind control achieves 85.1% random 32-candidate Recall@1 but only 43.8% strict negative wins. A good random retrieval result is insufficient. These are **not Model D scores**.
- **Do not change training based on these results alone.** The most informative next experiment is the same screened bank evaluated on two independently published snapshots, early and late, including gradients and isolation. A single late snapshot can test current discrimination and geometry but not a history of contraction.

## 1. Actual graph, settings and accounting

Checked `research/model_d/jepa.json`, `ops/training/heterogeneous/configs/model_d_5070ti_peer_jepa.json`, the training command, `apps/training/jepa.py`, `mini_llm/{jepa,jepa_loss,jepa_peer}.py`, `mini_llm/model/semantic_head.py` and `mini_llm/checkpoint/jepa.py`. The live command identified an RTX 5080 owner and RTX 5070 Ti peer, AR, AdamW, BF16 mixed, 4,096 training context, 32 owner accumulation steps and paired peer profile (32 more). The profile uses packing width 256 and a 4,096-row residency budget; these are not the statistical batch size. The command requested validation every 100 and saving every 10 steps; cadence does not imply retention. The run's saved state was not opened to infer overrides.

Both views share the native decoder. `forward_body` yields **post-final-RMSNorm**, pre-vocabulary hidden rows. Content initializes a masked mean; no BOS is inserted, EOS is a CE target and excluded from semantics by default. The 1,024-wide state reads one shared set of keys and values three times, direct replacement, one head, 128-wide Q/K, 1,024-wide V/output. No positional query, EMA, predictor or stop-gradient. Final RMSNorm and linear projection give 512 raw coordinates. BF16 compute projections use FP32 readout, centering, softmax, cosine and loss reductions. One positive per logical row per side; no negative, padding row, or research metadata enters the objective. A distinct index is required; this does not guarantee a unique meaning.

For microbatch `m`, let `B=32`, `d=512`, `X=Z−mean_rows(Z)`, `C=XᵀX/(B−1)`, `O=C−diag(diag(C))`, `s_j=sqrt(C_jj+1e−4)`. Each side is centered **separately**, before cosine normalization. The two side penalties are averaged. With `M=64` equal-size microbatches, `T` all valid targets on both replicas, loss is

```text
CE     = sum of token NLLs / T  (each content token predicts its successor or EOS)
A_m    = mean_pairs(1 − dot(a,b)/(sqrt(a·a+1e−16) sqrt(b·b+1e−16)))
V_m    = mean_sides mean_j max(0, 1−s_j)
K_m    = mean_sides ||O||_F² / d
L      = CE + (ratio × warmup / M) sum_m (0.1 A_m + 0.1 V_m + 0.01 K_m)
```

Cost ratio 1, semantic warmup disabled, head LR multiplier 1. These are experimental weights, not tuned estimates. No global embedding statistics are exchanged. A has 32 samples, not 64, 1,024 or 2,048; likewise B. There are **128 different covariance matrices per update**. The owner draws one stream and partitions intact microbatches. The peer receives compute parameters including semantic weights (compact BF16 matrices, FP32 scales and optional alpha), not an independently optimized model. Each side uses global denominators before summation; peer reduction coefficients are `(1,1)`. Loss components and the separate final-norm gradient vectors are summed before reporting; the latter are normed after summation. Joint clipping precedes the two owner AdamW updates. `grad_weighting=supervised_tokens` applies to CE, not to the mixed gradient. Head state and its optimizer clock live in the paired checkpoint contract. See §7 for the independent check.

## 2. Loss verification and collapse gradients

`jepa_loss_audit.py` uses an independent NumPy FP64 implementation (`np.cov`, upper triangle counted twice, independent standard deviations), isolated coefficients, combined weights, an alternative mixed configuration and external scale. Let `r_a=sqrt(a·a+1e−16)` and `p` be the stabilized pair cosine. Before coefficients and the outer update denominator, the alignment gradient on A is `(p a/r_a² − b/(r_a r_b))/B`, and on B swap a and b. The two-side mean variance derivative for one view is `−X_ij 1[s_j<1]/(2d(B−1)s_j)`; the covariance derivative is `2 X O / (d(B−1))`. The separate means account for the factor 1/2. Centering the derivatives again is a projection onto zero column mean, an identity in exact arithmetic for these expressions. Both semantic branches feed the same shared backward graph. No gradient is stopped.

Seed 7319, NumPy 2.5.3, central differences on 12×5 inputs with `h=1e−4,1e−5,1e−6`. Maximum FP64 analytical vs difference absolute error `2.01e−10`; production FP32 vs differences `1.85e−8` absolute and `1.25e−7` relative L2. Across the analytical case comparisons, largest relative L2 discrepancy on non-negligible gradients `2.74e−6`. Tests also use absolute tolerances near zero. Independent Gaussian, identical positives, constants including zero, rank one, strongly correlated, orthogonally rotated and tiny (`1e−10`) inputs were exercised. Rotation preserves cosines and covariance eigenvalues, not generally per-coordinate hinges or off-diagonal energy.

Uniform scaling on one fixed Gaussian draw, B=32, d=512, production reductions:

| c | alignment | variance | covariance | weighted semantic |
|---:|---:|---:|---:|---:|
| .01 | .99925 | .98589 | .00000017 | .19851 |
| .1 | .99925 | .90032 | .00165 | .18997 |
| .25 | .99925 | .75187 | .06460 | .17576 |
| .5 | .99925 | .50404 | 1.03366 | **.16067** |
| 1 | .99925 | .05511 | 16.53863 | .27082 |
| 2 | .99925 | 0 | 264.61807 | 2.74611 |
| 4 | .99925 | 0 | 4233.88916 | 42.43882 |

The covariance penalty follows `c⁴` and its embedding gradient `c³`. Cosine invariance holds away from the stabilizer; it is not exact for near-zero vectors. At a constant embedding `V=.99` but the variance gradient is **zero** because X vanishes. In the isolated variance test about zero, perturbations `1e−10, 1e−8, 1e−6, 1e−4, 1e−2` gave gradient norms `6.67e−10, 6.67e−8, 6.67e−6, 6.67e−4, .04637`. Their inner products with the perturbation are negative: descent restores small differences, but its strength tends to zero. About a constant of 1, the two smallest perturbations rounded away in FP32. A high penalty alone is not reliable recovery from exact collapse.

## 3. Statistical batch size

Centered rank is at most `min(B−1,d)=31`. With exactly unit diagonal, `||C||²_F ≥ tr(C)²/31` implies `K ≥ 512/31−1 = 15.516`. This is **conditional** on those variances, not an absolute floor. Even with zero population cross-correlation, an unbiased sample off-diagonal has second moment `σ⁴/(B−1)` for independent Gaussian coordinates. There are `d(d−1)` ordered terms divided by d; averaging sides does not halve the expectation. Thus `E[K]=(d−1)σ⁴/(B−1)`.

Measured/theoretical K at σ=1, 16 independent paired trials per cell, 640 total. For B<d the simulation uses `||XᵀX||²_F=||XXᵀ||²_F` minus the **feature** diagonal, tested against dense FP64. Largest relative mean deviation 1.74%.

| B | 64 | 128 | 256 | 512 | 1024 |
|---:|---:|---:|---:|---:|---:|
|16|4.2078/4.2|8.5402/8.4667|16.9204/17|34.3959/34.0667|68.2586/68.2|
|32|2.0251/2.0323|4.1680/4.0968|8.2196/8.2258|16.5669/16.4839|32.9669/33|
|64|.9913/1|2.0258/2.0159|4.0209/4.0476|8.0782/8.1111|16.2724/16.2381|
|128|.4962/.4961|.9986/1|2.0159/2.0079|4.0213/4.0236|8.0554/8.0551|
|256|.2475/.2471|.4965/.498|.9987/1|2.0084/2.0039|4.0106/4.0118|
|512|.1235/.1233|.2484/.2485|.4999/.499|.9989/1|2.0011/2.002|
|1024|.0616/.0616|.1240/.1241|.2492/.2493|.5000/.4995|1/1|
|2048|.0308/.0308|.0621/.062|.1247/.1246|.2502/.2496|.4997/.4998|

At 32×512 the simulation SE of the mean is .06568. Weighted costs were .10024 alignment, .00540 variance, **.16567 covariance**, total .27130. Theory is about 90% of the first logged 18.243 in magnitude, **not** an estimate that 90% of its value was noise. The gap is larger than Monte Carlo uncertainty. A mere `(18.243/16.484)^(1/4) ≈ 1.026` coordinate scale under the idealized null could close it, but neither isotropy, Gaussianity nor that scale is established. Measure per-side variances and population correlations before attributing the difference.

Same 2,048 Gaussian pairs: average of 64 local costs **16.5090**, global **.250206** (65.98×). Separate production-gradient experiment on 8×32 vs one 256: K `16.6241` vs `2.01585`, gradient norm `.135651` vs `.019299`, cosine `.831371`. Larger statistical batches change gradient direction, not just amplitude. Changing the cost ratio cannot reproduce this.

## 4. What can be inferred from the supplied history?

Steps, CE and losses are user observations, not checkpoint measurements. Token counts are an independent deterministic campaign replay. `P=K/(1−V)⁴`, `S=.1(1−cos)+.1V+.01K`. S/CE is a loss ratio, **not** a gradient ratio.

| step | targets | CE | cos+ | V | K | P | S | S/CE | radial lower bound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|175,462|10.5782|.1182|.0815|18.243|25.632|.278760|2.64%|+.637870|
|10|1,749,775|9.4094|.5603|.3347|7.2099|36.801|.149539|1.59%|+.221866|
|20|3,502,664|7.2002|.8845|.6428|1.1718|71.979|.087548|1.22%|+.011152|
|40|7,006,488|3.8941|.9516|.6794|.6725|63.656|.079505|2.04%|−.005160|
|60|10,507,196|2.2786|.9692|.6614|.7372|56.084|.076592|3.36%|−.004372|
|88|15,420,079|1.4287|.9801|.5614|.9599|25.939|.067729|4.74%|−.005464|

`1−V` is exactly the mean of **clipped, epsilon-smoothed** sample standard deviations, not the RMS deviation, the raw norm or a global scale. It decreases from .9185 to .3206 then rebounds to .4386. Similar endpoint proxies hide a 2.8× rise at step 20. P is neither the requested normalized covariance nor an average of per-matrix normalized penalties. At step 88 the weighted components are .001990 alignment, .056140 variance, .009599 covariance. The variance term now dominates the logged semantic **value**.

**Counterfactual projection rescaling.** Scale only `W_P` by `0<c≤1`; the LM branch is unchanged. For each coordinate `sqrt(c² var+ε) ≥ c s`, so the hinge increase is at most `(1−c) min(s,1)`. Averaging gives

```text
Δ(regularization) ≤ .1 (1−c) (1−V) − .01 (1−c⁴) K.
```

At c=.5 the upper bounds are −.125103 and −.034328 at steps 1 and 10. Even a worst-case .1 increase from attenuation of stabilized positive cosines cannot reverse the first sign. Ignoring tiny cosine stabilization effects for nonvanishing embeddings, the left radial derivative at 1 is at least `.04 K − .1(1−V)`. Positive values imply locally beneficial shrinkage, including step 20; negative **lower bounds** at 40–88 are inconclusive. This reasoning refers to a fixed batch and pre-update weights, not to actual AdamW steps or to the trajectory of norms.

**Independent common-direction shortcut.** Centered penalties ignore addition of the same vector to all rows. Generate `a,b` by splitting `default_rng(6083).standard_normal((8192,512))` in half, set `b=.5*a+sqrt(.75)*b`, add a scalar to every coordinate of both views. Unrelated uses B rolled by one. FP64 results:

| offset | cos+ | unrelated | pooled K | effective rank |
|---:|---:|---:|---:|---:|
|0|.499373|.000077|.078228|492.342|
|10|.995058|.990122|.078228|492.342|
|100|.999950|.999900|.078228|492.342|

This is a statement about output space; it does not posit a literal bias in `W_P`. Directional concentration can coexist with high centered rank. Centering restores the same discrimination in this synthetic example. Scale, direction and dimensionality must be diagnosed separately.

## 5. Independent held-out evaluation bank

`jepa_bank.py` uses the independent generator's `UnifiedGenerator` with seed 6083, starting index 81,000,000, section weights 3:4:3:2, number maximum 60, auto representations and negative rate .5. It re-verifies selected records with the generator and Z3 5.5.0 and tokenizes the actual chosen representations, not always English. Campaign eval rows in the scanned shards comprised only `connected_schedule` 5,848, `event_transfer` 4,222 and `spatial_displacement` 1,413. This is not a claim about all shards. A separate generated bank avoids restricting this investigation to those three families. It tests new instances, not necessarily unseen symbolic templates or out-of-generator generalization.

The builder independently replays the native training stream with seed 42, verifying IDs against research records offline. No trainer cursor is advanced. Through step 88: **180,224 pairs, 15,420,079 targets**, 166,781 unique conservative grounding keys, 353,309 distinct content sequences. Only nine repeated keys inside groups of 32. Unique keys at steps 1/10/20/40/60/88: 2,047/20,104/39,665/77,875/115,329/166,781. Index uniqueness is not instance uniqueness, but pervasive identical microbatch inputs are not supported by this screen.

Keys use the generator's coverage instance, canonical problem, domain, sorted active names, predicates and unit, excluding inactive slots. This conservatively merges some role permutations; it is not a universal equivalence oracle. Matching keys and exact token sequences against the prefix and already selected examples were excluded (468 grounding, six token-overlap rejections). A different key is used for unrelated comparisons; collisions in meaning beyond this procedure remain possible. Do not infer independence beyond the screened prefix. For comparisons including later snapshots, rebuild **one** common bank with `--screen-pairs` at least the maximum processed count (within the first campaign pass) and the correct seed. The evaluator flags uncovered campaign/seed/count combinations. Screen identity is not proof of undisclosed prior pretraining history.

Final bank: **4,096 pairs, 2,046 verified negatives**, 18 families, 16 mutation types, 2,791 name sets, 460,971 content tokens including C, longest view 194. Not family-balanced. Two examples of a mutation are not a reliable estimate.

```text
records   df9b9459ea998623d15fd58dac70133a99283722efa8635e93b1b7479770f324
tokenizer 20781a3078c60fd5a7634fba801b0a76943e5f993f0b1eaa61b0a4238922f2ba
campaign  a20817116c11f9a9629be29b1232076fd03ac57c3191d6097619bade21b212a2
```

## 6. Measured lexical control — not a checkpoint

Count tokens by `token_id % 512`. This is order-blind, with collisions, no learned weights, model, attention or logic engine. Raw and centered comparisons use identical rows. Centering subtracts **one shared A+B mean**, including from C. An exactly zero vector maps to zero and is counted. Strict accuracy counts `positive − negative > 0`; exact ties fail, and near ties `|margin|≤1e−6` are separately reported. Negative margins use only matched triples, so subtracting the full-bank mean positive and triple-only mean negative is incorrect.

| statistic | raw | centered |
|---|---:|---:|
|positive mean / median / SD|.7643 / .8724 / .2651|.7629 / .8401 / .2207|
|positive p05 / p95|.0741 / .9462|.1510 / .9349|
|unrelated mean / median / SD|.3081 / .2856 / .2069|.0242 / .0221 / .3280|
|positive minus unrelated mean|.4561|.7387|
|negative mean|.7569|.7516|
|strict wins|897/2046 (43.84%)|1198/2046 (58.55%)|
|exact ties / near ties|576 / 576|13 / 19|
|margin mean / median|.00486 / 0|.00798 / .000096|
|margin p05 / p95|−.05585 / .10056|−.05426 / .10490|

Raw tie rate 28.15%; do not compare strict accuracy mechanically to 50% without accounting for ties. Centering can break lexical ties without adding information about order. The control is particularly weak on reversals. Results by family (P/M = positive/negative counts, margin = raw mean, accuracies in %):

| family | P/M | cos+ | ties | raw | margin | centered |
|---|---:|---:|---:|---:|---:|---:|
|bool_contraposition|8/2|.6694|2|0|0|0|
|connected_schedule|1524/746|.8903|64|57.64|.0073|64.34|
|event_transfer|105/52|.6485|3|69.23|.0455|73.08|
|inventory_gap|364/176|.9321|71|36.36|.0016|50.00|
|inventory_range|409/221|.9145|168|13.12|.0003|55.20|
|inventory_split|370/198|.8579|151|6.06|−.0009|47.47|
|order_chain|97/52|.4221|1|28.85|−.0851|26.92|
|quantity_anchored|271/113|.5718|24|57.52|.0553|63.72|
|quantity_comparison|68/44|.5139|7|50.00|.0179|56.82|
|quantity_difference|115/55|.5121|19|63.64|.0243|80.00|
|relation_converse|111/51|.3164|3|25.49|−.1614|47.06|
|relation_multiple|146/77|.3954|9|50.65|.0307|28.57|
|relation_symmetric|61/30|.5098|0|76.67|.0321|96.67|
|spatial_diagonal|83/42|.6050|1|52.38|.0007|35.71|
|spatial_direction|72/36|.5857|10|5.56|−.0262|22.22|
|spatial_displacement|138/64|.6176|13|64.06|.0357|79.69|
|time_difference|108/62|.5291|28|53.23|.0204|87.10|
|time_order|46/25|.4592|2|64.00|.0102|72.00|

| classification or mutation | M | ties | raw % | mean margin | centered % |
|---|---:|---:|---:|---:|---:|
|incompatible|1138|395|32.16|−.0012|52.02|
|a_entails_b|502|92|60.16|.0298|65.34|
|b_entails_a|273|76|57.14|.0142|74.73|
|partial_compatibility|133|13|54.89|−.0568|55.64|
|add_duration|135|0|81.48|.0134|85.93|
|argument_exchange|62|11|16.13|−.1352|19.35|
|atomic_negation|106|4|67.92|.0277|85.85|
|change_count|288|222|9.03|−.0003|45.83|
|change_gap|176|61|53.98|.0027|69.32|
|change_participant|69|0|91.30|.0120|89.86|
|comparison_reverse|116|21|12.93|−.0428|25.86|
|constraint_removal|199|0|68.84|.0486|49.25|
|exact_unit_gap|36|0|94.44|.0573|94.44|
|implication_reverse|2|2|0|0|0|
|number_change|184|84|51.09|.0161|80.98|
|remove_fact|184|0|80.43|.0282|88.04|
|reverse_difference|182|3|7.69|−.0156|9.89|
|reverse_gap|86|0|58.14|.0021|58.14|
|tighten_range|102|76|11.76|.0000|52.94|
|widen_range|119|92|14.29|.0005|57.14|

Classifications refer to the generator's negative comparison, not to the equivalent A/B pair. One-way entailment and partial compatibility are **not contradictions**. The JSON also breaks down section, atomic occurrences and AST depth of A, and next-power-of-two upper bound of max(A,B) content length. For example, one/two/three/four atomic occurrences give raw positive means .5165/.5849/.8958/.8747; lengths ≤8, 9–16, 17–32, 33–64, 65–128, 129–256 give .3477/.6714/.7463/.8002/.7570/.6596. Family mix confounds length and complexity.

### Retrieval

Fixed random permutation (941) or blocks sorted by family, active names and A token set. In hard blocks, replace one nonmatching B with the query's own verified C where available (2,046 queries at every size); includes changed numbers and relationships. Grouping enriches similar candidates, not a guarantee that every pool has identical entities. Hard versus random changes both grouping and injection. Match any known positive key; rank is one plus the number of invalid candidates scoring at least the best valid cosine minus `1e−12`. This pessimistic convention prevents a constant encoder winning by position. All 4,096 queries used here; for other bank sizes incomplete final blocks are omitted and counts reported. Unrelated similarity uses a separate fixed permutation (609) rotated to exclude matching keys.

| pool | size | raw R@1 | R@5 | R@10 | MRR | centered R@1 | centered MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
|random|32|.8513|.9426|.9595|.8944|.8521|.8920|
|random|128|.7554|.8962|.9275|.8200|.7693|.8260|
|random|512|.6199|.8320|.8679|.7162|.6418|.7295|
|random|1024|.5251|.7883|.8398|.6420|.5515|.6602|
|hard|32|.3765|.8401|.9268|.5773|.4329|.6106|
|hard|128|.3237|.7405|.8252|.5074|.3735|.5412|
|hard|512|.2964|.6980|.7773|.4686|.3433|.5044|
|hard|1024|.2871|.6592|.7561|.4499|.3286|.4834|

### Geometry

All population calculations use FP64 and unbiased centered covariance, excluding C. `K_norm=K/((tr(C)/d)²+1e−12)`, `R_ij=C_ij/sqrt(C_ii C_jj+1e−12)`, correlation penalty `||offdiag(R)||²_F/d`. The diagnostic epsilon is independent of the training hinge; this stabilized R need not have exactly unit diagonal. The normalized penalty is only approximately scale-invariant near its floor. For covariance eigenvalues clipped at zero for rank summaries, normalize to p, report `exp(−Σ p log p)` and `1/Σp²`, both zero for a constant bank. Save full eigenvalues including numerical residues. The pooled population has 8,192 rows, not 8,192 independent situations.

| control | K | K_norm | correlation penalty | effective rank |
|---|---:|---:|---:|---:|
|A|2.8137|45.0887|2.1788|27.08|
|B|2.5700|44.4550|2.1101|28.45|
|pooled|2.6730|44.4891|2.0736|28.02|

Pooled participation ratio 8.105; 71/134/284 dimensions explain 90/95/99%. Top five covariance eigenvalues 37.233, 17.617, 12.072, 6.132, 4.789; correlation 19.858, 14.244, 10.257, 8.450, 6.759. Mean norm 10.969 (SD 6.722, p05/median/p95 3.606/9/23.810), norm of mean 6.325, mean coordinate SD .3066, mean variance .2451, no variance ≤1e−12. The same control re-centered locally by side on 128 groups of 32 yields V=.7922, K=4.8219, mean local K_norm=74.986. These bank-order local groups mimic the statistic, not the actual training draws.

## 7. Peer, gradient, isolation and iteration checks

`tests/test_jepa_peer_audit.py` runs a **real subprocess on NumPy**, two owner microbatches of 8 and 23 targets, one packed peer microbatch of 71, two pairs each. The independent serial path uses unpacked native decoder/head VJPs, materialized FP64 logits and log-sum-exp CE over 102 targets, separate FP64 local regularizers and equal one-third semantic weights. Peer gets 69.6% of tokens but **33.3%** of semantic weight. Nondefault ratio 2.5, first warmup factor .5, residual head, LR multiplier 2. Reference uses the same AdamW implementation, not a separate optimizer validation.

CE 3.626088, semantic .198412, total 3.824500. Maximum absolute error across logged metrics `2.47e−7`. Compared all 28 backbone and 8 head gradient tensors, parameter deltas, AdamW masters and both moments. Relative L2 errors:

| replay / clip | backbone grad | head grad | backbone delta | head delta |
|---|---:|---:|---:|---:|
|off / inactive|3.81e−7|3.47e−7|2.16e−5|1.41e−6|
|on / .25|3.85e−7|3.53e−7|2.22e−5|4.99e−7|

Preclip norm 4.07118; maximum absolute delta discrepancy `2.86e−7`. Existing peer tests also cover swapping batch order and exact paired checkpoint restart on CPU. No evidence of a semantic token-weighting bug. **Not tested here:** CUDA BF16 kernels, peer transfer overlap/races or paired GPU restart.

### Positive-control probes, not the live model

`jepa_probes.py` evaluates five separate preclip backward graphs, not differences between mixed gradients. One held-out microbatch, per-token CE and separate weighted components; total semantic is a fresh VJP. Ratios and cosines use concatenated parameters of each selected block (including FFNs/norms). Undefined quantities are null. Only gradient buffers are used and cleared; no optimizer loaded. The head has no CE path. The supplied initial final-norm ratio `.0084975/.01732 ≈ .491` cannot be extrapolated to step 88.

For a controlled check after one synthetic AdamW update, use `tests.test_jepa_probes._setup()` (24-wide, three blocks, two residual reads, EOS included), `PAIRS`, `EOS`, `pair_batch(...,96,include_eos=True)`, LR `1e−4`, fresh AdamW per parameter group; then `gradient_report(...,scale=.04)` and `isolation_report(...)` without further updates. The following are **fixture-only** gradient norms; the fixture has different coefficients and architecture.

| component | CE | weighted A | weighted V | weighted K | combined semantic | ratio | cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
|first block|.34294|.14791|.07531|.19174|.18579|.542|−.061|
|middle|.33357|.14438|.07218|.16934|.16528|.495|.006|
|last|.30771|.12872|.06028|.14426|.16610|.540|−.043|
|final RMSNorm|.01855|.00583|.00234|.00530|.00585|.315|.017|
|Q|0|.01792|.00615|.01317|.02157|—|—|
|K|0|.01683|.00644|.01453|.01966|—|—|
|V|0|.01420|.00890|.02023|.01904|—|—|
|O|0|.01129|.00789|.01782|.01445|—|—|
|P|0|.01483|.00998|.01995|.01756|—|—|

**Isolation:** same fixture, 27-row anchor, convolution window 16, stride 16, sparse phases 4/9/15 with 2/2/1 keys. Compared independent execution with preceding partner, modified partner, shifted partner, unrelated and incompatible-labeled synthetic neighbour, padding changes, starts 16/32 and after intervening forward. No skipped cases. Largest final hidden error `4.77e−7`, embedding `3.58e−7` absolute; intervening forward exactly unchanged. A preceding neighbour was inside convolution range. The synthetic label is a layout test, not a solver verdict. An injected leakage test demonstrates sensitivity. The full graph exercises causal convolution, local and historical attention and reset positions; the coverage fields are geometry, not independent kernel traces. Production-weight isolation is **not established**.

**Iterations:** the evaluator takes actual attention probabilities and output branches from the native forward tape. It reconstructs the exact state sequence (including residual alpha), applies the same final RMSNorm/projection at depths 0…N, and asserts exact agreement with the native final output. Earlier readouts were not directly optimized. For each positive population it records state norm, relative L2 change, consecutive cosine, entropy in nats, entropy/log(valid length) (0 for singleton), maximum weight, successive total variation, state eigenspectrum and effective rank. Each projected depth has raw and centered positive, unrelated and negative comparisons. In the two-read fixture: entropy 1.773→1.988, normalized .758→.923, max weight .441→.296, relative change .928→.569, state cosine .680→.943, attention TV .287. High state cosine alone cannot tell whether discrimination improved. Compare depth-specific margins on actual weights before removing reads.

## 8. Snapshot protocol and reproducibility

Inventory under `checkpoints/` excluding the active trial and its rotating backup found **no independent `optimizer_state/auxiliary.npz`**. The other paired trial had config/tokenizer only; conventional checkpoints cannot supply a trained head. Steps 0, 10, 20, 40, 60, 80, 100 and later are all unavailable as independent paired snapshots. Nothing was inferred about the contents or retention of the live directories. Thus there are no trained histories yet for raw or centered cosines, verified discrimination, rank, norms, normalized penalties, iteration gains, gradient ratios or isolation. Do not substitute the lexical or tiny-fixture measurements for those histories.

From repository root, choose fresh output names in an existing offline scratch directory. `jepa_loss_audit` creates a fresh directory under `/tmp`. The bank builder needs the sibling generator, its Z3 environment and the original tokenizer; evaluation of an existing bank does not need Z3. The following examples use the local Python 3.12 layout.

```sh
export MINI_LLM_BACKEND=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
nice -n 15 .venv/bin/python -B -m research.model_d.jepa_loss_audit
PYTHONPATH=../logical_pair_generator:../logical_pair_generator/.venv/lib/python3.12/site-packages \
  nice -n 15 .venv/bin/python -B -m research.model_d.jepa_bank \
  --dataset ../logical_pair_generator/production/jepa_10m \
  --tokenizer ../logical_pair_generator/tokenizer.json --screen-pairs 180224 --output /tmp/heldout-88.json
nice -n 15 .venv/bin/python -B -m research.model_d.jepa_evaluate \
  --bank /tmp/heldout-88.json --lexical --output /tmp/lexical-88
```

Only once **independent inactive snapshots** have been supplied, replace the illustrative paths below. Do not point this at an active save target or `.previous`. The confirmation is mandatory; `/proc` guards explicit local training paths on Linux but cannot certify inactivity. The evaluator is intentionally CPU-only, potentially expensive on 713M parameters and 461K tokens. Schedule separately with adequate resources, not against a busy trainer.

```sh
nice -n 15 .venv/bin/python -B -m research.model_d.jepa_evaluate \
  --bank /tmp/heldout-88.json --snapshot /offline/early/model_D --snapshot /offline/late/model_D \
  --confirm-inactive --probes --batch-size 8 --output /tmp/paired-history
```

The reader checks bank record fingerprint, tokenizer bytes, config, native compute parameter names/shapes/finiteness and semantic `weight.*` arrays. It uses `load_checkpoint(skip_optimizer=True)` and never restores masters or moments. Stored BF16 values are promoted to **CPU FP32**; this is not bitwise BF16 replay. Length-sorted independent rows, masked CE from chunked LM projection over positives only, no truncation; outputs restored to bank order. `--probes` uses the first configured microbatch and the saved phase-step scaling (first update at step zero); it is a fixed diagnostic, not an estimate of a complete 64-microbatch update. Probe memory includes FP32 gradient buffers and selected CE copies. Without probes, parameter gradients are not allocated.

`history.json` indexes snapshots in input order and records bank identity, CE, discrimination, local and pooled geometry and gradient summaries. Each numbered folder has `report.json` and `arrays.npz`: IDs, A then B then available C embeddings, shared and per-side means, SDs, covariance/correlation matrices and spectra; model mode also saves positive states and all projected depths. Inspect coverage and skipped cases. The read-only roundtrip tests used synthetic post-update checkpoints, checked all file bytes unchanged, independently computed CE and separate-view embeddings, and tested N=0, replacement and residual updates.

Validation command (NumPy, 122 passed, 3 skipped):

```sh
PYTHONDONTWRITEBYTECODE=1 nice -n 15 .venv/bin/python -B -m pytest -p no:cacheprovider -q \
  tests/test_jepa*.py tests/test_semantic_head.py tests/test_model_d_jepa.py tests/test_model_d.py --tb=short
```

## 9. Decision criteria, not production recommendations

1. **Contraction:** compare actual norm distributions, mean-vector norm and coordinate variances against global K, K_norm and correlation on the same bank. Falling K with stable normalized geometry and retained margins suggests scale, not improved decorrelation. Lower magnitude alone need not hurt cosine. If harmful contraction is confirmed, a single coefficient ablation (e.g. less covariance relative to variance) tests the tradeoff. A common cost ratio does not adjust that balance. Increasing variance weight cannot restore an exactly constant embedding by itself.
2. **Local statistical pressure:** if local K dwarfs population K on trained embeddings, compare larger *differentiable* statistical groups, holding examples, CE denominator, updates and schedule fixed. Two 2,048×512 FP32 embedding arrays are 8 MiB, plus 8 MiB for VJPs; retaining decoder tapes is the large cost. One option is global counts, sums and second moments per side, then replay identical microbatches and apply the exact globally centered VJP to every row with unchanged weights, RNG and layout. Two dense FP32 second moments cost 2 MiB before communication. Replay, synchronization, centering precision and resident memory must be measured. A detached queue alone does not differentiate all rows.
3. **Scale-normalized or correlation penalty:** only if scale exploitation is measured. Either reduces radial sensitivity away from the epsilon floor; neither removes finite-sample correlation noise, the rank limit, or a common mean. Near-zero variance denominators can magnify gradients. Retain explicit variance protection and verify the full derivative including the normalization.
4. **SIGReg alternative:** LeJEPA's sketched isotropic Gaussian regularization tests random one-dimensional projections against a standard Gaussian via characteristic functions. An uncentered target constrains location as well as scale. It avoids a dense feature covariance but small B still gives noisy distribution estimates, finite projections can miss directions, and symmetric/degenerate cases need explicit gradient checks. For P projections and F quadrature points compare roughly `O(BdP+BPF)` against `O(Bd²)`; test projection-seed variance, FP32 stability and synchronization before drawing speed conclusions. No SIGReg implementation or empirical superiority claim here.
5. **Logical failures:** high random retrieval but weak matched margins, especially exchange, reversal, numbers, time and fact removal, would motivate a separately authorized experiment on verified, disjoint training negatives. Preserve entailment direction and compatibility; never train on this bank. If a common direction dominates, inspect centered separation and gradients first; increasing centered VICReg weights alone cannot address a translation.

For any future intervention change one factor at a time. The final criterion is downstream CE learning at matched supervised tokens and compute on natural language, mathematics, code and reasoning against a CE-only control. Neither a low auxiliary cost nor a passing numerical test proves downstream benefit.

## Matched step 100: recovered owner output and control replay

The original owner console excerpt supplied by the user covers complete updates 73–100. It is not a checkpoint or a complete run history. At 100 both runs had 17,527,203 supervised targets and 204,800 pairs. The ratio-one validation column is from the excerpt; the ratio-zero column is a native BF16 replay of the first 32 evaluation pairs using the retained control checkpoint, matching its saved eval cursor. The other replay batches are not historical observations of earlier weights.

| Post-update validation | Ratio 0 | Ratio 1 |
|---|---:|---:|
| Positive cosine | .8234 | .9809 |
| Unrelated cosine (all mismatched A/B) | .6448 | .9632 |
| Positive minus unrelated | .1786 | .0177 |
| Mean embedding norm | 22.909 | 47.036 |
| Centered effective rank (64 rows) | 11.47 | 25.13 |
| Strict negative wins | 0/4 | 3/4 |
| Mean positive-negative margin | −.01268 | −.0004 |

Unrelated similarity rose more than positive similarity, reducing the raw gap about tenfold even at equal exposure. The higher centered rank rules out a simple inference of lower dimensional diversity from that gap alone. The negative comparison has only three incompatible and one partially compatible example; 3/4 wins with a negative mean margin means the loss outweighed the three gains. This is not a reliable population accuracy estimate.

JEPA training CE at steps 73/80/88/90/95/100: 1.7999/1.5845/1.4287/1.3833/1.2962/1.2272. At 100 total loss 1.2938 includes semantic .0665 (alignment .0017578, variance .052847, covariance .011898). Final RMSNorm preclip semantic gradient norm .0005271 vs CE .030567, ratio **1.72%** vs the earlier reported initial ~49%. This is one parameter group, not whole-backbone attribution. The historical trainer did not report validation CE. Do not compare 1.2272 to the control's offline held-out CE 1.2342 to infer a training speed advantage.

## 10. Trained checkpoints: steps 490 and 500

After the trainer and peer exited, evaluated complete checkpoints at 85,892,885 and 87,650,966 training tokens, respectively. Used native BF16 compute on the idle RTX 5070 Ti, independent length-bucketed rows, no optimizer or backward pass. Population calculations remain FP64 on CPU. This is not a packed training-path or cross-device parity test.

Bank: 4,096 positive pairs and 2,041 verified negatives, all 18 families. Screened the first **1,024,000** training pairs against exact token overlap and conservative grounding keys; replay matched the saved 87,650,966 targets. The ordinary candidate mix lost `bool_contraposition` after screening, so a targeted prefix was generated with the same seed and the family restricted to `bool_contraposition`, weights `[3,0,0,2]`, indices 82,000,000–82,009,999, deduplicated by grounding before mixing with the ordinary candidates. Survivors still passed the same checks. Only three boolean and three time-order pairs survived, so the results for these families are not robust. Bank row hash `7650fd916bc70327a0f32524e3e309738f5c7ba2c8c13362485d5e46aa6ee852`.

| Metric | Step 490 | Step 500 | Token-count control |
|---|---:|---:|---:|
| Held-out CE | .75752 | .75712 | — |
| Raw positive cosine | .99829 | .99827 | .77817 |
| Raw unrelated cosine | .99430 | .99440 | .31876 |
| Centered positive cosine | .69699 | .68538 | .77403 |
| Centered unrelated cosine | −.00111 | −.00177 | .01914 |
| Raw strict negative wins | 52.03% | 52.33% | 44.10% |
| Centered strict negative wins | 53.41% | 53.06% | 58.79% |
| Raw mean negative margin | .0000484 | .0000423 | .0056696 |
| Raw incompatible wins | 46.96% | 46.16% | 32.77% |
| Raw random R@1 (32 / 1024) | 89.89% / 44.17% | 90.21% / 43.85% | 86.67% / 53.39% |
| Raw hard R@1 (32 / 1024) | 36.40% / 19.95% | 35.67% / 19.60% | 36.96% / 27.66% |
| Mean norm / norm of mean | 149.63 / 149.21 | 151.69 / 151.27 | 11.15 / 6.60 |
| Pooled covariance / normalized | .12844 / 2.01176 | .12893 / 1.98346 | 2.73664 / 46.25825 |
| Pooled correlation penalty | 2.00475 | 1.97643 | 2.10204 |
| Pooled effective rank / PR | 212.55 / 169.89 | 215.18 / 171.50 | 29.06 / 8.08 |
| Local K / mean local normalized K | 1.17035 / 18.28813 | 1.19082 / 18.27759 | 4.88692 / 76.12273 |

**Directional concentration is measured, not hypothetical:** the norm of the mean at step 500 is 151.27 against a mean embedding norm of 151.69 (about 99.4% of mean squared norm is in the shared mean). But the embeddings are not constant: centering separates positives from unrelated examples, and covariance retains substantial rank. This residual information is not enough for strong logical discrimination. Compare raw lexical wins with care: the control tied 594 cases, whereas neither model checkpoint tied exactly. Even after centering, model hard retrieval falls below the lexical control. No material improvement in hard discrimination is evident over these ten updates; no early checkpoint is available to establish when the common direction emerged or whether early magnitudes contracted.

At step 500 the third read has consecutive state cosine `.9915`, relative change `.1061`, and attention TV `.1221`. Centered strict negative wins at readouts 0–3 are **51.94%, 53.36%, 51.74%, 53.06%** using the final-trained projection. The third read recovers some discrimination relative to the second but does not beat the first on this endpoint. That is not a substitute for a matched one-read training experiment. Projection weight singular values span `.324–5.076`; their Frobenius norm rises from `24.35` to `24.42`, so a rank-deficient projection does not explain the observed concentration.

Reproduce using `MINI_LLM_BACKEND=cupy` and the UUID of one confirmed-idle GPU, with `--batch-size 32`, both `--snapshot` arguments in chronological order, `--confirm-inactive`, and **without `--probes`**. The bank, both reports and arrays are under `/tmp/jepa-loss-audit-spn4ok6t/heldout500.json` and `/tmp/jepa-loss-audit-spn4ok6t/gpu-490-500/`; the matched lexical report is in `lexical500/`. Trained gradients and packed isolation are not measured here. The next causal comparison is a same-initialization, same-stream `--jepa-cost-ratio 0` control, then identical downstream CE training at matched token budgets. It does not require altering either evaluated checkpoint.
