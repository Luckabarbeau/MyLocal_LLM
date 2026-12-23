# Model D: local computation versus historical retrieval

Date: 2026-12-22. **Status: review of saved evidence and proposed experiment; the requested four-condition CE experiment has not been run.**

## Executive assessment

The hypothesis is plausible: a strong convolution/FFN/local-attention stack could achieve good next-token loss without acquiring reliable explicit retrieval. The available saved Lab measurements establish that convolution affects at least one prediction, but do **not** establish that it suppresses historical attention, that historical attention is weak, or that the mechanisms operate independently.

Two constraints prevent an immediate faithful experiment with the current tools:

1. A Model D trainer was active during inspection, using `checkpoints/model_D`, `logs/model_D.csv`, and a heterogeneous peer. Its published metadata reported step 14510 at one instant; this is not a frozen model identity. No checkpoint weights were copied, hashed, or loaded, and no GPU analysis was run.
2. The current short-study adapter supports at most 512 prediction positions and has no exposed distance-only attention-mask intervention. At cutoff W=512, none of those positions has a key outside the window. Whole-head ablation is not a valid substitute.

The next useful experiment is the exact paired 2×2 below on one approved immutable checkpoint generation, using longer held-out inputs. It requires a diagnostic-only mask extension and a bounded longer-sequence scoring path, not a change to training defaults.

## Sources and measurement boundary

The saved report files were read directly, and numerical summaries were obtained using the same `devtools.diagnostics.lab_agent_tools.query` API used by the GUI agent. Query results, source paths and selected recorded metadata are saved in:

`research/model_d/artifacts/local_context_review_20261222/evidence.json`

These R labels apply to this review only; they are not live GUI session pins.

| Reference | Existing report under `devtools/diagnostics/artifacts/` | Recorded measurement |
| --- | --- | --- |
| R1 | `20261221_111918_168696_snapshot/report.json` | Step 13230, `math_primes_medium`, 25 predictions |
| R2 | `20261221_113606_995392_snapshot/report.json` | Step 13250, `science_stars_medium`, 26 predictions |
| R3 | `20261221_113649_268752_snapshot/report.json` | Step 13250, `code_python_medium`, convolution study |
| R4 | `model_D_lab_01/report.json` | Historical training overview ending at step 13069 |

Saved hashes were read as provenance, not recomputed or independently verified. R1 and R2 differ in both sample and step; their losses are not a longitudinal comparison. R3's step matching R2 does not itself prove identical weights. The saved training report is not a current training assessment.

## What the existing evidence says

### 1. Historical training CE improved in the inspected windows

R4 records supervised-token-weighted training CE:

| Updates | CE, nats/token | Median logged gradient norm | Maximum logged gradient norm |
| --- | ---: | ---: | ---: |
| 12970–13019 | 2.362714 | 0.077081 | 0.629011 |
| 13020–13069 | 2.340158 | 0.074388 | 0.224820 |

This is a descriptive improvement of approximately 0.02256 nats/token with similar median gradient scale. It supports continued fitting in those windows, not a conclusion about retrieval or optimization pressure on individual attention heads. The report flags four duplicate updates, resolved by retaining the last valid row per step. Its validation observations fluctuate substantially; they are not a matched-document trend in this review.

The user-reported improvements in technical/scientific predictions, tiny gains beyond 8K, and persistent short-distance synthetic retrieval failures have **not been independently remeasured here**.

### 2. Short teacher-forced predictions are measurable, but not historical retrieval

R1 records CE 1.839611 nats/token and top-1 accuracy 0.56 across 25 predictions. R2 records CE 3.018631 and accuracy 0.307692 across 26 predictions. These are two different benchmark prefixes, not representative corpus estimates or evidence of improvement between checkpoints.

All inputs are far shorter than the ordinary 512-token attention window. They cannot establish whether distant keys help.

### 3. Branch scale is heterogeneous, not a measure of usefulness

The GUI query `group R1 branches delta_input_ratio operator` summarizes `||branch delta|| / ||incoming residual||` over 16 layer rows per operator. The corresponding R2 query uses its separate sample:

| Operator | R1 median | R1 maximum | R2 median | R2 maximum |
| --- | ---: | ---: | ---: | ---: |
| Convolution | 0.03726 | 3.74491 | 0.04030 | 3.61677 |
| Convolution-side FFN (`ffn_a`) | 0.21670 | 16.79944 | 0.18802 | 16.79112 |
| Attention | 0.11522 | 0.19621 | 0.10100 | 0.20114 |
| Attention-side FFN (`ffn`) | 0.15285 | 0.66294 | 0.13918 | 0.65792 |

R1's largest ratios are rows 1 and 0, respectively `0.ffn_a` and `0.conv`, in execution order. Large early ratios make family means misleading. The 16 layers are not 16 independent documents. Neither scale ratios nor their ordering establish importance, information content, retrieval quality, or a causal preference for convolution over attention.

### 4. One saved intervention demonstrates local convolution dependence

R3 studies layer 0, prediction position 1, lag 1 and group 0:

| Intervention at that layer/position | Change in target NLL, nats |
| --- | ---: |
| Remove lag 1 across all convolution groups | +3.8217847622 |
| Remove group 0 across lags | −0.0028705325 |
| Remove lag 1 in group 0 | −0.0028705325 |

At position 1, lag 1 is the only available past lag. The first intervention therefore removes the available convolution contribution **at that position in layer 0**, not convolution across the model. The matching group/group-lag values are expected there. These are target-specific NLL changes, not sequence-average CE changes, and there is no independent-document confidence interval.

This supports the narrow conclusion that a local convolution contribution matters to one tested prediction. It does not reveal whether later attention uses convolution-derived representations for retrieval.

## Exact four-condition experiment

### Operational definitions

Model D's factory has 16 convolution → FFN A → attention → FFN pairs. Its attention includes one local-4096 head, twelve local-512 heads, and three stride-16 sparse heads with phases 4, 9 and 15. Resolve actual geometry from the selected checkpoint rather than assuming the factory was saved unchanged.

For query q and key k, retain the native causal, document and head-specific eligibility rules, then intersect with:

`q - k < W`

The window includes the current position and W−1 preceding positions. Recompute softmax over retained keys; empty key sets return zero. Keep the native sparse phase restrictions: do not replace sparse heads with dense local heads. Preserve token positions, RoPE, prompts, targets and all weights.

**Prespecify what “local” means.** Primary W=512 removes distant contributions from both the long-local head and sparse heads. A secondary W=4096 condition leaves all local heads unchanged and isolates sparse access beyond 4K. These test different questions and must be reported separately.

Disable convolution by muting all `0.conv` through `15.conv` residual-branch outputs. Preserve residual skips, all FFN A branches, all attention branches and all attention-side FFNs. “Both disabled” means convolution muted plus beyond-W keys masked, **not all attention disabled**.

| Loss | Convolution residuals | Attention eligibility |
| --- | --- | --- |
| L00 | Native | Native |
| L10 | Native | Native intersected with lag < W |
| L01 | Muted at all layers | Native |
| L11 | Muted at all layers | Native intersected with lag < W |

### Paired quantities and interpretation

Compute each quantity on identical targets within each document:

- Historical-access benefit with convolution: `H_with_C = L10 − L00`.
- Historical-access benefit without convolution: `H_without_C = L11 − L01`.
- Convolution benefit with native attention: `C_with_H = L01 − L00`.
- Convolution benefit with masked attention: `C_without_H = L11 − L10`.
- Factorial interaction: `I = L11 − L10 − L01 + L00 = H_without_C − H_with_C`.

Positive benefit means the removal hurt prediction. Negative values mean it helped on the evaluated targets.

- I < 0 is consistent with historical access being more useful when convolution is present: functional complementarity under this intervention.
- I > 0 is consistent with historical access becoming more useful after convolution removal: compensation or overlapping function.
- I close to zero is compatible with approximately additive effects **on this loss scale and dataset**. It is not proof of mechanistic independence. Define a practical equivalence margin before treating an interval as evidence of negligible interaction.

Downstream nonlinearities, altered softmax normalization and out-of-distribution activations can also produce interaction. The experiment measures inference-time dependence; it cannot establish that local architecture caused weak training pressure. Testing that causal training hypothesis would require separate controlled training experiments.

### Input and scoring controls

1. Use one immutable, approved checkpoint generation and its tokenizer for all four arms. Keep backend, precision and execution path fixed; do not compare CUDA-graph baseline scores with NumPy ablations.
2. Use multiple independent held-out documents, stratified by domain. Include natural prose, scientific/technical material and code. Fix document selection and token IDs before evaluating effects.
3. Evaluate matched target suffixes after context lengths such as 1K, 4K, 8K and 16K, extending only within an approved memory/time budget. Within every comparison, score exactly the same targets. Exclude the early prefix from the principal historical-access metric; averaging all tokens would dilute effects with positions that cannot use distant keys.
4. Aggregate corpus CE as total target NLL divided by scored target count. Also report per-document paired effects and a document-cluster bootstrap interval for each contrast and I. Do not resample adjacent tokens or layers as independent cases. Report sample sizes, token counts and domain heterogeneity.
5. Add explicit evidence-dependent retrieval cases at short and long distances. Score answer-span NLL, answer accuracy and distractor preference separately from whole-passage CE. Include matched evidence-deleted/shuffled controls and easy local-copy baselines. Prespecify these secondary comparisons.
6. Vary evidence location across all modulo-16 residues. Sparse-head key eligibility depends on absolute packed-row index; one placement can confound phase coverage with retrieval ability. Preserve document boundaries and query/answer alignment.

Short-distance retrieval failure remains important: it argues against explaining all failures exclusively through insufficient *distant* access. It does not distinguish failed binding, routing, answer readout, formatting, synthetic-distribution shift or a broader retrieval deficit without matched controls. For this next experiment, the principal alternatives are (a) limited dependence on distant keys on natural text, (b) a retrieval-specific failure, and (c) ablation-induced distribution shift.

### Crucial receptive-field limitation

Masking direct keys beyond W does not remove all information originating beyond W. Retained local states can already encode older tokens through preceding layers. With convolution muted, 16 local-512 attention layers have a theoretical maximum relay distance of 16×511 = 8176 token lags. This is an architectural path bound, not measured memory or guaranteed usable retrieval.

Consequently, describe L10 as **direct beyond-window attention access removed**, not “history removed.” Full-prefix versus truncated-prefix scoring on the same suffix would be a separate control for total usable historical information, with its own changed-boundary caveats.

## Tool gap and required validation

Relevant current implementation owners:

- `devtools/diagnostics/model_snapshot.py`: private FP32 probe and 513-ID / 512-prediction cap.
- `devtools/diagnostics/model_lab.py`: whole-branch and whole-head ablations with baseline-restoration checks. Muting sparse heads also removes their local contributions and is not distance masking.
- `devtools/diagnostics/lab_convolution.py`: layer/position-specific interventions used in R3.
- `mini_llm/ops/local_sparse_attention.py`: native head eligibility and separate reference/CUDA dispatch. The reference method has no external distance-mask argument; cached inference has a separate path too.
- `mini_llm/config.py`: factory geometry, not proof of saved checkpoint settings.

A new diagnostic must first establish NumPy reference correctness on a tiny model: unchanged baseline/restoration; no-op cutoff at sufficient W; actual removal at lag W and retention at W−1; preserved sparse phases and document boundaries; empty-key behavior; all-layer convolution muting without muting FFNs; and correctly computed four-arm contrasts. At W=512, exercising removal needs at least 513 input prediction positions, hence at least 514 IDs when every prediction has a supplied next-token target.

Long scoring needs bounded activation and vocabulary-head memory. Incremental scoring is an option only after full-forward parity and all relevant cache/reset/intervention behavior are verified. A CUDA extension would additionally need dispatch and numerical parity tests and approval on an idle device. Merely lifting the GUI's short-input cap is not an adequate implementation.

## Conclusion and next action

**Supported:** historical local CE fitting in the saved windows; nontrivial convolution dependence at one tested position; considerable local computation in the architecture.

**Not yet established:** marginal distant-context CE benefit in a matched run, all-layer convolution CE benefit, the four-arm interaction, current retrieval performance, or a stronger-local/weaker-retrieval comparison against Model B.

The single next experiment is the exact, paired four-arm study on an approved frozen generation with inputs longer than the chosen cutoff. Until its missing diagnostic support is implemented and validated, neither the saved short probes nor whole-head ablations can answer the proposed hypothesis faithfully.

This review did not modify source, training settings, GUI work, checkpoints or existing reports. No new model inference, gradient run or architecture-ablation test was performed.
