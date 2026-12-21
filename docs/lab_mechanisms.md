# Private CPU mechanism study

Start Python with `MINI_LLM_BACKEND=numpy`. Use a private, idle FP32 native Model B (dense matrix pool) or D, not a training or serving instance. Scoped hooks temporarily replace branch methods; concurrent calls are unsafe. No backward pass, optimizer, checkpoint writes, downloads or prompt exports. Reports still contain potentially sensitive aggregate measurements.

```python
from devtools.diagnostics.lab_mechanisms import analyze
report = analyze(model, ids, donor=independent_ids, layer=0, seed=42, top_k=1)
```

**Passing `donor` asserts independent prompt-family provenance.** Split by source and template before tokenization, not by random token, paraphrase, or adjacent window. For example, discover on factual completions and validate on separately authored dialogues. Reserve validation until choices are fixed. Record provenance privately. Missing donor and shared complete input rows are rejected; token IDs cannot prove independence or exclude near duplicates. Donor means a second dataset, not activations patched across examples.

Use equal-shaped, unpadded integer arrays `[batch,T+1]` with the model's tokenizer. Each row predicts columns 1…T from columns 0…T−1. All positions count. Batch 1–8, T 1–128 within context, 2–256 predictions per family, at most 20M logits per pass, 64 layers and hidden size 4096. These are work limits, not a RAM guarantee; model weights and forward workspace are additional. Start small. At most 24 forward calls for D. Use `width` 1–128 (default min(64, twice hidden size)), `steps` 1–200 (40), `top_k` 1 through branch count (2). No automatic tuning.

## Reading the tables

- `sae`: inspired by [Cunningham et al.](https://arxiv.org/abs/2309.08600). Capture the final FFN branch output before residual addition. Center discovery vectors and divide by their RMS vector norm (constant data rejected). Fit a ReLU encoder with bias and unit-row linear decoder by full-batch projected gradient descent, step 0.05, minimizing mean half squared vector error plus 0.02 times code L1. Initial/final objective and never-active count are discovery metrics. Held-out MSE is per scalar in original units; explained variance is one minus SSE over held-out centered energy (null for zero variance). Mean L0 counts positive codes. Firing rate is for the highest mean discovery code. Small dictionaries can be undercomplete; neither sparsity nor interpretability is guaranteed.
- `interventions`: on validation only, replace the branch with its decoded reconstruction, then separately subtract just the chosen feature contribution from the original activation, preserving reconstruction error. Compare mean next-token cross entropy (CE) and top-1 changes to untouched validation. Positive delta means worse. An inactive feature can have no effect.
- `attribution`: adapting the local linear idea of [Syed et al.](https://arxiv.org/abs/2310.10348), not their edge algorithm. For each branch in one layer, estimate the CE change to zero gain by `(CE(.98) - CE(1.02)) / .04`. Rank by absolute discovery estimate only. Compare with actual zero-output reruns on both families. Validation absolute error includes distribution shift as well as approximation error. Small effects can be dominated by FP32 cancellation.
- `circuit`: freeze the top-k names and measure joint removal and removal of the remaining layer branches on each family. Interaction is joint delta minus summed individual deltas. B has attention and FFN; D also has convolution and its FFN. With all branches selected (B default), the complement is empty. Use `top_k=1` for a nontrivial B complement. Zeroing can be off-distribution. This screens component sets, not causal edges, semantic labels, or proof of a minimal circuit. Replicate across independent families and seeds before drawing conclusions.

CPU smoke test: `MINI_LLM_BACKEND=numpy python -m pytest -q tests/test_lab_mechanisms.py`. Synthetic tokens check mechanics, not scientific generalization.
