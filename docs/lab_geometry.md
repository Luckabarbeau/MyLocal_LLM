# Frozen residual geometry

Set `MINI_LLM_BACKEND=numpy` before importing the model. Use freshly loaded, idle native B or D decoders (or wrappers with `.model`), not training instances. The caller owns loading and must verify tokenizer identity, checkpoint provenance and aligned channel coordinates. A baseline must be distinct and match config, execution dtype and active depth. No baseline is loaded implicitly.

```python
from devtools.diagnostics.lab_geometry import analyze
rows = analyze(model, ids, baseline_model=baseline, rank=8, max_samples=128,
               top_channels=16, eos_token_id=eos_id)
```

Use unpadded integer `[batch,T+1]` windows. Only `ids[:, :-1]` enters the body; the final target is range checked but never fed. Each row is one sequence unless `eos_token_id` requests native document metadata. All input positions including EOS count equally. `mini_llm/model/decoder_lm.py` (`forward_body`) runs the actual embedding and active blocks without logits, backward or training tape. Shallow block copies observe layer 0 (first block input) and layers 1..L (complete block outputs before final norm). Shared operators may populate runtime caches; do not use concurrently. D convolution and attention form one block, not separate observations.

The full forward is limited to 3–512 input tokens within context and 32 active blocks. Uniform integer indices across flattened batch-major positions including endpoints select up to `max_samples` (3–256), identically for both models. Reduce the window to reduce forward cost; sampling only reduces analysis. Per decoder, retained float64 states are capped at 12 million elements (96 MB), excluding weights, native workspace and Gram matrices. For N samples and width D, each layer costs O(N²D + N³) for Gram and eigendecomposition; pairs reuse those results.

- `cross_layer`: upper triangle including self. Center each channel over observations; for G=XXᵀ and H=YYᵀ report Frobenius inner product divided by both Frobenius norms (biased linear CKA; [Kornblith et al., 2019](https://proceedings.mlr.press/v97/kornblith19a.html)). Small samples, wide representations and shared residual paths can inflate similarity.
- `principal_angles`: degrees in ascending order per comparison, zero-based index. Compare leading **sample-space** eigenspaces, not weight or feature axes. Keep up to `rank` (1–32), at most floor((N−1)/2) to avoid forced intersection, and only eigenvalues above λmax·max(N,D)·float64 epsilon. Angles are arccos of clipped singular values of UᵀV ([Björck & Golub, 1973](https://doi.org/10.1090/S0025-5718-1973-0348991-3)). Tied eigenvalues at the cutoff make individual subspaces unstable. Pair rows include retained ranks and mean/max angles. Zero centered energy gives null CKA and no angles.
- `checkpoint`: current vs baseline at identical depth, same metrics plus raw coordinate RMSE. Empty without baseline.
- `channels`: up to `top_channels` (1–64) per layer by current uncentered RMS, ties by channel index. Mean, population standard deviation, RMS, fraction of total squared activation (null for zero total), and optional matched baseline RMS and RMSE. Large energy is not causal importance.
