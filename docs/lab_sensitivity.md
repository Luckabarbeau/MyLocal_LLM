# Native CPU sensitivity experiments

Set `MINI_LLM_BACKEND=numpy` before importing the model. Use a private, deterministic FP32 `DecoderLanguageModel` (direct-context matrix-pool B or D, no progressive depth). No optimizer, sampling, GPU, packed metadata or checkpoint writes are involved. Do not share the instance with training or other threads: native backward writes parameter gradients. The probe temporarily substitutes scratch gradients and restores the original buffers in `finally`; it does not snapshot other diagnostic state.

```python
from devtools.diagnostics.lab_sensitivity import analyze
report = analyze(model, [[1, 2, 1, 3, 4]], position=2, seed=42,
                 steps=(1e-2, 1e-3, 1e-4, 1e-5), epsilon=1e-3,
                 iterations=4, directions=2)
```

Integer IDs have shape `[1,T+1]`. Inputs are the first T IDs; labels are shifted one place left, with every prediction weighted equally. `position` is a zero-based input index. Only that occurrence's embedding x changes, not other occurrences of the ID or tied output weights. F(x) comprises all T vocabulary-logit rows. J maps an embedding displacement to changes in F, using Euclidean norms over flattened arrays. Native forwards and backwards are FP32; differences, stable mean cross-entropy L, reductions and random unit directions use NumPy FP64. Perturbations are **absolute** L2 distances before FP32 rounding.

Each key contains flat JSON records:

- `step_sweep`: for each seeded unit v and step h, compare v·∇L from native reverse mode with `[L(x+hv)−L(x−hv)]/(2h)`. Relative error divides by the larger absolute derivative, floored at 1e-30. Inspect the curve: truncation at large h and cancellation or identical rounded inputs at small h can both raise errors.
- `directional_derivatives`: at `epsilon`, compare the same analytical slope with the logit loss gradient dotted into the centered estimate of Jv. This differs from differencing scalar losses.
- `jacobian`: from a fresh random unit vector, report σ = ‖Jv‖ and residual ‖Jᵀu−σv‖ for u = Jv/σ. Normalize Jᵀu for the next iteration. Zero products stop iteration (zero forward product records zero residual by convention). This is a finite-step power estimate, not a certified spectral norm, full spectrum or proof of convergence. A null direction need not imply a zero operator.
- `propagation`: at each output token report ‖F(x+εv)−F(x)‖, gain per ε and discrepancy from εJv using the same centered samples. Earlier causal rows should not change. This is a one-sided logit response, not a layer trace or free-running generation effect.

No dense Jacobian is allocated. Budget for full sequence logits (multiple T × vocabulary arrays), an extra model-sized gradient set and a native backward tape. Each reverse product uses a fresh forward. Keep sequences and counts small. Reproduce with the same weights, IDs, seed and options; changing direction count also changes the power iteration start.

Test: `MINI_LLM_BACKEND=numpy python -m pytest -q tests/test_lab_sensitivity.py`.
