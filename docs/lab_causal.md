# Controlled branch patching

Set `MINI_LLM_BACKEND=numpy` before importing the model. Use a private, deterministic native FP32 B or D decoder, never a shared service or active trainer. Instance methods are temporarily wrapped; there is no concurrent-use protection.

```python
from devtools.diagnostics.lab_causal import analyze
report = analyze(model, ids, donor=donor, position=3, layer=0, seed=42)
```

Supply aligned integer NumPy matrices `[batch,T+1]` without padding. Each row must be an independent pair. Both passes consume columns `0:T`; every CE (nats) uses the recipient target at `position+1`, including `donor_ce`. Without a donor, a seeded different token replaces the input at `position` in each row. This is a synthetic perturbation, not a semantic counterfactual.

`trials` contains one record per row, site and arm. Sites are single components (`partner=null`) and every unordered pair within the layer. B exposes attention and FFN; D also exposes conv and ffn_a. Only the branch output at the chosen token changes; skip connections and downstream computation stay live. For recipient vector y, donor d and one seeded random unit direction u per row and component:

- `donor`: replace with d.
- `random`: replace with y + ||y|| u.
- `matched`: replace with y + ||d-y|| u, matching the donor displacement to FP32 precision.

Joint runs clamp both outputs to their fixed single-run replacements, even when the first affects the second. `displacement` is the concatenated L2 change from unpatched outputs. `delta_ce` is patched minus recipient CE (negative improves prediction). `interaction` is joint delta minus both single deltas, not proof of a direct edge. Capture must preserve baseline logits, patches must preserve earlier logits, and the final unwrapped replay must match exactly, including after exceptions.

`summaries` reports means and pointwise 95% percentile intervals from 2,000 shared bootstrap resamples of rows. `donor_minus_random` and `donor_minus_matched` subtract within row before resampling, including for interactions. A single row has null bounds. Small samples are descriptive; intervals exclude variation across seeds and do not correct for multiple comparisons. Do not count sites, repeated prompts or control draws as independent observations.

Run `MINI_LLM_BACKEND=numpy python -m pytest -q tests/test_lab_causal.py` from the checkout.
