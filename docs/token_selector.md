# CPU token selector

Set `MINI_LLM_BACKEND=numpy` before starting Python. Use a dedicated native `model.session()` and a list of prompt strings. Collection resets the generator state on every prefill; do not share the session with a live request. The teacher runs inference only. No generation or decoding defaults change.

```python
import numpy as np
from research.selector_training import build_dataset, split, fit, evaluate
from mini_llm.token_selector import TokenSelector

data = build_dataset(model.session(), prompts, horizon=3, candidates=4,
                     samples=16, beam_width=4, seed=42, generated_steps=2,
                     checkpoint_id=checkpoint_id)
train, valid = split(data, seed=42)
np.savez_compressed('teacher.npz', **data, train=train, valid=valid)
for target in ('expectation', 'search_best'):
    selector = fit(data, train, target=target, ranking_weight=.1, hidden_units=16)
    selector.save(target + '.npz')
    print(target, evaluate(selector, data, valid))

selector = TokenSelector.load('expectation.npz')
future = selector.predict(logits, ids, horizon=3)
```

`logits` is one raw finite vocabulary vector, not a batch or probabilities. Output follows `ids` including repeats. `horizon` counts the candidate; only steps 2 through H contribute to the returned sum in natural log units. Add the immediate log probability separately. Horizon 1 returns zeros. Collection stops at EOS (zero future for an EOS candidate); callers must enforce terminal values because the estimator has no tokenizer or token identity.

Set `checkpoint_id` to an immutable teacher/tokenizer identity. Each distinct encoded prompt supplies one top-k group plus up to `generated_steps` additional sampled prefixes, grouped by original prompt for splitting. The dataset includes raw logits, per-candidate draws, sample maximum and population variance. Keep collection small: full distributions cost O(contexts × vocabulary) memory. Expectation averages independent full-softmax sampled continuation scores. Search-best uses bounded branching search, not a sample maximum or a guaranteed optimum. Each target gets its own checkpoint. Full-prefix replay trades speed for branch isolation. Keep the dataset private: it contains encoded prompts. Record the teacher checkpoint and tokenizer alongside it.

`hidden_units=0` fits a linear baseline. Positive values train a single tanh hidden layer and linear output by full-batch gradient descent. Both use candidate probability, log probability, gap to maximum, entropy, peak probability and horizon interactions. Equal probabilities in one context are indistinguishable. Training standardizes on train groups only and minimizes half mean squared per-step error plus weighted pairwise logistic loss on unequal targets within groups. Set `ranking_weight=0` for pure regression. Predictions are clipped at zero. Use the collection horizon for evaluation; extrapolation is not validated. Split related documents upstream if multiple distinct prompts share a source.

Test: `MINI_LLM_BACKEND=numpy .venv/bin/python -m pytest -q tests/test_token_selector.py`.
