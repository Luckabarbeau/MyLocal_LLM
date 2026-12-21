"""Small frozen quantity-retrieval experiment, not an arithmetic ability test.

Pass a private NumPy B/D decoder with .tokenizer, or a bundle with .model
(the decoder) and .tokenizer. encode(text) must return native integer IDs
without truncation. No guessed vocabulary, checkpoint loading, or updates.
Use MINI_LLM_BACKEND=numpy before importing the native model.

Each integer has two reference expressions and two unseen query families.
The split holds out syntax/operators, NOT values. Compare the final normalized
state at a common '=' suffix to unit centroids of reference states. No fitted
transform or answer tokens. Adjacent values swap positive/negative roles;
ties earn half credit (chance 0.5). Surface cues can still drive scores;
these few correlated comparisons are descriptive, not statistical evidence.
At most 32 expressions of 32 tokens, grouped by exact length, no padding.
CPU time still depends on decoder size. Returns one flat row per query family.
"""
import numpy as np


_VALUES = tuple(range(12, 20))


def _expressions(n):
    # Integer identities only; hold the second operand fixed within each family.
    return (f'{n-5} + 5 =', f'{n+4} - 4 =', f'{2*n} / 2 =', f'3 * 8 - {24-n} =')


def _unit(x):
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError('expected finite nonzero representations')
    return x / lengths


def _score(states):
    states = _unit(states)
    references = _unit(states[:, :2].mean(axis=1))
    rows = []
    for column, family in enumerate(('division', 'product_minus'), start=2):
        queries = states[:, column]
        positive = (queries * references).sum(axis=1)
        negative = (queries * references[np.arange(len(queries)) ^ 1]).sum(axis=1)
        margin = positive - negative
        rows.append(dict(family=family, comparisons=len(queries),
                         equivalent_cosine=float(positive.mean()),
                         hard_negative_cosine=float(negative.mean()),
                         mean_margin=float(margin.mean()), ties=int((margin == 0).sum()),
                         accuracy=float(((margin > 0) + 0.5 * (margin == 0)).mean())))
    return rows


def semantic_probe(model) -> list[dict]:
    """Retrieve exact equivalents against off-by-one alternatives on CPU."""
    from mini_llm.backend import BACKEND_NAME

    if BACKEND_NAME != 'numpy':
        raise RuntimeError('semantic_probe requires MINI_LLM_BACKEND=numpy')
    decoder = getattr(model, 'model', model)
    tokenizer = getattr(model, 'tokenizer', None)
    if tokenizer is None:
        raise ValueError('provide the matching native tokenizer alongside the decoder')
    cfg = decoder.config
    batches = {}
    seen = set()
    for n in _VALUES:
        for text in _expressions(n):
            ids = np.asarray(tokenizer.encode(text))
            if (ids.ndim != 1 or not 1 <= ids.size <= min(32, cfg.context_length)
                    or not np.issubdtype(ids.dtype, np.integer)
                    or ids.min() < 0 or ids.max() >= cfg.tokenizer_vocab_size):
                raise ValueError('invalid token IDs or expression exceeds context/budget')
            key = tuple(ids)
            if key in seen:
                raise ValueError('tokenizer collapsed distinct expressions')
            batches.setdefault(ids.size, []).append((len(seen), ids))
            seen.add(key)

    states = np.empty((len(seen), cfg.d_model), dtype=np.float64)
    for batch in batches.values():
        indices, tokens = zip(*batch)
        hidden = decoder.forward_body(np.asarray(tokens, dtype=np.int64), return_cache=False)
        states[list(indices)] = hidden[:, -1, :]
    return _score(states.reshape(len(_VALUES), 4, cfg.d_model))
