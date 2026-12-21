"""Controlled teacher-forced interventions on a private native CPU decoder."""
from contextlib import ExitStack
from itertools import combinations
from unittest.mock import patch

import numpy as np

from mini_llm.backend import BACKEND_NAME
from .lab_points import native_points


def _run(model, tokens, modules, position, replacements=None):
    captured = {}

    def wrap(name, forward):
        def hook(*args, **kwargs):
            result = forward(*args, **kwargs)
            y = result[0] if isinstance(result, tuple) else result
            if name in captured or y.shape != (*tokens.shape, model.config.d_model):
                raise RuntimeError('unexpected native branch execution')
            captured[name] = y[:, position].copy()
            if replacements is None:
                return result
            out = y.copy()
            out[:, position] = replacements[name]
            return (out, *result[1:]) if isinstance(result, tuple) else out
        return hook

    selected = modules if replacements is None else replacements
    with ExitStack() as stack:
        for name in selected:
            module = modules[name]
            stack.enter_context(patch.object(module, 'forward', wrap(name, module.forward)))
        logits = model.forward(tokens.copy(), return_cache=False)
    if captured.keys() != selected.keys() or not np.isfinite(logits).all():
        raise RuntimeError('missing branch or nonfinite logits')
    return logits, captured


def _norm(x):
    return np.linalg.norm(x.astype(np.float64), axis=1, keepdims=True)


def analyze(model, ids, *, donor=None, position=0, seed=42, layer=0, **kwargs):
    """Sweep one layer; each row is one independent recipient/donor pair."""
    if BACKEND_NAME != 'numpy':
        raise ValueError('requires MINI_LLM_BACKEND=numpy')
    if kwargs:
        raise TypeError(f'unknown options: {sorted(kwargs)}')
    vocab = model.config.tokenizer_vocab_size
    for arr in (ids, donor):
        if arr is None and ids is not None:
            continue
        if (not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape != ids.shape
                or not arr.size or not np.issubdtype(arr.dtype, np.integer)
                or arr.min() < 0 or arr.max() >= vocab):
            raise ValueError('expected aligned nonempty integer token matrices in vocabulary')
    batch, length = len(ids), ids.shape[1]-1
    if (type(position) is not int or not 0 <= position < length <= model.config.context_length
            or type(layer) is not int or not 0 <= layer < len(model.blocks)):
        raise ValueError('invalid position, sequence length or layer')
    modules = {p.component: p.module for p in native_points(model, batch, length)
               if p.intervention and p.component.startswith(f'{layer}.')}
    rng, bootstrap = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    x = ids[:, :-1].astype(np.int64)
    targets = ids[:, position+1].astype(np.int64)
    if donor is None:
        source = x.copy()
        source[:, position] = (x[:, position]+rng.integers(1, vocab, batch)) % vocab
    else:
        source = donor[:, :-1].astype(np.int64)

    def loss(logits):
        z = logits[:, position].astype(np.float64)
        return np.logaddexp.reduce(z, axis=1)-z[np.arange(batch), targets]

    rows, summaries = [], []
    draws = bootstrap.integers(batch, size=(2000, batch)) if batch > 1 else None
    meta = dict(layer=layer, position=position, seed=int(seed), synthetic_donor=donor is None)

    def summarize(key, contrast, values):
        lo = hi = None
        if draws is not None:
            lo, hi = map(float, np.quantile(values[draws].mean(axis=1), [.025, .975]))
        summaries.append(dict(key, contrast=contrast, n=batch, mean=float(values.mean()),
                              ci_low=lo, ci_high=hi))

    baseline = model.forward(x.copy(), return_cache=False).copy()
    before = loss(baseline)
    try:
        observed, clean = _run(model, x, modules, position)
        if not np.array_equal(observed, baseline):
            raise RuntimeError('capture changed baseline')
        del observed
        donor_logits, vectors = _run(model, source, modules, position)
        donor_ce = loss(donor_logits)
        del donor_logits
        arms = dict(donor=vectors, random={}, matched={})
        for name, y in clean.items():
            noise = rng.standard_normal(y.shape)
            direction = noise / _norm(noise)
            arms['random'][name] = (y + direction * _norm(y)).astype(y.dtype)
            arms['matched'][name] = (y + direction * _norm(vectors[name]-y)).astype(y.dtype)

        singles = {}
        for size in (1, 2):
            for names in combinations(modules, size):
                effects, interactions = {}, {}
                site = dict(meta, component=names[0], partner=names[1] if size == 2 else None)
                for arm, values in arms.items():
                    key = dict(site, arm=arm)
                    replacements = {name: values[name] for name in names}
                    logits, _ = _run(model, x, modules, position, replacements)
                    if not np.array_equal(logits[:, :position], baseline[:, :position]):
                        raise RuntimeError('patch changed earlier predictions')
                    after = loss(logits)
                    del logits
                    delta = effects[arm] = after-before
                    summarize(key, 'delta_ce', delta)
                    if size == 1:
                        singles[arm, names[0]] = delta
                    else:
                        interaction = interactions[arm] = delta-sum(singles[arm, n] for n in names)
                        summarize(key, 'interaction', interaction)
                    distance = np.sqrt(sum(_norm(values[n]-clean[n])**2 for n in names))
                    for i in range(batch):
                        rows.append(dict(key, row=i, target_id=int(targets[i]), recipient_ce=float(before[i]),
                                         donor_ce=float(donor_ce[i]), patched_ce=float(after[i]),
                                         delta_ce=float(delta[i]), displacement=float(distance[i, 0]),
                                         interaction=float(interaction[i]) if size == 2 else None))
                for control in ('random', 'matched'):
                    key = dict(site, arm='donor_minus_'+control)
                    summarize(key, 'delta_ce', effects['donor']-effects[control])
                    if size == 2:
                        summarize(key, 'interaction', interactions['donor']-interactions[control])
    finally:
        if not np.array_equal(model.forward(x.copy(), return_cache=False), baseline):
            raise RuntimeError('baseline not restored after causal sweep')
    return dict(trials=rows, summaries=summaries)
