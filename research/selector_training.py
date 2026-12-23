"""Frozen native teacher collection and offline CPU selector fitting."""
import numpy as np
from mini_llm.decoding import branching_search, _log_probs
from mini_llm.token_selector import TokenSelector, TARGETS, features


def build_dataset(session, prompts, *, horizon=3, candidates=4, samples=8,
                  beam_width=4, seed=0, generated_steps=0, checkpoint_id='unspecified'):
    if horizon < 2 or min(candidates, samples, beam_width) < 1:
        raise ValueError('need future steps and positive collection budgets')
    rng = np.random.default_rng(seed)
    adapter = session.model
    eos = {i for i in adapter.stop_ids if i is not None}

    def next_logits(prefix):
        state = adapter.create_state(len(prefix))
        engine = session.model.generator._inference_model
        row = engine.prefill(np.asarray([prefix], dtype=np.int32), state)
        # Native engines may reuse their output scratch on the next reset.
        return np.array(row, dtype=np.float64, copy=True).reshape(-1)

    def sample(path):
        score = 0.
        for _ in range(horizon - 1):
            if path[-1] in eos:
                break
            lp = _log_probs(next_logits(path))
            token = int(rng.choice(lp.size, p=np.exp(lp)))
            score += lp[token]
            path += (token,)
        return score

    rows = []
    prefixes = dict.fromkeys(tuple(adapter.encode(text)) for text in prompts)
    contexts = []
    for original in prefixes:
        if not original or generated_steps < 0 or len(original) + generated_steps + horizon > adapter.context_length:
            raise ValueError('empty prompt or insufficient context')
        prefix = original
        contexts.append((original, prefix))
        for _ in range(generated_steps):
            lp = _log_probs(next_logits(prefix))
            token = int(rng.choice(lp.size, p=np.exp(lp)))
            if token in eos:
                break
            prefix += (token,)
            contexts.append((original, prefix))
    for _, prefix in contexts:
        logits = next_logits(prefix)
        if candidates > logits.size:
            raise ValueError('candidate count exceeds vocabulary')
        ids = np.argsort(-logits, kind='stable')[:candidates]
        draws, best = [], []
        for token in ids:
            path = prefix + (int(token),)
            draws.append([sample(path) for _ in range(samples)])
            best.append(0. if token in eos else branching_search(
                next_logits, path, horizon=horizon - 1, root_candidates=beam_width,
                beam_width=beam_width, eos_ids=eos).score)
        rows.append((features(logits, ids, horizon), ids, draws, best, logits))
    if not rows:
        raise ValueError('no prompts')
    data: dict[str, np.ndarray] = dict(zip(('x', 'ids', 'draws', 'search_best', 'logits'),
                                          map(np.stack, zip(*rows))))
    return dict(**data, horizon=horizon, seed=seed, samples=samples, beam_width=beam_width,
                candidates=candidates, generated_steps=generated_steps, checkpoint_id=str(checkpoint_id),
                policy='full_softmax', eos_ids=np.asarray(sorted(eos), dtype=int),
                expectation=data['draws'].mean(-1), variance=data['draws'].var(-1),
                sample_best=data['draws'].max(-1),
                contexts=np.asarray([','.join(map(str, p)) for _, p in contexts]),
                prefixes=np.asarray([','.join(map(str, p)) for p, _ in contexts]))


def split(data, *, validation_fraction=.2, seed=0):
    groups = np.unique(data['prefixes'])
    if len(groups) < 2 or not 0 < validation_fraction < 1:
        raise ValueError('need distinct train and validation prompts')
    count = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction)))
    held = np.isin(data['prefixes'], np.random.default_rng(seed).permutation(groups)[:count])
    return np.flatnonzero(~held), np.flatnonzero(held)


def fit(data, train, *, target='expectation', ranking_weight=.1, steps=300,
        hidden_units=0, seed=0):
    """Fit per-step values with squared error plus pairwise logistic loss."""
    if target not in TARGETS or ranking_weight < 0 or steps < 1 or not len(train):
        raise ValueError('invalid training settings')
    x = data['x'][train]
    y = data[target][train] / (int(data['horizon']) - 1)
    center = x.mean(axis=(0, 1))
    scale = x.std(axis=(0, 1))
    scale[scale < 1e-8] = 1.
    design = np.concatenate(((x - center) / scale, np.ones((*y.shape, 1))), axis=-1)
    i, j = np.triu_indices(y.shape[1], 1)
    sign = np.sign(y[:, i] - y[:, j])
    if hidden_units < 0:
        raise ValueError('hidden_units must be nonnegative')
    if hidden_units:
        rng = np.random.default_rng(seed)
        hidden = rng.normal(0., 1 / np.sqrt(design.shape[-1]), (design.shape[-1], hidden_units))
        output = np.zeros(hidden_units + 1)
        output[-1] = y.mean()
        groups = np.arange(len(y))[:, None]
        for _ in range(steps):
            h = np.tanh(design @ hidden)
            pred = h @ output[:-1] + output[-1]
            delta = (pred - y) / y.size
            margin = sign * (pred[:, i] - pred[:, j])
            pair_grad = -ranking_weight * sign * np.exp(-np.logaddexp(0., margin))
            pair_grad /= max(1, np.count_nonzero(sign))
            np.add.at(delta, (groups, i), pair_grad)
            np.add.at(delta, (groups, j), -pair_grad)
            dh = delta[..., None] * output[:-1] * (1 - h * h)
            lr = .2 / (1 + hidden_units)
            hidden -= lr * np.einsum('nki,nkh->ih', design, dh)
            output[:-1] -= lr * np.einsum('nk,nkh->h', delta, h)
            output[-1] -= lr * delta.sum()
        return TokenSelector(target, center, scale, output, hidden)
    pairs = ((design[:, i] - design[:, j]) * sign[..., None])[sign != 0]
    design = design.reshape(-1, design.shape[-1])
    gram = design.T @ design / y.size
    rhs = design.T @ y.ravel() / y.size
    # Logistic curvature is bounded by 1/4.
    bound = gram + ranking_weight * (pairs.T @ pairs) / (4 * max(len(pairs), 1))
    lr = 1. / np.linalg.eigvalsh(bound)[-1]
    weights = np.zeros(len(rhs))
    for _ in range(steps):
        grad = gram @ weights - rhs
        if ranking_weight and len(pairs):
            slope = np.exp(-np.logaddexp(0., pairs @ weights))
            grad -= ranking_weight * (pairs.T @ slope) / len(pairs)
        weights -= lr * grad
    return TokenSelector(target, center, scale, weights)


def evaluate(selector, data, validation, *, future_weight=1.):
    """Compare on the same candidates, never on diverged generated contexts."""
    if not len(validation) or future_weight < 0:
        raise ValueError('need validation rows and nonnegative weight')
    ids = data['ids'][validation]
    rows = data['logits'][validation]
    immediate = np.stack([_log_probs(z)[a] for z, a in zip(rows, ids)])
    q = np.stack([selector.predict(z, a, int(data['horizon'])) for z, a in zip(rows, ids)])
    q[np.isin(ids, data['eos_ids'])] = 0.
    scores = immediate + future_weight * q
    chosen = scores.argmax(1)
    i, j = np.triu_indices(ids.shape[1], 1)
    metrics = {}
    for target in TARGETS:
        values = data[target][validation]
        ref = immediate + future_weight * values
        sign = np.sign(ref[:, i] - ref[:, j])
        order = np.sign(scores[:, i] - scores[:, j])
        mask = sign != 0
        metrics[target] = dict(mae=float(np.abs(q - values).mean()),
            agreement=float((chosen == ref.argmax(1)).mean()),
            ranking_accuracy=float((order[mask] == sign[mask]).mean()) if mask.any() else None,
            regret=float((ref.max(1) - ref[np.arange(len(ref)), chosen]).mean()))
    return metrics
