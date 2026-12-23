"""Frozen Model D Monte Carlo targets, not beam/search values or correctness.

Use state = adapter.create_state(len(prompt) + horizon) and
logits = prefill_with_residual(adapter, prompt, state) before collect. Plain
adapter.prefill also works, but final_residual is then empty. Use an exclusive
adapter: the helper temporarily wraps its final norm during eager prefill.
"""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

if __name__ == '__main__':
    # Backend selection happens at import time.
    os.environ.update(MINI_LLM_BACKEND='cupy', MINI_LLM_MODEL_D_CUDA_GRAPH='0',
                      MINI_LLM_MODEL_D_SUFFIX_ATTENTION='1')

import numpy as np

from mini_llm.backend import asnumpy, xp
from mini_llm.generation import NativeGeneratorAdapter


def prefill_with_residual(adapter: NativeGeneratorAdapter, prompt, state):
    """Return native logits; retain the last prompt row before final RMSNorm."""
    norm = adapter.generator._inference_model.final_norm
    forward = norm.forward
    residual = None

    def capture(x, *args, **kwargs):
        nonlocal residual
        residual = x[0, -1].copy()
        return forward(x, *args, **kwargs)

    with patch.object(norm, 'forward', capture):
        logits = adapter.prefill(prompt, state)
    if residual is None:
        raise RuntimeError('eager prefill did not call final_norm.forward')
    adapter._phase2_capture = (logits, residual)
    return logits


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def estimates(scores, *, alpha=.5, temperature=1., top_n=2):
    """Row estimators over samples; risk penalizes population standard deviation."""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError('expected finite nonempty [width, samples] scores')
    _positive('top_n', top_n)
    if not np.isfinite(temperature) or temperature <= 0 or not np.isfinite(alpha):
        raise ValueError('expected positive finite temperature and finite alpha')
    peak = x.max(axis=1)
    mean = x.mean(axis=1)
    shifted = (x - peak[:, None]) / temperature
    return dict(max=peak, mean=mean, median=np.median(x, axis=1),
                best_n_mean=np.sort(x, axis=1)[:, -int(top_n):].mean(axis=1),
                risk_adjusted=mean - alpha * x.std(axis=1),
                logmeanexp=peak + temperature * np.log(np.exp(shifted).mean(axis=1)))


def annotate(record, *, candidate_correct=None, path_correct=None):
    """Return a new record with independent boolean labels [W] and/or [W,S]."""
    result = record.copy()
    for name, labels, shape in [('candidate_correct', candidate_correct, record['ids'].shape),
                                ('path_correct', path_correct, record['scores'].shape)]:
        if labels is not None:
            values = np.asarray(labels)
            if values.shape != shape or values.dtype != np.bool_:
                raise ValueError(f'{name} must be boolean with shape {shape}')
            result[name] = values.copy()
    return result


def collect(adapter: NativeGeneratorAdapter, logits, *, horizon, width, samples, seed):
    """Use current eager prompt logits [V] or [1,V]. Do not advance live state.

    Top-W roots retain full-vocabulary probabilities. paths [W,S,H+1] include
    the root; future_log_probs [W,S,H] and their sum scores [W,S] exclude it.
    Charge a sampled EOS once, then repeat EOS at zero cost. Statistics are in nats.
    max is the best sampled score, never an independently searched target.
    """
    for name, value in [('width', width), ('samples', samples), ('horizon', horizon)]:
        _positive(name, value)
    engine = adapter.generator._inference_model
    live = adapter.generator._state
    if not live.length or not live.has_capacity(horizon):
        raise ValueError('prefill a prompt with capacity for horizon additional tokens')
    root = np.asarray(asnumpy(xp.asarray(logits)))
    if root.shape not in ((engine.vocab_size,), (1, engine.vocab_size)) or width > root.size:
        raise ValueError('expected one vocabulary row and width <= vocabulary size')
    root = root.reshape(-1).copy()
    z = root.astype(np.float64)
    if not np.isfinite(z).all():
        raise ValueError('nonfinite root logits')
    ids = np.argsort(-z, kind='stable')[:width].copy()
    z -= z.max()
    log_p = z - np.log(np.exp(z).sum())
    p = np.exp(log_p)
    captured, residual = getattr(adapter, '_phase2_capture', (None, None))
    result = dict(ids=ids, root_logits=root, logits=root[ids], probabilities=p[ids],
                  embeddings=engine._embedding_lookup(xp.asarray(ids)),
                  final_residual=residual if captured is logits else np.empty(0),
                  entropy=-np.dot(p, log_p), candidate_mass=p[ids].sum(),
                  top_probability=p.max(), target_kind=np.array('sampled'))

    rng = np.random.default_rng(seed)
    batch = width * samples
    paths = xp.empty((batch, horizon + 1), dtype=xp.int32)
    paths[:, 0] = xp.repeat(xp.asarray(ids), samples)
    eos, = adapter.stop_ids
    future = xp.empty((batch, horizon), dtype=xp.float64)
    rows = xp.arange(batch)
    for step in range(horizon):
        # Evaluate each root only once, then fork independent sample histories.
        prefix = paths[::samples, :1] if step == 0 else paths[:, :step + 1]
        raw = adapter.model_d_suffix_logits(xp.ascontiguousarray(prefix))
        shifted = raw.astype(xp.float64) - raw.max(axis=1, keepdims=True)
        cdf = xp.cumsum(xp.exp(shifted), axis=1)
        source = rows // samples if step == 0 else rows
        totals = cdf[source, -1]
        draws = xp.asarray(rng.random(batch)) * totals
        # Batched inverse CDF, without duplicating the first frontier's vocabulary.
        lo = xp.zeros(batch, dtype=xp.int32)
        hi = xp.full(batch, root.size - 1, dtype=xp.int32)
        for _ in range((root.size - 1).bit_length()):
            mid = (lo + hi) // 2
            right = cdf[source, mid] <= draws
            lo = xp.where(right, mid + 1, lo)
            hi = xp.where(right, hi, mid)
        finished = paths[:, step] == eos
        paths[:, step + 1] = xp.where(finished, eos, lo)
        future[:, step] = xp.where(finished, 0., shifted[source, lo] - xp.log(totals))
    logs = asnumpy(future).reshape(width, samples, horizon)
    if not np.isfinite(logs).all():
        raise ValueError('nonfinite sampled log probabilities')
    scores = logs.sum(axis=2)
    result.update(paths=paths.reshape(width, samples, horizon + 1), future_log_probs=logs,
                  scores=scores, expectation=scores.mean(axis=1), variance=scores.var(axis=1),
                  max=scores.max(axis=1))
    return {key: np.asarray(asnumpy(value) if hasattr(value, '__cuda_array_interface__') else value)
            for key, value in result.items()}


def _collect_dev(adapter, output, *, checkpoint, step, backend):
    from research.model_d.phase2_bank import cases

    output.mkdir(parents=True, exist_ok=True)
    horizon = 5  # Inclusive of the candidate, unlike collect's future count.
    sampling = dict(width=10, samples=16, seed=42)
    estimator = dict(alpha=.5, temperature=1., top_n=2)
    eos, = adapter.stop_ids
    for case in cases('dev'):
        path = output / (case['id'] + '.npz')
        if path.exists():
            raise FileExistsError(path)
        prompt = adapter.encode(case['prompt'])
        state = adapter.create_state(len(prompt) + horizon)
        logits = prefill_with_residual(adapter, prompt, state)
        record = collect(adapter, logits, horizon=horizon - 1, **sampling)
        record.update({'estimate_' + key: value for key, value in
                       estimates(record['scores'], **estimator).items()})
        with path.open('xb') as out:
            np.savez(out, **record, **sampling, **estimator, horizon_inclusive=horizon,
                     case_id=case['id'], category=case['category'], split='dev', decision_index=0,
                     case_json=json.dumps(case, sort_keys=True), prompt_ids=np.asarray(prompt, dtype=np.int32),
                     checkpoint=str(checkpoint), step=step, model='model_D', backend=backend,
                     execution='eager_shared_prefix', eos_id=eos, eos_policy='absorbing')
        print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description='Collect first-decision Model D dev targets.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    from mini_llm import Model
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.parameter import no_parameter_grad_allocation

    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        raise RuntimeError('requires CUDA CuPy')
    xp.cuda.Device(0).use()
    checkpoint = args.checkpoint.resolve()
    step = json.loads((checkpoint / 'training_state.json').read_text())['step']
    with no_parameter_grad_allocation():
        model = Model.load(checkpoint, backend=BACKEND_NAME)
        adapter = model.session().model
        if not isinstance(adapter, NativeGeneratorAdapter):
            raise ValueError('requires native Model D')
        _collect_dev(adapter, args.output, checkpoint=checkpoint, step=step, backend=BACKEND_NAME)


if __name__ == '__main__':
    main()
