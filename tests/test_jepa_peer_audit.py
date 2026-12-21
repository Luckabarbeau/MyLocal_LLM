"""Audit a real NumPy peer update against an unpacked, independent loss graph."""
from dataclasses import replace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME

if BACKEND_NAME != 'numpy':
    pytest.skip('NumPy-only JEPA peer audit', allow_module_level=True)

from mini_llm.data.jepa import Pair
from mini_llm.jepa import pair_batch, train_step
from mini_llm.jepa_peer import paired_peer, peer_config
from research.model_d.jepa_directional_study import reference as directional_reference
from research.model_d.jepa_loss_audit import gradient_error, reference
from tests.test_jepa_peer import profile
from tests.test_model_d_jepa import CFG, DIRECTIONAL, PAIRS, setup


LR = 1e-4


def _ce(hidden, projection, views, mask, total):
    # Materialize only real rows. Each view ends in an EOS target, even when
    # its last token is followed by another document in the peer's layout.
    targets = np.concatenate([view[1:] + (1,) for view in views])
    x = hidden[mask].astype(np.float64)
    w = projection.data.astype(np.float64)
    logits = x @ w
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    gold = np.arange(len(targets)), targets
    loss = -logp[gold].sum() / total
    dlogits = np.exp(logp)
    dlogits[gold] -= 1.
    dlogits /= total
    projection.grad[...] += x.T @ dlogits
    dh = np.zeros_like(hidden)
    dh[mask] = dlogits @ w.T
    return loss, dh


def _directional(z, group, loss, scale):
    # Transitive closure of exact positive-text overlap, independent of pair IDs.
    texts = [{p.a, p.b} for p in group]
    connected = np.array([[bool(a & b) for b in texts] for a in texts])
    for i in range(len(group)):
        connected |= connected[:, i, None] & connected[None, i, :]
    labels = connected.argmax(axis=1)
    unrelated = np.tile(~connected, (2, 2))
    dz, metrics = directional_reference(z, loss, scale, labels)
    assert metrics.pop('comparison_count') == unrelated.sum()

    x = np.asarray(z, dtype=np.float64)
    mean = x.mean(axis=0)
    norms = np.linalg.norm(x, axis=1)
    energy = np.mean(norms**2)

    def cosines(rows):
        unit = rows / np.sqrt(np.sum(rows**2, axis=1, keepdims=True) + loss.normalization_epsilon)
        return unit @ unit.T

    raw = cosines(x)
    centered = cosines(x - mean)
    metrics.update(centered_positive_cosine=centered.diagonal(offset=len(group)).mean(),
                   unrelated_cosine=raw[unrelated].mean() if unrelated.any() else 0.,
                   centered_unrelated_cosine=centered[unrelated].mean() if unrelated.any() else 0.,
                   mean_norm=norms.mean(), mean_squared_norm=energy,
                   min_norm=norms.min(), max_norm=norms.max(),
                   coordinate_variance=x.var(axis=0, ddof=0).mean(),
                   common_energy=(mean @ mean) / max(energy, loss.normalization_epsilon))
    return dz, metrics


def _single_device(model, head, opt, aux, groups, cfg, clip):
    views = [[p.a for p in group] + [p.b for p in group] for group in groups]
    total = sum(len(v) for batch in views for v in batch)
    # First update of the fixture's two-step semantic warmup.
    assert opt.step_index == aux.step_index == 0 and cfg.semantic_warmup_steps == 2
    scale = cfg.jepa_cost_ratio / 2
    logs = dict(ce=0., jepa_cost_ratio=cfg.jepa_cost_ratio, jepa_effective_scale=scale)
    probes = np.zeros((2, model.config.d_model), np.float64)
    opt.zero_grad()
    aux.zero_grad()
    for group, batch in zip(groups, views, strict=True):
        lengths = np.array(list(map(len, batch)))
        mask = np.arange(lengths.max()) < lengths[:, None]
        ids = np.full(mask.shape, 1, np.int32)
        ids[mask] = np.concatenate(batch)
        h, tape = model.forward_body(ids)
        ce, dc = _ce(h, model.output_proj.W, batch, mask, total)
        logs['ce'] += ce

        # Recenter each view locally, then average the per-microbatch objectives
        # and VJPs equally, regardless of token count or replica assignment.
        z, cache, _ = head.forward(h, mask)
        if getattr(cfg.loss, 'regularization', None) == 'directional_moments':
            dz, metrics = _directional(z, group, cfg.loss, scale)
            logs['min_norm'] = min(logs.get('min_norm', np.inf), metrics.pop('min_norm'))
            logs['max_norm'] = max(logs.get('max_norm', -np.inf), metrics.pop('max_norm'))
        else:
            dz, metrics = reference(z, cfg.loss, scale)
        for key, value in metrics.items():
            logs[key] = logs.get(key, 0.) + value / len(groups)
        ds = head.backward((dz / len(groups)).astype(np.float32), cache)
        norm = tape['final_norm_cache']
        normalized = norm['x'].astype(np.float64) * norm['inv_rms']
        for probe, branch in zip(probes, (dc, ds)):
            probe += (normalized * branch).sum(axis=(0, 1))
        model.backward_body(dc + ds, tape)

    if 'mean_squared_norm' in logs:
        logs['rms_norm'] = np.sqrt(logs.pop('mean_squared_norm'))
    logs['loss'] = logs['ce'] + logs['semantic_loss']
    logs['ce_final_norm_grad'], logs['semantic_final_norm_grad'] = np.linalg.norm(probes, axis=1)
    denom = logs['ce_final_norm_grad'] * logs['semantic_final_norm_grad']
    logs['ce_semantic_cosine'] = (probes[0] @ probes[1]) / denom if denom else 0.
    params = opt.parameters + aux.parameters
    logs['grad_norm'] = np.linalg.norm(np.concatenate([p.grad.ravel() for p in params]).astype(np.float64))
    factor = min(1., clip / (float(logs['grad_norm']) + 1e-12))
    for p in params:
        p.grad *= factor
    opt.step(lr=LR)
    aux.step(lr=LR * cfg.head_lr_multiplier)
    return logs


def _compare(name, actual, expected, initial):
    assert actual.step_index == expected.step_index == 1
    grads, updates = [], []
    for p, q, before in zip(actual.parameters, expected.parameters, initial, strict=True):
        assert p.name == q.name
        np.testing.assert_allclose(p.grad, q.grad, rtol=2e-5, atol=1e-6, err_msg=p.name)
        grads.append((p.grad, q.grad))
        updates.append((p.data - before, q.data - before))
    for field in ('master_weights', 'm', 'v'):
        for a, b in zip(getattr(actual, field), getattr(expected, field), strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=1e-6, err_msg=f'{name}.{field}')

    report = [f'{name} tensors={len(grads)}']
    # Compare deltas, not just final weights. Adam's first step can amplify
    # FP32 cancellation near zero; bound both individual and aggregate errors.
    for key, pairs, limit in [('grad', grads, 1e-5), ('delta', updates, 3e-4)]:
        a, b = [np.concatenate([x.ravel() for x in side]) for side in zip(*pairs)]
        error = gradient_error(a, b.astype(np.float64))
        assert error['reference_norm'] > 0 and error['relative_l2'] < limit, (name, key, error)
        assert error['max_abs'] < 1e-6, (name, key, error)
        report.append(f"{key} max_abs={error['max_abs']:.3g} rel_l2={error['relative_l2']:.3g}")
    return ', '.join(report)


@pytest.mark.parametrize('replay,clip', [(False, 1e6), (True, .25)])
@pytest.mark.parametrize('alignment', ['cosine', 'centered_cosine'])
@pytest.mark.parametrize('directional', [False, True])
def test_peer_update_against_independent_losses(tmp_path, monkeypatch, capsys, replay, clip, alignment, directional):
    monkeypatch.setenv('PYTHONDONTWRITEBYTECODE', '1')  # -B isn't inherited by the worker.
    settings = peer_config(profile(tmp_path), None, True)
    loss = replace(CFG.loss, alignment=alignment, **(DIRECTIONAL if directional else {}))
    cfg = replace(CFG, jepa_cost_ratio=2.5, loss=loss)
    groups = [
        [Pair(71, (7,), (5, 3)), Pair(72, (3, 8), (9, 6, 5))],
        [Pair(73, (8, 4, 6, 2), tuple(range(7, 16))), Pair(74, tuple(range(5, 12)), (4, 9, 3))],
        [replace(PAIRS[0], b=PAIRS[0].b[:12]), PAIRS[1]],
    ]
    batches = [pair_batch(group, 1, 32, pack_width=32) for group in groups]
    assert [b.tokens for b in batches] == [8, 23, 71] and batches[-1].packed is not None
    actual, expected = setup(), setup()
    initial = [[p.data.copy() for p in opt.parameters] for opt in actual[2:]]
    want = _single_device(*expected, groups, cfg, clip)
    with paired_peer(settings, *actual[:2], cfg) as peer:
        got = train_step(*actual, batches, cfg, peer=peer, lr=LR, grad_clip=clip,
                         diagnostics=True, checkpoint=replay, chunk=11)
        assert (peer.round, peer.count, peer.tokens) == (1, 1, 71)
    assert not list(tmp_path.glob('jepa-*'))
    assert got.keys() == want.keys()
    assert (got['grad_norm'] > clip) == replay
    for key, value in want.items():
        assert got[key] == pytest.approx(value, rel=1e-5, abs=1e-12), key
    reports = [_compare(name, a, b, before) for name, a, b, before in
               zip(('backbone', 'head'), actual[2:], expected[2:], initial, strict=True)]
    with capsys.disabled():
        print(f'\nJEPA peer replay={replay} clip={clip}: {got}\n'
              f'max log error={max(abs(got[k] - want[k]) for k in want):.3g}\n' + '\n'.join(reports))
