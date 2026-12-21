"""Full-context isolation, update and checkpoint contracts on the native graph."""
from dataclasses import asdict, replace
import json
import sys

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.checkpoint import load_checkpoint, save_checkpoint
from mini_llm.checkpoint.jepa import restore_paired, save_paired
from mini_llm.data.jepa import Pair
from mini_llm.jepa import JepaConfig, pair_batch, train_step
from mini_llm.jepa_loss import semantic_loss
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model.semantic_head import SemanticHead, SemanticHeadConfig
from mini_llm.optim.adamw import AdamW
from tests.test_model_d import _tiny

cpu = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='reference backend')
HEAD = SemanticHeadConfig(24, 8, 16, 8, update='residual')
CFG = JepaConfig(HEAD, pairs_per_batch=2, semantic_warmup_steps=2, head_lr_multiplier=2.)
DIRECTIONAL = dict(regularization='directional_moments', directional_first_weight=.1,
                   directional_second_weight=.1, normalization_epsilon=1e-16)
PAIRS = [Pair(31, tuple(range(3, 29)), tuple(range(6, 24))), Pair(52, (11, 7), tuple(range(4, 35)))]


def setup(seed=42, dtype='float32'):
    model = DecoderLanguageModel(_tiny(), rng_seed=seed, dtype=dtype)
    head = SemanticHead(HEAD, rng_seed=seed+1, dtype=dtype)
    return model, head, AdamW(model.parameters()), AdamW(head.parameters())


@cpu
def test_independent_row_isolation():
    model, head, _, _ = setup()
    # T=26 crosses both local windows, the full convolution and all sparse phases.
    a = PAIRS[0].a
    def read(ids, mask):
        h = model.forward_body(ids, return_cache=False)
        return h[0, :len(a)], head.forward(h, mask)[0][0]
    ids = np.array([a], np.int32)
    reference = read(ids, np.ones_like(ids, bool))
    for neighbour in (PAIRS[0].b, PAIRS[1].b, tuple(reversed(PAIRS[1].b))):
        batch = pair_batch([Pair(1, a, neighbour)], 1, 32)
        batch.inputs[~batch.mask] = 30
        for actual, want in zip(read(batch.inputs, batch.mask), reference):
            np.testing.assert_allclose(actual, want, atol=5e-6, rtol=2e-5)
    with pytest.raises(ValueError, match='never truncate'):
        pair_batch(PAIRS, 1, 30)
    with pytest.raises(ValueError, match='distinct'):
        pair_batch([PAIRS[0]] * 2, 1, 32)


@cpu
def test_backbone_receives_both_semantic_gradients():
    model, head, _, _ = setup()
    batch = pair_batch(PAIRS, 1, 32)
    h, tape = model.forward_body(batch.inputs)
    z, cache, _ = head.forward(h, batch.mask)
    dz, _ = semantic_loss(z)
    dh = head.backward(dz, cache)
    assert np.all(np.linalg.norm(dh, axis=(1, 2)) > 0)
    np.testing.assert_array_equal(dh[~batch.mask], 0)
    model.backward_body(dh, tape)
    for block in model.blocks:
        assert np.linalg.norm(block.conv.W_temporal.grad) > 0
        assert any(np.any(p.grad) for p in block.attention.parameters())
    assert np.linalg.norm(model.embedding.parameters()[0].grad) > 0


@cpu
def test_ce_normalization_and_update():
    model, head, opt, aux = setup()
    small = [Pair(2, (7, 8), (9,)), Pair(3, (3,), (5, 4, 3))]
    batches = [pair_batch(p, 1, 32) for p in (small, PAIRS)]
    total = sum(b.tokens for b in batches)
    ce = 0.
    for pair in small + PAIRS:
        for view in (pair.a, pair.b):
            logits = model.forward(np.array([view], np.int32), return_cache=False)[0]
            logp = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
            ce -= logp[np.arange(len(view)), view[1:] + (1,)].sum() / total
    params = model.parameters() + head.parameters()
    old = [p.data.copy() for p in params]
    stats = train_step(model, head, opt, aux, batches, CFG, lr=.001, diagnostics=True, chunk=9, checkpoint=True)
    assert stats['ce'] == pytest.approx(ce, rel=2e-6)
    assert stats['weighted_alignment'] == pytest.approx(.05 * stats['alignment'])
    assert stats['loss'] == pytest.approx(ce + stats['semantic_loss'], rel=2e-6)
    assert stats['ce_final_norm_grad'] > 0 and stats['semantic_final_norm_grad'] > 0
    assert all(np.any(p.data != before) for p, before in zip(params, old))


@pytest.mark.parametrize('ratio', [-1, float('nan'), float('inf'), True, '1'])
def test_invalid_jepa_cost_ratio(ratio):
    with pytest.raises(ValueError, match='jepa_cost_ratio'):
        replace(CFG, jepa_cost_ratio=ratio)


@cpu
def test_jepa_cost_ratio_scales_only_semantic_objective():
    batch = pair_batch(PAIRS, 1, 32)
    def run(cfg):
        model, head, opt, aux = setup()
        metrics = train_step(model, head, opt, aux, [batch], cfg, lr=.001, grad_clip=1e6, diagnostics=True)
        assert metrics['grad_norm'] < 1e6
        return metrics, [p.grad.copy() for p in head.parameters()]

    baseline, grads = run(CFG)
    assert baseline['jepa_cost_ratio'] == 1 and baseline['jepa_effective_scale'] == .5
    for ratio in (0., .5, 2.):
        actual, scaled = run(replace(CFG, jepa_cost_ratio=ratio))
        assert actual['jepa_effective_scale'] == ratio * .5
        for key in ('ce', 'ce_final_norm_grad', 'alignment', 'variance', 'covariance', 'positive_cosine'):
            assert actual[key] == baseline[key]
        for key in ('semantic_loss', 'weighted_alignment', 'weighted_variance', 'weighted_covariance',
                    'semantic_final_norm_grad'):
            assert actual[key] == pytest.approx(ratio * baseline[key])
        assert actual['loss'] == pytest.approx(baseline['ce'] + ratio * baseline['semantic_loss'])
        for a, b in zip(scaled, grads, strict=True):
            np.testing.assert_allclose(a, ratio * b, rtol=2e-6, atol=1e-8)


@cpu
def test_checkpoint_transitions(tmp_path):
    model, head, opt, aux = setup()
    batch = pair_batch(PAIRS, 1, 32)
    train_step(model, None, opt, None, [batch], CFG, lr=.001)
    state = dict(step=1, optimizer_kind='adamw', optimizer_parameter_birth_steps=opt.parameter_birth_step_state())
    groups = {k: {p.name: v for p,v in zip(opt.parameters, getattr(opt,k))} for k in ('master_weights', 'm', 'v')}
    standard = tmp_path / 'standard'
    save_checkpoint(standard, {p.name:p.data for p in model.parameters()}, dict(step=1, **groups), state)
    m, h, o, s = setup(12)
    untouched = h.proj.W.data.copy()
    restore_paired(standard, m, o, s, CFG)
    assert o.step_index == 1 and s.step_index == 0
    np.testing.assert_array_equal(untouched, h.proj.W.data)
    for left, right in zip(model.parameters(), m.parameters()):
        np.testing.assert_array_equal(left.data, right.data)
    for key in groups:
        for left, right in zip(getattr(opt,key), getattr(o,key)):
            np.testing.assert_array_equal(left, right)
    train_step(m, h, o, s, [batch], CFG, lr=.001)
    legacy_config = asdict(CFG)
    del legacy_config['jepa_cost_ratio']
    del legacy_config['loss']['alignment']
    for key in DIRECTIONAL:
        legacy_config['loss'].pop(key, None)
    state.update(step=2, jepa=dict(config=legacy_config, steps=1))
    paired = tmp_path / 'paired'
    save_paired(paired, m, o, s, state)
    weights, adam, _ = load_checkpoint(paired)
    assert set(weights) == set(adam['m']) == {p.name for p in model.parameters()}
    for p in model.parameters():
        p.data[...] = weights[p.name]
    np.testing.assert_array_equal(m.forward(batch.inputs, return_cache=False),
                                  model.forward(batch.inputs, return_cache=False))
    restore_paired(paired, model, opt, aux, CFG)
    assert opt.step_index == 2 and aux.step_index == 1
    for args in ((m,h,o,s), (model,head,opt,aux)):
        train_step(*args, [batch], CFG, lr=.001)
    for left, right in zip(m.parameters()+h.parameters(), model.parameters()+head.parameters()):
        np.testing.assert_array_equal(left.data, right.data)
    before = [p.data.copy() for p in head.parameters()]
    train_step(model, None, opt, None, [batch], CFG, lr=.001)
    for p, old in zip(head.parameters(), before):
        np.testing.assert_array_equal(p.data, old)


@pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='explicit CUDA BF16 check')
def test_cuda_bf16_step():
    from mini_llm.config import ModelConfig
    # CUDA kernels require production head geometry even for a single pair of blocks.
    model = DecoderLanguageModel(replace(ModelConfig.model_d(), n_layers=1), dtype='bfloat16')
    cfg = JepaConfig(pairs_per_batch=2, semantic_head=SemanticHeadConfig(update='residual'))
    head = SemanticHead(cfg.semantic_head, dtype='bfloat16')
    opt, aux = AdamW(model.parameters()), AdamW(head.parameters())
    stats = train_step(model, head, opt, aux, [pair_batch(PAIRS, 1, 32)], cfg, lr=.001, diagnostics=True)
    assert np.isfinite(stats['loss']) and stats['semantic_final_norm_grad'] > 0
    assert all(asnumpy(xp.isfinite(p.grad).all()) for p in model.parameters()+head.parameters())
