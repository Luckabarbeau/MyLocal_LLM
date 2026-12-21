"""Same pairs, sparse phases, loss denominators and accumulated adjoints after packing."""
from dataclasses import replace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.config import ModelConfig
from mini_llm.data.jepa import Pair
from mini_llm.jepa import JepaConfig, pair_batch, train_step
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model.semantic_head import SemanticHead, SemanticHeadConfig
from mini_llm.optim.adamw import AdamW
from tests.test_model_d import _tiny


def batches(width, eos=False, compact=False):
    rng = np.random.default_rng(15)
    def view(n):
        return tuple(rng.integers(3, 37, n))
    return [pair_batch([Pair(i, view(a), view(b)) for i, (a,b) in enumerate(lengths)],
                       1, 128, pack_width=width, include_eos=eos, compact_ffn=compact)
            for lengths in ([(43, 15), (7, 9), (16, 21), (5, 17)],
                            [(61, 2), (13, 14), (31, 7), (4, 15)],
                            [(67, 2), (7, 4), (8, 3), (4, 9)])]


def test_mapping_and_fallback():
    for full, compact in zip(batches(0, True), batches(128, True)):
        assert compact.inputs.size < full.inputs.size
        assert full.indices == compact.indices and full.tokens == compact.tokens
        layout = compact.packed
        assert layout is not None and (layout.rows[:, 0] % 16 == 0).all()
        doc, pos = np.nonzero(layout.rows >= 0)
        physical = layout.rows[doc, pos]
        assert len(set(physical)) == len(physical) == compact.tokens + 8
        np.testing.assert_array_equal(layout.documents.flat[physical], doc)
        np.testing.assert_array_equal(layout.positions.flat[physical], pos)
        for name in ('inputs', 'mask', 'targets'):
            np.testing.assert_array_equal(getattr(compact, name).flat[physical], getattr(full, name)[doc,pos])
    assert all(batch.packed is None for batch in batches(32) + batches(127))
    uniform = [Pair(i, (4,)*16, (7,)*16) for i in range(4)]
    assert pair_batch(uniform, 1, 128, pack_width=128).packed is None


def _run(geometry, cfg, width, replay, dtype, compact=False):
    model = DecoderLanguageModel(geometry, rng_seed=10, dtype=dtype)
    head = SemanticHead(cfg.semantic_head, rng_seed=11, dtype=dtype)
    opt, aux = AdamW(model.parameters()), AdamW(head.parameters())
    data = batches(width, not cfg.semantic_head.exclude_eos, compact)
    assert all((batch.packed is not None) == bool(width) for batch in data)
    if compact:
        layout = data[-1].packed
        assert len(layout.active_rows) == 128 < layout.documents.size
        assert np.isin(np.flatnonzero(layout.documents >= 0), layout.active_rows).all()
    outputs, adjoints = [], []
    forward, backward = head.forward, model.embedding.backward

    def capture(x, mask, **kwargs):
        z, tape, metrics = forward(x, mask, **kwargs)
        outputs.append(z.copy())
        return z, tape, metrics

    def capture_dx(dx, *args, **kwargs):
        batch = data[len(adjoints)]
        if batch.packed:
            dx_logical = dx.reshape(-1, dx.shape[-1])[xp.asarray(batch.packed.rows)]
            adjoints.append(xp.where(xp.asarray(batch.packed.rows >= 0)[..., None], dx_logical, 0.).astype(xp.float32))
        else:
            adjoints.append(dx.astype(xp.float32))
        return backward(dx, *args, **kwargs)

    head.forward, model.embedding.backward = capture, capture_dx
    before = [w.copy() for w in opt.master_weights + aux.master_weights]
    stats = train_step(model, head, opt, aux, data, cfg, lr=.0003, checkpoint=replay, chunk=97)
    assert opt.step_index == aux.step_index == 1
    grads = [p.grad for p in opt.parameters + aux.parameters]
    updates = [w - b for w,b in zip(opt.master_weights + aux.master_weights, before)]
    if BACKEND_NAME == 'numpy':
        # Check each path against its own clipped gradient: Adam's first step
        # amplifies tiny FP32 summation differences for |g| near epsilon.
        for p, w, delta in zip(opt.parameters + aux.parameters, before, updates, strict=True):
            g = p.grad.astype(np.float64)
            expected = -.0003 * (g / (np.abs(g) + 1e-8) + (.1 * w if p.decay else 0.))
            rounding = 2 * np.spacing(np.abs(w))
            assert np.isclose(delta, expected, atol=rounding, rtol=1e-6).all(), p.name
    return stats, (outputs, adjoints, grads, updates)


@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU packed graph parity')
@pytest.mark.parametrize('eos,replay', [(False, False), (True, True)])
def test_packed_gradients_and_update(eos, replay):
    model = replace(_tiny(), context_length=128)
    cfg = JepaConfig(SemanticHeadConfig(24, 8, 16, 8, exclude_eos=not eos), pairs_per_batch=4)
    reference, arrays = _run(model, cfg, 0, replay, 'float32')
    actual, packed = _run(model, cfg, 128, replay, 'float32', compact=True)
    assert actual == pytest.approx(reference, rel=2e-5, abs=1e-6)
    for left, right in zip(arrays[:3], packed[:3], strict=True):
        for a,b in zip(left, right, strict=True):
            np.testing.assert_allclose(a, b, rtol=3e-4, atol=2e-6)
    baseline, candidate = [np.concatenate([a.ravel() for a in run[3]]) for run in (arrays, packed)]
    assert np.linalg.norm(candidate - baseline) / np.linalg.norm(baseline) < 3e-4


@pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='explicit CUDA BF16 check')
@pytest.mark.parametrize('replay', [False, True])
def test_packed_cuda(replay, monkeypatch):
    from mini_llm.runtime_defaults import apply_runtime_defaults
    model = replace(ModelConfig.model_d(), n_layers=1)
    cfg = JepaConfig(pairs_per_batch=4)
    # Isolate runtime env changes from subsequent CUDA tests.
    import os
    with monkeypatch.context() as patch:
        patch.setattr(os, 'environ', os.environ.copy())
        apply_runtime_defaults('consumer-gpu', backend_name='cupy', config=model,
                               training=True, precision='bf16-mixed')
        producer = xp.cuda.Stream(non_blocking=True)
        with producer:
            patch.setenv('MINI_LLM_ORDERED_PARAMETER_REDUCTIONS', '0')
            reference, arrays = _run(model, cfg, 0, replay, 'bfloat16')
            patch.setenv('MINI_LLM_ORDERED_PARAMETER_REDUCTIONS', '1')
            patch.setenv('MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB', '256')
            actual, packed = _run(model, cfg, 128, replay, 'bfloat16', compact=True)
            repeated, again = _run(model, cfg, 128, replay, 'bfloat16', compact=True)
            done = producer.record()
        xp.cuda.get_current_stream().wait_event(done)
        assert actual['loss'] == pytest.approx(reference['loss'], rel=.003)
        assert repeated == actual
        for first, second in zip(packed, again, strict=True):
            for a, b in zip(first, second, strict=True):
                xp.testing.assert_array_equal(a, b)
        # BF16 GEMM/reduction shapes change; compare each family in relative L2.
        # Adam's first sign-like step is especially sensitive near zero.
        for name, left, right, limit in zip(('z','dx','grad','update'), arrays, packed, (.035,.065,.075,.25)):
            def norm2(x):
                return (x.astype(xp.float32)**2).sum()
            err = float(asnumpy(xp.sqrt(sum(norm2(a-b) for a,b in zip(left,right,strict=True)) / sum(map(norm2,left)))))
            assert err < limit, (name, err)
