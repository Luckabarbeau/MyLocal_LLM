import json
from dataclasses import replace

import numpy as np
import pytest

from devtools.diagnostics import lab_causal
from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU diagnostic')


@pytest.fixture(params=['B', 'D'])
def model(request):
    common = dict(tokenizer_vocab_size=128, context_length=32, n_layers=2)
    if request.param == 'D':
        base = ModelConfig.model_d()
        dual = replace(base.dual_resolution, block_size=2, local_window=4, long_local_window=8)
        cfg = replace(base, **common, d_model=24, n_q_heads=6, n_kv_heads=6, d_head=4,
                      d_ff=36, convolution_groups=3, convolution_projection_dim=4, dual_resolution=dual)
    else:
        base = ModelConfig.model_b()
        dual = replace(base.dual_resolution, block_size=4, local_window=4, long_local_window=8,
                       global_head_dim=64, max_blocks=8, global_query_chunk=4, sparse_retrieval_layers=(1,))
        cfg = replace(base, **common, d_model=256, n_q_heads=4, n_kv_heads=4, d_head=64,
                      d_ff=32, dual_resolution=dual)
    return DecoderLanguageModel(cfg, rng_seed=13, dtype='float32')


def test_sweep(model):
    ids = np.arange(18).reshape(2, 9)
    donor = ids.copy()
    donor[1, 3:] += 12
    before = [(p.data.copy(), p.grad.copy()) for p in model.parameters()]
    report = lab_causal.analyze(model, ids, donor=donor, position=3)
    assert report == lab_causal.analyze(model, ids, donor=donor, position=3)
    json.dumps(report, allow_nan=False)
    trials = {(r['component'], r['partner'], r['arm'], r['row']): r for r in report['trials']}
    assert len(trials) == (60 if model.config.is_model_d else 18)
    assert any(r['delta_ce'] for r in trials.values() if r['arm'] == 'donor')
    for (a, b, arm, i), r in trials.items():
        assert r['target_id'] == ids[i, 4]
        if arm == 'donor':
            assert trials[a,b,'matched',i]['displacement'] == pytest.approx(r['displacement'])
            if not i:
                assert r['delta_ce'] == 0
        if b:
            assert r['interaction'] == pytest.approx(r['delta_ce']-trials[a,None,arm,i]['delta_ce']
                                                    -trials[b,None,arm,i]['delta_ce'])
    for s in report['summaries']:
        assert s['n'] == 2
        if s['arm'] == 'donor_minus_matched':
            a, b, k = s['component'], s['partner'], s['contrast']
            paired = [trials[a,b,'donor',i][k]-trials[a,b,'matched',i][k] for i in range(2)]
            assert [s['ci_low'], s['mean'], s['ci_high']] == pytest.approx([min(paired), np.mean(paired), max(paired)])
    for p, (data, grad) in zip(model.parameters(), before):
        np.testing.assert_array_equal(p.data, data)
        np.testing.assert_array_equal(p.grad, grad)


def test_cleanup(model, monkeypatch):
    ids = np.arange(9)[None, :]
    with pytest.raises(ValueError):
        lab_causal.analyze(model, ids, donor=ids[:, :-1])
    baseline = model.forward(ids[:, :-1], return_cache=False).copy()
    original = model.forward
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RuntimeError('injected')
        return original(*args, **kwargs)

    monkeypatch.setattr(model, 'forward', fail)
    with pytest.raises(RuntimeError, match='injected'):
        lab_causal.analyze(model, ids)
    assert calls == 5
    assert all('forward' not in vars(p.module) for p in lab_causal.native_points(model, 1, 8) if p.intervention)
    np.testing.assert_array_equal(model.forward(ids[:, :-1], return_cache=False), baseline)
    result = lab_causal.analyze(model, ids, layer=1)
    assert all(s['ci_low'] is s['ci_high'] is None for s in result['summaries'])
