import json
from dataclasses import replace

import numpy as np
import pytest

from devtools.diagnostics.lab_convolution import analyze
from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU diagnostic')


def test_frozen_convolution():
    base = ModelConfig.model_d()
    dual = replace(base.dual_resolution, block_size=2, local_window=4, long_local_window=8)
    cfg = replace(base, tokenizer_vocab_size=128, context_length=32, n_layers=2,
                  d_model=24, n_q_heads=6, n_kv_heads=6, d_head=4, d_ff=36,
                  convolution_groups=3, convolution_projection_dim=4, dual_resolution=dual)
    model = DecoderLanguageModel(cfg, rng_seed=13, dtype='float32')
    conv = model.blocks[0].conv
    conv.W_qk.data.fill(0)
    conv.bias.data.fill(np.arctanh(.5))
    conv.W_temporal.data.fill(0)
    conv.W_temporal.data[:2, :8] = 2
    before = [(p.data.copy(), p.grad.copy()) for p in model.parameters()]
    ids = np.arange(6)[None, :]
    report = analyze(model, ids, position=3)
    json.dumps(report, allow_nan=False)
    assert all(rows and all(isinstance(r, dict) for r in rows) for rows in report.values())
    tokens = report['token_lag_heatmap']
    assert len(tokens) == 5 and tokens[0]['lag_1'] is None
    assert report['group_lag_heatmap'][0]['lag_1'] == pytest.approx(
        np.mean([r['lag_1'] for r in tokens[1:]]))
    response = report['frequency_response']
    assert response[0]['rms_gain'] == pytest.approx(2 * conv.value_scale)
    assert response[-1]['rms_gain'] == pytest.approx(0, abs=1e-7)
    lag, group, both = report['interventions']
    assert lag['logit_l2'] == both['logit_l2'] > 0 and group['logit_l2'] > 0
    field = report['receptive_field']
    assert field[0]['logit_l2'] == 0 and field[1]['logit_l2'] > 0
    # Attention relays changes at earlier destinations despite the zero direct tap.
    assert tokens[3]['lag_3'] == 0 and field[3]['logit_l2'] > 0
    edge = analyze(model, ids)
    assert all(not r['supported'] and r['logit_l2'] == 0 for r in edge['interventions'])
    for p, (data, grad) in zip(model.parameters(), before):
        np.testing.assert_array_equal(p.data, data)
        np.testing.assert_array_equal(p.grad, grad)
