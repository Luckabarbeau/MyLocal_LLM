import json
from dataclasses import replace

import numpy as np
import pytest

from devtools.diagnostics.lab_mechanisms import analyze
from devtools.diagnostics.model_lab import mute
from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU lab only')


def tiny(family):
    if family == 'D':
        cfg = ModelConfig.model_d()
        dual = replace(cfg.dual_resolution, block_size=2, local_window=4, long_local_window=8)
        cfg = replace(cfg, tokenizer_vocab_size=37, context_length=32, n_layers=2, d_model=24,
                      n_q_heads=6, n_kv_heads=6, d_head=4, d_ff=36, convolution_groups=3,
                      convolution_projection_dim=4, dense_ffn_chunk_tokens=5, dual_resolution=dual)
    else:
        cfg = ModelConfig.dual_resolution_matrix_pool_1024_20l()
        dual = replace(cfg.dual_resolution, block_size=4, local_window=8, long_local_window=8,
                       long_local_heads=1, compression_dim=8, compression_heads=2, summaries_per_block=4,
                       global_heads=2, global_head_dim=4, max_blocks=8, global_query_chunk=8)
        cfg = replace(cfg, tokenizer_vocab_size=31, context_length=12, n_layers=2, d_model=16,
                      d_ff=32, n_q_heads=4, n_kv_heads=2, d_head=4, dual_resolution=dual)
    return DecoderLanguageModel(cfg, rng_seed=313, dtype='float32')


@pytest.mark.parametrize('family', ['B', 'D'])
def test_frozen_transfer(family):
    model = tiny(family)
    ids = np.arange(3, 21).reshape(2, 9)
    donor = np.array([[21, 4, 21, 5, 21, 6, 21, 7, 21], [22, 8, 22, 9, 22, 10, 22, 11, 22]])
    weights = [p.data.copy() for p in model.parameters()]
    baseline = model.forward(donor[:, :-1].copy(), return_cache=False)
    report = analyze(model, ids, donor=donor)
    json.dumps(report, allow_nan=False)
    assert all(not isinstance(v, (dict, list)) for rows in report.values() for row in rows for v in row.values())
    stats, = report['sae']
    assert stats['objective'] < stats['initial_objective']
    assert 0 < stats['mean_l0'] < stats['width']
    assert report['interventions'][0]['delta_ce'] != 0
    assert report['circuit'][0]['components'] == report['circuit'][1]['components']
    other = analyze(model, ids, donor=donor[:, ::-1])
    assert report['circuit'][0] == other['circuit'][0]
    assert stats['objective'] == other['sae'][0]['objective']
    assert stats['feature'] == other['sae'][0]['feature']
    np.testing.assert_array_equal(baseline, model.forward(donor[:, :-1].copy(), return_cache=False))
    for p, before in zip(model.parameters(), weights):
        np.testing.assert_array_equal(p.data, before)
    with mute(model.blocks[0].moe, 'forward', []):
        muted = model.forward(donor[:, :-1].copy(), return_cache=False)
    delta = lambda logits: float(model.compute_loss(logits, donor[:, 1:].copy())[0])
    row, = [r for r in report['attribution'] if r['family'] == 'validation' and r['component'] == '0.ffn']
    assert row['exact_delta_ce'] == delta(muted) - delta(baseline)


def test_requires_independent_bounded_inputs():
    model = tiny('B')
    ids = np.arange(9)[None, :]
    for donor in (None, ids.copy(), ids[:, :-1], ids.astype(float), ids + 40):
        with pytest.raises(ValueError):
            analyze(model, ids, donor=donor)
    with pytest.raises(ValueError):
        analyze(model, ids, donor=ids+1, steps=201)
