import json
from dataclasses import replace

import numpy as np
import pytest

from devtools.diagnostics.lab_sensitivity import _measure, analyze
from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel


def test_linear_map():
    a = np.diag([4., 1.])
    report = _measure(lambda x: (a @ x)[None], lambda u: a.T @ u[0], np.zeros(2),
                      np.array([1]), np.random.default_rng(42), (1e-3, 1e-5), 1e-4, 10, 2)
    assert report['jacobian'][-1]['sigma'] == pytest.approx(4.)
    assert report['jacobian'][-1]['residual'] < 1e-8
    for row in report['step_sweep']:
        assert row['absolute_error'] < 1e-9
    for row, delta in zip(report['directional_derivatives'], report['propagation']):
        assert row['gradient_norm'] == pytest.approx(np.sqrt(4.25))
        assert row['analytical'] == pytest.approx(row['projected_jvp'])
        assert delta['gain'] == pytest.approx(row['jvp_norm'])
        assert delta['linearization_error'] < 1e-15


@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU reference only')
@pytest.mark.parametrize('family', ['B', 'D'])
def test_native(family):
    if family == 'B':
        base = ModelConfig.dual_resolution_matrix_pool_1024_20l()
        dual = replace(base.dual_resolution, block_size=4, local_window=8, long_local_window=8,
                       long_local_heads=1, compression_dim=8, compression_heads=2, summaries_per_block=4,
                       global_heads=2, global_head_dim=4, max_blocks=8, global_query_chunk=8,
                       attention_branch_mode='parallel')
        cfg = replace(base, tokenizer_vocab_size=31, context_length=12, n_layers=2, d_model=16,
                      d_ff=32, n_q_heads=4, n_kv_heads=2, d_head=4, dual_resolution=dual, dtype='float32')
    else:
        base = ModelConfig.model_d()
        dual = replace(base.dual_resolution, block_size=2, local_window=4, long_local_window=8)
        cfg = replace(base, tokenizer_vocab_size=37, context_length=32, n_layers=2, d_model=24,
                      n_q_heads=6, n_kv_heads=6, d_head=4, d_ff=36, convolution_groups=3,
                      convolution_projection_dim=4, dense_ffn_chunk_tokens=5, dual_resolution=dual)
    model = DecoderLanguageModel(cfg, rng_seed=21, dtype='float32')
    ids = np.array([[1, 2, 1, 3, 4, 5, 6, 7, 8]])
    grad = model.embedding.W.grad
    grad.fill(3)
    baseline = model.forward(ids[:, :-1], return_cache=False)
    report = analyze(model, ids, position=2, iterations=2, directions=1)
    json.dumps(report, allow_nan=False)
    assert model.embedding.W.grad is grad and np.all(grad == 3)
    np.testing.assert_array_equal(baseline, model.forward(ids[:, :-1], return_cache=False))
    assert len(report['propagation']) == 8
    assert all(r['gain'] == 0 for r in report['propagation'][:2])
    assert report['propagation'][2]['gain'] > 0
    assert report['jacobian'][-1]['sigma'] > 0
    assert min(r['absolute_error'] for r in report['step_sweep']) < 1e-4
    with pytest.raises(ValueError):
        analyze(model, ids, position=8)
