import json

import numpy as np
import pytest

from devtools.diagnostics.lab_geometry import _compare, _geometry, analyze
from mini_llm.backend import BACKEND_NAME
from mini_llm.model.decoder_lm import DecoderLanguageModel
from tests.test_model_b_attention_branch_mode import _tiny_config
from tests.test_model_d import _tiny

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU geometry')


def test_geometry_reference():
    x = np.arange(6., dtype=float)[:, None]
    y = (x - 2.5) ** 2
    a = _geometry(x, 1)
    metrics, angles = _compare(a, _geometry(y, 1))
    assert metrics['cka'] == pytest.approx(0, abs=1e-14)
    np.testing.assert_allclose(angles, [90])
    assert _compare(a, _geometry(7 - 3*x, 1))[0]['cka'] == pytest.approx(1)
    assert _compare(a, _geometry(np.ones_like(x), 1))[0]['cka'] is None


@pytest.mark.parametrize('cfg', [_tiny_config('parallel'), _tiny()])
def test_frozen_geometry(cfg):
    model = DecoderLanguageModel(cfg, rng_seed=11)
    base = DecoderLanguageModel(cfg, rng_seed=11)
    before = [p.data.copy() for p in model.parameters()]
    ids = np.arange(18).reshape(2, 9)
    out = analyze(model, ids, baseline_model=base, max_samples=7, top_channels=2, eos_token_id=5)
    json.dumps(out, allow_nan=False)
    assert len(out['cross_layer']) == 6 and len(out['checkpoint']) == 3
    assert len(out['channels']) == 6 and out['principal_angles']
    for row in out['checkpoint']:
        assert row['samples'] == 7 and row['rmse'] == 0
        assert row['cka'] == pytest.approx(1)
        assert row['max_angle_deg'] < 1e-5
    ids[:, -1] = 0
    current = analyze(model, ids, max_samples=7, top_channels=2, eos_token_id=5)
    assert current['cross_layer'] == out['cross_layer'] and not current['checkpoint']
    for p, saved in zip(model.parameters(), before):
        np.testing.assert_array_equal(p.data, saved)
    with pytest.raises(ValueError, match='baseline'):
        analyze(model, ids, baseline_model=model)
    with pytest.raises(ValueError, match='512'):
        analyze(model, np.zeros((65, 9), dtype=int))
