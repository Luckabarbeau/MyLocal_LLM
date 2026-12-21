import json
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from devtools.diagnostics.lab_semantic import _VALUES, _expressions, _score, semantic_probe
from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU diagnostic')


def test_exact_split_and_retrieval_controls():
    for i, n in enumerate(_VALUES):
        add, sub, div, mixed = [text.split() for text in _expressions(n)]
        assert all(row[-1] == '=' for row in (add, sub, div, mixed))
        assert (add[1], sub[1], div[1], mixed[1], mixed[3]) == ('+', '-', '/', '*', '-')
        assert int(add[0]) + int(add[2]) == int(sub[0]) - int(sub[2]) == n
        assert Fraction(int(div[0]), int(div[2])) == int(mixed[0])*int(mixed[2])-int(mixed[4]) == n
        assert abs(n - _VALUES[i ^ 1]) == 1
    states = np.repeat(np.eye(len(_VALUES))[:, None, :], 4, axis=1)
    states[:, 3] = states[np.arange(len(states)) ^ 1, 3]
    assert [r['accuracy'] for r in _score(states)] == [1, 0]
    assert all(r['accuracy'] == 0.5 for r in _score(np.ones_like(states)))


@pytest.mark.parametrize('family', ['B', 'D'])
def test_native_frozen_probe(family):
    common = dict(tokenizer_vocab_size=128, context_length=32, n_layers=2)
    if family == 'D':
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
    decoder = DecoderLanguageModel(cfg, rng_seed=13, dtype='float32')
    before = [(p.data.copy(), p.grad.copy()) for p in decoder.parameters()]
    bundle = SimpleNamespace(model=decoder, tokenizer=SimpleNamespace(encode=lambda s: list(s.encode())))
    rows = semantic_probe(bundle)
    assert rows == semantic_probe(bundle)
    assert len(rows) == 2
    json.dumps(rows, allow_nan=False)
    for row in rows:
        assert row['comparisons'] == 8 and 0 <= row['accuracy'] <= 1
        assert all(isinstance(v, (str, float, int)) for v in row.values())
    for p, (data, grad) in zip(decoder.parameters(), before):
        np.testing.assert_array_equal(p.data, data)
        np.testing.assert_array_equal(p.grad, grad)
    bundle.tokenizer.encode = lambda s: [1]
    with pytest.raises(ValueError, match='collapsed'):
        semantic_probe(bundle)
