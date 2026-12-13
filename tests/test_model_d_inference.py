from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.backend import asnumpy, xp
from mini_llm.inference_model import InferenceModel


class _Pair:
    """Stand-in for the ModelDPair decode contract, independent of training integration."""

    def __init__(self, scale):
        self.scale = scale

    def decode_one(self, x, position, cache=None):
        assert x.shape == (2, 1, 2)
        if cache is None:
            cache = SimpleNamespace(owner=self, next_position=0, previous=0)
        assert cache.owner is self and cache.next_position == position
        residual = x + self.scale * cache.previous
        cache.previous = x
        cache.next_position += 1
        return residual, cache


def test_model_d_serving_uses_pair_caches_for_prefill_decode_and_reset():
    config = SimpleNamespace(
        is_model_d=True, dtype="float32", attention_layers=None,
        dual_resolution=SimpleNamespace(enabled=True, compression_mode="local_sparse"),
        full_history_layers=(), n_layers=3, n_kv_heads=1, d_head=2, d_model=2,
        vocab_size=4, rms_eps=1e-5,
    )
    pairs = [_Pair(1), _Pair(2), object()]
    table = xp.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=xp.float32)
    training = SimpleNamespace(
        active_layers=2, blocks=pairs, embedding=SimpleNamespace(W=SimpleNamespace(data=table)),
        final_norm=SimpleNamespace(gamma=SimpleNamespace(data=xp.ones(2, dtype=xp.float32))),
        output_proj=SimpleNamespace(W=SimpleNamespace(data=table.T)),
    )
    engine = InferenceModel(config)
    engine.set_weights(training)
    assert engine.blocks == pairs[:2]

    with pytest.raises(NotImplementedError, match="EOS-triggered row resets"):
        engine.create_generation_state(2, 3, eos_token_id=0)
    state = engine.create_generation_state(2, 3)
    assert state.k_cache is state.v_cache is state.dual_summary_k_cache is None
    assert state.dual_incomplete_hidden is None
    assert state.model_d_layer_caches == [None, None]

    ids = xp.asarray([[1, 2, 3], [2, 1, 3]], dtype=xp.int32)
    engine.prefill(ids[:, :2], state)
    logits = engine.decode_one(ids[:, 2], state)
    # For inputs a, b, c, the two pairs give c + 3b + 2a at position 2.
    hidden = np.array([[3, 4], [4, 3]], dtype=np.float32)
    expected = hidden / np.sqrt((hidden**2).mean(axis=-1, keepdims=True) + config.rms_eps)
    np.testing.assert_allclose(asnumpy(logits), expected @ asnumpy(table.T), rtol=1e-6)
    assert state.length == 3 and state.remaining_capacity() == 0
    with pytest.raises(ValueError, match="remaining capacity"):
        engine.prefill(ids[:, :1], state)
    with pytest.raises(ValueError, match="No capacity remaining"):
        engine.decode_one(ids[:, 2], state)

    state.reset()
    assert state.length == 0 and state.model_d_layer_caches == [None, None]
    engine.prefill(ids[:, :1], state)
    np.testing.assert_allclose(asnumpy(engine.prefill(ids[:, 1:], state)), asnumpy(logits))
