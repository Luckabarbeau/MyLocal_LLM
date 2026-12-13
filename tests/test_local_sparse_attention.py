"""CPU contracts for Model D's packed local/sparse attention."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream
from mini_llm.config import DualResolutionConfig
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
from mini_llm.ops.local_sparse_attention import LocalSparseAttention


pytestmark = pytest.mark.skipif(BACKEND_NAME != "numpy", reason="NumPy attention oracle")


def _attention(phases=(1, 3, 7), dtype="float64"):
    config = DualResolutionConfig(
        block_size=2, local_window=4, long_local_window=8, long_local_heads=1,
        global_enabled=False, compression_mode="matrix_pool", sparse_retrieval_stride=16,
    )
    return LocalSparseAttention(24, 6, 6, 4, .2, .15, rope_base=3000.0,
                                rng=RandomStream(71), dtype=dtype,
                                dual_resolution_config=config, sparse_phases=phases)


def _dense_oracle(attn, x, docs, positions):
    b, t, _ = x.shape
    h, d = attn.n_q_heads, attn.d_head
    wq, wk, wv = np.split(attn.Wqkv.data, 3, axis=1)
    q, k, v = [(x @ w).reshape(b, t, h, d) for w in (wq, wk, wv)]
    frequency = attn.rope_base ** (-np.arange(0, d, 2) / d)
    angles = positions[:, :, None, None] * frequency
    cos, sin = np.cos(angles), np.sin(angles)

    def rotate(a):
        out = np.empty_like(a)
        out[..., ::2] = a[..., ::2] * cos - a[..., 1::2] * sin
        out[..., 1::2] = a[..., ::2] * sin + a[..., 1::2] * cos
        return out

    q, k = rotate(q), rotate(k)
    context = np.zeros_like(q)
    for row in range(b):
        for token in range(t):
            same_doc = [j for j in range(token + 1) if docs[row, j] == docs[row, token]]
            for head in range(h):
                if head < attn.n_local_heads:
                    window = attn.long_local_window if head < attn.long_local_heads else attn.local_window
                    indices = [j for j in same_doc if token - j < window]
                else:
                    phase = attn.sparse_phases[head - attn.n_local_heads]
                    indices = [j for j in same_doc if j % attn.sparse_stride == phase]
                if indices:
                    logits = k[row, indices, head] @ q[row, token, head] / np.sqrt(d)
                    weights = np.exp(logits - np.max(logits))
                    context[row, token, head] = weights @ v[row, indices, head] / weights.sum()
    return context.reshape(x.shape) @ attn.Wo.data


def test_default_head_partition_and_optimizer_matrix_boundaries():
    attn = LocalSparseAttention(64, 16, 16, 4, .02, .02, rng=RandomStream(83),
                                name="blocks.0.attention")
    assert attn.n_local_heads == 13
    assert attn.long_local_heads == 1
    assert attn.sparse_phases == (0, 5, 10)
    assert attn.sparse_stride == 16
    assert [p.name for p in attn.parameters()] == ["blocks.0.attention.Wqkv", "blocks.0.attention.Wo"]
    assert attn.Wqkv.shape == (64, 192)
    assert attn.Wqkv.muon_column_splits == (64, 64, 64)
    with pytest.raises(ValueError, match="independent K/V"):
        LocalSparseAttention(64, 16, 4, 4, .02, .02)
    with pytest.raises(ValueError, match="sparse phase"):
        _attention(phases=(0, 16, 1))


def test_forward_matches_independent_oracle_with_packed_documents_and_rope_override():
    attn = _attention()
    attn._query_chunk = 5  # Force phases and document boundaries to cross chunks.
    attn.Wo.data[:] = np.eye(attn.d_model)
    x = np.random.default_rng(76).normal(size=(2, 37, attn.d_model))
    tokens = np.ones(x.shape[:2], dtype=np.int32)
    tokens[0, [10, 19]] = tokens[1, [4, 25]] = 99
    metadata = build_dual_resolution_metadata(tokens, 99, block_size=2)
    for override in (None, 2 * metadata["position_ids"] + np.arange(2)[:, None]):
        y = attn.forward(x, return_cache=False, position_ids=override, dual_resolution_metadata=metadata)
        positions = metadata["position_ids"] if override is None else override
        want = _dense_oracle(attn, x, metadata["document_ids"], positions)
        np.testing.assert_allclose(y, want, rtol=1e-6, atol=2e-7)
    heads = y.reshape(*x.shape[:2], attn.n_q_heads, attn.d_head)
    # After an EOS at 10, head 3 (phase 1) sees nothing until tensor index 17.
    # Resetting the phase at the document boundary would instead select index 12.
    np.testing.assert_array_equal(heads[0, 11:17, 3], 0)
    assert np.any(heads[0, 17, 3] != 0)
    assert np.any(heads[0, 12, :3] != 0)


def test_backward_checks_each_packed_projection_and_input():
    rng = np.random.default_rng(520)
    attn = _attention()
    attn._query_chunk = 5
    attn.projection_chunk_tokens = 9
    x = rng.normal(size=(1, 26, attn.d_model))
    tokens = np.ones(x.shape[:2], dtype=np.int32)
    tokens[0, 3] = 99
    metadata = build_dual_resolution_metadata(tokens, 99, block_size=2)
    upstream = rng.normal(size=x.shape)
    _, cache = attn.forward(x, dual_resolution_metadata=metadata)
    dx = attn.backward(upstream, cache)
    width = attn.d_model
    gradients = tuple(p.grad.copy() for p in attn.parameters())
    dx_no_accum = attn.backward(upstream, cache, accumulate_parameter_grads=False, consume_cache=True)
    assert not cache
    np.testing.assert_array_equal(dx_no_accum, dx)
    for p, want in zip(attn.parameters(), gradients):
        np.testing.assert_array_equal(p.grad, want)

    def objective():
        return (attn.forward(x, return_cache=False, dual_resolution_metadata=metadata) * upstream).sum()

    # Test individual head groups in all Q/K/V matrices, not just a combined
    # direction that could hide loss of the sparse K/V scatter contribution.
    column_groups = [slice(start, stop) for i in range(3) for start, stop in (
        (i * width, i * width + attn.n_local_heads * attn.d_head),
        (i * width + attn.n_local_heads * attn.d_head, (i + 1) * width),
    )]
    probes = [(x, dx), (attn.Wo.data, attn.Wo.grad)]
    probes += [(attn.Wqkv.data[:, s], attn.Wqkv.grad[:, s]) for s in column_groups]
    eps = 1e-5
    for value, analytical in probes:
        direction = rng.normal(size=value.shape)
        direction /= np.linalg.norm(direction)
        initial = value.copy()
        value[...] = initial + eps * direction
        plus = objective()
        value[...] = initial - eps * direction
        minus = objective()
        value[...] = initial
        np.testing.assert_allclose((plus - minus) / (2 * eps),
                                   np.sum(analytical * direction), rtol=2e-5, atol=2e-7)