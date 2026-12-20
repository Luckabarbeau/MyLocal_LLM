"""CPU contracts for Model D's packed local/sparse attention."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream, asnumpy, xp
from mini_llm.config import DualResolutionConfig
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
from mini_llm.ops.local_sparse_attention import LocalSparseAttention


cpu_only = pytest.mark.skipif(BACKEND_NAME != "numpy", reason="NumPy attention oracle")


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


@cpu_only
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


@cpu_only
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


@cpu_only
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


def test_cuda_model_d_fused_decode_groups_match_eager():
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.ops.triton_dual_resolution_local import decode_group
    rng = np.random.default_rng(51)
    for heads, count, capacity in [(1, 1, 2), (1, 79, 128), (12, 512, 512), (1, 4095, 4096)]:
        # Include a strided chunk row, a nonzero head offset and unused cache slots.
        q = xp.asarray(rng.standard_normal((2, 3, 16, 64), dtype=np.float32)).astype('bfloat16')
        q = q[:, 1, 1:heads + 1]
        k, v = [xp.asarray(rng.standard_normal((2, capacity, heads, 64), dtype=np.float32)).astype('bfloat16')
                for _ in range(2)]
        out = xp.full((2, 3, 16, 64), xp.nan, dtype=xp.float32)
        view = out[:, 1, 1:heads + 1]
        decode_group(q, k, v, view, count, 0.125)
        scores = (q.astype(xp.float32)[:, :, None] @ k[:, :count].astype(xp.float32).transpose(0, 2, 3, 1)) * 0.125
        p = xp.exp(scores - scores.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        expected = (p @ v[:, :count].astype(xp.float32).transpose(0, 2, 1, 3))[:, :, 0]
        np.testing.assert_allclose(asnumpy(view), asnumpy(expected), rtol=1e-4, atol=1e-5)
        assert int(xp.isfinite(out).sum()) == view.size


def test_cuda_bf16_context_grad_matches_fp32_storage(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    monkeypatch.setenv('MINI_LLM_MODEL_D_TUNED_SPARSE_KV', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_BF16_CONTEXT_GRAD', '1')
    attn = LocalSparseAttention(1024, 16, 16, 64, .02, .003, dtype='bfloat16',
                                rng=RandomStream(73), sparse_phases=(4, 9, 15))
    rng = np.random.default_rng(941)
    shape = (2, 2113, 1024)
    x = xp.asarray(rng.normal(size=shape).astype(np.float32)).astype('bfloat16')
    grad = xp.asarray(rng.normal(size=shape).astype(np.float32))
    docs = (xp.arange(shape[1], dtype=xp.int32)[None, :] + xp.array([[0], [37]], dtype=xp.int32)) // 509
    _, tape = attn.forward(x, dual_resolution_metadata={'document_ids': docs})
    out = attn._projection_backward(grad[None], tape['activation'], attn.Wo, False)
    assert str(out.dtype) == 'bfloat16'
    actual = asnumpy(attn.backward(grad, tape))
    grads = [asnumpy(p.grad) for p in attn.parameters()]
    attn.zero_grad()
    attn.bf16_context_grad = False
    expected = attn._projection_backward(grad[None], tape['activation'], attn.Wo, False)
    assert expected.dtype == xp.float32
    np.testing.assert_array_equal(asnumpy(out), asnumpy(expected))
    np.testing.assert_array_equal(actual, asnumpy(attn.backward(grad, tape)))
    for reference, p in zip(grads, attn.parameters()):
        np.testing.assert_array_equal(reference, asnumpy(p.grad))


@pytest.mark.parametrize('batch,length,chunk', [(1, 4096, 4096), (2, 175, 128)])
def test_cuda_split_qkv_wgrad(monkeypatch, batch, length, chunk):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.ops import local_sparse_attention as attention
    from mini_llm.ops import cublas_fp16_gemm as gemm
    from unittest.mock import patch

    for key in ('MINI_LLM_FUSED_QKV_ROPE_FORWARD', 'MINI_LLM_FUSED_ROPE_BACKWARD',
                'MINI_LLM_MODEL_D_FUSED_QKV_GRAD', 'MINI_LLM_MODEL_D_SPLIT_QKV_WGRAD'):
        monkeypatch.setenv(key, '1')
    attn = LocalSparseAttention(1024, 16, 16, 64, .02, .003, dtype='bfloat16',
                                rng=RandomStream(86), sparse_phases=(4, 9, 15))
    assert attn.split_qkv_wgrad
    attn.projection_chunk_tokens = chunk
    rng = np.random.default_rng(79)
    x, dy = [xp.asarray(rng.standard_normal((batch, length, 1024), dtype=np.float32)) for _ in range(2)]
    x = x.astype('bfloat16')
    pos = xp.arange(length, dtype=xp.int32)[None, :] + 37 * xp.arange(batch, dtype=xp.int32)[:, None]
    _, tape = attn.forward(x, dual_resolution_metadata={'document_ids': pos // 179, 'position_ids': pos % 179})
    original_pack = attention._prepare_inverse_rope_pack_tiles
    tiles = []

    def capture(*args, **kw):
        pack = original_pack(*args, **kw)
        def save(start, stop):
            grad, compute = pack(start, stop)
            tiles.append(grad.copy())
            return grad, compute
        return save

    attn.split_qkv_wgrad = False
    with patch.object(attention, '_prepare_inverse_rope_pack_tiles', capture):
        dx = attn.backward(dy, tape)
    reference = attn.Wqkv.grad.copy()
    # Reproduce the FP32 tile-add order rather than doubling an already rounded sum.
    wo = [attn.Wo.grad.copy()]
    attn.backward(dy, tape)
    wo.append(attn.Wo.grad.copy())
    # Sample all three branches with a separate FP64 reduction over every token.
    fp64 = x.reshape(-1, 1024)[:, ::8].astype(xp.float64).T @ xp.concatenate(tiles)[:, ::8].astype(xp.float64)
    attn.zero_grad()
    attn.split_qkv_wgrad = True
    with patch.object(gemm, 'bf16_wgrad_accumulate', wraps=gemm.bf16_wgrad_accumulate) as accumulate:
        for step in (1, 2):
            xp.testing.assert_array_equal(attn.backward(dy, tape), dx)
            actual = attn.Wqkv.grad / step
            assert float(xp.linalg.norm(actual - reference) / xp.linalg.norm(reference)) < 1e-5
            assert float(xp.linalg.norm(actual[::8, ::8] - fp64) / xp.linalg.norm(fp64)) < 1e-5
            xp.testing.assert_array_equal(attn.Wo.grad, wo[step - 1])
        assert accumulate.call_count == 4 * len(tiles)
        saved = attn.Wqkv.grad.copy()
        attn.backward(dy, tape, accumulate_parameter_grads=False)
        xp.testing.assert_array_equal(attn.Wqkv.grad, saved)
        assert accumulate.call_count == 4 * len(tiles)


def test_cuda_fused_qkv_gradient_tiles_preserve_fp32_weight_operand(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.ops import local_sparse_attention as attention

    for flag in ('MINI_LLM_FUSED_QKV_ROPE_FORWARD', 'MINI_LLM_FUSED_ROPE_BACKWARD'):
        monkeypatch.setenv(flag, '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_FUSED_QKV_GRAD', '0')
    attn = LocalSparseAttention(1024, 16, 16, 64, .02, .003, dtype='bfloat16',
                                rng=RandomStream(86), sparse_phases=(4, 9, 15))
    attn.projection_chunk_tokens = 128
    rng = np.random.default_rng(32)
    shape = (2, 175, 1024)
    x = xp.asarray(rng.normal(0, .25, shape).astype(np.float32)).astype('bfloat16')
    dy = xp.asarray(rng.normal(0, .25, shape).astype(np.float32))
    pos = xp.arange(shape[1], dtype=xp.int32)[None, :] + xp.array([[0], [37]], dtype=xp.int32)
    docs, positions = pos // 67, pos % 67
    _, tape = attn.forward(x, dual_resolution_metadata={'document_ids': docs, 'position_ids': positions})
    want = asnumpy(attn.backward(dy, tape))
    grads = [asnumpy(p.grad) for p in attn.parameters()]
    attn.zero_grad()
    original_pack = attention._prepare_inverse_rope_pack_tiles

    def assert_packed(*args, **kwargs):
        result = original_pack(*args, **kwargs)
        assert result is not None
        return result

    monkeypatch.setattr(attention, '_prepare_inverse_rope_pack_tiles', assert_packed)
    attn.fused_qkv_grad = True
    for compact in (False, True):
        attn.zero_grad()
        dx = attn.backward(dy, tape, bf16_input_grad=compact)
        assert str(dx.dtype) == ('bfloat16' if compact else 'float32')
        np.testing.assert_array_equal(asnumpy(dx.astype('float32')), want)
        for p, reference in zip(attn.parameters(), grads):
            np.testing.assert_array_equal(asnumpy(p.grad), reference)


@pytest.mark.parametrize('length,phases', [(16, (0, 1, 15)), (1373, (4, 9, 15)),
                                          (1392, (15, 0, 8)), (4096, (4, 9, 15))])
def test_cuda_grouped_attention_matches_separate_grids(length, phases):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    attn = LocalSparseAttention(1024, 16, 16, 64, .02, .003, dtype='bfloat16',
                                rng=RandomStream(53), sparse_phases=phases)
    attn.tune_sparse_kv = attn.reuse_sparse_delta = True
    shape = (2 if length < 4096 else 1, length, 16, 64)
    rng = np.random.default_rng(51)
    q, k, v, dout = (xp.asarray(rng.normal(0, .25, shape).astype(np.float32)).astype('bfloat16')
                     for _ in range(4))
    t = xp.arange(length, dtype=xp.int32)[None, :]
    docs = (t + xp.arange(shape[0], dtype=xp.int32)[:, None] * 83) // 631
    docs[:, -3:] = -t[:, -3:]
    def run(grouped):
        attn.group_sparse_heads = attn.group_local_heads = attn.local_tile_max = grouped
        attn.shallow_local_dq = grouped
        out, tape = attn._cuda_forward(q, k, v, docs)
        assert len(tape[1]) == (1 if grouped and not length % 16 else 3)
        return out, tape[0], *attn._cuda_backward(dout, q, k, v, docs, out, tape)
    reference = run(False)
    for actual, expected in zip(run(True), reference):
        xp.testing.assert_array_equal(actual, expected)


def test_cuda_sparse_kv_reuses_fp32_delta_with_packed_documents(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    monkeypatch.setenv('MINI_LLM_MODEL_D_TUNED_SPARSE_KV', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_REUSE_SPARSE_DELTA', '0')
    attn = LocalSparseAttention(1024, 16, 16, 64, .02, .003, dtype='bfloat16',
                                rng=RandomStream(86), sparse_phases=(4, 9, 15))
    rng = np.random.default_rng(32)
    shape = (2, 1373, 16, 64)
    q, k, v, dout = (xp.asarray(rng.normal(0, .25, shape).astype(np.float32)).astype('bfloat16')
                     for _ in range(4))
    docs = (xp.arange(shape[1], dtype=xp.int32)[None, :] + xp.array([[0], [37]], dtype=xp.int32)) // 631
    out, tape = attn._cuda_forward(q, k, v, docs)
    want_q, want_k, want_v = attn._cuda_backward(dout, q, k, v, docs, out, tape)
    attn.reuse_sparse_delta = True
    got_q, got_k, got_v = attn._cuda_backward(dout, q, k, v, docs, out, tape)
    np.testing.assert_array_equal(asnumpy(got_q), asnumpy(want_q))
    np.testing.assert_allclose(asnumpy(got_k), asnumpy(want_k), rtol=1e-4, atol=2e-5)
    np.testing.assert_array_equal(asnumpy(got_v), asnumpy(want_v))


@pytest.mark.parametrize('resident_tail', (0, 1))
def test_cuda_model_d_offloaded_pair_inputs_with_resident_attention_splits(resident_tail, monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from dataclasses import replace
    from mini_llm.config import ModelConfig
    from mini_llm.model.block_replay_offload import HostBlockInput
    from mini_llm.model.decoder_lm import DecoderLanguageModel

    monkeypatch.setenv('MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB', '0')
    monkeypatch.setenv('MINI_LLM_MODEL_D_OFFLOADED_SPLIT_REPLAY_MIB', '8')
    monkeypatch.setenv('MINI_LLM_BLOCK_REPLAY_OFFLOAD_THRESHOLD', '0')
    monkeypatch.setenv('MINI_LLM_BLOCK_REPLAY_OFFLOAD_KEEP_LAYERS', '2')
    cfg = replace(ModelConfig.model_d(), dtype='bfloat16', d_ff=128, n_layers=4, context_length=512)
    model = DecoderLanguageModel(cfg, rng_seed=8)
    tokens = xp.arange(139, dtype=xp.int32)[None, :]
    dy = xp.asarray(np.random.default_rng(23).normal(size=(1, 139, 1024)).astype(np.float32))
    want, tape = model.forward_body(tokens, activation_checkpoint=True)
    assert 'model_d_attention_inputs' not in tape
    model.backward_body(dy, tape)
    grads = [asnumpy(p.grad) for p in model.parameters()]
    model.zero_grad()

    monkeypatch.setenv('MINI_LLM_BLOCK_REPLAY_OFFLOAD_THRESHOLD', '128')
    monkeypatch.setenv('MINI_LLM_MODEL_D_OFFLOADED_TAIL_LAYERS', str(resident_tail))
    actual, tape = model.forward_body(tokens, activation_checkpoint=True)
    assert sum(isinstance(a, HostBlockInput) for a in tape['block_checkpoints']) == 2
    assert len(tape.get('model_d_resident_tail', ())) == resident_tail
    assert len(tape['model_d_attention_inputs']) == cfg.n_layers - resident_tail
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(want))
    stage = tape['block_replay_offload']
    model.backward_body(dy, tape)
    assert stage.host is None
    for p, reference in zip(model.parameters(), grads):
        np.testing.assert_array_equal(asnumpy(p.grad), reference)


def test_cuda_model_d_fused_residual_norm_matches_separate(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from dataclasses import replace
    from mini_llm.blocks.model_d_pair import ModelDPair
    from mini_llm.config import ModelConfig

    monkeypatch.setenv('MINI_LLM_FUSED_BF16_RMSNORM', '1')
    monkeypatch.setenv('MINI_LLM_FUSED_TRAIN_RESIDUAL_RMSNORM', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_D_FUSE_RESIDUAL_NORM', '0')
    cfg = replace(ModelConfig.model_d(), dtype='bfloat16', d_ff=128, dense_ffn_chunk_tokens=170)
    pair = ModelDPair(model_config=cfg, rng=RandomStream(93), dtype='bfloat16', name='blocks.0')
    rng = np.random.default_rng(282)
    x, dy = (xp.asarray(rng.normal(size=(2, 121, 1024)).astype(np.float32)) for _ in range(2))
    y, tape = pair.forward(x)
    want_dx = asnumpy(pair.backward(dy, tape))
    want_grad = [asnumpy(p.grad) for p in pair.parameters()]
    for p in pair.parameters():
        p.zero_grad()
    pair.fuse_residual_norm = True
    actual, tape = pair.forward(x)
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(y))
    np.testing.assert_array_equal(asnumpy(pair.backward(dy, tape)), want_dx)
    for parameter, wanted in zip(pair.parameters(), want_grad):
        np.testing.assert_array_equal(asnumpy(parameter.grad), wanted)