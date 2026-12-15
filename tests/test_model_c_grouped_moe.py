"""Numerical checks for the opt-in CUDA expert and peer transport paths."""

from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream, asnumpy, xp
from mini_llm.blocks.granular_moe import GranularMoE


@pytest.mark.parametrize('grouped_routing', [False, True])
@pytest.mark.parametrize('wgrad,fused_io,fused_gate_up,fused_dx', [
    ('cublas', False, False, False), ('triton', False, False, False),
    ('triton', True, False, False), ('triton', True, True, False),
    ('triton', True, True, True),
])
def test_grouped_expert_forward_backward_matches_sorted(
        monkeypatch, grouped_routing, wgrad, fused_io, fused_gate_up, fused_dx):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.ops.cublas_grouped import available
    monkeypatch.setenv('MINI_LLM_CUBLAS_GROUPED_LOCAL_GEMM', '1')
    monkeypatch.setenv('MINI_LLM_CUBLAS_GROUPED_LOCAL_GEMM_STRICT', '1')
    monkeypatch.setenv('MINI_LLM_FUSED_EXPERT_GEMM', '0')
    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU', '1')
    if not available():
        pytest.skip('cuBLAS grouped API unavailable')
    rng = xp.random.default_rng(114)
    model = GranularMoE(128, 96, 8, 4, .03, .03, RandomStream(113), 'm', 'bfloat16', 128)
    model.grouped_wgrad = wgrad
    model.fused_expert_io = fused_io
    model.fused_expert_io_min_rows = 0
    model.fused_gate_up = fused_gate_up
    model.fused_gate_up_dx = fused_dx
    model.fused_router = False
    model.grouped = grouped_routing
    x = rng.standard_normal((2, 137, 128), dtype=xp.float32).astype('bfloat16')
    g = rng.standard_normal(x.shape, dtype=xp.float32)
    for imbalanced in (False, True):
        valid = xp.arange(137)[None, :] < xp.asarray([[137], [109]]) if imbalanced else None
        if imbalanced:
            model.weight.data.fill(0)  # deterministic ties and several empty experts
        model.dispatch = 'sorted'
        model.fused_router = False
        for p in model.parameters():
            p.zero_grad()
        expected, tape = model.forward(x, valid=valid)
        expected_dx = model.backward(g, tape)
        reference = [p.grad.copy() for p in model.parameters()]
        for p in model.parameters():
            p.zero_grad()
        model.dispatch = 'grouped'
        model.fused_router = fused_gate_up
        actual, tape = model.forward(x, valid=valid)
        actual_dx = model.backward(g, tape)
        for got, want in ((actual, expected), (actual_dx, expected_dx),
                          *((p.grad, expected) for p, expected in zip(model.parameters(), reference))):
            error = float(xp.linalg.norm((got - want).ravel()))
            scale = float(xp.linalg.norm(want.ravel()))
            assert error <= 3e-3 * scale + 1e-7


@pytest.mark.parametrize('upstream_dtype', ['bfloat16', 'float32'])
def test_router_gradient_reuses_down_backward(monkeypatch, upstream_dtype):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.blocks import grouped_granular_moe as grouped
    from mini_llm.ops.cublas_grouped import available

    monkeypatch.setenv('MINI_LLM_CUBLAS_GROUPED_LOCAL_GEMM', '1')
    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_C_MOE_DISPATCH', 'grouped')
    if not available():
        pytest.skip('cuBLAS grouped API unavailable')
    moe = GranularMoE(128, 96, 16, 4, .12, .03, RandomStream(81), 'm', 'bfloat16', 128)
    moe.fused_gate_up = False
    moe.fused_expert_io = upstream_dtype == 'bfloat16'
    moe.fused_expert_io_min_rows = 0
    rng = xp.random.default_rng(42)
    x = rng.standard_normal((2, 137, 128), dtype=xp.float32).astype('bfloat16')
    upstream = rng.standard_normal(x.shape, dtype=xp.float32).astype(upstream_dtype)
    valid = xp.arange(137)[None, :] < xp.asarray([[137], [96]])
    y, tape = moe.forward(x, valid=valid)
    original = grouped._gemms
    down = {e.W_down.data.data.ptr for e in moe.experts}
    replays = []

    def count_down_replays(specs):
        replays.extend(None for _, b, _, ta, tb in specs if not ta and not tb and b.data.ptr in down)
        return original(specs)

    monkeypatch.setattr(grouped, '_gemms', count_down_replays)
    moe.reuse_down_for_router = False
    ref_dx = moe.backward(upstream, tape)
    ref_grads = [asnumpy(p.grad) for p in moe.parameters()]
    assert replays
    for p in moe.parameters():
        p.zero_grad()
    replays.clear()
    moe.reuse_down_for_router = True
    dx = moe.backward(upstream, tape)
    assert not replays
    np.testing.assert_array_equal(asnumpy(moe.forward(x, valid=valid, return_cache=False)), asnumpy(y))
    for p, expected in zip(moe.parameters()[1:], ref_grads[1:]):
        np.testing.assert_array_equal(asnumpy(p.grad), expected, err_msg=p.name)
    for got, expected in ((asnumpy(moe.weight.grad), ref_grads[0]), (asnumpy(dx), asnumpy(ref_dx))):
        relative_l2 = np.linalg.norm(got - expected) / np.linalg.norm(expected)
        assert relative_l2 < 0.006, relative_l2


@pytest.mark.parametrize('experts,count', [(3, 17), (8, 771), (16, 16383), (32, 32768)])
def test_counting_expert_order_preserves_stable_routing(experts, count):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.ops.triton_model_c_expert_io import stable_expert_order

    rng = np.random.default_rng(41)
    ids = rng.integers(0, experts, size=count, dtype=np.int32)
    for raw in (ids, np.zeros_like(ids), ids.astype(np.int64)):
        order, counts = stable_expert_order(xp.asarray(raw), experts)
        np.testing.assert_array_equal(asnumpy(order), np.argsort(raw, kind='stable'))
        np.testing.assert_array_equal(asnumpy(counts), np.bincount(raw, minlength=experts))


@pytest.mark.parametrize('k', [2, 4])
def test_fused_expert_input_reduction_preserves_bf16_add(k):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.ops.triton_model_c_expert_io import reduce

    rng = xp.random.default_rng(43)
    shape = (257 * k, 1024)
    gate, up = (rng.standard_normal(shape, dtype=xp.float32).astype('bfloat16') for _ in range(2))
    order = xp.asarray(np.random.default_rng(43).permutation(shape[0]), dtype=xp.int32)
    rounded = gate.copy()
    rounded += up
    assert bool(xp.array_equal(reduce(gate, order, k, addend=up), reduce(rounded, order, k)))


def test_production_gate_up_pipeline_preserves_saved_projections():
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.ops.triton_model_c_expert_projection import gate_up

    moe = GranularMoE(1024, 1024, 2, 1, .02, .02, RandomStream(19), 'm', 'bfloat16', 256)
    rng = xp.random.default_rng(16)
    x = rng.standard_normal((257, 1024), dtype=xp.float32).astype('bfloat16')
    segments = ((moe.experts[0], slice(0, 193)), (moe.experts[1], slice(193, 257)))
    for a, b in zip(gate_up(x, segments, save=True), gate_up(x, segments, save=True, num_stages=3)):
        assert bool(xp.array_equal(a, b))


def test_fused_topk_router_matches_fp32_reference_and_breaks_ties():
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    rng = xp.random.default_rng(441)
    moe = GranularMoE(96, 64, 12, 4, .03, .03, RandomStream(87), 'r', 'bfloat16', 256)
    x = rng.standard_normal((259, 96), dtype=xp.float32).astype('bfloat16')
    for ties in (False, True):
        if ties:
            moe.weight.data.fill(0)
        moe.fused_router = False
        expected, weights = moe._route(x)
        moe.fused_router = True
        selected, routed = moe._route(x)
        np.testing.assert_array_equal(asnumpy(selected), asnumpy(expected))
        np.testing.assert_allclose(asnumpy(routed), asnumpy(weights), atol=2e-7, rtol=2e-6)
        if ties:
            np.testing.assert_array_equal(asnumpy(selected[0]), np.arange(4))


def test_resident_expert_tape_matches_recomputation(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from mini_llm.blocks import grouped_granular_moe as grouped
    from mini_llm.ops.cublas_grouped import available
    monkeypatch.setenv('MINI_LLM_CUBLAS_GROUPED_LOCAL_GEMM', '1')
    monkeypatch.setenv('MINI_LLM_FUSED_SWIGLU', '1')
    if not available():
        pytest.skip('cuBLAS grouped API unavailable')
    rng = xp.random.default_rng(718)
    moe = GranularMoE(128, 96, 8, 2, .03, .03, RandomStream(42), 'm', 'bfloat16', 64)
    moe.dispatch = 'grouped'
    moe.fused_gate_up = False
    x = rng.standard_normal((2, 57, 128), dtype=xp.float32).astype('bfloat16')
    upstream = rng.standard_normal(x.shape, dtype=xp.float32)
    valid = xp.arange(57)[None, :] < xp.asarray([[57], [44]])
    expected, cache = moe.forward(x, valid=valid)
    expected_dx = moe.backward(upstream, cache)
    grads = [p.grad.copy() for p in moe.parameters()]
    for p in moe.parameters():
        p.zero_grad()
    actual, cache = moe.forward(x, valid=valid, retain_experts=True)
    assert len(cache[2]) == 2

    def forbid_replay(*args, **kwargs):
        pytest.fail('the retained execution tape must not replay gate/up')

    monkeypatch.setattr(grouped, '_gate_up', forbid_replay)
    dx = moe.backward(upstream, cache)
    assert not cache[2]
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
    np.testing.assert_allclose(asnumpy(dx), asnumpy(expected_dx), rtol=2e-6, atol=1e-7)
    for p, expected in zip(moe.parameters(), grads):
        np.testing.assert_allclose(asnumpy(p.grad), asnumpy(expected), rtol=2e-6, atol=1e-7)


def test_model_c_resident_expert_row_policy(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    from dataclasses import replace
    from mini_llm.config import ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.ops.cublas_grouped import available

    monkeypatch.setenv('MINI_LLM_CUBLAS_GROUPED_LOCAL_GEMM', '1')
    monkeypatch.setenv('MINI_LLM_MODEL_C_MOE_DISPATCH', 'grouped')
    monkeypatch.setenv('MINI_LLM_MODEL_C_RESIDENT_EXPERT_ROWS', '8')
    monkeypatch.setenv('MINI_LLM_DUAL_RESOLUTION_LOCAL_KERNEL', 'cupy')
    monkeypatch.setenv('MINI_LLM_DUAL_RESOLUTION_GLOBAL_KERNEL', 'cupy')
    if not available():
        pytest.skip('cuBLAS grouped API unavailable')
    base = ModelConfig.model_c()
    cfg = replace(base, n_layers=1, d_model=128, d_head=64, n_q_heads=2, n_kv_heads=2,
                  d_ff=64, context_length=32, tokenizer_vocab_size=64, dtype='bfloat16',
                  dual_resolution=replace(base.dual_resolution, block_size=16, local_window=32,
                                          long_local_window=32, sparse_retrieval_layers=()))
    model = DecoderLanguageModel(cfg, rng_seed=14)
    for rows, checkpoint, retain in ((8, False, True), (9, False, False), (8, True, False)):
        tokens = xp.arange(rows, dtype=xp.int32)[None]
        head, tape = model.forward_body(tokens, activation_checkpoint=checkpoint)
        if not checkpoint:
            pair = tape['block_caches'][0]
            conv_moe = pair['convolution'][-1]
            attn_moe = pair['attention']['moe_cache']
            assert (len(conv_moe) == len(attn_moe) == 3) is retain
        model.zero_grad()
        model.backward_body(xp.ones(head.shape, dtype=xp.float32), tape)
        assert bool(xp.all(xp.isfinite(model.embedding.W.grad)))


def test_peer_weights_are_bitwise_lossless(tmp_path):
    from mini_llm.heterogeneous_production import _copy
    initial = np.arange(256, dtype=np.uint16).reshape(16, 16) + 16000
    source = SimpleNamespace(data=xp.asarray(initial).view('bfloat16'))
    destination = SimpleNamespace(data=xp.empty_like(source.data))
    buffer = np.memmap(tmp_path / 'wire', dtype=np.uint16, mode='w+', shape=(initial.size,))
    _copy([source], buffer, 'data', True)
    _copy([destination], buffer, 'data', False)
    np.testing.assert_array_equal(asnumpy(destination.data.view('uint16')), initial)


def test_peer_direct_fp32_gradient_export_preserves_bits(tmp_path):
    from mini_llm.heterogeneous_production import _copy

    words = np.array([0x00000000, 0x80000000, 0x3f800000, 0xff800000,
                      0x7f800000, 0x7fc00001], dtype=np.uint32).reshape(2, 3)
    source = xp.asarray(words).view('float32')
    parameters = [SimpleNamespace(grad=source), SimpleNamespace(grad=source.T)]
    buffer = np.memmap(tmp_path / 'wire-fp32', dtype=np.float32, mode='w+', shape=(words.size * 2,))
    _copy(parameters, buffer, 'grad', True, direct_fp32_export=True)
    np.testing.assert_array_equal(buffer.view('uint32'), np.concatenate([words.ravel(), words.T.ravel()]))
