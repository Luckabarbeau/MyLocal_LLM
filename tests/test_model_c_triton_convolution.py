"""CUDA parity for the Model C dynamic-convolution implementation."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream, asnumpy, xp
from mini_llm.ops.dynamic_convolution import DynamicCausalConvolution


@pytest.mark.parametrize('dtype', ['float32', 'bfloat16'])
def test_cuda_packed_convolution_reference_parity(monkeypatch, dtype):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    pytest.importorskip('triton')
    rng = np.random.default_rng(216)
    data = xp.asarray(rng.normal(size=(2, 33, 75)).astype(np.float32)).astype(dtype)
    g = xp.asarray(rng.normal(size=data.shape).astype(np.float32))
    docs = xp.asarray(np.repeat(np.arange(3), [3, 14, 16])[None, :].repeat(2, axis=0))
    valid = xp.arange(33)[None, :] < xp.asarray([[33], [22]])
    monkeypatch.setenv('MINI_LLM_MODEL_C_CONV_KERNEL', 'reference')
    op = DynamicCausalConvolution(75, 19, 16, 0.16, RandomStream(217), 'conv', dtype)
    op.bias.data[...] = xp.asarray(rng.normal(scale=.2, size=(15,)).astype(np.float32))
    reference, tape = op.forward(data, documents=docs, valid=valid)
    dx = op.backward(g, tape)
    gradients = [p.grad.copy() for p in op.parameters()]
    for p in op.parameters():
        p.zero_grad()
    op.kernel = 'triton'
    actual, tape = op.forward(data, documents=docs, valid=valid)
    actual_dx = op.backward(g, tape)
    for name, observed, expected in [('output', actual, reference), ('input', actual_dx, dx),
                                     *((p.name, p.grad, prior) for p, prior in zip(op.parameters(), gradients))]:
        observed, expected = asnumpy(observed), asnumpy(expected)
        difference = observed - expected
        relative_l2 = np.linalg.norm(difference) / np.linalg.norm(expected)
        print(dtype, name, f'max_abs={np.max(np.abs(difference)):.3g}', f'rel_l2={relative_l2:.3g}')
        assert relative_l2 < 2e-6
        assert np.max(np.abs(difference)) < 4e-5
    np.testing.assert_array_equal(asnumpy(actual)[~asnumpy(valid)], 0)
    np.testing.assert_array_equal(asnumpy(actual)[:, [0, 3, 17]], 0)


def test_production_convolution_tiles_preserve_packed_gradients(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    pytest.importorskip('triton')
    from mini_llm.ops import triton_dynamic_convolution as kernels

    monkeypatch.setenv('MINI_LLM_MODEL_C_CONV_KERNEL', 'triton')
    rng = xp.random.default_rng(31)
    shape = (2, 8193, 1024)
    h = rng.standard_normal(shape, dtype=xp.float32).astype('bfloat16')
    dy = rng.standard_normal(shape, dtype=xp.float32)
    positions = xp.arange(shape[1])[None, :]
    documents = xp.repeat(positions // 257, 2, axis=0)
    valid = positions < xp.asarray([[8193], [8090]])
    op = DynamicCausalConvolution(1024, 64, 16, .02, RandomStream(17), 'conv', 'bfloat16')
    assert kernels._gather_geometry(h, False) == (1024, 8)
    assert kernels._delta_geometry(h, 15) == (16, 8)

    def run():
        for p in op.parameters():
            p.zero_grad()
        y, tape = op.forward(h, documents=documents, valid=valid)
        dx = op.backward(dy, tape)
        return (y, dx, *(p.grad.copy() for p in op.parameters()))

    actual = run()
    monkeypatch.setattr(kernels, '_gather_geometry', lambda x, future: (256, 4))
    monkeypatch.setattr(kernels, '_delta_geometry', lambda h, offsets: (4, 4))
    for got, want in zip(actual, run()):
        assert bool(xp.array_equal(got, want))
    assert bool(xp.all(actual[0][:, ::257] == 0))
    assert bool(xp.all(actual[0][~valid] == 0))


def test_bf16_model_c_packed_decode(monkeypatch):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA CuPy')
    pytest.importorskip('triton')
    from dataclasses import replace
    from mini_llm.config import ModelConfig
    from mini_llm.inference_model import InferenceModel
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata

    monkeypatch.setenv('MINI_LLM_MODEL_C_CONV_KERNEL', 'triton')
    monkeypatch.setenv('MINI_LLM_MODEL_C_MOE_DISPATCH', 'sorted')
    config = ModelConfig.model_c()
    config = replace(config, n_layers=2, d_model=192, n_q_heads=3, n_kv_heads=3, d_ff=32,
                     tokenizer_vocab_size=128, context_length=64, dtype='bfloat16',
                     dual_resolution=replace(config.dual_resolution, block_size=16, local_window=32,
                                             long_local_window=64, sparse_retrieval_layers=(1,)))
    training = DecoderLanguageModel(config, rng_seed=143)
    tokens = np.repeat(np.arange(1, 41, dtype=np.int32)[None], 2, axis=0)
    tokens[0, 23] = tokens[1, 17] = 0
    meta = build_dual_resolution_metadata(tokens, 0, 16)
    reference = asnumpy(training.forward(xp.asarray(tokens), return_cache=False,
                                        dual_resolution_metadata=meta)).astype(np.float32)
    inference = InferenceModel(config)
    inference.set_weights(training)
    state = inference.create_generation_state(2, 64, eos_token_id=0)
    active = xp.asarray(tokens)
    decoded = np.stack([asnumpy(inference.decode_one(active[:, j], state))
                        for j in range(tokens.shape[1])], axis=1).astype(np.float32)
    assert np.linalg.norm(decoded - reference) / np.linalg.norm(reference) < 3e-3
    np.testing.assert_array_equal(decoded.argmax(-1), reference.argmax(-1))
