"""CPU reference contracts for Model C and the Model B expansion."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream
from mini_llm.blocks.granular_moe import GranularMoE
from mini_llm.checkpoint import initialize_matching_parameters, save_checkpoint
from mini_llm.checkpoint.model_c import migrate_checkpoint, upcycle_config, upcycle_weights
from mini_llm.config import ModelConfig
from mini_llm.inference_model import InferenceModel
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model_registry import registry
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
from mini_llm.ops.dynamic_convolution import DynamicCausalConvolution
from mini_llm.optim.adamw import AdamW

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU float64 reference contracts')


def tiny(source):
    dual = replace(source.dual_resolution, block_size=4, local_window=4,
                   long_local_window=8, max_blocks=6, global_query_chunk=3,
                   global_head_dim=64, sparse_retrieval_layers=(1,))
    return replace(source, context_length=24, n_layers=2, d_model=192,
                   d_ff=16 if not source.is_model_c else 4, n_q_heads=3,
                   n_kv_heads=3, d_head=64, tokenizer_vocab_size=23, dtype='float32',
                   init_std=0.12, dual_resolution=dual, convolution_projection_dim=3,
                   convolution_window=4, moe_chunk_size=3)


def check_derivative(objective, array, grad, rng, *, rtol=2e-6, atol=2e-8):
    direction = rng.normal(size=array.shape)
    original = array.copy()
    eps = 1e-5
    array[...] = original + eps * direction
    plus = objective()
    array[...] = original - eps * direction
    minus = objective()
    array[...] = original
    np.testing.assert_allclose((plus - minus) / (2 * eps), (grad * direction).sum(),
                               atol=atol, rtol=rtol)


def test_dynamic_convolution_packed_gradients_and_decode():
    rng = np.random.default_rng(130)
    op = DynamicCausalConvolution(5, 3, 4, 0.3, RandomStream(131), 'conv', 'float64')
    x = rng.normal(size=(2, 8, 5))
    documents = np.array([[0, 0, 1, 1, 1, 1, 2, 2], [0, 0, 0, 0, 1, 1, 1, 1]])
    valid = np.arange(8)[None, :] < np.array([[7], [6]])
    out, tape = op.forward(x, documents=documents, valid=valid)
    q, k = x @ op.W_q.data, x @ op.W_k.data
    expected = np.zeros_like(out)
    for b, t in np.ndindex(x.shape[:2]):
        for j in range(1, min(t + 1, 4)):
            if valid[b, t] and valid[b, t-j] and documents[b, t] == documents[b, t-j]:
                a = np.tanh(q[b, t] @ k[b, t-j] / np.sqrt(3) + op.bias.data[j-1])
                expected[b, t] += a * x[b, t-j] / np.sqrt(3)
    np.testing.assert_allclose(out, expected, atol=1e-14)
    g = rng.normal(size=x.shape)
    dx = op.backward(g, tape)

    def objective():
        return (op.forward(x, documents=documents, valid=valid, return_cache=False) * g).sum()

    check_derivative(objective, x, dx, rng)
    for p in op.parameters():
        check_derivative(objective, p.data, p.grad, rng)
    reference = op.forward(x, return_cache=False)
    cache = None
    for t in range(x.shape[1]):
        y, cache = op.decode_one(x[:, t], cache)
        np.testing.assert_allclose(y, reference[:, t], atol=1e-14)
        assert cache[0].shape[1] <= 3


def test_moe_gradients_chunking_padding_and_ties():
    rng = np.random.default_rng(132)
    moe = GranularMoE(5, 7, 4, 2, 0.25, 0.25, RandomStream(133), 'moe', 'float64', 3)
    x = rng.normal(size=(2, 6, 5))
    valid = np.arange(6)[None, :] < np.array([[6], [4]])
    g = rng.normal(size=x.shape)
    out, tape = moe.forward(x, valid=valid)
    dx = moe.backward(g, tape)
    grads = [p.grad.copy() for p in moe.parameters()]
    assert np.all(out[~valid] == 0) and np.all(dx[~valid] == 0)

    def objective():
        return (moe.forward(x, valid=valid, return_cache=False) * g).sum()

    check_derivative(objective, x, dx, rng)
    for p in moe.parameters():
        check_derivative(objective, p.data, p.grad, rng)
        p.zero_grad()
    moe.chunk_size = 99
    moe.dispatch = 'sorted'
    y, tape = moe.forward(x, valid=valid)
    np.testing.assert_allclose(y, out, atol=1e-14)
    np.testing.assert_allclose(moe.backward(g, tape), dx, atol=1e-14)
    for p, prior in zip(moe.parameters(), grads):
        np.testing.assert_allclose(p.grad, prior, atol=1e-14)
    moe.weight.data.fill(0)
    selected, weights = moe._route(x[0])
    np.testing.assert_array_equal(selected, np.tile([0, 1], (6, 1)))
    np.testing.assert_array_equal(weights, np.full((6, 2), 0.5))


def test_scratch_count_order_backward_and_replay(monkeypatch):
    default = registry.config('model-c')
    assert default.estimated_parameter_count() == 1_651_741_996
    assert default.estimated_parameter_count() - 20 * 18 * 3 * 1024**2 == 519_279_916
    assert ModelConfig(**asdict(default)) == default
    config = tiny(default)
    model = DecoderLanguageModel(config, rng_seed=134)
    params = list(model.parameters())
    assert sum(p.size for p in params) == config.estimated_parameter_count()
    assert len({p.name for p in params}) == len(params)
    assert [b.attention.sparse_enabled for b in model.blocks] == [False, True]
    calls = []
    for i, b in enumerate(model.blocks):
        for name, op in [('conv', b.conv), ('conv_moe', b.conv_moe),
                         ('attention', b.attention), ('attn_moe', b.moe)]:
            original = op.forward

            def spy(*args, _original=original, _tag=(i, name), **kwargs):
                calls.append(_tag)
                return _original(*args, **kwargs)

            monkeypatch.setattr(op, 'forward', spy)
    tokens = np.array([[1, 2, 4, 5, 6, 7, 8, 9, 10]])
    forward = model.forward(tokens)
    assert calls == [(i, op) for i in range(2) for op in
                     ('conv', 'conv_moe', 'attention', 'attn_moe')]
    logits, tape = forward
    upstream = np.random.default_rng(135).normal(size=logits.shape).astype(logits.dtype)
    model.backward(upstream, tape)
    prior = [p.grad.copy() for p in params]
    model.zero_grad()
    replay_logits, tape = model.forward(tokens, activation_checkpoint=True)
    model.backward(upstream, tape)
    np.testing.assert_array_equal(replay_logits, logits)
    for p, g in zip(params, prior):
        np.testing.assert_allclose(p.grad, g, atol=1e-12)
    model.zero_grad()
    with monkeypatch.context() as settings:
        settings.setenv('MINI_LLM_MODEL_C_RESIDENT_TAIL_LAYERS', '2')
        settings.setenv('MINI_LLM_MODEL_C_RESIDENT_TAIL_ROWS', str(tokens.size))
        settings.setenv('MINI_LLM_MODEL_C_RESIDENT_TAIL_PAIR_ROWS', str(tokens.size))
        calls.clear()
        partial_logits, tape = model.forward(tokens, activation_checkpoint=True)
        assert len(tape['model_c_resident_tail']) == len(tape['block_checkpoints']) == 1
        model.backward(upstream, tape)
        assert calls.count((0, 'attention')) == 2 and calls.count((1, 'attention')) == 1
        np.testing.assert_array_equal(partial_logits, logits)
        for parameter, initial in zip(params, prior):
            np.testing.assert_allclose(parameter.grad, initial, atol=1e-12)
        settings.setenv('MINI_LLM_MODEL_C_RESIDENT_TAIL_ROWS', str(2 * tokens.size))
        _, packed_tape = model.forward(np.repeat(tokens, 2, axis=0), activation_checkpoint=True)
        assert 'model_c_resident_tail' not in packed_tape
        assert len(packed_tape['block_checkpoints']) == 2
    for i in range(2):
        model.zero_grad()
        logits, tape = model.forward(tokens)
        loss, loss_cache = model.compute_loss(logits, (tokens + 1) % config.vocab_size)
        model.backward(model.backward_loss(loss_cache), tape)
        assert np.isfinite(loss)
        if i == 0:
            optim = AdamW(params, lr=1e-3)
        optim.step()


def assert_fp32_decode_parity(actual, expected):
    # Batched GEMMs and single-token GEMVs accumulate in different orders.
    error = actual - expected
    assert np.max(np.abs(error)) < 2e-5
    assert np.linalg.norm(error) < 3e-6 * np.linalg.norm(expected)
    np.testing.assert_array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))


def test_weights_only_checkpoint_migration(tmp_path):
    import json

    source_config = tiny(ModelConfig.model_b())
    source = DecoderLanguageModel(source_config, rng_seed=301)
    old, new = tmp_path / 'b', tmp_path / 'c'
    save_checkpoint(old, {p.name: p.data for p in source.parameters()},
                    training_state=dict(step=8, supervised_tokens_total=43))
    (old / 'config.json').write_text(json.dumps(asdict(source_config)))
    config = migrate_checkpoint(old, new)
    assert config == ModelConfig(**json.loads((new / 'config.json').read_text()))
    assert config.model_c_inherited_supervised_tokens == 43
    assert not (new / 'optimizer_state').exists()
    target = DecoderLanguageModel(config, rng_seed=302)
    _, missing, elements = initialize_matching_parameters(new, target.parameters())
    assert not missing and elements == config.estimated_parameter_count()
    assert np.all(target.blocks[0].conv.W_q.data == 0)
    np.testing.assert_array_equal(target.blocks[0].attention.Wk.data,
                                  source.blocks[0].attention.Wk.data)
    tokens = np.arange(1, 17, dtype=np.int32)[None, :]
    np.testing.assert_allclose(target.forward(tokens, return_cache=False),
                               source.forward(tokens, return_cache=False), rtol=3e-6, atol=3e-6)
    with pytest.raises(FileExistsError):
        migrate_checkpoint(old, new)


def test_migration_and_incremental_packed_parity():
    source = tiny(ModelConfig.model_b())
    b = DecoderLanguageModel(source, rng_seed=136)
    config = upcycle_config(source)
    c = DecoderLanguageModel(config, rng_seed=137)
    upcycle_weights(source, {p.name: p.data for p in b.parameters()}, c)
    tokens = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 3, 4, 5, 6, 7]])
    meta = build_dual_resolution_metadata(tokens, eos_token_id=0, block_size=4)
    expected, _ = b.forward(tokens, dual_resolution_metadata=meta)
    expanded, _ = c.forward(tokens, dual_resolution_metadata=meta)
    # The inherited sparse forward/backward and decode paths use FP32.
    np.testing.assert_allclose(expanded, expected, rtol=3e-6, atol=3e-6)
    np.testing.assert_array_equal(expanded.argmax(axis=-1), expected.argmax(axis=-1))
    # Check scratch decode as well: identity-initialized convolution could hide cache bugs.
    scratch = DecoderLanguageModel(tiny(ModelConfig.model_c()), rng_seed=138)
    for model in (c, scratch):
        inference = InferenceModel(model.config)
        inference.set_weights(model)
        state = inference.create_generation_state(1, 24, eos_token_id=0)
        logits, _ = model.forward(tokens, dual_resolution_metadata=meta)
        decoded = np.stack([inference.decode_one(tokens[:, offset], state)
                            for offset in range(tokens.shape[1])], axis=1)
        assert_fp32_decode_parity(decoded, logits)
        state.reset()
        actual = inference.prefill(tokens[:, :7], state)
        assert_fp32_decode_parity(actual, logits[:, 6])
        actual = inference.prefill(tokens[:, 7:], state)
        assert_fp32_decode_parity(actual, logits[:, -1])
