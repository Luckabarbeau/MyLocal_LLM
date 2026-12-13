"""Post-MoE checkpoint replay must preserve the graph and exact tape values."""

from dataclasses import replace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.blocks.transformer_block import TransformerBlock
from mini_llm.config import ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata


@pytest.mark.parametrize('stride', [1, 2, 3])
def test_split_replay_parity_and_no_convolution_expert_replay(monkeypatch, stride):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        pytest.skip('requires CUDA pinned memory')
    for kernel in ('LOCAL', 'GLOBAL'):
        monkeypatch.setenv(f'MINI_LLM_DUAL_RESOLUTION_{kernel}_KERNEL', 'cupy')
    monkeypatch.setenv('MINI_LLM_BLOCK_REPLAY_OFFLOAD_THRESHOLD', '1')
    monkeypatch.setenv('MINI_LLM_BLOCK_REPLAY_OFFLOAD_KEEP_LAYERS', '2')
    monkeypatch.setenv('MINI_LLM_MODEL_C_SPLIT_REPLAY_STRIDE', str(stride))
    config = ModelConfig.model_c()
    config = replace(config, n_layers=4, d_model=192, n_q_heads=3, n_kv_heads=3,
                     d_ff=32, tokenizer_vocab_size=128, context_length=64, dtype='bfloat16',
                     dual_resolution=replace(config.dual_resolution, block_size=16, local_window=32,
                                             long_local_window=64, sparse_retrieval_layers=(1,)))
    model = DecoderLanguageModel(config, rng_seed=19)
    tokens = np.tile(np.arange(1, 33, dtype=np.int32), (2, 1))
    tokens[1, 17] = 0
    metadata = build_dual_resolution_metadata(tokens, 0, 16)
    calls = []
    for block in model.blocks:
        original = block.conv_moe.forward

        def forward(*args, _original=original, **kwargs):
            calls.append(None)
            return _original(*args, **kwargs)

        monkeypatch.setattr(block.conv_moe, 'forward', forward)

    def run(split):
        model.zero_grad()
        calls.clear()
        monkeypatch.setenv('MINI_LLM_MODEL_C_SPLIT_REPLAY_THRESHOLD', str(split))
        head, tape = model.forward_body(xp.asarray(tokens), activation_checkpoint=True,
                                        dual_resolution_metadata=metadata)
        saved = tape.get('model_c_attention_checkpoints', ())
        assert len(saved) == (config.n_layers if split else 0)
        if split:
            assert [i for i, value in enumerate(saved) if value is not None] == list(range(0, config.n_layers, stride))
            assert all(value.nbytes == tokens.size * config.d_model * 4 for value in saved if value is not None)
        loss, top = model.chunked_lm_head_loss_forward(head, xp.asarray(tokens + 1), chunk_tokens=16)
        grad = model.chunked_lm_head_backward(top)
        model.backward_body(grad, tape)
        return loss, len(calls), [asnumpy(p.grad) for p in model.parameters()]

    if stride == 2:
        original = TransformerBlock.backward

        def preserve_input(self, dy, cache, **kwargs):
            assert kwargs.pop('consume_output_gradient')
            return original(self, dy, cache, **kwargs)

        with monkeypatch.context() as settings:
            settings.setattr(TransformerBlock, 'backward', preserve_input)
            reference_loss, _, reference = run(0)
    pair_loss, pair_calls, pair = run(0)
    split_loss, split_calls, split = run(1)
    if stride == 2:
        assert pair_loss == reference_loss
        for parameter, actual, expected in zip(model.parameters(), pair, reference):
            if parameter.name == 'embedding.W':
                np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=2e-7)
            else:
                np.testing.assert_array_equal(actual, expected, err_msg=parameter.name)
    assert pair_calls == 2 * config.n_layers
    assert split_calls == 2 * config.n_layers - len(range(0, config.n_layers, stride))
    assert split_loss == pair_loss
    for parameter, actual, expected in zip(model.parameters(), split, pair):
        if parameter.name == 'embedding.W':
            # Repeated token IDs use CUDA atomics in the tied embedding gradient.
            np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=2e-7)
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=parameter.name)
