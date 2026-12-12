"""0102D full decoder+head+optimizer smoke and gradient-recompute contracts (CPU)."""
import numpy as np
import pytest

from devtools.perf.model_b.benchmark_dual_resolution_full_model_0102d import parse_args, run
from mini_llm.config import DualResolutionConfig, ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata


def _model(checkpoint):
    config = ModelConfig(
        tokenizer_vocab_size=47, context_length=24, n_layers=2,
        d_model=32, d_ff=64, n_q_heads=4, n_kv_heads=2, d_head=8,
        n_experts=1, top_k=1, ffn_mode='dense', dtype='float64',
        dual_resolution=DualResolutionConfig(
            enabled=True, block_size=8, local_window=16,
            compression_dim=16, compression_heads=2, max_blocks=8,
            global_query_chunk=16, recompute_attention_probs=True,
        ),
    )
    return DecoderLanguageModel(config, rng_seed=101, dtype='float64')


def _training_result(checkpoint):
    model = _model(checkpoint)
    tokens = np.array([[3, 7, 2, 9, 8, 14, 16, 10, 5, 6, 12, 10, 9,
                        4, 2, 5, 10, 21, 11, 6, 14, 17, 3, 8, 21]], dtype=np.int64)
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:][:, -5:]
    metadata = build_dual_resolution_metadata(inputs, eos_token_id=46, block_size=8)
    model.zero_grad()
    hidden, cache = model.forward_body(
        inputs, activation_checkpoint=checkpoint,
        dual_resolution_metadata=metadata,
    )
    loss, loss_cache = model.chunked_lm_head_loss_forward(
        hidden, targets, chunk_tokens=3, target_slice=(19, 24),
    )
    dx = model.chunked_lm_head_backward(loss_cache)
    model.backward_body(dx, cache)
    gradients = {p.name: np.asarray(p.grad).copy() for p in model.parameters()}
    return loss, gradients


def test_full_model_checkpoint_replay_matches_no_checkpoint():
    direct_loss, direct_grad = _training_result(False)
    replay_loss, replay_grad = _training_result(True)
    assert abs(direct_loss - replay_loss) < 1e-11
    assert direct_grad.keys() == replay_grad.keys()
    for name in direct_grad:
        np.testing.assert_allclose(direct_grad[name], replay_grad[name],
                                   atol=1e-10, rtol=1e-10, err_msg=name)
    assert any('.compress.' in name and np.any(values != 0)
               for name, values in direct_grad.items())
    assert any('.global.' in name and np.any(values != 0)
               for name, values in direct_grad.items())


@pytest.mark.parametrize('threshold', ['0', '24'])
@pytest.mark.parametrize('packed', ['0', '1'])
def test_dense_cache_only_replay_preserves_all_parameter_gradients(monkeypatch, threshold, packed):
    from mini_llm.ops.experts import ExpertFFN

    monkeypatch.setenv('MINI_LLM_MOE_RECOMPUTE_GATE_UP', '1')
    monkeypatch.delenv('MINI_LLM_MOE_RECOMPUTE_GATE_UP_LAYERS', raising=False)
    monkeypatch.setenv('MINI_LLM_DENSE_GATE_UP_RECOMPUTE_THRESHOLD', threshold)
    monkeypatch.setenv('MINI_LLM_FUSED_EXPERT_GEMM', packed)
    replay_calls = []
    forward = ExpertFFN.forward

    def counted_forward(self, x, return_cache=True, **kwargs):
        if return_cache:
            replay_calls.append(self.W_gate.name)
        return forward(self, x, return_cache=return_cache, **kwargs)

    monkeypatch.setattr(ExpertFFN, 'forward', counted_forward)
    monkeypatch.setenv('MINI_LLM_DENSE_FFN_CACHE_ONLY_REPLAY', '0')
    baseline_loss, baseline_grads = _training_result(True)
    assert len(replay_calls) == 2
    replay_calls.clear()

    monkeypatch.setenv('MINI_LLM_DENSE_FFN_CACHE_ONLY_REPLAY', '1')
    loss, grads = _training_result(True)
    assert len(replay_calls) == (0 if threshold == '0' else 2)
    assert loss == baseline_loss
    assert grads.keys() == baseline_grads.keys()
    for name in grads:
        np.testing.assert_array_equal(grads[name], baseline_grads[name], err_msg=name)


def test_grouped_ffn_omits_only_padding_and_preserves_causal_gradients(monkeypatch):
    from dataclasses import replace
    from devtools.perf.model_b.benchmark_dual_resolution_full_model_0102d import build_config

    monkeypatch.setenv('MINI_LLM_DUAL_RESOLUTION_LOCAL_KERNEL', 'cupy')
    monkeypatch.setenv('MINI_LLM_DUAL_RESOLUTION_GLOBAL_KERNEL', 'cupy')
    monkeypatch.setenv('MINI_LLM_DUAL_RESOLUTION_COMPRESSION_KERNEL', 'cupy')
    monkeypatch.setenv('MINI_LLM_MOE_RECOMPUTE_GATE_UP', '0')
    args = parse_args(['--tiny', '--architecture', 'matrix-pool', '--context', '24'])
    config = replace(build_config(args, backend_name='numpy'), dtype='float64')
    rng = np.random.default_rng(10201)
    inputs = rng.integers(0, 46, size=(2, 24), dtype=np.int64)
    targets = rng.integers(0, 46, size=inputs.shape, dtype=np.int64)
    keep = np.arange(24)[None, :] < np.array([12, 21])[:, None]
    inputs[~keep] = 46
    # These masked interior tokens still contribute as causal context.
    mask = keep.astype(np.float32)
    mask[:, 5:7] = 0.0

    def execute(compact):
        model = DecoderLanguageModel(config, rng_seed=10202, dtype='float64')
        metadata = build_dual_resolution_metadata(inputs, eos_token_id=46, block_size=8)
        if compact:
            metadata['dense_ffn_active_rows'] = np.flatnonzero(keep)
        hidden, cache = model.forward_body(inputs, dual_resolution_metadata=metadata)
        loss, dx = model.chunked_lm_head_loss_and_backward(
            hidden, targets, loss_mask=mask, normalizer_count=float(mask.sum()), chunk_tokens=16,
        )
        model.backward_body(dx, cache)
        return hidden[keep], loss, {p.name: p.grad for p in model.parameters()}

    expected, loss_ref, grads_ref = execute(False)
    actual, loss, grads = execute(True)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(loss, loss_ref, rtol=1e-8, atol=1e-8)
    assert any('.global.' in name and np.any(grad != 0) for name, grad in grads.items())
    for name, grad in grads.items():
        np.testing.assert_allclose(grad, grads_ref[name], rtol=1e-6, atol=1e-9, err_msg=name)


def test_full_model_smoke_real_adamw_update_and_json_output(tmp_path):
    output = tmp_path / 'smoke.json'
    args = parse_args([
        '--tiny', '--layers', '2', '--context', '24',
        '--score-last-k', '5', '--activation-checkpoint', 'block',
        '--optimizer-step', '--output', str(output),
    ])
    report = run(args)
    assert output.exists()
    assert np.isfinite(report['loss'])
    assert report['parameters'] > 0
    assert report['gradients']['compress']['nonzero']
    assert report['gradients']['global']['nonzero']
    assert report['gradients']['ffn']['nonzero']
    assert report['optimizer_ms'] is not None
    assert any(point['stage'] == 'after_optimizer_update'
               for point in report['memory_samples'])


def test_matrix_pool_local_only_ablation_reports_disabled_global_branch():
    args = parse_args([
        '--tiny', '--architecture', 'matrix-pool', '--disable-global',
        '--layers', '2', '--context', '24', '--score-last-k', '4',
        '--activation-checkpoint', 'block',
    ])
    report = run(args)
    assert report['global_enabled'] is False
    assert not report['gradients']['compress']['nonzero']
    assert not report['gradients']['global']['nonzero']
    assert report['gradients']['ffn']['nonzero']


def test_full_twenty_layer_shape_contract_with_tiny_width():
    args = parse_args(['--tiny', '--layers', '20', '--context', '24',
                       '--score-last-k', '4', '--activation-checkpoint', 'block'])
    report = run(args)
    assert report['layers'] == 20
    assert report['gradients']['compress']['nonzero']
    assert report['gradients']['global']['nonzero']
    assert report['gradients']['ffn']['nonzero']


def test_0102p_disable_global_applies_to_tiny_and_production_config():
    from devtools.perf.model_b.benchmark_dual_resolution_full_model_0102d import build_config
    for tiny in (False, True):
        args = parse_args([
            '--architecture', 'matrix-pool', '--disable-global',
            '--context', '24' if tiny else '4096',
            *(['--tiny'] if tiny else []),
        ])
        config = build_config(args, backend_name='numpy')
        assert config.dual_resolution.compression_mode == 'matrix_pool'
        assert config.dual_resolution.global_enabled is False
    args = parse_args(['--architecture', 'matrix-pool', '--tiny', '--context', '24'])
    assert build_config(args, backend_name='numpy').dual_resolution.global_enabled


def test_sparse_model_b_benchmark_uses_registered_production_shape():
    from devtools.perf.model_b.benchmark_dual_resolution_full_model_0102d import build_config
    args = parse_args(['--architecture', 'matrix-pool-sparse', '--context', '8192',
                       '--model-context', '65536', '--optimizer-kind', 'hybrid-muon'])
    config = build_config(args, backend_name='cupy')
    from dataclasses import replace
    expected = ModelConfig.dual_resolution_matrix_pool_sparse_1024_20l()
    expected = replace(expected, dtype='bfloat16', dual_resolution=replace(
        expected.dual_resolution, compression_dim=args.compression_dim,
        compression_block_chunk=args.compression_block_chunk,
        global_query_chunk=args.query_chunk,
    ))
    assert config == expected
    assert config.estimated_parameter_count() == 348261376


def test_tiny_hybrid_optimizer_and_operation_profile():
    args = parse_args(['--tiny', '--layers', '2', '--context', '24',
                       '--score-last-k', '5', '--optimizer-step',
                       '--optimizer-kind', 'hybrid-muon', '--profile-operations'])
    report = run(args)
    assert report['optimizer_kind'] == 'hybrid-muon'
    assert report['optimizer_ms'] is not None
    assert report['operation_profile']
    assert not report['global_branch_profile']
    assert np.isfinite(report['loss'])
