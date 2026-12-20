"""Checkpoint reproducibility and read-only component update diagnostics."""

import csv
import json
import os

import numpy as np
import pytest

import train_model
from mini_llm.checkpoint import load_checkpoint, resolve_checkpoint_path, save_checkpoint
from mini_llm.config import DualResolutionConfig, ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.train_extended import ExtendedTrainer


def _model(seed=211):
    config = ModelConfig(
        tokenizer_vocab_size=128, context_length=16, n_layers=1,
        d_model=16, d_ff=32, n_q_heads=2, n_kv_heads=1, d_head=8,
        n_experts=1, top_k=1, ffn_mode="dense", tie_embeddings=True,
        dtype="float32", dual_resolution=DualResolutionConfig(
            enabled=True, block_size=4, local_window=8,
            compression_mode="matrix_pool", summaries_per_block=2,
            global_heads=1, global_head_dim=8, max_blocks=16,
            global_query_chunk=4,
        ),
    )
    return DecoderLanguageModel(config, rng_seed=seed, dtype="float32")


def _trainer(model, shard, checkpoint, **updates):
    options = dict(
        model=model, train_shard_paths=[str(shard)], val_shard_paths=[str(shard)],
        eos_token_id=127, batch_size=1, seq_length=16, grad_accum_steps=2,
        gradient_accumulation_weighting="supervised_tokens",
        optimizer_kind="hybrid-muon", muon_matmul_precision="fp32",
        total_steps=8, warmup_steps=2, peak_lr=1.5e-4,
        grad_clip=1.0, weight_decay=0.1, val_interval=100,
        save_interval=100, val_steps=1, rng_seed=42,
        checkpoint_dir=str(checkpoint),
    )
    options.update(updates)
    return ExtendedTrainer(**options)


def _shard(path):
    np.array([
        1, 2, 3, 4, 127, 6, 7, 8, 9, 10, 127,
        15, 16, 17, 18, 19, 20, 21, 22, 127,
    ], dtype=np.uint16).tofile(path)
    return path


def test_resume_bootstrap_restores_saved_runtime_before_backend_import(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "training_state.json").write_text(json.dumps({
        "training_resume_contract": {
            "runtime_environment": {
                "MINI_LLM_BACKEND": "cupy",
                "MINI_LLM_SAVED_FAST_PATH": "1",
            },
        },
    }))
    environment = {"MINI_LLM_STALE": "1", "UNRELATED": "preserved"}
    monkeypatch.setattr(train_model.os, "environ", environment)
    monkeypatch.setattr(train_model.sys, "argv", [
        "train_model.py", "--resume-from", str(checkpoint),
        "--backend", "numpy",
    ])

    assert train_model._bootstrap_resume_environment_from_cli()
    train_model._bootstrap_backend_from_cli()

    assert environment == {
        "MINI_LLM_BACKEND": "numpy",
        "MINI_LLM_SAVED_FAST_PATH": "1",
        "UNRELATED": "preserved",
    }


def test_nonexact_resume_bootstrap_restores_saved_runtime(tmp_path, monkeypatch):
    """A scientific hyperparameter fork still inherits the saved runtime.

    Discarding stale host ``MINI_LLM_*`` keys and restoring the checkpoint's is
    what keeps a ``--peak-lr`` fork on the checkpoint's execution backend instead
    of falling back to the ``numpy`` module default.
    """
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "training_state.json").write_text(json.dumps({
        "training_resume_contract": {
            "runtime_environment": {
                "MINI_LLM_BACKEND": "cupy",
                "MINI_LLM_SAVED_FAST_PATH": "1",
            },
        },
    }))
    environment = {"MINI_LLM_EXPLICIT": "1"}
    monkeypatch.setattr(train_model.os, "environ", environment)
    monkeypatch.setattr(train_model.sys, "argv", [
        "train_model.py", "--resume-from", str(checkpoint),
        "--allow-nonexact-resume",
    ])

    assert train_model._bootstrap_resume_environment_from_cli()
    assert environment == {"MINI_LLM_BACKEND": "cupy", "MINI_LLM_SAVED_FAST_PATH": "1"}

    # An explicit CLI backend is applied after the restore, so it still wins.
    monkeypatch.setattr(train_model.sys, "argv", [
        "train_model.py", "--resume-from", str(checkpoint),
        "--allow-nonexact-resume", "--backend", "numpy",
    ])
    train_model._bootstrap_backend_from_cli()
    assert environment["MINI_LLM_BACKEND"] == "numpy"



def test_optimizer_offload_cli_override_beats_checkpoint_environment(tmp_path, monkeypatch):
    """--optimizer-offload none must win over the runtime environment restored
    from a checkpoint, so the rest of the previous config is kept intact."""
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "training_state.json").write_text(json.dumps({
        "training_resume_contract": {
            "runtime_environment": {
                "MINI_LLM_OPTIMIZER_OFFLOAD": "full",
                "MINI_LLM_OPTIMIZER_OFFLOAD_CHUNK_MB": "16",
                "MINI_LLM_SAVED_FAST_PATH": "1",
            },
        },
    }))
    environment = {"MINI_LLM_OPTIMIZER_OFFLOAD": "moments"}
    monkeypatch.setattr(train_model.os, "environ", environment)
    monkeypatch.setattr(train_model.sys, "argv", [
        "train_model.py", "--resume-from", str(checkpoint),
        "--optimizer-offload", "none",
    ])

    assert train_model._bootstrap_resume_environment_from_cli()
    train_model._bootstrap_optimizer_offload_from_cli()

    assert environment["MINI_LLM_OPTIMIZER_OFFLOAD"] == "none"
    assert environment["MINI_LLM_OPTIMIZER_OFFLOAD_CHUNK_MB"] == "16"
    assert environment["MINI_LLM_SAVED_FAST_PATH"] == "1"


def test_optimizer_offload_placement_drift_is_recorded_not_rejected(tmp_path, monkeypatch, capsys):
    """Optimizer state placement may change at an otherwise exact resume."""
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET", "fine")
    shard = _shard(tmp_path / "train.bin")
    monkeypatch.delenv("MINI_LLM_OPTIMIZER_OFFLOAD", raising=False)
    original = _trainer(_model(), shard, tmp_path / "placement")
    original.save()
    _, _, state = load_checkpoint(tmp_path / "placement", skip_optimizer=True)

    monkeypatch.setenv("MINI_LLM_OPTIMIZER_OFFLOAD", "none")
    changed = _trainer(_model(), shard, tmp_path / "placement-none")
    mismatches = changed.validate_training_resume_contract(state)
    fields = {row["field"] for row in mismatches}
    assert fields == {"runtime_environment.MINI_LLM_OPTIMIZER_OFFLOAD"}
    assert "intentional non-exact" in capsys.readouterr().out


def test_public_checkpoint_resolution_recovers_previous(tmp_path):
    checkpoint = tmp_path / "model"
    save_checkpoint(checkpoint, {"w": np.array([3], dtype=np.float32)})
    previous = tmp_path / "model.previous"
    os.replace(checkpoint, previous)
    assert resolve_checkpoint_path(checkpoint) == previous
    loaded, _, _ = load_checkpoint(checkpoint, skip_optimizer=True)
    np.testing.assert_array_equal(loaded["w"], [3])


def test_step_coherence_preserves_historical_offset_and_rejects_missing_state(capsys):
    assert train_model.validate_checkpoint_step_coherence(
        {"step": 17}, {"step": 17},
    ) == 17
    assert train_model.validate_checkpoint_step_coherence(
        {"step": 17}, {"step": 67},
    ) == 17
    assert "preserving checkpoint trainer/optimizer step offset" in capsys.readouterr().out
    with pytest.raises(ValueError, match="missing"):
        train_model.validate_checkpoint_step_coherence({"step": 17}, {})


def test_versioned_resume_contract_persists_and_warns_drift(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET", "fine")
    shard = _shard(tmp_path / "train.bin")
    checkpoint = tmp_path / "checkpoint"
    original = _trainer(_model(), shard, checkpoint)
    original.save()
    _, _, state = load_checkpoint(checkpoint, skip_optimizer=True)
    assert state is not None
    contract = state["training_resume_contract"]
    assert contract["grad_accum_steps"] == 2
    assert contract["scheduler"]["peak_lr"] == 1.5e-4
    assert contract["scheduler"]["warmup_steps"] == 2
    assert contract["scheduler"]["total_steps"] == 8
    assert contract["scheduler"]["min_lr"] == pytest.approx(1.5e-5)
    assert contract["optimizer_kind"] == "hybrid-muon"
    assert contract["runtime_environment"][
        "MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET"
    ] == "fine"

    exact = _trainer(_model(), shard, tmp_path / "exact")
    assert exact.validate_training_resume_contract(state) == []

    changed = _trainer(
        _model(), shard, tmp_path / "changed",
        grad_accum_steps=4, weight_decay=0.2,
    )
    mismatches = changed.validate_training_resume_contract(state)
    fields = {row["field"] for row in mismatches}
    assert {"grad_accum_steps", "weight_decay"} <= fields
    output = capsys.readouterr().out
    assert "intentional non-exact" in output
    assert "scientific/runtime field(s) changed" in output
    # The flag stays accepted for older launch commands and changes no behaviour.
    assert changed.validate_training_resume_contract(
        state, allow_changes=True,
    ) == mismatches

    legacy = dict(state)
    legacy.pop("training_resume_contract")
    assert exact.validate_training_resume_contract(legacy) == []
    assert "legacy checkpoint" in capsys.readouterr().out


def test_component_monitor_is_bitwise_observational(tmp_path, monkeypatch):
    monkeypatch.setenv("MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET", "fine")
    shard = _shard(tmp_path / "train.bin")
    baseline = _trainer(_model(), shard, tmp_path / "baseline")
    output = tmp_path / "component_updates.csv"
    observed = _trainer(
        _model(), shard, tmp_path / "observed",
        component_update_monitor=True,
        component_update_interval=1,
        component_update_output=str(output),
        component_update_sample_elements=64,
    )

    baseline_result = baseline.train_step()
    observed_result = observed.train_step()
    np.testing.assert_array_equal(baseline_result, observed_result)
    for left, right in zip(baseline.model.parameters(), observed.model.parameters()):
        assert left.name == right.name
        left_data = left.data.get() if hasattr(left.data, "get") else left.data
        right_data = right.data.get() if hasattr(right.data, "get") else right.data
        np.testing.assert_array_equal(left_data, right_data)
    for group in ("master_weights", "m", "v", "muon_m"):
        left = baseline.optimizer.checkpoint_state()[group]
        right = observed.optimizer.checkpoint_state()[group]
        assert set(left) == set(right)
        for name in left:
            np.testing.assert_array_equal(left[name], right[name])

    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    components = {row["component"] for row in rows}
    assert {
        "tied_embedding_unembedding", "block_norm", "local_attention_qkv",
        "local_attention_output", "matrix_pool_score",
        "matrix_pool_position_bias", "compressed_global_attention",
        "ffn_gate_up", "ffn_down", "final_norm",
    } <= components
    assert {row["optimizer"] for row in rows} == {"adamw", "muon"}
    assert all(float(row["sample_count"]) > 0 for row in rows)
    assert any(float(row["update_rms"]) > 0 for row in rows)


def _resolve_options(argv, state):
    return train_model.resolve_training_options(
        train_model.parse_args(argv, capture_explicit=True), state,
    )


@pytest.mark.parametrize("switch,saved,expected", [("", "0", "1"), ("no-", "1", "0")])
def test_model_d_peer_weight_transport_cli_overrides_resume(monkeypatch, switch, saved, expected):
    monkeypatch.setattr(os, "environ", {})
    key = "MINI_LLM_MODEL_D_COMPACT_PEER_WEIGHTS"
    state = {"training_resume_contract": {"runtime_environment": {key: saved}}}
    args, sources, _ = _resolve_options([f"--{switch}model-d-compact-peer-weights"], state)
    config = train_model.model_config_from_name("model-d")
    _, runtime_sources, _ = train_model.resolve_training_runtime(args, sources, state, config, 4096, "cupy")
    assert os.environ[key] == expected
    assert runtime_sources[key] == "explicit argument"


def test_benchmark_root_resume_is_scoped_to_selected_suite():
    saved = {'training_options': {'benchmark_suite': 'suite.json', 'benchmark_output_root': 'old'}}
    args, _, _ = _resolve_options(['--benchmark-output-root', 'fresh'], saved)
    assert (args.benchmark_suite, args.benchmark_output_root) == ('suite.json', 'fresh')
    args, _, _ = _resolve_options([], saved)
    assert args.benchmark_output_root == 'old'
    args, _, _ = _resolve_options(['--benchmark-suite', 'other.json'], saved)
    assert args.benchmark_output_root is None


def test_model_d_training_tape_overrides_resume(monkeypatch):
    monkeypatch.setattr(os, 'environ', {})
    expected = {'MINI_LLM_MODEL_D_RETAIN_CONV_ROWS': '4096',
                'MINI_LLM_MODEL_D_FUSE_NORM_BACKWARD': '1',
                'MINI_LLM_MODEL_D_CONSUME_FFN_CACHE': '1'}
    state = {'training_resume_contract': {'runtime_environment': dict.fromkeys(expected, '0')}}
    args, sources, _ = _resolve_options(['--model-d-retain-conv-rows', '4096',
                                         '--model-d-fuse-norm-backward', '--model-d-consume-ffn-cache'], state)
    cfg = train_model.model_config_from_name('model-d')
    train_model.resolve_training_runtime(args, sources, state, cfg, 4096, 'cupy')
    assert {key: os.environ[key] for key in expected} == expected


@pytest.mark.parametrize('argv,saved,expected', [
    ([], None, None),
    (['--model-d-retain-replayed-conv', '--model-d-split-replay-mib', '1024'], ('0', '0'), ('1', '1024')),
    ([], ('1', '1024'), ('1', '1024')),
    (['--no-model-d-retain-replayed-conv', '--model-d-split-replay-mib', '0'], ('1', '1024'), ('0', '0')),
])
def test_model_d_replay_resume(monkeypatch, argv, saved, expected):
    monkeypatch.setattr(os, 'environ', {})
    keys = ('MINI_LLM_MODEL_D_RETAIN_REPLAYED_CONV', 'MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB')
    state = {'training_resume_contract': {'runtime_environment': dict(zip(keys, saved or ()))}}
    args, sources, _ = _resolve_options(['--resume-from', 'checkpoint', '--auto-context-runtime', *argv], state)
    cfg = train_model.model_config_from_name('model-d')
    _, origins, _ = train_model.resolve_training_runtime(args, sources, state, cfg, 65536, 'cupy')
    assert tuple(os.environ.get(key) for key in keys) == (expected or (None, None))
    if expected:
        assert all(origins[key] == ('explicit argument' if argv else 'checkpoint') for key in keys)


@pytest.mark.parametrize('override,expected', [(None, '2048'), ('4096', '4096'), ('0', '0')])
def test_model_d_offloaded_replay_resume(monkeypatch, override, expected):
    monkeypatch.setattr(os, 'environ', {})
    base = 'MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB'
    offload = 'MINI_LLM_MODEL_D_OFFLOADED_SPLIT_REPLAY_MIB'
    state = {'training_resume_contract': {'runtime_environment': {base: '1024', offload: '2048'}}}
    argv = ['--resume-from', 'checkpoint', '--auto-context-runtime']
    if override is not None:
        argv.extend(['--model-d-offloaded-split-replay-mib', override])
    args, sources, _ = _resolve_options(argv, state)
    cfg = train_model.model_config_from_name('model-d')
    _, origins, _ = train_model.resolve_training_runtime(args, sources, state, cfg, 65536, 'cupy')
    assert (os.environ[base], os.environ[offload]) == ('1024', expected)
    assert origins[offload] == ('checkpoint' if override is None else 'explicit argument')


@pytest.mark.parametrize('flag', ['--model-d-split-replay-mib', '--model-d-offloaded-split-replay-mib',
                                  '--model-d-resident-ffn-mib'])
@pytest.mark.parametrize('model,budget,error', [('model-d', '-1', 'nonnegative'), ('model-b', '1024', 'requires Model D')])
def test_model_d_split_replay_budget_validation(monkeypatch, flag, model, budget, error):
    monkeypatch.setattr(os, 'environ', {})
    args, sources, _ = _resolve_options([flag, budget], {})
    cfg = train_model.model_config_from_name(model)
    with pytest.raises(ValueError, match=error):
        train_model.resolve_training_runtime(args, sources, {}, cfg, 65536, 'cupy')


def test_model_d_fresh_speed_defaults_and_checkpoint_overrides(monkeypatch):
    cfg = train_model.model_config_from_name('model-d')
    base = ['--runtime-profile', 'consumer-gpu', '--precision', 'bf16-mixed']
    def resolve(argv, saved=None):
        monkeypatch.setattr(os, 'environ', {})
        state = {} if saved is None else {'training_resume_contract': {'runtime_environment': saved}}
        args, sources, _ = _resolve_options(base + argv, state)
        train_model.resolve_training_runtime(args, sources, state, cfg, 65536, 'cupy')
        return dict(os.environ)

    fresh = resolve([])
    direct = 'MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD'
    fused = 'MINI_LLM_MODEL_D_FUSED_GATE_UP_NO_TAPE'
    resident = 'MINI_LLM_MODEL_D_RESIDENT_FFN_MIB'
    assert fresh[direct] == fresh[fused] == fresh['MINI_LLM_MODEL_D_PIPELINE_ADAMW'] == '1'
    assert fresh['MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET'] == 'fine'
    assert resident not in fresh and 'MINI_LLM_MODEL_D_OFFLOADED_SPLIT_REPLAY_MIB' not in fresh
    resume = ['--resume-from', 'checkpoint']
    saved = {direct: '0', resident: '3072'}
    inherited = resolve(resume, saved)
    assert inherited[direct] == '0' and inherited[resident] == '3072' and fused not in inherited
    changed = resolve(resume + ['--model-d-direct-ffn-wgrad', '--no-model-d-fused-gate-up-no-tape',
                                '--model-d-resident-ffn-mib', '1024'], fresh)
    assert changed[direct] == '1' and changed[fused] == '0' and changed[resident] == '1024'


_MODEL_D_BACKWARD_KEYS = (
    'MINI_LLM_MODEL_D_SHORT_NORM_TILES', 'MINI_LLM_MODEL_D_TILED_CONV_BIAS',
    'MINI_LLM_MODEL_D_TUNED_FFN_BACKWARD', 'MINI_LLM_MODEL_D_CONTIGUOUS_HEAD_WGRAD',
    'MINI_LLM_MODEL_D_FUSED_GATE_UP', 'MINI_LLM_MODEL_D_FUSED_DOWN_SWIGLU',
    'MINI_LLM_MODEL_D_FUSED_TEMPORAL_GRAD', 'MINI_LLM_MODEL_D_WIDE_DOWN_BACKWARD',
    'MINI_LLM_MODEL_D_SHALLOW_LOCAL_DQ', 'MINI_LLM_MODEL_D_COMPACT_QKV_DX',
    'MINI_LLM_MODEL_D_DIRECT_CONV_DX',
)


@pytest.mark.parametrize('profile', ['auto', 'consumer-gpu', 'gpu-fast'])
@pytest.mark.parametrize('saved', [None, {}, {'MINI_LLM_MODEL_D_FUSED_GATE_UP': '0'},
                                   dict.fromkeys(_MODEL_D_BACKWARD_KEYS, '0')])
def test_model_d_backward_defaults_and_resume(monkeypatch, profile, saved):
    from types import SimpleNamespace
    from mini_llm import backend

    monkeypatch.setattr(backend, 'xp', SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=False))))
    monkeypatch.setattr(os, 'environ', {})
    state = {} if saved is None else {'training_resume_contract': {'runtime_environment': saved}}
    args, sources, _ = _resolve_options(['--runtime-profile', profile, '--precision', 'bf16-mixed'], state)
    cfg = train_model.model_config_from_name('model-d')
    _, origins, _ = train_model.resolve_training_runtime(args, sources, state, cfg, 4096, 'cupy')
    for key in _MODEL_D_BACKWARD_KEYS:
        assert os.environ[key] == (saved or {}).get(key, '1')
        assert origins[key] == ('checkpoint' if key in (saved or {}) else 'profile')
    assert 'MINI_LLM_MODEL_D_DIRECT_HEAD_WGRAD' not in os.environ
    assert 'MINI_LLM_MODEL_D_SPLIT_QKV_WGRAD' not in os.environ
    assert 'MINI_LLM_MODEL_D_FUSED_FFN_TAIL' not in os.environ


@pytest.mark.parametrize('model,profile,backend_name,training,precision,hip', [
    ('model-b', 'consumer-gpu', 'cupy', True, 'bf16-mixed', False),
    ('model-c', 'consumer-gpu', 'cupy', True, 'bf16-mixed', False),
    ('model-d', 'reference', 'cupy', True, 'bf16-mixed', False),
    ('model-d', 'consumer-gpu', 'numpy', True, 'bf16-mixed', False),
    ('model-d', 'consumer-gpu', 'cupy', False, 'bf16-mixed', False),
    ('model-d', 'consumer-gpu', 'cupy', True, 'float32', False),
    ('model-d', 'consumer-gpu', 'cupy', True, 'bf16-mixed', True),
])
def test_model_d_backward_defaults_are_scoped(monkeypatch, model, profile, backend_name, training, precision, hip):
    from types import SimpleNamespace
    from mini_llm import backend
    from mini_llm.runtime_defaults import apply_runtime_defaults

    monkeypatch.setattr(backend, 'xp', SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=hip))))
    monkeypatch.setattr(os, 'environ', {})
    apply_runtime_defaults(profile, backend_name=backend_name, config=train_model.model_config_from_name(model),
                           training=training, precision=precision)
    assert not set(_MODEL_D_BACKWARD_KEYS).intersection(os.environ)
    assert 'MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD' not in os.environ
    assert 'MINI_LLM_MODEL_D_FUSED_GATE_UP_NO_TAPE' not in os.environ


@pytest.mark.parametrize('enable', [False, True])
def test_model_d_trials_override_saved_runtime(monkeypatch, enable):
    monkeypatch.setattr(os, 'environ', {})
    flags = ['pipeline-adamw', 'direct-head-wgrad', 'fused-peer-reduce', 'cost-aware-grouping',
             'group-sparse-heads', 'group-local-heads', 'local-tile-max', 'split-qkv-wgrad',
             'short-norm-tiles', 'tiled-conv-bias', 'tuned-ffn-backward', 'contiguous-head-wgrad',
             'fused-gate-up', 'fused-gate-up-no-tape', 'fused-down-swiglu', 'fused-temporal-grad', 'fused-ffn-tail',
             'wide-down-backward', 'direct-conv-dx', 'compact-qkv-dx', 'shallow-local-dq']
    keys = ['MINI_LLM_MODEL_D_' + flag.upper().replace('-', '_') for flag in flags]
    saved = dict.fromkeys(keys, str(int(not enable)))
    state = {'training_resume_contract': {'runtime_environment': saved}}
    prefix = '--model-d-' if enable else '--no-model-d-'
    args, sources, _ = _resolve_options([prefix + flag for flag in flags], state)
    cfg = train_model.model_config_from_name('model-d')
    train_model.resolve_training_runtime(args, sources, state, cfg, 4096, 'cupy')
    assert all(os.environ[key] == str(int(enable)) for key in keys)


def test_model_d_pipeline_not_enabled_for_model_b(monkeypatch):
    key = 'MINI_LLM_MODEL_D_PIPELINE_ADAMW'
    monkeypatch.setattr(os, 'environ', {key: '1'})
    cfg = train_model.model_config_from_name('model-b')
    args, sources, _ = _resolve_options([], {})
    train_model.resolve_training_runtime(args, sources, {}, cfg, 4096, 'cupy')
    assert key not in os.environ
    args, sources, _ = _resolve_options(['--model-d-pipeline-adamw'], {})
    with pytest.raises(ValueError, match='requires Model D'):
        train_model.resolve_training_runtime(args, sources, {}, cfg, 4096, 'cupy')


def test_native_cosine_floor_and_resume(tmp_path):
    shard = tmp_path / "train.bin"
    np.arange(128, dtype=np.uint16).tofile(shard)
    args, _, _ = _resolve_options(
        ["--min-lr-ratio", "0.03", "--peak-lr", "0.001", "--warmup-steps", "2000",
         "--total-steps", "100000"], {},
    )
    trainer = _trainer(_model(), shard, tmp_path / "ckpt", peak_lr=args.peak_lr,
                       warmup_steps=args.warmup_steps, total_steps=args.total_steps,
                       min_lr_ratio=args.min_lr_ratio)
    assert [trainer.scheduler(step) for step in (0, 1999, 99999)] == pytest.approx(
        [5e-7, 1e-3, 3e-5]
    )
    state = {"training_resume_contract": trainer.training_resume_contract()}
    for options in ({}, {"min_lr_ratio": args.min_lr_ratio}):
        resumed, _, _ = _resolve_options([], {**state, "training_options": options})
        assert resumed.min_lr_ratio == pytest.approx(0.03)
    assert _resolve_options([], {})[0].min_lr_ratio == 0.1
    legacy = _trainer(_model(), shard, tmp_path / "legacy")
    assert legacy.scheduler.min_lr == legacy.scheduler.peak_lr * 0.1


def test_context_runtime_round_trip(monkeypatch):
    # Exercise CuPy policy without allocating GPU model parameters.
    monkeypatch.setattr(os, "environ", {})
    config = train_model.model_config_from_name("dual-resolution-matrix-pool-sparse-1024-20l")
    state = {}
    for context, options, activation, chunk in (
        (8192, ["--auto-context-runtime", "--precision", "bf16-mixed"], "none", "8192"),
        (65536, [], "block", "1024"),
        (8192, [], "none", "8192"),
        (65536, ["--activation-checkpoint", "none", "--lm-head-chunk=2048",
                 "--no-moe-recompute-gate-up"], "none", "2048"),
    ):
        args, sources, _ = _resolve_options(["--context-length", str(context), *options], state)
        _, provenance, _ = train_model.resolve_training_runtime(
            args, sources, state, config, args.context_length, "cupy",
        )
        assert os.environ["MINI_LLM_ACTIVATION_CHECKPOINT"] == activation
        assert os.environ["MINI_LLM_GPU_MEMORY_TRIM_TRAIN_INTERVAL"] == ("1" if context > 8192 else "0")
        assert os.environ["MINI_LLM_GPU_MEMORY_TRIM_BEFORE_LONG_BATCH"] == ("1" if context > 8192 else "0")
        assert os.environ["MINI_LLM_LM_HEAD_CHUNK_TOKENS"] == chunk
        assert os.environ["MINI_LLM_LM_HEAD_CACHE_LOGITS"] == ("1" if context == 8192 else "0")
        assert os.environ["MINI_LLM_MOE_RECOMPUTE_GATE_UP"] == (
            "1" if context > 8192 and activation == "block" else "0"
        )
        assert provenance["MINI_LLM_ACTIVATION_CHECKPOINT"] == (
            "explicit argument" if "--activation-checkpoint" in options else
            "automatic context configuration"
        )
        state = {
            "training_options": {"auto_context_runtime": args.auto_context_runtime,
                                 "precision": args.precision},
            "training_resume_contract": {"seq_length": context, "runtime_environment": dict(os.environ)},
        }
    fresh, sources, _ = _resolve_options(["--auto-context-runtime", "--precision=bf16-mixed"], {})
    train_model.resolve_training_runtime(fresh, sources, {}, config, 65536, "cupy")
    assert os.environ["MINI_LLM_ACTIVATION_CHECKPOINT"] == "block"


@pytest.mark.parametrize("context,override,threshold,expected", [
    (8192, [], 0, (False, False, False, False)),
    (65536, [], 8192, (False, False, True, True)),
    (65536, ["--dual-resolution-checkpoint-threshold=0"], 0, (True, True, True, True)),
    (65536, ["--activation-checkpoint=none"], 8192, (False, False, False, False)),
])
def test_auto_context_replay_uses_actual_microbatch_length(monkeypatch, context, override,
                                                          threshold, expected):
    from types import SimpleNamespace

    monkeypatch.setattr(os, "environ", {})
    config = train_model.model_config_from_name("dual-resolution-matrix-pool-sparse-1024-20l")
    state = {"training_resume_contract": {"runtime_environment": {
        "MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD": "0",
    }}}
    args, sources, _ = _resolve_options([
        "--auto-context-runtime", "--precision=bf16-mixed", f"--context-length={context}",
        *override,
    ], state)
    train_model.resolve_training_runtime(args, sources, state, config, context, "cupy")
    trainer = ExtendedTrainer.__new__(ExtendedTrainer)
    trainer.activation_checkpoint = os.environ["MINI_LLM_ACTIVATION_CHECKPOINT"]
    trainer.dual_resolution_checkpoint_threshold = int(
        os.environ["MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD"]
    )
    trainer.dual_resolution_config = config.dual_resolution
    assert trainer.dual_resolution_checkpoint_threshold == threshold
    assert tuple(trainer._use_block_activation_checkpoint(SimpleNamespace(shape=(1, length)))
                 for length in (704, 8192, 8193, 65536)) == expected


def test_auto_context_short_fast_paths_and_explicit_overrides(monkeypatch):
    from types import SimpleNamespace
    from mini_llm.runtime_defaults import SHORT_BATCH_OVERRIDES

    monkeypatch.setattr(os, "environ", {})
    config = train_model.model_config_from_name("dual-resolution-matrix-pool-sparse-1024-20l")
    cli = ["--auto-context-runtime", "--precision=bf16-mixed", "--context-length=65536"]
    for overrides, value in (([], "8192"), (["--lm-head-chunk=1024",
        "--no-lm-head-cache-logits", "--moe-recompute-gate-up"], "0")):
        args, sources, _ = _resolve_options([*cli, *overrides], {})
        train_model.resolve_training_runtime(args, sources, {}, config, 65536, "cupy")
        assert all(os.environ[env] == value for env in SHORT_BATCH_OVERRIDES.values())
        trainer = ExtendedTrainer.__new__(ExtendedTrainer)
        trainer.lm_head_chunk_tokens = 1024
        trainer.short_batch_lm_head_chunk_tokens = int(os.environ[SHORT_BATCH_OVERRIDES["lm_head_chunk"]])
        assert trainer._training_lm_head_chunk(SimpleNamespace(shape=(2, 4096))) == (8192 if not overrides else 1024)
        assert trainer._training_lm_head_chunk(SimpleNamespace(shape=(2, 4097))) == 1024


@pytest.mark.parametrize("override,expected", [([], "0"), (["--packed-backward-chunk-tokens=8192"], "8192")])
def test_packed_backward_chunk_cli_overrides_checkpoint_runtime(monkeypatch, override, expected):
    monkeypatch.setattr(os, "environ", {})
    state = {"training_resume_contract": {"runtime_environment": {
        "MINI_LLM_DUAL_RESOLUTION_PACKED_BACKWARD_CHUNK_TOKENS": "0",
    }}}
    args, sources, _ = _resolve_options(override, state)
    config = train_model.model_config_from_name("dual-resolution-matrix-pool-sparse-1024-20l")
    _, provenance, _ = train_model.resolve_training_runtime(args, sources, state, config, 65536, "numpy")
    key = "MINI_LLM_DUAL_RESOLUTION_PACKED_BACKWARD_CHUNK_TOKENS"
    assert os.environ[key] == expected
    assert provenance[key] == ("explicit argument" if override else "checkpoint")


@pytest.mark.parametrize("flag,key", [
    ("streamed-lm-head-training", "MINI_LLM_STREAMED_LM_HEAD_TRAINING"),
    ("dense-ffn-cache-only-replay", "MINI_LLM_DENSE_FFN_CACHE_ONLY_REPLAY"),
    ("compact-grouped-ffn-padding", "MINI_LLM_COMPACT_GROUPED_FFN_PADDING"),
])
@pytest.mark.parametrize("prefix,saved,expected", [("", "0", "1"), ("no-", "1", "0"), (None, "1", "1")])
def test_training_fast_path_cli_overrides_checkpoint_runtime(monkeypatch, flag, key, prefix, saved, expected):
    monkeypatch.setattr(os, "environ", {})
    state = {"training_resume_contract": {"runtime_environment": {key: saved}}}
    cli = ["--auto-context-runtime", "--precision=bf16-mixed", "--context-length=65536"]
    if prefix is not None:
        cli.append(f"--{prefix}{flag}")
    args, sources, _ = _resolve_options(cli, state)
    config = train_model.model_config_from_name("dual-resolution-matrix-pool-sparse-1024-20l")
    _, provenance, _ = train_model.resolve_training_runtime(args, sources, state, config, 65536, "cupy")
    assert os.environ[key] == expected
    assert provenance[key] == ("checkpoint" if prefix is None else "explicit argument")


@pytest.mark.parametrize("interval", [0, 5])
def test_explicit_pool_trim_overrides_auto_and_checkpoint(monkeypatch, interval):
    monkeypatch.setattr(os, "environ", {})
    state = {"training_resume_contract": {"runtime_environment": {
        "MINI_LLM_GPU_MEMORY_TRIM_TRAIN_INTERVAL": "0",
        "MINI_LLM_GPU_MEMORY_AUDIT": "0",
    }}}
    args, sources, _ = _resolve_options([
        "--auto-context-runtime", "--precision=bf16-mixed", "--context-length=65536",
        f"--gpu-memory-trim-train-interval={interval}", "--gpu-memory-audit",
                "--no-gpu-memory-trim-before-long-batch",
    ], state)
    config = train_model.model_config_from_name("dual-resolution-matrix-pool-sparse-1024-20l")
    _, provenance, _ = train_model.resolve_training_runtime(args, sources, state, config, 65536, "cupy")
    assert os.environ["MINI_LLM_GPU_MEMORY_TRIM_TRAIN_INTERVAL"] == str(interval)
    assert os.environ["MINI_LLM_GPU_MEMORY_AUDIT"] == "1"
    assert os.environ["MINI_LLM_GPU_MEMORY_TRIM_BEFORE_LONG_BATCH"] == "0"
    assert provenance["MINI_LLM_GPU_MEMORY_TRIM_TRAIN_INTERVAL"] == "explicit argument"


def test_failure_capture_cli_wins_over_checkpoint_and_is_independent_of_gpu_log(monkeypatch):
    monkeypatch.setattr(os, "environ", {"NATIVE_GPU_LOG": "0"})
    state = {"training_resume_contract": {"runtime_environment": {
        "MINI_LLM_FAILURE_CAPTURE_DIR": "previous-captures",
        "MINI_LLM_FAILURE_CAPTURE_MAX_MIB": "16",
    }}}
    args, sources, _ = _resolve_options([
        "--failure-capture-dir=next-captures", "--failure-capture-max-mib=32",
        "--failure-capture-max-batches=8",
    ], state)
    config = train_model.model_config_from_name("micro")
    _, provenance, _ = train_model.resolve_training_runtime(args, sources, state, config, 32, "numpy")
    assert os.environ["NATIVE_GPU_LOG"] == "0"
    for key, expected in (("DIR", "next-captures"), ("MAX_MIB", "32"), ("MAX_BATCHES", "8")):
        name = "MINI_LLM_FAILURE_CAPTURE_" + key
        assert os.environ[name] == expected
        assert provenance[name] == "explicit argument"


def test_legacy_configuration_inheritance_and_explicit_default():
    state = {"training_resume_contract": {
        "seq_length": 8192, "batch_size": 1, "grad_accum_steps": 512,
        "weight_decay": 0.2, "model_dtype": "bfloat16",
        "scheduler": {"total_steps": 100_000, "warmup_steps": 750, "peak_lr": 1.5e-4},
    }}
    args, sources, _ = _resolve_options([], state)
    assert (args.context_length, args.batch_size, args.grad_accum_steps) == (8192, 1, 512)
    assert (args.total_steps, args.warmup_steps, args.peak_lr) == (100_000, 750, 1.5e-4)
    assert args.precision == "bf16-mixed"
    assert sources["peak_lr"] == "checkpoint"
    args, sources, _ = _resolve_options([
        "--grad-accum-steps=1", "--peak-lr", "0.0003", "--warmup-steps=1000",
    ], state)
    assert (args.grad_accum_steps, args.peak_lr, args.warmup_steps) == (1, 3e-4, 1000)
    assert sources["peak_lr"] == "explicit argument"
    assert args.weight_decay == 0.2


def test_cli_restart_restores_state_before_training(tmp_path, monkeypatch, capsys):
    from mini_llm.tokenizer.tokenizer import SimpleBPETokenizer

    monkeypatch.setattr(os, "environ", {})
    tokenizer = SimpleBPETokenizer()
    tokenizer.train(["abcd " * 50], vocab_size=16)
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    ids = np.asarray(([3, 4, 5, 6] * 8 + [tokenizer.token_to_id[tokenizer.eos_token]]) * 4,
                     dtype=np.uint16)
    for split in ("train", "val"):
        ids.tofile(tmp_path / f"{split}_shard_000.bin")
    monkeypatch.setattr(train_model, "model_config_from_name", lambda _: _model().config)
    checkpoint = tmp_path / "checkpoint"
    monkeypatch.setattr(train_model.sys, "argv", [
        "train_model.py", "--precision=float32", "--optimizer=hybrid-muon",
        "--muon-matmul-precision=fp32", "--shard-dir", str(tmp_path),
        "--context-length=16", "--batch-size=1", "--grad-accum-steps=2",
        "--warmup-steps=2", "--total-steps=8", "--peak-lr=0.00015",
        "--weight-decay=0.2", "--val-steps=1", "--max-run-steps=1",
        "--checkpoint-dir", str(checkpoint),
    ])
    train_model.main()
    weights, optimizer, state = load_checkpoint(checkpoint)
    assert state["step"] == 1
    assert "max_run_steps" not in state["training_options"]
    capsys.readouterr()

    captured = []

    def capture(trainer, **kwargs):
        captured.append(trainer)
        return [0.0]

    monkeypatch.setattr(ExtendedTrainer, "train", capture)
    for overrides in ([], ["--context-length=24", "--grad-accum-steps=1", "--peak-lr=0.0003"]):
        monkeypatch.setattr(train_model.sys, "argv", [
            "train_model.py", "--resume-from", str(checkpoint), *overrides,
        ])
        train_model.main()
        trainer = captured[-1]
        assert (trainer.seq_length, trainer.grad_accum_steps) == ((24, 1) if overrides else (16, 2))
        assert trainer.step == state["step"]
        assert trainer.tokens_processed == state["tokens_processed"]
        assert trainer.supervised_tokens_total == state["supervised_tokens_total"]
        assert trainer.optimizer.step_index == optimizer["step"]
        assert trainer.optimizer.weight_decay == 0.2
        assert trainer.scheduler.warmup_steps == 2
        assert trainer.scheduler.total_steps == 8
        assert trainer.scheduler(trainer.step) == (3e-4 if overrides else 1.5e-4)
        assert trainer.train_rng.bit_generator.state == state["train_rng_state"]
        assert trainer.val_rng.bit_generator.state == state["val_rng_state"]
        assert trainer.current_train_shard_idx == state["current_train_shard_idx"]
        for parameter in trainer.model.parameters():
            np.testing.assert_array_equal(parameter.data, weights[parameter.name])
        restored = trainer.optimizer.checkpoint_state()
        for group in ("master_weights", "m", "v", "muon_m"):
            for name, value in optimizer[group].items():
                np.testing.assert_array_equal(restored[group][name], value)
        output = capsys.readouterr().out
        assert ("peak_lr=0.0003 [explicit argument]" if overrides else
                "peak_lr=0.00015 [checkpoint]") in output
        if overrides:
            assert "intentional checkpoint change: 16 -> 24" in output
