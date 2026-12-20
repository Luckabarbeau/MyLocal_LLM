"""CPU-only flight recorder tests: no live checkpoints or GPU backend imports."""
from dataclasses import dataclass
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace
import weakref
import warnings

import numpy as np
import pytest

from mini_llm.diagnostics import failure_capture as fc


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for name in ("MINI_LLM_FAILURE_CAPTURE_DIR", "MINI_LLM_FAILURE_CAPTURE_MAX_MIB",
                 "MINI_LLM_FAILURE_CAPTURE_MAX_BATCHES", "NATIVE_GPU_LOG"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def trainer():
    return SimpleNamespace(
        step=7, backend=np, model=SimpleNamespace(config={"width": 4, "api_token": "secret-value"}),
        current_train_shard_idx=0, current_train_source_shard_idx={"code": 1},
        train_source_batch_counts={"code": 3}, train_source_supervised_tokens={"code": 12},
        tokens_processed=12, sample_trace_sha256="abc", sample_trace_microbatches=3,
        train_rng=np.random.default_rng(19))


def recorder(trainer, path, **kwargs):
    return fc.FailureCapture(trainer, directory=path, role="owner-cuda", run_id="run", **kwargs)


def batch(capture, trainer, value=0, **kwargs):
    data = dict(inputs=np.full((2, 3), value, dtype=np.int32),
                targets=np.full((2, 3), value + 1, dtype=np.int64),
                metadata={}, loss_mask=np.ones((2, 3), dtype=np.float32),
                source="code", execution_batch=value, valid_tokens=6,
                microbatch_weight=.25, activation_checkpoint=True)
    data.update(kwargs)
    capture.batch_ready(trainer, **data)
    return data


def save(capture, trainer):
    path = capture.capture_failure(trainer, MemoryError("test failure"))
    assert path is not None
    return path, *fc.load_failure_capture(path)


def test_exact_roundtrip_deep_copies_and_latest_failure(trainer, tmp_path):
    capture = recorder(trainer, tmp_path)
    capture.begin_update(trainer)
    sampler_state = trainer.train_rng.bit_generator.state
    array = np.arange(12, dtype=">i2").reshape(3, 4)[:, ::2]
    metadata = {"all_cpu_keys": [array, (np.float32(.125), np.uint64(2**63))],
                "structured": np.array([(1, 2.)], dtype=[("a", "i2"), ("b", "f4")]),
                "boolean": np.array([True]), "empty": np.zeros((0, 2), dtype="f8"),
                "text": "unchanged", "nonfinite": np.array([np.nan, np.inf])}
    supplied = batch(capture, trainer, 3, metadata=metadata, inputs=array)
    expected = array.copy()
    array[:] = -2
    metadata["all_cpu_keys"].append("later")
    supplied["targets"][:] = -1
    trainer.train_rng.random()
    path, manifest, batches = save(capture, trainer)
    restored = batches[-1]
    np.testing.assert_array_equal(restored["inputs"], expected)
    assert restored["inputs"].dtype == expected.dtype
    assert not restored["inputs"].flags.writeable
    assert all(not array.flags.writeable for _, _, record in capture._records
               for array in record["arrays"].values())
    np.testing.assert_array_equal(restored["targets"], np.full((2, 3), 4, dtype=np.int64))
    np.testing.assert_array_equal(restored["loss_mask"], supplied["loss_mask"])
    meta = restored["metadata"]
    assert len(meta["all_cpu_keys"]) == 2
    assert isinstance(meta["all_cpu_keys"][1], tuple)
    assert type(meta["all_cpu_keys"][1][0]) is np.float32
    assert type(meta["all_cpu_keys"][1][1]) is np.uint64
    assert meta["structured"].dtype == metadata["structured"].dtype
    assert meta["empty"].shape == (0, 2)
    assert manifest["current_failure"] == {"batch_index": 0, "retained": True}
    assert manifest["update_start_step"] == 7
    assert manifest["numerical_replay_ready"] is False
    assert manifest["sampler_start"] is not None
    assert "secret-value" not in (path / "manifest.json").read_text()
    with np.load(path / "arrays.npz", allow_pickle=False) as archive:
        sampler = fc._restore(manifest["sampler_start"]["tree"], archive)
    assert sampler["train_rng_state"] == sampler_state
    with pytest.raises(ValueError, match="missing weights"):
        fc.load_failure_capture(path, require_numerical=True)
    assert not any("pending" in p.name for p in tmp_path.iterdir())
    second, _, _ = save(capture, trainer)
    assert second != path


def test_progress_ring_only_counts_successful_reads(trainer, tmp_path, monkeypatch):
    from mini_llm.diagnostics.gpu_progress import GPUProgress, current_progress
    from mini_llm.ops import rope

    stream = SimpleNamespace(ptr=19)
    progress = GPUProgress(lambda: stream, 16384)
    token = current_progress.set(progress)
    try:
        progress.begin_update(42)
        for group in range(1, 41):
            progress.begin_batch(group)
            rope.prepare_rope_positions(np.arange(3), d_head=4)
            progress.mark('triton_down_swiglu_wide', ffn='conv', tile_rows=4096)
        assert len(progress.syncs) == 32 and len(progress.dispatches) == 4
        assert progress.syncs[0]['execution_batch'] == 9
        assert progress.syncs[-1]['stream'] == 19
        last = progress.syncs[-1]
        rope.prepare_rope_positions(np.array([], dtype=np.int32), d_head=4)
        with pytest.raises(ValueError, match='non-negative'):
            rope.prepare_rope_positions(np.array([-1]), d_head=4)
        broken = SimpleNamespace(asarray=np.asarray, any=lambda _: pytest.fail('unexpected second read'))
        def timeout(_):
            broken.any = lambda _: pytest.fail('unexpected second read')
            raise RuntimeError('device unavailable')
        broken.any = timeout
        monkeypatch.setattr(rope, 'xp', broken)
        with pytest.raises(RuntimeError, match='device unavailable'):
            rope.prepare_rope_positions(np.arange(3), d_head=4)
        assert progress.syncs[-1] is last
        progress.get_stream = lambda: timeout(None)
        progress.mark('rope_positions_validated')
        assert progress.errors == 1 and progress.syncs[-1] is last
    finally:
        current_progress.reset(token)


def test_model_d_progress_failure_bundle(trainer, tmp_path, monkeypatch, capsys):
    from datetime import datetime, timezone
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.blocks import packed_dense_ffn
    from mini_llm.diagnostics.gpu_progress import current_progress
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
    from test_model_d import _tiny

    if BACKEND_NAME != 'numpy':
        pytest.skip('CPU fault injection')
    trainer.model = model = DecoderLanguageModel(_tiny(), rng_seed=9)
    directory = tmp_path / 'progress'
    monkeypatch.setenv('MINI_LLM_FAILURE_CAPTURE_DIR', str(directory))
    # Only the recorder sees a simulated stream. The whole pair graph runs on CPU.
    cuda = SimpleNamespace(runtime=SimpleNamespace(is_hip=False),
                           get_current_stream=lambda: SimpleNamespace(ptr=17))
    backend = SimpleNamespace(xp=SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(fc, 'sys', SimpleNamespace(modules={'mini_llm.backend': backend}))
    tokens = np.arange(16, dtype=np.int32).reshape(2, 8)
    meta = build_dual_resolution_metadata(tokens, eos_token_id=36, block_size=2)
    meta['dense_ffn_active_rows'] = np.arange(13)
    original = packed_dense_ffn._accumulate_wgrad
    error = RuntimeError('simulated down wgrad error')

    def fail(weight, *args, **kwargs):
        if weight is model.blocks[1].conv_ffn.W_down:
            raise error
        return original(weight, *args, **kwargs)

    @fc.capture_training_failures
    def run(self):
        batch(self._failure_capture, self, 69, inputs=tokens)
        logits, cache = model.forward(tokens, dual_resolution_metadata=meta)
        model.backward(np.ones_like(logits), cache)

    run(trainer)
    assert current_progress.get() is None and not directory.exists()
    monkeypatch.setattr(packed_dense_ffn, '_accumulate_wgrad', fail)
    trainer.step += 1
    with pytest.raises(RuntimeError) as caught:
        run(trainer)
    assert caught.value is error and current_progress.get() is None
    path, = directory.glob('*.failure-*')
    manifest, _ = fc.load_failure_capture(path)
    assert manifest['limits']['retained_bytes'] <= manifest['limits']['max_bytes']
    progress = manifest['gpu_progress']
    sync = progress['completed_syncs'][-1]
    attempt = progress['ffn_attempts'][-1]
    assert sync['operation'] == 'rope_positions_validated' and sync['phase'] == 'forward'
    assert attempt['operation'] == 'down_wgrad' and attempt['phase'] == 'backward'
    assert attempt['ffn'] == 'blocks.1.convolution.dense_ffn'
    assert sync['pair'] == attempt['pair'] == 'blocks.1'
    assert sync['physical_rows'] == 16 and sync['active_rows'] == 13
    assert sync['stream'] == 17 and sync['execution_batch'] == 69 and sync['trainer_step'] == 8
    assert sync['monotonic_ns'] <= attempt['monotonic_ns'] <= progress['exception_monotonic_ns']
    assert not progress['recording_errors']
    capsys.readouterr()
    sec, ns = divmod(sync['time_ns'], 10**9)
    when = datetime.fromtimestamp(sec + 1, timezone.utc).replace(microsecond=ns // 1000)
    assert fc.main([str(path), '--watchdog-time', when.isoformat()]) == 0
    result = json.loads(capsys.readouterr().out)
    assert 999.999 <= result['sync_to_watchdog_ms'] <= 1000
    assert result['last_ffn_attempt'] == attempt
    with pytest.raises(SystemExit):
        fc.main([str(path), '--watchdog-time', '2026-12-17T20:56:04'])


def test_entry_ring_latest_failed_batch(trainer, tmp_path):
    capture = recorder(trainer, tmp_path, max_batches=2)
    for i in range(5):
        batch(capture, trainer, i)
    _, manifest, batches = save(capture, trainer)
    assert [b["execution_batch"] for b in batches] == [3, 4]
    assert manifest["counters"]["evicted_batches"] == 3
    assert manifest["current_failure"]["batch_index"] == 4
    assert manifest["current_failure"]["retained"]
    assert not manifest["history_complete"]
    assert not manifest["batch_payloads_complete"]


def test_byte_budget_and_explicit_oversize(trainer, tmp_path):
    capture = recorder(trainer, tmp_path, max_bytes=12000)
    for i in range(10):
        batch(capture, trainer, i, inputs=np.zeros(600, dtype="i4"))
    assert capture._bytes <= capture.max_bytes
    assert capture.counters["evicted_batches"] > 0
    batch(capture, trainer, 10, inputs=np.zeros(20000, dtype="u1"))
    _, manifest, batches = save(capture, trainer)
    assert manifest["current_failure"] == {"batch_index": 10, "retained": False,
                                           "reason": "oversize_batch"}
    assert manifest["counters"]["omitted_batches"] == 1
    assert batches[-1]["execution_batch"] == 9
    assert manifest["limits"]["retained_bytes"] <= 12000


def test_bounded_events_and_metadata_truncation(trainer, tmp_path):
    capture = recorder(trainer, tmp_path, max_bytes=200000)
    for i in range(400):
        capture.event("stage", i=i)
    capture.event("too_large", value="x" * 200000)
    cyclic = []
    cyclic.append(cyclic)
    batch(capture, trainer, metadata={"cyclic": cyclic, "object": np.array([object()])})
    _, manifest, _ = save(capture, trainer)
    assert sum(r["kind"] == "event" for r in manifest["records"]) <= 256
    assert manifest["counters"]["evicted_events"] > 0
    assert manifest["counters"]["omitted_events"] == 1
    issues = manifest["records"][-1]["issues"]
    assert "depth_limit" in issues and "object_dtype" in issues
    assert not manifest["history_complete"]
    assert not manifest["batch_payloads_complete"]


class FakeCUDA:
    @property
    def __cuda_array_interface__(self):
        raise AssertionError("CUDA inspection")

    @property
    def shape(self):
        raise AssertionError("shape inspection")

    def __array__(self, *args, **kwargs):
        raise AssertionError("device coercion")

    def get(self):
        raise AssertionError("device transfer")

    def __bool__(self):
        raise AssertionError("device truth test")

    def item(self):
        raise AssertionError("device item")


def test_unknown_cuda_never_converted_or_retained(trainer, tmp_path):
    capture = recorder(trainer, tmp_path)
    gpu = FakeCUDA()
    reference = weakref.ref(gpu)
    batch(capture, trainer, inputs=gpu, metadata={"gpu": gpu})
    capture.event("device", tensor=gpu)
    del gpu
    assert reference() is None
    _, manifest, batches = save(capture, trainer)
    assert batches[0]["inputs"]["reason"] == "unsupported_host_type"
    assert batches[0]["metadata"]["gpu"]["type"].endswith("FakeCUDA")
    assert any("unsupported:" in issue for r in manifest["records"] for issue in r["issues"])


@pytest.mark.parametrize("filename", ["arrays.npz", "manifest.json"])
def test_checksum_rejection(trainer, tmp_path, filename):
    capture = recorder(trainer, tmp_path)
    batch(capture, trainer)
    path, _, _ = save(capture, trainer)
    with (path / filename).open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        fc.load_failure_capture(path)


def test_no_pickle_loader(trainer, tmp_path):
    path, _, _ = save(recorder(trainer, tmp_path), trainer)
    np.savez(path / "arrays.npz", malicious=np.array([object()], dtype=object))
    checksums = json.loads((path / "checksums.json").read_text())
    checksums["arrays.npz"] = hashlib.sha256((path / "arrays.npz").read_bytes()).hexdigest()
    (path / "checksums.json").write_text(json.dumps(checksums))
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        fc.load_failure_capture(path)


def test_disabled_no_writes_or_sampler_calls(trainer, tmp_path, monkeypatch):
    assert fc.get_failure_capture(trainer) is None
    calls = []

    @fc.capture_training_failures
    def step(self):
        calls.append(1)
        return 13

    assert step(trainer) == 13
    assert calls == [1]
    assert not list(tmp_path.iterdir())
    assert not hasattr(trainer, "_failure_capture")


@pytest.mark.parametrize("error", [ValueError("original"), MemoryError("original")])
def test_exception_preserved_writer_failure(trainer, tmp_path, monkeypatch, error):
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_DIR", str(tmp_path))
    capture = fc.get_failure_capture(trainer)
    assert capture is fc.get_failure_capture(trainer)
    calls = []

    def broken(*args):
        raise OSError("writer failed")

    monkeypatch.setattr(capture, "capture_failure", broken)

    @fc.capture_training_failures
    def step(self):
        calls.append(1)
        raise error

    with pytest.raises(type(error)) as caught:
        step(trainer)
    assert caught.value is error
    assert calls == [1]
    assert "capture failed" in " ".join(getattr(error, "__notes__", []))


def test_actual_writer_failure_cleanup(trainer, tmp_path, monkeypatch):
    capture = recorder(trainer, tmp_path)
    monkeypatch.setattr(fc.np, "savez", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    error = RuntimeError("original")
    assert capture.capture_failure(trainer, error) is None
    assert not list(tmp_path.iterdir())
    assert "could not be written" in " ".join(error.__notes__)


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(2)])
def test_control_flow_not_captured(trainer, tmp_path, monkeypatch, error):
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_DIR", str(tmp_path))

    @fc.capture_training_failures
    def step(self):
        raise error

    with pytest.raises(type(error)):
        step(trainer)
    assert not list(tmp_path.iterdir())


def test_lazy_settings_role_and_cli(trainer, tmp_path, monkeypatch):
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_MAX_MIB", "1")
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_MAX_BATCHES", "3")
    trainer.failure_capture_role = "peer-hip"
    trainer.failure_capture_run_id = "same-run"
    capture = fc.get_failure_capture(trainer)
    assert capture.max_bytes == 1024**2 and capture.max_batches == 3
    assert not list(tmp_path.iterdir())
    batch(capture, trainer)
    path, _, _ = save(capture, trainer)
    result = subprocess.run([sys.executable, "-m", "mini_llm.diagnostics.failure_capture", str(path)],
                            check=True, capture_output=True, text=True, timeout=20)
    summary = json.loads(result.stdout)
    assert summary["role"] == "peer-hip" and summary["run_id"] == "same-run"
    assert summary["batches"] == 1 and not summary["numerical_replay_ready"]


def test_numerical_runtime_nested_dataclasses_and_redaction(trainer, tmp_path, monkeypatch):
    @dataclass
    class Numerical:
        window: int
        api_key: str
        device_metadata: object

    @dataclass
    class Config:
        numerical: Numerical
        password: str

    trainer.model.config = Config(Numerical(512, "nested-secret", FakeCUDA()), "config-secret")
    trainer.model.dtype = np.dtype("float16")
    trainer.dtype = np.dtype("float32")
    expected = {"short_batch_tokens": 8192, "short_batch_window": 128, "window": 256,
                "lm_head_chunk_tokens": 1024, "dual_resolution_checkpoint_threshold": 4096,
                "grad_clip": .75}
    for key, value in expected.items():
        setattr(trainer, key, value)
    trainer.failure_capture_checkpoint_reference = {"path": "reference-only", "api_token": "ref-secret"}
    env = {"MINI_LLM_MATMUL_MODE": "numerical-mode", "MINI_LLM_LM_HEAD_CHUNK_TOKENS": "1024",
           "MINI_LLM_API_TOKEN": "env-secret", "MINI_LLM_PRIVATE_KEY": "private-secret",
           "CUDA_VISIBLE_DEVICES": "2", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "TRITON_DEFAULT_BACKEND": "hip"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    capture = recorder(trainer, tmp_path)
    batch(capture, trainer)
    path, manifest, _ = save(capture, trainer)
    with np.load(path / "arrays.npz", allow_pickle=False) as arrays:
        runtime = fc._restore(manifest["runtime"]["tree"], arrays)
    assert runtime["model_dtype"] == "float16"
    assert runtime["training"]["dtype"] == "float32"
    assert all(runtime["training"][key] == value for key, value in expected.items())
    assert runtime["model_config"]["numerical"]["window"] == 512
    assert runtime["model_config"]["numerical"]["api_key"] == "<redacted>"
    assert runtime["model_config"]["numerical"]["device_metadata"]["reason"] == "unsupported_host_type"
    assert runtime["checkpoint_reference"] == {"path": "reference-only", "api_token": "<redacted>"}
    for key, value in env.items():
        assert runtime["environment"][key] == ("<redacted>" if fc._secret(key) else value)
    assert not any(secret in (path / "manifest.json").read_text() for secret in
                   ("nested-secret", "config-secret", "ref-secret", "env-secret", "private-secret"))
    assert not manifest["history_complete"]  # Unsupported runtime metadata only.
    assert manifest["batch_payloads_complete"]


@pytest.mark.parametrize("error", [MemoryError("recording OOM"), ValueError("recording error")])
def test_capture_batch_errors_do_not_abort_training(trainer, tmp_path, monkeypatch, error):
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_DIR", str(tmp_path))
    capture = fc.get_failure_capture(trainer)

    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(capture, "batch_ready", broken)
    with pytest.warns(RuntimeWarning, match="capture batch failed"):
        assert fc.capture_batch(trainer, inputs=FakeCUDA()) is None
    # A warning-as-error policy must not change healthy training semantics.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fc.capture_batch(trainer, inputs=FakeCUDA()) is None
    assert capture.counters["recording_errors"] == 2
    assert not list(tmp_path.iterdir())
    _, manifest, _ = save(capture, trainer)
    assert not manifest["history_complete"] and not manifest["batch_payloads_complete"]


def test_capture_batch_disabled_is_cheap(trainer, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("disabled capture did diagnostic work")

    monkeypatch.setattr(fc, "_memory", forbidden)
    monkeypatch.setattr(fc.FailureCapture, "batch_ready", forbidden)
    fc.capture_batch(trainer, inputs=FakeCUDA())
    assert not hasattr(trainer, "_failure_capture")
    assert not list(tmp_path.iterdir())


def test_saved_bundle_path_note_and_bounded_exception_context(trainer, tmp_path, monkeypatch):
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_DIR", str(tmp_path))
    error = MemoryError("original failure")
    error.add_note("existing context")
    for _ in range(20):
        error.add_note("x" * 2000)

    @fc.capture_training_failures
    def failing_step(self):
        raise error

    with pytest.raises(MemoryError) as caught:
        failing_step(trainer)
    assert caught.value is error
    paths = list(tmp_path.iterdir())
    assert len(paths) == 1
    assert f"Failure capture saved: {paths[0]}" in error.__notes__
    manifest, _ = fc.load_failure_capture(paths[0])
    details = manifest["exception"]
    assert "failing_step" in details["traceback"]
    assert details["notes"][0] == "existing context"
    assert len(details["traceback"]) <= 16384
    assert len(details["notes"]) <= 16
    assert sum(map(len, details["notes"])) <= 8192
    assert "exception_notes_truncated" in details["issues"]
    assert not manifest["history_complete"]
    assert manifest["batch_payloads_complete"]


@pytest.mark.parametrize("evict", [False, True])
def test_current_retained_check_never_restores_payload(trainer, tmp_path, monkeypatch, evict):
    capture = recorder(trainer, tmp_path, max_bytes=12000)
    batch(capture, trainer)
    assert capture._records[-1][2]["batch_index"] == 0
    if evict:
        for _ in range(30):
            capture.event("pressure", padding="x" * 600)

    def forbidden(*args, **kwargs):
        raise AssertionError("capture_failure restored/copies payload to inspect index")

    with monkeypatch.context() as context:
        context.setattr(fc, "_restore", forbidden)
        path = capture.capture_failure(trainer, ValueError("failed"))
        assert path is not None
    manifest, _ = fc.load_failure_capture(path)
    assert manifest["current_failure"]["retained"] is (not evict)
    if evict:
        assert manifest["current_failure"]["reason"] == "evicted"


def test_batch_memory_read_only_copies_and_completeness(trainer, tmp_path):
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError("GPU allocation/synchronization")

    def get_pool():
        calls.append(1)
        return SimpleNamespace(used_bytes=lambda: 123, total_bytes=lambda: 456)

    trainer.backend = SimpleNamespace(get_default_memory_pool=get_pool,
                                      synchronize=forbidden, asarray=forbidden)
    capture = recorder(trainer, tmp_path)
    batch(capture, trainer)
    assert calls == [1]
    assert all(not array.flags.writeable for _, _, record in capture._records
               for array in record["arrays"].values())
    _, manifest, batches = save(capture, trainer)
    assert batches[0]["memory"] == {"used_bytes": 123, "total_bytes": 456}
    assert manifest["history_complete"] and manifest["batch_payloads_complete"]
    assert not manifest["numerical_replay_ready"]


def test_success_return_event_is_safe(trainer, tmp_path, monkeypatch):
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_DIR", str(tmp_path))
    capture = fc.get_failure_capture(trainer)
    result = object()
    calls = []

    @fc.capture_training_failures
    def healthy_step(self):
        calls.append(1)
        return result

    assert healthy_step(trainer) is result
    event = fc._restore(capture._records[-1][2]["tree"], {})
    assert event["name"] == "update_return"
    assert "memory" in event["fields"]
    original_event = capture.event

    def broken_event(name, **fields):
        if name == "update_return":
            raise MemoryError("event OOM")
        return original_event(name, **fields)

    monkeypatch.setattr(capture, "event", broken_event)
    with pytest.warns(RuntimeWarning, match="update_return failed"):
        assert healthy_step(trainer) is result
    assert calls == [1, 1]
    assert capture.counters["recording_errors"] == 1
    assert not list(tmp_path.iterdir())
