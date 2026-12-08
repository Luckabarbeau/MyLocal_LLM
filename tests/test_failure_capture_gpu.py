"""Small CUDA failure-capture test: injected OOM, no allocation exhaustion."""
import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME

pytestmark = pytest.mark.skipif(BACKEND_NAME != "cupy", reason="requires CuPy/CUDA")


def test_cuda_backward_oom_saves_host_batches_and_original_exception(tmp_path, monkeypatch):
    import cupy as cp
    from mini_llm.diagnostics.failure_capture import load_failure_capture
    from test_checkpoint_reproducibility_and_components import _model, _shard, _trainer

    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_DIR", str(tmp_path / "captures"))
    monkeypatch.setenv("MINI_LLM_FAILURE_CAPTURE_MAX_MIB", "8")
    monkeypatch.setenv("NATIVE_GPU_LOG", "0")
    trainer = _trainer(_model(), _shard(tmp_path / "tokens.bin"), tmp_path / "checkpoint")
    trainer.lm_head_chunk_tokens = 8
    backward = trainer.model.backward_body

    def injected(*args, **kwargs):
        backward(*args, **kwargs)
        cp.cuda.Stream.null.synchronize()
        raise cp.cuda.memory.OutOfMemoryError(512 * 1024**2, cp.get_default_memory_pool().total_bytes())

    monkeypatch.setattr(trainer.model, "backward_body", injected)
    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        trainer.train_step()
    paths = list((tmp_path / "captures").glob("*.failure-*"))
    assert len(paths) == 1
    manifest, batches = load_failure_capture(paths[0])
    assert manifest["exception"]["type"].endswith("OutOfMemoryError")
    assert manifest["memory"]["used_bytes"] > 0
    assert not manifest["numerical_replay_ready"]
    assert len(batches) == 1
    assert type(batches[0]["inputs"]) is np.ndarray
    assert type(batches[0]["targets"]) is np.ndarray
    assert trainer.step == trainer.optimizer.step_index == 0
