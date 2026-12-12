from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, xp
from mini_llm.model.block_replay_offload import BlockReplayOffload


def test_copy_waits_for_producer_and_for_last_slot_consumer():
    compute, copy = Mock(), Mock(ptr=10)
    events = []

    def event(**kwargs):
        result = Mock(done=False)
        events.append(result)
        return result

    pinned = SimpleNamespace(ptr=1000)
    restore_buffers = [SimpleNamespace(shape=(4,), dtype=np.dtype("float32"), data=SimpleNamespace(ptr=p))
                       for p in (2000, 2100)]
    runtime = Mock(memcpyDeviceToHost=1, memcpyHostToDevice=2)
    cuda = SimpleNamespace(get_current_stream=lambda: compute, Stream=lambda **kw: copy,
                           Event=event, runtime=runtime, alloc_pinned_memory=lambda size: pinned)
    backend = SimpleNamespace(cuda=cuda, empty=Mock(side_effect=restore_buffers))
    tape = BlockReplayOffload(48, cuda=backend)
    inputs = [SimpleNamespace(shape=(4,), dtype=np.dtype("float32"), nbytes=16,
                              flags=SimpleNamespace(c_contiguous=True), data=SimpleNamespace(ptr=p))
              for p in (3000, 3100, 3200)]
    a, b, c = map(tape.save, inputs)
    assert tape.used_bytes == 48
    events[0].record.assert_called_once_with(compute)
    assert copy.wait_event.call_args_list[0].args == (events[0],)
    # The third enqueue backs off the bounded D2H queue, not the compute stream.
    events[1].synchronize.assert_called_once_with()
    assert runtime.memcpyAsync.call_args_list[0].args == (1000, 3000, 16, 1, 10)
    assert runtime.memcpyAsync.call_args_list[2].args == (1032, 3200, 16, 1, 10)

    tape.prefetch(c)
    assert runtime.memcpyAsync.call_args.args == (2000, 1032, 16, 2, 10)
    assert tape.take(c) == (restore_buffers[0], 0)
    compute.wait_event.assert_called_once_with(events[-1])
    tape.prefetch(b)
    assert runtime.memcpyAsync.call_args.args == (2100, 1016, 16, 2, 10)
    tape.retire(0)
    retired = events[-1]
    retired.record.assert_called_once_with(compute)
    assert tape.take(b) == (restore_buffers[1], 1)
    tape.prefetch(a)
    copy.wait_event.assert_called_with(retired)
    assert runtime.memcpyAsync.call_args.args == (2000, 1000, 16, 2, 10)
    assert tape.take(a) == (restore_buffers[0], 0)
    assert backend.empty.call_count == 2
    copy.synchronize.assert_not_called()
    tape.close()
    copy.synchronize.assert_called_once_with()
    assert tape.host is None


@pytest.mark.skipif(BACKEND_NAME != "cupy", reason="requires CUDA copies")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_cuda_roundtrip_with_overlapping_buffer_reuse(dtype):
    if xp.cuda.runtime.is_hip:
        pytest.skip("CUDA offload policy")
    shape = (17, 1024)
    dtype = xp.dtype(dtype)
    size = int(np.prod(shape)) * dtype.itemsize
    tape = BlockReplayOffload(6 * size)
    original = [xp.full(shape, i + 1, dtype=dtype) for i in range(6)]
    try:
        entries = [tape.save(x) for x in original]
        restored = []
        for i in reversed(range(len(entries))):
            value, slot = tape.take(entries[i])
            if i:
                tape.prefetch(entries[i-1])
            restored.append(value.copy())
            tape.retire(slot)
        for before, after in zip(original, reversed(restored)):
            assert after.dtype == dtype
            xp.testing.assert_array_equal(before, after)
    finally:
        tape.close()
