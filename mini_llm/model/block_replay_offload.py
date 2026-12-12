"""Bounded CUDA staging for block input checkpoints, with one-layer lookahead."""

from collections import deque
from dataclasses import dataclass

from mini_llm.backend import xp


# 18 interior FP32 residuals of a batch-one 65,536 × 1,024 Model B.
PINNED_BUDGET = 4608 * 1024**2


@dataclass(frozen=True)
class HostBlockInput:
    shape: tuple
    dtype: object
    offset: int
    nbytes: int


class BlockReplayOffload:
    """Own the CUDA copy stream and all allocations that can be in flight.

    Input tensors are read-only after submission. Calls use the same compute
    stream throughout a tape, from the first forward copy through backward.
    """

    def __init__(self, capacity, *, cuda=xp):
        self.cuda = cuda
        self.capacity = capacity
        self.compute = cuda.cuda.get_current_stream()
        self.copy = cuda.cuda.Stream(non_blocking=True)
        self.host = cuda.cuda.alloc_pinned_memory(capacity)
        self.used_bytes = 0
        self._outgoing = deque()
        self._slots = None
        self._prefetched = None
        self._next_slot = 0

    def _event(self, stream):
        done = self.cuda.cuda.Event(disable_timing=True)
        done.record(stream)
        return done

    def _reap_outgoing(self):
        while self._outgoing and self._outgoing[0][0].done:
            self._outgoing.popleft()

    def save(self, value):
        if not value.flags.c_contiguous:
            raise ValueError("Offloaded block input must be contiguous")
        entry = HostBlockInput(value.shape, value.dtype, self.used_bytes, value.nbytes)
        if entry.offset + entry.nbytes > self.capacity:
            raise ValueError("Block input exceeds pinned checkpoint budget")
        self._reap_outgoing()
        # Do not retain an unbounded queue of source tensors if compute wins
        # the race with PCIe. The usual path has no host-side wait here.
        if len(self._outgoing) == 2:
            self._outgoing[0][0].synchronize()
            self._outgoing.popleft()
        runtime = self.cuda.cuda.runtime
        try:
            self.copy.wait_event(self._event(self.compute))
            runtime.memcpyAsync(self.host.ptr + entry.offset, value.data.ptr,
                                entry.nbytes, runtime.memcpyDeviceToHost, self.copy.ptr)
            self._outgoing.append((self._event(self.copy), value))
        except BaseException:
            self.close()
            raise
        self.used_bytes += entry.nbytes
        return entry

    def prefetch(self, entry):
        if not isinstance(entry, HostBlockInput):
            return
        if self._prefetched is not None:
            raise RuntimeError("Only one block input may be prefetched")
        self._reap_outgoing()
        if self._slots is None:
            # The interior block inputs have a common shape and dtype. Allocate
            # on the compute stream, then fence the first side-stream writes.
            self._slots = [[self.cuda.empty(entry.shape, dtype=entry.dtype), None]
                           for _ in range(2)]
            ready = self._event(self.compute)
            for slot in self._slots:
                slot[1] = ready
        slot, self._next_slot = self._next_slot, 1 - self._next_slot
        device, retired = self._slots[slot]
        if device.shape != entry.shape or device.dtype != entry.dtype:
            raise ValueError("Offloaded interior inputs must share a shape and dtype")
        self.copy.wait_event(retired)
        runtime = self.cuda.cuda.runtime
        runtime.memcpyAsync(device.data.ptr, self.host.ptr + entry.offset,
                            entry.nbytes, runtime.memcpyHostToDevice, self.copy.ptr)
        self._prefetched = entry, slot, self._event(self.copy)

    def take(self, entry):
        if not isinstance(entry, HostBlockInput):
            return entry, None
        if self._prefetched is None:
            self.prefetch(entry)
        pending, slot, ready = self._prefetched
        if pending is not entry:
            raise RuntimeError("Block replay consumed a different input than it prefetched")
        self.compute.wait_event(ready)
        self._prefetched = None
        return self._slots[slot][0], slot

    def retire(self, slot):
        if slot is not None:
            # The layer's backward may still read this input via its cache.
            self._slots[slot][1] = self._event(self.compute)

    def close(self):
        if self.host is not None:
            # The pinned arena cannot go back to the allocator while either
            # DMA direction has outstanding reads or writes.
            self.copy.synchronize()
            self.host = None
            self._outgoing.clear()
            self._prefetched = None
            self._slots = None

    def __del__(self):
        # A failed/abandoned forward may never reach the backward cleanup.
        if getattr(self, "host", None) is not None:
            try:
                self.close()
            except Exception:
                pass  # Do not mask the original CUDA failure.
