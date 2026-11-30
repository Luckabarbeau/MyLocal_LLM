"""Exact FP32 host history helpers; no history truncation or quantization.

Transfers fence the current stream before releasing pageable host sources or
publishing a commit. A state is caller-owned and must not be used concurrently.
"""
from collections import Counter
from operator import index
import os

import numpy as np

from ..backend import BACKEND_NAME, asnumpy, xp


class GPUKVCache:
    """Optional FP32 active prefix; host history remains authoritative.

    No allocation occurs until prepare/commit. The owner must explicitly call
    invalidate after reset, snapshot restore, or rollback (including same-length
    branch changes). Operations use and fence the current stream; no concurrent
    state access is supported. Counters are cumulative, including invalidation.
    """

    def __init__(self, max_rows, row_shape):
        self.max_rows = index(max_rows)
        self.row_shape = tuple(index(n) for n in row_shape)
        if self.max_rows < 0 or not self.row_shape or any(n <= 0 for n in self.row_shape):
            raise ValueError('max_rows must be nonnegative and row_shape positive')
        self.keys = self.values = None
        self._pool = None
        self.valid_length = 0
        self.counters = Counter()
        self._row_bytes = int(np.prod(self.row_shape)) * 4

    @property
    def allocated_bytes(self):
        return 0 if self.keys is None else int(self.keys.nbytes + self.values.nbytes)

    def statistics(self):
        """JSON-safe metadata; byte counters count both K and V payloads."""
        counts = {name: int(self.counters[name]) for name in (
            'h2d_bytes', 'd2h_bytes', 'd2d_bytes', 'growth_d2d_bytes', 'index_h2d_bytes',
            'index_d2h_bytes', 'hit_rows', 'miss_rows', 'synchronizations',
            'growths', 'invalidations')}
        return dict(counts, max_rows=self.max_rows, row_shape=list(self.row_shape),
                    valid_length=self.valid_length, allocated_bytes=self.allocated_bytes,
                    allocator_reserved_bytes=0 if self._pool is None else int(self._pool.total_bytes()),
                    allocated_rows=0 if self.keys is None else int(self.keys.shape[0]))

    def close(self):
        # Cache operations fence their readers. Release live arrays before the
        # private allocator: destroying its owner first can strand pooled blocks.
        pool = getattr(self, '_pool', None)
        self.keys = self.values = None
        self.valid_length = 0
        if pool is not None:
            pool.free_all_blocks()
            self._pool = None

    def __del__(self):
        self.close()

    def invalidate(self):
        self.valid_length = 0
        self.counters['invalidations'] += 1

    def _fence(self):
        # An event waits only through these transfers, not later stream work.
        event = xp.cuda.Event(disable_timing=True)
        event.record(xp.cuda.get_current_stream())
        event.synchronize()
        self.counters['synchronizations'] += 1

    def _grow(self, needed):
        if BACKEND_NAME != 'cupy':
            raise RuntimeError('GPUKVCache requires the CuPy backend')
        capacity = 0 if self.keys is None else self.keys.shape[0]
        if needed <= capacity:
            return
        if self._pool is None:
            self._pool = xp.cuda.MemoryPool()
        old_capacity = capacity
        capacity = min(self.max_rows, max(256, capacity * 2, ((needed + 255) // 256) * 256))
        saved = None
        valid = self.valid_length
        if old_capacity + capacity > self.max_rows:
            # Bound live cache arrays even during replacement. Only the last
            # growth steps need a host bounce; ordinary growth stays D2D.
            saved = (asnumpy(self.keys[:valid]), asnumpy(self.values[:valid]))
            self.counters['d2h_bytes'] += 2 * valid * self._row_bytes
            self.counters['synchronizations'] += 2
            self.keys = self.values = None
            self.valid_length = 0
            # Prior cache operations are fenced; the blocking gets above also
            # finish before old private allocations are released and replaced.
            self._pool.free_all_blocks()
        # Private allocations cannot reclaim unused prefill blocks retained by
        # the default pool. Trim only its free blocks; live arrays stay owned.
        xp.get_default_memory_pool().free_all_blocks()
        with xp.cuda.using_allocator(self._pool.malloc):
            keys = xp.empty((capacity,) + self.row_shape, dtype=xp.float32)
            values = xp.empty_like(keys)
        # Retain old allocations or host backup through the completion event.
        try:
            if valid:
                size = 2 * valid * self._row_bytes
                if saved is None:
                    keys[:valid] = self.keys[:valid]
                    values[:valid] = self.values[:valid]
                    self.counters['d2d_bytes'] += size
                    self.counters['growth_d2d_bytes'] += size
                else:
                    keys[:valid].set(saved[0], stream=xp.cuda.get_current_stream())
                    values[:valid].set(saved[1], stream=xp.cuda.get_current_stream())
                    self.counters['h2d_bytes'] += size
        finally:
            self._fence()
        self.keys, self.values = keys, values
        # The completion event has fenced all reads of the replaced arrays.
        self._pool.free_all_blocks()
        self.valid_length = valid
        self.counters['growths'] += 1

    def prepare(self, state, upto):
        """Populate missing canonical host rows, capped by committed length."""
        end = min(index(upto), index(state.length), self.max_rows)
        if end < 0:
            raise ValueError('prefix length must be nonnegative')
        if state.length < self.valid_length:
            self.invalidate()
        start = self.valid_length
        if end <= start:
            return
        # Leave one bounded growth quantum for decode continuation. Preparing
        # an exact 4K prefix must not force a host-bounce resize on token 4097.
        self._grow(min(self.max_rows, end + (256 if end % 256 == 0 else 0)))
        try:
            for source, target in ((state.keys, self.keys), (state.values, self.values)):
                target[start:end].set(source[start:end], stream=xp.cuda.get_current_stream())
                self.counters['h2d_bytes'] += (end - start) * self._row_bytes
        finally:
            self._fence()
        self.valid_length = end

    def commit(self, start, k, v):
        """Mirror validated GPU rows without making holes valid or evicting rows."""
        start = index(start)
        if start < 0:
            raise ValueError('start must be nonnegative')
        if BACKEND_NAME != 'cupy':
            raise RuntimeError('GPUKVCache requires the CuPy backend')
        for value in (k, v):
            if not isinstance(value, xp.ndarray) or value.dtype != xp.float32:
                raise TypeError('cache commit requires GPU float32 arrays')
            if value.shape != self.row_shape and (
                    value.ndim != len(self.row_shape) + 1 or value.shape[1:] != self.row_shape):
                raise ValueError('cache commit row shape mismatch')
        if k.shape != v.shape:
            raise ValueError('cache commit K/V shapes must match')
        rows = 1 if k.shape == self.row_shape else k.shape[0]
        end = min(start + rows, self.max_rows)
        if start > self.valid_length or end <= start:
            return
        self._grow(min(self.max_rows, end + (256 if end % 256 == 0 else 0)))
        try:
            self.keys[start:end] = k.reshape((-1,) + self.row_shape)[:end-start]
            self.values[start:end] = v.reshape((-1,) + self.row_shape)[:end-start]
            self.counters['d2d_bytes'] += 2 * (end - start) * self._row_bytes
        except Exception:
            self.invalidate()
            raise
        finally:
            self._fence()
        self.valid_length = max(self.valid_length, end)


def gpu_kv_prepare(state, upto):
    cache = getattr(state, 'gpu_kv', None)
    if cache is not None:
        cache.prepare(state, upto)


def gpu_kv_commit(state, start, k, v):
    cache = getattr(state, 'gpu_kv', None)
    if cache is not None:
        cache.commit(start, k, v)


def gpu_kv_invalidate(state):
    cache = getattr(state, 'gpu_kv', None)
    if cache is not None:
        cache.invalidate()


def state_storage(value):
    if value not in ('device', 'host'):
        raise ValueError("qsa_state_storage must be 'device' or 'host'")
    return value


def upload(value):
    result = xp.asarray(value, dtype=xp.float32)
    if BACKEND_NAME == 'cupy':
        xp.cuda.get_current_stream().synchronize()
    return result


def _copy_rows(source, target):
    if BACKEND_NAME == 'cupy':
        target.set(source, stream=xp.cuda.get_current_stream())
        xp.cuda.get_current_stream().synchronize()
    else:
        target[...] = source


def stage_prefix(state, t):
    """Backfill only missing committed rows; normal decode needs no upload."""
    start = state.staged_prefix_length
    if start < t:
        for source, target in ((state.keys, state.staged_keys),
                               (state.values, state.staged_values)):
            _copy_rows(source[start:t], target[start:t])
        state.staged_prefix_length = t


def gather(state, ids):
    """Stage only selected old tokens, in ascending order, for all KV heads."""
    host_ids = asnumpy(ids)
    count = host_ids.size
    # Selected rows overwrite the contiguous-prefix cache, even for diagnostics.
    state.staged_prefix_length = 0
    active = os.environ.get('MINI_LLM_QSA_KV_GPU_ACTIVE', '1')
    if active not in ('0', '1'):
        raise ValueError('MINI_LLM_QSA_KV_GPU_ACTIVE must be 0 or 1')
    cache = getattr(state, 'gpu_kv', None) if active == '1' else None
    if cache is not None:
        cache.prepare(state, state.length)
        if BACKEND_NAME == 'cupy' and isinstance(ids, xp.ndarray):
            cache.counters['index_d2h_bytes'] += int(ids.nbytes)
            cache.counters['synchronizations'] += 1  # blocking asnumpy above
        hits = (host_ids >= 0) & (host_ids < cache.valid_length)
        cache.counters['hit_rows'] += int(hits.sum())
        cache.counters['miss_rows'] += int(count - hits.sum())
        # Ascending IDs normally yield just two runs: cached prefix and tail.
        # Runs also preserve the exact requested order for diagnostic callers.
        boundaries = np.r_[0, np.flatnonzero(hits[1:] != hits[:-1]) + 1, count]
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            if a == b:
                continue
            if hits[a]:
                selected = ids[a:b]
                if not isinstance(selected, xp.ndarray):
                    selected = xp.asarray(selected)
                    cache.counters['index_h2d_bytes'] += int(selected.nbytes)
                try:
                    xp.take(cache.keys, selected, axis=0, out=state.staged_keys[a:b])
                    xp.take(cache.values, selected, axis=0, out=state.staged_values[a:b])
                    cache.counters['d2d_bytes'] += 2 * int(b-a) * cache._row_bytes
                finally:
                    cache._fence()
            else:
                for source, target in ((state.keys, state.staged_keys),
                                       (state.values, state.staged_values)):
                    rows = source[host_ids[a:b]]
                    try:
                        target[a:b].set(rows, stream=xp.cuda.get_current_stream())
                        cache.counters['h2d_bytes'] += int(rows.nbytes)
                    finally:
                        cache._fence()  # keep pageable rows alive, also on error
        return state.staged_keys[:count], state.staged_values[:count]
    for source, target in ((state.keys, state.staged_keys),
                           (state.values, state.staged_values)):
        rows = source[host_ids]
        _copy_rows(rows, target[:count])
    return state.staged_keys[:count], state.staged_values[:count]


def block_scores(iq, pooled, completed, tail, dead, new_pool):
    """Batched index dots, then the reference's left-to-right head reduction.

    NumPy retains the original matvec arithmetic. CuPy uses a single batched
    matmul (not a Python launch loop over up to 65536 pooled blocks).
    """
    count = completed + bool(tail)
    blocks = xp.empty((count, iq.shape[1]), dtype=xp.float32)
    blocks[:completed] = pooled[:completed]
    if new_pool is not None:
        blocks[completed - 1] = new_pool
    if tail:
        blocks[-1] = dead
    if BACKEND_NAME == 'cupy':
        dots = xp.maximum(xp.matmul(iq[None], blocks[:, :, None])[:, :, 0], xp.float32(0))
        scores = dots[:, 0].copy()
        for h in range(1, iq.shape[0]):
            scores += dots[:, h]
        return scores
    scores = xp.empty(count, dtype=xp.float32)
    for b in range(count):
        dots = xp.maximum(iq @ blocks[b], xp.float32(0))
        score = dots[0].copy()
        for h in range(1, iq.shape[0]):
            score += dots[h]
        scores[b] = score
    return scores


def commit(state, k, v, raw, new_pool, t, completed, *, cache_prefix=False):
    # Finish all reads/copies before the first host history write.
    kh, vh, rh = (asnumpy(a).copy() for a in (k, v, raw))
    if new_pool is not None:
        state.pooled[completed - 1] = new_pool
    if cache_prefix:
        state.staged_keys[t], state.staged_values[t] = k, v
    if BACKEND_NAME == 'cupy':
        xp.cuda.get_current_stream().synchronize()
    state.keys[t], state.values[t], state.raw_index[t] = kh, vh, rh
    gpu_kv_commit(state, t, k, v)
    cache = getattr(state, 'gpu_kv', None)
    if cache is not None and BACKEND_NAME == 'cupy':
        cache.counters['synchronizations'] += 4  # three blocking gets and stream fence
    if cache_prefix:
        state.staged_prefix_length = t + 1
