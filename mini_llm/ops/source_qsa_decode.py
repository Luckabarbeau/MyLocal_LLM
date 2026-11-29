"""Opt-in direct-pool singleton attention using the existing pinned source port.

Arithmetic: existing decoder FP32 norm/RoPE -> source INT8 K/V (FP16 scales
per 64) -> native_qsa_prefill.prompt_attn_batch(n_q=1) FP32 -> existing FP32
sigmoid gate. Not FP32-KV equivalent. Source authority/license remain in
native_qsa_prefill.{py,cu}, pin 712fec6b4297c9cfd32ab43daaa2979a9aa01edf.
No newer kernel, engine linkage, host ID readback, gather, or history truncation.

The pool REPLACES the state's admitted FP32 GPUKVCache, using at most that
cache's reserved bytes, including fixed seed workspace. Full max_length must
fit; the 16384-cell prompt-helper limit does not apply. Canonical FP32 host
history remains authoritative. Normal ndarray/view assignment, fill, ufunc
out/in-place writes, and np.copyto/putmask/place are revision-tracked. Writers
using an escaped base ndarray/raw pointer must call state.gpu_kv.invalidate(),
just as for the existing FP32 cache. State access must remain serialized.
"""
from collections import Counter
import math
import os
import weakref

import numpy as np

from mini_llm.backend import BACKEND_NAME, xp
from . import native_qsa_prefill as native


class _History(np.ndarray):
    """Zero-copy canonical ndarray view with a revision shared by sliced views."""
    def __array_finalize__(self, parent):
        self._revision = getattr(parent, '_revision', [0])

    def __setitem__(self, key, value):
        self._revision[0] += 1
        super().__setitem__(key, value)

    def fill(self, value):
        self._revision[0] += 1
        return super().fill(value)

    def put(self, *args, **kwargs):
        self._revision[0] += 1
        return super().put(*args, **kwargs)

    def sort(self, *args, **kwargs):
        self._revision[0] += 1
        return super().sort(*args, **kwargs)

    def copy(self, order='C'):
        return np.array(self, copy=True, order=order)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        outputs = kwargs.get('out', ())
        if method == 'at' and isinstance(inputs[0], _History):
            inputs[0]._revision[0] += 1
        for value in outputs:
            if isinstance(value, _History):
                value._revision[0] += 1
        plain = lambda x: x.view(np.ndarray) if isinstance(x, _History) else x
        if outputs:
            kwargs['out'] = tuple(plain(v) for v in outputs)
        result = getattr(ufunc, method)(*(plain(v) for v in inputs), **kwargs)
        if outputs:
            return outputs[0] if len(outputs) == 1 else outputs
        return result

    def __array_function__(self, func, types, args, kwargs):
        if func in (np.copyto, np.putmask, np.place):
            destination = args[0] if args else kwargs.get('dst')
            if isinstance(destination, _History):
                destination._revision[0] += 1
            plain = lambda x: x.view(np.ndarray) if isinstance(x, _History) else x
            return func(*(plain(v) for v in args), **{k: plain(v) for k, v in kwargs.items()})
        return super().__array_function__(func, types, args, kwargs)


def _track(state):
    for name in ('keys', 'values'):
        array = getattr(state, name)
        if not isinstance(array, _History):
            setattr(state, name, array.view(_History))


def _binding(state):
    return (state.max_length, id(state.keys), id(state.values),
            state.keys._revision[0], state.values._revision[0])


def policy(attention):
    mode = os.environ.get('MINI_LLM_QSA_DECODE_ATTN', '0')
    if mode not in ('0', 'source'):
        raise ValueError('MINI_LLM_QSA_DECODE_ATTN must be 0 or source')
    if mode == '0':
        return False
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        raise NotImplementedError('Source decode attention requires CUDA/CuPy')
    if os.environ.get('MINI_LLM_QSA_DECODE_SELECT') != 'source':
        raise ValueError('Source decode attention requires MINI_LLM_QSA_DECODE_SELECT=source')
    c = attention.config
    scale = c.attention_scale if c.attention_scale is not None else 1/math.sqrt(c.head_dim)
    if (not attention.fast_decode or attention.qsa_state_storage != 'host'
            or (c.n_q_heads, c.n_kv_heads, c.head_dim, c.index_heads,
                c.index_dim, c.block_size, c.index_topk) != (24, 2, 256, 4, 128, 4, 2048)
            or scale != 1/16):
        raise NotImplementedError('Source decode attention requires fast host-state 24/2 D256, index4x128, block4/topk2048, scale1/16')
    return True


class SourceDecodeCache:
    """GPUKVCache invalidation/retirement seam, without a duplicate FP32 mirror."""
    source_decode = True
    seed_rows = 256

    @staticmethod
    def required_bytes(capacity):
        pages = (capacity + 3)//4
        # Four source arrays, page table, two seed buffers, output and steps.
        return pages*(4*2*(256*2 + 4*2*2) + 4) + 2*256*2*256*4 + 24*256*4 + 16

    def __init__(self, state, admitted_rows):
        self.budget_bytes = int(admitted_rows)*2*2*256*4
        self.admitted_rows = admitted_rows
        self.max_rows = state.max_length
        self.row_shape = (2, 256)
        self.valid_length = 0
        self.counters = Counter()
        self.cache = self._seed_k = self._seed_v = self._out = self._steps = None
        self._pool = None
        self._state = weakref.ref(state)
        self._binding = None
        self._pending = None
        self._device = xp.cuda.runtime.getDevice()
        self._done = xp.cuda.Event(disable_timing=True)
        self._used = False
        if self.required_bytes(self.max_rows) > self.budget_bytes:
            raise MemoryError('Source Q8 cache plus seed workspace exceeds admitted FP32 KV bytes; increase MINI_LLM_QSA_KV_GPU_MIB before model admission')
        try:
            self._pool = xp.cuda.MemoryPool()
            with xp.cuda.using_allocator(self._pool.malloc):
                self.cache = native.allocate_cache((self.max_rows+3)//4)
                self._seed_k = xp.empty((self.seed_rows, 2, 256), xp.float32)
                self._seed_v = xp.empty_like(self._seed_k)
                self._out = xp.empty((1, 24, 256), xp.float32)
                self._steps = xp.empty((1, 4), xp.int32)
            if self._pool.total_bytes() > self.budget_bytes:
                raise MemoryError('Source Q8 allocator reservation exceeds admitted KV bytes')
        except Exception:
            self.close()
            raise

    @property
    def keys(self):
        # Legacy prefill may ask for an empty cached FP32 prefix after prepare.
        return self._state().staged_keys[:0]

    @property
    def values(self):
        return self._state().staged_values[:0]

    def __del__(self):
        try:
            self.close()
        except Exception:
            # CUDA may already be torn down during interpreter shutdown.
            pass

    @property
    def allocated_bytes(self):
        return 0 if self._pool is None else int(self._pool.used_bytes())

    def statistics(self):
        counts = {name: int(self.counters[name]) for name in (
            'h2d_bytes', 'd2h_bytes', 'd2d_bytes', 'growth_d2d_bytes',
            'index_h2d_bytes', 'index_d2h_bytes', 'hit_rows', 'miss_rows',
            'synchronizations', 'growths', 'invalidations', 'seeds', 'appended_rows')}
        return dict(counts, source_decode=True, precision='int8-kv-fp16-scales-fp32-attn-gate',
                    source_pin=native.PIN, max_rows=self.max_rows, row_shape=list(self.row_shape),
                    valid_length=self.valid_length, allocated_bytes=self.allocated_bytes,
                    allocator_reserved_bytes=0 if self._pool is None else int(self._pool.total_bytes()),
                    admitted_bytes=self.budget_bytes, allocated_rows=self.max_rows)

    def invalidate(self):
        self.valid_length = 0
        self._binding = self._pending = None
        self.counters['invalidations'] += 1

    def _wait(self):
        if xp.cuda.runtime.getDevice() != self._device:
            raise ValueError('Source decode cache belongs to another CUDA device')
        if self._used:
            xp.cuda.get_current_stream().wait_event(self._done)

    def close(self):
        with xp.cuda.Device(self._device):
            if self._used:
                self._done.synchronize()
            self.cache = self._seed_k = self._seed_v = self._out = self._steps = None
            if self._pool is not None:
                self._pool.free_all_blocks()
                self._pool = None
        self.invalidate()

    def prepare(self, state, upto):
        # Existing prefill writers call this seam before changing canonical rows.
        # Do not build a stale duplicate pool from their partially committed data.
        self.invalidate()

    def commit(self, start, k, v):
        state = self._state()
        if (state is not None and self._pending == (start, k.data.ptr, v.data.ptr)
                and state.max_length == self.max_rows):
            self.valid_length = start+1
            self._binding = _binding(state)
            self._pending = None
            self.counters['appended_rows'] += 1
        else:
            self.invalidate()

    def _seed(self, state):
        self.invalidate()
        for start in range(0, state.length, self.seed_rows):
            end = min(start+self.seed_rows, state.length)
            kh = np.ascontiguousarray(state.keys[start:end])
            vh = np.ascontiguousarray(state.values[start:end])
            if (not np.isfinite(kh).all() or not np.isfinite(vh).all()
                    or np.max(np.abs(kh), initial=0) > 65504*127
                    or np.max(np.abs(vh), initial=0) > 65504*127):
                raise ValueError('Source decode canonical K/V must be finite with representable FP16 scales')
            # Fixed buffers are reused only after their append consumer finishes.
            self._seed_k[:end-start].set(kh)
            self._seed_v[:end-start].set(vh)
            native.kv_append(self._seed_k[:end-start], self._seed_v[:end-start], start, self.cache)
            xp.cuda.get_current_stream().synchronize()
            self.counters['synchronizations'] += 1
            self.counters['h2d_bytes'] += kh.nbytes+vh.nbytes
        self.valid_length = state.length
        self._binding = _binding(state)
        self.counters['seeds'] += 1

    def attend(self, state, q, qg, k, v, ids, *, validation_status=None):
        self._wait()
        try:
            if (state.max_length != self.max_rows or not 0 <= state.length < self.max_rows):
                raise ValueError('Source decode state capacity changed or exhausted')
            _track(state)
            if self._binding != _binding(state) or self.valid_length != state.length:
                self._seed(state)
            from .finite_checks_gpu import all_finite_gpu, finite_status_gpu
            if validation_status is None:
                if (not all_finite_gpu(q, qg, k, v)
                        or bool(xp.any(xp.abs(k) > 65504*127))
                        or bool(xp.any(xp.abs(v) > 65504*127))):
                    raise ValueError('Source decode Q/K/V/gate must be finite with representable FP16 scales')
            else:
                # The enclosing step checks this status before canonical commit;
                # speculative pool writes are invalidated on any failed step.
                validation_status |= finite_status_gpu(q, qg, k, v)
                validation_status |= (xp.any(xp.abs(k) > 65504*127)
                                      | xp.any(xp.abs(v) > 65504*127)).astype(xp.uint32)
            n = state.length+1
            native._array(ids, np.int32, 'source selected IDs', (min(n, 2051),))
            native.kv_append(xp.ascontiguousarray(k[None]), xp.ascontiguousarray(v[None]),
                             state.length, self.cache)
            self._steps.set(native.make_steps(state.length, 1))
            native.prompt_attn_batch(xp.ascontiguousarray(q[None]), self.cache, ids[None],
                                     self._steps, out=self._out)
            from mini_llm.external.qwen4exp_hyperconnection import _sigmoid
            gated = self._out[0] * _sigmoid(qg[:, 256:])
            if validation_status is None:
                if not all_finite_gpu(self._out, gated):
                    raise ValueError('Source decode attention and gate must be finite')
            else:
                validation_status |= finite_status_gpu(self._out, gated)
            self._pending = (state.length, k.data.ptr, v.data.ptr)
            self.counters['hit_rows'] += ids.size
            return gated
        except Exception:
            self.invalidate()
            raise
        finally:
            self._done.record()
            self._used = True


def bind(attention, state):
    """Exchange the already-admitted FP32 mirror for a bounded source pool."""
    from mini_llm.external.qwen4exp_hoststate import GPUKVCache
    old = state.gpu_kv
    if isinstance(old, SourceDecodeCache):
        if old.cache is not None and old.max_rows == state.max_length and old._state() is state:
            return old
        rows = old.admitted_rows
    elif isinstance(old, GPUKVCache):
        if old.row_shape != (2, 256):
            raise ValueError('Source decode admission requires KV row_shape=(2,256)')
        rows = old.max_rows
    else:
        raise MemoryError('Source decode attention requires an admitted GPUKVCache (set MINI_LLM_QSA_KV_GPU_MIB before opening the model)')
    if SourceDecodeCache.required_bytes(state.max_length) > rows*4096:
        raise MemoryError('Source Q8 cache plus seed workspace exceeds admitted FP32 KV bytes')
    xp.cuda.get_current_stream().synchronize()
    old.close()
    # Keep a valid admitted seam if allocation fails; never retain two pools.
    state.gpu_kv = GPUKVCache(rows, (2, 256))
    owner = SourceDecodeCache(state, rows)
    _track(state)
    state.gpu_kv = owner
    return owner


def restore_default(state):
    """A runtime flag change must not route default FP32 gather into Q8 storage."""
    old = state.gpu_kv
    if isinstance(old, SourceDecodeCache):
        from mini_llm.external.qwen4exp_hoststate import GPUKVCache
        old.close()
        state.gpu_kv = GPUKVCache(old.admitted_rows, (2, 256))
