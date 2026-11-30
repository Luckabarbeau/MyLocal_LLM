"""Opt-in direct-pool singleton attention with explicit source kernel selection.

Arithmetic: existing decoder FP32 norm/RoPE -> source INT8 K/V (FP16 scales
per 64) -> FP32 attention -> existing FP32 sigmoid gate. Not FP32-KV equivalent.
MINI_LLM_QSA_DECODE_KERNEL=prompt (default) retains the 712fec6 pinned prefill
singleton port; splitk uses source_qsa_decode_kernel, distinct c775728 source.
Both ports preserve their MIT notices. Kernel mode is sampled at cache creation;
bind rebuilds on mode changes. Different reductions need not agree bitwise.
No engine linkage or history truncation. Prefix hits do not read IDs on host;
overflow reads selected IDs and stages their canonical pages into bounded Q8 slots.

The pool REPLACES the state's admitted FP32 GPUKVCache, using at most that
cache's reserved bytes, including fixed seed workspace and logical page table.
Logical max_length is independent of physical prefix capacity. This does not
extend the separate 16384-cell source prompt-helper limit. Canonical FP32 host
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
from . import source_qsa_decode_kernel as splitk


def _kernel_mode(value=None):
    mode = os.environ.get('MINI_LLM_QSA_DECODE_KERNEL', 'prompt') if value is None else value
    if mode not in ('prompt', 'splitk'):
        raise ValueError('MINI_LLM_QSA_DECODE_KERNEL must be prompt or splitk')
    return mode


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
    _kernel_mode()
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
    def required_bytes(capacity, kernel_mode=None):
        mode = _kernel_mode(kernel_mode)
        pages = (capacity + 3)//4
        # Four source arrays, page table, two seed buffers, output and steps.
        base = pages*(4*2*(256*2 + 4*2*2) + 4) + 2*256*2*256*4 + 24*256*4 + 16
        return base + (splitk.scratch_floats()*4 if mode == 'splitk' else 0)

    @staticmethod
    def _allocation_bytes(logical_pages, physical_pages, kernel_mode):
        # CuPy's device pool rounds each allocation to 512 bytes. Charge both
        # logical attention mapping and physical identity append mapping.
        sizes = [physical_pages*2048]*2 + [physical_pages*64]*2
        sizes += [logical_pages*4, physical_pages*4, 524288, 524288, 24576, 16]
        if kernel_mode == 'splitk':
            sizes.append(splitk.scratch_floats()*4)
        return sum((size+511)//512*512 for size in sizes)

    @classmethod
    def physical_capacity(cls, logical_capacity, budget_bytes, kernel_mode=None):
        mode = _kernel_mode(kernel_mode)
        pages = (logical_capacity+3)//4
        low, high = 0, pages
        while low < high:
            mid = (low+high+1)//2
            if cls._allocation_bytes(pages, mid, mode) <= budget_bytes:
                low = mid
            else:
                high = mid-1
        # A selection has at most 2051 cells, hence at most 2051 pages.
        if low < min(pages, 2051):
            raise MemoryError('Source Q8 selected-page workspace exceeds admitted FP32 KV bytes')
        return low*4

    def __init__(self, state, admitted_rows, *, kernel_mode=None):
        self.kernel_mode = _kernel_mode(kernel_mode)
        self.budget_bytes = int(admitted_rows)*2*2*256*4
        self.admitted_rows = admitted_rows
        self.max_rows = state.max_length
        self.row_shape = (2, 256)
        self.valid_length = 0
        self.counters = Counter()
        self.cache = self._seed_k = self._seed_v = self._out = self._steps = self._scratch = None
        self._pool = None
        self._physical_table = None
        self.allocated_rows = 0
        self._mode = 'prefix'
        self._state = weakref.ref(state)
        self._binding = None
        self._pending = None
        self._device = xp.cuda.runtime.getDevice()
        self._done = xp.cuda.Event(disable_timing=True)
        self._used = False
        self.physical_rows = self.physical_capacity(self.max_rows, self.budget_bytes, self.kernel_mode)
        if xp.cuda.get_current_stream().is_capturing():
            raise RuntimeError('Source decode cache cannot allocate during CUDA capture')
        try:
            self._pool = xp.cuda.MemoryPool()
            self._pool.set_limit(size=self.budget_bytes//512*512)
            with xp.cuda.using_allocator(self._pool.malloc):
                self._seed_k = xp.empty((self.seed_rows, 2, 256), xp.float32)
                self._seed_v = xp.empty_like(self._seed_k)
                self._out = xp.empty((1, 24, 256), xp.float32)
                self._steps = xp.empty((1, 4), xp.int32)
                if self.kernel_mode == 'splitk':
                    self._scratch = xp.empty(splitk.scratch_floats(), xp.float32)
            self._resize(min(self.physical_rows, ((min(self.max_rows, state.length+256)+3)//4)*4))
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
            'synchronizations', 'growths', 'invalidations', 'seeds', 'appended_rows',
            'fallback_calls', 'fallback_pages', 'fallback_rows')}
        precision = ('int8-kv-fp16-scales-fp32-splitk-attn-gate' if self.kernel_mode == 'splitk'
                     else 'int8-kv-fp16-scales-fp32-attn-gate')
        return dict(counts, source_decode=True, precision=precision, kernel_mode=self.kernel_mode,
                    source_pin=splitk.SOURCE_PIN if self.kernel_mode == 'splitk' else native.PIN,
                    kv_source_pin=native.PIN,
                    scratch_bytes=0 if self._scratch is None else int(self._scratch.nbytes),
                    max_rows=self.max_rows, row_shape=list(self.row_shape),
                    valid_length=self.valid_length, allocated_bytes=self.allocated_bytes,
                    allocator_reserved_bytes=0 if self._pool is None else int(self._pool.total_bytes()),
                    admitted_bytes=self.budget_bytes, allocated_rows=self.allocated_rows,
                    logical_capacity=self.max_rows, physical_capacity_rows=self.physical_rows,
                    cache_mode=self._mode,
                    selected_id_readback=self.counters['fallback_calls'] > 0)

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
            self.cache = self._seed_k = self._seed_v = self._out = self._steps = self._scratch = None
            self._physical_table = None
            self.allocated_rows = 0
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
            self.valid_length = start+1 if self._mode == 'prefix' else 0
            self._binding = _binding(state)
            self._pending = None
            self.counters['appended_rows'] += 1
        else:
            self.invalidate()

    def _resize(self, rows):
        if self.cache is not None and rows <= self.allocated_rows:
            return
        # Reclaim the old arrays before allocation; canonical host state is the
        # backup, so growth never needs a second live Q8 pool or D2D copy.
        xp.cuda.get_current_stream().synchronize()
        self.counters['synchronizations'] += 1
        self.cache = self._physical_table = None
        self.allocated_rows = 0
        self.invalidate()
        self._pool.free_all_blocks()
        try:
            with xp.cuda.using_allocator(self._pool.malloc):
                table = xp.empty((self.max_rows+3)//4, xp.int32)
                self.cache = native.allocate_cache(rows//4, page_table=table)
                self._physical_table = xp.arange(rows//4, dtype=xp.int32)
            self.allocated_rows = rows
            self._prefix_mapping()
            if self._pool.total_bytes() > self.budget_bytes:
                raise MemoryError('Source Q8 allocator reservation exceeds admitted KV bytes')
        except Exception:
            self.cache = self._physical_table = None
            self._pool.free_all_blocks()
            raise
        self.counters['growths'] += 1

    def _prefix_mapping(self):
        self.cache.page_table.fill(-1)
        self.cache.page_table[:self.allocated_rows//4] = self._physical_table
        self._mode = 'prefix'

    @staticmethod
    def _check_canonical(kh, vh):
        if (not np.isfinite(kh).all() or not np.isfinite(vh).all()
                or np.max(np.abs(kh), initial=0) > 65504*127
                or np.max(np.abs(vh), initial=0) > 65504*127):
            raise ValueError('Source decode canonical K/V must be finite with representable FP16 scales')

    def _seed(self, state):
        if state.length > self.allocated_rows:
            raise ValueError('Source decode prefix exceeds physical allocation')
        self.invalidate()
        self._prefix_mapping()
        for start in range(0, state.length, self.seed_rows):
            end = min(start+self.seed_rows, state.length)
            kh = np.ascontiguousarray(state.keys[start:end])
            vh = np.ascontiguousarray(state.values[start:end])
            self._check_canonical(kh, vh)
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

    def _selected_pages(self, state, k, v, ids):
        selected = xp.asnumpy(ids)
        self.counters['index_d2h_bytes'] += int(selected.nbytes)
        self.counters['synchronizations'] += 1
        if (np.any(selected < 0) or np.any(selected > state.length)
                or np.any(selected[1:] <= selected[:-1])):
            raise ValueError('Source decode selection must be distinct ascending causal IDs')
        pages = np.unique(selected//4)
        if pages.size*4 > self.allocated_rows:
            self._resize(min(self.physical_rows, max(pages.size*4, self.allocated_rows*2)))
        self.invalidate()
        self._mode = 'selected'
        # Quantize packed physical pages through identity addressing; attention
        # retains the original logical IDs/steps through the separate mapping.
        physical = native.Q8Cache(self.cache.k, self.cache.v, self.cache.k_scale,
                                 self.cache.v_scale, self._physical_table)
        rows = (pages[:, None]*4 + np.arange(4)).reshape(-1)
        for start in range(0, rows.size, self.seed_rows):
            logical = rows[start:start+self.seed_rows]
            old = logical < state.length
            kh = np.zeros((logical.size, 2, 256), np.float32)
            vh = np.zeros_like(kh)
            kh[old], vh[old] = state.keys[logical[old]], state.values[logical[old]]
            self._check_canonical(kh, vh)
            self._seed_k[:logical.size].set(kh)
            self._seed_v[:logical.size].set(vh)
            current = np.flatnonzero(logical == state.length)
            if current.size:
                j = int(current[0])
                self._seed_k[j], self._seed_v[j] = k, v
                self.counters['d2d_bytes'] += k.nbytes+v.nbytes
            native.kv_append(self._seed_k[:logical.size], self._seed_v[:logical.size], start, physical)
            xp.cuda.get_current_stream().synchronize()
            self.counters['synchronizations'] += 1
            self.counters['h2d_bytes'] += kh.nbytes+vh.nbytes
        mapping = np.full(self.cache.page_table.size, -1, np.int32)
        mapping[pages] = np.arange(pages.size, dtype=np.int32)
        self.cache.page_table.set(mapping)
        # Keep pageable mapping storage alive until its DMA has completed.
        xp.cuda.get_current_stream().synchronize()
        self.counters['synchronizations'] += 1
        self.counters['index_h2d_bytes'] += mapping.nbytes
        self.counters['fallback_calls'] += 1
        self.counters['fallback_pages'] += pages.size
        self.counters['fallback_rows'] += ids.size
        self.counters['miss_rows'] += ids.size
        self.counters['seeds'] += 1

    def attend(self, state, q, qg, k, v, ids, *, validation_status=None):
        if xp.cuda.get_current_stream().is_capturing():
            self.invalidate()
            raise RuntimeError('Source decode cache cannot run during CUDA capture')
        self._wait()
        try:
            if (state.max_length != self.max_rows or not 0 <= state.length < self.max_rows):
                raise ValueError('Source decode state capacity changed or exhausted')
            _track(state)
            n = state.length+1
            native._array(ids, np.int32, 'source selected IDs', (min(n, 2051),))
            prefix = n <= self.physical_rows
            if prefix:
                target = min(self.physical_rows, ((min(self.max_rows, n+256)+3)//4)*4)
                if n > self.allocated_rows:
                    self._resize(target)
                if (self._mode != 'prefix' or self._binding != _binding(state)
                        or self.valid_length != state.length):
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
            if prefix:
                native.kv_append(xp.ascontiguousarray(k[None]), xp.ascontiguousarray(v[None]),
                                 state.length, self.cache)
            else:
                self._selected_pages(state, k, v, ids)
            self._steps.set(native.make_steps(state.length, 1))
            if self.kernel_mode == 'splitk':
                splitk.decode_attn(xp.ascontiguousarray(q), self.cache, ids, self._steps[0],
                                   scratch=self._scratch, out=self._out[0])
            else:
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
            if prefix:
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
    mode = _kernel_mode()
    old = state.gpu_kv
    if isinstance(old, SourceDecodeCache):
        if (old.cache is not None and old.max_rows == state.max_length
                and old._state() is state and old.kernel_mode == mode):
            return old
        rows = old.admitted_rows
    elif isinstance(old, GPUKVCache):
        if old.row_shape != (2, 256):
            raise ValueError('Source decode admission requires KV row_shape=(2,256)')
        rows = old.max_rows
    else:
        raise MemoryError('Source decode attention requires an admitted GPUKVCache (set MINI_LLM_QSA_KV_GPU_MIB before opening the model)')
    SourceDecodeCache.physical_capacity(state.max_length, rows*4096, mode)
    if xp.cuda.get_current_stream().is_capturing():
        raise RuntimeError('Source decode cache cannot bind during CUDA capture')
    xp.cuda.get_current_stream().synchronize()
    old.close()
    # Keep a valid admitted seam if allocation fails; never retain two pools.
    state.gpu_kv = GPUKVCache(rows, (2, 256))
    owner = SourceDecodeCache(state, rows, kernel_mode=mode)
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
