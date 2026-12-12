"""Bounded sparse-QSA prefill with canonical causal selection and FP32 state.

MINI_LLM_QSA_SPARSE_PREFILL=0 declines explicitly (production default), 1 keeps
the legacy per-query implementation, and batched selects exact device heaps
and multi-query CUDA graph attention. Graph branches preserve singleton GEMV
and softmax reductions; pointer-batched BLAS is NOT arithmetic-equivalent.
Historical storage stays on the host, with bounded snapshots/selected unions.

MINI_LLM_QSA_PROMPT_ATTN=source requires batched mode and source geometry.
It keeps the existing causal selector but replaces FP32 attention with pinned
INT8 prompt attention + FP16 gate (then FP32 for the output projection). Each
history cell is quantized once per chunk; selected IDs read Q8 pages directly.
Source attention launches once per selection slab (normally up to 128 queries),
independent of the FP32 gathered-K/V workspace; score computation retains its
bounded tiles.
MINI_LLM_QSA_SOURCE_SCORES=1 additionally opts into native 3xTF32 batch scores
at that same query-group width. No score scaling or source indexer re-pooling
is applied; existing ggml_cpu/strata selection and tie policy are preserved
unless MINI_LLM_QSA_SOURCE_SELECT=1 explicitly opts into the pinned source radix
selector (requires source scores AND attention). It emits ascending causal cell
IDs, width 2051, with lower-cell-index threshold ties, including partial blocks.
This policy is independent of old ggml heap ties and does not mutate decoder
configuration; next decode still uses its configured policy. No heap/sort fallback.
Only that full source combination supports MINI_LLM_QSA_SOURCE_SLAB_ROWS=128
(default), 256 or 512. Score FP32 + unsorted INT32 IDs are bounded to 8 MiB;
attention temporaries have a separate conservative 64 MiB allocation bound
(512*6144*(4+2+4) = 30 MiB for FP32 attention, FP16 gate, FP32 cast). These are
per-slab allocation bounds, not a total chunk/cache or allocator-pool bound.
Score arithmetic can change selected membership relative to FP32 GEMV.
The Q8 snapshot is ephemeral: committed host K/V and current decode stay FP32.
Source mode raises rather than falling back when the FP32 history snapshot
would exceed 64 MiB (16384 cells at source geometry), or on execution errors.
"""

import math
import os
from functools import lru_cache
from collections import OrderedDict

import numpy as np

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.external import qwen4exp_hoststate as hoststate
from mini_llm.external.qwen4exp_attention import select_cells
from mini_llm.external.qwen4exp_hyperconnection import _sigmoid
from .qsa_prefill_gpu import (_rotate, _source_prompt_enabled, _validate_source_prompt,
                              _source_prompt_cache, _source_prompt_attention)


def _reference_attention(q, qg, keys, values, scale, out):
    rows, heads, dim = q.shape
    groups = heads // keys.shape[1]
    for t in range(rows):
        for h in range(heads):
            kh = h // groups
            logits = (keys[t, kh] @ q[t, h]) * xp.float32(scale)
            probability = xp.exp(logits - xp.max(logits))
            probability /= xp.sum(probability, dtype=xp.float32)
            out[t, h] = probability @ values[t, kh]
    out *= _sigmoid(qg[:, :, dim:])


def selected_attention(q, qg, keys, values, scale):
    """Reference FP32 attention over a bounded batch of selected history.

    Batched cuBLAS GEMM is intentionally not used: its reduction differs from
    the reference GEMV and can cross downstream activation-quantizer boundaries.
    CuPy's cuBLAS wrapper also disallows capture, so no graph gain is claimed.
    """
    out = xp.empty_like(q)
    _reference_attention(q, qg, keys, values, scale, out)
    return out


@lru_cache(maxsize=1)
def _gemv_library():
    import ctypes
    import ctypes.util
    library = ctypes.CDLL(ctypes.util.find_library('cublas') or 'libcublas.so')
    function = library.cublasSgemv_v2
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    function.argtypes = [pointer, integer, integer, integer, pointer, pointer,
                         integer, pointer, integer, pointer, pointer, integer]
    function.restype = integer
    return library, function


class _AttentionBatchGraph:
    """One replay dispatch; independent query branches keep singleton numerics.

    A private allocator retains captured temporary addresses. Private cuBLAS
    handles avoid changing the decoder's handle/stream. Pointer-batched SGEMV
    and multidimensional softmax have different reductions and are not used.
    """
    def __init__(self, qshape, kshape, scale):
        from cupy_backends.cuda.libs import cublas
        rows, heads, dim = qshape
        self.pool = xp.cuda.MemoryPool()
        self.handles = []
        self.streams = [xp.cuda.Stream(non_blocking=True) for _ in range(rows)]
        self.capture = xp.cuda.Stream(non_blocking=True)
        self.done = xp.cuda.Event(disable_timing=True)
        self.used = False
        self.alpha, self.beta = np.array(1, np.float32), np.array(0, np.float32)
        self.scale = np.float32(scale)
        with xp.cuda.using_allocator(self.pool.malloc):
            self.q = xp.zeros(qshape, xp.float32)
            self.qg = xp.zeros((rows, heads, dim*2), xp.float32)
            self.keys, self.values = xp.zeros(kshape, xp.float32), xp.zeros(kshape, xp.float32)
            self.logits = xp.empty((rows, heads, kshape[2]), xp.float32)
            self.output = xp.empty(qshape, xp.float32)
        xp.cuda.get_current_stream().synchronize()
        try:
            for stream in self.streams:
                handle = cublas.create()
                self.handles.append(handle)
                cublas.setStream(handle, stream.ptr)
            # Compile/reach the same GEMV and one-dimensional reduction kernels
            # before capture. Warmup and capture both use retained private slabs.
            with xp.cuda.using_allocator(self.pool.malloc):
                for row, stream in enumerate(self.streams):
                    with stream:
                        self._row(row)
                for stream in self.streams:
                    stream.synchronize()
                with self.capture:
                    _sigmoid(self.qg[:, :, dim:])
                self.capture.synchronize()
                self.capture.begin_capture()
                fork = xp.cuda.Event(disable_timing=True)
                fork.record(self.capture)
                self.joins = [xp.cuda.Event(disable_timing=True) for _ in range(rows)]
                for row, stream in enumerate(self.streams):
                    stream.wait_event(fork)
                    with stream:
                        self._row(row)
                    self.joins[row].record(stream)
                    self.capture.wait_event(self.joins[row])
                with self.capture:
                    self.output *= _sigmoid(self.qg[:, :, dim:])
                self.graph = self.capture.end_capture()
                self.fork = fork
        except Exception:
            if self.capture.is_capturing():
                try:
                    self.capture.end_capture()
                except Exception:
                    pass
            for stream in self.streams:
                stream.synchronize()
            self.close()
            raise

    def _row(self, row):
        _, gemv = _gemv_library()
        heads, dim = self.q.shape[1:]
        cells = self.keys.shape[2]
        groups = heads // self.keys.shape[1]
        handle = self.handles[row]
        for head in range(heads):
            key, value = self.keys[row, head//groups], self.values[row, head//groups]
            logits = self.logits[row, head]
            status = gemv(handle, 1, dim, cells, self.alpha.ctypes.data,
                          key.data.ptr, dim, self.q[row, head].data.ptr, 1,
                          self.beta.ctypes.data, logits.data.ptr, 1)
            if status:
                raise RuntimeError(f'QSA captured QK GEMV failed: cuBLAS status {status}')
            logits *= self.scale
            probability = xp.exp(logits - xp.max(logits))
            probability /= xp.sum(probability, dtype=xp.float32)
            status = gemv(handle, 0, dim, cells, self.alpha.ctypes.data,
                          value.data.ptr, dim, probability.data.ptr, 1,
                          self.beta.ctypes.data, self.output[row, head].data.ptr, 1)
            if status:
                raise RuntimeError(f'QSA captured PV GEMV failed: cuBLAS status {status}')

    def forward(self, q, qg, keys, values):
        self.q[...] = q
        self.qg[...] = qg
        self.keys[...] = keys
        self.values[...] = values
        self.graph.launch(xp.cuda.get_current_stream())
        output = self.output.copy()  # Never expose the next replay's scratch.
        self.done.record(xp.cuda.get_current_stream())
        self.used = True
        return output

    def close(self):
        from cupy_backends.cuda.libs import cublas
        if self.used:
            self.done.synchronize()
        for handle in self.handles:
            cublas.destroy(handle)
        self.handles.clear()
        self.graph = None
        self.pool.free_all_blocks()


# At most two shape/stream-specific owners; eviction fences borrowed operands.
_ATTENTION_GRAPHS = OrderedDict()


def clear_batched_attention_cache():
    for owner in _ATTENTION_GRAPHS.values():
        owner.close()
    _ATTENTION_GRAPHS.clear()


def selected_attention_batched(q, qg, keys, values, scale):
    """Exact singleton graph, replayed across multiple concurrent queries."""
    key = (q.device.id, xp.cuda.get_current_stream().ptr, q.shape, keys.shape, float(scale))
    if key not in _ATTENTION_GRAPHS:
        if len(_ATTENTION_GRAPHS) == 2:
            _, owner = _ATTENTION_GRAPHS.popitem(last=False)
            owner.close()
            del owner
        _ATTENTION_GRAPHS[key] = _AttentionBatchGraph(q.shape, keys.shape, scale)
    owner = _ATTENTION_GRAPHS[key]
    _ATTENTION_GRAPHS.move_to_end(key)
    return owner.forward(q, qg, keys, values)


_SELECT_SOURCE = r'''
__device__ __forceinline__ bool better(int a, int b, const float* scores, int compression, int stable) {
    float av = scores[a / compression], bv = scores[b / compression];
    return av > bv || (stable && av == bv && a < b);
}
__device__ __forceinline__ void adjust(int* heap, int hole, int value, int width,
        const float* scores, int compression, int stable) {
    int top = hole, child = hole;
    while (child < (width - 1) / 2) {
        child = 2 * (child + 1);
        if (better(heap[child], heap[child - 1], scores, compression, stable)) --child;
        heap[hole] = heap[child]; hole = child;
    }
    if (width % 2 == 0 && child == (width - 2) / 2) {
        child = 2 * (child + 1); heap[hole] = heap[child - 1]; hole = child - 1;
    }
    int parent = (hole - 1) / 2;
    while (hole > top && better(heap[parent], value, scores, compression, stable)) {
        heap[hole] = heap[parent]; hole = parent; parent = (hole - 1) / 2;
    }
    heap[hole] = value;
}
extern "C" __global__ void heap_select(const float* scores, long long* ids,
        int stride, int start, int ignored_width, int ignored_compression, int ignored_stable) {
    constexpr int width = QSA_WIDTH, compression = QSA_COMPRESSION, stable = QSA_STABLE;
    __shared__ int heap[QSA_WIDTH];
    int query = blockIdx.x, n = start + query + 1;
#if QSA_SCORE_CACHE
    __shared__ float cached_scores[QSA_SCORE_CACHE];
    for (int i = threadIdx.x; i < stride; i += blockDim.x)
        cached_scores[i] = scores[(long long)query * stride + i];
    const float* row = cached_scores;
#else
    const float* row = scores + (long long)query * stride;
#endif
    for (int i = threadIdx.x; i < width; i += blockDim.x) heap[i] = i;
    __syncthreads();
    // Same make_heap graph: independent subtrees at each depth commute.
    constexpr int last_parent = (width - 2) / 2;
    for (int first = 1 << (31 - __clz(last_parent + 1)); first; first >>= 1) {
        for (int p = first - 1 + threadIdx.x; p <= min(2*first - 2, last_parent); p += blockDim.x)
            adjust(heap, p, heap[p], width, row, compression, stable);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int i = width; i < n; ++i)
            if (better(i, heap[0], row, compression, stable)) adjust(heap, 0, i, width, row, compression, stable);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x) ids[(long long)query * width + i] = heap[i];
}
'''


@lru_cache(maxsize=16)
def _select_kernel(device, width, compression, stable, score_stride):
    with xp.cuda.Device(device):
        return xp.RawKernel(_SELECT_SOURCE, 'heap_select', options=(
            '--std=c++14', '--fmad=false', f'-DQSA_WIDTH={width}',
            f'-DQSA_COMPRESSION={compression}', f'-DQSA_STABLE={int(stable)}',
            f'-DQSA_SCORE_CACHE={score_stride if score_stride <= 4096 else 0}'))


def select_batch(block_scores, start, width, block_size, policy):
    """Exact reference heap membership, then ascending IDs; no host readback."""
    if policy not in ('ggml_cpu', 'strata') or not 2 <= width <= 4096:
        raise ValueError('Unsupported batched QSA selection contract')
    ids = xp.empty((block_scores.shape[0], width), xp.int64)
    _select_kernel(block_scores.device.id, width, block_size, policy == 'strata', block_scores.shape[1])((block_scores.shape[0],), (128,),
        (block_scores, ids, np.int32(block_scores.shape[1]), np.int32(start),
         np.int32(width), np.int32(block_size), np.int32(policy == 'strata')))
    return xp.sort(ids, axis=1)


def _stats(model, attention):
    from collections import Counter
    executor = getattr(model, 'expert_executor', None)
    if executor is not None:
        return executor.counters
    if not hasattr(attention, 'prefill_counters'):
        attention.prefill_counters = Counter()
    return attention.prefill_counters


def score_batch(iq, blocks, dead, start, block_size):
    """The existing batched 4x128 GEMV graph, broadcast across queries too."""
    dots = xp.maximum(xp.matmul(iq[:, None], blocks[None, :, :, None])[..., 0], xp.float32(0))
    scores = dots[:, :, 0].copy()
    for head in range(1, iq.shape[1]):
        scores += dots[:, :, head]
    dead_dots = xp.maximum(xp.matmul(iq[:, None], dead[None, :, None])[..., 0], xp.float32(0))
    tail_score = dead_dots[:, 0, 0].copy()
    for head in range(1, iq.shape[1]):
        tail_score += dead_dots[:, 0, head]
    n = xp.arange(start+1, start+iq.shape[0]+1, dtype=xp.int64)
    completed = n // block_size
    # One extra column covers a trailing incomplete block at chunk end.
    scores = xp.concatenate((scores, xp.zeros((iq.shape[0], 1), xp.float32)), axis=1)
    column = xp.arange(scores.shape[1])[None, :]
    return xp.where(column < completed[:, None], scores,
                    xp.where((column == completed[:, None]) & ((n % block_size)[:, None] != 0),
                             tail_score[:, None] + xp.float32(1e9), xp.float32(-np.inf)))


def _source_score_state(iq, blocks, dead, end):
    """Adapt current FP32 pooled layout, without source raw-key FP16 rounding."""
    from . import native_qsa_prefill as native
    from .finite_checks_gpu import all_finite_gpu
    if iq.ndim != 3 or iq.shape[1:] != (4, 128):
        raise ValueError('source QSA scores require index queries [T,4,128]')
    if blocks.shape != (end//4, 128) or dead.shape != (128,):
        raise ValueError('source QSA scores require completed pooled blocks and a dead key')
    # The source scorer uses d > 0 ? d : 0, which would hide input NaNs.
    if not all_finite_gpu(iq, blocks, dead):
        raise ValueError('source QSA score inputs must be finite')
    state = native.allocate_indexer(end)
    state.pooled[:len(blocks)] = blocks
    state.dead[:] = dead
    state.next_pos = end
    return state


def _source_score_batch(iq, state, start):
    """One native TC + tail launch pair, no scale, causal unwritten mask."""
    from . import native_qsa_prefill as native
    steps = native.make_steps_device(start, len(iq))
    scores = native.score_blocks(xp.ascontiguousarray(iq), state, steps,
                                 active_blocks=(start+len(iq))//4+1)
    column = xp.arange(scores.shape[1])[None, :]
    completed = steps[:, 2:3]
    active = ((column < completed) |
              ((column == completed) & (steps[:, 1:2] % 4 != 0)))
    # b > n_bid is unwritten; b == n_bid is not a cell at complete boundaries.
    return xp.where(active, scores, xp.float32(-np.inf))


def _source_select_batch(scores, start):
    """Source radix: lower-cell-index ties, NOT the configured decoder heap rule.

    Source steps count actual tail cells, so an incomplete block contributes
    only its causal remainder to the fixed 2051-cell selection. IDs are INT32
    and already ascending; no heap, sort, host readback, or fallback is needed.
    """
    from . import native_qsa_prefill as native
    return native.block_select(scores, native.make_steps_device(start, len(scores)), cap=2051)


def _source_slab_rows(score_columns, width):
    """Validated source-only request, clamped to selection/attention allocations."""
    requested = int(os.environ.get('MINI_LLM_QSA_SOURCE_SLAB_ROWS', '128'))
    # Include both native spare score columns; radix has INT32 IDs and no sort.
    selection_per_row = score_columns*4 + width*4
    # Conservative allocation bound, separate from chunk projections/Q8 history.
    attention_per_row = 24*256*(4+2+4)
    limit = min(requested, (8 << 20)//selection_per_row,
                (64 << 20)//attention_per_row)
    if limit < 1:
        raise ValueError('source QSA slab cannot fit selection/attention allocation bounds')
    return limit


def gather_batch(keys, values, ids):
    """Gather causal selections for all query rows without host ID readback."""
    return (xp.ascontiguousarray(keys[ids].transpose(0, 2, 1, 3)),
            xp.ascontiguousarray(values[ids].transpose(0, 2, 1, 3)))


def _try_batched(model, layer, attention, hidden, state, counters):
    from mini_llm.external.qwen4exp_prefill import _project, _project_singletons
    from .finite_checks_gpu import all_finite_gpu
    c, rows, start = attention.config, hidden.shape[0], state.length
    end, width = start+rows, c.index_topk+c.block_size-1
    names = dict(query_gate='attn_q', key='attn_k', value='attn_v',
                 index_key='indexer.k_proj', index_query='indexer.q_proj', output='attn_output')
    def project(name, value):
        return _project(model, attention.projections[name][0], f'blk.{layer}.{names[name]}.weight', value)
    qg = project('query_gate', hidden).reshape(rows, c.n_q_heads, 2*c.head_dim)
    raw_k = project('key', hidden).reshape(rows, c.n_kv_heads, c.head_dim)
    v = project('value', hidden).reshape(rows, c.n_kv_heads, c.head_dim)
    raw = project('index_key', hidden)
    index_projection = attention.projections['index_query'][0]
    name = f'blk.{layer}.indexer.q_proj.weight'
    packed = getattr(getattr(model, 'weights', None), 'device', {}).get(name)
    packed = packed if packed is not None else getattr(index_projection, 'packed_device_weight', None)
    if packed is not None:
        raw_iq = project('index_query', hidden)
    else:
        raw_iq = _project_singletons(model, index_projection, name, hidden)
        if (not getattr(index_projection, 'native_gemv', False)
                and not (getattr(model, '_source_prefill_dense_workspace', None) is not None
                         and os.environ.get('MINI_LLM_PREFILL_BF16_BATCH') == '1')):
            counters['qsa_prefill_index_projection_reference_rows'] += rows
    raw_iq = raw_iq.reshape(rows, c.index_heads, c.index_dim)
    positions = xp.arange(start, end, dtype=xp.int64)
    q = _rotate(attention, attention.norms[0].forward(qg[..., :c.head_dim]), positions, end)
    k = _rotate(attention, attention.norms[1].forward(raw_k), positions, end)
    iq = _rotate(attention, attention.norms[2].forward(raw_iq), positions, end)
    first_block, last_block = start//c.block_size, end//c.block_size
    pooled = None
    if last_block > first_block:
        old = xp.asarray(state.raw_index[first_block*c.block_size:start])
        counters['qsa_prefill_h2d_bytes'] += int(old.nbytes)
        pool_rows = xp.concatenate((old, raw))[:(last_block-first_block)*c.block_size]
        pool_rows = pool_rows.reshape(-1, c.block_size, c.index_dim)
        pooled = pool_rows[:, 0].copy()
        for index in range(1, c.block_size):
            pooled += pool_rows[:, index]
        pooled *= xp.float32(1/c.block_size)
        pooled = _rotate(attention, attention.norms[3].forward(pooled),
                         xp.arange(first_block, last_block, dtype=xp.int64)*c.block_size, end)
    blocks = (state.pooled[:last_block] if pooled is None else
              xp.concatenate((state.pooled[:first_block], pooled)))
    dead = state.dead_index
    if dead is None:
        dead = attention.norms[3].forward(xp.asarray(state.raw_index[0]))
        counters['qsa_prefill_h2d_bytes'] += c.index_dim*4
    # For short active histories retain/upload each canonical row once, not
    # once per query. Larger histories use bounded selected unions per batch.
    snapshot = end*c.n_kv_heads*c.head_dim*4*2 <= 64 << 20
    source_prompt = _source_prompt_enabled()
    if source_prompt and not snapshot:
        raise ValueError('source QSA prompt attention requires a history snapshot <= 64 MiB')
    source_k = source_v = None
    cached = state.staged_prefix_length
    cache = getattr(state, 'gpu_kv', None)
    if cache is not None and os.environ.get('MINI_LLM_QSA_KV_GPU_ACTIVE', '1') == '1':
        hoststate.gpu_kv_prepare(state, start)
        cached = max(cached, cache.valid_length)
    else:
        cache = None
    if snapshot:
        source_k = xp.empty((end, c.n_kv_heads, c.head_dim), xp.float32)
        source_v = xp.empty_like(source_k)
        resident_k = cache.keys if cache is not None and cache.valid_length == cached else state.staged_keys
        resident_v = cache.values if cache is not None and cache.valid_length == cached else state.staged_values
        for source, staged, current, target in ((state.keys, resident_k, k, source_k),
                                               (state.values, resident_v, v, source_v)):
            target[:cached] = staged[:cached]
            target[cached:start] = xp.asarray(source[cached:start])
            target[start:] = current
        counters['qsa_prefill_h2d_bytes'] += (start-cached)*c.n_kv_heads*c.head_dim*4*2
        counters['qsa_prefill_resident_kv_bytes_reused'] += cached*c.n_kv_heads*c.head_dim*4*2
    source_scores = os.environ.get('MINI_LLM_QSA_SOURCE_SCORES', '0') == '1'
    source_select = os.environ.get('MINI_LLM_QSA_SOURCE_SELECT', '0') == '1'
    score_state = _source_score_state(iq, blocks, dead, end) if source_scores else None
    prompt_cache = _source_prompt_cache(source_k, source_v) if source_prompt else None
    if source_prompt:
        counters['qsa_prefill_source_quantized_cells'] += end
    per_query = 4*width*c.n_kv_heads*c.head_dim*4
    batch_rows = min(16, max(1, (64 << 20)//per_query),
                     max(1, (32 << 20)//max(1, blocks.shape[0]*c.index_dim*4)))
    scale = c.attention_scale if c.attention_scale is not None else 1/math.sqrt(c.head_dim)
    output = xp.empty((rows, c.n_q_heads, c.head_dim), xp.float32)
    valid_scores = xp.array(True)
    # Each heap owns one query. Its launch need not be limited to the few
    # queries whose full selected K/V rows fit in the attention workspace.
    selection_rows = batch_rows
    if source_prompt and source_scores and source_select:
        selection_rows = _source_slab_rows(score_state.pooled.shape[0], width)
    elif source_prompt or os.environ.get('MINI_LLM_QSA_WIDE_SELECT') == '1':
        bytes_per_row = (blocks.shape[0]+1)*4 + width*16  # scores, IDs and sorted IDs
        limit = min(128, (8 << 20)//bytes_per_row)
        selection_rows = (max(1, limit) if source_prompt else
                          max(1, limit//batch_rows)*batch_rows)
    query_rows = selection_rows if source_prompt else batch_rows
    for begin in range(0, rows, query_rows):
        stop = min(rows, begin+batch_rows)
        if begin % selection_rows == 0:
            group_end = min(rows, begin+selection_rows)
            if source_scores:
                scores = _source_score_batch(iq[begin:group_end], score_state, start+begin)
                valid_scores &= ~xp.any(xp.isposinf(scores))
                counters['qsa_prefill_source_score_batches'] += 1
                counters['qsa_prefill_source_score_rows'] += group_end-begin
            else:
                scores = score_batch(iq[begin:stop], blocks, dead, start+begin, c.block_size)
            if not source_scores and group_end > stop:
                slab = xp.empty((group_end-begin, scores.shape[1]), xp.float32)
                slab[:stop-begin] = scores
                for sub in range(stop, group_end, batch_rows):
                    end_sub = min(group_end, sub+batch_rows)
                    slab[sub-begin:end_sub-begin] = score_batch(
                        iq[sub:end_sub], blocks, dead, start+sub, c.block_size)
                scores = slab
            valid_scores &= ~xp.any(xp.isnan(scores))
            if source_select:
                group_ids = _source_select_batch(scores, start+begin)
                counters['qsa_prefill_source_selection_batches'] += 1
                counters['qsa_prefill_source_selection_rows'] += group_end-begin
            else:
                group_ids = select_batch(scores, start+begin, width, c.block_size, c.tie_policy)
            counters['qsa_prefill_selection_batches'] += 1
        if source_prompt:
            output[begin:group_end] = _source_prompt_attention(
                q[begin:group_end], qg[begin:group_end], prompt_cache, group_ids, start+begin)
            counters['qsa_prefill_source_attention_batches'] += 1
            continue
        offset = begin % selection_rows
        ids = group_ids[offset:offset+stop-begin] if selection_rows != batch_rows else group_ids
        if snapshot:
            selected_k, selected_v = gather_batch(source_k, source_v, ids)
        else:
            old_ids = asnumpy(xp.unique(ids[ids < start]))
            old_k, old_v = xp.asarray(state.keys[old_ids]), xp.asarray(state.values[old_ids])
            counters['qsa_prefill_selection_batch_readbacks'] += 1
            counters['qsa_prefill_h2d_bytes'] += int(old_k.nbytes+old_v.nbytes)
            mapped = xp.where(ids < start, xp.searchsorted(xp.asarray(old_ids), ids), len(old_ids)+ids-start)
            selected_k, selected_v = gather_batch(xp.concatenate((old_k, k)), xp.concatenate((old_v, v)), mapped)
        output[begin:stop] = selected_attention_batched(q[begin:stop], qg[begin:stop], selected_k, selected_v, scale)
        counters['qsa_prefill_attention_graph_batches'] += 1
    result = project('output', output.reshape(rows, -1))
    if (not all_finite_gpu(hidden, qg, raw_k, v, raw, raw_iq, q, k)
            or not all_finite_gpu(iq, result) or not bool(valid_scores)
            or (pooled is not None and not all_finite_gpu(pooled))):
        raise ValueError('QSA hidden, scores and projections must be finite')
    kh, vh, rh = (asnumpy(a).copy() for a in (k, v, raw))
    counters['qsa_prefill_d2h_bytes'] += int(k.nbytes+v.nbytes+raw.nbytes)
    if snapshot:
        cached = min(end, state.staged_keys.shape[0])
        state.staged_keys[:cached] = source_k[:cached]
        state.staged_values[:cached] = source_v[:cached]
    if pooled is not None:
        state.pooled[first_block:last_block] = pooled
    xp.cuda.get_current_stream().synchronize()
    state.keys[start:end], state.values[start:end], state.raw_index[start:end] = kh, vh, rh
    hoststate.gpu_kv_commit(state, start, k, v)
    state.dead_index, state.staged_prefix_length, state.length = dead, cached, end
    counters['qsa_prefill_sparse_batched_calls'] += 1
    counters['qsa_prefill_sparse_batched_rows'] += rows
    return result


def try_sparse_qsa_chunk(model, layer, attention, hidden, state):
    counters = _stats(model, attention)
    counters['qsa_prefill_sparse_attempts'] += 1
    policy = os.environ.get('MINI_LLM_QSA_SPARSE_PREFILL', '0')
    source = _source_prompt_enabled()
    if source:
        _validate_source_prompt(attention, state)
        if policy != 'batched':
            raise ValueError('source QSA prompt attention requires MINI_LLM_QSA_SPARSE_PREFILL=batched')
    if policy == '0':
        counters['qsa_prefill_sparse_disabled'] += 1
        return None
    if policy not in ('1', 'batched'):
        counters['qsa_prefill_sparse_configuration_errors'] += 1
        raise ValueError('MINI_LLM_QSA_SPARSE_PREFILL must be 0, 1, or batched')
    c = attention.config
    rows = hidden.shape[0]
    start, end = state.length, state.length + rows
    width = c.index_topk + c.block_size - 1
    if BACKEND_NAME != 'cupy':
        counters['qsa_prefill_sparse_unsupported_backend'] += 1
        return None
    if state.qsa_state_storage != 'host' or not attention.fast_decode:
        counters['qsa_prefill_sparse_unsupported_state'] += 1
        return None
    if start < width or rows < 1:
        counters['qsa_prefill_sparse_unsupported_position'] += 1
        return None
    attention._state(state)
    if end > state.max_length:
        counters['qsa_prefill_sparse_capacity_errors'] += 1
        raise ValueError('QSA cache capacity exceeded')
    if policy == 'batched':
        if (xp.cuda.runtime.is_hip or c.head_dim != 256 or c.n_q_heads > 24
                or not 2 <= width <= 4096):
            counters['qsa_prefill_sparse_unsupported_geometry'] += 1
            return None
        if 4*width*c.n_kv_heads*c.head_dim*4 > 64 << 20:
            counters['qsa_prefill_sparse_resource_limit'] += 1
            return None
        try:
            return _try_batched(model, layer, attention, hidden, state, counters)
        except (MemoryError, xp.cuda.memory.OutOfMemoryError):
            counters['qsa_prefill_sparse_resource_errors'] += 1
            raise
        except ValueError:
            counters['qsa_prefill_sparse_validation_errors'] += 1
            raise
        except Exception:
            # Includes CUDA launch/capture/compile and cuBLAS status failures.
            # Never turn an actual execution error into a reference fallback.
            counters['qsa_prefill_sparse_execution_errors'] += 1
            raise
    # Bound selected K/V plus worst-case union staging to roughly 64 MiB.
    per_query_bytes = 4 * width * c.n_kv_heads * c.head_dim * 4
    batch_rows = max(1, min(16, (64 << 20) // per_query_bytes))
    from mini_llm.external.qwen4exp_prefill import _project
    from .finite_checks_gpu import all_finite_gpu
    names = dict(query_gate='attn_q', key='attn_k', value='attn_v',
                 index_key='indexer.k_proj', index_query='indexer.q_proj',
                 output='attn_output')
    def project(name, value):
        return _project(model, attention.projections[name][0],
                        f'blk.{layer}.{names[name]}.weight', value)
    qg = project('query_gate', hidden).reshape(rows, c.n_q_heads, 2*c.head_dim)
    raw_k = project('key', hidden).reshape(rows, c.n_kv_heads, c.head_dim)
    v = project('value', hidden).reshape(rows, c.n_kv_heads, c.head_dim)
    raw = project('index_key', hidden)
    # Dense index-query GEMM changes FP32 reduction order relative to vector
    # projection. Tiny score changes can alter exact top-k membership and later
    # MoE routes; retain that vector graph even when other projections batch.
    raw_iq = xp.stack([attention._project('index_query', row, check_finite=False)
                       for row in hidden]).reshape(rows, c.index_heads, c.index_dim)
    positions = xp.arange(start, end, dtype=xp.int64)
    q = _rotate(attention, attention.norms[0].forward(qg[..., :c.head_dim]), positions, end)
    k = _rotate(attention, attention.norms[1].forward(raw_k), positions, end)
    iq = _rotate(attention, attention.norms[2].forward(raw_iq), positions, end)
    first_block, last_block = start // c.block_size, end // c.block_size
    pooled = None
    blocks = state.pooled[:last_block].copy()
    if last_block > first_block:
        old = hoststate.upload(state.raw_index[first_block*c.block_size:start])
        pool_rows = xp.concatenate((old, raw), axis=0)
        pool_rows = pool_rows[:(last_block-first_block)*c.block_size].reshape(
            -1, c.block_size, c.index_dim)
        pooled = pool_rows[:, 0].copy()
        for j in range(1, c.block_size):
            pooled += pool_rows[:, j]
        pooled *= xp.float32(1/c.block_size)
        pooled = _rotate(attention, attention.norms[3].forward(pooled),
                         xp.arange(first_block, last_block, dtype=xp.int64)*c.block_size, end)
        blocks[first_block:] = pooled
    dead = (state.dead_index if state.dead_index is not None else
            attention.norms[3].forward(hoststate.upload(state.raw_index[0])))
    scale = c.attention_scale if c.attention_scale is not None else 1/math.sqrt(c.head_dim)
    output = xp.empty((rows, c.n_q_heads, c.head_dim), xp.float32)
    for begin in range(0, rows, batch_rows):
        stop = min(rows, begin + batch_rows)
        selections = []
        for i in range(begin, stop):
            n = start + i + 1
            completed, tail = divmod(n, c.block_size)
            scores = hoststate.block_scores(iq[i], blocks, completed, tail, dead, None)
            scores = xp.repeat(scores, c.block_size)[:n]
            scores[completed*c.block_size:] += xp.float32(1e9)
            selections.append(asnumpy(select_cells(scores, width, c.tie_policy)))
        ids = np.stack(selections)
        # Upload each historical cell only once per batch, even if all queries
        # select it. Current-chunk cells are read directly from projected K/V.
        old_ids = np.unique(ids[ids < start])
        old_count = len(old_ids)
        old_k = hoststate.upload(state.keys[old_ids])
        old_v = hoststate.upload(state.values[old_ids])
        source_k = xp.concatenate((old_k, k[:stop]), axis=0)
        source_v = xp.concatenate((old_v, v[:stop]), axis=0)
        mapped = np.where(ids < start, np.searchsorted(old_ids, ids), old_count + ids-start)
        device_ids = xp.asarray(mapped)
        selected_k = xp.ascontiguousarray(source_k[device_ids].transpose(0, 2, 1, 3))
        selected_v = xp.ascontiguousarray(source_v[device_ids].transpose(0, 2, 1, 3))
        output[begin:stop] = selected_attention(q[begin:stop], qg[begin:stop],
                                              selected_k, selected_v, scale)
    result = project('output', output.reshape(rows, -1))
    if (not all_finite_gpu(hidden, qg, raw_k, v, raw, raw_iq, q, k)
            or not all_finite_gpu(iq, result)
            or (pooled is not None and not all_finite_gpu(pooled))):
        raise ValueError('QSA hidden and projections must be finite')
    kh, vh, rh = (asnumpy(a).copy() for a in (k, v, raw))
    if pooled is not None:
        state.pooled[first_block:last_block] = pooled
    xp.cuda.get_current_stream().synchronize()
    state.keys[start:end], state.values[start:end], state.raw_index[start:end] = kh, vh, rh
    state.dead_index = dead
    state.staged_prefix_length = 0
    state.length = end
    counters['qsa_prefill_sparse_legacy_calls'] += 1
    counters['qsa_prefill_sparse_legacy_rows'] += rows
    return result
