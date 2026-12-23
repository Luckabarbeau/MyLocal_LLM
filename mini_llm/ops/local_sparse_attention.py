"""Model D attention: independent local and fixed-phase sparse heads, no pooling."""

from dataclasses import dataclass
import math
from operator import index
import os

from ..backend import BACKEND_NAME, RandomStream, is_bfloat16_dtype, is_low_precision_dtype, resolve_dtype, xp
from ..init import matrix_parameter
from .attention import (
    _fused_packed_qkv_rope_forward_bf16, _prepare_inverse_rope_pack_tiles, softmax_forward,
)
from .dual_resolution_attention import _add_parameter_grad, _linear_forward, _work_array
from .rope import (
    PreparedRoPEPositions, _fused_rope_backward_enabled, get_rope_cos_sin,
    prepare_rope_positions, rope_backward, rope_forward,
)
from .sparse_stride_history_0102z import sparse_backward, sparse_forward


class _DecodeKV:
    """Grow on demand; a full local store overwrites its oldest entry."""

    def __init__(self, limit=None):
        self.limit = limit
        self.count = 0
        self.k = self.v = None

    def load_prefix(self, k, v):
        """Seed the ring in the same physical slots as successive appends."""
        length = k.shape[1]
        if not length:
            return
        self.count = min(length, self.limit or length)
        capacity = 1 << (self.count - 1).bit_length()
        if self.limit is not None:
            capacity = min(capacity, self.limit)
        shape = (k.shape[0], capacity, *k.shape[2:])
        self.k = xp.empty(shape, dtype=k.dtype)
        self.v = xp.empty(shape, dtype=v.dtype)
        # A wrapped ring's oldest entry belongs at length % limit.
        split = length % self.count
        for dst, src in ((self.k, k), (self.v, v)):
            dst[:, split:self.count] = src[:, length - self.count:length - split]
            if split:
                dst[:, :split] = src[:, -split:]

    def append(self, k, v, position):
        if self.limit is not None and self.count == self.limit:
            slot = position % self.limit
        else:
            slot = self.count
            capacity = 0 if self.k is None else self.k.shape[1]
            if slot == capacity:
                capacity = max(1, capacity * 2)
                if self.limit is not None:
                    capacity = min(capacity, self.limit)
                shape = (k.shape[0], capacity, *k.shape[1:])
                new_k = xp.empty(shape, dtype=k.dtype)
                new_v = xp.empty(shape, dtype=v.dtype)
                if self.count:
                    new_k[:, :self.count] = self.k
                    new_v[:, :self.count] = self.v
                self.k, self.v = new_k, new_v
            self.count += 1
        self.k[:, slot] = k
        self.v[:, slot] = v


class _BranchKV(_DecodeKV):
    """A private suffix over a batch-one, read-only physical KV ring."""

    def __init__(self, prefix, start):
        super().__init__(prefix.limit)
        self.prefix = prefix
        self.start = start

    def append(self, k, v, position):
        super().append(k, v, position - self.start)

    def context(self, q, scale):
        base = self.prefix
        retained = base.count if self.limit is None else min(base.count, self.limit - self.count)
        keys = _work_array(self.k[:, :self.count]).transpose(0, 2, 3, 1) if self.count else None
        query = _work_array(q)[:, :, None, :]
        if not retained:
            values = _work_array(self.v[:, :self.count]).transpose(0, 2, 1, 3)
            return (softmax_forward((query @ keys) * scale, axis=-1) @ values)[:, :, 0]
        # Only scores are batched across the shared history. Mask the evicted
        # slots in physical order, including wraparound at the ring boundary.
        scores = query @ _work_array(base.k[:, :base.count]).transpose(0, 2, 3, 1)
        removed = base.count - retained
        if removed:
            first = (self.start - base.count) % self.limit
            scores[..., first:first + removed] = -xp.inf
            if first + removed > base.count:
                scores[..., :first + removed - base.count] = -xp.inf
        if self.count:
            scores = xp.concatenate((scores, query @ keys), axis=-1)
        probs = softmax_forward(scores * scale, axis=-1)
        result = probs[..., :base.count] @ _work_array(base.v[:, :base.count]).transpose(0, 2, 1, 3)
        if self.count:
            result += probs[..., base.count:] @ _work_array(self.v[:, :self.count]).transpose(0, 2, 1, 3)
        return result[:, :, 0]


@dataclass
class LocalSparseDecodeCache:
    """Mutable per-stream state, owned by the operator that created it."""

    owner: object
    batch: int
    next_position: int
    local: tuple
    sparse: tuple

    disposable: bool = False

    def fork(self, batch, *, disposable=False):
        if self.batch != 1:
            raise ValueError('speculative history must be a single committed row')
        return LocalSparseDecodeCache(
            self.owner, batch, self.next_position,
            tuple(_BranchKV(s, self.next_position) for s in self.local),
            tuple(_BranchKV(s, self.next_position) for s in self.sparse), disposable=disposable)


class LocalSparseAttention:
    """Packed Q/K/V projection, RoPE, per-head attention, and one output projection.

    Leading local heads use the configured long/short windows. The last
    ``len(sparse_phases)`` heads use only causal keys at packed tensor indices
    ``phase + j * stride``. Both branches mask by document; position IDs affect
    RoPE only. All query heads have independent K/V weights, and the caller
    owns the residual addition.
    """

    def __init__(
        self, d_model, n_q_heads, n_kv_heads, d_head, input_std, output_std,
        rope_base=10_000.0, rng=None, name="local_sparse_attention", dtype="float32",
        dual_resolution_config=None, sparse_phases=(0, 5, 10),
    ):
        self.d_model, self.n_q_heads, self.n_kv_heads, self.d_head = map(
            index, (d_model, n_q_heads, n_kv_heads, d_head)
        )
        if self.d_head <= 0 or self.d_head % 2 or self.n_q_heads <= 0:
            raise ValueError("attention needs a positive head count and positive even d_head")
        if self.n_q_heads != self.n_kv_heads or self.n_q_heads * self.d_head != self.d_model:
            raise ValueError("Model D requires independent K/V per head and n_q_heads * d_head == d_model")
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.rope_base = float(rope_base)
        self.dtype = resolve_dtype(dtype)
        self.config = dual_resolution_config
        self.local_window = index(getattr(self.config, "local_window", 512))
        self.long_local_window = index(getattr(self.config, "long_local_window", 4096))
        self.long_local_heads = index(getattr(self.config, "long_local_heads", 1))
        # A zero stride in DualResolutionConfig disables Model B's optional
        # sparse head, not Model D's architectural sparse heads.
        self.sparse_stride = index(getattr(self.config, "sparse_retrieval_stride", 16)) or 16
        self.sparse_phases = tuple(map(index, sparse_phases))
        self.n_local_heads = self.n_q_heads - len(self.sparse_phases)
        if not 0 <= self.long_local_heads <= self.n_local_heads:
            raise ValueError("long heads must be among the leading local heads")
        if not 0 < self.local_window <= self.long_local_window:
            raise ValueError("invalid local window geometry")
        if self.sparse_stride <= 0 or any(not 0 <= p < self.sparse_stride for p in self.sparse_phases):
            raise ValueError("each sparse phase must be in [0, stride)")
        self._local_groups = tuple(
            (begin, end, window)
            for begin, end, window in (
                (0, self.long_local_heads, self.long_local_window),
                (self.long_local_heads, self.n_local_heads, self.local_window),
            ) if begin < end
        )
        self.group_sparse_heads = os.environ.get('MINI_LLM_MODEL_D_GROUP_SPARSE_HEADS') == '1'
        self.group_local_heads = os.environ.get('MINI_LLM_MODEL_D_GROUP_LOCAL_HEADS') == '1'
        self.local_tile_max = os.environ.get('MINI_LLM_MODEL_D_LOCAL_TILE_MAX') == '1'
        self._query_chunk = 64
        self.projection_chunk_tokens = 4096
        self.tune_sparse_kv = os.environ.get("MINI_LLM_MODEL_D_TUNED_SPARSE_KV", "0") == "1"
        self.bf16_context_grad = os.environ.get("MINI_LLM_MODEL_D_BF16_CONTEXT_GRAD", "0") == "1"
        self.reuse_sparse_delta = os.environ.get("MINI_LLM_MODEL_D_REUSE_SPARSE_DELTA", "0") == "1"
        self.fused_qkv_grad = os.environ.get("MINI_LLM_MODEL_D_FUSED_QKV_GRAD", "0") == "1"
        self.split_qkv_wgrad = os.environ.get("MINI_LLM_MODEL_D_SPLIT_QKV_WGRAD") == "1"
        self.shallow_local_dq = (os.environ.get('MINI_LLM_MODEL_D_SHALLOW_LOCAL_DQ') == '1'
                                 and BACKEND_NAME == 'cupy' and not xp.cuda.runtime.is_hip
                                 and xp.cuda.Device().compute_capability == '120')
        self.fused_decode = (BACKEND_NAME == 'cupy' and not xp.cuda.runtime.is_hip
                             and self.d_head == 64 and is_bfloat16_dtype(self.dtype)
                             and os.environ.get('MINI_LLM_MODEL_D_FUSED_DECODE', '1') == '1')
        if rng is None:
            rng = RandomStream(0)
        width = self.d_model
        self.Wqkv = matrix_parameter((width, 3 * width), input_std, rng, f"{name}.Wqkv", dtype=dtype)
        # The legacy name-based Muon excludes .Wqkv; a split-aware optimizer
        # must opt in via this metadata, never by treating it as one matrix.
        self.Wqkv.muon_column_splits = (width, width, width)
        self.Wo = matrix_parameter((width, width), output_std, rng, f"{name}.Wo", dtype=dtype)

    def parameters(self):
        return [self.Wqkv, self.Wo]

    def zero_grad(self):
        for parameter in self.parameters():
            parameter.zero_grad()

    def _project(self, x, positions):
        batch, length = x.shape[:2]
        packed = _linear_forward(x, self.Wqkv).reshape(-1, 3 * self.d_model)
        if positions is None or isinstance(positions, int):
            # Decode already validates its host position. Slice a shared table
            # instead of uploading an index and synchronizing every layer.
            start = 0 if positions is None else positions
            end = start + length
            capacity = 1 << (end - 1).bit_length()
            cos, sin = get_rope_cos_sin(capacity, self.d_head, self.rope_base, packed.dtype)
            positions = PreparedRoPEPositions(
                (length,), self.d_head, self.rope_base, str(packed.dtype),
                cos[:, start:end], sin[:, start:end],
            )
        elif not isinstance(positions, PreparedRoPEPositions):
            positions = prepare_rope_positions(
                positions, d_head=self.d_head, base=self.rope_base, dtype=packed.dtype,
            )
        shape = (batch, length, self.n_q_heads, self.d_head)
        if BACKEND_NAME == "cupy":
            fused = _fused_packed_qkv_rope_forward_bf16(
                packed, positions, batch=batch, seq_len=length,
                q_heads=self.n_q_heads, kv_heads=self.n_kv_heads, d_head=self.d_head,
            )
            if fused is not None:
                return fused
        q, k, v = (part.reshape(shape) for part in xp.split(packed, 3, axis=1))
        q, q_rope = rope_forward(q, self.rope_base, positions)
        k, k_rope = rope_forward(k, self.rope_base, positions)
        return q, k, v.copy(), q_rope, k_rope

    def _reference(self, q, k, v, docs, dout=None):
        """Chunk the query axis and recompute probabilities rather than cache them."""
        q, k, v = map(_work_array, (q, k, v))
        if dout is None:
            out = xp.zeros_like(q)
        else:
            dq, dk, dv = (xp.zeros_like(a) for a in (q, k, v))
        length = q.shape[1]
        for head in range(self.n_q_heads):
            local = head < self.n_local_heads
            window = self.long_local_window if head < self.long_local_heads else self.local_window
            for start in range(0, length, self._query_chunk):
                stop = min(start + self._query_chunk, length)
                query_slice = slice(start, stop)
                key_slice = (slice(max(0, start - window + 1), stop) if local else
                             slice(self.sparse_phases[head - self.n_local_heads], stop, self.sparse_stride))
                key_pos = xp.arange(key_slice.start, key_slice.stop, key_slice.step or 1)
                if not key_pos.size:
                    continue
                query_pos = xp.arange(start, stop)[:, None]
                allowed = key_pos <= query_pos
                if local:
                    allowed &= key_pos >= query_pos - window + 1
                allowed = allowed & (docs[:, query_slice, None] == docs[:, None, key_slice])
                qq, kk, vv = q[:, query_slice, head], k[:, key_slice, head], v[:, key_slice, head]
                scores = (qq @ kk.swapaxes(-2, -1)) * self.scale
                logits = xp.where(allowed, scores, -xp.inf)
                logits = xp.where(allowed.any(axis=-1, keepdims=True), logits, 0)
                probs = xp.where(allowed, softmax_forward(logits, axis=-1), 0)
                if dout is None:
                    out[:, query_slice, head] = probs @ vv
                else:
                    grad = dout[:, query_slice, head]
                    dp = grad @ vv.swapaxes(-2, -1)
                    ds = probs * (dp - (dp * probs).sum(axis=-1, keepdims=True)) * self.scale
                    dq[:, query_slice, head] = ds @ kk
                    dk[:, key_slice, head] += ds.swapaxes(-2, -1) @ qq
                    dv[:, key_slice, head] += probs.swapaxes(-2, -1) @ grad
        return out if dout is None else (dq, dk, dv)

    def _local_grid(self):
        if self.group_local_heads and len(self._local_groups) == 2:
            return ((0, self.n_local_heads, self.local_window),), self.long_local_heads
        return self._local_groups, 0

    def _cuda_forward(self, q, k, v, docs):
        from . import triton_dual_resolution_local as local

        batch, length = q.shape[:2]
        out = xp.empty(q.shape, dtype=xp.float32)
        lse = xp.empty(q.shape[:3], dtype=xp.float32)
        args = (q, k, v, docs, out, lse)
        strides = _tiled_strides(local, args)
        groups, long_heads = self._local_grid()
        from .inference_graph import triton_on_current_stream
        for begin, end, window in groups:
            grid = (local.triton.cdiv(length, 64), batch * (end - begin))
            triton_on_current_stream(local._fwd_kernel, grid)(
                *map(local._ptr, (*args, docs)), *strides,
                n_ctx=length, scale_log2=self.scale * local._LOG2E,
                active_mask=(1 << self.n_local_heads) - 1, head_begin=begin,
                head_count=end - begin, use_head_indices=False, group_size=1,
                window=window, long_heads=long_heads, long_window=self.long_local_window,
                reuse_tile_max=self.local_tile_max, block_m=64, block_n=64, num_warps=4, num_stages=3,
            )
        if (self.group_sparse_heads and len(self.sparse_phases) == 3
                and self.sparse_stride <= 256 and length % self.sparse_stride == 0):
            from .triton_dual_resolution_dense import forward
            h = slice(self.n_local_heads, None)
            _, cache = forward(q[:, :, h], k[:, :, h], v[:, :, h], documents=docs,
                               bounded_causal=True, scale=self.scale, sparse_stride=self.sparse_stride,
                               sparse_phases=self.sparse_phases, out=out[:, :, h], lse=lse[:, :, h],
                               runtime_length=True)
            return out, (lse, [cache])
        sparse_caches = []
        for head, phase in enumerate(self.sparse_phases, self.n_local_heads):
            h = slice(head, head + 1)
            _, sparse_cache = sparse_forward(
                q[:, :, h], k[:, :, h], v[:, :, h], docs,
                stride=self.sparse_stride, phase=phase, scale=self.scale,
                kernel="triton", out=out[:, :, h], lse=lse[:, :, h], runtime_length=True,
            )
            sparse_caches.append(sparse_cache)
        return out, (lse, sparse_caches)

    def _cuda_backward(self, dout, q, k, v, docs, out, attention_cache):
        from . import triton_dual_resolution_local as local

        from .inference_graph import triton_on_current_stream

        lse, sparse_caches = attention_cache
        batch, length, heads, _ = q.shape
        dq, dk, dv = (xp.empty(a.shape, dtype=xp.float32) for a in (q, k, v))
        delta = xp.empty(q.shape[:3], dtype=xp.float32)
        grid = local.triton.cdiv(length, 64)
        mask = (1 << self.n_local_heads) - 1
        # This local reduction rounds its upstream to BF16. Reuse it for
        # the sparse heads only when their upstream is already BF16.
        reuse_delta = self.reuse_sparse_delta and sparse_caches and is_bfloat16_dtype(dout.dtype)
        delta_mask = (1 << heads) - 1 if reuse_delta else mask
        triton_on_current_stream(local._delta_kernel, (grid, batch * heads))(
            *map(local._ptr, (out, dout, delta)), * _tiled_strides(local, (out, dout, delta), doc_index=-1),
            n_ctx=length, active_mask=delta_mask, block_m=64, num_warps=4,
        )
        args = (q, k, v, docs, dout, lse, delta)
        strides = _tiled_strides(local, args)
        common = dict(n_ctx=length, scale=self.scale, scale_log2=self.scale * local._LOG2E,
                      active_mask=mask, group_size=1, block_m=64, block_n=64,
                      num_warps=4, num_stages=3)
        groups, long_heads = self._local_grid()
        shallow = self.shallow_local_dq and 2048 <= batch * length <= 4096
        dq_config = dict(common, num_stages=1) if shallow else common
        for begin, end, window in groups:
            triton_on_current_stream(local._dq_kernel, (grid, batch * (end - begin)))(
                *map(local._ptr, (*args, dq, docs)), *strides, *local._element_strides(dq)[:3],
                head_begin=begin, head_count=end - begin, use_head_indices=False,
                window=window, long_heads=long_heads, long_window=self.long_local_window,
                loop_stages=1 if shallow else 2, **dq_config,
            )
        # Inactive sparse heads get zero dK/dV at nonselected positions. The
        # compact backward overwrites just the strided selected positions.
        triton_on_current_stream(local._dkdv_kernel, (grid, batch * heads))(
            *map(local._ptr, (*args, dk, dv)), *strides,
            *local._element_strides(dk)[:3], *local._element_strides(dv)[:3],
            local_window=self.local_window, long_window=self.long_local_window,
            long_heads=self.long_local_heads, skip_head=-1, kv_heads=heads,
            split_query_heads=False, **common,
        )
        for head, sparse_cache in enumerate(sparse_caches, self.n_local_heads):
            if sparse_cache.packed_phases >= 0:
                h, selected = slice(head, None), slice(None)
            else:
                h = slice(head, head + 1)
                selected = slice(sparse_cache.sparse_phase, None, self.sparse_stride)
            sparse_backward(dout[:, :, h], sparse_cache, kernel="triton", dq=dq[:, :, h],
                            dk=dk[:, selected, h], dv=dv[:, selected, h], tune_sparse_kv=self.tune_sparse_kv,
                            kv_delta=delta[:, :, h] if reuse_delta else None)
        return dq, dk, dv

    def forward(self, x, return_cache=True, position_ids=None, dual_resolution_metadata=None):
        """Return the attention delta, optionally paired with a training cache."""
        if x.ndim != 3 or x.shape[-1] != self.d_model or not all(x.shape[:2]):
            raise ValueError("attention input must be nonempty [B,T,d_model]")
        if BACKEND_NAME == "cupy" and (
            xp.cuda.runtime.is_hip or (self.n_q_heads, self.d_head) != (16, 64)
            or not is_bfloat16_dtype(self.dtype) or x.dtype != self.Wqkv.data.dtype
        ):
            raise ValueError("tiled Model D training requires CUDA BF16 and 16 independent 64-wide heads")
        metadata = dual_resolution_metadata
        if metadata is None:
            docs = xp.zeros(x.shape[:2], dtype=xp.int32)
        else:
            docs = xp.asarray(metadata["document_ids"])
            if docs.shape != x.shape[:2] or docs.dtype.kind not in {"i", "u"}:
                raise ValueError("document_ids must be integer [B,T]")
            if BACKEND_NAME == "cupy":
                docs = docs.astype(xp.int32, copy=False)
            if position_ids is None:
                position_ids = metadata.get("position_ids")
        q, k, v, q_rope, k_rope = self._project(x, position_ids)
        if BACKEND_NAME == "cupy":
            out, attention_cache = self._cuda_forward(q, k, v, docs)
        else:
            out, attention_cache = self._reference(q, k, v, docs), None
        activation = out.reshape(x.shape).astype(x.dtype, copy=False)
        y = _linear_forward(activation, self.Wo)
        if not return_cache:
            return y
        return y, dict(x=x, q=q, k=k, v=v, docs=docs, out=out, activation=activation,
                       q_rope=q_rope, k_rope=k_rope, attention=attention_cache)

    def _projection_backward(self, parts, activation, parameter, accumulate, *, pack_tile=None,
                             split_wgrad=False, bf16_input_grad=False):
        """Chunk the packed upstream and FP32 wgrad operands by token row."""
        x = activation.reshape(-1, activation.shape[-1])
        parts = tuple(part.reshape(x.shape[0], -1) for part in parts)
        low_gpu = BACKEND_NAME == "cupy" and is_low_precision_dtype(parameter.data.dtype)
        weight = parameter.data if low_gpu else _work_array(parameter.data)
        direct_dx = (((parameter is self.Wo and self.bf16_context_grad)
                      or (parameter is self.Wqkv and bf16_input_grad)) and low_gpu
                     and is_bfloat16_dtype(weight.dtype) and not xp.cuda.runtime.is_hip)
        if direct_dx or split_wgrad:
            from .cublas_fp16_gemm import bf16_matmul_into, bf16_wgrad_accumulate, prepare_fp16_gemm_context

            cuda_context = prepare_fp16_gemm_context(xp.cuda.get_current_stream())
        # Both CUDA products already round to BF16. Only omit the widening
        # for consumers that promote inside their FP32 reductions.
        dx = xp.empty(x.shape, dtype=weight.dtype if direct_dx else _work_array(x[:0]).dtype)
        chunk = self.projection_chunk_tokens
        for start in range(0, x.shape[0], chunk):
            stop = min(start + chunk, x.shape[0])
            rows = slice(start, stop)
            if pack_tile is None:
                gradients = tuple(part[rows] for part in parts)
                grad = gradients[0] if len(gradients) == 1 else xp.concatenate(gradients, axis=-1)
                compute = grad.astype(weight.dtype, copy=False) if low_gpu else _work_array(grad)
            else:
                grad, compute = pack_tile(start, stop)
            if direct_dx:
                bf16_matmul_into(xp.ascontiguousarray(compute), weight.T, dx[rows], context=cuda_context)
            else:
                dx[rows] = compute @ weight.T
            if split_wgrad:
                # compute is the unchanged BF16 dX operand. The second product
                # restores the leading bits discarded by its BF16 conversion.
                bf16_wgrad_accumulate(x[rows], compute, parameter.grad, context=cuda_context)
                bf16_wgrad_accumulate(x[rows], grad, parameter.grad, context=cuda_context)
            elif accumulate:
                _add_parameter_grad(parameter, _work_array(x[rows]).T @ _work_array(grad))
        return dx.reshape(activation.shape)

    def backward(self, dy, cache, accumulate_parameter_grads=True, *, consume_cache=False,
                 bf16_input_grad=False):
        """Return dX; optionally accumulate weight gradients and consume the cache."""
        x = cache["x"]
        if dy.shape != x.shape:
            raise ValueError("attention upstream must match the input shape")
        dout = self._projection_backward(dy[None], cache["activation"], self.Wo,
                                         accumulate_parameter_grads).reshape(cache["q"].shape)
        q, k, v, docs = (cache[key] for key in ("q", "k", "v", "docs"))
        if BACKEND_NAME == "cupy":
            dq, dk, dv = self._cuda_backward(dout, q, k, v, docs, cache["out"], cache["attention"])
        else:
            dq, dk, dv = self._reference(q, k, v, docs, dout)
        q_rope, k_rope = cache["q_rope"], cache["k_rope"]
        if consume_cache:
            cache.clear()
        del q, k, v, docs, dout
        if ((self.fused_qkv_grad or self.split_qkv_wgrad) and accumulate_parameter_grads
                and _fused_rope_backward_enabled()):
            split = (self.split_qkv_wgrad and is_bfloat16_dtype(x.dtype) and x.flags.c_contiguous
                     and self.Wqkv.grad.dtype == xp.float32 and self.Wqkv.grad.flags.c_contiguous)
            pack = _prepare_inverse_rope_pack_tiles(dq, dk, dv, q_rope, k_rope,
                                                    chunk_tokens=self.projection_chunk_tokens,
                                                    split_wgrad=split)
            if pack is not None:
                return self._projection_backward((), x, self.Wqkv, accumulate_parameter_grads,
                                                 pack_tile=pack, split_wgrad=split,
                                                 bf16_input_grad=bf16_input_grad)
        dq = rope_backward(dq, q_rope, allow_inplace=True)
        dk = rope_backward(dk, k_rope, allow_inplace=True)
        return self._projection_backward((dq, dk, dv), x, self.Wqkv, accumulate_parameter_grads,
                                         bf16_input_grad=bf16_input_grad)

    @staticmethod
    def _decode_context(q, store):
        # Ring order is immaterial after RoPE: every retained key is causal.
        k = _work_array(store.k[:, :store.count]).transpose(0, 2, 3, 1)
        v = _work_array(store.v[:, :store.count]).transpose(0, 2, 1, 3)
        return k, v

    def _new_cache(self, batch, position):
        return LocalSparseDecodeCache(
            self, batch, position,
            tuple(_DecodeKV(window) for _, _, window in self._local_groups),
            tuple(_DecodeKV() for _ in self.sparse_phases),
        )

    def prefill(self, x, cache=None):
        """Use parallel projections even when appending to an existing stream."""
        if cache is not None:
            if cache.owner is not self or cache.batch != x.shape[0]:
                raise ValueError('prompt cache does not match the attention operator/batch')
            return self._decode_chunk(x, cache.next_position, cache)
        output, tape = self.forward(x)
        k, v = tape['k'], tape['v']
        del tape
        cache = self._new_cache(*x.shape[:2])
        for (begin, end, _), store in zip(self._local_groups, cache.local):
            store.load_prefix(k[:, :, begin:end], v[:, :, begin:end])
        for head, (phase, store) in enumerate(zip(self.sparse_phases, cache.sparse), self.n_local_heads):
            selected = slice(phase, None, self.sparse_stride)
            store.load_prefix(k[:, selected, head:head + 1], v[:, selected, head:head + 1])
        return output, cache

    def decode_one(self, x, position, cache=None):
        """Return ``(delta, cache)`` for x shaped [B,1,d_model].

        Positions are shared across rows and consecutive from zero. The mutable
        cache is for a single uninterrupted document per row; start each new
        stream with ``cache=None``. There is no packed-document decode mode.
        """
        position = index(position)
        if x.ndim != 3 or x.shape[1:] != (1, self.d_model) or not x.shape[0]:
            raise ValueError("decode input must be nonempty [B,1,d_model]")
        if cache is None:
            cache = self._new_cache(x.shape[0], 0)
        if cache.owner is not self or cache.batch != x.shape[0] or position != cache.next_position:
            raise ValueError("decode requires the same operator/batch and consecutive positions from zero")
        return self._decode_chunk(x, position, cache)

    def _decode_chunk(self, x, position, cache):
        q, k, v, _, _ = self._project(x, position)
        out = xp.empty(q.shape, dtype=xp.float32 if is_low_precision_dtype(q.dtype) else q.dtype)
        if (cache.disposable and self.fused_decode and q.dtype == self.dtype
                and 1 <= x.shape[1] <= 512 and self.n_q_heads == 16
                and self._local_groups == ((0, 1, 4096), (1, 13, 512))
                and self.sparse_stride == 16 and self.sparse_phases == (4, 9, 15)
                and all(a.strides[2:] == (64 * a.itemsize, a.itemsize)
                        and a.strides[0] == x.shape[1] * a.strides[1] for a in (q, k, v))):
            from .triton_dual_resolution_local import suffix_attention
            suffix_attention(q, k, v, out, cache)
            # No KV was appended. Never expose this scratch as a reusable continuation.
            cache = None
        else:
            for t in range(x.shape[1]):
                self._attend_one(q[:, t], k[:, t], v[:, t], out[:, t], position + t, cache)
        return _linear_forward(out.reshape(x.shape).astype(x.dtype, copy=False), self.Wo), cache

    def _attend_one(self, q, k, v, out, position, cache):
        def attend(heads, store):
            if self.fused_decode and q.dtype == self.dtype:
                from .triton_dual_resolution_local import decode_group
                if isinstance(store, _BranchKV) and store.prefix.count:
                    base = store.prefix
                    retained = base.count if store.limit is None else min(base.count, store.limit - store.count)
                    first = (store.start - retained) % base.count if store.limit else 0
                    # A sparse phase may not have any private keys yet.
                    tail = store if store.count else base
                    decode_group(q[:, heads], tail.k, tail.v, out[:, heads], store.count, self.scale,
                                 prefix=base, retained=retained, first=first)
                else:
                    decode_group(q[:, heads], store.k, store.v, out[:, heads], store.count, self.scale)
                return
            if isinstance(store, _BranchKV):
                out[:, heads] = store.context(q[:, heads], self.scale)
                return
            if BACKEND_NAME == 'numpy' and q.dtype == xp.float32:
                keys = store.k[:, :store.count].transpose(0, 2, 3, 1)
                values = store.v[:, :store.count].transpose(0, 2, 1, 3)
                scores = q[:, heads, None, :] @ keys
                scores *= self.scale
                scores -= scores.max(axis=-1, keepdims=True)
                xp.exp(scores, out=scores)
                scores /= scores.sum(axis=-1, keepdims=True)
                out[:, heads] = (scores @ values)[:, :, 0]
                return
            keys, values = self._decode_context(q, store)
            scores = (_work_array(q[:, heads])[:, :, None, :] @ keys) * self.scale
            out[:, heads] = (softmax_forward(scores, axis=-1) @ values)[:, :, 0]

        for (begin, end, _), store in zip(self._local_groups, cache.local):
            heads = slice(begin, end)
            store.append(k[:, heads], v[:, heads], position)
            attend(heads, store)
        for head, (phase, store) in enumerate(zip(self.sparse_phases, cache.sparse), self.n_local_heads):
            heads = slice(head, head + 1)
            if position % self.sparse_stride == phase:
                store.append(k[:, heads], v[:, heads], position)
            if store.count or (isinstance(store, _BranchKV) and store.prefix.count):
                attend(heads, store)
            else:
                out[:, heads] = 0
        cache.next_position += 1


def _tiled_strides(local, arrays, doc_index=3):
    return tuple(s for i, array in enumerate(arrays)
                 for s in local._element_strides(array)[:2 if i == doc_index else 3])
