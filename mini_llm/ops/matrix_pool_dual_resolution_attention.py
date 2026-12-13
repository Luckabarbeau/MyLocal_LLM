"""Model B: mixed-window local attention plus lightweight matrix-pooled history."""

from __future__ import annotations

import math
import os

import numpy as np

from ..backend import BACKEND_NAME, is_low_precision_dtype, resolve_dtype, xp
from ..init import matrix_parameter
from ..parameter import Parameter
from ..performance_profiler import matrix_pool_detail_scope, performance_scope
from .attention import (
    _compact_packed_v_enabled,
    _fused_packed_qkv_rope_forward_bf16,
    softmax_backward,
    softmax_forward,
)
from .rope import prepare_rope_positions, rope_backward, rope_forward
from .dual_resolution_attention import (
    DualResolutionAttention,
    _PackedProjection,
    _add_parameter_grad,
    _bf16_output_dx_enabled,
    _fast_projection_enabled,
    _linear_backward,
    _linear_forward,
    _work_array,
)
from .hip_projection_wgrad import _bf16_wgrad_gradient_enabled


def _output_projection_wgrad(activation, gradient, *, chunk_tokens=0):
    if 0 < chunk_tokens < activation.shape[0]:
        # Bound FP32 operand casts without lowering the weight-gradient precision.
        result = _output_projection_wgrad(activation[:chunk_tokens], gradient[:chunk_tokens])
        for start in range(chunk_tokens, activation.shape[0], chunk_tokens):
            stop = start + chunk_tokens
            result += _output_projection_wgrad(activation[start:stop], gradient[start:stop])
        return result
    if (BACKEND_NAME == 'cupy' and xp.cuda.runtime.is_hip
            and str(activation.dtype) == 'bfloat16'
            and str(gradient.dtype) in {'bfloat16', 'float32'}
            and os.environ.get('MINI_LLM_HIP_FP32_PROJECTION_WGRAD', '1') == '1'):
        from .hip_projection_wgrad import projection_wgrad
        return projection_wgrad(activation, gradient)
    return _work_array(activation).T @ _work_array(gradient)


class MatrixPoolDualResolutionAttention:
    """Full-context Model B attention with learned matrix-pooled summaries.

    The operator returns ``local_delta + global_delta``.  Which branch topology
    it executes comes from ``config.attention_branch_mode`` (resolved once when
    the configuration is loaded, never re-read from the environment here):

    * ``parallel``: both branches consume the same pre-attention normalized
      input, so global pooling cannot backpropagate through the local output.
    * ``legacy``: the historical post-local sequential dependency, where the
      global branch consumes ``residual_input + local_delta``.

    The Transformer block owns the residual addition in both cases.
    """

    def __init__(
        self, d_model, n_q_heads, n_kv_heads, d_head, input_std, output_std,
        rng, rope_base=10_000.0, name="matrix_pool_attention", dtype="float32",
        config=None, dual_resolution_config=None,
    ):
        if config is None:
            config = dual_resolution_config
        elif dual_resolution_config is not None and config is not dual_resolution_config:
            raise ValueError("provide only one dual-resolution config object")
        if config is None or getattr(config, "compression_mode", None) != "matrix_pool":
            raise ValueError("matrix-pool dual-resolution config required")
        self.d_model = int(d_model)
        self.n_q_heads = int(n_q_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.d_head = int(d_head)
        if self.n_q_heads * self.d_head != self.d_model:
            raise ValueError("n_q_heads * d_head must equal d_model")
        if self.n_q_heads % self.n_kv_heads:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        self.group_size = self.n_q_heads // self.n_kv_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.rope_base = float(rope_base)
        self.dtype = resolve_dtype(dtype)
        self.config = config
        self.block_size = int(config.block_size)
        self.local_window = int(config.local_window)
        self.long_local_window = int(config.long_local_window)
        self.long_local_heads = int(config.long_local_heads)
        self.sparse_stride = int(getattr(config, "sparse_retrieval_stride", 0))
        self.sparse_head = int(getattr(config, "sparse_retrieval_head", 1))
        self.sparse_phase = int(getattr(config, "sparse_retrieval_phase", -1))
        self.sparse_enabled = self.sparse_stride > 0 and self.sparse_phase >= 0
        self.summaries_per_block = int(config.summaries_per_block)
        self.global_heads = int(config.global_heads)
        self.global_head_dim = int(config.global_head_dim)
        self.global_width = self.global_heads * self.global_head_dim
        self.global_enabled = bool(config.global_enabled)
        # Configuration, not environment: the mode is resolved once when the
        # configuration is loaded or launched, so this operator, the inference
        # adapter and the captured CUDA graph can never disagree.
        self.attention_branch_mode = str(
            getattr(config, "attention_branch_mode", "legacy")
        )
        self.parallel_branches = self.attention_branch_mode == "parallel"
        self.pool_position_bias = bool(config.pool_position_bias)
        self.global_query_chunk = int(config.global_query_chunk)
        self.recompute_attention_probs = bool(config.recompute_attention_probs)
        if self.global_head_dim != self.d_head:
            raise ValueError("global_head_dim must equal the model d_head")
        self.local_kernel = os.environ.get(
            "MINI_LLM_DUAL_RESOLUTION_LOCAL_KERNEL",
            os.environ.get("MINI_LLM_DUAL_RESOLUTION_KERNEL", "cupy"),
        ).strip().lower()
        self.global_kernel = os.environ.get(
            "MINI_LLM_DUAL_RESOLUTION_GLOBAL_KERNEL", "cupy"
        ).strip().lower()
        if self.local_kernel not in {"cupy", "triton"}:
            raise ValueError("matrix-pool local kernel must be cupy or triton")
        if self.global_kernel not in {"cupy", "triton"}:
            raise ValueError("matrix-pool global kernel must be cupy or triton")

        q_width = self.n_q_heads * self.d_head
        kv_width = self.n_kv_heads * self.d_head
        self.Wq = matrix_parameter((self.d_model, q_width), input_std, rng,
                                   f"{name}.Wq", dtype=dtype)
        self.Wk = matrix_parameter((self.d_model, kv_width), input_std, rng,
                                   f"{name}.Wk", dtype=dtype)
        self.Wv = matrix_parameter((self.d_model, kv_width), input_std, rng,
                                   f"{name}.Wv", dtype=dtype)
        self.Wo = matrix_parameter((q_width, self.d_model), output_std, rng,
                                   f"{name}.Wo", dtype=dtype)
        self.W_pool_score = matrix_parameter(
            (self.d_model, self.summaries_per_block), input_std, rng,
            f"{name}.matrix_pool.score", dtype=dtype,
        )
        self.pool_position = Parameter(
            xp.zeros((self.block_size, self.summaries_per_block), dtype=self.dtype),
            name=f"{name}.matrix_pool.position_bias", decay=False,
        ) if self.pool_position_bias else None
        if self.global_enabled:
            self.W_global_q = matrix_parameter(
                (self.d_model, self.global_width), input_std, rng,
                f"{name}.global.Wq", dtype=dtype,
            )
            self.W_global_k = matrix_parameter(
                (self.d_model, self.global_width), input_std, rng,
                f"{name}.global.Wk", dtype=dtype,
            )
            self.W_global_v = matrix_parameter(
                (self.d_model, self.global_width), input_std, rng,
                f"{name}.global.Wv", dtype=dtype,
            )
            self.W_global_o = matrix_parameter(
                (self.global_width, self.d_model), output_std, rng,
                f"{name}.global.Wo", dtype=dtype,
            )
        else:
            self.W_global_q = self.W_global_k = None
            self.W_global_v = self.W_global_o = None

    _regular_metadata = DualResolutionAttention._regular_metadata
    _prepare_metadata = DualResolutionAttention._prepare_metadata

    def parameters(self):
        params = [self.Wq, self.Wk, self.Wv, self.Wo, self.W_pool_score]
        if self.pool_position is not None:
            params.append(self.pool_position)
        if self.global_enabled:
            params.extend([
                self.W_global_q, self.W_global_k,
                self.W_global_v, self.W_global_o,
            ])
        return params

    def zero_grad(self):
        for parameter in self.parameters():
            parameter.zero_grad()

    def _ensure_projection_groups(self):
        if not hasattr(self, "_packed_projection_groups"):
            self._packed_main = _PackedProjection((self.Wq, self.Wk, self.Wv))
            groups = [self._packed_main]
            if self.global_enabled:
                self._packed_global_kv = _PackedProjection(
                    (self.W_global_k, self.W_global_v)
                )
                groups.append(self._packed_global_kv)
            self._packed_projection_groups = tuple(groups)

    def refresh_compute_buffers(self):
        if _fast_projection_enabled():
            self._ensure_projection_groups()
            for group in self._packed_projection_groups:
                group.refresh()

    def _sparse_forward(self, q, k, v, docs, *, out=None, lse=None):
        from .sparse_stride_history_0102z import sparse_forward
        h = self.sparse_head
        g = h // self.group_size
        return sparse_forward(
            q[:, :, h:h + 1, :], k[:, :, g:g + 1, :],
            v[:, :, g:g + 1, :], docs,
            stride=self.sparse_stride, phase=self.sparse_phase,
            scale=self.scale, kernel=self.local_kernel, out=out, lse=lse,
            runtime_length=getattr(self, 'runtime_local_length', False),
        )

    def _sparse_backward(self, dout, cache, dq, dk, dv):
        from .sparse_stride_history_0102z import sparse_backward
        h, g = self.sparse_head, self.sparse_head // self.group_size
        sparse_backward(
            dout[:, :, h:h + 1, :], cache, kernel=self.local_kernel,
            dq=dq[:, :, h:h + 1, :],
            dk=dk[:, self.sparse_phase::self.sparse_stride, g:g + 1, :],
            dv=dv[:, self.sparse_phase::self.sparse_stride, g:g + 1, :],
            add_dkdv=True,
        )
        return dq, dk, dv

    def _local_forward(self, q, k, v, documents, return_cache):
        sparse_cache = None
        if self.local_kernel == "triton":
            if BACKEND_NAME != "cupy":
                raise RuntimeError("Triton local attention requires CuPy")
            from .triton_dual_resolution_local import local_attention_forward
            result, cache = local_attention_forward(
                q, k, v, documents, window=self.local_window,
                long_window=self.long_local_window,
                long_heads=self.long_local_heads, scale=self.scale,
                skip_head=self.sparse_head if self.sparse_enabled else -1,
                runtime_length=getattr(self, 'runtime_local_length', False),
            )
            if self.sparse_enabled:
                h = self.sparse_head
                _, sparse_cache = self._sparse_forward(
                    q, k, v, documents,
                    out=result[:, :, h:h + 1, :],
                    lse=cache.lse_log2[:, :, h:h + 1],
                )
            return result, ({"triton": cache, "sparse": sparse_cache}
                            if return_cache else None)
        batch, length = q.shape[:2]
        output = xp.zeros(q.shape, dtype=_work_array(q).dtype)
        caches = []
        chunk = min(self.global_query_chunk, max(1, length))
        for row in range(batch):
            for head in range(self.n_q_heads):
                if self.sparse_enabled and head == self.sparse_head:
                    continue
                window = (self.long_local_window if head < self.long_local_heads
                          else self.local_window)
                kv_head = head // self.group_size
                for qs in range(0, length, chunk):
                    qe = min(length, qs + chunk)
                    ks = max(0, qs - window + 1)
                    ke = qe
                    qi = xp.arange(qs, qe)[:, None]
                    ki = xp.arange(ks, ke)[None, :]
                    allowed = ((ki <= qi) & (ki >= qi - window + 1)
                               & (documents[row, qs:qe, None]
                                  == documents[row, None, ks:ke]))
                    qh = _work_array(q[row, qs:qe, head])
                    kh = _work_array(k[row, ks:ke, kv_head])
                    vh = _work_array(v[row, ks:ke, kv_head])
                    scores = (qh * self.scale) @ kh.T
                    probabilities = softmax_forward(
                        xp.where(allowed, scores, -xp.inf), axis=-1
                    )
                    output[row, qs:qe, head] = probabilities @ vh
                    if return_cache:
                        caches.append((row, head, kv_head, qs, qe, ks, ke,
                                       None if self.recompute_attention_probs
                                       else probabilities))
        if self.sparse_enabled:
            sparse, sparse_cache = self._sparse_forward(q, k, v, documents)
            output[:, :, self.sparse_head:self.sparse_head + 1, :] = sparse
        return output, ({"reference": caches, "sparse": sparse_cache}
                        if self.sparse_enabled and return_cache else caches)

    def _local_backward(self, dout, q, k, v, cache, documents):
        if isinstance(cache, dict) and "triton" in cache:
            from .triton_dual_resolution_local import local_attention_backward
            local_dout = (
                dout if str(dout.dtype) == "bfloat16" and not xp.cuda.runtime.is_hip
                else _work_array(dout).astype(xp.float32, copy=False)
            )
            dq, dk, dv = local_attention_backward(local_dout, cache["triton"])
            if self.sparse_enabled:
                return self._sparse_backward(dout, cache["sparse"], dq, dk, dv)
            return dq, dk, dv
        caches = cache["reference"] if isinstance(cache, dict) else cache
        dq = xp.zeros(q.shape, dtype=_work_array(dout).dtype)
        dk = xp.zeros(k.shape, dtype=dq.dtype)
        dv = xp.zeros(v.shape, dtype=dq.dtype)
        for row, head, kv_head, qs, qe, ks, ke, probabilities in caches:
            window = (self.long_local_window if head < self.long_local_heads
                      else self.local_window)
            qh = _work_array(q[row, qs:qe, head])
            kh = _work_array(k[row, ks:ke, kv_head])
            vh = _work_array(v[row, ks:ke, kv_head])
            if probabilities is None:
                qi = xp.arange(qs, qe)[:, None]
                ki = xp.arange(ks, ke)[None, :]
                allowed = ((ki <= qi) & (ki >= qi - window + 1)
                           & (documents[row, qs:qe, None]
                              == documents[row, None, ks:ke]))
                probabilities = softmax_forward(
                    xp.where(allowed, (qh * self.scale) @ kh.T, -xp.inf), axis=-1
                )
            dc = _work_array(dout[row, qs:qe, head])
            dp = dc @ vh.T
            ds = softmax_backward(dp, probabilities, axis=-1)
            dq[row, qs:qe, head] += (ds @ kh) * self.scale
            dk[row, ks:ke, kv_head] += (ds.T @ qh) * self.scale
            dv[row, ks:ke, kv_head] += probabilities.T @ dc
        if self.sparse_enabled:
            return self._sparse_backward(dout, cache["sparse"], dq, dk, dv)
        return dq, dk, dv

    def _valid_blocks(self, hidden, metadata):
        rows = metadata.get("valid_block_rows")
        slots = metadata.get("valid_block_slots")
        if rows is None or slots is None:
            rows, slots = xp.nonzero(metadata["block_valid"])
        indices = metadata["block_indices"][rows, slots]
        return rows, slots, hidden[rows[:, None], indices]

    def _pool_forward(self, hidden, metadata, return_cache):
        block_count = metadata["block_valid"].shape[1]
        contiguous = (bool(metadata.get("contiguous_pool_blocks", False))
                      and os.environ.get(
                          "MINI_LLM_MATRIX_POOL_CONTIGUOUS_VIEW", "1"
                      ).strip().lower() in {"1", "true", "yes"})
        if contiguous:
            # View only: avoid gathering up to 256 MiB per 65K FP32 layer.
            # Every row has the same complete initial blocks in this case.
            rows = metadata.get("valid_block_rows")
            slots = metadata.get("valid_block_slots")
            if rows is None or slots is None:
                rows = xp.repeat(xp.arange(hidden.shape[0]), block_count)
                slots = xp.tile(xp.arange(block_count), hidden.shape[0])
            blocks = hidden[:, :block_count * self.block_size, :].reshape(
                hidden.shape[0] * block_count, self.block_size, self.d_model
            )
        else:
            rows, slots, blocks = self._valid_blocks(hidden, metadata)
        summaries = xp.zeros(
            (hidden.shape[0], block_count, self.summaries_per_block, self.d_model),
            dtype=xp.float32 if is_low_precision_dtype(hidden.dtype) else hidden.dtype,
        )
        if blocks.shape[0] == 0:
            return summaries, ({"rows": rows, "slots": slots, "blocks": blocks,
                                "contiguous": contiguous,
                                "probabilities": None} if return_cache else None)
        use_fused = (BACKEND_NAME == "cupy" and os.environ.get(
            "MINI_LLM_MATRIX_POOL_FUSED_FORWARD", "0"
        ).strip().lower() in {"1", "true", "yes"})
        if use_fused and blocks.flags.c_contiguous and self.W_pool_score.data.flags.c_contiguous:
            from .triton_matrix_pool_0102s import forward as fused_pool_forward
            valid_summaries, probabilities = fused_pool_forward(
                blocks, self.W_pool_score.data,
                self.pool_position.data if self.pool_position is not None else None,
            )
        else:
            block_work = _work_array(blocks)
            score_input = blocks.reshape(-1, self.d_model).astype(
                self.W_pool_score.data.dtype, copy=False
            )
            scores = _work_array(score_input @ self.W_pool_score.data).reshape(
                blocks.shape[0], self.block_size, self.summaries_per_block
            )
            if self.pool_position is not None:
                scores = scores + _work_array(self.pool_position.data)[None, :, :]
            probabilities = softmax_forward(scores, axis=1)
            valid_summaries = probabilities.swapaxes(1, 2) @ block_work
        summaries[rows, slots] = valid_summaries
        cache = None
        if return_cache:
            cache = {"rows": rows, "slots": slots, "blocks": blocks,
                     "contiguous": contiguous, "probabilities": probabilities}
        return summaries, cache

    def _pool_backward(self, d_summaries, cache, hidden_shape,
                       accumulate_parameter_grads, initial_dx=None):
        """Backpropagate block summaries into the original token positions.

        With ``initial_dx`` supplied, add directly into an existing FP32
        gradient buffer.  The completed blocks occupy non-overlapping positions,
        so no atomics or intermediate full-sequence zero tensor are necessary.
        The default remains the isolated reference gradient for numerical tests.
        """
        if initial_dx is None:
            dx = xp.zeros(hidden_shape, dtype=xp.float32)
        else:
            if (initial_dx.shape != hidden_shape or
                    initial_dx.dtype not in (xp.dtype('float32'), xp.dtype('float64'))):
                raise ValueError('initial_dx must be a matching FP32/FP64 gradient buffer')
            dx = initial_dx
        probabilities = cache["probabilities"]
        if probabilities is None:
            return dx
        rows, slots = cache["rows"], cache["slots"]
        # 0102U: fused exact FP32 backward on contiguous complete blocks.
        # The reference remains the default and handles all irregular layouts.
        use_triton_backward = (
            BACKEND_NAME == "cupy"
            and os.environ.get(
                "MINI_LLM_MATRIX_POOL_FUSED_BACKWARD", "1"
            ).strip().lower() in {"1", "true", "yes"}
            and bool(cache.get("contiguous", False))
            and (hidden_shape[0] == 1 or
                 hidden_shape[1] == cache["blocks"].shape[0]
                 // hidden_shape[0] * self.block_size)
        )
        if use_triton_backward:
            blocks_gpu = cache["blocks"]
            # Direct reshape is a view for contiguous summaries; do not gather
            # or allocate another full token-gradient tensor here.
            ds_gpu = d_summaries.reshape(
                -1, self.summaries_per_block, self.d_model
            )
            dest = dx[:, :ds_gpu.shape[0] * self.block_size // hidden_shape[0], :]
            dest_blocks = dest.reshape(
                ds_gpu.shape[0], self.block_size, self.d_model
            )
            weights = self.W_pool_score.data
            if all(a.flags.c_contiguous for a in
                   (blocks_gpu, probabilities, ds_gpu, dest_blocks, weights)):
                from .triton_matrix_pool_backward_0102u import backward
                dw, dbias = backward(
                    blocks_gpu, probabilities, ds_gpu, weights, dest_blocks,
                    add_initial=initial_dx is not None,
                )
                if accumulate_parameter_grads:
                    _add_parameter_grad(self.W_pool_score, dw)
                    if self.pool_position is not None:
                        _add_parameter_grad(self.pool_position, dbias)
                return dx
        blocks = _work_array(cache["blocks"])
        ds = _work_array(d_summaries[rows, slots])
        dprob = blocks @ ds.swapaxes(1, 2)
        dz = softmax_backward(dprob, probabilities, axis=1)
        if accumulate_parameter_grads:
            _add_parameter_grad(
                self.W_pool_score,
                blocks.reshape(-1, self.d_model).T
                @ dz.reshape(-1, self.summaries_per_block),
            )
            if self.pool_position is not None:
                _add_parameter_grad(self.pool_position, xp.sum(dz, axis=0))
        dblocks = probabilities @ ds + dz @ _work_array(self.W_pool_score.data).T
        if cache.get("contiguous", False):
            # In the regular layout, pooling blocks are already contiguous.
            # Keep the isolated-reference assignment and the in-place additive
            # path numerically equivalent to their indexed-scatter variants.
            destination = dx[:, :blocks.shape[0] // hidden_shape[0] * self.block_size, :]
            shaped = dblocks.reshape(destination.shape).astype(xp.float32, copy=False)
            if initial_dx is None:
                destination[...] = shaped
            else:
                destination[...] += shaped
            return dx
        indices = cache["rows"][:, None]
        token_indices = cache.get("token_indices")
        if token_indices is None:
            # Recover the non-overlapping token indices from the prepared metadata
            # supplied by the caller through an attached cache entry.
            token_indices = cache["block_indices"]
        if initial_dx is None:
            dx[indices, token_indices] = dblocks
        else:
            # Exactly one complete block owns each destination token, so indexed
            # addition is race-free even when the batch contains multiple docs.
            # The original isolated scatter stores FP32 before adding to dQ;
            # preserve that rounding, including in NumPy FP64 reference mode.
            dx[indices, token_indices] += dblocks.astype(xp.float32, copy=False)
        return dx

    def _summary_metadata(self, metadata):
        # _prepare_metadata returns one device-metadata object shared by all
        # 20 layers and their checkpoint replays.  Four repeat/copy kernels
        # per layer were doing the same work each time.  Store by summary
        # count so future ablations using different heads stay independent.
        count = self.summaries_per_block
        enabled = os.environ.get(
            "MINI_LLM_MATRIX_POOL_REUSE_SUMMARY_METADATA", "1"
        ).strip().lower() in {"1", "true", "yes"}
        cache = metadata.setdefault("_matrix_pool_summary_meta_0102r", {})
        if not enabled or count not in cache:
            result = {
                "valid": xp.repeat(metadata["block_valid"], count, axis=1),
                "documents": xp.repeat(metadata["block_document_ids"], count, axis=1),
                "ends": xp.repeat(metadata["block_end_positions"], count, axis=1),
                "positions": xp.repeat(metadata["block_rope_positions"], count, axis=1),
            }
            if not enabled:
                return result
            cache[count] = result
        return cache[count]

    def _local_rope_positions(self, metadata, dtype):
        """Prepare token-position RoPE ONCE for all layers and checkpoint replay.

        The 0102F device metadata is shared across the 20-layer model and its
        checkpoint replays.  The raw position tensor never changes during that
        lifetime; in particular packed documents retain their own positions.
        The prior Q/K path performed two synchronizing position checks and two
        max-position reads *per layer* on CuPy.  PreparedRoPEPositions is
        accepted by rope_forward without any device-to-host scalar reads.

        This is intentionally separate from metadata construction so it also
        works for the regular (no explicit metadata) reference path.  The
        disabled option reproduces the original Q/K execution for A/B testing.
        """
        enabled = os.environ.get(
            "MINI_LLM_MATRIX_POOL_PREPARED_LOCAL_ROPE", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not enabled:
            return metadata["position_ids"]
        key = (self.d_head, self.rope_base, str(dtype),
               tuple(metadata["position_ids"].shape))
        cache = metadata.setdefault("_matrix_pool_local_rope_0102y", {})
        if key not in cache:
            cache[key] = prepare_rope_positions(
                metadata["position_ids"], d_head=self.d_head,
                base=self.rope_base, dtype=dtype,
            )
        return cache[key]

    def _global_rope_positions(self, metadata, summary_metadata, dtype):
        """Prepare immutable token/summary RoPE factors once per model pass."""
        enabled = os.environ.get(
            "MINI_LLM_MATRIX_POOL_PREPARED_GLOBAL_ROPE", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not enabled:
            return metadata["position_ids"], summary_metadata["positions"]
        key = (self.global_head_dim, self.rope_base, str(dtype),
               tuple(metadata["position_ids"].shape),
               tuple(summary_metadata["positions"].shape))
        cache = metadata.setdefault("_matrix_pool_global_rope_0102x", {})
        if key not in cache:
            # Global queries and local Q/K rotate the SAME token positions.
            # Reuse their prepared factors instead of constructing a second
            # [batch, sequence, d_head/2] cos/sin pair on every microbatch.
            # If the local fast path is disabled for an A/B benchmark, the
            # global path still prepares its own factors as before.
            cache[key] = (
                self._local_rope_positions(metadata, dtype)
                if os.environ.get(
                    "MINI_LLM_MATRIX_POOL_PREPARED_LOCAL_ROPE", "1"
                ).strip().lower() in {"1", "true", "yes", "on"}
                else prepare_rope_positions(
                    metadata["position_ids"], d_head=self.global_head_dim,
                    base=self.rope_base, dtype=dtype,
                ),
                prepare_rope_positions(
                    summary_metadata["positions"], d_head=self.global_head_dim,
                    base=self.rope_base, dtype=dtype,
                ),
            )
        return cache[key]

    def _global_forward(self, q, k, v, metadata, summary_metadata, return_cache):
        if self.global_kernel == "triton":
            if BACKEND_NAME != "cupy":
                raise RuntimeError("Triton global attention requires CuPy")
            from .triton_dual_resolution_dense import forward
            output, cache = forward(
                q, k, v, scale=self.scale,
                documents=metadata["document_ids"],
                positions=metadata["position_ids"],
                block_documents=summary_metadata["documents"],
                block_ends=summary_metadata["ends"],
                block_valid=summary_metadata["valid"],
                bounded_causal=bool(metadata.get("single_contiguous_document", False)),
                history_block_size=self.block_size,
                summaries_per_block=self.summaries_per_block,
                runtime_length=getattr(self, 'runtime_local_length', False),
            )
            return output, ({"triton": cache} if return_cache else None)
        batch, length = q.shape[:2]
        output = xp.zeros(q.shape, dtype=_work_array(q).dtype)
        caches = []
        if k.shape[1] == 0:
            return output, caches
        chunk = min(self.global_query_chunk, max(1, length))
        for row in range(batch):
            kh = _work_array(k[row]).transpose(1, 0, 2)
            vh = _work_array(v[row]).transpose(1, 0, 2)
            for qs in range(0, length, chunk):
                qe = min(length, qs + chunk)
                allowed = (summary_metadata["valid"][row, None, :]
                           & (metadata["document_ids"][row, qs:qe, None]
                              == summary_metadata["documents"][row, None, :])
                           & (summary_metadata["ends"][row, None, :]
                              < metadata["position_ids"][row, qs:qe, None]))
                active = xp.any(allowed, axis=-1)
                qh = _work_array(q[row, qs:qe]).transpose(1, 0, 2)
                scores = (qh * self.scale) @ kh.swapaxes(-2, -1)
                scores = xp.where(allowed[None, :, :], scores, -xp.inf)
                scores = xp.where(active[None, :, None], scores, 0.0)
                probabilities = softmax_forward(scores, axis=-1)
                probabilities *= allowed[None, :, :]
                output[row, qs:qe] = (probabilities @ vh).transpose(1, 0, 2)
                if return_cache:
                    caches.append((row, qs, qe, None if self.recompute_attention_probs
                                   else probabilities))
        return output, caches

    def _global_backward(self, dout, q, k, v, cache, metadata, summary_metadata):
        if isinstance(cache, dict) and "triton" in cache:
            from .triton_dual_resolution_dense import backward
            return backward(_work_array(dout).astype(xp.float32, copy=False), cache["triton"],
                            tune_global_kv=getattr(self, 'tune_global_kv', False))
        dq = xp.zeros(q.shape, dtype=_work_array(dout).dtype)
        dk = xp.zeros(k.shape, dtype=dq.dtype)
        dv = xp.zeros(v.shape, dtype=dq.dtype)
        for row, qs, qe, probabilities in cache:
            kh = _work_array(k[row]).transpose(1, 0, 2)
            vh = _work_array(v[row]).transpose(1, 0, 2)
            qh = _work_array(q[row, qs:qe]).transpose(1, 0, 2)
            if probabilities is None:
                allowed = (summary_metadata["valid"][row, None, :]
                           & (metadata["document_ids"][row, qs:qe, None]
                              == summary_metadata["documents"][row, None, :])
                           & (summary_metadata["ends"][row, None, :]
                              < metadata["position_ids"][row, qs:qe, None]))
                active = xp.any(allowed, axis=-1)
                scores = (qh * self.scale) @ kh.swapaxes(-2, -1)
                scores = xp.where(allowed[None, :, :], scores, -xp.inf)
                scores = xp.where(active[None, :, None], scores, 0.0)
                probabilities = softmax_forward(scores, axis=-1)
                probabilities *= allowed[None, :, :]
            dc = _work_array(dout[row, qs:qe]).transpose(1, 0, 2)
            dp = dc @ vh.swapaxes(-2, -1)
            ds = softmax_backward(dp, probabilities, axis=-1)
            dq[row, qs:qe] += ((ds @ kh) * self.scale).transpose(1, 0, 2)
            dk[row] += ((ds.swapaxes(-2, -1) @ qh).transpose(1, 0, 2)
                        * self.scale)
            dv[row] += (probabilities.swapaxes(-2, -1) @ dc).transpose(1, 0, 2)
        return dq, dk, dv

    def forward(self, x, return_cache=True, position_ids=None,
                dual_resolution_metadata=None, residual_input=None, **ignored):
        del ignored
        batch, length, width = x.shape
        if width != self.d_model or (residual_input is not None
                                   and getattr(residual_input, "shape", None) != x.shape):
            raise ValueError("attention and residual inputs must be [B,T,d_model]")
        if not self.parallel_branches and residual_input is None:
            raise ValueError("legacy sequential attention requires residual_input")
        metadata = self._prepare_metadata(
            dual_resolution_metadata, batch, length, position_ids
        )
        packed_qkv = None
        q_width = self.n_q_heads * self.d_head
        kv_width = self.n_kv_heads * self.d_head
        if _fast_projection_enabled():
            self._ensure_projection_groups()
            packed_qkv = self._packed_main.forward_packed(x)
            q_pre = packed_qkv[:, :q_width].reshape(
                batch, length, self.n_q_heads, self.d_head
            )
            k_pre = packed_qkv[:, q_width:q_width + kv_width].reshape(
                batch, length, self.n_kv_heads, self.d_head
            )
            v = packed_qkv[:, q_width + kv_width:].reshape(
                batch, length, self.n_kv_heads, self.d_head
            )
        else:
            q_pre = _linear_forward(x, self.Wq).reshape(
                batch, length, self.n_q_heads, self.d_head
            )
            k_pre = _linear_forward(x, self.Wk).reshape(
                batch, length, self.n_kv_heads, self.d_head
            )
            v = _linear_forward(x, self.Wv).reshape(
                batch, length, self.n_kv_heads, self.d_head
            )
        # The prepared table must match the tensor that is actually rotated, not
        # the block input: NumPy promotes BF16 GEMM operands to FP32, while CuPy
        # keeps BF16.  Deriving the dtype from the projected Q/K reproduces the
        # table dtype the unprepared reference path would have chosen.
        rope_dtype = q_pre.dtype
        local_rope_positions = self._local_rope_positions(metadata, rope_dtype)
        fused_qkv_rope = None
        if packed_qkv is not None and _compact_packed_v_enabled():
            fused_qkv_rope = _fused_packed_qkv_rope_forward_bf16(
                packed_qkv,
                local_rope_positions,
                batch=batch,
                seq_len=length,
                q_heads=self.n_q_heads,
                kv_heads=self.n_kv_heads,
                d_head=self.d_head,
            )
        if fused_qkv_rope is None:
            q, q_rope_cache = rope_forward(
                q_pre, self.rope_base, local_rope_positions
            )
            k, k_rope_cache = rope_forward(
                k_pre, self.rope_base, local_rope_positions
            )
            if packed_qkv is not None and _compact_packed_v_enabled():
                v = xp.array(v, copy=True, order="C")
        else:
            q, k, v, q_rope_cache, k_rope_cache = fused_qkv_rope
        packed_qkv = None
        with performance_scope("matrix_pool.local.forward"):
            local_context, local_cache = self._local_forward(
                q, k, v, metadata["document_ids"], return_cache
            )
        local_merged = local_context.reshape(batch, length, self.d_model)
        local_compute = local_merged.astype(x.dtype, copy=False)
        local_delta = _linear_forward(local_compute, self.Wo)
        # Parallel branch: global queries and pooled K/V consume the same
        # normalized block input as local Q/K/V, with no local-output dependency.
        # Legacy branch: retain post-local semantics for A/B evaluation.
        global_input = x if self.parallel_branches else (
            _work_array(residual_input) + _work_array(local_delta)
        )

        # Global work is optional for short sequences and local-only ablations.
        # Do not allocate a full [B,T,D] zero tensor just to add it to local_delta.
        global_delta = None
        global_cache = None
        if self.global_enabled and length > self.block_size:
            with performance_scope("matrix_pool.pool.forward"):
                with matrix_pool_detail_scope("matrix_pool.pool.forward"):
                    summaries, pool_cache = self._pool_forward(
                        global_input, metadata, return_cache
                    )
            with matrix_pool_detail_scope("matrix_pool.metadata.forward"):
                summary_meta = self._summary_metadata(metadata)
                summary_flat = summaries.reshape(
                    batch, -1, self.d_model
                ).astype(x.dtype, copy=False)
                state_compute = global_input.astype(x.dtype, copy=False)
            with matrix_pool_detail_scope("matrix_pool.global_q_projection.forward"):
                qg_projection = _linear_forward(state_compute, self.W_global_q)
            with matrix_pool_detail_scope("matrix_pool.global_kv_projection.forward"):
                if _fast_projection_enabled():
                    kg_projection, vg_projection = self._packed_global_kv.forward(summary_flat)
                else:
                    kg_projection = _linear_forward(summary_flat, self.W_global_k)
                    vg_projection = _linear_forward(summary_flat, self.W_global_v)
            qg_pre = qg_projection.reshape(batch, length, self.global_heads,
                                           self.global_head_dim)
            kg_pre = kg_projection.reshape(batch, -1, self.global_heads,
                                           self.global_head_dim)
            vg = vg_projection.reshape(batch, -1, self.global_heads,
                                       self.global_head_dim)
            with matrix_pool_detail_scope("matrix_pool.global_rope.forward"):
                qg_positions, kg_positions = self._global_rope_positions(
                    metadata, summary_meta, qg_pre.dtype
                )
                qg, qg_rope_cache = rope_forward(
                    qg_pre, self.rope_base, qg_positions
                )
                kg, kg_rope_cache = rope_forward(
                    kg_pre, self.rope_base, kg_positions
                )
            with performance_scope("matrix_pool.global.forward"):
                with matrix_pool_detail_scope("matrix_pool.global_attention.forward"):
                    global_context, global_attention_cache = self._global_forward(
                        qg, kg, vg, metadata, summary_meta, return_cache
                    )
            with matrix_pool_detail_scope("matrix_pool.global_output_projection.forward"):
                global_merged = global_context.reshape(batch, length, self.global_width)
                global_compute = global_merged.astype(x.dtype, copy=False)
                global_delta = _linear_forward(global_compute, self.W_global_o)
            if return_cache:
                rows = pool_cache["rows"]
                slots = pool_cache["slots"]
                pool_cache["block_indices"] = metadata["block_indices"][rows, slots]
                global_cache = {
                    "pool": pool_cache, "summaries": summaries,
                    "summary_flat": summary_flat, "summary_meta": summary_meta,
                    "state_compute": state_compute, "qg": qg, "kg": kg, "vg": vg,
                    "qg_rope_cache": qg_rope_cache,
                    "kg_rope_cache": kg_rope_cache,
                    "attention": global_attention_cache,
                    "global_compute": global_compute,
                }
        with matrix_pool_detail_scope("matrix_pool.integration.forward"):
            output = (local_delta if global_delta is None else
                      local_delta + global_delta.astype(local_delta.dtype, copy=False))
        if not return_cache:
            return output
        return output, {
            "x": x, "residual_input": residual_input, "metadata": metadata,
            "q": q, "k": k, "v": v,
            "q_rope_cache": q_rope_cache, "k_rope_cache": k_rope_cache,
            "local_context": local_context, "local_compute": local_compute,
            "local_cache": local_cache, "global": global_cache,
        }

    def backward(self, dy, cache, output_scale=None,
                 return_output_scale_grad=False, shared_context_kv_grad=None,
                 return_shared_context_kv_grad=False,
                 accumulate_parameter_grads=True, materialize_zero_residual=True,
                 token_kv_only=False, consume_cache=False):
        if output_scale is not None or return_output_scale_grad:
            raise NotImplementedError("Model B does not support progressive residual gates")
        if shared_context_kv_grad is not None or return_shared_context_kv_grad:
            raise NotImplementedError("Model B does not use shared context KV")
        batch, length, _ = dy.shape
        d_local_delta = dy
        global_cache = cache.pop("global") if consume_cache else cache["global"]
        d_residual_input = None
        d_global_input = None
        if global_cache is not None:
            global_compute = global_cache["global_compute"]
            with matrix_pool_detail_scope("matrix_pool.global_output_projection.backward"):
                if accumulate_parameter_grads:
                    _add_parameter_grad(
                        self.W_global_o,
                        _output_projection_wgrad(
                            global_compute.reshape(-1, self.global_width),
                            dy.reshape(-1, self.d_model),
                            chunk_tokens=getattr(self, "output_wgrad_chunk_tokens", 0),
                        ),
                    )
                if (_bf16_output_dx_enabled()
                        and is_low_precision_dtype(dy.dtype)
                        and dy.dtype == self.W_global_o.data.dtype):
                    dgc = (
                        dy.reshape(-1, self.d_model) @ self.W_global_o.data.T
                    ).astype(xp.float32, copy=False).reshape(
                        batch, length, self.global_heads, self.global_head_dim
                    )
                else:
                    dy2 = _work_array(dy).reshape(-1, self.d_model)
                    dgc = (dy2 @ _work_array(self.W_global_o.data).T).reshape(
                        batch, length, self.global_heads, self.global_head_dim
                    )
            with performance_scope("matrix_pool.global.backward"):
                with matrix_pool_detail_scope("matrix_pool.global_attention.backward"):
                    dqg, dkg, dvg = self._global_backward(
                        dgc, global_cache["qg"], global_cache["kg"], global_cache["vg"],
                        global_cache["attention"], cache["metadata"],
                        global_cache["summary_meta"],
                    )
            del dgc
            with matrix_pool_detail_scope("matrix_pool.global_rope.backward"):
                dqg_pre = rope_backward(dqg, global_cache["qg_rope_cache"])
                dkg_pre = rope_backward(dkg, global_cache["kg_rope_cache"])
            del dqg, dkg
            dqg_flat = dqg_pre.reshape(batch, length, self.global_width)
            dkg_flat = dkg_pre.reshape(global_cache["summary_flat"].shape[:-1]
                                       + (self.global_width,))
            dvg_flat = dvg.reshape(dkg_flat.shape)
            with matrix_pool_detail_scope("matrix_pool.global_q_projection.backward"):
                dx_q = _linear_backward(
                    dqg_flat, global_cache["state_compute"], self.W_global_q,
                    accumulate_parameter_grads,
                )
            with matrix_pool_detail_scope("matrix_pool.global_kv_projection.backward"):
                if _fast_projection_enabled():
                    dsummary_flat = self._packed_global_kv.backward(
                        (dkg_flat, dvg_flat), global_cache["summary_flat"],
                        accumulate_parameter_grads,
                    )
                else:
                    dsummary_flat = _linear_backward(
                        dkg_flat, global_cache["summary_flat"], self.W_global_k,
                        accumulate_parameter_grads,
                    )
                    dsummary_flat += _linear_backward(
                        dvg_flat, global_cache["summary_flat"], self.W_global_v,
                        accumulate_parameter_grads,
                    )
            dsummary = dsummary_flat.reshape(global_cache["summaries"].shape)
            # Experimental 0102P: accumulate the non-overlapping block-pool
            # gradients directly into the global-query input gradient, avoiding
            # one full [B,T,D] zero allocation and a second full-tensor add.
            inplace_pool_scatter = os.environ.get(
                "MINI_LLM_MATRIX_POOL_GRAD_SCATTER_INPLACE", "0"
            ).strip().lower() in ("1", "true", "yes")
            with performance_scope("matrix_pool.pool.backward"):
                with matrix_pool_detail_scope("matrix_pool.pool.backward"):
                    if inplace_pool_scatter:
                        dh = self._pool_backward(
                            dsummary, global_cache["pool"],
                            cache["x"].shape,
                            accumulate_parameter_grads,
                            initial_dx=_work_array(dx_q),
                        )
                    else:
                        dx_pool = self._pool_backward(
                            dsummary, global_cache["pool"],
                            cache["x"].shape,
                            accumulate_parameter_grads,
                        )
                        dh = _work_array(dx_q) + dx_pool
                        del dx_pool
            del global_cache, global_compute, dx_q, dsummary, dsummary_flat
            del dqg_flat, dqg_pre, dkg_flat, dkg_pre, dvg_flat, dvg
            with matrix_pool_detail_scope("matrix_pool.integration.backward"):
                if self.parallel_branches:
                    # Pool and global query gradients flow through norm1(x),
                    # not through local attention or the identity residual.
                    d_global_input = dh.astype(xp.float32, copy=False)
                else:
                    d_residual_input = dh.astype(xp.float32, copy=False)
                    d_local_delta = _work_array(d_local_delta) + dh
        # Parallel attention has no gradient edge directly to the residual.
        # Direct operator callers keep the historical tensor return by default.
        if d_residual_input is None and materialize_zero_residual:
            d_residual_input = xp.zeros(
                cache["x"].shape, dtype=xp.float32
            )

        with matrix_pool_detail_scope("matrix_pool.local_output_projection.backward"):
            # Under the single-operand gradient policy the same BF16 rounding
            # feeds the weight gradient and the input gradient GEMM, so cast it
            # once. With the policy off this stays an FP32 operand and the
            # three-part decomposition path is used unchanged.
            share_bf16_operand = (_bf16_wgrad_gradient_enabled()
                                  and _bf16_output_dx_enabled()
                                  and is_low_precision_dtype(dy.dtype)
                                  and dy.dtype == self.Wo.data.dtype)
            chunked_bf16 = (consume_cache and _bf16_output_dx_enabled()
                            and d_local_delta.dtype == self.Wo.data.dtype
                            and is_low_precision_dtype(d_local_delta.dtype)
                            and getattr(self, "output_wgrad_chunk_tokens", 0) > 0)
            if share_bf16_operand or chunked_bf16:
                dl2 = d_local_delta.astype(dy.dtype, copy=False).reshape(-1, self.d_model)
            else:
                dl2 = _work_array(d_local_delta).reshape(-1, self.d_model)
            local_compute = cache["local_compute"]
            if accumulate_parameter_grads:
                _add_parameter_grad(
                    self.Wo,
                    _output_projection_wgrad(
                        local_compute.reshape(-1, self.d_model), dl2,
                        chunk_tokens=getattr(self, "output_wgrad_chunk_tokens", 0),
                    ),
                )
        if consume_cache:
            del cache["local_compute"], cache["local_context"]
        del local_compute
        with matrix_pool_detail_scope("matrix_pool.local_output_dx.backward"):
            if (_bf16_output_dx_enabled()
                    and is_low_precision_dtype(dy.dtype)
                    and dy.dtype == self.Wo.data.dtype):
                dlocal_context = (
                    (dl2 if dl2.dtype == self.Wo.data.dtype
                     else d_local_delta.astype(dy.dtype, copy=False).reshape(-1, self.d_model))
                    @ self.Wo.data.T
                ).reshape(batch, length, self.n_q_heads, self.d_head)
                # CUDA Triton already consumes this BF16 operand for its dots
                # and promotes it for the FP32 delta. Avoid expanding it in VRAM.
                keep_bf16 = (
                    self.local_kernel == "triton" and BACKEND_NAME == "cupy"
                    and str(dlocal_context.dtype) == "bfloat16"
                    and not xp.cuda.runtime.is_hip
                    and os.environ.get("MINI_LLM_MATRIX_POOL_BF16_LOCAL_UPSTREAM", "0") == "1"
                )
                if not keep_bf16:
                    dlocal_context = dlocal_context.astype(xp.float32, copy=False)
            else:
                dlocal_context = (dl2 @ _work_array(self.Wo.data).T).reshape(
                    batch, length, self.n_q_heads, self.d_head
                )
        with performance_scope("matrix_pool.local.backward"):
            dq, dk, dv = self._local_backward(
                dlocal_context, cache["q"], cache["k"], cache["v"],
                cache["local_cache"], cache["metadata"]["document_ids"],
            )
        del dlocal_context, dl2
        if consume_cache:
            for key in ("q", "k", "v", "local_cache"):
                del cache[key]
        with matrix_pool_detail_scope("matrix_pool.local_rope.backward"):
            # These buffers have no other consumers after sparse/local backward.
            dq_pre = rope_backward(dq, cache["q_rope_cache"], allow_inplace=True)
            del dq
            dk_pre = rope_backward(dk, cache["k_rope_cache"], allow_inplace=True)
            del dk
        q_width = self.n_q_heads * self.d_head
        kv_width = self.n_kv_heads * self.d_head
        with matrix_pool_detail_scope("matrix_pool.local_qkv_projection.backward"):
            if _fast_projection_enabled():
                dx_norm = self._packed_main.backward(
                    (dq_pre.reshape(-1, q_width), dk_pre.reshape(-1, kv_width),
                     dv.reshape(-1, kv_width)),
                    cache["x"], accumulate_parameter_grads or token_kv_only,
                    wgrad_from=1 if token_kv_only else 0,
                )
            else:
                dx_norm = _linear_backward(
                    dq_pre.reshape(batch, length, q_width), cache["x"], self.Wq,
                    accumulate_parameter_grads,
                )
                dx_norm += _linear_backward(
                    dk_pre.reshape(batch, length, kv_width), cache["x"], self.Wk,
                    accumulate_parameter_grads or token_kv_only,
                )
                dx_norm += _linear_backward(
                    dv.reshape(batch, length, kv_width), cache["x"], self.Wv,
                    accumulate_parameter_grads or token_kv_only,
                )
        # These projection/attention gradients have no consumers after QKV
        # backward. Drop them before combining the two full-context branches.
        del dv, dq_pre, dk_pre
        if d_global_input is not None:
            # The global branch owns an FP32 buffer already. A mixed-dtype add
            # promotes BF16 directly into it, avoiding a full FP32 local cast.
            if dx_norm.dtype == d_global_input.dtype or is_low_precision_dtype(dx_norm.dtype):
                xp.add(dx_norm, d_global_input, out=d_global_input)
                dx_norm = d_global_input
            else:
                # Keep FP64 reference arithmetic from narrowing into FP32.
                dx_norm = _work_array(dx_norm)
                xp.add(dx_norm, d_global_input, out=dx_norm)
        return dx_norm, d_residual_input
