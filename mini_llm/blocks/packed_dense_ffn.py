"""Model D's dense SwiGLU with a persistent packed gate/up projection."""

from operator import index
import os

from mini_llm.backend import BACKEND_NAME, is_bfloat16_dtype, xp
from mini_llm.diagnostics.gpu_progress import current_progress
from mini_llm.ops.experts import (
    _down_projection_wgrad,
    _fused_packed_swiglu,
    _fused_swiglu_enabled,
    _fused_swiglu_backward,
    _fused_swiglu_forward,
)
from mini_llm.ops.hip_projection_wgrad import projection_wgrad
from mini_llm.ops.silu import silu, silu_prime
from mini_llm.parameter import Parameter


def _active_indices(rows, count):
    if rows is None:
        return None
    if isinstance(rows, slice):
        return xp.arange(*rows.indices(count))
    rows = xp.asarray(rows)
    if rows.ndim != 1:
        raise ValueError("active_rows must be a slice or a 1-D index or mask")
    if rows.dtype.kind == "b":
        if rows.size != count:
            raise ValueError("active_rows mask must match the flattened token count")
        return xp.flatnonzero(rows)
    return rows if rows.size else rows.astype("int64", copy=False)


def _swiglu(gate, up):
    h = _fused_swiglu_forward(gate, up)
    if h is not None:
        return h
    if BACKEND_NAME == 'numpy' and gate.dtype == xp.float32:
        # Reuse one contiguous temporary without overwriting the packed backward tape.
        h = xp.negative(gate)
        xp.exp(h, out=h)
        h += 1.0
        xp.reciprocal(h, out=h)
        h *= gate
        h *= up
        return h
    return silu(gate) * up


def _accumulate_wgrad(weight, x, dy, *, down=False, cuda_context=None):
    if cuda_context is not None and is_bfloat16_dtype(x.dtype) and is_bfloat16_dtype(dy.dtype):
        from mini_llm.ops.cublas_fp16_gemm import bf16_wgrad_accumulate
        bf16_wgrad_accumulate(xp.ascontiguousarray(x), xp.ascontiguousarray(dy),
                              weight.grad, context=cuda_context)
    elif (BACKEND_NAME == "cupy" and is_bfloat16_dtype(x.dtype)
            and is_bfloat16_dtype(dy.dtype) and xp.cuda.runtime.is_hip):
        # Sum the tile GEMMs directly in FP32 instead of rounding each tile
        # result to BF16 before adding it to the persistent gradient.
        projection_wgrad(x, dy, out=weight.grad, accumulate=True)
    else:
        weight.grad += _down_projection_wgrad(x, dy) if down else x.T @ dy


def _empty_output(x, weights):
    dtype = xp.result_type(x.dtype, weights.dtype)
    # NumPy's BF16 matmul returns FP32 even when both operands are BF16.
    if BACKEND_NAME == "numpy" and is_bfloat16_dtype(dtype):
        dtype = xp.float32
    return xp.zeros(x.shape, dtype=dtype)


class PackedDenseFFN:
    """Bias-free SwiGLU with two projections and a bounded activation tape.

    A one-tile forward can retain G/U, giving four GEMMs in its backward.
    Longer forwards normally save only input/row metadata. A resident pair
    may opt in to a single-use G/U tape for its existing token tiles.
    """

    def __init__(self, d_model, d_ff, input_std, output_std, rng,
                 name="dense_ffn", dtype="float32", chunk_tokens=4096):
        self.name = name
        self.d_model = index(d_model)
        self.d_ff = index(d_ff)
        self.chunk_tokens = index(chunk_tokens)
        self.tuned_backward = os.environ.get('MINI_LLM_MODEL_D_TUNED_FFN_BACKWARD') == '1'
        self.fused_down_swiglu = os.environ.get('MINI_LLM_MODEL_D_FUSED_DOWN_SWIGLU') == '1'
        self.wide_down_backward = os.environ.get('MINI_LLM_MODEL_D_WIDE_DOWN_BACKWARD') == '1'
        self.fused_ffn_tail = (os.environ.get('MINI_LLM_MODEL_D_FUSED_FFN_TAIL') == '1'
                               and BACKEND_NAME == 'cupy' and not xp.cuda.runtime.is_hip
                               and xp.cuda.Device().compute_capability == '120')
        self.direct_wgrad = (BACKEND_NAME == "cupy" and not xp.cuda.runtime.is_hip
                             and os.environ.get("MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD", "0") == "1")
        self.packed_swiglu_bwd = (BACKEND_NAME == "cupy" and not xp.cuda.runtime.is_hip
                                  and os.environ.get("MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD", "0") == "1")
        self.fused_packed_swiglu = (BACKEND_NAME == "cupy" and not xp.cuda.runtime.is_hip
                                   and os.environ.get("MINI_LLM_MODEL_D_FUSED_PACKED_SWIGLU", "0") == "1")
        self.fused_gate_up = (self.fused_packed_swiglu and d_model == 1024 and d_ff == 6144
                              and os.environ.get('MINI_LLM_MODEL_D_FUSED_GATE_UP') == '1'
                              and xp.cuda.Device().compute_capability == '120')
        self.fused_gate_up_no_tape = (self.fused_gate_up and self.chunk_tokens == 4096
                                      and os.environ.get('MINI_LLM_MODEL_D_FUSED_GATE_UP_NO_TAPE') == '1')
        # All 32 projections coexist until backward. Separate 54/75/90 MiB
        # blocks cannot merge to satisfy a subsequent 96 MiB pool request.
        self.bucket_4k_tape = (self.fused_gate_up and self.chunk_tokens == 4096
                               and os.environ.get('MINI_LLM_SHORT_BATCH_TOKENS') == '4096'
                               and os.environ.get('MINI_LLM_ACTIVATION_CHECKPOINT', 'none') == 'none')
        self.direct_tile_output = (BACKEND_NAME == "cupy" and not xp.cuda.runtime.is_hip
                                   and os.environ.get("MINI_LLM_MODEL_D_DIRECT_FFN_TILE_OUTPUT", "0") == "1")
        if min(self.d_model, self.d_ff, self.chunk_tokens) <= 0:
            raise ValueError("d_model, d_ff and chunk_tokens must be positive")
        shape = (self.d_model, self.d_ff)
        # Match DenseFFN's gate, up, down draw order for a given RNG state.
        self.W_gate_up = Parameter(xp.concatenate((
            xp.asarray(rng.normal(shape, std=input_std, dtype=dtype)),
            xp.asarray(rng.normal(shape, std=input_std, dtype=dtype)),
        ), axis=1), name=f"{name}.W_gate_up")
        self.W_gate_up.muon_column_splits = (self.d_ff, self.d_ff)
        self.W_down = Parameter(xp.asarray(rng.normal(
            (self.d_ff, self.d_model), std=output_std, dtype=dtype,
        )), name=f"{name}.W_down")

    def parameters(self):
        return [self.W_gate_up, self.W_down]

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def _tiles(self, count, rows):
        if rows is not None:
            count = rows.size
        for start in range(0, count, self.chunk_tokens):
            tile = slice(start, start + self.chunk_tokens)
            yield tile if rows is None else rows[tile]

    def _split(self, packed):
        return packed[:, :self.d_ff], packed[:, self.d_ff:]

    def _output_buffer(self, x, rows):
        if (self.direct_tile_output and rows is None and x.shape[0] > self.chunk_tokens
                and is_bfloat16_dtype(x.dtype) and x.dtype == self.W_down.data.dtype):
            return xp.empty(x.shape, dtype=x.dtype)
        return None

    def _flatten(self, value):
        if value.ndim == 0 or value.shape[-1] != self.d_model:
            raise ValueError("PackedDenseFFN requires the last dimension to be d_model")
        return value.reshape(-1, self.d_model)

    def forward(self, x, return_cache=True, *, active_rows=None, retain_tiled_gate_up=False,
                tiled_gate_up_budget_bytes=0):
        x_2d = self._flatten(x)
        rows = _active_indices(active_rows, x_2d.shape[0])
        cache = {"x": x_2d, "active_rows": rows} if return_cache else None
        count = x_2d.shape[0] if rows is None else rows.size
        retain_projection = return_cache and count <= self.chunk_tokens
        # Bucket storage, never computation. Keep tiny groups and replay tiles exact-sized.
        bucket = (self.bucket_4k_tape and retain_projection and 2048 <= count < 4096
                  and is_bfloat16_dtype(x_2d.dtype) and x_2d.dtype == self.W_gate_up.data.dtype)
        tiled_gate_up = None
        if return_cache and not retain_projection and (retain_tiled_gate_up or tiled_gate_up_budget_bytes):
            tiled_gate_up = cache['tiled_gate_up'] = []
        y = self._output_buffer(x_2d, rows)
        direct = y is not None
        progress = current_progress.get()
        # Multi-tile replay rebuilds gate/up in backward. Never bypass a requested
        # projection cache, including a partially retained list of tiles.
        no_tape = self.fused_gate_up_no_tape and count > self.chunk_tokens and tiled_gate_up is None
        resident = retain_projection and 2048 <= count <= 4096 and (count % 128 == 0 or self.fused_ffn_tail)
        for tile in self._tiles(x_2d.shape[0], rows):
            inputs = x_2d[tile]
            if (self.fused_gate_up and (resident or (no_tape and inputs.shape[0] == 4096))
                    and inputs.flags.c_contiguous and self.W_gate_up.data.flags.c_contiguous
                    and inputs.dtype == self.W_gate_up.data.dtype and is_bfloat16_dtype(inputs.dtype)
                    and _fused_swiglu_enabled(inputs.dtype)):
                from mini_llm.ops.triton_packed_dense_ffn import gate_up
                if progress is not None:
                    progress.mark('triton_gate_up_no_tape' if no_tape else 'triton_gate_up',
                                  ffn=self.name, tile_rows=inputs.shape[0])
                packed, act = gate_up(inputs, self.W_gate_up.data, bucket_4k=bucket, store_packed=not no_tape)
            else:
                if progress is not None:
                    progress.mark('matmul_gate_up', ffn=self.name, tile_rows=inputs.shape[0])
                if bucket:
                    packed = xp.empty((4096, 2 * self.d_ff), dtype=inputs.dtype)[:count]
                    xp.matmul(inputs, self.W_gate_up.data, out=packed)
                else:
                    packed = inputs @ self.W_gate_up.data
                act = _fused_packed_swiglu(packed) if self.fused_packed_swiglu else None
            del inputs
            if act is None:
                act = _swiglu(*self._split(packed))
            if direct:
                xp.matmul(act, self.W_down.data, out=y[tile])
            else:
                out = act @ self.W_down.data
                if rows is None and count <= self.chunk_tokens:
                    y = out
                else:
                    if y is None:
                        allocate = xp.empty if rows is None else xp.zeros
                        y = allocate(x_2d.shape, dtype=out.dtype)
                    y[tile] = out
                del out
            del act
            if retain_projection:
                cache["gate_up"] = packed
            elif tiled_gate_up is not None:
                if retain_tiled_gate_up or packed.nbytes <= tiled_gate_up_budget_bytes:
                    tiled_gate_up.append(packed)
                    if not retain_tiled_gate_up:
                        tiled_gate_up_budget_bytes -= packed.nbytes
                else:
                    tiled_gate_up.append(None)
            del packed
        if y is None:
            y = _empty_output(x_2d, self.W_down.data)
        y = y.reshape(x.shape)
        return (y, cache) if return_cache else y

    def checkpoint_replay_cache(self, x, *, active_rows=None):
        x = self._flatten(x)
        return {"x": x, "active_rows": _active_indices(active_rows, x.shape[0])}

    def backward(self, dy, cache, *, output_scale=None,
                 return_output_scale_grad=False,
                 accumulate_parameter_grads=True, consume_cache=False):
        if output_scale is not None or return_output_scale_grad:
            raise NotImplementedError("PackedDenseFFN does not implement progressive gates")
        dy_2d = self._flatten(dy)
        x, rows = cache["x"], cache["active_rows"]
        if dy_2d.shape != x.shape:
            raise ValueError("PackedDenseFFN backward requires the cached input token count")
        cuda_context = None
        if self.direct_wgrad and accumulate_parameter_grads and is_bfloat16_dtype(x.dtype):
            from mini_llm.ops.cublas_fp16_gemm import prepare_fp16_gemm_context
            cuda_context = prepare_fp16_gemm_context(xp.cuda.get_current_stream())
        dx = self._output_buffer(x, rows)
        direct = dx is not None
        tiled_gate_up = cache.pop('tiled_gate_up', None)
        saved_projection = cache.pop('gate_up', None) if consume_cache else cache.get('gate_up')
        for index, tile in enumerate(self._tiles(x.shape[0], rows)):
            packed = saved_projection if tiled_gate_up is None else tiled_gate_up[index]
            if tiled_gate_up is not None:
                tiled_gate_up[index] = None
            result = self._backward_tile(
                x[tile], dy_2d[tile], packed, accumulate_parameter_grads, cuda_context,
                consume_projection=consume_cache or tiled_gate_up is not None,
                output=dx[tile] if direct else None,
            )
            del packed
            if not direct:
                if rows is None and x.shape[0] <= self.chunk_tokens:
                    dx = result
                else:
                    if dx is None:
                        allocate = xp.empty if rows is None else xp.zeros
                        dx = allocate(dy_2d.shape, dtype=result.dtype)
                    dx[tile] = result
            del result
        if dx is None:
            dx = _empty_output(dy_2d, self.W_gate_up.data)
        return dx.reshape(dy.shape)

    def _backward_tile(self, x, dy, packed, accumulate, cuda_context, *, consume_projection=False, output=None):
        if is_bfloat16_dtype(self.W_down.data.dtype):
            dy = dy.astype(self.W_down.data.dtype, copy=False)
        progress = current_progress.get()
        private_projection = packed is None or consume_projection
        if packed is None:
            packed = x @ self.W_gate_up.data
        gate, up = self._split(packed)
        dh = act = d_gate_up = plans = None
        if accumulate and self.fused_packed_swiglu and is_bfloat16_dtype(packed.dtype):
            tail = False
            if self.tuned_backward and cuda_context is not None and private_projection:
                from mini_llm.ops.cublaslt_ffn import backward_plans, backward_tile_device
                if self.fused_ffn_tail and x.shape[0] % 128:
                    # Only the pointwise epilogue's GEMM can mask rows. Keep both
                    # weight reductions at the exact, unpadded contraction length.
                    tail = backward_tile_device(x, dy, packed, self.W_down.data, self.W_gate_up.grad) is not None
                else:
                    plans = backward_plans(x, dy, packed, self.W_down.data, self.W_gate_up.grad)
            if (plans is not None or tail) and self.fused_down_swiglu and _fused_swiglu_enabled(packed.dtype):
                from mini_llm.ops.triton_packed_dense_ffn import consume_down_swiglu
                wide = self.wide_down_backward and plans is not None
                if progress is not None:
                    progress.mark('triton_down_swiglu_wide' if wide else 'triton_down_swiglu',
                                  ffn=self.name, tile_rows=x.shape[0])
                act = consume_down_swiglu(dy, self.W_down.data, packed, wide=wide)
                d_gate_up = packed
            else:
                if progress is not None:
                    progress.mark('cublaslt_dh' if plans is not None else 'matmul_dh',
                                  ffn=self.name, tile_rows=x.shape[0])
                if plans is not None:
                    dh = xp.empty((x.shape[0], self.d_ff), dtype=x.dtype)
                    plans[0](self.W_down.data, dy, dh)
                else:
                    dh = dy @ self.W_down.data.T
                destination = packed if private_projection else xp.empty_like(packed)
                act = _fused_packed_swiglu(packed, dh=dh, out_grad=destination)
                if act is not None:
                    d_gate_up = destination
                del destination
        if accumulate:
            if act is None:
                act = _swiglu(gate, up)
            if progress is not None:
                progress.mark('down_wgrad', ffn=self.name, tile_rows=x.shape[0])
            _accumulate_wgrad(self.W_down, act, dy, down=True, cuda_context=cuda_context)
            del act
        if dh is None and d_gate_up is None:
            dh = dy @ self.W_down.data.T
        if d_gate_up is None and self.packed_swiglu_bwd and is_bfloat16_dtype(dh.dtype):
            # A private projection has no other consumer after dW_down.
            destination = packed if private_projection else xp.empty_like(packed)
            if _fused_swiglu_backward(dh, gate, up, out=self._split(destination)) is not None:
                d_gate_up = destination
            del destination
        if d_gate_up is None:
            grads = _fused_swiglu_backward(dh, gate, up, reuse_dh=True)
            if grads is None:
                grads = (dh * up * silu_prime(gate), dh * silu(gate))
            d_gate_up = xp.concatenate(grads, axis=1)
        if plans is not None and d_gate_up is packed:
            plans[1](d_gate_up, x, self.W_gate_up.grad)
        elif accumulate:
            _accumulate_wgrad(self.W_gate_up, x, d_gate_up, cuda_context=cuda_context)
        if output is not None:
            return xp.matmul(d_gate_up, self.W_gate_up.data.T, out=output)
        return d_gate_up @ self.W_gate_up.data.T
