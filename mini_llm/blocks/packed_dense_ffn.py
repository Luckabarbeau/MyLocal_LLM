"""Model D's dense SwiGLU with a persistent packed gate/up projection."""

from operator import index
import os

from mini_llm.backend import BACKEND_NAME, is_bfloat16_dtype, xp
from mini_llm.ops.experts import (
    _down_projection_wgrad,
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
    return silu(gate) * up if h is None else h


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
    Longer forwards and checkpoint replay save only input/row metadata, so
    backward pays one extra gate/up GEMM per tile, not a full G/U tape.
    """

    def __init__(self, d_model, d_ff, input_std, output_std, rng,
                 name="dense_ffn", dtype="float32", chunk_tokens=4096):
        self.d_model = index(d_model)
        self.d_ff = index(d_ff)
        self.chunk_tokens = index(chunk_tokens)
        self.direct_wgrad = (BACKEND_NAME == "cupy" and not xp.cuda.runtime.is_hip
                             and os.environ.get("MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD", "0") == "1")
        self.packed_swiglu_bwd = (BACKEND_NAME == "cupy" and not xp.cuda.runtime.is_hip
                                  and os.environ.get("MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD", "0") == "1")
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

    def _flatten(self, value):
        if value.ndim == 0 or value.shape[-1] != self.d_model:
            raise ValueError("PackedDenseFFN requires the last dimension to be d_model")
        return value.reshape(-1, self.d_model)

    def forward(self, x, return_cache=True, *, active_rows=None):
        x_2d = self._flatten(x)
        rows = _active_indices(active_rows, x_2d.shape[0])
        cache = {"x": x_2d, "active_rows": rows} if return_cache else None
        count = x_2d.shape[0] if rows is None else rows.size
        retain_projection = return_cache and count <= self.chunk_tokens
        y = None
        for tile in self._tiles(x_2d.shape[0], rows):
            packed = x_2d[tile] @ self.W_gate_up.data
            out = _swiglu(*self._split(packed)) @ self.W_down.data
            if y is None:
                allocate = xp.empty if rows is None else xp.zeros
                y = allocate(x_2d.shape, dtype=out.dtype)
            y[tile] = out
            if retain_projection:
                cache["gate_up"] = packed
            del packed, out
        if y is None:
            y = _empty_output(x_2d, self.W_down.data)
        y = y.reshape(x.shape)
        return (y, cache) if return_cache else y

    def checkpoint_replay_cache(self, x, *, active_rows=None):
        x = self._flatten(x)
        return {"x": x, "active_rows": _active_indices(active_rows, x.shape[0])}

    def backward(self, dy, cache, *, output_scale=None,
                 return_output_scale_grad=False,
                 accumulate_parameter_grads=True):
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
        dx = None
        for tile in self._tiles(x.shape[0], rows):
            result = self._backward_tile(
                x[tile], dy_2d[tile], cache.get("gate_up"), accumulate_parameter_grads, cuda_context,
            )
            if dx is None:
                allocate = xp.empty if rows is None else xp.zeros
                dx = allocate(dy_2d.shape, dtype=result.dtype)
            dx[tile] = result
            del result
        if dx is None:
            dx = _empty_output(dy_2d, self.W_gate_up.data)
        return dx.reshape(dy.shape)

    def _backward_tile(self, x, dy, packed, accumulate, cuda_context):
        if is_bfloat16_dtype(self.W_down.data.dtype):
            dy = dy.astype(self.W_down.data.dtype, copy=False)
        private_projection = packed is None
        if private_projection:
            packed = x @ self.W_gate_up.data
        gate, up = self._split(packed)
        if accumulate:
            _accumulate_wgrad(self.W_down, _swiglu(gate, up), dy, down=True, cuda_context=cuda_context)
        dh = dy @ self.W_down.data.T
        d_gate_up = None
        if self.packed_swiglu_bwd and is_bfloat16_dtype(dh.dtype):
            # The recomputed projection has no other consumer after dW_down.
            destination = packed if private_projection else xp.empty_like(packed)
            if _fused_swiglu_backward(dh, gate, up, out=self._split(destination)) is not None:
                d_gate_up = destination
            del destination
        if d_gate_up is None:
            grads = _fused_swiglu_backward(dh, gate, up, reuse_dh=True)
            if grads is None:
                grads = (dh * up * silu_prime(gate), dh * silu(gate))
            d_gate_up = xp.concatenate(grads, axis=1)
        if accumulate:
            _accumulate_wgrad(self.W_gate_up, x, d_gate_up, cuda_context=cuda_context)
        return d_gate_up @ self.W_gate_up.data.T
