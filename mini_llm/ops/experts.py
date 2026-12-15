"""Expert FFN layers for Mixture of Experts.

Two implementations:
1. Dense (reference): Runs all selected experts on full batch
2. Sparse (optimized): True token-to-expert dispatch
"""

from ..backend import xp, BACKEND_NAME, is_bfloat16_dtype
import os
import re
import numpy as np
from .routing_plan import RoutingPlan
from ..performance_profiler import moe_detail_scope


from .silu import silu, silu_prime


_FUSED_SWIGLU_MODULE = None
_FUSED_SWIGLU_DISABLED = False


def _down_projection_wgrad(h, dy):
    # The transposed output orientation avoids a slow HIP BLAS reduction layout
    # at Model B's long shapes, without changing operand or accumulator dtype.
    if (
        os.environ.get("MINI_LLM_HIP_FFN_TRANSPOSE_WGRAD", "0") == "1"
        and BACKEND_NAME == "cupy"
        and xp.cuda.runtime.is_hip
        and h.ndim == dy.ndim == 2
        and h.shape[0] == dy.shape[0]
        and h.shape[0] >= 8192
        and h.shape[1] == 4096
        and dy.shape[1] == 1024
        and is_bfloat16_dtype(h.dtype)
        and is_bfloat16_dtype(dy.dtype)
    ):
        return (dy.T @ h).T
    return h.T @ dy


def _fused_swiglu_enabled(dtype, *, inference=False):
    default = "0" if not inference and is_bfloat16_dtype(dtype) else "1"
    raw = os.environ.get("MINI_LLM_FUSED_SWIGLU", default).strip().lower()
    return (
        BACKEND_NAME == "cupy"
        and (is_bfloat16_dtype(dtype) or dtype == xp.float16)
        and raw not in {"0", "false", "off", "no"}
    )


def _get_fused_swiglu_module():
    """Compile fused low-precision SwiGLU kernels for CUDA or HIP lazily."""
    global _FUSED_SWIGLU_MODULE, _FUSED_SWIGLU_DISABLED
    if BACKEND_NAME != "cupy" or _FUSED_SWIGLU_DISABLED:
        return None
    if _FUSED_SWIGLU_MODULE is not None:
        return _FUSED_SWIGLU_MODULE

    code = r"""
    #include <cuda_fp16.h>

    __device__ __forceinline__ float bf16_to_float(unsigned short x) {
        union { unsigned int u; float f; } v;
        v.u = ((unsigned int)x) << 16;
        return v.f;
    }

    __device__ __forceinline__ unsigned short float_to_bf16(float x) {
        union { unsigned int u; float f; } v;
        v.f = x;
        unsigned int bits = v.u;
        unsigned int lsb = (bits >> 16) & 1u;
        bits += 0x7fffu + lsb;
        return (unsigned short)(bits >> 16);
    }

    __device__ __forceinline__ float sigmoidf_stable(float x) {
        return 1.0f / (1.0f + expf(-x));
    }

    extern "C" __global__
    void fp16_swiglu_fwd(
        const half* g,
        const half* u,
        half* h,
        long long n) {
        long long idx = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
        long long stride = ((long long)gridDim.x) * blockDim.x;
        for (; idx < n; idx += stride) {
            float gf = __half2float(g[idx]);
            float uf = __half2float(u[idx]);
            float s = sigmoidf_stable(gf);
            h[idx] = __float2half_rn((gf * s) * uf);
        }
    }

    extern "C" __global__
    void fp16_swiglu_fwd_strided(
        const half* g,
        const half* u,
        half* h,
        long long rows, int cols,
        long long g_row_stride, long long u_row_stride) {
        long long n = rows * cols;
        long long idx = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
        long long stride = ((long long)gridDim.x) * blockDim.x;
        for (; idx < n; idx += stride) {
            long long row = idx / cols;
            int col = (int)(idx - row * cols);
            float gf = __half2float(g[row * g_row_stride + col]);
            float uf = __half2float(u[row * u_row_stride + col]);
            float s = sigmoidf_stable(gf);
            h[idx] = __float2half_rn((gf * s) * uf);
        }
    }

    extern "C" __global__
    void bf16_swiglu_fwd(
        const unsigned short* g,
        const unsigned short* u,
        unsigned short* h,
        long long n) {
        long long idx = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
        long long stride = ((long long)gridDim.x) * blockDim.x;
        for (; idx < n; idx += stride) {
            float gf = bf16_to_float(g[idx]);
            float uf = bf16_to_float(u[idx]);
            float s = sigmoidf_stable(gf);
            h[idx] = float_to_bf16((gf * s) * uf);
        }
    }

    extern "C" __global__
    void bf16_swiglu_fwd_vec2(
        const unsigned int* g,
        const unsigned int* u,
        unsigned int* h,
        long long n_pairs) {
        long long idx = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
        long long stride = ((long long)gridDim.x) * blockDim.x;
        for (; idx < n_pairs; idx += stride) {
            unsigned int gp = g[idx];
            unsigned int up = u[idx];
            unsigned short g0 = (unsigned short)(gp & 0xffffu);
            unsigned short g1 = (unsigned short)(gp >> 16);
            unsigned short u0 = (unsigned short)(up & 0xffffu);
            unsigned short u1 = (unsigned short)(up >> 16);
            float gf0 = bf16_to_float(g0);
            float gf1 = bf16_to_float(g1);
            float s0 = sigmoidf_stable(gf0);
            float s1 = sigmoidf_stable(gf1);
            unsigned int h0 = (unsigned int)float_to_bf16((gf0 * s0) * bf16_to_float(u0));
            unsigned int h1 = (unsigned int)float_to_bf16((gf1 * s1) * bf16_to_float(u1));
            h[idx] = h0 | (h1 << 16);
        }
    }

    extern "C" __global__
    void bf16_swiglu_fwd_strided(
        const unsigned short* g,
        const unsigned short* u,
        unsigned short* h,
        long long rows, int cols,
        long long g_row_stride, long long u_row_stride) {
        long long n = rows * cols;
        long long idx = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
        long long stride = ((long long)gridDim.x) * blockDim.x;
        for (; idx < n; idx += stride) {
            long long row = idx / cols;
            int col = (int)(idx - row * cols);
            float gf = bf16_to_float(g[row * g_row_stride + col]);
            float uf = bf16_to_float(u[row * u_row_stride + col]);
            float s = sigmoidf_stable(gf);
            h[idx] = float_to_bf16((gf * s) * uf);
        }
    }

    extern "C" __global__
    void bf16_swiglu_bwd(
        const unsigned short* dh,
        const unsigned short* g,
        const unsigned short* u,
        unsigned short* dg,
        unsigned short* du,
        long long n) {
        long long idx = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
        long long stride = ((long long)gridDim.x) * blockDim.x;
        for (; idx < n; idx += stride) {
            float dhf = bf16_to_float(dh[idx]);
            float gf = bf16_to_float(g[idx]);
            float uf = bf16_to_float(u[idx]);
            float s = sigmoidf_stable(gf);
            float a = gf * s;
            float silu_prime = s + gf * s * (1.0f - s);
            dg[idx] = float_to_bf16((dhf * uf) * silu_prime);
            du[idx] = float_to_bf16(dhf * a);
        }
    }

    extern "C" __global__
    void bf16_swiglu_bwd_vec2(
        const unsigned int* dh,
        const unsigned int* g,
        const unsigned int* u,
        unsigned int* dg,
        unsigned int* du,
        long long n_pairs) {
        long long idx = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
        long long stride = ((long long)gridDim.x) * blockDim.x;
        for (; idx < n_pairs; idx += stride) {
            // Load the whole pair before either store: dG may alias G and dU may alias dH.
            unsigned int dp = dh[idx], gp = g[idx], up = u[idx];
            unsigned int dgp = 0, dup = 0;
            #pragma unroll
            for (int lane = 0; lane < 2; ++lane) {
                int shift = 16 * lane;
                float dhf = bf16_to_float((unsigned short)(dp >> shift));
                float gf = bf16_to_float((unsigned short)(gp >> shift));
                float uf = bf16_to_float((unsigned short)(up >> shift));
                float s = sigmoidf_stable(gf);
                float a = gf * s;
                float silu_prime = s + gf * s * (1.0f - s);
                dgp |= (unsigned int)float_to_bf16((dhf * uf) * silu_prime) << shift;
                dup |= (unsigned int)float_to_bf16(dhf * a) << shift;
            }
            dg[idx] = dgp;
            du[idx] = dup;
        }
    }

    extern "C" __global__
    void bf16_swiglu_bwd_strided(
        const unsigned short* dh,
        const unsigned short* g,
        const unsigned short* u,
        unsigned short* dg,
        unsigned short* du,
        long long rows, int cols,
        long long g_row_stride, long long u_row_stride,
        long long dg_row_stride, long long du_row_stride) {
        long long n = rows * cols;
        long long idx = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
        long long stride = ((long long)gridDim.x) * blockDim.x;
        for (; idx < n; idx += stride) {
            long long row = idx / cols;
            int col = (int)(idx - row * cols);
            float dhf = bf16_to_float(dh[idx]);
            float gf = bf16_to_float(g[row * g_row_stride + col]);
            float uf = bf16_to_float(u[row * u_row_stride + col]);
            float s = sigmoidf_stable(gf);
            float a = gf * s;
            float silu_prime = s + gf * s * (1.0f - s);
            dg[row * dg_row_stride + col] = float_to_bf16((dhf * uf) * silu_prime);
            du[row * du_row_stride + col] = float_to_bf16(dhf * a);
        }
    }

    template <bool Backward>
    __global__ void bf16_swiglu_packed_vec4(
        const uint2* packed, const uint2* dh, uint2* h, uint2* grad, int width4) {
        const int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (col >= width4) return;
        const int output_index = blockIdx.y * width4 + col;
        const int gate_index = 2 * blockIdx.y * width4 + col;
        const int up_index = gate_index + width4;
        // Load both input vectors before any store; grad may alias packed.
        const uint2 g = packed[gate_index], u = packed[up_index];
        uint2 d{}, z{}, dg{}, du{};
        if (Backward) d = dh[output_index];
        #pragma unroll
        for (int word = 0; word < 2; ++word) {
            unsigned int gp = word ? g.y : g.x, up = word ? u.y : u.x;
            unsigned int dp = word ? d.y : d.x, zp = 0, dgp = 0, dup = 0;
            #pragma unroll
            for (int lane = 0; lane < 2; ++lane) {
                int shift = 16 * lane;
                float gf = bf16_to_float((unsigned short)(gp >> shift));
                float uf = bf16_to_float((unsigned short)(up >> shift));
                float s = sigmoidf_stable(gf);
                float a = gf * s;
                zp |= (unsigned int)float_to_bf16(a * uf) << shift;
                if (Backward) {
                    float dhf = bf16_to_float((unsigned short)(dp >> shift));
                    float prime = s + gf * s * (1.0f - s);
                    dgp |= (unsigned int)float_to_bf16((dhf * uf) * prime) << shift;
                    dup |= (unsigned int)float_to_bf16(dhf * a) << shift;
                }
            }
            if (word) { z.y = zp; dg.y = dgp; du.y = dup; }
            else { z.x = zp; dg.x = dgp; du.x = dup; }
        }
        h[output_index] = z;
        if (Backward) {
            grad[gate_index] = dg;
            grad[up_index] = du;
        }
    }
    """
    if xp.cuda.runtime.is_hip:
        code = code.replace("#include <cuda_fp16.h>", "#include <hip/hip_fp16.h>")
    try:
        module = xp.RawModule(
            code=code,
            options=("--std=c++11",),
            name_expressions=(
                "fp16_swiglu_fwd", "fp16_swiglu_fwd_strided",
                "bf16_swiglu_fwd", "bf16_swiglu_fwd_vec2",
                "bf16_swiglu_fwd_strided", "bf16_swiglu_bwd",
                "bf16_swiglu_bwd_strided", "bf16_swiglu_bwd_vec2",
                "bf16_swiglu_packed_vec4<false>", "bf16_swiglu_packed_vec4<true>",
            ),
        )
        module.get_function("fp16_swiglu_fwd")
        module.get_function("fp16_swiglu_fwd_strided")
        module.get_function("bf16_swiglu_fwd")
        module.get_function("bf16_swiglu_fwd_vec2")
        module.get_function("bf16_swiglu_fwd_strided")
        module.get_function("bf16_swiglu_bwd")
        module.get_function("bf16_swiglu_bwd_strided")
        module.get_function("bf16_swiglu_bwd_vec2")
        _FUSED_SWIGLU_MODULE = module
    except Exception:
        strict = os.environ.get("MINI_LLM_FUSED_SWIGLU_STRICT", "0").strip().lower()
        if strict not in {"0", "false", "off", "no"}:
            raise
        _FUSED_SWIGLU_DISABLED = True
        return None
    return _FUSED_SWIGLU_MODULE


def _swiglu_row_layout(x):
    """Return flattened row geometry for contiguous or 2-D packed views."""
    if x.ndim < 1 or int(x.strides[-1]) != int(x.dtype.itemsize):
        return None
    cols = int(x.shape[-1])
    if x.flags.c_contiguous:
        return int(x.size // cols), cols, cols
    if x.ndim == 2:
        return int(x.shape[0]), cols, int(x.strides[0] // x.dtype.itemsize)
    return None


def _fused_swiglu_forward(g, u):
    if not _fused_swiglu_enabled(g.dtype) or g.shape != u.shape:
        return None
    g_layout = _swiglu_row_layout(g)
    u_layout = _swiglu_row_layout(u)
    if g_layout is None or u_layout is None or g_layout[:2] != u_layout[:2]:
        return None
    module = _get_fused_swiglu_module()
    if module is None:
        return None
    rows, cols, g_row_stride = g_layout
    u_row_stride = u_layout[2]
    h = xp.empty(g.shape, dtype=g.dtype, order="C")
    n = int(g.size)
    if n == 0:
        return h
    threads = 256
    blocks = min(65535, max(1, (n + threads - 1) // threads))
    prefix = "bf16" if is_bfloat16_dtype(g.dtype) else "fp16"
    compact = g_row_stride == cols and u_row_stride == cols
    vectorized_bf16 = (
        compact
        and prefix == "bf16"
        and os.environ.get("MINI_LLM_SWIGLU_VEC2", "0").strip().lower()
        not in {"0", "false", "off", "no", ""}
        and n % 2 == 0
        and int(g.data.ptr) % 4 == 0
        and int(u.data.ptr) % 4 == 0
        and int(h.data.ptr) % 4 == 0
    )
    if vectorized_bf16:
        n_pairs = n // 2
        pair_blocks = min(65535, max(1, (n_pairs + threads - 1) // threads))
        module.get_function("bf16_swiglu_fwd_vec2")((pair_blocks,), (threads,), (
            g, u, h, np.int64(n_pairs),
        ))
    elif compact:
        module.get_function(f"{prefix}_swiglu_fwd")((blocks,), (threads,), (
            g, u, h, np.int64(n),
        ))
    else:
        module.get_function(f"{prefix}_swiglu_fwd_strided")((blocks,), (threads,), (
            g, u, h, np.int64(rows), np.int32(cols),
            np.int64(g_row_stride), np.int64(u_row_stride),
        ))
    return h


def _fused_swiglu_backward(dh, g, u, *, reuse_dh=False, reuse_g=False, out=None):
    """Write to fresh outputs, caller-owned inputs, or paired output views.

    Each thread loads its inputs before overwriting them. Reused buffers must
    be private to the caller and can alias only the corresponding input.
    """
    if not _fused_swiglu_enabled(g.dtype) or not is_bfloat16_dtype(dh.dtype):
        return None
    if dh.dtype != g.dtype or u.dtype != g.dtype:
        return None
    if dh.shape != g.shape or u.shape != g.shape or not dh.flags.c_contiguous:
        return None
    g_layout = _swiglu_row_layout(g)
    u_layout = _swiglu_row_layout(u)
    if g_layout is None or u_layout is None or g_layout[:2] != u_layout[:2]:
        return None
    module = _get_fused_swiglu_module()
    if module is None:
        return None
    rows, cols, g_row_stride = g_layout
    u_row_stride = u_layout[2]
    if out is None:
        dg = g if reuse_g and g.flags.c_contiguous else xp.empty(g.shape, dtype=g.dtype, order="C")
        du = dh if reuse_dh else xp.empty(u.shape, dtype=u.dtype, order="C")
        dg_row_stride = du_row_stride = cols
    else:
        dg, du = out
        dg_layout, du_layout = _swiglu_row_layout(dg), _swiglu_row_layout(du)
        if (dg.shape != g.shape or du.shape != u.shape or dg.dtype != g.dtype or du.dtype != u.dtype
                or dg_layout is None or du_layout is None):
            return None
        dg_row_stride, du_row_stride = dg_layout[2], du_layout[2]
    n = int(g.size)
    if n == 0:
        return dg, du
    threads = 256
    blocks = min(65535, max(1, (n + threads - 1) // threads))
    if g_row_stride == u_row_stride == dg_row_stride == du_row_stride == cols:
        if (dg is g and du is dh and n % 2 == 0
                and all(int(a.data.ptr) % 4 == 0 for a in (dh, g, u))
                and os.environ.get("MINI_LLM_SWIGLU_VEC2", "0").strip().lower()
                not in {"0", "false", "off", "no", ""}):
            pairs = n // 2
            pair_blocks = min(65535, (pairs + threads - 1) // threads)
            module.get_function("bf16_swiglu_bwd_vec2")((pair_blocks,), (threads,), (
                dh, g, u, dg, du, np.int64(pairs),
            ))
            return dg, du
        module.get_function("bf16_swiglu_bwd")((blocks,), (threads,), (
            dh, g, u, dg, du, np.int64(n),
        ))
    else:
        module.get_function("bf16_swiglu_bwd_strided")((blocks,), (threads,), (
            dh, g, u, dg, du,
            np.int64(rows), np.int32(cols),
            np.int64(g_row_stride), np.int64(u_row_stride),
            np.int64(dg_row_stride), np.int64(du_row_stride),
        ))
    return dg, du


def _fused_packed_swiglu(packed, *, dh=None, out_grad=None, inference=False):
    """Produce H and optionally packed dG/dU from one read of BF16 gate/up.

    The caller can use private packed input as out_grad, but dh and the
    projection must not alias. Unsupported layouts keep the original path.
    """
    if (not _fused_swiglu_enabled(packed.dtype, inference=inference) or not is_bfloat16_dtype(packed.dtype)
            or xp.cuda.runtime.is_hip or packed.ndim != 2 or not packed.flags.c_contiguous):
        return None
    rows, width = packed.shape
    if not 0 < rows <= 65535 or width == 0 or width % 8 or int(packed.data.ptr) % 8:
        return None
    h_shape = (rows, width // 2)
    if dh is not None:
        if (out_grad is None or dh.shape != h_shape or out_grad.shape != packed.shape
                or any(a.dtype != packed.dtype or not a.flags.c_contiguous or int(a.data.ptr) % 8
                       for a in (dh, out_grad))):
            return None
    module = _get_fused_swiglu_module()
    if module is None:
        return None
    h = xp.empty(h_shape, dtype=packed.dtype)
    name = 'bf16_swiglu_packed_vec4<false>' if dh is None else 'bf16_swiglu_packed_vec4<true>'
    threads, width4 = 128, width // 8
    module.get_function(name)(((width4 + threads - 1) // threads, rows), (threads,), (
        packed, packed if dh is None else dh, h, packed if dh is None else out_grad,
        np.int32(width4),
    ))
    return h


def _moe_recompute_gate_up_enabled(name=None):
    """Trade expert G/U tapes for GEMM replay, optionally for the first N layers.

    ``MINI_LLM_MOE_RECOMPUTE_GATE_UP_LAYERS`` leaves later-layer G/U tensors
    resident so reverse-order backward can release them first. When the limit is
    unset, the established all-layer behavior is preserved.
    """
    raw = os.environ.get("MINI_LLM_MOE_RECOMPUTE_GATE_UP", "0").strip().lower()
    if raw in {"0", "false", "off", "no", ""}:
        return False
    raw_layers = os.environ.get("MINI_LLM_MOE_RECOMPUTE_GATE_UP_LAYERS")
    if raw_layers is None:
        return True
    try:
        layers = int(raw_layers)
    except ValueError as exc:
        raise ValueError(
            "MINI_LLM_MOE_RECOMPUTE_GATE_UP_LAYERS must be an integer"
        ) from exc
    if not 0 <= layers <= 1024:
        raise ValueError(
            "MINI_LLM_MOE_RECOMPUTE_GATE_UP_LAYERS must be between 0 and 1024"
        )
    layer_match = re.search(r"(?:^|\.)blocks\.(\d+)(?:\.|$)", name or "")
    return layers > 0 and (layer_match is None or int(layer_match.group(1)) < layers)


def _moe_cpu_offload_enabled(name):
    """Select the first N MoE layers for pinned-memory G/U offload.

    Only the compact expert activations are moved; routing, the original MoE
    input and all other Transformer caches remain on the GPU.  Unnamed MoE
    fixtures are eligible for unit tests.
    """
    raw = os.environ.get("MINI_LLM_MOE_OFFLOAD_GATE_UP", "0").strip().lower()
    if raw in {"0", "false", "off", "no", ""}:
        return False
    if BACKEND_NAME != "cupy":
        raise RuntimeError("MoE pinned activation offload requires MINI_LLM_BACKEND=cupy")
    if _moe_recompute_gate_up_enabled():
        raise ValueError(
            "MINI_LLM_MOE_OFFLOAD_GATE_UP and MINI_LLM_MOE_RECOMPUTE_GATE_UP "
            "are mutually exclusive"
        )
    try:
        layers = int(os.environ.get("MINI_LLM_MOE_OFFLOAD_LAYERS", "6"))
    except ValueError as exc:
        raise ValueError("MINI_LLM_MOE_OFFLOAD_LAYERS must be an integer") from exc
    if not 0 <= layers <= 1024:
        raise ValueError("MINI_LLM_MOE_OFFLOAD_LAYERS must be between 0 and 1024")
    layer_match = re.search(r"(?:^|\.)blocks\.(\d+)(?:\.|$)", name)
    return layers > 0 and (layer_match is None or int(layer_match.group(1)) < layers)


class _PinnedMoEProjection:
    """Exact BF16/FP32 G/U tape stored as bytes in CUDA pinned host memory.

    D2H starts after a producer event and runs on the layer's offload stream.
    Source GPU references remain alive until ``finish_offload``.  Restoring
    onto the *current* CUDA stream provides correct H2D -> GEMM ordering.
    The ticket stays in the training tape until all backward kernels complete,
    thereby retaining the pinned source during asynchronous H2D transfer.
    """

    def __init__(self, g, u, *, stream, packed=None):
        if BACKEND_NAME != "cupy":
            raise RuntimeError("Pinned projection storage is only supported on CUDA")
        if g.dtype != u.dtype or g.shape != u.shape:
            raise ValueError("Offloaded gate and up must have identical dtype/shape")
        self.shape = tuple(g.shape)
        self.dtype = g.dtype
        self.nbytes = int(g.nbytes + u.nbytes)
        self.part_bytes = int(g.nbytes)
        self.packed = packed is not None
        self.host = xp.cuda.alloc_pinned_memory(self.nbytes)
        self._sources = (packed,) if self.packed else (g, u)
        if self.packed:
            if not packed.flags.c_contiguous or packed.nbytes != self.nbytes:
                raise ValueError("Packed gate/up source must be contiguous")
        elif not g.flags.c_contiguous or not u.flags.c_contiguous:
            raise ValueError("Gate/up sources must be contiguous for byte-copy offload")
        producer_ready = xp.cuda.Event()
        producer_ready.record(xp.cuda.get_current_stream())
        stream.wait_event(producer_ready)
        copy_kind = xp.cuda.runtime.memcpyDeviceToHost
        ptr = int(self.host.ptr)
        if self.packed:
            xp.cuda.runtime.memcpyAsync(
                ptr, int(packed.data.ptr), self.nbytes, copy_kind, stream.ptr
            )
        else:
            xp.cuda.runtime.memcpyAsync(
                ptr, int(g.data.ptr), self.part_bytes, copy_kind, stream.ptr
            )
            xp.cuda.runtime.memcpyAsync(
                ptr + self.part_bytes, int(u.data.ptr), self.part_bytes,
                copy_kind, stream.ptr,
            )
        self._offload_done = xp.cuda.Event()
        self._offload_done.record(stream)

    def finish_offload(self):
        """Wait before releasing device allocation owners (one wait per layer)."""
        if self._sources is not None:
            self._offload_done.synchronize()
            self._sources = None

    def to_device(self):
        if self._sources is not None:
            raise RuntimeError("MoE offload must finish before backward prefetch")
        current = xp.cuda.get_current_stream()
        kind = xp.cuda.runtime.memcpyHostToDevice
        if self.packed:
            packed = xp.empty((*self.shape[:-1], self.shape[-1] * 2), dtype=self.dtype)
            xp.cuda.runtime.memcpyAsync(
                int(packed.data.ptr), int(self.host.ptr), self.nbytes, kind,
                current.ptr,
            )
            g = packed[..., :self.shape[-1]]
            u = packed[..., self.shape[-1]:]
        else:
            g = xp.empty(self.shape, dtype=self.dtype)
            u = xp.empty(self.shape, dtype=self.dtype)
            xp.cuda.runtime.memcpyAsync(
                int(g.data.ptr), int(self.host.ptr), self.part_bytes, kind,
                current.ptr,
            )
            xp.cuda.runtime.memcpyAsync(
                int(u.data.ptr), int(self.host.ptr) + self.part_bytes,
                self.part_bytes, kind, current.ptr,
            )
        self._restore_done = xp.cuda.Event()
        self._restore_done.record(current)
        return g, u

    def finish_restore(self):
        # The tape may be destroyed after the layer's backward returns.  Wait
        # only for H2D reads to finish before pinned storage becomes recyclable.
        done = getattr(self, "_restore_done", None)
        if done is not None:
            done.synchronize()
            self._restore_done = None


def _concurrent_experts_enabled(dtype):
    """Whether to overlap independent sparse experts on CUDA streams.

    This path is deliberately BF16/CuPy-only.  Experts have disjoint
    parameters, so their FFN math and parameter-gradient updates can execute
    independently.  Token/output scatters remain on the caller stream after
    explicit event waits because top-k experts may target the same token.
    """
    raw = os.environ.get("MINI_LLM_CONCURRENT_EXPERTS", "0").strip().lower()
    return (
        BACKEND_NAME == "cupy"
        and is_bfloat16_dtype(dtype)
        and raw not in {"0", "false", "off", "no", ""}
    )


def _concurrent_expert_stream_count(n_experts):
    raw = os.environ.get("MINI_LLM_EXPERT_STREAMS", "2").strip()
    try:
        count = int(raw)
    except ValueError:
        count = 2
    return max(1, min(int(n_experts), count))


def _expert_dx_accumulate_enabled(dtype):
    """Accumulate the second BF16 expert input-gradient GEMM into the first."""
    raw = os.environ.get("MINI_LLM_EXPERT_DX_ACCUMULATE", "0").strip().lower()
    return (
        BACKEND_NAME == "cupy"
        and is_bfloat16_dtype(dtype)
        and raw not in {"0", "false", "off", "no"}
    )


def _fused_expert_gemm_enabled():
    """Enable the checkpoint-compatible fused SwiGLU projection path.

    The optimization packs the two independent gate/up matrices transiently
    and evaluates them with one larger GEMM.  It can be disabled at runtime
    for A/B performance checks without changing model parameters or
    checkpoints.
    """
    raw = os.environ.get("MINI_LLM_FUSED_EXPERT_GEMM", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


class ExpertFFN:
    """
    Single expert FFN using SwiGLU structure.
    
    This is a standalone expert that can be composed into a Mixture of Experts.
    """

    def __init__(
        self, d_model, d_ff, input_std, output_std, rng, name="expert", dtype="float32"
    ):
        """
        Initialize the expert FFN.
        
        Args:
            d_model: Model dimension
            d_ff: FFN hidden dimension
            input_std: Standard deviation for weight initialization
            output_std: Standard deviation for down projection
            rng: Random stream
            name: Name prefix for parameters
            dtype: Data type
        """
        from ..parameter import Parameter

        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        std = input_std
        self.W_gate = Parameter(
            xp.asarray(rng.normal((d_model, d_ff), std=std, dtype=dtype)),
            name=f"{name}.W_gate"
        )
        self.W_up = Parameter(
            xp.asarray(rng.normal((d_model, d_ff), std=std, dtype=dtype)),
            name=f"{name}.W_up"
        )
        self.W_down = Parameter(
            xp.asarray(rng.normal((d_ff, d_model), std=output_std, dtype=dtype)),
            name=f"{name}.W_down"
        )

    def parameters(self):
        """Return trainable parameters."""
        return [self.W_gate, self.W_up, self.W_down]

    def zero_grad(self):
        """Zero out gradients."""
        self.W_gate.zero_grad()
        self.W_up.zero_grad()
        self.W_down.zero_grad()

    @classmethod
    def reset_forward_count(cls):
        """Reset the forward call counter."""
        cls._forward_call_count = 0

    @classmethod
    def get_forward_count(cls):
        """Get the total number of forward calls since last reset."""
        return cls._forward_call_count

    _forward_call_count = 0  # Class-level counter for profiling

    def gate_up_replay_cache(self, *, retain_gate_up):
        if retain_gate_up or not _moe_recompute_gate_up_enabled(self.W_gate.name):
            return None
        # Backward rebuilds G/U with the same GEMM layout as forward.
        return {"recompute_gate_up": True, "packed_gate_up": _fused_expert_gemm_enabled()}

    def forward(self, x, return_cache=True, cache_input=True, *, offload_stream=None,
                retain_gate_up=False):
        """
        Forward pass through the expert.
        
        G = X W_gate
        U = X W_up
        A = SiLU(G)
        H = A * U
        Y = H W_down
        
        Args:
            x: Input tensor of shape (B, T, d_model)
            
        Returns:
            y: Output tensor of shape (B, T, d_model)
            cache: Dictionary for backward pass (contains minimal intermediates)
        """
        # Increment forward call counter
        ExpertFFN._forward_call_count += 1
        
        if _fused_expert_gemm_enabled():
            # W_gate and W_up remain independent Parameters so checkpoint and
            # optimizer state layout stay unchanged.  Packing is only a
            # transient contiguous copy; the larger GEMM amortizes launch
            # overhead and gives cuBLAS more work per invocation.
            with moe_detail_scope("moe.expert.pack_gate_up"):
                w_gate_up = xp.concatenate((self.W_gate.data, self.W_up.data), axis=1)
            with moe_detail_scope("moe.expert.gate_up_gemm"):
                gate_up = x @ w_gate_up
            g = gate_up[..., : self.d_ff]
            u = gate_up[..., self.d_ff :]
        else:
            with moe_detail_scope("moe.expert.gate_gemm"):
                g = x @ self.W_gate.data
            with moe_detail_scope("moe.expert.up_gemm"):
                u = x @ self.W_up.data
        with moe_detail_scope("moe.expert.swiglu"):
            h = _fused_swiglu_forward(g, u)
            if h is None:
                a = silu(g)
                h = a * u
        with moe_detail_scope("moe.expert.down_gemm"):
            y = h @ self.W_down.data
        
        if not return_cache:
            return y

        # Memory-oriented training cache.  ``a = SiLU(g)`` and
        # ``h = a * u`` are cheap elementwise intermediates and are therefore
        # recomputed in backward rather than retained for every routed token.
        # At long context this removes two d_ff-sized BF16 activation caches
        # per expert assignment without adding any extra GEMM work.
        # 0055A: the parent Experts dispatcher already retains the original
        # MoE input and routing plan.  Keeping every gathered expert_x here
        # duplicates all routed tokens (top-k times) until backward.  Cache only
        # the two expensive SwiGLU projection activations; the dispatcher
        # regathers expert_x from the original input during backward.
        cache = self.gate_up_replay_cache(retain_gate_up=retain_gate_up)
        if cache is None:
            if offload_stream is not None:
                # The parent dispatcher synchronizes D2H transfers before
                # releasing their GPU source allocations.
                cache = {"offloaded_gu": _PinnedMoEProjection(
                    g, u, stream=offload_stream,
                    packed=gate_up if _fused_expert_gemm_enabled() else None,
                )}
            else:
                cache = {"g": g, "u": u}
        if cache_input:
            cache["x"] = x
        
        return y, cache

    def backward(
        self, dy, cache, *, x=None, route_weights=None, return_route_dweights=False,
        accumulate_parameter_grads=True,
    ):
        """Backward pass through the expert.

        ``0055A`` optionally accepts unweighted routed ``dy`` together with the
        selected ``route_weights``.  This lets the same down-projection GEMM
        provide the expert-path gradient while computing ``dL/d(route_weight)``
        from the cached hidden activation, so the full expert output no longer
        has to be retained from forward.

        Args:
            dy: Gradient w.r.t. expert output.  When ``route_weights`` is
                supplied this is the *unweighted* upstream MoE gradient.
            cache: Expert cache containing the expensive G/U projections.
            x: Regathered expert input.  Legacy caches may omit this argument
               and retain ``cache["x"]`` instead.
            route_weights: Optional selected router weights for this expert.
            return_route_dweights: Also return dL/d(selected router weight).

        Returns:
            dx, or ``(dx, droute_weights)`` when requested.
        """
        if x is None:
            x = cache.get("x")
        if x is None:
            raise ValueError("ExpertFFN.backward requires x or a legacy cache['x']")
        if cache.get("recompute_gate_up", False):
            # The weights have not changed between forward and backward.
            # Recompute G/U one expert at a time, after regathering its routed
            # tokens, to avoid keeping every expert's projection activations
            # alive across all Transformer layers. All parameter, input and
            # router gradients below remain the original exact formulation.
            with moe_detail_scope("moe.expert.recompute_gate_up"):
                if cache["packed_gate_up"]:
                    packed = xp.concatenate(
                        (self.W_gate.data, self.W_up.data), axis=1
                    )
                    gate_up = x @ packed
                    g = gate_up[..., : self.d_ff]
                    u = gate_up[..., self.d_ff :]
                else:
                    g = x @ self.W_gate.data
                    u = x @ self.W_up.data
        elif "offloaded_gu" in cache:
            with moe_detail_scope("moe.expert.restore_pinned_gate_up"):
                g, u = cache["offloaded_gu"].to_device()
        else:
            g = cache["g"]
            u = cache["u"]

        # Only down-weight and router gradients need H. Input-only backward
        # needs G/U and dH, not the forward SwiGLU output.
        needs_h = accumulate_parameter_grads or (route_weights is not None and return_route_dweights)
        if needs_h:
            with moe_detail_scope("moe.expert.recompute"):
                h = _fused_swiglu_forward(g, u)
                fused_swiglu = h is not None
                if not fused_swiglu:
                    a = silu(g)
                    h = a * u
            h_2d = h.reshape(-1, h.shape[-1])
        else:
            # Try the fused backward directly, without running a forward kernel
            # just to discover whether fusion is supported.
            fused_swiglu = True

        raw_dy_2d = dy.reshape(-1, dy.shape[-1])
        if accumulate_parameter_grads:
            x_2d = x.reshape(-1, x.shape[-1])
        route_dweights = None

        if route_weights is not None:
            route_weights_2d = route_weights.reshape(-1, 1)
            # Parameter gradients must see the same weighted branch gradient as
            # before 0055A.  The expert-output cache is avoided by deriving the
            # router gradient from H and the down-projection input gradient:
            #   dL/dw = <raw_dy, H W_down>
            #          = <raw_dy W_down^T, H>.
            weighted_dy_2d = raw_dy_2d * route_weights_2d
        else:
            route_weights_2d = None
            weighted_dy_2d = raw_dy_2d

        if accumulate_parameter_grads:
            with moe_detail_scope("moe.expert.down_wgrad"):
                self.W_down.grad += _down_projection_wgrad(h_2d, weighted_dy_2d)

        if needs_h and route_weights_2d is None:
            # H was last used by the down weight gradient. Release it before
            # allocating dH, not after: each is 512 MiB at 65K Model B width.
            del h_2d, h
        with moe_detail_scope("moe.expert.down_dx"):
            if route_weights_2d is None:
                dh = weighted_dy_2d @ self.W_down.data.T
            else:
                # Compute the unweighted down-projection input gradient once.
                # It supplies dL/dw and is then weighted for the expert path.
                dh_raw = raw_dy_2d @ self.W_down.data.T
                if return_route_dweights:
                    with moe_detail_scope("moe.dispatch.router_wgrad"):
                        route_dweights = xp.sum(
                            dh_raw * h_2d, axis=-1, dtype=xp.float32
                        )
                dh = dh_raw * route_weights_2d

        if return_route_dweights and route_weights_2d is None:
            raise ValueError(
                "return_route_dweights=True requires route_weights"
            )

        # The down-projection and optional router gradients are done with H.
        # Release both views before allocating the full-size SwiGLU gradients.
        if needs_h and route_weights_2d is not None:
            del h_2d, h
        with moe_detail_scope("moe.expert.swiglu_bwd"):
            owned_replay = (route_weights_2d is None
                            and cache.get("recompute_gate_up", False)
                            and dh.shape[0] > 8192)
            fused_grads = (
                _fused_swiglu_backward(
                    dh,
                    g.reshape(dh.shape),
                    u.reshape(dh.shape),
                    reuse_dh=owned_replay,
                    reuse_g=(owned_replay and BACKEND_NAME == "cupy"
                             and not xp.cuda.runtime.is_hip
                             and not cache["packed_gate_up"]),
                )
                if fused_swiglu
                else None
            )
            if fused_grads is not None:
                dg, du = fused_grads
            else:
                if fused_swiglu:
                    a = silu(g)
                da = dh * u.reshape(-1, u.shape[-1])
                du = dh * a.reshape(-1, a.shape[-1])
                dg = da * silu_prime(g.reshape(-1, g.shape[-1]))
        del g, u, dh

        if _fused_expert_gemm_enabled():
            # The concatenated d[G,U] matrix lets both parameter gradients be
            # produced by one GEMM, and the same packed weights turn the two
            # input-gradient GEMMs plus add into one GEMM.
            with moe_detail_scope("moe.expert.pack_dgate_up"):
                dgate_up = xp.concatenate((dg, du), axis=-1)
            if accumulate_parameter_grads:
                with moe_detail_scope("moe.expert.gate_up_wgrad"):
                    dweight_gate_up = x_2d.T @ dgate_up
                    split = self.d_ff
                    self.W_gate.grad += dweight_gate_up[:, :split]
                    self.W_up.grad += dweight_gate_up[:, split:]

            with moe_detail_scope("moe.expert.pack_weights_bwd"):
                w_gate_up = xp.concatenate((self.W_gate.data, self.W_up.data), axis=1)
            with moe_detail_scope("moe.expert.gate_up_dx"):
                dx = dgate_up @ w_gate_up.T
        else:
            if accumulate_parameter_grads:
                with moe_detail_scope("moe.expert.gate_wgrad"):
                    self.W_gate.grad += x_2d.T @ dg
                with moe_detail_scope("moe.expert.up_wgrad"):
                    self.W_up.grad += x_2d.T @ du
            if _expert_dx_accumulate_enabled(dg.dtype):
                with moe_detail_scope("moe.expert.gate_dx"):
                    dx = dg @ self.W_gate.data.T
                with moe_detail_scope("moe.expert.up_dx"):
                    dx_up = du @ self.W_up.data.T
                with moe_detail_scope("moe.expert.dx_add_inplace"):
                    xp.add(dx, dx_up, out=dx)
            else:
                with moe_detail_scope("moe.expert.gate_dx"):
                    dx_gate = dg @ self.W_gate.data.T
                with moe_detail_scope("moe.expert.up_dx"):
                    dx_up = du @ self.W_up.data.T
                with moe_detail_scope("moe.expert.dx_add"):
                    dx = dx_gate + dx_up
        dx = dx.reshape(dy.shape)

        if return_route_dweights:
            return dx, route_dweights
        return dx



class Experts:
    """
    Mixture of Expert FFN layers with sparse expert evaluation.
    
    Only evaluates the unique experts that are selected, not all experts.
    Uses vectorized operations for each expert's full batch computation.
    """

    def __init__(
        self, d_model, d_ff, n_experts, input_std, output_std, rng, name="experts", dtype="float32"
    ):
        """
        Initialize the experts.
        
        Args:
            d_model: Model dimension
            d_ff: FFN hidden dimension for each expert
            n_experts: Number of experts
            input_std: Standard deviation for weight initialization
            output_std: Standard deviation for down projections
            rng: Random stream
            name: Name prefix for parameters
            dtype: Data type
        """
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.name = str(name)
        self._offload_stream = None
        # Lazily-created non-blocking CUDA streams used only by the opt-in
        # concurrent-expert path.  Keeping them on the Experts instance avoids
        # stream creation in the hot loop.
        self._expert_streams = []
        
        # Create n_experts ExpertFFN layers
        self.experts = []
        for i in range(n_experts):
            expert = ExpertFFN(
                d_model=d_model,
                d_ff=d_ff,
                input_std=input_std,
                output_std=output_std,
                rng=rng,
                name=f"{name}.expert_{i}",
                dtype=dtype
            )
            self.experts.append(expert)

    def parameters(self):
        """Return all trainable parameters from all experts."""
        params = []
        for expert in self.experts:
            params.extend(expert.parameters())
        return params

    def zero_grad(self):
        """Zero out gradients for all experts."""
        for expert in self.experts:
            expert.zero_grad()

    def reset_forward_count(self):
        """Reset forward call counters for all experts."""
        for expert in self.experts:
            ExpertFFN.reset_forward_count()

    def get_forward_count(self):
        """Get the total number of forward calls from all experts."""
        # The counter is shared across all instances via class variable
        return ExpertFFN.get_forward_count()

    def _get_expert_streams(self):
        """Return a persistent pool of non-blocking CUDA streams."""
        count = _concurrent_expert_stream_count(self.n_experts)
        if len(self._expert_streams) != count:
            self._expert_streams = [
                xp.cuda.Stream(non_blocking=True) for _ in range(count)
            ]
        return self._expert_streams

    @staticmethod
    def _record_ready_event():
        """Record all caller-stream work that expert streams must depend on."""
        event = xp.cuda.Event()
        event.record()
        return event

    @staticmethod
    def _wait_for_expert_events(events):
        """Make the caller stream depend on every launched expert stream."""
        current = xp.cuda.get_current_stream()
        for event in events:
            current.wait_event(event)

    def _forward_concurrent(
        self, x, weights, expert_indices, routing_plan, return_cache
    ):
        """Sparse expert forward with independent experts overlapped on streams.

        0055A keeps only the expensive G/U expert activations.  Gathered expert
        inputs and expert outputs are intentionally not retained; both can be
        reconstructed from the original MoE input/routing plan during backward.
        """
        batch_size, seq_len, d_model = x.shape
        N = batch_size * seq_len
        x_flat = x.reshape(N, d_model)

        with moe_detail_scope("moe.dispatch.fwd_alloc"):
            y_flat = xp.zeros((N, d_model), dtype=x.dtype)

        streams = self._get_expert_streams()
        ready = self._record_ready_event()
        for stream in streams:
            stream.wait_event(ready)

        pending = []
        expert_caches = {}

        for exp_idx in range(self.n_experts):
            token_indices, slot_indices, expert_weights = (
                routing_plan.get_expert_assignments(exp_idx)
            )
            if routing_plan.get_assignment_count(exp_idx) == 0:
                continue

            stream = streams[exp_idx % len(streams)]
            with stream:
                with moe_detail_scope("moe.dispatch.fwd_gather"):
                    expert_x = x_flat[token_indices]
                if return_cache:
                    with moe_detail_scope("moe.expert.forward_total"):
                        expert_out, expert_cache = self.experts[exp_idx].forward(
                            expert_x, cache_input=False
                        )
                else:
                    with moe_detail_scope("moe.expert.forward_total"):
                        expert_out = self.experts[exp_idx].forward(
                            expert_x, return_cache=False
                        )
                    expert_cache = None
                done = xp.cuda.Event()
                done.record()

            pending.append(
                (exp_idx, token_indices, expert_weights, expert_out, expert_cache, done)
            )

        self._wait_for_expert_events([item[-1] for item in pending])

        # Preserve deterministic serialized scatter semantics.  Do not put
        # expert_out in the backward cache; after the scatter it can die here.
        for exp_idx, token_indices, expert_weights, expert_out, expert_cache, _ in pending:
            if return_cache:
                expert_caches[exp_idx] = expert_cache
            with moe_detail_scope("moe.dispatch.fwd_weight"):
                weighted_out = expert_weights[:, xp.newaxis] * expert_out
            with moe_detail_scope("moe.dispatch.fwd_scatter"):
                y_flat[token_indices] += weighted_out

        y = y_flat.reshape(batch_size, seq_len, d_model)
        if not return_cache:
            return y
        return y, {
            "x": x,
            "expert_caches": expert_caches,
            "routing_plan": routing_plan,
        }

    def _backward_concurrent(
        self, dy, cache, return_dweights, output_scale=None,
        return_output_scale_grad=False,
    ):
        """Sparse expert backward with independent expert math overlapped.

        ``output_scale`` gates the complete MoE output.  Ordinary expert and
        router gradients see the scaled branch, while raw route-weight
        derivatives are reused to accumulate dL/d(output_scale) without
        retaining expert outputs from forward.
        """
        x = cache["x"]
        routing_plan = cache.get("routing_plan")
        if routing_plan is None:
            return None

        batch_size, seq_len, d_model = x.shape
        N = batch_size * seq_len
        k = int(routing_plan.k)
        x_flat = x.reshape(N, d_model)
        dy_flat = dy.reshape(N, d_model)

        with moe_detail_scope("moe.dispatch.bwd_alloc"):
            dx_flat = xp.zeros((N, d_model), dtype=x.dtype)
            dweights_flat = (
                xp.zeros((N, k), dtype=xp.float32) if return_dweights else None
            )
            output_scale_grad = (
                xp.asarray(0.0, dtype=xp.float32)
                if return_output_scale_grad else None
            )

        expert_caches = cache.get("expert_caches", {})
        active_experts = [
            exp_idx
            for exp_idx in range(self.n_experts)
            if routing_plan.get_assignment_count(exp_idx) > 0
        ]
        if any(exp_idx not in expert_caches for exp_idx in active_experts):
            return None

        streams = self._get_expert_streams()
        ready = self._record_ready_event()
        for stream in streams:
            stream.wait_event(ready)

        pending = []
        for exp_idx in active_experts:
            token_indices, slot_indices, expert_weights = (
                routing_plan.get_expert_assignments(exp_idx)
            )
            expert_cache = expert_caches[exp_idx]
            stream = streams[exp_idx % len(streams)]
            with stream:
                with moe_detail_scope("moe.dispatch.bwd_gather"):
                    expert_x = x_flat[token_indices]
                    raw_expert_dy = dy_flat[token_indices]

                with moe_detail_scope("moe.expert.backward_total"):
                    need_raw_dweights = return_dweights or return_output_scale_grad
                    effective_weights = (
                        expert_weights
                        if output_scale is None
                        else expert_weights * output_scale
                    )
                    if need_raw_dweights:
                        expert_dx, raw_dweight_values = self.experts[exp_idx].backward(
                            raw_expert_dy,
                            expert_cache,
                            x=expert_x,
                            route_weights=effective_weights,
                            return_route_dweights=True,
                        )
                        dweight_values = (
                            raw_dweight_values
                            if output_scale is None
                            else raw_dweight_values * output_scale
                        ) if return_dweights else None
                    else:
                        expert_dx = self.experts[exp_idx].backward(
                            raw_expert_dy,
                            expert_cache,
                            x=expert_x,
                            route_weights=effective_weights,
                        )
                        raw_dweight_values = None
                        dweight_values = None
                done = xp.cuda.Event()
                done.record()

            pending.append(
                (token_indices, slot_indices, expert_weights, dweight_values,
                 raw_dweight_values, expert_dx, done)
            )

        self._wait_for_expert_events([item[-1] for item in pending])

        for (
            token_indices, slot_indices, expert_weights, dweight_values,
            raw_dweight_values, expert_dx, _,
        ) in pending:
            if return_dweights:
                with moe_detail_scope("moe.dispatch.router_wgrad_scatter"):
                    dweights_flat[token_indices, slot_indices] = dweight_values
            if return_output_scale_grad:
                output_scale_grad += xp.sum(
                    expert_weights.astype(xp.float32, copy=False)
                    * raw_dweight_values.astype(xp.float32, copy=False),
                    dtype=xp.float32,
                )
            with moe_detail_scope("moe.dispatch.bwd_scatter"):
                dx_flat[token_indices] += expert_dx

        dx = dx_flat.reshape(batch_size, seq_len, d_model)
        if return_dweights and return_output_scale_grad:
            return dx, dweights_flat.reshape(batch_size, seq_len, k), output_scale_grad
        if return_dweights:
            return dx, dweights_flat.reshape(batch_size, seq_len, k)
        if return_output_scale_grad:
            return dx, output_scale_grad
        return dx

    def forward(
        self, x, weights, expert_indices, routing_plan: RoutingPlan = None,
        n_experts: int = None, return_cache=True
    ):
        """Forward pass through sparsely-routed experts.

        0055A's training cache stores only the original MoE input, routing plan,
        and each expert's expensive G/U activations.  It deliberately avoids
        retaining gathered expert_x, expert outputs, or the MoE output itself.
        """
        batch_size, seq_len, d_model = x.shape
        k = weights.shape[-1]
        N = batch_size * seq_len
        x_flat = x.reshape(N, d_model)

        if n_experts is None:
            n_experts = self.n_experts
        if routing_plan is None:
            routing_plan = RoutingPlan.from_router_outputs(
                expert_indices, weights, k, n_experts=self.n_experts
            )

        offload = bool(return_cache and _moe_cpu_offload_enabled(self.name))
        if offload and _concurrent_experts_enabled(x.dtype):
            raise RuntimeError(
                "Pinned MoE offload does not yet support concurrent expert streams; "
                "set MINI_LLM_CONCURRENT_EXPERTS=0"
            )
        if offload and self._offload_stream is None:
            self._offload_stream = xp.cuda.Stream(non_blocking=True)

        if _concurrent_experts_enabled(x.dtype):
            return self._forward_concurrent(
                x, weights, expert_indices, routing_plan, return_cache
            )

        with moe_detail_scope("moe.dispatch.fwd_alloc"):
            y_flat = xp.zeros((N, d_model), dtype=x.dtype)

        expert_caches = {}

        for exp_idx in range(self.n_experts):
            token_indices, slot_indices, expert_weights = (
                routing_plan.get_expert_assignments(exp_idx)
            )
            if routing_plan.get_assignment_count(exp_idx) == 0:
                continue

            with moe_detail_scope("moe.dispatch.fwd_gather"):
                expert_x = x_flat[token_indices]

            if return_cache:
                with moe_detail_scope("moe.expert.forward_total"):
                    expert_out, expert_cache = self.experts[exp_idx].forward(
                        expert_x, cache_input=False,
                        offload_stream=self._offload_stream if offload else None,
                    )
                expert_caches[exp_idx] = expert_cache
            else:
                with moe_detail_scope("moe.expert.forward_total"):
                    expert_out = self.experts[exp_idx].forward(
                        expert_x, return_cache=False
                    )

            with moe_detail_scope("moe.dispatch.fwd_weight"):
                weighted_out = expert_weights[:, xp.newaxis] * expert_out
            with moe_detail_scope("moe.dispatch.fwd_scatter"):
                y_flat[token_indices] += weighted_out

        # D2H runs on a dedicated stream and overlaps with later experts in
        # this layer.  Finish at the *layer boundary* so device source buffers
        # can be safely returned to CuPy's pool before the next MoE layer.
        # This conservative boundary wait is intentional: async lifetime and
        # numerical correctness come first; cross-layer overlap is separate.
        if offload:
            for expert_cache in expert_caches.values():
                expert_cache["offloaded_gu"].finish_offload()

        y = y_flat.reshape(batch_size, seq_len, d_model)
        if not return_cache:
            return y

        return y, {
            "x": x,
            "expert_caches": expert_caches,
            "routing_plan": routing_plan,
        }

    def backward(
        self, dy, cache, return_dweights=False, *, output_scale=None,
        return_output_scale_grad=False,
    ):
        """Backward pass through sparsely-routed experts.

        When ``output_scale`` is provided, the whole MoE branch is interpreted
        as ``alpha * MoE(x)``.  Expert-path and router gradients are scaled by
        alpha, while the raw per-route output derivatives are reused to obtain
        dL/d(alpha).
        """
        x = cache["x"]
        routing_plan = cache.get("routing_plan")
        batch_size, seq_len, d_model = x.shape
        N = batch_size * seq_len
        x_flat = x.reshape(N, d_model)
        dy_flat = dy.reshape(N, d_model)

        if routing_plan is not None:
            k = int(routing_plan.k)
            weights = None
            expert_indices = None
            weights_flat = None
            expert_indices_flat = None
        else:
            weights = cache["weights"]
            expert_indices = cache["expert_indices"]
            k = int(weights.shape[-1])
            weights_flat = weights.reshape(N, k)
            expert_indices_flat = expert_indices.reshape(N, k)

        with moe_detail_scope("moe.dispatch.bwd_alloc"):
            dx_flat = xp.zeros((N, d_model), dtype=x.dtype)
            dweights_flat = (
                xp.zeros((N, k), dtype=xp.float32) if return_dweights else None
            )
            output_scale_grad = (
                xp.asarray(0.0, dtype=xp.float32)
                if return_output_scale_grad else None
            )

        expert_caches = cache.get("expert_caches", {})

        if _concurrent_experts_enabled(x.dtype):
            concurrent = self._backward_concurrent(
                dy,
                cache,
                return_dweights=return_dweights,
                output_scale=output_scale,
                return_output_scale_grad=return_output_scale_grad,
            )
            if concurrent is not None:
                return concurrent

        fallback_token_ids = None
        fallback_slot_ids = None
        fallback_weights = None

        for exp_idx in range(self.n_experts):
            if routing_plan is not None:
                token_indices, slot_indices, expert_weights = (
                    routing_plan.get_expert_assignments(exp_idx)
                )
                if routing_plan.get_assignment_count(exp_idx) == 0:
                    continue
            else:
                expert_selected = (expert_indices_flat == exp_idx)
                if fallback_token_ids is None:
                    fallback_token_ids = xp.repeat(xp.arange(N), k)
                    fallback_slot_ids = xp.tile(xp.arange(k), N)
                    fallback_weights = weights_flat.reshape(-1)

                flat_mask = expert_selected.reshape(-1)
                token_indices = fallback_token_ids[flat_mask]
                slot_indices = fallback_slot_ids[flat_mask]
                expert_weights = fallback_weights[flat_mask]
                if len(token_indices) == 0:
                    continue

            with moe_detail_scope("moe.dispatch.bwd_gather"):
                expert_x = x_flat[token_indices]
                raw_expert_dy = dy_flat[token_indices]

            expert_cache = expert_caches.get(exp_idx)
            if expert_cache is None:
                _, expert_cache = self.experts[exp_idx].forward(expert_x)

            with moe_detail_scope("moe.expert.backward_total"):
                need_raw_dweights = return_dweights or return_output_scale_grad
                effective_weights = (
                    expert_weights
                    if output_scale is None
                    else expert_weights * output_scale
                )
                if need_raw_dweights:
                    expert_dx, raw_dweight_values = self.experts[exp_idx].backward(
                        raw_expert_dy,
                        expert_cache,
                        x=expert_x,
                        route_weights=effective_weights,
                        return_route_dweights=True,
                    )
                    if return_dweights:
                        dweight_values = (
                            raw_dweight_values
                            if output_scale is None
                            else raw_dweight_values * output_scale
                        )
                        dweights_flat[token_indices, slot_indices] = dweight_values
                    if return_output_scale_grad:
                        output_scale_grad += xp.sum(
                            expert_weights.astype(xp.float32, copy=False)
                            * raw_dweight_values.astype(xp.float32, copy=False),
                            dtype=xp.float32,
                        )
                else:
                    expert_dx = self.experts[exp_idx].backward(
                        raw_expert_dy,
                        expert_cache,
                        x=expert_x,
                        route_weights=effective_weights,
                    )

            with moe_detail_scope("moe.dispatch.bwd_scatter"):
                dx_flat[token_indices] += expert_dx

        # Guarantee asynchronous H2D has finished before training-tape pinned
        # buffers can be reclaimed.  This is a bounded layer-level wait.
        for expert_cache in expert_caches.values():
            ticket = expert_cache.get("offloaded_gu") if expert_cache else None
            if ticket is not None:
                ticket.finish_restore()

        dx = dx_flat.reshape(batch_size, seq_len, d_model)
        if return_dweights and return_output_scale_grad:
            return dx, dweights_flat.reshape(batch_size, seq_len, k), output_scale_grad
        if return_dweights:
            return dx, dweights_flat.reshape(batch_size, seq_len, k)
        if return_output_scale_grad:
            return dx, output_scale_grad
        return dx
