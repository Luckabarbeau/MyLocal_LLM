"""Bounded, stream-owned unpack + GEMM for explicit prompt arithmetic.

Uses the local GGUF lane decoders. Packed matrices are borrowed from the
caller, never uploaded or cached here. Inputs/output must remain alive on the
bound stream until GEMM completes. This is not a decode arithmetic policy.
"""
import math

import numpy as np
import triton
import triton.language as tl

from .quantized_linear import _FORMAT_ID, _load_gguf_lanes
from .quantized_weight import BLOCK_FORMATS
from .triton_native_prefill import _FORMATS, _codebooks, _decode, _launch
from .triton_prefill_experts import _Ptr, _ptr


PACKED_FORMATS = frozenset(_FORMAT_ID) | {'IQ4_NL', 'IQ4_XS'}


@triton.jit
def _unpack(W, Y, G2S, G3S, G3X, KSG, KV, N: tl.constexpr, K: tl.constexpr,
            QK: tl.constexpr, QB: tl.constexpr, FMT: tl.constexpr,
            IQ: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = i < N * K
    row = tl.where(valid, i // K, 0)
    col = i % K
    if IQ:
        codes, scales = _decode(W, G2S, G3S, G3X, KSG, KV, row, col, valid, K, QK, QB, FMT)
        value = codes.to(tl.float32) * scales
    else:
        value = _load_gguf_lanes(W, col, row, K, QK, QB, FMT)
    tl.store(Y + i, value.to(tl.float16), valid)


@triton.jit
def _cast(X, Y, SIZE: tl.constexpr, BF16: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    x = tl.load(X + i, i < SIZE, 0)
    if BF16:
        y = x.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    else:
        y = x.to(tl.float16)
    tl.store(Y + i, y, i < SIZE)


class PackedPrefillGemm:
    """Serialize bounded scratch and a private cuBLAS handle on one stream."""

    def __init__(self, *, activation_elements, weight_bytes=64 << 20):
        import cupy as cp
        from cupy_backends.cuda.libs import cublas

        if activation_elements <= 0 or weight_bytes < 2:
            raise ValueError('Positive activation and weight scratch required')
        self.cp, self.blas = cp, cublas
        self.stream = cp.cuda.get_current_stream()
        self.device = cp.cuda.runtime.getDevice()
        self.image = cp.empty(activation_elements, cp.uint16)
        self.weight = cp.empty(weight_bytes // 2, cp.float16)
        self.tables = _codebooks(cp)
        self.one, self.zero = np.array(1, np.float32), np.array(0, np.float32)
        self.handle = cublas.create()
        try:
            cublas.setStream(self.handle, self.stream.ptr)
            cublas.setMathMode(self.handle, cublas.CUBLAS_DEFAULT_MATH)
        except BaseException:
            cublas.destroy(self.handle)
            raise

    def _check(self):
        if self.handle is None:
            raise RuntimeError('Projection workspace is closed')
        if (self.cp.cuda.runtime.getDevice() != self.device or
                self.cp.cuda.get_current_stream().ptr != self.stream.ptr):
            raise RuntimeError('Projection workspace belongs to another device/stream')

    def _array(self, a, dtype):
        if (not isinstance(a, self.cp.ndarray) or a.dtype != dtype or
                a.device.id != self.device or not a.flags.c_contiguous):
            raise ValueError(f'Expected a contiguous {dtype} array on the bound CUDA device')

    def unpack(self, raw, shape, kind):
        """Return a borrowed FP16 view; invalidated by the next packed unpack."""
        self._check()
        self._array(raw, np.uint8)
        n, k = shape
        if kind not in PACKED_FORMATS:
            raise ValueError(f'Unsupported packed projection: {kind}')
        qk, qb = BLOCK_FORMATS[kind]
        if min(n, k) <= 0 or k % qk or raw.size != n * (k // qk) * qb:
            raise ValueError('Invalid packed projection dimensions or byte length')
        if n * k > self.weight.size:
            raise ValueError('Packed matrix exceeds bounded FP16 scratch')
        iq = kind not in _FORMAT_ID
        fmt = _FORMATS[kind][0] if iq else _FORMAT_ID[kind]
        _launch(_unpack, (triton.cdiv(n*k, 512), 1, 1),
                (_ptr(raw), _ptr(self.weight), *self.tables),
                dict(N=n, K=k, QK=qk, QB=qb, FMT=fmt, IQ=iq, TILE=512), 4, self.cp)
        return self.weight[:n*k].reshape(n, k)

    def project_into(self, x, raw, kind, out):
        """Write row-major FP32 [T,N] from FP32 [T,K] and raw [N,K] GGUF."""
        self.project_group_into(x, ((raw, kind, out),))

    def project_group_into(self, x, products):
        """Products share one immutable FP32 input and one operand precision."""
        self._check()
        if not products:
            return
        bf16 = products[0][1] == 'BF16'
        if any((kind == 'BF16') != bf16 for _, kind, _ in products):
            raise ValueError('Projection group must use one input precision')
        self._array(x, np.float32)
        if x.ndim != 2 or min(x.shape) <= 0 or x.size > self.image.size:
            raise ValueError('Projection exceeds activation scratch or GEMM dimensions')
        image = (_Ptr(self.image, tl.uint16) if bf16 else _ptr(self.image.view(self.cp.float16)))
        _launch(_cast, (math.ceil(x.size/1024), 1, 1), (_ptr(x), image),
                dict(SIZE=x.size, BF16=bf16, TILE=1024), 4, self.cp)
        for raw, kind, out in products:
            self._gemm_into(x.shape, raw, kind, out, bf16)

    def _gemm_into(self, shape, raw, kind, out, bf16):
        self._array(raw, np.uint8)
        self._array(out, np.float32)
        t, k = shape
        if out.ndim != 2 or t != out.shape[0]:
            raise ValueError('Expected [T,K] input and [T,N] output')
        n = out.shape[1]
        if n <= 0 or max(t, k, n) >= 2**31:
            raise ValueError('Projection exceeds GEMM dimensions')
        if bf16 and raw.nbytes != n*k*2:
            raise ValueError('Invalid BF16 projection byte length')
        w = raw if bf16 else self.unpack(raw, (n, k), kind)
        typ = 14 if bf16 else 2  # CUDA_R_16BF / CUDA_R_16F
        b = self.blas
        b.gemmEx(self.handle, 1, 0, n, t, k, self.one.ctypes.data,
                 w.data.ptr, typ, k, self.image.data.ptr, typ, k,
                 self.zero.ctypes.data, out.data.ptr, 0, n, b.CUBLAS_COMPUTE_32F,
                 b.CUBLAS_GEMM_DEFAULT)

    def close(self):
        if self.handle is not None:
            self._check()
            try:
                self.stream.synchronize()
            finally:
                self.blas.destroy(self.handle)
                self.handle = None
                self.image = self.weight = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
