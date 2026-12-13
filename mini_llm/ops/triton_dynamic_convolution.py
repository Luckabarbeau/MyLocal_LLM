"""CUDA Triton kernels for signed causal convolution (no shifted hidden tape)."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from mini_llm.backend import xp
from .triton_matrix_pool_0102s import _Pointer


def _ptr(x):
    return _Pointer(x, getattr(tl, str(x.dtype)))


@triton.jit
def _edges(DOC, VALID, row, past, offset, T, R: tl.constexpr,
           DOCS: tl.constexpr, MASK: tl.constexpr):
    use = (offset < R) & (row % T > offset)
    if DOCS:
        use = use & (tl.load(DOC + row) == tl.load(DOC + past, use, other=0))
    if MASK:
        use = use & (tl.load(VALID + row) != 0) & (tl.load(VALID + past, use, other=0) != 0)
    return use


# Varying document lengths reuse kernels; only window/tile geometry is static.
@triton.jit(do_not_specialize=['T'])
def _coeff(Q, K, BIAS, DOC, VALID, A, T, R: tl.constexpr,
           P: tl.constexpr, SCALE: tl.constexpr, BP: tl.constexpr, BR: tl.constexpr,
           DOCS: tl.constexpr, MASK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BR)
    p = tl.arange(0, BP)
    past = row - j - 1
    use = _edges(DOC, VALID, row, past, j, T, R, DOCS, MASK)
    q = tl.load(Q + row * P + p, p < P, other=0).to(tl.float32)
    k = tl.load(K + past[:, None] * P + p[None, :], use[:, None] & (p[None, :] < P),
                other=0).to(tl.float32)
    bias = tl.load(BIAS + j, j < R, other=0).to(tl.float32)
    a = libdevice.tanh(tl.sum(k * q[None, :], axis=1) * SCALE + bias)
    tl.store(A + row * R + j, tl.where(use, a, 0.0), j < R)


@triton.jit(do_not_specialize=['T'])
def _delta(H, G, DOC, VALID, A, DELTA, T, R: tl.constexpr,
           D: tl.constexpr, SCALE: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
           DOCS: tl.constexpr, MASK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * BR + tl.arange(0, BR)
    d = tl.arange(0, BD)
    past = row - j - 1
    use = _edges(DOC, VALID, row, past, j, T, R, DOCS, MASK)
    g = tl.load(G + row * D + d, d < D, other=0).to(tl.float32)
    h = tl.load(H + past[:, None] * D + d[None, :], use[:, None] & (d[None, :] < D),
                other=0).to(tl.float32)
    a = tl.load(A + row * R + j, j < R, other=0)
    ds = tl.sum(h * g[None, :], axis=1) * SCALE * (1.0 - a * a)
    tl.store(DELTA + row * R + j, tl.where(use, ds, 0.0), j < R)


@triton.jit(do_not_specialize=['T'])
def _gather(X, A, Y, T, R: tl.constexpr, D: tl.constexpr,
            SCALE: tl.constexpr, FUTURE: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    acc = tl.full((BD,), 0, tl.float32)
    for j in tl.static_range(R):
        if FUTURE:
            source = row + j + 1
            use = row % T + j + 1 < T
            a = tl.load(A + source * R + j, use, other=0)
        else:
            source = row - j - 1
            use = row % T > j
            a = tl.load(A + row * R + j)
        v = tl.load(X + source * D + d, use & (d < D), other=0).to(tl.float32)
        acc += a * v
    tl.store(Y + row * D + d, acc * SCALE, d < D)


def _metadata(documents, valid, dummy):
    return (_ptr(dummy if documents is None else xp.ascontiguousarray(documents, dtype=xp.int32)),
            _ptr(dummy if valid is None else xp.ascontiguousarray(valid, dtype=xp.int32)))


def _coefficients(q, k, bias, documents, valid, score_scale):
    b, t, p = q.shape
    r = bias.size
    a = xp.empty((b, t, r), dtype=xp.float32)
    docs, mask = _metadata(documents, valid, a)
    _coeff[(b * t,)](_ptr(q), _ptr(k), _ptr(bias), docs, mask, _ptr(a), t, r, p,
                     score_scale, triton.next_power_of_2(p), triton.next_power_of_2(r),
                     documents is not None, valid is not None, enable_fp_fusion=False)
    return a, docs, mask


def _gather_geometry(x, future):
    b, t, d = x.shape
    if not future and d == 1024 and b * t >= 16384 and str(x.dtype) == 'bfloat16':
        return 1024, 8
    return min(256, triton.next_power_of_2(d)), 4


def _delta_geometry(h, offsets):
    # Process the full production window together and share each dY row
    # across offsets, rather than reading it in four separate thread blocks.
    if h.shape[-1] == 1024 and offsets == 15 and str(h.dtype) == 'bfloat16':
        return 16, 8
    return 4, 4


def _apply(x, a, scale, *, future=False):
    b, t, d = x.shape
    y = xp.empty(x.shape, dtype=xp.float32)
    tile, warps = _gather_geometry(x, future)
    _gather[(b * t, triton.cdiv(d, tile))](_ptr(x), _ptr(a), _ptr(y), t, a.shape[-1], d,
                                           scale, future, tile, num_warps=warps,
                                           enable_fp_fusion=False)
    return y


def forward(h, q, k, bias, documents, valid, score_scale, value_scale):
    a, _, _ = _coefficients(q, k, bias, documents, valid, score_scale)
    return _apply(h, a, value_scale)


def backward(h, g, q, k, bias, documents, valid, score_scale, value_scale):
    b, t, d = h.shape
    a, docs, mask = _coefficients(q, k, bias, documents, valid, score_scale)
    delta = xp.empty_like(a)
    offsets, warps = _delta_geometry(h, bias.size)
    _delta[(b * t, triton.cdiv(bias.size, offsets))](
        _ptr(h), _ptr(g), docs, mask, _ptr(a), _ptr(delta), t, bias.size, d,
        value_scale, triton.next_power_of_2(d), offsets, documents is not None, valid is not None,
        num_warps=warps, enable_fp_fusion=False,
    )
    return (_apply(g, a, value_scale, future=True),
            _apply(k, delta, score_scale), _apply(q, delta, score_scale, future=True),
            delta.sum(axis=(0, 1)))
