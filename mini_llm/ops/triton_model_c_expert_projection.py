"""Fused CUDA BF16 expert gate/up projections and SwiGLU epilogue."""

import numpy as np
import triton
import triton.language as tl

from mini_llm.backend import xp
from .triton_matrix_pool_0102s import _Pointer


@triton.jit
def _gate_up(X, G_PTR, U_PTR, TILES, G, U, H,
             D: tl.constexpr, F: tl.constexpr, SAVE: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row_tile = tl.program_id(0)
    block_col = tl.program_id(1)
    row_start = tl.load(TILES + row_tile * 3)
    row_end = tl.load(TILES + row_tile * 3 + 1)
    expert = tl.load(TILES + row_tile * 3 + 2)
    gate = tl.load(G_PTR + expert).to(tl.pointer_type(tl.bfloat16))
    up = tl.load(U_PTR + expert).to(tl.pointer_type(tl.bfloat16))
    rows = row_start + tl.arange(0, BM)
    cols = block_col * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    g = tl.zeros((BM, BN), tl.float32)
    u = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(D, BK)):
        k = block * BK + inner
        x = tl.load(X + rows[:, None] * D + k[None, :],
                    (rows[:, None] < row_end) & (k[None, :] < D), other=0)
        mask = (k[:, None] < D) & (cols[None, :] < F)
        b = k[:, None] * F + cols[None, :]
        g = tl.dot(x, tl.load(gate + b, mask, other=0), g)
        u = tl.dot(x, tl.load(up + b, mask, other=0), u)
    # Existing SwiGLU consumes BF16 projection outputs even when the GEMM
    # accumulators are FP32. Keep those boundaries in the fused implementation.
    gb = g.to(tl.bfloat16)
    ub = u.to(tl.bfloat16)
    gf = gb.to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-gf))
    h = (gf * sig) * ub.to(tl.float32)
    address = rows[:, None] * F + cols[None, :]
    mask = (rows[:, None] < row_end) & (cols[None, :] < F)
    tl.store(H + address, h, mask)
    if SAVE:
        tl.store(G + address, gb, mask)
        tl.store(U + address, ub, mask)


def _projection_schedule(segments, bm):
    pointers = xp.asarray(np.array([[e.W_gate.data.data.ptr for e, _ in segments],
                                    [e.W_up.data.data.ptr for e, _ in segments]], dtype=np.uint64))
    schedule = xp.asarray(np.array([(row, sl.stop, index) for index, (_, sl) in enumerate(segments)
                                   for row in range(sl.start, sl.stop, bm)], dtype=np.int32))
    return pointers, schedule


def gate_up(x, segments, *, save, tile=(64, 64, 64), num_stages=None):
    """Project only real routed rows; the expert schedule is already available."""
    bm, bn, bk = tile
    f = segments[0][0].d_ff
    if num_stages is None:
        num_stages = 2 if x.shape[1] == f == 1024 and tile == (64, 64, 64) else 3
    pointers, schedule = _projection_schedule(segments, bm)
    output = xp.empty((x.shape[0], f), dtype=x.dtype)
    g = xp.empty_like(output) if save else output
    u = xp.empty_like(output) if save else output
    operands = (x, pointers[0], pointers[1], schedule, g, u, output)
    types = (tl.bfloat16, tl.uint64, tl.uint64, tl.int32, tl.bfloat16, tl.bfloat16, tl.bfloat16)
    _gate_up[(schedule.shape[0], triton.cdiv(f, bn))](
        *(_Pointer(a, t) for a, t in zip(operands, types)),
        x.shape[1], f, save, bm, bn, bk, num_warps=4, num_stages=num_stages,
        enable_fp_fusion=False,
    )
    return (g, u, output) if save else (None, None, output)


@triton.jit
def _gate_up_dx(DG, DU, G_PTR, U_PTR, TILES, DX, D: tl.constexpr, F: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0) * 3
    row_start = tl.load(TILES + tile)
    row_end = tl.load(TILES + tile + 1)
    expert = tl.load(TILES + tile + 2)
    gate = tl.load(G_PTR + expert).to(tl.pointer_type(tl.bfloat16))
    up = tl.load(U_PTR + expert).to(tl.pointer_type(tl.bfloat16))
    rows = row_start + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ag = tl.zeros((BM, BN), tl.float32)
    au = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(F, BK)):
        k = block * BK + tl.arange(0, BK)
        index = rows[:, None] * F + k[None, :]
        active = (rows[:, None] < row_end) & (k[None, :] < F)
        weight_index = k[:, None] + cols[None, :] * F
        mask = (k[:, None] < F) & (cols[None, :] < D)
        ag = tl.dot(tl.load(DG + index, active, other=0),
                    tl.load(gate + weight_index, mask, other=0), ag)
        au = tl.dot(tl.load(DU + index, active, other=0),
                    tl.load(up + weight_index, mask, other=0), au)
    # Two independently rounded GEMM outputs feed the old BF16 add.
    merged = ag.to(tl.bfloat16).to(tl.float32) + au.to(tl.bfloat16).to(tl.float32)
    tl.store(DX + rows[:, None] * D + cols[None, :], merged,
             (rows[:, None] < row_end) & (cols[None, :] < D))


def gate_up_dx(dg, du, segments, *, tile=(64, 64, 32)):
    bm, bn, bk = tile
    d = segments[0][0].W_gate.data.shape[0]
    pointers, schedule = _projection_schedule(segments, bm)
    dx = xp.empty((dg.shape[0], d), dtype=dg.dtype)
    _gate_up_dx[(schedule.shape[0], triton.cdiv(d, bn))](
        _Pointer(dg, tl.bfloat16), _Pointer(du, tl.bfloat16),
        _Pointer(pointers[0], tl.uint64), _Pointer(pointers[1], tl.uint64),
        _Pointer(schedule, tl.int32), _Pointer(dx, tl.bfloat16),
        d, dg.shape[1], bm, bn, bk, num_warps=4, num_stages=3,
    )
    return dx
