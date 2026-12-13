"""Chunk-local grouped expert W gradients, accumulated directly into FP32."""

import triton
import triton.language as tl

from mini_llm.backend import xp
from .triton_matrix_pool_0102s import _Pointer


@triton.jit(do_not_specialize=['EXPERTS'])
def _wgrad(A, B0, B1, SPANS, DEST,
           D_IN: tl.constexpr, D_OUT: tl.constexpr, EXPERTS,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    problem = tl.program_id(2)
    expert = problem % EXPERTS
    begin = tl.load(SPANS + 2 * expert)
    end = tl.load(SPANS + 2 * expert + 1)
    dest = tl.load(DEST + problem).to(tl.pointer_type(tl.float32))
    rhs = tl.where(problem < EXPERTS, B0, B1)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = begin + tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for offset in range(0, end - begin, BK):
        rows = k + offset
        a = tl.load(A + rows[None, :] * D_IN + m[:, None],
                    (rows[None, :] < end) & (m[:, None] < D_IN), other=0)
        b = tl.load(rhs + rows[:, None] * D_OUT + n[None, :],
                    (rows[:, None] < end) & (n[None, :] < D_OUT), other=0)
        acc = tl.dot(a, b, acc)
    address = dest + m[:, None] * D_OUT + n[None, :]
    valid = (m[:, None] < D_IN) & (n[None, :] < D_OUT)
    previous = tl.load(address, valid, other=0)
    # Match the cuBLAS grouped path's BF16 gradient products before the
    # accumulation into a persistent FP32 parameter gradient buffer.
    result = previous + acc.to(tl.bfloat16).to(tl.float32)
    tl.store(address, result, valid)


def accumulate(a, b0, spans, first_weights, *, b1=None, second_weights=()):
    """Apply A.T @ B to each contiguous token segment of an expert."""
    destinations = xp.asarray([w.grad.data.ptr for w in (*first_weights, *second_weights)],
                              dtype=xp.uint64)
    d_in, d_out = a.shape[1], b0.shape[1]
    tile_m, tile_n = 64, 64
    _wgrad[(triton.cdiv(d_in, tile_m), triton.cdiv(d_out, tile_n), destinations.size)](
        _Pointer(a, tl.bfloat16), _Pointer(b0, tl.bfloat16),
        _Pointer(b0 if b1 is None else b1, tl.bfloat16),
        _Pointer(spans, tl.int32), _Pointer(destinations, tl.uint64),
        d_in, d_out, len(first_weights), tile_m, tile_n, 32,
        num_warps=4, num_stages=3,
    )
