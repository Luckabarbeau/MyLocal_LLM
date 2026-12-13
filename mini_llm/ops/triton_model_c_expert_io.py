"""Compact gather and reduction kernels for Model C's expert-major schedule."""

import triton
import triton.language as tl

from mini_llm.backend import xp
from .triton_matrix_pool_0102s import _Pointer


def _ptr(array):
    return _Pointer(array, getattr(tl, str(array.dtype)))


@triton.jit(do_not_specialize=['N', 'TILES'])
def _expert_histogram(IDS, COUNTS, N, TILES, E: tl.constexpr, BE: tl.constexpr,
                      TILE: tl.constexpr):
    t = tl.program_id(0)
    row = t * TILE + tl.arange(0, TILE)
    ids = tl.load(IDS + row, row < N, other=-1).to(tl.int32)
    counts = tl.histogram(ids, BE)
    e = tl.arange(0, BE)
    tl.store(COUNTS + e * TILES + t, counts, e < E)


@triton.jit(do_not_specialize=['TILES'])
def _expert_offsets(COUNTS, PREFIX, TOTAL, TILES, E: tl.constexpr,
                    BE: tl.constexpr, BT: tl.constexpr):
    e = tl.arange(0, BE)
    t = tl.arange(0, BT)
    index = e[:, None] * TILES + t[None, :]
    mask = (e[:, None] < E) & (t[None, :] < TILES)
    count = tl.load(COUNTS + index, mask, other=0)
    expert_count = tl.sum(count, axis=1)
    expert_base = tl.cumsum(expert_count) - expert_count
    offset = tl.cumsum(count, axis=1) - count + expert_base[:, None]
    tl.store(PREFIX + index, offset, mask)
    tl.store(TOTAL + e, expert_count, e < E)


@triton.jit(do_not_specialize=['N', 'TILES'])
def _expert_scatter(IDS, PREFIX, ORDER, N, TILES, TILE: tl.constexpr):
    t, e = tl.program_id(0), tl.program_id(1)
    row = t * TILE + tl.arange(0, TILE)
    matched = tl.load(IDS + row, row < N, other=-1) == e
    rank = tl.cumsum(matched.to(tl.int32)) - 1
    base = tl.load(PREFIX + e * TILES + t)
    tl.store(ORDER + base + rank, row, matched)


def stable_expert_order(ids, experts):
    """Group router IDs in [0, experts) without changing within-expert order."""
    ids = xp.ascontiguousarray(ids.reshape(-1))
    tile = 256
    tiles = triton.cdiv(ids.size, tile)
    bins = triton.next_power_of_2(experts)
    order = xp.empty(ids.shape, dtype=xp.int32)
    totals = xp.empty((experts,), dtype=xp.int32)
    if not tiles:
        totals.fill(0)
        return order, totals
    counts = xp.empty((experts, tiles), dtype=xp.int32)
    prefix = xp.empty_like(counts)
    _expert_histogram[(tiles,)](_ptr(ids), _ptr(counts), ids.size, tiles, experts, bins, tile)
    _expert_offsets[(1,)](_ptr(counts), _ptr(prefix), _ptr(totals), tiles, experts,
                          bins, triton.next_power_of_2(tiles))
    _expert_scatter[(tiles, experts)](_ptr(ids), _ptr(prefix), _ptr(order), ids.size, tiles, tile)
    return order, totals


@triton.jit(do_not_specialize=['N'])
def _pack(X, ORDER, WEIGHT, OUT, N, K: tl.constexpr, D: tl.constexpr,
          SCALE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    flat = tl.load(ORDER + row)
    data = tl.load(X + (flat // K) * D + col, col < D, other=0)
    if SCALE:
        data = data.to(tl.float32) * tl.load(WEIGHT + flat)
    tl.store(OUT + row * D + col, data, col < D)


@triton.jit(do_not_specialize=['N'])
def _invert(ORDER, INVERSE, N, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    index = tl.load(ORDER + i, i < N, other=0)
    tl.store(INVERSE + index, i, i < N)


@triton.jit
def _reduce(X, ADDEND, INVERSE, WEIGHT, OUT, K: tl.constexpr, D: tl.constexpr,
            SCALE: tl.constexpr, ADD: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    acc = tl.full((TILE,), 0, tl.float32)
    for slot in tl.static_range(K):
        index = row * K + slot
        packed = tl.load(INVERSE + index)
        offset = packed * D + col
        x = tl.load(X + offset, col < D, other=0).to(tl.float32)
        if ADD:
            other = tl.load(ADDEND + offset, col < D, other=0).to(tl.float32)
            # Match the in-place BF16 sum of the two expert projections.
            x = (x + other).to(X.dtype.element_ty).to(tl.float32)
        if SCALE:
            x *= tl.load(WEIGHT + index)
        acc += x
    tl.store(OUT + row * D + col, acc, col < D)


@triton.jit
def _route_grad(UPSTREAM, Y, ORDER, OUT, K: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    index = tl.load(ORDER + row)
    col = tl.arange(0, BD)
    g = tl.load(UPSTREAM + (index // K) * D + col, col < D, other=0).to(tl.float32)
    y = tl.load(Y + row * D + col, col < D, other=0).to(tl.float32)
    tl.store(OUT + index, tl.sum(g * y, axis=0))


@triton.jit
def _weighted_route_grad(DH, H, ORDER, OUT, F: tl.constexpr, BF: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BF)
    offset = row * F + col
    dh = tl.load(DH + offset, col < F, other=0).to(tl.float32)
    h = tl.load(H + offset, col < F, other=0).to(tl.float32)
    tl.store(OUT + tl.load(ORDER + row), tl.sum(dh * h, axis=0))


def pack(x, order, k, *, weights=None, dtype=None):
    output = xp.empty((order.size, x.shape[1]), dtype=x.dtype if dtype is None else dtype)
    _pack[(order.size, triton.cdiv(x.shape[1], 256))](
        _ptr(x), _ptr(order), _ptr(x if weights is None else weights), _ptr(output),
        order.size, k, x.shape[1], weights is not None, 256,
    )
    return output


def reduce(x, order, k, *, weights=None, addend=None):
    inverse = xp.empty_like(order)
    _invert[(triton.cdiv(order.size, 256),)](_ptr(order), _ptr(inverse), order.size, 256)
    output = xp.empty((order.size // k, x.shape[1]), dtype=xp.float32)
    _reduce[(output.shape[0], triton.cdiv(x.shape[1], 256))](
        _ptr(x), _ptr(x if addend is None else addend), _ptr(inverse),
        _ptr(x if weights is None else weights), _ptr(output),
        k, x.shape[1], weights is not None, addend is not None, 256, enable_fp_fusion=False,
    )
    return output


def route_grad(upstream, y, order, shape):
    output = xp.empty(shape, dtype=xp.float32)
    _route_grad[(order.size,)](_ptr(upstream), _ptr(y), _ptr(order), _ptr(output),
                              shape[-1], y.shape[1], triton.next_power_of_2(y.shape[1]))
    return output


def weighted_route_grad(dh, h, order, shape):
    output = xp.empty(shape, dtype=xp.float32)
    _weighted_route_grad[(order.size,)](_ptr(dh), _ptr(h), _ptr(order), _ptr(output),
                                       h.shape[1], triton.next_power_of_2(h.shape[1]))
    return output
