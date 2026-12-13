"""Fused biased-free BF16 expert-router projection, stable top-k, and softmax."""

import triton
import triton.language as tl

from mini_llm.backend import xp
from .triton_matrix_pool_0102s import _Pointer


@triton.jit(do_not_specialize=['N'])
def _route(X, W, IDS, WEIGHTS, N, D: tl.constexpr, E: tl.constexpr,
           K: tl.constexpr, BM: tl.constexpr, BE: tl.constexpr,
           BD: tl.constexpr, BS: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    experts = tl.arange(0, BE)
    inner = tl.arange(0, BD)
    logits = tl.full((BM, BE), 0, tl.float32)
    for tile in range(tl.cdiv(D, BD)):
        d = tile * BD + inner
        x = tl.load(X + m[:, None] * D + d[None, :],
                    (m[:, None] < N) & (d[None, :] < D), other=0)
        w = tl.load(W + d[:, None] * E + experts[None, :],
                    (d[:, None] < D) & (experts[None, :] < E), other=0)
        logits = tl.dot(x, w, logits)
    logits = tl.where(experts[None, :] < E, logits, -float('inf'))
    maximum = tl.max(logits, axis=1)
    slots = tl.arange(0, BS)
    weights = tl.full((BM, BS), 0, tl.float32)
    for slot in tl.static_range(K):
        score = tl.max(logits, axis=1)
        selected = tl.min(tl.where(logits == score[:, None], experts[None, :], BE), axis=1)
        tl.store(IDS + m * K + slot, selected, m < N)
        weights = tl.where(slots[None, :] == slot, tl.exp(score - maximum)[:, None], weights)
        logits = tl.where(experts[None, :] == selected[:, None], -float('inf'), logits)
    weights = weights / tl.sum(weights, axis=1)[:, None]
    tl.store(WEIGHTS + m[:, None] * K + slots[None, :], weights,
             (slots[None, :] < K) & (m[:, None] < N))


def route(x, weight, top_k):
    """Use the full FP32 dot result for routing; do not round scores to BF16."""
    n, d = x.shape
    e = weight.shape[1]
    ids = xp.empty((n, top_k), dtype=xp.int64)
    scores = xp.empty((n, top_k), dtype=xp.float32)
    _route[(triton.cdiv(n, 32),)](
        _Pointer(x, tl.bfloat16), _Pointer(weight, tl.bfloat16),
        _Pointer(ids, tl.int64), _Pointer(scores, tl.float32),
        n, d, e, top_k, 32, max(16, triton.next_power_of_2(e)), 32,
        triton.next_power_of_2(top_k), num_warps=4, num_stages=2,
    )
    return ids, scores
