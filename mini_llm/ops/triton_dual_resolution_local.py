"""0102B experimental Triton local GQA: 16 sliding heads, EOS-safe.

Adapted from triton_mixed_attention.py, with all 16 heads local (including head
zero) and compact per-token document-ID masking in forward and backward. The
first configurable number of query heads may use a longer local window.
CUDA/CuPy only, BF16, 16Q/4KV, D64, short window 512. Never imports PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import environ
from typing import Iterable

import numpy as np

try:
    import triton
    import triton.language as tl
except ImportError as exc:  # pragma: no cover - exercised by capability probe
    raise RuntimeError(
        "the opt-in Triton attention backend requires triton>=3.8"
    ) from exc


N_Q_HEADS = 16

HEAD_DIM = 64
LOCAL_WINDOW = 512
_LOG2E = 1.4426950408889634


class _Pointer:
    """Expose a CuPy allocation through Triton's minimal tensor protocol."""

    def __init__(self, array, dtype):
        self.array = array
        self.dtype = dtype

    def data_ptr(self):
        return self.array.data.ptr


@triton.jit(do_not_specialize=['q_sb', 'k_sb', 'v_sb', 'doc_sb', 'o_sb', 'l_sb', 'n_ctx'])
def _fwd_kernel(
    q,
    k,
    v,
    doc_ids,
    out,
    lse_log2,
    head_indices,
    q_sb,
    q_st: tl.constexpr,
    q_sh: tl.constexpr,
    k_sb,
    k_st: tl.constexpr,
    k_sh: tl.constexpr,
    v_sb,
    v_st: tl.constexpr,
    v_sh: tl.constexpr,
    doc_sb,
    doc_st: tl.constexpr,
    o_sb,
    o_st: tl.constexpr,
    o_sh: tl.constexpr,
    l_sb,
    l_st: tl.constexpr,
    l_sh: tl.constexpr,
    n_ctx,
    scale_log2: tl.constexpr,
    active_mask: tl.constexpr,
    head_begin: tl.constexpr,
    head_count: tl.constexpr,
    use_head_indices: tl.constexpr,
    group_size: tl.constexpr,
    window: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    long_heads: tl.constexpr = 0,
    long_window: tl.constexpr = 0,
    reuse_tile_max: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // head_count
    head_slot = pid_bh % head_count
    if use_head_indices:
        head = tl.load(head_indices + head_slot)
    else:
        head = head_begin + head_slot
    kv_head = head // group_size
    head_window = tl.where(head < long_heads, long_window, window) if long_heads else window
    enabled = True

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = tl.arange(0, block_n)
    offs_d = tl.arange(0, 64)
    q_mask = (offs_m[:, None] < n_ctx) & enabled
    query_docs = tl.load(doc_ids + batch * doc_sb + offs_m * doc_st,
                         mask=offs_m < n_ctx, other=-1)
    q_block = tl.load(
        q
        + batch * q_sb
        + offs_m[:, None] * q_st
        + head * q_sh
        + offs_d[None, :],
        mask=q_mask,
        other=0.0,
    )

    row_max = tl.full((block_m,), -float("inf"), tl.float32)
    row_sum = tl.zeros((block_m,), tl.float32)
    acc = tl.zeros((block_m, 64), tl.float32)

    q_start = pid_m * block_m
    key_begin = tl.maximum(0, q_start - head_window + 1)
    key_begin = (key_begin // block_n) * block_n
    key_end = tl.minimum(n_ctx, q_start + block_m)

    for key_start in tl.range(key_begin, key_end, block_n, num_stages=2):
        key_offsets = key_start + offs_n
        key_mask = key_offsets[:, None] < n_ctx
        k_block = tl.load(
            k
            + batch * k_sb
            + key_offsets[:, None] * k_st
            + kv_head * k_sh
            + offs_d[None, :],
            mask=key_mask,
            other=0.0,
        )
        scores = tl.dot(q_block, tl.trans(k_block)) * scale_log2
        key_docs = tl.load(doc_ids + batch * doc_sb + key_offsets * doc_st,
                           mask=key_offsets < n_ctx, other=-2)
        valid = (
            (offs_m[:, None] < n_ctx)
            & (key_offsets[None, :] <= offs_m[:, None])
            & (key_offsets[None, :] >= offs_m[:, None] - head_window + 1)
            & (key_offsets[None, :] < n_ctx)
            & (query_docs[:, None] == key_docs[None, :])
            & enabled
        )
        scores = tl.where(valid, scores, -float("inf"))
        tile_max = tl.max(scores, axis=1)
        if reuse_tile_max:
            # Masked scores are -inf; a finite maximum implies a visible key.
            tile_has_values = tile_max != -float("inf")
        else:
            tile_has_values = tl.sum(valid.to(tl.int32), axis=1) > 0
        new_max = tl.where(
            tile_has_values, tl.maximum(row_max, tile_max), row_max
        )
        probabilities = tl.where(
            valid, tl.exp2(scores - new_max[:, None]), 0.0
        )
        alpha = tl.where(
            tile_has_values, tl.exp2(row_max - new_max), 1.0
        )
        row_sum = row_sum * alpha + tl.sum(probabilities, axis=1)
        acc *= alpha[:, None]

        v_block = tl.load(
            v
            + batch * v_sb
            + key_offsets[:, None] * v_st
            + kv_head * v_sh
            + offs_d[None, :],
            mask=key_mask,
            other=0.0,
        )
        acc = tl.dot(probabilities.to(tl.bfloat16), v_block, acc)
        row_max = new_max

    result = acc / row_sum[:, None]
    output_mask = (offs_m[:, None] < n_ctx) & enabled
    tl.store(
        out
        + batch * o_sb
        + offs_m[:, None] * o_st
        + head * o_sh
        + offs_d[None, :],
        result,
        mask=output_mask,
    )
    tl.store(
        lse_log2 + batch * l_sb + offs_m * l_st + head * l_sh,
        row_max + tl.log2(row_sum),
        mask=(offs_m < n_ctx) & enabled,
    )


@triton.jit(do_not_specialize=['o_sb', 'do_sb', 'd_sb', 'n_ctx'])
def _delta_kernel(
    out,
    d_out,
    delta,
    o_sb,
    o_st: tl.constexpr,
    o_sh: tl.constexpr,
    do_sb,
    do_st: tl.constexpr,
    do_sh: tl.constexpr,
    d_sb,
    d_st: tl.constexpr,
    d_sh: tl.constexpr,
    n_ctx,
    active_mask: tl.constexpr,
    block_m: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // 16
    head = pid_bh % 16
    enabled = (active_mask & (1 << head)) != 0
    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_d = tl.arange(0, 64)
    mask = (offs_m[:, None] < n_ctx) & enabled
    output = tl.load(
        out
        + batch * o_sb
        + offs_m[:, None] * o_st
        + head * o_sh
        + offs_d[None, :],
        mask=mask,
        other=0.0,
    )
    upstream = tl.load(
        d_out
        + batch * do_sb
        + offs_m[:, None] * do_st
        + head * do_sh
        + offs_d[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.bfloat16)
    value = tl.sum(output * upstream, axis=1)
    tl.store(
        delta + batch * d_sb + offs_m * d_st + head * d_sh,
        value,
        mask=(offs_m < n_ctx) & enabled,
    )


@triton.jit(do_not_specialize=['q_sb', 'k_sb', 'v_sb', 'doc_sb', 'do_sb', 'l_sb', 'd_sb', 'dq_sb', 'n_ctx'])
def _dq_kernel(
    q,
    k,
    v,
    doc_ids,
    d_out,
    lse_log2,
    delta,
    d_q,
    head_indices,
    q_sb,
    q_st: tl.constexpr,
    q_sh: tl.constexpr,
    k_sb,
    k_st: tl.constexpr,
    k_sh: tl.constexpr,
    v_sb,
    v_st: tl.constexpr,
    v_sh: tl.constexpr,
    doc_sb,
    doc_st: tl.constexpr,
    do_sb,
    do_st: tl.constexpr,
    do_sh: tl.constexpr,
    l_sb,
    l_st: tl.constexpr,
    l_sh: tl.constexpr,
    d_sb,
    d_st: tl.constexpr,
    d_sh: tl.constexpr,
    dq_sb,
    dq_st: tl.constexpr,
    dq_sh: tl.constexpr,
    n_ctx,
    scale: tl.constexpr,
    scale_log2: tl.constexpr,
    active_mask: tl.constexpr,
    head_begin: tl.constexpr,
    head_count: tl.constexpr,
    use_head_indices: tl.constexpr,
    group_size: tl.constexpr,
    window: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    loop_stages: tl.constexpr = 2,
    long_heads: tl.constexpr = 0,
    long_window: tl.constexpr = 0,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // head_count
    head_slot = pid_bh % head_count
    if use_head_indices:
        head = tl.load(head_indices + head_slot)
    else:
        head = head_begin + head_slot
    kv_head = head // group_size
    head_window = tl.where(head < long_heads, long_window, window) if long_heads else window
    enabled = True
    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = tl.arange(0, block_n)
    offs_d = tl.arange(0, 64)
    row_mask = (offs_m[:, None] < n_ctx) & enabled

    query_docs = tl.load(doc_ids + batch * doc_sb + offs_m * doc_st,
                         mask=offs_m < n_ctx, other=-1)
    q_block = tl.load(
        q
        + batch * q_sb
        + offs_m[:, None] * q_st
        + head * q_sh
        + offs_d[None, :],
        mask=row_mask,
        other=0.0,
    )
    upstream = tl.load(
        d_out
        + batch * do_sb
        + offs_m[:, None] * do_st
        + head * do_sh
        + offs_d[None, :],
        mask=row_mask,
        other=0.0,
    ).to(tl.bfloat16)
    lse = tl.load(
        lse_log2 + batch * l_sb + offs_m * l_st + head * l_sh,
        mask=(offs_m < n_ctx) & enabled,
        other=0.0,
    )
    row_delta = tl.load(
        delta + batch * d_sb + offs_m * d_st + head * d_sh,
        mask=(offs_m < n_ctx) & enabled,
        other=0.0,
    )
    dq_acc = tl.zeros((block_m, 64), tl.float32)

    q_start = pid_m * block_m
    key_begin = tl.maximum(0, q_start - head_window + 1)
    key_begin = (key_begin // block_n) * block_n
    key_end = tl.minimum(n_ctx, q_start + block_m)
    for key_start in tl.range(key_begin, key_end, block_n, num_stages=loop_stages):
        key_offsets = key_start + offs_n
        key_mask = key_offsets[:, None] < n_ctx
        k_block = tl.load(
            k
            + batch * k_sb
            + key_offsets[:, None] * k_st
            + kv_head * k_sh
            + offs_d[None, :],
            mask=key_mask,
            other=0.0,
        )
        v_block = tl.load(
            v
            + batch * v_sb
            + key_offsets[:, None] * v_st
            + kv_head * v_sh
            + offs_d[None, :],
            mask=key_mask,
            other=0.0,
        )
        key_docs = tl.load(doc_ids + batch * doc_sb + key_offsets * doc_st,
                           mask=key_offsets < n_ctx, other=-2)
        valid = (
            (offs_m[:, None] < n_ctx)
            & (key_offsets[None, :] <= offs_m[:, None])
            & (key_offsets[None, :] >= offs_m[:, None] - head_window + 1)
            & (key_offsets[None, :] < n_ctx)
            & (query_docs[:, None] == key_docs[None, :])
            & enabled
        )
        scores = tl.dot(q_block, tl.trans(k_block)) * scale_log2
        probabilities = tl.exp2(scores - lse[:, None])
        probabilities = tl.where(valid, probabilities, 0.0)
        d_probabilities = tl.dot(upstream, tl.trans(v_block))
        d_scores = probabilities * (d_probabilities - row_delta[:, None])
        dq_acc = tl.dot(d_scores.to(tl.bfloat16), k_block, dq_acc)

    dq_acc *= scale
    tl.store(
        d_q
        + batch * dq_sb
        + offs_m[:, None] * dq_st
        + head * dq_sh
        + offs_d[None, :],
        dq_acc,
        mask=row_mask,
    )


@triton.jit(do_not_specialize=['q_sb', 'k_sb', 'v_sb', 'doc_sb', 'do_sb', 'l_sb', 'd_sb', 'dk_sb', 'dv_sb', 'n_ctx'])
def _dkdv_kernel(
    q,
    k,
    v,
    doc_ids,
    d_out,
    lse_log2,
    delta,
    d_k,
    d_v,
    q_sb,
    q_st: tl.constexpr,
    q_sh: tl.constexpr,
    k_sb,
    k_st: tl.constexpr,
    k_sh: tl.constexpr,
    v_sb,
    v_st: tl.constexpr,
    v_sh: tl.constexpr,
    doc_sb,
    doc_st: tl.constexpr,
    do_sb,
    do_st: tl.constexpr,
    do_sh: tl.constexpr,
    l_sb,
    l_st: tl.constexpr,
    l_sh: tl.constexpr,
    d_sb,
    d_st: tl.constexpr,
    d_sh: tl.constexpr,
    dk_sb,
    dk_st: tl.constexpr,
    dk_sh: tl.constexpr,
    dv_sb,
    dv_st: tl.constexpr,
    dv_sh: tl.constexpr,
    n_ctx,
    scale: tl.constexpr,
    scale_log2: tl.constexpr,
    active_mask: tl.constexpr,
    local_window: tl.constexpr,
    long_window: tl.constexpr,
    long_heads: tl.constexpr,
    skip_head: tl.constexpr,
    kv_heads: tl.constexpr,
    group_size: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    split_query_heads: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    pid_bkv = tl.program_id(1)
    if split_query_heads:
        batch = pid_bkv // 16
        output_head = pid_bkv % 16
        kv_head = output_head // group_size
        first_head = output_head
    else:
        batch = pid_bkv // kv_heads
        kv_head = pid_bkv % kv_heads
        output_head = kv_head
        first_head = kv_head * group_size
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_m_base = tl.arange(0, block_m)
    offs_d = tl.arange(0, 64)
    key_mask = offs_n[:, None] < n_ctx
    key_docs = tl.load(doc_ids + batch * doc_sb + offs_n * doc_st,
                       mask=offs_n < n_ctx, other=-1)
    k_block = tl.load(
        k
        + batch * k_sb
        + offs_n[:, None] * k_st
        + kv_head * k_sh
        + offs_d[None, :],
        mask=key_mask,
        other=0.0,
    )
    v_block = tl.load(
        v
        + batch * v_sb
        + offs_n[:, None] * v_st
        + kv_head * v_sh
        + offs_d[None, :],
        mask=key_mask,
        other=0.0,
    )
    dk_acc = tl.zeros((block_n, 64), tl.float32)
    dv_acc = tl.zeros((block_n, 64), tl.float32)

    for group_offset in tl.static_range(0, 1 if split_query_heads else group_size):
        original_head = first_head + group_offset
        head_enabled = ((active_mask & (1 << original_head)) != 0) & (original_head != skip_head)
        is_long_head = (original_head < long_heads).to(tl.int1)
        head_window = tl.where(is_long_head, long_window, local_window)
        query_end = tl.minimum(
            n_ctx, (pid_n + 1) * block_n + head_window - 1
        )
        query_begin = pid_n * block_n
        if head_enabled:
            for query_start in tl.range(query_begin, query_end, block_m, num_stages=2):
                offs_m = query_start + offs_m_base
                query_mask = offs_m[:, None] < n_ctx
                q_block = tl.load(
                    q
                    + batch * q_sb
                    + offs_m[:, None] * q_st
                    + original_head * q_sh
                    + offs_d[None, :],
                    mask=query_mask,
                    other=0.0,
                )
                upstream = tl.load(
                    d_out
                    + batch * do_sb
                    + offs_m[:, None] * do_st
                    + original_head * do_sh
                    + offs_d[None, :],
                    mask=query_mask,
                    other=0.0,
                ).to(tl.bfloat16)
                lse = tl.load(
                    lse_log2 + batch * l_sb + offs_m * l_st + original_head * l_sh,
                    mask=offs_m < n_ctx,
                    other=0.0,
                )
                row_delta = tl.load(
                    delta + batch * d_sb + offs_m * d_st + original_head * d_sh,
                    mask=offs_m < n_ctx,
                    other=0.0,
                )
                query_docs = tl.load(doc_ids + batch * doc_sb + offs_m * doc_st,
                                     mask=offs_m < n_ctx, other=-2)
                valid = (
                    (offs_n[:, None] < n_ctx)
                    & (offs_m[None, :] < n_ctx)
                    & (key_docs[:, None] == query_docs[None, :])
                    & (offs_n[:, None] <= offs_m[None, :])
                    & (offs_n[:, None] >= offs_m[None, :] - head_window + 1)
                )
                scores_t = tl.dot(k_block, tl.trans(q_block)) * scale_log2
                probabilities_t = tl.exp2(scores_t - lse[None, :])
                probabilities_t = tl.where(valid, probabilities_t, 0.0)
                dv_acc = tl.dot(probabilities_t.to(tl.bfloat16), upstream, dv_acc)
                d_probabilities_t = tl.dot(v_block, tl.trans(upstream))
                d_scores_t = probabilities_t * (
                    d_probabilities_t - row_delta[None, :]
                )
                dk_acc = tl.dot(d_scores_t.to(tl.bfloat16), q_block, dk_acc)

    tl.store(
        d_k
        + batch * dk_sb
        + offs_n[:, None] * dk_st
        + output_head * dk_sh
        + offs_d[None, :],
        dk_acc * scale,
        mask=key_mask,
    )
    tl.store(
        d_v
        + batch * dv_sb
        + offs_n[:, None] * dv_st
        + output_head * dv_sh
        + offs_d[None, :],
        dv_acc,
        mask=key_mask,
    )


@triton.jit
def _reduce_query_head_kv_kernel(
    partial_dk, partial_dv, d_k, d_v,
    n_elements: tl.constexpr, block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < n_elements
    # Contiguous [B,T,4,64] output maps to four [B,T,16,64] heads.
    source = (offsets // 256) * 1024 + ((offsets // 64) % 4) * 256 + offsets % 64
    dk_acc = tl.load(partial_dk + source, mask=mask, other=0.0)
    dv_acc = tl.load(partial_dv + source, mask=mask, other=0.0)
    for head_offset in tl.static_range(1, 4):
        dk_acc += tl.load(partial_dk + source + head_offset * 64, mask=mask, other=0.0)
        dv_acc += tl.load(partial_dv + source + head_offset * 64, mask=mask, other=0.0)
    tl.store(d_k + offsets, dk_acc, mask=mask)
    tl.store(d_v + offsets, dv_acc, mask=mask)


def _element_strides(array):
    return tuple(int(value // array.dtype.itemsize) for value in array.strides)


def _ptr(array):
    dtype_name = str(array.dtype)
    if dtype_name == "bfloat16":
        dtype = tl.bfloat16
    elif dtype_name == "int32":
        dtype = tl.int32
    else:
        dtype = tl.float32
    return _Pointer(array, dtype)


@triton.jit(do_not_specialize=['count', 'kv_sb'])
def _decode_group_kernel(q, k, v, out, count, q_sb, kv_sb, out_sb,
                         base_k, base_v, retained, first, base_count, SHARED: tl.constexpr,
                         HEADS: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    # Each store contains only valid, already rotated keys. Ring order does not
    # affect the result, and sparse stores already omit all non-selected rows.
    batch = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, 64)
    query = tl.load(q + batch * q_sb + head * 64 + d).to(tl.float32)
    acc = tl.zeros((64,), tl.float32)
    maximum = -float('inf')
    denominator = 0.0
    for start in tl.range(0, count, BLOCK):
        row = start + tl.arange(0, BLOCK)
        valid = row < count
        if SHARED:
            # Logical rows are the surviving committed ring followed by the
            # branch-local store. Neither can wrap more than once per group.
            slot = first + row
            slot = tl.where(slot >= base_count, slot - base_count, slot)
            shared = (row < retained)[:, None]
            prior = (slot[:, None] * HEADS + head) * 64 + d[None, :]
            offset = batch * kv_sb + ((row[:, None] - retained) * HEADS + head) * 64 + d[None, :]
            key_ptr = tl.where(shared, base_k + prior, k + offset)
            value_ptr = tl.where(shared, base_v + prior, v + offset)
        else:
            offset = batch * kv_sb + (row[:, None] * HEADS + head) * 64 + d[None, :]
            key_ptr = k + offset
            value_ptr = v + offset
        keys = tl.load(key_ptr, valid[:, None], other=0.).to(tl.float32)
        scores = tl.sum(keys * query[None, :], axis=1) * SCALE
        scores = tl.where(valid, scores, -float('inf'))
        new_max = tl.maximum(maximum, tl.max(scores, axis=0))
        correction = tl.exp(maximum - new_max)
        probs = tl.exp(scores - new_max)
        values = tl.load(value_ptr, valid[:, None], other=0.).to(tl.float32)
        acc = acc * correction + tl.sum(probs[:, None] * values, axis=0)
        denominator = denominator * correction + tl.sum(probs, axis=0)
        maximum = new_max
    tl.store(out + batch * out_sb + head * 64 + d, acc / denominator)


def decode_group(q, k, v, out, count, scale, *, prefix=None, first=0, retained=0):
    """One BF16 Model D decode group, [B,H,64] and compact [B,capacity,H,64]."""
    batch, heads, _ = q.shape
    _decode_group_kernel[(batch, heads)](
        *map(_ptr, (q, k, v, out)), count + retained, q.strides[0] // q.itemsize,
        k.strides[0] // k.itemsize, out.strides[0] // out.itemsize,
        _ptr(prefix.k if retained else k), _ptr(prefix.v if retained else v),
        retained, first, prefix.count if retained else 0, SHARED=bool(retained),
        HEADS=heads, SCALE=scale, BLOCK=64, num_warps=4,
    )


@triton.jit(do_not_specialize=['position', 'length', 'channel_stride'])
def _suffix_attention_kernel(q, k, v, out, long_k, long_v, short_k, short_v,
                             k4, v4, k9, v9, k15, v15, position, length, channel_stride,
                             Q_STEP: tl.constexpr, K_STEP: tl.constexpr, V_STEP: tl.constexpr,
                             BLOCK: tl.constexpr):
    # One program per (branch, suffix query, head). Read only causal suffix
    # rows, in exactly the same reduction order as _decode_group_kernel.
    batch = tl.program_id(0)
    t = tl.program_id(1)
    head = tl.program_id(2)
    d = tl.arange(0, 64)
    index = batch * length + t
    query = tl.load(q + index * Q_STEP + head * 64 + d).to(tl.float32)
    sparse = head >= 13
    phase = tl.where(head == 13, 4, tl.where(head == 14, 9, 15))
    window = tl.where(head == 0, 4096, 512)
    # Number of phase-selected positions strictly before the committed boundary.
    past = (position + 15 - phase) // 16
    retained = tl.where(sparse, past, tl.minimum(position, window - t - 1))
    count = tl.where(sparse, (position + t + 16 - phase) // 16, retained + t + 1)
    first = tl.where(sparse, 0, (position - retained) % window)
    stride = tl.where(sparse, 16, 1)
    offset = tl.where(sparse, past * 16 + phase - position, 0)
    heads = tl.where((head > 0) & (head < 13), 12, 1)
    local_head = tl.where(heads == 12, head - 1, 0)
    prefix_k = tl.where(head == 0, long_k, tl.where(head < 13, short_k,
                        tl.where(head == 13, k4, tl.where(head == 14, k9, k15))))
    prefix_v = tl.where(head == 0, long_v, tl.where(head < 13, short_v,
                        tl.where(head == 13, v4, tl.where(head == 14, v9, v15))))
    acc = tl.zeros((64,), tl.float32)
    maximum = -float('inf')
    denominator = 0.0
    for start in tl.range(0, count, BLOCK):
        row = start + tl.arange(0, BLOCK)
        valid = row < count
        shared = (row < retained)[:, None]
        slot = first + row
        slot = tl.where((slot >= window) & (head < 13), slot - window, slot)
        # Keeping the channel stride dynamic matches decode_group's scalar
        # reduction layout; vectorizing by eight changes BF16 rounding.
        channels = d[None, :] * channel_stride
        prior = (slot[:, None] * heads + local_head) * 64 + channels
        tail = (batch * length + offset + (row - retained) * stride)[:, None]
        channel = head * 64 + channels
        key_ptr = tl.where(shared, prefix_k + prior, k + tail * K_STEP + channel)
        value_ptr = tl.where(shared, prefix_v + prior, v + tail * V_STEP + channel)
        keys = tl.load(key_ptr, valid[:, None], other=0.).to(tl.float32)
        scores = tl.sum(keys * query[None, :], axis=1) * 0.125
        scores = tl.where(valid, scores, -float('inf'))
        new_max = tl.maximum(maximum, tl.max(scores, axis=0))
        correction = tl.exp(maximum - new_max)
        probs = tl.exp(scores - new_max)
        values = tl.load(value_ptr, valid[:, None], other=0.).to(tl.float32)
        acc = acc * correction + tl.sum(probs[:, None] * values, axis=0)
        denominator = denominator * correction + tl.sum(probs, axis=0)
        maximum = new_max
    tl.store(out + index * 1024 + head * 64 + d, acc / tl.where(count > 0, denominator, 1.0))


def suffix_attention(q, k, v, out, cache):
    """Model D throwaway suffix; empty sparse histories supply unused pointers."""
    batch, length = q.shape[:2]
    stores = (s.prefix for s in cache.local + cache.sparse)
    buffers = [a for s in stores for a in ((s.k, s.v) if s.count else (k, v))]
    _suffix_attention_kernel[(batch, length, 16)](
        *map(_ptr, (q, k, v, out, *buffers)), cache.next_position, length, k.strides[3] // k.itemsize,
        *(x.strides[1] // x.itemsize for x in (q, k, v)), BLOCK=64, num_warps=4)


@dataclass(frozen=True)
class LocalAttentionCache:
    q: object
    k: object
    v: object
    documents: object
    output: object
    lse_log2: object
    unused_head_indices: object
    scale: float
    window: int = LOCAL_WINDOW
    long_window: int = LOCAL_WINDOW
    long_heads: int = 0
    skip_head: int = -1
    runtime_length: bool = False


def _shape_strides(strides, runtime_length):
    # Legacy launches still compile length and batch strides as constants.
    return strides if runtime_length else (tl.constexpr(strides[0]), *strides[1:])


def _validate(q, k, v, documents, *, window, long_window, long_heads, scale):
    import cupy as cp
    if not all(isinstance(array, cp.ndarray) for array in (q, k, v, documents)):
        raise TypeError("Triton local attention requires CuPy arrays")
    if q.ndim != 4 or q.shape[2:] != (16, 64):
        raise ValueError("Triton local Q must have shape [B,T,16,64]")
    if (k.shape != v.shape or k.shape[:2] != q.shape[:2]
            or k.shape[2:] not in ((4, 64), (16, 64))):
        raise ValueError("Triton local K/V must have shape [B,T,4 or 16,64]")
    if documents.shape != q.shape[:2]:
        raise ValueError("document IDs must have shape [B,T]")
    if any(str(array.dtype) != "bfloat16" for array in (q, k, v)):
        raise ValueError("Triton local backend requires BF16 Q/K/V")
    if str(documents.dtype) != "int32":
        raise ValueError("Triton local backend requires int32 document IDs")
    if any(array.strides[-1] != array.dtype.itemsize for array in (q, k, v)):
        raise ValueError("contiguous Q/K/V head dimension required")
    if window != LOCAL_WINDOW:
        raise ValueError("Triton local backend requires short window 512")
    if not isinstance(long_window, (int, np.integer)) or long_window < LOCAL_WINDOW:
        raise ValueError("long_window must be a positive integer >= 512")
    if not isinstance(long_heads, (int, np.integer)) or not 0 <= long_heads <= N_Q_HEADS:
        raise ValueError("long_heads must be an integer in [0, 16]")
    if float(scale) != 0.125:
        raise ValueError("Triton local backend is specialized to scale 0.125")
    if q.shape[1] == 0:
        raise ValueError("empty sequence")


def local_attention_forward(
    q, k, v, document_ids, *, window=512, scale=0.125,
    long_window=None, long_heads=0, skip_head=-1, runtime_length=False,
):
    """BF16 EOS-safe local attention with optional long-window leading heads.

    ``window`` remains fixed at 512. ``long_window`` defaults to ``window``;
    query heads before ``long_heads`` use it. Returns FP32 [B,T,16,64]
    context without allocating T*T probabilities.
    """
    import cupy as cp
    if long_window is None:
        long_window = window
    docs = cp.asarray(document_ids, dtype=cp.int32)
    _validate(
        q, k, v, docs, window=window, long_window=long_window,
        long_heads=long_heads, scale=scale,
    )
    window = int(window)
    long_window = int(long_window)
    long_heads = int(long_heads)
    batch, length = (int(value) for value in q.shape[:2])
    out = cp.empty(q.shape, dtype=cp.float32)
    lse = cp.empty(q.shape[:3], dtype=cp.float32)
    heads = cp.empty((1,), dtype=cp.int32)  # unused: all heads are contiguous
    qs, ks, vs, ds, os, ls = map(
        _element_strides, (q, k, v, docs, out, lse)
    )
    qs, ks, vs, ds, os, ls = (_shape_strides(v, runtime_length) for v in (qs, ks, vs, ds, os, ls))
    n_ctx = length if runtime_length else tl.constexpr(length)
    head_groups = []
    if long_heads:
        head_groups.append((0, long_heads, long_window))
    if long_heads < N_Q_HEADS:
        head_groups.append((long_heads, N_Q_HEADS - long_heads, window))
    if skip_head >= 0:
        head_groups = [
            (lo, hi - lo, win)
            for begin, count, win in head_groups
            for lo, hi in ((begin, min(begin + count, skip_head)),
                           (max(begin, skip_head + 1), begin + count))
            if hi > lo
        ]
    for head_begin, head_count, head_window in head_groups:
        _fwd_kernel[(triton.cdiv(length, 64), batch * head_count)](
            _ptr(q), _ptr(k), _ptr(v), _ptr(docs), _ptr(out), _ptr(lse), _ptr(heads),
            *qs[:3], *ks[:3], *vs[:3], *ds[:2], *os[:3], *ls[:3],
            n_ctx=n_ctx, scale_log2=float(scale) * _LOG2E,
            active_mask=0xFFFF, head_begin=head_begin, head_count=head_count,
            use_head_indices=False, group_size=N_Q_HEADS // int(k.shape[2]),
            window=head_window, block_m=64, block_n=64,
            num_warps=4, num_stages=3,
        )
    cache = LocalAttentionCache(
        q, k, v, docs, out, lse, heads, float(scale),
        window, long_window, long_heads, skip_head, runtime_length,
    )
    return out, cache


def local_attention_backward(d_out, cache):
    """Return FP32 dQ, dK, dV; each KV head owns its query-group sum."""
    import cupy as cp
    q, k, v, docs = cache.q, cache.k, cache.v, cache.documents
    dtype = str(d_out.dtype)
    if (d_out.shape != q.shape or dtype not in ('float32', 'bfloat16')
            or (dtype == 'bfloat16' and cp.cuda.runtime.is_hip)):
        raise ValueError('local Triton backward requires Q-shaped FP32 d_out (BF16 also on CUDA)')
    batch, length = map(int, q.shape[:2])
    kv_heads = int(k.shape[2])
    group_size = N_Q_HEADS // kv_heads
    dq = cp.empty(q.shape, dtype=cp.float32)
    dk = cp.empty(k.shape, dtype=cp.float32)
    dv = cp.empty(v.shape, dtype=cp.float32)
    delta = cp.empty(q.shape[:3], dtype=cp.float32)
    qs, ks, vs, ds, os, dos, ls, dels, dqs, dks, dvs = map(
        _element_strides, (
            q, k, v, docs, cache.output, d_out, cache.lse_log2, delta, dq, dk, dv,
        )
    )
    runtime_length = cache.runtime_length
    qs, ks, vs, ds, os, dos, ls, dels, dqs, dks, dvs = (
        _shape_strides(v, runtime_length) for v in (qs, ks, vs, ds, os, dos, ls, dels, dqs, dks, dvs)
    )
    n_ctx = length if runtime_length else tl.constexpr(length)
    grid = triton.cdiv(length, 64)
    # The 64x64 backward tiles spill heavily on HIP (especially the two
    # simultaneous dK/dV accumulators); smaller tiles preserve ownership and
    # masking while reducing live state. Keep the established CUDA geometry.
    backward_tile = 32 if cp.cuda.runtime.is_hip else 64
    backward_grid = triton.cdiv(length, backward_tile)
    active_mask = (0xFFFF if cache.skip_head < 0 else
                   0xFFFF & ~(1 << cache.skip_head))
    _delta_kernel[(grid, batch * 16)](
        _ptr(cache.output), _ptr(d_out), _ptr(delta),
        *os[:3], *dos[:3], *dels[:3],
        n_ctx=n_ctx, active_mask=active_mask, block_m=64, num_warps=4,
    )
    head_groups = []
    if cache.long_heads:
        head_groups.append((0, cache.long_heads, cache.long_window))
    if cache.long_heads < N_Q_HEADS:
        head_groups.append((
            cache.long_heads, N_Q_HEADS - cache.long_heads, cache.window,
        ))
    if cache.skip_head >= 0:
        head_groups = [
            (lo, hi - lo, win)
            for begin, count, win in head_groups
            for lo, hi in ((begin, min(begin + count, cache.skip_head)),
                           (max(begin, cache.skip_head + 1), begin + count))
            if hi > lo
        ]
    for head_begin, head_count, head_window in head_groups:
        _dq_kernel[(backward_grid, batch * head_count)](
            _ptr(q), _ptr(k), _ptr(v), _ptr(docs), _ptr(d_out),
            _ptr(cache.lse_log2), _ptr(delta), _ptr(dq),
            _ptr(cache.unused_head_indices),
            *qs[:3], *ks[:3], *vs[:3], *ds[:2], *dos[:3], *ls[:3],
            *dels[:3], *dqs[:3],
            n_ctx=n_ctx, scale=cache.scale, scale_log2=cache.scale * _LOG2E,
            active_mask=0xFFFF, head_begin=head_begin, head_count=head_count,
            use_head_indices=False, group_size=group_size, window=head_window,
            block_m=backward_tile, block_n=backward_tile, num_warps=4, num_stages=3,
            loop_stages=(1 if cp.cuda.runtime.is_hip and environ.get(
                'MINI_LLM_HIP_DQ_LOOP_STAGES', '1') == '1' else 2),
        )
    # The HIP GQA reduction specializations are unnecessary for one query per KV.
    if (group_size == 4 and cp.cuda.runtime.is_hip
            and environ.get('MINI_LLM_HIP_SPLIT_KV_BACKWARD', '2') == '2'):
        from .triton_hip_local_kv import backward as hip_kv_backward
        dk, dv = hip_kv_backward(d_out, cache, delta=delta)
        return dq, dk, dv
    split_query_heads = (
        group_size == 4 and cp.cuda.runtime.is_hip
        and environ.get('MINI_LLM_HIP_SPLIT_KV_BACKWARD', '2') == '1'
    )
    if split_query_heads:
        partial_dk = cp.empty(q.shape, dtype=cp.float32)
        partial_dv = cp.empty(q.shape, dtype=cp.float32)
        kv_dk, kv_dv = partial_dk, partial_dv
        dks, dvs = (_shape_strides(_element_strides(v), runtime_length) for v in (partial_dk, partial_dv))
    else:
        kv_dk, kv_dv = dk, dv
    _dkdv_kernel[(backward_grid, batch * (N_Q_HEADS if split_query_heads else kv_heads))](
        _ptr(q), _ptr(k), _ptr(v), _ptr(docs), _ptr(d_out),
        _ptr(cache.lse_log2), _ptr(delta), _ptr(kv_dk), _ptr(kv_dv),
        *qs[:3], *ks[:3], *vs[:3], *ds[:2], *dos[:3], *ls[:3], *dels[:3],
        *dks[:3], *dvs[:3],
        n_ctx=n_ctx, scale=cache.scale, scale_log2=cache.scale * _LOG2E,
        active_mask=0xFFFF, local_window=cache.window,
        long_window=cache.long_window, long_heads=cache.long_heads,
        skip_head=cache.skip_head, kv_heads=kv_heads, group_size=group_size,
        block_m=backward_tile, block_n=backward_tile,
        split_query_heads=split_query_heads, num_warps=4, num_stages=3,
    )
    if split_query_heads:
        n_elements = batch * length * 4 * 64
        _reduce_query_head_kv_kernel[(triton.cdiv(n_elements, 256),)](
            _ptr(partial_dk), _ptr(partial_dv), _ptr(dk), _ptr(dv),
            n_elements=n_elements, block=256, num_warps=4,
        )
    return dq, dk, dv
