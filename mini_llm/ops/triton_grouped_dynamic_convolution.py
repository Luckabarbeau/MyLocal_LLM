"""Compact coefficient and gather kernels for grouped causal convolution."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from mini_llm.backend import xp
from .triton_dynamic_convolution import _edges, _metadata, _ptr
from .inference_graph import triton_on_current_stream


@triton.jit(do_not_specialize=['T'])
def _scores(QK, BIAS, DOC, VALID, A, T, R: tl.constexpr, G: tl.constexpr,
            P: tl.constexpr, SCALE: tl.constexpr, BR: tl.constexpr,
            BG: tl.constexpr, BP: tl.constexpr, DOCS: tl.constexpr, MASK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BR)
    g = tl.program_id(1) * BG + tl.arange(0, BG)
    p = tl.arange(0, BP)
    past = row - j - 1
    use = _edges(DOC, VALID, row, past, j, T, R, DOCS, MASK)
    gp = g[:, None] * P + p[None, :]
    lane = (g[:, None] < G) & (p[None, :] < P)
    q = tl.load(QK + row * 2 * G * P + gp, lane, other=0).to(tl.float32)
    k = tl.load(QK + (past[:, None, None] * 2 + 1) * G * P + gp[None, :, :],
                use[:, None, None] & lane[None, :, :], other=0).to(tl.float32)
    ij = j[:, None] * G + g[None, :]
    active = (j[:, None] < R) & (g[None, :] < G)
    bias = tl.load(BIAS + ij, active, other=0).to(tl.float32)
    a = libdevice.tanh(tl.sum(q[None, :, :] * k, axis=2) * SCALE + bias)
    tl.store(A + row * R * G + ij, tl.where(use[:, None], a, 0.0), active)


@triton.jit(do_not_specialize=['T'])
def _delta(H, DY, W, DOC, VALID, A, DS, T, R: tl.constexpr, G: tl.constexpr,
           D: tl.constexpr, SCALE: tl.constexpr, BR: tl.constexpr,
           BG: tl.constexpr, BD: tl.constexpr, DOCS: tl.constexpr, MASK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BR)
    g = tl.program_id(1) * BG + tl.arange(0, BG)
    d = tl.arange(0, BD)
    past = row - j - 1
    use = _edges(DOC, VALID, row, past, j, T, R, DOCS, MASK)
    gd = g[:, None] * D + d[None, :]
    lane = (g[:, None] < G) & (d[None, :] < D)
    u = tl.load(DY + row * G * D + gd, lane, other=0).to(tl.float32)
    h = tl.load(H + past[:, None, None] * G * D + gd[None, :, :],
                use[:, None, None] & lane[None, :, :], other=0).to(tl.float32)
    ij = j[:, None] * G + g[None, :]
    active = (j[:, None] < R) & (g[None, :] < G)
    a = tl.load(A + row * R * G + ij, active, other=0)
    w = tl.load(W + j[:, None, None] * G * D + gd[None, :, :],
                (j[:, None, None] < R) & lane[None, :, :], other=0).to(tl.float32)
    ds = tl.sum(u[None, :, :] * h * w, axis=2) * SCALE * (1.0 - a * a)
    tl.store(DS + row * R * G + ij, tl.where(use[:, None], ds, 0.0), active)


@triton.jit(do_not_specialize=['T'])
def _gather(X, A, W, Y, T, R: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
            SCALE: tl.constexpr, FUTURE: tl.constexpr, BG: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    g = tl.program_id(1) * BG + tl.arange(0, BG)
    d = tl.arange(0, BD)
    gd = g[:, None] * D + d[None, :]
    lane = (g[:, None] < G) & (d[None, :] < D)
    acc = tl.full((BG, BD), 0.0, tl.float32)
    for j in tl.static_range(R):
        if FUTURE:
            src = row + j + 1
            use = row % T + j + 1 < T
            a = tl.load(A + (src * R + j) * G + g, use & (g < G), other=0)
        else:
            src = row - j - 1
            use = row % T > j
            a = tl.load(A + (row * R + j) * G + g, g < G, other=0)
        v = tl.load(X + src * G * D + gd, use & lane, other=0).to(tl.float32)
        w = tl.load(W + j * G * D + gd, lane, other=0).to(tl.float32)
        acc += a[:, None] * v * w
    tl.store(Y + row * G * D + gd, acc * SCALE, lane)


@triton.jit(do_not_specialize=['N', 'T'])
def _temporal_partials(H, DY, A, PART, N, T, R: tl.constexpr, G: tl.constexpr,
                       D: tl.constexpr, SCALE: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    # One FP32 vector per tile and offset, not one window per token. Masked
    # document edges already have a=0, including the first row of each batch.
    tile, j = tl.program_id(0), tl.program_id(1)
    c = tl.program_id(2) * BC + tl.arange(0, BC)
    row = tile * BT + tl.arange(0, BT)
    use = (row < N) & (row % T > j)
    lane = use[:, None] & (c[None, :] < G * D)
    addr = row[:, None] * G * D + c[None, :]
    h = tl.load(H + addr - (j + 1) * G * D, lane, other=0).to(tl.float32)
    dy = tl.load(DY + addr, lane, other=0).to(tl.float32)
    a = tl.load(A + (row[:, None] * R + j) * G + c[None, :] // D, lane, other=0)
    partial = tl.sum((a * SCALE) * (dy * h), axis=0)
    tl.store(PART + (tile * R + j) * G * D + c, partial, c < G * D)


@triton.jit(do_not_specialize=['T'])
def _delta_temporal(H, DY, W, DOC, VALID, A, DS, PART, T, SCALE: tl.constexpr,
                    DOCS: tl.constexpr, MASK: tl.constexpr):
    # One 64-row by 64-channel tile for a single offset and group. Both
    # derivatives use dy * history but reduce it along different dimensions.
    tile, g, j = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tile * 64 + tl.arange(0, 64)
    past = row - j - 1
    c = g * 64 + tl.arange(0, 64)
    use = _edges(DOC, VALID, row, past, j, T, 15, DOCS, MASK)
    ij = row * 240 + j * 16 + g
    a = tl.load(A + ij)
    h = tl.load(H + past[:, None] * 1024 + c[None, :], use[:, None], other=0.).to(tl.float32)
    dy = tl.load(DY + row[:, None] * 1024 + c[None, :]).to(tl.float32)
    w = tl.load(W + j * 1024 + c).to(tl.float32)
    product = dy * h
    ds = tl.sum(product * w[None, :], axis=1) * SCALE * (1. - a * a)
    tl.store(DS + ij, tl.where(use, ds, 0.))
    dw = tl.sum((a * SCALE)[:, None] * product, axis=0)
    tl.store(PART + (tile * 15 + j) * 1024 + c, dw)


@triton.jit(do_not_specialize=['T'])
def _qk_grad(QK, DS, DQK, T, R: tl.constexpr, G: tl.constexpr, P: tl.constexpr,
             SCALE: tl.constexpr, BG: tl.constexpr, BP: tl.constexpr):
    row = tl.program_id(0)
    g = tl.program_id(1) * BG + tl.arange(0, BG)
    p = tl.arange(0, BP)
    gp = g[:, None] * P + p[None, :]
    lane = (g[:, None] < G) & (p[None, :] < P)
    dq = tl.full((BG, BP), 0.0, tl.float32)
    dk = tl.full((BG, BP), 0.0, tl.float32)
    for j in tl.static_range(R):
        past, future = row - j - 1, row + j + 1
        past_ok, future_ok = row % T > j, row % T + j + 1 < T
        dsq = tl.load(DS + (row * R + j) * G + g, g < G, other=0) * SCALE
        dsk = tl.load(DS + (future * R + j) * G + g, future_ok & (g < G), other=0) * SCALE
        k = tl.load(QK + (past * 2 + 1) * G * P + gp, past_ok & lane, other=0).to(tl.float32)
        q = tl.load(QK + future * 2 * G * P + gp, future_ok & lane, other=0).to(tl.float32)
        dq += dsq[:, None] * k
        dk += dsk[:, None] * q
    tl.store(DQK + row * 2 * G * P + gp, dq, lane)
    tl.store(DQK + (row * 2 + 1) * G * P + gp, dk, lane)


@triton.jit(do_not_specialize=['N'])
def _bias_grad(DS, OUT, N, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    # Parallelize over narrow columns of the compact [rows, offsets * groups]
    # tape. Each output has a single writer, including partial final tiles.
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    t = tl.arange(0, BT)
    acc = tl.full((BT, BC), 0., tl.float32)
    for i in range(0, N, BT):
        acc += tl.load(DS + (i + t[:, None]) * WIDTH + c[None, :],
                       (i + t[:, None] < N) & (c[None, :] < WIDTH), other=0.)
    tl.store(OUT + c, tl.sum(acc, axis=0), c < WIDTH)


def _coefficients(qk, bias, documents, valid, score_scale):
    b, t, _, g, p = qk.shape
    r = bias.shape[0]
    a = xp.empty((b * t, r, g), dtype=xp.float32)
    docs, mask = _metadata(documents, valid, a)
    bg = min(4, triton.next_power_of_2(g))
    triton_on_current_stream(_scores, (b * t, triton.cdiv(g, bg)))(
        _ptr(qk), _ptr(bias), docs, mask, _ptr(a), t, r, g, p, score_scale,
        triton.next_power_of_2(r), bg, triton.next_power_of_2(p),
        documents is not None, valid is not None, enable_fp_fusion=False,
    )
    return a, docs, mask


def _apply(x, a, temporal, scale, *, future=False):
    b, t, hidden = x.shape
    _, r, g = a.shape
    d = hidden // g
    y = xp.empty(x.shape, dtype=xp.float32)
    bg = min(8, triton.next_power_of_2(g), max(1, 512 // triton.next_power_of_2(d)))
    triton_on_current_stream(_gather, (b * t, triton.cdiv(g, bg)))(
        _ptr(x), _ptr(a), _ptr(temporal), _ptr(y), t, r, g, d, scale, future, bg,
        triton.next_power_of_2(d), enable_fp_fusion=False,
    )
    return y


def forward(h, qk, bias, temporal, documents, valid, score_scale, value_scale, *, return_coefficients=False):
    a, _, _ = _coefficients(qk, bias, documents, valid, score_scale)
    output = _apply(h, a, temporal, value_scale)
    return (output, a) if return_coefficients else output


def backward(h, dy, qk, bias, temporal, documents, valid, score_scale, value_scale, *,
             coefficients=None, temporal_grad=None, tiled_bias_grad=False, fused_temporal_grad=False):
    b, t, _, g, p = qk.shape
    r, d = bias.shape[0], h.shape[-1] // g
    if coefficients is None:
        a, docs, mask = _coefficients(qk, bias, documents, valid, score_scale)
    else:
        a = coefficients
        # A zero coefficient can also be a valid tanh(0); dScore still needs the mask.
        docs, mask = _metadata(documents, valid, a)
    ds = xp.empty_like(a)
    fused = (fused_temporal_grad and temporal_grad is not None and (r, g, d) == (15, 16, 64)
             and 2048 <= b * t <= 4096 and (b * t) % 64 == 0)
    if fused:
        tiles = b * t // 64
        part = xp.empty((tiles, r, g * d), dtype=xp.float32)
        triton_on_current_stream(_delta_temporal, (tiles, g, r))(
            _ptr(h), _ptr(dy), _ptr(temporal), docs, mask, _ptr(a), _ptr(ds), _ptr(part), t,
            value_scale, documents is not None, valid is not None, num_warps=2, enable_fp_fusion=False,
        )
    else:
        bg = min(4, triton.next_power_of_2(g), max(1, 256 // triton.next_power_of_2(d)))
        triton_on_current_stream(_delta, (b * t, triton.cdiv(g, bg)))(
            _ptr(h), _ptr(dy), _ptr(temporal), docs, mask, _ptr(a), _ptr(ds), t, r, g, d, value_scale,
            triton.next_power_of_2(r), bg, triton.next_power_of_2(d),
            documents is not None, valid is not None, enable_fp_fusion=False,
        )
    dqk = xp.empty(qk.shape, dtype=xp.float32)
    bg = min(8, triton.next_power_of_2(g))
    triton_on_current_stream(_qk_grad, (b * t, triton.cdiv(g, bg)))(
        _ptr(qk), _ptr(ds), _ptr(dqk), t, r, g, p, score_scale, bg,
        triton.next_power_of_2(p), enable_fp_fusion=False,
    )
    if temporal_grad is not None and not fused:
        tiles = triton.cdiv(b * t, 128)
        part = xp.empty((tiles, r, g * d), dtype=xp.float32)
        triton_on_current_stream(_temporal_partials, (tiles, r, triton.cdiv(g * d, 64)))(
            _ptr(h), _ptr(dy), _ptr(a), _ptr(part), b * t, t, r, g, d, value_scale, 128, 64,
        )
    if temporal_grad is not None:
        temporal_grad += part.sum(axis=0)
    dh = _apply(dy, a, temporal, value_scale, future=True)
    if tiled_bias_grad and 1024 <= b * t <= 4096:
        db = xp.empty((r, g), dtype=xp.float32)
        triton_on_current_stream(_bias_grad, (triton.cdiv(r * g, 4),))(
            _ptr(ds), _ptr(db), b * t, r * g, 256, 4, num_warps=4,
        )
    else:
        db = ds.sum(axis=0)
    return dh, dqk, db