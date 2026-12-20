"""Model D BF16 training epilogues for SM120 FFN tiles."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from mini_llm.backend import xp
from .inference_graph import triton_on_current_stream
from .triton_dynamic_convolution import _ptr


@triton.jit
def _sigmoid(gate, BLOCK: tl.constexpr):
    s = tl.div_rn(tl.full((BLOCK, BLOCK), 1., tl.float32), 1. + libdevice.exp(-gate))
    # CUDA's packed kernel flushes subnormal sigmoid values before multiplying.
    return tl.where(s < 1.1754943508222875e-38, 0., s)


# Keep a single masked variant for all compacted row counts. No reduction
# crosses rows, so inactive lanes cannot contribute to a valid result.
@triton.jit(do_not_specialize=['ROWS'])
def _gate_up(X, W, PACKED, ACT, ROWS, TAIL: tl.constexpr, BLOCK: tl.constexpr, STORE_PACKED: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // (6144 // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    n = pid % (6144 // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    valid = m[:, None] < ROWS if TAIL else None
    g = tl.full((BLOCK, BLOCK), 0., tl.float32)
    u = tl.full((BLOCK, BLOCK), 0., tl.float32)
    for start in range(0, 1024, 32):
        k = start + tl.arange(0, 32)
        x = tl.load(X + m[:, None] * 1024 + k[None, :], mask=valid)
        ix = k[:, None] * 12288 + n[None, :]
        g = tl.dot(x, tl.load(W + ix), g)
        u = tl.dot(x, tl.load(W + ix + 6144), u)
    # Match the BF16 projection recomputed in backward even without a tape.
    gate, up = g.to(tl.bfloat16), u.to(tl.bfloat16)
    if STORE_PACKED:
        dest = m[:, None] * 12288 + n[None, :]
        tl.store(PACKED + dest, gate, mask=valid)
        tl.store(PACKED + dest + 6144, up, mask=valid)
    gf = gate.to(tl.float32)
    tl.store(ACT + m[:, None] * 6144 + n[None, :], (gf * _sigmoid(gf, BLOCK)) * up.to(tl.float32), mask=valid)


def gate_up(x, weight, *, bucket_4k=False, store_packed=True):
    rows = x.shape[0]
    if not store_packed:
        packed = None
    elif bucket_4k and rows < 4096:
        packed = xp.empty((4096, 12288), dtype=x.dtype)[:rows]
    else:
        packed = xp.empty((rows, 12288), dtype=x.dtype)
    act = xp.empty((rows, 6144), dtype=x.dtype)
    triton_on_current_stream(_gate_up, (triton.cdiv(rows, 64) * 96,))(
        _ptr(x), _ptr(weight), _ptr(packed if store_packed else act), _ptr(act),
        rows, rows % 64 != 0, 64, store_packed,
        num_warps=4, num_stages=3,
    )
    return packed, act


@triton.jit(do_not_specialize=['ROWS'])
def _down_swiglu(DY, DOWN, PACKED, ACT, ROWS, TAIL: tl.constexpr, BLOCK: tl.constexpr):
    # Each program owns both halves of a disjoint rectangle of the tape.
    pid = tl.program_id(0)
    m = pid // (6144 // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    n = pid % (6144 // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    valid = m[:, None] < ROWS if TAIL else None
    acc = tl.full((BLOCK, BLOCK), 0., tl.float32)
    for start in range(0, 1024, BLOCK):
        k = start + tl.arange(0, BLOCK)
        dy = tl.load(DY + m[:, None] * 1024 + k[None, :], mask=valid)
        down = tl.load(DOWN + n[:, None] * 1024 + k[None, :])
        acc = tl.dot(dy, tl.trans(down), acc)

    # Preserve the BF16 GEMM output boundary and CUDA SwiGLU rounding without
    # writing dH to global memory. Both input loads must precede the stores.
    dh = acc.to(tl.bfloat16).to(tl.float32)
    ix = m[:, None] * 12288 + n[None, :]
    gate = tl.load(PACKED + ix, mask=valid).to(tl.float32)
    up = tl.load(PACKED + ix + 6144, mask=valid).to(tl.float32)
    s = _sigmoid(gate, BLOCK)
    silu = gate * s
    prime = tl.fma(silu, 1. - s, s)
    tl.store(ACT + m[:, None] * 6144 + n[None, :], silu * up, mask=valid)
    tl.store(PACKED + ix, (dh * up) * prime, mask=valid)
    tl.store(PACKED + ix + 6144, dh * silu, mask=valid)


def consume_down_swiglu(dy, down, packed, *, wide=False):
    """Consume a private tape after validating geometry, alignment and device."""
    rows = dy.shape[0]
    act = xp.empty((rows, 6144), dtype=dy.dtype)
    triton_on_current_stream(_down_swiglu, (triton.cdiv(rows, 64) * 96,))(
        _ptr(dy), _ptr(down), _ptr(packed), _ptr(act), rows, rows % 64 != 0, 64,
        num_warps=8 if wide else 4, num_stages=3,
    )
    return act
