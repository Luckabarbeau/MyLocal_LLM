"""Packed BF16 expert execution using the existing grouped cuBLAS bridge."""

from itertools import accumulate

import triton
import triton.language as tl

from mini_llm.backend import asnumpy, xp
from mini_llm.ops.cublas_grouped import (
    CompactRowMajorGemmProblem, RowMajorGemmGroup, grouped_bf16_gemm,
)
from mini_llm.ops.experts import _fused_swiglu_backward, _fused_swiglu_forward
from mini_llm.ops.silu import silu, silu_prime
from mini_llm.ops.triton_matrix_pool_0102s import _Pointer


def _segments(moe, selected):
    ids = selected.reshape(-1)
    expert_count = len(moe.experts)
    if moe.counting_expert_order and expert_count <= 32 and ids.size <= 32768:
        from mini_llm.ops.triton_model_c_expert_io import stable_expert_order
        order, totals = stable_expert_order(ids, expert_count)
    else:
        order = xp.argsort(ids, kind='stable')
        totals = xp.sum(ids[:, None] == xp.arange(expert_count), axis=0, dtype=xp.int32)
    counts = asnumpy(totals)
    return order, tuple((expert, slice(int(end-count), int(end)))
                        for expert, count, end in zip(moe.experts, counts, accumulate(counts)) if count)


def _gemms(specs):
    groups = []
    for a, b, c, ta, tb in specs:
        m, n = c.shape
        k = a.shape[0 if ta else 1]
        groups.append(RowMajorGemmGroup((CompactRowMajorGemmProblem(
            a.data.ptr, b.data.ptr, c.data.ptr, m, n, k,
            a.strides[0] // a.itemsize, b.strides[0] // b.itemsize,
            c.strides[0] // c.itemsize, ta, tb,
        ),)))
    if not grouped_bf16_gemm(groups):
        raise RuntimeError('Model C grouped dispatch requires grouped BF16 cuBLAS GEMM')


def _gate_up(moe, chunk, selected, *, fused_io, save, forward_only=False):
    order, segments = _segments(moe, selected)
    if fused_io:
        from mini_llm.ops.triton_model_c_expert_io import pack
        x = pack(chunk, order, moe.k)
    else:
        x = chunk[order // moe.k]
    if moe.fused_gate_up and (forward_only or chunk.shape[0] <= moe.fused_gate_up_replay_rows):
        from mini_llm.ops.triton_model_c_expert_projection import gate_up
        g, u, h = gate_up(x, segments, save=save)
        return order, segments, x, g, u, h
    width = moe.experts[0].d_ff
    g = xp.empty((x.shape[0], width), dtype=x.dtype)
    u = xp.empty_like(g)
    _gemms([(x[sl], weight.data, target[sl], False, False)
            for expert, sl in segments
            for weight, target in ((expert.W_gate, g), (expert.W_up, u))])
    h = _fused_swiglu_forward(g, u)
    if h is None:
        # The grouped GEMM bridge interprets its operands as BF16.
        h = (silu(g.astype('float32')) * u).astype(x.dtype)
    return order, segments, x, g if save else None, u if save else None, h


@triton.jit
def _accumulate_gradients(INPUT, DEST, N: tl.constexpr, TILE: tl.constexpr):
    expert = tl.program_id(1)
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    target = tl.load(DEST + expert).to(tl.pointer_type(tl.float32))
    old = tl.load(target + offsets, offsets < N, other=0)
    update = tl.load(INPUT + expert * N + offsets, offsets < N, other=0).to(tl.float32)
    tl.store(target + offsets, old + update, offsets < N)


def _add_weight_gradients(updates, weights):
    destinations = xp.asarray([w.grad.data.ptr for w in weights], dtype=xp.uint64)
    n = weights[0].size
    _accumulate_gradients[(triton.cdiv(n, 1024), len(weights))](
        _Pointer(updates, tl.bfloat16), _Pointer(destinations, tl.uint64), n, 1024,
    )


def _unpack(packed, order, shape):
    result = xp.empty_like(packed)
    result[order] = packed
    return result.reshape(shape)


def forward(moe, chunk, selected, weights, *, retain=False):
    fused_io = moe.fused_expert_io and chunk.shape[0] >= moe.fused_expert_io_min_rows
    order, segments, x, g, u, h = _gate_up(moe, chunk, selected, fused_io=fused_io,
                                         save=retain, forward_only=True)
    y = xp.empty_like(x)
    _gemms([(h[sl], expert.W_down.data, y[sl], False, False) for expert, sl in segments])
    if fused_io:
        from mini_llm.ops.triton_model_c_expert_io import reduce
        out = reduce(y, order, moe.k, weights=weights)
    else:
        routed = _unpack(y, order, selected.shape + (chunk.shape[-1],))
        out = (routed.astype(weights.dtype) * weights[..., None]).sum(axis=1)
    return (out, dict(order=order, segments=segments, g=g, u=u, h=h,
                      y=None if moe.grouped else y)) if retain else out


def backward(moe, chunk, selected, weights, upstream, accumulate_parameter_grads, *, retained=None):
    fused_io = moe.fused_expert_io and chunk.shape[0] >= moe.fused_expert_io_min_rows
    if retained is None:
        order, segments, x, g, u, h = _gate_up(moe, chunk, selected, fused_io=fused_io, save=True)
    else:
        order, segments = retained['order'], retained['segments']
        g, u, h = (retained.pop(name) for name in ('g', 'u', 'h'))
        if fused_io:
            from mini_llm.ops.triton_model_c_expert_io import pack
            x = pack(chunk, order, moe.k)
        else:
            x = chunk[order // moe.k]
    weighted_route = moe.reuse_down_for_router and retained is None and not moe.grouped
    if fused_io or weighted_route:
        from mini_llm.ops.triton_model_c_expert_io import pack
        dy = pack(upstream, order, moe.k, weights=weights, dtype=x.dtype)
        raw = None
    else:
        raw = upstream[order // moe.k].astype('float32', copy=False)
        dy = (raw * weights.reshape(-1)[order, None]).astype(x.dtype)
    dh = xp.empty_like(h)
    jobs = [(dy[sl], expert.W_down.data, dh[sl], False, True) for expert, sl in segments]
    if not moe.grouped and not weighted_route:
        if retained is None:
            y = xp.empty_like(x)
            jobs.extend((h[sl], expert.W_down.data, y[sl], False, False) for expert, sl in segments)
        else:
            y = retained.pop('y')
    _gemms(jobs)
    del jobs
    if moe.grouped:
        dweights = None
    elif weighted_route:
        # h · (pG @ W_down.T) = p(G · (h @ W_down)). Reuse dH,
        # accepting BF16 rounding on the other side of the contraction.
        from mini_llm.ops.triton_model_c_expert_io import weighted_route_grad
        dweights = weighted_route_grad(dh, h, order, weights.shape)
    elif fused_io:
        from mini_llm.ops.triton_model_c_expert_io import route_grad
        dweights = route_grad(upstream, y, order, weights.shape)
        del y
    else:
        dweights = _unpack((raw * y.astype('float32')).sum(axis=-1), order, weights.shape)
        del y
    del raw
    direct = accumulate_parameter_grads and moe.grouped_wgrad == 'triton'
    if direct:
        from mini_llm.ops.triton_model_c_expert_wgrad import accumulate
        spans = xp.asarray([(sl.start, sl.stop) for _, sl in segments], dtype=xp.int32)
        accumulate(h, dy, spans, [expert.W_down for expert, _ in segments])
    elif accumulate_parameter_grads:
        # One layer's BF16 reduction products, never a second model gradient bank.
        weights_down = [expert.W_down for expert, _ in segments]
        dw = xp.empty((len(segments),) + weights_down[0].shape, dtype=x.dtype)
        _gemms([(h[sl], dy[sl], dw[i], True, False)
                for i, (_, sl) in enumerate(segments)])
        _add_weight_gradients(dw, weights_down)
        del dw
    del h, dy
    gradients = _fused_swiglu_backward(dh, g, u, reuse_dh=True, reuse_g=True)
    if gradients is None:
        gate = g.astype('float32')
        gradients = ((dh * u.astype('float32') * silu_prime(gate)).astype(x.dtype),
                     (dh * silu(gate)).astype(x.dtype))
    dg, du = gradients
    del gradients, dh, g, u
    # The dual-accumulator kernel wins on small chunks, but large
    # top-4 workloads are faster with separate cuBLAS contractions.
    dx_up = None
    if moe.fused_gate_up_dx and chunk.shape[0] <= 1024:
        from mini_llm.ops.triton_model_c_expert_projection import gate_up_dx
        dx_gate = gate_up_dx(dg, du, segments)
    else:
        dx_gate, dx_up = xp.empty_like(x), xp.empty_like(x)
        _gemms([(grad[sl], weight.data, target[sl], False, True)
                for expert, sl in segments for grad, weight, target in (
                    (dg, expert.W_gate, dx_gate), (du, expert.W_up, dx_up),
                )])
    if fused_io:
        from mini_llm.ops.triton_model_c_expert_io import reduce
        expert_dx = reduce(dx_gate, order, moe.k, addend=dx_up)
        del dx_gate
    elif dx_up is not None:
        dx_gate += dx_up
    del dx_up
    if direct:
        accumulate(x, dg, spans, [e.W_gate for e, _ in segments],
                   b1=du, second_weights=[e.W_up for e, _ in segments])
    elif accumulate_parameter_grads:
        for grad, weights_for_expert in ((dg, [e.W_gate for e, _ in segments]),
                                         (du, [e.W_up for e, _ in segments])):
            dw = xp.empty((len(segments),) + weights_for_expert[0].shape, dtype=x.dtype)
            _gemms([(x[sl], grad[sl], dw[i], True, False)
                    for i, (_, sl) in enumerate(segments)])
            _add_weight_gradients(dw, weights_for_expert)
            del dw
    if fused_io:
        return expert_dx, dweights, weighted_route
    packed_dx = _unpack(dx_gate, order, selected.shape + (chunk.shape[-1],))
    return packed_dx.sum(axis=1, dtype=xp.float32), dweights, weighted_route
