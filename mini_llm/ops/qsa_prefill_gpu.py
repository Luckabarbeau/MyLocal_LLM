"""Batched causal QSA for the all-cell prefix, with exact singleton attention.

Packed projections, norms, RoPE, pooling, attention and host commits operate on
whole chunks. Attention masks each query at its own position. Sparse histories
beyond the selection width explicitly retain the reference path.

MINI_LLM_QSA_PROMPT_ATTN=source opts into the pinned native INT8 prompt
attention and FP16 gate, not FP32-equivalent arithmetic. This bypasses the
warp-dots switch, requires source geometry, and leaves canonical host K/V FP32.
MINI_LLM_QSA_SOURCE_SELECT=1 additionally requires source scores and opts into
native radix selection with lower-cell-index ties, independently of decoder
configuration. MINI_LLM_QSA_SOURCE_SLAB_ROWS=128 (default), 256 or 512 controls
score/radix/attention slabs only for that full source combination, budget-clamped.
Unset/0 preserves existing dispatch. No external Strata runtime link.
"""
from functools import lru_cache
import math
import os

import numpy as np

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.ops.rope import get_rope_cos_sin
from mini_llm.ops.qsa_decode_gpu import _SOURCE as SERIAL
from mini_llm.ops.qsa_warp_dots_gpu import _DOTS_SOURCE, finalizer_source
from mini_llm.external import qwen4exp_hoststate as hoststate


@lru_cache(maxsize=8)
def _kernels(device):
    dot = _DOTS_SOURCE.replace('    const int h = blockIdx.x, kh = h / groups;',
        '    int token = blockIdx.z; n += token+1;\n'
        '    q += (long long)token*gridDim.x*256; k += (long long)token*(gridDim.x/groups)*256;\n'
        '    logits += (long long)token*gridDim.x*logit_stride;\n'
        '    const int h = blockIdx.x, kh = h / groups;')
    final = finalizer_source(SERIAL, value_tile=32).replace(
        '    const int h = blockIdx.x, kh = h / groups, lane = threadIdx.x;',
        '    int token = blockIdx.z; n += token+1;\n'
        '    q += (long long)token*gridDim.x*dim; qg += (long long)token*gridDim.x*2*dim;\n'
        '    k += (long long)token*(gridDim.x/groups)*dim; v += (long long)token*(gridDim.x/groups)*dim;\n'
        '    out += (long long)token*gridDim.x*dim; logits += (long long)token*gridDim.x*logit_stride;\n'
        '    const int h = blockIdx.x, kh = h / groups, lane = threadIdx.x;')
    with xp.cuda.Device(device):
        return (xp.RawKernel(dot, 'qsa_warp_dots', options=('--std=c++14','--fmad=false')),
                xp.RawKernel(final, 'qsa_decode', options=('--std=c++14','--fmad=false')))


def _source_prompt_enabled():
    policy = os.environ.get('MINI_LLM_QSA_PROMPT_ATTN', '0')
    if policy not in ('0', 'source'):
        raise ValueError('MINI_LLM_QSA_PROMPT_ATTN must be 0 or source')
    scores = os.environ.get('MINI_LLM_QSA_SOURCE_SCORES', '0')
    if scores not in ('0', '1'):
        raise ValueError('MINI_LLM_QSA_SOURCE_SCORES must be 0 or 1')
    if scores == '1' and policy != 'source':
        raise ValueError('MINI_LLM_QSA_SOURCE_SCORES=1 requires MINI_LLM_QSA_PROMPT_ATTN=source')
    select = os.environ.get('MINI_LLM_QSA_SOURCE_SELECT', '0')
    if select not in ('0', '1'):
        raise ValueError('MINI_LLM_QSA_SOURCE_SELECT must be 0 or 1')
    if select == '1' and (scores != '1' or policy != 'source'):
        raise ValueError('MINI_LLM_QSA_SOURCE_SELECT=1 requires '
                         'MINI_LLM_QSA_SOURCE_SCORES=1 and MINI_LLM_QSA_PROMPT_ATTN=source')
    slab = os.environ.get('MINI_LLM_QSA_SOURCE_SLAB_ROWS', '128')
    if slab not in ('128', '256', '512'):
        raise ValueError('MINI_LLM_QSA_SOURCE_SLAB_ROWS must be 128, 256, or 512')
    if slab != '128' and (policy != 'source' or scores != '1' or select != '1'):
        raise ValueError('MINI_LLM_QSA_SOURCE_SLAB_ROWS=256 or 512 requires '
                         'MINI_LLM_QSA_PROMPT_ATTN=source, MINI_LLM_QSA_SOURCE_SCORES=1 '
                         'and MINI_LLM_QSA_SOURCE_SELECT=1')
    return policy == 'source'


def _validate_source_prompt(attention, state):
    c = attention.config
    scale = c.attention_scale if c.attention_scale is not None else 1/math.sqrt(c.head_dim)
    if (BACKEND_NAME != 'cupy' or state.qsa_state_storage != 'host'
            or not attention.fast_decode
            or (c.n_q_heads, c.n_kv_heads, c.head_dim, c.block_size, c.index_topk)
            != (24, 2, 256, 4, 2048) or scale != 1/16):
        raise ValueError('source QSA prompt attention requires CuPy, fast host state, '
                         '24/2 heads, D=256, block=4, topk=2048 and scale=1/16')
    if (os.environ.get('MINI_LLM_QSA_SOURCE_SCORES', '0') == '1'
            and (c.index_heads, c.index_dim) != (4, 128)):
        raise ValueError('source QSA scores require 4 index heads and index_dim=128')
    if xp.cuda.runtime.is_hip or xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)['major'] < 8:
        raise ValueError('source QSA prompt attention requires NVIDIA sm80+')


def _source_prompt_cache(keys, values):
    """Ephemeral source Q8 pages; never replace canonical FP32 decode state.

    Quantize each cell once per chunk via the pinned append kernel: per-64
    amax/127 rounded to FP16 BEFORE nearest-even/clamped INT8 conversion.
    Attention reads these pages directly, without per-query K/V gathers.
    """
    from . import native_qsa_prefill as native
    from .finite_checks_gpu import all_finite_gpu
    if not all_finite_gpu(keys, values) or bool(
            xp.any(xp.maximum(xp.max(xp.abs(keys)), xp.max(xp.abs(values))) > 65504*127)):
        raise ValueError('source QSA K/V must be finite with representable FP16 scales')
    cache = native.allocate_cache((keys.shape[0]+3)//4)
    native.kv_append(xp.ascontiguousarray(keys), xp.ascontiguousarray(values), 0, cache)
    return cache


def _source_prompt_attention(q, qg, cache, ids, start):
    from . import native_qsa_prefill as native
    steps = xp.asarray(native.make_steps(start, q.shape[0]))
    # Preserve the source gate's FP16 rounding, then meet the FP32 projection API.
    return native.prompt_attn_batch_gated(
        xp.ascontiguousarray(q), cache, xp.ascontiguousarray(ids, dtype=xp.int32),
        steps, xp.ascontiguousarray(qg)).astype(xp.float32).reshape(q.shape)


def attention_chunk(q, qg, k, v, keys, values, start, scale):
    """Validated contiguous [T,H,D] operands, historical cache plus chunk K/V."""
    rows, heads, dim = q.shape
    end = start+rows
    dots, final = _kernels(q.device.id)
    logits = xp.empty((rows, heads, end), xp.float32)
    output = xp.empty_like(q)
    strides = tuple(np.int64(s//a.itemsize) for a in
                    (q[0], qg[0], k[0], v[0], keys, values) for s in a.strides)
    qs0,qs1,_,_,k0,k1,_,_,ks0,ks1,ks2,_,_,_ = strides
    groups = np.int32(heads//k.shape[1])
    dots((heads,(end+3)//4,rows), (128,),
        (q,k,keys,logits,np.int32(start),groups,np.float32(scale),np.int32(end),
         qs0,qs1,k0,k1,ks0,ks1,ks2))
    final((heads,(dim+31)//32,rows), (128,),
        (q,qg,k,v,keys,values,output,np.int32(start),np.int32(dim),groups,
         np.float32(scale),logits,np.int32(end),*strides))
    return output


def _rotate(attention, value, positions, end):
    c = attention.config
    cos, sin = get_rope_cos_sin(1 << (end-1).bit_length(), c.rotary_dim, c.rope_base, xp.float32)
    half = c.rotary_dim//2
    cos, sin = cos[0,positions,0], sin[0,positions,0]
    if value.ndim == 3:
        cos, sin = cos[:,None,:], sin[:,None,:]
    out = value.copy()
    a, b = value[..., :half], value[...,half:2*half]
    out[..., :half] = a*cos-b*sin
    out[...,half:2*half] = a*sin+b*cos
    return out


def try_qsa_chunk(model, layer, attention, hidden, state):
    c = attention.config
    rows = hidden.shape[0]
    start, end = state.length, state.length+rows
    source = _source_prompt_enabled()
    if source:
        _validate_source_prompt(attention, state)
    if (BACKEND_NAME != 'cupy' or state.qsa_state_storage != 'host'
            or not attention.fast_decode or c.head_dim != 256 or c.n_q_heads > 24
            or end > c.index_topk+c.block_size-1 or rows < 1
            or (not source and os.environ.get('MINI_LLM_QSA_WARP_DOTS','0') != '1')):
        return None
    attention._state(state)
    from .qsa_sparse_prefill_gpu import _stats
    counters = _stats(model, attention)
    if end > state.max_length:
        raise ValueError('QSA cache capacity exceeded')
    from mini_llm.external.qwen4exp_prefill import _project
    from .finite_checks_gpu import all_finite_gpu
    stem = f'blk.{layer}.'
    names = dict(query_gate='attn_q',key='attn_k',value='attn_v',
                 index_key='indexer.k_proj',output='attn_output')
    def project(name, x):
        return _project(model, attention.projections[name][0], stem+names[name]+'.weight', x)
    qg = project('query_gate', hidden).reshape(rows,c.n_q_heads,2*c.head_dim)
    raw_k = project('key', hidden).reshape(rows,c.n_kv_heads,c.head_dim)
    v = project('value', hidden).reshape(rows,c.n_kv_heads,c.head_dim)
    raw = project('index_key', hidden)
    positions = xp.arange(start,end,dtype=xp.int64)
    q = _rotate(attention, attention.norms[0].forward(qg[...,:c.head_dim]), positions, end)
    k = _rotate(attention, attention.norms[1].forward(raw_k), positions, end)
    completed_start, completed_end = start//c.block_size, end//c.block_size
    pooled = None
    if completed_end > completed_start:
        first = completed_start*c.block_size
        old = xp.asarray(state.raw_index[first:start])
        pool_rows = xp.concatenate((old,raw),axis=0)[:(completed_end-completed_start)*c.block_size]
        pool_rows = pool_rows.reshape(-1,c.block_size,c.index_dim)
        pooled = pool_rows[:,0].copy()
        for j in range(1,c.block_size):
            pooled += pool_rows[:,j]
        pooled *= xp.float32(1/c.block_size)
        pooled = attention.norms[3].forward(pooled)
        pooled = _rotate(attention, pooled,
            xp.arange(completed_start,completed_end,dtype=xp.int64)*c.block_size,end)
    counters['qsa_prefill_all_cell_h2d_bytes'] += (
        (start-state.staged_prefix_length)*c.n_kv_heads*c.head_dim*4*2)
    if completed_end > completed_start:
        counters['qsa_prefill_all_cell_h2d_bytes'] += int(old.nbytes)
    hoststate.stage_prefix(state,start)
    state.staged_keys[start:end] = k
    state.staged_values[start:end] = v
    scale = c.attention_scale if c.attention_scale is not None else 1/math.sqrt(c.head_dim)
    if source:
        cache = _source_prompt_cache(state.staged_keys[:end], state.staged_values[:end])
        ids = xp.broadcast_to(xp.arange(end, dtype=xp.int32), (rows, end))
        gated = _source_prompt_attention(q, qg, cache, ids, start)
        counters['qsa_prefill_source_attention_batches'] += 1
        counters['qsa_prefill_source_quantized_cells'] += end
    else:
        gated = attention_chunk(q,qg,k,v,state.staged_keys,state.staged_values,start,scale)
    result = project('output',gated.reshape(rows,-1))
    if not all_finite_gpu(hidden,qg,raw_k,v,raw,q,k,result) or (
            pooled is not None and not all_finite_gpu(pooled)):
        raise ValueError('QSA hidden and projections must be finite')
    # Three bulk transfers replace three per token. No canonical historical
    # state changes before the complete chunk's finite validation succeeds.
    kh,vh,rh = (asnumpy(a).copy() for a in (k,v,raw))
    counters['qsa_prefill_all_cell_d2h_bytes'] += int(k.nbytes+v.nbytes+raw.nbytes)
    if pooled is not None:
        state.pooled[completed_start:completed_end] = pooled
    xp.cuda.get_current_stream().synchronize()
    state.keys[start:end],state.values[start:end],state.raw_index[start:end] = kh,vh,rh
    hoststate.gpu_kv_commit(state, start, k, v)
    state.length = end
    state.staged_prefix_length = end
    counters['qsa_prefill_all_cell_calls'] += 1
    counters['qsa_prefill_all_cell_rows'] += rows
    return result
