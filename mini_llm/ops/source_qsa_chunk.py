"""Whole-chunk source QSA; explicit opt-in, never a legacy/FP32 fallback.

Precision: source BF16 dense projections -> FP32 norm/analytic partial text
RoPE -> FP16-rounded raw index pooling -> 3xTF32/radix selection -> INT8 KV
attention -> FP16 attention gate -> source dense output projection. This is NOT
FP32-equivalent QSA. Causal prompt/EOS policy belongs to the caller.

Canonical host K/V/raw remain FP32. No persistent native shadow state is kept:
continuations replay source index_append from canonical raw, including partial
blocks. Reset/rollback therefore cannot reuse an incompatible source snapshot.
Only zero-origin scalar text, current converted gamma (not gamma+1), 64 rotary
dimensions/base 1e7, 24/2 heads, D256, index 4x128, block4/topk2048 are supported.
History INCLUDING the chunk is bounded to 16384 cells (64 MiB FP32 K+V).
No RoPE tables or full-capacity history uploads are constructed.
"""
import math
import os

import numpy as np

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.external import qwen4exp_hoststate as hoststate
from . import native_qsa_prefill as native

PRECISION = 'source-bf16-fp16-index-3xtf32-radix-int8-kv-fp16-gate'
MAX_CELLS = 16384
MAX_HISTORY_BYTES = 64 * 1024**2
_NAMES = dict(query_gate='attn_q', key='attn_k', value='attn_v',
              index_query='indexer.q_proj', index_key='indexer.k_proj',
              output='attn_output')


def _validate(attention, state, rows):
    c = attention.config
    scale = c.attention_scale if c.attention_scale is not None else 1/math.sqrt(c.head_dim)
    if (BACKEND_NAME != 'cupy' or state.qsa_state_storage != 'host'
            or not attention.fast_decode
            or (c.n_q_heads, c.n_kv_heads, c.head_dim, c.index_heads,
                c.index_dim, c.block_size, c.index_topk, c.rotary_dim)
            != (24, 2, 256, 4, 128, 4, 2048, 64)
            or c.rope_base != 1e7 or tuple(c.sections) != (11, 11, 10, 0)
            or scale != 1/16):
        raise NotImplementedError('source QSA requires fast CuPy host state and pinned text geometry')
    if xp.cuda.runtime.is_hip or xp.cuda.runtime.getDeviceProperties(
            xp.cuda.runtime.getDevice())['major'] < 8:
        raise NotImplementedError('source QSA requires NVIDIA sm80+')
    attention._state(state)
    end = state.length + rows
    if rows < 1 or end > state.max_length:
        raise ValueError('source QSA requires a nonempty capacity-bounded chunk')
    if end > MAX_CELLS or end * 2 * 2 * 256 * 4 > MAX_HISTORY_BYTES:
        raise NotImplementedError('source QSA history+chunk exceeds 16384 cells/64 MiB FP32 KV')
    return end


def _finite(*arrays):
    from .finite_checks_gpu import all_finite_gpu
    for start in range(0, len(arrays), 8):
        if not all_finite_gpu(*arrays[start:start+8]):
            raise ValueError('source QSA inputs, projections and output must be finite')


def source_chunk_projected(attention, state, qg, k, v, iq, raw, *, project_output):
    """Projected-input test/adapter API; output callback consumes FP32 [T,6144].

    Inputs must be contiguous CuPy FP32, with the exact native qsa_chunk shapes.
    The callback must return FP32 [T,d_model]. No state commits on validation or
    output projection failure. This seam does not assert a dense precision mode;
    source_chunk below enforces ownership of the source dense graph.
    """
    rows = qg.shape[0]
    end = _validate(attention, state, rows)
    start = state.length
    for a, shape, name in ((qg, (rows, 24, 512), 'qg'),
                           (k, (rows, 2, 256), 'K'), (v, (rows, 2, 256), 'V'),
                           (iq, (rows, 4, 128), 'IQ'), (raw, (rows, 128), 'raw')):
        native._array(a, np.float32, name, shape)
    gamma = [n.gamma for n in attention.norms]
    for g, width in zip(gamma, (256, 256, 128, 128)):
        native._array(g, np.float32, 'gamma', (width,))
    _finite(qg, k, v, iq, raw, *gamma)
    if bool(xp.any(xp.abs(raw) > 65504)) or bool(xp.any(xp.abs(v) > 65504*127)):
        raise ValueError('source raw FP16 / V FP16-scale range exceeded')
    cache = native.allocate_cache((end+3)//4)
    indexer = native.allocate_indexer(end)
    if start:
        # Slice BEFORE upload: max_length may be much larger than this request.
        old_k = xp.asarray(state.keys[:start])
        old_v = xp.asarray(state.values[:start])
        old_raw = xp.asarray(state.raw_index[:start])
        _finite(old_k, old_v, old_raw)
        if (bool(xp.any(xp.abs(old_raw) > 65504))
                or bool(xp.any(xp.abs(old_k) > 65504*127))
                or bool(xp.any(xp.abs(old_v) > 65504*127))):
            raise ValueError('source canonical history exceeds FP16 raw/scale range')
        native.kv_append(old_k, old_v, 0, cache)
        native.index_append(old_raw, gamma[3], 0, indexer, epsilon=attention.config.epsilon)
    chunk = native.qsa_chunk(qg, k, v, iq, raw, pos0=start, cache=cache,
                             indexer=indexer, q_gamma=gamma[0], k_gamma=gamma[1],
                             iq_gamma=gamma[2], ik_gamma=gamma[3],
                             epsilon=attention.config.epsilon)
    gated = chunk.gated.astype(xp.float32)
    _finite(chunk.key, gated, indexer.pooled, indexer.dead)
    if bool(xp.any(xp.abs(chunk.key) > 65504*127)):
        raise ValueError('source normalized K exceeds FP16-scale range')
    result = project_output(gated.reshape(rows, 6144))
    native._array(result, np.float32, 'output', (rows, attention.config.d_model))
    _finite(result)
    kh, vh, rh = (asnumpy(a).copy() for a in (chunk.key, v, raw))
    # Prepare before commit to preserve the GPU cache's no-holes contract and
    # detect length rollback. No source-owned cache survives this invocation.
    hoststate.gpu_kv_prepare(state, start)
    hoststate.gpu_kv_commit(state, start, chunk.key, v)
    staged = min(end, state.staged_keys.shape[0])
    old_staged = min(start, staged)
    if old_staged:
        state.staged_keys[:old_staged] = xp.asarray(state.keys[:old_staged])
        state.staged_values[:old_staged] = xp.asarray(state.values[:old_staged])
    if staged > start:
        state.staged_keys[start:staged] = chunk.key[:staged-start]
        state.staged_values[start:staged] = v[:staged-start]
    # Canonical pooled holds completed blocks only; the dead spare is separate.
    state.pooled.fill(0)
    state.pooled[:end//4] = indexer.pooled[:end//4]
    state.dead_index = indexer.dead.copy()
    xp.cuda.get_current_stream().synchronize()
    state.keys[start:end], state.values[start:end], state.raw_index[start:end] = kh, vh, rh
    state.length, state.staged_prefix_length = end, staged
    return result


def source_chunk(model, layer, attention, hidden, state):
    """Six whole-chunk dense products + one native mixer; unsupported raises.

    Requires the parent's source dense owner and BF16 batch mode; in particular
    vector-only callback projections are not silently replayed per token.
    """
    if hidden.ndim != 2:
        raise ValueError('source QSA hidden must be [T,d_model]')
    _validate(attention, state, hidden.shape[0])
    native._array(hidden, np.float32, 'hidden', (hidden.shape[0], attention.config.d_model))
    if (getattr(model, '_source_prefill_dense_workspace', None) is None
            or os.environ.get('MINI_LLM_PREFILL_BF16_BATCH') != '1'):
        raise NotImplementedError('source QSA requires source dense owner and BF16 batch mode')
    # _project_singletons deliberately delegates to _project in this mode.
    from mini_llm.external.qwen4exp_prefill import _project, _project_singletons
    _finite(hidden)
    # Finite validation fences preceding work; release completed recurrent
    # scratch before building QSA's independent projection/attention peak.
    from .gated_delta_decode import retire_completed_scratch
    retire_completed_scratch()

    def project(name, x):
        weight = attention.projections[name][0]
        full_name = f'blk.{layer}.{_NAMES[name]}.weight'
        if callable(weight):
            batch = getattr(weight, 'batch_projection', weight)
            device = getattr(getattr(model, 'weights', None), 'device', {}).get(full_name)
            device = device if device is not None else getattr(batch, 'packed_device_weight', None)
            tensors = getattr(getattr(getattr(model, 'weights', None), 'store', None), 'tensors', {})
            desc = tensors.get(full_name)
            if device is None and (desc is None or desc.quant_type != 'BF16'):
                raise NotImplementedError(f'source dense projection handle required: {full_name}')
        fn = _project_singletons if name == 'index_query' else _project
        return xp.ascontiguousarray(fn(model, weight, full_name, x))

    rows = hidden.shape[0]
    qg = project('query_gate', hidden).reshape(rows, 24, 512)
    k = project('key', hidden).reshape(rows, 2, 256)
    v = project('value', hidden).reshape(rows, 2, 256)
    iq = project('index_query', hidden).reshape(rows, 4, 128)
    raw = project('index_key', hidden)
    return source_chunk_projected(attention, state, qg, k, v, iq, raw,
                                  project_output=lambda x: project('output', x))


# "try" is a dispatch-compatible name, NOT permission to fall back silently.
try_source_chunk = source_chunk
