"""Opt-in standalone Strata PLE prompt helper; no decode/prefill registration.

Pinned source 712fec6b4297c9cfd32ab43daaa2979a9aa01edf:
src/prefill/prefill.cpp:4066-4104, src/kernels/cuda/native_ple_postops.cu,
src/kernels/cuda/ple.cu:390-411 and include/strata/kernels/ngram.hpp.
The sibling CUDA file contains the copied kernels and full MIT notices.

Numerics: source FP16 packed-key/BF16 resident-key and BF16 value operands,
FP32 source reductions, FP16 convolution taps. This is NOT bitwise scalar
Qwen4ExpPLE.step (FP32 projections/taps). Only default NVIDIA sm80+ arithmetic
is supported, not BF16X2, prompt_f16, HIP, or a silent scalar fallback.

The caller owns workspace, model weights, PLE/store and asynchronous stream.
Selected IQ4_NL rows are uploaded, never the table. Store-backed BF16
projections are cached only in the caller's per-prefill workspace.bf16_packed.
Working activations/row bytes are bounded to 256 tokens per subchunk. Existing
PLE PackedRowReader is used if present; otherwise store.rows reads selected
rows only. embedding_reference remains the independent CPU row oracle.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..external.qwen4exp_ple import PLEState, _integer
from .native_prefill_dense import REVISION, FORMATS, _array, _cp


@lru_cache(maxsize=8)
def _module(device):
    cp = _cp()
    if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceProperties(device)['major'] < 8:
        raise NotImplementedError('source PLE requires NVIDIA sm80+')
    from cupy.cuda import compiler, function
    from cupy._core.core import assemble_cupy_compiler_options
    names = ('rms_rep_rt_kernel', 'gate_kernel', 'broadcast_batch_kernel',
             'conv_residual_batch_kernel', 'history_batch_kernel', 'ple_iq4nl_dequant_kernel')
    opts = assemble_cupy_compiler_options((
        '--std=c++17', '--ftz=false', '--prec-div=true',
        f'--gpu-architecture=sm_{cp.cuda.Device(device).compute_capability}'))
    cubin, mapping = compiler._NVRTCProgram(
        Path(__file__).with_suffix('.cu').read_text(),
        name_expressions=names, method='cubin').compile(opts)
    mod = function.Module()
    mod.load(cubin)
    return mod, mapping


def _kernel(name):
    cp = _cp()
    mod, names = _module(cp.cuda.runtime.getDevice())
    return mod.get_function(names[name])


def chunk_rows(config, tokens, predecessors):
    """CPU vectorized exact uint64 multiply/xor/mod, no mutable request state.

    Tokens must be a host iterable of non-bool int32 IDs. Current EOS does not
    cut context; a missing/EOS predecessor cuts itself and every older token.
    """
    tokens = tuple(_integer(t, 'token', high=2**31-1) for t in tokens)
    if len(predecessors) != 2:
        raise ValueError('two oldest-first predecessors required')
    prev = tuple(_integer(t, 'predecessor', -1, 2**31-1) for t in predecessors)
    seq = np.asarray(prev + tokens, dtype=np.int64)
    t = len(tokens)
    ctx = np.stack((seq[2:], seq[1:1+t], seq[:t]), axis=1)
    cut = np.logical_or.accumulate((ctx[:, 1:] < 0) | (ctx[:, 1:] == config.eos), axis=1)
    ctx[:, 1:] = np.where(cut, config.eos, ctx[:, 1:])
    products = ctx.astype(np.uint64) * np.asarray(config.multipliers, np.uint64)
    bigram = products[:, 0] ^ products[:, 1]
    hashes = np.stack((bigram, bigram ^ products[:, 2]), axis=1).repeat(8, axis=1)
    rows = hashes % np.asarray(config.vocabs, np.uint64) + np.asarray(config.offsets, np.uint64)
    return rows, tuple(int(x) for x in seq[-2:])


def _validate(ple, streams, state):
    if ple._closed or ple.store.closed:
        raise RuntimeError('PLE or GGUF store is closed')
    _array(streams, np.float32, 'streams')
    if streams.ndim != 3 or streams.shape[1:] != (4, 2560):
        raise ValueError('streams must have shape [T,4,2560]')
    if not isinstance(state, PLEState):
        raise TypeError('state must be explicit PLEState')
    _array(state.normalized_history, np.float32, 'normalized_history')
    if state.normalized_history.shape != (9, 4, 2560):
        raise ValueError('normalized_history must have shape [9,4,2560]')
    for name in ('gamma_key', 'gamma_query', 'gamma_conv'):
        a = _array(getattr(ple, name), np.float32, name)
        if a.shape != (4, 2560):
            raise ValueError(f'{name} must have shape [4,2560]')
    _array(ple.conv, np.float32, 'conv')
    if ple.conv.shape != (10240, 4):
        raise ValueError('conv must have shape [10240,4]')


def projected_chunk(ple, streams, key, value, state):
    """Actual projected-input API: FP32 GEMM results [T,10240]/[T,2560].

    Does not advance token predecessors (no tokens supplied). Returned arrays
    own their storage, including for T=0. No input/state array is modified.
    """
    cp = _cp()
    _validate(ple, streams, state)
    t = len(streams)
    for name, a, shape in (('key', key, (t, 10240)), ('value', value, (t, 2560))):
        _array(a, np.float32, name)
        if a.shape != shape:
            raise ValueError(f'{name} must have shape {shape}')
    out = streams.copy()
    history = cp.ascontiguousarray(state.normalized_history.reshape(9, 10240).T)
    if t:
        kn, qn, gated = (cp.empty_like(key) for _ in range(3))
        gate = cp.empty((t, 4), cp.float32)
        def norm(a, gamma, b):
            _kernel('rms_rep_rt_kernel')((t*4,), (1024,),
                (a, gamma, b, np.int32(2560), np.float32(ple.epsilon)))
        norm(key, ple.gamma_key, kn)
        norm(streams, ple.gamma_query, qn)
        _kernel('gate_kernel')((t*4,), (512,),
            (kn, qn, gate, np.float32(1/np.sqrt(2560))))
        blocks = ((t*10240+255)//256,)
        _kernel('broadcast_batch_kernel')(blocks, (256,), (value, gate, gated, np.int32(t)))
        norm(gated, ple.gamma_conv, qn)
        taps = ple.conv.astype(cp.float16).view(cp.uint16)
        _kernel('conv_residual_batch_kernel')(blocks, (256,),
            (history, qn, taps, out, gated, np.int32(t)))
        _kernel('history_batch_kernel')((40,), (256,), (history, qn, np.int32(t)))
    new_history = cp.ascontiguousarray(history.T.reshape(9, 4, 2560))
    return out, PLEState(state.predecessors, new_history)


def _embedding(ple, rows):
    cp = _cp()
    # Row payload staging, never tensor_bytes(table). Deduplicate bounded I/O.
    flat = rows.reshape(-1)
    unique, inverse = np.unique(flat, return_inverse=True)
    raw = np.empty((len(unique), 90), np.uint8)
    if ple._row_reader is not None:
        for start in range(0, len(unique), 16):
            ids = unique[start:start+16]
            raw[start:start+len(ids)] = ple._row_reader.read_batch(ids)
    else:
        for i, row in enumerate(unique):
            raw[i] = np.asarray(ple.store.rows(ple.table_name, int(row), int(row)+1)).view(np.uint8).reshape(90)
    packed = cp.asarray(np.ascontiguousarray(raw[inverse]))
    emb = cp.empty((len(rows), 2560), cp.float32)
    _kernel('ple_iq4nl_dequant_kernel')(((emb.size+255)//256,), (256,),
        (packed, np.int64(emb.size), emb))
    return emb


def ple_chunk(model, layer, ple, tokens, streams, state, workspace):
    """Return new [T,4,2560] streams and immutable caller-owned PLEState.

    Prefer model.weights.device handles for blk.{layer}.ple_key.weight and
    ple_value.weight (data:uint8, shape, quant_type). Absent handles resolve
    BF16 metadata/bytes from model.weights.store, reusing workspace.bf16_packed
    for this prefill call. Value must be BF16, as in the pinned source batch
    branch. Missing/unsupported weights raise; no table or vector fallback.
    workspace is native_prefill_dense.projection_workspace, on this stream.
    Reset is explicit via ple.fresh_state(); EOS never clears conv history.
    """
    cp = _cp()
    _validate(ple, streams, state)
    layer = _integer(layer, 'layer', high=2**31-1)
    rows, previous = chunk_rows(ple.config, tokens, state.predecessors)
    if len(rows) != len(streams):
        raise ValueError('one host token per stream row required')
    workspace._check()
    handles = []
    for part, shape in (('key', (10240, 2560)), ('value', (2560, 2560))):
        name = f'blk.{layer}.ple_{part}.weight'
        w = getattr(model.weights, 'device', {}).get(name)
        if w is not None:
            raw, kind, actual_shape = w.data, w.quant_type, w.shape
        else:
            store = getattr(model.weights, 'store', None)
            if store is None or getattr(store, 'closed', False):
                raise KeyError(f'{name}: no device handle or open weight store')
            desc = store.tensors[name]
            kind, actual_shape = desc.quant_type, desc.shape
            if tuple(actual_shape) != shape:
                raise ValueError(f'{name} must have shape {shape}')
            if kind != 'BF16':
                raise NotImplementedError(f'{name}: store-backed source PLE requires BF16')
            if not hasattr(workspace, 'bf16_packed'):
                workspace.bf16_packed = {}
            if name not in workspace.bf16_packed:
                host_raw = np.asarray(store.tensor_bytes(name))
                if host_raw.dtype != np.uint8 or host_raw.nbytes != 2*shape[0]*shape[1]:
                    raise ValueError(f'{name}: invalid BF16 raw byte payload')
                workspace.bf16_packed[name] = cp.asarray(np.ascontiguousarray(host_raw).reshape(-1))
            raw = workspace.bf16_packed[name]
        if tuple(actual_shape) != shape:
            raise ValueError(f'{name} must have shape {shape}')
        if (part == 'value' and kind != 'BF16') or kind not in (*FORMATS, 'BF16'):
            raise NotImplementedError(f'unsupported source PLE {part} type {kind}')
        _array(raw, np.uint8, name)
        if kind == 'BF16' and raw.nbytes != 2*shape[0]*shape[1]:
            raise ValueError(f'{name}: invalid BF16 raw byte payload')
        handles.append((raw, kind))
    limit = min(256, workspace.image.size//2560)
    if limit < 1:
        raise ValueError('projection workspace must hold at least 2560 activation elements')
    output = cp.empty_like(streams)
    current = state
    for start in range(0, len(rows), limit):
        stop = min(start+limit, len(rows))
        emb = _embedding(ple, rows[start:stop])
        key = cp.empty((stop-start, 10240), cp.float32)
        value = cp.empty((stop-start, 2560), cp.float32)
        for (raw, kind), dest in zip(handles, (key, value)):
            workspace.project_into(emb, raw, kind, dest)
        result, current = projected_chunk(ple, streams[start:stop], key, value, current)
        output[start:stop] = result
    return output, PLEState(previous, current.normalized_history.copy())
