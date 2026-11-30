"""Opt-in Strata TC prep/scan, NP=3, split 97,808-byte shared-memory plan.

Pinned source is MIT, copyright 2026 Niko1221 and the Strata contributors;
see ../../references/strata-712fec6b4297/LICENSE. Only the host scratch
allocator is excluded from the NVRTC translation unit. Scratch is per invocation,
not a global source allocator: concurrent streams cannot race over it.
"""
from collections import deque
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from mini_llm.backend import BACKEND_NAME, xp
from . import gated_delta_decode as decode

_SCAN = 'gdn_tc_scan_kernel<false, true, 3, 1>'
_SOURCE_SHA = '38f1d08f6d085d3f5ddbd9ca4dea537a69732b838905ed22dc2ddaf68d764e69'


@lru_cache(maxsize=16)
def _kernels(device, heads):
    source = Path(__file__).with_suffix('.cuh').read_text()
    if hashlib.sha256(source.encode()).hexdigest() != _SOURCE_SHA:
        raise RuntimeError('Pinned Strata gdn_tc.cuh checksum mismatch')
    begin = source.index('GtcScratch gdn_tc_scratch() {')
    end = source.index('// the warp\'s largest', begin)
    source = source[:begin] + source[end:]
    adapter = Path(__file__).with_suffix('.cu').read_text()
    adapter = adapter.replace('SOURCE_HEADS', str(heads)).replace(
        '// SOURCE_TC_DEVICE inserted here by the Python loader.', source)
    names = ('gdn_tc_prep_kernel', _SCAN, 'source_project', 'source_state')
    with xp.cuda.Device(device):
        module = xp.RawModule(code=adapter, options=('--std=c++17',), name_expressions=names)
        kernels = tuple(module.get_function(n) for n in names)
        kernels[1].max_dynamic_shared_size_bytes = 97808
        return kernels


def chunk(mixer, qkv, gate, log_decay, beta, state, *, capture_owned=False):
    """Explicit policy: all lengths use TC (including 1/31); never fall back.

    Supported: single sequence, FP32 contiguous singleton-compatible arrays,
    key/value dimensions 128, arbitrary existing head maps, SM80+ with >=97808
    bytes opt-in shared memory. Convolution and gated RMS retain singleton FP32
    arithmetic. TC sums/products and chunk algebra are not bit-exact FP32.
    """
    from . import gated_delta_prefill as prefill
    if (BACKEND_NAME != 'cupy' or qkv.shape[0] != 1 or qkv.shape[1] < 1 or
            not all(a.flags.c_contiguous for a in (qkv, gate, log_decay, beta)) or
            not decode._eligible(mixer, qkv[:, :1], gate[:, :1], log_decay[:, :1], beta[:, :1], state) or
            mixer.rule.key_dim != 128 or mixer.rule.value_dim != 128):
        raise ValueError('source_tc requires single-sequence contiguous FP32 and Dk=Dv=128')
    stream = xp.cuda.get_current_stream()
    if stream.is_capturing():
        raise RuntimeError('source_tc does not support CUDA graph capture')
    device = qkv.device.id
    props = xp.cuda.runtime.getDeviceProperties(device)
    if props['major'] < 8 or props['sharedMemPerBlockOptin'] < 97808:
        raise RuntimeError('source_tc requires SM80+ and 97808 bytes opt-in shared memory')
    heads, time, channels = mixer.rule.n_value_heads, qkv.shape[1], mixer.channels
    tc = _kernels(device, heads)
    base = prefill._kernels(device)
    # Retire completed owners before reserving the next chunk's large scratch.
    pending = decode._PENDING.setdefault((device, stream.ptr), deque())
    while pending and pending[0][0].done:
        pending.popleft()
    # All compilation/allocation happens before any caller state mutation.
    convolved, readout, output = xp.empty_like(qkv), xp.empty_like(gate), xp.empty_like(gate)
    projected = xp.empty((time, 3*heads*128), dtype=xp.float32)
    memory = xp.empty((128, heads, 128), dtype=xp.float32)
    nb = min(64, (time+31)//32)
    ti = xp.empty((nb, heads, 2, 32, 32), dtype=xp.uint16)
    te = xp.empty((nb, heads), dtype=xp.float32)
    sc = xp.empty((nb, heads, 32, 4), dtype=xp.float32)
    kq = xp.empty((nb, heads, 4, 32, 128), dtype=xp.uint16)
    pi = xp.empty_like(ti)
    conv, rule = mixer.conv, mixer.rule
    bias = conv.weight if conv.bias is None else conv.bias
    event = xp.cuda.Event(disable_timing=True)
    refs = (qkv, gate, log_decay, beta, state.conv.history, state.delta.memory,
            conv.weight, bias, rule._head_indices, mixer.norm.norm.gamma,
            convolved, readout, output, projected, memory, ti, te, sc, kq, pi, tc, base)
    i, f, l = np.int32, np.float32, np.int64
    state_grid = ((memory.size+255)//256,)
    try:
        base[0](((time*channels+127)//128,), (128,),
            (qkv, conv.weight, bias, state.conv.history, convolved,
             i(channels), i(conv.kernel_size), i(time), i(conv.bias is not None)))
        tc[2]((time, heads), (128,), (convolved, rule._head_indices, projected,
            i(channels), i(mixer.q_width), f(mixer.l2_eps), f(rule.query_scale)))
        tc[3](state_grid, (256,), (state.delta.memory, memory, i(0)))
        for t0 in range(0, time, 2048):
            nch = (min(2048, time-t0)+31)//32
            tc[0]((nch, heads), (256,), (projected, log_decay, beta, ti, te, sc, kq, pi,
                l(t0), l(time)), shared_mem=43264)
            tc[1]((heads,), (256,), (memory, projected, ti, te, sc, kq, pi, readout,
                l(t0), i(nch), l(time), np.uint64(0), np.uint64(0), f(0), np.uint64(0), l(0)),
                shared_mem=97808)
        base[3]((time*heads,), (128,), (readout, gate, mixer.norm.norm.gamma, output,
            i(128), f(mixer.norm.norm.eps), i(mixer.norm.gate_activation == 'sigmoid')))
        tc[3](state_grid, (256,), (memory, state.delta.memory, i(1)))
        base[1](((channels+127)//128,), (128,),
            (qkv, state.conv.history, i(channels), i(conv.kernel_size), i(time)))
    finally:
        event.record(stream)
        pending.append((event, refs))
    state.conv.length = int(state.conv.length) + time
    state.delta.length = int(state.delta.length) + time
    return output
