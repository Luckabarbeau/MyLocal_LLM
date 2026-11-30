"""Source decode attention, wired via MINI_LLM_QSA_DECODE_KERNEL=splitk.

Distinct authority: Niko1221/Strata c77572806996349b49995e4f98d41b5294d36a21,
MIT (full notice in sibling .cu). The local checkout was clean. The requested
712fec6b4297c9cfd32ab43daaa2979a9aa01edf has no qsa_decode_attn.cu git object.
Source files and full-file SHA256s are recorded below. No engine/library link,
runtime source checkout, gather, pool conversion, or selection recomputation.

Ported variant: attn_chunk_q8_v3_kernel (upstream STRATA_ATTN_V3=1 on any
CUDA card), plus original attn_merge_kernel. Not a claim of upstream's default
RTX 5080 dispatch: v3 defaults on only for selected Turing configurations.
Helpers: source lines 32:40, 55:63, 94:161; chunks 384:489; merge 729:752.
Binding changes only: fixed 24/2/D256, flattened pool struct; load8<1> resolved
to load8_q8. Source per-lane FP32 score sums, reduce-scatter butterfly, __expf,
FP32 per-chunk value FMAs and sequential log-sum-exp merge are retained.
Caller src/core/layer.cpp:1268:1280 resolves selection residency before calling
qsa_decode_attn_step; source scratch sizing and dispatch are at 1215:1260.

Contract:
* q FP32 [24,256] is already normed/rotated. Returns FP32 [24,256]; caller's
  existing FP32 sigmoid gate stays unchanged (no FP16 gate/output conversion).
* Reuses native_qsa_prefill.Q8Cache: INT8 [physical_pages,2,4,256], FP16
  scales [physical_pages,2,4,4], logical->physical int32 page table. No packing.
* ids int32 [cap], 1 <= cap <= 2051; step int32 [4] is the existing source
  [pos,pos+1,(pos+1)//4,min(pos+1,2051)] metadata. Only width IDs are read.
  Active IDs must be distinct, ascending, causal and resident, with initialized
  K/V. Selection is authoritative: this kernel adds no causal mask or tail.
* check=False trusts values, IDs and residency, performs no D2H/sync; invalid
  IDs are UNSAFE. check=True is a synchronous diagnostic, not a capture path.
  It checks finite Q, codes' scales and output as well as selection metadata.
* Caller owns scratch/output and stream lifetime, serialization and cross-stream
  dependencies. Preallocate scratch_floats(cap) float32 values per concurrent
  invocation. Input/output/scratch must not overlap. No global mutable workspace.
* Finite inputs must also have representable FP32 dot products and accumulators;
  finite FLT_MAX-scale Q is not a promise against intermediate FP32 overflow.

Bound: ceil(2051/64)=33 chunks, 66 chunk CTAs, 24 merge CTAs; 204400 scratch
floats = 817600 bytes (including upstream's 64-float padding), independent of
history length. Scratch is additional to, not hidden inside, Q8 cache admission.
No allocation on the hot path when scratch/out are supplied; no GPU work at import.

This is not bitwise-equivalent to prompt_attn_batch(nq=1), which decomposes Q
for INT8 MMA and has a different reduction graph. Tests use stored Q8/FP16
values with float64 softmax as oracle, atol=3e-5, rtol=3e-4 for normal inputs;
near-zero components need absolute tolerance. RTX 5080 validation passed all 40
GPU tests: normal attention max absolute error 6.72e-7. Extreme logits use a
conditioning bound and a PTX-verified FP32-graph check (max normalized error
1.22e-7); other stress errors are normalized by value scale. Paired CUDA-event
4/8/16K histories with 2051 selected cells measured about 5x versus prompt nq1,
not model throughput. See benchmarks/source_qsa_decode_kernel_v1.json for the
exact tested file hashes, errors, tolerances and samples (predates this wiring).
"""
from pathlib import Path

import numpy as np

from . import native_qsa_prefill as native

SOURCE_PIN = 'c77572806996349b49995e4f98d41b5294d36a21'
SOURCE_SHA256 = {
    'src/kernels/cuda/qsa_decode_attn.cu': '502f749b175643f4230e1d10f3aba6c9ee6bb69225ee5a2cb7611ad775bf0a2a',
    'include/strata/kernels/qsa_decode_attn.hpp': 'd15f962e0e40c98772e108e551fbc1233b6ec9b0d79d98709182126d3778a52a',
    'src/core/layer.cpp': '86ce7cd55355f140efe8604a21dbb09505923f9432cd74c0418cff9799295f49',
    'LICENSE': '949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0',
}
_MODULES = {}


def scratch_floats(cap=2051):
    """Same size/layout as source qsa_decode_attn_scratch_floats."""
    if type(cap) is not int or not 1 <= cap <= 2051:
        raise ValueError('cap must be an integer in [1,2051]')
    return ((cap + 63)//64)*24*258 + 64


def _module():
    cp = native._cp()
    dev = cp.cuda.runtime.getDevice()
    if dev not in _MODULES:
        if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceProperties(dev)['major'] < 8:
            raise RuntimeError('source decode kernel requires NVIDIA sm80+ CUDA')
        # Match existing native port: bypass RawModule's implicit -ftz=true.
        from cupy.cuda import compiler, function
        from cupy._core.core import assemble_cupy_compiler_options
        cubin, _ = compiler.compile_using_nvrtc(
            Path(__file__).with_suffix('.cu').read_text(),
            options=assemble_cupy_compiler_options(
                ('--std=c++17', '--prec-div=true', '--ftz=false')),
            arch=cp.cuda.Device(dev).compute_capability, cache_in_memory=True)
        mod = function.Module()
        mod.load(cubin)
        _MODULES[dev] = mod
    return _MODULES[dev]


def _check_inputs(q, cache, ids, step):
    """Diagnostic only. Clamp before table access, never launch on invalid IDs."""
    cp = native._cp()
    pos, nkv, nbid, width = (step[i] for i in range(4))
    active = cp.arange(ids.size) < width
    safe = cp.clip(ids, 0, cache.page_table.size*4-1)
    pages = cache.page_table[safe//4]
    bad = ((pos < 0) | (nkv != pos+1) | (nbid != nkv//4)
           | (width != cp.minimum(nkv, 2051)) | (width < 1)
           | (width > ids.size) | (nkv > cache.page_table.size*4))
    bad |= cp.any(active & ((ids < 0) | (ids > pos)
                           | (pages < 0) | (pages >= cache.k.shape[0])))
    bad |= cp.any(active[1:] & (ids[1:] <= ids[:-1]))
    bad |= ~cp.all(cp.isfinite(q))
    # Scan selected scales only; unused/uninitialized pages are not an error.
    rows = cp.clip(pages, 0, cache.k.shape[0]-1)
    for scales in (cache.k_scale, cache.v_scale):
        selected = scales[rows, :, safe % 4, :]
        bad |= cp.any(active[:, None, None] & (~cp.isfinite(selected) | (selected < 0)))
    if bool(bad.item()):
        raise ValueError('invalid causal selection, step metadata, residency, or nonfinite Q/scales')


def decode_attn(q, cache, ids, step, *, scratch=None, out=None, stream=None, check=False):
    """Two native launches, no gather; see module contract before check=False use."""
    cp = native._cp()
    native._cache(cache)
    if cache.page_size != 4:
        raise ValueError('source decode kernel requires physical page_size=4')
    native._array(q, np.float32, 'q', (24, 256))
    native._array(ids, np.int32, 'ids')
    if ids.ndim != 1:
        raise ValueError('ids must be a vector')
    count = scratch_floats(ids.size)
    native._array(step, np.int32, 'step', (4,))
    st = cp.cuda.get_current_stream() if stream is None else stream
    with st:
        if check:
            _check_inputs(q, cache, ids, step)
        if scratch is None:
            scratch = cp.empty(count, cp.float32)
        native._array(scratch, np.float32, 'scratch')
        if scratch.ndim != 1 or scratch.size < count:
            raise ValueError(f'scratch must be a vector with at least {count} floats')
        if out is None:
            out = cp.empty_like(q)
        native._array(out, np.float32, 'out', (24, 256))
        # Metadata-only overlap checks: no device sync, even during capture.
        def overlaps(a, b):
            return a.data.ptr < b.data.ptr+b.nbytes and b.data.ptr < a.data.ptr+a.nbytes
        inputs = (q, ids, step, cache.k, cache.v, cache.k_scale, cache.v_scale, cache.page_table)
        if overlaps(scratch, out) or any(overlaps(w, a) for w in (scratch, out) for a in inputs):
            raise ValueError('output/scratch must not overlap inputs or each other')
        chunks = (ids.size+63)//64
        m_offset = chunks*24*256
        l_offset = m_offset+chunks*24
        pm, pl = scratch[m_offset:l_offset], scratch[l_offset:l_offset+chunks*24]
        mod = _module()
        mod.get_function('decode_chunk_q8_kernel')((chunks, 2), (256,),
            (cache.k, cache.v, cache.k_scale, cache.v_scale, cache.page_table,
             q, ids, step, np.int32(2), np.int32(4), np.float32(1/16),
             scratch, pm, pl, np.int32(chunks), np.int32(0), np.int64(0)), stream=st)
        mod.get_function('decode_merge_kernel')((24,), (256,),
            (scratch, pm, pl, np.int32(chunks), out, np.int64(0)), stream=st)
        if check and not bool(cp.all(cp.isfinite(out)).item()):
            raise ValueError('source decode attention produced nonfinite FP32 output')
    return out
