"""New standalone decode port; GPU use requires explicit post-profile approval.

CPU: CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q THIS_FILE -m 'not gpu'
GPU (only after approval): set MINI_LLM_RUN_QSA_DECODE_KERNEL_GPU=1 and the
RTX 5080 CUDA_VISIBLE_DEVICES UUID below, then run this file with -m gpu -s.
Add MINI_LLM_QSA_DECODE_KERNEL_BENCH=1 to enable bounded CUDA-event timings.
No engine, model or HTTP run. CPU NVRTC compilation never loads a CUDA driver.
"""
import ctypes
import ctypes.util
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from mini_llm.ops import native_qsa_prefill as native
from mini_llm.ops import source_qsa_decode_kernel as port

UUID = 'GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d'


def test_scratch_bound_and_provenance():
    assert port.scratch_floats(1) == 24*258+64
    assert port.scratch_floats(64) == port.scratch_floats(1)
    assert port.scratch_floats(65) == 2*24*258+64
    assert port.scratch_floats(2051)*4 == 817600
    for bad in (0, -1, 2052, 1.5, True):
        with pytest.raises(ValueError):
            port.scratch_floats(bad)
    assert port.SOURCE_PIN != native.PIN
    text = Path(port.__file__).with_suffix('.cu').read_text()
    assert 'Copyright (c) 2026 Niko1221 and the Strata contributors' in text
    assert 'MIT License' in text
    assert port.SOURCE_SHA256['src/kernels/cuda/qsa_decode_attn.cu'] in text


def test_source_arithmetic_regions():
    # Source digests below exclude binding signatures and pool construction only.
    # Independently extracted from the clean external c775 source during the port.
    text = Path(port.__file__).with_suffix('.cu').read_text()
    chunk = text[text.index('    q +='):text.index('extern "C" __global__ void __launch_bounds__(HD)')]
    chunk = chunk.replace('load8_q8(p, false, srow[c], lane * 8, k8);',
                          'load8<1>(p, false, srow[c], lane * 8, k8);')
    merge = text[text.index('    part_acc +=', text.index('decode_merge_kernel')):]
    assert hashlib.sha256(chunk.rstrip().encode()).hexdigest() == CHUNK_DIGEST
    assert hashlib.sha256(merge.rstrip().encode()).hexdigest() == MERGE_DIGEST


# Filled from the upstream body, not from generated device code.
CHUNK_DIGEST = '4c0d8c3ff7168d3e4be5bd6625308a2175796107d5ade49827a6a7c07de2121e'
MERGE_DIGEST = '5af8f315f823c1b796ab5bc1c6b6fd83705b5eb36262e49417f4a27822ebc48a'


@pytest.mark.parametrize('arch', ['compute_80', 'compute_120'])
def test_cpu_nvrtc_compiles_without_driver(arch):
    name = ctypes.util.find_library('nvrtc')
    include = Path('/usr/local/cuda/include')
    if not name or not (include/'cuda_runtime.h').exists():
        pytest.skip('CPU-only NVRTC compile requires local CUDA toolkit')
    lib = ctypes.CDLL(name)
    handle = ctypes.c_void_p()
    source = Path(port.__file__).with_suffix('.cu').read_bytes()
    assert lib.nvrtcCreateProgram(ctypes.byref(handle), source, b'decode.cu', 0, None, None) == 0
    opts = (ctypes.c_char_p*5)(b'--std=c++17', b'--prec-div=true', b'--ftz=false',
                              ('--gpu-architecture='+arch).encode(),
                              ('--include-path='+str(include)).encode())
    try:
        result = lib.nvrtcCompileProgram(handle, len(opts), opts)
        size = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(handle, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(handle, log)
        assert result == 0, log.value.decode()
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(handle))


@pytest.fixture(scope='module')
def gpu():
    if os.environ.get('MINI_LLM_RUN_QSA_DECODE_KERNEL_GPU') != '1':
        pytest.skip('GPU execution deferred until parent approves after HTTP profile')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        pytest.skip('requires explicitly selected RTX 5080 UUID')
    cp = pytest.importorskip('cupy')
    if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceCount() != 1:
        pytest.skip('requires one visible CUDA GPU')
    cp.cuda.Device(0).use()
    yield cp
    cp.cuda.get_current_stream().synchronize()


def make_case(cp, n, membership='random', permutation=False, seed=835):
    rng = np.random.default_rng(seed)
    # Include future rows in the initialized cache: selection, not pool length,
    # determines causality. Different KV heads have different data/scales.
    physical = (n+11)//4
    table = rng.permutation(physical).astype(np.int32) if permutation else np.arange(physical, dtype=np.int32)
    cache = native.allocate_cache(physical, page_table=cp.asarray(table))
    for name in ('k', 'v'):
        getattr(cache, name).set(rng.integers(-127, 128, cache.k.shape, dtype=np.int8))
    for name in ('k_scale', 'v_scale'):
        getattr(cache, name).set(rng.uniform(.001, .025, cache.k_scale.shape).astype(np.float16))
    width = min(n, 2051)
    if membership == 'random':
        ids = np.sort(rng.choice(n, width, replace=False)).astype(np.int32)
    elif membership == 'prefix':
        ids = np.arange(width, dtype=np.int32)
    else:
        ids = np.arange(n-width, n, dtype=np.int32)
    q = cp.asarray(rng.normal(0, .3, (24, 256)).astype(np.float32))
    return q, cache, cp.asarray(ids), cp.asarray(native.make_steps(n-1, 1)[0])


def oracle(cp, q, cache, ids):
    selected = cp.asnumpy(ids)
    page = cp.asnumpy(cache.page_table)[selected//4]
    arrays = []
    for name in ('k', 'v'):
        codes = cp.asnumpy(getattr(cache, name))[page, :, selected % 4].astype(np.float64)
        scales = cp.asnumpy(getattr(cache, name+'_scale'))[page, :, selected % 4].astype(np.float64)
        arrays.append((codes.reshape(-1, 2, 4, 64)*scales[..., None]).reshape(-1, 2, 256))
    kh, vh = arrays
    qh = cp.asnumpy(q).astype(np.float64)
    out = np.empty((24, 256), np.float64)
    for h in range(24):
        logits = kh[:, h//12] @ qh[h]/16
        p = np.exp(logits-logits.max())
        out[h] = (p/p.sum()) @ vh[:, h//12]
    return out


def assert_error(actual, reference, *, atol=3e-5, rtol=3e-4, label='attention'):
    error = np.abs(actual-reference)
    bound = atol+rtol*np.abs(reference)
    index = np.unravel_index(np.argmax(error/bound), error.shape)
    relative = error[index]/max(abs(reference[index]), np.finfo(np.float64).tiny)
    report = (f'{label}: index={index}, actual={actual[index]:.12g}, '
              f'oracle={reference[index]:.12g}, abs_error={error[index]:.12g}, '
              f'rel_error={relative:.12g}, max_abs={error.max():.12g}, '
              f'max_error/tolerance={np.max(error/bound):.12g}, '
              f'atol={atol}, rtol={rtol}, dtype={actual.dtype}, oracle=float64, '
              'finite_difference_step=n/a')
    print(report)
    assert np.isfinite(actual).all(), report
    assert np.all(error <= bound), report


@pytest.mark.gpu
@pytest.mark.parametrize('n', [1, 63, 64, 65, 2051, 4096, 8192, 16384])
@pytest.mark.parametrize('membership,permutation', [('random', False), ('prefix', True), ('tail', True)])
def test_histories_memberships_and_physical_pages(gpu, n, membership, permutation):
    cp = gpu
    q, cache, ids, step = make_case(cp, n, membership, permutation)
    expected = oracle(cp, q, cache, ids)
    scratch = cp.full(port.scratch_floats(ids.size)+16, np.nan, cp.float32)
    out = cp.empty_like(q)
    selected_before = ids.copy()
    assert port.decode_attn(q, cache, ids, step, scratch=scratch[:-16], out=out, check=True) is out
    assert_error(cp.asnumpy(out), expected)
    assert bool(cp.all(cp.isnan(scratch[-16:])))
    assert bool(cp.all(ids == selected_before))
    # FP32 gate remains the existing caller operation, including extreme logits.
    from mini_llm.external.qwen4exp_hyperconnection import _sigmoid
    gh = np.linspace(-100, 100, q.size, dtype=np.float32).reshape(q.shape)
    e = np.exp(-np.abs(gh.astype(np.float64)))
    gate = np.where(gh >= 0, 1/(1+e), e/(1+e))
    gated = out*_sigmoid(cp.asarray(gh))
    assert gated.dtype == cp.float32
    assert_error(cp.asnumpy(gated), expected*gate, label='FP32 caller gate')
    # Prefill is a comparison, NOT a bitwise authority for this reduction graph.
    prompt = native.prompt_attn_batch(q[None], cache, ids[None], step[None])
    assert_error(cp.asnumpy(prompt[0]), expected, label='prompt nq1')


@pytest.mark.gpu
@pytest.mark.parametrize('mode', ['zero', 'large_logits', 'max_scale', 'subnormal_scale'])
def test_finite_extremes(gpu, mode):
    cp = gpu
    q, cache, ids, step = make_case(cp, 2051, permutation=True)
    if mode == 'zero':
        q.fill(0)
        cache.k_scale.fill(0)
        cache.v_scale.fill(0)
    elif mode == 'large_logits':
        q *= 1000  # stable exp and chunk merge: exp(raw logit) would overflow
    elif mode == 'max_scale':
        cache.v_scale.fill(65504)
    else:
        cache.k_scale.fill(np.nextafter(np.float16(0), np.float16(1)))
        cache.v_scale.fill(np.nextafter(np.float16(0), np.float16(1)))
    expected = oracle(cp, q, cache, ids)
    out = port.decode_attn(q, cache, ids, step, check=True)
    # Normalize by represented V magnitude, so tolerance isn't meaningless for
    # FP16-max scales or subnormal values; keep explicit per-case error reports.
    scale = max(float(cp.max(cp.abs(cache.v_scale)).item())*127, 1e-12)
    if mode == 'large_logits':
        # compute_120 PTX contracts the first pair as mul(term1), FMA(term0),
        # then FMA(term2..7). Preserve the source graph, not a float64 dot.
        cells = cp.asnumpy(ids)
        pages = cp.asnumpy(cache.page_table)[cells//4]
        stored = []
        for name in ('k', 'v'):
            codes = cp.asnumpy(getattr(cache, name))[pages, :, cells % 4].astype(np.float32)
            scales = cp.asnumpy(getattr(cache, name+'_scale'))[pages, :, cells % 4].astype(np.float32)
            stored.append((codes.reshape(-1, 2, 4, 64)*scales[..., None]).reshape(-1, 2, 256))
        kh, vh = stored
        qh = cp.asnumpy(q)
        graph_reference = np.empty_like(expected)
        max_logit_error = 0.0
        for h in range(24):
            kl, qr = kh[:, h//12].reshape(-1, 32, 8), qh[h].reshape(32, 8)
            lane = kl[:, :, 1]*qr[:, 1]
            for j in (0, 2, 3, 4, 5, 6, 7):
                lane = (kl[:, :, j].astype(np.float64)*qr[:, j].astype(np.float64)
                        + lane.astype(np.float64)).astype(np.float32)
            for offset in (16, 8, 4, 2, 1):
                lane = lane+lane[:, np.arange(32) ^ offset]
            logits = (lane[:, 0]*np.float32(1/16)).astype(np.float64)
            log64 = kh[:, h//12].astype(np.float64) @ qh[h].astype(np.float64)/16
            max_logit_error = max(max_logit_error, float(np.max(np.abs(logits-log64))))
            p = np.exp(logits-logits.max())
            graph_reference[h] = (p/p.sum()) @ vh[:, h//12].astype(np.float64)
        # With |V/scale| <= 1, softmax's L_inf->L1 Jacobian norm is <= 2:
        # normalized output perturbation <= 2*max_logit_error. The ordinary
        # tolerance covers subsequent FP32 exp/merge/value rounding separately.
        assert_error(cp.asnumpy(out)/scale, expected/scale,
                     atol=3e-5+2*max_logit_error, rtol=3e-4,
                     label=mode+' normalized, conditioning bound')
        assert_error(cp.asnumpy(out)/scale, graph_reference/scale,
                     atol=1e-6, rtol=1e-5, label=mode+' normalized, PTX FP32 graph')
    else:
        assert_error(cp.asnumpy(out)/scale, expected/scale, atol=3e-5, rtol=3e-4, label=mode+' normalized')


@pytest.mark.gpu
@pytest.mark.parametrize('bad', ['negative', 'future', 'duplicate', 'descending', 'unmapped', 'physical_oob',
                                  'step', 'nan_q', 'inf_scale', 'negative_scale'])
def test_invalid_inputs_diagnostic_only(gpu, bad, monkeypatch):
    cp = gpu
    q, cache, ids, step = make_case(cp, 65)
    if bad == 'negative': ids[0] = -1
    elif bad == 'future': ids[-1] = 65
    elif bad == 'duplicate': ids[1] = ids[0]
    elif bad == 'descending': ids[:2] = cp.asarray([1, 0], cp.int32)
    elif bad == 'unmapped': cache.page_table[0] = -1
    elif bad == 'physical_oob': cache.page_table[0] = cache.k.shape[0]
    elif bad == 'step': step[3] = 66
    elif bad == 'nan_q': q[0, 0] = cp.nan
    elif bad == 'inf_scale': cache.k_scale.fill(cp.inf)
    else: cache.v_scale.fill(-1)
    def forbidden():
        pytest.fail('invalid inputs reached kernel compilation/launch')
    monkeypatch.setattr(port, '_module', forbidden)
    with pytest.raises(ValueError, match='invalid causal'):
        port.decode_attn(q, cache, ids, step, check=True)


@pytest.mark.gpu
def test_native_append_reuse_stream_capture_and_storage_bounds(gpu):
    cp = gpu
    q, cache, ids, step = make_case(cp, 65, permutation=True)
    keys = cp.arange(65*2*256, dtype=cp.float32).reshape(65, 2, 256)/10000
    native.kv_append(keys, -keys, 0, cache)
    expected = oracle(cp, q, cache, ids)
    scratch = cp.empty(port.scratch_floats(ids.size), cp.float32)
    out = cp.empty_like(q)
    port.decode_attn(q, cache, ids, step, scratch=scratch, out=out, check=True)
    assert_error(cp.asnumpy(out), expected)
    with pytest.raises(ValueError, match='at least'):
        port.decode_attn(q, cache, ids, step, scratch=scratch[:-1], out=out)
    with pytest.raises(ValueError, match='overlap'):
        port.decode_attn(q, cache, ids, step, scratch=scratch, out=q)
    # Warm compile first, then capture with caller-owned buffers and no checks.
    stream = cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    with stream:
        stream.begin_capture()
        port.decode_attn(q, cache, ids, step, scratch=scratch, out=out)
        graph = stream.end_capture()
        graph.launch(stream)
    stream.synchronize()
    assert_error(cp.asnumpy(out), expected)


@pytest.mark.gpu
def test_optional_cuda_event_microbenchmark(gpu):
    if os.environ.get('MINI_LLM_QSA_DECODE_KERNEL_BENCH') != '1':
        pytest.skip('optional timing must be explicitly enabled')
    cp = gpu
    for n in (1, 128, 2051, 4096, 8192, 16384):
        q, cache, ids, step = make_case(cp, n, permutation=True)
        out = cp.empty_like(q)
        scratch = cp.empty(port.scratch_floats(ids.size), cp.float32)
        candidates = {
            'splitK_v3': lambda: port.decode_attn(q, cache, ids, step, scratch=scratch, out=out),
            'prompt_nq1': lambda: native.prompt_attn_batch(q[None], cache, ids[None], step[None], out=out[None]),
        }
        for run in candidates.values():
            for _ in range(10): run()
        times = {name: [] for name in candidates}
        for round_index in range(5):
            order = list(candidates) if round_index % 2 == 0 else list(reversed(candidates))
            for name in order:
                run = candidates[name]
                start, stop = cp.cuda.Event(), cp.cuda.Event()
                start.record()
                for _ in range(100): run()
                stop.record()
                stop.synchronize()
                times[name].append(cp.cuda.get_elapsed_time(start, stop)*1000/100)
        result = dict(n=n, selected=int(ids.size), scratch_bytes=int(scratch.nbytes),
                      warmup_calls_per_variant=10, paired_rounds=5, calls_per_sample=100,
                      order='alternating splitK-first/prompt-first',
                      samples_us=times,
                      median_us={name: float(np.median(values)) for name, values in times.items()},
                      note='CUDA events include Python launch gaps; no model-speed claim')
        print('BENCHMARK_JSON '+json.dumps(result, sort_keys=True))
