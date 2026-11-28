"""Real CUDA routing parity against the retained serial native oracle.

The shim uses the actual production launcher; no model weights are allocated.
Run with CUDA_VISIBLE_DEVICES=0 and MINI_LLM_BACKEND=cupy. Optional event
benchmark: MINI_LLM_ROUTE_BENCHMARK=1 pytest -s tests/test_native_moe_parallel_route.py.
"""
import ctypes as C
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SHIM = r'''
#include "moe.cu"
extern "C" int parallel_route(cudaStream_t s,const float* x,float scale,float* p,
                              int* ids,float* w,int* status) {
    return ml_moe_route_launch(s,x,scale,p,ids,w,status);
}
extern "C" int serial_route(cudaStream_t s,const float* x,float scale,float* p,
                            int* ids,float* w,int* status) {
    route<<<1,1,0,s>>>(x,scale,p,ids,w,status);
    return cudaGetLastError();
}
'''


@pytest.fixture(scope='module')
def routing(tmp_path_factory):
    from mini_llm.backend import BACKEND_NAME
    if BACKEND_NAME != 'cupy':
        pytest.skip('real CUDA test requires MINI_LLM_BACKEND=cupy')
    cp = pytest.importorskip('cupy')
    nvcc = shutil.which('nvcc')
    if nvcc is None:
        pytest.skip('nvcc required for native routing shim')
    target = tmp_path_factory.mktemp('native_route')
    source, library = target/'route.cu', target/'route.so'
    source.write_text(SHIM)
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    arch = str(props['major']) + str(props['minor'])
    subprocess.run([nvcc, '-shared', '-Xcompiler', '-fPIC', '-O3',
                    '--fmad=false', '--ftz=false', '--prec-div=true',
                    '--prec-sqrt=true', '-arch=sm_' + arch,
                    '-I', str(ROOT/'mini_llm/native_cpp'), str(source),
                    str(ROOT/'mini_llm/native_cpp/qsa_projection.cu'),
                    '-o', str(library)], check=True, capture_output=True,
                   text=True, timeout=180)
    lib = C.CDLL(str(library))
    for name in ('serial_route', 'parallel_route'):
        fn = getattr(lib, name)
        fn.argtypes = [C.c_void_p, C.c_void_p, C.c_float] + [C.c_void_p]*4
        fn.restype = C.c_int
    return cp, lib


def run(cp, fn, logits, scale=.37, sticky=0):
    x = cp.asarray(logits, dtype=cp.float32)
    p = cp.empty(512, cp.float32)
    ids = cp.empty(10, cp.int32)
    w = cp.empty(10, cp.float32)
    status = cp.asarray([sticky], dtype=cp.int32)
    stream = cp.cuda.get_current_stream()
    assert fn(stream.ptr, x.data.ptr, scale, p.data.ptr, ids.data.ptr,
              w.data.ptr, status.data.ptr) == 0
    stream.synchronize()
    return [cp.asnumpy(a) for a in (p, ids, w, status)]


@pytest.mark.parametrize('case', range(44))
@pytest.mark.parametrize('scale', [0., .37, 1., 3.5])
def test_exact_finite_parity(routing, case, scale):
    cp, lib = routing
    rng = np.random.default_rng(case)
    if case == 0:
        x = np.zeros(512, np.float32)
    elif case == 1:
        x = np.arange(512, dtype=np.float32)
    elif case == 2:
        x = np.arange(512, dtype=np.float32)[::-1].copy()
    elif case == 3:
        x = np.full(512, -10000., np.float32)
        x[[0, 31, 32, 255, 256, 511]] = 10000.
    elif case < 12:
        # Boundary ties and equal scores spanning all 16 warps.
        x = rng.integers(-case, case+1, size=512).astype(np.float32)
    else:
        x = (rng.standard_normal(512) * (case-11)).astype(np.float32)
    serial = run(cp, lib.serial_route, x, scale)
    parallel = run(cp, lib.parallel_route, x, scale)
    for a, b in zip(serial, parallel):
        # Compare FP32 bits, including signed zeros, not just tolerances.
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
    expected = np.sort(np.argsort(-x, kind='stable')[:10])
    np.testing.assert_array_equal(parallel[1], expected)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('position', [0, 31, 32, 255, 511])
def test_nonfinite_rejected(routing, value, position):
    cp, lib = routing
    x = np.zeros(512, np.float32)
    x[position] = value
    assert run(cp, lib.parallel_route, x)[3][0] != 0


def test_sticky_status_and_repeated_stream(routing):
    cp, lib = routing
    for i in range(20):
        x = np.random.default_rng(i).standard_normal(512).astype(np.float32)
        assert run(cp, lib.parallel_route, x, sticky=2)[3][0] == 2


@pytest.mark.skipif(os.environ.get('MINI_LLM_ROUTE_BENCHMARK') != '1',
                    reason='opt-in CUDA-event benchmark')
def test_route_event_benchmark(routing):
    cp, lib = routing
    x = cp.asarray(np.random.default_rng(72).standard_normal(512), cp.float32)
    p, ids, w, status = (cp.empty(512, cp.float32), cp.empty(10, cp.int32),
                          cp.empty(10, cp.float32), cp.zeros(1, cp.int32))
    stream = cp.cuda.get_current_stream()
    result = {}
    for name in ('serial_route', 'parallel_route'):
        fn = getattr(lib, name)
        def launch():
            assert fn(stream.ptr, x.data.ptr, .37, p.data.ptr, ids.data.ptr,
                      w.data.ptr, status.data.ptr) == 0
        for _ in range(20):
            launch()
        stream.synchronize()
        samples = []
        for _ in range(7):
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record(stream)
            for _ in range(200):
                launch()
            end.record(stream)
            end.synchronize()
            samples.append(cp.cuda.get_elapsed_time(start, end)*1000/200)
        result[name+'_median_us'] = float(np.median(samples))
    result['device_allocation_bytes'] = sum(a.nbytes for a in (x, p, ids, w, status))
    result['gpu'] = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    print('ROUTE_BENCHMARK ' + json.dumps(result, sort_keys=True))
    assert int(status.get()[0]) == 0
