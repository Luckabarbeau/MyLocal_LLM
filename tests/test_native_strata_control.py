"""GPU 0, SM120 exact-bit controls against separately compiled original sources.

CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest -q -s tests/test_native_strata_control.py
No full model, CPU arithmetic oracle, runtime integration, or CMake changes.
"""
import ctypes as C
import json
import shutil
import subprocess

import numpy as np
import pytest

from native_strata_control_oracle import NATIVE, FLAGS, build_oracle

cp = pytest.importorskip('cupy')
D = 2560


def ptr(a):
    return C.c_void_p(a.data.ptr)


@pytest.fixture(scope='module')
def libs(tmp_path_factory):
    cp.cuda.Device(0).use()
    assert not cp.cuda.runtime.is_hip
    assert cp.cuda.Device(0).compute_capability == '120'
    nvcc = shutil.which('nvcc')
    assert nvcc, 'nvcc required'
    directory = tmp_path_factory.mktemp('strata-control')
    so = directory / 'native_control.so'
    command = [nvcc, *FLAGS, str(NATIVE/'moe_strata_control.cu'), '-o', str(so)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    oracle_so, provenance = build_oracle(directory, nvcc)
    native, oracle = C.CDLL(str(so)), C.CDLL(str(oracle_so))
    for name, nargs in [('ml_strata_router_projection_launch',5),
                        ('ml_strata_router_top10_launch',5),
                        ('ml_strata_moe_combine_launch',6)]:
        f = getattr(native,name)
        f.argtypes, f.restype = [C.c_void_p]*nargs, C.c_int
    for name, nargs in [('oracle_route',4),('oracle_combine',5),('oracle_projection',4)]:
        f = getattr(oracle,name)
        f.argtypes = [C.c_void_p]*nargs + ([C.c_int] if name == 'oracle_projection' else [])
        f.restype = C.c_int
    provenance.update(native_compile_command=command,
        nvcc_version=subprocess.check_output([nvcc,'--version'],text=True),
        device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    print('\n' + json.dumps(provenance,indent=2))
    return native, oracle


@pytest.fixture
def stream():
    with cp.cuda.Stream(non_blocking=True) as s:
        yield s
        s.synchronize()


def exact(a,b,label):
    # uint comparison also checks signed zeros; numerical allclose is insufficient.
    aa, bb = cp.asnumpy(a).view(np.uint32), cp.asnumpy(b).view(np.uint32)
    bad = np.flatnonzero(aa.ravel() != bb.ravel())
    assert not bad.size, (label, 'bit mismatches',bad.size,
        'first',int(bad[0]),hex(int(aa.ravel()[bad[0]])),hex(int(bb.ravel()[bad[0]])))
    print(f'{label}: {aa.size} exact values, 0 bit mismatches, max abs error 0')


def random_f32(shape,seed,scale=1):
    return cp.asarray((np.random.default_rng(seed).standard_normal(shape)*scale).astype(np.float32))


@pytest.mark.parametrize('case', ['random','dynamic','zeros','cancellation','tiny'])
def test_projection(libs,stream,case):
    n,o = libs
    x = random_f32(D,42)
    w = random_f32((512,D),77).view(cp.uint32)
    # BF16 storage is fixture data, not an arithmetic reference.
    w = (w >> 16).astype(cp.uint16)
    if case == 'dynamic':
        x *= cp.exp2((cp.arange(D)%41-20).astype(cp.float32))
    elif case == 'zeros':
        x = cp.where(cp.arange(D)%2,cp.float32(-0.),cp.float32(0.))
    elif case == 'cancellation':
        x[1::2] = -x[::2]
        w[:,1::2] = w[:,::2]
    elif case == 'tiny':
        x *= cp.float32(2.**-126)
    out, ref = cp.empty(512,cp.float32), cp.empty(512,cp.float32)
    status = cp.zeros(1,cp.int32)
    assert n.ml_strata_router_projection_launch(stream.ptr,ptr(x),ptr(w),ptr(out),ptr(status)) == 0
    for fast in (0,1):
        assert o.oracle_projection(stream.ptr,ptr(x),ptr(w),ptr(ref),fast) == 0
        exact(out,ref,f'projection/{case}/original-fast{fast}')
    assert int(status.get()[0]) == 0
    if case == 'random':
        bits = x.view(cp.uint32)
        rounded = ((bits + ((bits >> 16)&1) + 0x7fff)&0xffff0000).view(cp.float32)
        assert o.oracle_projection(stream.ptr,ptr(rounded),ptr(w),ptr(ref),0) == 0
        assert bool(cp.any(out.view(cp.uint32) != ref.view(cp.uint32)))


def route_fixture(case):
    x = random_f32(512,981)
    if case == 'ties':
        x.fill(0)
    elif case == 'signedzero':
        x = cp.where(cp.arange(512)%2,cp.float32(-0.),cp.float32(0.))
    elif case == 'same_lane':
        x.fill(-30)
        x[7::32] = cp.arange(16,dtype=cp.float32)
    elif case == 'rounding':
        # Distinct logits whose exponentials/probabilities round to the same FP32.
        x.fill(-20)
        x[:16] = cp.arange(16,dtype=cp.float32)*cp.float32(2.**-30)
    elif case == 'underflow':
        x *= cp.float32(200)
    elif case == 'boundary':
        x.fill(-10)
        x[cp.asarray([511,450,389,328,267,206,145,84,23,500,499])] = cp.float32(1)
    return x


@pytest.mark.parametrize('case',['random','ties','signedzero','same_lane','rounding','underflow','boundary'])
def test_route(libs,stream,case):
    n,o = libs
    x = route_fixture(case)
    ids, ri = cp.empty(10,cp.int32),cp.empty(10,cp.int32)
    w, rw = cp.empty(10,cp.float32),cp.empty(10,cp.float32)
    status = cp.zeros(1,cp.int32)
    assert n.ml_strata_router_top10_launch(stream.ptr,ptr(x),ptr(ids),ptr(w),ptr(status)) == 0
    assert o.oracle_route(stream.ptr,ptr(x),ptr(ri),ptr(rw)) == 0
    exact(ids,ri,f'route/{case}/ids')
    exact(w,rw,f'route/{case}/weights')
    assert int(status.get()[0]) == 0
    if case in ('ties','signedzero','rounding'):
        assert bool(cp.all(ids == cp.arange(10,dtype=cp.int32)))
    if case == 'same_lane':
        assert bool(cp.all(ids == 7+cp.arange(15,5,-1,dtype=cp.int32)*32))


@pytest.mark.parametrize('case',['random','large','signedzero','rounding'])
def test_combine(libs,stream,case):
    n,o = libs
    p, w, sh = random_f32((10,D),81),random_f32(10,82),random_f32(D,83)
    if case == 'large':
        p *= cp.exp2((cp.arange(D)%161-80).astype(cp.float32))
        sh *= cp.float32(2.**50)
    elif case == 'signedzero':
        p = cp.where(cp.arange(10*D).reshape(10,D)%2,cp.float32(-0.),cp.float32(0.))
        sh = cp.where(cp.arange(D)%3,cp.float32(-0.),cp.float32(0.))
        w[::2] = cp.float32(-0.)
    elif case == 'rounding':
        p[0].fill(2.**24)
        p[1].fill(1)
        p[2].fill(-2.**24)
        w.fill(1)
        w[3:] = cp.float32(2.**-20)
        sh *= cp.float32(2.**-24)
    out, ref = cp.empty(D,cp.float32),cp.empty(D,cp.float32)
    status = cp.zeros(1,cp.int32)
    assert n.ml_strata_moe_combine_launch(stream.ptr,ptr(p),ptr(w),ptr(sh),ptr(out),ptr(status)) == 0
    assert o.oracle_combine(stream.ptr,ptr(p),ptr(w),ptr(sh),ptr(ref)) == 0
    exact(out,ref,f'combine/{case}')
    assert int(status.get()[0]) == 0
    for alias in (p[0],p[9],sh,w):
        before = alias.copy()
        assert n.ml_strata_moe_combine_launch(stream.ptr,ptr(p),ptr(w),ptr(sh),ptr(alias),ptr(status)) == 1
        exact(alias,before,f'combine/{case}/alias-unchanged')


@pytest.mark.parametrize('operation',['projection','route','combine'])
def test_host_validation(libs,stream,operation):
    n,_ = libs
    x,w,y,ids,p,sh,status = (cp.zeros(D,cp.float32),cp.zeros((512,D),cp.uint16),
        cp.zeros(512,cp.float32),cp.zeros(10,cp.int32),cp.zeros((10,D),cp.float32),
        cp.zeros(D,cp.float32),cp.zeros(1,cp.int32))
    weights = cp.zeros(10,cp.float32)
    if operation == 'projection':
        f,args = n.ml_strata_router_projection_launch,[stream.ptr,ptr(x),ptr(w),ptr(y),ptr(status)]
    elif operation == 'route':
        f,args = n.ml_strata_router_top10_launch,[stream.ptr,ptr(y),ptr(ids),ptr(weights),ptr(status)]
    else:
        f,args = n.ml_strata_moe_combine_launch,[stream.ptr,ptr(p),ptr(weights),ptr(sh),ptr(x),ptr(status)]
    for i in range(len(args)):
        invalid = list(args)
        invalid[i] = None
        assert f(*invalid) == 1, (operation,'null',i)
        if i:
            invalid[i] = C.c_void_p(args[i].value+1)
            assert f(*invalid) == 1, (operation,'alignment',i)
    invalid = list(args)
    invalid[-1] = args[1]
    assert f(*invalid) == 1  # status cannot corrupt an input
    invalid = list(args)
    invalid[-2] = args[1]
    assert f(*invalid) == 1  # output cannot alias input
    assert int(status.get()[0]) == 0


@pytest.mark.parametrize('operation,slot', [('projection',0),('projection',1),('route',0),
                                          ('combine',0),('combine',1),('combine',2)])
@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-float('inf')])
def test_finite_sticky(libs,stream,operation,slot,bad):
    n,_ = libs
    status = cp.full(1,8,cp.int32)
    if operation == 'projection':
        inputs = [cp.ones(D,cp.float32),cp.full((512,D),0x3f80,cp.uint16)]
        inputs[slot].flat[0] = (0x7fc0 if np.isnan(bad) else (0xff80 if bad < 0 else 0x7f80)) if slot else bad
        out = cp.empty(512,cp.float32)
        assert n.ml_strata_router_projection_launch(stream.ptr,*map(ptr,inputs),ptr(out),ptr(status)) == 0
    elif operation == 'route':
        x,ids,w = cp.zeros(512,cp.float32),cp.empty(10,cp.int32),cp.empty(10,cp.float32)
        x[0] = bad
        assert n.ml_strata_router_top10_launch(stream.ptr,ptr(x),ptr(ids),ptr(w),ptr(status)) == 0
    else:
        inputs = [cp.ones((10,D),cp.float32),cp.ones(10,cp.float32),cp.ones(D,cp.float32)]
        inputs[slot].flat[0] = bad
        out = cp.empty(D,cp.float32)
        assert n.ml_strata_moe_combine_launch(stream.ptr,*map(ptr,inputs),ptr(out),ptr(status)) == 0
    assert int(status.get()[0]) == 9
    # A subsequent VALID invocation must not clear either sticky bit.
    x,ids,w = cp.zeros(512,cp.float32),cp.empty(10,cp.int32),cp.empty(10,cp.float32)
    assert n.ml_strata_router_top10_launch(stream.ptr,ptr(x),ptr(ids),ptr(w),ptr(status)) == 0
    assert int(status.get()[0]) == 9


def test_nonfinite_result(libs,stream):
    n,_ = libs
    p,w,sh = cp.full((10,D),cp.float32(3e38)),cp.full(10,2,cp.float32),cp.zeros(D,cp.float32)
    out,status = cp.empty(D,cp.float32),cp.zeros(1,cp.int32)
    assert n.ml_strata_moe_combine_launch(stream.ptr,ptr(p),ptr(w),ptr(sh),ptr(out),ptr(status)) == 0
    assert int(status.get()[0]) == 1
    x,bf = cp.full(D,cp.float32(3e38)),cp.full((512,D),0x4000,cp.uint16)
    y = cp.empty(512,cp.float32)
    status.fill(0)
    assert n.ml_strata_router_projection_launch(stream.ptr,ptr(x),ptr(bf),ptr(y),ptr(status)) == 0
    assert int(status.get()[0]) == 1
