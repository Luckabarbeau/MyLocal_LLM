"""GPU0 SM120, <=512 MiB live/pool budget, no full model or runtime edits.

CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest -q -s tests/test_native_strata_shared.py
Production dimensions D2560/F640, raw GGUF bytes, separate original-source oracle.
Every discrete byte and every FP32 bit is compared (including signed zero).
"""
import ctypes as C
import json
import shutil
import subprocess

import numpy as np
import pytest
from native_strata_shared_oracle import NATIVE, BASE, FAST, ORDINARY, build_oracle, run

cp = pytest.importorskip('cupy')
D, F, SIZE = 2560, 640, 22016
OFFSETS = dict(xq=(0,2880,'u1'), gate=(3072,F,'f4'), up=(5632,F,'f4'),
               hidden=(8192,F,'f4'), hq=(10752,720,'u1'), raw=(11520,D,'f4'),
               score=(21760,1,'f4'), sigmoid=(21764,1,'f4'))


class Matrix(C.Structure):
    _fields_ = [('data',C.c_void_p),('bytes',C.c_size_t),('type',C.c_int)]


class Weights(C.Structure):
    _fields_ = [('gate',Matrix),('up',Matrix),('down',Matrix),('scalar_bf16',C.c_void_p)]


def ptr(a):
    return C.c_void_p(a.data.ptr)


@pytest.fixture(scope='module')
def libs(tmp_path_factory):
    cp.cuda.Device(0).use()
    assert cp.cuda.Device(0).compute_capability == '120'
    assert not cp.cuda.runtime.is_hip
    cp.get_default_memory_pool().set_limit(size=512*1024**2)
    nvcc = shutil.which('nvcc')
    assert nvcc
    directory = tmp_path_factory.mktemp('strata-shared')
    commands = []
    for fast, flags in [(0,ORDINARY),(1,FAST)]:
        cmd = [nvcc,*BASE,*flags,f'-DML_STRATA_SHARED_FAST={fast}',
               '-c',str(NATIVE/'moe_strata_shared.cu'),'-o',str(directory/f'own{fast}.o')]
        run(cmd)
        commands.append(cmd)
    so = directory/'own.so'
    cmd = [nvcc,'-shared',str(directory/'own0.o'),str(directory/'own1.o'),'-o',str(so)]
    run(cmd)
    commands.append(cmd)
    oracle_so, provenance = build_oracle(directory,nvcc)
    n,o = C.CDLL(str(so)),C.CDLL(str(oracle_so))
    n.ml_strata_shared_launch.argtypes = [C.c_void_p,C.POINTER(Weights),C.c_void_p,
                                         C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p]
    n.ml_strata_shared_launch.restype = C.c_int
    for name,args in [('oracle_quant',[C.c_void_p]*3+[C.c_int]),
                      ('oracle_scalar',[C.c_void_p]*4),
                      ('oracle_mmvq',[C.c_void_p,C.c_int]+[C.c_void_p]*3+[C.c_int]*2),
                      ('oracle_swiglu',[C.c_void_p]*4),('oracle_scale',[C.c_void_p]*3)]:
        f = getattr(o,name)
        f.argtypes,f.restype = args,C.c_int
    provenance.update(native_commands=commands,
        nvcc_version=subprocess.check_output([nvcc,'--version'],text=True),
        device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    print('\n'+json.dumps(provenance,indent=2))
    return n,o


def packed(ty,rows,cols,seed):
    qk,qb = {12:(256,144),13:(256,176),14:(256,210),23:(256,136),20:(32,18),8:(32,34)}[ty]
    rng = np.random.default_rng(seed)
    b = rng.integers(0,256,(rows,cols//qk,qb),dtype=np.uint8)
    for offset in ([208] if ty==14 else [0,2] if ty in (12,13) else [0]):
        b[:,:,offset:offset+2] = rng.uniform(-.003,.003,(rows,cols//qk)).astype('<f2').view('u1').reshape(rows,cols//qk,2)
    return cp.asarray(b)


def fixture(tg=12,td=20,up_type=None):
    arrays = [packed(tg,F,D,411),packed(up_type or tg,F,D,512),packed(td,D,F,613)]
    rng = np.random.default_rng(817)
    scalar = cp.asarray((rng.normal(0,.1,D).astype('f4').view('u4')>>16).astype('u2'))
    w = Weights(*(Matrix(a.data.ptr,a.nbytes,t) for a,t in zip(arrays,[tg,up_type or tg,td])),scalar.data.ptr)
    return arrays+[scalar],w


def buffers():
    storage = cp.full(SIZE+256,0xa5,'u1')
    b = storage[:SIZE]
    v = {name:b[off:off+count*np.dtype(ty).itemsize].view(ty)
         for name,(off,count,ty) in OFFSETS.items()}
    return storage,b,v


def exact(a,b,label):
    aa,bb = cp.asnumpy(a).view('u1'),cp.asnumpy(b).view('u1')
    np.testing.assert_array_equal(aa,bb,err_msg=label)


def invoke(n,s,w,x,b,y,status,capacity=SIZE):
    return n.ml_strata_shared_launch(s.ptr,C.byref(w),ptr(x),ptr(b),capacity,ptr(y),ptr(status))


def reference(o,s,w,x,v,y):
    assert o.oracle_quant(s.ptr,ptr(x),ptr(v['xq']),D)==0
    for key,m in [('gate',w.gate),('up',w.up)]:
        assert o.oracle_mmvq(s.ptr,m.type,m.data,ptr(v['xq']),ptr(v[key]),D,F)==0
    assert o.oracle_swiglu(s.ptr,ptr(v['gate']),ptr(v['up']),ptr(v['hidden']))==0
    assert o.oracle_quant(s.ptr,ptr(v['hidden']),ptr(v['hq']),F)==0
    assert o.oracle_mmvq(s.ptr,w.down.type,w.down.data,ptr(v['hq']),ptr(v['raw']),F,D)==0
    assert o.oracle_scalar(s.ptr,ptr(x),w.scalar_bf16,ptr(v['score']))==0
    cp.copyto(v['sigmoid'],v['score'])
    cp.copyto(y,v['raw'])
    assert o.oracle_scale(s.ptr,ptr(y),ptr(v['sigmoid']))==0


@pytest.mark.parametrize('tg',[12,13,14,23])
@pytest.mark.parametrize('td',[20,8])
def test_all_eight_exact(libs,tg,td):
    n,o = libs
    arrays,w = fixture(tg,td)
    sa,b,v = buffers()
    sr,br,vr = buffers()
    y,yr,status = cp.empty(D,'f4'),cp.empty(D,'f4'),cp.zeros(1,'i4')
    s = cp.cuda.Stream(non_blocking=True)
    peak = sum(a.nbytes for a in arrays)+sa.nbytes+sr.nbytes+y.nbytes+yr.nbytes+status.nbytes+D*4
    assert peak<512*1024**2
    for case in ['random','dynamic','cancellation','zeros','tiny','clamped']:
        host = np.random.default_rng(55).normal(0,.7,D).astype('f4')
        if case=='dynamic': host *= np.exp2(np.arange(D)%21-10).astype('f4')
        elif case=='cancellation': host[1::2] = -host[::2]
        elif case=='zeros': host[:] = np.where(np.arange(D)%2,np.float32(-0.),np.float32(0.))
        elif case=='tiny': host *= np.float32(2.**-126)
        elif case=='clamped': host *= np.float32(2.**24)
        with s:
            x = cp.asarray(host)
            assert invoke(n,s,w,x,b,y,status)==0
            reference(o,s,w,x,vr,yr)
        s.synchronize()
        for name in v:
            exact(v[name],vr[name],f'{tg}/{td}/{case}/{name}')
        exact(y,yr,f'{tg}/{td}/{case}/weighted')
        assert int(status.get()[0])==0
        assert bool(cp.all(sa[SIZE:]==0xa5))
        print(f'{tg}/{td}/{case}: xq,hq byte exact; gate/up/hidden/raw/score/sigmoid/weighted bit exact; live {peak} bytes')
    assert cp.get_default_memory_pool().total_bytes()<=512*1024**2


def test_independent_gate_up_types_and_graph(libs):
    n,o = libs
    arrays,w = fixture(12,8,14)
    sa,b,v = buffers()
    sr,br,vr = buffers()
    x = cp.asarray(np.random.default_rng(19).normal(0,1,D).astype('f4'))
    y,yr,status = cp.empty(D,'f4'),cp.empty(D,'f4'),cp.zeros(1,'i4')
    s = cp.cuda.Stream(non_blocking=True)
    # No allocation/synchronization in C API; repeat captured calls on changing input.
    with s:
        assert invoke(n,s,w,x,b,y,status)==0
    s.synchronize()
    s.begin_capture()
    assert invoke(n,s,w,x,b,y,status)==0
    graph = s.end_capture()
    for factor in [1.,-.5,2.]:
        with s:
            x *= cp.float32(factor)
            graph.launch(s)
            reference(o,s,w,x,vr,yr)
        s.synchronize()
        for name in v: exact(v[name],vr[name],f'graph/{name}')
        exact(y,yr,'graph/weighted')
    assert int(status.get()[0])==0


def test_host_validation(libs):
    n,_ = libs
    arrays,w = fixture()
    sa,b,v = buffers()
    x,y,status = cp.ones(D,'f4'),cp.full(D,-987.,'f4'),cp.zeros(1,'i4')
    s = cp.cuda.Stream(non_blocking=True)
    args = [s.ptr,C.byref(w),ptr(x),ptr(b),SIZE,ptr(y),ptr(status)]
    for index in [0,1,2,3,5,6]:
        bad = args.copy(); bad[index] = None
        assert n.ml_strata_shared_launch(*bad)==1
    for cap in [0,SIZE-1]:
        assert invoke(n,s,w,x,b,y,status,cap)==1
    for index in [2,3,5,6]:
        bad = args.copy(); bad[index] = C.c_void_p(args[index].value+1)
        assert n.ml_strata_shared_launch(*bad)==1
    for index in [5,6]:
        for alias in [ptr(x),ptr(b),C.c_void_p(w.gate.data),C.c_void_p(w.scalar_bf16)]:
            bad = args.copy(); bad[index] = alias
            assert n.ml_strata_shared_launch(*bad)==1
    for field in ['gate','up','down']:
        m = getattr(w,field)
        original_type, original_bytes = m.type,m.bytes
        m.type = -1
        assert invoke(n,s,w,x,b,y,status)==1
        m.type = original_type; m.bytes -= 1
        assert invoke(n,s,w,x,b,y,status)==1
        m.bytes = original_bytes
    assert bool(cp.all(y==-987)) and bool(cp.all(b==0xa5))
    assert int(status.get()[0])==0


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-float('inf')])
@pytest.mark.parametrize('where',['input','scalar','gate'])
def test_sticky_nonfinite(libs,bad,where):
    n,_ = libs
    arrays,w = fixture()
    sa,b,v = buffers()
    x,y,status = cp.ones(D,'f4'),cp.empty(D,'f4'),cp.full(1,8,'i4')
    if where=='input': x[0]=bad
    elif where=='scalar': arrays[-1][0]=0x7fc0 if np.isnan(bad) else 0xff80 if bad<0 else 0x7f80
    else: arrays[0].reshape(-1)[:2]=cp.asarray(np.array([bad],dtype='f2').view('u1'))
    s = cp.cuda.Stream(non_blocking=True)
    with s: assert invoke(n,s,w,x,b,y,status)==0
    s.synchronize()
    assert int(status.get()[0])==9
