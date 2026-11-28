"""Bit-exact production-shape native primitive vs original pinned grouped CUDA.

Run: CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest -q
     tests/test_native_moe_strata_gpu.py
No model, GGML build, external checkout, or network required. nvcc-built shim
and original-source oracle are separate shared libraries. Report is opt-in.
"""
import ctypes as C
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from native_strata_expert_oracle import NATIVE, FLAGS, build_oracle

cp = pytest.importorskip('cupy')
D, F = 2560, 640
TRIPLES = [(22,20),(22,42),(18,20),(18,42),(21,20),(21,42),(23,20)]
MATRIX = np.dtype([('data','<u8'),('row_bytes','<u8'),('type','<u4'),('reserved','<u4')])
EXPERT = np.dtype([('gate',MATRIX),('up',MATRIX),('down',MATRIX)])
assert MATRIX.itemsize == 24 and EXPERT.itemsize == 72
RECORDS = []


def ptr(a):
    return C.c_void_p(a.data.ptr) if a is not None else C.c_void_p()


def build(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope='module')
def libraries(tmp_path_factory):
    if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('CUDA device required')
    if cp.cuda.Device().compute_capability != '120':
        pytest.skip('Pinned SM120 mode0 contract')
    nvcc = shutil.which('nvcc')
    if not nvcc:
        pytest.skip('nvcc required')
    directory = tmp_path_factory.mktemp('native-strata-q8')
    shim = directory / 'shim.cu'
    shim.write_text(r'''
#include "moe_q8.h"
extern "C" int run(cudaStream_t s,int diag,int d,int f,int n,
    const MLMoeExpert* e,const int* resident,const int* ids,const float* x,
    void* xq,float* g,float* u,float* h,void* hq,float* out,int* status) {
    MLMoeQ8Workspace w{xq,h,hq};
    if(diag) return ml_moe_q8_diagnostics_launch(s,d,f,n,e,resident,ids,x,w,g,u,out,status);
    return ml_moe_q8_launch(s,d,f,n,e,resident,ids,x,w,out,status);
}
''')
    so = directory / 'native.so'
    command = [nvcc, *FLAGS, '-I'+str(NATIVE), str(NATIVE/'moe_q8.cu'), str(shim), '-o', str(so)]
    build(command)
    try:
        oracle_so, provenance = build_oracle(directory, nvcc)
    except subprocess.CalledProcessError as error:
        pytest.fail(error.stdout + error.stderr)
    native, oracle = C.CDLL(str(so)), C.CDLL(str(oracle_so))
    native.run.restype = oracle.oracle_quant.restype = oracle.oracle_expert.restype = C.c_int
    native.run.argtypes = [C.c_void_p] + [C.c_int]*4 + [C.c_void_p]*11
    oracle.oracle_quant.argtypes = [C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
    oracle.oracle_expert.argtypes = ([C.c_void_p,C.c_int,C.c_int] + [C.c_void_p]*3 +
        [C.c_uint64]*3 + [C.c_void_p]*8)
    provenance.update(native_compile_command=command,
                      nvcc_version=subprocess.check_output([nvcc,'--version'],text=True),
                      device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode())
    yield native, oracle, provenance
    report = os.getenv('MINI_LLM_STRATA_GPU_REPORT')
    if report:
        Path(report).write_text(json.dumps({'provenance':provenance,'results':RECORDS},indent=2)+'\n')


def packed(ty, rows, cols, seed, padding):
    qk,qb = {18:(256,98),21:(256,110),22:(256,82),23:(256,136),20:(32,18),42:(64,18)}[ty]
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0,256,(rows,cols//qk,qb),np.uint8)
    # Real raw block payloads; all scales finite, signed and independently varied.
    blocks[:,:,:2] = rng.uniform(-.003,.003,(rows,cols//qk)).astype('<f2').view(np.uint8).reshape(rows,cols//qk,2)
    # Pinned IQ4_XS Split<23> performs 32-bit loads from each row.
    # Production rows are 4-byte aligned; a 2-byte row pad is not a valid
    # reference layout for that format (other types use 16-bit loads).
    if ty == 23:
        padding = (padding+3)//4*4
    stride = cols//qk*qb+padding
    data = np.full((rows,stride),0xCD,np.uint8)
    data[:,:cols//qk*qb] = blocks.reshape(rows,-1)
    return cp.asarray(data), stride


def fixture(tg, td, count):
    ids = np.array([1,4,19,31,63,127,255,320,449,511][:count],np.int32)
    resident = np.full(512,-17,np.int32)  # nonselected entries MUST NOT be inspected
    desc = np.full(512,0xFF, dtype=f'V{EXPERT.itemsize}').view(EXPERT)
    weights, strides = {}, {}
    for slot, eid in enumerate(ids):
        resident[eid] = 0 if count > 1 and slot%3 == 1 else 1
        if not resident[eid]:
            continue  # deliberately invalid/null-like descriptor is ignored
        weights[slot], strides[slot] = [], []
        for name, ty, rows, cols, extra in [('gate',tg,F,D,0),('up',tg,F,D,2),('down',td,D,F,6)]:
            data, stride = packed(ty,rows,cols,19000+int(eid)*3+len(weights[slot]),extra)
            weights[slot].append(data); strides[slot].append(stride)
            desc[eid][name] = (data.data.ptr,stride,ty,0)
    return ids,resident,desc,weights,strides


def buffers():
    return dict(xq=cp.empty(2880,np.uint8), g=cp.empty((10,F),np.float32),
        u=cp.empty((10,F),np.float32), h=cp.empty((10,F),np.float32),
        hq=cp.empty((10,720),np.uint8), out=cp.empty((10,D),np.float32))


def reset(b):
    for a in b.values():
        a.fill(0xA5 if a.dtype == np.uint8 else -987.25)


def launch(lib, stream, desc, resident, ids, x, b, status, diag=1, d=D, f=F, count=None):
    return lib.run(C.c_void_p(stream.ptr),diag,d,f,len(ids) if count is None else count,
        ptr(desc),ptr(resident),ptr(ids),ptr(x),ptr(b['xq']),ptr(b['g']),ptr(b['u']),
        ptr(b['h']),ptr(b['hq']),ptr(b['out']),ptr(status))


def exact(actual, expected, label):
    a, b = actual.get(), expected.get()
    if a.dtype == np.float32:
        # Bit equality, including signed zero; no tolerance or precision downgrade.
        a, b = a.view(np.uint32), b.view(np.uint32)
    np.testing.assert_array_equal(a,b,err_msg=label)


@pytest.mark.parametrize('tg,td', TRIPLES)
@pytest.mark.parametrize('count',[1,2,10])
def test_original_grouped_bit_parity(libraries,tg,td,count):
    native,oracle,_ = libraries
    host_ids,resident,desc,weights,strides = fixture(tg,td,count)
    desc,resident,ids = cp.asarray(desc),cp.asarray(resident),cp.asarray(host_ids)
    actual,expected = buffers(),buffers()
    status = cp.zeros(1,np.int32)
    starts,ng = cp.asarray([0,1],np.int32),cp.asarray([1],np.int32)
    stream = cp.cuda.Stream(non_blocking=True)
    # Budget covers raw weights, descriptors, inputs, both workspace/output sets.
    live_bytes = sum(w.nbytes for group in weights.values() for w in group)
    live_bytes += desc.nbytes+resident.nbytes+ids.nbytes+2*sum(a.nbytes for a in actual.values())+D*4+16
    assert live_bytes <= 512*1024**2
    for repetition in range(3):
        xhost = np.random.default_rng(720+repetition).normal(0,.7,D).astype(np.float32)
        if repetition == 1:
            xhost.fill(0)
        if repetition == 2:
            # Scale/code halfway neighborhoods, subnormal scales, and clamped sums.
            xhost[:32] = np.linspace(-127,127,32,dtype=np.float32)*np.float32(.00390625)
            xhost[32:64] = np.float32(3000)
            xhost[64:96] *= np.float32(1e-6)
        x = cp.asarray(xhost)
        # Host uploads/initialization above use the current stream. The native
        # workload uses a nonblocking stream and must explicitly wait for them.
        stream.wait_event(cp.cuda.get_current_stream().record())
        with stream:
            reset(actual); reset(expected); status.fill(0)
            assert launch(native,stream,desc,resident,ids,x,actual,status) == 0
            assert oracle.oracle_quant(C.c_void_p(stream.ptr),ptr(x),ptr(expected['xq']),D) == 0
            for slot in weights:
                wg,wu,wd = weights[slot]
                gs,us,ds = strides[slot]
                assert oracle.oracle_expert(C.c_void_p(stream.ptr),tg,td,ptr(wg),ptr(wu),ptr(wd),
                    gs,us,ds,ptr(expected['xq']),ptr(expected['g'][slot]),ptr(expected['u'][slot]),
                    ptr(expected['h'][slot]),ptr(expected['hq'][slot]),ptr(expected['out'][slot]),
                    ptr(starts),ptr(ng)) == 0
        stream.synchronize()
        assert int(status.get()[0]) == 0
        for name in actual:
            exact(actual[name],expected[name],f'{tg}/{td} count={count} reset={repetition} {name}')
        with stream:
            reset(actual); status.fill(8)
            assert launch(native,stream,desc,resident,ids,x,actual,status,diag=0) == 0
        stream.synchronize()
        assert int(status.get()[0]) == 8  # sticky status is not reset by valid calls
        for name in ('xq','h','hq','out'):
            exact(actual[name],expected[name],f'normal API {name}')
        RECORDS.append(dict(gate=tg,down=td,selected=count,reset=repetition,
                            bytes=live_bytes,input_q8='exact',gate_up='exact',hidden='exact',hidden_q8='exact',down_rows='exact'))


@pytest.mark.parametrize('fault',['bad_id','negative_id','unsorted','duplicate','resident',
    'null','stride','reserved','type','mismatch','nan_input','inf_input','nan_weight'])
def test_async_validation_and_skip(libraries,fault):
    native,_,_ = libraries
    host_ids,resident,desc,weights,_ = fixture(22,20,2)
    expected_status = 2
    if fault == 'bad_id': host_ids[0] = 512
    elif fault == 'negative_id': host_ids[0] = -1
    elif fault == 'unsorted': host_ids[:] = host_ids[::-1]
    elif fault == 'duplicate': host_ids[1] = host_ids[0]
    elif fault == 'resident': resident[host_ids[0]] = 2
    elif fault == 'null': desc[host_ids[0]]['gate']['data'] = 0
    elif fault == 'stride': desc[host_ids[0]]['down']['row_bytes'] = 2
    elif fault == 'reserved': desc[host_ids[0]]['up']['reserved'] = 1
    elif fault == 'type': desc[host_ids[0]]['gate']['type'] = 999
    elif fault == 'mismatch': desc[host_ids[0]]['up']['type'] = 18
    else: expected_status = 1
    x = cp.ones(D,np.float32)
    if fault == 'nan_input': x[17] = np.nan
    if fault == 'inf_input': x[17] = np.inf
    if fault == 'nan_weight':
        weights[0][0][0,:2] = cp.asarray(np.array([np.nan],'<f2').view(np.uint8))
    desc,resident,ids = cp.asarray(desc),cp.asarray(resident),cp.asarray(host_ids)
    b,status = buffers(),cp.zeros(1,np.int32)
    stream = cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    with stream:
        reset(b); status.fill(8)
        assert launch(native,stream,desc,resident,ids,x,b,status) == 0
    stream.synchronize()
    assert int(status.get()[0]) == 8 | expected_status
    # Slot1's nonresident payload must never be read/written, even on failure.
    assert bool(cp.all(b['out'][1] == np.float32(-987.25)))


def test_host_bounds(libraries):
    native,_,_ = libraries
    host_ids,resident,desc,weights,_ = fixture(22,20,1)
    desc,resident,ids=cp.asarray(desc),cp.asarray(resident),cp.asarray(host_ids)
    b,status,x=buffers(),cp.zeros(1,np.int32),cp.ones(D,np.float32)
    stream=cp.cuda.Stream(non_blocking=True)
    for kwargs in (dict(d=256),dict(f=256),dict(count=0),dict(count=11)):
        assert launch(native,stream,desc,resident,ids,x,b,status,**kwargs) == 1
