"""Existing registered RowPool, explicit singleton-IQ/AVX2-Q2 CPU contract.

No CUDA/runtime build. The shim includes the actual bridge and exports only test
observations; workers, registration, barriers, host participation and singleflight
are the existing implementation. Original pinned CPU functions remain the oracle.
"""
import ctypes as C
from pathlib import Path
import subprocess

import numpy as np
import pytest

from native_strata_cpu_oracle import ROOT, NATIVE, GGML
from test_native_strata_cpu import (libraries, D, F, TRIPLES, FullBuffers,
    expert_bank, inputs, ptr, exact, raw_hash)

P, I, Z = C.c_void_p, C.c_int, C.c_size_t


class Projection(C.Structure):
    _fields_=[('weight',P),('stride',Z),('qtype',I),('quantize',P),('dot',P)]


class PoolExpert(C.Structure):
    _fields_=[('gate',Projection),('up',Projection),('down',Projection)]


@pytest.fixture(scope='module')
def bridge(libraries,tmp_path_factory):
    _,_,ggml=libraries
    directory=tmp_path_factory.mktemp('strata-shared-rowpool')
    ops=ROOT/'mini_llm/ops'
    source=directory/'shim.cpp'
    # Compile the real private native constructor/compatibility methods without
    # runtime.cpp or CUDA. The inert source/engine types are only compile scaffolding.
    native_pool=(NATIVE/'cpu_expert_runtime.inc').read_text().split('struct CPUExpertJob {')[0]
    source.write_text('#include "'+str(ops/'ggml_packed_cpu.cpp')+'"\n'+r'''
#include <dlfcn.h>
#include <memory>
#include <string>
#include <stdexcept>
struct Engine {};
struct Tensor { uint32_t type_id=0; int rank=2; uint64_t ggml_shape[3]={};
    uint64_t row_bytes=0,nbytes=0,data_offset=0; int shard_index=0; };
struct Map { const uint8_t* data=nullptr; };
struct Store { std::vector<std::shared_ptr<Map>> maps; };
struct PayloadLease { Tensor tensor; std::shared_ptr<Store> store;
    const Tensor& descriptor() const { return tensor; } };
constexpr int ML_INVALID=1,ML_CAPACITY=2;
[[noreturn]] void fail(int,const char* message) { throw std::runtime_error(message); }
'''+native_pool+r'''
extern "C" void pool_test_poison(void* h) {
    auto& p=*static_cast<RowPool*>(h);p.wait();
    for(auto& q:p.qhidden) std::memset(q.data(),0xA5,q.size()*8);
}
extern "C" void pool_test_export(void* h,int e,float* hidden,int8_t* q,float* scale,
    int32_t* sum,float* hx,uint8_t* qhidden,uint8_t* input) {
    auto& p=*static_cast<RowPool*>(h);p.wait();
    std::memcpy(hidden,p.hidden.data()+e*p.f,p.f*sizeof(float));
    std::memcpy(q,p.q2_hidden[e].q.data(),p.f);
    std::memcpy(scale,p.q2_hidden[e].scale.data(),p.f/32*sizeof(float));
    std::memcpy(sum,p.q2_hidden[e].sum.data(),p.f/32*sizeof(int32_t));
    std::memcpy(hx,p.q2_hidden[e].hx.data(),p.f/32*sizeof(float));
    std::memcpy(qhidden,p.qhidden[e].data(),p.f/32*34);
    std::memcpy(input,p.input_k.data(),p.d/256*292);
}
extern "C" void pool_test_storage(void* h,uintptr_t* values) {
    auto& p=*static_cast<RowPool*>(h);p.wait();
    values[0]=(uintptr_t)p.hidden.data();values[1]=(uintptr_t)p.qhidden[0].data();
    values[2]=(uintptr_t)p.q2_hidden[0].q.data();values[3]=(uintptr_t)p.q2_hidden[0].scale.data();
    values[4]=(uintptr_t)p.q2_hidden[0].sum.data();values[5]=(uintptr_t)p.q2_hidden[0].hx.data();
    values[6]=p.workers.size();values[7]=p.qhidden[0].size()*8;
    values[8]=p.registered.size();values[9]=p.capacity;
}
std::string ctor_error;
extern "C" const char* pool_test_constructor_error() { return ctor_error.c_str(); }
extern "C" int pool_test_constructor(const char* bp,const char* gp,int mode,int f) {
    try {
        CPUExpertPool p(std::make_shared<Engine>(),2560,f,1,10,bp,gp,mode);
        if(p.strata!=bool(mode) || !p.compatible(2560,f,1,bp,gp,mode) ||
            p.compatible(2560,f,1,bp,gp,!mode) ||
            p.compatible(2560,f,1,bp,gp)!=(mode==0)) return 1;
        for(const auto& fn:p.functions) {
            const char* dots[]={"ggml_vec_dot_iq2_s_q8_K","ggml_vec_dot_iq3_s_q8_K",
                "ggml_vec_dot_iq3_xxs_q8_K","ggml_vec_dot_iq4_xs_q8_K",
                "ggml_vec_dot_iq4_nl_q8_0","ggml_vec_dot_q2_0_q8_0"};
            size_t index=&fn-p.functions.data();
            Dot expected=mode && fn.type==42 ? p.bridge.symbol<Dot>("mylocal_strata_q2_rows_marker") :
                p.ggml.symbol<Dot>(dots[index]);
            if(fn.dot!=expected || fn.quantize!=p.ggml.symbol<Quantize>(
                fn.activation==15?"quantize_row_q8_K":"quantize_row_q8_0")) return 1;
        }
        return 0;
    } catch(const std::exception& e) { ctor_error=e.what(); return 2; }
}
''')
    so=directory/'rowpool.so'
    row_object=directory/'strata_rows.o'
    command=['g++','-O3','-std=c++17','-fPIC','-fvisibility=hidden','-ffp-contract=fast',
        '-DMYLOCAL_STRATA_Q2_IMPLEMENTATION','-x','c++','-c',
        str(ops/'strata_q2_activation.h'),'-o',str(row_object)]
    result=subprocess.run(command,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    command=['g++','-O3','-std=c++17','-shared','-fPIC','-pthread','-ffp-contract=off',
             str(source),str(row_object),'-ldl','-Wl,-z,defs','-o',str(so)]
    result=subprocess.run(command,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    lib=C.CDLL(str(so))
    # Reuse the already configured bridge signatures, not its function pointers.
    for name in ('create','register','submit','submit_registered','wait','destroy',
                 'set_task_mode','set_fused_hidden','configure','clear_registered'):
        fn=getattr(lib,'mylocal_ggml_pool_'+name)
        model=getattr(ggml.executor._bridge,'mylocal_ggml_pool_'+name)
        fn.argtypes,fn.restype=model.argtypes,model.restype
    lib.mylocal_strata_q2_rows_marker.argtypes=[I,P,Z,P,Z,P,Z,I]
    lib.mylocal_strata_q2_rows_marker.restype=None
    lib.pool_test_poison.argtypes,lib.pool_test_poison.restype=[P],None
    lib.pool_test_export.argtypes,lib.pool_test_export.restype=[P,I]+[P]*7,None
    lib.pool_test_storage.argtypes,lib.pool_test_storage.restype=[P,P],None
    lib.pool_test_constructor.argtypes,lib.pool_test_constructor.restype=[C.c_char_p,C.c_char_p,I,I],I
    lib.pool_test_constructor_error.argtypes,lib.pool_test_constructor_error.restype=[],C.c_char_p
    lib.test_path=so
    lib.test_directory=directory
    return lib


def descriptors_for(lib,ggml,descriptors):
    result=(PoolExpert*len(descriptors))()
    for i,e in enumerate(descriptors):
        projections=[]
        for role,m in enumerate((e.gate,e.up,e.down)):
            fmt={22:'IQ2_S',21:'IQ3_S',18:'IQ3_XXS',23:'IQ4_XS',20:'IQ4_NL',42:'Q2_0'}[m.type]
            activation,quant,dot=ggml.executor._functions[fmt]
            if role==2 and m.type==42:
                dot=C.cast(lib.mylocal_strata_q2_rows_marker,P).value
            projections.append(Projection(m.data,m.stride,activation,quant,dot))
        result[i]=PoolExpert(*projections)
    return result


def storage_state(lib,handle):
    values=np.empty(10,np.uintp)
    lib.pool_test_storage(handle,ptr(values))
    return values


@pytest.mark.parametrize('tg,td',TRIPLES)
@pytest.mark.parametrize('count',[1,2,10])
@pytest.mark.parametrize('workers,tasks,host_help',[(1,0,0),(4,0,1),(4,1,0),(4,1,1)])
def test_registered_shared_pool_pinned_parity(libraries,bridge,tg,td,count,workers,tasks,host_help):
    _,oracle,ggml=libraries
    desc,storage,_=expert_bank(tg,td,count,padded=True)
    before=[raw_hash(a) for a in storage]
    selected=descriptors_for(bridge,ggml,desc)
    pool=bridge.mylocal_ggml_pool_create(D,F,10,workers)
    assert pool
    retained=[]
    try:
        assert bridge.mylocal_ggml_pool_set_task_mode(pool,tasks)==0
        assert bridge.mylocal_ggml_pool_set_fused_hidden(pool,1)==0
        assert bridge.mylocal_ggml_pool_configure(pool,host_help,None,0)==0
        indices=np.empty(count,np.int32)
        for i in range(count):
            index=I(-1)
            assert bridge.mylocal_ggml_pool_register(pool,C.byref(selected[i]),C.byref(index))==0
            indices[i]=index.value
        state=storage_state(bridge,pool)
        assert state[6]==workers and state[7]==680 and state[8]==count and state[9]==10
        for case in ('random','zero','halfway'):
            x=inputs(D,case,8047)
            expected=FullBuffers(count,td)
            assert oracle.oracle_cpu_experts(C.byref(ggml.callbacks),count,desc,ptr(x),
                ptr(expected.xq),expected.xq.nbytes,expected.results)==0
            bridge.pool_test_poison(pool)
            owner=np.full(count*D+2,-987.25,np.float32)
            out=owner[1:-1].reshape(count,D)
            assert bridge.mylocal_ggml_pool_submit_registered(pool,ptr(indices),count,ptr(x),ptr(out))==0
            # Native singleflight persists until wait, even if workers finish early.
            # The Python owner wrapper enforces pending-job singleflight; the
            # native worker busy flag may already be false, so don't race it here.
            bridge.mylocal_ggml_pool_wait(pool)
            assert owner[0]==-987.25 and owner[-1]==-987.25
            for i,a in enumerate(expected.arrays):
                exact(out[i],a['out'])
                observed=FullBuffers(1,td)
                qhidden=np.empty(680,np.uint8)
                q=observed.arrays[0]
                bridge.pool_test_export(pool,i,ptr(q['hidden']),ptr(q['hidden_quant']),
                    ptr(q['q2_scale']),ptr(q['q2_sum']),ptr(q['q2_hx']),ptr(qhidden),ptr(observed.xq))
                exact(q['hidden'],a['hidden'])
                # GGML leaves zero-block bsums untouched; a reused pool retains
                # the preceding epoch there. Only d/qs are generated for zeros.
                observed_blocks=observed.xq.reshape(10,292)
                expected_blocks=expected.xq.reshape(10,292)
                exact(observed_blocks[:,:260],expected_blocks[:,:260])
                active=expected_blocks[:,:4].copy().view('<f4').reshape(-1)!=0
                exact(observed_blocks[active,260:],expected_blocks[active,260:])
                if td==42:
                    for field in ('hidden_quant','q2_scale','q2_sum','q2_hx'):exact(q[field],a[field])
                    assert np.all(qhidden==0xA5),'Q2 marker must bypass packed Q8_0 hidden storage'
                else:
                    exact(qhidden,a['hidden_quant'])
            retained.append((out,out.copy()))
            exact(storage_state(bridge,pool),state)
        for out,copy in retained:exact(out,copy)
        assert [raw_hash(a) for a in storage]==before
    finally:
        bridge.mylocal_ggml_pool_destroy(pool)


def test_marker_is_not_an_ordinary_dot(bridge):
    out=np.array([0],np.float32)
    bridge.mylocal_strata_q2_rows_marker(640,ptr(out),0,None,0,None,0,1)
    assert np.isnan(out[0])


def test_native_constructor_policy_and_availability(bridge):
    bp,gp=str(bridge.test_path).encode(),str(GGML).encode()
    for mode in (0,1):
        assert bridge.pool_test_constructor(bp,gp,mode,F)==0,bridge.pool_test_constructor_error()
    assert bridge.pool_test_constructor(bp,gp,1,608)==2
    assert b'AVX2/F16C/FMA' in bridge.pool_test_constructor_error()
    source=bridge.test_directory/'unavailable.cpp'
    source.write_text('extern "C" int mylocal_q2_rows_available() noexcept { return 0; }\n')
    so=bridge.test_directory/'unavailable.so'
    subprocess.run(['g++','-shared','-fPIC',str(source),'-o',str(so)],check=True,timeout=30)
    assert bridge.pool_test_constructor(str(so).encode(),gp,1,F)==2
    assert b'AVX2/F16C/FMA' in bridge.pool_test_constructor_error()


def test_marker_rejected_in_gu_and_misaligned_hidden(libraries,bridge):
    _,_,ggml=libraries
    desc,storage,_=expert_bank(22,42,1)
    selected=descriptors_for(bridge,ggml,desc)
    for f,wrong_gu in ((608,False),(640,True)):
        pool=bridge.mylocal_ggml_pool_create(D,f,1,1)
        assert pool
        try:
            if wrong_gu:selected[0].gate.dot=selected[0].down.dot
            index=I(-1)
            assert bridge.mylocal_ggml_pool_register(pool,selected,C.byref(index))==1
            assert index.value==-1
        finally:bridge.mylocal_ggml_pool_destroy(pool)
