"""Independent pinned-source oracle: unchanged CUDA functions, separate library.

No implementation import/includes. Extracts are hash-verified before compilation.
Canonical single-column native_mmvq kernels with their original small-K dispatch;
not the grouped iq_kernels rows and not a dequantize-to-float reference.
Shared arithmetic compiled separately WITHOUT fast math, as upstream CMake does.
PDL is disabled (ordinary stream launch; scheduling only, no arithmetic change).
"""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'mini_llm/native_cpp'
TREE = NATIVE / 'third_party/strata-712fec6b4297'
PIN = '712fec6b4297c9cfd32ab43daaa2979a9aa01edf'
BASE = ['-std=c++17', '-O3', '-arch=sm_120', '-Xcompiler=-fPIC']
FAST = ['--use_fast_math']
ORDINARY = ['--fmad=true', '--ftz=false', '--prec-div=true', '--prec-sqrt=true']


def extract(s, anchor):
    lo = s.index(anchor)
    hi = s.index('{', lo) + 1
    depth = 1
    while depth:
        depth += (s[hi] == '{') - (s[hi] == '}')
        hi += 1
    if s[hi:hi+1] == ';':
        hi += 1
    return s[lo:hi] + '\n'


def run(command):
    p = subprocess.run(command, capture_output=True, text=True, timeout=240)
    assert p.returncode == 0, p.stdout + p.stderr


def build_oracle(directory, nvcc):
    manifest = json.loads((NATIVE/'strata_production/source_provenance.json').read_text())
    assert manifest['revision'] == PIN
    names = ['src/kernels/cuda/native_mmvq.cu', 'src/kernels/cuda/native_bf16.cu',
             'src/kernels/cuda/shared_expert.cu', 'include/strata/kernels/q8_1_finite.hpp',
             'include/strata/kernels/bf16_bits.hpp', 'cmake/strata_gpu_engine.cmake',
             'src/core/layer.cpp', 'LICENSE']
    sources, hashes = {}, {}
    for name in names:
        raw = (TREE/name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        assert hashes[name] == manifest['files'][name], name
        sources[name] = raw.decode()
    assert hashes[names[2]] == '8168fc598e974c423e8c09ee632d2c9fc67321b3beddcd001b4408b932ebcc79'
    cmake = sources['cmake/strata_gpu_engine.cmake']
    fast_list = cmake[cmake.index('set_source_files_properties(src/kernels/cuda/native_mmvq.cu'):]
    fast_list = fast_list[:fast_list.index('elseif(STRATA_ENABLE_HIP)')]
    assert 'native_bf16.cu' in fast_list and 'shared_expert.cu' not in fast_list
    assert '--use_fast_math' in fast_list
    src, bf, sh = [sources[n] for n in names[:3]]
    pre = '/*\n' + sources['LICENSE'] + '\n*/\n' + src[:src.index('#include')]
    pre += '#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n#include <cstdint>\n#include <cstddef>\n'
    code = pre + sources['include/strata/kernels/q8_1_finite.hpp']
    code += sources['include/strata/kernels/bf16_bits.hpp']
    code += '''
using namespace strata::kernels;
#define STRATA_DP4A(a,b,c) __dp4a((a),(b),(c))
#define STRATA_PDL_RESTRICT
__device__ void pdl_trigger() {} __device__ void pdl_wait() {}
constexpr int QK=256,Q8K=32,QI=32,VDR=2,WARPS=4,WARP=32,QUANT_THREADS=256;
'''
    for name in ['Q5KBlock','Q81Block','IQ4XSBlock','Q4KBlock','Q6KBlock',
                 'Q40Block','Q50Block','Q80Block','IQ4NLBlock']:
        code += extract(src, 'struct '+name+' {')
    for name in ['warp_sum','warp_max','load_int_b2','iq4_table_lookup',
                 'q5_q8_dot_impl','q5_q8_dot','q4_q8_dot_impl','q4_q8_dot',
                 'q6_q8_dot_impl','q6_q8_dot','iq4_xs_q8_dot']:
        pos = src.index(name+'(')
        lo = src.rfind('__device__',0,pos)
        code += extract(src,src[lo:pos+len(name)+1])
        if name == 'load_int_b2':
            code += src[src.index('__device__ __align__(4) int8_t iq4nl_values'):src.index('__device__ __forceinline__ int2 iq4_table_lookup')]
    for ty in ['Q40Block','Q50Block','Q80Block','IQ4NLBlock']:
        code += extract(src, '__device__ __forceinline__ float small_q8_dot(const '+ty)
    for name in ['native_q5_k_mmvq_kernel','native_q4_k_mmvq_kernel',
                 'native_q6_k_mmvq_kernel','native_iq4_xs_mmvq_kernel','native_small_mmvq_kernel']:
        pos = src.index('void '+name+'(')
        lo = src.rfind('template',0,pos)
        code += extract(src,src[lo:pos+len('void '+name+'(')])
    code += extract(src,'__launch_bounds__(QUANT_THREADS, 1)\n__global__ void native_quantize_q8_1_kernel(')
    for name in ['mmvf_warp_sum','mmvf_chk_note']:
        if name == 'mmvf_chk_note':
            code += '__device__ unsigned long long g_mmvf_chk[8];\n'
        code += extract(bf,'__device__ __forceinline__ '+('float ' if name=='mmvf_warp_sum' else 'void ')+name+'(')
    code += extract(bf,'template <int BLOCK_SIZE>\n__global__ void bf16_f32_mmvf_kernel(')
    code += r'''
extern "C" int oracle_quant(cudaStream_t s,const float* x,void* q,int n) {
    native_quantize_q8_1_kernel<<<(n+255)/256,256,0,s>>>(x,(Q81Block*)q,n);
    return cudaGetLastError();
}
extern "C" int oracle_scalar(cudaStream_t s,const float* x,const uint16_t* w,float* y) {
    bf16_f32_mmvf_kernel<256><<<1,256,0,s>>>(x,w,y,2560,1);
    return cudaGetLastError();
}
extern "C" int oracle_mmvq(cudaStream_t s,int ty,const void* w,const void* q,float* y,int k,int rows) {
    dim3 t(32,4); const Q81Block* x=(const Q81Block*)q;
    switch(ty) {
    case 12: native_q4_k_mmvq_kernel<false><<<rows,t,0,s>>>((const Q4KBlock*)w,x,y,k,rows); break;
    case 13: native_q5_k_mmvq_kernel<false><<<rows,t,0,s>>>((const Q5KBlock*)w,x,y,k,rows); break;
    case 14: native_q6_k_mmvq_kernel<false><<<rows,t,0,s>>>((const Q6KBlock*)w,x,y,k,rows); break;
    case 23: native_iq4_xs_mmvq_kernel<true><<<rows/4,t,0,s>>>((const IQ4XSBlock*)w,x,y,k,rows); break;
    case 20: native_small_mmvq_kernel<IQ4NLBlock,4,true><<<rows/4,t,0,s>>>((const IQ4NLBlock*)w,x,y,k,rows); break;
    case 8: native_small_mmvq_kernel<Q80Block,8,true><<<rows/4,t,0,s>>>((const Q80Block*)w,x,y,k,rows); break;
    default:return 1;
    }
    return cudaGetLastError();
}
'''
    ordinary = pre
    for name in ['native_swiglu_kernel','native_scalar_sigmoid_kernel','scale_kernel']:
        ordinary += extract(sh,'__global__ void '+name+'(')
    ordinary += r'''
extern "C" int oracle_swiglu(cudaStream_t s,const float* g,const float* u,float* h) {
    native_swiglu_kernel<<<5,128,0,s>>>(g,u,h,640); return cudaGetLastError();
}
extern "C" int oracle_scale(cudaStream_t s,float* y,float* g) {
    native_scalar_sigmoid_kernel<<<1,1,0,s>>>(g);
    scale_kernel<<<20,128,0,s>>>(y,g,2560); return cudaGetLastError();
}
'''
    commands = []
    for name, text, flags in [('original_native',code,FAST),('original_shared',ordinary,ORDINARY)]:
        cu = directory/(name+'.cu')
        cu.write_text(text)
        cmd = [nvcc,*BASE,*flags,'-c',str(cu),'-o',str(directory/(name+'.o'))]
        run(cmd)
        commands.append(cmd)
    so = directory/'oracle.so'
    cmd = [nvcc,'-shared',str(directory/'original_native.o'),str(directory/'original_shared.o'),'-o',str(so)]
    run(cmd)
    commands.append(cmd)
    return so, dict(revision=PIN, hashes=hashes, oracle_commands=commands,
        path='canonical single-token native_mmvq kernels; unfused shared_expert',
        prospective_config={'STRATA_FUSED_SWIGLU_Q81':'0','STRATA_LFUSE':'0',
                            'native_bf16':True,'STRATA_SMALL_UNR':'1'})
