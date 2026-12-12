"""Test-only exact-source oracle. No import of the implementation under test.

Original grouped row routines (not a CPU dequantizer or our integer-dot helper),
compiled separately by nvcc with original CUDA contraction defaults. Headers and
codebooks are from the verified pinned tree, never the external checkout.
"""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'mini_llm/native_cpp'
PIN = '712fec6b4297c9cfd32ab43daaa2979a9aa01edf'
TREE = NATIVE / 'third_party/strata-712fec6b4297'
FLAGS = ['-std=c++17', '-O3', '-arch=sm_120', '--fmad=true', '--ftz=false',
         '--prec-div=true', '--prec-sqrt=true', '-shared', '-Xcompiler=-fPIC']


def verified_source():
    manifest = json.loads((NATIVE / 'strata_production/source_provenance.json').read_text())
    assert manifest['revision'] == PIN
    hashes = {}
    for name in ('src/kernels/cuda/iq_kernels.cu',
                 'include/strata/kernels/q8_1_finite.hpp',
                 'third_party/ggml/ggml-common.h', 'LICENSE', 'third_party/ggml/LICENSE'):
        raw = (TREE / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == manifest['files'][name], (name, digest)
        hashes[name] = digest
    assert hashes['src/kernels/cuda/iq_kernels.cu'] == '35e4c7cc31ab40121bb5056c867fe1178839d3a321b68e6c45cbb7ed0e58c467'
    return (TREE / 'src/kernels/cuda/iq_kernels.cu').read_text(), hashes


def extract(source, start, *, struct=False):
    """Unchanged complete source construct; pin/hash guards extraction anchors."""
    lo = source.index(start)
    brace = source.index('{', lo)
    depth = 1
    hi = brace + 1
    while depth:
        if source[hi] == '{':
            depth += 1
        elif source[hi] == '}':
            depth -= 1
        hi += 1
    if struct:
        assert source[hi] == ';'
        hi += 1
    return source[lo:hi] + '\n'


def build_oracle(directory, nvcc):
    source, hashes = verified_source()
    preamble = '/*\n' + (TREE / 'LICENSE').read_text() + '\n' + (TREE / 'third_party/ggml/LICENSE').read_text() + '\n*/\n'
    code = preamble + '''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "strata/kernels/q8_1_finite.hpp"
using namespace strata::kernels;
#define ggml_cuda_dp4a(a,b,c) __dp4a((a),(b),(c))
template<int TY> struct Split;
template<int TY> struct Fmt;
'''
    # Exact helpers, Split load/apply bodies, and grouped scheduling routines.
    for name in ('get_int_b2', 'get_int_b4', 'unpack_ksigns', 'get_int_from_table_16'):
        pos = source.index(name + '(')
        lo = source.rfind('__device__', 0, pos)
        code += extract(source, source[lo:pos+len(name)+1])
    code += extract(source, 'struct SplitLs2 {', struct=True)
    for ty, qk, ipb, step in ((18,256,8,2),(21,256,8,2),(22,256,8,2),
                              (23,256,8,4),(20,32,2,2),(42,64,2,1)):
        code += extract(source, f'template<> struct Split<{ty}>', struct=True)
        # Only Fmt's compile-time scheduling metadata is needed (Split does dots).
        expected = f'Fmt<{ty}> {{ static constexpr int qk = {qk}, ipb = {ipb}, step = {step};'
        assert expected in source
        code += f'template<> struct Fmt<{ty}> {{ static constexpr int qk={qk},ipb={ipb},step={step}; }};\n'
    for name in ('row_dot2_80_sub16', 'row_dot_40_sub8', 'row_dot_20_sub16'):
        pos = source.index('void ' + name + '(')
        lo = source.rfind('template<', 0, pos)
        code += extract(source, source[lo:pos+len('void '+name+'(')])
    for name in ('q8_1_store', 'quantize_q8_1_kernel', 'swiglu_entries_kernel', 'swiglu_q8_1_entries_kernel'):
        pos = source.index(name + '(')
        lo = source.rfind('__device__' if name == 'q8_1_store' else '__global__', 0, pos)
        code += extract(source, source[lo:pos+len(name+'(')])
    code += r'''
template<int T> __global__ void oracle_gu(const uint8_t* g,const uint8_t* u,
    uint64_t gs,uint64_t us,const block_q8_1* q,float* gate,float* up) {
    int r=blockIdx.x*16+(threadIdx.x>>4),t=threadIdx.x&15;
    const int off[1]={0}; float a[1],b[1];
    row_dot2_80_sub16<T,1,true,false>(g+r*gs,u+r*us,q,off,1,t,a,b);
    if(!t) { gate[r]=a[0]; up[r]=b[0]; }
}
template<int T> __global__ void oracle_down(const uint8_t* w,uint64_t stride,
    const block_q8_1* q,float* out) {
    constexpr int width=T==20?8:16;
    int r=blockIdx.x*(256/width)+threadIdx.x/width,t=threadIdx.x%width;
    const int off[1]={0}; float s[1];
    if constexpr(T==20) row_dot_40_sub8<T,1,true,false>(w+r*stride,q,off,1,t,s);
    else row_dot_20_sub16<T,1,true>(w+r*stride,q,off,1,t,s);
    if(!t) out[r]=s[0];
}
extern "C" int oracle_quant(cudaStream_t s,const float* x,void* q,int n) {
    quantize_q8_1_kernel<<<(n+255)/256,256,0,s>>>(x,(block_q8_1*)q,n);
    return cudaGetLastError();
}
extern "C" int oracle_expert(cudaStream_t s,int tg,int td,const void* g,const void* u,
    const void* down,uint64_t gs,uint64_t us,uint64_t ds,const void* xq,
    float* gate,float* up,float* h,void* hq,float* out,const int* starts,const int* ng) {
#define GU(T) case T: oracle_gu<T><<<40,256,0,s>>>((const uint8_t*)g,(const uint8_t*)u,gs,us,(const block_q8_1*)xq,gate,up); break;
    switch(tg) { GU(18) GU(21) GU(22) GU(23) default:return 1; }
#undef GU
    swiglu_entries_kernel<<<3,256,0,s>>>(gate,up,h,640);
    swiglu_q8_1_entries_kernel<<<3,256,0,s>>>(gate,up,starts,ng,640,(block_q8_1*)hq);
    if(td==20) oracle_down<20><<<80,256,0,s>>>((const uint8_t*)down,ds,(const block_q8_1*)hq,out);
    else oracle_down<42><<<160,256,0,s>>>((const uint8_t*)down,ds,(const block_q8_1*)hq,out);
    return cudaGetLastError();
}
'''
    cu = directory / 'original_strata_oracle.cu'
    cu.write_text(code)
    so = directory / 'original_strata_oracle.so'
    command = [nvcc, *FLAGS, '-I'+str(TREE/'third_party/ggml'), '-I'+str(TREE/'include'), str(cu), '-o', str(so)]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
    return so, {'revision': PIN, 'hashes': hashes, 'compile_command': command,
                'oracle': 'original Split + row_dot2_80_sub16 / row_dot_40_sub8 / row_dot_20_sub16; original quantize/SwiGLU kernels'}
