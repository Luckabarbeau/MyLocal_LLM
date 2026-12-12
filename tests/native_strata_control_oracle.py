"""Independent unchanged pinned-source CUDA oracle, never imports production code."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'mini_llm/native_cpp'
TREE = NATIVE / 'third_party/strata-712fec6b4297'
PIN = '712fec6b4297c9cfd32ab43daaa2979a9aa01edf'
FLAGS = ['-std=c++17', '-O3', '-arch=sm_120', '--use_fast_math',
         '-shared', '-Xcompiler=-fPIC']
HASHES = {
    'src/kernels/cuda/native_bf16.cu': '5ad93a5b0e978f0dfd1e4f686292fa8af1cce4ce8cbd1a690f51f42cf2402d0a',
    'src/kernels/cuda/native_router.cu': '89131c17bb9809e7ed02d08d2e3b03d2a2b0e077885d2f82df9471a7b8bf2256',
    'src/kernels/cuda/native_moe.cu': 'c5d5b2af2d59379c113c128fcabe6c43c80a8d58b57b614a588fa2c9ec058986',
}


def extract(source, anchor):
    lo = source.index(anchor)
    hi = source.index('{', lo) + 1
    depth = 1
    while depth:
        depth += (source[hi] == '{') - (source[hi] == '}')
        hi += 1
    return source[lo:hi] + '\n'


def build_oracle(directory, nvcc):
    manifest = json.loads((NATIVE / 'strata_production/source_provenance.json').read_text())
    assert manifest['revision'] == PIN
    hashes = dict(HASHES)
    for path in ('include/strata/kernels/bf16_bits.hpp', 'LICENSE'):
        hashes[path] = manifest['files'][path]
    sources = {}
    for path, digest in hashes.items():
        raw = (TREE / path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, path
        assert manifest['files'][path] == digest, path
        sources[path] = raw.decode()
    bf, router, moe = [sources[path] for path in HASHES]
    code = '/*\n' + sources['LICENSE'] + '\n*/\n'
    # Preserve upstream ggml attribution and license in the generated extract.
    code += router[:router.index('#include')]
    code += '#include <cuda_runtime.h>\n#include <cstdint>\n#include <cstddef>\n#include <cfloat>\n'
    code += sources['include/strata/kernels/bf16_bits.hpp']
    code += '\nusing namespace strata::kernels;\nconstexpr int KU = 10;\n'
    for anchor in ('__device__ __forceinline__ float mmvf_warp_sum(',
                   '__device__ __forceinline__ void mmvf_chk_note(',
                   'template <int BLOCK_SIZE>\n__global__ void bf16_f32_mmvf_kernel('):
        if 'mmvf_chk_note' in anchor:
            code += '__device__ unsigned long long g_mmvf_chk[8];\n'
        code += extract(bf, anchor)
    for anchor in ('__device__ __forceinline__ float warp_sum(',
                   '__device__ __forceinline__ float warp_max(',
                   '__launch_bounds__(256, 1)\n__global__ void route('):
        code += extract(router, anchor)
    code += extract(moe, '__global__ void combine_k10_vec4(')
    code += r'''
extern "C" int oracle_projection(cudaStream_t s,const float* x,const uint16_t* w,float* y,int fast) {
    bf16_f32_mmvf_kernel<256><<<512,256,0,s>>>(x,w,y,2560,fast);
    return cudaGetLastError();
}
extern "C" int oracle_route(cudaStream_t s,const float* x,int32_t* ids,float* w) {
    route<<<1,dim3(32,8),0,s>>>(x,ids,w); return cudaGetLastError();
}
extern "C" int oracle_combine(cudaStream_t s,const float* p,const float* w,const float* sh,float* y) {
    combine_k10_vec4<<<5,128,0,s>>>((const float4*)p,w,(const float4*)sh,(float4*)y,640);
    return cudaGetLastError();
}
'''
    cu, so = directory / 'original_control.cu', directory / 'original_control.so'
    cu.write_text(code)
    command = [nvcc, *FLAGS, str(cu), '-o', str(so)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    return so, {'revision': PIN, 'hashes': hashes, 'oracle_compile_command': command}
