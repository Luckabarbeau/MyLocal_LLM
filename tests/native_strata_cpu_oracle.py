"""CPU-only exact-source reference for an explicit pinned singleton configuration.

Original native format/quantization/GU+SwiGLU/down functions and Q2 dispatch,
independently compiled; not default multi-kernel or installed-engine parity.
"""
import ctypes as C
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'mini_llm/native_cpp'
TREE = NATIVE / 'third_party/strata-712fec6b4297'
PIN = '712fec6b4297c9cfd32ab43daaa2979a9aa01edf'
GGML = Path('/home/lucka/Documents/my_local_LLM/qwen4exp-references/llama-no-prefetch/build-cpu/bin/libggml-cpu.so')
INPUTS = (
    'src/kernels/cpu/q2_avx2.cpp', 'src/kernels/cpu/q2_avx2_rows.inl',
    'include/strata/kernels/cpu/expert.hpp',
    'include/strata/kernels/cpu/expert_layout.hpp',
    'include/strata/kernels/cpu/native_expert.hpp',
    'include/strata/core/geometry.hpp',
    'include/strata/core/geometries/flash_next.hpp',
    'include/strata/core/geometry_checks.hpp',
    'include/strata/artifact/model_family.hpp', 'LICENSE',
    'src/kernels/cpu/native_expert.cpp', 'src/kernels/cpu/expert_layout.cpp',
    'src/kernels/cpu/pool.cpp',
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    if result.returncode:
        raise RuntimeError(f'{command}\n{result.stdout}\n{result.stderr}')


def build(directory):
    manifest = json.loads((NATIVE / 'strata_production/source_provenance.json').read_text())
    assert manifest['revision'] == PIN
    hashes = {}
    for name in INPUTS:
        hashes[name] = digest(TREE / name)
        assert hashes[name] == manifest['files'][name], name
    assert not (TREE / 'include/strata/core/geometry_selected.hpp').exists()
    compiler = shutil.which('g++')
    if not compiler:
        raise RuntimeError('g++ is required for the CPU arithmetic fixture')
    common = ['-std=c++20', '-O3', '-DNDEBUG', '-fPIC', '-march=x86-64',
              '-ffp-contract=fast']
    adapter = ROOT / 'scripts/native_0335_strata_q2.cpp'
    # Reuse the bounded existing diagnostic ABI, against THIS tree, not its cache
    # or the unrelated c775 checkout. Added exports only expose initialized fields.
    wrapper = directory / 'pinned_q2_wrapper.cpp'
    wrapper.write_text(adapter.read_text() + r'''
API int oracle_details(const void* p, int32_t* sums, float* hx) {
    if (!p || !sums || !hx) return 1;
    const auto& h = *static_cast<const Handle*>(p);
    if (!h.n) return 1;
    std::memcpy(sums,h.act.sum,h.n/32*sizeof(int32_t));
    std::memcpy(hx,h.act.hx,h.n/32*sizeof(float));
    return 0;
}
API int oracle_multi(const uint8_t* w,size_t stride,int k,const void* const* handles,
                     int nt,float* const* out,int rows) {
    if(nt<1 || nt>10) return 1;
    const sc::ActQ* acts[10];
    for(int i=0;i<nt;++i) {
        const auto& h=*static_cast<const Handle*>(handles[i]);
        if(h.n!=k) return 1;
        acts[i]=&h.act;
    }
    sc::q2_0_gguf_rows_multi_avx2(w,stride,k/64,acts,nt,out,0,rows);
    return 0;
}
''' + native_reference_code())
    commands = [
        [compiler, *common, '-mno-avx', '-mno-avx2', '-mno-fma', '-mno-f16c',
         '-I'+str(TREE/'include'), '-c', str(wrapper), '-o', str(directory/'wrapper.o')],
        [compiler, *common, '-mavx2', '-mfma', '-mf16c', '-DSTRATA_AVXVNNI=1',
         '-I'+str(TREE/'include'), '-c', str(TREE/INPUTS[0]), '-o', str(directory/'kernel.o')],
        [compiler, '-shared', '-Wl,-z,defs', str(directory/'wrapper.o'),
         str(directory/'kernel.o'), '-o', str(directory/'oracle.so')],
        [compiler, *common, '-shared', '-Wl,-z,defs', str(NATIVE/'moe_strata_cpu.cpp'),
         '-o', str(directory/'prospective.so')],
    ]
    for command in commands:
        run(command)
    native, oracle = C.CDLL(str(directory/'prospective.so')), C.CDLL(str(directory/'oracle.so'))
    P, Z, I = C.c_void_p, C.c_size_t, C.c_int
    for lib, prefix in ((native,'ml_strata_cpu_q2_'),(oracle,'strata0335_q2_')):
        for suffix, args, result in (
            ('available',[],I), ('create',[],P), ('destroy',[P],None),
            ('quantize',[P,P,I],I), ('rows',[P,P,Z,Z,I,I,I,P,Z],I)):
            fn = getattr(lib,prefix+suffix)
            fn.argtypes, fn.restype = args, result
    native.ml_strata_cpu_q2_export.argtypes = [P,P,Z,P,P,P,Z]
    native.ml_strata_cpu_q2_export.restype = I
    oracle.strata0335_q2_export.argtypes = [P,P,Z,P,Z]
    oracle.strata0335_q2_export.restype = I
    oracle.strata0335_q2_import_q8_0.argtypes = [P,P,Z,I]
    oracle.strata0335_q2_import_q8_0.restype = I
    oracle.oracle_details.argtypes, oracle.oracle_details.restype = [P,P,P], I
    oracle.oracle_multi.argtypes, oracle.oracle_multi.restype = [P,Z,I,P,I,P,I], I
    configure_full_abi(native, oracle)
    return native, oracle, dict(revision=PIN, hashes=hashes, commands=commands,
        adapter_sha256=digest(adapter), native_sha256=digest(NATIVE/'moe_strata_cpu.cpp'),
        configuration=CPU_CONFIG,
        extracted_functions=EXTRACTED_FUNCTIONS,
        scope='pinned singleton GGML IQ GU/IQ4_NL; AVX2 legacy Q2 ActQ; no runtime integration')


class GGMLQ2:
    """The actual selected native GGML quantizer/dot, no Python dequantization."""
    def __init__(self, path):
        self.lib = C.CDLL(str(path))
        self.lib.ggml_cpu_init.argtypes, self.lib.ggml_cpu_init.restype = [], None
        self.lib.ggml_cpu_init()
        self.quant = self.lib.quantize_row_q8_0
        self.quant.argtypes, self.quant.restype = [C.c_void_p,C.c_void_p,C.c_int64], None
        self.dot = self.lib.ggml_vec_dot_q2_0_q8_0
        self.dot.argtypes = [C.c_int,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,
                             C.c_void_p,C.c_size_t,C.c_int]
        self.dot.restype = None
        self.provenance = dict(path=str(path.resolve()), sha256=digest(path), threads=1)


class Callbacks(C.Structure):
    _fields_ = [('get_traits', C.c_void_p)]


class Matrix(C.Structure):
    _fields_ = [('data',C.c_void_p),('bytes',C.c_size_t),('stride',C.c_size_t),('type',C.c_int)]


class Expert(C.Structure):
    _fields_ = [('gate',Matrix),('up',Matrix),('down',Matrix)]


class Result(C.Structure):
    _fields_ = [(name,C.c_void_p) for name in ('gate','up','hidden','out')] + [
        ('ff_capacity',C.c_size_t),('out_capacity',C.c_size_t),
        ('hidden_quant',C.c_void_p),('hidden_quant_bytes',C.c_size_t),
        ('q2_scale',C.c_void_p),('q2_sum',C.c_void_p),('q2_hx',C.c_void_p),('q2_chunks',C.c_size_t)]


def configure_full_abi(native, oracle):
    args = [C.POINTER(Callbacks),C.c_int,C.POINTER(Expert),C.c_void_p,
            C.c_void_p,C.c_size_t,C.POINTER(Result)]
    native.ml_strata_cpu_experts.argtypes = oracle.oracle_cpu_experts.argtypes = args
    native.ml_strata_cpu_experts.restype = oracle.oracle_cpu_experts.restype = C.c_int
    oracle.oracle_cpu_configure.argtypes = [C.c_void_p]*4
    oracle.oracle_cpu_configure.restype = None
    oracle.oracle_cpu_counts.argtypes, oracle.oracle_cpu_counts.restype = [C.c_void_p,C.c_int], None
    oracle.oracle_cpu_window.argtypes = [C.c_int,C.POINTER(Expert),C.c_void_p,C.c_void_p,C.POINTER(Result)]
    oracle.oracle_cpu_window.restype = C.c_int


def configure_callbacks(oracle, ggml):
    lib = ggml.lib
    lib.ggml_get_type_traits_cpu.argtypes = [C.c_int]
    lib.ggml_get_type_traits_cpu.restype = C.c_void_p
    lib.ggml_row_size.argtypes, lib.ggml_row_size.restype = [C.c_int,C.c_int64], C.c_size_t
    lib.ggml_blck_size.argtypes, lib.ggml_blck_size.restype = [C.c_int], C.c_int64
    addresses = [C.cast(getattr(lib,name),C.c_void_p).value for name in (
        'ggml_get_type_traits_cpu','ggml_row_size','ggml_blck_size','ggml_cpu_init')]
    oracle.oracle_cpu_configure(*addresses)
    return Callbacks(addresses[0])


CPU_CONFIG = {
    'STRATA_NO_IQ512': '1', 'STRATA_NO_IQ256': '1', 'STRATA_NO_IQ128': '1',
    'STRATA_NO_IQ512X1': '1', 'STRATA_NO_IQ4XS512': '1',
    'STRATA_CPU_IQ_ALL_EXACT1': '0', 'STRATA_IQ_MT_MIN': '99',
    'STRATA_IQ512_FUSED_MAX': '0', 'STRATA_NO_IQ4NL': '1',
    'STRATA_NO_Q8K_AVX2': '1', 'STRATA_NO_Q8K_AVX1': '1',
    'STRATA_KQ256': '0', 'STRATA_NO_NVFP4_512': '1', 'STRATA_NO_NVFP4_256': '1',
    'STRATA_Q2_BITPLANE': '0', 'STRATA_CPU_YMM': '1',
}
EXTRACTED_FUNCTIONS = (
    'traits', 'tq_rows_own', 'init_once', 'iq512_supported', 'iq256_supported',
    'native_fmt', 'q8k_avx2', 'q8k_avx1', 'native_quant_act', 'native_quant_h',
    'native_gu_mt_min', 'native_gu_rows_impl', 'native_down_rows_impl',
    'native_gu_rows', 'native_down_rows',
)


def extract_function(source, name, template=False):
    """Whole original function, ignoring braces in comments/string literals."""
    match = re.search(r'^.*\b' + name + r'\([^;]*?\)\s*(?:noexcept\s*)?\{', source, re.M)
    assert match, name
    lo, brace = match.start(), match.end()-1
    if template:
        lo = source.rfind('template <NativeArithmetic Arithmetic>',0,lo)
        assert lo >= 0
    depth = 0
    tokens = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27|[{}]',re.S)
    for token in tokens.finditer(source,brace):
        if token.group() == '{':
            depth += 1
        elif token.group() == '}':
            depth -= 1
            if depth == 0:
                return source[lo:token.end()] + '\n'
    raise AssertionError(name)


def native_reference_code():
    source = (TREE/'src/kernels/cpu/native_expert.cpp').read_text()
    layout = (TREE/'src/kernels/cpu/expert_layout.cpp').read_text()
    # These are fail-fast link stubs for branches disabled by CPU_CONFIG or for
    # unsupported formats. They contain NO fallback arithmetic. Reaching one aborts.
    unavailable = (
        'iq4nl_reference_ok iq512_reference_ok x512_one_ok iq512f_ok q50_512_ok '
        'iq256_gather_setting cpu_gather_fast iq512_gather_on '
        'iq256_gu_rows_exact_one iq512x_rows iq512_reference_gu_rows '
        'iq512f_supported iq512_fused_gu_rows kq256_gu_rows '
        'tq_isa tq_gu_rows iq512_gu_rows iq256_gu_rows iq128_supported iq128_gu_rows '
        'nvfp4_512_fits nvfp4_512_gu_rows nvfp4_256_fits nvfp4_256_gu_rows '
        'tq_rows kq256_rows q50_512_down_rows iq4nl256_down_rows iq4nl_reference_rows '
        'iq128_down_supported iq128_down_rows nvfp4_512_rows nvfp4_256_rows '
        'q8k_quant_avx2 q8k_quant_avx1 hadamard_rotate act_dump_record '
        'tq_kernels_enabled tq_block_bytes'
    ).split()
    code = '\n/*\n' + (TREE/'LICENSE').read_text() + '\n*/\n'
    code += '#include "' + str(NATIVE/'moe_strata_cpu.h') + '"\n'
    code += r'''
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <algorithm>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>
using ggml_type = int;
using ggml_vec_dot_t = MLCPUDot;
using ggml_type_traits_cpu = MLCPUTypeTraits;
constexpr int GGML_TYPE_Q8_0=8,GGML_TYPE_Q8_K=15,GGML_TYPE_COUNT=43;
namespace {
MLCPUGetTraits original_traits=nullptr;
size_t (*original_row_size)(int,int64_t)=nullptr;
int64_t (*original_block_size)(int)=nullptr;
void (*original_init)()=nullptr;
MLCPUTypeTraits proxy_traits[43];
uint64_t calls[10]={};
MLCPUResult* spy_results=nullptr;
int spy_nt=1,spy_index=0;
bool spy_gu=false;
[[noreturn]] void unavailable_kernel() { std::fputs("disabled CPU reference branch reached\n",stderr); std::abort(); }
template<int T> void spy_dot(int n,float* out,size_t bs,const void* w,size_t bx,
                             const void* x,size_t by,int nr) {
    original_traits(T)->vec_dot(n,out,bs,w,bx,x,by,nr);
    if (spy_gu) {
        ++calls[7];
        int r=spy_index/(2*spy_nt), t=(spy_index/2)%spy_nt;
        if (spy_index%2) spy_results[t].up[r]=*out;
        else spy_results[t].gate[r]=*out;
        ++spy_index;
    } else ++calls[8];
}
template<int T> void spy_quant(const float* x,void* dst,int64_t n) {
    ++calls[9]; original_traits(T)->from_float(x,dst,n);
}
const ggml_type_traits_cpu* ggml_get_type_traits_cpu(int t) {
    if(t<0 || t>=43) unavailable_kernel();
    proxy_traits[t]=*original_traits(t);
    switch(t) {
        case 18:proxy_traits[t].vec_dot=spy_dot<18>;break;
        case 21:proxy_traits[t].vec_dot=spy_dot<21>;break;
        case 22:proxy_traits[t].vec_dot=spy_dot<22>;break;
        case 23:proxy_traits[t].vec_dot=spy_dot<23>;break;
        case 20:proxy_traits[t].vec_dot=spy_dot<20>;break;
        case 42:proxy_traits[t].vec_dot=spy_dot<42>;break;
        case 8:proxy_traits[t].from_float=spy_quant<8>;break;
        case 15:proxy_traits[t].from_float=spy_quant<15>;break;
    }
    return &proxy_traits[t];
}
void ggml_cpu_init() { original_init(); }
size_t ggml_row_size(int t,int64_t n) { return original_row_size(t,n); }
int64_t ggml_blck_size(int t) { return original_block_size(t); }
bool ggml_cpu_has_avx2() { return caps().avx2; }
bool ggml_cpu_has_fma() { return caps().avx2; }
bool ggml_cpu_has_avx512() { return false; }
}
namespace strata::kernels::cpu {
// Explicit AVX2/no-ZMM fixture tier. Actual AVX2 safety is checked before calls.
bool cpu_avx2_ok() { return caps().avx2; }
bool cpu_avx1_ok() { return false; }
bool cpu_avx512_ok() { return false; }
bool cpu_vnni_ok() { return false; }
bool q2_rows_512_ok() { return false; }
int iq256_gather_setting() { unavailable_kernel(); }
bool cpu_gather_fast() { unavailable_kernel(); }
constexpr int kTqBlock=256;
bool tq_supported(int t) {
    if(t==18 || t==21 || t==22 || t==23 || t==20 || t==42) return false;
    unavailable_kernel();
}
struct DisabledDump { bool on=false; };
DisabledDump& act_dump() { static DisabledDump d; return d; }
'''
    for name in unavailable:
        code += f'template<class... A> bool {name}(A...) {{ unavailable_kernel(); }}\n'
    # Declared by expert.hpp, so these stubs must retain their exact signatures.
    for name in ('q2_0_gguf_rows_multi','q2_0_gguf_rows_multi_avx1'):
        code += f'void {name}(const uint8_t*,size_t,int,const ActQ* const*,int,float* const*,int,int) {{ unavailable_kernel(); }}\n'
    for name in ('act_quant_q8_1','act_quant_q8_1_avx1'):
        code += f'void {name}(const float*,int,ActQ&) {{ unavailable_kernel(); }}\n'
    for name in EXTRACTED_FUNCTIONS:
        code += extract_function(source,name,template=name.endswith('_impl'))
    for name in ('q2_rows_any','act_quant_any'):
        code += extract_function(layout,name)
    code += r'''
} // strata::kernels::cpu
API void oracle_cpu_configure(MLCPUGetTraits tr,size_t(*row)(int,int64_t),
                              int64_t(*block)(int),void(*init)()) {
    original_traits=tr;original_row_size=row;original_block_size=block;original_init=init;
}
API void oracle_cpu_counts(uint64_t* dst,int reset) {
    std::memcpy(dst,calls,sizeof calls);
    if(reset) std::memset(calls,0,sizeof calls);
}
namespace {
int reference_group(const MLCPUExpert& e,int nt,const float* x,int xstride,
                    uint8_t* xq,int qstride,MLCPUResult* result) {
    sc::NativeFmt f; std::string error;
    ++calls[0];
    if(!sc::native_fmt(e.gate.type,e.down.type,2560,640,f,error)) return 1;
    std::vector<uint8_t> blob(f.bytes);
    for(int r=0;r<640;++r) {
        std::memcpy(blob.data()+r*f.gu_row,e.gate.data+r*e.gate.stride,f.gu_row);
        std::memcpy(blob.data()+f.up_off+r*f.gu_row,e.up.data+r*e.up.stride,f.gu_row);
    }
    for(int r=0;r<2560;++r)
        std::memcpy(blob.data()+f.down_off+r*f.d_row,e.down.data+r*e.down.stride,f.d_row);
    const void* ap[10]; float* hp[10]; float* op[10];
    for(int t=0;t<nt;++t) {
        ++calls[1];sc::native_quant_act(f,x+t*xstride,xq+t*qstride);
        ap[t]=xq+t*qstride;hp[t]=result[t].hidden;op[t]=result[t].out;
    }
    spy_gu=true;spy_results=result;spy_nt=nt;spy_index=0;
    ++calls[2];sc::native_gu_rows(f,blob.data(),ap,nt,hp,0,640);
    spy_gu=false;
    if(sc::q2_native_kernels(f.d_type)) {
        std::vector<sc::ActQ> acts(nt);
        const sc::ActQ* aq[10];
        for(int t=0;t<nt;++t) {
            ++calls[4];sc::act_quant_any(hp[t],640,acts[t]);aq[t]=&acts[t];
            std::memcpy(result[t].hidden_quant,acts[t].q,640);
            std::memcpy(result[t].q2_scale,acts[t].scale,20*sizeof(float));
            std::memcpy(result[t].q2_sum,acts[t].sum,20*sizeof(int32_t));
            std::memcpy(result[t].q2_hx,acts[t].hx,20*sizeof(float));
        }
        ++calls[6];sc::q2_rows_any(blob.data()+f.down_off,f.d_row,10,aq,nt,op,0,2560);
    } else {
        const void* hq[10];
        for(int t=0;t<nt;++t) {
            ++calls[3];sc::native_quant_h(f,hp[t],result[t].hidden_quant);
            hq[t]=result[t].hidden_quant;
        }
        ++calls[5];sc::native_down_rows(f,blob.data(),hq,nt,op,0,2560);
    }
    return 0;
}
}
API int oracle_cpu_experts(const MLCPUCallbacks* cb,int count,const MLCPUExpert* e,
                          const float* x,uint8_t* xq,size_t,MLCPUResult* result) {
    if(!cb || cb->get_traits!=original_traits || count<1 || count>10) return 1;
    for(int i=0;i<count;++i) {
        int status=reference_group(e[i],1,x,0,xq,0,result+i);
        if(status) return status;
    }
    return 0;
}
API int oracle_cpu_window(int nt,const MLCPUExpert* e,const float* x,
                         uint8_t* xq,MLCPUResult* result) {
    if(nt<1 || nt>10) return 1;
    return reference_group(*e,nt,x,2560,xq,2920,result);
}
'''
    return code
