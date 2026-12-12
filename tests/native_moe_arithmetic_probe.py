"""Test-only, bounded expert arithmetic diagnosis; never a runtime backend.

API: probe_expert(weights, x, *, ggml_library, workdir, shim=None) returns
CPU/GPU boundary arrays, GGML encoded activations, decoded weight samples,
controlled counterfactual arrays, and a JSON-safe ``metrics`` report.
``weights`` are three existing PackedGGUFWeight objects; x is one FP32 row.
Use build_probe(directory) once to amortize the test-only nvcc/g++ builds.
"""
from contextlib import ExitStack
import ctypes as C
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np

from mini_llm.native import Runtime
from mini_llm.ops.ggml_packed_cpu import GGMLPackedCPUExecutor, _FORMATS
from test_0201_gguf_store import write_gguf
from native_moe_primitives_harness import SHIM, MATRIX, EXPERT, descriptor

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'mini_llm/native_cpp'
BOUNDARIES = ('gate', 'up', 'swiglu', 'down')
GPU_EXTRA = r'''
// Same gate_up loop, decoder, explicit operations and warp tree as moe.cu.
// The hidden result is independently checked against actual gate_up below.
__global__ void arithmetic_gu(int d,int f,const MLMoeExpert* experts,
 const float* x,float* gate,float* up,float* hidden) {
 int pair=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
 if(pair>=10*f) return;
 MLMoeExpert e=experts[pair/f]; int row=pair%f;
 float g=0,u=0;
 for(int col=lane;col<d;col+=32) {
  float v=x[col];
  g=__fadd_rn(g,__fmul_rn(v,weight_at(e.gate,row,col)));
  u=__fadd_rn(u,__fmul_rn(v,weight_at(e.up,row,col)));
 }
 g=row_sum(g); u=row_sum(u);
 if(!lane) {
  gate[pair]=g; up[pair]=u;
  hidden[pair]=__fmul_rn(g/(1.0f+expf(-g)),u);
 }
}
extern "C" int arithmetic_gate(cudaStream_t s,int d,int f,
 const MLMoeExpert* e,const float* x,float* g,float* u,float* h) {
 arithmetic_gu<<<(10*f+3)/4,128,0,s>>>(d,f,e,x,g,u,h);
 return cudaGetLastError();
}
extern "C" int arithmetic_down(cudaStream_t s,int d,int f,
 const MLMoeExpert* e,const int* ids,const float* weights,const float* h,
 float* out,int* status) {
 down<<<(10*d+3)/4,128,0,s>>>(d,f,e,ids,weights,MLMoeMatrix{},h,out,status);
 return cudaGetLastError();
}
'''
CPU_SHIM = r'''
#include <cmath>
extern "C" void arithmetic_swiglu(int f,const float* g,const float* u,float* h) {
 for(int j=0;j<f;++j) h[j]=(g[j]/(1.0f+std::exp(-g[j])))*u[j];
}
'''


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_probe(directory):
    """Compile only temporary test shims, including unchanged production moe.cu."""
    import cupy as cp
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cu, cpp = directory / 'arithmetic.cu', directory / 'swiglu.cpp'
    cu.write_text(SHIM + GPU_EXTRA)
    cpp.write_text(CPU_SHIM)
    arch = cp.cuda.Device().compute_capability
    gpu_command = [shutil.which('nvcc'), '-std=c++17', '-O2', '--fmad=false',
                   '-shared', '-Xcompiler=-fPIC', '-arch=sm_' + arch,
                   '-I', str(NATIVE), str(NATIVE / 'qsa_projection.cu'),
                   str(cu), '-o', str(directory / 'gpu.so')]
    cpu_command = [shutil.which('g++'), '-O3', '-std=c++17', '-shared', '-fPIC',
                   '-ffp-contract=off', str(cpp), '-o', str(directory / 'cpu.so')]
    for command in (gpu_command, cpu_command):
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    gpu, cpu = C.CDLL(str(directory / 'gpu.so')), C.CDLL(str(directory / 'cpu.so'))
    P, I = C.c_void_p, C.c_int
    signatures = {
        'experts': [P, I, I] + [P]*8,
        'arithmetic_gate': [P, I, I] + [P]*5,
        'arithmetic_down': [P, I, I] + [P]*6,
        'decode_probe': [P, P, I, I, P],
    }
    for name, signature in signatures.items():
        fn = getattr(gpu, name)
        fn.argtypes, fn.restype = signature, I
    cpu.arithmetic_swiglu.argtypes = [I, P, P, P]
    cpu.arithmetic_swiglu.restype = None
    return dict(gpu=gpu, cpu=cpu, build_commands=[gpu_command, cpu_command],
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
                               (NATIVE / 'moe.cu', NATIVE / 'moe_formats.cuh',
                                ROOT / 'mini_llm/ops/ggml_packed_cpu.cpp')},
                shim_sha256=hashlib.sha256((SHIM+GPU_EXTRA+CPU_SHIM).encode()).hexdigest())


def errors(actual, reference):
    """No tolerance: count differences and report their actual magnitudes."""
    a, b = np.asarray(actual), np.asarray(reference)
    assert a.shape == b.shape and a.dtype == b.dtype
    assert np.isfinite(a).all() and np.isfinite(b).all()
    delta = a.astype(np.float64) - b.astype(np.float64)
    different = np.flatnonzero((a != b).ravel())
    first = None
    if len(different):
        i = int(different[0])
        av, bv = float(a.ravel()[i]), float(b.ravel()[i])
        first = dict(flat_index=i, actual=av, reference=bv,
                     absolute_error=abs(av-bv),
                     relative_error=abs(av-bv)/abs(bv) if bv else None)
    return dict(dtype=str(a.dtype), shape=list(a.shape), tolerance=None,
                different=int(len(different)), first_difference=first,
                max_absolute=float(np.max(np.abs(delta), initial=0)),
                rms=float(np.sqrt(np.mean(delta*delta))),
                relative_l2=float(np.linalg.norm(delta)/max(np.linalg.norm(b.astype(np.float64)), 1e-300)))


def _row_symbol(lib, name):
    # Resolve via libggml-cpu and its pinned DT_NEEDED dependencies. Missing
    # activation dequantizers are an error, not a homemade reconstruction path.
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = [C.c_void_p, C.c_void_p, C.c_int64], None
    return fn


def quantized_activation(lib, x, suffix):
    """Actual pinned quantize/dequantize symbols; parse bytes without alternate rounding."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    k = x.size
    qk, qb = (256, 292) if suffix == 'q8_K' else (32, 34)
    assert k % qk == 0
    encoded = np.zeros((k//qk, qb), np.uint8)
    quantize = _row_symbol(lib, 'quantize_row_' + suffix)
    dequantize = _row_symbol(lib, 'dequantize_row_' + suffix)
    quantize(x.ctypes.data, encoded.ctypes.data, k)
    repeated = np.zeros_like(encoded)
    quantize(x.ctypes.data, repeated.ctypes.data, k)
    np.testing.assert_array_equal(encoded, repeated)
    reconstructed = np.empty_like(x)
    dequantize(encoded.ctypes.data, reconstructed.ctypes.data, k)
    if suffix == 'q8_K':
        scales = encoded[:, :4].copy().view('<f4').reshape(-1)
        codes = encoded[:, 4:260].copy().view(np.int8)
        bsums = encoded[:, 260:].copy().view('<i2')
        np.testing.assert_array_equal(bsums, codes.reshape(-1,16,16).sum(axis=2, dtype=np.int16))
    else:
        scales = encoded[:, :2].copy().view('<f2').reshape(-1)
        codes = encoded[:, 2:].copy().view(np.int8)
        bsums = None
    # Validate the field interpretation against the actual dequantizer output.
    np.testing.assert_array_equal(reconstructed.ravel(),
        (scales.astype(np.float32)[:, None]*codes.astype(np.float32)).ravel())
    return dict(format=suffix, encoded=encoded, scales=scales, codes=codes,
                bsums=bsums, reconstructed=reconstructed,
                quantize_symbol='quantize_row_'+suffix,
                dequantize_symbol='dequantize_row_'+suffix)


def _native_cpu(weights, x, executor, directory):
    tensors, offset = [], 0
    for key, w in zip(('gate','up','down'), weights):
        offset = (offset+31)//32*32
        tensors.append((key, tuple(reversed(w.shape)), _FORMATS[w.quant_type][0],
                        offset, w.data.tobytes()))
        offset += w.nbytes
    path = Path(directory) / 'one-expert.gguf'
    write_gguf(path, tensors)
    f, d = weights[0].shape
    runtime = Runtime()
    with ExitStack() as stack:
        engine = stack.enter_context(runtime.engine())
        pool = stack.enter_context(engine.cpu_experts(d_model=d, d_ff=f, threads=1,
            capacity=1, bridge_library=executor.provenance['bridge_path'],
            ggml_library=executor.provenance['library_path']))
        store = stack.enter_context(runtime.gguf(path))
        leases = [stack.enter_context(store.lease(k)) for k in ('gate','up','down')]
        index = pool.register(*leases)
        with pool.submit(x, [index]) as job:
            job.wait()
            return job.readback_for_test().copy(), runtime._lib._name


def probe_expert(weights, x, *, ggml_library, workdir, shim=None):
    """Expose raw arrays as well as metrics; only one expert's packed storage on GPU.

    Ten descriptors alias the identical immutable payload, exercising the actual
    ten-slot gate_up/down kernels. No router/full model allocations are needed.
    Counterfactuals are explicitly NOT production GPU activation quantization.
    """
    import cupy as cp
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    shim = build_probe(workdir) if shim is None else shim
    x = np.ascontiguousarray(x)
    f, d = weights[0].shape
    assert x.dtype == np.float32 and x.shape == (1,d)
    assert weights[1].shape == (f,d) and weights[2].shape == (d,f)
    executor = GGMLPackedCPUExecutor(ggml_library, q2_simd=False, iq3_gather=False,
        iq4_vnni=False, iq3xxs_gather=False, iq3xxs_pair=False, iq2_gather=False,
        q2_rows=False, q2_rows_exact=False)
    gate, up = (executor.linear(x,w) for w in weights[:2])

    def cpu_hidden(g,u):
        h = np.empty_like(g)
        shim['cpu'].arithmetic_swiglu(f,g.ctypes.data,u.ctypes.data,h.ctypes.data)
        return h

    hidden = cpu_hidden(gate,up)
    cpu = dict(gate=gate, up=up, swiglu=hidden, down=executor.linear(hidden,weights[2]))
    single = executor.expert(x,weights)
    native, native_path = _native_cpu(weights,x,executor,workdir)
    np.testing.assert_array_equal(cpu['down'],single)
    np.testing.assert_array_equal(cpu['down'],native)
    qx = quantized_activation(executor._ggml,x,'q8_K')
    qh = quantized_activation(executor._ggml,hidden,'q8_0')
    # Gate and up in ACTUAL_TRIPLES share a quantizer, not a GPU encoding.
    qu = quantized_activation(executor._ggml,x,'q8_K')
    np.testing.assert_array_equal(qx['encoded'],qu['encoded'])

    record, owners = descriptor(weights)
    table = cp.asarray(np.repeat(record,10).view(np.uint8))
    ids, routes = cp.arange(10,dtype=cp.int32), cp.ones(10,cp.float32)
    status = cp.zeros(1,cp.int32)
    stream = cp.cuda.get_current_stream()
    lib = shim['gpu']

    def call(name,*args):
        rc = getattr(lib,name)(stream.ptr,*args)
        assert rc == 0, (name,rc)

    def gpu_boundaries(input_):
        xd = cp.asarray(input_)
        g,u,h = (cp.empty((10,f),cp.float32) for _ in range(3))
        actual_h = cp.empty_like(h)
        terms,out = cp.empty((10,d),cp.float32),cp.empty(d,cp.float32)
        call('arithmetic_gate',d,f,table.data.ptr,xd.data.ptr,g.data.ptr,u.data.ptr,h.data.ptr)
        call('experts',d,f,table.data.ptr,ids.data.ptr,routes.data.ptr,xd.data.ptr,
             actual_h.data.ptr,terms.data.ptr,out.data.ptr,status.data.ptr)
        result = {k:a.get() for k,a in zip(BOUNDARIES,(g,u,actual_h,terms))}
        np.testing.assert_array_equal(h.get(),result['swiglu'])
        for a in result.values():
            np.testing.assert_array_equal(a,np.repeat(a[:1],10,axis=0))
        assert int(status.get()[0]) == 0
        return {k:a[:1].copy() for k,a in result.items()}

    def gpu_down(h):
        hd = cp.asarray(np.repeat(h,10,axis=0))
        out = cp.empty((10,d),cp.float32)
        call('arithmetic_down',d,f,table.data.ptr,ids.data.ptr,routes.data.ptr,
             hd.data.ptr,out.data.ptr,status.data.ptr)
        result = out.get()
        assert int(status.get()[0]) == 0
        np.testing.assert_array_equal(result,np.repeat(result[:1],10,axis=0))
        return result[:1].copy()

    gpu = gpu_boundaries(x)
    gpu_qx = gpu_boundaries(qx['reconstructed'])
    gpu_cpu_h = gpu_down(hidden)
    gpu_qh = gpu_down(qh['reconstructed'])
    decoder, decoder_metrics = {}, {}
    for key,w in zip(('gate','up','down'),weights):
        # Three complete selected rows, bounded even at production dimensions.
        rows = [0,w.shape[0]//2,w.shape[0]-1]
        selected = []
        symbol = 'dequantize_row_'+w.quant_type.lower()
        try:
            decode = _row_symbol(executor._ggml,symbol)
            reference = np.empty((len(rows),w.shape[1]),np.float32)
            for i,r in enumerate(rows):
                decode(w.data.ctypes.data+r*(w.nbytes//w.shape[0]),
                       reference[i].ctypes.data,w.shape[1])
            source = symbol
        except AttributeError:
            reference = w.dequantize_reference()[rows]
            source = 'unchanged PackedGGUFWeight.dequantize_reference (symbol unavailable)'
        for r in rows:
            m = np.array(record[key][0],dtype=MATRIX)
            m['data'] = int(m['data'])+r*int(m['row_bytes'])
            output = cp.empty((1,w.shape[1]),cp.float32)
            call('decode_probe',m.ctypes.data,1,w.shape[1],output.data.ptr)
            selected.append(output.get()[0])
        decoded = np.array(selected,np.float32)
        decoder[key] = dict(rows=rows,gpu=decoded,reference=reference)
        decoder_metrics[key] = dict(rows=rows,reference=source,**errors(decoded,reference))

    comparisons = {k:errors(cpu[k],gpu[k]) for k in BOUNDARIES}
    controls = {}
    for k in ('gate','up'):
        controls[k] = {
            'activation_quantization_effect_gpu_qx_vs_gpu_x': errors(gpu_qx[k],gpu[k]),
            'residual_cpu_vs_gpu_qx': errors(cpu[k],gpu_qx[k]),
        }
    controls['swiglu'] = {
        'cpu_expression_on_gpu_gate_up_vs_gpu_hidden': errors(cpu_hidden(gpu['gate'],gpu['up']),gpu['swiglu']),
        'cpu_expression_on_gpu_qx_gate_up_vs_gpu_qx_hidden': errors(cpu_hidden(gpu_qx['gate'],gpu_qx['up']),gpu_qx['swiglu']),
    }
    controls['down'] = {
        'hidden_path_effect_gpu_cpu_hidden_vs_gpu_hidden': errors(gpu_cpu_h,gpu['down']),
        'activation_quantization_effect_gpu_qh_vs_gpu_cpu_hidden': errors(gpu_qh,gpu_cpu_h),
        'residual_cpu_vs_gpu_qh': errors(cpu['down'],gpu_qh),
    }
    metrics = dict(formats=[w.quant_type for w in weights],dimensions=dict(d=d,f=f),
        packed_sha256=[hashlib.sha256(w.data.tobytes()).hexdigest() for w in weights],
        input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        cpu_gpu=comparisons, controlled=controls, weight_decoder=decoder_metrics,
        first_differing_boundary=next((k for k in BOUNDARIES if comparisons[k]['different']),None),
        earliest_mechanism='CPU activation Q8_K quantization; GPU input remains FP32',
        within_path=dict(cpu_decomposition_vs_single_expert=errors(cpu['down'],single),
                         cpu_decomposition_vs_native_pool=errors(cpu['down'],native),
                         gpu_probe_hidden_vs_actual_gate_up='array_equal, all ten slots, original and reconstructed Q8 input',
                         repeated_slot_outputs='array_equal'),
        activation_quantization=dict(
            gpu=dict(status='N/A',encoded_bytes=None,scales=None,
                     reason='Production moe.cu consumes FP32 x/hidden; no GPU activation quantizer or Q8 byte equivalence exists'),
            cpu_input=dict(format='q8_K',bytes=int(qx['encoded'].nbytes),
                           reconstruction_error=errors(qx['reconstructed'],x),
                           quantizer=qx['quantize_symbol'],dequantizer=qx['dequantize_symbol'],
                           scale_dtype=str(qx['scales'].dtype),codes_dtype=str(qx['codes'].dtype),bsums_dtype=str(qx['bsums'].dtype)),
            cpu_hidden=dict(format='q8_0',bytes=int(qh['encoded'].nbytes),
                            reconstruction_error=errors(qh['reconstructed'],hidden),
                            quantizer=qh['quantize_symbol'],dequantizer=qh['dequantize_symbol'],
                            scale_dtype=str(qh['scales'].dtype),codes_dtype=str(qh['codes'].dtype))),
        attribution_limit='Residual includes integer-dot scaling/rounding and FP32 reduction order; not claimed to be reduction alone. Decoder agreement is measured on selected rows only.',
        provenance=dict(ggml=executor.provenance,native_library=native_path,
                        native_sha256=sha256(native_path),gpu_device=int(cp.cuda.Device().id)),
        gpu_pool_total_bytes=int(cp.get_default_memory_pool().total_bytes()))
    assert metrics['gpu_pool_total_bytes'] < 512*2**20
    return dict(cpu=cpu,gpu=gpu,activation_q8=dict(gate=qx,up=qu,down=qh),
                weight_decoder=decoder,counterfactual=dict(gpu_reconstructed_x=gpu_qx,
                    gpu_cpu_hidden_down=gpu_cpu_h,gpu_reconstructed_cpu_hidden_down=gpu_qh),
                metrics=metrics)
