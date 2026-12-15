"""Batch-one CUDA BF16 inference for the native Model D geometry."""

import os
from functools import lru_cache

import numpy as np

from .backend import is_bfloat16_dtype, xp
from .native_cuda_graph_decode import _module as base_module
from .ops.cublas_fp16_gemm import bf16_matmul_into, prepare_fp16_gemm_context
from .ops.inference_graph import CapturedArrayInference
from .ops.rmsnorm_inference import _get_fused_residual_rmsnorm_module
from .ops.rope import get_rope_cos_sin


def eligible(engine, state):
    # Direct inference need not install a process-wide training/runtime profile.
    if (engine.model_d_reference or os.getenv('MINI_LLM_MODEL_D_CUDA_GRAPH', '1') != '1'
            or os.getenv('MINI_LLM_FUSED_SWIGLU', '1').strip().lower() in ('0', 'off', 'false', 'no')
            or os.getenv('MINI_LLM_NATIVE_CUDA_GRAPH_DECODE') == '0'
            or state.batch_size != 1 or state.max_length > 65536 or xp.cuda.runtime.is_hip
            or not is_bfloat16_dtype(engine.dtype) or not engine.blocks):
        return False
    c = engine.config
    return ((c.d_model, c.n_q_heads, c.n_kv_heads, c.d_head, c.convolution_groups,
             c.convolution_projection_dim, c.convolution_window) == (1024, 16, 16, 64, 16, 16, 16)
            and all(b.attention.fused_decode and b.conv.triton
                    and b.attention._local_groups == ((0, 1, 4096), (1, 13, 512))
                    and b.attention.sparse_stride == 16 and b.attention.sparse_phases == (4, 9, 15)
                    for b in engine.blocks))


_SOURCE = r'''
#include <cuda_bf16.h>
typedef __nv_bfloat16 bf;

// Sixteen slots keep the current write disjoint from all 15 readers.
extern "C" __global__ void conv_step(const bf* x, const bf* qk, const bf* bias,
        const bf* temporal, bf* values, bf* keys, float* residual, const int* pos, float scale) {
    int g = blockIdx.x, t = threadIdx.x, j = t / 16, d = t % 16, p = *pos;
    int at = g * 16 + d, prev = (p - 1 - j) & 15;
    __shared__ float weights[16];
    float dot = 0.f;
    if (j < 15 && j < p)
        dot = float(qk[at]) * float(keys[prev * 256 + at]);
    #pragma unroll
    for (int s = 8; s; s >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, s, 16);
    if (!d) weights[j] = (j < 15 && j < p) ? tanhf(dot * .25f + float(bias[j*16+g])) : 0.f;
    if (t < 16) keys[(p & 15)*256 + at] = qk[256 + at];
    __syncthreads();
    if (t < 64) {
        int col = g*64 + t;
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 15; ++i)
            if (i < p) sum += weights[i] * float(values[((p-1-i)&15)*1024 + col])
                              * float(temporal[i*1024 + col]);
        values[(p&15)*1024 + col] = x[col];
        residual[col] += sum * scale;
    }
}

extern "C" __global__ void conv_seed(const bf* x, const bf* qk, bf* values, bf* keys, const int* length) {
    int p = *length - 1 - blockIdx.x, t = threadIdx.x;
    if (p < 0) return;
    keys[(p&15)*256 + t] = qk[p*512 + 256 + t];
    for (int d=t; d<1024; d+=256) values[(p&15)*1024 + d] = x[p*1024 + d];
}

// One long ring, twelve short rings, then three stride-16 stores. Each
// head has independent keys and values. Sparse rows are never overwritten.
__device__ int phase(int h) { return h == 13 ? 4 : h == 14 ? 9 : 15; }
__device__ int rows(int h, int length) {
    return h == 0 ? min(length,4096) : h < 13 ? min(length,512) : (length+15-phase(h))/16;
}
__device__ int base(int h, int sparse) {
    return h == 0 ? 0 : h < 13 ? 4096 + (h-1)*512 : 10240 + (h-13)*sparse;
}
__device__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
extern "C" __global__ void rotate_store(const bf* packed, const bf* cs, const bf* sn,
        bf* q, bf* k, bf* v, bf* keys, bf* values, const int* position, int sparse, int prompt) {
    int row = blockIdx.x, h = threadIdx.x / 32, lane = threadIdx.x & 31;
    int p = prompt ? row : *position, length = prompt ? *position : p + 1;
    int src = row*3072 + h*64 + 2*lane, dst = row*1024 + h*64 + 2*lane;
    float c = float(cs[p*32+lane]), s = float(sn[p*32+lane]);
    float a = float(packed[src]), b = float(packed[src+1]);
    q[dst] = bf(round_bf(a*c) - round_bf(b*s));
    q[dst+1] = bf(round_bf(a*s) + round_bf(b*c));
    a = float(packed[src+1024]); b = float(packed[src+1025]);
    bf k0 = bf(round_bf(a*c) - round_bf(b*s)), k1 = bf(round_bf(a*s) + round_bf(b*c));
    bf v0 = packed[src+2048], v1 = packed[src+2049];
    if (prompt) { k[dst]=k0; k[dst+1]=k1; v[dst]=v0; v[dst+1]=v1; }
    if (p >= length || (h < 13 ? p < length-rows(h,length) : (p&15) != phase(h))) return;
    int slot = h == 0 ? p&4095 : h < 13 ? p&511 : p/16;
    int off = (base(h,sparse)+slot)*64 + lane*2;
    keys[off]=k0; keys[off+1]=k1; values[off]=v0; values[off+1]=v1;
}

// Split long heads across SMs. Compute one 64-key partial per CTA and
// combine the partial softmax numerators with their original logit scales.
extern "C" __global__ void attend(const bf* q, const bf* keys, const bf* values,
        float* parts, const int* position, int sparse) {
    int h = blockIdx.y, start = blockIdx.x*64, n = rows(h,*position+1);
    if (start >= n) return;
    int t = threadIdx.x, lane = t&31, warp = t/32;
    int off = (base(h,sparse)+start)*64;
    float q0 = float(q[h*64+lane]), q1 = float(q[h*64+lane+32]);
    __shared__ float scores[64], reduction[2];
    #pragma unroll
    for (int i=warp; i<64; i+=8) {
        int col = off + i*64 + lane;
        float dot = 0.f;
        if (start+i<n) dot = q0*float(keys[col]) + q1*float(keys[col+32]);
        #pragma unroll
        for (int d=16; d; d>>=1) dot += __shfl_down_sync(0xffffffff, dot, d);
        if (!lane) scores[i] = start+i<n ? dot*.125f : -3.402823466e38f;
    }
    __syncthreads();
    float* part = parts + (h*64 + blockIdx.x)*66;
    if (warp == 0) {
        float a = scores[lane], b = scores[lane+32], m = fmaxf(a,b);
        for (int d=16; d; d>>=1) m = fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
        a = __expf(a-m); b = __expf(b-m);
        scores[lane] = a; scores[lane+32] = b;
        float sum = a+b;
        for (int d=16; d; d>>=1) sum += __shfl_down_sync(0xffffffff,sum,d);
        if (!lane) { part[64]=m; part[65]=sum; }
    }
    __syncthreads();
    __shared__ float partial[256];
    float acc = 0.f;
    #pragma unroll
    for (int i=t/64; i<64; i+=4)
        if (start+i<n) acc += scores[i]*float(values[off+i*64+(t&63)]);
    partial[t]=acc;
    __syncthreads();
    if (t<64) part[t] = (partial[t]+partial[64+t])+(partial[128+t]+partial[192+t]);
}
extern "C" __global__ void merge(const float* parts, bf* out, const int* position) {
    int h=blockIdx.x, t=threadIdx.x, n=(rows(h,*position+1)+63)/64;
    const float* p = parts + h*64*66;
    if (!n) { out[h*64+t]=bf(0.f); return; }
    __shared__ float weights[64];
    if (t<32) {
        float a = t<n ? p[t*66+64] : -3.402823466e38f;
        float b = t+32<n ? p[(t+32)*66+64] : -3.402823466e38f;
        float m = fmaxf(a,b);
        for (int d=16; d; d>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
        a=__expf(a-m); b=__expf(b-m);
        float sum = (t<n ? a*p[t*66+65] : 0.f) + (t+32<n ? b*p[(t+32)*66+65] : 0.f);
        for (int d=16; d; d>>=1) sum+=__shfl_xor_sync(0xffffffff,sum,d);
        weights[t]=a/sum; weights[t+32]=b/sum;
    }
    __syncthreads();
    float acc=0.f;
    for (int i=0; i<n; ++i) acc+=p[i*66+t]*weights[i];
    out[h*64+t]=bf(acc);
}
'''


@lru_cache(maxsize=4)
def _kernels(device):
    module = xp.RawModule(code=_SOURCE, options=('--std=c++17',))
    return {name: module.get_function(name) for name in
            ('conv_step', 'conv_seed', 'rotate_store', 'attend', 'merge')}


class ModelDCudaGraph:
    """One request's bounded histories, reusable across resets, never shared."""

    def __init__(self, engine, state):
        self.engine = engine
        self.stream = xp.cuda.get_current_stream()
        self.kernels = _kernels(xp.cuda.runtime.getDevice())
        self.base = base_module()
        self.rms = _get_fused_residual_rmsnorm_module()
        self.dtype = engine.embedding.W.data.dtype
        self.eps = np.float32(engine.config.rms_eps)
        self.sparse = np.int32((state.max_length + 15) // 16)
        layers = len(engine.blocks)
        self.h = xp.empty((layers, 16, 1024), dtype=self.dtype)
        self.ck = xp.empty((layers, 16, 256), dtype=self.dtype)
        self.k = xp.empty((layers, 10240 + 3*int(self.sparse), 64), dtype=self.dtype)
        self.v = xp.empty_like(self.k)
        self.cos, self.sin = get_rope_cos_sin(65536, 64, engine.config.rope_base, self.dtype)
        self.pos = xp.zeros(1, dtype=xp.int32)
        self.parts = xp.empty((16, 64, 66), dtype=xp.float32)
        self.logits = xp.empty((1, engine.vocab_size), dtype=self.dtype)
        self.last = xp.empty((1, 1024), dtype=self.dtype)
        self.prompts = {}
        self.decode = CapturedArrayInference(self._step, xp.zeros((1, 1), dtype=xp.int32), ())

    def _context(self):
        stream = xp.cuda.get_current_stream()
        if not stream.is_capturing():
            self.ctx = prepare_fp16_gemm_context(stream)

    def _linear(self, x, weight):
        x = x.reshape(-1, weight.shape[0])
        y = xp.empty((x.shape[0], weight.shape[1]), dtype=self.dtype)
        bf16_matmul_into(x, weight, y, context=self.ctx)
        return y

    def _norm(self, residual, gamma, branch=None, out=None):
        n = residual.shape[0]
        if out is None:
            out = xp.empty(residual.shape, dtype=self.dtype)
        if branch is None:
            self.rms.get_function('rmsnorm_f32_to_bf16')((n,), (256,), (
                residual, gamma, out, np.int32(n), np.int32(1024), self.eps))
        else:
            merged = xp.empty_like(residual)
            self.rms.get_function('residual_add_rmsnorm_f32_bf16')((n,), (256,), (
                residual, branch, gamma, merged, out, np.int32(n), np.int32(1024),
                np.float32(1), self.eps))
            residual = merged
        return residual, out

    def _ffn(self, x, ffn):
        if x.shape[0] > ffn.chunk_tokens:
            # Keep long prompts on the same inference-only SwiGLU path, bounded
            # by the configured tile size even without any training flags.
            result = xp.empty_like(x)
            for start in range(0, x.shape[0], ffn.chunk_tokens):
                tile = slice(start, start + ffn.chunk_tokens)
                result[tile] = self._ffn(x[tile], ffn)
            return result
        packed = self._linear(x, ffn.W_gate_up.data)
        # The gate/up halves are contiguous only for a single row.
        if x.shape[0] == 1:
            hidden = xp.empty((1, ffn.d_ff), dtype=self.dtype)
            self.base.get_function('swiglu_bf16')(((ffn.d_ff+255)//256,), (256,), (
                packed, packed[:, ffn.d_ff:], hidden, np.int32(ffn.d_ff)))
        else:
            from .ops.experts import _fused_packed_swiglu, _fused_swiglu_forward
            hidden = _fused_packed_swiglu(packed, inference=True)
            if hidden is None:
                hidden = _fused_swiglu_forward(*ffn._split(packed))
            if hidden is None:
                raise RuntimeError('Model D prompt capture requires fused BF16 SwiGLU')
        return self._linear(hidden, ffn.W_down.data)

    def _layer(self, i, block, residual, x, prompt, docs=None):
        n = x.shape[0]
        conv = block.conv
        qk = self._linear(x, conv.W_qk.data)
        if prompt:
            self.kernels['conv_seed']((15,), (256,), (x, qk, self.h[i], self.ck[i], self.pos))
            delta = conv._apply_projected(x[None], qk.reshape(1, n, 2, 16, 16), None, None)
            residual += delta[0]
        else:
            self.kernels['conv_step']((16,), (256,), (x, qk, conv.bias.data, conv.W_temporal.data,
                                                      self.h[i], self.ck[i],
                                                      residual, self.pos, np.float32(conv.value_scale)))
        residual, x = self._norm(residual, block.conv_ffn_norm.gamma.data)
        residual, x = self._norm(residual, block.norm1.gamma.data, self._ffn(x, block.conv_ffn))
        attn = block.attention
        packed = self._linear(x, attn.Wqkv.data)
        q = xp.empty((1, n, 16, 64), dtype=self.dtype)
        k, v = (xp.empty_like(q), xp.empty_like(q)) if prompt else (q, q)
        self.kernels['rotate_store']((n,), (512,), (packed, self.cos, self.sin, q, k, v,
                                                   self.k[i], self.v[i], self.pos, self.sparse, np.int32(prompt)))
        if prompt:
            context = attn._cuda_forward(q, k, v, docs)[0].astype(self.dtype)
        else:
            self.kernels['attend']((64, 16), (256,), (q, self.k[i], self.v[i], self.parts, self.pos, self.sparse))
            context = xp.empty_like(q)
            self.kernels['merge']((16,), (64,), (self.parts, context, self.pos))
        return self._norm(residual, block.norm2.gamma.data, self._linear(context, attn.Wo.data))

    def _body(self, residual, x, prompt, docs=None):
        blocks = self.engine.blocks
        for i, block in enumerate(blocks):
            residual, x = self._layer(i, block, residual, x, prompt, docs)
            if i + 1 == len(blocks):
                if prompt:
                    # Right padding is causal. Only the true last row feeds the LM head.
                    last = self.pos - 1
                    residual, x = residual[last], x[last]
                self._norm(residual, self.engine.final_norm.gamma, self._ffn(x, block.moe), self.last)
            else:
                residual, x = self._norm(residual, blocks[i+1].conv_norm.gamma.data, self._ffn(x, block.moe))
        bf16_matmul_into(self.last, self.engine.lm_head, self.logits, context=self.ctx)
        return self.logits

    def _step(self, ids, _):
        self._context()
        residual = xp.empty((1, 1024), dtype=xp.float32)
        x = xp.empty((1, 1024), dtype=self.dtype)
        self.base.get_function('embedding_rmsnorm_bf16')((1,), (256,), (
            ids, self.engine.embedding.W.data, self.engine.blocks[0].conv_norm.gamma.data,
            residual, x, np.int32(self.engine.vocab_size), np.int32(1024), self.eps))
        return self._body(residual, x, False)

    def _prompt(self, ids, _):
        self._context()
        residual = self.engine.embedding.W.data[ids[0]].astype(xp.float32)
        residual, x = self._norm(residual, self.engine.blocks[0].conv_norm.gamma.data)
        return self._body(residual, x, True, xp.zeros(ids.shape, dtype=xp.int32))

    def run(self, ids, state):
        if self.stream.ptr != xp.cuda.get_current_stream().ptr:
            raise ValueError('Model D graph state belongs to another CUDA stream')
        n = ids.shape[1]
        if state.length == 0 and n > 1:
            self.pos.fill(n)
            if n <= 512:
                bucket = 128 if n <= 128 else 512
                padded = xp.zeros((1, bucket), dtype=xp.int32)
                padded[:, :n] = ids
                if bucket not in self.prompts:
                    self.prompts[bucket] = CapturedArrayInference(
                        self._prompt, padded, (), pool_limit_bytes=128*1024**2)
                logits = self.prompts[bucket].forward(padded, ())
            else:
                logits = self._prompt(ids, ()).copy()
            state.length = n
        else:
            for offset in range(n):
                self.pos.fill(state.length)
                token = xp.ascontiguousarray(ids[:, offset:offset+1])
                logits = self.decode.forward(token, (), borrow_output=offset+1 < n)
                state.length += 1
            state._cuda_graph_decode_count = getattr(state, '_cuda_graph_decode_count', 0) + n
        self.engine.last_hidden = self.last.copy()
        return logits
