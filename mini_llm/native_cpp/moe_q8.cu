#include "moe_q8.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {
#include "moe_formats.cuh"
#include "moe_q8_formats.cuh"

// Q8_1 codec adapted from own ops/q8_1_gpu.py (Strata/GGML MIT notice
// retained in moe_q8_formats.cuh). Ordinary IEEE division, not fast math.
struct Q8 { half d, s; signed char qs[32]; };
static_assert(sizeof(Q8) == 36, "Q8_1 layout");
__device__ float bounded(float v) {
    return fabsf(v) > 65504.f ? copysignf(65504.f, v) : v;
}
__device__ float checked(float v, int* status) {
    if (!isfinite(v)) { atomicOr(status, 1); return 0.f; }
    return v;
}
__device__ void store_q8(float v, Q8* out, int i) {
    float a = fabsf(v), s = v;
    #pragma unroll
    for (int o = 16; o; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    float d = bounded(a / 127.f);
    float q = a == 0.f ? 0.f : roundf(v / d);
    out[i/32].qs[i%32] = (signed char)(q > 127.f ? 127.f : q < -127.f ? -127.f : q);
    if (!(i%32)) { out[i/32].d = __float2half_rn(bounded(d)); out[i/32].s = __float2half_rn(bounded(s)); }
}
__global__ void quant_input(const float* x, Q8* out, int* status) {
    int i = blockIdx.x*256 + threadIdx.x;
    if (i < 2560) store_q8(checked(x[i], status), out, i);
}
__device__ bool matrix_ok(const MLMoeMatrix& m, bool down) {
    int qk = down ? (m.type == 20 ? 32 : 64) : 256;
    int qb = down ? 18 : m.type == 18 ? 98 : m.type == 21 ? 110 : m.type == 22 ? 82 : 136;
    bool type = down ? (m.type == 20 || m.type == 42) :
        (m.type == 18 || m.type == 21 || m.type == 22 || m.type == 23);
    return type && m.data && !((uintptr_t)m.data & 1) && !m.reserved &&
        !(m.row_bytes & 1) && m.row_bytes >= uint64_t((down ? 640 : 2560)/qk*qb) &&
        m.row_bytes <= uint64_t(512*1024*1024)/(down ? 2560 : 640);
}
// Uniform for each block: validate before dereferencing expert/residency.
__device__ bool active(const MLMoeExpert* experts, const int* resident,
                       const int* ids, int count, int slot, int* status) {
    int prev = -1;
    for (int j = 0; j < count; ++j) {
        int id = ids[j];
        if (id <= prev || id >= 512) { atomicOr(status, 2); return false; }
        prev = id;
    }
    int id = ids[slot], r = resident[id];
    if (r == 0) return false;
    if (r != 1) { atomicOr(status, 2); return false; }
    const MLMoeExpert& e = experts[id];
    if (!matrix_ok(e.gate, false) || !matrix_ok(e.up, false) ||
        !matrix_ok(e.down, true) || e.gate.type != e.up.type) {
        atomicOr(status, 2); return false;
    }
    return true;
}
// Preserve the original grouped two-half tree, including lane-strided FMA.
template<int F> __device__ float gu_dot(const unsigned char* w, const unsigned char* q, int t) {
    float s = 0.f, s16 = 0.f;
    for (int p = t; p < 80; p += 32) s += part<F>(w, q, p);
    for (int p = t+16; p < 64; p += 32) s16 += part<F>(w, q, p);
    s = __fadd_rn(s, s16);
    #pragma unroll
    for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}
template<int F> __device__ void gu_pair(const MLMoeExpert& e, const unsigned char* q,
                                        int row, int t, float& g, float& u) {
    g = gu_dot<F>((const unsigned char*)e.gate.data + row*e.gate.row_bytes, q, t);
    u = gu_dot<F>((const unsigned char*)e.up.data + row*e.up.row_bytes, q, t);
}
__global__ void gate_up(const MLMoeExpert* experts, const int* resident, const int* ids,
                        int count, const unsigned char* q, float* gate, float* up,
                        float* hidden, int* status) {
    int slot = blockIdx.y;
    if (!active(experts, resident, ids, count, slot, status)) return;
    const MLMoeExpert& e = experts[ids[slot]];
    int row = blockIdx.x*16 + (threadIdx.x >> 4), t = threadIdx.x & 15;
    float g, u;
    switch (e.gate.type) {
        case 22: gu_pair<0>(e,q,row,t,g,u); break;
        case 21: gu_pair<1>(e,q,row,t,g,u); break;
        case 18: gu_pair<2>(e,q,row,t,g,u); break;
        default: gu_pair<4>(e,q,row,t,g,u); break;
    }
    if (!t) {
        int i = slot*640 + row;
        g = checked(g,status); u = checked(u,status);
        if (gate) gate[i] = g;
        if (up) up[i] = u;
        hidden[i] = checked(__fmul_rn(g/(1.f+__expf(-g)),u),status);
    }
}
__global__ void quant_hidden(const MLMoeExpert* experts, const int* resident, const int* ids,
                             int count, const float* h, Q8* q, int* status) {
    int slot = blockIdx.y;
    if (!active(experts,resident,ids,count,slot,status)) return;
    int i = blockIdx.x*256 + threadIdx.x;
    if (i < 640) store_q8(h[slot*640+i],q+slot*20,i);
}
template<int F> __device__ float down_dot(const unsigned char* w, const unsigned char* q, int t) {
    float s = 0.f, s16 = 0.f;
    if constexpr (F == 3) {
        for (int p=t; p<40; p+=32) s += part<F>(w,q,p);
        s16 += part<F>(w,q,t+16);
        s = __fadd_rn(s,s16);
        float s8=0.f, s24=0.f;
        s8 += part<F>(w,q,t+8); s24 += part<F>(w,q,t+24);
        s = __fadd_rn(s,__fadd_rn(s8,s24));
        #pragma unroll
        for (int o=4; o; o>>=1) s += __shfl_xor_sync(0xffffffffu,s,o);
    } else {
        s += part<F>(w,q,t);
        if (t<4) s16 += part<F>(w,q,t+16);
        s = __fadd_rn(s,s16);
        #pragma unroll
        for (int o=8; o; o>>=1) s += __shfl_xor_sync(0xffffffffu,s,o);
    }
    return s;
}
__global__ void down_rows(const MLMoeExpert* experts, const int* resident, const int* ids,
                          int count, const unsigned char* q, float* out, int* status) {
    int slot=blockIdx.y;
    if (!active(experts,resident,ids,count,slot,status)) return;
    const MLMoeMatrix& m=experts[ids[slot]].down;
    int width=m.type==20 ? 8 : 16;
    int row=blockIdx.x*16+threadIdx.x/width, t=threadIdx.x%width;
    // IQ4_NL uses half the block; keep complete warps for the shuffle mask.
    if (row>=blockIdx.x*16+16) return;
    const unsigned char* w=(const unsigned char*)m.data+row*m.row_bytes;
    float s=m.type==20 ? down_dot<3>(w,q+slot*720,t) : down_dot<5>(w,q+slot*720,t);
    if (!t) out[slot*2560+row]=checked(s,status);
}
bool aligned(const void* p) { return p && !((uintptr_t)p & 3); }
cudaError_t launch(cudaStream_t stream,int d,int f,int count,const MLMoeExpert* e,
                   const int* resident,const int* ids,const float* x,MLMoeQ8Workspace w,
                   float* gate,float* up,float* out,int* status) {
    if (d!=2560 || f!=640 || count<1 || count>10 || !aligned(e) || !aligned(resident) ||
        !aligned(ids) || !aligned(x) || !aligned(w.input_q8) || !aligned(w.hidden) ||
        !aligned(w.hidden_q8) || !aligned(out) || !aligned(status)) return cudaErrorInvalidValue;
    quant_input<<<10,256,0,stream>>>(x,(Q8*)w.input_q8,status);
    cudaError_t err=cudaGetLastError(); if (err!=cudaSuccess) return err;
    gate_up<<<dim3(40,count),256,0,stream>>>(e,resident,ids,count,(const unsigned char*)w.input_q8,gate,up,w.hidden,status);
    err=cudaGetLastError(); if (err!=cudaSuccess) return err;
    quant_hidden<<<dim3(3,count),256,0,stream>>>(e,resident,ids,count,w.hidden,(Q8*)w.hidden_q8,status);
    err=cudaGetLastError(); if (err!=cudaSuccess) return err;
    down_rows<<<dim3(160,count),256,0,stream>>>(e,resident,ids,count,(const unsigned char*)w.hidden_q8,out,status);
    return cudaGetLastError();
}
} // namespace
cudaError_t ml_moe_q8_launch(cudaStream_t stream,int d,int f,int count,
    const MLMoeExpert* e,const int* resident,const int* ids,const float* x,
    MLMoeQ8Workspace w,float* out,int* status) {
    return launch(stream,d,f,count,e,resident,ids,x,w,nullptr,nullptr,out,status);
}
cudaError_t ml_moe_q8_diagnostics_launch(cudaStream_t stream,int d,int f,int count,
    const MLMoeExpert* e,const int* resident,const int* ids,const float* x,
    MLMoeQ8Workspace w,float* gate,float* up,float* out,int* status) {
    if (!aligned(gate) || !aligned(up)) return cudaErrorInvalidValue;
    return launch(stream,d,f,count,e,resident,ids,x,w,gate,up,out,status);
}
