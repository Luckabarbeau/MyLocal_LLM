// Operational bodies ported from Strata 712fec6b4297c9cfd32ab43daaa2979a9aa01edf
// native_bf16.cu, native_router.cu, native_moe.cu; single-token SM120 only.
/*
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/
// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "moe_strata_control.h"
#include <cfloat>
#include <cstddef>
#include <initializer_list>

namespace {
constexpr int KU = 10;
__device__ __forceinline__ float f32_from_bf16(uint16_t h) { return __uint_as_float(uint32_t(h) << 16); }
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in) {
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if (t < 32) partials[t] = 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
__global__ void combine_k10_vec4(const float4* __restrict__ parts4, const float* __restrict__ weights,
                                 const float4* __restrict__ shared4, float4* __restrict__ output4,
                                 int64_t n4) {
    const int64_t tk = blockIdx.y;
    parts4 += tk * KU * n4;
    weights += tk * KU;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = __ldg(weights + 0);
    const float4 p0 = parts4[c4];
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        // the documented contract spelled out: the first product rounded, then one FMA per expert in order. Left to the
        // compiler's contraction, a build may fuse a different product (gfx1151: the float4 kernel then differed from the
        // scalar one, native_multi_parity)
        sum.x = __fmaf_rn(p.x, w, sum.x);
        sum.y = __fmaf_rn(p.y, w, sum.y);
        sum.z = __fmaf_rn(p.z, w, sum.z);
        sum.w = __fmaf_rn(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}

// Bit classification stays valid under --use_fast_math, including NaN/Inf.
__global__ void finite_f32(const float* p, int n, int* status) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (__float_as_uint(p[i]) & 0x7f800000u) == 0x7f800000u)
        atomicOr(status, 1);
}
__global__ void finite_bf16(const uint16_t* p, int n, int* status) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (p[i] & 0x7f80u) == 0x7f80u) atomicOr(status, 1);
}
struct Span { const void* p; size_t n; size_t alignment; };
bool valid(std::initializer_list<Span> spans) {
    for (const auto& a : spans) {
        const auto ap = reinterpret_cast<uintptr_t>(a.p);
        if (!ap || ap % a.alignment || a.n > UINTPTR_MAX - ap) return false;
    }
    for (auto a = spans.begin(); a != spans.end(); ++a)
        for (auto b = a + 1; b != spans.end(); ++b) {
            const auto ap = reinterpret_cast<uintptr_t>(a->p);
            const auto bp = reinterpret_cast<uintptr_t>(b->p);
            if (ap < bp + b->n && bp < ap + a->n) return false;
        }
    return true;
}
cudaError_t check(cudaStream_t s, const float* p, int n, int* status) {
    finite_f32<<<(n + 255) / 256,256,0,s>>>(p,n,status);
    return cudaGetLastError();
}
} // namespace

extern "C" cudaError_t ml_strata_router_projection_launch(cudaStream_t s,
    const float* x, const uint16_t* w, float* logits, int* status) {
    if (!s || !valid({{x,2560*4,8},{w,512*2560*2,4},
                     {logits,512*4,4},{status,4,4}})) return cudaErrorInvalidValue;
    auto e = check(s,x,2560,status); if (e != cudaSuccess) return e;
    finite_bf16<<<5120,256,0,s>>>(w,512*2560,status);
    e = cudaGetLastError(); if (e != cudaSuccess) return e;
    bf16_f32_mmvf_kernel<256><<<512,256,0,s>>>(x,w,logits,2560);
    e = cudaGetLastError(); if (e != cudaSuccess) return e;
    return check(s,logits,512,status);
}
extern "C" cudaError_t ml_strata_router_top10_launch(cudaStream_t s,
    const float* logits, int32_t* ids, float* weights, int* status) {
    if (!s || !valid({{logits,512*4,4},{ids,10*4,4},
                     {weights,10*4,4},{status,4,4}})) return cudaErrorInvalidValue;
    auto e = check(s,logits,512,status); if (e != cudaSuccess) return e;
    route<<<1,dim3(32,8),0,s>>>(logits,ids,weights);
    e = cudaGetLastError(); if (e != cudaSuccess) return e;
    return check(s,weights,10,status);
}
extern "C" cudaError_t ml_strata_moe_combine_launch(cudaStream_t s,
    const float* parts, const float* weights, const float* shared,
    float* output, int* status) {
    if (!s || !valid({{parts,10*2560*4,16},{weights,10*4,4},
        {shared,2560*4,16},{output,2560*4,16},{status,4,4}})) return cudaErrorInvalidValue;
    auto e = check(s,parts,10*2560,status); if (e != cudaSuccess) return e;
    e = check(s,weights,10,status); if (e != cudaSuccess) return e;
    e = check(s,shared,2560,status); if (e != cudaSuccess) return e;
    combine_k10_vec4<<<5,128,0,s>>>(reinterpret_cast<const float4*>(parts),weights,
        reinterpret_cast<const float4*>(shared),reinterpret_cast<float4*>(output),640);
    e = cudaGetLastError(); if (e != cudaSuccess) return e;
    return check(s,output,2560,status);
}
