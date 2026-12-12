#include "moe_strata_shared.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#ifndef ML_STRATA_SHARED_FAST
#error Compile twice as documented in moe_strata_shared.h
#endif

// Split at a host launch boundary to preserve upstream per-TU math flags.
cudaError_t ml_strata_shared_fast(cudaStream_t, const MLStrataSharedWeights&,
                                  const float*, unsigned char*, int);
namespace {
#if ML_STRATA_SHARED_FAST
#include "moe_formats.cuh"
#include "moe_q8_formats.cuh"
// Reuse our integer part bodies, NOT the grouped expert reduction. Native
// native_mmvq.cu:258,507,602,737,849 uses 128-thread K iteration followed by
// warp-ascending partials and a full XOR tree. k_part's scale/FMA expression is
// the native one; in particular affine K quants do not consume Q8_1.s.
struct Q8 { half d,s; signed char qs[32]; };
static_assert(sizeof(Q8)==36, "Q8_1 ABI");
__device__ float finite_half(float v) {
    return fabsf(v)>65504.f ? copysignf(65504.f,v) : v;
}
__global__ void quant(const float* x,Q8* y,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n) return;
    float v=x[i],a=fabsf(v),s=v;
    #pragma unroll
    for(int o=16;o;o>>=1) {
        a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,o));
        s+=__shfl_xor_sync(0xffffffff,s,o);
    }
    float d=finite_half(a/127.f);
    float q=a==0.f ? 0.f : roundf(v/d);
    y[i/32].qs[i%32]=(signed char)(q>127.f?127.f:q< -127.f?-127.f:q);
    if(!(i%32)) { y[i/32].d=__float2half(finite_half(d)); y[i/32].s=__float2half(finite_half(s)); }
}
template<int F> __global__ void mmvq(const unsigned char* w,const unsigned char* q,
                                     float* y,int k,int stride) {
    int t=threadIdx.x;
    float s=0.f;
    for(int p=t;p<n_parts<F>(k);p+=128) s+=part<F>(w+size_t(blockIdx.x)*stride,q,p);
    __shared__ float partial[3][32];
    if(t>=32) partial[t/32-1][t%32]=s;
    __syncthreads();
    if(t>=32) return;
    #pragma unroll
    for(int v=0;v<3;++v) s+=partial[v][t];
    #pragma unroll
    for(int o=16;o;o>>=1) s+=__shfl_xor_sync(0xffffffff,s,o);
    if(!t) y[blockIdx.x]=s;
}
__global__ void scalar(const float* x,const uint16_t* w,float* y) {
    int t=threadIdx.x;
    float s=0.f;
    for(int p=t;p<1280;p+=256) {
        uint32_t b=((const uint32_t*)w)[p];
        float2 v=((const float2*)x)[p];
        s=__fmaf_rn(__uint_as_float((b&65535u)<<16),v.x,s);
        s=__fmaf_rn(__uint_as_float(b&0xffff0000u),v.y,s);
    }
    #pragma unroll
    for(int o=16;o;o>>=1) s+=__shfl_xor_sync(0xffffffff,s,o);
    __shared__ float ps[32];
    if(t<32) ps[t]=0.f;
    __syncthreads();
    if(!(t%32)) ps[t/32]=s;
    __syncthreads();
    if(t<32) {
        s=ps[t];
        #pragma unroll
        for(int o=16;o;o>>=1) s+=__shfl_xor_sync(0xffffffff,s,o);
        if(!t) *y=s;
    }
}
void project(cudaStream_t s,MLStrataSharedMatrix m,const unsigned char* q,float* out,int k,int rows) {
    const auto* w=(const unsigned char*)m.data;
    int stride=int(m.bytes/rows);
    switch(m.type) {
        case 12: mmvq<6><<<rows,128,0,s>>>(w,q,out,k,stride); break;
        case 13: mmvq<7><<<rows,128,0,s>>>(w,q,out,k,stride); break;
        case 14: mmvq<8><<<rows,128,0,s>>>(w,q,out,k,stride); break;
        case 23: mmvq<4><<<rows,128,0,s>>>(w,q,out,k,stride); break;
        case 20: mmvq<3><<<rows,128,0,s>>>(w,q,out,k,stride); break;
        case 8: mmvq<9><<<rows,128,0,s>>>(w,q,out,k,stride); break;
    }
}
#else
__global__ void swiglu(const float* g,const float* u,float* h) {
    int i=blockIdx.x*128+threadIdx.x;
    if(i<640) h[i]=__fdividef(g[i],1.f+__expf(-g[i]))*u[i];
}
__global__ void scale(const float* raw,const float* score,float* sigmoid,float* y) {
    int i=blockIdx.x*128+threadIdx.x;
    float g=__fdividef(1.f,1.f+__expf(-score[0]));
    if(!i) *sigmoid=g;
    if(i<2560) y[i]=raw[i]*g;
}
__global__ void check(const float* x,const uint16_t* w,const unsigned char* b,
                       const float* y,int* status) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<2560 && (!isfinite(x[i]) || !isfinite(__uint_as_float(uint32_t(w[i])<<16)) ||
                   !isfinite(y[i]) || !isfinite(((const float*)(b+ML_STRATA_SHARED_RAW))[i]))) atomicOr(status,1);
    if(i<640 && (!isfinite(((const float*)(b+ML_STRATA_SHARED_GATE))[i]) ||
                  !isfinite(((const float*)(b+ML_STRATA_SHARED_UP))[i]) ||
                  !isfinite(((const float*)(b+ML_STRATA_SHARED_HIDDEN))[i]))) atomicOr(status,1);
    if(!i && !isfinite(*(const float*)(b+ML_STRATA_SHARED_SCORE))) atomicOr(status,1);
}
size_t matrix_bytes(int type,int k,int rows,bool down) {
    if(down) return type==20 ? size_t(rows)*(k/32)*18 : type==8 ? size_t(rows)*(k/32)*34 : 0;
    int bytes=type==12?144:type==13?176:type==14?210:type==23?136:0;
    return size_t(rows)*(k/256)*bytes;
}
struct Range { uintptr_t p; size_t n; };
bool overlap(Range a,Range b) { return a.p<b.p+b.n && b.p<a.p+a.n; }
bool valid(Range a,size_t align) { return a.p && !(a.p%align) && a.n && a.p<=UINTPTR_MAX-a.n; }
#endif
}
#if ML_STRATA_SHARED_FAST
cudaError_t ml_strata_shared_fast(cudaStream_t s,const MLStrataSharedWeights& w,
                                  const float* x,unsigned char* b,int phase) {
    if(!phase) {
        quant<<<10,256,0,s>>>(x,(Q8*)b,2560);
        cudaError_t e=cudaGetLastError(); if(e) return e;
        project(s,w.gate,b,(float*)(b+ML_STRATA_SHARED_GATE),2560,640);
        e=cudaGetLastError(); if(e) return e;
        project(s,w.up,b,(float*)(b+ML_STRATA_SHARED_UP),2560,640);
    } else {
        quant<<<3,256,0,s>>>((float*)(b+ML_STRATA_SHARED_HIDDEN),(Q8*)(b+ML_STRATA_SHARED_HQ),640);
        cudaError_t e=cudaGetLastError(); if(e) return e;
        project(s,w.down,b+ML_STRATA_SHARED_HQ,(float*)(b+ML_STRATA_SHARED_RAW),640,2560);
        e=cudaGetLastError(); if(e) return e;
        scalar<<<1,256,0,s>>>(x,w.scalar_bf16,(float*)(b+ML_STRATA_SHARED_SCORE));
    }
    return cudaGetLastError();
}
#else
extern "C" cudaError_t ml_strata_shared_launch(cudaStream_t s,const MLStrataSharedWeights* w,
    const float* x,void* workspace,size_t capacity,float* weighted,int* status) {
    if(!s || !w || capacity<ML_STRATA_SHARED_WORKSPACE_BYTES) return cudaErrorInvalidValue;
    Range r[8]={{(uintptr_t)x,10240},{(uintptr_t)w->scalar_bf16,5120},
        {(uintptr_t)w->gate.data,w->gate.bytes},{(uintptr_t)w->up.data,w->up.bytes},
        {(uintptr_t)w->down.data,w->down.bytes},{(uintptr_t)workspace,ML_STRATA_SHARED_WORKSPACE_BYTES},
        {(uintptr_t)weighted,10240},{(uintptr_t)status,4}};
    if(w->gate.bytes!=matrix_bytes(w->gate.type,2560,640,false) ||
       w->up.bytes!=matrix_bytes(w->up.type,2560,640,false) ||
       w->down.bytes!=matrix_bytes(w->down.type,640,2560,true)) return cudaErrorInvalidValue;
    for(int i=0;i<8;++i) {
        if(!valid(r[i],i==5?256:i==0?8:4)) return cudaErrorInvalidValue;
        for(int j=0;j<i;++j) if((i>=5 || j>=5) && overlap(r[i],r[j])) return cudaErrorInvalidValue;
    }
    auto* b=(unsigned char*)workspace;
    cudaError_t e=ml_strata_shared_fast(s,*w,x,b,0); if(e) return e;
    swiglu<<<5,128,0,s>>>((float*)(b+ML_STRATA_SHARED_GATE),(float*)(b+ML_STRATA_SHARED_UP),(float*)(b+ML_STRATA_SHARED_HIDDEN));
    e=cudaGetLastError(); if(e) return e;
    e=ml_strata_shared_fast(s,*w,x,b,1); if(e) return e;
    scale<<<20,128,0,s>>>((float*)(b+ML_STRATA_SHARED_RAW),(float*)(b+ML_STRATA_SHARED_SCORE),(float*)(b+ML_STRATA_SHARED_SIGMOID),weighted);
    e=cudaGetLastError(); if(e) return e;
    check<<<10,256,0,s>>>(x,w->scalar_bf16,b,weighted,status);
    return cudaGetLastError();
}
#endif
