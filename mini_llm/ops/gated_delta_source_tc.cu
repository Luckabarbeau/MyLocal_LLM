// Adapter to Strata 712fec6b4297 (MIT; notice in third_party/strata-712fec6b4297/LICENSE).
// No host headers: this translation unit is compiled by NVRTC.
#include <cuda_fp16.h>
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
constexpr int S=128, HK=SOURCE_HEADS, HV=SOURCE_HEADS, VPK=1;
constexpr int C=(2*HK+HV)*S, GCH=32, GSB=2048, GTP=33;
__device__ __forceinline__ void gdn_cp16(float* s, const float* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void gdn_cp4(float* s, const float* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void gdn_cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void gdn_cp_wait_all() { asm volatile("cp.async.wait_group 0;"); }
// SOURCE_TC_DEVICE inserted here by the Python loader.

extern "C" __global__ void source_project(const float* x, const int* map, float* h,
        int channels, int qw, float eps, float query_scale) {
    int t=blockIdx.x, vh=blockIdx.y, d=threadIdx.x, kh=map[vh];
    __shared__ float sq[128], sk[128];
    float q=x[t*channels+kh*S+d], k=x[t*channels+qw+kh*S+d];
    sq[d]=q*q; sk[d]=k*k;
    __syncthreads();
    for(int s=64;s;s>>=1) {
        if(d<s) { sq[d]+=sq[d+s]; sk[d]+=sk[d+s]; }
        __syncthreads();
    }
    // The source scan applies rsqrt(128) to its readout; compensate here.
    h[t*C+vh*S+d]=(q/sqrtf(sq[0]+eps))*(query_scale*sqrtf(128.0f));
    h[t*C+HK*S+vh*S+d]=k/sqrtf(sk[0]+eps);
    h[t*C+2*HK*S+vh*S+d]=x[t*channels+2*qw+vh*S+d];
}
extern "C" __global__ void source_state(const float* src, float* dst, int reverse) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=HV*S*S) return;
    int h=i/(S*S), r=(i/S)%S, c=i%S, j=(r*HV+h)*S+c;
    if(reverse) dst[i]=src[j]; else dst[j]=src[i];
}
