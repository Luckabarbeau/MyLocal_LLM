#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// Isolated Strata 712fec6b4297 SM120 arithmetic control. Compile separately:
// nvcc -std=c++17 -O3 -arch=sm_120 --use_fast_math -c moe_strata_control.cu
// No Strata dependency, allocations, copies, or synchronization.
// Single token only: x[2560] FP32, w[512][2560] raw BF16, logits[512],
// ids[10] and weights[10] in descending probability rank order (ties: lower ID).
// Parts[10][2560] are RAW/unweighted in that same rank order; shared[2560]
// is already scaled. No external route scale is applied (caller must use 1).
// All spans must be disjoint, device-resident and live through stream completion.
// Alignment: x 8 bytes, w 4 bytes, parts/shared/output 16 bytes, others 4 bytes.
// A nonnull stream is required. status[1] is caller-cleared, sticky atomic OR:
// bit 1 = nonfinite input/result. Never cleared here; outputs on error unusable.
// cudaError_t reports host argument/launch errors, not asynchronous status.
// Invalid/null/misaligned/overlapping spans return cudaErrorInvalidValue before
// launching; allocations' actual sizes remain the caller's responsibility.
extern "C" cudaError_t ml_strata_router_projection_launch(cudaStream_t stream,
    const float* x, const uint16_t* w, float* logits, int* status);
extern "C" cudaError_t ml_strata_router_top10_launch(cudaStream_t stream,
    const float* logits, int32_t* ids, float* weights, int* status);
extern "C" cudaError_t ml_strata_moe_combine_launch(cudaStream_t stream,
    const float* parts, const float* weights, const float* shared,
    float* output, int* status);
