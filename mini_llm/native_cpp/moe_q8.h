#pragma once
#include "moe.h"

// Prospective pinned Strata 712fec6b4297 grouped CUDA mode0, SM120, raw GGUF.
// Compile this TU separately: nvcc -std=c++17 -O3 -arch=sm_120 --fmad=true
// --ftz=false --prec-div=true --prec-sqrt=true -c moe_q8.cu
// Do NOT inherit the reference_fp32 moe.cu --fmad=false or --use_fast_math.
// No Strata includes/linkage, allocation, host copies, or synchronization.
// All pointers refer to current-device memory, >=4-byte aligned, disjoint,
// and live until stream completion. Packed weight pointers/strides need only
// 2-byte alignment. Caller owns weights, stream ordering, and <=512MiB budget.
// Only d=2560, f=640, count=1..10 are accepted. ids[count] strictly ascending
// in [0,512); resident[512] contains 0 or 1 for selected IDs. Nonselected
// descriptors/residency are never read. Nonresident route slots are untouched.
// Resident gate/up must have identical type in {18,21,22,23}; down in {20,42}.
// MLMoeMatrix physical strides may include padding (same GGUF block strides).
// Descriptors [512] and weights remain immutable during execution. Allocation
// lengths cannot be inferred from pointers and remain the caller's obligation.
// status[1] is caller-cleared sticky int: atomic OR 1=nonfinite, 2=invalid
// route/descriptor. No kernel clears it. Outputs on error are not consumable.
// cudaError_t reports host argument and launch errors, NOT device status.
// No route weights, route scaling, shared expert, or combine are performed.
struct MLMoeQ8Workspace {
    void* input_q8;   // 80*36 = 2880 bytes
    float* hidden;   // 10*640 floats
    void* hidden_q8; // 10*20*36 = 7200 bytes
};
// Normal workspace: 35,680 bytes. output_rows[10*2560] is UNWEIGHTED and
// indexed by route slot, not expert ID; only [0,count) resident slots written.
cudaError_t ml_moe_q8_launch(cudaStream_t stream, int d, int f, int count,
    const MLMoeExpert* experts, const int* resident, const int* ids,
    const float* x, MLMoeQ8Workspace workspace, float* output_rows, int* status);

// Additionally write gate[10*640], up[10*640]. Both required; workspace
// exposes inputQ8, hidden, hiddenQ8, output_rows exposes down. Diagnostics
// add 51,200 bytes (86,880 total), not a dequantized FP32 weight matrix.
cudaError_t ml_moe_q8_diagnostics_launch(cudaStream_t stream, int d, int f,
    int count, const MLMoeExpert* experts, const int* resident, const int* ids,
    const float* x, MLMoeQ8Workspace workspace, float* gate, float* up,
    float* output_rows, int* status);
