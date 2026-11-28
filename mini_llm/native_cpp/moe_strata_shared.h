#pragma once
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

/* Single-token pinned 712fec6b4297c9cfd32ab43daaa2979a9aa01edf contract.
 * D=2560 F=640. Native packed contiguous GGUF weights, no legacy planes.
 * GU types are GGML Q4_K=12,Q5_K=13,Q6_K=14,IQ4_XS=23 (independent).
 * Down types IQ4_NL=20,Q8_0=8. Scalar weights: 2560 BF16 words.
 * Prospective reference: native BF16 on, STRATA_FUSED_SWIGLU_Q81=0,
 * STRATA_LFUSE=0; no paired/deferred gate, no prequantized input.
 * This is NOT a reconstruction of the installed binary's historical config.
 *
 * Compile this .cu TWICE: -DML_STRATA_SHARED_FAST=1 --use_fast_math for
 * quant/MMVQ/MMVF; -DML_STRATA_SHARED_FAST=0 --fmad=true --ftz=false
 * --prec-div=true --prec-sqrt=true for shared SwiGLU/sigmoid/scale/API.
 * Both: nvcc -std=c++17 -O3 -arch=sm_120 -Xcompiler=-fPIC; link objects.
 * Do not apply the runtime's blanket fmad=false or fast-math to both objects.
 * No Strata includes, runtime linkage, allocations, synchronization or env reads.
 */
struct MLStrataSharedMatrix { const void* data; size_t bytes; int type; };
struct MLStrataSharedWeights {
    MLStrataSharedMatrix gate, up, down;
    const uint16_t* scalar_bf16;
};
// Caller-owned 256-byte aligned device workspace. Diagnostic views remain valid
// until reuse. Float views are FP32; xq/hq are raw native Q8_1 bytes (36/block).
// raw is UNWEIGHTED down output; score is RAW FP32*BF16 dot, not sigmoid.
enum { ML_STRATA_SHARED_XQ=0, ML_STRATA_SHARED_GATE=3072,
       ML_STRATA_SHARED_UP=5632, ML_STRATA_SHARED_HIDDEN=8192,
       ML_STRATA_SHARED_HQ=10752, ML_STRATA_SHARED_RAW=11520,
       ML_STRATA_SHARED_SCORE=21760, ML_STRATA_SHARED_SIGMOID=21764,
       ML_STRATA_SHARED_WORKSPACE_BYTES=22016 };
// All ranges must be disjoint except read-only weights may overlap each other.
// x[2560], weighted[2560], status[1] (sticky OR bit 1 for nonfinite values).
// Workspace capacity is checked before enqueue. Caller retains all storage until
// stream completion; graph capture and concurrent calls with distinct storage OK.
// CUDA errors are immediate launch errors only; caller checks stream completion.
extern "C" cudaError_t ml_strata_shared_launch(cudaStream_t stream,
    const MLStrataSharedWeights* weights, const float* x, void* workspace,
    size_t workspace_bytes, float* weighted, int* status);
