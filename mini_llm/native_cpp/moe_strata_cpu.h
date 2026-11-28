// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Prospective standalone CPU arithmetic, NOT connected to runtime/pool/CMake.
// Requires AVX2/F16C/FMA; no Strata linkage. One caller per handle, no workers.
// Status: 0 success, 1 invalid argument/state, 2 unsupported ISA,
// 3 unsafe numeric input, 4 allocation failure. Rejected quantize invalidates state.
int ml_strata_cpu_q2_available(void);
void* ml_strata_cpu_q2_create(void);
void ml_strata_cpu_q2_destroy(void* handle);
// n is a positive multiple of 64, at most 2560. FP32 scales, NOT GGML Q8_0.
int ml_strata_cpu_q2_quantize(void* handle, const float* x, int n);
int ml_strata_cpu_q2_export(const void* handle, int8_t* q, size_t q_count,
                          float* scale, int32_t* sum, float* hx, size_t chunks);
// Raw Q2_0: half scale + 16 code bytes per 64 weights. Only out[r0:r1]
// is written, with absolute row indexing. Finite packed weight scales required.
// Buffer lengths are in bytes for weights and floats for out; no route weighting.
int ml_strata_cpu_q2_rows(const void* handle, const uint8_t* weights,
                        size_t weight_bytes, size_t stride, int k, int r0, int r1,
                        float* out, size_t out_count);
// GGML ABI callbacks are supplied by the caller; keep the selected library alive.
// No GGML or Strata library is linked by this primitive. Compatible pinned ABI only.
typedef void (*MLCPUQuant)(const float*, void*, int64_t);
typedef void (*MLCPUDot)(int, float*, size_t, const void*, size_t,
                         const void*, size_t, int);
typedef struct MLCPUTypeTraits {
    MLCPUQuant from_float;
    MLCPUDot vec_dot;
    int vec_dot_type;
    int64_t nrows;
} MLCPUTypeTraits;
typedef const MLCPUTypeTraits* (*MLCPUGetTraits)(int);
typedef struct MLCPUCallbacks { MLCPUGetTraits get_traits; } MLCPUCallbacks;
typedef struct MLCPUMatrix {
    const uint8_t* data;
    size_t bytes, stride;
    int type;
} MLCPUMatrix;
typedef struct MLCPUExpert { MLCPUMatrix gate, up, down; } MLCPUExpert;
typedef struct MLCPUResult {
    float *gate, *up, *hidden, *out;
    size_t ff_capacity, out_capacity;
    // IQ4_NL: actual 680-byte GGML Q8_0 image. Q2_0: 640 ActQ int8 codes.
    uint8_t* hidden_quant;
    size_t hidden_quant_bytes;
    // Q2 only: 20 FP32 scales, code sums and hx=scale*sum. Ignored for IQ4_NL.
    float* q2_scale;
    int32_t* q2_sum;
    float* q2_hx;
    size_t q2_chunks;
} MLCPUResult;
// Fixed production geometry D=2560,F=640. count=1..10 distinct selected experts,
// one shared x[2560]. Allowed (gate=up,down) IDs: (22,20/42), (18,20/42),
// (21,20/42), (23,20). x_quant exposes the actual 2920-byte Q8_K image.
// Caller owns all storage; input/output buffers must not overlap. No weighting,
// routing, workers or environment dispatch. Singleton GGML dots for GU/IQ4_NL,
// FP32 ActQ plus verified AVX2 legacy rows for Q2. Finite weight scales required.
// Invalid metadata is rejected before writing; on numeric/allocation failure,
// diagnostic/output buffers may be partially written. Status codes as above.
int ml_strata_cpu_experts(const MLCPUCallbacks* callbacks, int count,
                         const MLCPUExpert* experts, const float* x,
                         uint8_t* x_quant, size_t x_quant_bytes,
                         MLCPUResult* results);
#ifdef __cplusplus
}
#endif
