// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// The marker-only object compiles the EXISTING row header with the pinned
// contraction setting. Renaming prevents changing/colliding with legacy rows.
#ifdef MYLOCAL_STRATA_Q2_IMPLEMENTATION
#include <cstddef>
#include <cstdint>
#define mylocal_q2_avx2_available mylocal_strata_q2_avx2_available
#define mylocal_q2_avx2_dot mylocal_strata_q2_avx2_dot
#define mylocal_q2_rows_available mylocal_strata_q2_rows_available
#define mylocal_q2_rows mylocal_strata_q2_rows
#define mylocal_q2_rows_marker mylocal_strata_q2_legacy_marker
#define mylocal_q2_rows_exact mylocal_strata_q2_rows_exact
#define mylocal_q2_rows_exact_marker mylocal_strata_q2_exact_marker
#define mylocal_q2_rows_exact_test mylocal_strata_q2_exact_test
#define mylocal_q2_rows_test mylocal_strata_q2_rows_test
#include "q2_cpu_simd.h"
#include "q2_cpu_rows.h"
#else
// Include after q2_cpu_rows.h. Caller preallocates scratch: no worker allocation.
#include <cmath>
#include <limits>
extern "C" void mylocal_strata_q2_rows(const uint8_t*, size_t, int,
    const MyLocalQ2RowsActivation*, int, int, float*);

inline bool mylocal_strata_q2_quantize(const float* x, int n,
                                      MyLocalQ2RowsActivation& a) noexcept {
    if (!x || n <= 0 || n % 64 || a.q.size() < size_t(n) ||
        a.scale.size() < size_t(n/32) || a.sum.size() < size_t(n/32) ||
        a.hx.size() < size_t(n/32)) return false;
    for (int b = 0; b < n/32; ++b) {
        float maximum = 0;
        for (int j = 0; j < 32; ++j) {
            if (!std::isfinite(x[32*b+j])) return false;
            maximum = std::fmax(maximum,std::fabs(x[32*b+j]));
        }
        const float scale = maximum > 0 ? maximum/127.f : 0.f;
        const float inverse = scale > 0 ? 1.f/scale : 0.f;
        if (!std::isfinite(inverse)) return false;
        int32_t sum = 0;
        for (int j = 0; j < 32; ++j) {
            // Product must round separately, even in a TU permitting FMA.
            volatile float product = x[32*b+j]*inverse;
            const float t = product;
            int q = static_cast<int>(t+(t >= 0 ? .5f : -.5f));
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            a.q[32*b+j] = static_cast<int8_t>(q);
            sum += q;
        }
        a.scale[b] = scale;
        a.sum[b] = sum;
        a.hx[b] = scale*float(sum);
    }
    return true;
}

#endif // MYLOCAL_STRATA_Q2_IMPLEMENTATION
