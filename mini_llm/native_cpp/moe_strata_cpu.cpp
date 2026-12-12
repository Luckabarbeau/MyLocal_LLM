// SPDX-License-Identifier: LGPL-3.0-or-later
// Independent ActQ producer; existing attributed project row kernel is reused.
// Build without fast-math, with -ffp-contract=fast (the pinned AVX2 TU default).
#include "moe_strata_cpu.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include "../ops/q2_cpu_simd.h"
#include "../ops/q2_cpu_rows.h"

namespace {
struct Activation {
    MyLocalQ2RowsActivation values;
    int n = 0;
};
}
extern "C" int ml_strata_cpu_q2_available() { return mylocal_q2_rows_available(); }
extern "C" void* ml_strata_cpu_q2_create() {
    if (!ml_strata_cpu_q2_available()) return nullptr;
    return new (std::nothrow) Activation;
}
extern "C" void ml_strata_cpu_q2_destroy(void* p) { delete static_cast<Activation*>(p); }
extern "C" int ml_strata_cpu_q2_quantize(void* p, const float* x, int n) {
    if (!ml_strata_cpu_q2_available()) return 2;
    if (!p) return 1;
    auto& a = *static_cast<Activation*>(p);
    a.n = 0;
    if (!x || n <= 0 || n > 2560 || n % 64) return 1;
    // Validate the entire input before publishing any usable activation state.
    for (int b = 0; b < n; b += 32) {
        float maximum = 0;
        for (int j = 0; j < 32; ++j) {
            if (!std::isfinite(x[b+j])) return 3;
            maximum = std::fmax(maximum, std::fabs(x[b+j]));
        }
        const float s = maximum / 127.f;
        if (s > 0 && !std::isfinite(1.f / s)) return 3;
    }
    try { a.values.resize(n); } catch (...) { return 4; }
    auto& v = a.values;
    for (int b = 0; b < n / 32; ++b) {
        float maximum = 0;
        for (int j = 0; j < 32; ++j)
            maximum = std::fmax(maximum, std::fabs(x[32*b+j]));
        const float s = maximum > 0 ? maximum / 127.f : 0.f;
        const float inverse = s > 0 ? 1.f / s : 0.f;
        int32_t total = 0;
        for (int j = 0; j < 32; ++j) {
            // The pinned SIMD producer rounds the product BEFORE adding +/-0.5.
            // Prevent contraction here while allowing the row correction FMA.
            volatile float product = x[32*b+j] * inverse;
            const float t = product;
            int code = static_cast<int>(t + (t >= 0 ? .5f : -.5f));
            if (code > 127) code = 127;
            if (code < -127) code = -127;
            v.q[32*b+j] = static_cast<int8_t>(code);
            total += code;
        }
        v.scale[b] = s;
        v.sum[b] = total;
        v.hx[b] = s * float(total);
    }
    a.n = n;
    return 0;
}
extern "C" int ml_strata_cpu_q2_export(const void* p, int8_t* q, size_t q_count,
                                       float* scale, int32_t* sum, float* hx, size_t chunks) {
    if (!ml_strata_cpu_q2_available()) return 2;
    if (!p || !q || !scale || !sum || !hx) return 1;
    const auto& a = *static_cast<const Activation*>(p);
    if (!a.n || q_count < size_t(a.n) || chunks < size_t(a.n/32)) return 1;
    std::memcpy(q, a.values.q.data(), a.n);
    std::memcpy(scale, a.values.scale.data(), a.n/32*sizeof(float));
    std::memcpy(sum, a.values.sum.data(), a.n/32*sizeof(int32_t));
    std::memcpy(hx, a.values.hx.data(), a.n/32*sizeof(float));
    return 0;
}
extern "C" int ml_strata_cpu_q2_rows(const void* p, const uint8_t* weights,
                                     size_t bytes, size_t stride, int k, int r0, int r1,
                                     float* out, size_t count) {
    if (!ml_strata_cpu_q2_available()) return 2;
    if (!p || !weights || !out || k <= 0 || k > 2560 || k % 64 ||
        r0 < 0 || r1 < r0 || r1 > 65536 || count < size_t(r1)) return 1;
    const auto& a = *static_cast<const Activation*>(p);
    if (a.n != k) return 1;
    const size_t row_bytes = size_t(k/64)*18;
    if (stride < row_bytes) return 1;
    if (r0 == r1) return 0;
    if (size_t(r1-1) > (std::numeric_limits<size_t>::max()-row_bytes)/stride ||
        size_t(r1-1)*stride + row_bytes > bytes) return 1;
    mylocal_q2_rows(weights, stride, k, &a.values, r0, r1, out);
    return 0;
}

namespace {
constexpr int expert_d = 2560, expert_f = 640;
size_t cpu_row_bytes(int type, int columns) {
    switch (type) {
        case 18: return size_t(columns/256)*98;
        case 21: return size_t(columns/256)*110;
        case 22: return size_t(columns/256)*82;
        case 23: return size_t(columns/256)*136;
        case 20: return size_t(columns/32)*18;
        case 42: return size_t(columns/64)*18;
        default: return 0;
    }
}
bool valid_matrix(const MLCPUMatrix& m, int rows, int columns) {
    const size_t rb = cpu_row_bytes(m.type, columns);
    return m.data && rb && m.stride >= rb &&
        size_t(rows-1) <= (std::numeric_limits<size_t>::max()-rb)/m.stride &&
        size_t(rows-1)*m.stride+rb <= m.bytes;
}
}
extern "C" int ml_strata_cpu_experts(const MLCPUCallbacks* cb, int count,
    const MLCPUExpert* experts, const float* x, uint8_t* xq, size_t xq_bytes,
    MLCPUResult* results) {
    if (!ml_strata_cpu_q2_available()) return 2;
    if (!cb || !cb->get_traits || !experts || !x || !xq || !results ||
        count < 1 || count > 10 || xq_bytes < 2920) return 1;
    const auto* qk = cb->get_traits(15);
    const auto* q0 = cb->get_traits(8);
    if (!qk || !qk->from_float || !q0 || !q0->from_float) return 1;
    // Validate every selected descriptor before the first quantizer/output write.
    for (int i = 0; i < count; ++i) {
        const auto& e = experts[i];
        const auto& o = results[i];
        const int tg = e.gate.type, td = e.down.type;
        if ((tg != 18 && tg != 21 && tg != 22 && tg != 23) ||
            e.up.type != tg || (td != 20 && td != 42) || (tg == 23 && td != 20) ||
            !valid_matrix(e.gate,expert_f,expert_d) ||
            !valid_matrix(e.up,expert_f,expert_d) ||
            !valid_matrix(e.down,expert_d,expert_f) ||
            !o.gate || !o.up || !o.hidden || !o.out || !o.hidden_quant ||
            o.ff_capacity < expert_f || o.out_capacity < expert_d ||
            o.hidden_quant_bytes < size_t(td == 42 ? 640 : 680) ||
            (td == 42 && (!o.q2_scale || !o.q2_sum || !o.q2_hx || o.q2_chunks < 20))) return 1;
        const auto* gu = cb->get_traits(tg);
        const auto* down = cb->get_traits(td);
        if (!gu || !gu->vec_dot || gu->vec_dot_type != 15 ||
            !down || !down->vec_dot || down->vec_dot_type != 8) return 1;
    }
    for (int j = 0; j < expert_d; ++j) if (!std::isfinite(x[j])) return 3;
    qk->from_float(x,xq,expert_d);
    try {
        Activation act;
        for (int i = 0; i < count; ++i) {
            const auto& e = experts[i];
            auto& o = results[i];
            const auto gu = cb->get_traits(e.gate.type)->vec_dot;
            for (int r = 0; r < expert_f; ++r) {
                float g = 0, u = 0;
                gu(expert_d,&g,0,e.gate.data+size_t(r)*e.gate.stride,0,xq,0,1);
                gu(expert_d,&u,0,e.up.data+size_t(r)*e.up.stride,0,xq,0,1);
                o.gate[r] = g;
                o.up[r] = u;
                o.hidden[r] = (g/(1.f+std::exp(-g)))*u;
                if (!std::isfinite(o.hidden[r])) return 3;
            }
            if (e.down.type == 42) {
                int status = ml_strata_cpu_q2_quantize(&act,o.hidden,expert_f);
                if (status) return status;
                status = ml_strata_cpu_q2_export(&act,reinterpret_cast<int8_t*>(o.hidden_quant),
                    o.hidden_quant_bytes,o.q2_scale,o.q2_sum,o.q2_hx,o.q2_chunks);
                if (status) return status;
                status = ml_strata_cpu_q2_rows(&act,e.down.data,e.down.bytes,e.down.stride,
                    expert_f,0,expert_d,o.out,o.out_capacity);
                if (status) return status;
            } else {
                q0->from_float(o.hidden,o.hidden_quant,expert_f);
                const auto down = cb->get_traits(20)->vec_dot;
                for (int r = 0; r < expert_d; ++r) {
                    float value = 0;
                    down(expert_f,&value,0,e.down.data+size_t(r)*e.down.stride,0,
                         o.hidden_quant,0,1);
                    o.out[r] = value;
                }
            }
        }
    } catch (...) { return 4; }
    return 0;
}
