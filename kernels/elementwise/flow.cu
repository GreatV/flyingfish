// Rectified-flow Euler/Heun/x0/rescale kernels on F32 rows.
// Every product and sum rounds separately (no contraction). Flat grid-stride launch.
#include "../common/gpu_compat.cuh"
#include <stdint.h>

extern "C" __global__ void heun_update_f32(const float* sample, const float* first,
    const float* second, float* output, unsigned long long count, float step_size) {
    if (!sample || !first || !output || !count || !isfinite(step_size)) { __trap(); return; }
    const bool vec_ok = count >= 4ULL &&
        ((reinterpret_cast<uintptr_t>(sample) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(first) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u) &&
        (!second || ((reinterpret_cast<uintptr_t>(second) & 15u) == 0u));
    const unsigned long long vec_end = vec_ok ? (count & ~3ULL) : 0ULL;
    const unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    if (vec_end) {
        const float4* s4 = reinterpret_cast<const float4*>(sample);
        const float4* f4 = reinterpret_cast<const float4*>(first);
        float4* o4 = reinterpret_cast<float4*>(output);
        if (second) {
            const float4* d4 = reinterpret_cast<const float4*>(second);
            for (unsigned long long i = tid; i < (vec_end >> 2); i += stride) {
                const float4 sv = s4[i], fv = f4[i], dv = d4[i];
                o4[i] = make_float4(
                    __fsub_rn(sv.x, __fmul_rn(step_size, __fmul_rn(0.5f, __fadd_rn(fv.x, dv.x)))),
                    __fsub_rn(sv.y, __fmul_rn(step_size, __fmul_rn(0.5f, __fadd_rn(fv.y, dv.y)))),
                    __fsub_rn(sv.z, __fmul_rn(step_size, __fmul_rn(0.5f, __fadd_rn(fv.z, dv.z)))),
                    __fsub_rn(sv.w, __fmul_rn(step_size, __fmul_rn(0.5f, __fadd_rn(fv.w, dv.w)))));
            }
        } else {
            for (unsigned long long i = tid; i < (vec_end >> 2); i += stride) {
                const float4 sv = s4[i], fv = f4[i];
                o4[i] = make_float4(
                    __fsub_rn(sv.x, __fmul_rn(step_size, fv.x)),
                    __fsub_rn(sv.y, __fmul_rn(step_size, fv.y)),
                    __fsub_rn(sv.z, __fmul_rn(step_size, fv.z)),
                    __fsub_rn(sv.w, __fmul_rn(step_size, fv.w)));
            }
        }
    }
    for (unsigned long long i = vec_end + tid; i < count; i += stride) {
        float slope = second ? __fmul_rn(0.5f, __fadd_rn(first[i], second[i])) : first[i];
        output[i] = __fsub_rn(sample[i], __fmul_rn(step_size, slope));
    }
}

extern "C" __global__ void euler_blend_f32(float* x, const float* v, unsigned long long count, float s,
                                           float r, float q) {
    const bool vec_ok = count >= 4ULL &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(v) & 15u) == 0u);
    const unsigned long long vec_end = vec_ok ? (count & ~3ULL) : 0ULL;
    const unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    auto blend = [&](float sample, float vel) -> float {
        const float denoised = __fadd_rn(sample, __fmul_rn(s, vel));
        return __fadd_rn(__fmul_rn(r, sample), __fmul_rn(q, denoised));
    };
    if (vec_end) {
        float4* x4 = reinterpret_cast<float4*>(x);
        const float4* v4 = reinterpret_cast<const float4*>(v);
        for (unsigned long long i = tid; i < (vec_end >> 2); i += stride) {
            const float4 xv = x4[i], vv = v4[i];
            x4[i] = make_float4(blend(xv.x, vv.x), blend(xv.y, vv.y), blend(xv.z, vv.z), blend(xv.w, vv.w));
        }
    }
    for (unsigned long long i = vec_end + tid; i < count; i += stride)
        x[i] = blend(x[i], v[i]);
}

// form 0: alpha*x-beta*v; form 1: (alpha*x-x0)/beta.
extern "C" __global__ void flow_x0_f32(const float* x, const float* prediction,
    float* output, unsigned long long count, float alpha, float beta, int form) {
    if (!x || !prediction || !output || !count || !(beta > 0) || form < 0 || form > 1) { __trap(); return; }
    const bool vec_ok = count >= 4ULL &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(prediction) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
    const unsigned long long vec_end = vec_ok ? (count & ~3ULL) : 0ULL;
    const unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    if (vec_end) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* p4 = reinterpret_cast<const float4*>(prediction);
        float4* o4 = reinterpret_cast<float4*>(output);
        if (form == 0) {
            for (unsigned long long i = tid; i < (vec_end >> 2); i += stride) {
                const float4 xv = x4[i], pv = p4[i];
                o4[i] = make_float4(
                    __fsub_rn(__fmul_rn(alpha, xv.x), __fmul_rn(beta, pv.x)),
                    __fsub_rn(__fmul_rn(alpha, xv.y), __fmul_rn(beta, pv.y)),
                    __fsub_rn(__fmul_rn(alpha, xv.z), __fmul_rn(beta, pv.z)),
                    __fsub_rn(__fmul_rn(alpha, xv.w), __fmul_rn(beta, pv.w)));
            }
        } else {
            for (unsigned long long i = tid; i < (vec_end >> 2); i += stride) {
                const float4 xv = x4[i], pv = p4[i];
                o4[i] = make_float4(
                    __fdiv_rn(__fsub_rn(__fmul_rn(alpha, xv.x), pv.x), beta),
                    __fdiv_rn(__fsub_rn(__fmul_rn(alpha, xv.y), pv.y), beta),
                    __fdiv_rn(__fsub_rn(__fmul_rn(alpha, xv.z), pv.z), beta),
                    __fdiv_rn(__fsub_rn(__fmul_rn(alpha, xv.w), pv.w), beta));
            }
        }
    }
    for (unsigned long long i = vec_end + tid; i < count; i += stride) {
        const float left = __fmul_rn(alpha, x[i]);
        output[i] = form == 0 ? __fsub_rn(left, __fmul_rn(beta, prediction[i]))
            : __fdiv_rn(__fsub_rn(left, prediction[i]), beta);
    }
}

extern "C" __global__ void flow_rescale_f32(float* x0, const float* std_pos,
    const float* std_cfg, unsigned long long count, float amount) {
    const float scale = __fdiv_rn(*std_pos, *std_cfg);
    if (!isfinite(scale)) { __trap(); return; }
    const float one_minus = __fsub_rn(1.0f, amount);
    const bool vec_ok = count >= 4ULL && ((reinterpret_cast<uintptr_t>(x0) & 15u) == 0u);
    const unsigned long long vec_end = vec_ok ? (count & ~3ULL) : 0ULL;
    const unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    auto resc = [&](float v) -> float {
        return __fadd_rn(__fmul_rn(amount, __fmul_rn(v, scale)), __fmul_rn(one_minus, v));
    };
    if (vec_end) {
        float4* x4 = reinterpret_cast<float4*>(x0);
        for (unsigned long long i = tid; i < (vec_end >> 2); i += stride) {
            const float4 xv = x4[i];
            x4[i] = make_float4(resc(xv.x), resc(xv.y), resc(xv.z), resc(xv.w));
        }
    }
    for (unsigned long long i = vec_end + tid; i < count; i += stride)
        x0[i] = resc(x0[i]);
}
