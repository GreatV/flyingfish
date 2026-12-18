// BF16 convolution outputs widen before FP32 Q/K L2 normalization.
// Q/K expand to value heads; Q is scaled by 1/sqrt(DK).
#include "../arch/gpu_compat.cuh"
#include <stdint.h>
#include "../quant/q38_contract.cuh"
#include "gdn_half.cuh"

#ifndef GDN_HEADS
#define GDN_HEADS 48
#endif
#define GDN_PREP_HEADS GDN_HEADS
#ifndef GDN_KHEADS
#define GDN_KHEADS 16
#endif
#define GDN_PREP_KHEADS GDN_KHEADS
#define GDN_PREP_DK 128
#define GDN_PREP_DV 128

// The row bound is read from the device meta.
// Exact BF16 -> FP32 widen of beta [M, GDN_PREP_HEADS].
extern "C" __global__ void gdn_beta_widen(
        const __nv_bfloat16* __restrict__ beta_bf16,   // [M, GDN_PREP_HEADS]
        float* __restrict__ beta_fp32,                 // [M, GDN_PREP_HEADS]
        const Q38SequenceFields* __restrict__ meta) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;   // value head
    if (h >= GDN_PREP_HEADS) return;
    const int m = blockIdx.y;                              // LOCAL row
    if (m >= meta->valid_rows) return;
    beta_fp32[(size_t)m * GDN_PREP_HEADS + h] =
        __bfloat162float(beta_bf16[(size_t)m * GDN_PREP_HEADS + h]);
}

template<bool ScaleQuery>
__device__ void gdn_prep_l2(
        const __nv_bfloat16* __restrict__ q_bf16,
        const __nv_bfloat16* __restrict__ k_bf16,
        const __nv_bfloat16* __restrict__ v_bf16,
        float* __restrict__ q_fp32,
        float* __restrict__ k_fp32,
        float* __restrict__ v_fp32,
        uint32_t row_stride,
        int rows,
        float l2_eps) {
    if (blockDim.x != GDN_PREP_DK || blockDim.y != 1 || blockDim.z != 1
        || gridDim.x != 1 || gridDim.y != GDN_PREP_KHEADS) {
        __trap();
        return;
    }
    const int row = blockIdx.z;
    if (row >= rows) return;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const size_t source = (size_t)row * row_stride + head * GDN_PREP_DK + d;
    const float q = __bfloat162float(q_bf16[source]);
    const float k = __bfloat162float(k_bf16[source]);
    float qs = q * q;
    float ks = k * k;
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        qs += __shfl_down_sync(FF_WARP_MASK, qs, delta);
        ks += __shfl_down_sync(FF_WARP_MASK, ks, delta);
    }
    __shared__ float sums[2][GDN_PREP_DK / 32];
    if (lane == 0) {
        sums[0][warp] = qs;
        sums[1][warp] = ks;
    }
    __syncthreads();
    if (warp == 0) {
        qs = lane < GDN_PREP_DK / 32 ? sums[0][lane] : 0.0f;
        ks = lane < GDN_PREP_DK / 32 ? sums[1][lane] : 0.0f;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            qs += __shfl_down_sync(FF_WARP_MASK, qs, delta);
            ks += __shfl_down_sync(FF_WARP_MASK, ks, delta);
        }
        if (lane == 0) {
            sums[0][0] = rsqrtf(qs + l2_eps);
            sums[1][0] = rsqrtf(ks + l2_eps);
        }
    }
    __syncthreads();
    const float qn = q * sums[0][0];
    const float kn = k * sums[1][0];
    const float scaled_q = ScaleQuery ? qn * (1.0f / sqrtf((float)GDN_PREP_DK)) : qn;
    #pragma unroll
    for (int child = 0; child < GDN_PREP_HEADS / GDN_PREP_KHEADS; ++child) {
        const int value_head = head * (GDN_PREP_HEADS / GDN_PREP_KHEADS) + child;
        const size_t out = ((size_t)row * GDN_PREP_HEADS + value_head) * GDN_PREP_DV + d;
        q_fp32[out] = scaled_q;
        k_fp32[out] = kn;
        if (v_fp32 != nullptr) {
            v_fp32[out] = __bfloat162float(
                v_bf16[(size_t)row * row_stride + value_head * GDN_PREP_DV + d]);
        }
    }
}

extern "C" __global__ void gdn_prep_l2_fp32(
        const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
        float* q_out, float* k_out, float* v_out, uint32_t stride,
        const Q38SequenceFields* meta, float eps) {
    gdn_prep_l2<true>(q, k, v, q_out, k_out, v_out, stride, meta->valid_rows, eps);
}

extern "C" __global__ void gdn_block_l2_gates(
        const __nv_bfloat16* mixed, const __nv_bfloat16* a, const __nv_bfloat16* b,
        const __nv_bfloat16* a_log, const __nv_bfloat16* dt,
        float* q, float* k, float* v, float* g, float* beta, int rows, int preview) {
    constexpr int stride = (2 * GDN_KHEADS + GDN_HEADS) * 128;
    if (rows < 1 || rows > 32 || gridDim.z != rows || (preview != 0 && preview != 1) ||
        !aligned16(mixed) || !aligned16(a) || !aligned16(a_log) || !aligned16(dt) ||
        !aligned16(q) || !aligned16(k) || !aligned16(v) || !aligned16(g) ||
        (!preview && (!aligned16(b) || !aligned16(beta)))) { __trap(); return; }
    if (preview)
        gdn_prep_l2<false>(mixed, mixed + GDN_KHEADS * 128, mixed + 2 * GDN_KHEADS * 128,
                          q, k, v, stride, rows, 1e-6f);
    else
        gdn_prep_l2<true>(mixed, mixed + GDN_KHEADS * 128, mixed + 2 * GDN_KHEADS * 128,
                         q, k, v, stride, rows, 1e-6f);
    if (threadIdx.x < GDN_HEADS / GDN_KHEADS) {
        const int head = blockIdx.y * (GDN_HEADS / GDN_KHEADS) + threadIdx.x;
        const int index = blockIdx.z * GDN_HEADS + head;
        const float x = __bfloat162float(a[index]) + gdn_weight(dt[head]);
        const float softplus = x > 20.0f ? x : log1pf(expf(x));
        g[index] = -expf(gdn_weight(a_log[head])) * softplus;
        if (!preview)
            beta[index] = __bfloat162float(__float2bfloat16_rn(sigmoid(__bfloat162float(b[index]))));
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
// One warp normalizes 128 contiguous core channels.
extern "C" __global__ void gdn_half_gated_norm(
        const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* z,
        __nv_bfloat16* y, const Q38SequenceMeta* meta, unsigned row_base, int mode, float eps) {
    q38_meta_guard(meta);
    const unsigned row = row_base + blockIdx.y, head = blockIdx.x, lane = threadIdx.x;
    if (row >= unsigned(meta->valid_rows)) return;
    const size_t base = (size_t(row) * GDN_PREP_HEADS + head) * 128;
    float values[4], sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = ff_f32_from_f16(x[base + 32 * i + lane]);
        sum = fadd_mul_rn(sum, values[i], values[i]);
    }
    for (int delta = 16; delta; delta >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, delta));
    const float inv = rsqrtf(__fadd_rn(__shfl_sync(0xffffffff, sum, 0) / 128.0f, eps));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned d = 32 * i + lane;
        const float gate = ff_f32_from_f16(z[base + d]);
        float scaled = __fmul_rn(values[i], inv);
        if (mode == 0) scaled = bround(scaled);
        scaled = __fmul_rn(scaled, gdn_weight(w[d]));
        if (mode == 0) scaled = bround(scaled);
        y[base + d] = ff_f16_from_f32<__nv_bfloat16>(__fmul_rn(scaled, mode == 2 ? sigmoid(gate) : silu(gate)));
    }
}
#endif

#if GDN_HEADS == 48 && GDN_KHEADS == 16 && !defined(__HIP__)
// Decode in_proj_a/in_proj_b BF16 [48, 5120] dot products and per-head gates.
extern "C" __global__ __launch_bounds__(128) void gdn_gate_project_head48(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ weight_a,
        const __nv_bfloat16* __restrict__ weight_b,
        const __nv_bfloat16* __restrict__ a_log,
        const __nv_bfloat16* __restrict__ dt_bias,
        __nv_bfloat16* __restrict__ beta,
        float* __restrict__ beta_fp32,
        float* __restrict__ g,
        const Q38SequenceMeta* __restrict__ meta) {
    q38_meta_guard(meta);
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != GDN_PREP_HEADS || gridDim.y != 1 || gridDim.z != 1 ||
        !x || !weight_a || !weight_b || !a_log || !dt_bias || !beta || !beta_fp32 || !g ||
        (reinterpret_cast<uintptr_t>(x) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(weight_a) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(weight_b) & 3u) != 0u) {
        __trap();
        return;
    }
    constexpr int kHidden = 5120;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row_a = weight_a + (size_t)head * kHidden;
    const __nv_bfloat16* row_b = weight_b + (size_t)head * kHidden;
    float sum_a = 0.0f;
    float sum_b = 0.0f;
    for (int k = 2 * tid; k < kHidden; k += 256) {
        const float2 wa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row_a + k));
        const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row_b + k));
        const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + k));
        sum_a = fmaf(wa.x, xv.x, sum_a);
        sum_a = fmaf(wa.y, xv.y, sum_a);
        sum_b = fmaf(wb.x, xv.x, sum_b);
        sum_b = fmaf(wb.y, xv.y, sum_b);
    }
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        sum_a += __shfl_down_sync(0xffffffffu, sum_a, delta);
        sum_b += __shfl_down_sync(0xffffffffu, sum_b, delta);
    }
    __shared__ float partial_a[4];
    __shared__ float partial_b[4];
    if (lane == 0) {
        partial_a[warp] = sum_a;
        partial_b[warp] = sum_b;
    }
    __syncthreads();
    if (tid == 0) {
        float total_a = 0.0f;
        float total_b = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            total_a += partial_a[w];
            total_b += partial_b[w];
        }
        const __nv_bfloat16 a_bf16 = __float2bfloat16(total_a);
        const __nv_bfloat16 b_bf16 = __float2bfloat16(total_b);
        const float t = __fadd_rn(__bfloat162float(a_bf16), gdn_weight(dt_bias[head]));
        const float soft = t > 20.0f ? t : log1pf(expf(t));
        const __nv_bfloat16 betab = __float2bfloat16_rn(sigmoid(__bfloat162float(b_bf16)));
        beta[head] = betab;
        beta_fp32[head] = __bfloat162float(betab);
        g[head] = -expf(gdn_weight(a_log[head])) * soft;
    }
}
#endif
