// GDN recurrent core, per v-head and per row:
//     S     = S * exp(g)                       <- decay first
//     kv    = k^T S                            <- read from the decayed S
//     delta = (v - kv) * beta
//     S     = S + k (x) delta                  <- rank-one, thread-local
//     o     = q^T S                            <- read from the updated S
// In matrix form from the model definition:
//     S_t = exp(g_t)(I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
//     o_t = q_t^T S_t
//
// S[:, j] is independent across the value axis; no cross-split reduction.
// All state math is FP32. The caller applies FP32 L2 normalization and scales q
// by 1/sqrt(HEAD_K). SINGLE requires valid_rows == 1; otherwise valid_rows in
// [1, bound], bound <= 16 (h32) or 5 (h48).
// launch: grid (VSPLIT, NUM_V_HEADS), block GDN_THREADS.
#pragma once
#include "../arch/gpu_compat.cuh"
#include <stdint.h>
#include "../quant/q38_contract.cuh"
#include "gdn_half.cuh"
#include "gdn_gate.cuh"

#define GDN_THREADS 512
#ifndef GDN_HEADS
#define GDN_HEADS 48
#endif
#define GDN_DK      128
#define GDN_DV      128

__device__ __forceinline__ __nv_bfloat16 gdn_norm_scale_mode3(
        float a, float inv, __nv_bfloat16 weight, __nv_bfloat16 gate) {
    float result = __fmul_rn(a, inv);
    result = bround(__fmul_rn(bround(result), __bfloat162float(weight)));
    result = __fmul_rn(result, silu(__bfloat162float(gate)));
    return __float2bfloat16_rn(result);
}

template <int VSPLIT, bool SINGLE, bool SNAPSHOT = false, bool CHANNEL_G = false, bool MASKED = false,
          bool FUSED_NORM = false>
__device__
void gdn_recurrent_t(
        const float* __restrict__ q,      // FP32 [bound, HEADS, DK]
        const float* __restrict__ k,
        const float* __restrict__ v,
        const float* __restrict__ beta,   // FP32 [bound, HEADS]
        const float* __restrict__ g,
        float* __restrict__ S,            // FP32 [HEADS, DK, DV]
        __nv_bfloat16* __restrict__ out,  // BF16 [bound, HEADS, DV]
        const Q38SequenceFields* __restrict__ meta, int bound, float* snapshots,
        const int* valid = nullptr,
        const __nv_bfloat16* norm_gate = nullptr,
        const __nv_bfloat16* norm_weight = nullptr,
        float norm_eps = 0.0f,
        unsigned* norm_state = nullptr) {
    static_assert(!FUSED_NORM || (SINGLE && VSPLIT == 2 && !SNAPSHOT && !CHANNEL_G && !MASKED),
                  "fused norm requires the single-row VSPLIT=2 core");
    constexpr int VW = GDN_DV / VSPLIT;
    const int head = blockIdx.y;
    const int j0 = blockIdx.x * VW;
    const int tid = threadIdx.x;

    if (VSPLIT < 1 || VSPLIT > 4 || blockDim.x != GDN_THREADS ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 ||
        gridDim.y != GDN_HEADS || gridDim.x != VSPLIT ||
        !aligned16(q) || !aligned16(k) || !aligned16(v) ||
        !aligned16(S) || !aligned16(out)) {
        __trap(); return;
    }
    if constexpr (FUSED_NORM) {
        if (!norm_gate || !norm_weight || !norm_state || !(norm_eps > 0.0f) ||
            !isfinite(norm_eps) ||
            (reinterpret_cast<uintptr_t>(norm_gate) & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(norm_weight) & 7u) != 0u) {
            __trap(); return;
        }
    }
    if (SNAPSHOT && !aligned16(snapshots)) { __trap(); return; }
    const int prefix = MASKED ? 0 : meta->prefix;
    const int valid_rows = MASKED ? bound : meta->valid_rows;
    if constexpr (MASKED) {
        if (bound < 1 || bound > 32 || !valid || !aligned16(beta) || !aligned16(g)) {
            __trap(); return;
        }
    } else if (SINGLE) {
        if (valid_rows != 1 || prefix < 0 || meta->causal != 1 ||
            meta->key_count != prefix + valid_rows || meta->capacity < meta->key_count) {
            __trap(); return;
        }
    } else {
        constexpr int row_limit = GDN_HEADS == 32 ? 16 : 5;
        if (bound < 1 || bound > row_limit || valid_rows < 1 || valid_rows > bound || prefix < 0 || meta->causal != 1 ||
            meta->key_count != prefix + valid_rows || meta->capacity < meta->key_count) {
            __trap(); return;
        }
    }

    // 512 threads tile the [DK][VW] state as 16 row groups x 32 column groups, RT x TC each.
    // Loops indexing Sr are fully unrolled.
    constexpr int RT = GDN_DK / 16, TC = VW / 32, TG = GDN_DK / RT;
    const int ti = tid / 32, tj = tid % 32;
    const int i0 = ti * RT, jb = tj * TC;

    extern __shared__ float smem[];
    float* const sRed = smem;                    // [TG][VW]: the two cross-thread reductions

    float Sr[RT][TC];
    #pragma unroll
    for (int a = 0; a < RT; ++a)
        #pragma unroll
        for (int b = 0; b < TC; ++b)
            Sr[a][b] = S[(size_t)head * GDN_DK * GDN_DV + (i0 + a) * GDN_DV + j0 + jb + b];

    const int rows = SINGLE ? 1 : valid_rows;
    for (int row = 0; row < rows; ++row) {
    if constexpr (MASKED) {
        if (!valid[row]) {
            if (ti == 0) {
                #pragma unroll
                for (int b = 0; b < TC; ++b)
                    out[((size_t)row * GDN_HEADS + head) * GDN_DV + j0 + jb + b] = __float2bfloat16_rn(0.0f);
            }
            continue;
        }
    }
    const float gv = CHANNEL_G ? 0.0f : g[row * GDN_HEADS + head];
    const float bv = beta[row * GDN_HEADS + head];
    const size_t kv0 = ((size_t)row * GDN_HEADS + head) * GDN_DK;

    float dl[TC];
    if constexpr (CHANNEL_G) {
        float alpha[RT];
        #pragma unroll
        for (int a = 0; a < RT; ++a)
            alpha[a] = __expf(gdn_gate_global<true, GDN_HEADS, GDN_DK>(g, row, head, i0 + a));
        #pragma unroll
        for (int a = 0; a < RT; ++a)
            #pragma unroll
            for (int b = 0; b < TC; ++b) Sr[a][b] *= alpha[a];
    } else {
        const float alpha = __expf(gv);
        #pragma unroll
        for (int a = 0; a < RT; ++a)
            #pragma unroll
            for (int b = 0; b < TC; ++b) Sr[a][b] *= alpha;
    }
    __syncthreads();

    // 2. kv = k^T S from the decayed S; one staged partial per row group.
    #pragma unroll
    for (int b = 0; b < TC; ++b) {
        float p = 0.0f;
        #pragma unroll
        for (int a = 0; a < RT; ++a) p = fmaf(k[kv0 + i0 + a], Sr[a][b], p);
        sRed[ti * VW + jb + b] = p;
    }
    __syncthreads();
    #pragma unroll
    for (int b = 0; b < TC; ++b) {
        float kv = 0.0f;
        for (int u = 0; u < TG; ++u) kv += sRed[u * VW + jb + b];
        dl[b] = (v[((size_t)row * GDN_HEADS + head) * GDN_DV + j0 + jb + b] - kv) * bv;
    }

    // 3. Rank-one update, thread-local.
    #pragma unroll
    for (int a = 0; a < RT; ++a) {
        const float ka = k[kv0 + i0 + a];
        #pragma unroll
        for (int b = 0; b < TC; ++b) Sr[a][b] = fmaf(ka, dl[b], Sr[a][b]);
    }
    __syncthreads();

    // The last verify row is not snapshotted; snapshot_row reads rows < live only.
    // float2 stores: TC and every (j0 + jb) are even.
    if (SNAPSHOT && row + 1 < valid_rows) {
        static_assert(TC % 2 == 0, "float2 snapshot stores need even TC");
        #pragma unroll
        for (int a = 0; a < RT; ++a) {
            float2* dst = reinterpret_cast<float2*>(
                snapshots + ((size_t)row * GDN_HEADS + head) * GDN_DK * GDN_DV +
                (i0 + a) * GDN_DV + j0 + jb);
            #pragma unroll
            for (int b2 = 0; b2 < TC / 2; ++b2)
                dst[b2] = make_float2(Sr[a][2 * b2], Sr[a][2 * b2 + 1]);
        }
    }
    // 4. o = q^T S from the updated S. SINGLE stores from every row group.
    #pragma unroll
    for (int b = 0; b < TC; ++b) {
        float p = 0.0f;
        #pragma unroll
        for (int a = 0; a < RT; ++a) p = fmaf(q[kv0 + i0 + a], Sr[a][b], p);
        sRed[ti * VW + jb + b] = p;
    }
    __syncthreads();
    #pragma unroll
    for (int b = 0; b < TC; ++b) {
        float o = 0.0f;
        for (int u = 0; u < TG; ++u) o += sRed[u * VW + jb + b];
        if constexpr (FUSED_NORM) {
            if (ti == 0) out[((size_t)row * GDN_HEADS + head) * GDN_DV + j0 + jb + b] = __float2bfloat16_rn(o);
        } else if (SINGLE || ti == 0) out[((size_t)row * GDN_HEADS + head) * GDN_DV + j0 + jb + b] = __float2bfloat16_rn(o);
    }

        if (!SINGLE) __syncthreads();
    }

    // 5. Write the state back.
    #pragma unroll
    for (int a = 0; a < RT; ++a)
        #pragma unroll
        for (int b = 0; b < TC; ++b)
            S[(size_t)head * GDN_DK * GDN_DV + (i0 + a) * GDN_DV + j0 + jb + b] = Sr[a][b];

    if constexpr (FUSED_NORM) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        __trap();
#else
        if (ti == 0) {
            const int lane = tj;
            __syncwarp();
            __threadfence();
            __syncwarp();
            unsigned* const state = norm_state + (size_t)head * 4u;
            unsigned generation = 0u;
            unsigned last_flag = 0u;
            unsigned invalid = 0u;
            if (lane == 0) {
                generation = *(volatile unsigned*)(state + 0);
                *(volatile unsigned*)(state + 2 + blockIdx.x) = generation + 1u;
                __threadfence();
                const unsigned old = atomicAdd(state + 1, 1u);
                if (old == 1u) {
                    __threadfence();
                    volatile unsigned* const flags =
                        reinterpret_cast<volatile unsigned*>(state + 2);
                    if (flags[0] != generation + 1u || flags[1] != generation + 1u) {
                        invalid = 1u;
                    } else {
                        state[1] = 0u;
                        state[2] = 0u;
                        state[3] = 0u;
                        *(volatile unsigned*)(state + 0) = generation + 1u;
                        __threadfence();
                        last_flag = 1u;
                    }
                } else if (old != 0u) {
                    invalid = 1u;
                }
            }
            const unsigned bad = __shfl_sync(0xffffffffu, invalid, 0);
            if (bad) {
                __trap();
                return;
            }
            const unsigned last = __shfl_sync(0xffffffffu, last_flag, 0);
            if (last) {
                __threadfence();
                __nv_bfloat16* const out_base = out + (size_t)head * GDN_DV;
                const __nv_bfloat16* const gate_base = norm_gate + (size_t)head * GDN_DV;
                union Bf16Vec4 {
                    uint2 u;
                    __nv_bfloat162 h[2];
                    __nv_bfloat16 e[4];
                };
                Bf16Vec4 vx, vw, vz, vy;
                vx.u = reinterpret_cast<const uint2*>(out_base)[lane];
                const float2 f0 = __bfloat1622float2(vx.h[0]);
                const float2 f1 = __bfloat1622float2(vx.h[1]);
                float r0 = __fmul_rn(f0.x, f0.x);
                float r1 = __fmul_rn(f0.y, f0.y);
                float r2 = __fmul_rn(f1.x, f1.x);
                float r3 = __fmul_rn(f1.y, f1.y);
                #pragma unroll
                for (int delta = 4; delta >= 1; delta >>= 1) {
                    r0 = __fadd_rn(r0, __shfl_down_sync(0xffffffffu, r0, delta));
                    r1 = __fadd_rn(r1, __shfl_down_sync(0xffffffffu, r1, delta));
                    r2 = __fadd_rn(r2, __shfl_down_sync(0xffffffffu, r2, delta));
                    r3 = __fadd_rn(r3, __shfl_down_sync(0xffffffffu, r3, delta));
                }
                float ww = __fadd_rn(__fadd_rn(r0, r2), __fadd_rn(r1, r3));
                ww = __fadd_rn(ww, __shfl_down_sync(0xffffffffu, ww, 16));
                ww = __fadd_rn(ww, __shfl_down_sync(0xffffffffu, ww, 8));
                float inv = (lane == 0)
                    ? rsqrtf(__fadd_rn(__fmul_rn(ww, 1.0f / 128.0f), norm_eps))
                    : 0.0f;
                inv = __shfl_sync(0xffffffffu, inv, 0);
                vw.u = reinterpret_cast<const uint2*>(norm_weight)[lane];
                vz.u = reinterpret_cast<const uint2*>(gate_base)[lane];
                vy.e[0] = gdn_norm_scale_mode3(f0.x, inv, vw.e[0], vz.e[0]);
                vy.e[1] = gdn_norm_scale_mode3(f0.y, inv, vw.e[1], vz.e[1]);
                vy.e[2] = gdn_norm_scale_mode3(f1.x, inv, vw.e[2], vz.e[2]);
                vy.e[3] = gdn_norm_scale_mode3(f1.y, inv, vw.e[3], vz.e[3]);
                reinterpret_cast<uint2*>(out_base)[lane] = vy.u;
                __threadfence();
            }
        }
#endif
    }
}
