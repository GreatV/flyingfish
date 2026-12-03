// sm_120a low-precision attention. QK is m16n8k32.s32.s8.s8. PV is m16n8k32.f32.e4m3.e4m3.
// Dynamic shared memory is 41728 bytes. K and V tiles arrive by TMA. __maxnreg__(160).
#include "gpu_compat.cuh"
#include <cuda.h>
#include <cuda_fp8.h>
#include <stdint.h>

constexpr int kQueries = 64;
constexpr int kDim = 128;
constexpr float kAttnScale = 0x1.6a09e6p-4f;
constexpr int kSmem = 41728;
constexpr int kQ = 0;
constexpr int kK = 8192;
constexpr int kV = 16384;
constexpr int kScores = 24576;
constexpr int kQScale = 40960;
constexpr int kKScale = 41216;
constexpr int kVScale = 41472;

static_assert(kDim == 128 && kAttnScale > 0.0f, "tile");
static_assert(kQ % 1024 == 0 && kK % 1024 == 0 && kV % 1024 == 0 && kScores % 1024 == 0, "tma dest");
static_assert(kScores + kQueries * kQueries * (int)sizeof(float) == kQScale, "scores");
static_assert(kKScale + kQueries * (int)sizeof(float) == kVScale, "scales");
static_assert(kVScale + kQueries * (int)sizeof(float) == kSmem, "fp8 smem");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(mbar)), "r"(1) : "memory");
}

__device__ __forceinline__ void mbar_expect(uint64_t* mbar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(mbar)),
                 "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LOWP120_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
        "@!P1 bra LOWP120_WAIT_%=;\n\t"
        "}\n" ::"r"(smem_u32(mbar)),
        "r"(phase)
        : "memory");
}

__device__ __forceinline__ void tma_3d(void* dst, const CUtensorMap* map, uint64_t* mbar, int c0, int c1, int c2) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n" ::
            "r"(smem_u32(dst)),
        "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(mbar))
        : "memory");
}

__device__ __forceinline__ int swizzle_byte(int row, int col) {
    const int c16 = col >> 4;
    return (row << 7) + ((c16 ^ (row & 7)) << 4) + (col & 15);
}

__device__ __forceinline__ unsigned ld4_sw(const uint8_t* base, int row, int col) {
    unsigned v;
    const uint32_t addr = smem_u32(base) + static_cast<uint32_t>(swizzle_byte(row, col));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr));
    return v;
}

__device__ __forceinline__ unsigned ld4(const void* p) {
    unsigned v;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)));
    return v;
}

__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                       unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float group4(float v, bool sum) {
    if (sum) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    } else {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    }
    return v;
}
#endif

extern "C" __global__ void __maxnreg__(160)
    attention_lowp_d128_fp8(const __grid_constant__ CUtensorMap tmap_q, const __grid_constant__ CUtensorMap tmap_k,
                            const __grid_constant__ CUtensorMap tmap_v, const float* q_scale, const float* k_scale,
                            const float* v_scale, __nv_bfloat16* out, int rows, int heads) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1200
    (void)tmap_q;
    (void)tmap_k;
    (void)tmap_v;
    (void)q_scale;
    (void)k_scale;
    (void)v_scale;
    (void)out;
    (void)rows;
    (void)heads;
    FF_TRAP();
#else
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 || gridDim.y != heads || rows <= 0 ||
        heads <= 0 ||
        q_scale == nullptr || k_scale == nullptr || v_scale == nullptr || out == nullptr) {
        FF_TRAP();
        return;
    }
    const int head = static_cast<int>(blockIdx.y);
    const int q0 = static_cast<int>(blockIdx.x) * kQueries;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group = lane >> 2;
    const int thread = lane & 3;
    const int row_base = warp * 16;
    const int row0 = row_base + group;
    const int row1 = row_base + group + 8;
    const bool live0 = q0 + row0 < rows;
    const bool live1 = q0 + row1 < rows;
    extern __shared__ __align__(1024) char smem[];
    uint8_t* q_s = reinterpret_cast<uint8_t*>(smem + kQ);
    uint8_t* k_s = reinterpret_cast<uint8_t*>(smem + kK);
    uint8_t* v_s = reinterpret_cast<uint8_t*>(smem + kV);
    float* scores = reinterpret_cast<float*>(smem + kScores);
    float* qs = reinterpret_cast<float*>(smem + kQScale);
    float* ks = reinterpret_cast<float*>(smem + kKScale);
    float* vs = reinterpret_cast<float*>(smem + kVScale);
    __shared__ __align__(8) uint64_t bar_q;
    __shared__ __align__(8) uint64_t bar_k;
    __shared__ __align__(8) uint64_t bar_v;
    if (tid == 0) {
        mbar_init(&bar_q);
        mbar_init(&bar_k);
        mbar_init(&bar_v);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (tid == 0) {
        mbar_expect(&bar_q, 8192);
        tma_3d(q_s, &tmap_q, &bar_q, 0, head, q0);
    }
    mbar_wait(&bar_q, 0);
    __syncthreads();
    if (tid < kQueries) {
        const int global = q0 + tid;
        qs[tid] = global < rows ? q_scale[static_cast<long long>(global) * heads + head] : 0.0f;
    }
    float acc[16][4];
#pragma unroll
    for (int n8 = 0; n8 < 16; ++n8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n8][i] = 0.0f;
    }
    float running_max0 = -INFINITY;
    float running_max1 = -INFINITY;
    float running_sum0 = 0.0f;
    float running_sum1 = 0.0f;
    uint32_t phase_k = 0;
    uint32_t phase_v = 0;
    for (int k0 = 0; k0 < rows; k0 += kQueries) {
        if (tid == 0) {
            mbar_expect(&bar_k, 8192);
            tma_3d(k_s, &tmap_k, &bar_k, 0, k0, head);
            mbar_expect(&bar_v, 8192);
            tma_3d(v_s, &tmap_v, &bar_v, 0, k0, head);
        }
        mbar_wait(&bar_k, phase_k);
        mbar_wait(&bar_v, phase_v);
        phase_k ^= 1u;
        phase_v ^= 1u;
        __syncthreads();
        if (tid < kQueries) {
            const int key = k0 + tid;
            const bool live = key < rows;
            ks[tid] = live ? k_scale[static_cast<long long>(head) * rows + key] : 0.0f;
            vs[tid] = live ? v_scale[static_cast<long long>(head) * rows + key] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            int dot[4] = {0, 0, 0, 0};
            const int col_base = n8 * 8;
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int inner = step * 32 + 4 * thread;
                const int row = row_base + group;
                const int key = col_base + group;
                const unsigned a0 = ld4_sw(q_s, row, inner);
                const unsigned a1 = ld4_sw(q_s, row + 8, inner);
                const unsigned a2 = ld4_sw(q_s, row, inner + 16);
                const unsigned a3 = ld4_sw(q_s, row + 8, inner + 16);
                const unsigned b0 = ld4_sw(k_s, key, inner);
                const unsigned b1 = ld4_sw(k_s, key, inner + 16);
                mma_s8(dot, a0, a1, a2, a3, b0, b1);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = row_base + group + (i / 2) * 8;
                const int col = col_base + 2 * thread + (i & 1);
                float score = static_cast<float>(dot[i]) * qs[row] * ks[col] * kAttnScale;
                if (k0 + col >= rows) score = -INFINITY;
                scores[row * kQueries + col] = score;
            }
        }
        __syncthreads();
        float tile_max0 = -INFINITY;
        float tile_max1 = -INFINITY;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float peak0 = 0.0f;
        float peak1 = 0.0f;
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int col0 = n8 * 8 + 2 * thread;
            const int col1 = col0 + 1;
            tile_max0 = fmaxf(tile_max0, fmaxf(scores[row0 * kQueries + col0], scores[row0 * kQueries + col1]));
            tile_max1 = fmaxf(tile_max1, fmaxf(scores[row1 * kQueries + col0], scores[row1 * kQueries + col1]));
        }
        tile_max0 = group4(tile_max0, false);
        tile_max1 = group4(tile_max1, false);
        const float new0 = live0 ? fmaxf(running_max0, tile_max0) : tile_max0;
        const float new1 = live1 ? fmaxf(running_max1, tile_max1) : tile_max1;
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int col0 = n8 * 8 + 2 * thread;
            const int col1 = col0 + 1;
            const int cols[2] = {col0, col1};
#pragma unroll
            for (int which = 0; which < 2; ++which) {
                const int row = which == 0 ? row0 : row1;
                const float base = which == 0 ? new0 : new1;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float raw = scores[row * kQueries + cols[c]];
                    const float e = raw == -INFINITY ? 0.0f : expf(raw - base);
                    scores[row * kQueries + cols[c]] = e;
                    const float weight = e * vs[cols[c]];
                    if (which == 0) {
                        sum0 += e;
                        peak0 = fmaxf(peak0, fabsf(weight));
                    } else {
                        sum1 += e;
                        peak1 = fmaxf(peak1, fabsf(weight));
                    }
                }
            }
        }
        sum0 = group4(sum0, true);
        sum1 = group4(sum1, true);
        peak0 = group4(peak0, false);
        peak1 = group4(peak1, false);
        const float alpha0 = live0 && k0 > 0 ? expf(running_max0 - new0) : 0.0f;
        const float alpha1 = live1 && k0 > 0 ? expf(running_max1 - new1) : 0.0f;
        if (live0) {
            running_max0 = new0;
            running_sum0 = fmaf(running_sum0, alpha0, sum0);
        }
        if (live1) {
            running_max1 = new1;
            running_sum1 = fmaf(running_sum1, alpha1, sum1);
        }
        const float p_scale0 = peak0 * (1.0f / 448.0f);
        const float p_scale1 = peak1 * (1.0f / 448.0f);
        const float inv0 = 1.0f / fmaxf(p_scale0, 1.0e-12f);
        const float inv1 = 1.0f / fmaxf(p_scale1, 1.0e-12f);
#pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            acc[n8][0] = live0 ? acc[n8][0] * alpha0 : 0.0f;
            acc[n8][1] = live0 ? acc[n8][1] * alpha0 : 0.0f;
            acc[n8][2] = live1 ? acc[n8][2] * alpha1 : 0.0f;
            acc[n8][3] = live1 ? acc[n8][3] * alpha1 : 0.0f;
        }
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int col0 = n8 * 8 + 2 * thread;
            const int col1 = col0 + 1;
            const int cols[2] = {col0, col1};
#pragma unroll
            for (int which = 0; which < 2; ++which) {
                const int row = which == 0 ? row0 : row1;
                const float inv = which == 0 ? inv0 : inv1;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float weight = scores[row * kQueries + cols[c]] * vs[cols[c]];
                    k_s[row * kQueries + cols[c]] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                        fminf(448.0f, fmaxf(-448.0f, weight * inv)), __NV_SATFINITE, __NV_E4M3));
                }
            }
        }
        __syncthreads();
        for (int n = tid; n < kQueries * kDim; n += 128) {
            const int key = n >> 7;
            const int ch = n & 127;
            reinterpret_cast<uint8_t*>(scores)[ch * kQueries + key] = v_s[swizzle_byte(key, ch)];
        }
        __syncthreads();
        uint8_t* p = k_s;
        uint8_t* vt = reinterpret_cast<uint8_t*>(scores);
#pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int col_base = n8 * 8;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int inner = step * 32 + 4 * thread;
                const int row = row_base + group;
                const int channel = col_base + group;
                const unsigned a0 = ld4(p + row * kQueries + inner);
                const unsigned a1 = ld4(p + (row + 8) * kQueries + inner);
                const unsigned a2 = ld4(p + row * kQueries + inner + 16);
                const unsigned a3 = ld4(p + (row + 8) * kQueries + inner + 16);
                const unsigned b0 = ld4(vt + channel * kQueries + inner);
                const unsigned b1 = ld4(vt + channel * kQueries + inner + 16);
                mma_e4m3(c, a0, a1, a2, a3, b0, b1);
            }
            acc[n8][0] = fmaf(c[0], p_scale0, acc[n8][0]);
            acc[n8][1] = fmaf(c[1], p_scale0, acc[n8][1]);
            acc[n8][2] = fmaf(c[2], p_scale1, acc[n8][2]);
            acc[n8][3] = fmaf(c[3], p_scale1, acc[n8][3]);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
    }
    if (live0 && running_sum0 == 0.0f) FF_TRAP();
    if (live1 && running_sum1 == 0.0f) FF_TRAP();
    float* park0 = reinterpret_cast<float*>(q_s);
    float* park1 = reinterpret_cast<float*>(k_s);
    float* park2 = reinterpret_cast<float*>(v_s);
    float* park3 = scores;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        park0[tid * 16 + i] = acc[i >> 2][i & 3];
        park1[tid * 16 + i] = acc[4 + (i >> 2)][i & 3];
        park2[tid * 16 + i] = acc[8 + (i >> 2)][i & 3];
        park3[tid * 16 + i] = acc[12 + (i >> 2)][i & 3];
    }
    const float inv_sum0 = 1.0f / running_sum0;
    const float inv_sum1 = 1.0f / running_sum1;
#pragma unroll
    for (int n8 = 0; n8 < 16; ++n8) {
        float* park = park0;
        int slot = n8;
        if (n8 >= 12) {
            park = park3;
            slot = n8 - 12;
        } else if (n8 >= 8) {
            park = park2;
            slot = n8 - 8;
        } else if (n8 >= 4) {
            park = park1;
            slot = n8 - 4;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool live = i < 2 ? live0 : live1;
            if (!live) continue;
            const int row = q0 + row_base + group + (i / 2) * 8;
            const int col = n8 * 8 + 2 * thread + (i & 1);
            const float inv = i < 2 ? inv_sum0 : inv_sum1;
            const float value = park[tid * 16 + slot * 4 + i] * inv;
            if (!isfinite(value)) FF_TRAP();
            out[(static_cast<long long>(row) * heads + head) * kDim + col] = __float2bfloat16_rn(value);
        }
    }
#endif
}
