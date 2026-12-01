#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Hopper sm_90a warp-specialized TMA + WGMMA ping-pong bidirectional single-PV attention.
// 3 warp groups (384 threads): WG0 TMA producer (40 regs), WG1 & WG2 ping-pong consumers (232 regs each, 64 Q rows each).
// D=128: BQ=128, BK=128, STAGES=3, SMEM=229,504 B. D=64: BQ=128, BK=128, STAGES=4, SMEM=147,712 B.

namespace attn_sm90 {

constexpr float LOG2_E = 1.44269504088896340736f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

template <int N>
__device__ __forceinline__ void reg_dec() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
#endif
}

template <int N>
__device__ __forceinline__ void reg_inc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
#endif
}

__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* mbar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(bytes) : "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive(uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
#endif
}

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint32_t addr = smem_u32(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "SM90_MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra SM90_MBAR_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
#endif
}

__device__ __forceinline__ void tma_load_3d(
    void* dst, const CUtensorMap* tmap, uint64_t* mbar, int c0, int c1, int c2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint32_t dst_addr = smem_u32(dst);
    const uint32_t mbar_addr = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr) : "memory");
#endif
}

__device__ __forceinline__ void bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void bar_arrive(int id, int threads) {
    asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#endif
}

// 128B swizzle descriptor: mode=1 (bits 62..63), SBO=1024B>>4=64 (bits 32..45), LBO=16B>>4=1 (bits 16..29).
__device__ __forceinline__ uint64_t make_desc_128b(uint32_t smem_addr) {
    const uint64_t start = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    return start | (1ULL << 16) | (64ULL << 32) | (1ULL << 62);
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_ss(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        " %64, %65, %66, 1, 1, 0, 0;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
#endif
}

__device__ __forceinline__ void wgmma_m64n64k16_rs_transb(
    float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        " {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
#endif
}

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t x;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(x) : "f"(a), "f"(b));
    return x;
}

__device__ __forceinline__ float shfl_bfly_f32(float v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask);
}

template <int D, int STAGES>
__device__ __forceinline__ void run_bidir_single_pv(
    const CUtensorMap* __restrict__ tmap_q,
    const CUtensorMap* __restrict__ tmap_k,
    const CUtensorMap* __restrict__ tmap_v,
    uint16_t* __restrict__ out,
    float* __restrict__ lse,
    int row_offset,
    int rows,
    int keys,
    int q_heads,
    int group,
    float scale) {
    static_assert(D == 64 || D == 128, "sm90 attention supports D=64 and D=128");
    constexpr int BQ_WG = 64;
    constexpr int BQ = 128;
    constexpr int BK = 128;
    constexpr int SLABS = D / 64;
    constexpr int Q_WG_BYTES = BQ_WG * D * 2;
    constexpr int KV_STAGE_BYTES = BK * D * 2;
    constexpr int Q_TOTAL_BYTES = 2 * Q_WG_BYTES;
    constexpr int KV_TOTAL_BYTES = STAGES * 2 * KV_STAGE_BYTES;
    constexpr int MBAR_COUNT = 2 + 4 * STAGES;
    constexpr int MBAR_BYTES = ((MBAR_COUNT * 8 + 127) / 128) * 128;
    constexpr int TOTAL_SMEM = Q_TOTAL_BYTES + KV_TOTAL_BYTES + MBAR_BYTES;
    static_assert((Q_TOTAL_BYTES + KV_TOTAL_BYTES) % 128 == 0, "mbarriers require 128B alignment");
    static_assert((D == 128 && STAGES == 3 && TOTAL_SMEM == 229504) ||
                      (D == 64 && STAGES == 4 && TOTAL_SMEM == 147712),
                  "sm90 attention SMEM layout mismatch");

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* smem_q = smem;
    uint8_t* smem_k = smem + Q_TOTAL_BYTES;
    uint8_t* smem_v = smem_k + STAGES * KV_STAGE_BYTES;
    uint64_t* mbar_base = reinterpret_cast<uint64_t*>(smem + Q_TOTAL_BYTES + KV_TOTAL_BYTES);
    uint64_t* mbar_q = mbar_base;
    uint64_t* mbar_k_full = mbar_q + 2;
    uint64_t* mbar_v_full = mbar_k_full + STAGES;
    uint64_t* mbar_k_empty = mbar_v_full + STAGES;
    uint64_t* mbar_v_empty = mbar_k_empty + STAGES;

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int tid_wg = tid & 127;
    const int q_tile = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int kv_head = head / group;
    const int qstart = q_tile * BQ;
    const int num_k_tiles = (keys + BK - 1) / BK;

    if (tid == 0) {
        mbar_init(&mbar_q[0], 1);
        mbar_init(&mbar_q[1], 1);
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(&mbar_k_full[s], 1);
            mbar_init(&mbar_v_full[s], 1);
            mbar_init(&mbar_k_empty[s], 256);
            mbar_init(&mbar_v_empty[s], 256);
        }
        mbar_fence_init();
    }
    __syncthreads();

    if (wg == 0) {
        reg_dec<40>();
        if (tid_wg == 0) {
            for (int cwg = 0; cwg < 2; ++cwg) {
                uint8_t* q_dst = smem_q + cwg * Q_WG_BYTES;
                mbar_arrive_expect_tx(&mbar_q[cwg], Q_WG_BYTES);
#pragma unroll
                for (int sl = 0; sl < SLABS; ++sl) {
                    tma_load_3d(q_dst + sl * (BQ_WG * 64 * 2), tmap_q, &mbar_q[cwg],
                                sl * 64, head, row_offset + qstart + cwg * BQ_WG);
                }
            }
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int s = kt % STAGES;
                const uint32_t phase = static_cast<uint32_t>((kt / STAGES) & 1);
                const int k_row = row_offset + kt * BK;
                if (kt >= STAGES) {
                    mbar_wait(&mbar_k_empty[s], phase ^ 1u);
                }
                uint8_t* k_dst = smem_k + s * KV_STAGE_BYTES;
                mbar_arrive_expect_tx(&mbar_k_full[s], KV_STAGE_BYTES);
#pragma unroll
                for (int sl = 0; sl < SLABS; ++sl) {
                    tma_load_3d(k_dst + sl * (BK * 64 * 2), tmap_k, &mbar_k_full[s],
                                sl * 64, k_row, kv_head);
                }
                if (kt >= STAGES) {
                    mbar_wait(&mbar_v_empty[s], phase ^ 1u);
                }
                uint8_t* v_dst = smem_v + s * KV_STAGE_BYTES;
                mbar_arrive_expect_tx(&mbar_v_full[s], KV_STAGE_BYTES);
#pragma unroll
                for (int sl = 0; sl < SLABS; ++sl) {
                    tma_load_3d(v_dst + sl * (BK * 64 * 2), tmap_v, &mbar_v_full[s],
                                sl * 64, k_row, kv_head);
                }
            }
        }
        return;
    }

    reg_inc<232>();
    const int cwg = wg - 1;
    const int my_bar = cwg + 1;
    const int other_bar = 2 - cwg;
    const int warp = tid_wg >> 5;
    const int lane = tid_wg & 31;
    const int group_id = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const uint32_t q_base_addr = smem_u32(smem_q + cwg * Q_WG_BYTES);

    float o[SLABS][32];
#pragma unroll
    for (int sl = 0; sl < SLABS; ++sl) {
#pragma unroll
        for (int i = 0; i < 32; ++i) o[sl][i] = 0.0f;
    }
    float peak0 = -INFINITY;
    float peak1 = -INFINITY;
    float denom0 = 0.0f;
    float denom1 = 0.0f;
    const float scale_log2 = scale * LOG2_E;

    mbar_wait(&mbar_q[cwg], 0u);
    if (cwg == 1) {
        bar_sync(my_bar, 256);
    }

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int s_idx = kt % STAGES;
        const uint32_t phase = static_cast<uint32_t>((kt / STAGES) & 1);
        const uint32_t k_base_addr = smem_u32(smem_k + s_idx * KV_STAGE_BYTES);
        const uint32_t v_base_addr = smem_u32(smem_v + s_idx * KV_STAGE_BYTES);

        if (kt > 0) {
            bar_sync(my_bar, 256);
        }
        mbar_wait(&mbar_k_full[s_idx], phase);

        float scores[64];
        wgmma_fence();
#pragma unroll
        for (int sl = 0; sl < SLABS; ++sl) {
            const uint64_t qa0 = make_desc_128b(q_base_addr + sl * (BQ_WG * 64 * 2));
            const uint64_t kb0 = make_desc_128b(k_base_addr + sl * (BK * 64 * 2));
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const uint64_t qa = qa0 + static_cast<uint64_t>(ki * 2);
                const uint64_t kb = kb0 + static_cast<uint64_t>(ki * 2);
                if (sl == 0 && ki == 0) {
                    wgmma_m64n128k16_ss<0>(scores, qa, kb);
                } else {
                    wgmma_m64n128k16_ss<1>(scores, qa, kb);
                }
            }
        }
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(&mbar_k_empty[s_idx]);
        bar_arrive(other_bar, 256);

        const int key_base = kt * BK;
        const bool masked = (key_base + BK > keys);
        float next0 = peak0;
        float next1 = peak1;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            if (masked) {
                const int col = key_base + q * 8 + t2;
                if (col >= keys) {
                    scores[q * 4 + 0] = -INFINITY;
                    scores[q * 4 + 2] = -INFINITY;
                }
                if (col + 1 >= keys) {
                    scores[q * 4 + 1] = -INFINITY;
                    scores[q * 4 + 3] = -INFINITY;
                }
            }
            next0 = fmaxf(next0, fmaxf(scores[q * 4 + 0], scores[q * 4 + 1]));
            next1 = fmaxf(next1, fmaxf(scores[q * 4 + 2], scores[q * 4 + 3]));
        }
        next0 = fmaxf(next0, shfl_bfly_f32(next0, 1));
        next0 = fmaxf(next0, shfl_bfly_f32(next0, 2));
        next1 = fmaxf(next1, shfl_bfly_f32(next1, 1));
        next1 = fmaxf(next1, shfl_bfly_f32(next1, 2));

        const float neg_peak0 = -next0 * scale_log2;
        const float neg_peak1 = -next1 * scale_log2;
        const float alpha0 = ex2_approx((peak0 - next0) * scale_log2);
        const float alpha1 = ex2_approx((peak1 - next1) * scale_log2);
        peak0 = next0;
        peak1 = next1;

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        uint32_t p_reg[8][4];
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const float a = ex2_approx(__fmaf_rn(scores[q * 4 + 0], scale_log2, neg_peak0));
            const float b = ex2_approx(__fmaf_rn(scores[q * 4 + 1], scale_log2, neg_peak0));
            const float c = ex2_approx(__fmaf_rn(scores[q * 4 + 2], scale_log2, neg_peak1));
            const float d = ex2_approx(__fmaf_rn(scores[q * 4 + 3], scale_log2, neg_peak1));
            sum0 += a + b;
            sum1 += c + d;
            p_reg[q >> 1][(q & 1) * 2 + 0] = pack_bf16x2(a, b);
            p_reg[q >> 1][(q & 1) * 2 + 1] = pack_bf16x2(c, d);
        }
        denom0 = denom0 * alpha0 + sum0;
        denom1 = denom1 * alpha1 + sum1;

#pragma unroll
        for (int sl = 0; sl < SLABS; ++sl) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                o[sl][q * 4 + 0] *= alpha0;
                o[sl][q * 4 + 1] *= alpha0;
                o[sl][q * 4 + 2] *= alpha1;
                o[sl][q * 4 + 3] *= alpha1;
            }
        }

        bar_sync(my_bar, 256);
        mbar_wait(&mbar_v_full[s_idx], phase);

        wgmma_fence();
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const uint64_t k_off = static_cast<uint64_t>(ki * 128);
#pragma unroll
            for (int sl = 0; sl < SLABS; ++sl) {
                const uint64_t vb = make_desc_128b(v_base_addr + sl * (BK * 64 * 2)) + k_off;
                wgmma_m64n64k16_rs_transb(
                    o[sl], p_reg[ki][0], p_reg[ki][1], p_reg[ki][2], p_reg[ki][3], vb);
            }
        }
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(&mbar_v_empty[s_idx]);
        if (cwg == 0 || kt + 1 < num_k_tiles) {
            bar_arrive(other_bar, 256);
        }
    }

    denom0 += shfl_bfly_f32(denom0, 1);
    denom0 += shfl_bfly_f32(denom0, 2);
    denom1 += shfl_bfly_f32(denom1, 1);
    denom1 += shfl_bfly_f32(denom1, 2);
    const float inv0 = rcp_approx(denom0);
    const float inv1 = rcp_approx(denom1);

    const int r0 = qstart + cwg * BQ_WG + warp * 16 + group_id;
    const int r1 = r0 + 8;
    if ((lane & 3) == 0) {
        if (r0 < rows) {
            lse[static_cast<size_t>(head) * rows + r0] = peak0 * scale + logf(denom0);
        }
        if (r1 < rows) {
            lse[static_cast<size_t>(head) * rows + r1] = peak1 * scale + logf(denom1);
        }
    }

    const size_t row_elems = static_cast<size_t>(q_heads) * D;
    const size_t head_off = static_cast<size_t>(head) * D;
    if (r0 < rows) {
        uint16_t* dst0 = out + static_cast<size_t>(r0) * row_elems + head_off;
#pragma unroll
        for (int sl = 0; sl < SLABS; ++sl) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const uint32_t packed = pack_bf16x2(o[sl][q * 4 + 0] * inv0, o[sl][q * 4 + 1] * inv0);
                *reinterpret_cast<uint32_t*>(dst0 + sl * 64 + q * 8 + t2) = packed;
            }
        }
    }
    if (r1 < rows) {
        uint16_t* dst1 = out + static_cast<size_t>(r1) * row_elems + head_off;
#pragma unroll
        for (int sl = 0; sl < SLABS; ++sl) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const uint32_t packed = pack_bf16x2(o[sl][q * 4 + 2] * inv1, o[sl][q * 4 + 3] * inv1);
                *reinterpret_cast<uint32_t*>(dst1 + sl * 64 + q * 8 + t2) = packed;
            }
        }
    }
}

}  // namespace attn_sm90

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d128_bidir_single_pv(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* out,
    float* lse,
    int rows,
    int keys,
    int q_heads,
    int group,
    float scale) {
    attn_sm90::run_bidir_single_pv<128, 3>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, rows, keys, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d64_bidir_windows_single_pv(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* out,
    float* lse,
    const uint32_t* offsets,
    int windows,
    int total_rows,
    int q_heads,
    float scale) {
    const int win = static_cast<int>(blockIdx.z);
    if (win >= windows) return;
    const int first = static_cast<int>(offsets[win]);
    const int end = static_cast<int>(offsets[win + 1]);
    if (first >= end || end > total_rows) __trap();
    const int win_rows = end - first;
    if (static_cast<int>(blockIdx.x) * 128 >= win_rows) return;
    uint16_t* win_out = out + static_cast<size_t>(first) * q_heads * 64;
    float* win_lse = lse + static_cast<size_t>(first) * q_heads;
    attn_sm90::run_bidir_single_pv<64, 4>(
        &tmap_q, &tmap_k, &tmap_v, win_out, win_lse, first, win_rows, win_rows, q_heads, 1, scale);
}
