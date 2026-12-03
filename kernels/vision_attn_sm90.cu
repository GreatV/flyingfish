// Hopper sm_90a warp-specialized TMA + WGMMA ping-pong vision attention (HQ=16, D=72, BF16, non-causal).
// 3 warpgroups (384 threads): WG0 TMA producer (40 regs), WG1 & WG2 consumers (232 regs each, 64 rows each).
// Tile: BQ=128 (2x64), BK=128, STAGES=2, 2x 64-elem (128B swizzle) slabs (Slab 1 d=64..71 + TMA OOB zeros).
// SMEM: Q 2*16384 + K 2*32768 + V 2*32768 + mbar 256 = 164,096 B (<= 228 KiB Hopper opt-in).
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace vision_attn_sm90 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
constexpr int HQ = 16;
constexpr int D = 72;
constexpr int BQ_WG = 64;
constexpr int BQ = 128;
constexpr int BK = 128;
constexpr int STAGES = 2;
constexpr int SLABS = 2;
constexpr int SLAB_ELEMS = 64;
constexpr int Q_SLAB_BYTES = BQ_WG * SLAB_ELEMS * 2;   // 8,192 B
constexpr int Q_WG_BYTES = SLABS * Q_SLAB_BYTES;       // 16,384 B
constexpr int KV_SLAB_BYTES = BK * SLAB_ELEMS * 2;     // 16,384 B
constexpr int KV_STAGE_BYTES = SLABS * KV_SLAB_BYTES;  // 32,768 B
constexpr int Q_TOTAL_BYTES = 2 * Q_WG_BYTES;          // 32,768 B
constexpr int KV_TOTAL_BYTES = STAGES * 2 * KV_STAGE_BYTES;  // 131,072 B
constexpr int MBAR_BYTES = 256;
constexpr int TOTAL_SMEM = Q_TOTAL_BYTES + KV_TOTAL_BYTES + MBAR_BYTES;  // 164,096 B
constexpr float SCALE = 0.11785113066434860f;  // 72**-0.5 in f32
constexpr float LOG2_E = 1.4426950408889634f;
constexpr float NEG_INF_SENTINEL = -3.0e38f;

static_assert(Q_SLAB_BYTES == 8192 && KV_SLAB_BYTES == 16384, "128B swizzle 1024B alignment");
static_assert((Q_TOTAL_BYTES + KV_TOTAL_BYTES) % 128 == 0, "mbarrier 128B alignment");
static_assert(TOTAL_SMEM == 164096, "vision_attn_sm90 SMEM layout mismatch");
#endif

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
        "VIS_SM90_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra VIS_SM90_WAIT_%=;\n"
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

__device__ __forceinline__ void bar_sync(int id, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(count) : "memory");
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

__device__ __forceinline__ void wgmma_m64n8k16_rs_transb(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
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

__device__ __forceinline__ void guard_geometry(
    const int* cu, const int* kb, int nblocks, int rows, int krows) {
    if (nblocks <= 0 || rows <= 0 || krows <= 0) __trap();
    if (cu[0] != 0 || kb[0] != 0) __trap();
    const uint64_t max_rows = static_cast<uint64_t>(gridDim.x) * BQ;
    for (int b = 0; b < nblocks; ++b) {
        const int c0 = cu[b];
        const int c1 = cu[b + 1];
        const int k0 = kb[b];
        const int k1 = kb[b + 1];
        if (c0 < 0 || c1 <= c0 || c1 > rows || k0 < 0 || k1 < k0 || k1 > krows) __trap();
        const int n = c1 - c0;
        const int klen = k1 - k0;
        if (static_cast<uint64_t>(n) > max_rows || klen < n || klen - n > 63 || (klen & 63) != 0
            || (k0 & 63) != 0) {
            __trap();
        }
    }
}

}  // namespace vision_attn_sm90

extern "C" __global__ __launch_bounds__(384, 1) void vision_attn_sm90_d72_wgmma(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* __restrict__ o,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ k_bases,
    int nblocks,
    int rows,
    int krows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    using namespace vision_attn_sm90;
    if (gridDim.y != HQ || blockDim.x != 384 || blockDim.y != 1 || blockDim.z != 1) {
        __trap();
    }
    guard_geometry(cu_seqlens, k_bases, nblocks, rows, krows);

    const int qt = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (b >= nblocks || head >= HQ) return;

    const int q_base = cu_seqlens[b];
    const int n = cu_seqlens[b + 1] - q_base;
    const int k_base = k_bases[b];
    const int64_t q_off = static_cast<int64_t>(qt) * BQ;
    if (q_off >= n) return;
    const int qr0 = q_base + static_cast<int>(q_off);
    const int m_rows = min(BQ, n - static_cast<int>(q_off));

    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* smem_q = smem;
    uint8_t* smem_k = smem + Q_TOTAL_BYTES;
    uint8_t* smem_v = smem_k + STAGES * KV_STAGE_BYTES;
    uint64_t* mbar_q = reinterpret_cast<uint64_t*>(smem + Q_TOTAL_BYTES + KV_TOTAL_BYTES);
    uint64_t* mbar_k_full = mbar_q + 2;
    uint64_t* mbar_v_full = mbar_k_full + STAGES;
    uint64_t* mbar_k_empty = mbar_v_full + STAGES;
    uint64_t* mbar_v_empty = mbar_k_empty + STAGES;

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int tid_wg = tid & 127;
    const int num_k_tiles = (n - 1) / BK + 1;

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
                const int64_t q_cand = static_cast<int64_t>(qr0) + cwg * BQ_WG;
                const int64_t rows64 = static_cast<int64_t>(rows);
                const int q_row = static_cast<int>(q_cand < rows64 ? q_cand : rows64);
                mbar_arrive_expect_tx(&mbar_q[cwg], Q_WG_BYTES);
                tma_load_3d(q_dst, &tmap_q, &mbar_q[cwg], 0, q_row, head);
                tma_load_3d(q_dst + Q_SLAB_BYTES, &tmap_q, &mbar_q[cwg], 64, q_row, head);
            }
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int s = kt & (STAGES - 1);
                const uint32_t phase = static_cast<uint32_t>((kt >> 1) & 1);
                const int k_row = k_base + kt * BK;
                if (kt >= STAGES) {
                    mbar_wait(&mbar_k_empty[s], phase ^ 1u);
                }
                mbar_arrive_expect_tx(&mbar_k_full[s], KV_STAGE_BYTES);
                uint8_t* k_dst = smem_k + s * KV_STAGE_BYTES;
                tma_load_3d(k_dst, &tmap_k, &mbar_k_full[s], 0, k_row, head);
                tma_load_3d(k_dst + KV_SLAB_BYTES, &tmap_k, &mbar_k_full[s], 64, k_row, head);

                if (kt >= STAGES) {
                    mbar_wait(&mbar_v_empty[s], phase ^ 1u);
                }
                mbar_arrive_expect_tx(&mbar_v_full[s], KV_STAGE_BYTES);
                uint8_t* v_dst = smem_v + s * KV_STAGE_BYTES;
                tma_load_3d(v_dst, &tmap_v, &mbar_v_full[s], 0, k_row, head);
                tma_load_3d(v_dst + KV_SLAB_BYTES, &tmap_v, &mbar_v_full[s], 64, k_row, head);
            }
        }
        return;
    }

    reg_inc<232>();
    const int cwg = wg - 1;
    const int warp = tid_wg >> 5;
    const int lane = tid_wg & 31;
    const int group_id = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const int row0_local = cwg * BQ_WG + warp * 16 + group_id;
    const int row1_local = row0_local + 8;

    const uint32_t q_base_addr = smem_u32(smem_q + cwg * Q_WG_BYTES);
    const uint64_t qa_slab0 = make_desc_128b(q_base_addr);
    const uint64_t qa_slab1 = make_desc_128b(q_base_addr + Q_SLAB_BYTES);

    float o0[32];
    float o1[4];
#pragma unroll
    for (int i = 0; i < 32; ++i) o0[i] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) o1[i] = 0.0f;
    float m_max[2] = {NEG_INF_SENTINEL, NEG_INF_SENTINEL};
    float l_sum[2] = {0.0f, 0.0f};
    const float scale_log2 = SCALE * LOG2_E;

    mbar_wait(&mbar_q[cwg], 0);

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int s_idx = kt & (STAGES - 1);
        const uint32_t phase = static_cast<uint32_t>((kt >> 1) & 1);
        const int k0 = kt * BK;
        const uint32_t k_addr = smem_u32(smem_k + s_idx * KV_STAGE_BYTES);
        const uint32_t v_addr = smem_u32(smem_v + s_idx * KV_STAGE_BYTES);

        mbar_wait(&mbar_k_full[s_idx], phase);

        float scores[64];
        const uint64_t kb_slab0 = make_desc_128b(k_addr);
        const uint64_t kb_slab1 = make_desc_128b(k_addr + KV_SLAB_BYTES);
        wgmma_fence();
        wgmma_m64n128k16_ss<0>(scores, qa_slab0, kb_slab0);
        wgmma_m64n128k16_ss<1>(scores, qa_slab0 + 2ULL, kb_slab0 + 2ULL);
        wgmma_m64n128k16_ss<1>(scores, qa_slab0 + 4ULL, kb_slab0 + 4ULL);
        wgmma_m64n128k16_ss<1>(scores, qa_slab0 + 6ULL, kb_slab0 + 6ULL);
        wgmma_m64n128k16_ss<1>(scores, qa_slab1, kb_slab1);
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(&mbar_k_empty[s_idx]);

        const bool partial_k = (k0 + BK > n);
        float row_max0 = m_max[0];
        float row_max1 = m_max[1];
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int col0 = k0 + q * 8 + t2;
            const int col1 = col0 + 1;
            float s0 = scores[q * 4 + 0];
            float s1 = scores[q * 4 + 1];
            float s2 = scores[q * 4 + 2];
            float s3 = scores[q * 4 + 3];
            if (partial_k) {
                if (col0 >= n) {
                    s0 = -INFINITY;
                    s2 = -INFINITY;
                }
                if (col1 >= n) {
                    s1 = -INFINITY;
                    s3 = -INFINITY;
                }
            }
            scores[q * 4 + 0] = s0;
            scores[q * 4 + 1] = s1;
            scores[q * 4 + 2] = s2;
            scores[q * 4 + 3] = s3;
            row_max0 = fmaxf(row_max0, fmaxf(s0, s1));
            row_max1 = fmaxf(row_max1, fmaxf(s2, s3));
        }
        row_max0 = fmaxf(row_max0, shfl_bfly_f32(row_max0, 1));
        row_max0 = fmaxf(row_max0, shfl_bfly_f32(row_max0, 2));
        row_max1 = fmaxf(row_max1, shfl_bfly_f32(row_max1, 1));
        row_max1 = fmaxf(row_max1, shfl_bfly_f32(row_max1, 2));

        const float alpha0 = ex2_approx((m_max[0] - row_max0) * scale_log2);
        const float alpha1 = ex2_approx((m_max[1] - row_max1) * scale_log2);
        m_max[0] = row_max0;
        m_max[1] = row_max1;
        l_sum[0] *= alpha0;
        l_sum[1] *= alpha1;

#pragma unroll
        for (int q = 0; q < 8; ++q) {
            o0[q * 4 + 0] *= alpha0;
            o0[q * 4 + 1] *= alpha0;
            o0[q * 4 + 2] *= alpha1;
            o0[q * 4 + 3] *= alpha1;
        }
        o1[0] *= alpha0;
        o1[1] *= alpha0;
        o1[2] *= alpha1;
        o1[3] *= alpha1;

        const float neg_m0 = -row_max0 * scale_log2;
        const float neg_m1 = -row_max1 * scale_log2;
        uint32_t p_reg[8][4];
        float p_sum0 = 0.0f;
        float p_sum1 = 0.0f;
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int qa = ki * 2;
            const int qb = qa + 1;
            const float p00 = ex2_approx(fmaf(scores[qa * 4 + 0], scale_log2, neg_m0));
            const float p01 = ex2_approx(fmaf(scores[qa * 4 + 1], scale_log2, neg_m0));
            const float p02 = ex2_approx(fmaf(scores[qa * 4 + 2], scale_log2, neg_m1));
            const float p03 = ex2_approx(fmaf(scores[qa * 4 + 3], scale_log2, neg_m1));
            const float p10 = ex2_approx(fmaf(scores[qb * 4 + 0], scale_log2, neg_m0));
            const float p11 = ex2_approx(fmaf(scores[qb * 4 + 1], scale_log2, neg_m0));
            const float p12 = ex2_approx(fmaf(scores[qb * 4 + 2], scale_log2, neg_m1));
            const float p13 = ex2_approx(fmaf(scores[qb * 4 + 3], scale_log2, neg_m1));
            p_sum0 += (p00 + p01) + (p10 + p11);
            p_sum1 += (p02 + p03) + (p12 + p13);
            p_reg[ki][0] = pack_bf16x2(p00, p01);
            p_reg[ki][1] = pack_bf16x2(p02, p03);
            p_reg[ki][2] = pack_bf16x2(p10, p11);
            p_reg[ki][3] = pack_bf16x2(p12, p13);
        }
        p_sum0 += shfl_bfly_f32(p_sum0, 1);
        p_sum0 += shfl_bfly_f32(p_sum0, 2);
        p_sum1 += shfl_bfly_f32(p_sum1, 1);
        p_sum1 += shfl_bfly_f32(p_sum1, 2);
        l_sum[0] += p_sum0;
        l_sum[1] += p_sum1;

        mbar_wait(&mbar_v_full[s_idx], phase);
        if (partial_k) {
            const int live_rows = n - k0;
            const int tail_rows = BK - live_rows;
            const int total_u4 = tail_rows * SLABS * 8;
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            uint8_t* v_stage = smem_v + s_idx * KV_STAGE_BYTES;
            for (int idx = cwg * 128 + tid_wg; idx < total_u4; idx += 256) {
                const int c16 = idx & 7;
                const int tmp = idx >> 3;
                const int sl = tmp & 1;
                const int r = live_rows + (tmp >> 1);
                const int sc16 = c16 ^ (r & 7);
                *reinterpret_cast<uint4*>(v_stage + sl * KV_SLAB_BYTES + r * 128 + sc16 * 16) =
                    zero4;
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            bar_sync(1, 256);
        }
        const uint64_t vb_slab0 = make_desc_128b(v_addr);
        const uint64_t vb_slab1 = make_desc_128b(v_addr + KV_SLAB_BYTES);
        wgmma_fence();
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const uint64_t k_off = static_cast<uint64_t>(ki * 128);
            wgmma_m64n64k16_rs_transb(
                o0, p_reg[ki][0], p_reg[ki][1], p_reg[ki][2], p_reg[ki][3], vb_slab0 + k_off);
            wgmma_m64n8k16_rs_transb(
                o1, p_reg[ki][0], p_reg[ki][1], p_reg[ki][2], p_reg[ki][3], vb_slab1 + k_off);
        }
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(&mbar_v_empty[s_idx]);
    }

    const bool live0 = row0_local < m_rows;
    const bool live1 = row1_local < m_rows;
    const float inv0 = live0 ? rcp_approx(l_sum[0]) : 0.0f;
    const float inv1 = live1 ? rcp_approx(l_sum[1]) : 0.0f;
    if (live0) {
        uint16_t* const out0 = o + (static_cast<size_t>(qr0 + row0_local) * HQ + head) * D;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int c0 = q * 8 + t2;
            *reinterpret_cast<uint32_t*>(out0 + c0) = pack_bf16x2(o0[q * 4 + 0] * inv0, o0[q * 4 + 1] * inv0);
        }
        *reinterpret_cast<uint32_t*>(out0 + 64 + t2) = pack_bf16x2(o1[0] * inv0, o1[1] * inv0);
    }
    if (live1) {
        uint16_t* const out1 = o + (static_cast<size_t>(qr0 + row1_local) * HQ + head) * D;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int c0 = q * 8 + t2;
            *reinterpret_cast<uint32_t*>(out1 + c0) = pack_bf16x2(o0[q * 4 + 2] * inv1, o0[q * 4 + 3] * inv1);
        }
        *reinterpret_cast<uint32_t*>(out1 + 64 + t2) = pack_bf16x2(o1[2] * inv1, o1[3] * inv1);
    }
#else
    (void)tmap_q; (void)tmap_k; (void)tmap_v; (void)o;
    (void)cu_seqlens; (void)k_bases; (void)nblocks; (void)rows; (void)krows;
    __trap();
#endif
}
