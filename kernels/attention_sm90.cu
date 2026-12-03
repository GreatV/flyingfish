#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Hopper sm_90a warp-specialized TMA + WGMMA ping-pong flash prefill attention.
// 3 warp groups (384 threads): WG0 TMA producer (40 regs), WG1 & WG2 ping-pong consumers (232 regs each, 64 Q rows each).
// D=128: BQ=128, BK=128, STAGES=3, SMEM=229,504 B. D=64: BQ=128, BK=128, STAGES=4, SMEM=147,712 B.
// D=256: BQ=128, BK=64, STAGES=2, SMEM=196,736 B. D=512: Split-D BQ=64, BK=64, Alt-KV, SMEM=213,120 B.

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

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_ss(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        " %32, %33, %34, 1, 1, 0, 0;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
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

__device__ __forceinline__ uint32_t pack_residual_bf16x2(float a, float b, uint32_t high) {
    float ah, bh;
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.bf16 %0, lo; cvt.f32.bf16 %1, hi; }"
        : "=f"(ah), "=f"(bh)
        : "r"(high));
    return pack_bf16x2(a - ah, b - bh);
}

__device__ __forceinline__ float shfl_bfly_f32(float v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask);
}

__device__ __forceinline__ int clamp_hi(long long v, int keys) {
    return (v < static_cast<long long>(keys)) ? static_cast<int>(v) : keys;
}

__device__ __forceinline__ long long max_ll(long long a, long long b) {
    return (a > b) ? a : b;
}

// MODE: 0=causal, 1=bidirectional, 2=prefix-causal, 3=sliding-window causal, 6=symmetric window.
template <int D, int BK, int STAGES, int MODE, bool RESIDUAL>
__device__ __forceinline__ void run_sm90(
    const CUtensorMap* __restrict__ tmap_q,
    const CUtensorMap* __restrict__ tmap_k,
    const CUtensorMap* __restrict__ tmap_v,
    uint16_t* __restrict__ out,
    float* __restrict__ lse,
    int row_offset,
    int start_pos,
    int rows,
    int keys,
    int extent,
    int right_win,
    int q_heads,
    int group,
    float scale) {
    static_assert(((D == 64 || D == 128) && BK == 128) || (D == 256 && BK == 64),
                  "sm90 expects D=64/128 with BK=128 or D=256 with BK=64");
    constexpr int BQ_WG = 64;
    constexpr int BQ = 128;
    constexpr int SLABS = D / 64;
    constexpr int SCORES = BK / 2;
    constexpr int Q_QUADS = BK / 8;
    constexpr int K_STEPS = BK / 16;
    constexpr int Q_WG_BYTES = BQ_WG * D * 2;
    constexpr int KV_STAGE_BYTES = BK * D * 2;
    constexpr int Q_TOTAL_BYTES = 2 * Q_WG_BYTES;
    constexpr int KV_TOTAL_BYTES = STAGES * 2 * KV_STAGE_BYTES;
    constexpr int MBAR_COUNT = 2 + 4 * STAGES;
    constexpr int MBAR_BYTES = ((MBAR_COUNT * 8 + 127) / 128) * 128;
    constexpr int TOTAL_SMEM = Q_TOTAL_BYTES + KV_TOTAL_BYTES + MBAR_BYTES;
    static_assert((Q_TOTAL_BYTES + KV_TOTAL_BYTES) % 128 == 0, "mbarriers require 128B alignment");
    static_assert((D == 128 && STAGES == 3 && TOTAL_SMEM == 229504) ||
                      (D == 64 && STAGES == 4 && TOTAL_SMEM == 147712) ||
                      (D == 256 && STAGES == 2 && TOTAL_SMEM == 196736),
                  "sm90 attention SMEM layout mismatch");

    extern __shared__ __align__(1024) uint8_t smem[];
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
    const int diagonal = start_pos + qstart;

    int first_key = 0;
    if constexpr (MODE == 3 || MODE == 6) {
        first_key = (diagonal > extent) ? (diagonal - extent) : 0;
    }
    const int first_kt = first_key / BK;
    int stop_cta = keys;
    const long long diag_end = static_cast<long long>(diagonal) + BQ;
    if constexpr (MODE == 0 || MODE == 3) {
        if (diag_end < stop_cta) stop_cta = static_cast<int>(diag_end);
    } else if constexpr (MODE == 2) {
        const long long lim = (static_cast<long long>(extent) > diag_end)
            ? static_cast<long long>(extent)
            : diag_end;
        if (lim < stop_cta) stop_cta = static_cast<int>(lim);
    } else if constexpr (MODE == 6) {
        const long long lim = diag_end + right_win;
        if (lim < stop_cta) stop_cta = static_cast<int>(lim);
    }
    const int last_kt = (stop_cta > 0)
        ? static_cast<int>((static_cast<long long>(stop_cta) - 1LL) / BK + 1LL)
        : 0;
    const int num_k_tiles = (last_kt > first_kt) ? (last_kt - first_kt) : 0;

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
            for (int step = 0; step < num_k_tiles; ++step) {
                const int kt = first_kt + step;
                const int s = step % STAGES;
                const uint32_t phase = static_cast<uint32_t>((step / STAGES) & 1);
                const int k_row = row_offset + kt * BK;
                if (step >= STAGES) {
                    mbar_wait(&mbar_k_empty[s], phase ^ 1u);
                }
                uint8_t* k_dst = smem_k + s * KV_STAGE_BYTES;
                mbar_arrive_expect_tx(&mbar_k_full[s], KV_STAGE_BYTES);
#pragma unroll
                for (int sl = 0; sl < SLABS; ++sl) {
                    tma_load_3d(k_dst + sl * (BK * 64 * 2), tmap_k, &mbar_k_full[s],
                                sl * 64, k_row, kv_head);
                }
                if (step >= STAGES) {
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

    const int r0 = qstart + cwg * BQ_WG + warp * 16 + group_id;
    const int r1 = r0 + 8;
    const int q0_abs = start_pos + r0;
    const int q1_abs = start_pos + r1;
    const int hi0 = (MODE == 1) ? keys
        : (MODE == 2) ? clamp_hi(max_ll(static_cast<long long>(extent), static_cast<long long>(q0_abs) + 1LL), keys)
        : (MODE == 6) ? clamp_hi(static_cast<long long>(q0_abs) + 1LL + right_win, keys)
        : clamp_hi(static_cast<long long>(q0_abs) + 1LL, keys);
    const int hi1 = (MODE == 1) ? keys
        : (MODE == 2) ? clamp_hi(max_ll(static_cast<long long>(extent), static_cast<long long>(q1_abs) + 1LL), keys)
        : (MODE == 6) ? clamp_hi(static_cast<long long>(q1_abs) + 1LL + right_win, keys)
        : clamp_hi(static_cast<long long>(q1_abs) + 1LL, keys);
    const int lo0 = (MODE == 3 || MODE == 6) ? max(0, q0_abs - extent) : 0;
    const int lo1 = (MODE == 3 || MODE == 6) ? max(0, q1_abs - extent) : 0;

    const long long wg_first_abs = static_cast<long long>(start_pos) + qstart + cwg * BQ_WG;
    const long long wg_last_abs = wg_first_abs + BQ_WG - 1LL;
    const int min_hi_wg = (MODE == 1) ? keys
        : (MODE == 2) ? clamp_hi(max_ll(static_cast<long long>(extent), wg_first_abs + 1LL), keys)
        : (MODE == 6) ? clamp_hi(wg_first_abs + 1LL + right_win, keys)
        : clamp_hi(wg_first_abs + 1LL, keys);
    const long long max_lo_wg = (MODE == 3 || MODE == 6) ? max_ll(0LL, wg_last_abs - extent) : 0LL;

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
    if (cwg == 1 && num_k_tiles > 0) {
        bar_sync(my_bar, 256);
    }

    for (int step = 0; step < num_k_tiles; ++step) {
        const int kt = first_kt + step;
        const int s_idx = step % STAGES;
        const uint32_t phase = static_cast<uint32_t>((step / STAGES) & 1);
        const uint32_t k_base_addr = smem_u32(smem_k + s_idx * KV_STAGE_BYTES);
        const uint32_t v_base_addr = smem_u32(smem_v + s_idx * KV_STAGE_BYTES);

        if (step > 0) {
            bar_sync(my_bar, 256);
        }
        mbar_wait(&mbar_k_full[s_idx], phase);

        float scores[SCORES];
        wgmma_fence();
#pragma unroll
        for (int sl = 0; sl < SLABS; ++sl) {
            const uint64_t qa0 = make_desc_128b(q_base_addr + sl * (BQ_WG * 64 * 2));
            const uint64_t kb0 = make_desc_128b(k_base_addr + sl * (BK * 64 * 2));
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const uint64_t qa = qa0 + static_cast<uint64_t>(ki * 2);
                const uint64_t kb = kb0 + static_cast<uint64_t>(ki * 2);
                if constexpr (BK == 128) {
                    if (sl == 0 && ki == 0) {
                        wgmma_m64n128k16_ss<0>(scores, qa, kb);
                    } else {
                        wgmma_m64n128k16_ss<1>(scores, qa, kb);
                    }
                } else {
                    if (sl == 0 && ki == 0) {
                        wgmma_m64n64k16_ss<0>(scores, qa, kb);
                    } else {
                        wgmma_m64n64k16_ss<1>(scores, qa, kb);
                    }
                }
            }
        }
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(&mbar_k_empty[s_idx]);
        bar_arrive(other_bar, 256);

        const int key_base = kt * BK;
        const bool need_mask = (static_cast<long long>(key_base) + BK > min_hi_wg) || (key_base < max_lo_wg);
        float next0 = peak0;
        float next1 = peak1;
#pragma unroll
        for (int q = 0; q < Q_QUADS; ++q) {
            if (need_mask) {
                const int col = key_base + q * 8 + t2;
                if constexpr (MODE == 1) {
                    if (col >= keys) {
                        scores[q * 4 + 0] = -INFINITY;
                        scores[q * 4 + 2] = -INFINITY;
                    }
                    if (col + 1 >= keys) {
                        scores[q * 4 + 1] = -INFINITY;
                        scores[q * 4 + 3] = -INFINITY;
                    }
                } else {
                    if (col >= hi0) scores[q * 4 + 0] = -INFINITY;
                    if (col + 1 >= hi0) scores[q * 4 + 1] = -INFINITY;
                    if (col >= hi1) scores[q * 4 + 2] = -INFINITY;
                    if (col + 1 >= hi1) scores[q * 4 + 3] = -INFINITY;
                    if constexpr (MODE == 3 || MODE == 6) {
                        if (col < lo0) scores[q * 4 + 0] = -INFINITY;
                        if (col + 1 < lo0) scores[q * 4 + 1] = -INFINITY;
                        if (col < lo1) scores[q * 4 + 2] = -INFINITY;
                        if (col + 1 < lo1) scores[q * 4 + 3] = -INFINITY;
                    }
                }
            }
            next0 = fmaxf(next0, fmaxf(scores[q * 4 + 0], scores[q * 4 + 1]));
            next1 = fmaxf(next1, fmaxf(scores[q * 4 + 2], scores[q * 4 + 3]));
        }
        next0 = fmaxf(next0, shfl_bfly_f32(next0, 1));
        next0 = fmaxf(next0, shfl_bfly_f32(next0, 2));
        next1 = fmaxf(next1, shfl_bfly_f32(next1, 1));
        next1 = fmaxf(next1, shfl_bfly_f32(next1, 2));

        float neg_peak0 = -next0 * scale_log2;
        float neg_peak1 = -next1 * scale_log2;
        float alpha0 = ex2_approx((peak0 - next0) * scale_log2);
        float alpha1 = ex2_approx((peak1 - next1) * scale_log2);
        if constexpr (MODE != 1) {
            if (next0 == -INFINITY) {
                neg_peak0 = 0.0f;
                alpha0 = 0.0f;
            }
            if (next1 == -INFINITY) {
                neg_peak1 = 0.0f;
                alpha1 = 0.0f;
            }
        }
        peak0 = next0;
        peak1 = next1;

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        uint32_t p_reg[K_STEPS][4];
        uint32_t r_reg[RESIDUAL ? K_STEPS : 1][4];
#pragma unroll
        for (int q = 0; q < Q_QUADS; ++q) {
            const float a = ex2_approx(__fmaf_rn(scores[q * 4 + 0], scale_log2, neg_peak0));
            const float b = ex2_approx(__fmaf_rn(scores[q * 4 + 1], scale_log2, neg_peak0));
            const float c = ex2_approx(__fmaf_rn(scores[q * 4 + 2], scale_log2, neg_peak1));
            const float d = ex2_approx(__fmaf_rn(scores[q * 4 + 3], scale_log2, neg_peak1));
            sum0 += a + b;
            sum1 += c + d;
            const uint32_t p0 = pack_bf16x2(a, b);
            const uint32_t p1 = pack_bf16x2(c, d);
            p_reg[q >> 1][(q & 1) * 2 + 0] = p0;
            p_reg[q >> 1][(q & 1) * 2 + 1] = p1;
            if constexpr (RESIDUAL) {
                r_reg[q >> 1][(q & 1) * 2 + 0] = pack_residual_bf16x2(a, b, p0);
                r_reg[q >> 1][(q & 1) * 2 + 1] = pack_residual_bf16x2(c, d, p1);
            }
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
        for (int ki = 0; ki < K_STEPS; ++ki) {
            const uint64_t k_off = static_cast<uint64_t>(ki * 128);
#pragma unroll
            for (int sl = 0; sl < SLABS; ++sl) {
                const uint64_t vb = make_desc_128b(v_base_addr + sl * (BK * 64 * 2)) + k_off;
                wgmma_m64n64k16_rs_transb(
                    o[sl], p_reg[ki][0], p_reg[ki][1], p_reg[ki][2], p_reg[ki][3], vb);
                if constexpr (RESIDUAL) {
                    wgmma_m64n64k16_rs_transb(
                        o[sl], r_reg[ki][0], r_reg[ki][1], r_reg[ki][2], r_reg[ki][3], vb);
                }
            }
        }
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(&mbar_v_empty[s_idx]);
        if (cwg == 0 || step + 1 < num_k_tiles) {
            bar_arrive(other_bar, 256);
        }
    }

    denom0 += shfl_bfly_f32(denom0, 1);
    denom0 += shfl_bfly_f32(denom0, 2);
    denom1 += shfl_bfly_f32(denom1, 1);
    denom1 += shfl_bfly_f32(denom1, 2);
    const float inv0 = (denom0 > 0.0f) ? rcp_approx(denom0) : 0.0f;
    const float inv1 = (denom1 > 0.0f) ? rcp_approx(denom1) : 0.0f;

    if ((lane & 3) == 0) {
        if (r0 < rows) {
            lse[static_cast<size_t>(head) * rows + r0] =
                (denom0 > 0.0f) ? (peak0 * scale + logf(denom0)) : -INFINITY;
        }
        if (r1 < rows) {
            lse[static_cast<size_t>(head) * rows + r1] =
                (denom1 > 0.0f) ? (peak1 * scale + logf(denom1)) : -INFINITY;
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

// Split-D D=512 (BQ=64, BK=64): WG0 TMA producer (40 regs); WG1 owns D[0..256), WG2 owns D[256..512) (232 regs each).
// Alternating K/V single buffers (64 KiB each) overlap K[t+1] behind softmax+PV(t) and V[t] behind QK(t).
template <int MODE>
__device__ __forceinline__ void run_sm90_d512(
    const CUtensorMap* __restrict__ tmap_q,
    const CUtensorMap* __restrict__ tmap_k,
    const CUtensorMap* __restrict__ tmap_v,
    uint16_t* __restrict__ out,
    float* __restrict__ lse,
    const int* __restrict__ pos_ptr,
    int start_pos,
    int rows,
    int keys,
    int q_heads,
    int group,
    float scale) {
    static_assert(MODE == 0 || MODE == 1, "sm90 D=512 supports causal (0) and bidir (1)");
    constexpr int D = 512;
    constexpr int BQ = 64;
    constexpr int BK = 64;
    constexpr int SLABS = 8;
    constexpr int HALF_SLABS = 4;
    constexpr int Q_BYTES = BQ * D * 2;
    constexpr int K_BYTES = BK * D * 2;
    constexpr int V_BYTES = BK * D * 2;
    constexpr int SCORES_BYTES = 128 * 32 * 4;
    constexpr int MBAR_BYTES = 128;
    constexpr int TOTAL_SMEM = Q_BYTES + K_BYTES + V_BYTES + SCORES_BYTES + MBAR_BYTES;
    static_assert(TOTAL_SMEM == 213120, "sm90 D=512 SMEM layout mismatch");

    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* smem_q = smem;
    uint8_t* smem_k = smem_q + Q_BYTES;
    uint8_t* smem_v = smem_k + K_BYTES;
    float* smem_scores = reinterpret_cast<float*>(smem_v + V_BYTES);
    uint64_t* mbar_base = reinterpret_cast<uint64_t*>(smem_v + V_BYTES + SCORES_BYTES);
    uint64_t* mbar_q = mbar_base + 0;
    uint64_t* mbar_k_full = mbar_base + 1;
    uint64_t* mbar_v_full = mbar_base + 2;
    uint64_t* mbar_k_empty = mbar_base + 3;
    uint64_t* mbar_v_empty = mbar_base + 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int tid_wg = tid & 127;
    const int q_tile = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int kv_head = head / group;
    const int qstart = q_tile * BQ;

    int eff_start = start_pos;
    int eff_keys = keys;
    if (pos_ptr != nullptr) {
        int dyn = __ldg(pos_ptr);
        if (dyn < 0) __trap();
        if (dyn < eff_start) eff_start = dyn;
        if constexpr (MODE == 0) {
            eff_keys = eff_start + rows;
        }
    }
    const int diagonal = eff_start + qstart;
    int stop_cta = eff_keys;
    if constexpr (MODE == 0) {
        const long long lim = static_cast<long long>(diagonal) + BQ;
        if (lim < stop_cta) stop_cta = static_cast<int>(lim);
    }
    const int num_k_tiles = (stop_cta > 0)
        ? static_cast<int>((static_cast<long long>(stop_cta) - 1LL) / BK + 1LL)
        : 0;

    if (tid == 0) {
        mbar_init(mbar_q, 1);
        mbar_init(mbar_k_full, 1);
        mbar_init(mbar_v_full, 1);
        mbar_init(mbar_k_empty, 256);
        mbar_init(mbar_v_empty, 256);
        mbar_fence_init();
    }
    __syncthreads();

    if (wg == 0) {
        reg_dec<40>();
        if (tid_wg == 0) {
            mbar_arrive_expect_tx(mbar_q, Q_BYTES);
#pragma unroll
            for (int sl = 0; sl < SLABS; ++sl) {
                tma_load_3d(smem_q + sl * (BQ * 64 * 2), tmap_q, mbar_q, sl * 64, head, qstart);
            }
            for (int step = 0; step < num_k_tiles; ++step) {
                const uint32_t phase = static_cast<uint32_t>(step & 1);
                const int k_row = step * BK;
                if (step > 0) {
                    mbar_wait(mbar_k_empty, phase ^ 1u);
                }
                mbar_arrive_expect_tx(mbar_k_full, K_BYTES);
#pragma unroll
                for (int sl = 0; sl < SLABS; ++sl) {
                    tma_load_3d(smem_k + sl * (BK * 64 * 2), tmap_k, mbar_k_full, sl * 64, k_row, kv_head);
                }
                if (step > 0) {
                    mbar_wait(mbar_v_empty, phase ^ 1u);
                }
                mbar_arrive_expect_tx(mbar_v_full, V_BYTES);
#pragma unroll
                for (int sl = 0; sl < SLABS; ++sl) {
                    tma_load_3d(smem_v + sl * (BK * 64 * 2), tmap_v, mbar_v_full, sl * 64, k_row, kv_head);
                }
            }
        }
        return;
    }

    reg_inc<232>();
    const int cwg = wg - 1;
    const int slab_base = cwg * HALF_SLABS;
    const int warp = tid_wg >> 5;
    const int lane = tid_wg & 31;
    const int group_id = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const uint32_t q_half_addr = smem_u32(smem_q + slab_base * (BQ * 64 * 2));
    const uint32_t k_half_addr = smem_u32(smem_k + slab_base * (BK * 64 * 2));
    const uint32_t v_half_addr = smem_u32(smem_v + slab_base * (BK * 64 * 2));

    const int r0 = qstart + warp * 16 + group_id;
    const int r1 = r0 + 8;
    const int q0_abs = eff_start + r0;
    const int q1_abs = eff_start + r1;
    const int hi0 = (MODE == 1) ? eff_keys : clamp_hi(static_cast<long long>(q0_abs) + 1LL, eff_keys);
    const int hi1 = (MODE == 1) ? eff_keys : clamp_hi(static_cast<long long>(q1_abs) + 1LL, eff_keys);
    const int min_hi_cta = (MODE == 1) ? eff_keys : clamp_hi(static_cast<long long>(diagonal) + 1LL, eff_keys);

    float o[HALF_SLABS][32];
#pragma unroll
    for (int sl = 0; sl < HALF_SLABS; ++sl) {
#pragma unroll
        for (int i = 0; i < 32; ++i) o[sl][i] = 0.0f;
    }
    float peak0 = -INFINITY;
    float peak1 = -INFINITY;
    float denom0 = 0.0f;
    float denom1 = 0.0f;
    float comp0 = 0.0f;
    float comp1 = 0.0f;
    const float scale_log2 = scale * LOG2_E;

    mbar_wait(mbar_q, 0u);

    for (int step = 0; step < num_k_tiles; ++step) {
        const uint32_t phase = static_cast<uint32_t>(step & 1);
        mbar_wait(mbar_k_full, phase);

        float scores[32];
        wgmma_fence();
#pragma unroll
        for (int sl = 0; sl < HALF_SLABS; ++sl) {
            const uint64_t qa0 = make_desc_128b(q_half_addr + sl * (BQ * 64 * 2));
            const uint64_t kb0 = make_desc_128b(k_half_addr + sl * (BK * 64 * 2));
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const uint64_t qa = qa0 + static_cast<uint64_t>(ki * 2);
                const uint64_t kb = kb0 + static_cast<uint64_t>(ki * 2);
                if (sl == 0 && ki == 0) {
                    wgmma_m64n64k16_ss<0>(scores, qa, kb);
                } else {
                    wgmma_m64n64k16_ss<1>(scores, qa, kb);
                }
            }
        }
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(mbar_k_empty);

        if (cwg == 0) {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                smem_scores[i * 128 + tid_wg] = scores[i];
            }
        }
        bar_sync(1, 256);
        if (cwg == 1) {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                scores[i] += smem_scores[i * 128 + tid_wg];
                smem_scores[i * 128 + tid_wg] = scores[i];
            }
        }
        bar_sync(2, 256);
        if (cwg == 0) {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                scores[i] = smem_scores[i * 128 + tid_wg];
            }
        }

        const int key_base = step * BK;
        const bool need_mask = (static_cast<long long>(key_base) + BK > min_hi_cta);
        float next0 = peak0;
        float next1 = peak1;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (need_mask) {
                const int col = key_base + q * 8 + t2;
                if constexpr (MODE == 1) {
                    if (col >= eff_keys) {
                        scores[q * 4 + 0] = -INFINITY;
                        scores[q * 4 + 2] = -INFINITY;
                    }
                    if (col + 1 >= eff_keys) {
                        scores[q * 4 + 1] = -INFINITY;
                        scores[q * 4 + 3] = -INFINITY;
                    }
                } else {
                    if (col >= hi0) scores[q * 4 + 0] = -INFINITY;
                    if (col + 1 >= hi0) scores[q * 4 + 1] = -INFINITY;
                    if (col >= hi1) scores[q * 4 + 2] = -INFINITY;
                    if (col + 1 >= hi1) scores[q * 4 + 3] = -INFINITY;
                }
            }
            next0 = fmaxf(next0, fmaxf(scores[q * 4 + 0], scores[q * 4 + 1]));
            next1 = fmaxf(next1, fmaxf(scores[q * 4 + 2], scores[q * 4 + 3]));
        }
        next0 = fmaxf(next0, shfl_bfly_f32(next0, 1));
        next0 = fmaxf(next0, shfl_bfly_f32(next0, 2));
        next1 = fmaxf(next1, shfl_bfly_f32(next1, 1));
        next1 = fmaxf(next1, shfl_bfly_f32(next1, 2));

        float neg_peak0 = -next0 * scale_log2;
        float neg_peak1 = -next1 * scale_log2;
        float alpha0 = ex2_approx((peak0 - next0) * scale_log2);
        float alpha1 = ex2_approx((peak1 - next1) * scale_log2);
        if constexpr (MODE != 1) {
            if (next0 == -INFINITY) {
                neg_peak0 = 0.0f;
                alpha0 = 0.0f;
            }
            if (next1 == -INFINITY) {
                neg_peak1 = 0.0f;
                alpha1 = 0.0f;
            }
        }
        peak0 = next0;
        peak1 = next1;

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        uint32_t p_reg[4][4];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float a = ex2_approx(__fmaf_rn(scores[q * 4 + 0], scale_log2, neg_peak0));
            const float b = ex2_approx(__fmaf_rn(scores[q * 4 + 1], scale_log2, neg_peak0));
            const float c = ex2_approx(__fmaf_rn(scores[q * 4 + 2], scale_log2, neg_peak1));
            const float d = ex2_approx(__fmaf_rn(scores[q * 4 + 3], scale_log2, neg_peak1));
            sum0 += a + b;
            sum1 += c + d;
            p_reg[q >> 1][(q & 1) * 2 + 0] = pack_bf16x2(a, b);
            p_reg[q >> 1][(q & 1) * 2 + 1] = pack_bf16x2(c, d);
        }
        const float scaled0 = denom0 * alpha0;
        const float adj0 = sum0 - comp0 * alpha0;
        const float next_d0 = scaled0 + adj0;
        comp0 = (next_d0 - scaled0) - adj0;
        denom0 = next_d0;

        const float scaled1 = denom1 * alpha1;
        const float adj1 = sum1 - comp1 * alpha1;
        const float next_d1 = scaled1 + adj1;
        comp1 = (next_d1 - scaled1) - adj1;
        denom1 = next_d1;

#pragma unroll
        for (int sl = 0; sl < HALF_SLABS; ++sl) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                o[sl][q * 4 + 0] *= alpha0;
                o[sl][q * 4 + 1] *= alpha0;
                o[sl][q * 4 + 2] *= alpha1;
                o[sl][q * 4 + 3] *= alpha1;
            }
        }

        mbar_wait(mbar_v_full, phase);
        if constexpr (MODE == 0) {
            if (pos_ptr != nullptr && static_cast<long long>(key_base) + BK > eff_keys) {
                const int live_rows = (eff_keys > key_base) ? (eff_keys - key_base) : 0;
                const int tail_rows = BK - live_rows;
                const int total_u4 = tail_rows * HALF_SLABS * 8;
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                for (int idx = tid_wg; idx < total_u4; idx += 128) {
                    const int c16 = idx & 7;
                    const int tmp = idx >> 3;
                    const int sl = tmp & 3;
                    const int r = live_rows + (tmp >> 2);
                    const int sc16 = c16 ^ (r & 7);
                    *reinterpret_cast<uint4*>(
                        smem_v + (slab_base + sl) * (BK * 64 * 2) + r * 128 + sc16 * 16) = zero4;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
                bar_sync(3, 256);
            }
        }

        wgmma_fence();
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const uint64_t k_off = static_cast<uint64_t>(ki * 128);
#pragma unroll
            for (int sl = 0; sl < HALF_SLABS; ++sl) {
                const uint64_t vb = make_desc_128b(v_half_addr + sl * (BK * 64 * 2)) + k_off;
                wgmma_m64n64k16_rs_transb(
                    o[sl], p_reg[ki][0], p_reg[ki][1], p_reg[ki][2], p_reg[ki][3], vb);
            }
        }
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(mbar_v_empty);
    }

    denom0 += shfl_bfly_f32(denom0, 1);
    denom0 += shfl_bfly_f32(denom0, 2);
    comp0 += shfl_bfly_f32(comp0, 1);
    comp0 += shfl_bfly_f32(comp0, 2);
    denom0 -= comp0;

    denom1 += shfl_bfly_f32(denom1, 1);
    denom1 += shfl_bfly_f32(denom1, 2);
    comp1 += shfl_bfly_f32(comp1, 1);
    comp1 += shfl_bfly_f32(comp1, 2);
    denom1 -= comp1;

    const float inv0 = (denom0 > 0.0f) ? rcp_approx(denom0) : 0.0f;
    const float inv1 = (denom1 > 0.0f) ? rcp_approx(denom1) : 0.0f;

    if (cwg == 0 && (lane & 3) == 0) {
        if (r0 < rows) {
            lse[static_cast<size_t>(head) * rows + r0] =
                (denom0 > 0.0f) ? (peak0 * scale + logf(denom0)) : -INFINITY;
        }
        if (r1 < rows) {
            lse[static_cast<size_t>(head) * rows + r1] =
                (denom1 > 0.0f) ? (peak1 * scale + logf(denom1)) : -INFINITY;
        }
    }

    const size_t row_elems = static_cast<size_t>(q_heads) * D;
    const size_t head_off = static_cast<size_t>(head) * D + static_cast<size_t>(slab_base) * 64;
    if (r0 < rows) {
        uint16_t* dst0 = out + static_cast<size_t>(r0) * row_elems + head_off;
#pragma unroll
        for (int sl = 0; sl < HALF_SLABS; ++sl) {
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
        for (int sl = 0; sl < HALF_SLABS; ++sl) {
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
    attn_sm90::run_sm90<128, 128, 3, 1, false>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, 0, rows, keys, 0, 0, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d128_causal(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* out,
    float* lse,
    int start_pos,
    int rows,
    int keys,
    int q_heads,
    int group,
    float scale) {
    attn_sm90::run_sm90<128, 128, 3, 0, true>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, start_pos, rows, keys, 0, 0, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d128_bidir(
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
    attn_sm90::run_sm90<128, 128, 3, 1, true>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, 0, rows, keys, 0, 0, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d128_prefix(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* out,
    float* lse,
    int start_pos,
    int rows,
    int keys,
    int prefix,
    int q_heads,
    int group,
    float scale) {
    attn_sm90::run_sm90<128, 128, 3, 2, true>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, start_pos, rows, keys, prefix, 0, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d128_window(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* out,
    float* lse,
    int start_pos,
    int rows,
    int keys,
    int window,
    int q_heads,
    int group,
    float scale) {
    attn_sm90::run_sm90<128, 128, 3, 3, true>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, start_pos, rows, keys, window, 0, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d256_causal(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* out,
    float* lse,
    int start_pos,
    int rows,
    int keys,
    int q_heads,
    int group,
    float scale) {
    attn_sm90::run_sm90<256, 64, 2, 0, false>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, start_pos, rows, keys, 0, 0, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d256_bidir(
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
    attn_sm90::run_sm90<256, 64, 2, 1, false>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, 0, rows, keys, 0, 0, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d256_window(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* out,
    float* lse,
    int start_pos,
    int rows,
    int keys,
    int window,
    int q_heads,
    int group,
    float scale) {
    attn_sm90::run_sm90<256, 64, 2, 3, false>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, start_pos, rows, keys, window, 0, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d256_symmetric(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* out,
    float* lse,
    int start_pos,
    int rows,
    int keys,
    int left,
    int right,
    int q_heads,
    int group,
    float scale) {
    attn_sm90::run_sm90<256, 64, 2, 6, false>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, 0, start_pos, rows, keys, left, right, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d512_causal(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    uint16_t* out,
    float* lse,
    const int* pos_ptr,
    int start_pos,
    int rows,
    int keys,
    int q_heads,
    int group,
    float scale) {
    attn_sm90::run_sm90_d512<0>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, pos_ptr, start_pos, rows, keys, q_heads, group, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void attention_sm90_d512_bidir(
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
    attn_sm90::run_sm90_d512<1>(
        &tmap_q, &tmap_k, &tmap_v, out, lse, nullptr, 0, rows, keys, q_heads, group, scale);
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
    if (first < 0 || first >= end || end > total_rows) __trap();
    const int win_rows = end - first;
    if (static_cast<int>(blockIdx.x) * 128 >= win_rows) return;
    uint16_t* win_out = out + static_cast<size_t>(first) * q_heads * 64;
    float* win_lse = lse + static_cast<size_t>(first) * q_heads;
    attn_sm90::run_sm90<64, 128, 4, 1, false>(
        &tmap_q, &tmap_k, &tmap_v, win_out, win_lse, first, 0, win_rows, win_rows, 0, 0, q_heads, 1, scale);
}
