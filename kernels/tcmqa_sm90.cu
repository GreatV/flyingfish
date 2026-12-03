// Hopper sm_90a warp-specialized TMA + WGMMA MTP batched tree verification attention (D=128 & D=256, BF16).
// Phase 1: 2 warpgroups (256 threads): WG0 TMA producer (40 regs) streams K/V 3D TMA tiles (box 64x64x1, SWIZZLE_128B);
// WG1 consumer (168 regs D=128 / 232 regs D=256) stages Q pairs (MT=64) into 128B-swizzled SMEM once, runs wgmma.m64n64k16 QK + anc[64] tree mask +
// wgmma.m64n64k16_rs_transb PV, and emits split-KV partials (p_m, p_l, p_o) compatible with tcmqa phase2.
// SMEM: D=128 -> 82,688 B (2 CTAs/SM fit 228 KiB); D=256 -> 164,608 B (<= 228 KiB Hopper opt-in).
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tcmqa_sm90 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
constexpr int MT = 64;
constexpr int KT = 64;
constexpr int STAGES = 2;
constexpr int SLAB_ELEMS = 64;
constexpr int SLAB_BYTES = KT * SLAB_ELEMS * 2;  // 8,192 B (64x64 BF16, 128B swizzle)
constexpr int ANC_BYTES = 512;                   // 64 * uint64_t
constexpr int MBAR_BYTES = 256;
constexpr int MQ_MAX = 64;
constexpr float LOG2_E = 1.44269504088896340736f;
constexpr float NEG_INF_SENTINEL = -3.0e38f;

template <int D>
constexpr int smem_bytes_for() {
    constexpr int SLABS = D / 64;
    constexpr int Q_BYTES = SLABS * SLAB_BYTES;
    constexpr int KV_STAGE_BYTES = SLABS * SLAB_BYTES;
    return Q_BYTES + STAGES * 2 * KV_STAGE_BYTES + ANC_BYTES + MBAR_BYTES;
}

static_assert(smem_bytes_for<128>() == 82688, "D=128 SMEM layout");
static_assert(smem_bytes_for<256>() == 164608, "D=256 SMEM layout");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

template <int N>
__device__ __forceinline__ void reg_dec() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}

template <int N>
__device__ __forceinline__ void reg_inc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* mbar, uint32_t bytes) {
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* mbar) {
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
    const uint32_t addr = smem_u32(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "TCMQA_SM90_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra TCMQA_SM90_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* dst, const CUtensorMap* tmap, uint64_t* mbar, int c0, int c1, int c2) {
    const uint32_t dst_addr = smem_u32(dst);
    const uint32_t mbar_addr = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_wait0() {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

// 128B swizzle descriptor: mode=1 (bits 62..63), SBO=1024B>>4=64 (bits 32..45), LBO=16B>>4=1 (bits 16..29).
__device__ __forceinline__ uint64_t make_desc_128b(uint32_t smem_addr) {
    const uint64_t start = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    return start | (1ULL << 16) | (64ULL << 32) | (1ULL << 62);
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_ss(float (&d)[32], uint64_t da, uint64_t db) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16"
        " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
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
        : "l"(da), "l"(db), "n"(SCALE_D));
}

__device__ __forceinline__ void wgmma_m64n64k16_rs_transb(
    float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16"
        " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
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
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float shfl_bfly_f32(float v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask);
}

__device__ __forceinline__ uint32_t swizzle_128b_offset(int row, int c16) {
    return static_cast<uint32_t>((row << 7) + ((c16 ^ (row & 7)) << 4));
}

template <int D>
__device__ __forceinline__ void phase1_body(
    const __nv_bfloat16* __restrict__ q,
    const CUtensorMap* tmap_k,
    const CUtensorMap* tmap_v,
    float* __restrict__ p_m,
    float* __restrict__ p_l,
    float* __restrict__ p_o,
    const uint64_t* __restrict__ anc,
    int L,
    int M,
    int gqa,
    int q_tok_stride,
    int q_head_stride,
    int chunk,
    int nchunks,
    float scale) {
    constexpr int SLABS = D / 64;
    constexpr int Q_BYTES = SLABS * SLAB_BYTES;
    constexpr int KV_STAGE_BYTES = SLABS * SLAB_BYTES;

    const int ch = static_cast<int>(blockIdx.x);
    if (ch >= nchunks) return;
    const int kv = static_cast<int>(blockIdx.y);
    const int p_base = static_cast<int>(blockIdx.z) * MT;
    const int P = gqa * M;
    const int total_keys = L + M;
    const int c_start = ch * chunk;
    const int c_end = (c_start + chunk < total_keys) ? (c_start + chunk) : total_keys;
    const int ntiles = (c_end > c_start) ? ((c_end - c_start + KT - 1) / KT) : 0;

    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* smem_q = smem;
    uint8_t* smem_k = smem_q + Q_BYTES;
    uint8_t* smem_v = smem_k + STAGES * KV_STAGE_BYTES;
    uint64_t* anc_sm = reinterpret_cast<uint64_t*>(smem_v + STAGES * KV_STAGE_BYTES);
    uint64_t* mbars = anc_sm + MQ_MAX;
    uint64_t* mbar_k_full = mbars + 0;
    uint64_t* mbar_k_empty = mbars + STAGES;
    uint64_t* mbar_v_full = mbars + 2 * STAGES;
    uint64_t* mbar_v_empty = mbars + 3 * STAGES;

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int tid_wg = tid & 127;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(&mbar_k_full[s], 1);
            mbar_init(&mbar_k_empty[s], 128);
            mbar_init(&mbar_v_full[s], 1);
            mbar_init(&mbar_v_empty[s], 128);
        }
        mbar_fence_init();
    }
    if (tid < MQ_MAX) {
        anc_sm[tid] = (tid < M) ? anc[tid] : 0ull;
    }
    __syncthreads();

    if (wg == 0) {
        reg_dec<40>();
        if (tid_wg == 0) {
            for (int t = 0; t < ntiles; ++t) {
                const int s = t & 1;
                const uint32_t phase = static_cast<uint32_t>((t >> 1) & 1);
                const int kstart = c_start + t * KT;
                if (t >= STAGES) {
                    mbar_wait(&mbar_k_empty[s], phase ^ 1u);
                }
                mbar_arrive_expect_tx(&mbar_k_full[s], KV_STAGE_BYTES);
#pragma unroll
                for (int sl = 0; sl < SLABS; ++sl) {
                    tma_load_3d(
                        smem_k + s * KV_STAGE_BYTES + sl * SLAB_BYTES,
                        tmap_k,
                        &mbar_k_full[s],
                        sl * 64,
                        kstart,
                        kv);
                }
                if (t >= STAGES) {
                    mbar_wait(&mbar_v_empty[s], phase ^ 1u);
                }
                mbar_arrive_expect_tx(&mbar_v_full[s], KV_STAGE_BYTES);
#pragma unroll
                for (int sl = 0; sl < SLABS; ++sl) {
                    tma_load_3d(
                        smem_v + s * KV_STAGE_BYTES + sl * SLAB_BYTES,
                        tmap_v,
                        &mbar_v_full[s],
                        sl * 64,
                        kstart,
                        kv);
                }
            }
        }
        return;
    }

    constexpr int CONS_REGS = (D == 128) ? 168 : 232;
    reg_inc<CONS_REGS>();
    // Stage MT=64 pair rows of Q into 128B-swizzled SMEM (8 BF16 = 16B per vector load/store).
    constexpr int VECS_PER_SLAB = MT * 8;  // 512 uint4 vectors per slab
#pragma unroll
    for (int sl = 0; sl < SLABS; ++sl) {
        uint8_t* q_sl_dst = smem_q + sl * SLAB_BYTES;
#pragma unroll
        for (int idx = tid_wg; idx < VECS_PER_SLAB; idx += 128) {
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const int p = p_base + r;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (p < P) {
                const int qhl = p / M;
                const int tok = p - qhl * M;
                const int qh = kv * gqa + qhl;
                const __nv_bfloat16* src = q + static_cast<size_t>(tok) * q_tok_stride
                    + static_cast<size_t>(qh) * q_head_stride + sl * 64 + c16 * 8;
                val = *reinterpret_cast<const uint4*>(src);
            }
            *reinterpret_cast<uint4*>(q_sl_dst + swizzle_128b_offset(r, c16)) = val;
        }
    }
    fence_proxy_async();
    asm volatile("bar.sync 1, 128;\n" ::: "memory");

    const int warp = tid_wg >> 5;
    const int lane = tid_wg & 31;
    const int group_id = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const int r0 = warp * 16 + group_id;
    const int r1 = r0 + 8;
    const int pl = p_base + r0;
    const int ph = p_base + r1;
    const int il = (pl < P) ? (pl % M) : 0;
    const int ih = (ph < P) ? (ph % M) : 0;
    const uint64_t anc_l = (pl < P) ? anc_sm[il] : 0ull;
    const uint64_t anc_h = (ph < P) ? anc_sm[ih] : 0ull;

    float o[SLABS][32];
#pragma unroll
    for (int sl = 0; sl < SLABS; ++sl) {
#pragma unroll
        for (int i = 0; i < 32; ++i) o[sl][i] = 0.0f;
    }
    float peak0 = NEG_INF_SENTINEL;
    float peak1 = NEG_INF_SENTINEL;
    float denom0 = 0.0f;
    float denom1 = 0.0f;
    const uint32_t q_base_addr = smem_u32(smem_q);

    for (int t = 0; t < ntiles; ++t) {
        const int s = t & 1;
        const uint32_t phase = static_cast<uint32_t>((t >> 1) & 1);
        const uint32_t k_stage_addr = smem_u32(smem_k + s * KV_STAGE_BYTES);
        const uint32_t v_stage_addr = smem_u32(smem_v + s * KV_STAGE_BYTES);

        mbar_wait(&mbar_k_full[s], phase);

        float scores[32];
        wgmma_fence();
#pragma unroll
        for (int sl = 0; sl < SLABS; ++sl) {
            const uint64_t qa0 = make_desc_128b(q_base_addr + sl * SLAB_BYTES);
            const uint64_t kb0 = make_desc_128b(k_stage_addr + sl * SLAB_BYTES);
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const uint64_t off = static_cast<uint64_t>(ki * 2);
                if (sl == 0 && ki == 0) {
                    wgmma_m64n64k16_ss<0>(scores, qa0 + off, kb0 + off);
                } else {
                    wgmma_m64n64k16_ss<1>(scores, qa0 + off, kb0 + off);
                }
            }
        }
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(&mbar_k_empty[s]);

        const int t0 = c_start + t * KT;
        const bool need_mask = (t0 + KT > L) || (t0 + KT > c_end);
        float rmax0 = NEG_INF_SENTINEL;
        float rmax1 = NEG_INF_SENTINEL;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            float s0 = scores[q * 4 + 0] * scale;
            float s1 = scores[q * 4 + 1] * scale;
            float s2 = scores[q * 4 + 2] * scale;
            float s3 = scores[q * 4 + 3] * scale;
            if (need_mask) {
                const int c0 = t0 + q * 8 + t2;
                const int c1 = c0 + 1;
                const int jj0 = c0 - L;
                const int jj1 = c1 - L;
                const bool v0l = (c0 < c_end) && ((jj0 < 0) || (jj0 < M && (((anc_l >> jj0) & 1ull) != 0ull)));
                const bool v1l = (c1 < c_end) && ((jj1 < 0) || (jj1 < M && (((anc_l >> jj1) & 1ull) != 0ull)));
                const bool v0h = (c0 < c_end) && ((jj0 < 0) || (jj0 < M && (((anc_h >> jj0) & 1ull) != 0ull)));
                const bool v1h = (c1 < c_end) && ((jj1 < 0) || (jj1 < M && (((anc_h >> jj1) & 1ull) != 0ull)));
                if (!v0l) s0 = -INFINITY;
                if (!v1l) s1 = -INFINITY;
                if (!v0h) s2 = -INFINITY;
                if (!v1h) s3 = -INFINITY;
            }
            scores[q * 4 + 0] = s0;
            scores[q * 4 + 1] = s1;
            scores[q * 4 + 2] = s2;
            scores[q * 4 + 3] = s3;
            rmax0 = fmaxf(rmax0, fmaxf(s0, s1));
            rmax1 = fmaxf(rmax1, fmaxf(s2, s3));
        }
        rmax0 = fmaxf(rmax0, shfl_bfly_f32(rmax0, 1));
        rmax0 = fmaxf(rmax0, shfl_bfly_f32(rmax0, 2));
        rmax1 = fmaxf(rmax1, shfl_bfly_f32(rmax1, 1));
        rmax1 = fmaxf(rmax1, shfl_bfly_f32(rmax1, 2));

        const float next0 = fmaxf(peak0, rmax0);
        const float next1 = fmaxf(peak1, rmax1);
        const float alpha0 = (next0 > NEG_INF_SENTINEL) ? ex2_approx((peak0 - next0) * LOG2_E) : 1.0f;
        const float alpha1 = (next1 > NEG_INF_SENTINEL) ? ex2_approx((peak1 - next1) * LOG2_E) : 1.0f;
        peak0 = next0;
        peak1 = next1;

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        uint32_t p_reg[4][4];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float a = ex2_approx((scores[q * 4 + 0] - next0) * LOG2_E);
            const float b = ex2_approx((scores[q * 4 + 1] - next0) * LOG2_E);
            const float c = ex2_approx((scores[q * 4 + 2] - next1) * LOG2_E);
            const float d = ex2_approx((scores[q * 4 + 3] - next1) * LOG2_E);
            sum0 += a + b;
            sum1 += c + d;
            p_reg[q >> 1][(q & 1) * 2 + 0] = pack_bf16x2(a, b);
            p_reg[q >> 1][(q & 1) * 2 + 1] = pack_bf16x2(c, d);
        }
        sum0 += shfl_bfly_f32(sum0, 1);
        sum0 += shfl_bfly_f32(sum0, 2);
        sum1 += shfl_bfly_f32(sum1, 1);
        sum1 += shfl_bfly_f32(sum1, 2);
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

        mbar_wait(&mbar_v_full[s], phase);

        wgmma_fence();
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const uint64_t k_off = static_cast<uint64_t>(ki * 128);
#pragma unroll
            for (int sl = 0; sl < SLABS; ++sl) {
                const uint64_t vb = make_desc_128b(v_stage_addr + sl * SLAB_BYTES) + k_off;
                wgmma_m64n64k16_rs_transb(
                    o[sl], p_reg[ki][0], p_reg[ki][1], p_reg[ki][2], p_reg[ki][3], vb);
            }
        }
        wgmma_commit();
        wgmma_wait0();
        mbar_arrive(&mbar_v_empty[s]);
    }

    const size_t part0 = (static_cast<size_t>(kv) * nchunks + ch) * static_cast<size_t>(P);
    if ((lane & 3) == 0) {
        if (pl < P) {
            p_m[part0 + pl] = peak0;
            p_l[part0 + pl] = denom0;
        }
        if (ph < P) {
            p_m[part0 + ph] = peak1;
            p_l[part0 + ph] = denom1;
        }
    }
#pragma unroll
    for (int sl = 0; sl < SLABS; ++sl) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int c0 = sl * 64 + q * 8 + t2;
            if (pl < P) {
                *reinterpret_cast<float2*>(p_o + (part0 + pl) * D + c0) =
                    make_float2(o[sl][q * 4 + 0], o[sl][q * 4 + 1]);
            }
            if (ph < P) {
                *reinterpret_cast<float2*>(p_o + (part0 + ph) * D + c0) =
                    make_float2(o[sl][q * 4 + 2], o[sl][q * 4 + 3]);
            }
        }
    }
}
#endif

}  // namespace tcmqa_sm90

extern "C" __global__ __launch_bounds__(256, 1) void tcmqa_sm90_d128_phase1(
    const __nv_bfloat16* __restrict__ q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    float* __restrict__ p_m,
    float* __restrict__ p_l,
    float* __restrict__ p_o,
    const uint64_t* __restrict__ anc,
    int L,
    int M,
    int gqa,
    int q_tok_stride,
    int q_head_stride,
    int chunk,
    int nchunks,
    float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    tcmqa_sm90::phase1_body<128>(
        q, &tmap_k, &tmap_v, p_m, p_l, p_o, anc, L, M, gqa, q_tok_stride, q_head_stride, chunk,
        nchunks, scale);
#endif
}

extern "C" __global__ __launch_bounds__(256, 1) void tcmqa_sm90_d256_phase1(
    const __nv_bfloat16* __restrict__ q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    float* __restrict__ p_m,
    float* __restrict__ p_l,
    float* __restrict__ p_o,
    const uint64_t* __restrict__ anc,
    int L,
    int M,
    int gqa,
    int q_tok_stride,
    int q_head_stride,
    int chunk,
    int nchunks,
    float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    tcmqa_sm90::phase1_body<256>(
        q, &tmap_k, &tmap_v, p_m, p_l, p_o, anc, L, M, gqa, q_tok_stride, q_head_stride, chunk,
        nchunks, scale);
#endif
}

extern "C" __global__ __launch_bounds__(256, 1) void tcmqa_sm90_phase2_merge(
    const float* __restrict__ p_m,
    const float* __restrict__ p_l,
    const float* __restrict__ p_o,
    __nv_bfloat16* __restrict__ o,
    int nchunks,
    int M,
    int n_q_heads,
    int gqa,
    int head_dim,
    int o_tok_stride,
    int o_head_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const int eh = static_cast<int>(blockIdx.x);
    const int qi = eh / n_q_heads;
    const int qh = eh % n_q_heads;
    const int kv = qh / gqa;
    const int qhl = qh % gqa;
    const int d = static_cast<int>(threadIdx.x);
    if (d >= head_dim) return;
    const size_t cstep = static_cast<size_t>(gqa) * M;
    const size_t pbase = static_cast<size_t>(kv) * nchunks * cstep + static_cast<size_t>(qhl) * M + qi;
    float mx = -3.0e38f;
    for (int ch = 0; ch < nchunks; ++ch) {
        mx = fmaxf(mx, p_m[pbase + static_cast<size_t>(ch) * cstep]);
    }
    float lse = 0.0f;
    float acc = 0.0f;
    for (int ch = 0; ch < nchunks; ++ch) {
        const size_t idx = pbase + static_cast<size_t>(ch) * cstep;
        const float w = __expf(p_m[idx] - mx);
        lse += p_l[idx] * w;
        acc = fmaf(w, p_o[idx * head_dim + d], acc);
    }
    const float inv = (lse > 0.0f) ? (1.0f / lse) : 0.0f;
    o[static_cast<size_t>(qi) * o_tok_stride + static_cast<size_t>(qh) * o_head_stride + d] =
        __float2bfloat16(acc * inv);
#endif
}
