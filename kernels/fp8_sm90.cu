#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Hopper sm_90a warp-specialized TMA + WGMMA FP8 block-scaled W8A8 linear kernels.
// 3 warp groups (384 threads): WG0 TMA producer (40 regs), WG1 & WG2 consumers (232 regs each, 64 rows each).
// Tile: BM=128, BN=128, BK=128, STAGES=4, SMEM=131,200 B (4 * (16,384 + 16,384) + 128 B mbarriers).

namespace fp8_sm90 {

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 128;
constexpr int STAGES = 4;
constexpr int A_STAGE_BYTES = BM * BK;
constexpr int B_STAGE_BYTES = BN * BK;
constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
constexpr int A_TOTAL_BYTES = STAGES * A_STAGE_BYTES;
constexpr int B_TOTAL_BYTES = STAGES * B_STAGE_BYTES;
constexpr int MBAR_BYTES = 128;
constexpr int TOTAL_SMEM = A_TOTAL_BYTES + B_TOTAL_BYTES + MBAR_BYTES;

static_assert((A_TOTAL_BYTES + B_TOTAL_BYTES) % 128 == 0, "mbarriers require 128B alignment");
static_assert(TOTAL_SMEM == 131200, "sm90 fp8 SMEM layout mismatch");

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
        "FP8_SM90_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra FP8_SM90_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
#endif
}

__device__ __forceinline__ void tma_load_2d(
    void* dst, const CUtensorMap* tmap, uint64_t* mbar, int c0, int c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint32_t dst_addr = smem_u32(dst);
    const uint32_t mbar_addr = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_addr) : "memory");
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

// 128B swizzle descriptor: mode=1 (bits 62..63), SBO=1024B>>4=64 (bits 32..45), LBO=16B>>4=1 (bits 16..29).
__device__ __forceinline__ uint64_t make_desc_128b(uint32_t smem_addr) {
    const uint64_t start = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    return start | (1ULL << 16) | (64ULL << 32) | (1ULL << 62);
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k32_e4m3(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        " %64, %65, %66, 1, 1;\n"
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

__device__ __forceinline__ float decode_scale(float value) { return value; }
__device__ __forceinline__ float decode_scale(uint8_t code) {
    if (code == 0xffu) return __uint_as_float(0x7fc00000u);
    return ldexpf(1.0f, static_cast<int>(code) - 127);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t x;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(x) : "f"(a), "f"(b));
    return x;
}

__device__ __forceinline__ void store_pair(
    __nv_bfloat16* __restrict__ row_ptr, int n, bool even_n, int c0, float v0, float v1) {
    if (even_n && c0 + 1 < n) {
        *reinterpret_cast<uint32_t*>(row_ptr + c0) = pack_bf16x2(v0, v1);
    } else {
        if (c0 < n) row_ptr[c0] = __float2bfloat16_rn(v0);
        if (c0 + 1 < n) row_ptr[c0 + 1] = __float2bfloat16_rn(v1);
    }
}

template <typename Scale, int BLOCK>
__device__ __forceinline__ void run_block_wgmma(
    const CUtensorMap* __restrict__ tmap_x,
    const CUtensorMap* __restrict__ tmap_w,
    const Scale* __restrict__ sw,
    const Scale* __restrict__ sx,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    static_assert(BLOCK == 128 || BLOCK == 32, "sm90 fp8 supports block 128 and 32");
    if (m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0) __trap();
    const int n_tile = static_cast<int>(blockIdx.x);
    const int m_tile = static_cast<int>(blockIdx.y);
    const int m0 = m_tile * BM;
    const int n0 = n_tile * BN;
    if (m0 >= m || n0 >= n) return;

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* smem_a = smem;
    uint8_t* smem_b = smem + A_TOTAL_BYTES;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem + A_TOTAL_BYTES + B_TOTAL_BYTES);
    uint64_t* mbar_empty = mbar_full + STAGES;

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int tid_wg = tid & 127;
    const int k_tiles = (k + BK - 1) / BK;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(&mbar_full[s], 1);
            mbar_init(&mbar_empty[s], 256);
        }
        mbar_fence_init();
    }
    __syncthreads();

    if (wg == 0) {
        reg_dec<40>();
        if (tid_wg == 0) {
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int s = kt & (STAGES - 1);
                const uint32_t phase = static_cast<uint32_t>((kt >> 2) & 1);
                if (kt >= STAGES) {
                    mbar_wait(&mbar_empty[s], phase ^ 1u);
                }
                mbar_arrive_expect_tx(&mbar_full[s], STAGE_BYTES);
                tma_load_2d(smem_a + s * A_STAGE_BYTES, tmap_x, &mbar_full[s], kt * BK, m0);
                tma_load_2d(smem_b + s * B_STAGE_BYTES, tmap_w, &mbar_full[s], kt * BK, n0);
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
    const int r0 = m0 + cwg * 64 + warp * 16 + group_id;
    const int r1 = r0 + 8;
    const bool r0_live = r0 < m;
    const bool r1_live = r1 < m;
    const uint32_t smem_a_wg = smem_u32(smem_a + cwg * (64 * BK));
    const uint32_t smem_b_base = smem_u32(smem_b);

    const uint64_t groups = (static_cast<uint64_t>(k) + BLOCK - 1) / BLOCK;
    const uint64_t n_groups = (static_cast<uint64_t>(n) + BLOCK - 1) / BLOCK;

    float final_acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) final_acc[i] = 0.0f;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int s = kt & (STAGES - 1);
        const uint32_t phase = static_cast<uint32_t>((kt >> 2) & 1);
        mbar_wait(&mbar_full[s], phase);
        const uint64_t da0 = make_desc_128b(smem_a_wg + s * A_STAGE_BYTES);
        const uint64_t db0 = make_desc_128b(smem_b_base + s * B_STAGE_BYTES);

        if constexpr (BLOCK == 128) {
            float block_acc[64] = {};
            wgmma_fence();
            wgmma_m64n128k32_e4m3<0>(block_acc, da0, db0);
            wgmma_m64n128k32_e4m3<1>(block_acc, da0 + 2ULL, db0 + 2ULL);
            wgmma_m64n128k32_e4m3<1>(block_acc, da0 + 4ULL, db0 + 4ULL);
            wgmma_m64n128k32_e4m3<1>(block_acc, da0 + 6ULL, db0 + 6ULL);
            wgmma_commit();
            wgmma_wait0();
            mbar_arrive(&mbar_empty[s]);

            const float s_w = decode_scale(sw[static_cast<uint64_t>(n_tile) * groups + kt]);
            const float sc0 = r0_live ? s_w * decode_scale(sx[static_cast<uint64_t>(r0) * groups + kt]) : 0.0f;
            const float sc1 = r1_live ? s_w * decode_scale(sx[static_cast<uint64_t>(r1) * groups + kt]) : 0.0f;
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                final_acc[q * 4 + 0] = fmaf(block_acc[q * 4 + 0], sc0, final_acc[q * 4 + 0]);
                final_acc[q * 4 + 1] = fmaf(block_acc[q * 4 + 1], sc0, final_acc[q * 4 + 1]);
                final_acc[q * 4 + 2] = fmaf(block_acc[q * 4 + 2], sc1, final_acc[q * 4 + 2]);
                final_acc[q * 4 + 3] = fmaf(block_acc[q * 4 + 3], sc1, final_acc[q * 4 + 3]);
            }
        } else {
            for (int ki = 0; ki < 4; ++ki) {
                const uint64_t g = static_cast<uint64_t>(kt) * 4 + ki;
                if (g >= groups) break;
                const uint64_t off = static_cast<uint64_t>(ki * 2);
                float block_acc[64] = {};
                wgmma_fence();
                wgmma_m64n128k32_e4m3<0>(block_acc, da0 + off, db0 + off);
                wgmma_commit();
                wgmma_wait0();

                const float sx0 = r0_live ? decode_scale(sx[static_cast<uint64_t>(r0) * groups + g]) : 0.0f;
                const float sx1 = r1_live ? decode_scale(sx[static_cast<uint64_t>(r1) * groups + g]) : 0.0f;
#pragma unroll
                for (int quad = 0; quad < 4; ++quad) {
                    const uint64_t n_grp = static_cast<uint64_t>(n_tile) * 4 + quad;
                    const float s_w = (n_grp < n_groups) ? decode_scale(sw[n_grp * groups + g]) : 0.0f;
                    const float sc0 = s_w * sx0;
                    const float sc1 = s_w * sx1;
#pragma unroll
                    for (int dq = 0; dq < 4; ++dq) {
                        const int q = quad * 4 + dq;
                        final_acc[q * 4 + 0] = fmaf(block_acc[q * 4 + 0], sc0, final_acc[q * 4 + 0]);
                        final_acc[q * 4 + 1] = fmaf(block_acc[q * 4 + 1], sc0, final_acc[q * 4 + 1]);
                        final_acc[q * 4 + 2] = fmaf(block_acc[q * 4 + 2], sc1, final_acc[q * 4 + 2]);
                        final_acc[q * 4 + 3] = fmaf(block_acc[q * 4 + 3], sc1, final_acc[q * 4 + 3]);
                    }
                }
            }
            mbar_arrive(&mbar_empty[s]);
        }
    }

    const bool even_n = ((n & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
    __nv_bfloat16* row0 = y + static_cast<uint64_t>(r0) * n;
    __nv_bfloat16* row1 = y + static_cast<uint64_t>(r1) * n;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        const int c0 = n0 + q * 8 + t2;
        if (r0_live) {
            store_pair(row0, n, even_n, c0, final_acc[q * 4 + 0], final_acc[q * 4 + 1]);
        }
        if (r1_live) {
            store_pair(row1, n, even_n, c0, final_acc[q * 4 + 2], final_acc[q * 4 + 3]);
        }
    }
}

}  // namespace fp8_sm90

extern "C" __global__ __launch_bounds__(384, 1) void fp8_sm90_block_f32_128_wgmma(
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    fp8_sm90::run_block_wgmma<float, 128>(&tmap_x, &tmap_w, sw, sx, y, m, n, k);
}

extern "C" __global__ __launch_bounds__(384, 1) void fp8_sm90_block_e8m0_32_wgmma(
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w,
    const uint8_t* __restrict__ sw,
    const uint8_t* __restrict__ sx,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    fp8_sm90::run_block_wgmma<uint8_t, 32>(&tmap_x, &tmap_w, sw, sx, y, m, n, k);
}
