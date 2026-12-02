// Blackwell sm_120a block-scaled FP8 E4M3 GEMM kernels (BM=64, BN=128, BK=64, STAGES=3).
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

constexpr int SM120_BM = 64;
constexpr int SM120_BN = 128;
constexpr int SM120_BK = 64;
constexpr int SM120_STAGES = 3;
constexpr int SM120_STAGE_A_BYTES = SM120_BM * SM120_BK;
constexpr int SM120_STAGE_B_BYTES = SM120_BN * SM120_BK;
constexpr int SM120_SMEM_BYTES = SM120_STAGES * (SM120_STAGE_A_BYTES + SM120_STAGE_B_BYTES);
static_assert(SM120_SMEM_BYTES == 36864, "3-stage 64x128x64 SMEM size");
static_assert(SM120_SMEM_BYTES <= 49152, "fits static 48 KiB SMEM limit");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int swizzle_c16(int row, int c16) {
    return c16 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
#else
    (void)dst;
    (void)src;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("cp.async.commit_group;");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    r0 = r1 = r2 = r3 = addr;
#endif
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
        float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

template <int BID, int TID_A>
__device__ __forceinline__ void mma_mxfp8_m16n8k32(
        float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
        uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (BID == 0 && TID_A == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
            ".f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
              "r"(sfa), "r"(sfb));
    } else if constexpr (BID == 0 && TID_A == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
            ".f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 1}, %11, {0, 0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
              "r"(sfa), "r"(sfb));
    } else if constexpr (BID == 1 && TID_A == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
            ".f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {1, 0}, %11, {1, 0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
              "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
            ".f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {1, 1}, %11, {1, 0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
              "r"(sfa), "r"(sfb));
    }
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
#endif
}

__device__ __forceinline__ void load_stage(
        uint8_t* smem_a, uint8_t* smem_b,
        const uint8_t* x, const uint8_t* w,
        uint64_t cta_m, uint64_t cta_n, uint64_t k0,
        uint64_t m, uint64_t n, uint64_t k, int tid) {
    const int r = tid >> 2;
    const int c16 = tid & 3;
    const uint64_t g_col = k0 + uint64_t(c16 * 16);
    const int sc16 = swizzle_c16(r, c16);

    uint8_t* const dst_a = smem_a + r * SM120_BK + sc16 * 16;
    const uint64_t g_row_a = cta_m + uint64_t(r);
    if (g_row_a < m && g_col < k) {
        cp_async_cg_16(smem_u32(dst_a), x + g_row_a * k + g_col);
    } else {
        *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int rb = r + i * 64;
        uint8_t* const dst_b = smem_b + rb * SM120_BK + sc16 * 16;
        const uint64_t g_row_b = cta_n + uint64_t(rb);
        if (g_row_b < n && g_col < k) {
            cp_async_cg_16(smem_u32(dst_b), w + g_row_b * k + g_col);
        } else {
            *reinterpret_cast<uint4*>(dst_b) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void load_a_frags(
        uint32_t (&a_frag)[2][4], const uint8_t* smem_a, int wm, int ki, int lane) {
    const int lane_c16 = ki * 2 + (lane >> 4);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int lane_row = wm * 32 + mi * 16 + (lane & 15);
        const int sc16 = swizzle_c16(lane_row, lane_c16);
        ldmatrix_x4(
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            smem_u32(smem_a + lane_row * SM120_BK + sc16 * 16));
    }
}

__device__ __forceinline__ void load_b_pair(
        uint32_t (&b_frag)[4], const uint8_t* smem_b, int wn, int nb, int ki, int lane) {
    const int lane_row = wn * 32 + nb * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int lane_c16 = ki * 2 + ((lane >> 3) & 1);
    const int sc16 = swizzle_c16(lane_row, lane_c16);
    ldmatrix_x4(
        b_frag[0], b_frag[1], b_frag[2], b_frag[3],
        smem_u32(smem_b + lane_row * SM120_BK + sc16 * 16));
}

__device__ __forceinline__ void store_epilogue(
        const float (&final_acc)[2][4][4], __nv_bfloat16* y,
        uint64_t warp_m, uint64_t warp_n, uint64_t m, uint64_t n, int group, int thread) {
    const bool even_n = ((n & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint64_t r0 = warp_m + uint64_t(mi * 16 + group);
        const uint64_t r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint64_t c0 = warp_n + uint64_t(ni * 8 + 2 * thread);
            if (r0 < m) {
                if (even_n && c0 + 1 < n) {
                    const uint32_t p =
                        uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(final_acc[mi][ni][0]))) |
                        (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(final_acc[mi][ni][1])))
                         << 16);
                    *reinterpret_cast<uint32_t*>(y + r0 * n + c0) = p;
                } else {
                    if (c0 < n) y[r0 * n + c0] = __float2bfloat16_rn(final_acc[mi][ni][0]);
                    if (c0 + 1 < n) y[r0 * n + c0 + 1] = __float2bfloat16_rn(final_acc[mi][ni][1]);
                }
            }
            if (r1 < m) {
                if (even_n && c0 + 1 < n) {
                    const uint32_t p =
                        uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(final_acc[mi][ni][2]))) |
                        (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(final_acc[mi][ni][3])))
                         << 16);
                    *reinterpret_cast<uint32_t*>(y + r1 * n + c0) = p;
                } else {
                    if (c0 < n) y[r1 * n + c0] = __float2bfloat16_rn(final_acc[mi][ni][2]);
                    if (c0 + 1 < n) y[r1 * n + c0 + 1] = __float2bfloat16_rn(final_acc[mi][ni][3]);
                }
            }
        }
    }
}

__device__ __forceinline__ bool valid_launch(
        const uint8_t* w, const uint8_t* x, int m, int n, int k) {
    return m > 0 && n > 0 && k > 0 && (k & 15) == 0 &&
           blockDim.x == 256 && blockDim.y == 1 && blockDim.z == 1 &&
           gridDim.y == 1 && gridDim.z == 1 &&
           w != nullptr && x != nullptr &&
           (reinterpret_cast<uintptr_t>(w) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
}

}  // namespace

// Launch: grid ceil(M/64)*ceil(N/128), block 256, static SMEM 36,864 B.
extern "C" __global__ __launch_bounds__(256, 2) void fp8_sm120_block_e8m0_32_mxfp8(
        const uint8_t* __restrict__ w,
        const uint8_t* __restrict__ sw,
        const uint8_t* __restrict__ x,
        const uint8_t* __restrict__ sx,
        __nv_bfloat16* __restrict__ y,
        int m,
        int n,
        int k) {
    if (!valid_launch(w, x, m, n, k)) {
        __trap();
        return;
    }
    __shared__ alignas(128) uint8_t smem_a[SM120_STAGES][SM120_STAGE_A_BYTES];
    __shared__ alignas(128) uint8_t smem_b[SM120_STAGES][SM120_STAGE_B_BYTES];

    const uint64_t mu = uint64_t(m);
    const uint64_t nu = uint64_t(n);
    const uint64_t ku = uint64_t(k);
    const uint64_t n_tiles = (nu + SM120_BN - 1) / SM120_BN;
    const uint64_t cta_m = (uint64_t(blockIdx.x) / n_tiles) * SM120_BM;
    const uint64_t cta_n = (uint64_t(blockIdx.x) % n_tiles) * SM120_BN;

    const int tid = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 2;
    const int wn = warp_id & 3;
    const int group = lane >> 2;
    const int thread = lane & 3;

    const uint64_t warp_m = cta_m + uint64_t(wm * 32);
    const uint64_t warp_n = cta_n + uint64_t(wn * 32);
    const uint64_t groups = (ku + 31) / 32;
    const uint64_t n_blocks = (nu + 31) / 32;
    const uint64_t col_block = warp_n / 32;
    // PTX 8.7 block_scale.scale_vec::1X SF_A mapping: t1 selects mi (thread-id-a), t0 selects +8, q selects 0..7.
    const uint64_t sfa_row = warp_m + uint64_t(((lane >> 1) & 1) * 16 + (lane & 1) * 8 + group);

    const int num_k = int((ku + SM120_BK - 1) / SM120_BK);
    #pragma unroll
    for (int s = 0; s < SM120_STAGES - 1; ++s) {
        if (s < num_k) {
            load_stage(smem_a[s], smem_b[s], x, w, cta_m, cta_n, uint64_t(s * SM120_BK),
                       mu, nu, ku, tid);
        }
        cp_async_commit();
    }

    float final_acc[2][4][4] = {};
    for (int t = 0; t < num_k; ++t) {
        cp_async_wait_group<SM120_STAGES - 2>();
        __syncthreads();

        const int next_t = t + (SM120_STAGES - 1);
        if (next_t < num_k) {
            const int dst_s = next_t % SM120_STAGES;
            load_stage(smem_a[dst_s], smem_b[dst_s], x, w, cta_m, cta_n,
                       uint64_t(next_t * SM120_BK), mu, nu, ku, tid);
        }
        cp_async_commit();

        const uint64_t gk0 = uint64_t(t) * 2;
        const uint64_t gk1 = gk0 + 1;
        uint32_t sfa = 0x7f7fu;
        if (sfa_row < mu) {
            const uint8_t* const sx_row = sx + sfa_row * groups;
            const uint32_t s0 = uint32_t(__ldg(sx_row + gk0));
            const uint32_t s1 = gk1 < groups ? uint32_t(__ldg(sx_row + gk1)) : 0x7fu;
            sfa = s0 | (s1 << 8);
        }
        uint32_t sfb = 0x7f7fu;
        if (col_block < n_blocks) {
            const uint8_t* const sw_row = sw + col_block * groups;
            const uint32_t s0 = uint32_t(__ldg(sw_row + gk0));
            const uint32_t s1 = gk1 < groups ? uint32_t(__ldg(sw_row + gk1)) : 0x7fu;
            sfb = s0 | (s1 << 8);
        }

        const int cur_s = t % SM120_STAGES;
        uint32_t a_frag[2][4];
        uint32_t b_frag[4];

        load_a_frags(a_frag, smem_a[cur_s], wm, 0, lane);
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            load_b_pair(b_frag, smem_b[cur_s], wn, nb, 0, lane);
            mma_mxfp8_m16n8k32<0, 0>(final_acc[0][nb * 2], a_frag[0], b_frag[0], b_frag[1], sfa, sfb);
            mma_mxfp8_m16n8k32<0, 1>(final_acc[1][nb * 2], a_frag[1], b_frag[0], b_frag[1], sfa, sfb);
            mma_mxfp8_m16n8k32<0, 0>(final_acc[0][nb * 2 + 1], a_frag[0], b_frag[2], b_frag[3], sfa, sfb);
            mma_mxfp8_m16n8k32<0, 1>(final_acc[1][nb * 2 + 1], a_frag[1], b_frag[2], b_frag[3], sfa, sfb);
        }

        load_a_frags(a_frag, smem_a[cur_s], wm, 1, lane);
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            load_b_pair(b_frag, smem_b[cur_s], wn, nb, 1, lane);
            mma_mxfp8_m16n8k32<1, 0>(final_acc[0][nb * 2], a_frag[0], b_frag[0], b_frag[1], sfa, sfb);
            mma_mxfp8_m16n8k32<1, 1>(final_acc[1][nb * 2], a_frag[1], b_frag[0], b_frag[1], sfa, sfb);
            mma_mxfp8_m16n8k32<1, 0>(final_acc[0][nb * 2 + 1], a_frag[0], b_frag[2], b_frag[3], sfa, sfb);
            mma_mxfp8_m16n8k32<1, 1>(final_acc[1][nb * 2 + 1], a_frag[1], b_frag[2], b_frag[3], sfa, sfb);
        }
    }
    cp_async_wait_group<0>();

    store_epilogue(final_acc, y, warp_m, warp_n, mu, nu, group, thread);
}

// Launch: grid ceil(M/64)*ceil(N/128), block 256, static SMEM 36,864 B.
extern "C" __global__ __launch_bounds__(256, 2) void fp8_sm120_block_f32_128_mma(
        const uint8_t* __restrict__ w,
        const float* __restrict__ sw,
        const uint8_t* __restrict__ x,
        const float* __restrict__ sx,
        __nv_bfloat16* __restrict__ y,
        int m,
        int n,
        int k) {
    if (!valid_launch(w, x, m, n, k)) {
        __trap();
        return;
    }
    __shared__ alignas(128) uint8_t smem_a[SM120_STAGES][SM120_STAGE_A_BYTES];
    __shared__ alignas(128) uint8_t smem_b[SM120_STAGES][SM120_STAGE_B_BYTES];

    const uint64_t mu = uint64_t(m);
    const uint64_t nu = uint64_t(n);
    const uint64_t ku = uint64_t(k);
    const uint64_t n_tiles = (nu + SM120_BN - 1) / SM120_BN;
    const uint64_t cta_m = (uint64_t(blockIdx.x) / n_tiles) * SM120_BM;
    const uint64_t cta_n = (uint64_t(blockIdx.x) % n_tiles) * SM120_BN;

    const int tid = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 2;
    const int wn = warp_id & 3;
    const int group = lane >> 2;
    const int thread = lane & 3;

    const uint64_t warp_m = cta_m + uint64_t(wm * 32);
    const uint64_t warp_n = cta_n + uint64_t(wn * 32);
    const uint64_t groups = (ku + 127) / 128;
    const uint64_t sw_row_idx = cta_n / 128;

    const int num_k = int((ku + SM120_BK - 1) / SM120_BK);
    #pragma unroll
    for (int s = 0; s < SM120_STAGES - 1; ++s) {
        if (s < num_k) {
            load_stage(smem_a[s], smem_b[s], x, w, cta_m, cta_n, uint64_t(s * SM120_BK),
                       mu, nu, ku, tid);
        }
        cp_async_commit();
    }

    float final_acc[2][4][4] = {};
    float block_acc[2][4][4] = {};
    for (int t = 0; t < num_k; ++t) {
        cp_async_wait_group<SM120_STAGES - 2>();
        __syncthreads();

        const int next_t = t + (SM120_STAGES - 1);
        if (next_t < num_k) {
            const int dst_s = next_t % SM120_STAGES;
            load_stage(smem_a[dst_s], smem_b[dst_s], x, w, cta_m, cta_n,
                       uint64_t(next_t * SM120_BK), mu, nu, ku, tid);
        }
        cp_async_commit();

        if ((t & 1) == 0) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) block_acc[mi][ni][i] = 0.0f;
        }

        const int cur_s = t % SM120_STAGES;
        uint32_t a_frag[2][4];
        uint32_t b_frag[4];
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            load_a_frags(a_frag, smem_a[cur_s], wm, ki, lane);
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                load_b_pair(b_frag, smem_b[cur_s], wn, nb, ki, lane);
                mma_fp8_m16n8k32(block_acc[0][nb * 2], a_frag[0], b_frag[0], b_frag[1]);
                mma_fp8_m16n8k32(block_acc[1][nb * 2], a_frag[1], b_frag[0], b_frag[1]);
                mma_fp8_m16n8k32(block_acc[0][nb * 2 + 1], a_frag[0], b_frag[2], b_frag[3]);
                mma_fp8_m16n8k32(block_acc[1][nb * 2 + 1], a_frag[1], b_frag[2], b_frag[3]);
            }
        }

        if ((t & 1) == 1 || (t + 1 == num_k)) {
            const uint64_t g = uint64_t(t >> 1);
            const float sw_val = cta_n < nu ? __ldg(sw + sw_row_idx * groups + g) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint64_t r0 = warp_m + uint64_t(mi * 16 + group);
                const uint64_t r1 = r0 + 8;
                const float s0 = r0 < mu ? __ldg(sx + r0 * groups + g) * sw_val : 0.0f;
                const float s1 = r1 < mu ? __ldg(sx + r1 * groups + g) * sw_val : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    final_acc[mi][ni][0] = fmaf(block_acc[mi][ni][0], s0, final_acc[mi][ni][0]);
                    final_acc[mi][ni][1] = fmaf(block_acc[mi][ni][1], s0, final_acc[mi][ni][1]);
                    final_acc[mi][ni][2] = fmaf(block_acc[mi][ni][2], s1, final_acc[mi][ni][2]);
                    final_acc[mi][ni][3] = fmaf(block_acc[mi][ni][3], s1, final_acc[mi][ni][3]);
                }
            }
        }
    }
    cp_async_wait_group<0>();

    store_epilogue(final_acc, y, warp_m, warp_n, mu, nu, group, thread);
}
