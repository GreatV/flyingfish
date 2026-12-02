#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Hopper sm_90a warp-specialized TMA + WGMMA INT8 ConvRot product kernel.
// 3 warp groups (384 threads): WG0 TMA producer (40 regs), WG1 & WG2 cooperative consumers (232 regs each, 64 rows each).
// Tile: BM=128, BN=256, BK=128, STAGES=4, SMEM=196,736 B (4 * (16,384 + 32,768) + 128 B mbarriers).

namespace convrot_sm90 {

constexpr int BM = 128;
constexpr int BN = 256;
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
static_assert(TOTAL_SMEM == 196736, "sm90 convrot SMEM layout mismatch");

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
        "CONVROT_SM90_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra CONVROT_SM90_WAIT_%=;\n"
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

template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

// 128B swizzle descriptor: mode=1 (bits 62..63), SBO=1024B>>4=64 (bits 32..45), LBO=16B>>4=1 (bits 16..29).
__device__ __forceinline__ uint64_t make_desc_128b(uint32_t smem_addr) {
    const uint64_t start = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    return start | (1ULL << 16) | (64ULL << 32) | (1ULL << 62);
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n256k32_s8(
    int (&d)[128], uint64_t desc_a, uint64_t desc_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},"
        " %128, %129, %130;\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]),
          "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]),
          "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
          "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]),
          "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
          "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]),
          "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]),
          "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]),
          "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]),
          "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]),
          "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63]),
          "+r"(d[64]), "+r"(d[65]), "+r"(d[66]), "+r"(d[67]),
          "+r"(d[68]), "+r"(d[69]), "+r"(d[70]), "+r"(d[71]),
          "+r"(d[72]), "+r"(d[73]), "+r"(d[74]), "+r"(d[75]),
          "+r"(d[76]), "+r"(d[77]), "+r"(d[78]), "+r"(d[79]),
          "+r"(d[80]), "+r"(d[81]), "+r"(d[82]), "+r"(d[83]),
          "+r"(d[84]), "+r"(d[85]), "+r"(d[86]), "+r"(d[87]),
          "+r"(d[88]), "+r"(d[89]), "+r"(d[90]), "+r"(d[91]),
          "+r"(d[92]), "+r"(d[93]), "+r"(d[94]), "+r"(d[95]),
          "+r"(d[96]), "+r"(d[97]), "+r"(d[98]), "+r"(d[99]),
          "+r"(d[100]), "+r"(d[101]), "+r"(d[102]), "+r"(d[103]),
          "+r"(d[104]), "+r"(d[105]), "+r"(d[106]), "+r"(d[107]),
          "+r"(d[108]), "+r"(d[109]), "+r"(d[110]), "+r"(d[111]),
          "+r"(d[112]), "+r"(d[113]), "+r"(d[114]), "+r"(d[115]),
          "+r"(d[116]), "+r"(d[117]), "+r"(d[118]), "+r"(d[119]),
          "+r"(d[120]), "+r"(d[121]), "+r"(d[122]), "+r"(d[123]),
          "+r"(d[124]), "+r"(d[125]), "+r"(d[126]), "+r"(d[127])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
#endif
}

__device__ __forceinline__ float ldg_f32(const float* p, bool live) {
    float v = 0.0f;
    if (live) {
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    }
    return v;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t x;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(x) : "f"(a), "f"(b));
    return x;
}

__device__ __forceinline__ void store_pair(
    __nv_bfloat16* __restrict__ row_ptr, int n, bool even_n, int c0, int acc0, int acc1, float sx, float sw0, float sw1) {
    const float v0 = __fmul_rn(__fmul_rn(static_cast<float>(acc0), sx), sw0);
    const float v1 = __fmul_rn(__fmul_rn(static_cast<float>(acc1), sx), sw1);
    if (even_n && c0 + 1 < n) {
        *reinterpret_cast<uint32_t*>(row_ptr + c0) = pack_bf16x2(v0, v1);
    } else {
        if (c0 < n) row_ptr[c0] = __float2bfloat16(v0);
        if (c0 + 1 < n) row_ptr[c0 + 1] = __float2bfloat16(v1);
    }
}

}  // namespace convrot_sm90

extern "C" __global__ __launch_bounds__(384, 1) void convrot_product_sm90_wgmma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ scales,
    const float* __restrict__ wscale,
    __nv_bfloat16* __restrict__ y,
    int rows,
    int k,
    int n,
    int m_fast) {
    using namespace convrot_sm90;
    if (rows <= 0 || n <= 0 || k <= 0 || (k & 63) != 0) __trap();
    const int m_tile = m_fast ? static_cast<int>(blockIdx.x + blockIdx.z * gridDim.x)
                              : static_cast<int>(blockIdx.y);
    const int n_tile = m_fast ? static_cast<int>(blockIdx.y)
                              : static_cast<int>(blockIdx.x);
    const int m0 = m_tile * BM;
    const int n0 = n_tile * BN;
    if (m0 >= rows || n0 >= n) return;

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* smem_a = smem;
    uint8_t* smem_b = smem + A_TOTAL_BYTES;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem + A_TOTAL_BYTES + B_TOTAL_BYTES);
    uint64_t* mbar_empty = mbar_full + STAGES;

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int tid_wg = tid & 127;
    const int tiles = (k + BK - 1) / BK;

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
            for (int kt = 0; kt < tiles; ++kt) {
                const int s = kt & (STAGES - 1);
                const uint32_t phase = static_cast<uint32_t>((kt >> 2) & 1);
                if (kt >= STAGES) {
                    mbar_wait(&mbar_empty[s], phase ^ 1u);
                }
                mbar_arrive_expect_tx(&mbar_full[s], STAGE_BYTES);
                tma_load_2d(smem_a + s * A_STAGE_BYTES, &tmap_a, &mbar_full[s], kt * BK, m0);
                tma_load_2d(smem_b + s * B_STAGE_BYTES, &tmap_b, &mbar_full[s], kt * BK, n0);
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
    const uint32_t smem_a_wg = smem_u32(smem_a + cwg * (64 * BK));
    const uint32_t smem_b_base = smem_u32(smem_b);

    int acc[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) acc[i] = 0;

    for (int kt = 0; kt < tiles; ++kt) {
        const int s = kt & (STAGES - 1);
        const uint32_t phase = static_cast<uint32_t>((kt >> 2) & 1);
        mbar_wait(&mbar_full[s], phase);
        const uint64_t da0 = make_desc_128b(smem_a_wg + s * A_STAGE_BYTES);
        const uint64_t db0 = make_desc_128b(smem_b_base + s * B_STAGE_BYTES);
        wgmma_fence();
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const uint64_t off = static_cast<uint64_t>(ki * 2);
            wgmma_m64n256k32_s8<1>(acc, da0 + off, db0 + off);
        }
        wgmma_commit();
        if (kt >= 1) {
            wgmma_wait<1>();
            mbar_arrive(&mbar_empty[(kt - 1) & (STAGES - 1)]);
        }
    }
    wgmma_wait<0>();

    const int r0 = m0 + cwg * 64 + warp * 16 + group_id;
    const int r1 = r0 + 8;
    const bool r0_live = r0 < rows;
    const bool r1_live = r1 < rows;
    const bool even_n = ((n & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
    const float sx0 = ldg_f32(scales + r0, r0_live);
    const float sx1 = ldg_f32(scales + r1, r1_live);
    __nv_bfloat16* row0 = y + static_cast<long long>(r0) * n;
    __nv_bfloat16* row1 = y + static_cast<long long>(r1) * n;

#pragma unroll
    for (int q = 0; q < 32; ++q) {
        const int c0 = n0 + q * 8 + t2;
        const float sw0 = ldg_f32(wscale + c0, c0 < n);
        const float sw1 = ldg_f32(wscale + (c0 + 1), (c0 + 1) < n);
        if (r0_live) {
            store_pair(row0, n, even_n, c0, acc[q * 4 + 0], acc[q * 4 + 1], sx0, sw0, sw1);
        }
        if (r1_live) {
            store_pair(row1, n, even_n, c0, acc[q * 4 + 2], acc[q * 4 + 3], sx1, sw0, sw1);
        }
    }
}
