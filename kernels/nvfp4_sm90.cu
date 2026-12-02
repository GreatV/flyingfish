#include <cuda.h>
#include "q38_contract.cuh"

namespace {
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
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

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint32_t addr = smem_u32(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "NVFP4_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra NVFP4_WAIT_%=;\n"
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

__device__ __forceinline__ void mma(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        " %64, %65, 1, 1, 1, 0, 0;\n"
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
        : "l"(desc_a), "l"(desc_b));
#endif
}

}  // namespace

extern "C" __global__ __launch_bounds__(128) void nvfp4_sm90_bf16(
    const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw,
    const uint8_t* scales, const float* global, __nv_bfloat16* y, int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0 || (m & 63) || (n & 127) || (k & 63) ||
        blockDim.x != 128 || gridDim.x != n / 128 || gridDim.y != m / 64) __trap();
    const float gain = __ldg(global);
    if (!isfinite(gain)) __trap();
    extern __shared__ __align__(1024) uint8_t buf[];
    auto* ready = reinterpret_cast<uint64_t*>(buf + 58368);
    const int t = threadIdx.x, m0 = int(blockIdx.y) * 64, n0 = int(blockIdx.x) * 128;
    // Each operand starts on a 1024-byte swizzle boundary.
    auto input = [&](int s) { return buf + s * 8192; };
    auto codes = [&](int s) { return buf + 16384 + s * 4096; };
    auto weight = [&](int s) { return buf + 24576 + s * 16384; };
    auto local = [&](int s) { return reinterpret_cast<uint32_t*>(buf + 57344 + s * 512); };
    if (!t) { mbar_init(ready, 1); mbar_init(ready + 1, 1); mbar_fence_init(); }
    __syncthreads();
    auto stage = [&](int panel) {
        const int s = panel & 1;
        if (!t) {
            mbar_arrive_expect_tx(ready + s, 12288);
            tma_load_2d(input(s), &tx, ready + s, panel * 64, m0);
            tma_load_2d(codes(s), &tw, ready + s, panel * 32, n0);
        }
        local(s)[t] = __ldg(reinterpret_cast<const uint32_t*>(scales +
            size_t(n0 + t) * (k / 16)) + panel);
    };
    float acc[64] = {};
    stage(0);
    for (int panel = 0; panel < k / 64; ++panel) {
        const int s = panel & 1;
        if (panel + 1 < k / 64) stage(panel + 1);
        mbar_wait(ready + s, (panel >> 1) & 1);
        __syncthreads();
        // Eight BF16 values per 16-byte sector; row bits 0..2 XOR the sector index.
        for (int vec = t; vec < 128 * 8; vec += 128) {
            const int row = vec / 8, seg = vec & 7;
            const uint32_t packed = reinterpret_cast<const uint32_t*>(codes(s))[vec];
            const uint8_t scale = uint8_t(local(s)[row] >> (8 * (seg >> 1)));
            const float factor = e4m3_decode(scale) * gain;
            auto* dst = reinterpret_cast<__nv_bfloat16*>(weight(s)) + (vec ^ (row & 7)) * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t nib = (packed >> (4 * j)) & 15;
                dst[j] = __float2bfloat16_rn(((nib & 7) ? e2m1_decode(nib) : 0.0f) * factor);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        wgmma_fence();
        const uint64_t a = make_desc_128b(smem_u32(input(s)));
        const uint64_t b = make_desc_128b(smem_u32(weight(s)));
        #pragma unroll
        for (int j = 0; j < 4; ++j) mma(acc, a + 2 * j, b + 2 * j);
        wgmma_commit(); wgmma_wait0();
        __syncthreads();
    }
    const int r = m0 + (t / 32) * 16 + (t % 32) / 4;
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
        const int c = n0 + 8 * q + 2 * (t & 3);
        #pragma unroll
        for (int v = 0; v < 4; ++v)
            y[size_t(r + 8 * (v / 2)) * n + c + v % 2] = __float2bfloat16_rn(acc[q * 4 + v]);
    }
}
