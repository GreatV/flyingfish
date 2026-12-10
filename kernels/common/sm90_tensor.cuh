#pragma once

#include <cuda.h>
#include <stdint.h>

#include "async_copy_ldmatrix.cuh"

#if !defined(__HIP__)
namespace sm90_tensor {

using ff_async_ldm::smem_u32;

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
#else
    (void)mbar;
    (void)count;
#endif
}

__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* mbar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(bytes) : "memory");
#else
    (void)mbar;
    (void)bytes;
#endif
}

__device__ __forceinline__ void mbar_arrive(uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
#else
    (void)mbar;
#endif
}

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t addr = smem_u32(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "SM90_MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra SM90_MBAR_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
#else
    (void)mbar;
    (void)phase;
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
#else
    (void)dst;
    (void)tmap;
    (void)mbar;
    (void)c0;
    (void)c1;
#endif
}

__device__ __forceinline__ void tma_load_3d(
    void* dst, const CUtensorMap* tmap, uint64_t* mbar, int c0, int c1, int c2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint32_t dst_addr = smem_u32(dst);
    const uint32_t mbar_addr = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr) : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint32_t dst_addr = smem_u32(dst);
    const uint32_t mbar_addr = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr) : "memory");
#else
    (void)dst;
    (void)tmap;
    (void)mbar;
    (void)c0;
    (void)c1;
    (void)c2;
#endif
}

__device__ __forceinline__ void bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(threads) : "memory");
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

__device__ __forceinline__ void wgmma_wait0() {
    wgmma_wait<0>();
}

// 128B swizzle descriptor: mode=1 (bits 62..63), SBO=1024B>>4=64 (bits 32..45), LBO=16B>>4=1 (bits 16..29).
__device__ __forceinline__ uint64_t make_desc_128b(uint32_t smem_addr) {
    const uint64_t start = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    return start | (1ULL << 16) | (64ULL << 32) | (1ULL << 62);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    (void)a;
    (void)b;
    return 0u;
#endif
}

}  // namespace sm90_tensor
#endif
