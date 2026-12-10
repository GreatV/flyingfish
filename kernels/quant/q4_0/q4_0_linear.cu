// GGUF Q4_0: 18 bytes per 32 weights. F16 scale d at byte 0; low nibble = j, high nibble = j+16.
// Blocks run along the official row-major [out, in] flat order; no transpose.
#include "../../common/gpu_compat.cuh"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
__device__ __forceinline__ __nv_bfloat16 q4_0_fp16(float value) {
    const unsigned short bits = __half_as_ushort(__float2half_rn(value));
    if ((bits & 0x7c00u) == 0x7c00u) __trap();
    return __ushort_as_bfloat16(bits);
}

__device__ __forceinline__ __nv_bfloat162 q4_0_fp16_pair(float x, float y) {
    return __nv_bfloat162(q4_0_fp16(x), q4_0_fp16(y));
}

#define __float2bfloat16_rn(v) q4_0_fp16(v)
#define __floats2bfloat162_rn(x, y) q4_0_fp16_pair(x, y)

// The first failing projection owns the request's nonzero tag.
extern "C" __global__ void gguf_check_fp16_io(
        const unsigned short* x, const unsigned short* y, unsigned rows,
        unsigned k, unsigned n, unsigned long long ldx, unsigned long long ldy,
        unsigned tag, unsigned* fault) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned width = k > n ? k : n;
    if (i >= (unsigned long long)rows * width) return;
    const unsigned row = i / width, col = i % width;
    if ((col < k && (x[row * ldx + col] & 0x7c00u) == 0x7c00u) ||
        (col < n && (y[row * ldy + col] & 0x7c00u) == 0x7c00u))
        atomicCAS(fault, 0u, tag);
}
#endif
#include <stdint.h>

#if defined(__HIP__)
__device__ __forceinline__ float q4_0_scale(const uint8_t* block) {
    return __half2float(__ushort_as_half(uint16_t(block[0]) | (uint16_t(block[1]) << 8)));
}

__device__ __forceinline__ void q4_0_block_bf16(const uint8_t* block, __nv_bfloat16* out) {
    const float d = q4_0_scale(block);
    const uint8_t* qs = block + 2;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        out[j] = __float2bfloat16_rn((float)((qs[j] & 0x0f) - 8) * d);
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        out[16 + j] = __float2bfloat16_rn((float)((qs[j] >> 4) - 8) * d);
}

__device__ __forceinline__ void q4_0_block_f32(const uint8_t* block, float* out) {
    const float d = q4_0_scale(block);
    const uint8_t* qs = block + 2;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        out[j] = (float)((qs[j] & 0x0f) - 8) * d;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        out[16 + j] = (float)((qs[j] >> 4) - 8) * d;
}

extern "C" __global__ void q4_0_dequant_bf16(
        const uint8_t* __restrict__ blocks, __nv_bfloat16* __restrict__ out,
        long long blocks_count) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= blocks_count) return;
    q4_0_block_bf16(blocks + index * 18, out + index * 32);
}

extern "C" __global__ void q4_0_dequant_f32(
        const uint8_t* __restrict__ blocks, float* __restrict__ out,
        long long blocks_count) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= blocks_count) return;
    q4_0_block_f32(blocks + index * 18, out + index * 32);
}

extern "C" __global__ void q4_0_dequant_swap_halves_bf16(
        const uint8_t* __restrict__ blocks, __nv_bfloat16* __restrict__ out,
        long long rows, long long cols) {
    if (rows <= 0 || (rows & 1) != 0 || cols <= 0 || (cols & 31) != 0) { __trap(); return; }
    const long long per_row = cols >> 5;
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * per_row) return;
    const long long row = index / per_row;
    const long long column = index - row * per_row;
    const long long half = rows >> 1;
    const long long dest = row < half ? row + half : row - half;
    q4_0_block_bf16(blocks + index * 18, out + dest * cols + column * 32);
}

#else
__device__ __forceinline__ uint32_t q4_0_word(const uint8_t* tile, unsigned lane, unsigned bytes) {
    const unsigned offset = 4 * lane;
    if (offset >= bytes) return 0;
    if ((reinterpret_cast<uintptr_t>(tile) & 3) == 0 && offset + 4 <= bytes)
        return reinterpret_cast<const uint32_t*>(tile)[lane];
    const uint8_t* p = tile + offset;
    uint32_t word = uint32_t(p[0]) | (uint32_t(p[1]) << 8);
    if (offset + 2 < bytes)
        word |= (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    return word;
}

__device__ __forceinline__ uint16_t q4_0_halfword(uint32_t word, unsigned index) {
    const uint32_t pair = __shfl_sync(FF_WARP_MASK, word, index / 2);
    return static_cast<uint16_t>(pair >> (16 * (index & 1)));
}

__device__ __forceinline__ void q4_0_store_pair(__nv_bfloat16* out, float x, float y) {
    if ((reinterpret_cast<uintptr_t>(out) & 3) == 0) {
        *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(x, y);
    } else {
        out[0] = __float2bfloat16_rn(x);
        out[1] = __float2bfloat16_rn(y);
    }
}

__device__ __forceinline__ void q4_0_store_pair(float* out, float x, float y) {
    if ((reinterpret_cast<uintptr_t>(out) & 7) == 0) {
        asm volatile("st.volatile.global.v2.f32 [%0], {%1, %2};"
                     :: "l"(out), "f"(x), "f"(y) : "memory");
    } else {
        out[0] = x;
        out[1] = y;
    }
}

// Each warp covers 32 blocks. Four blocks occupy 18 words and each eight-lane group emits one block.
template <typename T>
__device__ __forceinline__ void q4_0_warp(const uint8_t* blocks, T* out, long long count,
                                          long long half_blocks) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned group = lane / 8, pair = lane % 8;
    const long long first = static_cast<long long>(blockIdx.x) * blockDim.x + (threadIdx.x - lane);
    #pragma unroll 1
    for (unsigned step = 0; step < 32; step += 4) {
        const long long tile = first + step;
        if (tile >= count) break;
        const unsigned n = count - tile >= 4 ? 4 : static_cast<unsigned>(count - tile);
        const uint32_t word = q4_0_word(blocks + tile * 18, lane, 18 * n);
        const uint16_t scale = q4_0_halfword(word, 9 * group);
        const uint16_t payload = q4_0_halfword(word, 9 * group + 1 + pair);
        if (group < n) {
            const long long block = tile + group;
            const long long dest = block + (block < half_blocks ? half_blocks : -half_blocks);
            T* dst = out + 32 * dest + 2 * pair;
            const float d = __half2float(__ushort_as_half(scale));
            const int a = payload & 0xff, b = payload >> 8;
            q4_0_store_pair(dst, ((a & 15) - 8) * d, ((b & 15) - 8) * d);
            q4_0_store_pair(dst + 16, ((a >> 4) - 8) * d, ((b >> 4) - 8) * d);
        }
    }
}

extern "C" __global__ void q4_0_dequant_bf16(
        const uint8_t* __restrict__ blocks, __nv_bfloat16* __restrict__ out,
        long long blocks_count) {
    q4_0_warp(blocks, out, blocks_count, 0);
}

extern "C" __global__ void q4_0_dequant_f32(
        const uint8_t* __restrict__ blocks, float* __restrict__ out, long long blocks_count) {
    q4_0_warp(blocks, out, blocks_count, 0);
}

extern "C" __global__ void q4_0_dequant_swap_halves_bf16(
        const uint8_t* __restrict__ blocks, __nv_bfloat16* __restrict__ out,
        long long rows, long long cols) {
    if (rows <= 0 || (rows & 1) != 0 || cols <= 0 || (cols & 31) != 0) { __trap(); return; }
    const long long count = rows * (cols >> 5);
    q4_0_warp(blocks, out, count, count / 2);
}
#endif

extern "C" __global__ void f16_to_bf16(
        const uint16_t* __restrict__ src, __nv_bfloat16* __restrict__ dst, long long n) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    dst[index] = __float2bfloat16_rn(__half2float(__ushort_as_half(src[index])));
}
