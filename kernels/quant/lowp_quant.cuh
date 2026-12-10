#pragma once
#include "../common/gpu_compat.cuh"
#include <stdint.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(__HIP__)
#include <cuda_fp8.h>
#endif

// 128 threads, one channel each. Returns the max of the block.
__device__ __forceinline__ float lowp_max_128(float value) {
    value = fmaxf(value, __shfl_xor_sync(FF_WARP_MASK, value, 16));
    value = fmaxf(value, __shfl_xor_sync(FF_WARP_MASK, value, 8));
    value = fmaxf(value, __shfl_xor_sync(FF_WARP_MASK, value, 4));
    value = fmaxf(value, __shfl_xor_sync(FF_WARP_MASK, value, 2));
    value = fmaxf(value, __shfl_xor_sync(FF_WARP_MASK, value, 1));
    __shared__ float lowp_warp_max[5];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) lowp_warp_max[warp] = value;
    __syncthreads();
    if (warp == 0) {
        float reduced = lane < 4 ? lowp_warp_max[lane] : -INFINITY;
        reduced = fmaxf(reduced, __shfl_xor_sync(FF_WARP_MASK, reduced, 1));
        reduced = fmaxf(reduced, __shfl_xor_sync(FF_WARP_MASK, reduced, 2));
        if (lane == 0) lowp_warp_max[4] = reduced;
    }
    __syncthreads();
    return lowp_warp_max[4];
}

// tile holds tile_rows rows of 128 channels. q_bar is that tile's channel mean.
// Scale is the per-row max(abs(centered)) / 127.
__device__ __forceinline__ void lowp_quantize_centered_tile(const __nv_bfloat16* tile, int tile_rows,
                                                             int8_t* dst, float* scale, float* q_bar, int row0,
                                                             int heads, int head) {
    const int channel = threadIdx.x;
    float sum = 0.0f;
    for (int local = 0; local < tile_rows; ++local) {
        const float value = __bfloat162float(tile[local * 128 + channel]);
        if (!isfinite(value)) FF_TRAP();
        sum += value;
    }
    const float mean = sum / static_cast<float>(tile_rows);
    if (!isfinite(mean)) FF_TRAP();
    q_bar[channel] = mean;
    for (int local = 0; local < tile_rows; ++local) {
        const float centered = __bfloat162float(tile[local * 128 + channel]) - mean;
        const float maximum = lowp_max_128(fabsf(centered));
        const float stored = maximum / 127.0f;
        const int row = row0 + local;
        if (channel == 0) scale[static_cast<long long>(row) * heads + head] = stored;
        const float divisor = fmaxf(stored, 1.0e-12f);
        float q = rintf(centered / divisor);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        dst[(static_cast<long long>(row) * heads + head) * 128 + channel] = static_cast<int8_t>(q);
    }
}

// 128-wide row. 32 lanes hold elements lane+32*i. Scale is max(abs)/127.
__device__ __forceinline__ void lowp_store_i8_row(const __nv_bfloat16* row, int8_t* dst,
                                                   float* scale) {
    const int lane = threadIdx.x & 31;
    float values[4];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = __bfloat162float(row[lane + 32 * i]);
        if (!isfinite(values[i])) FF_TRAP();
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(FF_WARP_MASK, maximum, offset));
    const float stored = maximum / 127.0f;
    if (lane == 0) *scale = stored;
    const float divisor = fmaxf(stored, 1.0e-12f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float q = rintf(values[i] / divisor);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        dst[lane + 32 * i] = static_cast<int8_t>(q);
    }
}

// 128-wide row. Scale is max(abs)/448. Traps unless the architecture has e4m3 conversion.
__device__ __forceinline__ void lowp_store_e4m3_row(const __nv_bfloat16* row, uint8_t* dst,
                                                     float* scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(__HIP__)
    const int lane = threadIdx.x & 31;
    float values[4];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = __bfloat162float(row[lane + 32 * i]);
        if (!isfinite(values[i])) FF_TRAP();
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(FF_WARP_MASK, maximum, offset));
    const float stored = maximum * (1.0f / 448.0f);
    if (lane == 0) *scale = stored;
    const float divisor = fmaxf(stored, 1.0e-12f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[lane + 32 * i] = __nv_cvt_float_to_fp8(
            fminf(448.0f, fmaxf(-448.0f, values[i] / divisor)), __NV_SATFINITE, __NV_E4M3);
    }
#else
    (void)row;
    (void)dst;
    (void)scale;
    FF_TRAP();
#endif
}
