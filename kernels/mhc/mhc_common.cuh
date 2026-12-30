// mHC helpers shared by mhc.cu and mhc_mixes_rows.cu: the FP32 fn upcast, the block sum and the
// row-first and column-first coefficient finishes.
#pragma once
#include "../arch/gpu_compat.cuh"
#include <math.h>
#include <stdint.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#define FF_SM75_BF16_ALIAS
#include "../arch/sm75_f16.cuh"
#endif

#define MHC_THREADS 256

// Exact FP32 register upcast of one fn weight element.
__device__ __forceinline__ float mhc_fn_to_float(float v) { return v; }
__device__ __forceinline__ float mhc_fn_to_float(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

// Block-wide FP32 sum; every thread receives the result.
__device__ __forceinline__ float mhc_block_sum(float value, float* s_red) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarp = (int)blockDim.x >> 5;
  float v = value;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(FF_WARP_MASK, v, off);
  if (lane == 0) s_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float w = lane < nwarp ? s_red[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) w += __shfl_down_sync(FF_WARP_MASK, w, off);
    if (lane == 0) s_red[0] = w;
  }
  __syncthreads();
  const float total = s_red[0];
  __syncthreads();
  return total;
}

__device__ __forceinline__ void mhc_finish(
    float* s_mix, float* s_comb, const float* base, const float* scale,
    int mult, int iters, float eps, float* pre, float* post, float* comb,
    int row) {
  if (threadIdx.x == 0) {
    for (int j = 0; j < mult; ++j)
      pre[(size_t)row * mult + j] =
          1.0f / (1.0f + expf(-(s_mix[j] * scale[0] + base[j]))) + eps;
    for (int j = 0; j < mult; ++j)
      post[(size_t)row * mult + j] =
          2.0f * (1.0f / (1.0f + expf(-(s_mix[mult + j] * scale[1] + base[mult + j]))));
    for (int j = 0; j < mult; ++j)
      for (int k = 0; k < mult; ++k)
        s_comb[j * mult + k] = s_mix[2 * mult + j * mult + k] * scale[2] +
                               base[2 * mult + j * mult + k];

    for (int j = 0; j < mult; ++j) {
      float mx = -INFINITY;
      for (int k = 0; k < mult; ++k) mx = fmaxf(mx, s_comb[j * mult + k]);
      float rowsum = 0.0f;
      for (int k = 0; k < mult; ++k) {
        const float e = expf(s_comb[j * mult + k] - mx);
        s_comb[j * mult + k] = e;
        rowsum += e;
      }
      for (int k = 0; k < mult; ++k)
        s_comb[j * mult + k] = s_comb[j * mult + k] / rowsum + eps;
    }
    for (int k = 0; k < mult; ++k) {
      float colsum = 0.0f;
      for (int j = 0; j < mult; ++j) colsum += s_comb[j * mult + k];
      for (int j = 0; j < mult; ++j)
        s_comb[j * mult + k] = s_comb[j * mult + k] / (colsum + eps);
    }
    for (int it = 1; it < iters; ++it) {
      for (int j = 0; j < mult; ++j) {
        float rowsum = 0.0f;
        for (int k = 0; k < mult; ++k) rowsum += s_comb[j * mult + k];
        for (int k = 0; k < mult; ++k)
          s_comb[j * mult + k] = s_comb[j * mult + k] / (rowsum + eps);
      }
      for (int k = 0; k < mult; ++k) {
        float colsum = 0.0f;
        for (int j = 0; j < mult; ++j) colsum += s_comb[j * mult + k];
        for (int j = 0; j < mult; ++j)
          s_comb[j * mult + k] = s_comb[j * mult + k] / (colsum + eps);
      }
    }
    for (int j = 0; j < mult; ++j)
      for (int k = 0; k < mult; ++k)
        comb[(size_t)row * mult * mult + j * mult + k] = s_comb[j * mult + k];
  }
}

// Column-first finish: pre, post and comb rounded to 16-bit storage (held as F32); comb starts
// from row-wise softmax(h) + eps of h = mix*scale[2] + base, then `iters` rounds of column
// normalisation followed by row normalisation, each dividing by (sum + eps).
__device__ __forceinline__ void mhc_finish_column_first(
    float* s_mix, float* s_comb, const float* base, const float* scale,
    int mult, int iters, float eps, float* pre, float* post, float* comb,
    int row) {
  if (threadIdx.x == 0) {
    for (int j = 0; j < mult; ++j)
      pre[(size_t)row * mult + j] = __bfloat162float(__float2bfloat16_rn(
          1.0f / (1.0f + expf(-(s_mix[j] * scale[0] + base[j])))));
    for (int j = 0; j < mult; ++j)
      post[(size_t)row * mult + j] = __bfloat162float(__float2bfloat16_rn(
          2.0f * (1.0f / (1.0f + expf(-(s_mix[mult + j] * scale[1] + base[mult + j]))))));
    for (int j = 0; j < mult; ++j) {
      float mx = -INFINITY;
      for (int k = 0; k < mult; ++k) {
        const float h = s_mix[2 * mult + j * mult + k] * scale[2] + base[2 * mult + j * mult + k];
        s_comb[j * mult + k] = h;
        mx = fmaxf(mx, h);
      }
      float rowsum = 0.0f;
      for (int k = 0; k < mult; ++k) {
        const float e = expf(s_comb[j * mult + k] - mx);
        s_comb[j * mult + k] = e;
        rowsum += e;
      }
      for (int k = 0; k < mult; ++k)
        s_comb[j * mult + k] = s_comb[j * mult + k] / rowsum + eps;
    }
    for (int it = 0; it < iters; ++it) {
      for (int k = 0; k < mult; ++k) {
        float colsum = 0.0f;
        for (int j = 0; j < mult; ++j) colsum += s_comb[j * mult + k];
        for (int j = 0; j < mult; ++j)
          s_comb[j * mult + k] = s_comb[j * mult + k] / (colsum + eps);
      }
      for (int j = 0; j < mult; ++j) {
        float rowsum = 0.0f;
        for (int k = 0; k < mult; ++k) rowsum += s_comb[j * mult + k];
        for (int k = 0; k < mult; ++k)
          s_comb[j * mult + k] = s_comb[j * mult + k] / (rowsum + eps);
      }
    }
    for (int j = 0; j < mult; ++j)
      for (int k = 0; k < mult; ++k)
        comb[(size_t)row * mult * mult + j * mult + k] =
            __bfloat162float(__float2bfloat16_rn(s_comb[j * mult + k]));
  }
}
