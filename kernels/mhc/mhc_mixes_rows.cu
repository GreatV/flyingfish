// mhc_mixes_rows_column_first(stream, fn, base, scale, mult, hidden, iters, eps, norm_eps, pre,
//                             post, comb, rows):
//   mhc_mixes_column_first of mhc.cu over 4 rows per block, mult 4 (24 mixer rows). Each thread
//   reads every F32 fn element of its strided columns once for the 4 rows and holds 4 x 24
//   accumulators; every accumulator runs the same ascending fmaf chain, and every sum the same
//   mhc_block_sum, as mhc_mixes_column_first, so pre, post and comb are identical to it. fn is
//   read once per 4 rows. Grid ceil(rows / 4), block 256, no dynamic shared memory. __trap()
//   guards: grid beyond rows, mult other than 4, hidden or iters below 1, non-positive eps or
//   norm_eps, a block size other than 256.
#include "mhc_common.cuh"

extern "C" __global__ __launch_bounds__(MHC_THREADS) void mhc_mixes_rows_column_first(
    const __nv_bfloat16* __restrict__ stream, const float* __restrict__ fn,
    const float* __restrict__ base, const float* __restrict__ scale, int mult, int hidden,
    int iters, float eps, float norm_eps, float* __restrict__ pre, float* __restrict__ post,
    float* __restrict__ comb, int rows) {
  constexpr int ROWS = 4, MULT = 4, NMIX = (2 + MULT) * MULT;
  __shared__ float s_red[8];
  __shared__ float s_mix[ROWS * NMIX];
  __shared__ float s_comb[MULT * MULT];
  const int r0 = (int)blockIdx.x * ROWS;
  if (r0 >= rows || mult != MULT || hidden <= 0 || iters < 1 || !(eps > 0.0f) ||
      !(norm_eps > 0.0f) || blockDim.x != MHC_THREADS)
    __trap();
  const int tid = threadIdx.x;
  const int n = MULT * hidden;
  const int count = min(ROWS, rows - r0);
  float sumsq[ROWS];
  float acc[ROWS][NMIX];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    sumsq[r] = 0.0f;
#pragma unroll
    for (int c = 0; c < NMIX; ++c) acc[r][c] = 0.0f;
  }
  for (int d = tid; d < n; d += MHC_THREADS) {
    float x[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      x[r] = r < count ? __bfloat162float(stream[(size_t)(r0 + r) * n + d]) : 0.0f;
      sumsq[r] += x[r] * x[r];
    }
#pragma unroll
    for (int c = 0; c < NMIX; ++c) {
      const float w = mhc_fn_to_float(fn[(size_t)c * n + d]);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) acc[r][c] = fmaf(w, x[r], acc[r][c]);
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    if (r < count) {
      const float rsqrt = 1.0f / sqrtf(mhc_block_sum(sumsq[r], s_red) / (float)n + norm_eps);
#pragma unroll
      for (int c = 0; c < NMIX; ++c) {
        const float dot = mhc_block_sum(acc[r][c], s_red);
        if (tid == 0) s_mix[r * NMIX + c] = dot * rsqrt;
      }
    }
  }
  for (int r = 0; r < count; ++r)
    mhc_finish_column_first(s_mix + r * NMIX, s_comb, base, scale, MULT, iters, eps, pre, post,
                            comb, r0 + r);
}
