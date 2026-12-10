// Vision 2D RoPE: 18 frequencies per axis over the full 72-dim head, theta = 1e4.
// Model definition (vision rotary embedding, dim = head_dim // 2 = 36):
//       inv_freq[k] = 1 / theta**(k/18),  k = 0..17
//       rope[p] = concat(row_pos[p] * inv_freq, col_pos[p] * inv_freq)   -> [36]
// emb = cat((rope, rope), -1); q,k rotate in fp32 and round back to bf16. rotate_half pairs
// dim i with dim i+36, both carrying the same angle:
//
//       out[i]    = x[i]   *c[i] - x[i+36]*s[i]
//       out[i+36] = x[i+36]*c[i] + x[i]   *s[i]        i = 0..35
//
// with c[i] = cos(pos_axis(i) * inv_freq[i mod 18]) and pos_axis(i) = row for
// i < 18, col for i >= 18.
// Positions follow the merge-block packing order, not a row-major grid.
// Not in-place: q_out/k_out must not alias q/k.
//
// Launch: grid(ceil(rows*HQ / 256)), block 256. One thread per (row, head).
#if defined(__HIP__)
#include "../common/gpu_compat.cuh"
#else
#include <cuda_bf16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#include "../common/ff_sm75_f16.cuh"
__device__ __forceinline__ __nv_bfloat16 vision_rope_store_f16_checked(float v) {
    const __nv_bfloat16 rounded = ff_f16_from_f32<__nv_bfloat16>(v);
    if (!isfinite(v) || v > 65504.0f || v < -65504.0f) { __trap(); }
    return rounded;
}
#endif
#endif
#include <stdint.h>

// Q remains token-major; K/V become head-major. Tables hold BF16 [row, axis, pair, cos/sin].
// On sm_75, Q/K/V hold FP16 stored half while tables remain BF16; non-finite or |v| > 65504 traps.
extern "C" __global__ void vision_axial_rope_prepare_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* table, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    uint32_t rows, uint32_t heads, uint32_t dim) {
    if (!q || !k || !v || !table || !q_out || !k_out || !v_out || !rows || !heads ||
        !dim || dim % 4 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1) { __trap(); return; }
    const uint32_t quarter = dim / 4;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * heads * dim;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t row = i / (uint64_t(heads) * dim), head = i / dim % heads;
        const uint32_t channel = i % dim, axis = channel / (2 * quarter), part = channel % (2 * quarter);
        const uint64_t other = i - channel + axis * 2 * quarter + (part + quarter) % (2 * quarter);
        const uint64_t angle = row * dim + (axis * quarter + part % quarter) * 2;
        const float sign = part < quarter ? -1.0f : 1.0f;
        const uint64_t target = (head * rows + row) * dim + channel;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        const float cosine = __bfloat162float(table[angle]);
        const float sine = __bfloat162float(table[angle + 1]);
        const float q_rot = ff_f32_from_f16(q[i]) * cosine + (sign * ff_f32_from_f16(q[other])) * sine;
        const float k_rot = ff_f32_from_f16(k[i]) * cosine + (sign * ff_f32_from_f16(k[other])) * sine;
        q_out[i] = vision_rope_store_f16_checked(q_rot);
        k_out[target] = vision_rope_store_f16_checked(k_rot);
#else
        const __nv_bfloat16 cosine = table[angle], sine = table[angle + 1];
        q_out[i] = __hadd_rn(__hmul_rn(q[i], cosine),
            __hmul_rn(__float2bfloat16_rn(sign * __bfloat162float(q[other])), sine));
        k_out[target] = __hadd_rn(__hmul_rn(k[i], cosine),
            __hmul_rn(__float2bfloat16_rn(sign * __bfloat162float(k[other])), sine));
#endif
        v_out[target] = v[i];
    }
}

namespace vision_rope {

using bf16 = __nv_bfloat16;

constexpr int HQ     = 16;      // heads sharing one row's angles
constexpr int D      = 72;      // head_dim
constexpr int HALF   = D / 2;   // 36: rotate_half's split
constexpr int NFREQ  = 18;      // frequencies per axis
constexpr int MERGE  = 2;       // spatial_merge_size
constexpr float THETA = 1.0e4f;

static_assert(D == 2 * HALF, "rotate_half splits the head in half");
static_assert(HALF == 2 * NFREQ, "two axes of NFREQ frequencies fill half the head");

__device__ __forceinline__ float2 load_bf16x2(const bf16* p) {
  const __nv_bfloat162 t = *reinterpret_cast<const __nv_bfloat162*>(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
  return ff_f32x2(t);
#else
  return make_float2(__low2float(t), __high2float(t));
#endif
}
__device__ __forceinline__ void store_bf16x2(bf16* p, float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
  __nv_bfloat162 t;
  t.x = vision_rope_store_f16_checked(lo);
  t.y = vision_rope_store_f16_checked(hi);
  *reinterpret_cast<__nv_bfloat162*>(p) = t;
#else
  const __nv_bfloat162 t = __floats2bfloat162_rn(lo, hi);
  *reinterpret_cast<__nv_bfloat162*>(p) = t;
#endif
}

// Device-side geometry: a block's grid must describe exactly its rows.
template <bool Padded>
__device__ __forceinline__ void guard_blocks(const int* block_rows, const int* grid_h,
                                             const int* grid_w, int nblocks, const int* key_bases) {
  if (nblocks <= 0) __trap();
  if (block_rows[0] != 0) __trap();
  for (int b = 0; b < nblocks; ++b) {
    const int rows = block_rows[b + 1] - block_rows[b];
    if (rows <= 0) __trap();
    if (grid_h[b] % MERGE != 0 || grid_w[b] % MERGE != 0) __trap();
    if (grid_h[b] * grid_w[b] != rows) __trap();
    if constexpr (Padded) {
      constexpr int64_t key_tile = 64;
      const int64_t span = (int64_t)key_bases[b + 1] - key_bases[b];
      if (span != (((int64_t)rows + key_tile - 1) / key_tile) * key_tile) __trap();
    }
  }
}

template <bool Padded>
__device__ __forceinline__ void rope_body(const bf16* __restrict__ q, const bf16* __restrict__ k,
                                          bf16* __restrict__ q_out, bf16* __restrict__ k_out,
                                          const int* __restrict__ block_rows,
                                          const int* __restrict__ grid_h,
                                          const int* __restrict__ grid_w, int nblocks, int rows,
                                          const int* key_bases, int padded_rows) {
  __shared__ float s_inv[NFREQ];
  if (threadIdx.x < NFREQ)
    s_inv[threadIdx.x] = 1.0f / powf(THETA, (float)threadIdx.x / (float)NFREQ);
  __syncthreads();

  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= rows * HQ) return;
  const int row = tid / HQ;
  const int head = tid % HQ;

  int b = 0;
  while (b + 1 < nblocks && block_rows[b + 1] <= row) ++b;
  const int p = row - block_rows[b];
  size_t key_base = 0;
  if constexpr (Padded) {
    const int64_t key_row = (int64_t)key_bases[b] + p;
    if (p < 0 || key_row < 0 || key_row >= padded_rows || key_row >= key_bases[b + 1]) __trap();
    key_base = ((size_t)head * padded_rows + (size_t)key_row) * D;
  }
  const int nblk_w = grid_w[b] / MERGE;

  // Merge-block packing order: blocks row-major, then the m x m patch inside a block row-major.
  const int blk = p / (MERGE * MERGE);
  const int inb = p % (MERGE * MERGE);
  const int pos_row = (blk / nblk_w) * MERGE + inb / MERGE;
  const int pos_col = (blk % nblk_w) * MERGE + inb % MERGE;
  // Row position feeds dims [0, 18), column position dims [18, 36).
  const float axis_lo = (float)pos_row, axis_hi = (float)pos_col;

  float c[HALF], s[HALF];
#pragma unroll
  for (int i = 0; i < HALF; ++i) {
    const float pos = (i < NFREQ) ? axis_lo : axis_hi;
    const float ang = pos * s_inv[i % NFREQ];
    c[i] = cosf(ang);
    s[i] = sinf(ang);
  }

  const size_t base = ((size_t)head * (size_t)rows + (size_t)row) * D;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const bf16* src = pass ? k : q;
    bf16* dst = pass ? k_out : q_out;
    const size_t dst_base = Padded && pass ? key_base : base;
#pragma unroll
    for (int i = 0; i < HALF; i += 2) {
      const float2 xa = load_bf16x2(src + base + i);          // dims i, i+1
      const float2 xb = load_bf16x2(src + base + i + HALF);   // dims i+36, i+37
      // i and i+1 share an axis: the (17,53) pair lands in the i == 16 step.
      store_bf16x2(dst + dst_base + i, xa.x * c[i] - xb.x * s[i], xa.y * c[i + 1] - xb.y * s[i + 1]);
      store_bf16x2(dst + dst_base + i + HALF, xb.x * c[i] + xa.x * s[i], xb.y * c[i + 1] + xa.y * s[i + 1]);
    }
  }
}

}  // namespace vision_rope

extern "C" __global__ void __launch_bounds__(256) vision_rope_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    const int* __restrict__ block_rows, const int* __restrict__ grid_h,
    const int* __restrict__ grid_w, int nblocks, int rows) {
  using namespace vision_rope;
  if (rows <= 0) __trap();
  guard_blocks<false>(block_rows, grid_h, grid_w, nblocks, nullptr);
  rope_body<false>(q, k, q_out, k_out, block_rows, grid_h, grid_w, nblocks, rows, nullptr, rows);
}

extern "C" __global__ void __launch_bounds__(256) vision_rope_padded_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    const int* __restrict__ block_rows, const int* __restrict__ grid_h,
    const int* __restrict__ grid_w, int nblocks, int rows, const int* __restrict__ key_bases,
    int padded_rows) {
  using namespace vision_rope;
  if (rows <= 0 || nblocks <= 0 || padded_rows <= rows || key_bases[0] != 0 ||
      block_rows[nblocks] != rows || key_bases[nblocks] != padded_rows) __trap();
  guard_blocks<true>(block_rows, grid_h, grid_w, nblocks, key_bases);
  rope_body<true>(q, k, q_out, k_out, block_rows, grid_h, grid_w, nblocks, rows,
                  key_bases, padded_rows);
}
