// Active-assignment count, exclusive scan, row permutation and weighted BF16 scatter.
// Active expert ids, slot generations, done bits and segment positions are checked before use.
#if !defined(__HIP__)
#include <cuda/atomic>
#endif
#include <type_traits>
#include "../quant/q38_contract.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 && !defined(__HIP__)
#include <mma.h>
#include "../arch/sm75_f16.cuh"
#define MOE_SM75 1
#else
#define MOE_SM75 0
#endif

using bf16 = __nv_bfloat16;

#if MOE_SM75
// Each warp computes a 16x16 output tile. Gate and up occupy adjacent row panels.
extern "C" __global__ void moe_shared_projection_fp16(
    const bf16* first, const bf16* second, const bf16* input, bf16* output,
    int rows, int columns, int inner) {
  using namespace nvcuda;
  if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
      rows <= 0 || columns <= 0 || inner <= 0 || gridDim.z != (second ? 2u : 1u)) {
    __trap(); return;
  }
  const bf16* weights = blockIdx.z ? second : first;
  __shared__ __align__(32) __half x[32][16], w[32][16];
  __shared__ __align__(32) float sums[32][32];
  const int tid = threadIdx.x, warp = tid / 32;
  const size_t row0 = (size_t)blockIdx.y * 32, col0 = (size_t)blockIdx.x * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  for (size_t k0 = 0; k0 < (size_t)inner; k0 += 16) {
    for (int i = tid; i < 32 * 16; i += 128) {
      const int r = i / 16, k = i % 16;
      const size_t col = k0 + k;
      x[r][k] = row0 + r < (size_t)rows && col < (size_t)inner
          ? __ushort_as_half(__bfloat16_as_ushort(input[(row0 + r) * inner + col]))
          : __float2half_rn(0.0f);
      const float value = col0 + r < (size_t)columns && col < (size_t)inner
          ? __bfloat162float(weights[(col0 + r) * inner + col]) : 0.0f;
      w[r][k] = ff_f16_from_f32<__half>(value);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
    wmma::load_matrix_sync(a, &x[16 * (warp / 2)][0], 16);
    wmma::load_matrix_sync(b, &w[16 * (warp % 2)][0], 16);
    wmma::mma_sync(acc, a, b, acc);
    __syncthreads();
  }
  wmma::store_matrix_sync(&sums[16 * (warp / 2)][16 * (warp % 2)], acc, 32, wmma::mem_row_major);
  __syncthreads();
  for (int i = tid; i < 32 * 32; i += 128) {
    const size_t r = row0 + i / 32, c = col0 + i % 32;
    if (r < (size_t)rows && c < (size_t)columns)
      output[(r * gridDim.z + blockIdx.z) * columns + c] = ff_f16_from_f32<bf16>(sums[i / 32][i % 32]);
  }
}
#endif

// Sixteen K-strided FMA accumulators and the CPU expert's pairwise tree.
template <bool FP8, class Out>
__device__ __forceinline__ void moe_lane16(
    const unsigned long long* __restrict__ matrices, int problems,
    int first, int columns, int inner, unsigned long long scale_offset) {
  if (blockDim.x != 256 || first < 0 || first >= problems ||
      columns < 1 || inner < 1) __trap();
  const int problem = first + blockIdx.z;
  if (problem >= problems) __trap();
  const int row = blockIdx.y;
  if (row >= matrices[3 * problems + problem]) return;
  const int column = blockIdx.x * 16 + threadIdx.x / 16;
  if (column >= columns) return;
  const int lane = threadIdx.x % 16;
  const bf16* __restrict__ weight =
      reinterpret_cast<const bf16*>(matrices[problem]) + (size_t)column * inner;
  const bf16* __restrict__ x =
      reinterpret_cast<const bf16*>(matrices[problems + problem]) + (size_t)row * inner;
  Out* __restrict__ y =
      reinterpret_cast<Out*>(matrices[2 * problems + problem]) + (size_t)row * columns;
  float sum = 0.0f;
  for (int k = lane; k < inner; k += 16) {
    if constexpr (FP8) {
      const unsigned char* codes = reinterpret_cast<const unsigned char*>(matrices[problem]);
      const bf16* scales = reinterpret_cast<const bf16*>(codes + scale_offset);
#if MOE_SM75
      const __half value = ff_f16_from_f32<__half>(
          e4m3_decode(codes[(size_t)column * inner + k]) * __bfloat162float(scales[column]));
      sum = __fmaf_rn(ff_f32_from_f16(x[k]), __half2float(value), sum);
#else
      const bf16 value = __float2bfloat16_rn(
          e4m3_decode(codes[(size_t)column * inner + k]) * __bfloat162float(scales[column]));
      sum = __fmaf_rn(__bfloat162float(x[k]), __bfloat162float(value), sum);
#endif
    } else {
      sum = __fmaf_rn(__bfloat162float(x[k]), __bfloat162float(weight[k]), sum);
    }
  }
  const auto mask = (FF_WARP_MASK & 0xffffu) << (threadIdx.x & 16);
  for (int step = 1; step < 16; step *= 2)
    sum = __fadd_rn(sum, __shfl_down_sync(mask, sum, step, 16));
  if (lane == 0) {
    if constexpr (std::is_same_v<Out, float>) {
      y[column] = sum;
#if MOE_SM75
    } else if constexpr (FP8) {
      y[column] = ff_f16_from_f32<Out>(sum);
#endif
    } else {
      y[column] = __float2bfloat16_rn(sum);
    }
  }
}

extern "C" __global__ void moe_gemm_lane16(
    const unsigned long long* __restrict__ matrices, int problems,
    int first, int columns, int inner) {
  moe_lane16<false, bf16>(matrices, problems, first, columns, inner, 0);
}

extern "C" __global__ void moe_gemm_lane16_w8a16(
    const unsigned long long* __restrict__ matrices, int problems,
    int first, int columns, int inner, unsigned long long scale_offset) {
  moe_lane16<true, bf16>(matrices, problems, first, columns, inner, scale_offset);
}

extern "C" __global__ void moe_gemm_lane16_f32(
    const unsigned long long* matrices, int problems,
    int first, int columns, int inner) {
  moe_lane16<false, float>(matrices, problems, first, columns, inner, 0);
}

template <class T>
__device__ __forceinline__ T moe_lane16_ldg(const T* p) {
#if defined(__HIP__)
  return *p;
#else
  return __ldg(p);
#endif
}

// Reuses each weight word across N live rows with identical K-strided FMA and tree order.
template <bool FP8, int N, int UNROLL, class Out>
__device__ __forceinline__ void moe_lane16_rows_exact(
    const void* __restrict__ weights,
    const bf16* __restrict__ scales,
    const bf16* __restrict__ x,
    Out* __restrict__ y,
    int columns, int inner, int column, int lane) {
  float sum[N];
#pragma unroll
  for (int j = 0; j < N; ++j) sum[j] = 0.0f;
  const bf16* __restrict__ xr[N];
#pragma unroll
  for (int j = 0; j < N; ++j) xr[j] = x + (size_t)j * inner;
  const bf16* __restrict__ bf_w =
      FP8 ? nullptr : reinterpret_cast<const bf16*>(weights);
  const unsigned char* __restrict__ codes =
      FP8 ? reinterpret_cast<const unsigned char*>(weights) : nullptr;
  const float scale = FP8 ? __bfloat162float(moe_lane16_ldg(&scales[column])) : 0.0f;
#pragma unroll UNROLL
  for (int k = lane; k < inner; k += 16) {
    float w;
    if constexpr (FP8) {
#if MOE_SM75
      const __half value =
          ff_f16_from_f32<__half>(e4m3_decode(moe_lane16_ldg(&codes[k])) * scale);
      w = __half2float(value);
#else
      const bf16 value =
          __float2bfloat16_rn(e4m3_decode(moe_lane16_ldg(&codes[k])) * scale);
      w = __bfloat162float(value);
#endif
    } else {
      w = __bfloat162float(moe_lane16_ldg(&bf_w[k]));
    }
    bf16 xb[N];
#pragma unroll
    for (int j = 0; j < N; ++j) xb[j] = moe_lane16_ldg(&xr[j][k]);
#pragma unroll
    for (int j = 0; j < N; ++j) {
#if MOE_SM75
      if constexpr (FP8) {
        sum[j] = __fmaf_rn(ff_f32_from_f16(xb[j]), w, sum[j]);
        continue;
      }
#endif
      sum[j] = __fmaf_rn(__bfloat162float(xb[j]), w, sum[j]);
    }
  }
  const auto mask = (FF_WARP_MASK & 0xffffu) << (threadIdx.x & 16);
#pragma unroll
  for (int j = 0; j < N; ++j) {
#pragma unroll
    for (int step = 1; step < 16; step *= 2)
      sum[j] = __fadd_rn(sum[j], __shfl_down_sync(mask, sum[j], step, 16));
    if (lane == 0) {
      if constexpr (std::is_same_v<Out, float>) y[(size_t)j * columns] = sum[j];
#if MOE_SM75
      else if constexpr (FP8) y[(size_t)j * columns] = ff_f16_from_f32<Out>(sum[j]);
#endif
      else y[(size_t)j * columns] = __float2bfloat16_rn(sum[j]);
    }
  }
}

// Dispatches CTA-uniform live row count outside the K loop to keep loads pipelined and unpredicated.
template <bool FP8, int R, class Out>
__device__ __forceinline__ void moe_lane16_rows(
    const unsigned long long* __restrict__ table, int problems,
    int first, int columns, int inner, unsigned long long scale_offset) {
  const int problem = first + blockIdx.z;
  if (blockDim.x != 256 || first < 0 || problem >= problems || columns < 1 || inner < 1) __trap();
  const int row = R * blockIdx.y;
  const int rem = int(table[3 * problems + problem]) - row;
  const int live = rem < R ? rem : R;
  const int column = blockIdx.x * 16 + threadIdx.x / 16;
  if (live <= 0 || column >= columns) return;
  const int lane = threadIdx.x % 16;
  const void* __restrict__ weights = FP8
      ? static_cast<const void*>(
            reinterpret_cast<const unsigned char*>(table[problem]) + (size_t)column * inner)
      : static_cast<const void*>(
            reinterpret_cast<const bf16*>(table[problem]) + (size_t)column * inner);
  const bf16* __restrict__ scales = FP8
      ? reinterpret_cast<const bf16*>(
            reinterpret_cast<const unsigned char*>(table[problem]) + scale_offset)
      : nullptr;
  const bf16* __restrict__ x =
      reinterpret_cast<const bf16*>(table[problems + problem]) + (size_t)row * inner;
  Out* __restrict__ y =
      reinterpret_cast<Out*>(table[2 * problems + problem]) + (size_t)row * columns + column;
  switch (live) {
    case 1:
      moe_lane16_rows_exact<FP8, 1, 4, Out>(weights, scales, x, y, columns, inner, column, lane);
      return;
    case 2:
      moe_lane16_rows_exact<FP8, 2, 4, Out>(weights, scales, x, y, columns, inner, column, lane);
      return;
    case 3:
      moe_lane16_rows_exact<FP8, 3, 2, Out>(weights, scales, x, y, columns, inner, column, lane);
      return;
    case 4:
      moe_lane16_rows_exact<FP8, 4, 2, Out>(weights, scales, x, y, columns, inner, column, lane);
      return;
    default: break;
  }
  if constexpr (R == 8) {
    switch (live) {
      case 5:
        moe_lane16_rows_exact<FP8, 5, 2, Out>(weights, scales, x, y, columns, inner, column, lane);
        return;
      case 6:
        moe_lane16_rows_exact<FP8, 6, 2, Out>(weights, scales, x, y, columns, inner, column, lane);
        return;
      case 7:
        moe_lane16_rows_exact<FP8, 7, 2, Out>(weights, scales, x, y, columns, inner, column, lane);
        return;
      case 8:
        moe_lane16_rows_exact<FP8, 8, 2, Out>(weights, scales, x, y, columns, inner, column, lane);
        return;
      default: return;
    }
  }
}

extern "C" __global__ void moe_lane16_bf16_rows4(
    const unsigned long long* __restrict__ table, int problems,
    int first, int columns, int inner) {
  moe_lane16_rows<false, 4, bf16>(table, problems, first, columns, inner, 0);
}

extern "C" __global__ void moe_lane16_f32_rows4(
    const unsigned long long* __restrict__ table, int problems,
    int first, int columns, int inner) {
  moe_lane16_rows<false, 4, float>(table, problems, first, columns, inner, 0);
}

extern "C" __global__ void moe_lane16_bf16_rows8(
    const unsigned long long* __restrict__ table, int problems,
    int first, int columns, int inner) {
  moe_lane16_rows<false, 8, bf16>(table, problems, first, columns, inner, 0);
}

extern "C" __global__ void moe_lane16_f32_rows8(
    const unsigned long long* __restrict__ table, int problems,
    int first, int columns, int inner) {
  moe_lane16_rows<false, 8, float>(table, problems, first, columns, inner, 0);
}

extern "C" __global__ void moe_lane16_w8a16_rows4(
    const unsigned long long* __restrict__ table, int problems,
    int first, int columns, int inner, unsigned long long scale_offset) {
  moe_lane16_rows<true, 4, bf16>(table, problems, first, columns, inner, scale_offset);
}

extern "C" __global__ void moe_lane16_w8a16_rows8(
    const unsigned long long* __restrict__ table, int problems,
    int first, int columns, int inner, unsigned long long scale_offset) {
  moe_lane16_rows<true, 8, bf16>(table, problems, first, columns, inner, scale_offset);
}

__device__ __forceinline__ float decode_e4m3_byte(unsigned code) {
  const unsigned sign = (code & 0x80u) << 24;
  const unsigned mag = code & 0x7fu;
  unsigned bits = (mag << 20) + 0x3c000000u;
  if (mag < 8u) bits = __float_as_uint(__uint_as_float(bits + 0x00800000u) - 0.015625f);
  if (mag == 0x7fu) bits = 0x7fc00000u;
  return __uint_as_float(sign | bits);
}

__device__ __forceinline__ unsigned decode_e4m3x2(unsigned short pair, float scale) {
#if MOE_SM75
  return ff_f16x2_bits(decode_e4m3_byte(pair & 0xffu) * scale,
                       decode_e4m3_byte(pair >> 8) * scale);
#else
  const unsigned short lo = __bfloat16_as_ushort(
      __float2bfloat16_rn(decode_e4m3_byte(pair & 0xFFu) * scale));
  const unsigned short hi = __bfloat16_as_ushort(
      __float2bfloat16_rn(decode_e4m3_byte(pair >> 8) * scale));
  return (unsigned)lo | ((unsigned)hi << 16);
#endif
}

#if MOE_SM75
__device__ __forceinline__ void moe_mma_k8(float* d, unsigned lo, unsigned hi, unsigned x) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(lo), "r"(hi), "r"(x));
}
#endif

#if defined(__HIP__)
using MoeBf16 = short __attribute__((ext_vector_type(16)));
using MoeAcc = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint2 fp8_decode4_to_bf16x2(unsigned w, float s, float boost) {
  auto dec = [&](unsigned byte_val) __attribute__((always_inline)) -> unsigned {
    return __bfloat16_as_ushort(__float2bfloat16(
        __bfloat162float(__float2bfloat16_rn(e4m3_decode(byte_val) * s)) * boost));
  };
  return make_uint2(
      dec(w & 0xffu) | (dec((w >> 8) & 0xffu) << 16),
      dec((w >> 16) & 0xffu) | (dec(w >> 24) << 16));
}

// Eight wave32 groups (4x2 along N=128 x M=64) own 2x2 16x16 WMMA tiles each,
// double-buffered in bank-padded BK=64 / PAD=8 LDS with vectorized 16B loads.
template <bool FP8, typename Out = bf16>
__device__ __forceinline__ void moe_gemm_hip(
    const unsigned long long* __restrict__ matrices, int problems,
    int tensor_problems, int columns, int inner, unsigned long long scale_offset) {
  if (blockDim.x != 256 || tensor_problems < 1 || tensor_problems > problems ||
      columns < 1 || inner < 1 || (FP8 && (inner & 63) != 0) ||
      blockIdx.z >= tensor_problems)
    __trap();
  const int problem = blockIdx.z;
  const int rows = matrices[3 * problems + problem];
  const int n0 = blockIdx.x * 128, m0 = blockIdx.y * 64;
  if (m0 >= rows) return;
  const unsigned char* codes =
      FP8 ? reinterpret_cast<const unsigned char*>(matrices[problem]) : nullptr;
  const bf16* scales =
      FP8 ? reinterpret_cast<const bf16*>(codes + scale_offset) : nullptr;
  const bf16* weights =
      FP8 ? nullptr : reinterpret_cast<const bf16*>(matrices[problem]);
  const bf16* x = reinterpret_cast<const bf16*>(matrices[problems + problem]);
  Out* y = reinterpret_cast<Out*>(matrices[2 * problems + problem]);

  constexpr int BK = 64;
  constexpr int PAD = 8;
  constexpr int STRIDE = BK + PAD;
  constexpr int C8 = BK / 8;
  constexpr int C16 = BK / 16;
  __shared__ __align__(16) unsigned short ws[2][128 * STRIDE];
  __shared__ __align__(16) unsigned short xs[2][64 * STRIDE];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave >> 1, wn = wave & 1;
  const int w_tile_base = wm * 32 + (lane & 15);
  const int x_tile_base = wn * 32 + (lane & 15);
  MoeAcc acc00 = {}, acc01 = {}, acc10 = {}, acc11 = {};

  auto load_frag = [&](const unsigned short* base, int row, int c8_lo, int c8_hi)
      __attribute__((always_inline)) {
    const uint4 lo = *reinterpret_cast<const uint4*>(base + row * STRIDE + c8_lo * 8);
    const uint4 hi = *reinterpret_cast<const uint4*>(base + row * STRIDE + c8_hi * 8);
    MoeBf16 f;
    __builtin_memcpy(&f, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &hi, 16);
    return f;
  };
  auto compute_slice = [&](const unsigned short* w_cur, const unsigned short* x_cur)
      __attribute__((always_inline)) {
#pragma unroll
    for (int kh = 0; kh < 4; ++kh) {
      const int c8_lo = 2 * kh;
      const int c8_hi = 2 * kh + 1;
      const MoeBf16 b0 = load_frag(x_cur, x_tile_base, c8_lo, c8_hi);
      const MoeBf16 b1 = load_frag(x_cur, x_tile_base + 16, c8_lo, c8_hi);
      const MoeBf16 a0 = load_frag(w_cur, w_tile_base, c8_lo, c8_hi);
      const MoeBf16 a1 = load_frag(w_cur, w_tile_base + 16, c8_lo, c8_hi);
      acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc00);
      acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc01);
      acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc10);
      acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc11);
    }
  };

  const bool vec_ok = (inner & (BK - 1)) == 0 &&
      aligned16(FP8 ? static_cast<const void*>(codes)
                    : static_cast<const void*>(weights)) &&
      aligned16(x);
  const int n_tiles = (inner + BK - 1) / BK;

  if (vec_ok) {
    const int x_c8 = tid & 7, x_r0 = tid >> 3;
    const bool full_w = (n0 + 128 <= columns);
    const bool full_x = (m0 + 64 <= rows);
    const bool full_tile = full_w && full_x;
    const auto* x_u16 = reinterpret_cast<const unsigned short*>(x);
    const uint4* xp0 = (full_x || (m0 + x_r0 < rows))
        ? reinterpret_cast<const uint4*>(x_u16 + (size_t)(m0 + x_r0) * inner + x_c8 * 8)
        : nullptr;
    const uint4* xp1 = (full_x || (m0 + 32 + x_r0 < rows))
        ? reinterpret_cast<const uint4*>(x_u16 + (size_t)(m0 + 32 + x_r0) * inner + x_c8 * 8)
        : nullptr;
    auto store_x_lds = [&](int buf, uint4 v0, uint4 v1) __attribute__((always_inline)) {
      *reinterpret_cast<uint4*>(xs[buf] + x_r0 * STRIDE + x_c8 * 8) = v0;
      *reinterpret_cast<uint4*>(xs[buf] + (32 + x_r0) * STRIDE + x_c8 * 8) = v1;
    };

    if constexpr (FP8) {
      const int w_c16 = tid & 3, w_r0 = tid >> 2;
      const int wn0 = n0 + w_r0, wn1 = n0 + 64 + w_r0;
      const bool ok0 = full_w || wn0 < columns;
      const bool ok1 = full_w || wn1 < columns;
      const uint4* wp0 = ok0
          ? reinterpret_cast<const uint4*>(codes + (size_t)wn0 * inner + w_c16 * 16)
          : nullptr;
      const uint4* wp1 = ok1
          ? reinterpret_cast<const uint4*>(codes + (size_t)wn1 * inner + w_c16 * 16)
          : nullptr;
      const float ws0 = ok0 ? __bfloat162float(scales[wn0]) : 0.0f;
      const float ws1 = ok1 ? __bfloat162float(scales[wn1]) : 0.0f;
      const float wb0 = ws0 < 0x1p-64f ? 0x1p64f : 1.0f;
      const float wb1 = ws1 < 0x1p-64f ? 0x1p64f : 1.0f;
      auto store_fp8_row = [&](int buf, int r, uint4 raw, float s, float boost)
          __attribute__((always_inline)) {
        const uint2 p0 = fp8_decode4_to_bf16x2(raw.x, s, boost);
        const uint2 p1 = fp8_decode4_to_bf16x2(raw.y, s, boost);
        const uint2 p2 = fp8_decode4_to_bf16x2(raw.z, s, boost);
        const uint2 p3 = fp8_decode4_to_bf16x2(raw.w, s, boost);
        unsigned short* dst = ws[buf] + r * STRIDE + w_c16 * 16;
        *reinterpret_cast<uint4*>(dst) = make_uint4(p0.x, p0.y, p1.x, p1.y);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(p2.x, p2.y, p3.x, p3.y);
      };
      auto store_w_lds = [&](int buf, uint4 v0, uint4 v1) __attribute__((always_inline)) {
        store_fp8_row(buf, w_r0, v0, ws0, wb0);
        store_fp8_row(buf, 64 + w_r0, v1, ws1, wb1);
      };

      if (full_tile) {
        store_w_lds(0, wp0[0], wp1[0]);
        store_x_lds(0, xp0[0], xp1[0]);
        __syncthreads();
#pragma clang loop unroll(disable)
        for (int kt = 0; kt + 1 < n_tiles; ++kt) {
          const int cur = kt & 1, nxt = cur ^ 1;
          const int w_koff = (kt + 1) * C16, x_koff = (kt + 1) * C8;
          const uint4 w0 = wp0[w_koff], w1 = wp1[w_koff];
          const uint4 x0 = xp0[x_koff], x1 = xp1[x_koff];
          compute_slice(ws[cur], xs[cur]);
          store_w_lds(nxt, w0, w1);
          store_x_lds(nxt, x0, x1);
          __syncthreads();
        }
        compute_slice(ws[(n_tiles - 1) & 1], xs[(n_tiles - 1) & 1]);
      } else {
        auto opt_load = [](const uint4* p, int koff) __attribute__((always_inline)) {
          return p ? p[koff] : make_uint4(0, 0, 0, 0);
        };
        store_w_lds(0, opt_load(wp0, 0), opt_load(wp1, 0));
        store_x_lds(0, opt_load(xp0, 0), opt_load(xp1, 0));
        __syncthreads();
#pragma clang loop unroll(disable)
        for (int kt = 0; kt + 1 < n_tiles; ++kt) {
          const int cur = kt & 1, nxt = cur ^ 1;
          const int w_koff = (kt + 1) * C16, x_koff = (kt + 1) * C8;
          const uint4 w0 = opt_load(wp0, w_koff), w1 = opt_load(wp1, w_koff);
          const uint4 x0 = opt_load(xp0, x_koff), x1 = opt_load(xp1, x_koff);
          compute_slice(ws[cur], xs[cur]);
          store_w_lds(nxt, w0, w1);
          store_x_lds(nxt, x0, x1);
          __syncthreads();
        }
        compute_slice(ws[(n_tiles - 1) & 1], xs[(n_tiles - 1) & 1]);
      }
    } else {
      const int w_c8 = tid & 7, w_r0 = tid >> 3;
      const auto* w_u16 = reinterpret_cast<const unsigned short*>(weights);
      const uint4* wp0 = (full_w || (n0 + w_r0 < columns))
          ? reinterpret_cast<const uint4*>(w_u16 + (size_t)(n0 + w_r0) * inner + w_c8 * 8)
          : nullptr;
      const uint4* wp1 = (full_w || (n0 + 32 + w_r0 < columns))
          ? reinterpret_cast<const uint4*>(w_u16 + (size_t)(n0 + 32 + w_r0) * inner + w_c8 * 8)
          : nullptr;
      const uint4* wp2 = (full_w || (n0 + 64 + w_r0 < columns))
          ? reinterpret_cast<const uint4*>(w_u16 + (size_t)(n0 + 64 + w_r0) * inner + w_c8 * 8)
          : nullptr;
      const uint4* wp3 = (full_w || (n0 + 96 + w_r0 < columns))
          ? reinterpret_cast<const uint4*>(w_u16 + (size_t)(n0 + 96 + w_r0) * inner + w_c8 * 8)
          : nullptr;
      auto store_w_lds = [&](int buf, uint4 v0, uint4 v1, uint4 v2, uint4 v3)
          __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(ws[buf] + w_r0 * STRIDE + w_c8 * 8) = v0;
        *reinterpret_cast<uint4*>(ws[buf] + (32 + w_r0) * STRIDE + w_c8 * 8) = v1;
        *reinterpret_cast<uint4*>(ws[buf] + (64 + w_r0) * STRIDE + w_c8 * 8) = v2;
        *reinterpret_cast<uint4*>(ws[buf] + (96 + w_r0) * STRIDE + w_c8 * 8) = v3;
      };

      if (full_tile) {
        store_w_lds(0, wp0[0], wp1[0], wp2[0], wp3[0]);
        store_x_lds(0, xp0[0], xp1[0]);
        __syncthreads();
#pragma clang loop unroll(disable)
        for (int kt = 0; kt + 1 < n_tiles; ++kt) {
          const int cur = kt & 1, nxt = cur ^ 1;
          const int koff = (kt + 1) * C8;
          const uint4 w0 = wp0[koff], w1 = wp1[koff], w2 = wp2[koff], w3 = wp3[koff];
          const uint4 x0 = xp0[koff], x1 = xp1[koff];
          compute_slice(ws[cur], xs[cur]);
          store_w_lds(nxt, w0, w1, w2, w3);
          store_x_lds(nxt, x0, x1);
          __syncthreads();
        }
        compute_slice(ws[(n_tiles - 1) & 1], xs[(n_tiles - 1) & 1]);
      } else {
        auto opt_load = [](const uint4* p, int koff) __attribute__((always_inline)) {
          return p ? p[koff] : make_uint4(0, 0, 0, 0);
        };
        store_w_lds(0, opt_load(wp0, 0), opt_load(wp1, 0), opt_load(wp2, 0), opt_load(wp3, 0));
        store_x_lds(0, opt_load(xp0, 0), opt_load(xp1, 0));
        __syncthreads();
#pragma clang loop unroll(disable)
        for (int kt = 0; kt + 1 < n_tiles; ++kt) {
          const int cur = kt & 1, nxt = cur ^ 1;
          const int koff = (kt + 1) * C8;
          const uint4 w0 = opt_load(wp0, koff), w1 = opt_load(wp1, koff);
          const uint4 w2 = opt_load(wp2, koff), w3 = opt_load(wp3, koff);
          const uint4 x0 = opt_load(xp0, koff), x1 = opt_load(xp1, koff);
          compute_slice(ws[cur], xs[cur]);
          store_w_lds(nxt, w0, w1, w2, w3);
          store_x_lds(nxt, x0, x1);
          __syncthreads();
        }
        compute_slice(ws[(n_tiles - 1) & 1], xs[(n_tiles - 1) & 1]);
      }
    }
  } else {
#pragma clang loop unroll(disable)
    for (int kt = 0; kt < n_tiles; ++kt) {
      const int k0 = kt * BK;
      for (int cell = tid; cell < 128 * BK; cell += 256) {
        const int r = cell / BK, c = cell - r * BK;
        const int n = n0 + r, k = k0 + c;
        unsigned short val = 0;
        if (n < columns && k < inner) {
          if constexpr (FP8) {
            val = __bfloat16_as_ushort(
                fp8_channel_tile_weight(codes[(size_t)n * inner + k], scales[n]));
          } else {
            val = __bfloat16_as_ushort(weights[(size_t)n * inner + k]);
          }
        }
        ws[0][r * STRIDE + c] = val;
      }
      for (int cell = tid; cell < 64 * BK; cell += 256) {
        const int r = cell / BK, c = cell - r * BK;
        const int m = m0 + r, k = k0 + c;
        xs[0][r * STRIDE + c] = (m < rows && k < inner)
            ? __bfloat16_as_ushort(x[(size_t)m * inner + k])
            : static_cast<unsigned short>(0);
      }
      __syncthreads();
      compute_slice(ws[0], xs[0]);
      if (kt + 1 < n_tiles) __syncthreads();
    }
  }

  auto store_acc = [&](int im, int it, const MoeAcc& acc) __attribute__((always_inline)) {
    const int m = m0 + wn * 32 + it * 16 + (lane & 15);
    if (m < rows) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int n = n0 + wm * 32 + im * 16 + 2 * j + (lane >> 4);
        if (n < columns) {
          if constexpr (FP8) {
            const float unscale = fp8_channel_tile_unscale(scales[n]);
            y[(size_t)m * columns + n] = __float2bfloat16(acc[j] * unscale);
          } else if constexpr (sizeof(Out) == 4) {
            y[(size_t)m * columns + n] = acc[j];
          } else {
            y[(size_t)m * columns + n] = __float2bfloat16(acc[j]);
          }
        }
      }
    }
  };
  store_acc(0, 0, acc00);
  store_acc(0, 1, acc01);
  store_acc(1, 0, acc10);
  store_acc(1, 1, acc11);
}

extern "C" __global__ void __launch_bounds__(256) moe_gemm_w8a16(
    const unsigned long long* __restrict__ matrices, int problems,
    int tensor_problems, int columns, int inner, unsigned long long scale_offset) {
  moe_gemm_hip<true>(matrices, problems, tensor_problems, columns, inner, scale_offset);
}

extern "C" __global__ void __launch_bounds__(256) moe_gemm_bf16(
    const unsigned long long* __restrict__ matrices, int problems,
    int tensor_problems, int columns, int inner) {
  moe_gemm_hip<false, bf16>(matrices, problems, tensor_problems, columns, inner, 0);
}

extern "C" __global__ void __launch_bounds__(256) moe_gemm_bf16_f32(
    const unsigned long long* __restrict__ matrices, int problems,
    int tensor_problems, int columns, int inner) {
  moe_gemm_hip<false, float>(matrices, problems, tensor_problems, columns, inner, 0);
}
#else
// A 128x64, B 64x64; eight warps own 16x64 outputs, 2-stage cp.async with k16 MMA steps.
extern "C" __global__ void __launch_bounds__(256, 2) moe_gemm_w8a16(
    const unsigned long long* __restrict__ matrices, int problems,
    int tensor_problems, int columns, int inner, unsigned long long scale_offset) {
  if (blockDim.x != 256 || tensor_problems < 1 || tensor_problems > problems ||
      columns < 1 || inner < 1 || (inner & 63) != 0 || blockIdx.z >= tensor_problems)
    __trap();
  constexpr int CK = 64, LDS = 72, CODE_LDS = 80;
  const int problem = blockIdx.z;
  const int acts = matrices[3 * problems + problem];
  const int m0 = blockIdx.x * 128, n0 = blockIdx.y * 64;
  if (n0 >= acts) return;
  const int tile_acts = acts - n0 < 64 ? acts - n0 : 64;
  const unsigned char* codes = reinterpret_cast<const unsigned char*>(matrices[problem]);
  const bf16* scales = reinterpret_cast<const bf16*>(codes + scale_offset);
  const bf16* input = reinterpret_cast<const bf16*>(matrices[problems + problem]);
  bf16* output = reinterpret_cast<bf16*>(matrices[2 * problems + problem]);
  __shared__ __align__(16) unsigned char weight_codes[2][128][CODE_LDS];
  __shared__ __align__(16) bf16 input_tile[2][64][LDS];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp * 16;
  const int r0 = wm + (lane >> 2), r1 = r0 + 8, c_pair = (lane & 3) * 2;
  const float scale0 = m0 + r0 < columns ? __bfloat162float(scales[m0 + r0]) : 0.0f;
  const float scale1 = m0 + r1 < columns ? __bfloat162float(scales[m0 + r1]) : 0.0f;
  const int in_row0 = tid >> 3, in_row1 = in_row0 + 32, in_col = (tid & 7) * 8;
  const bool in_live0 = in_row0 < tile_acts, in_live1 = in_row1 < tile_acts;
  const bf16* in_src0 = in_live0 ? input + (size_t)(n0 + in_row0) * inner + in_col : input;
  const bf16* in_src1 = in_live1 ? input + (size_t)(n0 + in_row1) * inner + in_col : input;
  const int in_bytes0 = in_live0 ? 16 : 0, in_bytes1 = in_live1 ? 16 : 0;
  const int w_row0 = tid >> 2, w_row1 = w_row0 + 64, w_col = (tid & 3) * 16;
  const bool w_live0 = m0 + w_row0 < columns, w_live1 = m0 + w_row1 < columns;
  const unsigned char* w_src0 = w_live0 ? codes + (size_t)(m0 + w_row0) * inner + w_col : codes;
  const unsigned char* w_src1 = w_live1 ? codes + (size_t)(m0 + w_row1) * inner + w_col : codes;
  const int w_bytes0 = w_live0 ? 16 : 0, w_bytes1 = w_live1 ? 16 : 0;
  float accum[8][4] = {};
  auto stage_tile = [&](int stage, int k0) {
    const size_t k_off_in = in_live0 ? (size_t)k0 : 0;
    const size_t k_off_in1 = in_live1 ? (size_t)k0 : 0;
    const unsigned in_dst0 =
        (unsigned)__cvta_generic_to_shared(&input_tile[stage][in_row0][in_col]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    {
      unsigned x = 0u, y = 0u, z = 0u, w = 0u;
      if (in_bytes0 == 16) {
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                     : "l"(in_src0 + k_off_in));
      }
      asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(in_dst0), "r"(x), "r"(y),
                   "r"(z), "r"(w));
    }
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(in_dst0), "l"(in_src0 + k_off_in), "r"(in_bytes0) : "memory");
#endif
    if (tile_acts > 32) {
      const unsigned in_dst1 =
          (unsigned)__cvta_generic_to_shared(&input_tile[stage][in_row1][in_col]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
      {
        unsigned x = 0u, y = 0u, z = 0u, w = 0u;
        if (in_bytes1 == 16) {
          asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                       : "l"(in_src1 + k_off_in1));
        }
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(in_dst1), "r"(x), "r"(y),
                     "r"(z), "r"(w));
      }
#else
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
          :: "r"(in_dst1), "l"(in_src1 + k_off_in1), "r"(in_bytes1) : "memory");
#endif
    }
    const size_t k_off_w0 = w_live0 ? (size_t)k0 : 0;
    const size_t k_off_w1 = w_live1 ? (size_t)k0 : 0;
    const unsigned w_dst0 =
        (unsigned)__cvta_generic_to_shared(&weight_codes[stage][w_row0][w_col]);
    const unsigned w_dst1 =
        (unsigned)__cvta_generic_to_shared(&weight_codes[stage][w_row1][w_col]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    {
      unsigned x = 0u, y = 0u, z = 0u, w = 0u;
      if (w_bytes0 == 16) {
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                     : "l"(w_src0 + k_off_w0));
      }
      asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(w_dst0), "r"(x), "r"(y),
                   "r"(z), "r"(w));
    }
    {
      unsigned x = 0u, y = 0u, z = 0u, w = 0u;
      if (w_bytes1 == 16) {
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                     : "l"(w_src1 + k_off_w1));
      }
      asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(w_dst1), "r"(x), "r"(y),
                   "r"(z), "r"(w));
    }
    asm volatile("" ::: "memory");
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(w_dst0), "l"(w_src0 + k_off_w0), "r"(w_bytes0) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(w_dst1), "l"(w_src1 + k_off_w1), "r"(w_bytes1) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
  };
  stage_tile(0, 0);
  for (int k0 = 0, stage = 0; k0 < inner; k0 += CK, stage ^= 1) {
    if (k0 + CK < inner) {
      stage_tile(stage ^ 1, k0 + CK);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
      __syncthreads();
#else
      asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
      __syncthreads();
#else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    }
    __syncthreads();
#pragma unroll 2
    for (int kk = 0; kk < CK; kk += 16) {
      const int c0 = kk + c_pair;
      const unsigned short p0 =
          *reinterpret_cast<const unsigned short*>(&weight_codes[stage][r0][c0]);
      const unsigned short p1 =
          *reinterpret_cast<const unsigned short*>(&weight_codes[stage][r1][c0]);
      const unsigned short p2 =
          *reinterpret_cast<const unsigned short*>(&weight_codes[stage][r0][c0 + 8]);
      const unsigned short p3 =
          *reinterpret_cast<const unsigned short*>(&weight_codes[stage][r1][c0 + 8]);
      const unsigned a0 = decode_e4m3x2(p0, scale0);
      const unsigned a1 = decode_e4m3x2(p1, scale1);
      const unsigned a2 = decode_e4m3x2(p2, scale0);
      const unsigned a3 = decode_e4m3x2(p3, scale1);
#pragma unroll
      for (int n = 0; n < 4; ++n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 890
        if (n * 8 >= tile_acts) break;
#endif
        unsigned b0, b1;
        const unsigned address = (unsigned)__cvta_generic_to_shared(
            &input_tile[stage][n * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(b0), "=r"(b1) : "r"(address));
        float* d = accum[n];
#if MOE_SM75
        moe_mma_k8(d, a0, a1, b0);
        moe_mma_k8(d, a2, a3, b1);
#else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
      }
      if (tile_acts > 32) {
#pragma unroll
        for (int n = 4; n < 8; ++n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 890
          if (n * 8 >= tile_acts) break;
#endif
          unsigned b0, b1;
          const unsigned address = (unsigned)__cvta_generic_to_shared(
              &input_tile[stage][n * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
              : "=r"(b0), "=r"(b1) : "r"(address));
          float* d = accum[n];
#if MOE_SM75
          moe_mma_k8(d, a0, a1, b0);
          moe_mma_k8(d, a2, a3, b1);
#else
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    if (n * 8 >= tile_acts) break;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const int row = m0 + wm + (lane >> 2) + (d >> 1) * 8;
      const int col = n0 + n * 8 + (lane & 3) * 2 + (d & 1);
      if (row < columns && col < acts)
#if MOE_SM75
        output[(size_t)col * columns + row] = ff_f16_from_f32<bf16>(accum[n][d]);
#else
        output[(size_t)col * columns + row] = __float2bfloat16_rn(accum[n][d]);
#endif
    }
  }
}

#endif

__device__ __forceinline__ bool moe_assignment_active(
    const int* ids, const unsigned* active, const unsigned* valid,
    long long a, int experts, int mask_from_slots) {
  if (!mask_from_slots && active[a] == 0u) return false;
  const int e = ids[a];
  if (e < 0 || e >= experts) __trap();
  return mask_from_slots ? valid[e] != 0u : true;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 890 && !defined(__HIP__)
__device__ __forceinline__ int moe_warp_prefix(int value, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int prior = __shfl_up_sync(FF_WARP_MASK, value, d);
    if (lane >= d) value += prior;
  }
  return value;
}
#endif

// state[0..1024] accumulates counts; state[1024] retires CTAs; state[1025] reserves compact indices.
extern "C" __global__ void moe_count_scan(
    const int* __restrict__ ids, const unsigned* __restrict__ active,
    const unsigned* __restrict__ valid,
    const unsigned long long* __restrict__ generation,
    const unsigned long long* __restrict__ assignment_gen,
    const unsigned* __restrict__ done, unsigned* __restrict__ state,
    int* __restrict__ compact, int* __restrict__ counts,
    int* __restrict__ active_total, int* __restrict__ offsets,
    int* __restrict__ cursor, long long assignments, int experts,
    int top_k, int capacity, int expected_active, int mask_from_slots) {
  if (blockDim.x != 256 || experts < 1 || experts > 1024 ||
      top_k < 1 || top_k > 32 || capacity < 0 ||
      (unsigned)mask_from_slots > 1u) __trap();
  __shared__ int sc[1024];
  __shared__ unsigned last;
  const int tid = threadIdx.x;
  for (int e = tid; e < 1024; e += 256) sc[e] = 0;
  __syncthreads();
  for (long long base = (long long)blockIdx.x * 2048; base < assignments;
       base += (long long)gridDim.x * 2048) {
    for (int offset = tid; offset < 2048; offset += 256) {
      const long long a = base + offset;
      const bool live = a < assignments &&
          moe_assignment_active(ids, active, valid, a, experts, mask_from_slots);
      if (live) {
        const int e = ids[a];
        if (valid[e] == 0u || done[a] != 0u ||
            (mask_from_slots && (valid[e] > 1u || generation[e] == 0u)) ||
            (!mask_from_slots && generation[e] != assignment_gen[a])) __trap();
        const long long row = a / top_k;
        for (int c = 0; c < a % top_k; ++c) {
          const long long other = row * top_k + c;
          if (moe_assignment_active(ids, active, valid, other, experts, mask_from_slots) &&
              ids[other] == e) __trap();
        }
        atomicAdd(&sc[e], 1);
      }
      const unsigned ballot = __ballot_sync(FF_WARP_MASK, live);
      if (ballot != 0u) {
        const int lane = tid & 31;
        const int leader = __ffs(ballot) - 1;
        unsigned start = 0;
        if (lane == leader) start = atomicAdd(state + 1025, __popc(ballot));
        start = __shfl_sync(FF_WARP_MASK, start, leader);
        if (live) {
          const unsigned index = start + __popc(ballot & ((1u << lane) - 1u));
          if (index >= (unsigned)capacity) __trap();
          compact[index] = (int)a;
        }
      }
    }
  }
  __syncthreads();
  for (int e = tid; e < experts; e += 256) {
    if (sc[e] != 0) atomicAdd(state + e, sc[e]);
  }
  __syncthreads();
  // Every CTA publishes before its release RMW; the last RMW acquires the retirement chain.
  if (tid == 0) {
#if defined(__HIP__)
    last = __hip_atomic_fetch_add(state + 1024, 1u, __ATOMIC_ACQ_REL,
                                  __HIP_MEMORY_SCOPE_AGENT) + 1u == gridDim.x;
#else
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> retired(state[1024]);
    last = retired.fetch_add(1u, cuda::memory_order_acq_rel) + 1u == gridDim.x;
#endif
  }
  __syncthreads();
  if (!last) return;
  for (int e = tid; e < experts; e += 256) {
    sc[e] = state[e];
    counts[e] = sc[e];
    state[e] = 0u;
  }
  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 890 && !defined(__HIP__)
  __shared__ int totals[32];
  const int lane = tid & 31, warp = tid >> 5;
  const int groups = (experts + 31) / 32;
  int prefixes[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j * 256 >= experts) break;
    const int e = tid + j * 256;
    const int sum = moe_warp_prefix(e < experts ? sc[e] : 0, lane);
    prefixes[j] = sum;
    if (lane == 31) totals[warp + j * 8] = sum;
  }
  __syncthreads();
  if (warp == 0) {
    const int sum = moe_warp_prefix(lane < groups ? totals[lane] : 0, lane);
    totals[lane] = sum;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = tid + j * 256;
    if (e >= experts) break;
    const int g = e >> 5;
    const int offset = (g == 0 ? 0 : totals[g - 1]) + (prefixes[j] - sc[e]);
    offsets[e] = offset;
    cursor[e] = offset;
  }
#else
  for (int d = 1; d < experts; d <<= 1) {
    int values[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = tid + j * 256;
      values[j] = e < experts && e >= d ? sc[e - d] : 0;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = tid + j * 256;
      if (e < experts) sc[e] += values[j];
    }
    __syncthreads();
  }
  for (int e = tid; e < experts; e += 256) {
    offsets[e] = e == 0 ? 0 : sc[e - 1];
    cursor[e] = offsets[e];
  }
#endif
  if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 890 && !defined(__HIP__)
    const int total = totals[groups - 1];
#else
    const int total = sc[experts - 1];
#endif
    if ((unsigned)total != state[1025] || total > capacity ||
        (expected_active >= 0 && total != expected_active)) __trap();
    *active_total = total;
    offsets[experts] = total;
    state[1025] = 0u;
#if defined(__HIP__)
    __hip_atomic_store(state + 1024, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> retired(state[1024]);
    retired.store(0u, cuda::memory_order_relaxed);
#endif
  }
}

// One CTA copies one compact assignment into its expert segment.
#if MOE_SM75
template <bool Half>
__device__ __forceinline__ void moe_permute_rows(
#else
extern "C" __global__ void moe_permute(
#endif
    const int* __restrict__ ids, const bf16* __restrict__ x,
    const int* __restrict__ offsets,
    int* __restrict__ cursor, const unsigned* __restrict__ valid,
    const unsigned long long* __restrict__ generation,
    const unsigned long long* __restrict__ assignment_gen,
    const int* __restrict__ compact, const int* __restrict__ active_total,
    unsigned* __restrict__ done, int* __restrict__ pos_of,
    bf16* __restrict__ x_perm, int rows, int top_k,
    int experts, long long hidden, int mask_from_slots) {
  if (blockDim.x != 256) __trap();
  if (blockIdx.x >= (unsigned)*active_total) return;
  const int a = compact[blockIdx.x];
  if (a < 0 || (long long)a >= (long long)rows * top_k) __trap();
  const int row = a / top_k;
  const int e = ids[a];
  if (e < 0 || e >= experts || valid[e] == 0u ||
      (!mask_from_slots && generation[e] != assignment_gen[a])) __trap();
  __shared__ int spos;
  if (threadIdx.x == 0) {
    if (atomicCAS(done + a, 0u, 1u) != 0u) __trap();
    const int pos = atomicAdd(cursor + e, 1);
    if (pos < offsets[e] || pos >= offsets[e + 1]) __trap();
    pos_of[a] = pos;
    spos = pos;
  }
  __syncthreads();
  const bf16* __restrict__ src = x + (long long)row * hidden;
  bf16* __restrict__ dst = x_perm + (long long)spos * hidden;
#if MOE_SM75
  if constexpr (Half) {
    for (long long c = threadIdx.x; c < hidden; c += 256) {
      const bf16 word = src[c];
      ff_fp16_store_check(ff_f32_from_f16(word));
      dst[c] = word;
    }
    return;
  }
#endif
  if (hidden % 8 == 0) {
    for (long long c = threadIdx.x; c < hidden / 8; c += 256)
      reinterpret_cast<float4*>(dst)[c] = reinterpret_cast<const float4*>(src)[c];
  } else {
    for (long long c = threadIdx.x; c < hidden; c += 256) dst[c] = src[c];
  }
}

#if MOE_SM75
extern "C" __global__ void moe_permute(
    const int* __restrict__ ids, const bf16* __restrict__ x,
    const int* __restrict__ offsets,
    int* __restrict__ cursor, const unsigned* __restrict__ valid,
    const unsigned long long* __restrict__ generation,
    const unsigned long long* __restrict__ assignment_gen,
    const int* __restrict__ compact, const int* __restrict__ active_total,
    unsigned* __restrict__ done, int* __restrict__ pos_of,
    bf16* __restrict__ x_perm, int rows, int top_k,
    int experts, long long hidden, int mask_from_slots) {
  moe_permute_rows<false>(ids, x, offsets, cursor, valid, generation, assignment_gen, compact,
                         active_total, done, pos_of, x_perm, rows, top_k, experts, hidden, mask_from_slots);
}

extern "C" __global__ void moe_permute_w8a16(
    const int* __restrict__ ids, const bf16* __restrict__ x,
    const int* __restrict__ offsets,
    int* __restrict__ cursor, const unsigned* __restrict__ valid,
    const unsigned long long* __restrict__ generation,
    const unsigned long long* __restrict__ assignment_gen,
    const int* __restrict__ compact, const int* __restrict__ active_total,
    unsigned* __restrict__ done, int* __restrict__ pos_of,
    bf16* __restrict__ x_perm, int rows, int top_k,
    int experts, long long hidden, int mask_from_slots) {
  moe_permute_rows<true>(ids, x, offsets, cursor, valid, generation, assignment_gen, compact,
                         active_total, done, pos_of, x_perm, rows, top_k, experts, hidden, mask_from_slots);
}
#endif

template <class T, class W>
__device__ __forceinline__ void moe_scatter_rows(
    const T* __restrict__ y_perm, const W* __restrict__ weights,
    const int* __restrict__ pos_of, const int* __restrict__ compact,
    bf16* __restrict__ contributions, long long assignments,
    long long hidden, int active_total, int routed_weight_fp32) {
  if (blockDim.x != 256 || (unsigned)routed_weight_fp32 > 1u ||
      blockIdx.x >= (unsigned)active_total) __trap();
  const int a = compact[blockIdx.x];
  if (a < 0 || a >= assignments) __trap();
  const int pos = pos_of[a];
  if (pos < 0 || pos >= active_total) __trap();
  float w;
  if constexpr (std::is_same_v<W, bf16>) w = __bfloat162float(weights[a]);
  else w = weights[a];
  const T* __restrict__ src = y_perm + (long long)pos * hidden;
  bf16* __restrict__ dst = contributions + (long long)a * hidden;
  if (hidden % 8 == 0) {
    for (long long c = (long long)threadIdx.x * 8; c < hidden; c += 256 * 8) {
      alignas(16) T values[8];
      alignas(16) bf16 output[8];
#pragma unroll
      for (int v = 0; v < (int)(sizeof(T) * 8 / 16); ++v)
        reinterpret_cast<float4*>(values)[v] = reinterpret_cast<const float4*>(src + c)[v];
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        float value;
        if constexpr (std::is_same_v<T, bf16>) value = __bfloat162float(values[v]);
#if MOE_SM75
        else if constexpr (std::is_same_v<T, __half>) value = __half2float(values[v]);
#endif
        else value = routed_weight_fp32 ? values[v] : __bfloat162float(__float2bfloat16(values[v]));
#if MOE_SM75
        if constexpr (std::is_same_v<T, __half>) output[v] = ff_f16_from_f32<bf16>(value * w);
        else
#endif
          output[v] = __float2bfloat16(value * w);
      }
      *reinterpret_cast<float4*>(dst + c) = *reinterpret_cast<float4*>(output);
    }
  } else {
    for (long long c = threadIdx.x; c < hidden; c += 256) {
      float value;
      if constexpr (std::is_same_v<T, bf16>) value = __bfloat162float(src[c]);
#if MOE_SM75
      else if constexpr (std::is_same_v<T, __half>) value = __half2float(src[c]);
#endif
      else value = routed_weight_fp32 ? src[c] : __bfloat162float(__float2bfloat16(src[c]));
#if MOE_SM75
      if constexpr (std::is_same_v<T, __half>) dst[c] = ff_f16_from_f32<bf16>(value * w);
      else
#endif
        dst[c] = __float2bfloat16(value * w);
    }
  }
}

extern "C" __global__ void moe_scatter(
    const bf16* __restrict__ y_perm, const bf16* __restrict__ weights,
    const int* __restrict__ pos_of, const int* __restrict__ compact,
    bf16* __restrict__ contributions, long long assignments,
    long long hidden, int active_total) {
  moe_scatter_rows(y_perm, weights, pos_of, compact, contributions,
                   assignments, hidden, active_total, 0);
}

#if MOE_SM75
extern "C" __global__ void moe_scatter_w8a16(
    const __half* __restrict__ y_perm, const bf16* __restrict__ weights,
    const int* __restrict__ pos_of, const int* __restrict__ compact,
    bf16* __restrict__ contributions, long long assignments,
    long long hidden, int active_total) {
  moe_scatter_rows(y_perm, weights, pos_of, compact, contributions,
                   assignments, hidden, active_total, 0);
}
#endif

extern "C" __global__ void moe_scatter_f32(
    const float* __restrict__ y_perm, const bf16* __restrict__ weights,
    const int* __restrict__ pos_of, const int* __restrict__ compact,
    bf16* __restrict__ contributions, long long assignments,
    long long hidden, int active_total, int routed_weight_fp32) {
  moe_scatter_rows(y_perm, weights, pos_of, compact, contributions,
                   assignments, hidden, active_total, routed_weight_fp32);
}

extern "C" __global__ void moe_scatter_route_f32(
    const float* __restrict__ y_perm, const float* __restrict__ weights,
    const int* __restrict__ pos_of, const int* __restrict__ compact,
    bf16* __restrict__ contributions, long long assignments,
    long long hidden, int active_total, int routed_weight_fp32) {
  moe_scatter_rows(y_perm, weights, pos_of, compact, contributions,
                   assignments, hidden, active_total, routed_weight_fp32);
}
