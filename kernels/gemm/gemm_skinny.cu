#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800) || defined(FF_FP16_GEMM_BODY)
// sm75: m16n8k16 bf16 is two m16n8k8.row.col.f32.f16.f16.f32 steps.
// cp.async.cg 16B is ld.global.cg.v4.u32 plus st.shared.v4.u32.
// A segment with fewer than 8 live elements is scalar u16 loads.
// W and X elements are FP16. Accumulators are F32.
#include "../arch/async_copy_ldmatrix.cuh"
#define FF_SM75_F16_UNCONDITIONAL
#include "../arch/sm75_f16.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

constexpr int RT = 16;
constexpr int NW = 4;
constexpr int NT_ = NW * 32;
constexpr int CK = 64;
constexpr int PAD = 8;
constexpr int LDS = CK + PAD;
constexpr int MA = 16;
constexpr int SPAN = NW * CK;

using ff_async_ldm::ldsm_x2;
using ff_async_ldm::ldsm_x4;
using ff_async_ldm::smem_u32;
// PTX m16n8k16 A registers are two m16n8k8 fragments: (a0,a1) then (a2,a3).
// B registers are the same split along K.
__device__ __forceinline__ void mma_1688(float (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

constexpr int WT_BYTES = NW * RT * LDS * 2;

__device__ __forceinline__ unsigned bf16_pair_to_fp16(unsigned bits) {
  const float a = __uint_as_float(bits << 16);
  const float b = __uint_as_float(bits & 0xffff0000u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
  return ff_f16x2_bits(a, b);
#else
  return __half_as_ushort(__float2half_rn(a)) |
         ((unsigned)__half_as_ushort(__float2half_rn(b)) << 16);
#endif
}

template <bool Canonical = false>
__device__ __forceinline__ void stage8(void* dst, const void* src, int alive) {
  unsigned x = 0u, y = 0u, z = 0u, w = 0u;
  if (alive == 8 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                 : "l"(src));
  } else if (alive > 0) {
    unsigned short e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0, e6 = 0, e7 = 0;
    const unsigned short* p = reinterpret_cast<const unsigned short*>(src);
    if (alive > 0) e0 = p[0];
    if (alive > 1) e1 = p[1];
    if (alive > 2) e2 = p[2];
    if (alive > 3) e3 = p[3];
    if (alive > 4) e4 = p[4];
    if (alive > 5) e5 = p[5];
    if (alive > 6) e6 = p[6];
    if (alive > 7) e7 = p[7];
    x = (unsigned)e0 | ((unsigned)e1 << 16);
    y = (unsigned)e2 | ((unsigned)e3 << 16);
    z = (unsigned)e4 | ((unsigned)e5 << 16);
    w = (unsigned)e6 | ((unsigned)e7 << 16);
  }
  if constexpr (Canonical) {
    x = bf16_pair_to_fp16(x); y = bf16_pair_to_fp16(y);
    z = bf16_pair_to_fp16(z); w = bf16_pair_to_fp16(w);
  }
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(smem_u32(dst)), "r"(x), "r"(y), "r"(z), "r"(w));
}

template <typename Output, bool CanonicalWeight = false>
__device__ __forceinline__ void skinny_project(const __half* __restrict__ W, const __half* __restrict__ X,
                                                Output* __restrict__ Y, int out_features, int in_features, long ldw,
                                                int m, int tiny) {
  if (blockDim.x != NT_ || m < 1 || out_features < 1 || in_features < 1 || ldw < in_features) __trap();

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (tiny) {
    if ((ldw & 1) != 0 || ((uintptr_t)W & 3u) != 0u || ((uintptr_t)X & 3u) != 0u) __trap();
    if (gridDim.x != out_features || gridDim.y != m || gridDim.z != 1) __trap();
    const int output = blockIdx.x;
    const int row = blockIdx.y;
    const __half* weights = W + (size_t)output * ldw;
    const __half* input = X + (size_t)row * in_features;
    float sum = 0.0f;
    for (unsigned k = 2 * tid; k + 1 < unsigned(in_features); k += 2 * NT_) {
      const float2 wv = __half22float2(*reinterpret_cast<const __half2*>(weights + k));
      const float2 xv = __half22float2(*reinterpret_cast<const __half2*>(input + k));
      sum = fmaf(wv.x, xv.x, sum);
      sum = fmaf(wv.y, xv.y, sum);
    }
    if ((in_features & 1) != 0 && tid == 0) {
      const int k = in_features - 1;
      sum = fmaf(__half2float(weights[k]), __half2float(input[k]), sum);
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    extern __shared__ float partials[];
    if (lane == 0) partials[warp] = sum;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < NW; ++w) total += partials[w];
      if constexpr (std::is_same_v<Output, __half>)
        Y[(size_t)row * out_features + output] = ff_f16_from_f32<__half>(total);
      else
        Y[(size_t)row * out_features + output] = total;
    }
    return;
  }
  if (gridDim.x != 1 + (out_features - 1) / RT || gridDim.y != 1 || gridDim.z != 1) __trap();

  const int row0 = blockIdx.x * RT;
  const int nck = 1 + (in_features - 1) / SPAN;
  const int kbeg = warp * nck * CK;

  extern __shared__ __align__(16) __half smm[];
  __half* wt = smm;
  __half* xt = smm + 2 * (WT_BYTES / 2);
  const int x_rows = m <= 8 ? 8 : MA;
  float* mg = reinterpret_cast<float*>(wt);
  __half* const wt0 = wt + warp * RT * LDS;
  __half* const wt1 = wt0 + WT_BYTES / 2;
  __half* const xt0 = xt + warp * x_rows * LDS;
  __half* const xt1 = xt0 + NW * x_rows * LDS;

  auto stage_w = [&](int c, int buf) {
    __half* const wbuf = buf ? wt1 : wt0;
    const int k0 = kbeg + c * CK;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = lane + i * 32;
      const int r = idx >> 3, seg = idx & 7;
      const int k = k0 + seg * 8;
      const bool row_live = row0 + r < out_features;
      int alive = 0;
      const __half* src = W;
      if (row_live && k < in_features) {
        alive = in_features - k;
        if (alive > 8) alive = 8;
        src = W + (size_t)(row0 + r) * ldw + k;
      }
      stage8<CanonicalWeight>(wbuf + r * LDS + seg * 8, src, alive);
    }
    __syncwarp();
  };
  auto stage_x = [&](int c, int buf, int m0, int mt) {
    __half* const xbuf = buf ? xt1 : xt0;
    const int k0 = kbeg + c * CK;
#pragma unroll
    for (int i = 0; i < x_rows / 4; ++i) {
      const int idx = lane + i * 32;
      const int r = idx >> 3, seg = idx & 7;
      const int k = k0 + seg * 8;
      int alive = 0;
      const __half* src = X;
      if (r < mt && k < in_features) {
        alive = in_features - k;
        if (alive > 8) alive = 8;
        src = X + (size_t)(m0 + r) * in_features + k;
      }
      stage8(xbuf + r * LDS + seg * 8, src, alive);
    }
    __syncwarp();
  };

  for (int m0 = 0; m0 < m; m0 += MA) {
    const int mt = m - m0 < MA ? m - m0 : MA;
    const int nacts = (mt + 7) / 8;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    stage_w(0, 0);
    stage_x(0, 0, m0, mt);
    for (int c = 0; c < nck; ++c) {
      const int buf = c & 1;
      if (c + 1 < nck) {
        stage_w(c + 1, buf ^ 1);
        stage_x(c + 1, buf ^ 1, m0, mt);
      }
      __half* const wbuf = buf ? wt1 : wt0;
      __half* const xbuf = buf ? xt1 : xt0;
#pragma unroll
      for (int kk = 0; kk < CK / 16; ++kk) {
        unsigned wa[4];
        ldsm_x4(wa, wbuf + (lane & 15) * LDS + kk * 16 + (lane >> 4) * 8);
        unsigned xb[2];
        ldsm_x2(xb, xbuf + (lane & 7) * LDS + kk * 16 + ((lane >> 3) & 1) * 8);
        mma_1688(acc0, wa[0], wa[1], xb[0]);
        mma_1688(acc0, wa[2], wa[3], xb[1]);
        if (nacts > 1) {
          ldsm_x2(xb, xbuf + (8 + (lane & 7)) * LDS + kk * 16 + ((lane >> 3) & 1) * 8);
          mma_1688(acc1, wa[0], wa[1], xb[0]);
          mma_1688(acc1, wa[2], wa[3], xb[1]);
        }
      }
    }
    __syncthreads();
    const int c0 = (lane & 3) * 2;
    mg[((warp * RT) + (lane >> 2)) * MA + c0] = acc0[0];
    mg[((warp * RT) + (lane >> 2)) * MA + c0 + 1] = acc0[1];
    mg[((warp * RT) + (lane >> 2) + 8) * MA + c0] = acc0[2];
    mg[((warp * RT) + (lane >> 2) + 8) * MA + c0 + 1] = acc0[3];
    if (nacts > 1) {
      mg[((warp * RT) + (lane >> 2)) * MA + c0 + 8] = acc1[0];
      mg[((warp * RT) + (lane >> 2)) * MA + c0 + 9] = acc1[1];
      mg[((warp * RT) + (lane >> 2) + 8) * MA + c0 + 8] = acc1[2];
      mg[((warp * RT) + (lane >> 2) + 8) * MA + c0 + 9] = acc1[3];
    }
    __syncthreads();
    if (warp == 0) {
      for (int idx = lane; idx < RT * mt; idx += 32) {
        const int r = idx / mt, a = idx % mt;
        const int row = row0 + r;
        if (row >= out_features) continue;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) s += mg[(w * RT + r) * MA + a];
        if constexpr (std::is_same_v<Output, __half>)
          Y[(size_t)(m0 + a) * out_features + row] = ff_f16_from_f32<__half>(s);
        else
          Y[(size_t)(m0 + a) * out_features + row] = s;
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ __launch_bounds__(NT_) void gemm_skinny_bf16_weight_f16_input_f32(
    const __half* W, const __half* X, float* Y, int out_features, int in_features, long ldw, int m) {
  skinny_project<float, true>(W, X, Y, out_features, in_features, ldw, m, 0);
}

extern "C" __global__ __launch_bounds__(NT_) void gemm_skinny_bf16(const __half* __restrict__ W,
                                                                   const __half* __restrict__ X,
                                                                   __half* __restrict__ Y, int out_features,
                                                                   int in_features, long ldw, int m, int tiny) {
  skinny_project(W, X, Y, out_features, in_features, ldw, m, tiny);
}

extern "C" __global__ __launch_bounds__(NT_) void gemm_skinny_bf16_f32(const __half* __restrict__ W,
                                                                       const __half* __restrict__ X,
                                                                       float* __restrict__ Y, int out_features,
                                                                       int in_features, long ldw, int m) {
  skinny_project(W, X, Y, out_features, in_features, ldw, m, 0);
}
#else /* ff-sm80 */
#if defined(__HIP__)
#include "../arch/gpu_compat.cuh"
#include <stdint.h>

using bf16 = __nv_bfloat16;
using Bf16Fragment = short __attribute__((ext_vector_type(16)));
using AccFragment = float __attribute__((ext_vector_type(8)));

// Four wave32 groups reduce disjoint K intervals; W[out,ldw], X[m,in], Y[m,out].
__device__ __forceinline__ void gemm_skinny_hip(
    const bf16* __restrict__ W, const bf16* __restrict__ X,
    bf16* __restrict__ Y, const bf16* __restrict__ bias,
    int out_features, int in_features, unsigned long ldw, int m) {
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != (out_features + 15) / 16 || gridDim.y != 1 || gridDim.z != 1 ||
        m < 1 || m > 16 || in_features < 1 || out_features < 1 || ldw < in_features)
        __trap();
    __shared__ unsigned short staging[4096];
    const int tid = threadIdx.x;
    const int wave = tid / 32;
    const int lane = tid % 32;
    const int base = blockIdx.x * 16;
    const int panels = (in_features + 127) / 128;
    unsigned short* weights = staging + wave * 1024;
    unsigned short* inputs = weights + 512;
    AccFragment acc = {};
    for (int panel = 0; panel < panels; ++panel) {
        const int begin = (wave * panels + panel) * 32;
        for (int cell = lane; cell < 512; cell += 32) {
            const int row = cell / 32;
            const int k = begin + cell % 32;
            weights[cell] = base + row < out_features && k < in_features
                ? reinterpret_cast<const unsigned short*>(W)[(size_t)(base + row) * ldw + k] : 0;
            inputs[cell] = row < m && k < in_features
                ? reinterpret_cast<const unsigned short*>(X)[(size_t)row * in_features + k] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            Bf16Fragment a, b;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                a[k] = weights[(lane % 16) * 32 + half * 16 + k];
                b[k] = inputs[(lane % 16) * 32 + half * 16 + k];
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
        __syncthreads();
    }
    float* partials = reinterpret_cast<float*>(staging);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int row = 2 * g + lane / 16;
        partials[wave * 256 + row * 16 + lane % 16] = acc[g];
    }
    __syncthreads();
    for (int cell = tid; cell < 256; cell += 128) {
        const int output = base + cell / 16;
        const int row = cell % 16;
        if (output < out_features && row < m) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) sum += partials[w * 256 + cell];
            if (bias) sum += __bfloat162float(bias[output]);
            Y[(size_t)row * out_features + output] = __float2bfloat16(sum);
        }
    }
}
extern "C" __global__ __launch_bounds__(128) void gemm_skinny_bf16(
    const bf16* W, const bf16* X, bf16* Y, const bf16* bias,
    int out_features, int in_features, unsigned long ldw, int m) {
    gemm_skinny_hip(W, X, Y, bias, out_features, in_features, ldw, m);
}
extern "C" __global__ __launch_bounds__(128) void gemm_skinny_bf16_f32(
    const bf16* W, const bf16* X, float* Y,
    int out_features, int in_features, unsigned long ldw, int m) {
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != (out_features + 15) / 16 || gridDim.y != 1 || gridDim.z != 1 ||
        m < 1 || m > 16 || in_features < 1 || out_features < 1 || ldw < in_features)
        __trap();
    const int output = blockIdx.x * 16 + threadIdx.x / 8;
    const int lane = threadIdx.x % 8;
    if (output >= out_features) return;
    for (int row = 0; row < m; ++row) {
        float sum = 0.0f;
        for (int k = lane; k < in_features; k += 8)
            sum = fmaf(__bfloat162float(W[(size_t)output * ldw + k]),
                       __bfloat162float(X[(size_t)row * in_features + k]), sum);
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(FF_WARP_MASK, sum, offset, 8);
        if (lane == 0) Y[(size_t)row * out_features + output] = sum;
    }
}

// Row-count-invariant RDNA3 wave32 BF16 WMMA GEMM: Y[rows,out] = alpha * (X @ W^T) + beta * Y.
// K-loop starts at 0 without workgroup staggering or split-K; beta in {0, 1}.
template <int C8>
__device__ __forceinline__ int hip_row_inv_swz(int r, int c8) {
    return c8 ^ ((C8 == 8) ? (r & 7) : ((r >> 1) & (C8 - 1)));
}

__device__ __forceinline__ void hip_row_inv_tile_coords(
    int gx, int gy, int swz, int& tile_n, int& tile_m) {
    if (swz == 0) {
        tile_n = blockIdx.x;
        tile_m = blockIdx.y;
        return;
    }
    const int pid = blockIdx.y * gx + blockIdx.x;
    if (swz > 0) {
        const int full_cols = (gx / swz) * swz;
        const int full_ctas = full_cols * gy;
        if (pid < full_ctas) {
            const int psize = swz * gy;
            const int panel = pid / psize;
            const int rem = pid - panel * psize;
            tile_m = rem / swz;
            tile_n = panel * swz + (rem - tile_m * swz);
        } else {
            const int rem_w = gx - full_cols;
            const int rem = pid - full_ctas;
            tile_m = rem / rem_w;
            tile_n = full_cols + (rem - tile_m * rem_w);
        }
    } else {
        const int sw = -swz;
        const int full_rows = (gy / sw) * sw;
        const int full_ctas = full_rows * gx;
        if (pid < full_ctas) {
            const int psize = sw * gx;
            const int panel = pid / psize;
            const int rem = pid - panel * psize;
            tile_n = rem / sw;
            tile_m = panel * sw + (rem - tile_n * sw);
        } else {
            const int rem_h = gy - full_rows;
            const int rem = pid - full_ctas;
            tile_n = rem / rem_h;
            tile_m = full_rows + (rem - tile_n * rem_h);
        }
    }
}

template <int WM, int WN, int TW_OUT, int TW_ROW, int BK = 32, int PAD = 0, bool ODD_K = true>
__device__ __forceinline__ void gemm_row_invariant_tiled(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, float alpha, float beta,
    const bf16* __restrict__ bias, int bias_mode, int swz, int ldw, int ldx) {
    constexpr int BOUT = WM * TW_OUT * 16;
    constexpr int BROW = WN * TW_ROW * 16;
    constexpr int THREADS = WM * WN * 32;
    constexpr int C8 = BK / 8;
    constexpr int KH_STEPS = BK / 16;
    constexpr int STRIDE = BK + PAD;
    constexpr int IT_W = (BOUT * C8) / THREADS;
    constexpr int IT_X = (BROW * C8) / THREADS;
    static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
    static_assert(PAD == 0 || PAD == 8, "PAD must be 0 or 8");
    static_assert(THREADS % C8 == 0, "THREADS must partition K slices");
    static_assert(IT_W * THREADS == BOUT * C8, "W tile must partition evenly");
    static_assert(IT_X * THREADS == BROW * C8, "X tile must partition evenly");

    const auto* w_u16 = reinterpret_cast<const unsigned short*>(W);
    const auto* x_u16 = reinterpret_cast<const unsigned short*>(X);
    const bool vec_ok = (in_features & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(W) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(X) & 15) == 0;
    const bool vec_k_aligned = vec_ok && (in_features % BK == 0);
    const int gx = (out_features + BOUT - 1) / BOUT;
    const int gy = (rows + BROW - 1) / BROW;
    if (blockDim.x != THREADS || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != gx || gridDim.y != gy || gridDim.z != 1 ||
        rows < 1 || out_features < 1 || in_features < 1 ||
        !W || !X || !Y || !(beta == 0.0f || beta == 1.0f) ||
        bias_mode < 0 || bias_mode > 2 || (bias_mode != 0 && !bias) ||
        (!ODD_K && !vec_k_aligned)) {
        __trap();
        return;
    }

    __shared__ __align__(16) unsigned short ws[2][BOUT * STRIDE];
    __shared__ __align__(16) unsigned short xs[2][BROW * STRIDE];

    int tile_n = 0, tile_m = 0;
    hip_row_inv_tile_coords(gx, gy, swz, tile_n, tile_m);
    const int out_base = tile_n * BOUT;
    const int row_base = tile_m * BROW;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave / WN;
    const int wn = wave % WN;

    auto col_u16 = [&](int r, int c8) __attribute__((always_inline)) {
        return (PAD == 0) ? (hip_row_inv_swz<C8>(r, c8) * 8) : (c8 * 8);
    };
    auto store_w_lds = [&](int buf, const uint4 (&src)[IT_W]) {
#pragma unroll
        for (int i = 0; i < IT_W; ++i) {
            const int v = tid + i * THREADS;
            const int r = v / C8;
            const int c8 = v - r * C8;
            *reinterpret_cast<uint4*>(ws[buf] + r * STRIDE + col_u16(r, c8)) = src[i];
        }
    };
    auto store_x_lds = [&](int buf, const uint4 (&src)[IT_X]) {
#pragma unroll
        for (int i = 0; i < IT_X; ++i) {
            const int v = tid + i * THREADS;
            const int r = v / C8;
            const int c8 = v - r * C8;
            *reinterpret_cast<uint4*>(xs[buf] + r * STRIDE + col_u16(r, c8)) = src[i];
        }
    };

    const int w_tile_base = wm * (TW_OUT * 16) + (lane & 15);
    const int x_tile_base = wn * (TW_ROW * 16) + (lane & 15);
    AccFragment acc[TW_OUT][TW_ROW] = {};
    auto load_frag = [&](const unsigned short* base, int row, int c8_lo, int c8_hi)
        __attribute__((always_inline)) {
            const uint4 lo = *reinterpret_cast<const uint4*>(
                base + row * STRIDE + col_u16(row, c8_lo));
            const uint4 hi = *reinterpret_cast<const uint4*>(
                base + row * STRIDE + col_u16(row, c8_hi));
            Bf16Fragment f;
            __builtin_memcpy(&f, &lo, 16);
            __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &hi, 16);
            return f;
        };
    auto compute_slice = [&](const unsigned short* w_cur, const unsigned short* x_cur) {
#pragma unroll
        for (int kh = 0; kh < KH_STEPS; ++kh) {
            const int c8_lo = 2 * kh;
            const int c8_hi = 2 * kh + 1;
            Bf16Fragment b_f[TW_ROW];
#pragma unroll
            for (int in_t = 0; in_t < TW_ROW; ++in_t) {
                b_f[in_t] = load_frag(x_cur, x_tile_base + in_t * 16, c8_lo, c8_hi);
            }
            Bf16Fragment a_f[2];
            a_f[0] = load_frag(w_cur, w_tile_base, c8_lo, c8_hi);
#pragma unroll
            for (int im = 0; im < TW_OUT; ++im) {
                if (im + 1 < TW_OUT) {
                    a_f[(im & 1) ^ 1] =
                        load_frag(w_cur, w_tile_base + (im + 1) * 16, c8_lo, c8_hi);
                }
#pragma unroll
                for (int in_t = 0; in_t < TW_ROW; ++in_t) {
                    acc[im][in_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        a_f[im & 1], b_f[in_t], acc[im][in_t]);
                }
            }
        }
    };

    const int n_tiles = (in_features + BK - 1) / BK;
    if (!ODD_K || vec_k_aligned) {
        const bool full_w = (out_base + BOUT <= out_features);
        const bool full_x = (row_base + BROW <= rows);
        const bool full_tile = full_w && full_x;
        const uint4* w_ptrs[IT_W];
        const uint4* x_ptrs[IT_X];
#pragma unroll
        for (int i = 0; i < IT_W; ++i) {
            const int v = tid + i * THREADS;
            const int r = v / C8;
            const int c8 = v - r * C8;
            const int o = out_base + r;
            w_ptrs[i] = (full_w || o < out_features)
                ? reinterpret_cast<const uint4*>(w_u16 + (size_t)o * ldw + c8 * 8)
                : nullptr;
        }
#pragma unroll
        for (int i = 0; i < IT_X; ++i) {
            const int v = tid + i * THREADS;
            const int r = v / C8;
            const int c8 = v - r * C8;
            const int xr = row_base + r;
            x_ptrs[i] = (full_x || xr < rows)
                ? reinterpret_cast<const uint4*>(x_u16 + (size_t)xr * ldx + c8 * 8)
                : nullptr;
        }
        if (full_tile) {
            {
                uint4 w_reg[IT_W], x_reg[IT_X];
#pragma unroll
                for (int i = 0; i < IT_W; ++i) w_reg[i] = w_ptrs[i][0];
#pragma unroll
                for (int i = 0; i < IT_X; ++i) x_reg[i] = x_ptrs[i][0];
                store_w_lds(0, w_reg);
                store_x_lds(0, x_reg);
            }
            __syncthreads();
#pragma clang loop unroll(disable)
            for (int kt = 0; kt + 1 < n_tiles; ++kt) {
                const int cur = kt & 1;
                const int nxt = cur ^ 1;
                const int koff = (kt + 1) * C8;
                uint4 w_nxt[IT_W], x_nxt[IT_X];
#pragma unroll
                for (int i = 0; i < IT_W; ++i) w_nxt[i] = w_ptrs[i][koff];
#pragma unroll
                for (int i = 0; i < IT_X; ++i) x_nxt[i] = x_ptrs[i][koff];
                compute_slice(ws[cur], xs[cur]);
                store_w_lds(nxt, w_nxt);
                store_x_lds(nxt, x_nxt);
                __syncthreads();
            }
            compute_slice(ws[(n_tiles - 1) & 1], xs[(n_tiles - 1) & 1]);
        } else {
            auto fetch_edge = [&](int koff, uint4 (&wd)[IT_W], uint4 (&xd)[IT_X]) {
#pragma unroll
                for (int i = 0; i < IT_W; ++i)
                    wd[i] = w_ptrs[i] ? w_ptrs[i][koff] : make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int i = 0; i < IT_X; ++i)
                    xd[i] = x_ptrs[i] ? x_ptrs[i][koff] : make_uint4(0, 0, 0, 0);
            };
            {
                uint4 w_reg[IT_W], x_reg[IT_X];
                fetch_edge(0, w_reg, x_reg);
                store_w_lds(0, w_reg);
                store_x_lds(0, x_reg);
            }
            __syncthreads();
#pragma clang loop unroll(disable)
            for (int kt = 0; kt + 1 < n_tiles; ++kt) {
                const int cur = kt & 1;
                const int nxt = cur ^ 1;
                uint4 w_nxt[IT_W], x_nxt[IT_X];
                fetch_edge((kt + 1) * C8, w_nxt, x_nxt);
                compute_slice(ws[cur], xs[cur]);
                store_w_lds(nxt, w_nxt);
                store_x_lds(nxt, x_nxt);
                __syncthreads();
            }
            compute_slice(ws[(n_tiles - 1) & 1], xs[(n_tiles - 1) & 1]);
        }
    } else if constexpr (ODD_K) {
#pragma clang loop unroll(disable)
        for (int kt = 0; kt < n_tiles; ++kt) {
            const int k0 = kt * BK;
            for (int cell = tid; cell < BOUT * BK; cell += THREADS) {
                const int r = cell / BK;
                const int c = cell - r * BK;
                const int o = out_base + r;
                const int k = k0 + c;
                const int col = (PAD == 0) ? (hip_row_inv_swz<C8>(r, c >> 3) * 8 + (c & 7)) : c;
                ws[0][r * STRIDE + col] = (o < out_features && k < in_features)
                    ? w_u16[(size_t)o * ldw + k] : 0;
            }
            for (int cell = tid; cell < BROW * BK; cell += THREADS) {
                const int r = cell / BK;
                const int c = cell - r * BK;
                const int xr = row_base + r;
                const int k = k0 + c;
                const int col = (PAD == 0) ? (hip_row_inv_swz<C8>(r, c >> 3) * 8 + (c & 7)) : c;
                xs[0][r * STRIDE + col] = (xr < rows && k < in_features)
                    ? x_u16[(size_t)xr * ldx + k] : 0;
            }
            __syncthreads();
            compute_slice(ws[0], xs[0]);
            if (kt + 1 < n_tiles) __syncthreads();
        }
    }
#pragma unroll
    for (int im = 0; im < TW_OUT; ++im) {
#pragma unroll
        for (int in_t = 0; in_t < TW_ROW; ++in_t) {
            const int r = row_base + wn * (TW_ROW * 16) + in_t * 16 + (lane & 15);
            if (r < rows) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int o = out_base + wm * (TW_OUT * 16) + im * 16 + 2 * g + (lane >> 4);
                    if (o < out_features) {
                        const size_t idx = (size_t)r * out_features + o;
                        float val = alpha * acc[im][in_t][g];
                        if (beta != 0.0f) val = fmaf(beta, __bfloat162float(Y[idx]), val);
                        if (bias_mode == 1) val += __bfloat162float(bias[o]);
                        bf16 out = __float2bfloat16(val);
                        if (bias_mode == 2) out = __hadd(out, bias[o]);
                        Y[idx] = out;
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void gemm_bf16_row_invariant(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, float alpha, float beta,
    const bf16* __restrict__ bias, int bias_mode, int swz) {
    gemm_row_invariant_tiled<2, 2, 2, 2>(
        W, X, Y, rows, out_features, in_features, alpha, beta, bias, bias_mode, swz, in_features, in_features);
}

extern "C" __global__ __launch_bounds__(256) void gemm_bf16_row_invariant_128(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, float alpha, float beta,
    const bf16* __restrict__ bias, int bias_mode, int swz) {
    gemm_row_invariant_tiled<4, 2, 2, 4, 32>(
        W, X, Y, rows, out_features, in_features, alpha, beta, bias, bias_mode, swz, in_features, in_features);
}

extern "C" __global__ __launch_bounds__(128) void gemm_bf16_row_invariant_64_bk64(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, float alpha, float beta,
    const bf16* __restrict__ bias, int bias_mode, int swz) {
    gemm_row_invariant_tiled<2, 2, 2, 2, 64>(
        W, X, Y, rows, out_features, in_features, alpha, beta, bias, bias_mode, swz, in_features, in_features);
}

extern "C" __global__ __launch_bounds__(128) void gemm_bf16_row_invariant_64x128_bk64_pad(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, float alpha, float beta,
    const bf16* __restrict__ bias, int bias_mode, int swz) {
    gemm_row_invariant_tiled<2, 2, 2, 4, 64, 8, false>(
        W, X, Y, rows, out_features, in_features, alpha, beta, bias, bias_mode, swz, in_features, in_features);
}

extern "C" __global__ __launch_bounds__(256) void gemm_bf16_row_invariant_128x64_bk64_pad(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, float alpha, float beta,
    const bf16* __restrict__ bias, int bias_mode, int swz) {
    gemm_row_invariant_tiled<4, 2, 2, 2, 64, 8>(
        W, X, Y, rows, out_features, in_features, alpha, beta, bias, bias_mode, swz, in_features, in_features);
}

extern "C" __global__ __launch_bounds__(256) void gemm_bf16_row_invariant_pitched(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, float alpha, float beta,
    const bf16* __restrict__ bias, int bias_mode, int swz, int ldw, int ldx) {
    gemm_row_invariant_tiled<4, 2, 2, 2, 64, 8>(
        W, X, Y, rows, out_features, in_features, alpha, beta, bias, bias_mode, swz, ldw, ldx);
}

// full[rows, cols] vs period_ref[row % period, col]; stats = [diffs, nonfinite, nonzero_blocks].
extern "C" __global__ __launch_bounds__(256) void row_repeat_bit_equal_bf16(
    const uint16_t* __restrict__ full, const uint16_t* __restrict__ period_ref,
    uint64_t rows, uint64_t cols, uint64_t period, unsigned long long* __restrict__ stats) {
    __shared__ unsigned int b_nz;
    if (threadIdx.x == 0) b_nz = 0;
    __syncthreads();
    unsigned long long diffs = 0, nf = 0, nz = 0;
    uint64_t cs = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t cd = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const uint16_t *fr = full + r * cols, *rr = period_ref + (r % period) * cols;
        for (uint64_t c = cs; c < cols; c += cd) {
            uint16_t g = fr[c];
            if ((g & 0x7f80u) == 0x7f80u) nf += 1; else if ((g & 0x7fffu) != 0) nz = 1;
            diffs += (g != rr[c]);
        }
    }
    if (diffs) atomicAdd(&stats[0], diffs); if (nf) atomicAdd(&stats[1], nf); if (nz) atomicOr(&b_nz, 1u);
    __syncthreads(); if (threadIdx.x == 0 && b_nz) atomicAdd(&stats[2], 1ull);
}

#else
// Skinny GEMM on bf16 tensor cores: M activation rows share one streaming weight read.
//   Y[m, out] = X[m, in] @ W[out, in]^T
//   W: bf16 row-major [out,in], row stride ldw elements (packed: ldw == in).
//   X: bf16 row-major [m,in] packed.  Y: bf16 row-major [m,out].
//   fp32 accumulation (MMA D fragments), one bf16 rounding at the store.
// Regular MMA requires in % 256 == 0 and ldw % 8 == 0.
// Block = 4 warps over 16 consecutive W rows (the m16 tile of mma.m16n8k16); warp w sweeps
// k in [w*in/4, (w+1)*in/4); the warps merge fp32 partials through smem at the end.
// Per warp per 64-wide in-chunk: 4 k16 slices; A = ldmatrix.x4 on the W tile (row-major
// [16 rows][64 in]); B = ldmatrix.x2 on the X chunk (row-major [act][in-slice]).
// Activation rows >= m are zero-filled at staging and never stored. W/X staging is
// cp.async 16B copies, double-buffered.
// Launch: grid = ceil(out / 16), block = 128,
//   dynamic smem = 2 x 9216 B (W) + 2 x 4608 or 9216 B (X); merge aliases W.
// W and X are 16B-aligned. Every Y element is written by exactly one block.
// tiny: grid [out,m,1], 128 threads, four FP32 shared partials per CTA.
// tiny uses fixed lane-strided BF16 pairs and fixed FP32 reductions for every m.
// tiny requires positive even in, even ldw >= in, and 4B-aligned W/X bases.
#include "../arch/async_copy_ldmatrix.cuh"
#include <cuda_runtime.h>
#if !defined(__HIP__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include "../rope/rotary.cuh"
#endif
#include <cuda_bf16.h>
#include <type_traits>

using bf16 = __nv_bfloat16;

constexpr int RT  = 16;                 // W rows per block (MMA m16 tile)
constexpr int NW  = 4;                  // warps per block (in-dim quarters)
constexpr int NT_ = NW * 32;
constexpr int CK  = 64;                 // in-chunk width (k elements)
constexpr int PAD = 8;                  // smem row padding vs ldmatrix banks
constexpr int LDS = CK + PAD;           // padded smem row stride = 72
constexpr int MA  = 16;                 // max acts (one or two n8 tiles)

using ff_async_ldm::ldsm_x2;
using ff_async_ldm::ldsm_x4;
using ff_async_ldm::smem_u32;
__device__ __forceinline__ void mma_16816(float (&d)[4], const unsigned (&a)[4],
                                          const unsigned (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// smem plan (byte counts): wt double buffer 2 x NW*RT*LDS*2; xt double buffer
// 2 x NW*(8 or 16)*LDS*2; W holds the final NW*RT*MA FP32 partials.
constexpr int WT_BYTES = NW * RT * LDS * 2;        // 9216 per buffer

template<typename Output>
__device__ __forceinline__ void skinny_project(
    const bf16* __restrict__ W, const bf16* __restrict__ X,
    Output* __restrict__ Y, int out_features, int in_features,
    long ldw, int m, int tiny) {
  if (blockDim.x != NT_ || m < 1 || m > MA || out_features < 1 ||
      in_features < 1 || ldw < in_features) __trap();

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (tiny) {
    if ((in_features & 1) != 0 || (ldw & 1) != 0 ||
        ((size_t)W & 3) != 0 || ((size_t)X & 3) != 0) __trap();
    if (gridDim.x != out_features || gridDim.y != m || gridDim.z != 1) __trap();
    const int output = blockIdx.x;
    const int row = blockIdx.y;
    const bf16* weights = W + (size_t)output * ldw;
    const bf16* input = X + (size_t)row * in_features;
    float sum = 0.0f;
    for (int k = 2 * tid; k < in_features; k += 2 * NT_) {
      const float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(weights + k));
      const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(input + k));
      sum = fmaf(w.x, x.x, sum);
      sum = fmaf(w.y, x.y, sum);
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, delta);
    }
    extern __shared__ float partials[];
    if (lane == 0) partials[warp] = sum;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < NW; ++w) total += partials[w];
      if constexpr (std::is_same_v<Output, bf16>)
        Y[(size_t)row * out_features + output] = __float2bfloat16(total);
      else Y[(size_t)row * out_features + output] = total;
    }
    return;
  }
  if (in_features % (NW * CK) != 0 || (ldw & 7) != 0) __trap();
  const int row0 = blockIdx.x * RT;                 // this block's first W row
  const int nck  = in_features / (NW * CK);         // 64-wide in-chunks per warp
  const int kbeg = warp * (in_features / NW);       // warp's k-quarter start
  const int nacts = (m + 7) / 8;                    // n8 act tiles: 1 or 2

  extern __shared__ __align__(16) bf16 smm[];
  bf16* wt = smm;                                   // [2][NW][RT][LDS]
  bf16* xt = smm + 2 * (WT_BYTES / 2);              // [2][NW][MA][LDS]
  const int x_rows = m <= 8 ? 8 : MA;
  float* mg = reinterpret_cast<float*>(wt);   // [NW][RT][MA]

  // Per-warp tile bases.
  bf16* const wt0 = wt + warp * RT * LDS;
  bf16* const wt1 = wt0 + WT_BYTES / 2;
  bf16* const xt0 = xt + warp * x_rows * LDS;
  bf16* const xt1 = xt0 + NW * x_rows * LDS;

  // Per-warp cp.async staging of one (wt, xt) pair for chunk c: 16B per
  // cp.async, src-size 0 zero-fills dead rows (OOB W rows / acts >= m).
  // W tile: 16 rows x 64 k = 2048 B = 128 x 16B -> 4 per lane.
  // X chunk: MA rows x 64 k -> MA*8 x 16B -> 4 per lane.
  auto stage_chunk = [&](int c, int buf) {
    bf16* const wbuf = buf ? wt1 : wt0;
    bf16* const xbuf = buf ? xt1 : xt0;
    const int k0 = kbeg + c * CK;
    const uint4* w0 = reinterpret_cast<const uint4*>(W) + (size_t)row0 * (ldw >> 3) + (k0 >> 3);
    const long wstride = ldw >> 3;                  // uint4 elements per W row
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = lane + i * 32;                // 128 x 16B
      const int r = idx >> 3, seg = idx & 7;        // 16 rows x 8 segs (64 k)
      const bool live = row0 + r < out_features;
      const uint4* src = live ? w0 + (size_t)r * wstride + seg : w0;
      const unsigned dst = smem_u32(wbuf + r * LDS + seg * 8);
      const int sz = live ? 16 : 0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(dst), "l"(src), "r"(sz));
    }
#pragma unroll
    for (int i = 0; i < x_rows / 4; ++i) {
      const int idx = lane + i * 32;
      const int r = idx >> 3, seg = idx & 7;
      const bool live = r < m;
      const bf16* src = live ? X + (size_t)r * in_features + k0 + seg * 8 : X;
      const unsigned dst = smem_u32(xbuf + r * LDS + seg * 8);
      const int sz = live ? 16 : 0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(dst), "l"(src), "r"(sz));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  stage_chunk(0, 0);
  for (int c = 0; c < nck; ++c) {
    const int buf = c & 1;
    if (c + 1 < nck) stage_chunk(c + 1, buf ^ 1);   // prefetch next chunk
    // buffer `buf` is ready when at most (has-next ? 1 : 0) groups are pending
    if (c + 1 < nck) asm volatile("cp.async.wait_group 1;\n");
    else             asm volatile("cp.async.wait_group 0;\n");
    __syncwarp();
    bf16* const wbuf = buf ? wt1 : wt0;
    bf16* const xbuf = buf ? xt1 : xt0;
#pragma unroll
    for (int kk = 0; kk < CK / 16; ++kk) {          // 4 k16 slices
      unsigned wa[4];
      // A 16x16 at rows [0,RT) x k [kk*16,+16) of the warp's W tile:
      // lane -> row lane%16, col kk*16 + (lane/16)*8.
      ldsm_x4(wa, wbuf + (lane & 15) * LDS + kk * 16 + (lane >> 4) * 8);
      unsigned xb[2];
      ldsm_x2(xb, xbuf + (lane & 7) * LDS + kk * 16 + ((lane >> 3) & 1) * 8);
      mma_16816(acc0, wa, xb);
      if (nacts > 1) {
        ldsm_x2(xb, xbuf + (8 + (lane & 7)) * LDS + kk * 16 + ((lane >> 3) & 1) * 8);
        mma_16816(acc1, wa, xb);
      }
    }
  }

  // ---- cross-warp merge: each warp writes its fp32 partials, warp 0 sums --
  // D frag: lane l holds (row l/4, col (l%4)*2+{0,1}) and (row l/4+8, ...).
  __syncthreads();
  const int c0 = (lane & 3) * 2;
  mg[((warp * RT) + (lane >> 2)) * MA + c0] = acc0[0];
  mg[((warp * RT) + (lane >> 2)) * MA + c0 + 1] = acc0[1];
  mg[((warp * RT) + (lane >> 2) + 8) * MA + c0] = acc0[2];
  mg[((warp * RT) + (lane >> 2) + 8) * MA + c0 + 1] = acc0[3];
  if (nacts > 1) {
    mg[((warp * RT) + (lane >> 2)) * MA + c0 + 8] = acc1[0];
    mg[((warp * RT) + (lane >> 2)) * MA + c0 + 9] = acc1[1];
    mg[((warp * RT) + (lane >> 2) + 8) * MA + c0 + 8] = acc1[2];
    mg[((warp * RT) + (lane >> 2) + 8) * MA + c0 + 9] = acc1[3];
  }
  __syncthreads();
  if (warp != 0) return;
  // warp 0: sum the 4 quarters and store bf16. lane covers (row, act) pairs.
  for (int idx = lane; idx < RT * m; idx += 32) {
    const int r = idx / m, a = idx % m;
    const int row = row0 + r;
    if (row >= out_features) continue;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += mg[(w * RT + r) * MA + a];
    if constexpr (std::is_same_v<Output, bf16>)
      Y[(size_t)a * out_features + row] = __float2bfloat16(s);
    else Y[(size_t)a * out_features + row] = s;
  }
}

extern "C" __global__ __launch_bounds__(NT_) void gemm_skinny_bf16(
    const bf16* __restrict__ W, const bf16* __restrict__ X,
    bf16* __restrict__ Y, int out_features, int in_features,
    long ldw, int m, int tiny) {
    skinny_project(W, X, Y, out_features, in_features, ldw, m, tiny);
}

extern "C" __global__ __launch_bounds__(NT_) void gemm_skinny_bf16_f32(
    const bf16* __restrict__ W, const bf16* __restrict__ X,
    float* __restrict__ Y, int out_features, int in_features,
    long ldw, int m) {
    skinny_project(W, X, Y, out_features, in_features, ldw, m, 0);
}

#undef FD_GUARD_SKINNY

#endif
#endif /* ff-sm80 */

#if !defined(FF_FP16_GEMM_BODY)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define FF_SM75_BF16_ALIAS
#include "../arch/sm75_f16.cuh"
using bf16 = __nv_bfloat16;
#endif

__device__ __forceinline__ bf16 rounded_update(bf16 base, float dot, float scale) {
    const bf16 projected = __float2bfloat16(dot);
    const bf16 scaled = __float2bfloat16(__bfloat162float(projected) * scale);
    return __float2bfloat16(__bfloat162float(base) + __bfloat162float(scaled));
}

// Four 32x32 warp tiles. Each dot traverses K in ascending order, independent of the row count.
template<bool Rounded>
__device__ __forceinline__ void gemm_row_tile(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, int pitch, float alpha, float beta,
    const bf16* __restrict__ bias, int bias_mode) {
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != (out_features + 63) / 64 || gridDim.y != (rows + 63) / 64 ||
        gridDim.z != 1 || rows < 1 || out_features < 1 || in_features < 1 ||
        !W || !X || !Y || pitch < in_features || !(beta == 0.0f || beta == 1.0f) ||
        bias_mode < 0 || bias_mode > 2 || (bias_mode != 0 && !bias)) {
        __trap();
        return;
    }
#if defined(__HIP__)
    constexpr int BK = 32;
    AccFragment acc[2][2] = {};
#else
    constexpr int BK = 64;
    float acc[2][4][4] = {};
#endif
    constexpr int STRIDE = BK + 8;
    __shared__ __align__(16) unsigned short ws[64 * STRIDE];
    __shared__ __align__(16) unsigned short xs[64 * STRIDE];
    const int tid = threadIdx.x;
    const int wave = tid / 32;
    const int lane = tid % 32;
    const int wm = wave / 2;
    const int wn = wave % 2;
    const int out_base = blockIdx.x * 64;
    const int row_base = blockIdx.y * 64;
    const auto* w_u16 = reinterpret_cast<const unsigned short*>(W);
    const auto* x_u16 = reinterpret_cast<const unsigned short*>(X);
    const bool vec_ok = (in_features & 7) == 0 && (pitch & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(W) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(X) & 15) == 0;
    for (int k0 = 0; k0 < in_features; k0 += BK) {
        if (vec_ok && k0 + BK <= in_features) {
            for (int v = tid; v < 64 * (BK / 8); v += 128) {
                const int r = v / (BK / 8);
                const int c8 = v % (BK / 8);
                const int dst = r * STRIDE + c8 * 8;
                const int o = out_base + r;
                const int xr = row_base + r;
                *reinterpret_cast<uint4*>(ws + dst) = o < out_features
                    ? *reinterpret_cast<const uint4*>(w_u16 + (size_t)o * in_features + k0 + c8 * 8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(xs + dst) = xr < rows
                    ? *reinterpret_cast<const uint4*>(x_u16 + (size_t)xr * pitch + k0 + c8 * 8)
                    : make_uint4(0, 0, 0, 0);
            }
        } else {
            for (int cell = tid; cell < 64 * BK; cell += 128) {
                const int r = cell / BK;
                const int c = cell % BK;
                const int k = k0 + c;
                const int o = out_base + r;
                const int xr = row_base + r;
                ws[r * STRIDE + c] = (o < out_features && k < in_features)
                    ? w_u16[(size_t)o * in_features + k] : 0;
                xs[r * STRIDE + c] = (xr < rows && k < in_features)
                    ? x_u16[(size_t)xr * pitch + k] : 0;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kh = 0; kh < BK / 16; ++kh) {
            const int koff = kh * 16;
#if defined(__HIP__)
            Bf16Fragment a[2], b[2];
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const unsigned short* p = ws + (wm * 32 + im * 16 + lane % 16) * STRIDE + koff;
                uint4 lo = *reinterpret_cast<const uint4*>(p);
                uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
                __builtin_memcpy(&a[im], &lo, 16);
                __builtin_memcpy(reinterpret_cast<char*>(&a[im]) + 16, &hi, 16);
            }
#pragma unroll
            for (int in_t = 0; in_t < 2; ++in_t) {
                const unsigned short* p = xs + (wn * 32 + in_t * 16 + lane % 16) * STRIDE + koff;
                uint4 lo = *reinterpret_cast<const uint4*>(p);
                uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
                __builtin_memcpy(&b[in_t], &lo, 16);
                __builtin_memcpy(reinterpret_cast<char*>(&b[in_t]) + 16, &hi, 16);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int in_t = 0; in_t < 2; ++in_t) {
                    acc[im][in_t] =
                        __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[im], b[in_t], acc[im][in_t]);
                }
            }
#else
            unsigned a[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                ldsm_x4(a[i], xs + (wm * 32 + i * 16 + lane % 16) * STRIDE + koff + (lane / 16) * 8);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned b[2];
                ldsm_x2(b, ws + (wn * 32 + j * 8 + lane % 8) * STRIDE + koff + ((lane / 8) % 2) * 8);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
                    mma_1688(acc[i][j], a[i][0], a[i][1], b[0]);
                    mma_1688(acc[i][j], a[i][2], a[i][3], b[1]);
#else
                    mma_16816(acc[i][j], a[i], b);
#endif
                }
            }
#endif
        }
        __syncthreads();
    }
#if defined(__HIP__)
#if defined(__gfx1151__)
    if (Rounded && (out_features & 7) == 0 && (reinterpret_cast<uintptr_t>(Y) & 15) == 0) {
        // Each retired operand tile holds 32 rows of scaled BF16 updates.
        constexpr int pitch_y = 72;
        static_assert(32 * pitch_y <= 64 * STRIDE);
        auto* tile = wn == 0 ? ws : xs;
#pragma unroll
        for (int im = 0; im < 2; ++im) {
#pragma unroll
            for (int in_t = 0; in_t < 2; ++in_t) {
                const int row = in_t * 16 + lane % 16;
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int col = wm * 32 + im * 16 + 2 * g + lane / 16;
                    const bf16 projected = __float2bfloat16(acc[im][in_t][g]);
                    const bf16 scaled = __float2bfloat16(__bfloat162float(projected) * alpha);
                    __builtin_memcpy(tile + row * pitch_y + col, &scaled, sizeof(scaled));
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = i * 16 + tid / 8;
            const int col = (tid % 8) * 8;
            if (row_base + row >= rows || out_base + col >= out_features) continue;
            const auto* src = (row < 32 ? ws : xs) + (row % 32) * pitch_y + col;
            auto* dst = reinterpret_cast<uint4*>(Y + (size_t)(row_base + row) * out_features + out_base + col);
            uint4 values = *dst;
            bf16 base[8], update[8];
            __builtin_memcpy(base, &values, 16);
            __builtin_memcpy(update, src, 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                base[j] = __float2bfloat16(__bfloat162float(base[j]) + __bfloat162float(update[j]));
            }
            __builtin_memcpy(&values, base, 16);
            *dst = values;
        }
        return;
    }
#endif
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in_t = 0; in_t < 2; ++in_t) {
            const int r = row_base + wn * 32 + in_t * 16 + lane % 16;
            if (r < rows) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int o = out_base + wm * 32 + im * 16 + 2 * g + lane / 16;
                    if (o < out_features) {
                        const size_t idx = (size_t)r * out_features + o;
                        if constexpr (Rounded) {
                            Y[idx] = rounded_update(Y[idx], acc[im][in_t][g], alpha);
                        } else {
                            float val = alpha * acc[im][in_t][g];
                            if (beta != 0.0f) val = fmaf(beta, __bfloat162float(Y[idx]), val);
                            if (bias_mode == 1) val += __bfloat162float(bias[o]);
                            bf16 out = __float2bfloat16(val);
                            if (bias_mode == 2) out = __hadd(out, bias[o]);
                            Y[idx] = out;
                        }
                    }
                }
            }
        }
    }
#else
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = row_base + wm * 32 + i * 8 + lane / 4;
        if (row >= rows) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = out_base + wn * 32 + j * 8 + (lane % 4) * 2;
            if (col >= out_features) continue;
            const size_t idx = (size_t)row * out_features + col;
            const float* d = acc[i / 2][j] + (i % 2) * 2;
            auto* dst = reinterpret_cast<__nv_bfloat162*>(Y + idx);
            auto pair = *dst;
            pair.x = rounded_update(pair.x, d[0], alpha);
            pair.y = rounded_update(pair.y, d[1], alpha);
            *dst = pair;
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(128) void gemm_rounded_update(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, int pitch, float scale) {
    gemm_row_tile<true>(W, X, Y, rows, out_features, in_features, pitch, scale, 1.0f, nullptr, 0);
}

#if !defined(__HIP__)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ bf16 rounded_scaled_dot(float dot, float scale) {
    const bf16 projected = __float2bfloat16(dot);
    return __float2bfloat16(__bfloat162float(projected) * scale);
}

__device__ __forceinline__ uint32_t rounded_add_bf16x2(uint32_t base_u32, uint32_t scaled_u32) {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&base_u32);
    const __nv_bfloat162 s = *reinterpret_cast<const __nv_bfloat162*>(&scaled_u32);
    __nv_bfloat162 o;
    o.x = __float2bfloat16(__bfloat162float(b.x) + __bfloat162float(s.x));
    o.y = __float2bfloat16(__bfloat162float(b.y) + __bfloat162float(s.y));
    return *reinterpret_cast<const uint32_t*>(&o);
}

__device__ __forceinline__ uint4 rounded_add_u4(uint4 b, uint4 s) {
    return make_uint4(
        rounded_add_bf16x2(b.x, s.x),
        rounded_add_bf16x2(b.y, s.y),
        rounded_add_bf16x2(b.z, s.z),
        rounded_add_bf16x2(b.w, s.w));
}

__device__ __forceinline__ uint4 load_y_u4_cs(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void store_y_u4_cs(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ int rounded_swz8(int row, int c8) {
    return c8 ^ (row & 7);
}

// 64x128 two-stage cp.async MMA tile with shared-staged 128-bit coalesced Y update.
// Traverses K in ascending 16-wide mma_16816 slices and preserves rounded_update rounding.
template <bool HoistCs, bool Gate = false, bool Qkv = false>
__device__ __forceinline__ void gemm_rounded_update_tile_64x128(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, int pitch, float scale,
    bf16* output = nullptr, const bf16* norm = nullptr, const bf16* table = nullptr,
    int rotary = 0, float eps = 0.f) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int THREADS = 256;
    constexpr int X_STAGE = BM * BK;
    constexpr int W_STAGE = BN * BK;
    constexpr int W_BASE = 2 * X_STAGE;
    constexpr int E_STRIDE = BN + 8;

    if (blockDim.x != THREADS || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != (out_features + BN - 1) / BN ||
        gridDim.y != (rows + BM - 1) / BM || gridDim.z != (Qkv ? 3 : 1) ||
        rows < 1 || out_features < 2 || (out_features & 1) != 0 ||
        in_features < 8 || (in_features & 7) != 0 || pitch < in_features ||
        (pitch & 7) != 0 || !W || !X || !Y ||
        (((uintptr_t)W | (uintptr_t)X) & 15u) != 0u ||
        ((uintptr_t)Y & 3u) != 0u ||
        ((Gate || Qkv) && ((out_features % BN) || !output || (((uintptr_t)Y | (uintptr_t)output) & 15u))) ||
        (Qkv && (!norm || !table || rotary <= 0 || rotary > BN || rotary % 16 ||
                 (((uintptr_t)norm | (uintptr_t)table) & 15u)))) {
        __trap();
        return;
    }

    const int row_base = static_cast<int>(blockIdx.y) * BM;
    const int out_base = static_cast<int>(blockIdx.x) * (Gate ? BN / 2 : BN);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 2;
    const int wn = wave & 3;

    __shared__ __align__(16) unsigned short smem[2 * (X_STAGE + W_STAGE)];
    const auto* w_u16 = reinterpret_cast<const unsigned short*>(W);
    const auto* x_u16 = reinterpret_cast<const unsigned short*>(X);

    uint4 base[4];
    if constexpr (Gate || Qkv) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = row_base + (Gate ? tid / 8 + (i / 2) * 32 : tid / 16 + i * 16);
            const int c = out_base + (Gate ? tid % 8 * 8 + (i % 2) * (out_features / 2) : tid % 16 * 8);
            base[i] = r < rows ? load_y_u4_cs(reinterpret_cast<const uint4*>(Y + (size_t)r * out_features + c))
                               : make_uint4(0, 0, 0, 0);
        }
    }

    auto load_stage = [&](int stage, int k0) {
        unsigned short* xs = smem + (stage ? X_STAGE : 0);
        unsigned short* ws = smem + W_BASE + (stage ? W_STAGE : 0);
#pragma unroll
        for (int v = tid; v < BM * 8; v += THREADS) {
            const int r = v >> 3;
            const int c8 = v & 7;
            const int xr = row_base + r;
            const int k = k0 + (c8 << 3);
            const bool ok = (xr < rows) && (k < in_features);
            const unsigned short* src = ok ? (x_u16 + (size_t)xr * pitch + k) : x_u16;
            ff_async_ldm::cp16(xs + (r * 8 + rounded_swz8(r, c8)) * 8, src, ok ? 16 : 0);
        }
#pragma unroll
        for (int v = tid; v < BN * 8; v += THREADS) {
            const int r = v >> 3;
            const int c8 = v & 7;
            const int o = out_base + (Gate ? r % 64 + (r / 64) * (out_features / 2) : r);
            const int k = k0 + (c8 << 3);
            const bool ok = (o < out_features) && (k < in_features);
            const unsigned short* src = ok ? (w_u16 + (size_t)o * in_features + k) : w_u16;
            ff_async_ldm::cp16(ws + (r * 8 + rounded_swz8(r, c8)) * 8, src, ok ? 16 : 0);
        }
        ff_async_ldm::cp_commit();
    };

    float acc[2][4][4] = {};
    const int n_tiles = (in_features + BK - 1) / BK;

    load_stage(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < n_tiles) {
            load_stage(cur ^ 1, (kt + 1) * BK);
            ff_async_ldm::cp_wait<1>();
        } else {
            ff_async_ldm::cp_wait<0>();
        }
        __syncthreads();

        const unsigned short* xs = smem + (cur ? X_STAGE : 0);
        const unsigned short* ws = smem + W_BASE + (cur ? W_STAGE : 0);
#pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a[2][4];
            const int x_c8 = (kh << 1) + (lane >> 4);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int xr = wm * 32 + mi * 16 + (lane & 15);
                ldsm_x4(a[mi], xs + (xr * 8 + rounded_swz8(xr, x_c8)) * 8);
            }
            const int w_c8 = (kh << 1) + ((lane >> 3) & 1);
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                unsigned b[2];
                const int wr = wn * 32 + nj * 8 + (lane & 7);
                ldsm_x2(b, ws + (wr * 8 + rounded_swz8(wr, w_c8)) * 8);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_16816(acc[mi][nj], a[mi], b);
                }
            }
        }
        if (kt + 2 < n_tiles) {
            __syncthreads();
        }
    }

    __syncthreads();
    auto* es = reinterpret_cast<bf16*>(smem);
    const int l_row = lane >> 2;
    const int l_col2 = (lane & 3) << 1;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = wm * 32 + mi * 16 + l_row;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int c = wn * 32 + nj * 8 + l_col2;
            const float* d = acc[mi][nj];
            __nv_bfloat162 p0;
            p0.x = rounded_scaled_dot(d[0], scale);
            p0.y = rounded_scaled_dot(d[1], scale);
            *reinterpret_cast<__nv_bfloat162*>(es + r0 * E_STRIDE + c) = p0;
            __nv_bfloat162 p1;
            p1.x = rounded_scaled_dot(d[2], scale);
            p1.y = rounded_scaled_dot(d[3], scale);
            *reinterpret_cast<__nv_bfloat162*>(es + r1 * E_STRIDE + c) = p1;
        }
    }
    __syncthreads();

    union Pack { uint4 u; unsigned w[4]; bf16 v[8]; };
    auto read8 = [](const bf16* p) { return *reinterpret_cast<const uint4*>(p); };
    if constexpr (Gate) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = tid / 8 + i * 32, c = tid % 8 * 8;
            if (row_base + r >= rows) continue;
            const bf16* p = es + r * E_STRIDE + c;
            Pack g{rounded_add_u4(base[2*i], read8(p))}, u{rounded_add_u4(base[2*i+1], read8(p + 64))};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float h = __bfloat162float(u.v[j]);
                g.v[j] = __hmul(__float2bfloat16(h / (1.f + expf(-h))), g.v[j]);
            }
            *reinterpret_cast<uint4*>(output + (size_t)(row_base + r) * (out_features / 2) + out_base + c) = g.u;
        }
        return;
    }
    if constexpr (Qkv) {
        const int c = tid % 16 * 8, half = rotary / 2;
        const Pack gamma{read8(norm + c)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = tid / 16 + i * 16, row = row_base + r;
            Pack v{rounded_add_u4(base[i], read8(es + r * E_STRIDE + c))};
            if (blockIdx.z != 2) {
                float sum = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float x = __bfloat162float(v.v[j]);
                    sum += x * x;
                }
#pragma unroll
                for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
                const float inv = rsqrtf(sum / BN + eps);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    v.v[j] = __float2bfloat16((__bfloat162float(v.v[j]) * inv) * __bfloat162float(gamma.v[j]));
                const int other = c < half ? c + half : (c < rotary ? c - half : c);
                Pack peer{};
#pragma unroll
                for (int j = 0; j < 4; ++j) peer.w[j] = __shfl_sync(0xffffffff, v.w[j], other / 8, 16);
                if (row < rows && c < rotary) {
                    const bf16* p = table + (size_t)row * rotary + (c < half ? c : c - half);
                    const Pack co{read8(p)}, si{read8(p + half)};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        bf16 lo, hi;
                        rotary_pair(c < half ? v.v[j] : peer.v[j], c < half ? peer.v[j] : v.v[j],
                                    co.v[j], si.v[j], &lo, &hi);
                        v.v[j] = c < half ? lo : hi;
                    }
                }
            }
            // Q is row-major in place. K and V are head-major.
            const size_t dst = blockIdx.z ? (size_t)out_base * rows + (size_t)row * BN
                                          : (size_t)row * out_features + out_base;
            if (row < rows) *reinterpret_cast<uint4*>((blockIdx.z ? output : Y) + dst + c) = v.u;
        }
        return;
    }

    const bool full_n = (out_base + BN <= out_features);
    const bool vec_y = ((out_features & 7) == 0) && (((uintptr_t)Y & 15u) == 0u);
    if (full_n && vec_y) {
        const int c = (tid & 15) * 8;
        const int r_base = tid >> 4;
        if constexpr (HoistCs) {
            if (row_base + BM <= rows) {
                uint4 bv[4];
                uint4 sv[4];
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int r = r_base + it * 16;
                    const auto* dst = reinterpret_cast<const uint4*>(
                        Y + (size_t)(row_base + r) * out_features + out_base + c);
                    bv[it] = load_y_u4_cs(dst);
                    sv[it] = *reinterpret_cast<const uint4*>(es + r * E_STRIDE + c);
                }
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int r = r_base + it * 16;
                    auto* dst = reinterpret_cast<uint4*>(
                        Y + (size_t)(row_base + r) * out_features + out_base + c);
                    store_y_u4_cs(dst, rounded_add_u4(bv[it], sv[it]));
                }
            } else {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int r = r_base + it * 16;
                    const int row = row_base + r;
                    if (row >= rows) continue;
                    auto* dst = reinterpret_cast<uint4*>(
                        Y + (size_t)row * out_features + out_base + c);
                    const uint4 bv = load_y_u4_cs(dst);
                    const uint4 sv = *reinterpret_cast<const uint4*>(es + r * E_STRIDE + c);
                    store_y_u4_cs(dst, rounded_add_u4(bv, sv));
                }
            }
        } else {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r = r_base + it * 16;
                const int row = row_base + r;
                if (row >= rows) continue;
                auto* dst = reinterpret_cast<uint4*>(
                    Y + (size_t)row * out_features + out_base + c);
                const uint4 bv = *dst;
                const uint4 sv = *reinterpret_cast<const uint4*>(es + r * E_STRIDE + c);
                *dst = rounded_add_u4(bv, sv);
            }
        }
    } else {
        constexpr int PAIRS_PER_ROW = BN / 2;
        constexpr int TOTAL_PAIRS = BM * PAIRS_PER_ROW;
        for (int p = tid; p < TOTAL_PAIRS; p += THREADS) {
            const int r = p / PAIRS_PER_ROW;
            const int row = row_base + r;
            const int c = (p % PAIRS_PER_ROW) * 2;
            const int col = out_base + c;
            if (row >= rows || col >= out_features) continue;
            const uint32_t sv = *reinterpret_cast<const uint32_t*>(es + r * E_STRIDE + c);
            auto* dst = reinterpret_cast<uint32_t*>(Y + (size_t)row * out_features + col);
            *dst = rounded_add_bf16x2(*dst, sv);
        }
    }
}
extern "C" __global__ __launch_bounds__(256, 2) void rounded_update_silu_mul(
    const bf16* w, const bf16* x, bf16* y, int rows, int width, int rank, float scale, bf16* out) {
    gemm_rounded_update_tile_64x128<true, true>(w, x, y, rows, width, rank, rank, scale, out);
}

extern "C" __global__ __launch_bounds__(256, 2) void rounded_update_rms_rotary_qkv(
    const bf16* qw, const bf16* kw, const bf16* vw, const bf16* x,
    bf16* q, bf16* k, bf16* v, bf16* ko, bf16* vo, const bf16* qn, const bf16* kn,
    const bf16* table, int rows, int width, int rank, float scale, int rotary, float eps) {
    const int z = blockIdx.z;
    gemm_rounded_update_tile_64x128<true, false, true>(
        z == 0 ? qw : (z == 1 ? kw : vw), x + z * rank, z == 0 ? q : (z == 1 ? k : v),
        rows, width, rank, 3 * rank, scale, z == 2 ? vo : ko, z == 0 ? qn : kn, table, rotary, eps);
}
#endif

extern "C" __global__ __launch_bounds__(256, 2) void gemm_rounded_update_64x128(
    const bf16* __restrict__ W, const bf16* __restrict__ X, bf16* __restrict__ Y,
    int rows, int out_features, int in_features, int pitch, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kHoistCs = (__CUDA_ARCH__ < 1200);
    gemm_rounded_update_tile_64x128<kHoistCs>(
        W, X, Y, rows, out_features, in_features, pitch, scale);
#else
    (void)W;
    (void)X;
    (void)Y;
    (void)rows;
    (void)out_features;
    (void)in_features;
    (void)pitch;
    (void)scale;
    __trap();
#endif
}
#endif
#endif
