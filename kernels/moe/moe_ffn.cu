// BF16 routed and shared contributions: legacy rows1..8, invariant rows1..16; caller-owned done bits.
// gate_up: grid(ceil(I/32),rows,K+1), block256, smem=H*2; down: grid(ceil(H/16),rows,K+1), block128.
// Active assignments require valid slots, matching generations and distinct expert ids.
// Expert row pointers and shared weights are 16-byte aligned.
#if !defined(__HIP__)
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp8.h>
#include "../arch/async_copy_ldmatrix.cuh"
#endif
#include "../quant/q38_contract.cuh"
#include "moe_word.cuh"

using bf16 = __nv_bfloat16;

constexpr int LANES = 8;    // lanes cooperating on one dot product
constexpr int GU_ROWS = 32;  // gate/up output rows per block
constexpr int GU_NT = LANES * GU_ROWS;
constexpr int DN_ROWS = 16;  // down output rows per block
constexpr int DN_NT = LANES * DN_ROWS;

#define FD_GUARD_MOE_GATE_UP do {                                                  \
  if (blockDim.x != GU_NT || gridDim.y != rows ||                                  \
      (gridDim.z != top_k + 1 && gridDim.z != top_k) ||                            \
      rows < 1 || rows > 8 || top_k < 0 || gridDim.z < 1 ||                        \
      (hidden & 7) != 0 || inter < 1 || shared_inter < 1 ||                        \
      (shared_inter & 7) != 0)                                                     \
    __trap();                                                                      \
} while (0)

#define FD_GUARD_MOE_DOWN do {                                                     \
  if (blockDim.x != DN_NT || gridDim.y != rows ||                                  \
      (gridDim.z != top_k + 1 && gridDim.z != top_k) ||                            \
      rows < 1 || rows > 8 || top_k < 0 || gridDim.z < 1 ||                        \
      (inter & 7) != 0 || (shared_inter & 7) != 0)                                 \
    __trap();                                                                      \
} while (0)

template<bool WeightHalf, bool ActHalf = WeightHalf>
__device__ __forceinline__ float moe_dot8(uint4 w, uint4 a) {
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w);
  const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a);
  float s = 0.0f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 wf = MoeWord<WeightHalf>::pair(wp[q]);
    const float2 af = MoeWord<ActHalf>::pair(ap[q]);
    s = fmaf(wf.x, af.x, s);
    s = fmaf(wf.y, af.y, s);
  }
  return s;
}

// Sum one 8-lane group; the reduced value lands in lane 0 of the group.
__device__ __forceinline__ float moe_group_sum(float v) {
#pragma unroll
  for (int off = LANES / 2; off > 0; off >>= 1)
    v += __shfl_down_sync(FF_WARP_MASK, v, off, LANES);
  return v;
}

__device__ __forceinline__ float moe_silu(float v) { return v / (1.0f + expf(-v)); }

#if !defined(__HIP__)
extern "C" __global__ void moe_convert_peer_words(bf16* words, uint64_t count, int to_half) {
  if ((unsigned)to_half > 1u || blockDim.y != 1 || blockDim.z != 1 ||
      gridDim.y != 1 || gridDim.z != 1) { __trap(); return; }
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += uint64_t(gridDim.x) * blockDim.x) {
    if (to_half) {
      const float value = __bfloat162float(words[i]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
      words[i] = ff_f16_from_f32<bf16>(value);
#else
      if (!(fabsf(value) <= 65504.0f))
        __assert_fail("peer expert activation exceeds finite FP16 range", __FILE__, __LINE__, __func__);
      words[i] = __ushort_as_bfloat16(__half_as_ushort(__float2half_rn(value)));
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
      const float value = ff_f32_from_f16(words[i]);
      ff_fp16_store_check(value);
#else
      const float value = __half2float(__ushort_as_half(__bfloat16_as_ushort(words[i])));
      if (!isfinite(value)) __trap();
#endif
      words[i] = __float2bfloat16_rn(value);
    }
  }
}
#endif

// Native FP8 slots contain gate/up/down E4M3 codes followed by BF16 channel scales.
__device__ __forceinline__ uint4 moe_dequant8(uint2 codes, float scale) {
  uint4 w;
  const unsigned char* in = reinterpret_cast<const unsigned char*>(&codes);
  unsigned short* out = reinterpret_cast<unsigned short*>(&w);
#pragma unroll
  for (int b = 0; b < 8; ++b)
    out[b] = __bfloat16_as_ushort(
        MoeWord<true>::store(e4m3_decode(in[b]) * scale));
  return w;
}

template <bool FP8>
__device__ __forceinline__ uint4 moe_load8(const bf16* base, const unsigned char* codes,
                                         float scale, int v) {
  if constexpr (FP8) {
    if (codes) return moe_dequant8(reinterpret_cast<const uint2*>(codes)[v], scale);
  }
  return reinterpret_cast<const uint4*>(base)[v];
}

// Sixteen scalar FMA lanes, paired in ascending 1/2/4/8 order.
__device__ __forceinline__ float moe_pairwise16(float sum, int tid) {
  const auto mask = (FF_WARP_MASK & 0xffffu) << (tid & 16);
  for (int step = 1; step < 16; step *= 2)
    sum = __fadd_rn(sum, __shfl_down_sync(mask, sum, step, 16));
  return sum;
}

template<bool FP8>
__device__ __forceinline__ float moe_load1(const bf16* weight,
    const unsigned char* codes, float scale, int col) {
  if constexpr (FP8) {
    if (codes) return MoeWord<true>::read(MoeWord<true>::store(e4m3_decode(codes[col]) * scale));
  }
  return __bfloat162float(weight[col]);
}

template <bool FP8, bool INVARIANT = false, class Word>
__device__ __forceinline__ void moe_gate_up(
    const bf16* __restrict__ x, const int* __restrict__ ids,
    const unsigned* __restrict__ active,
    const Word* const* __restrict__ slots_gate_up,
    const unsigned* __restrict__ slot_valid,
    const unsigned long long* __restrict__ slot_generation,
    const unsigned long long* __restrict__ assignment_gen,
    const bf16* __restrict__ shared_gate, const bf16* __restrict__ shared_up,
    bf16* __restrict__ h, bf16* __restrict__ h_shared,
    int rows, int experts, int top_k, int hidden, int inter, int shared_inter,
    int rounding_once) {
  if ((unsigned)rounding_once > 1u) __trap();
  constexpr int lanes = INVARIANT ? 16 : LANES;
  if constexpr (INVARIANT) {
    const bool shared = gridDim.z == top_k + 1;
    if (blockDim.x != GU_NT || gridDim.y != rows ||
        (gridDim.z != top_k && !shared) ||
        rows < 1 || rows > 16 || top_k < (shared ? 0 : 1) || (hidden & 7) != 0 || inter < 1 ||
        (shared && (shared_inter < 1 || (shared_inter & 7) != 0)))
      __trap();
  } else {
    FD_GUARD_MOE_GATE_UP;
  }
  const int r = blockIdx.y;
  const int seg = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & (lanes - 1);
  const int j = blockIdx.x * (GU_NT / lanes) + (tid / lanes);
  const int nvec = hidden >> 3;
  const int out_inter = seg == top_k ? shared_inter : inter;
  const bool live_seg = seg >= top_k || active[(size_t)r * top_k + seg] != 0u;

  extern __shared__ __align__(16) bf16 xs[];
  {
    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)r * hidden);
    uint4* dst = reinterpret_cast<uint4*>(xs);
    for (int v = tid; v < nvec; v += GU_NT) dst[v] = src[v];
  }
  __syncthreads();
  const uint4* xq = reinterpret_cast<const uint4*>(xs);

  const bf16* gate_base = shared_gate;
  const bf16* up_base = shared_up;
  const unsigned char* codes = nullptr;
  // Active router choices have distinct expert ids.
  if (seg == 0 && blockIdx.x == 0 && tid == 0) {
    for (int c0 = 0; c0 < top_k; ++c0) {
      if (active[(size_t)r * top_k + c0] == 0u) continue;
      for (int c1 = c0 + 1; c1 < top_k; ++c1) {
        if (active[(size_t)r * top_k + c1] == 0u) continue;
        if (ids[(size_t)r * top_k + c0] == ids[(size_t)r * top_k + c1]) __trap();
      }
    }
  }
  if (live_seg && seg < top_k) {
    const int e = ids[(size_t)r * top_k + seg];
    if ((unsigned)e >= (unsigned)experts || slot_valid[e] == 0u ||
        slot_generation[e] != assignment_gen[(size_t)r * top_k + seg])
      __trap();
    const Word* gu = slots_gate_up[e];
    if ((reinterpret_cast<unsigned long long>(gu) & 15) != 0) __trap();
    if constexpr (FP8) {
      codes = gu;
    } else {
    gate_base = gu;
    up_base = gu + (size_t)inter * hidden;
    }
  }

  float accg = 0.0f;
  float accu = 0.0f;
  if (j < out_inter && live_seg) {
    float gs = 0.0f, us = 0.0f;
    const unsigned char* gc = nullptr;
    const unsigned char* uc = nullptr;
    if constexpr (FP8) {
      if (codes) {
        const bf16* scales = reinterpret_cast<const bf16*>(codes + (size_t)3 * inter * hidden);
        gs = __bfloat162float(scales[j]);
        us = __bfloat162float(scales[inter + j]);
        gc = codes + (size_t)j * hidden;
        uc = codes + (size_t)(inter + j) * hidden;
      }
    }
    const bf16* gv = gate_base + (size_t)j * hidden;
    const bf16* uv = up_base + (size_t)j * hidden;
    if constexpr (INVARIANT) {
      for (int col = lane; col < hidden; col += 16) {
        const float a = MoeWord<FP8>::read(xs[col]);
        accg = __fmaf_rn(a, moe_load1<FP8>(gv, gc, gs, col), accg);
        accu = __fmaf_rn(a, moe_load1<FP8>(uv, uc, us, col), accu);
      }
    } else {
#pragma unroll 4
      for (int v = lane; v < nvec; v += LANES) {
        if constexpr (MoeWord<FP8>::physical_fp16) {
          if (!codes) {
            accg += moe_dot8<false, true>(reinterpret_cast<const uint4*>(gv)[v], xq[v]);
            accu += moe_dot8<false, true>(reinterpret_cast<const uint4*>(uv)[v], xq[v]);
            continue;
          }
        }
        accg += moe_dot8<FP8>(moe_load8<FP8>(gv, gc, gs, v), xq[v]);
        accu += moe_dot8<FP8>(moe_load8<FP8>(uv, uc, us, v), xq[v]);
      }
    }
  }
  accg = INVARIANT ? moe_pairwise16(accg, tid) : moe_group_sum(accg);
  accu = INVARIANT ? moe_pairwise16(accu, tid) : moe_group_sum(accu);
  if (lane == 0 && j < out_inter && live_seg) {
    const float g = MoeWord<FP8>::read(MoeWord<FP8>::store(accg));
    const float u = MoeWord<FP8>::read(MoeWord<FP8>::store(accu));
    const float activation = INVARIANT && !rounding_once
        ? __fmul_rn(g, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g))))
        : moe_silu(g);
    bf16* out = seg == top_k ? h_shared + (size_t)r * shared_inter
                             : h + ((size_t)r * top_k + seg) * inter;
    out[j] = rounding_once
        ? MoeWord<FP8>::store(activation * u)
        : MoeWord<FP8>::store(MoeWord<FP8>::read(MoeWord<FP8>::store(activation)) * u);
  }
}

template <bool FP8, bool INVARIANT = false, class Word>
__device__ __forceinline__ void moe_down(
    const bf16* __restrict__ h, const bf16* __restrict__ h_shared,
    const int* __restrict__ ids, const unsigned* __restrict__ active,
    const bf16* __restrict__ weights,
    const Word* const* __restrict__ slots_down,
    const unsigned* __restrict__ slot_valid,
    const unsigned long long* __restrict__ slot_generation,
    const unsigned long long* __restrict__ assignment_gen,
    const bf16* __restrict__ shared_down,
    bf16* __restrict__ contributions, bf16* __restrict__ shared_out,
    unsigned* __restrict__ done,
    int rows, int experts, int top_k, int hidden, int inter, int shared_inter,
    int routed_weight_fp32) {
  if ((unsigned)routed_weight_fp32 > 1u) __trap();
  constexpr int lanes = INVARIANT ? 16 : LANES;
  if constexpr (INVARIANT) {
    const bool shared = gridDim.z == top_k + 1;
    if (blockDim.x != DN_NT || gridDim.y != rows ||
        (gridDim.z != top_k && !shared) ||
        rows < 1 || rows > 16 || top_k < (shared ? 0 : 1) || (inter & 7) != 0 ||
        (shared && (shared_inter < 1 || (shared_inter & 7) != 0)))
      __trap();
  } else {
    FD_GUARD_MOE_DOWN;
  }
  const int r = blockIdx.y;
  const int seg = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & (lanes - 1);
  const int d = blockIdx.x * (DN_NT / lanes) + (tid / lanes);
  const bool routed = seg < top_k;
  const bool live = !routed || active[(size_t)r * top_k + seg] != 0u;
  const int row_inter = routed ? inter : shared_inter;
  const int ivec = row_inter >> 3;
  const bf16* wrow = shared_down;
  const unsigned char* codes = nullptr;
  float wk = 0.0f;
  if (routed && live) {
    const int e = ids[(size_t)r * top_k + seg];
    if ((unsigned)e >= (unsigned)experts || slot_valid[e] == 0u ||
        slot_generation[e] != assignment_gen[(size_t)r * top_k + seg])
      __trap();
    const Word* slot = slots_down[e];
    if ((reinterpret_cast<unsigned long long>(slot) & 15) != 0) __trap();
    if constexpr (FP8) {
      codes = slot;
    } else {
      wrow = slot;
    }
    wk = __bfloat162float(weights[(size_t)r * top_k + seg]);
    if (blockIdx.x == 0 && tid == 0) {
      const size_t a = (size_t)r * top_k + seg;
      if (done[a] != 0u) __trap();
      done[a] = 1u;
    }
  }
  const bf16* hrow = routed
      ? h + ((size_t)r * top_k + seg) * inter
      : h_shared + (size_t)r * shared_inter;
  float acc = 0.0f;
  if (d < hidden && live) {
    float scale = 0.0f;
    const unsigned char* wc = nullptr;
    if constexpr (FP8) {
      if (codes) {
        const bf16* scales = reinterpret_cast<const bf16*>(codes + (size_t)3 * inter * hidden);
        scale = __bfloat162float(scales[2 * inter + d]);
        wc = codes + (size_t)2 * inter * hidden + (size_t)d * inter;
      }
    }
    const bf16* wv = wrow + (size_t)d * row_inter;
    const uint4* hv = reinterpret_cast<const uint4*>(hrow);
    if constexpr (INVARIANT) {
      for (int col = lane; col < row_inter; col += 16)
        acc = __fmaf_rn(MoeWord<FP8>::read(hrow[col]),
                       moe_load1<FP8>(wv, wc, scale, col), acc);
    } else {
#pragma unroll 4
      for (int v = lane; v < ivec; v += LANES) {
        if constexpr (MoeWord<FP8>::physical_fp16) {
          if (!codes) {
            acc += moe_dot8<false, true>(reinterpret_cast<const uint4*>(wv)[v], hv[v]);
            continue;
          }
        }
        acc += moe_dot8<FP8>(moe_load8<FP8>(wv, wc, scale, v), hv[v]);
      }
    }
  }
  acc = INVARIANT ? moe_pairwise16(acc, tid) : moe_group_sum(acc);
  if (lane == 0 && d < hidden && live) {
    bf16* out = routed ? contributions + ((size_t)r * top_k + seg) * (size_t)hidden
                       : shared_out + (size_t)r * (size_t)hidden;
    out[d] = routed
        ? MoeWord<FP8>::store(routed_weight_fp32
                               ? acc * wk
                               : MoeWord<FP8>::read(MoeWord<FP8>::store(acc)) * wk)
        : MoeWord<FP8>::store(MoeWord<FP8>::read(MoeWord<FP8>::store(acc)));
  }
}

extern "C" __global__ void __launch_bounds__(GU_NT) moe_ffn_gate_up(
    const bf16* __restrict__ x, const int* __restrict__ ids,
    const unsigned* __restrict__ active,
    const bf16* const* __restrict__ slots_gate_up,
    const unsigned* __restrict__ slot_valid,
    const unsigned long long* __restrict__ slot_generation,
    const unsigned long long* __restrict__ assignment_gen,
    const bf16* __restrict__ shared_gate, const bf16* __restrict__ shared_up,
    bf16* __restrict__ h, bf16* __restrict__ h_shared,
    int rows, int experts, int top_k, int hidden, int inter, int shared_inter,
    int rounding_once) {
  moe_gate_up<false>(x, ids, active, slots_gate_up, slot_valid, slot_generation, assignment_gen, shared_gate, shared_up, h, h_shared, rows, experts, top_k, hidden, inter, shared_inter, rounding_once);
}

extern "C" __global__ void __launch_bounds__(GU_NT) moe_ffn_gate_up_w8a16(
    const bf16* __restrict__ x, const int* __restrict__ ids,
    const unsigned* __restrict__ active,
    const unsigned char* const* __restrict__ slots_gate_up,
    const unsigned* __restrict__ slot_valid,
    const unsigned long long* __restrict__ slot_generation,
    const unsigned long long* __restrict__ assignment_gen,
    const bf16* __restrict__ shared_gate, const bf16* __restrict__ shared_up,
    bf16* __restrict__ h, bf16* __restrict__ h_shared,
    int rows, int experts, int top_k, int hidden, int inter, int shared_inter,
    int rounding_once) {
  moe_gate_up<true>(x, ids, active, slots_gate_up, slot_valid, slot_generation, assignment_gen, shared_gate, shared_up, h, h_shared, rows, experts, top_k, hidden, inter, shared_inter, rounding_once);
}

extern "C" __global__ void __launch_bounds__(DN_NT) moe_ffn_down(
    const bf16* __restrict__ h, const bf16* __restrict__ h_shared,
    const int* __restrict__ ids, const unsigned* __restrict__ active,
    const bf16* __restrict__ weights,
    const bf16* const* __restrict__ slots_down,
    const unsigned* __restrict__ slot_valid,
    const unsigned long long* __restrict__ slot_generation,
    const unsigned long long* __restrict__ assignment_gen,
    const bf16* __restrict__ shared_down,
    bf16* __restrict__ contributions, bf16* __restrict__ shared_out,
    unsigned* __restrict__ done,
    int rows, int experts, int top_k, int hidden, int inter, int shared_inter,
    int routed_weight_fp32) {
  moe_down<false>(h, h_shared, ids, active, weights, slots_down, slot_valid, slot_generation, assignment_gen, shared_down, contributions, shared_out, done, rows, experts, top_k, hidden, inter, shared_inter, routed_weight_fp32);
}

extern "C" __global__ void __launch_bounds__(DN_NT) moe_ffn_down_w8a16(
    const bf16* __restrict__ h, const bf16* __restrict__ h_shared,
    const int* __restrict__ ids, const unsigned* __restrict__ active,
    const bf16* __restrict__ weights,
    const unsigned char* const* __restrict__ slots_down,
    const unsigned* __restrict__ slot_valid,
    const unsigned long long* __restrict__ slot_generation,
    const unsigned long long* __restrict__ assignment_gen,
    const bf16* __restrict__ shared_down,
    bf16* __restrict__ contributions, bf16* __restrict__ shared_out,
    unsigned* __restrict__ done,
    int rows, int experts, int top_k, int hidden, int inter, int shared_inter,
    int routed_weight_fp32) {
  moe_down<true>(h, h_shared, ids, active, weights, slots_down, slot_valid, slot_generation, assignment_gen, shared_down, contributions, shared_out, done, rows, experts, top_k, hidden, inter, shared_inter, routed_weight_fp32);
}

#define MOE_INVARIANT_GU(NAME, WORD, FP8) \
extern "C" __global__ void __launch_bounds__(GU_NT) NAME( \
    const bf16* x, const int* ids, const unsigned* active, \
    const WORD* const* slots, const unsigned* valid, \
    const unsigned long long* generation, const unsigned long long* assigned, \
    const bf16* shared_gate, const bf16* shared_up, bf16* h, bf16* hs, \
    int rows, int experts, int top_k, int hidden, int inter, int shared_inter, \
    int rounding_once) { \
  moe_gate_up<FP8, true>(x, ids, active, slots, valid, generation, assigned, \
      shared_gate, shared_up, h, hs, rows, experts, top_k, hidden, inter, \
      shared_inter, rounding_once); \
}
#define MOE_INVARIANT_DOWN(NAME, WORD, FP8) \
extern "C" __global__ void __launch_bounds__(DN_NT) NAME( \
    const bf16* h, const bf16* hs, const int* ids, const unsigned* active, \
    const bf16* weights, const WORD* const* slots, const unsigned* valid, \
    const unsigned long long* generation, const unsigned long long* assigned, \
    const bf16* shared_down, bf16* contributions, bf16* shared_out, unsigned* done, \
    int rows, int experts, int top_k, int hidden, int inter, int shared_inter, \
    int routed_weight_fp32) { \
  moe_down<FP8, true>(h, hs, ids, active, weights, slots, valid, generation, assigned, \
      shared_down, contributions, shared_out, done, rows, experts, top_k, hidden, inter, \
      shared_inter, routed_weight_fp32); \
}
MOE_INVARIANT_GU(moe_ffn_gate_up_lane16, bf16, false)
MOE_INVARIANT_DOWN(moe_ffn_down_lane16, bf16, false)
MOE_INVARIANT_GU(moe_ffn_gate_up_w8a16_lane16, unsigned char, true)
MOE_INVARIANT_DOWN(moe_ffn_down_w8a16_lane16, unsigned char, true)
#undef MOE_INVARIANT_GU
#undef MOE_INVARIANT_DOWN

#undef FD_GUARD_MOE_GATE_UP
#undef FD_GUARD_MOE_DOWN

// ---------------------------------------------------------------------------
// W4A8 routed experts: E2M1 weights with one E8M0 scale per 32 elements of
// each row, E4M3 activations with one E8M0 scale per 32 elements along K.
// The packed byte at column j carries the element 2j in its low nibble and
// the element 2j+1 in its high nibble; the E2M1 code is one sign bit, two
// exponent bits and one mantissa bit.
// Semantics per the DeepSeek-V4.1-Flash model definition (publisher
// inference/model.py Expert.forward, kernel.py act_quant and fp4_gemm):
//   - the activation is quantized dynamically: the amax over 32 elements is
//     floored at 1e-4, the E8M0 scale is 2^ceil(log2(amax/448)) and the codes
//     are E4M3 round-to-nearest-even;
//   - the 32-element dot is scaled by the activation and the weight scale
//     outside the dot;
//   - the gate branch is clamped from above, the up branch on both sides, the
//     SiLU stays in FP32 and multiplies the up branch in FP32;
//   - the routed weight multiplies that FP32 product and the result takes one
//     BF16 cast, which is the down-input row.
// act quant: grid(ceil(groups/8)), block256, smem=0.
// gate_up: grid(ceil(I/8)), block256, smem=K+K/32; down: grid(ceil(H/8)),
// block256, smem=I+I/32. One warp owns one output row.

#define W4A8_SCALE_BLOCK 32  // elements per E8M0 scale
#define W4A8_ELEMS 8         // elements per chunk
#define W4A8_THREADS 256     // threads per W4A8 block
#define W4A8_WARPS 8         // output rows per W4A8 block

// E2M1 magnitude from the three low bits: 0, 0.5, 1, 1.5, 2, 3, 4 and 6.
__device__ __forceinline__ float moe_e2m1(unsigned nibble) {
  const unsigned u = nibble & 7u;
  unsigned bits = 0x3F000000u + u * 0x400000u;
  if (u == 0u) bits = 0u;
  else if (u == 1u) bits = 0x3F000000u;
  return __uint_as_float(bits | ((nibble & 8u) << 28));
}

// ceil(log2(v)) of a positive normal float and 2^exponent live in
// q38_contract.cuh (act_quant_log2_ceil / act_quant_pow2).

// Warp sum; every lane receives the total.
__device__ __forceinline__ float moe_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(FF_WARP_MASK, v, off);
  return v;
}

// Quantize one BF16 row to E4M3 codes with one E8M0 scale per 32 elements.
__device__ __forceinline__ void moe_act_quant(
    const bf16* __restrict__ x, unsigned char* __restrict__ codes,
    unsigned char* __restrict__ scales, int k) {
  if (k < 1 || (k % W4A8_SCALE_BLOCK) != 0 ||
      blockDim.x != W4A8_THREADS || blockDim.x % 32 != 0)
    __trap();
  const int groups = k / W4A8_SCALE_BLOCK;
  const int group = int(blockIdx.x) * (int(blockDim.x) / 32) + int(threadIdx.x / 32);
  if (group >= groups) return;
  const int lane = int(threadIdx.x % 32);
  const size_t base = (size_t)group * W4A8_SCALE_BLOCK;
  const float value = __bfloat162float(x[base + lane]);
  if (!isfinite(value)) __trap();
  unsigned char code, scale_code;
  act_quant32(value, &code, &scale_code);
  codes[base + lane] = code;
  if (lane == 0) scales[group] = scale_code;
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_act_quant_e4m0(
    const bf16* __restrict__ x, unsigned char* __restrict__ codes,
    unsigned char* __restrict__ scales, int k) {
  moe_act_quant(x, codes, scales, k);
}

// One warp owns one contiguous K32 group of one token.
template <bool ACTIVATE>
__device__ __forceinline__ void moe_prefill_quant32(
    const bf16* first, const bf16* up, unsigned char* codes,
    unsigned char* scales, unsigned long long groups, float limit) {
  const unsigned long long group = (unsigned long long)blockIdx.x * 8 + threadIdx.x / 32;
  if (group >= groups) return;
  const unsigned lane = threadIdx.x & 31;
  const unsigned long long i = group * 32 + lane;
  float value = ff_stored_to_f32(first[i]);
  if (!isfinite(value)) __trap();
  if constexpr (ACTIVATE) {
    const float u = ff_stored_to_f32(up[i]);
    if (!isfinite(u)) __trap();
    const float g = fminf(value, limit);
    value = (g / (1.0f + expf(-g))) * fminf(limit, fmaxf(-limit, u));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    value = ff_f32_from_f16(ff_f16_from_f32<bf16>(value));
    if (!isfinite(value)) value = 0.0f;
#else
    value = __bfloat162float(__float2bfloat16_rn(value));
    if (!isfinite(value)) __trap();
#endif
  }
  unsigned char code, scale;
  act_quant32(value, &code, &scale);
  codes[i] = code;
  if (lane == 0) scales[group] = scale;
}

extern "C" __global__ __launch_bounds__(256) void moe_act_quant_e4m0_rows(
    const bf16* x, unsigned char* codes, unsigned char* scales, unsigned long long groups) {
  if (!groups || blockDim.x != 256 || blockDim.y != 1 ||
      blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) __trap();
  moe_prefill_quant32<false>(x, nullptr, codes, scales, groups, 0.0f);
}

extern "C" __global__ __launch_bounds__(256) void moe_swiglu_quant_e4m0_rows(
    const bf16* gate, const bf16* up, unsigned char* codes, unsigned char* scales,
    unsigned long long groups, float limit) {
  if (!groups || !(limit > 0.0f) || !isfinite(limit) || blockDim.x != 256 || blockDim.y != 1 ||
      blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) __trap();
  moe_prefill_quant32<true>(gate, up, codes, scales, groups, limit);
}

// One warp per output row: the row of packed E2M1 weights is read in 4-byte
// chunks, the activation chunk is read from shared memory, and the block
// scales multiply the chunk sums.
__device__ __forceinline__ float moe_w4a8_dot(
    const unsigned char* __restrict__ weight_row,
    const unsigned char* __restrict__ weight_scales,
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales, int chunks) {
  float acc = 0.0f;
  for (int chunk = int(threadIdx.x % 32); chunk < chunks; chunk += 32) {
    const unsigned word =
        *reinterpret_cast<const unsigned*>(weight_row + (size_t)chunk * 4);
    const unsigned lo = *reinterpret_cast<const unsigned*>(act_codes + (size_t)chunk * 8);
    const unsigned hi = *reinterpret_cast<const unsigned*>(act_codes + (size_t)chunk * 8 + 4);
    unsigned bytes[8];
    bytes[0] = lo & 0xFFu;
    bytes[1] = (lo >> 8) & 0xFFu;
    bytes[2] = (lo >> 16) & 0xFFu;
    bytes[3] = lo >> 24;
    bytes[4] = hi & 0xFFu;
    bytes[5] = (hi >> 8) & 0xFFu;
    bytes[6] = (hi >> 16) & 0xFFu;
    bytes[7] = hi >> 24;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned byte = (word >> (8 * i)) & 0xFFu;
      const float a_lo = e4m3_decode((unsigned char)bytes[2 * i]);
      const float a_hi = e4m3_decode((unsigned char)bytes[2 * i + 1]);
      sum = fmaf(moe_e2m1(byte & 0xFu), a_lo, sum);
      sum = fmaf(moe_e2m1(byte >> 4), a_hi, sum);
    }
    const int group = chunk / (W4A8_SCALE_BLOCK / W4A8_ELEMS);
    acc = fmaf(sum, e8m0_decode(act_scales[group]) * e8m0_decode(weight_scales[group]), acc);
  }
  return acc;
}

__device__ __forceinline__ void moe_w4a8_gate_up(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const unsigned char* __restrict__ gate_codes,
    const unsigned char* __restrict__ gate_scales,
    const unsigned char* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    bf16* __restrict__ h, int hidden, int inter, float swiglu_limit,
    float route_weight) {
  if (blockDim.x != W4A8_THREADS || hidden < 1 || inter < 1 ||
      (hidden % W4A8_SCALE_BLOCK) != 0 || !(swiglu_limit > 0.0f) ||
      !isfinite(route_weight) ||
      gridDim.x != (unsigned)((inter + W4A8_WARPS - 1) / W4A8_WARPS))
    __trap();
  const int groups = hidden / W4A8_SCALE_BLOCK;
  extern __shared__ __align__(16) unsigned char w4a8_gate_up_act[];
  unsigned char* s_codes = w4a8_gate_up_act;
  unsigned char* s_scales = w4a8_gate_up_act + hidden;
  for (int i = int(threadIdx.x); i < hidden; i += W4A8_THREADS)
    s_codes[i] = act_codes[i];
  for (int i = int(threadIdx.x); i < groups; i += W4A8_THREADS)
    s_scales[i] = act_scales[i];
  __syncthreads();
  const int row = int(blockIdx.x) * W4A8_WARPS + int(threadIdx.x / 32);
  if (row >= inter) return;
  const int chunks = hidden / W4A8_ELEMS;
  const float gate = moe_warp_sum(moe_w4a8_dot(
      gate_codes + (size_t)row * (size_t)(hidden / 2),
      gate_scales + (size_t)row * (size_t)groups, s_codes, s_scales, chunks));
  const float up = moe_warp_sum(moe_w4a8_dot(
      up_codes + (size_t)row * (size_t)(hidden / 2),
      up_scales + (size_t)row * (size_t)groups, s_codes, s_scales, chunks));
  if (int(threadIdx.x % 32) != 0) return;
  float g = __bfloat162float(__float2bfloat16_rn(gate));
  float u = __bfloat162float(__float2bfloat16_rn(up));
  g = fminf(g, swiglu_limit);
  u = fmaxf(fminf(u, swiglu_limit), -swiglu_limit);
  // The definition's boundary (model.py Expert.forward): FP32 silu times the up
  // branch, the route weight in FP32, then one BF16 cast before w2.
  const float silu = g / (1.0f + expf(-g));
  h[row] = __float2bfloat16_rn((silu * u) * route_weight);
}

__device__ __forceinline__ void moe_w4a8_down(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const unsigned char* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    bf16* __restrict__ out, int hidden, int inter) {
  if (blockDim.x != W4A8_THREADS || hidden < 1 || inter < 1 ||
      (inter % W4A8_SCALE_BLOCK) != 0 ||
      gridDim.x != (unsigned)((hidden + W4A8_WARPS - 1) / W4A8_WARPS))
    __trap();
  const int groups = inter / W4A8_SCALE_BLOCK;
  extern __shared__ __align__(16) unsigned char w4a8_down_act[];
  unsigned char* s_codes = w4a8_down_act;
  unsigned char* s_scales = w4a8_down_act + inter;
  for (int i = int(threadIdx.x); i < inter; i += W4A8_THREADS)
    s_codes[i] = act_codes[i];
  for (int i = int(threadIdx.x); i < groups; i += W4A8_THREADS)
    s_scales[i] = act_scales[i];
  __syncthreads();
  const int row = int(blockIdx.x) * W4A8_WARPS + int(threadIdx.x / 32);
  if (row >= hidden) return;
  const int chunks = inter / W4A8_ELEMS;
  const float acc = moe_warp_sum(moe_w4a8_dot(
      down_codes + (size_t)row * (size_t)(inter / 2),
      down_scales + (size_t)row * (size_t)groups, s_codes, s_scales, chunks));
  if (int(threadIdx.x % 32) == 0) out[row] = __float2bfloat16_rn(acc);
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_gate_up_e2m1_e8m0(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const unsigned char* __restrict__ gate_codes,
    const unsigned char* __restrict__ gate_scales,
    const unsigned char* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    bf16* __restrict__ h, int hidden, int inter, float swiglu_limit,
    float route_weight) {
  moe_w4a8_gate_up(act_codes, act_scales, gate_codes, gate_scales, up_codes,
                   up_scales, h, hidden, inter, swiglu_limit, route_weight);
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_down_e2m1_e8m0(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const unsigned char* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    bf16* __restrict__ out, int hidden, int inter) {
  moe_w4a8_down(act_codes, act_scales, down_codes, down_scales, out, hidden,
                inter);
}

template <bool PACKED>
__device__ __forceinline__ void moe_gate_up_exact(
    const uint8_t* act_codes, const uint8_t* act_scales,
    const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales,
    bf16* h, int hidden, int inter, float limit, float route_weight, bf16* projected) {
  if (blockDim.x != W4A8_THREADS || hidden <= 0 || inter <= 0 ||
      hidden % 32 || !(limit > 0.f) || !isfinite(route_weight) ||
      gridDim.x != (unsigned)((inter + W4A8_WARPS - 1) / W4A8_WARPS))
    __trap();
  extern __shared__ __align__(16) uint8_t exact_act[];
  for (int i = threadIdx.x; i < hidden + hidden / 32; i += W4A8_THREADS)
    exact_act[i] = i < hidden ? act_codes[i] : act_scales[i - hidden];
  __syncthreads();
  const int row = blockIdx.x * W4A8_WARPS + threadIdx.x / 32;
  if (row >= inter) return;
  const int scale_row = PACKED ? row : row / 32;
  const int stride = hidden / (PACKED ? 2 : 1), groups = hidden / 32;
  const double gate = scaled_e4m3_dot_exact<PACKED>(
      gate_codes + (size_t)row * stride, gate_scales + (size_t)scale_row * groups,
      exact_act, exact_act + hidden, hidden);
  const double up = scaled_e4m3_dot_exact<PACKED>(
      up_codes + (size_t)row * stride, up_scales + (size_t)scale_row * groups,
      exact_act, exact_act + hidden, hidden);
  if ((threadIdx.x & 31) == 0) {
    const bf16 gate_value = bf16_round_f64(gate), up_value = bf16_round_f64(up);
    const float g = fminf(__bfloat162float(gate_value), limit);
    const float u = fmaxf(fminf(__bfloat162float(up_value), limit), -limit);
    h[row] = __float2bfloat16_rn(((g / (1.f + expf(-g))) * u) * route_weight);
    if (projected) {
      projected[row] = gate_value;
      projected[inter + row] = up_value;
      projected[2 * inter + row] = h[row];
    }
  }
}

template <bool PACKED>
__device__ __forceinline__ void moe_down_exact(
    const uint8_t* act_codes, const uint8_t* act_scales,
    const uint8_t* down_codes, const uint8_t* down_scales,
    bf16* out, int hidden, int inter) {
  if (blockDim.x != W4A8_THREADS || hidden <= 0 || inter <= 0 || inter % 32 ||
      gridDim.x != (unsigned)((hidden + W4A8_WARPS - 1) / W4A8_WARPS))
    __trap();
  extern __shared__ __align__(16) uint8_t exact_act[];
  for (int i = threadIdx.x; i < inter + inter / 32; i += W4A8_THREADS)
    exact_act[i] = i < inter ? act_codes[i] : act_scales[i - inter];
  __syncthreads();
  const int row = blockIdx.x * W4A8_WARPS + threadIdx.x / 32;
  if (row >= hidden) return;
  const int scale_row = PACKED ? row : row / 32;
  const double total = scaled_e4m3_dot_exact<PACKED>(
      down_codes + (size_t)row * (inter / (PACKED ? 2 : 1)),
      down_scales + (size_t)scale_row * (inter / 32), exact_act, exact_act + inter, inter);
  if ((threadIdx.x & 31) == 0) out[row] = bf16_round_f64(total);
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_dispatch_gate_up_e2m1_e8m0_exact(
    const uint8_t* act_codes, const uint8_t* act_scales,
    const unsigned long long* slots, const unsigned* valid,
    const int* ids, const float* weights, unsigned long long index,
    int experts, bf16* h, int hidden, int inter, float limit, bf16* projected) {
  const int expert = ids[index];
  if ((unsigned)expert >= (unsigned)experts || valid[expert] == 0u) __trap();
  const unsigned long long* slot = slots + (size_t)expert * 6;
  moe_gate_up_exact<true>(act_codes, act_scales,
      reinterpret_cast<const uint8_t*>(slot[0]), reinterpret_cast<const uint8_t*>(slot[1]),
      reinterpret_cast<const uint8_t*>(slot[2]), reinterpret_cast<const uint8_t*>(slot[3]),
      h, hidden, inter, limit, weights[index], projected);
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_dispatch_down_e2m1_e8m0_exact(
    const uint8_t* act_codes, const uint8_t* act_scales,
    const unsigned long long* slots, const unsigned* valid,
    const int* ids, unsigned long long index, int experts,
    bf16* out, int hidden, int inter) {
  const int expert = ids[index];
  if ((unsigned)expert >= (unsigned)experts || valid[expert] == 0u) __trap();
  const unsigned long long* slot = slots + (size_t)expert * 6;
  moe_down_exact<true>(act_codes, act_scales,
      reinterpret_cast<const uint8_t*>(slot[4]), reinterpret_cast<const uint8_t*>(slot[5]),
      out, hidden, inter);
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_gate_up_e4m3_block32_exact(
    const uint8_t* act_codes, const uint8_t* act_scales,
    const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales,
    bf16* h, int hidden, int inter, float limit, bf16* projected) {
  moe_gate_up_exact<false>(act_codes, act_scales, gate_codes, gate_scales,
      up_codes, up_scales, h, hidden, inter, limit, 1.f, projected);
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_down_e4m3_block32_exact(
    const uint8_t* act_codes, const uint8_t* act_scales,
    const uint8_t* down_codes, const uint8_t* down_scales,
    bf16* out, int hidden, int inter) {
  moe_down_exact<false>(act_codes, act_scales, down_codes, down_scales, out, hidden, inter);
}

// Device-side routed dispatch: the id and the routed weight are read from
// device memory; `slots` holds six addresses per expert in the order
// gate_codes, gate_scales, up_codes, up_scales, down_codes, down_scales. An
// id outside [0, experts) or a zero slot_valid entry traps the launch (the
// unresident-expert failure class; the launch grid stays host-known).
extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_dispatch_gate_up_e2m1_e8m0(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const unsigned long long* __restrict__ slots,
    const unsigned* __restrict__ slot_valid,
    const int* __restrict__ ids, const float* __restrict__ route_weights,
    unsigned long long id_index, int experts, bf16* __restrict__ h, int hidden,
    int inter, float swiglu_limit) {
  const int e = ids[id_index];
  if ((unsigned)e >= (unsigned)experts || slot_valid[e] == 0u) __trap();
  const unsigned long long* slot = slots + (size_t)e * 6u;
  moe_w4a8_gate_up(
      act_codes, act_scales,
      reinterpret_cast<const unsigned char*>(slot[0]),
      reinterpret_cast<const unsigned char*>(slot[1]),
      reinterpret_cast<const unsigned char*>(slot[2]),
      reinterpret_cast<const unsigned char*>(slot[3]), h, hidden, inter,
      swiglu_limit, route_weights[id_index]);
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_dispatch_down_e2m1_e8m0(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const unsigned long long* __restrict__ slots,
    const unsigned* __restrict__ slot_valid,
    const int* __restrict__ ids, unsigned long long id_index, int experts,
    bf16* __restrict__ out, int hidden, int inter) {
  const int e = ids[id_index];
  if ((unsigned)e >= (unsigned)experts || slot_valid[e] == 0u) __trap();
  const unsigned long long* slot = slots + (size_t)e * 6u;
  moe_w4a8_down(act_codes, act_scales,
                reinterpret_cast<const unsigned char*>(slot[4]),
                reinterpret_cast<const unsigned char*>(slot[5]), out, hidden,
                inter);
}

// ---------------------------------------------------------------------------
// W8A8 shared expert: E4M3 weights with one E8M0 scale per 32x32 weight
// block and an E4M3 activation with one E8M0 scale per 32 elements along K.
// The weight scale grid is [ceil(rows/32), ceil(k/32)]; the scale of the
// block (row/32, k/32) multiplies the 32-element dot of that block.
// Semantics per the DeepSeek-V4.1-Flash model definition (publisher
// inference/kernel.py fp8_gemm and act_quant, model.py Expert.forward):
//   - the activation is quantized dynamically: the amax over 32 elements is
//     floored at 1e-4, the E8M0 scale is 2^ceil(log2(amax/448)) and the codes
//     are E4M3 round-to-nearest-even;
//   - the 32-element dot is scaled by the activation scale and the weight
//     block scale outside the dot;
//   - the gate branch is clamped from above, the up branch on both sides, the
//     SiLU stays in FP32 and multiplies the up branch in FP32, one BF16 cast;
//   - the down input is the BF16 hidden state and the output is BF16.
// act quant: grid(ceil(groups/8)), block256, smem=0.
// gate_up: grid(ceil(I/8)), block256, smem=K+K/32; down: grid(ceil(H/8)),
// block256, smem=I+I/32. One warp owns one output row.

#define W8A8_BLOCK 32     // rows and columns of one weight scale block
#define W8A8_LANE_ELEMS 8 // elements of one K block per lane

// One warp owns one output row. Each 32-element K block is split over four
// lanes of eight elements and the block scale multiplies the block sum.
__device__ __forceinline__ float moe_w8a8_dot(
    const unsigned char* __restrict__ weight_row,
    const unsigned char* __restrict__ weight_scales,
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales, int groups) {
  const int lane = int(threadIdx.x % 32);
  const int sub = lane & 3;
  const int stride = lane >> 2;
  float acc = 0.0f;
  for (int base = 0; base < groups; base += 8) {
    const int block = base + stride;
    float sum = 0.0f;
    if (block < groups) {
      const unsigned char* w =
          weight_row + (size_t)block * W8A8_BLOCK + sub * W8A8_LANE_ELEMS;
      const unsigned char* a =
          act_codes + (size_t)block * W8A8_BLOCK + sub * W8A8_LANE_ELEMS;
#pragma unroll
      for (int i = 0; i < W8A8_LANE_ELEMS; ++i)
        sum = fmaf(e4m3_decode(w[i]), e4m3_decode(a[i]), sum);
    }
    sum += __shfl_xor_sync(FF_WARP_MASK, sum, 1, 4);
    sum += __shfl_xor_sync(FF_WARP_MASK, sum, 2, 4);
    if (sub == 0 && block < groups) {
      const float scale =
          e8m0_decode(act_scales[block]) * e8m0_decode(weight_scales[block]);
      acc = fmaf(sum, scale, acc);
    }
  }
  return acc;
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_gate_up_e4m3_block32(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const unsigned char* __restrict__ gate_codes,
    const unsigned char* __restrict__ gate_scales,
    const unsigned char* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    bf16* __restrict__ h, int hidden, int inter, float swiglu_limit) {
  if (blockDim.x != W4A8_THREADS || hidden < 1 || inter < 1 ||
      (hidden % W8A8_BLOCK) != 0 || !(swiglu_limit > 0.0f) ||
      gridDim.x != (unsigned)((inter + W4A8_WARPS - 1) / W4A8_WARPS))
    __trap();
  const int groups = hidden / W8A8_BLOCK;
  extern __shared__ __align__(16) unsigned char w8a8_gate_up_act[];
  unsigned char* s_codes = w8a8_gate_up_act;
  unsigned char* s_scales = w8a8_gate_up_act + hidden;
  for (int i = int(threadIdx.x); i < hidden; i += W4A8_THREADS)
    s_codes[i] = act_codes[i];
  for (int i = int(threadIdx.x); i < groups; i += W4A8_THREADS)
    s_scales[i] = act_scales[i];
  __syncthreads();
  const int row = int(blockIdx.x) * W4A8_WARPS + int(threadIdx.x / 32);
  if (row >= inter) return;
  const float gate = moe_warp_sum(moe_w8a8_dot(
      gate_codes + (size_t)row * (size_t)hidden,
      gate_scales + (size_t)(row >> 5) * (size_t)groups,
      s_codes, s_scales, groups));
  const float up = moe_warp_sum(moe_w8a8_dot(
      up_codes + (size_t)row * (size_t)hidden,
      up_scales + (size_t)(row >> 5) * (size_t)groups,
      s_codes, s_scales, groups));
  if (int(threadIdx.x % 32) != 0) return;
  float g = __bfloat162float(__float2bfloat16_rn(gate));
  float u = __bfloat162float(__float2bfloat16_rn(up));
  g = fminf(g, swiglu_limit);
  u = fmaxf(fminf(u, swiglu_limit), -swiglu_limit);
  // The definition's boundary (model.py Expert.forward): FP32 silu times the up
  // branch, then one BF16 cast before w2.
  const float silu = g / (1.0f + expf(-g));
  h[row] = __float2bfloat16_rn(silu * u);
}

extern "C" __global__ __launch_bounds__(W4A8_THREADS) void moe_ffn_down_e4m3_block32(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const unsigned char* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    bf16* __restrict__ out, int hidden, int inter) {
  if (blockDim.x != W4A8_THREADS || hidden < 1 || inter < 1 ||
      (inter % W8A8_BLOCK) != 0 ||
      gridDim.x != (unsigned)((hidden + W4A8_WARPS - 1) / W4A8_WARPS))
    __trap();
  const int groups = inter / W8A8_BLOCK;
  extern __shared__ __align__(16) unsigned char w8a8_down_act[];
  unsigned char* s_codes = w8a8_down_act;
  unsigned char* s_scales = w8a8_down_act + inter;
  for (int i = int(threadIdx.x); i < inter; i += W4A8_THREADS)
    s_codes[i] = act_codes[i];
  for (int i = int(threadIdx.x); i < groups; i += W4A8_THREADS)
    s_scales[i] = act_scales[i];
  __syncthreads();
  const int row = int(blockIdx.x) * W4A8_WARPS + int(threadIdx.x / 32);
  if (row >= hidden) return;
  const float acc = moe_warp_sum(moe_w8a8_dot(
      down_codes + (size_t)row * (size_t)inter,
      down_scales + (size_t)(row >> 5) * (size_t)groups,
      s_codes, s_scales, groups));
  if (int(threadIdx.x % 32) == 0) out[row] = __float2bfloat16_rn(acc);
}

struct MoeBlock128Output {
  const float* route_weight;

  __device__ __forceinline__ bf16 encode(float value) const {
    const bf16 down = FfStoredHalfWord::encode(value);
    if (!route_weight) return down;
    const float weight = *route_weight;
    if (!isfinite(weight)) __trap();
    const float widened = ff_stored_to_f32(down);
    return FfStoredHalfWord::encode(widened * weight);
  }
};

// slots[expert,6] = gate codes/scales, up codes/scales, down codes/scales.
extern "C" __global__ void moe_ffn_dispatch_e4m3_f32_128(
    const uint8_t* x, const float* sx, const uint64_t* slots,
    const unsigned* valid, const int* ids, bf16* y,
    int rows, int top_k, int experts, int n, int k, int projection,
    const float* route_weights, unsigned* done) {
  if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
      gridDim.y != rows || gridDim.z != top_k || rows < 1 || top_k < 1 ||
      top_k > 32 || experts < top_k || n < 1 || k < 1 ||
      projection < 0 || projection > 2) { __trap(); return; }
  const uint64_t assignment = uint64_t(blockIdx.y) * top_k + blockIdx.z;
  const int expert = ids[assignment];
  for (int choice = 0; choice < int(blockIdx.z); ++choice)
    if (ids[uint64_t(blockIdx.y) * top_k + choice] == expert) { __trap(); return; }
  if (unsigned(expert) >= unsigned(experts) || valid[expert] != 1) { __trap(); return; }
  const uint64_t wc = slots[uint64_t(expert) * 6 + projection * 2];
  const uint64_t ws = slots[uint64_t(expert) * 6 + projection * 2 + 1];
  if (!wc || !ws || (wc & 15) || (ws & 3)) { __trap(); return; }
  const uint64_t row = projection == 2 ? assignment : blockIdx.y;
  fp8_block_decode<float, 128, false, MoeBlock128Output>(reinterpret_cast<const uint8_t*>(wc),
      reinterpret_cast<const float*>(ws), x + row * k,
      sx + row * ((uint64_t(k) + 127) / 128), y + assignment * n,
      1, n, k, blockIdx.x, {projection == 2 ? route_weights + assignment : nullptr});
  if (projection == 2 && blockIdx.x == 0 && threadIdx.x == 0) done[assignment] = 1;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#define FF_SM75_BF16_ALIAS
#include "../arch/sm75_f16.cuh"
#endif

// One head per pass. acc[rows,width] is rounded once into out_bf16[rows,heads,width].
extern "C" __global__ void moe_combine_ordered_range_f32(
    const float* __restrict__ contrib, const int* __restrict__ order,
    const int* __restrict__ place, float* __restrict__ acc, __nv_bfloat16* __restrict__ out_bf16,
    long long rows, int heads, int head, int fan, int width, long long base, long long count) {
  if (rows < 1 || head < 0 || head >= heads || fan < 1 || width < 1 || count < 0) {__trap(); return;}
  const long long total = rows * width;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (long long)gridDim.x * blockDim.x) {
    const long long row = i / width;
    const long long g = row * heads + head;
    const long long j = i - row * width;
    bool touched = false;
    float sum = 0.0f;
    for (int k = 0; k < fan; ++k) {
      const long long p = place[order[g * fan + k]];
      if (p < base || p >= base + count) continue;
      if (!touched) {
        sum = acc[i];
        touched = true;
      }
      sum += contrib[(p - base) * width + j];
    }
    if (touched) acc[i] = sum;
    if (out_bf16 != nullptr) out_bf16[g * width + j] = __float2bfloat16_rn(touched ? sum : acc[i]);
  }
}

// moe_head_expert_ffn_t32(x, w_gate_up, w_down, tile_slot, tile_entry, tile_start, tile_count,
//                         token, prob, row, contrib, base, heads, experts, width, inter):
//   moe_head_expert_ffn over tiles of up to 32 assignments of one slot (two 16-row groups).
//   Intermediate width runs in chunks of 128; each warp owns one 16-wide chunk block for gate/up
//   and four 16-wide output blocks (width 512 / 16 / 8 = 4) for down. Dynamic shared memory:
//   (32*512 + 32*128)*2 + 8*2*256*4 = 57,344 B (fits sm75..sm120).
extern "C" __global__ __launch_bounds__(256) void moe_head_expert_ffn_t32(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w_gate_up,
    const __nv_bfloat16* __restrict__ w_down, const int* __restrict__ tile_slot,
    const int* __restrict__ tile_entry, const int* __restrict__ tile_start,
    const int* __restrict__ tile_count, const int* __restrict__ token,
    const float* __restrict__ prob, const int* __restrict__ row,
    float* __restrict__ contrib, long long base, int heads, int experts, int width, int inter) {
#if defined(__HIP__)
  __trap();
#else
  namespace wmma = nvcuda::wmma;
#if __CUDA_ARCH__ >= 800
  using E = __nv_bfloat16;
#else
  using E = __half;
#endif
  constexpr int ROWS = 32, GROUPS = 2, WIDTH = 512, CHUNK = 128, OUT_BLOCKS = 4;
  extern __shared__ __align__(32) unsigned char shared[];
  __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(shared);
  __nv_bfloat16* s_h = s_x + ROWS * WIDTH;
  float* s_acc = reinterpret_cast<float*>(s_h + ROWS * CHUNK);
  if (blockDim.x != 256 || width != WIDTH || inter < CHUNK || inter % CHUNK || heads < 1 ||
      experts < 1) {
    __trap();
    return;
  }
  const int slot = tile_slot[blockIdx.x];
  const int entry = tile_entry[blockIdx.x];
  const int start = tile_start[blockIdx.x];
  const int count = tile_count[blockIdx.x];
  if (count < 1 || count > ROWS || slot < 0 || slot >= heads * experts || entry < 0) {
    __trap();
    return;
  }
  const int head = slot / experts;
  const int t = threadIdx.x, warp = t / 32;
  for (int i = t; i < ROWS * WIDTH; i += 256) {
    const int a = i / WIDTH, d = i % WIDTH;
    s_x[i] = a < count ? x[((long long)token[start + a] * heads + head) * width + d]
                       : __nv_bfloat16();
  }
  __syncthreads();
  const E* wg = reinterpret_cast<const E*>(w_gate_up + (long long)entry * 2 * inter * WIDTH);
  const E* wu = wg + (long long)inter * WIDTH;
  const E* wd = reinterpret_cast<const E*>(w_down + (long long)entry * WIDTH * inter);
  const E* sx = reinterpret_cast<const E*>(s_x);
  const E* sh = reinterpret_cast<const E*>(s_h);
  float* g_stage = s_acc + warp * 2 * 256;
  float* u_stage = g_stage + 256;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> y[GROUPS][OUT_BLOCKS];
  for (int g = 0; g < GROUPS; ++g) {
    for (int c = 0; c < OUT_BLOCKS; ++c) wmma::fill_fragment(y[g][c], 0.0f);
  }
  for (int k0 = 0; k0 < inter; k0 += CHUNK) {
    const int block = k0 / 16 + warp;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> g[GROUPS], u[GROUPS];
    for (int r = 0; r < GROUPS; ++r) {
      wmma::fill_fragment(g[r], 0.0f);
      wmma::fill_fragment(u[r], 0.0f);
    }
    for (int k = 0; k < WIDTH; k += 16) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, E, wmma::col_major> bg, bu;
      wmma::load_matrix_sync(bg, wg + (long long)(block * 16) * WIDTH + k, WIDTH);
      wmma::load_matrix_sync(bu, wu + (long long)(block * 16) * WIDTH + k, WIDTH);
      for (int r = 0; r < GROUPS; ++r) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, E, wmma::row_major> a;
        wmma::load_matrix_sync(a, sx + r * 16 * WIDTH + k, WIDTH);
        wmma::mma_sync(g[r], a, bg, g[r]);
        wmma::mma_sync(u[r], a, bu, u[r]);
      }
    }
    for (int r = 0; r < GROUPS; ++r) {
      wmma::store_matrix_sync(g_stage, g[r], 16, wmma::mem_row_major);
      wmma::store_matrix_sync(u_stage, u[r], 16, wmma::mem_row_major);
      __syncwarp();
      for (int i = t % 32; i < 256; i += 32) {
        const float gq = __bfloat162float(__float2bfloat16_rn(g_stage[i]));
        const float uq = __bfloat162float(__float2bfloat16_rn(u_stage[i]));
        const float gc = fminf(gq, 7.0f);
        const float uc = fminf(fmaxf(uq, -7.0f), 7.0f);
        s_h[(r * 16 + i / 16) * CHUNK + warp * 16 + i % 16] =
            __float2bfloat16_rn(gc * (1.0f / (1.0f + expf(-1.702f * gc))) * (uc + 1.0f));
      }
      __syncwarp();
    }
    __syncthreads();
    for (int k = 0; k < CHUNK; k += 16) {
      for (int c = 0; c < OUT_BLOCKS; ++c) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, E, wmma::col_major> b;
        wmma::load_matrix_sync(
            b, wd + (long long)((warp * OUT_BLOCKS + c) * 16) * inter + (k0 + k), inter);
        for (int r = 0; r < GROUPS; ++r) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, E, wmma::row_major> a;
          wmma::load_matrix_sync(a, sh + r * 16 * CHUNK + k, CHUNK);
          wmma::mma_sync(y[r][c], a, b, y[r][c]);
        }
      }
    }
    __syncthreads();
  }
  for (int r = 0; r < GROUPS; ++r) {
    for (int c = 0; c < OUT_BLOCKS; ++c) {
      wmma::store_matrix_sync(g_stage, y[r][c], 16, wmma::mem_row_major);
      __syncwarp();
      for (int i = t % 32; i < 256; i += 32) {
        const int a = r * 16 + i / 16;
        if (a < count) {
          const int assignment = row[start + a];
          const float y_q = __bfloat162float(__float2bfloat16_rn(g_stage[i]));
          contrib[((long long)start + a - base) * width + (warp * OUT_BLOCKS + c) * 16 + i % 16] =
              y_q * prob[assignment];
        }
      }
      __syncwarp();
    }
  }
#endif
}

#if !defined(__HIP__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void moe_ffn_mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ int moe_ffn_swiz_c(int r, int c) { return c ^ ((r >> 1) & 3); }

__device__ __forceinline__ float moe_ffn_swiglu_clamped(float g, float u) {
  const float gq = __bfloat162float(__float2bfloat16_rn(g));
  const float uq = __bfloat162float(__float2bfloat16_rn(u));
  const float gc = fminf(gq, 7.0f);
  const float uc = fminf(fmaxf(uq, -7.0f), 7.0f);
  return gc * (1.0f / (1.0f + expf(-1.702f * gc))) * (uc + 1.0f);
}
#endif

// Stage 1 (sm_80+ BF16): gate/up + clamped SwiGLU -> h_out[sub_rows, inter].
// BM=128, BN=64 (gate+up), BK=32, 3-stage cp.async, 49,152 B dynamic + 512 B static shared.
extern "C" __global__ __launch_bounds__(256, 2) void moe_head_expert_ffn_gate_up_act_sm80(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w_gate_up,
    const int* __restrict__ tile_slot, const int* __restrict__ tile_entry,
    const int* __restrict__ tile_start, const int* __restrict__ tile_count,
    const int* __restrict__ token, __nv_bfloat16* __restrict__ h_out, long long sub_base,
    int heads, int experts, int width, int inter) {
#if defined(__HIP__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  __trap();
#else
  using E = __nv_bfloat16;
  constexpr int BM = 128, BN = 64, BK = 32, ST = 3, WIDTH = 512, K_STEPS = WIDTH / BK;
  if (blockDim.x != 256 || width != WIDTH || inter < BN || inter % BN ||
      (int)gridDim.y != inter / BN || heads < 1 || experts < 1) { __trap(); return; }
  const int slot = tile_slot[blockIdx.x], entry = tile_entry[blockIdx.x];
  const int start = tile_start[blockIdx.x], count = tile_count[blockIdx.x];
  if (count < 1 || count > BM || slot < 0 || slot >= heads * experts || entry < 0 ||
      (long long)start < sub_base) { __trap(); return; }
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ int s_tok[BM];
  E* s_a = reinterpret_cast<E*>(smem);
  E* s_bg = s_a + ST * BM * BK;
  E* s_bu = s_bg + ST * BN * BK;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, wm = warp >> 1, wn = warp & 1;
  const int n0 = (int)blockIdx.y * BN, head = slot / experts;
  if (t < BM) s_tok[t] = t < count ? token[start + t] : -1;
  __syncthreads();
  const E* wg_base = w_gate_up + ((long long)entry * 2 * inter + n0) * WIDTH;
  const E* wu_base = wg_base + (long long)inter * WIDTH;
  const int r0 = t >> 2, c_cp = t & 3;
  const int sc0 = moe_ffn_swiz_c(r0, c_cp), sc1 = moe_ffn_swiz_c(r0 + 64, c_cp);
  const int tok0 = s_tok[r0], tok1 = s_tok[r0 + 64];
  const int sz0 = tok0 >= 0 ? 16 : 0, sz1 = tok1 >= 0 ? 16 : 0;
  const E* x0 = x + (tok0 >= 0 ? ((long long)tok0 * heads + head) * WIDTH : 0ll);
  const E* x1 = x + (tok1 >= 0 ? ((long long)tok1 * heads + head) * WIDTH : 0ll);
  const E *wg_r = wg_base + (long long)r0 * WIDTH, *wu_r = wu_base + (long long)r0 * WIDTH;
  auto issue = [&](int s, int k0) {
    ff_async_ldm::cp16(s_a + (s * BM + r0) * BK + sc0 * 8, x0 + k0 + c_cp * 8, sz0);
    ff_async_ldm::cp16(s_a + (s * BM + r0 + 64) * BK + sc1 * 8, x1 + k0 + c_cp * 8, sz1);
    ff_async_ldm::cp16(s_bg + (s * BN + r0) * BK + sc0 * 8, wg_r + k0 + c_cp * 8, 16);
    ff_async_ldm::cp16(s_bu + (s * BN + r0) * BK + sc0 * 8, wu_r + k0 + c_cp * 8, 16);
  };
  float g_acc[2][4][4] = {}, u_acc[2][4][4] = {};
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { issue(s, s * BK); ff_async_ldm::cp_async_commit(); }
  const int a_r = wm * 32 + (lane & 15), a_c = lane >> 4, b_r = wn * 32 + (lane & 7), b_c = (lane >> 3) & 1;
  for (int step = 0; step < K_STEPS; ++step) {
    ff_async_ldm::cp_async_wait_group<ST - 2>();
    __syncthreads();
    const int next = step + ST - 1;
    if (next < K_STEPS) issue(next % ST, next * BK);
    ff_async_ldm::cp_async_commit();
    const int cur = step % ST;
    const E *ca = s_a + cur * BM * BK, *cbg = s_bg + cur * BN * BK, *cbu = s_bu + cur * BN * BK;
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      uint32_t ra[2][4];
#pragma unroll
      for (int rm = 0; rm < 2; ++rm) {
        const int r = a_r + rm * 16;
        ff_async_ldm::ldsm_x4(ra[rm], ca + r * BK + moe_ffn_swiz_c(r, k16 * 2 + a_c) * 8);
      }
#pragma unroll
      for (int rn = 0; rn < 4; ++rn) {
        const int r = b_r + rn * 8, c = moe_ffn_swiz_c(r, k16 * 2 + b_c);
        uint32_t rb[2];
        ff_async_ldm::ldsm_x2(rb, cbg + r * BK + c * 8);
        moe_ffn_mma_m16n8k16_bf16(g_acc[0][rn], ra[0], rb);
        moe_ffn_mma_m16n8k16_bf16(g_acc[1][rn], ra[1], rb);
        ff_async_ldm::ldsm_x2(rb, cbu + r * BK + c * 8);
        moe_ffn_mma_m16n8k16_bf16(u_acc[0][rn], ra[0], rb);
        moe_ffn_mma_m16n8k16_bf16(u_acc[1][rn], ra[1], rb);
      }
    }
  }
  const int gr = wm * 32 + (lane >> 2), gc = n0 + wn * 32 + (lane & 3) * 2;
  const long long sub_off = (long long)start - sub_base;
#pragma unroll
  for (int rm = 0; rm < 2; ++rm) {
    const int row0 = gr + rm * 16, row1 = row0 + 8;
#pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
      const int col = gc + rn * 8;
      if (row0 < count) *reinterpret_cast<uint32_t*>(h_out + (sub_off + row0) * inter + col) =
          ff_async_ldm::pack_bf16x2(moe_ffn_swiglu_clamped(g_acc[rm][rn][0], u_acc[rm][rn][0]),
                                    moe_ffn_swiglu_clamped(g_acc[rm][rn][1], u_acc[rm][rn][1]));
      if (row1 < count) *reinterpret_cast<uint32_t*>(h_out + (sub_off + row1) * inter + col) =
          ff_async_ldm::pack_bf16x2(moe_ffn_swiglu_clamped(g_acc[rm][rn][2], u_acc[rm][rn][2]),
                                    moe_ffn_swiglu_clamped(g_acc[rm][rn][3], u_acc[rm][rn][3]));
    }
  }
#endif
}

// Stage 2 (sm_80+ BF16): down -> BF16 round * prob -> contrib[pass_rows, 512] F32.
// BM=128, BN=128, BK=32, 3-stage cp.async, 49,152 B dynamic shared. width 512, inter % 64 == 0.
extern "C" __global__ __launch_bounds__(256, 2) void moe_head_expert_ffn_down_prob_sm80(
    const __nv_bfloat16* __restrict__ h_in, const __nv_bfloat16* __restrict__ w_down,
    const int* __restrict__ tile_entry, const int* __restrict__ tile_start,
    const int* __restrict__ tile_count, const float* __restrict__ prob,
    const int* __restrict__ row, float* __restrict__ contrib, long long sub_base,
    long long pass_base, int width, int inter) {
#if defined(__HIP__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  __trap();
#else
  using E = __nv_bfloat16;
  constexpr int BM = 128, BN = 128, BK = 32, ST = 3, WIDTH = 512;
  if (blockDim.x != 256 || width != WIDTH || inter < 64 || inter % 64 ||
      (int)gridDim.y != WIDTH / BN) { __trap(); return; }
  const int entry = tile_entry[blockIdx.x], start = tile_start[blockIdx.x], count = tile_count[blockIdx.x];
  if (count < 1 || count > BM || entry < 0 || (long long)start < sub_base ||
      (long long)start < pass_base) { __trap(); return; }
  extern __shared__ __align__(128) unsigned char smem[];
  E *s_a = reinterpret_cast<E*>(smem), *s_b = s_a + ST * BM * BK;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, wm = warp >> 2, wn = warp & 3;
  const int n0 = (int)blockIdx.y * BN, k_steps = inter / BK;
  const E* h_base = h_in + ((long long)start - sub_base) * inter;
  const E* wd_base = w_down + ((long long)entry * WIDTH + n0) * inter;
  const int r0 = t >> 2, c_cp = t & 3;
  const int sc0 = moe_ffn_swiz_c(r0, c_cp), sc1 = moe_ffn_swiz_c(r0 + 64, c_cp);
  const int sz0 = r0 < count ? 16 : 0, sz1 = r0 + 64 < count ? 16 : 0;
  const E* ha0 = h_base + (r0 < count ? (long long)r0 * inter : 0ll);
  const E* ha1 = h_base + (r0 + 64 < count ? (long long)(r0 + 64) * inter : 0ll);
  const E *wb0 = wd_base + (long long)r0 * inter, *wb1 = wd_base + (long long)(r0 + 64) * inter;
  auto issue = [&](int s, int k0) {
    ff_async_ldm::cp16(s_a + (s * BM + r0) * BK + sc0 * 8, ha0 + k0 + c_cp * 8, sz0);
    ff_async_ldm::cp16(s_a + (s * BM + r0 + 64) * BK + sc1 * 8, ha1 + k0 + c_cp * 8, sz1);
    ff_async_ldm::cp16(s_b + (s * BN + r0) * BK + sc0 * 8, wb0 + k0 + c_cp * 8, 16);
    ff_async_ldm::cp16(s_b + (s * BN + r0 + 64) * BK + sc1 * 8, wb1 + k0 + c_cp * 8, 16);
  };
  float y_acc[4][4][4] = {};
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { issue(s, s * BK); ff_async_ldm::cp_async_commit(); }
  const int a_r = wm * 64 + (lane & 15), a_c = lane >> 4, b_r = wn * 32 + (lane & 7), b_c = (lane >> 3) & 1;
  for (int step = 0; step < k_steps; ++step) {
    ff_async_ldm::cp_async_wait_group<ST - 2>();
    __syncthreads();
    const int next = step + ST - 1;
    if (next < k_steps) issue(next % ST, next * BK);
    ff_async_ldm::cp_async_commit();
    const int cur = step % ST;
    const E *ca = s_a + cur * BM * BK, *cb = s_b + cur * BN * BK;
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      uint32_t rb[4][2];
#pragma unroll
      for (int rn = 0; rn < 4; ++rn) {
        const int r = b_r + rn * 8;
        ff_async_ldm::ldsm_x2(rb[rn], cb + r * BK + moe_ffn_swiz_c(r, k16 * 2 + b_c) * 8);
      }
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        uint32_t ra[4];
        const int r = a_r + rm * 16;
        ff_async_ldm::ldsm_x4(ra, ca + r * BK + moe_ffn_swiz_c(r, k16 * 2 + a_c) * 8);
#pragma unroll
        for (int rn = 0; rn < 4; ++rn) moe_ffn_mma_m16n8k16_bf16(y_acc[rm][rn], ra, rb[rn]);
      }
    }
  }
  const int gr = wm * 64 + (lane >> 2), gc = n0 + wn * 32 + (lane & 3) * 2;
  const long long pass_off = (long long)start - pass_base;
#pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
    const int row0 = gr + rm * 16, row1 = row0 + 8;
    const float p0 = row0 < count ? prob[row[start + row0]] : 0.0f;
    const float p1 = row1 < count ? prob[row[start + row1]] : 0.0f;
#pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
      const int col = gc + rn * 8;
      if (row0 < count) *reinterpret_cast<float2*>(contrib + (pass_off + row0) * WIDTH + col) = make_float2(
          __bfloat162float(__float2bfloat16_rn(y_acc[rm][rn][0])) * p0,
          __bfloat162float(__float2bfloat16_rn(y_acc[rm][rn][1])) * p0);
      if (row1 < count) *reinterpret_cast<float2*>(contrib + (pass_off + row1) * WIDTH + col) = make_float2(
          __bfloat162float(__float2bfloat16_rn(y_acc[rm][rn][2])) * p1,
          __bfloat162float(__float2bfloat16_rn(y_acc[rm][rn][3])) * p1);
    }
  }
#endif
}
