// GQA flash-decoding attention: single-token decode (flash_decode_*) and M-token
// block-causal verification (flash_decode_mq_*).
// Shape: head_dim 128, n_q_heads = gqa * n_kv_heads, gqa % QP == 0, bf16 data, fp32
// accumulation, scale = 1/sqrt(128). FD_GUARD calls __trap() on any other shape.
//   q  : bf16 [n_q_heads][128]
//   K,V: bf16, separate tensors, head_dim-contiguous rows
//   o  : bf16 [n_q_heads][128]
// Phase 1: grid (nchunks, n_q_heads/QP); one block runs an online softmax over `chunk`
//   KV positions for QP q-heads sharing one kv head and writes the partial
//   (m, l, acc[128]) to scratch; per-group partials merge by intra-warp shuffle, then
//   cross-warp through dynamic smem.
// Phase 2: grid (n_q_heads); one block merges the nchunks partials of one q head by
//   LSE rescaling and writes o.
// Phase-1 thread map: TP=16 lanes per key position; lane l owns dims [l*8, l*8+8).
// KV address: kv*head_stride + pos*pos_stride + d; strides in bf16 elements, multiples of 8.
//   position-major [pos][kv][d]: head_stride = 128,    pos_stride = 256
//   head-major     [kv][pos][d]: head_stride = Lh*128, pos_stride = 128
// Scratch (fp32; NQ = n_q_heads, NC = nchunks = ceil(L/chunk)):
//   m [NQ][NC] | l [NQ][NC] | acc [NQ][NC][128]; size NQ*NC*(2+128) floats.
// Entry points read L from the device scalar len_dev.
// Phase-1 grid.x may exceed nchunks; blocks with blockIdx.x >= nchunks return before any write.
// Phase-1 launch: block = threads (multiple of 32), grid = (nchunks, n_q_heads/qpack),
//   smem = qpack*(threads/32)*(128+2)*4 bytes <= 48 KB.
// Phase-2 launch: grid = n_q_heads, block = threads2 (power of two in [128, 1024]),
//   smem = (2*nchunks + threads2)*4 bytes <= 48 KB.
// nchunks is identical in both phases for the same (L, chunk).
#include "../arch/gpu_compat.cuh"
#include "../arch/sm75_f16.cuh"
#include <stdint.h>

using bf16 = __nv_bfloat16;

// One CTA/query/head; BF16 projections and relative table, FP32 logits and weighted values.
extern "C" __global__ void relative_window_attention_d128(
    const bf16* q, const bf16* k, const bf16* v, const bf16* relative, const bf16* dim_scale,
    const uint8_t* mask, bf16* output, uint32_t rows, uint32_t heads,
    uint32_t chunk, uint32_t left, float q_scale, float k_scale, float cap, float invalid) {
    const uint32_t context = chunk + left - 1, relative_rows = context / 2 + 1;
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        !q || !k || !v || !relative || !dim_scale || !mask || !output || !rows || !heads ||
        !chunk || left < 2 || context > 32 || left - 1 > relative_rows || !(cap > 0.0f) ||
        gridDim.x != rows || gridDim.y != heads || gridDim.z != 1) { __trap(); return; }
    const uint32_t row = blockIdx.x, head = blockIdx.y, d = threadIdx.x, hidden = heads * 128;
    const uint32_t warp = d >> 5, lane = d & 31;
    const int first = int(row / chunk * chunk) - int(left) + 1;
    __shared__ float red_ac[32][5], red_bd[32][5], probabilities[32];
    const float query = __fmul_rn(__fmul_rn(__bfloat162float(q[uint64_t(row)*hidden+head*128+d]), q_scale),
        __bfloat162float(dim_scale[d]));
    for (uint32_t c = 0; c < context; ++c) {
        const int key = first + int(c), lag = int(row) - key;
        const bool valid = key >= 0 && key < int(rows) && mask[key] && lag >= 0 && lag < int(left)-1;
        float ac = 0.0f, bd = 0.0f;
        if (valid) {
            ac = __fmul_rn(query, __fmul_rn(__bfloat162float(k[uint64_t(key)*hidden+head*128+d]), k_scale));
            bd = __fmul_rn(query, __bfloat162float(relative[uint64_t(int(relative_rows)-1-lag)*hidden+head*128+d]));
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            ac += __shfl_down_sync(FF_WARP_MASK, ac, offset);
            bd += __shfl_down_sync(FF_WARP_MASK, bd, offset);
        }
        if (lane == 0) {
            red_ac[c][warp] = ac;
            red_bd[c][warp] = bd;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float logit = -INFINITY;
        if (lane < context) {
            const int key = first + int(lane), lag = int(row) - key;
            const bool valid = key >= 0 && key < int(rows) && mask[key] && lag >= 0 && lag < int(left)-1;
            if (valid) {
                const float content = (red_ac[lane][0] + red_ac[lane][1]) + (red_ac[lane][2] + red_ac[lane][3]);
                const float position = (red_bd[lane][0] + red_bd[lane][1]) + (red_bd[lane][2] + red_bd[lane][3]);
                logit = cap * tanhf((content + position) / cap);
            } else {
                logit = invalid;
            }
        }
        float peak = logit;
        for (int offset = 16; offset > 0; offset /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(FF_WARP_MASK, peak, offset));
        const float weight = (lane < context) ? expf(logit - peak) : 0.0f;
        float sum = weight;
        for (int offset = 16; offset > 0; offset /= 2)
            sum += __shfl_xor_sync(FF_WARP_MASK, sum, offset);
        if (lane < context) probabilities[lane] = weight / sum;
    }
    __syncthreads();
    float result = 0.0f;
    for (uint32_t c = 0; c < context; ++c) {
        const int key = first + int(c);
        if (key >= 0 && key < int(rows)) result = __fmaf_rn(probabilities[c],
            __bfloat162float(v[uint64_t(key)*hidden+head*128+d]), result);
    }
    output[uint64_t(row)*hidden+head*128+d] = __float2bfloat16_rn(result);
}

constexpr int DH  = 128;                // head_dim
constexpr int TP  = 16;                 // lanes cooperating on one key position
constexpr float SCALE = 0.08838834764831845f;   // 1/sqrt(128)

// Eight physical 16-bit words occupy one 16-byte vector.
__device__ __forceinline__ void unpack_bf8(const uint4 r, float* out) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = ff_storedx2_to_f32(h[i]);
    out[2 * i]     = f.x;
    out[2 * i + 1] = f.y;
  }
}
__device__ __forceinline__ void ld_bf8(const bf16* __restrict__ p, float* out) {
  unpack_bf8(*reinterpret_cast<const uint4*>(p), out);
}
__device__ __forceinline__ void ld_bf4(const bf16* __restrict__ p, float* out) {
  const uint2 r = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&r);
  const float2 f0 = ff_storedx2_to_f32(h[0]);
  const float2 f1 = ff_storedx2_to_f32(h[1]);
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}
__device__ __forceinline__ void st_f8(float* __restrict__ p, const float* v) {
  *reinterpret_cast<float4*>(p)     = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ void st_f4(float* __restrict__ p, const float* v) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
// VPR physical words widen to FP32 in 16-byte or 8-byte loads.
template <int VPR>
__device__ __forceinline__ void ld_vec(const bf16* __restrict__ p, float* out) {
  static_assert(VPR % 4 == 0, "VPR must be a multiple of 4 for vectorized loads");
  if constexpr (VPR % 8 == 0) {
#pragma unroll
    for (int j = 0; j < VPR; j += 8) ld_bf8(p + j, out + j);
  } else {
#pragma unroll
    for (int j = 0; j < VPR; j += 4) ld_bf4(p + j, out + j);
  }
}
template <int VPR>
__device__ __forceinline__ void st_vec(float* __restrict__ p, const float* v) {
  if constexpr (VPR % 8 == 0) {
#pragma unroll
    for (int j = 0; j < VPR; j += 8) st_f8(p + j, v + j);
  } else {
#pragma unroll
    for (int j = 0; j < VPR; j += 4) st_f4(p + j, v + j);
  }
}

constexpr float FD_LOG2_E = 1.4426950408889634f;
constexpr float FD_LN2    = 0.6931471805599453f;

__device__ __forceinline__ float fd_exp2f(float x) {
#if defined(__HIP__)
  return __builtin_amdgcn_exp2f(x);
#else
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#endif
}

// QP = q heads per block sharing one kv head; U = key positions per lane group per iteration.
template <int DH, int QP, int U, bool WINDOW>
__device__ __forceinline__ void fd_phase1_body(
    const bf16* __restrict__ q, const bf16* __restrict__ Kc, const bf16* __restrict__ Vc,
    float* __restrict__ p_m, float* __restrict__ p_l, float* __restrict__ p_o,
    int L, int chunk, int nchunks, int gqa,
    int k_head_stride, int k_pos_stride, int v_head_stride, int v_pos_stride,
    int first_pos, int ring_tokens, float scale = SCALE) {
  constexpr int TP = DH >= 256 ? 32 : 16;
  constexpr int VPR = DH / TP;
  const int ch      = blockIdx.x;
  const int qh0     = blockIdx.y * QP;
  const int kv      = qh0 / gqa;                    // QP divides gqa => all QP heads share kv
  const int pos_beg = ch * chunk;
  const int pos_end = min(pos_beg + chunk, L);

  const int tid  = threadIdx.x;
  const int lane = tid % TP;
  const int grp  = tid / TP;
  const int dim0 = lane * VPR;
  const int ngrp = DH >= 256 ? 4 : blockDim.x / TP;
  extern __shared__ float fd_sm[];
  if constexpr (DH >= 256) {
    bf16* shared_q = reinterpret_cast<bf16*>(fd_sm);
    if (tid < DH / 8) {
#pragma unroll
      for (int h = 0; h < QP; ++h)
        reinterpret_cast<uint4*>(shared_q + h * DH)[tid] =
            reinterpret_cast<const uint4*>(q + (qh0 + h) * DH)[tid];
    }
    __syncthreads();
  }

  const bf16* __restrict__ Krow = Kc + kv * k_head_stride + dim0;
  const bf16* __restrict__ Vrow = Vc + kv * v_head_stride + dim0;

  // Q is pre-scaled by scale * log2(e) for base-2 exp in the key loop.
  const float q_scale = scale * FD_LOG2_E;
  float qr[QP][VPR];
  float acc[QP][VPR];
  float mx[QP], ls[QP];
#pragma unroll
  for (int h = 0; h < QP; ++h) {
    if constexpr (DH >= 256)
      ld_vec<VPR>(reinterpret_cast<bf16*>(fd_sm) + h * DH + dim0, qr[h]);
    else
      ld_vec<VPR>(q + (qh0 + h) * DH + dim0, qr[h]);
#pragma unroll
    for (int j = 0; j < VPR; ++j) qr[h][j] *= q_scale;
    mx[h] = -3.0e38f;                              // finite sentinel: never NaN in m - m'
    ls[h] = 0.0f;
#pragma unroll
    for (int j = 0; j < VPR; ++j) acc[h][j] = 0.0f;
  }

  // Trip count is block-uniform; all lanes are converged at the shuffles.
  const int step  = ngrp * U;
  const int niter = (pos_end > pos_beg) ? ((pos_end - pos_beg + step - 1) / step) : 0;

  for (int it = 0; it < niter; ++it) {
    const int base = pos_beg + grp + it * step;

    // Non-window QP in {1, 2} hoist raw V loads; QP==1 also defers K unpack via kr_raw.
    constexpr bool OVERLAP_V_RAW = (DH < 256) && !WINDOW && (QP == 1 || QP == 2);
    constexpr bool RAW_K_V_OVERLAP = OVERLAP_V_RAW && (QP == 1);
    constexpr bool OVERLAP_V = (DH < 256) && !(WINDOW && (QP == 1 || QP == 2));
    float kf[RAW_K_V_OVERLAP ? 1 : U][VPR];
    uint4 kr_raw[RAW_K_V_OVERLAP ? U : 1];
    uint4 vr_raw[U];
    bool  ok[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int pos = base + u * ngrp;
      ok[u] = (pos < pos_end);
      int cache_pos = pos;
      if constexpr (WINDOW) {
        cache_pos = first_pos + pos;
        if (cache_pos >= ring_tokens) cache_pos -= ring_tokens;
      }
      if constexpr (DH < 256) {
        if (ok[u]) {
          if constexpr (RAW_K_V_OVERLAP) {
            static_assert(VPR == 8, "OVERLAP_V_RAW requires VPR == 8");
            kr_raw[u] = *reinterpret_cast<const uint4*>(Krow + (size_t)cache_pos * k_pos_stride);
            vr_raw[u] = *reinterpret_cast<const uint4*>(Vrow + (size_t)cache_pos * v_pos_stride);
          } else {
            ld_vec<VPR>(Krow + (size_t)cache_pos * k_pos_stride, kf[u]);
            if constexpr (OVERLAP_V_RAW) {
              static_assert(VPR == 8, "OVERLAP_V_RAW requires VPR == 8");
              vr_raw[u] = *reinterpret_cast<const uint4*>(Vrow + (size_t)cache_pos * v_pos_stride);
            }
          }
        } else if constexpr (!RAW_K_V_OVERLAP) {
#pragma unroll
          for (int j = 0; j < VPR; ++j) kf[u][j] = 0.0f;
        }
      } else {
        ld_vec<VPR>(Krow + (size_t)(ok[u] ? cache_pos : 0) * k_pos_stride, kf[u]);
      }
    }

#pragma unroll
    for (int u = 0; u < U; ++u) {
      float s[QP];
#pragma unroll
      for (int h = 0; h < QP; ++h) s[h] = 0.0f;
      if constexpr (RAW_K_V_OVERLAP) {
        if (ok[u]) {
          float ku[VPR];
          unpack_bf8(kr_raw[u], ku);
#pragma unroll
          for (int j = 0; j < VPR; ++j)
#pragma unroll
            for (int h = 0; h < QP; ++h) s[h] = fmaf(qr[h][j], ku[j], s[h]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < VPR; ++j)
#pragma unroll
          for (int h = 0; h < QP; ++h) s[h] = fmaf(qr[h][j], kf[u][j], s[h]);
      }

      float vf[VPR];
      if constexpr (OVERLAP_V && !OVERLAP_V_RAW) {
        if (ok[u]) {
          const int pos = base + u * ngrp;
          int cache_pos = pos;
          if constexpr (WINDOW) {
            cache_pos = first_pos + pos;
            if (cache_pos >= ring_tokens) cache_pos -= ring_tokens;
          }
          ld_vec<VPR>(Vrow + (size_t)cache_pos * v_pos_stride, vf);
        }
      }

      // Butterfly over the TP lanes of one group; off < TP keeps a warp's two groups independent.
#pragma unroll
      for (int h = 0; h < QP; ++h)
#pragma unroll
        for (int off = TP / 2; off > 0; off >>= 1)
          s[h] += __shfl_xor_sync(FF_WARP_MASK, s[h], off);

      if constexpr (DH < 256) {
        if (ok[u]) {
          if constexpr (OVERLAP_V) {
            if constexpr (OVERLAP_V_RAW) unpack_bf8(vr_raw[u], vf);
#pragma unroll
            for (int h = 0; h < QP; ++h) {
              const float mn = fmaxf(mx[h], s[h]);
              const float cf = fd_exp2f(mx[h] - mn);
              const float pf = fd_exp2f(s[h] - mn);
              mx[h] = mn;
              ls[h] = ls[h] * cf + pf;
#pragma unroll
              for (int j = 0; j < VPR; ++j)
                acc[h][j] = fmaf(acc[h][j], cf, pf * vf[j]);
            }
          } else {
            float cf[QP], pf[QP];
#pragma unroll
            for (int h = 0; h < QP; ++h) {
              const float mn = fmaxf(mx[h], s[h]);
              cf[h] = fd_exp2f(mx[h] - mn);
              pf[h] = fd_exp2f(s[h] - mn);
              mx[h] = mn;
              ls[h] = ls[h] * cf[h] + pf[h];
            }
            const int pos = base + u * ngrp;
            int cache_pos = pos;
            if constexpr (WINDOW) {
              cache_pos = first_pos + pos;
              if (cache_pos >= ring_tokens) cache_pos -= ring_tokens;
            }
            ld_vec<VPR>(Vrow + (size_t)cache_pos * v_pos_stride, vf);
#pragma unroll
            for (int h = 0; h < QP; ++h)
#pragma unroll
              for (int j = 0; j < VPR; ++j)
                acc[h][j] = fmaf(acc[h][j], cf[h], pf[h] * vf[j]);
          }
        }
      } else {
        float cf[QP], pf[QP];
#pragma unroll
        for (int h = 0; h < QP; ++h) {
          cf[h] = 0.0f;
          pf[h] = 0.0f;
          if (lane == 0) {
            const float sp = ok[u] ? s[h] : -INFINITY;
            const float mn = fmaxf(mx[h], sp);
            cf[h] = fd_exp2f(mx[h] - mn);
            pf[h] = fd_exp2f(sp - mn);
            mx[h] = mn;
            ls[h] = ls[h] * cf[h] + pf[h];
          }
          cf[h] = __shfl_sync(FF_WARP_MASK, cf[h], 0);
          pf[h] = __shfl_sync(FF_WARP_MASK, pf[h], 0);
        }
        const int pos = base + u * ngrp;
        int cache_pos = pos;
        if constexpr (WINDOW) {
          cache_pos = first_pos + pos;
          if (cache_pos >= ring_tokens) cache_pos -= ring_tokens;
        }
        ld_vec<VPR>(Vrow + (size_t)(ok[u] ? cache_pos : 0) * v_pos_stride, vf);
#pragma unroll
        for (int h = 0; h < QP; ++h)
#pragma unroll
          for (int j = 0; j < VPR; ++j)
            acc[h][j] = fmaf(acc[h][j], cf[h], pf[h] * vf[j]);
      }
    }
  }

  // Online-softmax merge of the per-group partials (disjoint position sets).
  // Level 1: the two TP-lane groups of a warp exchange via shuffles; both halves hold the result.
  if constexpr (TP == 16) {
#pragma unroll
  for (int h = 0; h < QP; ++h) {
    const float pm = __shfl_xor_sync(FF_WARP_MASK, mx[h], TP);
    const float pl = __shfl_xor_sync(FF_WARP_MASK, ls[h], TP);
    const float M  = fmaxf(mx[h], pm);
    const float c  = fd_exp2f(mx[h] - M);        // 1 when both sentinels
    const float pc = fd_exp2f(pm - M);
    float pa[VPR];
#pragma unroll
    for (int j = 0; j < VPR; ++j) pa[j] = __shfl_xor_sync(FF_WARP_MASK, acc[h][j], TP);
    ls[h] = ls[h] * c + pl * pc;
#pragma unroll
    for (int j = 0; j < VPR; ++j) acc[h][j] = acc[h][j] * c + pa[j] * pc;
    mx[h] = M;
  }
  } else {
#pragma unroll
    for (int h = 0; h < QP; ++h) {
      mx[h] = __shfl_sync(FF_WARP_MASK, mx[h], 0);
      ls[h] = __shfl_sync(FF_WARP_MASK, ls[h], 0);
    }
  }
  // Level 2: cross-warp merge through dynamic shared memory (warp 0 for QP=1; warp-parallel for QP>1).
  const int warp   = tid / 32;
  const int lane32 = tid % 32;
  const int nw     = DH >= 256 ? 4 : blockDim.x / 32;
  float* sa  = fd_sm + (DH >= 256 ? QP * DH / 2 : 0); // [QP][nw][DH]
  float* smm = sa + QP * nw * DH;                  // [QP][nw]
  float* sll = smm + QP * nw;                      // [QP][nw]
  if (lane32 < TP) {   // one group per warp writes; both halves hold the same merged shard
#pragma unroll
    for (int h = 0; h < QP; ++h) {
      if (lane32 == 0) { smm[h * nw + warp] = mx[h]; sll[h * nw + warp] = ls[h]; }
#pragma unroll
      for (int j = 0; j < VPR; ++j) sa[(h * nw + warp) * DH + lane32 * VPR + j] = acc[h][j];
    }
  }
  __syncthreads();
  if constexpr (QP == 1) {
    if (warp != 0 || lane32 >= TP) return;
    if constexpr (DH >= 256) {
      // DH >= 256: nw == 4; smm and sll are read as one 16-byte-aligned float4 each.
      const float4 vmm = *reinterpret_cast<const float4*>(smm);
      const float4 vll = *reinterpret_cast<const float4*>(sll);
      const float pm[3] = {vmm.y, vmm.z, vmm.w};
      const float pl[3] = {vll.y, vll.z, vll.w};
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const float M  = fmaxf(mx[0], pm[k]);
        const float c  = fd_exp2f(mx[0] - M), pc = fd_exp2f(pm[k] - M);
        ls[0] = ls[0] * c + pl[k] * pc;
#pragma unroll
        for (int j = 0; j < VPR; ++j)
          acc[0][j] = acc[0][j] * c + sa[(k + 1) * DH + lane32 * VPR + j] * pc;
        mx[0] = M;
      }
    } else {
      for (int w = 1; w < nw; ++w) {
        const float pm = smm[w], pl = sll[w];
        const float M  = fmaxf(mx[0], pm);
        const float c  = fd_exp2f(mx[0] - M), pc = fd_exp2f(pm - M);
        ls[0] = ls[0] * c + pl * pc;
#pragma unroll
        for (int j = 0; j < VPR; ++j)
          acc[0][j] = acc[0][j] * c + sa[w * DH + lane32 * VPR + j] * pc;
        mx[0] = M;
      }
    }
    // Partials: m, l [n_q_heads][nchunks]; acc [n_q_heads][nchunks][head_dim]; m stored in natural-log units.
    const size_t part = (size_t)qh0 * nchunks + ch;
    if (lane32 == 0) {
      p_m[part] = (ls[0] > 0.0f) ? (mx[0] * FD_LN2) : -3.0e38f;
      p_l[part] = ls[0];
    }
    st_vec<VPR>(p_o + part * DH + lane32 * VPR, acc[0]);
  } else {
    if (lane32 >= TP) return;
    for (int h = warp; h < QP; h += nw) {
      float m_acc = smm[h * nw];
      float l_acc = sll[h * nw];
      float o_acc[VPR];
#pragma unroll
      for (int j = 0; j < VPR; ++j) o_acc[j] = sa[(h * nw) * DH + lane32 * VPR + j];
      for (int w = 1; w < nw; ++w) {
        const float pm = smm[h * nw + w], pl = sll[h * nw + w];
        const float M  = fmaxf(m_acc, pm);
        const float c  = fd_exp2f(m_acc - M), pc = fd_exp2f(pm - M);
        l_acc = l_acc * c + pl * pc;
#pragma unroll
        for (int j = 0; j < VPR; ++j)
          o_acc[j] = o_acc[j] * c + sa[(h * nw + w) * DH + lane32 * VPR + j] * pc;
        m_acc = M;
      }
      // Partials: m, l [n_q_heads][nchunks]; acc [n_q_heads][nchunks][head_dim]; m stored in natural-log units.
      const size_t part = (size_t)(qh0 + h) * nchunks + ch;
      if (lane32 == 0) {
        p_m[part] = (l_acc > 0.0f) ? (m_acc * FD_LN2) : -3.0e38f;
        p_l[part] = l_acc;
      }
      st_vec<VPR>(p_o + part * DH + lane32 * VPR, o_acc);
    }
  }
}

// One block per q head; blockDim.x = DH*G2, G2 groups split the chunk range.
// Dynamic smem: 2*nchunks (m, l) + blockDim.x floats.
template <int DH, bool SINK>
__device__ __forceinline__ void fd_phase2_body(const float* __restrict__ p_m,
                                               const float* __restrict__ p_l,
                                               const float* __restrict__ p_o,
                                               const bf16* __restrict__ sinks,
                                               bf16* __restrict__ o, int nchunks,
                                               float* __restrict__ output_lse = nullptr) {
  extern __shared__ float sm[];
  const int qh  = blockIdx.x;
  const int tid = threadIdx.x;
  const int nt  = DH >= 256 ? DH : blockDim.x;
  const int G2  = nt / DH;
  const int g   = tid / DH;
  const int d   = tid % DH;

  float* sm_ = sm;
  float* sl_ = sm + nchunks;
  float* red = sm + 2 * nchunks;

  for (int h = tid; h < nchunks; h += nt) {
    sm_[h] = p_m[qh * nchunks + h];
    sl_[h] = p_l[qh * nchunks + h];
  }
  __syncthreads();

  float mm = -3.0e38f;
  for (int h = tid; h < nchunks; h += nt) mm = fmaxf(mm, sm_[h]);
  red[tid] = mm;
  __syncthreads();
  for (int s = nt / 2; s > 0; s >>= 1) {
    if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
    __syncthreads();
  }
  float sink = -3.0e38f;
  if constexpr (SINK) sink = __bfloat162float(sinks[qh]);
  float M = red[0];
  if constexpr (SINK) M = fmaxf(M, sink);

  float pv = 0.0f;
  for (int h = tid; h < nchunks; h += nt) pv += sl_[h] * __expf(sm_[h] - M);
  if constexpr (SINK) {
    if (tid == 0) pv += __expf(sink - M);
  }
  __syncthreads();      // all threads have read red[0] before red[] is reused
  red[tid] = pv;
  __syncthreads();
  for (int s = nt / 2; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  const float lse = red[0];                        // sum_h l_h * exp(m_h - M)
  __syncthreads();      // all threads have read red[0] before the G2 reduction reuses red[]

  float acc = 0.0f;
  for (int h = g; h < nchunks; h += G2) {
    const float w = __expf(sm_[h] - M);
    acc = fmaf(w, p_o[((size_t)qh * nchunks + h) * DH + d], acc);
  }
  if (G2 > 1) {
    red[tid] = acc;
    __syncthreads();
#pragma unroll
    for (int k = 1; k < G2; ++k) acc += red[k * DH + d];
  }

  const float inv = (lse > 0.0f) ? (1.0f / lse) : 0.0f;
  if (g == 0) o[qh * DH + d] = ff_f32_to_stored(acc * inv);   // only group 0 holds the reduced acc
  if (output_lse && tid == 0) output_lse[qh] = M + logf(lse);
}

#define FD_RING_256(QP) \
extern "C" __global__ void flash_decode_ring_d256_q##QP( \
    const bf16* q,const bf16* k,const bf16* v,float* scratch, \
    const int* position,int heads,int kv_heads,int ring,int chunk,float scale) { \
  const int p = *position; \
  if (blockDim.x != 128 || p < 0 || p == 2147483647 || ring <= 0 || chunk <= 0 || \
      heads <= 0 || kv_heads <= 0 || heads % kv_heads || \
      (heads / kv_heads) % QP || !(scale > 0.0f)) {__trap();return;} \
  const int length = min(p + 1,ring); \
  const int parts = (length + chunk - 1) / chunk; \
  if (blockIdx.x >= parts) return; \
  fd_phase1_body<256,QP,(QP == 1 ? 2 : 1),true>( \
      q,k,v,scratch,scratch + heads * parts,scratch + 2 * heads * parts, \
      length,chunk,parts,heads / kv_heads,ring * 256,256,ring * 256,256, \
      (p + 1 - length) % ring,ring,scale); \
}
FD_RING_256(1)
FD_RING_256(2)
FD_RING_256(4)
FD_RING_256(8)

extern "C" __global__ void flash_decode_ring_d256_merge(
    const float* scratch,bf16* out,float* lse,const int* position,int heads,int ring,int chunk) {
  const int p = *position;
  if (blockDim.x != 256 || p < 0 || p == 2147483647 || ring <= 0 || chunk <= 0 || heads <= 0) {__trap();return;}
  const int parts = (min(p + 1,ring) + chunk - 1) / chunk;
  fd_phase2_body<256,false>(scratch,scratch + heads * parts,
      scratch + 2 * heads * parts,nullptr,out,parts,lse);
}

#define FD_CAUSAL_512(QP) \
extern "C" __global__ void flash_decode_d512_q##QP( \
    const bf16* q,const bf16* k,const bf16* v,float* scratch, \
    const int* position,int heads,int kv_heads,int capacity,int chunk,float scale) { \
  const int p = *position; \
  if (blockDim.x != 128 || p < 0 || p == 2147483647 || capacity <= 0 || chunk <= 0 || \
      p >= capacity || heads <= 0 || kv_heads <= 0 || heads % kv_heads || \
      (heads / kv_heads) % QP || !(scale > 0.0f)) {__trap();return;} \
  const int length = p + 1; \
  const int parts = (length + chunk - 1) / chunk; \
  if (blockIdx.x >= parts) return; \
  fd_phase1_body<512,QP,(QP == 1 ? 2 : 1),false>( \
      q,k,v,scratch,scratch + heads * parts,scratch + 2 * heads * parts, \
      length,chunk,parts,heads / kv_heads,capacity * 512,512,capacity * 512,512, \
      0,1,scale); \
}
FD_CAUSAL_512(1)
FD_CAUSAL_512(2)
FD_CAUSAL_512(4)

extern "C" __global__ void flash_decode_d512_merge(
    const float* scratch,bf16* out,float* lse,const int* position,int heads,int capacity,int chunk) {
  const int p = *position;
  if (blockDim.x != 512 || p < 0 || p == 2147483647 || capacity <= 0 || chunk <= 0 ||
      p >= capacity || heads <= 0) {__trap();return;}
  const int parts = (p + 1 + chunk - 1) / chunk;
  fd_phase2_body<512,false>(scratch,scratch + heads * parts,
      scratch + 2 * heads * parts,nullptr,out,parts,lse);
}

// QP is baked into the symbol name; every other dimension and stride is an argument.
#define FD_GUARD(QP) do { \
  if (head_dim != DH || n_q_heads <= 0 || n_kv_heads <= 0 || \
      (n_q_heads % n_kv_heads) != 0 || gqa != (n_q_heads / n_kv_heads) || \
      (gqa % (QP)) != 0) __trap(); \
} while (0)

template <int DH, int QP>
__device__ __forceinline__ void fd_phase1_entry(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    float* __restrict__ scratch, int L, int chunk, int n_q_heads, int gqa,
    int k_head_stride, int k_pos_stride, int v_head_stride, int v_pos_stride) {
  constexpr int U = (QP == 1) ? 2 : 1;            // pipeline depth baked per variant
  const int nchunks = (L + chunk - 1) / chunk;
  // Block-uniform, before any __syncthreads: blocks past nchunks write no partials.
  if (blockIdx.x >= nchunks) return;
  float* p_m = scratch;
  float* p_l = scratch + (size_t)n_q_heads * nchunks;
  float* p_o = scratch + 2 * (size_t)n_q_heads * nchunks;
  fd_phase1_body<DH, QP, U, false>(
      q, k, v, p_m, p_l, p_o, L, chunk, nchunks, gqa,
      k_head_stride, k_pos_stride, v_head_stride, v_pos_stride, 0, 1);
}

template <int DH, int QP>
__device__ __forceinline__ void fd_window_phase1_entry(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    float* __restrict__ scratch, int L, int chunk, int n_q_heads, int gqa,
    int k_head_stride, int k_pos_stride, int v_head_stride, int v_pos_stride,
    const int* __restrict__ position, int ring_tokens) {
  constexpr int U = (QP == 1) ? 2 : 1;
  const int nchunks = (L + chunk - 1) / chunk;
  if (blockIdx.x >= nchunks) return;
  const int logical_length = *position + 1;
  const int first_pos = (logical_length - L) % ring_tokens;
  float* p_m = scratch;
  float* p_l = scratch + (size_t)n_q_heads * nchunks;
  float* p_o = scratch + 2 * (size_t)n_q_heads * nchunks;
  fd_phase1_body<DH, QP, U, true>(
      q, k, v, p_m, p_l, p_o, L, chunk, nchunks, gqa,
      k_head_stride, k_pos_stride, v_head_stride, v_pos_stride,
      first_pos, ring_tokens);
}

#define FD_P1_EXPORTS(QP)                                                                   \
extern "C" __global__ void flash_decode_phase1_q##QP(                                       \
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,      \
    float* __restrict__ scratch, const int* __restrict__ len_dev,                           \
    int n_q_heads, int n_kv_heads, int gqa, int head_dim,                                   \
    int k_head_stride, int k_pos_stride, int v_head_stride, int v_pos_stride, int chunk) {  \
  FD_GUARD(QP);                                                                             \
  fd_phase1_entry<DH, QP>(q, k, v, scratch, *len_dev, chunk, n_q_heads, gqa,               \
                           k_head_stride, k_pos_stride, v_head_stride, v_pos_stride);       \
}

FD_P1_EXPORTS(1)
FD_P1_EXPORTS(2)
FD_P1_EXPORTS(4)
FD_P1_EXPORTS(8)

#define FD_WINDOW_P1_EXPORTS(QP)                                                              \
extern "C" __global__ void flash_decode_window_phase1_q##QP(                                  \
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,        \
    float* __restrict__ scratch, const int* __restrict__ len_dev,                             \
    int n_q_heads, int n_kv_heads, int gqa, int head_dim,                                     \
    int k_head_stride, int k_pos_stride, int v_head_stride, int v_pos_stride, int chunk,      \
    const int* position, int ring_tokens) {                                                    \
  FD_GUARD(QP);                                                                                \
  fd_window_phase1_entry<DH, QP>(                                                             \
      q, k, v, scratch, *len_dev, chunk, n_q_heads, gqa,                                      \
      k_head_stride, k_pos_stride, v_head_stride, v_pos_stride, position, ring_tokens);       \
}

FD_WINDOW_P1_EXPORTS(1)
FD_WINDOW_P1_EXPORTS(2)
FD_WINDOW_P1_EXPORTS(4)
FD_WINDOW_P1_EXPORTS(8)

__device__ __forceinline__ float sink_logit(const bf16* sinks, int head) {
  return __bfloat162float(sinks[head]);
}
__device__ __forceinline__ float sink_logit(const float* sinks, int head) { return sinks[head]; }

template <typename SinkT>
__device__ __forceinline__ void attention_sink_rescale_body(
    const float* __restrict__ lse, const SinkT* __restrict__ sinks,
    bf16* __restrict__ output, int rows, int heads) {
  if (rows < 1 || heads < 1 || (blockDim.x & 31) != 0) __trap();
  const long long extent = (long long)rows * heads * 128;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < extent;
       i += (long long)gridDim.x * blockDim.x) {
    const int row = (int)(i / (heads * 128));
    const int head = (int)(i / 128) % heads;
    const float logit = sink_logit(sinks, head);
    const float denominator = 1.0f + __expf(logit - lse[(long long)head * rows + row]);
    output[i] = ff_f32_to_stored(ff_stored_to_f32(output[i]) / denominator);
  }
}

extern "C" __global__ void attention_sink_rescale(
    const float* __restrict__ lse, const bf16* __restrict__ sinks,
    bf16* __restrict__ output, int rows, int heads) {
  attention_sink_rescale_body(lse, sinks, output, rows, heads);
}

extern "C" __global__ void attention_sink_rescale_f32(
    const float* __restrict__ lse, const float* __restrict__ sinks,
    bf16* __restrict__ output, int rows, int heads) {
  attention_sink_rescale_body(lse, sinks, output, rows, heads);
}


template <int DH>
__device__ __forceinline__ void fd_phase2_entry(float* __restrict__ scratch,
                                                bf16* __restrict__ o, int L, int chunk,
                                                int n_q_heads) {
  const int nchunks = (L + chunk - 1) / chunk;
  const float* p_m = scratch;
  const float* p_l = scratch + (size_t)n_q_heads * nchunks;
  const float* p_o = scratch + 2 * (size_t)n_q_heads * nchunks;
  fd_phase2_body<DH, false>(p_m, p_l, p_o, nullptr, o, nchunks);
}

template <int DH>
__device__ __forceinline__ void fd_sink_phase2_entry(
    float* __restrict__ scratch, bf16* __restrict__ o, const bf16* __restrict__ sinks,
    int L, int chunk, int n_q_heads) {
  const int nchunks = (L + chunk - 1) / chunk;
  const float* p_m = scratch;
  const float* p_l = scratch + (size_t)n_q_heads * nchunks;
  const float* p_o = scratch + 2 * (size_t)n_q_heads * nchunks;
  fd_phase2_body<DH, true>(p_m, p_l, p_o, sinks, o, nchunks);
}

extern "C" __global__ void flash_decode_phase2(float* __restrict__ scratch,
                                                bf16* __restrict__ o,
                                                const int* __restrict__ len_dev,
                                                int n_q_heads, int n_kv_heads, int gqa,
                                                int head_dim, int chunk) {
  FD_GUARD(1);
  fd_phase2_entry<DH>(scratch, o, *len_dev, chunk, n_q_heads);
}

extern "C" __global__ void flash_decode_sink_phase2(float* __restrict__ scratch,
                                                    bf16* __restrict__ o,
                                                    const bf16* __restrict__ sinks,
                                                    const int* __restrict__ len_dev,
                                                    int n_q_heads, int n_kv_heads, int gqa,
                                                    int head_dim, int chunk) {
  FD_GUARD(1);
  fd_sink_phase2_entry<DH>(scratch, o, sinks, *len_dev, chunk, n_q_heads);
}

#undef FD_P1_EXPORTS
#undef FD_WINDOW_P1_EXPORTS
#undef FD_GUARD

// Multi-query flash decode: M query tokens share one KV cache, block-causal among the
// M new positions. KV holds positions [0, L+M); query qi (0 <= qi < M) attends
// [0, L+qi] inclusive.
//   q  : bf16 [M][16][128]; row (qi, qh) at q + qi*q_tok_stride + qh*q_head_stride (bf16 elements)
//   K,V: same layouts and stride rules as the single-token kernels
//   o  : bf16 [M][16][128]; row (qi, qh) at o + qi*o_tok_stride + qh*o_head_stride
// Phase 1: grid (nchunks, n_q_heads/QP, M); pos_end = min(pos_beg + chunk, L + qi + 1).
//   Chunks fully above a query's range run zero iterations and write the sentinel partial,
//   so phase 2 reads nchunks defined partials per (query, head).
// Phase 2: grid (n_q_heads*M); block eh = qi*n_q_heads + qh merges one (query, head) row.
// Scratch (fp32; NQ = 16, NC = nchunks = ceil((L+M)/chunk), row eh = qi*NQ + qh):
//   m [M*NQ][NC] | l [M*NQ][NC] | acc [M*NQ][NC][128]; size M*NQ*NC*(2+128) floats.
// M is identical in both phases; FD_GUARD_MQ calls __trap() on M outside [1, 16].
// Phase-1 grid.x may exceed nchunks; blocks with blockIdx.x >= nchunks return before any write.
// Phase-1 launch: block = threads (multiple of 32), grid = (nchunks, n_q_heads/qpack, M),
//   smem = qpack*(threads/32)*130*4 bytes <= 48 KB.
// Phase-2 launch: grid = n_q_heads*M, block = threads2 (power of two in [128, 1024]),
//   smem = (2*nchunks + threads2)*4 bytes <= 48 KB.

constexpr int MQ_MAX = 16;              // guard range for query tokens: 1..MQ_MAX

// QP = q heads per block sharing one kv head; U = key positions per lane group per
// iteration; blockIdx.z = query token.
template <int DH, int QP, int U>
__device__ __forceinline__ void fdmq_phase1_body(
    const bf16* __restrict__ q, const bf16* __restrict__ Kc, const bf16* __restrict__ Vc,
    float* __restrict__ p_m, float* __restrict__ p_l, float* __restrict__ p_o,
    int L, int chunk, int nchunks, int n_q_heads, int gqa,
    int q_tok_stride, int q_head_stride,
    int k_head_stride, int k_pos_stride, int v_head_stride, int v_pos_stride) {
  constexpr int VPR = DH / TP;
  const int ch      = blockIdx.x;
  const int qh0     = blockIdx.y * QP;
  const int qi      = blockIdx.z;                     // query token, 0 <= qi < M
  const int kv      = qh0 / gqa;                      // QP divides gqa => all QP heads share kv
  const int pos_beg = ch * chunk;
  // Query qi attends [0, L+qi] inclusive; p > L+qi is masked (dead slot below).
  const int pos_end = min(pos_beg + chunk, L + qi + 1);

  const int tid  = threadIdx.x;
  const int lane = tid % TP;
  const int grp  = tid / TP;
  const int dim0 = lane * VPR;
  const int ngrp = blockDim.x / TP;

  const bf16* __restrict__ Krow = Kc + kv * k_head_stride + dim0;
  const bf16* __restrict__ Vrow = Vc + kv * v_head_stride + dim0;
  const bf16* __restrict__ Qrow = q + (size_t)qi * q_tok_stride + dim0;

  constexpr float q_scale = SCALE * FD_LOG2_E;
  float qr[QP][VPR];
  float acc[QP][VPR];
  float mx[QP], ls[QP];
#pragma unroll
  for (int h = 0; h < QP; ++h) {
    ld_vec<VPR>(Qrow + (qh0 + h) * q_head_stride, qr[h]);
#pragma unroll
    for (int j = 0; j < VPR; ++j) qr[h][j] *= q_scale;
    mx[h] = -3.0e38f;                              // finite sentinel: never NaN in m - m'
    ls[h] = 0.0f;
#pragma unroll
    for (int j = 0; j < VPR; ++j) acc[h][j] = 0.0f;
  }

  // Trip count is block-uniform; niter = 0 above this query's range writes the sentinel
  // partial (m = -3e38, l = 0, acc = 0).
  const int step  = ngrp * U;
  const int niter = (pos_end > pos_beg) ? ((pos_end - pos_beg + step - 1) / step) : 0;

  for (int it = 0; it < niter; ++it) {
    const int base = pos_beg + grp + it * step;

    // All U K loads issue before the first use; dead tail lanes skip global reads.
    float kf[U][VPR];
    bool  ok[U];
    int   cpos[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int pos = base + u * ngrp;
      ok[u] = (pos < pos_end);
      cpos[u] = pos;
      if (ok[u]) {
        ld_vec<VPR>(Krow + (size_t)pos * k_pos_stride, kf[u]);
      } else {
#pragma unroll
        for (int j = 0; j < VPR; ++j) kf[u][j] = 0.0f;
      }
    }

#pragma unroll
    for (int u = 0; u < U; ++u) {
      float s[QP];
#pragma unroll
      for (int h = 0; h < QP; ++h) s[h] = 0.0f;
#pragma unroll
      for (int j = 0; j < VPR; ++j)
#pragma unroll
        for (int h = 0; h < QP; ++h) s[h] = fmaf(qr[h][j], kf[u][j], s[h]);

      // Load V after QK FMA before the reduction shuffles and rescaling.
      float vf[VPR];
      if (ok[u]) {
        ld_vec<VPR>(Vrow + (size_t)cpos[u] * v_pos_stride, vf);
      }

      // Butterfly over the TP lanes of one group; off < TP keeps a warp's two groups independent.
#pragma unroll
      for (int h = 0; h < QP; ++h)
#pragma unroll
        for (int off = TP / 2; off > 0; off >>= 1)
          s[h] += __shfl_xor_sync(FF_WARP_MASK, s[h], off);

      if (ok[u]) {
        float pf[QP];
#pragma unroll
        for (int h = 0; h < QP; ++h) {
          const float mn = fmaxf(mx[h], s[h]);
          const float cf = fd_exp2f(mx[h] - mn);
          const float p  = fd_exp2f(s[h] - mn);
          mx[h] = mn;
          ls[h] = ls[h] * cf + p;
          pf[h] = p;
#pragma unroll
          for (int j = 0; j < VPR; ++j) acc[h][j] *= cf;
        }
#pragma unroll
        for (int h = 0; h < QP; ++h)
#pragma unroll
          for (int j = 0; j < VPR; ++j)
            acc[h][j] = fmaf(pf[h], vf[j], acc[h][j]);
      }
    }
  }

  // Online-softmax merge of the per-group partials (disjoint position sets).
  // Level 1: the two TP-lane groups of a warp exchange via shuffles; both halves hold the result.
#pragma unroll
  for (int h = 0; h < QP; ++h) {
    const float pm = __shfl_xor_sync(FF_WARP_MASK, mx[h], TP);
    const float pl = __shfl_xor_sync(FF_WARP_MASK, ls[h], TP);
    const float M  = fmaxf(mx[h], pm);
    const float c  = fd_exp2f(mx[h] - M);        // 1 when both sentinels
    const float pc = fd_exp2f(pm - M);
    float pa[VPR];
#pragma unroll
    for (int j = 0; j < VPR; ++j) pa[j] = __shfl_xor_sync(FF_WARP_MASK, acc[h][j], TP);
    ls[h] = ls[h] * c + pl * pc;
#pragma unroll
    for (int j = 0; j < VPR; ++j) acc[h][j] = acc[h][j] * c + pa[j] * pc;
    mx[h] = M;
  }
  // Level 2: cross-warp merge through dynamic shared memory, parallelized across heads by warp.
  const int warp   = tid / 32;
  const int lane32 = tid % 32;
  const int nw     = blockDim.x / 32;
  extern __shared__ float fdmq_sm[];
  float* sa  = fdmq_sm;                            // [QP][nw][DH]
  float* smm = sa + QP * nw * DH;                  // [QP][nw]
  float* sll = smm + QP * nw;                      // [QP][nw]
  if (lane32 < TP) {   // one group per warp writes; both halves hold the same merged shard
#pragma unroll
    for (int h = 0; h < QP; ++h) {
      if (lane32 == 0) { smm[h * nw + warp] = mx[h]; sll[h * nw + warp] = ls[h]; }
#pragma unroll
      for (int j = 0; j < VPR; ++j) sa[(h * nw + warp) * DH + lane32 * VPR + j] = acc[h][j];
    }
  }
  __syncthreads();
  if (lane32 >= TP) return;
  for (int h = warp; h < QP; h += nw) {
    float m_acc = smm[h * nw];
    float l_acc = sll[h * nw];
    float o_acc[VPR];
#pragma unroll
    for (int j = 0; j < VPR; ++j) o_acc[j] = sa[(h * nw) * DH + lane32 * VPR + j];
    for (int w = 1; w < nw; ++w) {
      const float pm = smm[h * nw + w], pl = sll[h * nw + w];
      const float M  = fmaxf(m_acc, pm);
      const float c  = fd_exp2f(m_acc - M), pc = fd_exp2f(pm - M);
      l_acc = l_acc * c + pl * pc;
#pragma unroll
      for (int j = 0; j < VPR; ++j)
        o_acc[j] = o_acc[j] * c + sa[(h * nw + w) * DH + lane32 * VPR + j] * pc;
      m_acc = M;
    }
    // Partials: m, l [M*n_q_heads][nchunks]; acc [M*n_q_heads][nchunks][head_dim]; m stored in natural-log units.
    const size_t part = ((size_t)qi * n_q_heads + (qh0 + h)) * nchunks + ch;
    if (lane32 == 0) {
      p_m[part] = (l_acc > 0.0f) ? (m_acc * FD_LN2) : -3.0e38f;
      p_l[part] = l_acc;
    }
    st_vec<VPR>(p_o + part * DH + lane32 * VPR, o_acc);
  }
}

// One block per (query, head); blockIdx.x = eh = qi*n_q_heads + qh; blockDim.x = DH*G2,
// G2 groups split the chunk range. Dynamic smem: 2*nchunks (m, l) + blockDim.x floats.
template <int DH>
__device__ __forceinline__ void fdmq_phase2_body(const float* __restrict__ p_m,
                                                 const float* __restrict__ p_l,
                                                 const float* __restrict__ p_o,
                                                 bf16* __restrict__ o, int nchunks,
                                                 int n_q_heads,
                                                 int o_tok_stride, int o_head_stride) {
  extern __shared__ float fdmq_sm2[];
  const int eh  = blockIdx.x;
  const int qi  = eh / n_q_heads;
  const int qh  = eh % n_q_heads;
  const int tid = threadIdx.x;
  const int nt  = blockDim.x;
  const int G2  = nt / DH;
  const int g   = tid / DH;
  const int d   = tid % DH;

  float* sm_ = fdmq_sm2;
  float* sl_ = fdmq_sm2 + nchunks;
  float* red = fdmq_sm2 + 2 * nchunks;

  for (int h = tid; h < nchunks; h += nt) {
    sm_[h] = p_m[eh * nchunks + h];
    sl_[h] = p_l[eh * nchunks + h];
  }
  __syncthreads();

  float mm = -3.0e38f;
  for (int h = tid; h < nchunks; h += nt) mm = fmaxf(mm, sm_[h]);
  red[tid] = mm;
  __syncthreads();
  for (int s = nt / 2; s > 0; s >>= 1) {
    if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
    __syncthreads();
  }
  const float M = red[0];

  float pv = 0.0f;
  for (int h = tid; h < nchunks; h += nt) pv += sl_[h] * __expf(sm_[h] - M);
  __syncthreads();      // all threads have read red[0] before red[] is reused
  red[tid] = pv;
  __syncthreads();
  for (int s = nt / 2; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  const float lse = red[0];                        // sum_h l_h * exp(m_h - M)
  __syncthreads();      // all threads have read red[0] before the G2 reduction reuses red[]

  float acc = 0.0f;
  for (int h = g; h < nchunks; h += G2) {
    const float w = __expf(sm_[h] - M);
    acc = fmaf(w, p_o[((size_t)eh * nchunks + h) * DH + d], acc);
  }
  if (G2 > 1) {
    red[tid] = acc;
    __syncthreads();
#pragma unroll
    for (int k = 1; k < G2; ++k) acc += red[k * DH + d];
  }

  const float inv = (lse > 0.0f) ? (1.0f / lse) : 0.0f;
  // only group 0 holds the reduced acc
  if (g == 0) o[(size_t)qi * o_tok_stride + (size_t)qh * o_head_stride + d] =
      ff_f32_to_stored(acc * inv);
}

#define FD_GUARD_MQ(QP) do { \
  if (head_dim != DH || n_q_heads <= 0 || n_kv_heads <= 0 || \
      (n_q_heads % n_kv_heads) != 0 || gqa != (n_q_heads / n_kv_heads) || \
      (gqa % (QP)) != 0 || M < 1 || M > MQ_MAX) __trap(); \
} while (0)

template <int DH, int QP>
__device__ __forceinline__ void fdmq_phase1_entry(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    float* __restrict__ scratch, int L, int M, int chunk, int n_q_heads, int gqa,
    int q_tok_stride, int q_head_stride,
    int k_head_stride, int k_pos_stride, int v_head_stride, int v_pos_stride) {
  constexpr int U = (QP == 1) ? 2 : 1;            // pipeline depth baked per variant
  const int nchunks = (L + M + chunk - 1) / chunk;
  // Block-uniform, before any __syncthreads: blocks past nchunks write no partials.
  if (blockIdx.x >= nchunks) return;
  float* p_m = scratch;
  float* p_l = scratch + (size_t)M * n_q_heads * nchunks;
  float* p_o = scratch + 2 * (size_t)M * n_q_heads * nchunks;
  fdmq_phase1_body<DH, QP, U>(q, k, v, p_m, p_l, p_o, L, chunk, nchunks, n_q_heads, gqa,
                              q_tok_stride, q_head_stride,
                              k_head_stride, k_pos_stride, v_head_stride, v_pos_stride);
}

#define FD_MQ_P1_EXPORTS(QP)                                                                \
extern "C" __global__ void flash_decode_mq_phase1_q##QP(                                    \
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,      \
    float* __restrict__ scratch, const int* __restrict__ len_dev, int M,                    \
    int n_q_heads, int n_kv_heads, int gqa, int head_dim,                                   \
    int q_tok_stride, int q_head_stride,                                                    \
    int k_head_stride, int k_pos_stride, int v_head_stride, int v_pos_stride, int chunk) {  \
  FD_GUARD_MQ(QP);                                                                          \
  fdmq_phase1_entry<DH, QP>(q, k, v, scratch, *len_dev, M, chunk, n_q_heads, gqa,          \
                            q_tok_stride, q_head_stride,                                    \
                            k_head_stride, k_pos_stride, v_head_stride, v_pos_stride);      \
}

FD_MQ_P1_EXPORTS(1)
FD_MQ_P1_EXPORTS(2)
FD_MQ_P1_EXPORTS(4)
FD_MQ_P1_EXPORTS(8)

template <int DH>
__device__ __forceinline__ void fdmq_phase2_entry(float* __restrict__ scratch,
                                                  bf16* __restrict__ o, int L, int M,
                                                  int chunk, int n_q_heads,
                                                  int o_tok_stride, int o_head_stride) {
  const int nchunks = (L + M + chunk - 1) / chunk;
  const float* p_m = scratch;
  const float* p_l = scratch + (size_t)M * n_q_heads * nchunks;
  const float* p_o = scratch + 2 * (size_t)M * n_q_heads * nchunks;
  fdmq_phase2_body<DH>(p_m, p_l, p_o, o, nchunks, n_q_heads, o_tok_stride, o_head_stride);
}

extern "C" __global__ void flash_decode_mq_phase2(float* __restrict__ scratch,
                                                  bf16* __restrict__ o,
                                                  const int* __restrict__ len_dev, int M,
                                                  int n_q_heads, int n_kv_heads, int gqa,
                                                  int head_dim,
                                                  int o_tok_stride, int o_head_stride,
                                                  int chunk) {
  FD_GUARD_MQ(1);
  fdmq_phase2_entry<DH>(scratch, o, *len_dev, M, chunk, n_q_heads,
                        o_tok_stride, o_head_stride);
}

#undef FD_MQ_P1_EXPORTS
#undef FD_GUARD_MQ

#if defined(__HIP__) && defined(__GFX11__)
namespace prefill {
template <typename T>
struct ProblemT {
  const T* q;
  const T* k;
  const T* v;
  T* out;
  float* lse;
  uint32_t rows, capacity, q_stride, q_heads, group, start;
  const int* position;
};
using Problem = ProblemT<bf16>;
using ProblemF16 = ProblemT<__half>;
static_assert(sizeof(Problem) == 72);
static_assert(__builtin_offsetof(Problem, position) == 64);
static_assert(sizeof(ProblemF16) == 72);
static_assert(__builtin_offsetof(ProblemF16, position) == 64);
using B = short __attribute__((ext_vector_type(16)));
using A = float __attribute__((ext_vector_type(8)));
template <typename T> struct IsHalf { static constexpr bool value = false; };
template <> struct IsHalf<__half> { static constexpr bool value = true; };

// Matches device::logarithm (6-term atanh F32); gfx1100 OCML logf reaches lse_max=2.53e-7/2.83e-7 > 2.216e-7 limit.
__device__ __forceinline__ float hip_logarithm(float a) {
  uint32_t bits;
  __builtin_memcpy(&bits, &a, sizeof(bits));
  int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127;
  uint32_t m_bits = (bits & 0x007fffffu) | 0x3f800000u;
  float mantissa;
  __builtin_memcpy(&mantissa, &m_bits, sizeof(mantissa));
  if (mantissa > 1.4142135623730951f) {
    mantissa *= 0.5f;
    exponent += 1;
  }
  const float t = (mantissa - 1.0f) / (mantissa + 1.0f);
  const float square = t * t;
  const float series = 1.0f + square * (1.0f / 3.0f + square * (1.0f / 5.0f
      + square * (1.0f / 7.0f + square * (1.0f / 9.0f + square * (1.0f / 11.0f)))));
  return 2.0f * t * series + static_cast<float>(exponent) * 0.6931471805599453f;
}

// D256 uses eight-lane FP32 QK dots and BF16 WMMA PV.
// D128 reuses K storage for scores and keeps two BF16 probability planes.
template<int D, int MODE, bool EXPLICIT = false, bool PARTIAL = false, bool WINDOWED = false, typename T, int L = D>
__device__ void run(ProblemT<T> p, uint32_t extent, float scale = 0.0f,
    float* partials = nullptr, uint32_t parts = 1, uint32_t chunk = 0, uint32_t keys = 0,
    uint32_t right = 0) {
  if (p.position) {
    const int start = *p.position;
    if (start < 0) __trap();
    p.start = min(static_cast<uint32_t>(start), p.start);
  }
  constexpr int BQ = D == 128 ? 32 : 16;
  constexpr int BK = D == 128 ? 64 : (D == 256 ? 32 : 16);
  constexpr int KS = D == 128 ? D : D+8;
  constexpr int PLANES = D == 256 && !EXPLICIT ? 1 : 2;
  constexpr int PANELS = D == 512 ? 8 : (D == 64 ? 1 : (D == 96 ? 2 : 4));
  constexpr int CHANNEL = D == 128 ? 64 : (D == 96 ? 32 : D/4);
  __shared__ __align__(16) unsigned short memory[BQ*D + BK*KS + BK*D +
      PLANES*BQ*BK + 2*BQ + (D != 128 ? 2*BQ*BK : 0)];
  auto* qs = memory;
  auto* ks = qs + BQ*D;
  auto* vs = ks + BK*KS;
  auto* high = vs + BK*D;
  auto* low = high + BQ*BK;
  auto* alpha = reinterpret_cast<float*>(high + PLANES*BQ*BK);
  auto* score_memory = D != 128 ? alpha+BQ : reinterpret_cast<float*>(ks);
  const int tid = threadIdx.x, wave = tid/32, lane = tid%32;
  const uint32_t head = blockIdx.y, kv = head/p.group;
  const uint32_t query_base = PARTIAL ? 0 : blockIdx.x*BQ;
  const uint32_t partition = PARTIAL ? blockIdx.x : 0;
  const uint32_t expected_x = PARTIAL ? parts : (p.rows+BQ-1)/BQ;
  // The kernel reads cache rows [0, end) and writes only `out` and `lse`; rows and start bound the cache
  // only in the modes where `end` grows with them.
  if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
      (WINDOWED ? (gridDim.x < expected_x || gridDim.z == 0)
                : (gridDim.x != expected_x || gridDim.z != 1)) ||
      gridDim.y != p.q_heads ||
      p.group == 0 || p.rows == 0 || p.start > p.capacity ||
      (MODE == 6 ? keys > p.capacity
       : MODE == 1 ? extent > p.capacity
       : MODE == 2 ? (extent > p.capacity || p.rows > p.capacity-p.start)
       : p.rows > p.capacity-p.start) ||
      (PARTIAL && (p.rows > BQ || parts == 0 || chunk == 0 || chunk % BK != 0))) __trap();
  const uint32_t end = MODE == 6 ? keys : MODE == 1 ? extent : (MODE == 2 ? max(extent,p.start+p.rows) : p.start+p.rows);
  uint32_t first = (MODE == 3 || MODE == 6) && p.start+query_base > extent
      ? (p.start+query_base-extent)/BK*BK : 0;
  uint32_t limit = MODE == 6 ? end : MODE == 1 ? end : min(end, MODE == 2
      ? max(extent,p.start+query_base+BQ) : p.start+query_base+BQ);
  if constexpr (PARTIAL) {
    first = max(first,partition*chunk);
    limit = min(limit,(partition+1)*chunk);
  }
  for (int cell = tid; cell < BQ*D; cell += 128) {
    const uint32_t row = query_base + cell/D;
    qs[cell] = row < p.rows && cell%D < L ? reinterpret_cast<const unsigned short*>(p.q)[
        (size_t)row*p.q_stride + head*L + cell%D] : 0;
  }
  float peak = -INFINITY, denominator = 0.0f, correction = 0.0f;
  A output[PANELS] = {};
  const int q_slab = D == 128 ? wave/2 : 0;
  const int channel = D == 128 ? (wave%2)*64 : wave*CHANNEL;
  __syncthreads();
  for (uint32_t base = first; base < limit; base += BK) {
    for (int cell = tid; cell < BK*D; cell += 128) {
      const uint32_t key = base + cell/D;
      const size_t offset = ((size_t)kv*p.capacity + key)*L + cell%D;
      ks[(cell/D)*KS+cell%D] = key < end && cell%D < L ? reinterpret_cast<const unsigned short*>(p.k)[offset] : 0;
      vs[cell] = key < end && cell%D < L ? reinterpret_cast<const unsigned short*>(p.v)[offset] : 0;
    }
    __syncthreads();
    const auto store_score = [&](int row, int column, float value) {
      const uint32_t key = base+column, query = p.start+query_base+row;
      const bool visible = query_base+row < p.rows && key < end &&
          (MODE == 6 ? key+extent >= query && key <= query+right :
              (MODE == 1 || (MODE == 2 ? key < max(extent,query+1) : key <= query)) &&
              (MODE != 3 || query-key <= extent));
      score_memory[row*BK+column] = visible ? value*(EXPLICIT ? scale : (D == 256 ? 0.0625f : SCALE)) : -INFINITY;
    };
    if constexpr (D != 128) {
      for (int cell = tid/8; cell < BQ*BK; cell += 16) {
        float dot = 0.0f;
#pragma unroll
        for (int dimension = tid%8; dimension < D; dimension += 8) {
          if constexpr (IsHalf<T>::value) {
            const float q = __half2float(__ushort_as_half(qs[(cell/BK)*D+dimension]));
            const float k = __half2float(__ushort_as_half(ks[(cell%BK)*KS+dimension]));
            dot = fmaf(q,k,dot);
          } else {
            const float q = __uint_as_float(uint32_t(qs[(cell/BK)*D+dimension]) << 16);
            const float k = __uint_as_float(uint32_t(ks[(cell%BK)*KS+dimension]) << 16);
            dot = fmaf(q,k,dot);
          }
        }
        dot += __shfl_down(dot,4,8);
        dot += __shfl_down(dot,2,8);
        dot += __shfl_down(dot,1,8);
        if (tid%8 == 0) store_score(cell/BK,cell%BK,dot);
      }
    } else {
      A scores[2] = {};
      const int key_slab = (wave%2)*2;
#pragma unroll
      for (int part = 0; part < D/16; ++part) {
        B a;
#pragma unroll
        for (int j = 0; j < 16; ++j) a[j] = qs[(q_slab*16+lane%16)*D+part*16+j];
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
          B b;
#pragma unroll
          for (int j = 0; j < 16; ++j) b[j] = ks[((key_slab+tile)*16+lane%16)*KS+part*16+j];
          scores[tile] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,scores[tile]);
        }
      }
      __syncthreads();
#pragma unroll
      for (int tile = 0; tile < 2; ++tile)
#pragma unroll
        for (int j = 0; j < 8; ++j)
          store_score(q_slab*16+2*j+lane/16,(key_slab+tile)*16+lane%16,scores[tile][j]);
    }
    __syncthreads();
    if (tid < BQ) {
      float next = peak;
      for (int key = 0; key < BK; ++key) next = fmaxf(next,score_memory[tid*BK+key]);
      const float rescale = isfinite(next) ? expf(peak-next) : 0.0f;
      denominator *= rescale;
      correction *= rescale;
      for (int key = 0; key < BK; ++key) {
        const float value = isfinite(next) ? expf(score_memory[tid*BK+key]-next) : 0.0f;
        const float y = value-correction, sum = denominator+y;
        correction = (sum-denominator)-y;
        denominator = sum;
        if constexpr (IsHalf<T>::value) {
          const __half hi = __float2half(value);
          high[tid*BK+key] = __half_as_ushort(hi);
          if constexpr (PLANES == 2) {
            const __half lo = __float2half(value-__half2float(hi));
            low[tid*BK+key] = __half_as_ushort(lo);
          }
        } else {
          const bf16 hi = __float2bfloat16(value);
          high[tid*BK+key] = reinterpret_cast<const unsigned short&>(hi);
          if constexpr (PLANES == 2) {
            const bf16 lo = __float2bfloat16(value-__bfloat162float(hi));
            low[tid*BK+key] = reinterpret_cast<const unsigned short&>(lo);
          }
        }
      }
      peak = next;
      alpha[tid] = rescale;
    }
    __syncthreads();
#pragma unroll
    for (int panel = 0; panel < PANELS; ++panel) {
#pragma unroll
      for (int j = 0; j < 8; ++j) output[panel][j] *= alpha[q_slab*16+2*j+lane/16];
    }
#pragma unroll
    for (int tile = 0; tile < BK/16; ++tile) {
      if constexpr (D == 96) {
        if (channel >= D) continue;
      }
      B ph, pl;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        ph[j] = high[(q_slab*16+lane%16)*BK+tile*16+j];
        if constexpr (PLANES == 2) pl[j] = low[(q_slab*16+lane%16)*BK+tile*16+j];
      }
#pragma unroll
      for (int panel = 0; panel < PANELS; ++panel) {
        B value;
#pragma unroll
        for (int j = 0; j < 16; ++j) value[j] = vs[(tile*16+j)*D+channel+panel*16+lane%16];
        if constexpr (IsHalf<T>::value) {
          output[panel] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ph,value,output[panel]);
          if constexpr (PLANES == 2)
            output[panel] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pl,value,output[panel]);
        } else {
          output[panel] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ph,value,output[panel]);
          if constexpr (PLANES == 2)
            output[panel] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pl,value,output[panel]);
        }
      }
    }
    __syncthreads();
  }
  if (tid < BQ) {
    alpha[tid] = denominator > 0 ? 1.0f/denominator : 0.0f;
    if (query_base+tid < p.rows) {
      if constexpr (PARTIAL) {
        const size_t offset = (((size_t)(query_base+tid)*p.q_heads+head)*parts+partition)*514;
        partials[offset+512] = peak;
        partials[offset+513] = denominator;
      } else {
        p.lse[(size_t)head*p.rows+query_base+tid] = peak+hip_logarithm(denominator);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int panel = 0; panel < PANELS; ++panel) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t row = query_base+q_slab*16+2*j+lane/16;
      if (row < p.rows) {
        const size_t dimension = channel+panel*16+lane%16;
        if constexpr (D == 96) {
          if (dimension >= D) continue;
        }
        if constexpr (L != D) {
          if (dimension >= L) continue;
        }
        if constexpr (PARTIAL) {
          partials[(((size_t)row*p.q_heads+head)*parts+partition)*514+dimension] = output[panel][j];
        } else if constexpr (IsHalf<T>::value) {
          p.out[((size_t)row*p.q_heads+head)*L+dimension] =
              __float2half(output[panel][j]*alpha[q_slab*16+2*j+lane/16]);
        } else {
          p.out[((size_t)row*p.q_heads+head)*L+dimension] =
              __float2bfloat16(output[panel][j]*alpha[q_slab*16+2*j+lane/16]);
        }
      }
    }
  }
}

__device__ __forceinline__ int swz8(int row, int col8) { return col8 ^ (row & 7); }

__device__ __forceinline__ uint4 load_bf16_vec8(const unsigned short* src, bool aligned) {
  if (aligned) return *reinterpret_cast<const uint4*>(src);
  unsigned short tmp[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) tmp[j] = src[j];
  uint4 out;
  __builtin_memcpy(&out, tmp, sizeof(out));
  return out;
}

// 256T split-K (2x32) S^T/O^T in 32 KiB LDS; base-2 softmax, K_next prefetched over PV.
__device__ __forceinline__ int swz_v_k8_32(int d, int k8) {
  return k8 ^ ((d >> 1) & 3) ^ ((d >> 3) & 3);
}

__device__ __forceinline__ int swz_v_k8_16(int d, int k8) {
  return k8 ^ ((d >> 2) & 1);
}

template <bool WHOLE>
__device__ __forceinline__ uint32_t word_xor(uint32_t x, int delta) {
  if constexpr (WHOLE) return __shfl_xor(x, delta, 32);
  return __shfl_xor_sync(FF_WARP_MASK, x, delta);
}

template <bool WHOLE>
__device__ __forceinline__ void pack_v_ev_od(uint4 v, int rb0, uint32_t out[4]) {
  const uint32_t a[4] = {v.x, v.y, v.z, v.w};
  const uint32_t ap0 = word_xor<WHOLE>(rb0 ? a[0] : a[2], 8);
  const uint32_t ap1 = word_xor<WHOLE>(rb0 ? a[1] : a[3], 8);
  const uint32_t ak0 = rb0 ? a[2] : a[0];
  const uint32_t ak1 = rb0 ? a[3] : a[1];
  const uint32_t ev0 = rb0 ? ap0 : ak0, od0 = rb0 ? ak0 : ap0;
  const uint32_t ev1 = rb0 ? ap1 : ak1, od1 = rb0 ? ak1 : ap1;
  out[0] = (ev0 & 0xffffu) | ((od0 & 0xffffu) << 16);
  out[1] = (ev0 >> 16) | (od0 & 0xffff0000u);
  out[2] = (ev1 & 0xffffu) | ((od1 & 0xffffu) << 16);
  out[3] = (ev1 >> 16) | (od1 & 0xffff0000u);
}

template <int BK_STRIDE = 32, bool WHOLE = false>
__device__ __forceinline__ void transpose_store_v8x32(
    unsigned short* kv, const uint4& v0, const uint4& v1, int k_off, int d_off, int lane) {
  const int c8 = lane & 7;
  const int rb0 = (lane >> 3) & 1;
  const int rb1 = (lane >> 4) & 1;
  uint32_t va[4], vb[4];
  pack_v_ev_od<WHOLE>(v0, rb0, va);
  pack_v_ev_od<WHOLE>(v1, rb0, vb);
  const uint32_t ra0 = word_xor<WHOLE>(rb1 ? va[0] : va[2], 16);
  const uint32_t rb0s = word_xor<WHOLE>(rb1 ? va[1] : va[3], 16);
  const uint32_t ra1 = word_xor<WHOLE>(rb1 ? vb[0] : vb[2], 16);
  const uint32_t rb1s = word_xor<WHOLE>(rb1 ? vb[1] : vb[3], 16);
  const uint32_t ka0 = rb1 ? va[2] : va[0];
  const uint32_t ka1 = rb1 ? va[3] : va[1];
  const uint32_t kb0 = rb1 ? vb[2] : vb[0];
  const uint32_t kb1 = rb1 ? vb[3] : vb[1];
  const uint4 u_even = make_uint4(rb1 ? ra0 : ka0, rb1 ? ka0 : ra0, rb1 ? ra1 : kb0, rb1 ? kb0 : ra1);
  const uint4 u_odd = make_uint4(rb1 ? rb0s : ka1, rb1 ? ka1 : rb0s, rb1 ? rb1s : kb1, rb1 ? kb1 : rb1s);
  const int d_even = d_off + c8 * 8 + rb0 * 4 + rb1 * 2;
  const int d_odd = d_even + 1;
  const int k8 = k_off >> 3;
  const int se = BK_STRIDE == 16 ? swz_v_k8_16(d_even, k8) : swz_v_k8_32(d_even, k8);
  const int so = BK_STRIDE == 16 ? swz_v_k8_16(d_odd, k8) : swz_v_k8_32(d_odd, k8);
  *reinterpret_cast<uint4*>(kv + d_even * BK_STRIDE + se * 8) = u_even;
  *reinterpret_cast<uint4*>(kv + d_odd * BK_STRIDE + so * 8) = u_odd;
}

template <bool WHOLE = false>
__device__ __forceinline__ B pack_p_t_from_u32(const uint32_t my4[4], int half) {
  uint32_t w[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t partner = word_xor<WHOLE>(my4[j], 16);
    const uint32_t ev = half ? partner : my4[j];
    const uint32_t od = half ? my4[j] : partner;
    w[2 * j] = (ev & 0xffffu) | ((od & 0xffffu) << 16);
    w[2 * j + 1] = (ev >> 16) | (od & 0xffff0000u);
  }
  B out_b;
  __builtin_memcpy(&out_b, w, 32);
  return out_b;
}

template <int D = 128, bool PEAK_LN2 = true, int BQ = 64>
__device__ __forceinline__ void store_output_t_via_qs(
    unsigned short* qs, const A* output_t, float peak, float denom,
    const Problem& p, uint32_t head, uint32_t query_base, int q_slab,
    int half, int col4, int tid, bool active_writer, int d_slice = 0) {
  constexpr int VECS = D / 8;
  if (active_writer) {
    const int qr = q_slab * 16 + col4;
    const uint32_t q_row = query_base + qr;
    if (d_slice == 0 && half == 0 && q_row < p.rows) {
      p.lse[(size_t)head * p.rows + q_row] = denom > 0.0f
          ? ((PEAK_LN2 ? peak * FD_LN2 : peak) + hip_logarithm(denom))
          : -INFINITY;
    }
    const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
#pragma unroll
    for (int panel = 0; panel < (D == 64 ? 4 : 8); ++panel) {
      uint32_t p4[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bf16 b0 = __float2bfloat16(output_t[panel][2 * j] * inv_d);
        const bf16 b1 = __float2bfloat16(output_t[panel][2 * j + 1] * inv_d);
        p4[j] = static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(b0))
            | (static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(b1)) << 16);
      }
      uint32_t w8[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t partner = __shfl_xor_sync(FF_WARP_MASK, p4[j], 16);
        const uint32_t ev = half ? partner : p4[j];
        const uint32_t od = half ? p4[j] : partner;
        w8[2 * j] = (ev & 0xffffu) | ((od & 0xffffu) << 16);
        w8[2 * j + 1] = (ev >> 16) | (od & 0xffff0000u);
      }
      const int c8 = d_slice * 16 + panel * 2 + half;
      const uint4 vec = half == 0
          ? make_uint4(w8[0], w8[1], w8[2], w8[3])
          : make_uint4(w8[4], w8[5], w8[6], w8[7]);
      *reinterpret_cast<uint4*>(qs + qr * D + swz8(qr, c8) * 8) = vec;
    }
  }
  __syncthreads();
  const bool out_aligned = (reinterpret_cast<uintptr_t>(p.out) & 15) == 0;
  for (int vec_i = tid; vec_i < BQ * VECS; vec_i += 256) {
    const int r = vec_i / VECS;
    const int c8 = vec_i % VECS;
    const uint32_t row = query_base + r;
    if (row < p.rows) {
      const uint4 val = *reinterpret_cast<const uint4*>(qs + r * D + swz8(r, c8) * 8);
      unsigned short* dst = reinterpret_cast<unsigned short*>(p.out)
          + ((size_t)row * p.q_heads + head) * D + c8 * 8;
      if (out_aligned) {
        *reinterpret_cast<uint4*>(dst) = val;
      } else {
        unsigned short tmp[8];
        __builtin_memcpy(tmp, &val, 16);
        for (int j = 0; j < 8; ++j) dst[j] = tmp[j];
      }
    }
  }
}

// D64 assigns all eight waves to Q. D128 splits K across pairs of waves.
template <int D>
__device__ void run_bidir_wmma(Problem p, uint32_t keys, float scale) {
  if (p.position) {
    const int start = *p.position;
    if (start < 0) __trap();
    p.start = min(static_cast<uint32_t>(start), p.start);
  }
#if defined(__gfx1151__)
  constexpr bool REG_Q = D == 128;
#else
  constexpr bool REG_Q = false;
#endif
  constexpr int SPLITS = D / 64;
  constexpr int BQ = 128 / SPLITS;
  constexpr int BK = 32;
  constexpr int VECS = D / 8;
  constexpr int LOADS = SPLITS * BK * VECS / 256;
  const float scale_l2 = D == 64 ? scale * FD_LOG2_E : SCALE * FD_LOG2_E;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int q_slab = wave / SPLITS, k_half = wave % SPLITS;
  const int half = lane >> 4, col4 = lane & 15;
  const uint32_t head = blockIdx.y, kv_head = head / p.group;
  const uint32_t query_base = blockIdx.x * BQ;
  const uint32_t expected_x = (p.rows + BQ - 1) / BQ;
  if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
      (D == 64 ? gridDim.x < expected_x : gridDim.x != expected_x) ||
      gridDim.y != p.q_heads || (D == 128 && gridDim.z != 1) ||
      p.group == 0 || p.rows == 0 || p.start > p.capacity || keys > p.capacity) {
    __trap();
  }
  __shared__ __align__(16) unsigned short qs[BQ * D];
  __shared__ __align__(16) unsigned short kv_all[2 * BK * D];
  unsigned short* kv = kv_all + k_half * (BK * D);
  unsigned short* vt = D == 64 ? kv_all + BK * D : (REG_Q ? qs + k_half * BK * D : kv);
  const auto* q_u16 = reinterpret_cast<const unsigned short*>(p.q);
  const auto* k_u16 = reinterpret_cast<const unsigned short*>(p.k);
  const auto* v_u16 = reinterpret_cast<const unsigned short*>(p.v);
  const bool q_aligned = ((reinterpret_cast<uintptr_t>(q_u16) & 15) == 0) && ((p.q_stride & 7) == 0);
  const bool k_aligned = (reinterpret_cast<uintptr_t>(k_u16) & 15) == 0;
  const bool v_aligned = (reinterpret_cast<uintptr_t>(v_u16) & 15) == 0;

  for (int vec = tid; vec < BQ * (D / 8); vec += 256) {
    const int r = vec / VECS;
    const int c8 = vec % VECS;
    const uint32_t row = query_base + r;
    *reinterpret_cast<uint4*>(qs + r * D + swz8(r, c8) * 8) = row < p.rows
        ? load_bf16_vec8(q_u16 + (size_t)row * p.q_stride + head * D + c8 * 8, q_aligned)
        : make_uint4(0, 0, 0, 0);
  }

  float peak = -INFINITY, denom = 0.0f, corr = 0.0f;
  A output_t[8] = {};

  if (keys > 0) {
#pragma unroll
    for (int s = 0; s < LOADS; ++s) {
      const int vec = tid + s * 256;
      const int r = vec / VECS;
      const int c8 = vec % VECS;
      const int kh = r >> 5;
      const int kr = r & 31;
      *reinterpret_cast<uint4*>(kv_all + kh * (BK * D) + kr * D + swz8(kr, c8) * 8) =
          r < static_cast<int>(keys)
              ? load_bf16_vec8(k_u16 + ((size_t)kv_head * p.capacity + r) * D + c8 * 8, k_aligned)
              : make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  const int qr = q_slab * 16 + col4;
  B q_reg[8];
  if constexpr (REG_Q) {
#pragma unroll
    for (int part = 0; part < 8; ++part) {
      B a;
      const uint4 alo = *reinterpret_cast<const uint4*>(qs + qr * D + swz8(qr, 2 * part) * 8);
      const uint4 ahi = *reinterpret_cast<const uint4*>(qs + qr * D + swz8(qr, 2 * part + 1) * 8);
      __builtin_memcpy(&a, &alo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&a) + 16, &ahi, 16);
      q_reg[part] = a;
    }
    __syncthreads();
  }
  const uint32_t q_row = query_base + qr;
  const bool row_ok = q_row < p.rows;
  const int vc8 = lane & 7;
  const int vr_lo = lane >> 3;
  const int vk_off = q_slab * 8;
  const unsigned short* kv_pv_base = vt + col4 * BK;
  const int vc8_32 = ((col4 >> 1) & 3) ^ ((col4 >> 3) & 3);

  for (uint32_t outer = 0; outer < keys; outer += SPLITS * BK) {
    const uint32_t base = outer + k_half * BK;
    const uint32_t vk0 = base + vk_off + vr_lo;
    const uint32_t vk1 = vk0 + 4;
    const uint4 v0_lo = (D == 128 || q_slab < 4) && vk0 < keys
        ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk0) * D + vc8 * 8, v_aligned)
        : make_uint4(0, 0, 0, 0);
    const uint4 v1_lo = (D == 128 || q_slab < 4) && vk1 < keys
        ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk1) * D + vc8 * 8, v_aligned)
        : make_uint4(0, 0, 0, 0);
    const uint4 v0_hi = D == 128 && vk0 < keys
        ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk0) * D + 64 + vc8 * 8, v_aligned)
        : make_uint4(0, 0, 0, 0);
    const uint4 v1_hi = D == 128 && vk1 < keys
        ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk1) * D + 64 + vc8 * 8, v_aligned)
        : make_uint4(0, 0, 0, 0);

    uint32_t pt_hi[2][4] = {}, pt_lo[2][4] = {};
    if (base < keys) {
      A scores_t[2] = {};
      if constexpr (REG_Q) {
        int k_vec = col4 * VECS + swz8(col4, 0);
#pragma unroll
        for (int part = 0; part < 8; ++part) {
          if (part != 0)
            asm volatile("" : "+v"(k_vec) : "v"(scores_t[0][0]), "v"(scores_t[1][0]));
          const B a = q_reg[part];
#pragma unroll
          for (int tile = 0; tile < 2; ++tile) {
            const auto* row = reinterpret_cast<const uint4*>(kv) + tile * 16 * VECS;
            B b;
            const uint4 blo = row[k_vec ^ (2 * part)];
            const uint4 bhi = row[k_vec ^ (2 * part + 1)];
            __builtin_memcpy(&b, &blo, 16);
            __builtin_memcpy(reinterpret_cast<char*>(&b) + 16, &bhi, 16);
            scores_t[tile] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a, scores_t[tile]);
          }
          __builtin_amdgcn_sched_barrier(0);
        }
      } else {
#pragma nounroll
        for (int pg = 0; pg < D / 32; ++pg) {
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int part = 2 * pg + sub;
            B a;
            const uint4 alo = *reinterpret_cast<const uint4*>(qs + qr * D + swz8(qr, 2 * part) * 8);
            const uint4 ahi = *reinterpret_cast<const uint4*>(qs + qr * D + swz8(qr, 2 * part + 1) * 8);
            __builtin_memcpy(&a, &alo, 16);
            __builtin_memcpy(reinterpret_cast<char*>(&a) + 16, &ahi, 16);
#pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
              const int kr = tile * 16 + col4;
              B b;
              const uint4 blo = *reinterpret_cast<const uint4*>(kv + kr * D + swz8(kr, 2 * part) * 8);
              const uint4 bhi = *reinterpret_cast<const uint4*>(kv + kr * D + swz8(kr, 2 * part + 1) * 8);
              __builtin_memcpy(&b, &blo, 16);
              __builtin_memcpy(reinterpret_cast<char*>(&b) + 16, &bhi, 16);
              scores_t[tile] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a, scores_t[tile]);
            }
          }
        }
      }

      float rmax = peak;
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const uint32_t k_idx = base + tile * 16 + 2 * g + half;
          const float sv = (row_ok && k_idx < keys) ? scores_t[tile][g] * scale_l2 : -INFINITY;
          scores_t[tile][g] = sv;
          rmax = fmaxf(rmax, sv);
        }
      }
      rmax = fmaxf(rmax, __shfl_xor_sync(FF_WARP_MASK, rmax, 16));
      const float next = rmax;
      const bool finite_next = isfinite(next);
      const float rescale = finite_next ? fd_exp2f(peak - next) : 0.0f;
#pragma unroll
      for (int panel = 0; panel < (D == 64 ? 4 : 8); ++panel) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          output_t[panel][g] *= rescale;
        }
      }
      float lsum = 0.0f, lcorr = 0.0f;
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float w0 = finite_next ? fd_exp2f(scores_t[tile][2 * j] - next) : 0.0f;
          const float w1 = finite_next ? fd_exp2f(scores_t[tile][2 * j + 1] - next) : 0.0f;
          {
            const float y = w0 - lcorr, s = lsum + y;
            lcorr = (s - lsum) - y;
            lsum = s;
          }
          {
            const float y = w1 - lcorr, s = lsum + y;
            lcorr = (s - lsum) - y;
            lsum = s;
          }
          const bf16 b0 = __float2bfloat16(w0);
          const bf16 b1 = __float2bfloat16(w1);
          pt_hi[tile][j] = static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(b0))
              | (static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(b1)) << 16);
          if constexpr (D == 64) {
            const bf16 l0 = __float2bfloat16(w0 - __bfloat162float(b0));
            const bf16 l1 = __float2bfloat16(w1 - __bfloat162float(b1));
            pt_lo[tile][j] = static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(l0))
                | (static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(l1)) << 16);
          }
        }
      }
      const float os = __shfl_xor_sync(FF_WARP_MASK, lsum, 16);
      const float oc = __shfl_xor_sync(FF_WARP_MASK, lcorr, 16);
      const float sa = half ? os : lsum, ca = half ? oc : lcorr;
      const float sb = half ? lsum : os, cb = half ? lcorr : oc;
      const float y = sb - (ca + cb), s = sa + y;
      const float c_tot = (s - sa) - y;
      denom *= rescale;
      corr *= rescale;
      const float dy = s - (corr + c_tot), ds = denom + dy;
      corr = (ds - denom) - dy;
      denom = ds;
      peak = next;
    }

    if constexpr (D == 128 && !REG_Q) __syncthreads();
    if (D == 128 || q_slab < 4) transpose_store_v8x32<32, REG_Q>(vt, v0_lo, v1_lo, vk_off, 0, lane);
    if constexpr (D == 128) transpose_store_v8x32<32, REG_Q>(vt, v0_hi, v1_hi, vk_off, 64, lane);
    __syncthreads();

    const bool has_next = outer + SPLITS * BK < keys;
    uint4 k_pref[LOADS];
    if (has_next) {
      const uint32_t next_outer = outer + SPLITS * BK;
#pragma unroll
      for (int s = 0; s < LOADS; ++s) {
        const int vec = tid + s * 256;
        const uint32_t key = next_outer + (vec / VECS);
        const int c8 = vec % VECS;
        k_pref[s] = key < keys
            ? load_bf16_vec8(k_u16 + ((size_t)kv_head * p.capacity + key) * D + c8 * 8, k_aligned)
            : make_uint4(0, 0, 0, 0);
      }
    }

    if (base < keys) {
#pragma nounroll
      for (int tile = 0; tile < 2; ++tile) {
        const B p_t = pack_p_t_from_u32<REG_Q>(pt_hi[tile], half);
        B p_tl;
        if constexpr (D == 64) p_tl = pack_p_t_from_u32(pt_lo[tile], half);
#pragma unroll
        for (int panel = 0; panel < (D == 64 ? 4 : 8); ++panel) {
          const int swz_d = vc8_32 ^ ((panel * 2) & 3);
          const unsigned short* vp = kv_pv_base + panel * (16 * BK);
          const uint4 vlo = *reinterpret_cast<const uint4*>(vp + ((tile * 2) ^ swz_d) * 8);
          const uint4 vhi = *reinterpret_cast<const uint4*>(vp + ((tile * 2 + 1) ^ swz_d) * 8);
          B value;
          __builtin_memcpy(&value, &vlo, 16);
          __builtin_memcpy(reinterpret_cast<char*>(&value) + 16, &vhi, 16);
          output_t[panel] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(value, p_t, output_t[panel]);
          if constexpr (REG_Q && (D == 128)) {
            if (panel % 2 == 1) __builtin_amdgcn_sched_barrier(0);
          }
          if constexpr (D == 64)
            output_t[panel] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(value, p_tl, output_t[panel]);
        }
      }
    }

    if (has_next) {
      if constexpr (D == 128 && !REG_Q) __syncthreads();
#pragma unroll
      for (int s = 0; s < LOADS; ++s) {
        const int vec = tid + s * 256;
        const int r = vec / VECS;
        const int c8 = vec % VECS;
        const int kh = r >> 5;
        const int kr = r & 31;
        *reinterpret_cast<uint4*>(kv_all + kh * (BK * D) + kr * D + swz8(kr, c8) * 8) = k_pref[s];
      }
      __syncthreads();
    }
  }

  __syncthreads();
  if constexpr (D == 64) {
    store_output_t_via_qs<D, true, BQ>(qs, output_t, peak, denom, p, head, query_base, q_slab, half, col4, tid, true);
    return;
  }
  float* ep_out = reinterpret_cast<float*>(qs);
  float2* ep_pd = reinterpret_cast<float2*>(kv_all);
  if (k_half == 1 && half == 0) {
    ep_pd[q_slab * 16 + col4] = make_float2(peak, denom);
  }
  float w0 = 1.0f, w1 = 0.0f;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int pbase = pass * 4;
    if (k_half == 1) {
#pragma unroll
      for (int p_i = 0; p_i < 4; ++p_i) {
        float* dst = ep_out + (q_slab * 32 + lane) * 32 + p_i * 8;
        *reinterpret_cast<float4*>(dst + 0) = make_float4(
            output_t[pbase + p_i][0], output_t[pbase + p_i][1],
            output_t[pbase + p_i][2], output_t[pbase + p_i][3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(
            output_t[pbase + p_i][4], output_t[pbase + p_i][5],
            output_t[pbase + p_i][6], output_t[pbase + p_i][7]);
      }
    }
    __syncthreads();
    if (k_half == 0) {
      if (pass == 0) {
        const float2 pd1 = ep_pd[q_slab * 16 + col4];
        const float peak1 = pd1.x, denom1 = pd1.y;
        const float p_max = fmaxf(peak, peak1);
        const bool fin = isfinite(p_max);
        w0 = fin ? fd_exp2f(peak - p_max) : 0.0f;
        w1 = fin ? fd_exp2f(peak1 - p_max) : 0.0f;
        denom = denom * w0 + denom1 * w1;
        peak = p_max;
      }
#pragma unroll
      for (int p_i = 0; p_i < 4; ++p_i) {
        const float* src = ep_out + (q_slab * 32 + lane) * 32 + p_i * 8;
        const float4 a4 = *reinterpret_cast<const float4*>(src + 0);
        const float4 b4 = *reinterpret_cast<const float4*>(src + 4);
        output_t[pbase + p_i][0] = output_t[pbase + p_i][0] * w0 + a4.x * w1;
        output_t[pbase + p_i][1] = output_t[pbase + p_i][1] * w0 + a4.y * w1;
        output_t[pbase + p_i][2] = output_t[pbase + p_i][2] * w0 + a4.z * w1;
        output_t[pbase + p_i][3] = output_t[pbase + p_i][3] * w0 + a4.w * w1;
        output_t[pbase + p_i][4] = output_t[pbase + p_i][4] * w0 + b4.x * w1;
        output_t[pbase + p_i][5] = output_t[pbase + p_i][5] * w0 + b4.y * w1;
        output_t[pbase + p_i][6] = output_t[pbase + p_i][6] * w0 + b4.z * w1;
        output_t[pbase + p_i][7] = output_t[pbase + p_i][7] * w0 + b4.w * w1;
      }
    }
    __syncthreads();
  }
  store_output_t_via_qs(qs, output_t, peak, denom, p, head, query_base, q_slab, half, col4, tid, k_half == 0);
}

template <int MODE>
__device__ __forceinline__ bool d256_visible(
    uint32_t q_row, uint32_t query, uint32_t key,
    uint32_t rows, uint32_t end, uint32_t extent, uint32_t right) {
  if (q_row >= rows || key >= end) return false;
  if constexpr (MODE == 6) return key + extent >= query && key <= query + right;
  if constexpr (MODE == 1) return true;
  return key <= query && (MODE != 3 || query - key <= extent);
}

// 256T D-split WMMA (BQ=64, BK=32, 4 Q-slabs x 2 D-halves, 56 KiB LDS, register 2-plane PT).
template <int MODE, bool EXPLICIT>
__device__ void run_d256_wmma(
    Problem p, uint32_t extent, float scale, uint32_t keys, uint32_t right) {
  if (p.position) {
    const int start = *p.position;
    if (start < 0) __trap();
    p.start = min(static_cast<uint32_t>(start), p.start);
  }
  constexpr int D = 256, BQ = 64, BK = 32, THREADS = 256;
  constexpr int NP = (BK * (D / 8)) / THREADS;
  const uint32_t expected_x = (p.rows + BQ - 1) / BQ;
  if (blockDim.x != THREADS || blockDim.y != 1 || blockDim.z != 1 ||
      gridDim.x != expected_x || gridDim.z != 1 || gridDim.y != p.q_heads ||
      p.group == 0 || p.rows == 0 || p.start > p.capacity ||
      (MODE == 6 ? keys > p.capacity
       : MODE == 1 ? extent > p.capacity
       : p.rows > p.capacity - p.start)) __trap();

  const float scale_e = EXPLICIT ? scale : 0.0625f;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int q_slab = wave >> 1, d_half = wave & 1;
  const int half = lane >> 4, col4 = lane & 15;
  const uint32_t head = blockIdx.y, kv_head = head / p.group;
  const uint32_t query_base = blockIdx.x * BQ;
  const uint32_t end = MODE == 6 ? keys : (MODE == 1 ? extent : p.start + p.rows);
  uint32_t first = (MODE == 3 || MODE == 6) && p.start + query_base > extent
      ? (p.start + query_base - extent) / BK * BK : 0;
  uint32_t limit = (MODE == 6 || MODE == 1) ? end : min(end, p.start + query_base + BQ);

  __shared__ __align__(16) unsigned short qs[BQ * D];
  __shared__ __align__(16) unsigned short kv[BK * D];
  __shared__ __align__(16) float s_qk[BQ * BK];

  const auto* q_u16 = reinterpret_cast<const unsigned short*>(p.q);
  const auto* k_u16 = reinterpret_cast<const unsigned short*>(p.k);
  const auto* v_u16 = reinterpret_cast<const unsigned short*>(p.v);
  const bool q_aligned = ((reinterpret_cast<uintptr_t>(q_u16) & 15) == 0) && ((p.q_stride & 7) == 0);
  const bool k_aligned = (reinterpret_cast<uintptr_t>(k_u16) & 15) == 0;
  const bool v_aligned = (reinterpret_cast<uintptr_t>(v_u16) & 15) == 0;

  for (int vec = tid; vec < BQ * (D / 8); vec += THREADS) {
    const int r = vec >> 5, c8 = vec & 31;
    const uint32_t row = query_base + r;
    *reinterpret_cast<uint4*>(qs + r * D + swz8(r, c8) * 8) = row < p.rows
        ? load_bf16_vec8(q_u16 + (size_t)row * p.q_stride + head * D + c8 * 8, q_aligned)
        : make_uint4(0, 0, 0, 0);
  }

  float peak = -INFINITY, denom = 0.0f, corr = 0.0f;
  A output_t[8] = {};

  if (first < limit) {
    for (int vec = tid; vec < BK * (D / 8); vec += THREADS) {
      const int kr = vec >> 5, c8 = vec & 31;
      const uint32_t key = first + kr;
      *reinterpret_cast<uint4*>(kv + kr * D + swz8(kr, c8) * 8) = key < end
          ? load_bf16_vec8(k_u16 + ((size_t)kv_head * p.capacity + key) * D + c8 * 8, k_aligned)
          : make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  const int qr = q_slab * 16 + col4;
  const int vc8 = lane & 7;
  const int vr_lo = lane >> 3;
  const int vd_off = d_half * 128;
  const int vc8_32 = ((col4 >> 1) & 3) ^ ((col4 >> 3) & 3);
  const unsigned short* kv_pv_base = kv + (vd_off + col4) * BK;

  for (uint32_t base = first; base < limit; base += BK) {
    const uint32_t vk0 = base + q_slab * 8 + vr_lo;
    const uint32_t vk1 = vk0 + 4;
    const uint4 v_lo0 = vk0 < end
        ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk0) * D + vd_off + vc8 * 8, v_aligned)
        : make_uint4(0, 0, 0, 0);
    const uint4 v_hi0 = vk1 < end
        ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk1) * D + vd_off + vc8 * 8, v_aligned)
        : make_uint4(0, 0, 0, 0);
    const uint4 v_lo1 = vk0 < end
        ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk0) * D + vd_off + 64 + vc8 * 8, v_aligned)
        : make_uint4(0, 0, 0, 0);
    const uint4 v_hi1 = vk1 < end
        ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk1) * D + vd_off + 64 + vc8 * 8, v_aligned)
        : make_uint4(0, 0, 0, 0);

    A scores_part[2] = {};
    const int d_c8_base = d_half * 16;
#pragma nounroll
    for (int part = 0; part < 8; ++part) {
      B a;
      const uint4 alo = *reinterpret_cast<const uint4*>(qs + qr * D + swz8(qr, d_c8_base + 2 * part) * 8);
      const uint4 ahi = *reinterpret_cast<const uint4*>(qs + qr * D + swz8(qr, d_c8_base + 2 * part + 1) * 8);
      __builtin_memcpy(&a, &alo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&a) + 16, &ahi, 16);
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
        const int kr = tile * 16 + col4;
        B b;
        const uint4 blo = *reinterpret_cast<const uint4*>(kv + kr * D + swz8(kr, d_c8_base + 2 * part) * 8);
        const uint4 bhi = *reinterpret_cast<const uint4*>(kv + kr * D + swz8(kr, d_c8_base + 2 * part + 1) * 8);
        __builtin_memcpy(&b, &blo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b) + 16, &bhi, 16);
        scores_part[tile] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a, scores_part[tile]);
      }
    }

    if (d_half == 1) {
#pragma unroll
      for (int tile = 0; tile < 2; ++tile)
#pragma unroll
        for (int g = 0; g < 8; ++g)
          s_qk[qr * BK + tile * 16 + 2 * g + half] = scores_part[tile][g];
    }
    __syncthreads();

    if (d_half == 0) {
      const uint32_t q_row = query_base + qr;
      const uint32_t query = p.start + q_row;
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const int kl = tile * 16 + 2 * g + half;
          const float dot = scores_part[tile][g] + s_qk[qr * BK + kl];
          const bool vis = d256_visible<MODE>(q_row, query, base + kl, p.rows, end, extent, right);
          s_qk[qr * BK + kl] = vis ? (dot * scale_e) : -INFINITY;
        }
      }
    }
    __syncthreads();

    float s_reg[2][8];
    float rmax = peak;
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const float sv = s_qk[qr * BK + tile * 16 + 2 * g + half];
        s_reg[tile][g] = sv;
        rmax = fmaxf(rmax, sv);
      }
    }
    rmax = fmaxf(rmax, __shfl_xor_sync(FF_WARP_MASK, rmax, 16));
    const float next = rmax;
    const bool finite_next = isfinite(next);
    const float rescale = finite_next ? fd_exp2f((peak - next) * FD_LOG2_E) : 0.0f;
#pragma unroll
    for (int panel = 0; panel < 8; ++panel)
#pragma unroll
      for (int g = 0; g < 8; ++g) output_t[panel][g] *= rescale;

    uint32_t pt_hi[2][4] = {};
    uint32_t pt_lo[2][4] = {};
    float lsum = 0.0f, lcorr = 0.0f;
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float w0 = finite_next ? fd_exp2f((s_reg[tile][2 * j] - next) * FD_LOG2_E) : 0.0f;
        const float w1 = finite_next ? fd_exp2f((s_reg[tile][2 * j + 1] - next) * FD_LOG2_E) : 0.0f;
        { const float y = w0 - lcorr, s = lsum + y; lcorr = (s - lsum) - y; lsum = s; }
        { const float y = w1 - lcorr, s = lsum + y; lcorr = (s - lsum) - y; lsum = s; }
        const bf16 b0 = __float2bfloat16(w0);
        const bf16 b1 = __float2bfloat16(w1);
        pt_hi[tile][j] = static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(b0))
            | (static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(b1)) << 16);
        const bf16 l0 = __float2bfloat16(w0 - __bfloat162float(b0));
        const bf16 l1 = __float2bfloat16(w1 - __bfloat162float(b1));
        pt_lo[tile][j] = static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(l0))
            | (static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(l1)) << 16);
      }
    }
    const float os = __shfl_xor_sync(FF_WARP_MASK, lsum, 16);
    const float oc = __shfl_xor_sync(FF_WARP_MASK, lcorr, 16);
    const float sa = half ? os : lsum, ca = half ? oc : lcorr;
    const float sb = half ? lsum : os, cb = half ? lcorr : oc;
    const float y = sb - (ca + cb), s = sa + y, c_tot = (s - sa) - y;
    denom *= rescale; corr *= rescale;
    const float dy = s - (corr + c_tot), ds = denom + dy;
    corr = (ds - denom) - dy; denom = ds; peak = next;

    __syncthreads();
    const int vk_off = q_slab * 8;
    transpose_store_v8x32(kv, v_lo0, v_hi0, vk_off, vd_off, lane);
    transpose_store_v8x32(kv, v_lo1, v_hi1, vk_off, vd_off + 64, lane);
    __syncthreads();

    const uint32_t next_base = base + BK;
    const bool has_next = next_base < limit;
    uint4 k_pref[NP];
    if (has_next) {
#pragma unroll
      for (int sp = 0; sp < NP; ++sp) {
        const int vec = tid + sp * THREADS;
        const int kr = vec >> 5, c8 = vec & 31;
        const uint32_t key = next_base + kr;
        k_pref[sp] = key < end
            ? load_bf16_vec8(k_u16 + ((size_t)kv_head * p.capacity + key) * D + c8 * 8, k_aligned)
            : make_uint4(0, 0, 0, 0);
      }
    }

#pragma nounroll
    for (int tile = 0; tile < 2; ++tile) {
      const B p_t = pack_p_t_from_u32(pt_hi[tile], half);
      const B p_tl = pack_p_t_from_u32(pt_lo[tile], half);
#pragma unroll
      for (int panel = 0; panel < 8; ++panel) {
        const int swz_d = vc8_32 ^ ((panel * 2) & 3);
        const unsigned short* vp = kv_pv_base + panel * (16 * BK);
        const uint4 vlo = *reinterpret_cast<const uint4*>(vp + ((tile * 2) ^ swz_d) * 8);
        const uint4 vhi = *reinterpret_cast<const uint4*>(vp + ((tile * 2 + 1) ^ swz_d) * 8);
        B value;
        __builtin_memcpy(&value, &vlo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&value) + 16, &vhi, 16);
        output_t[panel] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(value, p_t, output_t[panel]);
        output_t[panel] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(value, p_tl, output_t[panel]);
      }
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int sp = 0; sp < NP; ++sp) {
        const int vec = tid + sp * THREADS;
        const int kr = vec >> 5, c8 = vec & 31;
        *reinterpret_cast<uint4*>(kv + kr * D + swz8(kr, c8) * 8) = k_pref[sp];
      }
      __syncthreads();
    }
  }

  __syncthreads();
  store_output_t_via_qs<256, false>(qs, output_t, peak, denom, p, head, query_base, q_slab, half, col4, tid, true, d_half);
}

// 256T D-quarter WMMA (BQ=32, BK=16, 2 Q-slabs x 4 D-quarters, 56 KiB LDS, 0 spills, register 2-plane PT).
template <int MODE>
__device__ void run_d512_wmma(Problem p, uint32_t extent, float scale) {
  if (p.position) {
    const int start = *p.position;
    if (start < 0) __trap();
    p.start = min(static_cast<uint32_t>(start), p.start);
  }
  constexpr int D = 512, BQ = 32, BK = 16, THREADS = 256;
  constexpr int NP = (BK * (D / 8)) / THREADS;
  const uint32_t expected_x = (p.rows + BQ - 1) / BQ;
  if (blockDim.x != THREADS || blockDim.y != 1 || blockDim.z != 1 ||
      gridDim.x != expected_x || gridDim.z != 1 || gridDim.y != p.q_heads ||
      p.group == 0 || p.rows == 0 || p.start > p.capacity ||
      (MODE == 1 ? extent > p.capacity : p.rows > p.capacity - p.start)) __trap();

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int q_slab = wave >> 2, d_q = wave & 3;
  const int half = lane >> 4, col4 = lane & 15;
  const uint32_t head = blockIdx.y, kv_head = head / p.group;
  const uint32_t query_base = blockIdx.x * BQ;
  const uint32_t end = MODE == 1 ? extent : p.start + p.rows;
  const uint32_t limit = MODE == 1 ? end : min(end, p.start + query_base + BQ);

  __shared__ __align__(16) unsigned short qs[BQ * D];
  __shared__ __align__(16) unsigned short kv[BK * D];
  __shared__ __align__(16) float s_qk[4][BQ * BK];

  const auto* q_u16 = reinterpret_cast<const unsigned short*>(p.q);
  const auto* k_u16 = reinterpret_cast<const unsigned short*>(p.k);
  const auto* v_u16 = reinterpret_cast<const unsigned short*>(p.v);
  const bool q_aligned = ((reinterpret_cast<uintptr_t>(q_u16) & 15) == 0) && ((p.q_stride & 7) == 0);
  const bool k_aligned = (reinterpret_cast<uintptr_t>(k_u16) & 15) == 0;
  const bool v_aligned = (reinterpret_cast<uintptr_t>(v_u16) & 15) == 0;

  for (int vec = tid; vec < BQ * (D / 8); vec += THREADS) {
    const int r = vec >> 6, c8 = vec & 63;
    const uint32_t row = query_base + r;
    *reinterpret_cast<uint4*>(qs + r * D + swz8(r, c8) * 8) = row < p.rows
        ? load_bf16_vec8(q_u16 + (size_t)row * p.q_stride + head * D + c8 * 8, q_aligned)
        : make_uint4(0, 0, 0, 0);
  }
  if (0 < limit) {
    for (int vec = tid; vec < BK * (D / 8); vec += THREADS) {
      const int kr = vec >> 6, c8 = vec & 63;
      *reinterpret_cast<uint4*>(kv + kr * D + swz8(kr, c8) * 8) = uint32_t(kr) < end
          ? load_bf16_vec8(k_u16 + ((size_t)kv_head * p.capacity + kr) * D + c8 * 8, k_aligned)
          : make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  float peak = -INFINITY, denom = 0.0f, corr = 0.0f;
  A output_t[8] = {};

  const int qr = q_slab * 16 + col4;
  const int d_c8_base = d_q * 16;
  const int vc8 = lane & 7;
  const int vr_lo = lane >> 3;
  const int vd_off = d_q * 128;
  const int vc8_16 = (col4 >> 2) & 1;
  const unsigned short* kv_pv_base = kv + (vd_off + col4) * BK;

  for (uint32_t base = 0; base < limit; base += BK) {
    const uint32_t vk0 = base + q_slab * 8 + vr_lo;
    const uint32_t vk1 = vk0 + 4;
    const uint4 v_lo0 = vk0 < end ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk0) * D + vd_off + vc8 * 8, v_aligned) : make_uint4(0, 0, 0, 0);
    const uint4 v_hi0 = vk1 < end ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk1) * D + vd_off + vc8 * 8, v_aligned) : make_uint4(0, 0, 0, 0);
    const uint4 v_lo1 = vk0 < end ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk0) * D + vd_off + 64 + vc8 * 8, v_aligned) : make_uint4(0, 0, 0, 0);
    const uint4 v_hi1 = vk1 < end ? load_bf16_vec8(v_u16 + ((size_t)kv_head * p.capacity + vk1) * D + vd_off + 64 + vc8 * 8, v_aligned) : make_uint4(0, 0, 0, 0);

    A scores_part = {};
#pragma nounroll
    for (int part = 0; part < 8; ++part) {
      B a, b;
      const uint4 alo = *reinterpret_cast<const uint4*>(qs + qr * D + swz8(qr, d_c8_base + 2 * part) * 8);
      const uint4 ahi = *reinterpret_cast<const uint4*>(qs + qr * D + swz8(qr, d_c8_base + 2 * part + 1) * 8);
      __builtin_memcpy(&a, &alo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&a) + 16, &ahi, 16);
      const uint4 blo = *reinterpret_cast<const uint4*>(kv + col4 * D + swz8(col4, d_c8_base + 2 * part) * 8);
      const uint4 bhi = *reinterpret_cast<const uint4*>(kv + col4 * D + swz8(col4, d_c8_base + 2 * part + 1) * 8);
      __builtin_memcpy(&b, &blo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&b) + 16, &bhi, 16);
      scores_part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a, scores_part);
    }

#pragma unroll
    for (int g = 0; g < 8; ++g) s_qk[d_q][qr * BK + 2 * g + half] = scores_part[g];
    __syncthreads();

    const uint32_t q_row = query_base + qr;
    const uint32_t query = p.start + q_row;
    float s_reg[8];
    float rmax = peak;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int kl = 2 * g + half;
      const uint32_t key = base + kl;
      const bool vis = (q_row < p.rows && key < end) && (MODE == 1 || key <= query);
      const int idx = qr * BK + kl;
      const float dot = (s_qk[0][idx] + s_qk[1][idx]) + (s_qk[2][idx] + s_qk[3][idx]);
      const float sv = vis ? (dot * scale) : -INFINITY;
      s_reg[g] = sv;
      rmax = fmaxf(rmax, sv);
    }
    rmax = fmaxf(rmax, __shfl_xor_sync(FF_WARP_MASK, rmax, 16));
    const float next = rmax;
    const bool finite_next = isfinite(next);
    const float rescale = finite_next ? fd_exp2f((peak - next) * FD_LOG2_E) : 0.0f;
#pragma unroll
    for (int panel = 0; panel < 8; ++panel)
#pragma unroll
      for (int g = 0; g < 8; ++g) output_t[panel][g] *= rescale;

    uint32_t pt_hi[4] = {};
    uint32_t pt_lo[4] = {};
    float lsum = 0.0f, lcorr = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float w0 = finite_next ? fd_exp2f((s_reg[2 * j] - next) * FD_LOG2_E) : 0.0f;
      const float w1 = finite_next ? fd_exp2f((s_reg[2 * j + 1] - next) * FD_LOG2_E) : 0.0f;
      { const float y = w0 - lcorr, s = lsum + y; lcorr = (s - lsum) - y; lsum = s; }
      { const float y = w1 - lcorr, s = lsum + y; lcorr = (s - lsum) - y; lsum = s; }
      const bf16 b0 = __float2bfloat16(w0);
      const bf16 b1 = __float2bfloat16(w1);
      pt_hi[j] = static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(b0))
          | (static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(b1)) << 16);
      const bf16 l0 = __float2bfloat16(w0 - __bfloat162float(b0));
      const bf16 l1 = __float2bfloat16(w1 - __bfloat162float(b1));
      pt_lo[j] = static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(l0))
          | (static_cast<uint32_t>(reinterpret_cast<const unsigned short&>(l1)) << 16);
    }
    const float os = __shfl_xor_sync(FF_WARP_MASK, lsum, 16);
    const float oc = __shfl_xor_sync(FF_WARP_MASK, lcorr, 16);
    const float sa = half ? os : lsum, ca = half ? oc : lcorr;
    const float sb = half ? lsum : os, cb = half ? lcorr : oc;
    const float y = sb - (ca + cb), s = sa + y, c_tot = (s - sa) - y;
    denom *= rescale; corr *= rescale;
    const float dy = s - (corr + c_tot), ds = denom + dy;
    corr = (ds - denom) - dy; denom = ds; peak = next;

    transpose_store_v8x32<BK>(kv, v_lo0, v_hi0, q_slab * 8, vd_off, lane);
    transpose_store_v8x32<BK>(kv, v_lo1, v_hi1, q_slab * 8, vd_off + 64, lane);
    __syncthreads();

    const uint32_t next_base = base + BK;
    const bool has_next = next_base < limit;
    uint4 k_pref[NP];
    if (has_next) {
#pragma unroll
      for (int sp = 0; sp < NP; ++sp) {
        const int vec = tid + sp * THREADS;
        const int kr = vec >> 6, c8 = vec & 63;
        const uint32_t key = next_base + kr;
        k_pref[sp] = key < end
            ? load_bf16_vec8(k_u16 + ((size_t)kv_head * p.capacity + key) * D + c8 * 8, k_aligned)
            : make_uint4(0, 0, 0, 0);
      }
    }

    const B p_t = pack_p_t_from_u32(pt_hi, half);
    const B p_tl = pack_p_t_from_u32(pt_lo, half);
#pragma unroll
    for (int panel = 0; panel < 8; ++panel) {
      const unsigned short* vp = kv_pv_base + panel * (16 * BK);
      const uint4 vlo = *reinterpret_cast<const uint4*>(vp + vc8_16 * 8);
      const uint4 vhi = *reinterpret_cast<const uint4*>(vp + (1 ^ vc8_16) * 8);
      B value;
      __builtin_memcpy(&value, &vlo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&value) + 16, &vhi, 16);
      output_t[panel] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(value, p_t, output_t[panel]);
      output_t[panel] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(value, p_tl, output_t[panel]);
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int sp = 0; sp < NP; ++sp) {
        const int vec = tid + sp * THREADS;
        const int kr = vec >> 6, c8 = vec & 63;
        *reinterpret_cast<uint4*>(kv + kr * D + swz8(kr, c8) * 8) = k_pref[sp];
      }
      __syncthreads();
    }
  }

  __syncthreads();
  store_output_t_via_qs<512, false, 32>(qs, output_t, peak, denom, p, head, query_base, q_slab, half, col4, tid, true, d_q);
}
}
extern "C" __global__ __launch_bounds__(256, 1) void attention_prefill_d256(prefill::Problem p) { prefill::run_d256_wmma<0,false>(p,0,0.0625f,0,0); }
extern "C" __global__ __launch_bounds__(256, 1) void attention_prefill_d256_symmetric(prefill::Problem p, uint32_t keys, uint32_t left, uint32_t right, float scale) { prefill::run_d256_wmma<6,true>(p,left,scale,keys,right); }
extern "C" __global__ __launch_bounds__(256, 1) void attention_prefill_d256_window(prefill::Problem p, uint32_t window, float scale) { prefill::run_d256_wmma<3,true>(p,window,scale,0,0); }
extern "C" __global__ __launch_bounds__(256, 1) void attention_prefill_d512(prefill::Problem p, float scale) { prefill::run_d512_wmma<0>(p,0,scale); }
extern "C" __global__ __launch_bounds__(256, 1) void attention_prefill_d512_bidirectional(prefill::Problem p, uint32_t keys, float scale) { prefill::run_d512_wmma<1>(p,keys,scale); }
extern "C" __global__ void attention_partial_d512(prefill::Problem p, float scale, float* partials, uint32_t parts, uint32_t chunk) { prefill::run<512,0,true,true>(p,0,scale,partials,parts,chunk); }
extern "C" __global__ void attention_merge_d512(prefill::Problem p, const float* partials, uint32_t parts) {
  const uint32_t row = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
  if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 ||
      gridDim.x != p.rows || gridDim.y != p.q_heads || parts == 0) __trap();
  const size_t base = ((size_t)row*p.q_heads+head)*parts*514;
  float peak = -INFINITY;
  for (uint32_t part = 0; part < parts; ++part) peak = fmaxf(peak,partials[base+part*514+512]);
  float sum = 0.0f, correction = 0.0f;
  float output[4] = {};
  for (uint32_t part = 0; part < parts; ++part) {
    const float* source = partials+base+part*514;
    if (source[513] > 0.0f) {
      const float weight = expf(source[512]-peak);
      const float value = weight*source[513]-correction, next = sum+value;
      correction = (next-sum)-value;
      sum = next;
#pragma unroll
      for (int j = 0; j < 4; ++j) output[j] = fmaf(weight,source[tid*4+j],output[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) p.out[((size_t)row*p.q_heads+head)*512+tid*4+j] = __float2bfloat16(output[j]/sum);
  if (tid == 0) p.lse[(size_t)head*p.rows+row] = peak+prefill::hip_logarithm(sum);
}
extern "C" __global__ void attention_prefill_d64_bidirectional(prefill::Problem p, uint32_t keys, float scale) {
  prefill::run<64, 1, true>(p, keys, scale);
}
template <bool WMMA>
__device__ __forceinline__ void d64_windows(
    prefill::Problem p, uint32_t keys, float scale, const uint32_t* offsets, uint32_t windows) {
  const uint32_t window = blockIdx.z;
  if (!offsets || windows == 0 || gridDim.z != windows || gridDim.y != p.q_heads || keys != p.rows) {
    __trap();
  }
  const uint32_t first = offsets[window];
  const uint32_t end = offsets[window + 1];
  if (first >= end || end > p.rows || end > p.capacity) {
    __trap();
  }
  p.q += (size_t)first * p.q_stride;
  p.k += (size_t)first * 64;
  p.v += (size_t)first * 64;
  p.out += (size_t)first * p.q_heads * 64;
  p.lse += (size_t)first * p.q_heads;
  p.rows = end - first;
  p.start = 0;
  if (blockIdx.x * (WMMA ? 128 : 16) >= p.rows) {
    return;
  }
  if constexpr (WMMA) prefill::run_bidir_wmma<64>(p, p.rows, scale);
  else prefill::run<64, 1, true, false, true>(p, p.rows, scale);
}
extern "C" __global__ void attention_prefill_d64_bidirectional_windows(
    prefill::Problem p, uint32_t keys, float scale, const uint32_t* offsets, uint32_t windows) {
  d64_windows<false>(p, keys, scale, offsets, windows);
}
extern "C" __global__ __launch_bounds__(256, 2) void attention_prefill_d64_bidirectional_windows_wmma(
    prefill::Problem p, uint32_t keys, float scale, const uint32_t* offsets, uint32_t windows) {
  d64_windows<true>(p, keys, scale, offsets, windows);
}
extern "C" __global__ void attention_prefill_d96_bidirectional_f16(prefill::ProblemF16 p, uint32_t keys, float scale) { prefill::run<96,1,true>(p,keys,scale); }
extern "C" __global__ void attention_prefill_d64_bidirectional_f16(prefill::ProblemF16 p, uint32_t keys, float scale) { prefill::run<64,1,true>(p,keys,scale); }
// Logical 16 columns in the 64-column tile, as the PTX kernel runs it.
extern "C" __global__ void attention_prefill_d16_bidirectional_f16(prefill::ProblemF16 p, uint32_t keys, float scale) { prefill::run<64,1,true,false,false,__half,16>(p,keys,scale); }
extern "C" __global__ void attention_prefill_d128(prefill::Problem p) { prefill::run<128,0>(p,0); }
extern "C" __global__ void attention_prefill_d128_bidirectional(prefill::Problem p, uint32_t keys) { prefill::run<128,1>(p,keys); }
extern "C" __global__ __launch_bounds__(256, 2) void attention_prefill_d128_bidirectional_single_pv(prefill::Problem p, uint32_t keys) { prefill::run_bidir_wmma<128>(p, keys, SCALE); }
extern "C" __global__ __launch_bounds__(256, 1) void attention_prefill_d256_bidirectional(prefill::Problem p, uint32_t keys) { prefill::run_d256_wmma<1,false>(p,keys,0.0625f,0,0); }
extern "C" __global__ __launch_bounds__(256, 1) void attention_prefill_d256_scored(prefill::Problem p, float scale) { prefill::run_d256_wmma<0,true>(p,0,scale,0,0); }
extern "C" __global__ __launch_bounds__(256, 1) void attention_prefill_d256_bidirectional_scored(prefill::Problem p, uint32_t keys, float scale) { prefill::run_d256_wmma<1,true>(p,keys,scale,0,0); }
extern "C" __global__ void attention_prefill_d128_prefix(prefill::Problem p, uint32_t prefix) { prefill::run<128,2>(p,prefix); }
extern "C" __global__ void attention_prefill_d128_window(prefill::Problem p, uint32_t window) { prefill::run<128,3>(p,window); }
#endif
