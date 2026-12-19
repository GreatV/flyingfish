// Token sampling kernels over BF16 logits.
//
// argmax: launch <<<1, T>>>, T <= 1024. Comparator: strictly greater value wins;
// ties resolve to the lower index, including all-equal and -inf logits. 16B loads
// (8 bf16 per uint4) when vocab % 8 == 0 and the pointer is 16B-aligned; scalar
// loads otherwise, same semantics.
//
// advance: thread 0 increments the device position scalar.
#include "../arch/gpu_compat.cuh"
#define FF_SM75_F16_READ_ONLY
#include "../arch/sm75_f16.cuh"
#include <stdint.h>
#include <type_traits>

__device__ __forceinline__ float policy_sum(float value, float* shared) {
    for (int delta = 16; delta; delta >>= 1) {
        const float other = __shfl_down_sync(FF_WARP_MASK, value, delta);
        value += other;
    }
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = threadIdx.x < 8 ? shared[threadIdx.x] : 0.0f;
        for (int delta = 16; delta; delta >>= 1) {
            const float other = __shfl_down_sync(FF_WARP_MASK, value, delta);
            value += other;
        }
        if (threadIdx.x == 0) shared[0] = value;
    }
    __syncthreads();
    value = shared[0];
    __syncthreads();
    return value;
}

template<bool ACCURATE, bool BF16_COPY, bool MASKED = false>
__device__ __forceinline__ void softmax_row_f32(const float* row, float* probs,
    __nv_bfloat16* probs_bf16, long long vocab, long long first = 0, long long end = 0) {
    using Sum = std::conditional_t<ACCURATE, double, float>;
    const bool vec_in = (vocab >= 4) && ((reinterpret_cast<uintptr_t>(row) & 15) == 0);
    const long long vec_end = vec_in ? (vocab & ~3LL) : 0LL;
    const float4* row4 = reinterpret_cast<const float4*>(row);
#if defined(__HIP__)
    if constexpr (!ACCURATE && !MASKED) {
        float m = -INFINITY;
        float d = 0.0f;
        for (long long i = threadIdx.x; i < (vec_end >> 2); i += blockDim.x) {
            const float4 r = row4[i];
            const float lm = fmaxf(fmaxf(r.x, r.y), fmaxf(r.z, r.w));
            if (lm > m) {
                if (m > -INFINITY) d *= __expf(m - lm);
                m = lm;
            }
            if (m > -INFINITY) {
                d += __expf(r.x - m) + __expf(r.y - m) + __expf(r.z - m) + __expf(r.w - m);
            }
        }
        for (long long c = vec_end + threadIdx.x; c < vocab; c += blockDim.x) {
            const float v = row[c];
            if (v > m) {
                if (m > -INFINITY) d *= __expf(m - v);
                m = v;
            }
            if (m > -INFINITY) d += __expf(v - m);
        }
        __shared__ float s_m[32];
        __shared__ float s_d[32];
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(FF_WARP_MASK, m, off);
            const float od = __shfl_xor_sync(FF_WARP_MASK, d, off);
            const float nm = fmaxf(m, om);
            if (nm > -INFINITY) {
                d = (m > -INFINITY ? d * __expf(m - nm) : 0.0f) +
                    (om > -INFINITY ? od * __expf(om - nm) : 0.0f);
            }
            m = nm;
        }
        if ((threadIdx.x & 31) == 0) {
            s_m[threadIdx.x >> 5] = m;
            s_d[threadIdx.x >> 5] = d;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int nw = (int)blockDim.x >> 5;
            float tm = (int)threadIdx.x < nw ? s_m[threadIdx.x] : -INFINITY;
            float td = (int)threadIdx.x < nw ? s_d[threadIdx.x] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(FF_WARP_MASK, tm, off);
                const float od = __shfl_xor_sync(FF_WARP_MASK, td, off);
                const float nm = fmaxf(tm, om);
                if (nm > -INFINITY) {
                    td = (tm > -INFINITY ? td * __expf(tm - nm) : 0.0f) +
                         (om > -INFINITY ? od * __expf(om - nm) : 0.0f);
                }
                tm = nm;
            }
            if (threadIdx.x == 0) {
                s_m[0] = tm;
                s_d[0] = td;
            }
        }
        __syncthreads();
        m = s_m[0];
        const float inv = 1.0f / s_d[0];
        const bool vec_out = vec_in && ((reinterpret_cast<uintptr_t>(probs) & 15) == 0) &&
                             (!BF16_COPY || ((reinterpret_cast<uintptr_t>(probs_bf16) & 7) == 0));
        const long long out_vec_end = vec_out ? (vocab & ~3LL) : 0LL;
        float4* probs4 = reinterpret_cast<float4*>(probs);
        for (long long i = threadIdx.x; i < (out_vec_end >> 2); i += blockDim.x) {
            const float4 r = row4[i];
            const float4 o = make_float4(
                __expf(r.x - m) * inv,
                __expf(r.y - m) * inv,
                __expf(r.z - m) * inv,
                __expf(r.w - m) * inv);
            probs4[i] = o;
            if constexpr (BF16_COPY) {
                union { uint2 u; __nv_bfloat162 h[2]; } packed;
                packed.h[0] = __floats2bfloat162_rn(o.x, o.y);
                packed.h[1] = __floats2bfloat162_rn(o.z, o.w);
                reinterpret_cast<uint2*>(probs_bf16)[i] = packed.u;
            }
        }
        for (long long c = out_vec_end + threadIdx.x; c < vocab; c += blockDim.x) {
            const float e = __expf(row[c] - m) * inv;
            probs[c] = e;
            if constexpr (BF16_COPY) probs_bf16[c] = __float2bfloat16_rn(e);
        }
        return;
    }
#endif
    auto load = [&](long long c) -> float {
        if constexpr (MASKED) {
            if (c < first || c >= end) return -INFINITY;
        }
        return row[c];
    };
    auto load4 = [&](long long i) -> float4 {
        if constexpr (MASKED) {
            const long long c = i * 4;
            if (c + 3 < first || c >= end)
                return make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            if (c < first || c + 3 >= end)
                return make_float4(load(c), load(c + 1), load(c + 2), load(c + 3));
        }
        return row4[i];
    };
    float m = -INFINITY;
    for (long long i = threadIdx.x; i < (vec_end >> 2); i += blockDim.x) {
        const float4 r = load4(i);
        m = fmaxf(m, fmaxf(fmaxf(r.x, r.y), fmaxf(r.z, r.w)));
    }
    for (long long c = vec_end + threadIdx.x; c < vocab; c += blockDim.x)
        m = fmaxf(m, load(c));
    __shared__ float s_m[32];
    __shared__ Sum s_s[32];
    for (int off = 16; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_xor_sync(FF_WARP_MASK, m, off));
    if ((threadIdx.x & 31) == 0) s_m[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? s_m[threadIdx.x] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1)
            t = fmaxf(t, __shfl_xor_sync(FF_WARP_MASK, t, off));
        if (threadIdx.x == 0) s_m[0] = t;
    }
    __syncthreads();
    m = s_m[0];
    Sum s = 0;
    auto exp_acc = [&](float v) -> Sum {
        if constexpr (ACCURATE) return v != -INFINITY ? exp(double(v) - double(m)) : 0.0;
        else return expf(v - m);
    };
    for (long long i = threadIdx.x; i < (vec_end >> 2); i += blockDim.x) {
        const float4 r = load4(i);
        s += exp_acc(r.x) + exp_acc(r.y) + exp_acc(r.z) + exp_acc(r.w);
    }
    for (long long c = vec_end + threadIdx.x; c < vocab; c += blockDim.x)
        s += exp_acc(load(c));
    for (int off = 16; off > 0; off >>= 1)
        s += __shfl_xor_sync(FF_WARP_MASK, s, off);
    if ((threadIdx.x & 31) == 0) s_s[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        Sum t = threadIdx.x < (blockDim.x >> 5) ? s_s[threadIdx.x] : Sum(0);
        for (int off = 16; off > 0; off >>= 1)
            t += __shfl_xor_sync(FF_WARP_MASK, t, off);
        if (threadIdx.x == 0) s_s[0] = t;
    }
    __syncthreads();
    const Sum inv = Sum(1) / s_s[0];
    auto eval_prob = [&](float v) -> float {
        if constexpr (ACCURATE) return v == -INFINITY ? 0.0f : float(exp(double(v) - double(m)) * inv);
        else return expf(v - m) * inv;
    };
    const bool vec_out = vec_in && ((reinterpret_cast<uintptr_t>(probs) & 15) == 0) &&
                         (!BF16_COPY || ((reinterpret_cast<uintptr_t>(probs_bf16) & 7) == 0));
    const long long out_vec_end = vec_out ? (vocab & ~3LL) : 0LL;
    float4* probs4 = reinterpret_cast<float4*>(probs);
    for (long long i = threadIdx.x; i < (out_vec_end >> 2); i += blockDim.x) {
        const float4 r = load4(i);
        const float4 o = make_float4(eval_prob(r.x), eval_prob(r.y), eval_prob(r.z), eval_prob(r.w));
        probs4[i] = o;
        if constexpr (BF16_COPY) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || defined(__HIP__)
            union { uint2 u; __nv_bfloat162 h[2]; } packed;
            packed.h[0] = __floats2bfloat162_rn(o.x, o.y);
            packed.h[1] = __floats2bfloat162_rn(o.z, o.w);
            reinterpret_cast<uint2*>(probs_bf16)[i] = packed.u;
#else
            probs_bf16[i * 4] = __float2bfloat16_rn(o.x);
            probs_bf16[i * 4 + 1] = __float2bfloat16_rn(o.y);
            probs_bf16[i * 4 + 2] = __float2bfloat16_rn(o.z);
            probs_bf16[i * 4 + 3] = __float2bfloat16_rn(o.w);
#endif
        }
    }
    for (long long c = out_vec_end + threadIdx.x; c < vocab; c += blockDim.x) {
        const float e = eval_prob(load(c));
        probs[c] = e;
        if constexpr (BF16_COPY) probs_bf16[c] = __float2bfloat16_rn(e);
    }
}

__device__ unsigned policy_key(float value) {
    const unsigned bits = __float_as_uint(value);
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

__device__ float policy_kth(const float* values, int count, int rank, float* shared) {
    unsigned prefix = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned candidate = prefix | (1u << bit);
        float above = 0;
        for (int i = threadIdx.x; i < count; i += 256)
            above += policy_key(values[i]) >= candidate;
        if (policy_sum(above, shared) >= rank) prefix = candidate;
    }
    return __uint_as_float(prefix ^ ((prefix >> 31) ? 0x80000000u : 0xffffffffu));
}

// Full-vocabulary probabilities; interval and optional extra token define the mask.
extern "C" __global__ void guided_topk_bf16(
    const __nv_bfloat16* logits, float* probabilities, float* scratch,
    float* thresholds, unsigned char* keep, int vocab, int begin, int count,
    int extra, int conditional_k, int sample_k, float scale) {
    if (blockDim.x != 256 || gridDim.x != 1 || begin < 0 || count < sample_k ||
        begin + count > vocab || extra >= vocab || conditional_k < 0 ||
        conditional_k > count || sample_k < 1 || !isfinite(scale)) {
        __trap(); return;
    }
    __shared__ float shared[8];
    const int size = count + (extra >= 0);
    float* guided = scratch + size;
    for (int i = threadIdx.x; i < vocab; i += 256) {
        if (!isfinite(__bfloat162float(logits[i])) || !isfinite(__bfloat162float(logits[vocab + i]))) __trap();
        probabilities[i] = -INFINITY;
        keep[i] = 0;
    }
    for (int i = threadIdx.x; i < size; i += 256) {
        const int id = i < count ? begin + i : extra;
        const float cond = __bfloat162float(logits[id]);
        const float uncond = __bfloat162float(logits[vocab + id]);
        if (!isfinite(cond) || !isfinite(uncond)) __trap();
        scratch[i] = cond;
        guided[i] = fadd_mul_rn(uncond, __fsub_rn(cond, uncond), scale);
    }
    __syncthreads();
    const float conditional = conditional_k ? policy_kth(scratch, size, conditional_k, shared) : -INFINITY;
    for (int i = threadIdx.x; i < size; i += 256)
        if (scratch[i] < conditional) guided[i] = -1e9f;
    __syncthreads();
    const float threshold = policy_kth(guided, size, sample_k, shared);
    if (!(threshold > -1e9f)) { __trap(); return; }
    for (int i = threadIdx.x; i < size; i += 256) {
        const bool selected = guided[i] >= threshold;
        const int id = i < count ? begin + i : extra;
        keep[id] = selected;
        probabilities[id] = selected ? guided[i] : -INFINITY;
    }
    __syncthreads();
    softmax_row_f32<true, false>(probabilities, probabilities, nullptr, vocab);
    if (threadIdx.x == 0) {
        thresholds[0] = conditional;
        thresholds[1] = threshold;
    }
}

extern "C" __global__ void argmax(const __nv_bfloat16* logits, uint32_t* token, int vocab) {
    const int tid  = threadIdx.x;
    const int nthr = blockDim.x;
    float best = -INFINITY;
    uint32_t id = 0xFFFFFFFFu;
    const bool vec_ok = (vocab % 8 == 0) &&
                        ((reinterpret_cast<uintptr_t>(logits) & 15) == 0);
    if (vec_ok) {
        const int nv = vocab >> 3;
        const uint4* p = reinterpret_cast<const uint4*>(logits);
        for (int i = tid; i < nv; i += nthr) {
            const uint4 r = p[i];
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = ff_storedx2_to_f32(h[j]);
                const uint32_t base = (uint32_t)i * 8 + (uint32_t)j * 2;
                if (f.x > best || (f.x == best && base < id))     { best = f.x; id = base; }
                if (f.y > best || (f.y == best && base + 1 < id)) { best = f.y; id = base + 1; }
            }
        }
    } else {
        for (int i = tid; i < vocab; i += nthr) {
            const float v = ff_stored_to_f32(logits[i]);
            if (v > best || (v == best && (uint32_t)i < id)) { best = v; id = i; }
        }
    }
    // warp reduce with the same comparator
    for (int off = 16; off > 0; off >>= 1) {
        const float ob    = __shfl_down_sync(FF_WARP_MASK, best, off);
        const uint32_t oi = __shfl_down_sync(FF_WARP_MASK, id, off);
        if (ob > best || (ob == best && oi < id)) { best = ob; id = oi; }
    }
    __shared__ float wv[32];
    __shared__ uint32_t wi[32];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { wv[warp] = best; wi[warp] = id; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (nthr + 31) >> 5;
        best = -INFINITY; id = 0xFFFFFFFFu;
        for (int w = lane; w < nw; w += 32) {
            const float v = wv[w];
            const uint32_t j = wi[w];
            if (v > best || (v == best && j < id)) { best = v; id = j; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ob    = __shfl_down_sync(FF_WARP_MASK, best, off);
            const uint32_t oi = __shfl_down_sync(FF_WARP_MASK, id, off);
            if (ob > best || (ob == best && oi < id)) { best = ob; id = oi; }
        }
        if (lane == 0) *token = id;
    }
}

extern "C" __global__ void lm_head_f32(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ weight,
                                        float* __restrict__ logits, int vocab,
                                        int hidden) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* xr = x;
  const __nv_bfloat16* wr = weight + (size_t)row * hidden;
  float part = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__)
  const bool vec_ok = (hidden >= 8) && ((hidden & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(xr) & 15) == 0) &&
                      ((reinterpret_cast<uintptr_t>(wr) & 15) == 0);
  if (vec_ok) {
    const int nv = hidden >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    const uint4* wv = reinterpret_cast<const uint4*>(wr);
    for (int i = tid; i < nv; i += blockDim.x) {
      union { uint4 v; __nv_bfloat162 h[4]; } ux, uw;
      ux.v = xv[i];
      uw.v = wv[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(ux.h[j]);
        const float2 fw = __bfloat1622float2(uw.h[j]);
        part = fmaf(fx.x, fw.x, part);
        part = fmaf(fx.y, fw.y, part);
      }
    }
  } else {
    for (int c = tid; c < hidden; c += blockDim.x)
      part = fmaf(__bfloat162float(xr[c]), __bfloat162float(wr[c]), part);
  }
#else
  for (int c = tid; c < hidden; c += blockDim.x)
    part = fmaf(__bfloat162float(xr[c]), __bfloat162float(wr[c]), part);
#endif
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    part += __shfl_down_sync(FF_WARP_MASK, part, off);
  __shared__ float red[8];
  if ((tid & 31) == 0) red[tid >> 5] = part;
  __syncthreads();
  if (tid < 32) {
    float value = tid < (blockDim.x >> 5) ? red[tid] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      value += __shfl_xor_sync(FF_WARP_MASK, value, off);
    if (tid == 0) logits[row] = value;
  }
}

extern "C" __global__ void argmax_f32(const float* logits, uint32_t* token, int vocab) {
  const int tid = threadIdx.x;
  const int nthr = blockDim.x;
  float best = -INFINITY;
  uint32_t id = 0xFFFFFFFFu;
  for (int v = tid; v < vocab; v += nthr) {
    const float value = logits[v];
    if (value > best) {
      best = value;
      id = (uint32_t)v;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float other_best = __shfl_down_sync(FF_WARP_MASK, best, off);
    const uint32_t other_id = __shfl_down_sync(FF_WARP_MASK, id, off);
    if (other_best > best || (other_best == best && other_id < id)) {
      best = other_best;
      id = other_id;
    }
  }
  __shared__ float best_red[32];
  __shared__ uint32_t id_red[32];
  if ((tid & 31) == 0) {
    best_red[tid >> 5] = best;
    id_red[tid >> 5] = id;
  }
  __syncthreads();
  if (tid < 32) {
    best = tid < (nthr >> 5) ? best_red[tid] : -INFINITY;
    id = tid < (nthr >> 5) ? id_red[tid] : 0xFFFFFFFFu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float other_best = __shfl_xor_sync(FF_WARP_MASK, best, off);
      const uint32_t other_id = __shfl_xor_sync(FF_WARP_MASK, id, off);
      if (other_best > best || (other_best == best && other_id < id)) {
        best = other_best;
        id = other_id;
      }
    }
    if (tid == 0) *token = id;
  }
}

// Per-row argmax, launch <<<budget, 1024>>>: block b reduces row b of a
// [budget][vocab] bf16 logits slab into tokens[b]. Same comparator as argmax.
// Rows b >= *valid_rows_dev return before any write.
extern "C" __global__ void __launch_bounds__(1024) argmax_rows_bf16(
    const __nv_bfloat16* __restrict__ logits, uint32_t* __restrict__ tokens,
    int vocab, const int* __restrict__ valid_rows_dev) {
    const int row = blockIdx.x;
    if (row >= *valid_rows_dev) return;

    const __nv_bfloat16* __restrict__ p = logits + (size_t)row * vocab;
    const int tid  = threadIdx.x;
    const int nthr = blockDim.x;
    float best = -INFINITY;
    uint32_t id = 0xFFFFFFFFu;
    const bool vec_ok = (vocab % 8 == 0) &&
                        ((reinterpret_cast<uintptr_t>(p) & 15) == 0);
    if (vec_ok) {
        const int nv = vocab >> 3;
        const uint4* pv = reinterpret_cast<const uint4*>(p);
        for (int i = tid; i < nv; i += nthr) {
            const uint4 r = pv[i];
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = ff_storedx2_to_f32(h[j]);
                const uint32_t base = (uint32_t)i * 8 + (uint32_t)j * 2;
                if (f.x > best || (f.x == best && base < id))     { best = f.x; id = base; }
                if (f.y > best || (f.y == best && base + 1 < id)) { best = f.y; id = base + 1; }
            }
        }
    } else {
        for (int i = tid; i < vocab; i += nthr) {
            const float v = ff_stored_to_f32(p[i]);
            if (v > best || (v == best && (uint32_t)i < id)) { best = v; id = i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ob    = __shfl_down_sync(FF_WARP_MASK, best, off);
        const uint32_t oi = __shfl_down_sync(FF_WARP_MASK, id, off);
        if (ob > best || (ob == best && oi < id)) { best = ob; id = oi; }
    }
    __shared__ float wv[32];
    __shared__ uint32_t wi[32];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { wv[warp] = best; wi[warp] = id; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (nthr + 31) >> 5;
        best = -INFINITY; id = 0xFFFFFFFFu;
        for (int w = lane; w < nw; w += 32) {
            const float v = wv[w];
            const uint32_t j = wi[w];
            if (v > best || (v == best && j < id)) { best = v; id = j; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ob    = __shfl_down_sync(FF_WARP_MASK, best, off);
            const uint32_t oi = __shfl_down_sync(FF_WARP_MASK, id, off);
            if (ob > best || (ob == best && oi < id)) { best = ob; id = oi; }
        }
        if (lane == 0) tokens[row] = id;
    }
}

__device__ __forceinline__ __nv_bfloat16 softcap_logit(__nv_bfloat16 x, float cap) {
    const float z = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x) / cap));
    const float t = __bfloat162float(__float2bfloat16_rn(tanhf(z)));
    return __float2bfloat16_rn(t * cap);
}

// Softcap over [vocab] BF16 logits fused with single-row argmax<<<1, T>>>, T <= 1024.
// Same rounding as act.cu:softcap (90-97) and same tie comparator as sample.cu:argmax (12-65):
// strictly greater post-softcap BF16 value wins; ties resolve to the lower index.
extern "C" __global__ void softcap_argmax(const __nv_bfloat16* logits, uint32_t* token,
                                          int vocab, float cap) {
    if (blockDim.x > 1024 || gridDim.x != 1 || vocab < 1 || !(cap > 0.0f) || !isfinite(cap)) {
        __trap();
        return;
    }
    const int tid  = threadIdx.x;
    const int nthr = blockDim.x;
    float best = -INFINITY;
    uint32_t id = 0xFFFFFFFFu;
    const bool vec_ok = (vocab % 8 == 0) &&
                        ((reinterpret_cast<uintptr_t>(logits) & 15) == 0);
    if (vec_ok) {
        const int nv = vocab >> 3;
        const uint4* p = reinterpret_cast<const uint4*>(logits);
        for (int i = tid; i < nv; i += nthr) {
            const uint4 r = p[i];
            const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&r);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __nv_bfloat16 s = softcap_logit(e[j], cap);
                const float v = __bfloat162float(s);
                const uint32_t idx = (uint32_t)i * 8 + (uint32_t)j;
                if (v > best || (v == best && idx < id)) { best = v; id = idx; }
            }
        }
    } else {
        for (int i = tid; i < vocab; i += nthr) {
            const __nv_bfloat16 s = softcap_logit(logits[i], cap);
            const float v = __bfloat162float(s);
            if (v > best || (v == best && (uint32_t)i < id)) { best = v; id = (uint32_t)i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ob    = __shfl_down_sync(FF_WARP_MASK, best, off);
        const uint32_t oi = __shfl_down_sync(FF_WARP_MASK, id, off);
        if (ob > best || (ob == best && oi < id)) { best = ob; id = oi; }
    }
    __shared__ float wv[32];
    __shared__ uint32_t wi[32];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { wv[warp] = best; wi[warp] = id; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (nthr + 31) >> 5;
        best = -INFINITY; id = 0xFFFFFFFFu;
        for (int w = lane; w < nw; w += 32) {
            const float v = wv[w];
            const uint32_t j = wi[w];
            if (v > best || (v == best && j < id)) { best = v; id = j; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ob    = __shfl_down_sync(FF_WARP_MASK, best, off);
            const uint32_t oi = __shfl_down_sync(FF_WARP_MASK, id, off);
            if (ob > best || (ob == best && oi < id)) { best = ob; id = oi; }
        }
        if (lane == 0) *token = id;
    }
}

extern "C" __global__ void advance(int* position) {
    if (threadIdx.x == 0) ++*position;
}

extern "C" __global__ void flint_decode_length(const int* position, int* length, int ring) {
  if (threadIdx.x == 0) {
    const int logical = *position + 1;
    *length = logical < ring ? logical : ring;
  }
}

// A call-scoped sticky error flag. The caller clears it before the first scan.
extern "C" __global__ void finite_bf16(
    const __nv_bfloat16* values, uint32_t* nonfinite, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && !isfinite(ff_stored_to_f32(values[i]))) {
        atomicOr(nonfinite, 1u);
    }
}

// The same scan over F16 words (exponent bits all ones) and over F32 values.
extern "C" __global__ void finite_f16(
    const uint16_t* values, uint32_t* nonfinite, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && (values[i] & 0x7c00u) == 0x7c00u) {
        atomicOr(nonfinite, 1u);
    }
}

extern "C" __global__ void finite_f32(
    const float* values, uint32_t* nonfinite, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && !isfinite(values[i])) {
        atomicOr(nonfinite, 1u);
    }
}

// Text-diffusion canvas sampler ops (definition: DiffusionGemma generation loop).
// All logits are FP32 post-softcap rows of [rows, vocab].

// out[i] = logits[i] / t (definition: scores / temperature, a division).
extern "C" __global__ void temperature_scale_f32(
    const float* __restrict__ logits, float* __restrict__ out,
    long long count, float t) {
  if (!(t > 0.0f) || !isfinite(t)) __trap();
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = logits[i] / t;
}

// Per-row categorical entropy in FP32: H = -sum(softmax(l) * log_softmax(l)),
// two passes (row max, then exp/sum and the weighted deviation sum), matching
// torch.distributions.Categorical.entropy over FP32 logits.
extern "C" __global__ void row_entropy_f32(
    const float* __restrict__ logits, float* __restrict__ entropy, int rows,
    long long vocab, int vocab_threads) {
  if (rows < 1 || vocab < 1 || vocab_threads < 1 || (blockDim.x & 31) != 0 ||
      (int)blockDim.x < vocab_threads || vocab % 16 != 0)
    __trap();
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* l = logits + (long long)row * vocab;
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(l) & 15) == 0);
  float mx = -INFINITY;
  if (tid < vocab_threads) {
    if (vec_ok) {
#pragma unroll 1
      for (long long c = (long long)tid * 4; c < vocab;
           c += (long long)vocab_threads * 4) {
        const float4 v = *reinterpret_cast<const float4*>(l + c);
        mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
      }
    } else {
      for (long long c = tid; c < vocab; c += vocab_threads)
        mx = fmaxf(mx, l[c]);
    }
  }
  __shared__ float s_red[32];
  for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_down_sync(FF_WARP_MASK, mx, off));
  if (lane == 0) s_red[warp] = mx;
  __syncthreads();
  mx = warp == 0 && lane < ((int)blockDim.x >> 5) ? s_red[lane] : -INFINITY;
  for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_down_sync(FF_WARP_MASK, mx, off));
  if (warp == 0 && lane == 0) s_red[0] = mx;
  __syncthreads();
  mx = s_red[0];
  __syncthreads();
  float acc = 0.0f;
  float dev = 0.0f;
  if (tid < vocab_threads) {
    if (vec_ok) {
#pragma unroll 1
      for (long long c = (long long)tid * 4; c < vocab;
           c += (long long)vocab_threads * 4) {
        const float4 v = *reinterpret_cast<const float4*>(l + c);
        float d = v.x - mx;
        float e = expf(d);
        acc += e;
        dev += e * d;
        d = v.y - mx;
        e = expf(d);
        acc += e;
        dev += e * d;
        d = v.z - mx;
        e = expf(d);
        acc += e;
        dev += e * d;
        d = v.w - mx;
        e = expf(d);
        acc += e;
        dev += e * d;
      }
    } else {
      for (long long c = tid; c < vocab; c += vocab_threads) {
        const float d = l[c] - mx;
        const float e = expf(d);
        acc += e;
        dev += e * d;
      }
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(FF_WARP_MASK, acc, off);
    dev += __shfl_down_sync(FF_WARP_MASK, dev, off);
  }
  if (lane == 0) { s_red[warp] = acc; }
  __shared__ float s_dev[32];
  if (lane == 0) s_dev[warp] = dev;
  __syncthreads();
  const int nw = (int)blockDim.x >> 5;
  if (warp == 0) {
    acc = lane < nw ? s_red[lane] : 0.0f;
    dev = lane < nw ? s_dev[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(FF_WARP_MASK, acc, off);
      dev += __shfl_down_sync(FF_WARP_MASK, dev, off);
    }
    if (lane == 0) {
      const float lse = logf(acc);
      entropy[row] = lse - dev / acc;
    }
  }
}

// Entropy-bound acceptance (definition EntropyBoundSampler.accept_canvas) over
// one canvas row set: sort entropies ascending, accept the prefix while
// cumsum(sorted) - sorted[k] <= bound, scatter back. n must be a power of two
// (canvas 256); one block, n threads, bitonic sort of (entropy, index).
extern "C" __global__ void entropy_bound_accept(
    const float* __restrict__ entropy, unsigned char* __restrict__ accept,
    int n, float bound) {
  if (n < 2 || (n & (n - 1)) != 0 || (int)blockDim.x != n ||
      !isfinite(bound) || bound <= 0.0f)
    __trap();
  __shared__ float s_e[1024];
  __shared__ int s_i[1024];
  __shared__ float s_cum[1024];
  __shared__ unsigned char s_mask[1024];
  const int i = threadIdx.x;
  s_e[i] = entropy[i];
  s_i[i] = i;
  __syncthreads();
  for (int k = 2; k <= n; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int a = i ^ j;
      if (a > i) {
        const bool up = (i & k) == 0;
        const float ei = s_e[i], ea = s_e[a];
        const int ii = s_i[i], ia = s_i[a];
        const bool swap = up ? (ea < ei || (ea == ei && ia < ii))
                             : (ea > ei || (ea == ei && ia > ii));
        if (swap) {
          s_e[i] = ea; s_e[a] = ei;
          s_i[i] = ia; s_i[a] = ii;
        }
      }
      __syncthreads();
    }
  }
  // Sequential inclusive cumsum on thread 0 in ascending sorted order: the
  // definition (torch.cumsum) adds in exactly this order, so the boundary
  // decision is bit-stable.
  if (i == 0) {
    float run = 0.0f;
    for (int k = 0; k < n; ++k) {
      run += s_e[k];
      s_cum[k] = run;
    }
  }
  __syncthreads();
  s_mask[i] = (s_cum[i] - s_e[i]) <= bound;
  accept[s_i[i]] = s_mask[i];
}

// Philox4_32-10 counter RNG (public algorithm, independent implementation).
// One thread produces 4 draws; out = floor(u01 * vocab) with u01 = word / 2^32.
__device__ __forceinline__ uint4 philox4_32_10(uint4 counter, uint2 key) {
  const unsigned mask = 0x9E3779B9u, round = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    if (r > 0) {
      key.x += mask;
      key.y += round;
    }
    const unsigned hi0 = __umulhi(0xD2511F53u, counter.x);
    const unsigned lo0 = 0xD2511F53u * counter.x;
    const unsigned hi1 = __umulhi(0xCD9E8D57u, counter.z);
    const unsigned lo1 = 0xCD9E8D57u * counter.z;
    counter = make_uint4(hi1 ^ counter.y ^ key.x, lo1, hi0 ^ counter.w ^ key.y,
                         lo0);
  }
  return counter;
}

extern "C" __global__ void philox_uniform_ids(
    unsigned long long seed, unsigned long long stream, int* __restrict__ out,
    long long count, int vocab) {
  if (vocab < 1 || count < 0) __trap();
  const long long base = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const uint2 key = make_uint2((unsigned)(seed & 0xffffffffu),
                               (unsigned)(seed >> 32));
  const uint4 counter = make_uint4((unsigned)(stream & 0xffffffffu),
                                   (unsigned)(stream >> 32),
                                   (unsigned)(base & 0xffffffffu),
                                   (unsigned)(base >> 32));
  const uint4 r = philox4_32_10(counter, key);
  for (int j = 0; j < 4; ++j) {
    const long long idx = base * 4 + j;
    if (idx < count) {
      const unsigned word = j == 0 ? r.x : j == 1 ? r.y : j == 2 ? r.z : r.w;
      // id = floor(word * vocab / 2^32), always < vocab.
      out[idx] = (int)(((unsigned long long)word * (unsigned long long)vocab) >> 32);
    }
  }
}

extern "C" __global__ void philox_uniform_f32(
    unsigned long long seed, unsigned long long stream, float* __restrict__ out,
    long long count) {
  if (count < 0 || (count > 0 && !out)) __trap();
  const long long base = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (base * 4 >= count) return;
  const uint2 key = make_uint2((unsigned)(seed & 0xffffffffu),
                               (unsigned)(seed >> 32));
  const uint4 counter = make_uint4((unsigned)(stream & 0xffffffffu),
                                   (unsigned)(stream >> 32),
                                   (unsigned)(base & 0xffffffffu),
                                   (unsigned)(base >> 32));
  const uint4 r = philox4_32_10(counter, key);
  const unsigned words[4] = {r.x, r.y, r.z, r.w};
  for (int j = 0; j < 4; ++j) {
    const long long idx = base * 4 + j;
    if (idx < count) {
      out[idx] = (float)((words[j] >> 8) * (1.0 / 16777216.0));
    }
  }
}

template <typename T>
__device__ __forceinline__ T philox_from_f32(float v);
template <>
__device__ __forceinline__ float philox_from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 philox_from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <typename T>
__device__ __forceinline__ void philox_normal_impl(
    unsigned long long seed, unsigned long long stream, T* __restrict__ out,
    long long count) {
  if (count < 0 || (count > 0 && !out)) __trap();
  const long long base = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (base * 4 >= count) return;
  const uint2 key = make_uint2((unsigned)(seed & 0xffffffffu),
                               (unsigned)(seed >> 32));
  const uint4 counter = make_uint4((unsigned)(stream & 0xffffffffu),
                                   (unsigned)(stream >> 32),
                                   (unsigned)(base & 0xffffffffu),
                                   (unsigned)(base >> 32));
  const uint4 r = philox4_32_10(counter, key);
  const float u0 = fmaxf((float)(((r.x >> 8) + 0.5) * (1.0 / 16777216.0)), 1e-7f);
  const float u1 = (float)((r.y >> 8) * (1.0 / 16777216.0)) * 6.28318530717958647692f;
  const float u2 = fmaxf((float)(((r.z >> 8) + 0.5) * (1.0 / 16777216.0)), 1e-7f);
  const float u3 = (float)((r.w >> 8) * (1.0 / 16777216.0)) * 6.28318530717958647692f;
  const float rad0 = sqrtf(-2.0f * logf(u0));
  const float rad1 = sqrtf(-2.0f * logf(u2));
  const float vals[4] = {
      rad0 * cosf(u1), rad0 * sinf(u1), rad1 * cosf(u3), rad1 * sinf(u3)};
  for (int j = 0; j < 4; ++j) {
    const long long idx = base * 4 + j;
    if (idx < count) out[idx] = philox_from_f32<T>(vals[j]);
  }
}

extern "C" __global__ void philox_normal_f32(
    unsigned long long seed, unsigned long long stream, float* __restrict__ out,
    long long count) {
  philox_normal_impl<float>(seed, stream, out, count);
}

extern "C" __global__ void philox_normal_bf16(
    unsigned long long seed, unsigned long long stream,
    __nv_bfloat16* __restrict__ out, long long count) {
  philox_normal_impl<__nv_bfloat16>(seed, stream, out, count);
}

// Generated-token repetition penalty, temperature, top-k, top-p and softmax.
extern "C" __global__ void __launch_bounds__(256) distribution_rows_bf16(
    const __nv_bfloat16* __restrict__ logits, float* __restrict__ probs,
    int rows, long long vocab, float temperature, int top_k, float top_p,
    const int* __restrict__ history, float repetition_penalty,
    int reserved_first, int reserved_last, int allow_token) {
  __shared__ float values[4096];
  __shared__ int ids[4096];
  if (rows < 1 || vocab < 1 || vocab > 4096 || blockDim.x != 256 ||
      !isfinite(temperature) || temperature <= 0.0f || top_k < 1 ||
      !isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f ||
      !isfinite(repetition_penalty) || repetition_penalty <= 0.0f) {
    __trap(); return;
  }
  const int row = blockIdx.x;
  int padded = 1;
  while (padded < vocab) padded <<= 1;
  for (int i = threadIdx.x; i < padded; i += 256) {
    ids[i] = i;
    if (i >= vocab) {
      values[i] = -INFINITY;
      continue;
    }
    float logit = __bfloat162float(logits[(long long)row * vocab + i]);
    if (!isfinite(logit)) { __trap(); return; }
    if (repetition_penalty != 1.0f && history[i] != 0) {
      logit = logit < 0.0f ? logit * repetition_penalty
                           : logit / repetition_penalty;
    }
    const bool reserved = i >= reserved_first && i <= reserved_last && i != allow_token;
    values[i] = reserved ? -INFINITY : logit / temperature;
  }
  __syncthreads();
  for (int size = 2; size <= padded; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = threadIdx.x; i < padded; i += 256) {
        const int j = i ^ stride;
        if (j > i) {
          const bool descending = (i & size) == 0;
          const float a = values[i];
          const float b = values[j];
          const bool after = a < b || (a == b && ids[i] > ids[j]);
          const bool before = a > b || (a == b && ids[i] < ids[j]);
          if ((descending && after) || (!descending && before)) {
            values[i] = b; values[j] = a;
            const int id = ids[i]; ids[i] = ids[j]; ids[j] = id;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = threadIdx.x; i < vocab; i += 256) probs[(long long)row * vocab + i] = 0.0f;
  __syncthreads();
  if (threadIdx.x == 0) {
    const int k = top_k < vocab ? top_k : (int)vocab;
    const float max_logit = values[0];
    const float kth_logit = values[k - 1];
    float total = 0.0f;
    int candidates = 0;
    for (int i = 0; i < vocab && isfinite(values[i]) && values[i] >= kth_logit; ++i) {
      values[i] = expf(values[i] - max_logit);
      total = __fadd_rn(total, values[i]);
      ++candidates;
    }
    if (candidates == 0 || !isfinite(total) || !(total > 0.0f)) { __trap(); return; }
    float cumulative = 0.0f;
    int keep = 0;
    for (int i = 0; i < candidates; ++i) {
      cumulative = __fadd_rn(cumulative, values[i] / total);
      ++keep;
      if (cumulative > top_p) break;
    }
    float retained = 0.0f;
    for (int i = 0; i < keep; ++i) retained = __fadd_rn(retained, values[i]);
    if (!isfinite(retained) || !(retained > 0.0f)) { __trap(); return; }
    for (int i = 0; i < keep; ++i) {
      probs[(long long)row * vocab + ids[i]] = values[i] / retained;
    }
  }
}

// Samples contiguous F32 CDF intervals from one Philox draw per row.
extern "C" __global__ void categorical_sample_rows(
    const float* __restrict__ probs, int* __restrict__ out, int rows,
    long long vocab, unsigned long long seed, unsigned long long stream,
    const unsigned long long* __restrict__ counter_base, int vocab_threads,
    int* __restrict__ history, int track_history) {
  if (rows < 1 || vocab < 1 || vocab_threads < 1 || (blockDim.x & 31) != 0 ||
      (int)blockDim.x != vocab_threads || vocab_threads > 1024 ||
      (track_history != 0 && track_history != 1))
    __trap();
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* p = probs + (long long)row * vocab;
#if defined(__HIP__)
  const int nw = (int)blockDim.x >> 5;
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(p) & 15) == 0) && (vocab >= 16);
  long long warp_chunk = (vocab + nw - 1) / nw;
  if (vec_ok) warp_chunk = (warp_chunk + 3) & ~3LL;
  const long long warp_lo = (long long)warp * warp_chunk < vocab ? (long long)warp * warp_chunk : vocab;
  const long long warp_hi = warp_lo + warp_chunk < vocab ? warp_lo + warp_chunk : vocab;
  const long long len = warp_hi - warp_lo;
  const long long vec_len = vec_ok ? (len & ~3LL) : 0LL;
  const long long nvec = vec_len >> 2;

  float sum = 0.0f;
  const float4* pw4 = reinterpret_cast<const float4*>(p + warp_lo);
  for (long long i = lane; i < nvec; i += 32) {
    const float4 v = pw4[i];
    if (!isfinite(v.x) || v.x < 0.0f || !isfinite(v.y) || v.y < 0.0f ||
        !isfinite(v.z) || v.z < 0.0f || !isfinite(v.w) || v.w < 0.0f) {
      __trap();
      return;
    }
    sum = __fadd_rn(sum, __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w)));
  }
  for (long long c = warp_lo + vec_len + lane; c < warp_hi; c += 32) {
    const float prob = p[c];
    if (!isfinite(prob) || prob < 0.0f) { __trap(); return; }
    sum = __fadd_rn(sum, prob);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(FF_WARP_MASK, sum, off));
  }

  __shared__ float s_warp[32];
  __shared__ float s_target;
  __shared__ int s_win_warp;
  if (lane == 0) s_warp[warp] = sum;
  __syncthreads();

  if (warp == 0) {
    const float raw = lane < nw ? s_warp[lane] : 0.0f;
    const bool warp_pos = (raw > 0.0f);
    float w = raw;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(FF_WARP_MASK, w, off);
      if (lane >= off) w = __fadd_rn(w, prev);
    }
    if (lane < nw) s_warp[lane] = w;
    int ok = 0;
    float my_target = 0.0f;
    if (lane == nw - 1 && isfinite(w) && (w > 0.0f)) {
      const uint2 key =
          make_uint2((unsigned)(seed & 0xffffffffu), (unsigned)(seed >> 32));
      const unsigned long long draw = counter_base[0] + (unsigned long long)row;
      const uint4 counter =
          make_uint4((unsigned)(stream & 0xffffffffu), (unsigned)(stream >> 32),
                     (unsigned)(draw & 0xffffffffu), (unsigned)(draw >> 32));
      const float u = fminf(
          (float)(philox4_32_10(counter, key).x * (1.0 / 4294967296.0)),
          0x1.fffffep-1f);
      my_target = fminf(__fmul_rn(u, w), nextafterf(w, 0.0f));
      ok = 1;
    }
    const bool valid = __shfl_sync(FF_WARP_MASK, ok, nw - 1) != 0;
    const float target_b = __shfl_sync(FF_WARP_MASK, my_target, nw - 1);
    const unsigned nz_mask =
        (unsigned)__ballot_sync(FF_WARP_MASK, lane < nw && warp_pos);
    const unsigned win_mask =
        (unsigned)__ballot_sync(FF_WARP_MASK, lane < nw && warp_pos && w > target_b);
    if (lane == 0) {
      s_target = target_b;
      s_win_warp = (!valid || nz_mask == 0)
          ? -1
          : ((win_mask != 0) ? (__ffs(win_mask) - 1) : (31 - __clz(nz_mask)));
    }
  }
  __syncthreads();

  if (s_win_warp < 0) { __trap(); return; }
  if (warp != s_win_warp) return;
  const float target = s_target;
  const float warp_base = warp == 0 ? 0.0f : s_warp[warp - 1];

  float prefix = warp_base;
  int lane_last_nz = -1;
  const long long nblocks = (nvec + 31) >> 5;
  for (long long blk = 0; blk < nblocks; ++blk) {
    const long long iv = (blk << 5) + lane;
    const bool in_b = iv < nvec;
    const float4 v = in_b ? pw4[iv] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool lane_pos =
        in_b && (v.x > 0.0f || v.y > 0.0f || v.z > 0.0f || v.w > 0.0f);
    const long long idx0 = warp_lo + (iv << 2);
    if (in_b) {
      if (v.w > 0.0f) lane_last_nz = (int)(idx0 + 3);
      else if (v.z > 0.0f) lane_last_nz = (int)(idx0 + 2);
      else if (v.y > 0.0f) lane_last_nz = (int)(idx0 + 1);
      else if (v.x > 0.0f) lane_last_nz = (int)(idx0 + 0);
    }
    float w_incl = __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w));
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(FF_WARP_MASK, w_incl, off);
      if (lane >= off) w_incl = __fadd_rn(w_incl, prev);
    }
    const float step_sum = __shfl_sync(FF_WARP_MASK, w_incl, 31);
    const float step_next = __fadd_rn(prefix, step_sum);
    if (step_next > target) {
      const float lane_hi = __fadd_rn(prefix, w_incl);
      const unsigned mask =
          (unsigned)__ballot_sync(FF_WARP_MASK, lane_pos && lane_hi > target);
      if (mask != 0) {
        const int win_lane = __ffs(mask) - 1;
        const float prev_hi = __shfl_up_sync(FF_WARP_MASK, lane_hi, 1);
        if (lane == win_lane) {
          const float win_start = (win_lane == 0) ? prefix : prev_hi;
          const float c0 = __fadd_rn(win_start, v.x);
          const float c1 = __fadd_rn(c0, v.y);
          const float c2 = __fadd_rn(c1, v.z);
          int pick;
          if (v.x > 0.0f && target < c0) pick = (int)(idx0 + 0);
          else if (v.y > 0.0f && target < c1) pick = (int)(idx0 + 1);
          else if (v.z > 0.0f && target < c2) pick = (int)(idx0 + 2);
          else if (v.w > 0.0f) pick = (int)(idx0 + 3);
          else if (v.z > 0.0f) pick = (int)(idx0 + 2);
          else if (v.y > 0.0f) pick = (int)(idx0 + 1);
          else pick = (int)(idx0 + 0);
          out[row] = pick;
          if (track_history) history[pick] = 1;
        }
        return;
      }
    }
    prefix = step_next;
  }

  for (long long base = warp_lo + vec_len; base < warp_hi; base += 32) {
    const long long c = base + lane;
    const float val = c < warp_hi ? p[c] : 0.0f;
    const bool lane_pos = (val > 0.0f);
    if (lane_pos) lane_last_nz = (int)c;
    float w_incl = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(FF_WARP_MASK, w_incl, off);
      if (lane >= off) w_incl = __fadd_rn(w_incl, prev);
    }
    const float step_sum = __shfl_sync(FF_WARP_MASK, w_incl, 31);
    const float step_next = __fadd_rn(prefix, step_sum);
    if (step_next > target) {
      const float lane_hi = __fadd_rn(prefix, w_incl);
      const unsigned mask =
          (unsigned)__ballot_sync(FF_WARP_MASK, lane_pos && lane_hi > target);
      if (mask != 0) {
        const int win_lane = __ffs(mask) - 1;
        if (lane == win_lane) {
          const int pick = (int)c;
          out[row] = pick;
          if (track_history) history[pick] = 1;
        }
        return;
      }
    }
    prefix = step_next;
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int other = __shfl_xor_sync(FF_WARP_MASK, lane_last_nz, off);
    if (other > lane_last_nz) lane_last_nz = other;
  }
  if (lane == 0) {
    if (lane_last_nz < 0) { __trap(); return; }
    out[row] = lane_last_nz;
    if (track_history) history[lane_last_nz] = 1;
  }
#else
  const uint2 key =
      make_uint2((unsigned)(seed & 0xffffffffu), (unsigned)(seed >> 32));
  const unsigned long long draw = counter_base[0] + (unsigned long long)row;
  const uint4 counter =
      make_uint4((unsigned)(stream & 0xffffffffu), (unsigned)(stream >> 32),
                 (unsigned)(draw & 0xffffffffu), (unsigned)(draw >> 32));
  const float u = fminf(
      (float)(philox4_32_10(counter, key).x * (1.0 / 4294967296.0)),
      0x1.fffffep-1f);
  const long long chunk = (vocab + vocab_threads - 1) / vocab_threads;
  const long long lo = (long long)tid * chunk;
  const long long hi = lo + chunk < vocab ? lo + chunk : vocab;

  __shared__ float s_scan[1024];
  float sum = 0.0f;
  for (long long c = lo; c < hi; ++c) {
    const float probability = p[c];
    if (!isfinite(probability) || probability < 0.0f) { __trap(); return; }
    sum = __fadd_rn(sum, probability);
  }
  s_scan[tid] = sum;
  __syncthreads();
  if (tid == 0) {
    float cumulative = 0.0f;
    for (int i = 0; i < vocab_threads; ++i) {
      cumulative = __fadd_rn(cumulative, s_scan[i]);
      s_scan[i] = cumulative;
    }
  }
  __syncthreads();
  const float total = s_scan[vocab_threads - 1];
  if (!isfinite(total) || !(total > 0.0f)) { __trap(); return; }
  const float target = fminf(__fmul_rn(u, total), nextafterf(total, 0.0f));
  const float base = tid == 0 ? 0.0f : s_scan[tid - 1];

  // The final local prefix equals this chunk's sum from the first pass.
  int mine = 0x7fffffff;
  if (target >= base && target < s_scan[tid]) {
    float local = 0.0f;
    float run = base;
    for (long long c = lo; c < hi && mine == 0x7fffffff; ++c) {
      local = __fadd_rn(local, p[c]);
      const float next = __fadd_rn(base, local);
      if (target >= run && target < next) mine = (int)c;
      run = next;
    }
  }

  __shared__ int s_pick[32];
  const int nw = (int)blockDim.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    const int other = __shfl_down_sync(FF_WARP_MASK, mine, off);
    if (other < mine) mine = other;
  }
  if (lane == 0) s_pick[warp] = mine;
  __syncthreads();
  if (warp == 0) {
    mine = lane < nw ? s_pick[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
      const int other = __shfl_down_sync(FF_WARP_MASK, mine, off);
      if (other < mine) mine = other;
    }
    if (lane == 0) {
      if (mine == 0x7fffffff) { __trap(); return; }
      out[row] = mine;
      if (track_history) history[mine] = 1;
    }
  }
#endif
}

// Adaptive stopping (definition StableAndConfidentStoppingCriteria):
// stable = the argmax canvas is unchanged from the previous step on every
// position; confident = mean entropy below the threshold. One block.
extern "C" __global__ void canvas_stability_stop(
    const int* __restrict__ argmax_prev, const int* __restrict__ argmax_cur,
    const float* __restrict__ entropy, unsigned char* __restrict__ stop, int n,
    float confidence) {
  if (n < 1 || (blockDim.x & 31) != 0 || !isfinite(confidence) ||
      confidence <= 0.0f)
    __trap();
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  int same = 1;
  float h = 0.0f;
  if (tid < n) {
    same = argmax_prev[tid] == argmax_cur[tid];
    h = entropy[tid];
  } else {
    h = 0.0f;
  }
  for (int off = 16; off > 0; off >>= 1) {
    same &= __shfl_down_sync(FF_WARP_MASK, same, off);
    h += __shfl_down_sync(FF_WARP_MASK, h, off);
  }
  __shared__ int s_same[32];
  __shared__ float s_h[32];
  if (lane == 0) { s_same[warp] = same; s_h[warp] = h; }
  __syncthreads();
  const int nw = (int)blockDim.x >> 5;
  if (warp == 0) {
    same = lane < nw ? s_same[lane] : 1;
    h = lane < nw ? s_h[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      same &= __shfl_down_sync(FF_WARP_MASK, same, off);
      h += __shfl_down_sync(FF_WARP_MASK, h, off);
    }
    if (lane == 0) *stop = (unsigned char)(same && h / n < confidence);
  }
}

// Per-row argmax over FP32 logits: strictly greater wins, ties to the lower
// index (torch.argmax semantics). Grid = rows, block = vocab_threads. Single
// pass: tracks (max, lowest index) per thread, warp, and block.
extern "C" __global__ void argmax_rows_f32(
    const float* __restrict__ logits, int* __restrict__ out, int rows,
    long long vocab, int vocab_threads) {
  if (rows < 1 || vocab < 1 || vocab_threads < 1 || (blockDim.x & 31) != 0 ||
      (int)blockDim.x != vocab_threads || vocab_threads > 1024)
    __trap();
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* l = logits + (long long)row * vocab;
  float best = -INFINITY;
  int mine = 0x7fffffff;
  auto offer = [&](float v, int idx) {
    if (v > best || (v == best && idx < mine)) {
      best = v;
      mine = idx;
    }
  };
  const long long vec_end =
      ((reinterpret_cast<uintptr_t>(l) & 15) == 0) ? (vocab & ~3LL) : 0LL;
#pragma unroll 1
  for (long long c = (long long)tid * 4; c < vec_end;
       c += (long long)vocab_threads * 4) {
    const float4 v = *reinterpret_cast<const float4*>(l + c);
    const int base = (int)c;
    offer(v.x, base);
    offer(v.y, base + 1);
    offer(v.z, base + 2);
    offer(v.w, base + 3);
  }
  for (long long c = vec_end + tid; c < vocab; c += vocab_threads)
    offer(l[c], (int)c);
  for (int off = 16; off > 0; off >>= 1) {
    const float ob = __shfl_down_sync(FF_WARP_MASK, best, off);
    const int oi = __shfl_down_sync(FF_WARP_MASK, mine, off);
    if (ob > best || (ob == best && oi < mine)) {
      best = ob;
      mine = oi;
    }
  }
  __shared__ float s_v[32];
  __shared__ int s_pick[32];
  if (lane == 0) {
    s_v[warp] = best;
    s_pick[warp] = mine;
  }
  __syncthreads();
  if (warp == 0) {
    const int nw = (int)blockDim.x >> 5;
    best = lane < nw ? s_v[lane] : -INFINITY;
    mine = lane < nw ? s_pick[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
      const float ob = __shfl_down_sync(FF_WARP_MASK, best, off);
      const int oi = __shfl_down_sync(FF_WARP_MASK, mine, off);
      if (ob > best || (ob == best && oi < mine)) {
        best = ob;
        mine = oi;
      }
    }
    if (lane == 0) {
      if (mine == 0x7fffffff) { __trap(); return; }
      out[row] = mine;
    }
  }
}

// One block normalizes scores[head, query, :] over the visible key interval [first, end).
extern "C" __global__ void masked_softmax_rows_f32(
    const float* __restrict__ scores, float* __restrict__ probs,
    uint32_t queries, uint32_t keys, uint32_t query_base, uint32_t valid_keys,
    uint32_t causal, uint32_t window, const uint32_t* query_base_dev,
    const uint32_t* valid_keys_dev) {
    if (query_base_dev) query_base = *query_base_dev;
    if (valid_keys_dev) valid_keys = *valid_keys_dev;
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !scores || !probs ||
        !queries || !keys || valid_keys > keys || causal > 1) {
        __trap();
        return;
    }
    const long long query = static_cast<long long>(query_base) + blockIdx.x % queries;
    const long long first = window && query >= window ? query - window + 1 : 0;
    const long long end = causal && query + 1 < valid_keys ? query + 1 : valid_keys;
    const uint64_t offset = uint64_t(blockIdx.x) * keys;
    softmax_row_f32<false, false, true>(scores + offset, probs + offset, nullptr, keys, first, end);
}

// Row softmax in FP32 with an optional BF16 copy: probs = exp(x-max)/sum.
extern "C" __global__ void softmax_rows_dual(const float* __restrict__ x,
    float* __restrict__ probs, __nv_bfloat16* __restrict__ probs_bf16, int rows,
    long long vocab) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const long long offset = (long long)r * vocab;
    if (probs_bf16)
        softmax_row_f32<false, true>(x + offset, probs + offset, probs_bf16 + offset, vocab);
    else
        softmax_row_f32<false, false>(x + offset, probs + offset, nullptr, vocab);
}

// state = [committed response length, returned rows, stopped, pending rows].
extern "C" __global__ void masked_block_init(int* block, unsigned char* pending,
    unsigned int* state, int rows, int mask, unsigned int capacity) {
    const int r = threadIdx.x;
    if (state[0] > capacity || (unsigned int)rows > capacity - state[0] || state[2]) {
        __trap(); return;
    }
    if (r < rows) { block[r] = mask; pending[r] = 1; }
    if (r == 0) { state[1] = 0; state[3] = rows; }
}

// p = [presence, frequency, repetition, reciprocal, length strength/start/reciprocal window,
//      close strength/start/reciprocal window].
extern "C" __global__ void token_history_bias(float* logits,
    const unsigned int* counts, const int* block, const unsigned int* state,
    const unsigned int* stops, const float* p, int rows, int vocab,
    int mask, int pad, int close, int stop_count) {
    __shared__ bool close_enabled;
    if (threadIdx.x == 0) {
        bool visible = counts[close] > 0;
        for (int r = 0; r < rows; ++r)
            visible |= block[r] != mask && block[r] == close;
        close_enabled = !visible;
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * vocab) return;
    const int token = i % vocab;
    if (token == mask) { logits[i] = -INFINITY; return; }
    float x = logits[i];
    if (isnan(x) || x == INFINITY) { __trap(); return; }
    const unsigned int count = counts[token];
    if (p[1] != 0.0f) x = fsub_mul_rn(x, (float)count, p[1]);
    if (p[0] != 0.0f) x = fsub_mul_rn(x, (float)(count > 0), p[0]);
    if (count && p[2] != 1.0f) x = __fmul_rn(x, x < 0.0f ? p[2] : p[3]);
    const float position = (float)(state[0] + i / vocab + 1);
    bool stop = token == pad;
    for (int j = 0; j < stop_count; ++j) stop |= token == (int)stops[j];
    if (stop && p[4] != 0.0f) {
        const float t = fminf(1.0f, fmaxf(0.0f, __fmul_rn(__fsub_rn(position, p[5]), p[6])));
        x = fadd_mul_rn(x, t, p[4]);
    }
    if (token == close && p[7] != 0.0f) {
        const float t = fminf(1.0f, fmaxf(0.0f, __fmul_rn(__fsub_rn(position, p[8]), p[9])));
        const float bias = __fmul_rn(t, p[7]);
        x = fadd_mul_rn(x, (float)close_enabled, bias);
    }
    logits[i] = x;
}

extern "C" __global__ void confidence_threshold_fill(const float* probabilities,
    const int* picks, int* block, unsigned char* pending, unsigned int* state,
    int rows, int vocab, float threshold) {
    const int r = threadIdx.x;
    const bool active = r < rows && pending[r];
    float confidence = -INFINITY;
    if (active) {
        const int pick = picks[r];
        if (pick < 0 || pick >= vocab) { __trap(); return; }
        confidence = probabilities[(long long)r * vocab + pick];
        if (!isfinite(confidence)) { __trap(); return; }
    }
    const unsigned selected = __ballot_sync(FF_WARP_MASK, active && confidence > threshold);
    const unsigned live = __ballot_sync(FF_WARP_MASK, active);
    if (!live) { __trap(); return; }
    float best_value = confidence;
    int best = active ? r : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        const float value = __shfl_down_sync(FF_WARP_MASK, best_value, off);
        const int index = __shfl_down_sync(FF_WARP_MASK, best, off);
        if (value > best_value || (value == best_value && index < best)) {
            best_value = value; best = index;
        }
    }
    best = __shfl_sync(FF_WARP_MASK, best, 0);
    const bool take = active && (confidence > threshold || (!selected && r == best));
    if (take) { block[r] = picks[r]; pending[r] = 0; }
    const unsigned left = __ballot_sync(FF_WARP_MASK, active && !take);
    if (r == 0) state[3] = __popc(left);
}

extern "C" __global__ void response_count_commit(const int* block,
    const unsigned char* pending, unsigned int* counts, unsigned int* state,
    const unsigned int* stops, int stop_count, int rows, int vocab,
    int remaining, unsigned int capacity) {
    if (threadIdx.x != 0) return;
    for (int r = 0; r < rows; ++r) {
        if (pending[r]) { __trap(); return; }
    }
    if (state[1] || state[3] || state[2] || remaining < 1 || remaining > rows ||
        state[0] > capacity || (unsigned int)remaining > capacity - state[0]) {
        __trap(); return;
    }
    unsigned int returned = 0;
    for (int r = 0; r < remaining; ++r) {
        const int token = block[r];
        if (token < 0 || token >= vocab) { __trap(); return; }
        ++counts[token]; ++returned;
        bool stop = false;
        for (int j = 0; j < stop_count; ++j) stop |= token == (int)stops[j];
        if (stop) { state[2] = 1; break; }
    }
    state[0] += returned;
    state[1] = returned;
}

// Canvas iterate update: accepted rows take the sampled pick, the rest take a
// fresh uniform renoise draw.
extern "C" __global__ void canvas_accept_scatter(const unsigned char* __restrict__ accept,
    const int* __restrict__ picks, const int* __restrict__ renoise,
    unsigned int* __restrict__ canvas_ids, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    canvas_ids[i] =
        (unsigned int)(accept[i] ? picks[i] : renoise[i]);
}

// Matches softmax_rows_dual exponential per backend (__expf on HIP, expf on CUDA).
__device__ __forceinline__ float ff_head_exp(float d) {
#if defined(__HIP__)
  return __expf(d);
#else
  return expf(d);
#endif
}

// Fused DiffusionGemma head pass 1: BF16 logits -> softcap -> /t -> online
// (max, Z, sum((x-m)*exp(x-m))) -> entropy, row_max, row_z, and argmax.
extern "C" __global__ void __launch_bounds__(1024) fused_head_stats_entropy_argmax(
    const __nv_bfloat16* __restrict__ head,
    float* __restrict__ row_max_out,
    float* __restrict__ row_z_out,
    float* __restrict__ entropy_out,
    int* __restrict__ argmax_out,
    int rows,
    long long vocab,
    float cap,
    float t) {
  if (rows < 1 || vocab < 1 || blockDim.x != 1024 ||
      !(cap > 0.0f) || !isfinite(cap) || !(t > 0.0f) || !isfinite(t)) {
    __trap();
    return;
  }
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const __nv_bfloat16* h = head + (long long)row * vocab;
  const bool vec_ok = (vocab >= 8) && ((reinterpret_cast<uintptr_t>(h) & 15) == 0);
  const long long vec_end = vec_ok ? (vocab & ~7LL) : 0LL;

  float m = -INFINITY;
  float z = 0.0f;
  float s = 0.0f;
  int mine = 0x7fffffff;

  auto offer_one = [&](float x, int idx) {
    if (isnan(x)) { __trap(); return; }
    if (x > m) {
      if (m > -INFINITY) {
        const float dm = x - m;
        if (dm > 88.0f) {
          z = 1.0f;
          s = 0.0f;
        } else {
          const float sc = ff_head_exp(-dm);
          s = sc * (s - dm * z);
          z = z * sc + 1.0f;
        }
      } else {
        z = 1.0f;
        s = 0.0f;
      }
      m = x;
      mine = idx;
    } else {
      if (x == m && idx < mine) mine = idx;
      if (m > -INFINITY) {
        const float d = x - m;
        if (d >= -88.0f) {
          const float e = ff_head_exp(d);
          z += e;
          s = fmaf(e, d, s);
        }
      }
    }
  };

  auto merge_state = [&](float om, float oz, float os, int oi) {
    if (om > m || (om == m && oi < mine)) mine = oi;
    if (om == -INFINITY) return;
    if (m == -INFINITY) {
      m = om;
      z = oz;
      s = os;
      return;
    }
    if (m >= om) {
      const float dm = m - om;
      if (dm <= 88.0f) {
        const float sc = ff_head_exp(-dm);
        s += sc * (os - dm * oz);
        z += sc * oz;
      }
    } else {
      const float dm = om - m;
      if (dm <= 88.0f) {
        const float sc = ff_head_exp(-dm);
        s = os + sc * (s - dm * z);
        z = oz + sc * z;
      } else {
        s = os;
        z = oz;
      }
      m = om;
    }
  };

  if (vec_ok) {
    union {
      uint4 u;
      __nv_bfloat16 h[8];
    } pack;
    const uint4* h8 = reinterpret_cast<const uint4*>(h);
#pragma unroll 1
    for (long long i = tid; i < (vec_end >> 3); i += 1024) {
      pack.u = h8[i];
      const int base = (int)(i << 3);
      float vals[8];
      float lm = -INFINITY;
      int lidx = base;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float x = (cap * tanhf(__bfloat162float(pack.h[k]) / cap)) / t;
        if (isnan(x)) { __trap(); return; }
        vals[k] = x;
        if (x > lm) { lm = x; lidx = base + k; }
      }
      if (lm > m) {
        if (m > -INFINITY) {
          const float dm = lm - m;
          if (dm <= 88.0f) {
            const float sc = ff_head_exp(-dm);
            s = sc * (s - dm * z);
            z *= sc;
          } else {
            s = 0.0f;
            z = 0.0f;
          }
        } else {
          s = 0.0f;
          z = 0.0f;
        }
        m = lm;
        mine = lidx;
      } else if (lm == m && lidx < mine) {
        mine = lidx;
      }
      if (m > -INFINITY) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float d = vals[k] - m;
          if (d >= -88.0f) {
            const float e = ff_head_exp(d);
            z += e;
            s = fmaf(e, d, s);
          }
        }
      }
    }
  }
  for (long long c = vec_end + tid; c < vocab; c += 1024) {
    const float x = (cap * tanhf(__bfloat162float(h[c]) / cap)) / t;
    offer_one(x, (int)c);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float om = __shfl_down_sync(FF_WARP_MASK, m, off);
    const float oz = __shfl_down_sync(FF_WARP_MASK, z, off);
    const float os = __shfl_down_sync(FF_WARP_MASK, s, off);
    const int oi = __shfl_down_sync(FF_WARP_MASK, mine, off);
    merge_state(om, oz, os, oi);
  }

  __shared__ float s_m[32];
  __shared__ float s_z[32];
  __shared__ float s_s[32];
  __shared__ int s_i[32];
  if (lane == 0) {
    s_m[warp] = m;
    s_z[warp] = z;
    s_s[warp] = s;
    s_i[warp] = mine;
  }
  __syncthreads();

  if (warp == 0) {
    m = s_m[lane];
    z = s_z[lane];
    s = s_s[lane];
    mine = s_i[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float om = __shfl_down_sync(FF_WARP_MASK, m, off);
      const float oz = __shfl_down_sync(FF_WARP_MASK, z, off);
      const float os = __shfl_down_sync(FF_WARP_MASK, s, off);
      const int oi = __shfl_down_sync(FF_WARP_MASK, mine, off);
      merge_state(om, oz, os, oi);
    }
    if (lane == 0) {
      if (!isfinite(m) || !isfinite(z) || !(z > 0.0f) || !isfinite(s) ||
          mine == 0x7fffffff) {
        __trap();
        return;
      }
      row_max_out[row] = m;
      row_z_out[row] = z;
      entropy_out[row] = logf(z) - s / z;
      argmax_out[row] = mine;
    }
  }
}

// Fused DiffusionGemma head pass 2: streams BF16 logits -> writes BF16 softmax
// probabilities using (row_max, row_z) from pass 1, and samples one categorical
// token per row with Philox4x32-10 using an L1/L2-cached winning-warp rescan.
// Fused DiffusionGemma head pass 2: streams BF16 logits across 32 contiguous
// chunks so all 1024 threads hit one coalesced 16 KB DRAM window per step,
// writes BF16 softmax probabilities, and samples one categorical token per row
// with Philox4x32-10 using an L2-cached winning-chunk rescan.
extern "C" __global__ void __launch_bounds__(1024) fused_head_soft_sample_bf16(
    const __nv_bfloat16* __restrict__ head,
    const float* __restrict__ row_max_in,
    const float* __restrict__ row_z_in,
    __nv_bfloat16* __restrict__ soft_out,
    int* __restrict__ picks_out,
    int rows,
    long long vocab,
    float cap,
    float t,
    unsigned long long seed,
    unsigned long long stream,
    const unsigned long long* __restrict__ counter_base) {
  if (rows < 1 || vocab < 1 || blockDim.x != 1024 ||
      !(cap > 0.0f) || !isfinite(cap) || !(t > 0.0f) || !isfinite(t)) {
    __trap();
    return;
  }
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float mx = row_max_in[row];
  const float rz = row_z_in[row];
  if (!isfinite(mx) || !isfinite(rz) || !(rz > 0.0f)) {
    __trap();
    return;
  }
  const float inv_z = 1.0f / rz;
  const __nv_bfloat16* h = head + (long long)row * vocab;
  __nv_bfloat16* so = soft_out + (long long)row * vocab;

  const bool vec_ok = (vocab >= 8) &&
                      ((reinterpret_cast<uintptr_t>(h) & 15) == 0) &&
                      ((reinterpret_cast<uintptr_t>(so) & 15) == 0);
  const long long nvec = vec_ok ? (vocab >> 3) : 0LL;
  const long long vec_end = nvec << 3;
  const long long chunk_v = (nvec + 31) / 32;
  const long long sc_chunk = (vocab + 31) / 32;
  const uint4* h8 = reinterpret_cast<const uint4*>(h);
  uint4* s8 = reinterpret_cast<uint4*>(so);

  union Bf16x8 {
    uint4 u;
    __nv_bfloat162 h2[4];
    __nv_bfloat16 h[8];
  };

  __shared__ float s_red[32];
  __shared__ float s_chunk[32];
  __shared__ float s_target;
  __shared__ int s_win_chunk;

  for (int ch = 0; ch < 32; ++ch) {
    float sum = 0.0f;
    if (vec_ok) {
      const long long lo = (long long)ch * chunk_v;
      const long long hi = lo + chunk_v < nvec ? lo + chunk_v : nvec;
      for (long long i = lo + tid; i < hi; i += 1024) {
        Bf16x8 in, out;
        in.u = h8[i];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float p0 = ff_head_exp((cap * tanhf(__bfloat162float(in.h[2 * k]) / cap)) / t - mx) * inv_z;
          const float p1 = ff_head_exp((cap * tanhf(__bfloat162float(in.h[2 * k + 1]) / cap)) / t - mx) * inv_z;
          if (!isfinite(p0) || p0 < 0.0f || !isfinite(p1) || p1 < 0.0f) {
            __trap();
            return;
          }
          out.h2[k] = __floats2bfloat162_rn(p0, p1);
          sum = __fadd_rn(sum, __fadd_rn(p0, p1));
        }
        s8[i] = out.u;
      }
      if (ch == 31) {
        for (long long c = vec_end + tid; c < vocab; c += 1024) {
          const float pk = ff_head_exp((cap * tanhf(__bfloat162float(h[c]) / cap)) / t - mx) * inv_z;
          if (!isfinite(pk) || pk < 0.0f) { __trap(); return; }
          so[c] = __float2bfloat16_rn(pk);
          sum = __fadd_rn(sum, pk);
        }
      }
    } else {
      const long long lo = (long long)ch * sc_chunk < vocab ? (long long)ch * sc_chunk : vocab;
      const long long hi = lo + sc_chunk < vocab ? lo + sc_chunk : vocab;
      for (long long c = lo + tid; c < hi; c += 1024) {
        const float pk = ff_head_exp((cap * tanhf(__bfloat162float(h[c]) / cap)) / t - mx) * inv_z;
        if (!isfinite(pk) || pk < 0.0f) { __trap(); return; }
        so[c] = __float2bfloat16_rn(pk);
        sum = __fadd_rn(sum, pk);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum = __fadd_rn(sum, __shfl_xor_sync(FF_WARP_MASK, sum, off));
    }
    if (lane == 0) s_red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
      float w = s_red[lane];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        w = __fadd_rn(w, __shfl_xor_sync(FF_WARP_MASK, w, off));
      }
      if (lane == 0) s_chunk[ch] = w;
    }
    __syncthreads();
  }

  if (warp == 0) {
    const float raw = s_chunk[lane];
    const bool chunk_pos = (raw > 0.0f);
    float w = raw;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(FF_WARP_MASK, w, off);
      if (lane >= off) w = __fadd_rn(w, prev);
    }
    s_chunk[lane] = w;
    int ok = 0;
    float my_target = 0.0f;
    if (lane == 31 && isfinite(w) && (w > 0.0f)) {
      const uint2 key =
          make_uint2((unsigned)(seed & 0xffffffffu), (unsigned)(seed >> 32));
      const unsigned long long draw = counter_base[0] + (unsigned long long)row;
      const uint4 counter =
          make_uint4((unsigned)(stream & 0xffffffffu), (unsigned)(stream >> 32),
                     (unsigned)(draw & 0xffffffffu), (unsigned)(draw >> 32));
      const float u = fminf(
          (float)(philox4_32_10(counter, key).x * (1.0 / 4294967296.0)),
          0x1.fffffep-1f);
      my_target = fminf(__fmul_rn(u, w), nextafterf(w, 0.0f));
      ok = 1;
    }
    const bool valid = __shfl_sync(FF_WARP_MASK, ok, 31) != 0;
    const float target_b = __shfl_sync(FF_WARP_MASK, my_target, 31);
    const unsigned nz_mask = (unsigned)__ballot_sync(FF_WARP_MASK, chunk_pos);
    const unsigned win_mask =
        (unsigned)__ballot_sync(FF_WARP_MASK, chunk_pos && w > target_b);
    if (lane == 0) {
      s_target = target_b;
      s_win_chunk = (!valid || nz_mask == 0)
          ? -1
          : ((win_mask != 0) ? (__ffs(win_mask) - 1) : (31 - __clz(nz_mask)));
    }
  }
  __syncthreads();

  const int wc = s_win_chunk;
  if (wc < 0) { __trap(); return; }
  if (warp != 0) return;

  const float target = s_target;
  float prefix = wc == 0 ? 0.0f : s_chunk[wc - 1];
  int lane_last_nz = -1;

  if (vec_ok) {
    const long long lo = (long long)wc * chunk_v;
    const long long hi = lo + chunk_v < nvec ? lo + chunk_v : nvec;
    const long long cnt = hi - lo;
    const long long nblocks = (cnt + 31) >> 5;
    for (long long blk = 0; blk < nblocks; ++blk) {
      const long long iv = lo + (blk << 5) + lane;
      const bool in_b = iv < hi;
      float p[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      bool lane_pos = false;
      const long long idx0 = iv << 3;
      if (in_b) {
        Bf16x8 in;
        in.u = h8[iv];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float pk = ff_head_exp((cap * tanhf(__bfloat162float(in.h[k]) / cap)) / t - mx) * inv_z;
          p[k] = pk;
          if (pk > 0.0f) {
            lane_pos = true;
            lane_last_nz = (int)(idx0 + k);
          }
        }
      }
      float w_incl = __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])),
                               __fadd_rn(__fadd_rn(p[4], p[5]), __fadd_rn(p[6], p[7])));
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float prev = __shfl_up_sync(FF_WARP_MASK, w_incl, off);
        if (lane >= off) w_incl = __fadd_rn(w_incl, prev);
      }
      const float step_sum = __shfl_sync(FF_WARP_MASK, w_incl, 31);
      const float step_next = __fadd_rn(prefix, step_sum);
      if (step_next > target) {
        const float lane_hi = __fadd_rn(prefix, w_incl);
        const unsigned mask =
            (unsigned)__ballot_sync(FF_WARP_MASK, lane_pos && lane_hi > target);
        if (mask != 0) {
          const int win_lane = __ffs(mask) - 1;
          const float prev_hi = __shfl_up_sync(FF_WARP_MASK, lane_hi, 1);
          if (lane == win_lane) {
            float acc = (win_lane == 0) ? prefix : prev_hi;
            int pick = -1;
            int last_nz = -1;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              acc = __fadd_rn(acc, p[k]);
              if (p[k] > 0.0f) {
                last_nz = (int)(idx0 + k);
                if (pick < 0 && target < acc) pick = last_nz;
              }
            }
            picks_out[row] = (pick >= 0) ? pick : last_nz;
          }
          return;
        }
      }
      prefix = step_next;
    }
    if (wc == 31) {
      for (long long base = vec_end; base < vocab; base += 32) {
        const long long c = base + lane;
        const float pk = c < vocab
            ? ff_head_exp((cap * tanhf(__bfloat162float(h[c]) / cap)) / t - mx) * inv_z
            : 0.0f;
        const bool lane_pos = (pk > 0.0f);
        if (lane_pos) lane_last_nz = (int)c;
        float w_incl = pk;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const float prev = __shfl_up_sync(FF_WARP_MASK, w_incl, off);
          if (lane >= off) w_incl = __fadd_rn(w_incl, prev);
        }
        const float step_sum = __shfl_sync(FF_WARP_MASK, w_incl, 31);
        const float step_next = __fadd_rn(prefix, step_sum);
        if (step_next > target) {
          const float lane_hi = __fadd_rn(prefix, w_incl);
          const unsigned mask =
              (unsigned)__ballot_sync(FF_WARP_MASK, lane_pos && lane_hi > target);
          if (mask != 0) {
            const int win_lane = __ffs(mask) - 1;
            if (lane == win_lane) picks_out[row] = (int)c;
            return;
          }
        }
        prefix = step_next;
      }
    }
  } else {
    const long long lo = (long long)wc * sc_chunk < vocab ? (long long)wc * sc_chunk : vocab;
    const long long hi = lo + sc_chunk < vocab ? lo + sc_chunk : vocab;
    for (long long base = lo; base < hi; base += 32) {
      const long long c = base + lane;
      const float pk = c < hi
          ? ff_head_exp((cap * tanhf(__bfloat162float(h[c]) / cap)) / t - mx) * inv_z
          : 0.0f;
      const bool lane_pos = (pk > 0.0f);
      if (lane_pos) lane_last_nz = (int)c;
      float w_incl = pk;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float prev = __shfl_up_sync(FF_WARP_MASK, w_incl, off);
        if (lane >= off) w_incl = __fadd_rn(w_incl, prev);
      }
      const float step_sum = __shfl_sync(FF_WARP_MASK, w_incl, 31);
      const float step_next = __fadd_rn(prefix, step_sum);
      if (step_next > target) {
        const float lane_hi = __fadd_rn(prefix, w_incl);
        const unsigned mask =
            (unsigned)__ballot_sync(FF_WARP_MASK, lane_pos && lane_hi > target);
        if (mask != 0) {
          const int win_lane = __ffs(mask) - 1;
          if (lane == win_lane) picks_out[row] = (int)c;
          return;
        }
      }
      prefix = step_next;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int other = __shfl_xor_sync(FF_WARP_MASK, lane_last_nz, off);
    if (other > lane_last_nz) lane_last_nz = other;
  }
  if (lane == 0) {
    if (lane_last_nz < 0) { __trap(); return; }
    picks_out[row] = lane_last_nz;
  }
}
