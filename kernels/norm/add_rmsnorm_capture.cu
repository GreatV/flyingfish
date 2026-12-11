// BF16 residual capture with standard RMSNorm (mode 0); hidden a positive multiple of kVec (8).
#include "../common/gpu_compat.cuh"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
// sm75 16-bit load is cvt.f32.f16. sm75 16-bit store is cvt.rn.f16.f32.
#include "../common/ff_sm75_f16.cuh"
#define __bfloat162float(v) ff_f32_from_f16((v))
#define __bfloat1622float2(v) ff_f32x2((v))
#define __float2bfloat16(v) ff_f16_from_f32<__nv_bfloat16>((v))
#define __float2bfloat16_rn(v) ff_f16_from_f32<__nv_bfloat16>((v))
#define __floats2bfloat162_rn(a, b) ff_f16x2((a), (b))
#define __hadd(a, b) ff_hadd((a), (b))
#define __hadd_rn(a, b) ff_hadd((a), (b))
#define __hadd2(a, b) ff_hadd2((a), (b))
#define __hsub(a, b) ff_hsub((a), (b))
#define __hsub_rn(a, b) ff_hsub((a), (b))
#define __hmul(a, b) ff_hmul((a), (b))
#define __hmul_rn(a, b) ff_hmul((a), (b))
#endif
#include "../quant/q38/q38_contract.cuh"

namespace add_norm_capture {

using bf16 = __nv_bfloat16;

constexpr int kVec = 8;            // bf16 elements per 16 B access
constexpr int kMaxPerThread = 8;   // elements cached per thread in registers

__device__ __forceinline__ void shape(int rows, int hidden, float eps, unsigned nthr) {
    if (hidden < kVec || (hidden & (kVec - 1))) __trap();
    if (rows < 1) __trap();
    if (!(eps >= 0.f) || !isfinite(eps)) __trap();
    if (nthr < 32u || nthr > 1024u || (nthr & 31u)) __trap();
}

__device__ __forceinline__ void rect(int hidden, int dst_pitch, int dst_col) {
    if (dst_pitch <= 0 || dst_col < 0) __trap();
    if (dst_col + hidden > dst_pitch) __trap();
    if ((dst_pitch & (kVec - 1)) || (dst_col & (kVec - 1))) __trap();
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FF_WARP_MASK, v, o);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int tid = threadIdx.x;
    const int nw = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < nw) ? smem[tid] : 0.0f;
        t = warp_reduce_sum(t);
        if (tid == 0) smem[0] = t;
    }
    __syncthreads();
    return smem[0];
}

template <int VEC>
__device__ __forceinline__ void ld_vec(const bf16* __restrict__ p, float* __restrict__ f) {
    if constexpr (VEC % 8 == 0) {
        union U { float4 v; __nv_bfloat162 h[4]; } u;
        u.v = *reinterpret_cast<const float4*>(p);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 t = __bfloat1622float2(u.h[k]);
            f[2 * k] = t.x;
            f[2 * k + 1] = t.y;
        }
    } else if constexpr (VEC % 4 == 0) {
        union U { float2 v; __nv_bfloat162 h[2]; } u;
        u.v = *reinterpret_cast<const float2*>(p);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float2 t = __bfloat1622float2(u.h[k]);
            f[2 * k] = t.x;
            f[2 * k + 1] = t.y;
        }
    } else if constexpr (VEC % 2 == 0) {
        __nv_bfloat162 h = *reinterpret_cast<const __nv_bfloat162*>(p);
        float2 t = __bfloat1622float2(h);
        f[0] = t.x;
        f[1] = t.y;
    } else {
#pragma unroll
        for (int k = 0; k < VEC; ++k) f[k] = __bfloat162float(p[k]);
    }
}

template <int VEC>
__device__ __forceinline__ void st_vec(bf16* __restrict__ p, const float* __restrict__ f) {
    if constexpr (VEC % 8 == 0) {
        union U { float4 v; __nv_bfloat162 h[4]; } u;
#pragma unroll
        for (int k = 0; k < 4; ++k) u.h[k] = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
        *reinterpret_cast<float4*>(p) = u.v;
    } else if constexpr (VEC % 4 == 0) {
        union U { float2 v; __nv_bfloat162 h[2]; } u;
#pragma unroll
        for (int k = 0; k < 2; ++k) u.h[k] = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
        *reinterpret_cast<float2*>(p) = u.v;
    } else if constexpr (VEC % 2 == 0) {
        *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(f[0], f[1]);
    } else {
#pragma unroll
        for (int k = 0; k < VEC; ++k) p[k] = __float2bfloat16(f[k]);
    }
}

template <int VEC>
__device__ __forceinline__ void st_vec_bf16(bf16* __restrict__ p, const bf16* __restrict__ v) {
    static_assert(VEC % 8 == 0, "vector store needs a multiple of 8 elements");
    union U { float4 v; __nv_bfloat162 h[VEC / 2]; } u;
#pragma unroll
    for (int k = 0; k < VEC / 2; ++k) u.h[k] = __nv_bfloat162(v[2 * k], v[2 * k + 1]);
    *reinterpret_cast<float4*>(p) = u.v;
}

template <int VEC>
__device__ __forceinline__ void add_rmsnorm_capture_row(const bf16* __restrict__ x,
                                                        const bf16* res,
                                                        const bf16* __restrict__ w,
                                                        bf16* __restrict__ y,
                                                        bf16* res_out,
                                                        bf16* __restrict__ capture,
                                                        int n, float eps, int dst_pitch,
                                                        int dst_col, int row) {
    __shared__ float smem[32];
    const int nthr = blockDim.x;
    const int gid = threadIdx.x;
    const int nv = n / VEC;
    const bool cached = (nv <= nthr * (kMaxPerThread / VEC));   // block-uniform
    bf16* cap = capture + (size_t)row * dst_pitch + dst_col;

    float rr[kMaxPerThread];
    float ssq = 0.0f;
    if (cached) {
#pragma unroll
        for (int i = 0; i < kMaxPerThread / VEC; ++i) {
            const int c = gid + i * nthr;
            if (c < nv) {
                const size_t idx = (size_t)c * VEC;
                float a[VEC], b[VEC];
                ld_vec<VEC>(x + idx, a);
                ld_vec<VEC>(res + idx, b);
                bf16 s[VEC];
#pragma unroll
                for (int j = 0; j < VEC; ++j) s[j] = __float2bfloat16(b[j] + a[j]);
                st_vec_bf16<VEC>(res_out + idx, s);
                st_vec_bf16<VEC>(cap + idx, s);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    rr[i * VEC + j] = __bfloat162float(s[j]);
                    ssq += rr[i * VEC + j] * rr[i * VEC + j];
                }
            }
        }
    } else {
        for (int c = gid; c < nv; c += nthr) {
            const size_t idx = (size_t)c * VEC;
            float a[VEC], b[VEC];
            ld_vec<VEC>(x + idx, a);
            ld_vec<VEC>(res + idx, b);
            bf16 s[VEC];
#pragma unroll
            for (int j = 0; j < VEC; ++j) s[j] = __float2bfloat16(b[j] + a[j]);
            st_vec_bf16<VEC>(res_out + idx, s);
            st_vec_bf16<VEC>(cap + idx, s);
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                b[j] = __bfloat162float(s[j]);
                ssq += b[j] * b[j];
            }
        }
    }
    const float rstd = rsqrtf(block_reduce_sum(ssq, smem) / (float)n + eps);

    if (cached) {
#pragma unroll
        for (int i = 0; i < kMaxPerThread / VEC; ++i) {
            const int c = gid + i * nthr;
            if (c < nv) {
                const size_t idx = (size_t)c * VEC;
                float ww[VEC], out[VEC];
                ld_vec<VEC>(w + idx, ww);
#pragma unroll
                for (int j = 0; j < VEC; ++j) out[j] = rr[i * VEC + j] * rstd * ww[j];
                st_vec<VEC>(y + idx, out);
            }
        }
    } else {
        for (int c = gid; c < nv; c += nthr) {
            const size_t idx = (size_t)c * VEC;
            float b[VEC], ww[VEC], out[VEC];
            ld_vec<VEC>(res_out + idx, b);
            ld_vec<VEC>(w + idx, ww);
#pragma unroll
            for (int j = 0; j < VEC; ++j) out[j] = b[j] * rstd * ww[j];
            st_vec<VEC>(y + idx, out);
        }
    }
}


}

extern "C" __global__ __launch_bounds__(256) void add_rmsnorm_capture(
    const __nv_bfloat16* x, const __nv_bfloat16* res, const __nv_bfloat16* w,
    __nv_bfloat16* y, __nv_bfloat16* res_out, __nv_bfloat16* capture,
    int rows, int hidden, float eps, int pitch, int column, int mode,
    const Q38SequenceMeta* meta, int base) {
    using namespace add_norm_capture;
    shape(rows, hidden, eps, blockDim.x);
    rect(hidden, pitch, column);
    if (!x || !res || !w || !y || !res_out || !capture || mode != 0 ||
        blockDim.x != 256 || base < 0) __trap();
    if (meta) q38_meta_guard(meta);
    const int valid = meta ? meta->valid_rows : rows;
    if (int(gridDim.x) != rows) __trap();
    const int row = base + int(blockIdx.x);
    if (row >= valid) return;
    const size_t offset = size_t(row) * hidden;
    add_rmsnorm_capture_row<8>(x + offset, res + offset, w, y + offset,
                               res_out + offset, capture, hidden, eps, pitch, column, row);
}
