// Fused RoPE rotation + KV-cache write (chain/decode); bitwise-identical to
// rope followed by kv_write.
// __trap() unless q_heads and kv_heads are positive, dim is positive and even,
// theta finite and > 0, rows >= 1, and 0 <= *start <= capacity - rows.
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

namespace rope_kv_guard {
__device__ __forceinline__ void shape(int rows, int q_heads, int kv_heads,
                                      int dim, float theta) {
    if (q_heads < 1 || kv_heads < 1 || dim < 2 || (dim & 1)) __trap();
    if (!(theta > 0.f) || !isfinite(theta)) __trap();
    if (rows < 1) __trap();
}
__device__ __forceinline__ void extent(int start, int rows, int capacity) {
    if (start < 0 || capacity <= 0 || start > capacity - rows) __trap();
}
}

extern "C" __global__ void rope_kv(__nv_bfloat16* __restrict__ qkv,
                                   __nv_bfloat16* __restrict__ k,
                                   __nv_bfloat16* __restrict__ v,
                                   const int* __restrict__ start, int rows,
                                   int q_heads, int kv_heads, int dim,
                                   float theta, int capacity) {
    rope_kv_guard::shape(rows, q_heads, kv_heads, dim, theta);
    rope_kv_guard::extent(*start, rows, capacity);
    const int half = dim / 2;
    const int heads = q_heads + 2 * kv_heads;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads * half) return;
    const int d = i % half;
    const int head = (i / half) % heads;
    const int row = i / (half * heads);
    const int off = row * heads * dim + head * dim + d;
    if (head < q_heads + kv_heads) {
        float inv_freq = 1.0f / powf(theta, float(2 * d) / dim);
        float angle = float(*start + row) * inv_freq;
        __nv_bfloat16 c = __float2bfloat16(cosf(angle));
        __nv_bfloat16 s = __float2bfloat16(sinf(angle));
        __nv_bfloat16 a = qkv[off];
        __nv_bfloat16 b = qkv[off + half];
        __nv_bfloat16 x = __hsub_rn(__hmul_rn(a, c), __hmul_rn(b, s));
        __nv_bfloat16 y = __hadd_rn(__hmul_rn(b, c), __hmul_rn(a, s));
        qkv[off] = x;
        qkv[off + half] = y;
        if (head >= q_heads) {
            size_t dst = ((size_t)(head - q_heads) * capacity + *start + row) * dim + d;
            k[dst] = x;
            k[dst + half] = y;
        }
    } else {
        size_t dst = ((size_t)(head - q_heads - kv_heads) * capacity + *start + row) * dim + d;
        v[dst] = qkv[off];
        v[dst + half] = qkv[off + half];
    }
}
