#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
// sm75 16-bit load is cvt.f32.f16. sm75 16-bit store is cvt.rn.f16.f32.
#include "../arch/gpu_compat.cuh"
#include "../quant/q38_contract.cuh"
#define FF_SM75_BF16_ALIAS
#include "../arch/sm75_f16.cuh"

// mode: 0 = SiLU, product rounded twice; 1 = SiLU, rounded once; 2 = GELU (tanh form), product rounded twice;
// 3 = SiLU of the upper half times the lower half, product rounded twice.
__device__ __forceinline__ float gelu_tanh(float x) {
    const float cube = x * x * x;
    const float inner = 0.7978845608028654f * (x + 0.044715f * cube);
    return 0.5f * x * (1.0f + tanhf(inner));
}

template <int EPT> struct SiluVec;
template <> struct SiluVec<1> { using T = __nv_bfloat16; static constexpr uintptr_t ALIGN = 1u; static constexpr int SHIFT = 0; };
template <> struct SiluVec<2> { using T = uint32_t;      static constexpr uintptr_t ALIGN = 3u; static constexpr int SHIFT = 1; };
template <> struct SiluVec<4> { using T = uint2;         static constexpr uintptr_t ALIGN = 7u; static constexpr int SHIFT = 2; };
template <> struct SiluVec<8> { using T = uint4;         static constexpr uintptr_t ALIGN = 15u; static constexpr int SHIFT = 3; };

__device__ __forceinline__ __nv_bfloat16 silu_mul_elem(
    const __nv_bfloat16 g_bf, const __nv_bfloat16 u_bf, const int mode) {
    const float g = __bfloat162float(g_bf);
    const float u = __bfloat162float(u_bf);
    if (mode == 3) {
        return __hmul(__float2bfloat16(u / (1.0f + expf(-u))), g_bf);
    } else if (mode == 2) {
        return __hmul(__float2bfloat16(gelu_tanh(g)), u_bf);
    } else if (mode == 1) {
        return __float2bfloat16(g / (1.0f + expf(-g)) * u);
    } else {
        const __nv_bfloat16 s = __float2bfloat16(g / (1.0f + expf(-g)));
        return __hmul(s, u_bf);
    }
}

template <int EPT>
__device__ __forceinline__ void silu_mul_body(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                              int rows, int dim, int mode) {
    using V = typename SiluVec<EPT>::T;
    constexpr uintptr_t ALIGN = SiluVec<EPT>::ALIGN;
    constexpr int SHIFT = SiluVec<EPT>::SHIFT;
    if ((unsigned)mode > 3u || rows <= 0 || dim <= 0 || (dim & (EPT - 1)) != 0 ||
        (long long)rows * dim > 2147483647LL || !gu || !y ||
        ((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(y)) &
         ALIGN) != 0u) {
        __trap();
        return;
    }
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_dim = dim >> SHIFT;
    if (vec >= rows * vec_dim) return;
    const int row = (rows == 1) ? 0 : (vec / vec_dim);
    const int vd = (rows == 1) ? vec : (vec - row * vec_dim);
    if constexpr (EPT == 1) {
        y[vec] = silu_mul_elem(gu[row * 2 * vec_dim + vd],
                               gu[row * 2 * vec_dim + vec_dim + vd], mode);
    } else {
        const V gv = reinterpret_cast<const V*>(gu)[row * 2 * vec_dim + vd];
        const V uv = reinterpret_cast<const V*>(gu)[row * 2 * vec_dim + vec_dim + vd];
        const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
        const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
        V yv;
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(&yv);
        #pragma unroll
        for (int j = 0; j < EPT; ++j) {
            yp[j] = silu_mul_elem(gp[j], up[j], mode);
        }
        reinterpret_cast<V*>(y)[vec] = yv;
    }
}

extern "C" __global__ void silu_mul(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                   int rows, int dim, int mode) {
    silu_mul_body<8>(gu, y, rows, dim, mode);
}

extern "C" __global__ void silu_mul_v1(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                      int rows, int dim, int mode) {
    silu_mul_body<1>(gu, y, rows, dim, mode);
}

extern "C" __global__ void silu_mul_v2(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                      int rows, int dim, int mode) {
    silu_mul_body<2>(gu, y, rows, dim, mode);
}

extern "C" __global__ void silu_mul_v4(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                      int rows, int dim, int mode) {
    silu_mul_body<4>(gu, y, rows, dim, mode);
}

// Gate and up are dense [rows,dim] regions; y is disjoint from both inputs.
extern "C" __global__ void silu_mul_split(const __nv_bfloat16* gate,
                                         const __nv_bfloat16* up,
                                         __nv_bfloat16* y, int count,
                                         int mode) {
    if ((unsigned)mode > 2u || count < 0 || (count & 7) != 0 ||
        !gate || !up || !y ||
        ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
          reinterpret_cast<uintptr_t>(y)) &
         15u) != 0u) {
        __trap();
        return;
    }
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= (count >> 3)) return;
    const uint4 gv = reinterpret_cast<const uint4*>(gate)[vec];
    const uint4 uv = reinterpret_cast<const uint4*>(up)[vec];
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* up_p = reinterpret_cast<const __nv_bfloat16*>(&uv);
    uint4 yv;
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(&yv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = __bfloat162float(gp[j]);
        const float u = __bfloat162float(up_p[j]);
        if (mode == 2) {
            yp[j] = __hmul(__float2bfloat16_rn(gelu_tanh(g)), up_p[j]);
        } else if (mode == 1) {
            yp[j] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * u);
        } else {
            const __nv_bfloat16 s = __float2bfloat16_rn(g / (1.0f + expf(-g)));
            yp[j] = __hmul(s, up_p[j]);
        }
    }
    reinterpret_cast<uint4*>(y)[vec] = yv;
}

extern "C" __global__ void silu_mul_split_f32(const float* gate,
                                              const float* up,
                                              float* y, int count,
                                              int mode) {
    if ((unsigned)mode > 2u || count < 0 || !gate || !up || !y) {
        __trap();
        return;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const float g = gate[i];
        const float u = up[i];
        if (mode == 2) {
            y[i] = __fmul_rn(gelu_tanh(g), u);
        } else {
            y[i] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
        }
    }
}

// Clamped SwiGLU over dense [rows, width] gate and up regions (ClampedTwice):
// gate clamps above at the limit, up on both sides; the SiLU rounds to BF16,
// then the product rounds once. Grid (vectors, row_capacity), 256 threads,
// eight elements per thread; rows beyond the sequence meta are skipped.
extern "C" __global__ void silu_mul_split_clamped(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* y,
    const Q38SequenceMeta* meta, unsigned row_base, unsigned row_capacity,
    unsigned width, float limit) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.z != 1 || !width || width % 8 || !row_capacity ||
        gridDim.y != row_capacity || !gate || !up || !y ||
        !(limit > 0.0f) || !isfinite(limit) ||
        (reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
         reinterpret_cast<uintptr_t>(y)) % 16) {__trap(); return;}
    q38_meta_guard(meta);
    const unsigned vectors = width / 8;
    if (gridDim.x != vectors / 256 + (vectors % 256 != 0)) {__trap(); return;}
    const uint64_t row = uint64_t(row_base) + blockIdx.y;
    if (row >= uint64_t(meta->valid_rows)) return;
    const unsigned vector = blockIdx.x * 256 + threadIdx.x;
    if (vector >= vectors) return;
    const __nv_bfloat16* grow = gate + row * width;
    const __nv_bfloat16* urow = up + row * width;
    const uint4 a = reinterpret_cast<const uint4*>(grow)[vector];
    const uint4 b = reinterpret_cast<const uint4*>(urow)[vector];
    const __nv_bfloat16* av = reinterpret_cast<const __nv_bfloat16*>(&a);
    const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&b);
    uint4 result;
    __nv_bfloat16* rv = reinterpret_cast<__nv_bfloat16*>(&result);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = fminf(__bfloat162float(av[i]), limit);
        const float u = fminf(fmaxf(__bfloat162float(bv[i]), -limit), limit);
        const float s =
            __bfloat162float(__float2bfloat16_rn(silu(g)));
        rv[i] = __float2bfloat16_rn(s * u);
    }
    reinterpret_cast<uint4*>(y + row * width)[vector] = result;
}

// x = bf16(bf16(tanh(bf16(x / cap))) * cap), in place.
extern "C" __global__ void softcap(__nv_bfloat16* x, long long count, float cap) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float z = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[i]) / cap));
    const float t = __bfloat162float(__float2bfloat16_rn(tanhf(z)));
    x[i] = __float2bfloat16_rn(t * cap);
}

// Canvas head form: y = cap * tanh(x / cap) in FP32 from BF16 logits.
extern "C" __global__ void softcap_cast_f32(const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y, long long count, float cap) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = __bfloat162float(x[i]);
    y[i] = cap * tanhf(v / cap);
}

// y = bf16(bf16(a + b) * scale); two ordered BF16 roundings, elementwise.
extern "C" __global__ void residual_scale(const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, float scale, __nv_bfloat16* __restrict__ y,
    long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const __nv_bfloat16 sum =
        __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    y[i] = __float2bfloat16_rn(__bfloat162float(sum) * scale);
}


// Gated FF in F32: pairs [rows, 2*dim] split half/half,
// y = first * silu(second).
extern "C" __global__ void silu_mul_f32(const float* __restrict__ gu,
    float* __restrict__ y, long long rows, int dim) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * (long long)dim) return;
    const long long row = i / dim;
    const int d = (int)(i - row * dim);
    const float value = gu[row * 2 * dim + d];
    const float gate = gu[row * 2 * dim + dim + d];
    y[i] = value * (gate / (1.0f + expf(-gate)));
}

// In-place silu in F32.
extern "C" __global__ void silu_f32(float* __restrict__ x, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = x[i];
    x[i] = v / (1.0f + expf(-v));
}

extern "C" __global__ void silu_bf16(__nv_bfloat16* __restrict__ x, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
}

// Mode-3 product without the store check: fp16(silu(upper)) * lower.
__device__ __forceinline__ float ff_f16_roundtrip(float v) {
    unsigned short u;
    asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(v));
    float f;
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(u));
    return f;
}

__device__ __forceinline__ float ff_mode3_product(float lower, float upper) {
    const float silu = upper / (1.0f + expf(-upper));
    return ff_f16_roundtrip(silu) * lower;
}

// One atomicMax per block of the uint bits of fabsf of the mode-3 product.
// A NaN's bits win that max. The scaled store then faults.
// Does not store and does not set ff_fp16_store_fault.
extern "C" __global__ void silu_mul_maxabs(const __nv_bfloat16* gu, float* max_abs,
                                          int rows, int dim) {
    if (rows <= 0 || dim <= 0 || (dim & 7) != 0 ||
        (long long)rows * dim > 2147483647LL || !gu || !max_abs ||
        (reinterpret_cast<uintptr_t>(gu) & 15u) != 0u ||
        (blockDim.x & 31u) != 0u || blockDim.x > 1024u) {
        __trap();
        return;
    }
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_dim = dim >> 3;
    const int nvec = rows * vec_dim;
    unsigned bits = 0;
    if (vec < nvec) {
        const int row = vec / vec_dim;
        const int vd = vec % vec_dim;
        const uint4 gv = reinterpret_cast<const uint4*>(gu)[row * 2 * vec_dim + vd];
        const uint4 uv = reinterpret_cast<const uint4*>(gu)[row * 2 * vec_dim + vec_dim + vd];
        const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
        const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned b = __float_as_uint(fabsf(
                ff_mode3_product(__bfloat162float(gp[j]), __bfloat162float(up[j]))));
            if (b > bits) bits = b;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned other = __shfl_xor_sync(FF_WARP_MASK, bits, o);
        if (other > bits) bits = other;
    }
    __shared__ unsigned warp_bits[32];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    if (lane == 0) warp_bits[warp] = bits;
    __syncthreads();
    if (warp == 0) {
        const unsigned nwarps = blockDim.x >> 5;
        unsigned block = lane < nwarps ? warp_bits[lane] : 0u;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned other = __shfl_xor_sync(FF_WARP_MASK, block, o);
            if (other > block) block = other;
        }
        if (lane == 0) atomicMax(reinterpret_cast<unsigned int*>(max_abs), block);
    }
}

// alpha = 2^k. k is the smallest integer with max_abs / 2^k <= 32768, by halving, capped at 127.
extern "C" __global__ void silu_pow2_alpha(const float* max_abs, float* alpha) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || !max_abs || !alpha) return;
    float m = *max_abs;
    int k = 0;
    while (m > 32768.0f && k < 127) {
        m *= 0.5f;
        ++k;
    }
    *alpha = __uint_as_float(static_cast<unsigned>(127 + k) << 23);
}

// Stores product / 2^k. The silu round and the scaled store use the FP16 check.
extern "C" __global__ void silu_mul_scaled(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                          const float* alpha, int rows, int dim) {
    if (rows <= 0 || dim <= 0 || (dim & 7) != 0 ||
        (long long)rows * dim > 2147483647LL || !gu || !y || !alpha ||
        ((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(y)) & 15u) != 0u) {
        __trap();
        return;
    }
    const float scale = *alpha;
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_dim = dim >> 3;
    if (vec >= rows * vec_dim) return;
    const int row = vec / vec_dim;
    const int vd = vec % vec_dim;
    const uint4 gv = reinterpret_cast<const uint4*>(gu)[row * 2 * vec_dim + vd];
    const uint4 uv = reinterpret_cast<const uint4*>(gu)[row * 2 * vec_dim + vec_dim + vd];
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
    uint4 yv;
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(&yv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float u = __bfloat162float(up[j]);
        const float g = __bfloat162float(gp[j]);
        const __nv_bfloat16 silu = __float2bfloat16(u / (1.0f + expf(-u)));
        const float prod = __bfloat162float(silu) * g;
        yp[j] = __float2bfloat16(prod / scale);
    }
    reinterpret_cast<uint4*>(y)[vec] = yv;
}
#else /* ff-sm80 */
#include "../arch/gpu_compat.cuh"
#include "../quant/q38_contract.cuh"

// mode: 0 = SiLU, product rounded twice; 1 = SiLU, rounded once; 2 = GELU (tanh form), product rounded twice;
// 3 = SiLU of the upper half times the lower half, product rounded twice.
__device__ __forceinline__ float gelu_tanh(float x) {
    const float cube = x * x * x;
    const float inner = 0.7978845608028654f * (x + 0.044715f * cube);
    return 0.5f * x * (1.0f + tanhf(inner));
}

template <int EPT> struct SiluVec;
template <> struct SiluVec<1> { using T = __nv_bfloat16; static constexpr uintptr_t ALIGN = 1u; static constexpr int SHIFT = 0; };
template <> struct SiluVec<2> { using T = uint32_t;      static constexpr uintptr_t ALIGN = 3u; static constexpr int SHIFT = 1; };
template <> struct SiluVec<4> { using T = uint2;         static constexpr uintptr_t ALIGN = 7u; static constexpr int SHIFT = 2; };
template <> struct SiluVec<8> { using T = uint4;         static constexpr uintptr_t ALIGN = 15u; static constexpr int SHIFT = 3; };

__device__ __forceinline__ __nv_bfloat16 silu_mul_elem(
    const __nv_bfloat16 g_bf, const __nv_bfloat16 u_bf, const int mode) {
    const float g = __bfloat162float(g_bf);
    const float u = __bfloat162float(u_bf);
    if (mode == 3) {
        return __hmul(__float2bfloat16(u / (1.0f + expf(-u))), g_bf);
    } else if (mode == 2) {
        return __hmul(__float2bfloat16(gelu_tanh(g)), u_bf);
    } else if (mode == 1) {
        return __float2bfloat16(g / (1.0f + expf(-g)) * u);
    } else {
        const __nv_bfloat16 s = __float2bfloat16(g / (1.0f + expf(-g)));
        return __hmul(s, u_bf);
    }
}

template <int EPT>
__device__ __forceinline__ void silu_mul_body(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                              int rows, int dim, int mode) {
    using V = typename SiluVec<EPT>::T;
    constexpr uintptr_t ALIGN = SiluVec<EPT>::ALIGN;
    constexpr int SHIFT = SiluVec<EPT>::SHIFT;
    if ((unsigned)mode > 3u || rows <= 0 || dim <= 0 || (dim & (EPT - 1)) != 0 ||
        (long long)rows * dim > 2147483647LL || !gu || !y ||
        ((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(y)) &
         ALIGN) != 0u) {
        __trap();
        return;
    }
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_dim = dim >> SHIFT;
    if (vec >= rows * vec_dim) return;
    const int row = (rows == 1) ? 0 : (vec / vec_dim);
    const int vd = (rows == 1) ? vec : (vec - row * vec_dim);
    if constexpr (EPT == 1) {
        y[vec] = silu_mul_elem(gu[row * 2 * vec_dim + vd],
                               gu[row * 2 * vec_dim + vec_dim + vd], mode);
    } else {
        const V gv = reinterpret_cast<const V*>(gu)[row * 2 * vec_dim + vd];
        const V uv = reinterpret_cast<const V*>(gu)[row * 2 * vec_dim + vec_dim + vd];
        const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
        const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
        V yv;
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(&yv);
        #pragma unroll
        for (int j = 0; j < EPT; ++j) {
            yp[j] = silu_mul_elem(gp[j], up[j], mode);
        }
        reinterpret_cast<V*>(y)[vec] = yv;
    }
}

extern "C" __global__ void silu_mul(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                   int rows, int dim, int mode) {
    silu_mul_body<8>(gu, y, rows, dim, mode);
}

extern "C" __global__ void silu_mul_v1(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                      int rows, int dim, int mode) {
    silu_mul_body<1>(gu, y, rows, dim, mode);
}

extern "C" __global__ void silu_mul_v2(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                      int rows, int dim, int mode) {
    silu_mul_body<2>(gu, y, rows, dim, mode);
}

extern "C" __global__ void silu_mul_v4(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                      int rows, int dim, int mode) {
    silu_mul_body<4>(gu, y, rows, dim, mode);
}

// Gate and up are dense [rows,dim] regions; y is disjoint from both inputs.
extern "C" __global__ void silu_mul_split(const __nv_bfloat16* gate,
                                         const __nv_bfloat16* up,
                                         __nv_bfloat16* y, int count,
                                         int mode) {
    if ((unsigned)mode > 2u || count < 0 || (count & 7) != 0 ||
        !gate || !up || !y ||
        ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
          reinterpret_cast<uintptr_t>(y)) &
         15u) != 0u) {
        __trap();
        return;
    }
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= (count >> 3)) return;
    const uint4 gv = reinterpret_cast<const uint4*>(gate)[vec];
    const uint4 uv = reinterpret_cast<const uint4*>(up)[vec];
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* up_p = reinterpret_cast<const __nv_bfloat16*>(&uv);
    uint4 yv;
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(&yv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = __bfloat162float(gp[j]);
        const float u = __bfloat162float(up_p[j]);
        if (mode == 2) {
            yp[j] = __hmul(__float2bfloat16_rn(gelu_tanh(g)), up_p[j]);
        } else if (mode == 1) {
            yp[j] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * u);
        } else {
            const __nv_bfloat16 s = __float2bfloat16_rn(g / (1.0f + expf(-g)));
            yp[j] = __hmul(s, up_p[j]);
        }
    }
    reinterpret_cast<uint4*>(y)[vec] = yv;
}

extern "C" __global__ void silu_mul_split_f32(const float* gate,
                                              const float* up,
                                              float* y, int count,
                                              int mode) {
    if ((unsigned)mode > 2u || count < 0 || !gate || !up || !y) {
        __trap();
        return;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const float g = gate[i];
        const float u = up[i];
        if (mode == 2) {
            y[i] = __fmul_rn(gelu_tanh(g), u);
        } else {
            y[i] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
        }
    }
}

// Clamped SwiGLU over dense [rows, width] gate and up regions (ClampedTwice):
// gate clamps above at the limit, up on both sides; the SiLU rounds to BF16,
// then the product rounds once. Grid (vectors, row_capacity), 256 threads,
// eight elements per thread; rows beyond the sequence meta are skipped.
extern "C" __global__ void silu_mul_split_clamped(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* y,
    const Q38SequenceMeta* meta, unsigned row_base, unsigned row_capacity,
    unsigned width, float limit) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.z != 1 || !width || width % 8 || !row_capacity ||
        gridDim.y != row_capacity || !gate || !up || !y ||
        !(limit > 0.0f) || !isfinite(limit) ||
        (reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
         reinterpret_cast<uintptr_t>(y)) % 16) {__trap(); return;}
    q38_meta_guard(meta);
    const unsigned vectors = width / 8;
    if (gridDim.x != vectors / 256 + (vectors % 256 != 0)) {__trap(); return;}
    const uint64_t row = uint64_t(row_base) + blockIdx.y;
    if (row >= uint64_t(meta->valid_rows)) return;
    const unsigned vector = blockIdx.x * 256 + threadIdx.x;
    if (vector >= vectors) return;
    const __nv_bfloat16* grow = gate + row * width;
    const __nv_bfloat16* urow = up + row * width;
    const uint4 a = reinterpret_cast<const uint4*>(grow)[vector];
    const uint4 b = reinterpret_cast<const uint4*>(urow)[vector];
    const __nv_bfloat16* av = reinterpret_cast<const __nv_bfloat16*>(&a);
    const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&b);
    uint4 result;
    __nv_bfloat16* rv = reinterpret_cast<__nv_bfloat16*>(&result);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = fminf(__bfloat162float(av[i]), limit);
        const float u = fminf(fmaxf(__bfloat162float(bv[i]), -limit), limit);
        const float s =
            __bfloat162float(__float2bfloat16_rn(silu(g)));
        rv[i] = __float2bfloat16_rn(s * u);
    }
    reinterpret_cast<uint4*>(y + row * width)[vector] = result;
}

// x = bf16(bf16(tanh(bf16(x / cap))) * cap), in place.
extern "C" __global__ void softcap(__nv_bfloat16* x, long long count, float cap) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float z = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[i]) / cap));
    const float t = __bfloat162float(__float2bfloat16_rn(tanhf(z)));
    x[i] = __float2bfloat16_rn(t * cap);
}

// Canvas head form: y = cap * tanh(x / cap) in FP32 from BF16 logits.
extern "C" __global__ void softcap_cast_f32(const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y, long long count, float cap) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = __bfloat162float(x[i]);
    y[i] = cap * tanhf(v / cap);
}

// y = bf16(bf16(a + b) * scale); two ordered BF16 roundings, elementwise.
extern "C" __global__ void residual_scale(const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, float scale, __nv_bfloat16* __restrict__ y,
    long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const __nv_bfloat16 sum =
        __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    y[i] = __float2bfloat16_rn(__bfloat162float(sum) * scale);
}


// Gated FF in F32: pairs [rows, 2*dim] split half/half,
// y = first * silu(second).
extern "C" __global__ void silu_mul_f32(const float* __restrict__ gu,
    float* __restrict__ y, long long rows, int dim) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * (long long)dim) return;
    const long long row = i / dim;
    const int d = (int)(i - row * dim);
    const float value = gu[row * 2 * dim + d];
    const float gate = gu[row * 2 * dim + dim + d];
    y[i] = value * (gate / (1.0f + expf(-gate)));
}

// In-place silu in F32.
extern "C" __global__ void silu_f32(float* __restrict__ x, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = x[i];
    x[i] = v / (1.0f + expf(-v));
}

extern "C" __global__ void silu_bf16(__nv_bfloat16* __restrict__ x, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
}

#endif /* ff-sm80 */


// swiglu_clamped_interleaved(gu, y, rows, inter, alpha, limit, linear_offset):
//   gu [rows, 2*inter] with gate at even and linear at odd columns, y [rows, inter].
//   g = min(gate, limit), u = clamp(linear, -limit, limit),
//   y = g * sigmoid(alpha * g) * (u + linear_offset); FP32 compute, every product
//   and sum rounded to FP32, one 16-bit rounding at the output.
extern "C" __global__ void swiglu_clamped_interleaved(
    const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ y,
    long long rows, int inter, float alpha, float limit, float linear_offset) {
    if (rows < 1 || inter < 1 || !(limit > 0.0f) || !isfinite(alpha) ||
        !isfinite(linear_offset)) {__trap(); return;}
    const long long count = rows * (long long)inter;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        const long long row = i / inter;
        const long long col = i - row * inter;
        const __nv_bfloat16* pair = gu + row * 2 * (long long)inter + 2 * col;
        const float g = fminf(__bfloat162float(pair[0]), limit);
        const float u = fminf(fmaxf(__bfloat162float(pair[1]), -limit), limit);
        const float sig = 1.0f / (1.0f + expf(-__fmul_rn(alpha, g)));
        const float glu = __fmul_rn(g, sig);
        y[i] = __float2bfloat16_rn(__fmul_rn(glu, __fadd_rn(u, linear_offset)));
    }
}

// sigmoid_gate_heads(x, gate, rows, heads, head_dim): x [rows, heads, head_dim] and
// gate [rows, heads] in 16-bit storage; s = 16-bit round of sigmoid(gate),
// x = 16-bit round of x * s.
extern "C" __global__ void sigmoid_gate_heads(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate,
    long long rows, int heads, int head_dim) {
    if (rows < 1 || heads < 1 || head_dim < 1) {__trap(); return;}
    const long long count = rows * (long long)heads * head_dim;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        const float g = __bfloat162float(gate[i / head_dim]);
        const float s = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-g))));
        x[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(x[i]), s));
    }
}

// add_bias_f32_head_to_bf16(x, bias, head, y, rows, n, head_n): y[r, c] = 16-bit round of
//   head[r, c] for c < head_n, else of x[r, c] + bias[c] in FP32; x [rows, n] FP32,
//   bias [n] FP32, head [rows, head_n] FP32, y [rows, n] 16-bit.
extern "C" __global__ void add_bias_f32_head_to_bf16(
    const float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ head,
    __nv_bfloat16* __restrict__ y, long long rows, int n, int head_n) {
    if (rows < 1 || n < 1 || head_n < 0 || head_n > n) {__trap(); return;}
    const long long count = rows * n;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        const long long r = i / n;
        const int c = (int)(i - r * n);
        y[i] = __float2bfloat16_rn(c < head_n ? head[r * head_n + c] : x[i] + bias[c]);
    }
}

// residual_add_f32_bf16(r, y, count, round): r = r + y in FP32 with y 16-bit; round = 1 stores the
// 16-bit rounding of the sum (held in FP32).
extern "C" __global__ void residual_add_f32_bf16(
    float* __restrict__ r, const __nv_bfloat16* __restrict__ y, long long count, int round) {
    if (count < 1 || (unsigned)round > 1u) {__trap(); return;}
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        const float sum = r[i] + __bfloat162float(y[i]);
        r[i] = round ? __bfloat162float(__float2bfloat16_rn(sum)) : sum;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#undef __bfloat162float
#undef __bfloat1622float2
#undef __float2bfloat16
#undef __float2bfloat16_rn
#undef __floats2bfloat162_rn
#undef __hadd
#undef __hadd2
#undef __hsub
#undef __hmul
#endif

// Unconditional BF16 SwiGLU/GeGLU on every architecture including sm75.
extern "C" __global__ void silu_mul_bf16(const __nv_bfloat16* gu, __nv_bfloat16* y,
                                         int rows, int dim, int mode) {
    if ((unsigned)mode > 3u || rows <= 0 || dim <= 0 || (dim & 7) != 0 ||
        (long long)rows * dim > 2147483647LL || !gu || !y ||
        ((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(y)) &
         15u) != 0u) {
        __trap();
        return;
    }
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_dim = dim >> 3;
    if (vec >= rows * vec_dim) return;
    const int row = vec / vec_dim;
    const int vd = vec % vec_dim;
    const uint4 gv =
        reinterpret_cast<const uint4*>(gu)[row * 2 * vec_dim + vd];
    const uint4 uv =
        reinterpret_cast<const uint4*>(gu)[row * 2 * vec_dim + vec_dim + vd];
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
    uint4 yv;
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(&yv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = __bfloat162float(gp[j]);
        const float u = __bfloat162float(up[j]);
        if (mode == 3) {
            const float s = __bfloat162float(__float2bfloat16_rn(u / (1.0f + expf(-u))));
            yp[j] = __float2bfloat16_rn(s * g);
        } else if (mode == 2) {
            const float s = __bfloat162float(__float2bfloat16_rn(gelu_tanh(g)));
            yp[j] = __float2bfloat16_rn(s * u);
        } else if (mode == 1) {
            yp[j] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * u);
        } else {
            const float s = __bfloat162float(__float2bfloat16_rn(g / (1.0f + expf(-g))));
            yp[j] = __float2bfloat16_rn(s * u);
        }
    }
    reinterpret_cast<uint4*>(y)[vec] = yv;
}
