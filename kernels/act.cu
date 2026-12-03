#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
// sm75 16-bit load is cvt.f32.f16. sm75 16-bit store is cvt.rn.f16.f32.
#include "gpu_compat.cuh"
#include "q38_contract.cuh"
#include "ff_sm75_f16.cuh"
#define __bfloat162float(v) ff_f32_from_f16((v))
#define __bfloat1622float2(v) ff_f32x2((v))
#define __float2bfloat16(v) ff_f16_from_f32<__nv_bfloat16>((v))
#define __float2bfloat16_rn(v) ff_f16_from_f32<__nv_bfloat16>((v))
#define __floats2bfloat162_rn(a, b) ff_f16x2((a), (b))
#define __hadd(a, b) ff_hadd((a), (b))
#define __hadd2(a, b) ff_hadd2((a), (b))
#define __hsub(a, b) ff_hsub((a), (b))
#define __hmul(a, b) ff_hmul((a), (b))

// mode: 0 = SiLU, product rounded twice; 1 = SiLU, rounded once; 2 = GELU (tanh form), product rounded twice;
// 3 = SiLU of the upper half times the lower half, product rounded twice.
__device__ __forceinline__ float gelu_tanh(float x) {
    const float cube = x * x * x;
    const float inner = 0.7978845608028654f * (x + 0.044715f * cube);
    return 0.5f * x * (1.0f + tanhf(inner));
}

extern "C" __global__ void silu_mul(const __nv_bfloat16* gu, __nv_bfloat16* y,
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
            yp[j] = __hmul(__float2bfloat16(u / (1.0f + expf(-u))), gp[j]);
        } else if (mode == 2) {
            yp[j] = __hmul(__float2bfloat16(gelu_tanh(g)), up[j]);
        } else if (mode == 1) {
            yp[j] = __float2bfloat16(g / (1.0f + expf(-g)) * u);
        } else {
            const __nv_bfloat16 s = __float2bfloat16(g / (1.0f + expf(-g)));
            yp[j] = __hmul(s, up[j]);
        }
    }
    reinterpret_cast<uint4*>(y)[vec] = yv;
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
// BM 64, BN 128, BK 32, 256 threads. Two stages of 16384 B, 32768 B.
// G[64,32] + U[64,32] + B[128,32]. Mode 3 once per stage element, then two m16n8k8.
// Video K=8192 N=2048. Image K=4096 N=1024. Smem swizzle is (seg ^ (row & 3)) * 8.
constexpr int VAE_F16_BM = 64;
constexpr int VAE_F16_BN = 128;
constexpr int VAE_F16_BK = 32;
constexpr int VAE_F16_STAGES = 2;
constexpr int VAE_F16_STAGE =
    (VAE_F16_BM * VAE_F16_BK + VAE_F16_BM * VAE_F16_BK + VAE_F16_BN * VAE_F16_BK) * 2;
constexpr int VAE_F16_SMEM = VAE_F16_STAGE * VAE_F16_STAGES;
static_assert(VAE_F16_STAGES == 2, "vae f16 stages");
static_assert(VAE_F16_STAGE == 16384, "vae f16 stage");
static_assert(VAE_F16_SMEM == 32768, "vae f16 smem");

__device__ __forceinline__ unsigned vae_f16_smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void vae_f16_st16(__half* dst, const __half* src, int live) {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (live) {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                     : "l"(src));
    }
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(vae_f16_smem_addr(dst)), "r"(a), "r"(b), "r"(c), "r"(d)
                 : "memory");
}

__device__ __forceinline__ void vae_f16_ldsm_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(vae_f16_smem_addr(p)));
}

__device__ __forceinline__ void vae_f16_ldsm_x2(unsigned (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(vae_f16_smem_addr(p)));
}

__device__ __forceinline__ void vae_f16_mma8(float (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ __half vae_f16_mode3(__half g, __half u) {
    const float v = __half2float(u);
    const float silu = v / (1.0f + expf(-v));
    const float silu_r = __half2float(ff_f16_from_f32<__half>(silu));
    float prod = silu_r * __half2float(g);
    // An out-of-range mode-3 product sets ff_fp16_store_fault and stores 0.
    if (!isfinite(prod) || prod > 65504.0f || prod < -65504.0f) {
        ff_fp16_store_check(prod);
        prod = 0.0f;
    }
    return ff_f16_from_f32<__half>(prod);
}

__device__ __forceinline__ unsigned vae_f16_mode3_pair(unsigned g_bits, unsigned u_bits) {
    const __half y0 = vae_f16_mode3(__ushort_as_half(static_cast<unsigned short>(g_bits)),
                                     __ushort_as_half(static_cast<unsigned short>(u_bits)));
    const __half y1 = vae_f16_mode3(__ushort_as_half(static_cast<unsigned short>(g_bits >> 16)),
                                     __ushort_as_half(static_cast<unsigned short>(u_bits >> 16)));
    return static_cast<unsigned>(__half_as_ushort(y0)) | (static_cast<unsigned>(__half_as_ushort(y1)) << 16);
}

__device__ __forceinline__ __half* vae_f16_stage(unsigned char* smem, int stage) {
    return reinterpret_cast<__half*>(smem + stage * VAE_F16_STAGE);
}

__device__ __forceinline__ int vae_f16_swz(int row, int seg) {
    return (seg ^ (row & 3)) * 8;
}

template <int K>
__device__ __noinline__ void vae_f16_load(unsigned char* smem, const __half* gu, const __half* weight, int rows,
                                          int m0, int n0, int k0, int stage, int tid) {
    __half* base = vae_f16_stage(smem, stage);
    const int row = tid >> 2;
    const int seg = tid & 3;
    const int gr = m0 + row;
    const int gk = k0 + seg * 8;
    const int off = vae_f16_swz(row, seg);
    const int live = gr < rows;
    const __half* gsrc = gu;
    if (live) gsrc = gu + (static_cast<size_t>(gr) * (2 * K) + gk);
    vae_f16_st16(base + row * VAE_F16_BK + off, gsrc, live);
    const __half* usrc = gu;
    if (live) usrc = gu + (static_cast<size_t>(gr) * (2 * K) + K + gk);
    vae_f16_st16(base + 2048 + row * VAE_F16_BK + off, usrc, live);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int linear = tid + i * 256;
        const int brow = linear >> 2;
        const int bseg = linear & 3;
        vae_f16_st16(base + 4096 + brow * VAE_F16_BK + vae_f16_swz(brow, bseg),
                     weight + (static_cast<size_t>(n0 + brow) * K + (k0 + bseg * 8)), 1);
    }
}

__device__ __noinline__ void vae_f16_activate(unsigned char* smem, int stage, int tid) {
    __half* base = vae_f16_stage(smem, stage);
    const int row = tid >> 2;
    const int seg = tid & 3;
    const int off = vae_f16_swz(row, seg);
    __half* g = base + row * VAE_F16_BK + off;
    __half* u = base + 2048 + row * VAE_F16_BK + off;
    unsigned g0, g1, g2, g3, u0, u1, u2, u3;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(g0), "=r"(g1), "=r"(g2), "=r"(g3)
                 : "r"(vae_f16_smem_addr(g)));
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3)
                 : "r"(vae_f16_smem_addr(u)));
    g0 = vae_f16_mode3_pair(g0, u0);
    g1 = vae_f16_mode3_pair(g1, u1);
    g2 = vae_f16_mode3_pair(g2, u2);
    g3 = vae_f16_mode3_pair(g3, u3);
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(vae_f16_smem_addr(g)), "r"(g0), "r"(g1), "r"(g2), "r"(g3)
                 : "memory");
}

__device__ __forceinline__ void vae_f16_math(unsigned char* smem, int stage, int warp, int lane, float (&acc)[8][4]) {
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;
    __half* base = vae_f16_stage(smem, stage);
    __half* g = base;
    __half* b = base + 4096;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        unsigned a[4];
        const int arow = warp_m * 16 + (lane & 15);
        const int aseg = kk * 2 + (lane >> 4);
        vae_f16_ldsm_x4(a, g + arow * VAE_F16_BK + vae_f16_swz(arow, aseg));
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            unsigned frag[2];
            const int brow = warp_n * 64 + n8 * 8 + (lane & 7);
            const int bseg = kk * 2 + ((lane >> 3) & 1);
            vae_f16_ldsm_x2(frag, b + brow * VAE_F16_BK + vae_f16_swz(brow, bseg));
            vae_f16_mma8(acc[n8], a[0], a[1], frag[0]);
            vae_f16_mma8(acc[n8], a[2], a[3], frag[1]);
        }
    }
}

// Load writes the idle stage. Math reads the resident stage.
template <int K, int N>
__device__ __forceinline__ void vae_f16_run(unsigned char* smem, const __half* __restrict__ gu,
                                            const __half* __restrict__ weight, const __half* __restrict__ bias,
                                            __half* __restrict__ y, int rows) {
    constexpr int tiles = K / VAE_F16_BK;
    static_assert((K == 8192 && N == 2048) || (K == 4096 && N == 1024), "vae f16 shape");
    static_assert(tiles == 256 || tiles == 128, "vae f16 tiles");
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.y != N / VAE_F16_BN || gridDim.z != 1 ||
        rows <= 0 || gridDim.x != (static_cast<unsigned>(rows) + VAE_F16_BM - 1u) / VAE_F16_BM || !gu || !weight ||
        !bias || !y ||
        ((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(bias) |
          reinterpret_cast<uintptr_t>(y)) &
         15u) != 0u) {
        __trap();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = static_cast<int>(blockIdx.x) * VAE_F16_BM;
    const int n0 = static_cast<int>(blockIdx.y) * VAE_F16_BN;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }
    vae_f16_load<K>(smem, gu, weight, rows, m0, n0, 0, 0, tid);
    __syncthreads();
    vae_f16_activate(smem, 0, tid);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < tiles - 1; ++kt) {
        vae_f16_load<K>(smem, gu, weight, rows, m0, n0, (kt + 1) * VAE_F16_BK, (kt + 1) % VAE_F16_STAGES, tid);
        vae_f16_math(smem, kt % VAE_F16_STAGES, warp, lane, acc);
        __syncthreads();
        vae_f16_activate(smem, (kt + 1) % VAE_F16_STAGES, tid);
        __syncthreads();
    }
    vae_f16_math(smem, (tiles - 1) % VAE_F16_STAGES, warp, lane, acc);
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;
#pragma unroll
    for (int n8 = 0; n8 < 8; ++n8) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int m = m0 + warp_m * 16 + (lane >> 2) + (d >> 1) * 8;
            const int n = n0 + warp_n * 64 + n8 * 8 + (lane & 3) * 2 + (d & 1);
            if (m < rows) {
                y[static_cast<size_t>(m) * N + n] = ff_f16_from_f32<__half>(acc[n8][d] + __half2float(bias[n]));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) vae_swiglu_down_f16(
    const __half* __restrict__ gu, const __half* __restrict__ weight, const __half* __restrict__ bias,
    __half* __restrict__ y, int rows) {
    extern __shared__ __align__(16) unsigned char vae_f16_smem[];
    vae_f16_run<8192, 2048>(vae_f16_smem, gu, weight, bias, y, rows);
}

extern "C" __global__ void __launch_bounds__(256, 1) vae_swiglu_down_image_f16(
    const __half* __restrict__ gu, const __half* __restrict__ weight, const __half* __restrict__ bias,
    __half* __restrict__ y, int rows) {
    extern __shared__ __align__(16) unsigned char vae_f16_image_smem[];
    vae_f16_run<4096, 1024>(vae_f16_image_smem, gu, weight, bias, y, rows);
}


#else /* ff-sm80 */
#include "gpu_compat.cuh"
#include "q38_contract.cuh"

// mode: 0 = SiLU, product rounded twice; 1 = SiLU, rounded once; 2 = GELU (tanh form), product rounded twice;
// 3 = SiLU of the upper half times the lower half, product rounded twice.
__device__ __forceinline__ float gelu_tanh(float x) {
    const float cube = x * x * x;
    const float inner = 0.7978845608028654f * (x + 0.044715f * cube);
    return 0.5f * x * (1.0f + tanhf(inner));
}

extern "C" __global__ void silu_mul(const __nv_bfloat16* gu, __nv_bfloat16* y,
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
            yp[j] = __hmul(__float2bfloat16(u / (1.0f + expf(-u))), gp[j]);
        } else if (mode == 2) {
            yp[j] = __hmul(__float2bfloat16(gelu_tanh(g)), up[j]);
        } else if (mode == 1) {
            yp[j] = __float2bfloat16(g / (1.0f + expf(-g)) * u);
        } else {
            const __nv_bfloat16 s = __float2bfloat16(g / (1.0f + expf(-g)));
            yp[j] = __hmul(s, up[j]);
        }
    }
    reinterpret_cast<uint4*>(y)[vec] = yv;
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

#if !defined(__HIP__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
// BM 64, BN 128, BK 32, 256 threads, 8 warps. Six stages of 16384 B, 98304 B.
// G[64,32] + U[64,32] + B[128,32]. Mode 3 once per stage element, then m16n8k16.
// Video K=8192 N=2048. Image K=4096 N=1024. Smem swizzle is (seg ^ (row & 3)) * 8.
constexpr int VAE_DOWN_BM = 64;
constexpr int VAE_DOWN_BN = 128;
constexpr int VAE_DOWN_BK = 32;
constexpr int VAE_DOWN_STAGES = 6;
constexpr int VAE_DOWN_STAGE = (VAE_DOWN_BM * VAE_DOWN_BK + VAE_DOWN_BM * VAE_DOWN_BK + VAE_DOWN_BN * VAE_DOWN_BK) * 2;
constexpr int VAE_DOWN_SMEM = VAE_DOWN_STAGE * VAE_DOWN_STAGES;
static_assert(VAE_DOWN_STAGE == 16384, "vae down stage");
static_assert(VAE_DOWN_SMEM == 98304, "vae down smem");

__device__ __forceinline__ unsigned vae_down_smem(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void vae_down_cp16(void* dst, const void* src, int sz) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(vae_down_smem(dst)), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void vae_down_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Pending>
__device__ __forceinline__ void vae_down_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending) : "memory");
}

__device__ __forceinline__ void vae_down_ldsm_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(vae_down_smem(p)));
}

__device__ __forceinline__ void vae_down_ldsm_x2(unsigned (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(vae_down_smem(p)));
}

__device__ __forceinline__ void vae_down_mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ __nv_bfloat16 vae_down_mode3(__nv_bfloat16 g, __nv_bfloat16 u) {
    const float v = __bfloat162float(u);
    return __hmul(__float2bfloat16(v / (1.0f + expf(-v))), g);
}

__device__ __forceinline__ unsigned vae_down_mode3_pair(unsigned g_bits, unsigned u_bits) {
    const __nv_bfloat16 y0 = vae_down_mode3(__ushort_as_bfloat16(static_cast<unsigned short>(g_bits)),
                                            __ushort_as_bfloat16(static_cast<unsigned short>(u_bits)));
    const __nv_bfloat16 y1 = vae_down_mode3(__ushort_as_bfloat16(static_cast<unsigned short>(g_bits >> 16)),
                                            __ushort_as_bfloat16(static_cast<unsigned short>(u_bits >> 16)));
    return static_cast<unsigned>(__bfloat16_as_ushort(y0)) |
           (static_cast<unsigned>(__bfloat16_as_ushort(y1)) << 16);
}

__device__ __forceinline__ __nv_bfloat16* vae_down_stage(unsigned char* smem, int stage) {
    return reinterpret_cast<__nv_bfloat16*>(smem + stage * VAE_DOWN_STAGE);
}

__device__ __forceinline__ int vae_down_swz(int row, int seg) {
    return (seg ^ (row & 3)) * 8;
}

template <int K>
__device__ __forceinline__ void vae_down_load(unsigned char* smem, const __nv_bfloat16* gu,
                                              const __nv_bfloat16* weight, int rows, int m0, int n0, int k0,
                                              int stage, int tid) {
    __nv_bfloat16* base = vae_down_stage(smem, stage);
    const int row = tid >> 2;
    const int seg = tid & 3;
    const int gr = m0 + row;
    const int gk = k0 + seg * 8;
    const int off = vae_down_swz(row, seg);
    const __nv_bfloat16* gsrc = gu;
    int gsz = 0;
    if (gr < rows) {
        gsrc = gu + (static_cast<size_t>(gr) * (2 * K) + gk);
        gsz = 16;
    }
    vae_down_cp16(base + row * VAE_DOWN_BK + off, gsrc, gsz);
    const __nv_bfloat16* usrc = gu;
    int usz = 0;
    if (gr < rows) {
        usrc = gu + (static_cast<size_t>(gr) * (2 * K) + K + gk);
        usz = 16;
    }
    vae_down_cp16(base + 2048 + row * VAE_DOWN_BK + off, usrc, usz);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int linear = tid + i * 256;
        const int brow = linear >> 2;
        const int bseg = linear & 3;
        vae_down_cp16(base + 4096 + brow * VAE_DOWN_BK + vae_down_swz(brow, bseg),
                      weight + (static_cast<size_t>(n0 + brow) * K + (k0 + bseg * 8)), 16);
    }
    vae_down_commit();
}

__device__ __forceinline__ void vae_down_activate(unsigned char* smem, int stage, int tid) {
    __nv_bfloat16* base = vae_down_stage(smem, stage);
    const int row = tid >> 2;
    const int seg = tid & 3;
    const int off = vae_down_swz(row, seg);
    __nv_bfloat16* g = base + row * VAE_DOWN_BK + off;
    __nv_bfloat16* u = base + 2048 + row * VAE_DOWN_BK + off;
    unsigned g0, g1, g2, g3, u0, u1, u2, u3;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(g0), "=r"(g1), "=r"(g2), "=r"(g3)
                 : "r"(vae_down_smem(g)));
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3)
                 : "r"(vae_down_smem(u)));
    g0 = vae_down_mode3_pair(g0, u0);
    g1 = vae_down_mode3_pair(g1, u1);
    g2 = vae_down_mode3_pair(g2, u2);
    g3 = vae_down_mode3_pair(g3, u3);
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(vae_down_smem(g)), "r"(g0), "r"(g1), "r"(g2), "r"(g3) : "memory");
}

__device__ __forceinline__ void vae_down_math(unsigned char* smem, int stage, int warp, int lane, float (&acc)[8][4]) {
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;
    __nv_bfloat16* base = vae_down_stage(smem, stage);
    __nv_bfloat16* g = base;
    __nv_bfloat16* b = base + 4096;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        unsigned a[4];
        const int arow = warp_m * 16 + (lane & 15);
        const int aseg = kk * 2 + (lane >> 4);
        vae_down_ldsm_x4(a, g + arow * VAE_DOWN_BK + vae_down_swz(arow, aseg));
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            unsigned frag[2];
            const int brow = warp_n * 64 + n8 * 8 + (lane & 7);
            const int bseg = kk * 2 + ((lane >> 3) & 1);
            vae_down_ldsm_x2(frag, b + brow * VAE_DOWN_BK + vae_down_swz(brow, bseg));
            vae_down_mma(acc[n8], a, frag);
        }
    }
}

template <int Pending>
__device__ __forceinline__ void vae_down_tail(unsigned char* smem, int kt, int tid, int warp, int lane, float (&acc)[8][4]) {
    vae_down_wait<Pending>();
    __syncthreads();
    vae_down_activate(smem, (kt + 1) % VAE_DOWN_STAGES, tid);
    vae_down_math(smem, kt % VAE_DOWN_STAGES, warp, lane, acc);
    __syncthreads();
}

template <int K, int N>
__device__ __forceinline__ void vae_down_run(unsigned char* smem, const __nv_bfloat16* __restrict__ gu,
                                             const __nv_bfloat16* __restrict__ weight,
                                             const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y,
                                             int rows) {
    constexpr int tiles = K / VAE_DOWN_BK;
    static_assert((K == 8192 && N == 2048) || (K == 4096 && N == 1024), "vae down shape");
    static_assert(K == 8192 ? tiles == 256 && tiles - VAE_DOWN_STAGES == 250
                            : tiles == 128 && tiles - VAE_DOWN_STAGES == 122,
                  "vae down tiles");
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.y != N / VAE_DOWN_BN ||
        gridDim.z != 1 || rows <= 0 ||
        gridDim.x != (static_cast<unsigned>(rows) + VAE_DOWN_BM - 1u) / VAE_DOWN_BM || !gu || !weight || !bias ||
        !y ||
        ((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(bias) |
          reinterpret_cast<uintptr_t>(y)) &
         15u) != 0u) {
        __trap();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = static_cast<int>(blockIdx.x) * VAE_DOWN_BM;
    const int n0 = static_cast<int>(blockIdx.y) * VAE_DOWN_BN;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < VAE_DOWN_STAGES; ++s) {
        vae_down_load<K>(smem, gu, weight, rows, m0, n0, s * VAE_DOWN_BK, s, tid);
    }
    vae_down_wait<VAE_DOWN_STAGES - 1>();
    __syncthreads();
    vae_down_activate(smem, 0, tid);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < tiles - VAE_DOWN_STAGES; ++kt) {
        vae_down_wait<VAE_DOWN_STAGES - 2>();
        __syncthreads();
        vae_down_activate(smem, (kt + 1) % VAE_DOWN_STAGES, tid);
        vae_down_math(smem, kt % VAE_DOWN_STAGES, warp, lane, acc);
        __syncthreads();
        vae_down_load<K>(smem, gu, weight, rows, m0, n0, (kt + VAE_DOWN_STAGES) * VAE_DOWN_BK,
                         kt % VAE_DOWN_STAGES, tid);
    }
    vae_down_tail<4>(smem, tiles - 6, tid, warp, lane, acc);
    vae_down_tail<3>(smem, tiles - 5, tid, warp, lane, acc);
    vae_down_tail<2>(smem, tiles - 4, tid, warp, lane, acc);
    vae_down_tail<1>(smem, tiles - 3, tid, warp, lane, acc);
    vae_down_tail<0>(smem, tiles - 2, tid, warp, lane, acc);
    vae_down_math(smem, (tiles - 1) % VAE_DOWN_STAGES, warp, lane, acc);
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;
#pragma unroll
    for (int n8 = 0; n8 < 8; ++n8) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int m = m0 + warp_m * 16 + (lane >> 2) + (d >> 1) * 8;
            const int n = n0 + warp_n * 64 + n8 * 8 + (lane & 3) * 2 + (d & 1);
            if (m < rows) {
                y[static_cast<size_t>(m) * N + n] = __float2bfloat16(acc[n8][d] + __bfloat162float(bias[n]));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) vae_swiglu_down(
    const __nv_bfloat16* __restrict__ gu, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y, int rows) {
    extern __shared__ __align__(16) unsigned char vae_swiglu_smem[];
    vae_down_run<8192, 2048>(vae_swiglu_smem, gu, weight, bias, y, rows);
}

extern "C" __global__ void __launch_bounds__(256, 1) vae_swiglu_down_image(
    const __nv_bfloat16* __restrict__ gu, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y, int rows) {
    extern __shared__ __align__(16) unsigned char vae_img_smem[];
    vae_down_run<4096, 1024>(vae_img_smem, gu, weight, bias, y, rows);
}
#endif
