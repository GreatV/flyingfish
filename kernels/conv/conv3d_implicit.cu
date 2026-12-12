#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#include "../arch/sm75_f16.cuh"
#endif

// Layout 0: p = ((z * side + y) * side + x), element p * C + c.
// Weight [co, ci, 3, 3, 3], tap = kz * 9 + ky * 3 + kx. Out-of-cube taps are 0.
// F16 stage: 6x6x6 x 32 halves (13824 B) plus a 64x32 weight tile (4096 B).
// F32 stage: 6x6x6 x 8 floats (6912 B).
// sm75 F16 is m16n8k8, four k-steps of 8. sm80+ F16 is m16n8k16, two k-steps of 16.
// m16n8k16 A is two m16n8k8 fragments: (a0, a1) then (a2, a3). B splits the same way along K.
// C row is group or group+8. C col is tig*2+(i&1). group = lane >> 2. tig = lane & 3.
constexpr int kHaloHalves = 6 * 6 * 6 * 32;
constexpr int kWeightHalves = 64 * 32;
constexpr int kSmemBytes = (kHaloHalves + kWeightHalves) * 2;
constexpr int kF32Bk = 8;
constexpr int kF32HaloFloats = 6 * 6 * 6 * kF32Bk;
constexpr int kF32SmemBytes = kF32HaloFloats * 4;
static_assert(kHaloHalves == 6912, "halo halves");
static_assert(kWeightHalves == 2048, "weight halves");
static_assert(kSmemBytes == 17920, "conv3d implicit f16 smem");
static_assert(kF32HaloFloats == 1728, "f32 halo floats");
static_assert(kF32SmemBytes == 6912, "conv3d implicit f32 smem");

extern __shared__ unsigned char conv3d_smem[];

static __device__ __forceinline__ bool bad_launch(
    const void* x, const void* weight, const void* y, unsigned side, unsigned ci, unsigned co) {
    if (side < 2 || side > 64 || x == nullptr || weight == nullptr || y == nullptr || ci == 0 ||
        co == 0 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1) {
        return true;
    }
    const unsigned tiles = (side + 3u) >> 2;
    const unsigned long long ntiles = ((unsigned long long)co + 63ull) >> 6;
    const unsigned long long expect_z = (unsigned long long)tiles * ntiles;
    return gridDim.x != tiles || gridDim.y != tiles || (unsigned long long)gridDim.z != expect_z;
}

static __device__ __forceinline__ void tile_ids(unsigned& tile_x, unsigned& tile_y, unsigned& tile_z, unsigned& n0) {
    const unsigned tiles = gridDim.x;
    tile_x = blockIdx.x;
    tile_y = blockIdx.y;
    tile_z = blockIdx.z % tiles;
    n0 = (blockIdx.z / tiles) * 64u;
}

static __device__ __forceinline__ void load_halo(
    unsigned short* halo, const __half* x, unsigned tile_x, unsigned tile_y, unsigned tile_z,
    unsigned side, unsigned ci, unsigned c0) {
    #pragma unroll 1
    for (int e = threadIdx.x; e < kHaloHalves; e += 256) {
        const int kk = e & 31;
        const int spat = e >> 5;
        const int hx = spat % 6;
        const int hy = (spat / 6) % 6;
        const int hz = spat / 36;
        const int ix = (int)tile_x * 4 - 1 + hx;
        const int iy = (int)tile_y * 4 - 1 + hy;
        const int iz = (int)tile_z * 4 - 1 + hz;
        unsigned short bits = 0;
        if (ix >= 0 && iy >= 0 && iz >= 0 && ix < (int)side && iy < (int)side && iz < (int)side &&
            (unsigned long long)c0 + (unsigned)kk < ci) {
            const unsigned long long p =
                ((unsigned long long)iz * side + (unsigned)iy) * side + (unsigned)ix;
            bits = __half_as_ushort(x[p * ci + c0 + (unsigned)kk]);
        }
        halo[((hz * 6 + hy) * 6 + hx) * 32 + kk] = bits;
    }
}

static __device__ __forceinline__ void load_weight(
    unsigned short* wtile, const __half* weight, unsigned n0, unsigned ci, unsigned co, unsigned c0, unsigned tap) {
    #pragma unroll 1
    for (int e = threadIdx.x; e < kWeightHalves; e += 256) {
        const int kk = e & 31;
        const unsigned n = (unsigned)(e >> 5);
        const unsigned o = n0 + n;
        unsigned short bits = 0;
        if (o < co && (unsigned long long)c0 + (unsigned)kk < ci) {
            const unsigned long long idx = ((unsigned long long)o * ci + c0 + (unsigned)kk) * 27ull + tap;
            bits = __half_as_ushort(weight[idx]);
        }
        wtile[n * 32u + (unsigned)kk] = bits;
    }
}

static __device__ __forceinline__ void load_halo_f32(
    float* halo, const float* x, unsigned tile_x, unsigned tile_y, unsigned tile_z, unsigned side,
    unsigned ci, unsigned cbase) {
    #pragma unroll 1
    for (int e = threadIdx.x; e < kF32HaloFloats; e += 256) {
        const int kk = e & 7;
        const int spat = e >> 3;
        const int hx = spat % 6;
        const int hy = (spat / 6) % 6;
        const int hz = spat / 36;
        const int ix = (int)tile_x * 4 - 1 + hx;
        const int iy = (int)tile_y * 4 - 1 + hy;
        const int iz = (int)tile_z * 4 - 1 + hz;
        float v = 0.f;
        if (ix >= 0 && iy >= 0 && iz >= 0 && ix < (int)side && iy < (int)side && iz < (int)side &&
            cbase + (unsigned)kk < ci) {
            const unsigned long long p =
                ((unsigned long long)iz * side + (unsigned)iy) * side + (unsigned)ix;
            v = x[p * ci + cbase + (unsigned)kk];
        }
        halo[e] = v;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Even k. The address is 4-byte aligned. Bits are little-endian (k, k+1).
static __device__ __forceinline__ unsigned lds_u32(const unsigned short* p) {
    unsigned v;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr));
    return v;
}

static __device__ __forceinline__ const unsigned short* halo_pair(
    const unsigned short* halo, int warp_m, int row, int k, int kx, int ky, int kz) {
    const int s = warp_m * 16 + row;
    const int lx = s & 3;
    const int ly = (s >> 2) & 3;
    const int lz = s >> 4;
    const int hx = lx + kx;
    const int hy = ly + ky;
    const int hz = lz + kz;
    return halo + ((hz * 6 + hy) * 6 + hx) * 32 + k;
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int NPass>
static __device__ __forceinline__ void mma_k16(
    float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    const unsigned short* wtile, int warp_n, int group, int tig, int kbase, unsigned n0, unsigned co) {
    if (n0 + (unsigned)NPass * 16u >= co) return;
    const int n_local = NPass * 16 + warp_n * 8 + group;
    const unsigned b0 = lds_u32(wtile + n_local * 32 + kbase + tig * 2);
    const unsigned b1 = lds_u32(wtile + n_local * 32 + kbase + 8 + tig * 2);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_tap_k16(
    float& c00, float& c01, float& c02, float& c03, float& c10, float& c11, float& c12, float& c13,
    float& c20, float& c21, float& c22, float& c23, float& c30, float& c31, float& c32, float& c33,
    const unsigned short* halo, const unsigned short* wtile, int warp_m, int warp_n, int group, int tig,
    int kx, int ky, int kz, unsigned n0, unsigned co) {
    #pragma unroll 1
    for (int kbase = 0; kbase < 32; kbase += 16) {
        const unsigned a0 = lds_u32(halo_pair(halo, warp_m, group, kbase + tig * 2, kx, ky, kz));
        const unsigned a1 = lds_u32(halo_pair(halo, warp_m, group + 8, kbase + tig * 2, kx, ky, kz));
        const unsigned a2 = lds_u32(halo_pair(halo, warp_m, group, kbase + tig * 2 + 8, kx, ky, kz));
        const unsigned a3 =
            lds_u32(halo_pair(halo, warp_m, group + 8, kbase + tig * 2 + 8, kx, ky, kz));
        mma_k16<0>(c00, c01, c02, c03, a0, a1, a2, a3, wtile, warp_n, group, tig, kbase, n0, co);
        mma_k16<1>(c10, c11, c12, c13, a0, a1, a2, a3, wtile, warp_n, group, tig, kbase, n0, co);
        mma_k16<2>(c20, c21, c22, c23, a0, a1, a2, a3, wtile, warp_n, group, tig, kbase, n0, co);
        mma_k16<3>(c30, c31, c32, c33, a0, a1, a2, a3, wtile, warp_n, group, tig, kbase, n0, co);
    }
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
template <int NPass>
static __device__ __forceinline__ void mma_k8(
    float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, const unsigned short* wtile,
    int warp_n, int group, int tig, int kbase, unsigned n0, unsigned co) {
    if (n0 + (unsigned)NPass * 16u >= co) return;
    const int n_local = NPass * 16 + warp_n * 8 + group;
    const unsigned b0 = lds_u32(wtile + n_local * 32 + kbase + tig * 2);
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(b0));
}

static __device__ __forceinline__ void mma_tap_k8(
    float& c00, float& c01, float& c02, float& c03, float& c10, float& c11, float& c12, float& c13,
    float& c20, float& c21, float& c22, float& c23, float& c30, float& c31, float& c32, float& c33,
    const unsigned short* halo, const unsigned short* wtile, int warp_m, int warp_n, int group, int tig,
    int kx, int ky, int kz, unsigned n0, unsigned co) {
    #pragma unroll 1
    for (int kbase = 0; kbase < 32; kbase += 8) {
        const unsigned a0 = lds_u32(halo_pair(halo, warp_m, group, kbase + tig * 2, kx, ky, kz));
        const unsigned a1 = lds_u32(halo_pair(halo, warp_m, group + 8, kbase + tig * 2, kx, ky, kz));
        mma_k8<0>(c00, c01, c02, c03, a0, a1, wtile, warp_n, group, tig, kbase, n0, co);
        mma_k8<1>(c10, c11, c12, c13, a0, a1, wtile, warp_n, group, tig, kbase, n0, co);
        mma_k8<2>(c20, c21, c22, c23, a0, a1, wtile, warp_n, group, tig, kbase, n0, co);
        mma_k8<3>(c30, c31, c32, c33, a0, a1, wtile, warp_n, group, tig, kbase, n0, co);
    }
}
#endif

static __device__ __forceinline__ void store_f16_at(
    __half* y, float v, unsigned side, unsigned co, unsigned tile_x, unsigned tile_y, unsigned tile_z, int s,
    unsigned n) {
    const unsigned lx = (unsigned)s & 3u;
    const unsigned ly = ((unsigned)s >> 2) & 3u;
    const unsigned lz = (unsigned)s >> 4;
    const unsigned gx = tile_x * 4u + lx;
    const unsigned gy = tile_y * 4u + ly;
    const unsigned gz = tile_z * 4u + lz;
    if (gx < side && gy < side && gz < side && n < co) {
        const unsigned long long p = ((unsigned long long)gz * side + gy) * side + gx;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        y[p * co + n] = ff_f16_from_f32<__half>(v);
#else
        y[p * co + n] = __float2half_rn(v);
#endif
    }
}

static __device__ __forceinline__ void store_f32_at(
    float* y, float v, unsigned side, unsigned co, unsigned tile_x, unsigned tile_y, unsigned tile_z, int s,
    unsigned n) {
    const unsigned lx = (unsigned)s & 3u;
    const unsigned ly = ((unsigned)s >> 2) & 3u;
    const unsigned lz = (unsigned)s >> 4;
    const unsigned gx = tile_x * 4u + lx;
    const unsigned gy = tile_y * 4u + ly;
    const unsigned gz = tile_z * 4u + lz;
    if (gx < side && gy < side && gz < side && n < co) {
        const unsigned long long p = ((unsigned long long)gz * side + gy) * side + gx;
        y[p * co + n] = v;
    }
}

template <int NPass>
static __device__ __forceinline__ void store_f16_pass(
    __half* y, float c0, float c1, float c2, float c3, unsigned side, unsigned co, unsigned tile_x,
    unsigned tile_y, unsigned tile_z, unsigned n0, int warp_m, int warp_n, int group, int tig) {
    if (n0 + (unsigned)NPass * 16u >= co) return;
    const unsigned n8 = n0 + (unsigned)NPass * 16u + (unsigned)warp_n * 8u;
    store_f16_at(y, c0, side, co, tile_x, tile_y, tile_z, warp_m * 16 + group, n8 + (unsigned)tig * 2u);
    store_f16_at(
        y, c1, side, co, tile_x, tile_y, tile_z, warp_m * 16 + group, n8 + (unsigned)tig * 2u + 1u);
    store_f16_at(
        y, c2, side, co, tile_x, tile_y, tile_z, warp_m * 16 + group + 8, n8 + (unsigned)tig * 2u);
    store_f16_at(
        y, c3, side, co, tile_x, tile_y, tile_z, warp_m * 16 + group + 8, n8 + (unsigned)tig * 2u + 1u);
}

template <int NPass>
static __device__ __forceinline__ void store_f32_pass(
    float* y, float c0, float c1, float c2, float c3, unsigned side, unsigned co, unsigned tile_x,
    unsigned tile_y, unsigned tile_z, unsigned n0) {
    if (n0 + (unsigned)NPass * 16u >= co) return;
    const int s = threadIdx.x & 63;
    const unsigned nbase = n0 + (unsigned)NPass * 16u + (unsigned)(threadIdx.x >> 6) * 4u;
    store_f32_at(y, c0, side, co, tile_x, tile_y, tile_z, s, nbase);
    store_f32_at(y, c1, side, co, tile_x, tile_y, tile_z, s, nbase + 1u);
    store_f32_at(y, c2, side, co, tile_x, tile_y, tile_z, s, nbase + 2u);
    store_f32_at(y, c3, side, co, tile_x, tile_y, tile_z, s, nbase + 3u);
}

template <int NPass>
static __device__ __forceinline__ void f32_tap(
    float& c0, float& c1, float& c2, float& c3, const float* halo, const float* weight, unsigned tile_x,
    unsigned tile_y, unsigned tile_z, unsigned side, unsigned ci, unsigned co, unsigned n0, unsigned cbase,
    int tap) {
    if (n0 + (unsigned)NPass * 16u >= co) return;
    const int s = threadIdx.x & 63;
    const int lx = s & 3;
    const int ly = (s >> 2) & 3;
    const int lz = s >> 4;
    const int gx = (int)tile_x * 4 + lx;
    const int gy = (int)tile_y * 4 + ly;
    const int gz = (int)tile_z * 4 + lz;
    if (gx >= (int)side || gy >= (int)side || gz >= (int)side) return;
    const unsigned nbase = n0 + (unsigned)NPass * 16u + (unsigned)(threadIdx.x >> 6) * 4u;
    if (nbase >= co) return;
    const int kx = tap % 3;
    const int ky = (tap / 3) % 3;
    const int kz = tap / 9;
    const int base = (((lz + kz) * 6 + (ly + ky)) * 6 + (lx + kx)) * 8;
    #pragma unroll 1
    for (int kk = 0; kk < kF32Bk; ++kk) {
        if (cbase + (unsigned)kk >= ci) break;
        const float a = halo[base + kk];
        const unsigned long long chan = (unsigned long long)cbase + (unsigned)kk;
        const unsigned long long k = (unsigned long long)tap;
        float w0 = 0.f;
        float w1 = 0.f;
        float w2 = 0.f;
        float w3 = 0.f;
        if (nbase < co) w0 = weight[((unsigned long long)nbase * ci + chan) * 27ull + k];
        if (nbase + 1u < co) w1 = weight[((unsigned long long)(nbase + 1u) * ci + chan) * 27ull + k];
        if (nbase + 2u < co) w2 = weight[((unsigned long long)(nbase + 2u) * ci + chan) * 27ull + k];
        if (nbase + 3u < co) w3 = weight[((unsigned long long)(nbase + 3u) * ci + chan) * 27ull + k];
        c0 = fmaf(a, w0, c0);
        c1 = fmaf(a, w1, c1);
        c2 = fmaf(a, w2, c2);
        c3 = fmaf(a, w3, c3);
    }
}

extern "C" __global__ void conv3d_implicit_f16(
    const __half* __restrict__ x, const __half* __restrict__ weight, __half* __restrict__ y, unsigned side,
    unsigned ci, unsigned co) {
    if (bad_launch(x, weight, y, side, ci, co)) {
        __trap();
        return;
    }
    unsigned short* halo = reinterpret_cast<unsigned short*>(conv3d_smem);
    unsigned short* wtile = halo + kHaloHalves;
    unsigned tile_x, tile_y, tile_z, n0;
    tile_ids(tile_x, tile_y, tile_z, n0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;
    // c{n_pass}{elem}: 4 n_pass rows by 4 C fragments. The index is the template parameter.
    float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
    float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
    float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f;
    float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f;
#endif
    #pragma unroll 1
    for (unsigned c0k = 0; c0k < ci; c0k += 32u) {
        load_halo(halo, x, tile_x, tile_y, tile_z, side, ci, c0k);
        __syncthreads();
        #pragma unroll 1
        for (int tap = 0; tap < 27; ++tap) {
            const int kx = tap % 3;
            const int ky = (tap / 3) % 3;
            const int kz = tap / 9;
            load_weight(wtile, weight, n0, ci, co, c0k, (unsigned)tap);
            __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            mma_tap_k16(
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33, halo,
                wtile, warp_m, warp_n, group, tig, kx, ky, kz, n0, co);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
            mma_tap_k8(
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33, halo,
                wtile, warp_m, warp_n, group, tig, kx, ky, kz, n0, co);
#else
            (void)kx;
            (void)ky;
            (void)kz;
#endif
            __syncthreads();
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    store_f16_pass<0>(y, c00, c01, c02, c03, side, co, tile_x, tile_y, tile_z, n0, warp_m, warp_n, group, tig);
    store_f16_pass<1>(y, c10, c11, c12, c13, side, co, tile_x, tile_y, tile_z, n0, warp_m, warp_n, group, tig);
    store_f16_pass<2>(y, c20, c21, c22, c23, side, co, tile_x, tile_y, tile_z, n0, warp_m, warp_n, group, tig);
    store_f16_pass<3>(y, c30, c31, c32, c33, side, co, tile_x, tile_y, tile_z, n0, warp_m, warp_n, group, tig);
#endif
}

extern "C" __global__ void conv3d_implicit_f32(
    const float* __restrict__ x, const float* __restrict__ weight, float* __restrict__ y, unsigned side,
    unsigned ci, unsigned co) {
    if (bad_launch(x, weight, y, side, ci, co)) {
        __trap();
        return;
    }
    float* halo = reinterpret_cast<float*>(conv3d_smem);
    unsigned tile_x, tile_y, tile_z, n0;
    tile_ids(tile_x, tile_y, tile_z, n0);
    float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
    float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
    float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f;
    float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f;
    #pragma unroll 1
    for (unsigned cbase = 0; cbase < ci; cbase += 8u) {
        load_halo_f32(halo, x, tile_x, tile_y, tile_z, side, ci, cbase);
        __syncthreads();
        #pragma unroll 1
        for (int tap = 0; tap < 27; ++tap) {
            f32_tap<0>(
                c00, c01, c02, c03, halo, weight, tile_x, tile_y, tile_z, side, ci, co, n0, cbase, tap);
            f32_tap<1>(
                c10, c11, c12, c13, halo, weight, tile_x, tile_y, tile_z, side, ci, co, n0, cbase, tap);
            f32_tap<2>(
                c20, c21, c22, c23, halo, weight, tile_x, tile_y, tile_z, side, ci, co, n0, cbase, tap);
            f32_tap<3>(
                c30, c31, c32, c33, halo, weight, tile_x, tile_y, tile_z, side, ci, co, n0, cbase, tap);
        }
        __syncthreads();
    }
    store_f32_pass<0>(y, c00, c01, c02, c03, side, co, tile_x, tile_y, tile_z, n0);
    store_f32_pass<1>(y, c10, c11, c12, c13, side, co, tile_x, tile_y, tile_z, n0);
    store_f32_pass<2>(y, c20, c21, c22, c23, side, co, tile_x, tile_y, tile_z, n0);
    store_f32_pass<3>(y, c30, c31, c32, c33, side, co, tile_x, tile_y, tile_z, n0);
}
