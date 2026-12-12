#ifndef FF_SM75_F16_CUH
#define FF_SM75_F16_CUH

#include "gpu_compat.cuh"
#include <stdint.h>
#include <type_traits>

#if !defined(__HIP__) && ((defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800) || defined(FF_SM75_F16_UNCONDITIONAL))
// 16-bit load widens FP16 via cvt.f32.f16; 16-bit store rounds via cvt.rn.f16.f32 and latches ff_fp16_store_fault on non-finite or |v| > 65504.

template <typename T>
__device__ __forceinline__ unsigned short ff_u16(T v) {
    static_assert(sizeof(T) == 2, "ff_u16");
    unsigned short u;
    __builtin_memcpy(&u, &v, 2);
    return u;
}

template <typename T>
__device__ __forceinline__ T ff_from_u16(unsigned short u) {
    static_assert(sizeof(T) == 2, "ff_from_u16");
    T v;
    __builtin_memcpy(&v, &u, 2);
    return v;
}

template <typename T>
__device__ __forceinline__ float ff_f32_from_f16(T v) {
    return __half2float(ff_from_u16<__half>(ff_u16(v)));
}

__device__ __forceinline__ float2 ff_f32x2(__nv_bfloat162 v) {
    float2 r;
    r.x = ff_f32_from_f16(v.x);
    r.y = ff_f32_from_f16(v.y);
    return r;
}

#ifndef FF_SM75_F16_READ_ONLY
extern "C" {
__device__ unsigned ff_fp16_store_fault;
}

__device__ __forceinline__ bool ff_fp16_in_range(float v) {
    return !(!isfinite(v) || v > 65504.0f || v < -65504.0f);
}

__device__ __forceinline__ void ff_fp16_store_check(float v) {
    if (!ff_fp16_in_range(v)) atomicExch(&ff_fp16_store_fault, 1u);
}

__device__ __forceinline__ void ff_fp16_word_check(uint16_t bits) {
    if ((bits & 0x7c00u) == 0x7c00u) atomicExch(&ff_fp16_store_fault, 1u);
}

template <typename T>
__device__ __forceinline__ T ff_f16_from_f32(float v) {
    ff_fp16_store_check(v);
    unsigned short u;
    asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(v));
    return ff_from_u16<T>(u);
}

__device__ __forceinline__ __nv_bfloat162 ff_f16x2(float a, float b) {
    __nv_bfloat162 r;
    r.x = ff_f16_from_f32<__nv_bfloat16>(a);
    r.y = ff_f16_from_f32<__nv_bfloat16>(b);
    return r;
}

__device__ __forceinline__ uint32_t ff_f16x2_bits(float a, float b) {
    return uint32_t(__half_as_ushort(ff_f16_from_f32<__half>(a))) |
           (uint32_t(__half_as_ushort(ff_f16_from_f32<__half>(b))) << 16);
}

__device__ __forceinline__ __nv_bfloat16 ff_hadd(__nv_bfloat16 a, __nv_bfloat16 b) {
    return ff_f16_from_f32<__nv_bfloat16>(ff_f32_from_f16(a) + ff_f32_from_f16(b));
}

__device__ __forceinline__ __nv_bfloat16 ff_hsub(__nv_bfloat16 a, __nv_bfloat16 b) {
    return ff_f16_from_f32<__nv_bfloat16>(ff_f32_from_f16(a) - ff_f32_from_f16(b));
}

__device__ __forceinline__ __nv_bfloat16 ff_hmul(__nv_bfloat16 a, __nv_bfloat16 b) {
    return ff_f16_from_f32<__nv_bfloat16>(ff_f32_from_f16(a) * ff_f32_from_f16(b));
}

__device__ __forceinline__ __nv_bfloat162 ff_hadd2(__nv_bfloat162 a, __nv_bfloat162 b) {
    const float2 af = ff_f32x2(a);
    const float2 bf = ff_f32x2(b);
    return ff_f16x2(af.x + bf.x, af.y + bf.y);
}
#endif
#endif

__device__ __forceinline__ float ff_stored_to_f32(__nv_bfloat16 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_f32_from_f16(v);
#else
    return __bfloat162float(v);
#endif
}

__device__ __forceinline__ float2 ff_storedx2_to_f32(__nv_bfloat162 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_f32x2(v);
#else
    return __bfloat1622float2(v);
#endif
}

template <bool Bf16AsStored = false>
__device__ __forceinline__ float ff_half_to_f32(__nv_bfloat16 v) {
    if constexpr (Bf16AsStored) return ff_stored_to_f32(v);
    return __bfloat162float(v);
}

template <bool Bf16AsStored = false>
__device__ __forceinline__ float ff_half_to_f32(__half v) {
    return __half2float(v);
}

template <bool Bf16AsStored = false>
__device__ __forceinline__ float ff_half_to_f32(float v) {
    return v;
}

#ifndef FF_SM75_F16_READ_ONLY
__device__ __forceinline__ __nv_bfloat16 ff_f32_to_stored(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_f16_from_f32<__nv_bfloat16>(v);
#else
    return __float2bfloat16_rn(v);
#endif
}

__device__ __forceinline__ __nv_bfloat162 ff_f32x2_to_stored(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_f16x2(a, b);
#else
    return __floats2bfloat162_rn(a, b);
#endif
}

__device__ __forceinline__ uint32_t ff_pack_storedx2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_f16x2_bits(a, b);
#else
    return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
#endif
}

struct FfStoredHalfWord {
    __device__ static __forceinline__ __nv_bfloat16 encode(float value) {
        return ff_f32_to_stored(value);
    }
};

template <typename T, bool Bf16AsStored = false>
__device__ __forceinline__ T ff_f32_to_half(float v) {
    if constexpr (std::is_same_v<T, __half>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        return ff_f16_from_f32<__half>(v);
#else
        return __float2half_rn(v);
#endif
    } else if constexpr (Bf16AsStored && std::is_same_v<T, __nv_bfloat16>) {
        return ff_f32_to_stored(v);
    } else {
        return T(v);
    }
}
#endif
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#ifdef FF_SM75_BF16_ALIAS_OFF
#undef __bfloat162float
#undef __bfloat1622float2
#undef __float2bfloat16
#undef __float2bfloat16_rn
#undef __floats2bfloat162_rn
#undef __hadd
#undef __hadd_rn
#undef __hadd2
#undef __hsub
#undef __hsub_rn
#undef __hmul
#undef __hmul_rn
#undef FF_SM75_BF16_ALIAS
#undef FF_SM75_BF16_ALIAS_OFF
#elif defined(FF_SM75_BF16_ALIAS)
#define __bfloat162float(v) ff_f32_from_f16((v))
#define __bfloat1622float2(v) ff_f32x2((v))
#define __float2bfloat16(v) ff_f16_from_f32<__nv_bfloat16>((v))
#define __float2bfloat16_rn(v) ff_f16_from_f32<__nv_bfloat16>((v))
#define __floats2bfloat162_rn(a, b) ff_f16x2((a), (b))
#define __hadd(a, b) ff_f16_from_f32<__nv_bfloat16>(ff_f32_from_f16(a) + ff_f32_from_f16(b))
#define __hadd_rn(a, b) ff_f16_from_f32<__nv_bfloat16>(ff_f32_from_f16(a) + ff_f32_from_f16(b))
#define __hadd2(a, b) ff_hadd2((a), (b))
#define __hsub(a, b) ff_f16_from_f32<__nv_bfloat16>(ff_f32_from_f16(a) - ff_f32_from_f16(b))
#define __hsub_rn(a, b) ff_f16_from_f32<__nv_bfloat16>(ff_f32_from_f16(a) - ff_f32_from_f16(b))
#define __hmul(a, b) ff_f16_from_f32<__nv_bfloat16>(ff_f32_from_f16(a) * ff_f32_from_f16(b))
#define __hmul_rn(a, b) ff_f16_from_f32<__nv_bfloat16>(ff_f32_from_f16(a) * ff_f32_from_f16(b))
#endif
#endif
