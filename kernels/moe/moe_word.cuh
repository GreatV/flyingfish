#pragma once
#include "../common/gpu_compat.cuh"

template<bool Half>
struct MoeWord {
    using Word = __nv_bfloat16;
    static constexpr bool physical_fp16 = false;
    __device__ static __forceinline__ float read(Word value) { return __bfloat162float(value); }
    __device__ static __forceinline__ Word store(float value) { return __float2bfloat16_rn(value); }
    __device__ static __forceinline__ float2 pair(__nv_bfloat162 value) { return __bfloat1622float2(value); }
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
template<>
struct MoeWord<true> {
    using Word = __nv_bfloat16;
    static constexpr bool physical_fp16 = true;
    __device__ static __forceinline__ float read(Word value) {
        return __half2float(__ushort_as_half(__bfloat16_as_ushort(value)));
    }
    __device__ static __forceinline__ Word store(float value) {
        if (!(fabsf(value) <= 65504.0f))
            __assert_fail("expert activation exceeds finite FP16 range", __FILE__, __LINE__, __func__);
        return __ushort_as_bfloat16(__half_as_ushort(__float2half_rn(value)));
    }
    __device__ static __forceinline__ float2 pair(__nv_bfloat162 value) {
        return make_float2(read(value.x), read(value.y));
    }
};
#endif
