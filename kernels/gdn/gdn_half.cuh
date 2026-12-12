#pragma once

// Model weight operands contain published BF16 words on every architecture.
__device__ __forceinline__ float gdn_weight(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

// Physical FP16 storage for the CUDA Turing GDN translation units.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#define FF_SM75_BF16_ALIAS
#include "../arch/sm75_f16.cuh"
#define bround(x) ff_f32_from_f16(ff_f16_from_f32<__nv_bfloat16>((x)))
#endif
