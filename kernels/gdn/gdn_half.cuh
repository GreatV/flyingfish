#pragma once

// Model weight operands contain published BF16 words on every architecture.
__device__ __forceinline__ float gdn_weight(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

// Physical FP16 storage for the CUDA Turing GDN translation units.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#include <cuda_fp16.h>
__device__ __forceinline__ float gdn_half_load(__nv_bfloat16 x) {
    return __half2float(__ushort_as_half(__bfloat16_as_ushort(x)));
}
__device__ __forceinline__ __nv_bfloat16 gdn_half_store(float x) {
    if (!(fabsf(x) <= 65504.0f)) __trap();
    return __ushort_as_bfloat16(__half_as_ushort(__float2half_rn(x)));
}
#define __bfloat162float(x) gdn_half_load(x)
#define __float2bfloat16_rn(x) gdn_half_store(x)
#define bround(x) gdn_half_load(gdn_half_store(x))
#endif
