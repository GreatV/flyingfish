#pragma once

#if defined(__HIP__)
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#if !defined(__HIP_PLATFORM_AMD__)
#error "HIP compiler is not targeting AMD"
#endif

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;

#define FF_WARP_MASK 0xffffffffULL
#define __trap() __builtin_trap()
#define FF_TRAP() __builtin_trap()

__device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float value) {
    return __float2bfloat16(value);
}

__device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float low, float high) {
    return __halves2bfloat162(__float2bfloat16(low), __float2bfloat16(high));
}
#else
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define FF_WARP_MASK 0xffffffffu
#define FF_TRAP() asm volatile("trap;")
#endif

// A product rounded once and then a sum, a difference or a minuend rounded once, in the operand order of the
// caller. On CUDA the two intrinsics give that; the macro writes them in place. Under HIP they are device
// functions of the HIP headers, outside the scope of a pragma in the caller, and hipcc contracts them into
// one fused multiply-add.
#if defined(__HIP__)
__device__ __forceinline__ float fadd_mul_rn(float addend, float x, float y) {
#pragma clang fp contract(off)
    return addend + x * y;
}

__device__ __forceinline__ float fmul_fadd_rn(float x, float y, float addend) {
#pragma clang fp contract(off)
    return x * y + addend;
}

__device__ __forceinline__ float fsub_mul_rn(float minuend, float x, float y) {
#pragma clang fp contract(off)
    return minuend - x * y;
}

__device__ __forceinline__ float fmul_fsub_rn(float x, float y, float subtrahend) {
#pragma clang fp contract(off)
    return x * y - subtrahend;
}
#else
#define fadd_mul_rn(addend, x, y) __fadd_rn((addend), __fmul_rn((x), (y)))
#define fmul_fadd_rn(x, y, addend) __fadd_rn(__fmul_rn((x), (y)), (addend))
#define fsub_mul_rn(minuend, x, y) __fsub_rn((minuend), __fmul_rn((x), (y)))
#define fmul_fsub_rn(x, y, subtrahend) __fsub_rn(__fmul_rn((x), (y)), (subtrahend))
#endif
