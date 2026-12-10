#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
// sm75 16-bit load is cvt.f32.f16. sm75 16-bit store is cvt.rn.f16.f32.
// Row-indexed modulation from a parameter table. Row r of [rows, dim] BF16 activations reads table row
// index[r]; table row p starts at table + p * stride, so one table holds several parameter vectors per row.
//   row_modulate:   y[r][d] = bf16(bf16(x[r][d] * bf16(1 + scale[p][d])) + shift[p][d])
//   row_gated_add:  x[r][d] = bf16(x[r][d] + bf16(gate[p][d] * y[r][d]))
// Grid (rows, ceil(dim / 256)), 256 threads. x, y dense [rows, dim]; y may equal x.
#include "../common/gpu_compat.cuh"
#include "../common/ff_sm75_f16.cuh"
#define __bfloat162float(v) ff_f32_from_f16((v))
#define __bfloat1622float2(v) ff_f32x2((v))
#define __float2bfloat16(v) ff_f16_from_f32<__nv_bfloat16>((v))
#define __float2bfloat16_rn(v) ff_f16_from_f32<__nv_bfloat16>((v))
#define __floats2bfloat162_rn(a, b) ff_f16x2((a), (b))
#define __hadd(a, b) ff_hadd((a), (b))
#define __hadd2(a, b) ff_hadd2((a), (b))
#define __hsub(a, b) ff_hsub((a), (b))
#define __hmul(a, b) ff_hmul((a), (b))

namespace {

__device__ __forceinline__ float mod_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float mod_to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float mod_to_f32(float v) { return v; }

template <typename T>
__device__ __forceinline__ T mod_from_f32(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 mod_from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}
template <>
__device__ __forceinline__ __half mod_from_f32<__half>(float v) {
    return __float2half_rn(v);
}
template <>
__device__ __forceinline__ float mod_from_f32<float>(float v) {
    return v;
}

// NULLABLE: `index` may be null, row r then uses entry r / (rows / entries). The BF16 symbols keep the dense-index form.
template <typename T, bool NULLABLE, typename P = T>
__device__ __forceinline__ void row_modulate_impl(
    const T* x, const P* shift, const P* scale, const unsigned* index,
    T* y, int rows, int dim, unsigned long long stride, unsigned entries) {
    const int row = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || d >= dim) return;
    unsigned p;
    if constexpr (NULLABLE) {
        if (entries == 0 || (!index && (rows % (int)entries) != 0)) __trap();
        p = index ? index[row] : (unsigned)(row / (rows / (int)entries));
    } else {
        p = index[row];
    }
    if (p >= entries) __trap();
    const size_t at = (size_t)row * dim + d;
    const size_t param = (size_t)p * stride + d;
    const T one_plus = mod_from_f32<T>(1.0f + mod_to_f32(scale[param]));
    const T scaled = mod_from_f32<T>(mod_to_f32(x[at]) * mod_to_f32(one_plus));
    T rounded_shift;
    if constexpr (sizeof(P) == sizeof(T)) rounded_shift = shift[param];
    else rounded_shift = mod_from_f32<T>(mod_to_f32(shift[param]));
    y[at] = mod_from_f32<T>(mod_to_f32(scaled) + mod_to_f32(rounded_shift));
}

template <typename T, bool NULLABLE, typename P = T>
__device__ __forceinline__ void row_gated_add_impl(
    T* x, const T* y, const P* gate, const unsigned* index,
    int rows, int dim, unsigned long long stride, unsigned entries) {
    const int row = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || d >= dim) return;
    unsigned p;
    if constexpr (NULLABLE) {
        if (entries == 0 || (!index && (rows % (int)entries) != 0)) __trap();
        p = index ? index[row] : (unsigned)(row / (rows / (int)entries));
    } else {
        p = index[row];
    }
    if (p >= entries) __trap();
    const size_t at = (size_t)row * dim + d;
    T rounded_gate;
    if constexpr (sizeof(P) == sizeof(T)) rounded_gate = gate[(size_t)p * stride + d];
    else rounded_gate = mod_from_f32<T>(mod_to_f32(gate[(size_t)p * stride + d]));
    const T gated = mod_from_f32<T>(mod_to_f32(rounded_gate) * mod_to_f32(y[at]));
    x[at] = mod_from_f32<T>(mod_to_f32(x[at]) + mod_to_f32(gated));
}

}  // namespace

extern "C" __global__ void row_modulate(const __nv_bfloat16* x, const __nv_bfloat16* shift,
                                        const __nv_bfloat16* scale, const unsigned* index,
                                        __nv_bfloat16* y, int rows, int dim,
                                        unsigned long long stride, unsigned entries) {
    row_modulate_impl<__nv_bfloat16, false>(x, shift, scale, index, y, rows, dim, stride, entries);
}

extern "C" __global__ void row_gated_add(__nv_bfloat16* x, const __nv_bfloat16* y,
                                         const __nv_bfloat16* gate, const unsigned* index,
                                         int rows, int dim, unsigned long long stride,
                                         unsigned entries) {
    row_gated_add_impl<__nv_bfloat16, false>(x, y, gate, index, rows, dim, stride, entries);
}

extern "C" __global__ void row_modulate_f16(const __half* x, const __half* shift,
                                            const __half* scale, const unsigned* index,
                                            __half* y, int rows, int dim,
                                            unsigned long long stride, unsigned entries) {
    row_modulate_impl<__half, true>(x, shift, scale, index, y, rows, dim, stride, entries);
}

extern "C" __global__ void row_gated_add_f16(__half* x, const __half* y,
                                             const __half* gate, const unsigned* index,
                                             int rows, int dim, unsigned long long stride,
                                             unsigned entries) {
    row_gated_add_impl<__half, true>(x, y, gate, index, rows, dim, stride, entries);
}

extern "C" __global__ void row_modulate_f32(const float* x, const float* shift,
                                            const float* scale, const unsigned* index,
                                            float* y, int rows, int dim,
                                            unsigned long long stride, unsigned entries) {
    row_modulate_impl<float, true>(x, shift, scale, index, y, rows, dim, stride, entries);
}

extern "C" __global__ void add_row_bf16_f32(
    const __nv_bfloat16* x, const float* row, __nv_bfloat16* y,
    unsigned long long count, unsigned width) {
    if (!x || !row || !y || !width || count % width) { __trap(); return; }
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (unsigned long long)gridDim.x * blockDim.x) {
        y[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(x[i]), row[i % width]));
    }
}

extern "C" __global__ void row_modulate_f16_f32(const __half* x, const float* shift,
    const float* scale, const unsigned* index, __half* y, int rows, int dim,
    unsigned long long stride, unsigned entries) {
    row_modulate_impl<__half, true, float>(x, shift, scale, index, y, rows, dim, stride, entries);
}
extern "C" __global__ void row_gated_add_f16_f32(__half* x, const __half* y,
    const float* gate, const unsigned* index, int rows, int dim,
    unsigned long long stride, unsigned entries) {
    row_gated_add_impl<__half, true, float>(x, y, gate, index, rows, dim, stride, entries);
}
extern "C" __global__ void add_row_f16_f32(const __half* x, const float* row, float* y,
    unsigned long long count, unsigned width) {
    if (!x || !row || !y || !width || count % width) { __trap(); return; }
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (unsigned long long)gridDim.x * blockDim.x)
        y[i] = __fadd_rn(__half2float(x[i]), row[i % width]);
}

// x[r][d] = x[r][d] + gate[p][d] * y[r][d], all in f32. Gate is the BF16 table entry.
extern "C" __global__ void row_gated_add_f32(float* x, const float* y,
                                            const __nv_bfloat16* gate, const unsigned* index,
                                            int rows, int dim, unsigned long long stride,
                                            unsigned entries) {
    const int row = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || d >= dim) return;
    const unsigned p = index[row];
    if (p >= entries) __trap();
    const size_t at = (size_t)row * dim + d;
    const float g = __bfloat162float(gate[(size_t)p * stride + d]);
    x[at] = x[at] + g * y[at];
}
#else /* ff-sm80 */
// Row-indexed modulation from a parameter table. Row r of [rows, dim] BF16 activations reads table row
// index[r]; table row p starts at table + p * stride, so one table holds several parameter vectors per row.
//   row_modulate:   y[r][d] = bf16(bf16(x[r][d] * bf16(1 + scale[p][d])) + shift[p][d])
//   row_gated_add:  x[r][d] = bf16(x[r][d] + bf16(gate[p][d] * y[r][d]))
// Grid (rows, ceil(dim / 256)), 256 threads. x, y dense [rows, dim]; y may equal x.
#include "../common/gpu_compat.cuh"

namespace {

__device__ __forceinline__ float mod_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float mod_to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float mod_to_f32(float v) { return v; }

template <typename T>
__device__ __forceinline__ T mod_from_f32(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 mod_from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}
template <>
__device__ __forceinline__ __half mod_from_f32<__half>(float v) {
    return __float2half_rn(v);
}
template <>
__device__ __forceinline__ float mod_from_f32<float>(float v) {
    return v;
}

// NULLABLE: `index` may be null, row r then uses entry r / (rows / entries). The BF16 symbols keep the dense-index form.
template <typename T, bool NULLABLE, typename P = T>
__device__ __forceinline__ void row_modulate_impl(
    const T* x, const P* shift, const P* scale, const unsigned* index,
    T* y, int rows, int dim, unsigned long long stride, unsigned entries) {
    const int row = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || d >= dim) return;
    unsigned p;
    if constexpr (NULLABLE) {
        if (entries == 0 || (!index && (rows % (int)entries) != 0)) __trap();
        p = index ? index[row] : (unsigned)(row / (rows / (int)entries));
    } else {
        p = index[row];
    }
    if (p >= entries) __trap();
    const size_t at = (size_t)row * dim + d;
    const size_t param = (size_t)p * stride + d;
    const T one_plus = mod_from_f32<T>(1.0f + mod_to_f32(scale[param]));
    const T scaled = mod_from_f32<T>(mod_to_f32(x[at]) * mod_to_f32(one_plus));
    T rounded_shift;
    if constexpr (sizeof(P) == sizeof(T)) rounded_shift = shift[param];
    else rounded_shift = mod_from_f32<T>(mod_to_f32(shift[param]));
    y[at] = mod_from_f32<T>(mod_to_f32(scaled) + mod_to_f32(rounded_shift));
}

template <typename T, bool NULLABLE, typename P = T>
__device__ __forceinline__ void row_gated_add_impl(
    T* x, const T* y, const P* gate, const unsigned* index,
    int rows, int dim, unsigned long long stride, unsigned entries) {
    const int row = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || d >= dim) return;
    unsigned p;
    if constexpr (NULLABLE) {
        if (entries == 0 || (!index && (rows % (int)entries) != 0)) __trap();
        p = index ? index[row] : (unsigned)(row / (rows / (int)entries));
    } else {
        p = index[row];
    }
    if (p >= entries) __trap();
    const size_t at = (size_t)row * dim + d;
    T rounded_gate;
    if constexpr (sizeof(P) == sizeof(T)) rounded_gate = gate[(size_t)p * stride + d];
    else rounded_gate = mod_from_f32<T>(mod_to_f32(gate[(size_t)p * stride + d]));
    const T gated = mod_from_f32<T>(mod_to_f32(rounded_gate) * mod_to_f32(y[at]));
    x[at] = mod_from_f32<T>(mod_to_f32(x[at]) + mod_to_f32(gated));
}

}  // namespace

extern "C" __global__ void row_modulate(const __nv_bfloat16* x, const __nv_bfloat16* shift,
                                        const __nv_bfloat16* scale, const unsigned* index,
                                        __nv_bfloat16* y, int rows, int dim,
                                        unsigned long long stride, unsigned entries) {
    row_modulate_impl<__nv_bfloat16, false>(x, shift, scale, index, y, rows, dim, stride, entries);
}

extern "C" __global__ void row_gated_add(__nv_bfloat16* x, const __nv_bfloat16* y,
                                         const __nv_bfloat16* gate, const unsigned* index,
                                         int rows, int dim, unsigned long long stride,
                                         unsigned entries) {
    row_gated_add_impl<__nv_bfloat16, false>(x, y, gate, index, rows, dim, stride, entries);
}

extern "C" __global__ void row_modulate_f16(const __half* x, const __half* shift,
                                            const __half* scale, const unsigned* index,
                                            __half* y, int rows, int dim,
                                            unsigned long long stride, unsigned entries) {
    row_modulate_impl<__half, true>(x, shift, scale, index, y, rows, dim, stride, entries);
}

extern "C" __global__ void row_gated_add_f16(__half* x, const __half* y,
                                             const __half* gate, const unsigned* index,
                                             int rows, int dim, unsigned long long stride,
                                             unsigned entries) {
    row_gated_add_impl<__half, true>(x, y, gate, index, rows, dim, stride, entries);
}

extern "C" __global__ void row_modulate_f32(const float* x, const float* shift,
                                            const float* scale, const unsigned* index,
                                            float* y, int rows, int dim,
                                            unsigned long long stride, unsigned entries) {
    row_modulate_impl<float, true>(x, shift, scale, index, y, rows, dim, stride, entries);
}

extern "C" __global__ void add_row_bf16_f32(
    const __nv_bfloat16* x, const float* row, __nv_bfloat16* y,
    unsigned long long count, unsigned width) {
    if (!x || !row || !y || !width || count % width) { __trap(); return; }
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (unsigned long long)gridDim.x * blockDim.x) {
        y[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(x[i]), row[i % width]));
    }
}

extern "C" __global__ void row_modulate_f16_f32(const __half* x, const float* shift,
    const float* scale, const unsigned* index, __half* y, int rows, int dim,
    unsigned long long stride, unsigned entries) {
    row_modulate_impl<__half, true, float>(x, shift, scale, index, y, rows, dim, stride, entries);
}
extern "C" __global__ void row_gated_add_f16_f32(__half* x, const __half* y,
    const float* gate, const unsigned* index, int rows, int dim,
    unsigned long long stride, unsigned entries) {
    row_gated_add_impl<__half, true, float>(x, y, gate, index, rows, dim, stride, entries);
}
extern "C" __global__ void add_row_f16_f32(const __half* x, const float* row, float* y,
    unsigned long long count, unsigned width) {
    if (!x || !row || !y || !width || count % width) { __trap(); return; }
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (unsigned long long)gridDim.x * blockDim.x)
        y[i] = __fadd_rn(__half2float(x[i]), row[i % width]);
}
#endif /* ff-sm80 */
