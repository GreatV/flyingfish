#include "../common/gpu_compat.cuh"
#include <stdint.h>
#include <math.h>
#include "../quant/q38/q38_contract.cuh"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#include "../common/ff_sm75_f16.cuh"
// Patches, hidden, and delta hold FP16 stored half on sm_75. table and bias stay raw BF16.
__device__ __forceinline__ float vision_io_load_act(__nv_bfloat16 v) {
    return ff_f32_from_f16(v);
}
__device__ __forceinline__ __nv_bfloat16 vision_io_store_act(float v) {
    const __nv_bfloat16 rounded = ff_f16_from_f32<__nv_bfloat16>(v);
    if (!isfinite(v) || v > 65504.0f || v < -65504.0f) { __trap(); }
    return rounded;
}
#endif

__device__ __forceinline__ bool flat_launch() {
    return blockDim.x == 256 && blockDim.y == 1 && blockDim.z == 1 &&
           gridDim.y == 1 && gridDim.z == 1;
}

extern "C" __global__ void q38_vision_cast_patches(
    const float* input, __nv_bfloat16* output, uint64_t count) {
    if (!flat_launch() || !input || !output || !count || count % 1536) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * 256) {
        float x = input[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        __nv_bfloat16 y = vision_io_store_act(x);
        if (!isfinite(x) || !isfinite(vision_io_load_act(y))) { __trap(); return; }
#else
        __nv_bfloat16 y = __float2bfloat16_rn(x);
        if (!isfinite(x) || !isfinite(__bfloat162float(y))) { __trap(); return; }
#endif
        output[i] = y;
    }
}

// FP32 interpolation casts before position addition; optional bias rounds in BF16 first.
extern "C" __global__ void q38_vision_position_add(
    const __nv_bfloat16* table, const int32_t* indices, const float* weights,
    const __nv_bfloat16* patches, const __nv_bfloat16* bias,
    __nv_bfloat16* trace_patches, __nv_bfloat16* hidden, float* interpolated,
    uint32_t rows) {
#if defined(__HIP__)
#pragma clang fp contract(off)
#endif
    if (!flat_launch() || !table || !indices || !weights || !patches ||
        !hidden || !rows || (trace_patches && !bias)) { __trap(); return; }
    uint64_t count = uint64_t(rows) * 1152;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * 256) {
        uint32_t r = i / 1152, d = i % 1152;
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            uint64_t off = uint64_t(k) * rows + r;
            int32_t index = indices[off];
            float w = weights[off];
            if (index < 0 || index >= 2304 || !isfinite(w)) { __trap(); return; }
#if defined(__HIP__)
            const float product = __bfloat162float(table[uint64_t(index) * 1152 + d]) * w;
            sum = sum + product;
#else
            sum = __fadd_rn(sum, __fmul_rn(__bfloat162float(table[uint64_t(index) * 1152 + d]), w));
#endif
        }
        if (!isfinite(sum)) { __trap(); return; }
        if (interpolated) interpolated[i] = sum;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        const __nv_bfloat16 patch = bias
            ? vision_io_store_act(vision_io_load_act(patches[i]) + __bfloat162float(bias[d]))
            : patches[i];
        if (trace_patches) trace_patches[i] = patch;
        const __nv_bfloat16 sum_h = vision_io_store_act(sum);
        hidden[i] = vision_io_store_act(vision_io_load_act(patch) + vision_io_load_act(sum_h));
#else
        const __nv_bfloat16 patch = bias ? __hadd(patches[i], bias[d]) : patches[i];
        if (trace_patches) trace_patches[i] = patch;
        hidden[i] = __hadd(patch, __float2bfloat16_rn(sum));
#endif
    }
}

template <uint32_t WIDTH>
__device__ __forceinline__ void vision_splice(
    const __nv_bfloat16* features, __nv_bfloat16* output,
    uint32_t feature_rows, uint32_t output_rows,
    uint32_t source_first, uint32_t destination_first, uint32_t rows, uint32_t width = WIDTH) {
    if (!flat_launch() || !features || !output || !rows ||
        uint64_t(source_first) + rows > feature_rows ||
        uint64_t(destination_first) + rows > output_rows) { __trap(); return; }
    if (WIDTH) width = WIDTH;
    if (!width) { __trap(); return; }
    uint64_t count = uint64_t(rows) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * 256) {
        output[uint64_t(destination_first) * width + i] =
            features[uint64_t(source_first) * width + i];
    }
}

extern "C" __global__ void q38_vision_splice(
    const __nv_bfloat16* features, __nv_bfloat16* output,
    uint32_t feature_rows, uint32_t output_rows,
    uint32_t source_first, uint32_t destination_first, uint32_t rows) {
    vision_splice<5120>(features, output, feature_rows, output_rows,
                        source_first, destination_first, rows);
}

extern "C" __global__ void vision_splice_2048(
    const __nv_bfloat16* features, __nv_bfloat16* output,
    uint32_t feature_rows, uint32_t output_rows,
    uint32_t source_first, uint32_t destination_first, uint32_t rows) {
    vision_splice<2048>(features, output, feature_rows, output_rows,
                        source_first, destination_first, rows);
}

extern "C" __global__ void vision_splice_rows(
    const __nv_bfloat16* features, __nv_bfloat16* output,
    uint32_t feature_rows, uint32_t output_rows,
    uint32_t source_first, uint32_t destination_first, uint32_t rows, uint32_t width) {
    vision_splice<0>(features, output, feature_rows, output_rows,
                    source_first, destination_first, rows, width);
}

// One image range from the shared PatchPacking; QKV is [rows,3,16,72].
extern "C" __global__ void q38_vision_pack(
    const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    uint32_t rows, uint32_t padded, uint32_t first, uint32_t key_first, uint32_t n) {
    if (!flat_launch() || !qkv || !q || !k || !v || !n ||
        uint64_t(first)+n>rows || uint64_t(key_first)+n>padded) { __trap(); return; }
    const uint4* src = reinterpret_cast<const uint4*>(qkv);
    uint4* queries = reinterpret_cast<uint4*>(q);
    uint4* keys = reinterpret_cast<uint4*>(k);
    uint4* values = reinterpret_cast<uint4*>(v);
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(n) * 144;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t row = i / 144, head = (i % 144) / 9, group = i % 9;
        const uint64_t from = uint64_t(first + row) * 432 + head * 9 + group;
        const uint64_t to = (uint64_t(head) * rows + first + row) * 9 + group;
        queries[to] = src[from];
        keys[to] = src[from + 144];
        values[(uint64_t(head) * padded + key_first + row) * 9 + group] = src[from + 288];
    }
}

extern "C" __global__ void q38_vision_residual(
    __nv_bfloat16* hidden, const __nv_bfloat16* delta, uint64_t count) {
    if (!flat_launch() || !hidden || !delta || !count) { __trap(); return; }
    for (uint64_t i=uint64_t(blockIdx.x)*256+threadIdx.x; i<count;
         i+=uint64_t(gridDim.x)*256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        hidden[i] = vision_io_store_act(vision_io_load_act(hidden[i]) + vision_io_load_act(delta[i]));
#else
        hidden[i] = __hadd(hidden[i], delta[i]);
#endif
    }
}


// Both buffers have stable addresses. Only SequenceMeta advances in decode graphs.
extern "C" __global__ void q38_text_positions(
    const int32_t* table, int32_t* active, const Q38SequenceMeta* meta, uint32_t max_rows) {
    q38_meta_guard(meta);
    if (!flat_launch() || !table || !active || uint32_t(meta->valid_rows)>max_rows) {
        __trap(); return;
    }
    uint64_t count=uint64_t(meta->valid_rows)*3;
    for (uint64_t i=uint64_t(blockIdx.x)*256+threadIdx.x; i<count;
         i+=uint64_t(gridDim.x)*256) active[i]=table[uint64_t(meta->prefix)*3+i];
}
