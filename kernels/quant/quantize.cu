#include "q38/q38_contract.cuh"

__device__ __forceinline__ float2 pack_pair(const __nv_bfloat16* input, int64_t pair) {
    return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(input)[pair]);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ float2 pack_pair(const __half* input, int64_t pair) {
    return __half22float2(reinterpret_cast<const __half2*>(input)[pair]);
}
#endif

template<int Block, typename T>
__device__ __forceinline__ void pack_rows(
    const T* input, uint8_t* output, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int width, int group_rows) {
    q38_meta_guard(sequence);
    const int valid = sequence->key_count / group_rows - sequence->prefix / group_rows;
    if (valid > rows) __trap();
    const int64_t pair = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pairs = int64_t(valid) * (width / 2);
    if ((pair & ~int64_t(31)) >= pairs) return;
    const float2 v = pair < pairs ? pack_pair(input, pair) : make_float2(0.f, 0.f);
    if (!isfinite(v.x) || !isfinite(v.y)) __trap();
    float amax = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int offset = Block / 4; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(FF_WARP_MASK, amax, offset));
    if (pair >= pairs) return;
    const float unrounded = __fdiv_rn(amax, 6.0f);
    uint8_t scale_code;
    float scale;
    if constexpr (Block == 32) {
        const int exponent = act_quant_log2_ceil(fmaxf(unrounded, 0x1p-126f));
        if (exponent > 127) __trap();
        scale_code = uint8_t(exponent + 127);
        scale = act_quant_pow2(exponent);
    } else {
        const uint8_t rounded = e4m3_encode_finite(unrounded);
        scale_code = rounded == 0 ? 1 : rounded;
        scale = e4m3_decode(scale_code);
    }
    output[pair] = e2m1_encode(__fdiv_rn(v.x, scale)) | (e2m1_encode(__fdiv_rn(v.y, scale)) << 4);
    if (pair % (Block / 2) == 0) scales[pair / (Block / 2)] = scale_code;
}

extern "C" __global__ void fp4_pack_e4m3_16(
    const __nv_bfloat16* input, uint8_t* output, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int width, int group_rows) {
    pack_rows<16>(input, output, scales, sequence, rows, width, group_rows);
}

extern "C" __global__ void fp4_pack_e8m0_32(
    const __nv_bfloat16* input, uint8_t* output, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int width, int group_rows) {
    pack_rows<32>(input, output, scales, sequence, rows, width, group_rows);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
extern "C" __global__ void fp4_pack_e4m3_16_f16(
    const __half* input, uint8_t* output, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int width, int group_rows) {
    pack_rows<16>(input, output, scales, sequence, rows, width, group_rows);
}

extern "C" __global__ void fp4_pack_e8m0_32_f16(
    const __half* input, uint8_t* output, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int width, int group_rows) {
    pack_rows<32>(input, output, scales, sequence, rows, width, group_rows);
}
#endif

// Records contain width E4M3 bytes followed by width/32 E8M0 bytes.
__device__ __forceinline__ float lookup_round(float scaled) {
    const float value = bround(scaled);
    if (!isfinite(value)) __trap();
    return value;
}

__device__ __forceinline__ float lookup_value(const uint8_t* records, int64_t index, int width) {
    const int64_t rec = index / width;
    const int column = int(index - rec * width);
    const int64_t base = rec * (width + (width >> 5));
    const uint8_t code = records[base + column];
    uint8_t sc;
#if !defined(__HIP__)
    if ((width & 31) == 0 && (blockDim.x & 31) == 0 && __activemask() == FF_WARP_MASK) {
        sc = (threadIdx.x & 31) == 0 ? records[base + width + (column >> 5)] : 0u;
        sc = uint8_t(__shfl_sync(FF_WARP_MASK, int(sc), 0));
    } else {
        sc = records[base + width + (column >> 5)];
    }
#else
    sc = records[base + width + (column >> 5)];
#endif
    const uint32_t sbits = sc == 0xffu ? 0x7fc00000u
                         : sc == 0u    ? 0x00400000u
                                       : (uint32_t(sc) << 23);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(__HIP__)
    const float val_f = e4m3_decode_pair(uint16_t(code)).x;
#else
    const float val_f = e4m3_decode(code);
#endif
    return lookup_round(__fmul_rn(val_f, __uint_as_float(sbits)));
}

extern "C" __global__ void fp8_lookup_prepare(
    const uint8_t* records, uint8_t* codes, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int lookups, int width) {
    q38_meta_guard(sequence);
    if (sequence->valid_rows > rows) __trap();
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= int64_t(sequence->valid_rows) * lookups * width) return;
    const float value = lookup_value(records, index, width);
    uint8_t code, scale;
    act_quant32(value, &code, &scale);
    codes[index] = code;
    if ((index & 31) == 0) scales[index / 32] = scale;
}

// One warp owns 256 codes and eight scales. Each four-lane group owns 32 values.
extern "C" __global__ void fp8_lookup_prepare_vec8(
    const uint8_t* records, uint8_t* codes, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int lookups, int width) {
    q38_meta_guard(sequence);
    if (sequence->valid_rows > rows || width != 256 || blockDim.x != 32) {
        __trap();
        return;
    }
    const int64_t record = blockIdx.x;
    if (record >= int64_t(sequence->valid_rows) * lookups) return;
    const int lane = threadIdx.x;
    const uint8_t* src = records + record * 264;
    const uint64_t packed = reinterpret_cast<const uint64_t*>(src)[lane];
    const unsigned scale_byte = lane < 8 ? src[256 + lane] : 0;
    const float lookup_scale = e8m0_decode(__shfl_sync(FF_WARP_MASK, scale_byte, lane / 4));
    float values[8];
    float amax = 1e-4f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        values[j] = lookup_round(__fmul_rn(e4m3_decode(uint8_t(packed >> (8 * j))), lookup_scale));
        amax = fmaxf(amax, fabsf(values[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(FF_WARP_MASK, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(FF_WARP_MASK, amax, 1));
    const int exponent = act_quant_log2_ceil(amax * (1.0f / 448.0f));
    if (exponent < -127 || exponent > 127) { __trap(); return; }
    const float scale = act_quant_pow2(exponent);
    uint64_t result = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float value = fminf(448.0f, fmaxf(-448.0f, values[j] / scale));
        result |= uint64_t(e4m3_encode_finite(value)) << (8 * j);
    }
    reinterpret_cast<uint64_t*>(codes)[record * 32 + lane] = result;
    if ((lane & 3) == 0) scales[record * 8 + lane / 4] = uint8_t(exponent + 127);
}

// Acceptance gate exposes the same register decode before activation preparation.
extern "C" __global__ void fp8_lookup_decode(
    const uint8_t* records, __nv_bfloat16* output, const Q38SequenceMeta* sequence,
    int rows, int lookups, int width) {
    q38_meta_guard(sequence);
    if (sequence->valid_rows > rows) __trap();
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < int64_t(sequence->valid_rows) * lookups * width)
        output[index] = __float2bfloat16_rn(lookup_value(records, index, width));
}
