#include "q38_contract.cuh"

template<int Block, bool PowerOfTwo>
__device__ __forceinline__ void pack_rows(
    const __nv_bfloat16* input, uint8_t* output, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int width, int group_rows) {
    q38_meta_guard(sequence);
    const int valid = sequence->key_count / group_rows - sequence->prefix / group_rows;
    if (valid > rows) __trap();
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= int64_t(valid) * width) return;
    uint8_t code, scale;
    fp4_act_quant<Block, PowerOfTwo>(__bfloat162float(input[index]), &code, &scale);
    const int adjacent = __shfl_down_sync(FF_WARP_MASK, int(code), 1);
    if ((index & 1) == 0) output[index / 2] = code | (adjacent << 4);
    if (index % Block == 0) scales[index / Block] = scale;
}

extern "C" __global__ void fp4_pack_e4m3_16(
    const __nv_bfloat16* input, uint8_t* output, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int width, int group_rows) {
    pack_rows<16, false>(input, output, scales, sequence, rows, width, group_rows);
}

extern "C" __global__ void fp4_pack_e8m0_32(
    const __nv_bfloat16* input, uint8_t* output, uint8_t* scales,
    const Q38SequenceMeta* sequence, int rows, int width, int group_rows) {
    pack_rows<32, true>(input, output, scales, sequence, rows, width, group_rows);
}

// Records contain width E4M3 bytes followed by width/32 E8M0 bytes.
__device__ __forceinline__ float lookup_round(float scaled) {
    const float value = bround(scaled);
    if (!isfinite(value)) __trap();
    return value;
}

__device__ __forceinline__ float lookup_value(const uint8_t* records, int64_t index, int width) {
    const int64_t base = (index / width) * (width + width / 32);
    const int column = index % width;
    return lookup_round(__fmul_rn(e4m3_decode(records[base + column]),
                                  e8m0_decode(records[base + width + column / 32])));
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
