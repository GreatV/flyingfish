// Row-major E4M3 codes; BF16 block-128 or per-output-channel scales.
// CUDA M1..16 rounds weights in registers; a per-channel weight runs the fused MMA kernels above the
// rows its operator's skinny table holds, up to the plan's last row; larger M materializes BF16 weights.
// HIP projections decode BF16-rounded weights in SIMT registers or WMMA tiles.
// Format: __nv_fp8_e4m3 (CUDA Math API).
#include "../../arch/gpu_compat.cuh"
#if !defined(__HIP__)
#include <cuda_fp8.h>
#endif
#include <stdint.h>
#include "../q38_contract.cuh"
#if !defined(__HIP__)
#define FF_SM75_F16_UNCONDITIONAL
#endif
#include "../../arch/sm75_f16.cuh"

#define QUANT_F32_128_PARAMS const __nv_bfloat16* x, uint8_t* codes, float* scales, int m, int k
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
template<bool PhysicalHalf>
__device__ __forceinline__ void quant_f32_128(QUANT_F32_128_PARAMS) {
#else
extern "C" __global__ void fp8_quant_f32_128(QUANT_F32_128_PARAMS) {
#endif
    if (m <= 0 || k <= 0 || blockDim.x != 128 || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) { __trap(); return; }
    const uint64_t groups = (uint64_t(k) + 127) / 128;
    const uint64_t cell = uint64_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (cell >= uint64_t(m) * groups) return;
    const uint64_t row = cell / groups, first = (cell % groups) * 128;
    const int lane = threadIdx.x & 31;
    float values[4], maximum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t col = first + lane + 32 * i;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        if constexpr (PhysicalHalf) values[i] = col < uint64_t(k) ? ff_f32_from_f16(x[row * k + col]) : 0.0f;
        else
#endif
        values[i] = col < uint64_t(k) ? __bfloat162float(x[row * k + col]) : 0.0f;
        if (!isfinite(values[i])) { __trap(); return; }
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(FF_WARP_MASK, maximum, offset));
    const float scale = __fmul_rn(maximum, 1.0f / 448.0f);
    if (lane == 0) scales[cell] = scale;
    const float divisor = fmaxf(scale, 1.0e-12f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t col = first + lane + 32 * i;
        if (col < uint64_t(k)) {
#if defined(__HIP__)
            codes[row * k + col] = e4m3_encode_finite(
                fminf(448.0f, fmaxf(-448.0f, values[i] / divisor)));
#else
            codes[row * k + col] = __nv_cvt_float_to_fp8(
                fminf(448.0f, fmaxf(-448.0f, values[i] / divisor)), __NV_SATFINITE, __NV_E4M3);
#endif
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
extern "C" __global__ void fp8_quant_f32_128(QUANT_F32_128_PARAMS) {
    quant_f32_128<false>(x, codes, scales, m, k);
}
extern "C" __global__ void fp8_quant_f32_128_fp16(QUANT_F32_128_PARAMS) {
    quant_f32_128<true>(x, codes, scales, m, k);
}
#endif
#undef QUANT_F32_128_PARAMS

template<int BLOCK> struct Fp8ProjectionWord : Fp8BlockBf16Word {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
template<> struct Fp8ProjectionWord<128> : FfStoredHalfWord {};
#endif

#if !defined(__HIP__)
template <int COUNT>
__device__ __forceinline__ uint32_t fp8_block_codes(
        const uint8_t* data, uint64_t row, uint64_t col, int rows, int k) {
    if (row >= uint64_t(rows)) return 0;
    const uint8_t* ptr = data + row * k + col;
    if (col + COUNT <= uint64_t(k) && (reinterpret_cast<uintptr_t>(ptr) & (COUNT - 1)) == 0) {
        if constexpr (COUNT == 4) return *reinterpret_cast<const uint32_t*>(ptr);
        else return *reinterpret_cast<const uint16_t*>(ptr);
    }
    uint32_t packed = 0;
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        if (col + i < uint64_t(k)) packed |= uint32_t(data[row * k + col + i]) << (8 * i);
    return packed;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
__device__ __forceinline__ uint32_t fp8_block_f16(uint32_t packed) {
    const float2 value = e4m3_decode_pair(uint16_t(packed));
    return ff_f16x2_bits(value.x, value.y);
}
#endif

__device__ __forceinline__ uint32_t fp8_block_bf16(uint32_t packed) {
    const float2 value = e4m3_decode_pair(uint16_t(packed));
    return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(value.x))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(value.y))) << 16);
}

template <typename Scale, int BLOCK, typename OutputWord = Fp8ProjectionWord<BLOCK>, bool Tile = false>
__device__ __forceinline__ void fp8_block_mma(
        const uint8_t* w, const Scale* sw, const uint8_t* x, const Scale* sx,
        __nv_bfloat16* y, int m, int n, int k) {
    const uint64_t tiles = (uint64_t(n) + 31) / 32;
    const uint64_t row_base = (blockIdx.x / tiles) * 16;
    const uint64_t col_base = (blockIdx.x % tiles) * 32 + (threadIdx.x / 32) * 8;
    const int lane = threadIdx.x & 31, group = lane >> 2, thread = lane & 3;
    const uint64_t groups = (uint64_t(k) + BLOCK - 1) / BLOCK;
    float result[4] = {};
    for (uint64_t scale_col = 0; scale_col < groups; ++scale_col) {
        float c[4] = {};
        // sm_89 CUDA 13.0 native FP8 MMA exceeds FP64 bounds in 14/1024 outputs at [M,N,K]=[16,64,32].
#if __CUDA_ARCH__ >= 900
        #pragma unroll
        for (int offset = 0; offset < BLOCK; offset += 32) {
            const uint64_t inner = scale_col * BLOCK + offset + 4 * thread;
            const uint32_t a0 = fp8_block_codes<4>(x, row_base + group, inner, m, k);
            const uint32_t a1 = fp8_block_codes<4>(x, row_base + group + 8, inner, m, k);
            const uint32_t a2 = fp8_block_codes<4>(x, row_base + group, inner + 16, m, k);
            const uint32_t a3 = fp8_block_codes<4>(x, row_base + group + 8, inner + 16, m, k);
            const uint32_t b0 = fp8_block_codes<4>(w, col_base + group, inner, n, k);
            const uint32_t b1 = fp8_block_codes<4>(w, col_base + group, inner + 16, n, k);
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        #pragma unroll
        for (int offset = 0; offset < BLOCK; offset += 16) {
            const uint64_t inner = scale_col * BLOCK + offset + 2 * thread;
            const uint32_t a0 = fp8_block_f16(fp8_block_codes<2>(x, row_base + group, inner, m, k));
            const uint32_t a1 = fp8_block_f16(fp8_block_codes<2>(x, row_base + group + 8, inner, m, k));
            const uint32_t b0 = fp8_block_f16(fp8_block_codes<2>(w, col_base + group, inner, n, k));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a0), "r"(a1), "r"(b0));
            const uint32_t a2 = fp8_block_f16(fp8_block_codes<2>(x, row_base + group, inner + 8, m, k));
            const uint32_t a3 = fp8_block_f16(fp8_block_codes<2>(x, row_base + group + 8, inner + 8, m, k));
            const uint32_t b1 = fp8_block_f16(fp8_block_codes<2>(w, col_base + group, inner + 8, n, k));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a2), "r"(a3), "r"(b1));
        }
#else
        #pragma unroll
        for (int offset = 0; offset < BLOCK; offset += 16) {
            const uint64_t inner = scale_col * BLOCK + offset + 2 * thread;
            const uint32_t a0 = fp8_block_bf16(fp8_block_codes<2>(x, row_base + group, inner, m, k));
            const uint32_t a1 = fp8_block_bf16(fp8_block_codes<2>(x, row_base + group + 8, inner, m, k));
            const uint32_t a2 = fp8_block_bf16(fp8_block_codes<2>(x, row_base + group, inner + 8, m, k));
            const uint32_t a3 = fp8_block_bf16(fp8_block_codes<2>(x, row_base + group + 8, inner + 8, m, k));
            const uint32_t b0 = fp8_block_bf16(fp8_block_codes<2>(w, col_base + group, inner, n, k));
            const uint32_t b1 = fp8_block_bf16(fp8_block_codes<2>(w, col_base + group, inner + 8, n, k));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
#endif
#endif
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint64_t row = row_base + group + (i / 2) * 8;
            const uint64_t col = col_base + 2 * thread + (i & 1);
            if (row < uint64_t(m) && col < uint64_t(n)) {
                const float scale = fp8_block_scale(sw[(col / BLOCK) * groups + scale_col]) *
                                    fp8_block_scale(sx[row * groups + scale_col]);
                result[i] = fmaf(c[i], scale, result[i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t row = row_base + group + (i / 2) * 8;
        const uint64_t col = col_base + 2 * thread + (i & 1);
        if (row < uint64_t(m) && col < uint64_t(n))
            y[Tile ? (row % 16) * 32 + col % 32 : row * n + col] = OutputWord::encode(result[i]);
    }
}

#else
template <typename Scale, int BLOCK, typename OutputWord = Fp8ProjectionWord<BLOCK>, bool Tile = false>
__device__ __forceinline__ void fp8_block_mma(
        const uint8_t* w, const Scale* sw, const uint8_t* x, const Scale* sx,
        __nv_bfloat16* y, int m, int n, int k) {
    using Operand = short __attribute__((ext_vector_type(16)));
    using Accumulator = float __attribute__((ext_vector_type(8)));
    const uint64_t tiles = (uint64_t(n) + 31) / 32;
    const uint64_t row_base = (blockIdx.x / tiles) * 16;
    const uint64_t col_base = (blockIdx.x % tiles) * 32 + (threadIdx.x / 32) * 8;
    const int lane = threadIdx.x & 31;
    const uint64_t groups = (uint64_t(k) + BLOCK - 1) / BLOCK;
    Accumulator result = {};
    for (uint64_t group = 0; group < groups; ++group) {
        Accumulator partial = {};
        for (int offset = 0; offset < BLOCK; offset += 16) {
            Operand a, b;
            const uint64_t col = col_base + lane % 16;
            const uint64_t row = row_base + lane % 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint64_t inner = group * BLOCK + offset + i;
                const float weight = col < uint64_t(n) && inner < uint64_t(k)
                    ? e4m3_decode(w[col * k + inner]) : 0.0f;
                const float input = row < uint64_t(m) && inner < uint64_t(k)
                    ? e4m3_decode(x[row * k + inner]) : 0.0f;
                a[i] = __bfloat16_as_ushort(__float2bfloat16_rn(weight));
                b[i] = __bfloat16_as_ushort(__float2bfloat16_rn(input));
            }
            partial = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, partial);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint64_t row = row_base + lane % 16;
            const uint64_t col = col_base + 2 * i + lane / 16;
            if (row < uint64_t(m) && col < uint64_t(n)) {
                const float scale = fp8_block_scale(sw[(col / BLOCK) * groups + group]) *
                                    fp8_block_scale(sx[row * groups + group]);
                result[i] = fmaf(partial[i], scale, result[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t row = row_base + lane % 16;
        const uint64_t col = col_base + 2 * i + lane / 16;
        if (row < uint64_t(m) && col < uint64_t(n))
            y[Tile ? (row % 16) * 32 + col % 32 : row * n + col] = OutputWord::encode(result[i]);
    }
}
#endif

#define FP8_BLOCK_ENTRY(NAME, SCALE, BLOCK, TILED) \
extern "C" __global__ void NAME( \
        const uint8_t* w, const SCALE* sw, const uint8_t* x, const SCALE* sx, \
        __nv_bfloat16* y, int m, int n, int k) { \
    if (m <= 0 || n <= 0 || k <= 0 || blockDim.x != (TILED ? 128 : 256) || \
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) { \
        __trap(); return; \
    } \
    if constexpr (TILED) fp8_block_mma<SCALE, BLOCK>(w, sw, x, sx, y, m, n, k); \
    else fp8_block_decode<SCALE, BLOCK, false, Fp8ProjectionWord<BLOCK>>(w, sw, x, sx, y, m, n, k, blockIdx.x); \
}
FP8_BLOCK_ENTRY(fp8_block_f32_128_decode, float, 128, false)
FP8_BLOCK_ENTRY(fp8_block_f32_128_mma, float, 128, true)
FP8_BLOCK_ENTRY(fp8_block_e8m0_32_decode, uint8_t, 32, false)
FP8_BLOCK_ENTRY(fp8_block_e8m0_32_mma, uint8_t, 32, true)
#undef FP8_BLOCK_ENTRY

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
extern "C" __global__ void fp8_block_e8m0_32_prefill_fp16(
        const uint8_t* w, const uint8_t* sw, const uint8_t* x, const uint8_t* sx,
        __nv_bfloat16* y, int m, int n, int k) {
    if (m < 2 || n <= 0 || k <= 0 || k % 32 || blockDim.x != 128 ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) __trap();
    fp8_block_mma<uint8_t, 32, FfStoredHalfWord>(w, sw, x, sx, y, m, n, k);
}
#endif

extern "C" __global__ void fp8_block_gate_up_quant32(
        const uint8_t* x, const uint8_t* xs, const uint8_t* gate, const uint8_t* gs,
        const uint8_t* up, const uint8_t* us, uint8_t* hidden, uint8_t* hs,
        int m, int n, int k, float limit) {
    if (m < 2 || n < 32 || k < 32 || n % 32 || k % 32 || blockDim.x != 128 ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        !(limit > 0.0f) || !isfinite(limit)) __trap();
    __shared__ __align__(16) unsigned short words[2][16 * 32];
    auto* g = reinterpret_cast<__nv_bfloat16*>(words[0]);
    auto* u = reinterpret_cast<__nv_bfloat16*>(words[1]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    using Word = FfStoredHalfWord;
#else
    using Word = Fp8BlockBf16Word;
#endif
    fp8_block_mma<uint8_t, 32, Word, true>(gate, gs, x, xs, g, m, n, k);
    fp8_block_mma<uint8_t, 32, Word, true>(up, us, x, xs, u, m, n, k);
    __syncthreads();
    const unsigned groups = unsigned(n) / 32;
    const unsigned tile_row = blockIdx.x / groups;
    const unsigned tile_col = blockIdx.x % groups;
    for (unsigned idx = threadIdx.x; idx < 512; idx += 128) {
        const unsigned row = tile_row * 16 + idx / 32;
        if (row >= unsigned(m)) continue;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        float a = ff_f32_from_f16(g[idx]), b = ff_f32_from_f16(u[idx]);
        if (!isfinite(a) || !isfinite(b)) {
            ff_fp16_store_check(a);
            ff_fp16_store_check(b);
            a = 0.0f;
            b = 0.0f;
        }
        a = fminf(a, limit);
        float v = (a / (1.0f + expf(-a))) * fminf(limit, fmaxf(-limit, b));
        v = ff_f32_from_f16(Word::encode(v));
        if (!isfinite(v)) v = 0.0f;
#else
        float a = __bfloat162float(g[idx]), b = __bfloat162float(u[idx]);
        if (!isfinite(a) || !isfinite(b)) __trap();
        a = fminf(a, limit);
        float v = (a / (1.0f + expf(-a))) * fminf(limit, fmaxf(-limit, b));
        v = __bfloat162float(Word::encode(v));
        if (!isfinite(v)) __trap();
#endif
        uint8_t code, scale;
        act_quant32(v, &code, &scale);
        const size_t group = size_t(row) * groups + tile_col;
        hidden[group * 32 + idx % 32] = code;
        if (!(idx % 32)) hs[group] = scale;
    }
}

extern "C" __global__ void fp8_block_e8m0_32_compensated(
        const uint8_t* w, const uint8_t* sw, const uint8_t* x, const uint8_t* sx,
        __nv_bfloat16* y, int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0 || blockDim.x != 256 || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) { __trap(); return; }
    fp8_block_decode<uint8_t, 32, true>(w, sw, x, sx, y, m, n, k, blockIdx.x);
}

template <bool GROUPED>
__device__ __forceinline__ void fp8_block_e8m0_exact(
        const uint8_t* w, const uint8_t* sw, const uint8_t* x, const uint8_t* sx,
        __nv_bfloat16* y, int m, int n, int k, int group_count) {
    if (m <= 0 || n <= 0 || k <= 0 || k % 32 || blockDim.x != 256 ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) {
        __trap(); return;
    }
    const uint64_t tiles = (uint64_t(n) + 7) / 8;
    const uint64_t row = blockIdx.x / tiles;
    const uint64_t col = (blockIdx.x % tiles) * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= uint64_t(m) || col >= uint64_t(n)) return;
    const uint64_t activation_row = GROUPED
        ? row * group_count + col / (n / group_count) : row;
    const int groups = k / 32;
    const double total = scaled_e4m3_dot_exact<false>(
        w + col * k, sw + (col / 32) * groups,
        x + activation_row * k, sx + activation_row * groups, k);
    if (lane == 0) y[row * n + col] = bf16_round_f64(total);
}

extern "C" __global__ void fp8_block_e8m0_32_exact(
        const uint8_t* w, const uint8_t* sw, const uint8_t* x, const uint8_t* sx,
        __nv_bfloat16* y, int m, int n, int k) {
    fp8_block_e8m0_exact<false>(w, sw, x, sx, y, m, n, k, 1);
}

extern "C" __global__ void fp8_block_grouped_e8m0_32_exact(
        const uint8_t* x, const uint8_t* sx, const uint8_t* w, const uint8_t* sw,
        __nv_bfloat16* y, int m, int groups, int rank, int k) {
    if (groups <= 0 || rank <= 0 || rank % 32 || rank > INT32_MAX / groups) {
        __trap(); return;
    }
    fp8_block_e8m0_exact<true>(w, sw, x, sx, y, m, groups * rank, k, groups);
}

// The stored half of an activation row and of a materialized weight: BF16, or F16 below sm80.
// The roundings of the weights, the scales and the activation quantization stay BF16.
template <typename Half> struct Fp8Half;
template <> struct Fp8Half<__nv_bfloat16> {
    static __device__ __forceinline__ float f32(__nv_bfloat16 v) { return __bfloat162float(v); }
    static __device__ __forceinline__ float bits(uint16_t v) {
        return __bfloat162float(__ushort_as_bfloat16(v));
    }
    static __device__ __forceinline__ __nv_bfloat16 store(float v) { return __float2bfloat16_rn(v); }
    static __device__ __forceinline__ __nv_bfloat16 stored(__nv_bfloat16 v) { return v; }
    static __device__ __forceinline__ uint32_t stored_bits(__nv_bfloat16 v) {
        return __bfloat16_as_ushort(v);
    }
    // An entry of a row table: the weight as this half stores it.
    static __device__ __forceinline__ float table_entry(__nv_bfloat16 v) { return __bfloat162float(v); }
};

template <bool PER_CHANNEL>
__device__ __forceinline__ __nv_bfloat16 weight_at(
        const uint8_t* w, const __nv_bfloat16* scales, uint64_t n,
        uint64_t k, uint64_t in, uint64_t scale_stride) {
    const float s = PER_CHANNEL
        #if defined(__HIP__)
        ? __bfloat162float(scales[n])
        #else
        ? __bfloat162float(__ldg(scales + n))
        #endif
        : __bfloat162float(scales[(n/128)*scale_stride + k/128]);
    return __float2bfloat16_rn(e4m3_decode(w[n*in+k]) * s);
}
// launch: block256; grid ceil(N*(K/16)/256) for K%16==0 or ceil(N*K/256), capped to positive grid.
template <bool PER_CHANNEL>
__device__ __forceinline__ void fp8_dequant(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        __nv_bfloat16* __restrict__ out, int n, int k) {
    if (n <= 0 || k <= 0 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !aligned16(w) || !aligned16(scales) || !aligned16(out)) {
        __trap(); return;
    }
    const uint64_t scale_stride = (uint64_t(k) + 127) / 128;
    if ((k & 15) == 0) {
        const uint64_t chunks_per_row = uint64_t(k) >> 4;
        const uint64_t total_chunks = uint64_t(n) * chunks_per_row;
        const bool fit_u32 = total_chunks <= 0xffffffffull;
        const uint32_t chunks_u32 = uint32_t(chunks_per_row);
        const uint4* const w_vec = reinterpret_cast<const uint4*>(w);
        uint4* const out_vec = reinterpret_cast<uint4*>(out);
        for (uint64_t chunk = uint64_t(blockIdx.x) * 256 + threadIdx.x;
             chunk < total_chunks;
             chunk += uint64_t(gridDim.x) * 256) {
            const uint64_t row = fit_u32
                ? uint64_t(uint32_t(chunk) / chunks_u32)
                : (chunk / chunks_per_row);
            const uint64_t col16 = chunk - row * chunks_per_row;
            const uint64_t scale_idx =
                PER_CHANNEL ? row : ((row >> 7) * scale_stride + (col16 >> 3));
            const float s =
                #if defined(__HIP__)
                __bfloat162float(scales[scale_idx]);
                #else
                __bfloat162float(__ldg(scales + scale_idx));
                #endif
            const uint4 raw =
                #if defined(__HIP__)
                w_vec[chunk];
                #else
                __ldg(w_vec + chunk);
                #endif
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t packed[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 lo = e4m3_decode_pair(uint16_t(words[j]));
                const float2 hi = e4m3_decode_pair(uint16_t(words[j] >> 16));
                packed[2 * j] =
                    uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(lo.x * s))) |
                    (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(lo.y * s))) << 16);
                packed[2 * j + 1] =
                    uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hi.x * s))) |
                    (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hi.y * s))) << 16);
            }
            out_vec[chunk * 2] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            out_vec[chunk * 2 + 1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
        }
        return;
    }
    const uint64_t count = uint64_t(n) * uint64_t(k);
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * 256) {
        out[i] = weight_at<PER_CHANNEL>(w, scales, i / uint64_t(k), i % uint64_t(k), k, scale_stride);
    }
}
extern "C" __global__ void fp8_dequant_bf16(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        __nv_bfloat16* __restrict__ out, int n, int k) {
    fp8_dequant<false>(w, scales, out, n, k);
}
extern "C" __global__ void fp8_dequant_bf16_per_channel(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        __nv_bfloat16* __restrict__ out, int n, int k) {
    fp8_dequant<true>(w, scales, out, n, k);
}
#if !defined(__HIP__)
__device__ __forceinline__ float2 gemv_decode_pair(uint16_t packed) {
#if __CUDA_ARCH__ >= 890
    uint32_t halfs;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halfs) : "h"(packed));
    float2 values = make_float2(__half2float(__ushort_as_half(uint16_t(halfs))),
                               __half2float(__ushort_as_half(uint16_t(halfs >> 16))));
    const uint32_t low = packed & 255u, high = packed >> 8;
    if ((low & 127u) == 127u)
        values.x = __uint_as_float(((low & 128u) << 24) | 0x7fc00000u);
    if ((high & 127u) == 127u)
        values.y = __uint_as_float(((high & 128u) << 24) | 0x7fc00000u);
    return values;
#else
    return make_float2(e4m3_decode(uint8_t(packed)), e4m3_decode(uint8_t(packed >> 8)));
#endif
}

// The F16 word of a BF16 weight for a table entry: the quiet NaN 0x7e00 where F16 has no finite value
// for it (a NaN weight, or a magnitude above 65504). Nothing latches here.
__device__ __forceinline__ unsigned short f16_table_word(__nv_bfloat16 v) {
    const float value = __bfloat162float(v);
    const bool finite = (__float_as_uint(value) & 0x7fffffffu) <= 0x477fe000u;
    return finite ? __half_as_ushort(__float2half_rn(value)) : 0x7e00u;
}
template <> struct Fp8Half<__half> {
    static __device__ __forceinline__ float f32(__half v) { return __half2float(v); }
    static __device__ __forceinline__ float bits(uint16_t v) {
        return __half2float(__ushort_as_half(v));
    }
    // A non-finite value or a magnitude above 65504 sets ff_fp16_store_fault.
    static __device__ __forceinline__ __half store(float v) {
        return ff_f16_from_f32<__half>(v);
    }
    static __device__ __forceinline__ __half stored(__nv_bfloat16 v) {
        return store(__bfloat162float(v));
    }
    static __device__ __forceinline__ uint32_t stored_bits(__nv_bfloat16 v) {
        return __half_as_ushort(stored(v));
    }
    // An entry of a row table: its f16_table_word as F32; the build latches nothing, and a weight that
    // reads such an entry makes its output NaN, whose store latches.
    static __device__ __forceinline__ float table_entry(__nv_bfloat16 v) {
        return __half2float(__ushort_as_half(f16_table_word(v)));
    }
};

// launch: block256; grid ceil(N*K/256), capped to a positive device-valid grid.
template <bool PER_CHANNEL>
__device__ __forceinline__ void fp8_dequant_f16_impl(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        __half* __restrict__ out, int n, int k) {
    if (n <= 0 || k <= 0 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !aligned16(w) || !aligned16(scales) || !aligned16(out)) {
        __trap(); return;
    }
    const uint64_t count = uint64_t(n)*uint64_t(k);
    const uint64_t scale_stride = (uint64_t(k)+127)/128;
    for (uint64_t i=uint64_t(blockIdx.x)*256+threadIdx.x;
         i<count; i+=uint64_t(gridDim.x)*256) {
        out[i] = Fp8Half<__half>::stored(weight_at<PER_CHANNEL>(w,scales,i/uint64_t(k),i%uint64_t(k),k,scale_stride));
    }
}
extern "C" __global__ void fp8_dequant_f16(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        __half* __restrict__ out, int n, int k) {
    fp8_dequant_f16_impl<false>(w, scales, out, n, k);
}
extern "C" __global__ void fp8_dequant_f16_per_channel(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        __half* __restrict__ out, int n, int k) {
    fp8_dequant_f16_impl<true>(w, scales, out, n, k);
}

__device__ __forceinline__ void gemv_load_pair(const uint8_t* first,
                                              uint4& a, uint4& b) {
    asm volatile(
        "ld.global.v4.u32 {%0,%1,%2,%3}, [%8];\n\t"
        "ld.global.v4.u32 {%4,%5,%6,%7}, [%9];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(first), "l"(first + 512));
}

template <typename Half>
__device__ __forceinline__ void gemv_accumulate_tiles(
        uint4 first, uint4 next, const Half* x,
        float scale0, float scale1, float& a0, float& a1, float& a2, float& a3) {
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
    const uint4 x2 = __ldg(reinterpret_cast<const uint4*>(x + 512));
    const uint4 x3 = __ldg(reinterpret_cast<const uint4*>(x + 520));
    const uint32_t code0[4] = {first.x, first.y, first.z, first.w};
    const uint32_t code1[4] = {next.x, next.y, next.z, next.w};
    const uint32_t inputs0[8] = {x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w};
    const uint32_t inputs1[8] = {x2.x,x2.y,x2.z,x2.w,x3.x,x3.y,x3.z,x3.w};
    float accum[4] = {a0,a1,a2,a3};
    #pragma unroll
    for (int j=0; j<4; ++j) {
        #pragma unroll
        for (int byte=0; byte<4; ++byte) {
            // pair = (byte of code0[j], same byte of code1[j])
            const uint16_t pair = uint16_t(__byte_perm(code0[j], code1[j], byte | ((byte+4)<<4)));
            const float2 values = gemv_decode_pair(pair);
            const float w0 = Fp8Half<Half>::f32(Fp8Half<Half>::stored(__float2bfloat16_rn(values.x * scale0)));
            const float w1 = Fp8Half<Half>::f32(Fp8Half<Half>::stored(__float2bfloat16_rn(values.y * scale1)));
            const uint32_t in0 = inputs0[2*j+byte/2] >> ((byte&1)*16);
            const uint32_t in1 = inputs1[2*j+byte/2] >> ((byte&1)*16);
            accum[byte] = fmaf(w0, Fp8Half<Half>::bits(uint16_t(in0)), accum[byte]);
            accum[(byte+2)&3] = fmaf(w1, Fp8Half<Half>::bits(uint16_t(in1)), accum[(byte+2)&3]);
        }
    }
    a0=accum[0]; a1=accum[1]; a2=accum[2]; a3=accum[3];
}

// launch: grid ceil(N/4), block 128. K % 1024 == 0 takes the vectorized path.
template <typename Half>
__device__ __forceinline__ void fp8_gemv_block(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        const Half* __restrict__ x, Half* __restrict__ y,
        int n, int k) {
    if (n <= 0 || k <= 0 || blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || uint64_t(gridDim.x) != (uint64_t(n)+3)/4 ||
        !aligned16(w) || !aligned16(scales) || !aligned16(x) || !aligned16(y)) {
        __trap(); return;
    }
    const uint64_t row = uint64_t(blockIdx.x)*4 + threadIdx.x/32;
    const uint32_t lane = threadIdx.x%32;
    if (row >= uint64_t(n)) return;
    const uint64_t scale_stride = (uint64_t(k)+127)/128;
    float acc=0.0f;
    if ((k & 1023) == 0) {
        float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
        const uint8_t* const row_codes = w + row * uint64_t(k);
        const __nv_bfloat16* const row_scales = scales + (row / 128) * scale_stride;
        for (int base=0; base<k; base+=1024) {
            const int col = base + int(lane) * 16;
            uint4 first, next;
            gemv_load_pair(row_codes + col, first, next);
            float scale0=0.0f, scale1=0.0f;
            if ((lane & 7u) == 0) {
                scale0 = __bfloat162float(__ldg(row_scales + col / 128));
                scale1 = __bfloat162float(__ldg(row_scales + (col + 512) / 128));
            }
            scale0 = __shfl_sync(FF_WARP_MASK, scale0, 0, 8);
            scale1 = __shfl_sync(FF_WARP_MASK, scale1, 0, 8);
            gemv_accumulate_tiles<Half>(first, next, x + col, scale0, scale1, a0, a1, a2, a3);
        }
        acc = (a0+a1)+(a2+a3);
    } else {
        for (uint64_t col=lane; col<uint64_t(k); col+=32) {
            const float weight = Fp8Half<Half>::f32(
                Fp8Half<Half>::stored(weight_at<false>(w,scales,row,col,k,scale_stride)));
            acc = fmaf(weight,Fp8Half<Half>::f32(x[col]),acc);
        }
    }
    for (int shift=16; shift>0; shift/=2) acc += __shfl_down_sync(FF_WARP_MASK,acc,shift);
    if (lane==0) y[row]=Fp8Half<Half>::store(acc);
}
extern "C" __global__ void fp8_gemv_bf16(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
        int n, int k) {
    fp8_gemv_block<__nv_bfloat16>(w, scales, x, y, n, k);
}
extern "C" __global__ void fp8_gemv_f16(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        const __half* __restrict__ x, __half* __restrict__ y,
        int n, int k) {
    fp8_gemv_block<__half>(w, scales, x, y, n, k);
}

// The 16 codes of a lane in a tile of 512 columns.
__device__ __forceinline__ uint4 gemv_codes16(const uint8_t* first) {
    uint4 codes;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(codes.x), "=r"(codes.y), "=r"(codes.z), "=r"(codes.w) : "l"(first));
    return codes;
}

// The 256 weights of a per-channel row in shared memory, one table a warp: each the BF16 rounding
// of its E4M3 value times the row's scale, in the device's stored half, as `weight_at` rounds it; an
// entry the stored half cannot hold finite is its quiet NaN.
template <typename Half>
__device__ __forceinline__ void gemv_row_table(
        float* __restrict__ table, const __nv_bfloat16* __restrict__ scale, uint32_t lane) {
    const float value = __bfloat162float(__ldg(scale));
    #pragma unroll
    for (int pair=0; pair<4; ++pair) {
        const int code = 2 * (lane + 32 * pair);
        const float2 weights = gemv_decode_pair(uint16_t(code) | (uint16_t(code + 1) << 8));
        table[code] = Fp8Half<Half>::table_entry(__float2bfloat16_rn(weights.x * value));
        table[code + 1] = Fp8Half<Half>::table_entry(__float2bfloat16_rn(weights.y * value));
    }
    __syncwarp();
}

// One warp's part of a row, the columns [first, first + span), from the row's table: a lane holds
// the 16 codes of its tile and the same 16 columns of the activation row, in four sums, one a byte
// of a word. A span of whole tiles of 512 columns takes the vectorized path.
template <typename Half>
__device__ __forceinline__ void gemv_table_tiles(
        const float (&table)[256], const uint8_t* __restrict__ row_codes, const Half* __restrict__ x,
        int first, int span, uint32_t lane, float& a0, float& a1, float& a2, float& a3) {
    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
    if ((span & 511) == 0) {
        for (int base=first; base<first+span; base+=512) {
            const uint4 codes = gemv_codes16(row_codes + base + int(lane) * 16);
            const uint4 values = __ldg(reinterpret_cast<const uint4*>(x + base + int(lane) * 16));
            const uint4 further = __ldg(reinterpret_cast<const uint4*>(x + base + int(lane) * 16 + 8));
            const uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
            const uint32_t inputs[8] = {values.x, values.y, values.z, values.w,
                                        further.x, further.y, further.z, further.w};
            #pragma unroll
            for (int word=0; word<4; ++word) {
                const uint32_t code = words[word];
                const uint32_t low = inputs[2*word], high = inputs[2*word+1];
                const float v0 = Fp8Half<Half>::bits(uint16_t(low));
                const float v1 = Fp8Half<Half>::bits(uint16_t(low >> 16));
                const float v2 = Fp8Half<Half>::bits(uint16_t(high));
                const float v3 = Fp8Half<Half>::bits(uint16_t(high >> 16));
                a0 = fmaf(table[code & 255u], v0, a0);
                a1 = fmaf(table[(code >> 8) & 255u], v1, a1);
                a2 = fmaf(table[(code >> 16) & 255u], v2, a2);
                a3 = fmaf(table[code >> 24], v3, a3);
            }
        }
    } else {
        for (uint64_t col=first+lane; col<uint64_t(first+span); col+=32) {
            a0 = fmaf(table[row_codes[col]], Fp8Half<Half>::f32(x[col]), a0);
        }
    }
}

// Per-channel GEMV with the row table: a warp a row, two rows a CTA, tiles of 512 columns.
// SPLIT 1 (grid ceil(N/2)) sums the whole row into `y`. SPLIT 4 (grid ceil(N/2) by 4) sums the columns
// [y * K / 4, (y + 1) * K / 4) into `partial`, four floats a row; the last of a row's four parts to
// arrive takes ((p0 + p1) + (p2 + p3)) into `y` and clears the row's count in `counts`, zero before the
// call. SPLIT 4 traps on a K that is not a multiple of 4; a span of whole tiles of 512 columns takes the
// vectorized path.
template <int SPLIT, typename Half>
__device__ __forceinline__ void fp8_gemv_channel(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        const Half* __restrict__ x, Half* __restrict__ y, float* __restrict__ partial,
        unsigned int* __restrict__ counts, int n, int k) {
    bool bad = n <= 0 || k <= 0 || blockDim.x != 64 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.z != 1 || gridDim.y != (SPLIT == 1 ? 1u : 4u) ||
        uint64_t(gridDim.x) != ((uint64_t(n)+1)/2) ||
        !aligned16(w) || !aligned16(scales) || !aligned16(x) || !aligned16(y);
    if constexpr (SPLIT != 1) bad = bad || ((k & 3) != 0) || !aligned16(partial) || !aligned16(counts);
    if (bad) {
        __trap(); return;
    }
    const uint32_t warp = threadIdx.x/32, lane = threadIdx.x%32;
    const uint64_t row = uint64_t(blockIdx.x)*2 + warp;
    if (row >= uint64_t(n)) return;
    __shared__ float tables[2][256];
    gemv_row_table<Half>(tables[warp], scales + row, lane);
    const uint8_t* const row_codes = w + row * uint64_t(k);
    const int span = k / SPLIT;
    const int first = int(blockIdx.y) * span;
    float a0, a1, a2, a3;
    // The warp's table at a fixed shared address: each weight is one shared read.
    if (warp == 0) gemv_table_tiles<Half>(tables[0], row_codes, x, first, span, lane, a0, a1, a2, a3);
    else gemv_table_tiles<Half>(tables[1], row_codes, x, first, span, lane, a0, a1, a2, a3);
    float acc = (a0+a1)+(a2+a3);
    for (int shift=16; shift>0; shift/=2) acc += __shfl_down_sync(FF_WARP_MASK,acc,shift);
    if (lane==0) {
        if constexpr (SPLIT == 1) {
            y[row] = Fp8Half<Half>::store(acc);
        } else {
            __stcg(partial + uint64_t(blockIdx.y) * uint64_t(n) + row, acc);
            __threadfence();
            const unsigned int arrived = atomicAdd(counts + row, 1u);
            __threadfence();
            if (arrived == 3u) {
                const float p0 = __ldcg(partial + row);
                const float p1 = __ldcg(partial + uint64_t(n) + row);
                const float p2 = __ldcg(partial + 2 * uint64_t(n) + row);
                const float p3 = __ldcg(partial + 3 * uint64_t(n) + row);
                y[row] = Fp8Half<Half>::store((p0 + p1) + (p2 + p3));
                counts[row] = 0u;
            }
        }
    }
}

// launch: grid ceil(N/2), block 64.
#define FP8_CHANNEL_GEMV_ENTRY(NAME, HALF) \
extern "C" __global__ void NAME( \
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales, \
        const HALF* __restrict__ x, HALF* __restrict__ y, \
        int n, int k) { \
    fp8_gemv_channel<1>(w, scales, x, y, nullptr, nullptr, n, k); \
}
// launch: grid ceil(N/2) by 4, block 64.
#define FP8_CHANNEL_SPLIT_ENTRY(NAME, HALF) \
extern "C" __global__ void NAME( \
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales, \
        const HALF* __restrict__ x, HALF* __restrict__ y, \
        float* __restrict__ partial, unsigned int* __restrict__ counts, \
        int n, int k) { \
    fp8_gemv_channel<4>(w, scales, x, y, partial, counts, n, k); \
}
FP8_CHANNEL_GEMV_ENTRY(fp8_gemv_bf16_per_channel, __nv_bfloat16)
FP8_CHANNEL_GEMV_ENTRY(fp8_gemv_f16_per_channel, __half)
FP8_CHANNEL_SPLIT_ENTRY(fp8_gemv_bf16_per_channel_split4, __nv_bfloat16)
FP8_CHANNEL_SPLIT_ENTRY(fp8_gemv_f16_per_channel_split4, __half)
#undef FP8_CHANNEL_GEMV_ENTRY
#undef FP8_CHANNEL_SPLIT_ENTRY

// The per-channel skinny kernel's sums for the M rows of activations at one weight row: the
// GEMV's table of the row, its tile loop over the `splits` spans of the row, its warp tree, and
// ((p0 + p1) + (p2 + p3)) when it splits, so that one row and M rows give the same bits.
template<int M, typename Half>
__device__ __forceinline__ void fp8_skinny_channel(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        const Half* __restrict__ x, Half* __restrict__ y, int n, int k, int splits) {
    if (n <= 0 || k <= 0 || (splits != 1 && splits != 4) || blockDim.x != 128 ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        uint64_t(gridDim.x) != (uint64_t(n)+3)/4 || (splits == 4 && (k & 3) != 0) ||
        !aligned16(w) || !aligned16(scales) || !aligned16(x) || !aligned16(y)) {
        __trap(); return;
    }
    const uint32_t warp = threadIdx.x/32, lane = threadIdx.x%32;
    const uint64_t row = uint64_t(blockIdx.x)*4 + warp;
    if (row >= uint64_t(n)) return;
    __shared__ float tables[4][256];
    // A warp's reduced sum of each span of each activation row, written by the warp's lane 0.
    __shared__ float spans[4][M][4];
    gemv_row_table<Half>(tables[warp], scales + row, lane);
    const uint8_t* const row_codes = w + row*uint64_t(k);
    const int span = k / splits;
    for (int part = 0; part < splits; ++part) {
        for (int m = 0; m < M; ++m) {
            float a0, a1, a2, a3;
            gemv_table_tiles<Half>(tables[warp], row_codes, x + uint64_t(m)*uint64_t(k),
                    part*span, span, lane, a0, a1, a2, a3);
            float acc = (a0+a1)+(a2+a3);
            for (int shift = 16; shift > 0; shift /= 2)
                acc += __shfl_down_sync(FF_WARP_MASK, acc, shift);
            if (lane == 0) spans[warp][m][part] = acc;
        }
    }
    if (lane == 0) {
        for (int m = 0; m < M; ++m) {
            const float* const p = spans[warp][m];
            float value = p[0];
            if (splits == 4) value = (p[0] + p[1]) + (p[2] + p[3]);
            y[uint64_t(m)*uint64_t(n) + row] = Fp8Half<Half>::store(value);
        }
    }
}

// The skinny kernel of the block layout for 2 to 16 rows: a lane holds the 16 codes of its tile
// of each of two 512-column tiles and the same columns of the M activation rows, in four sums, one
// a byte of a word.
template<int M, typename Half>
__device__ __forceinline__ void fp8_skinny(
        const uint8_t* w, const __nv_bfloat16* scales,
        const Half* x, Half* y, int n, int k) {
    if (n <= 0 || k <= 0 || blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || uint64_t(gridDim.x) != (uint64_t(n)+3)/4 ||
        !aligned16(w) || !aligned16(scales) || !aligned16(x) || !aligned16(y)) {
        __trap(); return;
    }
    const uint64_t row = uint64_t(blockIdx.x)*4 + threadIdx.x/32;
    const uint32_t lane = threadIdx.x%32;
    if (row >= uint64_t(n)) return;
    const uint64_t stride = (uint64_t(k)+127)/128;
    float sums[M][4] = {};
    if ((k & 1023) == 0) {
        const uint8_t* const codes = w + row*uint64_t(k);
        const __nv_bfloat16* const row_scales = scales + (row/128)*stride;
        for (int base=0; base<k; base+=1024) {
            const int col = base + int(lane)*16;
            uint4 first, next;
            gemv_load_pair(codes+col, first, next);
            float s0=0.0f,s1=0.0f;
            if ((lane&7u)==0) {
                s0=__bfloat162float(__ldg(row_scales+col/128));
                s1=__bfloat162float(__ldg(row_scales+(col+512)/128));
            }
            s0=__shfl_sync(FF_WARP_MASK,s0,0,8);
            s1=__shfl_sync(FF_WARP_MASK,s1,0,8);
            const uint32_t c0[4]={first.x,first.y,first.z,first.w};
            const uint32_t c1[4]={next.x,next.y,next.z,next.w};
            #pragma unroll
            for (int word=0; word<4; ++word) {
                uint32_t effective[4];
                #pragma unroll
                for (int byte=0; byte<4; ++byte) {
                    const uint16_t pair=uint16_t(__byte_perm(c0[word],c1[word],byte|((byte+4)<<4)));
                    const float2 values=gemv_decode_pair(pair);
                    const uint32_t a=Fp8Half<Half>::stored_bits(__float2bfloat16_rn(values.x*s0));
                    const uint32_t b=Fp8Half<Half>::stored_bits(__float2bfloat16_rn(values.y*s1));
                    effective[byte]=a|(b<<16);
                }
                #pragma unroll
                for (int m=0; m<M; ++m) {
                    const Half* const row_x=x+uint64_t(m)*uint64_t(k)+col+4*word;
                    const uint2 x0=__ldg(reinterpret_cast<const uint2*>(row_x));
                    const uint2 x1=__ldg(reinterpret_cast<const uint2*>(row_x+512));
                    const uint32_t a[2]={x0.x,x0.y}, b[2]={x1.x,x1.y};
                    #pragma unroll
                    for (int byte=0; byte<4; ++byte) {
                        const float w0=Fp8Half<Half>::bits(uint16_t(effective[byte]));
                        const float w1=Fp8Half<Half>::bits(uint16_t(effective[byte]>>16));
                        const float v0=Fp8Half<Half>::bits(uint16_t(a[byte/2]>>((byte&1)*16)));
                        const float v1=Fp8Half<Half>::bits(uint16_t(b[byte/2]>>((byte&1)*16)));
                        sums[m][byte]=fmaf(w0,v0,sums[m][byte]);
                        sums[m][(byte+2)&3]=fmaf(w1,v1,sums[m][(byte+2)&3]);
                    }
                }
            }
        }
    } else {
        for (uint64_t col=lane; col<uint64_t(k); col+=32) {
            const float weight=Fp8Half<Half>::f32(
                Fp8Half<Half>::stored(weight_at<false>(w,scales,row,col,k,stride)));
            #pragma unroll
            for (int m=0; m<M; ++m)
                sums[m][0]=fmaf(weight,Fp8Half<Half>::f32(x[uint64_t(m)*uint64_t(k)+col]),sums[m][0]);
        }
    }
    #pragma unroll
    for (int m=0; m<M; ++m) {
        float value=(sums[m][0]+sums[m][1])+(sums[m][2]+sums[m][3]);
        for (int shift=16; shift>0; shift/=2)
            value+=__shfl_down_sync(FF_WARP_MASK,value,shift);
        if (lane==0) y[uint64_t(m)*uint64_t(n)+row]=Fp8Half<Half>::store(value);
    }
}

// The skinny kernels for 2 to 16 rows: block and per-channel layouts in BF16 and F16.
// A per-channel kernel takes the GEMV's split of the row.
#define FP8_SKINNY_ENTRY(M) \
extern "C" __global__ __launch_bounds__(128, 5) void fp8_skinny_bf16_m##M( \
    const uint8_t* w, const __nv_bfloat16* scales, const __nv_bfloat16* x, \
    __nv_bfloat16* y, int n, int k) { fp8_skinny<M>(w,scales,x,y,n,k); } \
extern "C" __global__ __launch_bounds__(128, 5) void fp8_skinny_f16_m##M( \
    const uint8_t* w, const __nv_bfloat16* scales, const __half* x, \
    __half* y, int n, int k) { fp8_skinny<M, __half>(w,scales,x,y,n,k); }
#define FP8_SKINNY_CHANNEL_ENTRY(M) \
extern "C" __global__ __launch_bounds__(128, 5) void fp8_skinny_bf16_m##M##_per_channel( \
    const uint8_t* w, const __nv_bfloat16* scales, const __nv_bfloat16* x, \
    __nv_bfloat16* y, int n, int k, int splits) { fp8_skinny_channel<M>(w,scales,x,y,n,k,splits); } \
extern "C" __global__ __launch_bounds__(128, 5) void fp8_skinny_f16_m##M##_per_channel( \
    const uint8_t* w, const __nv_bfloat16* scales, const __half* x, \
    __half* y, int n, int k, int splits) { fp8_skinny_channel<M, __half>(w,scales,x,y,n,k,splits); }
FP8_SKINNY_ENTRY(2)
FP8_SKINNY_CHANNEL_ENTRY(2)
FP8_SKINNY_ENTRY(3)
FP8_SKINNY_CHANNEL_ENTRY(3)
FP8_SKINNY_ENTRY(4)
FP8_SKINNY_CHANNEL_ENTRY(4)
FP8_SKINNY_ENTRY(5)
FP8_SKINNY_CHANNEL_ENTRY(5)
FP8_SKINNY_ENTRY(6)
FP8_SKINNY_CHANNEL_ENTRY(6)
FP8_SKINNY_ENTRY(7)
FP8_SKINNY_CHANNEL_ENTRY(7)
FP8_SKINNY_ENTRY(8)
FP8_SKINNY_CHANNEL_ENTRY(8)
FP8_SKINNY_ENTRY(9)
FP8_SKINNY_CHANNEL_ENTRY(9)
FP8_SKINNY_ENTRY(10)
FP8_SKINNY_CHANNEL_ENTRY(10)
FP8_SKINNY_ENTRY(11)
FP8_SKINNY_CHANNEL_ENTRY(11)
FP8_SKINNY_ENTRY(12)
FP8_SKINNY_CHANNEL_ENTRY(12)
FP8_SKINNY_ENTRY(13)
FP8_SKINNY_CHANNEL_ENTRY(13)
FP8_SKINNY_ENTRY(14)
FP8_SKINNY_CHANNEL_ENTRY(14)
FP8_SKINNY_ENTRY(15)
FP8_SKINNY_CHANNEL_ENTRY(15)
FP8_SKINNY_ENTRY(16)
FP8_SKINNY_CHANNEL_ENTRY(16)
#undef FP8_SKINNY_ENTRY
#undef FP8_SKINNY_CHANNEL_ENTRY

#include "fp8_mma.cuh"
// Two E4M3 codes and the BF16 scale of their output row as a packed pair of BF16 weights.
struct Fp8ChannelWeight {
    __device__ __forceinline__ uint32_t operator()(uint16_t codes, __nv_bfloat16 scale) const {
        const float2 value = e4m3_decode_pair(codes);
        const float s = __bfloat162float(scale);
        const __nv_bfloat162 weight = __floats2bfloat162_rn(value.x * s, value.y * s);
        return uint32_t(__bfloat16_as_ushort(weight.x)) |
               (uint32_t(__bfloat16_as_ushort(weight.y)) << 16);
    }
};
// The per-channel MMA kernels: the weights are decoded in registers from the codes and the scales.
// m64 serves 6 to 64 rows, 3 CTAs an SM; m128 serves the rows above them in tiles of 128 rows,
// 2 CTAs an SM.
extern "C" __global__ __launch_bounds__(256, 3) void fp8_channel_mma_bf16_m64(
        const uint8_t* w, const __nv_bfloat16* scales, const __nv_bfloat16* x,
        __nv_bfloat16* y, int m, int n, int k) {
    quant_mma::mma_bf16<64, 1, 8>(w, scales, x, y, m, n, k, Fp8ChannelWeight{});
}
extern "C" __global__ __launch_bounds__(256, 2) void fp8_channel_mma_bf16_m128(
        const uint8_t* w, const __nv_bfloat16* scales, const __nv_bfloat16* x,
        __nv_bfloat16* y, int m, int n, int k) {
    quant_mma::mma_bf16<128, 2, 4>(w, scales, x, y, m, n, k, Fp8ChannelWeight{});
}
// An accumulator stored as the device's half: a non-finite value or a magnitude above 65504 latches
// ff_fp16_store_fault.
struct Fp8StoredHalf {
    __device__ __forceinline__ unsigned short operator()(float value) const {
        return __half_as_ushort(Fp8Half<__half>::store(value));
    }
};
// An output row's table entry of an E4M3 code: f16_table_word of BF16(code times scale). Building a
// table latches no fault; an entry that is the quiet NaN makes its products NaN, and the output's
// store latches it.
struct Fp8ChannelTableEntry {
    __device__ __forceinline__ unsigned short operator()(uint8_t code, __nv_bfloat16 scale) const {
        return f16_table_word(__float2bfloat16_rn(e4m3_decode(code) * __bfloat162float(scale)));
    }
};
// The per-channel MMA kernel of sm_75: F16 inputs, the weights read from a table a output row built in
// 57,344 bytes of dynamic shared memory; one CTA an SM. It serves 6 rows up to the plan's last row,
// a tile of 128 rows a CTA.
extern "C" __global__ __launch_bounds__(256, 1) void fp8_channel_mma_f16_m128(
        const uint8_t* w, const __nv_bfloat16* scales, const __half* x,
        __half* y, int m, int n, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    quant_mma::mma_f16_table<128, 64, 2, 4>(
        w, scales, x, y, m, n, k, Fp8ChannelTableEntry{}, Fp8StoredHalf{});
#else
    __trap();
#endif
}
#else
template<int M, bool PER_CHANNEL>
__device__ void fp8_small_hip(
        const uint8_t* w, const __nv_bfloat16* scales,
        const __nv_bfloat16* x, __nv_bfloat16* y, int n, int k) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= n) return;
    float sums[M] = {};
    for (int col = lane; col < k; col += 32) {
        const float weight = __bfloat162float(weight_at<PER_CHANNEL>(
            w, scales, row, col, k, (uint64_t(k) + 127) / 128));
#pragma unroll
        for (int m = 0; m < M; ++m)
            sums[m] = fmaf(weight, __bfloat162float(x[(size_t)m * k + col]), sums[m]);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float value = sums[m];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down(value, offset);
        if (lane == 0) y[(size_t)m * n + row] = __float2bfloat16(value);
    }
}
template<bool PER_CHANNEL>
__device__ void fp8_simt_hip(
        const uint8_t* w, const __nv_bfloat16* scales, const __nv_bfloat16* x,
        __nv_bfloat16* y, int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0 || blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != (uint64_t(n)+3)/4 || gridDim.y != uint64_t(m) || gridDim.z != 1 ||
        !aligned16(w) || !aligned16(scales) || !aligned16(x) || !aligned16(y)) __trap();
    fp8_small_hip<1,PER_CHANNEL>(w,scales,x+(size_t)blockIdx.y*k,y+(size_t)blockIdx.y*n,n,k);
}

using ChannelBf16 = short __attribute__((ext_vector_type(16)));
using ChannelAcc = float __attribute__((ext_vector_type(8)));

template<bool FAST_BOOST>
__device__ __forceinline__ unsigned short fp8_lut_bf16_u16(
        uint8_t code, const float* abs_lut, float s, float boost) {
    const uint32_t ab = __float_as_uint(abs_lut[code & 0x7fu]);
    const float v = __uint_as_float(ab | (uint32_t(code & 0x80u) << 24));
    if constexpr (FAST_BOOST) {
        return __bfloat16_as_ushort(__float2bfloat16_rn(v * s));
    } else {
        return __bfloat16_as_ushort(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(v * s)) * boost));
    }
}

template<bool FAST_BOOST>
__device__ __forceinline__ uint2 fp8_lut4_to_bf16x2(
        unsigned w, const float* abs_lut, float s, float boost) {
    const unsigned a0 = fp8_lut_bf16_u16<FAST_BOOST>(uint8_t(w), abs_lut, s, boost);
    const unsigned a1 = fp8_lut_bf16_u16<FAST_BOOST>(uint8_t(w >> 8), abs_lut, s, boost);
    const unsigned a2 = fp8_lut_bf16_u16<FAST_BOOST>(uint8_t(w >> 16), abs_lut, s, boost);
    const unsigned a3 = fp8_lut_bf16_u16<FAST_BOOST>(uint8_t(w >> 24), abs_lut, s, boost);
    return make_uint2(a0 | (a1 << 16), a2 | (a3 << 16));
}

// 128x128x32 double-buffered wave32 WMMA tile with unit-stride N epilogue and 4-column L2 CTA swizzle.
template<bool PER_CHANNEL>
__device__ __forceinline__ void fp8_wmma_hip(
        const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
        int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != (uint64_t(n)+127)/128 || gridDim.y != (uint64_t(m)+127)/128 || gridDim.z != 1 ||
        !aligned16(w) || !aligned16(scales) || !aligned16(x) || !aligned16(y)) {
        __trap();
        return;
    }
    constexpr int BM = 128, BN = 128, BK = 32, PAD = 8, STRIDE = BK + PAD;
    constexpr int WM = 2, WN = 4, MWAVES = 4, NWAVES = 2, SWIZZLE_N = 4;

    __shared__ __align__(16) unsigned short xs[2][BM * STRIDE];
    __shared__ __align__(16) unsigned short ws[2][BN * STRIDE];
    __shared__ float s_val[BN];
    __shared__ float b_val[BN];
    __shared__ float abs_lut[128];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / NWAVES, wn = wave % NWAVES;
    int bx = int(blockIdx.x), by = int(blockIdx.y);
    const int gx = int(gridDim.x), gy = int(gridDim.y);
    const int lin = by * gx + bx;
    const int grp_sz = SWIZZLE_N * gy;
    const int grp = lin / grp_sz;
    const int rem = lin - grp * grp_sz;
    const int nx = (grp * SWIZZLE_N + SWIZZLE_N <= gx) ? SWIZZLE_N : (gx - grp * SWIZZLE_N);
    bx = grp * SWIZZLE_N + (rem % nx);
    by = rem / nx;

    const int m0 = by * BM, n0 = bx * BN;
    if (m0 >= m || n0 >= n) return;

    if (tid < 128) abs_lut[tid] = e4m3_decode(uint8_t(tid));
    const int scale_stride = (k + 127) / 128;
    int tiny_local = 0;
    if constexpr (PER_CHANNEL) {
        if (tid < BN) {
            const float s = (n0 + tid < n) ? __bfloat162float(scales[n0 + tid]) : 0.0f;
            s_val[tid] = s;
            const bool tiny = (n0 + tid < n) && (s < 0x1p-64f);
            b_val[tid] = tiny ? 0x1p64f : 1.0f;
            tiny_local = tiny ? 1 : 0;
        }
    }
    const bool any_tiny = PER_CHANNEL ? (__syncthreads_or(tiny_local) != 0) : false;
    if constexpr (!PER_CHANNEL) __syncthreads();

    const int x_tile_base = wm * (WM * 16) + (lane & 15);
    const int w_tile_base = wn * (WN * 16) + (lane & 15);
    ChannelAcc acc[WM][WN] = {};
    ChannelAcc partial[WM][WN] = {};

    auto load_frag = [&](const unsigned short* base, int row, int c8_lo, int c8_hi)
            __attribute__((always_inline)) {
        const uint4 lo = *reinterpret_cast<const uint4*>(base + row * STRIDE + c8_lo * 8);
        const uint4 hi = *reinterpret_cast<const uint4*>(base + row * STRIDE + c8_hi * 8);
        ChannelBf16 f;
        __builtin_memcpy(&f, &lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &hi, 16);
        return f;
    };
    auto compute_slice = [&](const unsigned short* x_cur, const unsigned short* w_cur)
            __attribute__((always_inline)) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int c8_lo = 2 * kh, c8_hi = 2 * kh + 1;
            ChannelBf16 af[WM], bf[WN];
#pragma unroll
            for (int im = 0; im < WM; ++im) af[im] = load_frag(x_cur, x_tile_base + im * 16, c8_lo, c8_hi);
#pragma unroll
            for (int in = 0; in < WN; ++in) bf[in] = load_frag(w_cur, w_tile_base + in * 16, c8_lo, c8_hi);
#pragma unroll
            for (int im = 0; im < WM; ++im) {
#pragma unroll
                for (int in = 0; in < WN; ++in) {
                    if constexpr (PER_CHANNEL) {
                        acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af[im], bf[in], acc[im][in]);
                    } else {
                        partial[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af[im], bf[in], partial[im][in]);
                    }
                }
            }
        }
    };

    const bool vec_ok = (k & (BK - 1)) == 0;
    const int n_tiles = (k + BK - 1) / BK;
    if (vec_ok) {
        const int xc = tid & 3, xr = tid >> 2;
        const int wc = tid & 1, wr = tid >> 1;
        const auto* x_u16 = reinterpret_cast<const unsigned short*>(x);
        const bool full_x = (m0 + BM <= m), full_w = (n0 + BN <= n);
        const uint4* xp0 = (full_x || m0 + xr < m)
            ? reinterpret_cast<const uint4*>(x_u16 + size_t(m0 + xr) * k + xc * 8) : nullptr;
        const uint4* xp1 = (full_x || m0 + 64 + xr < m)
            ? reinterpret_cast<const uint4*>(x_u16 + size_t(m0 + 64 + xr) * k + xc * 8) : nullptr;
        const uint4* wp = (full_w || n0 + wr < n)
            ? reinterpret_cast<const uint4*>(w + size_t(n0 + wr) * k + wc * 16) : nullptr;
        const float ws0 = PER_CHANNEL ? s_val[wr] : 0.0f;
        const float wb0 = PER_CHANNEL ? b_val[wr] : 1.0f;

        auto store_x = [&](int buf, uint4 v0, uint4 v1) __attribute__((always_inline)) {
            *reinterpret_cast<uint4*>(xs[buf] + xr * STRIDE + xc * 8) = v0;
            *reinterpret_cast<uint4*>(xs[buf] + (64 + xr) * STRIDE + xc * 8) = v1;
        };
        auto decode_store_w = [&](int buf, uint4 raw, int k0) __attribute__((always_inline)) {
            float s = ws0, b = wb0;
            bool fast = !any_tiny;
            if constexpr (!PER_CHANNEL) {
                s = __bfloat162float(scales[size_t(n0 / 128) * scale_stride + (k0 / 128)]);
                fast = !(s < 0x1p-64f);
                b = fast ? 1.0f : 0x1p64f;
            }
            uint2 q0, q1, q2, q3;
            if (fast) {
                q0 = fp8_lut4_to_bf16x2<true>(raw.x, abs_lut, s, 1.0f);
                q1 = fp8_lut4_to_bf16x2<true>(raw.y, abs_lut, s, 1.0f);
                q2 = fp8_lut4_to_bf16x2<true>(raw.z, abs_lut, s, 1.0f);
                q3 = fp8_lut4_to_bf16x2<true>(raw.w, abs_lut, s, 1.0f);
            } else {
                q0 = fp8_lut4_to_bf16x2<false>(raw.x, abs_lut, s, b);
                q1 = fp8_lut4_to_bf16x2<false>(raw.y, abs_lut, s, b);
                q2 = fp8_lut4_to_bf16x2<false>(raw.z, abs_lut, s, b);
                q3 = fp8_lut4_to_bf16x2<false>(raw.w, abs_lut, s, b);
            }
            unsigned short* dst = ws[buf] + wr * STRIDE + wc * 16;
            *reinterpret_cast<uint4*>(dst) = make_uint4(q0.x, q0.y, q1.x, q1.y);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(q2.x, q2.y, q3.x, q3.y);
        };
        auto block_flush = [&](int k0) __attribute__((always_inline)) {
            if constexpr (!PER_CHANNEL) {
                if ((k0 + BK) % 128 == 0 || k0 + BK >= k) {
                    const float us = fp8_channel_tile_unscale(
                        scales[size_t(n0 / 128) * scale_stride + (k0 / 128)]);
#pragma unroll
                    for (int im = 0; im < WM; ++im) {
#pragma unroll
                        for (int in = 0; in < WN; ++in) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                acc[im][in][j] += partial[im][in][j] * us;
                                partial[im][in][j] = 0.0f;
                            }
                        }
                    }
                }
            }
        };

        auto zero4 = []() { return make_uint4(0, 0, 0, 0); };
        if (full_x && full_w) {
            uint4 x0 = xp0[0], x1 = xp1[0], w0 = wp[0];
            store_x(0, x0, x1);
            decode_store_w(0, w0, 0);
            __syncthreads();
#pragma clang loop unroll(disable)
            for (int kt = 0; kt + 1 < n_tiles; ++kt) {
                const int cur = kt & 1, nxt = cur ^ 1;
                const int xoff = (kt + 1) * 4, woff = (kt + 1) * 2;
                x0 = xp0[xoff]; x1 = xp1[xoff]; w0 = wp[woff];
                compute_slice(xs[cur], ws[cur]);
                block_flush(kt * BK);
                store_x(nxt, x0, x1);
                decode_store_w(nxt, w0, (kt + 1) * BK);
                __syncthreads();
            }
            compute_slice(xs[(n_tiles - 1) & 1], ws[(n_tiles - 1) & 1]);
            block_flush((n_tiles - 1) * BK);
        } else {
            uint4 x0 = xp0 ? xp0[0] : zero4(), x1 = xp1 ? xp1[0] : zero4(), w0 = wp ? wp[0] : zero4();
            store_x(0, x0, x1);
            decode_store_w(0, w0, 0);
            __syncthreads();
#pragma clang loop unroll(disable)
            for (int kt = 0; kt + 1 < n_tiles; ++kt) {
                const int cur = kt & 1, nxt = cur ^ 1;
                const int xoff = (kt + 1) * 4, woff = (kt + 1) * 2;
                x0 = xp0 ? xp0[xoff] : zero4(); x1 = xp1 ? xp1[xoff] : zero4(); w0 = wp ? wp[woff] : zero4();
                compute_slice(xs[cur], ws[cur]);
                block_flush(kt * BK);
                store_x(nxt, x0, x1);
                decode_store_w(nxt, w0, (kt + 1) * BK);
                __syncthreads();
            }
            compute_slice(xs[(n_tiles - 1) & 1], ws[(n_tiles - 1) & 1]);
            block_flush((n_tiles - 1) * BK);
        }
    } else {
#pragma clang loop unroll(disable)
        for (int kt = 0; kt < n_tiles; ++kt) {
            const int k0 = kt * BK;
            const int k128 = k0 / 128;
            for (int cell = tid; cell < BM * BK; cell += 256) {
                const int r = cell / BK, c = cell - r * BK;
                const int row = m0 + r, col = k0 + c;
                xs[0][r * STRIDE + c] =
                    (row < m && col < k) ? __bfloat16_as_ushort(x[size_t(row) * k + col]) : 0;
            }
            for (int cell = tid; cell < BN * BK; cell += 256) {
                const int r = cell / BK, c = cell - r * BK;
                const int row = n0 + r, col = k0 + c;
                unsigned short val = 0;
                if (row < n && col < k) {
                    if constexpr (PER_CHANNEL) {
                        val = fp8_lut_bf16_u16<false>(w[size_t(row) * k + col], abs_lut, s_val[r], b_val[r]);
                    } else {
                        val = __bfloat16_as_ushort(fp8_channel_tile_weight(
                            w[size_t(row) * k + col], scales[size_t(row / 128) * scale_stride + k128]));
                    }
                }
                ws[0][r * STRIDE + c] = val;
            }
            __syncthreads();
            compute_slice(xs[0], ws[0]);
            if (kt + 1 < n_tiles) __syncthreads();
            if constexpr (!PER_CHANNEL) {
                if ((k0 + BK) % 128 == 0 || k0 + BK >= k) {
                    const float us = fp8_channel_tile_unscale(
                        scales[size_t(n0 / 128) * scale_stride + k128]);
#pragma unroll
                    for (int im = 0; im < WM; ++im) {
#pragma unroll
                        for (int in = 0; in < WN; ++in) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                acc[im][in][j] += partial[im][in][j] * us;
                                partial[im][in][j] = 0.0f;
                            }
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int in = 0; in < WN; ++in) {
        const int col = n0 + wn * (WN * 16) + in * 16 + (lane & 15);
        if (col >= n) continue;
        const float unscale = PER_CHANNEL ? fp8_channel_tile_unscale(scales[col]) : 1.0f;
#pragma unroll
        for (int im = 0; im < WM; ++im) {
            const int r0 = m0 + wm * (WM * 16) + im * 16 + (lane >> 4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = r0 + 2 * j;
                if (row < m) {
                    y[size_t(row) * n + col] = __float2bfloat16(acc[im][in][j] * unscale);
                }
            }
        }
    }
}

#define HIP_FP8_PROJECTION(NAME, THREADS, IMPL, PER_CHANNEL) \
extern "C" __global__ __launch_bounds__(THREADS) void NAME( \
        const uint8_t* w, const __nv_bfloat16* scales, const __nv_bfloat16* x, \
        __nv_bfloat16* y, int m, int n, int k) { \
    IMPL<PER_CHANNEL>(w,scales,x,y,m,n,k); \
}
HIP_FP8_PROJECTION(fp8_channel_bf16_simt, 128, fp8_simt_hip, true)
HIP_FP8_PROJECTION(fp8_channel_bf16_wmma, 256, fp8_wmma_hip, true)
HIP_FP8_PROJECTION(fp8_block_bf16_simt, 128, fp8_simt_hip, false)
HIP_FP8_PROJECTION(fp8_block_bf16_wmma, 256, fp8_wmma_hip, false)
#undef HIP_FP8_PROJECTION


#endif

// scale and normalized quotient round to BF16 before E4M3 conversion; the row is read and
// written in the device's stored half.
template <typename Half>
__device__ __forceinline__ void fp8_fake_quant(
        Half* x,
        int rows, int cols, const Q38SequenceMeta* meta,
        uint32_t row_base, uint32_t row_capacity) {
    if (rows <= 0 || cols <= 0 || blockDim.x != 256 || blockDim.y != 1 ||
        blockDim.z != 1 || !row_capacity ||
        uint64_t(row_base) + row_capacity > uint64_t(rows) ||
        gridDim.x != row_capacity || gridDim.y != 1 ||
        gridDim.z != 1 || !aligned16(x)) { __trap(); return; }
    const uint64_t row = uint64_t(row_base) + blockIdx.x;
    if (meta) {
        q38_meta_guard(meta);
        if (row >= uint64_t(meta->valid_rows)) return;
    } else if (row_base || row_capacity != uint32_t(rows)) { __trap(); return; }
    __shared__ float maxima[8];
    __shared__ float scale;
    const uint64_t base = row * uint64_t(cols);
    const int lane = threadIdx.x & 31;
    float amax = 0.0f;
    for (uint64_t col = threadIdx.x; col < uint64_t(cols); col += 256) {
        const float value = Fp8Half<Half>::f32(x[base + col]);
        if (!isfinite(value)) { __trap(); return; }
        amax = fmaxf(amax, fabsf(value));
    }
    for (int shift = 16; shift > 0; shift /= 2)
        amax = fmaxf(amax, __shfl_down_sync(FF_WARP_MASK, amax, shift));
    if (lane == 0) maxima[threadIdx.x / 32] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        amax = 0.0f;
        for (int warp = 0; warp < 8; ++warp) amax = fmaxf(amax, maxima[warp]);
        scale = __bfloat162float(__float2bfloat16_rn(amax / 448.0f));
        if (scale == 0.0f) scale = 0.0078125f;
    }
    __syncthreads();
    for (uint64_t col = threadIdx.x; col < uint64_t(cols); col += 256) {
        const float value = Fp8Half<Half>::f32(x[base + col]);
        const float normalized = __bfloat162float(__float2bfloat16_rn(value / scale));
        #if defined(__HIP__)
        const uint8_t code = e4m3_encode_finite(fminf(448.0f, fmaxf(-448.0f, normalized)));
        #else
        const uint8_t code = __nv_cvt_float_to_fp8(
            fminf(448.0f, fmaxf(-448.0f, normalized)), __NV_SATFINITE, __NV_E4M3);
        #endif
        x[base + col] = Fp8Half<Half>::stored(__float2bfloat16_rn(e4m3_decode(code) * scale));
    }
}
extern "C" __global__ void e4m3_fake_quant_bf16(
        __nv_bfloat16* x,
        int rows, int cols, const Q38SequenceMeta* meta,
        uint32_t row_base, uint32_t row_capacity) {
    fp8_fake_quant(x, rows, cols, meta, row_base, row_capacity);
}
#if !defined(__HIP__)
extern "C" __global__ void e4m3_fake_quant_f16(
        __half* x,
        int rows, int cols, const Q38SequenceMeta* meta,
        uint32_t row_base, uint32_t row_capacity) {
    fp8_fake_quant(x, rows, cols, meta, row_base, row_capacity);
}
#endif
