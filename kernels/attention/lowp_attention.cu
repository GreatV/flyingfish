// QK uses INT8 m16n8k32. PV uses E4M3 on sm_89/90/120/121 and FP16 on sm_80/86. sm_75 traps.
// Dynamic shared memory is 41728 bytes for E4M3 and 49664 bytes for FP16.
// FP16 centers each 64-row Q tile and adds attn_scale * dot(q_bar, K - k_mean) before softmax.
// The 128*64 FP32 accumulators occupy 32768 bytes of static shared across the correction call.
// sm_89 E4M3 keeps P in registers. FP16 and the other E4M3 kernels here overwrite K with P.
// FP16 stages the next K in acc_park and raw BF16 V in scores.
// sm_90/120/121 stage the next E4M3 K and V in scores at offsets 0 and 8192.
#include "../arch/gpu_compat.cuh"
#include "../quant/lowp_quant.cuh"
#include <stdint.h>

constexpr int kLowpQueries = 64;
constexpr int kLowpDim = 128;
constexpr float kLowpAttnScale = 0x1.6a09e6p-4f;

static_assert(sizeof(__nv_bfloat16) == 2, "bf16");
static_assert((kLowpDim * 2) % 16 == 0, "corr row");

// One 16-byte load feeds eight channels. Each thread keeps its own channel.
__device__ __forceinline__ float lowp_corr_bf16(const __nv_bfloat16* row, int channel) {
    const int sub = channel & 7;
    const int lane = threadIdx.x & 31;
    const int leader = lane & ~7;
    uint4 pack = make_uint4(0, 0, 0, 0);
    if (sub == 0) pack = *reinterpret_cast<const uint4*>(row + (channel & ~7));
    const unsigned w0 = __shfl_sync(0xffffffffu, pack.x, leader);
    const unsigned w1 = __shfl_sync(0xffffffffu, pack.y, leader);
    const unsigned w2 = __shfl_sync(0xffffffffu, pack.z, leader);
    const unsigned w3 = __shfl_sync(0xffffffffu, pack.w, leader);
    unsigned word = w0;
    if (sub >= 6) word = w3;
    else if (sub >= 4) word = w2;
    else if (sub >= 2) word = w1;
    const unsigned bits = (sub & 1) != 0 ? (word >> 16) : (word & 0xffffu);
    const __nv_bfloat16 packed = __ushort_as_bfloat16(static_cast<unsigned short>(bits));
    return __bfloat162float(packed);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
#define LOWP_FP16_BODY 1
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define LOWP_FP16_BODY 1
#else
#define LOWP_FP16_BODY 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#define LOWP_FP8_BODY 1
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define LOWP_FP8_BODY 1
#else
#define LOWP_FP8_BODY 0
#endif
#if defined(__CUDA_ARCH__) && !defined(__HIP__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
#define LOWP_CP_ASYNC_KV 1
#else
#define LOWP_CP_ASYNC_KV 0
#endif
#if defined(__CUDA_ARCH__) && !defined(__HIP__) && \
    (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900 || \
     __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define LOWP_CP_ASYNC_FP16 1
#else
#define LOWP_CP_ASYNC_FP16 0
#endif
#if defined(__CUDA_ARCH__) && !defined(__HIP__) && \
    (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define LOWP_CP_ASYNC_E4M3 1
#else
#define LOWP_CP_ASYNC_E4M3 0
#endif

__device__ __forceinline__ float lowp_div(float numerator, float denominator) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
    float out;
    asm volatile("div.approx.ftz.f32 %0, %1, %2;" : "=f"(out) : "f"(numerator), "f"(denominator));
    return out;
#else
    return numerator / denominator;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
__device__ __noinline__ void lowp_sm120_fp16_store(const volatile float* slot, __nv_bfloat16* out, int heads,
                                                   int head, int q0, int row_base, int group, int thread, bool live0,
                                                   bool live1, float running_sum0, float running_sum1) {
    for (int n8 = 0; n8 < 16; ++n8) {
        for (int i = 0; i < 4; ++i) {
            const bool live = i < 2 ? live0 : live1;
            if (!live) continue;
            const int row = q0 + row_base + group + (i / 2) * 8;
            const int col = n8 * 8 + 2 * thread + (i & 1);
            const float sum = i < 2 ? running_sum0 : running_sum1;
            const float value = lowp_div(slot[n8 * 4 + i], sum);
            if (!isfinite(value)) FF_TRAP();
            out[(static_cast<long long>(row) * heads + head) * kLowpDim + col] = __float2bfloat16_rn(value);
        }
    }
}
#endif

#if LOWP_FP16_BODY
constexpr int kLowpFp8Smem = 41728;
constexpr int kLowpFp16Smem = 49664;
constexpr int kFp8Q = 0;
constexpr int kFp8K = 8192;
constexpr int kFp8V = 16384;
constexpr int kFp8QScale = 24576;
constexpr int kFp8KScale = 24832;
constexpr int kFp8VScale = 25088;
constexpr int kFp8Scores = 25344;
constexpr int kFp16Q = 0;
constexpr int kFp16K = 8192;
constexpr int kFp16V = 16384;
constexpr int kFp16QScale = 32768;
constexpr int kFp16KScale = 33024;
constexpr int kFp16Scores = 33280;
static_assert(kFp8Scores + kLowpQueries * kLowpQueries * (int)sizeof(float) == kLowpFp8Smem, "fp8 smem");
static_assert(kFp16Scores + kLowpQueries * kLowpQueries * (int)sizeof(float) == kLowpFp16Smem, "fp16 smem");
static_assert(kFp16Scores % 16 == 0, "fp16 scores");
static_assert((kLowpQueries * kLowpDim) % 16 == 0, "k tile");
static_assert((kLowpQueries * kLowpDim * (int)sizeof(__nv_bfloat16)) % 16 == 0, "v tile");

__device__ __forceinline__ unsigned ld4(const void* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#if LOWP_FP8_BODY
__device__ __forceinline__ void mma_e4m3(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                          unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ void mma_f16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float group4(float v, bool sum) {
    if (sum) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    } else {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    }
    return v;
}

__device__ __forceinline__ void load_i8_tile(int8_t* dst, const int8_t* src, int rows, int stride, int row0) {
    for (int n = threadIdx.x; n < kLowpQueries * 8; n += blockDim.x) {
        const int local = n >> 3;
        const int seg = n & 7;
        const int global = row0 + local;
        uint4 v = {};
        if (global < rows) {
            v = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(global) * stride + seg * 16));
        }
        *reinterpret_cast<uint4*>(dst + local * kLowpDim + seg * 16) = v;
    }
}

__device__ __forceinline__ void load_e4m3_v(uint8_t* dst, const uint8_t* src, int rows, int head, int k0) {
    for (int n = threadIdx.x; n < kLowpQueries * 8; n += blockDim.x) {
        const int key = n >> 3;
        const int seg = n & 7;
        const int ch = seg * 16;
        const int global = k0 + key;
        uint4 raw = {};
        if (global < rows) {
            raw = *reinterpret_cast<const uint4*>(
                src + ((static_cast<long long>(head) * rows + global) * kLowpDim + ch));
        }
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
#pragma unroll
        for (int c = 0; c < 16; ++c) dst[(ch + c) * kLowpQueries + key] = bytes[c];
    }
}

__device__ __forceinline__ void load_bf16_v_as_f16(__half* dst, const __nv_bfloat16* src, int rows, int head, int k0) {
    for (int n = threadIdx.x; n < kLowpQueries * 16; n += blockDim.x) {
        const int key = n >> 4;
        const int seg = n & 15;
        const int ch = seg * 8;
        const int global = k0 + key;
        uint4 raw = {};
        if (global < rows) {
            raw = *reinterpret_cast<const uint4*>(
                src + ((static_cast<long long>(head) * rows + global) * kLowpDim + ch));
        }
        const __nv_bfloat16* values = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst[(ch + c) * kLowpQueries + key] = __float2half_rn(__bfloat162float(values[c]));
        }
    }
}

#if LOWP_CP_ASYNC_FP16
__device__ __forceinline__ unsigned lowp_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void lowp_cp16(void* dst, const void* src, int sz) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(lowp_smem_u32(dst)), "l"(src), "r"(sz));
}

__device__ __forceinline__ void lowp_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

__device__ __forceinline__ void lowp_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__device__ __forceinline__ void stage_i8_k(void* dst, const int8_t* src, int rows, int row0) {
    for (int n = threadIdx.x; n < kLowpQueries * 8; n += blockDim.x) {
        const int local = n >> 3;
        const int seg = n & 7;
        const int global = row0 + local;
        const void* from = src;
        int sz = 0;
        if (global < rows) {
            from = src + (static_cast<long long>(global) * kLowpDim + seg * 16);
            sz = 16;
        }
        lowp_cp16(static_cast<char*>(dst) + local * kLowpDim + seg * 16, from, sz);
    }
}

__device__ __forceinline__ void stage_bf16_v(void* dst, const __nv_bfloat16* src, int rows, int head, int k0) {
    for (int n = threadIdx.x; n < kLowpQueries * 16; n += blockDim.x) {
        const int key = n >> 4;
        const int seg = n & 15;
        const int global = k0 + key;
        const void* from = src;
        int sz = 0;
        if (global < rows) {
            from = src + ((static_cast<long long>(head) * rows + global) * kLowpDim + seg * 8);
            sz = 16;
        }
        lowp_cp16(static_cast<__nv_bfloat16*>(dst) + key * kLowpDim + seg * 8, from, sz);
    }
}

__device__ __forceinline__ void convert_bf16_tile_as_f16(__half* dst, const __nv_bfloat16* src) {
    for (int n = threadIdx.x; n < kLowpQueries * 16; n += blockDim.x) {
        const int key = n >> 4;
        const int seg = n & 15;
        const int ch = seg * 8;
        const __nv_bfloat16* values = src + key * kLowpDim + ch;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst[(ch + c) * kLowpQueries + key] = __float2half_rn(__bfloat162float(values[c]));
        }
    }
}

#if LOWP_CP_ASYNC_E4M3
__device__ __forceinline__ void stage_e4m3_v(void* dst, const uint8_t* src, int rows, int head, int k0) {
    for (int n = threadIdx.x; n < kLowpQueries * 8; n += blockDim.x) {
        const int key = n >> 3;
        const int seg = n & 7;
        const int global = k0 + key;
        const void* from = src;
        int sz = 0;
        if (global < rows) {
            from = src + ((static_cast<long long>(head) * rows + global) * kLowpDim + seg * 16);
            sz = 16;
        }
        lowp_cp16(static_cast<char*>(dst) + key * kLowpDim + seg * 16, from, sz);
    }
}

__device__ __forceinline__ void copy_staged_i8(int8_t* dst, const void* src) {
    for (int n = threadIdx.x; n < kLowpQueries * 8; n += blockDim.x) {
        const int local = n >> 3;
        const int seg = n & 7;
        const char* from = static_cast<const char*>(src) + local * kLowpDim + seg * 16;
        *reinterpret_cast<uint4*>(dst + local * kLowpDim + seg * 16) = *reinterpret_cast<const uint4*>(from);
    }
}

__device__ __forceinline__ void scatter_staged_e4m3(uint8_t* dst, const void* src) {
    for (int n = threadIdx.x; n < kLowpQueries * 8; n += blockDim.x) {
        const int key = n >> 3;
        const int seg = n & 7;
        const int ch = seg * 16;
        const uint4 raw = *reinterpret_cast<const uint4*>(static_cast<const char*>(src) + key * kLowpDim + seg * 16);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
#pragma unroll
        for (int c = 0; c < 16; ++c) dst[(ch + c) * kLowpQueries + key] = bytes[c];
    }
}

__device__ __forceinline__ void load_e4m3_kv_tile(int8_t* k_s, uint8_t* v8, float* scores, const int8_t* k_head,
                                                   const uint8_t* v, int rows, int head, int k0) {
    if (k0 == 0) {
        load_i8_tile(k_s, k_head, rows, kLowpDim, k0);
        load_e4m3_v(v8, v, rows, head, k0);
    } else {
        lowp_cp_wait0();
        copy_staged_i8(k_s, scores);
        scatter_staged_e4m3(v8, reinterpret_cast<const char*>(scores) + 8192);
    }
}
#endif
#endif

// q_bar is the 64-row tile mean. k_mean is the full-sequence channel mean already removed from INT8 K.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
__device__ __forceinline__
#else
__device__ __noinline__
#endif
void add_q_block_correction(const float* q_bar, const __nv_bfloat16* k_bf16, const float* k_mean,
                                        float* scores, int rows, int heads, int q0, int k0) {
    const int head = blockIdx.y;
    const int channel = threadIdx.x;
    const int tile = q0 / kLowpQueries;
    const float mean = q_bar[(static_cast<long long>(tile) * heads + head) * kLowpDim + channel];
    const float center = k_mean[static_cast<long long>(head) * kLowpDim + channel];
    __shared__ float corr_warp[4];
    for (int key = 0; key < kLowpQueries; ++key) {
        const int global = k0 + key;
        float prod = 0.0f;
        if (global < rows) {
            const __nv_bfloat16* row = k_bf16 + (static_cast<long long>(head) * rows + global) * kLowpDim;
            const float value = lowp_corr_bf16(row, channel);
            prod = mean * (value - center);
        }
        prod += __shfl_xor_sync(0xffffffffu, prod, 16);
        prod += __shfl_xor_sync(0xffffffffu, prod, 8);
        prod += __shfl_xor_sync(0xffffffffu, prod, 4);
        prod += __shfl_xor_sync(0xffffffffu, prod, 2);
        prod += __shfl_xor_sync(0xffffffffu, prod, 1);
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) corr_warp[warp] = prod;
        __syncthreads();
        if (threadIdx.x == 0 && global < rows) {
            const float dot = (corr_warp[0] + corr_warp[1] + corr_warp[2] + corr_warp[3]) * kLowpAttnScale;
            const int q_limit = min(kLowpQueries, rows - q0);
            for (int row = 0; row < q_limit; ++row) scores[row * kLowpQueries + key] += dot;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void qk_scores(const int8_t* q_s, const float* q_scale, const int8_t* k_s,
                                           const float* k_scale, float* scores, int rows, int k0) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 2;
    const int thread = lane & 3;
    const int row_base = warp * 16;
#pragma unroll
    for (int n8 = 0; n8 < 8; ++n8) {
        int acc[4] = {0, 0, 0, 0};
        const int col_base = n8 * 8;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int inner = step * 32 + 4 * thread;
            const int row = row_base + group;
            const unsigned a0 = ld4(q_s + row * kLowpDim + inner);
            const unsigned a1 = ld4(q_s + (row + 8) * kLowpDim + inner);
            const unsigned a2 = ld4(q_s + row * kLowpDim + inner + 16);
            const unsigned a3 = ld4(q_s + (row + 8) * kLowpDim + inner + 16);
            const int key = col_base + group;
            const unsigned b0 = ld4(k_s + key * kLowpDim + inner);
            const unsigned b1 = ld4(k_s + key * kLowpDim + inner + 16);
            mma_s8(acc, a0, a1, a2, a3, b0, b1);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = row_base + group + (i / 2) * 8;
            const int col = col_base + 2 * thread + (i & 1);
            float score = static_cast<float>(acc[i]) * q_scale[row] * k_scale[col] * kLowpAttnScale;
            if (k0 + col >= rows) score = -INFINITY;
            scores[row * kLowpQueries + col] = score;
        }
    }
}

template <bool FP16_PV>
__device__ void attention_lowp(const int8_t* q, const float* q_scale, const int8_t* k, const float* k_scale,
                                const void* v, const float* v_scale, __nv_bfloat16* out, const float* q_bar,
                                const __nv_bfloat16* k_bf16, const float* k_mean, int rows, int heads) {
    const int head = blockIdx.y;
    const int q0 = blockIdx.x * kLowpQueries;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 2;
    const int thread = lane & 3;
    const int row_base = warp * 16;
    const int row0 = row_base + group;
    const int row1 = row_base + group + 8;
    const bool live0 = q0 + row0 < rows;
    const bool live1 = q0 + row1 < rows;
#if LOWP_CP_ASYNC_KV
    __shared__ __align__(16) float acc_park[FP16_PV ? 128 : 1][FP16_PV ? 64 : 1];
#elif LOWP_CP_ASYNC_FP16
    __shared__ __align__(16) float acc_park[FP16_PV ? 128 : 1][FP16_PV ? 64 : 1];
#else
    __shared__ float acc_park[FP16_PV ? 128 : 1][FP16_PV ? 64 : 1];
#endif
    extern __shared__ __align__(16) char smem[];
    int8_t* q_s = reinterpret_cast<int8_t*>(smem + (FP16_PV ? kFp16Q : kFp8Q));
    int8_t* k_s = reinterpret_cast<int8_t*>(smem + (FP16_PV ? kFp16K : kFp8K));
    float* qs = reinterpret_cast<float*>(smem + (FP16_PV ? kFp16QScale : kFp8QScale));
    float* ks = reinterpret_cast<float*>(smem + (FP16_PV ? kFp16KScale : kFp8KScale));
    float* vs = FP16_PV ? nullptr : reinterpret_cast<float*>(smem + kFp8VScale);
    float* scores = reinterpret_cast<float*>(smem + (FP16_PV ? kFp16Scores : kFp8Scores));
    uint8_t* v8 = FP16_PV ? nullptr : reinterpret_cast<uint8_t*>(smem + kFp8V);
    __half* v16 = FP16_PV ? reinterpret_cast<__half*>(smem + kFp16V) : nullptr;
    float acc[16][4];
#pragma unroll
    for (int n8 = 0; n8 < 16; ++n8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n8][i] = 0.0f;
    }
    float running_max0 = -INFINITY, running_max1 = -INFINITY;
    float running_sum0 = 0.0f, running_sum1 = 0.0f;
    const int8_t* q_head = q + static_cast<long long>(head) * kLowpDim;
    const int q_stride = heads * kLowpDim;
    const int8_t* k_head = k + (static_cast<long long>(head) * rows) * kLowpDim;
    load_i8_tile(q_s, q_head, rows, q_stride, q0);
    if (threadIdx.x < kLowpQueries) {
        const int global = q0 + threadIdx.x;
        qs[threadIdx.x] = global < rows ? q_scale[static_cast<long long>(global) * heads + head] : 0.0f;
    }
    __syncthreads();
    for (int k0 = 0; k0 < rows; k0 += kLowpQueries) {
#if LOWP_CP_ASYNC_KV
        const int8_t* k_tile = k_s;
        if (k0 == 0) {
            load_i8_tile(k_s, k_head, rows, kLowpDim, k0);
            load_bf16_v_as_f16(v16, static_cast<const __nv_bfloat16*>(v), rows, head, k0);
            lowp_cp_wait0();
        } else {
            lowp_cp_wait0();
            __syncthreads();
            convert_bf16_tile_as_f16(v16, reinterpret_cast<const __nv_bfloat16*>(scores));
            k_tile = reinterpret_cast<const int8_t*>(acc_park);
        }
#elif LOWP_CP_ASYNC_FP16
        if constexpr (FP16_PV) {
            if (k0 == 0) {
                load_i8_tile(k_s, k_head, rows, kLowpDim, k0);
                load_bf16_v_as_f16(v16, static_cast<const __nv_bfloat16*>(v), rows, head, k0);
                lowp_cp_wait0();
            } else {
                lowp_cp_wait0();
                __syncthreads();
                convert_bf16_tile_as_f16(v16, reinterpret_cast<const __nv_bfloat16*>(scores));
            }
        } else {
#if LOWP_CP_ASYNC_E4M3
            load_e4m3_kv_tile(k_s, v8, scores, k_head, static_cast<const uint8_t*>(v), rows, head, k0);
#else
            load_i8_tile(k_s, k_head, rows, kLowpDim, k0);
            load_e4m3_v(v8, static_cast<const uint8_t*>(v), rows, head, k0);
#endif
        }
#else
        load_i8_tile(k_s, k_head, rows, kLowpDim, k0);
        if constexpr (FP16_PV) {
            load_bf16_v_as_f16(v16, static_cast<const __nv_bfloat16*>(v), rows, head, k0);
        } else {
            load_e4m3_v(v8, static_cast<const uint8_t*>(v), rows, head, k0);
        }
#endif
        if (threadIdx.x < kLowpQueries) {
            const int key = k0 + threadIdx.x;
            ks[threadIdx.x] = key < rows ? k_scale[static_cast<long long>(head) * rows + key] : 0.0f;
            if constexpr (!FP16_PV) {
                vs[threadIdx.x] = key < rows ? v_scale[static_cast<long long>(head) * rows + key] : 0.0f;
            }
        }
        __syncthreads();
#if LOWP_CP_ASYNC_KV
        qk_scores(q_s, qs, k_tile, ks, scores, rows, k0);
#elif LOWP_CP_ASYNC_FP16
        if constexpr (FP16_PV) {
            const int8_t* k_tile = k0 == 0 ? k_s : reinterpret_cast<const int8_t*>(acc_park);
            qk_scores(q_s, qs, k_tile, ks, scores, rows, k0);
        } else {
            qk_scores(q_s, qs, k_s, ks, scores, rows, k0);
        }
#else
        qk_scores(q_s, qs, k_s, ks, scores, rows, k0);
#endif
        __syncthreads();
        if constexpr (FP16_PV) {
            volatile float* slot = acc_park[threadIdx.x];
#pragma unroll
            for (int n8 = 0; n8 < 16; ++n8) {
#pragma unroll
                for (int i = 0; i < 4; ++i) slot[n8 * 4 + i] = acc[n8][i];
            }
            __syncthreads();
            add_q_block_correction(q_bar, k_bf16, k_mean, scores, rows, heads, q0, k0);
            __syncthreads();
#pragma unroll
            for (int n8 = 0; n8 < 16; ++n8) {
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[n8][i] = slot[n8 * 4 + i];
            }
        }
        float tile_max0 = -INFINITY, tile_max1 = -INFINITY;
        float sum0 = 0.0f, sum1 = 0.0f;
        float peak0 = 0.0f, peak1 = 0.0f;
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int col0 = n8 * 8 + 2 * thread;
            const int col1 = col0 + 1;
            const float s00 = scores[row0 * kLowpQueries + col0];
            const float s01 = scores[row0 * kLowpQueries + col1];
            const float s10 = scores[row1 * kLowpQueries + col0];
            const float s11 = scores[row1 * kLowpQueries + col1];
            tile_max0 = fmaxf(tile_max0, fmaxf(s00, s01));
            tile_max1 = fmaxf(tile_max1, fmaxf(s10, s11));
        }
        tile_max0 = group4(tile_max0, false);
        tile_max1 = group4(tile_max1, false);
        const float new0 = live0 ? fmaxf(running_max0, tile_max0) : tile_max0;
        const float new1 = live1 ? fmaxf(running_max1, tile_max1) : tile_max1;
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int col0 = n8 * 8 + 2 * thread;
            const int col1 = col0 + 1;
#pragma unroll
            for (int which = 0; which < 2; ++which) {
                const int row = which == 0 ? row0 : row1;
                const float base = which == 0 ? new0 : new1;
                const int cols[2] = {col0, col1};
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float raw = scores[row * kLowpQueries + cols[c]];
                    const float e = raw == -INFINITY ? 0.0f : expf(raw - base);
                    scores[row * kLowpQueries + cols[c]] = e;
                    if (which == 0) sum0 += e;
                    else sum1 += e;
                    const float weight = FP16_PV ? e : e * vs[cols[c]];
                    if (which == 0) peak0 = fmaxf(peak0, fabsf(weight));
                    else peak1 = fmaxf(peak1, fabsf(weight));
                }
            }
        }
        sum0 = group4(sum0, true);
        sum1 = group4(sum1, true);
        peak0 = group4(peak0, false);
        peak1 = group4(peak1, false);
        const float alpha0 = live0 && k0 > 0 ? expf(running_max0 - new0) : 0.0f;
        const float alpha1 = live1 && k0 > 0 ? expf(running_max1 - new1) : 0.0f;
        if (live0) {
            running_max0 = new0;
            running_sum0 = fmaf(running_sum0, alpha0, sum0);
        }
        if (live1) {
            running_max1 = new1;
            running_sum1 = fmaf(running_sum1, alpha1, sum1);
        }
        const float p_scale0 = peak0 * (1.0f / 448.0f);
        const float p_scale1 = peak1 * (1.0f / 448.0f);
        const float inv0 = lowp_div(1.0f, fmaxf(p_scale0, 1.0e-12f));
        const float inv1 = lowp_div(1.0f, fmaxf(p_scale1, 1.0e-12f));
#pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            acc[n8][0] = live0 ? acc[n8][0] * alpha0 : 0.0f;
            acc[n8][1] = live0 ? acc[n8][1] * alpha0 : 0.0f;
            acc[n8][2] = live1 ? acc[n8][2] * alpha1 : 0.0f;
            acc[n8][3] = live1 ? acc[n8][3] * alpha1 : 0.0f;
        }
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int col0 = n8 * 8 + 2 * thread;
            const int col1 = col0 + 1;
            const int cols[2] = {col0, col1};
#pragma unroll
            for (int which = 0; which < 2; ++which) {
                const int row = which == 0 ? row0 : row1;
                const float inv = which == 0 ? inv0 : inv1;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float e = scores[row * kLowpQueries + cols[c]];
                    if constexpr (FP16_PV) {
                        reinterpret_cast<__half*>(k_s)[row * kLowpQueries + cols[c]] = __float2half_rn(e);
                    } else {
#if LOWP_FP8_BODY
                        const float weight = e * vs[cols[c]];
                        reinterpret_cast<uint8_t*>(k_s)[row * kLowpQueries + cols[c]] = __nv_cvt_float_to_fp8(
                            fminf(448.0f, fmaxf(-448.0f, weight * inv)), __NV_SATFINITE, __NV_E4M3);
#else
                        (void)e;
                        (void)inv;
                        FF_TRAP();
#endif
                    }
                }
            }
        }
        __syncthreads();
#if LOWP_CP_ASYNC_FP16
        if constexpr (FP16_PV) {
            const int k_next = k0 + kLowpQueries;
            if (k_next < rows) {
                stage_i8_k(acc_park, k_head, rows, k_next);
                stage_bf16_v(scores, static_cast<const __nv_bfloat16*>(v), rows, head, k_next);
                lowp_cp_commit();
            }
        }
#endif
#if LOWP_CP_ASYNC_E4M3
        if constexpr (!FP16_PV) {
            const int k_next = k0 + kLowpQueries;
            if (k_next < rows) {
                stage_i8_k(scores, k_head, rows, k_next);
                stage_e4m3_v(reinterpret_cast<char*>(scores) + 8192, static_cast<const uint8_t*>(v), rows, head, k_next);
                lowp_cp_commit();
            }
        }
#endif
#pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            const int col_base = n8 * 8;
            if constexpr (FP16_PV) {
                // Accumulates PV directly into acc in the MMA.
                const __half* p = reinterpret_cast<const __half*>(k_s);
#pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const int inner = step * 16 + 2 * thread;
                    const int row = row_base + group;
                    const unsigned a0 = ld4(p + row * kLowpQueries + inner);
                    const unsigned a1 = ld4(p + (row + 8) * kLowpQueries + inner);
                    const unsigned a2 = ld4(p + row * kLowpQueries + inner + 8);
                    const unsigned a3 = ld4(p + (row + 8) * kLowpQueries + inner + 8);
                    const int channel = col_base + group;
                    const unsigned b0 = ld4(v16 + channel * kLowpQueries + inner);
                    const unsigned b1 = ld4(v16 + channel * kLowpQueries + inner + 8);
                    mma_f16(acc[n8], a0, a1, a2, a3, b0, b1);
                }
            } else {
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if LOWP_FP8_BODY
                const uint8_t* p = reinterpret_cast<const uint8_t*>(k_s);
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int inner = step * 32 + 4 * thread;
                    const int row = row_base + group;
                    const unsigned a0 = ld4(p + row * kLowpQueries + inner);
                    const unsigned a1 = ld4(p + (row + 8) * kLowpQueries + inner);
                    const unsigned a2 = ld4(p + row * kLowpQueries + inner + 16);
                    const unsigned a3 = ld4(p + (row + 8) * kLowpQueries + inner + 16);
                    const int channel = col_base + group;
                    const unsigned b0 = ld4(v8 + channel * kLowpQueries + inner);
                    const unsigned b1 = ld4(v8 + channel * kLowpQueries + inner + 16);
                    mma_e4m3(c, a0, a1, a2, a3, b0, b1);
                }
                acc[n8][0] = fmaf(c[0], p_scale0, acc[n8][0]);
                acc[n8][1] = fmaf(c[1], p_scale0, acc[n8][1]);
                acc[n8][2] = fmaf(c[2], p_scale1, acc[n8][2]);
                acc[n8][3] = fmaf(c[3], p_scale1, acc[n8][3]);
#else
                (void)c;
                FF_TRAP();
#endif
            }
        }
        __syncthreads();
    }
    if (live0 && running_sum0 == 0.0f) FF_TRAP();
    if (live1 && running_sum1 == 0.0f) FF_TRAP();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
    if constexpr (FP16_PV) {
        volatile float* slot = acc_park[threadIdx.x];
#pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
#pragma unroll
            for (int i = 0; i < 4; ++i) slot[n8 * 4 + i] = acc[n8][i];
        }
        lowp_sm120_fp16_store(slot, out, heads, head, q0, row_base, group, thread, live0, live1, running_sum0,
                              running_sum1);
    } else
#endif
    {
#pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const bool live = i < 2 ? live0 : live1;
                if (!live) continue;
                const int row = q0 + row_base + group + (i / 2) * 8;
                const int col = n8 * 8 + 2 * thread + (i & 1);
                const float sum = i < 2 ? running_sum0 : running_sum1;
                const float value = lowp_div(acc[n8][i], sum);
                if (!isfinite(value)) FF_TRAP();
                out[(static_cast<long long>(row) * heads + head) * kLowpDim + col] = __float2bfloat16_rn(value);
            }
        }
    }
}

#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
// V tile: [keys, 128] to [128, keys], including a compact final tile.
extern "C" __global__ void lowp_pack_v(uint8_t* v, int rows) {
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 || rows <= 0 ||
        blockIdx.x >= (rows + 63u) / 64 || !v) {
        FF_TRAP();
        return;
    }
    __shared__ uint8_t tmp[64][132];
    const int t = threadIdx.x, row = blockIdx.x * 64, len = min(rows - row, 64);
    v += (static_cast<long long>(blockIdx.y) * rows + row) * 128;
    for (int i = 0; i < len; ++i)
        tmp[i][t] = v[i * 128 + t];
    __syncthreads();
    for (int i = t; i < 128 * len; i += 128)
        v[i] = tmp[i % len][i / len];
}

__device__ __forceinline__ void lowp_ldmatrix4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lowp_smem_u32(p)));
}

__device__ __forceinline__ int swizzle_128(int r, int s) {
    return r * 128 + ((s ^ (r & 7)) * 16);
}
__device__ __forceinline__ int swizzle_64(int r, int s) {
    return r * 64 + ((s ^ ((r >> 1) & 3)) * 16);
}

__device__ __forceinline__ void stage_fp8_89(char* b, const int8_t* k, const uint8_t* v, int len) {
    unsigned t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    if (len >= 64) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lowp_cp16(b + swizzle_128(t / 8, t % 8) + 2048 * i, k + (t + 128 * i) * 16, 16);
            lowp_cp16(b + 8192 + swizzle_64(t / 4, t % 4) + 2048 * i, v + (t + 128 * i) * 16, 16);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = t / 8 + 16 * i;
            lowp_cp16(b + swizzle_128(r, t % 8), r < len ? k + (t + 128 * i) * 16 : k, r < len ? 16 : 0);
        }
#pragma unroll 1
        for (int i = 0; i < 64; ++i)
            b[8192 + swizzle_64(t, i >> 4) + (i & 15)] = i < len ? v[t * len + i] : 0;
    }
    lowp_cp_commit();
}

__device__ __forceinline__ void attention_fp8_89(const int8_t* q, const float* qs, const int8_t* k, const float* ks,
                                                 const uint8_t* v, const float* vs, __nv_bfloat16* out, int rows,
                                                 int heads) {
    extern __shared__ __align__(16) char smem[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, sub = lane & 3;
    const int h = blockIdx.y, q0 = blockIdx.x * 64, qr = warp * 16 + g;
    const long long kv = static_cast<long long>(h) * rows;
    k += kv * 128;
    v += kv * 128;
    ks += kv;
    vs += kv;
    // Q, two K/V pairs, then one 64-float scale table for each of Q, K, V.
    static_assert(5 * kLowpQueries * kLowpDim + 3 * kLowpQueries * sizeof(float) == kLowpFp8Smem);
    float* scale = reinterpret_cast<float*>(smem + 40960);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = t / 8 + 16 * i;
        const long long idx = (static_cast<long long>(q0 + r) * heads + h) * 128;
        lowp_cp16(smem + swizzle_128(r, t % 8), q0 + r < rows ? q + idx + (t % 8) * 16 : q, q0 + r < rows ? 16 : 0);
    }
    if (t < 64) scale[t] = q0 + t < rows ? qs[(q0 + t) * heads + h] : 0.0f;
    stage_fp8_89(smem + 8192, k, v, rows);
    float acc[16][4] = {};
    float peak[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    for (int start = 0; start < rows; start += 64) {
        const int page = (start & 64) * 256;
        char* b = smem + 8192 + page;
        if (t < 64) {
            scale[64 + t] = start + t < rows ? ks[start + t] : 0.0f;
            scale[128 + t] = start + t < rows ? vs[start + t] : 0.0f;
        }
        lowp_cp_wait0();
        __syncthreads();
        const int next = start + 64;
        if (next < rows) stage_fp8_89(smem + 24576 - page, k + next * 128, v + next * 128, rows - next);
        float prob[8][4];
        unsigned tid_q;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_q));
        const int qlane = tid_q & 31;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int a[2][4] = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned x[4], y[4];
                lowp_ldmatrix4(x, smem + swizzle_128((tid_q >> 5) * 16 + (qlane & 15), 2 * j + qlane / 16));
                lowp_ldmatrix4(y, b + swizzle_128(p * 16 + (qlane & 7) + 8 * (qlane / 16), 2 * j + ((qlane >> 3) & 1)));
                mma_s8(a[0], x[0], x[1], x[2], x[3], y[0], y[1]);
                mma_s8(a[1], x[0], x[1], x[2], x[3], y[2], y[3]);
            }
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                const int n = p * 2 + z / 4, col = 8 * n + 2 * sub + (z & 1);
                const float f = float(a[z / 4][z % 4]) * scale[qr + (z & 2) * 4] * scale[64 + col] * kLowpAttnScale;
                prob[n][z % 4] = start + col < rows ? f : -INFINITY;
            }
        }
        float ps[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n)
                m = fmaxf(m, fmaxf(prob[n][2 * r], prob[n][2 * r + 1]));
            m = fmaxf(peak[r], group4(m, false));
            float s = 0, mx = 0;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                float& f = prob[n / 2][2 * r + (n & 1)];
                const float e = expf(f - m);
                s += e;
                f = e * scale[128 + 8 * (n / 2) + 2 * sub + (n & 1)];
                mx = fmaxf(mx, fabsf(f));
            }
            const float alpha = expf(peak[r] - m);
            peak[r] = m;
            sum[r] = fmaf(sum[r], alpha, group4(s, true));
            ps[r] = group4(mx, false) * (1.0f / 448.0f);
            const float inv = 1.0f / fmaxf(ps[r], 1.0e-12f);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                prob[n / 2][2 * r + (n & 1)] *= inv;
                acc[n][2 * r] *= alpha;
                acc[n][2 * r + 1] *= alpha;
            }
        }
        // Each four-lane group repacks two adjacent m16n8 results into four-key E4M3 words.
        unsigned packed[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float* a = prob[2 * j] + 2 * r;
                const float* d = prob[2 * j + 1] + 2 * r;
                unsigned pair = __nv_cvt_float2_to_fp8x2(make_float2(a[0], a[1]), __NV_SATFINITE, __NV_E4M3);
                pair |= unsigned(__nv_cvt_float2_to_fp8x2(make_float2(d[0], d[1]), __NV_SATFINITE, __NV_E4M3)) << 16;
                unsigned l = __shfl_sync(0xffffffffu, pair, (sub * 2) & 3, 4);
                unsigned u = __shfl_sync(0xffffffffu, pair, (sub * 2 + 1) & 3, 4);
                packed[j / 2][(j & 1) * 2 + r] = __byte_perm(l, u, sub < 2 ? 0x5410 : 0x7632);
            }
        }
        unsigned vlane;
        asm volatile("mov.u32 %0, %%laneid;" : "=r"(vlane));
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            float c[2][4] = {};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned y[4];
                lowp_ldmatrix4(y, b + 8192 +
                                      swizzle_64(p * 16 + (vlane & 7) + 8 * (vlane / 16), 2 * j + ((vlane >> 3) & 1)));
                const unsigned* x = packed[j];
                mma_e4m3(c[0], x[0], x[1], x[2], x[3], y[0], y[1]);
                mma_e4m3(c[1], x[0], x[1], x[2], x[3], y[2], y[3]);
            }
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                float& value = acc[2 * p + z / 4][z % 4];
                value = fmaf(c[z / 4][z % 4], ps[(z >> 1) & 1], value);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int row = q0 + qr + 8 * (z / 2);
            if (row < rows) {
                const float val = acc[n][z] / sum[z / 2];
                if (!isfinite(val) || sum[z / 2] == 0) FF_TRAP();
                out[(static_cast<long long>(row) * heads + h) * 128 + n * 8 + 2 * sub + (z & 1)] =
                    __float2bfloat16_rn(val);
            }
        }
    }
}
#endif

// V is [head, tile, 128, valid_keys] on sm_89 and [head, key, 128] otherwise.
extern "C" __global__ void __maxnreg__(160) attention_lowp_d128_fp8(const int8_t* q, const float* q_scale, const int8_t* k,
                                                    const float* k_scale, const uint8_t* v, const float* v_scale,
                                                    __nv_bfloat16* out, int rows, int heads) {
#if LOWP_FP8_BODY
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 || gridDim.y != heads ||
        rows <= 0 || heads <= 0 || q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
        q_scale == nullptr || k_scale == nullptr || v_scale == nullptr) {
        FF_TRAP();
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    attention_fp8_89(q, q_scale, k, k_scale, v, v_scale, out, rows, heads);
#else
    attention_lowp<false>(q, q_scale, k, k_scale, v, v_scale, out, nullptr, nullptr, nullptr, rows, heads);
#endif
#else
    (void)q;
    (void)q_scale;
    (void)k;
    (void)k_scale;
    (void)v;
    (void)v_scale;
    (void)out;
    (void)rows;
    (void)heads;
    FF_TRAP();
#endif
}

extern "C" __global__ void __maxnreg__(160) attention_lowp_d128_fp16(const int8_t* q, const float* q_scale, const int8_t* k,
                                                     const float* k_scale, const __nv_bfloat16* v,
                                                     __nv_bfloat16* out, const float* q_bar,
                                                     const __nv_bfloat16* k_bf16, const float* k_mean, int rows,
                                                     int heads) {
#if LOWP_FP16_BODY
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 || gridDim.y != heads ||
        rows <= 0 || heads <= 0 || q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
        q_scale == nullptr || k_scale == nullptr || q_bar == nullptr || k_bf16 == nullptr ||
        k_mean == nullptr) {
        FF_TRAP();
        return;
    }
    attention_lowp<true>(q, q_scale, k, k_scale, v, nullptr, out, q_bar, k_bf16, k_mean, rows, heads);
#else
    (void)q;
    (void)q_scale;
    (void)k;
    (void)k_scale;
    (void)v;
    (void)out;
    (void)q_bar;
    (void)k_bf16;
    (void)k_mean;
    (void)rows;
    (void)heads;
    FF_TRAP();
#endif
}

// 4 warps per head (32 channels each); double-buffered 16B loads, strict row-order FP32 sum.
// mean_out is 0 when mean_center is 0.
extern "C" __global__ void lowp_k_channel_mean(const __nv_bfloat16* k, float* mean_out, int rows, int heads,
                                                int mean_center) {
    if (blockDim.x != 32 || blockDim.y != 1 || blockDim.z != 1 || rows <= 0 || heads <= 0 ||
        gridDim.x != 4 || gridDim.y != static_cast<unsigned>(heads) || gridDim.z != 1 ||
        (mean_center != 0 && mean_center != 1) || k == nullptr || mean_out == nullptr ||
        (reinterpret_cast<uintptr_t>(k) & 15) != 0) {
        FF_TRAP();
        return;
    }
    const int ch0 = static_cast<int>(blockIdx.x) * 32;
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int channel = ch0 + tid;
    float mean = 0.0f;
    if (mean_center) {
        const __nv_bfloat16* head_base = k + (static_cast<long long>(head) * rows) * kLowpDim;
        float sum = 0.0f;
        int row = 0;
        if (rows >= 32) {
            __shared__ alignas(16) uint16_t smem[32][32];
            const int row_off = tid >> 2;
            const int vec_c = tid & 3;
            const __nv_bfloat16* row_ptr = head_base + static_cast<long long>(row_off) * kLowpDim + ch0;
            uint4 cur[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                cur[b] = reinterpret_cast<const uint4*>(row_ptr + static_cast<long long>(b * 8) * kLowpDim)[vec_c];
            }
            for (; row + 64 <= rows; row += 32) {
                const __nv_bfloat16* nxt_ptr = row_ptr + 32 * kLowpDim;
                uint4 nxt[4];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    nxt[b] = reinterpret_cast<const uint4*>(nxt_ptr + static_cast<long long>(b * 8) * kLowpDim)[vec_c];
                }
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    reinterpret_cast<uint4*>(smem[b * 8 + row_off])[vec_c] = cur[b];
                }
                __syncwarp();
                unsigned bad = 0;
#pragma unroll
                for (int r = 0; r < 32; ++r) {
                    const uint16_t bits = smem[r][tid];
                    bad |= ((bits & 0x7F80u) == 0x7F80u);
                    sum += __bfloat162float(__ushort_as_bfloat16(bits));
                }
                if (bad) FF_TRAP();
                __syncwarp();
                row_ptr = nxt_ptr;
#pragma unroll
                for (int b = 0; b < 4; ++b) cur[b] = nxt[b];
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                reinterpret_cast<uint4*>(smem[b * 8 + row_off])[vec_c] = cur[b];
            }
            __syncwarp();
            unsigned bad = 0;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const uint16_t bits = smem[r][tid];
                bad |= ((bits & 0x7F80u) == 0x7F80u);
                sum += __bfloat162float(__ushort_as_bfloat16(bits));
            }
            if (bad) FF_TRAP();
            row += 32;
        }
        const __nv_bfloat16* col_base = head_base + channel;
        for (; row < rows; ++row) {
            const float value = __bfloat162float(col_base[static_cast<long long>(row) * kLowpDim]);
            if (!isfinite(value)) FF_TRAP();
            sum += value;
        }
        mean = sum / static_cast<float>(rows);
    }
    if (!isfinite(mean)) FF_TRAP();
    mean_out[static_cast<long long>(head) * kLowpDim + channel] = mean;
}

// One block per 64-row tile and head. mean_out holds the full-sequence channel mean.
extern "C" __global__ void lowp_k_quantize_i8(const __nv_bfloat16* k, int8_t* dst, float* scale, float* mean_out,
                                               int rows, int heads, int mean_center) {
    const int tiles = rows > 0 ? rows / kLowpQueries + (rows % kLowpQueries != 0) : 0;
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 || rows <= 0 || heads <= 0 ||
        gridDim.x != static_cast<unsigned>(tiles) || gridDim.y != static_cast<unsigned>(heads) ||
        (mean_center != 0 && mean_center != 1) || k == nullptr || dst == nullptr || scale == nullptr ||
        mean_out == nullptr) {
        FF_TRAP();
        return;
    }
    const int tile = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int row0 = tile * kLowpQueries;
    if (row0 < 0 || row0 >= rows) {
        FF_TRAP();
        return;
    }
    const int tile_rows = min(kLowpQueries, rows - row0);
    const int channel = static_cast<int>(threadIdx.x);
    const float mean = mean_out[static_cast<long long>(head) * kLowpDim + channel];
    if (!isfinite(mean)) FF_TRAP();
    const __nv_bfloat16* base = k + (static_cast<long long>(head) * rows) * kLowpDim + channel;
    for (int local = 0; local < tile_rows; ++local) {
        const int row = row0 + local;
        const float value = __bfloat162float(base[static_cast<long long>(row) * kLowpDim]);
        if (!isfinite(value)) FF_TRAP();
        const float centered = value - mean;
        const float maximum = lowp_max_128(fabsf(centered));
        const float stored = maximum / 127.0f;
        if (channel == 0) scale[static_cast<long long>(head) * rows + row] = stored;
        const float divisor = fmaxf(stored, 1.0e-12f);
        float q = rintf(centered / divisor);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        dst[(static_cast<long long>(head) * rows + row) * kLowpDim + channel] = static_cast<int8_t>(q);
    }
}

// One block per 64-row tile and head. x is row-major [rows, heads, 128].
extern "C" __global__ void lowp_quantize_q_blockmean(const __nv_bfloat16* x, int8_t* dst, float* scale,
                                                      float* q_bar, int rows, int heads) {
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 || rows <= 0 ||
        heads <= 0 || gridDim.y != heads || x == nullptr || dst == nullptr || scale == nullptr ||
        q_bar == nullptr) {
        FF_TRAP();
        return;
    }
    const int tile = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int row0 = tile * kLowpQueries;
    if (row0 >= rows) {
        FF_TRAP();
        return;
    }
    const int tile_rows = min(kLowpQueries, rows - row0);
    __shared__ __align__(16) __nv_bfloat16 tile_q[kLowpQueries * kLowpDim];
    const int channel = threadIdx.x;
    for (int local = 0; local < tile_rows; ++local) {
        const int row = row0 + local;
        tile_q[local * kLowpDim + channel] =
            x[(static_cast<long long>(row) * heads + head) * kLowpDim + channel];
    }
    __syncthreads();
    lowp_quantize_centered_tile(tile_q, tile_rows, dst, scale,
                                 q_bar + (static_cast<long long>(tile) * heads + head) * kLowpDim, row0,
                                 heads, head);
}

// One warp per row-head. x and dst are contiguous 128-wide rows.
extern "C" __global__ void lowp_quantize_q_i8(const __nv_bfloat16* x, int8_t* dst, float* scale, int n_rows) {
    if (blockDim.x != 256 || blockDim.y != 1 || n_rows <= 0 || x == nullptr || dst == nullptr || scale == nullptr) {
        FF_TRAP();
        return;
    }
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_rows) return;
    lowp_store_i8_row(x + static_cast<long long>(row) * kLowpDim, dst + static_cast<long long>(row) * kLowpDim,
                       scale + row);
}

extern "C" __global__ void lowp_quantize_v_e4m3(const __nv_bfloat16* x, uint8_t* dst, float* scale, int n_rows) {
#if LOWP_FP8_BODY
    if (blockDim.x != 256 || blockDim.y != 1 || n_rows <= 0 || x == nullptr || dst == nullptr || scale == nullptr) {
        FF_TRAP();
        return;
    }
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_rows) return;
    lowp_store_e4m3_row(x + static_cast<long long>(row) * kLowpDim, dst + static_cast<long long>(row) * kLowpDim,
                         scale + row);
#else
    (void)x;
    (void)dst;
    (void)scale;
    (void)n_rows;
    FF_TRAP();
#endif
}
