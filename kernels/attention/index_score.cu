#include "../quant/q38/q38_contract.cuh"

// One warp scores one compressed position. Stored Q/K are E2M1-per32/E8M0.
template<bool Candidates>
__device__ __forceinline__ void score_positions(
    const uint8_t* query, const uint8_t* query_scales,
    const uint8_t* keys, const uint8_t* key_scales,
    const __nv_bfloat16* weights, const Q38SequenceMeta* sequence,
    const uint32_t* committed, const int32_t* candidates, float* scores, int32_t* positions,
    int rows, int heads, int capacity, int score_columns, int ratio, float weight_scale) {
    q38_meta_guard(sequence);
    if (sequence->valid_rows > rows || *committed != uint32_t(sequence->key_count / ratio)
        || *committed > uint32_t(capacity)) __trap();
    const int tiles = (score_columns + 3) / 4;
    const int row = blockIdx.x / tiles;
    const int column = (blockIdx.x % tiles) * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (column >= score_columns) return;
    const int64_t output = int64_t(row) * score_columns + column;
    if (row >= sequence->valid_rows) {
        if (lane == 0) { scores[output] = -INFINITY; positions[output] = -1; }
        return;
    }
    int position = column;
    if constexpr (Candidates) {
        const int block = candidates[int64_t(row) * 2048 + column / 8];
        if (block < -1 || (block >= 0 && int64_t(block) * 8 >= capacity)) __trap();
        position = block < 0 ? -1 : block * 8 + column % 8;
    }
    if (position < 0 || position >= capacity
        || position >= (sequence->prefix + row + 1) / ratio) {
        if (lane == 0) { scores[output] = -INFINITY; positions[output] = -1; }
        return;
    }
#if !defined(__HIP__)
    auto fast_e8m0 = [](uint8_t code) -> float {
        const uint32_t bits = code == 0xffu ? 0x7fc00000u
                            : code == 0u    ? 0x00400000u
                                            : (uint32_t(code) << 23);
        return __uint_as_float(bits);
    };
    float key[4];
    {
        const uint8_t ks_lane = lane < 4 ? key_scales[int64_t(position) * 4 + lane] : 0u;
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            const uint8_t kb = lane < 16 ? keys[int64_t(position) * 64 + group * 16 + lane] : 0u;
            const uint8_t packed = uint8_t(__shfl_sync(FF_WARP_MASK, int(kb), lane >> 1));
            const uint8_t nibble = (lane & 1) ? (packed >> 4) : (packed & 15u);
            const uint8_t ksc = uint8_t(__shfl_sync(FF_WARP_MASK, int(ks_lane), group));
            key[group] = bround(__fmul_rn(e2m1_decode(nibble), fast_e8m0(ksc)));
            if (!isfinite(key[group])) __trap();
        }
    }
    float total = 0.0f;
    for (int head = 0; head < heads; ++head) {
        const int64_t qrow = int64_t(row) * heads + head;
        const uint8_t qs_lane = lane < 4 ? query_scales[qrow * 4 + lane] : 0u;
        float dot = 0.0f;
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            const uint8_t qb = lane < 16 ? query[qrow * 64 + group * 16 + lane] : 0u;
            const uint8_t packed = uint8_t(__shfl_sync(FF_WARP_MASK, int(qb), lane >> 1));
            const uint8_t nibble = (lane & 1) ? (packed >> 4) : (packed & 15u);
            const uint8_t qsc = uint8_t(__shfl_sync(FF_WARP_MASK, int(qs_lane), group));
            const float value = bround(__fmul_rn(e2m1_decode(nibble), fast_e8m0(qsc)));
            if (!isfinite(value)) __trap();
            dot = fmaf(value, key[group], dot);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            dot = __fadd_rn(dot, __shfl_down_sync(FF_WARP_MASK, dot, offset));
        if (lane == 0) {
            const float weight = bround(__fmul_rn(__bfloat162float(weights[qrow]), weight_scale));
            const float product = bround(__fmul_rn(fmaxf(bround(dot), 0.0f), weight));
            total = __fadd_rn(total, product);
        }
    }
#else
    float key[4];
#pragma unroll
    for (int group = 0; group < 4; ++group) {
        const int column = group * 32 + lane;
        const uint8_t packed = keys[int64_t(position) * 64 + column / 2];
        const uint8_t nibble = (column & 1) ? packed >> 4 : packed & 15;
        key[group] = bround(__fmul_rn(e2m1_decode(nibble),
            e8m0_decode(key_scales[int64_t(position) * 4 + group])));
        if (!isfinite(key[group])) __trap();
    }
    float total = 0.0f;
    for (int head = 0; head < heads; ++head) {
        const int64_t qrow = int64_t(row) * heads + head;
        float dot = 0.0f;
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            const int column = group * 32 + lane;
            const uint8_t packed = query[qrow * 64 + column / 2];
            const uint8_t nibble = (column & 1) ? packed >> 4 : packed & 15;
            const float value = bround(__fmul_rn(e2m1_decode(nibble),
                e8m0_decode(query_scales[qrow * 4 + group])));
            if (!isfinite(value)) __trap();
            dot = fmaf(value, key[group], dot);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            dot = __fadd_rn(dot, __shfl_down_sync(FF_WARP_MASK, dot, offset));
        if (lane == 0) {
            const float weight = bround(__fmul_rn(__bfloat162float(weights[qrow]), weight_scale));
            const float product = bround(__fmul_rn(fmaxf(bround(dot), 0.0f), weight));
            total = __fadd_rn(total, product);
        }
    }
#endif
    if (lane == 0) {
        if (!isfinite(total)) __trap();
        scores[output] = bround(total);
        positions[output] = position;
    }
}

#define SCORE_ENTRY(Name, Candidates) \
extern "C" __global__ void Name( \
    const uint8_t* query, const uint8_t* query_scales, const uint8_t* keys, const uint8_t* key_scales, \
    const __nv_bfloat16* weights, const Q38SequenceMeta* sequence, const uint32_t* committed, \
    const int32_t* candidates, float* scores, int32_t* positions, \
    int rows, int heads, int capacity, int score_columns, int ratio, float weight_scale) { \
    score_positions<Candidates>(query, query_scales, keys, key_scales, weights, sequence, \
        committed, candidates, scores, positions, rows, heads, capacity, score_columns, ratio, weight_scale); \
}
SCORE_ENTRY(index_score_fp4_128, false)
SCORE_ENTRY(index_score_fp4_128_candidates, true)
#undef SCORE_ENTRY

#if !defined(__HIP__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int IDX_BQ = 8;
constexpr int IDX_BK = 64;
constexpr int IDX_D = 128;
constexpr int IDX_THREADS = 128;

__device__ __forceinline__ unsigned idx_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void idx_ldmatrix_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(idx_smem_u32(p)));
}

__device__ __forceinline__ void idx_ldmatrix_x2(unsigned (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(idx_smem_u32(p)));
}

__device__ __forceinline__ void idx_ldmatrix_x1(unsigned& r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                 : "=r"(r)
                 : "r"(idx_smem_u32(p)));
}

__device__ __forceinline__ void idx_mma_bf16(float (&d)[4], const unsigned (&a)[4],
                                             const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                   "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void idx_mma_fp16(float (&d)[4], const unsigned (&a)[2],
                                             const unsigned (&b)[1]) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
}

__host__ __device__ constexpr bool idx_scale_overflows(
    uint8_t nibble, uint8_t scale) {
    return scale == 0xffu || (scale == 254u && (nibble & 7u) >= 4u)
        || (scale == 253u && (nibble & 7u) >= 6u);
}
static_assert(idx_scale_overflows(7, 254));
static_assert(!idx_scale_overflows(3, 254));
static_assert(idx_scale_overflows(6, 253));
static_assert(!idx_scale_overflows(5, 253));
static_assert(!idx_scale_overflows(7, 252));
static_assert(idx_scale_overflows(0, 0xff));

template <bool BF16, typename T>
__device__ __forceinline__ T idx_stored_value(uint8_t packed, uint8_t scale, int dimension) {
    const uint8_t nibble = (dimension & 1) ? packed >> 4 : packed & 15;
    if (idx_scale_overflows(nibble, scale)) __trap();
    if constexpr (BF16) {
        return __float2bfloat16_rn(e2m1_decode(nibble));
    } else {
        return __float2half(e2m1_decode(nibble));
    }
}

template <bool Candidates, bool BF16, typename T>
__device__ __forceinline__ void score_positions_tensor(
    const uint8_t* query, const uint8_t* query_scales,
    const uint8_t* keys, const uint8_t* key_scales,
    const __nv_bfloat16* weights, const Q38SequenceMeta* sequence,
    const uint32_t* committed, const int32_t* candidates, float* scores, int32_t* positions,
    int rows, int heads, int capacity, int score_columns, int ratio, float weight_scale) {
    q38_meta_guard(sequence);
    if (blockDim.x != IDX_THREADS || sequence->valid_rows > rows
        || *committed != uint32_t(sequence->key_count / ratio)
        || *committed > uint32_t(capacity)) __trap();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int part = lane & 3;
    const int column_tiles = (score_columns - 1) / IDX_BK + 1;
    const int column_tile = blockIdx.x % column_tiles;
    const int row_group = blockIdx.x / column_tiles;
    const int row_base = Candidates ? row_group : row_group * IDX_BQ;
    const int row_count = Candidates ? 1 : min(IDX_BQ, rows - row_base);
    int row_bucket = 1;
    while (row_bucket < row_count) row_bucket <<= 1;
    const int heads_per_row = IDX_BQ / row_bucket;

    __shared__ __align__(16) T k_tile[IDX_BK * IDX_D];
    __shared__ __align__(16) T q_tile[IDX_BQ * IDX_D];
    __shared__ __align__(16) __nv_bfloat16 weight_tile[IDX_BQ];
    __shared__ uint8_t k_scale_tile[IDX_BK * 4];
    __shared__ uint8_t q_scale_tile[IDX_BQ * 4];

    bool tile_visible;
    if constexpr (Candidates) {
        unsigned visible_mask = 0;
        if (row_base < sequence->valid_rows && lane < 8) {
            const int block = column_tile * 8 + lane;
            const int value = candidates[int64_t(row_base) * 2048 + block];
            if (value < -1 || (value >= 0 && int64_t(value) * 8 >= capacity)) __trap();
            const int visible = (sequence->prefix + row_base + 1) / ratio;
            if (value >= 0 && int64_t(value) * 8 < visible) visible_mask = 1u << lane;
        }
        visible_mask = __ballot_sync(FF_WARP_MASK, visible_mask != 0u);
        tile_visible = visible_mask != 0u;
    } else {
        const int last_row = min(row_base + row_count, sequence->valid_rows) - 1;
        const int visible = last_row >= row_base
            ? (sequence->prefix + last_row + 1) / ratio : 0;
        tile_visible = column_tile * IDX_BK < visible;
    }
    if (!tile_visible) {
        for (int c = 0; c < 4; ++c) {
            if (heads_per_row > 1 && (c & 1)) continue;
            if (heads_per_row == 4 && (part & 1) != 0) continue;
            if (heads_per_row == 8 && part != 0) continue;
            const int n = part * 2 + (c & 1);
            const int local_row = n / heads_per_row;
            const int row = row_base + local_row;
            const int column = column_tile * IDX_BK + warp * 16 + group + (c >= 2 ? 8 : 0);
            if (local_row >= row_count || column >= score_columns) continue;
            const int64_t output = int64_t(row) * score_columns + column;
            scores[output] = -INFINITY;
            positions[output] = -1;
        }
        return;
    }

    for (int i = tid; i < IDX_BK * IDX_D; i += IDX_THREADS) {
        const int key_row = i / IDX_D;
        const int dimension = i % IDX_D;
        const int column = column_tile * IDX_BK + key_row;
        int position = column;
        bool valid = column < score_columns;
        if constexpr (Candidates) {
            if (valid && row_base < sequence->valid_rows) {
                const int block = candidates[int64_t(row_base) * 2048 + column / 8];
                position = block < 0 ? -1 : block * 8 + column % 8;
                valid = valid && position >= 0 && position < capacity
                    && position < (sequence->prefix + row_base + 1) / ratio;
            } else {
                position = -1;
                valid = false;
            }
        } else {
            const int last_row = min(row_base + row_count, sequence->valid_rows) - 1;
            const int visible = last_row >= row_base
                ? (sequence->prefix + last_row + 1) / ratio : 0;
            valid = valid && column < visible;
        }
        T value = T();
        uint8_t scale = 127;
        if (valid) {
            const uint8_t packed = keys[int64_t(position) * 64 + dimension / 2];
            scale = key_scales[int64_t(position) * 4 + dimension / 32];
            value = idx_stored_value<BF16, T>(packed, scale, dimension);
        }
        if ((dimension & 31) == 0) k_scale_tile[key_row * 4 + dimension / 32] = scale;
        k_tile[i] = value;
    }
    __syncthreads();

    float row_accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int head_base = 0; head_base < heads; head_base += heads_per_row) {
        for (int i = tid; i < IDX_BQ * IDX_D; i += IDX_THREADS) {
            const int n = i / IDX_D;
            const int dimension = i % IDX_D;
            const int local_row = n / heads_per_row;
            const int head = head_base + n % heads_per_row;
            const int row = row_base + local_row;
            const bool valid = local_row < row_count && head < heads
                && row < sequence->valid_rows;
            T value = T();
            uint8_t scale = 127;
            if (valid) {
                const int64_t qrow = int64_t(row) * heads + head;
                const uint8_t packed = query[qrow * 64 + dimension / 2];
                scale = query_scales[qrow * 4 + dimension / 32];
                value = idx_stored_value<BF16, T>(packed, scale, dimension);
            }
            if ((dimension & 31) == 0) q_scale_tile[n * 4 + dimension / 32] = scale;
            q_tile[i] = value;
        }
        if (tid < IDX_BQ) {
            const int local_row = tid / heads_per_row;
            const int head = head_base + tid % heads_per_row;
            const int row = row_base + local_row;
            const bool valid = local_row < row_count && head < heads
                && row < sequence->valid_rows;
            weight_tile[tid] = valid
                ? __float2bfloat16_rn(__fmul_rn(
                      __bfloat162float(weights[int64_t(row) * heads + head]), weight_scale))
                : __float2bfloat16_rn(0.0f);
        }
        __syncthreads();

        // The running sum and its Neumaier correction share the same scale exponent.
        int max_exponent[4] = {0, 0, 0, 0};
        float total_dot[4] = {};
        float correction[4] = {};
        for (int scale_group = 0; scale_group < 4; ++scale_group) {
            float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (BF16) {
                for (int step = 0; step < 2; ++step) {
                    const int inner = scale_group * 32 + step * 16;
                    unsigned a[4];
                    unsigned b[2];
                    idx_ldmatrix_x4(a, k_tile + (warp * 16 + (lane & 15)) * IDX_D
                                            + inner + (lane >> 4) * 8);
                    idx_ldmatrix_x2(b, q_tile + (lane & 7) * IDX_D
                                            + inner + ((lane >> 3) & 1) * 8);
                    idx_mma_bf16(dot, a, b);
                }
            } else {
                for (int step = 0; step < 4; ++step) {
                    const int inner = scale_group * 32 + step * 8;
                    unsigned a[2];
                    unsigned b[1];
                    idx_ldmatrix_x2(a, k_tile + (warp * 16 + (lane & 15)) * IDX_D + inner);
                    idx_ldmatrix_x1(b[0], q_tile + (lane & 7) * IDX_D + inner);
                    idx_mma_fp16(dot, a, b);
                }
            }
            for (int c = 0; c < 4; ++c) {
                if (dot[c] == 0.0f) continue;
                const int n = part * 2 + (c & 1);
                const int key = warp * 16 + group + (c >= 2 ? 8 : 0);
                const int exponent = int(q_scale_tile[n * 4 + scale_group])
                    + int(k_scale_tile[key * 4 + scale_group]) - 254;
                if ((total_dot[c] == 0.0f && correction[c] == 0.0f) || exponent > max_exponent[c]) {
                    const int shift = max_exponent[c] - exponent;
                    total_dot[c] = ldexpf(total_dot[c], shift);
                    correction[c] = ldexpf(correction[c], shift);
                    max_exponent[c] = exponent;
                }
                const float a = total_dot[c];
                const float b = ldexpf(dot[c], exponent - max_exponent[c]);
                const float sum = __fadd_rn(a, b);
                const float error = fabsf(a) >= fabsf(b)
                    ? __fadd_rn(__fsub_rn(a, sum), b)
                    : __fadd_rn(__fsub_rn(b, sum), a);
                correction[c] = __fadd_rn(correction[c], error);
                total_dot[c] = sum;
            }
        }
        float dot[4];
        for (int c = 0; c < 4; ++c) {
            dot[c] = ldexpf(__fadd_rn(total_dot[c], correction[c]), max_exponent[c]);
        }

        float contribution[4];
        for (int c = 0; c < 4; ++c) {
            const int n = part * 2 + (c & 1);
            const float weight = __bfloat162float(weight_tile[n]);
            const float positive = fmaxf(bround(dot[c]), 0.0f);
            contribution[c] = bround(__fmul_rn(positive, weight));
        }
        if (heads_per_row == 1) {
            for (int c = 0; c < 4; ++c) row_accum[c] = __fadd_rn(row_accum[c], contribution[c]);
        } else if (heads_per_row == 2) {
            const float first = __fadd_rn(contribution[0], contribution[1]);
            const float second = __fadd_rn(contribution[2], contribution[3]);
            row_accum[0] = __fadd_rn(row_accum[0], first);
            row_accum[1] = __fadd_rn(row_accum[1], first);
            row_accum[2] = __fadd_rn(row_accum[2], second);
            row_accum[3] = __fadd_rn(row_accum[3], second);
        } else if (heads_per_row == 4) {
            const float first = __fadd_rn(contribution[0], contribution[1]);
            const float second = __fadd_rn(contribution[2], contribution[3]);
            const float first_pair = __fadd_rn(first, __shfl_xor_sync(FF_WARP_MASK, first, 1));
            const float second_pair = __fadd_rn(second, __shfl_xor_sync(FF_WARP_MASK, second, 1));
            for (int c = 0; c < 4; ++c) {
                row_accum[c] = __fadd_rn(row_accum[c], c < 2 ? first_pair : second_pair);
            }
        } else {
            const float first = __fadd_rn(contribution[0], contribution[1]);
            const float second = __fadd_rn(contribution[2], contribution[3]);
            const float first_pair = __fadd_rn(first, __shfl_xor_sync(FF_WARP_MASK, first, 1));
            const float second_pair = __fadd_rn(second, __shfl_xor_sync(FF_WARP_MASK, second, 1));
            const float first_sum = __fadd_rn(
                first_pair, __shfl_xor_sync(FF_WARP_MASK, first_pair, 2));
            const float second_sum = __fadd_rn(
                second_pair, __shfl_xor_sync(FF_WARP_MASK, second_pair, 2));
            for (int c = 0; c < 4; ++c) {
                row_accum[c] = __fadd_rn(row_accum[c], c < 2 ? first_sum : second_sum);
            }
        }
        __syncthreads();
    }

    for (int c = 0; c < 4; ++c) {
        if (heads_per_row > 1 && (c & 1)) continue;
        if (heads_per_row == 4 && (part & 1) != 0) continue;
        if (heads_per_row == 8 && part != 0) continue;
        const int n = part * 2 + (c & 1);
        const int local_row = n / heads_per_row;
        const int row = row_base + local_row;
        const int column = column_tile * IDX_BK + warp * 16 + group + (c >= 2 ? 8 : 0);
        if (local_row >= row_count || column >= score_columns) continue;
        const int64_t output = int64_t(row) * score_columns + column;
        int position = column;
        bool valid = row < sequence->valid_rows;
        if constexpr (Candidates) {
            if (row < sequence->valid_rows) {
                const int block = candidates[int64_t(row) * 2048 + column / 8];
                position = block < 0 ? -1 : block * 8 + column % 8;
                valid = valid && position >= 0 && position < capacity;
            } else {
                position = -1;
                valid = false;
            }
        }
        valid = valid && position >= 0 && position < capacity
            && position < (sequence->prefix + row + 1) / ratio;
        if (!valid) {
            scores[output] = -INFINITY;
            positions[output] = -1;
        } else {
            if (!isfinite(row_accum[c])) __trap();
            scores[output] = bround(row_accum[c]);
            positions[output] = position;
        }
    }
}

#define SCORE_TENSOR_ENTRY(Name, Candidates, BF16, T) \
extern "C" __global__ __launch_bounds__(IDX_THREADS, 8) void Name( \
    const uint8_t* query, const uint8_t* query_scales, const uint8_t* keys, const uint8_t* key_scales, \
    const __nv_bfloat16* weights, const Q38SequenceMeta* sequence, const uint32_t* committed, \
    const int32_t* candidates, float* scores, int32_t* positions, \
    int rows, int heads, int capacity, int score_columns, int ratio, float weight_scale) { \
    score_positions_tensor<Candidates, BF16, T>(query, query_scales, keys, key_scales, weights, \
        sequence, committed, candidates, scores, positions, rows, heads, capacity, score_columns, \
        ratio, weight_scale); \
}
#if __CUDA_ARCH__ >= 800
SCORE_TENSOR_ENTRY(index_score_fp4_128_tensor_bf16, false, true, __nv_bfloat16)
SCORE_TENSOR_ENTRY(index_score_fp4_128_candidates_tensor_bf16, true, true, __nv_bfloat16)
#elif __CUDA_ARCH__ == 750
SCORE_TENSOR_ENTRY(index_score_fp4_128_tensor_fp16, false, false, __half)
SCORE_TENSOR_ENTRY(index_score_fp4_128_candidates_tensor_fp16, true, false, __half)
#endif
#undef SCORE_TENSOR_ENTRY
#endif

// The newest reachable block is excluded here and appended after the bounded 2047 selection.
extern "C" __global__ void index_block_scores(
    const float* scores, float* blocks, int32_t* ids, const Q38SequenceMeta* sequence,
    int rows, int capacity, int ratio) {
    q38_meta_guard(sequence);
    if (sequence->valid_rows > rows || sequence->key_count / ratio > capacity) __trap();
    const int block_count = (capacity + 7) / 8;
    const int64_t item = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (item >= int64_t(rows) * block_count) return;
    const int row = item / block_count, block = item % block_count;
    const int visible = row < sequence->valid_rows ? (sequence->prefix + row + 1) / ratio : 0;
    const int newest = visible ? (visible - 1) / 8 : -1;
    float best = -INFINITY;
    if (block != newest) {
#pragma unroll
        for (int offset = 0; offset < 8; ++offset) {
            const int position = block * 8 + offset;
            if (position < visible) {
                const float value = scores[int64_t(row) * capacity + position];
                if (isnan(value) || value == INFINITY) __trap();
                best = fmaxf(best, value);
            }
        }
    }
    blocks[item] = best;
    ids[item] = best == -INFINITY ? -1 : block;
}

extern "C" __global__ void index_block_publish(
    const int32_t* selected, int32_t* candidates, const Q38SequenceMeta* sequence,
    int rows, int ratio) {
    q38_meta_guard(sequence);
    if (sequence->valid_rows > rows) __trap();
    const int64_t item = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (item >= int64_t(rows) * 2048) return;
    const int row = item / 2048, column = item % 2048;
    if (column < 2047) candidates[item] = selected[int64_t(row) * 2047 + column];
    else {
        const int visible = row < sequence->valid_rows ? (sequence->prefix + row + 1) / ratio : 0;
        candidates[item] = visible ? (visible - 1) / 8 : -1;
    }
}

extern "C" __global__ void index_position_order(const int32_t* input, int32_t* output) {
    __shared__ int32_t order[512];
    const int64_t base = int64_t(blockIdx.x) * 512;
    for (int i = threadIdx.x; i < 512; i += 256) {
        const int value = input[base + i];
        if (value < -1) __trap();
        order[i] = value < 0 ? INT32_MAX : value;
    }
    __syncthreads();
    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size / 2; stride; stride >>= 1) {
            for (int i = threadIdx.x; i < 512; i += 256) {
                const int other = i ^ stride;
                if (other > i && ((order[i] > order[other]) == ((i & size) == 0))) {
                    const int value = order[i]; order[i] = order[other]; order[other] = value;
                }
            }
            __syncthreads();
        }
    }
    for (int i = threadIdx.x; i < 512; i += 256)
        output[base + i] = order[i] == INT32_MAX ? -1 : order[i];
}
