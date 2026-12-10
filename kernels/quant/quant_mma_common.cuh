// Tiled mma.sync with the weights decoded in registers from staged codes. The weights are the MMA's A
// operand (16 rows of N a tile), the activations its B operand (8 rows of M); a CTA of 256 threads holds a
// tile of BM activation rows in stages of 32 columns. K is a multiple of 16. Two forms, each carrying the
// fragment mapping inline: mma_bf16, BF16 m16n8k16 on sm_80 and later; mma_f16_table, F16 m16n8k8 on sm_75.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace quant_mma {

constexpr int THREADS = 256;
constexpr int BN = 128;
constexpr int BK = 32;
// A stage's 32 columns of activations and 8 of padding: 80 bytes a row, so the 8 rows of an ldmatrix
// address 8 distinct 16-byte units of a bank group.
constexpr int X_PITCH = 40;

// The two 16-byte halves of a code row are swapped in every fourth row, so the code reads of one kind
// in a warp hit distinct banks.
__device__ __forceinline__ int row_swizzle(int r) {
    return ((r >> 2) & 1) << 4;
}
__device__ __forceinline__ int code_offset(int r, int c) {
    return c ^ row_swizzle(r);
}

// mma_bf16: a tile of BM rows by 128 columns, two shared stages of 32 columns filled by cp.async. A warp
// holds 64 rows by 16 x N_SUB columns, N_SUB = 128 / (16 x WARP_N). `Decode` turns two staged codes and
// the scale of their row into a packed pair of BF16 weights.
// Grid: ceil(m / BM) * ceil(n / 128), block: 256. Tile t holds rows (t % tiles_m) * BM and columns
// (t / tiles_m) * 128. y is [m, n] with row stride n, x is [m, k] with row stride k, w is [n, k].
template <int BM, int WARP_M, int WARP_N, typename Scale, typename Decode>
__device__ __forceinline__ void mma_bf16(
        const uint8_t* __restrict__ w,
        const Scale* __restrict__ scales,
        const __nv_bfloat16* __restrict__ x,
        __nv_bfloat16* __restrict__ y,
        int m,
        int n,
        int k,
        Decode decode) {
    const uint64_t tiles_m = (uint64_t(m) + uint64_t(BM) - 1) / uint64_t(BM);
    const uint64_t tiles_n = (uint64_t(n) + uint64_t(BN) - 1) / uint64_t(BN);
    if (m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0 || blockDim.x != THREADS ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        uint64_t(gridDim.x) != tiles_m * tiles_n ||
        (reinterpret_cast<uintptr_t>(w) & 15) || (reinterpret_cast<uintptr_t>(x) & 15) ||
        (reinterpret_cast<uintptr_t>(y) & 15)) {
        __trap();
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int N_SUB = BN / (16 * WARP_N);
    constexpr int X_CHUNKS = BM * 4 / THREADS;
    struct Stage {
        __nv_bfloat16 x[BM][X_PITCH];
        uint8_t codes[BN][BK];
    };
    __shared__ __align__(16) union {
        Stage pipe[2];
        uint16_t epilogue[BM][BN + 8];
    } smem;
    __shared__ Scale scale_smem[BN];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp / WARP_N;
    const int warp_n = warp % WARP_N;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int m0 = int(uint64_t(blockIdx.x) % tiles_m) * BM;
    const int n0 = int(uint64_t(blockIdx.x) / tiles_m) * BN;
    const int m_valid = (m - m0 < BM) ? (m - m0) : BM;
    const int n_valid = (n - n0 < BN) ? (n - n0) : BN;
    const uint8_t* w_base = w + uint64_t(n0) * uint64_t(k);
    const __nv_bfloat16* x_base = x + uint64_t(m0) * uint64_t(k);
    if (tid < BN) {
        scale_smem[tid] = (tid < n_valid) ? scales[n0 + tid] : Scale();
    }

    auto stage_tile = [&](int stage, int k0) {
        #pragma unroll
        for (int i = 0; i < X_CHUNKS; ++i) {
            const int c = tid + i * THREADS;
            const int r = c >> 2;
            const int chunk = c & 3;
            const bool live = r < m_valid && (k0 + chunk * 8) < k;
            const __nv_bfloat16* src =
                live ? (x_base + uint64_t(r) * uint64_t(k) + uint64_t(k0 + chunk * 8)) : x;
            const unsigned dst =
                (unsigned)__cvta_generic_to_shared(&smem.pipe[stage].x[r][chunk * 8]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(live ? 16 : 0) : "memory");
        }
        {
            const int r = tid >> 1;
            const int half = tid & 1;
            const bool live = r < n_valid && (k0 + half * 16) < k;
            const uint8_t* src =
                live ? (w_base + uint64_t(r) * uint64_t(k) + uint64_t(k0 + half * 16)) : w;
            const unsigned dst =
                (unsigned)__cvta_generic_to_shared(&smem.pipe[stage].codes[r][code_offset(r, half * 16)]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(live ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float accum[N_SUB][8][4] = {};
    // `k_steps` is 2, or 1 for a last stage of 16 columns.
    auto consume_stage = [&](int stage, int k_steps) {
        for (int step = 0; step < k_steps; ++step) {
            const int o = step * 16 + tig * 2;
            uint32_t a[N_SUB][4];
            #pragma unroll
            for (int ns = 0; ns < N_SUB; ++ns) {
                const int r0 = warp_n * (16 * N_SUB) + ns * 16 + group;
                const int r1 = r0 + 8;
                const uint8_t* row0 = smem.pipe[stage].codes[r0];
                const uint8_t* row1 = smem.pipe[stage].codes[r1];
                const uint16_t c00 = *reinterpret_cast<const uint16_t*>(row0 + code_offset(r0, o));
                const uint16_t c01 =
                    *reinterpret_cast<const uint16_t*>(row0 + code_offset(r0, o + 8));
                const uint16_t c10 = *reinterpret_cast<const uint16_t*>(row1 + code_offset(r1, o));
                const uint16_t c11 =
                    *reinterpret_cast<const uint16_t*>(row1 + code_offset(r1, o + 8));
                a[ns][0] = decode(c00, scale_smem[r0]);
                a[ns][1] = decode(c10, scale_smem[r1]);
                a[ns][2] = decode(c01, scale_smem[r0]);
                a[ns][3] = decode(c11, scale_smem[r1]);
            }
            #pragma unroll
            for (int ms = 0; ms < 8; ++ms) {
                unsigned b0, b1;
                const int x_row = warp_m * 64 + ms * 8 + (lane & 7);
                const int x_col = step * 16 + ((lane >> 3) & 1) * 8;
                const unsigned addr =
                    (unsigned)__cvta_generic_to_shared(&smem.pipe[stage].x[x_row][x_col]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(addr));
                #pragma unroll
                for (int ns = 0; ns < N_SUB; ++ns) {
                    float* d = accum[ns][ms];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                        : "r"(a[ns][0]), "r"(a[ns][1]), "r"(a[ns][2]), "r"(a[ns][3]),
                          "r"(b0), "r"(b1));
                }
            }
        }
    };

    stage_tile(0, 0);
    for (int k0 = 0, stage = 0; k0 < k; k0 += BK, stage ^= 1) {
        if (k0 + BK < k) {
            stage_tile(stage ^ 1, k0 + BK);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        consume_stage(stage, (k - k0 >= BK) ? 2 : 1);
        __syncthreads();
    }

    // The accumulators pass through shared memory, which turns the MMA's fragment layout into rows of
    // the output.
    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
        const int base_n = warp_n * (16 * N_SUB) + ns * 16 + group;
        #pragma unroll
        for (int ms = 0; ms < 8; ++ms) {
            const int base_m = warp_m * 64 + ms * 8 + tig * 2;
            smem.epilogue[base_m + 0][base_n + 0] =
                __bfloat16_as_ushort(__float2bfloat16_rn(accum[ns][ms][0]));
            smem.epilogue[base_m + 1][base_n + 0] =
                __bfloat16_as_ushort(__float2bfloat16_rn(accum[ns][ms][1]));
            smem.epilogue[base_m + 0][base_n + 8] =
                __bfloat16_as_ushort(__float2bfloat16_rn(accum[ns][ms][2]));
            smem.epilogue[base_m + 1][base_n + 8] =
                __bfloat16_as_ushort(__float2bfloat16_rn(accum[ns][ms][3]));
        }
    }
    __syncthreads();
    if (n_valid == BN && (n & 7) == 0) {
        const int col8 = (tid & 15) * 8;
        for (int r = (tid >> 4); r < m_valid; r += 16) {
            const uint4 v = *reinterpret_cast<const uint4*>(&smem.epilogue[r][col8]);
            *reinterpret_cast<uint4*>(y + uint64_t(m0 + r) * uint64_t(n) + uint64_t(n0 + col8)) = v;
        }
    } else {
        const int col = tid & 127;
        for (int r = (tid >> 7); r < m_valid; r += 2) {
            if (col < n_valid) {
                y[uint64_t(m0 + r) * uint64_t(n) + uint64_t(n0 + col)] =
                    __ushort_as_bfloat16(smem.epilogue[r][col]);
            }
        }
    }
#else
    __trap();
#endif
}


// The dynamic shared memory of mma_f16_table: the tables of BN output rows, then the larger of its two
// stages and its epilogue tile.
template <int BM, int BN>
__host__ __device__ constexpr int mma_f16_table_bytes() {
    constexpr int STAGES_BYTES = 2 * (BM * X_PITCH * 2 + BN * BK);
    constexpr int EPILOGUE_BYTES = BM * (BN + 8) * 2;
    return BN * 256 * 2 + (STAGES_BYTES > EPILOGUE_BYTES ? STAGES_BYTES : EPILOGUE_BYTES);
}

// A pair of staged codes as a packed pair of weight words from an output row's 256-entry table.
__device__ __forceinline__ uint32_t table_pair(const unsigned short* row_table, uint16_t codes) {
    return uint32_t(row_table[codes & 255u]) | (uint32_t(row_table[codes >> 8]) << 16);
}

// mma_f16_table, sm_75: F16 inputs and F32 accumulation through m16n8k8, two instructions a k16 step
// (m16n8k16 needs sm_80). The activations and the output are the device's stored half; `to_bits` stores an
// accumulator as its 16-bit word. The weights come from a table of 256 entries an output row that
// `make_entry` fills from a code and the row's scale, built once a CTA in dynamic shared memory. A stage
// is loaded into registers, stored to shared memory, and consumed while the next one loads. A warp holds
// 64 rows by 16 x N_SUB columns, N_SUB = BN / (16 * WARP_N). Grid: ceil(m / BM) * ceil(n / BN), block:
// 256, dynamic shared memory mma_f16_table_bytes<BM, BN>().
template <int BM, int BN, int WARP_M, int WARP_N, typename MakeEntry, typename ToBits>
__device__ __forceinline__ void mma_f16_table(
        const uint8_t* __restrict__ w,
        const __nv_bfloat16* __restrict__ scales,
        const __half* __restrict__ x,
        __half* __restrict__ y,
        int m,
        int n,
        int k,
        MakeEntry make_entry,
        ToBits to_bits) {
    constexpr int N_SUB = BN / (16 * WARP_N);
    constexpr int X_CHUNKS = BM * 4 / THREADS;
    static_assert(WARP_M * WARP_N == THREADS / 32 && BM == 64 * WARP_M, "mma_f16_table warp tile");
    const uint64_t tiles_m = (uint64_t(m) + uint64_t(BM) - 1) / uint64_t(BM);
    const uint64_t tiles_n = (uint64_t(n) + uint64_t(BN) - 1) / uint64_t(BN);
    if (m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0 || blockDim.x != THREADS ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        uint64_t(gridDim.x) != tiles_m * tiles_n ||
        (reinterpret_cast<uintptr_t>(w) & 15) || (reinterpret_cast<uintptr_t>(x) & 15) ||
        (reinterpret_cast<uintptr_t>(y) & 15)) {
        __trap();
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    constexpr int TABLE_BYTES = BN * 256 * 2;
    extern __shared__ __align__(16) unsigned char shared[];
    unsigned dynamic_bytes;
    asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dynamic_bytes));
    if (dynamic_bytes < unsigned(mma_f16_table_bytes<BM, BN>())) {
        __trap();
        return;
    }
    unsigned short* tables = reinterpret_cast<unsigned short*>(shared);
    struct Stage {
        __half x[BM][X_PITCH];
        uint8_t codes[BN][BK];
    };
    union Tail {
        Stage stage[2];
        uint16_t epilogue[BM][BN + 8];
    };
    Tail& tail = *reinterpret_cast<Tail*>(shared + TABLE_BYTES);

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp / WARP_N;
    const int warp_n = warp % WARP_N;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int m0 = int(uint64_t(blockIdx.x) % tiles_m) * BM;
    const int n0 = int(uint64_t(blockIdx.x) / tiles_m) * BN;
    const int m_valid = (m - m0 < BM) ? (m - m0) : BM;
    const int n_valid = (n - n0 < BN) ? (n - n0) : BN;
    const uint8_t* w_base = w + uint64_t(n0) * uint64_t(k);
    const __half* x_base = x + uint64_t(m0) * uint64_t(k);
    // A thread's places in a stage: X_CHUNKS chunks of 8 activations, and, for the first 2 * BN threads,
    // one of 16 codes.
    int x_row[X_CHUNKS];
    int x_chunk[X_CHUNKS];
    #pragma unroll
    for (int i = 0; i < X_CHUNKS; ++i) {
        const int c = tid + i * THREADS;
        x_row[i] = c >> 2;
        x_chunk[i] = c & 3;
    }
    const int code_row = tid >> 1;
    const int code_half = tid & 1;

    // The tables: entry c of row r is the weight word of code c at the scale of the output row.
    for (int index = tid; index < BN * 256; index += THREADS) {
        const int r = index >> 8;
        const __nv_bfloat16 scale = (n0 + r < n) ? scales[n0 + r] : __nv_bfloat16();
        tables[index] = make_entry(uint8_t(index), scale);
    }

    uint4 x_next[X_CHUNKS];
    uint4 codes_next;
    auto load_stage = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < X_CHUNKS; ++i) {
            x_next[i] = make_uint4(0u, 0u, 0u, 0u);
            if (x_row[i] < m_valid && (k0 + x_chunk[i] * 8) < k) {
                x_next[i] = *reinterpret_cast<const uint4*>(
                    x_base + uint64_t(x_row[i]) * uint64_t(k) + uint64_t(k0 + x_chunk[i] * 8));
            }
        }
        codes_next = make_uint4(0u, 0u, 0u, 0u);
        if (code_row < n_valid && (k0 + code_half * 16) < k) {
            codes_next = *reinterpret_cast<const uint4*>(
                w_base + uint64_t(code_row) * uint64_t(k) + uint64_t(k0 + code_half * 16));
        }
    };
    auto store_stage = [&](int stage) {
        #pragma unroll
        for (int i = 0; i < X_CHUNKS; ++i) {
            *reinterpret_cast<uint4*>(&tail.stage[stage].x[x_row[i]][x_chunk[i] * 8]) = x_next[i];
        }
        if (code_row < BN) {
            *reinterpret_cast<uint4*>(&tail.stage[stage].codes[code_row][code_offset(code_row, code_half * 16)]) =
                codes_next;
        }
    };

    float accum[N_SUB][8][4] = {};
    // `k_steps` is 2, or 1 for a last stage of 16 columns. `a` holds, a k8 half and an output row of the
    // 16, the pair of weight words of the half's two columns.
    auto consume_stage = [&](int stage, int k_steps) {
        for (int step = 0; step < k_steps; ++step) {
            const int o = step * 16 + tig * 2;
            uint32_t a[N_SUB][2][2];
            #pragma unroll
            for (int ns = 0; ns < N_SUB; ++ns) {
                const int r0 = warp_n * (16 * N_SUB) + ns * 16 + group;
                const int r1 = r0 + 8;
                const uint8_t* row0 = tail.stage[stage].codes[r0];
                const uint8_t* row1 = tail.stage[stage].codes[r1];
                const uint16_t c00 = *reinterpret_cast<const uint16_t*>(row0 + code_offset(r0, o));
                const uint16_t c01 =
                    *reinterpret_cast<const uint16_t*>(row0 + code_offset(r0, o + 8));
                const uint16_t c10 = *reinterpret_cast<const uint16_t*>(row1 + code_offset(r1, o));
                const uint16_t c11 =
                    *reinterpret_cast<const uint16_t*>(row1 + code_offset(r1, o + 8));
                a[ns][0][0] = table_pair(tables + r0 * 256, c00);
                a[ns][0][1] = table_pair(tables + r1 * 256, c10);
                a[ns][1][0] = table_pair(tables + r0 * 256, c01);
                a[ns][1][1] = table_pair(tables + r1 * 256, c11);
            }
            #pragma unroll
            for (int ms = 0; ms < 8; ++ms) {
                unsigned b[2];
                const int row = warp_m * 64 + ms * 8 + (lane & 7);
                const int x_col = step * 16 + ((lane >> 3) & 1) * 8;
                const unsigned addr =
                    (unsigned)__cvta_generic_to_shared(&tail.stage[stage].x[row][x_col]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
                #pragma unroll
                for (int ns = 0; ns < N_SUB; ++ns) {
                    float* d = accum[ns][ms];
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                            : "r"(a[ns][half][0]), "r"(a[ns][half][1]), "r"(b[half]));
                    }
                }
            }
        }
    };

    load_stage(0);
    for (int k0 = 0, stage = 0; k0 < k; k0 += BK, stage ^= 1) {
        store_stage(stage);
        __syncthreads();
        if (k0 + BK < k) {
            load_stage(k0 + BK);
        }
        consume_stage(stage, (k - k0 >= BK) ? 2 : 1);
    }

    // The accumulators pass through shared memory, which turns the MMA's fragment layout into rows of
    // the output.
    __syncthreads();
    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
        const int base_n = warp_n * (16 * N_SUB) + ns * 16 + group;
        #pragma unroll
        for (int ms = 0; ms < 8; ++ms) {
            const int base_m = warp_m * 64 + ms * 8 + tig * 2;
            tail.epilogue[base_m + 0][base_n + 0] = to_bits(accum[ns][ms][0]);
            tail.epilogue[base_m + 1][base_n + 0] = to_bits(accum[ns][ms][1]);
            tail.epilogue[base_m + 0][base_n + 8] = to_bits(accum[ns][ms][2]);
            tail.epilogue[base_m + 1][base_n + 8] = to_bits(accum[ns][ms][3]);
        }
    }
    __syncthreads();
    constexpr int COLS8 = BN / 8;
    if (n_valid == BN && (n & 7) == 0) {
        const int col8 = (tid % COLS8) * 8;
        for (int r = tid / COLS8; r < m_valid; r += THREADS / COLS8) {
            const uint4 v = *reinterpret_cast<const uint4*>(&tail.epilogue[r][col8]);
            *reinterpret_cast<uint4*>(y + uint64_t(m0 + r) * uint64_t(n) + uint64_t(n0 + col8)) = v;
        }
    } else {
        const int col = tid % BN;
        for (int r = tid / BN; r < m_valid; r += THREADS / BN) {
            if (col < n_valid) {
                y[uint64_t(m0 + r) * uint64_t(n) + uint64_t(n0 + col)] =
                    __ushort_as_half(tail.epilogue[r][col]);
            }
        }
    }
#else
    __trap();
#endif
}

}  // namespace quant_mma
