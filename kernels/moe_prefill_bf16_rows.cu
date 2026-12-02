#include <cuda_bf16.h>
#include <type_traits>

using bf16 = __nv_bfloat16;

template <class Out>
__device__ void lane16_rows4(const unsigned long long* table, int problems,
                             int first, int columns, int inner) {
    const int problem = first + blockIdx.z;
    if (blockDim.x != 256 || first < 0 || problem >= problems || columns < 1 || inner < 1) __trap();
    const int row = 4 * blockIdx.y;
    const int live = min(4, int(table[3 * problems + problem]) - row);
    const int column = blockIdx.x * 16 + threadIdx.x / 16;
    if (live <= 0 || column >= columns) return;
    const int lane = threadIdx.x % 16;
    const bf16* weights = reinterpret_cast<const bf16*>(table[problem]) + size_t(column) * inner;
    const bf16* x = reinterpret_cast<const bf16*>(table[problems + problem]) + size_t(row) * inner;
    auto* y = reinterpret_cast<Out*>(table[2 * problems + problem]) + size_t(row) * columns + column;
    float sum[4] = {};
    for (int k = lane; k < inner; k += 16) {
        const float w = __bfloat162float(weights[k]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (j < live) sum[j] = __fmaf_rn(__bfloat162float(x[size_t(j) * inner + k]), w, sum[j]);
    }
    const unsigned mask = 0xffffu << (threadIdx.x & 16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= live) break;
#pragma unroll
        for (int step = 1; step < 16; step *= 2)
            sum[j] = __fadd_rn(sum[j], __shfl_down_sync(mask, sum[j], step, 16));
        if (lane == 0) {
            if constexpr (std::is_same_v<Out, float>) y[size_t(j) * columns] = sum[j];
            else y[size_t(j) * columns] = __float2bfloat16_rn(sum[j]);
        }
    }
}

extern "C" __global__ void moe_lane16_bf16_rows4(const unsigned long long* table, int problems,
                                                 int first, int columns, int inner) {
    lane16_rows4<bf16>(table, problems, first, columns, inner);
}
extern "C" __global__ void moe_lane16_f32_rows4(const unsigned long long* table, int problems,
                                                int first, int columns, int inner) {
    lane16_rows4<float>(table, problems, first, columns, inner);
}
