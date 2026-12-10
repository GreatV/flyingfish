#include <cuda_runtime.h>
#include <cmath>
#include <climits>

namespace {
struct Entry { float score; unsigned id; };
struct Pair { Entry first, second; };

__device__ __forceinline__ Pair empty_pair() {
    return {{-INFINITY, UINT_MAX}, {-INFINITY, UINT_MAX}};
}

__device__ __forceinline__ bool before(Entry a, Entry b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

__device__ __forceinline__ void offer(Pair& pair, Entry candidate) {
    if (before(candidate, pair.first)) {
        pair.second = pair.first;
        pair.first = candidate;
    } else if (before(candidate, pair.second)) {
        pair.second = candidate;
    }
}

__device__ __forceinline__ Pair warp_pair(Pair pair) {
    for (int stride = 16; stride; stride >>= 1) {
        const Entry a = {__shfl_down_sync(0xffffffffu, pair.first.score, stride),
                         __shfl_down_sync(0xffffffffu, pair.first.id, stride)};
        const Entry b = {__shfl_down_sync(0xffffffffu, pair.second.score, stride),
                         __shfl_down_sync(0xffffffffu, pair.second.id, stride)};
        if ((threadIdx.x & 31) < stride) { offer(pair, a); offer(pair, b); }
    }
    return pair;
}

// First ID bit 31 marks a value outside the requested range. UINT_MAX marks a nonfinite row.
__device__ __forceinline__ Pair block_pair(Pair pair, bool invalid, bool outside) {
    __shared__ Pair warps[8];
    pair = warp_pair(pair);
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = pair;
    const bool row_invalid = __syncthreads_or(invalid);
    const bool row_outside = __syncthreads_or(outside);
    if (threadIdx.x < 32) {
        pair = threadIdx.x < 8 ? warps[threadIdx.x] : empty_pair();
        pair = warp_pair(pair);
        if (row_invalid) pair.first.id = UINT_MAX;
        else if (row_outside) pair.first.id |= 0x80000000u;
    }
    return pair;
}

__device__ __forceinline__ uint2 decision(Pair pair) {
    return make_uint2(pair.first.id, __float_as_uint(__fsub_rn(pair.first.score, pair.second.score)));
}
}

extern "C" __global__ void top2_rows_f32(const float* logits, uint2* work, unsigned width, float limit) {
    const unsigned row = blockIdx.y;
    const float* values = logits + size_t(row) * width;
    bool invalid = false, outside = false;
    Pair pair = empty_pair();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
        const float value = values[i];
        invalid |= !isfinite(value);
        outside |= fabsf(value) > limit;
        offer(pair, {value, i});
    }
    pair = block_pair(pair, invalid, outside);
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) work[row] = decision(pair);
        else reinterpret_cast<Pair*>(work)[size_t(row) * gridDim.x + blockIdx.x] = pair;
    }
}

extern "C" __global__ void top2_rows_merge_f32(uint2* work, unsigned tiles) {
    const unsigned row = blockIdx.x;
    const Pair* parts = reinterpret_cast<const Pair*>(work) + size_t(row) * tiles;
    Pair pair = empty_pair();
    bool invalid = false, outside = false;
    for (unsigned i = threadIdx.x; i < tiles; i += blockDim.x) {
        Pair part = parts[i];
        invalid |= part.first.id == UINT_MAX;
        outside |= (part.first.id >> 31) != 0;
        part.first.id &= 0x7fffffffu;
        offer(pair, part.first);
        offer(pair, part.second);
    }
    pair = block_pair(pair, invalid, outside);
    if (threadIdx.x == 0) work[2 * size_t(gridDim.x) * tiles + row] = decision(pair);
}
