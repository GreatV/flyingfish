#include "../attention/dsa_topk.cuh"
#include <cmath>

template<int Capacity>
__device__ void dsa_select_scores(const float* scores, const int* ids, int candidates,
                                  int keep, int* selected, float* values, float* margins) {
    if (keep <= 0 || keep > Capacity || candidates <= 0 || blockDim.x != 32 ||
        blockDim.y != 1 || blockDim.z != 1) { __trap(); return; }
    const unsigned lane = threadIdx.x;
    __shared__ DsaTopK<Capacity> heap;
    if (lane == 0) heap.size = 0;
    float rejected = -INFINITY;
    float cutoff = -INFINITY;
    int cutoff_id = -1;
    const size_t row = blockIdx.x;
    for (unsigned first = 0; first < unsigned(candidates); first += 32) {
        const unsigned candidate = first + lane;
        const size_t offset = row * candidates + candidate;
        const bool live = candidate < unsigned(candidates);
        const float score = live ? scores[offset] : -INFINITY;
        const int id = live ? ids[offset] : -1;
        if (__ballot_sync(FF_WARP_MASK, isnan(score) || score == INFINITY || id < -1)) {
            __trap(); return;
        }
        const bool valid = id >= 0 && score != -INFINITY;
        const bool offer = valid && dsa_topk_better(score, id, cutoff, cutoff_id);
        if (valid && !offer) rejected = fmaxf(rejected, score);
        unsigned pending = __ballot_sync(FF_WARP_MASK, offer);
        while (pending != 0) {
            const int source = __ffs(pending) - 1;
            const float value = __shfl_sync(FF_WARP_MASK, score, source);
            const int position = __shfl_sync(FF_WARP_MASK, id, source);
            if (lane == 0) dsa_topk_offer(&heap, keep, value, position, &rejected);
            pending &= pending - 1;
        }
        if (lane == 0 && heap.size == keep) {
            cutoff = heap.score[0];
            cutoff_id = heap.id[0];
        }
        cutoff = __shfl_sync(FF_WARP_MASK, cutoff, 0);
        cutoff_id = __shfl_sync(FF_WARP_MASK, cutoff_id, 0);
    }
    for (int shift = 16; shift > 0; shift >>= 1)
        rejected = fmaxf(rejected, __shfl_down_sync(FF_WARP_MASK, rejected, shift));
    if (lane != 0) return;
    int count = heap.size;
    for (int slot = count - 1; slot >= 0; --slot) {
        selected[row * keep + slot] = heap.id[0];
        values[row * keep + slot] = heap.score[0];
        dsa_topk_pop(&heap);
    }
    for (int slot = count; slot < keep; ++slot) {
        selected[row * keep + slot] = -1;
        values[row * keep + slot] = -INFINITY;
    }
    margins[row] = count > 0 && isfinite(rejected) ? values[row * keep + count - 1] - rejected : INFINITY;
}

extern "C" __global__ __launch_bounds__(32, 1)
void dsa_bounded_topk512(const float* scores, const int* ids, int candidates,
                         int keep, int* selected, float* values, float* margins) {
    dsa_select_scores<512>(scores, ids, candidates, keep, selected, values, margins);
}

extern "C" __global__ __launch_bounds__(32, 1)
void dsa_bounded_topk2048(const float* scores, const int* ids, int candidates,
                          int keep, int* selected, float* values, float* margins) {
    dsa_select_scores<2048>(scores, ids, candidates, keep, selected, values, margins);
}

namespace {
struct TopTwo {
    unsigned long long first, second;

    __device__ void merge(unsigned long long a, unsigned long long b) {
        if (a > first) {
            second = first > b ? first : b;
            first = a;
        } else if (a > second) {
            second = a;
        }
    }

    __device__ void reduce_warp() {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const auto a = __shfl_down_sync(FF_WARP_MASK, first, offset);
            const auto b = __shfl_down_sync(FF_WARP_MASK, second, offset);
            merge(a, b);
        }
    }
};
}

// Result words are the winning ID and the two original F32 scores. Bit 31 of the ID marks a nonfinite input.
extern "C" __global__ __launch_bounds__(256)
void finite_top_two_f32(const float* scores, unsigned* result, int count) {
    if (!scores || !result || count < 2 || blockDim.x != 256 || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1) {
        __trap(); return;
    }
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    TopTwo best = {};
    for (unsigned i = threadIdx.x; i < unsigned(count); i += 256) {
        const float score = scores[i];
        const unsigned bits = score == 0.0f ? 0u : __float_as_uint(score);
        const unsigned order = !isfinite(score) ? ~0u :
            (bits & 0x80000000u ? ~bits : bits ^ 0x80000000u);
        best.merge((static_cast<unsigned long long>(order) << 32) | ~i, 0);
    }
    best.reduce_warp();
    __shared__ TopTwo winners[8];
    if (lane == 0) winners[warp] = best;
    __syncthreads();
    if (warp != 0) return;
    best = lane < 8 ? winners[lane] : TopTwo{};
    best.reduce_warp();
    if (lane == 0) {
        const unsigned first = ~unsigned(best.first), second = ~unsigned(best.second);
        result[0] = first | (best.first >> 32 == ~0u ? 0x80000000u : 0u);
        result[1] = __float_as_uint(scores[first]);
        result[2] = __float_as_uint(scores[second]);
    }
}
