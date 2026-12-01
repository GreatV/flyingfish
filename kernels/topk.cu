#include "dsa_topk.cuh"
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
