#define FF_NVFP4_SHARED_STRIPE
#include "nvfp4_linear.cu"

template <bool FourAccumulators>
__device__ __forceinline__ void nvfp4_tail_panel(
        const uint8_t* codes, const uint8_t* scales, const uint32_t* activation,
        float gain, unsigned pairs, unsigned lane, float (&acc)[4]) {
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned p = FourAccumulators ? 16 * lane + i : lane + 32 * i;
        if (FourAccumulators || p < pairs) {
            const float scale = e4m3_decode(__ldg(scales + p / 8)) * gain;
            const uint8_t packed = __ldg(codes + p);
            const float lo = nvfp4_widen_weight(nvfp4_store_word(nvfp4_e2m1_decode(packed & 15u) * scale));
            const float hi = nvfp4_widen_weight(nvfp4_store_word(nvfp4_e2m1_decode(packed >> 4) * scale));
            const uint32_t x = activation[p];
            const unsigned j = FourAccumulators ? i % 4 : 0;
            acc[j] = fmaf(hi, nvfp4_read_word(__ushort_as_bfloat16(uint16_t(x >> 16))),
                          fmaf(lo, nvfp4_read_word(__ushort_as_bfloat16(uint16_t(x))), acc[j]));
        }
    }
}

extern "C" __global__ void nvfp4_gemv_stripe_tail(
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
        const float* __restrict__ global_scale, const __nv_bfloat16* __restrict__ x,
        __nv_bfloat16* __restrict__ y, int n, int k) {
    if (n <= 0 || k <= 0 || (k & 15) != 0 ||
        blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != (uint32_t(n) + 3) / 4 || gridDim.y != 1 || gridDim.z != 1 ||
        !aligned16(w) || !aligned16(scales) || !aligned16(global_scale) || !aligned16(x) || !aligned16(y)) {
        __trap();
        return;
    }
    const float gain = __ldg(global_scale);
    if (!isfinite(gain)) {
        __trap();
        return;
    }
    __shared__ union {
        uint4 vectors[128];
        uint32_t pairs[512];
    } stripe;
    const uint64_t row = uint64_t(blockIdx.x) * 4 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const bool full_k = (k & 1023) == 0;
    float acc[4] = {};
    for (uint32_t base = 0; base < uint32_t(k); base += 1024) {
        const unsigned width = min(1024u, uint32_t(k) - base);
        if (threadIdx.x < width / 8)
            stripe.vectors[threadIdx.x] = __ldg(reinterpret_cast<const uint4*>(x + base) + threadIdx.x);
        __syncthreads();
        if (row < uint32_t(n)) {
            const uint8_t* codes = w + row * (k / 2) + base / 2;
            const uint8_t* groups = scales + row * (k / 16) + base / 16;
            if (full_k)
                nvfp4_tail_panel<true>(codes, groups, stripe.pairs, gain, 512, lane, acc);
            else
                nvfp4_tail_panel<false>(codes, groups, stripe.pairs, gain, width / 2, lane, acc);
        }
        __syncthreads();
    }
    float sum = full_k ? (acc[0] + acc[1]) + (acc[2] + acc[3]) : acc[0];
    #pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1)
        sum += __shfl_down_sync(FF_WARP_MASK, sum, shift);
    if (lane == 0 && row < uint32_t(n)) y[row] = nvfp4_round_word(sum);
}
