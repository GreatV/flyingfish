// GDN conv: depthwise causal conv1d, k=4, groups == channels, no bias, over
// GDN_CONV_DIM = 8192, 10240 or 24576 channels, with shared SiLU applied in the same thread. The
// conv result is cast to BF16 and back before silu(), and the silu result is cast to
// BF16 for conv_out.
//
// history[] is read-only in gdn_conv_impl; gdn_conv_hist_update or gdn_conv_decode_commit writes it. gdn_conv_decode_commit also writes Q/K/V FP32 prep. Taps
// x[r-3..r] are read directly, one load per tap; conv weights are per-thread registers.
#include "../quant/q38_contract.cuh"
#include "gdn_half.cuh"
#include "../arch/gpu_compat.cuh"
#include <stdint.h>

#ifndef GDN_HEADS
#define GDN_HEADS 48
#endif
#ifndef GDN_KHEADS
#define GDN_KHEADS 16
#endif
#define GDN_CONV_DIM ((2 * GDN_KHEADS + GDN_HEADS) * 128)
#define GDN_CONV_CHAN 256
#define GDN_CONV_ROWS 32

template<bool Commit>
__device__ void gdn_block_conv(
        const __nv_bfloat16* raw, const __nv_bfloat16* weight,
        const __nv_bfloat16* right, const float* history, float* next_history,
        const int* valid, __nv_bfloat16* output, int rows) {
    const int channel = blockIdx.x * 256 + threadIdx.x;
    if (rows < 1 || rows > 32 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != GDN_CONV_DIM / 256 || gridDim.y != (Commit ? 1 : rows) || gridDim.z != 1 ||
        !aligned16(raw) || !aligned16(weight) || !aligned16(history) || !aligned16(output) || !valid) {
        __trap(); return;
    }
    float taps[4];
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) taps[tap] = gdn_weight(weight[channel * 4 + tap]);
    if constexpr (Commit) {
        if (!aligned16(next_history)) { __trap(); return; }
        float h0 = history[channel * 3], h1 = history[channel * 3 + 1], h2 = history[channel * 3 + 2];
        for (int row = 0; row < rows; ++row) {
            float result = 0.0f;
            if (valid[row]) {
                const float current = __bfloat162float(raw[(size_t)row * GDN_CONV_DIM + channel]);
                const float values[4] = {h0, h1, h2, current};
                #pragma unroll
                for (int tap = 0; tap < 4; ++tap)
                    result = __fadd_rn(result, __bfloat162float(__float2bfloat16_rn(__fmul_rn(values[tap], taps[tap]))));
                result = silu(result);
                h0 = h1; h1 = h2; h2 = current;
            }
            output[(size_t)row * GDN_CONV_DIM + channel] = __float2bfloat16_rn(result);
        }
        next_history[channel * 3] = h0;
        next_history[channel * 3 + 1] = h1;
        next_history[channel * 3 + 2] = h2;
    } else {
        if (!aligned16(right)) { __trap(); return; }
        const int row = blockIdx.y;
        float result = 0.0f;
        if (valid[row]) {
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                const int source = row - 3 + tap;
                const float value = source < 0 ? history[channel * 3 + source + 3] :
                    (valid[source] ? __bfloat162float(raw[(size_t)source * GDN_CONV_DIM + channel]) : 0.0f);
                result = fmaf(value, taps[tap], result);
            }
            #pragma unroll
            for (int distance = 1; distance <= 3; ++distance) {
                const int source = row + distance;
                if (source < rows && valid[source])
                    result = fadd_mul_rn(result, __bfloat162float(raw[(size_t)source * GDN_CONV_DIM + channel]), gdn_weight(right[channel * 3 + distance - 1]));
            }
            result = silu(result);
        }
        output[(size_t)row * GDN_CONV_DIM + channel] = __float2bfloat16_rn(result);
    }
}

extern "C" __global__ void gdn_conv_right_preview(
        const __nv_bfloat16* raw, const __nv_bfloat16* weight, const __nv_bfloat16* right,
        const float* history, const int* valid, __nv_bfloat16* output, int rows) {
    gdn_block_conv<false>(raw, weight, right, history, nullptr, valid, output, rows);
}

extern "C" __global__ void gdn_conv_bf16_products_commit(
        const __nv_bfloat16* raw, const __nv_bfloat16* weight, float* history,
        const int* valid, __nv_bfloat16* output, int rows) {
    gdn_block_conv<true>(raw, weight, nullptr, history, history, valid, output, rows);
}

// One thread per channel; the block's 256 threads cover 256 contiguous channels. Each
// thread walks a strip of rows.
//
// launch: grid (conv_dim/GDN_CONV_CHAN, ceil(valid_rows/RowTile)), block 256.
template<bool Normalize, int RowTile = GDN_CONV_ROWS, bool Separate = false>
__device__ __forceinline__ void gdn_conv_impl(
        const __nv_bfloat16* __restrict__ qkv,     // [M, conv_dim] pre-conv, strides [conv_dim,1]
        const __nv_bfloat16* __restrict__ conv_w,  // [conv_dim, 4],   strides [4,1]
        const float* __restrict__ history,         // [conv_dim, 3],   read-only here
        __nv_bfloat16* __restrict__ out,           // [M, conv_dim] BF16 conv result
        const Q38SequenceFields* __restrict__ meta,
        int conv_dim, float* q_fp32, float* k_fp32,
        __nv_bfloat16* q_bf16, __nv_bfloat16* k_bf16, float l2_eps,
        const __nv_bfloat16* conv_k = nullptr, const __nv_bfloat16* conv_v = nullptr) {
    const int ch = blockIdx.x * GDN_CONV_CHAN + threadIdx.x;

    if (conv_dim <= 0 || blockDim.x != GDN_CONV_CHAN || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.z != 1 || !aligned16(qkv) || !aligned16(conv_w) || !aligned16(history) ||
        !aligned16(out) || ch >= conv_dim) {
        __trap(); return;
    }
    const int prefix = meta->prefix, valid_rows = meta->valid_rows;
    if (valid_rows <= 0 || prefix < 0 || meta->causal != 1 ||
        meta->key_count != prefix + valid_rows || meta->capacity < meta->key_count) {
        __trap(); return;
    }

    const int row_base = blockIdx.y * RowTile;
    if (row_base >= valid_rows) return;

    float wgt[4];
    int weight_channel = ch;
    if constexpr (Separate) {
        if (!aligned16(conv_k) || !aligned16(conv_v)) { __trap(); return; }
        if (ch >= 2 * GDN_KHEADS * 128) {
            conv_w = conv_v;
            weight_channel -= 2 * GDN_KHEADS * 128;
        } else if (ch >= GDN_KHEADS * 128) {
            conv_w = conv_k;
            weight_channel -= GDN_KHEADS * 128;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) wgt[j] = gdn_weight(conv_w[weight_channel * 4 + j]);

    const int rows_here = min(RowTile, valid_rows - row_base);
    __shared__ float sums[2][4];
    for (int i = 0; i < rows_here; ++i) {
        // Local row: qkv and out are this call's [M, conv_dim] buffers, indexed 0-based
        // within the call; prefix rows are reachable only through history[].
        const int lr = row_base + i;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int sl = lr - 3 + j;               // LOCAL row of tap j
            // sl < 0 -> the row is in history, at index sl - (-3) = sl + 3
            const float x = (sl < 0)
                ? history[ch * 3 + (sl + 3)]
                : __bfloat162float(qkv[(size_t)sl * conv_dim + ch]);
            acc = fmaf(x, wgt[j], acc);
        }
        const __nv_bfloat16 vis = __float2bfloat16_rn(acc);   // the visible BF16 cast
        const __nv_bfloat16 value = __float2bfloat16_rn(silu(__bfloat162float(vis)));
        out[(size_t)lr * conv_dim + ch] = value;
        if constexpr (Normalize) {
            if (ch < 2 * GDN_KHEADS * 128) {
                const int lane = threadIdx.x & 31, warp = (threadIdx.x & 127) >> 5;
                const int group = threadIdx.x >> 7;
                const float source = __bfloat162float(value);
                float sum = source * source;
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1)
                    sum += __shfl_down_sync(FF_WARP_MASK, sum, delta);
                if (lane == 0) sums[group][warp] = sum;
                __syncthreads();
                if (warp == 0) {
                    sum = lane < 4 ? sums[group][lane] : 0.0f;
                    #pragma unroll
                    for (int delta = 16; delta > 0; delta >>= 1)
                        sum += __shfl_down_sync(FF_WARP_MASK, sum, delta);
                    if (lane == 0) sums[group][0] = rsqrtf(sum + l2_eps);
                }
                __syncthreads();
                float normalized = source * sums[group][0];
                const bool query = ch < GDN_KHEADS * 128;
                if (query) normalized *= 1.0f / sqrtf(128.0f);
                const size_t index = (size_t)lr * GDN_KHEADS * 128 + ch % (GDN_KHEADS * 128);
                (query ? q_fp32 : k_fp32)[index] = normalized;
                (query ? q_bf16 : k_bf16)[index] = __float2bfloat16_rn(normalized);
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ void gdn_conv(
        const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
        const float* __restrict__ history, __nv_bfloat16* __restrict__ out,
        const Q38SequenceFields* __restrict__ meta, int conv_dim) {
    gdn_conv_impl<false>(qkv, conv_w, history, out, meta, conv_dim,
                         nullptr, nullptr, nullptr, nullptr, 0.0f);
}

extern "C" __global__ void gdn_conv_separate(
        const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_q,
        const __nv_bfloat16* __restrict__ conv_k, const __nv_bfloat16* __restrict__ conv_v,
        const float* __restrict__ history, __nv_bfloat16* __restrict__ out,
        const Q38SequenceFields* __restrict__ meta, int conv_dim) {
    if (conv_dim != GDN_CONV_DIM) { __trap(); return; }
    gdn_conv_impl<false, GDN_CONV_ROWS, true>(qkv, conv_q, history, out, meta, conv_dim,
        nullptr, nullptr, nullptr, nullptr, 0.0f, conv_k, conv_v);
}

extern "C" __global__ void gdn_conv_l2_compact(
        const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
        const float* __restrict__ history, __nv_bfloat16* __restrict__ out,
        const Q38SequenceFields* __restrict__ meta, int conv_dim,
        float* __restrict__ q_fp32, float* __restrict__ k_fp32,
        __nv_bfloat16* __restrict__ q_bf16, __nv_bfloat16* __restrict__ k_bf16, float l2_eps) {
    if (conv_dim != 10240 || !aligned16(q_fp32) || !aligned16(k_fp32) ||
        !aligned16(q_bf16) || !aligned16(k_bf16)) { __trap(); return; }
    gdn_conv_impl<true>(qkv, conv_w, history, out, meta, conv_dim,
                        q_fp32, k_fp32, q_bf16, k_bf16, l2_eps);
}

extern "C" __global__ void gdn_conv_l2_compact_rows8(
        const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
        const float* __restrict__ history, __nv_bfloat16* __restrict__ out,
        const Q38SequenceFields* __restrict__ meta, int conv_dim,
        float* __restrict__ q_fp32, float* __restrict__ k_fp32,
        __nv_bfloat16* __restrict__ q_bf16, __nv_bfloat16* __restrict__ k_bf16, float l2_eps) {
    if (conv_dim != 10240 || !aligned16(q_fp32) || !aligned16(k_fp32) ||
        !aligned16(q_bf16) || !aligned16(k_bf16)) { __trap(); return; }
    gdn_conv_impl<true, 8>(qkv, conv_w, history, out, meta, conv_dim,
                         q_fp32, k_fp32, q_bf16, k_bf16, l2_eps);
}

// New history = the last 3 rows of (old history ++ this call's valid rows). The sequence has
// 3 + valid_rows entries, so its last 3 are seq[valid_rows + j]; that also covers
// valid_rows < 3 (valid_rows==1 gives history[1], history[2], the one new row).
// Runs after gdn_conv. One thread per channel; every write is thread-local.
//
// launch: grid (conv_dim/GDN_CONV_CHAN), block 256.
extern "C" __global__ void gdn_conv_hist_update(
        const __nv_bfloat16* __restrict__ qkv,
        float* __restrict__ history,
        const Q38SequenceFields* __restrict__ meta,
        int conv_dim) {
    const int ch = blockIdx.x * GDN_CONV_CHAN + threadIdx.x;
    if (conv_dim <= 0 || blockDim.x != GDN_CONV_CHAN || blockDim.y != 1 || blockDim.z != 1 ||
        !aligned16(qkv) || !aligned16(history) || ch >= conv_dim) {
        __trap(); return;
    }
    const int prefix = meta->prefix, valid_rows = meta->valid_rows;
    if (valid_rows <= 0 || prefix < 0 || meta->causal != 1 ||
        meta->key_count != prefix + valid_rows || meta->capacity < meta->key_count) {
        __trap(); return;
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int idx = valid_rows + j;             // index into (history ++ qkv)
        // qkv is this call's [M, conv_dim] buffer; its row is the local index idx-3.
        history[ch * 3 + j] = (idx < 3)
            ? history[ch * 3 + idx]
            : __bfloat162float(qkv[(size_t)(idx - 3) * conv_dim + ch]);
    }
}

// One-row decode conv with the history commit and Q/K L2 prep after the read.
extern "C" __global__ void gdn_conv_decode_commit(
        const __nv_bfloat16* __restrict__ qkv,
        const __nv_bfloat16* __restrict__ conv_w,
        float* __restrict__ history,
        __nv_bfloat16* __restrict__ out,
        const Q38SequenceFields* __restrict__ meta,
        int conv_dim,
        float* __restrict__ q_fp32, float* __restrict__ k_fp32, float* __restrict__ v_fp32,
        float l2_eps) {
    constexpr int CHILD = GDN_HEADS / GDN_KHEADS;
    constexpr int QK_CHANNELS = 2 * GDN_KHEADS * 128;
    const int ch = blockIdx.x * GDN_CONV_CHAN + threadIdx.x;
    if (conv_dim != GDN_CONV_DIM || blockDim.x != GDN_CONV_CHAN || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !aligned16(qkv) || !aligned16(conv_w) ||
        !aligned16(history) || !aligned16(out) || !aligned16(q_fp32) || !aligned16(k_fp32) ||
        !aligned16(v_fp32) || ch >= conv_dim) {
        __trap(); return;
    }
    const int prefix = meta->prefix, valid_rows = meta->valid_rows;
    if (valid_rows != 1 || prefix < 0 || meta->causal != 1 ||
        meta->key_count != prefix + 1 || meta->capacity < meta->key_count) {
        __trap(); return;
    }
    float wgt[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wgt[j] = gdn_weight(conv_w[ch * 4 + j]);
    const float h0 = history[ch * 3], h1 = history[ch * 3 + 1], h2 = history[ch * 3 + 2];
    const float current = __bfloat162float(qkv[ch]);
    float acc = 0.0f;
    acc = fmaf(h0, wgt[0], acc);
    acc = fmaf(h1, wgt[1], acc);
    acc = fmaf(h2, wgt[2], acc);
    acc = fmaf(current, wgt[3], acc);
    const __nv_bfloat16 vis = __float2bfloat16_rn(acc);
    const __nv_bfloat16 value = __float2bfloat16_rn(silu(__bfloat162float(vis)));
    out[ch] = value;
    history[ch * 3] = h1;
    history[ch * 3 + 1] = h2;
    history[ch * 3 + 2] = current;
    if (blockIdx.x * GDN_CONV_CHAN < QK_CHANNELS) {
        const int half = threadIdx.x >> 7;
        const int local = threadIdx.x & 127;
        const int lane = threadIdx.x & 31u;
        const int warp = local >> 5;
        float s = __bfloat162float(value);
        s = s * s;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
            s += __shfl_down_sync(FF_WARP_MASK, s, delta);
        __shared__ float sums[2][4];
        __shared__ float invs[2];
        if (lane == 0) sums[half][warp] = s;
        __syncthreads();
        if (local < 32) {
            float v = lane < 4 ? sums[half][lane] : 0.0f;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1)
                v += __shfl_down_sync(FF_WARP_MASK, v, delta);
            if (lane == 0) invs[half] = rsqrtf(v + l2_eps);
        }
        __syncthreads();
        const float inv = invs[half];
        if (ch < GDN_KHEADS * 128) {
            const int key_head = ch >> 7;
            const int d = ch & 127;
            const float qn = __bfloat162float(value) * inv;
            const float scaled_q = qn * (1.0f / sqrtf(128.0f));
            #pragma unroll
            for (int child = 0; child < CHILD; ++child)
                q_fp32[(key_head * CHILD + child) * 128 + d] = scaled_q;
        } else {
            const int key_head = (ch - GDN_KHEADS * 128) >> 7;
            const int d = ch & 127;
            const float kn = __bfloat162float(value) * inv;
            #pragma unroll
            for (int child = 0; child < CHILD; ++child)
                k_fp32[(key_head * CHILD + child) * 128 + d] = kn;
        }
    } else {
        const int value_head = (ch - QK_CHANNELS) >> 7;
        const int d = ch & 127;
        v_fp32[value_head * 128 + d] = __bfloat162float(value);
    }
}

extern "C" __global__ void gdn_conv_hist_snapshot(
        const __nv_bfloat16* __restrict__ qkv, float* __restrict__ history,
        const Q38SequenceFields* __restrict__ meta, int conv_dim, float* __restrict__ snapshots) {
    const int ch = blockIdx.x * GDN_CONV_CHAN + threadIdx.x;
    const int rows = meta->valid_rows;
    constexpr int row_limit = GDN_HEADS == 32 ? 16 : 5;
    if (conv_dim != GDN_CONV_DIM || blockDim.x != GDN_CONV_CHAN || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1 || ch >= conv_dim ||
        !aligned16(qkv) || !aligned16(history) || !aligned16(snapshots) ||
        rows < 1 || rows > row_limit || meta->prefix < 0 || meta->causal != 1 ||
        meta->key_count != meta->prefix + rows || meta->capacity < meta->key_count) {
        __trap(); return;
    }
    const float old[3] = { history[ch * 3], history[ch * 3 + 1], history[ch * 3 + 2] };
    for (int r = 0; r < rows; ++r) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int idx = r + 1 + j;
            const float x = idx < 3 ? old[idx] : __bfloat162float(qkv[(size_t)(idx - 3) * conv_dim + ch]);
            // The last row is not snapshotted; snapshot_row reads rows < live only.
            if (r + 1 < rows) snapshots[((size_t)r * conv_dim + ch) * 3 + j] = x;
            if (r == rows - 1) history[ch * 3 + j] = x;
        }
    }
}
