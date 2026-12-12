#include "../quant/q38_contract.cuh"
#include "dsa_topk.cuh"
#include <climits>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#include "../arch/sm75_f16.cuh"
#endif

// Activations use FP16 stored half on sm_75; resident weights (ape, kv_b) stay raw BF16.
__device__ __forceinline__ float dsa_load_half(__nv_bfloat16 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_f32_from_f16(v);
#else
    return __bfloat162float(v);
#endif
}

__device__ __forceinline__ __nv_bfloat16 dsa_store_half(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_f16_from_f32<__nv_bfloat16>(v);
#else
    return __float2bfloat16_rn(v);
#endif
}

#define DSA_INDEX_HEADS 32
#define DSA_INDEX_DIM 128
#define DSA_POOL 4
#define DSA_POOL_TOPK 512
#define DSA_RAW_TOPK 2048
#define DSA_OUTPUT_WIDTH (DSA_RAW_TOPK + DSA_POOL - 1)
#define DSA_PACKED_WIDTH 257
#define DSA_Q_HEADS 64
#define DSA_HEAD_DIM 256
#define DSA_LATENT_DIM 512

__device__ __forceinline__ void dsa_direct_normalizer(float* stats, float sink) {
    if (isnan(sink) || sink == INFINITY) __trap();
    const float shift = stats[1] > 0.0f ? sink - stats[0] : -INFINITY;
    // Half of a large sink shift keeps the weighted numerator representable.
    if (shift > 80.0f) {
        const float scale = expf(-0.5f * shift);
        stats[2] = scale;
        stats[3] = fmaf(stats[1] * scale, scale, 1.0f);
    } else {
        stats[2] = 1.0f;
        stats[3] = stats[1] + expf(shift);
    }
}

__device__ __forceinline__ float dsa_direct_logit(float dot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    if (!isfinite(dot)) ff_fp16_store_check(dot);
#else
    if (!isfinite(dot)) __trap();
#endif
    return dot * 0.04419417382415922f;
}

struct alignas(16) DsaSequenceMeta {
    int prefix, valid_rows, key_count, capacity, first_key, reserved[3];
};
static_assert(sizeof(DsaSequenceMeta) == 32, "DSA metadata extent");

template<int Capacity>
__device__ void dsa_select_scores(const float* scores, const int* ids, int candidates,
                                  int keep, int* selected, float* values, float* margins) {
    if (threadIdx.x != 0) return;
    if (keep <= 0 || keep > Capacity || candidates <= 0) __trap();
    __shared__ DsaTopK<Capacity> heap;
    heap.size = 0;
    float rejected = -INFINITY;
    size_t row = blockIdx.x;
    for (int candidate = 0; candidate < candidates; ++candidate) {
        float score = scores[row * candidates + candidate];
        int id = ids[row * candidates + candidate];
        if (isnan(score) || score == INFINITY || id < -1) __trap();
        if (id >= 0 && score != -INFINITY) dsa_topk_offer(&heap, keep, score, id, &rejected);
    }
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

__device__ __forceinline__ void dsa_meta_guard(const DsaSequenceMeta* meta, int capacity, int rows) {
    if (!meta || (reinterpret_cast<uintptr_t>(meta) & 15) || meta->prefix < 0 ||
        meta->valid_rows <= 0 || meta->valid_rows > rows || meta->valid_rows > meta->capacity ||
        meta->capacity != capacity ||
        meta->key_count <= 0 || meta->capacity <= 0 ||
        meta->first_key < 0 || meta->first_key > meta->key_count ||
        (int64_t)meta->prefix + meta->valid_rows != meta->key_count || meta->reserved[0] ||
        meta->reserved[1] || meta->reserved[2]) {
        __trap();
    }
}

__device__ __forceinline__ int dsa_live_begin(const DsaSequenceMeta* meta) {
    return max(meta->first_key, meta->key_count - meta->capacity);
}

extern "C" __global__ __launch_bounds__(256, 1)
void dsa_append(const __nv_bfloat16* input_latent, const __nv_bfloat16* input_packed,
                __nv_bfloat16* latent, __nv_bfloat16* packed, int* token_ids,
                const DsaSequenceMeta* meta, int latent_width, int capacity, int rows) {
    dsa_meta_guard(meta, capacity, rows);
    int row = blockIdx.x;
    if (row >= meta->valid_rows) return;
    int logical = meta->prefix + row;
    int physical = logical % meta->capacity;
    for (int d = threadIdx.x; d < latent_width; d += blockDim.x) {
        latent[(size_t)physical * latent_width + d] =
            input_latent[(size_t)row * latent_width + d];
    }
    for (int d = threadIdx.x; d < DSA_PACKED_WIDTH; d += blockDim.x) {
        const __nv_bfloat16 value = d == 2 * DSA_INDEX_DIM
            ? dsa_store_half(1.0f)
            : input_packed[(size_t)row * DSA_PACKED_WIDTH + d];
        packed[(size_t)physical * DSA_PACKED_WIDTH + d] = value;
    }
    if (threadIdx.x == 0) token_ids[physical] = logical;
}

extern "C" __global__ __launch_bounds__(128, 1)
void dsa_pool(const __nv_bfloat16* packed, __nv_bfloat16* pool_keys,
              const int* token_ids, int* pool_ids, const __nv_bfloat16* ape,
              const DsaSequenceMeta* meta, int pool_capacity, int capacity, int rows) {
    dsa_meta_guard(meta, capacity, rows);
    int pool = max(0, meta->prefix - meta->first_key) / DSA_POOL + blockIdx.x;
    int total = (meta->key_count - meta->first_key) / DSA_POOL +
                ((meta->key_count - meta->first_key) % DSA_POOL != 0);
    if (pool >= total) return;
    int channel = threadIdx.x;
    bool complete = true;
    float logits[DSA_POOL];
    float keys[DSA_POOL];
    for (int j = 0; j < DSA_POOL; ++j) {
        int64_t logical = (int64_t)meta->first_key + (int64_t)pool * DSA_POOL + j;
        bool inside = logical < meta->key_count;
        int physical = inside ? (int)(logical % meta->capacity) : 0;
        bool valid = inside && token_ids[physical] == logical &&
                     dsa_load_half(packed[(size_t)physical * DSA_PACKED_WIDTH +
                                          2 * DSA_INDEX_DIM]) != 0.0f;
        complete = complete && valid;
        size_t at = (size_t)physical * DSA_PACKED_WIDTH;
        logits[j] = valid ? dsa_load_half(packed[at + DSA_INDEX_DIM + channel]) +
                                __bfloat162float(ape[j * DSA_INDEX_DIM + channel])
                          : -INFINITY;
        keys[j] = dsa_load_half(packed[at + channel]);
    }
    int output = pool % pool_capacity;
    if (threadIdx.x == 0) pool_ids[output] = complete ? pool : -1;
    if (!complete) {
        pool_keys[(size_t)output * DSA_INDEX_DIM + channel] = dsa_store_half(0.0f);
        return;
    }
    float largest = fmaxf(fmaxf(logits[0], logits[1]), fmaxf(logits[2], logits[3]));
    float sum = 0.0f;
    for (int j = 0; j < DSA_POOL; ++j) {
        logits[j] = expf(logits[j] - largest);
        sum += logits[j];
    }
    float value = 0.0f;
    for (int j = 0; j < DSA_POOL; ++j) {
        float probability = bround(logits[j] / sum);
        value += bround(probability * keys[j]);
    }
    pool_keys[(size_t)output * DSA_INDEX_DIM + channel] = dsa_store_half(value);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 890 && !defined(__HIP__)
__device__ __forceinline__ unsigned dsa_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void dsa_ldsm_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(dsa_smem_u32(p)));
}

__device__ __forceinline__ void dsa_ldsm_x2(unsigned (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(dsa_smem_u32(p)));
}

__device__ __forceinline__ void dsa_mma_16816(
        float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

extern "C" __global__ __launch_bounds__(1024, 1)
void dsa_index_score_topk(const __nv_bfloat16* q, const __nv_bfloat16* weights,
                          const __nv_bfloat16* packed, const __nv_bfloat16* pool_keys,
                          const int* token_ids, const int* pool_ids,
                          const DsaSequenceMeta* meta, int pool_capacity,
                          int* selected, float* selected_scores, float* margins,
                          int capacity, int rows) {
    dsa_meta_guard(meta, capacity, rows);
    int row = blockIdx.x;
    if (row >= meta->valid_rows) return;
    int tid = threadIdx.x, lane = tid & 31, head = tid >> 5;
    int position = meta->prefix + row;
    int live_begin = dsa_live_begin(meta);
    __shared__ float sq[DSA_INDEX_HEADS * DSA_INDEX_DIM];
    __shared__ float sw[DSA_INDEX_HEADS];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 890 && !defined(__HIP__)
    __shared__ __align__(16) __nv_bfloat16 sk_batch[32][DSA_INDEX_DIM];
    __shared__ float s_scores[32];
    __shared__ uint8_t s_cand[32];
#else
    __shared__ float sk[DSA_INDEX_DIM], sh[DSA_INDEX_HEADS];
#endif
    __shared__ DsaTopK<DSA_POOL_TOPK> heap;
    __shared__ float rejected;
    __shared__ bool query_valid;
    for (int i = tid; i < DSA_INDEX_HEADS * DSA_INDEX_DIM; i += blockDim.x) {
        sq[i] = dsa_load_half(q[(size_t)row * DSA_INDEX_HEADS * DSA_INDEX_DIM + i]);
    }
    if (tid < DSA_INDEX_HEADS) {
        sw[tid] = dsa_load_half(weights[(size_t)row * DSA_INDEX_HEADS + tid]) *
                  0.1767766922712326f;
    }
    if (tid == 0) {
        int physical = position % meta->capacity;
        query_valid = position >= live_begin && position < meta->key_count &&
                      token_ids[physical] == position &&
                      dsa_load_half(packed[(size_t)physical * DSA_PACKED_WIDTH +
                                           2 * DSA_INDEX_DIM]) != 0.0f;
        heap.size = 0;
        rejected = -INFINITY;
    }
    __syncthreads();
    int first_pool = (live_begin - meta->first_key) / DSA_POOL +
                     ((live_begin - meta->first_key) % DSA_POOL != 0);
    int total = (meta->key_count - meta->first_key) / DSA_POOL +
                ((meta->key_count - meta->first_key) % DSA_POOL != 0);
    int k = min(DSA_POOL_TOPK, total - first_pool);
    if (query_valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 890 && !defined(__HIP__)
        for (int base = first_pool; base < total; base += 32) {
            const int count_b = min(32, total - base);
            if (tid < 32) {
                const int pool = base + tid;
                const int64_t end =
                    (int64_t)meta->first_key + (int64_t)pool * DSA_POOL + DSA_POOL - 1;
                const int physical_pool = pool % pool_capacity;
                s_cand[tid] = (tid < count_b && end <= position && end >= live_begin &&
                               pool_ids[physical_pool] == pool)
                                  ? 1u
                                  : 0u;
            }
            __syncthreads();
            if (tid < 512) {
                const int p = tid >> 4;
                const int c8 = tid & 15;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (s_cand[p]) {
                    const int physical_pool = (base + p) % pool_capacity;
                    v = __ldg(reinterpret_cast<const uint4*>(
                        pool_keys + (size_t)physical_pool * DSA_INDEX_DIM + c8 * 8));
                }
                *reinterpret_cast<uint4*>(&sk_batch[p][c8 * 8]) = v;
            }
            __syncthreads();
            // Warp `head` (0..31) scores pool `base + head` across all 32 index heads.
            if (s_cand[head]) {
                const float k0 = __bfloat162float(sk_batch[head][lane]);
                const float k1 = __bfloat162float(sk_batch[head][lane + 32]);
                const float k2 = __bfloat162float(sk_batch[head][lane + 64]);
                const float k3 = __bfloat162float(sk_batch[head][lane + 96]);
                float total_score = 0.0f;
                for (int h = 0; h < DSA_INDEX_HEADS; ++h) {
                    const float* const qh = sq + h * DSA_INDEX_DIM;
                    float dot = fmaf(qh[lane], k0, 0.0f);
                    dot = fmaf(qh[lane + 32], k1, dot);
                    dot = fmaf(qh[lane + 64], k2, dot);
                    dot = fmaf(qh[lane + 96], k3, dot);
                    #pragma unroll
                    for (int delta = 16; delta > 0; delta >>= 1) {
                        dot += __shfl_down_sync(FF_WARP_MASK, dot, delta);
                    }
                    if (lane == 0) {
                        const float contrib =
                            __fmul_rn(fmaxf(__fmul_rn(dot, 0.0883883461356163f), 0.0f), sw[h]);
                        total_score = __fadd_rn(total_score, contrib);
                    }
                }
                if (lane == 0) s_scores[head] = total_score;
            }
            __syncthreads();
            if (tid == 0) {
                for (int p = 0; p < count_b; ++p) {
                    if (s_cand[p]) {
                        const float score = s_scores[p];
                        if (!isfinite(score)) __trap();
                        dsa_topk_offer(&heap, k, score, base + p, &rejected);
                    }
                }
            }
            __syncthreads();
        }
#else
        for (int pool = first_pool; pool < total; ++pool) {
            int64_t end = (int64_t)meta->first_key + (int64_t)pool * DSA_POOL + DSA_POOL - 1;
            int physical_pool = pool % pool_capacity;
            bool candidate = end <= position && end >= live_begin &&
                             pool_ids[physical_pool] == pool;
            if (tid < DSA_INDEX_DIM) {
                sk[tid] = candidate ? dsa_load_half(
                              pool_keys[(size_t)physical_pool * DSA_INDEX_DIM + tid])
                                    : 0.0f;
            }
            __syncthreads();
            float dot = 0.0f;
            for (int d = lane; d < DSA_INDEX_DIM; d += 32) {
                dot = fmaf(sq[head * DSA_INDEX_DIM + d], sk[d], dot);
            }
            for (int delta = 16; delta > 0; delta >>= 1) {
                dot += __shfl_down_sync(FF_WARP_MASK, dot, delta);
            }
            if (lane == 0) {
                sh[head] = fmaxf(dot * 0.0883883461356163f, 0.0f) * sw[head];
            }
            __syncthreads();
            if (tid == 0 && candidate) {
                float score = 0.0f;
                for (int h = 0; h < DSA_INDEX_HEADS; ++h) score += sh[h];
                if (!isfinite(score)) __trap();
                dsa_topk_offer(&heap, k, score, pool, &rejected);
            }
            __syncthreads();
        }
#endif
    }
    if (tid == 0) {
        int count = heap.size;
        for (int slot = count - 1; slot >= 0; --slot) {
            selected[(size_t)row * DSA_POOL_TOPK + slot] = heap.id[0];
            selected_scores[(size_t)row * DSA_POOL_TOPK + slot] = heap.score[0];
            dsa_topk_pop(&heap);
        }
        for (int slot = count; slot < DSA_POOL_TOPK; ++slot) {
            selected[(size_t)row * DSA_POOL_TOPK + slot] = -1;
            selected_scores[(size_t)row * DSA_POOL_TOPK + slot] = -INFINITY;
        }
        margins[row] = count > 0 && isfinite(rejected)
                           ? selected_scores[(size_t)row * DSA_POOL_TOPK + count - 1] - rejected
                           : INFINITY;
    }
}

extern "C" __global__ __launch_bounds__(128, 1)
void dsa_expand_indices(const int* selected, const __nv_bfloat16* packed,
                        const int* token_ids, const int* pool_ids, int pool_capacity,
                        const DsaSequenceMeta* meta, int* indices, int capacity, int rows) {
    dsa_meta_guard(meta, capacity, rows);
    int row = blockIdx.x;
    if (row >= meta->valid_rows) return;
    int position = meta->prefix + row;
    int live_begin = dsa_live_begin(meta);
    __shared__ int tail_count, tail_start, selected_width;
    __shared__ bool query_valid;
    if (threadIdx.x == 0) {
        int physical = position % meta->capacity;
        query_valid = position >= live_begin && position < meta->key_count &&
                      token_ids[physical] == position &&
                      dsa_load_half(packed[(size_t)physical * DSA_PACKED_WIDTH +
                                           2 * DSA_INDEX_DIM]) != 0.0f;
        int visible = live_begin - meta->first_key;
        if (query_valid) {
            for (int logical = live_begin; logical <= position; ++logical) {
                int slot = logical % meta->capacity;
                visible += token_ids[slot] == logical &&
                           dsa_load_half(packed[(size_t)slot * DSA_PACKED_WIDTH +
                                                2 * DSA_INDEX_DIM]) != 0.0f;
            }
        }
        tail_count = query_valid ? visible % DSA_POOL : 0;
        tail_start = meta->first_key + visible - tail_count;
        int pools = 0;
        int total = (meta->key_count - meta->first_key) / DSA_POOL;
        for (int pool = (live_begin - meta->first_key) / DSA_POOL +
                        ((live_begin - meta->first_key) % DSA_POOL != 0);
             pool < total; ++pool) {
            pools += pool_ids[pool % pool_capacity] == pool;
        }
        selected_width = min(DSA_POOL_TOPK, pools) * DSA_POOL;
    }
    __syncthreads();
    for (int slot = threadIdx.x; slot < DSA_OUTPUT_WIDTH; slot += blockDim.x) {
        int logical = -1;
        if (query_valid) {
            if (slot < selected_width) {
                int pool = selected[(size_t)row * DSA_POOL_TOPK + slot / DSA_POOL];
                if (pool >= 0) logical = meta->first_key + pool * DSA_POOL + slot % DSA_POOL;
            } else {
                int offset = slot - selected_width;
                if (offset < tail_count) logical = tail_start + offset;
            }
            if (logical >= 0) {
                int physical = logical % meta->capacity;
                bool valid = logical >= live_begin && logical <= position &&
                             token_ids[physical] == logical &&
                             dsa_load_half(packed[(size_t)physical * DSA_PACKED_WIDTH +
                                                  2 * DSA_INDEX_DIM]) != 0.0f;
                if (!valid) logical = -1;
            }
        }
        indices[(size_t)row * DSA_OUTPUT_WIDTH + slot] = logical;
    }
}

extern "C" __global__ __launch_bounds__(256, 1)
void dsa_sparse_attention(const __nv_bfloat16* q, const __nv_bfloat16* latent,
                          const __nv_bfloat16* kv_b, const int* indices,
                          const int* token_ids, const float* sinks,
                          const DsaSequenceMeta* meta, __nv_bfloat16* out, int capacity, int rows) {
    dsa_meta_guard(meta, capacity, rows);
    int row = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    if (row >= meta->valid_rows) return;
    int lane = tid & 31, warp = tid >> 5;
    int live_begin = dsa_live_begin(meta);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 890 && !defined(__HIP__)
    // 32-key SMEM tiling (43,136 B <= 48 KiB static): 32x fewer kv_b reads with coalesced 128B loads and m16n8k16 MMA.
    __shared__ __align__(16) __nv_bfloat16 sl[32][DSA_LATENT_DIM];
    __shared__ __align__(16) __nv_bfloat16 sw_buf[8][8][64];
    __shared__ float sq[DSA_HEAD_DIM];
    __shared__ float s_dots[8][32];
    __shared__ float s_prob[32];
    __shared__ float sp[4];
    __shared__ int s_phys[32];
    __shared__ int s_batch_n;
    __shared__ int s_cursor;

    sq[tid] = __bfloat162float(q[((size_t)row * DSA_Q_HEADS + head) * DSA_HEAD_DIM + tid]);
    if (tid == 0) {
        sp[0] = sinks ? sinks[head] : -INFINITY;
        sp[1] = sinks ? 1.0f : 0.0f;
        s_cursor = 0;
    }
    __syncthreads();

    const int group = lane >> 2;
    const int thread = lane & 3;
    const __nv_bfloat16* const kv_head = kv_b + (size_t)head * 512 * DSA_LATENT_DIM;
    float out_acc[4][2] = {};

    while (true) {
        if (tid == 0) {
            int count = 0;
            int slot = s_cursor;
            while (slot < DSA_OUTPUT_WIDTH && count < 32) {
                const int logical = indices[(size_t)row * DSA_OUTPUT_WIDTH + slot];
                ++slot;
                if (logical >= live_begin && logical < meta->key_count) {
                    const int physical = logical % meta->capacity;
                    if (token_ids[physical] == logical) {
                        s_phys[count++] = physical;
                    }
                }
            }
            s_cursor = slot;
            s_batch_n = count;
        }
        __syncthreads();
        const int batch_n = s_batch_n;
        if (batch_n == 0) break;

        // Stage up to 32 latent vectors [32, 512] with XOR bank swizzle (sc8 = (c8&~7)|((c8&7)^(r&7))).
        for (int idx = tid; idx < 32 * 64; idx += 256) {
            const int r = idx >> 6;
            const int c8 = idx & 63;
            const int sc8 = (c8 & ~7) | ((c8 & 7) ^ (r & 7));
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < batch_n) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    latent + (size_t)s_phys[r] * DSA_LATENT_DIM + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sl[r][sc8 * 8]) = v;
        }
        __syncthreads();

        // K projection + QK^T partial dot products for warp's 32 channels.
        float warp_dot[2][2] = {};
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = warp * 32 + ni * 8;
            float acc[2][4] = {};
            for (int k64 = 0; k64 < DSA_LATENT_DIM; k64 += 64) {
                // 32 lanes load 8 rows x 64 bf16 (1 KiB) as 8 coalesced 128B cache lines.
                const int wr = lane >> 2;
                const int wc = (lane & 3) * 2;
                const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(
                    kv_head + (size_t)(c0 + wr) * DSA_LATENT_DIM + k64 + wc * 8));
                const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(
                    kv_head + (size_t)(c0 + wr) * DSA_LATENT_DIM + k64 + (wc + 1) * 8));
                *reinterpret_cast<uint4*>(&sw_buf[warp][wr][(wc ^ wr) * 8]) = w0;
                *reinterpret_cast<uint4*>(&sw_buf[warp][wr][((wc + 1) ^ wr) * 8]) = w1;
                __syncwarp();

                const int c8_base = k64 >> 3;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int wr_ld = lane & 7;
                    const int wc_ld = ks * 2 + ((lane >> 3) & 1);
                    unsigned wb[2];
                    dsa_ldsm_x2(wb, &sw_buf[warp][wr_ld][(wc_ld ^ wr_ld) * 8]);

                    const int lc8 = c8_base + ks * 2 + (lane >> 4);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int lr = mi * 16 + (lane & 15);
                        const int lsc8 = (lc8 & ~7) | ((lc8 & 7) ^ (lr & 7));
                        unsigned la[4];
                        dsa_ldsm_x4(la, &sl[lr][lsc8 * 8]);
                        dsa_mma_16816(acc[mi], la, wb);
                    }
                }
                __syncwarp();
            }
            const float q0 = sq[c0 + 2 * thread];
            const float q1 = sq[c0 + 2 * thread + 1];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                float d0 = fmaf(bround(acc[mi][0]), q0, bround(acc[mi][1]) * q1);
                float d1 = fmaf(bround(acc[mi][2]), q0, bround(acc[mi][3]) * q1);
                d0 += __shfl_xor_sync(FF_WARP_MASK, d0, 1);
                d0 += __shfl_xor_sync(FF_WARP_MASK, d0, 2);
                d1 += __shfl_xor_sync(FF_WARP_MASK, d1, 1);
                d1 += __shfl_xor_sync(FF_WARP_MASK, d1, 2);
                warp_dot[mi][0] += d0;
                warp_dot[mi][1] += d1;
            }
        }
        if (thread == 0) {
            s_dots[warp][group] = warp_dot[0][0];
            s_dots[warp][group + 8] = warp_dot[0][1];
            s_dots[warp][16 + group] = warp_dot[1][0];
            s_dots[warp][24 + group] = warp_dot[1][1];
        }
        __syncthreads();

        if (tid < 32) {
            float sc = -INFINITY;
            if (tid < batch_n) {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += s_dots[w][tid];
                sc = sum * 0.0625f;
            }
            float bmax = sc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor_sync(FF_WARP_MASK, bmax, off));
            }
            const float next_m = fmaxf(sp[0], bmax);
            const float p = tid < batch_n ? expf(sc - next_m) : 0.0f;
            s_prob[tid] = p;
            float bsum = p;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                bsum += __shfl_xor_sync(FF_WARP_MASK, bsum, off);
            }
            if (tid == 0) {
                const float scale_old = sp[0] == -INFINITY ? 0.0f : expf(sp[0] - next_m);
                sp[1] = sp[1] * scale_old + bsum;
                sp[0] = next_m;
                sp[2] = scale_old;
            }
        }
        __syncthreads();

        const float scale_old = sp[2];
        const float p00 = s_prob[group];
        const float p01 = s_prob[group + 8];
        const float p10 = s_prob[16 + group];
        const float p11 = s_prob[24 + group];

        // V projection + weighted accumulation for warp's 32 channels.
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = 256 + warp * 32 + ni * 8;
            float acc[2][4] = {};
            for (int k64 = 0; k64 < DSA_LATENT_DIM; k64 += 64) {
                const int wr = lane >> 2;
                const int wc = (lane & 3) * 2;
                const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(
                    kv_head + (size_t)(c0 + wr) * DSA_LATENT_DIM + k64 + wc * 8));
                const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(
                    kv_head + (size_t)(c0 + wr) * DSA_LATENT_DIM + k64 + (wc + 1) * 8));
                *reinterpret_cast<uint4*>(&sw_buf[warp][wr][(wc ^ wr) * 8]) = w0;
                *reinterpret_cast<uint4*>(&sw_buf[warp][wr][((wc + 1) ^ wr) * 8]) = w1;
                __syncwarp();

                const int c8_base = k64 >> 3;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int wr_ld = lane & 7;
                    const int wc_ld = ks * 2 + ((lane >> 3) & 1);
                    unsigned wb[2];
                    dsa_ldsm_x2(wb, &sw_buf[warp][wr_ld][(wc_ld ^ wr_ld) * 8]);

                    const int lc8 = c8_base + ks * 2 + (lane >> 4);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int lr = mi * 16 + (lane & 15);
                        const int lsc8 = (lc8 & ~7) | ((lc8 & 7) ^ (lr & 7));
                        unsigned la[4];
                        dsa_ldsm_x4(la, &sl[lr][lsc8 * 8]);
                        dsa_mma_16816(acc[mi], la, wb);
                    }
                }
                __syncwarp();
            }
            float v0 = fmaf(p00, bround(acc[0][0]), p01 * bround(acc[0][2]));
            v0 = fmaf(p10, bround(acc[1][0]), fmaf(p11, bround(acc[1][2]), v0));
            float v1 = fmaf(p00, bround(acc[0][1]), p01 * bround(acc[0][3]));
            v1 = fmaf(p10, bround(acc[1][1]), fmaf(p11, bround(acc[1][3]), v1));
            v0 += __shfl_xor_sync(FF_WARP_MASK, v0, 16);
            v0 += __shfl_xor_sync(FF_WARP_MASK, v0, 8);
            v0 += __shfl_xor_sync(FF_WARP_MASK, v0, 4);
            v1 += __shfl_xor_sync(FF_WARP_MASK, v1, 16);
            v1 += __shfl_xor_sync(FF_WARP_MASK, v1, 8);
            v1 += __shfl_xor_sync(FF_WARP_MASK, v1, 4);
            out_acc[ni][0] = fmaf(out_acc[ni][0], scale_old, v0);
            out_acc[ni][1] = fmaf(out_acc[ni][1], scale_old, v1);
        }
        __syncthreads();
    }

    if (group == 0) {
        const float denom = sp[1];
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        const float inv_lo = fmaf(-inv, denom, 1.0f) * inv;
        __nv_bfloat16* const dst = out + ((size_t)row * DSA_Q_HEADS + head) * DSA_HEAD_DIM;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c = warp * 32 + ni * 8 + 2 * thread;
            const float a = out_acc[ni][0], b = out_acc[ni][1];
            dst[c] = __float2bfloat16_rn(fmaf(a, inv, a * inv_lo));
            dst[c + 1] = __float2bfloat16_rn(fmaf(b, inv, b * inv_lo));
        }
    }
#else
    __shared__ float sq[DSA_HEAD_DIM], sl[DSA_LATENT_DIM], sr[8], sp[4];
    for (int d = tid; d < DSA_HEAD_DIM; d += blockDim.x) {
        sq[d] = dsa_load_half(q[((size_t)row * DSA_Q_HEADS + head) * DSA_HEAD_DIM + d]);
    }
    if (tid == 0) {
        sp[0] = sinks ? sinks[head] : -INFINITY;
        sp[1] = sinks ? 1.0f : 0.0f;
    }
    __syncthreads();
    float accumulator = 0.0f;
    for (int slot = 0; slot < DSA_OUTPUT_WIDTH; ++slot) {
        int logical = indices[(size_t)row * DSA_OUTPUT_WIDTH + slot];
        bool valid = logical >= live_begin && logical < meta->key_count;
        int physical = valid ? logical % meta->capacity : 0;
        valid = valid && token_ids[physical] == logical;
        if (!valid) continue;
        for (int d = tid; d < DSA_LATENT_DIM; d += blockDim.x) {
            sl[d] = dsa_load_half(latent[(size_t)physical * DSA_LATENT_DIM + d]);
        }
        __syncthreads();
        float key = 0.0f;
        const __nv_bfloat16* key_weight = kv_b + ((size_t)head * 512 + tid) * 512;
        for (int d = 0; d < DSA_LATENT_DIM; ++d) {
            key = fmaf(__bfloat162float(key_weight[d]), sl[d], key);
        }
        key = bround(key);
        float dot = sq[tid] * key;
        for (int delta = 16; delta > 0; delta >>= 1) {
            dot += __shfl_down_sync(FF_WARP_MASK, dot, delta);
        }
        if (lane == 0) sr[warp] = dot;
        __syncthreads();
        if (tid == 0) {
            float score = 0.0f;
            for (int w = 0; w < 8; ++w) score += sr[w];
            score *= 0.0625f;
            float next_m = fmaxf(sp[0], score);
            float scale = expf(sp[0] - next_m);
            float probability = expf(score - next_m);
            sp[1] = sp[1] * scale + probability;
            sp[0] = next_m;
            sp[2] = scale;
            sp[3] = probability;
        }
        __syncthreads();
        accumulator *= sp[2];
        float value = 0.0f;
        const __nv_bfloat16* value_weight = kv_b + ((size_t)head * 512 + 256 + tid) * 512;
        for (int d = 0; d < DSA_LATENT_DIM; ++d) {
            value = fmaf(__bfloat162float(value_weight[d]), sl[d], value);
        }
        value = bround(value);
        accumulator = fmaf(sp[3], value, accumulator);
        __syncthreads();
    }
    float value = sp[1] > 0.0f ? accumulator / sp[1] : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    if (!isfinite(sp[1]) || !isfinite(accumulator)) value = NAN;
#endif
    out[((size_t)row * DSA_Q_HEADS + head) * DSA_HEAD_DIM + tid] =
        dsa_store_half(value);
#endif
}

extern "C" __global__ __launch_bounds__(512, 1)
void dsa_sparse_attention_direct(const __nv_bfloat16* q, const __nv_bfloat16* latent,
                                  const int* indices, int width, const int* token_ids,
                                  const float* sinks, const DsaSequenceMeta* meta,
                                  __nv_bfloat16* out, int capacity, int rows) {
    dsa_meta_guard(meta, capacity, rows);
    int row = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    if (row >= meta->valid_rows) return;
    int lane = tid & 31, warp = tid >> 5;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 890 && !defined(__HIP__)
    // 16 warps score 64 keys in parallel (4 barriers/block vs 131); sl_lo caches first 32 keys in SMEM (35,344 B <= 48 KiB).
    __shared__ __align__(16) __nv_bfloat16 sl_lo[32][512];
    __shared__ float query[512], score[64], stats[4];
    __shared__ int physical[64];
    query[tid] = __bfloat162float(q[((size_t)row * 64 + head) * 512 + tid]);
    if (tid == 0) { stats[0] = -INFINITY; stats[1] = 0.0f; }
    __syncthreads();
    float accumulator = 0.0f;
    const int live_begin = dsa_live_begin(meta);
    for (int64_t begin = 0; begin < width; begin += 64) {
        if (tid < 64) {
            int id = begin + tid < width ? indices[(size_t)row * width + begin + tid] : -1;
            bool valid = id >= live_begin && id < meta->key_count;
            int at = valid ? id % meta->capacity : 0;
            physical[tid] = valid && token_ids[at] == id ? at : -1;
        }
        __syncthreads();
        // Each warp scores 4 keys via coalesced uint4 (16B) loads, zero cross-warp barriers.
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int slot = warp + rep * 16;
            const int at = physical[slot];
            float dot = 0.0f;
            if (at >= 0) {
                const uint4* const src =
                    reinterpret_cast<const uint4*>(latent + (size_t)at * 512);
                const uint4 v0 = __ldg(src + lane);
                const uint4 v1 = __ldg(src + 32 + lane);
                if (slot < 32) {
                    uint4* const dst = reinterpret_cast<uint4*>(sl_lo[slot]);
                    dst[lane] = v0;
                    dst[32 + lane] = v1;
                }
                const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
                const int b0 = lane * 8;
                const int b1 = 256 + lane * 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w0[j]);
                    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&w1[j]);
                    dot = fmaf(query[b0 + 2 * j], __low2float(p0), dot);
                    dot = fmaf(query[b0 + 2 * j + 1], __high2float(p0), dot);
                    dot = fmaf(query[b1 + 2 * j], __low2float(p1), dot);
                    dot = fmaf(query[b1 + 2 * j + 1], __high2float(p1), dot);
                }
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    dot += __shfl_down_sync(FF_WARP_MASK, dot, delta);
                }
            }
            if (lane == 0) {
                score[slot] = at >= 0 ? dsa_direct_logit(dot) : -INFINITY;
            }
        }
        __syncthreads();
        // Warp 0 runs 64-key online softmax in parallel (2 keys/lane, 0 extra barriers).
        if (tid < 32) {
            const float s0 = score[tid];
            const float s1 = score[tid + 32];
            float bmax = fmaxf(s0, s1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor_sync(FF_WARP_MASK, bmax, off));
            }
            const float largest = fmaxf(stats[0], bmax);
            const float origin = largest == -INFINITY ? 0.0f : largest;
            const float p0 = expf(s0 - origin);
            const float p1 = expf(s1 - origin);
            score[tid] = bround(p0);
            score[tid + 32] = bround(p1);
            float bsum = p0 + p1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                bsum += __shfl_xor_sync(FF_WARP_MASK, bsum, off);
            }
            if (tid == 0) {
                const float rescale = expf(stats[0] - origin);
                stats[2] = rescale;
                stats[1] = stats[1] * rescale + bsum;
                stats[0] = largest;
            }
        }
        __syncthreads();
        accumulator *= stats[2];
        for (int slot = 0; slot < 32; ++slot) {
            if (physical[slot] >= 0) {
                accumulator = fmaf(score[slot], __bfloat162float(sl_lo[slot][tid]), accumulator);
            }
        }
        for (int slot = 32; slot < 64; ++slot) {
            const int at = physical[slot];
            if (at >= 0) {
                accumulator = fmaf(
                    score[slot], __bfloat162float(latent[(size_t)at * 512 + tid]), accumulator);
            }
        }
        __syncthreads();
    }
    if (tid == 0) dsa_direct_normalizer(stats, sinks ? sinks[head] : -INFINITY);
    __syncthreads();
    out[((size_t)row * 64 + head) * 512 + tid] =
        __float2bfloat16_rn(stats[3] > 0.0f ? (accumulator * stats[2]) * stats[2] / stats[3] : 0.0f);
#else
    __shared__ float query[512], score[64], reduction[16], stats[4];
    __shared__ int physical[64];
    query[tid] = dsa_load_half(q[((size_t)row * 64 + head) * 512 + tid]);
    if (tid == 0) { stats[0] = -INFINITY; stats[1] = 0.0f; }
    __syncthreads();
    float accumulator = 0.0f;
    for (int64_t begin = 0; begin < width; begin += 64) {
        if (tid < 64) {
            int id = begin + tid < width ? indices[(size_t)row * width + begin + tid] : -1;
            bool valid = id >= dsa_live_begin(meta) && id < meta->key_count;
            int at = valid ? id % meta->capacity : 0;
            physical[tid] = valid && token_ids[at] == id ? at : -1;
        }
        __syncthreads();
        for (int slot = 0; slot < 64; ++slot) {
            int at = physical[slot];
            float dot = at >= 0 ? query[tid] * dsa_load_half(latent[(size_t)at * 512 + tid]) : 0.0f;
            for (int delta = 16; delta > 0; delta >>= 1) dot += __shfl_down_sync(FF_WARP_MASK, dot, delta);
            if (lane == 0) reduction[warp] = dot;
            __syncthreads();
            if (tid == 0) {
                float sum = 0.0f;
                for (int w = 0; w < 16; ++w) sum += reduction[w];
                score[slot] = at >= 0 ? dsa_direct_logit(sum) : -INFINITY;
            }
            __syncthreads();
        }
        if (tid == 0) {
            float largest = stats[0];
            for (int slot = 0; slot < 64; ++slot) largest = fmaxf(largest, score[slot]);
            const float origin = largest == -INFINITY ? 0.0f : largest;
            stats[2] = expf(stats[0] - origin);
            stats[1] *= stats[2];
            for (int slot = 0; slot < 64; ++slot) {
                float probability = expf(score[slot] - origin);
                stats[1] += probability;
                score[slot] = bround(probability);
            }
            stats[0] = largest;
        }
        __syncthreads();
        accumulator *= stats[2];
        for (int slot = 0; slot < 64; ++slot) {
            int at = physical[slot];
            if (at >= 0) accumulator = fmaf(score[slot], dsa_load_half(latent[(size_t)at * 512 + tid]), accumulator);
        }
        __syncthreads();
    }
    if (tid == 0) dsa_direct_normalizer(stats, sinks ? sinks[head] : -INFINITY);
    __syncthreads();
    out[((size_t)row * 64 + head) * 512 + tid] = dsa_store_half(
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        (!isfinite(stats[3]) || !isfinite(accumulator))
            ? NAN
            : (stats[3] > 0.0f ? (accumulator * stats[2]) * stats[2] / stats[3] : 0.0f)
#else
        stats[3] > 0.0f ? (accumulator * stats[2]) * stats[2] / stats[3] : 0.0f
#endif
    );
#endif
}

extern "C" __global__ __launch_bounds__(256, 1)
void dsa_checkpoint(__nv_bfloat16* latent, __nv_bfloat16* packed,
                    __nv_bfloat16* pool_keys, int* token_ids, int* pool_ids,
                    DsaSequenceMeta* meta, __nv_bfloat16* saved_latent,
                    __nv_bfloat16* saved_packed, __nv_bfloat16* saved_pool_keys,
                    int* saved_token_ids, int* saved_pool_ids, DsaSequenceMeta* saved_meta,
                    int rows, int pool_capacity, int latent_width, int mode, int capacity, int pool_size) {
    if (mode != 0 && mode != 1) __trap();
    int tid = threadIdx.x;
    if (mode == 0 && tid < 8) ((int*)saved_meta)[tid] = ((const int*)meta)[tid];
    __syncthreads();
    int base = saved_meta->key_count;
    if (saved_meta->capacity != capacity || base < 0 || rows <= 0 || rows > capacity ||
        (int64_t)base + rows > INT_MAX || saved_meta->first_key < 0 || saved_meta->first_key > base) __trap();
    const __nv_bfloat16* source_latent = mode == 0 ? latent : saved_latent;
    const __nv_bfloat16* source_packed = mode == 0 ? packed : saved_packed;
    const __nv_bfloat16* source_pools = mode == 0 ? pool_keys : saved_pool_keys;
    __nv_bfloat16* target_latent = mode == 0 ? saved_latent : latent;
    __nv_bfloat16* target_packed = mode == 0 ? saved_packed : packed;
    __nv_bfloat16* target_pools = mode == 0 ? saved_pool_keys : pool_keys;
    for (int row = 0; row < rows; ++row) {
        int logical = base + row;
        int physical = logical % capacity;
        size_t source_at = (mode == 0 ? (size_t)physical : (size_t)row) * latent_width;
        size_t target_at = (mode == 0 ? (size_t)row : (size_t)physical) * latent_width;
        for (int d = tid; d < latent_width; d += blockDim.x) {
            target_latent[target_at + d] = source_latent[source_at + d];
        }
        size_t source_packed_at = (mode == 0 ? (size_t)physical : (size_t)row) * DSA_PACKED_WIDTH;
        size_t target_packed_at = (mode == 0 ? (size_t)row : (size_t)physical) * DSA_PACKED_WIDTH;
        for (int d = tid; d < DSA_PACKED_WIDTH; d += blockDim.x) {
            target_packed[target_packed_at + d] = source_packed[source_packed_at + d];
        }
        if (tid == 0) {
            if (mode == 0) saved_token_ids[row] = token_ids[physical];
            else token_ids[physical] = saved_token_ids[row];
        }
    }
    int pool_base = max(0, base - saved_meta->first_key) / pool_size;
    int pool_count = rows / pool_size + (rows % pool_size != 0) + 1;
    for (int row = 0; row < pool_count; ++row) {
        int physical = (pool_base + row) % pool_capacity;
        size_t source_at = (mode == 0 ? (size_t)physical : (size_t)row) * DSA_INDEX_DIM;
        size_t target_at = (mode == 0 ? (size_t)row : (size_t)physical) * DSA_INDEX_DIM;
        for (int d = tid; d < DSA_INDEX_DIM; d += blockDim.x) {
            target_pools[target_at + d] = source_pools[source_at + d];
        }
        if (tid == 0) {
            if (mode == 0) saved_pool_ids[row] = pool_ids[physical];
            else pool_ids[physical] = saved_pool_ids[row];
        }
    }
    __syncthreads();
    if (mode == 1 && tid < 8) ((int*)meta)[tid] = ((const int*)saved_meta)[tid];
}
