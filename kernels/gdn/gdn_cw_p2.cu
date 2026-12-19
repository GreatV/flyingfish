// GDN chunkwise prefill as two kernels, C = 64, with FP32 accumulators.
// Stage H uses BF16 high/residual Q/K terms for 32 value heads.
//
//   Q/K sources are expanded FP32 [M,HV,128], with Q already scaled.
//   beta and g are FP32.
//
//   stage A  grid (nchunk, P2_HEADS): gates and the cumsum, A = -tril(...), the blocked
//             (I-A)^-1 with both merge levels, U = T@(beta.V) for all DV columns,
//             W = T@(beta.K.e^G) materialized bf16, qk, and the FP32[64] vectors
//             Gc, Be, Sc.
//   stage H  grid (4, P2_HEADS), 32-wide value strips: the chunk loop in order with
//             S[:, j0:j0+32] in registers; WS = W@S, v_new = U - WS, out, and the
//             state update. S is written back at the end.
//   K and Q 16-row panels reuse dead sT and sV bytes. The BF16 K B operand stays global.
//
// The workspace slot of one (chunk, head) is GDN_CW_P2_SLOT_BYTES at
// ws + (chunk * P2_HEADS + head) * GDN_CW_P2_SLOT_BYTES, in this byte order:
//   P2_OFF_W   0      W  bf16[64][128]  row stride 128   A writes, H reads
//   P2_OFF_U   16384  U  fp32[64][128]  row stride 128   A writes, H reads
//   P2_OFF_QK  49152  qk bf16[64][72]   row stride 72    A writes, H reads
//   P2_OFF_GC  58368  Gc fp32[64]                        A writes, H reads
//   P2_OFF_BE  58624  Be fp32[64]                        A writes
//   P2_OFF_SC  58880  Sc fp32[64]                        A writes
// The qk row stride is P1_T_LD so p1_a_sbf reads it in place.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "../quant/q38_contract.cuh"

#include "gdn_cw_p1_layout.h"
#include "gdn_cw_p2_layout.h"

#define P2_C       64     // chunk rows
#define P2_SUB     16     // UT inverse diagonal block
#define P2_THREADS 256
#define P2_WARPS   (P2_THREADS / 32)
#define P2_DK      128
#define P2_DV      128
#ifndef GDN_HEADS
#define GDN_HEADS 48
#endif
#define P2_HEADS GDN_HEADS
#define P2_MT      (P2_C / 16)          // row tiles of 16
#define P2_NT_C    (P2_C / 8)           // column tiles of 8 in the [C][C] products
#define P2_VL      72                    // sV row stride for the CHUNK axis, bf16 (+8 off 64)
#define P2_VLDK    136                   // sV row stride for the d_k axis, bf16 (+8 off 128)
#define P2_A_LD    68                    // sA row stride, floats (+4 off 64)
#define P2_T_LD    72                    // sT row stride, bf16 (+8 off 64)
#define P2_PANEL_LD 132                  // 16-row FP32 K/Q panel stride (+4 off 128)
#define P2_QPANEL_LD 136                 // 16-row BF16 Q panel stride (+8 off 128)

// One arena for both stages, in order: sA | sT | sV | sVn | sG | sBeta | sSc.
#ifdef GDN_COMPACT_QK
#define P2_QK_ROW (16 * P2_DK)
#define P2_SOURCE_HEAD(h) ((h) / 3)
using AQuery = __nv_bfloat16;
using AKey = __nv_bfloat16;
#else
#define P2_QK_ROW (P2_HEADS * P2_DK)
#define P2_SOURCE_HEAD(h) (h)
using AQuery = float;
using AKey = float;
#endif
#define P2_QUERY_SCALE 1.0f

#define P2_SMEM_BYTES GDN_CW_P2_SMEM_BYTES

static_assert(P2_SMEM_BYTES == P2_C * P2_A_LD * 4 + P2_C * P2_T_LD * 2 + P2_C * P2_VL * 2
                  + P2_C * 32 * 4 + 3 * P2_C * 4,
              "kernel arena and gdn_cw_p2_layout.h disagree on the shared-memory size");
static_assert(GDN_CW_P2_SLOT_BYTES == 16384 + 32768 + 9216 + 3 * 256,
              "workspace slot size disagrees with the field offsets below");
static_assert(16 * P2_PANEL_LD * 4 <= P2_C * P2_T_LD * 2, "fp32 panel exceeds sT");
static_assert(16 * P2_PANEL_LD * 4 <= P2_C * P2_VL * 2, "fp32 panel exceeds sV");
static_assert(16 * P2_QPANEL_LD * 2 <= P2_C * P2_VL * 2, "bf16 q panel exceeds sV");
static_assert(P2_PANEL_LD % 32 == 4, "fp32 panel bank residue");
static_assert((P2_QPANEL_LD / 2) % 32 == 4, "bf16 panel bank residue");

#define P2_SLOT_BYTES GDN_CW_P2_SLOT_BYTES
#define P2_OFF_W      0
#define P2_OFF_U      16384
#define P2_OFF_QK     49152
#define P2_OFF_GC     58368
#define P2_OFF_BE     58624
#define P2_OFF_SC     58880

// Stage H value strip width and stage A U column tile width.
#define P2_VW        32
#define P2_VT        8

#include "gdn_cw_frag.cuh"

// A Q/K source element in FP32: F32 as stored, a 16-bit word through __bfloat162float.
__device__ __forceinline__ float p1_widen(float x) { return x; }
__device__ __forceinline__ float p1_widen(__nv_bfloat16 x) { return __bfloat162float(x); }

// A from Q/K source rows, one scale per row (beta, and the q liveness mask): register 1 is the
// +8 row at the low columns and register 2 the base row at the +8 columns. `qscale` is
// 1.0f for the prepared Q/K sources, applied before the row scale.
template<bool Residual = false, typename T>
__device__ __forceinline__ AFrag p1_a_rows(const T* lo, const T* hi,
                                           int col0, int t2, float qscale,
                                           float s_lo, float s_hi) {
    AFrag f;
    f.r[0] = p1_pack<Residual>(p1_widen(lo[col0 + t2]) * qscale * s_lo,
                     p1_widen(lo[col0 + t2 + 1]) * qscale * s_lo);
    f.r[1] = p1_pack<Residual>(p1_widen(hi[col0 + t2]) * qscale * s_hi,
                     p1_widen(hi[col0 + t2 + 1]) * qscale * s_hi);
    f.r[2] = p1_pack<Residual>(p1_widen(lo[col0 + t2 + 8]) * qscale * s_lo,
                     p1_widen(lo[col0 + t2 + 9]) * qscale * s_lo);
    f.r[3] = p1_pack<Residual>(p1_widen(hi[col0 + t2 + 8]) * qscale * s_hi,
                     p1_widen(hi[col0 + t2 + 9]) * qscale * s_hi);
    return f;
}

// B from a row-major Q/K source: fragment row n, columns 2tig + {0,1} and +8.
template<typename T>
__device__ __forceinline__ BFrag p1_b_rows(const T* p, int ld, int n, int col0,
                                           int t2, float s0, float s1, float s8, float s9) {
    const T* r = p + (size_t)n * ld;
    BFrag f;
    f.r[0] = p1_pack(p1_widen(r[col0 + t2]) * s0, p1_widen(r[col0 + t2 + 1]) * s1);
    f.r[1] = p1_pack(p1_widen(r[col0 + t2 + 8]) * s8,
                     p1_widen(r[col0 + t2 + 9]) * s9);
    return f;
}

// 16 rows x 128 columns. A dead row stores 0. Padding columns 128..131 are unread.
__device__ __forceinline__ void p2_store_f32_panel(float* panel, const float* rows, size_t rstride,
                                                   int row0, int valid, int begin, int tid) {
    for (int i = tid; i < 16 * P2_DK; i += P2_THREADS) {
        const int r = i / P2_DK;
        const int c = i - r * P2_DK;
        const int gr = row0 + begin + r;
        panel[(size_t)r * P2_PANEL_LD + c] =
            gr < valid ? rows[(size_t)gr * rstride + c] : 0.0f;
    }
}

#ifdef GDN_COMPACT_QK
__device__ __forceinline__ void p2_store_bf16_panel(__nv_bfloat16* panel, const __nv_bfloat16* rows,
                                                    size_t rstride, int row0, int valid, int begin,
                                                    int tid) {
    for (int i = tid; i < 16 * P2_DK; i += P2_THREADS) {
        const int r = i / P2_DK;
        const int c = i - r * P2_DK;
        const int gr = row0 + begin + r;
        panel[(size_t)r * P2_QPANEL_LD + c] =
            gr < valid ? rows[(size_t)gr * rstride + c] : __float2bfloat16_rn(0.0f);
    }
}
#endif

__device__ __forceinline__ float p2_kbg_panel(const float* panel, int local, int col, float scale) {
    return panel[(size_t)local * P2_PANEL_LD + col] * scale;
}

// Dead rows return before the load. sDec[ci] is exp(G_last - G_ci) on a live row.
__device__ __forceinline__ float p2_kdec_scaled(const float* kh, size_t ld, int row0, int valid,
                                                int ci, int col, const float* sDec) {
    const int gr = row0 + ci;
    if (gr >= valid) return 0.0f;
    return kh[(size_t)gr * ld + col] * sDec[ci];
}

template<bool Residual = false>
__device__ __forceinline__ AFrag p2_a_kdec_dec(const float* kh, size_t ld, int row0, int valid,
                                               const float* sDec, int dk, int t2) {
    const int c0 = t2;
    AFrag f;
    f.r[0] = p1_pack<Residual>(p2_kdec_scaled(kh, ld, row0, valid, c0, dk, sDec),
                               p2_kdec_scaled(kh, ld, row0, valid, c0 + 1, dk, sDec));
    f.r[1] = p1_pack<Residual>(p2_kdec_scaled(kh, ld, row0, valid, c0, dk + 8, sDec),
                               p2_kdec_scaled(kh, ld, row0, valid, c0 + 1, dk + 8, sDec));
    f.r[2] = p1_pack<Residual>(p2_kdec_scaled(kh, ld, row0, valid, c0 + 8, dk, sDec),
                               p2_kdec_scaled(kh, ld, row0, valid, c0 + 9, dk, sDec));
    f.r[3] = p1_pack<Residual>(p2_kdec_scaled(kh, ld, row0, valid, c0 + 8, dk + 8, sDec),
                               p2_kdec_scaled(kh, ld, row0, valid, c0 + 9, dk + 8, sDec));
    return f;
}

// The arena is sA | sT | sV | sVn | sG | sBeta | sSc; sV is [output column] x
// [reduction] (P2_VL, p1_b_sbf).
struct P2Arena {
    float* sA;
    __nv_bfloat16* sT;
    __nv_bfloat16* sV;
    float* sVn;
    float* sG;
    float* sBeta;
    float* sSc;
};

__device__ __forceinline__ P2Arena p2_arena(char* smem) {
    P2Arena a;
    a.sA = reinterpret_cast<float*>(smem);
    a.sT = reinterpret_cast<__nv_bfloat16*>(a.sA + P2_C * P2_A_LD);
    a.sV = a.sT + P2_C * P2_T_LD;
    a.sVn = reinterpret_cast<float*>(a.sV + P2_C * P2_VL);
    // sVn doubles as the 16->32 merge's second-product BF16 staging: the fp32
    // intermediate takes its first 1024 B, the transposed T[a,a] the second half.
    a.sG = a.sVn + P2_C * P2_VW;
    a.sBeta = a.sG + P2_C;
    a.sSc = a.sBeta + P2_C;
    return a;
}

// The slot of one (chunk, head); slots are contiguous and in that order.
__device__ __forceinline__ char* p2_slot(char* ws, int chunk, int head) {
    return ws + ((size_t)chunk * P2_HEADS + (size_t)head) * P2_SLOT_BYTES;
}

// Global metadata bounds the request; row_base and group_rows bound this slot group.
__device__ __forceinline__ int p2_valid_rows(const Q38SequenceFields* meta,
                                           int max_rows, int row_base, int group_rows) {
    const int prefix = meta->prefix;
    const int valid_rows = meta->valid_rows;
    if (valid_rows <= 0 || valid_rows > max_rows || prefix < 0 || meta->causal != 1
        || meta->capacity < valid_rows || prefix > meta->capacity - valid_rows
        || meta->key_count != prefix + valid_rows
        || group_rows <= 0 || group_rows > max_rows || row_base < 0
        || row_base % P2_C != 0 || row_base > max_rows - group_rows
        || (row_base + group_rows != max_rows && group_rows % P2_C != 0)) {
        __trap();
    }
    return row_base < valid_rows ? min(group_rows, valid_rows - row_base) : 0;
}


// Stage A: one CTA per (chunk, head); no S dependency. Grid x is ceil(max_rows / P2_C);
// CTAs past the valid chunks exit before the first barrier.
extern "C" __global__ __launch_bounds__(P2_THREADS, 1)
void gdn_cw_p2_stage_a(const AQuery* __restrict__ q,
                       const float* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v,  // BF16 [M, HEADS, DV] VALUE heads
                       const float* __restrict__ beta,// FP32 [M, HEADS]
                       const float* __restrict__ g,   // FP32 [M, HEADS]
                       char* __restrict__ ws,
                       const Q38SequenceFields* __restrict__ meta,
                       int max_rows, int row_base, int group_rows,
                       uint32_t v_row_stride
#ifdef GDN_COMPACT_QK
                       , const __nv_bfloat16* __restrict__ k_bf16
#endif
                       ) {
    const int head = blockIdx.y;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = CW_GID(lane);
    const int t2 = CW_T2(lane);

    const bool aligned = (reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)
                          | reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(beta)
                          | reinterpret_cast<uintptr_t>(g)
                          | reinterpret_cast<uintptr_t>(ws)) % 256 == 0;
    if (v_row_stride <= 0) __trap();
    if (blockDim.x != P2_THREADS || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1
        || gridDim.y != P2_HEADS || !aligned) {
        __trap();
        return;
    }
    const int valid_rows = p2_valid_rows(meta, max_rows, row_base, group_rows);
    const int nchunk = (valid_rows + P2_C - 1) / P2_C;
    if (chunk >= nchunk) return;
    const int row0 = chunk * P2_C;
#ifdef GDN_COMPACT_QK
    if (!k_bf16 || reinterpret_cast<uintptr_t>(k_bf16) % 256 != 0) { __trap(); return; }
#endif
    const size_t source_base = static_cast<size_t>(row_base);
    q += source_base * P2_QK_ROW;
    k += source_base * P2_QK_ROW;
    v += source_base * v_row_stride;
    beta += source_base * P2_HEADS;
    g += source_base * P2_HEADS;
#ifdef GDN_COMPACT_QK
    k_bf16 += source_base * P2_QK_ROW;
#endif

    extern __shared__ __align__(16) char p2_smem[];
    const P2Arena ar = p2_arena(p2_smem);
    float* const sA = ar.sA;
    __nv_bfloat16* const sT = ar.sT;
    __nv_bfloat16* const sV = ar.sV;
    float* const sVn = ar.sVn;
    __nv_bfloat16* const sVnB = reinterpret_cast<__nv_bfloat16*>(sVn);
    float* const sG = ar.sG;
    float* const sBeta = ar.sBeta;
    float* const sSc = ar.sSc;

    // Q/K source rows follow P2_QK_ROW; V rows are v_row_stride elements apart.
    constexpr size_t rstride = P2_QK_ROW;
    const float* const kh = k + (size_t)P2_SOURCE_HEAD(head) * P2_DK;
    const AQuery* const qh = q + (size_t)P2_SOURCE_HEAD(head) * P2_DK;
#ifdef GDN_COMPACT_QK
    const AKey* const kb = k_bf16 + (size_t)P2_SOURCE_HEAD(head) * P2_DK;
#else
    const AKey* const kb = kh;
#endif
    const __nv_bfloat16* const vh = v + (size_t)head * P2_DV;
    const float qscale = P2_QUERY_SCALE;

    char* const slot = p2_slot(ws, chunk, head);

    // ---- gates and the in-chunk cumsum; the in-place scan runs on one thread.
    for (int r = tid; r < P2_C; r += P2_THREADS) {
        const int gr = row0 + r;
        sBeta[r] = gr < valid_rows ? beta[(size_t)gr * P2_HEADS + head] : 0.0f;
        sG[r]   = gr < valid_rows ? g[(size_t)gr * P2_HEADS + head] : 0.0f;
    }
    __syncthreads();
    if (tid == 0)
        for (int r = 1; r < P2_C; ++r) sG[r] += sG[r - 1];
    __syncthreads();
    for (int r = tid; r < P2_C; r += P2_THREADS)
        sSc[r] = sBeta[r] * __expf(sG[r]);

    // ---- A = -tril( (bf16(beta.K) @ bf16(K)^T) . exp(G_j - G_i), -1 ) -> sA
    // FP32 K panel of one 16-row M tile, in sT. nt = warp. ks stays the inner reduction.
    __syncthreads();
    {
        float* const kpanel = reinterpret_cast<float*>(sT);
        for (int mt = 0; mt < P2_MT; ++mt) {
            p2_store_f32_panel(kpanel, kh, rstride, row0, valid_rows, mt * 16, tid);
            __syncthreads();
            const int nt = warp;
            const int cl = mt * 16 + gid, ch = cl + 8, bn = nt * 8 + gid;
            const float* al = kpanel + (size_t)gid * P2_PANEL_LD;
            const float* ah = kpanel + (size_t)(gid + 8) * P2_PANEL_LD;
            const AKey* bp = kb + (size_t)((row0 + bn) < valid_rows ? row0 + bn : row0) * rstride;
            const float sl = sBeta[cl], sh = sBeta[ch];     // zero on a dead row
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < P2_DK / 16; ++ks) {
                const AFrag a = p1_a_rows(al, ah, ks * 16, t2, 1.0f, sl, sh);
                const BFrag b = p1_b_rows(bp, P2_DK, 0, ks * 16, t2, 1.0f, 1.0f, 1.0f, 1.0f);
                CW_MMA(d, a, b);
            }
            p1_store_f32(sA, P2_A_LD, mt * 16, nt * 8, gid, t2, d);
            __syncthreads();
        }
    }
    // tril is applied again after the exp: exp of a masked entry is 1.0.
    for (int idx = tid; idx < P2_C * P2_C; idx += P2_THREADS) {
        const int j = idx / P2_C, i = idx - j * P2_C;
        sA[j * P2_A_LD + i] = j > i ? -sA[j * P2_A_LD + i] * __expf(sG[j] - sG[i]) : 0.0f;
    }
    __syncthreads();

    // ---- T = (I - A)^-1, blocked: 16x16 FP32 leaves by forward substitution, then
    // 16->32 and 32->64 merges. One warp per diagonal block, lane j = row j; row r reads
    // the final rows m < r through __shfl_sync(lw, t[j], m) in an ascending-m fma chain.
    // All lanes in lw execute every shuffle; lanes 16..31 do not participate.
    {
        const unsigned lw = (1u << P2_SUB) - 1u;   // the 16 leaf lanes
        if (warp < P2_C / P2_SUB && lane < P2_SUB) {
            // Columns are within the diagonal block's column window c0.
            const int c0 = warp * P2_SUB;
            float t[P2_SUB];
            #pragma unroll
            for (int j = 0; j < P2_SUB; ++j)
                t[j] = sA[(size_t)(warp * P2_SUB + lane) * P2_A_LD + c0 + j];
            __syncwarp(lw);
#if defined(GDN_COMPACT_QK) && __CUDA_ARCH__ == 1210
            // Pivot m broadcasts its final columns j < m while t[m] still holds A[row,m].
            #pragma unroll
            for (int m = 1; m < P2_SUB - 1; ++m) {
                #pragma unroll
                for (int j = 0; j < m; ++j) {
                    const float tmj = __shfl_sync(lw, t[j], m);
                    if (lane > m) t[j] = fmaf(t[m], tmj, t[j]);
                }
            }
#else
            for (int step = 1; step < P2_SUB; ++step) {
                float acc[P2_SUB];
                if (lane == step)
                    #pragma unroll
                    for (int j = 0; j < step; ++j) acc[j] = t[j];
                #pragma unroll
                for (int j = 0; j < P2_SUB; ++j) {
                    if (j < step)
                        #pragma unroll
                        for (int m = j + 1; m < P2_SUB; ++m) {
                            if (m < step) {
                                const float tmj = __shfl_sync(lw, t[j], m);
                                if (lane == step) acc[j] = fmaf(t[m], tmj, acc[j]);
                            }
                        }
                }
                if (lane == step)
                    #pragma unroll
                    for (int j = 0; j < step; ++j) t[j] = acc[j];
                __syncwarp(lw);
            }
#endif
            #pragma unroll
            for (int j = 0; j < P2_SUB; ++j)
                sA[(size_t)(warp * P2_SUB + lane) * P2_A_LD + c0 + j] = t[j];
        }
    }
    __syncthreads();
    for (int r = tid; r < P2_C; r += P2_THREADS) sA[r * P2_A_LD + r] += 1.0f;
    __syncthreads();   // the encode reads all of sA, including the incremented diagonal
    for (int idx = tid; idx < P2_C * P2_C; idx += P2_THREADS) {
        const int r = idx / P2_C, cc = idx - r * P2_C;
        sT[r * P2_T_LD + cc] = __float2bfloat16_rn(sA[r * P2_A_LD + cc]);
    }
    __syncthreads();

    // ---- merges: L = I - A gives L21 = -A21, so each level is
    // T[b,a] = T[b,b] @ A[b,a] @ T[a,a] with no leading sign.
    for (int p = 0; p < P2_C / (2 * P2_SUB); ++p) {
        const int a0 = p * 2 * P2_SUB, b0 = a0 + P2_SUB;
        __syncthreads();
        // Merge operands are staged as [output column][reduction]: A[b,a] as [a][b] and
        // T[a,a] as [a'][a]. The off-diagonal block of sA still holds the original A.
        for (int idx = tid; idx < P2_SUB * P2_SUB; idx += P2_THREADS) {
            const int bl = idx / P2_SUB, al = idx - bl * P2_SUB;
            sV[al * 32 + bl] = __float2bfloat16_rn(
                sA[(size_t)(b0 + bl) * P2_A_LD + (a0 + al)]);
        }
        __syncthreads();
        if (warp < 2) {                       // 2 column tiles of a 16-wide block
            const int nt = warp;              // tile a in [nt*8, nt*8+8)
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const AFrag a = p1_a_sbf(sT, P2_T_LD, b0, b0, gid, t2);
            const BFrag b = p1_b_sbf(sV, 32, gid + nt * 8, 0, t2);
            CW_MMA(d, a, b);
            p1_store_f32(sVn, P2_SUB, 0, nt * 8, gid, t2, d);
        }
        __syncthreads();
        for (int idx = tid; idx < P2_SUB * P2_SUB; idx += P2_THREADS) {
            const int al = idx / P2_SUB, bl = idx - al * P2_SUB;
            // memory[n=a][k=a'] holds T11[a'][a]: destination [al][bl], source
            // [b=a'][a=al] of sT.
            sVnB[512 + al * 32 + bl] = sT[(size_t)(a0 + bl) * P2_T_LD + (a0 + al)];
        }
        __syncthreads();
        if (warp < 2) {
            const int nt = warp;              // tile a in [nt*8, nt*8+8)
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const AFrag a = p1_a_sf32(sVn, P2_SUB, 0, 0, gid, t2);
            const BFrag b = p1_b_sbf(sVnB + 512, 32, gid + nt * 8, 0, t2);
            CW_MMA(d, a, b);
            p1_store_bf16(sT, P2_T_LD, b0, a0 + nt * 8, gid, t2, d);
        }
        __syncthreads();
    }
    {   // 32 -> 64. The (x@y) intermediate goes to sA[0:32][32:64], strictly ABOVE
        // A's lower triangle and so disjoint from A[32:64][0:32].
        const int mt = warp / 4, nt = warp - (warp / 4) * 4;
        // A[32:64][0:32] transposed into sV as [a][b].
        for (int idx = tid; idx < 32 * 32; idx += P2_THREADS) {
            const int bl = idx / 32, al = idx - bl * 32;
            sV[al * 64 + bl] = __float2bfloat16_rn(sA[(size_t)(32 + bl) * P2_A_LD + al]);
        }
        __syncthreads();
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // Both products reduce over a 32-wide axis: two 16-wide k-steps.
        #pragma unroll
        for (int ks = 0; ks < P2_C / (2 * P2_SUB); ++ks) {
            const AFrag a = p1_a_sbf(sT, P2_T_LD, 32 + mt * 16, 32 + ks * 16, gid, t2);
            // The staged tile is indexed by the local b.
            const BFrag b = p1_b_sbf(sV, 64, nt * 8 + gid, ks * 16, t2);
            CW_MMA(d, a, b);
        }
        p1_store_f32(sA, P2_A_LD, mt * 16, 32 + nt * 8, gid, t2, d);
        __syncthreads();
        for (int idx = tid; idx < 32 * 32; idx += P2_THREADS) {
            const int bl = idx / 32, al = idx - bl * 32;
            sV[al * 64 + 32 + bl] = sT[(size_t)(bl) * P2_T_LD + al];
        }
        __syncthreads();
        float e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < P2_C / (2 * P2_SUB); ++ks) {
            const AFrag a = p1_a_sf32(sA, P2_A_LD, mt * 16, 32 + ks * 16, gid, t2);
            const BFrag b = p1_b_sbf(sV, 64, nt * 8 + gid, 32 + ks * 16, t2);
            CW_MMA(e, a, b);
        }
        p1_store_bf16(sT, P2_T_LD, 32 + mt * 16, nt * 8, gid, t2, e);
        __syncthreads();
    }

    float* const wU = reinterpret_cast<float*>(slot + P2_OFF_U);
#if defined(GDN_COMPACT_QK) && __CUDA_ARCH__ == 1210
    // U = T @ (beta . V), two 64-column panels. Each warp owns eight columns.
    for (int cb = 0; cb < P2_DV; cb += P2_C) {
        for (int idx = tid; idx < P2_C * P2_C; idx += P2_THREADS) {
            const int r = idx / P2_C, cc = idx % P2_C;
            const int gr = row0 + r;
            sV[cc * P2_VL + r] = __float2bfloat16_rn(
                gr < valid_rows
                    ? __bfloat162float(vh[(size_t)gr * v_row_stride + cb + cc]) * sBeta[r]
                    : 0.0f);
        }
        __syncthreads();
        const int col = warp * 8;
        #pragma unroll
        for (int mt = 0; mt < P2_MT; ++mt) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < P2_C / 16; ++ks) {
                const AFrag a = p1_a_sbf(sT, P2_T_LD, mt * 16, ks * 16, gid, t2);
                const BFrag b = p1_b_sbf(sV, P2_VL, col + gid, ks * 16, t2);
                CW_MMA(d, a, b);
            }
            float* dst = wU + (mt * 16 + gid) * P2_DV + cb + col + t2;
            *reinterpret_cast<float2*>(dst) = make_float2(d[0], d[1]);
            *reinterpret_cast<float2*>(dst + 8 * P2_DV) = make_float2(d[2], d[3]);
        }
        __syncthreads();
    }
#else
    for (int cb = 0; cb < P2_DV / P2_VT; ++cb) {
        for (int idx = tid; idx < P2_C * P2_VT; idx += P2_THREADS) {
            const int r = idx / P2_VT, cc = idx - r * P2_VT;
            const int gr = row0 + r;
            sV[cc * P2_VL + r] = __float2bfloat16_rn(
                gr < valid_rows
                    ? __bfloat162float(vh[(size_t)gr * (size_t)v_row_stride
                                            + cb * P2_VT + cc])
                          * sBeta[r]
                    : 0.0f);
        }
        __syncthreads();
        for (int tile = warp; tile < P2_MT; tile += P2_WARPS) {
            const int mt = tile;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < P2_C / 16; ++ks) {
                const AFrag a = p1_a_sbf(sT, P2_T_LD, mt * 16, ks * 16, gid, t2);
                const BFrag b = p1_b_sbf(sV, P2_VL, gid, ks * 16, t2);
                CW_MMA(d, a, b);
            }
            p1_store_f32(sVn, P2_VT, mt * 16, 0, gid, t2, d);
        }
        __syncthreads();
        for (int idx = tid; idx < P2_C * P2_VT; idx += P2_THREADS) {
            const int r = idx / P2_VT, cc = idx - r * P2_VT;
            wU[r * P2_DV + cb * P2_VT + cc] = sVn[r * P2_VT + cc];
        }
        __syncthreads();
    }
#endif

    // ---- W = T @ (beta . K . e^G), materialized bf16 for stage H's A fragment.
    // One FP32 K panel per cs in sV. Each ks accumulator adds cs in order 0..3.
    __nv_bfloat16* const wW = reinterpret_cast<__nv_bfloat16*>(slot + P2_OFF_W);
    {
        float* const kpanel = reinterpret_cast<float*>(sV);
        float w0s[P2_DK / 16][4];
        float w1s[P2_DK / 16][4];
        if (warp < P2_MT) {
            #pragma unroll
            for (int ks = 0; ks < P2_DK / 16; ++ks) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w0s[ks][i] = 0.0f;
                    w1s[ks][i] = 0.0f;
                }
            }
        }
        for (int cs = 0; cs < P2_C / 16; ++cs) {
            p2_store_f32_panel(kpanel, kh, rstride, row0, valid_rows, cs * 16, tid);
            __syncthreads();
            if (warp < P2_MT) {
                const int mt = warp;
                const int c0 = cs * 16 + t2;
                #pragma unroll
                for (int ks = 0; ks < P2_DK / 16; ++ks) {
                    const AFrag a = p1_a_sbf(sT, P2_T_LD, mt * 16, cs * 16, gid, t2);
                    // B is transposed: fragment row is d_k, columns are the panel's local rows.
                    const int dk0 = ks * 16 + gid;
                    const BFrag b0{ {p1_pack(p2_kbg_panel(kpanel, t2, dk0, sSc[c0]),
                                             p2_kbg_panel(kpanel, t2 + 1, dk0, sSc[c0 + 1])),
                                    p1_pack(p2_kbg_panel(kpanel, t2 + 8, dk0, sSc[c0 + 8]),
                                            p2_kbg_panel(kpanel, t2 + 9, dk0, sSc[c0 + 9]))} };
                    const BFrag b1{ {p1_pack(p2_kbg_panel(kpanel, t2, dk0 + 8, sSc[c0]),
                                             p2_kbg_panel(kpanel, t2 + 1, dk0 + 8, sSc[c0 + 1])),
                                    p1_pack(p2_kbg_panel(kpanel, t2 + 8, dk0 + 8, sSc[c0 + 8]),
                                            p2_kbg_panel(kpanel, t2 + 9, dk0 + 8, sSc[c0 + 9]))} };
                    CW_MMA(w0s[ks], a, b0);
                    CW_MMA(w1s[ks], a, b1);
                }
            }
            __syncthreads();
        }
        if (warp < P2_MT) {
            const int mt = warp;
            #pragma unroll
            for (int ks = 0; ks < P2_DK / 16; ++ks) {
                const float g0[4] = {w0s[ks][0], w0s[ks][1], w0s[ks][2], w0s[ks][3]};
                const float g1[4] = {w1s[ks][0], w1s[ks][1], w1s[ks][2], w1s[ks][3]};
                p1_store_bf16(wW, P2_DK, mt * 16, ks * 16, gid, t2, g0);
                p1_store_bf16(wW, P2_DK, mt * 16, ks * 16 + 8, gid, t2, g1);
            }
        }
    }
    __syncthreads();

    // ---- qk = (bf16(q) @ bf16(K)^T) . exp(G_j - G_i), tril with the diagonal,
    // into sA, then to the ws slot. Q panel is in sV. K's B operand stays global.
    __syncthreads();
    {
#ifdef GDN_COMPACT_QK
        __nv_bfloat16* const qpanel = sV;
#else
        float* const qpanel = reinterpret_cast<float*>(sV);
#endif
        for (int mt = 0; mt < P2_MT; ++mt) {
#ifdef GDN_COMPACT_QK
            p2_store_bf16_panel(qpanel, qh, rstride, row0, valid_rows, mt * 16, tid);
#else
            p2_store_f32_panel(qpanel, qh, rstride, row0, valid_rows, mt * 16, tid);
#endif
            __syncthreads();
            const int nt = warp;
            const int cl = mt * 16 + gid, ch = cl + 8, bn = nt * 8 + gid;
#ifdef GDN_COMPACT_QK
            const AQuery* al = qpanel + (size_t)gid * P2_QPANEL_LD;
            const AQuery* ah = qpanel + (size_t)(gid + 8) * P2_QPANEL_LD;
#else
            const AQuery* al = qpanel + (size_t)gid * P2_PANEL_LD;
            const AQuery* ah = qpanel + (size_t)(gid + 8) * P2_PANEL_LD;
#endif
            const AKey* bp = kb + (size_t)((row0 + bn) < valid_rows ? row0 + bn : row0) * rstride;
            const float sl = (row0 + cl) < valid_rows ? 1.0f : 0.0f;
            const float sh = (row0 + ch) < valid_rows ? 1.0f : 0.0f;
            const float sb = (row0 + bn) < valid_rows ? 1.0f : 0.0f;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < P2_DK / 16; ++ks) {
                const AFrag a = p1_a_rows(al, ah, ks * 16, t2, qscale, sl, sh);
                const BFrag b = p1_b_rows(bp, P2_DK, 0, ks * 16, t2, sb, sb, sb, sb);
                CW_MMA(d, a, b);
            }
            p1_store_f32(sA, P2_A_LD, mt * 16, nt * 8, gid, t2, d);
            __syncthreads();
        }
    }
    for (int idx = tid; idx < P2_C * P2_C; idx += P2_THREADS) {
        const int j = idx / P2_C, i = idx - j * P2_C;
        sA[j * P2_A_LD + i] = j >= i ? sA[j * P2_A_LD + i] * __expf(sG[j] - sG[i]) : 0.0f;
    }
    __syncthreads();
    for (int idx = tid; idx < P2_C * P2_C; idx += P2_THREADS) {
        const int r = idx / P2_C, cc = idx - r * P2_C;
        reinterpret_cast<__nv_bfloat16*>(slot + P2_OFF_QK)[r * P2_T_LD + cc] =
            __float2bfloat16_rn(sA[r * P2_A_LD + cc]);
    }

    // ---- the FP32[64] vectors stage H reads.
    float* const wGc = reinterpret_cast<float*>(slot + P2_OFF_GC);
    float* const wBe = reinterpret_cast<float*>(slot + P2_OFF_BE);
    float* const wSc = reinterpret_cast<float*>(slot + P2_OFF_SC);
    for (int r = tid; r < P2_C; r += P2_THREADS) {
        wGc[r] = sG[r];
        wBe[r] = sBeta[r];
        wSc[r] = sSc[r];
    }
}


// Stage H: one CTA per (32-wide value strip, head), the chunk loop in order,
// S[:, j0:j0+32] in registers. v, beta and g are not read.
extern "C" __global__ __launch_bounds__(P2_THREADS, 1)
void gdn_cw_p2_stage_h(const float* __restrict__ q,
                       const float* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v,
                       const float* __restrict__ beta,
                       const float* __restrict__ g,
                       float* __restrict__ S,            // FP32 [HEADS, DK, DV]
                       __nv_bfloat16* __restrict__ out,  // BF16 [rows, HEADS, DV]
                       char* __restrict__ ws,
                       const Q38SequenceFields* __restrict__ meta,
                       int max_rows, int row_base, int group_rows) {
    const int head = blockIdx.y;
    const int j0 = blockIdx.x * P2_VW;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = CW_GID(lane);
    const int t2 = CW_T2(lane);
    constexpr int NT = P2_VW / 8;   // 8-column value tiles of the 32-wide strip

    const bool aligned = (reinterpret_cast<uintptr_t>(k)
                          | reinterpret_cast<uintptr_t>(S)
                          | reinterpret_cast<uintptr_t>(out)
                          | reinterpret_cast<uintptr_t>(ws)) % 256 == 0;
    if (blockDim.x != P2_THREADS || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1
        || gridDim.y != P2_HEADS || gridDim.x * P2_VW != P2_DV || !aligned) {
        __trap();
        return;
    }
    const int valid_rows = p2_valid_rows(meta, max_rows, row_base, group_rows);
    if (valid_rows == 0) return;
    q += static_cast<size_t>(row_base) * P2_QK_ROW;
    k += static_cast<size_t>(row_base) * P2_QK_ROW;
    out += static_cast<size_t>(row_base) * P2_HEADS * P2_DV;

    extern __shared__ __align__(16) char p2_smem[];
    const P2Arena ar = p2_arena(p2_smem);
    float* const sA = ar.sA;
    float* const sQ = reinterpret_cast<float*>(ar.sT);
    __nv_bfloat16* const sV = ar.sV;
    float* const sVn = ar.sVn;
    float* const sG = ar.sG;
    float* const sSc = ar.sSc;

    constexpr size_t rstride = P2_QK_ROW;
    const float* const kh = k + (size_t)P2_SOURCE_HEAD(head) * P2_DK;
    const float* const qh = q + (size_t)P2_SOURCE_HEAD(head) * P2_DK;
    const float qscale = P2_QUERY_SCALE;

    // S[:, j0:j0+VW] stays in registers for the whole call; every index into Sr is
    // compile-time.
    float Sr[2][NT][2];
    {
        // Warp w owns d_k rows 16w..16w+15.
        float* srow = S + (size_t)head * P2_DK * P2_DV
                    + (size_t)warp * 16 * P2_DV + j0 + gid * P2_DV + t2;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                Sr[0][nt][c] = srow[8 * nt + c];
                Sr[1][nt][c] = srow[8 * nt + c + 8 * P2_DV];
            }
    }

    const int nchunk = (valid_rows + P2_C - 1) / P2_C;
    for (int c = 0; c < nchunk; ++c) {
        const int row0 = c * P2_C;
        char* const slot = p2_slot(ws, c, head);
        const __nv_bfloat16* const wW =
            reinterpret_cast<const __nv_bfloat16*>(slot + P2_OFF_W);
        const float* const wU = reinterpret_cast<const float*>(slot + P2_OFF_U);
        const __nv_bfloat16* const wqk =
            reinterpret_cast<const __nv_bfloat16*>(slot + P2_OFF_QK);
        const float* const wGc = reinterpret_cast<const float*>(slot + P2_OFF_GC);
        const float* const wSc = reinterpret_cast<const float*>(slot + P2_OFF_SC);
        for (int r = tid; r < P2_C; r += P2_THREADS) {
            sG[r] = wGc[r];
            sSc[r] = wSc[r];
        }

        // ---- WS = W @ S: bf16 W times a bf16 copy of S. Each warp stages its own 16-row
        // d_k slice; sV holds the whole d_k axis as [value][d_k].
        const int kblk = warp;           // the dk window this warp's S rows belong to
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                sV[(8 * nt + t2 + cc) * P2_VLDK + kblk * 16 + gid] =
                    __float2bfloat16_rn(Sr[0][nt][cc]);
                sV[(8 * nt + t2 + cc) * P2_VLDK + kblk * 16 + gid + 8] =
                    __float2bfloat16_rn(Sr[1][nt][cc]);
            }
        __syncthreads();
        // The owning warp of a chunk-row tile contracts the whole d_k axis over ks = 0..7;
        // every output element has one writer.
        if (warp < P2_MT) {
            const int mt = warp;
            float d[NT][4] = {{0.0f}};
            #pragma unroll 2
            for (int ks = 0; ks < P2_DK / 16; ++ks) {
                const AFrag a = p1_a_sbf(wW, P2_DK, mt * 16, ks * 16, gid, t2);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const BFrag b = p1_b_sbf(sV, P2_VLDK, nt * 8 + gid, ks * 16, t2);
                    CW_MMA(d[nt], a, b);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                p1_store_f32(sA, P2_A_LD, mt * 16, nt * 8, gid, t2, d[nt]);
        }

        // ---- v_new = U - WS into sVn; U comes from the ws slot.
        __syncthreads();
        __syncthreads();
        for (int idx = tid; idx < P2_C * P2_VW; idx += P2_THREADS) {
            const int r = idx / P2_VW, cc = idx - r * P2_VW;
            sVn[r * P2_VW + cc] = wU[r * P2_DV + j0 + cc] - sA[r * P2_A_LD + cc];
        }

        // ---- v_new as bf16, staged for the out contraction and the state update.
        for (int idx = tid; idx < P2_C * P2_VW; idx += P2_THREADS) {
            const int r = idx / P2_VW, cc = idx - r * P2_VW;
            const __nv_bfloat16 e = __float2bfloat16_rn(sVn[r * P2_VW + cc]);
            sV[cc * P2_VL + r] = e;
        }
        __syncthreads();

        // ---- AD = qk @ v_new into sA. qk is read from the ws slot in place (stride
        // P2_T_LD); v_new is in sV as [value][chunk].
        for (int tile = warp; tile < P2_MT * NT; tile += P2_WARPS) {
            const int mt = tile / NT, nt = tile - (tile / NT) * NT;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < P2_C / 16; ++ks) {
                const AFrag a = p1_a_sbf(wqk, P2_T_LD, mt * 16, ks * 16, gid, t2);
                const BFrag b = p1_b_sbf(sV, P2_VL, nt * 8 + gid, ks * 16, t2);
                CW_MMA(d, a, b);
            }
            p1_store_f32(sA, P2_A_LD, mt * 16, nt * 8, gid, t2, d);
        }
        __syncthreads();

        // ---- QS = (q . e^G) @ S_{t-1} onto AD's tile; the pre-update Sr is staged in
        // bf16 per warp d_k slice.
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                sV[(8 * nt + t2 + cc) * P2_VLDK + kblk * 16 + gid] =
                    __float2bfloat16_rn(Sr[0][nt][cc]);
                sV[(8 * nt + t2 + cc) * P2_VLDK + kblk * 16 + gid + 8] =
                    __float2bfloat16_rn(Sr[1][nt][cc]);
            }
        __syncthreads();
        // Q's 16-row FP32 panel is in sT. Warps 0..NT-1 own nt = warp. ks stays inner.
        for (int mt = 0; mt < P2_MT; ++mt) {
            p2_store_f32_panel(sQ, qh, rstride, row0, valid_rows, mt * 16, tid);
            __syncthreads();
            if (warp < NT) {
                const int nt = warp;
                const int cl = mt * 16 + gid, ch = cl + 8;
                const float* al = sQ + (size_t)gid * P2_PANEL_LD;
                const float* ah = sQ + (size_t)(gid + 8) * P2_PANEL_LD;
                const float sl = (row0 + cl) < valid_rows ? __expf(sG[cl]) : 0.0f;
                const float sh = (row0 + ch) < valid_rows ? __expf(sG[ch]) : 0.0f;
                float* o = sA + (size_t)(mt * 16 + gid) * P2_A_LD + nt * 8 + t2;
                float d[4] = {o[0], o[1], o[8 * P2_A_LD], o[8 * P2_A_LD + 1]};
                #pragma unroll
                for (int ks = 0; ks < P2_DK / 16; ++ks) {
                    const AFrag a = p1_a_rows(al, ah, ks * 16, t2, qscale, sl, sh);
                    const BFrag b = p1_b_sbf(sV, P2_VLDK, nt * 8 + gid, ks * 16, t2);
                    CW_MMA(d, a, b);
#if GDN_HEADS == 32
                    const AFrag residual = p1_a_rows<true>(al, ah, ks * 16, t2, qscale, sl, sh);
                    CW_MMA(d, residual, b);
#endif
                }
                o[0] = d[0];
                o[1] = d[1];
                o[8 * P2_A_LD] = d[2];
                o[8 * P2_A_LD + 1] = d[3];
            }
            __syncthreads();
        }

        // ---- out = BF16_RNE(QS + AD)
        for (int idx = tid; idx < P2_C * P2_VW; idx += P2_THREADS) {
            const int r = idx / P2_VW, cc = idx - r * P2_VW;
            const int gr = row0 + r;
            if (gr < valid_rows)
                out[((size_t)gr * P2_HEADS + head) * P2_DV + j0 + cc] =
                    __float2bfloat16_rn(sA[r * P2_A_LD + cc]);
        }
        __syncthreads();   // the QS staging overwrote sV; the decay restages it below

        // ---- S = S . exp(G_last) + (k . e^{G_last-G})^T @ v_new; the A operand is the
        // TRANSPOSE (fragment rows are d_k indices), so the scale is per column here.
        __syncthreads();
        for (int idx = tid; idx < P2_C * P2_VW; idx += P2_THREADS) {
            const int r = idx / P2_VW, cc = idx - r * P2_VW;
            sV[cc * P2_VL + r] = __float2bfloat16_rn(sVn[r * P2_VW + cc]);
        }
        // sQ[0, 64) is exp(G_last - G_row), or 0 when the row is past valid_rows.
        if (tid < P2_C) {
            const int gr = row0 + tid;
            sQ[tid] = gr < valid_rows ? __expf(sG[P2_C - 1] - sG[tid]) : 0.0f;
        }
        __syncthreads();
        {
            const float decay = __expf(sG[P2_C - 1]);
            // Every o[nt] contracts over ascending ks, then all Sr rows update in one sweep.
            float o[NT][4] = {{0.0f}};
            #pragma unroll
            for (int ks = 0; ks < P2_C / 16; ++ks) {
                // ks*16 is the chunk-row offset of the 16-wide k-step.
                const AFrag a = p2_a_kdec_dec(kh, rstride, row0, valid_rows, sQ,
                                              warp * 16 + gid, ks * 16 + t2);
#if GDN_HEADS == 32
                const AFrag residual = p2_a_kdec_dec<true>(kh, rstride, row0, valid_rows, sQ,
                                                           warp * 16 + gid, ks * 16 + t2);
#endif
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const BFrag b = p1_b_sbf(sV, P2_VL, nt * 8 + gid, ks * 16, t2);
                    CW_MMA(o[nt], a, b);
#if GDN_HEADS == 32
                    CW_MMA(o[nt], residual, b);
#endif
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    Sr[0][nt][cc] = fmaf(decay, Sr[0][nt][cc], o[nt][cc]);
                    Sr[1][nt][cc] = fmaf(decay, Sr[1][nt][cc], o[nt][cc + 2]);
                }
            }
        }
        __syncthreads();   // the next chunk rewrites sG/sSc while slow threads read them
    }

    {
        // gid is a d_k ROW here, so it scales by P2_DV; t2 is the value column.
        float* srow = S + (size_t)head * P2_DK * P2_DV
                    + (size_t)(warp * 16 + gid) * P2_DV + j0 + t2;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                srow[8 * nt + c] = Sr[0][nt][c];
                srow[8 * nt + c + 8 * P2_DV] = Sr[1][nt][c];
            }
    }
}


// Stage A, per-channel gates. Off-diagonal 16x16 sub-blocks of the decayed K K^T and Q K^T go
// through CW_MMA with operands x_r . e^{G_r - G_s} and k_c . e^{G_s - G_c} (s: the row sub-chunk's
// first row; G is non-increasing, so both factors are in (0, 1]); the diagonal sub-blocks and the
// triangular solve stay FP32 scalar; W = T (beta k . e^{G}) and U = T (beta v) go through CW_MMA.
extern "C" __global__ __launch_bounds__(P2_THREADS, 1)
void gdn_cw_p2_stage_a_per_channel(const AQuery* __restrict__ q,
                                   const float* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v,
                                   const float* __restrict__ beta,
                                   const float* __restrict__ g,
                                   char* __restrict__ ws,
                                   const Q38SequenceFields* __restrict__ meta,
                                   int max_rows, int row_base, int group_rows,
                                   uint32_t v_row_stride
#ifdef GDN_COMPACT_QK
                                   , const __nv_bfloat16* __restrict__ k_bf16
#endif
                                   ) {
    const int head = blockIdx.y, chunk = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = CW_GID(lane), t2 = CW_T2(lane);
    const uintptr_t pointers = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)
        | reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(beta)
        | reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(ws);
    if (blockDim.x != P2_THREADS || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1
        || gridDim.y != P2_HEADS || pointers % 256 != 0 || v_row_stride < P2_HEADS * P2_DV) {
        __trap(); return;
    }
    const int valid = p2_valid_rows(meta, max_rows, row_base, group_rows);
    if (chunk >= (valid + P2_C - 1) / P2_C) return;
    const int first = row_base + chunk * P2_C;
    const int live = min(valid - chunk * P2_C, P2_C);
    const size_t stride = P2_HEADS * P2_DK;
    const size_t base = (size_t)first * stride + head * P2_DK;
    const AQuery* const qc = q + base;
    const float* const kc = k + base;
    const float* const gc = g + base;
    const float* const bc = beta + (size_t)first * P2_HEADS + head;
    const __nv_bfloat16* const vc = v + (size_t)first * v_row_stride + head * P2_DV;
    extern __shared__ float key_smem[];
    float* const a = key_smem;
    float* const t = a + P2_C * P2_C;
    float* const slot = reinterpret_cast<float*>(ws +
        ((size_t)chunk * P2_HEADS + head) * GDN_CW_P2_KEY_SLOT_BYTES);
    float* const w = slot;
    float* const u = w + P2_C * P2_DK;
    float* const qk = u + P2_C * P2_DV;
    float* const last_g = qk + P2_C * P2_C;
    for (int index = tid; index < P2_C * P2_C; index += P2_THREADS) {
        const int r = index / P2_C, c = index % P2_C;
        a[index] = 0.0f;
        t[index] = r == c ? 1.0f : 0.0f;
        qk[index] = 0.0f;
    }
    __syncthreads();
    // Diagonal sub-blocks, FP32 scalar: c <= r within one 16-row sub-chunk.
    for (int index = tid; index < P2_MT * 16 * 16; index += P2_THREADS) {
        const int block = index / 256, rr = (index / 16) % 16, cc = index % 16;
        const int r = block * 16 + rr, c = block * 16 + cc;
        if (r < live && c <= r) {
            float kk = 0.0f, qq = 0.0f;
            for (int d = 0; d < P2_DK; ++d) {
                const float e = __expf(gc[(size_t)r * stride + d] - gc[(size_t)c * stride + d]);
                const float kd = kc[(size_t)c * stride + d];
                kk = fmaf(kc[(size_t)r * stride + d] * e, kd, kk);
                qq = fmaf(p1_widen(qc[(size_t)r * stride + d]) * e, kd, qq);
            }
            if (c < r) a[r * P2_C + c] = -bc[(size_t)r * P2_HEADS] * kk;
            qk[r * P2_C + c] = qq;
        }
    }
    // Off-diagonal sub-blocks: row sub-chunk b (rows 16b..16b+15) against columns [0, 16b),
    // 8-column tiles: b = 1 has 2, b = 2 has 4, b = 3 has 6.
    for (int tile = warp; tile < 12; tile += P2_WARPS) {
        const int b = tile < 2 ? 1 : tile < 6 ? 2 : 3;
        const int nt = tile - (b == 1 ? 0 : b == 2 ? 2 : 6);
        const int s = 16 * b;
        if (s >= live) continue;
        const int r0 = s + gid, r1 = r0 + 8, cn = nt * 8 + gid;
        // x_r . e^{G_r - G_s}, 0 past live.
        auto row_k = [&](int r, int d) -> float {
            return r < live ? kc[(size_t)r * stride + d]
                * __expf(gc[(size_t)r * stride + d] - gc[(size_t)s * stride + d]) : 0.0f;
        };
        auto row_q = [&](int r, int d) -> float {
            return r < live ? p1_widen(qc[(size_t)r * stride + d])
                * __expf(gc[(size_t)r * stride + d] - gc[(size_t)s * stride + d]) : 0.0f;
        };
        // k_c . e^{G_s - G_c}; c < s < live.
        auto col_k = [&](int c, int d) -> float {
            return kc[(size_t)c * stride + d]
                * __expf(gc[(size_t)s * stride + d] - gc[(size_t)c * stride + d]);
        };
        float dk[4] = {0.0f, 0.0f, 0.0f, 0.0f}, dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 2
        for (int ks = 0; ks < P2_DK / 16; ++ks) {
            const int d0 = ks * 16 + t2;
            AFrag ak, aq;
            ak.r[0] = p1_pack(row_k(r0, d0), row_k(r0, d0 + 1));
            ak.r[1] = p1_pack(row_k(r1, d0), row_k(r1, d0 + 1));
            ak.r[2] = p1_pack(row_k(r0, d0 + 8), row_k(r0, d0 + 9));
            ak.r[3] = p1_pack(row_k(r1, d0 + 8), row_k(r1, d0 + 9));
            aq.r[0] = p1_pack(row_q(r0, d0), row_q(r0, d0 + 1));
            aq.r[1] = p1_pack(row_q(r1, d0), row_q(r1, d0 + 1));
            aq.r[2] = p1_pack(row_q(r0, d0 + 8), row_q(r0, d0 + 9));
            aq.r[3] = p1_pack(row_q(r1, d0 + 8), row_q(r1, d0 + 9));
            const BFrag bk{ {p1_pack(col_k(cn, d0), col_k(cn, d0 + 1)),
                             p1_pack(col_k(cn, d0 + 8), col_k(cn, d0 + 9))} };
            CW_MMA(dk, ak, bk);
            CW_MMA(dq, aq, bk);
        }
        const int c0 = nt * 8 + t2;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = h == 0 ? r0 : r1;
            if (r < live) {
                const float nb = -bc[(size_t)r * P2_HEADS];
                a[r * P2_C + c0] = nb * dk[2 * h];
                a[r * P2_C + c0 + 1] = nb * dk[2 * h + 1];
                qk[r * P2_C + c0] = dq[2 * h];
                qk[r * P2_C + c0 + 1] = dq[2 * h + 1];
            }
        }
    }
    __syncthreads();
    for (int r = 1; r < live; ++r) {
        if (tid < r) {
            float sum = a[r * P2_C + tid];
            for (int j = tid + 1; j < r; ++j)
                sum = fmaf(a[r * P2_C + j], t[j * P2_C + tid], sum);
            t[r * P2_C + tid] = sum;
        }
        __syncthreads();
    }
    // W = T (beta k . e^{G}) and U = T (beta v): 4 row tiles x 16 column tiles each.
    auto kb = [&](int j, int d) -> float {
        return j < live ? bc[(size_t)j * P2_HEADS] * kc[(size_t)j * stride + d]
            * __expf(gc[(size_t)j * stride + d]) : 0.0f;
    };
    auto vb = [&](int j, int d) -> float {
        return j < live ? bc[(size_t)j * P2_HEADS]
            * __bfloat162float(vc[(size_t)j * v_row_stride + d]) : 0.0f;
    };
    for (int tile = warp; tile < P2_MT * (P2_DK / 8); tile += P2_WARPS) {
        const int mt = tile / (P2_DK / 8), nt = tile % (P2_DK / 8);
        const int n = nt * 8 + gid;
        float dw[4] = {0.0f, 0.0f, 0.0f, 0.0f}, du[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (mt * 16 < live) {
            #pragma unroll
            for (int ks = 0; ks < P2_C / 16; ++ks) {
                const int j0 = ks * 16 + t2;
                const AFrag at = p1_a_sf32(t, P2_C, mt * 16, ks * 16, gid, t2);
                const BFrag bw{ {p1_pack(kb(j0, n), kb(j0 + 1, n)),
                                 p1_pack(kb(j0 + 8, n), kb(j0 + 9, n))} };
                const BFrag bu{ {p1_pack(vb(j0, n), vb(j0 + 1, n)),
                                 p1_pack(vb(j0 + 8, n), vb(j0 + 9, n))} };
                CW_MMA(dw, at, bw);
                CW_MMA(du, at, bu);
            }
        }
        p1_store_f32(w, P2_DK, mt * 16, nt * 8, gid, t2, dw);
        p1_store_f32(u, P2_DV, mt * 16, nt * 8, gid, t2, du);
    }
    for (int d = tid; d < P2_DK; d += P2_THREADS)
        last_g[d] = gc[(size_t)(live - 1) * stride + d];
}

// Stage H, per-channel gates: one CTA per (32-wide value strip, head), the chunk loop in order,
// S[:, j0:j0+32] in registers, every product through CW_MMA. g is the chunk-relative cumulative
// gate [rows, HEADS, DK]; each staged factor is e^{G_r,d}, e^{G_last,d - G_r,d} or e^{G_last,d},
// all in (0, 1].
extern "C" __global__ __launch_bounds__(P2_THREADS, 1)
void gdn_cw_p2_stage_h_per_channel(const float* __restrict__ q,
                                   const float* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v,
                                   const float* __restrict__ beta,
                                   const float* __restrict__ g,
                                   float* __restrict__ S,
                                   __nv_bfloat16* __restrict__ out,
                                   char* __restrict__ ws,
                                   const Q38SequenceFields* __restrict__ meta,
                                   int max_rows, int row_base, int group_rows) {
    const int head = blockIdx.y;
    const int j0 = blockIdx.x * P2_VW;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = CW_GID(lane);
    const int t2 = CW_T2(lane);
    constexpr int NT = P2_VW / 8;
    const uintptr_t pointers = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)
        | reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(S)
        | reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(ws);
    if (blockDim.x != P2_THREADS || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1
        || gridDim.y != P2_HEADS || gridDim.x * P2_VW != P2_DV || pointers % 256 != 0) {
        __trap();
        return;
    }
    const int valid_rows = p2_valid_rows(meta, max_rows, row_base, group_rows);
    if (valid_rows == 0) return;
    constexpr size_t rstride = P2_QK_ROW;
    constexpr size_t gstride = (size_t)P2_HEADS * P2_DK;
    const float* const qh = q + (size_t)row_base * rstride + (size_t)P2_SOURCE_HEAD(head) * P2_DK;
    const float* const kh = k + (size_t)row_base * rstride + (size_t)P2_SOURCE_HEAD(head) * P2_DK;
    const float* const gh = g + (size_t)row_base * gstride + (size_t)head * P2_DK;
    out += static_cast<size_t>(row_base) * P2_HEADS * P2_DV;

    extern __shared__ __align__(16) char p2_smem[];
    const P2Arena ar = p2_arena(p2_smem);
    float* const sA = ar.sA;
    float* const sQ = reinterpret_cast<float*>(ar.sT);
    __nv_bfloat16* const sV = ar.sV;
    float* const sVn = ar.sVn;
    // G_last per d_k: P2_DK floats over sG and sBeta.
    float* const sLg = ar.sG;

    float Sr[2][NT][2];
    {
        float* srow = S + (size_t)head * P2_DK * P2_DV
                    + (size_t)warp * 16 * P2_DV + j0 + gid * P2_DV + t2;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                Sr[0][nt][c] = srow[8 * nt + c];
                Sr[1][nt][c] = srow[8 * nt + c + 8 * P2_DV];
            }
    }
    const int dk0 = warp * 16 + gid;
    // (k . e^{G_last - G})^T at d_k row dk and chunk row ci; 0 past valid_rows.
    auto kdec = [&](int ci, int dk, int row0) -> float {
        const int gr = row0 + ci;
        return gr < valid_rows
            ? kh[(size_t)gr * rstride + dk] * __expf(sLg[dk] - gh[(size_t)gr * gstride + dk])
            : 0.0f;
    };

    const int nchunk = (valid_rows + P2_C - 1) / P2_C;
    for (int c = 0; c < nchunk; ++c) {
        const int row0 = c * P2_C;
        const float* const slot = reinterpret_cast<const float*>(ws +
            ((size_t)c * P2_HEADS + head) * GDN_CW_P2_KEY_SLOT_BYTES);
        const float* const w = slot;
        const float* const u = w + P2_C * P2_DK;
        const float* const qk = u + P2_C * P2_DV;
        const float* const last_g = qk + P2_C * P2_C;
        for (int d = tid; d < P2_DK; d += P2_THREADS) sLg[d] = last_g[d];

        // ---- WS = W @ S_{t-1}; S staged as BF16 [value][d_k], warp w's d_k slice.
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                sV[(8 * nt + t2 + cc) * P2_VLDK + dk0] = __float2bfloat16_rn(Sr[0][nt][cc]);
                sV[(8 * nt + t2 + cc) * P2_VLDK + dk0 + 8] = __float2bfloat16_rn(Sr[1][nt][cc]);
            }
        __syncthreads();
        if (warp < P2_MT) {
            const int mt = warp;
            float d[NT][4] = {{0.0f}};
            #pragma unroll 2
            for (int ks = 0; ks < P2_DK / 16; ++ks) {
                const AFrag a = p1_a_sf32(w, P2_DK, mt * 16, ks * 16, gid, t2);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const BFrag b = p1_b_sbf(sV, P2_VLDK, nt * 8 + gid, ks * 16, t2);
                    CW_MMA(d[nt], a, b);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                p1_store_f32(sA, P2_A_LD, mt * 16, nt * 8, gid, t2, d[nt]);
        }
        __syncthreads();

        // ---- v_new = U - WS (FP32), then BF16 [value][chunk] in sV.
        for (int idx = tid; idx < P2_C * P2_VW; idx += P2_THREADS) {
            const int r = idx / P2_VW, cc = idx - r * P2_VW;
            sVn[r * P2_VW + cc] = u[r * P2_DV + j0 + cc] - sA[r * P2_A_LD + cc];
        }
        __syncthreads();
        for (int idx = tid; idx < P2_C * P2_VW; idx += P2_THREADS) {
            const int r = idx / P2_VW, cc = idx - r * P2_VW;
            sV[cc * P2_VL + r] = __float2bfloat16_rn(sVn[r * P2_VW + cc]);
        }
        __syncthreads();

        // ---- AD = qk @ v_new into sA; qk is FP32 [chunk][chunk] in the slot, 0 above the diagonal.
        for (int tile = warp; tile < P2_MT * NT; tile += P2_WARPS) {
            const int mt = tile / NT, nt = tile - (tile / NT) * NT;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < P2_C / 16; ++ks) {
                const AFrag a = p1_a_sf32(qk, P2_C, mt * 16, ks * 16, gid, t2);
                const BFrag b = p1_b_sbf(sV, P2_VL, nt * 8 + gid, ks * 16, t2);
                CW_MMA(d, a, b);
            }
            p1_store_f32(sA, P2_A_LD, mt * 16, nt * 8, gid, t2, d);
        }
        __syncthreads();

        // ---- QS = (q . e^{G}) @ S_{t-1} onto AD; S restaged as BF16 [value][d_k].
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                sV[(8 * nt + t2 + cc) * P2_VLDK + dk0] = __float2bfloat16_rn(Sr[0][nt][cc]);
                sV[(8 * nt + t2 + cc) * P2_VLDK + dk0 + 8] = __float2bfloat16_rn(Sr[1][nt][cc]);
            }
        __syncthreads();
        for (int mt = 0; mt < P2_MT; ++mt) {
            for (int i = tid; i < 16 * P2_DK; i += P2_THREADS) {
                const int r = i / P2_DK, d = i - r * P2_DK;
                const int gr = row0 + mt * 16 + r;
                sQ[(size_t)r * P2_PANEL_LD + d] = gr < valid_rows
                    ? qh[(size_t)gr * rstride + d] * __expf(gh[(size_t)gr * gstride + d])
                    : 0.0f;
            }
            __syncthreads();
            if (warp < NT) {
                const int nt = warp;
                const float* al = sQ + (size_t)gid * P2_PANEL_LD;
                const float* ah = sQ + (size_t)(gid + 8) * P2_PANEL_LD;
                float* o = sA + (size_t)(mt * 16 + gid) * P2_A_LD + nt * 8 + t2;
                float d[4] = {o[0], o[1], o[8 * P2_A_LD], o[8 * P2_A_LD + 1]};
                #pragma unroll
                for (int ks = 0; ks < P2_DK / 16; ++ks) {
                    const AFrag a = p1_a_rows(al, ah, ks * 16, t2, 1.0f, 1.0f, 1.0f);
                    const BFrag b = p1_b_sbf(sV, P2_VLDK, nt * 8 + gid, ks * 16, t2);
                    CW_MMA(d, a, b);
                }
                o[0] = d[0];
                o[1] = d[1];
                o[8 * P2_A_LD] = d[2];
                o[8 * P2_A_LD + 1] = d[3];
            }
            __syncthreads();
        }

        // ---- out = BF16_RNE(QS + AD)
        for (int idx = tid; idx < P2_C * P2_VW; idx += P2_THREADS) {
            const int r = idx / P2_VW, cc = idx - r * P2_VW;
            if (row0 + r < valid_rows)
                out[((size_t)(row0 + r) * P2_HEADS + head) * P2_DV + j0 + cc] =
                    __float2bfloat16_rn(sA[r * P2_A_LD + cc]);
        }
        __syncthreads();

        // ---- S = e^{G_last} . S + (k . e^{G_last - G})^T @ v_new, per d_k row.
        for (int idx = tid; idx < P2_C * P2_VW; idx += P2_THREADS) {
            const int r = idx / P2_VW, cc = idx - r * P2_VW;
            sV[cc * P2_VL + r] = __float2bfloat16_rn(sVn[r * P2_VW + cc]);
        }
        __syncthreads();
        {
            float o[NT][4] = {{0.0f}};
            #pragma unroll
            for (int ks = 0; ks < P2_C / 16; ++ks) {
                const int c0 = ks * 16 + t2;
                AFrag a;
                a.r[0] = p1_pack(kdec(c0, dk0, row0), kdec(c0 + 1, dk0, row0));
                a.r[1] = p1_pack(kdec(c0, dk0 + 8, row0), kdec(c0 + 1, dk0 + 8, row0));
                a.r[2] = p1_pack(kdec(c0 + 8, dk0, row0), kdec(c0 + 9, dk0, row0));
                a.r[3] = p1_pack(kdec(c0 + 8, dk0 + 8, row0), kdec(c0 + 9, dk0 + 8, row0));
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const BFrag b = p1_b_sbf(sV, P2_VL, nt * 8 + gid, ks * 16, t2);
                    CW_MMA(o[nt], a, b);
                }
            }
            const float decay0 = __expf(sLg[dk0]), decay1 = __expf(sLg[dk0 + 8]);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    Sr[0][nt][cc] = fmaf(decay0, Sr[0][nt][cc], o[nt][cc]);
                    Sr[1][nt][cc] = fmaf(decay1, Sr[1][nt][cc], o[nt][cc + 2]);
                }
        }
        __syncthreads();   // the next chunk rewrites sLg while slow threads read it
    }

    float* srow = S + (size_t)head * P2_DK * P2_DV + (size_t)dk0 * P2_DV + j0 + t2;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            srow[8 * nt + c] = Sr[0][nt][c];
            srow[8 * nt + c + 8 * P2_DV] = Sr[1][nt][c];
        }
}
