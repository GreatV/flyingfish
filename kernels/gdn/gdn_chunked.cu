// GDN chunked core: C = GDN_CHUNK, value_split VSPLIT, GDN_THREADS threads/block.
// WY / UT-transform form. Per chunk, per v-head, G_j = within-chunk cumsum of g
// (g <= 0, so G_j <= 0):
//     L[j,i] = exp(G_j - G_i) for j>=i, 0 for j<i
//     A[j,i] = -beta_j (k_j . k_i) L[j,i]                for j>i, 0 otherwise
//     T      = (I - A)^-1                               unit lower triangular
//     w      = T (beta .* V)
//     v_new  = w - (T (beta .* K .* e^G)) @ S
//     o      = (q .* e^G) @ S + [tril(q k^T .* L)] @ v_new
//     S      = S * e^{G_{C-1}} + (k .* e^{G_{C-1}-G})^T @ v_new
// kdec = T(beta.*K.*e^G) is not materialised: kbS = kb @ S ([C][DK] x [DK][VW]) is
// formed once and contracted with T.
// Every exp() argument is non-positive; exp(G_j - G_i) is formed from the difference.
// State math is FP32. q arrives pre-scaled by 1/sqrt(HEAD_K).
// Rows at or beyond valid_rows carry q=k=v=beta=0, g=0; S is bit-unchanged by them.
// launch: grid (VSPLIT, NUM_V_HEADS); each block owns S[:, j0:j0+VW] in registers and
//         walks every chunk sequentially.
#include "../common/gpu_compat.cuh"
#include <stdint.h>
#include "../quant/q38/q38_contract.cuh"
#include "gdn_half.cuh"
#include "gdn_gate.cuh"

#ifndef GDN_CHUNK
#define GDN_CHUNK 32
#endif
#define GDN_SUB   16          // UT sub-block
#define GDN_THREADS 512
#ifndef GDN_HEADS
#define GDN_HEADS 48
#endif
#define GDN_DK    128
#define GDN_DV    128

template <int VSPLIT, bool SNAPSHOT = false, bool CHANNEL_G = false>
__device__
void gdn_chunked_core_t(
        const float* __restrict__ q,      // FP32 [M, HEADS, DK], pre-scaled by 1/sqrt(DK)
        const float* __restrict__ k,      // FP32 [M, HEADS, DK]
        const float* __restrict__ v,      // FP32 [M, HEADS, DV]
        const float* __restrict__ beta,   // FP32 [M, HEADS]
        const float* __restrict__ g,      // FP32 [M, HEADS], or cumulative [M, HEADS, DV]
        float* __restrict__ S,            // FP32 [HEADS, DK, DV]
        __nv_bfloat16* __restrict__ out,  // BF16 [M, HEADS, DV]
        const Q38SequenceFields* __restrict__ meta,
        int valid_rows_in, float* snapshots) {
    constexpr int VW = GDN_DV / VSPLIT;
    const int head = blockIdx.y;
    const int j0 = blockIdx.x * VW;
    const int tid = threadIdx.x;

    if (VSPLIT < 1 || VSPLIT > 4 ||
        (CHANNEL_G && VSPLIT != 1) ||
        blockDim.x != GDN_THREADS || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.z != 1 || gridDim.y != GDN_HEADS || gridDim.x != VSPLIT ||
        !aligned16(q) || !aligned16(k) || !aligned16(v) ||
        !aligned16(S) || !aligned16(out)) {
        __trap(); return;
    }
    const int prefix = meta->prefix;
    const int valid_rows = valid_rows_in > 0 ? valid_rows_in : meta->valid_rows;
    if (valid_rows <= 0 || prefix < 0 || meta->causal != 1 ||
        meta->key_count != prefix + valid_rows || meta->capacity < meta->key_count) {
        __trap(); return;
    }
    if (SNAPSHOT && (!aligned16(snapshots) || valid_rows > 5)) { __trap(); return; }

    // Dynamic shared memory; the size exceeds 49,152 B and needs the cudaFuncSetAttribute opt-in.
    extern __shared__ float smem[];
    float* const sKb   = smem;                       // [C][DK] raw k
    float* const sVb   = sKb   + GDN_CHUNK * GDN_DK;  // [C][VW] beta.V, then kbS
    float* const sKbS  = sVb   + GDN_CHUNK * VW;      // [C][VW] w, then v_new
    float* const sT    = sKbS  + GDN_CHUNK * VW;      // [C][C]  L -> A -> T
    float* const sQr   = sT    + GDN_CHUNK * GDN_CHUNK;// [DK]   one q row at a time
    float* const sBeta = sQr   + GDN_DK;               // [C]
    float* const sG    = sBeta + GDN_CHUNK;            // [C]
    // S lives in registers; sums over all DK rows stage through sRed [TG][VW] and sQk [C].
    float* const sRed  = sG    + GDN_CHUNK;            // [TG][VW]
    float* const sQk   = sRed  + 16 * VW;              // [C]

    // S[:, j0:j0+VW] stays in registers: 512 threads tile [DK][VW] as 16 row groups x 32
    // column groups, RT x TC each. Loops indexing Sr are fully unrolled.
    constexpr int RT = 8, TC = VW < 32 ? 1 : VW / 32, TG = GDN_DK / RT;
    const int ti = tid / 32, tj = tid % 32;
    const int i0 = ti * RT, jb = tj * TC;
    const bool value_lane = true;
    float Sr[RT][TC];
    #pragma unroll
    for (int a = 0; a < RT; ++a)
        #pragma unroll
        for (int b = 0; b < TC; ++b)
            Sr[a][b] = value_lane
                ? S[(size_t)head * GDN_DK * GDN_DV + (i0 + a) * GDN_DV + j0 + jb + b]
                : 0.0f;

    const int nchunk = (valid_rows + GDN_CHUNK - 1) / GDN_CHUNK;

    for (int c = 0; c < nchunk; ++c) {
        const int row0 = c * GDN_CHUNK;

        for (int r = tid; r < GDN_CHUNK; r += GDN_THREADS) {
            const int gr = row0 + r;
            const bool live = gr < valid_rows;
            sBeta[r] = live ? beta[(size_t)gr * GDN_HEADS + head] : 0.0f;
            if constexpr (!CHANNEL_G) {
                sG[r] = live ? g[(size_t)gr * GDN_HEADS + head] : 0.0f;
            } else {
                sG[r] = 0.0f;
            }
        }
        __syncthreads();
        if constexpr (!CHANNEL_G) {
            // Single-thread in-place prefix sum over sG.
            if (tid == 0) {
                for (int r = 1; r < GDN_CHUNK; ++r) sG[r] += sG[r - 1];
            }
            __syncthreads();
        }

        // sKb holds unscaled k; beta*e^G is applied in kbS and in the state update.
        for (int idx = tid; idx < GDN_CHUNK * GDN_DK; idx += GDN_THREADS) {
            const int r = idx / GDN_DK, t = idx - r * GDN_DK;
            const int gr = row0 + r;
            sKb[r * GDN_DK + t] = (gr < valid_rows)
                ? k[((size_t)gr * GDN_HEADS + head) * GDN_DK + t] : 0.0f;
        }
        for (int idx = tid; idx < GDN_CHUNK * VW; idx += GDN_THREADS) {
            const int r = idx / VW, t = idx - r * VW;
            const int gr = row0 + r;
            sVb[r * VW + t] = (gr < valid_rows)
                ? v[((size_t)gr * GDN_HEADS + head) * GDN_DV + j0 + t] * sBeta[r] : 0.0f;
        }
        __syncthreads();

        // A[j,i] = -beta_j (k_j.k_i) exp(G_j - G_i), j>i, into sT.
        for (int sj = 0; sj < GDN_CHUNK / GDN_SUB; ++sj)
            for (int si = 0; si < GDN_CHUNK / GDN_SUB; ++si)
                for (int idx = tid; idx < GDN_SUB * GDN_SUB; idx += GDN_THREADS) {
                    const int jl = idx / GDN_SUB, il = idx - jl * GDN_SUB;
                    const int j = sj * GDN_SUB + jl, i = si * GDN_SUB + il;
                    if (j <= i || sBeta[j] == 0.0f) { sT[j * GDN_CHUNK + i] = 0.0f; continue; }
                    if constexpr (CHANNEL_G) {
                        float dot = 0.0f;
                        for (int t = 0; t < GDN_DK; ++t) {
                            float key = sKb[j * GDN_DK + t];
                            if constexpr (CHANNEL_G)
                                key *= __expf(gdn_gate_at<true, GDN_HEADS, GDN_DK, 32>(g, sG, row0, j, valid_rows, head, t)
                                              - gdn_gate_at<true, GDN_HEADS, GDN_DK, 32>(g, sG, row0, i, valid_rows, head, t));
                            dot = fmaf(key, sKb[i * GDN_DK + t], dot);
                        }
                        if constexpr (CHANNEL_G) {
                            sT[j * GDN_CHUNK + i] = -sBeta[j] * dot;
                        } else {
                            sT[j * GDN_CHUNK + i] = -sBeta[j] * dot * __expf(sG[j] - sG[i]);
                        }
                    } else {
                        float dot = 0.0f;
                        for (int t = 0; t < GDN_DK; ++t) dot = fmaf(sKb[j * GDN_DK + t], sKb[i * GDN_DK + t], dot);
                        sT[j * GDN_CHUNK + i] = -sBeta[j] * dot * __expf(sG[j] - sG[i]);
                    }
                }
        __syncthreads();

        // T = (I - A)^-1 by forward substitution; thread r computes row r, one barrier per row.
        for (int r = 1; r < GDN_CHUNK; ++r) {
            if (tid == r) {
                // T[r][j] = M[r][j] + sum_{m=j+1}^{r-1} M[r][m] * T[m][j]
                // Forward j order: sT[r][m] for m > j still holds M[r][m]; rows m < r are final.
                for (int j = 0; j < r; ++j) {
                    float acc = sT[r * GDN_CHUNK + j];
                    for (int m = j + 1; m < r; ++m)
                        acc = fmaf(sT[r * GDN_CHUNK + m], sT[m * GDN_CHUNK + j], acc);
                    sT[r * GDN_CHUNK + j] = acc;
                }
            }
            __syncthreads();
        }
        for (int idx = tid; idx < GDN_CHUNK; idx += GDN_THREADS) sT[idx * GDN_CHUNK + idx] += 1.0f;
        __syncthreads();

        // w = T (beta .* V) into sKbS
        for (int idx = tid; idx < GDN_CHUNK * VW; idx += GDN_THREADS) {
            const int r = idx / VW, j = idx - r * VW;
            float acc = 0.0f;
            for (int i = 0; i <= r; ++i) acc = fmaf(sT[r * GDN_CHUNK + i], sVb[i * VW + j], acc);
            sKbS[r * VW + j] = acc;
        }
        __syncthreads();

        // kbS = kb @ S (kb = beta.K.e^G) into sVb, one row at a time: per-row-group partials
        // stage through sRed [TG][VW] and reduce between barriers.
        for (int r = 0; r < GDN_CHUNK; ++r) {
            if constexpr (CHANNEL_G) {
                float sc[CHANNEL_G ? RT : TC];
                #pragma unroll
                for (int b = 0; b < (CHANNEL_G ? RT : TC); ++b)
                    sc[b] = sBeta[r] * __expf(gdn_gate_at<CHANNEL_G, GDN_HEADS, GDN_DK, 32>(g, sG, row0, r, valid_rows, head,
                        CHANNEL_G ? i0 + b : j0 + jb + b));
                if (value_lane) {
                    #pragma unroll
                    for (int b = 0; b < TC; ++b) {
                        float acc = 0.0f;
                        #pragma unroll
                        for (int a = 0; a < RT; ++a)
                            acc = fmaf(sKb[r * GDN_DK + i0 + a] * sc[CHANNEL_G ? a : b], Sr[a][b], acc);
                        sRed[ti * VW + jb + b] = acc;
                    }
                }
            } else {
                const float sc = sBeta[r] * __expf(sG[r]);
                #pragma unroll
                for (int b = 0; b < TC; ++b) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (int a = 0; a < RT; ++a)
                        acc = fmaf(sKb[r * GDN_DK + i0 + a] * sc, Sr[a][b], acc);
                    sRed[ti * VW + jb + b] = acc;
                }
            }
            __syncthreads();
            for (int j = tid; j < VW; j += GDN_THREADS) {
                float acc = 0.0f;
                for (int u = 0; u < GDN_DK / RT; ++u) acc += sRed[u * VW + j];
                sVb[r * VW + j] = acc;       // sVb now holds kbS row r
            }
            __syncthreads();
        }
        __syncthreads();

        // v_new = w - T @ kbS, in place in sKbS
        for (int idx = tid; idx < GDN_CHUNK * VW; idx += GDN_THREADS) {
            const int r = idx / VW, j = idx - r * VW;
            float acc = 0.0f;
            for (int t = 0; t <= r; ++t) acc = fmaf(sT[r * GDN_CHUNK + t], sVb[t * VW + j], acc);
            sKbS[r * VW + j] -= acc;
        }
        __syncthreads();

        // o = (q.e^G) @ S + [tril(q k^T .* L)] @ v_new
        const int output_rows = CHANNEL_G ? min(GDN_CHUNK, valid_rows - row0) : GDN_CHUNK;
        for (int r = 0; r < output_rows; ++r) {
            const int gr = row0 + r;
            // sQr holds raw q; inter is scaled by e^{G_r} once and the attention term uses e^{G_r-G_i}.
            if (gr < valid_rows) {
                for (int t = tid; t < GDN_DK; t += GDN_THREADS)
                    sQr[t] = q[((size_t)gr * GDN_HEADS + head) * GDN_DK + t];
            } else {
                for (int t = tid; t < GDN_DK; t += GDN_THREADS) sQr[t] = 0.0f;
            }
            __syncthreads();
            if constexpr (CHANNEL_G) {
                // inter partials: each thread contributes its RT rows for its own columns
                if (value_lane) {
                    #pragma unroll
                    for (int b = 0; b < TC; ++b) {
                        float p = 0.0f;
                        #pragma unroll
                        for (int a = 0; a < RT; ++a) {
                            float query = sQr[i0 + a];
                            if constexpr (CHANNEL_G)
                                query *= __expf(gdn_gate_at<true, GDN_HEADS, GDN_DK, 32>(g, sG, row0, r, valid_rows, head, i0 + a));
                            p = fmaf(query, Sr[a][b], p);
                        }
                        sRed[ti * VW + jb + b] = p;
                    }
                }
                // q.k row products, shared across columns
                for (int i = tid; i <= r; i += GDN_THREADS) {
                    float qk = 0.0f;
                    for (int t = 0; t < GDN_DK; ++t) {
                        float query = sQr[t];
                        if constexpr (CHANNEL_G)
                            query *= __expf(gdn_gate_at<true, GDN_HEADS, GDN_DK, 32>(g, sG, row0, r, valid_rows, head, t)
                                            - gdn_gate_at<true, GDN_HEADS, GDN_DK, 32>(g, sG, row0, i, valid_rows, head, t));
                        qk = fmaf(query, sKb[i * GDN_DK + t], qk);
                    }
                    sQk[i] = qk;
                }
                __syncthreads();
                for (int j = tid; j < VW; j += GDN_THREADS) {
                    float inter = 0.0f;
                    for (int u = 0; u < GDN_DK / RT; ++u) inter += sRed[u * VW + j];
                    if constexpr (!CHANNEL_G) inter *= __expf(sG[r]);
                    float attn = 0.0f;
                    for (int i = 0; i <= r; ++i) {
                        float weight = sQk[i];
                        if constexpr (!CHANNEL_G) weight *= __expf(sG[r] - sG[i]);
                        attn = fmaf(weight, sKbS[i * VW + j], attn);
                    }
                    if (gr < valid_rows)
                        out[((size_t)gr * GDN_HEADS + head) * GDN_DV + j0 + j] =
                            __float2bfloat16_rn(inter + attn);
                }
            } else {
                // inter partials: each thread contributes its RT rows for its own columns
                #pragma unroll
                for (int b = 0; b < TC; ++b) {
                    float p = 0.0f;
                    #pragma unroll
                    for (int a = 0; a < RT; ++a) p = fmaf(sQr[i0 + a], Sr[a][b], p);
                    sRed[ti * VW + jb + b] = p;
                }
                // q.k row products, shared across columns
                for (int i = tid; i <= r; i += GDN_THREADS) {
                    float qk = 0.0f;
                    for (int t = 0; t < GDN_DK; ++t) qk = fmaf(sQr[t], sKb[i * GDN_DK + t], qk);
                    sQk[i] = qk;
                }
                __syncthreads();
                for (int j = tid; j < VW; j += GDN_THREADS) {
                    const float eG = __expf(sG[r]);
                    float inter = 0.0f;
                    for (int u = 0; u < GDN_DK / RT; ++u) inter += sRed[u * VW + j];
                    inter *= eG;
                    float attn = 0.0f;
                    for (int i = 0; i <= r; ++i)
                        attn = fmaf(sQk[i] * __expf(sG[r] - sG[i]), sKbS[i * VW + j], attn);
                    if (gr < valid_rows)
                        out[((size_t)gr * GDN_HEADS + head) * GDN_DV + j0 + j] =
                            __float2bfloat16_rn(inter + attn);
                }
            }
            __syncthreads();
        }

        if constexpr (CHANNEL_G) {
            // The last row is not snapshotted; snapshot_row reads rows < live only.
            if (SNAPSHOT && value_lane) {
                for (int r = 0; r + 1 < valid_rows; ++r) {
                    #pragma unroll
                    for (int a = 0; a < RT; ++a)
                        #pragma unroll
                        for (int b = 0; b < TC; ++b) {
                            float acc = Sr[a][b] *
                                __expf(gdn_gate_at<CHANNEL_G, GDN_HEADS, GDN_DK, 32>(g, sG, row0, r, valid_rows, head, CHANNEL_G ? i0 + a : j0 + jb + b));
                            for (int t = 0; t <= r; ++t)
                                acc = fmaf(sKb[t * GDN_DK + i0 + a] *
                                               __expf(gdn_gate_at<CHANNEL_G, GDN_HEADS, GDN_DK, 32>(g, sG, row0, r, valid_rows, head, CHANNEL_G ? i0 + a : j0 + jb + b)
                                                      - gdn_gate_at<CHANNEL_G, GDN_HEADS, GDN_DK, 32>(g, sG, row0, t, valid_rows, head, CHANNEL_G ? i0 + a : j0 + jb + b)),
                                           sKbS[t * VW + jb + b], acc);
                            snapshots[((size_t)r * GDN_HEADS + head) * GDN_DK * GDN_DV +
                                      (i0 + a) * GDN_DV + j0 + jb + b] = acc;
                        }
                }
            }

            // S = S * e^{G_{C-1}} + (k .* e^{G_{C-1}-G})^T @ v_new
            if (value_lane) {
                const int last = min(valid_rows - row0, GDN_CHUNK) - 1;
                float decay[CHANNEL_G ? RT : TC];
                #pragma unroll
                for (int b = 0; b < (CHANNEL_G ? RT : TC); ++b)
                    decay[b] = __expf(gdn_gate_at<CHANNEL_G, GDN_HEADS, GDN_DK, 32>(g, sG, row0, last, valid_rows, head, CHANNEL_G ? i0 + b : j0 + jb + b));
                #pragma unroll
                for (int a = 0; a < RT; ++a)
                    #pragma unroll
                    for (int b = 0; b < TC; ++b) {
                        float acc = Sr[a][b] * decay[CHANNEL_G ? a : b];
                        const int i = i0 + a;
                        #pragma unroll 4
                        for (int r = 0; r < GDN_CHUNK; ++r) {
                            // want k_r[i] * e^{Glast - G_r}; sKb holds raw k
                            const float f = __expf(
                                gdn_gate_at<CHANNEL_G, GDN_HEADS, GDN_DK, 32>(g, sG, row0, last, valid_rows, head, CHANNEL_G ? i0 + a : j0 + jb + b)
                                - gdn_gate_at<CHANNEL_G, GDN_HEADS, GDN_DK, 32>(g, sG, row0, r, valid_rows, head, CHANNEL_G ? i0 + a : j0 + jb + b));
                            acc = fmaf(sKb[r * GDN_DK + i] * f, sKbS[r * VW + jb + b], acc);
                        }
                        Sr[a][b] = acc;
                    }
            }
        } else {
            // The last row is not snapshotted; snapshot_row reads rows < live only.
            if (SNAPSHOT) {
                for (int r = 0; r + 1 < valid_rows; ++r) {
                    #pragma unroll
                    for (int a = 0; a < RT; ++a)
                        #pragma unroll
                        for (int b = 0; b < TC; ++b) {
                            float acc = Sr[a][b] * __expf(sG[r]);
                            for (int t = 0; t <= r; ++t)
                                acc = fmaf(sKb[t * GDN_DK + i0 + a] * __expf(sG[r] - sG[t]),
                                           sKbS[t * VW + jb + b], acc);
                            snapshots[((size_t)r * GDN_HEADS + head) * GDN_DK * GDN_DV +
                                      (i0 + a) * GDN_DV + j0 + jb + b] = acc;
                        }
                }
            }

            // S = S * e^{G_{C-1}} + (k .* e^{G_{C-1}-G})^T @ v_new
            {
                const float decay = __expf(sG[GDN_CHUNK - 1]);
                const float invc = 1.0f / fmaxf(decay, 1e-38f);
                #pragma unroll
                for (int a = 0; a < RT; ++a)
                    #pragma unroll
                    for (int b = 0; b < TC; ++b) {
                        float acc = Sr[a][b] * decay;
                        const int i = i0 + a;
                        #pragma unroll 4
                        for (int r = 0; r < GDN_CHUNK; ++r) {
                            // want k_r[i] * e^{Glast - G_r}; sKb holds raw k
                            const float f = __expf(sG[GDN_CHUNK - 1] - sG[r]);
                            acc = fmaf(sKb[r * GDN_DK + i] * f, sKbS[r * VW + jb + b], acc);
                        }
                        Sr[a][b] = acc;
                    }
            }
        }
        // End-of-chunk barrier: the next iteration overwrites sBeta/sG/sKb.
        __syncthreads();
    }

    if (value_lane) {
        #pragma unroll
        for (int a = 0; a < RT; ++a)
            #pragma unroll
            for (int b = 0; b < TC; ++b)
                S[(size_t)head * GDN_DK * GDN_DV + (i0 + a) * GDN_DV + j0 + jb + b] = Sr[a][b];
    }
}

// VSPLIT is fixed at setup by the prepared plan.
extern "C" __global__ __launch_bounds__(GDN_THREADS, 1)
void gdn_chunked_core_v1(const float* q, const float* k, const float* v,
                        const float* beta, const float* g, float* S,
                        __nv_bfloat16* out, const Q38SequenceFields* meta, int valid_rows) {
    gdn_chunked_core_t<1>(q, k, v, beta, g, S, out, meta, valid_rows, nullptr);
}

extern "C" __global__ __launch_bounds__(GDN_THREADS, 1)
void gdn_chunked_core_snapshot(const float* q, const float* k, const float* v,
                              const float* beta, const float* g, float* S,
                              __nv_bfloat16* out, const Q38SequenceFields* meta, int valid_rows,
                              float* snapshots) {
    gdn_chunked_core_t<1, true>(q, k, v, beta, g, S, out, meta, valid_rows, snapshots);
}

extern "C" __global__ __launch_bounds__(GDN_THREADS, 1)
void gdn_chunked_core_per_channel_v1(const float* q, const float* k, const float* v,
                                     const float* beta, const float* g, float* S,
                                     __nv_bfloat16* out, const Q38SequenceFields* meta, int valid_rows) {
    gdn_chunked_core_t<1, false, true>(q, k, v, beta, g, S, out, meta, valid_rows, nullptr);
}

extern "C" __global__ __launch_bounds__(GDN_THREADS, 1)
void gdn_chunked_core_per_channel_snapshot(const float* q, const float* k, const float* v,
                                           const float* beta, const float* g, float* S,
                                           __nv_bfloat16* out, const Q38SequenceFields* meta, int valid_rows,
                                           float* snapshots) {
    gdn_chunked_core_t<1, true, true>(q, k, v, beta, g, S, out, meta, valid_rows, snapshots);
}
