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
#include "../arch/gpu_compat.cuh"
#include <stdint.h>
#include "../quant/q38_contract.cuh"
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

#if defined(__HIP__) && !defined(GDN_KHEADS)
#define GDN_F32_C          32
#define GDN_F32_SUB        16
#define GDN_F32_VW         32
#define GDN_F32_K_LD       132
#define GDN_F32_LD36       36
#define GDN_F32_LD68       68
#define GDN_F32_OFF_W      0
#define GDN_F32_OFF_U      16384
#define GDN_F32_OFF_QK     32768
#define GDN_F32_OFF_GC     36864
#define GDN_F32_OFF_BE     36992
#define GDN_F32_OFF_SC     37120
#define GDN_F32_SLOT_BYTES 37376
#define GDN_F32_A_THREADS  256
#define GDN_F32_H_THREADS  128

extern "C" __global__ __launch_bounds__(GDN_F32_A_THREADS, 2)
void gdn_chunked_f32_stage_a(
        const float* __restrict__ q,
        const float* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ beta,
        const float* __restrict__ g,
        char* __restrict__ ws,
        const Q38SequenceFields* __restrict__ meta,
        int max_rows,
        int row_base,
        int group_rows,
        uint32_t v_row_stride) {
    if (warpSize != 32 ||
        blockDim.x != GDN_F32_A_THREADS || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != GDN_HEADS || gridDim.z != 1 ||
        max_rows <= 0 || row_base < 0 || (row_base & (GDN_F32_C - 1)) != 0 ||
        group_rows <= 0 ||
        (int)gridDim.y != (group_rows + GDN_F32_C - 1) / GDN_F32_C ||
        (v_row_stride & 7u) != 0 ||
        !aligned16(q) || !aligned16(k) || !aligned16(v) ||
        !aligned16(beta) || !aligned16(g) || !aligned16(ws)) {
        __trap(); return;
    }
    q38_meta_guard(reinterpret_cast<const Q38SequenceMeta*>(meta), true);
    const int valid_rows = meta->valid_rows;
    if (valid_rows > max_rows) { __trap(); return; }

    const int head = blockIdx.x;
    const int chunk = blockIdx.y;
    const int row0 = row_base + chunk * GDN_F32_C;
    const int live_rows = min(valid_rows, row_base + group_rows);
    if (row0 >= live_rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(16) char f32_smem[];
    float* const sK = reinterpret_cast<float*>(f32_smem);
    float* const sT = sK + GDN_F32_C * GDN_F32_K_LD;
    float* const sA = sT + GDN_F32_C * GDN_F32_LD36;
    float* const sV = sA + GDN_F32_C * GDN_F32_LD36;
    float* const sG = sV + GDN_F32_C * GDN_F32_LD36;
    float* const sBeta = sG + GDN_F32_C;
    float* const sSc = sBeta + GDN_F32_C;

    const size_t rstride = (size_t)GDN_HEADS * GDN_DK;
    const float* const kh = k + (size_t)head * GDN_DK;
    const float* const qh = q + (size_t)head * GDN_DK;
    const __nv_bfloat16* const vh = v + (size_t)head * GDN_DV;
    char* const slot = ws + ((size_t)chunk * GDN_HEADS + (size_t)head) * GDN_F32_SLOT_BYTES;

    if (tid < GDN_F32_C) {
        const int gr = row0 + tid;
        const bool live = gr < live_rows;
        sBeta[tid] = live ? beta[(size_t)gr * GDN_HEADS + head] : 0.0f;
        sG[tid] = live ? g[(size_t)gr * GDN_HEADS + head] : 0.0f;
    }
    __syncthreads();
    if (tid == 0)
        for (int r = 1; r < GDN_F32_C; ++r) sG[r] += sG[r - 1];
    __syncthreads();
    if (tid < GDN_F32_C) sSc[tid] = sBeta[tid] * __expf(sG[tid]);

    for (int vi = tid; vi < GDN_F32_C * 32; vi += GDN_F32_A_THREADS) {
        const int r = vi >> 5, c4 = vi & 31;
        const int gr = row0 + r;
        const float4 f = gr < live_rows
            ? *reinterpret_cast<const float4*>(kh + (size_t)gr * rstride + c4 * 4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(sK + r * GDN_F32_K_LD + c4 * 4) = f;
    }
    __syncthreads();

    {
        const int kz = tid >> 7;
        const int lt = tid & 127;
        const int ty = lt >> 4, tx = lt & 15;
        const int r0 = ty * 4, c0 = tx * 2;
        float acc[4][2] = {};
        if (r0 + 3 > c0) {
            const int k0 = kz * 64;
            for (int kk = 0; kk < 64; kk += 4) {
                const float4 ka0 = *reinterpret_cast<const float4*>(sK + (r0 + 0) * GDN_F32_K_LD + k0 + kk);
                const float4 ka1 = *reinterpret_cast<const float4*>(sK + (r0 + 1) * GDN_F32_K_LD + k0 + kk);
                const float4 ka2 = *reinterpret_cast<const float4*>(sK + (r0 + 2) * GDN_F32_K_LD + k0 + kk);
                const float4 ka3 = *reinterpret_cast<const float4*>(sK + (r0 + 3) * GDN_F32_K_LD + k0 + kk);
                const float4 kb0 = *reinterpret_cast<const float4*>(sK + (c0 + 0) * GDN_F32_K_LD + k0 + kk);
                const float4 kb1 = *reinterpret_cast<const float4*>(sK + (c0 + 1) * GDN_F32_K_LD + k0 + kk);
                acc[0][0] = fmaf(ka0.x, kb0.x, acc[0][0]); acc[0][0] = fmaf(ka0.y, kb0.y, acc[0][0]);
                acc[0][0] = fmaf(ka0.z, kb0.z, acc[0][0]); acc[0][0] = fmaf(ka0.w, kb0.w, acc[0][0]);
                acc[0][1] = fmaf(ka0.x, kb1.x, acc[0][1]); acc[0][1] = fmaf(ka0.y, kb1.y, acc[0][1]);
                acc[0][1] = fmaf(ka0.z, kb1.z, acc[0][1]); acc[0][1] = fmaf(ka0.w, kb1.w, acc[0][1]);
                acc[1][0] = fmaf(ka1.x, kb0.x, acc[1][0]); acc[1][0] = fmaf(ka1.y, kb0.y, acc[1][0]);
                acc[1][0] = fmaf(ka1.z, kb0.z, acc[1][0]); acc[1][0] = fmaf(ka1.w, kb0.w, acc[1][0]);
                acc[1][1] = fmaf(ka1.x, kb1.x, acc[1][1]); acc[1][1] = fmaf(ka1.y, kb1.y, acc[1][1]);
                acc[1][1] = fmaf(ka1.z, kb1.z, acc[1][1]); acc[1][1] = fmaf(ka1.w, kb1.w, acc[1][1]);
                acc[2][0] = fmaf(ka2.x, kb0.x, acc[2][0]); acc[2][0] = fmaf(ka2.y, kb0.y, acc[2][0]);
                acc[2][0] = fmaf(ka2.z, kb0.z, acc[2][0]); acc[2][0] = fmaf(ka2.w, kb0.w, acc[2][0]);
                acc[2][1] = fmaf(ka2.x, kb1.x, acc[2][1]); acc[2][1] = fmaf(ka2.y, kb1.y, acc[2][1]);
                acc[2][1] = fmaf(ka2.z, kb1.z, acc[2][1]); acc[2][1] = fmaf(ka2.w, kb1.w, acc[2][1]);
                acc[3][0] = fmaf(ka3.x, kb0.x, acc[3][0]); acc[3][0] = fmaf(ka3.y, kb0.y, acc[3][0]);
                acc[3][0] = fmaf(ka3.z, kb0.z, acc[3][0]); acc[3][0] = fmaf(ka3.w, kb0.w, acc[3][0]);
                acc[3][1] = fmaf(ka3.x, kb1.x, acc[3][1]); acc[3][1] = fmaf(ka3.y, kb1.y, acc[3][1]);
                acc[3][1] = fmaf(ka3.z, kb1.z, acc[3][1]); acc[3][1] = fmaf(ka3.w, kb1.w, acc[3][1]);
            }
        }
        float* const dst = kz == 0 ? sA : sT;
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 2; ++b)
                dst[(r0 + a) * GDN_F32_LD36 + c0 + b] = acc[a][b];
        __syncthreads();
    }
    for (int idx = tid; idx < GDN_F32_C * GDN_F32_C; idx += GDN_F32_A_THREADS) {
        const int j = idx / GDN_F32_C, i = idx - j * GDN_F32_C;
        const float sum = sA[j * GDN_F32_LD36 + i] + sT[j * GDN_F32_LD36 + i];
        const float val = (j > i && sBeta[j] != 0.0f) ? -sBeta[j] * sum * __expf(sG[j] - sG[i]) : 0.0f;
        sA[j * GDN_F32_LD36 + i] = val;
        sT[j * GDN_F32_LD36 + i] = val;
    }
    __syncthreads();

    if (warp < 2 && lane < GDN_F32_SUB) {
        const int c0 = warp * GDN_F32_SUB;
        float t[GDN_F32_SUB];
#pragma unroll
        for (int j = 0; j < GDN_F32_SUB; ++j) t[j] = sT[(c0 + lane) * GDN_F32_LD36 + c0 + j];
        for (int step = 1; step < GDN_F32_SUB; ++step) {
            float acc[GDN_F32_SUB];
            if (lane == step)
#pragma unroll
                for (int j = 0; j < step; ++j) acc[j] = t[j];
#pragma unroll
            for (int j = 0; j < GDN_F32_SUB; ++j) {
                if (j < step)
#pragma unroll
                    for (int m = j + 1; m < GDN_F32_SUB; ++m) {
                        if (m < step) {
                            const float tmj = __shfl(t[j], m, 32);
                            if (lane == step) acc[j] = fmaf(t[m], tmj, acc[j]);
                        }
                    }
            }
            if (lane == step)
#pragma unroll
                for (int j = 0; j < step; ++j) t[j] = acc[j];
        }
#pragma unroll
        for (int j = 0; j < GDN_F32_SUB; ++j)
            sT[(c0 + lane) * GDN_F32_LD36 + c0 + j] = (lane == j ? 1.0f : t[j]);
    }
    __syncthreads();
    {
        const int r = tid >> 4, c = tid & 15;
        float vv = 0.0f;
#pragma unroll
        for (int m = 0; m <= r; ++m)
            vv = fmaf(sT[(16 + r) * GDN_F32_LD36 + 16 + m], sA[(16 + m) * GDN_F32_LD36 + c], vv);
        sV[r * GDN_F32_LD36 + c] = vv;
    }
    __syncthreads();
    {
        const int r = tid >> 4, c = tid & 15;
        float t21 = 0.0f;
#pragma unroll
        for (int m = c; m < 16; ++m) t21 = fmaf(sV[r * GDN_F32_LD36 + m], sT[m * GDN_F32_LD36 + c], t21);
        sT[(16 + r) * GDN_F32_LD36 + c] = t21;
    }
    __syncthreads();

    float* const wW = reinterpret_cast<float*>(slot + GDN_F32_OFF_W);
    {
        const int r0 = warp * 4, c4 = lane;
        float acc[4][4] = {};
        for (int r = 0; r <= r0 + 3; ++r) {
            const float sc = sSc[r];
            const float t0 = (r0 + 0 >= r) ? sT[(r0 + 0) * GDN_F32_LD36 + r] * sc : 0.0f;
            const float t1 = (r0 + 1 >= r) ? sT[(r0 + 1) * GDN_F32_LD36 + r] * sc : 0.0f;
            const float t2 = (r0 + 2 >= r) ? sT[(r0 + 2) * GDN_F32_LD36 + r] * sc : 0.0f;
            const float t3 = (r0 + 3 >= r) ? sT[(r0 + 3) * GDN_F32_LD36 + r] * sc : 0.0f;
            const float4 kv = *reinterpret_cast<const float4*>(sK + r * GDN_F32_K_LD + c4 * 4);
            acc[0][0] = fmaf(t0, kv.x, acc[0][0]); acc[0][1] = fmaf(t0, kv.y, acc[0][1]);
            acc[0][2] = fmaf(t0, kv.z, acc[0][2]); acc[0][3] = fmaf(t0, kv.w, acc[0][3]);
            acc[1][0] = fmaf(t1, kv.x, acc[1][0]); acc[1][1] = fmaf(t1, kv.y, acc[1][1]);
            acc[1][2] = fmaf(t1, kv.z, acc[1][2]); acc[1][3] = fmaf(t1, kv.w, acc[1][3]);
            acc[2][0] = fmaf(t2, kv.x, acc[2][0]); acc[2][1] = fmaf(t2, kv.y, acc[2][1]);
            acc[2][2] = fmaf(t2, kv.z, acc[2][2]); acc[2][3] = fmaf(t2, kv.w, acc[2][3]);
            acc[3][0] = fmaf(t3, kv.x, acc[3][0]); acc[3][1] = fmaf(t3, kv.y, acc[3][1]);
            acc[3][2] = fmaf(t3, kv.z, acc[3][2]); acc[3][3] = fmaf(t3, kv.w, acc[3][3]);
        }
#pragma unroll
        for (int a = 0; a < 4; ++a)
            *reinterpret_cast<float4*>(wW + (size_t)(r0 + a) * GDN_DK + c4 * 4) =
                make_float4(acc[a][0], acc[a][1], acc[a][2], acc[a][3]);
    }
    __syncthreads();

    float* const wqk = reinterpret_cast<float*>(slot + GDN_F32_OFF_QK);
    {
        float* const sQ_h = sA;
        const int ty = tid >> 4, tx = tid & 15;
        const int r0 = ty * 2, c0 = tx * 2;
        float acc[2][2] = {};
        for (int dh = 0; dh < 2; ++dh) {
            for (int vi = tid; vi < GDN_F32_C * 16; vi += GDN_F32_A_THREADS) {
                const int r = vi >> 4, c4 = vi & 15;
                const int gr = row0 + r;
                *reinterpret_cast<float4*>(sQ_h + r * GDN_F32_LD68 + c4 * 4) = gr < live_rows
                    ? *reinterpret_cast<const float4*>(qh + (size_t)gr * rstride + dh * 64 + c4 * 4)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            __syncthreads();
            if (r0 + 1 >= c0) {
                const int k0 = dh * 64;
                for (int kk = 0; kk < 64; kk += 4) {
                    const float4 q0 = *reinterpret_cast<const float4*>(sQ_h + (r0 + 0) * GDN_F32_LD68 + kk);
                    const float4 q1 = *reinterpret_cast<const float4*>(sQ_h + (r0 + 1) * GDN_F32_LD68 + kk);
                    const float4 k0v = *reinterpret_cast<const float4*>(sK + (c0 + 0) * GDN_F32_K_LD + k0 + kk);
                    const float4 k1v = *reinterpret_cast<const float4*>(sK + (c0 + 1) * GDN_F32_K_LD + k0 + kk);
                    acc[0][0] = fmaf(q0.x, k0v.x, acc[0][0]); acc[0][0] = fmaf(q0.y, k0v.y, acc[0][0]);
                    acc[0][0] = fmaf(q0.z, k0v.z, acc[0][0]); acc[0][0] = fmaf(q0.w, k0v.w, acc[0][0]);
                    acc[0][1] = fmaf(q0.x, k1v.x, acc[0][1]); acc[0][1] = fmaf(q0.y, k1v.y, acc[0][1]);
                    acc[0][1] = fmaf(q0.z, k1v.z, acc[0][1]); acc[0][1] = fmaf(q0.w, k1v.w, acc[0][1]);
                    acc[1][0] = fmaf(q1.x, k0v.x, acc[1][0]); acc[1][0] = fmaf(q1.y, k0v.y, acc[1][0]);
                    acc[1][0] = fmaf(q1.z, k0v.z, acc[1][0]); acc[1][0] = fmaf(q1.w, k0v.w, acc[1][0]);
                    acc[1][1] = fmaf(q1.x, k1v.x, acc[1][1]); acc[1][1] = fmaf(q1.y, k1v.y, acc[1][1]);
                    acc[1][1] = fmaf(q1.z, k1v.z, acc[1][1]); acc[1][1] = fmaf(q1.w, k1v.w, acc[1][1]);
                }
            }
            __syncthreads();
        }
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                const int j = r0 + a, i = c0 + b;
                sA[j * GDN_F32_LD36 + i] = j >= i ? acc[a][b] * __expf(sG[j] - sG[i]) : 0.0f;
            }
        __syncthreads();
        for (int vi = tid; vi < GDN_F32_C * 8; vi += GDN_F32_A_THREADS) {
            const int r = vi >> 3, c4 = vi & 7;
            *reinterpret_cast<float4*>(wqk + r * GDN_F32_C + c4 * 4) =
                *reinterpret_cast<const float4*>(sA + r * GDN_F32_LD36 + c4 * 4);
        }
    }
    __syncthreads();

    for (int vi = tid; vi < GDN_F32_C * 16; vi += GDN_F32_A_THREADS) {
        const int r = vi >> 4, c8 = vi & 15;
        const int gr = row0 + r;
        const float sb = gr < live_rows ? sBeta[r] : 0.0f;
        if (gr < live_rows) {
            const uint4 vec = *reinterpret_cast<const uint4*>(vh + (size_t)gr * v_row_stride + c8 * 8);
            __nv_bfloat16 h[8];
            __builtin_memcpy(h, &vec, 16);
            *reinterpret_cast<float4*>(sK + r * GDN_F32_K_LD + c8 * 8 + 0) = make_float4(
                __bfloat162float(h[0]) * sb, __bfloat162float(h[1]) * sb,
                __bfloat162float(h[2]) * sb, __bfloat162float(h[3]) * sb);
            *reinterpret_cast<float4*>(sK + r * GDN_F32_K_LD + c8 * 8 + 4) = make_float4(
                __bfloat162float(h[4]) * sb, __bfloat162float(h[5]) * sb,
                __bfloat162float(h[6]) * sb, __bfloat162float(h[7]) * sb);
        } else {
            *reinterpret_cast<float4*>(sK + r * GDN_F32_K_LD + c8 * 8 + 0) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(sK + r * GDN_F32_K_LD + c8 * 8 + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    float* const wU = reinterpret_cast<float*>(slot + GDN_F32_OFF_U);
    {
        const int r0 = warp * 4, c4 = lane;
        float acc[4][4] = {};
        for (int r = 0; r <= r0 + 3; ++r) {
            const float t0 = (r0 + 0 >= r) ? sT[(r0 + 0) * GDN_F32_LD36 + r] : 0.0f;
            const float t1 = (r0 + 1 >= r) ? sT[(r0 + 1) * GDN_F32_LD36 + r] : 0.0f;
            const float t2 = (r0 + 2 >= r) ? sT[(r0 + 2) * GDN_F32_LD36 + r] : 0.0f;
            const float t3 = (r0 + 3 >= r) ? sT[(r0 + 3) * GDN_F32_LD36 + r] : 0.0f;
            const float4 vv = *reinterpret_cast<const float4*>(sK + r * GDN_F32_K_LD + c4 * 4);
            acc[0][0] = fmaf(t0, vv.x, acc[0][0]); acc[0][1] = fmaf(t0, vv.y, acc[0][1]);
            acc[0][2] = fmaf(t0, vv.z, acc[0][2]); acc[0][3] = fmaf(t0, vv.w, acc[0][3]);
            acc[1][0] = fmaf(t1, vv.x, acc[1][0]); acc[1][1] = fmaf(t1, vv.y, acc[1][1]);
            acc[1][2] = fmaf(t1, vv.z, acc[1][2]); acc[1][3] = fmaf(t1, vv.w, acc[1][3]);
            acc[2][0] = fmaf(t2, vv.x, acc[2][0]); acc[2][1] = fmaf(t2, vv.y, acc[2][1]);
            acc[2][2] = fmaf(t2, vv.z, acc[2][2]); acc[2][3] = fmaf(t2, vv.w, acc[2][3]);
            acc[3][0] = fmaf(t3, vv.x, acc[3][0]); acc[3][1] = fmaf(t3, vv.y, acc[3][1]);
            acc[3][2] = fmaf(t3, vv.z, acc[3][2]); acc[3][3] = fmaf(t3, vv.w, acc[3][3]);
        }
#pragma unroll
        for (int a = 0; a < 4; ++a)
            *reinterpret_cast<float4*>(wU + (size_t)(r0 + a) * GDN_DV + c4 * 4) =
                make_float4(acc[a][0], acc[a][1], acc[a][2], acc[a][3]);
    }
    if (tid < GDN_F32_C) {
        reinterpret_cast<float*>(slot + GDN_F32_OFF_GC)[tid] = sG[tid];
        reinterpret_cast<float*>(slot + GDN_F32_OFF_BE)[tid] = sBeta[tid];
        reinterpret_cast<float*>(slot + GDN_F32_OFF_SC)[tid] = sSc[tid];
    }
}

extern "C" __global__ __launch_bounds__(GDN_F32_H_THREADS, 2)
void gdn_chunked_f32_stage_h(
        const float* __restrict__ q,
        const float* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ beta,
        const float* __restrict__ g,
        float* __restrict__ S,
        __nv_bfloat16* __restrict__ out,
        const char* __restrict__ ws,
        const Q38SequenceFields* __restrict__ meta,
        int max_rows,
        int row_base,
        int group_rows) {
    (void)v; (void)beta; (void)g;
    if (warpSize != 32 ||
        blockDim.x != GDN_F32_H_THREADS || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != (GDN_DV / GDN_F32_VW) || gridDim.y != GDN_HEADS || gridDim.z != 1 ||
        max_rows <= 0 || row_base < 0 || (row_base & (GDN_F32_C - 1)) != 0 ||
        group_rows <= 0 ||
        !aligned16(q) || !aligned16(k) || !aligned16(S) || !aligned16(out) || !aligned16(ws)) {
        __trap(); return;
    }
    q38_meta_guard(reinterpret_cast<const Q38SequenceMeta*>(meta), true);
    const int valid_rows = meta->valid_rows;
    if (valid_rows > max_rows) { __trap(); return; }

    const int live_rows = min(valid_rows, row_base + group_rows);
    if (live_rows <= row_base) return;
    const int nchunk = (live_rows - row_base + GDN_F32_C - 1) / GDN_F32_C;

    const int head = blockIdx.y;
    const int j0 = blockIdx.x * GDN_F32_VW;
    const int tid = threadIdx.x;

    extern __shared__ __align__(16) char f32_smem[];
    float* const sS = reinterpret_cast<float*>(f32_smem);
    float* const sA = sS + GDN_DK * GDN_F32_LD36;
    float* const sVn = sA + GDN_F32_C * GDN_F32_LD36;
    float* const sTile = sVn + GDN_F32_C * GDN_F32_LD36;
    float* const sG = sTile + GDN_F32_C * GDN_F32_LD36;
    float* const sExpG = sG + GDN_F32_C;

    const size_t rstride = (size_t)GDN_HEADS * GDN_DK;
    const float* const kh = k + (size_t)head * GDN_DK;
    const float* const qh = q + (size_t)head * GDN_DK;

    const int sg = tid >> 3, sc = tid & 7;
    const int si0 = sg * 8, sj0 = sc * 4;
    float Sr[8][4];
#pragma unroll
    for (int a = 0; a < 8; ++a) {
        const float4 f = *reinterpret_cast<const float4*>(
            S + (size_t)head * GDN_DK * GDN_DV + (size_t)(si0 + a) * GDN_DV + j0 + sj0);
        Sr[a][0] = f.x; Sr[a][1] = f.y; Sr[a][2] = f.z; Sr[a][3] = f.w;
    }

    const int ty = tid >> 3, tx = tid & 7;
    const int mr0 = ty * 2, mc0 = tx * 4;

    for (int c = 0; c < nchunk; ++c) {
        const int row0 = row_base + c * GDN_F32_C;
        const char* const slot = ws + ((size_t)c * GDN_HEADS + (size_t)head) * GDN_F32_SLOT_BYTES;
        const float* const wW = reinterpret_cast<const float*>(slot + GDN_F32_OFF_W);
        const float* const wU = reinterpret_cast<const float*>(slot + GDN_F32_OFF_U);
        const float* const wqk = reinterpret_cast<const float*>(slot + GDN_F32_OFF_QK);
        const float* const wGc = reinterpret_cast<const float*>(slot + GDN_F32_OFF_GC);

        if (tid < GDN_F32_C) {
            const float gv = wGc[tid];
            sG[tid] = gv;
            sExpG[tid] = __expf(gv);
        }
#pragma unroll
        for (int a = 0; a < 8; ++a)
            *reinterpret_cast<float4*>(sS + (si0 + a) * GDN_F32_LD36 + sj0) =
                make_float4(Sr[a][0], Sr[a][1], Sr[a][2], Sr[a][3]);
        __syncthreads();

        {
            float c0[4] = {}, c1[4] = {};
            for (int kt = 0; kt < 4; ++kt) {
                for (int vi = tid; vi < GDN_F32_C * 8; vi += GDN_F32_H_THREADS) {
                    const int r = vi >> 3, col4 = vi & 7;
                    *reinterpret_cast<float4*>(sTile + r * GDN_F32_LD36 + col4 * 4) =
                        *reinterpret_cast<const float4*>(wW + (size_t)r * GDN_DK + kt * 32 + col4 * 4);
                }
                __syncthreads();
                const int kb = kt * 32;
#pragma unroll 4
                for (int kk = 0; kk < 32; ++kk) {
                    const float a0 = sTile[(mr0 + 0) * GDN_F32_LD36 + kk];
                    const float a1 = sTile[(mr0 + 1) * GDN_F32_LD36 + kk];
                    const float4 bv = *reinterpret_cast<const float4*>(sS + (kb + kk) * GDN_F32_LD36 + mc0);
                    c0[0] = fmaf(a0, bv.x, c0[0]); c0[1] = fmaf(a0, bv.y, c0[1]);
                    c0[2] = fmaf(a0, bv.z, c0[2]); c0[3] = fmaf(a0, bv.w, c0[3]);
                    c1[0] = fmaf(a1, bv.x, c1[0]); c1[1] = fmaf(a1, bv.y, c1[1]);
                    c1[2] = fmaf(a1, bv.z, c1[2]); c1[3] = fmaf(a1, bv.w, c1[3]);
                }
                __syncthreads();
            }
            *reinterpret_cast<float4*>(sA + (mr0 + 0) * GDN_F32_LD36 + mc0) = make_float4(c0[0], c0[1], c0[2], c0[3]);
            *reinterpret_cast<float4*>(sA + (mr0 + 1) * GDN_F32_LD36 + mc0) = make_float4(c1[0], c1[1], c1[2], c1[3]);
            __syncthreads();
        }

        for (int vi = tid; vi < GDN_F32_C * 8; vi += GDN_F32_H_THREADS) {
            const int r = vi >> 3, col4 = vi & 7;
            const float4 u4 = *reinterpret_cast<const float4*>(wU + (size_t)r * GDN_DV + j0 + col4 * 4);
            const float4 a4 = *reinterpret_cast<const float4*>(sA + r * GDN_F32_LD36 + col4 * 4);
            *reinterpret_cast<float4*>(sVn + r * GDN_F32_LD36 + col4 * 4) =
                make_float4(u4.x - a4.x, u4.y - a4.y, u4.z - a4.z, u4.w - a4.w);
        }
        __syncthreads();

        {
            float c0[4] = {}, c1[4] = {};
            for (int vi = tid; vi < GDN_F32_C * 8; vi += GDN_F32_H_THREADS) {
                const int r = vi >> 3, col4 = vi & 7;
                *reinterpret_cast<float4*>(sTile + r * GDN_F32_LD36 + col4 * 4) =
                    *reinterpret_cast<const float4*>(wqk + r * GDN_F32_C + col4 * 4);
            }
            __syncthreads();
#pragma unroll 4
            for (int kk = 0; kk < GDN_F32_C; ++kk) {
                const float a0 = sTile[(mr0 + 0) * GDN_F32_LD36 + kk];
                const float a1 = sTile[(mr0 + 1) * GDN_F32_LD36 + kk];
                const float4 bv = *reinterpret_cast<const float4*>(sVn + kk * GDN_F32_LD36 + mc0);
                c0[0] = fmaf(a0, bv.x, c0[0]); c0[1] = fmaf(a0, bv.y, c0[1]);
                c0[2] = fmaf(a0, bv.z, c0[2]); c0[3] = fmaf(a0, bv.w, c0[3]);
                c1[0] = fmaf(a1, bv.x, c1[0]); c1[1] = fmaf(a1, bv.y, c1[1]);
                c1[2] = fmaf(a1, bv.z, c1[2]); c1[3] = fmaf(a1, bv.w, c1[3]);
            }
            __syncthreads();

            for (int kt = 0; kt < 4; ++kt) {
                for (int vi = tid; vi < GDN_F32_C * 8; vi += GDN_F32_H_THREADS) {
                    const int r = vi >> 3, col4 = vi & 7;
                    const int gr = row0 + r;
                    const float eg = gr < live_rows ? sExpG[r] : 0.0f;
                    const float4 qf = gr < live_rows
                        ? *reinterpret_cast<const float4*>(qh + (size_t)gr * rstride + kt * 32 + col4 * 4)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<float4*>(sTile + r * GDN_F32_LD36 + col4 * 4) =
                        make_float4(qf.x * eg, qf.y * eg, qf.z * eg, qf.w * eg);
                }
                __syncthreads();
                const int kb = kt * 32;
#pragma unroll 4
                for (int kk = 0; kk < 32; ++kk) {
                    const float a0 = sTile[(mr0 + 0) * GDN_F32_LD36 + kk];
                    const float a1 = sTile[(mr0 + 1) * GDN_F32_LD36 + kk];
                    const float4 bv = *reinterpret_cast<const float4*>(sS + (kb + kk) * GDN_F32_LD36 + mc0);
                    c0[0] = fmaf(a0, bv.x, c0[0]); c0[1] = fmaf(a0, bv.y, c0[1]);
                    c0[2] = fmaf(a0, bv.z, c0[2]); c0[3] = fmaf(a0, bv.w, c0[3]);
                    c1[0] = fmaf(a1, bv.x, c1[0]); c1[1] = fmaf(a1, bv.y, c1[1]);
                    c1[2] = fmaf(a1, bv.z, c1[2]); c1[3] = fmaf(a1, bv.w, c1[3]);
                }
                __syncthreads();
            }

            *reinterpret_cast<float4*>(sA + (mr0 + 0) * GDN_F32_LD36 + mc0) = make_float4(c0[0], c0[1], c0[2], c0[3]);
            *reinterpret_cast<float4*>(sA + (mr0 + 1) * GDN_F32_LD36 + mc0) = make_float4(c1[0], c1[1], c1[2], c1[3]);
            __syncthreads();
            for (int vi = tid; vi < GDN_F32_C * 4; vi += GDN_F32_H_THREADS) {
                const int r = vi >> 2, c8 = vi & 3;
                const int gr = row0 + r;
                if (gr < live_rows) {
                    const float* const ap = sA + r * GDN_F32_LD36 + c8 * 8;
                    __nv_bfloat16 h[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) h[j] = __float2bfloat16_rn(ap[j]);
                    uint4 vec;
                    __builtin_memcpy(&vec, h, 16);
                    *reinterpret_cast<uint4*>(out + ((size_t)gr * GDN_HEADS + head) * GDN_DV + j0 + c8 * 8) = vec;
                }
            }
        }

        const float gl = sG[GDN_F32_C - 1];
        const float decay = __expf(gl);
        if (tid < GDN_F32_C) {
            const int gr = row0 + tid;
            sExpG[tid] = gr < live_rows ? __expf(gl - sG[tid]) : 0.0f;
        }
#pragma unroll
        for (int a = 0; a < 8; ++a) {
            Sr[a][0] *= decay; Sr[a][1] *= decay; Sr[a][2] *= decay; Sr[a][3] *= decay;
        }
        __syncthreads();

        for (int vi = tid; vi < GDN_F32_C * 32; vi += GDN_F32_H_THREADS) {
            const int r = vi >> 5, c4 = vi & 31;
            const int gr = row0 + r;
            const float sg = sExpG[r];
            const float4 kf = gr < live_rows
                ? *reinterpret_cast<const float4*>(kh + (size_t)gr * rstride + c4 * 4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(sS + r * GDN_F32_K_LD + c4 * 4) =
                make_float4(kf.x * sg, kf.y * sg, kf.z * sg, kf.w * sg);
        }
        __syncthreads();
#pragma unroll 4
        for (int r = 0; r < GDN_F32_C; ++r) {
            const float4 vv = *reinterpret_cast<const float4*>(sVn + r * GDN_F32_LD36 + sj0);
#pragma unroll
            for (int a = 0; a < 8; ++a) {
                const float kv = sS[r * GDN_F32_K_LD + si0 + a];
                Sr[a][0] = fmaf(kv, vv.x, Sr[a][0]);
                Sr[a][1] = fmaf(kv, vv.y, Sr[a][1]);
                Sr[a][2] = fmaf(kv, vv.z, Sr[a][2]);
                Sr[a][3] = fmaf(kv, vv.w, Sr[a][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int a = 0; a < 8; ++a)
        *reinterpret_cast<float4*>(
            S + (size_t)head * GDN_DK * GDN_DV + (size_t)(si0 + a) * GDN_DV + j0 + sj0) =
            make_float4(Sr[a][0], Sr[a][1], Sr[a][2], Sr[a][3]);
}
#endif
