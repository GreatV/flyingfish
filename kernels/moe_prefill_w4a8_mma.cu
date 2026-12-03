// Ada sm_89 grouped W4A8 (exact E2M1->E4M3 bridge, m16n8k32 FP8 MMA, UE8M0 block-32) MoE prefill.
#include "q38_contract.cuh"

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890

constexpr int W4A8_BK = 64;
constexpr int W4A8_BK_BYTES_B = W4A8_BK / 2;
constexpr int W4A8_DOWN_BN = 128;
constexpr int W4A8_EPI_DOWN_STRIDE = W4A8_DOWN_BN + 8;

constexpr int GU_STAGES = 2;
constexpr int DN_STAGES = 3;

template <int BM, int BN>
struct alignas(128) GateUpPipe {
    uint8_t a[GU_STAGES][BM * W4A8_BK];
    uint8_t b_gate[GU_STAGES][BN * W4A8_BK_BYTES_B];
    uint8_t b_up[GU_STAGES][BN * W4A8_BK_BYTES_B];
    uint16_t sfa[GU_STAGES][BM];
    uint16_t sfb_gate[GU_STAGES][BN];
    uint16_t sfb_up[GU_STAGES][BN];
};

template <int BM, int BN>
union alignas(128) GateUpSmem {
    GateUpPipe<BM, BN> pipe;
    uint16_t epi[BM][BN];
};

template <int BM>
struct alignas(128) DownPipe {
    uint8_t a[DN_STAGES][BM * W4A8_BK];
    uint8_t b[DN_STAGES][W4A8_DOWN_BN * W4A8_BK_BYTES_B];
    uint16_t sfa[DN_STAGES][BM];
    uint16_t sfb[DN_STAGES][W4A8_DOWN_BN];
};

template <int BM>
union alignas(128) DownSmem {
    DownPipe<BM> pipe;
    uint16_t epi[BM][W4A8_EPI_DOWN_STRIDE];
};

static_assert(sizeof(GateUpSmem<32, 128>) == 21632, "gate_up m32n128 SMEM size");
static_assert(sizeof(GateUpSmem<64, 64>) == 17152, "gate_up m64n64 SMEM size");
static_assert(sizeof(DownSmem<32>) == 19456, "down m32 SMEM size");
static_assert(sizeof(DownSmem<64>) == 25728, "down m64 SMEM size");
static_assert(sizeof(GateUpSmem<32, 128>) <= 49152 && sizeof(DownSmem<64>) <= 49152, "fits static 48 KiB SMEM");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int swizzle_a_c16(int row, int c16) {
    return c16 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ int swizzle_b_c16(int row, int c16) {
    return c16 ^ ((row >> 2) & 1);
}

__device__ __forceinline__ void validate_ue8m0_pair(uint16_t v) {
    if ((v & 0xffu) == 0xffu || (v >> 8) == 0xffu) {
        __trap();
    }
}

__device__ __forceinline__ float ue8m0_fast(uint32_t code) {
    const uint32_t bits = (code == 0u) ? 0x00400000u : (code << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue8m0_fma_scaled(
        float blk, uint32_t ca, uint32_t cb, float acc) {
    const int sum = int(ca) + int(cb) - 127;
    if (sum >= 1 && sum <= 254) {
        return fmaf(blk, __uint_as_float(uint32_t(sum) << 23), acc);
    }
    if (blk == 0.0f) return acc;
    return fmaf(blk * ue8m0_fast(ca), ue8m0_fast(cb), acc);
}

__device__ __forceinline__ void act_quant32_strict(
        float value, unsigned char* code, unsigned char* scale_code) {
    if (!isfinite(value)) {
        __trap();
    }
    float amax = fabsf(value);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(FF_WARP_MASK, amax, off));
    }
    amax = fmaxf(amax, 1e-4f);
    const int exponent = act_quant_log2_ceil(amax * (1.0f / 448.0f));
    if (exponent < -127 || exponent > 127) {
        __trap();
    }
    const float scale = act_quant_pow2(exponent);
    *code = e4m3_encode_finite(fminf(448.0f, fmaxf(-448.0f, value / scale)));
    *scale_code = static_cast<unsigned char>(exponent + 127);
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

// Exact bit-for-bit conversion of 4 packed E2M1 nibbles -> 4 FP8 E4M3 bytes via PRMT.
__device__ __forceinline__ uint32_t unpack_4nibbles_to_e4m3(uint32_t p16) {
    const uint32_t mags = __byte_perm(0x3c383000u, 0x4c484440u, p16 & 0x7777u);
    const uint32_t s = p16 & 0x8888u;
    const uint32_t s2 = (s & 0x0088u) | ((s & 0x8800u) << 8);
    const uint32_t signs = ((s2 & 0x00080008u) << 4) | ((s2 & 0x00800080u) << 8);
    return mags | signs;
}

__device__ __forceinline__ void unpack_b_e2m1_to_e4m3(
        uint32_t w, uint32_t& b0, uint32_t& b1, int lane) {
    const int quad_base = lane & ~3;
    const int tid = lane & 3;
    const uint32_t src_lo = __shfl_sync(FF_WARP_MASK, w, quad_base | (tid >> 1));
    const uint32_t src_hi = __shfl_sync(FF_WARP_MASK, w, quad_base | (2 + (tid >> 1)));
    const int shift = (tid & 1) * 16;
    b0 = unpack_4nibbles_to_e4m3((src_lo >> shift) & 0xffffu);
    b1 = unpack_4nibbles_to_e4m3((src_hi >> shift) & 0xffffu);
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
        float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int M_ATOMS>
__device__ __forceinline__ void load_a_frags(
        uint32_t (&a_frag)[M_ATOMS][4], const uint8_t* smem_a, int warp_m_local, int ki, int lane) {
    const int lane_c16 = ki * 2 + (lane >> 4);
    #pragma unroll
    for (int mi = 0; mi < M_ATOMS; ++mi) {
        const int lane_row = warp_m_local + mi * 16 + (lane & 15);
        const int sc16 = swizzle_a_c16(lane_row, lane_c16);
        ldmatrix_x4(
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            smem_u32(smem_a + lane_row * W4A8_BK + sc16 * 16));
    }
}

__device__ __forceinline__ void load_b_pair_raw(
        uint32_t& w0, uint32_t& w1, const uint8_t* smem_b, int b_row_base, int ki, int lane) {
    const int lane_row = b_row_base + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int sc16 = swizzle_b_c16(lane_row, ki);
    ldmatrix_x2(w0, w1, smem_u32(smem_b + lane_row * W4A8_BK_BYTES_B + sc16 * 16));
}

template <int BM>
__device__ __forceinline__ void load_a_and_sfa(
        uint8_t* smem_a,
        uint16_t (&smem_sfa)[BM],
        const uint8_t* x_codes,
        const uint8_t* x_scales,
        uint64_t pos_base,
        uint64_t pos_end,
        uint64_t k0,
        uint64_t k,
        int tid) {
    const uint64_t k_groups = k >> 5;
    const uint64_t k0_groups = k0 >> 5;
    const int r = tid >> 2;
    const int c16 = tid & 3;
    if (r < BM) {
        const int sc16 = swizzle_a_c16(r, c16);
        uint8_t* const dst_a = smem_a + r * W4A8_BK + sc16 * 16;
        const uint64_t g_pos = pos_base + uint64_t(r);
        if (g_pos < pos_end) {
            cp_async_cg_16(smem_u32(dst_a), x_codes + g_pos * k + k0 + uint64_t(c16 * 16));
        } else {
            *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < BM) {
        const uint64_t g_pos = pos_base + uint64_t(tid);
        uint16_t sv = 0x7f7fu;
        if (g_pos < pos_end) {
            sv = __ldg(reinterpret_cast<const uint16_t*>(x_scales + g_pos * k_groups + k0_groups));
            validate_ue8m0_pair(sv);
        }
        smem_sfa[tid] = sv;
    }
}

template <int BN>
__device__ __forceinline__ void load_b_and_sfb(
        uint8_t* smem_b,
        uint16_t (&smem_sfb)[BN],
        const uint8_t* w_codes,
        const uint8_t* w_scales,
        uint64_t n0,
        uint64_t n,
        uint64_t k0,
        uint64_t k,
        int tid) {
    const uint64_t k_bytes = k >> 1;
    const uint64_t k_groups = k >> 5;
    const uint64_t k0_bytes = k0 >> 1;
    const uint64_t k0_groups = k0 >> 5;
    const int rb = tid >> 1;
    const int cb16 = tid & 1;
    if (rb < BN) {
        const int scb16 = swizzle_b_c16(rb, cb16);
        uint8_t* const dst_b = smem_b + rb * W4A8_BK_BYTES_B + scb16 * 16;
        const uint64_t g_col = n0 + uint64_t(rb);
        if (g_col < n) {
            cp_async_cg_16(
                smem_u32(dst_b), w_codes + g_col * k_bytes + k0_bytes + uint64_t(cb16 * 16));
        } else {
            *reinterpret_cast<uint4*>(dst_b) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < BN) {
        const uint64_t g_sc = n0 + uint64_t(tid);
        uint16_t sv = 0x7f7fu;
        if (g_sc < n) {
            sv = __ldg(reinterpret_cast<const uint16_t*>(w_scales + g_sc * k_groups + k0_groups));
            validate_ue8m0_pair(sv);
        }
        smem_sfb[tid] = sv;
    }
}

template <int M_ATOMS, int BN, int KI>
__device__ __forceinline__ void mma_step_4n_sm89(
        float (&acc)[M_ATOMS][4][4],
        const uint32_t (&a_frag)[M_ATOMS][4],
        const uint8_t* smem_b,
        const uint32_t (&sa0)[M_ATOMS],
        const uint32_t (&sa1)[M_ATOMS],
        const uint16_t (&smem_sfb)[BN],
        int warp_n_local,
        int thread,
        int lane) {
    constexpr int SHIFT = KI * 8;
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
        uint32_t w0, w1;
        load_b_pair_raw(w0, w1, smem_b, warp_n_local + nb * 16, KI, lane);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ni = nb * 2 + sub;
            uint32_t b0, b1;
            unpack_b_e2m1_to_e4m3(sub == 0 ? w0 : w1, b0, b1, lane);
            const int c0 = warp_n_local + ni * 8 + 2 * thread;
            const uint32_t sb0 = (uint32_t(smem_sfb[c0]) >> SHIFT) & 0xffu;
            const uint32_t sb1 = (uint32_t(smem_sfb[c0 + 1]) >> SHIFT) & 0xffu;
            #pragma unroll
            for (int mi = 0; mi < M_ATOMS; ++mi) {
                float blk[4] = {};
                mma_fp8_m16n8k32(blk, a_frag[mi], b0, b1);
                acc[mi][ni][0] = ue8m0_fma_scaled(blk[0], sa0[mi], sb0, acc[mi][ni][0]);
                acc[mi][ni][1] = ue8m0_fma_scaled(blk[1], sa0[mi], sb1, acc[mi][ni][1]);
                acc[mi][ni][2] = ue8m0_fma_scaled(blk[2], sa1[mi], sb0, acc[mi][ni][2]);
                acc[mi][ni][3] = ue8m0_fma_scaled(blk[3], sa1[mi], sb1, acc[mi][ni][3]);
            }
        }
    }
}

__device__ __forceinline__ __nv_bfloat16 swiglu_clamped_weighted(
        float gate_val, float up_val, float limit, float route_weight) {
    if (!isfinite(gate_val) || !isfinite(up_val) || !isfinite(route_weight)) {
        __trap();
    }
    float g = __bfloat162float(__float2bfloat16_rn(gate_val));
    float u = __bfloat162float(__float2bfloat16_rn(up_val));
    g = fminf(g, limit);
    u = fmaxf(fminf(u, limit), -limit);
    const float silu_g = g / (1.0f + expf(-g));
    return __float2bfloat16_rn((silu_g * u) * route_weight);
}

// Each warp owns 16x32 (M_ATOMS=1, N_ATOMS=4): BM=32,BN=128 uses 2x4 warps; BM=64,BN=64 uses 4x2 warps.
template <int BM, int BN>
__device__ __forceinline__ void run_gate_up_sm89(
        const uint8_t* x_codes,
        const uint8_t* x_scales,
        const float* w_perm,
        const unsigned long long* slots,
        const unsigned* slot_valid,
        const int* offsets,
        const uint32_t* tile_map,
        const int* total_m_tiles,
        uint8_t* h_codes,
        uint8_t* h_scales,
        int experts,
        int hidden,
        int inter,
        float swiglu_limit) {
    static_assert((BM == 32 && BN == 128) || (BM == 64 && BN == 64), "warp tile is 16x32");
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 ||
        experts <= 0 || hidden <= 0 || inter <= 0 || (hidden & 63) != 0 || (inter & 31) != 0 ||
        !(swiglu_limit > 0.0f) || !isfinite(swiglu_limit) ||
        !aligned16(x_codes) || !aligned16(x_scales) || !aligned16(h_codes) || !aligned16(h_scales)) {
        __trap();
        return;
    }
    const int m_tile_idx = int(blockIdx.y);
    if (m_tile_idx >= *total_m_tiles) {
        return;
    }
    const uint32_t packed_tile = tile_map[m_tile_idx];
    const int expert = int(packed_tile >> 16);
    const int local_tile = int(packed_tile & 0xffffu);
    if ((unsigned)expert >= (unsigned)experts || slot_valid[expert] == 0u) {
        __trap();
        return;
    }
    const int seg_start = offsets[expert];
    const int seg_end = offsets[expert + 1];
    const uint64_t pos_base_u = uint64_t(seg_start) + uint64_t(local_tile) * uint64_t(BM);
    if (pos_base_u >= uint64_t(seg_end)) {
        return;
    }
    const int pos_base = int(pos_base_u);
    const unsigned long long* const slot = slots + size_t(expert) * 6u;
    __shared__ unsigned long long s_slot[4];
    __shared__ int s_bounds[2];
    const int tid = int(threadIdx.x);
    if (tid < 4) {
        const unsigned long long ptr = slot[tid];
        if (!aligned16(reinterpret_cast<const void*>(ptr))) {
            __trap();
        }
        s_slot[tid] = ptr;
    }
    if (tid == 0) {
        s_bounds[0] = pos_base;
        s_bounds[1] = seg_end;
    }
    __syncthreads();

    constexpr int WARPS_N = BN / 32;
    __shared__ GateUpSmem<BM, BN> smem;

    const uint64_t n0 = uint64_t(blockIdx.x) * uint64_t(BN);
    const uint64_t nu = uint64_t(inter);
    if (n0 >= nu) {
        return;
    }
    const uint64_t ku = uint64_t(hidden);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id / WARPS_N;
    const int wn = warp_id % WARPS_N;
    const int group = lane >> 2;
    const int thread = lane & 3;
    const int warp_m_local = wm * 16;
    const int warp_n_local = wn * 32;

    const int num_k = hidden / W4A8_BK;
    load_a_and_sfa<BM>(
        smem.pipe.a[0], smem.pipe.sfa[0], x_codes, x_scales,
        uint64_t(s_bounds[0]), uint64_t(s_bounds[1]), 0ull, ku, tid);
    load_b_and_sfb<BN>(
        smem.pipe.b_gate[0], smem.pipe.sfb_gate[0],
        reinterpret_cast<const uint8_t*>(s_slot[0]), reinterpret_cast<const uint8_t*>(s_slot[1]),
        n0, nu, 0ull, ku, tid);
    load_b_and_sfb<BN>(
        smem.pipe.b_up[0], smem.pipe.sfb_up[0],
        reinterpret_cast<const uint8_t*>(s_slot[2]), reinterpret_cast<const uint8_t*>(s_slot[3]),
        n0, nu, 0ull, ku, tid);
    cp_async_commit();

    float gate_acc[1][4][4] = {};
    float up_acc[1][4][4] = {};

    for (int t = 0; t < num_k; ++t) {
        cp_async_wait_group<0>();
        __syncthreads();

        const int cur_s = t & 1;
        const int next_t = t + 1;
        if (next_t < num_k) {
            const int dst_s = next_t & 1;
            const uint64_t nk0 = uint64_t(next_t) * W4A8_BK;
            load_a_and_sfa<BM>(
                smem.pipe.a[dst_s], smem.pipe.sfa[dst_s],
                x_codes, x_scales, uint64_t(s_bounds[0]), uint64_t(s_bounds[1]), nk0, ku, tid);
            load_b_and_sfb<BN>(
                smem.pipe.b_gate[dst_s], smem.pipe.sfb_gate[dst_s],
                reinterpret_cast<const uint8_t*>(s_slot[0]),
                reinterpret_cast<const uint8_t*>(s_slot[1]),
                n0, nu, nk0, ku, tid);
            load_b_and_sfb<BN>(
                smem.pipe.b_up[dst_s], smem.pipe.sfb_up[dst_s],
                reinterpret_cast<const uint8_t*>(s_slot[2]),
                reinterpret_cast<const uint8_t*>(s_slot[3]),
                n0, nu, nk0, ku, tid);
            cp_async_commit();
        }

        uint32_t a_frag[1][4];
        uint32_t sa0[1], sa1[1];

        sa0[0] = uint32_t(smem.pipe.sfa[cur_s][warp_m_local + group]) & 0xffu;
        sa1[0] = uint32_t(smem.pipe.sfa[cur_s][warp_m_local + 8 + group]) & 0xffu;
        load_a_frags<1>(a_frag, smem.pipe.a[cur_s], warp_m_local, 0, lane);
        mma_step_4n_sm89<1, BN, 0>(
            gate_acc, a_frag, smem.pipe.b_gate[cur_s], sa0, sa1, smem.pipe.sfb_gate[cur_s],
            warp_n_local, thread, lane);
        mma_step_4n_sm89<1, BN, 0>(
            up_acc, a_frag, smem.pipe.b_up[cur_s], sa0, sa1, smem.pipe.sfb_up[cur_s],
            warp_n_local, thread, lane);

        sa0[0] = uint32_t(smem.pipe.sfa[cur_s][warp_m_local + group]) >> 8;
        sa1[0] = uint32_t(smem.pipe.sfa[cur_s][warp_m_local + 8 + group]) >> 8;
        load_a_frags<1>(a_frag, smem.pipe.a[cur_s], warp_m_local, 1, lane);
        mma_step_4n_sm89<1, BN, 1>(
            gate_acc, a_frag, smem.pipe.b_gate[cur_s], sa0, sa1, smem.pipe.sfb_gate[cur_s],
            warp_n_local, thread, lane);
        mma_step_4n_sm89<1, BN, 1>(
            up_acc, a_frag, smem.pipe.b_up[cur_s], sa0, sa1, smem.pipe.sfb_up[cur_s],
            warp_n_local, thread, lane);
    }

    __syncthreads();
    const uint64_t epi_pos_base = uint64_t(s_bounds[0]);
    const uint64_t epi_pos_end = uint64_t(s_bounds[1]);
    const int r0 = warp_m_local + group;
    const int r1 = r0 + 8;
    const float rw0 =
        (epi_pos_base + uint64_t(r0) < epi_pos_end) ? w_perm[epi_pos_base + uint64_t(r0)] : 0.0f;
    const float rw1 =
        (epi_pos_base + uint64_t(r1) < epi_pos_end) ? w_perm[epi_pos_base + uint64_t(r1)] : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = warp_n_local + ni * 8 + 2 * thread;
        const uint32_t p0 =
            uint32_t(__bfloat16_as_ushort(swiglu_clamped_weighted(
                gate_acc[0][ni][0], up_acc[0][ni][0], swiglu_limit, rw0))) |
            (uint32_t(__bfloat16_as_ushort(swiglu_clamped_weighted(
                gate_acc[0][ni][1], up_acc[0][ni][1], swiglu_limit, rw0))) << 16);
        const uint32_t p1 =
            uint32_t(__bfloat16_as_ushort(swiglu_clamped_weighted(
                gate_acc[0][ni][2], up_acc[0][ni][2], swiglu_limit, rw1))) |
            (uint32_t(__bfloat16_as_ushort(swiglu_clamped_weighted(
                gate_acc[0][ni][3], up_acc[0][ni][3], swiglu_limit, rw1))) << 16);
        *reinterpret_cast<uint32_t*>(&smem.epi[r0][c0]) = p0;
        *reinterpret_cast<uint32_t*>(&smem.epi[r1][c0]) = p1;
    }
    __syncthreads();

    constexpr int TILE_GROUPS = BN / 32;
    const uint64_t inter_groups = nu >> 5;
    const uint64_t g0_tile = n0 >> 5;
    const int valid_groups = int(min(uint64_t(TILE_GROUPS), (nu - n0) >> 5));
    const int total_row_groups = BM * valid_groups;
    for (int rg = warp_id; rg < total_row_groups; rg += 8) {
        const int r = rg / valid_groups;
        const int g = rg - r * valid_groups;
        const uint64_t g_pos = epi_pos_base + uint64_t(r);
        if (g_pos >= epi_pos_end) {
            continue;
        }
        const float val = __bfloat162float(__ushort_as_bfloat16(smem.epi[r][g * 32 + lane]));
        unsigned char code, scale_code;
        act_quant32_strict(val, &code, &scale_code);
        h_codes[g_pos * nu + n0 + uint64_t(g * 32 + lane)] = code;
        if (lane == 0) {
            h_scales[g_pos * inter_groups + g0_tile + uint64_t(g)] = scale_code;
        }
    }
}

template <int BM>
__device__ __forceinline__ void run_down_sm89(
        const uint8_t* h_codes,
        const uint8_t* h_scales,
        const unsigned long long* slots,
        const unsigned* slot_valid,
        const int* offsets,
        const int* assign_of_pos,
        const uint32_t* tile_map,
        const int* total_m_tiles,
        __nv_bfloat16* contributions,
        int experts,
        int hidden,
        int inter) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 ||
        experts <= 0 || hidden <= 0 || inter <= 0 || (hidden & 63) != 0 || (inter & 63) != 0 ||
        !aligned16(h_codes) || !aligned16(h_scales) || !aligned16(contributions)) {
        __trap();
        return;
    }
    const int m_tile_idx = int(blockIdx.y);
    if (m_tile_idx >= *total_m_tiles) {
        return;
    }
    const uint32_t packed_tile = tile_map[m_tile_idx];
    const int expert = int(packed_tile >> 16);
    const int local_tile = int(packed_tile & 0xffffu);
    if ((unsigned)expert >= (unsigned)experts || slot_valid[expert] == 0u) {
        __trap();
        return;
    }
    const int seg_start = offsets[expert];
    const int seg_end = offsets[expert + 1];
    const uint64_t pos_base = uint64_t(seg_start) + uint64_t(local_tile) * uint64_t(BM);
    const uint64_t pos_end = uint64_t(seg_end);
    if (pos_base >= pos_end) {
        return;
    }
    const unsigned long long* const slot = slots + size_t(expert) * 6u;
    const uint8_t* const down_codes = reinterpret_cast<const uint8_t*>(slot[4]);
    const uint8_t* const down_scales = reinterpret_cast<const uint8_t*>(slot[5]);
    if (!aligned16(down_codes) || !aligned16(down_scales)) {
        __trap();
        return;
    }

    constexpr int M_ATOMS = BM / 32;
    __shared__ DownSmem<BM> smem;

    const uint64_t n0 = uint64_t(blockIdx.x) * W4A8_DOWN_BN;
    const uint64_t nu = uint64_t(hidden);
    if (n0 >= nu) {
        return;
    }
    const uint64_t ku = uint64_t(inter);
    const int tid = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 2;
    const int wn = warp_id & 3;
    const int group = lane >> 2;
    const int thread = lane & 3;
    const int warp_m_local = wm * (M_ATOMS * 16);
    const int warp_n_local = wn * 32;

    const int num_k = inter / W4A8_BK;
    #pragma unroll
    for (int s = 0; s < DN_STAGES - 1; ++s) {
        if (s < num_k) {
            const uint64_t sk0 = uint64_t(s) * W4A8_BK;
            load_a_and_sfa<BM>(
                smem.pipe.a[s], smem.pipe.sfa[s], h_codes, h_scales, pos_base, pos_end, sk0, ku, tid);
            load_b_and_sfb<W4A8_DOWN_BN>(
                smem.pipe.b[s], smem.pipe.sfb[s], down_codes, down_scales, n0, nu, sk0, ku, tid);
        }
        cp_async_commit();
    }

    float acc[M_ATOMS][4][4] = {};
    for (int t = 0; t < num_k; ++t) {
        cp_async_wait_group<DN_STAGES - 2>();
        __syncthreads();

        const int next_t = t + (DN_STAGES - 1);
        if (next_t < num_k) {
            const int dst_s = next_t % DN_STAGES;
            const uint64_t nk0 = uint64_t(next_t) * W4A8_BK;
            load_a_and_sfa<BM>(
                smem.pipe.a[dst_s], smem.pipe.sfa[dst_s],
                h_codes, h_scales, pos_base, pos_end, nk0, ku, tid);
            load_b_and_sfb<W4A8_DOWN_BN>(
                smem.pipe.b[dst_s], smem.pipe.sfb[dst_s],
                down_codes, down_scales, n0, nu, nk0, ku, tid);
        }
        cp_async_commit();

        const int cur_s = t % DN_STAGES;
        uint32_t a_frag[M_ATOMS][4];
        uint32_t sa0[M_ATOMS], sa1[M_ATOMS];

        #pragma unroll
        for (int mi = 0; mi < M_ATOMS; ++mi) {
            sa0[mi] = uint32_t(smem.pipe.sfa[cur_s][warp_m_local + mi * 16 + group]) & 0xffu;
            sa1[mi] = uint32_t(smem.pipe.sfa[cur_s][warp_m_local + mi * 16 + 8 + group]) & 0xffu;
        }
        load_a_frags<M_ATOMS>(a_frag, smem.pipe.a[cur_s], warp_m_local, 0, lane);
        mma_step_4n_sm89<M_ATOMS, W4A8_DOWN_BN, 0>(
            acc, a_frag, smem.pipe.b[cur_s], sa0, sa1, smem.pipe.sfb[cur_s],
            warp_n_local, thread, lane);

        #pragma unroll
        for (int mi = 0; mi < M_ATOMS; ++mi) {
            sa0[mi] = uint32_t(smem.pipe.sfa[cur_s][warp_m_local + mi * 16 + group]) >> 8;
            sa1[mi] = uint32_t(smem.pipe.sfa[cur_s][warp_m_local + mi * 16 + 8 + group]) >> 8;
        }
        load_a_frags<M_ATOMS>(a_frag, smem.pipe.a[cur_s], warp_m_local, 1, lane);
        mma_step_4n_sm89<M_ATOMS, W4A8_DOWN_BN, 1>(
            acc, a_frag, smem.pipe.b[cur_s], sa0, sa1, smem.pipe.sfb[cur_s],
            warp_n_local, thread, lane);
    }

    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < M_ATOMS; ++mi) {
        const int r0 = warp_m_local + mi * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = warp_n_local + ni * 8 + 2 * thread;
            const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(acc[mi][ni][0]));
            const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(acc[mi][ni][1]));
            const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16_rn(acc[mi][ni][2]));
            const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16_rn(acc[mi][ni][3]));
            if (((b0 & 0x7f80u) == 0x7f80u) || ((b1 & 0x7f80u) == 0x7f80u) ||
                ((b2 & 0x7f80u) == 0x7f80u) || ((b3 & 0x7f80u) == 0x7f80u)) {
                __trap();
            }
            const uint32_t p0 = uint32_t(b0) | (uint32_t(b1) << 16);
            const uint32_t p1 = uint32_t(b2) | (uint32_t(b3) << 16);
            *reinterpret_cast<uint32_t*>(&smem.epi[r0][c0]) = p0;
            *reinterpret_cast<uint32_t*>(&smem.epi[r1][c0]) = p1;
        }
    }
    __syncthreads();

    const bool full_vec = (n0 + W4A8_DOWN_BN <= nu);
    const int c_vec = (tid & 15) * 8;
    const int r_base = tid >> 4;
    if (full_vec) {
        #pragma unroll
        for (int r = r_base; r < BM; r += 16) {
            const uint64_t g_pos = pos_base + uint64_t(r);
            if (g_pos < pos_end) {
                const uint64_t assign = uint64_t(assign_of_pos[g_pos]);
                const uint4 v = *reinterpret_cast<const uint4*>(&smem.epi[r][c_vec]);
                *reinterpret_cast<uint4*>(contributions + assign * nu + n0 + uint64_t(c_vec)) = v;
            }
        }
    } else {
        #pragma unroll
        for (int r = r_base; r < BM; r += 16) {
            const uint64_t g_pos = pos_base + uint64_t(r);
            if (g_pos < pos_end) {
                const uint64_t assign = uint64_t(assign_of_pos[g_pos]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint64_t g_col = n0 + uint64_t(c_vec + j);
                    if (g_col < nu) {
                        contributions[assign * nu + g_col] =
                            __ushort_as_bfloat16(smem.epi[r][c_vec + j]);
                    }
                }
            }
        }
    }
}

#endif  // __CUDA_ARCH__ == 890

}  // namespace

extern "C" __global__ __launch_bounds__(256, 4) void moe_w4a8_sm89_act_quant_rows(
        const __nv_bfloat16* __restrict__ x,
        uint8_t* __restrict__ codes,
        uint8_t* __restrict__ scales,
        int rows,
        int hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if (rows <= 0 || hidden <= 0 || (hidden & 31) != 0 ||
        blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 ||
        !aligned16(x) || !aligned16(codes) || !aligned16(scales)) {
        __trap();
        return;
    }
    const uint64_t groups_per_row = uint64_t(hidden >> 5);
    const uint64_t total_groups = uint64_t(rows) * groups_per_row;
    const uint64_t group = uint64_t(blockIdx.x) * 8ull + uint64_t(threadIdx.x >> 5);
    if (group >= total_groups) {
        return;
    }
    const int lane = int(threadIdx.x & 31u);
    const uint64_t base = group * 32ull;
    const float value = __bfloat162float(x[base + uint64_t(lane)]);
    unsigned char code, scale_code;
    act_quant32_strict(value, &code, &scale_code);
    codes[base + uint64_t(lane)] = code;
    if (lane == 0) {
        scales[group] = scale_code;
    }
#else
    (void)x; (void)codes; (void)scales; (void)rows; (void)hidden;
    __trap();
#endif
}

extern "C" __global__ __launch_bounds__(256, 1) void moe_w4a8_sm89_count_scan_tiles(
        const int* __restrict__ ids,
        const unsigned* __restrict__ slot_valid,
        int* __restrict__ offsets,
        int* __restrict__ pos_of,
        int* __restrict__ assign_of_pos,
        uint32_t* __restrict__ tile_map,
        int* __restrict__ total_m_tiles,
        int rows,
        int top_k,
        int experts,
        int bm,
        int max_m_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        rows <= 0 || top_k <= 0 || experts <= 0 || experts > 1024 ||
        (bm != 32 && bm != 64) || max_m_tiles <= 0) {
        __trap();
        return;
    }
    __shared__ int s_counts[1024];
    __shared__ int s_off[1024];
    __shared__ int s_tiles[1024];
    __shared__ int s_cursor[1024];

    const int tid = int(threadIdx.x);
    for (int e = tid; e < 1024; e += 256) {
        s_counts[e] = 0;
        s_off[e] = 0;
        s_tiles[e] = 0;
    }
    __syncthreads();

    const uint64_t total_assignments_u = uint64_t(rows) * uint64_t(top_k);
    if (total_assignments_u > 0x7fffffffull) {
        __trap();
    }
    const int total_assignments = int(total_assignments_u);
    for (int a = tid; a < total_assignments; a += 256) {
        const int e = ids[a];
        if ((unsigned)e >= (unsigned)experts || slot_valid[e] == 0u) {
            __trap();
        }
        const int row = a / top_k;
        const int choice = a - row * top_k;
        for (int c = 0; c < choice; ++c) {
            if (ids[row * top_k + c] == e) {
                __trap();
            }
        }
        atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    for (int e = tid; e < experts; e += 256) {
        const int cnt = s_counts[e];
        s_off[e] = cnt;
        s_tiles[e] = int((uint64_t(cnt) + uint64_t(bm) - 1ull) / uint64_t(bm));
    }
    __syncthreads();

    for (int d = 1; d < experts; d <<= 1) {
        int vo[4];
        int vt[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = tid + j * 256;
            vo[j] = (e < experts && e >= d) ? s_off[e - d] : 0;
            vt[j] = (e < experts && e >= d) ? s_tiles[e - d] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = tid + j * 256;
            if (e < experts) {
                s_off[e] += vo[j];
                s_tiles[e] += vt[j];
            }
        }
        __syncthreads();
    }

    for (int e = tid; e < experts; e += 256) {
        const int off = (e == 0) ? 0 : s_off[e - 1];
        offsets[e] = off;
        s_cursor[e] = off;
        const int cnt = s_counts[e];
        const int nt = int((uint64_t(cnt) + uint64_t(bm) - 1ull) / uint64_t(bm));
        const int t0 = (e == 0) ? 0 : s_tiles[e - 1];
        for (int lt = 0; lt < nt; ++lt) {
            if (t0 + lt >= max_m_tiles || lt >= 65536) {
                __trap();
            }
            tile_map[t0 + lt] = (uint32_t(e) << 16) | uint32_t(lt);
        }
    }
    if (tid == 0) {
        const int tot_a = s_off[experts - 1];
        const int tot_t = s_tiles[experts - 1];
        if (tot_a != total_assignments || tot_t > max_m_tiles) {
            __trap();
        }
        offsets[experts] = tot_a;
        *total_m_tiles = tot_t;
    }
    __syncthreads();

    for (int a = tid; a < total_assignments; a += 256) {
        const int e = ids[a];
        const int pos = atomicAdd(&s_cursor[e], 1);
        pos_of[a] = pos;
        assign_of_pos[pos] = a;
    }
#else
    (void)ids; (void)slot_valid; (void)offsets; (void)pos_of; (void)assign_of_pos;
    (void)tile_map; (void)total_m_tiles; (void)rows; (void)top_k; (void)experts;
    (void)bm; (void)max_m_tiles;
    __trap();
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void moe_w4a8_sm89_permute_act(
        const uint8_t* __restrict__ x_codes,
        const uint8_t* __restrict__ x_scales,
        const float* __restrict__ route_weights,
        const int* __restrict__ pos_of,
        uint8_t* __restrict__ x_perm_codes,
        uint8_t* __restrict__ x_perm_scales,
        float* __restrict__ w_perm,
        int rows,
        int top_k,
        int hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 ||
        rows <= 0 || top_k <= 0 || hidden <= 0 || (hidden & 63) != 0 ||
        !aligned16(x_codes) || !aligned16(x_scales) ||
        !aligned16(x_perm_codes) || !aligned16(x_perm_scales)) {
        __trap();
        return;
    }
    const uint64_t a = uint64_t(blockIdx.x);
    const uint64_t total_assignments = uint64_t(rows) * uint64_t(top_k);
    if (a >= total_assignments) {
        return;
    }
    const uint64_t tok = a / uint64_t(top_k);
    const uint64_t pos = uint64_t(pos_of[a]);
    if (pos >= total_assignments) {
        __trap();
    }
    const int tid = int(threadIdx.x);
    const uint64_t h_u64 = uint64_t(hidden);
    const uint64_t vec_bytes = h_u64 >> 4;
    const uint4* const src_c = reinterpret_cast<const uint4*>(x_codes + tok * h_u64);
    uint4* const dst_c = reinterpret_cast<uint4*>(x_perm_codes + pos * h_u64);
    for (uint64_t i = uint64_t(tid); i < vec_bytes; i += 256ull) {
        dst_c[i] = src_c[i];
    }
    const uint64_t groups = h_u64 >> 5;
    const uint8_t* const src_s = x_scales + tok * groups;
    uint8_t* const dst_s = x_perm_scales + pos * groups;
    for (uint64_t i = uint64_t(tid); i < groups; i += 256ull) {
        dst_s[i] = src_s[i];
    }
    if (tid == 0) {
        const float rw = route_weights[a];
        if (!isfinite(rw)) {
            __trap();
        }
        w_perm[pos] = rw;
    }
#else
    (void)x_codes; (void)x_scales; (void)route_weights; (void)pos_of;
    (void)x_perm_codes; (void)x_perm_scales; (void)w_perm;
    (void)rows; (void)top_k; (void)hidden;
    __trap();
#endif
}

// Launch: grid (ceil(inter/128), max_m_tiles), block 256.
extern "C" __global__ __launch_bounds__(256, 2) void moe_w4a8_sm89_gate_up_m32(
        const uint8_t* __restrict__ x_codes,
        const uint8_t* __restrict__ x_scales,
        const float* __restrict__ w_perm,
        const unsigned long long* __restrict__ slots,
        const unsigned* __restrict__ slot_valid,
        const int* __restrict__ offsets,
        const uint32_t* __restrict__ tile_map,
        const int* __restrict__ total_m_tiles,
        uint8_t* __restrict__ h_codes,
        uint8_t* __restrict__ h_scales,
        int experts,
        int hidden,
        int inter,
        float swiglu_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    run_gate_up_sm89<32, 128>(
        x_codes, x_scales, w_perm, slots, slot_valid, offsets, tile_map, total_m_tiles,
        h_codes, h_scales, experts, hidden, inter, swiglu_limit);
#else
    (void)x_codes; (void)x_scales; (void)w_perm; (void)slots; (void)slot_valid;
    (void)offsets; (void)tile_map; (void)total_m_tiles; (void)h_codes; (void)h_scales;
    (void)experts; (void)hidden; (void)inter; (void)swiglu_limit;
    __trap();
#endif
}

// Launch: grid (ceil(inter/64), max_m_tiles), block 256.
extern "C" __global__ __launch_bounds__(256, 2) void moe_w4a8_sm89_gate_up_m64(
        const uint8_t* __restrict__ x_codes,
        const uint8_t* __restrict__ x_scales,
        const float* __restrict__ w_perm,
        const unsigned long long* __restrict__ slots,
        const unsigned* __restrict__ slot_valid,
        const int* __restrict__ offsets,
        const uint32_t* __restrict__ tile_map,
        const int* __restrict__ total_m_tiles,
        uint8_t* __restrict__ h_codes,
        uint8_t* __restrict__ h_scales,
        int experts,
        int hidden,
        int inter,
        float swiglu_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    run_gate_up_sm89<64, 64>(
        x_codes, x_scales, w_perm, slots, slot_valid, offsets, tile_map, total_m_tiles,
        h_codes, h_scales, experts, hidden, inter, swiglu_limit);
#else
    (void)x_codes; (void)x_scales; (void)w_perm; (void)slots; (void)slot_valid;
    (void)offsets; (void)tile_map; (void)total_m_tiles; (void)h_codes; (void)h_scales;
    (void)experts; (void)hidden; (void)inter; (void)swiglu_limit;
    __trap();
#endif
}

// Launch: grid (ceil(hidden/128), max_m_tiles), block 256.
extern "C" __global__ __launch_bounds__(256, 2) void moe_w4a8_sm89_down_m32(
        const uint8_t* __restrict__ h_codes,
        const uint8_t* __restrict__ h_scales,
        const unsigned long long* __restrict__ slots,
        const unsigned* __restrict__ slot_valid,
        const int* __restrict__ offsets,
        const int* __restrict__ assign_of_pos,
        const uint32_t* __restrict__ tile_map,
        const int* __restrict__ total_m_tiles,
        __nv_bfloat16* __restrict__ contributions,
        int experts,
        int hidden,
        int inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    run_down_sm89<32>(
        h_codes, h_scales, slots, slot_valid, offsets, assign_of_pos, tile_map, total_m_tiles,
        contributions, experts, hidden, inter);
#else
    (void)h_codes; (void)h_scales; (void)slots; (void)slot_valid; (void)offsets;
    (void)assign_of_pos; (void)tile_map; (void)total_m_tiles; (void)contributions;
    (void)experts; (void)hidden; (void)inter;
    __trap();
#endif
}

// Launch: grid (ceil(hidden/128), max_m_tiles), block 256.
extern "C" __global__ __launch_bounds__(256, 2) void moe_w4a8_sm89_down_m64(
        const uint8_t* __restrict__ h_codes,
        const uint8_t* __restrict__ h_scales,
        const unsigned long long* __restrict__ slots,
        const unsigned* __restrict__ slot_valid,
        const int* __restrict__ offsets,
        const int* __restrict__ assign_of_pos,
        const uint32_t* __restrict__ tile_map,
        const int* __restrict__ total_m_tiles,
        __nv_bfloat16* __restrict__ contributions,
        int experts,
        int hidden,
        int inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    run_down_sm89<64>(
        h_codes, h_scales, slots, slot_valid, offsets, assign_of_pos, tile_map, total_m_tiles,
        contributions, experts, hidden, inter);
#else
    (void)h_codes; (void)h_scales; (void)slots; (void)slot_valid; (void)offsets;
    (void)assign_of_pos; (void)tile_map; (void)total_m_tiles; (void)contributions;
    (void)experts; (void)hidden; (void)inter;
    __trap();
#endif
}
