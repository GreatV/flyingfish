// Hopper sm_90a grouped W4A8 (exact E2M1->E4M3 bridge, WGMMA m64n64k32 FP8, UE8M0 block-32) MoE prefill.
#include "q38_contract.cuh"

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900

constexpr int SM90_BM = 64;
constexpr int SM90_BN = 128;
constexpr int SM90_BK = 64;
constexpr int SM90_STAGES = 2;
constexpr int SM90_EPI_DOWN_STRIDE = SM90_BN + 8;

struct alignas(512) GateUpPipeSm90 {
    uint8_t a[SM90_STAGES][SM90_BM * SM90_BK];
    uint8_t b_gate[SM90_STAGES][SM90_BN * SM90_BK];
    uint8_t b_up[SM90_STAGES][SM90_BN * SM90_BK];
    uint16_t sfa[SM90_STAGES][SM90_BM];
    uint16_t sfb_gate[SM90_STAGES][SM90_BN];
    uint16_t sfb_up[SM90_STAGES][SM90_BN];
};

union alignas(512) GateUpUnionSm90 {
    GateUpPipeSm90 pipe;
    uint16_t epi[SM90_BM][SM90_BN];
};

struct alignas(512) GateUpSmemSm90 {
    GateUpUnionSm90 u;
    unsigned long long slot[4];
    int bounds[2];
};

struct alignas(512) DownPipeSm90 {
    uint8_t a[SM90_STAGES][SM90_BM * SM90_BK];
    uint8_t b[SM90_STAGES][SM90_BN * SM90_BK];
    uint16_t sfa[SM90_STAGES][SM90_BM];
    uint16_t sfb[SM90_STAGES][SM90_BN];
};

union alignas(512) DownSmemSm90 {
    DownPipeSm90 pipe;
    uint16_t epi[SM90_BM][SM90_EPI_DOWN_STRIDE];
};

static_assert((SM90_BM * SM90_BK) % 512 == 0, "64B WGMMA swizzle requires 512B-aligned A stages");
static_assert((SM90_BN * SM90_BK) % 512 == 0, "64B WGMMA swizzle requires 512B-aligned B stages");
static_assert((64 * SM90_BK) % 512 == 0, "64B WGMMA swizzle requires 512B-aligned WG B halves");
static_assert(sizeof(GateUpSmemSm90) <= 49152, "gate_up sm90 fits static 48 KiB SMEM");
static_assert(sizeof(DownSmemSm90) <= 49152, "down sm90 fits static 48 KiB SMEM");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 64B swizzle: phys_c16 = c16 ^ ((row >> 1) & 3), repeat period 512 B (8 rows x 64 B).
__device__ __forceinline__ int swizzle_64b_c16(int row, int c16) {
    return c16 ^ ((row >> 1) & 3);
}

// 64B swizzle WGMMA descriptor: mode=2 (bits 62..63), SBO=512B>>4=32 (bits 32..45), LBO=16B>>4=1 (bits 16..29).
__device__ __forceinline__ uint64_t make_desc_64b(uint32_t smem_addr) {
    const uint64_t start = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    return start | (1ULL << 16) | (32ULL << 32) | (2ULL << 62);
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

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence_operand(float (&d)[32]) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        asm volatile("" : "+f"(d[i]) :: "memory");
    }
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_wait0() {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(
        float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        " %32, %33, %34, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

// Exact bit-for-bit conversion of 4 packed E2M1 nibbles -> 4 FP8 E4M3 bytes via PRMT.
__device__ __forceinline__ uint32_t unpack_4nibbles_to_e4m3(uint32_t p16) {
    const uint32_t mags = __byte_perm(0x3c383000u, 0x4c484440u, p16 & 0x7777u);
    const uint32_t s = p16 & 0x8888u;
    const uint32_t s2 = (s & 0x0088u) | ((s & 0x8800u) << 8);
    const uint32_t signs = ((s2 & 0x00080008u) << 4) | ((s2 & 0x00800080u) << 8);
    return mags | signs;
}

__device__ __forceinline__ void load_a_and_sfa_sm90(
        uint8_t* smem_a,
        uint16_t (&smem_sfa)[SM90_BM],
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
    const int sc16 = swizzle_64b_c16(r, c16);
    uint8_t* const dst_a = smem_a + r * SM90_BK + sc16 * 16;
    const uint64_t g_pos = pos_base + uint64_t(r);
    if (g_pos < pos_end) {
        cp_async_cg_16(smem_u32(dst_a), x_codes + g_pos * k + k0 + uint64_t(c16 * 16));
    } else {
        *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < SM90_BM) {
        const uint64_t g_spos = pos_base + uint64_t(tid);
        uint16_t sv = 0x7f7fu;
        if (g_spos < pos_end) {
            sv = __ldg(reinterpret_cast<const uint16_t*>(x_scales + g_spos * k_groups + k0_groups));
            validate_ue8m0_pair(sv);
        }
        smem_sfa[tid] = sv;
    }
}

__device__ __forceinline__ uint4 fetch_b_packed_and_sfb_sm90(
        uint16_t (&smem_sfb)[SM90_BN],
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
    const uint64_t g_col = n0 + uint64_t(rb);
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (g_col < n) {
        packed = __ldg(reinterpret_cast<const uint4*>(
            w_codes + g_col * k_bytes + k0_bytes + uint64_t(cb16 * 16)));
    }
    if (tid < SM90_BN) {
        const uint64_t g_sc = n0 + uint64_t(tid);
        uint16_t sv = 0x7f7fu;
        if (g_sc < n) {
            sv = __ldg(reinterpret_cast<const uint16_t*>(w_scales + g_sc * k_groups + k0_groups));
            validate_ue8m0_pair(sv);
        }
        smem_sfb[tid] = sv;
    }
    return packed;
}

__device__ __forceinline__ void store_unpacked_b_sm90(
        uint8_t* smem_b, uint4 packed, int tid) {
    const int rb = tid >> 1;
    const int cb16 = tid & 1;
    const uint4 e_lo = make_uint4(
        unpack_4nibbles_to_e4m3(packed.x & 0xffffu),
        unpack_4nibbles_to_e4m3(packed.x >> 16),
        unpack_4nibbles_to_e4m3(packed.y & 0xffffu),
        unpack_4nibbles_to_e4m3(packed.y >> 16));
    const uint4 e_hi = make_uint4(
        unpack_4nibbles_to_e4m3(packed.z & 0xffffu),
        unpack_4nibbles_to_e4m3(packed.z >> 16),
        unpack_4nibbles_to_e4m3(packed.w & 0xffffu),
        unpack_4nibbles_to_e4m3(packed.w >> 16));
    const int sc0 = swizzle_64b_c16(rb, cb16 * 2);
    const int sc1 = swizzle_64b_c16(rb, cb16 * 2 + 1);
    *reinterpret_cast<uint4*>(smem_b + rb * SM90_BK + sc0 * 16) = e_lo;
    *reinterpret_cast<uint4*>(smem_b + rb * SM90_BK + sc1 * 16) = e_hi;
}

template <int KI>
__device__ __forceinline__ void accum_scaled_wgmma_m64n64(
        float (&acc)[32],
        const float (&blk)[32],
        uint32_t sa0_code,
        uint32_t sa1_code,
        const uint16_t (&smem_sfb)[SM90_BN],
        int wg_n0,
        int t2) {
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int c0 = wg_n0 + q * 8 + t2;
        const uint32_t pair = *reinterpret_cast<const uint32_t*>(&smem_sfb[c0]);
        const uint32_t s0_code = (KI == 0) ? (pair & 0xffu) : ((pair >> 8) & 0xffu);
        const uint32_t s1_code = (KI == 0) ? ((pair >> 16) & 0xffu) : (pair >> 24);
        acc[q * 4 + 0] = ue8m0_fma_scaled(blk[q * 4 + 0], sa0_code, s0_code, acc[q * 4 + 0]);
        acc[q * 4 + 1] = ue8m0_fma_scaled(blk[q * 4 + 1], sa0_code, s1_code, acc[q * 4 + 1]);
        acc[q * 4 + 2] = ue8m0_fma_scaled(blk[q * 4 + 2], sa1_code, s0_code, acc[q * 4 + 2]);
        acc[q * 4 + 3] = ue8m0_fma_scaled(blk[q * 4 + 3], sa1_code, s1_code, acc[q * 4 + 3]);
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

#endif  // __CUDA_ARCH__ == 900

}  // namespace

extern "C" __global__ __launch_bounds__(256, 4) void moe_w4a8_sm90_act_quant_rows(
        const __nv_bfloat16* __restrict__ x,
        uint8_t* __restrict__ codes,
        uint8_t* __restrict__ scales,
        int rows,
        int hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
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

extern "C" __global__ __launch_bounds__(256, 1) void moe_w4a8_sm90_count_scan_tiles(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        rows <= 0 || top_k <= 0 || experts <= 0 || experts > 1024 ||
        bm != 64 || max_m_tiles <= 0) {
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

extern "C" __global__ __launch_bounds__(256, 4) void moe_w4a8_sm90_permute_act(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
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

// Launch: grid (ceil(inter/128), max_m_tiles), block 256 (2 warpgroups, WGMMA m64n64k32).
extern "C" __global__ __launch_bounds__(256, 1) void moe_w4a8_sm90_gate_up_m64(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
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
    const uint64_t pos_base_u = uint64_t(seg_start) + uint64_t(local_tile) * uint64_t(SM90_BM);
    if (pos_base_u >= uint64_t(seg_end)) {
        return;
    }
    const int pos_base = int(pos_base_u);

    __shared__ GateUpSmemSm90 smem;
    const unsigned long long* const slot = slots + size_t(expert) * 6u;
    const int tid = int(threadIdx.x);
    if (tid < 4) {
        const unsigned long long ptr = slot[tid];
        if (!aligned16(reinterpret_cast<const void*>(ptr))) {
            __trap();
        }
        smem.slot[tid] = ptr;
    }
    if (tid == 0) {
        smem.bounds[0] = pos_base;
        smem.bounds[1] = seg_end;
    }
    __syncthreads();

    const uint64_t n0 = uint64_t(blockIdx.x) * uint64_t(SM90_BN);
    const uint64_t nu = uint64_t(inter);
    if (n0 >= nu) {
        return;
    }
    const uint64_t ku = uint64_t(hidden);
    const uint64_t pb = uint64_t(smem.bounds[0]);
    const uint64_t pe = uint64_t(smem.bounds[1]);
    const uint8_t* const gate_codes = reinterpret_cast<const uint8_t*>(smem.slot[0]);
    const uint8_t* const gate_scales = reinterpret_cast<const uint8_t*>(smem.slot[1]);
    const uint8_t* const up_codes = reinterpret_cast<const uint8_t*>(smem.slot[2]);
    const uint8_t* const up_scales = reinterpret_cast<const uint8_t*>(smem.slot[3]);

    const int wg = tid >> 7;
    const int tid_wg = tid & 127;
    const int warp = tid_wg >> 5;
    const int lane = tid_wg & 31;
    const int group = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const int r0 = warp * 16 + group;
    const int r1 = r0 + 8;
    const int wg_n0 = wg * 64;
    const int num_k = hidden / SM90_BK;

    // Prologue: load stage 0 (k0 = 0).
    load_a_and_sfa_sm90(smem.u.pipe.a[0], smem.u.pipe.sfa[0], x_codes, x_scales, pb, pe, 0ull, ku, tid);
    cp_async_commit();
    {
        const uint4 pg0 = fetch_b_packed_and_sfb_sm90(
            smem.u.pipe.sfb_gate[0], gate_codes, gate_scales, n0, nu, 0ull, ku, tid);
        const uint4 pu0 = fetch_b_packed_and_sfb_sm90(
            smem.u.pipe.sfb_up[0], up_codes, up_scales, n0, nu, 0ull, ku, tid);
        store_unpacked_b_sm90(smem.u.pipe.b_gate[0], pg0, tid);
        store_unpacked_b_sm90(smem.u.pipe.b_up[0], pu0, tid);
    }
    cp_async_wait_group<0>();
    fence_proxy_async_shared_cta();
    __syncthreads();

    float gate_acc[32];
    float up_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        gate_acc[i] = 0.0f;
        up_acc[i] = 0.0f;
    }

    for (int t = 0; t < num_k; ++t) {
        const int cur = t & 1;
        const int next = cur ^ 1;
        const bool has_next = (t + 1 < num_k);

        uint4 pg_next = make_uint4(0u, 0u, 0u, 0u);
        uint4 pu_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            const uint64_t nk0 = uint64_t(t + 1) * uint64_t(SM90_BK);
            load_a_and_sfa_sm90(
                smem.u.pipe.a[next], smem.u.pipe.sfa[next], x_codes, x_scales, pb, pe, nk0, ku, tid);
            cp_async_commit();
            pg_next = fetch_b_packed_and_sfb_sm90(
                smem.u.pipe.sfb_gate[next], gate_codes, gate_scales, n0, nu, nk0, ku, tid);
            pu_next = fetch_b_packed_and_sfb_sm90(
                smem.u.pipe.sfb_up[next], up_codes, up_scales, n0, nu, nk0, ku, tid);
        }

        const uint64_t da0 = make_desc_64b(smem_u32(smem.u.pipe.a[cur]));
        const uint64_t dbg0 = make_desc_64b(smem_u32(smem.u.pipe.b_gate[cur] + wg * (64 * SM90_BK)));
        const uint64_t dbu0 = make_desc_64b(smem_u32(smem.u.pipe.b_up[cur] + wg * (64 * SM90_BK)));

        const uint16_t sfa_r0 = smem.u.pipe.sfa[cur][r0];
        const uint16_t sfa_r1 = smem.u.pipe.sfa[cur][r1];
        const uint32_t sa0_k0 = uint32_t(sfa_r0) & 0xffu;
        const uint32_t sa1_k0 = uint32_t(sfa_r1) & 0xffu;
        const uint32_t sa0_k1 = uint32_t(sfa_r0) >> 8;
        const uint32_t sa1_k1 = uint32_t(sfa_r1) >> 8;

        float blk[32] = {};
        wgmma_fence_operand(blk);
        wgmma_fence();
        wgmma_m64n64k32_e4m3<0>(blk, da0, dbg0);
        wgmma_commit();
        if (has_next) {
            store_unpacked_b_sm90(smem.u.pipe.b_gate[next], pg_next, tid);
        }
        wgmma_wait0();
        wgmma_fence_operand(blk);
        accum_scaled_wgmma_m64n64<0>(gate_acc, blk, sa0_k0, sa1_k0, smem.u.pipe.sfb_gate[cur], wg_n0, t2);

        wgmma_fence_operand(blk);
        wgmma_fence();
        wgmma_m64n64k32_e4m3<0>(blk, da0, dbu0);
        wgmma_commit();
        if (has_next) {
            store_unpacked_b_sm90(smem.u.pipe.b_up[next], pu_next, tid);
        }
        wgmma_wait0();
        wgmma_fence_operand(blk);
        accum_scaled_wgmma_m64n64<0>(up_acc, blk, sa0_k0, sa1_k0, smem.u.pipe.sfb_up[cur], wg_n0, t2);

        wgmma_fence_operand(blk);
        wgmma_fence();
        wgmma_m64n64k32_e4m3<0>(blk, da0 + 2ULL, dbg0 + 2ULL);
        wgmma_commit();
        wgmma_wait0();
        wgmma_fence_operand(blk);
        accum_scaled_wgmma_m64n64<1>(gate_acc, blk, sa0_k1, sa1_k1, smem.u.pipe.sfb_gate[cur], wg_n0, t2);

        wgmma_fence_operand(blk);
        wgmma_fence();
        wgmma_m64n64k32_e4m3<0>(blk, da0 + 2ULL, dbu0 + 2ULL);
        wgmma_commit();
        wgmma_wait0();
        wgmma_fence_operand(blk);
        accum_scaled_wgmma_m64n64<1>(up_acc, blk, sa0_k1, sa1_k1, smem.u.pipe.sfb_up[cur], wg_n0, t2);

        if (has_next) {
            cp_async_wait_group<0>();
            fence_proxy_async_shared_cta();
            __syncthreads();
        }
    }

    __syncthreads();
    const uint64_t epi_pb = uint64_t(smem.bounds[0]);
    const uint64_t epi_pe = uint64_t(smem.bounds[1]);
    const float rw0 = (epi_pb + uint64_t(r0) < epi_pe) ? w_perm[epi_pb + uint64_t(r0)] : 0.0f;
    const float rw1 = (epi_pb + uint64_t(r1) < epi_pe) ? w_perm[epi_pb + uint64_t(r1)] : 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int c0 = wg_n0 + q * 8 + t2;
        const uint32_t p0 =
            uint32_t(__bfloat16_as_ushort(swiglu_clamped_weighted(
                gate_acc[q * 4 + 0], up_acc[q * 4 + 0], swiglu_limit, rw0))) |
            (uint32_t(__bfloat16_as_ushort(swiglu_clamped_weighted(
                gate_acc[q * 4 + 1], up_acc[q * 4 + 1], swiglu_limit, rw0))) << 16);
        const uint32_t p1 =
            uint32_t(__bfloat16_as_ushort(swiglu_clamped_weighted(
                gate_acc[q * 4 + 2], up_acc[q * 4 + 2], swiglu_limit, rw1))) |
            (uint32_t(__bfloat16_as_ushort(swiglu_clamped_weighted(
                gate_acc[q * 4 + 3], up_acc[q * 4 + 3], swiglu_limit, rw1))) << 16);
        *reinterpret_cast<uint32_t*>(&smem.u.epi[r0][c0]) = p0;
        *reinterpret_cast<uint32_t*>(&smem.u.epi[r1][c0]) = p1;
    }
    __syncthreads();

    constexpr int TILE_GROUPS = SM90_BN / 32;
    const uint64_t inter_groups = nu >> 5;
    const uint64_t g0_tile = n0 >> 5;
    const int valid_groups = int(min(uint64_t(TILE_GROUPS), (nu - n0) >> 5));
    const int total_row_groups = SM90_BM * valid_groups;
    const int warp_id = tid >> 5;
    for (int rg = warp_id; rg < total_row_groups; rg += 8) {
        const int r = rg / valid_groups;
        const int g = rg - r * valid_groups;
        const uint64_t g_pos = epi_pb + uint64_t(r);
        if (g_pos >= epi_pe) {
            continue;
        }
        const float val = __bfloat162float(__ushort_as_bfloat16(smem.u.epi[r][g * 32 + lane]));
        unsigned char code, scale_code;
        act_quant32_strict(val, &code, &scale_code);
        h_codes[g_pos * nu + n0 + uint64_t(g * 32 + lane)] = code;
        if (lane == 0) {
            h_scales[g_pos * inter_groups + g0_tile + uint64_t(g)] = scale_code;
        }
    }
#else
    (void)x_codes; (void)x_scales; (void)w_perm; (void)slots; (void)slot_valid;
    (void)offsets; (void)tile_map; (void)total_m_tiles; (void)h_codes; (void)h_scales;
    (void)experts; (void)hidden; (void)inter; (void)swiglu_limit;
    __trap();
#endif
}

// Launch: grid (ceil(hidden/128), max_m_tiles), block 256 (2 warpgroups, WGMMA m64n64k32).
extern "C" __global__ __launch_bounds__(256, 2) void moe_w4a8_sm90_down_m64(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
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
    const uint64_t pb = uint64_t(seg_start) + uint64_t(local_tile) * uint64_t(SM90_BM);
    const uint64_t pe = uint64_t(seg_end);
    if (pb >= pe) {
        return;
    }
    const unsigned long long* const slot = slots + size_t(expert) * 6u;
    const uint8_t* const down_codes = reinterpret_cast<const uint8_t*>(slot[4]);
    const uint8_t* const down_scales = reinterpret_cast<const uint8_t*>(slot[5]);
    if (!aligned16(down_codes) || !aligned16(down_scales)) {
        __trap();
        return;
    }

    __shared__ DownSmemSm90 smem;
    const uint64_t n0 = uint64_t(blockIdx.x) * uint64_t(SM90_BN);
    const uint64_t nu = uint64_t(hidden);
    if (n0 >= nu) {
        return;
    }
    const uint64_t ku = uint64_t(inter);
    const int tid = int(threadIdx.x);
    const int wg = tid >> 7;
    const int tid_wg = tid & 127;
    const int warp = tid_wg >> 5;
    const int lane = tid_wg & 31;
    const int group = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const int r0 = warp * 16 + group;
    const int r1 = r0 + 8;
    const int wg_n0 = wg * 64;
    const int num_k = inter / SM90_BK;

    load_a_and_sfa_sm90(smem.pipe.a[0], smem.pipe.sfa[0], h_codes, h_scales, pb, pe, 0ull, ku, tid);
    cp_async_commit();
    {
        const uint4 p0 = fetch_b_packed_and_sfb_sm90(
            smem.pipe.sfb[0], down_codes, down_scales, n0, nu, 0ull, ku, tid);
        store_unpacked_b_sm90(smem.pipe.b[0], p0, tid);
    }
    cp_async_wait_group<0>();
    fence_proxy_async_shared_cta();
    __syncthreads();

    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc[i] = 0.0f;
    }

    for (int t = 0; t < num_k; ++t) {
        const int cur = t & 1;
        const int next = cur ^ 1;
        const bool has_next = (t + 1 < num_k);

        uint4 p_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            const uint64_t nk0 = uint64_t(t + 1) * uint64_t(SM90_BK);
            load_a_and_sfa_sm90(
                smem.pipe.a[next], smem.pipe.sfa[next], h_codes, h_scales, pb, pe, nk0, ku, tid);
            cp_async_commit();
            p_next = fetch_b_packed_and_sfb_sm90(
                smem.pipe.sfb[next], down_codes, down_scales, n0, nu, nk0, ku, tid);
        }

        const uint64_t da0 = make_desc_64b(smem_u32(smem.pipe.a[cur]));
        const uint64_t db0 = make_desc_64b(smem_u32(smem.pipe.b[cur] + wg * (64 * SM90_BK)));
        const uint16_t sfa_r0 = smem.pipe.sfa[cur][r0];
        const uint16_t sfa_r1 = smem.pipe.sfa[cur][r1];
        const uint32_t sa0_k0 = uint32_t(sfa_r0) & 0xffu;
        const uint32_t sa1_k0 = uint32_t(sfa_r1) & 0xffu;
        const uint32_t sa0_k1 = uint32_t(sfa_r0) >> 8;
        const uint32_t sa1_k1 = uint32_t(sfa_r1) >> 8;

        float blk[32] = {};
        wgmma_fence_operand(blk);
        wgmma_fence();
        wgmma_m64n64k32_e4m3<0>(blk, da0, db0);
        wgmma_commit();
        if (has_next) {
            store_unpacked_b_sm90(smem.pipe.b[next], p_next, tid);
        }
        wgmma_wait0();
        wgmma_fence_operand(blk);
        accum_scaled_wgmma_m64n64<0>(acc, blk, sa0_k0, sa1_k0, smem.pipe.sfb[cur], wg_n0, t2);

        wgmma_fence_operand(blk);
        wgmma_fence();
        wgmma_m64n64k32_e4m3<0>(blk, da0 + 2ULL, db0 + 2ULL);
        wgmma_commit();
        wgmma_wait0();
        wgmma_fence_operand(blk);
        accum_scaled_wgmma_m64n64<1>(acc, blk, sa0_k1, sa1_k1, smem.pipe.sfb[cur], wg_n0, t2);

        if (has_next) {
            cp_async_wait_group<0>();
            fence_proxy_async_shared_cta();
            __syncthreads();
        }
    }

    __syncthreads();
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int c0 = wg_n0 + q * 8 + t2;
        const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(acc[q * 4 + 0]));
        const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(acc[q * 4 + 1]));
        const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16_rn(acc[q * 4 + 2]));
        const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16_rn(acc[q * 4 + 3]));
        if (((b0 & 0x7f80u) == 0x7f80u) || ((b1 & 0x7f80u) == 0x7f80u) ||
            ((b2 & 0x7f80u) == 0x7f80u) || ((b3 & 0x7f80u) == 0x7f80u)) {
            __trap();
        }
        const uint32_t p0 = uint32_t(b0) | (uint32_t(b1) << 16);
        const uint32_t p1 = uint32_t(b2) | (uint32_t(b3) << 16);
        *reinterpret_cast<uint32_t*>(&smem.epi[r0][c0]) = p0;
        *reinterpret_cast<uint32_t*>(&smem.epi[r1][c0]) = p1;
    }
    __syncthreads();

    const bool full_vec = (n0 + SM90_BN <= nu);
    const int c_vec = (tid & 15) * 8;
    const int r_base = tid >> 4;
    if (full_vec) {
        #pragma unroll
        for (int r = r_base; r < SM90_BM; r += 16) {
            const uint64_t g_pos = pb + uint64_t(r);
            if (g_pos < pe) {
                const uint64_t assign = uint64_t(assign_of_pos[g_pos]);
                const uint4 v = *reinterpret_cast<const uint4*>(&smem.epi[r][c_vec]);
                *reinterpret_cast<uint4*>(contributions + assign * nu + n0 + uint64_t(c_vec)) = v;
            }
        }
    } else {
        #pragma unroll
        for (int r = r_base; r < SM90_BM; r += 16) {
            const uint64_t g_pos = pb + uint64_t(r);
            if (g_pos < pe) {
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
#else
    (void)h_codes; (void)h_scales; (void)slots; (void)slot_valid; (void)offsets;
    (void)assign_of_pos; (void)tile_map; (void)total_m_tiles; (void)contributions;
    (void)experts; (void)hidden; (void)inter;
    __trap();
#endif
}
