// Common norm/gate kernels. BF16-visible operations round explicitly.
#include "../quant/q38_contract.cuh"
#include "../arch/gpu_compat.cuh"
#include "../arch/sm75_f16.cuh"
#include <type_traits>
#if !defined(__HIP__)
#include "../rope/rotary.cuh"
#endif
#include <math.h>
#if !defined(__HIP__)
// Flags: bit 0 differs, bit 1 nonfinite, bit 2 nonzero reference magnitude.
extern "C" __global__ void bf16_repeat_flags(const uint16_t* reference, const uint16_t* trial,
                                             uint64_t count, unsigned* result) {
    unsigned flags = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const unsigned a = reference[i], b = trial[i];
        flags |= unsigned(a != b);
        flags |= unsigned((a & 0x7f80) == 0x7f80 || (b & 0x7f80) == 0x7f80) << 1;
        flags |= unsigned((a & 0x7fff) != 0) << 2;
    }
    for (int offset = 16; offset; offset /= 2)
        flags |= __shfl_down_sync(0xffffffff, flags, offset);
    if ((threadIdx.x & 31) == 0) atomicOr(result, flags);
}

// Per block of 256 threads, partials[5 * block + {0..4}] = {flags (bit 0 bits differ, bit 1 nonfinite), max |r - t|,
// max |r|, sum (r - t)^2, sum r^2}; maxima in F32, sums in F64 without contraction, fixed tree order.
extern "C" __global__ void bf16_agreement_partials(const uint16_t* reference, const uint16_t* trial,
                                                   uint64_t count, double* partials) {
    __shared__ double sums[2][256];
    __shared__ float maxima[2][256];
    __shared__ unsigned flags[256];
    if (blockDim.x != 256) { __trap(); return; }
    unsigned f = 0;
    float largest = 0.0f, peak = 0.0f;
    double residual = 0.0, energy = 0.0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const unsigned a = reference[i], b = trial[i];
        const float x = __uint_as_float(a << 16), y = __uint_as_float(b << 16);
        f |= unsigned(a != b);
        f |= unsigned(!isfinite(x) || !isfinite(y)) << 1;
        const float d = fabsf(__fsub_rn(x, y));
        largest = fmaxf(largest, d);
        peak = fmaxf(peak, fabsf(x));
        const double dd = d, xx = x;
        residual = __dadd_rn(residual, __dmul_rn(dd, dd));
        energy = __dadd_rn(energy, __dmul_rn(xx, xx));
    }
    const unsigned t = threadIdx.x;
    sums[0][t] = residual;
    sums[1][t] = energy;
    maxima[0][t] = largest;
    maxima[1][t] = peak;
    flags[t] = f;
    __syncthreads();
    for (unsigned half = 128; half; half /= 2) {
        if (t < half) {
            sums[0][t] = __dadd_rn(sums[0][t], sums[0][t + half]);
            sums[1][t] = __dadd_rn(sums[1][t], sums[1][t + half]);
            maxima[0][t] = fmaxf(maxima[0][t], maxima[0][t + half]);
            maxima[1][t] = fmaxf(maxima[1][t], maxima[1][t + half]);
            flags[t] |= flags[t + half];
        }
        __syncthreads();
    }
    if (t == 0) {
        double* out = partials + 5 * uint64_t(blockIdx.x);
        out[0] = double(flags[0]);
        out[1] = maxima[0][0];
        out[2] = maxima[1][0];
        out[3] = sums[0][0];
        out[4] = sums[1][0];
    }
}
#endif

template<typename T>
__device__ __forceinline__ void copy_finite(const T* source, T* destination, uint64_t count) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
         i<count; i+=uint64_t(gridDim.x)*blockDim.x) {
        T value=source[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            if (!isfinite(ff_f32_from_f16(value))) { __trap(); return; }
        } else
#endif
        if (!isfinite(float(value))) { __trap(); return; }
        destination[i]=value;
    }
}
extern "C" __global__ void q38_copy_finite_bf16(const __nv_bfloat16* source,
                                               __nv_bfloat16* destination,
                                               uint64_t count) {
    copy_finite(source, destination, count);
}
#if !defined(__HIP__)
extern "C" __global__ void checked_bf16_to_f16_words(
    const uint16_t* src, uint16_t* dst, uint64_t count, unsigned weight, unsigned* fault) {
    if (!src || !dst || !fault || !count || weight > 1u ||
        gridDim.y != 1u || gridDim.z != 1u || blockDim.y != 1u || blockDim.z != 1u) __trap();
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (uint64_t)gridDim.x * blockDim.x) {
        const unsigned word = src[i];
        const unsigned exponent = (word >> 7) & 255u;
        if (exponent >= 143u) {
            atomicOr(fault, 1u);
            dst[i] = 0;
        } else if (weight && exponent <= 102u && (word & 32767u)) {
            dst[i] = 0;
        } else {
            dst[i] = __half_as_ushort(__float2half_rn(__uint_as_float(word << 16)));
        }
    }
}
#endif

extern "C" __global__ void copy_finite_f32(const float* source, float* destination, uint64_t count) {
    copy_finite(source, destination, count);
}
#if defined(__HIP__)
extern "C" __global__ void q38_bias_add(const float* input,__nv_bfloat16* y,const __nv_bfloat16* bias,uint64_t count,uint32_t width) {
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=uint64_t(gridDim.x)*blockDim.x)
        y[i]=__hadd(__float2bfloat16_rn(input[i]),bias[i%width]);
}
#else
extern "C" __global__ void q38_bias_add(__nv_bfloat16* y,const __nv_bfloat16* bias,uint64_t count,uint32_t width) {
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=uint64_t(gridDim.x)*blockDim.x)
        y[i]=__hadd(y[i],bias[i%width]);
}
#endif
template <bool overwrite>
__device__ __forceinline__ void q38_bias_f16_impl(__half* y,const __half* bias,uint64_t count,uint32_t width) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * blockDim.x) {
        if constexpr (overwrite) {
            y[i] = bias[i % width];
        } else {
            const float sum = __fadd_rn(__half2float(y[i]), __half2float(bias[i % width]));
            y[i] = ff_f32_to_half<__half>(sum);
        }
    }
}
extern "C" __global__ void q38_bias_add_f16(__half* y,const __half* bias,uint64_t count,uint32_t width) {
    q38_bias_f16_impl<false>(y,bias,count,width);
}
extern "C" __global__ void q38_bias_fill_f16(__half* y,const __half* bias,uint64_t count,uint32_t width) {
    q38_bias_f16_impl<true>(y,bias,count,width);
}
extern "C" __global__ void q38_advance(Q38SequenceMeta* meta, int32_t* position, int32_t* length) {
    q38_meta_guard(meta);
    if(threadIdx.x==0 && blockIdx.x==0) {
        ++meta->prefix;
        ++meta->key_count;
        if(position) ++*position;
        if(length) ++*length;
    }
}
// Reads the device position; requires p + rows < capacity, leaving the final
// physical slot for the next-row decode metadata.
extern "C" __global__ void q38_batch_meta(const int32_t* position,
                                         Q38SequenceMeta* meta, int32_t rows,
                                         int32_t capacity) {
    if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        blockDim.x != 1 || blockDim.y != 1 || blockDim.z != 1) {
        __trap(); return;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int32_t p = *position;
        if (p < 0 || rows < 1 || rows > 5 || int64_t(p) + rows >= capacity) {
            __trap(); return;
        }
        *meta = {p, rows, p + rows, capacity, 1, {0, 0, 0}};
        q38_meta_guard(meta);
    }
}
extern "C" __global__ void q38_sequence_check(const Q38SequenceMeta* meta,
                                              int32_t prefix, int32_t capacity,
                                              int32_t max_rows, uint32_t* status) {
    if (blockIdx.x == 0 && threadIdx.x == 0 &&
        (meta->prefix != prefix || meta->prefix < 0 || meta->valid_rows < 1 ||
         meta->valid_rows > max_rows || meta->capacity != capacity || meta->causal != 1 ||
         int64_t(meta->prefix) + meta->valid_rows != meta->key_count ||
         meta->key_count > capacity || meta->reserved[0] || meta->reserved[1] || meta->reserved[2]))
        atomicOr(status, 0x80000000u);
}
extern "C" __global__ void q38_stage_inputs(const uint32_t* source, uint32_t* ids,
                                            int32_t* positions, Q38SequenceMeta* meta,
                                            uint32_t rows, int32_t prefix,
                                            int32_t capacity, uint32_t vocab,
                                            uint32_t* status) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row == 0) *meta = {prefix, int32_t(rows), prefix + int32_t(rows), capacity, 1, {0, 0, 0}};
    if (row >= rows) return;
    uint32_t token = source[row];
    if (token >= vocab) { atomicOr(status, 0x40000000u); token = 0; }
    ids[row] = token;
    positions[3 * row] = positions[3 * row + 1] = positions[3 * row + 2] = prefix + int32_t(row) + 1;
}
#if !defined(__HIP__)
extern "C" __global__ void rms_bf16_io_half_gain(
    const __nv_bfloat16* x, const __half* gain, __nv_bfloat16* y,
    const Q38SequenceMeta* meta, unsigned width, float eps, unsigned physical_half, unsigned* fault) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !width || !(eps > 0.0f) ||
        !isfinite(eps) || !x || !gain || !y || !fault || !meta || physical_half > 1u) __trap();
    q38_meta_guard(meta);
    if ((unsigned)meta->valid_rows > gridDim.x) __trap();
    const unsigned row = blockIdx.x;
    if (row >= (unsigned)meta->valid_rows) return;
    const size_t base = (size_t)row * width;
    __shared__ float sums[256];
    float sum = 0.0f;
    bool invalid_input = false;
    for (unsigned col = threadIdx.x; col < width; col += blockDim.x) {
        const float value = __bfloat162float(x[base + col]);
        if (!isfinite(value) || fabsf(value) > 65504.0f) {
            invalid_input = true;
        } else {
            const float a = __half2float(__float2half_rn(value));
            sum = fmaf(a, a, sum);
        }
    }
    sums[threadIdx.x] = sum;
    if (__syncthreads_or(invalid_input)) {
        if (threadIdx.x == 0) atomicOr(fault, 1u);
        for (unsigned col = threadIdx.x; col < width; col += blockDim.x)
            y[base + col] = __ushort_as_bfloat16(0u);
        return;
    }
    for (unsigned stride = 128; stride; stride >>= 1) {
        if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / (float)width + eps);
    for (unsigned col = threadIdx.x; col < width; col += blockDim.x) {
        const float value = __bfloat162float(x[base + col]);
        const float out = __half2float(__float2half_rn(value)) * inv * __half2float(gain[col]);
        const __half rounded = __float2half_rn(out);
        const __nv_bfloat16 encoded = physical_half
            ? __ushort_as_bfloat16(__half_as_ushort(rounded))
            : __float2bfloat16_rn(__half2float(rounded));
        if (!isfinite(out) || fabsf(out) > 65504.0f ||
            (!physical_half && (__bfloat16_as_ushort(encoded) & 0x7f80u) >= (143u << 7))) {
            atomicOr(fault, 2u);
            y[base + col] = __ushort_as_bfloat16(0u);
        } else {
            y[base + col] = encoded;
        }
    }
}
#endif
#include "../gdn/gdn_half.cuh"
#define GDN_GATES(HEADS, NAME) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* a,const __nv_bfloat16* b,const __nv_bfloat16* a_log,const __nv_bfloat16* dt, \
    __nv_bfloat16* beta,float* beta_fp32,float* g,const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity, \
    uint64_t as0,uint64_t bs0,uint64_t betas0,uint64_t beta32s0,uint64_t gs0) { \
    q38_meta_guard(meta); \
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 || \
       !a || !b || !a_log || !dt || !beta || !beta_fp32 || !g || !row_capacity) {__trap();return;} \
    uint64_t count=uint64_t(row_capacity)*HEADS; \
    for(uint64_t i=uint64_t(blockIdx.x)*256+threadIdx.x;i<count;i+=uint64_t(gridDim.x)*256) { \
        uint64_t row=uint64_t(row_base)+i/HEADS; if(row>=uint64_t(meta->valid_rows))continue; \
        uint32_t h=i%HEADS; \
        float t=__fadd_rn(__bfloat162float(a[row*as0+h]),gdn_weight(dt[h])); \
        float soft=t>20.0f?t:log1pf(expf(t)); \
        const __nv_bfloat16 betab=__float2bfloat16_rn(sigmoid(__bfloat162float(b[row*bs0+h]))); \
        beta[row*betas0+h]=betab; \
        beta_fp32[row*beta32s0+h]=__bfloat162float(betab); \
        g[row*gs0+h]=-expf(gdn_weight(a_log[h]))*soft; \
    } \
}
GDN_GATES(48, q38_gdn_gates)
GDN_GATES(32, gdn_gates_h32)
#undef GDN_GATES

extern "C" __global__ void gdn_gates_per_channel(
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
    const float* dt, __nv_bfloat16* beta, float* g,
    const Q38SequenceMeta* meta, uint32_t row_base, uint32_t row_capacity,
    uint64_t as0, uint64_t bs0, uint64_t betas0, uint64_t gs0,
    int use_lower_bound, float lower_bound) {
    q38_meta_guard(meta);
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 64 || gridDim.z != 1 ||
        !a || !b || !a_log || !dt || !beta || !g || !row_capacity) {
        __trap(); return;
    }
    const uint32_t head = blockIdx.y;
    const uint32_t channel = threadIdx.x;
    const uint32_t first = blockIdx.x * 64;
    const uint32_t end = min(first + 64, row_capacity);
    float decay = 0.0f;
    for (uint32_t r = first; r < end; ++r) {
        const uint32_t row = row_base + r;
        const bool live = row < meta->valid_rows;
        const uint64_t index = (uint64_t(row) * 64 + head) * 128 + channel;
        const float t = live
            ? __fadd_rn(__bfloat162float(a[row * as0 + head * 128 + channel]),
                        dt[head * 128 + channel])
            : 0.0f;
        const float rate = a_log[head];
        float value;
        if (use_lower_bound) {
            value = lower_bound * sigmoid(expf(rate) * t);
        } else {
            const float soft = t > 20.0f ? t : log1pf(expf(t));
            value = -expf(rate) * soft;
        }
        decay = live ? decay + value : 0.0f;
        g[row * gs0 + head * 128 + channel] = live ? decay : 0.0f;
        if (channel == 0) {
            beta[row * betas0 + head] = live
                ? __float2bfloat16_rn(sigmoid(__bfloat162float(b[row * bs0 + head])))
                : __float2bfloat16_rn(0.0f);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#define FF_SM75_BF16_ALIAS_OFF
#include "../arch/sm75_f16.cuh"
#undef bround
#endif
__device__ __forceinline__ float block_max(float v,float* scratch) {
    for(int delta=16;delta;delta/=2) v=fmaxf(v,__shfl_down_sync(FF_WARP_MASK,v,delta));
    if(threadIdx.x%32==0) scratch[threadIdx.x/32]=v;
    __syncthreads();
    v=threadIdx.x<8?scratch[threadIdx.x]:-3.402823466e38f;
    if(threadIdx.x<32) {
        for(int delta=16;delta;delta/=2) v=fmaxf(v,__shfl_down_sync(FF_WARP_MASK,v,delta));
        if(threadIdx.x==0) scratch[0]=v;
    }
    __syncthreads(); return scratch[0];
}
__device__ __forceinline__ float block_sum(float v,float* scratch) {
    for(int delta=16;delta;delta/=2) v+=__shfl_down_sync(FF_WARP_MASK,v,delta);
    if(threadIdx.x%32==0) scratch[threadIdx.x/32]=v;
    __syncthreads();
    v=threadIdx.x<8?scratch[threadIdx.x]:0;
    if(threadIdx.x<32) {
        for(int delta=16;delta;delta/=2) v+=__shfl_down_sync(FF_WARP_MASK,v,delta);
        if(threadIdx.x==0) scratch[0]=v;
    }
    __syncthreads(); return scratch[0];
}
template<bool RuntimeHalf = false>
__device__ __forceinline__ float norm_term(float a,int mode) {
    float square=__fmul_rn(a,a);
    if(mode!=2) return square;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    if constexpr (RuntimeHalf) return ff_f32_from_f16(ff_f16_from_f32<__nv_bfloat16>(square));
#endif
    return bround(square);
}
template<bool RuntimeHalf = false>
__device__ __forceinline__ float norm_inv(float sum,uint32_t width,int mode,float eps) {
    if(mode==2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        if constexpr (RuntimeHalf) {
            auto r16 = [](float v) { return ff_f32_from_f16(ff_f16_from_f32<__nv_bfloat16>(v)); };
            return r16(rsqrtf(r16(__fadd_rn(r16(sum),eps))));
        }
#endif
        return bround(rsqrtf(bround(__fadd_rn(bround(sum),eps))));
    }
    float scaled=(width==128u)?__fmul_rn(sum,1.0f/128.0f):(width==256u)?__fmul_rn(sum,1.0f/256.0f):(sum/float(width));
    return rsqrtf(__fadd_rn(scaled,eps));
}
template<int Gate, bool RuntimeHalf = false>
__device__ __forceinline__ __nv_bfloat16 norm_scale(float a,float inv,__nv_bfloat16 wd,__nv_bfloat16 zd,int mode) {
    auto round_mid = [](float v) -> float {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        if constexpr (RuntimeHalf) return ff_half_to_f32<true>(ff_f32_to_half<__nv_bfloat16, true>(v));
#endif
        return bround(v);
    };
    if constexpr (Gate != 0) {
        float result=__fmul_rn(__fmul_rn(a,inv),ff_half_to_f32<RuntimeHalf>(wd));
        const float gate = Gate == 1 ? sigmoid(ff_half_to_f32<RuntimeHalf>(zd)) : silu(ff_half_to_f32<RuntimeHalf>(zd));
        return ff_f32_to_half<__nv_bfloat16, RuntimeHalf>(__fmul_rn(result,gate));
    } else {
        float result=__fmul_rn(a,inv);
        if(mode==1 || mode==4) result=__fmul_rn(result,__fadd_rn(1.0f,ff_half_to_f32<RuntimeHalf>(wd)));
        else if(mode==5) result=__fmul_rn(result,ff_half_to_f32<RuntimeHalf>(wd));
        else if(mode!=2) {
            result=round_mid(__fmul_rn(round_mid(result),ff_half_to_f32<RuntimeHalf>(wd)));
            if(mode==3) result=__fmul_rn(result,silu(ff_half_to_f32<RuntimeHalf>(zd)));
        }
        return ff_f32_to_half<__nv_bfloat16, RuntimeHalf>(result);
    }
}
__device__ __forceinline__ void divmod_heads(uint32_t slice,uint32_t heads,uint32_t& row_off,uint32_t& head) {
    if(heads==1u) { row_off=slice; head=0u; }
    else if(heads==4u) { row_off=slice>>2; head=slice&3u; }
    else if(heads==16u) { row_off=slice>>4; head=slice&15u; }
    else if(heads==24u) { row_off=uint32_t((uint64_t(slice>>3)*0x55555556ull)>>32); head=slice-row_off*24u; }
    else if(heads==48u) { row_off=uint32_t((uint64_t(slice>>4)*0x55555556ull)>>32); head=slice-row_off*48u; }
    else { row_off=slice/heads; head=slice-row_off*heads; }
}
__device__ __forceinline__ uint32_t norm_slices_per_block(
    const __nv_bfloat16* x,const __nv_bfloat16* w,const __nv_bfloat16* z,const __nv_bfloat16* y,
    uint32_t row_capacity,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,
    uint64_t zs0,uint64_t zs1,uint64_t zs2,int mode) {
    if(xs2!=1u || ys2!=1u || ((mode==3||mode==4) && zs2!=1u)) return 1u;
    uintptr_t ptrs=uintptr_t(x)|uintptr_t(y)|uintptr_t(w)|((mode==3||mode==4)?uintptr_t(z):0u);
    uint64_t strides=xs0|xs1|ys0|ys1|((mode==3||mode==4)?(zs0|zs1):0u);
    if(width==128u && ((ptrs&7u)==0u) && ((strides&3u)==0u)) return 8u;
    if(width==256u && ((ptrs&15u)==0u) && ((strides&7u)==0u)) return 8u;
    if(width==5120u && heads==1u && row_capacity>16u && ((ptrs&7u)==0u) && (((xs0|ys0|((mode==3||mode==4)?zs0:0u))&3u)==0u)) return 4u;
    return 1u;
}
template<bool RuntimeHalf = false>
__device__ __forceinline__ float block_inv(float v,float* scratch,uint32_t width,int mode,float eps) {
    for(int delta=16;delta;delta/=2) v=__fadd_rn(v,__shfl_down_sync(FF_WARP_MASK,v,delta));
    if(threadIdx.x%32==0) scratch[threadIdx.x/32]=v;
    __syncthreads();
    v=threadIdx.x<8?scratch[threadIdx.x]:0;
    if(threadIdx.x<32) {
        for(int delta=16;delta;delta/=2) v=__fadd_rn(v,__shfl_down_sync(FF_WARP_MASK,v,delta));
        if(threadIdx.x==0) scratch[0]=norm_inv<RuntimeHalf>(v,width,mode,eps);
    }
    __syncthreads(); return scratch[0];
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
// sm75 runtime half activations use IEEE FP16 words in BF16-typed storage.
#define FF_SM75_BF16_ALIAS
#include "../arch/sm75_f16.cuh"
#define bround(v) ff_f32_from_f16(ff_f16_from_f32<__nv_bfloat16>((v)))
#endif
union Bf16Vec4 {
    uint2 u;
    __nv_bfloat162 h[2];
    __nv_bfloat16 e[4];
};
union Bf16Vec8 {
    uint4 u;
    __nv_bfloat162 h[4];
    __nv_bfloat16 e[8];
};
// mode: 0 Standard, 1 ZeroCentered, 2 BF16 L2 chain, 3 StandardGated, 4 ZeroCentered with in-place x += z.
template <bool Capture, int Gate = 0, bool FourRows = false>
__device__ __forceinline__ void norm_body(
    __nv_bfloat16* x,const __nv_bfloat16* w,const __nv_bfloat16* z,__nv_bfloat16* y,
    const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity,
    uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,
    uint64_t zs0,uint64_t zs1,uint64_t zs2,int mode,float eps,
    __nv_bfloat16* capture,uint64_t capture_pitch,uint64_t capture_column) {
    if constexpr(Capture) {
        if(meta) q38_meta_guard(meta);
        if(mode!=4 || heads!=1u || (width!=2048u && width!=5120u) || !capture) {__trap();return;}
    } else q38_meta_guard(meta,false);
    uint64_t valid_rows;
    if constexpr(Capture) valid_rows=meta?uint64_t(meta->valid_rows):uint64_t(row_base)+row_capacity;
    else valid_rows=uint64_t(meta->valid_rows);
    uint32_t spb=norm_slices_per_block(x,w,z,y,row_capacity,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,zs0,zs1,zs2,mode);
    if constexpr(FourRows) {
        if(spb!=4u || width!=5120u) {__trap();return;}
    }
    uint64_t total_slices=uint64_t(row_capacity)*heads;
    uint64_t expected_blocks=(total_slices+spb-1u)/spb;
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !heads || !width || !row_capacity || uint64_t(gridDim.x)!=expected_blocks ||
       mode<0 || mode>5 || !x || !y || (mode!=2 && !w) || ((mode==3||mode==4) && !z) || !(eps>0)) {__trap();return;}
    if(spb==8u && width==128u) {
        uint32_t warp=threadIdx.x>>5,lane=threadIdx.x&31u;
        uint64_t slice=uint64_t(blockIdx.x)*8u+warp;
        if(slice>=total_slices) return;
        uint32_t row_off,head;
        divmod_heads(uint32_t(slice),heads,row_off,head);
        uint64_t row=uint64_t(row_base)+row_off;
        if(row>=valid_rows) return;
        __nv_bfloat16* xs=x+row*xs0+head*xs1;
        __nv_bfloat16* ys=y+row*ys0+head*ys1;
        const __nv_bfloat16* zs=((mode==3||mode==4))?(z+row*zs0+head*zs1):nullptr;
        Bf16Vec4 vx; vx.u=reinterpret_cast<const uint2*>(xs)[lane];
        if(mode==4) {
            Bf16Vec4 vz; vz.u=reinterpret_cast<const uint2*>(zs)[lane];
            vx.h[0]=__hadd2(vx.h[0],vz.h[0]); vx.h[1]=__hadd2(vx.h[1],vz.h[1]);
            reinterpret_cast<uint2*>(xs)[lane]=vx.u;
        }
        float2 f0=__bfloat1622float2(vx.h[0]),f1=__bfloat1622float2(vx.h[1]);
        float r0=norm_term<true>(f0.x,mode),r1=norm_term<true>(f0.y,mode),r2=norm_term<true>(f1.x,mode),r3=norm_term<true>(f1.y,mode);
        #pragma unroll
        for(int delta=4;delta>=1;delta>>=1) {
            r0=__fadd_rn(r0,__shfl_down_sync(FF_WARP_MASK,r0,delta));
            r1=__fadd_rn(r1,__shfl_down_sync(FF_WARP_MASK,r1,delta));
            r2=__fadd_rn(r2,__shfl_down_sync(FF_WARP_MASK,r2,delta));
            r3=__fadd_rn(r3,__shfl_down_sync(FF_WARP_MASK,r3,delta));
        }
        float ww=__fadd_rn(__fadd_rn(r0,r2),__fadd_rn(r1,r3));
        ww=__fadd_rn(ww,__shfl_down_sync(FF_WARP_MASK,ww,16));
        ww=__fadd_rn(ww,__shfl_down_sync(FF_WARP_MASK,ww,8));
        float inv=(lane==0u)?norm_inv<true>(ww,128u,mode,eps):0.0f;
        inv=__shfl_sync(FF_WARP_MASK,inv,0);
        Bf16Vec4 vw,vz,vy;
        vw.u=(mode!=2)?reinterpret_cast<const uint2*>(w)[lane]:make_uint2(0u,0u);
        vz.u=(mode==3)?reinterpret_cast<const uint2*>(zs)[lane]:make_uint2(0u,0u);
        vy.e[0]=norm_scale<Gate, true>(f0.x,inv,vw.e[0],vz.e[0],mode);
        vy.e[1]=norm_scale<Gate, true>(f0.y,inv,vw.e[1],vz.e[1],mode);
        vy.e[2]=norm_scale<Gate, true>(f1.x,inv,vw.e[2],vz.e[2],mode);
        vy.e[3]=norm_scale<Gate, true>(f1.y,inv,vw.e[3],vz.e[3],mode);
        reinterpret_cast<uint2*>(ys)[lane]=vy.u;
        return;
    }
    if(spb==8u && width==256u) {
        uint32_t warp=threadIdx.x>>5,lane=threadIdx.x&31u;
        uint64_t slice=uint64_t(blockIdx.x)*8u+warp;
        if(slice>=total_slices) return;
        uint32_t row_off,head;
        divmod_heads(uint32_t(slice),heads,row_off,head);
        uint64_t row=uint64_t(row_base)+row_off;
        if(row>=valid_rows) return;
        __nv_bfloat16* xs=x+row*xs0+head*xs1;
        __nv_bfloat16* ys=y+row*ys0+head*ys1;
        const __nv_bfloat16* zs=((mode==3||mode==4))?(z+row*zs0+head*zs1):nullptr;
        Bf16Vec8 vx; vx.u=reinterpret_cast<const uint4*>(xs)[lane];
        if(mode==4) {
            Bf16Vec8 vz; vz.u=reinterpret_cast<const uint4*>(zs)[lane];
            #pragma unroll
            for(int k=0;k<4;++k) vx.h[k]=__hadd2(vx.h[k],vz.h[k]);
            reinterpret_cast<uint4*>(xs)[lane]=vx.u;
        }
        float a[8],r[8];
        #pragma unroll
        for(int k=0;k<4;++k) {
            float2 fk=__bfloat1622float2(vx.h[k]);
            a[2*k]=fk.x; a[2*k+1]=fk.y;
            r[2*k]=norm_term<true>(fk.x,mode); r[2*k+1]=norm_term<true>(fk.y,mode);
        }
        #pragma unroll
        for(int delta=2;delta>=1;delta>>=1) {
            #pragma unroll
            for(int k=0;k<8;++k) r[k]=__fadd_rn(r[k],__shfl_down_sync(FF_WARP_MASK,r[k],delta));
        }
        float s4_0=__fadd_rn(r[0],r[4]),s4_1=__fadd_rn(r[1],r[5]),s4_2=__fadd_rn(r[2],r[6]),s4_3=__fadd_rn(r[3],r[7]);
        float ww=__fadd_rn(__fadd_rn(s4_0,s4_2),__fadd_rn(s4_1,s4_3));
        ww=__fadd_rn(ww,__shfl_down_sync(FF_WARP_MASK,ww,16));
        ww=__fadd_rn(ww,__shfl_down_sync(FF_WARP_MASK,ww,8));
        ww=__fadd_rn(ww,__shfl_down_sync(FF_WARP_MASK,ww,4));
        float inv=(lane==0u)?norm_inv<true>(ww,256u,mode,eps):0.0f;
        inv=__shfl_sync(FF_WARP_MASK,inv,0);
        Bf16Vec8 vw,vz,vy;
        vw.u=(mode!=2)?reinterpret_cast<const uint4*>(w)[lane]:make_uint4(0u,0u,0u,0u);
        vz.u=(mode==3)?reinterpret_cast<const uint4*>(zs)[lane]:make_uint4(0u,0u,0u,0u);
        #pragma unroll
        for(int k=0;k<8;++k) vy.e[k]=norm_scale<Gate, true>(a[k],inv,vw.e[k],vz.e[k],mode);
        reinterpret_cast<uint4*>(ys)[lane]=vy.u;
        return;
    }
    if(FourRows || (spb==4u && width==5120u)) {
        uint64_t block_row_base=uint64_t(row_base)+uint64_t(blockIdx.x)*4u;
        if constexpr(!Capture) { if(block_row_base>=valid_rows) return; }
        uint32_t row_slot=threadIdx.x>>6,tid64=threadIdx.x&63u,hw=tid64>>5,lane=tid64&31u;
        uint32_t slice=blockIdx.x*4u+row_slot;
        uint64_t row=uint64_t(row_base)+slice;
        bool launched=slice<row_capacity;
        bool active=launched && row<valid_rows;
        __nv_bfloat16* xs=active?(x+row*xs0):nullptr;
        __nv_bfloat16* ys=active?(y+row*ys0):nullptr;
        const __nv_bfloat16* zs=(active && (mode==3||mode==4))?(z+row*zs0):nullptr;
        uint2 xv[20];
        float acc[4]={0.0f,0.0f,0.0f,0.0f};
        if constexpr(Capture) {
            if(launched && !active) {
                __nv_bfloat16* padded=x+row*xs0;
                const __nv_bfloat16* addend=z+row*zs0;
                #pragma unroll
                for(int c=0;c<20;++c) {
                    uint32_t d4=uint32_t(c)*64u+tid64;
                    Bf16Vec4 vx,vz;
                    vx.u=reinterpret_cast<const uint2*>(padded)[d4];
                    vz.u=reinterpret_cast<const uint2*>(addend)[d4];
                    vx.h[0]=__hadd2(vx.h[0],vz.h[0]); vx.h[1]=__hadd2(vx.h[1],vz.h[1]);
                    reinterpret_cast<uint2*>(padded)[d4]=vx.u;
                }
            }
        }
        if(active) {
            #pragma unroll
            for(int c=0;c<20;++c) {
                uint32_t d4=uint32_t(c)*64u+tid64;
                Bf16Vec4 vx; vx.u=reinterpret_cast<const uint2*>(xs)[d4];
                if(mode==4) {
                    Bf16Vec4 vz; vz.u=reinterpret_cast<const uint2*>(zs)[d4];
                    vx.h[0]=__hadd2(vx.h[0],vz.h[0]); vx.h[1]=__hadd2(vx.h[1],vz.h[1]);
                    reinterpret_cast<uint2*>(xs)[d4]=vx.u;
                    if constexpr(Capture)
                        reinterpret_cast<uint2*>(capture+row*capture_pitch+capture_column)[d4]=vx.u;
                }
                xv[c]=vx.u;
                float2 f0=__bfloat1622float2(vx.h[0]),f1=__bfloat1622float2(vx.h[1]);
                acc[0]=__fadd_rn(acc[0],norm_term<true>(f0.x,mode));
                acc[1]=__fadd_rn(acc[1],norm_term<true>(f0.y,mode));
                acc[2]=__fadd_rn(acc[2],norm_term<true>(f1.x,mode));
                acc[3]=__fadd_rn(acc[3],norm_term<true>(f1.y,mode));
            }
        }
        #pragma unroll
        for(int delta=4;delta>=1;delta>>=1) {
            acc[0]=__fadd_rn(acc[0],__shfl_down_sync(FF_WARP_MASK,acc[0],delta));
            acc[1]=__fadd_rn(acc[1],__shfl_down_sync(FF_WARP_MASK,acc[1],delta));
            acc[2]=__fadd_rn(acc[2],__shfl_down_sync(FF_WARP_MASK,acc[2],delta));
            acc[3]=__fadd_rn(acc[3],__shfl_down_sync(FF_WARP_MASK,acc[3],delta));
        }
        float ww=__fadd_rn(__fadd_rn(acc[0],acc[2]),__fadd_rn(acc[1],acc[3]));
        __shared__ float smem[4][FourRows ? 8 : 4];
        if constexpr(FourRows) {
            if((tid64&7u)==0u) smem[row_slot][tid64>>3]=ww;
        } else if(hw==1u && (lane&7u)==0u) smem[row_slot][lane>>3]=ww;
        __syncthreads();
        if(hw==0u) {
            if constexpr(FourRows) {
                ww=lane<8u?smem[row_slot][lane]:0.0f;
                #pragma unroll
                for(int d=4;d;d>>=1) ww=__fadd_rn(ww,__shfl_down_sync(FF_WARP_MASK,ww,d));
            } else {
                if((lane&7u)==0u) ww=__fadd_rn(ww,smem[row_slot][lane>>3]);
                ww=__fadd_rn(ww,__shfl_down_sync(FF_WARP_MASK,ww,16));
                ww=__fadd_rn(ww,__shfl_down_sync(FF_WARP_MASK,ww,8));
            }
            if(lane==0u) smem[row_slot][0]=norm_inv<true>(ww,5120u,mode,eps);
        }
        __syncthreads();
        if(active) {
            float inv=smem[row_slot][0];
            #pragma unroll
            for(int c=0;c<20;++c) {
                uint32_t d4=uint32_t(c)*64u+tid64;
                Bf16Vec4 vx,vw,vz,vy;
                vx.u=xv[c];
                vw.u=(mode!=2)?reinterpret_cast<const uint2*>(w)[d4]:make_uint2(0u,0u);
                vz.u=(mode==3)?reinterpret_cast<const uint2*>(zs)[d4]:make_uint2(0u,0u);
                float2 x0=__bfloat1622float2(vx.h[0]),x1=__bfloat1622float2(vx.h[1]);
                vy.e[0]=norm_scale<Gate, true>(x0.x,inv,vw.e[0],vz.e[0],mode);
                vy.e[1]=norm_scale<Gate, true>(x0.y,inv,vw.e[1],vz.e[1],mode);
                vy.e[2]=norm_scale<Gate, true>(x1.x,inv,vw.e[2],vz.e[2],mode);
                vy.e[3]=norm_scale<Gate, true>(x1.y,inv,vw.e[3],vz.e[3],mode);
                reinterpret_cast<uint2*>(ys)[d4]=vy.u;
            }
        }
        return;
    }
    uint32_t row_off,head;
    divmod_heads(blockIdx.x,heads,row_off,head);
    uint64_t row=uint64_t(row_base)+row_off;
    if(row>=valid_rows) {
        if constexpr(Capture) {
            for(uint32_t d=threadIdx.x;d<width;d+=256u)
                x[row*xs0+uint64_t(d)*xs2]=__hadd(x[row*xs0+uint64_t(d)*xs2],z[row*zs0+uint64_t(d)*zs2]);
        }
        return;
    }
    if constexpr(Capture) capture+=row*capture_pitch+capture_column;
    x+=row*xs0+head*xs1; y+=row*ys0+head*ys1;
    if(mode==3||mode==4) z+=row*zs0+head*zs1;
    __shared__ float tmp[8];
    if(width==5120u && xs2==1u && ys2==1u && (mode<3 || zs2==1u)) {
        float xv[20],sum=0.0f;
        #pragma unroll
        for(int c=0;c<20;++c) {
            uint32_t d=uint32_t(c)*256u+threadIdx.x;
            __nv_bfloat16 v=x[d];
            if(mode==4) { v=__hadd(v,z[d]); x[d]=v; if constexpr(Capture) capture[d]=v; }
            float a=__bfloat162float(v);
            xv[c]=a;
            sum=__fadd_rn(sum,norm_term<true>(a,mode));
        }
        float inv=block_inv<true>(sum,tmp,5120u,mode,eps);
        if(mode==1 || mode==4) {
            #pragma unroll
            for(int group=0;group<5;++group) {
                __nv_bfloat16 weights[4];
                #pragma unroll
                for(int j=0;j<4;++j) {
                    uint32_t d=uint32_t(4*group+j)*256u+threadIdx.x;
                    weights[j]=w[d];
                }
                #pragma unroll
                for(int j=0;j<4;++j) {
                    int c=4*group+j;
                    uint32_t d=uint32_t(c)*256u+threadIdx.x;
                    y[d]=norm_scale<Gate, true>(xv[c],inv,weights[j],__float2bfloat16_rn(0.0f),1);
                }
            }
            return;
        }
        #pragma unroll
        for(int c=0;c<20;++c) {
            uint32_t d=uint32_t(c)*256u+threadIdx.x;
            __nv_bfloat16 wd=(mode!=2)?w[d]:__float2bfloat16_rn(0.0f);
            __nv_bfloat16 zd=(mode==3)?z[d]:__float2bfloat16_rn(0.0f);
            y[d]=norm_scale<Gate, true>(xv[c],inv,wd,zd,mode);
        }
        return;
    }
    float sum=0.0f;
    for(uint32_t d=threadIdx.x;d<width;d+=256u) {
        __nv_bfloat16 v=x[uint64_t(d)*xs2];
        if(mode==4) { v=__hadd(v,z[uint64_t(d)*zs2]); x[uint64_t(d)*xs2]=v; if constexpr(Capture) capture[d]=v; }
        float a=__bfloat162float(v);
        sum=__fadd_rn(sum,norm_term<true>(a,mode));
    }
    float inv=block_inv<true>(sum,tmp,width,mode,eps);
    for(uint32_t d=threadIdx.x;d<width;d+=256u) {
        float a=__bfloat162float(x[uint64_t(d)*xs2]);
        __nv_bfloat16 wd=(mode!=2)?w[d]:__float2bfloat16_rn(0.0f);
        __nv_bfloat16 zd=(mode==3)?z[uint64_t(d)*zs2]:__float2bfloat16_rn(0.0f);
        y[uint64_t(d)*ys2]=norm_scale<Gate, true>(a,inv,wd,zd,mode);
    }
}
extern "C" __global__ __launch_bounds__(256, 4) void q38_norm_vec5120(
    __nv_bfloat16* x,const __nv_bfloat16* w,const __nv_bfloat16* z,__nv_bfloat16* y,
    const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity,
    uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,
    uint64_t zs0,uint64_t zs1,uint64_t zs2,int mode,float eps) {
    q38_meta_guard(meta,false);
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.x!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       row_base!=0 || row_capacity!=1 || heads!=1 || width!=5120 || (mode!=1 && mode!=4) ||
       !x || !w || !y || (mode==4 && !z) || !(eps>0.0f) ||
       xs2!=1 || ys2!=1 || (mode==4 && zs2!=1) ||
       !aligned16(x) || !aligned16(w) || !aligned16(y) || (mode==4 && !aligned16(z))) {
        __trap();
        return;
    }
    __shared__ uint4 staged[640];
    __shared__ float scratch[8];
    const uint32_t tid=threadIdx.x;
    #pragma unroll
    for(uint32_t g=0;g<3u;++g) {
        const uint32_t v=tid+g*256u;
        if(v<640u) {
            Bf16Vec8 xv;
            xv.u=reinterpret_cast<const uint4*>(x)[v];
            if(mode==4) {
                Bf16Vec8 zv;
                zv.u=reinterpret_cast<const uint4*>(z)[v];
                #pragma unroll
                for(int k=0;k<8;++k) xv.e[k]=__hadd(xv.e[k],zv.e[k]);
                reinterpret_cast<uint4*>(x)[v]=xv.u;
            }
            staged[v]=xv.u;
        }
    }
    __syncthreads();
    const __nv_bfloat16* sx=reinterpret_cast<const __nv_bfloat16*>(staged);
    float sum=0.0f;
    #pragma unroll
    for(int c=0;c<20;++c) {
        const uint32_t d=uint32_t(c)*256u+tid;
        const float a=__bfloat162float(sx[d]);
        sum=__fadd_rn(sum,norm_term<true>(a,mode));
    }
    const float inv=block_inv<true>(sum,scratch,5120u,mode,eps);
    const __nv_bfloat16 zero=__float2bfloat16_rn(0.0f);
    #pragma unroll
    for(uint32_t g=0;g<3u;++g) {
        const uint32_t v=tid+g*256u;
        if(v<640u) {
            Bf16Vec8 xv;
            xv.u=staged[v];
            Bf16Vec8 wv;
            wv.u=reinterpret_cast<const uint4*>(w)[v];
            Bf16Vec8 yv;
            #pragma unroll
            for(int k=0;k<8;++k)
                yv.e[k]=norm_scale<0,true>(__bfloat162float(xv.e[k]),inv,wv.e[k],zero,1);
            reinterpret_cast<uint4*>(y)[v]=yv.u;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void q38_norm(
    __nv_bfloat16* x,const __nv_bfloat16* w,const __nv_bfloat16* z,__nv_bfloat16* y,
    const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity,
    uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,
    uint64_t zs0,uint64_t zs1,uint64_t zs2,int mode,float eps) {
    norm_body<false>(x,w,z,y,meta,row_base,row_capacity,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,zs0,zs1,zs2,mode,eps,nullptr,0,0);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210 && !defined(__HIP__)
extern "C" __global__ __launch_bounds__(256, 2) void rms_zero5120(
    __nv_bfloat16* x,const __nv_bfloat16* w,const __nv_bfloat16* z,__nv_bfloat16* y,
    const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity,
    uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,
    uint64_t zs0,uint64_t zs1,uint64_t zs2,int mode,float eps) {
    if(mode!=1) {__trap();return;}
    norm_body<false,0,true>(x,w,z,y,meta,row_base,row_capacity,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,zs0,zs1,zs2,1,eps,nullptr,0,0);
}
extern "C" __global__ __launch_bounds__(256, 2) void rms_zero5120_add(
    __nv_bfloat16* x,const __nv_bfloat16* w,const __nv_bfloat16* z,__nv_bfloat16* y,
    const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity,
    uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,
    uint64_t zs0,uint64_t zs1,uint64_t zs2,int mode,float eps) {
    if(mode!=4) {__trap();return;}
    norm_body<false,0,true>(x,w,z,y,meta,row_base,row_capacity,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,zs0,zs1,zs2,4,eps,nullptr,0,0);
}
#endif
extern "C" __global__ __launch_bounds__(256, 4) void q38_norm_sigmoid(
    __nv_bfloat16* x,const __nv_bfloat16* w,const __nv_bfloat16* z,__nv_bfloat16* y,
    const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity,
    uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,
    uint64_t zs0,uint64_t zs1,uint64_t zs2,int mode,float eps) {
    if(mode!=3) { __trap(); return; }
    norm_body<false,true>(x,w,z,y,meta,row_base,row_capacity,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,zs0,zs1,zs2,3,eps,nullptr,0,0);
}
extern "C" __global__ __launch_bounds__(256, 4) void rms_silu_f32(
    __nv_bfloat16* x,const __nv_bfloat16* w,const __nv_bfloat16* z,__nv_bfloat16* y,
    const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity,
    uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,
    uint64_t zs0,uint64_t zs1,uint64_t zs2,int mode,float eps) {
    if(mode!=3) { __trap(); return; }
    norm_body<false,2>(x,w,z,y,meta,row_base,row_capacity,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,zs0,zs1,zs2,3,eps,nullptr,0,0);
}
extern "C" __global__ __launch_bounds__(256, 4) void q38_norm_capture(
    __nv_bfloat16* x,const __nv_bfloat16* w,const __nv_bfloat16* z,__nv_bfloat16* y,
    const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity,
    uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,
    uint64_t zs0,uint64_t zs1,uint64_t zs2,int mode,float eps,
    __nv_bfloat16* capture,uint64_t capture_pitch,uint64_t capture_column) {
    norm_body<true>(x,w,z,y,meta,row_base,row_capacity,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,zs0,zs1,zs2,mode,eps,capture,capture_pitch,capture_column);
}
// mode: 0 SiLU, 1 BF16 sigmoid(gate) followed by BF16 multiply,
// 2 BF16 SiLU(x) followed by BF16 multiply by `gate`,
// 3 FP32 SiLU(x)*gate with one BF16 result round.
extern "C" __global__ void q38_gate(
    const __nv_bfloat16* x,const __nv_bfloat16* gate,__nv_bfloat16* y,
    const Q38SequenceMeta* meta,uint32_t row_base,uint32_t row_capacity,
    uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t gs0,uint64_t gs1,uint64_t gs2,
    uint64_t ys0,uint64_t ys1,uint64_t ys2,int mode) {
    q38_meta_guard(meta);
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || (mode!=2 && mode!=3 && gridDim.y!=1) || gridDim.z!=1 ||
       !heads || !width || !row_capacity || !x || !y || mode<0 || mode>3 || (mode!=0 && !gate)) {__trap();return;}
    if(mode==2 || mode==3) {
        const uint32_t vectors=width/8;
        if(heads!=1 || width%8 || xs0!=width || xs1!=width || xs2!=1 ||
           gs0!=width || gs1!=width || gs2!=1 || ys0!=width || ys1!=width || ys2!=1 ||
           gridDim.y!=row_capacity || uint32_t(gridDim.x)!=vectors/256+(vectors%256!=0) ||
           (reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(gate)|
            reinterpret_cast<uintptr_t>(y))%16) {__trap();return;}
        const uint64_t row=uint64_t(row_base)+blockIdx.y;
        if(row>=uint64_t(meta->valid_rows)) return;
        const uint32_t vector=uint32_t(blockIdx.x)*256+threadIdx.x;
        if(vector>=vectors) return;
        const __nv_bfloat16* xrow=x+row*width;
        const __nv_bfloat16* grow=gate+row*width;
        __nv_bfloat16* yrow=y+row*width;
        const uint4 a=reinterpret_cast<const uint4*>(xrow)[vector];
        const uint4 b=reinterpret_cast<const uint4*>(grow)[vector];
        const __nv_bfloat16* av=reinterpret_cast<const __nv_bfloat16*>(&a);
        const __nv_bfloat16* bv=reinterpret_cast<const __nv_bfloat16*>(&b);
        uint4 result;
        __nv_bfloat16* rv=reinterpret_cast<__nv_bfloat16*>(&result);
        #pragma unroll
        for(int i=0;i<8;++i) {
            const float x=__bfloat162float(av[i]);
            const float gate=__bfloat162float(bv[i]);
            rv[i]=mode==3
                ?__float2bfloat16_rn(silu(x)*gate)
                :__hmul(__float2bfloat16_rn(silu(x)),bv[i]);
        }
        reinterpret_cast<uint4*>(yrow)[vector]=result;
        return;
    }
    uint64_t count=uint64_t(row_capacity)*heads*width;
    for(uint64_t i=uint64_t(blockIdx.x)*256+threadIdx.x;i<count;i+=uint64_t(gridDim.x)*256) {
        uint64_t row=uint64_t(row_base)+i/(uint64_t(heads)*width);
        if(row>=uint64_t(meta->valid_rows)) continue;
        uint32_t h=(i/width)%heads,d=i%width;
        float a=__bfloat162float(x[row*xs0+h*xs1+d*xs2]);
        float out=mode==0?silu(a):__fmul_rn(a,bround(sigmoid(__bfloat162float(gate[row*gs0+h*gs1+d*gs2]))));
        y[row*ys0+h*ys1+d*ys2]=__float2bfloat16_rn(out);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#undef __bfloat162float
#undef __bfloat1622float2
#undef __float2bfloat16
#undef __float2bfloat16_rn
#undef __floats2bfloat162_rn
#undef __hadd
#undef __hadd_rn
#undef __hadd2
#undef __hsub
#undef __hsub_rn
#undef __hmul
#undef __hmul_rn
#undef bround
#endif

// Stateless LayerNorm: every declared row is valid. No text sequence/causal metadata.
// One CTA per [row,head]; FP32 centered variance and affine, BF16 input/output.
extern "C" __global__ void q38_layer_norm(
    const __nv_bfloat16* x,const __nv_bfloat16* weight,const __nv_bfloat16* bias,__nv_bfloat16* y,
    uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,float eps) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !rows || !heads || !width || uint64_t(gridDim.x)!=uint64_t(rows)*heads ||
       !x || !weight || !bias || !y || !(eps>0)) {__trap();return;}
    uint32_t row=blockIdx.x/heads,head=blockIdx.x%heads;
    x+=uint64_t(row)*xs0+uint64_t(head)*xs1;
    y+=uint64_t(row)*ys0+uint64_t(head)*ys1;
    __shared__ float tmp[8];
    float sum=0;
    for(uint32_t d=threadIdx.x;d<width;d+=256) sum=__fadd_rn(sum,__bfloat162float(x[uint64_t(d)*xs2]));
    float mean=block_sum(sum,tmp)/float(width);
    __syncthreads(); // Every thread has read the mean before reduction scratch is reused.
    float variance=0;
    for(uint32_t d=threadIdx.x;d<width;d+=256) {
        float delta=__fsub_rn(__bfloat162float(x[uint64_t(d)*xs2]),mean);
        variance=fadd_mul_rn(variance, delta, delta);
    }
    float inv=__fdiv_rn(1.0f,__fsqrt_rn(__fadd_rn(block_sum(variance,tmp)/float(width),eps)));
    for(uint32_t d=threadIdx.x;d<width;d+=256) {
        float centered=__fsub_rn(__bfloat162float(x[uint64_t(d)*xs2]),mean);
        float normalized=__fmul_rn(centered,inv);
        float affine=fmul_fadd_rn(normalized, __bfloat162float(weight[d]), __bfloat162float(bias[d]));
        y[uint64_t(d)*ys2]=__float2bfloat16_rn(affine);
    }
}
__device__ __forceinline__ float gelu_tanh_rn(float value) {
    float cubic=__fmul_rn(__fmul_rn(value,value),value);
    float inner=__fmul_rn(0.7978845608028653559f,fadd_mul_rn(value, 0.044715f, cubic));
    return __fmul_rn(__fmul_rn(0.5f,value),__fadd_rn(1.0f,tanhf(inner)));
}
namespace {

template <typename T>
__device__ __forceinline__ void q38_gelu_impl(
    const T* x, T* y, uint32_t rows, uint32_t heads, uint32_t width,
    uint64_t xs0, uint64_t xs1, uint64_t xs2, uint64_t ys0, uint64_t ys1, uint64_t ys2, int mode) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !rows || !heads || !width || !x || !y || mode<0 || mode>1) {__trap();return;}
    uint64_t count=uint64_t(rows)*heads*width;
    for(uint64_t i=uint64_t(blockIdx.x)*256+threadIdx.x;i<count;i+=uint64_t(gridDim.x)*256) {
        uint64_t row=i/(uint64_t(heads)*width);uint32_t head=(i/width)%heads,d=i%width;
        float value=ff_half_to_f32(x[row*xs0+head*xs1+uint64_t(d)*xs2]);
        float result=mode==1 ? gelu_tanh_rn(value) : __fmul_rn(__fmul_rn(0.5f,value),
            __fadd_rn(1.0f,erff(__fmul_rn(value,0.7071067811865475244f))));
        y[row*ys0+head*ys1+uint64_t(d)*ys2]=ff_f32_to_half<T>(result);
    }
}

template <typename InT, typename OutT, bool FUSED_AFFINE = false, int EPILOGUE = 0>
__device__ __forceinline__ void q38_layer_norm_f32_impl(
    const InT* x, const float* weight, const float* bias, OutT* y,
    uint32_t rows, uint32_t heads, uint32_t width,
    uint64_t xs0, uint64_t xs1, uint64_t xs2, uint64_t ys0, uint64_t ys1, uint64_t ys2, float eps,
    const __half* modulation = nullptr) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !rows || !heads || !width || uint64_t(gridDim.x)!=uint64_t(rows)*heads ||
       !x || bool(weight)!=bool(bias) || !y || !(eps>0)) {__trap();return;}
    uint32_t row=blockIdx.x/heads,head=blockIdx.x%heads;
    x+=uint64_t(row)*xs0+uint64_t(head)*xs1;
    y+=uint64_t(row)*ys0+uint64_t(head)*ys1;
    __shared__ float tmp[8];
    float sum=0;
    for(uint32_t d=threadIdx.x;d<width;d+=256) sum=__fadd_rn(sum,ff_half_to_f32(x[uint64_t(d)*xs2]));
    float mean=block_sum(sum,tmp)/float(width);
    __syncthreads();
    float variance=0;
    for(uint32_t d=threadIdx.x;d<width;d+=256) {
        float delta=__fsub_rn(ff_half_to_f32(x[uint64_t(d)*xs2]),mean);
        variance=fadd_mul_rn(variance, delta, delta);
    }
    float inv=__fdiv_rn(1.0f,__fsqrt_rn(__fadd_rn(block_sum(variance,tmp)/float(width),eps)));
    for(uint32_t d=threadIdx.x;d<width;d+=256) {
        float centered=__fsub_rn(ff_half_to_f32(x[uint64_t(d)*xs2]),mean);
        float normalized=__fmul_rn(centered,inv);
        float out=normalized;
        if(weight) {
            if constexpr(FUSED_AFFINE) out=__fmaf_rn(normalized,weight[d],bias[d]);
            else out=fmul_fadd_rn(normalized, weight[d], bias[d]);
        }
        if constexpr(EPILOGUE == 1 || EPILOGUE == 2) {
            __half value = ff_f32_to_half<__half>(out);
            if constexpr(EPILOGUE == 2) {
                const __half one_plus = ff_f32_to_half<__half>(__fadd_rn(1.0f, __half2float(modulation[d])));
                const __half scaled = ff_f32_to_half<__half>(__fmul_rn(__half2float(value), __half2float(one_plus)));
                value = ff_f32_to_half<__half>(__fadd_rn(__half2float(scaled), __half2float(modulation[width + d])));
            }
            const float activated = __half2float(value);
            out = __fdiv_rn(activated, __fadd_rn(1.0f, expf(-activated)));
        }
        if constexpr(EPILOGUE == 3) out = __half2float(ff_f32_to_half<__half>(out));
        y[uint64_t(d)*ys2]=ff_f32_to_half<OutT>(out);
    }
}

}  // namespace

// Stateless LayerNorm with F32 io: same math as q38_layer_norm.
extern "C" __global__ void q38_layer_norm_f32(
    const float* x,const float* weight,const float* bias,float* y,
    uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,float eps) {
    q38_layer_norm_f32_impl<float, float>(x,weight,bias,y,rows,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,eps);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
__device__ __forceinline__ void layer_norm_f32_to_f16_bits(
    const float* x, const float* weight, const float* bias, __nv_bfloat16* y,
    uint32_t rows, uint32_t width, float eps) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !rows || !width || uint64_t(gridDim.x)!=uint64_t(rows) ||
       !x || bool(weight)!=bool(bias) || !y || !(eps>0)) {__trap();return;}
    x+=uint64_t(blockIdx.x)*width;
    y+=uint64_t(blockIdx.x)*width;
    __shared__ float tmp[8];
    float sum=0;
    for(uint32_t d=threadIdx.x;d<width;d+=256) sum=__fadd_rn(sum,x[d]);
    float mean=block_sum(sum,tmp)/float(width);
    __syncthreads();
    float variance=0;
    for(uint32_t d=threadIdx.x;d<width;d+=256) {
        float delta=__fsub_rn(x[d],mean);
        variance=fadd_mul_rn(variance, delta, delta);
    }
    float inv=__fdiv_rn(1.0f,__fsqrt_rn(__fadd_rn(block_sum(variance,tmp)/float(width),eps)));
    for(uint32_t d=threadIdx.x;d<width;d+=256) {
        float centered=__fsub_rn(x[d],mean);
        float normalized=__fmul_rn(centered,inv);
        float out=normalized;
        if(weight) out=fmul_fadd_rn(normalized, weight[d], bias[d]);
        y[d]=ff_f16_from_f32<__nv_bfloat16>(out);
    }
}
#endif
extern "C" __global__ void layer_norm_f32_to_bf16(
    const float* x, const float* weight, const float* bias, __nv_bfloat16* y,
    uint32_t rows, uint32_t width, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    layer_norm_f32_to_f16_bits(x, weight, bias, y, rows, width, eps);
#else
    q38_layer_norm_f32_impl<float, __nv_bfloat16>(x, weight, bias, y, rows, 1, width,
        width, 0, 1, width, 0, 1, eps);
#endif
}
extern "C" __global__ void q38_layer_norm_f16(
    const __half* x,const float* weight,const float* bias,__half* y,
    uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,float eps) {
    q38_layer_norm_f32_impl<__half, __half>(x,weight,bias,y,rows,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,eps);
}
extern "C" __global__ void q38_layer_norm_f16_to_f32(
    const __half* x,const float* weight,const float* bias,float* y,
    uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,float eps) {
    q38_layer_norm_f32_impl<__half, float>(x,weight,bias,y,rows,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,eps);
}

extern "C" __global__ __launch_bounds__(256) void layer_norm_f16_round_to_f32(
    const __half* x, float* y, uint32_t rows, uint32_t width, float eps) {
    q38_layer_norm_f32_impl<__half, float, false, 3>(x, nullptr, nullptr, y,
        rows, 1, width, width, 0, 1, width, 0, 1, eps);
}

// mode 0: erf GELU. mode 1: tanh approximation. All declared rows are valid.
extern "C" __global__ void q38_gelu(
    const __nv_bfloat16* x,__nv_bfloat16* y,uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,int mode) {
    q38_gelu_impl(x,y,rows,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,mode);
}
extern "C" __global__ void q38_gelu_f16(
    const __half* x,__half* y,uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,int mode) {
    q38_gelu_impl(x,y,rows,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,mode);
}
extern "C" __global__ void gelu_bias_fill_f16(
    __half* values, __half* output, const __half* bias, uint32_t rows,
    uint32_t width, uint32_t output_width) {
    if (!output || !bias || !output_width) { __trap(); return; }
    q38_gelu_impl(values, values, rows, 1, width, width, 0, 1, width, 0, 1, 1);
    q38_bias_f16_impl<true>(output, bias, uint64_t(rows) * output_width, output_width);
}
extern "C" __global__ void q38_gelu_f32(
    const float* x,float* y,uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,int mode) {
    q38_gelu_impl(x,y,rows,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,mode);
}
// y = bf16(bf16(tanh-GELU(x)) * up). All declared rows are valid.
extern "C" __global__ void gelu_tanh_mul(
    const __nv_bfloat16* x,const __nv_bfloat16* up,__nv_bfloat16* y,
    uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t us0,uint64_t us1,uint64_t us2,
    uint64_t ys0,uint64_t ys1,uint64_t ys2) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !rows || !heads || !width || !x || !up || !y) {__trap();return;}
    if((width & 7u)==0u && xs2==1 && us2==1 && ys2==1 &&
       ((xs0 | xs1 | us0 | us1 | ys0 | ys1) & 7ull)==0ull &&
       ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(up) |
         reinterpret_cast<uintptr_t>(y)) & 15u)==0u) {
        const uint32_t vec_width=width>>3;
        const uint64_t vec_count=uint64_t(rows)*heads*vec_width;
        for(uint64_t v=uint64_t(blockIdx.x)*256+threadIdx.x;v<vec_count;v+=uint64_t(gridDim.x)*256) {
            uint64_t xo,uo,yo;
            if(heads==1 && vec_width==32) {
                const uint64_t row=v>>5;
                const uint32_t d=(uint32_t(v)&31u)<<3;
                xo=row*xs0+d;uo=row*us0+d;yo=row*ys0+d;
            } else {
                const uint64_t hw=uint64_t(heads)*vec_width;
                const uint64_t row=v/hw;
                const uint32_t rem=uint32_t(v%hw);
                const uint32_t head=rem/vec_width,d=(rem%vec_width)<<3;
                xo=row*xs0+head*xs1+d;uo=row*us0+head*us1+d;yo=row*ys0+head*ys1+d;
            }
            const uint4 xv=*reinterpret_cast<const uint4*>(x+xo);
            const uint4 uv=*reinterpret_cast<const uint4*>(up+uo);
            const __nv_bfloat16* xp=reinterpret_cast<const __nv_bfloat16*>(&xv);
            const __nv_bfloat16* up_p=reinterpret_cast<const __nv_bfloat16*>(&uv);
            uint4 yv;
            __nv_bfloat16* yp=reinterpret_cast<__nv_bfloat16*>(&yv);
            #pragma unroll
            for(int j=0;j<8;++j) {
                const float value=__bfloat162float(xp[j]);
                const __nv_bfloat16 gate=__float2bfloat16_rn(gelu_tanh_rn(value));
                yp[j]=__hmul(gate,up_p[j]);
            }
            *reinterpret_cast<uint4*>(y+yo)=yv;
        }
        return;
    }
    uint64_t count=uint64_t(rows)*heads*width;
    for(uint64_t i=uint64_t(blockIdx.x)*256+threadIdx.x;i<count;i+=uint64_t(gridDim.x)*256) {
        uint64_t row=i/(uint64_t(heads)*width);uint32_t head=(i/width)%heads,d=i%width;
        float value=__bfloat162float(x[row*xs0+head*xs1+uint64_t(d)*xs2]);
        __nv_bfloat16 gate=__float2bfloat16_rn(gelu_tanh_rn(value));
        y[row*ys0+head*ys1+uint64_t(d)*ys2]=__hmul(gate,up[row*us0+head*us1+uint64_t(d)*us2]);
    }
}
// x = bf16(x + bf16(scale * bf16(rms(clamp(b))*weight))).
extern "C" __global__ __launch_bounds__(256) void rms_scaled_branch_add(
    __nv_bfloat16* x, const __nv_bfloat16* branch, const __nv_bfloat16* weight,
    uint32_t width, float eps, float limit, float scale) {
    if (blockDim.x != 256 || !x || !branch || !weight || !width || !(eps > 0.0f) ||
        !(limit > 0.0f) || !isfinite(scale)) { __trap(); return; }
    __shared__ float scratch[8];
    const uint64_t base = uint64_t(blockIdx.x) * width;
    const float bound = __bfloat162float(__float2bfloat16_rn(limit));
    float sum = 0.0f;
    for (uint32_t d = threadIdx.x; d < width; d += 256) {
        const float v = fminf(bound, fmaxf(-bound, __bfloat162float(branch[base + d])));
        sum = fadd_mul_rn(sum, v, v);
    }
    const float inv = block_inv(sum, scratch, width, 5, eps);
    const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f), multiplier = __float2bfloat16_rn(scale);
    for (uint32_t d = threadIdx.x; d < width; d += 256) {
        const float v = fminf(bound, fmaxf(-bound, __bfloat162float(branch[base + d])));
        const __nv_bfloat16 normalized = norm_scale<false>(v, inv, weight[d], zero, 5);
        x[base + d] = __hadd_rn(x[base + d], __hmul_rn(normalized, multiplier));
    }
}

template<uint32_t K>
__device__ __forceinline__ void rms_branch_add_fixed(
    __nv_bfloat16* x,const __nv_bfloat16* b,const __nv_bfloat16* wb,const __nv_bfloat16* scalar,
    const __nv_bfloat16* wn,__nv_bfloat16* n,float eps,float* scratch) {
    const uint32_t width=K*256;
    const uint64_t base=uint64_t(blockIdx.x)*width;
    const __nv_bfloat16 zero=__float2bfloat16_rn(0.0f);
    const __nv_bfloat16 sc=scalar ? *scalar : zero;
    float bv[K];
    float sum=0.0f;
    #pragma unroll
    for(uint32_t k=0;k<K;++k) {
        const uint32_t i=threadIdx.x+k*256;
        const float v=__bfloat162float(b[base+i]);
        bv[k]=v;
        sum=fadd_mul_rn(sum, v, v);
    }
    float inv=block_inv(sum,scratch,width,5,eps);
    if(!wn) {
        #pragma unroll
        for(uint32_t k=0;k<K;++k) {
            const uint32_t i=threadIdx.x+k*256;
            __nv_bfloat16 r=__hadd(x[base+i],norm_scale<false>(bv[k],inv,wb[i],zero,5));
            if(scalar) r=__hmul(r,sc);
            x[base+i]=r;
        }
        return;
    }
    float xv[K];
    sum=0.0f;
    #pragma unroll
    for(uint32_t k=0;k<K;++k) {
        const uint32_t i=threadIdx.x+k*256;
        __nv_bfloat16 r=__hadd(x[base+i],norm_scale<false>(bv[k],inv,wb[i],zero,5));
        if(scalar) r=__hmul(r,sc);
        x[base+i]=r;
        const float v=__bfloat162float(r);
        xv[k]=v;
        sum=fadd_mul_rn(sum, v, v);
    }
    __syncthreads();
    inv=block_inv(sum,scratch,width,5,eps);
    #pragma unroll
    for(uint32_t k=0;k<K;++k) {
        const uint32_t i=threadIdx.x+k*256;
        n[base+i]=norm_scale<false>(xv[k],inv,wn[i],zero,5);
    }
}

// x = bf16(bf16(x + bf16(rms(b)*wb)) * scalar) in place, then n = rms(x)*wn; scalar and wn may be null.
// rms(v)*w: F32 v*rsqrt(mean(v^2)+eps)*w with one BF16 rounding. One block of 256 threads per row.
extern "C" __global__ __launch_bounds__(256) void rms_branch_add(
    __nv_bfloat16* x,const __nv_bfloat16* b,const __nv_bfloat16* wb,const __nv_bfloat16* scalar,
    const __nv_bfloat16* wn,__nv_bfloat16* n,uint32_t width,float eps) {
    if(blockDim.x!=256 || !x || !b || !wb || !width || !(eps>0.0f) || (wn && !n)) {__trap();return;}
    __shared__ float scratch[8];
    if(width==768) {rms_branch_add_fixed<3>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    if(width==1536) {rms_branch_add_fixed<6>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    if(width==2560) {rms_branch_add_fixed<10>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    if(width==3840) {rms_branch_add_fixed<15>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    if(width==5376) {rms_branch_add_fixed<21>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    const uint64_t base=uint64_t(blockIdx.x)*width;
    const __nv_bfloat16 zero=__float2bfloat16_rn(0.0f);
    float sum=0.0f;
    for(uint32_t i=threadIdx.x;i<width;i+=256) {
        float v=__bfloat162float(b[base+i]);
        sum=fadd_mul_rn(sum, v, v);
    }
    float inv=block_inv(sum,scratch,width,5,eps);
    for(uint32_t i=threadIdx.x;i<width;i+=256) {
        __nv_bfloat16 r=__hadd(x[base+i],norm_scale<false>(__bfloat162float(b[base+i]),inv,wb[i],zero,5));
        if(scalar) r=__hmul(r,*scalar);
        x[base+i]=r;
    }
    if(!wn) return;
    __syncthreads();
    sum=0.0f;
    for(uint32_t i=threadIdx.x;i<width;i+=256) {
        float v=__bfloat162float(x[base+i]);
        sum=fadd_mul_rn(sum, v, v);
    }
    inv=block_inv(sum,scratch,width,5,eps);
    for(uint32_t i=threadIdx.x;i<width;i+=256)
        n[base+i]=norm_scale<false>(__bfloat162float(x[base+i]),inv,wn[i],zero,5);
}


__device__ __forceinline__ float block_inv_all_warps(float v,float* scratch,uint32_t width,int mode,float eps) {
    for(int delta=16;delta;delta/=2) v=__fadd_rn(v,__shfl_down_sync(FF_WARP_MASK,v,delta));
    if((threadIdx.x&31u)==0) scratch[threadIdx.x>>5]=v;
    __syncthreads();
    const uint32_t lane=threadIdx.x&31u;
    v=(lane<8u)?scratch[lane]:0.0f;
    for(int delta=4;delta;delta/=2) v=__fadd_rn(v,__shfl_down_sync(FF_WARP_MASK,v,delta));
    v=__shfl_sync(FF_WARP_MASK,v,0);
    return norm_inv(v,width,mode,eps);
}

// Rows are contiguous; width is K*256 and all operands are 16-byte aligned.
template<uint32_t K>
__device__ __forceinline__ void rms_branch_add_vec_fixed(
    __nv_bfloat16* x,const __nv_bfloat16* b,const __nv_bfloat16* wb,const __nv_bfloat16* scalar,
    const __nv_bfloat16* wn,__nv_bfloat16* n,float eps,float* scratch) {
    constexpr uint32_t WIDTH=K*256u;
    constexpr uint32_t VEC=WIDTH/8u;
    constexpr uint32_t V=(K+7u)/8u;
    const uint64_t base=uint64_t(blockIdx.x)*WIDTH;
    const uint32_t tid=threadIdx.x;
    const __nv_bfloat16 zero=__float2bfloat16_rn(0.0f);
    const __nv_bfloat16 sc=scalar?*scalar:zero;
    float bv[V*8];
    __nv_bfloat16 rx[V*8];
    float sum=0.0f;
    #pragma unroll
    for(uint32_t g=0;g<V;++g) {
        const uint32_t v=tid+g*256u;
        if(v<VEC) {
            const uint4 u=*reinterpret_cast<const uint4*>(b+base+uint64_t(v)*8u);
            const __nv_bfloat16* bp=reinterpret_cast<const __nv_bfloat16*>(&u);
            #pragma unroll
            for(uint32_t j=0;j<8;++j) {
                const float f=__bfloat162float(bp[j]);
                bv[g*8u+j]=f;
                rx[g*8u+j]=zero;
                sum=fadd_mul_rn(sum,f,f);
            }
        } else {
            #pragma unroll
            for(uint32_t j=0;j<8;++j) { bv[g*8u+j]=0.0f; rx[g*8u+j]=zero; }
        }
    }
    float inv=block_inv_all_warps(sum,scratch,WIDTH,5,eps);
    if(!wn) {
        #pragma unroll
        for(uint32_t g=0;g<V;++g) {
            const uint32_t v=tid+g*256u;
            if(v<VEC) {
                const uint64_t off=base+uint64_t(v)*8u;
                const uint4 xu=*reinterpret_cast<const uint4*>(x+off);
                const uint4 wu=*reinterpret_cast<const uint4*>(wb+uint64_t(v)*8u);
                const __nv_bfloat16* xp=reinterpret_cast<const __nv_bfloat16*>(&xu);
                const __nv_bfloat16* wp=reinterpret_cast<const __nv_bfloat16*>(&wu);
                uint4 ro;
                __nv_bfloat16* rp=reinterpret_cast<__nv_bfloat16*>(&ro);
                #pragma unroll
                for(uint32_t j=0;j<8;++j) {
                    __nv_bfloat16 r=__hadd(xp[j],norm_scale<false>(bv[g*8u+j],inv,wp[j],zero,5));
                    if(scalar) r=__hmul(r,sc);
                    rp[j]=r;
                }
                *reinterpret_cast<uint4*>(x+off)=ro;
            }
        }
        return;
    }
    sum=0.0f;
    #pragma unroll
    for(uint32_t g=0;g<V;++g) {
        const uint32_t v=tid+g*256u;
        if(v<VEC) {
            const uint64_t off=base+uint64_t(v)*8u;
            const uint4 xu=*reinterpret_cast<const uint4*>(x+off);
            const uint4 wu=*reinterpret_cast<const uint4*>(wb+uint64_t(v)*8u);
            const __nv_bfloat16* xp=reinterpret_cast<const __nv_bfloat16*>(&xu);
            const __nv_bfloat16* wp=reinterpret_cast<const __nv_bfloat16*>(&wu);
            uint4 ro;
            __nv_bfloat16* rp=reinterpret_cast<__nv_bfloat16*>(&ro);
            #pragma unroll
            for(uint32_t j=0;j<8;++j) {
                __nv_bfloat16 r=__hadd(xp[j],norm_scale<false>(bv[g*8u+j],inv,wp[j],zero,5));
                if(scalar) r=__hmul(r,sc);
                rp[j]=r;
                rx[g*8u+j]=r;
                const float f=__bfloat162float(r);
                sum=fadd_mul_rn(sum,f,f);
            }
            *reinterpret_cast<uint4*>(x+off)=ro;
        }
    }
    inv=block_inv_all_warps(sum,&scratch[8],WIDTH,5,eps);
    #pragma unroll
    for(uint32_t g=0;g<V;++g) {
        const uint32_t v=tid+g*256u;
        if(v<VEC) {
            const uint64_t off=base+uint64_t(v)*8u;
            const uint4 wu=*reinterpret_cast<const uint4*>(wn+uint64_t(v)*8u);
            const __nv_bfloat16* wp=reinterpret_cast<const __nv_bfloat16*>(&wu);
            uint4 no;
            __nv_bfloat16* np=reinterpret_cast<__nv_bfloat16*>(&no);
            #pragma unroll
            for(uint32_t j=0;j<8;++j)
                np[j]=norm_scale<false>(__bfloat162float(rx[g*8u+j]),inv,wp[j],zero,5);
            *reinterpret_cast<uint4*>(n+off)=no;
        }
    }
}

// x = bf16(bf16(x + bf16(rms(b)*wb)) * scalar) in place, then n = rms(x)*wn; scalar and wn may be null.
// Vector path: width in {768,1536,2560,3840,5376}, 256 threads per row, 16-byte operand alignment.
extern "C" __global__ __launch_bounds__(256) void rms_branch_add_vec(
    __nv_bfloat16* x,const __nv_bfloat16* b,const __nv_bfloat16* wb,const __nv_bfloat16* scalar,
    const __nv_bfloat16* wn,__nv_bfloat16* n,uint32_t width,float eps) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !x || !b || !wb || !width || !(eps>0.0f) || (wn && !n)) {__trap();return;}
    __shared__ float scratch[16];
    if(width==768) {rms_branch_add_vec_fixed<3>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    if(width==1536) {rms_branch_add_vec_fixed<6>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    if(width==2560) {rms_branch_add_vec_fixed<10>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    if(width==3840) {rms_branch_add_vec_fixed<15>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    if(width==5376) {rms_branch_add_vec_fixed<21>(x,b,wb,scalar,wn,n,eps,scratch);return;}
    __trap();
}


__device__ __forceinline__ float block_sum_all_warps(float v,float* scratch) {
    for(int delta=16;delta;delta/=2) v=__fadd_rn(v,__shfl_down_sync(FF_WARP_MASK,v,delta));
    if((threadIdx.x&31u)==0) scratch[threadIdx.x>>5]=v;
    __syncthreads();
    const uint32_t lane=threadIdx.x&31u;
    v=(lane<8u)?scratch[lane]:0.0f;
    for(int delta=4;delta;delta/=2) v=__fadd_rn(v,__shfl_down_sync(FF_WARP_MASK,v,delta));
    return __shfl_sync(FF_WARP_MASK,v,0);
}

// y[row] = bf16(bf16(gelu_tanh(bf16(dot(x, weight[row])))) * gate[row]) for rows assigned by rows_per_block.
// Decode rows=1; hidden is a positive multiple of 8; x, weight and gate are 16-byte aligned.
extern "C" __global__ __launch_bounds__(256) void linear_gelu_mul(
    const __nv_bfloat16* x,const __nv_bfloat16* weight,const __nv_bfloat16* gate,
    __nv_bfloat16* y,uint32_t hidden,uint32_t out_rows,uint32_t rows_per_block) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !x || !weight || !gate || !y || !hidden || (hidden&7u) || !out_rows || !rows_per_block) {__trap();return;}
    extern __shared__ __align__(16) __nv_bfloat16 sx[];
    __shared__ float scratch[2][8];
    const uint32_t vectors=hidden>>3;
    for(uint32_t v=threadIdx.x;v<vectors;v+=256u)
        *reinterpret_cast<uint4*>(sx+uint64_t(v)*8u)=*reinterpret_cast<const uint4*>(x+uint64_t(v)*8u);
    __syncthreads();
    const uint32_t first=blockIdx.x*rows_per_block;
    const uint32_t end=first+rows_per_block;
    const uint32_t last=(end<out_rows)?end:out_rows;
    for(uint32_t row=first;row<last;++row) {
        const __nv_bfloat16* wr=weight+uint64_t(row)*hidden;
        float sum=0.0f;
        for(uint32_t v=threadIdx.x;v<vectors;v+=256u) {
            const uint4 su=*reinterpret_cast<const uint4*>(sx+uint64_t(v)*8u);
            const uint4 wu=*reinterpret_cast<const uint4*>(wr+uint64_t(v)*8u);
            const __nv_bfloat16* sp=reinterpret_cast<const __nv_bfloat16*>(&su);
            const __nv_bfloat16* wp=reinterpret_cast<const __nv_bfloat16*>(&wu);
            #pragma unroll
            for(int j=0;j<8;++j)
                sum=fadd_mul_rn(sum,__bfloat162float(sp[j]),__bfloat162float(wp[j]));
        }
        const float dot=block_sum_all_warps(sum,scratch[row&1u]);
        if(threadIdx.x==0) {
            const __nv_bfloat16 g=__float2bfloat16_rn(dot);
            const __nv_bfloat16 act=__float2bfloat16_rn(gelu_tanh_rn(__bfloat162float(g)));
            y[row]=__hmul(act,gate[row]);
        }
    }
}

// Weight-norm fold at setup: v viewed [channels, rest]; out = g[c] * v[c] /
// ||v[c]||, computed once in memory.
extern "C" __global__ void weight_norm_fold_f32(const float* __restrict__ g,
    const float* __restrict__ v, float* __restrict__ out,
    long long channels, long long rest) {
    const long long c = (long long)blockIdx.x;
    if (c >= channels) return;
    float sum = 0.0f;
    for (long long r = threadIdx.x; r < rest; r += blockDim.x) {
        const float e = v[c * rest + r];
        sum = fadd_mul_rn(sum, e, e);
    }
    __shared__ float scratch[8];
    for (int delta = 16; delta; delta /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(FF_WARP_MASK, sum, delta));
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = threadIdx.x < 8 ? scratch[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) {
        for (int delta = 16; delta; delta /= 2)
            sum = __fadd_rn(sum, __shfl_down_sync(FF_WARP_MASK, sum, delta));
        if (threadIdx.x == 0) scratch[0] = sum;
    }
    __syncthreads();
    const float norm = sqrtf(scratch[0] + 1e-12f);
    for (long long r = threadIdx.x; r < rest; r += blockDim.x)
        out[c * rest + r] = __fmul_rn(__fdiv_rn(g[c], norm), v[c * rest + r]);
}

// Zero-pad n rows on both sides: out has rows + 2n rows, out[n..n+rows) = x.
extern "C" __global__ void pad_rows_n_f32(const float* __restrict__ x,
    float* __restrict__ out, long long rows, long long pad, long long width) {
    const long long total = (rows + 2 * pad) * width;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long row = i / width;
    out[i] = (row < pad || row >= pad + rows) ? 0.0f : x[i - pad * width];
}

// Transpose [C, L] -> [L, C], elementwise.
extern "C" __global__ void transpose_f32(const float* __restrict__ in,
    float* __restrict__ out, long long channels, long long length) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels * length) return;
    const long long c = i / length;
    const long long t = i - c * length;
    out[t * channels + c] = in[i];
}

// Conv1d im2col over a zero-padded buffer: A[t, c*K + k] = padded[t + k*d, c],
// with A row-major [rows, width*K] and padded [rows + 2*pad, width].
// The 16 x 16 tile uses one 32-bit shared bank word per stored 16-bit value.
extern "C" __global__ void transpose_bf16_tile16(const uint16_t* __restrict__ in,
    uint16_t* __restrict__ out, long long channels, long long length) {
    if (channels != 64 || length <= 0 || uint64_t(length) > INT64_MAX / 64 || blockDim.x != 256) {
        __trap();
        return;
    }
    __shared__ uint32_t tile[16][16];
    const int row = threadIdx.x / 16;
    const int col = threadIdx.x % 16;
    const uint64_t tiles = 4 * ((uint64_t(length) - 1) / 16 + 1);
    for (uint64_t id = blockIdx.x; id < tiles; id += gridDim.x) {
        const uint64_t time = (id / 4) * 16;
        const int channel = int(id % 4) * 16;
        if (time + col < uint64_t(length))
            tile[row][col ^ row] = in[(channel + row) * uint64_t(length) + time + col];
        __syncthreads();
        if (time + row < uint64_t(length))
            out[(time + row) * 64 + channel + col] = uint16_t(tile[col][row ^ col]);
        if (id + gridDim.x < tiles) __syncthreads();
    }
}

extern "C" __global__ void conv_im2col_f32(const float* __restrict__ padded,
    float* __restrict__ a, long long rows, int width, int kernel, int dilation) {
    if (!padded || !a || !rows || !width || !kernel || !dilation) { __trap(); return; }
    const long long cols = (long long)width * kernel;
    const long long total = rows * cols;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long t = i / cols;
        const int col = (int)(i - t * cols);
        const int c = col / kernel;
        const int k = col - c * kernel;
        a[i] = padded[(t + (long long)k * dilation) * width + c];
    }
}

// Transposed conv1d on the published [in, out * kernel] weight with bias: out row t of rows * stride sums, over taps
// k ascending with (t + pad - k) divisible by stride, x row j = (t + pad - k) / stride in [0, rows). x [rows, in],
// out [rows * stride, out]. trim 0 requires kernel - 2 * pad == stride. trim 1 requires pad 0 and kernel == 2 * stride.
extern "C" __global__ void conv_transpose_rows_f32(const float* __restrict__ x,
    const float* __restrict__ w, const float* __restrict__ bias, float* __restrict__ out,
    int rows, int in_dim, int out_dim, int kernel, int stride, int pad, int trim) {
#if defined(__HIP__)
#pragma clang fp contract(off)
#endif
    const bool tap = trim == 0 ? kernel - 2 * pad == stride : pad == 0 && kernel == 2 * stride;
    if (!x || !w || !bias || !out || rows <= 0 || in_dim <= 0 || out_dim <= 0 || kernel <= 0 ||
        stride <= 0 || pad < 0 || trim < 0 || trim > 1 || !tap || blockDim.x != 256 ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) { __trap(); return; }
    const long long out_rows = (long long)rows * stride;
    for (long long t = (long long)blockIdx.x; t < out_rows; t += gridDim.x) {
        for (int o = threadIdx.x; o < out_dim; o += blockDim.x) {
            float acc = 0.0f;
            for (int k = (int)((t + pad) % stride); k < kernel; k += stride) {
                const long long j = (t + pad - k) / stride;
                if (j < 0 || j >= rows) continue;
                const float* xr = x + j * in_dim;
                const float* wr = w + (long long)o * kernel + k;
                for (int c = 0; c < in_dim; c++) {
#if defined(__HIP__)
                    acc = acc + xr[c] * wr[(long long)c * out_dim * kernel];
#else
                    acc = fadd_mul_rn(acc, xr[c], wr[(long long)c * out_dim * kernel]);
#endif
                }
            }
            out[t * out_dim + o] = __fadd_rn(acc, bias[o]);
        }
    }
}

// SnakeBeta on time-major rows [T, C]: y = x + rcp(exp(beta[c]) + 1e-9) * sin(exp(alpha[c]) * x)^2.
extern "C" __global__ void snake_beta_rows_f32(const float* __restrict__ x,
    const float* __restrict__ alpha, const float* __restrict__ beta, float* __restrict__ y,
    long long count, int channels) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = (int)(i % channels);
    const float v = x[i];
    const float s = sinf(__fmul_rn(expf(alpha[c]), v));
    y[i] = fadd_mul_rn(v, __frcp_rn(__fadd_rn(expf(beta[c]), 1e-9f)), __fmul_rn(s, s));
}

extern "C" __global__ void prepare_snake_beta_f32(
    float* __restrict__ alpha, float* __restrict__ beta, unsigned channels) {
    if (!alpha || !beta || !channels || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1) { __trap(); return; }
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) {
        alpha[c] = expf(alpha[c]);
        beta[c] = __frcp_rn(__fadd_rn(expf(beta[c]), 1e-9f));
    }
}

// One warp covers 32 adjacent channels of one time row.
template<bool Biased>
__device__ __forceinline__ void apply_snake_beta_rows_f32(const float* __restrict__ x,
    const float* __restrict__ frequency, const float* __restrict__ inv_beta,
    float* __restrict__ y, unsigned rows, unsigned channels, const float* bias) {
    if (!x || !frequency || !inv_beta || !y || !rows || !channels || (Biased && !bias) ||
        blockDim.x != 32 || blockDim.y != 8 || blockDim.z != 1 || gridDim.z != 1) { __trap(); return; }
    const unsigned row = blockIdx.x * 8 + threadIdx.y;
    const unsigned c = blockIdx.y * 32 + threadIdx.x;
    if (row >= rows || c >= channels) return;
    const size_t i = size_t(row) * channels + c;
    const float v = Biased ? __fadd_rn(x[i], bias[c]) : x[i];
    const float s = sinf(__fmul_rn(frequency[c], v));
    y[i] = fadd_mul_rn(v, inv_beta[c], __fmul_rn(s, s));
}

extern "C" __global__ void snake_beta_prepared_rows_f32(const float* __restrict__ x,
    const float* __restrict__ frequency, const float* __restrict__ inv_beta,
    float* __restrict__ y, unsigned rows, unsigned channels) {
    apply_snake_beta_rows_f32<false>(x, frequency, inv_beta, y, rows, channels, nullptr);
}

extern "C" __global__ void bias_snake_beta_prepared_rows_f32(const float* __restrict__ x,
    const float* __restrict__ frequency, const float* __restrict__ inv_beta,
    float* __restrict__ y, unsigned rows, unsigned channels, const float* __restrict__ bias) {
    apply_snake_beta_rows_f32<true>(x, frequency, inv_beta, y, rows, channels, bias);
}

// Depthwise FIR upsampler on rows [T, C] with one shared filter [kernel]: x replicate-padded by pad rows on both
// sides, transposed-convolved at stride (taps ascending), times scale, rows [crop, crop + T * stride) -> y.
extern "C" __global__ void fir_upsample_rows_f32(const float* __restrict__ x,
    const float* __restrict__ filter, float* __restrict__ y, int rows, int channels, int kernel,
    int stride, int pad, int crop, float scale) {
    const long long count = (long long)rows * stride * channels;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = (int)(i % channels);
    const long long u = i / channels + crop;
    const long long padded = (long long)rows + 2 * pad;
    float acc = 0.0f;
    for (int k = (int)(u % stride); k < kernel; k += stride) {
        const long long j = (u - k) / stride;
        if (j < 0 || j >= padded) continue;
        const long long src = min(max(j - pad, 0LL), (long long)rows - 1);
        acc = fadd_mul_rn(acc, x[src * channels + c], filter[k]);
    }
    y[i] = __fmul_rn(scale, acc);
}

// Depthwise FIR lowpass downsampler on rows [T, C] with one shared filter [kernel]: x replicate-padded by left /
// right rows, convolved at stride (taps ascending); out_rows = (T + left + right - kernel) / stride + 1.
extern "C" __global__ void fir_downsample_rows_f32(const float* __restrict__ x,
    const float* __restrict__ filter, float* __restrict__ y, int rows, int channels, int kernel,
    int stride, int left, int out_rows) {
    const long long count = (long long)out_rows * channels;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = (int)(i % channels);
    const long long t = i / channels;
    float acc = 0.0f;
    for (int k = 0; k < kernel; k++) {
        const long long src = min(max(t * stride + k - left, 0LL), (long long)rows - 1);
        acc = fadd_mul_rn(acc, x[src * channels + c], filter[k]);
    }
    y[i] = acc;
}

// y = (y + x) * scale, elementwise F32.
extern "C" __global__ void add_scale_f32(float* __restrict__ y, const float* __restrict__ x,
    long long count, float scale) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    y[i] = __fmul_rn(__fadd_rn(y[i], x[i]), scale);
}

// x = min(max(x, lo), hi), elementwise F32.
extern "C" __global__ void clamp_f32(float* __restrict__ x, long long count, float lo, float hi) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    x[i] = fminf(fmaxf(x[i], lo), hi);
}

// Fourier time features: angle = (2*pi*t) * w[i]; out = [cos(angle) ..., sin(angle) ...].
extern "C" __global__ void fourier_time_f32(float t,
    const float* __restrict__ weight, float* __restrict__ out, uint32_t n) {
    if(!weight || !out || !n) {__trap();return;}
    t = 6.283185307179586f * t;
    for(uint32_t i=blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float angle = __fmul_rn(t, weight[i]);
        out[i] = cosf(angle);
        out[n + i] = sinf(angle);
    }
}

// In-place F32 row softmax with max subtraction; one CTA per row.
extern "C" __global__ void softmax_rows_f32(float* __restrict__ scores,
    uint32_t rows, uint32_t width, uint64_t stride) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       uint64_t(gridDim.x)!=rows || !rows || !width || !scores) {__trap();return;}
    float* row = scores + uint64_t(blockIdx.x) * stride;
    __shared__ float tmp[8];
    float m = -3.402823466e38f;
    for(uint32_t k=threadIdx.x;k<width;k+=256) m=fmaxf(m,row[k]);
    m = block_max(m, tmp);
    __syncthreads();
    float sum=0;
    for(uint32_t k=threadIdx.x;k<width;k+=256) {
        float e=__expf(row[k]-m);
        row[k]=e;
        sum=__fadd_rn(sum,e);
    }
    float total=block_sum(sum,tmp);
    float inv=__fdiv_rn(1.0f,total);
    for(uint32_t k=threadIdx.x;k<width;k+=256) row[k]=__fmul_rn(row[k],inv);
}

// Flow input concat in F32: out[t, 0:in] = x[c, t] (channel-major latent),
// out[t, in:2*in] = 0, out[t, 2*in:2*in+cond] = cond[t, c].
template<bool RowMajor = false>
__device__ __forceinline__ void concat_channels(const float* __restrict__ x,
    const float* __restrict__ cond, float* __restrict__ out,
    long long length, int channels, int cond_dim) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int width = RowMajor ? channels + cond_dim : 2 * channels + cond_dim;
    const long long total = length * width;
    if (i >= total) return;
    const long long t = i / width;
    const int c = (int)(i - t * width);
    float v = 0.0f;
    if constexpr (RowMajor) {
        v = c < channels ? x[t * channels + c] : cond[t * cond_dim + c - channels];
    } else {
        if (c < channels) v = x[(long long)c * length + t];
        else if (c >= 2 * channels) v = cond[t * cond_dim + (c - 2 * channels)];
    }
    out[i] = v;
}
extern "C" __global__ void concat_channels_f32(const float* __restrict__ x,
    const float* __restrict__ cond, float* __restrict__ out,
    long long length, int channels, int cond_dim) {
    concat_channels(x, cond, out, length, channels, cond_dim);
}
extern "C" __global__ void concat_rows_f32(const float* __restrict__ x,
    const float* __restrict__ cond, float* __restrict__ out,
    long long length, int channels, int cond_dim) {
    concat_channels<true>(x, cond, out, length, channels, cond_dim);
}

// Flow tail: velocity[c, t] = post[t, c] + proj[t, c]; post and proj are
// row-major [length, channels], velocity channel-major [channels, length].
// The definition's residual at the postprocess conv is the transposed
// proj_out output, not the transformer input.
extern "C" __global__ void transpose_residual_f32(const float* __restrict__ post,
    const float* __restrict__ proj, float* __restrict__ velocity,
    long long length, int channels) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)channels * length) return;
    const long long c = i / length;
    const long long t = i - c * length;
    const long long rm = t * channels + c;
    velocity[i] = post[rm] + proj[rm];
}

// NHWC GroupNorm over [batch, spatial, channels] with `groups` channel groups.
// One CTA of 256 threads per (batch, group); F32 reduction and affine `x * a + b`
// where `a = rstd * weight[c]` and `b = bias[c] - a * mean`.
extern "C" __global__ __launch_bounds__(256) void group_norm_nhwc_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
    __nv_bfloat16* y, uint32_t batch, uint32_t spatial, uint32_t channels,
    uint32_t groups, float eps) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !x || !weight || !bias || !y ||
        !batch || !spatial || !channels || !groups || channels % groups ||
        uint64_t(gridDim.x) != uint64_t(batch) * groups || !(eps > 0.0f)) {
        __trap(); return;
    }
    const uint32_t b_idx = blockIdx.x / groups;
    const uint32_t g_idx = blockIdx.x % groups;
    const uint32_t c_per_group = channels / groups;
    const uint32_t c_base = g_idx * c_per_group;
    const uint64_t group_elems = uint64_t(spatial) * c_per_group;
    const uint64_t batch_base = uint64_t(b_idx) * spatial * channels;
    __shared__ float tmp[8];
    float sum = 0.0f;
    for (uint64_t i = threadIdx.x; i < group_elems; i += 256) {
        const uint64_t hw = i / c_per_group;
        const uint32_t c = c_base + uint32_t(i % c_per_group);
        sum = __fadd_rn(sum, __bfloat162float(x[batch_base + hw * channels + c]));
    }
    const float inv_n = 1.0f / float(group_elems);
    const float mean = __fmul_rn(block_sum(sum, tmp), inv_n);
    __syncthreads();
    float var_sum = 0.0f;
    for (uint64_t i = threadIdx.x; i < group_elems; i += 256) {
        const uint64_t hw = i / c_per_group;
        const uint32_t c = c_base + uint32_t(i % c_per_group);
        const float delta = __fsub_rn(__bfloat162float(x[batch_base + hw * channels + c]), mean);
        var_sum = fadd_mul_rn(var_sum, delta, delta);
    }
    const float rstd = rsqrtf(fmul_fadd_rn(block_sum(var_sum, tmp), inv_n, eps));
    for (uint64_t i = threadIdx.x; i < group_elems; i += 256) {
        const uint64_t hw = i / c_per_group;
        const uint32_t c = c_base + uint32_t(i % c_per_group);
        const uint64_t idx = batch_base + hw * channels + c;
        const float a = __fmul_rn(rstd, __bfloat162float(weight[c]));
        const float b = fsub_mul_rn(__bfloat162float(bias[c]), a, mean);
        y[idx] = __float2bfloat16_rn(fmul_fadd_rn(__bfloat162float(x[idx]), a, b));
    }
}

// y[r, c] = bf16(residual[r, c] + bf16(branch[r, c] * scale[c])).
__device__ __forceinline__ float channel_scale_add(float r, float b, float s) {
    return fadd_mul_rn(r, b, s);
}
__device__ __forceinline__ __nv_bfloat16 channel_scale_add(
    __nv_bfloat16 r, __nv_bfloat16 b, __nv_bfloat16 s) {
    return __hadd_rn(r, __hmul_rn(b, s));
}
__device__ __forceinline__ __half channel_scale_add(__half r, __half b, __half s) {
    const __half scaled = ff_f32_to_half<__half>(__fmul_rn(__half2float(b), __half2float(s)));
    return ff_f32_to_half<__half>(__fadd_rn(__half2float(r), __half2float(scaled)));
}

template<typename T, bool Inverse = false>
__device__ __forceinline__ void channel_scale_residual(
    const T* residual, const T* branch,
    const T* scale, T* y,
    uint32_t rows, uint32_t width, bool broadcast_residual = false) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !residual || !branch ||
        !scale || !y || !rows || !width) { __trap(); return; }
    const uint64_t count = uint64_t(rows) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t c = uint32_t(i % width);
        if constexpr (Inverse)
            y[i] = __fdiv_rn(__fsub_rn(branch[i], residual[c]), scale[c]);
        else
            y[i] = channel_scale_add(residual[broadcast_residual ? c : i], branch[i], scale[c]);
    }
}

extern "C" __global__ void channel_scale_residual_bf16(
    const __nv_bfloat16* residual, const __nv_bfloat16* branch,
    const __nv_bfloat16* scale, __nv_bfloat16* y, uint32_t rows, uint32_t width) {
    channel_scale_residual(residual, branch, scale, y, rows, width);
}
extern "C" __global__ void channel_scale_residual_f32(
    const float* residual, const float* branch, const float* scale, float* y,
    uint32_t rows, uint32_t width) {
    channel_scale_residual(residual, branch, scale, y, rows, width);
}

extern "C" __global__ void bias_scale_residual_f32(
    const float* residual, const float* branch, const float* bias, const float* scale,
    float* output, uint32_t rows, uint32_t width) {
#if defined(__HIP__)
#pragma clang fp contract(off)
#endif
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        !rows || !width || gridDim.x != 1 + (width - 1) / 256 ||
        gridDim.y != rows || gridDim.z != 1 || !residual || !branch ||
        !bias || !scale || !output) { __trap(); return; }
    const uint32_t c = blockIdx.x * 256 + threadIdx.x;
    if (c >= width) return;
    const uint64_t i = uint64_t(blockIdx.y) * width + c;
#if defined(__HIP__)
    const float biased = branch[i] + bias[c];
    output[i] = residual[i] + biased * scale[c];
#else
    const float biased = __fadd_rn(branch[i], bias[c]);
    output[i] = fadd_mul_rn(residual[i], biased, scale[c]);
#endif
}

// Condition fusion: out[t, h] = scale * sum_l w[l] * x[t, l*H + h], with x
// [frames, layers*H] row-major and w the softmax over the 8 layers.
extern "C" __global__ void weighted_layer_sum_f32(const float* __restrict__ x,
    const float* __restrict__ w, float scale, float* __restrict__ out,
    long long frames, int layers, int width) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frames * width) return;
    const long long t = i / width;
    const int h = (int)(i - t * width);
    float sum = 0.0f;
    for (int l = 0; l < layers; l++)
        sum = fadd_mul_rn(sum, w[l], x[t * layers * width + (long long)l * width + h]);
    out[i] = __fmul_rn(scale, sum);
}

// Nearest-row gather: out[j, :] = in[map[j], :].
extern "C" __global__ void nearest_rows_f32(const float* __restrict__ in,
    const unsigned int* __restrict__ map, float* __restrict__ out,
    long long out_rows, long long width) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_rows * width) return;
    const long long j = i / width;
    out[i] = in[(long long)map[j] * width + (i - j * width)];
}
// Snake on time-major rows [T, C]: y[t, c] = x + (a[c]+1e-9)^-1 sin(a[c] x)^2.
extern "C" __global__ void snake_rows_f32(const float* __restrict__ x,
    const float* __restrict__ alpha, float* __restrict__ y,
    long long count, int channels) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float a = alpha[i % channels];
    const float v = x[i];
    const float s = sinf(a * v);
    y[i] = v + __frcp_rn(a + 1e-9f) * s * s;
}

// In-place tanh, elementwise F32.
extern "C" __global__ void tanh_f32(float* __restrict__ x, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    x[i] = tanhf(x[i]);
}

// F32 guide: form 0 = u + scale*(c-u), form 1 = scale*c + (1-scale)*u.
// Non-null velocity stores the guide; non-null x accumulates dt*guide.
extern "C" __global__ void guided_euler_f32(float* x,
    const float* c, const float* u, float scale, float dt, long long count,
    int form, float* velocity) {
    if ((!x && !velocity) || !c || !u || count < 1 || form < 0 || form > 1) { __trap(); return; }
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float guided = form == 0
        ? fadd_mul_rn(u[i], scale, __fsub_rn(c[i], u[i]))
        : fadd_mul_rn(__fmul_rn(scale, c[i]), __fsub_rn(1.0f, scale), u[i]);
    if (velocity) velocity[i] = guided;
    if (x) x[i] = fadd_mul_rn(x[i], dt, guided);
}

extern "C" __global__ void q38_layer_norm_bf16_affine_f32(
    const __nv_bfloat16* x,const float* weight,const float* bias,__nv_bfloat16* y,
    uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,float eps) {
    q38_layer_norm_f32_impl<__nv_bfloat16, __nv_bfloat16>(x,weight,bias,y,rows,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,eps);
}
extern "C" __global__ void channel_affine_f32(
    const float* x, const float* scale, const float* bias, float* y,
    uint32_t rows, uint32_t width) {
    channel_scale_residual(bias, x, scale, y, rows, width, true);
}
extern "C" __global__ void channel_affine_inverse_f32(
    const float* x, const float* scale, const float* bias, float* y,
    uint32_t rows, uint32_t width) {
    channel_scale_residual<float, true>(bias, x, scale, y, rows, width, true);
}

extern "C" __global__ void channel_scale_residual_f16(
    const __half* residual, const __half* branch, const __half* scale, __half* y,
    uint32_t rows, uint32_t width) {
    channel_scale_residual(residual, branch, scale, y, rows, width);
}

extern "C" __global__ void q38_layer_norm_f16_fma(
    const __half* x,const float* weight,const float* bias,__half* y,
    uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,float eps) {
    q38_layer_norm_f32_impl<__half, __half, true>(x,weight,bias,y,rows,heads,width,xs0,xs1,xs2,ys0,ys1,ys2,eps);
}

extern "C" __global__ void concat_channels_bf16(const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ cond, __nv_bfloat16* __restrict__ out,
    long long length, int channels, int cond_dim) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int width = 2 * channels + cond_dim;
    if (i >= length * width) return;
    const long long t = i / width;
    const int c = (int)(i - t * width);
    __nv_bfloat16 v = __float2bfloat16_rn(0.0f);
    if (c < channels) v = x[(long long)c * length + t];
    else if (c >= 2 * channels) v = cond[t * cond_dim + (c - 2 * channels)];
    out[i] = v;
}

extern "C" __global__ void transpose_residual_bf16(const __nv_bfloat16* __restrict__ post,
    const __nv_bfloat16* __restrict__ proj, __nv_bfloat16* __restrict__ velocity,
    long long length, int channels) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)channels * length) return;
    const long long c = i / length;
    const long long t = i - c * length;
    const long long rm = t * channels + c;
    velocity[i] = __hadd(post[rm], proj[rm]);
}

extern "C" __global__ void add_scale_bf16(__nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ x, long long count, float scale) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    y[i] = __float2bfloat16_rn(__fmul_rn(__fadd_rn(__bfloat162float(y[i]), __bfloat162float(x[i])), scale));
}

extern "C" __global__ void fourier_time_bf16(float t,
    const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ out, uint32_t n) {
    if(!weight || !out || !n) {__trap();return;}
    const float t32 = __bfloat162float(__float2bfloat16_rn(t));
    const __nv_bfloat16 time_value = __float2bfloat16_rn(__fmul_rn(6.283185307179586f, t32));
    for(uint32_t i=blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float angle = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(time_value), __bfloat162float(weight[i]))));
        out[i] = __float2bfloat16_rn(cosf(angle));
        out[n + i] = __float2bfloat16_rn(sinf(angle));
    }
}

extern "C" __global__ void weighted_layer_sum_bf16(const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, float scale, __nv_bfloat16* __restrict__ out,
    long long frames, int layers, int width) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frames * width) return;
    const long long t = i / width;
    const int h = (int)(i - t * width);
    float sum = 0.0f;
    for (int l = 0; l < layers; l++)
        sum = fadd_mul_rn(sum, __bfloat162float(w[l]), __bfloat162float(x[t * layers * width + (long long)l * width + h]));
    const __nv_bfloat16 mixed = __float2bfloat16_rn(sum);
    out[i] = __hmul(__float2bfloat16_rn(scale), mixed);
}

extern "C" __global__ void nearest_rows_bf16(const __nv_bfloat16* __restrict__ in,
    const unsigned int* __restrict__ map, __nv_bfloat16* __restrict__ out,
    long long out_rows, long long width) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_rows * width) return;
    const long long j = i / width;
    out[i] = in[(long long)map[j] * width + (i - j * width)];
}

extern "C" __global__ void snake_rows_bf16(const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ alpha, __nv_bfloat16* __restrict__ y,
    long long count, int channels) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const __nv_bfloat16 a = alpha[i % channels];
    const __nv_bfloat16 a_eps = __float2bfloat16_rn(__fadd_rn(__bfloat162float(a), 1e-9f));
    const __nv_bfloat16 reciprocal = __float2bfloat16_rn(__frcp_rn(__bfloat162float(a_eps)));
    const __nv_bfloat16 s = __float2bfloat16_rn(sinf(__bfloat162float(__hmul(a, x[i]))));
    y[i] = __hadd_rn(x[i], __hmul_rn(reciprocal, __hmul_rn(s, s)));
}

extern "C" __global__ void tanh_bf16(__nv_bfloat16* __restrict__ x, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    x[i] = __float2bfloat16_rn(tanhf(__bfloat162float(x[i])));
}

extern "C" __global__ void guided_euler_bf16(__nv_bfloat16* x,
    const __nv_bfloat16* c, const __nv_bfloat16* u, float scale, float dt, long long count,
    int form, __nv_bfloat16* velocity) {
    if ((!x && !velocity) || !c || !u || count < 1 || form < 0 || form > 1) { __trap(); return; }
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const __nv_bfloat16 shift = __hsub(c[i], u[i]);
    const __nv_bfloat16 guided = form == 0
        ? __hadd(u[i], __float2bfloat16_rn(__fmul_rn(scale, __bfloat162float(shift))))
        : __hadd(__float2bfloat16_rn(__fmul_rn(scale, __bfloat162float(c[i]))),
            __float2bfloat16_rn(__fmul_rn(1.0f - scale, __bfloat162float(u[i]))));
    if (velocity) velocity[i] = guided;
    // Euler upcasts the BF16 velocity and sample to F32, then rounds once.
    if (x) x[i] = __float2bfloat16_rn(fadd_mul_rn(__bfloat162float(x[i]), dt, __bfloat162float(guided)));
}

extern "C" __global__ void transpose_bf16(const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out, long long channels, long long length) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels * length) return;
    const long long c = i / length;
    const long long t = i - c * length;
    out[t * channels + c] = in[i];
}

extern "C" __global__ void pack_heads_bf16(const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out, long long tokens, long long heads, long long head_dim) {
    const long long dim = heads * head_dim;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * dim) return;
    const long long t = i / dim;
    const long long c = i - t * dim;
    const long long h = c / head_dim;
    const long long d = c - h * head_dim;
    out[h * tokens * head_dim + t * head_dim + d] = in[i];
}

// Haru codec. Rows are positions and columns are channels: x [rows, channels].

// Causal depthwise convolution over x [context + rows, channels] with w [channels, 1, kernel]
// and bias [channels] as published: y[t, c] = T(bias[c] + sum_k w[c, k] * x[t + k, c]), F32
// accumulation and one rounding. One thread an output element.
template <typename T>
__device__ __forceinline__ void causal_depthwise_rows_impl(
    const T* __restrict__ x, const T* __restrict__ w, const T* __restrict__ bias,
    T* __restrict__ y, long long rows, int channels, int kernel) {
    if (!x || !w || !bias || !y || rows < 1 || channels < 1 || kernel < 1) { __trap(); return; }
    const long long total = rows * channels;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long t = i / channels;
        const int c = (int)(i - t * channels);
        const T* wr = w + (long long)c * kernel;
        const T* xr = x + t * channels + c;
        float acc = 0.0f;
        for (int k = 0; k < kernel; k++)
            acc = fadd_mul_rn(acc, ff_half_to_f32(xr[(long long)k * channels]), ff_half_to_f32(wr[k]));
        y[i] = ff_f32_to_half<T>(__fadd_rn(acc, ff_half_to_f32(bias[c])));
    }
}

extern "C" __global__ void causal_depthwise_rows_bf16(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y,
    long long rows, int channels, int kernel) {
    causal_depthwise_rows_impl(x, w, bias, y, rows, channels, kernel);
}

extern "C" __global__ void causal_depthwise_rows_f16(
    const __half* __restrict__ x, const __half* __restrict__ w, const __half* __restrict__ bias,
    __half* __restrict__ y, long long rows, int channels, int kernel) {
    causal_depthwise_rows_impl(x, w, bias, y, rows, channels, kernel);
}

// im2col of a causal convolution of stride `stride` over x [kernel - stride + rows * stride,
// channels]: a[t, c * kernel + k] = x[t * stride + k, c]. The column order is the flattening of
// the published weight [out, channels, kernel].
template <typename T>
__device__ __forceinline__ void conv_im2col_strided_impl(
    const T* __restrict__ x, T* __restrict__ a, long long rows, int channels, int kernel, int stride) {
    if (!x || !a || rows < 1 || channels < 1 || kernel < 1 || stride < 1 || stride > kernel) {
        __trap(); return;
    }
    const long long cols = (long long)channels * kernel;
    const long long total = rows * cols;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long t = i / cols;
        const int col = (int)(i - t * cols);
        const int c = col / kernel;
        const int k = col - c * kernel;
        a[i] = x[(t * stride + k) * channels + c];
    }
}

extern "C" __global__ void conv_im2col_strided_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ a,
    long long rows, int channels, int kernel, int stride) {
    conv_im2col_strided_impl(x, a, rows, channels, kernel, stride);
}

extern "C" __global__ void conv_im2col_strided_f16(
    const __half* __restrict__ x, __half* __restrict__ a,
    long long rows, int channels, int kernel, int stride) {
    conv_im2col_strided_impl(x, a, rows, channels, kernel, stride);
}

// The F32 sum of output position `t` of a transposed convolution over x [rows, in_dim] with
// w [in_dim, out_dim, kernel]: the taps k with source row (t - k) / stride inside [0, rows),
// the tap outermost and the input channel innermost.
template <typename T>
__device__ __forceinline__ float conv_transpose_sum(
    const T* __restrict__ x, const T* __restrict__ w, long long t, int o, long long rows,
    int in_dim, int out_dim, int kernel, int stride) {
    float acc = 0.0f;
    for (int k = (int)(t % stride); k < kernel; k += stride) {
        const long long j = (t - k) / stride;
        if (j < 0 || j >= rows) continue;
        const T* xr = x + j * in_dim;
        const T* wr = w + (long long)o * kernel + k;
        for (int c = 0; c < in_dim; c++)
            acc = fadd_mul_rn(acc, ff_half_to_f32(xr[c]), ff_half_to_f32(wr[(long long)c * out_dim * kernel]));
    }
    return acc;
}

// Transposed convolution with an overlap state and kernel 2 * stride over x [rows, in_dim]:
// w [in_dim, out_dim, 2 * stride] and bias [out_dim] as published, state [stride, out_dim].
// out [rows * stride, out_dim] is T(T(acc + state[t]) + bias) on its first `stride` rows and
// T(acc + bias) after; state takes T(acc) of the positions rows * stride and on, which read the
// last input row alone. The three roundings are the publisher's. One thread an element of `out`;
// one of the first `stride` rows writes its element of `state` after reading it, so a call reads
// and replaces one slot.
template <typename T>
__device__ __forceinline__ void conv_transpose_overlap_impl(
    const T* __restrict__ x, const T* __restrict__ w, const T* __restrict__ bias, T* state,
    T* __restrict__ out, long long rows, int in_dim, int out_dim, int stride) {
    if (!x || !w || !bias || !state || !out || rows < 1 || in_dim < 1 || out_dim < 1 ||
        stride < 1) { __trap(); return; }
    const int kernel = 2 * stride;
    const long long out_rows = rows * stride;
    const long long total = out_rows * out_dim;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long t = i / out_dim;
        const int o = (int)(i - t * out_dim);
        // The convolution's output is stored in T before the overlap and the bias are added.
        float value = ff_half_to_f32(ff_f32_to_half<T>(conv_transpose_sum(x, w, t, o, rows, in_dim, out_dim, kernel, stride)));
        if (t < stride) {
            value = ff_half_to_f32(ff_f32_to_half<T>(__fadd_rn(value, ff_half_to_f32(state[i]))));
            state[i] = ff_f32_to_half<T>(conv_transpose_sum(x, w, out_rows + t, o, rows, in_dim, out_dim, kernel, stride));
        }
        out[i] = ff_f32_to_half<T>(__fadd_rn(value, ff_half_to_f32(bias[o])));
    }
}

extern "C" __global__ void conv_transpose_overlap_bf16(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* state, __nv_bfloat16* __restrict__ out,
    long long rows, int in_dim, int out_dim, int stride) {
    conv_transpose_overlap_impl(x, w, bias, state, out, rows, in_dim, out_dim, stride);
}

extern "C" __global__ void conv_transpose_overlap_f16(
    const __half* __restrict__ x, const __half* __restrict__ w, const __half* __restrict__ bias,
    __half* state, __half* __restrict__ out,
    long long rows, int in_dim, int out_dim, int stride) {
    conv_transpose_overlap_impl(x, w, bias, state, out, rows, in_dim, out_dim, stride);
}

// Haru audio, in the published precision.

// y = T((x + bias) * scale) over `count` values: x is F32, the bias and the scale are F32 scalars.
template <typename T>
__device__ __forceinline__ void latent_scale_impl(
    const float* __restrict__ x, float bias, float scale, T* __restrict__ y, long long count) {
    if (!x || !y || count < 1) { __trap(); return; }
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        y[i] = ff_f32_to_half<T>(__fmul_rn(__fadd_rn(x[i], bias), scale));
    }
}

extern "C" __global__ void haru_latent_scale_f32(
    const float* __restrict__ x, float bias, float scale, __nv_bfloat16* __restrict__ y,
    long long count) {
    latent_scale_impl(x, bias, scale, y, count);
}

extern "C" __global__ void haru_latent_scale_f32_f16(
    const float* __restrict__ x, float bias, float scale, __half* __restrict__ y,
    long long count) {
    latent_scale_impl(x, bias, scale, y, count);
}

// y = x / scale - bias over `count` values: x is T, the scale and the bias are F32 scalars, y F32.
template <typename T>
__device__ __forceinline__ void latent_unscale_impl(
    const T* __restrict__ x, float scale, float bias, float* __restrict__ y, long long count) {
    if (!x || !y || count < 1 || scale == 0.0f) { __trap(); return; }
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        y[i] = __fsub_rn(__fdiv_rn(ff_half_to_f32(x[i]), scale), bias);
    }
}

extern "C" __global__ void haru_latent_unscale_bf16(
    const __nv_bfloat16* __restrict__ x, float scale, float bias, float* __restrict__ y,
    long long count) {
    latent_unscale_impl(x, scale, bias, y, count);
}

extern "C" __global__ void haru_latent_unscale_f16(
    const __half* __restrict__ x, float scale, float bias, float* __restrict__ y,
    long long count) {
    latent_unscale_impl(x, scale, bias, y, count);
}

// y[r, c] = T(y[r, c] * m[r]) in place: a mask of 0 or 1 a row.
template <typename T>
__device__ __forceinline__ void mask_rows_impl(
    T* __restrict__ y, const int* __restrict__ mask, long long rows, int width) {
    if (!y || !mask || rows < 1 || width < 1) { __trap(); return; }
    const long long total = rows * width;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long row = i / width;
        const float value = ff_half_to_f32(y[i]);
        y[i] = ff_f32_to_half<T>(mask[row] ? value : __fmul_rn(value, 0.0f));
    }
}

extern "C" __global__ void haru_mask_rows_bf16(
    __nv_bfloat16* __restrict__ y, const int* __restrict__ mask, long long rows, int width) {
    mask_rows_impl(y, mask, rows, width);
}

extern "C" __global__ void haru_mask_rows_f16(
    __half* __restrict__ y, const int* __restrict__ mask, long long rows, int width) {
    mask_rows_impl(y, mask, rows, width);
}

// out[r, i] = T(cos(value[r] * freqs[i])) below 128 and T(sin(value[r] * freqs[i - 128])) from
// 128 on, a row of 256 features; the argument is F32.
template <typename T>
__device__ __forceinline__ void scalar_features_impl(
    const T* __restrict__ value, const float* __restrict__ freqs, T* __restrict__ out,
    long long rows) {
    if (!value || !freqs || !out || rows < 1) { __trap(); return; }
    const long long total = rows * 256;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long row = i / 256;
        const int column = (int)(i - row * 256);
        const float argument = __fmul_rn(ff_half_to_f32(value[row]), freqs[column & 127]);
        out[i] = ff_f32_to_half<T>(column < 128 ? cosf(argument) : sinf(argument));
    }
}

extern "C" __global__ void haru_scalar_features_bf16(
    const __nv_bfloat16* __restrict__ value, const float* __restrict__ freqs,
    __nv_bfloat16* __restrict__ out, long long rows) {
    scalar_features_impl(value, freqs, out, rows);
}

extern "C" __global__ void haru_scalar_features_f16(
    const __half* __restrict__ value, const float* __restrict__ freqs,
    __half* __restrict__ out, long long rows) {
    scalar_features_impl(value, freqs, out, rows);
}

// out[i] = T(T(mean[i] + T(T(scale[0]) * factor) * noise[i])) over `count` values: the publisher's
// `mean + scale * (latent_std / 0.8) * noise`, three roundings in T.
template <typename T>
__device__ __forceinline__ void codec_sample_impl(
    const T* __restrict__ mean, const T* __restrict__ scale, float factor,
    const T* __restrict__ noise, T* __restrict__ out, long long count) {
    if (!mean || !scale || !noise || !out || count < 1 || !(factor > 0.0f)) { __trap(); return; }
    const float spread = ff_half_to_f32(ff_f32_to_half<T>(__fmul_rn(ff_half_to_f32(scale[0]), factor)));
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        const float product =
            ff_half_to_f32(ff_f32_to_half<T>(__fmul_rn(spread, ff_half_to_f32(noise[i]))));
        out[i] = ff_f32_to_half<T>(__fadd_rn(ff_half_to_f32(mean[i]), product));
    }
}

extern "C" __global__ void haru_codec_sample_bf16(
    const __nv_bfloat16* __restrict__ mean, const __nv_bfloat16* __restrict__ scale, float factor,
    const __nv_bfloat16* __restrict__ noise, __nv_bfloat16* __restrict__ out, long long count) {
    codec_sample_impl(mean, scale, factor, noise, out, count);
}

extern "C" __global__ void haru_codec_sample_f16(
    const __half* __restrict__ mean, const __half* __restrict__ scale, float factor,
    const __half* __restrict__ noise, __half* __restrict__ out, long long count) {
    codec_sample_impl(mean, scale, factor, noise, out, count);
}

// y[i] = T((F32(x[i]) + bias) * scale) over `count` values: the publisher's `scale_latents` of a
// sampled latent, one rounding.
template <typename T>
__device__ __forceinline__ void latent_scale_half_impl(
    const T* __restrict__ x, float bias, float scale, T* __restrict__ y, long long count) {
    if (!x || !y || count < 1) { __trap(); return; }
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        y[i] = ff_f32_to_half<T>(__fmul_rn(__fadd_rn(ff_half_to_f32(x[i]), bias), scale));
    }
}

extern "C" __global__ void haru_latent_scale_half_bf16(
    const __nv_bfloat16* __restrict__ x, float bias, float scale, __nv_bfloat16* __restrict__ y,
    long long count) {
    latent_scale_half_impl(x, bias, scale, y, count);
}

extern "C" __global__ void haru_latent_scale_half_f16(
    const __half* __restrict__ x, float bias, float scale, __half* __restrict__ y,
    long long count) {
    latent_scale_half_impl(x, bias, scale, y, count);
}

// y[i] = T(x[i]) over `count` values.
template <typename T>
__device__ __forceinline__ void cast_f32_impl(
    const float* __restrict__ x, T* __restrict__ y, long long count) {
    if (!x || !y || count < 1) { __trap(); return; }
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        y[i] = ff_f32_to_half<T>(x[i]);
    }
}

extern "C" __global__ void haru_cast_f32_bf16(
    const float* __restrict__ x, __nv_bfloat16* __restrict__ y, long long count) {
    cast_f32_impl(x, y, count);
}

extern "C" __global__ void haru_cast_f32_f16(
    const float* __restrict__ x, __half* __restrict__ y, long long count) {
    cast_f32_impl(x, y, count);
}

// The text decision of a frame, first pass: out[i] = F32(logits[i]) over `vocab` cells, then
// out[pad] and out[eop] are the F32 dot products of `hidden [width]` with `pad_row` and `eop_row`.
// Block 0 runs each dot product over blockDim.x threads, a multiple of 32.
template <typename T>
__device__ __forceinline__ void decide_impl(
    const T* __restrict__ logits, const T* __restrict__ hidden, const T* __restrict__ pad_row,
    const T* __restrict__ eop_row, float* __restrict__ out, int vocab, int width, int pad, int eop) {
    if (!logits || !hidden || !pad_row || !eop_row || !out || vocab < 1 || width < 1 || pad < 0 ||
        pad >= vocab || eop < 0 || eop >= vocab || (blockDim.x & 31) != 0) { __trap(); return; }
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < vocab;
         i += (long long)gridDim.x * blockDim.x) {
        // Cells pad and eop take the F32 dot products block 0 writes below, in any block order.
        if (i != pad && i != eop) out[i] = ff_half_to_f32(logits[i]);
    }
    if (blockIdx.x != 0) return;
    __syncthreads();
    float pad_sum = 0.0f;
    float eop_sum = 0.0f;
    for (int k = threadIdx.x; k < width; k += blockDim.x) {
        const float value = ff_half_to_f32(hidden[k]);
        pad_sum = __fmaf_rn(value, ff_half_to_f32(pad_row[k]), pad_sum);
        eop_sum = __fmaf_rn(value, ff_half_to_f32(eop_row[k]), eop_sum);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        pad_sum += __shfl_down_sync(FF_WARP_MASK, pad_sum, offset);
        eop_sum += __shfl_down_sync(FF_WARP_MASK, eop_sum, offset);
    }
    __shared__ float pad_warps[32];
    __shared__ float eop_warps[32];
    if ((threadIdx.x & 31) == 0) {
        pad_warps[threadIdx.x >> 5] = pad_sum;
        eop_warps[threadIdx.x >> 5] = eop_sum;
    }
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int warps = blockDim.x >> 5;
    pad_sum = threadIdx.x < warps ? pad_warps[threadIdx.x] : 0.0f;
    eop_sum = threadIdx.x < warps ? eop_warps[threadIdx.x] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        pad_sum += __shfl_xor_sync(FF_WARP_MASK, pad_sum, offset);
        eop_sum += __shfl_xor_sync(FF_WARP_MASK, eop_sum, offset);
    }
    if (threadIdx.x == 0) {
        out[pad] = pad_sum;
        out[eop] = eop_sum;
    }
}

extern "C" __global__ void haru_decide_f32(
    const __nv_bfloat16* __restrict__ logits, const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ pad_row, const __nv_bfloat16* __restrict__ eop_row,
    float* __restrict__ out, int vocab, int width, int pad, int eop) {
    decide_impl(logits, hidden, pad_row, eop_row, out, vocab, width, pad, eop);
}

extern "C" __global__ void haru_decide_f16(
    const __half* __restrict__ logits, const __half* __restrict__ hidden,
    const __half* __restrict__ pad_row, const __half* __restrict__ eop_row,
    float* __restrict__ out, int vocab, int width, int pad, int eop) {
    decide_impl(logits, hidden, pad_row, eop_row, out, vocab, width, pad, eop);
}

// The text decision, second pass: out[ids[i]] -= values[i] for the first `control[0]` entries,
// then -inf at the first `control[1]` ids of `banned`.
extern "C" __global__ void haru_penalize_f32(
    float* __restrict__ out, const int* __restrict__ ids, const float* __restrict__ values,
    const int* __restrict__ control, const int* __restrict__ banned, int vocab) {
    if (!out || !control || vocab < 1 || gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1) {
        __trap();
        return;
    }
    const int count = control[0];
    const int banned_count = control[1];
    if (count < 0 || banned_count < 0 || (count > 0 && (!ids || !values)) ||
        (banned_count > 0 && !banned)) { __trap(); return; }
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int id = ids[i];
        if (id < 0 || id >= vocab) { __trap(); return; }
        out[id] = __fsub_rn(out[id], values[i]);
    }
    // A banned id may carry a penalty: the penalties of every thread land before the bans.
    __syncthreads();
    for (int i = threadIdx.x; i < banned_count; i += blockDim.x) {
        const int id = banned[i];
        if (id < 0 || id >= vocab) { __trap(); return; }
        out[id] = -INFINITY;
    }
}

// second = the greatest of out[0 .. vocab) other than out[token[0]], as its ordered key: the bits
// with the sign set for a value of at least zero, inverted below zero. The cell is 0 before the
// launch.
extern "C" __global__ void haru_second_f32(
    const float* __restrict__ out, int vocab, const unsigned int* __restrict__ token,
    unsigned int* __restrict__ second) {
    if (!out || !token || !second || vocab < 1 || (blockDim.x & 31) != 0) { __trap(); return; }
    const int chosen = (int)(*token);
    if (chosen < 0 || chosen >= vocab) { __trap(); return; }
    float best = -INFINITY;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < vocab;
         i += (long long)gridDim.x * blockDim.x) {
        if (i != chosen && out[i] > best) best = out[i];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        best = fmaxf(best, __shfl_down_sync(FF_WARP_MASK, best, offset));
    }
    __shared__ float block_best[32];
    if ((threadIdx.x & 31) == 0) block_best[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int warp = 1; warp < (blockDim.x >> 5); ++warp) best = fmaxf(best, block_best[warp]);
    const unsigned int bits = __float_as_uint(best);
    atomicMax(second, best >= 0.0f ? (bits | 0x80000000u) : ~bits);
}

extern "C" __global__ void pad_rows_n_bf16(const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out, long long rows, long long pad, long long width) {
    const long long total = (rows + 2 * pad) * width;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long row = i / width;
    out[i] = (row < pad || row >= pad + rows) ? __float2bfloat16_rn(0.0f) : x[i - pad * width];
}

extern "C" __global__ void conv_im2col_bf16(const __nv_bfloat16* __restrict__ padded,
    __nv_bfloat16* __restrict__ a, long long rows, int width, int kernel, int dilation) {
    if (!padded || !a || !rows || !width || !kernel || !dilation) { __trap(); return; }
    const long long cols = (long long)width * kernel;
    const long long total = rows * cols;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long t = i / cols;
        const int col = (int)(i - t * cols);
        const int c = col / kernel;
        const int k = col - c * kernel;
        a[i] = padded[(t + (long long)k * dilation) * width + c];
    }
}

extern "C" __global__ void conv_transpose_rows_bf16(const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out,
    int rows, int in_dim, int out_dim, int kernel, int stride, int pad) {
    if (!x || !w || !bias || !out || rows <= 0 || in_dim <= 0 || out_dim <= 0 || stride <= 0 ||
        pad < 0 || kernel - 2 * pad != stride || blockDim.x != 256 || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) { __trap(); return; }
    const long long out_rows = (long long)rows * stride;
    for (long long t = (long long)blockIdx.x; t < out_rows; t += gridDim.x) {
        for (int o = threadIdx.x; o < out_dim; o += blockDim.x) {
            float acc = 0.0f;
            for (int k = (int)((t + pad) % stride); k < kernel; k += stride) {
                const long long j = (t + pad - k) / stride;
                if (j < 0 || j >= rows) continue;
                const __nv_bfloat16* xr = x + j * in_dim;
                const __nv_bfloat16* wr = w + (long long)o * kernel + k;
                for (int c = 0; c < in_dim; c++)
                    acc = fadd_mul_rn(acc, __bfloat162float(xr[c]), __bfloat162float(wr[(long long)c * out_dim * kernel]));
            }
            out[t * out_dim + o] = __float2bfloat16_rn(__fadd_rn(acc, __bfloat162float(bias[o])));
        }
    }
}

extern "C" __global__ void weight_norm_fold_bf16(const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    long long channels, long long rest) {
    const long long c = (long long)blockIdx.x;
    if (c >= channels) return;
    float sum = 0.0f;
    for (long long r = threadIdx.x; r < rest; r += blockDim.x) {
        const float e = __bfloat162float(v[c * rest + r]);
        sum = fadd_mul_rn(sum, e, e);
    }
    __shared__ float scratch[8];
    for (int delta = 16; delta; delta /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(FF_WARP_MASK, sum, delta));
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = threadIdx.x < 8 ? scratch[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) {
        for (int delta = 16; delta; delta /= 2)
            sum = __fadd_rn(sum, __shfl_down_sync(FF_WARP_MASK, sum, delta));
        if (threadIdx.x == 0) scratch[0] = sum;
    }
    __syncthreads();
    const float norm = sqrtf(scratch[0] + 1e-12f);
    for (long long r = threadIdx.x; r < rest; r += blockDim.x)
        out[c * rest + r] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(__bfloat162float(g[c]), norm), __bfloat162float(v[c * rest + r])));
}

extern "C" __global__ __launch_bounds__(256) void layer_norm_silu_f16(
    const __half* x, const float* weight, const float* bias, __half* y,
    uint32_t rows, uint32_t width, float eps) {
    q38_layer_norm_f32_impl<__half, __half, true, 1>(x, weight, bias, y, rows, 1,
        width, width, 0, 1, width, 0, 1, eps);
}

extern "C" __global__ __launch_bounds__(256) void layer_norm_modulate_silu_f16(
    const __half* x, const float* weight, const float* bias, __half* y,
    uint32_t rows, uint32_t width, float eps, const __half* modulation) {
    if (!modulation) { __trap(); return; }
    q38_layer_norm_f32_impl<__half, __half, true, 2>(x, weight, bias, y, rows, 1,
        width, width, 0, 1, width, 0, 1, eps, modulation);
}

// The nine row values of one thread in half form: five half2 registers. i is a compile-time constant in the
// unrolled loops of layer_norm_row_f16.
__device__ __forceinline__ float packed_row_value(const __half2 (&packed)[5], int i) {
    return (i & 1) ? __high2float(packed[i >> 1]) : __low2float(packed[i >> 1]);
}

__device__ __forceinline__ void packed_row_store(__half2 (&packed)[5], int i, __half value) {
    packed[i >> 1] = (i & 1) ? __halves2half2(__low2half(packed[i >> 1]), value)
                             : __halves2half2(value, __ushort_as_half(0));
}

template <int UPDATE, bool BIAS_FILL = false>
__device__ __forceinline__ void layer_norm_row_f16(
    __half* hidden, const __half* projected, const float* modulation,
    const float* weight, const float* bias, __half* output,
    uint32_t rows, uint32_t width, float eps) {
    if (!hidden || !modulation || !output || !rows || !width || width > 2304 ||
        blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        (BIAS_FILL ? gridDim.x < rows : gridDim.x != rows) ||
        gridDim.y != 1 || gridDim.z != 1 || !(eps > 0) ||
        (UPDATE != 0 && !projected) || (UPDATE == 1 && (!weight || !bias))) {
        __trap(); return;
    }
    if constexpr (BIAS_FILL) {
        if (blockIdx.x >= rows) return;
    }
    const uint64_t base = uint64_t(blockIdx.x) * width;
    // The fused gated producer keeps the nine row values as the halves the first loop computed, in five half2
    // registers; the other instantiations keep them as F32.
    constexpr bool PACKED = BIAS_FILL && UPDATE == 1;
    __half2 packed[5];
    float values[9];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const uint32_t d = threadIdx.x + 256 * i;
        if (d < width) {
            __half value = hidden[base + d];
            if constexpr (UPDATE != 0) {
                __half delta = projected[base + d];
                if constexpr (UPDATE == 1) {
                    const __half gate = ff_f32_to_half<__half>(modulation[d]);
                    delta = ff_f32_to_half<__half>(__fmul_rn(__half2float(gate), __half2float(delta)));
                }
                value = ff_f32_to_half<__half>(__fadd_rn(__half2float(value), __half2float(delta)));
                hidden[base + d] = value;
            }
            if constexpr (PACKED) {
                packed_row_store(packed, i, value);
                sum = __fadd_rn(sum, packed_row_value(packed, i));
            } else {
                values[i] = __half2float(value);
                sum = __fadd_rn(sum, values[i]);
            }
        }
    }
    __shared__ float partial[8];
    const float mean = block_sum(sum, partial) / float(width);
    __syncthreads();
    float variance = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        if (threadIdx.x + 256 * i < width) {
            float current;
            if constexpr (PACKED) current = packed_row_value(packed, i);
            else current = values[i];
            const float delta = __fsub_rn(current, mean);
            variance = fadd_mul_rn(variance, delta, delta);
        }
    }
    const float inv = __fdiv_rn(1.0f,
        __fsqrt_rn(__fadd_rn(block_sum(variance, partial) / float(width), eps)));
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const uint32_t d = threadIdx.x + 256 * i;
        if (d < width) {
            float current;
            if constexpr (PACKED) current = packed_row_value(packed, i);
            else current = values[i];
            float normalized = __fmul_rn(__fsub_rn(current, mean), inv);
            if constexpr (UPDATE == 1) normalized = __fmaf_rn(normalized, weight[d], bias[d]);
            __half value = ff_f32_to_half<__half>(normalized);
            if constexpr (UPDATE != 1) {
                const __half one_plus = ff_f32_to_half<__half>(__fadd_rn(1.0f, modulation[width + d]));
                const __half scaled = ff_f32_to_half<__half>(__fmul_rn(__half2float(value), __half2float(one_plus)));
                const __half shift = ff_f32_to_half<__half>(modulation[d]);
                value = ff_f32_to_half<__half>(__fadd_rn(__half2float(scaled), __half2float(shift)));
            }
            output[base + d] = value;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void layer_norm_modulate_f16(
    __half* hidden, const __half* projected, const float* modulation,
    const float* weight, const float* bias, __half* output,
    uint32_t rows, uint32_t width, float eps) {
    layer_norm_row_f16<0>(hidden, projected, modulation, weight, bias, output, rows, width, eps);
}

extern "C" __global__ __launch_bounds__(256, 6) void gated_add_layer_norm_f16(
    __half* hidden, const __half* projected, const float* modulation,
    const float* weight, const float* bias, __half* output,
    uint32_t rows, uint32_t width, float eps) {
    layer_norm_row_f16<1>(hidden, projected, modulation, weight, bias, output, rows, width, eps);
}

extern "C" __global__ __launch_bounds__(256, 6) void residual_layer_norm_modulate_f16(
    __half* hidden, const __half* projected, const float* modulation,
    const float* weight, const float* bias, __half* output,
    uint32_t rows, uint32_t width, float eps) {
    layer_norm_row_f16<2>(hidden, projected, modulation, weight, bias, output, rows, width, eps);
}

template <int UPDATE>
__device__ __forceinline__ void layer_norm_bias_fill_f16(
    __half* hidden, const __half* projected, const float* modulation,
    const float* weight, const float* bias, __half* normalized,
    uint32_t rows, uint32_t width, float eps,
    __half* output, const __half* output_bias, uint32_t output_width) {
    if (!output || !output_bias || !output_width) { __trap(); return; }
    layer_norm_row_f16<UPDATE, true>(hidden, projected, modulation, weight, bias,
        normalized, rows, width, eps);
    q38_bias_f16_impl<true>(output, output_bias, uint64_t(rows) * output_width, output_width);
}

extern "C" __global__ __launch_bounds__(256, 6) void layer_norm_modulate_bias_f16(
    __half* hidden, const __half* projected, const float* modulation,
    const float* weight, const float* bias, __half* normalized,
    uint32_t rows, uint32_t width, float eps,
    __half* output, const __half* output_bias, uint32_t output_width) {
    layer_norm_bias_fill_f16<0>(hidden, projected, modulation, weight, bias,
        normalized, rows, width, eps, output, output_bias, output_width);
}

extern "C" __global__ __launch_bounds__(256, 6) void gated_add_layer_norm_bias_f16(
    __half* hidden, const __half* projected, const float* modulation,
    const float* weight, const float* bias, __half* normalized,
    uint32_t rows, uint32_t width, float eps,
    __half* output, const __half* output_bias, uint32_t output_width) {
    layer_norm_bias_fill_f16<1>(hidden, projected, modulation, weight, bias,
        normalized, rows, width, eps, output, output_bias, output_width);
}

extern "C" __global__ __launch_bounds__(256, 6) void residual_layer_norm_modulate_bias_f16(
    __half* hidden, const __half* projected, const float* modulation,
    const float* weight, const float* bias, __half* normalized,
    uint32_t rows, uint32_t width, float eps,
    __half* output, const __half* output_bias, uint32_t output_width) {
    layer_norm_bias_fill_f16<2>(hidden, projected, modulation, weight, bias,
        normalized, rows, width, eps, output, output_bias, output_width);
}

// Per-span row mean: x is [rows, width] BF16, spans given by begins/ends
// (int per span, half-open); out is [spans, width] BF16 with F32 accumulation.
// grid (spans, ceil(width/256)), block 256.
extern "C" __global__ void mean_span_rows(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ begins,
    const int* __restrict__ ends, __nv_bfloat16* __restrict__ out, int width) {
    const int span = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (col >= width) return;
    const int b = begins[span], e = ends[span];
    float sum = 0.0f;
    for (int r = b; r < e; ++r) sum += __bfloat162float(x[(size_t)r * width + col]);
    out[(size_t)span * width + col] = __float2bfloat16_rn(sum / float(e - b));
}

// Causal conv on [rows, in_dim]. Device weight is [kernel, in_per_group, out], left pad (kernel - 1) * dilation,
// stride 1. residual is null or [rows, out] added after the bias.
extern "C" __global__ void causal_conv_rows_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ residual, float* __restrict__ y,
    int rows, int in_dim, int out_dim, int kernel, int dilation, int groups) {
    if (!x || !w || !bias || !y || rows <= 0 || in_dim <= 0 || out_dim <= 0 || kernel <= 0 ||
        dilation <= 0 || groups <= 0 || in_dim % groups != 0 || out_dim % groups != 0 ||
        blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1) {
        __trap();
        return;
    }
    const int in_pg = in_dim / groups;
    const int out_pg = out_dim / groups;
    const int left = (kernel - 1) * dilation;
    const int t = (int)blockIdx.x;
    const int o = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (t >= rows || o >= out_dim) return;
    const int c0 = (o / out_pg) * in_pg;
    float acc = bias[o];
    for (int k = 0; k < kernel; ++k) {
        const int src = t + k * dilation - left;
        if ((unsigned)src >= (unsigned)rows) continue;
        const float* xr = x + (long long)src * in_dim + c0;
        const float* wk = w + ((long long)k * in_pg) * out_dim;
        for (int c = 0; c < in_pg; ++c)
            acc = __fmaf_rn(xr[c], wk[(long long)c * out_dim + o], acc);
    }
    if (residual) acc = __fadd_rn(acc, residual[(long long)t * out_dim + o]);
    y[(long long)t * out_dim + o] = acc;
}

// x[rows,96], w[7,96], y[rows]; six history rows precede each 64-sample tile.
extern "C" __global__ void causal_conv_mono_clamp_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
    float* __restrict__ y, int rows) {
    if (!x || !w || !bias || !y || x == y || rows <= 0 ||
        blockDim.x != 64 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != 1u + (uint32_t(rows) - 1u) / 64u || gridDim.y != 1 || gridDim.z != 1) {
        __trap();
        return;
    }
    __shared__ float tile[70][97];
    const int base = int(blockIdx.x) * 64;
    const int lane = int(threadIdx.x);
    for (int i = lane; i < 70 * 96; i += 64) {
        const int row = i / 96;
        const int src = base - 6 + row;
        if (uint32_t(src) < uint32_t(rows))
            tile[row][i % 96] = x[int64_t(src) * 96 + i % 96];
    }
    __syncthreads();
    const int t = base + lane;
    if (t >= rows) return;
    float acc = bias[0];
    for (int k = max(0, 6 - t); k < 7; ++k) {
#pragma unroll 8
        for (int c = 0; c < 96; ++c)
            acc = __fmaf_rn(tile[lane + k][c], w[k * 96 + c], acc);
    }
    y[t] = fminf(fmaxf(acc, -1.0f), 1.0f);
}

// cos/sin [rows, dim] from inv[dim/2], position t, duplicated across the two halves.
extern "C" __global__ void rope_cos_sin_f32(
    const float* __restrict__ inv, float* __restrict__ cosv, float* __restrict__ sinv,
    int rows, int dim) {
    const int half = dim >> 1;
    const long long n = (long long)rows * half;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (half <= 0 || (dim & 1) || !inv || !cosv || !sinv) {
        __trap();
        return;
    }
    if (i >= n) return;
    const int t = (int)(i / half);
    const int k = (int)(i - (long long)t * half);
    const float ang = (float)t * inv[k];
    const float c = cosf(ang);
    const float s = sinf(ang);
    cosv[(long long)t * dim + k] = c;
    cosv[(long long)t * dim + half + k] = c;
    sinv[(long long)t * dim + k] = s;
    sinv[(long long)t * dim + half + k] = s;
}

// Q/K are [rows, heads, 64]. The tables duplicate each row's 32 coefficients.
extern "C" __global__ void rope_rotate_qk_half_f32(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ cosv, const float* __restrict__ sinv,
    int rows, int heads, int dim) {
#if defined(__HIP__)
#pragma clang fp contract(off)
#endif
    if (!q || !k || q == k || !cosv || !sinv || rows <= 0 || heads <= 0 || dim != 64 ||
        blockDim.x != 32 || blockDim.y != 8 || blockDim.z != 1 ||
        gridDim.x != 1u + (uint32_t(heads) - 1u) / 8u ||
        gridDim.y != uint32_t(rows) || gridDim.z != 1) { __trap(); return; }
    const uint32_t head = blockIdx.x * 8 + threadIdx.y;
    if (head >= uint32_t(heads)) return;
    const uint64_t row = blockIdx.y;
    const uint64_t i = (row * heads + head) * 64 + threadIdx.x;
    const uint64_t d = row * 64 + threadIdx.x;
    const float c = cosv[d], s = sinv[d];
    #pragma unroll
    for (int plane = 0; plane < 2; ++plane) {
        float* x = plane == 0 ? q : k;
        const float a = x[i], b = x[i + 32];
#if defined(__HIP__)
        x[i] = a * c - b * s;
        x[i + 32] = b * c + a * s;
#else
        rotary_pair(a, b, c, s, x + i, x + i + 32);
#endif
    }
}

// 12-tap ratio-2 alias-free activation. pad 5, crop 15, lowpass left 5, scale 2.
// One CTA is 256 output rows of one channel. window[524] stores SnakeBeta at up indices
// [2 * t0 - 5, 2 * t0 + 516]. Slots 522 and 523 are unused.
__device__ __forceinline__ float alias_free_upsample_f32(const float* __restrict__ x,
    const float* __restrict__ filter, int rows, int channels, int channel, int s) {
    const long long u = (long long)s + 15;
    const long long padded = (long long)rows + 10;
    float acc = 0.0f;
#pragma unroll 1
    for (int k = (int)(u % 2); k < 12; k += 2) {
        const long long j = (u - k) / 2;
        if (j < 0 || j >= padded) continue;
        long long src = j - 5;
        if (src < 0) src = 0;
        if (src > (long long)rows - 1) src = (long long)rows - 1;
        acc = fadd_mul_rn(acc, x[src * (long long)channels + channel], filter[k]);
    }
    return __fmul_rn(2.0f, acc);
}

extern "C" __global__ void alias_free_activation_rows_f32(const float* __restrict__ x,
    const float* __restrict__ up_filter, const float* __restrict__ down_filter,
    const float* __restrict__ alpha, const float* __restrict__ beta, float* __restrict__ y,
    int rows, int channels) {
    // 2 * t0 + 516 fits in int when rows <= (2147483647 - 516) / 2.
    const bool bad = !x || !up_filter || !down_filter || !alpha || !beta || !y || x == y
        || rows <= 0 || rows > (2147483647 - 516) / 2 || channels <= 0 || blockDim.x != 256
        || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1
        || gridDim.y != (unsigned)channels || gridDim.x != ((unsigned)rows + 255u) / 256u;
    if (bad) {
        __trap();
        return;
    }
    const int channel = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int t0 = (int)blockIdx.x * 256;
    const int base = t0 * 2 - 5;
    const int up_rows = rows * 2;
    const float alpha_e = expf(alpha[channel]);
    const float beta_r = __frcp_rn(__fadd_rn(expf(beta[channel]), 1e-9f));
    __shared__ float window[524];
#pragma unroll 1
    for (int i = lane; i < 522; i += 256) {
        const int s = base + i;
        float v = 0.0f;
        if ((unsigned)s < (unsigned)up_rows) {
            const float upv = alias_free_upsample_f32(x, up_filter, rows, channels, channel, s);
            const float sn = sinf(__fmul_rn(alpha_e, upv));
            v = fadd_mul_rn(upv, beta_r, __fmul_rn(sn, sn));
        }
        window[i] = v;
    }
    __syncthreads();
    const int t = t0 + lane;
    if (t >= rows) return;
    float acc = 0.0f;
#pragma unroll 1
    for (int k = 0; k < 12; k++) {
        int src = t * 2 + k - 5;
        if (src < 0) src = 0;
        if (src >= up_rows) src = up_rows - 1;
        acc = fadd_mul_rn(acc, window[src - base], down_filter[k]);
    }
    y[(long long)t * channels + channel] = acc;
}

// Implicit-pad conv1d. pad = dilation * (kernel - 1) / 2.
// r ascending, c = r / kernel, tap = r - c * kernel, src = t + tap * dilation - pad.
// src outside [0, rows) contributes 0. y[t, o] is that __fmaf_rn sum.
// One block owns a 32 by 32 output tile, 128 threads, 8 accumulators.
// Each K panel is 16. c and tap are formed while the activation panel is stored.
// Static shared memory is two 32 by 16 panels, 1024 f32.
// Null bias stores the sum. Bias stores __fadd_rn(sum, bias[o]).
// Bias and residual store __fadd_rn(residual[t, o], __fadd_rn(sum, bias[o])).
// A residual pointer with a null bias traps.
extern "C" __global__ void conv1d_implicit_rows_f32(
    const float* __restrict__ x, const float* __restrict__ weight, float* __restrict__ y,
    int rows, int input, int out_dim, int kernel, int dilation, const float* __restrict__ bias,
    const float* __restrict__ residual) {
    const int k_m1 = kernel > 1 ? kernel - 1 : 1;
    const bool span_ok = dilation > 0 && dilation <= 2147483647 / k_m1;
    const int span = span_ok ? dilation * k_m1 : 0;
    const bool row_ok = rows > 0 && rows <= 2147483647 - 31 && span_ok && rows <= 2147483647 - span;
    const bool k_ok = kernel > 1 && (kernel & 1) && input > 0 && input <= 2147483647 / kernel;
    const int k_total = k_ok ? input * kernel : 0;
    const bool bad = !x || !weight || !y || x == y || weight == y || out_dim <= 0
        || out_dim > 2147483647 - 31 || !row_ok || !k_ok || k_total <= 0 || k_total >= 4194304
        || blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1
        || gridDim.x != ((unsigned)rows + 31u) / 32u
        || gridDim.y != ((unsigned)out_dim + 31u) / 32u
        || (residual && !bias) || (const float*)y == bias
        || (residual && (const float*)y == residual);
    if (bad) {
        __trap();
        return;
    }
    const int pad = span >> 1;
    const int lane = (int)threadIdx.x;
    const int t0 = (int)blockIdx.x * 32;
    const int o0 = (int)blockIdx.y * 32;
    const int local_k = lane & 15;
    const int group = lane >> 4;
    const int row_in_tile = lane >> 2;
    const int col_group = lane & 3;
    __shared__ float act_panel[32 * 16];
    __shared__ float wgt_panel[32 * 16];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    for (int r0 = 0; r0 < k_total; r0 += 16) {
        const int r = r0 + local_k;
        int c = 0;
        int tap = 0;
        if (r < k_total) {
            c = r / kernel;
            tap = r - c * kernel;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int local = group + i * 8;
            float xv = 0.0f;
            const int t = t0 + local;
            if (t < rows && r < k_total) {
                const int src = t + tap * dilation - pad;
                if ((unsigned)src < (unsigned)rows) xv = x[(long long)src * input + c];
            }
            act_panel[local * 16 + local_k] = xv;
            float wv = 0.0f;
            const int o = o0 + local;
            if (o < out_dim && r < k_total) wv = weight[(long long)o * k_total + r];
            wgt_panel[local * 16 + local_k] = wv;
        }
        __syncthreads();
#pragma unroll 1
        for (int kk = 0; kk < 16; ++kk) {
            const float a = act_panel[row_in_tile * 16 + kk];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[i] = __fmaf_rn(a, wgt_panel[(col_group * 8 + i) * 16 + kk], acc[i]);
        }
        __syncthreads();
    }
    const int t_out = t0 + row_in_tile;
    if (t_out < rows) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int o = o0 + col_group * 8 + i;
            if (o < out_dim) {
                float v = acc[i];
                if (bias) {
                    v = __fadd_rn(acc[i], bias[o]);
                    if (residual)
                        v = __fadd_rn(residual[(long long)t_out * out_dim + o], v);
                }
                y[(long long)t_out * out_dim + o] = v;
            }
        }
    }
}

// Transposed conv1d, trim 0. Block (blockIdx.x, blockIdx.y) owns output channel o and one time tile.
// Stages w[c, o, :] (kernel floats, stride out * kernel) into dynamic shared memory, then walks that tile.
// y[t, o] = bias[o] + sum_k sum_c fadd_mul_rn(acc, x[j, c], panel[c, k]), c ascending.
// k starts at (t + pad) % stride and steps by stride. j = (t + pad - k) / stride, skipped outside [0, rows).
// Dynamic shared memory is in * kernel f32, at most 12288. pad = (kernel - stride) / 2.
extern "C" __global__ void conv_transpose_oc_rows_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
    float* __restrict__ out, int rows, int in_dim, int out_dim, int kernel, int stride, int pad,
    int trim) {
#if defined(__HIP__)
#pragma clang fp contract(off)
#endif
    extern __shared__ float panel[];
    const bool stride_ok = stride > 0 && kernel > 0 && kernel >= stride && ((kernel - stride) & 1) == 0;
    const int expect_pad = stride_ok ? (kernel - stride) / 2 : -1;
    const bool trim0 = trim == 0 && stride_ok && pad == expect_pad && kernel - 2 * expect_pad == stride;
    const bool panel_ok = stride_ok && kernel <= 12288 && in_dim > 0 && in_dim <= 12288 / kernel;
    const bool rows_ok = rows > 0 && stride > 0 && rows <= 2147483647 / stride;
    const int out_rows = rows_ok ? rows * stride : 0;
    const bool index_ok = rows_ok && out_rows > 0 && pad >= 0 && out_rows - 1 <= 2147483647 - pad;
    const bool bad = !x || !w || !bias || !out || out == x || out == w || out == bias
        || out_dim <= 0 || !panel_ok || !trim0 || !index_ok
        || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1
        || gridDim.x != (unsigned)out_dim || gridDim.y == 0 || gridDim.z != 1;
    if (bad) {
        __trap();
        return;
    }
    const int o = (int)blockIdx.x;
    for (int c = (int)threadIdx.x; c < in_dim; c += 256) {
        const float* src = w + ((long long)c * out_dim + o) * kernel;
        float* dst = panel + (long long)c * kernel;
        for (int k = 0; k < kernel; ++k) dst[k] = src[k];
    }
    __syncthreads();
    const long long tiles = (long long)gridDim.y;
    const long long chunk = ((long long)out_rows + tiles - 1) / tiles;
    const long long begin = (long long)blockIdx.y * chunk;
    long long end = begin + chunk;
    if (end > out_rows) end = out_rows;
    if (begin < end) {
        for (long long t = begin + (long long)threadIdx.x; t < end; t += 256) {
            float acc = 0.0f;
            const long long tpad = t + pad;
            for (int k = (int)(tpad % (long long)stride); k < kernel; k += stride) {
                const long long j = (tpad - k) / stride;
                if ((unsigned long long)j < (unsigned long long)rows) {
                    const float* xr = x + j * in_dim;
#pragma unroll 1
                    for (int c = 0; c < in_dim; ++c) {
#if defined(__HIP__)
                        acc = acc + xr[c] * panel[(long long)c * kernel + k];
#else
                        acc = fadd_mul_rn(acc, xr[c], panel[(long long)c * kernel + k]);
#endif
                    }
                }
            }
            out[t * out_dim + o] = __fadd_rn(acc, bias[o]);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
// sm75 runtime half LayerNorm (FP16 stored I/O + FP16 weight/bias, F32 math) and LT output finite check.
extern "C" __global__ void q38_layer_norm_fp16(
    const __nv_bfloat16* x,const __nv_bfloat16* weight,const __nv_bfloat16* bias,__nv_bfloat16* y,
    uint32_t rows,uint32_t heads,uint32_t width,
    uint64_t xs0,uint64_t xs1,uint64_t xs2,uint64_t ys0,uint64_t ys1,uint64_t ys2,float eps) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !rows || !heads || !width || uint64_t(gridDim.x)!=uint64_t(rows)*heads ||
       !x || !weight || !bias || !y || !(eps>0)) {__trap();return;}
    uint32_t row=blockIdx.x/heads,head=blockIdx.x%heads;
    x+=uint64_t(row)*xs0+uint64_t(head)*xs1;
    y+=uint64_t(row)*ys0+uint64_t(head)*ys1;
    __shared__ float tmp[8];
    float sum=0;
    for(uint32_t d=threadIdx.x;d<width;d+=256) sum=__fadd_rn(sum,ff_f32_from_f16(x[uint64_t(d)*xs2]));
    float mean=block_sum(sum,tmp)/float(width);
    __syncthreads();
    float variance=0;
    for(uint32_t d=threadIdx.x;d<width;d+=256) {
        float delta=__fsub_rn(ff_f32_from_f16(x[uint64_t(d)*xs2]),mean);
        variance=fadd_mul_rn(variance, delta, delta);
    }
    float inv=rsqrtf(__fadd_rn(block_sum(variance,tmp)/float(width),eps));
    for(uint32_t d=threadIdx.x;d<width;d+=256) {
        float norm=__fmul_rn(__fsub_rn(ff_f32_from_f16(x[uint64_t(d)*xs2]),mean),inv);
        float scaled=__fadd_rn(__fmul_rn(norm,ff_f32_from_f16(weight[d])),ff_f32_from_f16(bias[d]));
        y[uint64_t(d)*ys2]=ff_f16_from_f32<__nv_bfloat16>(scaled);
    }
}

extern "C" __global__ void q38_check_f16_finite(
    const uint16_t* data,uint64_t rows,uint32_t width,uint64_t stride0) {
    if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       !data || !rows || !width || stride0<width) {__trap();return;}
    if(stride0==width && (width & 7u)==0u && (reinterpret_cast<uintptr_t>(data) & 15u)==0u) {
        const uint64_t vec_count=(rows*uint64_t(width))>>3;
        const uint4* vec=reinterpret_cast<const uint4*>(data);
        for(uint64_t v=uint64_t(blockIdx.x)*256+threadIdx.x;v<vec_count;v+=uint64_t(gridDim.x)*256) {
            const uint4 w=vec[v];
            const uint16_t* p=reinterpret_cast<const uint16_t*>(&w);
            #pragma unroll
            for(int j=0;j<8;++j) ff_fp16_word_check(p[j]);
        }
        return;
    }
    const uint64_t count=rows*uint64_t(width);
    for(uint64_t i=uint64_t(blockIdx.x)*256+threadIdx.x;i<count;i+=uint64_t(gridDim.x)*256) {
        const uint64_t row=i/width;
        const uint32_t col=uint32_t(i%width);
        ff_fp16_word_check(data[row*stride0+col]);
    }
}
#endif
