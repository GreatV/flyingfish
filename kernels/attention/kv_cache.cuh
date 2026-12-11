#pragma once
#include "../arch/gpu_compat.cuh"
#include <cstdint>

#define KV_SINK_TOKENS 64
#define KV_RECENT_TOKENS 2048
#define KV_GROUP_TOKENS 128

struct KvCacheView {
  unsigned char *k_code, *v_code;
  float *k_stats, *v_stats;
  __nv_bfloat16 *k_ring, *v_ring;
  int* cursor;
  int capacity, ring;
};
static_assert(sizeof(KvCacheView) == 64, "KV cache ABI");

__device__ __forceinline__ int kv_slot(int pos, int ring) {
  return pos < KV_SINK_TOKENS ? pos : KV_SINK_TOKENS + (pos - KV_SINK_TOKENS) % (ring - KV_SINK_TOKENS);
}
__device__ __forceinline__ int kv_sealed(int committed) {
  return max(0, committed - KV_RECENT_TOKENS) / KV_GROUP_TOKENS * KV_GROUP_TOKENS;
}
__device__ __forceinline__ __nv_bfloat16 kv_load(KvCacheView b, bool is_k,
                                                int h, int pos, int d) {
  if (pos < KV_SINK_TOKENS || pos >= b.cursor[1]) {
    const auto* ring = is_k ? b.k_ring : b.v_ring;
    return ring[((size_t)h * b.ring + kv_slot(pos,b.ring)) * 256 + d];
  }
  const unsigned char code = (is_k ? b.k_code : b.v_code)[((size_t)h*b.capacity+pos)*256+d];
  const float* stats = is_k ? b.k_stats : b.v_stats;
  const size_t i = is_k ? ((size_t)h*((b.capacity+(KV_GROUP_TOKENS-1))/KV_GROUP_TOKENS)+pos/KV_GROUP_TOKENS)*256+d
                       : (size_t)h*b.capacity+pos;
  const float x = fmul_fadd_rn((float)code, stats[2*i+1], stats[2*i]);
  return __float2bfloat16_rn(x);
}

#if ATTENTION_KV_HEADS == 4 && !defined(__HIP__)
__device__ __forceinline__ float kv_k_value(unsigned short word) {
#if __CUDA_ARCH__ < 800
  return __half2float(__ushort_as_half(word));
#else
  return __bfloat162float(__ushort_as_bfloat16(word));
#endif
}
#endif

#if ATTENTION_KV_HEADS == 4
__device__ __forceinline__ float kv_source(KvCacheView b, bool is_k, int h,
                                          int pos, int d, const __nv_bfloat16* full) {
  const int slot = full ? pos : kv_slot(pos,b.ring);
  const int cap = full ? b.capacity : b.ring;
  const auto* source = full ? full : (is_k ? b.k_ring : b.v_ring);
  const auto word = source[((size_t)h*cap+slot)*256+d];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
  const float x = __half2float(__ushort_as_half(__bfloat16_as_ushort(word)));
#else
  const float x = __bfloat162float(word);
#endif
  if (!isfinite(x)) FF_TRAP();
  return x;
}

#if defined(__HIP__)
__device__ __forceinline__ void kv_pack_token(KvCacheView b, bool is_k, int h,
                                             int pos, const __nv_bfloat16* full) {
  float lo=3.402823466e38F,hi=-3.402823466e38F;
  for(int d=0;d<256;++d) {
    const float x=kv_source(b,is_k,h,pos,d,full);
    lo=fminf(lo,x);hi=fmaxf(hi,x);
  }
  const float span=__fsub_rn(hi,lo);
  const float scale=span==0 ? 1.0f : __fdiv_rn(span,255.0f);
  if(!isfinite(scale) || scale<=0) FF_TRAP();
  float* stats=is_k ? b.k_stats : b.v_stats;
  const size_t i=(size_t)h*b.capacity+pos;
  stats[2*i]=lo;stats[2*i+1]=scale;
  auto* codes=is_k ? b.k_code : b.v_code;
  for(int d=0;d<256;++d) {
    const float x=kv_source(b,is_k,h,pos,d,full);
    const unsigned char code=(unsigned char)__float2uint_rn(fminf(255.0f,fmaxf(0.0f,__fdiv_rn(__fsub_rn(x,lo),scale))));
    codes[i*256+d]=code;
  }
}
#else
__device__ __forceinline__ void kv_pack_v_rows(KvCacheView b, int h, int start,
                                               const __nv_bfloat16* full_v) {
  const int lane = threadIdx.x % 32;
  for (int r = threadIdx.x / 32; r < KV_GROUP_TOKENS; r += blockDim.x / 32) {
    const int pos = start + r;
    const size_t row = (size_t)h * b.capacity + pos;
    float values[8], lo = 3.402823466e38F, hi = -3.402823466e38F;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float x = kv_source(b, false, h, pos, lane + 32 * i, full_v);
      values[i] = x;
      lo = fminf(lo, x);
      hi = fmaxf(hi, x);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, offset));
      hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, offset));
    }
    const float span = __fsub_rn(hi, lo);
    const float scale = span == 0 ? 1.0f : __fdiv_rn(span, 255.0f);
    if (!isfinite(scale) || scale <= 0) FF_TRAP();
    if (lane == 0) {
      b.v_stats[2 * row] = lo;
      b.v_stats[2 * row + 1] = scale;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float q = __fdiv_rn(__fsub_rn(values[i], lo), scale);
      b.v_code[row * 256 + lane + 32 * i] =
          (unsigned char)__float2uint_rn(fminf(255.0f, fmaxf(0.0f, q)));
    }
  }
}
#endif

extern "C" __global__
#if !defined(__HIP__)
__launch_bounds__(256, 2)
#endif
void kv_cache_pack(KvCacheView b, const __nv_bfloat16* full_k,
                                           const __nv_bfloat16* full_v,
                                           const int4* meta, int force) {
  if (!full_k && b.cursor[2] && !force) return;
  const int end=full_k ? meta[0].z : meta[0].x;
  if(end < b.cursor[0] || end > b.capacity) FF_TRAP();
  const int start=b.cursor[1]+blockIdx.x*KV_GROUP_TOKENS;
  if(start>=kv_sealed(end)) return;
  const int h=blockIdx.y,d=threadIdx.x;
  {
    float lo=3.402823466e38F,hi=-3.402823466e38F;
#if !defined(__HIP__)
    constexpr int shared_pairs = 16;
    __shared__ uint32_t first_pairs[shared_pairs][256];
    uint32_t pairs[KV_GROUP_TOKENS/2 - shared_pairs];
    const auto* source = full_k ? full_k : b.k_ring;
    const int pitch = full_k ? b.capacity : b.ring;
    #pragma unroll
    for (int i=0; i<KV_GROUP_TOKENS/2; ++i) {
      uint32_t pair = 0;
      #pragma unroll
      for (int j=0; j<2; ++j) {
        const int pos = start + 2*i + j;
        const int slot = full_k ? pos : kv_slot(pos,b.ring);
        const unsigned short word = __bfloat16_as_ushort(source[((size_t)h*pitch+slot)*256+d]);
        const float x = kv_k_value(word);
        if (!isfinite(x)) FF_TRAP();
        lo=fminf(lo,x); hi=fmaxf(hi,x);
        pair |= uint32_t(word) << (16*j);
      }
      if (i < shared_pairs) first_pairs[i][d] = pair;
      else pairs[i - shared_pairs] = pair;
    }
#else
    for(int r=0;r<KV_GROUP_TOKENS;++r) {
      const float x=kv_source(b,true,h,start+r,d,full_k);
      lo=fminf(lo,x);hi=fmaxf(hi,x);
    }
#endif
    const float span=__fsub_rn(hi,lo),scale=span==0 ? 1.0f : __fdiv_rn(span,255.0f);
    if(!isfinite(scale) || scale<=0) FF_TRAP();
    const size_t i=((size_t)h*((b.capacity+(KV_GROUP_TOKENS-1))/KV_GROUP_TOKENS)+start/KV_GROUP_TOKENS)*256+d;
    b.k_stats[2*i]=lo;b.k_stats[2*i+1]=scale;
    #pragma unroll
    for(int r=0;r<KV_GROUP_TOKENS;++r) {
#if !defined(__HIP__)
      const uint32_t pair = r/2 < shared_pairs ? first_pairs[r/2][d] : pairs[r/2 - shared_pairs];
      const float x=kv_k_value(static_cast<unsigned short>(pair >> (16*(r&1))));
#else
      const float x=kv_source(b,true,h,start+r,d,full_k);
#endif
      b.k_code[((size_t)h*b.capacity+start+r)*256+d]=(unsigned char)__float2uint_rn(fminf(255.0f,fmaxf(0.0f,__fdiv_rn(__fsub_rn(x,lo),scale))));
    }
  }
#if defined(__HIP__)
  if(d<KV_GROUP_TOKENS) kv_pack_token(b,false,h,start+d,full_v);
#else
  kv_pack_v_rows(b, h, start, full_v);
#endif
}

extern "C" __global__ void kv_cache_tail(KvCacheView b, const __nv_bfloat16* full_k,
                                           const __nv_bfloat16* full_v,const int4* meta) {
  const int prefix = meta[0].x, end = meta[0].z;
  if (prefix < 0 || end < prefix || end > b.capacity) FF_TRAP();
  const int sink = max(0, min(end, KV_SINK_TOKENS) - prefix);
  const int first = max(prefix, max(KV_SINK_TOKENS, kv_sealed(end)));
  const int rows = sink + max(0, end - first);
  const size_t elements = (size_t)4 * rows * 256;
  if (elements > (size_t)gridDim.x * blockDim.x) FF_TRAP();
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  const int d = i % 256, row = (i / 256) % rows, h = i / (256 * rows);
  const int pos = row < sink ? prefix + row : first + (row - sink);
  const size_t src = ((size_t)h * b.capacity + pos) * 256 + d;
  const size_t dst = ((size_t)h * b.ring + kv_slot(pos, b.ring)) * 256 + d;
  b.k_ring[dst] = full_k[src];
  b.v_ring[dst] = full_v[src];
}

extern "C" __global__ void kv_cache_cursor(KvCacheView b,const int4* meta,int mode) {
  if(mode==1) {if(b.cursor[0]!=meta[0].x) FF_TRAP();b.cursor[2]=1;return;}
  if(mode==0 && b.cursor[2]) return;
  const int end=mode==3 ? meta[0].z : meta[0].x;
  b.cursor[0]=end;b.cursor[1]=kv_sealed(end);b.cursor[2]=0;b.cursor[3]=0;
}

extern "C" __global__ void kv_cache_dequant(KvCacheView b,__nv_bfloat16* k,
                                              __nv_bfloat16* v,const int4* meta) {
  const size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  const int end=meta[0].x;
  if(i>=(size_t)4*end*256) return;
  const int d=i%256,pos=(i/256)%end,h=i/(256*end);
  const size_t dest=((size_t)h*b.capacity+pos)*256+d;
  k[dest]=kv_load(b,true,h,pos,d);v[dest]=kv_load(b,false,h,pos,d);
}
#endif
