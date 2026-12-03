extern "C" __global__ void rmsnorm_rotary_gqa(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* qw, const __nv_bfloat16* kw, const __nv_bfloat16* table,
    __nv_bfloat16* qo, __nv_bfloat16* ko, __nv_bfloat16* vo,
    int q_heads, int kv_heads, int dim, float eps) {
  extern __shared__ __align__(16) unsigned char storage[];
  auto* normalized = reinterpret_cast<__nv_bfloat16*>(storage);
  const int row = blockIdx.x, head = blockIdx.y;
  const bool query = head < q_heads;
  const int h = query ? head : head - q_heads;
  const size_t src = (size_t(row) * (query ? q_heads : kv_heads) + h) * dim;
  const size_t dst = query ? src : (size_t(h) * gridDim.x + row) * dim;
  const auto* x = (query ? q : k) + src;
  const auto* w = query ? qw : kw;
  if ((dim & 7) == 0) rmsnorm_row<8, true>(x, w, normalized, dim, eps);
  else rmsnorm_row<1, true>(x, w, normalized, dim, eps);
  __syncthreads();
  auto* y = (query ? qo : ko) + dst;
  const auto* t = table + size_t(row) * dim;
  for (int i = threadIdx.x; i < dim / 2; i += blockDim.x) {
    const int j = i + dim / 2;
    rotary_pair(normalized[i], normalized[j], t[i], t[j], y + i, y + j);
    if (!query) { vo[dst + i] = v[src + i]; vo[dst + j] = v[src + j]; }
  }
}
