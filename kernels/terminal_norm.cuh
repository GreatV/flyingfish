// One CTA rounds its normalized row to physical half in shared memory.
extern "C" __global__ __launch_bounds__(768) void terminal_norm_to_f32(
    void* input, const void* update, const __nv_bfloat16* gate, const unsigned* gate_index,
    unsigned long long gate_stride, unsigned gate_entries, const __nv_bfloat16* w,
    float* dst, const __nv_bfloat16* shift, const __nv_bfloat16* scale,
    const unsigned* index, unsigned long long stride, unsigned entries, int dim, float eps,
    int first, int wide) {
  extern __shared__ __align__(16) unsigned char storage[];
  auto* rounded = reinterpret_cast<__nv_bfloat16*>(storage);
  const int row = blockIdx.x;
  const size_t off = size_t(row) * dim;
  const unsigned p = index[row];
  if (p >= entries) { __trap(); return; }
  shift += size_t(p) * stride;
  scale += size_t(p) * stride;
  if (gate) {
    const unsigned pg = gate_index[row];
    if (pg >= gate_entries) { __trap(); return; }
    gate += size_t(pg) * gate_stride;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
  if (wide) {
    auto* x = static_cast<float*>(input) + off;
    if (gate) gated_add_rms_f32_row(x, static_cast<const float*>(update) + off, gate, w,
                                    rounded, shift, scale, dim, eps);
    else rms_f32_row<1>(x, w, rounded, dim, eps, shift, scale);
  } else
#endif
  {
    auto* x = static_cast<__nv_bfloat16*>(input) + off;
    if (gate) gated_add_rmsnorm_row<8, true>(x, static_cast<const __nv_bfloat16*>(update) + off,
                                             gate, w, rounded, shift, scale, dim, eps);
    else rmsnorm_row<8, false, true, true>(x, w, rounded, dim, eps, shift, scale);
  }
  __syncthreads();
  if (row < first) return;
  for (int i = threadIdx.x * 2; i < dim; i += blockDim.x * 2) {
    *reinterpret_cast<float2*>(dst + size_t(row - first) * dim + i) =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rounded + i));
  }
}
