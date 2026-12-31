#include "../arch/gpu_compat.cuh"
#include "../arch/sm75_f16.cuh"
#include <stdint.h>
#include <math.h>

__device__ static float triangle_dot(const float* a, const float* b) {
    return __fmaf_rn(a[2], b[2], __fmaf_rn(a[0], b[0], __fmul_rn(a[1], b[1])));
}

__device__ static bool triangle_axis_overlap(const float p[3][3], const float* axis) {
    float lo = triangle_dot(p[0], axis), hi = lo;
    for (int vertex = 1; vertex < 3; ++vertex) {
        const float value = triangle_dot(p[vertex], axis);
        lo = fminf(lo, value); hi = fmaxf(hi, value);
    }
    const float radius = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(fabsf(axis[0]), fabsf(axis[1])), fabsf(axis[2])));
    return lo <= radius && hi >= -radius;
}

__device__ static bool triangle_box_overlap(const float vertices[3][3], int x, int y, int z) {
    const float center[3] = {float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f};
    float p[3][3], edges[3][3];
    for (int i = 0; i < 3; ++i) for (int a = 0; a < 3; ++a) {
        p[i][a] = __fsub_rn(vertices[i][a], center[a]);
    }
    for (int i = 0; i < 3; ++i) for (int a = 0; a < 3; ++a)
        edges[i][a] = __fsub_rn(p[(i + 1) % 3][a], p[i][a]);
    for (int a = 0; a < 3; ++a) {
        const float lo = fminf(p[0][a], fminf(p[1][a], p[2][a]));
        const float hi = fmaxf(p[0][a], fmaxf(p[1][a], p[2][a]));
        if (lo > 0.5f || hi < -0.5f) return false;
    }
    for (int edge = 0; edge < 3; ++edge) for (int a = 0; a < 3; ++a) {
        float axis[3] = {0, 0, 0};
        axis[(a + 1) % 3] = edges[edge][(a + 2) % 3];
        axis[(a + 2) % 3] = -edges[edge][(a + 1) % 3];
        if (!triangle_axis_overlap(p, axis)) return false;
    }
    float normal[3];
    for (int a = 0; a < 3; ++a) normal[a] = __fmaf_rn(
        edges[0][(a + 1) % 3], edges[1][(a + 2) % 3],
        -__fmul_rn(edges[0][(a + 2) % 3], edges[1][(a + 1) % 3]));
    const float radius = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(fabsf(normal[0]), fabsf(normal[1])), fabsf(normal[2])));
    return fabsf(triangle_dot(p[0], normal)) <= radius;
}

template<bool EMIT>
__device__ static void triangle_box_list(const float* vertices, const int* faces,
    unsigned first, unsigned count, unsigned resolution, unsigned long long* counts,
    const unsigned long long* offsets, unsigned long long base, unsigned long long capacity,
    unsigned long long* keys, unsigned* owners) {
    const unsigned local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    const unsigned face = first + local;
    float points[3][3]; int lower[3], upper[3];
    for (int vertex = 0; vertex < 3; ++vertex) for (int axis = 0; axis < 3; ++axis)
        points[vertex][axis] = vertices[(unsigned long long)faces[3ull * face + vertex] * 3 + axis];
    for (int axis = 0; axis < 3; ++axis) {
        lower[axis] = max(0, (int)floorf(fminf(points[0][axis], fminf(points[1][axis], points[2][axis]))));
        upper[axis] = min(int(resolution) - 1, (int)floorf(fmaxf(points[0][axis], fmaxf(points[1][axis], points[2][axis]))));
    }
    unsigned long long found = 0;
    for (int x = lower[0]; x <= upper[0]; ++x)
        for (int y = lower[1]; y <= upper[1]; ++y)
            for (int z = lower[2]; z <= upper[2]; ++z) {
                if (!triangle_box_overlap(points, x, y, z)) continue;
                if (EMIT) {
                    const unsigned long long at = offsets[face] - base + found;
                    if (at >= capacity) { __trap(); return; }
                    keys[at] = (uint64_t(x) << 42) | (uint64_t(y) << 21) | unsigned(z);
                    owners[at] = face;
                }
                ++found;
            }
    if (!EMIT) counts[face] = found;
    else if (found != counts[face]) { __trap(); }
}

extern "C" __global__ void triangle_box_count(const float* vertices, const int* faces,
    unsigned count, unsigned resolution, unsigned long long* counts) {
    triangle_box_list<false>(vertices, faces, 0, count, resolution, counts, nullptr, 0, 0, nullptr, nullptr);
}

extern "C" __global__ void triangle_box_emit(const float* vertices, const int* faces,
    unsigned first, unsigned count, unsigned resolution, unsigned long long* counts,
    const unsigned long long* offsets, unsigned long long base, unsigned long long capacity,
    unsigned long long* keys, unsigned* owners) {
    triangle_box_list<true>(vertices, faces, first, count, resolution, counts, offsets, base, capacity, keys, owners);
}

// NHWC 2D im2col: [height, width, channels] -> [out_y_count * out_w, channels * kh * kw] in (c, ky, kx) order.
// `mask` may be null; when non-null, rows with mask[in_y] == 0 read zero.
extern "C" __global__ void masked_strided_patch_bf16(
    const __nv_bfloat16* input, const uint8_t* mask, __nv_bfloat16* output,
    uint32_t height, uint32_t width, uint32_t channels,
    uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw,
    uint32_t pad_top, uint32_t pad_bottom, uint32_t pad_left, uint32_t pad_right,
    uint32_t out_y_start, uint32_t out_y_count) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !input || !output || input == output ||
        !height || !width || !channels || !kh || !kw || !sh || !sw || !out_y_count) {
        __trap(); return;
    }
    const uint64_t padded_h = uint64_t(height) + pad_top + pad_bottom;
    const uint64_t padded_w = uint64_t(width) + pad_left + pad_right;
    if (padded_h < kh || padded_w < kw) { __trap(); return; }
    const uint32_t out_h = uint32_t((padded_h - kh) / sh + 1);
    const uint32_t out_w = uint32_t((padded_w - kw) / sw + 1);
    if (uint64_t(out_y_start) + out_y_count > out_h) { __trap(); return; }
    const uint32_t k_area = kh * kw;
    const uint32_t row_width = channels * k_area;
    const uint64_t count = uint64_t(out_y_count) * out_w * row_width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t row = i / row_width;
        const uint32_t k = uint32_t(i % row_width);
        const uint32_t c = k / k_area;
        const uint32_t rem = k % k_area;
        const uint32_t ky = rem / kw;
        const uint32_t kx = rem % kw;
        const uint32_t oy = out_y_start + uint32_t(row / out_w);
        const uint32_t ox = uint32_t(row % out_w);
        const int in_y = int(oy * sh + ky) - int(pad_top);
        const int in_x = int(ox * sw + kx) - int(pad_left);
        const bool valid = in_y >= 0 && in_y < int(height) &&
                           in_x >= 0 && in_x < int(width) &&
                           (!mask || mask[in_y]);
        output[i] = valid
            ? input[(uint64_t(in_y) * width + uint64_t(in_x)) * channels + c]
            : __float2bfloat16_rn(0.0f);
    }
}

// mode 0: ReLU; mode 1: SiLU; mode 2: GLU; mode 3: softplus.
template<typename T>
__device__ __forceinline__ void activation(
    const T* input, T* output, uint32_t rows, uint32_t width, int mode) {
    if (blockDim.x != 256 || !input || !output || !rows || !width || mode < 0 || mode > 3) {
        __trap(); return;
    }
    const uint64_t count = uint64_t(rows) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t offset = mode == 2 ? i / width * (2 * width) + i % width : i;
        const float x = float(input[offset]);
        const float gate = mode == 2 ? float(input[offset + width]) : x;
        const float y = mode == 0 ? fmaxf(x, 0.0f) : mode == 3 ?
            (x > 20.0f ? x : log1pf(expf(x))) : x / (1.0f + expf(-gate));
        output[i] = ff_f32_to_half<T>(y);
    }
}
extern "C" __global__ void activation_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output, uint32_t rows, uint32_t width, int mode) {
    activation(input,output,rows,width,mode);
}

// Native weights[channel,1,kernel]; BF16 input/output[time,channel], zero left padding.
extern "C" __global__ void causal_depthwise_conv_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* weight, __nv_bfloat16* output,
    uint32_t rows, uint32_t channels, uint32_t kernel) {
    if (blockDim.x != 256 || !input || !weight || !output || input == output ||
        !rows || !channels || !kernel) { __trap(); return; }
    const uint64_t count = uint64_t(rows) * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t row = i / channels, c = i % channels;
        float sum = 0.0f;
        for (uint32_t k = 0; k < kernel; ++k) {
            const int t = int(row) + int(k) - int(kernel) + 1;
            if (t >= 0) sum = __fmaf_rn(__bfloat162float(input[uint64_t(t) * channels + c]),
                __bfloat162float(weight[uint64_t(c) * kernel + k]), sum);
        }
        output[i] = __float2bfloat16_rn(sum);
    }
}

__device__ __forceinline__ bool vision_flat_launch() {
    return blockDim.x == 256 && blockDim.y == 1 && blockDim.z == 1 &&
           gridDim.y == 1 && gridDim.z == 1;
}

__device__ __forceinline__ __nv_bfloat16 checked_vision_half(float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        const __nv_bfloat16 rounded = ff_f16_from_f32<__nv_bfloat16>(value);
        if (!isfinite(value) || !isfinite(ff_f32_from_f16(rounded))) __trap();
#else
        const __nv_bfloat16 rounded = __float2bfloat16_rn(value);
        if (!isfinite(value) || !isfinite(__bfloat162float(rounded))) __trap();
#endif
    return rounded;
}

struct __align__(4) VisionHalfPair { __nv_bfloat16 x, y; };

extern "C" __global__ void bias_place_half(const float* src, const float* bias, __nv_bfloat16* dst,
        uint32_t width, uint32_t rows, uint32_t prefix, uint32_t first, uint32_t second) {
    const uint64_t pairs = (uint64_t(width) + 1) / 2;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < uint64_t(rows) * pairs;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t row = i / pairs, col = 2 * (i % pairs);
        const float* x = src + uint64_t(row) * width + col;
        auto* y = dst + (row < prefix ? uint64_t(first) + row : uint64_t(second) + row - prefix) * width + col;
        const auto convert = [](float v, float b) {
            return checked_vision_half(__fmul_rn(__fadd_rn(__fadd_rn(v, b), 0.f), 1.f));
        };
        if (col + 1 < width && ((uintptr_t(x) | uintptr_t(bias + col)) & 7) == 0 && (uintptr_t(y) & 3) == 0) {
            const float2 v = *reinterpret_cast<const float2*>(x);
            const float2 b = *reinterpret_cast<const float2*>(bias + col);
            *reinterpret_cast<VisionHalfPair*>(y) = {convert(v.x, b.x), convert(v.y, b.y)};
        } else {
            y[0] = convert(x[0], bias[col]);
            if (col + 1 < width) y[1] = convert(x[1], bias[col + 1]);
        }
    }
}

extern "C" __global__ void vision_affine_cast_bf16(
    const float* input, __nv_bfloat16* output, uint64_t count, float shift, float scale) {
    if (!vision_flat_launch() || !input || !output || !count ||
        !isfinite(shift) || !isfinite(scale)) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const float value = __fmul_rn(__fadd_rn(input[i], shift), scale);
        output[i] = checked_vision_half(value);
    }
}

// Input [3, allocated_frames, pixels], output [frames * pixels, 3].
template<typename T>
__device__ __forceinline__ void planar_to_rgb_u8(
    const T* input, uint8_t* output, uint64_t allocated_frames, uint64_t frames,
    uint64_t pixels, float mean0, float mean1, float mean2, float std0, float std1, float std2) {
    if (!vision_flat_launch() || !input || !output || !frames || frames > allocated_frames || !pixels ||
        !isfinite(mean0) || !isfinite(mean1) || !isfinite(mean2) ||
        !isfinite(std0) || !isfinite(std1) || !isfinite(std2)) { __trap(); return; }
    const float mean[3] = {mean0, mean1, mean2}, scale[3] = {std0, std1, std2};
    const uint64_t plane = allocated_frames * pixels, count = frames * pixels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        #pragma unroll
        for (uint32_t c = 0; c < 3; ++c) {
            const float value = fmul_fadd_rn(float(input[uint64_t(c) * plane + i]), scale[c], mean[c]);
            const float clamped = fminf(1.0f, fmaxf(0.0f, value));
            output[3 * i + c] = isnan(value) ? 0 : uint8_t(__float2uint_rn(__fmul_rn(clamped, 255.0f)));
        }
    }
}

extern "C" __global__ void planar_f32_to_rgb_u8(
    const float* input, uint8_t* output, uint64_t allocated_frames, uint64_t frames,
    uint64_t pixels, float mean0, float mean1, float mean2, float std0, float std1, float std2) {
    planar_to_rgb_u8(input, output, allocated_frames, frames, pixels, mean0, mean1, mean2, std0, std1, std2);
}

extern "C" __global__ void planar_bf16_to_rgb_u8(
    const __nv_bfloat16* input, uint8_t* output, uint64_t allocated_frames, uint64_t frames,
    uint64_t pixels, float mean0, float mean1, float mean2, float std0, float std1, float std2) {
    planar_to_rgb_u8(input, output, allocated_frames, frames, pixels, mean0, mean1, mean2, std0, std1, std2);
}

extern "C" __global__ void vision_clamp_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output, uint64_t count,
    const __nv_bfloat16* lower, const __nv_bfloat16* upper) {
    if (!vision_flat_launch() || !input || !output || !count || !lower || !upper) { __trap(); return; }
    const float lo = __bfloat162float(*lower), hi = __bfloat162float(*upper);
    if (!isfinite(lo) || !isfinite(hi) || lo > hi) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const float value = __bfloat162float(input[i]);
        if (!isfinite(value)) { __trap(); return; }
        output[i] = __float2bfloat16_rn(fminf(hi, fmaxf(lo, value)));
    }
}

// The two axis embeddings add in BF16 before the patch residual addition.
extern "C" __global__ void vision_axis_position_add_bf16(
    const __nv_bfloat16* patches, const __nv_bfloat16* table, __nv_bfloat16* output,
    uint32_t grid_h, uint32_t grid_w, uint32_t width, uint32_t positions,
    uint64_t axis_stride, uint64_t position_stride) {
    if (!vision_flat_launch() || !patches || !table || !output || !grid_h || !grid_w ||
        !width || grid_h > positions || grid_w > positions ||
        !((axis_stride == uint64_t(positions) * width && position_stride == width) ||
          (axis_stride == width && position_stride == 2 * uint64_t(width)))) { __trap(); return; }
    const uint64_t count = uint64_t(grid_h) * grid_w * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t row = i / width, column = i % width;
        const __nv_bfloat16 position = __hadd(table[(row % grid_w) * position_stride + column],
            table[axis_stride + row / grid_w * position_stride + column]);
        output[i] = __hadd(patches[i], position);
    }
}

// Spatial mean rounds to BF16 before F32 scale and optional F32 standardization.
extern "C" __global__ void vision_spatial_mean_scale_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    const __nv_bfloat16* bias, const __nv_bfloat16* multiplier,
    uint32_t grid_h, uint32_t grid_w, uint32_t width, uint32_t merge, float scale) {
    if (!vision_flat_launch() || !input || !output || !grid_h || !grid_w || !width || !merge ||
        grid_h % merge || grid_w % merge || bool(bias) != bool(multiplier) || !isfinite(scale)) { __trap(); return; }
    const uint64_t columns = grid_w / merge, rows = grid_h / merge;
    const float weight = 1.0f / (float(merge) * float(merge));
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < rows * columns * width;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t group = i / width, channel = i % width;
        const uint64_t first = (group / columns * merge * grid_w + group % columns * merge) * width + channel;
        float sum = 0.0f;
        for (uint32_t y = 0; y < merge; ++y)
            for (uint32_t x = 0; x < merge; ++x)
                sum = __fmaf_rn(weight, __bfloat162float(input[first + (uint64_t(y) * grid_w + x) * width]), sum);
        float value = __fmul_rn(__bfloat162float(__float2bfloat16_rn(sum)), scale);
        if (bias) value = __fmul_rn(__fsub_rn(value, __bfloat162float(bias[channel])),
            __bfloat162float(multiplier[channel]));
        output[i] = __float2bfloat16_rn(value);
    }
}

// NaViT pack `[channels, side, rows*side]` (order c, ky, patch, kx) -> per-patch rows
// `[rows, channels*side*side]` in (c, ky, kx) order, rounding each value to BF16.
template<typename T>
__device__ __forceinline__ void patch_rows(
    const float* input, T* output,
    uint32_t rows, uint32_t channels, uint32_t side) {
    if (!vision_flat_launch() || !input || !output || !rows || !channels || !side) { __trap(); return; }
    uint32_t width = channels * side * side;
    uint64_t count = uint64_t(rows) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        uint32_t patch = i / width, j = i % width;
        uint32_t c = j / (side * side), r = j % (side * side), ky = r / side, kx = r % side;
        uint64_t src = (uint64_t(c * side + ky)) * rows * side + uint64_t(patch) * side + kx;
        float x = input[src];
        T y = T(x);
        if (!isfinite(x) || !isfinite(float(y))) { __trap(); return; }
        output[i] = y;
    }
}

extern "C" __global__ void vision_patch_rows(const float* input, __nv_bfloat16* output,
    uint32_t rows, uint32_t channels, uint32_t side) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    if (!vision_flat_launch() || !input || !output || !rows || !channels || !side) { __trap(); return; }
    const uint64_t patch_area = uint64_t(side) * side;
    const uint64_t patch_width = uint64_t(channels) * patch_area;
    const uint64_t count = uint64_t(rows) * patch_width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t patch = i / patch_width;
        const uint64_t rem = i % patch_width;
        const uint64_t c = rem / patch_area;
        const uint64_t inner = rem % patch_area;
        const uint64_t ky = inner / side;
        const uint64_t kx = inner % side;
        const uint64_t src = ((c * side + ky) * rows + patch) * side + kx;
        output[i] = ff_f16_from_f32<__nv_bfloat16>(input[src]);
    }
#else
    patch_rows(input, output, rows, channels, side);
#endif
}
extern "C" __global__ void vision_patch_rows_f32(const float* input, float* output,
    uint32_t rows, uint32_t channels, uint32_t side) {
    patch_rows(input, output, rows, channels, side);
}

// Three token-major `[rows, hq*d]` projections -> head-major Q, padded head-major K and V.
// K and V both land at the image's padded key offsets; Q stays at the real-row offsets.
extern "C" __global__ void vision_pack_split(
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    uint32_t rows, uint32_t padded, uint32_t first, uint32_t key_first, uint32_t n,
    uint32_t hidden, uint32_t hq, uint32_t d) {
    if (!vision_flat_launch() || !q_in || !k_in || !v_in || !q || !k || !v || !n ||
        !hidden || !hq || !d || hidden != hq * d ||
        uint64_t(first) + n > rows || uint64_t(key_first) + n > padded) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(n) * hidden;
         i += uint64_t(gridDim.x) * 256) {
        uint32_t r = i / hidden, head = (i % hidden) / d, j = i % d;
        uint64_t src = uint64_t(first + r) * hidden + head * d + j;
        q[(uint64_t(head) * rows + first + r) * d + j] = q_in[src];
        k[(uint64_t(head) * padded + key_first + r) * d + j] = k_in[src];
        v[(uint64_t(head) * padded + key_first + r) * d + j] = v_in[src];
    }
}

// Row gather: gathered[r] = input[indices[r]] over `width`-wide rows.
template <typename T>
__device__ __forceinline__ void vision_row_gather_rows(
    const T* input, const int32_t* indices, T* gathered,
    uint32_t rows, uint32_t in_rows, uint32_t width) {
    if (!vision_flat_launch() || !input || !indices || !gathered || !rows || !width) { __trap(); return; }
    uint64_t count = uint64_t(rows) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        int32_t source = indices[i / width];
        if (source < 0 || uint32_t(source) >= in_rows) { __trap(); return; }
        gathered[i] = input[uint64_t(source) * width + i % width];
    }
}

extern "C" __global__ void vision_row_gather(
    const __nv_bfloat16* input, const int32_t* indices, __nv_bfloat16* gathered,
    uint32_t rows, uint32_t in_rows, uint32_t width) {
    vision_row_gather_rows(input, indices, gathered, rows, in_rows, width);
}

extern "C" __global__ void vision_row_gather_f32(
    const float* input, const int32_t* indices, float* gathered,
    uint32_t rows, uint32_t in_rows, uint32_t width) {
    vision_row_gather_rows(input, indices, gathered, rows, in_rows, width);
}

extern "C" __global__ void bias_row_place_f32(
    const float* src, const float* bias, float* dst, const int32_t* row,
    uint32_t width, uint32_t rows) {
    if (!vision_flat_launch() || !src || !bias || !dst || !row || !width || !rows) { __trap(); return; }
    const int32_t r = *row;
    if (r < 0 || uint32_t(r) >= rows) { __trap(); return; }
    const uint64_t start = uint64_t(uint32_t(r)) * width;
    for (uint64_t c = uint64_t(blockIdx.x) * 256 + threadIdx.x; c < width; c += uint64_t(gridDim.x) * 256)
        dst[start + c] = __fadd_rn(src[c], bias[c]);
}

// Mean of each consecutive `k`-row group over `width` stored half columns: f32 sum, one half round.
extern "C" __global__ void vision_mean_rows(
    const __nv_bfloat16* input, __nv_bfloat16* out, uint32_t rows, uint32_t width, uint32_t k) {
    if (!vision_flat_launch() || !input || !out || !rows || !width || !k || rows % k) { __trap(); return; }
    uint64_t count = uint64_t(rows / k) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        uint64_t group = i / width, column = i % width;
        float sum = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        for (uint32_t j = 0; j < k; ++j) sum += ff_f32_from_f16(input[(group * k + j) * width + column]);
        out[i] = ff_f16_from_f32<__nv_bfloat16>(sum / float(k));
#else
        for (uint32_t j = 0; j < k; ++j) sum += __bfloat162float(input[(group * k + j) * width + column]);
        out[i] = __float2bfloat16_rn(sum / float(k));
#endif
    }
}

// Learned nearest-bucket position add: output[i] = patches[i] + table[indices[row] * width + column].
extern "C" __global__ void vision_bucket_position_add(
    const __nv_bfloat16* table, const int32_t* indices, const __nv_bfloat16* patches,
    __nv_bfloat16* output, uint32_t rows, uint32_t table_rows, uint32_t width) {
    if (!vision_flat_launch() || !table || !indices || !patches || !output || !rows || !width) { __trap(); return; }
    uint64_t count = uint64_t(rows) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        int32_t index = indices[i / width];
        if (index < 0 || uint32_t(index) >= table_rows) { __trap(); return; }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        output[i] = ff_hadd(patches[i], table[uint64_t(index) * width + i % width]);
#else
        output[i] = __hadd(patches[i], table[uint64_t(index) * width + i % width]);
#endif
    }
}

template<typename T>
__device__ __forceinline__ void vision_upcast(
    const T* input, float* output, uint32_t count) {
    if (!vision_flat_launch() || !input || !output || !count) { __trap(); return; }
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        output[i] = float(input[i]);
    }
}
extern "C" __global__ void vision_upcast_f32(
    const __nv_bfloat16* input, float* output, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    if (!vision_flat_launch() || !input || !output || !count) { __trap(); return; }
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        output[i] = ff_f32_from_f16(input[i]);
    }
#else
    vision_upcast(input, output, count);
#endif
}

extern "C" __global__ void bf16_words_to_f32(const __nv_bfloat16* input, float* output, uint32_t count) {
    vision_upcast(input, output, count);
}

extern "C" __global__ void vision_bias_f32(
    const float* input, const float* bias, float* output, uint32_t rows, uint32_t width) {
    if (!vision_flat_launch() || !input || !bias || !output || !rows || !width) { __trap(); return; }
    uint32_t count = rows * width;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        output[i] = __fadd_rn(input[i], bias[i % width]);
    }
}

extern "C" __global__ void vision_bias_gelu_f32(
    const float* input, const float* bias, float* output, uint32_t rows, uint32_t width) {
    if (!vision_flat_launch() || !input || !output || !rows || !width) { __trap(); return; }
    uint32_t count = rows * width;
    const float scale = 0.70710678118654752440f;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        float x = bias ? __fadd_rn(input[i], bias[i % width]) : input[i];
        output[i] = __fmul_rn(0.5f * x, __fadd_rn(1.0f, erff(__fmul_rn(x, scale))));
    }
}

extern "C" __global__ void vision_bias_quick_gelu_f32(
    const float* input, const float* bias, float* output, uint32_t rows, uint32_t width) {
    if (!vision_flat_launch() || !input || !output || !rows || !width) { __trap(); return; }
    uint32_t count = rows * width;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        float x = bias ? __fadd_rn(input[i], bias[i % width]) : input[i];
        float sigmoid = __fdividef(1.0f, __fadd_rn(1.0f, expf(-__fmul_rn(1.702f, x))));
        output[i] = __fmul_rn(x, sigmoid);
    }
}

constexpr uint32_t kResidualRmsThreads = 256;
constexpr uint32_t kResidualRmsMaxPerThread = 8;

__device__ __forceinline__ float vision_rms_rstd(float sum, uint32_t width, float eps) {
    __shared__ float partial[8];
    for (int delta = 16; delta; delta >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(FF_WARP_MASK, sum, delta));
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = threadIdx.x < 8 ? partial[threadIdx.x] : 0.0f;
        for (int delta = 16; delta; delta >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(FF_WARP_MASK, sum, delta));
        if (threadIdx.x == 0) partial[0] = rsqrtf(__fadd_rn(sum / float(width), eps));
    }
    __syncthreads();
    return partial[0];
}

// One FP32 RMS normalization per row times scale[i * scale_stride] (stride 0: one scalar, 1: per element).
// output_f32 and output_bf16 are each skipped when null. At least one is required.
template<typename T>
__device__ __forceinline__ void vision_rms_scale(
    const T* input, const float* scale, uint32_t scale_stride, float* output_f32,
    __nv_bfloat16* output_bf16, uint32_t width, float eps) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !input || !scale || scale_stride > 1 ||
        (!output_f32 && !output_bf16) || !width || !(eps > 0.0f)) { __trap(); return; }
    uint32_t row = blockIdx.x;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += 256) {
        float x = float(input[uint64_t(row) * width + i]);
        sum = fadd_mul_rn(sum, x, x);
    }
    float rstd = vision_rms_rstd(sum, width, eps);
    for (uint32_t i = threadIdx.x; i < width; i += 256) {
        float normalized = __fmul_rn(float(input[uint64_t(row) * width + i]), rstd);
        float scaled = __fmul_rn(normalized, scale[i * scale_stride]);
        if (output_f32) output_f32[uint64_t(row) * width + i] = scaled;
        if (output_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
            output_bf16[uint64_t(row) * width + i] = ff_f16_from_f32<__nv_bfloat16>(scaled);
#else
            output_bf16[uint64_t(row) * width + i] = __float2bfloat16_rn(scaled);
#endif
        }
    }
}

extern "C" __global__ void vision_rms_scale_f32(
    const float* input, const float* scale, uint32_t scale_stride, float* output_f32,
    __nv_bfloat16* output_bf16, uint32_t width, float eps) {
    vision_rms_scale(input, scale, scale_stride, output_f32, output_bf16, width, eps);
}

// Fuses residual[i] += f32(delta[i]) * res_scale[i % width] and RMSNorm(residual, norm_scale).
// Requires blockDim.x == 256 and width <= 2048; output_f32/output_bf16 are skipped when null.
extern "C" __global__ __launch_bounds__(256, 6) void scaled_residual_rms_f32(
    float* residual, const __nv_bfloat16* __restrict__ delta,
    const float* __restrict__ res_scale, const float* __restrict__ norm_scale,
    float* output_f32, __nv_bfloat16* output_bf16, uint32_t width, float eps) {
    if (blockDim.x != kResidualRmsThreads || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !residual || !delta || !res_scale || !norm_scale ||
        (!output_f32 && !output_bf16) || !width ||
        width > kResidualRmsThreads * kResidualRmsMaxPerThread || !(eps > 0.0f)) {
        __trap();
        return;
    }
    const uint64_t row_off = uint64_t(blockIdx.x) * width;
    float r[kResidualRmsMaxPerThread];
    float sum = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kResidualRmsMaxPerThread; ++k) {
        const uint32_t i = threadIdx.x + k * kResidualRmsThreads;
        if (i < width) {
            const uint64_t idx = row_off + i;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
            const float x = fadd_mul_rn(residual[idx], ff_f32_from_f16(delta[idx]), res_scale[i]);
#else
            const float x = fadd_mul_rn(residual[idx], __bfloat162float(delta[idx]), res_scale[i]);
#endif
            residual[idx] = x;
            r[k] = x;
            sum = fadd_mul_rn(sum, x, x);
        }
    }
    const float rstd = vision_rms_rstd(sum, width, eps);
#pragma unroll
    for (uint32_t k = 0; k < kResidualRmsMaxPerThread; ++k) {
        const uint32_t i = threadIdx.x + k * kResidualRmsThreads;
        if (i < width) {
            const uint64_t idx = row_off + i;
            const float scaled = __fmul_rn(__fmul_rn(r[k], rstd), norm_scale[i]);
            if (output_f32) output_f32[idx] = scaled;
            if (output_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
                output_bf16[idx] = ff_f16_from_f32<__nv_bfloat16>(scaled);
#else
                output_bf16[idx] = __float2bfloat16_rn(scaled);
#endif
            }
        }
    }
}

extern "C" __global__ void vision_add_row_silu_f32(
    const float* input, const float* row, float* output, uint32_t count, uint32_t width) {
    if (!vision_flat_launch() || !input || !output || !count || !width ||
        count % width) { __trap(); return; }
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        float x = row ? __fadd_rn(input[i], row[i % width]) : input[i];
        output[i] = __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
    }
}

extern "C" __global__ void vision_gate_round_bf16(
    const float* score, __nv_bfloat16* gate, uint32_t count) {
    if (!vision_flat_launch() || !score || !gate || !count) { __trap(); return; }
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        float x = score[i];
        float bounded = fminf(fmaxf(x, -8.0f), 8.0f);
        float surrogate_score = __fadd_rn(x, __fsub_rn(bounded, x));
        float raw = __fmul_rn(2.0f, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x))));
        float surrogate = __fmul_rn(
            2.0f, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-surrogate_score))));
        gate[i] = __float2bfloat16_rn(__fsub_rn(__fadd_rn(raw, surrogate), surrogate));
    }
}

// BF16 sum and denominator, followed by one BF16 division per instruction column.
extern "C" __global__ void vision_masked_mean_bf16(
    const __nv_bfloat16* states, __nv_bfloat16* output,
    int begin, int end, int width) {
    if (!vision_flat_launch() || !states || !output || begin < 0 || end <= begin ||
        width != 1536) { __trap(); return; }
    for (int column = blockIdx.x * 256 + threadIdx.x; column < width;
         column += gridDim.x * 256) {
        float sum = 0.0f;
        for (int row = begin; row < end; ++row)
            sum = __fadd_rn(sum, __bfloat162float(states[uint64_t(row) * width + column]));
        __nv_bfloat16 total = __float2bfloat16_rn(sum);
        __nv_bfloat16 denominator = __float2bfloat16_rn(float(end - begin));
        output[column] = __float2bfloat16_rn(
            __fdiv_rn(__bfloat162float(total), __bfloat162float(denominator)));
    }
}

// alpha and both products round to BF16 before the BF16 residual addition.
extern "C" __global__ void vision_anchor_reinject_bf16(
    __nv_bfloat16* states, const __nv_bfloat16* anchor,
    const __nv_bfloat16* gates, const float* raw_alpha,
    int visual_rows, int width, int cycle) {
    if (!vision_flat_launch() || !states || !anchor || !gates || !raw_alpha ||
        visual_rows < 1 || width != 1536 || cycle < 0 || cycle > 1) { __trap(); return; }
    float alpha_f32 = __fmul_rn(
        0.5f, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-raw_alpha[cycle]))));
    __nv_bfloat16 alpha = __float2bfloat16_rn(alpha_f32);
    uint32_t count = uint32_t(visual_rows) * width;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        __nv_bfloat16 scaled_gate = __hmul_rn(alpha, gates[i / width]);
        __nv_bfloat16 delta = __hmul_rn(scaled_gate, anchor[i]);
        states[i] = __hadd_rn(states[i], delta);
    }
}

// residual[i] = residual[i] + f32(delta[i]) * scale[i % width], rounded after the product and after the sum.
extern "C" __global__ void scaled_residual_f32(
    float* residual, const __nv_bfloat16* delta, const float* scale, uint64_t count, uint32_t width) {
    if (!vision_flat_launch() || !residual || !delta || !scale || !count || !width ||
        count % width) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        residual[i] = fadd_mul_rn(residual[i], ff_f32_from_f16(delta[i]), scale[i % width]);
#else
        residual[i] = fadd_mul_rn(residual[i], __bfloat162float(delta[i]), scale[i % width]);
#endif
}

// Token rows [frames * height * width, channels * pt * p * p] -> pixels [channels, frames * pt, height * p, width * p].
// Patch column ((c * pt + t % pt) * p + y % p) * p + x % p; WIDTH_MAJOR swaps the y and x sub-indices.
template<typename T, bool WIDTH_MAJOR = false>
__device__ __forceinline__ void unpatchify(
    const T* rows, T* pixels, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t channels, uint32_t pt, uint32_t p) {
    if (!vision_flat_launch() || !rows || !pixels || !frames || !height || !width || !channels ||
        !pt || !p) { __trap(); return; }
    const uint64_t out_t = uint64_t(frames) * pt, out_h = uint64_t(height) * p,
                   out_w = uint64_t(width) * p;
    const uint64_t count = uint64_t(channels) * out_t * out_h * out_w;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t x = i % out_w, y = (i / out_w) % out_h, t = (i / (out_w * out_h)) % out_t,
                       c = i / (out_w * out_h * out_t);
        const uint64_t token = ((t / pt) * height + y / p) * width + x / p;
        const uint64_t column = WIDTH_MAJOR ? ((c * pt + t % pt) * p + x % p) * p + y % p
                                            : ((c * pt + t % pt) * p + y % p) * p + x % p;
        pixels[i] = rows[token * (uint64_t(channels) * pt * p * p) + column];
    }
}



extern "C" __global__ void unpatchify_bf16(
    const __nv_bfloat16* rows, __nv_bfloat16* pixels, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t channels, uint32_t pt, uint32_t p) {
    unpatchify(rows, pixels, frames, height, width, channels, pt, p);
}

// NCHW image tiles -> [batch, tile_h * tile_w, channels], with per-channel F32 affine followed by BF16 rounding.
extern "C" __global__ void tile_rows_f32_to_bf16(
    const float* input, const float* scale, const float* bias, const uint32_t* grid, __nv_bfloat16* output,
    uint32_t channels, uint32_t height, uint32_t width, uint32_t grid_rows, uint32_t grid_cols,
    uint32_t ratio, uint32_t tile_h, uint32_t tile_w, uint32_t first_tile, uint32_t batch) {
    if (!vision_flat_launch() || !input || !scale || !bias || !grid || !output || !channels ||
        !height || !width || !grid_rows || !grid_cols || !ratio || !tile_h || !tile_w || !batch ||
        uint64_t(first_tile) + batch > uint64_t(grid_rows) * grid_cols) { __trap(); return; }
    const uint64_t pixels = uint64_t(tile_h) * tile_w;
    const uint32_t* col_start = grid + 2 * grid_rows - 1;
    const uint64_t count = uint64_t(batch) * pixels * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t channel = i % channels;
        const uint64_t pixel = i / channels;
        const uint32_t tile = first_tile + pixel / pixels;
        const uint32_t y0 = grid[tile / grid_cols] / ratio, x0 = col_start[tile % grid_cols] / ratio;
        if (y0 + tile_h > height || x0 + tile_w > width) { __trap(); return; }
        const uint32_t y = y0 + (pixel % pixels) / tile_w, x = x0 + pixel % tile_w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        output[i] = ff_f16_from_f32<__nv_bfloat16>(fmul_fadd_rn(input[(uint64_t(channel) * height + y) * width + x], scale[channel], bias[channel]));
#else
        output[i] = __float2bfloat16_rn(fmul_fadd_rn(input[(uint64_t(channel) * height + y) * width + x], scale[channel], bias[channel]));
#endif
    }
}

// Dense row batches followed by shared register rows and one all-zero row.
template<typename T>
__device__ __forceinline__ void append_register_rows(
    const T* input, const T* registers, float* output,
    uint32_t batch, uint32_t rows, uint32_t suffix, uint32_t width) {
    if (!vision_flat_launch() || !input || !registers || !output || !batch || !rows || !suffix || !width) { __trap(); return; }
    const uint64_t tokens = uint64_t(rows) + suffix + 1;
    const uint64_t count = uint64_t(batch) * tokens * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t channel = i % width;
        const uint64_t row = i / width, token = row % tokens;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        output[i] = token < rows ? ff_f32_from_f16(input[(row / tokens * rows + token) * width + channel])
            : (token < rows + suffix ? ff_f32_from_f16(registers[(token - rows) * width + channel]) : 0.0f);
#else
        output[i] = token < rows ? float(input[(row / tokens * rows + token) * width + channel])
            : (token < rows + suffix ? float(registers[(token - rows) * width + channel]) : 0.0f);
#endif
    }
}


extern "C" __global__ void append_register_rows_bf16_to_f32(
    const __nv_bfloat16* input, const __nv_bfloat16* registers, float* output,
    uint32_t batch, uint32_t rows, uint32_t suffix, uint32_t width) {
    append_register_rows(input, registers, output, batch, rows, suffix, width);
}

// Q/K/V [batch, tokens, heads, dim] -> [batch, heads, tokens, dim], rotating a split-half prefix of Q/K.

__device__ __forceinline__ __nv_bfloat16 bf16_mul_round(__nv_bfloat16 a, __nv_bfloat16 b) {
#if defined(__HIP__)
    return __float2bfloat16_rn(__fmul_rn(float(a), float(b)));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_hmul(a, b);
#else
    return __hmul_rn(a, b);
#endif
}

__device__ __forceinline__ __nv_bfloat16 bf16_add_round(__nv_bfloat16 a, __nv_bfloat16 b) {
#if defined(__HIP__)
    return __float2bfloat16_rn(__fadd_rn(float(a), float(b)));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_hadd(a, b);
#else
    return __hadd_rn(a, b);
#endif
}

__device__ __forceinline__ __nv_bfloat16 bf16_sub_round(__nv_bfloat16 a, __nv_bfloat16 b) {
#if defined(__HIP__)
    return __float2bfloat16_rn(__fsub_rn(float(a), float(b)));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return ff_hsub(a, b);
#else
    return __hsub_rn(a, b);
#endif
}

constexpr uint32_t kHeadPackSmemDim = 256u;

__device__ __forceinline__ void head_pack_copy_bf16(
    const __nv_bfloat16* src, __nv_bfloat16* dst, uint32_t pairs, uint32_t lane) {
    const auto* s32 = reinterpret_cast<const uint32_t*>(src);
    auto* d32 = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t i = lane; i < pairs; i += 32u) d32[i] = s32[i];
}

// Below sm_80 (FP16 stored half, 2^-11 step), IEEE sqrt+div matches CPU 1/sqrt without MUFU.RSQ tie flips.
__device__ __forceinline__ float head_pack_rstd(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    return __fdiv_rn(1.0f, __fsqrt_rn(x));
#else
    return rsqrtf(x);
#endif
}

__device__ __forceinline__ void head_pack_smem_q_or_k(
    const __nv_bfloat16* in_row, const float* t_row, __nv_bfloat16* warp_smem,
    __nv_bfloat16* out_row, uint32_t lane, uint32_t dim, uint32_t pairs, uint32_t half,
    float eps) {
    head_pack_copy_bf16(in_row, warp_smem, pairs, lane);
    __syncwarp();
    float my_p = 0.0f;
    const uint32_t active_warps = min(8u, (dim + 31u) >> 5);
    for (uint32_t w = 0u; w < active_warps; ++w) {
        const uint32_t i = w * 32u + lane;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        const float x = i < dim ? ff_f32_from_f16(warp_smem[i]) : 0.0f;
#else
        const float x = i < dim ? float(warp_smem[i]) : 0.0f;
#endif
        float acc = __fmul_rn(x, x);
        for (int delta = 16; delta; delta >>= 1)
            acc = __fadd_rn(acc, __shfl_down_sync(FF_WARP_MASK, acc, delta));
        const float pw = __shfl_sync(FF_WARP_MASK, acc, 0);
        if (lane == w) my_p = pw;
    }
    for (int delta = 16; delta; delta >>= 1)
        my_p = __fadd_rn(my_p, __shfl_down_sync(FF_WARP_MASK, my_p, delta));
    const float rstd = __shfl_sync(FF_WARP_MASK, head_pack_rstd(__fadd_rn(my_p / float(dim), eps)), 0);
    for (uint32_t i = lane; i < dim; i += 32u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        const float normalized = __fmul_rn(ff_f32_from_f16(warp_smem[i]), rstd);
        warp_smem[i] = ff_f16_from_f32<__nv_bfloat16>(__fmul_rn(normalized, 1.0f));
#else
        const float normalized = __fmul_rn(float(warp_smem[i]), rstd);
        warp_smem[i] = __float2bfloat16_rn(__fmul_rn(normalized, 1.0f));
#endif
    }
    __syncwarp();
    for (uint32_t pair = lane; pair < half; pair += 32u) {
        const auto a = warp_smem[pair];
        const auto b = warp_smem[pair + half];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        const auto c = ff_f16_from_f32<__nv_bfloat16>(t_row[pair]);
        const auto s = ff_f16_from_f32<__nv_bfloat16>(t_row[pair + half]);
#else
        const auto c = __float2bfloat16_rn(t_row[pair]);
        const auto s = __float2bfloat16_rn(t_row[pair + half]);
#endif
        warp_smem[pair] = bf16_sub_round(bf16_mul_round(a, c), bf16_mul_round(b, s));
        warp_smem[pair + half] = bf16_add_round(bf16_mul_round(b, c), bf16_mul_round(a, s));
    }
    __syncwarp();
    head_pack_copy_bf16(warp_smem, out_row, pairs, lane);
    __syncwarp();
}

// Fused BF16 head RMSNorm (scale=1), split-half RoPE, and Q/K/V layout pack; 1 warp per [row, head].
extern "C" __global__ __launch_bounds__(256, 6) void rms_rotary_pack_qkv_bf16(
    const __nv_bfloat16* qkv, const float* table, __nv_bfloat16* q_out,
    __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    uint32_t rows, uint32_t tokens, uint32_t heads, uint32_t dim, uint32_t rotary, float eps) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !qkv || !table || !q_out || !k_out || !v_out ||
        ((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(q_out) |
          reinterpret_cast<uintptr_t>(k_out) | reinterpret_cast<uintptr_t>(v_out)) & 3u) ||
        !rows || !tokens || rows % tokens || !heads || !dim || (dim & 1u) ||
        dim > kHeadPackSmemDim || !rotary || rotary > dim || (rotary & 1u) || !(eps > 0.0f)) {
        __trap();
        return;
    }
    __shared__ __align__(16) __nv_bfloat16 smem[8][kHeadPackSmemDim];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t pairs = dim / 2u, half = rotary / 2u;
    const uint64_t total_head_rows = uint64_t(rows) * heads;
    const uint64_t elements = total_head_rows * dim;
    for (uint64_t hr = uint64_t(blockIdx.x) * 8u + warp; hr < total_head_rows;
         hr += uint64_t(gridDim.x) * 8u) {
        const uint64_t row = hr / heads;
        const uint32_t head = uint32_t(hr % heads);
        const uint64_t src = hr * dim;
        const uint64_t kv = (uint64_t(head) * rows + row) * dim;
        const float* t_row = table + (row % tokens) * rotary;
        head_pack_copy_bf16(qkv + 2 * elements + src, v_out + kv, pairs, lane);
        head_pack_smem_q_or_k(qkv + src, t_row, smem[warp], q_out + src, lane, dim, pairs, half, eps);
        head_pack_smem_q_or_k(qkv + elements + src, t_row, smem[warp], k_out + kv, lane, dim, pairs, half, eps);
    }
}

// rms_rotary_pack_qkv_bf16 for dim <= 64 with 4 [row, head] items a warp, held in registers: lane l holds elements
// 2l and 2l + 1 of each item's q, k and v, and all 12 loads of a warp's items are issued before any arithmetic. The
// sum of squares runs the same chunk trees and the same chunk sum as head_pack_smem_q_or_k, and every element
// operation is the same, so q, k and v are identical to rms_rotary_pack_qkv_bf16.
__device__ __forceinline__ float head_pack_lane_float(uint32_t word, uint32_t slot) {
    const unsigned short bits = slot ? static_cast<unsigned short>(word >> 16) : static_cast<unsigned short>(word);
    return ff_stored_to_f32(*reinterpret_cast<const __nv_bfloat16*>(&bits));
}

__device__ __forceinline__ __nv_bfloat16 head_pack_lane_bf16(uint32_t word, uint32_t slot) {
    const unsigned short bits = slot ? static_cast<unsigned short>(word >> 16) : static_cast<unsigned short>(word);
    return *reinterpret_cast<const __nv_bfloat16*>(&bits);
}

__device__ __forceinline__ uint32_t head_pack_lane_word(__nv_bfloat16 even, __nv_bfloat16 odd) {
    return uint32_t(*reinterpret_cast<const unsigned short*>(&even)) |
           (uint32_t(*reinterpret_cast<const unsigned short*>(&odd)) << 16);
}

// One item's q or k word of lane `lane` -> its normalised, rotated word.
__device__ __forceinline__ uint32_t head_pack_lane_q_or_k(
    uint32_t word, const float* t_row, uint32_t lane, uint32_t dim, uint32_t half, float eps) {
    float sq[2];
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        const float x = head_pack_lane_float(word, slot);
        sq[slot] = __fmul_rn(x, x);
    }
    for (int delta = 8; delta; delta >>= 1) {
        const float even = __shfl_down_sync(FF_WARP_MASK, sq[0], delta);
        const float odd = __shfl_down_sync(FF_WARP_MASK, sq[1], delta);
        sq[0] = __fadd_rn(sq[0], even);
        sq[1] = __fadd_rn(sq[1], odd);
    }
    const float chunk = __fadd_rn(sq[0], sq[1]);
    const float p0 = __shfl_sync(FF_WARP_MASK, chunk, 0);
    const float p1 = dim > 32u ? __shfl_sync(FF_WARP_MASK, chunk, 16) : 0.0f;
    const float rstd = head_pack_rstd(__fadd_rn(__fadd_rn(p0, p1) / float(dim), eps));
    __nv_bfloat16 normed[2];
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        const float normalized = __fmul_rn(head_pack_lane_float(word, slot), rstd);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        normed[slot] = ff_f16_from_f32<__nv_bfloat16>(__fmul_rn(normalized, 1.0f));
#else
        normed[slot] = __float2bfloat16_rn(__fmul_rn(normalized, 1.0f));
#endif
    }
    const uint32_t packed = head_pack_lane_word(normed[0], normed[1]);
    __nv_bfloat16 out[2] = {normed[0], normed[1]};
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        const uint32_t e = 2u * lane + slot;
        const bool first = e < half;
        const uint32_t partner = first ? e + half : e - half;
        const uint32_t pair = first ? e : e - half;
        const uint32_t from = __shfl_sync(FF_WARP_MASK, packed, (partner / 2u) & 31u);
        if (e >= 2u * half || e >= dim) continue;
        const __nv_bfloat16 own = normed[slot];
        const __nv_bfloat16 other = head_pack_lane_bf16(from, partner & 1u);
        const __nv_bfloat16 a = first ? own : other;
        const __nv_bfloat16 b = first ? other : own;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        const auto c = ff_f16_from_f32<__nv_bfloat16>(t_row[pair]);
        const auto s = ff_f16_from_f32<__nv_bfloat16>(t_row[pair + half]);
#else
        const auto c = __float2bfloat16_rn(t_row[pair]);
        const auto s = __float2bfloat16_rn(t_row[pair + half]);
#endif
        out[slot] = first ? bf16_sub_round(bf16_mul_round(a, c), bf16_mul_round(b, s))
                          : bf16_add_round(bf16_mul_round(b, c), bf16_mul_round(a, s));
    }
    return head_pack_lane_word(out[0], out[1]);
}

extern "C" __global__ __launch_bounds__(256) void rms_rotary_pack_qkv_lanes_bf16(
    const __nv_bfloat16* qkv, const float* table, __nv_bfloat16* q_out,
    __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    uint32_t rows, uint32_t tokens, uint32_t heads, uint32_t dim, uint32_t rotary, float eps) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1 || !qkv || !table || !q_out || !k_out || !v_out ||
        ((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(q_out) |
          reinterpret_cast<uintptr_t>(k_out) | reinterpret_cast<uintptr_t>(v_out)) & 3u) ||
        !rows || !tokens || rows % tokens || !heads || !dim || (dim & 1u) ||
        dim > 64u || !rotary || rotary > dim || (rotary & 1u) || !(eps > 0.0f)) {
        __trap();
        return;
    }
    constexpr uint32_t ITEMS = 4u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t pairs = dim / 2u, half = rotary / 2u;
    const uint64_t total_head_rows = uint64_t(rows) * heads;
    const uint64_t elements = total_head_rows * dim;
    const auto* in32 = reinterpret_cast<const uint32_t*>(qkv);
    auto* q32 = reinterpret_cast<uint32_t*>(q_out);
    auto* k32 = reinterpret_cast<uint32_t*>(k_out);
    auto* v32 = reinterpret_cast<uint32_t*>(v_out);
    const bool held = lane < pairs;
    for (uint64_t first = (uint64_t(blockIdx.x) * 8u + warp) * ITEMS; first < total_head_rows;
         first += uint64_t(gridDim.x) * 8u * ITEMS) {
        uint32_t q[ITEMS], k[ITEMS], v[ITEMS];
        for (uint32_t i = 0u; i < ITEMS; ++i) {
            const uint64_t hr = first + i;
            const bool live = held && hr < total_head_rows;
            const uint64_t src = (hr * dim) / 2u + lane;
            q[i] = live ? in32[src] : 0u;
            k[i] = live ? in32[elements / 2u + src] : 0u;
            v[i] = live ? in32[elements + src] : 0u;
        }
        for (uint32_t i = 0u; i < ITEMS; ++i) {
            const uint64_t hr = first + i;
            if (hr >= total_head_rows) break;
            const uint64_t row = hr / heads;
            const uint32_t head = uint32_t(hr % heads);
            const uint64_t src = (hr * dim) / 2u + lane;
            const uint64_t kv = ((uint64_t(head) * rows + row) * dim) / 2u + lane;
            const float* t_row = table + (row % tokens) * rotary;
            const uint32_t qo = head_pack_lane_q_or_k(q[i], t_row, lane, dim, half, eps);
            const uint32_t ko = head_pack_lane_q_or_k(k[i], t_row, lane, dim, half, eps);
            if (held) {
                v32[kv] = v[i];
                q32[src] = qo;
                k32[kv] = ko;
            }
        }
    }
}


// Planar [channels, pixels] -> [pixels, channels], with F32 multiply then add.
extern "C" __global__ void planar_bf16_affine_rows_f32(
    const __nv_bfloat16* input, const float* scale, const float* bias, float* output,
    uint32_t channels, uint64_t pixels) {
    if (!vision_flat_launch() || !input || !scale || !bias || !output || !channels || !pixels) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < pixels * channels;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t channel = i % channels;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
        output[i] = fmul_fadd_rn(ff_f32_from_f16(input[uint64_t(channel) * pixels + i / channels]), scale[channel], bias[channel]);
#else
        output[i] = fmul_fadd_rn(__bfloat162float(input[uint64_t(channel) * pixels + i / channels]), scale[channel], bias[channel]);
#endif
    }
}

// Weight w = position * (1 / extent) of a linear blend.
__device__ __forceinline__ float blend_weight(uint32_t position, uint32_t extent) {
    return __fmul_rn(float(position), __frcp_rn(float(extent)));
}

// a * (1 - w) + b * w in F32, each operation rounded, with w = blend_weight.
__device__ __forceinline__ float linear_blend(float a, float b, uint32_t position, uint32_t extent) {
    const float w = blend_weight(position, extent);
    return fadd_mul_rn(__fmul_rn(a, __fsub_rn(1.0f, w)), b, w);
}

__device__ __forceinline__ __nv_bfloat16 linear_blend(
    __nv_bfloat16 a, __nv_bfloat16 b, uint32_t position, uint32_t extent) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
    const float p = ff_f32_from_f16(ff_f16_from_f32<__nv_bfloat16>(float(position)));
    const auto w = ff_f16_from_f32<__nv_bfloat16>(__fdiv_rn(p, float(extent)));
    const auto inv = bf16_sub_round(ff_f16_from_f32<__nv_bfloat16>(1.0f), w);
    return bf16_add_round(bf16_mul_round(a, inv), bf16_mul_round(b, w));
#else
    const float p = __bfloat162float(__float2bfloat16_rn(float(position)));
    const auto w = __float2bfloat16_rn(__fdiv_rn(p, float(extent)));
    const auto inv = bf16_sub_round(__float2bfloat16_rn(1.0f), w);
    return bf16_add_round(bf16_mul_round(a, inv), bf16_mul_round(b, w));
#endif
}

// Raw tiles [rows * cols, planes, tile_h, tile_w] -> canvas [planes, canvas_h, canvas_w]. grid holds the row starts,
// row overlaps, column starts and column overlaps (rows, rows - 1, cols, cols - 1 values). A tile blends its first
// overlap rows with the raw tile above, then its first overlap columns with the raw tile to its left.
template <typename T, bool Video = false>
__device__ __forceinline__ void tile_stitch(
    const T* tiles, T* canvas, const uint32_t* grid, uint32_t rows, uint32_t cols, uint32_t planes,
    uint32_t tile_h, uint32_t tile_w, uint32_t canvas_h, uint32_t canvas_w,
    uint32_t clip = 0, uint32_t pre = 0, uint32_t kept = 0, uint32_t tail = 0,
    uint32_t dst = 0, uint32_t frames = 0) {
    if (!vision_flat_launch() || !tiles || !canvas || !grid || !rows || !cols || !planes ||
        !tile_h || !tile_w || !canvas_h || !canvas_w) { __trap(); return; }
    if constexpr (Video) {
        if (!clip || planes % clip || !kept || tail > kept ||
            uint64_t(pre) + kept > clip ||
            (tail && uint64_t(pre) * 2 + kept + tail != clip) ||
            uint64_t(dst) + kept + tail > frames) { __trap(); return; }
    }
    const uint32_t* row_start = grid;
    const uint32_t* row_overlap = grid + rows;
    const uint32_t* col_start = row_overlap + rows - 1;
    const uint32_t* col_overlap = col_start + cols;
    const uint64_t tile_plane = uint64_t(tile_h) * tile_w, tile_size = uint64_t(planes) * tile_plane;
    const uint64_t count = uint64_t(planes) * canvas_h * canvas_w;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t X = uint32_t(i % canvas_w), Y = uint32_t((i / canvas_w) % canvas_h);
        const uint64_t plane = i / (uint64_t(canvas_w) * canvas_h);
        uint32_t local = 0;
        bool emitted = true;
        if constexpr (Video) {
            const uint32_t f = plane % clip;
            const uint64_t tail_start = uint64_t(pre) * 2 + kept;
            const bool body = f >= pre && f - pre < kept;
            const bool carry = f >= tail_start && f - tail_start < tail;
            emitted = body || carry;
            local = body ? f - pre : (carry ? kept + uint32_t(f - tail_start) : 0);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800 || defined(__HIP__)
            if (!emitted) continue;
#endif
        }
        uint32_t r = 0, c = 0;
        while (r + 1 < rows && row_start[r + 1] <= Y) ++r;
        while (c + 1 < cols && col_start[c + 1] <= X) ++c;
        const uint32_t y = Y - row_start[r], x = X - col_start[c];
        if (y >= tile_h || x >= tile_w) { __trap(); return; }
        const uint64_t base = plane * tile_plane;
        T v = tiles[uint64_t(r * cols + c) * tile_size + base + uint64_t(y) * tile_w + x];
        if (r > 0 && y < row_overlap[r - 1]) {
            const uint32_t above_y = y + tile_h - row_overlap[r - 1];
            const T a = tiles[uint64_t((r - 1) * cols + c) * tile_size + base + uint64_t(above_y) * tile_w + x];
            v = linear_blend(a, v, y, row_overlap[r - 1]);
        }
        if (c > 0 && x < col_overlap[c - 1]) {
            const uint32_t left_x = x + tile_w - col_overlap[c - 1];
            const T a = tiles[uint64_t(r * cols + c - 1) * tile_size + base + uint64_t(y) * tile_w + left_x];
            v = linear_blend(a, v, x, col_overlap[c - 1]);
        }
        if constexpr (Video) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
            ff_fp16_store_check(ff_f32_from_f16(v));
            if (!emitted) continue;
#endif
            const uint64_t pixels = uint64_t(canvas_h) * canvas_w;
            const uint64_t output = ((plane / clip) * frames + dst + local) * pixels + i % pixels;
            if (dst && local < tail) v = linear_blend(canvas[output], v, local, tail);
            canvas[output] = v;
        } else {
            canvas[i] = v;
        }
    }
}


extern "C" __global__ void tile_stitch_f32(
    const float* tiles, float* canvas, const uint32_t* grid, uint32_t rows, uint32_t cols,
    uint32_t planes, uint32_t tile_h, uint32_t tile_w, uint32_t canvas_h, uint32_t canvas_w) {
    tile_stitch(tiles, canvas, grid, rows, cols, planes, tile_h, tile_w, canvas_h, canvas_w);
}

extern "C" __global__ void tile_stitch_bf16(
    const __nv_bfloat16* tiles, __nv_bfloat16* canvas, const uint32_t* grid, uint32_t rows,
    uint32_t cols, uint32_t planes, uint32_t tile_h, uint32_t tile_w, uint32_t canvas_h, uint32_t canvas_w) {
    tile_stitch(tiles, canvas, grid, rows, cols, planes, tile_h, tile_w, canvas_h, canvas_w);
}

// The previous clip's tail occupies the first overlap frames at dst.
extern "C" __global__ void video_tile_stitch_bf16(
    const __nv_bfloat16* tiles, __nv_bfloat16* out, const uint32_t* grid, uint32_t rows,
    uint32_t cols, uint32_t planes, uint32_t tile_h, uint32_t tile_w, uint32_t canvas_h,
    uint32_t canvas_w, uint32_t clip, uint32_t pre, uint32_t kept, uint32_t tail,
    uint32_t dst, uint32_t frames) {
    tile_stitch<__nv_bfloat16, true>(tiles, out, grid, rows, cols, planes, tile_h, tile_w,
                                    canvas_h, canvas_w, clip, pre, kept, tail, dst, frames);
}

// out[c, out_first + k, :] = linear blend of a[c, a_first + k, :] and b[c, b_first + k, :] at position k of extent
// frames; a, b and out are [channels, frames, plane] with their own frame counts.
// Below sm80, a and b hold FP16 bits and linear_blend loads them with cvt.f32.f16.
extern "C" __global__ void frame_blend_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, uint32_t channels,
    uint32_t extent, uint64_t plane, uint32_t a_frames, uint32_t a_first, uint32_t b_frames,
    uint32_t b_first, uint32_t out_frames, uint32_t out_first) {
    if (!vision_flat_launch() || !a || !b || !out || !channels || !extent || !plane ||
        a_first + extent > a_frames || b_first + extent > b_frames ||
        out_first + extent > out_frames) { __trap(); return; }
    const uint64_t count = uint64_t(channels) * extent * plane;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t px = i % plane, k = (i / plane) % extent, c = i / (plane * extent);
        const auto va = a[(c * a_frames + a_first + k) * plane + px];
        const auto vb = b[(c * b_frames + b_first + k) * plane + px];
        out[(c * out_frames + out_first + k) * plane + px] = linear_blend(va, vb, uint32_t(k), extent);
    }
}

// BF16 latents [channels, frames, height, width] -> BF16 rows [n_frames * n_height * n_width, channels] of the window
// starting at (first_frame, first_row, first_col).
extern "C" __global__ void latent_rows_bf16(
    const __nv_bfloat16* latents, __nv_bfloat16* rows, uint32_t channels, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t first_frame, uint32_t first_row, uint32_t first_col, uint32_t n_frames,
    uint32_t n_height, uint32_t n_width) {
    if (!vision_flat_launch() || !latents || !rows || !channels || !n_frames || !n_height ||
        !n_width || first_frame + n_frames > frames || first_row + n_height > height ||
        first_col + n_width > width) { __trap(); return; }
    const uint64_t count = uint64_t(n_frames) * n_height * n_width * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t c = i % channels, token = i / channels;
        const uint64_t x = token % n_width, y = (token / n_width) % n_height,
                       t = token / (uint64_t(n_width) * n_height);
        const uint64_t source =
            ((c * frames + first_frame + t) * height + first_row + y) * uint64_t(width) + first_col + x;
        rows[i] = latents[source];
    }
}

#if defined(__HIP__)
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif

__device__ __forceinline__ int reflect_index(int i, int n) {
    return i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i);
}

// Frame layout 0 [height*width,channels], 1 [channels,height*width].
// Causal past frames are zero; height/width borders are reflected.
// Volume layout 0 [depth*height*width,channels], 1 [channels,depth*height*width].
// Volume padding is zero on the depth, height and width axes.
// Output rows a [rows,channels*kt*k*k] retain weight [out,channels,kt,k,k] order.
template<typename T>
__device__ __forceinline__ void frame_im2col(
    const T* x, T* a, uint32_t channels, uint32_t height, uint32_t width, uint32_t out_w,
    uint32_t kt, uint32_t k, uint32_t stride, uint32_t pad, uint64_t first, uint32_t rows,
    uint32_t layout, uint32_t depth, bool volume) {
    if (!vision_flat_launch() || !x || !a || !channels || height < 2 || width < 2 || !out_w || !kt ||
        !k || !stride || pad >= height || pad >= width || layout > 1 || !depth ||
        (volume && (first + rows > uint64_t(depth) * height * width || !(k & 1)))) { __trap(); return; }
    const uint32_t taps = k * k, frame_cols = kt * taps;
    const uint64_t cols = uint64_t(channels) * frame_cols, count = uint64_t(rows) * cols;
    if (!volume && taps <= 9 && sizeof(T) == 4) {
        if (cols % 4 == 0 && (reinterpret_cast<uintptr_t>(a) & 15)) { __trap(); return; }
        __shared__ uint64_t source[9];
        for (uint64_t r = blockIdx.x; r < rows; r += gridDim.x) {
            const uint64_t p = first + r;
            const int oy = int(p / out_w), ox = int(p % out_w);
            if (threadIdx.x == 0) {
                for (uint32_t j = 0; j < taps; ++j) {
                    const int iy = reflect_index(oy * int(stride) + int(j / k) - int(pad), int(height));
                    const int ix = reflect_index(ox * int(stride) + int(j % k) - int(pad), int(width));
                    source[j] = uint64_t(iy) * width + uint64_t(ix);
                }
            }
            __syncthreads();
            for (uint64_t col = threadIdx.x * 4; col < cols; col += uint64_t(blockDim.x) * 4) {
                auto value_at = [&](uint64_t index) -> float {
                    const uint32_t c = index / frame_cols, rem = index % frame_cols;
                    if (rem / taps + 1 < kt) return 0.0f;
                    return float(x[layout ? uint64_t(c) * height * width + source[rem % taps]
                                         : source[rem % taps] * channels + c]);
                };
                if (cols % 4 == 0) {
                    float4 value;
                    value.x = value_at(col);
                    value.y = value_at(col + 1);
                    value.z = value_at(col + 2);
                    value.w = value_at(col + 3);
                    *reinterpret_cast<float4*>(a + r * cols + col) = value;
                } else {
                    const uint64_t end = col + 4 < cols ? col + 4 : cols;
                    for (uint64_t index = col; index < end; ++index) a[r * cols + index] = T(value_at(index));
                }
            }
            __syncthreads();
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t r = i / cols;
        const uint32_t col = uint32_t(i - r * cols), c = col / frame_cols, rem = col % frame_cols;
        if (!volume && rem / taps + 1 < kt) { a[i] = T(0.0f); continue; }
        const uint32_t j = rem % taps;
        const uint64_t p = first + r;
        const int oy = volume ? int((p / out_w) % height) : int(p / out_w), ox = int(p % out_w);
        int iy = oy * int(stride) + int(j / k) - int(pad);
        int ix = ox * int(stride) + int(j % k) - int(pad);
        const int iz = volume ? int(p / (uint64_t(height) * width)) + int(rem / taps) - int(kt / 2) : 0;
        if (volume && (iz < 0 || iz >= int(depth) || iy < 0 || iy >= int(height) || ix < 0 || ix >= int(width))) {
            a[i] = T(0.0f); continue;
        }
        if (!volume) { iy = reflect_index(iy, int(height)); ix = reflect_index(ix, int(width)); }
        const uint64_t pixel = (uint64_t(iz) * height + uint64_t(iy)) * width + uint64_t(ix);
        a[i] = x[layout ? uint64_t(c) * depth * height * width + pixel : pixel * channels + c];
    }
}
extern "C" __global__ void causal_frame_im2col_f32(
    const float* x, float* a, uint32_t channels, uint32_t height, uint32_t width, uint32_t out_w,
    uint32_t kt, uint32_t k, uint32_t stride, uint32_t pad, uint64_t first, uint32_t rows, uint32_t layout) {
    frame_im2col(x,a,channels,height,width,out_w,kt,k,stride,pad,first,rows,layout,1,false);
}

// Stride 1: dst [rows+2, width+2, channels], source reflect(row0+py-1, height), reflect(px-1, width).
// Stride 2: four grids [rows+1, width/2+1, channels], p = 2*(y%2)+(x%2). Slot s stores
// reflect(parity+2*(row0+s)). raw == n reflects to n-2. raw > n is unread and stores 0.
extern "C" __global__ void encoder_tap_pad_f32(
    const float* x, float* dst, uint32_t channels, uint32_t height, uint32_t width,
    uint32_t stride, uint32_t row0, uint32_t rows) {
    if (!vision_flat_launch() || !x || !dst || !channels || height < 2 || width < 2 || rows == 0 ||
        (stride != 1 && stride != 2) || height >= (1u << 20) || width >= (1u << 20) ||
        row0 > (1u << 20) || rows > (1u << 20)) {
        __trap();
        return;
    }
    if (stride == 1) {
        if (row0 + rows > height) { __trap(); return; }
        const uint32_t pw = width + 2, ph = rows + 2;
        const uint64_t count = uint64_t(ph) * pw * channels;
        for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * 256) {
            const uint32_t c = uint32_t(i % channels);
            const uint64_t pixel = i / channels;
            const uint32_t px = uint32_t(pixel % pw);
            const uint32_t py = uint32_t(pixel / pw);
            const int sy = reflect_index(int(row0 + py) - 1, int(height));
            const int sx = reflect_index(int(px) - 1, int(width));
            dst[i] = x[(uint64_t(sy) * width + uint64_t(sx)) * channels + c];
        }
        return;
    }
    if (row0 + rows > height / 2) {
        __trap();
        return;
    }
    const uint32_t gw = width / 2 + 1, gh = rows + 1;
    const uint64_t grid = uint64_t(gh) * gw;
    const uint64_t count = grid * 4 * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t c = uint32_t(i % channels);
        const uint64_t t = i / channels;
        const uint32_t p = uint32_t(t / grid);
        const uint64_t u = t - uint64_t(p) * grid;
        const uint32_t px = uint32_t(u % gw);
        const uint32_t py = uint32_t(u / gw);
        const uint32_t parity_y = p / 2, parity_x = p - parity_y * 2;
        const int raw_y = int(parity_y + 2 * (row0 + py));
        const int raw_x = int(parity_x + 2 * px);
        if (raw_y > int(height) || raw_x > int(width)) {
            dst[i] = 0.0f;
            continue;
        }
        const int sy = reflect_index(raw_y, int(height));
        const int sx = reflect_index(raw_x, int(width));
        dst[i] = x[(uint64_t(sy) * width + uint64_t(sx)) * channels + c];
    }
}

// GroupNorm/SiLU: layout 0 NHWC, 1 NCHW; arithmetic 0 two-pass/1024 threads, 1 Welford/512 threads.
extern "C" __global__ __launch_bounds__(1024) void group_norm_silu_f32(
    const float* x, const float* gamma, const float* beta, float* y, uint64_t pixels,
    uint32_t channels, uint32_t groups, float eps, uint32_t layout, uint32_t arithmetic) {
    if (arithmetic > 1 || blockDim.x != (arithmetic ? 512 : 1024) || blockDim.y != 1 || gridDim.x != groups || gridDim.y != 1 || !x ||
        !gamma || !beta || !y || !pixels || !groups || channels % groups || layout > 1) { __trap(); return; }
    __shared__ float means[32], moments[32], counts[32];
    __shared__ float result[2], total;
    const uint32_t width = channels / groups, first = blockIdx.x * width;
    const uint64_t count = pixels * width;
    float mean, rstd;
    if (arithmetic == 0) {
        const auto reduce = [&](float v) {
            for (int delta = 16; delta; delta /= 2) v = __fadd_rn(v, __shfl_down_sync(FF_WARP_MASK, v, delta));
            if (threadIdx.x % 32 == 0) means[threadIdx.x / 32] = v;
            __syncthreads();
            if (threadIdx.x < 32) {
                v = means[threadIdx.x];
                for (int delta = 16; delta; delta /= 2) v = __fadd_rn(v, __shfl_down_sync(FF_WARP_MASK, v, delta));
                if (threadIdx.x == 0) total = v;
            }
            __syncthreads();
            const float out = total;
            __syncthreads();
            return out;
        };
        const auto at = [&](uint64_t e) { return layout ? (first + e % width) * pixels + e / width
                                                      : (e / width) * channels + first + e % width; };
        float sum = 0.0f;
        for (uint64_t e = threadIdx.x; e < count; e += 1024) sum = __fadd_rn(sum, x[at(e)]);
        mean = __fdiv_rn(reduce(sum), float(count));
        float squares = 0.0f;
        for (uint64_t e = threadIdx.x; e < count; e += 1024) {
            const float d = __fsub_rn(x[at(e)], mean);
            squares = __fmaf_rn(d, d, squares);
        }
        rstd = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(reduce(squares), float(count)), eps)));
    } else {
        const auto at = [&](uint64_t e) { return layout ? uint64_t(first) * pixels + e
                                                      : (e % pixels) * channels + first + e / pixels; };
        float m = 0.0f, moment = 0.0f, n = 0.0f;
        for (uint64_t e = threadIdx.x; e < count; e += blockDim.x) {
            const float value = x[at(e)];
            n += 1.0f;
            const float delta = value - m;
            m += delta / n;
            moment += delta * (value - m);
        }
        const auto warp_reduce = [&]() {
            for (int offset = 16; offset; offset /= 2) {
                const float other_m = __shfl_down_sync(FF_WARP_MASK, m, offset);
                const float other_moment = __shfl_down_sync(FF_WARP_MASK, moment, offset);
                const float other_n = __shfl_down_sync(FF_WARP_MASK, n, offset);
                if (threadIdx.x % 32 + offset < 32 && other_n > 0.0f) {
                    const float combined = n + other_n;
                    const float ratio = other_n / combined;
                    const float delta = other_m - m;
                    moment = moment + other_moment + delta * delta * n * ratio;
                    m += delta * ratio;
                    n = combined;
                }
            }
        };
        warp_reduce();
        if (threadIdx.x % 32 == 0) {
            means[threadIdx.x / 32] = m;
            moments[threadIdx.x / 32] = moment;
            counts[threadIdx.x / 32] = n;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            const bool active = threadIdx.x < blockDim.x / 32;
            m = active ? means[threadIdx.x] : 0.0f;
            moment = active ? moments[threadIdx.x] : 0.0f;
            n = active ? counts[threadIdx.x] : 0.0f;
            warp_reduce();
            if (threadIdx.x == 0) {
                result[0] = m;
                result[1] = rsqrtf(moment / n + eps);
            }
        }
        __syncthreads();
        mean = result[0];
        rstd = result[1];
    }
    for (uint64_t e = threadIdx.x; e < count; e += blockDim.x) {
        const uint64_t i = layout ? uint64_t(first) * pixels + e : (e / width) * channels + first + e % width;
        const uint32_t c = first + uint32_t(layout ? e / pixels : e % width);
        const float a = __fmul_rn(rstd, gamma[c]);
        const float b = arithmetic == 1 ? fsub_mul_rn(beta[c], a, mean)
                                       : __fmaf_rn(-a, mean, beta[c]);
        const float v = __fmaf_rn(x[i], a, b);
        y[i] = __fdiv_rn(v, __fadd_rn(1.0f, expf(-v)));
    }
}

// y[i] = residual[i] + (y[i] + bias[(i / inner) % channels]); without residual y[i] + bias, F32.
extern "C" __global__ void bias_residual_f32(
    float* y, const float* bias, const float* residual, uint64_t count, uint32_t channels,
    uint64_t inner) {
    if (!vision_flat_launch() || !y || !bias || !channels || !inner) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const float v = __fadd_rn(y[i], bias[(i / inner) % channels]);
        y[i] = residual ? __fadd_rn(residual[i], v) : v;
    }
}

// u8 planes [channels, height, width] -> F32 [h * w, channels] of the h x w window at (y0, x0):
// (u * (1 / 255) - mean[c]) / std[c], table = [mean | std].
template<typename T, bool HWC>
__device__ __forceinline__ void normalize_window_f32(
    const T* planes, const float* table, float* out, uint32_t channels, uint32_t height,
    uint32_t width, uint32_t y0, uint32_t x0, uint32_t h, uint32_t w) {
    if (!vision_flat_launch() || !planes || !table || !out || !channels || y0 + h > height ||
        x0 + w > width) { __trap(); return; }
    const uint64_t count = uint64_t(h) * w * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t c = uint32_t(i % channels);
        const uint64_t p = i / channels;
        const uint64_t src = HWC ? ((uint64_t(y0) + p / w) * width + x0 + p % w) * channels + c
                                : (uint64_t(c) * height + y0 + p / w) * width + x0 + p % w;
        const float v = __fmul_rn(float(planes[src]), __frcp_rn(255.0f));
        out[i] = __fdiv_rn(__fsub_rn(v, table[c]), table[channels + c]);
    }
}

extern "C" __global__ void normalize_u8_window_f32(
    const uint8_t* planes, const float* table, float* out, uint32_t channels, uint32_t height,
    uint32_t width, uint32_t y0, uint32_t x0, uint32_t h, uint32_t w) {
    normalize_window_f32<uint8_t, false>(planes, table, out, channels, height, width, y0, x0, h, w);
}

extern "C" __global__ void normalize_hwc_window_f32(
    const float* pixels, const float* table, float* out, uint32_t channels, uint32_t height,
    uint32_t width, uint32_t y0, uint32_t x0, uint32_t h, uint32_t w) {
    normalize_window_f32<float, true>(pixels, table, out, channels, height, width, y0, x0, h, w);
}

// Moments [2 * channels, plane] (mean, then log-variance) and eps [channels, plane] -> mean, std =
// exp(0.5 * clamp(logvar, -30, 20)) and latents = (f32(f16(mean + std * eps)) - table[c]) / table[channels + c],
// table = [latents_mean | latents_std], all [channels, plane] F32.
template<bool CROP>
__device__ __forceinline__ void gaussian_posterior(
    const float* moments, const float* eps, const float* table, float* mean, float* stdev,
    float* latents, uint32_t channels, uint64_t plane, uint32_t width = 0,
    uint32_t out_height = 0, uint32_t out_width = 0) {
    if (!vision_flat_launch() || !moments || !eps || !table || !mean || !stdev || !latents ||
        !channels || !plane) { __trap(); return; }
    const uint64_t count = uint64_t(channels) * plane;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t c = uint32_t(i / plane);
        const float m = moments[i];
        const float logvar = fminf(fmaxf(moments[count + i], -30.0f), 20.0f);
        const float s = expf(__fmul_rn(0.5f, logvar));
        const float sample = __half2float(ff_f32_to_half<__half>(fadd_mul_rn(m, s, eps[i])));
        mean[i] = m;
        stdev[i] = s;
        if constexpr (CROP) {
            const uint64_t p = i % plane;
            if (p / width < out_height && p % width < out_width)
                latents[(uint64_t(c) * out_height + p / width) * out_width + p % width]
                    = __fdiv_rn(__fsub_rn(sample, table[c]), table[channels + c]);
        } else latents[i] = __fdiv_rn(__fsub_rn(sample, table[c]), table[channels + c]);
    }
}

extern "C" __global__ void gaussian_posterior_f32(
    const float* moments, const float* eps, const float* table, float* mean, float* stdev,
    float* latents, uint32_t channels, uint64_t plane) {
    gaussian_posterior<false>(moments, eps, table, mean, stdev, latents, channels, plane);
}

extern "C" __global__ void gaussian_posterior_crop_f32(
    const float* moments, const float* eps, const float* table, float* mean, float* stdev,
    float* latents, uint32_t channels, uint32_t height, uint32_t width,
    uint32_t out_height, uint32_t out_width) {
    if (!height || !width || !out_height || !out_width || out_height > height || out_width > width) {
        __trap(); return;
    }
    gaussian_posterior<true>(moments, eps, table, mean, stdev, latents, channels,
        uint64_t(height) * width, width, out_height, out_width);
}

// F32 CHW [channels, height, width] -> BF16 NHWC [height, width, channels] with
// y = bf16(bf16(x) * bf16(scale) + bf16(shift)).
extern "C" __global__ void chw_to_nhwc_scale_shift_bf16(
    const float* input, __nv_bfloat16* output,
    uint32_t channels, uint32_t height, uint32_t width,
    float scale, float shift) {
    if (!vision_flat_launch() || !input || !output || !channels || !height || !width ||
        !isfinite(scale) || !isfinite(shift)) { __trap(); return; }
    const __nv_bfloat16 sc = __float2bfloat16_rn(scale);
    const __nv_bfloat16 sh = __float2bfloat16_rn(shift);
    const uint64_t plane = uint64_t(height) * width;
    const uint64_t count = plane * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t hw = i / channels;
        const uint32_t c = uint32_t(i % channels);
        const float v = input[uint64_t(c) * plane + hw];
        const __nv_bfloat16 x = __float2bfloat16_rn(v);
        if (!isfinite(v) || !isfinite(__bfloat162float(x))) { __trap(); return; }
        output[i] = __hadd_rn(__hmul_rn(x, sc), sh);
    }
}

// Diagonal-Gaussian sample from NHWC moments [height, width, 2*latent_channels],
// 2x2 space-to-depth rearrange, non-affine BF16 BatchNorm2d, and upcast to F32
// token-major [height/2 * width/2, 4*latent_channels]. Optionally writes NCHW moments.
extern "C" __global__ void diagonal_gaussian_patch_bn_f32(
    const __nv_bfloat16* moments_nhwc, const __nv_bfloat16* noise_nchw,
    const __nv_bfloat16* running_mean, const __nv_bfloat16* running_var,
    __nv_bfloat16* moments_nchw, float* output,
    uint32_t latent_channels, uint32_t height, uint32_t width, float eps) {
    if (!vision_flat_launch() || !moments_nhwc || !noise_nchw || !running_mean ||
        !running_var || !output || !latent_channels || !height || !width ||
        (height & 1u) || (width & 1u) || !(eps > 0.0f)) { __trap(); return; }
    const uint32_t out_h = height >> 1;
    const uint32_t out_w = width >> 1;
    const uint32_t bn_channels = latent_channels << 2;
    const uint32_t moment_channels = latent_channels << 1;
    const uint64_t tokens = uint64_t(out_h) * out_w;
    const uint64_t count = tokens * bn_channels;
    const __nv_bfloat16 half_bf16 = __float2bfloat16_rn(0.5f);
    const __nv_bfloat16 eps_bf16 = __float2bfloat16_rn(eps);
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t token = i / bn_channels;
        const uint32_t c_bn = uint32_t(i % bn_channels);
        const uint32_t c = c_bn >> 2;
        const uint32_t ph = (c_bn >> 1) & 1u;
        const uint32_t pw = c_bn & 1u;
        const uint32_t h_out = uint32_t(token / out_w);
        const uint32_t w_out = uint32_t(token % out_w);
        const uint32_t h_in = (h_out << 1) + ph;
        const uint32_t w_in = (w_out << 1) + pw;
        const uint64_t hw_in = uint64_t(h_in) * width + w_in;
        const uint64_t nhwc_base = hw_in * moment_channels;
        const __nv_bfloat16 mean = moments_nhwc[nhwc_base + c];
        const __nv_bfloat16 logvar = moments_nhwc[nhwc_base + latent_channels + c];
        if (moments_nchw) {
            const uint64_t plane = uint64_t(height) * width;
            moments_nchw[uint64_t(c) * plane + hw_in] = mean;
            moments_nchw[uint64_t(latent_channels + c) * plane + hw_in] = logvar;
        }
        const float lv_f = fminf(fmaxf(__bfloat162float(logvar), -30.0f), 20.0f);
        const __nv_bfloat16 lv_clamped = __float2bfloat16_rn(lv_f);
        const __nv_bfloat16 half_lv = __hmul(half_bf16, lv_clamped);
        const __nv_bfloat16 std_val = __float2bfloat16_rn(expf(__bfloat162float(half_lv)));
        const __nv_bfloat16 u = noise_nchw[uint64_t(c) * uint64_t(height) * width + hw_in];
        const __nv_bfloat16 z = __hadd_rn(mean, __hmul_rn(std_val, u));
        const __nv_bfloat16 var_eps = __hadd(running_var[c_bn], eps_bf16);
        const __nv_bfloat16 bn_std = __float2bfloat16_rn(sqrtf(__bfloat162float(var_eps)));
        const __nv_bfloat16 z_centered = __hsub(z, running_mean[c_bn]);
        const __nv_bfloat16 z_norm = __float2bfloat16_rn(
            __fdiv_rn(__bfloat162float(z_centered), __bfloat162float(bn_std)));
        output[i] = __bfloat162float(z_norm);
    }
}

// NHWC adaptive average pooling into a channel span of NHWC output.
extern "C" __global__ void adaptive_avg_pool2d_f32(
    const float* input, float* output, uint32_t ih, uint32_t iw, uint32_t oh, uint32_t ow,
    uint32_t channels, uint32_t output_channels, uint32_t offset) {
    if (!vision_flat_launch() || !input || !output || !ih || !iw || !oh || !ow ||
        !channels || channels > output_channels || offset > output_channels - channels) { __trap(); return; }
    const uint64_t count = uint64_t(oh) * ow * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count; i += uint64_t(gridDim.x) * 256) {
        const uint32_t c = i % channels, x = (i / channels) % ow, y = i / (uint64_t(channels) * ow);
        const uint32_t y0 = uint64_t(y) * ih / oh, y1 = (uint64_t(y + 1) * ih + oh - 1) / oh;
        const uint32_t x0 = uint64_t(x) * iw / ow, x1 = (uint64_t(x + 1) * iw + ow - 1) / ow;
        float sum = 0.0f;
        for (uint32_t yy = y0; yy < y1; ++yy)
            for (uint32_t xx = x0; xx < x1; ++xx)
                sum = __fadd_rn(sum, input[(uint64_t(yy) * iw + xx) * channels + c]);
        output[(uint64_t(y) * ow + x) * output_channels + offset + c] = __fdiv_rn(sum, float((y1-y0)*(x1-x0)));
    }
}

// Axial split-half RoPE on NHWC, with a [height * width, head_dim] cos/sin table.
extern "C" __global__ void rotary_spatial_f32(float* x, const float* table,
    uint32_t pixels, uint32_t heads, uint32_t dim) {
    if (!vision_flat_launch() || !x || !table || !pixels || !heads || !dim || dim % 4) { __trap(); return; }
    const uint32_t half = dim / 2;
    const uint64_t count = uint64_t(pixels) * heads * half;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count; i += uint64_t(gridDim.x) * 256) {
        const uint32_t d = i % half;
        const uint64_t row = i / half, pixel = row / heads;
        const float c = table[pixel * dim + d], s = table[pixel * dim + half + d];
        const float a = x[row * dim + d], b = x[row * dim + half + d];
        x[row * dim + d] = fsub_mul_rn(__fmul_rn(a,c), b, s);
        x[row * dim + half + d] = fadd_mul_rn(__fmul_rn(b,c), a, s);
    }
}

// Q [H,W,heads,64], pooled K [h,w,heads,64], V [h,w,heads,256], output [H,W,heads,256].
// Integer nearest-exact expansion and dilated shifted 9x9 windows share source indices.
extern "C" __global__ __launch_bounds__(128) void neighborhood_attention_2d_f32(
    const float* q, const float* k, const float* v, float* output,
    uint32_t height, uint32_t width, uint32_t source_h, uint32_t source_w, uint32_t heads,
    uint32_t dilation_h, uint32_t dilation_w) {
    if (blockDim.x != 128 || blockDim.y != 1 || gridDim.y != 1 || !q || !k || !v || !output ||
        !heads || source_h < 9 || source_w < 9 || height % source_h || width % source_w ||
        !dilation_h || !dilation_w || height % dilation_h || width % dilation_w ||
        height/dilation_h < 9 || width/dilation_w < 9) { __trap(); return; }
    __shared__ float scores[4][81];
    const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const uint64_t query = uint64_t(blockIdx.x) * 4 + warp;
    if (query >= uint64_t(height) * width * heads) return;
    const uint32_t head = query % heads, y = query / (uint64_t(heads) * width), x = (query / heads) % width;
    const int top = max(0, min(int(y / dilation_h)-4, int(height/dilation_h)-9));
    const int left = max(0, min(int(x / dilation_w)-4, int(width/dilation_w)-9));
    const float qa = q[query * 64 + lane], qb = q[query * 64 + 32 + lane];
    float maximum = -INFINITY;
    for (uint32_t tap = 0; tap < 81; ++tap) {
        const uint32_t sy = ((top + tap/9)*dilation_h + y%dilation_h)/(height/source_h);
        const uint32_t sx = ((left + tap%9)*dilation_w + x%dilation_w)/(width/source_w);
        const uint64_t source = (uint64_t(sy)*source_w + sx)*heads + head;
        float score = fadd_mul_rn(__fmul_rn(qa, k[source*64+lane]), qb, k[source*64+32+lane]);
        for (uint32_t shift = 16; shift; shift /= 2) score = __fadd_rn(score, __shfl_xor_sync(FF_WARP_MASK, score, shift));
        score = __fmul_rn(score, 0.125f);
        if (lane == 0) scores[warp][tap] = score;
        maximum = fmaxf(maximum, score);
    }
    __syncwarp();
    float sum = 0.0f;
    for (uint32_t tap = lane; tap < 81; tap += 32) {
        const float weight = expf(__fsub_rn(scores[warp][tap], maximum));
        scores[warp][tap] = weight;
        sum = __fadd_rn(sum, weight);
    }
    for (uint32_t shift = 16; shift; shift /= 2) sum = __fadd_rn(sum, __shfl_xor_sync(FF_WARP_MASK, sum, shift));
    if (!(sum > 0.0f) || !isfinite(sum)) { __trap(); return; }
    __syncwarp();
    float accum[8] = {};
    for (uint32_t tap = 0; tap < 81; ++tap) {
        const uint32_t sy = ((top + tap/9)*dilation_h + y%dilation_h)/(height/source_h);
        const uint32_t sx = ((left + tap%9)*dilation_w + x%dilation_w)/(width/source_w);
        const uint64_t source = (uint64_t(sy)*source_w + sx)*heads + head;
        const float weight = __fdiv_rn(scores[warp][tap],sum);
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) accum[j] = __fmaf_rn(weight,v[source*256+j*32+lane],accum[j]);
    }
    #pragma unroll
    for (uint32_t j = 0; j < 8; ++j) output[query*256+j*32+lane] = accum[j];
}

// Camera [12] changes from horizontal FOV to focal pixels; [14] is image resolution.
extern "C" __global__ void perspective_focal_f32(float* camera) {
    if (blockDim.x != 1 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || !camera ||
        !isfinite(camera[12]) || !isfinite(camera[14]) || !(camera[12] > 0.0f) ||
        !(camera[12] < 3.14159265358979323846f) || !(camera[14] > 0.0f)) { __trap(); return; }
    const float tangent = tanf(__fmul_rn(camera[12], 0.5f));
    const float focal = __fdiv_rn(__fmul_rn(__fdiv_rn(16.0f, tangent), camera[14]), 32.0f);
    if (!isfinite(focal) || !(focal > 0.0f)) { __trap(); return; }
    camera[12] = focal;
}

// Inclusive XYZ grid, row-major camera inverse [3,4], border bilinear align_corners=false.
// Camera parameters [12 matrix values, focal_pixels, mesh_scale, image_resolution].
template<bool INDEXED>
__device__ __forceinline__ void project_bilinear(const float* input, float* output, const float* camera, const int32_t* coordinates,
    uint32_t grid_side, uint32_t height, uint32_t width, uint32_t channels,
    uint32_t output_channels, uint32_t offset, uint64_t first, uint32_t rows,
    uint32_t add, float divisor) {
    if (!vision_flat_launch() || !input || !output || !camera || grid_side < 2 || !height || !width ||
        !channels || channels > output_channels || offset > output_channels-channels || add > 1 ||
        !(divisor > 0.0f)) { __trap(); return; }
    if constexpr (INDEXED) {
        if (!coordinates) { __trap(); return; }
    }
    const uint64_t count = uint64_t(rows)*channels;
    for (uint64_t i = uint64_t(blockIdx.x)*256+threadIdx.x; i < count; i += uint64_t(gridDim.x)*256) {
        const uint64_t row = first + i/channels;
        const uint32_t c = i%channels;
        uint32_t ix, iy, iz;
        if constexpr (INDEXED) {
            ix = uint32_t(coordinates[row*3]);
            iy = uint32_t(coordinates[row*3+1]);
            iz = uint32_t(coordinates[row*3+2]);
            if (ix >= grid_side || iy >= grid_side || iz >= grid_side) { __trap(); return; }
        } else {
            ix = row/(uint64_t(grid_side)*grid_side);
            iy = (row/grid_side)%grid_side;
            iz = row%grid_side;
        }
        const auto coord = [&](uint32_t j) {
            const float step = __fdiv_rn(2.0f,float(grid_side-1));
            const float v = j < grid_side/2 ? __fmaf_rn(float(j),step,-1.0f) : __fmaf_rn(-float(grid_side-1-j),step,1.0f);
            return __fdiv_rn(__fdiv_rn(v,camera[13]),2.0f);
        };
        const float a=coord(ix), b=-coord(iz), d=coord(iy);
        const auto transform = [&](uint32_t r) {
            return __fadd_rn(fadd_mul_rn(fadd_mul_rn(__fmul_rn(a,camera[r*4]), b, camera[r*4+1]), d, camera[r*4+2]),camera[r*4+3]);
        };
        const float xx=transform(0), yy=transform(1), zz=transform(2);
        const float resolution=camera[14];
        const float focal=camera[12];
        const float denom=__fadd_rn(-zz,1.0e-8f);
        const auto pixel = [&](float camera_coord, uint32_t size) {
            const float projected=__fadd_rn(__fdiv_rn(__fmul_rn(focal,camera_coord),denom),resolution/2.0f);
            const float normalized=fmul_fsub_rn(__fdiv_rn(__fadd_rn(projected,0.5f),resolution), 2.0f, 1.0f);
            return fminf(fmaxf(__fdiv_rn(fmul_fsub_rn(__fadd_rn(normalized,1.0f), float(size), 1.0f),2.0f),0.0f),float(size-1));
        };
        const float px=pixel(xx,width), py=pixel(-yy,height);
        const uint32_t x0=uint32_t(px), y0=uint32_t(py), x1=min(x0+1,width-1), y1=min(y0+1,height-1);
        const float dx=px-float(x0), dy=py-float(y0);
        float val=__fmul_rn(input[(uint64_t(y0)*width+x0)*channels+c],__fmul_rn(1.0f-dx,1.0f-dy));
        val=fadd_mul_rn(val, input[(uint64_t(y0)*width+x1)*channels+c], __fmul_rn(dx,1.0f-dy));
        val=fadd_mul_rn(val, input[(uint64_t(y1)*width+x0)*channels+c], __fmul_rn(1.0f-dx,dy));
        val=fadd_mul_rn(val, input[(uint64_t(y1)*width+x1)*channels+c], __fmul_rn(dx,dy));
        const uint64_t out=row*output_channels+offset+c;
        output[out]=__fdiv_rn(add ? __fadd_rn(output[out],val) : val,divisor);
    }
}

extern "C" __global__ void project_bilinear_f32(const float* input, float* output, const float* camera,
    uint32_t grid_side, uint32_t height, uint32_t width, uint32_t channels,
    uint32_t output_channels, uint32_t offset, uint64_t first, uint32_t rows,
    uint32_t add, float divisor) {
    project_bilinear<false>(input, output, camera, nullptr, grid_side, height, width, channels,
        output_channels, offset, first, rows, add, divisor);
}

// Coordinates are ordered [rows,3] XYZ indices into the inclusive grid.
extern "C" __global__ void project_bilinear_indexed_f32(const float* input, float* output,
    const float* camera, const int32_t* coordinates, uint32_t grid_side, uint32_t height,
    uint32_t width, uint32_t channels, uint32_t output_channels, uint32_t offset,
    uint64_t first, uint32_t rows, uint32_t add, float divisor) {
    project_bilinear<true>(input, output, camera, coordinates, grid_side, height, width, channels,
        output_channels, offset, first, rows, add, divisor);
}

// Pairwise sum of at most 32 dense [heads, rows, columns] parts into a strided tensor.
extern "C" __global__ void sum_parts_f32(const float* input, float* output,
    uint32_t parts, uint32_t heads, uint32_t rows, uint32_t columns,
    uint64_t head_stride, uint64_t row_stride) {
    if (!vision_flat_launch() || !input || !output || !parts || parts > 32 ||
        !heads || !rows || !columns) { __trap(); return; }
    const uint64_t count = uint64_t(heads) * rows * columns;
    for (uint64_t i = uint64_t(blockIdx.x)*256+threadIdx.x; i<count; i+=uint64_t(gridDim.x)*256) {
        float values[32];
        #pragma unroll
        for (uint32_t p=0; p<32; ++p) values[p] = p<parts ? input[uint64_t(p)*count+i] : 0.0f;
        #pragma unroll
        for (uint32_t step=1; step<32; step*=2) {
            #pragma unroll
            for (uint32_t p=0; p<32; p+=2*step) values[p] = __fadd_rn(values[p],values[p+step]);
        }
        const uint64_t row = i/columns;
        output[(row/rows)*head_stride+(row%rows)*row_stride+i%columns] = values[0];
    }
}

// Ordered F32 sum with division on the last view.
extern "C" __global__ void accumulate_mean_f32(const float* input, float* output,
    uint64_t count, uint32_t add, float divisor) {
    if (!vision_flat_launch() || !input || !output || add > 1 || !(divisor > 0.0f)) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x)*256+threadIdx.x; i<count; i+=uint64_t(gridDim.x)*256)
        output[i]=__fdiv_rn(add ? __fadd_rn(output[i],input[i]) : input[i],divisor);
}

// Row-major [rows, inner] times transposed [cols, inner].
extern "C" __global__ __launch_bounds__(256) void linear_ordered_f32(
    const float* x, const float* weight, const float* bias, float* y,
    uint32_t rows, uint32_t cols, uint32_t inner) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 ||
        !x || !weight || !y || !rows || !cols || !inner) { __trap(); return; }
    __shared__ float a[16][33];
    __shared__ float b[32][65];
    const uint32_t row0 = blockIdx.y * 16, col0 = blockIdx.x * 64;
    const uint32_t lane = threadIdx.x % 64, group = threadIdx.x / 64;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t first = 0; first < inner; first += 32) {
        for (uint32_t j = threadIdx.x; j < 16 * 32; j += 256) {
            const uint32_t r = j / 32, k = j % 32;
            a[r][k] = row0 + r < rows && first + k < inner ? x[uint64_t(row0 + r) * inner + first + k] : 0.0f;
        }
        for (uint32_t j = threadIdx.x; j < 64 * 32; j += 256) {
            const uint32_t c = j / 32, k = j % 32;
            b[k][c] = col0 + c < cols && first + k < inner ? weight[uint64_t(col0 + c) * inner + first + k] : 0.0f;
        }
        __syncthreads();
        const uint32_t count = min(32u, inner - first);
        for (uint32_t k = 0; k < count; ++k) {
            const float w = b[k][lane];
            #pragma unroll
            for (uint32_t r = 0; r < 4; ++r) acc[r] = __fmaf_rn(a[group + r * 4][k], w, acc[r]);
        }
        __syncthreads();
    }
    if (col0 + lane < cols) {
        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            const uint32_t row = row0 + group + r * 4;
            if (row < rows) y[uint64_t(row) * cols + col0 + lane] = bias ? __fadd_rn(acc[r], bias[col0 + lane]) : acc[r];
        }
    }
}

extern "C" __global__ void geometric_frequencies_f32(
    float* freqs, uint32_t half, float log_ratio) {
    if (!vision_flat_launch() || !freqs || !half) { __trap(); return; }
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < half; i += gridDim.x * 256) {
        freqs[i] = expf(__fdiv_rn(__fmul_rn(log_ratio, float(i)), float(half)));
    }
}

extern "C" __global__ void lerp_silu_f32(
    float* current, const float* endpoint, float gate, uint32_t count) {
    if (!vision_flat_launch() || !current || !endpoint || !count) { __trap(); return; }
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        const float x = __fadd_rn(current[i], __fmul_rn(gate, __fsub_rn(endpoint[i], current[i])));
        current[i] = __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
    }
}

extern "C" __global__ void sinusoidal_embed_f32(
    const float* t, const float* freqs, float* out,
    uint32_t batch, uint32_t half, int two_pi) {
    if (!vision_flat_launch() || !t || !freqs || !out || !batch || !half) {
        __trap();
        return;
    }
    const uint32_t total = batch * half;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < total; i += gridDim.x * 256) {
        const uint32_t b = i / half;
        const uint32_t d = i % half;
        float arg = __fmul_rn(t[b], freqs[d]);
        if (two_pi) {
            arg = __fmul_rn(__fmul_rn(arg, 2.0f), 3.14159265358979323846f);
        }
        out[b * (2u * half) + d] = cosf(arg);
        out[b * (2u * half) + half + d] = sinf(arg);
    }
}

extern "C" __global__ void pcd_pos_embed_f32(
    const float* points, const float* freqs, float* out,
    uint32_t rows, uint32_t channels, uint32_t freq_dim,
    int version, int accumulate) {
    if (!vision_flat_launch() || !points || !freqs || !out || !rows ||
        !channels || !freq_dim || 6u * freq_dim > channels ||
        (version != 1 && version != 2)) {
        __trap();
        return;
    }
    const uint64_t total = uint64_t(rows) * channels;
    const uint32_t coord_span = 2u * freq_dim;
    const uint32_t active_span = 3u * coord_span;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t r = i / channels;
        const uint32_t c_idx = uint32_t(i % channels);
        float val = 0.0f;
        if (c_idx < active_span) {
            const uint32_t axis = c_idx / coord_span;
            const uint32_t rem = c_idx % coord_span;
            const uint32_t f = rem % freq_dim;
            const bool is_cos = rem >= freq_dim;
            const float x = points[r * 3u + axis];
            float ang = __fmul_rn(x, freqs[f]);
            if (version == 1) {
                ang = __fmul_rn(__fmul_rn(ang, 2.0f), 3.14159265358979323846f);
            } else {
                ang = __fmul_rn(ang, 3.14159265358979323846f);
            }
            val = is_cos ? cosf(ang) : sinf(ang);
        }
        out[i] = accumulate ? __fadd_rn(out[i], val) : val;
    }
}

template<typename T, bool CHECKED>
__device__ __forceinline__ void downcast_f32(
    const float* input, T* output, uint32_t count) {
    if (!vision_flat_launch() || !input || !output || !count) { __trap(); return; }
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        float value = input[i];
        T rounded = CHECKED ? T(value) : ff_f32_to_half<T>(value);
        if constexpr (CHECKED) {
            if (!isfinite(value) || !isfinite(float(rounded))) { __trap(); return; }
        }
        output[i] = rounded;
    }
}

extern "C" __global__ void vision_downcast_f32_to_f16(
    const float* input, __half* output, uint32_t count) {
    downcast_f32<__half, false>(input, output, count);
}

extern "C" __global__ void vision_downcast_f32_to_f16_checked(
    const float* input, __half* output, uint32_t count) {
#if !defined(__HIP__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    downcast_f32<__half, false>(input, output, count);
#else
    downcast_f32<__half, true>(input, output, count);
#endif
}

extern "C" __global__ void vision_downcast_f32_to_bf16_checked(
    const float* input, __nv_bfloat16* output, uint32_t count) {
    downcast_f32<__nv_bfloat16, true>(input, output, count);
}

extern "C" __global__ void vision_silu_f16(const __half* input, __half* output, uint32_t count) {
    if (!vision_flat_launch() || !input || !output || !count) { __trap(); return; }
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        float x = __half2float(input[i]);
        output[i] = ff_f32_to_half<__half>(x / (1.0f + expf(-x)));
    }
}

extern "C" __global__ void zero_head_tail_f16(__half* values, uint32_t count,
    uint32_t width, uint32_t keep) {
    if (!vision_flat_launch() || !values || !count || !width || keep >= width) { __trap(); return; }
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256)
        if (i % width >= keep) values[i] = __float2half_rn(0.0f);
}

extern "C" __global__ void sparse_mean_seeded_f16(const __half* input,
    const uint32_t* offsets, const uint32_t* children, __half* output,
    uint32_t rows, uint32_t width) {
    if (!vision_flat_launch() || !input || !offsets || !children || !output || !rows || !width) {
        __trap(); return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * width;
         i += uint64_t(gridDim.x) * 256) {
        uint32_t r = i / width, c = i % width;
        float sum = 0.0f;
        for (uint32_t j = offsets[r]; j < offsets[r + 1]; ++j)
            sum = __fadd_rn(sum, __half2float(input[uint64_t(children[j]) * width + c]));
        output[i] = ff_f32_to_half<__half>(sum / float(offsets[r + 1] - offsets[r] + 1));
    }
}

extern "C" __global__ void sparse_index_rows_f16(const __half* input,
    const uint32_t* index, __half* output, uint32_t rows, uint32_t width) {
    if (!vision_flat_launch() || !input || !output || !rows || !width) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * width;
         i += uint64_t(gridDim.x) * 256) {
        uint64_t r = i / width;
        output[i] = input[(index ? index[r] : r) * width + i % width];
    }
}

extern "C" __global__ void concat_rows_f16(const __half* first, const __half* second,
    __half* output, uint32_t rows, uint32_t first_width, uint32_t second_width) {
    if (!vision_flat_launch() || !first || !second || !output || !rows ||
        !first_width || !second_width) { __trap(); return; }
    uint64_t width = uint64_t(first_width) + second_width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * width;
         i += uint64_t(gridDim.x) * 256) {
        uint64_t r = i / width, c = i % width;
        output[i] = c < first_width ? first[r * first_width + c]
                                   : second[r * second_width + c - first_width];
    }
}

extern "C" __global__ void indexed_concat_rows_f16(const __half* first, const __half* second,
    const uint32_t* index, __half* output, uint32_t rows, uint32_t parents,
    uint32_t first_width, uint32_t second_width) {
    if (!vision_flat_launch() || !first || !second || !index || !output || !rows ||
        !parents || !first_width || !second_width) { __trap(); return; }
    const uint64_t width = uint64_t(first_width) + second_width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * width;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t r = index[i / width], c = i % width;
        if (r >= parents) { __trap(); return; }
        output[i] = c < first_width ? first[r * first_width + c]
                                   : second[r * second_width + c - first_width];
    }
}

extern "C" __global__ void concat_rows_broadcast_f32(const float* first, const float* second,
    float* output, uint32_t rows, uint32_t first_width, uint32_t second_width) {
    if (!vision_flat_launch() || !first || !second || !output || !rows ||
        !first_width || !second_width) { __trap(); return; }
    uint64_t width = uint64_t(first_width) + second_width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * width;
         i += uint64_t(gridDim.x) * 256) {
        uint64_t r = i / width, c = i % width;
        float value = c < first_width ? first[r * first_width + c] : second[c - first_width];
        if (!isfinite(value)) { __trap(); return; }
        output[i] = value;
    }
}

template <typename T, bool K_HEAD_MAJOR = false>
__device__ __forceinline__ void qkv_unpack_hm_impl(
    const T* packed, T* q_out, T* k_out, T* v_hm_out,
    uint32_t batch, uint32_t seq_len, uint32_t heads, uint32_t dim, int parts) {
    if (!vision_flat_launch() || !packed || !k_out || !v_hm_out ||
        !batch || !seq_len || !heads || !dim ||
        (parts != 2 && parts != 3) || (parts == 3 && !q_out)) {
        __trap();
        return;
    }
    const uint32_t hd = heads * dim;
    const uint64_t rows = uint64_t(batch) * seq_len;
    const uint64_t total = rows * hd;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t row = i / hd;
        const uint32_t rem = uint32_t(i % hd);
        const uint32_t h = rem / dim;
        const uint32_t d = rem % dim;
        const uint32_t b = uint32_t(row / seq_len);
        const uint32_t l = uint32_t(row % seq_len);
        const uint64_t hm_idx =
            ((uint64_t(b * heads + h) * seq_len + l) * dim) + d;
        if (parts == 3) {
            const uint64_t base = row * (3ull * hd);
            q_out[i] = packed[base + rem];
            k_out[K_HEAD_MAJOR ? hm_idx : i] = packed[base + hd + rem];
            v_hm_out[hm_idx] = packed[base + 2ull * hd + rem];
        } else {
            const uint64_t base = row * (2ull * hd);
            k_out[K_HEAD_MAJOR ? hm_idx : i] = packed[base + rem];
            v_hm_out[hm_idx] = packed[base + hd + rem];
        }
    }
}

extern "C" __global__ void qkv_unpack_hm_f16(
    const __half* packed, __half* q_out, __half* k_out, __half* v_hm_out,
    uint32_t batch, uint32_t seq_len, uint32_t heads, uint32_t dim, int parts) {
    qkv_unpack_hm_impl(packed, q_out, k_out, v_hm_out, batch, seq_len, heads, dim, parts);
}

extern "C" __global__ void qkv_gather_head_major_f16(
    const __half* input, const uint32_t* source, __half* q, __half* k, __half* v,
    uint32_t input_rows, uint32_t rows, uint32_t heads, uint32_t dim) {
    if (!vision_flat_launch() || !input || !source || !q || !k || !v ||
        !input_rows || !rows || !heads || !dim) { __trap(); return; }
    const uint64_t width = uint64_t(heads) * dim, count = uint64_t(rows) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t row = i / width, channel = i % width, original = source[row];
        if (original >= input_rows) { __trap(); return; }
        const uint64_t base = uint64_t(original) * 3 * width;
        const uint64_t target = (uint64_t(channel / dim) * rows + row) * dim + channel % dim;
        q[i] = input[base + channel];
        k[target] = input[base + width + channel];
        v[target] = input[base + 2 * width + channel];
    }
}

extern "C" __global__ void qkv_unpack_hm_bf16(
    const __nv_bfloat16* packed, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_hm_out,
    uint32_t batch, uint32_t seq_len, uint32_t heads, uint32_t dim, int parts) {
    qkv_unpack_hm_impl(packed, q_out, k_out, v_hm_out, batch, seq_len, heads, dim, parts);
}

extern "C" __global__ void sparse_gather_f16(
    const __half* x, const int32_t* neighbours, __half* columns,
    uint32_t sites, uint32_t channels, uint32_t first, uint32_t rows) {
    if (!vision_flat_launch() || !x || !neighbours || !columns || !sites || !channels ||
        !rows || uint64_t(first) + rows > sites) { __trap(); return; }
    const uint64_t width = uint64_t(27) * channels, count = uint64_t(rows) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t row = first + uint32_t(i / width);
        const uint32_t tap = uint32_t((i % width) / channels), channel = uint32_t(i % channels);
        const int32_t source = neighbours[uint64_t(row) * 27 + tap];
        if (source < -1 || (source >= 0 && uint32_t(source) >= sites)) { __trap(); return; }
        columns[i] = source < 0 ? __float2half_rn(0.0f) : x[uint64_t(source) * channels + channel];
    }
}

extern "C" __global__ void sparse_gather_bias_f16x8(
    const __half* x, const int32_t* neighbours, __half* columns,
    const __half* bias, __half* output, uint32_t sites, uint32_t channels,
    uint32_t first, uint32_t rows, uint32_t out_channels) {
    if (!vision_flat_launch() || !x || !neighbours || !columns || !bias || !output ||
        !sites || !channels || channels % 8 || !rows || !out_channels ||
        uint64_t(first) + rows > sites ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(columns)) & 15)) {
        __trap(); return;
    }
    const uint64_t groups = channels / 8, width = 27 * groups;
    const uint64_t begin = uint64_t(blockIdx.x) * 256 + threadIdx.x;
    const uint64_t step = uint64_t(gridDim.x) * 256;
    const uint4* input = reinterpret_cast<const uint4*>(x);
    uint4* bank = reinterpret_cast<uint4*>(columns);
    for (uint64_t i = begin; i < uint64_t(rows) * width; i += step) {
        const uint32_t row = first + uint32_t(i / width);
        const uint32_t tap = uint32_t((i % width) / groups);
        const uint32_t channel = uint32_t(i % groups);
        const int32_t source = neighbours[uint64_t(row) * 27 + tap];
        if (source < -1 || (source >= 0 && uint32_t(source) >= sites)) { __trap(); return; }
        bank[i] = source < 0 ? make_uint4(0, 0, 0, 0) : input[uint64_t(source) * groups + channel];
    }
    for (uint64_t i = begin; i < uint64_t(rows) * out_channels; i += step) {
        output[i] = bias[i % out_channels];
    }
}

template<class T>
__device__ __forceinline__ void sparse_gather_promoted(
    const T* x, const int32_t* neighbours, float* columns,
    uint32_t sites, uint32_t channels, uint32_t first, uint32_t rows) {
    if (!vision_flat_launch() || !x || !neighbours || !columns || !sites || !channels ||
        !rows || uint64_t(first) + rows > sites) { __trap(); return; }
    const uint64_t width = uint64_t(27) * channels, count = uint64_t(rows) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t row = first + uint32_t(i / width);
        const uint32_t tap = uint32_t((i % width) / channels), channel = uint32_t(i % channels);
        const int32_t source = neighbours[uint64_t(row) * 27 + tap];
        if (source < -1 || (source >= 0 && uint32_t(source) >= sites)) { __trap(); return; }
        columns[i] = source < 0 ? 0.0f : float(x[uint64_t(source) * channels + channel]);
    }
}

extern "C" __global__ void sparse_gather_f32(
    const float* x, const int32_t* neighbours, float* columns,
    uint32_t sites, uint32_t channels, uint32_t first, uint32_t rows) {
    sparse_gather_promoted(x, neighbours, columns, sites, channels, first, rows);
}

extern "C" __global__ void sparse_gather_f16_to_f32(
    const __half* x, const int32_t* neighbours, float* columns,
    uint32_t sites, uint32_t channels, uint32_t first, uint32_t rows) {
    sparse_gather_promoted(x, neighbours, columns, sites, channels, first, rows);
}

template<class T>
__device__ __forceinline__ void sparse_conv_store(
    const float* product, const float* bias, T* output,
    uint64_t first, uint32_t rows, uint32_t channels) {
    if (!vision_flat_launch() || !product || !bias || !output || !rows || !channels) { __trap(); return; }
    const uint64_t count = uint64_t(rows) * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        output[first * channels + i] = ff_f32_to_half<T>(__fadd_rn(product[i], bias[i % channels]));
    }
}

extern "C" __global__ void sparse_conv_store_f32(
    const float* product, const float* bias, float* output,
    uint64_t first, uint32_t rows, uint32_t channels) {
    sparse_conv_store(product, bias, output, first, rows, channels);
}

extern "C" __global__ void sparse_conv_store_f16(
    const float* product, const float* bias, __half* output,
    uint64_t first, uint32_t rows, uint32_t channels) {
    sparse_conv_store(product, bias, output, first, rows, channels);
}

template<class T>
__device__ __forceinline__ void batch_group_moments_scatter(
    const T* input, const uint32_t* offsets, float* partials,
    uint32_t batches, uint32_t channels, uint32_t groups,
    uint32_t group_first, uint32_t group_count, uint32_t tiles, uint32_t tile) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != batches || gridDim.z != 1 || !input || !offsets || !partials ||
        !channels || !groups || channels % groups || !group_count || group_count > 8 ||
        group_first + group_count > groups || tile >= tiles) { __trap(); return; }
    const uint32_t batch = blockIdx.y, first = offsets[batch], end = offsets[batch + 1];
    const uint32_t width = channels / groups;
    const uint64_t count = uint64_t(end - first) * group_count;
    // Per-thread per-group partials, accumulated in ascending element order;
    // slot layout partials[2 * ((bg * tiles + tile) * gridDim.x + blockIdx.x)].
    float sums[8] = {}, squares[8] = {};
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t local = uint32_t(i % group_count);
        const uint32_t group = group_first + local;
        const uint64_t at = uint64_t(first + i / group_count) * channels + group * width;
        float sum = 0.0f, square = 0.0f;
        for (uint32_t channel = 0; channel < width; ++channel) {
            const float x = float(input[at + channel]);
            sum = __fadd_rn(sum, x);
            square = fadd_mul_rn(square, x, x);
        }
        sums[local] = __fadd_rn(sums[local], sum);
        squares[local] = __fadd_rn(squares[local], square);
    }
    __shared__ float staged[2][8][256];
    for (uint32_t local = 0; local < group_count; ++local) {
        staged[0][local][threadIdx.x] = sums[local];
        staged[1][local][threadIdx.x] = squares[local];
    }
    __syncthreads();
    if (threadIdx.x < group_count) {
        double sum = 0.0, square = 0.0;
        for (uint32_t thread = 0; thread < 256; ++thread) {
            sum += double(staged[0][threadIdx.x][thread]);
            square += double(staged[1][threadIdx.x][thread]);
        }
        const uint64_t bg = uint64_t(batch) * groups + group_first + threadIdx.x;
        const uint64_t slot = (bg * tiles + tile) * gridDim.x + blockIdx.x;
        partials[2 * slot] = float(sum);
        partials[2 * slot + 1] = float(square);
    }
}

extern "C" __global__ void batch_group_moments_scatter_f32(
    const float* input, const uint32_t* offsets, float* partials,
    uint32_t batches, uint32_t channels, uint32_t groups,
    uint32_t group_first, uint32_t group_count, uint32_t tiles, uint32_t tile) {
    batch_group_moments_scatter(input, offsets, partials, batches, channels, groups,
                                group_first, group_count, tiles, tile);
}

extern "C" __global__ void batch_group_moments_scatter_f16(
    const __half* input, const uint32_t* offsets, float* partials,
    uint32_t batches, uint32_t channels, uint32_t groups,
    uint32_t group_first, uint32_t group_count, uint32_t tiles, uint32_t tile) {
    batch_group_moments_scatter(input, offsets, partials, batches, channels, groups,
                                group_first, group_count, tiles, tile);
}

extern "C" __global__ void batch_group_moments_finish_f32(
    const float* partials, const uint32_t* offsets, float* moments,
    uint32_t batches, uint32_t channels, uint32_t groups, float eps,
    uint32_t tiles, uint32_t reduce_blocks) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1 ||
        gridDim.y != 1 || !partials || !offsets || !moments || !channels || !groups ||
        channels % groups || !(eps > 0.0f) || !tiles || !reduce_blocks) { __trap(); return; }
    const uint64_t bg = blockIdx.x;
    const uint32_t batch = uint32_t(bg / groups);
    const uint64_t count = uint64_t(offsets[batch + 1] - offsets[batch]) * (channels / groups);
    // Fixed-order merge: each thread sums one contiguous slot range in
    // ascending slot order, thread 0 merges the thread partials ascending.
    const uint64_t slots = uint64_t(tiles) * reduce_blocks;
    const uint32_t lane_count = uint32_t((slots + 255) / 256);
    const uint64_t begin = uint64_t(threadIdx.x) * lane_count;
    const uint64_t end = min(uint64_t(begin + lane_count), slots);
    double sum = 0.0, squares = 0.0;
    for (uint64_t slot = begin; slot < end; ++slot) {
        const uint64_t at = (bg * tiles) * reduce_blocks + slot;
        sum += double(partials[2 * at]);
        squares += double(partials[2 * at + 1]);
    }
    __shared__ double staged[2][256];
    staged[0][threadIdx.x] = sum;
    staged[1][threadIdx.x] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (uint32_t thread = 1; thread < 256; ++thread) {
            sum += staged[0][thread];
            squares += staged[1][thread];
        }
        const double denominator = double(__fadd_rn(float(count), eps));
        const double mean = sum / denominator;
        // The per-element squares are F32-rounded, so for constant inputs the
        // second moment can sit below the double mean square; clamp before eps.
        const double centered = squares / denominator - mean * mean;
        const float variance = float(centered < 0.0 ? 0.0 : centered);
        moments[2 * bg] = float(mean);
        moments[2 * bg + 1] = rsqrtf(__fadd_rn(variance, eps));
    }
}

template<class T, class O>
__device__ __forceinline__ void batch_group_norm(
    const T* input, const uint32_t* offsets, const float* moments,
    const float* weight, const float* bias, O* output,
    uint32_t batches, uint32_t channels, uint32_t groups) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != batches || gridDim.z != 1 || !input || !offsets || !moments ||
        !weight || !bias || !output || !channels || !groups || channels % groups) { __trap(); return; }
    const uint32_t batch = blockIdx.y, first = offsets[batch], end = offsets[batch + 1];
    const uint64_t count = uint64_t(end - first) * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t channel = i % channels, group = channel / (channels / groups);
        const uint64_t bg = uint64_t(batch) * groups + group;
        const uint64_t at = uint64_t(first) * channels + i;
        const float centered = __fsub_rn(float(input[at]), moments[2 * bg]);
        const float normalized = __fmul_rn(centered, moments[2 * bg + 1]);
        output[at] = ff_f32_to_half<O>(fmul_fadd_rn(normalized, weight[channel], bias[channel]));
    }
}

extern "C" __global__ void batch_group_norm_f32(
    const float* input, const uint32_t* offsets, const float* moments,
    const float* weight, const float* bias, float* output,
    uint32_t batches, uint32_t channels, uint32_t groups) {
    batch_group_norm(input, offsets, moments, weight, bias, output, batches, channels, groups);
}

extern "C" __global__ void batch_group_norm_f16(
    const __half* input, const uint32_t* offsets, const float* moments,
    const float* weight, const float* bias, __half* output,
    uint32_t batches, uint32_t channels, uint32_t groups) {
    batch_group_norm(input, offsets, moments, weight, bias, output, batches, channels, groups);
}

extern "C" __global__ void batch_group_norm_f16_to_f32(
    const __half* input, const uint32_t* offsets, const float* moments,
    const float* weight, const float* bias, float* output,
    uint32_t batches, uint32_t channels, uint32_t groups) {
    batch_group_norm(input, offsets, moments, weight, bias, output, batches, channels, groups);
}

template<class T>
__device__ __forceinline__ void swish_rounded(const T* input, T* output, uint64_t count) {
    if (!vision_flat_launch() || !input || !output || !count) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const float x = float(input[i]);
        const T sigmoid = ff_f32_to_half<T>(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x))));
        output[i] = ff_f32_to_half<T>(__fmul_rn(x, float(sigmoid)));
    }
}

extern "C" __global__ void swish_rounded_f16(const __half* input, __half* output, uint64_t count) {
    swish_rounded(input, output, count);
}

extern "C" __global__ void swish_rounded_f32(const float* input, float* output, uint64_t count) {
    swish_rounded(input, output, count);
}

extern "C" __global__ void residual_add_f16_to_f32(
    float* residual, const __half* branch, uint64_t count) {
    if (!vision_flat_launch() || !residual || !branch || !count) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256)
        residual[i] = __fadd_rn(residual[i], __half2float(branch[i]));
}

extern "C" __global__ void corner_attributes_f32(float* fields, uint32_t rows) {
    if (!vision_flat_launch() || !fields || !rows) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * 32;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t at = (i / 32) * 40 + 8 + i % 32;
        fields[at] = tanhf(fields[at]);
    }
}

// Fields = [8 sign logits,8 activated distances,24 activated XYZ offsets].
extern "C" __global__ void sparse_corner_mean_f32(
    const float* fields, const uint64_t* offsets, const uint32_t* contributors,
    uint32_t cubes, uint32_t corners, float* means) {
    if (!vision_flat_launch() || !fields || !offsets || !contributors || !cubes || !corners || !means) { __trap(); return; }
    for (uint64_t row = uint64_t(blockIdx.x) * 256 + threadIdx.x; row < corners;
         row += uint64_t(gridDim.x) * 256) {
        const uint64_t first = offsets[row], end = offsets[row + 1];
        if (first >= end || end > uint64_t(cubes) * 8 || end - first > 8) { __trap(); return; }
        float sums[5] = {0,0,0,0,0};
        for (uint64_t i = first; i < end; ++i) {
            const uint32_t source = contributors[i], cube = source / 8, corner = source % 8;
            if (cube >= cubes) { __trap(); return; }
            const float* f = fields + uint64_t(cube) * 40;
            const float logit = f[corner], sdf = f[8 + corner];
            float v[5] = {1.0f / (1.0f + expf(-logit)), sdf, 0,0,0};
            if (!isfinite(logit) || !isfinite(sdf)) { __trap(); return; }
            for (int a = 0; a < 3; ++a) {
                const float offset = f[16 + corner * 3 + a];
                if (!isfinite(offset)) { __trap(); return; }
                v[2 + a] = __fmul_rn(offset, 0.5f);
            }
            for (int c = 0; c < 5; ++c) sums[c] = __fadd_rn(sums[c], v[c]);
        }
        for (int c = 0; c < 5; ++c) {
            const float value = __fdiv_rn(sums[c], float(end - first));
            if (!isfinite(value)) { __trap(); return; }
            means[row * 5 + c] = value;
        }
    }
}

// Mean channels = [probability,distance,dx,dy,dz]; matrix is row-major [4,4].
extern "C" __global__ void sparse_corner_world_f32(
    const int32_t* grid, const float* means, const float* matrix, uint32_t corners,
    float* positions, float* scalar) {
    if (!vision_flat_launch() || !grid || !means || !matrix || !corners || !positions || !scalar) { __trap(); return; }
    for (uint64_t row = uint64_t(blockIdx.x) * 256 + threadIdx.x; row < corners;
         row += uint64_t(gridDim.x) * 256) {
        float p[3];
        for (int a = 0; a < 3; ++a) p[a] = __fadd_rn(float(grid[row * 4 + a + 1]), means[row * 5 + a + 2]);
        for (int a = 0; a < 3; ++a) {
            float value = __fmul_rn(matrix[a * 4], p[0]);
            value = fadd_mul_rn(value, matrix[a * 4 + 1], p[1]);
            value = fadd_mul_rn(value, matrix[a * 4 + 2], p[2]);
            value = __fadd_rn(value, matrix[a * 4 + 3]);
            if (!isfinite(value)) { __trap(); return; }
            positions[row * 3 + a] = value;
        }
        const float distance = fabsf(means[row * 5 + 1]);
        scalar[row] = means[row * 5] >= 0.5f ? distance : -distance;
    }
}

extern "C" __global__ void channel_to_spatial_f16(
    const __half* x, const uint32_t* source, __half* y,
    uint32_t parents, uint32_t rows, uint32_t input_channels, uint32_t channels, int add) {
    if (!vision_flat_launch() || !x || !source || !y || !parents || !rows || !input_channels || !channels || channels % input_channels || add < 0 || add > 1) { __trap(); return; }
    const uint64_t count = uint64_t(rows) * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t row = i / channels;
        const uint32_t parent = source[2 * row], child = source[2 * row + 1];
        if (parent >= parents || child >= 8) { __trap(); return; }
        const __half value = x[(uint64_t(parent) * 8 + child) * input_channels + (i % channels) / (channels / input_channels)];
        y[i] = add ?
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
            ff_f32_to_half<__half>(__fadd_rn(__half2float(y[i]), __half2float(value)))
#else
            __hadd(y[i], value)
#endif
            : value;
    }
}

extern "C" __global__ void vision_upcast_f16_to_f32(
    const __half* input, float* output, uint32_t count) {
    vision_upcast(input, output, count);
}

extern "C" __global__ void activation_f16(
    const __half* input, __half* output, uint32_t rows, uint32_t width, int mode) {
    activation(input,output,rows,width,mode);
}

extern "C" __global__ void pixel_shuffle_3d_f16(
    const __half* x, __half* y, uint32_t side, uint32_t channels) {
    if (!vision_flat_launch() || !x || !y || !side || !channels) { __trap(); return; }
    const uint64_t out = uint64_t(side) * 2, count = out * out * out * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t c = i % channels, p = i / channels;
        const uint64_t ix = p % out, iy = (p / out) % out, iz = p / (out * out);
        const uint64_t parent = (iz / 2 * side + iy / 2) * side + ix / 2;
        const uint64_t child = (iz % 2) * 4 + (iy % 2) * 2 + ix % 2;
        y[i] = x[(parent * channels + c) * 8 + child];
    }
}

extern "C" __global__ void activation_f32(
    const float* input, float* output, uint32_t rows, uint32_t width, int mode) {
    activation(input,output,rows,width,mode);
}

// Eight consecutive F32 logit rows become one F32 probability row.
extern "C" __global__ void sigmoid_avg_pool_f32(
    const float* logits, float* probs, uint32_t groups, uint32_t width) {
    const uint64_t count = uint64_t(groups) * width;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t group = i / width;
        const uint32_t speaker = i % width;
        float sum = 0.0f;
        for (uint32_t phase = 0; phase < 8; ++phase) {
            const float x = logits[(uint64_t(group) * 8 + phase) * width + speaker];
            sum += 1.0f / (1.0f + expf(-x));
        }
        probs[i] = sum / 8.0f;
    }
}

extern "C" __global__ void kv_unpack_head_major_f16(
    const __half* packed, __half* q, __half* k, __half* v,
    uint32_t batch, uint32_t rows, uint32_t heads, uint32_t dim, int parts) {
    if (parts != 2) { __trap(); return; }
    qkv_unpack_hm_impl<__half, true>(packed, q, k, v, batch, rows, heads, dim, parts);
}

// Sorted rows are [batch,x,y,z,input_row]; coordinates are nonnegative I32.
__device__ __forceinline__ int sparse_coordinate_row(
    const int32_t* sorted, uint32_t rows, const int32_t point[4]) {
    uint32_t lo = 0, hi = rows;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        int comparison = 0;
        for (int axis = 0; axis < 4 && comparison == 0; ++axis) {
            const int32_t v = sorted[uint64_t(mid) * 5 + axis];
            comparison = v < point[axis] ? -1 : v > point[axis] ? 1 : 0;
        }
        if (comparison == 0) return sorted[uint64_t(mid) * 5 + 4];
        if (comparison < 0) lo = mid + 1;
        else hi = mid;
    }
    return -1;
}

// One thread a (site, tap) in the published [kx,ky,kz] tap order; a slot is the row of the
// site at the neighbour coordinate or -1. The z, y and x of every site stay below I32::MAX.
extern "C" __global__ void sparse_neighbour_map(
    const int32_t* coordinates, const int32_t* sorted, int32_t* map,
    uint32_t rows, uint32_t count) {
    if (!vision_flat_launch() || !coordinates || !sorted || !map || !rows || !count) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * 27;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t row = i / 27;
        const uint32_t tap = uint32_t(i % 27);
        int32_t point[4];
        for (int axis = 0; axis < 4; ++axis) point[axis] = coordinates[row * 4 + axis];
        point[1] += int32_t(tap / 9) - 1;
        point[2] += int32_t((tap / 3) % 3) - 1;
        point[3] += int32_t(tap % 3) - 1;
        map[i] = sparse_coordinate_row(sorted, count, point);
    }
}

// Edge ID = 3*input_row+axis; quad order is [base,+second,+first,+both].
extern "C" __global__ void sparse_cube_edge_ids(
    const int32_t* coordinates, const int32_t* sorted, const uint8_t* flags,
    uint32_t rows, int32_t* quads, uint64_t* face_counts) {
    if (!vision_flat_launch() || !coordinates || !sorted || !flags || !rows || !quads || !face_counts) { __trap(); return; }
    for (uint64_t edge = uint64_t(blockIdx.x) * 256 + threadIdx.x; edge < uint64_t(rows) * 3;
         edge += uint64_t(gridDim.x) * 256) {
        face_counts[edge] = 0;
        if (!flags[edge]) continue;
        const uint32_t row = edge / 3, axis = edge % 3;
        const int a = (axis + 1) % 3 + 1, b = (axis + 2) % 3 + 1;
        int32_t p[4];
        for (int j = 0; j < 4; ++j) p[j] = coordinates[uint64_t(row) * 4 + j];
        if (p[a] == INT32_MAX || p[b] == INT32_MAX) { __trap(); return; }
        int32_t q[4] = {int32_t(row), -1, -1, -1};
        ++p[b]; q[1] = sparse_coordinate_row(sorted, rows, p);
        --p[b]; ++p[a]; q[2] = sparse_coordinate_row(sorted, rows, p);
        ++p[b]; q[3] = sparse_coordinate_row(sorted, rows, p);
        if (q[1] < 0 || q[2] < 0 || q[3] < 0) continue;
        for (int j = 0; j < 4; ++j) quads[edge * 4 + j] = q[j];
        face_counts[edge] = 2;
    }
}

extern "C" __global__ void cube_sign_masks_f32(
    const float* scalar, const uint32_t* cubes, uint32_t rows, uint32_t corners, uint8_t* masks) {
    if (!vision_flat_launch() || !scalar || !cubes || !rows || !corners || !masks) { __trap(); return; }
    for (uint64_t row = uint64_t(blockIdx.x) * 256 + threadIdx.x; row < rows;
         row += uint64_t(gridDim.x) * 256) {
        uint8_t mask = 0;
        for (int c = 0; c < 8; ++c) {
            const uint32_t corner = cubes[row * 8 + c];
            if (corner >= corners || !isfinite(scalar[corner])) { __trap(); return; }
            mask |= uint8_t(scalar[corner] < 0.0f) << c;
        }
        masks[row] = mask;
    }
}

// Table rows = [12 edge-component IDs,component count,alternating-face bits].
extern "C" __global__ void cube_resolved_components_u8(
    const int32_t* coordinates, const int32_t* sorted, const uint8_t* masks,
    const int8_t* table, uint32_t rows, uint8_t* resolved, uint64_t* counts) {
    if (!vision_flat_launch() || !coordinates || !sorted || !masks || !table || !rows || !resolved || !counts) { __trap(); return; }
    for (uint64_t row = uint64_t(blockIdx.x) * 256 + threadIdx.x; row < rows;
         row += uint64_t(gridDim.x) * 256) {
        const uint8_t mask = masks[row], critical = uint8_t(table[uint32_t(mask) * 14 + 13]);
        bool split = false;
        for (int a = 0; a < 3; ++a) {
            for (int side = 0; side < 2; ++side) {
                if (!(critical & (1 << (2 * a + side)))) continue;
                int32_t p[4];
                for (int j = 0; j < 4; ++j) p[j] = coordinates[row * 4 + j];
                if (p[a + 1] == INT32_MAX && side) { __trap(); return; }
                p[a + 1] += side ? 1 : -1;
                const int other = sparse_coordinate_row(sorted, rows, p);
                if (other >= 0 && (uint8_t(table[uint32_t(masks[other]) * 14 + 13]) & (1 << (2 * a + 1 - side)))) split = true;
            }
        }
        const uint8_t result = split ? uint8_t(mask ^ 255) : mask;
        const int count = table[uint32_t(result) * 14 + 12];
        if (count < 0 || count > 4) { __trap(); return; }
        resolved[row] = result;
        counts[row] = uint64_t(count);
    }
}

__device__ __forceinline__ uint32_t cube_edge_lower(uint32_t edge) {
    const uint32_t axis = edge / 4, packed = edge % 4;
    return (packed & ((1u << axis) - 1)) | ((packed >> axis) << (axis + 1));
}

extern "C" __global__ void cube_dual_vertices_f32(
    const float* positions, const float* scalar, const uint32_t* cubes,
    const uint8_t* resolved, const int8_t* table, const uint64_t* offsets,
    uint32_t rows, uint32_t corners, uint64_t capacity, float* vertices) {
    if (!vision_flat_launch() || !positions || !scalar || !cubes || !resolved || !table || !offsets || !rows || !corners || !capacity || !vertices) { __trap(); return; }
    for (uint64_t row = uint64_t(blockIdx.x) * 256 + threadIdx.x; row < rows;
         row += uint64_t(gridDim.x) * 256) {
        const int8_t* components = table + uint32_t(resolved[row]) * 14;
        const uint64_t first = offsets[row], end = offsets[row + 1];
        if (end < first || end > capacity || end - first != uint32_t(components[12])) { __trap(); return; }
        for (int group = 0; group < components[12]; ++group) {
            float base[3] = {0,0,0}, sums[3] = {0,0,0};
            uint32_t count = 0;
            for (uint32_t edge = 0; edge < 12; ++edge) {
                if (components[edge] != group) continue;
                const uint32_t lower = cube_edge_lower(edge), upper = lower | (1u << (edge / 4));
                const uint32_t a = cubes[row * 8 + lower], b = cubes[row * 8 + upper];
                if (a >= corners || b >= corners) { __trap(); return; }
                const float sa = scalar[a], sb = scalar[b], denominator = __fsub_rn(sa, sb);
                if ((sa < 0.0f) == (sb < 0.0f) || denominator == 0.0f) { __trap(); return; }
                const float t = __fdiv_rn(sa, denominator);
                for (int j = 0; j < 3; ++j) {
                    const float pa = positions[uint64_t(a) * 3 + j], pb = positions[uint64_t(b) * 3 + j];
                    const float point = __fmaf_rn(t, __fsub_rn(pb, pa), pa);
                    if (!isfinite(point)) { __trap(); return; }
                    if (!count) base[j] = point;
                    sums[j] = __fadd_rn(sums[j], __fsub_rn(point, base[j]));
                }
                ++count;
            }
            if (!count) { __trap(); return; }
            for (int j = 0; j < 3; ++j) {
                vertices[(first + group) * 3 + j] = __fadd_rn(base[j], __fdiv_rn(sums[j], float(count)));
            }
        }
    }
}

extern "C" __global__ void sparse_cube_component_edge_ids(
    const int32_t* coordinates, const int32_t* sorted, const uint32_t* cubes,
    const float* scalar, const uint8_t* resolved, const int8_t* table,
    const uint64_t* vertex_offsets, uint32_t rows, int32_t* quads,
    uint64_t* face_counts, uint8_t* diagonal) {
    if (!vision_flat_launch() || !coordinates || !sorted || !cubes || !scalar || !resolved || !table || !vertex_offsets || !rows || !quads || !face_counts || !diagonal) { __trap(); return; }
    for (uint64_t edge = uint64_t(blockIdx.x) * 256 + threadIdx.x; edge < uint64_t(rows) * 3;
         edge += uint64_t(gridDim.x) * 256) {
        face_counts[edge] = 0;
        const uint32_t row = edge / 3, axis = edge % 3;
        const int b = (axis + 1) % 3, c = (axis + 2) % 3;
        const uint32_t lower = (1u << b) | (1u << c), upper = lower | (1u << axis);
        const float start = scalar[cubes[uint64_t(row) * 8 + lower]], stop = scalar[cubes[uint64_t(row) * 8 + upper]];
        if ((start < 0.0f) == (stop < 0.0f)) continue;
        int32_t p[4];
        for (int j = 0; j < 4; ++j) p[j] = coordinates[uint64_t(row) * 4 + j];
        if (p[b + 1] == INT32_MAX || p[c + 1] == INT32_MAX) { __trap(); return; }
        int32_t adjacent[4] = {int32_t(row), -1, -1, -1};
        ++p[b + 1]; adjacent[1] = sparse_coordinate_row(sorted, rows, p);
        ++p[c + 1]; adjacent[2] = sparse_coordinate_row(sorted, rows, p);
        --p[b + 1]; adjacent[3] = sparse_coordinate_row(sorted, rows, p);
        if (adjacent[1] < 0 || adjacent[2] < 0 || adjacent[3] < 0) continue;
        int32_t cyclic[4];
        for (int j = 0; j < 4; ++j) {
            const uint32_t local = (j == 0 || j == 3 ? 1u << b : 0) | (j < 2 ? 1u << c : 0);
            const uint32_t packed = (local & ((1u << axis) - 1)) | ((local >> (axis + 1)) << axis);
            const uint32_t other = uint32_t(adjacent[j]);
            const int component = table[uint32_t(resolved[other]) * 14 + axis * 4 + packed];
            if (component < 0 || vertex_offsets[other] + component >= vertex_offsets[rows]) { __trap(); return; }
            cyclic[j] = int32_t(vertex_offsets[other] + component);
        }
        if (start > 0.0f) {
            const int32_t a = cyclic[0], b = cyclic[1];
            cyclic[0] = cyclic[3]; cyclic[1] = cyclic[2]; cyclic[2] = b; cyclic[3] = a;
        }
        quads[edge * 4] = cyclic[0]; quads[edge * 4 + 1] = cyclic[1];
        quads[edge * 4 + 2] = cyclic[3]; quads[edge * 4 + 3] = cyclic[2];
        diagonal[edge] = axis != 1;
        face_counts[edge] = 2;
    }
}

// 1024-element exclusive scan per CTA; output[count] is set for a single tile.
extern "C" __global__ void exclusive_scan_u64(
    const uint64_t* input, uint64_t* output, uint64_t* totals, uint32_t count) {
    if (!vision_flat_launch() || !input || !output || !totals || !count || gridDim.x != (uint64_t(count) + 1023) / 1024) { __trap(); return; }
    __shared__ uint64_t values[1024];
    const uint32_t tid = threadIdx.x;
    const uint64_t first = uint64_t(blockIdx.x) * 1024;
    for (uint32_t j = tid; j < 1024; j += 256) values[j] = first + j < count ? input[first + j] : 0;
    __syncthreads();
    for (uint32_t stride = 1; stride < 1024; stride *= 2) {
        for (uint32_t j = (tid + 1) * stride * 2 - 1; j < 1024; j += 256 * stride * 2) {
            const uint64_t sum = values[j] + values[j - stride];
            if (sum < values[j]) { __trap(); return; }
            values[j] = sum;
        }
        __syncthreads();
    }
    if (tid == 0) {
        totals[blockIdx.x] = values[1023];
        if (gridDim.x == 1) output[count] = values[1023];
        values[1023] = 0;
    }
    __syncthreads();
    for (uint32_t stride = 512; stride > 0; stride /= 2) {
        for (uint32_t j = (tid + 1) * stride * 2 - 1; j < 1024; j += 256 * stride * 2) {
            const uint64_t left = values[j - stride];
            values[j - stride] = values[j];
            values[j] += left;
        }
        __syncthreads();
    }
    for (uint32_t j = tid; j < 1024; j += 256) if (first + j < count) output[first + j] = values[j];
}

extern "C" __global__ void add_scan_offsets_u64(
    uint64_t* output, const uint64_t* tile_offsets, uint32_t count) {
    if (!vision_flat_launch() || !output || !tile_offsets || !count) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i <= count;
         i += uint64_t(gridDim.x) * 256) {
        if (i == count) output[i] = tile_offsets[(uint64_t(count) + 1023) / 1024];
        else {
            const uint64_t value = output[i] + tile_offsets[i / 1024];
            if (value < output[i]) { __trap(); return; }
            output[i] = value;
        }
    }
}

// Strict diagonal product comparison; ties use the 1--2 diagonal.
extern "C" __global__ void quad_diagonal_f32(
    const int32_t* quads, const uint64_t* offsets, const float* weight,
    uint32_t edges, uint32_t vertices, uint8_t* diagonal) {
    if (!vision_flat_launch() || !quads || !offsets || !weight || !edges || !vertices || !diagonal) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < edges;
         i += uint64_t(gridDim.x) * 256) {
        if (offsets[i] == offsets[i + 1]) continue;
        float w[4];
        for (int j = 0; j < 4; ++j) {
            const int32_t v = quads[i * 4 + j];
            if (v < 0 || uint32_t(v) >= vertices) { __trap(); return; }
            w[j] = weight[v];
            if (!isfinite(w[j]) || w[j] < 0) { __trap(); return; }
        }
        const float first = __fmul_rn(w[0], w[3]), second = __fmul_rn(w[1], w[2]);
        if (!isfinite(first) || !isfinite(second)) { __trap(); return; }
        diagonal[i] = first > second;
    }
}

// Stable quad compaction; winding, duplicate and degenerate faces are retained.
extern "C" __global__ void sparse_face_compact(
    const int32_t* quads, const uint64_t* offsets, const uint8_t* diagonal,
    uint32_t edges, uint64_t capacity, int32_t* faces) {
    if (!vision_flat_launch() || !quads || !offsets || !diagonal || !edges || (!faces && capacity)) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < edges;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t first = offsets[i], end = offsets[i + 1];
        if (first == end) continue;
        if (end < first || end - first != 2 || end > capacity) { __trap(); return; }
        const int32_t* q = quads + i * 4;
        int32_t* f = faces + first * 3;
        if (diagonal[i]) {
            f[0] = q[0]; f[1] = q[1]; f[2] = q[3];
            f[3] = q[0]; f[4] = q[3]; f[5] = q[2];
        } else {
            f[0] = q[0]; f[1] = q[1]; f[2] = q[2];
            f[3] = q[2]; f[4] = q[1]; f[5] = q[3];
        }
    }
}

// Fields = [dual_logits(3),edge_logits(3),split_logit].
extern "C" __global__ void dual_grid_head_f32(
    const float* fields, uint32_t rows, float* dual, uint8_t* flags, float* split_logits) {
    if (!vision_flat_launch() || !fields || !rows || !dual || !flags || !split_logits) { __trap(); return; }
    for (uint64_t row = uint64_t(blockIdx.x) * 256 + threadIdx.x; row < rows;
         row += uint64_t(gridDim.x) * 256) {
        for (int j = 0; j < 7; ++j) if (!isfinite(fields[row * 7 + j])) { __trap(); return; }
        for (int axis = 0; axis < 3; ++axis) {
            dual[row * 3 + axis] = fmul_fsub_rn(2.0f, 1.0f / (1.0f + expf(-fields[row * 7 + axis])), 0.5f);
            flags[row * 3 + axis] = fields[row * 7 + axis + 3] > 0.0f;
        }
        split_logits[row] = fields[row * 7 + 6];
    }
}

extern "C" __global__ void sparse_grid_world_f32(
    const int32_t* coordinates, float* vertices, uint32_t rows, uint32_t grid, float origin) {
    if (!vision_flat_launch() || !coordinates || !vertices || !rows || !grid || !isfinite(origin)) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * 3;
         i += uint64_t(gridDim.x) * 256) {
        const int32_t c = coordinates[i / 3 * 4 + i % 3 + 1];
        if (c < 0 || uint32_t(c) >= grid || !isfinite(vertices[i])) { __trap(); return; }
        vertices[i] = __fadd_rn(__fadd_rn(float(c), vertices[i]) / float(grid), origin);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(__HIP__)
#define FF_SM75_BF16_ALIAS
#include "../arch/sm75_f16.cuh"
#endif
// Volume im2col with explicit time kernel kt and spatial kernel k (odd), zero padding k / 2 in
// height and width and kt / 2 in depth; output rows first..first+rows of [depth*height*width],
// columns in weight [out, channels, kt, k, k] order. Requires channels % 8 == 0, kt*k*k <= 27,
// 16-byte aligned x/a. Raw 16-bit copy (BF16 on sm80+, FP16 on sm75).
extern "C" __global__ void conv3d_im2col_kt_bf16(
    const __nv_bfloat16* x, __nv_bfloat16* a, uint32_t channels, uint32_t depth, uint32_t height,
    uint32_t width, uint32_t kt, uint32_t k, uint64_t first, uint32_t rows) {
    if (!vision_flat_launch() || !x || !a || !channels || (channels & 7u) || !depth || !height ||
        !width || !kt || !k || !(k & 1u) || uint64_t(kt) * k * k > 27u ||
        first + rows > uint64_t(depth) * height * width ||
        (reinterpret_cast<uintptr_t>(x) & 15u) || (reinterpret_cast<uintptr_t>(a) & 15u)) {
        __trap();
        return;
    }
    const uint32_t taps = k * k, frame_cols = kt * taps, pad_s = k / 2, pad_t = kt / 2;
    const uint64_t hw = uint64_t(height) * width, cols = uint64_t(channels) * frame_cols;
    const uint16_t* src_u16 = reinterpret_cast<const uint16_t*>(x);
    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(a);
    __shared__ uint64_t src_pix[27];
    // +1 stride avoids 32-bank conflicts during column-wise transpose reads.
    __shared__ uint16_t tile[27][65];
    for (uint32_t r = blockIdx.x; r < rows; r += gridDim.x) {
        if (threadIdx.x < frame_cols) {
            const uint64_t p = first + r;
            const int oz = int(p / hw);
            const uint32_t rem_p = uint32_t(p - uint64_t(oz) * hw);
            const int oy = int(rem_p / width), ox = int(rem_p - uint32_t(oy) * width);
            const uint32_t dt = threadIdx.x / taps, j = threadIdx.x - dt * taps;
            const int iz = oz + int(dt) - int(pad_t);
            const int iy = oy + int(j / k) - int(pad_s);
            const int ix = ox + int(j % k) - int(pad_s);
            src_pix[threadIdx.x] =
                (iz >= 0 && iz < int(depth) && iy >= 0 && iy < int(height) && ix >= 0 && ix < int(width))
                    ? ((uint64_t(iz) * height + uint64_t(iy)) * width + uint64_t(ix))
                    : ~uint64_t(0);
        }
        __syncthreads();
        for (uint32_t c0 = 0; c0 < channels; c0 += 64u) {
            const uint32_t ct = (channels - c0 < 64u) ? (channels - c0) : 64u;
            const uint32_t c_vecs = ct >> 3, n_vecs = frame_cols * c_vecs;
            if (threadIdx.x < n_vecs) {
                const uint32_t tap = threadIdx.x / c_vecs, v = threadIdx.x - tap * c_vecs;
                const uint64_t pix = src_pix[tap];
                uint4 q = make_uint4(0u, 0u, 0u, 0u);
                if (pix != ~uint64_t(0)) {
                    q = *reinterpret_cast<const uint4*>(src_u16 + pix * channels + c0 + (v << 3));
                }
                uint16_t* row_sm = &tile[tap][v << 3];
                row_sm[0] = uint16_t(q.x & 0xffffu);
                row_sm[1] = uint16_t(q.x >> 16);
                row_sm[2] = uint16_t(q.y & 0xffffu);
                row_sm[3] = uint16_t(q.y >> 16);
                row_sm[4] = uint16_t(q.z & 0xffffu);
                row_sm[5] = uint16_t(q.z >> 16);
                row_sm[6] = uint16_t(q.w & 0xffffu);
                row_sm[7] = uint16_t(q.w >> 16);
            }
            __syncthreads();
            if (threadIdx.x < n_vecs) {
                const uint32_t base = threadIdx.x << 3;
                uint32_t c = base / frame_cols, t = base - c * frame_cols;
                uint16_t out[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    out[u] = tile[t][c];
                    if (++t == frame_cols) { t = 0; ++c; }
                }
                const uint4 wv = make_uint4(
                    uint32_t(out[0]) | (uint32_t(out[1]) << 16),
                    uint32_t(out[2]) | (uint32_t(out[3]) << 16),
                    uint32_t(out[4]) | (uint32_t(out[5]) << 16),
                    uint32_t(out[6]) | (uint32_t(out[7]) << 16));
                *reinterpret_cast<uint4*>(dst_u16 + uint64_t(r) * cols + uint64_t(c0) * frame_cols + base) = wv;
            }
            __syncthreads();
        }
    }
}

// Width-major unpatchify (pt=1, channels=3) cropped to [t0..t0+keep_t, y0..y0+keep_h, x0..x0+keep_w],
// quantized to interleaved RGB8 [keep_t, keep_h, keep_w, 3]; latches nonfinite on NaN/Inf.
extern "C" __global__ void unpatchify_rgb8_width_major_bf16(
    const __nv_bfloat16* rows, uint8_t* rgb, uint32_t* nonfinite, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t p, uint32_t t0, uint32_t keep_t, uint32_t y0, uint32_t keep_h,
    uint32_t x0, uint32_t keep_w) {
    if (!vision_flat_launch() || !rows || !rgb || !nonfinite || !frames || !height || !width ||
        !p || uint64_t(t0) + keep_t > frames || uint64_t(y0) + keep_h > uint64_t(height) * p ||
        uint64_t(x0) + keep_w > uint64_t(width) * p) { __trap(); return; }
    const uint64_t row_cols = uint64_t(3) * p * p;
    const uint64_t count = uint64_t(keep_t) * keep_h * keep_w * 3;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t c = uint32_t(i % 3);
        const uint64_t pix = i / 3;
        const uint32_t ox = x0 + uint32_t(pix % keep_w);
        const uint64_t py = pix / keep_w;
        const uint32_t oy = y0 + uint32_t(py % keep_h);
        const uint32_t ot = t0 + uint32_t(py / keep_h);
        const uint64_t token = (uint64_t(ot) * height + (oy / p)) * width + (ox / p);
        const uint64_t column = (uint64_t(c) * p + (ox % p)) * p + (oy % p);
        const float v = __bfloat162float(rows[token * row_cols + column]);
        if (!isfinite(v)) {
            atomicOr(nonfinite, 1u);
            rgb[i] = 0;
            continue;
        }
        const float shifted = fmul_fadd_rn(v, 0.5f, 0.5f);
        const float clamped = shifted < 0.0f ? 0.0f : (shifted > 1.0f ? 1.0f : shifted);
        rgb[i] = uint8_t(fmul_fadd_rn(clamped, 255.0f, 0.0f));
    }
}

// y [rows, n] BF16 = round(round(x + bias[c]) + residual) in FP32 steps; x [rows, n] FP32, bias
// [n] BF16, residual [rows, n] BF16 or null (one rounding).
extern "C" __global__ void bias_residual_f32_to_bf16(
    const float* x, const __nv_bfloat16* bias, const __nv_bfloat16* residual, __nv_bfloat16* y,
    uint64_t rows, uint32_t n) {
    if (!vision_flat_launch() || !x || !bias || !y || !rows || !n) { __trap(); return; }
    const uint64_t count = rows * n;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const __nv_bfloat16 v = __float2bfloat16_rn(x[i] + __bfloat162float(bias[i % n]));
        y[i] = residual ? __float2bfloat16_rn(__bfloat162float(v) + __bfloat162float(residual[i])) : v;
    }
}

// In-place max(x, 0) on BF16.
extern "C" __global__ void relu_bf16(__nv_bfloat16* x, uint64_t count) {
    if (!vision_flat_launch() || !x) { __trap(); return; }
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256)
        if (__bfloat162float(x[i]) < 0.0f) x[i] = __float2bfloat16_rn(0.0f);
}

// Channels-last [frames, pixels, 2 * channels] -> [2 * frames - drop, pixels, channels]: output
// frame f takes channels ((f + drop) % 2) * channels.. of input frame (f + drop) / 2. BF16.
extern "C" __global__ void time_unfold_bf16(
    const __nv_bfloat16* x, __nv_bfloat16* y, uint32_t frames, uint64_t pixels, uint32_t channels,
    uint32_t drop) {
    if (!vision_flat_launch() || !x || !y || !frames || !pixels || !channels || drop > 1) { __trap(); return; }
    const uint64_t count = (2ull * frames - drop) * pixels * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t c = i % channels, p = (i / channels) % pixels, f = i / (uint64_t(channels) * pixels) + drop;
        y[i] = x[((f / 2) * pixels + p) * 2 * channels + (f % 2) * channels + c];
    }
}

// Nearest x2 per frame, channels-last [frames, height, width, channels] -> [frames, 2h, 2w, channels]. BF16.
extern "C" __global__ void upsample_nearest2_bf16(
    const __nv_bfloat16* x, __nv_bfloat16* y, uint32_t frames, uint32_t height, uint32_t width,
    uint32_t channels) {
    if (!vision_flat_launch() || !x || !y || !frames || !height || !width || !channels) { __trap(); return; }
    const uint64_t out_w = 2ull * width, out_h = 2ull * height;
    const uint64_t count = uint64_t(frames) * out_h * out_w * channels;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t c = i % channels, ox = (i / channels) % out_w, oy = (i / (channels * out_w)) % out_h,
                       f = i / (channels * out_w * out_h);
        y[i] = x[((f * height + oy / 2) * width + ox / 2) * channels + c];
    }
}

// 2D im2col over channels-last [height, width, channels] F32: output position p = (oy, ox) with
// oy = p / out_w, taps (oy * stride + i - pad, ox * stride + j - pad) for i, j < k, zero outside;
// rows first..first+rows, columns in weight [out, channels, k, k] order.
extern "C" __global__ void conv2d_im2col_f32(
    const float* x, float* a, uint32_t channels, uint32_t height, uint32_t width, uint32_t out_w,
    uint32_t k, uint32_t stride, uint32_t pad, uint64_t first, uint32_t rows) {
    frame_im2col(x,a,channels,height,width,out_w,1u,k,stride,pad,first,rows,0u,1u,true);
}

// Single-tap causal 3D im2col over channels-last x [t_in, height, width, channels] and optional
// cache [t_cache, ...]: extracts tap `dt` to [rows, channels * k * k] in [c, kh, kw] order. F32.
extern "C" __global__ void conv3d_causal_im2col_f32(
    const float* x, const float* cache, float* a, uint32_t channels, uint32_t t_in,
    uint32_t t_cache, uint32_t height, uint32_t width, uint32_t k, uint32_t stride_t,
    uint32_t pad_t, uint32_t pad_s, uint32_t dt, uint64_t first, uint32_t rows) {
    if (!vision_flat_launch() || !x || !a || (t_cache && !cache) || !channels || !t_in || !height ||
        !width || !k || !stride_t) { __trap(); return; }
    const uint32_t taps = k * k;
    const uint64_t cols = uint64_t(channels) * taps, hw = uint64_t(height) * width;
    const int zfront = (2 * int(pad_t) > int(t_cache)) ? (2 * int(pad_t) - int(t_cache)) : 0;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(rows) * cols;
         i += uint64_t(gridDim.x) * 256) {
        const uint64_t r = i / cols, p = first + r;
        const uint32_t col = uint32_t(i - r * cols), c = col / taps, j = col % taps;
        const uint32_t ot = uint32_t(p / hw), sp = uint32_t(p % hw);
        const int iy = int(sp / width) + int(j / k) - int(pad_s), ix = int(sp % width) + int(j % k) - int(pad_s);
        const int pt = int(ot * stride_t + dt), ci = pt - zfront;
        if (iy < 0 || iy >= int(height) || ix < 0 || ix >= int(width) || pt < zfront) { a[i] = 0.0f; continue; }
        const float* src = (ci < int(t_cache)) ? cache : x;
        const int si = (ci < int(t_cache)) ? ci : (ci - int(t_cache));
        a[i] = (si < int(ci < int(t_cache) ? t_cache : t_in))
                   ? src[((uint64_t(si) * height + uint64_t(iy)) * width + uint64_t(ix)) * channels + c] : 0.0f;
    }
}

// Multi-frame space-time-to-channel average [frames, h, w, cin] -> [out_t, h/2, w/2, cout]. F32.
extern "C" __global__ void avg_down_3d_f32(
    const float* x, float* y, uint32_t frames, uint32_t height, uint32_t width, uint32_t cin,
    uint32_t cout, uint32_t factor_t) {
    const uint32_t f = factor_t * 4;
    if (!vision_flat_launch() || !x || !y || !frames || height % 2 || width % 2 || !cin || !cout ||
        !factor_t || (uint64_t(cin) * f) % cout) { __trap(); return; }
    const uint32_t pad_t = (factor_t - frames % factor_t) % factor_t, out_t = (frames + pad_t) / factor_t;
    const uint32_t g = cin * f / cout, oh = height / 2, ow = width / 2;
    const uint64_t ohw = uint64_t(oh) * ow;
    for (uint64_t i = uint64_t(blockIdx.x) * 256 + threadIdx.x; i < uint64_t(out_t) * ohw * cout;
         i += uint64_t(gridDim.x) * 256) {
        const uint32_t o = uint32_t(i % cout);
        const uint64_t pos = i / cout;
        const uint32_t ot = uint32_t(pos / ohw), sp = uint32_t(pos % ohw), oy = sp / ow, ox = sp % ow;
        float sum = 0.0f;
        for (uint32_t flat = o * g; flat < (o + 1) * g; ++flat) {
            const uint32_t c = flat / f, rem = flat % f, ft = rem / 4, fh = (rem / 2) % 2, fw = rem % 2;
            const uint32_t pt = ot * factor_t + ft;
            if (pt >= pad_t)
                sum += x[(((uint64_t(pt - pad_t) * height + 2 * oy + fh) * width) + 2 * ox + fw) * cin + c];
        }
        y[i] = sum / float(g);
    }
}
