//! Routed-expert W4A8 decode: E2M1 weights with one E8M0 scale per 32
//! elements of each row against an E4M3-quantized activation
//! (kernels/moe_ffn.cu).
//! Semantics per the DeepSeek-V4.1-Flash model definition (publisher
//! inference/model.py Expert.forward, kernel.py act_quant and fp4_gemm):
//!   - the packed byte at column j carries the element 2j in its low nibble
//!     and the element 2j+1 in its high nibble; the E2M1 code is one sign
//!     bit, two exponent bits and one mantissa bit;
//!   - the activation is quantized dynamically: the amax over 32 elements is
//!     floored at 1e-4, the E8M0 scale is 2^ceil(log2(amax/448)) and the
//!     codes are E4M3 round-to-nearest-even;
//!   - the 32-element dot is scaled by the activation and the weight scale
//!     outside the dot;
//!   - the gate branch is clamped from above, the up branch on both sides, the
//!     SiLU stays in FP32 and multiplies the up branch in FP32;
//!   - the routed weight multiplies that FP32 product and one BF16 cast makes
//!     the down-input row (RoutedWeightBoundary::BeforeDownQuantization).
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::engine::contracts::TensorMut;
#[cfg(test)]
use crate::backend::cuda::engine::contracts::dense_layout;
use crate::backend::cuda::engine::contracts::no_overlap;
use crate::backend::cuda::engine::cubin;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

/// Elements per E8M0 scale along K.
pub const W4A8_SCALE_BLOCK: u32 = 32;
/// Threads per W4A8 block; one warp owns one output row.
const W4A8_THREADS: u32 = 256;
/// Output rows per W4A8 block.
const W4A8_ROWS: u32 = 8;
/// Dynamic shared bytes one W4A8 block may request below the 48 KB limit.
const W4A8_SHARED_LIMIT: u64 = 48 * 1024 - 1024;

/// One routed expert's W4A8 weights: E2M1 codes packed two values per byte
/// with one E8M0 scale per 32 elements of each row.
#[derive(Clone, Copy)]
pub struct W4A8ExpertWeights {
    /// `[intermediate, hidden/2]` E2M1 gate codes.
    pub gate_codes: Tensor<u8, 2>,
    /// `[intermediate, hidden/32]` E8M0 gate scales.
    pub gate_scales: Tensor<u8, 2>,
    /// `[intermediate, hidden/2]` E2M1 up codes.
    pub up_codes: Tensor<u8, 2>,
    /// `[intermediate, hidden/32]` E8M0 up scales.
    pub up_scales: Tensor<u8, 2>,
    /// `[hidden, intermediate/2]` E2M1 down codes.
    pub down_codes: Tensor<u8, 2>,
    /// `[hidden, intermediate/32]` E8M0 down scales.
    pub down_scales: Tensor<u8, 2>,
}

/// Inputs of one routed expert's W4A8 decode contribution.
#[derive(Clone, Copy)]
#[cfg(test)]
pub struct W4A8Inputs<'a> {
    /// `[hidden]` BF16 token activation.
    pub x: Tensor<bf16, 1>,
    /// The expert's packed weights.
    pub weights: &'a W4A8ExpertWeights,
    /// The routed weight, applied before the down-input quantization.
    pub route_weight: bf16,
    /// The SwiGLU clamp limit.
    pub swiglu_limit: f32,
}

/// Weight addresses of one expert inside a dispatch slot table, in the order
/// gate_codes, gate_scales, up_codes, up_scales, down_codes, down_scales.
pub const W4A8_SLOT_POINTERS: usize = 6;

/// Device-side routed dispatch of one decode batch: the ids and route weights
/// stay in device memory and the per-expert launches are sequenced from the
/// host-known `rows`/`top_k` bounds only. `slots` is `[experts, 6]` addresses;
/// a zero `slot_valid` entry marks an unresident expert and traps the launch.
pub struct W4A8Dispatch<'a> {
    /// `[rows, hidden]` BF16 activations, row-contiguous.
    pub x: Tensor<bf16, 2>,
    /// `[rows, top_k]` routed expert ids on device.
    pub ids: Tensor<i32, 2>,
    /// `[rows, top_k]` routed weights on device.
    pub route_weights: Tensor<f32, 2>,
    /// `[experts, 6]` weight addresses.
    pub slots: Tensor<u64, 2>,
    /// `[experts]` residency mask.
    pub slot_valid: Tensor<u32, 1>,
    /// The expert intermediate width of the slot table's weights.
    pub intermediate: u32,
    /// The SwiGLU clamp limit.
    pub swiglu_limit: f32,
    /// `[rows, top_k, hidden]` BF16 contributions out.
    pub contributions: &'a mut TensorMut<bf16, 3>,
    #[cfg(test)]
    pub projection_capture: Option<Tensor<bf16, 4>>,
}

/// Derived extents of one call.
#[derive(Clone, Copy, Debug)]
#[cfg(test)]
struct W4A8Dims {
    hidden: u32,
    intermediate: u32,
}

pub(crate) struct RoutedActivation<'a> {
    pub(super) storage: &'a Tensor<u8, 1>,
    stream: usize,
    source: u64,
    width: u32,
    codes: u64,
    scales: u64,
}

impl RoutedActivation<'_> {
    fn stream_id(stream: &CudaStream) -> usize {
        #[cfg(feature = "cuda")]
        {
            stream.cu_stream() as usize
        }
        #[cfg(feature = "rocm")]
        {
            stream.raw() as usize
        }
    }

    pub(super) fn bind(
        &self,
        stream: &CudaStream,
        x: &Tensor<bf16, 1>,
        scratch: &Tensor<u8, 1>,
        out: &Tensor<bf16, 1>,
    ) -> Result<(u64, u64)> {
        ensure!(
            Self::stream_id(stream) == self.stream,
            "routed activation belongs to another stream"
        );
        ensure!(
            x.ptr == self.source && x.shape == [self.width] && x.stride == [1],
            "routed activation belongs to another input row"
        );
        no_overlap(self.storage, scratch, "routed activation", "shared scratch")?;
        no_overlap(self.storage, out, "routed activation", "shared output")?;
        Ok((self.codes, self.scales))
    }
}

fn align16(bytes: u64) -> u64 {
    bytes.div_ceil(16) * 16
}

/// Byte offsets of the scratch regions and the total size: the activation
/// codes, the activation scales, the BF16 hidden state, the down-input codes
/// and the down-input scales.
fn scratch_layout(hidden: u32, intermediate: u32) -> ([u64; 5], u64) {
    let codes = 0u64;
    let scales = align16(u64::from(hidden));
    let state = scales + align16(u64::from(hidden / W4A8_SCALE_BLOCK));
    let down_codes = state + align16(2 * u64::from(intermediate));
    let down_scales = down_codes + align16(u64::from(intermediate));
    let total = down_scales + align16(u64::from(intermediate / W4A8_SCALE_BLOCK));
    ([codes, scales, state, down_codes, down_scales], total)
}

/// Scratch bytes of one W4A8 call: the activation codes and scales, the BF16
/// hidden state and the down-input codes and scales.
pub fn scratch_bytes(hidden: u32, intermediate: u32) -> u64 {
    scratch_layout(hidden, intermediate).1
}

#[cfg(test)]
fn require_dense<T: Copy, const R: usize>(
    tensor: &Tensor<T, R>,
    name: &str,
    shape: [u32; R],
) -> Result<()> {
    tensor.validate()?;
    let (stride, _) = dense_layout(shape)?;
    ensure!(
        tensor.shape == shape && tensor.stride == stride,
        "w4a8 expert {name} shape {:?} stride {:?} does not match the expected dense {:?}",
        tensor.shape,
        tensor.stride,
        shape
    );
    Ok(())
}

/// Validate the call extents against each other.
#[cfg(test)]
fn validate(
    input: W4A8Inputs<'_>,
    scratch: &Tensor<u8, 1>,
    out: &Tensor<bf16, 1>,
) -> Result<W4A8Dims> {
    input.x.validate()?;
    let hidden = input.x.shape[0];
    ensure!(
        input.x.stride == [1],
        "w4a8 expert x must be contiguous [hidden] (shape {:?}, stride {:?})",
        input.x.shape,
        input.x.stride
    );
    ensure!(
        hidden >= W4A8_SCALE_BLOCK && hidden.is_multiple_of(W4A8_SCALE_BLOCK),
        "w4a8 expert hidden {hidden} must be a positive multiple of {W4A8_SCALE_BLOCK}"
    );
    let intermediate = input.weights.gate_codes.shape[0];
    ensure!(
        intermediate >= W4A8_SCALE_BLOCK && intermediate.is_multiple_of(W4A8_SCALE_BLOCK),
        "w4a8 expert intermediate {intermediate} must be a positive multiple of {W4A8_SCALE_BLOCK}"
    );
    let weights = input.weights;
    require_dense(
        &weights.gate_codes,
        "gate_codes",
        [intermediate, hidden / 2],
    )?;
    require_dense(
        &weights.gate_scales,
        "gate_scales",
        [intermediate, hidden / W4A8_SCALE_BLOCK],
    )?;
    require_dense(&weights.up_codes, "up_codes", [intermediate, hidden / 2])?;
    require_dense(
        &weights.up_scales,
        "up_scales",
        [intermediate, hidden / W4A8_SCALE_BLOCK],
    )?;
    require_dense(
        &weights.down_codes,
        "down_codes",
        [hidden, intermediate / 2],
    )?;
    require_dense(
        &weights.down_scales,
        "down_scales",
        [hidden, intermediate / W4A8_SCALE_BLOCK],
    )?;
    ensure!(
        input.route_weight.is_finite(),
        "w4a8 expert route weight is not finite"
    );
    ensure!(
        input.swiglu_limit.is_finite() && input.swiglu_limit > 0.0,
        "w4a8 expert swiglu limit {} must be positive and finite",
        input.swiglu_limit
    );
    out.validate()?;
    ensure!(
        out.shape == [hidden] && out.stride == [1],
        "w4a8 expert out must be contiguous [hidden] (shape {:?}, stride {:?})",
        out.shape,
        out.stride
    );
    no_overlap(&input.x, out, "x", "out")?;
    no_overlap(&weights.gate_codes, out, "gate_codes", "out")?;
    no_overlap(&weights.up_codes, out, "up_codes", "out")?;
    no_overlap(&weights.down_codes, out, "down_codes", "out")?;
    no_overlap(scratch, out, "scratch", "out")?;
    scratch.validate()?;
    ensure!(
        scratch.span_bytes >= scratch_bytes(hidden, intermediate),
        "w4a8 expert scratch holds {} bytes, the call needs {}",
        scratch.span_bytes,
        scratch_bytes(hidden, intermediate)
    );
    let shared_gate_up = u64::from(hidden) + u64::from(hidden / W4A8_SCALE_BLOCK);
    let shared_down = u64::from(intermediate) + u64::from(intermediate / W4A8_SCALE_BLOCK);
    ensure!(
        shared_gate_up <= W4A8_SHARED_LIMIT && shared_down <= W4A8_SHARED_LIMIT,
        "w4a8 expert shared staging {shared_gate_up}/{shared_down} B exceeds the {W4A8_SHARED_LIMIT} B limit (hidden {hidden}, intermediate {intermediate})"
    );
    Ok(W4A8Dims {
        hidden,
        intermediate,
    })
}

/// One routed expert's W4A8 decode contribution.
pub struct MoeExpertW4A8 {
    act_quant: CudaFunction,
    #[cfg(test)]
    gate_up: CudaFunction,
    #[cfg(test)]
    down: CudaFunction,
    dispatch_gate_up: [CudaFunction; 2],
    dispatch_down: [CudaFunction; 2],
}

impl MoeExpertW4A8 {
    pub(crate) const OUTPUT_DTYPE: safetensors::Dtype = safetensors::Dtype::BF16;

    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = cubin::module(ctx, "moe_ffn")?;
        Ok(Self {
            act_quant: module.load_function("moe_act_quant_e4m0")?,
            #[cfg(test)]
            gate_up: module.load_function("moe_ffn_gate_up_e2m1_e8m0")?,
            #[cfg(test)]
            down: module.load_function("moe_ffn_down_e2m1_e8m0")?,
            dispatch_gate_up: [
                module.load_function("moe_ffn_dispatch_gate_up_e2m1_e8m0")?,
                module.load_function("moe_ffn_dispatch_gate_up_e2m1_e8m0_exact")?,
            ],
            dispatch_down: [
                module.load_function("moe_ffn_dispatch_down_e2m1_e8m0")?,
                module.load_function("moe_ffn_dispatch_down_e2m1_e8m0_exact")?,
            ],
        })
    }

    /// The contribution of one routed expert to one token.
    ///
    /// `scratch` holds the activation codes and scales, the BF16 hidden state
    /// and the down-input codes and scales; `scratch_bytes` sizes it.
    #[cfg(test)]
    pub fn run(
        &self,
        stream: &Arc<CudaStream>,
        input: W4A8Inputs<'_>,
        scratch: &Tensor<u8, 1>,
        out: &mut TensorMut<bf16, 1>,
    ) -> Result<()> {
        let dims = validate(input, scratch, &out.0)?;
        let hidden = dims.hidden;
        let intermediate = dims.intermediate;
        let (offsets, _) = scratch_layout(hidden, intermediate);
        let codes = scratch.ptr + offsets[0];
        let scales = scratch.ptr + offsets[1];
        let state = scratch.ptr + offsets[2];
        let down_codes = scratch.ptr + offsets[3];
        let down_scales = scratch.ptr + offsets[4];
        let groups = hidden / W4A8_SCALE_BLOCK;
        let shared_gate_up = u64::from(hidden) + u64::from(groups);
        let shared_down = u64::from(intermediate) + u64::from(intermediate / W4A8_SCALE_BLOCK);
        let weight_value = input.route_weight.to_f32();
        unsafe {
            stream
                .launch_builder(&self.act_quant)
                .arg(&input.x.ptr)
                .arg(&codes)
                .arg(&scales)
                .arg(&(hidden as i32))
                .launch(LaunchConfig {
                    grid_dim: (groups.div_ceil(W4A8_ROWS), 1, 1),
                    block_dim: (W4A8_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.gate_up)
                .arg(&codes)
                .arg(&scales)
                .arg(&input.weights.gate_codes.ptr)
                .arg(&input.weights.gate_scales.ptr)
                .arg(&input.weights.up_codes.ptr)
                .arg(&input.weights.up_scales.ptr)
                .arg(&state)
                .arg(&(hidden as i32))
                .arg(&(intermediate as i32))
                .arg(&input.swiglu_limit)
                .arg(&weight_value)
                .launch(LaunchConfig {
                    grid_dim: (intermediate.div_ceil(W4A8_ROWS), 1, 1),
                    block_dim: (W4A8_THREADS, 1, 1),
                    shared_mem_bytes: shared_gate_up as u32,
                })?;
            stream
                .launch_builder(&self.act_quant)
                .arg(&state)
                .arg(&down_codes)
                .arg(&down_scales)
                .arg(&(intermediate as i32))
                .launch(LaunchConfig {
                    grid_dim: ((intermediate / W4A8_SCALE_BLOCK).div_ceil(W4A8_ROWS), 1, 1),
                    block_dim: (W4A8_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.down)
                .arg(&down_codes)
                .arg(&down_scales)
                .arg(&input.weights.down_codes.ptr)
                .arg(&input.weights.down_scales.ptr)
                .arg(&out.0.ptr)
                .arg(&(hidden as i32))
                .arg(&(intermediate as i32))
                .launch(LaunchConfig {
                    grid_dim: (hidden.div_ceil(W4A8_ROWS), 1, 1),
                    block_dim: (W4A8_THREADS, 1, 1),
                    shared_mem_bytes: shared_down as u32,
                })?;
        }
        Ok(())
    }

    /// The routed contributions of one decode batch, dispatched on device:
    /// one activation quantization per row, then per (row, choice) the
    /// gate_up, the down-input quantization and the down launch, each reading
    /// its expert id, routed weight and weight addresses from device memory.
    /// Stream order serializes the shared scratch reuse.
    pub(crate) fn run_dispatch<'a, const ACCURATE: bool>(
        &self,
        stream: &'a Arc<CudaStream>,
        input: W4A8Dispatch<'_>,
        scratch: &'a Tensor<u8, 1>,
    ) -> Result<Option<RoutedActivation<'a>>> {
        let dims = validate_dispatch(&input, scratch)?;
        let (rows, top_k, experts) = (dims.rows, dims.top_k, dims.experts);
        let (hidden, intermediate) = (dims.hidden, dims.intermediate);
        let (hidden_i32, intermediate_i32, experts_i32) =
            (hidden as i32, intermediate as i32, experts as i32);
        let (offsets, _) = scratch_layout(hidden, intermediate);
        let codes = scratch.ptr + offsets[0];
        let scales = scratch.ptr + offsets[1];
        let state = scratch.ptr + offsets[2];
        let down_codes = scratch.ptr + offsets[3];
        let down_scales = scratch.ptr + offsets[4];
        let groups = hidden / W4A8_SCALE_BLOCK;
        let down_groups = intermediate / W4A8_SCALE_BLOCK;
        let shared_gate_up = u64::from(hidden) + u64::from(groups);
        let shared_down = u64::from(intermediate) + u64::from(down_groups);
        let contributions = input.contributions.read();
        for row in 0..rows {
            let x_row = input.x.ptr + u64::from(row) * u64::from(hidden) * 2;
            unsafe {
                stream
                    .launch_builder(&self.act_quant)
                    .arg(&x_row)
                    .arg(&codes)
                    .arg(&scales)
                    .arg(&(hidden as i32))
                    .launch(LaunchConfig {
                        grid_dim: (groups.div_ceil(W4A8_ROWS), 1, 1),
                        block_dim: (W4A8_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            for k in 0..top_k {
                let index = u64::from(row) * u64::from(top_k) + u64::from(k);
                let projected = 0u64;
                #[cfg(test)]
                let projected = input.projection_capture.map_or(projected, |capture| {
                    capture.ptr + index * u64::from(intermediate) * 6
                });
                unsafe {
                    let mut gate =
                        stream.launch_builder(&self.dispatch_gate_up[usize::from(ACCURATE)]);
                    gate.arg(&codes)
                        .arg(&scales)
                        .arg(&input.slots.ptr)
                        .arg(&input.slot_valid.ptr)
                        .arg(&input.ids.ptr)
                        .arg(&input.route_weights.ptr)
                        .arg(&index)
                        .arg(&experts_i32)
                        .arg(&state)
                        .arg(&hidden_i32)
                        .arg(&intermediate_i32)
                        .arg(&input.swiglu_limit);
                    if ACCURATE {
                        gate.arg(&projected);
                    }
                    gate.launch(LaunchConfig {
                        grid_dim: (intermediate.div_ceil(W4A8_ROWS), 1, 1),
                        block_dim: (W4A8_THREADS, 1, 1),
                        shared_mem_bytes: shared_gate_up as u32,
                    })?;
                    stream
                        .launch_builder(&self.act_quant)
                        .arg(&state)
                        .arg(&down_codes)
                        .arg(&down_scales)
                        .arg(&(intermediate as i32))
                        .launch(LaunchConfig {
                            grid_dim: (down_groups.div_ceil(W4A8_ROWS), 1, 1),
                            block_dim: (W4A8_THREADS, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    let out = contributions.ptr + index * u64::from(hidden) * 2;
                    stream
                        .launch_builder(&self.dispatch_down[usize::from(ACCURATE)])
                        .arg(&down_codes)
                        .arg(&down_scales)
                        .arg(&input.slots.ptr)
                        .arg(&input.slot_valid.ptr)
                        .arg(&input.ids.ptr)
                        .arg(&index)
                        .arg(&(experts as i32))
                        .arg(&out)
                        .arg(&(hidden as i32))
                        .arg(&(intermediate as i32))
                        .launch(LaunchConfig {
                            grid_dim: (hidden.div_ceil(W4A8_ROWS), 1, 1),
                            block_dim: (W4A8_THREADS, 1, 1),
                            shared_mem_bytes: shared_down as u32,
                        })?;
                }
            }
        }
        Ok((rows == 1).then_some(RoutedActivation {
            storage: scratch,
            stream: RoutedActivation::stream_id(stream),
            source: input.x.ptr,
            width: hidden,
            codes,
            scales,
        }))
    }
}

/// Derived extents of one dispatch call.
#[derive(Clone, Copy, Debug)]
struct W4A8DispatchDims {
    rows: u32,
    top_k: u32,
    experts: u32,
    hidden: u32,
    intermediate: u32,
}

fn validate_dispatch(
    input: &W4A8Dispatch<'_>,
    scratch: &Tensor<u8, 1>,
) -> Result<W4A8DispatchDims> {
    input.x.validate()?;
    let (rows, hidden) = (input.x.shape[0], input.x.shape[1]);
    ensure!(
        input.x.stride == [u64::from(hidden), 1],
        "w4a8 dispatch x must be row-contiguous [rows, hidden] (shape {:?}, stride {:?})",
        input.x.shape,
        input.x.stride
    );
    input.ids.validate()?;
    let top_k = input.ids.shape[1];
    ensure!(
        input.ids.shape == [rows, top_k] && input.ids.stride == [u64::from(top_k), 1],
        "w4a8 dispatch ids must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        input.ids.shape,
        input.ids.stride
    );
    input.route_weights.validate()?;
    ensure!(
        input.route_weights.shape == input.ids.shape
            && input.route_weights.stride == input.ids.stride,
        "w4a8 dispatch route_weights must match the ids view (shape {:?}, stride {:?})",
        input.route_weights.shape,
        input.route_weights.stride
    );
    input.slots.validate()?;
    let experts = input.slots.shape[0];
    ensure!(
        input.slots.shape == [experts, W4A8_SLOT_POINTERS as u32]
            && input.slots.stride == [W4A8_SLOT_POINTERS as u64, 1],
        "w4a8 dispatch slots must be dense [experts, 6] (shape {:?}, stride {:?})",
        input.slots.shape,
        input.slots.stride
    );
    input.slot_valid.validate()?;
    ensure!(
        input.slot_valid.shape == [experts] && input.slot_valid.stride == [1],
        "w4a8 dispatch slot_valid must be contiguous [experts] (shape {:?}, stride {:?})",
        input.slot_valid.shape,
        input.slot_valid.stride
    );
    let contributions = input.contributions.read();
    contributions.validate()?;
    ensure!(
        contributions.shape == [rows, top_k, hidden]
            && contributions.stride == [u64::from(top_k) * u64::from(hidden), u64::from(hidden), 1],
        "w4a8 dispatch contributions must be dense [rows, top_k, hidden] (shape {:?}, stride {:?})",
        contributions.shape,
        contributions.stride
    );
    scratch.validate()?;
    ensure!(
        scratch.stride == [1]
            && u64::from(scratch.shape[0]) >= scratch_bytes(hidden, input.intermediate),
        "w4a8 dispatch requires contiguous scratch of sufficient length"
    );
    i32::try_from(experts)?;
    no_overlap(&input.x, &contributions, "x", "contributions")?;
    no_overlap(&input.x, scratch, "x", "scratch")?;
    no_overlap(&input.ids, &contributions, "ids", "contributions")?;
    no_overlap(&input.ids, scratch, "ids", "scratch")?;
    no_overlap(
        &input.route_weights,
        &contributions,
        "route_weights",
        "contributions",
    )?;
    no_overlap(&input.route_weights, scratch, "route_weights", "scratch")?;
    no_overlap(&input.slots, &contributions, "slots", "contributions")?;
    no_overlap(&input.slots, scratch, "slots", "scratch")?;
    no_overlap(
        &input.slot_valid,
        &contributions,
        "slot_valid",
        "contributions",
    )?;
    no_overlap(&input.slot_valid, scratch, "slot_valid", "scratch")?;
    no_overlap(scratch, &contributions, "scratch", "contributions")?;
    ensure!(
        input.swiglu_limit.is_finite() && input.swiglu_limit > 0.0,
        "w4a8 dispatch swiglu limit {} must be positive and finite",
        input.swiglu_limit
    );
    let intermediate = input.intermediate;
    #[cfg(test)]
    if let Some(capture) = input.projection_capture {
        capture.validate()?;
        ensure!(
            capture.shape == [rows, top_k, 3, intermediate]
                && capture.stride
                    == [
                        u64::from(top_k) * 3 * u64::from(intermediate),
                        3 * u64::from(intermediate),
                        u64::from(intermediate),
                        1,
                    ],
            "W4A8 projection capture extent"
        );
        no_overlap(&capture, &contributions, "capture", "contributions")?;
        no_overlap(&capture, scratch, "capture", "scratch")?;
        no_overlap(&capture, &input.x, "capture", "x")?;
    }
    ensure!(
        hidden >= W4A8_SCALE_BLOCK && hidden.is_multiple_of(W4A8_SCALE_BLOCK),
        "w4a8 dispatch hidden {hidden} must be a positive multiple of {W4A8_SCALE_BLOCK}"
    );
    ensure!(
        intermediate >= W4A8_SCALE_BLOCK && intermediate.is_multiple_of(W4A8_SCALE_BLOCK),
        "w4a8 dispatch intermediate {intermediate} must be a positive multiple of {W4A8_SCALE_BLOCK}"
    );
    let shared_gate_up = u64::from(hidden) + u64::from(hidden / W4A8_SCALE_BLOCK);
    let shared_down = u64::from(intermediate) + u64::from(intermediate / W4A8_SCALE_BLOCK);
    ensure!(
        shared_gate_up <= W4A8_SHARED_LIMIT && shared_down <= W4A8_SHARED_LIMIT,
        "w4a8 dispatch shared staging {shared_gate_up}/{shared_down} B exceeds the {W4A8_SHARED_LIMIT} B limit (hidden {hidden}, intermediate {intermediate})"
    );
    Ok(W4A8DispatchDims {
        rows,
        top_k,
        experts,
        hidden,
        intermediate,
    })
}

#[cfg(test)]
#[path = "w4a8_tests.rs"]
mod tests;
