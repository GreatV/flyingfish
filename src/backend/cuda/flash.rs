use crate::backend::gpu::{CudaFunction, LaunchConfig, PushKernelArg};
use crate::backend::gpu::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr};
use crate::backend::setup::{CONDITIONER_D128, IMAGE_D128_RESIDUAL, VAE_D64_WINDOWS};
#[cfg(feature = "cuda")]
use crate::backend::setup::{
    DeviceArchitecture, IMAGE_D128_SINGLE_PV, SM90_D64_SMEM_BYTES, SM90_D64_WINDOWS_SINGLE_PV,
    SM90_D128_BIDIR, SM90_D128_CAUSAL, SM90_D128_PREFIX, SM90_D128_SINGLE_PV, SM90_D128_SMEM_BYTES,
    SM90_D128_WINDOW, SM90_D256_BIDIR, SM90_D256_CAUSAL, SM90_D256_SMEM_BYTES, SM90_D256_SYMMETRIC,
    SM90_D256_WINDOW, SM90_D512_BIDIR, SM90_D512_CAUSAL, SM90_D512_SMEM_BYTES, VAE_D64_SINGLE_PV,
    VAE_D64_SINGLE_PV_Q128,
};
use anyhow::Context;
use anyhow::{Result, ensure};
use half::bf16;
#[cfg(feature = "cuda")]
use std::cell::Cell;
#[cfg(feature = "cuda")]
use std::ffi::c_void;
use std::sync::Arc;

/// One attention problem: `rows` query rows at absolute positions
/// `[start, start + rows)` against the head-major KV caches of `capacity`
/// positions. Q rows are `q_heads * head_dim` wide with head stride `head_dim`;
/// the row pitch is stated at the call site.
pub use super::verification::Shape;

pub struct Query<'a> {
    pub q: &'a CudaSlice<bf16>,
    pub q_row_stride: usize,
    pub k: &'a CudaSlice<bf16>,
    pub v: &'a CudaSlice<bf16>,
    pub out: &'a mut CudaSlice<bf16>,
    pub shape: Shape,
    pub keys: usize,
    pub prefix: Option<usize>,
    pub image_blocks: Option<(&'a CudaSlice<u32>, usize)>,
}

/// One window of row-indexed bidirectional attention: queries `[q_first, q_first + q_rows)` attend
/// KV source rows `index[at..at + count]`.
#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowWindow {
    pub q_first: u32,
    pub q_rows: u32,
    pub at: u32,
    pub count: u32,
}
#[cfg(feature = "cuda")]
unsafe impl DeviceRepr for RowWindow {}

/// Device window table and source-row index list for [`Flash::run_bidirectional_rows`].
#[cfg(feature = "cuda")]
pub struct RowWindows<'a> {
    pub windows: &'a CudaSlice<RowWindow>,
    pub index: &'a CudaSlice<u32>,
    pub max_q_rows: usize,
}

#[derive(Clone, Copy)]
pub struct Score {
    pub scale: f32,
    pub window_left: Option<usize>,
    pub window_right: Option<usize>,
}

impl Score {
    pub fn from_tokens(scale: f32, window_tokens: Option<usize>) -> Result<Self> {
        let window_left = window_tokens
            .map(|tokens| {
                tokens
                    .checked_sub(1)
                    .context("attention window must contain a token")
            })
            .transpose()?;
        Ok(Self {
            scale,
            window_left,
            window_right: None,
        })
    }
}

/// `attention_sink_rescale` and `attention_sink_rescale_f32` of the attention module.
fn sink_rescale_entries(stream: &Arc<CudaStream>) -> Result<[CudaFunction; 2]> {
    let module = super::cubin::module(stream.context(), "attention")?;
    Ok([
        module.load_function("attention_sink_rescale")?,
        module.load_function("attention_sink_rescale_f32")?,
    ])
}

/// Inclusive radii for a bidirectional window of `window` tokens: keys `q-left..=q+right`.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn window_radii(window: usize) -> (usize, usize) {
    (window.div_ceil(2) - 1, window / 2)
}

#[cfg(test)]
pub(crate) fn symmetric_visible(
    query: usize,
    key: usize,
    keys: usize,
    left: usize,
    right: usize,
) -> bool {
    (key as u64) + (left as u64) >= query as u64
        && (key as u64) <= (query as u64) + (right as u64)
        && key < keys
}

pub struct Flash {
    stream: Arc<CudaStream>,
    pub(super) lse: CudaSlice<f32>,
    /// `attention_sink_rescale` (BF16 sinks) and `attention_sink_rescale_f32`.
    sink_rescale: [CudaFunction; 2],
    native: Vec<CudaFunction>,
    #[cfg(feature = "cuda")]
    sm90_prefill: Option<Box<Sm90Prefill>>,
    #[cfg(feature = "cuda")]
    sm90_d64_windows: Option<Sm90Kernel>,
    geometry: [usize; 3],
    score: Option<Score>,
    tile: usize,
    shared: u32,
    threads: u32,
    split: Option<Split>,
    windows: Option<Windows>,
    position: u64,
    position_limit: u32,
    #[cfg(feature = "cuda")]
    full_q128: Option<CudaFunction>,
    #[cfg(feature = "cuda")]
    rows_bidir: Option<CudaFunction>,
}

#[cfg(feature = "cuda")]
struct Sm90Kernel {
    function: CudaFunction,
    shared: u32,
    tiles: u32,
}

#[cfg(feature = "cuda")]
struct Sm90Prefill {
    shared: u32,
    causal: Option<CudaFunction>,
    bidir: Option<CudaFunction>,
    prefix: Option<CudaFunction>,
    window: Option<CudaFunction>,
    symmetric: Option<CudaFunction>,
}

#[cfg(feature = "cuda")]
#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub(super) struct TensorMapArg(cudarc::driver::sys::CUtensorMap);

#[cfg(feature = "cuda")]
unsafe impl DeviceRepr for TensorMapArg {}

#[cfg(feature = "cuda")]
fn sm90_tma_geometry(
    base: u64,
    dims: [usize; 3],
    strides_elems: [usize; 2],
    box_dims: [u32; 3],
) -> Result<([u64; 3], [u64; 2], [u32; 3])> {
    ensure!(
        base != 0 && base.is_multiple_of(16),
        "sm90 TMA base pointer 0x{base:x} is not 16-byte aligned"
    );
    ensure!(
        dims.iter().all(|&d| d > 0 && d <= u32::MAX as usize),
        "sm90 TMA dimensions {dims:?} out of range"
    );
    ensure!(
        box_dims[0] == 64 && box_dims.iter().all(|&b| b > 0 && b <= 256),
        "sm90 TMA box {box_dims:?} requires 128B-swizzle 64-BF16 inner slab"
    );
    let mut strides_bytes = [0u64; 2];
    for (dst, &elems) in strides_bytes.iter_mut().zip(&strides_elems) {
        let bytes = (elems as u64)
            .checked_mul(2)
            .context("sm90 TMA stride overflow")?;
        ensure!(
            bytes > 0 && bytes.is_multiple_of(16) && bytes < (1u64 << 40),
            "sm90 TMA byte stride {bytes} violates 16B alignment or 40-bit limit"
        );
        *dst = bytes;
    }
    Ok((
        [dims[0] as u64, dims[1] as u64, dims[2] as u64],
        strides_bytes,
        box_dims,
    ))
}

#[cfg(feature = "cuda")]
pub(super) fn encode_tma_3d_bf16(
    base: u64,
    dims: [usize; 3],
    strides_elems: [usize; 2],
    box_dims: [u32; 3],
) -> Result<TensorMapArg> {
    use cudarc::driver::sys::{
        CUresult, CUtensorMap, CUtensorMapDataType, CUtensorMapFloatOOBfill, CUtensorMapInterleave,
        CUtensorMapL2promotion, CUtensorMapSwizzle, cuTensorMapEncodeTiled,
    };
    let (global_dim, global_strides, box_dim) =
        sm90_tma_geometry(base, dims, strides_elems, box_dims)?;
    let element_strides = [1u32, 1, 1];
    let mut map = CUtensorMap { opaque: [0; 16] };
    let status = unsafe {
        cuTensorMapEncodeTiled(
            &mut map,
            CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            3,
            base as *mut c_void,
            global_dim.as_ptr(),
            global_strides.as_ptr(),
            box_dim.as_ptr(),
            element_strides.as_ptr(),
            CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
            CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
            CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    ensure!(
        status == CUresult::CUDA_SUCCESS,
        "cuTensorMapEncodeTiled failed: {status:?}"
    );
    Ok(TensorMapArg(map))
}

#[cfg(feature = "cuda")]
fn load_sm90_function(
    ctx: &Arc<crate::backend::gpu::CudaContext>,
    name: &str,
    dynamic_shared: u32,
) -> Result<CudaFunction> {
    use cudarc::driver::sys::CUfunction_attribute as F;
    let module = super::cubin::module(ctx, "attention_sm90")?;
    let function = module
        .load_function(name)
        .with_context(|| format!("load {name}"))?;
    let shared = function
        .get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
        .with_context(|| format!("{name} SHARED_SIZE_BYTES"))?;
    let local = function
        .get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
        .with_context(|| format!("{name} LOCAL_SIZE_BYTES"))?;
    let registers = function
        .get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)
        .with_context(|| format!("{name} NUM_REGS"))?;
    let optin = super::optin_shared_bytes(ctx)
        .with_context(|| format!("{name} opt-in shared memory limit"))?;
    ensure!(
        local == 0 && (1..=255).contains(&registers),
        "{name} resource limit: registers={registers} local={local}"
    );
    let total_smem = usize::try_from(shared)?
        .checked_next_multiple_of(1024)
        .and_then(|aligned| aligned.checked_add(dynamic_shared as usize))
        .context("sm90 attention shared memory overflow")?;
    ensure!(
        total_smem <= optin,
        "{name} shared memory {total_smem} exceeds opt-in limit {optin}"
    );
    super::set_max_dynamic_shared_bytes(&function, dynamic_shared)?;
    let active = function
        .occupancy_max_active_blocks_per_multiprocessor(384, dynamic_shared as usize, None)
        .with_context(|| format!("{name} active blocks per SM"))?;
    ensure!(active > 0, "{name} has zero active blocks per SM");
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"attention_sm90": {
                "symbol": name,
                "registers": registers,
                "local_bytes": local,
                "dynamic_shared_bytes": dynamic_shared,
                "resident_blocks": active
            }})
        );
    }
    Ok(function)
}

struct Windows {
    offsets: CudaSlice<u32>,
    rows: usize,
    count: u32,
    tiles: u32,
    shared: u32,
}

struct Split {
    partial: CudaFunction,
    merge: CudaFunction,
    workspace: CudaSlice<f32>,
    capacity: usize,
    parts: u32,
    chunk: u32,
    shared: u32,
}

#[cfg(feature = "cuda")]
const SM80_D512_SMEM_BYTES: u32 = 131_072;
#[cfg(feature = "cuda")]
const SM80_D256_SMEM_BYTES: u32 = 131_072;
#[cfg(feature = "cuda")]
const SM80_164K_THREADS: u32 = 256;

#[cfg(feature = "cuda")]
pub(crate) fn sm80_164k_plan(
    sm: u32,
    head_dim: usize,
    optin_shared_bytes: usize,
) -> Option<(usize, u32, u32)> {
    if sm != 80 {
        return None;
    }
    let (tile, shared) = match head_dim {
        512 => (64usize, SM80_D512_SMEM_BYTES),
        256 => (128usize, SM80_D256_SMEM_BYTES),
        _ => return None,
    };
    (optin_shared_bytes >= shared as usize).then_some((tile, shared, SM80_164K_THREADS))
}

#[cfg(feature = "cuda")]
fn sm80_native_names(head_dim: usize, score: Option<Score>) -> &'static [&'static str] {
    let bidir_256 = if score.as_ref().is_some_and(|s| s.scale != 0.0625) {
        "attention_prefill_d256_bidirectional_scored_sm80"
    } else {
        "attention_prefill_d256_bidirectional_sm80"
    };
    if head_dim == 512 {
        &[
            "attention_prefill_d512_sm80",
            "attention_prefill_d512_bidirectional_sm80",
        ]
    } else if let Some(score) = score {
        if score.window_left.is_some() {
            if bidir_256 == "attention_prefill_d256_bidirectional_scored_sm80" {
                &[
                    "attention_prefill_d256_window_sm80",
                    "attention_prefill_d256_bidirectional_scored_sm80",
                    "attention_prefill_d256_symmetric_sm80",
                    "attention_prefill_d256_blocks_sm80",
                ]
            } else {
                &[
                    "attention_prefill_d256_window_sm80",
                    "attention_prefill_d256_bidirectional_sm80",
                    "attention_prefill_d256_symmetric_sm80",
                    "attention_prefill_d256_blocks_sm80",
                ]
            }
        } else if bidir_256 == "attention_prefill_d256_bidirectional_scored_sm80" {
            &[
                "attention_prefill_d256_scored_sm80",
                "attention_prefill_d256_bidirectional_scored_sm80",
                "attention_prefill_d256_symmetric_sm80",
                "attention_prefill_d256_blocks_sm80",
            ]
        } else {
            &[
                "attention_prefill_d256_scored_sm80",
                "attention_prefill_d256_bidirectional_sm80",
                "attention_prefill_d256_symmetric_sm80",
                "attention_prefill_d256_blocks_sm80",
            ]
        }
    } else {
        &[
            "attention_prefill_d256_sm80",
            "attention_prefill_d256_bidirectional_sm80",
            "attention_prefill_d256_symmetric_sm80",
            "attention_prefill_d256_blocks_sm80",
        ]
    }
}

// D128 native prefill requires head_dim 128 and q_heads a multiple of kv_heads.
fn native_d128(heads: usize, kv_heads: usize, head_dim: usize) -> bool {
    head_dim == 128 && kv_heads > 0 && heads.is_multiple_of(kv_heads)
}

// Turing shares one 32 KiB K/V staging buffer (64 KiB total); sm80+ keeps separate K and V (96 KiB).
#[cfg(any(feature = "cuda", test))]
const fn d256_dynamic_shared_bytes(sm: u32) -> u32 {
    if sm < 80 { 2 * 64 * 256 * 2 } else { 384 * 256 }
}

fn check_native_function(
    ctx: &Arc<crate::backend::gpu::CudaContext>,
    function: &CudaFunction,
    name: &str,
    threads: u32,
    dynamic_shared: u32,
    set_dynamic: bool,
) -> Result<i64> {
    let optin = super::optin_shared_bytes(ctx)
        .with_context(|| format!("{name} opt-in shared memory limit"))?;
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let shared = function
            .get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
            .with_context(|| format!("{name} SHARED_SIZE_BYTES"))?;
        let local = function
            .get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
            .with_context(|| format!("{name} LOCAL_SIZE_BYTES"))?;
        let registers = function
            .get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)
            .with_context(|| format!("{name} NUM_REGS"))?;
        ensure!(
            local == 0 && (1..=255).contains(&registers),
            "native prefill {name} resource limit: registers={registers} local={local}"
        );
        ensure!(
            usize::try_from(dynamic_shared as i32 + shared)? <= optin,
            "native prefill {name} shared memory does not fit"
        );
        if set_dynamic {
            super::set_max_dynamic_shared_bytes(function, dynamic_shared)?;
        }
    }
    #[cfg(feature = "rocm")]
    {
        ensure!(
            function.max_threads_per_block()? >= threads as i32
                && function.local_size_bytes()? == 0
                && function.shared_size_bytes()? as usize <= optin,
            "HIP native prefill {name} resources exceed device limits"
        );
        if set_dynamic {
            super::set_max_dynamic_shared_bytes(function, dynamic_shared)?;
        }
    }
    let active = function
        .occupancy_max_active_blocks_per_multiprocessor(threads, dynamic_shared as usize, None)
        .with_context(|| format!("{name} active blocks per SM"))?;
    ensure!(
        active > 0,
        "native prefill {name} has zero active blocks per SM"
    );
    Ok(i64::from(active))
}

fn split_extent(capacity: usize, heads: usize, resident: usize) -> Result<(usize, usize)> {
    ensure!(
        capacity > 0 && capacity <= i32::MAX as usize,
        "invalid split attention capacity"
    );
    ensure!(
        heads > 0 && resident > 0,
        "invalid split attention occupancy"
    );
    let wave = resident.div_ceil(heads).min(capacity.div_ceil(32));
    let chunk = capacity
        .div_ceil(wave)
        .div_ceil(32)
        .checked_mul(32)
        .context("split attention chunk overflow")?;
    Ok((capacity.div_ceil(chunk), chunk))
}

#[cfg(feature = "rocm")]
impl Split {
    fn new(stream: &Arc<CudaStream>, rows: usize, heads: usize, capacity: usize) -> Result<Self> {
        let ctx = stream.context();
        let module = super::cubin::module(ctx, "attention")?;
        let partial = module.load_function("attention_partial_d512")?;
        let merge = module.load_function("attention_merge_d512")?;
        for function in [&partial, &merge] {
            check_native_function(ctx, function, "attention_d512_split", 128, 0, true)?;
        }
        let resident =
            partial.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)? as usize;
        let units = usize::try_from(ctx.properties.compute_units)?;
        let (parts, chunk) = split_extent(
            capacity,
            heads,
            units
                .checked_mul(resident)
                .context("HIP D512 resident grid overflow")?,
        )?;
        ensure!(
            parts <= super::max_grid_dim(ctx)?[0] as usize,
            "HIP D512 partition grid exceeds device limit"
        );
        let elements = rows
            .min(16)
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(parts))
            .and_then(|n| n.checked_mul(514))
            .context("HIP D512 workspace overflow")?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"native_attention_split": {
                    "head_dim":512,"capacity":capacity,"heads":heads,"max_rows":rows.min(16),
                    "compute_units":units,"resident_blocks_per_cu":resident,"parts":parts,"chunk":chunk,
                    "workspace_bytes":elements.checked_mul(4).context("HIP D512 workspace bytes overflow")?
                }})
            );
        }
        Ok(Self {
            partial,
            merge,
            workspace: stream.alloc_zeros(elements)?,
            capacity,
            parts: u32::try_from(parts)?,
            chunk: u32::try_from(chunk)?,
            shared: 0,
        })
    }
}

// Turing shares one 32 KiB K/V tile plus 16 KiB Q and 8 KiB partial (56 KiB); sm80+ keeps separate K and V (88 KiB).
#[cfg(any(feature = "cuda", test))]
const fn d512_dynamic_shared_bytes(sm: u32) -> u32 {
    if sm < 80 { 57_344 } else { 90_112 }
}

#[cfg(feature = "cuda")]
impl Split {
    fn new(stream: &Arc<CudaStream>, rows: usize, heads: usize, capacity: usize) -> Result<Self> {
        use cudarc::driver::sys::CUdevice_attribute as A;
        let ctx = stream.context();
        let module = super::cubin::module(ctx, "attention_native")?;
        let partial = module.load_function("attention_partial_d512")?;
        let merge = module.load_function("attention_merge_d512")?;
        let partial_shared = d512_dynamic_shared_bytes(super::cubin::capability(ctx)?);
        for (function, shared) in [(&partial, partial_shared), (&merge, 0)] {
            check_native_function(ctx, function, "attention_d512_split", 128, shared, true)?;
        }
        let resident = partial.occupancy_max_active_blocks_per_multiprocessor(
            128,
            partial_shared as usize,
            None,
        )? as usize;
        let sms = usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?;
        let (parts, chunk) = split_extent(
            capacity,
            heads,
            sms.checked_mul(resident)
                .context("D512 resident grid overflow")?,
        )?;
        ensure!(
            parts <= super::max_grid_dim(ctx)?[2] as usize,
            "D512 split grid exceeds device limit"
        );
        let elements = rows
            .min(16)
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(parts))
            .and_then(|v| v.checked_mul(514))
            .context("D512 partial workspace overflow")?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"native_attention_split":{
                    "head_dim":512,"capacity":capacity,"heads":heads,"max_rows":rows.min(16),
                    "sms":sms,"resident_blocks_per_sm":resident,"parts":parts,"chunk":chunk,
                    "workspace_bytes":elements.checked_mul(4).context("D512 workspace bytes overflow")?
                }})
            );
        }
        Ok(Self {
            partial,
            merge,
            workspace: stream.alloc_zeros(elements)?,
            capacity,
            parts: u32::try_from(parts)?,
            chunk: u32::try_from(chunk)?,
            shared: partial_shared,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Attention {
    q: u64,
    k: u64,
    v: u64,
    out: u64,
    lse: u64,
    rows: u32,
    capacity: u32,
    q_stride: u32,
    q_heads: u32,
    group: u32,
    start: u32,
    position: u64,
}
unsafe impl DeviceRepr for Attention {}

impl Flash {
    pub(super) fn allocated_bytes(&self) -> usize {
        4 * (self.lse.len()
            + self.split.as_ref().map_or(0, |split| split.workspace.len())
            + self
                .windows
                .as_ref()
                .map_or(0, |windows| windows.offsets.len()))
    }

    pub fn workspace(
        stream: &Arc<CudaStream>,
        rows: usize,
        heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<usize> {
        let elements = rows
            .checked_mul(heads)
            .context("prefill LSE extent overflow")?;
        let mut bytes = elements.checked_mul(4).context("LSE bytes overflow")?;
        if head_dim == 512 {
            #[cfg(feature = "cuda")]
            let (resident, units) = {
                use cudarc::driver::sys::CUdevice_attribute as A;
                let ctx = stream.context();
                let module = super::cubin::module(ctx, "attention_native")?;
                let partial = module.load_function("attention_partial_d512")?;
                let partial_shared = d512_dynamic_shared_bytes(super::cubin::capability(ctx)?);
                super::set_max_dynamic_shared_bytes(&partial, partial_shared)?;
                let resident = partial.occupancy_max_active_blocks_per_multiprocessor(
                    128,
                    partial_shared as usize,
                    None,
                )? as usize;
                (
                    resident,
                    usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?,
                )
            };
            #[cfg(feature = "rocm")]
            let (resident, units) = {
                let ctx = stream.context();
                let module = super::cubin::module(ctx, "attention")?;
                let partial = module.load_function("attention_partial_d512")?;
                let resident =
                    partial.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)? as usize;
                (resident, usize::try_from(ctx.properties.compute_units)?)
            };
            let (parts, _) = split_extent(
                capacity,
                heads,
                units
                    .checked_mul(resident)
                    .context("D512 resident grid overflow")?,
            )?;
            let partial = rows
                .min(16)
                .checked_mul(heads)
                .and_then(|n| n.checked_mul(parts))
                .and_then(|n| n.checked_mul(514))
                .and_then(|n| n.checked_mul(4))
                .context("D512 partial workspace overflow")?;
            bytes = bytes
                .checked_add(partial)
                .context("attention workspace bytes overflow")?;
        }
        Ok(bytes)
    }

    /// Query tile rows for the bound prefill family.
    pub fn tile(head_dim: usize) -> Result<usize> {
        ensure!(
            matches!(head_dim, 64 | 72 | 128 | 256 | 512),
            "prefill binds head dims 64, 72, 128, 256 and 512 (asked for {head_dim})"
        );
        #[cfg(feature = "cuda")]
        {
            Ok(if head_dim == 512 { 16 } else { 64 })
        }
        #[cfg(feature = "rocm")]
        {
            ensure!(head_dim != 72, "HIP D72 prefill is not bound");
            Ok(if head_dim == 128 { 32 } else { 16 })
        }
    }

    /// LSE is F32 [heads, rows], allocated once at setup.
    pub fn new(
        stream: Arc<CudaStream>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        ensure!(
            !matches!(head_dim, 64 | 72 | 512),
            "D64, D72 and D512 require an explicit score binding"
        );
        let scale = if head_dim == 256 {
            0.0625
        } else {
            std::f32::consts::FRAC_1_SQRT_2 / 8.0
        };
        Self::new_with_score(
            stream,
            rows,
            heads,
            kv_heads,
            head_dim,
            Score::from_tokens(scale, None)?,
            rows,
        )
    }

    // Compares resident Q-rows/SM: q128_resident * 128 >= baseline_resident * baseline_tile.
    #[cfg(any(feature = "cuda", test))]
    fn q128_qrow_occupancy_ok(
        q128_resident: u32,
        baseline_resident: u32,
        baseline_tile: usize,
    ) -> bool {
        q128_resident > 0
            && (q128_resident as usize).saturating_mul(crate::backend::setup::IMAGE_D128_Q128_TILE)
                >= (baseline_resident as usize).saturating_mul(baseline_tile)
    }

    pub(crate) fn with_full_single_probability(self) -> Result<Self> {
        ensure!(
            self.geometry[2] == 128 && self.score.is_none() && self.native.len() == 3,
            "single-probability attention requires the BF16 D128 full binding"
        );
        #[cfg(feature = "cuda")]
        let mut this = self;
        #[cfg(feature = "cuda")]
        {
            use cudarc::driver::sys::CUfunction_attribute as F;
            let ctx = this.stream.context();
            let sm = super::cubin::capability(ctx)?;
            let arch = DeviceArchitecture::Cuda(sm);
            let optin = super::optin_shared_bytes(ctx)?;
            if arch.sm90_wgmma_d128_eligible(optin) {
                let single_pv = load_sm90_function(ctx, SM90_D128_SINGLE_PV, SM90_D128_SMEM_BYTES)?;
                if let Some(sm90) = this.sm90_prefill.as_mut() {
                    sm90.bidir = Some(single_pv);
                } else {
                    this.sm90_prefill = Some(Box::new(Sm90Prefill {
                        shared: SM90_D128_SMEM_BYTES,
                        causal: None,
                        bidir: Some(single_pv),
                        prefix: None,
                        window: None,
                        symmetric: None,
                    }));
                }
            }
            let name = arch.image_d128_full_symbol();
            if name == IMAGE_D128_SINGLE_PV {
                let module = super::cubin::module(ctx, "attention_native")?;
                let function = module.load_function(name)?;
                let registers = function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
                let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
                let shared = function.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
                ensure!(
                    local == 0 && registers <= 255,
                    "{name} registers={registers} local={local}"
                );
                ensure!(
                    shared + this.shared as i32 <= i32::try_from(super::optin_shared_bytes(ctx)?)?,
                    "single-probability attention shared memory exceeds capacity"
                );
                super::set_max_dynamic_shared_bytes(&function, this.shared)?;
                let resident = function.occupancy_max_active_blocks_per_multiprocessor(
                    this.threads,
                    this.shared as usize,
                    None,
                )?;
                let previous = this.native[1].occupancy_max_active_blocks_per_multiprocessor(
                    this.threads,
                    this.shared as usize,
                    None,
                )?;
                ensure!(
                    resident >= previous && resident > 0,
                    "single-probability attention occupancy decreased"
                );
                if crate::backend::diagnostics_enabled() {
                    eprintln!(
                        "{}",
                        serde_json::json!({"attention_probability": {
                            "symbol":name,"registers":registers,"local_bytes":local,
                            "dynamic_shared_bytes":this.shared,"resident_blocks":resident,
                            "previous_resident_blocks":previous
                        }})
                    );
                }
                this.native[1] = function;
                let optin = super::optin_shared_bytes(ctx)?;
                if DeviceArchitecture::Cuda(sm).image_d128_q128_eligible(optin) {
                    let q128_name = crate::backend::setup::IMAGE_D128_SINGLE_PV_Q128;
                    let q128_shared = crate::backend::setup::IMAGE_D128_Q128_SMEM_BYTES;
                    let q128 = module.load_function(q128_name)?;
                    let q128_regs = q128.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
                    let q128_local = q128.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
                    let q128_static = q128.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
                    ensure!(
                        q128_local == 0 && q128_regs <= 255,
                        "{q128_name} registers={q128_regs} local={q128_local}"
                    );
                    ensure!(
                        q128_static + q128_shared as i32 <= i32::try_from(optin)?,
                        "{q128_name} shared memory exceeds capacity"
                    );
                    q128.set_attribute(
                        F::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        q128_shared as i32,
                    )?;
                    let q128_resident = q128.occupancy_max_active_blocks_per_multiprocessor(
                        128,
                        q128_shared as usize,
                        None,
                    )?;
                    ensure!(
                        Self::q128_qrow_occupancy_ok(q128_resident, resident, this.tile),
                        "{q128_name} Q-row occupancy {} < baseline {}",
                        q128_resident as usize * crate::backend::setup::IMAGE_D128_Q128_TILE,
                        resident as usize * this.tile
                    );
                    if crate::backend::diagnostics_enabled() {
                        eprintln!(
                            "{}",
                            serde_json::json!({"attention_probability": {
                                "symbol":q128_name,"registers":q128_regs,"local_bytes":q128_local,
                                "dynamic_shared_bytes":q128_shared,"resident_blocks":q128_resident,
                                "previous_resident_blocks":resident
                            }})
                        );
                    }
                    this.full_q128 = Some(q128);
                }
            } else if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "{}",
                    serde_json::json!({"attention_probability": {
                        "symbol":name,"capability":sm,"form":"residual"
                    }})
                );
            }
        }
        #[cfg(feature = "cuda")]
        {
            Ok(this)
        }
        #[cfg(feature = "rocm")]
        {
            let mut this = self;
            let ctx = this.stream.context();
            let name = "attention_prefill_d128_bidirectional_single_pv";
            let module = super::cubin::module(ctx, "attention")?;
            let function = module.load_function(name)?;
            check_native_function(ctx, &function, name, 128, 0, true)?;
            let resident = function.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)?;
            let previous =
                this.native[1].occupancy_max_active_blocks_per_multiprocessor(128, 0, None)?;
            ensure!(
                resident >= previous && resident > 0,
                "single-probability attention occupancy decreased"
            );
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "{}",
                    serde_json::json!({"attention_probability": {
                        "symbol": name,
                        "local_bytes": function.local_size_bytes()?,
                        "shared_bytes": function.shared_size_bytes()?,
                        "resident_blocks": resident,
                        "previous_resident_blocks": previous
                    }})
                );
            }
            this.native[1] = function;
            Ok(this)
        }
    }

    pub fn new_with_score(
        stream: Arc<CudaStream>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        score: Score,
        capacity: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(head_dim, 64 | 72 | 128 | 256 | 512),
            "score binding requires D64, D72, D128, D256 or D512"
        );
        ensure!(
            score.scale.is_finite() && score.scale > 0.0,
            "invalid attention score multiplier"
        );
        ensure!(
            score.window_left.is_none_or(|w| w <= i32::MAX as usize),
            "attention window exceeds indexing range"
        );
        ensure!(
            score.window_right.is_none_or(|w| w <= i32::MAX as usize),
            "attention window exceeds indexing range"
        );
        ensure!(
            score.window_right.is_none() || score.window_left.is_some(),
            "attention right radius requires a left radius"
        );
        ensure!(
            head_dim != 512 || score.window_left.is_none(),
            "D512 binds full causal attention"
        );
        ensure!(
            !matches!(head_dim, 64 | 72) || (score.window_left.is_none() && heads == kv_heads),
            "D64/D72 bind full bidirectional multi-head attention"
        );
        let legacy_scale = if head_dim == 256 {
            0.0625
        } else {
            std::f32::consts::FRAC_1_SQRT_2 / 8.0
        };
        let explicit = matches!(head_dim, 64 | 72 | 512)
            || score.scale != legacy_scale
            || score.window_left.is_some()
            || score.window_right.is_some();
        ensure!(
            head_dim != 128 || !explicit,
            "D128 explicit score is not bound"
        );
        Self::bind(
            stream,
            rows,
            heads,
            kv_heads,
            head_dim,
            explicit.then_some(score),
            capacity,
        )
    }

    fn bind(
        stream: Arc<CudaStream>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        score: Option<Score>,
        capacity: usize,
    ) -> Result<Self> {
        let base_tile = Self::tile(head_dim)?;
        #[cfg(feature = "cuda")]
        let sm = super::cubin::capability(stream.context())?;
        #[cfg(feature = "cuda")]
        let base_shared = if head_dim == 256 {
            d256_dynamic_shared_bytes(sm)
        } else if head_dim == 512 {
            d512_dynamic_shared_bytes(sm)
        } else {
            (384 * if head_dim == 72 { 128 } else { head_dim }) as u32
        };
        ensure!(
            rows > 0 && heads > 0 && kv_heads > 0 && heads.is_multiple_of(kv_heads),
            "invalid prefill attention geometry: rows={rows}, q_heads={heads}, kv_heads={kv_heads}, head_dim={head_dim}"
        );
        ensure!(
            matches!(head_dim, 64 | 72 | 128 | 256 | 512),
            "unsupported prefill attention head dimension {head_dim}"
        );
        #[cfg(feature = "rocm")]
        ensure!(
            capacity >= rows,
            "HIP attention capacity is below query workspace"
        );
        let elements = rows
            .checked_mul(heads)
            .context("prefill LSE extent overflow")?;
        ensure!(
            elements <= u32::MAX as usize,
            "prefill LSE indexing exceeds u32"
        );
        #[cfg(feature = "cuda")]
        let (tile, dynamic_shared, threads, native) = {
            let bidirectional_256 = if score.as_ref().is_some_and(|score| score.scale != 0.0625) {
                "attention_prefill_d256_bidirectional_scored"
            } else {
                "attention_prefill_d256_bidirectional"
            };
            if matches!(head_dim, 64 | 72 | 256 | 512) || native_d128(heads, kv_heads, head_dim) {
                let ctx = stream.context();
                ensure!(
                    heads <= super::max_grid_dim(ctx)?[1] as usize,
                    "prefill heads exceed grid limit"
                );
                let optin = super::optin_shared_bytes(ctx)?;
                let sm80 = sm80_164k_plan(sm, head_dim, optin);
                let (tile, dynamic_shared, threads) =
                    sm80.unwrap_or((base_tile, base_shared, 128u32));
                let names: &[&str] = if sm80.is_some() {
                    sm80_native_names(head_dim, score)
                } else if matches!(head_dim, 64 | 72) {
                    if head_dim == 72 {
                        &["attention_prefill_d72_bidirectional"]
                    } else {
                        &["attention_prefill_d64_bidirectional"]
                    }
                } else if head_dim == 512 {
                    &[
                        "attention_prefill_d512",
                        "attention_prefill_d512_bidirectional",
                    ]
                } else if let Some(score) = score {
                    if score.window_left.is_some() {
                        &[
                            "attention_prefill_d256_window",
                            bidirectional_256,
                            "attention_prefill_d256_symmetric",
                            "attention_prefill_d256_blocks",
                        ]
                    } else {
                        &[
                            "attention_prefill_d256_scored",
                            bidirectional_256,
                            "attention_prefill_d256_symmetric",
                            "attention_prefill_d256_blocks",
                        ]
                    }
                } else if head_dim == 256 {
                    &[
                        "attention_prefill_d256",
                        bidirectional_256,
                        "attention_prefill_d256_symmetric",
                        "attention_prefill_d256_blocks",
                    ]
                } else if (heads, kv_heads) == (32, 4) {
                    &[CONDITIONER_D128, "attention_prefill_d128_window"]
                } else {
                    &[
                        CONDITIONER_D128,
                        IMAGE_D128_RESIDUAL,
                        "attention_prefill_d128_prefix",
                    ]
                };
                let module = super::cubin::module(ctx, "attention_native")?;
                let mut functions = Vec::with_capacity(names.len());
                for name in names {
                    let function = module.load_function(name)?;
                    check_native_function(ctx, &function, name, threads, dynamic_shared, true)?;
                    functions.push(function);
                }
                (tile, dynamic_shared, threads, functions)
            } else {
                anyhow::bail!(
                    "no native prefill binding for rows={rows}, q_heads={heads}, kv_heads={kv_heads}, head_dim={head_dim}"
                )
            }
        };
        #[cfg(feature = "rocm")]
        let (tile, dynamic_shared, threads, native) = {
            let tile = base_tile;
            let dynamic_shared = 0u32;
            let threads = 128u32;
            let ctx = stream.context();
            ctx.require_wmma().context("native prefill attention")?;
            let [max_grid_x, max_grid_y, _] = super::max_grid_dim(ctx)?;
            ensure!(
                heads <= max_grid_y as usize,
                "prefill heads exceed grid limit"
            );
            ensure!(
                rows.div_ceil(tile) <= max_grid_x as usize,
                "prefill query tiles exceed grid limit"
            );
            let names: &[&str] = if head_dim == 64 {
                &["attention_prefill_d64_bidirectional"]
            } else if head_dim == 512 {
                &[
                    "attention_prefill_d512",
                    "attention_prefill_d512_bidirectional",
                ]
            } else if let Some(score) = score.filter(|_| head_dim == 256) {
                if score.window_left.is_some() {
                    &[
                        "attention_prefill_d256_window",
                        "attention_prefill_d256_bidirectional_scored",
                        "attention_prefill_d256_symmetric",
                    ]
                } else {
                    &[
                        "attention_prefill_d256_scored",
                        "attention_prefill_d256_bidirectional_scored",
                        "attention_prefill_d256_symmetric",
                    ]
                }
            } else if head_dim == 256 {
                &[
                    "attention_prefill_d256",
                    "attention_prefill_d256_bidirectional",
                    "attention_prefill_d256_symmetric",
                ]
            } else if (heads, kv_heads) == (32, 4) {
                &[CONDITIONER_D128, "attention_prefill_d128_window"]
            } else {
                ensure!(
                    native_d128(heads, kv_heads, head_dim),
                    "HIP native D128 prefill geometry is not bound"
                );
                &[
                    CONDITIONER_D128,
                    IMAGE_D128_RESIDUAL,
                    "attention_prefill_d128_prefix",
                ]
            };
            let module = super::cubin::module(ctx, "attention")?;
            let functions = names
                .iter()
                .map(|name| {
                    let function = module.load_function(name)?;
                    check_native_function(ctx, &function, name, threads, 0, true)?;
                    Ok(function)
                })
                .collect::<Result<Vec<_>>>()?;
            (tile, dynamic_shared, threads, functions)
        };
        #[cfg(feature = "cuda")]
        let sm90_prefill = if head_dim == 128 && score.is_none() {
            let ctx = stream.context();
            let sm = super::cubin::capability(ctx)?;
            let optin = super::optin_shared_bytes(ctx)?;
            if DeviceArchitecture::Cuda(sm).sm90_wgmma_d128_eligible(optin) {
                let causal = Some(load_sm90_function(
                    ctx,
                    SM90_D128_CAUSAL,
                    SM90_D128_SMEM_BYTES,
                )?);
                if (heads, kv_heads) == (32, 4) {
                    Some(Sm90Prefill {
                        shared: SM90_D128_SMEM_BYTES,
                        causal,
                        bidir: None,
                        prefix: None,
                        window: Some(load_sm90_function(
                            ctx,
                            SM90_D128_WINDOW,
                            SM90_D128_SMEM_BYTES,
                        )?),
                        symmetric: None,
                    })
                } else {
                    Some(Sm90Prefill {
                        shared: SM90_D128_SMEM_BYTES,
                        causal,
                        bidir: Some(load_sm90_function(
                            ctx,
                            SM90_D128_BIDIR,
                            SM90_D128_SMEM_BYTES,
                        )?),
                        prefix: Some(load_sm90_function(
                            ctx,
                            SM90_D128_PREFIX,
                            SM90_D128_SMEM_BYTES,
                        )?),
                        window: None,
                        symmetric: None,
                    })
                }
            } else {
                None
            }
        } else if head_dim == 256 {
            let ctx = stream.context();
            let sm = super::cubin::capability(ctx)?;
            let optin = super::optin_shared_bytes(ctx)?;
            if DeviceArchitecture::Cuda(sm).sm90_wgmma_d256_eligible(optin) {
                let has_window = score.as_ref().is_some_and(|s| s.window_left.is_some());
                Some(Sm90Prefill {
                    shared: SM90_D256_SMEM_BYTES,
                    causal: (!has_window)
                        .then(|| load_sm90_function(ctx, SM90_D256_CAUSAL, SM90_D256_SMEM_BYTES))
                        .transpose()?,
                    bidir: Some(load_sm90_function(
                        ctx,
                        SM90_D256_BIDIR,
                        SM90_D256_SMEM_BYTES,
                    )?),
                    prefix: None,
                    window: has_window
                        .then(|| load_sm90_function(ctx, SM90_D256_WINDOW, SM90_D256_SMEM_BYTES))
                        .transpose()?,
                    symmetric: Some(load_sm90_function(
                        ctx,
                        SM90_D256_SYMMETRIC,
                        SM90_D256_SMEM_BYTES,
                    )?),
                })
            } else {
                None
            }
        } else if head_dim == 512 {
            let ctx = stream.context();
            let sm = super::cubin::capability(ctx)?;
            let optin = super::optin_shared_bytes(ctx)?;
            if DeviceArchitecture::Cuda(sm).sm90_wgmma_d512_eligible(optin) {
                Some(Sm90Prefill {
                    shared: SM90_D512_SMEM_BYTES,
                    causal: Some(load_sm90_function(
                        ctx,
                        SM90_D512_CAUSAL,
                        SM90_D512_SMEM_BYTES,
                    )?),
                    bidir: Some(load_sm90_function(
                        ctx,
                        SM90_D512_BIDIR,
                        SM90_D512_SMEM_BYTES,
                    )?),
                    prefix: None,
                    window: None,
                    symmetric: None,
                })
            } else {
                None
            }
        } else {
            None
        };
        let split = if head_dim == 512 {
            Some(Split::new(&stream, rows, heads, capacity)?)
        } else {
            None
        };
        let lse = stream.alloc_zeros(elements)?;
        let sink_rescale = sink_rescale_entries(&stream)?;
        Ok(Self {
            stream,
            lse,
            sink_rescale,
            native,
            #[cfg(feature = "cuda")]
            sm90_prefill: sm90_prefill.map(Box::new),
            #[cfg(feature = "cuda")]
            sm90_d64_windows: None,
            geometry: [heads, kv_heads, head_dim],
            score,
            tile,
            shared: dynamic_shared,
            threads,
            split,
            windows: None,
            position: 0,
            position_limit: 0,
            #[cfg(feature = "cuda")]
            full_q128: None,
            #[cfg(feature = "cuda")]
            rows_bidir: None,
        })
    }

    pub fn new_f16(
        stream: Arc<CudaStream>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        score: Score,
    ) -> Result<Self> {
        let tile = 64usize;
        let physical_dim = match head_dim {
            16 | 64 => 64usize,
            96 => 96usize,
            _ => anyhow::bail!("unsupported F16 prefill head dimension {head_dim}"),
        };
        let dynamic_shared = (384 * physical_dim) as u32;
        ensure!(
            rows > 0 && heads > 0 && kv_heads > 0 && heads.is_multiple_of(kv_heads),
            "invalid F16 prefill geometry"
        );
        let elements = rows
            .checked_mul(heads)
            .context("prefill LSE extent overflow")?;
        ensure!(
            elements <= u32::MAX as usize,
            "prefill LSE indexing exceeds u32"
        );
        #[cfg(feature = "rocm")]
        {
            let _ = (stream, score, tile, dynamic_shared);
            anyhow::bail!("HIP native F16 prefill geometry is not bound");
        }
        #[cfg(feature = "cuda")]
        {
            let native = {
                use cudarc::driver::sys::CUfunction_attribute as F;
                let ctx = stream.context();
                ensure!(
                    heads <= super::max_grid_dim(ctx)?[1] as usize,
                    "prefill heads exceed grid limit"
                );
                let module = super::cubin::module(ctx, "attention_native")?;
                let name = match head_dim {
                    16 => "attention_prefill_d16_bidirectional_f16",
                    64 => "attention_prefill_d64_bidirectional_f16",
                    96 => "attention_prefill_d96_bidirectional_f16",
                    _ => unreachable!(),
                };
                let function = module.load_function(name)?;
                let shared = function.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
                let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
                let registers = function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
                ensure!(
                    local == 0 && registers <= 255,
                    "native prefill {name} resource limit: registers={registers} local={local}"
                );
                ensure!(
                    shared <= i32::try_from(super::optin_shared_bytes(ctx)?)?,
                    "native prefill {name} shared memory does not fit"
                );
                ensure!(
                    function.occupancy_max_active_blocks_per_multiprocessor(
                        128,
                        dynamic_shared as usize,
                        None
                    )? > 0,
                    "native prefill {name} has zero resident blocks"
                );
                vec![function]
            };
            let lse = stream.alloc_zeros(elements)?;
            let sink_rescale = sink_rescale_entries(&stream)?;
            Ok(Self {
                stream,
                lse,
                sink_rescale,
                native,
                sm90_prefill: None,
                sm90_d64_windows: None,
                geometry: [heads, kv_heads, head_dim],
                score: Some(score),
                tile,
                shared: dynamic_shared,
                threads: 128,
                split: None,
                windows: None,
                position: 0,
                position_limit: 0,
                full_q128: None,
                rows_bidir: None,
            })
        }
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn set_f16_reference(&mut self, reference: usize) -> Result<()> {
        ensure!(self.geometry[2] == 96, "F16 reference requires D96");
        let name = match reference {
            0 => "attention_prefill_d96_bidirectional_f16",
            1 => "attention_prefill_d96_bidirectional_f16_reload",
            2 => "attention_prefill_d96_bidirectional_f16_padded",
            _ => anyhow::bail!("unknown F16 attention reference {reference}"),
        };
        self.native = vec![
            super::cubin::module(self.stream.context(), "attention_native")?.load_function(name)?,
        ];
        self.shared = if reference == 2 { 49_152 } else { 36_864 };
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn bind_f16_windows(&mut self, offsets: &[u32]) -> Result<()> {
        ensure!(
            self.geometry[2] == 16,
            "grouped F16 windows require logical D16"
        );
        let tile = u32::try_from(self.tile)?;
        self.bind_windows(
            offsets,
            48,
            "attention_prefill_d16_bidirectional_f16_windows",
            tile,
            self.shared,
        )
    }

    pub fn bind_bf16_windows(&mut self, offsets: &[u32], video: bool) -> Result<()> {
        ensure!(self.geometry[2] == 64, "grouped BF16 windows require D64");
        ensure!(
            self.score
                .is_some_and(|score| score.window_left.is_none() && score.window_right.is_none())
                && self.position == 0,
            "grouped BF16 windows require an unmasked fixed score"
        );
        #[cfg(feature = "cuda")]
        {
            let ctx = self.stream.context();
            let sm = super::cubin::capability(ctx).context("D64 window compute capability")?;
            let optin = super::optin_shared_bytes(ctx)?;
            let arch = DeviceArchitecture::Cuda(sm);
            let longest = offsets
                .windows(2)
                .map(|v| v[1].saturating_sub(v[0]))
                .max()
                .unwrap_or(0);
            if arch.sm90_wgmma_d64_eligible(video, longest, optin) {
                let (rows, count, tiles) = Self::window_geometry(
                    offsets,
                    i32::MAX as u32,
                    self.geometry[0],
                    self.lse.len(),
                    128,
                )?;
                let [max_grid_x, _, max_grid_z] = super::max_grid_dim(ctx)?;
                ensure!(
                    count <= max_grid_z && tiles <= max_grid_x,
                    "attention windows exceed device grid limits"
                );
                let function =
                    load_sm90_function(ctx, SM90_D64_WINDOWS_SINGLE_PV, SM90_D64_SMEM_BYTES)?;
                let offsets = self.stream.clone_htod(offsets)?;
                self.sm90_d64_windows = Some(Sm90Kernel {
                    function,
                    shared: SM90_D64_SMEM_BYTES,
                    tiles,
                });
                self.windows = Some(Windows {
                    offsets,
                    rows,
                    count,
                    tiles,
                    shared: SM90_D64_SMEM_BYTES,
                });
                return Ok(());
            }
            self.sm90_d64_windows = None;
            let (symbol, tile, shared) = arch.vae_d64_window_plan(video, longest, optin);
            self.bind_windows(offsets, i32::MAX as u32, symbol, tile, shared)
        }
        #[cfg(feature = "rocm")]
        {
            let _ = video;
            self.bind_windows(
                offsets,
                i32::MAX as u32,
                VAE_D64_WINDOWS,
                u32::try_from(self.tile)?,
                self.shared,
            )
        }
    }

    fn window_geometry(
        offsets: &[u32],
        max_rows: u32,
        heads: usize,
        lse: usize,
        tile: u32,
    ) -> Result<(usize, u32, u32)> {
        ensure!(
            tile > 0
                && max_rows > 0
                && offsets.len() >= 2
                && offsets[0] == 0
                && offsets
                    .windows(2)
                    .all(|v| v[0] < v[1] && v[1] - v[0] <= max_rows),
            "invalid attention window offsets"
        );
        let rows = *offsets.last().context("attention window offsets empty")? as usize;
        ensure!(
            rows <= i32::MAX as usize
                && heads > 0
                && rows.checked_mul(heads).is_some_and(|n| n <= lse),
            "attention windows exceed LSE capacity/index range"
        );
        let count = u32::try_from(offsets.len() - 1)?;
        let longest = offsets
            .windows(2)
            .map(|v| v[1] - v[0])
            .max()
            .context("attention windows empty")?;
        Ok((rows, count, longest.div_ceil(tile)))
    }

    fn bind_windows(
        &mut self,
        offsets: &[u32],
        max_rows: u32,
        name: &str,
        tile: u32,
        shared: u32,
    ) -> Result<()> {
        let (rows, count, tiles) =
            Self::window_geometry(offsets, max_rows, self.geometry[0], self.lse.len(), tile)?;
        let ctx = self.stream.context();
        let [max_grid_x, _, max_grid_z] = super::max_grid_dim(ctx)?;
        ensure!(
            count <= max_grid_z && tiles <= max_grid_x,
            "attention windows exceed device grid limits"
        );
        let module = if cfg!(feature = "rocm") {
            "attention"
        } else {
            "attention_native"
        };
        let module = super::cubin::module(ctx, module)?;
        let load = |symbol: &str| {
            module
                .load_function(symbol)
                .with_context(|| format!("load {symbol}"))
        };
        let function = load(name)?;
        let set_dynamic = shared > self.shared;
        let active = check_native_function(ctx, &function, name, 128, shared, set_dynamic)?;
        #[cfg(feature = "cuda")]
        if name == VAE_D64_SINGLE_PV || name == VAE_D64_SINGLE_PV_Q128 {
            let residual = load(VAE_D64_WINDOWS)?;
            let previous =
                check_native_function(ctx, &residual, VAE_D64_WINDOWS, 128, self.shared, false)?;
            ensure!(
                active * i64::from(tile) >= previous * 64,
                "{name} resident Q rows/SM {} below {VAE_D64_WINDOWS} {}",
                active * i64::from(tile),
                previous * 64
            );
        }
        #[cfg(feature = "rocm")]
        let _ = active;
        let offsets = self.stream.clone_htod(offsets)?;
        if self.native.len() == 1 {
            self.native.push(function);
        } else {
            self.native[1] = function;
        }
        self.windows = Some(Windows {
            offsets,
            rows,
            count,
            tiles,
            shared,
        });
        Ok(())
    }

    pub fn run_f16(
        &mut self,
        q: &crate::backend::gpu::CudaView<'_, half::f16>,
        q_row_stride: usize,
        k: &crate::backend::gpu::CudaView<'_, half::f16>,
        v: &crate::backend::gpu::CudaView<'_, half::f16>,
        out: &mut crate::backend::gpu::CudaViewMut<'_, half::f16>,
        (rows, keys, capacity): (usize, usize, usize),
    ) -> Result<()> {
        let [q_heads, kv_heads, head_dim] = self.geometry;
        ensure!(
            matches!(head_dim, 16 | 64 | 96),
            "invalid F16 prefill head dimension"
        );
        ensure!(
            rows > 0 && keys > 0 && keys <= capacity && capacity <= i32::MAX as usize,
            "invalid F16 prefill row/key/capacity extents"
        );
        ensure!(
            q_row_stride >= q_heads * head_dim
                && q_row_stride <= u32::MAX as usize
                && q_row_stride.is_multiple_of(8),
            "prefill Q row pitch {q_row_stride} is invalid"
        );
        ensure!(
            rows * q_heads <= self.lse.len(),
            "prefill LSE buffer is too small"
        );
        let q_span = rows
            .saturating_sub(1)
            .checked_mul(q_row_stride)
            .and_then(|span| span.checked_add(q_heads * head_dim))
            .context("prefill Q extent overflow")?;
        ensure!(q_span <= q.len(), "prefill Q buffer is too small");
        let cache_span = capacity
            .checked_mul(kv_heads)
            .and_then(|x| x.checked_mul(head_dim))
            .context("prefill cache span overflow")?;
        ensure!(
            cache_span <= k.len() && cache_span <= v.len(),
            "prefill KV buffers are too small"
        );
        ensure!(
            rows * q_heads * head_dim <= out.len(),
            "prefill output buffer is too small"
        );
        self.stream.context().bind_to_thread()?;
        let (q, _q) = q.device_ptr(&self.stream);
        let (k, _k) = k.device_ptr(&self.stream);
        let (v, _v) = v.device_ptr(&self.stream);
        let (out, _out) = out.device_ptr_mut(&self.stream);
        let (lse, _lse) = self.lse.device_ptr_mut(&self.stream);
        let windows = self.windows.as_ref();
        if let Some(windows) = windows {
            ensure!(
                head_dim == 16 && rows == windows.rows && keys == rows && capacity == rows,
                "F16 grouped rows/keys/capacity mismatch"
            );
        }
        let native = self
            .native
            .get(usize::from(windows.is_some()))
            .context("F16 native function missing")?;
        let score = self.score.as_ref().context("F16 score missing")?;
        let args = Attention {
            q,
            k,
            v,
            out,
            lse,
            rows: rows as u32,
            capacity: capacity as u32,
            q_stride: q_row_stride as u32,
            q_heads: q_heads as u32,
            group: (q_heads / kv_heads) as u32,
            start: 0,
            position: 0,
        };
        let key_extent = keys as u32;
        unsafe {
            let mut launch = self.stream.launch_builder(native);
            launch.arg(&args).arg(&key_extent).arg(&score.scale);
            if let Some(windows) = windows {
                launch.arg(&windows.offsets).arg(&windows.count);
            }
            launch.launch(LaunchConfig {
                grid_dim: (
                    if windows.is_some() {
                        1
                    } else {
                        rows.div_ceil(self.tile) as u32
                    },
                    q_heads as u32,
                    windows.map_or(1, |v| v.count),
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: self.shared,
            })?;
        }
        Ok(())
    }

    pub fn bind_position(&mut self, position: &CudaSlice<i32>, limit: usize) -> Result<()> {
        ensure!(position.len() == 1, "attention position must be scalar");
        ensure!(
            limit <= i32::MAX as usize,
            "attention position limit exceeds i32"
        );
        let (ptr, _position) = position.device_ptr(&self.stream);
        self.position = ptr;
        self.position_limit = limit as u32;
        Ok(())
    }

    /// Runs prefill attention on one chunk. `q` is the normed, RoPE'd `[rows, q_heads,
    /// head_dim]` view (head stride `head_dim`); `q_row_stride` is its element
    /// pitch between rows — 6144 for the Q38 split Q, not a fused qkv. `k` and
    /// `v` are the head-major caches `[kv_heads, capacity, head_dim]` that
    /// `tcmqa_d256_rope_k_scatter` / `_v_scatter` write, holding every position
    /// `[0, start + rows)`.
    pub fn run(
        &mut self,
        q: &CudaSlice<bf16>,
        q_row_stride: usize,
        k: &CudaSlice<bf16>,
        v: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        shape: Shape,
    ) -> Result<()> {
        let keys = shape
            .start
            .checked_add(shape.rows)
            .context("prefill key extent overflow")?;
        self.run_masked(Query {
            q,
            q_row_stride,
            k,
            v,
            out,
            shape,
            keys,
            prefix: None,
            image_blocks: None,
        })
    }

    /// `keys` is the populated sequence extent; `prefix` enables bidirectional prefix rows.
    pub fn run_masked(&mut self, query: Query<'_>) -> Result<()> {
        self.run_masked_impl(query, 0, 0, 0, 0)
    }

    /// Offset order is Q, K, V and output elements.
    pub fn run_masked_with_offsets(&mut self, query: Query<'_>, offsets: [usize; 4]) -> Result<()> {
        self.run_masked_impl(query, offsets[0], offsets[1], offsets[2], offsets[3])
    }

    /// Runs bidirectional D128 attention over multiple disjoint query windows in one launch,
    /// reading head-major K/V rows through `windows.index`.
    #[cfg(feature = "cuda")]
    pub fn run_bidirectional_rows(
        &mut self,
        query: Query<'_>,
        windows: RowWindows<'_>,
    ) -> Result<()> {
        let Query {
            q,
            q_row_stride,
            k,
            v,
            out,
            shape,
            keys,
            prefix,
            image_blocks,
        } = query;
        ensure!(
            [shape.q_heads, shape.kv_heads, shape.head_dim] == self.geometry
                && shape.head_dim == 128
                && !shape.causal
                && shape.window_left.is_none()
                && shape.start == 0
                && keys == shape.capacity
                && prefix.is_none()
                && image_blocks.is_none()
                && self.windows.is_none()
                && self.position == 0,
            "row-indexed bidirectional attention requires D128 full bidirectional geometry"
        );
        ensure!(
            [shape.rows, shape.capacity, shape.q_heads, shape.kv_heads]
                .iter()
                .all(|&x| x > 0 && x <= i32::MAX as usize)
                && shape.q_heads.is_multiple_of(shape.kv_heads),
            "invalid row-indexed attention dimensions"
        );
        ensure!(
            shape.rows * shape.q_heads <= self.lse.len(),
            "prefill LSE buffer is too small"
        );
        ensure!(
            q_row_stride >= shape.q_heads * 128
                && q_row_stride <= u32::MAX as usize
                && q_row_stride.is_multiple_of(8),
            "prefill Q row pitch {q_row_stride} is below one head row"
        );
        let q_span = shape
            .rows
            .saturating_sub(1)
            .checked_mul(q_row_stride)
            .and_then(|span| span.checked_add(shape.q_heads * 128))
            .context("prefill Q extent overflow")?;
        ensure!(q_span <= q.len(), "prefill Q buffer is too small");
        let cache_span = shape
            .capacity
            .checked_mul(shape.kv_heads)
            .and_then(|x| x.checked_mul(128))
            .context("prefill cache span overflow")?;
        ensure!(
            cache_span <= k.len() && cache_span <= v.len(),
            "prefill KV buffers are too small"
        );
        ensure!(
            shape
                .rows
                .checked_mul(shape.q_heads)
                .and_then(|n| n.checked_mul(128))
                .is_some_and(|span| span <= out.len()),
            "prefill output buffer is too small"
        );
        let count = windows.windows.len();
        ensure!(
            count > 0
                && windows.max_q_rows > 0
                && windows.max_q_rows <= shape.rows
                && !windows.index.is_empty(),
            "invalid row-indexed attention window table"
        );
        let ctx = self.stream.context();
        ctx.bind_to_thread()?;
        let [max_gx, max_gy, max_gz] = super::max_grid_dim(ctx)?;
        let q_tiles = windows.max_q_rows.div_ceil(64);
        ensure!(
            q_tiles <= max_gx as usize
                && shape.q_heads <= max_gy as usize
                && count <= max_gz as usize,
            "row-indexed attention grid ({q_tiles}, {}, {count}) exceeds device limits",
            shape.q_heads
        );
        const SHARED: u32 = 49_152;
        if self.rows_bidir.is_none() {
            let module = super::cubin::module(ctx, "attention_native")?;
            let name = "attention_prefill_d128_bidirectional_rows";
            let function = module.load_function(name)?;
            check_native_function(ctx, &function, name, 128, SHARED, true)?;
            self.rows_bidir = Some(function);
        }
        let function = self
            .rows_bidir
            .as_ref()
            .context("row-indexed bidirectional attention kernel missing")?;
        let (q_ptr, _q) = q.device_ptr(&self.stream);
        let (k_ptr, _k) = k.device_ptr(&self.stream);
        let (v_ptr, _v) = v.device_ptr(&self.stream);
        let (out_ptr, _out) = out.device_ptr_mut(&self.stream);
        let (lse_ptr, _lse) = self.lse.device_ptr_mut(&self.stream);
        let (win_ptr, _win) = windows.windows.device_ptr(&self.stream);
        let (idx_ptr, _idx) = windows.index.device_ptr(&self.stream);
        let args = Attention {
            q: q_ptr,
            k: k_ptr,
            v: v_ptr,
            out: out_ptr,
            lse: lse_ptr,
            rows: shape.rows as u32,
            capacity: shape.capacity as u32,
            q_stride: q_row_stride as u32,
            q_heads: shape.q_heads as u32,
            group: (shape.q_heads / shape.kv_heads) as u32,
            start: 0,
            position: 0,
        };
        unsafe {
            self.stream
                .launch_builder(function)
                .arg(&args)
                .arg(&win_ptr)
                .arg(&idx_ptr)
                .launch(LaunchConfig {
                    grid_dim: (q_tiles as u32, shape.q_heads as u32, count as u32),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: SHARED,
                })?;
        }
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn lse_dtoh(&self) -> Result<Vec<f32>> {
        Ok(self.stream.clone_dtoh(&self.lse)?)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn without_sm90_prefill(mut self) -> Self {
        self.sm90_prefill = None;
        self
    }

    fn run_masked_impl(
        &mut self,
        query: Query<'_>,
        q_offset: usize,
        k_offset: usize,
        v_offset: usize,
        out_offset: usize,
    ) -> Result<()> {
        let Query {
            q,
            q_row_stride,
            k,
            v,
            out,
            shape,
            keys,
            prefix,
            image_blocks,
        } = query;
        ensure!(
            [shape.q_heads, shape.kv_heads, shape.head_dim] == self.geometry,
            "prefill geometry differs from setup binding"
        );
        let end = shape
            .start
            .checked_add(shape.rows)
            .context("prefill query extent overflow")?;
        if let Some((blocks, origin)) = image_blocks {
            ensure!(
                shape.causal
                    && prefix.is_none()
                    && shape.head_dim == 256
                    && shape.window_left.is_some()
                    && self.score.is_some()
                    && origin
                        .checked_add(end)
                        .and_then(|n| n.checked_mul(2))
                        .is_some_and(|n| n <= blocks.len()),
                "image-block prefill requires complete bounds, a sliding D256 score and no prefix mask"
            );
        }
        ensure!(
            end <= keys && keys <= shape.capacity && keys <= i32::MAX as usize,
            "prefill populated key extent does not cover queries or exceeds capacity"
        );
        ensure!(
            prefix.is_none_or(|p| p <= keys),
            "prefill prefix exceeds populated keys"
        );
        ensure!(
            prefix.is_none() || !shape.causal,
            "prefix-LM uses its own causal suffix mask"
        );
        ensure!(
            prefix.is_none() || shape.head_dim == 128,
            "prefix-LM requires D128"
        );
        let mode = if image_blocks.is_some() {
            5
        } else if prefix.is_some() {
            2
        } else if shape.window_left.is_some() && !shape.causal {
            6
        } else if shape.causal {
            0
        } else {
            1
        };
        let bidirectional_only = matches!(self.geometry[2], 64 | 72);
        ensure!(
            !bidirectional_only || mode == 1,
            "D64/D72 require bidirectional attention"
        );
        ensure!(
            mode == 0
                || mode == 6
                || image_blocks.is_some()
                || (shape.window_left.is_none()
                    && (self.native.len() >= 3
                        || bidirectional_only
                        || (shape.head_dim == 512 && mode == 1))),
            "prefill mask is not bound for this geometry/window"
        );
        ensure!(
            [
                shape.rows,
                shape.start,
                shape.capacity,
                shape.q_heads,
                shape.kv_heads
            ]
            .iter()
            .all(|&x| x <= i32::MAX as usize),
            "prefill dimensions exceed i32"
        );
        ensure!(
            shape
                .window_left
                .is_none_or(|window| window <= i32::MAX as usize),
            "prefill window exceeds i32"
        );
        ensure!(
            matches!(shape.head_dim, 64 | 72 | 128 | 256 | 512),
            "prefill binds head dims 64, 72, 128, 256 and 512 (got {})",
            shape.head_dim
        );
        ensure!(shape.rows > 0, "prefill needs at least one query row");
        ensure!(
            shape.kv_heads > 0 && shape.q_heads.is_multiple_of(shape.kv_heads),
            "prefill query heads must be a multiple of the KV heads"
        );
        ensure!(
            shape
                .start
                .checked_add(shape.rows)
                .is_some_and(|end| end <= shape.capacity),
            "prefill range exceeds cache"
        );
        ensure!(
            q_row_stride >= shape.q_heads * shape.head_dim
                && q_row_stride <= u32::MAX as usize
                && q_row_stride.is_multiple_of(8),
            "prefill Q row pitch {q_row_stride} is below one head row"
        );
        ensure!(
            shape.rows * shape.q_heads <= self.lse.len(),
            "prefill LSE buffer is too small"
        );
        let q_span = shape
            .rows
            .saturating_sub(1)
            .checked_mul(q_row_stride)
            .and_then(|span| span.checked_add(shape.q_heads * shape.head_dim))
            .context("prefill Q extent overflow")?;
        ensure!(
            q_span
                .checked_add(q_offset)
                .is_some_and(|span| span <= q.len()),
            "prefill Q buffer is too small"
        );
        let cache_span = shape
            .capacity
            .checked_mul(shape.kv_heads)
            .and_then(|x| x.checked_mul(shape.head_dim))
            .ok_or_else(|| anyhow::anyhow!("prefill cache span overflow"))?;
        ensure!(
            cache_span
                .checked_add(k_offset)
                .is_some_and(|span| span <= k.len())
                && cache_span
                    .checked_add(v_offset)
                    .is_some_and(|span| span <= v.len()),
            "prefill KV buffers are too small"
        );
        ensure!(
            shape
                .rows
                .checked_mul(shape.q_heads)
                .and_then(|n| n.checked_mul(shape.head_dim))
                .and_then(|n| n.checked_add(out_offset))
                .is_some_and(|span| span <= out.len()),
            "prefill output buffer is too small"
        );
        let windows = self.windows.as_ref();
        if let Some(windows) = windows {
            ensure!(
                shape.head_dim == 64
                    && mode == 1
                    && self.position == 0
                    && shape.rows == windows.rows
                    && keys == windows.rows
                    && shape.capacity == windows.rows,
                "BF16 grouped rows/keys/capacity mismatch"
            );
        }
        self.stream.context().bind_to_thread()?;
        let (q, _q) = q.device_ptr(&self.stream);
        let (k, _k) = k.device_ptr(&self.stream);
        let (v, _v) = v.device_ptr(&self.stream);
        let (out, _out) = out.device_ptr_mut(&self.stream);
        let q = q + (q_offset * 2) as u64;
        let k = k + (k_offset * 2) as u64;
        let v = v + (v_offset * 2) as u64;
        let out = out + (out_offset * 2) as u64;
        let (lse, _lse) = self.lse.device_ptr_mut(&self.stream);
        #[cfg(feature = "cuda")]
        if let (Some(windows), Some(sm90)) = (windows, self.sm90_d64_windows.as_ref()) {
            ensure!(
                shape.start == 0 && shape.q_heads == shape.kv_heads,
                "sm90 D64 windows require start=0 and multi-head layout"
            );
            let score = self.score.context("BF16 grouped score missing")?;
            let tmap_q = encode_tma_3d_bf16(
                q,
                [64, shape.q_heads, shape.rows],
                [64, q_row_stride],
                [64, 1, 64],
            )?;
            let tmap_k = encode_tma_3d_bf16(
                k,
                [64, shape.rows, shape.kv_heads],
                [64, shape.capacity * 64],
                [64, 128, 1],
            )?;
            let tmap_v = encode_tma_3d_bf16(
                v,
                [64, shape.rows, shape.kv_heads],
                [64, shape.capacity * 64],
                [64, 128, 1],
            )?;
            let windows_i = i32::try_from(windows.count)?;
            let rows_i = i32::try_from(shape.rows)?;
            let q_heads_i = i32::try_from(shape.q_heads)?;
            unsafe {
                self.stream
                    .launch_builder(&sm90.function)
                    .arg(&tmap_q)
                    .arg(&tmap_k)
                    .arg(&tmap_v)
                    .arg(&out)
                    .arg(&lse)
                    .arg(&windows.offsets)
                    .arg(&windows_i)
                    .arg(&rows_i)
                    .arg(&q_heads_i)
                    .arg(&score.scale)
                    .launch(LaunchConfig {
                        grid_dim: (sm90.tiles, shape.q_heads as u32, windows.count),
                        block_dim: (384, 1, 1),
                        shared_mem_bytes: sm90.shared,
                    })?;
            }
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if let Some(sm90) = self.sm90_prefill.as_ref().filter(|_| {
            windows.is_none()
                && image_blocks.is_none()
                && (self.position == 0 || shape.head_dim == 512)
                && !(shape.head_dim == 512
                    && mode == 0
                    && shape.rows <= 16
                    && self.split.as_ref().is_some_and(|s| s.parts > 1))
        }) {
            ensure!(
                shape.window_left.is_none()
                    || self.geometry == [32, 4, 128]
                    || (self.geometry[2] == 256 && self.score.is_some()),
                "native prefill window is not bound for this geometry"
            );
            ensure!(
                self.score
                    .is_none_or(|score| shape.window_left == score.window_left),
                "native prefill window differs from setup binding"
            );
            if let Some(split) = &self.split {
                ensure!(
                    shape.capacity == split.capacity,
                    "D512 capacity differs from setup binding"
                );
            }
            let sm90_window = shape.window_left.is_some() && mode == 0;
            let func = if sm90_window {
                sm90.window.as_ref()
            } else {
                match mode {
                    0 => sm90.causal.as_ref(),
                    1 => sm90.bidir.as_ref(),
                    2 => sm90.prefix.as_ref(),
                    6 => sm90.symmetric.as_ref(),
                    _ => None,
                }
            };
            if let Some(function) = func {
                let d = shape.head_dim;
                let bq: usize = if d == 512 { 64 } else { 128 };
                let bk: u32 = if d >= 256 { 64 } else { 128 };
                let kv_rows = if d == 512 && mode == 0 && self.position != 0 {
                    shape.capacity
                } else {
                    keys
                };
                let tmap_q = encode_tma_3d_bf16(
                    q,
                    [d, shape.q_heads, shape.rows],
                    [d, q_row_stride],
                    [64, 1, 64],
                )?;
                let tmap_k = encode_tma_3d_bf16(
                    k,
                    [d, kv_rows, shape.kv_heads],
                    [d, shape.capacity * d],
                    [64, bk, 1],
                )?;
                let tmap_v = encode_tma_3d_bf16(
                    v,
                    [d, kv_rows, shape.kv_heads],
                    [d, shape.capacity * d],
                    [64, bk, 1],
                )?;
                let start_i = i32::try_from(if self.position == 0 {
                    shape.start
                } else {
                    (self.position_limit as usize).min(shape.capacity - shape.rows)
                })?;
                let pos_ptr = self.position;
                let rows_i = i32::try_from(shape.rows)?;
                let keys_i = i32::try_from(keys)?;
                let extra_i = if sm90_window || mode == 6 {
                    i32::try_from(shape.window_left.context("window missing")?)?
                } else if mode == 2 {
                    i32::try_from(prefix.context("prefix missing")?)?
                } else {
                    0i32
                };
                let right_i = if mode == 6 {
                    let left = shape.window_left.context("symmetric window missing")?;
                    i32::try_from(self.score.and_then(|s| s.window_right).unwrap_or(left))?
                } else {
                    0i32
                };
                let q_heads_i = i32::try_from(shape.q_heads)?;
                let group_i = i32::try_from(shape.q_heads / shape.kv_heads)?;
                let scale = self.score.map_or_else(
                    || {
                        if d == 256 {
                            0.0625f32
                        } else {
                            std::f32::consts::FRAC_1_SQRT_2 / 8.0f32
                        }
                    },
                    |s| s.scale,
                );
                let launch_cfg = LaunchConfig {
                    grid_dim: (shape.rows.div_ceil(bq) as u32, shape.q_heads as u32, 1),
                    block_dim: (384, 1, 1),
                    shared_mem_bytes: sm90.shared,
                };
                unsafe {
                    let mut launch = self.stream.launch_builder(function);
                    launch
                        .arg(&tmap_q)
                        .arg(&tmap_k)
                        .arg(&tmap_v)
                        .arg(&out)
                        .arg(&lse);
                    if d == 512 && mode == 0 {
                        launch.arg(&pos_ptr).arg(&start_i).arg(&rows_i).arg(&keys_i);
                    } else if mode == 6 {
                        launch
                            .arg(&start_i)
                            .arg(&rows_i)
                            .arg(&keys_i)
                            .arg(&extra_i)
                            .arg(&right_i);
                    } else if sm90_window || mode == 2 {
                        launch.arg(&start_i).arg(&rows_i).arg(&keys_i).arg(&extra_i);
                    } else if mode == 0 {
                        launch.arg(&start_i).arg(&rows_i).arg(&keys_i);
                    } else {
                        launch.arg(&rows_i).arg(&keys_i);
                    }
                    launch
                        .arg(&q_heads_i)
                        .arg(&group_i)
                        .arg(&scale)
                        .launch(launch_cfg)?;
                }
                return Ok(());
            }
        }
        ensure!(
            shape.window_left.is_none()
                || self.geometry == [32, 4, 128]
                || (self.geometry[2] == 256 && self.score.is_some()),
            "native prefill window is not bound for this geometry"
        );
        let window = shape.window_left.is_some();
        let native = self
            .native
            .get(if windows.is_some() {
                1
            } else if image_blocks.is_some() {
                3
            } else if bidirectional_only {
                0
            } else if mode == 6 {
                2
            } else if window && self.score.is_none() && mode != 6 {
                1
            } else {
                mode
            })
            .with_context(|| {
                format!(
                    "native prefill mask {mode} is not bound for q_heads={}, kv_heads={}, head_dim={}",
                    shape.q_heads, shape.kv_heads, shape.head_dim
                )
            })?;
        ensure!(
            self.score
                .is_none_or(|score| shape.window_left == score.window_left),
            "native prefill window differs from setup binding"
        );
        let args = Attention {
            q,
            k,
            v,
            out,
            lse,
            rows: shape.rows as u32,
            capacity: shape.capacity as u32,
            q_stride: q_row_stride as u32,
            q_heads: shape.q_heads as u32,
            group: (shape.q_heads / shape.kv_heads) as u32,
            start: if self.position == 0 {
                shape.start as u32
            } else {
                self.position_limit
                    .min((shape.capacity - shape.rows) as u32)
            },
            position: self.position,
        };
        if let Some(split) = &mut self.split {
            ensure!(
                shape.capacity == split.capacity,
                "D512 capacity differs from setup binding"
            );
            if mode == 0 && shape.rows <= 16 && split.parts > 1 {
                let (partials, _partials) = split.workspace.device_ptr_mut(&self.stream);
                let scale = self.score.context("D512 score is not bound")?.scale;
                #[cfg(feature = "cuda")]
                let grid = (1, shape.q_heads as u32, split.parts);
                #[cfg(feature = "rocm")]
                let grid = (split.parts, shape.q_heads as u32, 1);
                unsafe {
                    self.stream
                        .launch_builder(&split.partial)
                        .arg(&args)
                        .arg(&scale)
                        .arg(&partials)
                        .arg(&split.parts)
                        .arg(&split.chunk)
                        .launch(LaunchConfig {
                            grid_dim: grid,
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: split.shared,
                        })?;
                    self.stream
                        .launch_builder(&split.merge)
                        .arg(&args)
                        .arg(&partials)
                        .arg(&split.parts)
                        .launch(LaunchConfig {
                            grid_dim: (shape.rows as u32, shape.q_heads as u32, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                return Ok(());
            }
        }
        let extent = shape.window_left.or(prefix).unwrap_or(keys) as u32;
        unsafe {
            let mut launch = self.stream.launch_builder(native);
            launch.arg(&args);
            if let Some(windows) = windows {
                let score = self.score.context("BF16 grouped score missing")?;
                let keys = keys as u32;
                launch
                    .arg(&keys)
                    .arg(&score.scale)
                    .arg(&windows.offsets)
                    .arg(&windows.count);
                launch.launch(LaunchConfig {
                    grid_dim: (windows.tiles, shape.q_heads as u32, windows.count),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: windows.shared,
                })?;
                return Ok(());
            }
            if let Some((blocks, origin)) = image_blocks {
                let score = self.score.context("image-block score is not bound")?;
                let (bounds, _bounds) = blocks.device_ptr(&self.stream);
                let keys = keys as u32;
                let origin = u32::try_from(origin)?;
                launch.arg(&keys);
                let window = score.window_left.map_or(u32::MAX, |w| w as u32);
                launch.arg(&window);
                launch.arg(&score.scale).arg(&bounds).arg(&origin);
                launch.launch(LaunchConfig {
                    grid_dim: (
                        shape.rows.div_ceil(self.tile) as u32,
                        shape.q_heads as u32,
                        1,
                    ),
                    block_dim: (self.threads, 1, 1),
                    shared_mem_bytes: self.shared,
                })?;
                return Ok(());
            }
            if let Some(score) = &self.score {
                let window = score.window_left.map_or(u32::MAX, |w| w as u32);
                let key_extent = keys as u32;
                let right = score.window_right.map_or(window, |w| w as u32);
                if bidirectional_only {
                    launch.arg(&extent);
                } else if shape.head_dim == 256 {
                    if mode == 1 {
                        launch.arg(&key_extent);
                    } else if mode == 6 {
                        launch.arg(&key_extent).arg(&window).arg(&right);
                    } else if score.window_left.is_some() {
                        launch.arg(&window);
                    } else if mode != 0 {
                        launch.arg(&extent);
                    }
                }
                if mode != 0 && shape.head_dim == 512 {
                    launch.arg(&extent);
                }
                launch.arg(&score.scale);
                launch.launch(LaunchConfig {
                    grid_dim: (
                        shape.rows.div_ceil(self.tile) as u32,
                        shape.q_heads as u32,
                        1,
                    ),
                    block_dim: (self.threads, 1, 1),
                    shared_mem_bytes: self.shared,
                })?;
                return Ok(());
            }
            #[cfg(feature = "cuda")]
            if mode == 1
                && !window
                && shape.rows >= crate::backend::setup::IMAGE_D128_Q128_TILE
                && let Some(q128) = &self.full_q128
            {
                drop(launch);
                let mut q128_launch = self.stream.launch_builder(q128);
                q128_launch.arg(&args).arg(&extent);
                q128_launch.launch(LaunchConfig {
                    grid_dim: (
                        shape
                            .rows
                            .div_ceil(crate::backend::setup::IMAGE_D128_Q128_TILE)
                            as u32,
                        shape.q_heads as u32,
                        1,
                    ),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: crate::backend::setup::IMAGE_D128_Q128_SMEM_BYTES,
                })?;
                return Ok(());
            }
            let key_extent = keys as u32;
            if mode == 6 {
                launch
                    .arg(&key_extent)
                    .arg(&extent)
                    .arg(&extent)
                    .arg(&0.0625f32);
            } else {
                if mode != 0 || window {
                    launch.arg(&extent);
                }
            }
            launch.launch(LaunchConfig {
                grid_dim: (
                    shape.rows.div_ceil(self.tile) as u32,
                    shape.q_heads as u32,
                    1,
                ),
                block_dim: (self.threads, 1, 1),
                shared_mem_bytes: self.shared,
            })?;
        }
        Ok(())
    }

    pub fn apply_sinks(
        &mut self,
        sinks: &CudaSlice<bf16>,
        output: &mut CudaSlice<bf16>,
        rows: usize,
        heads: usize,
    ) -> Result<()> {
        self.rescale_sinks(0, sinks, (output, 0), rows, heads)
    }

    /// `apply_sinks` with F32 sink logits on the `rows` output rows from `row0`.
    pub fn apply_sinks_f32(
        &mut self,
        sinks: &CudaSlice<f32>,
        (output, row0): (&mut CudaSlice<bf16>, usize),
        rows: usize,
        heads: usize,
    ) -> Result<()> {
        self.rescale_sinks(1, sinks, (output, row0), rows, heads)
    }

    fn rescale_sinks<T: DeviceRepr>(
        &mut self,
        entry: usize,
        sinks: &CudaSlice<T>,
        (output, row0): (&mut CudaSlice<bf16>, usize),
        rows: usize,
        heads: usize,
    ) -> Result<()> {
        ensure!(
            rows > 0 && heads > 0 && rows <= i32::MAX as usize && heads <= i32::MAX as usize,
            "attention sink rescale dimensions exceed i32"
        );
        ensure!(
            sinks.len() == heads && self.lse.len() >= rows * heads,
            "attention sink extents differ: sinks={}, lse={}, rows={rows}, heads={heads}",
            sinks.len(),
            self.lse.len()
        );
        ensure!(
            output.len() >= (row0 + rows) * heads * 128,
            "attention sink output extent is below (row0 + rows)*heads*128"
        );
        self.stream.context().bind_to_thread()?;
        let (lse, _lse) = self.lse.device_ptr(&self.stream);
        let (sinks, _sinks) = sinks.device_ptr(&self.stream);
        let (output, _output) = output.device_ptr_mut(&self.stream);
        let output = output + (row0 * heads * 128 * 2) as u64;
        let elements = rows
            .checked_mul(heads)
            .and_then(|count| count.checked_mul(128))
            .context("attention sink output extent overflow")?;
        let blocks = elements.div_ceil(256).min(65_535);
        unsafe {
            self.stream
                .launch_builder(&self.sink_rescale[entry])
                .arg(&lse)
                .arg(&sinks)
                .arg(&output)
                .arg(&(rows as i32))
                .arg(&(heads as i32))
                .launch(LaunchConfig {
                    grid_dim: (blocks as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
pub(crate) struct F32Mask {
    pub(crate) causal: bool,
    pub(crate) valid_keys: u32,
    pub(crate) query_base: u32,
    pub(crate) window: u32,
}

#[cfg(feature = "cuda")]
pub(crate) struct F32Attention {
    stream: Arc<CudaStream>,
    geometry: [u32; 5],
    tile: u32,
    key_chunk: u32,
    partials: CudaSlice<f32>,
    sum_parts: CudaFunction,
    scores: CudaSlice<f32>,
    probabilities: CudaSlice<f32>,
    softmax: CudaFunction,
    masked_softmax: CudaFunction,
    length_query: Cell<u64>,
    length_valid: Cell<u64>,
    #[cfg(test)]
    strided_n: Cell<u64>,
    #[cfg(test)]
    masked_softmax_n: Cell<u64>,
    #[cfg(test)]
    softmax_n: Cell<u64>,
    #[cfg(test)]
    sum_n: Cell<u64>,
}

#[cfg(feature = "cuda")]
impl F32Attention {
    pub(crate) fn workspace_bytes(&self) -> usize {
        (self.partials.len() + self.scores.len() + self.probabilities.len()) * size_of::<f32>()
    }
    /// Query rows processed per workspace pass.
    pub(crate) fn tile(&self) -> u32 {
        self.tile
    }
    pub(crate) fn required_bytes(geometry: [u32; 5]) -> Result<usize> {
        let (bytes, _, _) = Self::row_bytes(geometry)?;
        bytes
            .checked_mul((geometry[1] as usize).min(128))
            .context("F32 attention full tile overflow")
    }
    fn row_bytes(geometry: [u32; 5]) -> Result<(usize, u32, u32)> {
        let [heads, _, keys, dim, value_dim] = geometry;
        ensure!(
            geometry.iter().all(|&d| d > 0) && dim.is_multiple_of(4) && value_dim.is_multiple_of(4),
            "F32 attention dimensions"
        );
        let key_chunk = keys.div_ceil(32).max(512).next_multiple_of(4);
        let parts = keys.div_ceil(key_chunk);
        let row_bytes = usize::try_from(heads)?
            .checked_mul((keys as usize) * 8 + (parts as usize) * (value_dim as usize) * 4)
            .context("F32 attention workspace overflow")?;
        Ok((row_bytes, key_chunk, parts))
    }
    pub(crate) fn new(
        stream: Arc<CudaStream>,
        geometry: [u32; 5],
        workspace_bytes: usize,
    ) -> Result<Self> {
        let [heads, queries, keys, _, value_dim] = geometry;
        let (row_bytes, key_chunk, parts) = Self::row_bytes(geometry)?;
        let tile = u32::try_from((workspace_bytes / row_bytes).min(queries as usize).min(128))?;
        ensure!(
            tile > 0,
            "F32 attention needs at least {row_bytes} workspace bytes; available {workspace_bytes}"
        );
        let elements = (heads as usize) * (keys as usize) * (tile as usize);
        let partial_elements =
            (heads as usize) * (tile as usize) * (value_dim as usize) * (parts as usize);
        let sample = super::cubin::module(stream.context(), "sample")?;
        let softmax = sample.load_function("softmax_rows_dual")?;
        let masked_softmax = sample.load_function("masked_softmax_rows_f32")?;
        Ok(Self {
            geometry,
            tile,
            key_chunk,
            partials: stream.alloc_zeros(partial_elements)?,
            sum_parts: super::cubin::module(stream.context(), "vision_ops")?
                .load_function("sum_parts_f32")?,
            scores: stream.alloc_zeros(elements)?,
            probabilities: stream.alloc_zeros(elements)?,
            softmax,
            masked_softmax,
            stream,
            length_query: Cell::new(0),
            length_valid: Cell::new(0),
            #[cfg(test)]
            strided_n: Cell::new(0),
            #[cfg(test)]
            masked_softmax_n: Cell::new(0),
            #[cfg(test)]
            softmax_n: Cell::new(0),
            #[cfg(test)]
            sum_n: Cell::new(0),
        })
    }
    pub(crate) fn set_length_device(&self, query_base: u64, valid_keys: u64) {
        self.length_query.set(query_base);
        self.length_valid.set(valid_keys);
    }
    #[cfg(test)]
    pub(crate) fn attention_launches(&self) -> [u64; 4] {
        [
            self.strided_n.get(),
            self.masked_softmax_n.get(),
            self.softmax_n.get(),
            self.sum_n.get(),
        ]
    }
    #[cfg(test)]
    pub(crate) fn set_attention_launches(&self, counts: [u64; 4]) {
        self.strided_n.set(counts[0]);
        self.masked_softmax_n.set(counts[1]);
        self.softmax_n.set(counts[2]);
        self.sum_n.set(counts[3]);
    }
    pub(crate) fn issued_launches(&self, queries: u32, keys: u32, mask: &F32Mask) -> Result<u64> {
        let [_, cap_queries, cap_keys, _, _] = self.geometry;
        ensure!(
            queries > 0 && queries <= cap_queries && keys > 0 && keys <= cap_keys,
            "F32 attention launch count shape"
        );
        if mask.valid_keys == 0 || mask.valid_keys > keys {
            anyhow::bail!("F32 attention launch count keys");
        }
        let parts = u64::from(keys.div_ceil(self.key_chunk));
        Ok(u64::from(queries.div_ceil(self.tile)) * (3 + parts))
    }
    pub(crate) fn run(
        &self,
        blas: &super::blas::Blas,
        q: super::contracts::Tensor<f32, 3>,
        k: super::contracts::Tensor<f32, 3>,
        v: super::contracts::Tensor<f32, 3>,
        output: &mut super::contracts::TensorMut<f32, 3>,
        mask: F32Mask,
    ) -> Result<()> {
        self.execute(
            |left, right, out, transpose, alpha| {
                blas.batched_f32(left, right, out, transpose, alpha)
            },
            q,
            k,
            v,
            output,
            mask,
        )
    }
    pub(crate) fn run_cublas(
        &self,
        blas: &cudarc::cublas::CudaBlas,
        q: super::contracts::Tensor<f32, 3>,
        k: super::contracts::Tensor<f32, 3>,
        v: super::contracts::Tensor<f32, 3>,
        output: &mut super::contracts::TensorMut<f32, 3>,
        mask: F32Mask,
    ) -> Result<()> {
        self.execute(
            |left, right, out, transpose, alpha| {
                super::blas::batched_f32_on(blas, left, right, out, transpose, alpha)
            },
            q,
            k,
            v,
            output,
            mask,
        )
    }
    fn execute(
        &self,
        mut gemm: impl FnMut(
            super::contracts::Tensor<f32, 3>,
            super::contracts::Tensor<f32, 3>,
            &mut super::contracts::TensorMut<f32, 3>,
            [bool; 2],
            f32,
        ) -> Result<()>,
        q: super::contracts::Tensor<f32, 3>,
        k: super::contracts::Tensor<f32, 3>,
        v: super::contracts::Tensor<f32, 3>,
        output: &mut super::contracts::TensorMut<f32, 3>,
        mask: F32Mask,
    ) -> Result<()> {
        use super::contracts::{Tensor, TensorMut, no_overlap};
        let [heads, cap_queries, cap_keys, dim, value_dim] = self.geometry;
        let F32Mask {
            causal,
            valid_keys,
            query_base,
            window,
        } = mask;
        let queries = q.shape[1];
        let keys = k.shape[1];
        if valid_keys == 0 || valid_keys > keys {
            ensure!(
                !(causal && valid_keys == 0),
                "F32 attention causal query has no finite key"
            );
            anyhow::bail!("F32 attention valid_keys {valid_keys} keys {keys}");
        }
        ensure!(
            queries > 0
                && queries <= cap_queries
                && keys > 0
                && keys <= cap_keys
                && q.shape == [heads, queries, dim]
                && k.shape == [heads, keys, dim]
                && v.shape == [heads, keys, value_dim]
                && output.0.shape == [heads, queries, value_dim],
            "F32 attention shape changed after setup"
        );
        no_overlap(&q, &output.0, "q", "output")?;
        no_overlap(&k, &output.0, "k", "output")?;
        no_overlap(&v, &output.0, "v", "output")?;
        ensure!(
            output.0.stride[2] == 1
                && output.0.stride[1] >= u64::from(value_dim)
                && (output.0.stride[0] >= u64::from(queries) * output.0.stride[1]
                    || (output.0.stride[0] == u64::from(value_dim)
                        && output.0.stride[1] >= u64::from(heads) * output.0.stride[0])),
            "F32 attention output row/head stride"
        );
        let slice = |t: Tensor<f32, 3>, start: u32, rows: u32| -> Result<Tensor<f32, 3>> {
            t.validate()?;
            let offset = u64::from(start)
                .checked_mul(t.stride[1])
                .and_then(|n| n.checked_mul(4))
                .context("F32 attention tile offset overflow")?;
            unsafe {
                Tensor::new(
                    t.ptr
                        .checked_add(offset)
                        .context("F32 attention tile pointer overflow")?,
                    [t.shape[0], rows, t.shape[2]],
                    t.stride,
                    t.span_bytes
                        .checked_sub(offset)
                        .context("F32 attention tile exceeds span")?,
                )
            }
        };
        let query_dev = self.length_query.get();
        let valid_dev = self.length_valid.get();
        for start in (0..queries).step_by(self.tile as usize) {
            let rows = self.tile.min(queries - start);
            let stride = [u64::from(rows) * u64::from(keys), u64::from(keys), 1];
            let shape = [heads, rows, keys];
            let scores = unsafe {
                Tensor::new(
                    self.scores.device_ptr(&self.stream).0,
                    shape,
                    stride,
                    self.scores.len() as u64 * 4,
                )?
            };
            let probabilities: Tensor<f32, 3> = unsafe {
                Tensor::new(
                    self.probabilities.device_ptr(&self.stream).0,
                    shape,
                    stride,
                    self.probabilities.len() as u64 * 4,
                )?
            };
            #[cfg(test)]
            self.strided_n.set(self.strided_n.get() + 1);
            gemm(
                slice(q, start, rows)?,
                k,
                &mut TensorMut(scores),
                [false, true],
                (dim as f32).sqrt().recip(),
            )?;
            let softmax_rows = heads
                .checked_mul(rows)
                .context("F32 attention softmax rows overflow")?;
            let launch = super::ops::grid(softmax_rows as usize, 256);
            if causal || valid_keys != keys || window != 0 {
                let query_index = query_base
                    .checked_add(start)
                    .context("F32 attention query_base overflow")?;
                unsafe {
                    self.stream
                        .launch_builder(&self.masked_softmax)
                        .arg(&scores.ptr)
                        .arg(&probabilities.ptr)
                        .arg(&rows)
                        .arg(&keys)
                        .arg(&query_index)
                        .arg(&valid_keys)
                        .arg(&u32::from(causal))
                        .arg(&window)
                        .arg(&query_dev)
                        .arg(&valid_dev)
                        .launch(launch)?;
                }
                #[cfg(test)]
                self.masked_softmax_n.set(self.masked_softmax_n.get() + 1);
            } else {
                unsafe {
                    self.stream
                        .launch_builder(&self.softmax)
                        .arg(&scores.ptr)
                        .arg(&probabilities.ptr)
                        .arg(&0u64)
                        .arg(&i32::try_from(softmax_rows)?)
                        .arg(&i64::from(keys))
                        .launch(launch)?;
                }
                #[cfg(test)]
                self.softmax_n.set(self.softmax_n.get() + 1);
            }
            let part_elements = u64::from(heads) * u64::from(rows) * u64::from(value_dim);
            for (part, first) in (0..keys).step_by(self.key_chunk as usize).enumerate() {
                let columns = self.key_chunk.min(keys - first);
                let left = unsafe {
                    Tensor::new(
                        probabilities.ptr + u64::from(first) * 4,
                        [heads, rows, columns],
                        probabilities.stride,
                        probabilities.span_bytes - u64::from(first) * 4,
                    )?
                };
                let offset = part as u64 * part_elements * 4;
                let partial = unsafe {
                    Tensor::new(
                        self.partials.device_ptr(&self.stream).0 + offset,
                        [heads, rows, value_dim],
                        [
                            u64::from(rows) * u64::from(value_dim),
                            u64::from(value_dim),
                            1,
                        ],
                        self.partials.len() as u64 * 4 - offset,
                    )?
                };
                #[cfg(test)]
                self.strided_n.set(self.strided_n.get() + 1);
                gemm(
                    left,
                    slice(v, first, columns)?,
                    &mut TensorMut(partial),
                    [false, false],
                    1.0,
                )?;
            }
            let destination = slice(output.0, start, rows)?;
            unsafe {
                self.stream
                    .launch_builder(&self.sum_parts)
                    .arg(&self.partials)
                    .arg(&destination.ptr)
                    .arg(&keys.div_ceil(self.key_chunk))
                    .arg(&heads)
                    .arg(&rows)
                    .arg(&value_dim)
                    .arg(&destination.stride[0])
                    .arg(&destination.stride[1])
                    .launch(super::ops::grid(
                        part_elements.div_ceil(256).min(65535) as usize,
                        256,
                    ))?;
            }
            #[cfg(test)]
            self.sum_n.set(self.sum_n.get() + 1);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "flash_tests.rs"]
mod tests;
