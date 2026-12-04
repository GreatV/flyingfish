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
use std::ffi::{CStr, c_char, c_void};
use std::sync::Arc;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn ff_fa2_error() -> *const c_char;
    fn ff_fa2_run(
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        out: *mut c_void,
        lse: *mut c_void,
        rows: i32,
        start: i32,
        q_heads: i32,
        kv_heads: i32,
        capacity: i32,
        head_dim: i32,
        q_row_stride: i64,
        causal: i32,
        stream: *mut c_void,
    ) -> i32;
    fn ff_fa2_run_window(
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        out: *mut c_void,
        lse: *mut c_void,
        rows: i32,
        start: i32,
        q_heads: i32,
        kv_heads: i32,
        capacity: i32,
        head_dim: i32,
        q_row_stride: i64,
        causal: i32,
        window_left: i32,
        stream: *mut c_void,
    ) -> i32;
}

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
            "invalid prefill attention geometry"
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
                (base_tile, base_shared, 128u32, Vec::new())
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
        if !self.native.is_empty() {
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
                .context("native prefill mask is not bound")?;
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
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            if self.score.is_some_and(|score| {
                score.window_right.is_some() && score.window_right != score.window_left
            }) {
                anyhow::bail!("asymmetric attention window has no native binding");
            }
            let status = if let Some(window_left) = shape.window_left {
                unsafe {
                    ff_fa2_run_window(
                        q as _,
                        k as _,
                        v as _,
                        out as _,
                        lse as _,
                        shape.rows as i32,
                        shape.start as i32,
                        shape.q_heads as i32,
                        shape.kv_heads as i32,
                        shape.capacity as i32,
                        shape.head_dim as i32,
                        q_row_stride as i64,
                        i32::from(shape.causal),
                        window_left as i32,
                        self.stream.cu_stream() as _,
                    )
                }
            } else {
                unsafe {
                    ff_fa2_run(
                        q as _,
                        k as _,
                        v as _,
                        out as _,
                        lse as _,
                        shape.rows as i32,
                        shape.start as i32,
                        shape.q_heads as i32,
                        shape.kv_heads as i32,
                        shape.capacity as i32,
                        shape.head_dim as i32,
                        q_row_stride as i64,
                        i32::from(shape.causal),
                        self.stream.cu_stream() as _,
                    )
                }
            };
            if status != 0 {
                let error = unsafe { CStr::from_ptr(ff_fa2_error()) }.to_string_lossy();
                anyhow::bail!("FA2 launch failed: {error}");
            }
            Ok(())
        }
        #[cfg(feature = "rocm")]
        anyhow::bail!("HIP native prefill binding is missing")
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
mod tests {
    use super::*;

    #[test]
    fn disjoint_windows_enforce_capacity_and_ragged_bounds() -> Result<()> {
        let tile = u32::try_from(Flash::tile(64)?)?;
        assert_eq!(
            Flash::window_geometry(&[0, 17, 48], 48, 12, 48 * 12, 64)?,
            (48, 2, 1)
        );
        assert_eq!(
            Flash::window_geometry(&[0, 64, 129, 1926], 1797, 32, 1926 * 32, tile)?,
            (1926, 3, 1797u32.div_ceil(tile))
        );
        assert_eq!(
            Flash::window_geometry(&[0, 65], 65, 32, 65 * 32, 16)?,
            (65, 1, 5)
        );
        for offsets in [&[][..], &[0], &[1, 17], &[0, 0], &[0, 65, 64], &[0, 1798]] {
            assert!(Flash::window_geometry(offsets, 1797, 32, 65536, tile).is_err());
        }
        assert!(Flash::window_geometry(&[0, 64, 129], 1797, 32, 128 * 32, tile).is_err());
        assert!(Flash::window_geometry(&[0, u32::MAX], u32::MAX, 32, usize::MAX, tile).is_err());
        assert!(Flash::window_geometry(&[0, 1], 1, usize::MAX, 1, tile).is_err());
        assert!(Flash::window_geometry(&[0, 49], 48, 1, 49, tile).is_err());
        assert!(Flash::window_geometry(&[0, 1], 48, 1, 1, 0).is_err());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sm90_tma_tensor_map_layout_and_alignment() -> Result<()> {
        assert_eq!(std::mem::size_of::<TensorMapArg>(), 128);
        assert!(std::mem::align_of::<TensorMapArg>() >= 64);
        assert_eq!(
            sm90_tma_geometry(0x1000, [128, 30, 4437], [128, 3840], [64, 1, 64])?,
            ([128, 30, 4437], [256, 7680], [64, 1, 64])
        );
        assert_eq!(
            sm90_tma_geometry(0x2000, [64, 1797, 32], [64, 1797 * 64], [64, 128, 1])?,
            ([64, 1797, 32], [128, 1797 * 128], [64, 128, 1])
        );
        assert!(sm90_tma_geometry(0, [128, 30, 64], [128, 3840], [64, 1, 64]).is_err());
        assert!(sm90_tma_geometry(0x1008, [128, 30, 64], [128, 3840], [64, 1, 64]).is_err());
        assert!(sm90_tma_geometry(0x1000, [128, 30, 64], [128, 3844], [64, 1, 64]).is_err());
        assert!(sm90_tma_geometry(0x1000, [128, 30, 64], [128, 3840], [32, 1, 64]).is_err());
        if super::super::cubin::arches().contains(&90) {
            let bytes = super::super::cubin::bytes("attention_sm90", 90)
                .context("attention_sm90 sm_90 cubin missing")?;
            assert_eq!(&bytes[..4], b"\x7fELF");
        }
        if super::super::cubin::arches().contains(&89) {
            assert!(super::super::cubin::bytes("attention_sm90", 89).is_none());
        }
        Ok(())
    }

    struct Sm90TileQuery {
        mode: u8,
        bq: usize,
        bk: usize,
        qstart: usize,
        start_pos: usize,
        keys: usize,
        extent: usize,
        right_win: usize,
    }

    fn sm90_tile_bounds(q: &Sm90TileQuery) -> (usize, usize) {
        let diagonal = q.start_pos + q.qstart;
        let first_key = if matches!(q.mode, 3 | 6) {
            diagonal.saturating_sub(q.extent)
        } else {
            0
        };
        let first_kt = first_key / q.bk;
        let stop_cta = match q.mode {
            0 | 3 => q.keys.min(diagonal + q.bq),
            2 => q.keys.min(q.extent.max(diagonal + q.bq)),
            6 => q.keys.min(diagonal + q.bq + q.right_win),
            _ => q.keys,
        };
        (first_kt, stop_cta.div_ceil(q.bk))
    }

    fn sm90_key_visible(mode: u8, q_abs: usize, key: usize, extent: usize, right: usize) -> bool {
        match mode {
            0 => key <= q_abs,
            1 => true,
            2 => key < extent.max(q_abs + 1),
            3 => key <= q_abs && q_abs - key <= extent,
            6 => key + extent >= q_abs && key <= q_abs + right,
            _ => false,
        }
    }

    #[test]
    fn sm90_tile_bounds_cover_causal_prefix_and_window() {
        let cases = [
            (0u8, 128, 128, 0, 0, 1024, 0, 0, (0, 1)),
            (0, 128, 128, 128, 67, 260, 0, 0, (0, 3)),
            (1, 128, 128, 0, 67, 260, 0, 0, (0, 3)),
            (2, 128, 128, 0, 0, 1024, 200, 0, (0, 2)),
            (2, 128, 128, 0, 67, 260, 96, 0, (0, 2)),
            (3, 128, 128, 256, 100, 1024, 73, 0, (2, 4)),
            (3, 128, 128, 0, 263, 456, 73, 0, (1, 4)),
            (3, 128, 128, 128, 67, 260, 73, 0, (0, 3)),
        ];
        for (mode, bq, bk, qstart, start_pos, keys, extent, right_win, expected) in cases {
            let query = Sm90TileQuery {
                mode,
                bq,
                bk,
                qstart,
                start_pos,
                keys,
                extent,
                right_win,
            };
            let bounds = sm90_tile_bounds(&query);
            assert_eq!(bounds, expected, "mode={mode} qstart={qstart}");
            let (first_kt, last_kt) = bounds;
            for r in qstart..qstart + bq {
                let q_abs = start_pos + r;
                for k in 0..keys {
                    let vis = sm90_key_visible(mode, q_abs, k, extent, right_win);
                    let kt = k / bk;
                    if vis {
                        assert!(
                            (first_kt..last_kt).contains(&kt),
                            "missed visible key={k} kt={kt} mode={mode}"
                        );
                    }
                    if kt < first_kt || kt >= last_kt {
                        assert!(!vis, "pruned tile kt={kt} had visible key={k} mode={mode}");
                    }
                }
            }
        }
        // Discriminating control: shrinking last_kt by 1 drops a visible key.
        let causal = Sm90TileQuery {
            mode: 0,
            bq: 128,
            bk: 128,
            qstart: 0,
            start_pos: 67,
            keys: 260,
            extent: 0,
            right_win: 0,
        };
        let (first_kt, last_kt) = sm90_tile_bounds(&causal);
        assert_eq!((first_kt, last_kt), (0, 2));
        let dropped_key = (last_kt - 1) * causal.bk;
        assert!(sm90_key_visible(0, 67 + 127, dropped_key, 0, 0));
    }

    #[cfg(feature = "cuda")]
    fn sm90_cuobjdump_bin() -> std::path::PathBuf {
        if let Some(home) = std::env::var_os("CUDA_HOME") {
            let candidate = std::path::Path::new(&home).join("bin/cuobjdump");
            if candidate.is_file() {
                return candidate;
            }
        }
        std::path::PathBuf::from("cuobjdump")
    }

    #[cfg(feature = "cuda")]
    fn sm90_function_sass<'a>(dump: &'a str, name: &str) -> Option<&'a str> {
        let marker = format!("Function : {name}\n");
        let start = dump.find(&marker)? + marker.len();
        let rest = &dump[start..];
        let end = rest.find("Function :").unwrap_or(rest.len());
        Some(&rest[..end])
    }

    #[cfg(feature = "cuda")]
    fn sm90_function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32)> {
        let marker = format!("Function {function}:");
        let rest = dump
            .find(&marker)
            .map(|start| &dump[start + marker.len()..])
            .with_context(|| format!("{function} resources missing"))?;
        let end = rest.find("Function ").unwrap_or(rest.len());
        let block = &rest[..end];
        let field = |name: &str| -> Result<u32> {
            block
                .split_whitespace()
                .find_map(|word| word.strip_prefix(name)?.parse().ok())
                .with_context(|| format!("{function} missing {name}"))
        };
        Ok((field("REG:")?, field("STACK:")?, field("LOCAL:")?))
    }

    #[cfg(feature = "cuda")]
    fn sm90_assert_cubin_kernels(tag: &str, specs: &[(&str, usize, usize)]) -> Result<()> {
        if super::super::cubin::arches().contains(&89) {
            ensure!(
                super::super::cubin::bytes("attention_sm90", 89).is_none(),
                "attention_sm90 unexpectedly present for sm_89"
            );
        }
        if !super::super::cubin::arches().contains(&90) {
            return Ok(());
        }
        let bytes = super::super::cubin::bytes("attention_sm90", 90)
            .context("attention_sm90 sm_90 cubin missing")?;
        let path =
            std::env::temp_dir().join(format!("attention-sm90-{tag}-{}.cubin", std::process::id()));
        std::fs::write(&path, bytes).context("write sm90 cubin")?;
        let sass_out = std::process::Command::new(sm90_cuobjdump_bin())
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let res_out = std::process::Command::new(sm90_cuobjdump_bin())
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let _ = std::fs::remove_file(&path);
        ensure!(
            sass_out.status.success(),
            "cuobjdump -sass failed: {}",
            String::from_utf8_lossy(&sass_out.stderr)
        );
        ensure!(
            res_out.status.success(),
            "cuobjdump -res-usage failed: {}",
            String::from_utf8_lossy(&res_out.stderr)
        );
        let sass_text = String::from_utf8_lossy(&sass_out.stdout);
        let res_text = String::from_utf8_lossy(&res_out.stdout);
        for &(symbol, want_gmma, min_utmaldg) in specs {
            let body = sm90_function_sass(&sass_text, symbol)
                .with_context(|| format!("{symbol} missing from sm_90 SASS"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let gmma = ops
                .iter()
                .filter(|o| o.starts_with("HGMMA.") || o.starts_with("GMMA."))
                .count();
            let utmaldg = ops.iter().filter(|o| o.starts_with("UTMALDG.")).count();
            let setmaxreg = ops
                .iter()
                .filter(|o| o.starts_with("USETMAXREG.") || o.starts_with("SETMAXNREG."))
                .count();
            let wga = ops.iter().filter(|&&o| o == "WARPGROUP.ARRIVE").count();
            let wgd = ops
                .iter()
                .filter(|o| o.starts_with("WARPGROUP.DEPBAR.LE"))
                .count();
            let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
            let spills = ops
                .iter()
                .filter(|&&o| {
                    o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
                })
                .count();
            let (reg, stack, local) = sm90_function_resources(&res_text, symbol)?;
            println!(
                "SM90_SASS {symbol} GMMA={gmma} UTMALDG={utmaldg} USETMAXREG={setmaxreg} WGA={wga} WGD={wgd} LDSM={ldsm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                gmma == want_gmma
                    && utmaldg >= min_utmaldg
                    && setmaxreg == 2
                    && wga >= 2
                    && wgd >= 2
                    && ldsm == 0
                    && reg <= 232
                    && stack == 0
                    && local == 0
                    && spills == 0,
                "sm_90 {symbol} failed SASS/resource gate: GMMA={gmma}/{want_gmma} UTMALDG={utmaldg} USETMAXREG={setmaxreg} WGA={wga} WGD={wgd} LDSM={ldsm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_decode_phase1_cubin_is_spill_free_and_preserves_occupancy() -> Result<()> {
        let cuobjdump = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
        let parse_field = |line: &str, key: &str| -> Option<usize> {
            let start = line.find(key)? + key.len();
            let digits: String = line[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse().ok()
        };
        let specs: [(&str, usize, usize); 19] = [
            ("flash_decode_phase1_q1", 64, 56),
            ("flash_decode_phase1_q2", 72, 64),
            ("flash_decode_phase1_q4", 128, 128),
            ("flash_decode_phase1_q8", 255, 255),
            ("flash_decode_window_phase1_q1", 64, 56),
            ("flash_decode_window_phase1_q2", 72, 64),
            ("flash_decode_window_phase1_q4", 128, 128),
            ("flash_decode_window_phase1_q8", 255, 255),
            ("flash_decode_ring_d256_q1", 64, 56),
            ("flash_decode_ring_d256_q2", 64, 64),
            ("flash_decode_ring_d256_q4", 128, 128),
            ("flash_decode_ring_d256_q8", 255, 255),
            ("flash_decode_d512_q1", 72, 72),
            ("flash_decode_d512_q2", 96, 96),
            ("flash_decode_d512_q4", 168, 168),
            ("flash_decode_mq_phase1_q1", 64, 56),
            ("flash_decode_mq_phase1_q2", 72, 64),
            ("flash_decode_mq_phase1_q4", 128, 128),
            ("flash_decode_mq_phase1_q8", 255, 255),
        ];
        let mut checked = 0usize;
        for &sm in super::super::cubin::arches() {
            let bytes = super::super::cubin::bytes("attention", sm)
                .with_context(|| format!("missing attention cubin for sm_{sm}"))?;
            checked += 1;
            let path = std::env::temp_dir().join(format!(
                "attention-fd-p1-sm{sm}-{}.cubin",
                std::process::id()
            ));
            std::fs::write(&path, bytes).with_context(|| format!("write attention sm_{sm}"))?;
            let sass_out = std::process::Command::new(&cuobjdump)
                .arg("-sass")
                .arg(&path)
                .output()
                .context("cuobjdump -sass")?;
            let res_out = std::process::Command::new(&cuobjdump)
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump -res-usage")?;
            let _ = std::fs::remove_file(&path);
            ensure!(
                sass_out.status.success(),
                "cuobjdump -sass sm_{sm} failed: {}",
                String::from_utf8_lossy(&sass_out.stderr)
            );
            ensure!(
                res_out.status.success(),
                "cuobjdump -res-usage sm_{sm} failed: {}",
                String::from_utf8_lossy(&res_out.stderr)
            );
            let sass = String::from_utf8_lossy(&sass_out.stdout);
            let res = String::from_utf8_lossy(&res_out.stdout);
            for (symbol, max_reg, max_reg_89) in specs {
                let marker = format!("Function : {symbol}\n");
                let pos = sass
                    .find(&marker)
                    .with_context(|| format!("sm_{sm} missing {symbol}"))?;
                let rest = &sass[pos + marker.len()..];
                let end = rest.find("Function :").unwrap_or(rest.len());
                let body = &rest[..end];
                let res_marker = format!("Function {symbol}:");
                let res_line = res
                    .lines()
                    .skip_while(|line| !line.contains(&res_marker))
                    .nth(1)
                    .with_context(|| format!("sm_{sm} missing res-usage for {symbol}"))?;
                let reg = parse_field(res_line, "REG:")
                    .with_context(|| format!("sm_{sm} {symbol} REG missing"))?;
                let stack = parse_field(res_line, "STACK:")
                    .with_context(|| format!("sm_{sm} {symbol} STACK missing"))?;
                let local = parse_field(res_line, "LOCAL:")
                    .with_context(|| format!("sm_{sm} {symbol} LOCAL missing"))?;
                let ops: Vec<&str> = body
                    .split_whitespace()
                    .map(|w| w.trim_end_matches(';'))
                    .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                    .collect();
                let ex2 = ops.iter().filter(|op| op.starts_with("MUFU.EX2")).count();
                // Exclude stackless intra-function CALL.REL.NOINC warp-shuffle thunks emitted by ptxas.
                let calls = ops
                    .iter()
                    .filter(|op| op.starts_with("CALL") && !op.starts_with("CALL.REL.NOINC"))
                    .count();
                let spills = ops
                    .iter()
                    .filter(|op| {
                        **op == "STL"
                            || op.starts_with("STL.")
                            || **op == "LDL"
                            || op.starts_with("LDL.")
                    })
                    .count();
                let reg_limit = if sm == 89 {
                    max_reg_89
                } else if sm >= 80 {
                    max_reg
                } else {
                    255
                };
                println!(
                    "FD_P1_SASS sm={sm} {symbol} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills} EX2={ex2} CALL={calls}"
                );
                ensure!(
                    stack == 0
                        && local == 0
                        && spills == 0
                        && calls == 0
                        && ex2 >= 2
                        && reg <= reg_limit,
                    "sm_{sm} {symbol} REG={reg} (max {reg_limit}) STACK={stack} LOCAL={local} SPILLS={spills} EX2={ex2} CALL={calls}"
                );
            }
        }
        ensure!(
            checked > 0,
            "no compiled CUDA archs checked for attention cubin"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sm90_d128_residual_cubin_is_wgmma_tma_and_spill_free() -> Result<()> {
        sm90_assert_cubin_kernels(
            "d128-residual",
            &[
                (SM90_D128_SINGLE_PV, 24, 20),
                (SM90_D128_CAUSAL, 40, 20),
                (SM90_D128_BIDIR, 40, 20),
                (SM90_D128_PREFIX, 40, 20),
                (SM90_D128_WINDOW, 40, 20),
                (SM90_D64_WINDOWS_SINGLE_PV, 12, 12),
            ],
        )
    }

    #[cfg(feature = "cuda")]
    fn sm90_f64_reference(
        case: &Case,
        q_host: &[bf16],
        k_host: &[bf16],
        v_host: &[bf16],
    ) -> (Vec<f64>, Vec<f64>) {
        let inv_scale = f64::from(case.scale.unwrap_or_else(|| {
            if case.d == 256 {
                0.0625
            } else {
                std::f32::consts::FRAC_1_SQRT_2 / 8.0
            }
        }));
        let mut ref_out = Vec::with_capacity(case.rows * case.hq * case.d);
        let mut ref_lse = Vec::with_capacity(case.rows * case.hq);
        for row in 0..case.rows {
            for h in 0..case.hq {
                let kvh = h * case.hkv / case.hq;
                let valid_keys: Vec<usize> =
                    (0..case.keys).filter(|&k| visible(case, row, k)).collect();
                let mut scores = Vec::with_capacity(valid_keys.len());
                for &k_idx in &valid_keys {
                    let mut dot = 0.0f64;
                    for dim in 0..case.d {
                        let qv = q_host[row * case.pitch + h * case.d + dim].to_f64();
                        let kv = k_host[(kvh * case.capacity + k_idx) * case.d + dim].to_f64();
                        dot += qv * kv;
                    }
                    scores.push(dot * inv_scale);
                }
                let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max_score).exp()).collect();
                let sum: f64 = weights.iter().sum();
                ref_lse.push(max_score + sum.ln());
                for dim in 0..case.d {
                    let acc: f64 = weights
                        .iter()
                        .zip(&valid_keys)
                        .map(|(w, &k_idx)| {
                            (w / sum)
                                * v_host[(kvh * case.capacity + k_idx) * case.d + dim].to_f64()
                        })
                        .sum();
                    ref_out.push(acc);
                }
            }
        }
        (ref_out, ref_lse)
    }

    #[cfg(feature = "cuda")]
    fn sm90_verify_case_gpu(
        stream: &Arc<CudaStream>,
        case: &Case,
        bound: &serde_json::Value,
    ) -> Result<(Vec<f64>, Vec<bf16>, f64)> {
        let mut buffers = case.buffers(stream)?;
        let mut op = case.binding(stream)?;
        ensure!(
            op.sm90_prefill.is_some(),
            "RUNNER_FAIL sm90 path not bound for {}",
            case.name
        );
        case.run(&mut op, &mut buffers)?;
        let eager = stream.clone_dtoh(&buffers.out)?;
        let eager_lse = stream.clone_dtoh(&op.lse)?;
        ensure!(
            eager[..case.rows * case.hq * case.d]
                .iter()
                .all(|x| x.is_finite())
                && eager_lse.iter().all(|x| x.is_finite()),
            "RUNNER_FAIL non-finite sm90 output for {}",
            case.name
        );
        ensure!(
            eager[case.rows * case.hq * case.d..]
                .iter()
                .all(|x| x.to_bits() == 0x7fc1),
            "DEFECT output guard overwritten for {}",
            case.name
        );
        stream.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        case.run(&mut op, &mut buffers)?;
        let graph = stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("sm90 graph missing")?;
        graph.launch()?;
        let captured = stream.clone_dtoh(&buffers.out)?;
        ensure!(
            eager
                .iter()
                .zip(&captured)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT sm90 graph/eager mismatch for {}",
            case.name
        );
        let q_host = stream.clone_dtoh(&buffers.q)?;
        let k_host = stream.clone_dtoh(&buffers.k)?;
        let v_host = stream.clone_dtoh(&buffers.v)?;
        let (ref_out, ref_lse) = sm90_f64_reference(case, &q_host, &k_host, &v_host);
        let actual: Vec<f64> = eager[..case.rows * case.hq * case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let actual_lse: Vec<f64> = (0..case.rows)
            .flat_map(|r| {
                let vals = &eager_lse;
                (0..case.hq).map(move |h| f64::from(vals[h * case.rows + r]))
            })
            .collect();
        let normalized = case.scale.is_none();
        let (out_max, out_rms) = errors(&actual, &ref_out, normalized)?;
        let (lse_max, _) = errors(&actual_lse, &ref_lse, normalized)?;
        let max_lim = bound["output_max"].as_f64().context("output_max")?;
        let rms_lim = bound["output_rms"].as_f64().context("output_rms")?;
        let lse_lim = bound["lse_max"].as_f64().context("lse_max")?;
        let bad = out_max > max_lim || out_rms > rms_lim || lse_max > lse_lim;
        println!(
            "SM90_FLASH name={} mode={} rows={} start={} keys={} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e} status={}",
            case.name,
            case.mode,
            case.rows,
            case.start,
            case.keys,
            if bad { "DEFECT" } else { "PASS" }
        );
        ensure!(
            !bad,
            "DEFECT sm90 {} exceeded frozen limits: out_max={out_max:e}/{max_lim:e} out_rms={out_rms:e}/{rms_lim:e} lse_max={lse_max:e}/{lse_lim:e}",
            case.name
        );
        Ok((ref_out, eager, max_lim))
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU lease; H100 sm_90a D128 causal/bidir/prefix/window equivalence"]
    fn sm90_d128_causal_window_prefix_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        let sm = super::super::cubin::capability(&ctx)?;
        ensure!(
            sm == 90,
            "RUNNER_FAIL sm90 D128 gate requires sm_90 (got sm_{sm})"
        );
        let optin = super::super::optin_shared_bytes(&ctx)?;
        ensure!(
            DeviceArchitecture::Cuda(sm).sm90_wgmma_d128_eligible(optin),
            "RUNNER_FAIL sm90 opt-in SMEM {optin} below D128 requirement"
        );
        // SAFETY: all allocations, copies and launches use this one stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let limits: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/attention_reference.json"
        ))?;
        let cases = [
            ("sm90-d128-causal-193", 8, 2, "causal", 193, 67, 260, 0),
            (
                "sm90-d128-bidir-193",
                8,
                2,
                "bidirectional",
                193,
                67,
                260,
                0,
            ),
            ("sm90-d128-prefix-193", 8, 2, "prefix", 193, 67, 260, 96),
            ("sm90-d128-window-193", 32, 4, "window", 193, 67, 260, 73),
            ("sm90-d128-window-prune", 32, 4, "window", 193, 263, 456, 73),
            ("sm90-d128-causal-17", 8, 2, "causal", 17, 67, 84, 0),
            ("sm90-d128-bidir-17", 8, 2, "bidirectional", 17, 67, 84, 0),
            ("sm90-d128-prefix-17", 8, 2, "prefix", 17, 67, 109, 96),
            ("sm90-d128-window-17", 32, 4, "window", 17, 67, 84, 73),
        ];
        for (name, hq, hkv, mode, rows, start, keys, extent) in cases {
            let case = Case {
                name: name.into(),
                d: 128,
                hq,
                hkv,
                mode: mode.into(),
                seed: 47,
                rows,
                start,
                keys,
                extent,
                capacity: keys + 19,
                pitch: hq * 128 + 64,
                scale: None,
            };
            let family = format!("128-{mode}");
            sm90_verify_case_gpu(&stream, &case, &limits["limits"][family])?;
        }
        // Negative control 1: 1-row Q shift must exceed frozen tolerance.
        let ctrl_case = Case {
            name: "sm90-d128-ctrl-qshift".into(),
            d: 128,
            hq: 8,
            hkv: 2,
            mode: "causal".into(),
            seed: 47,
            rows: 193,
            start: 67,
            keys: 260,
            extent: 0,
            capacity: 279,
            pitch: 8 * 128 + 64,
            scale: None,
        };
        let (ref_out, causal_out, max_lim) =
            sm90_verify_case_gpu(&stream, &ctrl_case, &limits["limits"]["128-causal"])?;
        let mut buffers = ctrl_case.buffers(&stream)?;
        let q_host = stream.clone_dtoh(&buffers.q)?;
        let mut shifted_q = q_host.clone();
        for r in 0..ctrl_case.rows {
            let src = (r + 1) % ctrl_case.rows;
            shifted_q[r * ctrl_case.pitch..(r + 1) * ctrl_case.pitch]
                .copy_from_slice(&q_host[src * ctrl_case.pitch..(src + 1) * ctrl_case.pitch]);
        }
        stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
        let mut op = ctrl_case.binding(&stream)?;
        ctrl_case.run(&mut op, &mut buffers)?;
        let shifted_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?
            [..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (qshift_err, _) = errors(&shifted_actual, &ref_out, true)?;
        ensure!(
            qshift_err > max_lim,
            "RUNNER_FAIL sm90 D128 1-row Q shift control escaped: err={qshift_err:e}"
        );
        // Negative control 2: causal vs bidirectional mask violation on identical inputs.
        let mut bidir_case = ctrl_case.clone();
        bidir_case.mode = "bidirectional".into();
        let (_, bidir_out, _) =
            sm90_verify_case_gpu(&stream, &bidir_case, &limits["limits"]["128-bidirectional"])?;
        let causal_f64: Vec<f64> = causal_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let bidir_f64: Vec<f64> = bidir_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (mask_diff, _) = errors(&causal_f64, &bidir_f64, true)?;
        ensure!(
            mask_diff > max_lim,
            "RUNNER_FAIL sm90 D128 causal-vs-bidir control escaped: diff={mask_diff:e}"
        );
        println!(
            "PASS SM90_D128_PREFILL cases={} qshift_err={qshift_err:e} mask_diff={mask_diff:e} controls=2",
            cases.len()
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sm90_d256_tma_geometry_and_symmetric_tile_bounds() -> Result<()> {
        assert_eq!(
            sm90_tma_geometry(0x4000, [256, 24, 1536], [256, 24 * 256 + 128], [64, 1, 64])?,
            ([256, 24, 1536], [512, 12_544], [64, 1, 64])
        );
        assert_eq!(
            sm90_tma_geometry(0x8000, [256, 4096, 4], [256, 4096 * 256], [64, 64, 1])?,
            ([256, 4096, 4], [512, 2_097_152], [64, 64, 1])
        );
        assert!(sm90_tma_geometry(0x4008, [256, 24, 64], [256, 6144], [64, 1, 64]).is_err());
        assert!(sm90_tma_geometry(0x4000, [256, 24, 64], [256, 6148], [64, 1, 64]).is_err());
        assert!(sm90_tma_geometry(0x4000, [256, 24, 64], [256, 6144], [32, 1, 64]).is_err());
        assert!(sm90_tma_geometry(0x4000, [256, 0, 64], [256, 6144], [64, 1, 64]).is_err());
        assert!(
            sm90_tma_geometry(0x4000, [256, 4096, 4], [256, 4096 * 256], [64, 512, 1]).is_err()
        );
        let cases = [
            (0u8, 128, 64, 0, 0, 1024, 0, 0, (0, 2)),
            (0, 128, 64, 128, 67, 260, 0, 0, (0, 5)),
            (1, 128, 64, 0, 67, 260, 0, 0, (0, 5)),
            (3, 128, 64, 0, 263, 456, 73, 0, (2, 7)),
            (6, 128, 64, 128, 67, 512, 73, 73, (1, 7)),
            (6, 128, 64, 128, 67, 512, 73, 41, (1, 6)),
        ];
        for (mode, bq, bk, qstart, start_pos, keys, extent, right_win, expected) in cases {
            let query = Sm90TileQuery {
                mode,
                bq,
                bk,
                qstart,
                start_pos,
                keys,
                extent,
                right_win,
            };
            let bounds = sm90_tile_bounds(&query);
            assert_eq!(bounds, expected, "d256 mode={mode} qstart={qstart}");
            let (first_kt, last_kt) = bounds;
            for r in qstart..qstart + bq {
                let q_abs = start_pos + r;
                for k in 0..keys {
                    let vis = sm90_key_visible(mode, q_abs, k, extent, right_win);
                    let kt = k / bk;
                    if vis {
                        assert!(
                            (first_kt..last_kt).contains(&kt),
                            "d256 missed key={k} kt={kt} mode={mode}"
                        );
                    }
                    if kt < first_kt || kt >= last_kt {
                        assert!(!vis, "d256 pruned kt={kt} had visible key={k} mode={mode}");
                    }
                }
            }
        }
        // Discriminating control: tightening either side of symmetric bounds drops a visible key.
        let sym = Sm90TileQuery {
            mode: 6,
            bq: 128,
            bk: 64,
            qstart: 128,
            start_pos: 67,
            keys: 512,
            extent: 73,
            right_win: 41,
        };
        let (first_kt, last_kt) = sm90_tile_bounds(&sym);
        assert_eq!((first_kt, last_kt), (1, 6));
        assert!(sm90_key_visible(6, 67 + 128, first_kt * 64 + 63, 73, 41));
        assert!(sm90_key_visible(6, 67 + 255, (last_kt - 1) * 64, 73, 41));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sm90_d256_cubin_is_wgmma_tma_and_spill_free() -> Result<()> {
        sm90_assert_cubin_kernels(
            "d256-all-modes",
            &[
                (SM90_D256_CAUSAL, 32, 12),
                (SM90_D256_BIDIR, 32, 12),
                (SM90_D256_WINDOW, 32, 12),
                (SM90_D256_SYMMETRIC, 32, 12),
            ],
        )
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU lease; H100 sm_90a D256 causal/bidir/window/symmetric equivalence"]
    fn sm90_d256_all_modes_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        let sm = super::super::cubin::capability(&ctx)?;
        ensure!(
            sm == 90,
            "RUNNER_FAIL sm90 D256 gate requires sm_90 (got sm_{sm})"
        );
        let optin = super::super::optin_shared_bytes(&ctx)?;
        ensure!(
            DeviceArchitecture::Cuda(sm).sm90_wgmma_d256_eligible(optin),
            "RUNNER_FAIL sm90 opt-in SMEM {optin} below D256 requirement"
        );
        // SAFETY: all allocations, copies and launches use this one stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let limits: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/attention_reference.json"
        ))?;
        let cases = [
            (
                "sm90-d256-causal-193",
                "causal",
                193,
                67,
                260,
                0,
                None,
                "256-causal",
            ),
            (
                "sm90-d256-causal-scored-193",
                "causal",
                193,
                67,
                260,
                0,
                Some(1.0f32),
                "e256-unit",
            ),
            (
                "sm90-d256-bidir-193",
                "bidirectional",
                193,
                67,
                260,
                0,
                None,
                "256-bidirectional",
            ),
            (
                "sm90-d256-bidir-scored-193",
                "bidirectional",
                193,
                67,
                260,
                0,
                Some(1.0f32),
                "e256-unit",
            ),
            (
                "sm90-d256-window-193",
                "window",
                193,
                67,
                260,
                73,
                Some(1.0f32),
                "e256-unit",
            ),
            (
                "sm90-d256-window-prune",
                "window",
                193,
                263,
                456,
                73,
                Some(1.0f32),
                "e256-unit",
            ),
            (
                "sm90-d256-sym-193",
                "symmetric",
                193,
                67,
                260,
                73,
                Some(0.0625f32),
                "e256-legacy",
            ),
            (
                "sm90-d256-sym-unit-193",
                "symmetric",
                193,
                67,
                260,
                73,
                Some(1.0f32),
                "e256-unit",
            ),
            (
                "sm90-d256-causal-17",
                "causal",
                17,
                67,
                84,
                0,
                None,
                "256-causal",
            ),
            (
                "sm90-d256-bidir-17",
                "bidirectional",
                17,
                67,
                84,
                0,
                Some(1.0f32),
                "e256-unit",
            ),
            (
                "sm90-d256-window-17",
                "window",
                17,
                67,
                84,
                73,
                Some(1.0f32),
                "e256-unit",
            ),
            (
                "sm90-d256-sym-17",
                "symmetric",
                17,
                67,
                84,
                73,
                Some(1.0f32),
                "e256-unit",
            ),
        ];
        for (name, mode, rows, start, keys, extent, scale, family) in cases {
            let case = Case {
                name: name.into(),
                d: 256,
                hq: 16,
                hkv: 4,
                mode: mode.into(),
                seed: 47,
                rows,
                start,
                keys,
                extent,
                capacity: keys + 19,
                pitch: 16 * 256 + 64,
                scale,
            };
            sm90_verify_case_gpu(&stream, &case, &limits["limits"][family])?;
        }
        // Negative control 1: 1-row Q shift must exceed frozen tolerance.
        let ctrl_case = Case {
            name: "sm90-d256-ctrl-qshift".into(),
            d: 256,
            hq: 16,
            hkv: 4,
            mode: "causal".into(),
            seed: 47,
            rows: 193,
            start: 67,
            keys: 260,
            extent: 0,
            capacity: 279,
            pitch: 16 * 256 + 64,
            scale: None,
        };
        let (ref_out, causal_out, max_lim) =
            sm90_verify_case_gpu(&stream, &ctrl_case, &limits["limits"]["256-causal"])?;
        let mut buffers = ctrl_case.buffers(&stream)?;
        let q_host = stream.clone_dtoh(&buffers.q)?;
        let mut shifted_q = q_host.clone();
        for r in 0..ctrl_case.rows {
            let src = (r + 1) % ctrl_case.rows;
            shifted_q[r * ctrl_case.pitch..(r + 1) * ctrl_case.pitch]
                .copy_from_slice(&q_host[src * ctrl_case.pitch..(src + 1) * ctrl_case.pitch]);
        }
        stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
        let mut op = ctrl_case.binding(&stream)?;
        ctrl_case.run(&mut op, &mut buffers)?;
        let shifted_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?
            [..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (qshift_err, _) = errors(&shifted_actual, &ref_out, true)?;
        ensure!(
            qshift_err > max_lim,
            "RUNNER_FAIL sm90 D256 1-row Q shift control escaped: err={qshift_err:e}"
        );
        // Negative control 2: causal vs bidirectional mask violation on identical inputs.
        let mut bidir_case = ctrl_case.clone();
        bidir_case.mode = "bidirectional".into();
        let (_, bidir_out, _) =
            sm90_verify_case_gpu(&stream, &bidir_case, &limits["limits"]["256-bidirectional"])?;
        let causal_f64: Vec<f64> = causal_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let bidir_f64: Vec<f64> = bidir_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (mask_diff, _) = errors(&causal_f64, &bidir_f64, true)?;
        ensure!(
            mask_diff > max_lim,
            "RUNNER_FAIL sm90 D256 causal-vs-bidir control escaped: diff={mask_diff:e}"
        );
        println!(
            "PASS SM90_D256_PREFILL cases={} qshift_err={qshift_err:e} mask_diff={mask_diff:e} controls=2",
            cases.len()
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sm90_d512_tma_geometry_and_tile_bounds() -> Result<()> {
        assert_eq!(
            sm90_tma_geometry(0x4000, [512, 16, 193], [512, 16 * 512 + 64], [64, 1, 64])?,
            ([512, 16, 193], [1024, 16_512], [64, 1, 64])
        );
        assert_eq!(
            sm90_tma_geometry(0x8000, [512, 4096, 2], [512, 4096 * 512], [64, 64, 1])?,
            ([512, 4096, 2], [1024, 4_194_304], [64, 64, 1])
        );
        assert!(sm90_tma_geometry(0x4008, [512, 16, 64], [512, 8192], [64, 1, 64]).is_err());
        assert!(sm90_tma_geometry(0x4000, [512, 16, 64], [512, 8196], [64, 1, 64]).is_err());
        assert!(sm90_tma_geometry(0x4000, [512, 16, 64], [512, 8192], [32, 1, 64]).is_err());
        for (mode, qstart, start_pos, keys, expected) in [
            (0u8, 0usize, 0usize, 1024usize, (0usize, 1usize)),
            (0, 64, 67, 260, (0, 4)),
            (0, 128, 67, 260, (0, 5)),
            (1, 0, 0, 260, (0, 5)),
        ] {
            let query = Sm90TileQuery {
                mode,
                bq: 64,
                bk: 64,
                qstart,
                start_pos,
                keys,
                extent: 0,
                right_win: 0,
            };
            let (first_kt, last_kt) = sm90_tile_bounds(&query);
            assert_eq!((first_kt, last_kt), expected);
            for r in qstart..qstart + 64 {
                for k in 0..keys {
                    let vis = sm90_key_visible(mode, start_pos + r, k, 0, 0);
                    let kt = k / 64;
                    if vis {
                        assert!((first_kt..last_kt).contains(&kt));
                    }
                    if kt >= last_kt {
                        assert!(!vis);
                    }
                }
            }
        }
        // Discriminating control: shrinking causal last_kt by 1 drops a visible diagonal key.
        let causal = Sm90TileQuery {
            mode: 0,
            bq: 64,
            bk: 64,
            qstart: 64,
            start_pos: 67,
            keys: 260,
            extent: 0,
            right_win: 0,
        };
        let (_, last_kt) = sm90_tile_bounds(&causal);
        assert!(sm90_key_visible(0, 67 + 127, (last_kt - 1) * 64, 0, 0));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sm90_d512_cubin_is_wgmma_tma_and_spill_free() -> Result<()> {
        sm90_assert_cubin_kernels(
            "d512-splitd",
            &[(SM90_D512_CAUSAL, 32, 24), (SM90_D512_BIDIR, 32, 24)],
        )
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU lease; H100 sm_90a D512 causal/bidir/device-position equivalence"]
    fn sm90_d512_causal_bidir_and_device_position_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        let sm = super::super::cubin::capability(&ctx)?;
        ensure!(
            sm == 90,
            "RUNNER_FAIL sm90 D512 gate requires sm_90 (got sm_{sm})"
        );
        let optin = super::super::optin_shared_bytes(&ctx)?;
        ensure!(
            DeviceArchitecture::Cuda(sm).sm90_wgmma_d512_eligible(optin),
            "RUNNER_FAIL sm90 opt-in SMEM {optin} below D512 requirement"
        );
        // SAFETY: all allocations, copies and launches use this one stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let limits: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/attention_reference.json"
        ))?;
        let cases = [
            (
                "sm90-d512-causal-193",
                "causal",
                193,
                67,
                260,
                Some(1.0f32),
                "e512-unit",
            ),
            (
                "sm90-d512-causal-17",
                "causal",
                17,
                67,
                84,
                Some(1.0f32),
                "e512-unit",
            ),
            (
                "sm90-d512-bidir-193",
                "bidirectional",
                193,
                0,
                260,
                Some(1.0f32),
                "e512-unit",
            ),
            (
                "sm90-d512-bidir-17",
                "bidirectional",
                17,
                0,
                84,
                Some(1.0f32),
                "e512-unit",
            ),
        ];
        for (name, mode, rows, start, keys, scale, family) in cases {
            let case = Case {
                name: name.into(),
                d: 512,
                hq: 8,
                hkv: 2,
                mode: mode.into(),
                seed: 47,
                rows,
                start,
                keys,
                extent: 0,
                capacity: keys + 19,
                pitch: 8 * 512 + 64,
                scale,
            };
            sm90_verify_case_gpu(&stream, &case, &limits["limits"][family])?;
        }
        // Gemma 4 CUDA-graph bind_position dynamic-start equivalence + stale-position control.
        let pos_case = Case {
            name: "sm90-d512-pos-65".into(),
            d: 512,
            hq: 8,
            hkv: 2,
            mode: "causal".into(),
            seed: 47,
            rows: 65,
            start: 0,
            keys: 640,
            extent: 0,
            capacity: 640,
            pitch: 8 * 512 + 64,
            scale: Some(1.0),
        };
        let mut pos_buffers = pos_case.buffers(&stream)?;
        let q_pos = stream.clone_dtoh(&pos_buffers.q)?;
        let k_pos = stream.clone_dtoh(&pos_buffers.k)?;
        let v_pos = stream.clone_dtoh(&pos_buffers.v)?;
        let mut pos_op = pos_case.binding(&stream)?;
        ensure!(
            pos_op.sm90_prefill.is_some(),
            "RUNNER_FAIL D512 sm90 missing"
        );
        let mut position = stream.clone_htod(&[3i32])?;
        let limit = 512usize;
        pos_op.bind_position(&position, limit)?;
        pos_case.run(&mut pos_op, &mut pos_buffers)?;
        stream.synchronize()?;
        stream.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        pos_case.run(&mut pos_op, &mut pos_buffers)?;
        let pos_graph = stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("D512 position graph missing")?;
        let bound = &limits["limits"]["e512-unit"];
        let max_lim = bound["output_max"].as_f64().context("output_max")?;
        let rms_lim = bound["output_rms"].as_f64().context("output_rms")?;
        for start in [3usize, 109, 511, 512, 701] {
            stream.memcpy_htod(&[start as i32], &mut position)?;
            pos_graph.launch()?;
            let graph_out = stream.clone_dtoh(&pos_buffers.out)?;
            pos_case.run(&mut pos_op, &mut pos_buffers)?;
            let eager_out = stream.clone_dtoh(&pos_buffers.out)?;
            ensure!(
                graph_out
                    .iter()
                    .zip(&eager_out)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "DEFECT D512 bind_position graph/eager mismatch start={start}"
            );
            let mut dyn_case = pos_case.clone();
            dyn_case.start = start.min(limit);
            dyn_case.keys = dyn_case.start + pos_case.rows;
            let (ref_out, _) = sm90_f64_reference(&dyn_case, &q_pos, &k_pos, &v_pos);
            let actual: Vec<f64> = graph_out[..pos_case.rows * pos_case.hq * pos_case.d]
                .iter()
                .map(|v| v.to_f64())
                .collect();
            let (out_max, out_rms) = errors(&actual, &ref_out, false)?;
            ensure!(
                out_max <= max_lim && out_rms <= rms_lim,
                "DEFECT D512 bind_position start={start} out_max={out_max:e}/{max_lim:e} out_rms={out_rms:e}/{rms_lim:e}"
            );
        }
        // Negative control 1: 1-row Q shift must exceed frozen tolerance.
        let ctrl_case = Case {
            name: "sm90-d512-ctrl-qshift".into(),
            d: 512,
            hq: 8,
            hkv: 2,
            mode: "causal".into(),
            seed: 47,
            rows: 193,
            start: 67,
            keys: 260,
            extent: 0,
            capacity: 279,
            pitch: 8 * 512 + 64,
            scale: Some(1.0),
        };
        let (ref_out, causal_out, ctrl_lim) = sm90_verify_case_gpu(&stream, &ctrl_case, bound)?;
        let mut buffers = ctrl_case.buffers(&stream)?;
        let q_host = stream.clone_dtoh(&buffers.q)?;
        let mut shifted_q = q_host.clone();
        for r in 0..ctrl_case.rows {
            let src = (r + 1) % ctrl_case.rows;
            shifted_q[r * ctrl_case.pitch..(r + 1) * ctrl_case.pitch]
                .copy_from_slice(&q_host[src * ctrl_case.pitch..(src + 1) * ctrl_case.pitch]);
        }
        stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
        let mut op = ctrl_case.binding(&stream)?;
        ctrl_case.run(&mut op, &mut buffers)?;
        let shifted_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?
            [..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (qshift_err, _) = errors(&shifted_actual, &ref_out, false)?;
        ensure!(
            qshift_err > ctrl_lim,
            "RUNNER_FAIL sm90 D512 1-row Q shift control escaped: err={qshift_err:e}"
        );
        // Negative control 2: causal vs bidirectional mask violation on identical inputs.
        let mut bidir_case = ctrl_case.clone();
        bidir_case.mode = "bidirectional".into();
        let (_, bidir_out, _) = sm90_verify_case_gpu(&stream, &bidir_case, bound)?;
        let causal_f64: Vec<f64> = causal_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let bidir_f64: Vec<f64> = bidir_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (mask_diff, _) = errors(&causal_f64, &bidir_f64, false)?;
        ensure!(
            mask_diff > ctrl_lim,
            "RUNNER_FAIL sm90 D512 causal-vs-bidir control escaped: diff={mask_diff:e}"
        );
        println!(
            "PASS SM90_D512_PREFILL cases={} pos_starts=5 qshift_err={qshift_err:e} mask_diff={mask_diff:e} controls=2",
            cases.len()
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU lease; flash_decode phase1 overlap/exp2/merge equivalence"]
    fn flash_decode_phase1_overlap_exp2_merge_gpu() -> Result<()> {
        use super::super::contracts::{Scratch, TensorMut, view};
        use super::super::decode::{
            CausalDecodeD512, CausalDecodeD512Input, RingDecode, RingDecodeInput,
        };
        use crate::backend::gpu::DevicePtr;

        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        unsafe {
            ctx.disable_event_tracking();
        }
        let s = ctx.new_stream()?;
        let module = super::super::cubin::module(&ctx, "attention")?;
        let p2 = module.load_function("flash_decode_phase2")?;
        let mq_p2 = module.load_function("flash_decode_mq_phase2")?;
        let fp16 = super::super::cubin::capability(&ctx)? < 80;
        let encode = |x: f32| -> bf16 {
            if fp16 {
                bf16::from_bits(half::f16::from_f32(x).to_bits())
            } else {
                bf16::from_f32(x)
            }
        };
        let decode = |x: bf16| -> f64 {
            if fp16 {
                f64::from(half::f16::from_bits(x.to_bits()).to_f32())
            } else {
                x.to_f64()
            }
        };
        let (max_lim, rms_lim) = (2.5e-2f64, 4.0e-3f64);
        let pat = |n: usize, seed: usize| -> Vec<bf16> {
            (0..n)
                .map(|i| {
                    let v = ((i * 37 + seed * 53 + 17) % 1009) as i32 - 504;
                    encode(v as f32 / 256.0)
                })
                .collect()
        };
        let eval_ref = |q: &[bf16],
                        k: &[bf16],
                        v: &[bf16],
                        hq: usize,
                        hkv: usize,
                        d: usize,
                        cap: usize,
                        len: usize,
                        first_pos: usize,
                        ring: usize,
                        scale: f64|
         -> (Vec<f64>, Vec<f64>) {
            let gqa = hq / hkv;
            let mut out = Vec::with_capacity(hq * d);
            let mut lse_out = Vec::with_capacity(hq);
            for h in 0..hq {
                let kv = h / gqa;
                let mut scores = Vec::with_capacity(len);
                let mut peak = f64::NEG_INFINITY;
                for pos in 0..len {
                    let cpos = (first_pos + pos) % ring;
                    let mut dot = 0.0f64;
                    for dim in 0..d {
                        dot += decode(q[h * d + dim]) * decode(k[(kv * cap + cpos) * d + dim]);
                    }
                    let sc = dot * scale;
                    peak = peak.max(sc);
                    scores.push(sc);
                }
                let w: Vec<f64> = scores.iter().map(|&sc| (sc - peak).exp()).collect();
                let sum: f64 = w.iter().sum();
                lse_out.push(peak + sum.ln());
                for dim in 0..d {
                    let mut acc = 0.0f64;
                    for (pos, &wt) in w.iter().enumerate() {
                        let cpos = (first_pos + pos) % ring;
                        acc += (wt / sum) * decode(v[(kv * cap + cpos) * d + dim]);
                    }
                    out.push(acc);
                }
            }
            (out, lse_out)
        };

        // 1. D=128 causal across all qpack in {1, 2, 4, 8}, threads in {128, 256}, and partial tail lengths.
        let (hq, hkv, d, cap, chunk) = (16usize, 2usize, 128usize, 160usize, 64usize);
        let qh = pat(hq * d, 11);
        let kh = pat(hkv * cap * d, 23);
        let vh = pat(hkv * cap * d, 41);
        let q_dev = s.clone_htod(&qh)?;
        let k_dev = s.clone_htod(&kh)?;
        let v_dev = s.clone_htod(&vh)?;
        let mut out_dev = s.alloc_zeros::<bf16>(hq * d)?;
        let max_chunks = cap.div_ceil(chunk);
        let mut scratch = s.alloc_zeros::<f32>(hq * max_chunks * 130)?;
        for &(qp, threads, len) in &[
            (1usize, 128u32, 1usize),
            (2, 128, 7),
            (4, 128, 137),
            (8, 128, 137),
            (8, 256, 137),
        ] {
            let p1 = module.load_function(&format!("flash_decode_phase1_q{qp}"))?;
            let len_dev = s.clone_htod(&[len as i32])?;
            let nchunks = len.div_ceil(chunk) as u32;
            let (hq_i, hkv_i, gqa_i, d_i, hs_i, ps_i, ch_i) = (
                hq as i32,
                hkv as i32,
                (hq / hkv) as i32,
                d as i32,
                (cap * d) as i32,
                d as i32,
                chunk as i32,
            );
            unsafe {
                s.launch_builder(&p1)
                    .arg(&q_dev)
                    .arg(&k_dev)
                    .arg(&v_dev)
                    .arg(&mut scratch)
                    .arg(&len_dev)
                    .arg(&hq_i)
                    .arg(&hkv_i)
                    .arg(&gqa_i)
                    .arg(&d_i)
                    .arg(&hs_i)
                    .arg(&ps_i)
                    .arg(&hs_i)
                    .arg(&ps_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (nchunks, (hq / qp) as u32, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: (qp * (threads as usize / 32) * 130 * 4) as u32,
                    })?;
                s.launch_builder(&p2)
                    .arg(&mut scratch)
                    .arg(&mut out_dev)
                    .arg(&len_dev)
                    .arg(&hq_i)
                    .arg(&hkv_i)
                    .arg(&gqa_i)
                    .arg(&d_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (hq as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: ((2 * nchunks + 256) * 4),
                    })?;
            }
            let got: Vec<f64> = s.clone_dtoh(&out_dev)?.iter().map(|&x| decode(x)).collect();
            let (want, _) = eval_ref(
                &qh,
                &kh,
                &vh,
                hq,
                hkv,
                d,
                cap,
                len,
                0,
                cap,
                1.0 / 128.0f64.sqrt(),
            );
            let (m, r) = errors(&got, &want, false)?;
            println!("FD_P1_GPU d128 qp={qp} threads={threads} len={len} max={m:e} rms={r:e}");
            ensure!(
                m <= max_lim && r <= rms_lim,
                "DEFECT d128 qp={qp} len={len} max={m:e} rms={r:e}"
            );
            if qp == 8 && threads == 256 {
                let mut bad_k = kh.clone();
                bad_k.rotate_left(cap * d);
                let bad_k_dev = s.clone_htod(&bad_k)?;
                unsafe {
                    s.launch_builder(&p1)
                        .arg(&q_dev)
                        .arg(&bad_k_dev)
                        .arg(&v_dev)
                        .arg(&mut scratch)
                        .arg(&len_dev)
                        .arg(&hq_i)
                        .arg(&hkv_i)
                        .arg(&gqa_i)
                        .arg(&d_i)
                        .arg(&hs_i)
                        .arg(&ps_i)
                        .arg(&hs_i)
                        .arg(&ps_i)
                        .arg(&ch_i)
                        .launch(LaunchConfig {
                            grid_dim: (nchunks, (hq / qp) as u32, 1),
                            block_dim: (threads, 1, 1),
                            shared_mem_bytes: (qp * (threads as usize / 32) * 130 * 4) as u32,
                        })?;
                    s.launch_builder(&p2)
                        .arg(&mut scratch)
                        .arg(&mut out_dev)
                        .arg(&len_dev)
                        .arg(&hq_i)
                        .arg(&hkv_i)
                        .arg(&gqa_i)
                        .arg(&d_i)
                        .arg(&ch_i)
                        .launch(LaunchConfig {
                            grid_dim: (hq as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: ((2 * nchunks + 256) * 4),
                        })?;
                }
                let wrong: Vec<f64> = s.clone_dtoh(&out_dev)?.iter().map(|&x| decode(x)).collect();
                let (wm, _) = errors(&wrong, &want, false)?;
                ensure!(
                    wm > max_lim,
                    "RUNNER_FAIL d128 K-head control did not fail: wm={wm:e}"
                );
            }
        }

        // 2. D=128 sliding-window wrap-around.
        {
            let (ring, pos_val, len, qp) = (96usize, 130i32, 96usize, 4usize);
            let k_win = pat(hkv * ring * d, 71);
            let v_win = pat(hkv * ring * d, 73);
            let kw_dev = s.clone_htod(&k_win)?;
            let vw_dev = s.clone_htod(&v_win)?;
            let len_dev = s.clone_htod(&[len as i32])?;
            let pos_dev = s.clone_htod(&[pos_val])?;
            let wp1 = module.load_function("flash_decode_window_phase1_q4")?;
            let nchunks = len.div_ceil(chunk) as u32;
            let (hq_i, hkv_i, gqa_i, d_i, hs_i, ps_i, ch_i, ring_i) = (
                hq as i32,
                hkv as i32,
                (hq / hkv) as i32,
                d as i32,
                (ring * d) as i32,
                d as i32,
                chunk as i32,
                ring as i32,
            );
            unsafe {
                s.launch_builder(&wp1)
                    .arg(&q_dev)
                    .arg(&kw_dev)
                    .arg(&vw_dev)
                    .arg(&mut scratch)
                    .arg(&len_dev)
                    .arg(&hq_i)
                    .arg(&hkv_i)
                    .arg(&gqa_i)
                    .arg(&d_i)
                    .arg(&hs_i)
                    .arg(&ps_i)
                    .arg(&hs_i)
                    .arg(&ps_i)
                    .arg(&ch_i)
                    .arg(&pos_dev)
                    .arg(&ring_i)
                    .launch(LaunchConfig {
                        grid_dim: (nchunks, (hq / qp) as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: (qp * 4 * 130 * 4) as u32,
                    })?;
                s.launch_builder(&p2)
                    .arg(&mut scratch)
                    .arg(&mut out_dev)
                    .arg(&len_dev)
                    .arg(&hq_i)
                    .arg(&hkv_i)
                    .arg(&gqa_i)
                    .arg(&d_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (hq as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: ((2 * nchunks + 256) * 4),
                    })?;
            }
            let got: Vec<f64> = s.clone_dtoh(&out_dev)?.iter().map(|&x| decode(x)).collect();
            let first_pos = ((pos_val as usize + 1) - len) % ring;
            let (want, _) = eval_ref(
                &qh,
                &k_win,
                &v_win,
                hq,
                hkv,
                d,
                ring,
                len,
                first_pos,
                ring,
                1.0 / 128.0f64.sqrt(),
            );
            let (m, r) = errors(&got, &want, false)?;
            println!("FD_P1_GPU d128-window ring={ring} pos={pos_val} max={m:e} rms={r:e}");
            ensure!(
                m <= max_lim && r <= rms_lim,
                "DEFECT d128-window max={m:e} rms={r:e}"
            );
        }

        // 3. D=256 RingDecode (pre-wrap partial tail + wrapped).
        {
            let (heads, kv, ring, scale) = (8usize, 2usize, 128usize, 0.0625f32);
            let op = RingDecode::new(&ctx, heads as u32, kv as u32, ring as u32, scale)?;
            let ws_bytes = RingDecode::workspace(heads, ring)?;
            let scratch_b = s.alloc_zeros::<u8>(ws_bytes)?;
            let q256 = pat(heads * 256, 83);
            let k256 = pat(kv * ring * 256, 89);
            let v256 = pat(kv * ring * 256, 97);
            let qd = s.clone_htod(&q256)?;
            let kd = s.clone_htod(&k256)?;
            let vd = s.clone_htod(&v256)?;
            let od = s.alloc_zeros::<bf16>(heads * 256)?;
            let lse_d = s.alloc_zeros::<f32>(heads)?;
            for pos_val in [1i32, 73i32, 157i32] {
                let pd = s.clone_htod(&[pos_val])?;
                op.run(
                    &s,
                    RingDecodeInput {
                        q: view(
                            &qd,
                            &s,
                            0,
                            [1, heads as u32, 256],
                            [heads as u64 * 256, 256, 1],
                        )?,
                        k: view(
                            &kd,
                            &s,
                            0,
                            [kv as u32, ring as u32, 256],
                            [ring as u64 * 256, 256, 1],
                        )?,
                        v: view(
                            &vd,
                            &s,
                            0,
                            [kv as u32, ring as u32, 256],
                            [ring as u64 * 256, 256, 1],
                        )?,
                        position: view(&pd, &s, 0, [1], [1])?,
                        out: &mut TensorMut(view(
                            &od,
                            &s,
                            0,
                            [1, heads as u32, 256],
                            [heads as u64 * 256, 256, 1],
                        )?),
                        lse: &mut TensorMut(view(&lse_d, &s, 0, [heads as u32], [1])?),
                        scratch: Scratch {
                            ptr: scratch_b.device_ptr(&s).0,
                            bytes: ws_bytes as u64,
                        },
                    },
                )?;
                let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|&x| decode(x)).collect();
                let got_lse: Vec<f64> = s
                    .clone_dtoh(&lse_d)?
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                let len = (pos_val as usize + 1).min(ring);
                let first_pos = (pos_val as usize + 1 - len) % ring;
                let (want, want_lse) = eval_ref(
                    &q256,
                    &k256,
                    &v256,
                    heads,
                    kv,
                    256,
                    ring,
                    len,
                    first_pos,
                    ring,
                    f64::from(scale),
                );
                let (m, r) = errors(&got, &want, false)?;
                let (lse_m, _) = errors(&got_lse, &want_lse, false)?;
                println!("FD_P1_GPU d256-ring pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}");
                ensure!(
                    m <= max_lim && r <= rms_lim && lse_m <= 1.5e-2,
                    "DEFECT d256-ring pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
                );
            }
            // Direct flash_decode_ring_d256_q2 launch (covers DH>=256 && QP>1 Level-2 merge live).
            let p1_q2 = module.load_function("flash_decode_ring_d256_q2")?;
            let merge_256 = module.load_function("flash_decode_ring_d256_merge")?;
            let chunk_q2 = 64u32;
            let parts_q2 = (ring as u32).div_ceil(chunk_q2);
            let (heads_u, kv_u, ring_u) = (heads as u32, kv as u32, ring as u32);
            for pos_val in [1i32, 157i32] {
                let pd = s.clone_htod(&[pos_val])?;
                let (qp, _qg) = qd.device_ptr(&s);
                let (kp, _kg) = kd.device_ptr(&s);
                let (vp, _vg) = vd.device_ptr(&s);
                let (sp, _sg) = scratch_b.device_ptr(&s);
                let (pp, _pg) = pd.device_ptr(&s);
                let (op_ptr, _og) = od.device_ptr(&s);
                let (lp_ptr, _lg) = lse_d.device_ptr(&s);
                unsafe {
                    s.launch_builder(&p1_q2)
                        .arg(&qp)
                        .arg(&kp)
                        .arg(&vp)
                        .arg(&sp)
                        .arg(&pp)
                        .arg(&heads_u)
                        .arg(&kv_u)
                        .arg(&ring_u)
                        .arg(&chunk_q2)
                        .arg(&scale)
                        .launch(LaunchConfig {
                            grid_dim: (parts_q2, heads_u / 2, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 2 * 4640,
                        })?;
                    s.launch_builder(&merge_256)
                        .arg(&sp)
                        .arg(&op_ptr)
                        .arg(&lp_ptr)
                        .arg(&pp)
                        .arg(&heads_u)
                        .arg(&ring_u)
                        .arg(&chunk_q2)
                        .launch(LaunchConfig {
                            grid_dim: (heads_u, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: (2 * parts_q2 + 256) * 4,
                        })?;
                }
                s.synchronize()?;
                let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|&x| decode(x)).collect();
                let got_lse: Vec<f64> = s
                    .clone_dtoh(&lse_d)?
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                let len = (pos_val as usize + 1).min(ring);
                let first_pos = (pos_val as usize + 1 - len) % ring;
                let (want, want_lse) = eval_ref(
                    &q256,
                    &k256,
                    &v256,
                    heads,
                    kv,
                    256,
                    ring,
                    len,
                    first_pos,
                    ring,
                    f64::from(scale),
                );
                let (m, r) = errors(&got, &want, false)?;
                let (lse_m, _) = errors(&got_lse, &want_lse, false)?;
                println!(
                    "FD_P1_GPU d256-ring-q2 pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
                );
                ensure!(
                    m <= max_lim && r <= rms_lim && lse_m <= 1.5e-2,
                    "DEFECT d256-ring-q2 pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
                );
            }
        }

        // 4. D=512 CausalDecodeD512 (empty-warp pos=1, single-pass pos=3, multi-chunk partial tail pos=137).
        {
            let (heads, kv, cap512, scale) = (8usize, 2usize, 160usize, 1.0 / 512.0f32.sqrt());
            let op = CausalDecodeD512::new(&ctx, heads as u32, kv as u32, cap512 as u32, scale)?;
            let ws_bytes = CausalDecodeD512::workspace(heads, cap512)?;
            let scratch_b = s.alloc_zeros::<u8>(ws_bytes)?;
            let q512 = pat(heads * 512, 101);
            let k512 = pat(kv * cap512 * 512, 103);
            let v512 = pat(kv * cap512 * 512, 107);
            let qd = s.clone_htod(&q512)?;
            let kd = s.clone_htod(&k512)?;
            let vd = s.clone_htod(&v512)?;
            let od = s.alloc_zeros::<bf16>(heads * 512)?;
            let lse_d = s.alloc_zeros::<f32>(heads)?;
            for pos_val in [1i32, 3i32, 137i32] {
                let pd = s.clone_htod(&[pos_val])?;
                op.run(
                    &s,
                    CausalDecodeD512Input {
                        q: view(
                            &qd,
                            &s,
                            0,
                            [1, heads as u32, 512],
                            [heads as u64 * 512, 512, 1],
                        )?,
                        k: view(
                            &kd,
                            &s,
                            0,
                            [kv as u32, cap512 as u32, 512],
                            [cap512 as u64 * 512, 512, 1],
                        )?,
                        v: view(
                            &vd,
                            &s,
                            0,
                            [kv as u32, cap512 as u32, 512],
                            [cap512 as u64 * 512, 512, 1],
                        )?,
                        position: view(&pd, &s, 0, [1], [1])?,
                        out: &mut TensorMut(view(
                            &od,
                            &s,
                            0,
                            [1, heads as u32, 512],
                            [heads as u64 * 512, 512, 1],
                        )?),
                        lse: &mut TensorMut(view(&lse_d, &s, 0, [heads as u32], [1])?),
                        scratch: Scratch {
                            ptr: scratch_b.device_ptr(&s).0,
                            bytes: ws_bytes as u64,
                        },
                    },
                )?;
                let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|&x| decode(x)).collect();
                let got_lse: Vec<f64> = s
                    .clone_dtoh(&lse_d)?
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                let len = pos_val as usize + 1;
                let (want, want_lse) = eval_ref(
                    &q512,
                    &k512,
                    &v512,
                    heads,
                    kv,
                    512,
                    cap512,
                    len,
                    0,
                    cap512,
                    f64::from(scale),
                );
                let (m, r) = errors(&got, &want, false)?;
                let (lse_m, _) = errors(&got_lse, &want_lse, false)?;
                println!(
                    "FD_P1_GPU d512-causal pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
                );
                ensure!(
                    m <= max_lim && r <= rms_lim && lse_m <= 1.5e-2,
                    "DEFECT d512-causal pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
                );
            }
            // Direct flash_decode_d512_q2 launch (covers DH=512 && QP>1 Level-2 merge live).
            let p1_q2 = module.load_function("flash_decode_d512_q2")?;
            let merge_512 = module.load_function("flash_decode_d512_merge")?;
            let chunk_q2 = 64u32;
            let parts_q2 = (cap512 as u32).div_ceil(chunk_q2);
            let (heads_u, kv_u, cap_u) = (heads as u32, kv as u32, cap512 as u32);
            for pos_val in [1i32, 137i32] {
                let pd = s.clone_htod(&[pos_val])?;
                let (qp, _qg) = qd.device_ptr(&s);
                let (kp, _kg) = kd.device_ptr(&s);
                let (vp, _vg) = vd.device_ptr(&s);
                let (sp, _sg) = scratch_b.device_ptr(&s);
                let (pp, _pg) = pd.device_ptr(&s);
                let (op_ptr, _og) = od.device_ptr(&s);
                let (lp_ptr, _lg) = lse_d.device_ptr(&s);
                unsafe {
                    s.launch_builder(&p1_q2)
                        .arg(&qp)
                        .arg(&kp)
                        .arg(&vp)
                        .arg(&sp)
                        .arg(&pp)
                        .arg(&heads_u)
                        .arg(&kv_u)
                        .arg(&cap_u)
                        .arg(&chunk_q2)
                        .arg(&scale)
                        .launch(LaunchConfig {
                            grid_dim: (parts_q2, heads_u / 2, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 2 * 9248,
                        })?;
                    s.launch_builder(&merge_512)
                        .arg(&sp)
                        .arg(&op_ptr)
                        .arg(&lp_ptr)
                        .arg(&pp)
                        .arg(&heads_u)
                        .arg(&cap_u)
                        .arg(&chunk_q2)
                        .launch(LaunchConfig {
                            grid_dim: (heads_u, 1, 1),
                            block_dim: (512, 1, 1),
                            shared_mem_bytes: (2 * parts_q2 + 512) * 4,
                        })?;
                }
                s.synchronize()?;
                let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|&x| decode(x)).collect();
                let got_lse: Vec<f64> = s
                    .clone_dtoh(&lse_d)?
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                let len = pos_val as usize + 1;
                let (want, want_lse) = eval_ref(
                    &q512,
                    &k512,
                    &v512,
                    heads,
                    kv,
                    512,
                    cap512,
                    len,
                    0,
                    cap512,
                    f64::from(scale),
                );
                let (m, r) = errors(&got, &want, false)?;
                let (lse_m, _) = errors(&got_lse, &want_lse, false)?;
                println!(
                    "FD_P1_GPU d512-causal-q2 pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
                );
                ensure!(
                    m <= max_lim && r <= rms_lim && lse_m <= 1.5e-2,
                    "DEFECT d512-causal-q2 pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
                );
            }
        }

        // 5. D=128 Multi-query fdmq (M=5 straddling chunk boundary, qpack in {2, 4, 8}).
        {
            let (m_tok, l_pref, ch_mq) = (5usize, 61usize, 64usize);
            let q_mq = pat(m_tok * hq * d, 113);
            let qm_dev = s.clone_htod(&q_mq)?;
            let mut om_dev = s.alloc_zeros::<bf16>(m_tok * hq * d)?;
            let len_dev = s.clone_htod(&[l_pref as i32])?;
            let nchunks = (l_pref + m_tok).div_ceil(ch_mq);
            let mut sc_mq = s.alloc_zeros::<f32>(m_tok * hq * nchunks * 130)?;
            for qp in [2usize, 4, 8] {
                let mq_p1 = module.load_function(&format!("flash_decode_mq_phase1_q{qp}"))?;
                let (m_i, hq_i, hkv_i, gqa_i, d_i, qt_i, qh_i, hs_i, ps_i, ch_i) = (
                    m_tok as i32,
                    hq as i32,
                    hkv as i32,
                    (hq / hkv) as i32,
                    d as i32,
                    (hq * d) as i32,
                    d as i32,
                    (cap * d) as i32,
                    d as i32,
                    ch_mq as i32,
                );
                unsafe {
                    s.launch_builder(&mq_p1)
                        .arg(&qm_dev)
                        .arg(&k_dev)
                        .arg(&v_dev)
                        .arg(&mut sc_mq)
                        .arg(&len_dev)
                        .arg(&m_i)
                        .arg(&hq_i)
                        .arg(&hkv_i)
                        .arg(&gqa_i)
                        .arg(&d_i)
                        .arg(&qt_i)
                        .arg(&qh_i)
                        .arg(&hs_i)
                        .arg(&ps_i)
                        .arg(&hs_i)
                        .arg(&ps_i)
                        .arg(&ch_i)
                        .launch(LaunchConfig {
                            grid_dim: (nchunks as u32, (hq / qp) as u32, m_tok as u32),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: (qp * 4 * 130 * 4) as u32,
                        })?;
                    s.launch_builder(&mq_p2)
                        .arg(&mut sc_mq)
                        .arg(&mut om_dev)
                        .arg(&len_dev)
                        .arg(&m_i)
                        .arg(&hq_i)
                        .arg(&hkv_i)
                        .arg(&gqa_i)
                        .arg(&d_i)
                        .arg(&qt_i)
                        .arg(&qh_i)
                        .arg(&ch_i)
                        .launch(LaunchConfig {
                            grid_dim: ((hq * m_tok) as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: ((2 * nchunks + 256) * 4) as u32,
                        })?;
                }
                let got_all: Vec<f64> = s.clone_dtoh(&om_dev)?.iter().map(|&x| decode(x)).collect();
                let mut want_all = Vec::with_capacity(m_tok * hq * d);
                for qi in 0..m_tok {
                    let q_slice = &q_mq[qi * hq * d..(qi + 1) * hq * d];
                    want_all.extend(
                        eval_ref(
                            q_slice,
                            &kh,
                            &vh,
                            hq,
                            hkv,
                            d,
                            cap,
                            l_pref + qi + 1,
                            0,
                            cap,
                            1.0 / 128.0f64.sqrt(),
                        )
                        .0,
                    );
                }
                let (m, r) = errors(&got_all, &want_all, false)?;
                println!("FD_P1_GPU fdmq qp={qp} M={m_tok} L={l_pref} max={m:e} rms={r:e}");
                ensure!(
                    m <= max_lim && r <= rms_lim,
                    "DEFECT fdmq qp={qp} max={m:e} rms={r:e}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn symmetric_window_radii_change_boundary_keys() {
        let (left, right) = window_radii(512);
        assert_eq!((left, right), (255, 256));
        let keys = 1000;
        assert!(symmetric_visible(0, 256, keys, left, right));
        assert!(!symmetric_visible(0, 257, keys, left, right));
        assert!(symmetric_visible(300, 45, keys, left, right));
        assert!(symmetric_visible(300, 556, keys, left, right));
        assert!(!symmetric_visible(300, 44, keys, left, right));
        assert!(!symmetric_visible(300, 557, keys, left, right));
        assert!(symmetric_visible(300, 44, keys, 256, 256));
        let (shift_left, shift_right) = (left - 1, right + 1);
        assert_eq!((shift_left, shift_right), (254, 257));
        assert!(!symmetric_visible(300, 45, keys, shift_left, shift_right));
        assert!(symmetric_visible(300, 46, keys, shift_left, shift_right));
        assert!(symmetric_visible(300, 557, keys, shift_left, shift_right));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn relative_window_attention_d128_cubin_has_two_barriers_and_no_spills() -> Result<()> {
        let cuobjdump = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
        let parse_field = |line: &str, key: &str| -> Option<usize> {
            let start = line.find(key)? + key.len();
            let digits: String = line[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse().ok()
        };
        let symbol = "relative_window_attention_d128";
        let mut checked = 0usize;
        for &sm in super::super::cubin::arches() {
            let bytes = super::super::cubin::bytes("attention", sm)
                .with_context(|| format!("missing attention cubin for sm_{sm}"))?;
            checked += 1;
            let path = std::env::temp_dir().join(format!(
                "attention-rel-win-sm{sm}-{}.cubin",
                std::process::id()
            ));
            std::fs::write(&path, bytes).with_context(|| format!("write attention sm_{sm}"))?;
            let sass_out = std::process::Command::new(&cuobjdump)
                .arg("-sass")
                .arg(&path)
                .output()
                .context("cuobjdump -sass")?;
            let res_out = std::process::Command::new(&cuobjdump)
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump -res-usage")?;
            let _ = std::fs::remove_file(&path);
            ensure!(
                sass_out.status.success(),
                "cuobjdump -sass sm_{sm} failed: {}",
                String::from_utf8_lossy(&sass_out.stderr)
            );
            ensure!(
                res_out.status.success(),
                "cuobjdump -res-usage sm_{sm} failed: {}",
                String::from_utf8_lossy(&res_out.stderr)
            );
            let sass = String::from_utf8_lossy(&sass_out.stdout);
            let res = String::from_utf8_lossy(&res_out.stdout);
            let marker = format!("Function : {symbol}\n");
            let pos = sass
                .find(&marker)
                .with_context(|| format!("sm_{sm} missing {symbol}"))?;
            let rest = &sass[pos + marker.len()..];
            let end = rest.find("Function :").unwrap_or(rest.len());
            let body = &rest[..end];
            let res_marker = format!("Function {symbol}:");
            let res_line = res
                .lines()
                .skip_while(|line| !line.contains(&res_marker))
                .nth(1)
                .with_context(|| format!("sm_{sm} missing res-usage for {symbol}"))?;
            let reg = parse_field(res_line, "REG:")
                .with_context(|| format!("sm_{sm} {symbol} REG missing"))?;
            let stack = parse_field(res_line, "STACK:")
                .with_context(|| format!("sm_{sm} {symbol} STACK missing"))?;
            let local = parse_field(res_line, "LOCAL:")
                .with_context(|| format!("sm_{sm} {symbol} LOCAL missing"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let bars = ops
                .iter()
                .filter(|op| **op == "BAR.SYNC" || op.starts_with("BAR.SYNC."))
                .count();
            let spills = ops
                .iter()
                .filter(|op| {
                    **op == "STL"
                        || op.starts_with("STL.")
                        || **op == "LDL"
                        || op.starts_with("LDL.")
                })
                .count();
            println!(
                "REL_WIN_SASS sm={sm} {symbol} REG={reg} BAR={bars} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                bars == 2 && stack == 0 && local == 0 && spills == 0 && reg <= 64,
                "sm_{sm} {symbol} REG={reg} BAR={bars} (exp 2) STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
        ensure!(
            checked > 0,
            "no compiled CUDA archs checked for attention cubin"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU lease; relative_window_attention_d128 equivalence"]
    fn relative_window_attention_d128_warp_softmax_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        unsafe {
            ctx.disable_event_tracking();
        }
        let s = ctx.new_stream()?;
        let func = super::super::cubin::module(&ctx, "attention")?
            .load_function("relative_window_attention_d128")?;
        let (max_lim, rms_lim) = (2.5e-2f64, 4.0e-3f64);
        let pat = |n: usize, seed: usize| -> Vec<bf16> {
            (0..n)
                .map(|i| {
                    let v = ((i * 29 + seed * 47 + 13) % 1009) as i32 - 504;
                    bf16::from_f32(v as f32 / 512.0)
                })
                .collect()
        };
        for &(rows, heads, chunk, left, invalid) in &[
            (19u32, 4u32, 12u32, 13u32, -1.0e9f32),
            (35u32, 4u32, 16u32, 17u32, f32::NEG_INFINITY),
        ] {
            let context = chunk + left - 1;
            let rel_rows = context / 2 + 1;
            let hidden = (heads * 128) as usize;
            let (q_scale, k_scale, cap) = (0.125f32, 0.70710677f32, 50.0f32);
            let qh = pat(rows as usize * hidden, 17 + context as usize);
            let kh = pat(rows as usize * hidden, 31 + context as usize);
            let vh = pat(rows as usize * hidden, 59 + context as usize);
            let rh = pat(rel_rows as usize * hidden, 71 + context as usize);
            let dh = pat(128, 97);
            let mh: Vec<u8> = (0..rows as usize).map(|r| u8::from(r % 7 != 5)).collect();
            let qd = s.clone_htod(&qh)?;
            let kd = s.clone_htod(&kh)?;
            let vd = s.clone_htod(&vh)?;
            let rd = s.clone_htod(&rh)?;
            let dd = s.clone_htod(&dh)?;
            let md = s.clone_htod(&mh)?;
            let mut od = s.alloc_zeros::<bf16>(rows as usize * hidden)?;
            unsafe {
                s.launch_builder(&func)
                    .arg(&qd)
                    .arg(&kd)
                    .arg(&vd)
                    .arg(&rd)
                    .arg(&dd)
                    .arg(&md)
                    .arg(&mut od)
                    .arg(&rows)
                    .arg(&heads)
                    .arg(&chunk)
                    .arg(&left)
                    .arg(&q_scale)
                    .arg(&k_scale)
                    .arg(&cap)
                    .arg(&invalid)
                    .launch(LaunchConfig {
                        grid_dim: (rows, heads, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|x| x.to_f64()).collect();
            let mut want = vec![0.0f64; rows as usize * hidden];
            for r in 0..rows as usize {
                let first = ((r / chunk as usize) * chunk as usize) as isize - left as isize + 1;
                for h in 0..heads as usize {
                    let mut logits = Vec::with_capacity(context as usize);
                    let mut peak = f64::NEG_INFINITY;
                    for c in 0..context as usize {
                        let key = first + c as isize;
                        let lag = r as isize - key;
                        let valid = key >= 0
                            && key < rows as isize
                            && mh[key as usize] != 0
                            && lag >= 0
                            && lag < left as isize - 1;
                        let logit = if valid {
                            let rel_row = (rel_rows as isize - 1 - lag) as usize;
                            let mut content = 0.0f64;
                            let mut position = 0.0f64;
                            for d in 0..128 {
                                let qv = qh[r * hidden + h * 128 + d].to_f64()
                                    * f64::from(q_scale)
                                    * dh[d].to_f64();
                                let kv = kh[key as usize * hidden + h * 128 + d].to_f64()
                                    * f64::from(k_scale);
                                let rv = rh[rel_row * hidden + h * 128 + d].to_f64();
                                content += qv * kv;
                                position += qv * rv;
                            }
                            f64::from(cap) * ((content + position) / f64::from(cap)).tanh()
                        } else {
                            f64::from(invalid)
                        };
                        peak = peak.max(logit);
                        logits.push(logit);
                    }
                    let probs: Vec<f64> = logits.iter().map(|&x| (x - peak).exp()).collect();
                    let sum: f64 = probs.iter().sum();
                    for d in 0..128 {
                        let mut acc = 0.0f64;
                        for (c, &p) in probs.iter().enumerate() {
                            let key = first + c as isize;
                            if key >= 0 && key < rows as isize {
                                acc += (p / sum) * vh[key as usize * hidden + h * 128 + d].to_f64();
                            }
                        }
                        want[r * hidden + h * 128 + d] = acc;
                    }
                }
            }
            let (m, r) = errors(&got, &want, false)?;
            println!("REL_WIN_GPU context={context} rows={rows} max={m:e} rms={r:e}");
            ensure!(
                m <= max_lim && r <= rms_lim,
                "DEFECT rel-window context={context} max={m:e} rms={r:e}"
            );
            // Negative control: negate and rotate relative table rows and verify error exceeds tolerance.
            let mut bad_rel: Vec<bf16> = rh
                .iter()
                .map(|x| bf16::from_f32(-x.to_f32() * 4.0))
                .collect();
            bad_rel.rotate_left(hidden);
            let bad_rd = s.clone_htod(&bad_rel)?;
            unsafe {
                s.launch_builder(&func)
                    .arg(&qd)
                    .arg(&kd)
                    .arg(&vd)
                    .arg(&bad_rd)
                    .arg(&dd)
                    .arg(&md)
                    .arg(&mut od)
                    .arg(&rows)
                    .arg(&heads)
                    .arg(&chunk)
                    .arg(&left)
                    .arg(&q_scale)
                    .arg(&k_scale)
                    .arg(&cap)
                    .arg(&invalid)
                    .launch(LaunchConfig {
                        grid_dim: (rows, heads, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            let wrong: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|x| x.to_f64()).collect();
            let (wm, _) = errors(&wrong, &want, false)?;
            ensure!(
                wm > max_lim,
                "RUNNER_FAIL rel-window relative-shift control did not fail: wm={wm:e}"
            );
        }
        Ok(())
    }

    fn leading_tile_all_masked(query: usize, keys: usize, left: usize, right: usize) -> bool {
        let diagonal = (query / 64) * 64;
        let first = diagonal.saturating_sub(left) / 64 * 64;
        (0..64).all(|column| {
            let key = first + column;
            key >= keys || !symmetric_visible(query, key, keys, left, right)
        })
    }

    fn empty_tile_alpha(peak: f32, next: f32, scale: f32, guard: bool) -> f32 {
        let delta = peak - next;
        let mut alpha = if delta.is_nan() {
            f32::NAN
        } else {
            (delta * std::f32::consts::LOG2_E * scale).exp2()
        };
        if guard && next == f32::NEG_INFINITY {
            alpha = 0.0;
        }
        alpha
    }

    #[test]
    fn mode6_masked_leading_tile_softmax_stays_finite() {
        let (left, right) = window_radii(512);
        let keys = 652;
        let query = 319;
        assert_eq!((left, right), (255, 256));
        assert!(leading_tile_all_masked(query, keys, left, right));
        assert!(symmetric_visible(query, query - left, keys, left, right));
        assert!(!symmetric_visible(query, 63, keys, left, right));
        let scale = 0.0625;
        let guarded = empty_tile_alpha(f32::NEG_INFINITY, f32::NEG_INFINITY, scale, true);
        let open = empty_tile_alpha(f32::NEG_INFINITY, f32::NEG_INFINITY, scale, false);
        assert!(guarded.is_finite());
        assert!(open.is_nan());
        assert_eq!(guarded, 0.0);
        let kernel = include_str!("../../../device/src/lib.rs");
        let wipe = kernel
            .find("alpha[row] = 0.0;")
            .expect("empty-tile alpha wipe");
        let before = &kernel[wipe.saturating_sub(256)..wipe];
        assert!(
            before.contains("MODE == 6"),
            "mode 6 empty tile leaves non-finite softmax"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn d128_res_and_d256_sm80_sm120_pipelined_sass_and_occupancy() -> Result<()> {
        let cuobjdump = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
        let parse_field = |line: &str, key: &str| -> Option<usize> {
            let start = line.find(key)? + key.len();
            let digits: String = line[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse().ok()
        };
        let active_ctas = |sm: u32, regs: usize, dyn_smem: usize, static_smem: usize| -> usize {
            let reg_per_warp = (regs * 32).div_ceil(256) * 256;
            let ctas_reg = 16_384 / reg_per_warp;
            let sm_smem = if sm == 80 { 167_936 } else { 102_400 };
            let smem_cta = (dyn_smem + static_smem).div_ceil(1024) * 1024;
            let ctas_smem = sm_smem / smem_cta;
            let max_ctas = if sm == 80 { 16 } else { 12 };
            ctas_reg.min(ctas_smem).min(max_ctas)
        };
        let specs: [(&str, usize, usize, usize, usize, usize); 13] = [
            (
                "attention_prefill_d128_bidirectional_single_pv",
                256,
                144,
                49_152,
                168,
                255,
            ),
            ("attention_prefill_d128", 384, 144, 49_152, 168, 255),
            (
                "attention_prefill_d128_bidirectional",
                384,
                144,
                49_152,
                168,
                255,
            ),
            ("attention_prefill_d128_prefix", 384, 144, 49_152, 168, 255),
            ("attention_prefill_d128_window", 384, 144, 49_152, 168, 255),
            (
                "attention_prefill_d72_bidirectional",
                384,
                144,
                49_152,
                168,
                255,
            ),
            ("attention_prefill_d256", 512, 288, 98_304, 255, 250),
            (
                "attention_prefill_d256_bidirectional",
                512,
                288,
                98_304,
                255,
                250,
            ),
            (
                "attention_prefill_d256_symmetric",
                512,
                288,
                98_304,
                255,
                250,
            ),
            ("attention_prefill_d256_scored", 512, 288, 98_304, 255, 250),
            (
                "attention_prefill_d256_bidirectional_scored",
                512,
                288,
                98_304,
                255,
                250,
            ),
            ("attention_prefill_d256_window", 512, 288, 98_304, 255, 250),
            ("attention_prefill_d256_blocks", 512, 288, 98_304, 255, 250),
        ];
        for sm in [80u32, 120u32] {
            let Some(bytes) = super::super::cubin::bytes("attention_native", sm) else {
                continue;
            };
            let path = std::env::temp_dir().join(format!(
                "attention-native-pipe-sm{sm}-{}.cubin",
                std::process::id()
            ));
            std::fs::write(&path, bytes).with_context(|| format!("write sm_{sm} cubin"))?;
            let sass_out = std::process::Command::new(&cuobjdump)
                .arg("-sass")
                .arg(&path)
                .output()
                .context("cuobjdump -sass")?;
            let res_out = std::process::Command::new(&cuobjdump)
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump -res-usage")?;
            let _ = std::fs::remove_file(&path);
            ensure!(
                sass_out.status.success(),
                "cuobjdump -sass sm_{sm} failed: {}",
                String::from_utf8_lossy(&sass_out.stderr)
            );
            ensure!(
                res_out.status.success(),
                "cuobjdump -res-usage sm_{sm} failed: {}",
                String::from_utf8_lossy(&res_out.stderr)
            );
            let sass = String::from_utf8_lossy(&sass_out.stdout);
            let res = String::from_utf8_lossy(&res_out.stdout);
            for (symbol, exp_hmma, exp_ldsm, dyn_smem, max_reg_80, max_reg_120) in specs {
                // sm_80 D=256 dispatches to 256T BQ=128 *_sm80 kernels (checked in sm80_164k_plan_and_cubin).
                if sm == 80 && dyn_smem == 98_304 {
                    continue;
                }
                let marker = format!("Function : {symbol}\n");
                let pos = sass
                    .find(&marker)
                    .with_context(|| format!("sm_{sm} missing {symbol}"))?;
                let rest = &sass[pos + marker.len()..];
                let end = rest.find("Function :").unwrap_or(rest.len());
                let body = &rest[..end];
                let res_marker = format!("Function {symbol}:");
                let res_line = res
                    .lines()
                    .skip_while(|line| !line.contains(&res_marker))
                    .nth(1)
                    .with_context(|| format!("sm_{sm} missing res-usage for {symbol}"))?;
                let reg = parse_field(res_line, "REG:")
                    .with_context(|| format!("sm_{sm} {symbol} REG missing"))?;
                let stack = parse_field(res_line, "STACK:")
                    .with_context(|| format!("sm_{sm} {symbol} STACK missing"))?;
                let local = parse_field(res_line, "LOCAL:")
                    .with_context(|| format!("sm_{sm} {symbol} LOCAL missing"))?;
                let shared = parse_field(res_line, "SHARED:")
                    .with_context(|| format!("sm_{sm} {symbol} SHARED missing"))?;
                let ops: Vec<&str> = body
                    .split_whitespace()
                    .map(|w| w.trim_end_matches(';'))
                    .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                    .collect();
                let hmma = ops
                    .iter()
                    .filter(|op| op.starts_with("HMMA.16816."))
                    .count();
                let ldsm = ops.iter().filter(|op| op.starts_with("LDSM.")).count();
                let spills = ops
                    .iter()
                    .filter(|op| {
                        **op == "STL"
                            || op.starts_with("STL.")
                            || **op == "LDL"
                            || op.starts_with("LDL.")
                    })
                    .count();
                let ctas = active_ctas(sm, reg, dyn_smem, shared);
                let max_reg = if sm == 80 { max_reg_80 } else { max_reg_120 };
                let min_ctas = if dyn_smem == 98_304 {
                    1
                } else if sm == 80 {
                    3
                } else {
                    2
                };
                println!(
                    "ATTN_PIPE_SASS sm={sm} {symbol} REG={reg} CTAS={ctas} HMMA={hmma} LDSM={ldsm} STACK={stack} LOCAL={local} SPILLS={spills}"
                );
                ensure!(
                    hmma == exp_hmma
                        && ldsm == exp_ldsm
                        && stack == 0
                        && local == 0
                        && spills == 0
                        && reg <= max_reg
                        && ctas >= min_ctas,
                    "sm_{sm} {symbol} REG={reg} (max {max_reg}) CTAS={ctas} (min {min_ctas}) HMMA={hmma} (exp {exp_hmma}) LDSM={ldsm} (exp {exp_ldsm}) STACK={stack} LOCAL={local} SPILLS={spills}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU lease; D128 residual and D256 pipelined equivalence"]
    fn d128_res_and_d256_pipelined_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let sm = super::super::cubin::capability(&ctx)?;
        if sm < 80 {
            return Ok(());
        }
        let (out_max_lim, out_rms_lim, lse_max_lim) = (3.0e-2f64, 4.0e-3f64, 2.0e-2f64);
        let cases = [
            ("d128-causal", 128, 8, 2, "causal", 73, 17, 90, 0, None),
            (
                "d128-bidir",
                128,
                8,
                2,
                "bidirectional",
                73,
                0,
                137,
                0,
                None,
            ),
            ("d128-prefix", 128, 8, 2, "prefix", 73, 0, 137, 64, None),
            ("d128-window", 128, 32, 4, "window", 73, 17, 90, 31, None),
            (
                "d72-bidir",
                72,
                8,
                8,
                "bidirectional",
                73,
                0,
                137,
                0,
                Some(1.0 / 72.0f32.sqrt()),
            ),
            ("d256-causal", 256, 8, 2, "causal", 73, 17, 90, 0, None),
            (
                "d256-bidir",
                256,
                8,
                2,
                "bidirectional",
                73,
                0,
                137,
                0,
                None,
            ),
            (
                "d256-scored",
                256,
                8,
                2,
                "causal",
                73,
                17,
                90,
                0,
                Some(0.1f32),
            ),
            (
                "d256-bidir-scored",
                256,
                8,
                2,
                "bidirectional",
                73,
                0,
                137,
                0,
                Some(0.1f32),
            ),
            (
                "d256-window",
                256,
                8,
                2,
                "window",
                73,
                17,
                90,
                31,
                Some(0.1f32),
            ),
            (
                "d256-symmetric",
                256,
                8,
                2,
                "symmetric",
                73,
                0,
                137,
                31,
                Some(0.1f32),
            ),
        ];
        for (name, d, hq, hkv, mode, rows, start, keys, extent, scale) in cases {
            let capacity = keys + 16;
            let case = Case {
                name: name.into(),
                d,
                hq,
                hkv,
                mode: mode.into(),
                seed: 53,
                rows,
                start,
                keys,
                extent,
                capacity,
                pitch: hq * d + 32,
                scale,
            };
            let mut buffers = case.buffers(&stream)?;
            let mut op = case.binding(&stream)?;
            case.run(&mut op, &mut buffers)?;
            let out_host = stream.clone_dtoh(&buffers.out)?;
            let lse_host = stream.clone_dtoh(&op.lse)?;
            let q_host = stream.clone_dtoh(&buffers.q)?;
            let k_host = stream.clone_dtoh(&buffers.k)?;
            let v_host = stream.clone_dtoh(&buffers.v)?;
            let inv_scale = f64::from(scale.unwrap_or_else(|| {
                if d == 256 {
                    0.0625
                } else {
                    std::f32::consts::FRAC_1_SQRT_2 / 8.0
                }
            }));
            let mut ref_out = Vec::with_capacity(rows * hq * d);
            let mut ref_lse = Vec::with_capacity(rows * hq);
            for row in 0..rows {
                for h in 0..hq {
                    let kvh = h * hkv / hq;
                    let valid: Vec<usize> = (0..keys).filter(|&k| visible(&case, row, k)).collect();
                    let mut scores = Vec::with_capacity(valid.len());
                    for &k_idx in &valid {
                        let mut dot = 0.0f64;
                        for dim in 0..d {
                            dot += q_host[row * case.pitch + h * d + dim].to_f64()
                                * k_host[(kvh * capacity + k_idx) * d + dim].to_f64();
                        }
                        scores.push(dot * inv_scale);
                    }
                    let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let w: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let sum: f64 = w.iter().sum();
                    ref_lse.push(max_s + sum.ln());
                    for dim in 0..d {
                        let acc: f64 = w
                            .iter()
                            .zip(&valid)
                            .map(|(wt, &k_idx)| {
                                (wt / sum) * v_host[(kvh * capacity + k_idx) * d + dim].to_f64()
                            })
                            .sum();
                        ref_out.push(acc);
                    }
                }
            }
            let actual: Vec<f64> = out_host[..rows * hq * d]
                .iter()
                .map(|v| v.to_f64())
                .collect();
            let lse_ref = &lse_host;
            let actual_lse: Vec<f64> = (0..rows)
                .flat_map(|r| (0..hq).map(move |h| f64::from(lse_ref[h * rows + r])))
                .collect();
            let (out_max, out_rms) = errors(&actual, &ref_out, true)?;
            let (lse_max, _) = errors(&actual_lse, &ref_lse, true)?;
            println!(
                "ATTN_PIPE_GPU name={name} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e}"
            );
            ensure!(
                out_max <= out_max_lim && out_rms <= out_rms_lim && lse_max <= lse_max_lim,
                "DEFECT {name} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e}"
            );
            if matches!(name, "d128-causal" | "d256-causal") {
                let mut shifted_q = q_host.clone();
                shifted_q.rotate_left(case.pitch);
                stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
                case.run(&mut op, &mut buffers)?;
                let wrong: Vec<f64> = stream.clone_dtoh(&buffers.out)?[..rows * hq * d]
                    .iter()
                    .map(|v| v.to_f64())
                    .collect();
                let (wrong_max, _) = errors(&wrong, &ref_out, true)?;
                ensure!(
                    wrong_max > out_max_lim,
                    "RUNNER_FAIL Q-shift control did not fail for {name}: wrong_max={wrong_max:e}"
                );
            }
        }
        // D256 image-blocks mode (MODE == 5).
        let (d, hq, hkv, rows, keys, window, scale) = (256, 8, 2, 73, 137, 31, 0.1f32);
        let capacity = keys + 16;
        let case = Case {
            name: "d256-blocks".into(),
            d,
            hq,
            hkv,
            mode: "window".into(),
            seed: 59,
            rows,
            start: 0,
            keys,
            extent: window,
            capacity,
            pitch: hq * d + 32,
            scale: Some(scale),
        };
        let mut blocks_host = Vec::with_capacity(keys * 2);
        for q in 0..keys {
            if (64..96).contains(&q) {
                blocks_host.push(64u32);
                blocks_host.push(96u32);
            } else {
                blocks_host.push(q as u32);
                blocks_host.push(q as u32 + 1);
            }
        }
        let blocks_dev = stream.clone_htod(&blocks_host)?;
        let mut buffers = case.buffers(&stream)?;
        let mut op = case.binding(&stream)?;
        op.run_masked(Query {
            q: &buffers.q,
            q_row_stride: case.pitch,
            k: &buffers.k,
            v: &buffers.v,
            out: &mut buffers.out,
            shape: Shape {
                rows,
                start: 0,
                q_heads: hq,
                kv_heads: hkv,
                capacity,
                head_dim: d,
                causal: true,
                window_left: Some(window),
            },
            keys,
            prefix: None,
            image_blocks: Some((&blocks_dev, 0)),
        })?;
        let out_host = stream.clone_dtoh(&buffers.out)?;
        let q_host = stream.clone_dtoh(&buffers.q)?;
        let k_host = stream.clone_dtoh(&buffers.k)?;
        let v_host = stream.clone_dtoh(&buffers.v)?;
        let mut ref_out = Vec::with_capacity(rows * hq * d);
        for row in 0..rows {
            let lo = row.saturating_sub(window);
            let hi = (row + 1).max(blocks_host[row * 2 + 1] as usize).min(keys);
            for h in 0..hq {
                let kvh = h * hkv / hq;
                let mut scores = Vec::with_capacity(hi - lo);
                for k_idx in lo..hi {
                    let mut dot = 0.0f64;
                    for dim in 0..d {
                        dot += q_host[row * case.pitch + h * d + dim].to_f64()
                            * k_host[(kvh * capacity + k_idx) * d + dim].to_f64();
                    }
                    scores.push(dot * f64::from(scale));
                }
                let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum: f64 = w.iter().sum();
                for dim in 0..d {
                    let acc: f64 = w
                        .iter()
                        .enumerate()
                        .map(|(off, wt)| {
                            (wt / sum) * v_host[(kvh * capacity + lo + off) * d + dim].to_f64()
                        })
                        .sum();
                    ref_out.push(acc);
                }
            }
        }
        let actual: Vec<f64> = out_host[..rows * hq * d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (out_max, out_rms) = errors(&actual, &ref_out, true)?;
        println!("ATTN_PIPE_GPU name=d256-blocks out_max={out_max:e} out_rms={out_rms:e}");
        ensure!(
            out_max <= out_max_lim && out_rms <= out_rms_lim,
            "DEFECT d256-blocks out_max={out_max:e} out_rms={out_rms:e}"
        );
        Ok(())
    }

    #[test]
    fn split_chunks_cover_each_key_once() {
        for capacity in [1usize, 31, 32, 33, 129, 131072, 262144] {
            for heads in [8, 16, 32] {
                for resident in [1, 48, 128] {
                    let (parts, chunk) = split_extent(capacity, heads, resident).unwrap();
                    assert!(chunk.is_multiple_of(32));
                    assert_eq!(parts, capacity.div_ceil(chunk));
                    assert!((parts - 1) * chunk < capacity);
                    assert!(parts * chunk >= capacity);
                    for key in [0, capacity / 2, capacity - 1] {
                        let part = key / chunk;
                        assert!(part < parts && key < (part + 1) * chunk);
                    }
                }
            }
        }
        assert!(split_extent(0, 8, 128).is_err());
        assert!(split_extent(1, 0, 128).is_err());
        assert!(split_extent(1, 8, 0).is_err());
        assert!(split_extent(usize::MAX, 8, 128).is_err());
    }

    #[test]
    fn d512_dynamic_shared_bytes_fits_turing_and_preserves_ampere_plus() {
        assert_eq!(d512_dynamic_shared_bytes(75), 57_344);
        assert!(d512_dynamic_shared_bytes(75) <= 65_536);
        for sm in [80, 86, 89, 90, 120] {
            assert_eq!(d512_dynamic_shared_bytes(sm), 90_112);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn d512_sm75_all_kernels_are_hmma1688_and_spill_free() -> Result<()> {
        let Some(bytes) = super::super::cubin::bytes("attention_native", 75) else {
            return Ok(());
        };
        let cuobjdump = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
        let path = std::env::temp_dir().join(format!(
            "attention-native-d512-sm75-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).context("write attention_native sm_75 cubin")?;
        let sass_out = std::process::Command::new(&cuobjdump)
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let res_out = std::process::Command::new(&cuobjdump)
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let _ = std::fs::remove_file(&path);
        ensure!(
            sass_out.status.success(),
            "cuobjdump -sass sm_75 failed: {}",
            String::from_utf8_lossy(&sass_out.stderr)
        );
        ensure!(
            res_out.status.success(),
            "cuobjdump -res-usage sm_75 failed: {}",
            String::from_utf8_lossy(&res_out.stderr)
        );
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        let res = String::from_utf8_lossy(&res_out.stdout);
        let parse_field = |line: &str, key: &str| -> Option<usize> {
            let start = line.find(key)? + key.len();
            let digits: String = line[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse().ok()
        };
        for (symbol, min_hmma, min_ldsm, min_bar, max_reg) in [
            (
                "attention_prefill_d512",
                128usize,
                40usize,
                1usize,
                255usize,
            ),
            ("attention_prefill_d512_bidirectional", 128, 40, 1, 255),
            ("attention_partial_d512", 128, 40, 1, 255),
            ("attention_merge_d512", 0, 0, 0, 128),
        ] {
            let marker = format!("Function : {symbol}\n");
            let pos = sass
                .find(&marker)
                .with_context(|| format!("sm_75 missing {symbol}"))?;
            let rest = &sass[pos + marker.len()..];
            let end = rest.find("Function :").unwrap_or(rest.len());
            let body = &rest[..end];
            let res_marker = format!("Function {symbol}:");
            let res_line = res
                .lines()
                .skip_while(|line| !line.contains(&res_marker))
                .nth(1)
                .with_context(|| format!("sm_75 missing res-usage for {symbol}"))?;
            let reg = parse_field(res_line, "REG:")
                .with_context(|| format!("sm_75 {symbol} REG missing in {res_line}"))?;
            let stack = parse_field(res_line, "STACK:")
                .with_context(|| format!("sm_75 {symbol} STACK missing in {res_line}"))?;
            let local = parse_field(res_line, "LOCAL:")
                .with_context(|| format!("sm_75 {symbol} LOCAL missing in {res_line}"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let hmma = ops.iter().filter(|op| op.starts_with("HMMA.1688.")).count();
            let ldsm = ops.iter().filter(|op| op.starts_with("LDSM.")).count();
            let bar = ops.iter().filter(|op| op.starts_with("BAR.")).count();
            let spills = ops
                .iter()
                .filter(|op| {
                    **op == "STL"
                        || op.starts_with("STL.")
                        || **op == "LDL"
                        || op.starts_with("LDL.")
                })
                .count();
            println!(
                "ATTN_SM75_D512_SASS {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                hmma >= min_hmma
                    && ldsm >= min_ldsm
                    && bar >= min_bar
                    && (16..=max_reg).contains(&reg)
                    && stack == 0
                    && local == 0
                    && spills == 0,
                "sm_75 {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn d512_sm75_prefill_bidir_and_split_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        let s = ctx.new_stream()?;
        let sm = super::super::cubin::capability(&ctx)?;
        let fp16 = sm < 80;
        let encode = |x: f32| {
            if fp16 {
                bf16::from_bits(half::f16::from_f32(x).to_bits())
            } else {
                bf16::from_f32(x)
            }
        };
        let decode = |v: bf16| {
            if fp16 {
                half::f16::from_bits(v.to_bits()).to_f32()
            } else {
                v.to_f32()
            }
        };
        let (d, hq, hkv, scale, tol) = (512usize, 4usize, 2usize, 1.0 / 512.0f32.sqrt(), 0.035f32);
        struct RefSpec<'a> {
            q: &'a [bf16],
            k: &'a [bf16],
            v: &'a [bf16],
            rows: usize,
            keys: usize,
            cap: usize,
            hq: usize,
            hkv: usize,
            scale: f32,
        }
        let max_err =
            |actual: &[bf16], spec: &RefSpec<'_>, visible: &dyn Fn(usize, usize) -> bool| {
                let group = spec.hq / spec.hkv;
                let mut worst = 0.0f32;
                for r in 0..spec.rows {
                    for h in 0..spec.hq {
                        let kv = h / group;
                        let q_row = &spec.q[(r * spec.hq + h) * d..(r * spec.hq + h + 1) * d];
                        let mut scores = Vec::with_capacity(spec.keys);
                        let mut peak = f64::NEG_INFINITY;
                        for pos in 0..spec.keys {
                            if !visible(r, pos) {
                                scores.push(f64::NEG_INFINITY);
                                continue;
                            }
                            let k_row =
                                &spec.k[(kv * spec.cap + pos) * d..(kv * spec.cap + pos + 1) * d];
                            let dot: f64 = q_row
                                .iter()
                                .zip(k_row)
                                .map(|(&qv, &kv_e)| f64::from(decode(qv)) * f64::from(decode(kv_e)))
                                .sum();
                            let sc = dot * f64::from(spec.scale);
                            peak = peak.max(sc);
                            scores.push(sc);
                        }
                        let mut denom = 0.0f64;
                        let mut acc = vec![0.0f64; d];
                        for (pos, &sc) in scores.iter().enumerate() {
                            if sc == f64::NEG_INFINITY {
                                continue;
                            }
                            let w = (sc - peak).exp();
                            denom += w;
                            let v_row =
                                &spec.v[(kv * spec.cap + pos) * d..(kv * spec.cap + pos + 1) * d];
                            for (dst, &ve) in acc.iter_mut().zip(v_row) {
                                *dst += w * f64::from(decode(ve));
                            }
                        }
                        let out_row = &actual[(r * spec.hq + h) * d..(r * spec.hq + h + 1) * d];
                        for (&got, &sum) in out_row.iter().zip(&acc) {
                            let expected = (sum / denom) as f32;
                            worst = worst.max((decode(got) - expected).abs());
                        }
                    }
                }
                worst
            };
        let fill_q = |rows: usize| -> Vec<bf16> {
            let mut q = vec![encode(0.0); rows * hq * d];
            for r in 0..rows {
                for h in 0..hq {
                    for c in 0..d {
                        let x = (((r * 7 + h * 13 + c * 17) % 29) as f32 - 14.0) * 0.03;
                        q[(r * hq + h) * d + c] = encode(x);
                    }
                }
            }
            q
        };
        let fill_kv = |cap: usize| -> (Vec<bf16>, Vec<bf16>) {
            let mut k = vec![encode(0.0); hkv * cap * d];
            let mut v = vec![encode(0.0); hkv * cap * d];
            for kv in 0..hkv {
                for pos in 0..cap {
                    for c in 0..d {
                        let kv_val = (((kv * 11 + pos * 19 + c * 23) % 31) as f32 - 15.0) * 0.03;
                        let vv_val = (((kv * 5 + pos * 29 + c * 7) % 37) as f32 - 18.0) * 0.05;
                        k[(kv * cap + pos) * d + c] = encode(kv_val);
                        v[(kv * cap + pos) * d + c] = encode(vv_val);
                    }
                }
            }
            (k, v)
        };

        // 1 & 2. Causal full & bidirectional (rows=33 > 16 bypasses split) + mask control.
        let (rows, start, cap) = (33usize, 7usize, 64usize);
        let ws = Flash::workspace(&s, rows, hq, d, cap)?;
        ensure!(ws > 0, "d512 workspace must be positive");
        let mut flash = Flash::new_with_score(
            s.clone(),
            rows,
            hq,
            hkv,
            d,
            Score::from_tokens(scale, None)?,
            cap,
        )?;
        assert_eq!(flash.shared, d512_dynamic_shared_bytes(sm));
        let mut q_host = fill_q(rows);
        let (mut k_host, mut v_host) = fill_kv(cap);
        for c in 0..64 {
            q_host[c] = encode(2.0);
            k_host[30 * d + c] = encode(2.0);
        }
        v_host[30 * d..31 * d].fill(encode(8.0));
        let q_dev = s.clone_htod(&q_host)?;
        let k_dev = s.clone_htod(&k_host)?;
        let v_dev = s.clone_htod(&v_host)?;
        for causal in [true, false] {
            let st = if causal { start } else { 0 };
            let keys = if causal { start + rows } else { rows };
            let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
            flash.run_masked(Query {
                q: &q_dev,
                q_row_stride: hq * d,
                k: &k_dev,
                v: &v_dev,
                out: &mut out,
                shape: Shape {
                    rows,
                    start: st,
                    q_heads: hq,
                    kv_heads: hkv,
                    capacity: cap,
                    head_dim: d,
                    causal,
                    window_left: None,
                },
                keys,
                prefix: None,
                image_blocks: None,
            })?;
            let got = s.clone_dtoh(&out)?;
            let spec = RefSpec {
                q: &q_host,
                k: &k_host,
                v: &v_host,
                rows,
                keys,
                cap,
                hq,
                hkv,
                scale,
            };
            let err = max_err(&got, &spec, &|r, pos| !causal || pos <= st + r);
            ensure!(err <= tol, "d512 causal={causal} err={err}");
            if !causal {
                let wrong_err = max_err(&got, &spec, &|r, pos| pos <= r);
                ensure!(
                    wrong_err > tol,
                    "d512 bidirectional negative control did not fire: err={wrong_err}"
                );
            }
        }

        // 3. Split partial + merge path (rows=7 <= 16, capacity=256 forces parts > 1 with populated & empty partitions).
        let (rows_s, start_s, cap_s) = (7usize, 140usize, 256usize);
        let mut flash_split = Flash::new_with_score(
            s.clone(),
            rows_s,
            hq,
            hkv,
            d,
            Score::from_tokens(scale, None)?,
            cap_s,
        )?;
        assert_eq!(flash_split.shared, d512_dynamic_shared_bytes(sm));
        ensure!(
            flash_split
                .split
                .as_ref()
                .is_some_and(|sp| sp.parts > 1 && sp.shared == d512_dynamic_shared_bytes(sm)),
            "expected split D512 parts > 1 with architecture-specific shared memory"
        );
        let q_s = fill_q(rows_s);
        let (k_s, v_s) = fill_kv(cap_s);
        let q_s_dev = s.clone_htod(&q_s)?;
        let k_s_dev = s.clone_htod(&k_s)?;
        let v_s_dev = s.clone_htod(&v_s)?;
        let mut out_s = s.alloc_zeros::<bf16>(rows_s * hq * d)?;
        flash_split.run(
            &q_s_dev,
            hq * d,
            &k_s_dev,
            &v_s_dev,
            &mut out_s,
            Shape {
                rows: rows_s,
                start: start_s,
                q_heads: hq,
                kv_heads: hkv,
                capacity: cap_s,
                head_dim: d,
                causal: true,
                window_left: None,
            },
        )?;
        let got_s = s.clone_dtoh(&out_s)?;
        let spec_s = RefSpec {
            q: &q_s,
            k: &k_s,
            v: &v_s,
            rows: rows_s,
            keys: start_s + rows_s,
            cap: cap_s,
            hq,
            hkv,
            scale,
        };
        let err_s = max_err(&got_s, &spec_s, &|r, pos| pos <= start_s + r);
        ensure!(err_s <= tol, "d512 split partial+merge err={err_s}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn masked_f32_attention_keeps_tile_and_window_bounds_gpu() -> Result<()> {
        use crate::backend::cuda::contracts::{TensorMut, view};
        let device = crate::backend::cuda::Device::new(0)?;
        let s = &device.stream;
        let blas = cudarc::cublas::CudaBlas::new(s.clone())?;
        let geometry = [1, 129, 131, 4, 4];
        let op = F32Attention::new(s.clone(), geometry, F32Attention::required_bytes(geometry)?)?;
        assert_eq!(op.tile(), 128);
        let q = s.clone_htod(&[1.0f32; 129 * 4])?;
        let mut keys = [0.0f32; 131 * 4];
        keys[130 * 4] = f32::NAN;
        let k = s.clone_htod(&keys)?;
        let values = std::array::from_fn::<_, { 131 * 4 }, _>(|i| (i + 1) as f32);
        let v = s.clone_htod(&values)?;
        let out = s.clone_htod(&[-1.0f32; 129 * 4 + 8])?;
        op.run_cublas(
            &blas,
            view(&q, s, 0, [1, 129, 4], [516, 4, 1])?,
            view(&k, s, 0, [1, 131, 4], [524, 4, 1])?,
            view(&v, s, 0, [1, 131, 4], [524, 4, 1])?,
            &mut TensorMut(view(&out, s, 4, [1, 129, 4], [516, 4, 1])?),
            F32Mask {
                causal: true,
                valid_keys: 128,
                query_base: 0,
                window: 1,
            },
        )?;
        let output = s.clone_dtoh(&out)?;
        assert_eq!(&output[4..516], &values[..512]);
        assert!(output[516..520].iter().all(|v| v.is_nan()));
        assert_eq!(output[..4], [-1.0; 4]);
        assert_eq!(output[520..], [-1.0; 4]);
        Ok(())
    }

    #[test]
    fn unit_window_excludes_first_expired_key() {
        assert!(Score::from_tokens(1.0, Some(0)).is_err());
        for tokens in [1usize, 512, 1024] {
            let score = Score::from_tokens(1.0, Some(tokens)).unwrap();
            let left = score.window_left.unwrap();
            for query in [0usize, tokens - 1, tokens, tokens + 1, 4095] {
                for key in 0..=query {
                    assert_eq!(key >= query.saturating_sub(left), key + tokens > query);
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn d128_single_pv_sm86_pipelined_sass_and_occupancy() -> Result<()> {
        let Some(bytes) = super::super::cubin::bytes("attention_native", 86) else {
            return Ok(());
        };
        let cuobjdump = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
        let path = std::env::temp_dir().join(format!(
            "attention-native-sm86-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).context("write attention_native sm_86 cubin")?;
        let sass_out = std::process::Command::new(&cuobjdump)
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let res_out = std::process::Command::new(&cuobjdump)
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let _ = std::fs::remove_file(&path);
        ensure!(
            sass_out.status.success(),
            "cuobjdump -sass sm_86 failed: {}",
            String::from_utf8_lossy(&sass_out.stderr)
        );
        ensure!(
            res_out.status.success(),
            "cuobjdump -res-usage sm_86 failed: {}",
            String::from_utf8_lossy(&res_out.stderr)
        );
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        let res = String::from_utf8_lossy(&res_out.stdout);
        let parse_field = |line: &str, key: &str| -> Option<usize> {
            let start = line.find(key)? + key.len();
            let digits: String = line[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse().ok()
        };
        let symbol = "attention_prefill_d128_bidirectional_single_pv";
        let marker = format!("Function : {symbol}\n");
        let pos = sass
            .find(&marker)
            .with_context(|| format!("sm_86 missing {symbol}"))?;
        let rest = &sass[pos + marker.len()..];
        let end = rest.find("Function :").unwrap_or(rest.len());
        let body = &rest[..end];
        let res_marker = format!("Function {symbol}:");
        let res_line = res
            .lines()
            .skip_while(|line| !line.contains(&res_marker))
            .nth(1)
            .with_context(|| format!("sm_86 missing res-usage for {symbol}"))?;
        let reg = parse_field(res_line, "REG:").context("sm_86 REG missing")?;
        let stack = parse_field(res_line, "STACK:").context("sm_86 STACK missing")?;
        let local = parse_field(res_line, "LOCAL:").context("sm_86 LOCAL missing")?;
        let shared = parse_field(res_line, "SHARED:").context("sm_86 SHARED missing")?;
        let ops: Vec<&str> = body
            .split_whitespace()
            .map(|w| w.trim_end_matches(';'))
            .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            .collect();
        let hmma = ops
            .iter()
            .filter(|op| op.starts_with("HMMA.16816."))
            .count();
        let ldsm = ops.iter().filter(|op| op.starts_with("LDSM.")).count();
        let spills = ops
            .iter()
            .filter(|op| {
                **op == "STL" || op.starts_with("STL.") || **op == "LDL" || op.starts_with("LDL.")
            })
            .count();
        let reg_per_warp = (reg * 32).div_ceil(256) * 256;
        let ctas_reg = 16_384 / reg_per_warp;
        let smem_cta = (49_152 + shared).div_ceil(1024) * 1024;
        let ctas_smem = 102_400 / smem_cta;
        let ctas = ctas_reg.min(ctas_smem).min(12);
        println!(
            "ATTN_SM86_SASS {symbol} REG={reg} CTAS={ctas} HMMA={hmma} LDSM={ldsm} STACK={stack} LOCAL={local} SHARED={shared} SPILLS={spills}"
        );
        ensure!(
            hmma == 256
                && ldsm == 144
                && stack == 0
                && local == 0
                && spills == 0
                && reg <= 168
                && ctas >= 2,
            "sm_86 {symbol} REG={reg} CTAS={ctas} HMMA={hmma} LDSM={ldsm} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        Ok(())
    }

    #[test]
    fn native_d128_admits_integral_gqa() {
        for (heads, kv_heads) in [
            (16, 2),
            (16, 8),
            (12, 12),
            (32, 4),
            (56, 56),
            (32, 8),
            (64, 8),
            (56, 8),
        ] {
            assert!(
                native_d128(heads, kv_heads, 128),
                "D128 GQA {heads}/{kv_heads} must be native"
            );
        }
        assert!(!native_d128(56, 8, 256), "wrong head_dim");
        assert!(!native_d128(56, 8, 72), "wrong head_dim");
        assert!(!native_d128(10, 4, 128), "non-integral GQA");
        assert!(!native_d128(56, 0, 128), "zero kv heads");
        assert!(!native_d128(7, 8, 128), "more kv than q heads");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn d64_d72_d128_prefix_sm75_are_hmma1688_and_spill_free() -> Result<()> {
        let Some(bytes) = super::super::cubin::bytes("attention_native", 75) else {
            return Ok(());
        };
        let cuobjdump = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
        let path = std::env::temp_dir().join(format!(
            "attention-native-d64-d72-d128-prefix-sm75-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).context("write attention_native sm_75 cubin")?;
        let sass_out = std::process::Command::new(&cuobjdump)
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let res_out = std::process::Command::new(&cuobjdump)
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let _ = std::fs::remove_file(&path);
        ensure!(
            sass_out.status.success(),
            "cuobjdump -sass sm_75 failed: {}",
            String::from_utf8_lossy(&sass_out.stderr)
        );
        ensure!(
            res_out.status.success(),
            "cuobjdump -res-usage sm_75 failed: {}",
            String::from_utf8_lossy(&res_out.stderr)
        );
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        let res = String::from_utf8_lossy(&res_out.stdout);
        let parse_field = |line: &str, key: &str| -> Option<usize> {
            let start = line.find(key)? + key.len();
            let digits: String = line[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse().ok()
        };
        for (symbol, min_hmma, min_ldsm) in [
            ("attention_prefill_d64_bidirectional", 192usize, 32usize),
            ("attention_prefill_d72_bidirectional", 384usize, 64usize),
            ("attention_prefill_d128_prefix", 384usize, 64usize),
        ] {
            let marker = format!("Function : {symbol}\n");
            let pos = sass
                .find(&marker)
                .with_context(|| format!("sm_75 missing {symbol}"))?;
            let rest = &sass[pos + marker.len()..];
            let end = rest.find("Function :").unwrap_or(rest.len());
            let body = &rest[..end];
            let res_marker = format!("Function {symbol}:");
            let res_line = res
                .lines()
                .skip_while(|line| !line.contains(&res_marker))
                .nth(1)
                .with_context(|| format!("sm_75 missing res-usage for {symbol}"))?;
            let reg = parse_field(res_line, "REG:")
                .with_context(|| format!("sm_75 {symbol} REG missing in {res_line}"))?;
            let stack = parse_field(res_line, "STACK:")
                .with_context(|| format!("sm_75 {symbol} STACK missing in {res_line}"))?;
            let local = parse_field(res_line, "LOCAL:")
                .with_context(|| format!("sm_75 {symbol} LOCAL missing in {res_line}"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let hmma = ops.iter().filter(|op| op.starts_with("HMMA.1688.")).count();
            let ldsm = ops.iter().filter(|op| op.starts_with("LDSM.")).count();
            let bar = ops.iter().filter(|op| op.starts_with("BAR.")).count();
            let spills = ops
                .iter()
                .filter(|op| {
                    **op == "STL"
                        || op.starts_with("STL.")
                        || **op == "LDL"
                        || op.starts_with("LDL.")
                })
                .count();
            println!(
                "ATTN_SM75_UNIT_A_SASS {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                hmma >= min_hmma
                    && ldsm >= min_ldsm
                    && bar >= 1
                    && (16..=255).contains(&reg)
                    && stack == 0
                    && local == 0
                    && spills == 0,
                "sm_75 {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn d64_d72_d128_prefix_sm75_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        let s = ctx.new_stream()?;
        let fp16 = super::super::cubin::capability(&ctx)? < 80;
        let encode = |x: f32| {
            if fp16 {
                bf16::from_bits(half::f16::from_f32(x).to_bits())
            } else {
                bf16::from_f32(x)
            }
        };
        let decode = |v: bf16| {
            if fp16 {
                half::f16::from_bits(v.to_bits()).to_f32()
            } else {
                v.to_f32()
            }
        };
        let tol = 0.035f32;
        struct RefSpec<'a> {
            q: &'a [bf16],
            k: &'a [bf16],
            v: &'a [bf16],
            rows: usize,
            keys: usize,
            cap: usize,
            hq: usize,
            hkv: usize,
            d: usize,
            scale: f32,
        }
        let max_err =
            |actual: &[bf16], spec: &RefSpec<'_>, visible: &dyn Fn(usize, usize) -> bool| {
                let group = spec.hq / spec.hkv;
                let d = spec.d;
                let mut worst = 0.0f32;
                for r in 0..spec.rows {
                    for h in 0..spec.hq {
                        let kv = h / group;
                        let q_row = &spec.q[(r * spec.hq + h) * d..(r * spec.hq + h + 1) * d];
                        let mut scores = Vec::with_capacity(spec.keys);
                        let mut peak = f64::NEG_INFINITY;
                        for pos in 0..spec.keys {
                            if !visible(r, pos) {
                                scores.push(f64::NEG_INFINITY);
                                continue;
                            }
                            let k_row =
                                &spec.k[(kv * spec.cap + pos) * d..(kv * spec.cap + pos + 1) * d];
                            let dot: f64 = q_row
                                .iter()
                                .zip(k_row)
                                .map(|(&qv, &kv_e)| f64::from(decode(qv)) * f64::from(decode(kv_e)))
                                .sum();
                            let sc = dot * f64::from(spec.scale);
                            peak = peak.max(sc);
                            scores.push(sc);
                        }
                        let mut denom = 0.0f64;
                        let mut acc = vec![0.0f64; d];
                        for (pos, &sc) in scores.iter().enumerate() {
                            if sc == f64::NEG_INFINITY {
                                continue;
                            }
                            let w = (sc - peak).exp();
                            denom += w;
                            let v_row =
                                &spec.v[(kv * spec.cap + pos) * d..(kv * spec.cap + pos + 1) * d];
                            for (dst, &ve) in acc.iter_mut().zip(v_row) {
                                *dst += w * f64::from(decode(ve));
                            }
                        }
                        let out_row = &actual[(r * spec.hq + h) * d..(r * spec.hq + h + 1) * d];
                        for (&got, &sum) in out_row.iter().zip(&acc) {
                            let expected = (sum / denom) as f32;
                            worst = worst.max((decode(got) - expected).abs());
                        }
                    }
                }
                worst
            };
        let fill_q = |rows: usize, hq: usize, d: usize| -> Vec<bf16> {
            let mut q = vec![encode(0.0); rows * hq * d];
            for r in 0..rows {
                for h in 0..hq {
                    for c in 0..d {
                        let x = (((r * 7 + h * 13 + c * 17) % 29) as f32 - 14.0) * 0.05;
                        q[(r * hq + h) * d + c] = encode(x);
                    }
                }
            }
            q
        };
        let fill_kv = |hkv: usize, cap: usize, d: usize| -> (Vec<bf16>, Vec<bf16>) {
            let mut k = vec![encode(0.0); hkv * cap * d];
            let mut v = vec![encode(0.0); hkv * cap * d];
            for kv in 0..hkv {
                for pos in 0..cap {
                    for c in 0..d {
                        let kv_val = (((kv * 11 + pos * 19 + c * 23) % 31) as f32 - 15.0) * 0.05;
                        let vv_val = (((kv * 5 + pos * 29 + c * 7) % 37) as f32 - 18.0) * 0.06;
                        k[(kv * cap + pos) * d + c] = encode(kv_val);
                        v[(kv * cap + pos) * d + c] = encode(vv_val);
                    }
                }
            }
            (k, v)
        };

        // 1 & 2. D64 bidirectional (4H/4KV) and D72 bidirectional (16H/16KV Qwen-VL shape).
        for (d, hq, scale) in [
            (64usize, 4usize, 0.125f32),
            (72usize, 16usize, 1.0 / 72.0f32.sqrt()),
        ] {
            let cap = 70usize;
            let mut flash = Flash::new_with_score(
                s.clone(),
                cap,
                hq,
                hq,
                d,
                Score::from_tokens(scale, None)?,
                cap,
            )?;
            let (k_host, v_host) = fill_kv(hq, cap, d);
            let k_dev = s.clone_htod(&k_host)?;
            let v_dev = s.clone_htod(&v_host)?;
            for rows in [31usize, 65] {
                let q_host = fill_q(rows, hq, d);
                let q_dev = s.clone_htod(&q_host)?;
                let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
                flash.run_masked(Query {
                    q: &q_dev,
                    q_row_stride: hq * d,
                    k: &k_dev,
                    v: &v_dev,
                    out: &mut out,
                    shape: Shape {
                        rows,
                        start: 0,
                        q_heads: hq,
                        kv_heads: hq,
                        capacity: cap,
                        head_dim: d,
                        causal: false,
                        window_left: None,
                    },
                    keys: rows,
                    prefix: None,
                    image_blocks: None,
                })?;
                let got = s.clone_dtoh(&out)?;
                let spec = RefSpec {
                    q: &q_host,
                    k: &k_host,
                    v: &v_host,
                    rows,
                    keys: rows,
                    cap,
                    hq,
                    hkv: hq,
                    d,
                    scale,
                };
                let err = max_err(&got, &spec, &|_, _| true);
                ensure!(err <= tol, "d{d} bidirectional rows={rows} err={err}");
            }
        }

        // 3. D128 prefix-LM (8H/2KV, prefix=25, rows=65) + shrunk-prefix negative control.
        let (d, hq, hkv, rows, cap, prefix) = (128usize, 8usize, 2usize, 65usize, 96usize, 25usize);
        let scale = std::f32::consts::FRAC_1_SQRT_2 / 8.0;
        let mut flash_prefix = Flash::new(s.clone(), cap, hq, hkv, d)?;
        let mut q_host = fill_q(rows, hq, d);
        let (mut k_host, mut v_host) = fill_kv(hkv, cap, d);
        for c in 0..32 {
            q_host[c] = encode(2.0);
            k_host[20 * d + c] = encode(2.0);
        }
        v_host[20 * d..21 * d].fill(encode(8.0));
        let q_dev = s.clone_htod(&q_host)?;
        let k_dev = s.clone_htod(&k_host)?;
        let v_dev = s.clone_htod(&v_host)?;
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        flash_prefix.run_masked(Query {
            q: &q_dev,
            q_row_stride: hq * d,
            k: &k_dev,
            v: &v_dev,
            out: &mut out,
            shape: Shape {
                rows,
                start: 0,
                q_heads: hq,
                kv_heads: hkv,
                capacity: cap,
                head_dim: d,
                causal: false,
                window_left: None,
            },
            keys: rows,
            prefix: Some(prefix),
            image_blocks: None,
        })?;
        let got = s.clone_dtoh(&out)?;
        let spec = RefSpec {
            q: &q_host,
            k: &k_host,
            v: &v_host,
            rows,
            keys: rows,
            cap,
            hq,
            hkv,
            d,
            scale,
        };
        let err = max_err(&got, &spec, &|r, pos| pos < prefix || pos <= r);
        ensure!(err <= tol, "d128 prefix={prefix} err={err}");
        let wrong_err = max_err(&got, &spec, &|r, pos| pos < 12 || pos <= r);
        ensure!(
            wrong_err > tol,
            "d128 prefix negative control did not fire: err={wrong_err}"
        );
        Ok(())
    }

    #[test]
    fn native_prefill_parameter_layout() {
        assert_eq!(std::mem::size_of::<Attention>(), 72);
        assert_eq!(std::mem::offset_of!(Attention, position), 64);
        assert_eq!(std::mem::align_of::<Attention>(), 8);
        assert_eq!(std::mem::offset_of!(Attention, rows), 40);
        assert_eq!(std::mem::offset_of!(Attention, q_stride), 48);
        assert_eq!(std::mem::offset_of!(Attention, start), 60);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn qwen_causal_d256_prompt_storage_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        let s = ctx.new_stream()?;
        let sm = super::super::cubin::capability(&ctx)?;
        let optin = super::super::optin_shared_bytes(&ctx)?;
        let fp16 = sm < 80;
        let word = |x: f32| {
            if fp16 {
                bf16::from_bits(half::f16::from_f32(x).to_bits())
            } else {
                bf16::from_f32(x)
            }
        };
        let (hq, hkv, d, prefix, cap) = (16usize, 4usize, 256usize, 7usize, 96usize);
        let mut flash = Flash::new(s.clone(), 65, hq, hkv, d)?;
        let expected_shared = sm80_164k_plan(sm, d, optin)
            .map_or(if fp16 { 65536 } else { 98304 }, |(_, shared, _)| shared);
        assert_eq!(flash.shared, expected_shared);
        let mut keys = vec![word(0.0); hkv * cap * d];
        let mut values = vec![word(0.0); hkv * cap * d];
        for group in 0..hkv {
            keys[group * cap * d] = word(16.0);
            for pos in 0..cap {
                values[(group * cap + pos) * d..(group * cap + pos + 1) * d]
                    .fill(word(group as f32 + if pos == 0 { 8.0 } else { 0.0 }));
            }
        }
        let k = s.clone_htod(&keys)?;
        let v = s.clone_htod(&values)?;
        for rows in [1, 31, 32, 33, 65] {
            let mut q = vec![word(0.0); rows * hq * d];
            for (i, x) in q.chunks_mut(d).enumerate() {
                x[0] = word(if i % 2 == 1 { 16.0 } else { 0.0 });
            }
            let q = s.clone_htod(&q)?;
            let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
            flash.run(
                &q,
                hq * d,
                &k,
                &v,
                &mut out,
                Shape {
                    rows,
                    start: prefix,
                    q_heads: hq,
                    kv_heads: hkv,
                    capacity: cap,
                    head_dim: d,
                    causal: true,
                    window_left: None,
                },
            )?;
            for (i, row) in s.clone_dtoh(&out)?.chunks(d).enumerate() {
                let head = i % hq;
                let boost = if head % 2 == 1 { 16.0f32.exp() } else { 1.0 };
                let expected =
                    (head / (hq / hkv)) as f32 + 8.0 * boost / (boost + (prefix + i / hq) as f32);
                ensure!(
                    row.iter().all(|v| {
                        let x = if fp16 {
                            half::f16::from_bits(v.to_bits()).to_f32()
                        } else {
                            v.to_f32()
                        };
                        (x - expected).abs() <= 0.033
                    }),
                    "causal D256 mismatch at row/head {i} of {rows}"
                );
            }
            if rows == 65 {
                let one = s.clone_dtod(&q.slice((rows - 1) * hq * d..rows * hq * d))?;
                let mut tail = s.alloc_zeros::<bf16>(hq * d)?;
                flash.run(
                    &one,
                    hq * d,
                    &k,
                    &v,
                    &mut tail,
                    Shape {
                        rows: 1,
                        start: prefix + rows - 1,
                        q_heads: hq,
                        kv_heads: hkv,
                        capacity: cap,
                        head_dim: d,
                        causal: true,
                        window_left: None,
                    },
                )?;
                assert_eq!(
                    s.clone_dtoh(&tail)?,
                    s.clone_dtoh(&out.slice((rows - 1) * hq * d..rows * hq * d))?
                );
            }
        }
        Ok(())
    }

    #[test]
    fn d256_dynamic_shared_bytes_fits_turing_and_preserves_ampere_plus() {
        assert_eq!(d256_dynamic_shared_bytes(75), 65_536);
        for sm in [80, 86, 89, 90, 120] {
            assert_eq!(d256_dynamic_shared_bytes(sm), 98_304);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn d256_sm75_all_prefill_modes_are_hmma1688_and_spill_free() -> Result<()> {
        let Some(bytes) = super::super::cubin::bytes("attention_native", 75) else {
            return Ok(());
        };
        let cuobjdump = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
        let path = std::env::temp_dir().join(format!(
            "attention-native-d256-sm75-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).context("write attention_native sm_75 cubin")?;
        let sass_out = std::process::Command::new(&cuobjdump)
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let res_out = std::process::Command::new(&cuobjdump)
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let _ = std::fs::remove_file(&path);
        ensure!(
            sass_out.status.success(),
            "cuobjdump -sass sm_75 failed: {}",
            String::from_utf8_lossy(&sass_out.stderr)
        );
        ensure!(
            res_out.status.success(),
            "cuobjdump -res-usage sm_75 failed: {}",
            String::from_utf8_lossy(&res_out.stderr)
        );
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        let res = String::from_utf8_lossy(&res_out.stdout);
        let parse_field = |line: &str, key: &str| -> Option<usize> {
            let start = line.find(key)? + key.len();
            let digits: String = line[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse().ok()
        };
        for symbol in [
            "attention_prefill_d256",
            "attention_prefill_d256_bidirectional",
            "attention_prefill_d256_symmetric",
            "attention_prefill_d256_bidirectional_scored",
            "attention_prefill_d256_scored",
            "attention_prefill_d256_blocks",
            "attention_prefill_d256_window",
        ] {
            let marker = format!("Function : {symbol}\n");
            let pos = sass
                .find(&marker)
                .with_context(|| format!("sm_75 missing {symbol}"))?;
            let rest = &sass[pos + marker.len()..];
            let end = rest.find("Function :").unwrap_or(rest.len());
            let body = &rest[..end];
            let res_marker = format!("Function {symbol}:");
            let res_line = res
                .lines()
                .skip_while(|line| !line.contains(&res_marker))
                .nth(1)
                .with_context(|| format!("sm_75 missing res-usage for {symbol}"))?;
            let reg = parse_field(res_line, "REG:")
                .with_context(|| format!("sm_75 {symbol} REG missing in {res_line}"))?;
            let stack = parse_field(res_line, "STACK:")
                .with_context(|| format!("sm_75 {symbol} STACK missing in {res_line}"))?;
            let local = parse_field(res_line, "LOCAL:")
                .with_context(|| format!("sm_75 {symbol} LOCAL missing in {res_line}"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let hmma = ops.iter().filter(|op| op.starts_with("HMMA.1688.")).count();
            let ldsm = ops.iter().filter(|op| op.starts_with("LDSM.")).count();
            let bar = ops.iter().filter(|op| op.starts_with("BAR.")).count();
            let traps = ops.iter().filter(|op| **op == "BPT.TRAP").count();
            let spills = ops
                .iter()
                .filter(|op| {
                    **op == "STL"
                        || op.starts_with("STL.")
                        || **op == "LDL"
                        || op.starts_with("LDL.")
                })
                .count();
            println!(
                "ATTN_D256_SM75_SASS {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} TRAP={traps} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                hmma >= 512
                    && ldsm >= 64
                    && bar >= 1
                    && (16..=255).contains(&reg)
                    && stack == 0
                    && local == 0
                    && spills == 0,
                "sm_75 {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} TRAP={traps} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn d256_sm75_all_prefill_modes_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        let s = ctx.new_stream()?;
        let sm = super::super::cubin::capability(&ctx)?;
        let fp16 = sm < 80;
        let encode = |x: f32| {
            if fp16 {
                bf16::from_bits(half::f16::from_f32(x).to_bits())
            } else {
                bf16::from_f32(x)
            }
        };
        let decode = |v: bf16| {
            if fp16 {
                half::f16::from_bits(v.to_bits()).to_f32()
            } else {
                v.to_f32()
            }
        };
        let d = 256usize;
        let tol = 0.035f32;
        struct RefSpec<'a> {
            q: &'a [bf16],
            k: &'a [bf16],
            v: &'a [bf16],
            rows: usize,
            keys: usize,
            cap: usize,
            hq: usize,
            hkv: usize,
            scale: f32,
        }
        let max_err =
            |actual: &[bf16], spec: &RefSpec<'_>, visible: &dyn Fn(usize, usize) -> bool| {
                let group = spec.hq / spec.hkv;
                let mut worst = 0.0f32;
                for r in 0..spec.rows {
                    for h in 0..spec.hq {
                        let kv = h / group;
                        let q_row = &spec.q[(r * spec.hq + h) * d..(r * spec.hq + h + 1) * d];
                        let mut scores = Vec::with_capacity(spec.keys);
                        let mut peak = f64::NEG_INFINITY;
                        for pos in 0..spec.keys {
                            if !visible(r, pos) {
                                scores.push(f64::NEG_INFINITY);
                                continue;
                            }
                            let k_row =
                                &spec.k[(kv * spec.cap + pos) * d..(kv * spec.cap + pos + 1) * d];
                            let dot: f64 = q_row
                                .iter()
                                .zip(k_row)
                                .map(|(&qv, &kv_e)| f64::from(decode(qv)) * f64::from(decode(kv_e)))
                                .sum();
                            let sc = dot * f64::from(spec.scale);
                            peak = peak.max(sc);
                            scores.push(sc);
                        }
                        let mut denom = 0.0f64;
                        let mut acc = vec![0.0f64; d];
                        for (pos, &sc) in scores.iter().enumerate() {
                            if sc == f64::NEG_INFINITY {
                                continue;
                            }
                            let w = (sc - peak).exp();
                            denom += w;
                            let v_row =
                                &spec.v[(kv * spec.cap + pos) * d..(kv * spec.cap + pos + 1) * d];
                            for (dst, &ve) in acc.iter_mut().zip(v_row) {
                                *dst += w * f64::from(decode(ve));
                            }
                        }
                        let out_row = &actual[(r * spec.hq + h) * d..(r * spec.hq + h + 1) * d];
                        for (&got, &sum) in out_row.iter().zip(&acc) {
                            let expected = (sum / denom) as f32;
                            worst = worst.max((decode(got) - expected).abs());
                        }
                    }
                }
                worst
            };
        let fill_q = |rows: usize, hq: usize| -> Vec<bf16> {
            let mut q = vec![encode(0.0); rows * hq * d];
            for r in 0..rows {
                for h in 0..hq {
                    for c in 0..d {
                        let x = (((r * 7 + h * 13 + c * 17) % 29) as f32 - 14.0) * 0.04;
                        q[(r * hq + h) * d + c] = encode(x);
                    }
                }
            }
            q
        };
        let fill_kv = |hkv: usize, cap: usize| -> (Vec<bf16>, Vec<bf16>) {
            let mut k = vec![encode(0.0); hkv * cap * d];
            let mut v = vec![encode(0.0); hkv * cap * d];
            for kv in 0..hkv {
                for pos in 0..cap {
                    for c in 0..d {
                        let kv_val = (((kv * 11 + pos * 19 + c * 23) % 31) as f32 - 15.0) * 0.04;
                        let vv_val = (((kv * 5 + pos * 29 + c * 7) % 37) as f32 - 18.0) * 0.06;
                        k[(kv * cap + pos) * d + c] = encode(kv_val);
                        v[(kv * cap + pos) * d + c] = encode(vv_val);
                    }
                }
            }
            (k, v)
        };

        // 1. Bidirectional fixed scale (Breeze text_full 4H/1KV/D256).
        let (hq, hkv, cap) = (4usize, 1usize, 130usize);
        let mut flash_bidir = Flash::new(s.clone(), cap, hq, hkv, d)?;
        assert_eq!(flash_bidir.shared, d256_dynamic_shared_bytes(sm));
        let (k_host, v_host) = fill_kv(hkv, cap);
        let k_dev = s.clone_htod(&k_host)?;
        let v_dev = s.clone_htod(&v_host)?;
        for rows in [1usize, 31, 64, 65, 130] {
            let q_host = fill_q(rows, hq);
            let q_dev = s.clone_htod(&q_host)?;
            let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
            flash_bidir.run_masked(Query {
                q: &q_dev,
                q_row_stride: hq * d,
                k: &k_dev,
                v: &v_dev,
                out: &mut out,
                shape: Shape {
                    rows,
                    start: 0,
                    q_heads: hq,
                    kv_heads: hkv,
                    capacity: cap,
                    head_dim: d,
                    causal: false,
                    window_left: None,
                },
                keys: rows,
                prefix: None,
                image_blocks: None,
            })?;
            let got = s.clone_dtoh(&out)?;
            let spec = RefSpec {
                q: &q_host,
                k: &k_host,
                v: &v_host,
                rows,
                keys: rows,
                cap,
                hq,
                hkv,
                scale: 0.0625,
            };
            let err = max_err(&got, &spec, &|_, _| true);
            ensure!(err <= tol, "d256 bidirectional rows={rows} err={err}");
        }

        // 2. Symmetric sliding window (Breeze text_slide) + discriminating right-radius control.
        for (rows, wl, wr, check_control) in
            [(65usize, 13usize, 17usize, true), (130, 255, 256, false)]
        {
            let mut flash_sym = Flash::new_with_score(
                s.clone(),
                rows,
                hq,
                hkv,
                d,
                Score {
                    scale: 0.0625,
                    window_left: Some(wl),
                    window_right: Some(wr),
                },
                cap,
            )?;
            assert_eq!(flash_sym.shared, d256_dynamic_shared_bytes(sm));
            let mut q_host = fill_q(rows, hq);
            let (mut k_sym, mut v_sym) = fill_kv(hkv, cap);
            if check_control {
                for c in 0..32 {
                    q_host[c] = encode(2.0);
                    k_sym[wr * d + c] = encode(2.0);
                }
                v_sym[wr * d..(wr + 1) * d].fill(encode(8.0));
            }
            let q_dev = s.clone_htod(&q_host)?;
            let k_sym_dev = s.clone_htod(&k_sym)?;
            let v_sym_dev = s.clone_htod(&v_sym)?;
            let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
            flash_sym.run_masked(Query {
                q: &q_dev,
                q_row_stride: hq * d,
                k: &k_sym_dev,
                v: &v_sym_dev,
                out: &mut out,
                shape: Shape {
                    rows,
                    start: 0,
                    q_heads: hq,
                    kv_heads: hkv,
                    capacity: cap,
                    head_dim: d,
                    causal: false,
                    window_left: Some(wl),
                },
                keys: rows,
                prefix: None,
                image_blocks: None,
            })?;
            let got = s.clone_dtoh(&out)?;
            let spec = RefSpec {
                q: &q_host,
                k: &k_sym,
                v: &v_sym,
                rows,
                keys: rows,
                cap,
                hq,
                hkv,
                scale: 0.0625,
            };
            let err = max_err(&got, &spec, &|r, pos| {
                pos >= r.saturating_sub(wl) && pos <= r + wr
            });
            ensure!(
                err <= tol,
                "d256 symmetric ({wl},{wr}) rows={rows} err={err}"
            );
            if check_control {
                let wrong_err = max_err(&got, &spec, &|r, pos| {
                    pos >= r.saturating_sub(wl) && pos <= r + (wr - 1)
                });
                ensure!(
                    wrong_err > tol,
                    "d256 symmetric negative control did not fire: err={wrong_err}"
                );
            }
        }

        // 3 & 4. Explicit-scale bidirectional_scored and causal scored (8H/2KV, scale=0.25).
        let (hq2, hkv2, cap2, start2, scale2) = (8usize, 2usize, 96usize, 7usize, 0.25f32);
        let (k2_host, v2_host) = fill_kv(hkv2, cap2);
        let k2_dev = s.clone_htod(&k2_host)?;
        let v2_dev = s.clone_htod(&v2_host)?;
        let mut flash_scored = Flash::new_with_score(
            s.clone(),
            65,
            hq2,
            hkv2,
            d,
            Score::from_tokens(scale2, None)?,
            cap2,
        )?;
        assert_eq!(flash_scored.shared, d256_dynamic_shared_bytes(sm));
        for rows in [31usize, 65] {
            let q2_host = fill_q(rows, hq2);
            let q2_dev = s.clone_htod(&q2_host)?;
            for causal in [false, true] {
                let keys = if causal { start2 + rows } else { rows };
                let start = if causal { start2 } else { 0 };
                let mut out = s.alloc_zeros::<bf16>(rows * hq2 * d)?;
                flash_scored.run_masked(Query {
                    q: &q2_dev,
                    q_row_stride: hq2 * d,
                    k: &k2_dev,
                    v: &v2_dev,
                    out: &mut out,
                    shape: Shape {
                        rows,
                        start,
                        q_heads: hq2,
                        kv_heads: hkv2,
                        capacity: cap2,
                        head_dim: d,
                        causal,
                        window_left: None,
                    },
                    keys,
                    prefix: None,
                    image_blocks: None,
                })?;
                let got = s.clone_dtoh(&out)?;
                let spec = RefSpec {
                    q: &q2_host,
                    k: &k2_host,
                    v: &v2_host,
                    rows,
                    keys,
                    cap: cap2,
                    hq: hq2,
                    hkv: hkv2,
                    scale: scale2,
                };
                let err = max_err(&got, &spec, &|r, pos| !causal || pos <= start + r);
                ensure!(
                    err <= tol,
                    "d256 scored causal={causal} rows={rows} err={err}"
                );
            }
        }

        // 5. Causal sliding window (window_left = 19, scale = 0.25).
        let wl_causal = 19usize;
        let mut flash_win = Flash::new_with_score(
            s.clone(),
            65,
            hq2,
            hkv2,
            d,
            Score {
                scale: scale2,
                window_left: Some(wl_causal),
                window_right: None,
            },
            cap2,
        )?;
        assert_eq!(flash_win.shared, d256_dynamic_shared_bytes(sm));
        for rows in [31usize, 65] {
            let q2_host = fill_q(rows, hq2);
            let q2_dev = s.clone_htod(&q2_host)?;
            let mut out = s.alloc_zeros::<bf16>(rows * hq2 * d)?;
            flash_win.run(
                &q2_dev,
                hq2 * d,
                &k2_dev,
                &v2_dev,
                &mut out,
                Shape {
                    rows,
                    start: start2,
                    q_heads: hq2,
                    kv_heads: hkv2,
                    capacity: cap2,
                    head_dim: d,
                    causal: true,
                    window_left: Some(wl_causal),
                },
            )?;
            let got = s.clone_dtoh(&out)?;
            let spec = RefSpec {
                q: &q2_host,
                k: &k2_host,
                v: &v2_host,
                rows,
                keys: start2 + rows,
                cap: cap2,
                hq: hq2,
                hkv: hkv2,
                scale: scale2,
            };
            let err = max_err(&got, &spec, &|r, pos| {
                let q_pos = start2 + r;
                pos >= q_pos.saturating_sub(wl_causal) && pos <= q_pos
            });
            ensure!(err <= tol, "d256 window rows={rows} err={err}");
        }

        // 6. Block-causal + window (Gemma4 image_blocks crossing 64-row tile boundary) + control.
        let (rows_b, keys_b, wl_b, origin_b) = (65usize, 70usize, 37usize, 5usize);
        let mut flash_blocks = Flash::new_with_score(
            s.clone(),
            rows_b,
            hq2,
            hkv2,
            d,
            Score {
                scale: scale2,
                window_left: Some(wl_b),
                window_right: None,
            },
            cap2,
        )?;
        assert_eq!(flash_blocks.shared, d256_dynamic_shared_bytes(sm));
        let mut bounds = vec![0u32; (origin_b + rows_b) * 2];
        for r in 0..rows_b {
            let idx = (origin_b + r) * 2;
            let (b_start, b_end) = if (60..65).contains(&r) {
                (origin_b + 60, origin_b + 70)
            } else {
                (origin_b + r, origin_b + r + 1)
            };
            bounds[idx] = b_start as u32;
            bounds[idx + 1] = b_end as u32;
        }
        let bounds_dev = s.clone_htod(&bounds)?;
        let mut q_blk = fill_q(rows_b, hq2);
        let (mut k_blk, mut v_blk) = fill_kv(hkv2, cap2);
        for c in 0..16 {
            q_blk[(60 * hq2) * d + c] = encode(2.0);
            k_blk[64 * d + c] = encode(2.0);
        }
        v_blk[64 * d..65 * d].fill(encode(8.0));
        let q_blk_dev = s.clone_htod(&q_blk)?;
        let k_blk_dev = s.clone_htod(&k_blk)?;
        let v_blk_dev = s.clone_htod(&v_blk)?;
        let mut out_blk = s.alloc_zeros::<bf16>(rows_b * hq2 * d)?;
        flash_blocks.run_masked(Query {
            q: &q_blk_dev,
            q_row_stride: hq2 * d,
            k: &k_blk_dev,
            v: &v_blk_dev,
            out: &mut out_blk,
            shape: Shape {
                rows: rows_b,
                start: 0,
                q_heads: hq2,
                kv_heads: hkv2,
                capacity: cap2,
                head_dim: d,
                causal: true,
                window_left: Some(wl_b),
            },
            keys: keys_b,
            prefix: None,
            image_blocks: Some((&bounds_dev, origin_b)),
        })?;
        let got_blk = s.clone_dtoh(&out_blk)?;
        let spec_blk = RefSpec {
            q: &q_blk,
            k: &k_blk,
            v: &v_blk,
            rows: rows_b,
            keys: keys_b,
            cap: cap2,
            hq: hq2,
            hkv: hkv2,
            scale: scale2,
        };
        let err_blk = max_err(&got_blk, &spec_blk, &|r, pos| {
            let lo = r.saturating_sub(wl_b);
            let hi = (r + 1)
                .max((bounds[(origin_b + r) * 2 + 1] as usize).saturating_sub(origin_b))
                .min(keys_b);
            pos >= lo && pos < hi
        });
        ensure!(err_blk <= tol, "d256 blocks err={err_blk}");
        let wrong_blk = max_err(&got_blk, &spec_blk, &|r, pos| {
            let lo = r.saturating_sub(wl_b);
            pos >= lo && pos <= r
        });
        ensure!(
            wrong_blk > tol,
            "d256 blocks negative control did not fire: err={wrong_blk}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU lease; shared window and explicit score dispatch"]
    fn score_window_binding_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        #[cfg(feature = "cuda")]
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        for (d, hq, hkv, window) in [
            (128, 32, 4, Some(31)),
            (256, 8, 2, Some(31)),
            (512, 8, 2, None),
        ] {
            let case = Case {
                name: "score-binding".into(),
                d,
                hq,
                hkv,
                mode: if window.is_some() { "window" } else { "causal" }.into(),
                seed: 47,
                rows: 3,
                start: 77,
                keys: 80,
                extent: window.unwrap_or(0),
                capacity: 640,
                pitch: hq * d + 128,
                scale: None,
            };
            let values: Vec<_> = (0..hkv * case.capacity * d)
                .map(|i| {
                    let head = i / (case.capacity * d);
                    let key = i / d % case.capacity;
                    bf16::from_f32(
                        ((key * 29 + head * 7 + i % d * 3) % 127) as f32 / 64.0 - 63.0 / 64.0,
                    )
                })
                .collect();
            let mut b = Buffers {
                q: stream.alloc_zeros(case.rows * case.pitch)?,
                k: stream.alloc_zeros(values.len())?,
                v: stream.clone_htod(&values)?,
                out: stream.alloc_zeros(case.rows * hq * d)?,
            };
            let mut op = if d == 128 {
                Flash::new(stream.clone(), case.rows, hq, hkv, d)?
            } else {
                Flash::new_with_score(
                    stream.clone(),
                    case.rows,
                    hq,
                    hkv,
                    d,
                    Score {
                        scale: 1.0,
                        window_left: window,
                        window_right: None,
                    },
                    case.capacity,
                )?
            };
            case.run(&mut op, &mut b)?;
            let actual = stream.clone_dtoh(&b.out)?;
            let expected = uniform_reference(&case, &values);
            ensure!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a.to_f64() - b).abs() <= 0.0078125),
                "shared score/window output differs D={d}"
            );
            let lse = stream.clone_dtoh(&op.lse)?;
            for head in 0..hq {
                for row in 0..case.rows {
                    let count = (0..case.keys)
                        .filter(|&key| visible(&case, row, key))
                        .count();
                    ensure!(
                        (f64::from(lse[head * case.rows + row]) - (count as f64).ln()).abs()
                            <= 5.142_130_660_829_025e-6,
                        "shared score/window LSE differs D={d}"
                    );
                }
            }
            if d == 128 {
                for mode in ["bidirectional", "prefix"] {
                    let mut unbound = case.clone();
                    unbound.mode = mode.into();
                    unbound.extent = 16;
                    ensure!(
                        unbound.run(&mut op, &mut b).is_err(),
                        "unbound D128 Q32/KV4 {mode} mask was accepted"
                    );
                }
                println!("PASS unbound_prefill_masks D=128 heads=32 kv_heads=4 rejected=2");
            }
            let mut position = stream.clone_htod(&[3i32])?;
            for limit in [case.capacity - case.rows, 512] {
                op.bind_position(&position, limit)?;
                case.run(&mut op, &mut b)?;
                stream.synchronize()?;
                #[cfg(feature = "cuda")]
                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
                #[cfg(feature = "rocm")]
                let capture = stream.begin_capture()?;
                case.run(&mut op, &mut b)?;
                #[cfg(feature = "cuda")]
                let graph = stream
                    .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                    .context("position graph missing")?;
                #[cfg(feature = "rocm")]
                let graph = capture.finish()?;
                for start in [3usize, 109, 511, 512, 513, 519, 701] {
                    stream.memcpy_htod(&[start as i32], &mut position)?;
                    graph.launch()?;
                    let actual = stream.clone_dtoh(&b.out)?;
                    let mut dynamic = case.clone();
                    dynamic.start = start.min(limit);
                    dynamic.keys = dynamic.start + case.rows;
                    let expected = uniform_reference(&dynamic, &values);
                    ensure!(
                        actual
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| (a.to_f64() - b).abs() <= 0.0078125),
                        "captured device position differs D={d} start={start} limit={limit}"
                    );
                    case.run(&mut op, &mut b)?;
                    let eager = stream.clone_dtoh(&b.out)?;
                    ensure!(actual == eager, "device-position graph/eager differs D={d}");
                }
            }
            op.position = 0;
            case.run(&mut op, &mut b)?;
            let stale = stream.clone_dtoh(&b.out)?;
            let mut dynamic = case.clone();
            dynamic.start = 512;
            dynamic.keys = 515;
            let expected = uniform_reference(&dynamic, &values);
            ensure!(
                stale
                    .iter()
                    .zip(&expected)
                    .any(|(a, b)| (a.to_f64() - b).abs() > 0.0078125),
                "omitted device-position control was not detected D={d}"
            );
            println!(
                "PASS score_window_binding D={d} heads={hq} kv_heads={hkv} window={window:?} rows=3 device_positions=3,109,511,512,513,519,701 limits=637,512 graph_eager=true stale_position_rejected=true"
            );
        }
        for (mode, rows, keys) in [
            ("bidirectional", 1usize, 2usize),
            ("bidirectional", 1536, 1536),
            ("causal", 1, 2),
        ] {
            for scale in [0.0625f32, 1.0] {
                let case = Case {
                    name: format!("{mode}-score-binding"),
                    d: 256,
                    hq: 24,
                    hkv: 4,
                    mode: mode.into(),
                    seed: 47,
                    rows,
                    start: if mode == "causal" { keys - rows } else { 0 },
                    keys,
                    extent: keys,
                    capacity: keys + 23,
                    pitch: 24 * 256 + 128,
                    scale: Some(scale),
                };
                let mut q = vec![bf16::ZERO; rows * case.pitch];
                for row in 0..rows {
                    for head in 0..case.hq {
                        q[row * case.pitch + head * case.d] = bf16::ONE;
                    }
                }
                let mut k = vec![bf16::ZERO; case.hkv * case.capacity * case.d];
                let mut v = k.clone();
                for head in 0..case.hkv {
                    let last = (head * case.capacity + keys - 1) * case.d;
                    k[last] = bf16::ONE;
                    v[last..last + case.d].fill(bf16::ONE);
                }
                let mut buffers = Buffers {
                    q: stream.clone_htod(&q)?,
                    k: stream.clone_htod(&k)?,
                    v: stream.clone_htod(&v)?,
                    out: stream.alloc_zeros(rows * case.hq * case.d)?,
                };
                let probability = 1.0f64 / (1.0 + (keys - 1) as f64 * (-f64::from(scale)).exp());
                let expected = bf16::from_f64(probability);
                for relative in [-0.0001, 0.0001] {
                    ensure!(
                        bf16::from_f64(probability * (1.0 + relative)) == expected,
                        "score fixture is too close to a BF16 rounding boundary"
                    );
                }
                let mut op = case.binding(&stream)?;
                case.run(&mut op, &mut buffers)?;
                let actual = stream.clone_dtoh(&buffers.out)?;
                ensure!(
                    actual.iter().all(|&value| value == expected),
                    "{mode} score binding differs rows={rows} keys={keys} scale={scale}"
                );
                println!(
                    "PASS {mode}_score_binding D=256 heads=24 kv_heads=4 rows={rows} keys={keys} scale={scale} output_bits={} expected_bits={} relative_rounding_margin=0.0001",
                    actual[0].to_bits(),
                    expected.to_bits()
                );
            }
        }
        ring_decode_cases(&ctx, &stream)?;
        Ok(())
    }

    fn ring_decode_cases(
        ctx: &Arc<crate::backend::gpu::CudaContext>,
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        use super::super::contracts::{Scratch, TensorMut, view};
        use super::super::decode::{RingDecode, RingDecodeInput};
        use crate::backend::gpu::DevicePtr;
        for (heads, kv) in [(1, 1), (16384, 16384)] {
            ensure!(
                RingDecode::new(ctx, heads, kv, 512, 1.0).is_err(),
                "ring decode accepted invalid partial/KV offsets heads={heads} kv={kv}"
            );
        }
        let limits: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/attention_reference.json"
        ))?;
        let bound = &limits["limits"]["e256-unit"];
        let maximum = bound["output_max"]
            .as_f64()
            .context("output bound missing")?;
        let rms = bound["output_rms"].as_f64().context("RMS bound missing")?;
        let lse_max = bound["lse_max"].as_f64().context("LSE bound missing")?;
        let (mut cases, mut defects, mut controls) = (0, 0, 0);
        for kv in [1usize, 2] {
            let op = RingDecode::new(ctx, 8, kv as u32, 512, 1.0)?;
            let bytes = RingDecode::workspace(8, 512)?;
            let mut scratch = s.clone_htod(&vec![0xa5u8; bytes + 256])?;
            let mut position = s.clone_htod(&[0i32])?;
            let qh: Vec<_> = (0..8 * 256)
                .map(|i| {
                    bf16::from_f32(if i % 256 == 0 {
                        1.0 + (i / 256) as f32 / 16.0
                    } else {
                        ((i * 31 % 1009) as f32 - 504.0) / 32768.0
                    })
                })
                .collect();
            let q = s.clone_htod(&qh)?;
            let mut k = s.clone_htod(&vec![bf16::from_f32(-32.0); kv * 512 * 256 + 32])?;
            let mut v = s.clone_htod(&vec![bf16::from_f32(-32.0); kv * 512 * 256 + 32])?;
            let out = s.clone_htod(&vec![bf16::from_f32(-32.0); 8 * 256 + 32])?;
            let lse = s.clone_htod(&[f32::from_bits(0x7fc00001); 16])?;
            let qv = view(&q, s, 0, [1, 8, 256], [2048, 256, 1])?;
            let kv_shape = [kv as u32, 512, 256];
            let kv_stride = [512 * 256, 256, 1];
            let run = || {
                op.run(
                    s,
                    RingDecodeInput {
                        q: qv,
                        k: view(&k, s, 0, kv_shape, kv_stride)?,
                        v: view(&v, s, 0, kv_shape, kv_stride)?,
                        position: view(&position, s, 0, [1], [1])?,
                        out: &mut TensorMut(view(&out, s, 0, [1, 8, 256], [2048, 256, 1])?),
                        lse: &mut TensorMut(view(&lse, s, 0, [8], [1])?),
                        scratch: Scratch {
                            ptr: scratch.device_ptr(s).0,
                            bytes: bytes as u64,
                        },
                    },
                )
            };
            s.synchronize()?;
            #[cfg(feature = "cuda")]
            s.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            #[cfg(feature = "rocm")]
            let capture = s.begin_capture()?;
            let scheduled = run();
            #[cfg(feature = "cuda")]
            let captured = s
                .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                .context("ring decode graph empty")?;
            #[cfg(feature = "rocm")]
            let captured = capture.finish()?;
            scheduled?;
            for seed in [47usize, 71] {
                for p in [0usize, 1, 511, 512, 513, 1024, 8192] {
                    let length = (p + 1).min(512);
                    let first = p + 1 - length;
                    let mut kh = vec![bf16::from_f32(-32.0); k.len()];
                    let mut vh = vec![bf16::from_f32(-32.0); v.len()];
                    for head in 0..kv {
                        for key in first..=p {
                            let base = ((key * 37 + head * 13 + seed) % 1009) as f32 / 128.0
                                - 504.0 / 128.0;
                            for d in 0..256 {
                                let offset = (head * 512 + key % 512) * 256 + d;
                                kh[offset] = bf16::from_f32(if d == 0 {
                                    base
                                } else {
                                    ((key * 256 + d * 41 + head * 7) % 1013) as f32 / 32768.0
                                        - 506.0 / 32768.0
                                });
                                vh[offset] = bf16::from_f32(
                                    base / 8.0
                                        + ((key * 256 + d * 43 + head * 11) % 1019) as f32 / 8192.0
                                        - 509.0 / 8192.0,
                                );
                            }
                        }
                    }
                    let mut expected = vec![0f64; 8 * 256];
                    let mut expected_lse = Vec::new();
                    for head in 0..8 {
                        let kv_head = head / (8 / kv);
                        let scores: Vec<_> = (first..=p)
                            .map(|key| {
                                (0..256)
                                    .map(|d| {
                                        qh[head * 256 + d].to_f64()
                                            * kh[(kv_head * 512 + key % 512) * 256 + d].to_f64()
                                    })
                                    .sum::<f64>()
                            })
                            .collect();
                        let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<_> = scores.iter().map(|x| (x - peak).exp()).collect();
                        let denominator: f64 = weights.iter().sum();
                        expected_lse.push(peak + denominator.ln());
                        for (key, weight) in (first..=p).zip(weights) {
                            for d in 0..256 {
                                expected[head * 256 + d] += weight / denominator
                                    * vh[(kv_head * 512 + key % 512) * 256 + d].to_f64();
                            }
                        }
                    }
                    s.memcpy_htod(&kh, &mut k)?;
                    s.memcpy_htod(&vh, &mut v)?;
                    s.memcpy_htod(&[p as i32], &mut position)?;
                    s.memcpy_htod(&vec![0xa5u8; bytes + 256], &mut scratch)?;
                    captured.launch()?;
                    captured.launch()?;
                    let graph = s.clone_dtoh(&out)?;
                    let graph_lse = s.clone_dtoh(&lse)?;
                    let call = RingDecodeInput {
                        q: qv,
                        k: view(&k, s, 0, kv_shape, kv_stride)?,
                        v: view(&v, s, 0, kv_shape, kv_stride)?,
                        position: view(&position, s, 0, [1], [1])?,
                        out: &mut TensorMut(view(&out, s, 0, [1, 8, 256], [2048, 256, 1])?),
                        lse: &mut TensorMut(view(&lse, s, 0, [8], [1])?),
                        scratch: Scratch {
                            ptr: scratch.device_ptr(s).0,
                            bytes: bytes as u64,
                        },
                    };
                    op.run(s, call)?;
                    let eager = s.clone_dtoh(&out)?;
                    let eager_lse = s.clone_dtoh(&lse)?;
                    ensure!(
                        graph == eager && graph_lse[..8] == eager_lse[..8],
                        "ring decode graph/eager differs"
                    );
                    ensure!(
                        graph[2048..].iter().all(|x| *x == bf16::from_f32(-32.0))
                            && graph_lse[8..].iter().all(|x| x.to_bits() == 0x7fc00001)
                            && s.clone_dtoh(&scratch)?[bytes..].iter().all(|&x| x == 0xa5),
                        "ring decode output/scratch guard changed"
                    );
                    let (max_error, rms_error) = errors(
                        &graph[..2048].iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
                        &expected,
                        false,
                    )?;
                    let (lse_error, _) = errors(
                        &graph_lse[..8]
                            .iter()
                            .map(|&x| f64::from(x))
                            .collect::<Vec<_>>(),
                        &expected_lse,
                        false,
                    )?;
                    let passed = max_error <= maximum && rms_error <= rms && lse_error <= lse_max;
                    defects += usize::from(!passed);
                    println!(
                        "RING_DECODE {} kv={kv} position={p} seed={seed} output_max={max_error:e} output_rms={rms_error:e} lse_max={lse_error:e}",
                        if passed { "PASS" } else { "DEFECT" }
                    );
                    let mut wrong = vh.clone();
                    for head in 0..kv {
                        for slot in 0..512 {
                            for d in 0..256 {
                                wrong[(head * 512 + slot) * 256 + d] =
                                    vh[(head * 512 + (slot + 1) % 512) * 256 + d];
                            }
                        }
                    }
                    s.memcpy_htod(&wrong, &mut v)?;
                    captured.launch()?;
                    let wrong = s.clone_dtoh(&out)?;
                    let (control, _) = errors(
                        &wrong[..2048].iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
                        &expected,
                        false,
                    )?;
                    controls += usize::from(control > maximum);
                    println!(
                        "RING_DECODE_CONTROL kv={kv} position={p} seed={seed} wrong_v_slot_margin={:e}",
                        control / maximum
                    );
                    cases += 1;
                }
            }
        }
        println!(
            "RING_DECODE_RESULT cases={cases} defects={defects} detected_controls={controls} frozen_limits=true"
        );
        ensure!(
            cases == 28 && defects == 0 && controls == 28,
            "ring decode numerics/indexing DEFECT"
        );
        Ok(())
    }
    #[derive(Clone, serde::Deserialize)]
    struct Case {
        name: String,
        d: usize,
        hq: usize,
        hkv: usize,
        mode: String,
        seed: usize,
        rows: usize,
        start: usize,
        keys: usize,
        extent: usize,
        capacity: usize,
        pitch: usize,
        scale: Option<f32>,
    }
    struct Buffers {
        q: CudaSlice<bf16>,
        k: CudaSlice<bf16>,
        v: CudaSlice<bf16>,
        out: CudaSlice<bf16>,
    }
    impl Case {
        fn extended_value(&self, row: usize, head: usize, dimension: usize, kind: u8) -> bf16 {
            let value = match kind {
                b'q' => ((row * 37 + head * 53 + dimension * self.seed + 11) % 1009) as i32 - 504,
                b'k' => {
                    ((row * 17 + head * 41 + dimension * (self.seed + 2) + 23) % 1013) as i32 - 506
                }
                _ => ((row * 29 + head * 67 + dimension * (self.seed + 4) + 7) % 1009) as i32 - 504,
            };
            bf16::from_f32(value as f32 / 512.0)
        }

        fn binding(&self, stream: &Arc<CudaStream>) -> Result<Flash> {
            if let Some(scale) = self.scale {
                Flash::new_with_score(
                    stream.clone(),
                    self.rows,
                    self.hq,
                    self.hkv,
                    self.d,
                    Score {
                        scale,
                        window_left: matches!(self.mode.as_str(), "window" | "symmetric")
                            .then_some(self.extent),
                        window_right: None,
                    },
                    self.capacity,
                )
            } else {
                Flash::new(stream.clone(), self.rows, self.hq, self.hkv, self.d)
            }
        }

        fn pattern(&self, count: usize, seed: usize) -> Vec<bf16> {
            (0..count)
                .map(|i| {
                    bf16::from_f32(
                        ((i * 17 + seed * 31) % 257) as f32 / 64.0 - 2.0
                            + (((i * 29 + seed * 13) % 263) as f32 - 131.0) / 128.0,
                    )
                })
                .collect()
        }
        fn buffers(&self, stream: &Arc<CudaStream>) -> Result<Buffers> {
            let width = self.hq * self.d;
            let mut q = vec![bf16::from_bits(0x7fc1); self.rows * self.pitch];
            for (row, data) in q.chunks_exact_mut(self.pitch).enumerate() {
                for (d, value) in data[..width].iter_mut().enumerate() {
                    if self.scale.is_some() {
                        *value =
                            self.extended_value(self.start + row, d / self.d, d % self.d, b'q');
                        continue;
                    }
                    let i = row * width + d;
                    *value = bf16::from_f32(
                        ((i * 17 + self.seed * 31) % 257) as f32 / 64.0 - 2.0
                            + (((i * 29 + self.seed * 13) % 263) as f32 - 131.0) / 128.0,
                    );
                }
            }
            let q = stream.clone_htod(&q)?;
            let elements = self.hkv * self.capacity * self.d;
            let cache = |kind, seed| {
                if self.scale.is_none() {
                    return self.pattern(elements, seed);
                }
                (0..elements)
                    .map(|i| {
                        let row = i / self.d % self.capacity;
                        if row >= self.keys {
                            bf16::from_bits(0x7fc1)
                        } else {
                            self.extended_value(row, i / (self.capacity * self.d), i % self.d, kind)
                        }
                    })
                    .collect()
            };
            Ok(Buffers {
                q,
                k: stream.clone_htod(&cache(b'k', self.seed + 7))?,
                v: stream.clone_htod(&cache(b'v', self.seed + 19))?,
                out: stream.clone_htod(&vec![bf16::from_bits(0x7fc1); self.rows * width + 32])?,
            })
        }
        fn run(&self, op: &mut Flash, b: &mut Buffers) -> Result<()> {
            op.run_masked(Query {
                q: &b.q,
                q_row_stride: self.pitch,
                k: &b.k,
                v: &b.v,
                out: &mut b.out,
                shape: Shape {
                    rows: self.rows,
                    start: self.start,
                    q_heads: self.hq,
                    kv_heads: self.hkv,
                    capacity: self.capacity,
                    head_dim: self.d,
                    causal: matches!(self.mode.as_str(), "causal" | "window"),
                    window_left: matches!(self.mode.as_str(), "window" | "symmetric")
                        .then_some(self.extent),
                },
                keys: self.keys,
                prefix: (self.mode == "prefix").then_some(self.extent),
                image_blocks: None,
            })
        }
    }
    fn reference_f64(tensors: &safetensors::SafeTensors<'_>, name: &str) -> Result<Vec<f64>> {
        let view = tensors.tensor(name)?;
        ensure!(
            view.dtype() == safetensors::Dtype::F64,
            "reference dtype must be F64"
        );
        Ok(view
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&v| f64::from_le_bytes(v))
            .collect())
    }
    fn errors(actual: &[f64], expected: &[f64], normalized: bool) -> Result<(f64, f64)> {
        let (max_abs, rmse) = crate::verify::max_abs_rmse("flash", actual, expected)?;
        if !normalized {
            return Ok((max_abs, rmse));
        }
        let mut maximum = 0f64;
        let mut square = 0f64;
        let mut norm = 0f64;
        for (&a, &b) in actual.iter().zip(expected) {
            maximum = maximum.max((a - b).abs() / (1.0 + b.abs()));
            square += (a - b).powi(2);
            norm += b * b;
        }
        Ok((
            maximum,
            (square / actual.len() as f64).sqrt() / (1.0 + (norm / actual.len() as f64).sqrt()),
        ))
    }
    fn f16_values(
        tensors: &safetensors::SafeTensors<'_>,
        name: &str,
        shape: [usize; 3],
    ) -> Result<Vec<half::f16>> {
        let tensor = tensors.tensor(name)?;
        ensure!(
            tensor.dtype() == safetensors::Dtype::F16 && tensor.shape() == shape,
            "F16 attention fixture shape/dtype mismatch: {name}"
        );
        Ok(tensor
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&bits| half::f16::from_le_bytes(bits))
            .collect())
    }

    fn f16_attention_cell(
        stream: &Arc<CudaStream>,
        inputs: &[Vec<half::f16>; 3],
        [rows, keys, heads, dim]: [usize; 4],
        pitch: usize,
        defects: &mut usize,
    ) -> Result<(Vec<half::f16>, Vec<f32>)> {
        use half::f16;
        ensure!(
            inputs[0].len() == rows * heads * dim
                && inputs[1].len() == keys * heads * dim
                && inputs[2].len() == inputs[1].len(),
            "F16 attention fixture operand extent"
        );
        let capacity = keys + 3;
        let mut query = vec![f16::NAN; rows * pitch];
        for (row, values) in inputs[0].chunks_exact(heads * dim).enumerate() {
            query[row * pitch..row * pitch + heads * dim].copy_from_slice(values);
        }
        let mut caches = [
            vec![f16::NAN; heads * capacity * dim],
            vec![f16::NAN; heads * capacity * dim],
        ];
        for (cache, input) in caches.iter_mut().zip(&inputs[1..]) {
            for head in 0..heads {
                for key in 0..keys {
                    cache[(head * capacity + key) * dim..(head * capacity + key + 1) * dim]
                        .copy_from_slice(
                            &input[(key * heads + head) * dim..(key * heads + head + 1) * dim],
                        );
                }
            }
        }
        let q = stream.clone_htod(&query)?;
        let k = stream.clone_htod(&caches[0])?;
        let v = stream.clone_htod(&caches[1])?;
        let sentinel = f16::from_f32(-123.0);
        let count = rows * heads * dim;
        let mut output = stream.clone_htod(&vec![sentinel; count + 8])?;
        let mut attention = Flash::new_f16(
            stream.clone(),
            rows,
            heads,
            heads,
            dim,
            Score::from_tokens((dim as f32).sqrt().recip(), None)?,
        )?;
        let mut candidate = None;
        let arms = if cfg!(feature = "cuda") && dim == 96 {
            3
        } else {
            1
        };
        for arm in 0..arms {
            #[cfg(feature = "cuda")]
            if dim == 96 {
                attention.set_f16_reference(arm)?;
            }
            #[cfg(feature = "cuda")]
            {
                use cudarc::driver::sys::CUfunction_attribute as F;
                let function = &attention.native[0];
                let registers = function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
                let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
                let blocks = function.occupancy_max_active_blocks_per_multiprocessor(
                    128,
                    attention.shared as usize,
                    None,
                )?;
                ensure!(
                    local == 0 && blocks >= if dim == 96 { 2 } else { 1 },
                    "F16 attention resource gate"
                );
                println!(
                    "F16_ATTENTION_RESOURCES dim={dim} reference={arm} padded={} threads=128 registers={registers} local_bytes={local} shared_bytes={} active_blocks={blocks}",
                    arm == 2,
                    attention.shared
                );
            }
            let mut run = || {
                attention.run_f16(
                    &q.slice(..),
                    pitch,
                    &k.slice(..),
                    &v.slice(..),
                    &mut output.slice_mut(..count),
                    (rows, keys, capacity),
                )
            };
            run()?;
            #[cfg(feature = "cuda")]
            stream.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            #[cfg(feature = "rocm")]
            let capture = stream.begin_capture()?;
            run()?;
            #[cfg(feature = "cuda")]
            let graph = stream
                .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                .context("F16 attention graph missing")?;
            #[cfg(feature = "cuda")]
            {
                use cudarc::driver::sys;
                let mut count = 0;
                unsafe {
                    sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut count)
                        .result()?;
                }
                ensure!(count == 1, "F16 attention graph must have one kernel node");
                let mut node = std::ptr::null_mut();
                let mut params = std::mem::MaybeUninit::uninit();
                unsafe {
                    sys::cuGraphGetNodes(graph.cu_graph(), &mut node, &mut count).result()?;
                    sys::cuGraphKernelNodeGetParams_v2(node, params.as_mut_ptr()).result()?;
                    let params = params.assume_init();
                    ensure!(
                        params.func == attention.native[0].cu_function()
                            && params.blockDimX == 128
                            && params.sharedMemBytes == attention.shared,
                        "F16 attention captured kernel/launch mismatch"
                    );
                }
                println!(
                    "PASS F16_ATTENTION_LAUNCH reference={arm} padded={} kernel_nodes=1 threads=128 shared_bytes={}",
                    arm == 2,
                    attention.shared
                );
            }
            #[cfg(feature = "rocm")]
            let graph = capture.finish()?;
            let eager = stream.clone_dtoh(&output)?;
            let eager_lse = stream.clone_dtoh(&attention.lse)?;
            graph.launch()?;
            let captured = stream.clone_dtoh(&output)?;
            let captured_lse = stream.clone_dtoh(&attention.lse)?;
            ensure!(
                eager[..count].iter().all(|value| value.is_finite())
                    && eager[count..].iter().all(|&value| value == sentinel)
                    && eager_lse.iter().all(|value| value.is_finite()),
                "F16 attention output/LSE/guard invalid"
            );
            let graph_equal = eager
                .iter()
                .map(|v| v.to_bits())
                .eq(captured.iter().map(|v| v.to_bits()))
                && eager_lse
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(captured_lse.iter().map(|v| v.to_bits()));
            *defects += usize::from(!graph_equal);
            println!(
                "F16_ATTENTION_GRAPH {} rows={rows} keys={keys} reference={arm} padded={} output_and_lse=true",
                if graph_equal { "PASS" } else { "DEFECT" },
                arm == 2
            );
            if let Some((ref output, ref lse)) = candidate {
                let output: &Vec<f16> = output;
                let lse: &Vec<f32> = lse;
                let output_bits: u32 = output
                    .iter()
                    .zip(&eager)
                    .map(|(a, b)| (a.to_bits() ^ b.to_bits()).count_ones())
                    .sum();
                let lse_bits: u32 = lse
                    .iter()
                    .zip(&eager_lse)
                    .map(|(a, b)| (a.to_bits() ^ b.to_bits()).count_ones())
                    .sum();
                println!(
                    "F16_ATTENTION_IDENTITY {} rows={rows} keys={keys} heads={heads} dim={dim} pitch={pitch} reference={arm} output_bits={output_bits} lse_bits={lse_bits} eager_graph=true",
                    if output_bits == 0 && lse_bits == 0 {
                        "PASS"
                    } else {
                        "DEFECT"
                    }
                );
                *defects += usize::from(output_bits != 0 || lse_bits != 0);
            } else {
                candidate = Some((eager, eager_lse));
            }
        }
        let (output, lse) = candidate.context("F16 attention candidate missing")?;
        Ok((output[..count].to_vec(), lse))
    }

    #[test]
    #[ignore = "GPU lease and FF_F16_ATTENTION_FIXTURES"]
    fn f16_prefill_reference_gpu() -> Result<()> {
        let root = std::path::PathBuf::from(
            std::env::var_os("FF_F16_ATTENTION_FIXTURES")
                .context("FF_F16_ATTENTION_FIXTURES missing")?,
        );
        let frozen: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
        ensure!(
            frozen["all_declared_arms_present"] == true,
            "F16 attention reference arms incomplete"
        );
        let cells = frozen["cells"]
            .as_object()
            .context("attention cells missing")?;
        ensure!(cells.len() == 4, "F16 attention reference cell count");
        let inputs_bytes = std::fs::read(root.join("inputs.safetensors"))?;
        let reference_bytes = std::fs::read(root.join("reference.safetensors"))?;
        let inputs_file = safetensors::SafeTensors::deserialize(&inputs_bytes)?;
        let reference_file = safetensors::SafeTensors::deserialize(&reference_bytes)?;
        let context = crate::backend::gpu::CudaContext::new(0)?;
        #[cfg(feature = "cuda")]
        unsafe {
            context.disable_event_tracking();
        }
        let stream = context.new_stream()?;
        let mut defects = 0;
        let mut scored = 0;
        for (name, cell) in cells {
            let shape = cell["shape"]
                .as_array()
                .context("attention shape missing")?;
            let [rows, heads, dim]: [usize; 3] = shape
                .iter()
                .map(|n| {
                    Ok(usize::try_from(
                        n.as_u64().context("invalid attention dimension")?,
                    )?)
                })
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("attention shape rank"))?;
            ensure!(heads == 22 && dim == 96, "F16 attention reference geometry");
            let keys = usize::try_from(cell["key_rows"].as_u64().context("key rows missing")?)?;
            let inputs = [
                f16_values(&inputs_file, &format!("{name}.input_q"), [rows, heads, dim])?,
                f16_values(&inputs_file, &format!("{name}.input_k"), [keys, heads, dim])?,
                f16_values(&inputs_file, &format!("{name}.input_v"), [keys, heads, dim])?,
            ];
            let selected = cell["compared_rows"]
                .as_array()
                .context("attention selected rows missing")?
                .iter()
                .map(|n| {
                    Ok(usize::try_from(
                        n.as_u64().context("invalid selected row")?,
                    )?)
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                selected.iter().all(|&r| r < rows),
                "attention selected row extent"
            );
            let expected = f16_values(
                &reference_file,
                &format!("{name}.anchor"),
                [selected.len(), heads, dim],
            )?
            .iter()
            .map(|value| value.to_f64())
            .collect::<Vec<_>>();
            let maximum = cell["bounds"]["max_abs"]
                .as_f64()
                .context("max bound missing")?;
            let rms = cell["bounds"]["rmse"]
                .as_f64()
                .context("rms bound missing")?;
            ensure!(maximum > 0.0 && rms > 0.0, "invalid attention bounds");
            for padding in [0, 8] {
                let actual = f16_attention_cell(
                    &stream,
                    &inputs,
                    [rows, keys, heads, dim],
                    heads * dim + padding,
                    &mut defects,
                )?
                .0;
                let selected_values = selected
                    .iter()
                    .flat_map(|&row| {
                        actual[row * heads * dim..(row + 1) * heads * dim]
                            .iter()
                            .map(|v| v.to_f64())
                    })
                    .collect::<Vec<_>>();
                let (max_error, rms_error) = errors(&selected_values, &expected, false)?;
                let passed = max_error <= maximum && rms_error <= rms;
                defects += usize::from(!passed);
                scored += 1;
                println!(
                    "F16_ATTENTION {} {name} padding={padding} max_abs={max_error:e} rmse={rms_error:e} graph_eager=identical",
                    if passed { "PASS" } else { "DEFECT" }
                );
            }
            let mut wrong = inputs.clone();
            for input in &mut wrong {
                for head in input.chunks_exact_mut(dim) {
                    head[64..].fill(half::f16::ZERO);
                }
            }
            let control = f16_attention_cell(
                &stream,
                &wrong,
                [rows, keys, heads, dim],
                heads * dim,
                &mut defects,
            )?
            .0;
            let control = selected
                .iter()
                .flat_map(|&row| {
                    control[row * heads * dim..(row + 1) * heads * dim]
                        .iter()
                        .map(|v| v.to_f64())
                })
                .collect::<Vec<_>>();
            let (max_error, rms_error) = errors(&control, &expected, false)?;
            ensure!(
                max_error > 10.0 * maximum && rms_error > 10.0 * rms,
                "F16 attention D96-tail control below detection floor"
            );
            println!(
                "F16_ATTENTION_CONTROL PASS {name} max_ratio={} rms_ratio={}",
                max_error / maximum,
                rms_error / rms
            );
            if name == "self.tiny17" {
                ensure!(
                    selected == (0..rows).collect::<Vec<_>>(),
                    "query-repeat reference rows"
                );
                let repeated_rows = 4 * rows + 1;
                let mut repeated = inputs.clone();
                repeated[0] = (0..repeated_rows)
                    .flat_map(|row| {
                        inputs[0][row % rows * heads * dim..(row % rows + 1) * heads * dim]
                            .iter()
                            .copied()
                    })
                    .collect();
                let actual = f16_attention_cell(
                    &stream,
                    &repeated,
                    [repeated_rows, keys, heads, dim],
                    heads * dim,
                    &mut defects,
                )?
                .0;
                let expected = (0..repeated_rows)
                    .flat_map(|row| {
                        expected[row % rows * heads * dim..(row % rows + 1) * heads * dim]
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>();
                let actual = actual
                    .iter()
                    .map(|value| value.to_f64())
                    .collect::<Vec<_>>();
                let (max_error, rms_error) = errors(&actual, &expected, false)?;
                let passed = max_error <= maximum && rms_error <= rms;
                defects += usize::from(!passed);
                scored += 1;
                println!(
                    "F16_ATTENTION_QUERY_REPEAT {} rows={repeated_rows} keys={keys} max_abs={max_error:e} rmse={rms_error:e}",
                    if passed { "PASS" } else { "DEFECT" }
                );
            }
        }
        println!("F16_ATTENTION_RESULT cells={scored} controls=4 defects={defects}");
        f16_q_reuse_cells(&stream, &mut defects)?;
        ensure!(defects == 0, "F16 attention candidate DEFECT");
        Ok(())
    }

    fn f16_q_reuse_cells(stream: &Arc<CudaStream>, defects: &mut usize) -> Result<()> {
        let shapes = [
            [1, 1],
            [17, 63],
            [63, 64],
            [64, 65],
            [65, 129],
            [127, 65],
            [129, 127],
            [2548, 2548],
            [2548, 2917],
            [13019, 13019],
            [13019, 2917],
            [22775, 22775],
            [22775, 2917],
        ];
        let mut cells = 0;
        let mut controls = 0;
        for [rows, keys] in shapes {
            let inputs: [Vec<half::f16>; 3] = std::array::from_fn(|operand| {
                let count = if operand == 0 { rows } else { keys } * 22 * 96;
                let period = [97, 101, 103][operand];
                (0..count)
                    .map(|i| {
                        half::f16::from_f32(
                            ((i * 37 % period) as f32 - (period / 2) as f32) / period as f32,
                        )
                    })
                    .collect()
            });
            for padding in [0, 8] {
                let (output, lse) = f16_attention_cell(
                    stream,
                    &inputs,
                    [rows, keys, 22, 96],
                    22 * 96 + padding,
                    defects,
                )?;
                cells += 1;
                if rows == 65 && keys == 129 && padding == 0 {
                    let mut wrong = inputs.clone();
                    for row in wrong[0].as_chunks_mut::<{ 22 * 96 }>().0 {
                        row.copy_within(96 + 16..96 + 32, 96);
                    }
                    let (changed, changed_lse) =
                        f16_attention_cell(stream, &wrong, [rows, keys, 22, 96], 22 * 96, defects)?;
                    let mut output_bits = 0u64;
                    let mut prefix_bits = 0u64;
                    for (i, (a, b)) in output.iter().zip(&changed).enumerate() {
                        let bits = u64::from((a.to_bits() ^ b.to_bits()).count_ones());
                        output_bits += bits;
                        if i % (22 * 96) < 96 {
                            prefix_bits += bits;
                        }
                    }
                    let lse_bits: u64 = lse
                        .iter()
                        .zip(&changed_lse)
                        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
                        .sum();
                    prefix_bits += lse[..rows]
                        .iter()
                        .zip(&changed_lse[..rows])
                        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
                        .sum::<u64>();
                    let valid = output_bits > 0 && lse_bits > 0 && prefix_bits == 0;
                    *defects += usize::from(!valid);
                    controls += 1;
                    println!(
                        "{} F16_Q_REUSE_SLAB_CONTROL rows={rows} keys={keys} changed_head=1 output_bits={output_bits} lse_bits={lse_bits} unchanged_head0_bits={prefix_bits} positive_threshold_bits=0",
                        if valid { "PASS" } else { "DEFECT" }
                    );
                }
            }
        }
        println!(
            "{} F16_Q_REUSE_IDENTITY cells={cells} controls={controls} defects={defects} output_bits_threshold=0 lse_bits_threshold=0 eager_graph=true timing=false",
            if *defects == 0 { "PASS" } else { "DEFECT" }
        );
        ensure!(cells == 26 && controls == 1, "Q reuse gate coverage");
        for dim in [16, 64] {
            let rows = 65;
            let keys = 129;
            let heads = 16;
            let inputs = [
                vec![half::f16::ZERO; rows * heads * dim],
                vec![half::f16::ZERO; keys * heads * dim],
                (0..keys * heads * dim)
                    .map(|i| {
                        half::f16::from_f32(if (i / dim) % heads % 2 == 0 {
                            0.25
                        } else {
                            -0.5
                        })
                    })
                    .collect(),
            ];
            let (output, _) = f16_attention_cell(
                stream,
                &inputs,
                [rows, keys, heads, dim],
                heads * dim + 8,
                defects,
            )?;
            let bits: u64 = output
                .iter()
                .enumerate()
                .map(|(i, value)| {
                    u64::from(
                        (value.to_bits() ^ inputs[2][i % (heads * dim)].to_bits()).count_ones(),
                    )
                })
                .sum();
            *defects += usize::from(bits != 0);
            println!(
                "{} F16_Q_REUSE_PRESERVATION dim={dim} rows={rows} keys={keys} heads={heads} output_bits={bits} threshold_bits=0 eager_graph=true",
                if bits == 0 { "PASS" } else { "DEFECT" }
            );
        }

        Ok(())
    }

    #[test]
    #[cfg(feature = "cuda")]
    #[ignore = "GPU lease; F16 D96 Q reuse synthetic identity"]
    fn f16_d96_q_reuse_identity_gpu() -> Result<()> {
        let context = crate::backend::gpu::CudaContext::new(0)?;
        unsafe {
            context.disable_event_tracking();
        }
        let stream = context.new_stream()?;
        let mut defects = 0;
        f16_q_reuse_cells(&stream, &mut defects)?;
        ensure!(defects == 0, "F16 Q reuse candidate DEFECT");
        Ok(())
    }

    fn ring_reference_cell(
        s: &Arc<CudaStream>,
        case: &Case,
        reference: (&[f64], &[f64]),
        bound: &serde_json::Value,
    ) -> Result<usize> {
        use super::super::contracts::{Scratch, TensorMut, view};
        use super::super::decode::{RingDecode, RingDecodeInput};
        let op = RingDecode::new(s.context(), case.hq as u32, case.hkv as u32, 512, 1.0)?;
        let b = case.buffers(s)?;
        let ring = |kind| {
            let mut data = vec![bf16::from_bits(0x7fc1); case.hkv * 512 * 256];
            for head in 0..case.hkv {
                for key in case.start.saturating_sub(511)..=case.start {
                    for d in 0..256 {
                        data[(head * 512 + key % 512) * 256 + d] =
                            case.extended_value(key, head, d, kind);
                    }
                }
            }
            data
        };
        let k = s.clone_htod(&ring(b'k'))?;
        let v = s.clone_htod(&ring(b'v'))?;
        let position = s.clone_htod(&[i32::try_from(case.start)?])?;
        let lse = s.clone_htod(&vec![f32::from_bits(0x7fc00001); case.hq + 32])?;
        let bytes = RingDecode::workspace(case.hq, 512)?;
        let scratch = s.clone_htod(&vec![0xa5u8; bytes + 256])?;
        let qshape = [1, case.hq as u32, 256];
        let run = || {
            op.run(
                s,
                RingDecodeInput {
                    q: view(&b.q, s, 0, qshape, [case.pitch as u64, 256, 1])?,
                    k: view(&k, s, 0, [case.hkv as u32, 512, 256], [512 * 256, 256, 1])?,
                    v: view(&v, s, 0, [case.hkv as u32, 512, 256], [512 * 256, 256, 1])?,
                    position: view(&position, s, 0, [1], [1])?,
                    out: &mut TensorMut(view(
                        &b.out,
                        s,
                        0,
                        qshape,
                        [(case.hq * 256) as u64, 256, 1],
                    )?),
                    lse: &mut TensorMut(view(&lse, s, 0, [case.hq as u32], [1])?),
                    scratch: Scratch {
                        ptr: scratch.device_ptr(s).0,
                        bytes: bytes as u64,
                    },
                },
            )
        };
        run()?;
        let first = s.clone_dtoh(&b.out)?;
        let first_lse = s.clone_dtoh(&lse)?;
        #[cfg(feature = "cuda")]
        s.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        #[cfg(feature = "rocm")]
        let capture = s.begin_capture()?;
        run()?;
        #[cfg(feature = "cuda")]
        let graph = s
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("ring reference graph empty")?;
        #[cfg(feature = "rocm")]
        let graph = capture.finish()?;
        let mut defects = 0;
        for _ in 0..2 {
            graph.launch()?;
            defects += usize::from(
                !s.clone_dtoh(&b.out)?
                    .iter()
                    .zip(&first)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            );
            defects += usize::from(
                !s.clone_dtoh(&lse)?
                    .iter()
                    .zip(&first_lse)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            );
        }
        defects += usize::from(!first[case.hq * 256..].iter().all(|v| v.to_bits() == 0x7fc1));
        defects += usize::from(
            !first_lse[case.hq..]
                .iter()
                .all(|v| v.to_bits() == 0x7fc00001),
        );
        defects += usize::from(!s.clone_dtoh(&scratch)?[bytes..].iter().all(|&v| v == 0xa5));
        let actual: Vec<_> = first[..case.hq * 256].iter().map(|v| v.to_f64()).collect();
        let actual_lse: Vec<_> = first_lse[..case.hq].iter().map(|&v| f64::from(v)).collect();
        let (maximum, rms) = errors(&actual, reference.0, false)?;
        let (lse_error, _) = errors(&actual_lse, reference.1, false)?;
        for (name, value) in [
            ("output_max", maximum),
            ("output_rms", rms),
            ("lse_max", lse_error),
        ] {
            defects += usize::from(
                value
                    > bound[name]
                        .as_f64()
                        .context("ring reference bound missing")?,
            );
        }
        println!(
            "FFA_RING_CELL name={} max={maximum:e} rms={rms:e} lse={lse_error:e} defects={defects}",
            case.name
        );
        Ok(defects)
    }

    fn cell(
        stream: &Arc<CudaStream>,
        case: &Case,
        root: &std::path::Path,
        bound: &serde_json::Value,
        single_probability: bool,
    ) -> Result<usize> {
        let data = std::fs::read(root.join(format!("{}.safetensors", case.name)))?;
        let tensors = safetensors::SafeTensors::deserialize(&data)?;
        let selected = tensors
            .tensor("selected")?
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&v| usize::try_from(i64::from_le_bytes(v)))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        ensure!(
            selected.iter().all(|&r| r < case.rows),
            "selected reference rows"
        );
        let reference = reference_f64(&tensors, "output")?;
        let reference_lse = reference_f64(&tensors, "lse")?;
        let mut buffers = case.buffers(stream)?;
        let mut op = case.binding(stream)?;
        if single_probability {
            op = op.with_full_single_probability()?;
        }
        if let Some(split) = &mut op.split {
            let elements = split.workspace.len();
            split.workspace =
                stream.clone_htod(&vec![f32::from_bits(0x7fc00001); elements + 32])?;
        }
        case.run(&mut op, &mut buffers)?;
        let first = stream.clone_dtoh(&buffers.out)?;
        let first_lse = stream.clone_dtoh(&op.lse)?;
        let mut defects = 0;
        ensure!(
            first_lse.iter().all(|x| x.is_finite()),
            "nonfinite prefill LSE"
        );
        ensure!(
            first[..case.rows * case.hq * case.d]
                .iter()
                .all(|x| x.is_finite()),
            "nonfinite prefill output"
        );
        defects += usize::from(
            !first[case.rows * case.hq * case.d..]
                .iter()
                .all(|x| x.to_bits() == 0x7fc1),
        );
        #[cfg(feature = "cuda")]
        stream.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        #[cfg(feature = "rocm")]
        let capture = stream.begin_capture()?;
        case.run(&mut op, &mut buffers)?;
        #[cfg(feature = "cuda")]
        let graph = stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("attention graph missing")?;
        #[cfg(feature = "rocm")]
        let graph = capture.finish()?;
        for repeat in 0..3 {
            if repeat < 2 {
                graph.launch()?;
            } else {
                case.run(&mut op, &mut buffers)?;
            }
            defects += usize::from(
                !stream
                    .clone_dtoh(&buffers.out)?
                    .iter()
                    .zip(&first)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            );
            defects += usize::from(
                !stream
                    .clone_dtoh(&op.lse)?
                    .iter()
                    .zip(&first_lse)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            );
        }
        if let Some(split) = &op.split {
            let partials = stream.clone_dtoh(&split.workspace)?;
            defects += usize::from(
                !partials[partials.len() - 32..]
                    .iter()
                    .all(|x| x.to_bits() == 0x7fc00001),
            );
        }
        let actual = selected
            .iter()
            .flat_map(|&row| {
                first[row * case.hq * case.d..(row + 1) * case.hq * case.d]
                    .iter()
                    .map(|v| v.to_f64())
            })
            .collect::<Vec<_>>();
        let lse = selected
            .iter()
            .flat_map(|&row| {
                let values = &first_lse;
                (0..case.hq).map(move |h| f64::from(values[h * case.rows + row]))
            })
            .collect::<Vec<_>>();
        let (maximum, rms) = errors(&actual, &reference, case.scale.is_none())?;
        let (lse_error, _) = errors(&lse, &reference_lse, case.scale.is_none())?;
        let limit = |name| {
            bound[name]
                .as_f64()
                .context("missing frozen attention limit")
        };
        if lse_error > limit("lse_max")? {
            let (index, (&actual, &expected)) = lse
                .iter()
                .zip(&reference_lse)
                .enumerate()
                .max_by(|(_, (a, b)), (_, (c, d))| {
                    ((**a - **b).abs() / (1.0 + b.abs()))
                        .total_cmp(&((**c - **d).abs() / (1.0 + d.abs())))
                })
                .context("LSE reference empty")?;
            println!(
                "FFA_LSE_DEFECT name={} row={} head={} actual={actual:.17e} expected={expected:.17e}",
                case.name,
                selected[index / case.hq],
                index % case.hq
            );
        }
        defects += usize::from(
            maximum > limit("output_max")?
                || rms > limit("output_rms")?
                || lse_error > limit("lse_max")?,
        );
        if matches!(case.name.as_str(), "e-cell149-seed47" | "e-cell732-seed47") {
            let original = stream.clone_dtoh(&buffers.v)?;
            let changed: Vec<_> = original
                .iter()
                .map(|v| {
                    if v.is_finite() {
                        bf16::from_f32(v.to_f32() + 0.25)
                    } else {
                        *v
                    }
                })
                .collect();
            stream.memcpy_htod(&changed, &mut buffers.v)?;
            graph.launch()?;
            let replay = stream.clone_dtoh(&buffers.out)?;
            let replay_lse = stream.clone_dtoh(&op.lse)?;
            case.run(&mut op, &mut buffers)?;
            let eager = stream.clone_dtoh(&buffers.out)?;
            let eager_lse = stream.clone_dtoh(&op.lse)?;
            let changed = replay
                .iter()
                .zip(&first)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let equal = replay
                .iter()
                .zip(&eager)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && replay_lse
                    .iter()
                    .zip(&eager_lse)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            defects += usize::from(!equal || changed == 0);
            println!(
                "FFA_E_GRAPH name={} changed={changed} graph_eager_bits_equal={equal}",
                case.name
            );
            stream.memcpy_htod(&original, &mut buffers.v)?;
            defects += extended_controls(
                case,
                &mut op,
                &mut buffers,
                (&reference, &reference_lse),
                bound,
            )?;
        }
        if single_probability && case.rows == 129 {
            let original = stream.clone_dtoh(&buffers.q)?;
            let mut shifted = original.clone();
            for row in 0..case.rows {
                let source = (row + 64) % case.rows;
                shifted[row * case.pitch..(row + 1) * case.pitch]
                    .copy_from_slice(&original[source * case.pitch..(source + 1) * case.pitch]);
            }
            stream.memcpy_htod(&shifted, &mut buffers.q)?;
            case.run(&mut op, &mut buffers)?;
            let wrong = stream.clone_dtoh(&buffers.out)?;
            let values = selected
                .iter()
                .flat_map(|&row| {
                    wrong[row * case.hq * case.d..(row + 1) * case.hq * case.d]
                        .iter()
                        .map(|v| v.to_f64())
                })
                .collect::<Vec<_>>();
            let (wrong_max, wrong_rms) = errors(&values, &reference, true)?;
            let detected = wrong_max > limit("output_max")? || wrong_rms > limit("output_rms")?;
            ensure!(detected, "single-probability Q-row control not detected");
            println!(
                "FFA_SINGLE_PV_CONTROL name={} max={wrong_max:e} rms={wrong_rms:e} detected={detected}",
                case.name
            );
        }
        if single_probability {
            println!(
                "FFA_SINGLE_PV_CELL name={} max={maximum:e} rms={rms:e} lse={lse_error:e} defects={defects}",
                case.name
            );
        }
        println!(
            "FFA_HIP_CELL name={} d={} hq={} hkv={} mode={} rows={} start={} max={maximum:e} rms={rms:e} lse={lse_error:e} defects={defects}",
            case.name, case.d, case.hq, case.hkv, case.mode, case.rows, case.start
        );
        if case.d == 256
            && case.rows == 1
            && case.scale == Some(1.0)
            && case.mode == "window"
            && case.extent == 511
        {
            ensure!(selected == [0], "single-query ring reference selection");
            defects += ring_reference_cell(stream, case, (&reference, &reference_lse), bound)?;
        }
        Ok(defects)
    }

    fn extended_margin(
        case: &Case,
        op: &Flash,
        b: &Buffers,
        reference: (&[f64], &[f64]),
        bound: &serde_json::Value,
    ) -> Result<f64> {
        let actual: Vec<_> = op.stream.clone_dtoh(&b.out)?[..case.rows * case.hq * case.d]
            .iter()
            .map(|x| x.to_f64())
            .collect();
        let raw_lse = op.stream.clone_dtoh(&op.lse)?;
        let lse: Vec<_> = (0..case.rows)
            .flat_map(|r| {
                (0..case.hq).map({
                    let raw_lse = &raw_lse;
                    move |h| f64::from(raw_lse[h * case.rows + r])
                })
            })
            .collect();
        let (maximum, rms) = errors(&actual, reference.0, false)?;
        let (lse, _) = errors(&lse, reference.1, false)?;
        [
            ("output_max", maximum),
            ("output_rms", rms),
            ("lse_max", lse),
        ]
        .into_iter()
        .try_fold(0f64, |margin, (name, value)| {
            Ok(margin.max(value / bound[name].as_f64().context("extended control limit")?))
        })
    }

    fn extended_controls(
        case: &Case,
        op: &mut Flash,
        b: &mut Buffers,
        reference: (&[f64], &[f64]),
        bound: &serde_json::Value,
    ) -> Result<usize> {
        let stream = op.stream.clone();
        let mut defects = 0;
        for window_delta in if case.d == 256 {
            &[0i32, -1, 1][..]
        } else {
            &[0i32][..]
        } {
            let mut mutant = case.clone();
            let name = if *window_delta == 0 {
                mutant.scale = Some(1.0 / (case.d as f32).sqrt());
                "reciprocal-sqrt-scale"
            } else {
                mutant.extent = usize::try_from(case.extent as i64 + i64::from(*window_delta))?;
                if *window_delta < 0 {
                    "first-legal-omission"
                } else {
                    "first-illegal-inclusion"
                }
            };
            let mut wrong = mutant.binding(&stream)?;
            mutant.run(&mut wrong, b)?;
            let margin = extended_margin(case, &wrong, b, reference, bound)?;
            defects += usize::from(margin <= 1.0);
            println!(
                "FFA_E_CONTROL name={name} d={} mutant_margin={margin:e}",
                case.d
            );
        }
        if case.d == 512 {
            let original = stream.clone_dtoh(&b.q)?;
            let mut wrong = original.clone();
            for row in 0..case.rows {
                for head in 0..case.hq {
                    wrong[row * case.pitch + head * case.d + 256
                        ..row * case.pitch + (head + 1) * case.d]
                        .fill(bf16::ZERO);
                }
            }
            stream.memcpy_htod(&wrong, &mut b.q)?;
            case.run(op, b)?;
            let margin = extended_margin(case, op, b, reference, bound)?;
            defects += usize::from(margin <= 1.0);
            println!("FFA_E_CONTROL name=missing-high-256-qk mutant_margin={margin:e}");
            stream.memcpy_htod(&original, &mut b.q)?;
            let original = stream.clone_dtoh(&b.k)?;
            let mut wrong = original.clone();
            wrong.rotate_left(case.capacity * case.d);
            stream.memcpy_htod(&wrong, &mut b.k)?;
            case.run(op, b)?;
            let margin = extended_margin(case, op, b, reference, bound)?;
            defects += usize::from(margin <= 1.0);
            println!("FFA_E_CONTROL name=wrong-gqa-head mutant_margin={margin:e}");
            stream.memcpy_htod(&original, &mut b.k)?;
            let split = op
                .split
                .take()
                .context("extended split control is not bound")?;
            ensure!(
                split.parts > 1,
                "extended control needs multiple partitions"
            );
            case.run(op, b)?;
            let margin = extended_margin(case, op, b, reference, bound)?;
            defects += usize::from(margin > 1.0);
            println!("FFA_E_CONTROL name=forced-unsplit margin={margin:e} parts=1");
            op.split = Some(split);
            case.run(op, b)?;
            let margin = extended_margin(case, op, b, reference, bound)?;
            defects += usize::from(margin > 1.0);
            {
                let split = op.split.as_ref().context("split control missing")?;
                println!(
                    "FFA_E_CONTROL name=forced-split margin={margin:e} parts={} chunk={}",
                    split.parts, split.chunk
                );
                let (out, _out) = b.out.device_ptr_mut(&stream);
                let (lse, _lse) = op.lse.device_ptr_mut(&stream);
                let (partials, _partials) = split.workspace.device_ptr(&stream);
                let args = Attention {
                    q: 0,
                    k: 0,
                    v: 0,
                    out,
                    lse,
                    rows: case.rows as u32,
                    capacity: case.capacity as u32,
                    q_stride: case.pitch as u32,
                    q_heads: case.hq as u32,
                    group: (case.hq / case.hkv) as u32,
                    start: case.start as u32,
                    position: 0,
                };
                let parts = split.parts - 1;
                unsafe {
                    stream
                        .launch_builder(&split.merge)
                        .arg(&args)
                        .arg(&partials)
                        .arg(&parts)
                        .launch(LaunchConfig {
                            grid_dim: (case.rows as u32, case.hq as u32, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
            let margin = extended_margin(case, op, b, reference, bound)?;
            defects += usize::from(margin <= 1.0);
            println!("FFA_E_CONTROL name=wrong-partition-merge-index mutant_margin={margin:e}");
        }
        Ok(defects)
    }
    fn visible(case: &Case, row: usize, key: usize) -> bool {
        let query = case.start + row;
        match case.mode.as_str() {
            "bidirectional" => key < case.keys,
            "prefix" => key < case.keys && key < case.extent.max(query + 1),
            "window" => key <= query && query - key <= case.extent,
            "symmetric" => {
                key + case.extent >= query && key <= query + case.extent && key < case.keys
            }
            _ => key <= query,
        }
    }
    fn uniform_reference(case: &Case, values: &[bf16]) -> Vec<f64> {
        (0..case.rows)
            .flat_map(|row| {
                let count = (0..case.keys)
                    .filter(|&key| visible(case, row, key))
                    .count();
                (0..case.hq * case.d).map(move |column| {
                    let kv = column / case.d / (case.hq / case.hkv);
                    (0..case.keys)
                        .filter(|&key| visible(case, row, key))
                        .map(|key| {
                            values[(kv * case.capacity + key) * case.d + column % case.d].to_f64()
                        })
                        .sum::<f64>()
                        / count as f64
                })
            })
            .collect()
    }
    fn mask_control(
        stream: &Arc<CudaStream>,
        case: &Case,
        limits: &serde_json::Value,
    ) -> Result<usize> {
        let mut values = vec![bf16::ZERO; case.hkv * case.capacity * case.d];
        let spike = match case.mode.as_str() {
            "prefix" => case.extent - 1,
            "window" => case.start - case.extent,
            "symmetric" => case.start + case.extent,
            _ => case.keys - 1,
        };
        for kv in 0..case.hkv {
            for key in 0..case.capacity {
                let value = kv as f32 * 4.0 + if key == spike { 64.0 } else { 0.0 }
                    - if case.mode == "prefix" && key == case.keys - 1 {
                        128.0
                    } else {
                        0.0
                    };
                values
                    [(kv * case.capacity + key) * case.d..(kv * case.capacity + key + 1) * case.d]
                    .fill(bf16::from_f32(value));
            }
        }
        let mut b = Buffers {
            q: stream.alloc_zeros(case.rows * case.pitch)?,
            k: stream.alloc_zeros(values.len())?,
            v: stream.clone_htod(&values)?,
            out: stream.alloc_zeros(case.rows * case.hq * case.d)?,
        };
        let mut op = if case.d == 512 || case.mode == "symmetric" {
            Flash::new_with_score(
                stream.clone(),
                case.rows,
                case.hq,
                case.hkv,
                case.d,
                Score {
                    scale: if case.d == 512 {
                        0.044_194_174_f32
                    } else {
                        0.0625
                    },
                    window_left: (case.mode == "symmetric").then_some(case.extent),
                    window_right: None,
                },
                case.capacity,
            )?
        } else {
            Flash::new(stream.clone(), case.rows, case.hq, case.hkv, case.d)?
        };
        let expected = uniform_reference(case, &values);
        let limit = limits["limits"][format!("{}-{}", case.d, case.mode)]["output_max"]
            .as_f64()
            .with_context(|| {
                format!(
                    "mask control limit for {}-{}: derive and freeze it before the run",
                    case.d, case.mode
                )
            })?;
        case.run(&mut op, &mut b)?;
        let actual: Vec<_> = stream
            .clone_dtoh(&b.out)?
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (maximum, _) = errors(&actual, &expected, true)?;
        let mut defects = usize::from(maximum > limit);
        let mut mutant = case.clone();
        match case.mode.as_str() {
            "prefix" | "bidirectional" => mutant.mode = "causal".into(),
            "window" | "symmetric" => mutant.extent -= 1,
            _ => {
                mutant.start += 1;
                mutant.keys += 1;
            }
        }
        if case.mode == "symmetric" {
            let mut wrong_op = mutant.binding(stream)?;
            mutant.run(&mut wrong_op, &mut b)?;
        } else {
            mutant.run(&mut op, &mut b)?;
        }
        let wrong: Vec<_> = stream
            .clone_dtoh(&b.out)?
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (wrong_error, _) = errors(&wrong, &expected, true)?;
        defects += usize::from(wrong_error <= limit);
        values.rotate_left(case.capacity * case.d);
        stream.memcpy_htod(&values, &mut b.v)?;
        case.run(&mut op, &mut b)?;
        let wrong: Vec<_> = stream
            .clone_dtoh(&b.out)?
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (head_error, _) = errors(&wrong, &expected, true)?;
        defects += usize::from(head_error <= limit);
        println!(
            "FFA_HIP_CONTROL d={} mode={} actual={maximum:e} mask_mutant={wrong_error:e} head_mutant={head_error:e} limit={limit:e} defects={defects}",
            case.d, case.mode
        );
        if case.mode == "window" {
            values.rotate_right(case.capacity * case.d);
            stream.memcpy_htod(&values, &mut b.v)?;
            case.run(&mut op, &mut b)?;
            let sinks = (0..case.hq)
                .map(|h| bf16::from_f32([0.0, 4.0, -4.0][h % 3]))
                .collect::<Vec<_>>();
            op.apply_sinks(&stream.clone_htod(&sinks)?, &mut b.out, case.rows, case.hq)?;
            let wanted = expected
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let row = i / (case.hq * case.d);
                    let head = i / case.d % case.hq;
                    let count = (0..case.keys)
                        .filter(|&key| visible(case, row, key))
                        .count() as f64;
                    bf16::from_f64(v).to_f64() * count / (count + sinks[head].to_f64().exp())
                })
                .collect::<Vec<_>>();
            let actual: Vec<_> = stream
                .clone_dtoh(&b.out)?
                .iter()
                .map(|v| v.to_f64())
                .collect();
            let (sink_error, _) = errors(&actual, &wanted, true)?;
            let (omitted, _) = errors(&expected, &wanted, true)?;
            defects += usize::from(sink_error > limit || omitted <= limit);
            println!(
                "FFA_HIP_SINK actual={sink_error:e} omitted_mutant={omitted:e} limit={limit:e} defects={defects}"
            );
        }
        Ok(defects)
    }
    fn mask_controls(stream: &Arc<CudaStream>, limits: &serde_json::Value) -> Result<usize> {
        let mut defects = 0;
        for (d, hq, hkv, mode, rows, start, keys, extent) in [
            (256, 24, 4, "causal", 33, 17, 50, 0),
            (128, 16, 2, "causal", 33, 17, 50, 0),
            (128, 16, 8, "bidirectional", 17, 0, 33, 0),
            (256, 16, 8, "bidirectional", 17, 0, 33, 0),
            (512, 16, 2, "bidirectional", 17, 0, 33, 0),
            (512, 16, 2, "bidirectional", 1, 0, 33, 0),
            (256, 16, 8, "bidirectional", 1, 0, 33, 0),
            (256, 16, 8, "bidirectional", 17, 33, 50, 0),
            (256, 16, 8, "symmetric", 17, 0, 600, 512),
            (256, 16, 8, "symmetric", 17, 513, 1100, 512),
            (512, 16, 2, "bidirectional", 17, 33, 50, 0),
            (128, 12, 12, "prefix", 65, 0, 65, 33),
            (128, 32, 4, "window", 17, 127, 144, 31),
        ] {
            let case = Case {
                name: "control".into(),
                d,
                hq,
                hkv,
                mode: mode.into(),
                rows,
                start,
                keys,
                extent,
                seed: 31,
                capacity: keys + 23,
                pitch: hq * d + 128,
                scale: (mode == "symmetric").then_some(0.0625),
            };
            defects += mask_control(stream, &case, limits)?;
        }
        Ok(defects)
    }
    #[test]
    #[ignore = "GPU lease; DG1 encoder scored-prefill per-band FP64 reference"]
    fn scored_prefill_dg1_shapes_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        #[cfg(feature = "cuda")]
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let limits: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/attention_reference.json"
        ))?;
        // DG1 encoder shapes: D256 sliding (window 1023, ring 1279) and D512
        // full causal, 16 query heads over 8/2 KV heads, score scale 1.0;
        // 256 rows at prefix 0 and the 44-row tail at prefix 256. The FP64
        // reference runs on the same bf16 inputs. Every band is judged
        // against the frozen operator bounds for this geometry (output_max /
        // output_rms of the e{d}-unit family, the same bounds the other
        // scored prefill cases use); cosine 0.99 stays only as the collapse
        // check. Thresholds frozen before the run.
        for (d, hkv, window, mode) in [
            (256usize, 8usize, Some(1023usize), "window"),
            (512, 2, None, "causal"),
            // The canvas form: bidirectional over prefix+canvas on the ring
            // at the DG1 P300 geometry.
            (256, 8, None, "bidirectional"),
        ] {
            let canvas_form = mode == "bidirectional";
            for (rows, start) in if canvas_form {
                vec![(256usize, 300usize)]
            } else {
                vec![(256usize, 0usize), (44, 256)]
            } {
                let case = Case {
                    name: "dg1-op".into(),
                    d,
                    hq: 16,
                    hkv,
                    mode: mode.into(),
                    seed: 3,
                    rows,
                    start,
                    keys: start + rows,
                    extent: window.unwrap_or(0),
                    capacity: if d == 256 { 1279 } else { 512 },
                    pitch: 16 * d + 128,
                    scale: Some(1.0),
                };
                let mut buffers = case.buffers(&stream)?;
                let mut op = case.binding(&stream)?;
                case.run(&mut op, &mut buffers)?;
                let actual = stream.clone_dtoh(&buffers.out)?;
                ensure!(
                    actual[..case.rows * case.hq * case.d]
                        .iter()
                        .all(|x| x.to_f32().is_finite()),
                    "nonfinite DG1 prefill output d={d} start={start}"
                );
                let family = format!("e{d}-unit");
                let bound = &limits["limits"][&family];
                let out_max = bound["output_max"]
                    .as_f64()
                    .with_context(|| format!("{family} output_max bound"))?;
                let out_rms = bound["output_rms"]
                    .as_f64()
                    .with_context(|| format!("{family} output_rms bound"))?;
                let mut defects = Vec::new();
                for (lo, hi) in [
                    (0, rows.min(64)),
                    (64, rows.min(128)),
                    (128, rows.min(192)),
                    (192, rows),
                ] {
                    if lo >= hi {
                        continue;
                    }
                    let (mut dot, mut a, mut b, mut worst, mut square, mut count) =
                        (0f64, 0f64, 0f64, 0f64, 0f64, 0usize);
                    for row in lo..hi {
                        let keys: Vec<usize> = (0..case.keys)
                            .filter(|&key| visible(&case, row, key))
                            .collect();
                        for h in 0..case.hq {
                            let kvh = h * case.hkv / case.hq;
                            let mut scores = Vec::with_capacity(keys.len());
                            for &key in &keys {
                                let mut s = 0f64;
                                for dim in 0..case.d {
                                    s += f64::from(
                                        case.extended_value(case.start + row, h, dim, b'q')
                                            .to_f32(),
                                    ) * f64::from(
                                        case.extended_value(key, kvh, dim, b'k').to_f32(),
                                    );
                                }
                                scores.push(s);
                            }
                            let max = scores.iter().cloned().fold(-f64::INFINITY, f64::max);
                            let exp: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                            let sum: f64 = exp.iter().sum();
                            for dim in 0..case.d {
                                let mut acc = 0f64;
                                for (w, &key) in exp.iter().zip(&keys) {
                                    acc += w / sum
                                        * f64::from(
                                            case.extended_value(key, kvh, dim, b'v').to_f32(),
                                        );
                                }
                                let got =
                                    f64::from(actual[(row * case.hq + h) * case.d + dim].to_f32());
                                dot += acc * got;
                                a += acc * acc;
                                b += got * got;
                                worst = worst.max((acc - got).abs());
                                square += (acc - got).powi(2);
                                count += 1;
                            }
                        }
                    }
                    let cosine = dot / (a.sqrt() * b.sqrt());
                    let rmse = (square / count as f64).sqrt();
                    println!(
                        "OPDG1 d={d} window={:?} rows={rows} start={start} band_rows={lo}..{hi} cosine={cosine:.6} max_abs={worst:.6} rmse={rmse:.6} bounds_max={out_max} bounds_rms={out_rms}",
                        window
                    );
                    if cosine < 0.99 {
                        defects.push(format!("band {lo}..{hi} collapsed (cosine {cosine:.6})"));
                    }
                    if worst > out_max {
                        defects.push(format!("band {lo}..{hi} max_abs {worst:.6} > {out_max}"));
                    }
                    if rmse > out_rms {
                        defects.push(format!("band {lo}..{hi} rmse {rmse:.6} > {out_rms}"));
                    }
                }
                ensure!(
                    defects.is_empty(),
                    "DG1 scored prefill d={d} start={start} vs frozen {family} bounds: {}",
                    defects.join("; ")
                );
            }
        }
        Ok(())
    }

    fn bf16_disjoint_window_cell(
        stream: &Arc<CudaStream>,
        lengths: &[usize],
        uniform: bool,
        limits: &serde_json::Value,
    ) -> Result<usize> {
        let rows = lengths.iter().sum();
        let width = 32 * 64;
        let case = Case {
            name: "disjoint-bf16-d64".into(),
            d: 64,
            hq: 32,
            hkv: 32,
            mode: "bidirectional".into(),
            seed: 47,
            rows,
            start: 0,
            keys: rows,
            extent: 0,
            capacity: rows,
            pitch: width + 8,
            scale: Some(0.125),
        };
        let sentinel = bf16::from_f32(-123.5);
        let mut q = vec![sentinel; rows * case.pitch];
        let mut k = vec![sentinel; rows * width];
        let mut v = k.clone();
        let mut offsets = vec![0u32];
        for (tile, &length) in lengths.iter().enumerate() {
            let first = *offsets.last().context("disjoint offsets empty")? as usize;
            for row in first..first + length {
                for head in 0..32 {
                    for col in 0..64 {
                        let position = row + tile * 269;
                        q[row * case.pitch + head * 64 + col] = if uniform {
                            bf16::ZERO
                        } else {
                            case.extended_value(position, head, col, b'q')
                        };
                        k[(head * rows + row) * 64 + col] =
                            case.extended_value(position, head, col, b'k');
                        v[(head * rows + row) * 64 + col] = bf16::from_f32(
                            case.extended_value(position, head, col, b'v').to_f32()
                                + tile as f32 * 0.25,
                        );
                    }
                }
            }
            offsets.push(u32::try_from(first + length)?);
        }
        let mut expected = vec![bf16::ZERO; rows * width];
        let mut expected_lse = vec![0f32; rows * 32];
        let mut defects = 0;
        for (tile, &length) in lengths.iter().enumerate() {
            let (first, end) = (offsets[tile] as usize, offsets[tile + 1] as usize);
            let mut local_k = Vec::with_capacity(length * width);
            let mut local_v = Vec::with_capacity(length * width);
            for head in 0..32 {
                local_k.extend_from_slice(&k[(head * rows + first) * 64..(head * rows + end) * 64]);
                local_v.extend_from_slice(&v[(head * rows + first) * 64..(head * rows + end) * 64]);
            }
            let local_case = Case {
                rows: length,
                keys: length,
                capacity: length,
                ..case.clone()
            };
            let mut local = local_case.binding(stream)?;
            let mut buffers = Buffers {
                q: stream.clone_htod(&q[first * case.pitch..end * case.pitch])?,
                k: stream.clone_htod(&local_k)?,
                v: stream.clone_htod(&local_v)?,
                out: stream.alloc_zeros(length * width)?,
            };
            local_case.run(&mut local, &mut buffers)?;
            let output = stream.clone_dtoh(&buffers.out)?;
            let lse = stream.clone_dtoh(&local.lse)?;
            ensure!(
                output.iter().all(|x| x.is_finite()) && lse.iter().all(|x| x.is_finite()),
                "RUNNER_FAIL serial disjoint-window reference nonfinite"
            );
            expected[first * width..end * width].copy_from_slice(&output);
            expected_lse[first * 32..end * 32].copy_from_slice(&lse);
            if uniform {
                let reference = uniform_reference(&local_case, &local_v);
                let actual: Vec<_> = output.iter().map(|x| x.to_f64()).collect();
                let (maximum, rms) = errors(&actual, &reference, false)?;
                let lse_error = lse
                    .iter()
                    .map(|&x| (f64::from(x) - (length as f64).ln()).abs())
                    .fold(0f64, f64::max);
                let bound = &limits["limits"]["128-bidirectional"];
                let bad = maximum
                    > bound["output_max"]
                        .as_f64()
                        .context("window output max bound")?
                    || rms > bound["output_rms"].as_f64().context("window RMS bound")?
                    || lse_error > bound["lse_max"].as_f64().context("window LSE bound")?;
                defects += usize::from(bad);
                println!(
                    "BF16_WINDOWS_F64 tile={tile} rows={length} output_max={maximum:e} output_rms={rms:e} lse_max={lse_error:e} status={}",
                    if bad { "DEFECT" } else { "PASS" }
                );
            }
        }
        let mut buffers = Buffers {
            q: stream.clone_htod(&q)?,
            k: stream.clone_htod(&k)?,
            v: stream.clone_htod(&v)?,
            out: stream.clone_htod(&vec![sentinel; rows * width + 8])?,
        };
        let mut grouped = case.binding(stream)?;
        grouped.lse = stream.clone_htod(&vec![-123.5f32; rows * 32 + 8])?;
        if lengths.len() > 1 {
            grouped.bind_bf16_windows(&offsets, false)?;
        }
        for graph in [false, true] {
            stream.memset_zeros(&mut buffers.out.slice_mut(..rows * width))?;
            stream.memset_zeros(&mut grouped.lse.slice_mut(..rows * 32))?;
            if graph {
                #[cfg(feature = "cuda")]
                {
                    stream.begin_capture(
                        cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )?;
                    let launched = case.run(&mut grouped, &mut buffers);
                    let captured =
                        stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                    launched?;
                    captured?
                        .context("RUNNER_FAIL disjoint window graph empty")?
                        .launch()?;
                }
                #[cfg(feature = "rocm")]
                {
                    let capture = stream.begin_capture()?;
                    case.run(&mut grouped, &mut buffers)?;
                    capture.finish()?.launch()?;
                }
            } else {
                case.run(&mut grouped, &mut buffers)?;
            }
            let output = stream.clone_dtoh(&buffers.out)?;
            let lse = stream.clone_dtoh(&grouped.lse)?;
            ensure!(
                output.iter().all(|x| x.is_finite())
                    && lse.iter().all(|x| x.is_finite())
                    && output[rows * width..].iter().all(|&x| x == sentinel)
                    && lse[rows * 32..].iter().all(|&x| x == -123.5),
                "RUNNER_FAIL disjoint window guard/nonfinite lengths={lengths:?} graph={graph}"
            );
            let output_bits = output[..rows * width]
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let lse_bits = lse[..rows * 32]
                .iter()
                .zip(&expected_lse)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(output_bits != 0 || lse_bits != 0);
            println!(
                "BF16_WINDOWS lengths={lengths:?} heads=32 d=64 graph={graph} uniform={uniform} output_bit_differences={output_bits} packed_lse_bit_differences={lse_bits} status={}",
                if output_bits == 0 && lse_bits == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
        }
        if lengths == [64, 64] {
            grouped.bind_bf16_windows(&[0, rows as u32], false)?;
            case.run(&mut grouped, &mut buffers)?;
            let wrong = stream.clone_dtoh(&buffers.out)?;
            let differences = wrong[..rows * width]
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(differences > 0, "RUNNER_FAIL merged-window control passed");
            println!(
                "BF16_WINDOWS_CONTROL merged_boundaries=1 output_bit_differences={differences} status=FAIL_AS_REQUIRED"
            );
        }
        Ok(defects)
    }

    fn bf16_disjoint_windows(
        stream: &Arc<CudaStream>,
        limits: &serde_json::Value,
    ) -> Result<usize> {
        let mut defects = 0;
        for lengths in [
            vec![64; 2],
            vec![65; 3],
            vec![1797],
            vec![1797; 2],
            vec![1797; 3],
            vec![1797; 28],
            vec![1, 64, 65, 1797],
        ] {
            defects += bf16_disjoint_window_cell(stream, &lengths, false, limits)?;
        }
        defects += bf16_disjoint_window_cell(stream, &[17, 19], true, limits)?;
        println!("BF16_WINDOWS_RESULT cases=8 modes=2 identity_bit_limit=0 defects={defects}");
        Ok(defects)
    }

    #[cfg(feature = "cuda")]
    #[derive(serde::Deserialize)]
    struct VideoWindowCell {
        lengths: Vec<usize>,
        tau: [f64; 3],
    }

    #[cfg(feature = "cuda")]
    fn video_window_cell(
        stream: &Arc<CudaStream>,
        path: &std::path::Path,
        name: &str,
        cell: &VideoWindowCell,
    ) -> Result<usize> {
        let rows = cell.lengths.iter().sum::<usize>();
        let width = 32 * 64;
        let bytes = std::fs::read(path)?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let input = |key, head_major| -> Result<_> {
            let t = tensors.tensor(key)?;
            ensure!(
                t.dtype() == safetensors::Dtype::BF16 && t.shape() == [rows, 32, 64],
                "invalid video window operand {key}"
            );
            let mut data = vec![bf16::ZERO; rows * width];
            for (i, chunk) in t.data().as_chunks::<2>().0.iter().enumerate() {
                let target = if head_major {
                    ((i / 64 % 32) * rows + i / width) * 64 + i % 64
                } else {
                    i
                };
                data[target] = bf16::from_le_bytes(*chunk);
            }
            Ok(stream.clone_htod(&data)?)
        };
        let mut buffers = Buffers {
            q: input("q", false)?,
            k: input("k", true)?,
            v: input("v", true)?,
            out: stream.clone_htod(&vec![bf16::from_f32(-123.5); rows * width + 8])?,
        };
        let expected = reference_f64(&tensors, "o")?;
        let reference_lse = reference_f64(&tensors, "lse")?;
        ensure!(
            expected.len() == rows * width
                && reference_lse.len() == rows * 32
                && cell.tau.iter().all(|v| v.is_finite() && *v >= 1e-6),
            "invalid D64 reference"
        );
        let case = Case {
            name: name.to_owned(),
            d: 64,
            hq: 32,
            hkv: 32,
            mode: "bidirectional".into(),
            seed: 47,
            rows,
            start: 0,
            keys: rows,
            extent: 0,
            capacity: rows,
            pitch: width,
            scale: Some(0.125),
        };
        let mut op = case.binding(stream)?;
        op.lse = stream.clone_htod(&vec![-123.5f32; rows * 32 + 8])?;
        let mut offsets = vec![0u32];
        for &length in &cell.lengths {
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(length.try_into()?)
                    .context("video window offset overflow")?,
            );
        }
        op.bind_bf16_windows(&offsets, true)?;
        let mut eager: Option<(Vec<bf16>, Vec<f32>)> = None;
        let mut defects = 0;
        for graph in [false, true] {
            stream.memset_zeros(&mut buffers.out.slice_mut(..rows * width))?;
            stream.memset_zeros(&mut op.lse.slice_mut(..rows * 32))?;
            if graph {
                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
                let result = case.run(&mut op, &mut buffers);
                let captured = stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                result?;
                captured?.context("D64 video graph empty")?.launch()?;
            } else {
                case.run(&mut op, &mut buffers)?;
            }
            let o = stream.clone_dtoh(&buffers.out)?;
            let l = stream.clone_dtoh(&op.lse)?;
            ensure!(
                o[rows * width..].iter().all(|v| v.to_f32() == -123.5)
                    && l[rows * 32..].iter().all(|v| *v == -123.5),
                "video attention guard overwritten"
            );
            let values = o[..rows * width]
                .iter()
                .map(|v| v.to_f64())
                .collect::<Vec<_>>();
            let (absolute, rms) = errors(&values, &expected, false)?;
            let (lse, _) = errors(
                &l[..rows * 32]
                    .iter()
                    .map(|v| f64::from(*v))
                    .collect::<Vec<_>>(),
                &reference_lse,
                false,
            )?;
            let issue = absolute > cell.tau[0] || rms > cell.tau[1] || lse > cell.tau[2];
            defects += usize::from(issue);
            println!(
                "VIDEO_D64 {name} graph={graph} max={absolute} rms={rms} lse={lse} tau={:?} defect={issue}",
                cell.tau
            );
            if let Some((prior_o, prior_l)) = eager.take() {
                ensure!(
                    o.iter()
                        .zip(prior_o)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                        && l.iter()
                            .zip(prior_l)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "graph/eager differed {name}"
                );
            } else {
                eager = Some((o, l));
            }
        }
        if name == "boundary" {
            op.bind_bf16_windows(&[0, rows.try_into()?], true)?;
            case.run(&mut op, &mut buffers)?;
            let wrong = stream.clone_dtoh(&buffers.out)?;
            let (bad, rms) = errors(
                &wrong[..rows * width]
                    .iter()
                    .map(|v| v.to_f64())
                    .collect::<Vec<_>>(),
                &expected,
                false,
            )?;
            ensure!(
                bad > cell.tau[0] || rms > cell.tau[1],
                "merged-window mutant escaped"
            );
            println!("VIDEO_D64_CONTROL merged_window max={bad} rms={rms} detected=true");
        }
        Ok(defects)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU lease and publisher-calibrated D64 fixtures"]
    fn video_d64_windows_matches_publisher_floor() -> Result<()> {
        ensure!(
            std::env::var("FF_DENSE_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window missing"
        );
        let root = std::path::PathBuf::from(std::env::var("FF_DENSE_REFERENCE")?);
        #[derive(serde::Deserialize)]
        struct Freeze {
            device: String,
            sm: u32,
            cases: std::collections::BTreeMap<String, VideoWindowCell>,
        }
        let frozen: Freeze = serde_json::from_slice(&std::fs::read(root.join("freeze.json"))?)?;
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        ensure!(
            super::super::cubin::capability(&ctx)? == frozen.sm && ctx.name()? == frozen.device,
            "uncalibrated video attention device"
        );
        for family in ["minimax", "hyperflow"] {
            for block in [0, 35] {
                for batch in [1, 3, 14] {
                    let name = format!("{family}-block{block}-b{batch}");
                    let cell = frozen.cases.get(&name).with_context(|| name.clone())?;
                    ensure!(
                        cell.lengths == vec![1797; batch],
                        "invalid lengths in {name}"
                    );
                }
            }
        }
        for (name, lengths) in [
            ("mixed", &[1, 64, 65, 72, 73, 1797][..]),
            ("uniform", &[17, 19]),
            ("boundary", &[64, 64]),
        ] {
            ensure!(
                frozen.cases.get(name).is_some_and(|c| c.lengths == lengths),
                "missing or invalid {name}"
            );
        }
        // SAFETY: all allocations, copies and launches use this one stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let mut defects = 0;
        for (name, cell) in &frozen.cases {
            defects += video_window_cell(
                &stream,
                &root.join(format!("{name}.safetensors")),
                name,
                cell,
            )?;
        }
        ensure!(defects == 0, "VIDEO_D64 defects={defects}");
        println!(
            "PASS VIDEO_D64 cells={} eager_and_graph=true defects=0",
            frozen.cases.len()
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU lease and independent attention reference fixtures"]
    fn native_prefill_reference_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_DENSE_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window missing"
        );
        let root = std::path::PathBuf::from(std::env::var("FF_DENSE_REFERENCE")?);
        let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(root.join("cases.json"))?)?;
        let limits: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/attention_reference.json"
        ))?;
        ensure!(!cases.is_empty(), "attention fixtures empty");
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        #[cfg(feature = "cuda")]
        // SAFETY: every allocation, launch and copy uses the single test stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let mut defects = mask_controls(&stream, &limits)?;
        defects += bf16_disjoint_windows(&stream, &limits)?;
        for case in &cases {
            let family = if let Some(scale) = case.scale {
                if case.d == 256 && scale == 0.0625 {
                    "e256-legacy".to_string()
                } else {
                    format!("e{}-unit", case.d)
                }
            } else {
                format!("{}-{}", case.d, case.mode)
            };
            let bound = &limits["limits"][family];
            defects += cell(&stream, case, &root, bound, false)?;
            #[cfg(feature = "cuda")]
            {
                use cudarc::driver::sys::CUdevice_attribute as A;
                if case.d == 128
                    && case.mode == "bidirectional"
                    && case.scale.is_none()
                    && ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? >= 8
                {
                    defects += cell(&stream, case, &root, bound, true)?;
                }
            }
            #[cfg(feature = "rocm")]
            {
                if case.d == 128 && case.mode == "bidirectional" && case.scale.is_none() {
                    defects += cell(&stream, case, &root, bound, true)?;
                }
            }
        }
        println!(
            "FFA_HIP_RESULT cells={} defects={defects} frozen_limits=true",
            cases.len()
        );
        ensure!(defects == 0, "native prefill attention DEFECT");
        Ok(())
    }

    #[cfg(feature = "rocm")]
    #[test]
    #[ignore = "authorized HIP window; Flash D128 (64,8)/(56,56), D64 and disjoint windows"]
    fn rocm_flash_attention_gpu() -> Result<()> {
        let limits: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/attention_reference.json"
        ))?;
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let mut defects = bf16_disjoint_windows(&stream, &limits)?;
        let cases = [
            (
                "d128-gqa64-8-causal",
                128,
                64,
                8,
                "causal",
                17,
                15,
                32,
                None,
                "128-causal",
                false,
            ),
            (
                "d128-gqa64-8-bidir",
                128,
                64,
                8,
                "bidirectional",
                33,
                0,
                33,
                None,
                "128-bidirectional",
                false,
            ),
            (
                "d128-mha56-causal",
                128,
                56,
                56,
                "causal",
                17,
                15,
                32,
                None,
                "128-causal",
                false,
            ),
            (
                "d128-mha56-bidir",
                128,
                56,
                56,
                "bidirectional",
                33,
                0,
                33,
                None,
                "128-bidirectional",
                false,
            ),
            (
                "d128-mha56-bidir-single-pv-33",
                128,
                56,
                56,
                "bidirectional",
                33,
                0,
                33,
                None,
                "128-bidirectional",
                true,
            ),
            (
                "d128-mha56-bidir-single-pv-129",
                128,
                56,
                56,
                "bidirectional",
                129,
                0,
                129,
                None,
                "128-bidirectional",
                true,
            ),
            (
                "d64-mha32-bidir-17",
                64,
                32,
                32,
                "bidirectional",
                17,
                0,
                17,
                Some(0.125f32),
                "128-bidirectional",
                false,
            ),
            (
                "d64-mha32-bidir-1",
                64,
                32,
                32,
                "bidirectional",
                1,
                0,
                33,
                Some(0.125f32),
                "128-bidirectional",
                false,
            ),
            (
                "d64-mha32-bidir-129",
                64,
                32,
                32,
                "bidirectional",
                17,
                0,
                129,
                Some(0.125f32),
                "128-bidirectional",
                false,
            ),
            (
                "d256-bidir-scale1",
                256,
                16,
                8,
                "bidirectional",
                17,
                0,
                33,
                Some(1.0f32),
                "e256-unit",
                false,
            ),
            (
                "d256-causal-scale1",
                256,
                16,
                8,
                "causal",
                17,
                15,
                32,
                Some(1.0f32),
                "e256-unit",
                false,
            ),
        ];
        for (name, d, hq, hkv, mode, rows, start, keys, scale, family, single_pv) in cases {
            let capacity = keys + 16;
            let case = Case {
                name: name.into(),
                d,
                hq,
                hkv,
                mode: mode.into(),
                seed: 47,
                rows,
                start,
                keys,
                extent: 0,
                capacity,
                pitch: hq * d + 64,
                scale,
            };
            let mut buffers = case.buffers(&stream)?;
            let mut op = case.binding(&stream)?;
            if single_pv {
                op = op.with_full_single_probability()?;
            }
            case.run(&mut op, &mut buffers)?;
            let eager = stream.clone_dtoh(&buffers.out)?;
            let capture = stream.begin_capture()?;
            case.run(&mut op, &mut buffers)?;
            capture.finish()?.launch()?;
            let graph = stream.clone_dtoh(&buffers.out)?;
            ensure!(
                eager
                    .iter()
                    .zip(&graph)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "DEFECT graph/eager mismatch for {name}"
            );
            let q_host = stream.clone_dtoh(&buffers.q)?;
            let k_host = stream.clone_dtoh(&buffers.k)?;
            let v_host = stream.clone_dtoh(&buffers.v)?;
            let lse_host = stream.clone_dtoh(&op.lse)?;
            let inv_scale = f64::from(scale.unwrap_or_else(|| {
                if d == 256 {
                    0.0625
                } else {
                    std::f32::consts::FRAC_1_SQRT_2 / 8.0
                }
            }));
            let mut ref_out = Vec::with_capacity(rows * hq * d);
            let mut ref_lse = Vec::with_capacity(rows * hq);
            for row in 0..rows {
                for h in 0..hq {
                    let kvh = h * hkv / hq;
                    let valid_keys: Vec<usize> =
                        (0..keys).filter(|&k| visible(&case, row, k)).collect();
                    let mut scores = Vec::with_capacity(valid_keys.len());
                    for &k_idx in &valid_keys {
                        let mut dot = 0.0f64;
                        for dim in 0..d {
                            let qv = q_host[row * case.pitch + h * d + dim].to_f64();
                            let kv = k_host[(kvh * capacity + k_idx) * d + dim].to_f64();
                            dot += qv * kv;
                        }
                        scores.push(dot * inv_scale);
                    }
                    let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - max_score).exp()).collect();
                    let sum: f64 = weights.iter().sum();
                    ref_lse.push(max_score + sum.ln());
                    for dim in 0..d {
                        let acc: f64 = weights
                            .iter()
                            .zip(&valid_keys)
                            .map(|(w, &k_idx)| {
                                (w / sum) * v_host[(kvh * capacity + k_idx) * d + dim].to_f64()
                            })
                            .sum();
                        ref_out.push(acc);
                    }
                }
            }
            let actual: Vec<f64> = eager[..rows * hq * d].iter().map(|v| v.to_f64()).collect();
            let lse_ref = &lse_host;
            let actual_lse: Vec<f64> = (0..rows)
                .flat_map(|r| (0..hq).map(move |h| f64::from(lse_ref[h * rows + r])))
                .collect::<Vec<_>>();
            let (out_max, out_rms) = errors(&actual, &ref_out, scale.is_none())?;
            let (lse_max, _) = errors(&actual_lse, &ref_lse, true)?;
            let (lse_abs, _) = errors(&actual_lse, &ref_lse, false)?;
            let bound = &limits["limits"][family];
            let max_lim = bound["output_max"].as_f64().context("output_max")?;
            let rms_lim = bound["output_rms"].as_f64().context("output_rms")?;
            let lse_lim = bound["lse_max"].as_f64().context("lse_max")?;
            let lse_abs_lim = limits["limits"]["e256-unit"]["lse_max"]
                .as_f64()
                .context("e256-unit lse_max")?;
            let bad = out_max > max_lim
                || out_rms > rms_lim
                || lse_max > lse_lim
                || (scale.is_some() && lse_abs > lse_abs_lim);
            defects += usize::from(bad);
            println!(
                "HIP_FLASH name={name} d={d} hq={hq} hkv={hkv} mode={mode} rows={rows} start={start} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e} status={}",
                if bad { "DEFECT" } else { "PASS" }
            );
            // Negative control: permute V heads and confirm error exceeds the frozen tolerance.
            let mut wrong_v = v_host.clone();
            wrong_v.rotate_left(capacity * d);
            stream.memcpy_htod(&wrong_v, &mut buffers.v)?;
            case.run(&mut op, &mut buffers)?;
            let wrong_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?[..rows * hq * d]
                .iter()
                .map(|v| v.to_f64())
                .collect();
            let (wrong_err, _) = errors(&wrong_actual, &ref_out, scale.is_none())?;
            ensure!(
                wrong_err > max_lim,
                "RUNNER_FAIL head-permutation control did not fail for {name}: err={wrong_err:e}"
            );
            if single_pv && rows == 129 {
                let mut shifted_q = q_host.clone();
                for r in 0..rows {
                    let src = (r + 64) % rows;
                    shifted_q[r * case.pitch..(r + 1) * case.pitch]
                        .copy_from_slice(&q_host[src * case.pitch..(src + 1) * case.pitch]);
                }
                stream.memcpy_htod(&v_host, &mut buffers.v)?;
                stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
                case.run(&mut op, &mut buffers)?;
                let wrong_q_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?[..rows * hq * d]
                    .iter()
                    .map(|v| v.to_f64())
                    .collect();
                let (wq_max, wq_rms) = errors(&wrong_q_actual, &ref_out, true)?;
                let detected = wq_max > max_lim || wq_rms > rms_lim;
                ensure!(
                    detected,
                    "RUNNER_FAIL single-probability Q-row control did not fail for {name}"
                );
                println!(
                    "FFA_SINGLE_PV_CONTROL name={name} max={wq_max:e} rms={wq_rms:e} detected={detected}"
                );
            }
            if d == 128 && !single_pv {
                defects += mask_control(&stream, &case, &limits)?;
            }
        }
        ensure!(defects == 0, "ROCm Flash attention DEFECT count={defects}");
        println!(
            "PASS HIP_FLASH cells={} disjoint_windows=8 defects=0",
            cases.len()
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn d128_q128_native_cubin_is_present_on_sm80_spill_free_and_absent_on_other_arches()
    -> Result<()> {
        let cuobjdump = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
        let symbol = crate::backend::setup::IMAGE_D128_SINGLE_PV_Q128;
        let sms = crate::backend::cuda::cubin::arches();
        ensure!(!sms.is_empty(), "attention_native cubin missing");
        let parse_field = |line: &str, key: &str| -> Option<u32> {
            line.split_whitespace()
                .find_map(|tok| tok.strip_prefix(key)?.parse::<u32>().ok())
        };
        for &sm in sms {
            let bytes = crate::backend::cuda::cubin::bytes("attention_native", sm)
                .with_context(|| format!("attention_native cubin sm_{sm}"))?;
            let path = std::env::temp_dir()
                .join(format!("attn-d128-q128-{}-{sm}.cubin", std::process::id()));
            std::fs::write(&path, bytes).context("write attention_native cubin")?;
            let sass_out = std::process::Command::new(&cuobjdump)
                .arg("-sass")
                .arg(&path)
                .output()
                .context("cuobjdump -sass")?;
            let res_out = std::process::Command::new(&cuobjdump)
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump -res-usage")?;
            let _ = std::fs::remove_file(&path);
            ensure!(
                sass_out.status.success(),
                "cuobjdump -sass sm_{sm} failed: {}",
                String::from_utf8_lossy(&sass_out.stderr)
            );
            ensure!(
                res_out.status.success(),
                "cuobjdump -res-usage sm_{sm} failed: {}",
                String::from_utf8_lossy(&res_out.stderr)
            );
            let sass = String::from_utf8_lossy(&sass_out.stdout);
            let res = String::from_utf8_lossy(&res_out.stdout);
            let marker = format!("Function : {symbol}\n");
            let found = sass.find(&marker).map(|pos| {
                let rest = &sass[pos + marker.len()..];
                let end = rest.find("Function :").unwrap_or(rest.len());
                &rest[..end]
            });
            if sm == 80 {
                let body = found.with_context(|| format!("sm_{sm} missing {symbol}"))?;
                let res_marker = format!("Function {symbol}:");
                let res_line = res
                    .lines()
                    .skip_while(|line| !line.contains(&res_marker))
                    .nth(1)
                    .with_context(|| format!("sm_{sm} missing res-usage for {symbol}"))?;
                let reg = parse_field(res_line, "REG:")
                    .with_context(|| format!("sm_{sm} {symbol} REG missing in {res_line}"))?;
                let stack = parse_field(res_line, "STACK:")
                    .with_context(|| format!("sm_{sm} {symbol} STACK missing in {res_line}"))?;
                let local = parse_field(res_line, "LOCAL:")
                    .with_context(|| format!("sm_{sm} {symbol} LOCAL missing in {res_line}"))?;
                let ops: Vec<&str> = body
                    .split_whitespace()
                    .map(|w| w.trim_end_matches(';'))
                    .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                    .collect();
                let hmma = ops
                    .iter()
                    .filter(|op| op.starts_with("HMMA.16816."))
                    .count();
                let ldsm_m88 = ops
                    .iter()
                    .filter(|op| op.starts_with("LDSM.16.M88.4"))
                    .count();
                let ldsm_mt88 = ops
                    .iter()
                    .filter(|op| op.starts_with("LDSM.16.MT88.4"))
                    .count();
                let spills = ops
                    .iter()
                    .filter(|op| {
                        **op == "STL"
                            || op.starts_with("STL.")
                            || **op == "LDL"
                            || op.starts_with("LDL.")
                    })
                    .count();
                println!(
                    "ATTN_D128_Q128_SASS sm_{sm} HMMA={hmma} LDSM_M88={ldsm_m88} LDSM_MT88={ldsm_mt88} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
                );
                ensure!(
                    hmma >= 256
                        && ldsm_m88 >= 48
                        && ldsm_mt88 >= 32
                        && reg <= 255
                        && stack == 0
                        && local == 0
                        && spills == 0,
                    "sm_{sm} {symbol} HMMA={hmma} LDSM_M88={ldsm_m88} LDSM_MT88={ldsm_mt88} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
                );
            } else {
                ensure!(found.is_none(), "sm_{sm} unexpectedly contains {symbol}");
            }
        }
        Ok(())
    }

    #[test]
    fn q128_qrow_occupancy_accounts_for_double_tile() {
        assert!(Flash::q128_qrow_occupancy_ok(2, 3, 64));
        assert!(Flash::q128_qrow_occupancy_ok(2, 4, 64));
        assert!(!Flash::q128_qrow_occupancy_ok(1, 3, 64));
        assert!(!Flash::q128_qrow_occupancy_ok(0, 0, 64));
        assert!(!Flash::q128_qrow_occupancy_ok(1, 2, 128));
        assert!(Flash::q128_qrow_occupancy_ok(2, 2, 128));
    }

    #[cfg(feature = "cuda")]
    fn sm80_cuobjdump_bin() -> std::path::PathBuf {
        if let Some(home) = std::env::var_os("CUDA_HOME") {
            let candidate = std::path::Path::new(&home).join("bin/cuobjdump");
            if candidate.is_file() {
                return candidate;
            }
        }
        std::path::PathBuf::from("cuobjdump")
    }

    #[cfg(feature = "cuda")]
    struct Sm80RefMask<'a> {
        keys: usize,
        prefix: Option<usize>,
        window_right: Option<usize>,
        image_blocks: Option<&'a [u32]>,
    }

    #[cfg(feature = "cuda")]
    fn sm80_ref_f64(
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        shape: Shape,
        scale: f64,
        mask: Sm80RefMask<'_>,
    ) -> (Vec<f64>, Vec<f64>) {
        let gqa = shape.q_heads / shape.kv_heads;
        let d = shape.head_dim;
        let mut out = vec![0.0f64; shape.rows * shape.q_heads * d];
        let mut lse = vec![0.0f64; shape.q_heads * shape.rows];
        for r in 0..shape.rows {
            let pos = shape.start + r;
            let lo = shape.window_left.map_or(0, |w| pos.saturating_sub(w));
            let hi = if let Some(blocks) = mask.image_blocks {
                let end = blocks[pos * 2 + 1] as usize;
                end.max(pos + 1).min(mask.keys)
            } else if let Some(pref) = mask.prefix {
                pref.max(pos + 1).min(mask.keys)
            } else if let Some(right) = mask.window_right {
                (pos + right + 1).min(mask.keys)
            } else if !shape.causal {
                mask.keys
            } else {
                (pos + 1).min(mask.keys)
            };
            for h in 0..shape.q_heads {
                let kvh = h / gqa;
                let q_off = (r * shape.q_heads + h) * d;
                let mut scores = vec![f64::NEG_INFINITY; mask.keys];
                let mut max_s = f64::NEG_INFINITY;
                for (c, slot) in scores.iter_mut().enumerate().take(hi).skip(lo) {
                    let k_off = (kvh * shape.capacity + c) * d;
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        dot += f64::from(q[q_off + j].to_f32()) * f64::from(k[k_off + j].to_f32());
                    }
                    let s = dot * scale;
                    *slot = s;
                    max_s = max_s.max(s);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    if s.is_finite() {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    } else {
                        *s = 0.0;
                    }
                }
                lse[h * shape.rows + r] = max_s + sum.ln();
                for j in 0..d {
                    let mut acc = 0.0f64;
                    for (c, &w) in scores.iter().enumerate() {
                        if w != 0.0 {
                            let v_off = (kvh * shape.capacity + c) * d;
                            acc += w * f64::from(v[v_off + j].to_f32());
                        }
                    }
                    out[q_off + j] = acc / sum;
                }
            }
        }
        (out, lse)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sm80_164k_plan_and_cubin() -> Result<()> {
        assert_eq!(sm80_164k_plan(80, 512, 166_912), Some((64, 131_072, 256)));
        assert_eq!(sm80_164k_plan(80, 256, 166_912), Some((128, 131_072, 256)));
        assert_eq!(sm80_164k_plan(80, 128, 166_912), None);
        assert_eq!(sm80_164k_plan(80, 512, 101_376), None);
        assert_eq!(sm80_164k_plan(80, 256, 101_376), None);
        assert_eq!(sm80_164k_plan(80, 128, 49_152), None);
        assert_eq!(sm80_164k_plan(80, 64, 166_912), None);
        for sm in [75, 86, 89, 90, 120] {
            for d in [128, 256, 512] {
                assert_eq!(sm80_164k_plan(sm, d, 232_448), None);
            }
        }

        let sm80_syms = [
            "attention_prefill_d512_sm80",
            "attention_prefill_d512_bidirectional_sm80",
            "attention_prefill_d256_sm80",
            "attention_prefill_d256_bidirectional_sm80",
            "attention_prefill_d256_scored_sm80",
            "attention_prefill_d256_bidirectional_scored_sm80",
            "attention_prefill_d256_window_sm80",
            "attention_prefill_d256_symmetric_sm80",
            "attention_prefill_d256_blocks_sm80",
        ];

        if let Some(bytes89) = super::super::cubin::bytes("attention_native", 89) {
            let p89 = std::env::temp_dir()
                .join(format!("attn-sm80-check-89-{}.cubin", std::process::id()));
            std::fs::write(&p89, bytes89)?;
            let out = std::process::Command::new(sm80_cuobjdump_bin())
                .arg("-res-usage")
                .arg(&p89)
                .output()
                .context("cuobjdump sm_89")?;
            let _ = std::fs::remove_file(&p89);
            ensure!(out.status.success());
            let txt = String::from_utf8_lossy(&out.stdout);
            for sym in sm80_syms {
                ensure!(
                    !txt.contains(&format!("Function {sym}:")),
                    "{sym} leaked into sm_89 cubin"
                );
            }
        }

        if !super::super::cubin::arches().contains(&80) {
            return Ok(());
        }
        let bytes = super::super::cubin::bytes("attention_native", 80)
            .context("attention_native sm_80 cubin missing")?;
        ensure!(&bytes[..4] == b"\x7fELF", "sm_80 cubin is not ELF");
        let path =
            std::env::temp_dir().join(format!("attn-sm80-check-80-{}.cubin", std::process::id()));
        std::fs::write(&path, bytes)?;
        let res_out = std::process::Command::new(sm80_cuobjdump_bin())
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage sm_80")?;
        let sass_out = std::process::Command::new(sm80_cuobjdump_bin())
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass sm_80")?;
        let _ = std::fs::remove_file(&path);
        ensure!(res_out.status.success() && sass_out.status.success());
        let res_text = String::from_utf8_lossy(&res_out.stdout);
        let sass_text = String::from_utf8_lossy(&sass_out.stdout);

        for removed in [
            "attention_prefill_d128_sm80",
            "attention_prefill_d128_bidirectional_sm80",
            "attention_prefill_d128_bidirectional_single_pv_sm80",
            "attention_prefill_d128_prefix_sm80",
            "attention_prefill_d128_window_sm80",
        ] {
            ensure!(
                !res_text.contains(&format!("Function {removed}:")),
                "{removed} should not be compiled in sm_80 cubin"
            );
        }

        for sym in sm80_syms {
            let rmarker = format!("Function {sym}:");
            let rrest = res_text
                .find(&rmarker)
                .map(|i| &res_text[i + rmarker.len()..])
                .with_context(|| format!("{sym} missing from sm_80 res-usage"))?;
            let rblock = &rrest[..rrest.find("Function ").unwrap_or(rrest.len())];
            let field = |name: &str| -> Result<u32> {
                rblock
                    .split_whitespace()
                    .find_map(|w| w.strip_prefix(name)?.parse().ok())
                    .with_context(|| format!("{sym} missing {name}"))
            };
            let (reg, stack, local) = (field("REG:")?, field("STACK:")?, field("LOCAL:")?);
            let smarker = format!("Function : {sym}\n");
            let sstart = sass_text
                .find(&smarker)
                .with_context(|| format!("{sym} missing from sm_80 SASS"))?
                + smarker.len();
            let srest = &sass_text[sstart..];
            let sbody = &srest[..srest.find("Function :").unwrap_or(srest.len())];
            let ops: Vec<&str> = sbody
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let hmma = ops
                .iter()
                .filter(|o| o.starts_with("HMMA.16816.F32.BF16"))
                .count();
            let ldgsts = ops.iter().filter(|o| o.starts_with("LDGSTS.")).count();
            let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
            let spills = ops
                .iter()
                .filter(|&&o| {
                    o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
                })
                .count();
            println!(
                "SM80_ATTN_SASS sym={sym} REG={reg} STACK={stack} LOCAL={local} HMMA={hmma} LDGSTS={ldgsts} LDSM={ldsm} SPILLS={spills}"
            );
            ensure!(
                reg <= 255
                    && stack == 0
                    && local == 0
                    && spills == 0
                    && hmma > 0
                    && ldgsts > 0
                    && ldsm > 0,
                "{sym} failed sm_80 SASS/resource gate"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU lease; Ampere sm_80 164-KiB D512/D256 F64 oracle & negative control"]
    fn sm80_164k_attention_matches_oracle_gpu() -> Result<()> {
        let ctx = crate::backend::gpu::CudaContext::new(0)?;
        let sm = super::super::cubin::capability(&ctx)?;
        let optin = super::super::optin_shared_bytes(&ctx)?;
        ensure!(
            sm == 80 && optin >= SM80_D512_SMEM_BYTES as usize,
            "RUNNER_FAIL sm80 164-KiB attention gate requires sm_80 (got sm_{sm}, optin={optin})"
        );
        // SAFETY: all allocations, copies and launches use this one stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let make_vec = |len: usize, seed: usize| -> Vec<bf16> {
            (0..len)
                .map(|i| {
                    bf16::from_f32(
                        (((i * 17 + seed * 31) as f64 * 0.618_033_988_749_894_9).sin() * 0.35)
                            as f32,
                    )
                })
                .collect()
        };

        #[derive(Clone, Copy)]
        enum Sm80Mode {
            Causal,
            Bidir,
            ScoredCausal,
            ScoredBidir,
            ScoredWindow(usize),
            Symmetric(usize, usize),
            Blocks(usize),
        }
        let cases = [
            (
                "d512_causal",
                512usize,
                4usize,
                2usize,
                131usize,
                131usize,
                Sm80Mode::ScoredCausal,
            ),
            ("d512_bidir", 512, 4, 2, 131, 131, Sm80Mode::ScoredBidir),
            ("d256_causal", 256, 4, 2, 197, 197, Sm80Mode::Causal),
            ("d256_bidir", 256, 4, 2, 197, 197, Sm80Mode::Bidir),
            (
                "d256_scored_causal",
                256,
                4,
                2,
                131,
                131,
                Sm80Mode::ScoredCausal,
            ),
            (
                "d256_scored_bidir",
                256,
                4,
                2,
                131,
                131,
                Sm80Mode::ScoredBidir,
            ),
            (
                "d256_window",
                256,
                4,
                2,
                131,
                131,
                Sm80Mode::ScoredWindow(37),
            ),
            (
                "d256_symmetric",
                256,
                4,
                2,
                131,
                131,
                Sm80Mode::Symmetric(29, 31),
            ),
            ("d256_blocks", 256, 4, 2, 131, 131, Sm80Mode::Blocks(43)),
        ];

        for (label, d, hq, hkv, rows, keys, mode) in cases {
            let scored = matches!(
                mode,
                Sm80Mode::ScoredCausal
                    | Sm80Mode::ScoredBidir
                    | Sm80Mode::ScoredWindow(_)
                    | Sm80Mode::Symmetric(_, _)
                    | Sm80Mode::Blocks(_)
            );
            let causal = matches!(
                mode,
                Sm80Mode::Causal
                    | Sm80Mode::ScoredCausal
                    | Sm80Mode::ScoredWindow(_)
                    | Sm80Mode::Blocks(_)
            );
            let window_left = match mode {
                Sm80Mode::ScoredWindow(w) | Sm80Mode::Symmetric(w, _) | Sm80Mode::Blocks(w) => {
                    Some(w)
                }
                _ => None,
            };
            let window_right = match mode {
                Sm80Mode::Symmetric(_, r) => Some(r),
                _ => None,
            };
            let prefix = None;
            let use_blocks = matches!(mode, Sm80Mode::Blocks(_));
            let scale_f64 = if scored && d == 256 {
                0.0825f64
            } else {
                (d as f64).powf(-0.5)
            };
            let scale = scale_f64 as f32;
            let mut flash = if scored {
                let score = Score {
                    scale,
                    window_left,
                    window_right,
                };
                Flash::new_with_score(Arc::clone(&stream), rows, hq, hkv, d, score, keys)?
            } else {
                Flash::new(Arc::clone(&stream), rows, hq, hkv, d)?
            };
            ensure!(
                flash.threads == SM80_164K_THREADS,
                "RUNNER_FAIL expected sm_80 256T path for {label}"
            );
            let q_h = make_vec(rows * hq * d, d + 1);
            let k_h = make_vec(hkv * keys * d, d + 7);
            let v_h = make_vec(hkv * keys * d, d + 13);
            let q_d = stream.clone_htod(&q_h)?;
            let k_d = stream.clone_htod(&k_h)?;
            let v_d = stream.clone_htod(&v_h)?;
            let mut out_d = stream.alloc_zeros::<bf16>(rows * hq * d)?;
            let blocks_h = use_blocks.then(|| {
                let mut b = vec![0u32; rows * 2];
                for pos in 16..64 {
                    b[pos * 2] = 16;
                    b[pos * 2 + 1] = 64;
                }
                for pos in 80..112 {
                    b[pos * 2] = 80;
                    b[pos * 2 + 1] = 112;
                }
                b
            });
            let blocks_d = blocks_h
                .as_ref()
                .map(|b| stream.clone_htod(b))
                .transpose()?;
            let shape = Shape {
                rows,
                start: 0,
                q_heads: hq,
                kv_heads: hkv,
                capacity: keys,
                head_dim: d,
                causal,
                window_left,
            };
            flash.run_masked(Query {
                q: &q_d,
                q_row_stride: hq * d,
                k: &k_d,
                v: &v_d,
                out: &mut out_d,
                shape,
                keys,
                prefix,
                image_blocks: blocks_d.as_ref().map(|b| (b, 0usize)),
            })?;
            let got = stream.clone_dtoh(&out_d)?;
            let got_lse = stream.clone_dtoh(&flash.lse)?;
            let (want, want_lse) = sm80_ref_f64(
                &q_h,
                &k_h,
                &v_h,
                shape,
                scale_f64,
                Sm80RefMask {
                    keys,
                    prefix,
                    window_right,
                    image_blocks: blocks_h.as_deref(),
                },
            );
            let mut max_abs = 0.0f64;
            let mut sq = 0.0f64;
            for (g, &w) in got.iter().zip(&want) {
                let e = (f64::from(g.to_f32()) - w).abs();
                max_abs = max_abs.max(e);
                sq += e * e;
            }
            let rms = (sq / want.len() as f64).sqrt();
            let lse_max = got_lse
                .iter()
                .zip(&want_lse)
                .map(|(&g, &w)| (f64::from(g) - w).abs())
                .fold(0.0f64, f64::max);
            println!(
                "SM80_ATTN_GPU label={label} d={d} max_abs={max_abs:e} rms={rms:e} lse_max={lse_max:e}"
            );
            ensure!(
                max_abs <= 2.5e-2 && rms <= 3.5e-3 && lse_max <= 2.5e-2,
                "DEFECT sm80 {label} max_abs={max_abs:e} rms={rms:e} lse_max={lse_max:e}"
            );
            let mut v_flip = v_h.clone();
            for h in 0..hkv {
                for r in 0..keys {
                    let idx = (h * keys + r) * d + (d - 1);
                    v_flip[idx] = bf16::from_f32(-v_flip[idx].to_f32());
                }
            }
            let v_flip_d = stream.clone_htod(&v_flip)?;
            flash.run_masked(Query {
                q: &q_d,
                q_row_stride: hq * d,
                k: &k_d,
                v: &v_flip_d,
                out: &mut out_d,
                shape,
                keys,
                prefix,
                image_blocks: blocks_d.as_ref().map(|b| (b, 0usize)),
            })?;
            let got_flip = stream.clone_dtoh(&out_d)?;
            let diff = got
                .iter()
                .zip(&got_flip)
                .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
                .fold(0.0f64, f64::max);
            ensure!(
                diff > 0.1,
                "RUNNER_FAIL sm80 last-dim V sign-flip control escaped for {label}: {diff:e}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn d128_bidirectional_rows_cubin_is_spill_free() -> Result<()> {
        struct DropFile(std::path::PathBuf);
        impl Drop for DropFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let arches = super::super::cubin::arches();
        ensure!(!arches.is_empty(), "no CUDA architectures compiled");
        let symbol = "attention_prefill_d128_bidirectional_rows";
        for &sm in arches {
            let bytes = super::super::cubin::bytes("attention_native", sm)
                .with_context(|| format!("attention_native sm_{sm} cubin missing"))?;
            let path = std::env::temp_dir().join(format!(
                "attention-native-rows-sm{sm}-{}.cubin",
                std::process::id()
            ));
            let _guard = DropFile(path.clone());
            std::fs::write(&path, bytes)?;
            let res_out = std::process::Command::new(sm90_cuobjdump_bin())
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump -res-usage")?;
            ensure!(
                res_out.status.success(),
                "cuobjdump -res-usage failed for sm_{sm}: {}",
                String::from_utf8_lossy(&res_out.stderr)
            );
            let res_text = String::from_utf8_lossy(&res_out.stdout);
            let (reg, stack, local) = sm90_function_resources(&res_text, symbol)?;
            let sass_out = std::process::Command::new(sm90_cuobjdump_bin())
                .arg("-sass")
                .arg(&path)
                .output()
                .context("cuobjdump -sass")?;
            ensure!(
                sass_out.status.success(),
                "cuobjdump -sass failed for sm_{sm}: {}",
                String::from_utf8_lossy(&sass_out.stderr)
            );
            let sass_text = String::from_utf8_lossy(&sass_out.stdout);
            let body = sm90_function_sass(&sass_text, symbol)
                .with_context(|| format!("sm_{sm} missing SASS for {symbol}"))?;
            let mut hmma = 0usize;
            let mut spills = 0usize;
            for line in body.lines() {
                let Some((_, rhs)) = line.split_once("*/") else {
                    continue;
                };
                for tok in rhs.split_whitespace() {
                    let op = tok.trim_end_matches(';');
                    if op.starts_with("HMMA.") {
                        hmma += 1;
                    } else if op == "STL"
                        || op.starts_with("STL.")
                        || op == "LDL"
                        || op.starts_with("LDL.")
                    {
                        spills += 1;
                    }
                }
            }
            println!(
                "ATTN_D128_ROWS_SASS sm_{sm} HMMA={hmma} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            let max_reg = if sm == 80 { 168 } else { 255 };
            ensure!(
                hmma > 0 && reg <= max_reg && stack == 0 && local == 0 && spills == 0,
                "sm_{sm} {symbol} HMMA={hmma} REG={reg} (max {max_reg}) STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
        Ok(())
    }
}
