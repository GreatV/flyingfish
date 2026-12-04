//! QK is INT8 m16n8k32. PV is e4m3 on sm_89, sm_90, and sm_120, and FP16 on sm_80 and sm_86.
//! sm_120 loads Q, K, and V by TMA from lowp_attention_sm120. sm_90 stays on lowp_attention.
//! Dynamic shared memory is 41728 bytes for e4m3 and 49664 bytes for FP16.
//! Setup accepts sm_80, sm_86, sm_89, sm_90, and sm_120.

use crate::backend::cuda::Device;
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
#[cfg(any(feature = "cuda", test))]
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Context, Result, bail, ensure};
use std::sync::Arc;

#[cfg(any(feature = "cuda", test))]
pub(crate) fn lowp_pv_e4m3(arch: &DeviceArchitecture) -> bool {
    matches!(arch, DeviceArchitecture::Cuda(89 | 90 | 120))
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn lowp_attention_supported(arch: &DeviceArchitecture) -> bool {
    matches!(arch, DeviceArchitecture::Cuda(80 | 86 | 89 | 90 | 120))
}

#[cfg(any(feature = "cuda", test))]
const FP8_SHARED: u32 = 41728;
#[cfg(any(feature = "cuda", test))]
const FP16_SHARED: u32 = 49664;
const DIM: usize = 128;

pub(crate) struct LowpKernels {
    pub rotary_q: CudaFunction,
    pub rotary_kv: CudaFunction,
    pub k_mean: CudaFunction,
    pub quantize_k: CudaFunction,
    pub attention: CudaFunction,
    pub fp8: bool,
    pub tma: bool,
    pub shared: u32,
    #[cfg(any(feature = "cuda", test))]
    pub registers: i32,
    #[cfg(any(feature = "cuda", test))]
    pub local_bytes: i32,
    #[cfg(any(feature = "cuda", test))]
    pub resident_blocks: u32,
}

pub(crate) struct LowpBuffers {
    pub q: CudaSlice<i8>,
    pub k: CudaSlice<i8>,
    pub v_e4m3: Option<CudaSlice<u8>>,
    pub q_scale: CudaSlice<f32>,
    pub k_scale: CudaSlice<f32>,
    pub v_scale: Option<CudaSlice<f32>>,
    pub q_bar: Option<CudaSlice<f32>>,
    pub k_mean: CudaSlice<f32>,
}

pub(crate) fn bind(device: &Device) -> Result<LowpKernels> {
    #[cfg(feature = "cuda")]
    {
        let arch = &device.info.arch;
        if lowp_attention_supported(arch) {
            bind_sm89(device)
        } else {
            bail!("low-precision attention is not implemented for capability {arch}")
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        bail!("low-precision attention is not implemented for this backend");
    }
}

#[cfg(feature = "cuda")]
fn bind_sm89(device: &Device) -> Result<LowpKernels> {
    use cudarc::driver::sys::CUfunction_attribute as F;
    let ctx = &device.ctx;
    let norm = super::cubin::module(ctx, "norm")?;
    let module = super::cubin::module(ctx, "lowp_attention")?;
    let fp8 = lowp_pv_e4m3(&device.info.arch);
    let cap = match &device.info.arch {
        DeviceArchitecture::Cuda(cap) => *cap,
        other => bail!("low-precision attention is not implemented for capability {other}"),
    };
    let tma = attention_uses_tma(cap);
    ensure!(!tma || fp8, "low-precision TMA requires e4m3 PV");
    let symbol = if fp8 {
        "attention_lowp_d128_fp8"
    } else {
        "attention_lowp_d128_fp16"
    };
    let attention = if tma {
        super::cubin::module(ctx, attention_cubin(cap))?.load_function(symbol)?
    } else {
        module.load_function(symbol)?
    };
    let registers = attention.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
    let local_bytes = attention.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
    ensure!(
        local_bytes == 0 && registers <= 160,
        "{symbol} registers={registers} local={local_bytes}"
    );
    let shared = if fp8 { FP8_SHARED } else { FP16_SHARED };
    let static_shared = attention.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
    ensure!(static_shared >= 0, "{symbol} static shared {static_shared}");
    let optin = super::optin_shared_bytes(ctx)?;
    let total = usize::try_from(static_shared)? + shared as usize;
    ensure!(
        total <= optin,
        "low-precision attention static {static_shared} + dynamic {shared} exceeds opt-in {optin}"
    );
    super::set_max_dynamic_shared_bytes(&attention, shared)?;
    let resident_blocks =
        attention.occupancy_max_active_blocks_per_multiprocessor(128, shared as usize, None)?;
    ensure!(
        resident_blocks > 0,
        "{symbol} resident blocks {resident_blocks}"
    );
    let rotary_q = if fp8 {
        "rmsnorm_rotary_q_i8"
    } else {
        "rmsnorm_rotary_q_blockmean"
    };
    let bound = LowpKernels {
        rotary_q: norm.load_function(rotary_q)?,
        rotary_kv: norm.load_function("rmsnorm_rotary_kv_lowp")?,
        k_mean: module.load_function("lowp_k_channel_mean")?,
        quantize_k: module.load_function("lowp_k_quantize_i8")?,
        attention,
        fp8,
        tma,
        shared,
        registers,
        local_bytes,
        resident_blocks,
    };
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"low_precision_attention": {
                "symbol": symbol,
                "cubin": attention_cubin(cap),
                "tma": bound.tma,
                "registers": bound.registers,
                "local_bytes": bound.local_bytes,
                "dynamic_shared_bytes": bound.shared,
                "resident_blocks": bound.resident_blocks
            }})
        );
    }
    Ok(bound)
}

fn q_bar_len(rows: usize, heads: usize) -> Result<usize> {
    rows.div_ceil(64)
        .checked_mul(heads)
        .and_then(|tiles| tiles.checked_mul(DIM))
        .context("q block mean")
}

fn k_mean_len(heads: usize) -> Result<usize> {
    heads.checked_mul(DIM).context("k mean")
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn buffer_bytes(rows: usize, heads: usize, fp8: bool) -> Result<usize> {
    let vectors = rows
        .checked_mul(heads)
        .context("low-precision attention rows")?;
    let elements = vectors
        .checked_mul(DIM)
        .context("low-precision attention elements")?;
    let scale_bytes = vectors
        .checked_mul(4)
        .context("low-precision attention scales")?;
    let mean_bytes = k_mean_len(heads)?.checked_mul(4).context("k mean bytes")?;
    if fp8 {
        elements
            .checked_mul(3)
            .and_then(|bytes| bytes.checked_add(scale_bytes.checked_mul(3)?))
            .and_then(|bytes| bytes.checked_add(mean_bytes))
            .context("low-precision attention bytes")
    } else {
        let q_bar_bytes = q_bar_len(rows, heads)?
            .checked_mul(4)
            .context("q block mean bytes")?;
        elements
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(scale_bytes.checked_mul(2)?))
            .and_then(|bytes| bytes.checked_add(q_bar_bytes))
            .and_then(|bytes| bytes.checked_add(mean_bytes))
            .context("low-precision attention bytes")
    }
}

pub(crate) fn allocate(
    s: &Arc<CudaStream>,
    rows: usize,
    heads: usize,
    fp8: bool,
) -> Result<LowpBuffers> {
    let rows_i = i32::try_from(rows).context("low-precision attention rows")?;
    let heads_i = i32::try_from(heads).context("low-precision attention heads")?;
    ensure!(rows_i > 0 && heads_i > 0, "low-precision attention extent");
    let vectors = rows
        .checked_mul(heads)
        .context("low-precision attention rows")?;
    let elements = vectors
        .checked_mul(DIM)
        .context("low-precision attention elements")?;
    let scales = s.alloc_zeros::<f32>(vectors)?;
    Ok(LowpBuffers {
        q: s.alloc_zeros::<i8>(elements)?,
        k: s.alloc_zeros::<i8>(elements)?,
        v_e4m3: if fp8 {
            Some(s.alloc_zeros::<u8>(elements)?)
        } else {
            None
        },
        q_scale: scales,
        k_scale: s.alloc_zeros::<f32>(vectors)?,
        v_scale: if fp8 {
            Some(s.alloc_zeros::<f32>(vectors)?)
        } else {
            None
        },
        q_bar: if fp8 {
            None
        } else {
            Some(s.alloc_zeros::<f32>(q_bar_len(rows, heads)?)?)
        },
        k_mean: s.alloc_zeros::<f32>(k_mean_len(heads)?)?,
    })
}

pub(crate) fn attention_launch(rows: usize, heads: usize, shared: u32) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(rows.div_ceil(64))?, u32::try_from(heads)?, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: shared,
    })
}

pub(crate) fn q_blockmean_launch(rows: usize, heads: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(rows.div_ceil(64))?, u32::try_from(heads)?, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    })
}

pub(crate) fn rope_launch(rows: usize, heads: usize) -> Result<LaunchConfig> {
    let heads_per_block = 8usize;
    Ok(LaunchConfig {
        grid_dim: (
            u32::try_from(
                rows.checked_mul(heads)
                    .context("rope rows")?
                    .div_ceil(heads_per_block),
            )?,
            1,
            1,
        ),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

pub(crate) fn k_channel_mean_launch(heads: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(heads)?, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    })
}

pub(crate) fn k_quantize_launch(rows: usize, heads: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(rows.div_ceil(64))?, u32::try_from(heads)?, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    })
}

#[cfg(any(feature = "cuda", test))]
fn attention_cubin(cap: u32) -> &'static str {
    match cap {
        120 => "lowp_attention_sm120",
        _ => "lowp_attention",
    }
}

#[cfg(any(feature = "cuda", test))]
fn attention_uses_tma(cap: u32) -> bool {
    cap == 120
}

#[cfg(any(feature = "cuda", test))]
fn lowp_tma_u8_geometry(
    base: u64,
    dims: [usize; 3],
    strides_elems: [usize; 2],
    box_dims: [u32; 3],
) -> Result<([u64; 3], [u64; 2], [u32; 3])> {
    ensure!(
        base != 0 && base.is_multiple_of(16),
        "low-precision TMA base 0x{base:x} is not 16-byte aligned"
    );
    ensure!(
        dims.iter().all(|&d| d > 0 && d <= u32::MAX as usize),
        "low-precision TMA dimensions {dims:?} out of range"
    );
    ensure!(
        box_dims[0] == 128 && box_dims.iter().all(|&b| b > 0 && b <= 256),
        "low-precision TMA box {box_dims:?} requires a 128-byte inner slab"
    );
    let mut strides_bytes = [0u64; 2];
    for (dst, elems) in strides_bytes.iter_mut().zip(strides_elems) {
        let bytes = u64::try_from(elems).context("low-precision TMA stride")?;
        ensure!(
            bytes > 0 && bytes.is_multiple_of(16) && bytes < (1u64 << 40),
            "low-precision TMA byte stride {bytes} violates 16B alignment or 40-bit limit"
        );
        *dst = bytes;
    }
    Ok((
        [
            u64::try_from(dims[0])?,
            u64::try_from(dims[1])?,
            u64::try_from(dims[2])?,
        ],
        strides_bytes,
        box_dims,
    ))
}

#[cfg(feature = "cuda")]
#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct LowpTensorMap(cudarc::driver::sys::CUtensorMap);

#[cfg(feature = "cuda")]
unsafe impl crate::backend::gpu::DeviceRepr for LowpTensorMap {}

#[cfg(feature = "cuda")]
fn encode_lowp_tma_u8(
    base: u64,
    dims: [usize; 3],
    strides_elems: [usize; 2],
    box_dims: [u32; 3],
) -> Result<LowpTensorMap> {
    use cudarc::driver::sys::{
        CUresult, CUtensorMap, CUtensorMapDataType, CUtensorMapFloatOOBfill, CUtensorMapInterleave,
        CUtensorMapL2promotion, CUtensorMapSwizzle, cuTensorMapEncodeTiled,
    };
    let (global_dim, global_strides, box_dim) =
        lowp_tma_u8_geometry(base, dims, strides_elems, box_dims)?;
    let element_strides = [1u32, 1, 1];
    let mut map = CUtensorMap { opaque: [0; 16] };
    let status = unsafe {
        cuTensorMapEncodeTiled(
            &mut map,
            CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
            3,
            base as *mut std::ffi::c_void,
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
    Ok(LowpTensorMap(map))
}

#[derive(Clone, Copy)]
pub(crate) struct Fp8Launch<'a> {
    pub q: &'a CudaSlice<i8>,
    pub q_scale: &'a CudaSlice<f32>,
    pub k: &'a CudaSlice<i8>,
    pub k_scale: &'a CudaSlice<f32>,
    pub v: &'a CudaSlice<u8>,
    pub v_scale: &'a CudaSlice<f32>,
    pub out: &'a CudaSlice<half::bf16>,
    pub rows: usize,
    pub heads: usize,
    pub shared: u32,
    pub tma: bool,
}

pub(crate) fn launch_fp8(
    s: &Arc<CudaStream>,
    function: &CudaFunction,
    attn: &Fp8Launch<'_>,
) -> Result<()> {
    let launch = attention_launch(attn.rows, attn.heads, attn.shared)?;
    let rows_i = i32::try_from(attn.rows)?;
    let heads_i = i32::try_from(attn.heads)?;
    if attn.tma {
        launch_fp8_tma(s, function, attn, launch, rows_i, heads_i)?;
    } else {
        unsafe {
            s.launch_builder(function)
                .arg(attn.q)
                .arg(attn.q_scale)
                .arg(attn.k)
                .arg(attn.k_scale)
                .arg(attn.v)
                .arg(attn.v_scale)
                .arg(attn.out)
                .arg(&rows_i)
                .arg(&heads_i)
                .launch(launch)?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn launch_fp8_tma(
    s: &Arc<CudaStream>,
    function: &CudaFunction,
    attn: &Fp8Launch<'_>,
    launch: LaunchConfig,
    rows_i: i32,
    heads_i: i32,
) -> Result<()> {
    use crate::backend::gpu::DevicePtr;
    s.context().bind_to_thread()?;
    let (q_addr, q_guard) = attn.q.device_ptr(s);
    let (k_addr, k_guard) = attn.k.device_ptr(s);
    let (v_addr, v_guard) = attn.v.device_ptr(s);
    let q_stride = attn
        .heads
        .checked_mul(DIM)
        .context("low-precision TMA Q stride")?;
    let kv_stride = attn
        .rows
        .checked_mul(DIM)
        .context("low-precision TMA K stride")?;
    let tmap_q = encode_lowp_tma_u8(
        q_addr,
        [DIM, attn.heads, attn.rows],
        [DIM, q_stride],
        [DIM as u32, 1, 64],
    )?;
    let tmap_k = encode_lowp_tma_u8(
        k_addr,
        [DIM, attn.rows, attn.heads],
        [DIM, kv_stride],
        [DIM as u32, 64, 1],
    )?;
    let tmap_v = encode_lowp_tma_u8(
        v_addr,
        [DIM, attn.rows, attn.heads],
        [DIM, kv_stride],
        [DIM as u32, 64, 1],
    )?;
    unsafe {
        s.launch_builder(function)
            .arg(&tmap_q)
            .arg(&tmap_k)
            .arg(&tmap_v)
            .arg(attn.q_scale)
            .arg(attn.k_scale)
            .arg(attn.v_scale)
            .arg(attn.out)
            .arg(&rows_i)
            .arg(&heads_i)
            .launch(launch)?;
    }
    drop((q_guard, k_guard, v_guard));
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn launch_fp8_tma(
    s: &Arc<CudaStream>,
    function: &CudaFunction,
    attn: &Fp8Launch<'_>,
    launch: LaunchConfig,
    rows_i: i32,
    heads_i: i32,
) -> Result<()> {
    let _ = (s, function, attn, launch, rows_i, heads_i);
    bail!("low-precision TMA is CUDA-only");
}

#[cfg(test)]
#[path = "lowp_attention_tests.rs"]
mod tests;
