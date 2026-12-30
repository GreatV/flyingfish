use std::sync::Arc;

use crate::backend::gpu::ops::common::{Fp16Fault, fp16_fault};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream};
use anyhow::{Context, Result, ensure};

use super::Flash;
#[cfg(feature = "cuda")]
use super::Score;

#[cfg(feature = "cuda")]
pub(super) struct Sm90Kernel {
    pub(super) function: CudaFunction,
    pub(super) shared: u32,
    pub(super) tiles: u32,
}

#[cfg(feature = "cuda")]
pub(super) struct Sm90Prefill {
    pub(super) shared: u32,
    pub(super) causal: Option<CudaFunction>,
    pub(super) bidir: Option<CudaFunction>,
    pub(super) prefix: Option<CudaFunction>,
    pub(super) window: Option<CudaFunction>,
    pub(super) symmetric: Option<CudaFunction>,
}

const NATIVE_MODULE: &str = if cfg!(feature = "rocm") {
    "attention"
} else {
    "attention_native"
};

/// Resolved attention modules for one `Flash` instance; below sm_80 `attention_native` uses `ff_fp16_store_fault`.
pub(super) struct FlashModules {
    native: Arc<CudaModule>,
    pub(super) native_fault: Fp16Fault,
    #[cfg(feature = "cuda")]
    sm90: Option<Arc<CudaModule>>,
}

impl FlashModules {
    pub(super) fn open(ctx: &Arc<CudaContext>) -> Result<Self> {
        let native = crate::backend::gpu::cubin::module(ctx, NATIVE_MODULE)?;
        let native_fault = fp16_fault(ctx, &native, "attention native")?;
        Ok(Self {
            native,
            native_fault,
            #[cfg(feature = "cuda")]
            sm90: None,
        })
    }

    pub(super) fn bind_native(&self, symbol: &str) -> Result<CudaFunction> {
        crate::backend::gpu::cubin::bind(&self.native, NATIVE_MODULE, symbol)
    }

    pub(super) fn sink_rescale(
        &self,
        ctx: &Arc<CudaContext>,
    ) -> Result<([CudaFunction; 2], Fp16Fault)> {
        #[cfg(feature = "cuda")]
        let module = crate::backend::gpu::cubin::module(ctx, "attention")?;
        #[cfg(feature = "cuda")]
        let module = &module;
        #[cfg(feature = "rocm")]
        let module = {
            let _ = ctx;
            &self.native
        };
        let sink_fault = fp16_fault(ctx, module, "attention sink rescale")?;
        Ok((
            [
                crate::backend::gpu::cubin::bind(module, "attention", "attention_sink_rescale")?,
                crate::backend::gpu::cubin::bind(
                    module,
                    "attention",
                    "attention_sink_rescale_f32",
                )?,
            ],
            sink_fault,
        ))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn bind_sm90(
        &mut self,
        ctx: &Arc<CudaContext>,
        optin: usize,
        name: &str,
        dynamic_shared: u32,
    ) -> Result<CudaFunction> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let module = match &self.sm90 {
            Some(module) => module,
            None => self
                .sm90
                .insert(crate::backend::gpu::cubin::module(ctx, "attention_sm90")?),
        };
        let function = crate::backend::gpu::cubin::bind(module, "attention_sm90", name)?;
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
        crate::backend::gpu::set_max_dynamic_shared_bytes(&function, dynamic_shared)?;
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
}

pub(super) struct Split {
    pub(super) partial: CudaFunction,
    pub(super) merge: CudaFunction,
    pub(super) workspace: CudaSlice<f32>,
    pub(super) capacity: usize,
    pub(super) parts: u32,
    pub(super) chunk: u32,
    pub(super) shared: u32,
}

#[cfg(feature = "cuda")]
pub(super) const SM80_D512_SMEM_BYTES: u32 = 131_072;
#[cfg(feature = "cuda")]
const SM80_D256_SMEM_BYTES: u32 = 131_072;
#[cfg(feature = "cuda")]
pub(super) const SM80_164K_THREADS: u32 = 256;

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
pub(super) fn sm80_native_names(head_dim: usize, score: Option<Score>) -> &'static [&'static str] {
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
pub(super) fn native_d128(heads: usize, kv_heads: usize, head_dim: usize) -> bool {
    head_dim == 128 && kv_heads > 0 && heads.is_multiple_of(kv_heads)
}

// Turing shares one 32 KiB K/V staging buffer (64 KiB total); sm80+ keeps separate K and V (96 KiB).
#[cfg(feature = "cuda")]
pub(super) const fn d256_dynamic_shared_bytes(sm: u32) -> u32 {
    if sm < 80 { 2 * 64 * 256 * 2 } else { 384 * 256 }
}

pub(super) fn check_native_function(
    ctx: &Arc<crate::backend::gpu::CudaContext>,
    function: &CudaFunction,
    name: &str,
    threads: u32,
    dynamic_shared: u32,
    set_dynamic: bool,
) -> Result<i64> {
    let optin = crate::backend::gpu::optin_shared_bytes(ctx)
        .with_context(|| format!("{name} opt-in shared memory limit"))?;
    let res = crate::backend::gpu::KernelResources::attributes(function, dynamic_shared)
        .with_context(|| format!("{name} kernel attributes"))?;
    let block_threads = i32::try_from(threads)?;
    ensure!(
        res.local_bytes == 0
            && (1..=255).contains(&res.registers)
            && res.max_threads_per_block >= block_threads,
        "native prefill {name} resource limit: registers={} local={} max_threads={}",
        res.registers,
        res.local_bytes,
        res.max_threads_per_block
    );
    ensure!(
        res.total_shared_bytes().is_some_and(|total| total <= optin),
        "native prefill {name} shared memory does not fit"
    );
    if set_dynamic {
        crate::backend::gpu::set_max_dynamic_shared_bytes(function, dynamic_shared)?;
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

pub(super) fn split_extent(
    capacity: usize,
    heads: usize,
    resident: usize,
) -> Result<(usize, usize)> {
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

impl Split {
    pub(super) fn partial_resident_units(ctx: &Arc<CudaContext>) -> Result<(usize, usize)> {
        let partial = FlashModules::open(ctx)?.bind_native("attention_partial_d512")?;
        #[cfg(feature = "cuda")]
        {
            use cudarc::driver::sys::CUdevice_attribute as A;
            let partial_shared =
                d512_dynamic_shared_bytes(crate::backend::gpu::cubin::capability(ctx)?);
            crate::backend::gpu::set_max_dynamic_shared_bytes(&partial, partial_shared)?;
            let resident = partial.occupancy_max_active_blocks_per_multiprocessor(
                128,
                partial_shared as usize,
                None,
            )? as usize;
            Ok((
                resident,
                usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?,
            ))
        }
        #[cfg(feature = "rocm")]
        {
            let resident =
                partial.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)? as usize;
            Ok((resident, usize::try_from(ctx.properties.compute_units)?))
        }
    }
}

#[cfg(feature = "rocm")]
impl Split {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        modules: &FlashModules,
        rows: usize,
        heads: usize,
        capacity: usize,
    ) -> Result<Self> {
        let ctx = stream.context();
        let partial = modules.bind_native("attention_partial_d512")?;
        let merge = modules.bind_native("attention_merge_d512")?;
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
            parts <= crate::backend::gpu::max_grid_dim(ctx)?[0] as usize,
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
#[cfg(feature = "cuda")]
pub(super) const fn d512_dynamic_shared_bytes(sm: u32) -> u32 {
    if sm < 80 { 57_344 } else { 90_112 }
}

#[cfg(feature = "cuda")]
impl Split {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        modules: &FlashModules,
        rows: usize,
        heads: usize,
        capacity: usize,
    ) -> Result<Self> {
        use cudarc::driver::sys::CUdevice_attribute as A;
        let ctx = stream.context();
        let partial = modules.bind_native("attention_partial_d512")?;
        let merge = modules.bind_native("attention_merge_d512")?;
        let partial_shared =
            d512_dynamic_shared_bytes(crate::backend::gpu::cubin::capability(ctx)?);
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
            parts <= crate::backend::gpu::max_grid_dim(ctx)?[2] as usize,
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

impl Flash {
    // Compares resident Q-rows/SM: q128_resident * 128 >= baseline_resident * baseline_tile.
    #[cfg(feature = "cuda")]
    pub(super) fn q128_qrow_occupancy_ok(
        q128_resident: u32,
        baseline_resident: u32,
        baseline_tile: usize,
    ) -> bool {
        q128_resident > 0
            && (q128_resident as usize)
                .saturating_mul(crate::backend::gpu::ops::attention::flash::IMAGE_D128_Q128_TILE)
                >= (baseline_resident as usize).saturating_mul(baseline_tile)
    }
    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::gpu) fn set_f16_reference(&mut self, reference: usize) -> Result<()> {
        ensure!(self.geometry[2] == 96, "F16 reference requires D96");
        let name = match reference {
            0 => "attention_prefill_d96_bidirectional_f16",
            1 => "attention_prefill_d96_bidirectional_f16_reload",
            2 => "attention_prefill_d96_bidirectional_f16_padded",
            _ => anyhow::bail!("unknown F16 attention reference {reference}"),
        };
        self.native = vec![self.modules.bind_native(name)?];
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
}
