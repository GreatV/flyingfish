#[cfg(feature = "cuda")]
use crate::backend::gpu::tma::TensorMapElement;
use crate::backend::gpu::{CudaFunction, LaunchConfig, PushKernelArg};
use crate::backend::gpu::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr};
#[cfg(feature = "cuda")]
use crate::backend::setup::DeviceArchitecture;
use anyhow::Context;
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

mod fp32;
mod native;

use native::{FlashModules, Split, check_native_function, native_d128, split_extent};
#[cfg(all(feature = "cuda", test))]
use native::{SM80_164K_THREADS, SM80_D512_SMEM_BYTES};
#[cfg(feature = "cuda")]
use native::{Sm90Kernel, Sm90Prefill, sm80_native_names};
#[cfg(feature = "cuda")]
use native::{d256_dynamic_shared_bytes, d512_dynamic_shared_bytes};

#[cfg(feature = "cuda")]
pub(crate) use fp32::{F32Attention, F32Mask};
#[cfg(feature = "cuda")]
pub(crate) use native::sm80_164k_plan;

/// One attention problem: `rows` query rows at absolute positions
/// `[start, start + rows)` against the head-major KV caches of `capacity`
/// positions. Q rows are `q_heads * head_dim` wide with head stride `head_dim`;
/// the row pitch is stated at the call site.
pub use crate::backend::gpu::ops::attention::verification::Shape;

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

/// Inclusive radii for a bidirectional window of `window` tokens: keys `q-left..=q+right`.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn window_radii(window: usize) -> (usize, usize) {
    (window.div_ceil(2) - 1, window / 2)
}

pub struct Flash {
    stream: Arc<CudaStream>,
    modules: FlashModules,
    pub(in crate::backend::gpu) lse: CudaSlice<f32>,
    /// `attention_sink_rescale` (BF16 sinks) and `attention_sink_rescale_f32`.
    sink_rescale: [CudaFunction; 2],
    sink_fault: crate::backend::gpu::ops::common::Fp16Fault,
    native: Vec<CudaFunction>,
    #[cfg(feature = "cuda")]
    sm90_prefill: Option<Box<Sm90Prefill>>,
    #[cfg(feature = "cuda")]
    sm90_d64_windows: Option<Sm90Kernel>,
    geometry: [usize; 3],
    score: Option<Score>,
    tile: usize,
    bidir_tile: usize,
    bidir_threads: u32,
    shared: u32,
    threads: u32,
    split: Option<Split>,
    windows: Option<Box<Windows>>,
    position: u64,
    position_limit: u32,
    #[cfg(feature = "cuda")]
    full_q128: Option<CudaFunction>,
}

#[cfg(any(feature = "rocm", test))]
fn probe_rocm_single_pv_tile(
    name: &str,
    info: &crate::backend::setup::DeviceInfo,
    res: crate::backend::gpu::KernelResources,
    previous: usize,
) -> Result<usize> {
    ensure!(
        res.local_bytes == 0,
        "{name} requires zero private-segment bytes, probed {}",
        res.local_bytes
    );
    ensure!(
        res.registers > 0 && res.registers <= 256,
        "{name} requires 1..=256 VGPRs per wave32 thread, probed {}",
        res.registers
    );
    let shared_bytes = res.total_shared_bytes().with_context(|| {
        format!(
            "{name} reported invalid static LDS bytes {}",
            res.static_shared_bytes
        )
    })?;
    let min_blocks = info.derived_min_blocks(2, shared_bytes);
    ensure!(
        shared_bytes <= info.shared_bytes
            && shared_bytes <= info.optin_shared_bytes
            && min_blocks >= 2,
        "{name} static LDS {shared_bytes} B exceeds 2-block budget (sm_shared={} B, shared={} B, opt-in={} B)",
        info.sm_shared_bytes,
        info.shared_bytes,
        info.optin_shared_bytes
    );
    ensure!(
        res.resident_blocks >= min_blocks && res.resident_blocks >= previous,
        "{name} resident workgroups per WGP={} (min_blocks={min_blocks}, previous={previous}, LDS={shared_bytes}, VGPRs={}) is below required {min_blocks}; refusing 32-row fallback",
        res.resident_blocks,
        res.registers
    );
    Ok(64)
}

struct Windows {
    symbol: &'static str,
    offsets: CudaSlice<u32>,
    rows: usize,
    count: u32,
    tiles: u32,
    shared: u32,
    #[cfg(feature = "rocm")]
    threads: u32,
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
    pub(in crate::backend::gpu) fn allocated_bytes(&self) -> usize {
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
            let (resident, units) = Split::partial_resident_units(stream.context())?;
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
            Ok(match head_dim {
                128 | 512 => 32,
                256 => 64,
                _ => 16,
            })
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
            let sm = crate::backend::gpu::cubin::capability(ctx)?;
            let arch = DeviceArchitecture::Cuda(sm);
            let optin = crate::backend::gpu::optin_shared_bytes(ctx)?;
            if arch.hopper(optin).d128_eligible() {
                let single_pv = this.modules.bind_sm90(
                    ctx,
                    optin,
                    SM90_D128_SINGLE_PV,
                    SM90_D128_SMEM_BYTES,
                )?;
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
                let function = this.modules.bind_native(name)?;
                let registers = function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
                let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
                let shared = function.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
                ensure!(
                    local == 0 && registers <= 255,
                    "{name} registers={registers} local={local}"
                );
                ensure!(
                    shared + this.shared as i32 <= i32::try_from(optin)?,
                    "single-probability attention shared memory exceeds capacity"
                );
                crate::backend::gpu::set_max_dynamic_shared_bytes(&function, this.shared)?;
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
                if DeviceArchitecture::Cuda(sm).image_d128_q128_eligible(optin) {
                    let q128_name = IMAGE_D128_SINGLE_PV_Q128;
                    let q128_shared = IMAGE_D128_Q128_SMEM_BYTES;
                    let q128 = this.modules.bind_native(q128_name)?;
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
                        q128_resident as usize * IMAGE_D128_Q128_TILE,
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
            const ROCM_SINGLE_PV_THREADS: u32 = 256;
            let mut this = self;
            let ctx = this.stream.context();
            let name = "attention_prefill_d128_bidirectional_single_pv";
            let function = this.modules.bind_native(name)?;
            check_native_function(ctx, &function, name, ROCM_SINGLE_PV_THREADS, 0, true)?;
            let info = crate::backend::gpu::device_info(ctx)?;
            let res = crate::backend::gpu::KernelResources::query(
                &function,
                &info,
                ROCM_SINGLE_PV_THREADS,
                0,
            )?;
            let previous = crate::backend::gpu::KernelResources::query(
                &this.native[1],
                &info,
                this.bidir_threads,
                0,
            )?
            .resident_blocks;
            this.bidir_tile = probe_rocm_single_pv_tile(name, &info, res, previous)?;
            this.bidir_threads = ROCM_SINGLE_PV_THREADS;
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "{}",
                    serde_json::json!({"attention_probability": {
                        "symbol": name,
                        "registers": res.registers,
                        "local_bytes": res.local_bytes,
                        "shared_bytes": res.static_shared_bytes,
                        "resident_blocks": res.resident_blocks,
                        "previous_resident_blocks": previous,
                        "tile": this.bidir_tile,
                        "threads": this.bidir_threads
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
            (capacity, |s, n| s.alloc_zeros(n).context("Flash LSE")),
        )
    }

    /// LSE occupies the prefix of the caller's workspace.
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn with_workspace(
        stream: Arc<CudaStream>,
        rows: usize,
        [heads, kv, dim]: [usize; 3],
        storage: impl FnOnce(&Arc<CudaStream>, usize) -> Result<CudaSlice<f32>>,
    ) -> Result<Self> {
        ensure!(
            matches!(dim, 128 | 256),
            "unsupported workspace head dimension"
        );
        Self::bind(stream, rows, heads, kv, dim, None, (rows, storage))
    }

    fn bind(
        stream: Arc<CudaStream>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        score: Option<Score>,
        (capacity, storage): (
            usize,
            impl FnOnce(&Arc<CudaStream>, usize) -> Result<CudaSlice<f32>>,
        ),
    ) -> Result<Self> {
        let base_tile = Self::tile(head_dim)?;
        #[cfg(feature = "cuda")]
        let sm = crate::backend::gpu::cubin::capability(stream.context())?;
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
        let modules = FlashModules::open(stream.context())?;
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
                    heads <= crate::backend::gpu::max_grid_dim(ctx)?[1] as usize,
                    "prefill heads exceed grid limit"
                );
                let optin = crate::backend::gpu::optin_shared_bytes(ctx)?;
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
                let mut functions = Vec::with_capacity(names.len());
                for name in names {
                    let function = modules.bind_native(name)?;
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
            let threads = if matches!(head_dim, 256 | 512) {
                256u32
            } else {
                128u32
            };
            let ctx = stream.context();
            ctx.require_wmma().context("native prefill attention")?;
            let [max_grid_x, max_grid_y, _] = crate::backend::gpu::max_grid_dim(ctx)?;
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
            let functions = names
                .iter()
                .map(|name| {
                    let function = modules.bind_native(name)?;
                    check_native_function(ctx, &function, name, threads, 0, true)?;
                    Ok(function)
                })
                .collect::<Result<Vec<_>>>()?;
            (tile, dynamic_shared, threads, functions)
        };
        #[cfg(feature = "cuda")]
        let mut modules = modules;
        #[cfg(feature = "cuda")]
        let sm90_prefill = if head_dim == 128 && score.is_none() {
            let ctx = stream.context();
            let optin = crate::backend::gpu::optin_shared_bytes(ctx)?;
            if DeviceArchitecture::Cuda(sm).hopper(optin).d128_eligible() {
                let causal =
                    Some(modules.bind_sm90(ctx, optin, SM90_D128_CAUSAL, SM90_D128_SMEM_BYTES)?);
                if (heads, kv_heads) == (32, 4) {
                    Some(Sm90Prefill {
                        shared: SM90_D128_SMEM_BYTES,
                        causal,
                        bidir: None,
                        prefix: None,
                        window: Some(modules.bind_sm90(
                            ctx,
                            optin,
                            SM90_D128_WINDOW,
                            SM90_D128_SMEM_BYTES,
                        )?),
                        symmetric: None,
                    })
                } else {
                    Some(Sm90Prefill {
                        shared: SM90_D128_SMEM_BYTES,
                        causal,
                        bidir: Some(modules.bind_sm90(
                            ctx,
                            optin,
                            SM90_D128_BIDIR,
                            SM90_D128_SMEM_BYTES,
                        )?),
                        prefix: Some(modules.bind_sm90(
                            ctx,
                            optin,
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
            let optin = crate::backend::gpu::optin_shared_bytes(ctx)?;
            if DeviceArchitecture::Cuda(sm).hopper(optin).d256_eligible() {
                let has_window = score.as_ref().is_some_and(|s| s.window_left.is_some());
                Some(Sm90Prefill {
                    shared: SM90_D256_SMEM_BYTES,
                    causal: (!has_window)
                        .then(|| {
                            modules.bind_sm90(ctx, optin, SM90_D256_CAUSAL, SM90_D256_SMEM_BYTES)
                        })
                        .transpose()?,
                    bidir: Some(modules.bind_sm90(
                        ctx,
                        optin,
                        SM90_D256_BIDIR,
                        SM90_D256_SMEM_BYTES,
                    )?),
                    prefix: None,
                    window: has_window
                        .then(|| {
                            modules.bind_sm90(ctx, optin, SM90_D256_WINDOW, SM90_D256_SMEM_BYTES)
                        })
                        .transpose()?,
                    symmetric: Some(modules.bind_sm90(
                        ctx,
                        optin,
                        SM90_D256_SYMMETRIC,
                        SM90_D256_SMEM_BYTES,
                    )?),
                })
            } else {
                None
            }
        } else if head_dim == 512 {
            let ctx = stream.context();
            let optin = crate::backend::gpu::optin_shared_bytes(ctx)?;
            if DeviceArchitecture::Cuda(sm).hopper(optin).d512_eligible() {
                Some(Sm90Prefill {
                    shared: SM90_D512_SMEM_BYTES,
                    causal: Some(modules.bind_sm90(
                        ctx,
                        optin,
                        SM90_D512_CAUSAL,
                        SM90_D512_SMEM_BYTES,
                    )?),
                    bidir: Some(modules.bind_sm90(
                        ctx,
                        optin,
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
            Some(Split::new(&stream, &modules, rows, heads, capacity)?)
        } else {
            None
        };
        let (sink_rescale, sink_fault) = modules.sink_rescale(stream.context())?;
        let lse = storage(&stream, elements)?;
        Ok(Self {
            stream,
            modules,
            lse,
            sink_rescale,
            sink_fault,
            native,
            #[cfg(feature = "cuda")]
            sm90_prefill: sm90_prefill.map(Box::new),
            #[cfg(feature = "cuda")]
            sm90_d64_windows: None,
            geometry: [heads, kv_heads, head_dim],
            score,
            tile,
            bidir_tile: tile,
            bidir_threads: threads,
            shared: dynamic_shared,
            threads,
            split,
            windows: None,
            position: 0,
            position_limit: 0,
            #[cfg(feature = "cuda")]
            full_q128: None,
        })
    }

    #[cfg(any(feature = "cuda", test))]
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
            let name = match head_dim {
                16 => "attention_prefill_d16_bidirectional_f16",
                64 => "attention_prefill_d64_bidirectional_f16",
                96 => "attention_prefill_d96_bidirectional_f16",
                _ => anyhow::bail!(
                    "HIP F16 prefill attention is unsupported for head dimension {head_dim}"
                ),
            };
            let _ = (tile, dynamic_shared);
            let modules = FlashModules::open(stream.context())?;
            let native = vec![modules.bind_native(name)?];
            let lse = stream.alloc_zeros(elements)?;
            let (sink_rescale, sink_fault) = modules.sink_rescale(stream.context())?;
            Ok(Self {
                stream,
                modules,
                lse,
                sink_rescale,
                sink_fault,
                native,
                geometry: [heads, kv_heads, head_dim],
                score: Some(score),
                tile: 16,
                bidir_tile: 16,
                bidir_threads: 128,
                shared: 0,
                threads: 128,
                split: None,
                windows: None,
                position: 0,
                position_limit: 0,
            })
        }
        #[cfg(feature = "cuda")]
        {
            let modules = FlashModules::open(stream.context())?;
            let native = {
                let ctx = stream.context();
                ensure!(
                    heads <= crate::backend::gpu::max_grid_dim(ctx)?[1] as usize,
                    "prefill heads exceed grid limit"
                );
                let name = match head_dim {
                    16 => "attention_prefill_d16_bidirectional_f16",
                    64 => "attention_prefill_d64_bidirectional_f16",
                    96 => "attention_prefill_d96_bidirectional_f16",
                    _ => unreachable!(),
                };
                let function = modules.bind_native(name)?;
                let info = crate::backend::gpu::device_info(ctx)?;
                let res = crate::backend::gpu::KernelResources::query(
                    &function,
                    &info,
                    128,
                    dynamic_shared,
                )?;
                ensure!(
                    res.fits(&info, 128, 1),
                    "native prefill {name} resource limit: registers={} local={} shared={}+{} threads={} resident={}",
                    res.registers,
                    res.local_bytes,
                    res.dynamic_shared_bytes,
                    res.static_shared_bytes,
                    res.max_threads_per_block,
                    res.resident_blocks
                );
                vec![function]
            };
            let lse = stream.alloc_zeros(elements)?;
            let (sink_rescale, sink_fault) = modules.sink_rescale(stream.context())?;
            Ok(Self {
                stream,
                modules,
                lse,
                sink_rescale,
                sink_fault,
                native,
                sm90_prefill: None,
                sm90_d64_windows: None,
                geometry: [heads, kv_heads, head_dim],
                score: Some(score),
                tile,
                bidir_tile: tile,
                bidir_threads: 128,
                shared: dynamic_shared,
                threads: 128,
                split: None,
                windows: None,
                position: 0,
                position_limit: 0,
                full_q128: None,
            })
        }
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
            let sm = crate::backend::gpu::cubin::capability(ctx)
                .context("D64 window compute capability")?;
            let optin = crate::backend::gpu::optin_shared_bytes(ctx)?;
            let arch = DeviceArchitecture::Cuda(sm);
            let longest = offsets
                .windows(2)
                .map(|v| v[1].saturating_sub(v[0]))
                .max()
                .unwrap_or(0);
            if arch.hopper(optin).d64_windows(video, longest) {
                let (rows, count, tiles) = Self::window_geometry(
                    offsets,
                    i32::MAX as u32,
                    self.geometry[0],
                    self.lse.len(),
                    128,
                )?;
                let [max_grid_x, _, max_grid_z] = crate::backend::gpu::max_grid_dim(ctx)?;
                ensure!(
                    count <= max_grid_z && tiles <= max_grid_x,
                    "attention windows exceed device grid limits"
                );
                let function = match self.sm90_d64_windows.take() {
                    Some(previous) => previous.function,
                    None => self.modules.bind_sm90(
                        ctx,
                        optin,
                        SM90_D64_WINDOWS_SINGLE_PV,
                        SM90_D64_SMEM_BYTES,
                    )?,
                };
                let offsets = self.stream.clone_htod(offsets)?;
                self.sm90_d64_windows = Some(Sm90Kernel {
                    function,
                    shared: SM90_D64_SMEM_BYTES,
                    tiles,
                });
                self.windows = Some(Box::new(Windows {
                    symbol: SM90_D64_WINDOWS_SINGLE_PV,
                    offsets,
                    rows,
                    count,
                    tiles,
                    shared: SM90_D64_SMEM_BYTES,
                }));
                return Ok(());
            }
            self.sm90_d64_windows = None;
            let (symbol, tile, shared) = arch.vae_d64_window_plan(video, longest, optin);
            self.bind_windows(offsets, i32::MAX as u32, symbol, tile, shared)
        }
        #[cfg(feature = "rocm")]
        {
            if video {
                return self.bind_windows(offsets, i32::MAX as u32, VAE_D64_WMMA, 128, 0);
            }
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
        name: &'static str,
        tile: u32,
        shared: u32,
    ) -> Result<()> {
        let (rows, count, tiles) =
            Self::window_geometry(offsets, max_rows, self.geometry[0], self.lse.len(), tile)?;
        let ctx = self.stream.context();
        let [max_grid_x, _, max_grid_z] = crate::backend::gpu::max_grid_dim(ctx)?;
        ensure!(
            count <= max_grid_z && tiles <= max_grid_x,
            "attention windows exceed device grid limits"
        );
        let already_bound = self
            .windows
            .as_ref()
            .is_some_and(|w| w.symbol == name && w.shared == shared)
            && self.native.len() >= 2;
        #[cfg(feature = "rocm")]
        let threads = if name == VAE_D64_WMMA { 256 } else { 128 };
        #[cfg(feature = "cuda")]
        let threads = 128;
        if !already_bound {
            let function = self.modules.bind_native(name)?;
            let set_dynamic = shared > self.shared;
            let active = check_native_function(ctx, &function, name, threads, shared, set_dynamic)?;
            #[cfg(feature = "cuda")]
            if name == VAE_D64_SINGLE_PV || name == VAE_D64_SINGLE_PV_Q128 {
                let residual = self.modules.bind_native(VAE_D64_WINDOWS)?;
                let previous = check_native_function(
                    ctx,
                    &residual,
                    VAE_D64_WINDOWS,
                    128,
                    self.shared,
                    false,
                )?;
                ensure!(
                    active * i64::from(tile) >= previous * 64,
                    "{name} resident Q rows/SM {} below {VAE_D64_WINDOWS} {}",
                    active * i64::from(tile),
                    previous * 64
                );
            }
            #[cfg(feature = "rocm")]
            let _ = active;
            if self.native.len() == 1 {
                self.native.push(function);
            } else {
                self.native[1] = function;
            }
        }
        let offsets = self.stream.clone_htod(offsets)?;
        self.windows = Some(Box::new(Windows {
            symbol: name,
            offsets,
            rows,
            count,
            tiles,
            shared,
            #[cfg(feature = "rocm")]
            threads,
        }));
        Ok(())
    }

    #[cfg(any(feature = "cuda", test))]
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
        crate::backend::gpu::ops::common::run_fp16_fault(
            &self.modules.native_fault,
            &self.stream,
            || unsafe {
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
                Ok(())
            },
        )?;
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
            let tmap_q = TensorMapElement::Bf16.encode_3d(
                q,
                [64, shape.q_heads, shape.rows],
                [64, q_row_stride],
                [64, 1, 64],
            )?;
            let tmap_k = TensorMapElement::Bf16.encode_3d(
                k,
                [64, shape.rows, shape.kv_heads],
                [64, shape.capacity * 64],
                [64, 128, 1],
            )?;
            let tmap_v = TensorMapElement::Bf16.encode_3d(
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
                let tmap_q = TensorMapElement::Bf16.encode_3d(
                    q,
                    [d, shape.q_heads, shape.rows],
                    [d, q_row_stride],
                    [64, 1, 64],
                )?;
                let tmap_k = TensorMapElement::Bf16.encode_3d(
                    k,
                    [d, kv_rows, shape.kv_heads],
                    [d, shape.capacity * d],
                    [64, bk, 1],
                )?;
                let tmap_v = TensorMapElement::Bf16.encode_3d(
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
                crate::backend::gpu::ops::common::run_fp16_fault(
                    &self.modules.native_fault,
                    &self.stream,
                    || unsafe {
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
                        Ok(())
                    },
                )?;
                return Ok(());
            }
        }
        let extent = shape.window_left.or(prefix).unwrap_or(keys) as u32;
        crate::backend::gpu::ops::common::run_fp16_fault(
            &self.modules.native_fault,
            &self.stream,
            || unsafe {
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
                        #[cfg(feature = "cuda")]
                        block_dim: (128, 1, 1),
                        #[cfg(feature = "rocm")]
                        block_dim: (windows.threads, 1, 1),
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
                    && shape.rows >= IMAGE_D128_Q128_TILE
                    && let Some(q128) = &self.full_q128
                {
                    drop(launch);
                    let mut q128_launch = self.stream.launch_builder(q128);
                    q128_launch.arg(&args).arg(&extent);
                    q128_launch.launch(LaunchConfig {
                        grid_dim: (
                            shape.rows.div_ceil(IMAGE_D128_Q128_TILE) as u32,
                            shape.q_heads as u32,
                            1,
                        ),
                        block_dim: (IMAGE_D128_Q128_THREADS, 1, 1),
                        shared_mem_bytes: IMAGE_D128_Q128_SMEM_BYTES,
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
                let (row_tile, block_threads) = if !window && !bidirectional_only && mode == 1 {
                    (self.bidir_tile, self.bidir_threads)
                } else {
                    (self.tile, self.threads)
                };
                launch.launch(LaunchConfig {
                    grid_dim: (
                        shape.rows.div_ceil(row_tile) as u32,
                        shape.q_heads as u32,
                        1,
                    ),
                    block_dim: (block_threads, 1, 1),
                    shared_mem_bytes: self.shared,
                })?;
                Ok(())
            },
        )?;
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
    #[cfg(feature = "cuda")]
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
        crate::backend::gpu::ops::common::run_fp16_fault(
            &self.sink_fault,
            &self.stream,
            || unsafe {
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
                Ok(())
            },
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const IMAGE_D128_RESIDUAL: &str = "attention_prefill_d128_bidirectional";
#[cfg(feature = "cuda")]
pub(crate) const IMAGE_D128_SINGLE_PV: &str = "attention_prefill_d128_bidirectional_single_pv";
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const CONDITIONER_D128: &str = "attention_prefill_d128";
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const VAE_D64_WINDOWS: &str = "attention_prefill_d64_bidirectional_windows";
#[cfg(feature = "rocm")]
const VAE_D64_WMMA: &str = "attention_prefill_d64_bidirectional_windows_wmma";
#[cfg(feature = "cuda")]
pub(crate) const VAE_D64_SINGLE_PV: &str = "attention_prefill_d64_bidirectional_windows_single_pv";
#[cfg(feature = "cuda")]
pub(crate) const VAE_D64_SINGLE_PV_Q128: &str =
    "attention_prefill_d64_bidirectional_windows_single_pv_q128";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_SINGLE_PV: &str = "attention_sm90_d128_bidir_single_pv";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_CAUSAL: &str = "attention_sm90_d128_causal";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_BIDIR: &str = "attention_sm90_d128_bidir";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_PREFIX: &str = "attention_sm90_d128_prefix";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_WINDOW: &str = "attention_sm90_d128_window";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D256_CAUSAL: &str = "attention_sm90_d256_causal";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D256_BIDIR: &str = "attention_sm90_d256_bidir";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D256_WINDOW: &str = "attention_sm90_d256_window";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D256_SYMMETRIC: &str = "attention_sm90_d256_symmetric";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D512_CAUSAL: &str = "attention_sm90_d512_causal";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D512_BIDIR: &str = "attention_sm90_d512_bidir";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D64_WINDOWS_SINGLE_PV: &str = "attention_sm90_d64_bidir_windows_single_pv";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_SMEM_BYTES: u32 = 229_504;
#[cfg(feature = "cuda")]
pub(crate) const SM90_D256_SMEM_BYTES: u32 = 196_736;
#[cfg(feature = "cuda")]
pub(crate) const SM90_D512_SMEM_BYTES: u32 = 213_120;
#[cfg(feature = "cuda")]
pub(crate) const SM90_D64_SMEM_BYTES: u32 = 147_712;

#[cfg(feature = "cuda")]
pub(crate) const IMAGE_D128_SINGLE_PV_Q128: &str =
    "attention_prefill_d128_bidirectional_single_pv_q128";
#[cfg(feature = "cuda")]
pub(crate) const IMAGE_D128_Q128_THREADS: u32 = 128;
/// The Q tile (128 rows), the K and V tiles (64 keys each) of D=128 BF16, then four F32 row peaks a
/// thread.
#[cfg(feature = "cuda")]
pub(crate) const IMAGE_D128_Q128_SMEM_BYTES: u32 =
    (128 + 64 + 64) * 128 * 2 + IMAGE_D128_Q128_THREADS * 4 * 4;
#[cfg(feature = "cuda")]
pub(crate) const IMAGE_D128_Q128_TILE: usize = 128;

#[cfg(feature = "cuda")]
impl crate::backend::setup::Hopper {
    pub(crate) fn d128_eligible(self) -> bool {
        self.fits(SM90_D128_SMEM_BYTES as usize)
    }

    pub(crate) fn d256_eligible(self) -> bool {
        self.fits(SM90_D256_SMEM_BYTES as usize)
    }

    pub(crate) fn d512_eligible(self) -> bool {
        self.fits(SM90_D512_SMEM_BYTES as usize)
    }

    pub(crate) fn d64_windows(self, video: bool, longest: u32) -> bool {
        video && longest > 64 && self.fits(SM90_D64_SMEM_BYTES as usize)
    }
}

#[cfg(feature = "cuda")]
impl crate::backend::setup::DeviceArchitecture {
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn vae_d64_window_symbol(&self, video: bool) -> &'static str {
        match self {
            Self::Cuda(sm) if video && *sm >= 75 => VAE_D64_SINGLE_PV,
            _ => VAE_D64_WINDOWS,
        }
    }

    /// Returns `(symbol, q_tile_rows, dynamic_shared_bytes)` for grouped BF16 D64 windows.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn vae_d64_window_plan(
        &self,
        video: bool,
        longest_window: u32,
        optin_shared_bytes: usize,
    ) -> (&'static str, u32, u32) {
        if (matches!(self, Self::Cuda(80)) || self.sm12x_family())
            && video
            && longest_window > 64
            && optin_shared_bytes >= 33_792
        {
            (VAE_D64_SINGLE_PV_Q128, 128, 32_768)
        } else {
            (self.vae_d64_window_symbol(video), 64, 24_576)
        }
    }

    /// Image D128 full attention. sm75+ keeps the single-probability body.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn image_d128_full_symbol(&self) -> &'static str {
        match self {
            Self::Cuda(sm) if *sm >= 75 => IMAGE_D128_SINGLE_PV,
            Self::Cuda(_) | Self::Hip(_) | Self::Tpu(_) => IMAGE_D128_RESIDUAL,
        }
    }

    // BQ=128 (32 Q rows/warp, 67584 B SMEM) single-PV D128 prefill for sm_80.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn image_d128_q128_eligible(&self, optin_shared_bytes: usize) -> bool {
        matches!(self, Self::Cuda(80)) && optin_shared_bytes >= IMAGE_D128_Q128_SMEM_BYTES as usize
    }
}
