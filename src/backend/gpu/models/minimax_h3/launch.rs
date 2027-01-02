use super::platform::{self, finish_fp16_store_at, prepare_fp16_store_at};
use super::storage::{
    BlockLinear, BlockWeights, FF_IN, FF_OUT, FFN_CHUNK_ROWS, FfnBlockProfile, FfnPlan, FfnStorage,
    K, OUT, Q, V, VectorWeight, ffn_chunk, ffn_projection_family, matrix,
};
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaModule;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::LaunchConfig;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::verification::Shape;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::convrot::ProductKernel;
use crate::backend::gpu::ops::convrot::RotatePlan;
use crate::models::minimax_h3::H3Spec;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::sync::Arc;

/// Threads per hidden-width RMSNorm row: 672 eight-element vectors of a 5376 row fit one register pass.
pub(super) const HIDDEN_NORM_THREADS: u32 = 768;

/// Threads per head-width RMSNorm row.
pub(super) const HEAD_NORM_THREADS: u32 = 32;

/// Heads per CTA (`8` warps) and threads per CTA for fused DiT head RMSNorm + split-half RoPE.
pub(super) const QK_ROPE_WARPS: usize = 8;

pub(super) const QK_ROPE_THREADS: u32 = 256;

/// `rows` sequence rows keep every launch of the block path inside its index type: `rotary_prefix_kv` indexes
/// `rows * 2 * heads * head_dim` elements and `residual` `rows * hidden` elements in i32, the q/k norm
/// (`rms_norm_bf16`, or `rms_norm` on a HyperFlow modulated block) runs `rows * heads` rows in i32, and
/// `vision_upcast_f32` / `vision_bias_f32` take u32 counts of `rows * hidden`.
pub(super) fn launch_extents(spec: &H3Spec, rows: usize) -> Result<()> {
    let limit = i32::MAX as usize;
    for (kernel, per_row) in [
        ("rotary_prefix_kv", 2 * spec.heads * spec.head_dim),
        ("residual", spec.hidden),
        ("rms_norm_bf16", spec.heads),
    ] {
        let extent = rows
            .checked_mul(per_row)
            .with_context(|| format!("{kernel} extent of {rows} rows overflows"))?;
        ensure!(
            extent <= limit,
            "{rows} sequence rows give {kernel} {extent} indices, above its i32 limit {limit} (at most {} rows)",
            limit / per_row
        );
    }
    ensure!(
        rows * spec.hidden <= u32::MAX as usize,
        "{rows} sequence rows exceed the u32 counts of vision_upcast_f32 / vision_bias_f32"
    );
    Ok(())
}

pub(crate) struct BlockKernels {
    pub(super) norm: crate::backend::gpu::CudaFunction,
    pub(super) norm_f32: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    pub(super) norm_modulate: crate::backend::gpu::CudaFunction,
    norm_modulate_f32: crate::backend::gpu::CudaFunction,
    conditioner_qk: CudaFunction,
    #[cfg(test)]
    pub(super) rotary: crate::backend::gpu::CudaFunction,
    pub(super) rotary_q: crate::backend::gpu::CudaFunction,
    pub(super) rotary_kv: crate::backend::gpu::CudaFunction,
    pub(super) swiglu: crate::backend::gpu::CudaFunction,
    #[cfg(feature = "rocm")]
    swiglu_padded: crate::backend::gpu::CudaFunction,
    rounded_update: CudaFunction,
    rounded_update_64x128: bool,
    gemm_module: Arc<CudaModule>,
    #[cfg(test)]
    modulate: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    pub(super) serial_norm_modulate: std::cell::Cell<bool>,
    pub(super) gated_add: crate::backend::gpu::CudaFunction,
    terminal_norm: CudaFunction,
    pub(super) gated_add_rms: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    gated_add_rms_raw: crate::backend::gpu::CudaFunction,
    pub(super) residual: crate::backend::gpu::CudaFunction,
    pub(super) norm_module: Arc<CudaModule>,
    pub(super) modulate_module: Arc<CudaModule>,
    pub(super) act_module: Arc<CudaModule>,
    pub(super) fp16_store: bool,
    wide: Option<WideKernels>,
    stored_launch: std::sync::OnceLock<StoredLaunch>,
    lowp: Option<crate::backend::gpu::ops::attention::lowp::LowpKernels>,
}

struct WideKernels {
    silu_mul_maxabs: crate::backend::gpu::CudaFunction,
    silu_pow2_alpha: crate::backend::gpu::CudaFunction,
    silu_mul_scaled: crate::backend::gpu::CudaFunction,
    rms_f32_bf16: crate::backend::gpu::CudaFunction,
    rms_f32_modulate: crate::backend::gpu::CudaFunction,
    #[cfg(feature = "cuda")]
    rms_f32_f32: crate::backend::gpu::CudaFunction,
    residual_f32: crate::backend::gpu::CudaFunction,
    gated_add_rms_f32: crate::backend::gpu::CudaFunction,
    row_gated_add_f32: crate::backend::gpu::CudaFunction,
}

impl BlockKernels {
    pub(super) fn uses_rounded_update_64x128(
        arch: &crate::backend::setup::DeviceArchitecture,
    ) -> bool {
        matches!(
            arch,
            crate::backend::setup::DeviceArchitecture::Cuda(89 | 121)
        )
    }

    pub(crate) fn new(d: &Device) -> Result<Self> {
        let ctx = &d.ctx;
        let modulate_module = cubin::module(ctx, "modulate")?;
        let norm_module = cubin::module(ctx, "norm")?;
        let act_module = cubin::module(ctx, "act")?;
        let gemm_module = cubin::module(ctx, "gemm_skinny")?;
        #[cfg(test)]
        let rope_module = cubin::module(ctx, "rope")?;
        let plain = norm_module.load_function("rms_norm_bf16")?;
        let norm_f32 = norm_module.load_function("rms_norm")?;
        #[cfg(test)]
        let norm_modulate = norm_module.load_function("rms_norm_modulate_bf16")?;
        let norm_modulate_f32 = norm_module.load_function("rms_norm_modulate")?;
        let active = |kernel: &crate::backend::gpu::CudaFunction| {
            kernel.occupancy_max_active_blocks_per_multiprocessor(HIDDEN_NORM_THREADS, 0, None)
        };
        let baseline = active(&plain)?;
        #[cfg(test)]
        let fused = active(&norm_modulate)?;
        let fused_f32 = active(&norm_modulate_f32)?;
        #[cfg(test)]
        ensure!(
            baseline > 0 && fused >= baseline,
            "rms_norm_modulate_bf16 occupancy {fused} below rms_norm_bf16 {baseline}"
        );
        ensure!(
            fused_f32 >= baseline,
            "rms_norm_modulate occupancy {fused_f32} below rms_norm_bf16 {baseline}"
        );
        let gated_add_rms = norm_module.load_function("gated_add_rms_norm_modulate")?;
        let gated_active = active(&gated_add_rms)?;
        ensure!(
            gated_active >= baseline,
            "gated_add_rms_norm_modulate occupancy {gated_active} below rms_norm_bf16 {baseline}"
        );
        let wide = if d.info.arch.fp16_stored_half() {
            Some(WideKernels {
                silu_mul_maxabs: act_module.load_function("silu_mul_maxabs")?,
                silu_pow2_alpha: act_module.load_function("silu_pow2_alpha")?,
                silu_mul_scaled: act_module.load_function("silu_mul_scaled")?,
                rms_f32_bf16: norm_module.load_function("rms_f32_bf16")?,
                rms_f32_modulate: norm_module.load_function("rms_f32_modulate")?,
                #[cfg(feature = "cuda")]
                rms_f32_f32: norm_module.load_function("rms_f32_f32")?,
                residual_f32: norm_module.load_function("residual_f32")?,
                gated_add_rms_f32: norm_module.load_function("gated_add_rms_f32")?,
                row_gated_add_f32: modulate_module.load_function("row_gated_add_f32")?,
            })
        } else {
            None
        };
        Ok(Self {
            norm: plain,
            norm_f32,
            #[cfg(test)]
            norm_modulate,
            norm_modulate_f32,
            residual: norm_module.load_function("residual")?,
            conditioner_qk: norm_module.load_function("rmsnorm_rotary_gqa")?,
            #[cfg(test)]
            rotary: rope_module.load_function("rotary_prefix_kv")?,
            rotary_q: norm_module.load_function("rmsnorm_rotary_q_rows")?,
            rotary_kv: norm_module.load_function("rmsnorm_rotary_kv_rows")?,
            swiglu: act_module.load_function("silu_mul")?,
            #[cfg(feature = "rocm")]
            swiglu_padded: act_module.load_function("silu_mul_pad128")?,
            rounded_update: gemm_module.load_function(
                if Self::uses_rounded_update_64x128(&d.info.arch) {
                    "gemm_rounded_update_64x128"
                } else {
                    "gemm_rounded_update"
                },
            )?,
            rounded_update_64x128: Self::uses_rounded_update_64x128(&d.info.arch),
            gemm_module,
            #[cfg(test)]
            modulate: modulate_module.load_function("row_modulate")?,
            #[cfg(test)]
            serial_norm_modulate: std::cell::Cell::new(false),
            gated_add: modulate_module.load_function("row_gated_add")?,
            terminal_norm: norm_module.load_function("terminal_norm_to_f32")?,
            gated_add_rms,
            #[cfg(test)]
            gated_add_rms_raw: norm_module.load_function("gated_add_rms_norm_modulate_raw_var")?,
            norm_module,
            modulate_module,
            act_module,
            fp16_store: d.info.arch.fp16_stored_half(),
            wide,
            stored_launch: std::sync::OnceLock::new(),
            lowp: None,
        })
    }

    fn stored_launch(
        &self,
        ctx: &std::sync::Arc<crate::backend::gpu::CudaContext>,
    ) -> Result<&StoredLaunch> {
        if let Some(launch) = self.stored_launch.get() {
            return Ok(launch);
        }
        let launch = StoredLaunch {
            upcast: cubin::module(ctx, "vision_ops")?.load_function("vision_upcast_f32")?,
            convrot: crate::backend::gpu::ops::convrot::load_convrot(ctx)?,
        };
        let _ = self.stored_launch.set(launch);
        self.stored_launch.get().context("stored launch")
    }
}

struct StoredLaunch {
    upcast: crate::backend::gpu::CudaFunction,
    convrot: crate::backend::gpu::ops::convrot::ConvrotFns,
}

/// Activations of one block forward over `rows` sequence rows.
pub(crate) struct BlockWork {
    pub(super) capacity: usize,
    pub(super) rows: usize,
    rank: usize,
    pub(super) chunk: usize,
    fixed_lora: bool,
    fused_qkv: Option<CudaFunction>,
    fused_ffn: Option<CudaFunction>,
    pub(super) product: [[ProductKernel; 2]; FF_OUT + 1],
    rotate: [Option<RotatePlan>; FF_OUT + 1],
    rotate_fused_down: Option<RotatePlan>,
    pub(super) qkv_product: ProductKernel,
    #[cfg(test)]
    pub(super) repeat_ffn_input: bool,
    /// The previous live block already wrote this block's norm1 into `normed`.
    pub(super) skip_norm1: bool,
    /// When set, `block_forward` copies the modulated norm2 rows out right
    /// after they are written (the FFN overwrites them otherwise).
    #[cfg(test)]
    pub(super) keep_normed: bool,
    #[cfg(test)]
    pub(super) normed_probe: Vec<bf16>,
    pub(super) normed: CudaSlice<bf16>,
    /// Four 256-byte-aligned attention slots (`0=q_raw`, `1=k_raw`, `2=q`, `3=k`),
    /// each of length `attn_stride` elements; dead during FFN and aliased by `hidden` (and `gated` in `FullAlias`).
    pub(super) attn_stride: usize,
    pub(super) attention_kv: CudaSlice<bf16>,
    pub(super) v_raw: CudaSlice<bf16>,
    lora: CudaSlice<bf16>,
    pub(super) hidden: Tensor<bf16, 2>,
    pub(super) gated: Tensor<bf16, 2>,
    pub(super) ffn_hidden: Option<CudaSlice<bf16>>,
    pub(super) ffn_gated: Option<CudaSlice<bf16>>,
    pub(super) stored: Option<StoredScratch>,
    pub(super) wide: Option<CudaSlice<f32>>,
    pub(super) wide_launch: Option<WideResidual>,
    lowp: Option<crate::backend::gpu::ops::attention::lowp::LowpBuffers>,
}

/// F32 residual `x`, F32 GEMM output `out`, and the device scale triple.
#[derive(Clone, Copy)]
pub(super) struct WideResidual {
    pub(super) x: u64,
    pub(super) out: u64,
    pub(super) max_abs: u64,
    pub(super) alpha: u64,
    pub(super) beta: u64,
}

/// Convrot and low-rank scratch for one block forward. `codes` aliases `x`; `convrot` is absent when `k == 0`.
pub(super) struct StoredScratch {
    pub(super) convrot: Option<(CudaSlice<f32>, CudaSlice<f32>)>,
    mid: CudaSlice<bf16>,
    k: usize,
    rank: usize,
    mid_pitch: usize,
}

#[derive(Clone, Copy)]
pub(super) struct StoredPtrs {
    x: u64,
    codes: u64,
    scales: u64,
    mid: u64,
    rows: usize,
    k: usize,
    rank: usize,
    product: ProductKernel,
    mid_pitch: usize,
    rotate: Option<RotatePlan>,
}

impl BlockWork {
    pub(super) fn attention_elements(spec: &H3Spec, rows: usize) -> Result<(usize, usize)> {
        let row = rows
            .checked_mul(spec.heads)
            .and_then(|n| n.checked_mul(spec.head_dim))
            .context("attention elements overflow")?;
        let packed = row
            .checked_next_multiple_of(128)
            .and_then(|stride| stride.checked_mul(4))
            .context("attention_kv elements overflow")?;
        Ok((row, packed))
    }

    pub(super) fn non_ffn_device_bytes(&self) -> usize {
        let base =
            (self.normed.len() + self.attention_kv.len() + self.v_raw.len() + self.lora.len()) * 2;
        let stored = self.stored.as_ref().map_or(0, |s| {
            s.mid.len() * 2
                + s.convrot
                    .as_ref()
                    .map_or(0, |(a, b)| (a.len() + b.len()) * 4)
        });
        let wide = self.wide.as_ref().map_or(0, |b| b.len() * 4);
        base + stored + wide
    }

    pub(super) fn ffn_device_bytes(&self) -> usize {
        (self.ffn_hidden.as_ref().map_or(0, |b| b.len())
            + self.ffn_gated.as_ref().map_or(0, |b| b.len()))
            * 2
    }

    pub(super) fn device_bytes(&self) -> usize {
        self.non_ffn_device_bytes() + self.ffn_device_bytes()
    }

    pub(super) fn q_raw_offset(&self) -> usize {
        0
    }

    pub(super) fn k_raw_offset(&self) -> usize {
        self.attn_stride
    }

    fn q_offset(&self) -> usize {
        2 * self.attn_stride
    }

    fn k_offset(&self) -> usize {
        3 * self.attn_stride
    }

    pub(super) fn attn_ptr(&self, s: &Arc<CudaStream>, offset: usize) -> u64 {
        pointer(&self.attention_kv, s) + (offset * std::mem::size_of::<bf16>()) as u64
    }

    pub(super) fn attn_rows_view(
        &self,
        s: &Arc<CudaStream>,
        offset: usize,
        rows: usize,
        width: usize,
    ) -> Result<Tensor<bf16, 2>> {
        rows_view(&self.attention_kv, s, offset, rows, width, width)
    }

    pub(super) fn bind_fused_updates(&mut self, d: &Device, qkv: bool) -> Result<()> {
        let module = cubin::module(&d.ctx, "gemm_skinny")?;
        self.fused_qkv = qkv
            .then(|| module.load_function("rounded_update_rms_rotary_qkv"))
            .transpose()?;
        self.fused_ffn = Some(module.load_function("rounded_update_silu_mul")?);
        Ok(())
    }

    pub(super) fn plan_rotation(&mut self, device: &Device, spec: &H3Spec) -> Result<()> {
        let Some((group, _)) = spec.int8_convrot.as_ref() else {
            return Ok(());
        };
        let group = usize::try_from(*group)?;
        let h = spec.hidden;
        let width = spec.heads * spec.head_dim;
        let plan_h =
            crate::backend::gpu::ops::convrot::derive_rotate_plan(device, h, group, false)?;
        let plan_w =
            crate::backend::gpu::ops::convrot::derive_rotate_plan(device, width, group, false)?;
        let plan_f_plain =
            crate::backend::gpu::ops::convrot::derive_rotate_plan(device, spec.ffn, group, false)?;
        let plan_f_silu =
            crate::backend::gpu::ops::convrot::derive_rotate_plan(device, spec.ffn, group, true)?;
        self.rotate[..OUT].fill(Some(plan_h));
        self.rotate[OUT] = Some(plan_w);
        self.rotate[FF_IN] = Some(plan_h);
        self.rotate[FF_OUT] = Some(plan_f_plain);
        self.rotate_fused_down = Some(plan_f_silu);
        Ok(())
    }

    /// Binds the fixed GEMM plans of every base and LoRA-A linear shape these rows run: q/k/v, out, the stacked
    /// q/k/v LoRA A and the out LoRA A over all rows; the two FFN projections and their LoRA A over full and tail
    /// chunks.
    pub(crate) fn prepare<const LORA: bool>(&self, blas: &Blas, spec: &H3Spec) -> Result<()> {
        Self::prepare_shapes::<LORA>(
            blas,
            spec,
            (self.rows, self.chunk, self.rank, self.fixed_lora),
        )?;
        if spec.is_hyperflow()? {
            self.prepare_low_rank(blas, spec)?;
        }
        Ok(())
    }

    pub(super) fn prepare_shapes<const LORA: bool>(
        blas: &Blas,
        spec: &H3Spec,
        (rows, chunk, rank, fixed_lora): (usize, usize, usize, bool),
    ) -> Result<()> {
        let (h, width, f, r) = (spec.hidden, spec.heads * spec.head_dim, spec.ffn, rank);
        let base_family = blas.bf16_row_family();
        if base_family {
            blas.bind_base_ffn_family(
                crate::backend::setup::LinearShape {
                    rows: FFN_CHUNK_ROWS,
                    output: 2 * f,
                    input: h,
                },
                false,
            )?;
            blas.bind_base_ffn_family(
                crate::backend::setup::LinearShape {
                    rows: FFN_CHUNK_ROWS,
                    output: h,
                    input: f,
                },
                true,
            )?;
        }
        let mut shapes = vec![(rows, width, h, false), (rows, h, width, false)];
        if LORA {
            shapes.extend([(rows, 3 * r, h, false), (rows, r, width, false)]);
        }
        for rows in [chunk, rows % chunk].into_iter().filter(|&n| n > 0) {
            shapes.extend([(rows, 2 * f, h, base_family), (rows, h, f, base_family)]);
            if LORA {
                shapes.extend([(rows, r, h, fixed_lora), (rows, r, f, fixed_lora)]);
            }
        }
        for (rows, output, input, family) in shapes {
            let shape = crate::backend::setup::LinearShape {
                rows,
                output,
                input,
            };
            if family {
                blas.prepare_row_family(shape)?;
                blas.bind_workspace(blas.fixed_workspace(shape, true)?)?;
            } else {
                blas.prepare_fixed(
                    u32::try_from(rows)?,
                    u32::try_from(output)?,
                    u32::try_from(input)?,
                )?;
            }
        }
        Ok(())
    }

    fn prepare_low_rank(&self, blas: &Blas, spec: &H3Spec) -> Result<()> {
        let ranks = spec.lowrank_ranks.as_ref().context("HyperFlow rank set")?;
        for (name, &rank) in ranks {
            let suffix = name
                .split_once('.')
                .and_then(|(_, rest)| rest.split_once('.').map(|(_, suffix)| suffix))
                .with_context(|| format!("{name} low-rank suffix"))?;
            let width = spec.heads * spec.head_dim;
            let (out, input, ffn) = match suffix {
                "attn.to_q" | "attn.to_k" | "attn.to_v" => (width, spec.hidden, false),
                "attn.to_out.0" => (spec.hidden, width, false),
                "ff.net.0.proj" => (2 * spec.ffn, spec.hidden, true),
                "ff.net.2" => (spec.hidden, spec.ffn, true),
                _ => bail!("{name} is not a block linear"),
            };
            ensure!(rank > 0, "{name} low-rank 0");
            let pitch = crate::models::minimax_h3::stored_low_rank_pitch(rank);
            let mut row_sets = vec![self.rows];
            if ffn {
                row_sets = [self.chunk, self.rows % self.chunk]
                    .into_iter()
                    .filter(|&n| n > 0)
                    .collect();
            }
            for rows in row_sets {
                blas.prepare_fixed(
                    u32::try_from(rows)?,
                    u32::try_from(pitch)?,
                    u32::try_from(input)?,
                )?;
                if pitch == rank {
                    blas.prepare_fixed(
                        u32::try_from(rows)?,
                        u32::try_from(out)?,
                        u32::try_from(rank)?,
                    )?;
                } else {
                    blas.prepare_fixed_b_ld(
                        u32::try_from(rows)?,
                        u32::try_from(out)?,
                        u32::try_from(rank)?,
                        u32::try_from(pitch)?,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn ffn_cost<const LORA: bool>(
        &self,
        blas: &Blas,
        spec: &H3Spec,
        profile: &FfnBlockProfile,
        (chunk, storage, allocation): (usize, FfnStorage, usize),
        describe: bool,
    ) -> Result<FfnPlan> {
        Self::ffn_cost_for::<LORA>(
            (self.rows, self.rank),
            blas,
            spec,
            profile,
            (chunk, storage, allocation),
            describe,
        )
    }

    pub(super) fn ffn_cost_for<const LORA: bool>(
        (total_rows, rank): (usize, usize),
        blas: &Blas,
        spec: &H3Spec,
        profile: &FfnBlockProfile,
        (chunk, storage, allocation): (usize, FfnStorage, usize),
        describe: bool,
    ) -> Result<FfnPlan> {
        let chunks = total_rows.div_ceil(chunk);
        let mut plan = FfnPlan {
            chunk,
            storage,
            allocation,
            workspace: 0,
            tensor_cost: profile.reload_seconds(chunks),
            launches: 0,
        };
        let (stored_s, stored_launches) =
            profile.stored_compute_seconds_and_launches(total_rows, chunk, spec);
        plan.tensor_cost += stored_s;
        if !profile.has_dense_ffn() {
            plan.launches = stored_launches;
            return Ok(plan);
        }
        let base_family = blas.bf16_row_family();
        let kept = profile.kept_blocks.max(1) as f64;
        let mut dense_flops = 0.0f64;
        for (rows, count) in [(chunk, total_rows / chunk), (total_rows % chunk, 1)] {
            if rows == 0 || count == 0 {
                continue;
            }
            let mut launches = 1;
            let shapes = [
                (2 * spec.ffn, spec.hidden, profile.dense_in_blocks),
                (spec.hidden, spec.ffn, profile.dense_out_blocks),
                (rank, spec.hidden, profile.dense_in_blocks),
                (rank, spec.ffn, profile.dense_out_blocks),
            ];
            let counted = if LORA { shapes.len() } else { 2 };
            for (index, &(output, input, blocks)) in shapes[..counted].iter().enumerate() {
                if blocks == 0 {
                    continue;
                }
                let family = ffn_projection_family(base_family, index);
                let shape = crate::backend::setup::LinearShape {
                    rows,
                    output,
                    input,
                };
                let (wave_cost, reduction) = blas.fixed_plan_cost(shape, describe, family)?;
                dense_flops += (blocks as f64 / kept)
                    * 2.0
                    * rows as f64
                    * output as f64
                    * input as f64
                    * count as f64
                    * wave_cost;
                plan.workspace = plan.workspace.max(blas.fixed_workspace(shape, family)?);
                launches += 1 + reduction;
            }
            if LORA {
                for output in [2 * spec.ffn, spec.hidden] {
                    let tiles = rows.div_ceil(64) * output.div_ceil(64);
                    let waves = tiles.div_ceil(profile.sms);
                    dense_flops +=
                        (waves * profile.sms * count) as f64 * (2 * 64 * 64 * rank) as f64;
                    launches += 1;
                }
            }
            plan.launches += count * launches;
        }
        plan.tensor_cost += dense_flops / profile.peak_bf16_ops_s;
        Ok(plan)
    }

    pub(super) fn ffn_choices<const LORA: bool>(
        &self,
        blas: &Blas,
        spec: &H3Spec,
        profile: &FfnBlockProfile,
        budget: usize,
    ) -> Result<Vec<FfnPlan>> {
        Self::ffn_choices_for::<LORA>(
            (self.rows, self.rank, self.chunk, self.attention_kv.len()),
            blas,
            spec,
            profile,
            budget,
        )
    }

    pub(super) fn ffn_choices_for<const LORA: bool>(
        (rows, rank, baseline, attention_elems): (usize, usize, usize, usize),
        blas: &Blas,
        spec: &H3Spec,
        profile: &FfnBlockProfile,
        budget: usize,
    ) -> Result<Vec<FfnPlan>> {
        if !profile.has_dense_ffn() {
            return profile.stored_choices((rows, baseline, attention_elems, budget), spec);
        }
        let mut choices = Vec::new();
        for chunks in 1..=rows.div_ceil(baseline) {
            let chunk = rows.div_ceil(chunks);
            let tail = rows % chunk;
            if tail > 0 && tail <= crate::plan::linear::MAX_SKINNY_ROWS {
                continue;
            }
            let (storage, allocation) =
                FfnPlan::storage_for(chunk, baseline, attention_elems, spec.ffn)?;
            if allocation > budget {
                continue;
            }
            match Self::ffn_cost_for::<LORA>(
                (rows, rank),
                blas,
                spec,
                profile,
                (chunk, storage, allocation),
                false,
            ) {
                Ok(plan) => choices.push(plan),
                Err(error) if Blas::is_not_supported(&error) => {
                    if crate::backend::diagnostics_enabled() {
                        eprintln!(
                            "FFN_PLAN_REJECT rows={} chunk={chunk} storage={} error={error:#}",
                            rows,
                            storage.as_str()
                        );
                    }
                }
                Err(error) => {
                    return Err(error.context(format!("FFN plan rows={} chunk={chunk}", rows)));
                }
            }
        }
        ensure!(
            choices
                .iter()
                .any(|p| p.chunk == baseline && p.allocation == 0),
            "existing FFN plan missing from workspace choices"
        );
        Ok(choices)
    }

    pub(super) fn reserve_image_ffn(
        &mut self,
        s: &Arc<CudaStream>,
        ffn: usize,
        [hidden, gated]: [usize; 2],
    ) -> Result<()> {
        for (buffer, len) in [
            (&mut self.ffn_hidden, hidden * 2 * ffn),
            (&mut self.ffn_gated, gated * ffn),
        ] {
            if buffer.as_ref().map_or(0, |b| b.len()) < len {
                *buffer = None;
                *buffer = Some(s.alloc_zeros(len)?);
            }
        }
        Ok(())
    }

    pub(super) fn image_views(
        &mut self,
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rows: usize,
        chunk: usize,
        storage: FfnStorage,
    ) -> Result<()> {
        ensure!(
            (1..=self.capacity).contains(&rows) && (1..=rows).contains(&chunk),
            "image work rows={rows} chunk={chunk} capacity={}",
            self.capacity
        );
        let (_, packed) = Self::attention_elements(spec, rows)?;
        let f = spec.ffn;
        let hidden = match storage {
            FfnStorage::Owned => self
                .ffn_hidden
                .as_ref()
                .context("missing image FFN hidden")?,
            _ => &self.attention_kv,
        };
        let (gated, offset) = match storage {
            FfnStorage::FullAlias => (
                &self.attention_kv,
                packed.checked_sub(chunk * f).context("image FFN alias")? & !127usize,
            ),
            _ => (
                self.ffn_gated.as_ref().context("missing image FFN gated")?,
                0,
            ),
        };
        self.hidden = rows_view(hidden, s, 0, chunk, 2 * f, 2 * f)?;
        self.gated = rows_view(gated, s, offset, chunk, f, f)?;
        crate::backend::gpu::contracts::no_overlap(
            &self.hidden,
            &self.gated,
            "FFN hidden",
            "FFN gated",
        )?;
        ensure!(
            self.hidden.ptr.is_multiple_of(256) && self.gated.ptr.is_multiple_of(256),
            "image FFN view alignment"
        );
        self.attn_stride = packed / 4;
        self.rows = rows;
        self.chunk = chunk;
        Ok(())
    }

    pub(super) fn bind_ffn<const LORA: bool>(
        &mut self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        (spec, profile): (&H3Spec, &FfnBlockProfile),
        plan: FfnPlan,
        residual: (u64, usize),
    ) -> Result<()> {
        let allocation = match plan.storage {
            FfnStorage::FullAlias => 0,
            FfnStorage::HalfAlias | FfnStorage::PaddedHalfAlias => plan.retained_bytes(spec.ffn)?,
            FfnStorage::Owned
                if plan.chunk == self.chunk
                    && self.ffn_hidden.is_some()
                    && self.ffn_gated.is_some() =>
            {
                0
            }
            FfnStorage::Owned => FfnPlan::allocation(plan.chunk, spec.ffn)?,
        };
        ensure!(
            plan.chunk >= self.chunk && plan.chunk <= self.rows && plan.allocation == allocation,
            "FFN binding differs from the counted allocation"
        );
        match plan.storage {
            FfnStorage::FullAlias => {
                let gated_elems = plan
                    .chunk
                    .checked_mul(spec.ffn)
                    .context("FFN gated elements")?;
                let gated_offset = self
                    .attention_kv
                    .len()
                    .checked_sub(gated_elems)
                    .context("FFN gated alias exceeds attention_kv")?
                    & !127usize;
                self.hidden = rows_view(
                    &self.attention_kv,
                    s,
                    0,
                    plan.chunk,
                    2 * spec.ffn,
                    2 * spec.ffn,
                )?;
                self.gated = rows_view(
                    &self.attention_kv,
                    s,
                    gated_offset,
                    plan.chunk,
                    spec.ffn,
                    spec.ffn,
                )?;
                self.ffn_hidden = None;
                self.ffn_gated = None;
            }
            FfnStorage::HalfAlias | FfnStorage::PaddedHalfAlias => {
                self.ffn_hidden = None;
                self.ffn_gated = None;
                self.hidden = rows_view(
                    &self.attention_kv,
                    s,
                    0,
                    plan.chunk,
                    2 * spec.ffn,
                    2 * spec.ffn,
                )?;
                let pitch = plan.storage.gated_pitch(spec.ffn);
                let gated = s.alloc_zeros::<bf16>(plan.chunk * pitch)?;
                self.gated = rows_view(&gated, s, 0, plan.chunk, spec.ffn, pitch)?;
                self.ffn_gated = Some(gated);
            }
            FfnStorage::Owned => {
                if plan.chunk != self.chunk || self.ffn_hidden.is_none() || self.ffn_gated.is_none()
                {
                    self.ffn_hidden = None;
                    self.ffn_gated = None;
                    let hidden = s.alloc_zeros::<bf16>(plan.chunk * 2 * spec.ffn)?;
                    let gated = s.alloc_zeros::<bf16>(plan.chunk * spec.ffn)?;
                    self.hidden = matrix(&hidden, s, plan.chunk, 2 * spec.ffn)?;
                    self.gated = matrix(&gated, s, plan.chunk, spec.ffn)?;
                    self.ffn_hidden = Some(hidden);
                    self.ffn_gated = Some(gated);
                }
            }
        }
        crate::backend::gpu::contracts::no_overlap(
            &self.hidden,
            &self.gated,
            "FFN hidden",
            "FFN gated",
        )?;
        let hidden = &self.hidden;
        let gated = &self.gated;
        let overlap = |name: &str, buffer: &CudaSlice<bf16>| -> Result<()> {
            let protected = matrix(buffer, s, 1, buffer.len())?;
            crate::backend::gpu::contracts::no_overlap(hidden, &protected, "FFN hidden", name)?;
            crate::backend::gpu::contracts::no_overlap(gated, &protected, "FFN gated", name)
        };
        overlap("normed", &self.normed)?;
        if LORA {
            overlap("LoRA", &self.lora)?;
        }
        if let Some(stored) = &self.stored {
            overlap("stored_mid", &stored.mid)?;
            if let Some((convrot, scales)) = &stored.convrot {
                let convrot_span = u64::try_from(
                    convrot
                        .len()
                        .checked_mul(std::mem::size_of::<f32>())
                        .context("convrot span bytes")?,
                )?;
                let convrot_view =
                    unsafe { Tensor::<u8, 1>::new(pointer(convrot, s), [1], [1], convrot_span)? };
                crate::backend::gpu::contracts::no_overlap(
                    hidden,
                    &convrot_view,
                    "FFN hidden",
                    "convrot",
                )?;
                crate::backend::gpu::contracts::no_overlap(
                    gated,
                    &convrot_view,
                    "FFN gated",
                    "convrot",
                )?;
                let scales_span = u64::try_from(
                    scales
                        .len()
                        .checked_mul(std::mem::size_of::<f32>())
                        .context("convrot scales span bytes")?,
                )?;
                let scales_view =
                    unsafe { Tensor::<u8, 1>::new(pointer(scales, s), [1], [1], scales_span)? };
                crate::backend::gpu::contracts::no_overlap(
                    hidden,
                    &scales_view,
                    "FFN hidden",
                    "convrot_scales",
                )?;
                crate::backend::gpu::contracts::no_overlap(
                    gated,
                    &scales_view,
                    "FFN gated",
                    "convrot_scales",
                )?;
            }
        }
        let protected =
            unsafe { Tensor::<u8, 1>::new(residual.0, [1], [1], u64::try_from(residual.1)?)? };
        crate::backend::gpu::contracts::no_overlap(
            &self.hidden,
            &protected,
            "FFN hidden",
            "residual",
        )?;
        crate::backend::gpu::contracts::no_overlap(
            &self.gated,
            &protected,
            "FFN gated",
            "residual",
        )?;
        self.chunk = plan.chunk;
        self.prepare_ffn::<LORA>(blas, spec, profile, plan)
    }

    pub(super) fn prepare_ffn<const LORA: bool>(
        &mut self,
        blas: &Blas,
        spec: &H3Spec,
        profile: &FfnBlockProfile,
        plan: FfnPlan,
    ) -> Result<()> {
        if self.wide.is_some() {
            self.prepare_wide(blas, spec)?;
        }
        ensure!(
            self.hidden.ptr.is_multiple_of(256) && self.gated.ptr.is_multiple_of(256),
            "FFN view alignment"
        );
        self.fixed_lora = true;
        self.prepare::<LORA>(blas, spec)?;
        #[cfg(feature = "rocm")]
        if profile.dense_in_blocks > 0 && profile.visits > 0 {
            // Setup-only: BlockWork scratch (gated, normed, hidden) has no live state before run_block.
            let s = [
                (self.gated.ptr, self.gated.span_bytes as usize),
                (pointer(&self.normed, blas.stream()), self.normed.len() * 2),
                (self.hidden.ptr, self.hidden.span_bytes as usize),
            ];
            let rates = (profile.peak_bf16_ops_s, profile.memory_bytes_per_second);
            let n = profile.visits * profile.dense_in_blocks;
            for (rows, c) in [
                (self.chunk, self.rows / self.chunk),
                (self.rows % self.chunk, 1),
            ] {
                if rows > 0 && c > 0 {
                    let sh = crate::backend::setup::LinearShape {
                        rows,
                        output: 2 * spec.ffn,
                        input: spec.hidden,
                    };
                    blas.qualify_row_family_gemm_ex(sh, n * c, rates, Some(s))?;
                }
            }
        }
        let per_m_lower_wave = !blas.bf16_row_family();
        if per_m_lower_wave && profile.has_dense_ffn() {
            for rows in [self.chunk, self.rows % self.chunk]
                .into_iter()
                .filter(|&rows| rows > 0)
            {
                blas.bind_lower_wave(crate::backend::setup::LinearShape {
                    rows,
                    output: spec.hidden,
                    input: spec.ffn,
                })?;
            }
        }
        if self.rows > FFN_CHUNK_ROWS && profile.has_dense_ffn() {
            self.ffn_cost::<LORA>(
                blas,
                spec,
                profile,
                (self.chunk, plan.storage, plan.allocation),
                true,
            )?;
        }
        Ok(())
    }

    pub(crate) fn new(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        rows: usize,
    ) -> Result<Self> {
        launch_extents(spec, rows)?;
        let chunk = ffn_chunk(rows);
        let (row_elems, attention_elems) = Self::attention_elements(spec, rows)?;
        let attn_stride = attention_elems / 4;
        let normed = s.alloc_zeros::<bf16>(rows * spec.hidden)?;
        let attention_kv = s.alloc_zeros::<bf16>(attention_elems)?;
        let v_raw = s.alloc_zeros::<bf16>(row_elems)?;
        let lora = s.alloc_zeros::<bf16>(rows * 3 * rank)?;
        let hidden = s.alloc_zeros::<bf16>(chunk * 2 * spec.ffn)?;
        let gated = s.alloc_zeros::<bf16>(chunk * spec.ffn)?;
        let hidden_view = matrix(&hidden, s, chunk, 2 * spec.ffn)?;
        let gated_view = matrix(&gated, s, chunk, spec.ffn)?;
        let stored =
            if let Some((k, low_rank)) = crate::models::minimax_h3::stored_scratch_extents(spec)? {
                let pitch = crate::models::minimax_h3::stored_low_rank_pitch(low_rank);
                let convrot = if k > 0 {
                    let bytes = crate::models::minimax_h3::convrot_scratch_bytes(rows, k)?;
                    let elems = usize::try_from(bytes / 4)?;
                    Some((s.alloc_zeros::<f32>(elems)?, s.alloc_zeros::<f32>(rows)?))
                } else {
                    None
                };
                Some(StoredScratch {
                    convrot,
                    mid: s.alloc_zeros::<bf16>(
                        rows.checked_mul(pitch).context("low-rank scratch rows")?,
                    )?,
                    k,
                    rank: low_rank,
                    mid_pitch: pitch,
                })
            } else {
                None
            };
        Ok(Self {
            capacity: rows,
            rows,
            rank,
            chunk,
            #[cfg(test)]
            keep_normed: false,
            #[cfg(test)]
            normed_probe: Vec::new(),
            fixed_lora: false,
            fused_qkv: None,
            fused_ffn: None,
            product: [[ProductKernel::NFast; 2]; FF_OUT + 1],
            rotate: [None; FF_OUT + 1],
            rotate_fused_down: None,
            qkv_product: ProductKernel::NFast,
            #[cfg(test)]
            repeat_ffn_input: false,
            skip_norm1: false,
            normed,
            attn_stride,
            attention_kv,
            v_raw,
            lora,
            hidden: hidden_view,
            gated: gated_view,
            ffn_hidden: Some(hidden),
            ffn_gated: Some(gated),
            stored,
            wide: None,
            wide_launch: None,
            lowp: None,
        })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn prepare_wide(&self, blas: &Blas, spec: &H3Spec) -> Result<()> {
        ensure!(self.wide.is_some(), "sm75 F32 output buffer");
        let width = spec.heads * spec.head_dim;
        blas.prepare_wide_f32(self.rows, spec.hidden, width, false)?;
        for rows in [self.chunk, self.rows % self.chunk] {
            if rows > 0 {
                blas.prepare_wide_f32(rows, spec.hidden, spec.ffn, true)?;
            }
        }
        Ok(())
    }
}

/// Transformer blocks read AdaLN rows and rotate the first `6 * rope_freq_dim` channels of q and k; token refiner
/// blocks do neither and add both residuals unmodulated.
pub(crate) enum Conditioning<'a> {
    Modulated {
        rotary: &'a CudaSlice<bf16>,
        modulation: &'a Modulation<'a>,
    },
    Plain,
}

/// Block modulation: `entries` rows of `6 * hidden` (shift, scale, gate of attention, then of the FFN) starting
/// `offset` elements into `table`, and the entry of every sequence row.
pub(crate) struct Modulation<'a> {
    pub table: &'a CudaSlice<bf16>,
    pub offset: usize,
    pub entries: u32,
    pub index: &'a CudaSlice<u32>,
}

pub(super) fn pointer<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    b.device_ptr(s).0
}

pub(super) fn rows_view<T: crate::backend::gpu::DeviceRepr + Copy>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
    offset: usize,
    rows: usize,
    width: usize,
    pitch: usize,
) -> Result<Tensor<T, 2>> {
    view(
        b,
        s,
        offset,
        [u32::try_from(rows)?, u32::try_from(width)?],
        [pitch as u64, 1],
    )
}

/// Stream, BLAS, kernels, geometry and LoRA scale shared by every block launch.
pub(crate) struct BlockContext<'a> {
    pub s: &'a Arc<CudaStream>,
    pub blas: &'a Blas,
    pub kernels: &'a BlockKernels,
    pub spec: &'a H3Spec,
    pub lora_scale: f32,
}

/// `y += lora_scale * (x * a^T) * b^T`; the intermediate row pitch is `rank`.
fn lora_pair(
    c: &BlockContext<'_>,
    x: Tensor<bf16, 2>,
    (a, b): (&CudaSlice<bf16>, &CudaSlice<bf16>),
    work: &mut CudaSlice<bf16>,
    y: Tensor<bf16, 2>,
    fixed: bool,
    gate: Option<(&CudaFunction, Tensor<bf16, 2>)>,
) -> Result<()> {
    let input = x.shape[1] as usize;
    let output = y.shape[1] as usize;
    let rows = x.shape[0] as usize;
    ensure!(a.len().is_multiple_of(input), "LoRA-A extent");
    let rank = a.len() / input;
    let aw = matrix(a, c.s, rank, input)?;
    let mut ay = TensorMut(rows_view(work, c.s, 0, rows, rank, rank)?);
    if fixed {
        c.blas.linear_row_family(aw, x, &mut ay, 1.0, 0.0)?;
    } else {
        c.blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(aw),
            x,
            &mut ay,
        )?;
    }
    let bw = matrix(b, c.s, output, rank)?;
    if let Some((kernel, gated)) = gate {
        let cfg = BlockKernels::update_grid(true, bw, ay.0, &TensorMut(y), c.lora_scale)?;
        ensure!(
            gated.shape[0] >= y.shape[0]
                && gated.shape[1] == y.shape[1] / 2
                && gated.stride == [u64::from(gated.shape[1]), 1],
            "LoRA gate shape"
        );
        crate::backend::gpu::contracts::no_overlap(&y, &gated, "base", "gate")?;
        unsafe {
            c.s.launch_builder(kernel)
                .arg(&bw.ptr)
                .arg(&ay.0.ptr)
                .arg(&y.ptr)
                .arg(&y.shape[0])
                .arg(&i32::try_from(output)?)
                .arg(&i32::try_from(rank)?)
                .arg(&c.lora_scale)
                .arg(&gated.ptr)
                .launch(cfg)?;
        }
        Ok(())
    } else {
        c.kernels
            .lora_update(c.s, bw, ay.0, &mut TensorMut(y), c.lora_scale)
    }
}

pub(super) fn stored_ptrs(s: &Arc<CudaStream>, work: &BlockWork) -> Option<StoredPtrs> {
    let scratch = work.stored.as_ref()?;
    let (x, scales) = match scratch.convrot.as_ref() {
        Some((x, scales)) => (pointer(x, s), pointer(scales, s)),
        None => (0, 0),
    };
    Some(StoredPtrs {
        x,
        codes: x,
        scales,
        mid: pointer(&scratch.mid, s),
        rows: work.rows,
        k: scratch.k,
        rank: scratch.rank,
        product: ProductKernel::NFast,
        mid_pitch: scratch.mid_pitch,
        rotate: None,
    })
}

fn resident_span<T>(owned: &CudaSlice<T>, s: &Arc<CudaStream>, view: &Tensor<T, 2>) -> Result<()> {
    let base = pointer(owned, s);
    let bytes = u64::try_from(owned.len())?
        .checked_mul(std::mem::size_of::<T>() as u64)
        .context("resident factor bytes")?;
    let end = base.checked_add(bytes).context("resident factor bytes")?;
    let stop = view
        .ptr
        .checked_add(view.span_bytes)
        .context("resident factor span")?;
    ensure!(
        view.ptr >= base && stop <= end,
        "resident factor leaves its allocation"
    );
    Ok(())
}

impl BlockLinear {
    /// A resident factor's view addresses the allocation in `owned`.
    pub(super) fn retain_resident(&self, s: &Arc<CudaStream>) -> Result<()> {
        match self {
            BlockLinear::Dense {
                weight,
                owned: Some(slice),
            } => resident_span(slice, s, weight),
            BlockLinear::Dense { owned: None, .. } | BlockLinear::UnboundInPlace { .. } => Ok(()),
            BlockLinear::Int8 {
                qweight,
                owned: Some(slice),
                ..
            } => resident_span(slice, s, qweight),
            BlockLinear::Int8 { owned: None, .. } => Ok(()),
            BlockLinear::LowRank { down, up, owned } if owned.len() == 2 => {
                resident_span(&owned[0], s, down)?;
                resident_span(&owned[1], s, up)
            }
            BlockLinear::LowRank { owned, .. } => {
                ensure!(owned.is_empty(), "low-rank resident factors");
                Ok(())
            }
        }
    }
}

pub(super) fn apply_linear(
    c: &BlockContext<'_>,
    linear: &BlockLinear,
    x: Tensor<bf16, 2>,
    y: Tensor<bf16, 2>,
    scratch: Option<StoredPtrs>,
) -> Result<()> {
    match linear {
        BlockLinear::Dense { weight, .. } => c.blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(*weight),
            x,
            &mut TensorMut(y),
        ),
        BlockLinear::Int8 {
            qweight,
            wscale,
            group,
            ..
        } => apply_int8(c, (*qweight, wscale.tensor, *group), x, y, scratch, false),
        BlockLinear::LowRank { down, up, .. } => apply_low_rank(c, *down, *up, x, y, scratch),
        BlockLinear::UnboundInPlace { block } => {
            bail!("{block}: in-place DiT linear is unbound")
        }
    }
}

fn apply_int8(
    c: &BlockContext<'_>,
    (qweight, wscale, group): (Tensor<i8, 2>, Tensor<f32, 1>, u32),
    x: Tensor<bf16, 2>,
    y: Tensor<bf16, 2>,
    scratch: Option<StoredPtrs>,
    fuse_silu: bool,
) -> Result<()> {
    let ptrs = scratch.context("stored linear without scratch")?;
    let rows = x.shape[0] as usize;
    let k = qweight.shape[1] as usize;
    let n = y.shape[1] as usize;
    ensure!(
        qweight.shape == [u32::try_from(n)?, u32::try_from(k)?]
            && wscale.shape == [u32::try_from(n)?]
            && x.shape[1] as usize == k * (1 + usize::from(fuse_silu))
            && y.shape[0] as usize == rows
            && rows <= ptrs.rows
            && k <= ptrs.k,
        "convrot shape"
    );
    if fuse_silu {
        ensure!(
            rows >= crate::numerics::convrot::TENSOR_CORE_ROWS
                && x.stride == [u64::from(x.shape[1]), 1]
                && k.is_multiple_of(8),
            "fused ConvRot input extent"
        );
        crate::backend::gpu::contracts::no_overlap(&x, &y, "gate/up", "ConvRot output")?;
    }
    let launch = c.kernels.stored_launch(c.s.context())?;
    // fwht_quantize reads bf16. linear reads the upcast f32.
    let x_ptr = if rows >= crate::numerics::convrot::TENSOR_CORE_ROWS {
        x.ptr
    } else {
        let count = rows * k;
        unsafe {
            c.s.launch_builder(&launch.upcast)
                .arg(&x.ptr)
                .arg(&ptrs.x)
                .arg(&u32::try_from(count)?)
                .launch(flat(count))?;
        }
        ptrs.x
    };
    crate::backend::gpu::ops::convrot::launch_device(
        c.s,
        &launch.convrot,
        &crate::backend::gpu::ops::convrot::ConvrotArgs {
            x: x_ptr,
            qweight: qweight.ptr,
            wscale: wscale.ptr,
            y: y.ptr,
            codes: ptrs.codes,
            scales: ptrs.scales,
            rows: i32::try_from(rows)?,
            k: i32::try_from(k)?,
            n: i32::try_from(n)?,
            group: i32::try_from(group)?,
            product: ptrs.product,
            fuse_silu,
            rotate: ptrs.rotate,
        },
    )
}

fn int8_linear(linear: &BlockLinear) -> Option<(Tensor<i8, 2>, Tensor<f32, 1>, u32)> {
    match linear {
        BlockLinear::Int8 {
            qweight,
            wscale,
            group,
            ..
        } => Some((*qweight, wscale.tensor, *group)),
        _ => None,
    }
}

/// Int8 Q, K, and V at or above [`crate::convrot::TENSOR_CORE_ROWS`] share one rotate-quant of the bf16 norm.
fn apply_shared_qkv(
    c: &BlockContext<'_>,
    w: &BlockWeights,
    work: &BlockWork,
    scratch: Option<StoredPtrs>,
) -> Result<bool> {
    let Some(q) = int8_linear(&w.linears[Q]) else {
        return Ok(false);
    };
    let Some(k) = int8_linear(&w.linears[K]) else {
        return Ok(false);
    };
    let Some(v) = int8_linear(&w.linears[V]) else {
        return Ok(false);
    };
    let rows = work.rows;
    if rows < crate::numerics::convrot::TENSOR_CORE_ROWS {
        return Ok(false);
    }
    ensure!(
        q.0.shape[1] == k.0.shape[1] && k.0.shape[1] == v.0.shape[1] && q.2 == k.2 && k.2 == v.2,
        "convrot shared activation"
    );
    let ptrs = scratch.context("stored linear without scratch")?;
    let h = c.spec.hidden;
    let width = c.spec.heads * c.spec.head_dim;
    let kdim = usize::try_from(q.0.shape[1])?;
    let n = usize::try_from(q.0.shape[0])?;
    ensure!(
        k.0.shape[0] == q.0.shape[0]
            && v.0.shape[0] == q.0.shape[0]
            && kdim == h
            && n == width
            && q.1.shape[0] == q.0.shape[0]
            && k.1.shape[0] == k.0.shape[0]
            && v.1.shape[0] == v.0.shape[0]
            && rows <= ptrs.rows
            && kdim <= ptrs.k,
        "convrot shape"
    );
    let launch = c.kernels.stored_launch(c.s.context())?;
    let x = rows_view(&work.normed, c.s, 0, rows, h, h)?;
    let group = i32::try_from(q.2)?;
    let rows_i = i32::try_from(rows)?;
    let k_i = i32::try_from(kdim)?;
    let convrot_batch =
        crate::backend::gpu::ops::common::begin_fp16_batch(c.kernels.fp16_store, c.s)?;
    crate::backend::gpu::ops::convrot::launch_rotate_quant(
        c.s,
        &launch.convrot,
        &crate::backend::gpu::ops::convrot::ConvrotArgs {
            x: x.ptr,
            qweight: 0,
            wscale: 0,
            y: 0,
            codes: ptrs.codes,
            scales: ptrs.scales,
            rows: rows_i,
            k: k_i,
            n: 0,
            group,
            product: ProductKernel::NFast,
            fuse_silu: false,
            rotate: work.rotate[Q],
        },
    )?;
    for ((qweight, wscale, _), y) in [
        (
            (q.0, q.1, q.2),
            work.attn_rows_view(c.s, work.q_raw_offset(), rows, width)?,
        ),
        (
            (k.0, k.1, k.2),
            work.attn_rows_view(c.s, work.k_raw_offset(), rows, width)?,
        ),
        (
            (v.0, v.1, v.2),
            rows_view(&work.v_raw, c.s, 0, rows, width, width)?,
        ),
    ] {
        crate::backend::gpu::ops::convrot::launch_product(
            c.s,
            &launch.convrot,
            &crate::backend::gpu::ops::convrot::ConvrotArgs {
                x: ptrs.x,
                qweight: qweight.ptr,
                wscale: wscale.ptr,
                y: y.ptr,
                codes: ptrs.codes,
                scales: ptrs.scales,
                rows: rows_i,
                k: k_i,
                n: i32::try_from(n)?,
                group,
                product: work.qkv_product,
                fuse_silu: false,
                rotate: None,
            },
        )?;
    }
    convrot_batch.finish()?;
    Ok(true)
}

fn apply_low_rank(
    c: &BlockContext<'_>,
    down: Tensor<bf16, 2>,
    up: Tensor<bf16, 2>,
    x: Tensor<bf16, 2>,
    y: Tensor<bf16, 2>,
    scratch: Option<StoredPtrs>,
) -> Result<()> {
    let ptrs = scratch.context("stored linear without scratch")?;
    let rows = x.shape[0] as usize;
    let k = x.shape[1] as usize;
    let n = y.shape[1] as usize;
    let rank = up.shape[1] as usize;
    let pitch = down.shape[0] as usize;
    ensure!(
        pitch == crate::models::minimax_h3::stored_low_rank_pitch(rank)
            && down.shape[1] as usize == k
            && up.shape[0] as usize == n
            && y.shape[0] as usize == rows
            && rows <= ptrs.rows
            && rank > 0
            && rank <= ptrs.rank
            && pitch <= ptrs.mid_pitch,
        "low-rank shape"
    );
    let span = |cols: usize| -> Result<u64> {
        u64::try_from(rows)?
            .checked_mul(u64::try_from(cols)?)
            .and_then(|elements| elements.checked_mul(2))
            .context("low-rank scratch bytes")
    };
    let mid = unsafe {
        Tensor::new(
            ptrs.mid,
            [u32::try_from(rows)?, u32::try_from(pitch)?],
            [u64::try_from(pitch)?, 1],
            span(pitch)?,
        )?
    };
    c.blas.linear_typed(
        crate::plan::op_contract::ExecutionPhase::Prefill,
        crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(down),
        x,
        &mut TensorMut(mid),
    )?;
    let up_x = if pitch == rank {
        mid
    } else {
        unsafe {
            Tensor::new(
                ptrs.mid,
                [u32::try_from(rows)?, u32::try_from(rank)?],
                [u64::try_from(pitch)?, 1],
                span(pitch)?,
            )?
        }
    };
    if pitch == rank {
        c.blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(up),
            up_x,
            &mut TensorMut(y),
        )
    } else {
        c.blas.linear_bf16_b_ld(up, up_x, &mut TensorMut(y), pitch)
    }
}

pub(super) fn f32_matrix(ptr: u64, rows: usize, cols: usize) -> Result<Tensor<f32, 2>> {
    let bytes = (rows as u64)
        .checked_mul(cols as u64)
        .and_then(|n| n.checked_mul(4))
        .context("F32 view bytes")?;
    unsafe {
        Tensor::new(
            ptr,
            [u32::try_from(rows)?, u32::try_from(cols)?],
            [u64::try_from(cols)?, 1],
            bytes,
        )
    }
}

fn wide_dense(
    c: &BlockContext<'_>,
    linear: &BlockLinear,
    x: Tensor<bf16, 2>,
    y: Tensor<f32, 2>,
    device_scale: Option<(u64, u64)>,
) -> Result<()> {
    let weight = match linear {
        BlockLinear::Dense { weight, .. } => *weight,
        BlockLinear::Int8 { .. } => bail!("sm75 F32 residual has no int8 down"),
        BlockLinear::LowRank { .. } => bail!("sm75 F32 residual requires a dense projection"),
        BlockLinear::UnboundInPlace { block } => {
            bail!("{block}: in-place DiT linear is unbound")
        }
    };
    platform::wide_dense(c, weight, x, y, device_scale)
}

pub(super) fn bind_low_precision(
    device: &Device,
    kernels: &mut BlockKernels,
    work: &mut BlockWork,
    text_work: &mut BlockWork,
    spec: &H3Spec,
) -> Result<()> {
    ensure!(
        kernels.lowp.is_none() && work.lowp.is_none() && text_work.lowp.is_none(),
        "low-precision attention is already bound"
    );
    ensure!(
        spec.head_dim == 128,
        "low-precision attention head_dim {}",
        spec.head_dim
    );
    // Transformer workspace holds the low-precision buffers. The text refiner workspace stays empty.
    let bound = crate::backend::gpu::ops::attention::lowp::bind(device)?;
    let main = crate::backend::gpu::ops::attention::lowp::allocate(
        &device.stream,
        work.rows,
        spec.heads,
        bound.fp8,
    )?;
    work.lowp = Some(main);
    kernels.lowp = Some(bound);
    ensure!(
        text_work.lowp.is_none(),
        "text refiner attention object holds low-precision buffers"
    );
    Ok(())
}

fn launch_low_precision(
    s: &Arc<CudaStream>,
    kernels: &BlockKernels,
    w: &BlockWeights,
    spec: &H3Spec,
    work: &BlockWork,
    rotary: (i32, u64),
) -> Result<()> {
    let lowp = kernels
        .lowp
        .as_ref()
        .context("low-precision attention kernel")?;
    let buffers = work
        .lowp
        .as_ref()
        .context("low-precision attention workspace")?;
    let rows = work.rows;
    let heads = spec.heads;
    let rows_i = i32::try_from(rows)?;
    let heads_i = i32::try_from(heads)?;
    let dim = i32::try_from(spec.head_dim)?;
    ensure!(dim == 128, "low-precision attention head_dim {dim}");
    let (rotary_width, rotary_table) = rotary;
    let rope = crate::backend::gpu::ops::attention::lowp::rope_launch(rows, heads)?;
    let mean = crate::backend::gpu::ops::attention::lowp::k_channel_mean_launch(heads)?;
    let quantize = crate::backend::gpu::ops::attention::lowp::k_quantize_launch(rows, heads)?;
    let attention =
        crate::backend::gpu::ops::attention::lowp::attention_launch(rows, heads, lowp.shared)?;
    let v_e4m3 = buffers.v_e4m3.as_ref().map(|v| pointer(v, s)).unwrap_or(0);
    let v_scale = buffers.v_scale.as_ref().map(|v| pointer(v, s)).unwrap_or(0);
    let fp8 = i32::from(lowp.fp8);
    let q_raw_ptr = work.attn_ptr(s, work.q_raw_offset());
    let k_raw_ptr = work.attn_ptr(s, work.k_raw_offset());
    let k_ptr = work.attn_ptr(s, work.k_offset());
    if lowp.fp8 {
        unsafe {
            s.launch_builder(&lowp.rotary_q)
                .arg(&q_raw_ptr)
                .arg(&w.norm_q.tensor.ptr)
                .arg(&buffers.q)
                .arg(&buffers.q_scale)
                .arg(&rotary_table)
                .arg(&0i32)
                .arg(&rows_i)
                .arg(&heads_i)
                .arg(&dim)
                .arg(&rotary_width)
                .arg(&rows_i)
                .arg(&spec.qk_norm_eps)
                .launch(rope)?;
        }
    } else {
        let q_bar = buffers.q_bar.as_ref().context("q block mean")?;
        let tiles = crate::backend::gpu::ops::attention::lowp::q_blockmean_launch(rows, heads)?;
        unsafe {
            s.launch_builder(&lowp.rotary_q)
                .arg(&q_raw_ptr)
                .arg(&w.norm_q.tensor.ptr)
                .arg(&buffers.q)
                .arg(&buffers.q_scale)
                .arg(q_bar)
                .arg(&rotary_table)
                .arg(&0i32)
                .arg(&rows_i)
                .arg(&heads_i)
                .arg(&dim)
                .arg(&rotary_width)
                .arg(&rows_i)
                .arg(&spec.qk_norm_eps)
                .launch(tiles)?;
        }
    }
    unsafe {
        s.launch_builder(&lowp.rotary_kv)
            .arg(&k_raw_ptr)
            .arg(&w.norm_k.tensor.ptr)
            .arg(&pointer(&work.v_raw, s))
            .arg(&k_ptr)
            .arg(&q_raw_ptr)
            .arg(&v_e4m3)
            .arg(&v_scale)
            .arg(&rotary_table)
            .arg(&0i32)
            .arg(&rows_i)
            .arg(&heads_i)
            .arg(&dim)
            .arg(&rotary_width)
            .arg(&rows_i)
            .arg(&spec.qk_norm_eps)
            .arg(&fp8)
            .launch(rope)?;
        s.launch_builder(&lowp.k_mean)
            .arg(&k_ptr)
            .arg(&buffers.k_mean)
            .arg(&rows_i)
            .arg(&heads_i)
            .arg(&1i32)
            .launch(mean)?;
        s.launch_builder(&lowp.quantize_k)
            .arg(&k_ptr)
            .arg(&buffers.k)
            .arg(&buffers.k_scale)
            .arg(&buffers.k_mean)
            .arg(&rows_i)
            .arg(&heads_i)
            .arg(&1i32)
            .launch(quantize)?;
    }
    if lowp.fp8 {
        let v = buffers.v_e4m3.as_ref().context("e4m3 V")?;
        let scale = buffers.v_scale.as_ref().context("e4m3 V scale")?;
        crate::backend::gpu::ops::attention::lowp::launch_fp8(
            s,
            &lowp.attention,
            &crate::backend::gpu::ops::attention::lowp::Fp8Launch {
                pack_v: lowp.pack_v.as_ref(),
                q: &buffers.q,
                q_scale: &buffers.q_scale,
                k: &buffers.k,
                k_scale: &buffers.k_scale,
                v,
                v_scale: scale,
                out: &work.v_raw,
                rows,
                heads,
                shared: lowp.shared,
                tma: lowp.tma,
            },
        )?;
    } else {
        unsafe {
            let q_bar = buffers.q_bar.as_ref().context("q block mean")?;
            s.launch_builder(&lowp.attention)
                .arg(&buffers.q)
                .arg(&buffers.q_scale)
                .arg(&buffers.k)
                .arg(&buffers.k_scale)
                .arg(&q_raw_ptr)
                .arg(&work.v_raw)
                .arg(q_bar)
                .arg(&k_ptr)
                .arg(&buffers.k_mean)
                .arg(&rows_i)
                .arg(&heads_i)
                .launch(attention)?;
        }
    }
    Ok(())
}

#[cfg(test)]
fn dump_lowp_qkv(
    s: &Arc<CudaStream>,
    work: &BlockWork,
    heads: usize,
    modulated: bool,
) -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let Ok(root) = std::env::var("FF_LOWP_QKV_OUT") else {
        return Ok(());
    };
    let label = std::env::var("FF_LOWP_QKV_LABEL").ok();
    let one_layer = crate::test_support::lowp_capture::lowp_one_layer(label.as_deref())?;
    let Some(slot) =
        crate::test_support::lowp_capture::lowp_capture_slot(work.rows, modulated, one_layer)
    else {
        return Ok(());
    };
    static REFINER: AtomicBool = AtomicBool::new(false);
    static LAYER: AtomicBool = AtomicBool::new(false);
    static ONE: AtomicBool = AtomicBool::new(false);
    let taken = match slot {
        crate::test_support::lowp_capture::LowpCaptureSlot::Refiner => &REFINER,
        crate::test_support::lowp_capture::LowpCaptureSlot::Layer => &LAYER,
        crate::test_support::lowp_capture::LowpCaptureSlot::One => &ONE,
    };
    if taken.swap(true, Ordering::Relaxed) {
        return Ok(());
    }
    let dir = std::path::Path::new(&root).join(work.rows.to_string());
    std::fs::create_dir_all(&dir)?;
    let write = |name: &str, values: &[bf16]| -> Result<()> {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for value in values {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        std::fs::write(dir.join(name), bytes)?;
        Ok(())
    };
    let packed = s.clone_dtoh(&work.attention_kv)?;
    let n = work
        .rows
        .checked_mul(heads * 128)
        .context("lowp capture elements")?;
    let slot = |offset: usize| -> Result<&[bf16]> {
        let end = offset.checked_add(n).context("lowp capture slot")?;
        packed
            .get(offset..end)
            .context("lowp capture slot exceeds attention_kv")
    };
    write("q.bin", slot(work.q_offset())?)?;
    write("k.bin", slot(work.k_offset())?)?;
    write("v.bin", slot(work.q_raw_offset())?)?;
    let label_text = label.as_deref().map(str::trim).unwrap_or("");
    std::fs::write(
        dir.join("meta.txt"),
        format!(
            "rows={} heads={} dim=128 q=row-major k=head-major v=head-major label={label_text} modulated={}\n",
            work.rows,
            heads,
            u8::from(modulated)
        ),
    )?;
    Ok(())
}

/// One MiniMax-H3 transformer or token refiner block over `x [rows, hidden]` in place, BF16. The `LORA` monomorph
/// applies LoRA online at `c.lora_scale`; the other monomorph launches no LoRA GEMM. A modulated block's `rotary`
/// is `[rows, 6 * rope_freq_dim]` from `rotary_table`. A dropped block returns `x`.
pub(crate) fn block_forward<const LORA: bool>(
    c: &BlockContext<'_>,
    flash: &mut Flash,
    w: &BlockWeights,
    conditioning: &Conditioning<'_>,
    x: &mut CudaSlice<bf16>,
    work: &mut BlockWork,
) -> Result<()> {
    block_forward_tail::<LORA>(c, flash, w, conditioning, x, work, None)
}

pub(super) fn block_forward_tail<const LORA: bool>(
    c: &BlockContext<'_>,
    flash: &mut Flash,
    w: &BlockWeights,
    conditioning: &Conditioning<'_>,
    x: &mut CudaSlice<bf16>,
    work: &mut BlockWork,
    tail: Option<NormTail>,
) -> Result<()> {
    let (s, blas, kernels, spec, lora_scale) = (c.s, c.blas, c.kernels, c.spec, c.lora_scale);
    let rows = work.rows;
    let (h, width, r) = (spec.hidden, spec.heads * spec.head_dim, w.rank);
    let (rotary_width, rotary_table, modulation) = match conditioning {
        Conditioning::Modulated { rotary, modulation } => {
            ensure!(
                rotary.len() == work.capacity * 6 * spec.rope_freq_dim
                    && modulation.index.len() == rows,
                "conditioning extents differ from the work rows"
            );
            ensure!(
                modulation.offset + modulation.entries as usize * 6 * h <= modulation.table.len(),
                "modulation table extent"
            );
            (6 * spec.rope_freq_dim, pointer(rotary, s), Some(modulation))
        }
        Conditioning::Plain => (0, work.attn_ptr(s, work.q_offset()), None),
    };
    let wide = work.wide_launch;
    if LORA && wide.is_some() {
        bail!("sm75 F32 residual has no LoRA down");
    }
    if wide.is_none() {
        ensure!(
            x.len() == work.capacity * h,
            "block residual capacity differs from work"
        );
    }
    if w.dropped {
        return Ok(());
    }
    let skip_norm1 = std::mem::replace(&mut work.skip_norm1, false);
    #[cfg(test)]
    let serial_norm = kernels.serial_norm_modulate.get();
    #[cfg(not(test))]
    let serial_norm = false;
    let stride = 6 * h;
    let (table, index, entries) = match modulation {
        Some(m) => (
            pointer(m.table, s) + 2 * m.offset as u64,
            pointer(m.index, s),
            m.entries,
        ),
        None => (0, 0, 0),
    };
    let chunk = |c: usize| table + (2 * c * h) as u64;
    let rows_i = i32::try_from(rows)?;
    let row_grid = LaunchConfig {
        grid_dim: (u32::try_from(rows)?, u32::try_from(h.div_ceil(256))?, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let normed = pointer(&work.normed, s);
    let xp = match wide {
        Some(wide) => wide.x,
        None => pointer(x, s),
    };
    let y_out = wide.map(|wide| wide.out).unwrap_or(normed);
    let hidden_norm = |weight: &VectorWeight<bf16>, shift: usize, scale: usize| -> Result<()> {
        let n = NormRows {
            input: xp,
            weight: weight.tensor.ptr,
            output: normed,
            rows,
            dim: h,
            threads: HIDDEN_NORM_THREADS,
            eps: spec.norm_eps,
        };
        if modulation.is_some() {
            let m = ModulateRows {
                data: normed,
                shift: chunk(shift),
                scale: chunk(scale),
                index,
                rows,
                dim: h,
                stride,
                entries,
            };
            if wide.is_some() {
                kernels.rms_wide_mod(s, n, m)
            } else {
                kernels.rms_norm_modulate_f32(s, n, m)
            }
        } else if wide.is_some() {
            kernels.rms_wide(s, n)
        } else {
            kernels.rms_norm_f32(s, n)
        }
    };
    let gated_add = |residual: u64, update: u64, gate: usize| -> Result<()> {
        if wide.is_some() {
            let kernel = kernels.wide_kernels()?.row_gated_add_f32.clone();
            unsafe {
                s.launch_builder(&kernel)
                    .arg(&residual)
                    .arg(&update)
                    .arg(&chunk(gate))
                    .arg(&index)
                    .arg(&rows_i)
                    .arg(&i32::try_from(h)?)
                    .arg(&(stride as u64))
                    .arg(&entries)
                    .launch(row_grid)?;
            }
            return Ok(());
        }
        kernels.prepare_fp16_store(s, &kernels.modulate_module, "modulate")?;
        unsafe {
            s.launch_builder(&kernels.gated_add)
                .arg(&residual)
                .arg(&update)
                .arg(&chunk(gate))
                .arg(&index)
                .arg(&rows_i)
                .arg(&i32::try_from(h)?)
                .arg(&(stride as u64))
                .arg(&entries)
                .launch(row_grid)?;
        }
        kernels.finish_fp16_store(s, &kernels.modulate_module, "gated_add")
    };
    let residual = |residual: u64, update: u64| -> Result<()> {
        if wide.is_some() {
            return kernels.residual_wide(s, residual, update, rows * h);
        }
        kernels.prepare_fp16_store(s, &kernels.norm_module, "norm")?;
        unsafe {
            s.launch_builder(&kernels.residual)
                .arg(&residual)
                .arg(&update)
                .arg(&i32::try_from(rows * h)?)
                .launch(flat(rows * h / 8))?;
        }
        kernels.finish_fp16_store(s, &kernels.norm_module, "residual")
    };
    let scratch = stored_ptrs(s, work);
    let base = |index: usize, x: Tensor<bf16, 2>, y: Tensor<bf16, 2>| -> Result<()> {
        let scratch = scratch.map(|mut ptrs| {
            ptrs.product = work.product[index][0];
            ptrs.rotate = work.rotate[index];
            ptrs
        });
        w.apply_projection(c, index, x, y, scratch)
    };
    if skip_norm1 {
        ensure!(
            modulation.is_some(),
            "skipped norm1 on an unmodulated block"
        );
    } else {
        hidden_norm(&w.norm1, 0, 1)?;
    }
    let q_base = if work.fused_qkv.is_some() {
        ensure!(
            LORA && modulation.is_some() && work.lowp.is_none() && work.rank == r,
            "fused LoRA block mismatch"
        );
        work.q_offset()
    } else {
        work.q_raw_offset()
    };
    if apply_shared_qkv(c, w, work, scratch)? {
        ensure!(
            work.fused_qkv.is_none(),
            "shared INT8 QKV cannot feed fused LoRA"
        );
    } else {
        for (index, out) in [
            (Q, work.attn_rows_view(s, q_base, rows, width)?),
            (K, work.attn_rows_view(s, work.k_raw_offset(), rows, width)?),
            (V, rows_view(&work.v_raw, s, 0, rows, width, width)?),
        ] {
            base(index, rows_view(&work.normed, s, 0, rows, h, h)?, out)?;
        }
    }
    if LORA {
        blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(matrix(&w.qkv_a, s, 3 * r, h)?),
            rows_view(&work.normed, s, 0, rows, h, h)?,
            &mut TensorMut(rows_view(&work.lora, s, 0, rows, 3 * r, 3 * r)?),
        )?;
        let mut weights = [0; 3];
        for (i, (b, out)) in [
            (&w.q_b, work.attn_rows_view(s, q_base, rows, width)?),
            (
                &w.k_b,
                work.attn_rows_view(s, work.k_raw_offset(), rows, width)?,
            ),
            (&w.v_b, matrix(&work.v_raw, s, rows, width)?),
        ]
        .into_iter()
        .enumerate()
        {
            let b = matrix(b, s, width, r)?;
            let x = rows_view(&work.lora, s, i * r, rows, r, 3 * r)?;
            if work.fused_qkv.is_some() {
                BlockKernels::update_grid(true, b, x, &TensorMut(out), lora_scale)?;
                weights[i] = b.ptr;
            } else {
                kernels.lora_update(s, b, x, &mut TensorMut(out), lora_scale)?;
            }
        }
        if let Some(qkv) = &work.fused_qkv {
            let heads = u32::try_from(spec.heads)?;
            let cfg = LaunchConfig {
                grid_dim: (heads, u32::try_from(rows.div_ceil(64))?, 3),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                s.launch_builder(qkv)
                    .arg(&weights[0])
                    .arg(&weights[1])
                    .arg(&weights[2])
                    .arg(&pointer(&work.lora, s))
                    .arg(&work.attn_ptr(s, q_base))
                    .arg(&work.attn_ptr(s, work.k_raw_offset()))
                    .arg(&pointer(&work.v_raw, s))
                    .arg(&work.attn_ptr(s, work.k_offset()))
                    .arg(&work.attn_ptr(s, work.q_raw_offset()))
                    .arg(&w.norm_q.tensor.ptr)
                    .arg(&w.norm_k.tensor.ptr)
                    .arg(&rotary_table)
                    .arg(&rows_i)
                    .arg(&i32::try_from(width)?)
                    .arg(&i32::try_from(r)?)
                    .arg(&lora_scale)
                    .arg(&i32::try_from(rotary_width)?)
                    .arg(&spec.qk_norm_eps)
                    .launch(cfg)?;
            }
        }
    }
    let head_rows = rows * spec.heads;
    let qk_rope_cfg = LaunchConfig {
        grid_dim: (u32::try_from(head_rows.div_ceil(QK_ROPE_WARPS))?, 1, 1),
        block_dim: (QK_ROPE_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    if work.lowp.is_some() {
        launch_low_precision(
            s,
            kernels,
            w,
            spec,
            work,
            (i32::try_from(rotary_width)?, rotary_table),
        )?;
    } else {
        if work.fused_qkv.is_none() {
            ensure!(
                spec.head_dim > 0 && spec.head_dim <= 256 && spec.head_dim.is_multiple_of(8),
                "H3 query head_dim {} is not a multiple of 8 within 256",
                spec.head_dim
            );
            // `rmsnorm_rotary_q_rows` and `_kv_rows`: two passes of 32 / L items a warp, L = head_dim / 8 rounded up to a power of 2.
            let q_items = 2 * (32 / (spec.head_dim / 8).next_power_of_two());
            let q_cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(head_rows.div_ceil(QK_ROPE_WARPS * q_items))?,
                    1,
                    1,
                ),
                ..qk_rope_cfg
            };
            let q_raw_ptr = work.attn_ptr(s, work.q_raw_offset());
            let k_raw_ptr = work.attn_ptr(s, work.k_raw_offset());
            let q_ptr = work.attn_ptr(s, work.q_offset());
            let k_ptr = work.attn_ptr(s, work.k_offset());
            kernels.prepare_fp16_store(s, &kernels.norm_module, "norm")?;
            unsafe {
                s.launch_builder(&kernels.rotary_q)
                    .arg(&q_raw_ptr)
                    .arg(&w.norm_q.tensor.ptr)
                    .arg(&q_ptr)
                    .arg(&rotary_table)
                    .arg(&0i32)
                    .arg(&rows_i)
                    .arg(&i32::try_from(spec.heads)?)
                    .arg(&i32::try_from(spec.head_dim)?)
                    .arg(&i32::try_from(rotary_width)?)
                    .arg(&rows_i)
                    .arg(&spec.qk_norm_eps)
                    .launch(q_cfg)?;
            }
            kernels.finish_fp16_store(s, &kernels.norm_module, "q")?;
            kernels.prepare_fp16_store(s, &kernels.norm_module, "norm")?;
            unsafe {
                s.launch_builder(&kernels.rotary_kv)
                    .arg(&k_raw_ptr)
                    .arg(&w.norm_k.tensor.ptr)
                    .arg(&pointer(&work.v_raw, s))
                    .arg(&k_ptr)
                    .arg(&q_raw_ptr)
                    .arg(&rotary_table)
                    .arg(&0i32)
                    .arg(&rows_i)
                    .arg(&i32::try_from(spec.heads)?)
                    .arg(&i32::try_from(spec.head_dim)?)
                    .arg(&i32::try_from(rotary_width)?)
                    .arg(&rows_i)
                    .arg(&spec.qk_norm_eps)
                    .launch(q_cfg)?;
            }
            kernels.finish_fp16_store(s, &kernels.norm_module, "k")?;
        }
        #[cfg(test)]
        dump_lowp_qkv(s, work, spec.heads, modulation.is_some())?;
        let flash_offsets = [work.q_offset(), work.k_offset(), work.q_raw_offset(), 0];
        flash.run_masked_with_offsets(
            crate::backend::gpu::ops::attention::flash::Query {
                q: &work.attention_kv,
                q_row_stride: width,
                k: &work.attention_kv,
                v: &work.attention_kv,
                out: &mut work.v_raw,
                shape: Shape {
                    rows,
                    start: 0,
                    q_heads: spec.heads,
                    kv_heads: spec.heads,
                    capacity: rows,
                    head_dim: spec.head_dim,
                    causal: false,
                    window_left: None,
                },
                keys: rows,
                prefix: None,
                image_blocks: None,
            },
            flash_offsets,
        )?;
    }
    if let Some(wide) = wide {
        wide_dense(
            c,
            &w.linears[OUT],
            rows_view(&work.v_raw, s, 0, rows, width, width)?,
            f32_matrix(wide.out, rows, h)?,
            None,
        )?;
    } else {
        base(
            OUT,
            rows_view(&work.v_raw, s, 0, rows, width, width)?,
            rows_view(&work.normed, s, 0, rows, h, h)?,
        )?;
    }
    if LORA {
        lora_pair(
            c,
            rows_view(&work.v_raw, s, 0, rows, width, width)?,
            (&w.out_a, &w.out_b),
            &mut work.lora,
            rows_view(&work.normed, s, 0, rows, h, h)?,
            false,
            None,
        )?;
    }
    let fuse_norm = |gate_chunk: usize, tail: NormTail| -> Result<()> {
        let add = GatedAddRms {
            x: xp,
            y: y_out,
            gate: chunk(gate_chunk),
            gate_index: index,
            gate_stride: stride,
            gate_entries: entries,
            weight: tail.weight,
            output: normed,
            shift: tail.shift,
            scale: tail.scale,
            norm_index: tail.index,
            norm_stride: tail.stride,
            norm_entries: tail.entries,
            rows,
            dim: h,
            eps: tail.eps,
        };
        if let Some(out) = tail.terminal {
            return kernels.terminal_norm(s, &add, out, wide.is_some());
        }
        if wide.is_some() {
            kernels.gated_add_rms_wide(s, &add)
        } else {
            kernels.gated_add_rms(s, &add)
        }
    };
    if modulation.is_some() && !serial_norm {
        fuse_norm(
            2,
            NormTail {
                weight: w.norm2.tensor.ptr,
                shift: chunk(3),
                scale: chunk(4),
                index,
                stride,
                entries,
                eps: spec.norm_eps,
                terminal: None,
                arms_norm1: false,
            },
        )?;
    } else if modulation.is_some() {
        gated_add(xp, y_out, 2)?;
        hidden_norm(&w.norm2, 3, 4)?;
    } else {
        residual(xp, y_out)?;
        hidden_norm(&w.norm2, 3, 4)?;
    }
    #[cfg(test)]
    if work.keep_normed {
        work.normed_probe = s.clone_dtoh(&work.normed)?;
    }
    ffn_forward::<false, LORA>(c, w, work, scratch)?;
    if let Some(tail) = tail.filter(|_| modulation.is_some() && !serial_norm) {
        let arms_norm1 = tail.arms_norm1;
        fuse_norm(5, tail)?;
        work.skip_norm1 = arms_norm1;
    } else if modulation.is_some() {
        gated_add(xp, y_out, 5)?;
    } else {
        residual(xp, y_out)?;
    }
    Ok(())
}

/// FFN rows overwrite their input after the gated projection; scratch is reused between chunks.
pub(super) fn ffn_forward<const SHIFT_INPUT: bool, const LORA: bool>(
    c: &BlockContext<'_>,
    w: &BlockWeights,
    work: &mut BlockWork,
    scratch: Option<StoredPtrs>,
) -> Result<()> {
    let (s, h, f, rows) = (c.s, c.spec.hidden, c.spec.ffn, work.rows);
    let chunk = work.chunk;
    let products = &work.product;
    let rotate = work.rotate;
    let rotate_fused_down = work.rotate_fused_down;
    let wide = work.wide_launch;
    let fused_down = if !LORA && !SHIFT_INPUT {
        int8_linear(&w.linears[FF_OUT])
    } else {
        None
    };
    if wide.is_some() && fused_down.is_some() {
        bail!("sm75 F32 residual has no int8 down");
    }
    if LORA && wide.is_some() {
        bail!("sm75 F32 residual has no LoRA down");
    }
    let base = |index: usize, x: Tensor<bf16, 2>, y: Tensor<bf16, 2>| -> Result<()> {
        let scratch = scratch.map(|mut ptrs| {
            let tail = usize::from(x.shape[0] as usize != chunk);
            ptrs.product = products[index][tail];
            ptrs.rotate = rotate[index];
            ptrs
        });
        if let BlockLinear::Dense { weight, .. } = &w.linears[index]
            && wide.is_none()
            && c.blas.bf16_row_family()
        {
            return c
                .blas
                .linear_row_family(*weight, x, &mut TensorMut(y), 1.0, 0.0);
        }
        w.apply_projection(c, index, x, y, scratch)
    };
    let swiglu = &c.kernels.swiglu;
    #[cfg(feature = "rocm")]
    let swiglu = if work.gated.stride[0] == f as u64 {
        swiglu
    } else {
        &c.kernels.swiglu_padded
    };
    for start in (0..rows).step_by(chunk) {
        let n = chunk.min(rows - start);
        let input_start = start;
        #[cfg(test)]
        let input_start = if work.repeat_ffn_input {
            0
        } else {
            input_start
        };
        base(
            FF_IN,
            rows_view(&work.normed, s, input_start * h, n, h, h)?,
            work.hidden.prefix_rows(u32::try_from(n)?)?,
        )?;
        if LORA {
            lora_pair(
                c,
                rows_view(&work.normed, s, input_start * h, n, h, h)?,
                (&w.in_a, &w.in_b),
                &mut work.lora,
                work.hidden.prefix_rows(u32::try_from(n)?)?,
                work.fixed_lora,
                work.fused_ffn.as_ref().map(|gate| (gate, work.gated)),
            )?;
        }
        let output = rows_view(&work.normed, s, start * h, n, h, h)?;
        if let Some(weights) = fused_down
            && n >= crate::numerics::convrot::TENSOR_CORE_ROWS
        {
            let scratch = scratch.map(|mut ptrs| {
                let tail = usize::from(n != chunk);
                ptrs.product = products[FF_OUT][tail];
                ptrs.rotate = rotate_fused_down;
                ptrs
            });
            apply_int8(
                c,
                weights,
                work.hidden.prefix_rows(u32::try_from(n)?)?,
                output,
                scratch,
                true,
            )?;
            continue;
        }
        let hidden = work.hidden.ptr + if SHIFT_INPUT { 256 } else { 0 };
        let gated = work.gated.ptr;
        if let Some(scale) = wide {
            c.kernels.swiglu_scaled(s, scale, hidden, gated, n, f)?;
            let y = f32_matrix(scale.out + (start * h * 4) as u64, n, h)?;
            wide_dense(
                c,
                &w.linears[FF_OUT],
                work.gated.prefix_rows(u32::try_from(n)?)?,
                y,
                Some((scale.alpha, scale.beta)),
            )?;
            continue;
        }
        let cfg = ops::silu_mul_grid(n, f, hidden, gated)?;
        if !LORA || work.fused_ffn.is_none() {
            c.kernels
                .prepare_fp16_store(s, &c.kernels.act_module, "act")?;
            unsafe {
                s.launch_builder(swiglu)
                    .arg(&hidden)
                    .arg(&gated)
                    .arg(&i32::try_from(n)?)
                    .arg(&i32::try_from(f)?)
                    .arg(&3i32)
                    .launch(cfg)?;
            }
            c.kernels
                .finish_fp16_store(s, &c.kernels.act_module, "ffn")?;
        }
        base(FF_OUT, work.gated.prefix_rows(u32::try_from(n)?)?, output)?;
        if LORA {
            lora_pair(
                c,
                work.gated.prefix_rows(u32::try_from(n)?)?,
                (&w.ffo_a, &w.ffo_b),
                &mut work.lora,
                rows_view(&work.normed, s, start * h, n, h, h)?,
                work.fixed_lora,
                None,
            )?;
        }
    }
    Ok(())
}

/// One RMSNorm launch: `rows` rows of `dim` elements, one block of `threads` per row.
pub(super) struct NormRows {
    pub(super) input: u64,
    pub(super) weight: u64,
    pub(super) output: u64,
    pub(super) rows: usize,
    pub(super) dim: usize,
    pub(super) threads: u32,
    pub(super) eps: f32,
}

/// Gated residual plus the RMSNorm that reads the stored BF16 row. `output` may alias `y`.
pub(super) struct GatedAddRms {
    pub(super) x: u64,
    pub(super) y: u64,
    pub(super) gate: u64,
    pub(super) gate_index: u64,
    pub(super) gate_stride: usize,
    pub(super) gate_entries: u32,
    pub(super) weight: u64,
    pub(super) output: u64,
    pub(super) shift: u64,
    pub(super) scale: u64,
    pub(super) norm_index: u64,
    pub(super) norm_stride: usize,
    pub(super) norm_entries: u32,
    pub(super) rows: usize,
    pub(super) dim: usize,
    pub(super) eps: f32,
}

/// Norm applied to the gated residual: the next live block's norm1, or `norm_out` on the last live block.
#[derive(Clone, Copy)]
pub(super) struct NormTail {
    weight: u64,
    shift: u64,
    scale: u64,
    index: u64,
    stride: usize,
    entries: u32,
    eps: f32,
    pub(super) arms_norm1: bool,
    terminal: Option<HeadRows>,
}

#[derive(Clone, Copy)]
pub(super) struct HeadRows {
    pub(super) ptr: u64,
    pub(super) first: usize,
    pub(super) rows: usize,
    pub(super) dim: usize,
}

impl HeadRows {
    pub(super) fn new(
        ptr: u64,
        capacity: usize,
        total: usize,
        first: usize,
        dim: usize,
    ) -> Result<Self> {
        let rows = total.checked_sub(first).context("terminal suffix")?;
        let count = rows.checked_mul(dim).context("terminal head elements")?;
        ensure!(
            count <= capacity && ptr.is_multiple_of(16),
            "terminal F32 extent or alignment"
        );
        Ok(Self {
            ptr,
            first,
            rows,
            dim,
        })
    }
    pub(super) fn view(self, first: usize, rows: usize) -> Result<Tensor<f32, 2>> {
        let start = first
            .checked_sub(self.first)
            .context("terminal head offset")?;
        ensure!(
            start.checked_add(rows).is_some_and(|end| end <= self.rows),
            "terminal head extent"
        );
        f32_matrix(self.ptr + 4 * (start * self.dim) as u64, rows, self.dim)
    }
}

pub(super) fn projection_from_view(
    s: &Arc<CudaStream>,
    blas: &Blas,
    bias: &CudaFunction,
    [w, b]: [&CudaSlice<f32>; 2],
    input: Tensor<f32, 2>,
    (y, rows): (&CudaSlice<f32>, usize),
) -> Result<()> {
    let (n, k) = (b.len(), w.len() / b.len());
    blas.linear_f32(
        view(
            w,
            s,
            0,
            [u32::try_from(n)?, u32::try_from(k)?],
            [k as u64, 1],
        )?,
        input,
        &mut TensorMut(view(
            y,
            s,
            0,
            [u32::try_from(rows)?, u32::try_from(n)?],
            [n as u64, 1],
        )?),
    )?;
    projection_bias(s, bias, b, y, pointer(y, s), rows)
}

pub(super) struct Scale2Sources {
    pub(super) hidden: usize,
    pub(super) block_rows: usize,
    pub(super) pairs: u32,
    pub(super) timesteps: u32,
    pub(super) norm_eps: f32,
    pub(super) final_eps: f32,
    pub(super) table: u64,
    pub(super) block_table_len: usize,
    pub(super) head_rows: HeadRows,
    pub(super) norm_out_weight: u64,
    pub(super) norm_out_table: u64,
    pub(super) norm_table_len: usize,
    pub(super) row_pairs: u64,
    pub(super) row_timesteps: u64,
}

/// One `row_modulate` launch over dense `[rows, dim]` data with table rows of `stride` elements.
pub(super) struct ModulateRows {
    pub(super) data: u64,
    pub(super) shift: u64,
    pub(super) scale: u64,
    pub(super) index: u64,
    pub(super) rows: usize,
    pub(super) dim: usize,
    pub(super) stride: usize,
    pub(super) entries: u32,
}

// Only FP16-store targets (CUDA below sm80) define ff_fp16_store_fault in kernels.
#[cfg(any(feature = "cuda", test))]
#[derive(Default)]
pub(super) struct Fp16StoreTracker {
    depth: usize,
    stream: Option<usize>,
    pub(super) armed: Vec<(usize, &'static str)>,
}

#[cfg(any(feature = "cuda", test))]
impl Fp16StoreTracker {
    pub(super) fn begin(&mut self, stream: usize) -> Result<()> {
        if let Some(bound) = self.stream {
            ensure!(bound == stream, "FP16 store batch spans multiple streams");
        } else {
            self.stream = Some(stream);
        }
        self.depth += 1;
        Ok(())
    }

    pub(super) fn is_active(&self) -> bool {
        self.depth > 0
    }

    pub(super) fn check_stream(&self, stream: usize) -> Result<()> {
        ensure!(
            self.stream == Some(stream),
            "FP16 store batch used on mismatched stream"
        );
        Ok(())
    }

    pub(super) fn is_armed(&self, key: usize) -> bool {
        self.armed.iter().any(|&(existing, _)| existing == key)
    }

    pub(super) fn arm_key(&mut self, key: usize, label: &'static str) -> bool {
        if self.is_armed(key) {
            return false;
        }
        self.armed.push((key, label));
        true
    }

    pub(super) fn finish_keys(
        &mut self,
        stream: usize,
    ) -> Result<Option<Vec<(usize, &'static str)>>> {
        if self.depth == 0 {
            return Ok(None);
        }
        self.check_stream(stream)?;
        self.depth -= 1;
        if self.depth == 0 {
            self.stream = None;
            Ok(Some(std::mem::take(&mut self.armed)))
        } else {
            Ok(None)
        }
    }

    pub(super) fn unwind(&mut self) {
        if self.depth > 0 {
            self.depth -= 1;
            if self.depth == 0 {
                self.stream = None;
                self.armed.clear();
            }
        }
    }
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn check_fp16_fault_words(stage: &str, faults: &[(&str, [u8; 4])]) -> Result<()> {
    for &(label, bytes) in faults {
        ensure!(
            bytes == [0u8; 4],
            "FP16 store of {stage} ({label}) is non-finite or above 65504"
        );
    }
    Ok(())
}

impl BlockKernels {
    /// Y = R(Y + R(scale * R(X Wᵀ))), with R the runtime storage rounding.
    fn update_grid(
        tiled: bool,
        w: Tensor<bf16, 2>,
        x: Tensor<bf16, 2>,
        y: &TensorMut<bf16, 2>,
        scale: f32,
    ) -> Result<LaunchConfig> {
        use crate::backend::gpu::contracts::no_overlap;
        w.validate()?;
        x.validate()?;
        y.0.validate()?;
        let [output, rank] = w.shape;
        let rows = x.shape[0];
        ensure!(
            w.stride == [u64::from(rank), 1]
                && x.shape[1] == rank
                && x.stride[1] == 1
                && x.stride[0] >= u64::from(rank)
                && y.0.shape == [rows, output]
                && y.0.stride == [u64::from(output), 1]
                && output.is_multiple_of(2)
                && y.0.ptr.is_multiple_of(4)
                && rows.div_ceil(64) <= 65535
                && scale.is_finite(),
            "LoRA update requires W[out,rank], pitched X[rows,rank], dense paired Y[rows,out] and finite scale"
        );
        if tiled {
            ensure!(
                rank >= 8
                    && rank.is_multiple_of(8)
                    && x.stride[0].is_multiple_of(8)
                    && w.ptr.is_multiple_of(16)
                    && x.ptr.is_multiple_of(16),
                "LoRA 64x128 update requires rank>=8 multiple of 8, X pitch multiple of 8, and 16B-aligned W/X"
            );
        }
        no_overlap(&w, &y.0, "LoRA B", "base")?;
        no_overlap(&x, &y.0, "LoRA A output", "base")?;
        let (tile_n, threads) = if tiled { (128, 256) } else { (64, 128) };
        Ok(LaunchConfig {
            grid_dim: (output.div_ceil(tile_n), rows.div_ceil(64), 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        })
    }

    pub(super) fn lora_update(
        &self,
        s: &Arc<CudaStream>,
        w: Tensor<bf16, 2>,
        x: Tensor<bf16, 2>,
        y: &mut TensorMut<bf16, 2>,
        scale: f32,
    ) -> Result<()> {
        let cfg = Self::update_grid(self.rounded_update_64x128, w, x, y, scale)?;
        let [output, rank] = w.shape;
        let rows = x.shape[0];
        let pitch = i32::try_from(x.stride[0])?;
        let output = i32::try_from(output)?;
        self.prepare_fp16_store(s, &self.gemm_module, "LoRA B")?;
        unsafe {
            s.launch_builder(&self.rounded_update)
                .arg(&w.ptr)
                .arg(&x.ptr)
                .arg(&y.0.ptr)
                .arg(&rows)
                .arg(&output)
                .arg(&i32::try_from(rank)?)
                .arg(&pitch)
                .arg(&scale)
                .launch(cfg)?;
        }
        self.finish_fp16_store(s, &self.gemm_module, "LoRA B")
    }

    pub(super) fn prepare_fp16_store(
        &self,
        s: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        label: &'static str,
    ) -> Result<()> {
        prepare_fp16_store_at(self.fp16_store, s, module, label)
    }

    pub(super) fn finish_fp16_store(
        &self,
        s: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        tensor: &str,
    ) -> Result<()> {
        finish_fp16_store_at(self.fp16_store, s, module, tensor)
    }

    #[cfg(test)]
    pub(super) fn rms_norm_modulate(
        &self,
        s: &Arc<CudaStream>,
        n: NormRows,
        m: ModulateRows,
    ) -> Result<()> {
        self.prepare_norm_modulate(&n, &m)?;
        self.launch_norm_modulate(s, &self.norm_modulate, &n, &m)
    }

    /// Weight multiplies in f32. The modulate stores keep the four BF16 rounds.
    /// The test-only serial flag swaps the fused launch for the separate
    /// f32 norm and row modulation, so the identity gates compare distinct
    /// paths.
    pub(super) fn rms_norm_modulate_f32(
        &self,
        s: &Arc<CudaStream>,
        n: NormRows,
        m: ModulateRows,
    ) -> Result<()> {
        self.prepare_norm_modulate(&n, &m)?;
        #[cfg(test)]
        if self.serial_norm_modulate.get() {
            self.rms_norm_f32(s, n)?;
            return self.row_modulate(s, m);
        }
        self.launch_norm_modulate(s, &self.norm_modulate_f32, &n, &m)
    }

    fn prepare_norm_modulate(&self, n: &NormRows, m: &ModulateRows) -> Result<()> {
        ensure!(
            n.rows == m.rows && n.dim == m.dim && n.output == m.data,
            "RMSNorm modulation output extent"
        );
        ensure!(
            n.rows > 0
                && n.dim > 0
                && n.dim.is_multiple_of(8)
                && n.threads == HIDDEN_NORM_THREADS
                && n.dim / 8 <= n.threads as usize
                && m.stride >= n.dim
                && m.entries > 0
                && m.index != 0
                && m.index.is_multiple_of(4),
            "RMSNorm modulation launch extent"
        );
        for p in [n.input, n.weight, n.output, m.shift, m.scale] {
            ensure!(
                p != 0 && p.is_multiple_of(16),
                "RMSNorm modulation alignment"
            );
        }
        n.rows
            .checked_mul(n.dim)
            .context("RMSNorm element extent overflow")?;
        m.stride
            .checked_mul(m.entries as usize)
            .context("modulation table extent overflow")?;
        Ok(())
    }

    fn launch_norm_modulate(
        &self,
        s: &Arc<CudaStream>,
        kernel: &crate::backend::gpu::CudaFunction,
        n: &NormRows,
        m: &ModulateRows,
    ) -> Result<()> {
        self.prepare_fp16_store(s, &self.norm_module, "norm")?;
        unsafe {
            s.launch_builder(kernel)
                .arg(&n.input)
                .arg(&n.weight)
                .arg(&n.output)
                .arg(&m.shift)
                .arg(&m.scale)
                .arg(&m.index)
                .arg(&i32::try_from(n.rows)?)
                .arg(&i32::try_from(n.dim)?)
                .arg(&n.eps)
                .arg(&(m.stride as u64))
                .arg(&m.entries)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.rows)?, 1, 1),
                    block_dim: (n.threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.finish_fp16_store(s, &self.norm_module, "rms_norm_modulate")
    }

    pub(super) fn terminal_norm(
        &self,
        s: &Arc<CudaStream>,
        g: &GatedAddRms,
        out: HeadRows,
        wide: bool,
    ) -> Result<()> {
        ensure!(
            g.rows > 0
                && out.first <= g.rows
                && g.dim.is_multiple_of(8)
                && g.dim > 0
                && g.dim / 8 <= HIDDEN_NORM_THREADS as usize
                && g.norm_entries > 0
                && g.norm_stride >= g.dim
                && (!wide || self.fp16_store),
            "terminal norm shape"
        );
        self.prepare_fp16_store(s, &self.norm_module, "norm")?;
        unsafe {
            s.launch_builder(&self.terminal_norm)
                .arg(&g.x)
                .arg(&g.y)
                .arg(&g.gate)
                .arg(&g.gate_index)
                .arg(&(g.gate_stride as u64))
                .arg(&g.gate_entries)
                .arg(&g.weight)
                .arg(&out.ptr)
                .arg(&g.shift)
                .arg(&g.scale)
                .arg(&g.norm_index)
                .arg(&(g.norm_stride as u64))
                .arg(&g.norm_entries)
                .arg(&i32::try_from(g.dim)?)
                .arg(&g.eps)
                .arg(&i32::try_from(out.first)?)
                .arg(&i32::from(wide))
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(g.rows)?, 1, 1),
                    block_dim: (HIDDEN_NORM_THREADS, 1, 1),
                    shared_mem_bytes: u32::try_from(g.dim * 2)?,
                })?;
        }
        self.finish_fp16_store(s, &self.norm_module, "terminal norm")
    }

    pub(super) fn gated_add_rms(&self, s: &Arc<CudaStream>, g: &GatedAddRms) -> Result<()> {
        self.launch_gated_add_rms(s, &self.gated_add_rms, g)
    }

    #[cfg(test)]
    pub(super) fn gated_add_rms_raw(&self, s: &Arc<CudaStream>, g: &GatedAddRms) -> Result<()> {
        self.launch_gated_add_rms(s, &self.gated_add_rms_raw, g)
    }

    fn launch_gated_add_rms(
        &self,
        s: &Arc<CudaStream>,
        kernel: &crate::backend::gpu::CudaFunction,
        g: &GatedAddRms,
    ) -> Result<()> {
        ensure!(
            g.rows > 0
                && g.dim > 0
                && g.dim.is_multiple_of(8)
                && g.dim / 8 <= HIDDEN_NORM_THREADS as usize
                && g.gate_stride >= g.dim
                && g.norm_stride >= g.dim
                && g.gate_stride.is_multiple_of(8)
                && g.norm_stride.is_multiple_of(8)
                && g.gate_entries > 0
                && g.norm_entries > 0
                && g.gate_index != 0
                && g.norm_index != 0
                && g.gate_index.is_multiple_of(4)
                && g.norm_index.is_multiple_of(4)
                && g.x != g.y
                && g.x != g.output,
            "gated RMSNorm launch extent"
        );
        for p in [g.x, g.y, g.gate, g.weight, g.output, g.shift, g.scale] {
            ensure!(p != 0 && p.is_multiple_of(16), "gated RMSNorm alignment");
        }
        g.rows
            .checked_mul(g.dim)
            .context("gated RMSNorm element extent overflow")?;
        g.gate_stride
            .checked_mul(g.gate_entries as usize)
            .context("gate table extent overflow")?;
        g.norm_stride
            .checked_mul(g.norm_entries as usize)
            .context("norm table extent overflow")?;
        let rows = i32::try_from(g.rows)?;
        let dim = i32::try_from(g.dim)?;
        self.prepare_fp16_store(s, &self.norm_module, "norm")?;
        unsafe {
            s.launch_builder(kernel)
                .arg(&g.x)
                .arg(&g.y)
                .arg(&g.gate)
                .arg(&g.gate_index)
                .arg(&(g.gate_stride as u64))
                .arg(&g.gate_entries)
                .arg(&g.weight)
                .arg(&g.output)
                .arg(&g.shift)
                .arg(&g.scale)
                .arg(&g.norm_index)
                .arg(&(g.norm_stride as u64))
                .arg(&g.norm_entries)
                .arg(&rows)
                .arg(&dim)
                .arg(&g.eps)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(g.rows)?, 1, 1),
                    block_dim: (HIDDEN_NORM_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.finish_fp16_store(s, &self.norm_module, "gated_residual")
    }

    pub(super) fn conditioner_qk(
        &self,
        s: &Arc<CudaStream>,
        [q, k, v]: [u64; 3],
        [qw, kw, table]: [u64; 3],
        [qo, ko, vo]: [u64; 3],
        [rows, q_heads, kv_heads, dim]: [usize; 4],
        eps: f32,
    ) -> Result<()> {
        ensure!(
            dim > 0 && dim.is_multiple_of(2) && q_heads > 0 && kv_heads > 0,
            "conditioner Q/K shape"
        );
        self.prepare_fp16_store(s, &self.norm_module, "norm")?;
        unsafe {
            s.launch_builder(&self.conditioner_qk)
                .arg(&q)
                .arg(&k)
                .arg(&v)
                .arg(&qw)
                .arg(&kw)
                .arg(&table)
                .arg(&qo)
                .arg(&ko)
                .arg(&vo)
                .arg(&i32::try_from(q_heads)?)
                .arg(&i32::try_from(kv_heads)?)
                .arg(&i32::try_from(dim)?)
                .arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(q_heads + kv_heads)?, 1),
                    block_dim: (HEAD_NORM_THREADS, 1, 1),
                    shared_mem_bytes: u32::try_from(dim * 2)?,
                })?;
        }
        self.finish_fp16_store(s, &self.norm_module, "conditioner Q/K")
    }

    pub(super) fn rms_norm(&self, s: &Arc<CudaStream>, n: NormRows) -> Result<()> {
        self.launch_rms_norm(s, &self.norm, n)
    }

    /// Weight multiplies in f32 and the store rounds once.
    pub(super) fn rms_norm_f32(&self, s: &Arc<CudaStream>, n: NormRows) -> Result<()> {
        self.launch_rms_norm(s, &self.norm_f32, n)
    }

    fn launch_rms_norm(
        &self,
        s: &Arc<CudaStream>,
        kernel: &crate::backend::gpu::CudaFunction,
        n: NormRows,
    ) -> Result<()> {
        self.prepare_fp16_store(s, &self.norm_module, "norm")?;
        unsafe {
            s.launch_builder(kernel)
                .arg(&n.input)
                .arg(&n.weight)
                .arg(&n.output)
                .arg(&i32::try_from(n.rows)?)
                .arg(&i32::try_from(n.dim)?)
                .arg(&n.eps)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.rows)?, 1, 1),
                    block_dim: (n.threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.finish_fp16_store(s, &self.norm_module, "rms_norm")
    }

    fn wide_kernels(&self) -> Result<&WideKernels> {
        self.wide.as_ref().context("sm75 wide kernels")
    }

    fn rms_wide(&self, s: &Arc<CudaStream>, n: NormRows) -> Result<()> {
        let kernel = self.wide_kernels()?.rms_f32_bf16.clone();
        self.launch_rms_norm(s, &kernel, n)
    }

    pub(super) fn rms_wide_mod(
        &self,
        s: &Arc<CudaStream>,
        n: NormRows,
        m: ModulateRows,
    ) -> Result<()> {
        self.prepare_norm_modulate(&n, &m)?;
        let kernel = self.wide_kernels()?.rms_f32_modulate.clone();
        self.launch_norm_modulate(s, &kernel, &n, &m)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn rms_f32_store(&self, s: &Arc<CudaStream>, n: NormRows) -> Result<()> {
        let kernel = self.wide_kernels()?.rms_f32_f32.clone();
        ensure!(
            n.rows > 0 && n.dim > 0 && n.dim.is_multiple_of(8) && n.threads == HIDDEN_NORM_THREADS,
            "F32 RMSNorm launch extent"
        );
        for p in [n.input, n.weight, n.output] {
            ensure!(p != 0 && p.is_multiple_of(16), "F32 RMSNorm alignment");
        }
        unsafe {
            s.launch_builder(&kernel)
                .arg(&n.input)
                .arg(&n.weight)
                .arg(&n.output)
                .arg(&i32::try_from(n.rows)?)
                .arg(&i32::try_from(n.dim)?)
                .arg(&n.eps)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.rows)?, 1, 1),
                    block_dim: (n.threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub(super) fn gated_add_rms_wide(&self, s: &Arc<CudaStream>, g: &GatedAddRms) -> Result<()> {
        let kernel = self.wide_kernels()?.gated_add_rms_f32.clone();
        self.launch_gated_add_rms(s, &kernel, g)
    }

    fn residual_wide(&self, s: &Arc<CudaStream>, x: u64, y: u64, n: usize) -> Result<()> {
        ensure!(
            n > 0 && n.is_multiple_of(4) && x != 0 && y != 0 && x != y,
            "F32 residual launch extent"
        );
        ensure!(
            x.is_multiple_of(16) && y.is_multiple_of(16),
            "F32 residual alignment"
        );
        let count = i32::try_from(n)?;
        let kernel = self.wide_kernels()?.residual_f32.clone();
        unsafe {
            s.launch_builder(&kernel)
                .arg(&x)
                .arg(&y)
                .arg(&count)
                .launch(flat(n / 4))?;
        }
        Ok(())
    }

    fn swiglu_scaled(
        &self,
        s: &Arc<CudaStream>,
        wide: WideResidual,
        gu: u64,
        y: u64,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        unsafe { crate::backend::gpu::copy::memset_bytes(wide.max_abs, 0, 4, s) }?;
        let cfg = ops::silu_mul_grid(rows, dim, gu, y)?;
        let rows_i = i32::try_from(rows)?;
        let dim_i = i32::try_from(dim)?;
        let maxabs = self.wide_kernels()?.silu_mul_maxabs.clone();
        let alpha_k = self.wide_kernels()?.silu_pow2_alpha.clone();
        unsafe {
            s.launch_builder(&maxabs)
                .arg(&gu)
                .arg(&wide.max_abs)
                .arg(&rows_i)
                .arg(&dim_i)
                .launch(cfg)?;
            s.launch_builder(&alpha_k)
                .arg(&wide.max_abs)
                .arg(&wide.alpha)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.prepare_fp16_store(s, &self.act_module, "act")?;
        let scaled = self.wide_kernels()?.silu_mul_scaled.clone();
        unsafe {
            s.launch_builder(&scaled)
                .arg(&gu)
                .arg(&y)
                .arg(&wide.alpha)
                .arg(&rows_i)
                .arg(&dim_i)
                .launch(cfg)?;
        }
        self.finish_fp16_store(s, &self.act_module, "ffn")
    }

    #[cfg(test)]
    pub(super) fn row_modulate(&self, s: &Arc<CudaStream>, m: ModulateRows) -> Result<()> {
        unsafe {
            s.launch_builder(&self.modulate)
                .arg(&m.data)
                .arg(&m.shift)
                .arg(&m.scale)
                .arg(&m.index)
                .arg(&m.data)
                .arg(&i32::try_from(m.rows)?)
                .arg(&i32::try_from(m.dim)?)
                .arg(&(m.stride as u64))
                .arg(&m.entries)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(m.rows)?,
                        u32::try_from(m.dim.div_ceil(256))?,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
/// `vision_affine_cast_bf16` of `count` F32 values at `source` to BF16 at `target`; `count == 0` (the conditioning
/// rows of a layout with no keyframe anchors, the `t2va` workflow) launches nothing.
pub(super) fn cast_rows(
    s: &Arc<CudaStream>,
    kernel: &crate::backend::gpu::CudaFunction,
    source: u64,
    target: u64,
    count: usize,
    fp16_store: bool,
    module: &Arc<CudaModule>,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    prepare_fp16_store_at(fp16_store, s, module, "vision_ops")?;
    unsafe {
        s.launch_builder(kernel)
            .arg(&source)
            .arg(&target)
            .arg(&(count as u64))
            .arg(&0f32)
            .arg(&1f32)
            .launch(flat(count))?;
    }
    finish_fp16_store_at(fp16_store, s, module, "affine")
}

/// `y [rows, n] = x [rows, k] * w^T + b` in F32 on rows starting at element `x_offset` of `x`.
pub(super) fn projection_product(
    s: &Arc<CudaStream>,
    blas: &Blas,
    [w, b]: &[CudaSlice<f32>; 2],
    (x, x_offset): (&CudaSlice<f32>, usize),
    (y, rows): (&CudaSlice<f32>, usize),
) -> Result<()> {
    let (n, k) = (b.len(), w.len() / b.len());
    blas.linear_f32(
        view(
            w,
            s,
            0,
            [u32::try_from(n)?, u32::try_from(k)?],
            [k as u64, 1],
        )?,
        view(
            x,
            s,
            x_offset,
            [u32::try_from(rows)?, u32::try_from(k)?],
            [k as u64, 1],
        )?,
        &mut TensorMut(view(
            y,
            s,
            0,
            [u32::try_from(rows)?, u32::try_from(n)?],
            [n as u64, 1],
        )?),
    )
}

pub(super) fn projection(
    s: &Arc<CudaStream>,
    blas: &Blas,
    bias: &CudaFunction,
    weights: &[CudaSlice<f32>; 2],
    (x, x_offset): (&CudaSlice<f32>, usize),
    (y, rows): (&CudaSlice<f32>, usize),
) -> Result<()> {
    projection_product(s, blas, weights, (x, x_offset), (y, rows))?;
    projection_bias(s, bias, &weights[1], y, pointer(y, s), rows)
}

pub(super) fn projection_bias(
    s: &Arc<CudaStream>,
    bias: &CudaFunction,
    b: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    dst: u64,
    rows: usize,
) -> Result<()> {
    let n = b.len();
    let out = pointer(y, s);
    unsafe {
        s.launch_builder(bias)
            .arg(&out)
            .arg(&pointer(b, s))
            .arg(&dst)
            .arg(&u32::try_from(rows)?)
            .arg(&u32::try_from(n)?)
            .launch(flat(rows * n))?;
    }
    Ok(())
}

pub(super) fn fuse_cross_block(kernels: &BlockKernels) -> bool {
    #[cfg(test)]
    return !kernels.serial_norm_modulate.get();
    #[cfg(not(test))]
    {
        let _ = kernels;
        true
    }
}

pub(super) fn scale2_tail(
    blocks: &[BlockWeights],
    layer: usize,
    src: &Scale2Sources,
) -> Result<Option<NormTail>> {
    if blocks[layer].dropped {
        return Ok(None);
    }
    if let Some(next) = (layer + 1..blocks.len()).find(|&i| !blocks[i].dropped) {
        let end = next
            .checked_add(1)
            .and_then(|n| n.checked_mul(src.block_rows))
            .context("modulation table extent")?;
        ensure!(end <= src.block_table_len, "modulation table extent");
        let base = src.table + 2 * (next * src.block_rows) as u64;
        Ok(Some(NormTail {
            weight: blocks[next].norm1.tensor.ptr,
            shift: base,
            scale: base + (2 * src.hidden) as u64,
            index: src.row_pairs,
            stride: 6 * src.hidden,
            entries: src.pairs,
            eps: src.norm_eps,
            terminal: None,
            arms_norm1: true,
        }))
    } else {
        ensure!(
            src.norm_table_len == src.timesteps as usize * 2 * src.hidden,
            "output-norm table extent"
        );
        Ok(Some(NormTail {
            weight: src.norm_out_weight,
            shift: src.norm_out_table,
            scale: src.norm_out_table + (2 * src.hidden) as u64,
            index: src.row_timesteps,
            stride: 2 * src.hidden,
            entries: src.timesteps,
            eps: src.final_eps,
            terminal: Some(src.head_rows),
            arms_norm1: false,
        }))
    }
}

pub(super) fn forward_block<const LORA: bool>(
    c: &BlockContext<'_>,
    flash: &mut Flash,
    weights: &BlockWeights,
    conditioning: &Conditioning<'_>,
    x: &mut CudaSlice<bf16>,
    work: &mut BlockWork,
) -> Result<()> {
    block_forward::<LORA>(c, flash, weights, conditioning, x, work)
}

#[cfg(feature = "cuda")]
impl BlockWork {
    pub(super) fn dense_comparison_views(
        &self,
        stream: &Arc<CudaStream>,
        role: usize,
        rows: usize,
        width: usize,
    ) -> Result<[Tensor<bf16, 2>; 2]> {
        let elements = rows.checked_mul(width).context("dense comparison extent")?;
        let values = self.v_raw.len() / self.capacity * self.rows;
        let scratch = match role {
            FF_IN if elements > self.attn_stride.min(values) => Some(self.gated),
            FF_OUT => Some(self.hidden),
            _ => None,
        };
        let available = if let Some(buf) = scratch {
            buf.validate()?;
            ensure!(
                buf.stride == [u64::from(buf.shape[1]), 1],
                "dense comparison needs packed FFN scratch"
            );
            buf.shape.iter().map(|&n| n as usize).product()
        } else {
            self.attn_stride
        };
        let capacity = available.min(values).min(elements);
        let stripe_width = width.min(capacity);
        ensure!(stripe_width > 0, "dense comparison has no scratch elements");
        let stripe_rows = capacity / stripe_width;
        let repeat = rows_view(
            &self.v_raw,
            stream,
            0,
            stripe_rows,
            stripe_width,
            stripe_width,
        )?;
        let reference = if let Some(buf) = scratch {
            ensure!(
                repeat.span_bytes <= buf.span_bytes,
                "dense comparison exceeds FFN scratch"
            );
            unsafe { Tensor::new(buf.ptr, repeat.shape, repeat.stride, repeat.span_bytes)? }
        } else {
            self.attn_rows_view(stream, self.k_raw_offset(), stripe_rows, stripe_width)?
        };
        Ok([reference, repeat])
    }
}
