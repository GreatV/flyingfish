use super::super::qwen::{GlmDsaOutputs, heads, matrix};
use super::*;
use crate::backend::cuda::Device;
use crate::backend::cuda::blas::Blas;
use crate::backend::cuda::contracts::{Tensor, TensorMut, view};
use crate::backend::cuda::copy::{Rect, columns};
use crate::backend::cuda::cubin;
use crate::backend::cuda::dsa::{
    DsaAppendInput, DsaAttentionInput, DsaIndexInput, DsaIndexOutput, DsaPlan, DsaState,
};
use crate::backend::cuda::linear::{Fp8ScaleRef, LinearWeightRef};
use crate::backend::cuda::moe::decode::{NativeMoe, NativeMoeGeometry, NativeMoeWeights};
use crate::backend::cuda::ops::{CommonOpsRef, NormOps};
use crate::backend::gpu::{CudaContext, CudaView, DevicePtr};
use crate::backend::setup::DeviceInfo;
use crate::fp8::{Fp8BlockScale, Fp8ScaleLayout};
use crate::model_spec::ModelSpec;
use crate::op_contract::{DsaMeta, DsaSpec};
use anyhow::{Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream};
use half::bf16;
use std::path::Path;
use std::sync::Arc;

pub(crate) fn run_linear_bf16(
    stream: &Arc<CudaStream>,
    blas: &Blas,
    weight: &CudaSlice<bf16>,
    x: &CudaSlice<bf16>,
    y: &mut CudaSlice<bf16>,
    shape: (usize, usize, usize),
) -> Result<()> {
    let (rows, output_dim, input_dim) = shape;
    let (w_ptr, _w_drop) = weight.device_ptr(stream);
    let (x_ptr, _x_drop) = x.device_ptr(stream);
    let (y_ptr, _y_drop) = y.device_ptr(stream);
    let w_tensor = unsafe {
        Tensor::new(
            w_ptr,
            [output_dim as u32, input_dim as u32],
            [input_dim as u64, 1],
            (output_dim * input_dim * 2) as u64,
        )?
    };
    let x_tensor = unsafe {
        Tensor::new(
            x_ptr,
            [rows as u32, input_dim as u32],
            [input_dim as u64, 1],
            (rows * input_dim * 2) as u64,
        )?
    };
    let mut y_tensor = unsafe {
        TensorMut(Tensor::new(
            y_ptr,
            [rows as u32, output_dim as u32],
            [output_dim as u64, 1],
            (rows * output_dim * 2) as u64,
        )?)
    };
    blas.linear_bf16(w_tensor, x_tensor, &mut y_tensor)
}

pub(crate) fn run_linear_bf16_to_f32(
    stream: &Arc<CudaStream>,
    blas: &Blas,
    weight: &CudaSlice<bf16>,
    x: &CudaSlice<bf16>,
    y: &mut CudaSlice<f32>,
    shape: (usize, usize, usize),
) -> Result<()> {
    let (rows, output_dim, input_dim) = shape;
    let (w_ptr, _w_drop) = weight.device_ptr(stream);
    let (x_ptr, _x_drop) = x.device_ptr(stream);
    let (y_ptr, _y_drop) = y.device_ptr(stream);
    let w_tensor = unsafe {
        Tensor::new(
            w_ptr,
            [output_dim as u32, input_dim as u32],
            [input_dim as u64, 1],
            (output_dim * input_dim * 2) as u64,
        )?
    };
    let x_tensor = unsafe {
        Tensor::new(
            x_ptr,
            [rows as u32, input_dim as u32],
            [input_dim as u64, 1],
            (rows * input_dim * 2) as u64,
        )?
    };
    let mut y_tensor = unsafe {
        TensorMut(Tensor::new(
            y_ptr,
            [rows as u32, output_dim as u32],
            [output_dim as u64, 1],
            (rows * output_dim * 4) as u64,
        )?)
    };
    blas.linear_bf16_to_f32(w_tensor, x_tensor, &mut y_tensor)
}

pub(crate) fn run_rms_norm(
    stream: &CudaStream,
    norm_fn: &CudaFunction,
    x: &impl DevicePtr<bf16>,
    w: &CudaSlice<bf16>,
    y: &mut CudaSlice<bf16>,
    dims: (i32, i32),
    eps: f32,
) -> Result<()> {
    let (rows, dim) = dims;
    let (x_ptr, _x_drop) = x.device_ptr(stream);
    unsafe {
        stream
            .launch_builder(norm_fn)
            .arg(&x_ptr)
            .arg(w)
            .arg(y)
            .arg(&rows)
            .arg(&dim)
            .arg(&eps)
            .launch(crate::backend::cuda::ops::grid(rows as usize, 256))?;
    }
    Ok(())
}

pub(crate) fn run_concat_eh(
    stream: &CudaStream,
    concat_fn: &CudaFunction,
    enorm: &CudaSlice<bf16>,
    hnorm: &CudaSlice<bf16>,
    out: &mut CudaSlice<bf16>,
    dim: i32,
    swap: bool,
) -> Result<()> {
    let mode: i32 = if swap { 1 } else { 0 };
    unsafe {
        stream
            .launch_builder(concat_fn)
            .arg(enorm)
            .arg(hnorm)
            .arg(out)
            .arg(&dim)
            .arg(&mode)
            .launch(crate::backend::cuda::ops::grid(
                (dim as usize * 2).div_ceil(256),
                256,
            ))?;
    }
    Ok(())
}

pub(crate) fn run_add(
    stream: &CudaStream,
    add_fn: &CudaFunction,
    x: &mut CudaSlice<bf16>,
    res: &CudaSlice<bf16>,
    count: i32,
) -> Result<()> {
    unsafe {
        stream
            .launch_builder(add_fn)
            .arg(x)
            .arg(res)
            .arg(&count)
            .launch(crate::backend::cuda::ops::grid(
                (count as usize).div_ceil(256),
                256,
            ))?;
    }
    Ok(())
}

fn dequant_fp8_block_f32_host(codes: &[u8], scales: &[f32], rows: usize, cols: usize) -> Vec<bf16> {
    let scale_cols = cols.div_ceil(128);
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let sr = r / 128;
        let row_offset = r * cols;
        let scale_row_offset = sr * scale_cols;
        for c in 0..cols {
            let sc = c / 128;
            let scale = scales[scale_row_offset + sc];
            let code = codes[row_offset + c];
            let val = crate::fp8::decode_e4m3(code) * scale;
            out.push(bf16::from_f32(val));
        }
    }
    out
}

#[derive(Clone, Copy)]
pub(crate) struct GlmMtpSliceInfo {
    pub(crate) address: usize,
    pub(crate) len: usize,
}

#[derive(Clone)]
pub(crate) struct GlmMtpExpertHost {
    pub(crate) gate_codes: GlmMtpSliceInfo,
    pub(crate) gate_scales: Vec<f32>,
    pub(crate) up_codes: GlmMtpSliceInfo,
    pub(crate) up_scales: Vec<f32>,
    pub(crate) down_codes: GlmMtpSliceInfo,
    pub(crate) down_scales: Vec<f32>,
}

#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct GlmMtpStageTaps {
    pub enorm: Vec<bf16>,
    pub hnorm: Vec<bf16>,
    pub eh_in: Vec<bf16>,
    pub x_init: Vec<bf16>,
    pub x_norm1: Vec<bf16>,
    pub kv_latent: Vec<bf16>,
    pub q_a: Vec<bf16>,
    pub q_out: Vec<bf16>,
    pub attn_out: Vec<bf16>,
    pub o_out: Vec<bf16>,
    pub x_curr: Vec<bf16>,
    pub x_norm2: Vec<bf16>,
    pub router_logits: Vec<f32>,
    pub routing_ids: Vec<i32>,
    pub routing_weights: Vec<f32>,
    pub moe_out: Vec<bf16>,
}

#[derive(Clone, Copy)]
pub(crate) struct GlmMtpShared<'a> {
    pub(crate) blas: &'a Blas,
    pub(crate) embedding: &'a CudaSlice<bf16>,
    pub(crate) head: &'a CudaSlice<bf16>,
}

pub(super) struct GlmMtpLogits {
    top2: crate::backend::cuda::top2::Top2Rows,
    narrow: CudaFunction,
    limit: f32,
    vocab: usize,
}

impl GlmMtpLogits {
    fn new(
        device: &Device,
        vocab: usize,
        arch: &crate::backend::setup::DeviceArchitecture,
    ) -> Result<Self> {
        let (symbol, limit) = if arch.fp16_stored_half() {
            // The midpoint 65520 rounds to FP16 infinity.
            (
                "vision_downcast_f32_to_f16_checked",
                f32::from_bits(0x477f_efff),
            )
        } else {
            // The midpoint 0x7f7f8000 rounds to BF16 infinity.
            (
                "vision_downcast_f32_to_bf16_checked",
                f32::from_bits(0x7f7f7fff),
            )
        };
        Ok(Self {
            top2: crate::backend::cuda::top2::Top2Rows::new(&device.stream, 2, vocab)?,
            narrow: cubin::module(&device.ctx, "vision_ops")?.load_function(symbol)?,
            limit,
            vocab,
        })
    }

    fn draft(&mut self, stream: &Arc<CudaStream>, logits: &CudaSlice<f32>) -> Result<u32> {
        let mut decision = [[0; 2]];
        self.top2.read(stream, logits, f32::MAX, &mut decision)?;
        ensure!(decision[0][0] != u32::MAX, "nonfinite GLM MTP draft logits");
        Ok(decision[0][0])
    }

    #[cfg(test)]
    pub(super) fn diagnostic_rows(
        &self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        enabled: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if !enabled {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut rows = stream.clone_dtoh(&logits.slice(..2 * self.vocab))?;
        let second = rows.split_off(self.vocab);
        Ok((rows, second))
    }

    pub(super) fn verify_and_cache(
        &mut self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        cache: &mut cudarc::driver::CudaViewMut<'_, bf16>,
        start_pos: usize,
        draft: u32,
        eos: &[u32],
    ) -> Result<(crate::mtp::GlmMtpCommitPlan, [u32; 2], [f32; 2])> {
        ensure!(
            cache.len() == self.vocab,
            "GLM MTP cache vocabulary mismatch"
        );
        let mut decisions = [[0; 2]; 2];
        self.top2.read(stream, logits, self.limit, &mut decisions)?;
        for (row, &[id, _]) in decisions.iter().enumerate() {
            ensure!(
                id != u32::MAX,
                "nonfinite GLM MTP verify logits in row {row}"
            );
        }
        let ids = decisions.map(|[id, _]| id & 0x7fff_ffff);
        let [v0, v1] = ids;
        let plan = crate::mtp::glm_mtp_commit_plan(start_pos, draft, v0, v1, eos.contains(&v0));
        let row = plan.accepted;
        ensure!(
            decisions[row][0] == ids[row],
            "GLM MTP cache overflow in selected row {row}"
        );
        let width = cache.len();
        let source = logits.slice(row * width..(row + 1) * width);
        unsafe {
            stream
                .launch_builder(&self.narrow)
                .arg(&source)
                .arg(cache)
                .arg(&(width as u32))
                .launch(crate::backend::cuda::ops::flat(width))?;
        }
        Ok((
            plan,
            ids,
            decisions.map(|[_, margin]| f32::from_bits(margin)),
        ))
    }
}

pub(crate) struct GlmMtpRuntime {
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) rms_norm: CudaFunction,
    pub(crate) concat_eh: CudaFunction,
    pub(crate) add: CudaFunction,

    pub(crate) dsa_plan: DsaPlan,
    pub(crate) native_moe: NativeMoe,

    enorm_w: CudaSlice<bf16>,
    hnorm_w: CudaSlice<bf16>,
    eh_proj_w: CudaSlice<bf16>,
    input_norm_w: CudaSlice<bf16>,

    kv_a_w: CudaSlice<bf16>,
    kv_a_norm_w: CudaSlice<bf16>,
    kv_b_w: CudaSlice<bf16>,

    q_a_w: CudaSlice<bf16>,
    q_a_norm_w: CudaSlice<bf16>,
    q_b_w: CudaSlice<bf16>,

    o_w: CudaSlice<bf16>,
    post_norm_w: CudaSlice<bf16>,

    _router_w: CudaSlice<bf16>,
    _router_b: CudaSlice<f32>,
    _sh_gate_codes: CudaSlice<u8>,
    _sh_gate_scales: CudaSlice<f32>,
    _sh_up_codes: CudaSlice<u8>,
    _sh_up_scales: CudaSlice<f32>,
    _sh_down_codes: CudaSlice<u8>,
    _sh_down_scales: CudaSlice<f32>,

    slots_buf: CudaSlice<u64>,
    valid_buf: CudaSlice<u32>,
    slots_host: Vec<u64>,
    valid_host: Vec<u32>,

    slot_gate_codes: Vec<CudaSlice<u8>>,
    slot_gate_scales: Vec<CudaSlice<f32>>,
    slot_up_codes: Vec<CudaSlice<u8>>,
    slot_up_scales: Vec<CudaSlice<f32>>,
    slot_down_codes: Vec<CudaSlice<u8>>,
    slot_down_scales: Vec<CudaSlice<f32>>,
    staged_slots: [Option<usize>; 8],
    experts: Vec<GlmMtpExpertHost>,
    _checkpoint: crate::checkpoint::MappedCheckpoint,

    head_norm_w: CudaSlice<bf16>,

    pub(crate) _standalone_embed: Option<CudaSlice<bf16>>,
    pub(crate) standalone_head: Option<CudaSlice<bf16>>,

    pub(crate) token_embed_buf: CudaSlice<bf16>,
    pub(crate) enorm_buf: CudaSlice<bf16>,
    pub(crate) target_hidden_buf: CudaSlice<bf16>,
    pub(crate) hnorm_buf: CudaSlice<bf16>,
    pub(crate) eh_buf: CudaSlice<bf16>,
    pub(crate) x_buf: CudaSlice<bf16>,
    pub(crate) x_init_buf: CudaSlice<bf16>,
    pub(crate) x_norm_buf: CudaSlice<bf16>,
    pub(crate) x_norm1_buf: CudaSlice<bf16>,
    pub(crate) x_curr_buf: CudaSlice<bf16>,
    pub(crate) kv_a_buf: CudaSlice<bf16>,
    pub(crate) kv_latent_buf: CudaSlice<bf16>,
    pub(crate) q_a_buf: CudaSlice<bf16>,
    pub(crate) q_a_norm_buf: CudaSlice<bf16>,
    pub(crate) q_b_buf: CudaSlice<bf16>,
    pub(crate) attn_out_buf: CudaSlice<bf16>,
    pub(crate) o_buf: CudaSlice<bf16>,
    pub(crate) moe_out_buf: CudaSlice<bf16>,
    pub(crate) head_norm_buf: CudaSlice<bf16>,
    pub(crate) logits_buf: CudaSlice<f32>,
    pub(super) decisions: GlmMtpLogits,
    index_norm: Arc<NormOps>,
    index_wq: CudaSlice<bf16>,
    index_wk: CudaSlice<bf16>,
    index_gate: CudaSlice<bf16>,
    index_weights: CudaSlice<bf16>,
    index_norm_w: CudaSlice<bf16>,
    index_norm_b: CudaSlice<bf16>,
    index_ape: CudaSlice<bf16>,
    index_q: CudaSlice<bf16>,
    index_k: CudaSlice<bf16>,
    index_g: CudaSlice<bf16>,
    index_head_weights: CudaSlice<bf16>,
    index_outputs: GlmDsaOutputs,

    pub(crate) last_route: Option<(Vec<i32>, Vec<f32>)>,
    pub(crate) last_staged_experts: usize,
    pub(crate) rms_eps: f32,
    kv_rows: GlmMtpKvRows,

    pub(crate) _standalone_dsa: Option<DsaState>,
}

/// Row buffers of the prefill bootstrap, `rows` rows each: the token ids, the gathered tokens, the
/// two normed halves, their concatenation, the normed input projection, its latent projection and
/// its norm, the two index projections and the appended index row; with the rows' DSA plan.
struct GlmMtpKvRows {
    rows: usize,
    ids: CudaSlice<u32>,
    tokens: CudaSlice<bf16>,
    enorm: CudaSlice<bf16>,
    hnorm: CudaSlice<bf16>,
    eh: CudaSlice<bf16>,
    x: CudaSlice<bf16>,
    x_norm: CudaSlice<bf16>,
    kv_a: CudaSlice<bf16>,
    latent: CudaSlice<bf16>,
    index_k: CudaSlice<bf16>,
    index_g: CudaSlice<bf16>,
    packed: CudaSlice<bf16>,
    embed: CudaFunction,
    plan: DsaPlan,
}

impl GlmMtpKvRows {
    const HIDDEN: usize = 4096;
    const LATENT: usize = 512;
    const INDEX: usize = 128;
    const PACKED: usize = 257;

    fn new(
        ctx: &Arc<CudaContext>,
        info: &DeviceInfo,
        capacity: u32,
        rows: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        ensure!(
            rows > 0 && rows * Self::HIDDEN <= i32::MAX as usize,
            "GLM MTP prefill rows {rows}: the embedding gather indexes rows times the hidden width as i32"
        );
        let row_count = u32::try_from(rows).context("GLM MTP prefill rows")?;
        let buffers = Self {
            rows,
            ids: stream.alloc_zeros(rows)?,
            tokens: stream.alloc_zeros(rows * Self::HIDDEN)?,
            enorm: stream.alloc_zeros(rows * Self::HIDDEN)?,
            hnorm: stream.alloc_zeros(rows * Self::HIDDEN)?,
            eh: stream.alloc_zeros(rows * 2 * Self::HIDDEN)?,
            x: stream.alloc_zeros(rows * Self::HIDDEN)?,
            x_norm: stream.alloc_zeros(rows * Self::HIDDEN)?,
            kv_a: stream.alloc_zeros(rows * Self::LATENT)?,
            latent: stream.alloc_zeros(rows * Self::LATENT)?,
            index_k: stream.alloc_zeros(rows * Self::INDEX)?,
            index_g: stream.alloc_zeros(rows * Self::INDEX)?,
            packed: stream.alloc_zeros(rows * Self::PACKED)?,
            embed: cubin::module(ctx, "embed")?.load_function("embed")?,
            plan: DsaPlan::new(ctx, info, DsaSpec::glm53(), capacity, row_count)?,
        };
        debug_assert_eq!(buffers.bytes(), rows * crate::mtp::GLM_PREFILL_ROW_BYTES);
        Ok(buffers)
    }

    fn bytes(&self) -> usize {
        size_of::<u32>() * self.ids.len()
            + 2 * (self.tokens.len()
                + self.enorm.len()
                + self.hnorm.len()
                + self.eh.len()
                + self.x.len()
                + self.x_norm.len()
                + self.kv_a.len()
                + self.latent.len()
                + self.index_k.len()
                + self.index_g.len()
                + self.packed.len())
    }
}

impl GlmMtpRuntime {
    pub(crate) fn load(
        model_dir: &Path,
        device: &Device,
        _blas: &Blas,
        standalone_weights: bool,
        capacity: usize,
        spec: &ModelSpec,
        prefill_rows: usize,
    ) -> Result<Self> {
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "GLM MTP requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        ensure!(
            prefill_rows > 0 && prefill_rows <= capacity,
            "GLM MTP prefill rows {prefill_rows} outside capacity {capacity}"
        );
        let capacity = u32::try_from(capacity).context("GLM MTP capacity")?;
        unsafe {
            device.ctx.disable_event_tracking();
        }
        let stream = &device.stream;

        let norm_mod = cubin::module(&device.ctx, "norm")?;
        let rms_norm = norm_mod.load_function("rms_norm")?;

        let mtp_mod = cubin::module(&device.ctx, "glm_mtp")?;
        let concat_eh = mtp_mod.load_function("glm_mtp_concat_eh")?;
        let add = mtp_mod.load_function("glm_mtp_add")?;

        let checkpoint = crate::checkpoint::MappedCheckpoint::open_component(model_dir, "model")?;
        let views = checkpoint.views()?;
        let tensor = |name: &str| -> Result<safetensors::tensor::TensorView<'_>> {
            let shard = checkpoint
                .index
                .weight_map
                .get(name)
                .with_context(|| format!("GLM MTP tensor missing from index: {name}"))?;
            Ok(views
                .get(shard)
                .context("indexed shard missing")?
                .tensor(name)?)
        };
        let get_st_bf16 = |name: &str| -> Result<Vec<bf16>> {
            let t = tensor(name)?;
            ensure!(
                t.dtype() == safetensors::Dtype::BF16,
                "{name}: expected BF16"
            );
            Ok(t.data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_bits(u16::from_le_bytes(*b)))
                .collect())
        };
        let get_st_f32 = |name: &str| -> Result<Vec<f32>> {
            let t = tensor(name)?;
            ensure!(t.dtype() == safetensors::Dtype::F32, "{name}: expected F32");
            Ok(t.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        };
        let get_st_slice_info = |name: &str| -> Result<GlmMtpSliceInfo> {
            let t = tensor(name)?;
            Ok(GlmMtpSliceInfo {
                address: t.data().as_ptr() as usize,
                len: t.data().len(),
            })
        };
        let slice_u8_init = |info: GlmMtpSliceInfo| -> &[u8] {
            // The immutable mapped range is owned by checkpoint.
            unsafe { std::slice::from_raw_parts(info.address as *const u8, info.len) }
        };

        let (routed_scaling_factor, swiglu_limit, rms_eps) = spec.glm_mtp_constants()?;

        let dsa_spec = DsaSpec::glm53();
        let dsa_plan = DsaPlan::new(&device.ctx, &device.info, dsa_spec, capacity, 1)?;
        let _standalone_dsa = if standalone_weights {
            Some(DsaState::new(dsa_spec, capacity, stream)?)
        } else {
            None
        };
        let kv_rows = GlmMtpKvRows::new(&device.ctx, &device.info, capacity, prefill_rows, stream)?;

        let enorm_w =
            stream.clone_htod(&get_st_bf16("model.language_model.layers.45.enorm.weight")?)?;
        let hnorm_w =
            stream.clone_htod(&get_st_bf16("model.language_model.layers.45.hnorm.weight")?)?;
        let eh_proj_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.eh_proj.weight",
        )?)?;
        let input_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.input_layernorm.weight",
        )?)?;

        let q_a_w = stream.clone_htod(&dequant_fp8_block_f32_host(
            slice_u8_init(get_st_slice_info(
                "model.language_model.layers.45.self_attn.q_a_proj.weight",
            )?),
            &get_st_f32("model.language_model.layers.45.self_attn.q_a_proj.weight_scale_inv")?,
            1536,
            4096,
        ))?;
        let q_a_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.self_attn.q_a_layernorm.weight",
        )?)?;
        let q_b_w = stream.clone_htod(&dequant_fp8_block_f32_host(
            slice_u8_init(get_st_slice_info(
                "model.language_model.layers.45.self_attn.q_b_proj.weight",
            )?),
            &get_st_f32("model.language_model.layers.45.self_attn.q_b_proj.weight_scale_inv")?,
            16384,
            1536,
        ))?;

        let kv_a_w = stream.clone_htod(&dequant_fp8_block_f32_host(
            slice_u8_init(get_st_slice_info(
                "model.language_model.layers.45.self_attn.kv_a_proj_with_mqa.weight",
            )?),
            &get_st_f32(
                "model.language_model.layers.45.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
            )?,
            512,
            4096,
        ))?;
        let kv_a_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.self_attn.kv_a_layernorm.weight",
        )?)?;
        let kv_b_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.self_attn.kv_b_proj.weight",
        )?)?;

        let o_w = stream.clone_htod(&dequant_fp8_block_f32_host(
            slice_u8_init(get_st_slice_info(
                "model.language_model.layers.45.self_attn.o_proj.weight",
            )?),
            &get_st_f32("model.language_model.layers.45.self_attn.o_proj.weight_scale_inv")?,
            4096,
            16384,
        ))?;
        let post_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.post_attention_layernorm.weight",
        )?)?;

        let router_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.mlp.gate.weight",
        )?)?;
        let router_b = stream.clone_htod(&get_st_f32(
            "model.language_model.layers.45.mlp.gate.e_score_correction_bias",
        )?)?;

        let sh_gate_codes = stream.clone_htod(slice_u8_init(get_st_slice_info(
            "model.language_model.layers.45.mlp.shared_experts.gate_proj.weight",
        )?))?;
        let sh_gate_scales = stream.clone_htod(&get_st_f32(
            "model.language_model.layers.45.mlp.shared_experts.gate_proj.weight_scale_inv",
        )?)?;
        let sh_up_codes = stream.clone_htod(slice_u8_init(get_st_slice_info(
            "model.language_model.layers.45.mlp.shared_experts.up_proj.weight",
        )?))?;
        let sh_up_scales = stream.clone_htod(&get_st_f32(
            "model.language_model.layers.45.mlp.shared_experts.up_proj.weight_scale_inv",
        )?)?;
        let sh_down_codes = stream.clone_htod(slice_u8_init(get_st_slice_info(
            "model.language_model.layers.45.mlp.shared_experts.down_proj.weight",
        )?))?;
        let sh_down_scales = stream.clone_htod(&get_st_f32(
            "model.language_model.layers.45.mlp.shared_experts.down_proj.weight_scale_inv",
        )?)?;

        let mut experts = Vec::with_capacity(288);
        for i in 0..288 {
            let gate_codes = get_st_slice_info(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.gate_proj.weight"
            ))?;
            let gate_scales = get_st_f32(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.gate_proj.weight_scale_inv"
            ))?;
            let up_codes = get_st_slice_info(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.up_proj.weight"
            ))?;
            let up_scales = get_st_f32(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.up_proj.weight_scale_inv"
            ))?;
            let down_codes = get_st_slice_info(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.down_proj.weight"
            ))?;
            let down_scales = get_st_f32(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.down_proj.weight_scale_inv"
            ))?;
            experts.push(GlmMtpExpertHost {
                gate_codes,
                gate_scales,
                up_codes,
                up_scales,
                down_codes,
                down_scales,
            });
        }

        let mut slot_gate_codes = Vec::with_capacity(8);
        let mut slot_gate_scales = Vec::with_capacity(8);
        let mut slot_up_codes = Vec::with_capacity(8);
        let mut slot_up_scales = Vec::with_capacity(8);
        let mut slot_down_codes = Vec::with_capacity(8);
        let mut slot_down_scales = Vec::with_capacity(8);
        for _ in 0..8 {
            slot_gate_codes.push(stream.alloc_zeros::<u8>(2048 * 4096)?);
            slot_gate_scales.push(stream.alloc_zeros::<f32>(16 * 32)?);
            slot_up_codes.push(stream.alloc_zeros::<u8>(2048 * 4096)?);
            slot_up_scales.push(stream.alloc_zeros::<f32>(16 * 32)?);
            slot_down_codes.push(stream.alloc_zeros::<u8>(4096 * 2048)?);
            slot_down_scales.push(stream.alloc_zeros::<f32>(32 * 16)?);
        }

        let mut slots_host = vec![0u64; 288 * 6];
        let mut valid_host = vec![0u32; 288];

        for k in 0..8 {
            let exp = &experts[k];
            stream.memcpy_htod(slice_u8_init(exp.gate_codes), &mut slot_gate_codes[k])?;
            stream.memcpy_htod(&exp.gate_scales, &mut slot_gate_scales[k])?;
            stream.memcpy_htod(slice_u8_init(exp.up_codes), &mut slot_up_codes[k])?;
            stream.memcpy_htod(&exp.up_scales, &mut slot_up_scales[k])?;
            stream.memcpy_htod(slice_u8_init(exp.down_codes), &mut slot_down_codes[k])?;
            stream.memcpy_htod(&exp.down_scales, &mut slot_down_scales[k])?;

            let (gc_ptr, _) = slot_gate_codes[k].device_ptr(stream);
            let (gs_ptr, _) = slot_gate_scales[k].device_ptr(stream);
            let (uc_ptr, _) = slot_up_codes[k].device_ptr(stream);
            let (us_ptr, _) = slot_up_scales[k].device_ptr(stream);
            let (dc_ptr, _) = slot_down_codes[k].device_ptr(stream);
            let (ds_ptr, _) = slot_down_scales[k].device_ptr(stream);

            slots_host[k * 6] = gc_ptr;
            slots_host[k * 6 + 1] = gs_ptr;
            slots_host[k * 6 + 2] = uc_ptr;
            slots_host[k * 6 + 3] = us_ptr;
            slots_host[k * 6 + 4] = dc_ptr;
            slots_host[k * 6 + 5] = ds_ptr;
            valid_host[k] = 1;
        }

        let slots_buf = stream.clone_htod(&slots_host)?;
        let valid_buf = stream.clone_htod(&valid_host)?;

        let router_tensor = unsafe {
            Tensor::new(
                router_w.device_ptr(stream).0,
                [288, 4096],
                [4096, 1],
                288 * 4096 * 2,
            )?
        };
        let bias_tensor =
            unsafe { Tensor::new(router_b.device_ptr(stream).0, [1, 288], [288, 1], 288 * 4)? };
        let slots_tensor = unsafe {
            Tensor::new(
                slots_buf.device_ptr(stream).0,
                [288, 6],
                [6, 1],
                288 * 6 * 8,
            )?
        };
        let valid_tensor =
            unsafe { Tensor::new(valid_buf.device_ptr(stream).0, [288], [1], 288 * 4)? };

        let shared_gate = LinearWeightRef::Fp8 {
            codes: unsafe {
                Tensor::new(
                    sh_gate_codes.device_ptr(stream).0,
                    [2048, 4096],
                    [4096, 1],
                    2048 * 4096,
                )?
            },
            scale: Fp8ScaleRef::F32(unsafe {
                Tensor::new(
                    sh_gate_scales.device_ptr(stream).0,
                    [16, 32],
                    [32, 1],
                    16 * 32 * 4,
                )?
            }),
            layout: Fp8ScaleLayout::Block(
                Fp8BlockScale::new([128, 128], safetensors::Dtype::F32).unwrap(),
            ),
        };
        let shared_up = LinearWeightRef::Fp8 {
            codes: unsafe {
                Tensor::new(
                    sh_up_codes.device_ptr(stream).0,
                    [2048, 4096],
                    [4096, 1],
                    2048 * 4096,
                )?
            },
            scale: Fp8ScaleRef::F32(unsafe {
                Tensor::new(
                    sh_up_scales.device_ptr(stream).0,
                    [16, 32],
                    [32, 1],
                    16 * 32 * 4,
                )?
            }),
            layout: Fp8ScaleLayout::Block(
                Fp8BlockScale::new([128, 128], safetensors::Dtype::F32).unwrap(),
            ),
        };
        let shared_down = LinearWeightRef::Fp8 {
            codes: unsafe {
                Tensor::new(
                    sh_down_codes.device_ptr(stream).0,
                    [4096, 2048],
                    [2048, 1],
                    4096 * 2048,
                )?
            },
            scale: Fp8ScaleRef::F32(unsafe {
                Tensor::new(
                    sh_down_scales.device_ptr(stream).0,
                    [32, 16],
                    [16, 1],
                    32 * 16 * 4,
                )?
            }),
            layout: Fp8ScaleLayout::Block(
                Fp8BlockScale::new([128, 128], safetensors::Dtype::F32).unwrap(),
            ),
        };

        let geometry = NativeMoeGeometry {
            hidden: 4096,
            intermediate: 2048,
            experts: 288,
            top_k: 8,
            scaling: routed_scaling_factor,
            limit: swiglu_limit,
        };
        let weights = NativeMoeWeights {
            router: router_tensor,
            bias: bias_tensor,
            slots: slots_tensor,
            valid: valid_tensor,
            shared: [shared_gate, shared_up, shared_down],
        };
        let native_moe = NativeMoe::new(&device.ctx, stream, geometry, weights, 1)?;

        let head_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.shared_head.norm.weight",
        )?)?;

        let _standalone_embed = if standalone_weights {
            match get_st_bf16("model.language_model.embed_tokens.weight") {
                Ok(v) => Some(stream.clone_htod(&v)?),
                Err(_) => None,
            }
        } else {
            None
        };
        let standalone_head = if standalone_weights {
            match get_st_bf16("lm_head.weight") {
                Ok(v) => Some(stream.clone_htod(&v)?),
                Err(_) => None,
            }
        } else {
            None
        };

        let load_index = |suffix: &str| -> Result<CudaSlice<bf16>> {
            Ok(stream.clone_htod(&get_st_bf16(&format!(
                "model.language_model.layers.45.self_attn.indexer.{suffix}"
            ))?)?)
        };
        let index_wq = load_index("wq_b.weight")?;
        let index_wk = load_index("wk.weight")?;
        let index_gate = load_index("index_kpool_compress_gate")?;
        let index_weights = load_index("weights_proj.weight")?;
        let index_norm_w = load_index("k_norm.weight")?;
        let index_norm_b = load_index("k_norm.bias")?;
        let index_ape = load_index("index_kpool_compress_ape")?;
        drop(views);
        Ok(Self {
            stream: stream.clone(),
            rms_norm,
            concat_eh,
            add,
            dsa_plan,
            native_moe,
            enorm_w,
            hnorm_w,
            eh_proj_w,
            input_norm_w,
            kv_a_w,
            kv_a_norm_w,
            kv_b_w,
            q_a_w,
            q_a_norm_w,
            q_b_w,
            o_w,
            post_norm_w,
            _router_w: router_w,
            _router_b: router_b,
            _sh_gate_codes: sh_gate_codes,
            _sh_gate_scales: sh_gate_scales,
            _sh_up_codes: sh_up_codes,
            _sh_up_scales: sh_up_scales,
            _sh_down_codes: sh_down_codes,
            _sh_down_scales: sh_down_scales,
            slots_buf,
            valid_buf,
            slots_host,
            valid_host,
            slot_gate_codes,
            slot_gate_scales,
            slot_up_codes,
            slot_up_scales,
            slot_down_codes,
            slot_down_scales,
            staged_slots: [
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                Some(6),
                Some(7),
            ],
            experts,
            _checkpoint: checkpoint,
            head_norm_w,
            _standalone_embed,
            standalone_head,
            token_embed_buf: stream.alloc_zeros::<bf16>(4096)?,
            enorm_buf: stream.alloc_zeros::<bf16>(4096)?,
            target_hidden_buf: stream.alloc_zeros::<bf16>(4096)?,
            hnorm_buf: stream.alloc_zeros::<bf16>(4096)?,
            eh_buf: stream.alloc_zeros::<bf16>(8192)?,
            x_buf: stream.alloc_zeros::<bf16>(4096)?,
            x_init_buf: stream.alloc_zeros::<bf16>(4096)?,
            x_norm_buf: stream.alloc_zeros::<bf16>(4096)?,
            x_norm1_buf: stream.alloc_zeros::<bf16>(4096)?,
            x_curr_buf: stream.alloc_zeros::<bf16>(4096)?,
            kv_a_buf: stream.alloc_zeros::<bf16>(512)?,
            kv_latent_buf: stream.alloc_zeros::<bf16>(512)?,
            q_a_buf: stream.alloc_zeros::<bf16>(1536)?,
            q_a_norm_buf: stream.alloc_zeros::<bf16>(1536)?,
            q_b_buf: stream.alloc_zeros::<bf16>(16384)?,
            attn_out_buf: stream.alloc_zeros::<bf16>(16384)?,
            o_buf: stream.alloc_zeros::<bf16>(4096)?,
            moe_out_buf: stream.alloc_zeros::<bf16>(4096)?,
            head_norm_buf: stream.alloc_zeros::<bf16>(4096)?,
            logits_buf: stream.alloc_zeros::<f32>(154880)?,
            decisions: GlmMtpLogits::new(device, 154880, &device.info.arch)?,
            index_norm: CommonOpsRef::new(&device.ctx)?.norm,
            index_wq,
            index_wk,
            index_gate,
            index_weights,
            index_norm_w,
            index_norm_b,
            index_ape,
            index_q: stream.alloc_zeros(32 * 128)?,
            index_k: stream.alloc_zeros(128)?,
            index_g: stream.alloc_zeros(128)?,
            index_head_weights: stream.alloc_zeros(32)?,
            index_outputs: GlmDsaOutputs::new(1, stream)?,
            last_route: None,
            last_staged_experts: 0,
            rms_eps,
            kv_rows,
            _standalone_dsa,
        })
    }

    pub(crate) fn attachment_bytes(
        device: &Device,
        spec: &crate::model_spec::ModelSpec,
        capacity: usize,
        verify_rows: usize,
    ) -> Result<usize> {
        let (_, slots) =
            crate::backend::cuda::top2::Top2Rows::layout(&device.stream, 2, spec.vocab as usize)?;
        crate::mtp::glm_attachment_bytes(spec, capacity, verify_rows)?
            .checked_add(slots * size_of::<[u32; 2]>())
            .context("GLM MTP decision reservation overflow")
    }

    pub(crate) fn allocation_bytes(&self) -> usize {
        let bf16_elems = self.enorm_w.len()
            + self.hnorm_w.len()
            + self.eh_proj_w.len()
            + self.input_norm_w.len()
            + self.kv_a_w.len()
            + self.kv_a_norm_w.len()
            + self.kv_b_w.len()
            + self.q_a_w.len()
            + self.q_a_norm_w.len()
            + self.q_b_w.len()
            + self.o_w.len()
            + self.post_norm_w.len()
            + self._router_w.len()
            + self.head_norm_w.len()
            + self._standalone_embed.as_ref().map_or(0, CudaSlice::len)
            + self.standalone_head.as_ref().map_or(0, CudaSlice::len)
            + self.token_embed_buf.len()
            + self.enorm_buf.len()
            + self.target_hidden_buf.len()
            + self.hnorm_buf.len()
            + self.eh_buf.len()
            + self.x_buf.len()
            + self.x_init_buf.len()
            + self.x_norm_buf.len()
            + self.x_norm1_buf.len()
            + self.x_curr_buf.len()
            + self.kv_a_buf.len()
            + self.kv_latent_buf.len()
            + self.q_a_buf.len()
            + self.q_a_norm_buf.len()
            + self.q_b_buf.len()
            + self.attn_out_buf.len()
            + self.o_buf.len()
            + self.moe_out_buf.len()
            + self.head_norm_buf.len()
            + self.index_wq.len()
            + self.index_wk.len()
            + self.index_gate.len()
            + self.index_weights.len()
            + self.index_norm_w.len()
            + self.index_norm_b.len()
            + self.index_ape.len()
            + self.index_q.len()
            + self.index_k.len()
            + self.index_g.len()
            + self.index_head_weights.len()
            + self.index_outputs.packed.len();
        let u8_elems = self._sh_gate_codes.len()
            + self._sh_up_codes.len()
            + self._sh_down_codes.len()
            + self
                .slot_gate_codes
                .iter()
                .map(CudaSlice::len)
                .sum::<usize>()
            + self.slot_up_codes.iter().map(CudaSlice::len).sum::<usize>()
            + self
                .slot_down_codes
                .iter()
                .map(CudaSlice::len)
                .sum::<usize>();
        let f32_elems = self._router_b.len()
            + self._sh_gate_scales.len()
            + self._sh_up_scales.len()
            + self._sh_down_scales.len()
            + self
                .slot_gate_scales
                .iter()
                .map(CudaSlice::len)
                .sum::<usize>()
            + self
                .slot_up_scales
                .iter()
                .map(CudaSlice::len)
                .sum::<usize>()
            + self
                .slot_down_scales
                .iter()
                .map(CudaSlice::len)
                .sum::<usize>()
            + self.logits_buf.len();
        self.native_moe.allocation_bytes()
            + self.decisions.top2.slots() * size_of::<[u32; 2]>()
            + bf16_elems * std::mem::size_of::<bf16>()
            + u8_elems
            + f32_elems * std::mem::size_of::<f32>()
            + self.slots_buf.len() * std::mem::size_of::<u64>()
            + self.valid_buf.len() * std::mem::size_of::<u32>()
            + (self.index_outputs.indices.len()
                + self.index_outputs.selected.len()
                + self.index_outputs.scores.len()
                + self.index_outputs.margins.len())
                * 4
            + self._standalone_dsa.as_ref().map_or(0, DsaState::bytes)
            + self.kv_rows.bytes()
    }

    fn stage_routed_experts(&mut self, ids: &[i32]) -> Result<usize> {
        let stream = self.stream.clone();
        let slice_u8 = |info: GlmMtpSliceInfo| -> &[u8] {
            // The immutable mapped range is owned by self._checkpoint.
            unsafe { std::slice::from_raw_parts(info.address as *const u8, info.len) }
        };
        let target_experts: Vec<usize> = ids.iter().take(8).map(|&id| id as usize).collect();

        let mut needed_experts = Vec::new();
        for &exp_id in &target_experts {
            if !self.staged_slots.contains(&Some(exp_id)) {
                needed_experts.push(exp_id);
            }
        }

        let mut updated = false;
        if !needed_experts.is_empty() {
            let mut victim_slots = Vec::new();
            for (k, slot) in self.staged_slots.iter().enumerate() {
                if let Some(old_id) = *slot {
                    if !target_experts.contains(&old_id) {
                        victim_slots.push(k);
                    }
                } else {
                    victim_slots.push(k);
                }
            }

            for (&exp_id, &k) in needed_experts.iter().zip(&victim_slots) {
                let exp = &self.experts[exp_id];
                stream.memcpy_htod(slice_u8(exp.gate_codes), &mut self.slot_gate_codes[k])?;
                stream.memcpy_htod(&exp.gate_scales, &mut self.slot_gate_scales[k])?;
                stream.memcpy_htod(slice_u8(exp.up_codes), &mut self.slot_up_codes[k])?;
                stream.memcpy_htod(&exp.up_scales, &mut self.slot_up_scales[k])?;
                stream.memcpy_htod(slice_u8(exp.down_codes), &mut self.slot_down_codes[k])?;
                stream.memcpy_htod(&exp.down_scales, &mut self.slot_down_scales[k])?;

                let (gc_ptr, _) = self.slot_gate_codes[k].device_ptr(&stream);
                let (gs_ptr, _) = self.slot_gate_scales[k].device_ptr(&stream);
                let (uc_ptr, _) = self.slot_up_codes[k].device_ptr(&stream);
                let (us_ptr, _) = self.slot_up_scales[k].device_ptr(&stream);
                let (dc_ptr, _) = self.slot_down_codes[k].device_ptr(&stream);
                let (ds_ptr, _) = self.slot_down_scales[k].device_ptr(&stream);

                self.slots_host[exp_id * 6] = gc_ptr;
                self.slots_host[exp_id * 6 + 1] = gs_ptr;
                self.slots_host[exp_id * 6 + 2] = uc_ptr;
                self.slots_host[exp_id * 6 + 3] = us_ptr;
                self.slots_host[exp_id * 6 + 4] = dc_ptr;
                self.slots_host[exp_id * 6 + 5] = ds_ptr;

                self.staged_slots[k] = Some(exp_id);
                updated = true;
            }
        }

        let mut valid_changed = false;
        for (i, val) in self.valid_host.iter_mut().enumerate() {
            let expected = if target_experts.contains(&i) { 1 } else { 0 };
            if *val != expected {
                *val = expected;
                valid_changed = true;
            }
        }

        if updated {
            stream.memcpy_htod(&self.slots_host, &mut self.slots_buf)?;
        }
        if updated || valid_changed {
            stream.memcpy_htod(&self.valid_host, &mut self.valid_buf)?;
        }
        Ok(needed_experts.len())
    }

    fn index_input(&self) -> Result<DsaIndexInput> {
        Ok(DsaIndexInput {
            q: heads(&self.index_q, &self.stream, 0, 1, 32, 128)?,
            weights: matrix(&self.index_head_weights, &self.stream, 0, 1, 32)?,
            ape: matrix(&self.index_ape, &self.stream, 0, 4, 128)?,
        })
    }

    fn write_kv_entry(
        &mut self,
        dsa_state: &mut DsaState,
        pos: usize,
        swap_eh: bool,
        blas: &Blas,
    ) -> Result<()> {
        let stream = self.stream.clone();
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.token_embed_buf,
            &self.enorm_w,
            &mut self.enorm_buf,
            (1, 4096),
            self.rms_eps,
        )?;
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.target_hidden_buf,
            &self.hnorm_w,
            &mut self.hnorm_buf,
            (1, 4096),
            self.rms_eps,
        )?;
        run_concat_eh(
            &stream,
            &self.concat_eh,
            &self.enorm_buf,
            &self.hnorm_buf,
            &mut self.eh_buf,
            4096,
            swap_eh,
        )?;
        run_linear_bf16(
            &stream,
            blas,
            &self.eh_proj_w,
            &self.eh_buf,
            &mut self.x_buf,
            (1, 4096, 8192),
        )?;
        // Two copies below hold stage taps for the tests (read_stage_taps).
        #[cfg(test)]
        stream.memcpy_dtod(&self.x_buf, &mut self.x_init_buf)?;
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.x_buf,
            &self.input_norm_w,
            &mut self.x_norm_buf,
            (1, 4096),
            self.rms_eps,
        )?;
        #[cfg(test)]
        stream.memcpy_dtod(&self.x_norm_buf, &mut self.x_norm1_buf)?;
        run_linear_bf16(
            &stream,
            blas,
            &self.kv_a_w,
            &self.x_norm_buf,
            &mut self.kv_a_buf,
            (1, 512, 4096),
        )?;
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.kv_a_buf,
            &self.kv_a_norm_w,
            &mut self.kv_latent_buf,
            (1, 512),
            self.rms_eps,
        )?;

        let cap = dsa_state.token_ids.len();
        dsa_state.set_meta(
            &stream,
            DsaMeta {
                prefix: pos as i32,
                valid_rows: 1,
                key_count: (pos + 1) as i32,
                capacity: cap as i32,
                first_key: 0,
                reserved: [0, 0, 0],
            },
        )?;
        run_linear_bf16(
            &stream,
            blas,
            &self.index_wk,
            &self.x_norm_buf,
            &mut self.index_k,
            (1, 128, 4096),
        )?;
        run_linear_bf16(
            &stream,
            blas,
            &self.index_gate,
            &self.x_norm_buf,
            &mut self.index_g,
            (1, 128, 4096),
        )?;
        self.index_norm.layer_norm(
            &stream,
            heads(&self.index_k, &stream, 0, 1, 1, 128)?,
            view(&self.index_norm_w, &stream, 0, [128], [1])?,
            view(&self.index_norm_b, &stream, 0, [128], [1])?,
            &mut TensorMut(heads(&self.index_k, &stream, 0, 1, 1, 128)?),
            1e-6,
        )?;
        stream.memcpy_dtod(
            &self.index_k,
            &mut self.index_outputs.packed.slice_mut(..128),
        )?;
        stream.memcpy_dtod(
            &self.index_g,
            &mut self.index_outputs.packed.slice_mut(128..256),
        )?;
        self.dsa_plan.append(
            dsa_state,
            &DsaAppendInput {
                latent: matrix(&self.kv_latent_buf, &stream, 0, 1, 512)?,
                packed: matrix(&self.index_outputs.packed, &stream, 0, 1, 257)?,
            },
            &stream,
        )?;
        self.dsa_plan
            .pool(dsa_state, &self.index_input()?, &stream)?;
        Ok(())
    }

    fn forward_layer45_core(
        &mut self,
        dsa_state: &mut DsaState,
        pos: usize,
        swap_eh: bool,
        _router_bias_control: bool,
        blas: &Blas,
        head_w: Option<&CudaSlice<bf16>>,
    ) -> Result<()> {
        let stream = self.stream.clone();
        self.write_kv_entry(dsa_state, pos, swap_eh, blas)?;

        run_linear_bf16(
            &stream,
            blas,
            &self.q_a_w,
            &self.x_norm_buf,
            &mut self.q_a_buf,
            (1, 1536, 4096),
        )?;
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.q_a_buf,
            &self.q_a_norm_w,
            &mut self.q_a_norm_buf,
            (1, 1536),
            self.rms_eps,
        )?;
        run_linear_bf16(
            &stream,
            blas,
            &self.q_b_w,
            &self.q_a_norm_buf,
            &mut self.q_b_buf,
            (1, 16384, 1536),
        )?;

        if let Some(indices) = crate::mtp::glm_mtp_dense_indices(pos) {
            stream.memcpy_htod(&indices, &mut self.index_outputs.indices)?;
        } else {
            run_linear_bf16(
                &stream,
                blas,
                &self.index_wq,
                &self.q_a_norm_buf,
                &mut self.index_q,
                (1, 4096, 1536),
            )?;
            run_linear_bf16(
                &stream,
                blas,
                &self.index_weights,
                &self.x_norm_buf,
                &mut self.index_head_weights,
                (1, 32, 4096),
            )?;
            self.dsa_plan.index(
                dsa_state,
                &self.index_input()?,
                &DsaIndexOutput {
                    selected: TensorMut(view(
                        &self.index_outputs.selected,
                        &stream,
                        0,
                        [1, 512],
                        [512, 1],
                    )?),
                    scores: TensorMut(view(
                        &self.index_outputs.scores,
                        &stream,
                        0,
                        [1, 512],
                        [512, 1],
                    )?),
                    margins: TensorMut(view(&self.index_outputs.margins, &stream, 0, [1], [1])?),
                    indices: TensorMut(view(
                        &self.index_outputs.indices,
                        &stream,
                        0,
                        [1, 2051],
                        [2051, 1],
                    )?),
                },
                &stream,
            )?;
        }

        let (q_ptr, _) = self.q_b_buf.device_ptr(&stream);
        let (kv_b_ptr, _) = self.kv_b_w.device_ptr(&stream);
        let (idx_ptr, _) = self.index_outputs.indices.device_ptr(&stream);
        let (out_ptr, _) = self.attn_out_buf.device_ptr(&stream);

        let q_tensor = unsafe { Tensor::new(q_ptr, [1, 64, 256], [16384, 256, 1], 16384 * 2)? };
        let kv_b_tensor =
            unsafe { Tensor::new(kv_b_ptr, [32768, 512], [512, 1], 32768 * 512 * 2)? };
        let idx_tensor = unsafe { Tensor::new(idx_ptr, [1, 2051], [2051, 1], 2051 * 4)? };
        let mut out_tensor = unsafe {
            TensorMut(Tensor::new(
                out_ptr,
                [1, 64, 256],
                [16384, 256, 1],
                16384 * 2,
            )?)
        };

        self.dsa_plan.attention(
            dsa_state,
            &DsaAttentionInput {
                q: q_tensor,
                kv_b: Some(kv_b_tensor),
                indices: idx_tensor,
                sinks: None,
                out: &mut out_tensor,
            },
            &stream,
        )?;

        run_linear_bf16(
            &stream,
            blas,
            &self.o_w,
            &self.attn_out_buf,
            &mut self.o_buf,
            (1, 4096, 16384),
        )?;
        run_add(&stream, &self.add, &mut self.x_buf, &self.o_buf, 4096)?;
        stream.memcpy_dtod(&self.x_buf, &mut self.x_curr_buf)?;

        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.x_buf,
            &self.post_norm_w,
            &mut self.x_norm_buf,
            (1, 4096),
            self.rms_eps,
        )?;

        let (x_norm_ptr, _) = self.x_norm_buf.device_ptr(&stream);
        let (moe_out_ptr, _) = self.moe_out_buf.device_ptr(&stream);
        let x_norm_tensor = unsafe { Tensor::new(x_norm_ptr, [1, 4096], [4096, 1], 4096 * 2)? };
        let moe_out_tensor =
            unsafe { TensorMut(Tensor::new(moe_out_ptr, [1, 4096], [4096, 1], 4096 * 2)?) };

        self.native_moe.enqueue_route(&stream, x_norm_tensor)?;
        let (ids, weights) = self.native_moe.read_route(&stream)?;
        self.last_route = Some((ids.clone(), weights));
        self.last_staged_experts = self.stage_routed_experts(&ids)?;
        self.native_moe
            .run(&stream, x_norm_tensor, &moe_out_tensor)?;
        run_add(&stream, &self.add, &mut self.x_buf, &self.moe_out_buf, 4096)?;

        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.x_buf,
            &self.head_norm_w,
            &mut self.head_norm_buf,
            (1, 4096),
            self.rms_eps,
        )?;

        let target_head = match head_w {
            Some(h) => h,
            None => self
                .standalone_head
                .as_ref()
                .context("standalone head missing")?,
        };
        run_linear_bf16_to_f32(
            &stream,
            blas,
            target_head,
            &self.head_norm_buf,
            &mut self.logits_buf,
            (1, 154880, 4096),
        )?;

        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn check_long_index(&mut self, blas: &Blas) -> Result<()> {
        let stream = self.stream.clone();
        let mut state = self
            ._standalone_dsa
            .take()
            .context("standalone DSA missing")?;
        let pos = 2052usize;
        ensure!(state.token_ids.len() > pos, "long-index fixture capacity");
        state.clear(&stream)?;
        let token_ids: Vec<i32> = (0..pos as i32).collect();
        let pool_ids: Vec<i32> = (0..(pos / 4) as i32).collect();
        stream.memcpy_htod(&token_ids, &mut state.token_ids.slice_mut(..pos))?;
        stream.memcpy_htod(&pool_ids, &mut state.pool_ids.slice_mut(..pool_ids.len()))?;
        let mut packed = vec![bf16::ZERO; pos * 257];
        for row in packed.as_chunks_mut::<257>().0 {
            row[256] = bf16::ONE;
        }
        stream.memcpy_htod(&packed, &mut state.packed.slice_mut(..packed.len()))?;
        let keys: Vec<bf16> = (0..pool_ids.len() * 128)
            .map(|i| bf16::from_f32(((i * 37 + 13) % 1009) as f32 / 512.0 - 1.0))
            .collect();
        stream.memcpy_htod(&keys, &mut state.pool_keys.slice_mut(..keys.len()))?;
        self.forward_layer45_core(&mut state, pos, false, false, blas, None)?;
        let indices = stream.clone_dtoh(&self.index_outputs.indices)?;
        let selected = stream.clone_dtoh(&self.index_outputs.selected)?;
        let mut expected: Vec<i32> = selected
            .iter()
            .flat_map(|pool| (0..4).map(move |i| pool * 4 + i))
            .collect();
        expected.push(pos as i32);
        expected.resize(2051, -1);
        ensure!(indices == expected, "DEFECT MTP top-k plus tail expansion");
        ensure!(
            indices.contains(&(pos as i32)),
            "DEFECT MTP current tail excluded"
        );
        let unique: std::collections::BTreeSet<_> =
            indices.iter().copied().filter(|i| *i >= 0).collect();
        ensure!(
            unique.len() == 2049 && unique.iter().all(|i| *i <= pos as i32),
            "DEFECT MTP selected index bounds or duplicates"
        );
        let truncated: Vec<i32> = (0..2051).collect();
        ensure!(
            indices != truncated && !truncated.contains(&(pos as i32)),
            "Runner FAIL truncated-index control"
        );
        println!(
            "PASS GLM_MTP_LONG_INDEX position={pos} selected_pools={} unique_keys={} current_tail=true truncated_control=true",
            selected.len(),
            unique.len()
        );
        self._standalone_dsa = Some(state);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn populate_history(
        &mut self,
        history_tokens: &[u32],
        history_hidden: &[bf16],
        dsa_state: &mut DsaState,
        blas: &Blas,
    ) -> Result<()> {
        let stream = self.stream.clone();
        let p = history_tokens.len();
        anyhow::ensure!(
            history_hidden.len() == p * 4096,
            "history hidden length mismatch: expected {}, got {}",
            p * 4096,
            history_hidden.len()
        );

        dsa_state.clear(&stream)?;

        for t in 0..p.saturating_sub(1) {
            let tok = history_tokens[t] as usize;
            let tok_slice = self
                ._standalone_embed
                .as_ref()
                .context("standalone embed missing")?
                .slice(tok * 4096..(tok + 1) * 4096);
            stream.memcpy_dtod(&tok_slice, &mut self.token_embed_buf)?;

            let h_slice = &history_hidden[t * 4096..(t + 1) * 4096];
            stream.memcpy_htod(h_slice, &mut self.target_hidden_buf)?;
            self.write_kv_entry(dsa_state, t, false, blas)?;
        }

        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn forward_with_history(
        &mut self,
        history_tokens: &[u32],
        history_hidden: &[bf16],
        swap_eh: bool,
        router_bias_control: bool,
        blas: &Blas,
    ) -> Result<Vec<f32>> {
        let p = history_tokens.len();
        let last_token = history_tokens[p - 1] as usize;
        let last_hidden = &history_hidden[(p - 1) * 4096..p * 4096];

        let stream = self.stream.clone();
        let mut dsa = self
            ._standalone_dsa
            .take()
            .context("standalone DSA state missing")?;
        self.populate_history(history_tokens, history_hidden, &mut dsa, blas)?;

        let tok_slice = self
            ._standalone_embed
            .as_ref()
            .context("standalone embed missing")?
            .slice(last_token * 4096..(last_token + 1) * 4096);
        stream.memcpy_dtod(&tok_slice, &mut self.token_embed_buf)?;
        stream.memcpy_htod(last_hidden, &mut self.target_hidden_buf)?;

        self.forward_layer45_core(&mut dsa, p - 1, swap_eh, router_bias_control, blas, None)?;

        self._standalone_dsa = Some(dsa);
        Ok(self.stream.clone_dtoh(&self.logits_buf)?)
    }

    #[cfg(test)]
    pub(crate) fn last_route(&self) -> Option<&(Vec<i32>, Vec<f32>)> {
        self.last_route.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn forward_graph(
        &mut self,
        history_tokens: &[u32],
        history_hidden: &[bf16],
        swap_eh: bool,
        blas: &Blas,
    ) -> Result<Vec<f32>> {
        self.forward_with_history(history_tokens, history_hidden, swap_eh, false, blas)
    }

    #[cfg(test)]
    pub(crate) fn forward(
        &mut self,
        history_tokens: &[u32],
        history_hidden: &[bf16],
        swap_eh: bool,
        blas: &Blas,
    ) -> Result<Vec<f32>> {
        self.forward_with_history(history_tokens, history_hidden, swap_eh, false, blas)
    }

    #[cfg(test)]
    pub(crate) fn read_stage_taps(&self) -> Result<GlmMtpStageTaps> {
        let stream = &self.stream;
        let (ids, weights) = self.last_route.as_ref().cloned().unwrap_or_default();
        let router_logits = self.native_moe.read_logits(stream)?;
        Ok(GlmMtpStageTaps {
            enorm: stream.clone_dtoh(&self.enorm_buf)?,
            hnorm: stream.clone_dtoh(&self.hnorm_buf)?,
            eh_in: stream.clone_dtoh(&self.eh_buf)?,
            x_init: stream.clone_dtoh(&self.x_init_buf)?,
            x_norm1: stream.clone_dtoh(&self.x_norm1_buf)?,
            kv_latent: stream.clone_dtoh(&self.kv_latent_buf)?,
            q_a: stream.clone_dtoh(&self.q_a_norm_buf)?,
            q_out: stream.clone_dtoh(&self.q_b_buf)?,
            attn_out: stream.clone_dtoh(&self.attn_out_buf)?,
            o_out: stream.clone_dtoh(&self.o_buf)?,
            x_curr: stream.clone_dtoh(&self.x_curr_buf)?,
            x_norm2: stream.clone_dtoh(&self.x_norm_buf)?,
            router_logits,
            routing_ids: ids,
            routing_weights: weights,
            moe_out: stream.clone_dtoh(&self.moe_out_buf)?,
        })
    }

    #[cfg(test)]
    pub(crate) fn test_route_custom_norm(
        &mut self,
        norm: &[bf16],
    ) -> Result<(Vec<f32>, Vec<i32>, Vec<f32>)> {
        let stream = self.stream.clone();
        stream.memcpy_htod(norm, &mut self.x_norm_buf)?;
        let (x_norm_ptr, _) = self.x_norm_buf.device_ptr(&stream);
        let x_norm_tensor = unsafe { Tensor::new(x_norm_ptr, [1, 4096], [4096, 1], 4096 * 2)? };
        self.native_moe.enqueue_route(&stream, x_norm_tensor)?;
        let logits = self.native_moe.read_logits(&stream)?;
        let (ids, weights) = self.native_moe.read_route(&stream)?;
        Ok((logits, ids, weights))
    }

    // Commits one validated (token, post_norm_hidden) pair at 0-based MTP cache index `pos` (model definition).
    pub(crate) fn commit_kv_device(
        &mut self,
        token: u32,
        target_hidden: &CudaSlice<bf16>,
        hidden_row: usize,
        shared: GlmMtpShared<'_>,
        dsa_state: &mut DsaState,
        pos: usize,
    ) -> Result<()> {
        let stream = self.stream.clone();
        let tok = token as usize;
        let tok_slice = shared.embedding.slice(tok * 4096..(tok + 1) * 4096);
        stream.memcpy_dtod(&tok_slice, &mut self.token_embed_buf)?;
        let hidden_slice = target_hidden.slice(hidden_row * 4096..(hidden_row + 1) * 4096);
        stream.memcpy_dtod(&hidden_slice, &mut self.target_hidden_buf)?;
        self.write_kv_entry(dsa_state, pos, false, shared.blas)
    }

    pub(crate) fn prefill_rows(&self) -> usize {
        self.kv_rows.rows
    }

    /// The keys and index rows of the positions from `pos`, as commit_kv_device writes one
    /// position: the token rows of `ids` and the hidden rows.
    pub(crate) fn write_kv_rows(
        &mut self,
        dsa_state: &mut DsaState,
        pos: usize,
        ids: &[u32],
        hidden: &CudaView<bf16>,
        shared: GlmMtpShared<'_>,
    ) -> Result<()> {
        let rows = ids.len();
        let (hidden_dim, latent_dim, index_dim, packed_width) = (
            GlmMtpKvRows::HIDDEN,
            GlmMtpKvRows::LATENT,
            GlmMtpKvRows::INDEX,
            GlmMtpKvRows::PACKED,
        );
        ensure!(
            rows > 0 && rows <= self.kv_rows.rows && hidden.len() == rows * hidden_dim,
            "GLM MTP prefill rows {rows} against a binding of {} rows and {} hidden values",
            self.kv_rows.rows,
            hidden.len()
        );
        let stream = self.stream.clone();
        ensure!(
            shared.embedding.len().is_multiple_of(hidden_dim),
            "the embedding holds {} values, not rows of {hidden_dim}",
            shared.embedding.len()
        );
        let vocab = shared.embedding.len() / hidden_dim;
        let outside = ids.iter().copied().find(|id| *id as usize >= vocab);
        ensure!(
            outside.is_none(),
            "GLM MTP prefill id {:?} is not a row of the embedding's {vocab}",
            outside
        );
        ensure!(
            hidden.device_ptr(&stream).0.is_multiple_of(16),
            "the hidden rows of a GLM MTP prefill batch start at an address that is not a multiple of 16 bytes"
        );
        ensure!(
            Arc::ptr_eq(shared.embedding.context(), stream.context()),
            "the embedding and the GLM MTP runtime are not in one context"
        );
        let rows_i32 = i32::try_from(rows)?;
        {
            let kv = &mut self.kv_rows;
            stream.memcpy_htod(ids, &mut kv.ids.slice_mut(..rows))?;
            unsafe {
                stream
                    .launch_builder(&kv.embed)
                    .arg(shared.embedding)
                    .arg(&kv.ids)
                    .arg(&mut kv.tokens)
                    .arg(&rows_i32)
                    .arg(&(hidden_dim as i32))
                    .launch(crate::backend::cuda::ops::flat(rows * hidden_dim))?;
            }
            let rows_dim = |dim: usize| (rows_i32, dim as i32);
            run_rms_norm(
                &stream,
                &self.rms_norm,
                &kv.tokens,
                &self.enorm_w,
                &mut kv.enorm,
                rows_dim(hidden_dim),
                self.rms_eps,
            )?;
            run_rms_norm(
                &stream,
                &self.rms_norm,
                hidden,
                &self.hnorm_w,
                &mut kv.hnorm,
                rows_dim(hidden_dim),
                self.rms_eps,
            )?;
            let halves = Rect {
                rows,
                width: hidden_dim,
                src_pitch: hidden_dim,
                src_col: 0,
                dst_pitch: 2 * hidden_dim,
                dst_col: 0,
            };
            let other_half = Rect {
                dst_col: hidden_dim,
                ..halves
            };
            columns(&stream, &kv.enorm, &mut kv.eh, halves)?;
            columns(&stream, &kv.hnorm, &mut kv.eh, other_half)?;
            run_linear_bf16(
                &stream,
                shared.blas,
                &self.eh_proj_w,
                &kv.eh,
                &mut kv.x,
                (rows, hidden_dim, 2 * hidden_dim),
            )?;
            run_rms_norm(
                &stream,
                &self.rms_norm,
                &kv.x,
                &self.input_norm_w,
                &mut kv.x_norm,
                rows_dim(hidden_dim),
                self.rms_eps,
            )?;
            run_linear_bf16(
                &stream,
                shared.blas,
                &self.kv_a_w,
                &kv.x_norm,
                &mut kv.kv_a,
                (rows, latent_dim, hidden_dim),
            )?;
            run_rms_norm(
                &stream,
                &self.rms_norm,
                &kv.kv_a,
                &self.kv_a_norm_w,
                &mut kv.latent,
                rows_dim(latent_dim),
                self.rms_eps,
            )?;
            let cap = dsa_state.token_ids.len();
            let pos_i32 = i32::try_from(pos)?;
            let cap_i32 = i32::try_from(cap)?;
            let key_count = i32::try_from(
                pos.checked_add(rows)
                    .context("GLM MTP prefill key count overflow")?,
            )?;
            ensure!(
                pos + rows <= cap,
                "GLM MTP prefill keys {key_count} exceed the DSA state's {cap} rows"
            );
            dsa_state.set_meta(
                &stream,
                DsaMeta {
                    prefix: pos_i32,
                    valid_rows: rows_i32,
                    key_count,
                    capacity: cap_i32,
                    first_key: 0,
                    reserved: [0, 0, 0],
                },
            )?;
            run_linear_bf16(
                &stream,
                shared.blas,
                &self.index_wk,
                &kv.x_norm,
                &mut kv.index_k,
                (rows, index_dim, hidden_dim),
            )?;
            run_linear_bf16(
                &stream,
                shared.blas,
                &self.index_gate,
                &kv.x_norm,
                &mut kv.index_g,
                (rows, index_dim, hidden_dim),
            )?;
            self.index_norm.layer_norm(
                &stream,
                heads(&kv.index_k, &stream, 0, rows, 1, index_dim as u32)?,
                view(&self.index_norm_w, &stream, 0, [index_dim as u32], [1])?,
                view(&self.index_norm_b, &stream, 0, [index_dim as u32], [1])?,
                &mut TensorMut(heads(&kv.index_k, &stream, 0, rows, 1, index_dim as u32)?),
                1e-6,
            )?;
            let index = Rect {
                rows,
                width: index_dim,
                src_pitch: index_dim,
                src_col: 0,
                dst_pitch: packed_width,
                dst_col: 0,
            };
            let index_g = Rect {
                dst_col: index_dim,
                ..index
            };
            columns(&stream, &kv.index_k, &mut kv.packed, index)?;
            columns(&stream, &kv.index_g, &mut kv.packed, index_g)?;
        }
        let kv = &self.kv_rows;
        let plan = kv.plan.for_rows(u32::try_from(rows)?)?;
        plan.append(
            dsa_state,
            &DsaAppendInput {
                latent: matrix(&kv.latent, &stream, 0, rows, latent_dim)?,
                packed: matrix(&kv.packed, &stream, 0, rows, packed_width)?,
            },
            &stream,
        )?;
        plan.pool(dsa_state, &self.index_input()?, &stream)?;
        Ok(())
    }

    pub(crate) fn step_draft_device(
        &mut self,
        anchor_token: u32,
        target_hidden: &CudaSlice<bf16>,
        hidden_row: usize,
        shared: GlmMtpShared<'_>,
        dsa_state: &mut DsaState,
        draft_pos: usize,
    ) -> Result<(u32, usize)> {
        let stream = self.stream.clone();
        let tok = anchor_token as usize;
        let tok_slice = shared.embedding.slice(tok * 4096..(tok + 1) * 4096);
        stream.memcpy_dtod(&tok_slice, &mut self.token_embed_buf)?;
        let hidden_slice = target_hidden.slice(hidden_row * 4096..(hidden_row + 1) * 4096);
        stream.memcpy_dtod(&hidden_slice, &mut self.target_hidden_buf)?;

        self.forward_layer45_core(
            dsa_state,
            draft_pos,
            false,
            false,
            shared.blas,
            Some(shared.head),
        )?;

        let id = self.decisions.draft(&stream, &self.logits_buf)?;
        Ok((id, self.last_staged_experts))
    }
}

#[cfg(test)]
mod decision_tests {
    use super::*;
    use crate::backend::cuda::{engine::Engine, profile::Range};
    use crate::backend::setup::DeviceArchitecture;

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn glm_mtp_compact_cache_gpu() -> Result<()> {
        let device = Device::new(0)?;
        let stream = &device.stream;
        let vocab = 154880;
        let mut values: Vec<f32> = (0..2 * vocab)
            .map(|i| ((i * 37 % 197) as f32 - 98.0) / 64.0)
            .collect();
        let controls = [
            1.0,
            1.0009766,
            -0.0,
            f32::from_bits(0x3f80_8000),
            -65504.0,
            f32::from_bits(0x3380_0000),
        ];
        for (row, data) in values.chunks_exact_mut(vocab).enumerate() {
            data[..controls.len()].copy_from_slice(&controls);
            data[31] = -3.0;
            data[4099] = if row == 0 { -5.0 } else { 65504.0 };
            data[vocab - 1] = if row == 0 { 17.0 } else { 21.0 };
        }
        values[31] = 17.0;
        let verify = stream.clone_htod(&values)?;
        let oracle: Vec<_> = values
            .chunks_exact(vocab)
            .map(|row| crate::verify::top_two("GLM decision fixture", row))
            .collect::<Result<_>>()?;
        let ids = [oracle[0].0, oracle[1].0];
        assert_eq!(ids, [31, 4099]);
        let margins = [
            (oracle[0].1 as f32).to_bits(),
            (oracle[1].1 as f32).to_bits(),
        ];
        for sm in [75, 89] {
            if sm >= 80 && device.info.arch.fp16_stored_half() {
                continue;
            }
            let arch = DeviceArchitecture::Cuda(sm);
            let fp16 = arch.fp16_stored_half();
            let mut op = GlmMtpLogits::new(&device, vocab, &arch)?;
            let mut cache = stream.alloc_zeros::<bf16>(vocab)?;
            for (proposal, terminal, selected) in [
                (ids[0], false, 1),
                (ids[0] + 1, false, 0),
                (ids[0], true, 0),
            ] {
                let mut draft = vec![-3.0f32; vocab];
                draft[proposal as usize] = 1.0;
                draft[vocab - 1] = 1.0;
                let draft = stream.clone_htod(&draft)?;
                stream.synchronize()?;
                {
                    let _range = Range::new(
                        true,
                        if fp16 {
                            c"glm.compact.fp16"
                        } else {
                            c"glm.compact.bf16"
                        },
                    );
                    let candidate = op.draft(stream, &draft)?;
                    assert_eq!(candidate, proposal);
                    let eos = if terminal { &ids[..1] } else { &[] };
                    let (plan, top, margin) = op.verify_and_cache(
                        stream,
                        &verify,
                        &mut cache.slice_mut(..),
                        5,
                        candidate,
                        eos,
                    )?;
                    assert_eq!(plan.accepted, selected);
                    assert_eq!(plan.consumed, selected + 1);
                    assert_eq!(plan.next_pending_token, ids[selected]);
                    assert_eq!(top, ids);
                    assert_eq!(margin.map(f32::to_bits), margins);
                    let (a, b) = op.diagnostic_rows(stream, &verify, false)?;
                    assert!(a.is_empty() && b.is_empty());
                    stream.synchronize()?;
                }
                let reference = &values[selected * vocab..(selected + 1) * vocab];
                let raw = stream.clone_dtoh(&cache)?;
                let decoded = Engine::read_cached_logits(stream, &cache.slice(..), &arch, None)?;
                for ((&x, word), &y) in reference.iter().zip(&raw).zip(&decoded) {
                    let expected = if fp16 {
                        half::f16::from_f32(x).to_bits()
                    } else {
                        bf16::from_f32(x).to_bits()
                    };
                    let y_ref = if fp16 {
                        half::f16::from_bits(expected).to_f32()
                    } else {
                        bf16::from_bits(expected).to_f32()
                    };
                    assert_eq!(word.to_bits(), expected);
                    assert_eq!(y.to_bits(), y_ref.to_bits());
                }
                assert_eq!(raw[0].to_bits(), if fp16 { 0x3c00 } else { 0x3f80 });
                assert_ne!(
                    half::f16::from_bits(raw[0].to_bits()).to_f32(),
                    raw[0].to_f32()
                );
            }
            {
                let _range = Range::new(true, c"glm.diagnostic.rows");
                let (a, b) = op.diagnostic_rows(stream, &verify, true)?;
                assert_eq!(a, values[..vocab]);
                assert_eq!(b, values[vocab..]);
            }

            let midpoint = if fp16 {
                65520.0f32
            } else {
                f32::from_bits(0x7f7f8000)
            };
            let last_finite = f32::from_bits(midpoint.to_bits() - 1);
            for selected in 0..2 {
                let mut inputs = values.clone();
                inputs[selected * vocab] = -last_finite;
                inputs[selected * vocab + 1] = last_finite;
                inputs[(1 - selected) * vocab] = -midpoint;
                let v0 = crate::verify::top_two("GLM range fixture", &inputs[..vocab])?.0;
                let proposal = if selected == 1 { v0 } else { v0 + 1 };
                let rows = stream.clone_htod(&inputs)?;
                let (plan, _, _) =
                    op.verify_and_cache(stream, &rows, &mut cache.slice_mut(..), 5, proposal, &[])?;
                assert_eq!(plan.accepted, selected);
                let decoded = Engine::read_cached_logits(stream, &cache.slice(..), &arch, None)?;
                assert!(decoded[0].is_finite() && decoded[1].is_finite());
                assert_eq!(decoded[0], -decoded[1]);
                let before = stream.clone_dtoh(&cache)?;
                for bad in [
                    -midpoint,
                    midpoint,
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                ] {
                    inputs[selected * vocab] = bad;
                    let rows = stream.clone_htod(&inputs)?;
                    let proposal = if selected == 1 { v0 } else { u32::MAX };
                    assert!(
                        op.verify_and_cache(
                            stream,
                            &rows,
                            &mut cache.slice_mut(..),
                            5,
                            proposal,
                            &[]
                        )
                        .is_err()
                    );
                    assert_eq!(before, stream.clone_dtoh(&cache)?);
                }
                inputs[selected * vocab] = -last_finite;
                inputs[(1 - selected) * vocab] = f32::NAN;
                let rows = stream.clone_htod(&inputs)?;
                assert!(
                    op.verify_and_cache(stream, &rows, &mut cache.slice_mut(..), 5, proposal, &[])
                        .is_err()
                );
                assert_eq!(before, stream.clone_dtoh(&cache)?);
            }
            let mut bad_draft = vec![0.0f32; vocab];
            bad_draft[vocab - 1] = f32::NEG_INFINITY;
            let bad_draft = stream.clone_htod(&bad_draft)?;
            assert!(op.draft(stream, &bad_draft).is_err());
            println!(
                "PASS GLM MTP cache sm_{sm} storage, exact accept/reject/EOS physical words and public F32 reads, finite and overflow controls"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod prefill_rows_tests {
    use super::*;

    /// A state's five device arrays, read back to the host.
    struct DsaStateHost {
        latent: Vec<bf16>,
        packed: Vec<bf16>,
        pool_keys: Vec<bf16>,
        token_ids: Vec<i32>,
        pool_ids: Vec<i32>,
    }

    /// A row passes when its difference from the reference row is at most one percent of the
    /// reference row's norm plus 1e-3.
    const ROW_TOLERANCE: f64 = 1e-2;
    const ROW_FLOOR: f64 = 1e-3;

    /// Position of a BF16 value on the ordered scale of BF16 values.
    fn order(value: bf16) -> u16 {
        let bits = value.to_bits();
        if bits & 0x8000 == 0 {
            bits | 0x8000
        } else {
            !bits
        }
    }

    #[derive(Default)]
    struct Rows {
        differing: usize,
        non_finite: usize,
        worst_ratio: f64,
        farthest: u16,
    }

    /// The candidate's values against the reference's, row by row: `width` values from `column`
    /// in every row of `pitch` values.
    fn compare(
        candidate: &[bf16],
        reference: &[bf16],
        pitch: usize,
        column: usize,
        width: usize,
    ) -> Rows {
        let mut rows = Rows::default();
        for (candidate, reference) in candidate
            .chunks_exact(pitch)
            .zip(reference.chunks_exact(pitch))
        {
            let (candidate, reference) = (
                &candidate[column..column + width],
                &reference[column..column + width],
            );
            let mut difference2 = 0.0;
            let mut norm2 = 0.0;
            for (&candidate, &reference) in candidate.iter().zip(reference) {
                difference2 += f64::from(candidate.to_f32() - reference.to_f32()).powi(2);
                norm2 += f64::from(reference.to_f32()).powi(2);
                rows.farthest = rows
                    .farthest
                    .max(order(candidate).abs_diff(order(reference)));
                rows.differing += usize::from(candidate.to_bits() != reference.to_bits());
                rows.non_finite += usize::from(!candidate.is_finite());
            }
            let ratio = difference2.sqrt() / (ROW_TOLERANCE * norm2.sqrt() + ROW_FLOOR);
            rows.worst_ratio = rows.worst_ratio.max(ratio);
        }
        rows
    }

    #[test]
    #[ignore = "GPU GLM Layer 45; FF_Q38_GPU_WINDOW=granted, FF_GLM_MODEL"]
    fn prefill_rows_match_the_per_token_path_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let model_dir = std::path::PathBuf::from(
            std::env::var_os("FF_GLM_MODEL").context("FF_GLM_MODEL missing")?,
        );
        let spec = crate::model_spec::ModelSpec::read(&model_dir)?;
        let device = Device::new(0)?;
        unsafe {
            device.ctx.disable_event_tracking();
        }
        let ops = crate::backend::cuda::ops::Ops::new(&device.ctx)?;
        let closure = std::rc::Rc::new(crate::backend::cuda::closure::Closure::new(
            false,
            "glm_mtp_rows".into(),
        ));
        let blas = Blas::new(&device, &ops, &std::env::temp_dir(), closure)?;
        const CAPACITY: usize = 512;
        const ROWS: usize = 64;
        const POSITIONS: usize = 96;
        let mut runtime =
            GlmMtpRuntime::load(&model_dir, &device, &blas, true, CAPACITY, &spec, ROWS)?;
        let embedding = runtime
            ._standalone_embed
            .take()
            .context("standalone embedding missing")?;
        let head = runtime
            .standalone_head
            .take()
            .context("standalone head missing")?;
        let shared = GlmMtpShared {
            blas: &blas,
            embedding: &embedding,
            head: &head,
        };
        let hidden_dim = GlmMtpKvRows::HIDDEN;
        let ids: Vec<u32> = (0..=POSITIONS)
            .map(|i| ((i * 7919 + 13) % spec.vocab as usize) as u32)
            .collect();
        let hidden_host: Vec<bf16> = (0..POSITIONS * hidden_dim)
            .map(|i| {
                bf16::from_f32(((i.wrapping_mul(2_654_435_761) >> 7) % 2001) as f32 / 1000.0 - 1.0)
            })
            .collect();
        let hidden = device.stream.clone_htod(&hidden_host)?;
        let stream = device.stream.clone();
        let dsa_spec = DsaSpec::glm53();
        let mut per_token = DsaState::new(dsa_spec, CAPACITY as u32, &stream)?;
        let mut one_row = DsaState::new(dsa_spec, CAPACITY as u32, &stream)?;
        let mut batched = DsaState::new(dsa_spec, CAPACITY as u32, &stream)?;
        for pos in 0..POSITIONS {
            runtime.commit_kv_device(ids[pos + 1], &hidden, pos, shared, &mut per_token, pos)?;
        }
        for (state, rows) in [(&mut one_row, 1), (&mut batched, ROWS)] {
            let mut done = 0;
            while done < POSITIONS {
                let count = rows.min(POSITIONS - done);
                runtime.write_kv_rows(
                    state,
                    done,
                    &ids[done + 1..done + 1 + count],
                    &hidden.slice(done * hidden_dim..(done + count) * hidden_dim),
                    shared,
                )?;
                done += count;
            }
        }
        let read = |state: &DsaState| -> Result<DsaStateHost> {
            Ok(DsaStateHost {
                latent: stream.clone_dtoh(&state.latent)?,
                packed: stream.clone_dtoh(&state.packed)?,
                pool_keys: stream.clone_dtoh(&state.pool_keys)?,
                token_ids: stream.clone_dtoh(&state.token_ids)?,
                pool_ids: stream.clone_dtoh(&state.pool_ids)?,
            })
        };
        let reference = read(&per_token)?;
        let single = read(&one_row)?;
        let wide = read(&batched)?;
        let unequal = |candidate: &[bf16], reference: &[bf16]| {
            candidate
                .iter()
                .zip(reference)
                .filter(|(candidate, reference)| candidate.to_bits() != reference.to_bits())
                .count()
        };
        let single_latent = unequal(&single.latent, &reference.latent);
        let single_packed = unequal(&single.packed, &reference.packed);
        let single_pool = unequal(&single.pool_keys, &reference.pool_keys);
        ensure!(
            single_latent + single_packed + single_pool == 0
                && single.token_ids == reference.token_ids
                && single.pool_ids == reference.pool_ids,
            "DEFECT a one-row batch differs from the per-token path: latent {single_latent} packed {single_packed} pool keys {single_pool} token ids {} pool ids {}",
            unequal_i32(&single.token_ids, &reference.token_ids),
            unequal_i32(&single.pool_ids, &reference.pool_ids)
        );
        let (latent_width, index_width, packed_width) = (
            GlmMtpKvRows::LATENT,
            GlmMtpKvRows::INDEX,
            GlmMtpKvRows::PACKED,
        );
        let latent = compare(
            &wide.latent,
            &reference.latent,
            latent_width,
            0,
            latent_width,
        );
        let index_k = compare(
            &wide.packed,
            &reference.packed,
            packed_width,
            0,
            index_width,
        );
        let index_g = compare(
            &wide.packed,
            &reference.packed,
            packed_width,
            index_width,
            index_width,
        );
        let pool = compare(
            &wide.pool_keys,
            &reference.pool_keys,
            index_width,
            0,
            index_width,
        );
        let non_finite =
            latent.non_finite + index_k.non_finite + index_g.non_finite + pool.non_finite;
        ensure!(
            non_finite == 0,
            "non-finite value in the batched state: {non_finite}"
        );
        ensure!(
            wide.token_ids == reference.token_ids && wide.pool_ids == reference.pool_ids,
            "DEFECT the batched state's token ids {} and pool ids {} differ from the per-token path",
            unequal_i32(&wide.token_ids, &reference.token_ids),
            unequal_i32(&wide.pool_ids, &reference.pool_ids)
        );
        let (latent_ratio, index_k_ratio, index_g_ratio, pool_ratio) = (
            latent.worst_ratio,
            index_k.worst_ratio,
            index_g.worst_ratio,
            pool.worst_ratio,
        );
        ensure!(
            latent_ratio <= 1.0
                && index_k_ratio <= 1.0
                && index_g_ratio <= 1.0
                && pool_ratio <= 1.0,
            "DEFECT a {ROWS}-row batch against the per-token path, at the row tolerance: latent {latent_ratio:.3} index k {index_k_ratio:.3} index g {index_g_ratio:.3} pool keys {pool_ratio:.3}"
        );
        println!(
            "PASS glm_mtp_prefill_rows positions={POSITIONS} rows={ROWS} one_row_equal=1 ratio latent={latent_ratio:.4} index_k={index_k_ratio:.4} index_g={index_g_ratio:.4} pool_keys={pool_ratio:.4} farthest_ulp latent={} index_k={} index_g={} pool_keys={} differing latent={} index_k={} index_g={} pool_keys={}",
            latent.farthest,
            index_k.farthest,
            index_g.farthest,
            pool.farthest,
            latent.differing,
            index_k.differing,
            index_g.differing,
            pool.differing
        );
        Ok(())
    }

    fn unequal_i32(candidate: &[i32], reference: &[i32]) -> usize {
        candidate
            .iter()
            .zip(reference)
            .filter(|(candidate, reference)| candidate != reference)
            .count()
    }
}
