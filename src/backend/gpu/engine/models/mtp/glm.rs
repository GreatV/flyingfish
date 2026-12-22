use super::*;
use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::cubin;
use crate::backend::gpu::engine::models::qwen::GlmDsaOutputs;
use crate::backend::gpu::ops::attention::dsa::DsaPlan;
use crate::backend::gpu::ops::attention::dsa::DsaState;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::NormOps;
use crate::backend::gpu::ops::moe::decode::NativeMoe;
use crate::backend::gpu::{CudaContext, DevicePtr};
use crate::backend::setup::DeviceInfo;
use crate::plan::op_contract::DsaSpec;
use anyhow::{Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream};
use half::bf16;
use std::sync::Arc;

mod load;
mod run;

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
            .launch(crate::backend::gpu::ops::common::grid(rows as usize, 256))?;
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
            .launch(crate::backend::gpu::ops::common::grid(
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
            .launch(crate::backend::gpu::ops::common::grid(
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
            let val = crate::numerics::fp8::decode_e4m3(code) * scale;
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

#[derive(Clone, Copy)]
pub(crate) struct GlmMtpShared<'a> {
    pub(crate) blas: &'a Blas,
    pub(crate) embedding: &'a CudaSlice<bf16>,
    pub(crate) head: &'a CudaSlice<bf16>,
}

pub(super) struct GlmMtpLogits {
    top2: crate::backend::gpu::ops::top2::Top2Rows,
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
            top2: crate::backend::gpu::ops::top2::Top2Rows::new(&device.stream, 2, vocab)?,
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
    ) -> Result<(crate::generate::mtp::GlmMtpCommitPlan, [u32; 2], [f32; 2])> {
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
        let plan =
            crate::generate::mtp::glm_mtp_commit_plan(start_pos, draft, v0, v1, eos.contains(&v0));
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
                .launch(crate::backend::gpu::ops::common::flat(width))?;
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
    _checkpoint: crate::format::checkpoint::MappedCheckpoint,

    head_norm_w: CudaSlice<bf16>,

    pub(crate) _standalone_embed: Option<CudaSlice<bf16>>,
    pub(crate) standalone_head: Option<CudaSlice<bf16>>,

    pub(crate) token_embed_buf: CudaSlice<bf16>,
    pub(crate) enorm_buf: CudaSlice<bf16>,
    pub(crate) target_hidden_buf: CudaSlice<bf16>,
    pub(crate) hnorm_buf: CudaSlice<bf16>,
    pub(crate) eh_buf: CudaSlice<bf16>,
    pub(crate) x_buf: CudaSlice<bf16>,
    pub(crate) x_norm_buf: CudaSlice<bf16>,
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
        debug_assert_eq!(
            buffers.bytes(),
            rows * crate::generate::mtp::GLM_PREFILL_ROW_BYTES
        );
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
    pub(crate) fn attachment_bytes(
        device: &Device,
        spec: &crate::model_spec::ModelSpec,
        capacity: usize,
        verify_rows: usize,
    ) -> Result<usize> {
        let (_, slots) = crate::backend::gpu::ops::top2::Top2Rows::layout(
            &device.stream,
            2,
            spec.vocab as usize,
        )?;
        crate::generate::mtp::glm_attachment_bytes(spec, capacity, verify_rows)?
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
            + self.x_norm_buf.len()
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

    pub(crate) fn prefill_rows(&self) -> usize {
        self.kv_rows.rows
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
}

#[cfg(test)]
mod tests;
