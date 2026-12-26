use super::super::{
    TpuEvent,
    hlo::{DitBlockHloSpec, emit_bf16_adaln_proj, emit_h3_dit_block},
};
use super::io::check_bf16_bytes_finite;
use super::*;
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::minimax_h3::{
    AdalnTimeEmbedder, H3Spec, MODALITIES, adaln_input, adaln_pair_offset, adaln_tags,
};
use anyhow::ensure;
use safetensors::{Dtype, tensor::TensorView};

/// Derives `(head_chunk, q_tile)` (`q_tile == 0` untiled) for DiT attention from the F32+BF16
/// attention score-tensor footprint (`6 B` per element) bounded by sensed `usable_hbm`.
pub(crate) fn select_dit_attention_plan(
    rows: usize,
    heads: usize,
    usable_hbm: u64,
) -> Result<(usize, usize)> {
    ensure!(
        rows > 0 && heads > 0,
        "DiT attention plan requires positive rows ({rows}) and heads ({heads})"
    );
    const MIB: u64 = 1024 * 1024;
    let score_budget = (usable_hbm / 256).clamp(32 * MIB, 64 * MIB);
    let untiled_per_head = (rows as u64)
        .checked_mul(rows as u64)
        .and_then(|n| n.checked_mul(6))
        .unwrap_or(u64::MAX);
    let untiled_budget = score_budget / 2;
    if let Some(hc) = (1..=heads.min(4)).rev().find(|&hc| {
        heads.is_multiple_of(hc) && (hc as u64).saturating_mul(untiled_per_head) <= untiled_budget
    }) {
        return Ok((hc, 0));
    }
    let tiled_hc = (1..=heads.min(2))
        .rev()
        .find(|&hc| heads.is_multiple_of(hc))
        .unwrap_or(1);
    for &qt in &[256usize, 128] {
        if qt < rows {
            let bytes = (tiled_hc as u64)
                .saturating_mul(qt as u64)
                .saturating_mul(rows as u64)
                .saturating_mul(6);
            if bytes <= score_budget {
                return Ok((tiled_hc, qt));
            }
        }
    }
    let denom = (rows as u64).saturating_mul(6).max(1);
    let max_qt = (score_budget / denom) as usize;
    let max_valid = rows.saturating_sub(1).max(1);
    let min_qt = 64usize.min(max_valid);
    let qt = (max_qt / 64 * 64).clamp(min_qt, max_valid);
    Ok((1, if qt < rows { qt } else { 0 }))
}

/// Compiles one MiniMax-H3-Image DiT main block for `(rows, adaln_pairs, head_chunk)` using HBM-derived Q-tiling.
pub fn compile_h3_dit_block(
    dev: &TpuDevice,
    spec: &ImageSpec,
    rows: usize,
    adaln_pairs: usize,
    head_chunk: usize,
) -> Result<TpuExecutable> {
    let usable_hbm = super::super::plan::TpuTopology::detect(dev, None)?.usable_hbm_bytes();
    let (_, q_tile) = select_dit_attention_plan(rows, spec.heads, usable_hbm)?;
    compile_h3_dit_block_tiled(dev, spec, (rows, adaln_pairs, head_chunk), q_tile)
}

/// Compiles one MiniMax-H3-Image DiT main block with explicit `q_tile` (`0` = untiled).
pub(crate) fn compile_h3_dit_block_tiled(
    dev: &TpuDevice,
    spec: &ImageSpec,
    (rows, adaln_pairs, head_chunk): (usize, usize, usize),
    q_tile: usize,
) -> Result<TpuExecutable> {
    let hlo_spec = DitBlockHloSpec {
        rows,
        hidden: spec.hidden,
        heads: spec.heads,
        head_dim: spec.head_dim,
        ffn: spec.ffn,
        rotary_dim: 6 * spec.rope_freq_dim,
        head_chunk,
        q_tile,
        k_tile: 0,
        ffn_chunk: 0,
        #[cfg(test)]
        repeat_ffn_input: false,
        lora_rank: 0,
        #[cfg(test)]
        mask_last_key_tile: false,
        adaln_pairs,
        norm_eps: spec.norm_eps,
        qk_norm_eps: spec.qk_norm_eps,
    };
    let mlir = emit_h3_dit_block(&hlo_spec)?;
    dev.compile_mlir(&mlir)
}

#[cfg(test)]
pub(crate) fn compile_h3_dit_block_tiled_with_control(
    dev: &TpuDevice,
    spec: &ImageSpec,
    (rows, adaln_pairs, head_chunk): (usize, usize, usize),
    q_tile: usize,
    mask_last_key_tile: bool,
) -> Result<TpuExecutable> {
    let hlo_spec = DitBlockHloSpec {
        rows,
        hidden: spec.hidden,
        heads: spec.heads,
        head_dim: spec.head_dim,
        ffn: spec.ffn,
        rotary_dim: 6 * spec.rope_freq_dim,
        head_chunk,
        q_tile,
        k_tile: 0,
        ffn_chunk: 0,
        repeat_ffn_input: false,
        lora_rank: 0,
        mask_last_key_tile,
        adaln_pairs,
        norm_eps: spec.norm_eps,
        qk_norm_eps: spec.qk_norm_eps,
    };
    let mlir = emit_h3_dit_block(&hlo_spec)?;
    dev.compile_mlir(&mlir)
}

/// Projects `adaln_input(timesteps)` through `proj` on TPU for the modality tags addressed by `plan`,
/// returning compact `[plan.pairs.len(), 6, hidden]` BF16 rows in `plan.pairs` order.
pub fn compute_block_adaln_table(
    dev: &TpuDevice,
    spec: &ImageSpec,
    time_embedder: &AdalnTimeEmbedder,
    proj: &BlockAdalnProjWeights,
    plan: &AdalnPlan,
) -> Result<Vec<bf16>> {
    ensure!(!plan.timesteps.is_empty(), "AdalnPlan has zero timesteps");
    ensure!(!plan.pairs.is_empty(), "AdalnPlan has zero pairs");
    let width = 6 * spec.hidden;
    let tags = adaln_tags(&plan.pairs);
    ensure!(
        tags.iter().all(|&t| u32::from(t) < MODALITIES),
        "AdalnPlan tag out of range: {tags:?}"
    );

    let x_bf16 = adaln_input(&spec.to_h3_spec(), time_embedder, &plan.timesteps);
    let compact_out = tags.len() * width;
    let mut compact_w = Vec::with_capacity(compact_out * spec.time_dim);
    let mut compact_b = Vec::with_capacity(compact_out);
    for &tag in &tags {
        let row_start = usize::from(tag) * width;
        let w_start = row_start * spec.time_dim;
        let w_end = (row_start + width) * spec.time_dim;
        compact_w.extend_from_slice(&proj.weight[w_start..w_end]);
        compact_b.extend_from_slice(&proj.bias[row_start..row_start + width]);
    }

    let t = plan.timesteps.len();
    let mlir = emit_bf16_adaln_proj(t, spec.time_dim, compact_out)?;
    let exec = dev.compile_mlir(&mlir)?;
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let x_buf = dev.upload_bf16(&x_bf16, &[t as i64, spec.time_dim as i64], sem)?;
    let w_buf = dev.upload_bf16(&compact_w, &[compact_out as i64, spec.time_dim as i64], sem)?;
    let b_buf = dev.upload_bf16(&compact_b, &[compact_out as i64], sem)?;
    let outs = exec.execute(&[&x_buf, &w_buf, &b_buf], &[t * compact_out * 2])?;
    let y = outs[0].download_bf16()?;
    drop((outs, x_buf, w_buf, b_buf, exec));

    let mut table = Vec::with_capacity(plan.pairs.len() * width);
    for &(t_idx, tag) in &plan.pairs {
        let off = adaln_pair_offset(&tags, width, t_idx, tag)?;
        table.extend_from_slice(&y[off..off + width]);
    }
    Ok(table)
}

/// Projects `adaln_input(timesteps)` through every block's `adaln_proj.linear` and `norm_out.linear`
/// on TPU, pipelining zero-copy mmap validation and async uploads across layers.
pub(crate) fn compute_all_adaln_tables(
    dev: &TpuDevice,
    spec: &ImageSpec,
    ckpt: &MappedCheckpoint,
    plan: &AdalnPlan,
    unaligned: &mut Vec<String>,
) -> Result<(Vec<Vec<bf16>>, Vec<bf16>)> {
    compute_all_adaln_tables_h3(dev, &spec.to_h3_spec(), ckpt, plan, unaligned)
}

/// Projects `adaln_input(timesteps)` through every block's `adaln_proj.linear` and `norm_out.linear`
/// on TPU for a MiniMax-H3 [`H3Spec`], pipelining zero-copy mmap validation and async uploads across layers.
pub fn compute_all_adaln_tables_h3(
    dev: &TpuDevice,
    spec: &H3Spec,
    ckpt: &MappedCheckpoint,
    plan: &AdalnPlan,
    unaligned: &mut Vec<String>,
) -> Result<(Vec<Vec<bf16>>, Vec<bf16>)> {
    ensure!(!plan.timesteps.is_empty(), "AdalnPlan has zero timesteps");
    ensure!(!plan.pairs.is_empty(), "AdalnPlan has zero pairs");
    let width = 6 * spec.hidden;
    let tags = adaln_tags(&plan.pairs);
    ensure!(
        tags.iter().all(|&t| u32::from(t) < MODALITIES),
        "AdalnPlan tag out of range: {tags:?}"
    );
    let time_embedder = load_time_embedder_h3(ckpt, spec)?;
    let x_bf16 = adaln_input(spec, &time_embedder, &plan.timesteps);
    let t = plan.timesteps.len();
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_buf = dev.upload_bf16(&x_bf16, &[t as i64, spec.time_dim as i64], sem)?;

    let compact_out = tags.len() * width;
    let block_exec = dev.compile_mlir(&emit_bf16_adaln_proj(t, spec.time_dim, compact_out)?)?;
    let full_out = width * MODALITIES as usize;
    let mut layer_tables = Vec::with_capacity(spec.layers);
    if spec.layers > 0 {
        prefetch_adaln_layer_mmap(ckpt, 0, &tags, width, spec.time_dim);
        if spec.layers > 1 {
            prefetch_adaln_layer_mmap(ckpt, 1, &tags, width, spec.time_dim);
        }
        let mut cur = stage_adaln_layer_from_mmap(
            dev,
            ckpt,
            0,
            &tags,
            (full_out, width, spec.time_dim),
            unaligned,
        )?;
        for layer in 0..spec.layers {
            let (cur_w, cur_b) = cur;
            cur_w
                .await_ready()
                .with_context(|| format!("await AdaLN weight layer {layer}"))?;
            cur_b
                .await_ready()
                .with_context(|| format!("await AdaLN bias layer {layer}"))?;
            let (outs, ev) =
                block_exec.execute_async(&[&x_buf, &cur_w, &cur_b], &[t * compact_out * 2])?;
            let next = if layer + 1 < spec.layers {
                if layer + 2 < spec.layers {
                    prefetch_adaln_layer_mmap(ckpt, layer + 2, &tags, width, spec.time_dim);
                }
                Some(stage_adaln_layer_from_mmap(
                    dev,
                    ckpt,
                    layer + 1,
                    &tags,
                    (full_out, width, spec.time_dim),
                    unaligned,
                )?)
            } else {
                None
            };
            ev.wait()
                .with_context(|| format!("execute AdaLN proj layer {layer}"))?;
            let y = outs[0].download_bf16()?;
            drop((outs, cur_w, cur_b));
            let mut table = Vec::with_capacity(plan.pairs.len() * width);
            for &(t_idx, tag) in &plan.pairs {
                let off = adaln_pair_offset(&tags, width, t_idx, tag)?;
                table.extend_from_slice(&y[off..off + width]);
            }
            layer_tables.push(table);
            if let Some(n) = next {
                cur = n;
            } else {
                break;
            }
        }
    }
    drop(block_exec);

    let norm_out_table = project_norm_out_adaln_h3(dev, spec, ckpt, &x_buf, t, unaligned)?;
    drop(x_buf);
    Ok((layer_tables, norm_out_table))
}

/// Projects `adaln_input(timesteps)` through one block's `adaln_proj.linear` on TPU for an [`H3Spec`],
/// returning compact `[plan.pairs.len(), 6, spec.hidden]` BF16 rows in `plan.pairs` order.
#[cfg(test)]
pub(crate) fn compute_block_adaln_table_h3(
    dev: &TpuDevice,
    spec: &H3Spec,
    ckpt: &MappedCheckpoint,
    layer: usize,
    plan: &AdalnPlan,
    unaligned: &mut Vec<String>,
) -> Result<Vec<bf16>> {
    ensure!(!plan.timesteps.is_empty(), "AdalnPlan has zero timesteps");
    ensure!(!plan.pairs.is_empty(), "AdalnPlan has zero pairs");
    let width = 6 * spec.hidden;
    let tags = adaln_tags(&plan.pairs);
    ensure!(
        tags.iter().all(|&t| u32::from(t) < MODALITIES),
        "AdalnPlan tag out of range: {tags:?}"
    );
    let time_embedder = load_time_embedder_h3(ckpt, spec)?;
    let x_bf16 = adaln_input(spec, &time_embedder, &plan.timesteps);
    let t = plan.timesteps.len();
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_buf = dev.upload_bf16(&x_bf16, &[t as i64, spec.time_dim as i64], sem)?;
    let compact_out = tags.len() * width;
    let full_out = width * MODALITIES as usize;
    let block_exec = dev.compile_mlir(&emit_bf16_adaln_proj(t, spec.time_dim, compact_out)?)?;
    let (w_buf, b_buf) = stage_adaln_layer_from_mmap(
        dev,
        ckpt,
        layer,
        &tags,
        (full_out, width, spec.time_dim),
        unaligned,
    )?;
    w_buf
        .await_ready()
        .with_context(|| format!("await AdaLN weight layer {layer}"))?;
    b_buf
        .await_ready()
        .with_context(|| format!("await AdaLN bias layer {layer}"))?;
    let outs = block_exec.execute(&[&x_buf, &w_buf, &b_buf], &[t * compact_out * 2])?;
    let y = outs[0].download_bf16()?;
    drop((outs, w_buf, b_buf, x_buf, block_exec));

    let mut table = Vec::with_capacity(plan.pairs.len() * width);
    for &(t_idx, tag) in &plan.pairs {
        let off = adaln_pair_offset(&tags, width, t_idx, tag)?;
        table.extend_from_slice(&y[off..off + width]);
    }
    Ok(table)
}

fn prefetch_adaln_layer_mmap(
    ckpt: &MappedCheckpoint,
    layer: usize,
    tags: &[u8],
    width: usize,
    time_dim: usize,
) {
    let prefix = format!("transformer_blocks.{layer}.adaln_proj.linear");
    if let Ok(w_view) = ckpt.tensor(&format!("{prefix}.weight")) {
        let data = w_view.data();
        for &tag in tags {
            let start = usize::from(tag) * width * time_dim * 2;
            let end = (usize::from(tag) + 1) * width * time_dim * 2;
            if let Some(slice) = data.get(start..end) {
                prefetch_mmap_slice(slice);
            }
        }
    }
    if let Ok(b_view) = ckpt.tensor(&format!("{prefix}.bias")) {
        prefetch_mmap_slice(b_view.data());
    }
}

fn stage_adaln_layer_from_mmap(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    layer: usize,
    tags: &[u8],
    (full_out, width, time_dim): (usize, usize, usize),
    unaligned: &mut Vec<String>,
) -> Result<(TpuBuffer, TpuBuffer)> {
    let prefix = format!("transformer_blocks.{layer}.adaln_proj.linear");
    let w_view = ckpt.tensor(&format!("{prefix}.weight"))?;
    let b_view = ckpt.tensor(&format!("{prefix}.bias"))?;
    // Declared before `done_events` so any `AlignedCopy` scratch drops after PJRT finishes reading it.
    let (w_val, b_val) = extract_tag_adaln_bytes(
        &w_view,
        &b_view,
        tags,
        (full_out, width, time_dim),
        &prefix,
        unaligned,
    )?;
    let compact_out = (tags.len() * width) as i64;
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    // SAFETY: `w_ev` and `b_ev` are awaited (and await on drop if error) before `w_val`/`b_val` drop.
    let (w_buf, w_ev) = unsafe {
        dev.upload_bf16_bytes_async(w_val.as_bytes(), &[compact_out, time_dim as i64], sem, None)?
    };
    let (b_buf, b_ev) =
        unsafe { dev.upload_bf16_bytes_async(b_val.as_bytes(), &[compact_out], sem, None)? };
    let done_events: [TpuEvent; 2] = [w_ev, b_ev];
    for ev in done_events {
        ev.wait()
            .with_context(|| format!("await {prefix} host buffer release"))?;
    }
    drop((w_val, b_val));
    Ok((w_buf, b_buf))
}

pub(crate) fn project_norm_out_adaln_h3(
    dev: &TpuDevice,
    spec: &H3Spec,
    ckpt: &MappedCheckpoint,
    x_buf: &TpuBuffer,
    t: usize,
    unaligned: &mut Vec<String>,
) -> Result<Vec<bf16>> {
    let norm_out_dim = 2 * spec.hidden;
    let norm_exec = dev.compile_mlir(&emit_bf16_adaln_proj(t, spec.time_dim, norm_out_dim)?)?;
    let nw_buf = stage_bf16_tensor_from_mmap(
        dev,
        ckpt,
        "norm_out.linear.weight",
        &[norm_out_dim, spec.time_dim],
        None,
        unaligned,
    )?;
    let nb_buf = stage_bf16_tensor_from_mmap(
        dev,
        ckpt,
        "norm_out.linear.bias",
        &[norm_out_dim],
        None,
        unaligned,
    )?;
    nw_buf.await_ready()?;
    nb_buf.await_ready()?;
    let outs = norm_exec.execute(&[x_buf, &nw_buf, &nb_buf], &[t * norm_out_dim * 2])?;
    let norm_out_table = outs[0].download_bf16()?;
    drop((outs, nw_buf, nb_buf, norm_exec));
    Ok(norm_out_table)
}

pub(super) fn extract_tag_adaln_bytes<'a>(
    w_view: &TensorView<'a>,
    b_view: &TensorView<'a>,
    tags: &[u8],
    (full_out, width, time_dim): (usize, usize, usize),
    prefix: &str,
    unaligned: &mut Vec<String>,
) -> Result<(ValidatedBf16Bytes<'a>, ValidatedBf16Bytes<'a>)> {
    ensure!(
        w_view.dtype() == Dtype::BF16 && w_view.shape() == [full_out, time_dim],
        "{prefix}.weight dtype/shape mismatch: {:?} {:?}",
        w_view.dtype(),
        w_view.shape()
    );
    ensure!(
        b_view.dtype() == Dtype::BF16 && b_view.shape() == [full_out],
        "{prefix}.bias dtype/shape mismatch: {:?} {:?}",
        b_view.dtype(),
        b_view.shape()
    );
    let w_bytes = w_view.data();
    let b_bytes = b_view.data();
    if !tags.is_empty() && tags.windows(2).all(|w| w[1] == w[0] + 1) {
        let row_start = usize::from(tags[0]) * width;
        let row_end = (usize::from(tags[0]) + tags.len()) * width;
        let w_name = format!("{prefix}.weight");
        let b_name = format!("{prefix}.bias");
        let w_val = validate_bf16_bytes_parallel(
            &w_bytes[row_start * time_dim * 2..row_end * time_dim * 2],
            &w_name,
        )?;
        if w_val.is_aligned_copy() {
            unaligned.push(w_name);
        }
        let b_val = validate_bf16_bytes_parallel(&b_bytes[row_start * 2..row_end * 2], &b_name)?;
        if b_val.is_aligned_copy() {
            unaligned.push(b_name);
        }
        return Ok((w_val, b_val));
    }

    let mut compact_w = Vec::with_capacity(tags.len() * width * time_dim);
    let mut compact_b = Vec::with_capacity(tags.len() * width);
    for &tag in tags {
        let row_start = usize::from(tag) * width;
        let w_slice = &w_bytes[row_start * time_dim * 2..(row_start + width) * time_dim * 2];
        ensure!(
            check_bf16_bytes_finite(w_slice)?,
            "{prefix}.weight contains non-finite value"
        );
        compact_w.extend(
            w_slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&chunk| bf16::from_le_bytes(chunk)),
        );
        let b_slice = &b_bytes[row_start * 2..(row_start + width) * 2];
        ensure!(
            check_bf16_bytes_finite(b_slice)?,
            "{prefix}.bias contains non-finite value"
        );
        compact_b.extend(
            b_slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&chunk| bf16::from_le_bytes(chunk)),
        );
    }
    Ok((
        ValidatedBf16Bytes::AlignedCopy(compact_w),
        ValidatedBf16Bytes::AlignedCopy(compact_b),
    ))
}
