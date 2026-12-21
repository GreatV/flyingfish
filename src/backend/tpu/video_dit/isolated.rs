use super::super::{
    dit_block::{compute_block_adaln_table_h3, load_time_embedder_h3, project_norm_out_adaln_h3},
    hlo::{FlashAttentionHloSpec, emit_bf16_flash_attention, emit_bf16_lora_branch},
};
use super::refiner::TpuVideoTextRefiner;
use super::stack::{open_lora_checkpoint, stage_video_block_tensors, stage_video_lora_tensors};
use super::*;
use crate::models::minimax_h3::adaln_input;

#[cfg(test)]
pub(super) fn build_video_row_timesteps(
    layout: &PackedLayout,
    video_t: f32,
    audio_t: f32,
    unpin_keyframe: bool,
) -> RowTimesteps {
    if !unpin_keyframe {
        return RowTimesteps::build(layout, video_t, audio_t);
    }
    let mut rows = vec![video_t; layout.rows()];
    for &row in &layout.audio_indices {
        rows[row as usize] = audio_t;
    }
    let mut timesteps = rows.clone();
    timesteps.sort_by(f32::total_cmp);
    timesteps.dedup();
    let indices = rows
        .iter()
        .map(|t| timesteps.partition_point(|v| v < t) as u32)
        .collect();
    RowTimesteps {
        timesteps,
        endpoints: Vec::new(),
        indices,
    }
}

/// Runs standalone online-softmax Q+K-tiled FlashAttention on TPU.
#[cfg(test)]
pub(crate) fn run_flash_attention_isolated(
    dev: &TpuDevice,
    spec: &FlashAttentionHloSpec,
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
) -> Result<Vec<bf16>> {
    let elems = spec.rows * spec.heads * spec.head_dim;
    ensure!(
        q.len() == elems && k.len() == elems && v.len() == elems,
        "flash attention input len mismatch"
    );
    let exec = dev.compile_mlir(&emit_bf16_flash_attention(spec)?)?;
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let dims = [spec.rows as i64, spec.heads as i64, spec.head_dim as i64];
    let qb = dev.upload_bf16(q, &dims, sem)?;
    let kb = dev.upload_bf16(k, &dims, sem)?;
    let vb = dev.upload_bf16(v, &dims, sem)?;
    let out = exec
        .execute(&[&qb, &kb, &vb], &[elems * 2])?
        .pop()
        .context("flash attention returned zero outputs")?;
    let vals = out.download_bf16()?;
    drop((out, qb, kb, vb, exec));
    Ok(vals)
}

/// Runs standalone BF16 LoRA branch `lora_scale * (x @ A^T) @ B^T` on TPU for `tensor_prefix` (e.g. `transformer_blocks.0.attn.to_q`).
#[cfg(test)]
pub(crate) fn run_lora_branch_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    lora_path: &Path,
    tensor_prefix: &str,
    (x, rows, in_dim, out_dim): (&[bf16], usize, usize, usize),
) -> Result<Vec<bf16>> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let (lora_ckpt, rank, scale) = open_lora_checkpoint(lora_path, &spec)?;
    ensure!(
        x.len() == rows * in_dim,
        "lora branch x len {} != {rows} * {in_dim}",
        x.len()
    );
    let wa = read_bf16_ckpt(
        &lora_ckpt,
        &format!("{tensor_prefix}.lora_A.default.weight"),
        &[rank, in_dim],
    )?;
    let wb = read_bf16_ckpt(
        &lora_ckpt,
        &format!("{tensor_prefix}.lora_B.default.weight"),
        &[out_dim, rank],
    )?;
    let exec = dev.compile_mlir(&emit_bf16_lora_branch(rows, in_dim, rank, out_dim)?)?;
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let xb = dev.upload_bf16(x, &[rows as i64, in_dim as i64], sem)?;
    let wab = dev.upload_bf16(&wa, &[rank as i64, in_dim as i64], sem)?;
    let wbb = dev.upload_bf16(&wb, &[out_dim as i64, rank as i64], sem)?;
    let sb = dev.upload_f32(&[scale], &[1], sem)?;
    let out = exec
        .execute(&[&xb, &wab, &wbb, &sb], &[rows * out_dim * 2])?
        .pop()
        .context("lora branch returned zero outputs")?;
    let vals = out.download_bf16()?;
    drop((out, sb, wbb, wab, xb, exec));
    Ok(vals)
}

/// Runs one MiniMax-H3 video transformer block + optional LoRA using shard-filtered checkpoint open.
#[cfg(test)]
pub(crate) fn run_single_video_block_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    lora_path: Option<&Path>,
    layer: usize,
    input: &SingleBlockInput<'_>,
) -> Result<SingleBlockOutput> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let rows = input.token_tags.len();
    ensure!(
        rows > 0
            && input.x.len() == rows * spec.hidden
            && input.position_ids.len() == rows
            && input.timestep_indices.len() == rows
            && !input.timesteps.is_empty(),
        "single video block input shape mismatch"
    );
    let prefix = format!("transformer_blocks.{layer}");
    let prefix_dot = format!("{prefix}.");
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with(&prefix_dot) || n.starts_with("time_embedder.")
        })?;
    let (lora_ckpt, lora_rank, lora_scale) = match lora_path {
        Some(p) => {
            let (lc, r, s) = open_lora_checkpoint(p, &spec)?;
            (Some(lc), r, s)
        }
        None => (None, 0, 0.0),
    };
    let active_block_bytes =
        active_h3_block_bytes_from_ckpt(&ckpt, lora_ckpt.as_ref(), &spec, lora_rank, &prefix)?;

    let row_ts = RowTimesteps {
        timesteps: input.timesteps.to_vec(),
        endpoints: Vec::new(),
        indices: input.timestep_indices.to_vec(),
    };
    let adaln_plan = AdalnPlan::from_tags(input.token_tags, &[row_ts])?;
    let mut unaligned = Vec::new();
    let adaln_table =
        compute_block_adaln_table_h3(dev, &spec, &ckpt, layer, &adaln_plan, &mut unaligned)?;

    let head_chunk = default_video_head_chunk(rows, spec.heads);
    let q_tile = default_video_q_tile(rows);
    let k_tile = default_video_k_tile(rows);
    let ffn_chunk = default_video_ffn_chunk(rows);

    let exec = dev.compile_mlir(&emit_h3_dit_block(&DitBlockHloSpec {
        rows,
        hidden: spec.hidden,
        heads: spec.heads,
        head_dim: spec.head_dim,
        ffn: spec.ffn,
        rotary_dim: 6 * spec.rope_freq_dim,
        head_chunk,
        q_tile,
        k_tile,
        ffn_chunk,
        repeat_ffn_input: input.opts.repeat_ffn_input,
        lora_rank,
        mask_last_key_tile: input.opts.mask_last_key_tile,
        adaln_pairs: adaln_plan.pairs.len(),
        norm_eps: spec.norm_eps,
        qk_norm_eps: spec.qk_norm_eps,
    })?)?;
    let compiled_peak_bytes =
        exec.compiled_peak_bytes(active_block_bytes, "isolated video DiT block")?;

    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_buf = dev.upload_bf16(input.x, &[rows as i64, spec.hidden as i64], sem)?;
    let adaln_buf = dev.upload_bf16(
        &adaln_table,
        &[adaln_plan.pairs.len() as i64, 6, spec.hidden as i64],
        sem,
    )?;
    let pairs_i32: Vec<i32> = adaln_plan.row_pairs[0]
        .iter()
        .map(|&v| i32::try_from(v).context("row_pair i32"))
        .collect::<Result<Vec<_>>>()?;
    let pairs_buf = dev.upload_i32(&pairs_i32, &[rows as i64], sem)?;
    let pos_ids: Vec<[f64; 3]> = if input.opts.transpose_rope_hw {
        input
            .position_ids
            .iter()
            .map(|&[t, h, w]| [t, w, h])
            .collect()
    } else {
        input.position_ids.to_vec()
    };
    let rot_data = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &pos_ids);
    let rot_buf = dev.upload_bf16(
        &rot_data,
        &[rows as i64, (6 * spec.rope_freq_dim) as i64],
        sem,
    )?;
    let w_bufs = stage_video_block_tensors(
        dev,
        &ckpt,
        lora_ckpt.as_ref(),
        (&spec, lora_rank, &prefix),
        None,
        &mut unaligned,
    )?;
    for b in &w_bufs {
        b.await_ready()?;
    }
    let scale_buf = if lora_rank > 0 {
        Some(dev.upload_f32(&[lora_scale], &[1], sem)?)
    } else {
        None
    };

    let mut args: Vec<&TpuBuffer> =
        Vec::with_capacity(4 + w_bufs.len() + usize::from(lora_rank > 0));
    args.push(&x_buf);
    args.push(&adaln_buf);
    args.push(&pairs_buf);
    args.push(&rot_buf);
    for b in &w_bufs[..10] {
        args.push(b);
    }
    if let Some(sb) = &scale_buf {
        args.push(sb);
        for b in &w_bufs[10..] {
            args.push(b);
        }
    }
    let out_buf = exec
        .execute(&args, &[rows * spec.hidden * 2])?
        .pop()
        .context("single block returned zero outputs")?;
    let output = out_buf.download_bf16()?;
    drop((
        out_buf, scale_buf, w_bufs, rot_buf, pairs_buf, adaln_buf, x_buf, exec,
    ));

    Ok(SingleBlockOutput {
        output,
        compiled_peak_bytes,
        active_block_bytes,
        ffn_chunk,
    })
}

/// Runs one compiled `lora_rank > 0` block executable twice at `lora_scale = 0.0` on identical base weights,
/// swapping only the 12 LoRA weight buffers between `base_layer` and `alt_lora_layer`.
#[cfg(test)]
pub(crate) fn run_single_video_block_zero_scale_pair(
    dev: &TpuDevice,
    transformer_dir: &Path,
    lora_path: &Path,
    (base_layer, alt_lora_layer): (usize, usize),
    input: &SingleBlockInput<'_>,
) -> Result<(Vec<bf16>, Vec<bf16>)> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let rows = input.token_tags.len();
    ensure!(
        rows > 0
            && input.x.len() == rows * spec.hidden
            && input.position_ids.len() == rows
            && input.timestep_indices.len() == rows
            && !input.timesteps.is_empty(),
        "zero-scale pair input shape mismatch"
    );
    let base_prefix = format!("transformer_blocks.{base_layer}");
    let alt_prefix = format!("transformer_blocks.{alt_lora_layer}");
    let prefix_dot = format!("{base_prefix}.");
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with(&prefix_dot) || n.starts_with("time_embedder.")
        })?;
    let (lora_ckpt, lora_rank, _) = open_lora_checkpoint(lora_path, &spec)?;
    ensure!(lora_rank > 0, "zero-scale pair requires lora_rank > 0");

    let row_ts = RowTimesteps {
        timesteps: input.timesteps.to_vec(),
        endpoints: Vec::new(),
        indices: input.timestep_indices.to_vec(),
    };
    let adaln_plan = AdalnPlan::from_tags(input.token_tags, &[row_ts])?;
    let mut unaligned = Vec::new();
    let adaln_table =
        compute_block_adaln_table_h3(dev, &spec, &ckpt, base_layer, &adaln_plan, &mut unaligned)?;

    let exec = dev.compile_mlir(&emit_h3_dit_block(&DitBlockHloSpec {
        rows,
        hidden: spec.hidden,
        heads: spec.heads,
        head_dim: spec.head_dim,
        ffn: spec.ffn,
        rotary_dim: 6 * spec.rope_freq_dim,
        head_chunk: default_video_head_chunk(rows, spec.heads),
        q_tile: default_video_q_tile(rows),
        k_tile: default_video_k_tile(rows),
        ffn_chunk: default_video_ffn_chunk(rows),
        repeat_ffn_input: false,
        lora_rank,
        mask_last_key_tile: false,
        adaln_pairs: adaln_plan.pairs.len(),
        norm_eps: spec.norm_eps,
        qk_norm_eps: spec.qk_norm_eps,
    })?)?;

    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_buf = dev.upload_bf16(input.x, &[rows as i64, spec.hidden as i64], sem)?;
    let adaln_buf = dev.upload_bf16(
        &adaln_table,
        &[adaln_plan.pairs.len() as i64, 6, spec.hidden as i64],
        sem,
    )?;
    let pairs_i32: Vec<i32> = adaln_plan.row_pairs[0]
        .iter()
        .map(|&v| i32::try_from(v).context("row_pair i32"))
        .collect::<Result<Vec<_>>>()?;
    let pairs_buf = dev.upload_i32(&pairs_i32, &[rows as i64], sem)?;
    let rot_data = rotary_rows(spec.rope_freq_dim, spec.rope_theta, input.position_ids);
    let rot_buf = dev.upload_bf16(
        &rot_data,
        &[rows as i64, (6 * spec.rope_freq_dim) as i64],
        sem,
    )?;
    let base_bufs = stage_video_block_tensors(
        dev,
        &ckpt,
        None,
        (&spec, 0, &base_prefix),
        None,
        &mut unaligned,
    )?;
    for b in &base_bufs {
        b.await_ready()?;
    }
    let scale_buf = dev.upload_f32(&[0.0f32], &[1], sem)?;
    let out_bytes = rows * spec.hidden * 2;

    let mut run_with_lora = |lora_prefix: &str| -> Result<Vec<bf16>> {
        let lora_bufs = stage_video_lora_tensors(
            dev,
            &lora_ckpt,
            (&spec, lora_rank, lora_prefix),
            None,
            &mut unaligned,
        )?;
        for b in &lora_bufs {
            b.await_ready()?;
        }
        let cap = 5 + base_bufs.len() + lora_bufs.len();
        let mut args: Vec<&TpuBuffer> = Vec::with_capacity(cap);
        args.push(&x_buf);
        args.push(&adaln_buf);
        args.push(&pairs_buf);
        args.push(&rot_buf);
        for b in &base_bufs {
            args.push(b);
        }
        args.push(&scale_buf);
        for b in &lora_bufs {
            args.push(b);
        }
        let out_buf = exec
            .execute(&args, &[out_bytes])?
            .pop()
            .context("zero-scale block returned zero outputs")?;
        let vals = out_buf.download_bf16()?;
        drop((out_buf, lora_bufs));
        Ok(vals)
    };

    let out_base_lora = run_with_lora(&base_prefix)?;
    let out_alt_lora = run_with_lora(&alt_prefix)?;
    drop((
        scale_buf, base_bufs, rot_buf, pairs_buf, adaln_buf, x_buf, exec,
    ));
    Ok((out_base_lora, out_alt_lora))
}

/// Runs `context_embedder` + 2 refiner blocks (with optional LoRA) + `final_norm` using shard-filtered open.
#[cfg(test)]
pub(crate) fn run_video_refiner_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    lora_path: Option<&Path>,
    raw_text: &[bf16],
    text_rows: usize,
    skip_refiner_blocks: bool,
) -> Result<Vec<bf16>> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with("context_embedder.") || n.starts_with("token_refiner.")
        })?;
    let (lora_ckpt, lora_rank, lora_scale) = match lora_path {
        Some(p) => {
            let (lc, r, s) = open_lora_checkpoint(p, &spec)?;
            (Some(lc), r, s)
        }
        None => (None, 0, 0.0),
    };
    let mut unaligned = Vec::new();
    let refiner = TpuVideoTextRefiner::load(
        dev,
        &spec,
        (&ckpt, lora_ckpt.as_ref()),
        (text_rows, lora_rank),
        dev.pinned_host_memory(),
        &mut unaligned,
    )?;
    let scale_buf = if lora_rank > 0 {
        Some(dev.upload_f32(&[lora_scale], &[1], HostSemantics::ImmutableOnlyDuringCall)?)
    } else {
        None
    };
    let out_buf = refiner.run(
        dev,
        (&ckpt, lora_ckpt.as_ref()),
        raw_text,
        scale_buf.as_ref(),
        skip_refiner_blocks,
    )?;
    let vals = out_buf.download_bf16()?;
    drop((out_buf, scale_buf, refiner));
    Ok(vals)
}

/// Runs F32 `HIGHEST` `proj_in` + `audio_proj_in` pack on TPU using shard-filtered open.
#[cfg(test)]
pub(crate) fn run_video_proj_in_pack_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    spec_hlo: &VideoProjInHloSpec,
    text: &[bf16],
    video_latents: &[f32],
    audio_latents: &[f32],
) -> Result<Vec<bf16>> {
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with("proj_in.") || n.starts_with("audio_proj_in.")
        })?;
    let exec = dev.compile_mlir(&emit_h3_video_proj_in_pack(spec_hlo)?)?;
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let d = spec_hlo.hidden;
    let pv = spec_hlo.video_patch_dim;
    let pa = spec_hlo.audio_dim;
    let v_rows = spec_hlo.condition_video_rows + spec_hlo.gen_video_rows;
    let total = spec_hlo.text_rows + v_rows + spec_hlo.audio_rows;
    let tb = dev.upload_bf16(text, &[spec_hlo.text_rows as i64, d as i64], sem)?;
    let vb = dev.upload_f32(video_latents, &[v_rows as i64, pv as i64], sem)?;
    let ab = dev.upload_f32(audio_latents, &[spec_hlo.audio_rows as i64, pa as i64], sem)?;
    let vw = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "proj_in.weight", &[d, pv])?,
        &[d as i64, pv as i64],
        sem,
    )?;
    let vbias = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "proj_in.bias", &[d])?,
        &[d as i64],
        sem,
    )?;
    let aw = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "audio_proj_in.weight", &[d, pa])?,
        &[d as i64, pa as i64],
        sem,
    )?;
    let abias = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "audio_proj_in.bias", &[d])?,
        &[d as i64],
        sem,
    )?;
    let out_buf = exec
        .execute(&[&tb, &vb, &ab, &vw, &vbias, &aw, &abias], &[total * d * 2])?
        .pop()
        .context("proj_in_pack returned zero outputs")?;
    let vals = out_buf.download_bf16()?;
    drop((out_buf, tb, vb, ab, vw, vbias, aw, abias, exec));
    Ok(vals)
}

/// Runs BF16 `norm_out` + dual F32 `HIGHEST` `proj_out` & `audio_proj_out` on TPU using shard-filtered open.
#[cfg(test)]
pub(crate) fn run_video_norm_out_heads_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    spec_hlo: &VideoNormOutHeadsHloSpec,
    x: &[bf16],
    timesteps: &[f32],
    row_timesteps: &[u32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with("time_embedder.")
                || n.starts_with("norm_out.")
                || n.starts_with("proj_out.")
                || n.starts_with("audio_proj_out.")
        })?;
    let time_embedder = load_time_embedder_h3(&ckpt, &spec)?;
    let x_time = adaln_input(&spec, &time_embedder, timesteps);
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_time_buf = dev.upload_bf16(
        &x_time,
        &[timesteps.len() as i64, spec.time_dim as i64],
        sem,
    )?;
    let mut unaligned = Vec::new();
    let norm_adaln = project_norm_out_adaln_h3(
        dev,
        &spec,
        &ckpt,
        &x_time_buf,
        timesteps.len(),
        &mut unaligned,
    )?;
    drop(x_time_buf);

    let exec = dev.compile_mlir(&emit_h3_video_norm_out_heads(spec_hlo)?)?;
    let d = spec_hlo.hidden;
    let pv = spec_hlo.video_patch_dim;
    let pa = spec_hlo.audio_dim;
    let xb = dev.upload_bf16(x, &[spec_hlo.rows as i64, d as i64], sem)?;
    let nw = dev.upload_bf16(
        &read_bf16_ckpt(&ckpt, "norm_out.norm.weight", &[d])?,
        &[d as i64],
        sem,
    )?;
    let na = dev.upload_bf16(&norm_adaln, &[timesteps.len() as i64, 2, d as i64], sem)?;
    let ts_i32: Vec<i32> = row_timesteps
        .iter()
        .map(|&v| i32::try_from(v).context("row_timestep i32"))
        .collect::<Result<Vec<_>>>()?;
    let tsb = dev.upload_i32(&ts_i32, &[spec_hlo.rows as i64], sem)?;
    let vw = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "proj_out.weight", &[pv, d])?,
        &[pv as i64, d as i64],
        sem,
    )?;
    let vb = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "proj_out.bias", &[pv])?,
        &[pv as i64],
        sem,
    )?;
    let aw = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "audio_proj_out.weight", &[pa, d])?,
        &[pa as i64, d as i64],
        sem,
    )?;
    let ab = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "audio_proj_out.bias", &[pa])?,
        &[pa as i64],
        sem,
    )?;

    let mut outs = exec.execute(
        &[&xb, &nw, &na, &tsb, &vw, &vb, &aw, &ab],
        &[
            spec_hlo.gen_video_rows * pv * 4,
            spec_hlo.audio_rows * pa * 4,
        ],
    )?;
    let a_buf = outs.pop().context("missing audio output")?;
    let v_buf = outs.pop().context("missing video output")?;
    let v_vel = v_buf.download_f32()?;
    let a_vel = a_buf.download_f32()?;
    drop((v_buf, a_buf, xb, nw, na, tsb, vw, vb, aw, ab, exec));
    Ok((v_vel, a_vel))
}
