use super::*;

/// Computes exact runtime weight bytes of one 3D Video VAE decoder transformer block
/// (`norm1`, `norm2`, `scale1`, `scale2` in F32; attention and FFN linears/biases in BF16).
pub fn video_vae_block_runtime_bytes(spec: &VaeSpec) -> u64 {
    let d = spec.dim as u64;
    let f = spec.ffn as u64;
    let f32_bytes = 4 * d * 4;
    let bf16_elems = 4 * d * d + 4 * d + 2 * f * d + 2 * f + d * f + d;
    f32_bytes + bf16_elems * 2
}

/// Computes exact runtime weight bytes of fixed Video VAE heads + 3D RoPE table.
pub fn video_vae_fixed_runtime_bytes(spec: &VaeSpec, tokens: usize) -> u64 {
    let c = spec.latent_channels as u64;
    let d = spec.dim as u64;
    let pw = spec.patch_width() as u64;
    let regs = spec.registers as u64;
    let f32_bytes = 2 * d * 4;
    let bf16_elems =
        c * c + c + d * c + d + regs * d + pw * d + pw + (tokens as u64) * (spec.rope_dims as u64);
    f32_bytes + bf16_elems * 2
}

pub(super) fn video_vae_pre_weight_bytes(spec: &VaeSpec) -> Result<u64> {
    let c = spec.latent_channels as u64;
    let d = spec.dim as u64;
    let regs = spec.registers as u64;
    let elems = c
        .checked_mul(c)
        .and_then(|v| v.checked_add(c))
        .and_then(|v| d.checked_mul(c).and_then(|dc| v.checked_add(dc)))
        .and_then(|v| v.checked_add(d))
        .and_then(|v| regs.checked_mul(d).and_then(|rd| v.checked_add(rd)))
        .context("video VAE pre weight elements overflow")?;
    elems
        .checked_mul(2)
        .context("video VAE pre weight bytes overflow")
}

pub(super) fn video_vae_post_weight_bytes(spec: &VaeSpec, patch_w: usize) -> Result<u64> {
    let d = spec.dim as u64;
    let pw = patch_w as u64;
    let f32_bytes = d
        .checked_mul(8)
        .context("video VAE post F32 weight bytes overflow")?;
    let bf16_bytes = pw
        .checked_mul(d)
        .and_then(|v| v.checked_add(pw))
        .and_then(|v| v.checked_mul(2))
        .context("video VAE post BF16 weight bytes overflow")?;
    f32_bytes
        .checked_add(bf16_bytes)
        .context("video VAE post weight bytes overflow")
}

pub(super) struct VideoVaeExecutablePeaks {
    pub(super) pre_peak_bytes: u64,
    pub(super) pre_weight_bytes: u64,
    pub(super) block_peak_bytes: u64,
    pub(super) block_weight_bytes: u64,
    pub(super) post_peak_bytes: u64,
    pub(super) post_weight_bytes: u64,
}

pub(super) fn build_video_vae_footprint(
    layers: usize,
    fixed_bytes: u64,
    live_act_hbm_bytes: u64,
    peaks: &VideoVaeExecutablePeaks,
) -> Result<ModelFootprint> {
    let exec_non_weight = peaks
        .block_peak_bytes
        .saturating_sub(peaks.block_weight_bytes)
        .max(peaks.pre_peak_bytes.saturating_sub(peaks.pre_weight_bytes))
        .max(
            peaks
                .post_peak_bytes
                .saturating_sub(peaks.post_weight_bytes),
        );
    let compiled_peak = peaks
        .block_weight_bytes
        .checked_add(exec_non_weight)
        .context("video VAE effective compiled peak overflow")?;
    let persistent_hbm_bytes = fixed_bytes
        .checked_add(live_act_hbm_bytes)
        .context("video VAE persistent HBM bytes overflow")?;
    Ok(ModelFootprint {
        persistent_hbm_bytes,
        compiled_block_peak_bytes: compiled_peak,
        compiled_block_weight_arg_bytes: peaks.block_weight_bytes,
        block_weight_bytes: vec![peaks.block_weight_bytes; layers],
    })
}

#[cfg(test)]
pub(super) fn hbm_limit_for_usable(target_usable: u64, baseline: u64, max_limit: u64) -> u64 {
    let usable = |lim: u64| {
        let reserve = (lim / 16).max(512 * MIB);
        lim.saturating_sub(baseline).saturating_sub(reserve)
    };
    let need = target_usable.saturating_add(baseline);
    let mut limit = if need.saturating_add(512 * MIB) <= 8 * GIB {
        need.saturating_add(512 * MIB)
    } else {
        need.saturating_mul(16).div_ceil(15)
    };
    while limit < max_limit && usable(limit) < target_usable {
        limit = limit.saturating_add(1);
    }
    while limit > 0 && usable(limit - 1) >= target_usable {
        limit -= 1;
    }
    limit.min(max_limit)
}

pub(super) fn select_qtiled_params(batch: usize, tokens: usize, heads: usize) -> (usize, usize) {
    let mut q_tile = 256usize.min(tokens.saturating_sub(1));
    while q_tile >= MIN_Q_TILE * 2
        && batch
            .saturating_mul(tokens)
            .saturating_mul(4)
            .saturating_mul(q_tile)
            > MAX_VMEM_SCORE_TILE_BYTES
    {
        q_tile /= 2;
    }
    let head_chunk = if heads.is_multiple_of(2)
        && batch
            .saturating_mul(2)
            .saturating_mul(tokens)
            .saturating_mul(4)
            .saturating_mul(q_tile)
            <= MAX_VMEM_SCORE_TILE_BYTES
    {
        2
    } else {
        1
    };
    (head_chunk, q_tile)
}

pub(super) fn estimated_block_workspace_bytes(
    spec: &VaeSpec,
    batch: usize,
    tokens: usize,
    qtiled: bool,
) -> u64 {
    let b = batch as u64;
    let t = tokens as u64;
    let d = spec.dim as u64;
    let h = spec.heads as u64;
    let f = spec.ffn as u64;
    // x F32 + QKV BF16 + FFN up/act BF16 + attention scores.
    let per_tok = d
        .checked_mul(10)
        .and_then(|v| f.checked_mul(6).and_then(|ff| v.checked_add(ff)));
    let base = per_tok.and_then(|pt| b.checked_mul(t)?.checked_mul(pt));
    let attn = if qtiled {
        (MAX_VMEM_SCORE_TILE_BYTES as u64).checked_mul(2)
    } else {
        // Direct [B, heads, tok, tok] F32 + BF16.
        b.checked_mul(h)
            .and_then(|v| v.checked_mul(t))
            .and_then(|v| v.checked_mul(t))
            .and_then(|v| v.checked_mul(6))
    };
    base.and_then(|bs| attn.and_then(|at| bs.checked_add(at)))
        .and_then(|v| v.checked_add(128 * MIB))
        .unwrap_or(u64::MAX)
}

/// Derives tile batch size in `1..=tile_count` minimizing iteration count (`ceil(tile_count / b)`)
/// under both VMEM score-tile legality (`b * tokens * 4 * MIN_Q_TILE <= MAX_VMEM_SCORE_TILE_BYTES`
/// when Q-tiled with `tokens > 256`, or direct attention workspace when `tokens <= 256`) and
/// continuous transient HBM workspace budget (`<= usable_hbm / 12` and fitting
/// `total_weight_bytes + ws <= usable_hbm`).
pub(super) fn select_tile_batch(
    spec: &VaeSpec,
    tile_count: usize,
    usable_hbm: u64,
    total_weight_bytes: u64,
    tokens: usize,
    qtiled: bool,
) -> usize {
    let effective_qtiled = qtiled && tokens > 256;
    let vmem_cap = if effective_qtiled {
        let denom = tokens
            .checked_mul(4)
            .and_then(|v| v.checked_mul(MIN_Q_TILE))
            .unwrap_or(usize::MAX)
            .max(1);
        (MAX_VMEM_SCORE_TILE_BYTES / denom).max(1)
    } else {
        tile_count.max(1)
    };
    let max_b = tile_count.min(vmem_cap).max(1);
    let ws_budget = usable_hbm / 12;
    let mut best_b = 1usize;
    let mut best_iters = tile_count;
    for b in (1..=max_b).rev() {
        let iters = tile_count.div_ceil(b);
        let ws = estimated_block_workspace_bytes(spec, b, tokens, effective_qtiled);
        let fits_all = ws <= ws_budget
            && total_weight_bytes
                .checked_add(ws)
                .is_some_and(|sum| sum <= usable_hbm);
        if fits_all && (iters < best_iters || (iters == best_iters && b < best_b)) {
            best_b = b;
            best_iters = iters;
        }
    }
    best_b
}

/// Builds 3D partial RoPE `[tokens, rope_dims]` BF16 (`[0..half] = cos`, `[half..rope_dims] = sin`)
/// for `(tile_lf, tile_lh, tile_lw)` patches followed by `registers + 1` zero-position suffix tokens.
pub(super) fn vae_3d_rotary_table(
    spec: &VaeSpec,
    (lf, lh, lw): (usize, usize, usize),
) -> Result<Vec<bf16>> {
    #[cfg(not(test))]
    {
        vae_3d_rotary_table_inner(spec, (lf, lh, lw))
    }
    #[cfg(test)]
    {
        vae_3d_rotary_table_with_transpose(spec, (lf, lh, lw), false)
    }
}

#[cfg(test)]
pub(super) fn vae_3d_rotary_table_with_transpose(
    spec: &VaeSpec,
    (lf, lh, lw): (usize, usize, usize),
    transpose_hw: bool,
) -> Result<Vec<bf16>> {
    vae_3d_rotary_table_inner(spec, (lf, lh, lw), transpose_hw)
}

fn vae_3d_rotary_table_inner(
    spec: &VaeSpec,
    (lf, lh, lw): (usize, usize, usize),
    #[cfg(test)] transpose_hw: bool,
) -> Result<Vec<bf16>> {
    ensure!(
        spec.rope_dims > 0 && spec.rope_dims.is_multiple_of(6),
        "3D video VAE rope_dims {} must be positive multiple of 6",
        spec.rope_dims
    );
    let half = spec.rope_dims / 2;
    let per_axis = half / 3;
    let inv_freq: Vec<f64> = (0..per_axis)
        .map(|k| 1.0 / (spec.rope_theta as f64).powf((k * 6) as f64 / spec.rope_dims as f64))
        .collect();
    let patches = lf
        .checked_mul(lh)
        .and_then(|n| n.checked_mul(lw))
        .context("3D RoPE patch count overflow")?;
    let tokens = patches
        .checked_add(spec.registers)
        .and_then(|n| n.checked_add(1))
        .context("3D RoPE token count overflow")?;
    let table_len = tokens
        .checked_mul(spec.rope_dims)
        .context("3D RoPE table length overflow")?;
    let mut table = vec![bf16::ZERO; table_len];
    let two_pi = 2.0 * std::f64::consts::PI;

    for lt in 0..lf {
        let pt = 2.0 * (lt as f64 + 0.5) / lf as f64 - 1.0;
        for ly in 0..lh {
            let py = 2.0 * (ly as f64 + 0.5) / lh as f64 - 1.0;
            for lx in 0..lw {
                let px = 2.0 * (lx as f64 + 0.5) / lw as f64 - 1.0;
                #[cfg(not(test))]
                let coords = [pt, py, px];
                #[cfg(test)]
                let coords = if transpose_hw {
                    [pt, px, py]
                } else {
                    [pt, py, px]
                };
                let tok = (lt * lh + ly) * lw + lx;
                let row = &mut table[tok * spec.rope_dims..(tok + 1) * spec.rope_dims];
                for (axis, &pos) in coords.iter().enumerate() {
                    for (k, &freq) in inv_freq.iter().enumerate() {
                        let angle = (two_pi * pos * freq) as f32;
                        let col = axis * per_axis + k;
                        row[col] = bf16::from_f32(angle.cos());
                        row[half + col] = bf16::from_f32(angle.sin());
                    }
                }
            }
        }
    }
    for tok in patches..tokens {
        let row = &mut table[tok * spec.rope_dims..(tok + 1) * spec.rope_dims];
        for col in 0..half {
            row[col] = bf16::ONE;
            row[half + col] = bf16::ZERO;
        }
    }
    Ok(table)
}
