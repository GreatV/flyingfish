//! Qwen3-VL vision encoder and deepstack mergers on TPU (`model.visual.*`, published BF16).

use super::{
    TpuBuffer, TpuDevice, TpuExecutable,
    dit_block::read_bf16_ckpt,
    hlo::{
        Qwen3VlVisionBlockHloSpec, Qwen3VlVisionMergerHloSpec, emit_bf16_biased_linear_add,
        emit_qwen3_vl_vision_block, emit_qwen3_vl_vision_merger,
    },
    pjrt::HostSemantics,
};
use crate::{
    checkpoint::MappedCheckpoint,
    model_spec::{Architecture, ModelSpec, VisionConfig},
    vision_input::{ImageGrid, VisionPositions},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::Serialize;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    path::Path,
    time::Instant,
};

const VISION_LN_EPS: f32 = 1e-6;
const VISION_ROPE_THETA: f32 = 10_000.0;
const VISION_Q_TILE_THRESHOLD: usize = 1024;
const VISION_Q_TILE: usize = 256;

/// Optional overrides for discriminating vision tower gate controls.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct VisionOptions {
    /// Shifts deepstack tap indices by +1 (`[8, 16, 24] -> [9, 17, 25]`).
    pub shift_deepstack_taps: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct VisionReport {
    pub image_count: usize,
    pub patch_rows: usize,
    pub merged_tokens: usize,
    pub load_ms: f64,
    pub compile_ms: f64,
    pub exec_ms: f64,
    pub hbm_before_bytes: i64,
    pub hbm_after_drop_bytes: i64,
    pub elapsed_ms: f64,
}

pub struct VisionOutput {
    pub merged: Vec<bf16>,
    pub deepstack: Vec<Vec<bf16>>,
}

struct VisionBlockWeights {
    norm1_w: TpuBuffer,
    norm1_b: TpuBuffer,
    wqkv: TpuBuffer,
    bqkv: TpuBuffer,
    wproj: TpuBuffer,
    bproj: TpuBuffer,
    norm2_w: TpuBuffer,
    norm2_b: TpuBuffer,
    wfc1: TpuBuffer,
    bfc1: TpuBuffer,
    wfc2: TpuBuffer,
    bfc2: TpuBuffer,
}

struct VisionMergerWeights {
    norm_w: TpuBuffer,
    norm_b: TpuBuffer,
    wfc1: TpuBuffer,
    bfc1: TpuBuffer,
    wfc2: TpuBuffer,
    bfc2: TpuBuffer,
}

struct VisionExecSet {
    patch_pos: TpuExecutable,
    block: TpuExecutable,
    main_merger: TpuExecutable,
    deepstack_merger: TpuExecutable,
}

/// Resident HBM Qwen3-VL vision tower (`1.191 GB` BF16; fits HBM on both `v5e1` and `v6e1`).
pub struct TpuVisionTower {
    architecture: Architecture,
    vision: VisionConfig,
    patch_dim: usize,
    pos_embed_host: Vec<bf16>,
    patch_w: TpuBuffer,
    patch_b: TpuBuffer,
    blocks: Vec<VisionBlockWeights>,
    merger: VisionMergerWeights,
    deepstack_mergers: Vec<VisionMergerWeights>,
    exec_cache: BTreeMap<usize, VisionExecSet>,
    load_ms: f64,
}

impl TpuVisionTower {
    /// Opens `model.visual.*` shards under `<model>/text_encoder` and uploads all 351 BF16 weights to HBM.
    pub fn load(dev: &TpuDevice, model: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let text_dir = model.join("text_encoder");
        let spec = ModelSpec::read(&text_dir)?;
        ensure!(
            spec.architecture == Architecture::Qwen3Vl,
            "TPU vision tower requires Qwen3-VL architecture, got {:?}",
            spec.architecture
        );
        let vision = spec
            .vision
            .clone()
            .context("Qwen3-VL vision configuration missing")?;
        vision.validate(spec.architecture)?;
        let hidden = vision.hidden as usize;
        let inter = vision.intermediate as usize;
        let out_hidden = vision.output as usize;
        let merge = vision.merge as usize;
        let merged_dim = hidden * merge * merge;
        let patch_dim = vision.patch_elements(spec.architecture)?;
        let pos_rows = (vision.position_side as usize) * (vision.position_side as usize);

        let ckpt = MappedCheckpoint::open_component_shards(&text_dir, "model", |name| {
            name.starts_with("model.visual.")
        })?;
        let sem = HostSemantics::ImmutableOnlyDuringCall;

        let upload_bf16 =
            |name: &str, file_shape: &[usize], tpu_dims: &[i64]| -> Result<TpuBuffer> {
                let vals = read_bf16_ckpt(&ckpt, name, file_shape)?;
                dev.upload_bf16(&vals, tpu_dims, sem)
            };

        let patch_w = upload_bf16(
            "model.visual.patch_embed.proj.weight",
            &[
                hidden,
                vision.channels as usize,
                vision.temporal_patch as usize,
                vision.patch as usize,
                vision.patch as usize,
            ],
            &[hidden as i64, patch_dim as i64],
        )?;
        let patch_b = upload_bf16(
            "model.visual.patch_embed.proj.bias",
            &[hidden],
            &[hidden as i64],
        )?;
        let pos_embed_host =
            read_bf16_ckpt(&ckpt, "model.visual.pos_embed.weight", &[pos_rows, hidden])?;

        let mut blocks = Vec::with_capacity(vision.depth as usize);
        for i in 0..vision.depth {
            let p = format!("model.visual.blocks.{i}");
            blocks.push(VisionBlockWeights {
                norm1_w: upload_bf16(&format!("{p}.norm1.weight"), &[hidden], &[hidden as i64])?,
                norm1_b: upload_bf16(&format!("{p}.norm1.bias"), &[hidden], &[hidden as i64])?,
                wqkv: upload_bf16(
                    &format!("{p}.attn.qkv.weight"),
                    &[3 * hidden, hidden],
                    &[(3 * hidden) as i64, hidden as i64],
                )?,
                bqkv: upload_bf16(
                    &format!("{p}.attn.qkv.bias"),
                    &[3 * hidden],
                    &[(3 * hidden) as i64],
                )?,
                wproj: upload_bf16(
                    &format!("{p}.attn.proj.weight"),
                    &[hidden, hidden],
                    &[hidden as i64, hidden as i64],
                )?,
                bproj: upload_bf16(&format!("{p}.attn.proj.bias"), &[hidden], &[hidden as i64])?,
                norm2_w: upload_bf16(&format!("{p}.norm2.weight"), &[hidden], &[hidden as i64])?,
                norm2_b: upload_bf16(&format!("{p}.norm2.bias"), &[hidden], &[hidden as i64])?,
                wfc1: upload_bf16(
                    &format!("{p}.mlp.linear_fc1.weight"),
                    &[inter, hidden],
                    &[inter as i64, hidden as i64],
                )?,
                bfc1: upload_bf16(
                    &format!("{p}.mlp.linear_fc1.bias"),
                    &[inter],
                    &[inter as i64],
                )?,
                wfc2: upload_bf16(
                    &format!("{p}.mlp.linear_fc2.weight"),
                    &[hidden, inter],
                    &[hidden as i64, inter as i64],
                )?,
                bfc2: upload_bf16(
                    &format!("{p}.mlp.linear_fc2.bias"),
                    &[hidden],
                    &[hidden as i64],
                )?,
            });
        }

        let load_merger = |prefix: &str, norm_dim: usize| -> Result<VisionMergerWeights> {
            Ok(VisionMergerWeights {
                norm_w: upload_bf16(
                    &format!("{prefix}.norm.weight"),
                    &[norm_dim],
                    &[norm_dim as i64],
                )?,
                norm_b: upload_bf16(
                    &format!("{prefix}.norm.bias"),
                    &[norm_dim],
                    &[norm_dim as i64],
                )?,
                wfc1: upload_bf16(
                    &format!("{prefix}.linear_fc1.weight"),
                    &[merged_dim, merged_dim],
                    &[merged_dim as i64, merged_dim as i64],
                )?,
                bfc1: upload_bf16(
                    &format!("{prefix}.linear_fc1.bias"),
                    &[merged_dim],
                    &[merged_dim as i64],
                )?,
                wfc2: upload_bf16(
                    &format!("{prefix}.linear_fc2.weight"),
                    &[out_hidden, merged_dim],
                    &[out_hidden as i64, merged_dim as i64],
                )?,
                bfc2: upload_bf16(
                    &format!("{prefix}.linear_fc2.bias"),
                    &[out_hidden],
                    &[out_hidden as i64],
                )?,
            })
        };

        let merger = load_merger("model.visual.merger", hidden)?;
        let mut deepstack_mergers = Vec::with_capacity(vision.deepstack.len());
        for k in 0..vision.deepstack.len() {
            deepstack_mergers.push(load_merger(
                &format!("model.visual.deepstack_merger_list.{k}"),
                merged_dim,
            )?);
        }

        Ok(Self {
            architecture: spec.architecture,
            vision,
            patch_dim,
            pos_embed_host,
            patch_w,
            patch_b,
            blocks,
            merger,
            deepstack_mergers,
            exec_cache: BTreeMap::new(),
            load_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    /// Encodes one or more packed reference images independently (no cross-image attention in Qwen3-VL)
    /// and concatenates merged tokens and per-tap deepstack features in image order.
    pub fn encode(
        &mut self,
        dev: &TpuDevice,
        grids: &[ImageGrid],
        pixel_values_f32: &[f32],
    ) -> Result<(VisionOutput, VisionReport)> {
        let deepstack_taps: Vec<usize> = self
            .vision
            .deepstack
            .iter()
            .map(|&idx| {
                let tap = idx as usize;
                ensure!(
                    tap < self.blocks.len(),
                    "deepstack tap {tap} out of range ({})",
                    self.blocks.len()
                );
                Ok(tap)
            })
            .collect::<Result<Vec<_>>>()?;
        self.encode_with_taps(dev, grids, pixel_values_f32, &deepstack_taps)
    }

    #[cfg(test)]
    pub(crate) fn encode_with_controls(
        &mut self,
        dev: &TpuDevice,
        grids: &[ImageGrid],
        pixel_values_f32: &[f32],
        opts: &VisionOptions,
    ) -> Result<(VisionOutput, VisionReport)> {
        let deepstack_taps: Vec<usize> = self
            .vision
            .deepstack
            .iter()
            .map(|&idx| {
                let tap = if opts.shift_deepstack_taps {
                    idx as usize + 1
                } else {
                    idx as usize
                };
                ensure!(
                    tap < self.blocks.len(),
                    "deepstack tap {tap} out of range ({})",
                    self.blocks.len()
                );
                Ok(tap)
            })
            .collect::<Result<Vec<_>>>()?;
        self.encode_with_taps(dev, grids, pixel_values_f32, &deepstack_taps)
    }

    fn encode_with_taps(
        &mut self,
        dev: &TpuDevice,
        grids: &[ImageGrid],
        pixel_values_f32: &[f32],
        deepstack_taps: &[usize],
    ) -> Result<(VisionOutput, VisionReport)> {
        ensure!(!grids.is_empty(), "vision tower requires at least one grid");
        let t0 = Instant::now();
        let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;

        let hidden = self.vision.hidden as usize;
        let heads = self.vision.heads as usize;
        let head_dim = hidden / heads;
        let merge = self.vision.merge as usize;
        let merge_sq = merge * merge;
        let out_hidden = self.vision.output as usize;
        let mut total_patches = 0usize;
        for g in grids {
            total_patches = total_patches
                .checked_add(g.patch_rows()?)
                .context("vision total patches overflow")?;
        }
        ensure!(
            pixel_values_f32.len() == total_patches * self.patch_dim,
            "vision pixel_values len {} != {} * {}",
            pixel_values_f32.len(),
            total_patches,
            self.patch_dim
        );
        ensure!(
            pixel_values_f32.iter().all(|v| v.is_finite()),
            "vision pixel_values contains non-finite value"
        );

        let total_merged = total_patches / merge_sq;
        let mut all_merged = Vec::with_capacity(total_merged * out_hidden);
        let mut all_deepstack: Vec<Vec<bf16>> = (0..self.deepstack_mergers.len())
            .map(|_| Vec::with_capacity(total_merged * out_hidden))
            .collect();

        let mut compile_ms = 0.0f64;
        let mut exec_ms = 0.0f64;
        let mut patch_cursor = 0usize;
        let sem = HostSemantics::ImmutableOnlyDuringCall;

        for &grid in grids {
            let rows = grid.patch_rows()?;
            ensure!(
                rows.is_multiple_of(merge_sq),
                "vision grid {}x{} not divisible by merge^2={merge_sq}",
                grid.h,
                grid.w
            );
            let merged_rows = rows / merge_sq;
            let slice_f32 = &pixel_values_f32
                [patch_cursor * self.patch_dim..(patch_cursor + rows) * self.patch_dim];
            patch_cursor += rows;

            // Compile and cache executables per distinct per-image patch count.
            if let Entry::Vacant(slot) = self.exec_cache.entry(rows) {
                let tc = Instant::now();
                let q_tile = if rows > VISION_Q_TILE_THRESHOLD {
                    VISION_Q_TILE
                } else {
                    0
                };
                let head_chunk = if rows <= VISION_Q_TILE_THRESHOLD {
                    4
                } else {
                    2
                };
                let patch_pos =
                    dev.compile_mlir(&emit_bf16_biased_linear_add(rows, self.patch_dim, hidden)?)?;
                let block =
                    dev.compile_mlir(&emit_qwen3_vl_vision_block(&Qwen3VlVisionBlockHloSpec {
                        rows,
                        hidden,
                        heads,
                        head_dim,
                        intermediate: self.vision.intermediate as usize,
                        head_chunk,
                        q_tile,
                        ln_eps: VISION_LN_EPS,
                    })?)?;
                let main_merger =
                    dev.compile_mlir(&emit_qwen3_vl_vision_merger(&Qwen3VlVisionMergerHloSpec {
                        patch_rows: rows,
                        hidden,
                        merge,
                        out_hidden,
                        ln_eps: VISION_LN_EPS,
                        postshuffle_norm: false,
                    })?)?;
                let deepstack_merger =
                    dev.compile_mlir(&emit_qwen3_vl_vision_merger(&Qwen3VlVisionMergerHloSpec {
                        patch_rows: rows,
                        hidden,
                        merge,
                        out_hidden,
                        ln_eps: VISION_LN_EPS,
                        postshuffle_norm: true,
                    })?)?;
                compile_ms += tc.elapsed().as_secs_f64() * 1e3;
                slot.insert(VisionExecSet {
                    patch_pos,
                    block,
                    main_merger,
                    deepstack_merger,
                });
            }
            let execs = self
                .exec_cache
                .get(&rows)
                .context("vision exec set missing from cache")?;

            let te = Instant::now();
            let vis_pos = VisionPositions::new(&self.vision, self.architecture, &[grid], rows)?;
            let pos_embeds = bilinear_pos_embed_bf16(&self.pos_embed_host, &vis_pos, hidden);
            let rotary_f32 = vision_2d_rotary_table_f32(&vis_pos, head_dim, VISION_ROPE_THETA)?;
            let patches_bf16: Vec<bf16> = slice_f32.iter().map(|&v| bf16::from_f32(v)).collect();

            let patches_buf =
                dev.upload_bf16(&patches_bf16, &[rows as i64, self.patch_dim as i64], sem)?;
            let pos_buf = dev.upload_bf16(&pos_embeds, &[rows as i64, hidden as i64], sem)?;
            let rotary_buf = dev.upload_f32(&rotary_f32, &[rows as i64, head_dim as i64], sem)?;

            let hidden_bytes = rows * hidden * 2;
            let merged_bytes = merged_rows * out_hidden * 2;
            let mut x = execs
                .patch_pos
                .execute(
                    &[&patches_buf, &self.patch_w, &self.patch_b, &pos_buf],
                    &[hidden_bytes],
                )?
                .pop()
                .context("vision patch_pos returned zero outputs")?;
            drop((patches_buf, pos_buf));

            let mut tap_bufs: Vec<Option<TpuBuffer>> =
                (0..self.deepstack_mergers.len()).map(|_| None).collect();

            for (layer_idx, blk) in self.blocks.iter().enumerate() {
                let mut outs = execs.block.execute(
                    &[
                        &x,
                        &rotary_buf,
                        &blk.norm1_w,
                        &blk.norm1_b,
                        &blk.wqkv,
                        &blk.bqkv,
                        &blk.wproj,
                        &blk.bproj,
                        &blk.norm2_w,
                        &blk.norm2_b,
                        &blk.wfc1,
                        &blk.bfc1,
                        &blk.wfc2,
                        &blk.bfc2,
                    ],
                    &[hidden_bytes],
                )?;
                x = outs.pop().context("vision block returned zero outputs")?;
                if let Some(ds_k) = deepstack_taps.iter().position(|&t| t == layer_idx) {
                    let dm = &self.deepstack_mergers[ds_k];
                    let ds_out = execs
                        .deepstack_merger
                        .execute(
                            &[
                                &x, &dm.norm_w, &dm.norm_b, &dm.wfc1, &dm.bfc1, &dm.wfc2, &dm.bfc2,
                            ],
                            &[merged_bytes],
                        )?
                        .pop()
                        .context("vision deepstack merger returned zero outputs")?;
                    tap_bufs[ds_k] = Some(ds_out);
                }
            }

            let merged_buf = execs
                .main_merger
                .execute(
                    &[
                        &x,
                        &self.merger.norm_w,
                        &self.merger.norm_b,
                        &self.merger.wfc1,
                        &self.merger.bfc1,
                        &self.merger.wfc2,
                        &self.merger.bfc2,
                    ],
                    &[merged_bytes],
                )?
                .pop()
                .context("vision main merger returned zero outputs")?;
            drop((x, rotary_buf));

            let merged_host = merged_buf.download_bf16()?;
            drop(merged_buf);
            ensure!(
                merged_host.iter().all(|v| v.is_finite()),
                "vision merged output contains non-finite value"
            );
            all_merged.extend_from_slice(&merged_host);

            for (k, slot) in tap_bufs.into_iter().enumerate() {
                let buf = slot.with_context(|| format!("missing deepstack tap {k}"))?;
                let host = buf.download_bf16()?;
                drop(buf);
                ensure!(
                    host.iter().all(|v| v.is_finite()),
                    "vision deepstack[{k}] output contains non-finite value"
                );
                all_deepstack[k].extend_from_slice(&host);
            }
            exec_ms += te.elapsed().as_secs_f64() * 1e3;
        }

        let hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
        Ok((
            VisionOutput {
                merged: all_merged,
                deepstack: all_deepstack,
            },
            VisionReport {
                image_count: grids.len(),
                patch_rows: total_patches,
                merged_tokens: total_merged,
                load_ms: self.load_ms,
                compile_ms,
                exec_ms,
                hbm_before_bytes,
                hbm_after_drop_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            },
        ))
    }
}

/// One-shot Qwen3-VL vision encoder run on an open [`TpuDevice`].
pub fn run_vision_tower_with_device(
    dev: &TpuDevice,
    model: &Path,
    grids: &[ImageGrid],
    pixel_values_f32: &[f32],
) -> Result<(VisionOutput, VisionReport)> {
    let mut tower = TpuVisionTower::load(dev, model)?;
    tower.encode(dev, grids, pixel_values_f32)
}

/// Bilinearly interpolates the learned `[side * side, hidden]` `pos_embed` table to each patch in F32, then casts to BF16.
pub(crate) fn bilinear_pos_embed_bf16(
    pos_table: &[bf16],
    vis_pos: &VisionPositions,
    hidden: usize,
) -> Vec<bf16> {
    let rows = vis_pos.coordinates.len();
    let mut out = vec![bf16::ZERO; rows * hidden];
    for row in 0..rows {
        let i0 = vis_pos.bilinear_indices[0][row] as usize * hidden;
        let i1 = vis_pos.bilinear_indices[1][row] as usize * hidden;
        let i2 = vis_pos.bilinear_indices[2][row] as usize * hidden;
        let i3 = vis_pos.bilinear_indices[3][row] as usize * hidden;
        let w0 = vis_pos.bilinear_weights[0][row];
        let w1 = vis_pos.bilinear_weights[1][row];
        let w2 = vis_pos.bilinear_weights[2][row];
        let w3 = vis_pos.bilinear_weights[3][row];
        let dst = &mut out[row * hidden..(row + 1) * hidden];
        for (c, slot) in dst.iter_mut().enumerate() {
            let v = pos_table[i0 + c].to_f32() * w0
                + pos_table[i1 + c].to_f32() * w1
                + pos_table[i2 + c].to_f32() * w2
                + pos_table[i3 + c].to_f32() * w3;
            *slot = bf16::from_f32(v);
        }
    }
    out
}

/// Qwen3-VL axial 2D vision RoPE table `[rows, head_dim]` F32: `[cos_h(D/4), cos_w(D/4), sin_h(D/4), sin_w(D/4)]`.
pub(crate) fn vision_2d_rotary_table_f32(
    vis_pos: &VisionPositions,
    head_dim: usize,
    theta: f32,
) -> Result<Vec<f32>> {
    ensure!(
        head_dim > 0 && head_dim.is_multiple_of(4),
        "vision head_dim {head_dim} must be divisible by 4"
    );
    let spatial_dim = head_dim / 2;
    let freqs_per_axis = spatial_dim / 2;
    let inv_freq: Vec<f32> = (0..freqs_per_axis)
        .map(|k| 1.0f32 / theta.powf((2 * k) as f32 / spatial_dim as f32))
        .collect();
    let mut table = Vec::with_capacity(vis_pos.coordinates.len() * head_dim);
    for &[y, x] in &vis_pos.coordinates {
        let yf = y as f32;
        let xf = x as f32;
        for &f in &inv_freq {
            table.push((yf * f).cos());
        }
        for &f in &inv_freq {
            table.push((xf * f).cos());
        }
        for &f in &inv_freq {
            table.push((yf * f).sin());
        }
        for &f in &inv_freq {
            table.push((xf * f).sin());
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vision_config() -> VisionConfig {
        VisionConfig {
            depth: 27,
            hidden: 1152,
            heads: 16,
            intermediate: 4304,
            channels: 3,
            patch: 16,
            temporal_patch: 2,
            merge: 2,
            output: 5120,
            position_side: 48,
            image_token: 151655,
            video_token: 151656,
            start_token: 151652,
            end_token: 151653,
            minicpm: None,
            axial: None,
            deepstack: vec![8, 16, 24],
            mrope_section: Some([24, 20, 20]),
            unified: None,
        }
    }

    #[test]
    fn vision_rope_and_bilinear_pos_embed_match_merge_block_order() -> Result<()> {
        let cfg = test_vision_config();
        let grid = ImageGrid { t: 1, h: 4, w: 6 };
        let vis_pos = VisionPositions::new(&cfg, Architecture::Qwen3Vl, &[grid], 24)?;
        let rope = vision_2d_rotary_table_f32(&vis_pos, 72, VISION_ROPE_THETA)?;
        assert_eq!(rope.len(), 24 * 72);
        // Patch 0 is at (y=0, x=0): cos=1, sin=0 across all 36 pairs.
        assert!(rope[..36].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(rope[36..72].iter().all(|&v| v.abs() < 1e-6));
        // Merge block (0, 0) visits (0,0), (0,1), (1,0), (1,1): row 1 has y=0, x=1 so cos_h=1, sin_w[0]=sin(1).
        let row1 = &rope[72..144];
        assert!((row1[0] - 1.0).abs() < 1e-6);
        assert!((row1[18] - 1.0f32.cos()).abs() < 1e-6);
        assert!(row1[36].abs() < 1e-6);
        assert!((row1[54] - 1.0f32.sin()).abs() < 1e-6);
        // Bilinear interpolation of a constant 1.0 table sums weights to 1.0 at every patch.
        let ones = vec![bf16::ONE; 48 * 48 * 4];
        let interp = bilinear_pos_embed_bf16(&ones, &vis_pos, 4);
        assert_eq!(interp.len(), 24 * 4);
        assert!(interp.iter().all(|v| (v.to_f32() - 1.0).abs() < 1e-2));
        Ok(())
    }
}
