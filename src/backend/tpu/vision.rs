//! Qwen3-VL vision encoder and deepstack mergers on TPU (`model.visual.*`, published BF16).

use super::{
    TpuBuffer, TpuDevice, TpuEvent, TpuExecutable,
    dit_block::{
        ValidatedBf16Bytes, log_unaligned_scratch_once, prefetch_mmap_slice,
        validate_bf16_bytes_parallel,
    },
    hlo::{
        Qwen3VlVisionBlockHloSpec, Qwen3VlVisionMergerHloSpec, emit_bf16_biased_linear_add,
        emit_qwen3_vl_vision_block, emit_qwen3_vl_vision_merger,
    },
    pjrt::HostSemantics,
};
use crate::{
    checkpoint::{MappedCheckpoint, PublishedTensor},
    model_spec::{Architecture, ModelSpec, VisionConfig},
    vision_input::{ImageGrid, VisionPositions},
};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    mem::{size_of, size_of_val},
    path::Path,
    slice,
    time::Instant,
};

const VISION_LN_EPS: f32 = 1e-6;
const VISION_ROPE_THETA: f32 = 10_000.0;
const VISION_Q_TILE_THRESHOLD: usize = 1024;
const VISION_Q_TILE: usize = 256;
const POS_EMBED_WEIGHT: &str = "model.visual.pos_embed.weight";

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

struct VisualWeightSpec {
    name: String,
    file_shape: Vec<usize>,
    tpu_dims: Vec<i64>,
}

fn push_weight_spec(
    specs: &mut Vec<VisualWeightSpec>,
    name: String,
    file_shape: &[usize],
    tpu_dims: &[usize],
) -> Result<()> {
    let tpu_dims = tpu_dims
        .iter()
        .map(|&d| i64::try_from(d).with_context(|| format!("TPU dim {d} overflows i64 for {name}")))
        .collect::<Result<Vec<_>>>()?;
    specs.push(VisualWeightSpec {
        name,
        file_shape: file_shape.to_vec(),
        tpu_dims,
    });
    Ok(())
}

fn visual_weight_specs(vision: &VisionConfig, patch_dim: usize) -> Result<Vec<VisualWeightSpec>> {
    let hidden = vision.hidden as usize;
    let inter = vision.intermediate as usize;
    let out_hidden = vision.output as usize;
    let merge = vision.merge as usize;
    let merged_dim = hidden
        .checked_mul(merge)
        .and_then(|n| n.checked_mul(merge))
        .context("vision merged_dim overflow")?;
    let qkv_dim = 3usize
        .checked_mul(hidden)
        .context("vision qkv_dim overflow")?;
    let depth = vision.depth as usize;
    let cap = 2usize
        .checked_add(
            depth
                .checked_mul(12)
                .context("vision block weight count overflow")?,
        )
        .and_then(|n| {
            n.checked_add(
                vision
                    .deepstack
                    .len()
                    .checked_add(1)
                    .and_then(|m| m.checked_mul(6))?,
            )
        })
        .context("vision weight count overflow")?;
    let mut specs = Vec::with_capacity(cap);

    push_weight_spec(
        &mut specs,
        "model.visual.patch_embed.proj.weight".to_string(),
        &[
            hidden,
            vision.channels as usize,
            vision.temporal_patch as usize,
            vision.patch as usize,
            vision.patch as usize,
        ],
        &[hidden, patch_dim],
    )?;
    push_weight_spec(
        &mut specs,
        "model.visual.patch_embed.proj.bias".to_string(),
        &[hidden],
        &[hidden],
    )?;

    let s_h = [hidden];
    let s_qkv = [qkv_dim];
    let s_qkv_h = [qkv_dim, hidden];
    let s_hh = [hidden, hidden];
    let s_ih = [inter, hidden];
    let s_i = [inter];
    let s_hi = [hidden, inter];
    let block_shapes: [(&str, &[usize]); 12] = [
        ("norm1.weight", &s_h),
        ("norm1.bias", &s_h),
        ("attn.qkv.weight", &s_qkv_h),
        ("attn.qkv.bias", &s_qkv),
        ("attn.proj.weight", &s_hh),
        ("attn.proj.bias", &s_h),
        ("norm2.weight", &s_h),
        ("norm2.bias", &s_h),
        ("mlp.linear_fc1.weight", &s_ih),
        ("mlp.linear_fc1.bias", &s_i),
        ("mlp.linear_fc2.weight", &s_hi),
        ("mlp.linear_fc2.bias", &s_h),
    ];
    for i in 0..vision.depth {
        let p = format!("model.visual.blocks.{i}");
        for (suffix, shape) in block_shapes {
            push_weight_spec(&mut specs, format!("{p}.{suffix}"), shape, shape)?;
        }
    }

    let push_merger =
        |specs: &mut Vec<VisualWeightSpec>, prefix: &str, norm_dim: usize| -> Result<()> {
            let s_norm = [norm_dim];
            let s_mm = [merged_dim, merged_dim];
            let s_m = [merged_dim];
            let s_om = [out_hidden, merged_dim];
            let s_o = [out_hidden];
            let merger_shapes: [(&str, &[usize]); 6] = [
                ("norm.weight", &s_norm),
                ("norm.bias", &s_norm),
                ("linear_fc1.weight", &s_mm),
                ("linear_fc1.bias", &s_m),
                ("linear_fc2.weight", &s_om),
                ("linear_fc2.bias", &s_o),
            ];
            for (suffix, shape) in merger_shapes {
                push_weight_spec(specs, format!("{prefix}.{suffix}"), shape, shape)?;
            }
            Ok(())
        };

    push_merger(&mut specs, "model.visual.merger", hidden)?;
    for k in 0..vision.deepstack.len() {
        push_merger(
            &mut specs,
            &format!("model.visual.deepstack_merger_list.{k}"),
            merged_dim,
        )?;
    }
    Ok(specs)
}

fn validate_visual_tensor_keys<'a>(
    specs: &[VisualWeightSpec],
    checkpoint_keys: impl IntoIterator<Item = &'a str>,
) -> Result<()> {
    let mut expected: BTreeSet<&str> = specs.iter().map(|s| s.name.as_str()).collect();
    expected.insert(POS_EMBED_WEIGHT);
    let mut present: BTreeSet<&str> = BTreeSet::new();
    for key in checkpoint_keys {
        if key.starts_with("model.visual.") {
            ensure!(
                expected.contains(key),
                "unexpected vision checkpoint tensor: {key}"
            );
            present.insert(key);
        }
    }
    if let Some(&missing) = expected.difference(&present).next() {
        bail!("missing vision checkpoint tensor: {missing}");
    }
    Ok(())
}

fn read_bf16_published(
    tensors: &BTreeMap<String, PublishedTensor<'_>>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    let tensor = tensors
        .get(name)
        .with_context(|| format!("checkpoint lacks {name}"))?;
    ensure!(
        tensor.dtype == "BF16",
        "tensor {name} dtype {} != BF16",
        tensor.dtype
    );
    ensure!(
        tensor.shape == expected_shape,
        "tensor {name} shape {:?} != {expected_shape:?}",
        tensor.shape
    );
    match validate_bf16_bytes_parallel(tensor.data, name)? {
        ValidatedBf16Bytes::Borrowed(bytes) => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| bf16::from_le_bytes(pair))
            .collect()),
        ValidatedBf16Bytes::AlignedCopy(vals) => Ok(vals),
    }
}

fn next_buf(iter: &mut std::vec::IntoIter<TpuBuffer>) -> Result<TpuBuffer> {
    iter.next().context("vision weight buffer count mismatch")
}

fn take_merger_weights(iter: &mut std::vec::IntoIter<TpuBuffer>) -> Result<VisionMergerWeights> {
    Ok(VisionMergerWeights {
        norm_w: next_buf(iter)?,
        norm_b: next_buf(iter)?,
        wfc1: next_buf(iter)?,
        bfc1: next_buf(iter)?,
        wfc2: next_buf(iter)?,
        bfc2: next_buf(iter)?,
    })
}

impl TpuVisionTower {
    /// Opens `model.visual.*` shards under `<model>/text_encoder`, validates zero missing/unexpected keys,
    /// and uploads all 350 BF16 device weights asynchronously from mmap into HBM.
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
        let patch_dim = vision.patch_elements(spec.architecture)?;
        let pos_rows = (vision.position_side as usize)
            .checked_mul(vision.position_side as usize)
            .context("vision pos_rows overflow")?;

        let ckpt = MappedCheckpoint::open_component_shards(&text_dir, "model", |name| {
            name.starts_with("model.visual.")
        })?;
        let tensors = ckpt.component_tensors()?;
        let specs = visual_weight_specs(&vision, patch_dim)?;
        validate_visual_tensor_keys(&specs, tensors.keys().map(String::as_str))?;

        for (name, tensor) in &tensors {
            if name.starts_with("model.visual.") {
                prefetch_mmap_slice(tensor.data);
            }
        }

        let pos_embed_host = read_bf16_published(&tensors, POS_EMBED_WEIGHT, &[pos_rows, hidden])?;

        // Declared before `done_events` so any `AlignedCopy` scratch drops after PJRT finishes reading it.
        let mut aligned_scratch: Vec<Vec<bf16>> = Vec::with_capacity(specs.len());
        let mut unaligned: Vec<String> = Vec::new();
        let mut bufs: Vec<TpuBuffer> = Vec::with_capacity(specs.len());
        let mut done_events: Vec<TpuEvent> = Vec::with_capacity(specs.len());
        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        for weight_spec in &specs {
            let tensor = tensors
                .get(&weight_spec.name)
                .with_context(|| format!("checkpoint lacks {}", weight_spec.name))?;
            ensure!(
                tensor.dtype == "BF16",
                "tensor {} dtype {} != BF16",
                weight_spec.name,
                tensor.dtype
            );
            ensure!(
                tensor.shape == weight_spec.file_shape,
                "tensor {} shape {:?} != {:?}",
                weight_spec.name,
                tensor.shape,
                weight_spec.file_shape
            );
            let (buf, ev) = match validate_bf16_bytes_parallel(tensor.data, &weight_spec.name)? {
                ValidatedBf16Bytes::Borrowed(bytes) => {
                    // SAFETY: `bytes` borrows from `ckpt` and `done_events` awaits all transfers
                    // (including on error drop) before `ckpt` unmaps.
                    unsafe { dev.upload_bf16_bytes_async(bytes, &weight_spec.tpu_dims, sem, None)? }
                }
                ValidatedBf16Bytes::AlignedCopy(vals) => {
                    unaligned.push(weight_spec.name.clone());
                    aligned_scratch.push(vals);
                    let slot = aligned_scratch
                        .last()
                        .context("missing aligned BF16 scratch")?;
                    // SAFETY: `aligned_scratch` is pre-sized to `specs.len()` so it never reallocates,
                    // entries stay immutable once pushed, and `done_events` drops before `aligned_scratch`.
                    unsafe {
                        dev.upload_bf16_bytes_async(
                            bf16_slice_as_le_bytes(slot),
                            &weight_spec.tpu_dims,
                            sem,
                            None,
                        )?
                    }
                }
            };
            bufs.push(buf);
            done_events.push(ev);
        }
        for ev in done_events {
            ev.wait()
                .context("await vision weight host buffer release")?;
        }
        drop(aligned_scratch);
        log_unaligned_scratch_once(&unaligned);
        for buf in &bufs {
            buf.await_ready().context("await vision weight HBM ready")?;
        }

        let mut iter = bufs.into_iter();
        let patch_w = next_buf(&mut iter)?;
        let patch_b = next_buf(&mut iter)?;
        let mut blocks = Vec::with_capacity(vision.depth as usize);
        for _ in 0..vision.depth {
            blocks.push(VisionBlockWeights {
                norm1_w: next_buf(&mut iter)?,
                norm1_b: next_buf(&mut iter)?,
                wqkv: next_buf(&mut iter)?,
                bqkv: next_buf(&mut iter)?,
                wproj: next_buf(&mut iter)?,
                bproj: next_buf(&mut iter)?,
                norm2_w: next_buf(&mut iter)?,
                norm2_b: next_buf(&mut iter)?,
                wfc1: next_buf(&mut iter)?,
                bfc1: next_buf(&mut iter)?,
                wfc2: next_buf(&mut iter)?,
                bfc2: next_buf(&mut iter)?,
            });
        }
        let merger = take_merger_weights(&mut iter)?;
        let mut deepstack_mergers = Vec::with_capacity(vision.deepstack.len());
        for _ in 0..vision.deepstack.len() {
            deepstack_mergers.push(take_merger_weights(&mut iter)?);
        }
        ensure!(iter.next().is_none(), "extra vision weight buffers");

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
        let deepstack_taps = self.resolve_deepstack_taps(0)?;
        self.encode_with_taps(dev, grids, pixel_values_f32, &deepstack_taps, true)
    }

    #[cfg(test)]
    pub(crate) fn encode_with_controls(
        &mut self,
        dev: &TpuDevice,
        grids: &[ImageGrid],
        pixel_values_f32: &[f32],
        opts: &VisionOptions,
    ) -> Result<(VisionOutput, VisionReport)> {
        let deepstack_taps = self.resolve_deepstack_taps(usize::from(opts.shift_deepstack_taps))?;
        self.encode_with_taps(dev, grids, pixel_values_f32, &deepstack_taps, true)
    }

    fn resolve_deepstack_taps(&self, shift: usize) -> Result<Vec<usize>> {
        self.vision
            .deepstack
            .iter()
            .map(|&idx| {
                let tap = (idx as usize)
                    .checked_add(shift)
                    .context("deepstack tap index overflow")?;
                ensure!(
                    tap < self.blocks.len(),
                    "deepstack tap {tap} out of range ({})",
                    self.blocks.len()
                );
                Ok(tap)
            })
            .collect()
    }

    fn encode_with_taps(
        &mut self,
        dev: &TpuDevice,
        grids: &[ImageGrid],
        pixel_values_f32: &[f32],
        deepstack_taps: &[usize],
        measure_hbm: bool,
    ) -> Result<(VisionOutput, VisionReport)> {
        ensure!(!grids.is_empty(), "vision tower requires at least one grid");
        let t0 = Instant::now();
        let hbm_before_bytes = if measure_hbm {
            dev.memory_stats()?.bytes_in_use
        } else {
            0
        };

        let hidden = self.vision.hidden as usize;
        let heads = self.vision.heads as usize;
        ensure!(
            heads > 0 && hidden.is_multiple_of(heads),
            "vision hidden {hidden} not divisible by heads {heads}"
        );
        let head_dim = hidden / heads;
        let merge = self.vision.merge as usize;
        let merge_sq = merge
            .checked_mul(merge)
            .context("vision merge^2 overflow")?;
        ensure!(merge_sq > 0, "vision merge factor must be positive");
        let out_hidden = self.vision.output as usize;
        let mut total_patches = 0usize;
        for &g in grids {
            let rows = g.patch_rows()?;
            ensure!(
                rows.is_multiple_of(merge_sq),
                "vision grid {}x{} not divisible by merge^2={merge_sq}",
                g.h,
                g.w
            );
            total_patches = total_patches
                .checked_add(rows)
                .context("vision total patches overflow")?;
        }
        let expected_pixels = total_patches
            .checked_mul(self.patch_dim)
            .context("vision pixel_values element count overflow")?;
        ensure!(
            pixel_values_f32.len() == expected_pixels,
            "vision pixel_values len {} != {} * {}",
            pixel_values_f32.len(),
            total_patches,
            self.patch_dim
        );
        let all_patches_bf16 = pixels_f32_to_bf16(pixel_values_f32)?;

        let total_merged = total_patches / merge_sq;
        let total_merged_elems = total_merged
            .checked_mul(out_hidden)
            .context("vision merged output element count overflow")?;
        let single_image = grids.len() == 1;
        let mut all_merged = if single_image {
            Vec::new()
        } else {
            Vec::with_capacity(total_merged_elems)
        };
        let mut all_deepstack: Vec<Vec<bf16>> = if single_image {
            Vec::new()
        } else {
            (0..self.deepstack_mergers.len())
                .map(|_| Vec::with_capacity(total_merged_elems))
                .collect()
        };

        let mut compile_ms = 0.0f64;
        let mut exec_ms = 0.0f64;
        let mut patch_cursor = 0usize;
        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        let patch_dim_i64 =
            i64::try_from(self.patch_dim).context("vision patch_dim overflows i64")?;
        let hidden_i64 = i64::try_from(hidden).context("vision hidden overflows i64")?;
        let head_dim_i64 = i64::try_from(head_dim).context("vision head_dim overflows i64")?;

        for &grid in grids {
            let rows = grid.patch_rows()?;
            let merged_rows = rows / merge_sq;
            let patch_start = patch_cursor
                .checked_mul(self.patch_dim)
                .context("vision patch slice start overflow")?;
            let next_cursor = patch_cursor
                .checked_add(rows)
                .context("vision patch cursor overflow")?;
            let patch_end = next_cursor
                .checked_mul(self.patch_dim)
                .context("vision patch slice end overflow")?;
            let slice_bf16 = &all_patches_bf16[patch_start..patch_end];
            patch_cursor = next_cursor;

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
            let rows_i64 = i64::try_from(rows).context("vision rows overflow i64")?;
            // SAFETY: `all_patches_bf16` outlives this loop iteration and `patches_done` awaits
            // completion (including on error drop) before `all_patches_bf16` drops.
            let (patches_buf, patches_done) = unsafe {
                dev.upload_bf16_bytes_async(
                    bf16_slice_as_le_bytes(slice_bf16),
                    &[rows_i64, patch_dim_i64],
                    sem,
                    None,
                )?
            };

            let vis_pos = VisionPositions::new(&self.vision, self.architecture, &[grid], rows)?;
            let pos_embeds = bilinear_pos_embed_bf16(&self.pos_embed_host, &vis_pos, hidden)?;
            // SAFETY: `pos_embeds` is declared before `pos_done` and not mutated before `pos_done` completes.
            let (pos_buf, pos_done) = unsafe {
                dev.upload_bf16_bytes_async(
                    bf16_slice_as_le_bytes(&pos_embeds),
                    &[rows_i64, hidden_i64],
                    sem,
                    None,
                )?
            };

            let rotary_f32 = vision_2d_rotary_table_f32(&vis_pos, head_dim, VISION_ROPE_THETA)?;
            let rotary_buf = dev.upload_f32(&rotary_f32, &[rows_i64, head_dim_i64], sem)?;
            drop(rotary_f32);

            patches_done
                .wait()
                .context("await vision patches host buffer release")?;
            pos_done
                .wait()
                .context("await vision pos_embed host buffer release")?;
            drop(pos_embeds);
            patches_buf
                .await_ready()
                .context("await vision patches HBM ready")?;
            pos_buf
                .await_ready()
                .context("await vision pos_embed HBM ready")?;

            let hidden_bytes = rows
                .checked_mul(hidden)
                .and_then(|n| n.checked_mul(size_of::<bf16>()))
                .context("vision hidden buffer byte size overflow")?;
            let merged_bytes = merged_rows
                .checked_mul(out_hidden)
                .and_then(|n| n.checked_mul(size_of::<bf16>()))
                .context("vision merged buffer byte size overflow")?;

            let mut exec_events: Vec<TpuEvent> =
                Vec::with_capacity(2 + self.blocks.len() + self.deepstack_mergers.len());
            let (mut patch_outs, patch_ev) = execs.patch_pos.execute_async(
                &[&patches_buf, &self.patch_w, &self.patch_b, &pos_buf],
                &[hidden_bytes],
            )?;
            exec_events.push(patch_ev);
            let mut x = patch_outs
                .pop()
                .context("vision patch_pos returned zero outputs")?;
            drop((patches_buf, pos_buf));

            let mut tap_bufs: Vec<Option<TpuBuffer>> =
                (0..self.deepstack_mergers.len()).map(|_| None).collect();

            for (layer_idx, blk) in self.blocks.iter().enumerate() {
                let (mut outs, blk_ev) = execs.block.execute_async(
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
                exec_events.push(blk_ev);
                x = outs.pop().context("vision block returned zero outputs")?;
                if let Some(ds_k) = deepstack_taps.iter().position(|&t| t == layer_idx) {
                    let dm = &self.deepstack_mergers[ds_k];
                    let (mut ds_outs, ds_ev) = execs.deepstack_merger.execute_async(
                        &[
                            &x, &dm.norm_w, &dm.norm_b, &dm.wfc1, &dm.bfc1, &dm.wfc2, &dm.bfc2,
                        ],
                        &[merged_bytes],
                    )?;
                    exec_events.push(ds_ev);
                    let ds_out = ds_outs
                        .pop()
                        .context("vision deepstack merger returned zero outputs")?;
                    tap_bufs[ds_k] = Some(ds_out);
                }
            }

            let (mut main_outs, main_ev) = execs.main_merger.execute_async(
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
            )?;
            exec_events.push(main_ev);
            let merged_buf = main_outs
                .pop()
                .context("vision main merger returned zero outputs")?;
            drop((x, rotary_buf));

            let merged_host = merged_buf.download_bf16()?;
            drop(merged_buf);
            let mut tap_hosts = Vec::with_capacity(tap_bufs.len());
            for (k, slot) in tap_bufs.into_iter().enumerate() {
                let buf = slot.with_context(|| format!("missing deepstack tap {k}"))?;
                let host = buf.download_bf16()?;
                drop(buf);
                tap_hosts.push(host);
            }
            for ev in exec_events {
                ev.wait().context("vision TPU execute")?;
            }

            ensure!(
                merged_host.iter().all(|v| v.is_finite()),
                "vision merged output contains non-finite value"
            );
            for (k, host) in tap_hosts.iter().enumerate() {
                ensure!(
                    host.iter().all(|v| v.is_finite()),
                    "vision deepstack[{k}] output contains non-finite value"
                );
            }
            if single_image {
                all_merged = merged_host;
                all_deepstack = tap_hosts;
            } else {
                all_merged.extend_from_slice(&merged_host);
                for (dst, host) in all_deepstack.iter_mut().zip(&tap_hosts) {
                    dst.extend_from_slice(host);
                }
            }
            exec_ms += te.elapsed().as_secs_f64() * 1e3;
        }

        let hbm_after_drop_bytes = if measure_hbm {
            dev.memory_stats()?.bytes_in_use
        } else {
            0
        };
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

/// One-shot Qwen3-VL vision encoder run on an open [`TpuDevice`] with full HBM release accounting.
pub fn run_vision_tower_with_device(
    dev: &TpuDevice,
    model: &Path,
    grids: &[ImageGrid],
    pixel_values_f32: &[f32],
) -> Result<(VisionOutput, VisionReport)> {
    let t0 = Instant::now();
    let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
    let mut tower = TpuVisionTower::load(dev, model)?;
    let deepstack_taps = tower.resolve_deepstack_taps(0)?;
    let (out, mut report) =
        tower.encode_with_taps(dev, grids, pixel_values_f32, &deepstack_taps, false)?;
    drop(tower);
    report.hbm_before_bytes = hbm_before_bytes;
    report.hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
    report.elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((out, report))
}

fn bf16_slice_as_le_bytes(vals: &[bf16]) -> &[u8] {
    // SAFETY: `bf16` is a 2-byte `#[repr(transparent)]` value with no padding; `size_of_val` is exact.
    unsafe { slice::from_raw_parts(vals.as_ptr().cast::<u8>(), size_of_val(vals)) }
}

/// Narrows F32 pixels to BF16, rejecting non-finite inputs and BF16 overflow (`|v| >= ~3.396e38`).
fn pixels_f32_to_bf16(pixel_values_f32: &[f32]) -> Result<Vec<bf16>> {
    let mut out = Vec::with_capacity(pixel_values_f32.len());
    for &v in pixel_values_f32 {
        let b = bf16::from_f32(v);
        ensure!(
            v.is_finite() && b.is_finite(),
            "vision pixel_values contains non-finite value or BF16 overflow ({v})"
        );
        out.push(b);
    }
    Ok(out)
}

/// Bilinearly interpolates the learned `[table_rows, hidden]` `pos_embed` table to each patch in F32, then casts to BF16.
fn bilinear_pos_embed_bf16(
    pos_table: &[bf16],
    vis_pos: &VisionPositions,
    hidden: usize,
) -> Result<Vec<bf16>> {
    ensure!(
        hidden > 0,
        "bilinear pos_embed requires positive hidden dim"
    );
    ensure!(
        !pos_table.is_empty() && pos_table.len().is_multiple_of(hidden),
        "bilinear pos_embed table len {} is not a positive multiple of hidden {hidden}",
        pos_table.len()
    );
    let table_rows = pos_table.len() / hidden;
    let rows = vis_pos.coordinates.len();
    ensure!(
        rows > 0,
        "bilinear pos_embed requires at least one patch row"
    );
    ensure!(
        vis_pos.bilinear_indices.iter().all(|idx| idx.len() == rows)
            && vis_pos.bilinear_weights.iter().all(|w| w.len() == rows),
        "bilinear pos_embed index/weight length mismatch for {rows} rows"
    );
    let out_len = rows
        .checked_mul(hidden)
        .context("bilinear pos_embed output size overflow")?;
    ensure!(
        out_len
            .checked_mul(size_of::<bf16>())
            .is_some_and(|bytes| bytes <= isize::MAX as usize),
        "bilinear pos_embed output byte size overflow"
    );

    let mut out = Vec::with_capacity(out_len);
    for row in 0..rows {
        let mut corners = [&pos_table[..0]; 4];
        for (k, slot) in corners.iter_mut().enumerate() {
            let raw = vis_pos.bilinear_indices[k][row];
            let idx = usize::try_from(raw)
                .with_context(|| format!("bilinear pos_embed negative index {raw} at row {row}"))?;
            ensure!(
                idx < table_rows,
                "bilinear pos_embed index {idx} out of bounds ({table_rows}) at row {row}"
            );
            let start = idx * hidden;
            *slot = &pos_table[start..start + hidden];
        }
        let [r0, r1, r2, r3] = corners;
        let w0 = vis_pos.bilinear_weights[0][row];
        let w1 = vis_pos.bilinear_weights[1][row];
        let w2 = vis_pos.bilinear_weights[2][row];
        let w3 = vis_pos.bilinear_weights[3][row];
        ensure!(
            w0.is_finite() && w1.is_finite() && w2.is_finite() && w3.is_finite(),
            "bilinear pos_embed non-finite weight at row {row}"
        );
        let mut row_finite = true;
        out.extend(
            r0.iter()
                .zip(r1)
                .zip(r2)
                .zip(r3)
                .map(|(((&a0, &a1), &a2), &a3)| {
                    let v =
                        a0.to_f32() * w0 + a1.to_f32() * w1 + a2.to_f32() * w2 + a3.to_f32() * w3;
                    let b = bf16::from_f32(v);
                    row_finite &= v.is_finite() && b.is_finite();
                    b
                }),
        );
        ensure!(
            row_finite,
            "bilinear pos_embed produced non-finite value at row {row}"
        );
    }
    Ok(out)
}

/// Qwen3-VL axial 2D vision RoPE table `[rows, head_dim]` F32: `[cos_h(D/4), cos_w(D/4), sin_h(D/4), sin_w(D/4)]`.
fn vision_2d_rotary_table_f32(
    vis_pos: &VisionPositions,
    head_dim: usize,
    theta: f32,
) -> Result<Vec<f32>> {
    ensure!(
        head_dim > 0 && head_dim.is_multiple_of(4),
        "vision head_dim {head_dim} must be divisible by 4"
    );
    ensure!(
        theta.is_finite() && theta > 0.0,
        "vision RoPE theta must be positive and finite, got {theta}"
    );
    let rows = vis_pos.coordinates.len();
    let table_len = rows
        .checked_mul(head_dim)
        .context("vision RoPE table size overflow")?;
    ensure!(
        table_len
            .checked_mul(size_of::<f32>())
            .is_some_and(|bytes| bytes <= isize::MAX as usize),
        "vision RoPE table byte size overflow"
    );
    if rows == 0 {
        return Ok(Vec::new());
    }
    let mut max_coord = 0usize;
    for &[y, x] in &vis_pos.coordinates {
        let yu =
            usize::try_from(y).with_context(|| format!("vision RoPE negative y coordinate {y}"))?;
        let xu =
            usize::try_from(x).with_context(|| format!("vision RoPE negative x coordinate {x}"))?;
        max_coord = max_coord.max(yu).max(xu);
    }

    let spatial_dim = head_dim / 2;
    let freqs_per_axis = spatial_dim / 2;
    let mut inv_freq = Vec::with_capacity(freqs_per_axis);
    for k in 0..freqs_per_axis {
        let f = 1.0f32 / theta.powf((2 * k) as f32 / spatial_dim as f32);
        ensure!(
            f.is_finite(),
            "vision RoPE inverse frequency overflow for theta={theta}"
        );
        inv_freq.push(f);
    }

    let mut table = Vec::with_capacity(table_len);
    let axis_len = max_coord.checked_add(1);
    let axis_elems = axis_len.and_then(|n| n.checked_mul(freqs_per_axis));
    if let (Some(axis_len), Some(axis_elems)) = (axis_len, axis_elems)
        && axis_len <= rows.saturating_mul(2)
    {
        // Shared 1D trig table over `0..=max(y, x)` matches per-patch `cosf`/`sinf` bit-for-bit.
        let mut cos_axis = Vec::with_capacity(axis_elems);
        let mut sin_axis = Vec::with_capacity(axis_elems);
        for coord in 0..axis_len {
            let cf = coord as f32;
            for &f in &inv_freq {
                let angle = cf * f;
                ensure!(angle.is_finite(), "vision RoPE angle overflow");
                cos_axis.push(angle.cos());
                sin_axis.push(angle.sin());
            }
        }
        for &[y, x] in &vis_pos.coordinates {
            let y_off = (y as usize) * freqs_per_axis;
            let x_off = (x as usize) * freqs_per_axis;
            table.extend_from_slice(&cos_axis[y_off..y_off + freqs_per_axis]);
            table.extend_from_slice(&cos_axis[x_off..x_off + freqs_per_axis]);
            table.extend_from_slice(&sin_axis[y_off..y_off + freqs_per_axis]);
            table.extend_from_slice(&sin_axis[x_off..x_off + freqs_per_axis]);
        }
    } else {
        for &[y, x] in &vis_pos.coordinates {
            let yf = y as f32;
            let xf = x as f32;
            for &f in &inv_freq {
                let angle = yf * f;
                ensure!(angle.is_finite(), "vision RoPE angle overflow");
                table.push(angle.cos());
            }
            for &f in &inv_freq {
                let angle = xf * f;
                ensure!(angle.is_finite(), "vision RoPE angle overflow");
                table.push(angle.cos());
            }
            for &f in &inv_freq {
                table.push((yf * f).sin());
            }
            for &f in &inv_freq {
                table.push((xf * f).sin());
            }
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
        let interp = bilinear_pos_embed_bf16(&ones, &vis_pos, 4)?;
        assert_eq!(interp.len(), 24 * 4);
        assert!(interp.iter().all(|v| (v.to_f32() - 1.0).abs() < 1e-2));
        Ok(())
    }

    #[test]
    fn vision_2d_rotary_table_matches_naive_bit_exact_and_rejects_bad_theta_or_overflow()
    -> Result<()> {
        let cfg = test_vision_config();
        // Coprime merge-block grid (7x11 merge blocks = 14x22 patches = 308 rows).
        let grid = ImageGrid { t: 1, h: 14, w: 22 };
        let vis_pos = VisionPositions::new(&cfg, Architecture::Qwen3Vl, &[grid], 14 * 22)?;
        let head_dim = 72usize;
        let fast = vision_2d_rotary_table_f32(&vis_pos, head_dim, VISION_ROPE_THETA)?;

        let spatial_dim = head_dim / 2;
        let freqs = spatial_dim / 2;
        let inv_freq: Vec<f32> = (0..freqs)
            .map(|k| 1.0f32 / VISION_ROPE_THETA.powf((2 * k) as f32 / spatial_dim as f32))
            .collect();
        let mut naive = Vec::with_capacity(vis_pos.coordinates.len() * head_dim);
        for &[y, x] in &vis_pos.coordinates {
            let yf = y as f32;
            let xf = x as f32;
            for &f in &inv_freq {
                naive.push((yf * f).cos());
            }
            for &f in &inv_freq {
                naive.push((xf * f).cos());
            }
            for &f in &inv_freq {
                naive.push((yf * f).sin());
            }
            for &f in &inv_freq {
                naive.push((xf * f).sin());
            }
        }
        assert_eq!(fast.len(), naive.len());
        assert!(
            fast.iter()
                .zip(&naive)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "1D cached RoPE table diverged from naive 2D loop"
        );

        // Sparse single coordinate exercises the direct non-cached path bit-for-bit.
        let sparse = VisionPositions {
            coordinates: vec![[17, 29]],
            bilinear_indices: std::array::from_fn(|_| vec![0]),
            bilinear_weights: std::array::from_fn(|_| vec![0.25]),
        };
        let sparse_out = vision_2d_rotary_table_f32(&sparse, head_dim, VISION_ROPE_THETA)?;
        let mut sparse_naive = Vec::with_capacity(head_dim);
        for &f in &inv_freq {
            sparse_naive.push((17.0f32 * f).cos());
        }
        for &f in &inv_freq {
            sparse_naive.push((29.0f32 * f).cos());
        }
        for &f in &inv_freq {
            sparse_naive.push((17.0f32 * f).sin());
        }
        for &f in &inv_freq {
            sparse_naive.push((29.0f32 * f).sin());
        }
        assert!(
            sparse_out
                .iter()
                .zip(&sparse_naive)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        // Non-positive and non-finite theta must error.
        for bad_theta in [
            0.0f32,
            -10_000.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert!(
                vision_2d_rotary_table_f32(&vis_pos, head_dim, bad_theta).is_err(),
                "expected theta={bad_theta} to error"
            );
        }

        // Checked multiplication and byte-size overflow rejection without allocating.
        assert!(vision_2d_rotary_table_f32(&vis_pos, usize::MAX & !3, VISION_ROPE_THETA).is_err());
        let byte_overflow_dim = (isize::MAX as usize / size_of::<f32>() + 4) & !3;
        assert!(vision_2d_rotary_table_f32(&sparse, byte_overflow_dim, VISION_ROPE_THETA).is_err());

        // Negative coordinate must error.
        let mut neg_pos = vis_pos.clone();
        neg_pos.coordinates[0] = [-1, 0];
        assert!(vision_2d_rotary_table_f32(&neg_pos, head_dim, VISION_ROPE_THETA).is_err());
        Ok(())
    }

    #[test]
    fn bilinear_pos_embed_matches_naive_bit_exact_and_rejects_bad_indices_or_weights() -> Result<()>
    {
        let cfg = test_vision_config();
        let grid = ImageGrid { t: 1, h: 10, w: 14 };
        let rows = 10 * 14;
        let hidden = 13usize;
        let vis_pos = VisionPositions::new(&cfg, Architecture::Qwen3Vl, &[grid], rows)?;
        let table_rows = 48 * 48;
        let pos_table: Vec<bf16> = (0..table_rows * hidden)
            .map(|i| bf16::from_f32(((i * 37 + 11) % 251) as f32 * 0.0625 - 7.5))
            .collect();

        let fast = bilinear_pos_embed_bf16(&pos_table, &vis_pos, hidden)?;
        let mut naive = Vec::with_capacity(rows * hidden);
        for row in 0..rows {
            let i0 = vis_pos.bilinear_indices[0][row] as usize * hidden;
            let i1 = vis_pos.bilinear_indices[1][row] as usize * hidden;
            let i2 = vis_pos.bilinear_indices[2][row] as usize * hidden;
            let i3 = vis_pos.bilinear_indices[3][row] as usize * hidden;
            let w0 = vis_pos.bilinear_weights[0][row];
            let w1 = vis_pos.bilinear_weights[1][row];
            let w2 = vis_pos.bilinear_weights[2][row];
            let w3 = vis_pos.bilinear_weights[3][row];
            for c in 0..hidden {
                let v = pos_table[i0 + c].to_f32() * w0
                    + pos_table[i1 + c].to_f32() * w1
                    + pos_table[i2 + c].to_f32() * w2
                    + pos_table[i3 + c].to_f32() * w3;
                naive.push(bf16::from_f32(v));
            }
        }
        assert_eq!(fast.len(), naive.len());
        assert!(
            fast.iter()
                .zip(&naive)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "bilinear_pos_embed_bf16 diverged from naive loop"
        );

        // Negative index rejection.
        let mut neg_idx = vis_pos.clone();
        neg_idx.bilinear_indices[2][5] = -1;
        assert!(bilinear_pos_embed_bf16(&pos_table, &neg_idx, hidden).is_err());

        // Out-of-bounds index rejection (`idx == table_rows`).
        let mut oob_idx = vis_pos.clone();
        oob_idx.bilinear_indices[3][7] = 48 * 48;
        assert!(bilinear_pos_embed_bf16(&pos_table, &oob_idx, hidden).is_err());

        // Non-finite weights rejection.
        for bad_w in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_w_pos = vis_pos.clone();
            bad_w_pos.bilinear_weights[1][3] = bad_w;
            assert!(bilinear_pos_embed_bf16(&pos_table, &bad_w_pos, hidden).is_err());
        }

        // Output BF16 overflow and non-finite table entry rejection.
        let mut overflow_pos = vis_pos.clone();
        overflow_pos.bilinear_weights[0][0] = 1.0e38;
        let big_table = vec![bf16::from_f32(10.0); table_rows * hidden];
        assert!(bilinear_pos_embed_bf16(&big_table, &overflow_pos, hidden).is_err());
        let mut nan_table = pos_table.clone();
        nan_table[0] = bf16::NAN;
        assert!(bilinear_pos_embed_bf16(&nan_table, &vis_pos, hidden).is_err());

        // Table length / hidden / index-length mismatches must error.
        assert!(
            bilinear_pos_embed_bf16(&pos_table[..pos_table.len() - 1], &vis_pos, hidden).is_err()
        );
        assert!(bilinear_pos_embed_bf16(&pos_table, &vis_pos, 0).is_err());
        let mut short_idx = vis_pos.clone();
        short_idx.bilinear_indices[0].pop();
        assert!(bilinear_pos_embed_bf16(&pos_table, &short_idx, hidden).is_err());
        Ok(())
    }

    #[test]
    fn pixels_f32_to_bf16_rejects_overflow_and_non_finite_values() -> Result<()> {
        let valid = [0.0f32, -1.25, 1.0, 3.38e38, -3.38e38];
        let out = pixels_f32_to_bf16(&valid)?;
        assert_eq!(out.len(), valid.len());
        for (&v, &b) in valid.iter().zip(&out) {
            assert_eq!(b.to_bits(), bf16::from_f32(v).to_bits());
        }

        for bad in [
            3.4e38f32,
            -3.4e38,
            f32::MAX,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert!(
                pixels_f32_to_bf16(&[0.5, bad, -0.5]).is_err(),
                "expected pixel {bad} to be rejected"
            );
        }
        Ok(())
    }

    #[test]
    fn visual_tensor_key_validator_rejects_unexpected_and_missing_keys() -> Result<()> {
        let cfg = test_vision_config();
        let patch_dim = cfg.patch_elements(Architecture::Qwen3Vl)?;
        let specs = visual_weight_specs(&cfg, patch_dim)?;
        assert_eq!(specs.len(), 350);

        let mut keys: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
        keys.push(POS_EMBED_WEIGHT.to_string());
        // Co-resident non-visual shard keys are allowed.
        keys.push("model.language_model.layers.0.self_attn.q_proj.weight".to_string());
        validate_visual_tensor_keys(&specs, keys.iter().map(String::as_str))?;

        let mut with_unexpected = keys.clone();
        with_unexpected.push("model.visual.unexpected.weight".to_string());
        let err = validate_visual_tensor_keys(&specs, with_unexpected.iter().map(String::as_str))
            .expect_err("stray model.visual.* key must be rejected")
            .to_string();
        assert!(err.contains("model.visual.unexpected.weight"), "{err}");

        let mut with_missing = keys;
        with_missing.retain(|k| k != "model.visual.merger.norm.weight");
        let missing_err =
            validate_visual_tensor_keys(&specs, with_missing.iter().map(String::as_str))
                .expect_err("missing expected model.visual.* key must be rejected")
                .to_string();
        assert!(
            missing_err.contains("model.visual.merger.norm.weight"),
            "{missing_err}"
        );
        Ok(())
    }
}
