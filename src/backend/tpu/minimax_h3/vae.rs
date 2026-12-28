use crate::backend::tpu::TpuBuffer;
use crate::backend::tpu::TpuDevice;
use crate::backend::tpu::TpuEvent;
use crate::backend::tpu::TpuExecutable;
use crate::backend::tpu::dit_block::read_f32_ckpt;
use crate::backend::tpu::hlo::VaeBlockHloSpec;
use crate::backend::tpu::hlo::VaePostHloSpec;
use crate::backend::tpu::hlo::VaePreHloSpec;
use crate::backend::tpu::hlo::emit_h3_image_vae_block;
use crate::backend::tpu::hlo::emit_h3_image_vae_post;
use crate::backend::tpu::hlo::emit_h3_image_vae_pre;
use crate::backend::tpu::pjrt::HostSemantics;
use crate::backend::tpu::plan::TpuTopology;
use crate::backend::tpu::vae_encoder::image_encode_with_device;
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::minimax_h3::ImageVaeSpec;
use crate::models::minimax_h3::VAE_PIXEL_MEAN;
use crate::models::minimax_h3::VAE_PIXEL_STD;
use crate::models::minimax_h3::VaeTiles;
use crate::models::minimax_h3::decoder_weight_is_raw_f32;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use serde::Serialize;
use std::{fs, path::Path, time::Instant};

/// Optional overrides for discriminating VAE gate controls.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct VaeDecodeOptions {
    pub transpose_rope_hw: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct VaeDecodeReport {
    pub latent_extent: [usize; 2],
    pub canvas_extent: [usize; 2],
    pub tile_count: usize,
    pub tile_batch: usize,
    pub load_weights_ms: f64,
    pub load_compile_ms: f64,
    pub exec_ms: f64,
    pub cpu_stitch_ms: f64,
    pub hbm_before_bytes: i64,
    pub hbm_after_drop_bytes: i64,
    pub elapsed_ms: f64,
}

/// Resident TPU Image VAE decoder loaded once for a `(model, extent)` pair and reused across decodes.
pub struct TpuImageVae {
    vae_spec: ImageVaeSpec,
    latent_extent: [usize; 2],
    canvas_extent: [usize; 2],
    tiles: VaeTiles,
    tile_lh: usize,
    tile_lw: usize,
    patches: usize,
    tokens: usize,
    tile_count: usize,
    tile_batch: usize,
    patch_w: usize,
    origins: Vec<(usize, usize)>,
    weights: VaeDecoderHbmWeights,
    rotary_hbm: TpuBuffer,
    pre_exec: TpuExecutable,
    block_exec: TpuExecutable,
    post_exec: TpuExecutable,
    load_weights_ms: f64,
    load_compile_ms: f64,
}

impl TpuImageVae {
    /// Loads Image VAE decoder weights to HBM and compiles the tile executables once.
    pub fn load(dev: &TpuDevice, model: &Path, extent: [usize; 2]) -> Result<Self> {
        let t_weights = Instant::now();
        let vae_dir = model.join("vae_diffusers");
        let config_path = vae_dir.join("config.json");
        let vae_spec = ImageVaeSpec::parse(&serde_json::from_slice(
            &fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
        )?)?;
        ensure!(
            vae_spec.out_channels == VAE_PIXEL_STD.len()
                && vae_spec.out_channels == VAE_PIXEL_MEAN.len(),
            "image VAE out_channels {} != pixel stats len {}",
            vae_spec.out_channels,
            VAE_PIXEL_STD.len()
        );
        let single = vae_spec.single_frame();
        let [latent_h, latent_w] = extent;
        ensure!(
            latent_h > 0 && latent_w > 0,
            "image VAE latent extent must be positive: {extent:?}"
        );
        let canvas_h = latent_h
            .checked_mul(vae_spec.spatial_ratio)
            .context("image VAE canvas height overflow")?;
        let canvas_w = latent_w
            .checked_mul(vae_spec.spatial_ratio)
            .context("image VAE canvas width overflow")?;
        let tiles = VaeTiles::released(&single, canvas_h, canvas_w)?;
        let tile_lh = tiles.height / vae_spec.spatial_ratio;
        let tile_lw = tiles.width / vae_spec.spatial_ratio;
        let patches = tile_lh
            .checked_mul(tile_lw)
            .context("image VAE tile patch count overflow")?;
        let tokens = patches
            .checked_add(vae_spec.registers)
            .and_then(|n| n.checked_add(1))
            .context("image VAE token count overflow")?;
        let tile_count = tiles.count();
        let patch_w = single.patch_width();
        let topology = TpuTopology::detect(dev, None)?;
        let usable_hbm = topology.usable_hbm_bytes();
        let tile_batch = select_image_vae_tile_batch(
            &vae_spec, tile_count, tokens, patches, patch_w, usable_hbm,
        )?;

        let ckpt = MappedCheckpoint::open_component(&vae_dir, "diffusion_pytorch_model")?;
        let _manifest = ckpt.minimax_h3_image_vae_manifest(&vae_spec)?;
        let weights = VaeDecoderHbmWeights::load(dev, &ckpt, &vae_spec, patch_w)?;
        let rotary = vae_2d_rotary_table(&vae_spec, tile_lh, tile_lw)?;
        let rotary_hbm = dev.upload_bf16(
            &rotary,
            &[tokens as i64, vae_spec.rope_dims as i64],
            HostSemantics::ImmutableUntilTransferCompletes,
        )?;
        let load_weights_ms = t_weights.elapsed().as_secs_f64() * 1e3;

        let t_compile = Instant::now();
        let pre_exec = dev.compile_mlir(&emit_h3_image_vae_pre(&VaePreHloSpec {
            batch: tile_batch,
            patches,
            latent_channels: vae_spec.latent_channels,
            dim: vae_spec.dim,
            registers: vae_spec.registers,
        })?)?;
        let block_exec = dev.compile_mlir(&emit_h3_image_vae_block(&VaeBlockHloSpec {
            batch: tile_batch,
            tokens,
            dim: vae_spec.dim,
            heads: vae_spec.heads,
            head_dim: vae_spec.head_dim,
            ffn: vae_spec.ffn,
            rotary_dim: vae_spec.rope_dims,
            norm_eps: vae_spec.norm_eps,
        })?)?;
        let post_exec = dev.compile_mlir(&emit_h3_image_vae_post(&VaePostHloSpec {
            batch: tile_batch,
            tokens,
            num_patches: patches,
            dim: vae_spec.dim,
            patch_width: patch_w,
            norm_eps: vae_spec.norm_eps,
        })?)?;
        let load_compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

        let block_bytes = image_vae_block_runtime_bytes(&vae_spec);
        let pre_peak = pre_exec.compiled_peak_bytes(0, "image VAE pre")?;
        let block_peak = block_exec.compiled_peak_bytes(block_bytes, "image VAE block")?;
        let post_peak = post_exec.compiled_peak_bytes(0, "image VAE post")?;
        let max_exec_ws = pre_peak
            .max(block_peak.saturating_sub(block_bytes))
            .max(post_peak);
        let total_weights = image_vae_total_weight_bytes(&vae_spec, tokens, patch_w);
        let live_act =
            image_vae_live_act_hbm_bytes(&vae_spec, tile_batch, tokens, patches, patch_w);
        ensure!(
            total_weights
                .saturating_add(max_exec_ws)
                .saturating_add(live_act)
                <= usable_hbm,
            "image VAE weights ({total_weights} B) + compiled workspace ({max_exec_ws} B) + live activations ({live_act} B) exceed usable HBM ({usable_hbm} B) for tile_batch={tile_batch}"
        );

        let mut origins = Vec::with_capacity(tile_count);
        for &ry in &tiles.rows.0 {
            for &cx in &tiles.cols.0 {
                origins.push((ry / vae_spec.spatial_ratio, cx / vae_spec.spatial_ratio));
            }
        }

        Ok(Self {
            vae_spec,
            latent_extent: extent,
            canvas_extent: [canvas_h, canvas_w],
            tiles,
            tile_lh,
            tile_lw,
            patches,
            tokens,
            tile_count,
            tile_batch,
            patch_w,
            origins,
            weights,
            rotary_hbm,
            pre_exec,
            block_exec,
            post_exec,
            load_weights_ms,
            load_compile_ms,
        })
    }

    /// Decodes normalized F32 NCHW latents `[24, latent_h, latent_w]` to F32 RGB HWC `[H, W, 3]`.
    pub fn decode(
        &self,
        dev: &TpuDevice,
        normalized: &[f32],
    ) -> Result<(Vec<f32>, VaeDecodeReport)> {
        #[cfg(not(test))]
        {
            self.decode_inner(dev, normalized)
        }
        #[cfg(test)]
        {
            self.decode_with_controls(dev, normalized, &VaeDecodeOptions::default())
        }
    }

    #[cfg(test)]
    pub(crate) fn decode_with_controls(
        &self,
        dev: &TpuDevice,
        normalized: &[f32],
        opts: &VaeDecodeOptions,
    ) -> Result<(Vec<f32>, VaeDecodeReport)> {
        self.decode_inner(dev, normalized, opts)
    }

    fn decode_inner(
        &self,
        dev: &TpuDevice,
        normalized: &[f32],
        #[cfg(test)] opts: &VaeDecodeOptions,
    ) -> Result<(Vec<f32>, VaeDecodeReport)> {
        let t0 = Instant::now();
        let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
        ensure!(
            normalized.iter().all(|v| v.is_finite()),
            "image VAE input is non-finite"
        );
        let [latent_h, latent_w] = self.latent_extent;
        let [canvas_h, canvas_w] = self.canvas_extent;
        let c_lat = self.vae_spec.latent_channels;
        let elems = c_lat
            .checked_mul(latent_h)
            .and_then(|n| n.checked_mul(latent_w))
            .context("VAE latent extent overflow")?;
        ensure!(
            normalized.len() == elems,
            "image VAE latent extent mismatch: len={} expected={elems}",
            normalized.len()
        );

        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        #[cfg(test)]
        let t_rot = Instant::now();
        #[cfg(test)]
        let transposed_rotary = if opts.transpose_rope_hw {
            let rotary = vae_2d_rotary_table_with_transpose(
                &self.vae_spec,
                self.tile_lh,
                self.tile_lw,
                true,
            )?;
            Some(dev.upload_bf16(
                &rotary,
                &[self.tokens as i64, self.vae_spec.rope_dims as i64],
                sem,
            )?)
        } else {
            None
        };
        #[cfg(not(test))]
        let rotary_hbm = &self.rotary_hbm;
        #[cfg(test)]
        let rotary_hbm = transposed_rotary.as_ref().unwrap_or(&self.rotary_hbm);
        #[cfg(not(test))]
        let mut exec_ms = 0.0f64;
        #[cfg(test)]
        let mut exec_ms = t_rot.elapsed().as_secs_f64() * 1e3;
        let mut cpu_stitch_ms = 0.0f64;

        let stream_bytes = self
            .tile_batch
            .checked_mul(self.tokens)
            .and_then(|v| v.checked_mul(self.vae_spec.dim))
            .and_then(|v| v.checked_mul(4))
            .context("image VAE stream buffer bytes overflow")?;
        let post_bytes = self
            .tile_batch
            .checked_mul(self.patches)
            .and_then(|v| v.checked_mul(self.patch_w))
            .and_then(|v| v.checked_mul(2))
            .context("image VAE post buffer bytes overflow")?;
        let tile_pixels = self
            .vae_spec
            .out_channels
            .checked_mul(self.tiles.height)
            .and_then(|v| v.checked_mul(self.tiles.width))
            .context("image VAE tile pixel count overflow")?;
        let raw_tile_elems = self
            .tile_count
            .checked_mul(tile_pixels)
            .context("image VAE raw tile buffer overflow")?;
        let z_batch_elems = self
            .tile_batch
            .checked_mul(self.patches)
            .and_then(|v| v.checked_mul(c_lat))
            .context("image VAE latent batch buffer overflow")?;
        let mut raw_tiles = vec![bf16::ZERO; raw_tile_elems];
        let mut z_batch = vec![bf16::ZERO; z_batch_elems];

        for chunk_start in (0..self.tile_count).step_by(self.tile_batch) {
            let t_e = Instant::now();
            let active = (self.tile_count - chunk_start).min(self.tile_batch);
            for b in 0..active {
                let (ly0, lx0) = self.origins[chunk_start + b];
                let base = b * self.patches * c_lat;
                for py in 0..self.tile_lh {
                    for px in 0..self.tile_lw {
                        let tok_off = base + (py * self.tile_lw + px) * c_lat;
                        for c in 0..c_lat {
                            let raw = normalized[(c * latent_h + ly0 + py) * latent_w + (lx0 + px)];
                            let denorm =
                                raw * self.vae_spec.latents_std[c] + self.vae_spec.latents_mean[c];
                            let val = bf16::from_f32(denorm);
                            ensure!(val.is_finite(), "VAE denormalized latent is non-finite");
                            z_batch[tok_off + c] = val;
                        }
                    }
                }
            }
            if active < self.tile_batch {
                z_batch[active * self.patches * c_lat..].fill(bf16::ZERO);
            }
            let z_buf = dev.upload_bf16(
                &z_batch,
                &[self.tile_batch as i64, self.patches as i64, c_lat as i64],
                sem,
            )?;
            let (mut pre_outs, pre_ev) = self.pre_exec.execute_async(
                &[
                    &z_buf,
                    &self.weights.post_quant_w,
                    &self.weights.post_quant_b,
                    &self.weights.proj_in_w,
                    &self.weights.proj_in_b,
                    &self.weights.register_tokens,
                ],
                &[stream_bytes],
            )?;
            let mut pending = Some(crate::backend::tpu::video_vae::PendingExec::new(
                pre_ev,
                z_buf,
                "image VAE pre",
                None,
            ));
            let mut x = pre_outs.pop().context("vae_pre returned zero outputs")?;

            for (layer_idx, layer) in self.weights.blocks.iter().enumerate() {
                let (mut blk_outs, blk_ev) = self.block_exec.execute_async(
                    &[
                        &x,
                        rotary_hbm,
                        &layer.norm1,
                        &layer.wq,
                        &layer.bq,
                        &layer.wk,
                        &layer.bk,
                        &layer.wv,
                        &layer.bv,
                        &layer.wout,
                        &layer.bout,
                        &layer.scale1,
                        &layer.norm2,
                        &layer.wff0,
                        &layer.bff0,
                        &layer.wff2,
                        &layer.bff2,
                        &layer.scale2,
                    ],
                    &[stream_bytes],
                )?;
                if let Some(prev) = pending.take() {
                    prev.wait()?;
                }
                let next_x = blk_outs.pop().context("vae_block returned zero outputs")?;
                pending = Some(crate::backend::tpu::video_vae::PendingExec::new(
                    blk_ev,
                    x,
                    "image VAE",
                    Some(layer_idx),
                ));
                x = next_x;
            }

            let (mut post_outs, post_ev) = self.post_exec.execute_async(
                &[
                    &x,
                    &self.weights.norm_out_w,
                    &self.weights.norm_out_b,
                    &self.weights.proj_out_w,
                    &self.weights.proj_out_b,
                ],
                &[post_bytes],
            )?;
            let post_pending = crate::backend::tpu::video_vae::PendingExec::new(
                post_ev,
                x,
                "image VAE post",
                None,
            );
            if let Some(prev) = pending.take() {
                prev.wait()?;
            }
            post_pending.wait()?;
            let out_buf = post_outs.pop().context("vae_post returned zero outputs")?;
            let out_bf16 = out_buf.download_bf16()?;
            drop(out_buf);
            ensure!(
                crate::format::tensors::bf16_finite(&out_bf16),
                "image VAE decoder produced non-finite value"
            );
            exec_ms += t_e.elapsed().as_secs_f64() * 1e3;

            let t_unpatch = Instant::now();
            for b in 0..active {
                let src = &out_bf16
                    [b * self.patches * self.patch_w..(b + 1) * self.patches * self.patch_w];
                let dst = &mut raw_tiles
                    [(chunk_start + b) * tile_pixels..(chunk_start + b + 1) * tile_pixels];
                unpatchify_vae_tile_bf16(
                    src,
                    dst,
                    (
                        self.tile_lh,
                        self.tile_lw,
                        self.vae_spec.out_channels,
                        self.vae_spec.spatial_ratio,
                    ),
                );
            }
            cpu_stitch_ms += t_unpatch.elapsed().as_secs_f64() * 1e3;
        }

        #[cfg(test)]
        drop(transposed_rotary);
        let hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;

        let t_stitch = Instant::now();
        let stitched = stitch_tiles_bf16(
            &raw_tiles,
            &self.tiles,
            self.vae_spec.out_channels,
            [canvas_h, canvas_w],
        )?;
        let pixels = canvas_h
            .checked_mul(canvas_w)
            .context("image VAE canvas pixel count overflow")?;
        let c_out = self.vae_spec.out_channels;
        ensure!(
            c_out == VAE_PIXEL_STD.len() && c_out == VAE_PIXEL_MEAN.len(),
            "image VAE out_channels {c_out} != pixel stats len {}",
            VAE_PIXEL_STD.len()
        );
        let (p0, rest) = stitched.split_at(pixels);
        let (p1, p2) = rest.split_at(pixels);
        let (s0, s1, s2) = (
            VAE_PIXEL_STD[0] as f32,
            VAE_PIXEL_STD[1] as f32,
            VAE_PIXEL_STD[2] as f32,
        );
        let (m0, m1, m2) = (
            VAE_PIXEL_MEAN[0] as f32,
            VAE_PIXEL_MEAN[1] as f32,
            VAE_PIXEL_MEAN[2] as f32,
        );
        let mut hwc = vec![0.0f32; pixels * c_out];
        for (((dst, &r), &g), &b) in hwc
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(p0)
            .zip(p1)
            .zip(p2)
        {
            let v0 = r.to_f32() * s0 + m0;
            let v1 = g.to_f32() * s1 + m1;
            let v2 = b.to_f32() * s2 + m2;
            ensure!(
                v0.is_finite() && v1.is_finite() && v2.is_finite(),
                "image VAE denormalized pixel is non-finite"
            );
            dst[0] = v0;
            dst[1] = v1;
            dst[2] = v2;
        }
        cpu_stitch_ms += t_stitch.elapsed().as_secs_f64() * 1e3;
        Ok((
            hwc,
            VaeDecodeReport {
                latent_extent: self.latent_extent,
                canvas_extent: self.canvas_extent,
                tile_count: self.tile_count,
                tile_batch: self.tile_batch,
                load_weights_ms: self.load_weights_ms,
                load_compile_ms: self.load_compile_ms,
                exec_ms,
                cpu_stitch_ms,
                hbm_before_bytes,
                hbm_after_drop_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            },
        ))
    }
}

/// Decodes normalized F32 NCHW image latents `[24, latent_h, latent_w]` to F32 RGB HWC `[H, W, 3]`,
/// matching CUDA `image_decode`.
pub fn image_decode(
    model: &Path,
    (ordinal, _runtime): (usize, &Path),
    extent: [usize; 2],
    normalized: &[f32],
) -> Result<Vec<f32>> {
    let dev = TpuDevice::open_default(ordinal)?;
    let (canvas, _) = image_decode_with_device(&dev, model, extent, normalized)?;
    Ok(canvas)
}

/// Decodes normalized F32 NCHW image latents on an open [`TpuDevice`] with telemetry.
pub fn image_decode_with_device(
    dev: &TpuDevice,
    model: &Path,
    extent: [usize; 2],
    normalized: &[f32],
) -> Result<(Vec<f32>, VaeDecodeReport)> {
    let t0 = Instant::now();
    let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
    let vae = TpuImageVae::load(dev, model, extent)?;
    let (hwc, mut report) = vae.decode(dev, normalized)?;
    drop(vae);
    report.hbm_before_bytes = hbm_before_bytes;
    report.hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
    report.elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((hwc, report))
}

/// F32 RGB HWC in `[0,255]` and caller posterior noise to normalized F32 NCHW latents and their spatial extent.
pub fn image_encode(
    model: &Path,
    (device, _runtime): (usize, &Path),
    extent: [usize; 2],
    rgb: &[f32],
    epsilon: &[f32],
) -> Result<(Vec<f32>, [usize; 2])> {
    let dev = TpuDevice::open_default(device)?;
    let (latents, shape, _) = image_encode_with_device(&dev, model, extent, rgb, epsilon)?;
    Ok((latents, shape))
}

struct VaeBlockHbmWeights {
    norm1: TpuBuffer,
    wq: TpuBuffer,
    bq: TpuBuffer,
    wk: TpuBuffer,
    bk: TpuBuffer,
    wv: TpuBuffer,
    bv: TpuBuffer,
    wout: TpuBuffer,
    bout: TpuBuffer,
    scale1: TpuBuffer,
    norm2: TpuBuffer,
    wff0: TpuBuffer,
    bff0: TpuBuffer,
    wff2: TpuBuffer,
    bff2: TpuBuffer,
    scale2: TpuBuffer,
}

struct VaeDecoderHbmWeights {
    post_quant_w: TpuBuffer,
    post_quant_b: TpuBuffer,
    proj_in_w: TpuBuffer,
    proj_in_b: TpuBuffer,
    register_tokens: TpuBuffer,
    blocks: Vec<VaeBlockHbmWeights>,
    norm_out_w: TpuBuffer,
    norm_out_b: TpuBuffer,
    proj_out_w: TpuBuffer,
    proj_out_b: TpuBuffer,
}

impl VaeDecoderHbmWeights {
    fn load(
        dev: &TpuDevice,
        ckpt: &MappedCheckpoint,
        spec: &ImageVaeSpec,
        patch_width: usize,
    ) -> Result<Self> {
        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        let c = spec.latent_channels;
        let d = spec.dim;
        let f = spec.ffn;
        let bf16_cap = spec
            .layers
            .checked_mul(12)
            .and_then(|v| v.checked_add(7))
            .context("image VAE BF16 tensor count overflow")?;
        // Declared in order `host_bf16`, `bf16_bufs`, `done_events` so drop awaits DMA before freeing buffers.
        let mut host_bf16: Vec<Vec<bf16>> = Vec::with_capacity(bf16_cap);
        let mut bf16_bufs: Vec<TpuBuffer> = Vec::with_capacity(bf16_cap);
        let mut done_events: Vec<TpuEvent> = Vec::with_capacity(bf16_cap);
        let mut queue_bf16 = |name: &str, file_shape: &[usize], tpu_dims: &[i64]| -> Result<()> {
            ensure!(
                !decoder_weight_is_raw_f32(name),
                "expected BF16-narrowed VAE weight, got raw F32 {name}"
            );
            let vals = crate::backend::tpu::video_vae::read_f32_cast_bf16(ckpt, name, file_shape)?;
            let idx = host_bf16.len();
            host_bf16.push(vals);
            let bytes = crate::backend::tpu::video_vae::bf16_as_le_bytes(&host_bf16[idx]);
            // SAFETY: `done_events` is declared after `bf16_bufs` and `host_bf16`, and awaited explicitly (and on drop).
            let (buf, ev) = unsafe { dev.upload_bf16_bytes_async(bytes, tpu_dims, sem, None)? };
            bf16_bufs.push(buf);
            done_events.push(ev);
            Ok(())
        };
        let read_f32 = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            ensure!(
                decoder_weight_is_raw_f32(name),
                "expected raw F32 VAE weight, got narrowed {name}"
            );
            read_f32_ckpt(ckpt, name, shape)
        };

        queue_bf16(
            "post_quant_conv.weight",
            &[c, c, 1, 1],
            &[c as i64, c as i64],
        )?;
        queue_bf16("post_quant_conv.bias", &[c], &[c as i64])?;
        queue_bf16("decoder.proj_in.weight", &[d, c], &[d as i64, c as i64])?;
        queue_bf16("decoder.proj_in.bias", &[d], &[d as i64])?;
        queue_bf16(
            "decoder.register_tokens",
            &[1, spec.registers, d],
            &[spec.registers as i64, d as i64],
        )?;

        let mut f32_blocks = Vec::with_capacity(spec.layers);
        for layer in 0..spec.layers {
            let p = format!("decoder.transformer_blocks.{layer}");
            queue_bf16(
                &format!("{p}.attn.to_q.weight"),
                &[d, d],
                &[d as i64, d as i64],
            )?;
            queue_bf16(&format!("{p}.attn.to_q.bias"), &[d], &[d as i64])?;
            queue_bf16(
                &format!("{p}.attn.to_k.weight"),
                &[d, d],
                &[d as i64, d as i64],
            )?;
            queue_bf16(&format!("{p}.attn.to_k.bias"), &[d], &[d as i64])?;
            queue_bf16(
                &format!("{p}.attn.to_v.weight"),
                &[d, d],
                &[d as i64, d as i64],
            )?;
            queue_bf16(&format!("{p}.attn.to_v.bias"), &[d], &[d as i64])?;
            queue_bf16(
                &format!("{p}.attn.to_out.0.weight"),
                &[d, d],
                &[d as i64, d as i64],
            )?;
            queue_bf16(&format!("{p}.attn.to_out.0.bias"), &[d], &[d as i64])?;
            queue_bf16(
                &format!("{p}.ff.net.0.proj.weight"),
                &[2 * f, d],
                &[(2 * f) as i64, d as i64],
            )?;
            queue_bf16(
                &format!("{p}.ff.net.0.proj.bias"),
                &[2 * f],
                &[(2 * f) as i64],
            )?;
            queue_bf16(
                &format!("{p}.ff.net.2.weight"),
                &[d, f],
                &[d as i64, f as i64],
            )?;
            queue_bf16(&format!("{p}.ff.net.2.bias"), &[d], &[d as i64])?;
            f32_blocks.push([
                read_f32(&format!("{p}.norm1.weight"), &[d])?,
                read_f32(&format!("{p}.scale1"), &[d])?,
                read_f32(&format!("{p}.norm2.weight"), &[d])?,
                read_f32(&format!("{p}.scale2"), &[d])?,
            ]);
        }
        queue_bf16(
            "decoder.proj_out.weight",
            &[patch_width, d],
            &[patch_width as i64, d as i64],
        )?;
        queue_bf16(
            "decoder.proj_out.bias",
            &[patch_width],
            &[patch_width as i64],
        )?;
        drop(queue_bf16);
        let norm_out_w_host = read_f32("decoder.norm_out.weight", &[d])?;
        let norm_out_b_host = read_f32("decoder.norm_out.bias", &[d])?;

        for ev in done_events.drain(..) {
            ev.wait().context("await image VAE weight host release")?;
        }
        drop(host_bf16);

        let mut bufs = bf16_bufs.into_iter();
        let mut next_buf = || bufs.next().context("missing staged image VAE BF16 buffer");
        let post_quant_w = next_buf()?;
        let post_quant_b = next_buf()?;
        let proj_in_w = next_buf()?;
        let proj_in_b = next_buf()?;
        let register_tokens = next_buf()?;

        let d_dims = [d as i64];
        let mut blocks = Vec::with_capacity(spec.layers);
        for [norm1_h, scale1_h, norm2_h, scale2_h] in f32_blocks {
            blocks.push(VaeBlockHbmWeights {
                norm1: dev.upload_f32(&norm1_h, &d_dims, sem)?,
                wq: next_buf()?,
                bq: next_buf()?,
                wk: next_buf()?,
                bk: next_buf()?,
                wv: next_buf()?,
                bv: next_buf()?,
                wout: next_buf()?,
                bout: next_buf()?,
                scale1: dev.upload_f32(&scale1_h, &d_dims, sem)?,
                norm2: dev.upload_f32(&norm2_h, &d_dims, sem)?,
                wff0: next_buf()?,
                bff0: next_buf()?,
                wff2: next_buf()?,
                bff2: next_buf()?,
                scale2: dev.upload_f32(&scale2_h, &d_dims, sem)?,
            });
        }
        let proj_out_w = next_buf()?;
        let proj_out_b = next_buf()?;
        let norm_out_w = dev.upload_f32(&norm_out_w_host, &d_dims, sem)?;
        let norm_out_b = dev.upload_f32(&norm_out_b_host, &d_dims, sem)?;

        for buf in [
            &post_quant_w,
            &post_quant_b,
            &proj_in_w,
            &proj_in_b,
            &register_tokens,
            &proj_out_w,
            &proj_out_b,
        ] {
            buf.await_ready()
                .context("await image VAE fixed BF16 weight")?;
        }
        for (layer, blk) in blocks.iter().enumerate() {
            for buf in [
                &blk.wq, &blk.bq, &blk.wk, &blk.bk, &blk.wv, &blk.bv, &blk.wout, &blk.bout,
                &blk.wff0, &blk.bff0, &blk.wff2, &blk.bff2,
            ] {
                buf.await_ready()
                    .with_context(|| format!("await image VAE block {layer} BF16 weight"))?;
            }
        }
        Ok(Self {
            post_quant_w,
            post_quant_b,
            proj_in_w,
            proj_in_b,
            register_tokens,
            blocks,
            norm_out_w,
            norm_out_b,
            proj_out_w,
            proj_out_b,
        })
    }
}

fn image_vae_block_runtime_bytes(spec: &ImageVaeSpec) -> u64 {
    let d = spec.dim as u64;
    let f = spec.ffn as u64;
    let f32_elems = 4 * d;
    let bf16_elems = 4 * d * d + 5 * d + 3 * f * d + 2 * f;
    f32_elems * 4 + bf16_elems * 2
}

fn image_vae_fixed_runtime_bytes(spec: &ImageVaeSpec, tokens: usize, patch_w: usize) -> u64 {
    let c = spec.latent_channels as u64;
    let d = spec.dim as u64;
    let r = spec.registers as u64;
    let pw = patch_w as u64;
    let bf16_elems =
        c * c + c + d * c + d + r * d + pw * d + pw + (tokens as u64) * (spec.rope_dims as u64);
    let f32_elems = 2 * d;
    bf16_elems * 2 + f32_elems * 4
}

pub(super) fn image_vae_total_weight_bytes(
    spec: &ImageVaeSpec,
    tokens: usize,
    patch_w: usize,
) -> u64 {
    image_vae_fixed_runtime_bytes(spec, tokens, patch_w)
        + image_vae_block_runtime_bytes(spec) * (spec.layers as u64)
}

pub(super) fn image_vae_block_workspace_bytes(
    spec: &ImageVaeSpec,
    batch: usize,
    tokens: usize,
) -> u64 {
    let b = batch as u64;
    let t = tokens as u64;
    let d = spec.dim as u64;
    let h = spec.heads as u64;
    let f = spec.ffn as u64;
    let per_tok = d.saturating_mul(10).saturating_add(f.saturating_mul(6));
    let base = b.saturating_mul(t).saturating_mul(per_tok);
    let attn = b
        .saturating_mul(h)
        .saturating_mul(t)
        .saturating_mul(t)
        .saturating_mul(6);
    base.saturating_add(attn).saturating_add(128 * 1024 * 1024)
}

/// Peak live activation buffers in HBM under depth-1 pipelining across `pre_exec`, `block_exec`, and `post_exec`.
pub(super) fn image_vae_live_act_hbm_bytes(
    spec: &ImageVaeSpec,
    tile_batch: usize,
    tokens: usize,
    patches: usize,
    patch_w: usize,
) -> u64 {
    let b = tile_batch as u64;
    let stream_bytes = b
        .saturating_mul(tokens as u64)
        .saturating_mul(spec.dim as u64)
        .saturating_mul(4);
    let post_bytes = b
        .saturating_mul(patches as u64)
        .saturating_mul(patch_w as u64)
        .saturating_mul(2);
    let z_bytes = b
        .saturating_mul(patches as u64)
        .saturating_mul(spec.latent_channels as u64)
        .saturating_mul(2);
    stream_bytes
        .saturating_mul(2)
        .saturating_add(stream_bytes.max(post_bytes).max(z_bytes))
}

/// Derives Image VAE tile batch size in `1..=tile_count` minimizing decode iterations under sensed `usable_hbm`.
pub(super) fn select_image_vae_tile_batch(
    spec: &ImageVaeSpec,
    tile_count: usize,
    tokens: usize,
    patches: usize,
    patch_w: usize,
    usable_hbm: u64,
) -> Result<usize> {
    ensure!(tile_count > 0, "image VAE tile_count must be positive");
    let total_weights = image_vae_total_weight_bytes(spec, tokens, patch_w);
    let mut best_b = 0usize;
    let mut best_iters = usize::MAX;
    for b in (1..=tile_count).rev() {
        let ws = image_vae_block_workspace_bytes(spec, b, tokens);
        let live_act = image_vae_live_act_hbm_bytes(spec, b, tokens, patches, patch_w);
        if total_weights.saturating_add(ws).saturating_add(live_act) <= usable_hbm {
            let iters = tile_count.div_ceil(b);
            if iters < best_iters || (iters == best_iters && b < best_b) {
                best_b = b;
                best_iters = iters;
            }
        }
    }
    if best_b == 0 {
        let min_ws = image_vae_block_workspace_bytes(spec, 1, tokens);
        let min_live = image_vae_live_act_hbm_bytes(spec, 1, tokens, patches, patch_w);
        bail!(
            "image VAE weights ({total_weights} B) + 1-tile workspace ({min_ws} B) + live activations ({min_live} B) exceed usable HBM ({usable_hbm} B)"
        );
    }
    Ok(best_b)
}

/// 2D ViT decoder rotary table `[tokens, rope_dims]` BF16: `[cos_h, cos_w, sin_h, sin_w]`.
pub(super) fn vae_2d_rotary_table(
    spec: &ImageVaeSpec,
    tile_lh: usize,
    tile_lw: usize,
) -> Result<Vec<bf16>> {
    #[cfg(not(test))]
    {
        vae_2d_rotary_table_inner(spec, tile_lh, tile_lw)
    }
    #[cfg(test)]
    {
        vae_2d_rotary_table_with_transpose(spec, tile_lh, tile_lw, false)
    }
}

#[cfg(test)]
pub(super) fn vae_2d_rotary_table_with_transpose(
    spec: &ImageVaeSpec,
    tile_lh: usize,
    tile_lw: usize,
    transpose_hw: bool,
) -> Result<Vec<bf16>> {
    vae_2d_rotary_table_inner(spec, tile_lh, tile_lw, transpose_hw)
}

fn vae_2d_rotary_table_inner(
    spec: &ImageVaeSpec,
    tile_lh: usize,
    tile_lw: usize,
    #[cfg(test)] transpose_hw: bool,
) -> Result<Vec<bf16>> {
    ensure!(
        spec.rope_dims.is_multiple_of(4)
            && spec.rope_theta.is_finite()
            && spec.rope_theta > 0.0
            && tile_lh > 0
            && tile_lw > 0,
        "invalid VAE 2D RoPE geometry"
    );
    let per_axis = spec.rope_dims / 4;
    let half = 2 * per_axis;
    let inv_freq: Vec<f32> = (0..per_axis)
        .map(|k| 1.0f32 / spec.rope_theta.powf((4 * k) as f32 / spec.rope_dims as f32))
        .collect();
    let tau = 2.0f32 * std::f32::consts::PI;
    let h_grid: Vec<f32> = (0..tile_lh)
        .map(|y| 2.0 * ((y as f32 + 0.5) / tile_lh as f32) - 1.0)
        .collect();
    let w_grid: Vec<f32> = (0..tile_lw)
        .map(|x| 2.0 * ((x as f32 + 0.5) / tile_lw as f32) - 1.0)
        .collect();

    let suffix = spec
        .registers
        .checked_add(1)
        .context("VAE 2D RoPE suffix overflow")?;
    let tokens = tile_lh
        .checked_mul(tile_lw)
        .and_then(|n| n.checked_add(suffix))
        .context("VAE 2D RoPE token count overflow")?;
    let table_elems = tokens
        .checked_mul(spec.rope_dims)
        .context("VAE 2D RoPE table size overflow")?;
    let mut table = Vec::with_capacity(table_elems);
    let mut angles = vec![0.0f32; half];
    for &hy in &h_grid {
        for &wx in &w_grid {
            #[cfg(not(test))]
            let (a0, a1) = (hy, wx);
            #[cfg(test)]
            let (a0, a1) = if transpose_hw { (wx, hy) } else { (hy, wx) };
            for k in 0..per_axis {
                angles[k] = tau * a0 * inv_freq[k];
                angles[per_axis + k] = tau * a1 * inv_freq[k];
            }
            table.extend(angles.iter().map(|a| bf16::from_f32(a.cos())));
            table.extend(angles.iter().map(|a| bf16::from_f32(a.sin())));
        }
    }
    for _ in 0..suffix {
        table.extend(std::iter::repeat_n(bf16::ONE, half));
        table.extend(std::iter::repeat_n(bf16::ZERO, half));
    }
    Ok(table)
}

/// Unpatchifies one decoded tile `[tile_lh * tile_lw, out_channels * ratio * ratio]` to planar `[out_channels, tile_h, tile_w]`.
pub(super) fn unpatchify_vae_tile_bf16(
    src: &[bf16],
    dst: &mut [bf16],
    (tile_lh, tile_lw, channels, ratio): (usize, usize, usize, usize),
) {
    let tile_h = tile_lh * ratio;
    let tile_w = tile_lw * ratio;
    let plane = tile_h * tile_w;
    let patch_w = channels * ratio * ratio;
    debug_assert_eq!(src.len(), tile_lh * tile_lw * patch_w);
    debug_assert_eq!(dst.len(), channels * plane);
    for ly in 0..tile_lh {
        for lx in 0..tile_lw {
            let tok = &src[(ly * tile_lw + lx) * patch_w..];
            for c in 0..channels {
                for py in 0..ratio {
                    let y = ly * ratio + py;
                    let dst_row = c * plane + y * tile_w + lx * ratio;
                    let src_row = (c * ratio + py) * ratio;
                    dst[dst_row..dst_row + ratio].copy_from_slice(&tok[src_row..src_row + ratio]);
                }
            }
        }
    }
}

pub(in crate::backend::tpu) fn validate_stitch_axis(
    starts: &[usize],
    overlaps: &[usize],
    tile_len: usize,
    canvas_len: usize,
    axis: &str,
) -> Result<()> {
    ensure!(
        !starts.is_empty() && tile_len > 0 && canvas_len > 0,
        "stitch_tiles invalid {axis} extent: tiles={} tile_len={tile_len} canvas_len={canvas_len}",
        starts.len()
    );
    ensure!(
        overlaps.len() == starts.len() - 1,
        "stitch_tiles {axis} overlap count {} != {}",
        overlaps.len(),
        starts.len() - 1
    );
    ensure!(
        starts[0] == 0,
        "stitch_tiles {axis} starts[0]={} must be 0",
        starts[0]
    );
    for (i, &overlap) in overlaps.iter().enumerate() {
        ensure!(
            overlap < tile_len,
            "stitch_tiles {axis} overlap[{i}]={overlap} >= tile_len={tile_len}"
        );
        let step = tile_len - overlap;
        let expected_next = starts[i]
            .checked_add(step)
            .with_context(|| format!("stitch_tiles {axis} start[{i}] overflow"))?;
        ensure!(
            starts[i + 1] == expected_next,
            "stitch_tiles {axis} start[{}]={} != expected {expected_next}",
            i + 1,
            starts[i + 1]
        );
        ensure!(
            starts[i + 1] < canvas_len,
            "stitch_tiles {axis} start[{}]={} >= canvas_len={canvas_len}",
            i + 1,
            starts[i + 1]
        );
    }
    let last_end = starts[starts.len() - 1]
        .checked_add(tile_len)
        .with_context(|| format!("stitch_tiles {axis} end overflow"))?;
    ensure!(
        last_end >= canvas_len,
        "stitch_tiles {axis} tiles end at {last_end} < canvas_len={canvas_len}"
    );
    Ok(())
}

/// Stitches raw planar BF16 tiles `[rows * cols, channels, tile_h, tile_w]` onto `[channels, canvas_h, canvas_w]`
/// with vertical blend against the raw tile above followed by horizontal blend against the raw tile to the left.
pub(crate) fn stitch_tiles_bf16(
    tiles_data: &[bf16],
    tiles: &VaeTiles,
    channels: usize,
    canvas_extent: [usize; 2],
) -> Result<Vec<bf16>> {
    let [canvas_h, canvas_w] = canvas_extent;
    let row_starts = &tiles.rows.0;
    let row_overlaps = &tiles.rows.1;
    let col_starts = &tiles.cols.0;
    let col_overlaps = &tiles.cols.1;
    let rows = row_starts.len();
    let cols = col_starts.len();
    let tile_h = tiles.height;
    let tile_w = tiles.width;

    ensure!(channels > 0, "stitch_tiles_bf16 channels must be positive");
    validate_stitch_axis(row_starts, row_overlaps, tile_h, canvas_h, "row")?;
    validate_stitch_axis(col_starts, col_overlaps, tile_w, canvas_w, "col")?;

    let tile_plane = tile_h
        .checked_mul(tile_w)
        .context("stitch_tiles_bf16 tile plane overflow")?;
    let tile_size = channels
        .checked_mul(tile_plane)
        .context("stitch_tiles_bf16 tile size overflow")?;
    let tile_count = rows
        .checked_mul(cols)
        .context("stitch_tiles_bf16 tile count overflow")?;
    let expected_tiles_len = tile_count
        .checked_mul(tile_size)
        .context("stitch_tiles_bf16 total tile length overflow")?;
    ensure!(
        tiles_data.len() == expected_tiles_len,
        "stitch_tiles_bf16 tile buffer length mismatch: got {} expected {expected_tiles_len}",
        tiles_data.len()
    );
    let canvas_plane = canvas_h
        .checked_mul(canvas_w)
        .context("stitch_tiles_bf16 canvas plane overflow")?;
    let canvas_len = channels
        .checked_mul(canvas_plane)
        .context("stitch_tiles_bf16 canvas length overflow")?;

    let row_spans: Vec<(usize, usize, usize, usize)> = (0..rows)
        .map(|r| {
            let start = row_starts[r];
            let end = if r + 1 < rows {
                row_starts[r + 1]
            } else {
                canvas_h
            };
            let len = end - start;
            let (ov, above_y0) = if r > 0 {
                let full_ov = row_overlaps[r - 1];
                (full_ov.min(len), tile_h - full_ov)
            } else {
                (0, 0)
            };
            (start, len, ov, above_y0)
        })
        .collect();
    let row_weights: Vec<Vec<crate::backend::tpu::video_vae::BlendWeights>> = (0..rows)
        .map(|r| {
            let ov = row_spans[r].2;
            if r > 0 && ov > 0 {
                let full_ov = row_overlaps[r - 1];
                (0..ov)
                    .map(|y| crate::backend::tpu::video_vae::BlendWeights::new(y, full_ov))
                    .collect()
            } else {
                Vec::new()
            }
        })
        .collect();

    let col_spans: Vec<(usize, usize, usize, usize)> = (0..cols)
        .map(|c_tile| {
            let start = col_starts[c_tile];
            let end = if c_tile + 1 < cols {
                col_starts[c_tile + 1]
            } else {
                canvas_w
            };
            let len = end - start;
            let (ov, left_x0) = if c_tile > 0 {
                let full_ov = col_overlaps[c_tile - 1];
                (full_ov.min(len), tile_w - full_ov)
            } else {
                (0, 0)
            };
            (start, len, ov, left_x0)
        })
        .collect();
    let col_weights: Vec<Vec<crate::backend::tpu::video_vae::BlendWeights>> = (0..cols)
        .map(|c_tile| {
            let ov = col_spans[c_tile].2;
            if c_tile > 0 && ov > 0 {
                let full_ov = col_overlaps[c_tile - 1];
                (0..ov)
                    .map(|x| crate::backend::tpu::video_vae::BlendWeights::new(x, full_ov))
                    .collect()
            } else {
                Vec::new()
            }
        })
        .collect();

    let mut canvas = vec![bf16::ZERO; canvas_len];
    for (ch, canvas_ch) in canvas.chunks_exact_mut(canvas_plane).enumerate() {
        let ch_tile_off = ch * tile_plane;
        for (r, &(row_start, r_len, v_ov, above_y0)) in row_spans.iter().enumerate() {
            let r_w = &row_weights[r];
            for (c_tile, &(col_start, c_len, h_ov, left_x0)) in col_spans.iter().enumerate() {
                let c_w = &col_weights[c_tile];
                let cur_base = (r * cols + c_tile) * tile_size + ch_tile_off;
                let above_base = if v_ov > 0 {
                    ((r - 1) * cols + c_tile) * tile_size + ch_tile_off
                } else {
                    0
                };
                let left_base = if h_ov > 0 {
                    (r * cols + c_tile - 1) * tile_size + ch_tile_off
                } else {
                    0
                };

                // Rows `0..v_ov`: vertical blend against tile above, then horizontal blend on `0..h_ov`.
                for (y, &vy) in r_w.iter().enumerate() {
                    let dst_off = (row_start + y) * canvas_w + col_start;
                    let dst_row = &mut canvas_ch[dst_off..dst_off + c_len];
                    let cur_off = cur_base + y * tile_w;
                    let cur_row = &tiles_data[cur_off..cur_off + c_len];
                    let above_off = above_base + (above_y0 + y) * tile_w;
                    let above_row = &tiles_data[above_off..above_off + c_len];
                    if h_ov > 0 {
                        let left_off = left_base + y * tile_w + left_x0;
                        let left_ov = &tiles_data[left_off..left_off + h_ov];
                        for ((((dst, &cur), &above), &left), &hx) in dst_row[..h_ov]
                            .iter_mut()
                            .zip(&cur_row[..h_ov])
                            .zip(&above_row[..h_ov])
                            .zip(left_ov)
                            .zip(c_w)
                        {
                            let vert = vy.apply(above, cur);
                            *dst = hx.apply(left, vert);
                        }
                    }
                    for ((dst, &cur), &above) in dst_row[h_ov..]
                        .iter_mut()
                        .zip(&cur_row[h_ov..])
                        .zip(&above_row[h_ov..])
                    {
                        *dst = vy.apply(above, cur);
                    }
                }

                // Rows `v_ov..r_len`: horizontal blend on `0..h_ov`, contiguous copy on `h_ov..c_len`.
                for y in v_ov..r_len {
                    let dst_off = (row_start + y) * canvas_w + col_start;
                    let dst_row = &mut canvas_ch[dst_off..dst_off + c_len];
                    let cur_off = cur_base + y * tile_w;
                    let cur_row = &tiles_data[cur_off..cur_off + c_len];
                    if h_ov > 0 {
                        let left_off = left_base + y * tile_w + left_x0;
                        let left_ov = &tiles_data[left_off..left_off + h_ov];
                        for (((dst, &cur), &left), &hx) in dst_row[..h_ov]
                            .iter_mut()
                            .zip(&cur_row[..h_ov])
                            .zip(left_ov)
                            .zip(c_w)
                        {
                            *dst = hx.apply(left, cur);
                        }
                    }
                    dst_row[h_ov..].copy_from_slice(&cur_row[h_ov..]);
                }
            }
        }
    }
    Ok(canvas)
}
