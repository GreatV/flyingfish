//! Single-frame causal 3D CNN H3-Image VAE encoder on TPU (published F32, `dt = kt - 1`).

#[cfg(not(test))]
use super::hlo::{emit_h3_vae_enc_conv_in, emit_h3_vae_enc_downsample, emit_h3_vae_enc_out_head};
#[cfg(test)]
use super::hlo::{
    emit_h3_vae_enc_conv_in_with_pad, emit_h3_vae_enc_downsample_with_pad,
    emit_h3_vae_enc_out_head_with_pad,
};
use super::{
    TpuBuffer, TpuDevice, TpuExecutable,
    dit_block::read_f32_ckpt,
    hlo::{VaeEncResnetHloSpec, emit_h3_vae_enc_resnet},
    pjrt::HostSemantics,
};
use crate::{
    checkpoint::MappedCheckpoint,
    minimax_h3::{ImageVaeSpec, VAE_PIXEL_MEAN, VAE_PIXEL_STD, VaeTiles},
};
use anyhow::{Context, Result, ensure};
use half::f16;
use serde::Serialize;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs,
    path::Path,
    time::Instant,
};

const VAE_ENC_MAX_TILE_BATCH: usize = 8;

/// Optional overrides for discriminating VAE encoder gate controls.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct VaeEncodeOptions {
    /// Replaces 1-px spatial reflect padding with zero padding across all encoder convolutions.
    pub zero_pad_control: bool,
    /// Reads temporal slice `dt = 0` instead of active `dt = 2` for `encoder.conv_in.weight`.
    pub wrong_conv_in_dt0: bool,
}

#[cfg(not(test))]
type EncCacheKey = (usize, usize, usize);
#[cfg(test)]
type EncCacheKey = (usize, usize, usize, bool);

#[derive(Clone, Debug, Serialize)]
pub struct VaeEncodeReport {
    pub input_extent: [usize; 2],
    pub crop_extent: [usize; 2],
    pub latent_extent: [usize; 2],
    pub output_extent: [usize; 2],
    pub tile_count: usize,
    pub tile_batch: usize,
    pub load_weights_ms: f64,
    pub compile_ms: f64,
    pub exec_ms: f64,
    pub cpu_post_ms: f64,
    pub hbm_before_bytes: i64,
    pub hbm_after_drop_bytes: i64,
    pub elapsed_ms: f64,
}

struct ResnetHbmWeights {
    gn1_w: TpuBuffer,
    gn1_b: TpuBuffer,
    c1_w: TpuBuffer,
    c1_b: TpuBuffer,
    gn2_w: TpuBuffer,
    gn2_b: TpuBuffer,
    c2_w: TpuBuffer,
    c2_b: TpuBuffer,
    shortcut: Option<(TpuBuffer, TpuBuffer)>,
}

struct DownBlockWeights {
    in_ch: usize,
    out_ch: usize,
    resnets: Vec<ResnetHbmWeights>,
    downsample: Option<(TpuBuffer, TpuBuffer)>,
}

struct EncTileExecs {
    conv_in: TpuExecutable,
    resnets: BTreeMap<(usize, usize, usize, usize), TpuExecutable>,
    downsamples: BTreeMap<(usize, usize, usize), TpuExecutable>,
    out_head: TpuExecutable,
}

/// Resident HBM single-frame F32 H3-Image VAE encoder (`~240 MB` active temporal-slice weights).
pub struct TpuImageVaeEncoder {
    spec: ImageVaeSpec,
    conv_in_w: TpuBuffer,
    #[cfg(test)]
    conv_in_w_dt0: TpuBuffer,
    conv_in_b: TpuBuffer,
    down_blocks: Vec<DownBlockWeights>,
    norm_out_w: TpuBuffer,
    norm_out_b: TpuBuffer,
    conv_out_w: TpuBuffer,
    conv_out_b: TpuBuffer,
    quant_conv_w: TpuBuffer,
    quant_conv_b: TpuBuffer,
    exec_cache: BTreeMap<EncCacheKey, EncTileExecs>,
    load_weights_ms: f64,
}

fn extract_conv3d_temporal_slice_f32(
    bytes: &[u8],
    (out_ch, in_ch, kt, kh, kw): (usize, usize, usize, usize, usize),
    dt: usize,
    name: &str,
) -> Result<Vec<f32>> {
    ensure!(dt < kt, "temporal slice {dt} >= kt {kt} for {name}");
    let plane = kh
        .checked_mul(kw)
        .context("VAE encoder conv3d kernel plane overflow")?;
    let pairs = out_ch
        .checked_mul(in_ch)
        .context("VAE encoder conv3d channel pair overflow")?;
    let slice_elems = pairs
        .checked_mul(plane)
        .context("VAE encoder conv3d slice extent overflow")?;
    let total_elems = slice_elems
        .checked_mul(kt)
        .context("VAE encoder conv3d total extent overflow")?;
    let expected_bytes = total_elems
        .checked_mul(4)
        .context("VAE encoder conv3d byte length overflow")?;
    ensure!(
        bytes.len() == expected_bytes,
        "tensor {name} byte len {} != expected {expected_bytes}",
        bytes.len()
    );
    let chunks = bytes.as_chunks::<4>().0;
    let mut out = Vec::with_capacity(slice_elems);
    if kt == 1 {
        for &chunk in chunks {
            let v = f32::from_le_bytes(chunk);
            ensure!(v.is_finite(), "tensor {name} contains non-finite value");
            out.push(v);
        }
        return Ok(out);
    }
    let frame_stride = kt
        .checked_mul(plane)
        .context("VAE encoder conv3d frame stride overflow")?;
    let dt_off = dt
        .checked_mul(plane)
        .context("VAE encoder conv3d temporal offset overflow")?;
    for pair in 0..pairs {
        let pair_base = pair * frame_stride;
        let pair_chunks = &chunks[pair_base..pair_base + frame_stride];
        for (idx, &chunk) in pair_chunks.iter().enumerate() {
            let v = f32::from_le_bytes(chunk);
            ensure!(v.is_finite(), "tensor {name} contains non-finite value");
            if idx >= dt_off && idx < dt_off + plane {
                out.push(v);
            }
        }
    }
    Ok(out)
}

fn read_conv3d_temporal_slice_f32(
    ckpt: &MappedCheckpoint,
    name: &str,
    (out_ch, in_ch, kt, kh, kw): (usize, usize, usize, usize, usize),
    dt: usize,
) -> Result<Vec<f32>> {
    ensure!(dt < kt, "temporal slice {dt} >= kt {kt} for {name}");
    let view = ckpt.tensor(name)?;
    ensure!(
        view.dtype() == safetensors::Dtype::F32,
        "tensor {name} dtype {:?} != F32",
        view.dtype()
    );
    let expected = [out_ch, in_ch, kt, kh, kw];
    ensure!(
        view.shape() == expected,
        "tensor {name} shape {:?} != {expected:?}",
        view.shape()
    );
    let out =
        extract_conv3d_temporal_slice_f32(view.data(), (out_ch, in_ch, kt, kh, kw), dt, name)?;
    Ok(out)
}

impl TpuImageVaeEncoder {
    /// Loads single-frame active F32 encoder weights (`dt = kt - 1`) into TPU HBM.
    pub fn load(dev: &TpuDevice, model: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let vae_dir = model.join("vae_diffusers");
        let spec = ImageVaeSpec::parse(&serde_json::from_slice(&fs::read(
            vae_dir.join("config.json"),
        )?)?)?;
        let ckpt = MappedCheckpoint::open_component(&vae_dir, "diffusion_pytorch_model")?;
        let _manifest = ckpt.minimax_h3_image_vae_manifest(&spec)?;
        let sem = HostSemantics::ImmutableOnlyDuringCall;

        let upload_1d = |name: &str, len: usize| -> Result<TpuBuffer> {
            let v = read_f32_ckpt(&ckpt, name, &[len])?;
            dev.upload_f32(&v, &[len as i64], sem)
        };
        let upload_conv = |name: &str,
                           (oc, ic, kt, kh, kw): (usize, usize, usize, usize, usize),
                           dt: usize|
         -> Result<TpuBuffer> {
            let v = read_conv3d_temporal_slice_f32(&ckpt, name, (oc, ic, kt, kh, kw), dt)?;
            dev.upload_f32(&v, &[oc as i64, ic as i64, kh as i64, kw as i64], sem)
        };

        let c0 = spec.block_out_channels[0];
        let conv_in_w = upload_conv("encoder.conv_in.weight", (c0, spec.in_channels, 3, 3, 3), 2)?;
        #[cfg(test)]
        let conv_in_w_dt0 =
            upload_conv("encoder.conv_in.weight", (c0, spec.in_channels, 3, 3, 3), 0)?;
        let conv_in_b = upload_1d("encoder.conv_in.bias", c0)?;

        let mut down_blocks = Vec::with_capacity(spec.block_out_channels.len());
        let mut prev_ch = c0;
        for (bi, &out_ch) in spec.block_out_channels.iter().enumerate() {
            let mut resnets = Vec::with_capacity(spec.layers_per_block);
            let mut cur_in = prev_ch;
            for ri in 0..spec.layers_per_block {
                let p = format!("encoder.down_blocks.{bi}.resnets.{ri}");
                let shortcut = if cur_in != out_ch {
                    let sw = upload_conv(
                        &format!("{p}.conv_shortcut.weight"),
                        (out_ch, cur_in, 1, 1, 1),
                        0,
                    )?;
                    let sb = upload_1d(&format!("{p}.conv_shortcut.bias"), out_ch)?;
                    Some((sw, sb))
                } else {
                    None
                };
                resnets.push(ResnetHbmWeights {
                    gn1_w: upload_1d(&format!("{p}.norm1.weight"), cur_in)?,
                    gn1_b: upload_1d(&format!("{p}.norm1.bias"), cur_in)?,
                    c1_w: upload_conv(&format!("{p}.conv1.weight"), (out_ch, cur_in, 3, 3, 3), 2)?,
                    c1_b: upload_1d(&format!("{p}.conv1.bias"), out_ch)?,
                    gn2_w: upload_1d(&format!("{p}.norm2.weight"), out_ch)?,
                    gn2_b: upload_1d(&format!("{p}.norm2.bias"), out_ch)?,
                    c2_w: upload_conv(&format!("{p}.conv2.weight"), (out_ch, out_ch, 3, 3, 3), 2)?,
                    c2_b: upload_1d(&format!("{p}.conv2.bias"), out_ch)?,
                    shortcut,
                });
                cur_in = out_ch;
            }
            let sf = spec.spatial_factors[bi];
            let tf = spec.temporal_factors[bi];
            let downsample = if sf * tf > 1 {
                ensure!(
                    sf == 2,
                    "TPU single-frame VAE encoder requires spatial_factor 2 on downsampler block {bi}, got {sf}"
                );
                let p = format!("encoder.down_blocks.{bi}.downsamplers.0.conv");
                let dw = upload_conv(&format!("{p}.weight"), (out_ch, out_ch, 3, 3, 3), 2)?;
                let db = upload_1d(&format!("{p}.bias"), out_ch)?;
                Some((dw, db))
            } else {
                None
            };
            down_blocks.push(DownBlockWeights {
                in_ch: prev_ch,
                out_ch,
                resnets,
                downsample,
            });
            prev_ch = out_ch;
        }

        let last_ch = *spec
            .block_out_channels
            .last()
            .context("VAE encoder block_out_channels empty")?;
        let mom_ch = 2 * spec.latent_channels;
        let norm_out_w = upload_1d("encoder.norm_out.weight", last_ch)?;
        let norm_out_b = upload_1d("encoder.norm_out.bias", last_ch)?;
        let conv_out_w = upload_conv("encoder.conv_out.weight", (mom_ch, last_ch, 3, 3, 3), 2)?;
        let conv_out_b = upload_1d("encoder.conv_out.bias", mom_ch)?;
        let quant_conv_w = upload_conv("quant_conv.weight", (mom_ch, mom_ch, 1, 1, 1), 0)?;
        let quant_conv_b = upload_1d("quant_conv.bias", mom_ch)?;

        Ok(Self {
            spec,
            conv_in_w,
            #[cfg(test)]
            conv_in_w_dt0,
            conv_in_b,
            down_blocks,
            norm_out_w,
            norm_out_b,
            conv_out_w,
            conv_out_b,
            quant_conv_w,
            quant_conv_b,
            exec_cache: BTreeMap::new(),
            load_weights_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    pub fn load_weights_ms(&self) -> f64 {
        self.load_weights_ms
    }

    /// Encodes F32 RGB HWC in `[0, 255]` and caller posterior noise `[24, H/16, W/16]` into
    /// normalized F32 NCHW latents cropped to whole `2x2` patches, matching CUDA `image_encode`.
    pub fn encode(
        &mut self,
        dev: &TpuDevice,
        extent: [usize; 2],
        rgb_hwc: &[f32],
        epsilon: &[f32],
    ) -> Result<(Vec<f32>, [usize; 2], VaeEncodeReport)> {
        #[cfg(not(test))]
        {
            self.encode_inner(dev, extent, rgb_hwc, epsilon)
        }
        #[cfg(test)]
        {
            self.encode_with_controls(dev, extent, rgb_hwc, epsilon, &VaeEncodeOptions::default())
        }
    }

    #[cfg(test)]
    pub(crate) fn encode_with_controls(
        &mut self,
        dev: &TpuDevice,
        extent: [usize; 2],
        rgb_hwc: &[f32],
        epsilon: &[f32],
        opts: &VaeEncodeOptions,
    ) -> Result<(Vec<f32>, [usize; 2], VaeEncodeReport)> {
        self.encode_inner(dev, extent, rgb_hwc, epsilon, opts)
    }

    fn encode_inner(
        &mut self,
        dev: &TpuDevice,
        extent: [usize; 2],
        rgb_hwc: &[f32],
        epsilon: &[f32],
        #[cfg(test)] opts: &VaeEncodeOptions,
    ) -> Result<(Vec<f32>, [usize; 2], VaeEncodeReport)> {
        let t0 = Instant::now();
        let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
        let ratio = self.spec.spatial_ratio;
        let c_in = self.spec.in_channels;
        let c_lat = self.spec.latent_channels;
        let c_mom = 2 * c_lat;

        let ([crop_h, crop_w], [lat_h, lat_w], [out_h, out_w]) =
            validate_encode_shape(ratio, c_in, c_lat, extent, rgb_hwc.len(), epsilon.len())?;
        ensure!(
            rgb_hwc
                .iter()
                .all(|v| v.is_finite() && (0.0..=255.0).contains(v)),
            "VAE encoder RGB extent or range invalid"
        );
        ensure!(
            epsilon.iter().all(|v| v.is_finite()),
            "VAE encoder posterior noise is non-finite"
        );

        let tiles = VaeTiles::released(&self.spec.single_frame(), crop_h, crop_w)?;
        let tile_rows = tiles.rows.0.len();
        let tile_cols = tiles.cols.0.len();
        let tile_count = tile_rows * tile_cols;
        let tile_h = tiles.height;
        let tile_w = tiles.width;
        let tile_lh = tile_h / ratio;
        let tile_lw = tile_w / ratio;
        let tile_batch = tile_count.min(VAE_ENC_MAX_TILE_BATCH);

        #[cfg(not(test))]
        let key = (tile_batch, tile_h, tile_w);
        #[cfg(test)]
        let key = (tile_batch, tile_h, tile_w, opts.zero_pad_control);
        let mut compile_ms = 0.0f64;
        if let Entry::Vacant(slot) = self.exec_cache.entry(key) {
            let tc = Instant::now();
            #[cfg(not(test))]
            let conv_in_mlir = emit_h3_vae_enc_conv_in(
                tile_batch,
                (c_in, self.spec.block_out_channels[0]),
                (tile_h, tile_w),
            )?;
            #[cfg(test)]
            let conv_in_mlir = emit_h3_vae_enc_conv_in_with_pad(
                tile_batch,
                (c_in, self.spec.block_out_channels[0]),
                (tile_h, tile_w),
                opts.zero_pad_control,
            )?;
            let conv_in = dev.compile_mlir(&conv_in_mlir)?;
            let mut resnets = BTreeMap::new();
            let mut downsamples = BTreeMap::new();
            let (mut cur_h, mut cur_w) = (tile_h, tile_w);
            for blk in &self.down_blocks {
                let mut cur_in = blk.in_ch;
                for _ in 0..blk.resnets.len() {
                    let rkey = (cur_in, blk.out_ch, cur_h, cur_w);
                    if let Entry::Vacant(rslot) = resnets.entry(rkey) {
                        rslot.insert(dev.compile_mlir(&emit_h3_vae_enc_resnet(
                            &VaeEncResnetHloSpec {
                                batch: tile_batch,
                                in_ch: cur_in,
                                out_ch: blk.out_ch,
                                h: cur_h,
                                w: cur_w,
                                groups: self.spec.groups,
                                eps: self.spec.encoder_eps,
                                #[cfg(test)]
                                zero_pad: opts.zero_pad_control,
                            },
                        )?)?);
                    }
                    cur_in = blk.out_ch;
                }
                if blk.downsample.is_some() {
                    let dkey = (blk.out_ch, cur_h, cur_w);
                    if let Entry::Vacant(dslot) = downsamples.entry(dkey) {
                        #[cfg(not(test))]
                        let ds_mlir =
                            emit_h3_vae_enc_downsample(tile_batch, blk.out_ch, (cur_h, cur_w))?;
                        #[cfg(test)]
                        let ds_mlir = emit_h3_vae_enc_downsample_with_pad(
                            tile_batch,
                            blk.out_ch,
                            (cur_h, cur_w),
                            opts.zero_pad_control,
                        )?;
                        dslot.insert(dev.compile_mlir(&ds_mlir)?);
                    }
                    cur_h /= 2;
                    cur_w /= 2;
                }
            }
            ensure!(
                cur_h == tile_lh && cur_w == tile_lw,
                "VAE encoder spatial trace mismatch: ({cur_h},{cur_w}) != ({tile_lh},{tile_lw})"
            );
            let last_ch = *self
                .spec
                .block_out_channels
                .last()
                .context("block_out_channels empty")?;
            #[cfg(not(test))]
            let out_head_mlir = emit_h3_vae_enc_out_head(
                tile_batch,
                (last_ch, c_mom),
                (tile_lh, tile_lw),
                (self.spec.groups, self.spec.encoder_eps),
            )?;
            #[cfg(test)]
            let out_head_mlir = emit_h3_vae_enc_out_head_with_pad(
                tile_batch,
                (last_ch, c_mom),
                (tile_lh, tile_lw),
                (
                    self.spec.groups,
                    self.spec.encoder_eps,
                    opts.zero_pad_control,
                ),
            )?;
            let out_head = dev.compile_mlir(&out_head_mlir)?;
            compile_ms = tc.elapsed().as_secs_f64() * 1e3;
            slot.insert(EncTileExecs {
                conv_in,
                resnets,
                downsamples,
                out_head,
            });
        }
        let execs = self
            .exec_cache
            .get(&key)
            .context("VAE encoder exec set missing from cache")?;

        // Extract and normalize all tiles to NCHW F32.
        let te = Instant::now();
        let tile_plane = tile_h
            .checked_mul(tile_w)
            .context("VAE encoder tile plane overflow")?;
        let tile_in_elems = c_in
            .checked_mul(tile_plane)
            .context("VAE encoder tile input extent overflow")?;
        let tile_mom_elems = c_mom
            .checked_mul(tile_lh)
            .and_then(|v| v.checked_mul(tile_lw))
            .context("VAE encoder tile moments extent overflow")?;
        let total_mom_elems = tile_count
            .checked_mul(tile_mom_elems)
            .context("VAE encoder total moments extent overflow")?;
        let mut all_tile_moments = Vec::with_capacity(total_mom_elems);
        let mut coords = Vec::with_capacity(tile_count);
        for &y0 in &tiles.rows.0 {
            for &x0 in &tiles.cols.0 {
                coords.push((y0, x0));
            }
        }
        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        #[cfg(not(test))]
        let conv_in_w = &self.conv_in_w;
        #[cfg(test)]
        let conv_in_w = if opts.wrong_conv_in_dt0 {
            &self.conv_in_w_dt0
        } else {
            &self.conv_in_w
        };
        let batch_in_elems = tile_batch
            .checked_mul(tile_in_elems)
            .context("VAE encoder batch input extent overflow")?;
        let mut batch_in = vec![0.0f32; batch_in_elems];
        let conv_in_bytes =
            checked_f32_bytes(tile_batch, self.spec.block_out_channels[0], tile_h, tile_w)?;
        let out_head_bytes = tile_batch
            .checked_mul(tile_mom_elems)
            .and_then(|v| v.checked_mul(4))
            .context("VAE encoder out_head byte length overflow")?;
        let chunk_ops_cap = 2 + self.down_blocks.len() * (self.spec.layers_per_block + 1);

        for chunk in coords.chunks(tile_batch) {
            let valid = chunk.len();
            for (bi, &(y0, x0)) in chunk.iter().enumerate() {
                let dst = &mut batch_in[bi * tile_in_elems..(bi + 1) * tile_in_elems];
                for y in 0..tile_h {
                    let src_y = y0 + y;
                    for x in 0..tile_w {
                        let src_x = x0 + x;
                        let pix = (src_y * extent[1] + src_x) * c_in;
                        let off = y * tile_w + x;
                        for ch in 0..c_in {
                            dst[ch * tile_plane + off] = (rgb_hwc[pix + ch] / 255.0
                                - VAE_PIXEL_MEAN[ch] as f32)
                                / VAE_PIXEL_STD[ch] as f32;
                        }
                    }
                }
            }
            zero_unused_tile_slots(&mut batch_in, valid, tile_in_elems);
            let x_buf = dev.upload_f32(
                &batch_in,
                &[tile_batch as i64, c_in as i64, tile_h as i64, tile_w as i64],
                sem,
            )?;
            let mut events = Vec::with_capacity(chunk_ops_cap);
            let (mut conv_outs, conv_ev) = execs
                .conv_in
                .execute_async(&[&x_buf, conv_in_w, &self.conv_in_b], &[conv_in_bytes])?;
            events.push(conv_ev);
            let mut h = conv_outs
                .pop()
                .context("VAE encoder conv_in returned zero outputs")?;
            drop(x_buf);

            let (mut cur_h, mut cur_w) = (tile_h, tile_w);
            for blk in &self.down_blocks {
                let mut cur_in = blk.in_ch;
                for rn in &blk.resnets {
                    let rexec = execs
                        .resnets
                        .get(&(cur_in, blk.out_ch, cur_h, cur_w))
                        .context("missing VAE encoder resnet executable")?;
                    let out_bytes = checked_f32_bytes(tile_batch, blk.out_ch, cur_h, cur_w)?;
                    let (mut outs, ev) = if let Some((ref sw, ref sb)) = rn.shortcut {
                        let args = [
                            &h, &rn.gn1_w, &rn.gn1_b, &rn.c1_w, &rn.c1_b, &rn.gn2_w, &rn.gn2_b,
                            &rn.c2_w, &rn.c2_b, sw, sb,
                        ];
                        rexec.execute_async(&args, &[out_bytes])?
                    } else {
                        let args = [
                            &h, &rn.gn1_w, &rn.gn1_b, &rn.c1_w, &rn.c1_b, &rn.gn2_w, &rn.gn2_b,
                            &rn.c2_w, &rn.c2_b,
                        ];
                        rexec.execute_async(&args, &[out_bytes])?
                    };
                    events.push(ev);
                    h = outs
                        .pop()
                        .context("VAE encoder resnet returned zero outputs")?;
                    cur_in = blk.out_ch;
                }
                if let Some((ref dw, ref db)) = blk.downsample {
                    let dexec = execs
                        .downsamples
                        .get(&(blk.out_ch, cur_h, cur_w))
                        .context("missing VAE encoder downsample executable")?;
                    cur_h /= 2;
                    cur_w /= 2;
                    let out_bytes = checked_f32_bytes(tile_batch, blk.out_ch, cur_h, cur_w)?;
                    let (mut outs, ev) = dexec.execute_async(&[&h, dw, db], &[out_bytes])?;
                    events.push(ev);
                    h = outs
                        .pop()
                        .context("VAE encoder downsample returned zero outputs")?;
                }
            }

            let (mut mom_outs, head_ev) = execs.out_head.execute_async(
                &[
                    &h,
                    &self.norm_out_w,
                    &self.norm_out_b,
                    &self.conv_out_w,
                    &self.conv_out_b,
                    &self.quant_conv_w,
                    &self.quant_conv_b,
                ],
                &[out_head_bytes],
            )?;
            events.push(head_ev);
            let mom_buf = mom_outs
                .pop()
                .context("VAE encoder out_head returned zero outputs")?;
            drop(h);
            let mom_host = mom_buf.download_f32()?;
            drop(mom_buf);
            for ev in events {
                ev.wait()?;
            }
            all_tile_moments.extend_from_slice(&mom_host[..valid * tile_mom_elems]);
        }
        let exec_ms = te.elapsed().as_secs_f64() * 1e3;

        let tpost = Instant::now();
        let latent_tiles = VaeTiles {
            height: tile_lh,
            width: tile_lw,
            rows: (
                tiles.rows.0.iter().map(|&v| v / ratio).collect(),
                tiles.rows.1.iter().map(|&v| v / ratio).collect(),
            ),
            cols: (
                tiles.cols.0.iter().map(|&v| v / ratio).collect(),
                tiles.cols.1.iter().map(|&v| v / ratio).collect(),
            ),
        };
        let moments = stitch_tiles_f32(&all_tile_moments, &latent_tiles, c_mom, [lat_h, lat_w])?;
        let normalized = sample_crop_normalize_posterior(
            &moments,
            epsilon,
            [lat_h, lat_w],
            [out_h, out_w],
            (&self.spec.latents_mean, &self.spec.latents_std),
        )?;
        let cpu_post_ms = tpost.elapsed().as_secs_f64() * 1e3;
        let hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;

        Ok((
            normalized,
            [out_h, out_w],
            VaeEncodeReport {
                input_extent: extent,
                crop_extent: [crop_h, crop_w],
                latent_extent: [lat_h, lat_w],
                output_extent: [out_h, out_w],
                tile_count,
                tile_batch,
                load_weights_ms: self.load_weights_ms,
                compile_ms,
                exec_ms,
                cpu_post_ms,
                hbm_before_bytes,
                hbm_after_drop_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            },
        ))
    }
}

/// One-shot TPU VAE encode on an open [`TpuDevice`].
pub fn image_encode_with_device(
    dev: &TpuDevice,
    model: &Path,
    extent: [usize; 2],
    rgb_hwc: &[f32],
    epsilon: &[f32],
) -> Result<(Vec<f32>, [usize; 2], VaeEncodeReport)> {
    let mut enc = TpuImageVaeEncoder::load(dev, model)?;
    enc.encode(dev, extent, rgb_hwc, epsilon)
}

fn validate_encode_shape(
    ratio: usize,
    c_in: usize,
    c_lat: usize,
    extent: [usize; 2],
    rgb_len: usize,
    eps_len: usize,
) -> Result<([usize; 2], [usize; 2], [usize; 2])> {
    ensure!(ratio > 0, "VAE encoder spatial_ratio must be non-zero");
    ensure!(
        c_in == VAE_PIXEL_MEAN.len(),
        "VAE encoder in_channels {c_in} != {}",
        VAE_PIXEL_MEAN.len()
    );
    let min_extent = ratio
        .checked_mul(2)
        .context("VAE encoder minimum extent overflow")?;
    ensure!(
        extent[0] >= min_extent && extent[1] >= min_extent,
        "VAE encoder extent {extent:?} smaller than 2*ratio"
    );
    let expected_rgb = extent[0]
        .checked_mul(extent[1])
        .and_then(|v| v.checked_mul(c_in))
        .context("VAE encoder RGB extent overflow")?;
    ensure!(
        rgb_len == expected_rgb,
        "VAE encoder RGB extent or range invalid"
    );
    let lat_h = extent[0] / ratio;
    let lat_w = extent[1] / ratio;
    let crop_h = lat_h
        .checked_mul(ratio)
        .context("VAE encoder crop height overflow")?;
    let crop_w = lat_w
        .checked_mul(ratio)
        .context("VAE encoder crop width overflow")?;
    let out_h = lat_h / 2 * 2;
    let out_w = lat_w / 2 * 2;
    let expected_eps = c_lat
        .checked_mul(lat_h)
        .and_then(|v| v.checked_mul(lat_w))
        .context("VAE encoder posterior noise extent overflow")?;
    ensure!(
        out_h > 0 && out_w > 0 && eps_len == expected_eps,
        "VAE encoder posterior noise len {eps_len} != {expected_eps}"
    );
    Ok(([crop_h, crop_w], [lat_h, lat_w], [out_h, out_w]))
}

fn checked_f32_bytes(batch: usize, ch: usize, h: usize, w: usize) -> Result<usize> {
    batch
        .checked_mul(ch)
        .and_then(|v| v.checked_mul(h))
        .and_then(|v| v.checked_mul(w))
        .and_then(|v| v.checked_mul(4))
        .context("VAE encoder activation byte length overflow")
}

fn zero_unused_tile_slots(batch_in: &mut [f32], valid: usize, tile_in_elems: usize) {
    let used = valid.saturating_mul(tile_in_elems);
    if used < batch_in.len() {
        batch_in[used..].fill(0.0);
    }
}

fn validate_tile_axis(
    starts: &[usize],
    overlaps: &[usize],
    tile_side: usize,
    canvas_side: usize,
    axis: &str,
) -> Result<()> {
    ensure!(
        !starts.is_empty() && tile_side > 0 && canvas_side > 0,
        "stitch_tiles_f32 invalid {axis} tile geometry"
    );
    ensure!(
        overlaps.len() == starts.len() - 1,
        "stitch_tiles_f32 {axis} overlap count {} != {}",
        overlaps.len(),
        starts.len() - 1
    );
    ensure!(starts[0] == 0, "stitch_tiles_f32 {axis} start[0] != 0");
    for i in 1..starts.len() {
        let ov = overlaps[i - 1];
        ensure!(
            ov <= tile_side,
            "stitch_tiles_f32 {axis} overlap {ov} > tile side {tile_side}"
        );
        let expected = starts[i - 1]
            .checked_add(tile_side - ov)
            .context("stitch_tiles_f32 tile start overflow")?;
        ensure!(
            starts[i] == expected,
            "stitch_tiles_f32 {axis} start[{i}] {} != {expected}",
            starts[i]
        );
    }
    let cover = starts[starts.len() - 1]
        .checked_add(tile_side)
        .context("stitch_tiles_f32 canvas coverage overflow")?;
    ensure!(
        cover == canvas_side,
        "stitch_tiles_f32 {axis} tile coverage {cover} != canvas {canvas_side}"
    );
    Ok(())
}

/// Stitches raw planar F32 tiles `[rows * cols, channels, tile_h, tile_w]` onto `[channels, h, w]`
/// with vertical blend against the raw tile above followed by horizontal blend against the raw tile left.
pub(crate) fn stitch_tiles_f32(
    tiles_data: &[f32],
    tiles: &VaeTiles,
    channels: usize,
    canvas_extent: [usize; 2],
) -> Result<Vec<f32>> {
    let [canvas_h, canvas_w] = canvas_extent;
    let rows = tiles.rows.0.len();
    let cols = tiles.cols.0.len();
    let tile_h = tiles.height;
    let tile_w = tiles.width;
    ensure!(channels > 0, "stitch_tiles_f32 channels must be non-zero");
    validate_tile_axis(&tiles.rows.0, &tiles.rows.1, tile_h, canvas_h, "row")?;
    validate_tile_axis(&tiles.cols.0, &tiles.cols.1, tile_w, canvas_w, "col")?;
    let tile_plane = tile_h
        .checked_mul(tile_w)
        .context("stitch_tiles_f32 tile plane overflow")?;
    let tile_size = channels
        .checked_mul(tile_plane)
        .context("stitch_tiles_f32 tile size overflow")?;
    let expected_tiles = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(tile_size))
        .context("stitch_tiles_f32 tile buffer extent overflow")?;
    ensure!(
        tiles_data.len() == expected_tiles,
        "stitch_tiles_f32 tile buffer length mismatch"
    );
    let canvas_plane = canvas_h
        .checked_mul(canvas_w)
        .context("stitch_tiles_f32 canvas plane overflow")?;
    let canvas_elems = channels
        .checked_mul(canvas_plane)
        .context("stitch_tiles_f32 canvas extent overflow")?;
    let mut canvas = vec![0.0f32; canvas_elems];
    let row_starts = &tiles.rows.0;
    let row_overlaps = &tiles.rows.1;
    let col_starts = &tiles.cols.0;
    let col_overlaps = &tiles.cols.1;

    for y_out in 0..canvas_h {
        let mut r = 0usize;
        while r + 1 < rows && row_starts[r + 1] <= y_out {
            r += 1;
        }
        let y = y_out - row_starts[r];
        for x_out in 0..canvas_w {
            let mut c_tile = 0usize;
            while c_tile + 1 < cols && col_starts[c_tile + 1] <= x_out {
                c_tile += 1;
            }
            let x = x_out - col_starts[c_tile];
            let cur_tile = (r * cols + c_tile) * tile_size;
            for ch in 0..channels {
                let base = ch * tile_plane;
                let mut v = tiles_data[cur_tile + base + y * tile_w + x];
                if r > 0 && y < row_overlaps[r - 1] {
                    let above_y = y + tile_h - row_overlaps[r - 1];
                    let above_tile = ((r - 1) * cols + c_tile) * tile_size;
                    let a = tiles_data[above_tile + base + above_y * tile_w + x];
                    let w = y as f32 / row_overlaps[r - 1] as f32;
                    v = a * (1.0 - w) + v * w;
                }
                if c_tile > 0 && x < col_overlaps[c_tile - 1] {
                    let left_x = x + tile_w - col_overlaps[c_tile - 1];
                    let left_tile = (r * cols + c_tile - 1) * tile_size;
                    let a = tiles_data[left_tile + base + y * tile_w + left_x];
                    let w = x as f32 / col_overlaps[c_tile - 1] as f32;
                    v = a * (1.0 - w) + v * w;
                }
                canvas[ch * canvas_plane + y_out * canvas_w + x_out] = v;
            }
        }
    }
    Ok(canvas)
}

/// Samples Gaussian posterior `[2*C, lat_h, lat_w]`, rounds through FP16, crops to `[out_h, out_w]`, and normalizes.
pub(crate) fn sample_crop_normalize_posterior(
    moments: &[f32],
    epsilon: &[f32],
    [lat_h, lat_w]: [usize; 2],
    [out_h, out_w]: [usize; 2],
    (latents_mean, latents_std): (&[f32], &[f32]),
) -> Result<Vec<f32>> {
    let channels = latents_mean.len();
    let in_plane = lat_h
        .checked_mul(lat_w)
        .context("posterior input plane overflow")?;
    let out_plane = out_h
        .checked_mul(out_w)
        .context("posterior output plane overflow")?;
    let eps_elems = channels
        .checked_mul(in_plane)
        .context("posterior epsilon extent overflow")?;
    let mom_elems = eps_elems
        .checked_mul(2)
        .context("posterior moments extent overflow")?;
    let out_elems = channels
        .checked_mul(out_plane)
        .context("posterior output extent overflow")?;
    ensure!(
        channels > 0
            && channels == latents_std.len()
            && out_h <= lat_h
            && out_w <= lat_w
            && moments.len() == mom_elems
            && epsilon.len() == eps_elems,
        "posterior sample shape mismatch"
    );
    ensure!(
        latents_mean.iter().all(|v| v.is_finite())
            && latents_std.iter().all(|v| v.is_finite() && *v > 0.0),
        "invalid VAE latent normalization stats"
    );
    ensure!(
        moments.iter().all(|v| v.is_finite()),
        "non-finite VAE encoder moments"
    );
    ensure!(
        epsilon.iter().all(|v| v.is_finite()),
        "non-finite VAE posterior noise"
    );
    let mut out = vec![0.0f32; out_elems];
    for c in 0..channels {
        let mean_off = c * in_plane;
        let logvar_off = (channels + c) * in_plane;
        let dst_off = c * out_plane;
        let m_c = latents_mean[c];
        let s_c = latents_std[c];
        for y in 0..out_h {
            for x in 0..out_w {
                let src_i = y * lat_w + x;
                let mean = moments[mean_off + src_i];
                let logvar = moments[logvar_off + src_i].clamp(-30.0, 20.0);
                let std = (0.5 * logvar).exp();
                let sampled = f16::from_f32(mean + std * epsilon[mean_off + src_i]).to_f32();
                let norm = (sampled - m_c) / s_c;
                ensure!(norm.is_finite(), "non-finite normalized VAE posterior");
                out[dst_off + y * out_w + x] = norm;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_shape_stitch_and_posterior_reject_overflow_and_corrupt_inputs() -> Result<()> {
        assert_eq!(
            validate_encode_shape(16, 3, 24, [270, 286], 270 * 286 * 3, 24 * 16 * 17)?,
            ([256, 272], [16, 17], [16, 16])
        );
        assert!(validate_encode_shape(16, 3, 24, [usize::MAX, 32], 0, 0).is_err());
        assert!(validate_encode_shape(16, 3, 24, [1usize << 35, 1usize << 34], 0, 0).is_err());
        assert!(validate_encode_shape(16, 4, 24, [32, 32], 32 * 32 * 4, 24 * 2 * 2).is_err());
        assert!(validate_encode_shape(16, 3, 24, [31, 32], 31 * 32 * 3, 24 * 2).is_err());

        let single = VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![0], vec![]),
            cols: (vec![0], vec![]),
        };
        assert!(stitch_tiles_f32(&vec![1.0; 16], &single, 1, [2, 6]).is_err());
        assert!(
            stitch_tiles_f32(
                &[],
                &VaeTiles {
                    height: 1usize << 32,
                    width: 1usize << 32,
                    rows: (vec![0], vec![]),
                    cols: (vec![0], vec![]),
                },
                1,
                [1, 1],
            )
            .is_err()
        );
        for bad in [
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![0, 2], vec![]),
                cols: (vec![0], vec![]),
            },
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![0, 2], vec![5]),
                cols: (vec![0], vec![]),
            },
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![1], vec![]),
                cols: (vec![0], vec![]),
            },
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![], vec![]),
                cols: (vec![0], vec![]),
            },
        ] {
            assert!(stitch_tiles_f32(&vec![0.0; 32], &bad, 1, [4, 4]).is_err());
        }

        assert!(
            sample_crop_normalize_posterior(
                &[],
                &[],
                [1usize << 32, 1usize << 32],
                [1, 1],
                (&[0.0], &[1.0])
            )
            .is_err()
        );
        assert!(
            sample_crop_normalize_posterior(
                &[0.5, f32::NEG_INFINITY],
                &[1.0],
                [1, 1],
                [1, 1],
                (&[0.0], &[1.0])
            )
            .is_err()
        );
        assert!(
            sample_crop_normalize_posterior(
                &[0.5, f32::INFINITY],
                &[0.0],
                [1, 1],
                [1, 1],
                (&[0.0], &[1.0])
            )
            .is_err()
        );
        let mut border_nan = vec![0.0f32; 18];
        border_nan[8] = f32::NAN;
        assert!(
            sample_crop_normalize_posterior(
                &border_nan,
                &[0.0; 9],
                [3, 3],
                [2, 2],
                (&[0.0], &[1.0])
            )
            .is_err()
        );
        assert!(
            sample_crop_normalize_posterior(&[0.0, 0.0], &[0.0], [1, 1], [1, 1], (&[0.0], &[-0.5]))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn conv3d_temporal_slice_streams_from_bytes_and_zeros_unused_slots() -> Result<()> {
        let mut vals = Vec::new();
        for idx in 0..(2 * 3 * 3 * 2 * 2) {
            vals.push(idx as f32 + 1.0);
        }
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let got = extract_conv3d_temporal_slice_f32(&bytes, (2, 3, 3, 2, 2), 2, "w")?;
        let mut want = Vec::new();
        for pair in 0..6 {
            let base = (pair * 3 + 2) * 4;
            want.extend_from_slice(&vals[base..base + 4]);
        }
        assert_eq!(got, want);

        let kt1_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            extract_conv3d_temporal_slice_f32(&kt1_bytes, (2, 2, 1, 1, 1), 0, "s")?,
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert!(extract_conv3d_temporal_slice_f32(&bytes, (2, 3, 3, 2, 2), 3, "w").is_err());
        assert!(extract_conv3d_temporal_slice_f32(&bytes[..4], (2, 3, 3, 2, 2), 2, "w").is_err());
        let mut bad_bytes = bytes;
        bad_bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(extract_conv3d_temporal_slice_f32(&bad_bytes, (2, 3, 3, 2, 2), 2, "w").is_err());

        let mut batch = vec![7.0f32; 3 * 4];
        zero_unused_tile_slots(&mut batch, 1, 4);
        assert_eq!(&batch[..4], &[7.0; 4]);
        assert_eq!(&batch[4..], &[0.0; 8]);
        Ok(())
    }

    #[test]
    fn f32_tile_stitch_and_fp16_posterior_roundtrip_match_reference() -> Result<()> {
        let tiles = VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![0, 2], vec![2]),
            cols: (vec![0, 2], vec![2]),
        };
        let mut raw = Vec::new();
        for &v in &[1.0f32, 3.0, 5.0, 9.0] {
            raw.extend(std::iter::repeat_n(v, 16));
        }
        let stitched = stitch_tiles_f32(&raw, &tiles, 1, [6, 6])?;
        assert!((stitched[2 * 6 + 2] - 5.0).abs() < 1e-6);
        assert!((stitched[3 * 6 + 3] - 5.5).abs() < 1e-6);

        // Posterior with FP16 round-trip and odd-dimension crop (3x3 -> 2x2).
        let mut moments = vec![0.0f32; 2 * 9];
        moments[0] = 1.0001; // rounds to f16(1.0) = 1.0
        moments[9] = 0.0; // logvar=0 -> std=1
        let eps = vec![0.0f32; 9];
        let out =
            sample_crop_normalize_posterior(&moments, &eps, [3, 3], [2, 2], (&[0.25], &[0.5]))?;
        assert_eq!(out.len(), 4);
        assert_eq!(out[0], (f16::from_f32(1.0001).to_f32() - 0.25) / 0.5);
        Ok(())
    }
}
