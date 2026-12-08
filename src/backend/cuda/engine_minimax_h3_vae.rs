//! MiniMax-H3 image/video VAEs: tiled ViT decoders and the causal CNN keyframe encoder.
use super::{
    DenseTier, Element, EntryReader, FillCast, FillCheck, OwnedRead, Source, pointer, rows_view,
};
use crate::backend::cuda::{
    Device,
    blas::Blas,
    contracts::{Tensor, TensorMut, spans_disjoint, view},
    cubin,
    flash::{Flash, Score},
    linear::LinearBiasMode,
    ops::{self, flat},
    verification::Shape,
    weights::DenseStreaming,
};
use crate::backend::gpu::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr,
    LaunchConfig, PushKernelArg,
};
use crate::checkpoint::{MappedCheckpoint, TensorEntry, TensorManifest};
use crate::minimax_h3::{DecodePlan, VAE_PIXEL_MEAN, VAE_PIXEL_STD, VAE_TILE, VaeSpec, VaeTiles};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{path::Path, sync::Arc};

pub(super) struct ImageWork {
    core: TileWork,
    tiles: VaeTiles,
    canvas: [usize; 2],
    grid: CudaSlice<u32>,
    raw: CudaSlice<bf16>,
    planar: CudaSlice<bf16>,
    rgb: CudaSlice<f32>,
}

impl ImageWork {
    pub(super) fn visits(&self) -> usize {
        self.tiles.count().div_ceil(self.core.batch)
    }
}

#[cfg(test)]
enum DecoderRows<'a> {
    Bf16(&'a CudaSlice<bf16>),
    F32(&'a CudaSlice<f32>),
}

#[cfg(test)]
type ImageRows<'a> = (DecoderRows<'a>, usize, usize, usize);

struct ImageDecoder {
    core: VideoDecoder,
    latent_affine: (CudaSlice<f32>, CudaSlice<f32>),
    pixel_affine: (CudaSlice<f32>, CudaSlice<f32>),
    gather: CudaFunction,
    pixels: CudaFunction,
}

impl<T: DeviceRepr + Copy> Linear<T> {
    fn load(
        load: &mut impl FnMut(&str, usize) -> Result<Tensor<T, 1>>,
        base: &str,
        out: usize,
        input: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: {
                let data = load(&format!("{base}.weight"), out * input)?;
                unsafe {
                    Tensor::new(
                        data.ptr,
                        [out as u32, input as u32],
                        [input as u64, 1],
                        data.span_bytes,
                    )?
                }
            },
            bias: load(&format!("{base}.bias"), out)?,
        })
    }
}

impl ImageDecoder {
    fn new(
        device: &Device,
        spec: &VaeSpec,
        component: &Path,
        manifest: &TensorManifest,
        budget: &mut super::H3Budget,
    ) -> Result<Self> {
        let bytes = decoder_weight_bytes(manifest);
        budget.charge_device("image_vae_decoder_weights", bytes)?;
        let mut loader = DecoderWeightLoad::new(component, manifest, device.info.arch.clone());
        loader.preload_resident(device, "image-vae", budget)?;
        Self::from_weights(device, spec, loader)
    }

    fn from_weights(
        device: &Device,
        spec: &VaeSpec,
        loader: DecoderWeightLoad<'_>,
    ) -> Result<Self> {
        ensure!(
            spec.out_channels == VAE_PIXEL_STD.len(),
            "image VAE requires three channels"
        );
        let s = &device.stream;
        let bytes = decoder_weight_bytes(loader.manifest);
        let tensors = loader
            .manifest
            .entries
            .keys()
            .filter(|name| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
            .count();
        let core = VideoDecoder::from_weights(device, spec, loader)?;
        let gather = core.kernels.vision.load_function("tile_rows_f32_to_bf16")?;
        let pixels = core
            .kernels
            .vision
            .load_function("planar_bf16_affine_rows_f32")?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"image_vae_decoder_load":{"tensors":tensors,"weight_bytes":bytes,"dtype":"BF16/F32"}})
            );
        }
        Ok(Self {
            core,
            latent_affine: (
                s.clone_htod(&spec.latents_std)?,
                s.clone_htod(&spec.latents_mean)?,
            ),
            pixel_affine: (
                s.clone_htod(&VAE_PIXEL_STD.map(|x| x as f32))?,
                s.clone_htod(&VAE_PIXEL_MEAN.map(|x| x as f32))?,
            ),
            gather,
            pixels,
        })
    }

    fn work_size(
        spec: &VaeSpec,
        tiles: &VaeTiles,
        canvas: [usize; 2],
        batch: usize,
    ) -> Result<usize> {
        let shape = (
            1,
            tiles.height / spec.spatial_ratio,
            tiles.width / spec.spatial_ratio,
        );
        let grid_words = 2 * (tiles.rows.0.len() + tiles.cols.0.len()) - 2;
        let fixed = 2u128
            * tiles.count() as u128
            * spec.out_channels as u128
            * tiles.height as u128
            * tiles.width as u128
            + 6u128 * canvas[0] as u128 * canvas[1] as u128 * spec.out_channels as u128
            + 4u128 * grid_words as u128;
        Ok(usize::try_from(
            fixed + TileWork::batch_bytes(spec, shape, batch, tiles.count())? as u128,
        )?)
    }

    fn batch(
        spec: &VaeSpec,
        tiles: &VaeTiles,
        canvas: [usize; 2],
        budget: usize,
        grid: usize,
    ) -> Result<(usize, usize)> {
        let tokens = tiles.height / spec.spatial_ratio * (tiles.width / spec.spatial_ratio)
            + spec.registers
            + 1;
        let cap = (i32::MAX as usize / tokens / (2 * spec.ffn))
            .min(grid / tokens / (2 * spec.heads))
            .min(grid.saturating_mul(2048) / tokens / spec.ffn)
            .min(tiles.count());
        for batch in (1..=cap).rev() {
            let bytes = Self::work_size(spec, tiles, canvas, batch)?;
            if bytes <= budget {
                return Ok((batch, bytes));
            }
        }
        anyhow::bail!(
            "image VAE serial tile requires {} bytes and a valid grid; workspace budget {budget}, grid limit {grid}",
            Self::work_size(spec, tiles, canvas, 1)?
        );
    }

    fn work(&self, device: &Device, canvas: [usize; 2], budget: usize) -> Result<ImageWork> {
        Self::work_for(device, &self.core.spec, canvas, budget)
    }

    fn work_for(
        device: &Device,
        spec: &VaeSpec,
        canvas: [usize; 2],
        budget: usize,
    ) -> Result<ImageWork> {
        ensure!(
            canvas
                .into_iter()
                .all(|n| n > 0 && n <= u32::MAX as usize && n.is_multiple_of(spec.spatial_ratio)),
            "image VAE invalid canvas {canvas:?}"
        );
        ensure!(
            canvas[0] as u128 * canvas[1] as u128 * spec.out_channels as u128 <= u32::MAX as u128,
            "image VAE canvas exceeds the layout index range"
        );
        let tiles = VaeTiles::released(spec, canvas[0], canvas[1])?;
        let grid_limit = crate::backend::cuda::max_grid_dim(&device.ctx)?[0] as usize;
        let (batch, bytes) = Self::batch(spec, &tiles, canvas, budget, grid_limit)?;
        let s = &device.stream;
        let grid: Vec<u32> = tiles
            .rows
            .0
            .iter()
            .chain(&tiles.rows.1)
            .chain(&tiles.cols.0)
            .chain(&tiles.cols.1)
            .map(|&v| u32::try_from(v))
            .collect::<std::result::Result<_, _>>()?;
        let pixels = spec.out_channels * canvas[0] * canvas[1];
        let raw = tiles.count() * spec.out_channels * tiles.height * tiles.width;
        let tile = (
            1,
            tiles.height / spec.spatial_ratio,
            tiles.width / spec.spatial_ratio,
        );
        let work = ImageWork {
            core: TileWork::with_output(s, spec, tile, (batch, tiles.count()), (2, 0))?,
            grid: s.clone_htod(&grid)?,
            raw: unsafe { s.alloc(raw)? },
            planar: unsafe { s.alloc(pixels)? },
            rgb: unsafe { s.alloc(pixels)? },
            tiles,
            canvas,
        };
        let actual = work.core.allocated_bytes()
            + 4 * (work.grid.len() + work.rgb.len())
            + 2 * (work.raw.len() + work.planar.len());
        ensure!(
            actual == bytes,
            "image VAE workspace allocation {actual}/{bytes}"
        );
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"image_vae_plan":{
                    "canvas":canvas,"tiles":work.tiles.count(),"tokens":work.core.tokens,
                    "linear_batch":batch,"attention_batch":batch,"bytes":bytes,"workspace_budget":budget
                }})
            );
        }
        Ok(work)
    }

    fn run(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        mut w: ImageWork,
        input: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>> {
        self.launch(
            s,
            blas,
            &mut w,
            input,
            #[cfg(test)]
            |_, _, _, _| Ok(()),
        )?;
        s.synchronize()?;
        Ok(w.rgb)
    }

    fn launch(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        w: &mut ImageWork,
        input: &CudaSlice<f32>,
        #[cfg(test)] mut observe: impl FnMut(&str, usize, usize, ImageRows<'_>) -> Result<()>,
    ) -> Result<()> {
        let spec = &self.core.spec;
        let [height, width] = w.canvas;
        let latent = [height / spec.spatial_ratio, width / spec.spatial_ratio];
        ensure!(
            input.len() == latent[0] * latent[1] * spec.latent_channels,
            "image VAE latent allocation differs from its canvas"
        );
        let tiles = w.tiles.count();
        let vision = Arc::clone(&self.core.kernels.vision);
        let fp16 = self.core.kernels.fp16_store;
        let fp16_batch = super::Fp16StoreBatch::begin(fp16, s, "image_vae_decode")?;
        fp16_batch.arm(
            s,
            &[
                (&self.core.kernels.vision, "vision"),
                (&self.core.kernels.common, "common"),
                (&self.core.kernels.act, "act"),
            ],
        )?;
        for first in (0..tiles).step_by(w.core.batch) {
            let active = (tiles - first).min(w.core.batch);
            fp16_store(fp16, s, &vision, "gather", || {
                unsafe {
                    s.launch_builder(&self.gather)
                        .arg(&pointer(input, s))
                        .arg(&pointer(&self.latent_affine.0, s))
                        .arg(&pointer(&self.latent_affine.1, s))
                        .arg(&pointer(&w.grid, s))
                        .arg(&pointer(&w.core.latent, s))
                        .arg(&(spec.latent_channels as u32))
                        .arg(&(latent[0] as u32))
                        .arg(&(latent[1] as u32))
                        .arg(&(w.tiles.rows.0.len() as u32))
                        .arg(&(w.tiles.cols.0.len() as u32))
                        .arg(&(spec.spatial_ratio as u32))
                        .arg(&(w.core.height as u32))
                        .arg(&(w.core.width as u32))
                        .arg(&(first as u32))
                        .arg(&(active as u32))
                        .launch(flat(active * w.core.patches * spec.latent_channels))?;
                }
                Ok(())
            })?;
            self.core.project_tiles(
                (s, blas),
                &mut w.core,
                active,
                (&w.raw, first),
                #[cfg(test)]
                |role, rows| observe(role, first, active, rows),
            )?;
        }
        fp16_store(fp16, s, &vision, "stitch", || {
            unsafe {
                s.launch_builder(&self.core.kernels.stitch)
                    .arg(&pointer(&w.raw, s))
                    .arg(&pointer(&w.planar, s))
                    .arg(&pointer(&w.grid, s))
                    .arg(&(w.tiles.rows.0.len() as u32))
                    .arg(&(w.tiles.cols.0.len() as u32))
                    .arg(&(spec.out_channels as u32))
                    .arg(&(w.tiles.height as u32))
                    .arg(&(w.tiles.width as u32))
                    .arg(&(height as u32))
                    .arg(&(width as u32))
                    .launch(flat(w.planar.len()))?;
            }
            Ok(())
        })?;
        unsafe {
            s.launch_builder(&self.pixels)
                .arg(&pointer(&w.planar, s))
                .arg(&pointer(&self.pixel_affine.0, s))
                .arg(&pointer(&self.pixel_affine.1, s))
                .arg(&pointer(&w.rgb, s))
                .arg(&(spec.out_channels as u32))
                .arg(&((height * width) as u64))
                .launch(flat(w.rgb.len()))?;
        }
        fp16_batch.finish(s)?;
        Ok(())
    }
}

// Kept fixed outside streamed block slots so fused scale2 -> next.norm1 reads blocks[L+1].norm1 before begin(L+1).
const DECODER_RESIDENT_BLOCK_WEIGHT: &str = "norm1.weight";

fn decoder_layer_names(manifest: &TensorManifest, depth: usize) -> Vec<Vec<String>> {
    (0..depth)
        .map(|layer| {
            let prefix = format!("decoder.transformer_blocks.{layer}.");
            manifest
                .entries
                .keys()
                .filter(|name| {
                    name.strip_prefix(&prefix)
                        .is_some_and(|field| field != DECODER_RESIDENT_BLOCK_WEIGHT)
                })
                .cloned()
                .collect()
        })
        .collect()
}

pub(super) fn decoder_layer_sizes(
    manifest: &TensorManifest,
    depth: usize,
) -> ([Vec<usize>; 2], usize, usize) {
    let order = decoder_layer_names(manifest, depth);
    let device: Vec<_> = order
        .iter()
        .map(|names| {
            names
                .iter()
                .map(|name| decoder_tensor_bytes(manifest, name))
                .sum()
        })
        .collect();
    let source = order
        .iter()
        .map(|names| names.iter().map(|name| manifest.entries[name].bytes).sum())
        .collect();
    let fixed = decoder_weight_bytes(manifest) - device.iter().sum::<usize>();
    let largest = order
        .iter()
        .flatten()
        .map(|name| manifest.entries[name].bytes)
        .max()
        .unwrap_or(0);
    ([device, source], fixed, largest)
}

/// Minimum host ring and bounce bytes required to preload resident decoder weights via the
/// full-worker chunked pinned ring.
pub(super) fn decoder_preload_ring_bytes(
    arch: &crate::backend::setup::DeviceArchitecture,
    dir: &Path,
    manifest: &TensorManifest,
) -> Result<usize> {
    let specs: Vec<super::ResidentRingSpec> = manifest
        .entries
        .iter()
        .filter(|(name, _)| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
        .map(|(name, entry)| super::ResidentRingSpec {
            src_bytes: entry.bytes,
            cast: decoder_cast(arch, name),
        })
        .collect();
    super::resident_ring_floor_bytes(dir, &specs)
}

pub(super) struct ImageDecodeStage {
    decoder: ImageDecoder,
    work: ImageWork,
}

impl ImageWork {
    pub(super) fn device_bytes(&self) -> usize {
        self.core.allocated_bytes()
            + 4 * (self.grid.len() + self.rgb.len())
            + 2 * (self.raw.len() + self.planar.len())
    }
}

impl ImageDecodeStage {
    pub(super) fn minimum_work(spec: &VaeSpec, canvas: [usize; 2]) -> Result<usize> {
        let tiles = VaeTiles::released(spec, canvas[0], canvas[1])?;
        ImageDecoder::work_size(spec, &tiles, canvas, 1)
    }

    pub(super) fn prepare_work(
        device: &Device,
        spec: &VaeSpec,
        canvas: [usize; 2],
        later: usize,
        budget: &mut super::H3Budget,
    ) -> Result<ImageWork> {
        let work_budget = budget.device_available_after("image_vae_workspace", later)?;
        let work = ImageDecoder::work_for(device, spec, canvas, work_budget)?;
        budget.charge_device("image_vae_workspace", work.device_bytes())?;
        Ok(work)
    }

    pub(super) fn bind(
        device: &Device,
        blas: &mut Blas,
        (dir, spec, manifest): (&Path, &VaeSpec, &TensorManifest),
        work: ImageWork,
        plan: crate::prefill::DensePlacement,
        budget: &super::H3Budget,
    ) -> Result<Self> {
        let loader = DecoderWeightLoad::with_plan(
            "image-vae",
            device,
            spec,
            dir,
            manifest,
            (plan, budget),
            blas.runtime(),
        )?;
        let decoder = ImageDecoder::from_weights(device, spec, loader)?;
        decoder.core.bind(blas, &work.core)?;
        Ok(Self { decoder, work })
    }

    pub(super) fn run(&mut self, device: &Device, blas: &Blas, latent: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            latent.iter().all(|v| v.is_finite()),
            "image VAE input is nonfinite"
        );
        let s = &device.stream;
        let input = s.clone_htod(latent)?;
        self.decoder.launch(
            s,
            blas,
            &mut self.work,
            &input,
            #[cfg(test)]
            |_, _, _, _| Ok(()),
        )?;
        s.synchronize()?;
        let output = s.clone_dtoh(&self.work.rgb)?;
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "image VAE output is nonfinite"
        );
        Ok(output)
    }
}

pub(super) fn image_vae_manifest(
    model: &Path,
) -> Result<(
    std::path::PathBuf,
    crate::minimax_h3::ImageVaeSpec,
    TensorManifest,
)> {
    let component = model.join("vae_diffusers");
    let config = component.join("config.json");
    let spec = crate::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
        &std::fs::read(&config).with_context(|| format!("read {}", config.display()))?,
    )?)?;
    let checkpoint =
        crate::checkpoint::MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?;
    let manifest = checkpoint.minimax_h3_image_vae_manifest(&spec)?;
    Ok((component, spec, manifest))
}

pub(super) struct ImageEncodeStage {
    encoder: KeyframeEncoder,
    work: EncodeWork,
    tiles: VaeTiles,
    extent: [usize; 2],
}

pub(super) struct ImageEncodeSetup {
    encoder: KeyframeEncoder,
    tiles: VaeTiles,
    extent: [usize; 2],
    sizing: (usize, [usize; 2]),
    pub(super) transient_bytes: usize,
}

impl ImageEncodeSetup {
    pub(super) fn new(
        device: &Device,
        (dir, spec, manifest): (&Path, &VaeSpec, &TensorManifest),
        extent: [usize; 2],
        budget: &mut super::H3Budget,
    ) -> Result<Self> {
        let [height, width] = extent;
        let pixels = height
            .checked_mul(width)
            .and_then(|n| n.checked_mul(spec.in_channels))
            .context("resident image encoder input extent overflow")?;
        let noise = (height / spec.spatial_ratio)
            .checked_mul(width / spec.spatial_ratio)
            .and_then(|n| n.checked_mul(spec.latent_channels))
            .context("resident image encoder noise extent overflow")?;
        let (frame, output) = image_encode_shape(spec, extent, pixels, noise)?;
        let encoder = KeyframeEncoder::load(device, spec, dir, manifest, true, budget)?;
        let tiles = VaeTiles::released(spec, frame[0], frame[1])?;
        let future = image_encode_future(spec, &tiles, frame, output)?;
        let transient_bytes = pixels
            .checked_add(noise)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(future))
            .context("resident image encoder transient extent overflow")?;
        let sizing = EncodeWork::sizing(&encoder, (tiles.height, tiles.width))?;
        Ok(Self {
            encoder,
            tiles,
            extent,
            sizing,
            transient_bytes,
        })
    }

    pub(super) fn minimum_work(&self) -> usize {
        let (activations, [minimum_pad, _]) = self.sizing;
        4 * (5 * activations + minimum_pad)
    }

    pub(super) fn bind(
        self,
        device: &Device,
        later: usize,
        budget: &mut super::H3Budget,
    ) -> Result<ImageEncodeStage> {
        let work_budget = budget.device_available_after("resident_image_encoder_work", later)?;
        let work = EncodeWork::allocate(
            &device.stream,
            (self.tiles.height, self.tiles.width),
            self.sizing,
            work_budget,
        )?;
        budget.charge_device("resident_image_encoder_work", work.device_bytes())?;
        Ok(ImageEncodeStage {
            encoder: self.encoder,
            work,
            tiles: self.tiles,
            extent: self.extent,
        })
    }
}

impl ImageEncodeStage {
    pub(super) fn run(
        &mut self,
        device: &Device,
        blas: &Blas,
        extent: [usize; 2],
        rgb: &[f32],
        noise: &[f32],
    ) -> Result<(Vec<f32>, [usize; 2])> {
        ensure!(
            extent == self.extent,
            "reference extent {extent:?} differs from admitted {:?}",
            self.extent
        );
        ensure!(
            rgb.iter()
                .all(|v| v.is_finite() && (0.0..=255.0).contains(v)),
            "image VAE RGB outside [0,255]"
        );
        ensure!(
            noise.iter().all(|v| v.is_finite()),
            "image VAE posterior noise is nonfinite"
        );
        let shape = image_encode_shape(&self.encoder.spec, extent, rgb.len(), noise.len())?;
        let s = &device.stream;
        let pixels = s.clone_htod(rgb)?;
        let noise = s.clone_htod(noise)?;
        let [_, _, latents] = self.encoder.encode_frame(
            (s, blas),
            &mut self.work,
            &self.tiles,
            (&pixels, extent[0], extent[1]),
            &noise,
            shape.0,
        )?;
        let output = s.clone_dtoh(&latents)?;
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "image VAE encoder output is nonfinite"
        );
        Ok((output, shape.1))
    }
}

/// Normalized F32 `[24, latent_h, latent_w]` to F32 `[height, width, 3]`, before clamp and quantization.
pub(super) fn decode_image_device(
    device: &Device,
    blas: &mut Blas,
    model: &Path,
    latent: &CudaSlice<f32>,
    extent: [usize; 2],
    budget: &mut super::H3Budget,
) -> Result<CudaSlice<f32>> {
    let component = model.join("vae_diffusers");
    let config = component.join("config.json");
    let spec = crate::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
        &std::fs::read(&config).with_context(|| format!("read {}", config.display()))?,
    )?)?;
    let checkpoint =
        crate::checkpoint::MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?;
    let manifest = checkpoint.minimax_h3_image_vae_manifest(&spec)?;
    let canvas = [
        extent[0]
            .checked_mul(spec.spatial_ratio)
            .context("image VAE canvas overflow")?,
        extent[1]
            .checked_mul(spec.spatial_ratio)
            .context("image VAE canvas overflow")?,
    ];
    let elements = extent[0]
        .checked_mul(extent[1])
        .and_then(|n| n.checked_mul(spec.latent_channels))
        .context("image VAE input extent overflow")?;
    ensure!(
        extent.into_iter().all(|n| n > 0) && latent.len() == elements,
        "image VAE normalized latent extent mismatch"
    );
    let decoder = ImageDecoder::new(device, &spec.single_frame(), &component, &manifest, budget)?;
    let work = decoder.work(device, canvas, budget.device_remaining)?;
    budget.charge_device("image_vae_decode_work", work.device_bytes())?;
    decoder.core.bind(blas, &work.core)?;
    decoder.run(&device.stream, blas, work, latent)
}

/// F32 RGB `[height,width,3]` and F32 posterior noise `[1,24,height/16,width/16]` to cropped normalized latents.
pub(super) fn encode_image_device(
    device: &Device,
    blas: &Blas,
    model: &Path,
    rgb: &CudaSlice<f32>,
    extent: [usize; 2],
    epsilon: &CudaSlice<f32>,
    budget: &mut super::H3Budget,
) -> Result<(CudaSlice<f32>, [usize; 2])> {
    let component = model.join("vae_diffusers");
    let published = crate::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
        &std::fs::read(component.join("config.json"))?,
    )?)?;
    let spec = published.single_frame();
    let shape = image_encode_shape(&spec, extent, rgb.len(), epsilon.len())?;
    let checkpoint =
        crate::checkpoint::MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?;
    let manifest = checkpoint.minimax_h3_image_vae_manifest(&published)?;
    let encoder = KeyframeEncoder::load(device, &spec, &component, &manifest, true, budget)?;
    let tiles = VaeTiles::released(&spec, shape.0[0], shape.0[1])?;
    let future = image_encode_future(&spec, &tiles, shape.0, shape.1)?;
    let work_budget = budget.device_available_after("image_encoder_frame_buffers", future)?;
    let mut work = EncodeWork::with_budget(
        &device.stream,
        &encoder,
        (tiles.height, tiles.width),
        work_budget,
    )?;
    budget.charge_device("image_encoder_work", work.device_bytes())?;
    let [_, _, latents] = encoder.encode_frame(
        (&device.stream, blas),
        &mut work,
        &tiles,
        (rgb, extent[0], extent[1]),
        epsilon,
        shape.0,
    )?;
    Ok((latents, shape.1))
}

fn image_encode_shape(
    spec: &VaeSpec,
    extent: [usize; 2],
    rgb: usize,
    noise: usize,
) -> Result<([usize; 2], [usize; 2])> {
    let r = spec.spatial_ratio;
    ensure!(
        extent.into_iter().all(|n| n <= u32::MAX as usize),
        "image encoder extent exceeds kernel indices"
    );
    let input = extent[0]
        .checked_mul(extent[1])
        .and_then(|n| n.checked_mul(spec.in_channels))
        .context("image encoder RGB extent overflow")?;
    let latent = [extent[0] / r, extent[1] / r];
    let expected = latent[0]
        .checked_mul(latent[1])
        .and_then(|n| n.checked_mul(spec.latent_channels))
        .context("image encoder posterior extent overflow")?;
    let output = latent.map(|n| n / 2 * 2);
    ensure!(
        output.into_iter().all(|n| n > 0) && input == rgb && expected == noise,
        "image encoder RGB/posterior shapes differ: {extent:?}, RGB{rgb}/{input}, epsilon{noise}/{expected}"
    );
    Ok((latent.map(|n| n * r), output))
}

fn image_encode_future(
    spec: &VaeSpec,
    tiles: &VaeTiles,
    canvas: [usize; 2],
    output: [usize; 2],
) -> Result<usize> {
    let c = spec.latent_channels as u128;
    let plane = (canvas[0] / spec.spatial_ratio) as u128 * (canvas[1] / spec.spatial_ratio) as u128;
    let tile_plane =
        (tiles.height / spec.spatial_ratio) as u128 * (tiles.width / spec.spatial_ratio) as u128;
    let grid = (2 * (tiles.rows.0.len() + tiles.cols.0.len()) - 2) as u128;
    Ok(usize::try_from(
        4 * (grid
            + tiles.count() as u128 * 2 * c * tile_plane
            + 4 * c * plane
            + c * output[0] as u128 * output[1] as u128),
    )?)
}

pub(crate) fn planar_f32_to_rgb_u8<T: DeviceRepr>(
    device: &Device,
    kernel: &CudaFunction,
    input: &impl DevicePtr<T>,
    output: &impl DevicePtr<u8>,
    (frames, allocated_frames, pixels): (usize, usize, usize),
    (mean, std): ([f32; 3], [f32; 3]),
) -> Result<()> {
    ensure!(
        frames > 0 && frames <= allocated_frames && pixels > 0,
        "RGB extent frames={frames} allocated_frames={allocated_frames} pixels={pixels}"
    );
    let plane = allocated_frames
        .checked_mul(pixels)
        .context("RGB plane overflow")?;
    let elements = frames
        .checked_mul(pixels)
        .context("RGB pixel extent overflow")?;
    let input_elements = plane.checked_mul(3).context("RGB input extent overflow")?;
    let output_elements = elements
        .checked_mul(3)
        .context("RGB output extent overflow")?;
    let input_bytes = input_elements
        .checked_mul(size_of::<T>())
        .context("RGB input byte extent overflow")?;
    ensure!(
        input.len() >= input_elements && output.len() >= output_elements,
        "RGB needs input {input_elements}/{} and output {output_elements}/{} elements",
        input.len(),
        output.len()
    );
    ensure!(
        mean.into_iter().chain(std).all(f32::is_finite),
        "RGB affine parameters are nonfinite"
    );
    let active = kernel.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
    ensure!(active > 0, "RGB has no resident blocks");
    let sms = device.info.sms;
    let grid_limit = crate::backend::cuda::max_grid_dim(&device.ctx)?[0];
    let resident = (active as usize)
        .checked_mul(sms)
        .context("RGB resident grid overflow")?;
    ensure!(resident > 0 && grid_limit > 0, "RGB has no resident blocks");
    let grid = u32::try_from(
        elements
            .div_ceil(256)
            .min(resident.min(grid_limit as usize)),
    )?;
    let s = &device.stream;
    let source = input.device_ptr(s).0;
    let target = output.device_ptr(s).0;
    let source_end = source
        .checked_add(input_bytes as u64)
        .context("RGB source address overflow")?;
    let target_end = target
        .checked_add(output_elements as u64)
        .context("RGB target address overflow")?;
    ensure!(
        source_end <= target || target_end <= source,
        "RGB input/output overlap"
    );
    unsafe {
        s.launch_builder(kernel)
            .arg(&source)
            .arg(&target)
            .arg(&(allocated_frames as u64))
            .arg(&(frames as u64))
            .arg(&(pixels as u64))
            .arg(&mean[0])
            .arg(&mean[1])
            .arg(&mean[2])
            .arg(&std[0])
            .arg(&std[1])
            .arg(&std[2])
            .launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_rgb_launch":{"frames":frames,"allocated_frames":allocated_frames,
            "pixels":pixels,"input_bytes":input_bytes,"output_bytes":output_elements,
            "grid":grid,"threads":256,"active_blocks_per_sm":active,"sms":sms}})
        );
    }
    Ok(())
}

struct Linear<T> {
    weight: Tensor<T, 2>,
    bias: Tensor<T, 1>,
}

struct DecoderBlock<T> {
    q: Linear<T>,
    k: Linear<T>,
    v: Linear<T>,
    out: Linear<T>,
    ff_in: Linear<T>,
    ff_out: Linear<T>,
    norm1: Tensor<f32, 1>,
    norm2: Tensor<f32, 1>,
    scale1: Tensor<f32, 1>,
    scale2: Tensor<f32, 1>,
}

struct VaeKernels {
    video_stitch: CudaFunction,
    latent_rows: CudaFunction,
    rgb: CudaFunction,
    stitch: CudaFunction,
    append: CudaFunction,
    rms: CudaFunction,
    head_pack: CudaFunction,
    norm_out: CudaFunction,
    residual: CudaFunction,
    residual_rms: CudaFunction,
    patches: CudaFunction,
    swiglu: CudaFunction,
    vision: Arc<CudaModule>,
    common: Arc<CudaModule>,
    act: Arc<CudaModule>,
    fp16_store: bool,
}

pub(crate) struct VideoDecoder {
    spec: VaeSpec,
    post_quant: Linear<bf16>,
    proj_in: Linear<bf16>,
    registers: Tensor<bf16, 1>,
    norm_out: (Tensor<f32, 1>, Tensor<f32, 1>),
    proj_out: Linear<bf16>,
    blocks: Vec<DecoderBlock<bf16>>,
    tier: Option<std::cell::RefCell<DenseTier>>,
    _weights: Vec<CudaSlice<u8>>,
    kernels: VaeKernels,
    #[cfg(test)]
    prefix_only: bool,
}

impl Linear<bf16> {
    fn bind(&self, blas: &mut Blas, rows: usize) -> Result<()> {
        blas.prepare_biased(
            u32::try_from(rows)?,
            self.weight.shape[0],
            self.weight.shape[1],
            self.bias,
            LinearBiasMode::BeforeOutputRound,
        )
    }

    fn apply(&self, blas: &Blas, x: Tensor<bf16, 2>, y: Tensor<bf16, 2>) -> Result<()> {
        blas.linear_biased(
            self.weight,
            self.bias,
            x,
            &mut TensorMut(y),
            LinearBiasMode::BeforeOutputRound,
        )
    }
}

fn decoder_weight_width(name: &str) -> usize {
    if crate::backend::setup::decoder_weight_is_raw_f32(name) {
        4
    } else {
        2
    }
}

fn decoder_cast(arch: &crate::backend::setup::DeviceArchitecture, name: &str) -> super::FillCast {
    use crate::backend::setup::DecoderNarrow;
    match arch.decoder_weight_narrow(name) {
        DecoderNarrow::RawF32 => super::FillCast::Raw,
        DecoderNarrow::F32ToBf16 => super::FillCast::F32ToBf16,
        DecoderNarrow::F32ToFp16 => super::FillCast::F32ToFp16,
    }
}

fn fp16_store(
    enabled: bool,
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    tensor: &'static str,
    body: impl FnOnce() -> Result<()>,
) -> Result<()> {
    super::prepare_fp16_store_at(enabled, s, module, tensor)?;
    body()?;
    super::finish_fp16_store_at(enabled, s, module, tensor)
}

fn decoder_tensor_bytes(manifest: &TensorManifest, name: &str) -> usize {
    manifest.entries[name].bytes / 4 * decoder_weight_width(name)
}

pub(super) fn decoder_weight_bytes(manifest: &TensorManifest) -> usize {
    manifest
        .entries
        .keys()
        .filter(|name| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
        .map(|name| decoder_tensor_bytes(manifest, name))
        .sum()
}

fn read_decoder_weight_chunk(
    source: &mut EntryReader,
    manifest: &TensorManifest,
    name: &str,
    destination_offset: usize,
    dst: &mut [u8],
    arch: &crate::backend::setup::DeviceArchitecture,
) -> Result<()> {
    let width = decoder_weight_width(name);
    ensure!(
        dst.len().is_multiple_of(width),
        "video weight {name} chunk alignment"
    );
    let src = source.read_range(
        name,
        &manifest.entries[name],
        destination_offset / width * 4,
        dst.len() / width * 4,
    )?;
    if width == 4 {
        ensure!(
            <f32 as Element>::finite(src),
            "nonfinite video weight {name}"
        );
        dst.copy_from_slice(src);
    } else {
        let fp16 = matches!(
            arch.decoder_weight_narrow(name),
            crate::backend::setup::DecoderNarrow::F32ToFp16
        );
        crate::tensors::narrow_f32_weight_bytes(name, src, dst, fp16)?;
    }
    Ok(())
}

struct DecoderWeightLoad<'a> {
    manifest: &'a TensorManifest,
    arch: crate::backend::setup::DeviceArchitecture,
    reader: EntryReader,
    dense: Option<DenseTier>,
    offsets: std::collections::BTreeMap<String, (usize, usize)>,
    consumed: std::collections::BTreeSet<String>,
    storage: Vec<CudaSlice<u8>>,
    staging: Vec<u8>,
    resident: std::collections::BTreeMap<String, u64>,
}

impl<'a> DecoderWeightLoad<'a> {
    fn new(
        dir: &Path,
        manifest: &'a TensorManifest,
        arch: crate::backend::setup::DeviceArchitecture,
    ) -> Self {
        Self {
            manifest,
            arch,
            reader: EntryReader::new(dir),
            dense: None,
            offsets: Default::default(),
            consumed: Default::default(),
            storage: Vec::new(),
            staging: vec![0; 16 << 20],
            resident: Default::default(),
        }
    }

    /// Preloads every resident decoder tensor (no pinned offset) through a bounded pinned
    /// ring: fill workers read and narrow a tensor into a free slot, this thread uploads
    /// the slot on the upload stream and returns it after its event. The ring holds
    /// `in_flight` slots of the largest tensor; a host budget that denies it keeps the
    /// serial chunked staging in [`DecoderWeightLoad::tensor`]. Nothing is retried.
    fn preload_resident(
        &mut self,
        d: &Device,
        component: &'static str,
        budget: &super::H3Budget,
    ) -> Result<()> {
        self.preload_resident_from(d, component, &mut None, budget)
    }

    /// `hoist` sources every resident tensor from the arena instead of the ring.
    fn preload_resident_from(
        &mut self,
        d: &Device,
        component: &'static str,
        hoist: &mut Option<&mut VaeHoist>,
        budget: &super::H3Budget,
    ) -> Result<()> {
        if let Some(hoist) = hoist.as_deref_mut() {
            let names: Vec<String> = self
                .manifest
                .entries
                .keys()
                .filter(|name| {
                    (name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
                        && !self.offsets.contains_key(*name)
                })
                .cloned()
                .collect();
            for name in &names {
                let entry = &self.manifest.entries[name.as_str()];
                let bytes = decoder_tensor_bytes(self.manifest, name);
                let (at, hoisted) = hoist.windows[name.as_str()];
                ensure!(
                    hoisted == bytes && at + bytes <= hoist.arena.len(),
                    "video hoist window for {name}"
                );
                super::resident_raw_finite(
                    name,
                    entry,
                    decoder_cast(&self.arch, name),
                    &hoist.arena[at..at + bytes],
                )?;
                let buffer = unsafe { d.upload.alloc::<u8>(bytes)? };
                let ptr = buffer.device_ptr(&d.upload).0;
                unsafe {
                    super::super::copy::htod_async(ptr, &hoist.arena[at..at + bytes], &d.upload)?;
                }
                self.resident.insert(name.clone(), ptr);
                self.storage.push(buffer);
            }
            d.upload.synchronize()?;
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "{}",
                    serde_json::json!({"h3_fill_schedule": {
                        "component": component, "decision": "hoisted",
                        "requests": names.len()}})
                );
            }
            return Ok(());
        }
        let names: Vec<(String, usize)> = self
            .manifest
            .entries
            .iter()
            .filter(|(name, _)| {
                (name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
                    && !self.offsets.contains_key(*name)
            })
            .map(|(name, _)| (name.clone(), decoder_tensor_bytes(self.manifest, name)))
            .collect();
        if names.is_empty() {
            return Ok(());
        }
        let dir = self.reader.dir.clone();
        let mut specs = Vec::with_capacity(names.len());
        let mut shards = std::collections::BTreeSet::new();
        for (name, _) in &names {
            let entry = &self.manifest.entries[name.as_str()];
            shards.insert(entry.shard.as_str());
            specs.push(super::ResidentRingSpec {
                src_bytes: entry.bytes,
                cast: decoder_cast(&self.arch, name),
            });
        }
        let plan = super::plan_resident_ring(component, &dir, &specs, shards.len(), budget)?;
        if !plan.ring {
            return Ok(());
        }
        let mut requests = Vec::with_capacity(names.len());
        for (name, bytes) in &names {
            let entry = &self.manifest.entries[name.as_str()];
            let buffer = unsafe { d.upload.alloc::<u8>(*bytes)? };
            let ptr = buffer.device_ptr(&d.upload).0;
            self.resident.insert(name.clone(), ptr);
            self.storage.push(buffer);
            requests.push(super::ResidentRingRequest {
                name: name.clone(),
                entry: entry.clone(),
                destination: ptr,
                dest_len: *bytes,
                cast: decoder_cast(&self.arch, name),
            });
        }
        super::run_resident_ring(d, &dir, &requests, &plan)
    }

    /// `runtime` names the directory that holds the record of `dir`'s reader count.
    fn with_plan(
        component: &'static str,
        device: &Device,
        spec: &VaeSpec,
        dir: &Path,
        manifest: &'a TensorManifest,
        (plan, budget): (crate::prefill::DensePlacement, &super::H3Budget),
        runtime: Option<&Path>,
    ) -> Result<Self> {
        let mut loader = DecoderWeightLoad::new(dir, manifest, device.info.arch.clone());
        if plan.slot_bytes > 0 {
            let order = decoder_layer_names(manifest, spec.layers);
            let slots = plan.slots.clone();
            let workers =
                crate::backend::cuda::disk_read::dense_supply_workers(dir, manifest, runtime)?
                    .workers;
            let mut dense = DenseStreaming::with_f32_cast(
                dir,
                manifest,
                plan,
                device,
                &order,
                |name| decoder_weight_width(name) == 2,
                (None, workers),
            )?;
            let mut requests = Vec::new();
            let mut checks = Vec::new();
            let mut largest = 0usize;
            for (layer, names) in order
                .iter()
                .enumerate()
                .filter(|(layer, _)| slots[*layer].is_some())
            {
                let mut pinned = dense.host_layer(layer)?;
                let (mut source, mut runtime) = (0, 0);
                for name in names {
                    let entry = &manifest.entries[name.as_str()];
                    let end = source + entry.bytes;
                    if let Some(bytes) = &mut pinned {
                        requests.push(OwnedRead::new(
                            name,
                            entry,
                            unsafe { bytes.as_mut_ptr().add(source) },
                            entry.bytes,
                            FillCast::Raw,
                        ));
                        checks.push(FillCheck::finite(
                            layer,
                            name,
                            entry.dtype,
                            source,
                            entry.bytes,
                        ));
                        largest = largest.max(entry.bytes);
                    }
                    loader.offsets.insert(name.clone(), (layer, runtime));
                    source = end;
                    runtime += decoder_tensor_bytes(manifest, name);
                }
                ensure!(
                    pinned.is_none_or(|pinned| pinned.len() == source),
                    "{component} pinned layer byte count"
                );
            }
            let slot_bytes = dense.plan.slot_bytes;
            let slot_count = slots.iter().flatten().copied().max().map_or(0, |i| i + 1);
            loader.dense = Some(DenseTier::schedule(
                component,
                dense,
                dir,
                requests,
                checks,
                (slot_count, slot_bytes, largest),
                budget,
            )?);
        }
        loader.preload_resident(device, component, budget)?;
        Ok(loader)
    }

    fn tensor<T: Element + Copy>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        count: usize,
    ) -> Result<Tensor<T, 1>> {
        use safetensors::Dtype;
        let entry = self
            .manifest
            .entries
            .get(name)
            .with_context(|| format!("video weight {name} missing"))?;
        let width = decoder_weight_width(name);
        ensure!(
            self.consumed.insert(name.to_owned())
                && entry.dtype == Dtype::F32
                && entry.quant.is_none()
                && entry.bytes == 4 * count
                && T::DTYPE == if width == 4 { Dtype::F32 } else { Dtype::BF16 },
            "invalid source or runtime dtype for video weight {name}"
        );
        let bytes = count * width;
        let ptr = if let Some(&(layer, offset)) = self.offsets.get(name) {
            self.dense
                .as_ref()
                .context("video pinned tensor lacks stream binding")?
                .dense
                .pointer(layer, offset, bytes)?
        } else if let Some(ptr) = self.resident.get(name) {
            *ptr
        } else {
            let buffer = unsafe { s.alloc::<u8>(bytes)? };
            let ptr = {
                let (ptr, _record) = buffer.device_ptr(s);
                let chunk = self.staging.len();
                for offset in (0..bytes).step_by(chunk) {
                    let end = (offset + chunk).min(bytes);
                    let dst = &mut self.staging[..end - offset];
                    read_decoder_weight_chunk(
                        &mut self.reader,
                        self.manifest,
                        name,
                        offset,
                        dst,
                        &self.arch,
                    )?;
                    unsafe {
                        super::super::copy::htod_async(ptr + offset as u64, dst, s)?;
                    }
                }
                ptr
            };
            self.storage.push(buffer);
            ptr
        };
        ensure!(
            ptr.is_multiple_of(16),
            "video weight {name} pointer alignment"
        );
        unsafe { Tensor::new(ptr, [u32::try_from(count)?], [1], bytes as u64) }
    }

    fn linear(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        out: usize,
        input: usize,
    ) -> Result<Linear<bf16>> {
        Linear::load(
            &mut |name, count| self.tensor(s, name, count),
            name,
            out,
            input,
        )
    }
}

/// The video VAE weights read and narrowed beside the DiT compute: a pageable arena of
/// runtime-form windows plus the fill thread that produces it. No H2D happens before the
/// DiT drops; `video_weight_load` joins the thread before its first byte leaves the arena.
pub(super) struct VaeHoist {
    arena: Vec<u8>,
    windows: std::collections::BTreeMap<String, (usize, usize)>,
    fill: Option<super::PendingFill>,
}

impl VaeHoist {
    pub(super) fn arena_bytes(&self) -> usize {
        self.arena.len()
    }

    /// Joins the fill; a failed read propagates the reader's error text.
    fn join(&mut self) -> Result<()> {
        if let Some(fill) = self.fill.as_mut() {
            fill.join_fill()?;
            self.fill = None;
        }
        Ok(())
    }
}

impl Drop for VaeHoist {
    fn drop(&mut self) {
        self.join().ok();
    }
}

/// Validates one hoisted pinned window (the loader's finite checks) and copies it into the
/// dense pinned tier.
fn hoisted_pinned_window(
    arch: &crate::backend::setup::DeviceArchitecture,
    name: &str,
    entry: &TensorEntry,
    hoisted: &[u8],
    pinned: &mut [u8],
) -> Result<()> {
    super::resident_raw_finite(name, entry, decoder_cast(arch, name), hoisted)?;
    ensure!(
        pinned.len() == hoisted.len(),
        "video hoist pinned window for {name}"
    );
    pinned.copy_from_slice(hoisted);
    Ok(())
}

/// Hoist admission against remaining spendable host budget (`host_reserve` already deducted):
/// the arena stays live while decode sizes its pinned tier, so both must fit in `host_remaining`.
pub(super) fn hoist_fits(host_remaining: usize, total: usize) -> Result<bool> {
    Ok(host_remaining
        >= total
            .checked_mul(2)
            .context("video hoist admission overflow")?)
}

#[cfg(test)]
#[path = "engine_minimax_h3_vae_hoist_tests.rs"]
mod hoist_tests;

/// Reads and narrows every video VAE decoder tensor into a pageable arena on a background
/// fill thread when the DiT has no disk tier (`!disk_tier`) and `budget.host_remaining` holds
/// both the arena and the decoder's pinned tier. Charges `arena_bytes` to `budget`.
pub(super) fn hoist_video_vae(
    model: &Path,
    disk_tier: bool,
    arch: &crate::backend::setup::DeviceArchitecture,
    budget: &mut super::H3Budget,
) -> Result<Option<VaeHoist>> {
    let dir = model.join("vae");
    let spec = VaeSpec::read(model)?;
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(&spec)?;
    let names: Vec<&String> = manifest
        .entries
        .keys()
        .filter(|name| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
        .collect();
    let mut windows = std::collections::BTreeMap::new();
    let mut requests = Vec::new();
    let mut arena = Vec::new();
    let mut total = 0usize;
    for name in &names {
        let entry = &manifest.entries[name.as_str()];
        let bytes = decoder_tensor_bytes(&manifest, name);
        ensure!(total.is_multiple_of(16), "video hoist weight alignment");
        windows.insert((*name).clone(), (total, bytes));
        let cast = decoder_cast(arch, name);
        requests.push(OwnedRead::new(
            name,
            entry,
            std::ptr::null_mut(),
            bytes,
            cast,
        ));
        total += bytes;
    }
    let reason = if disk_tier { "skip:disk-tier" } else { "" };
    let fits = hoist_fits(budget.host_remaining, total)?;
    let decision = if !reason.is_empty() {
        reason
    } else if fits {
        "hoist"
    } else {
        "skip:host-budget"
    };
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_fill_schedule": {
                "component": "video-vae-hoist", "decision": decision,
                "arena_bytes": total, "requests": requests.len(),
                "host_remaining_bytes": budget.host_remaining, "host_reserve_bytes": budget.host_reserve}})
        );
    }
    if decision != "hoist" {
        return Ok(None);
    }
    budget.charge_host("video_vae_hoist", total)?;
    arena.resize(total, 0);
    let mut filled: Vec<OwnedRead> = Vec::with_capacity(requests.len());
    for mut request in requests {
        let (at, bytes) = windows[request.name()];
        request = OwnedRead::new(
            request.name(),
            request.entry(),
            unsafe { arena.as_mut_ptr().add(at) },
            bytes,
            request.cast(),
        );
        filled.push(request);
    }
    let (_, _, bounce) = super::fill_bounce_bound(&filled)?;
    let fill = super::PendingFill::spawn(&dir, filled, super::FillBounce::reserve(bounce))?;
    Ok(Some(VaeHoist {
        arena,
        windows,
        fill: Some(fill),
    }))
}

fn video_weight_load<'a>(
    d: &Device,
    spec: &VaeSpec,
    dir: &Path,
    manifest: &'a TensorManifest,
    (future, mode): (usize, super::Placement),
    hoist: &mut Option<&mut VaeHoist>,
    budget: &mut super::H3Budget,
) -> Result<DecoderWeightLoad<'a>> {
    if let Some(hoist) = hoist.as_deref_mut() {
        hoist.join()?;
    }
    let mut order = vec![Vec::new(); spec.layers];
    let mut sizes = vec![0; spec.layers];
    let mut fixed_norm1 = 0usize;
    for (name, entry) in manifest
        .entries
        .iter()
        .filter(|(name, _)| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
    {
        ensure!(
            entry.dtype == safetensors::Dtype::F32
                && entry.quant.is_none()
                && entry.bytes.is_multiple_of(4),
            "video decoder weight {name} is not published F32"
        );
        if let Some(rest) = name.strip_prefix("decoder.transformer_blocks.") {
            let (layer, field) = rest.split_once('.').context("video block role")?;
            let layer = layer.parse::<usize>()?;
            let dst = order.get_mut(layer).context("video block index")?;
            if field == DECODER_RESIDENT_BLOCK_WEIGHT {
                fixed_norm1 += 1;
                continue;
            }
            dst.push(name);
            sizes[layer] += decoder_tensor_bytes(manifest, name);
        }
    }
    ensure!(
        fixed_norm1 == spec.layers && order.iter().all(|names| names.len() == 15),
        "video block weight inventory"
    );
    let weights = decoder_weight_bytes(manifest);
    let fixed = weights - sizes.iter().sum::<usize>();
    let pending = fixed
        .checked_add(future)
        .context("video VAE weight pending overflow")?;
    let mut device_budget = budget.device_available_after("video_vae_weights", pending)?;
    if mode != super::Placement::Derived {
        let slots = 2 * sizes.iter().max().context("video VAE has no blocks")?;
        ensure!(
            slots <= device_budget,
            "video BF16 stream slots exceed device budget"
        );
        device_budget = slots;
    }
    let host = if budget.unified_pool || sizes.iter().sum::<usize>() <= device_budget {
        0
    } else {
        budget.host_remaining
    };
    let plan = crate::prefill::DensePlacement::new(&sizes, Some(&sizes), device_budget, host)?;
    ensure!(
        plan.disk_bytes == 0,
        "video BF16 pinned layer plan exceeds host budget"
    );
    ensure!(
        mode == super::Placement::Derived || plan.resident_bytes == 0,
        "forced streamed video decoder retained blocks"
    );
    let device_used = fixed
        .checked_add(plan.resident_bytes)
        .and_then(|n| n.checked_add(2 * plan.slot_bytes))
        .context("video VAE device weight charge overflow")?;
    budget.charge_device("video_vae_weights", device_used)?;
    if plan.host_bytes > 0 {
        budget.charge_host("video_vae_pinned", plan.host_bytes)?;
    }
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"video_vae_precision_placement": {
                "weight_bytes":weights,"fixed_bytes":fixed,"resident_block_bytes":plan.resident_bytes,
                "slot_bytes":2*plan.slot_bytes,"pinned_bytes":plan.host_bytes,"future_bytes":future,
                "device_remaining_bytes":budget.device_remaining,"total_bytes":budget.device_total,
                "reserve_bytes":budget.device_reserve,"dtype":"BF16/F32"
            }})
        );
    }
    let mut loader = DecoderWeightLoad::new(dir, manifest, d.info.arch.clone());
    if plan.slot_bytes > 0 {
        let slot_count = plan
            .slots
            .iter()
            .flatten()
            .copied()
            .max()
            .map_or(0, |index| index + 1);
        let mut dense = DenseStreaming::new_preloaded(dir, plan, d, &sizes)?;
        let mut requests = Vec::new();
        let mut checks = Vec::new();
        let mut largest = 0usize;
        for (layer, names) in order.iter().enumerate() {
            if let Some(pinned) = dense.host_layer(layer)? {
                let mut offset = 0;
                for name in names {
                    let bytes = decoder_tensor_bytes(manifest, name);
                    let entry = &manifest.entries[name.as_str()];
                    ensure!(offset % 16 == 0, "video pinned weight alignment");
                    loader.offsets.insert((*name).clone(), (layer, offset));
                    let cast = decoder_cast(&loader.arch, name);
                    requests.push(OwnedRead::new(
                        name,
                        entry,
                        unsafe { pinned.as_mut_ptr().add(offset) },
                        bytes,
                        cast,
                    ));
                    checks.push(FillCheck::finite(
                        layer,
                        name,
                        super::fill_element_dtype(cast, entry.dtype),
                        offset,
                        bytes,
                    ));
                    largest = largest.max(bytes);
                    offset += bytes;
                }
                ensure!(offset == pinned.len(), "video pinned layer byte count");
            }
        }
        if hoist.is_some() {
            let source = hoist.as_deref_mut().expect("checked");
            for (layer, names) in order.iter().enumerate() {
                if let Some(pinned) = dense.host_layer(layer)? {
                    let mut offset = 0;
                    for name in names {
                        let bytes = decoder_tensor_bytes(manifest, name);
                        ensure!(offset % 16 == 0, "video pinned weight alignment");
                        loader.offsets.insert((*name).clone(), (layer, offset));
                        let (at, hoisted) = source.windows[name.as_str()];
                        ensure!(
                            hoisted == bytes && at + bytes <= source.arena.len(),
                            "video hoist window for {name}"
                        );
                        hoisted_pinned_window(
                            &loader.arch,
                            name,
                            &manifest.entries[name.as_str()],
                            &source.arena[at..at + bytes],
                            &mut pinned[offset..offset + bytes],
                        )?;
                        offset += bytes;
                    }
                    ensure!(offset == pinned.len(), "video pinned layer byte count");
                }
            }
            loader.dense = Some(DenseTier { fill: None, dense });
            loader.preload_resident_from(d, "video-vae", hoist, budget)?;
            return Ok(loader);
        }
        let slot_bytes = dense.plan.slot_bytes;
        loader.dense = Some(DenseTier::schedule(
            "video-vae",
            dense,
            dir,
            requests,
            checks,
            (slot_count, slot_bytes, largest),
            budget,
        )?);
    }
    loader.preload_resident_from(d, "video-vae", hoist, budget)?;
    Ok(loader)
}

#[cfg(all(feature = "cuda", test))]
const VAE_SWIGLU_DOWN_DIM: usize = 2048;
#[cfg(all(feature = "cuda", test))]
const VAE_SWIGLU_DOWN_FFN: usize = 8192;
#[cfg(all(feature = "cuda", test))]
const VAE_SWIGLU_DOWN_GATE: usize = 16_384;
#[cfg(all(feature = "cuda", test))]
const VAE_SWIGLU_DOWN_FULL_ROWS: usize = 5391;
#[cfg(all(feature = "cuda", test))]
const VAE_SWIGLU_DOWN_TAIL_ROWS: usize = 1797;

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VaeDownLaunch {
    Off,
}

#[cfg(test)]
fn vae_down_launch_kind(
    _arch: &crate::backend::setup::DeviceArchitecture,
    _dim: usize,
    _ffn: usize,
) -> VaeDownLaunch {
    VaeDownLaunch::Off
}

#[cfg(all(feature = "cuda", test))]
struct VaeDownWeights {
    ff_in_w: Tensor<bf16, 2>,
    ff_in_b: Tensor<bf16, 1>,
    ff_out_w: Tensor<bf16, 2>,
    ff_out_b: Tensor<bf16, 1>,
}

#[cfg(all(feature = "cuda", test))]
struct VaeDownGate {
    kernel_max_ulp: u32,
    kernel_ulp_gt1: usize,
    cublas_max_ulp: u32,
    cublas_ulp_gt1: usize,
    nonfinite: usize,
    control_diffs: Option<usize>,
}

#[cfg(all(feature = "cuda", test))]
// 2026-12-03: max_bf16_ulp <= 1 against the FP64 dot. Heuristic-0 cuBLASLt K order is not bit-stable across sm89.
const VAE_DOWN_FP64_MAX_BF16_ULP: u32 = 1;
#[cfg(all(feature = "cuda", test))]
// 2026-12-03: max_fp16_ulp <= 1 against the FP64 dot of the mode-3 fp16 values.
const VAE_DOWN_FP64_MAX_FP16_ULP: u32 = 1;

#[cfg(all(feature = "cuda", test))]
fn vae_down_pattern(i: usize) -> bf16 {
    bf16::from_f32((((i.wrapping_mul(17).wrapping_add(5)) % 257) as i32 - 128) as f32 / 32.0)
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_matrix(
    s: &Arc<CudaStream>,
    buffer: &CudaSlice<bf16>,
    rows: usize,
    cols: usize,
) -> Result<Tensor<bf16, 2>> {
    view(
        buffer,
        s,
        0,
        [u32::try_from(rows)?, u32::try_from(cols)?],
        [u64::try_from(cols)?, 1],
    )
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_diff_count(
    s: &Arc<CudaStream>,
    y_ref: &CudaSlice<bf16>,
    y_got: &CudaSlice<bf16>,
) -> Result<(usize, usize)> {
    let left = s.clone_dtoh(y_ref)?;
    let right = s.clone_dtoh(y_got)?;
    ensure!(left.len() == right.len(), "vae_swiglu_down output length");
    let mut diffs = 0usize;
    let mut nonfinite = 0usize;
    for (a, b) in left.iter().zip(&right) {
        if !a.is_finite() || !b.is_finite() {
            nonfinite += 1;
        }
        if a.to_bits() != b.to_bits() {
            diffs += 1;
        }
    }
    Ok((diffs, nonfinite))
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_bf16_f64(h: bf16) -> f64 {
    f64::from(f32::from_bits(u32::from(h.to_bits()) << 16))
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_nearest_bf16(x: f64) -> u16 {
    bf16::from_f64(x).to_bits()
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_bf16_ulp_between(a: u16, b: u16) -> u32 {
    fn ord(h: u16) -> i32 {
        let mag = (h & 0x7fff) as i32;
        if (h & 0x8000) != 0 { -mag } else { mag }
    }
    ord(a).abs_diff(ord(b))
}

#[cfg(all(feature = "cuda", test))]
#[derive(Clone, Copy, Default)]
struct VaeDownUlp {
    max_ulp: u32,
    ulp_gt1: usize,
    nonfinite: usize,
}

#[cfg(all(feature = "cuda", test))]
impl VaeDownUlp {
    fn observe(&mut self, got: bf16, oracle: f64) {
        if !got.is_finite() || !oracle.is_finite() {
            self.nonfinite += 1;
        }
        let ulp = vae_down_bf16_ulp_between(got.to_bits(), vae_down_nearest_bf16(oracle));
        self.max_ulp = self.max_ulp.max(ulp);
        if ulp > 1 {
            self.ulp_gt1 += 1;
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            max_ulp: self.max_ulp.max(other.max_ulp),
            ulp_gt1: self.ulp_gt1 + other.ulp_gt1,
            nonfinite: self.nonfinite + other.nonfinite,
        }
    }
}

#[cfg(all(feature = "cuda", test))]
struct VaeDownFp64Inputs<'a> {
    gated: &'a [bf16],
    weight: &'a [bf16],
    bias: &'a [bf16],
    kernel: &'a [bf16],
    cublas: &'a [bf16],
    rows: usize,
    n: usize,
    k: usize,
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_fp64_rows(
    inputs: &VaeDownFp64Inputs<'_>,
    r0: usize,
    r1: usize,
) -> (VaeDownUlp, VaeDownUlp) {
    let mut kernel = VaeDownUlp::default();
    let mut cublas = VaeDownUlp::default();
    let n = inputs.n;
    let k = inputs.k;
    for row in r0..r1 {
        let act = &inputs.gated[row * k..(row + 1) * k];
        let y_kernel = &inputs.kernel[row * n..(row + 1) * n];
        let y_cublas = &inputs.cublas[row * n..(row + 1) * n];
        for col in 0..n {
            let w = &inputs.weight[col * k..(col + 1) * k];
            let mut acc = vae_down_bf16_f64(inputs.bias[col]);
            for i in 0..k {
                acc += vae_down_bf16_f64(act[i]) * vae_down_bf16_f64(w[i]);
            }
            kernel.observe(y_kernel[col], acc);
            cublas.observe(y_cublas[col], acc);
        }
    }
    (kernel, cublas)
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_fp64_pair(inputs: &VaeDownFp64Inputs<'_>) -> Result<(VaeDownUlp, VaeDownUlp)> {
    let rows = inputs.rows;
    let n = inputs.n;
    let k = inputs.k;
    ensure!(
        inputs.gated.len() == rows * k
            && inputs.weight.len() == n * k
            && inputs.bias.len() == n
            && inputs.kernel.len() == rows * n
            && inputs.cublas.len() == rows * n,
        "vae swiglu down fp64 shape"
    );
    let threads = std::thread::available_parallelism()
        .map(|count| count.get().clamp(1, 8))
        .unwrap_or(1);
    let mut parts = Vec::with_capacity(threads);
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(threads);
        for t in 0..threads {
            let r0 = rows * t / threads;
            let r1 = rows * (t + 1) / threads;
            joins.push(scope.spawn(move || vae_down_fp64_rows(inputs, r0, r1)));
        }
        for join in joins {
            parts.push(join.join().expect("vae swiglu down fp64 row"));
        }
    });
    let (kernel, cublas) = parts.into_iter().fold(
        (VaeDownUlp::default(), VaeDownUlp::default()),
        |acc, item| (acc.0.merge(item.0), acc.1.merge(item.1)),
    );
    Ok((kernel, cublas))
}

#[cfg(all(feature = "cuda", test))]
struct VaeDownOracle<'a> {
    gated: &'a CudaSlice<bf16>,
    y_kernel: &'a CudaSlice<bf16>,
    y_cublas: &'a CudaSlice<bf16>,
    weight: u64,
    bias: u64,
    rows: usize,
    n: usize,
    k: usize,
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_score_fp64(
    s: &Arc<CudaStream>,
    oracle: VaeDownOracle<'_>,
) -> Result<(VaeDownUlp, VaeDownUlp)> {
    let gated = s.clone_dtoh(oracle.gated)?;
    let kernel = s.clone_dtoh(oracle.y_kernel)?;
    let cublas = s.clone_dtoh(oracle.y_cublas)?;
    let mut weight = vec![bf16::from_bits(0); oracle.n * oracle.k];
    let mut bias = vec![bf16::from_bits(0); oracle.n];
    unsafe {
        crate::backend::cuda::copy::dtoh_async(&mut weight, oracle.weight, s)?;
        crate::backend::cuda::copy::dtoh_async(&mut bias, oracle.bias, s)?;
    }
    s.synchronize()?;
    let inputs = VaeDownFp64Inputs {
        gated: &gated,
        weight: &weight,
        bias: &bias,
        kernel: &kernel,
        cublas: &cublas,
        rows: oracle.rows,
        n: oracle.n,
        k: oracle.k,
    };
    let (kernel_ulp, cublas_ulp) = vae_down_fp64_pair(&inputs)?;
    let rows = oracle.rows;
    let n = oracle.n;
    let k = oracle.k;
    let kernel_max_ulp = kernel_ulp.max_ulp;
    let kernel_ulp_gt1 = kernel_ulp.ulp_gt1;
    let cublas_max_ulp = cublas_ulp.max_ulp;
    let cublas_ulp_gt1 = cublas_ulp.ulp_gt1;
    let nonfinite = kernel_ulp.nonfinite + cublas_ulp.nonfinite;
    println!(
        "H3_VAE_SWIGLU_DOWN_FP64 rows={rows} n={n} k={k} kernel_max_ulp={kernel_max_ulp} kernel_ulp_gt1={kernel_ulp_gt1} cublas_max_ulp={cublas_max_ulp} cublas_ulp_gt1={cublas_ulp_gt1} nonfinite={nonfinite}"
    );
    Ok((kernel_ulp, cublas_ulp))
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_accept_fp64(gate: &VaeDownGate, rows: usize, label: &str) -> Result<()> {
    let kernel_max_ulp = gate.kernel_max_ulp;
    let kernel_ulp_gt1 = gate.kernel_ulp_gt1;
    let cublas_max_ulp = gate.cublas_max_ulp;
    let cublas_ulp_gt1 = gate.cublas_ulp_gt1;
    let nonfinite = gate.nonfinite;
    ensure!(
        nonfinite == 0
            && kernel_max_ulp <= VAE_DOWN_FP64_MAX_BF16_ULP
            && kernel_ulp_gt1 == 0
            && cublas_max_ulp <= VAE_DOWN_FP64_MAX_BF16_ULP
            && cublas_ulp_gt1 == 0,
        "{label} fp64 rows={rows} kernel_max_ulp={kernel_max_ulp} kernel_ulp_gt1={kernel_ulp_gt1} cublas_max_ulp={cublas_max_ulp} cublas_ulp_gt1={cublas_ulp_gt1} nonfinite={nonfinite}"
    );
    Ok(())
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_sibling_gate(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    weights: &VaeDownWeights,
    rows: usize,
    control: bool,
) -> Result<VaeDownGate> {
    let dim = usize::try_from(weights.ff_out_w.shape[0])?;
    let ffn = usize::try_from(weights.ff_out_w.shape[1])?;
    let gate = ffn.checked_mul(2).context("vae swiglu down gate width")?;
    let gate_u = u32::try_from(gate)?;
    let dim_u = u32::try_from(dim)?;
    let ffn_u = u32::try_from(ffn)?;
    ensure!(dim == 1024 && ffn == 4096, "vae swiglu down sibling shape");
    ensure!(
        weights.ff_in_w.shape == [gate_u, dim_u]
            && weights.ff_in_w.stride == [dim as u64, 1]
            && weights.ff_in_b.shape == [gate_u]
            && weights.ff_in_b.stride == [1]
            && weights.ff_out_w.stride == [ffn as u64, 1]
            && weights.ff_out_b.shape == [dim_u]
            && weights.ff_out_b.stride == [1],
        "vae swiglu down sibling weight layout"
    );
    let s = Arc::clone(blas.stream());
    let x = {
        let host: Vec<bf16> = (0..rows * dim).map(vae_down_pattern).collect();
        s.clone_htod(&host)?
    };
    let gu = s.alloc_zeros::<bf16>(rows * gate)?;
    let gated = s.alloc_zeros::<bf16>(rows * ffn)?;
    let y_ref = s.alloc_zeros::<bf16>(rows * dim)?;
    let rows_u = u32::try_from(rows)?;
    blas.prepare_biased(
        rows_u,
        gate_u,
        dim_u,
        weights.ff_in_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    blas.prepare_biased(
        rows_u,
        dim_u,
        ffn_u,
        weights.ff_out_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let x_view = vae_down_matrix(&s, &x, rows, dim)?;
    let mut gu_view = TensorMut(vae_down_matrix(&s, &gu, rows, gate)?);
    blas.linear_biased(
        weights.ff_in_w,
        weights.ff_in_b,
        x_view,
        &mut gu_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let gu_ptr = pointer(&gu, &s);
    let gated_ptr = pointer(&gated, &s);
    let rows_i = i32::try_from(rows)?;
    let ffn_i = i32::try_from(ffn)?;
    unsafe {
        s.launch_builder(swiglu)
            .arg(&gu_ptr)
            .arg(&gated_ptr)
            .arg(&rows_i)
            .arg(&ffn_i)
            .arg(&3i32)
            .launch(ops::silu_mul_grid(rows, ffn, gu_ptr, gated_ptr)?)?;
    }
    let gated_view = vae_down_matrix(&s, &gated, rows, ffn)?;
    let mut y_ref_view = TensorMut(vae_down_matrix(&s, &y_ref, rows, dim)?);
    blas.linear_biased(
        weights.ff_out_w,
        weights.ff_out_b,
        gated_view,
        &mut y_ref_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let (ulp, _) = vae_down_score_fp64(
        &s,
        VaeDownOracle {
            gated: &gated,
            y_kernel: &y_ref,
            y_cublas: &y_ref,
            weight: weights.ff_out_w.ptr,
            bias: weights.ff_out_b.ptr,
            rows,
            n: dim,
            k: ffn,
        },
    )?;
    let mut control_diffs = None;
    if control {
        let zero_w = s.alloc_zeros::<bf16>(dim * ffn)?;
        let y_ctrl = s.alloc_zeros::<bf16>(rows * dim)?;
        let zero_view = vae_down_matrix(&s, &zero_w, dim, ffn)?;
        let gated_view = vae_down_matrix(&s, &gated, rows, ffn)?;
        let mut y_view = TensorMut(vae_down_matrix(&s, &y_ctrl, rows, dim)?);
        blas.linear_biased(
            zero_view,
            weights.ff_out_b,
            gated_view,
            &mut y_view,
            LinearBiasMode::BeforeOutputRound,
        )?;
        let (zero_diffs, control_nonfinite) = vae_down_diff_count(&s, &y_ref, &y_ctrl)?;
        ensure!(
            control_nonfinite == 0 && zero_diffs > 0,
            "vae swiglu down zero-weight control diffs={zero_diffs} nonfinite={control_nonfinite}"
        );
        println!(
            "H3_VAE_SWIGLU_DOWN_SIBLING_GATE control=zero_weight rows={rows} diffs={zero_diffs} FAIL_AS_REQUIRED"
        );
        control_diffs = Some(zero_diffs);
    }
    Ok(VaeDownGate {
        kernel_max_ulp: ulp.max_ulp,
        kernel_ulp_gt1: ulp.ulp_gt1,
        cublas_max_ulp: ulp.max_ulp,
        cublas_ulp_gt1: ulp.ulp_gt1,
        nonfinite: ulp.nonfinite,
        control_diffs,
    })
}

#[cfg(all(feature = "cuda", test))]
fn vae_swiglu_down_gate(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    weights: &VaeDownWeights,
    rows: usize,
    control: bool,
) -> Result<VaeDownGate> {
    ensure!(
        weights.ff_in_w.shape == [VAE_SWIGLU_DOWN_GATE as u32, VAE_SWIGLU_DOWN_DIM as u32]
            && weights.ff_in_w.stride == [VAE_SWIGLU_DOWN_DIM as u64, 1]
            && weights.ff_in_b.shape == [VAE_SWIGLU_DOWN_GATE as u32]
            && weights.ff_in_b.stride == [1]
            && weights.ff_out_w.shape == [VAE_SWIGLU_DOWN_DIM as u32, VAE_SWIGLU_DOWN_FFN as u32]
            && weights.ff_out_w.stride == [VAE_SWIGLU_DOWN_FFN as u64, 1]
            && weights.ff_out_b.shape == [VAE_SWIGLU_DOWN_DIM as u32]
            && weights.ff_out_b.stride == [1],
        "vae_swiglu_down weight layout"
    );
    let s = Arc::clone(blas.stream());
    let x = {
        let host: Vec<bf16> = (0..rows * VAE_SWIGLU_DOWN_DIM)
            .map(vae_down_pattern)
            .collect();
        s.clone_htod(&host)?
    };
    let gu = s.alloc_zeros::<bf16>(rows * VAE_SWIGLU_DOWN_GATE)?;
    let gated = s.alloc_zeros::<bf16>(rows * VAE_SWIGLU_DOWN_FFN)?;
    let y_ref = s.alloc_zeros::<bf16>(rows * VAE_SWIGLU_DOWN_DIM)?;
    let rows_u = u32::try_from(rows)?;
    blas.prepare_biased(
        rows_u,
        VAE_SWIGLU_DOWN_GATE as u32,
        VAE_SWIGLU_DOWN_DIM as u32,
        weights.ff_in_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    blas.prepare_biased(
        rows_u,
        VAE_SWIGLU_DOWN_DIM as u32,
        VAE_SWIGLU_DOWN_FFN as u32,
        weights.ff_out_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let x_view = vae_down_matrix(&s, &x, rows, VAE_SWIGLU_DOWN_DIM)?;
    let mut gu_view = TensorMut(vae_down_matrix(&s, &gu, rows, VAE_SWIGLU_DOWN_GATE)?);
    blas.linear_biased(
        weights.ff_in_w,
        weights.ff_in_b,
        x_view,
        &mut gu_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let gu_ptr = pointer(&gu, &s);
    let gated_ptr = pointer(&gated, &s);
    let rows_i = i32::try_from(rows)?;
    let ffn_i = i32::try_from(VAE_SWIGLU_DOWN_FFN)?;
    unsafe {
        s.launch_builder(swiglu)
            .arg(&gu_ptr)
            .arg(&gated_ptr)
            .arg(&rows_i)
            .arg(&ffn_i)
            .arg(&3i32)
            .launch(ops::silu_mul_grid(
                rows,
                VAE_SWIGLU_DOWN_FFN,
                gu_ptr,
                gated_ptr,
            )?)?;
    }
    let gated_view = vae_down_matrix(&s, &gated, rows, VAE_SWIGLU_DOWN_FFN)?;
    let mut y_ref_view = TensorMut(vae_down_matrix(&s, &y_ref, rows, VAE_SWIGLU_DOWN_DIM)?);
    blas.linear_biased(
        weights.ff_out_w,
        weights.ff_out_b,
        gated_view,
        &mut y_ref_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let (ulp, _) = vae_down_score_fp64(
        &s,
        VaeDownOracle {
            gated: &gated,
            y_kernel: &y_ref,
            y_cublas: &y_ref,
            weight: weights.ff_out_w.ptr,
            bias: weights.ff_out_b.ptr,
            rows,
            n: VAE_SWIGLU_DOWN_DIM,
            k: VAE_SWIGLU_DOWN_FFN,
        },
    )?;
    let mut control_diffs = None;
    if control {
        control_diffs = Some(vae_down_skip_control(blas, swiglu, weights)?);
    }
    Ok(VaeDownGate {
        kernel_max_ulp: ulp.max_ulp,
        kernel_ulp_gt1: ulp.ulp_gt1,
        cublas_max_ulp: ulp.max_ulp,
        cublas_ulp_gt1: ulp.ulp_gt1,
        nonfinite: ulp.nonfinite,
        control_diffs,
    })
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_host_pair(g: bf16, u: bf16) -> (u16, u16) {
    let gv = g.to_f32();
    let uv = u.to_f32();
    let silu = uv / (1.0 + (-uv).exp());
    if !silu.is_finite() {
        return (0, 0);
    }
    let rounded = bf16::from_f32(bf16::from_f32(silu).to_f32() * gv);
    let skipped = bf16::from_f32(silu * gv);
    (rounded.to_bits(), skipped.to_bits())
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_bf16_ulp(value: f32) -> f32 {
    let exp = ((value.abs().to_bits() >> 23) & 0xff) as i32;
    2f32.powi(exp - 134)
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_skip_ratio(
    gu_row: &[bf16],
    gated_row: &[bf16],
    y_row: &[bf16],
    weight: &[bf16],
    skipped: &mut [bf16],
) -> f32 {
    let mut changed = Vec::new();
    for k in 0..VAE_SWIGLU_DOWN_FFN {
        let (rounded, skip_bits) = vae_down_host_pair(gu_row[k], gu_row[VAE_SWIGLU_DOWN_FFN + k]);
        if rounded != skip_bits && gated_row[k].to_bits() != skip_bits {
            skipped[k] = bf16::from_bits(skip_bits);
            changed.push((k, skipped[k].to_f32() - gated_row[k].to_f32()));
        } else {
            skipped[k] = gated_row[k];
        }
    }
    if changed.is_empty() {
        return 0.0;
    }
    let mut best = 0f32;
    for (n, y) in y_row.iter().enumerate() {
        let mut delta = 0f32;
        let base = n * VAE_SWIGLU_DOWN_FFN;
        for &(k, d) in &changed {
            delta += d * weight[base + k].to_f32();
        }
        let ratio = delta.abs() / vae_down_bf16_ulp(y.to_f32()).max(f32::MIN_POSITIVE);
        if ratio > best {
            best = ratio;
        }
        if best > 8.0 {
            break;
        }
    }
    best
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_skip_pick(
    s: &Arc<CudaStream>,
    gu: &CudaSlice<bf16>,
    gated: &CudaSlice<bf16>,
    y_fused: &CudaSlice<bf16>,
    weight: &[bf16],
    rows: usize,
) -> Result<(usize, Vec<bf16>, f32)> {
    let mut best_row = 0usize;
    let mut best_skipped = vec![bf16::from_bits(0); VAE_SWIGLU_DOWN_FFN];
    let mut best_ratio = 0f32;
    for row in 0..rows.min(8) {
        let gu_row =
            s.clone_dtoh(&gu.slice(row * VAE_SWIGLU_DOWN_GATE..(row + 1) * VAE_SWIGLU_DOWN_GATE))?;
        let gated_row =
            s.clone_dtoh(&gated.slice(row * VAE_SWIGLU_DOWN_FFN..(row + 1) * VAE_SWIGLU_DOWN_FFN))?;
        let y_row = s.clone_dtoh(
            &y_fused.slice(row * VAE_SWIGLU_DOWN_DIM..(row + 1) * VAE_SWIGLU_DOWN_DIM),
        )?;
        let mut skipped = gated_row.clone();
        let ratio = vae_down_skip_ratio(&gu_row, &gated_row, &y_row, weight, &mut skipped);
        if ratio > best_ratio {
            best_ratio = ratio;
            best_row = row;
            best_skipped = skipped;
        }
        if ratio > 8.0 {
            break;
        }
    }
    ensure!(
        best_ratio > 1.0,
        "vae_swiglu_down skip-round control best_ratio {best_ratio}"
    );
    Ok((best_row, best_skipped, best_ratio))
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_skip_control(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    weights: &VaeDownWeights,
) -> Result<usize> {
    let rows = 1usize;
    let s = Arc::clone(blas.stream());
    let gu_host: Vec<bf16> = (0..VAE_SWIGLU_DOWN_GATE).map(vae_down_pattern).collect();
    let gu = s.clone_htod(&gu_host)?;
    let mut gated = s.alloc_zeros::<bf16>(VAE_SWIGLU_DOWN_FFN)?;
    let y_ref = s.alloc_zeros::<bf16>(VAE_SWIGLU_DOWN_DIM)?;
    blas.prepare_biased(
        1,
        VAE_SWIGLU_DOWN_DIM as u32,
        VAE_SWIGLU_DOWN_FFN as u32,
        weights.ff_out_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let gu_ptr = pointer(&gu, &s);
    let gated_ptr = pointer(&gated, &s);
    let rows_i = 1i32;
    let ffn_i = i32::try_from(VAE_SWIGLU_DOWN_FFN)?;
    unsafe {
        s.launch_builder(swiglu)
            .arg(&gu_ptr)
            .arg(&gated_ptr)
            .arg(&rows_i)
            .arg(&ffn_i)
            .arg(&3i32)
            .launch(ops::silu_mul_grid(
                rows,
                VAE_SWIGLU_DOWN_FFN,
                gu_ptr,
                gated_ptr,
            )?)?;
    }
    let gated_view = vae_down_matrix(&s, &gated, rows, VAE_SWIGLU_DOWN_FFN)?;
    let mut y_ref_view = TensorMut(vae_down_matrix(&s, &y_ref, rows, VAE_SWIGLU_DOWN_DIM)?);
    blas.linear_biased(
        weights.ff_out_w,
        weights.ff_out_b,
        gated_view,
        &mut y_ref_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let (ulp, _) = vae_down_score_fp64(
        &s,
        VaeDownOracle {
            gated: &gated,
            y_kernel: &y_ref,
            y_cublas: &y_ref,
            weight: weights.ff_out_w.ptr,
            bias: weights.ff_out_b.ptr,
            rows,
            n: VAE_SWIGLU_DOWN_DIM,
            k: VAE_SWIGLU_DOWN_FFN,
        },
    )?;
    ensure!(
        ulp.nonfinite == 0 && ulp.max_ulp <= VAE_DOWN_FP64_MAX_BF16_ULP && ulp.ulp_gt1 == 0,
        "vae_swiglu_down skip-round setup max_ulp={} ulp_gt1={} nonfinite={}",
        ulp.max_ulp,
        ulp.ulp_gt1,
        ulp.nonfinite
    );
    let mut weight = vec![bf16::from_bits(0); VAE_SWIGLU_DOWN_DIM * VAE_SWIGLU_DOWN_FFN];
    unsafe {
        crate::backend::cuda::copy::dtoh_async(&mut weight, weights.ff_out_w.ptr, &s)?;
    }
    s.synchronize()?;
    let (row, skipped, best_ratio) = vae_down_skip_pick(&s, &gu, &gated, &y_ref, &weight, rows)?;
    let start = row * VAE_SWIGLU_DOWN_FFN;
    s.memcpy_htod(
        &skipped,
        &mut gated.slice_mut(start..start + VAE_SWIGLU_DOWN_FFN),
    )?;
    let y_ctrl = s.alloc_zeros::<bf16>(rows * VAE_SWIGLU_DOWN_DIM)?;
    let gated_view = vae_down_matrix(&s, &gated, rows, VAE_SWIGLU_DOWN_FFN)?;
    let mut y_view = TensorMut(vae_down_matrix(&s, &y_ctrl, rows, VAE_SWIGLU_DOWN_DIM)?);
    blas.linear_biased(
        weights.ff_out_w,
        weights.ff_out_b,
        gated_view,
        &mut y_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let got = s.clone_dtoh(&y_ctrl)?;
    let reference = s.clone_dtoh(&y_ref)?;
    let row_range = row * VAE_SWIGLU_DOWN_DIM..(row + 1) * VAE_SWIGLU_DOWN_DIM;
    let mut hit = 0usize;
    let mut bleed = 0usize;
    for (i, (left, right)) in got.iter().zip(&reference).enumerate() {
        if left.to_bits() != right.to_bits() {
            if row_range.contains(&i) {
                hit += 1;
            } else {
                bleed += 1;
            }
        }
    }
    ensure!(
        hit > 0 && bleed == 0,
        "vae_swiglu_down skip-round control hit={hit} bleed={bleed} best_ratio={best_ratio} row={row}"
    );
    println!(
        "H3_VAE_SWIGLU_DOWN_GATE control=skip_round rows={rows} row={row} ratio={best_ratio:.3} diffs={hit} FAIL_AS_REQUIRED"
    );
    Ok(hit)
}

impl VideoDecoder {
    pub(crate) fn new(
        d: &Device,
        spec: &VaeSpec,
        dir: &Path,
        manifest: &TensorManifest,
        placement: (usize, super::Placement),
        mut hoist: Option<&mut VaeHoist>,
        budget: &mut super::H3Budget,
    ) -> Result<Self> {
        Self::from_weights(
            d,
            spec,
            video_weight_load(d, spec, dir, manifest, placement, &mut hoist, budget)?,
        )
    }

    #[cfg(feature = "cuda")]
    pub(super) fn with_plan(
        device: &Device,
        (spec, dir, manifest): (&VaeSpec, &Path, &TensorManifest),
        plan: crate::prefill::DensePlacement,
        budget: &super::H3Budget,
        runtime: &Path,
    ) -> Result<Self> {
        let weights = DecoderWeightLoad::with_plan(
            "video-vae",
            device,
            spec,
            dir,
            manifest,
            (plan, budget),
            Some(runtime),
        )?;
        Self::from_weights(device, spec, weights)
    }

    fn from_weights(d: &Device, spec: &VaeSpec, mut load: DecoderWeightLoad<'_>) -> Result<Self> {
        let vision = cubin::module(&d.ctx, "vision_ops")?;
        let common = cubin::module(&d.ctx, "q38_common")?;
        let act = cubin::module(&d.ctx, "act")?;
        let vision_mod = Arc::clone(&vision);
        let common_mod = Arc::clone(&common);
        let act_mod = Arc::clone(&act);
        let s = &d.stream;
        let manifest = load.manifest;
        ensure!(
            spec.dim <= 2048,
            "VAE decoder dim {} exceeds residual RMSNorm limit",
            spec.dim
        );
        let (dim, latent, ffn) = (spec.dim, spec.latent_channels, spec.ffn);
        let post_quant = load.linear(s, "post_quant_conv", latent, latent)?;
        let proj_in = load.linear(s, "decoder.proj_in", dim, latent)?;
        let registers = load.tensor(s, "decoder.register_tokens", spec.registers * dim)?;
        let norm_out = (
            load.tensor(s, "decoder.norm_out.weight", dim)?,
            load.tensor(s, "decoder.norm_out.bias", dim)?,
        );
        let proj_out = load.linear(s, "decoder.proj_out", spec.patch_width(), dim)?;
        let mut blocks = Vec::with_capacity(spec.layers);
        for layer in 0..spec.layers {
            let b = format!("decoder.transformer_blocks.{layer}");
            blocks.push(DecoderBlock {
                q: load.linear(s, &format!("{b}.attn.to_q"), dim, dim)?,
                k: load.linear(s, &format!("{b}.attn.to_k"), dim, dim)?,
                v: load.linear(s, &format!("{b}.attn.to_v"), dim, dim)?,
                out: load.linear(s, &format!("{b}.attn.to_out.0"), dim, dim)?,
                ff_in: load.linear(s, &format!("{b}.ff.net.0.proj"), 2 * ffn, dim)?,
                ff_out: load.linear(s, &format!("{b}.ff.net.2"), dim, ffn)?,
                norm1: load.tensor(s, &format!("{b}.norm1.weight"), dim)?,
                norm2: load.tensor(s, &format!("{b}.norm2.weight"), dim)?,
                scale1: load.tensor(s, &format!("{b}.scale1"), dim)?,
                scale2: load.tensor(s, &format!("{b}.scale2"), dim)?,
            });
        }
        ensure!(
            load.consumed.len()
                == manifest
                    .entries
                    .keys()
                    .filter(|n| { n.starts_with("decoder.") || n.starts_with("post_quant_conv.") })
                    .count(),
            "VAE decoder tensor inventory mismatch"
        );
        ensure!(
            spec.head_dim <= 64
                && spec.head_dim.is_multiple_of(2)
                && spec.rope_dims.is_multiple_of(2),
            "rms_rotary_pack_qkv_lanes_bf16 takes an even head_dim of at most 64 and even rotary dims, not {} and {}",
            spec.head_dim,
            spec.rope_dims
        );
        Ok(Self {
            spec: spec.clone(),
            post_quant,
            proj_in,
            registers,
            norm_out,
            proj_out,
            blocks,
            tier: load.dense.map(std::cell::RefCell::new),
            _weights: load.storage,
            kernels: VaeKernels {
                video_stitch: vision.load_function("video_tile_stitch_bf16")?,
                latent_rows: vision.load_function("latent_rows_bf16")?,
                rgb: vision.load_function("planar_bf16_to_rgb_u8")?,
                stitch: vision.load_function("tile_stitch_bf16")?,
                append: vision.load_function("append_register_rows_bf16_to_f32")?,
                rms: vision.load_function("vision_rms_scale_f32")?,
                head_pack: vision.load_function("rms_rotary_pack_qkv_lanes_bf16")?,
                norm_out: common.load_function("layer_norm_f32_to_bf16")?,
                residual: vision.load_function("scaled_residual_f32")?,
                residual_rms: vision.load_function("scaled_residual_rms_f32")?,
                patches: vision.load_function("unpatchify_bf16")?,
                swiglu: act.load_function("silu_mul")?,
                vision: vision_mod,
                common: common_mod,
                act: act_mod,
                fp16_store: d.info.arch.fp16_stored_half(),
            },
            #[cfg(test)]
            prefix_only: false,
        })
    }

    pub(crate) fn rgb(
        &self,
        d: &Device,
        decoded: &CudaSlice<bf16>,
        shape: (usize, usize, usize),
        budget: &super::H3Budget,
    ) -> Result<CudaSlice<u8>> {
        let count = shape
            .0
            .checked_mul(shape.2)
            .and_then(|n| n.checked_mul(3))
            .context("RGB output overflow")?;
        budget.require_device("video_rgb_output", count)?;
        let output = unsafe { d.stream.alloc::<u8>(count)? };
        self.rgb_into(d, decoded, &output, shape)?;
        Ok(output)
    }

    pub(super) fn rgb_into(
        &self,
        d: &Device,
        decoded: &CudaSlice<bf16>,
        output: &impl DevicePtr<u8>,
        shape: (usize, usize, usize),
    ) -> Result<()> {
        planar_f32_to_rgb_u8(
            d,
            &self.kernels.rgb,
            decoded,
            output,
            shape,
            (
                VAE_PIXEL_MEAN.map(|v| v as f32),
                VAE_PIXEL_STD.map(|v| v as f32),
            ),
        )
    }

    pub(crate) fn work(
        &self,
        d: &Device,
        tiles: &VaeTiles,
        shape: (usize, usize, usize),
        budget: &mut super::H3Budget,
    ) -> Result<TileWork> {
        let spec = &self.spec;
        let tile = (
            spec.chunk_latents() + spec.overlap_latents(),
            tiles.height / spec.spatial_ratio,
            tiles.width / spec.spatial_ratio,
        );
        let plan = DecodePlan::new(spec, shape.0)?;
        let total_frames = plan.chunks
            * (spec.chunk_latents() * spec.temporal_ratio - spec.frame_pre_padding())
            + tile.0 * spec.temporal_ratio
            - spec.chunk_latents() * spec.temporal_ratio
            - spec.frame_pre_padding();
        let canvas = (shape.1 * spec.spatial_ratio, shape.2 * spec.spatial_ratio);
        let mandatory = decode_bytes(spec, tiles)?
            + 2 * spec.out_channels * total_frames * canvas.0 * canvas.1
            + 2 * spec.latent_channels * shape.0 * shape.1 * shape.2;
        let work_budget = budget.device_available_after("video_vae_work", mandatory)?;
        let cap = Self::work_batch_cap(d, spec, tile, tiles.count())?;
        let (batch, bytes) = Self::work_batch(spec, tile, tiles.count(), cap, work_budget)?;
        budget.charge_device("video_vae_work", bytes)?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"video_vae_bf16_plan":{
            "linear_batch":batch,"attention_batch":batch,"work_bytes":bytes,"future_bytes":mandatory,"budget":work_budget}})
            );
        }
        TileWork::new(&d.stream, spec, tile, (batch, tiles.count()))
    }

    pub(super) fn work_batch(
        spec: &VaeSpec,
        tile: (usize, usize, usize),
        slots: usize,
        cap: usize,
        budget: usize,
    ) -> Result<(usize, usize)> {
        ensure!(cap > 0, "video BF16 decoder launch limits exclude one tile");
        for batch in (1..=cap).rev() {
            let bytes = TileWork::batch_bytes(spec, tile, batch, slots)?;
            if bytes <= budget {
                return Ok((batch, bytes));
            }
        }
        anyhow::bail!(
            "video BF16 decoder needs {} bytes for one tile; budget {budget}",
            TileWork::batch_bytes(spec, tile, 1, slots)?
        )
    }

    pub(super) fn work_batch_cap(
        d: &Device,
        spec: &VaeSpec,
        tile: (usize, usize, usize),
        slots: usize,
    ) -> Result<usize> {
        let tokens = tile.0 * tile.1 * tile.2 + spec.registers + 1;
        let [grid_x, _, grid_z] = crate::backend::cuda::max_grid_dim(&d.ctx)?;
        let (grid_x, grid_z) = (grid_x as usize, grid_z as usize);
        Ok(slots
            .min(grid_z)
            .min(grid_x / (2 * tokens * spec.heads))
            .min(i32::MAX as usize / (tokens * spec.ffn)))
    }

    pub(crate) fn bind(&self, blas: &mut Blas, work: &TileWork) -> Result<()> {
        self.bind_groups(blas, work, work.batch)
    }

    pub(super) fn bind_groups(&self, blas: &mut Blas, work: &TileWork, cap: usize) -> Result<()> {
        debug_assert!(work.batch <= cap);
        for &(active, _) in &work.attention {
            let mut bind = |linear: &Linear<bf16>, stride| {
                if let Some(result) = super::platform::bind_vae_group(
                    blas,
                    (work.batch, cap),
                    (active, stride),
                    linear.weight.shape,
                    linear.bias,
                ) {
                    return result;
                }
                linear.bind(blas, active * stride)
            };
            bind(&self.post_quant, work.patches)?;
            bind(&self.proj_in, work.patches)?;
            bind(&self.proj_out, work.tokens)?;
            for b in &self.blocks {
                for linear in [&b.q, &b.k, &b.v, &b.out, &b.ff_in, &b.ff_out] {
                    bind(linear, work.tokens)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn batch_setup(
        &self,
        d: &Device,
        blas: &mut Blas,
        tiles: &VaeTiles,
        shape: (usize, usize, usize),
        budget: &mut super::H3Budget,
    ) -> Result<()> {
        let work = self.work(d, tiles, shape, budget)?;
        self.bind(blas, &work)?;
        println!(
            "PASS VIDEO_BF16_SETUP linear={} attention={} bytes={}",
            work.batch,
            work.batch,
            work.allocated_bytes()
        );
        Ok(())
    }

    fn block(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        w: &mut TileWork,
        (layer, active): (usize, usize),
        #[cfg(test)] observe: &mut impl FnMut(&str, ImageRows<'_>) -> Result<()>,
    ) -> Result<()> {
        let b = &self.blocks[layer];
        let spec = &self.spec;
        let rows = active * w.tokens;
        let dim = spec.dim;
        let n = rows * dim;
        let mat = |buffer| rows_view(buffer, s, 0, rows, dim, dim);
        let fp16 = self.kernels.fp16_store;
        let vision = Arc::clone(&self.kernels.vision);
        let act = Arc::clone(&self.kernels.act);
        let norm = |weight: Tensor<f32, 1>| -> Result<()> {
            fp16_store(fp16, s, &vision, "rms", || {
                unsafe {
                    s.launch_builder(&self.kernels.rms)
                        .arg(&pointer(&w.x, s))
                        .arg(&weight.ptr)
                        .arg(&1u32)
                        .arg(&0u64)
                        .arg(&pointer(&w.norm, s))
                        .arg(&(dim as u32))
                        .arg(&spec.norm_eps)
                        .launch(ops::grid(rows, 256))?;
                }
                Ok(())
            })
        };
        let residual = |scale: Tensor<f32, 1>| -> Result<()> {
            unsafe {
                s.launch_builder(&self.kernels.residual)
                    .arg(&pointer(&w.x, s))
                    .arg(&pointer(&w.o, s))
                    .arg(&scale.ptr)
                    .arg(&(n as u64))
                    .arg(&(dim as u32))
                    .launch(flat(n))?;
            }
            Ok(())
        };
        let residual_norm = |res_scale: Tensor<f32, 1>, norm_scale: Tensor<f32, 1>| -> Result<()> {
            fp16_store(fp16, s, &vision, "residual_rms", || {
                unsafe {
                    s.launch_builder(&self.kernels.residual_rms)
                        .arg(&pointer(&w.x, s))
                        .arg(&pointer(&w.o, s))
                        .arg(&res_scale.ptr)
                        .arg(&norm_scale.ptr)
                        .arg(&0u64)
                        .arg(&pointer(&w.norm, s))
                        .arg(&(dim as u32))
                        .arg(&spec.norm_eps)
                        .launch(ops::grid(rows, 256))?;
                }
                Ok(())
            })
        };
        if layer == 0 {
            norm(b.norm1)?;
        }
        for (j, linear) in [&b.q, &b.k, &b.v].into_iter().enumerate() {
            linear.apply(
                blas,
                mat(&w.norm)?,
                rows_view(&w.ff, s, j * n, rows, dim, dim)?,
            )?;
        }
        #[cfg(test)]
        if layer == 0 {
            observe("q0", (DecoderRows::Bf16(&w.ff), 0, w.tokens, dim))?;
            observe("k0", (DecoderRows::Bf16(&w.ff), n, w.tokens, dim))?;
        }
        fp16_store(fp16, s, &vision, "head_pack", || {
            unsafe {
                s.launch_builder(&self.kernels.head_pack)
                    .arg(&pointer(&w.ff, s))
                    .arg(&pointer(&w.rope, s))
                    .arg(&pointer(&w.q, s))
                    .arg(&pointer(&w.k, s))
                    .arg(&pointer(&w.v, s))
                    .arg(&(rows as u32))
                    .arg(&(w.tokens as u32))
                    .arg(&(spec.heads as u32))
                    .arg(&(spec.head_dim as u32))
                    .arg(&(spec.rope_dims as u32))
                    .arg(&spec.norm_eps)
                    .launch(ops::grid((rows * spec.heads).div_ceil(32), 256))?;
            }
            Ok(())
        })?;
        let (_, flash) = w
            .attention
            .iter_mut()
            .find(|(tiles, _)| *tiles == active)
            .context("video attention batch is outside setup")?;
        flash.run(
            &w.q,
            dim,
            &w.k,
            &w.v,
            &mut w.attn,
            Shape {
                rows,
                start: 0,
                q_heads: spec.heads,
                kv_heads: spec.heads,
                head_dim: spec.head_dim,
                capacity: rows,
                causal: false,
                window_left: None,
            },
        )?;
        b.out.apply(blas, mat(&w.attn)?, mat(&w.o)?)?;
        residual_norm(b.scale1, b.norm2)?;
        let f = spec.ffn;
        b.ff_in.apply(
            blas,
            mat(&w.norm)?,
            rows_view(&w.ff, s, 0, rows, 2 * f, 2 * f)?,
        )?;
        let (gu, y) = (pointer(&w.ff, s), pointer(&w.gated, s));
        fp16_store(fp16, s, &act, "swiglu", || {
            unsafe {
                s.launch_builder(&self.kernels.swiglu)
                    .arg(&gu)
                    .arg(&y)
                    .arg(&(rows as i32))
                    .arg(&(f as i32))
                    .arg(&3i32)
                    .launch(ops::silu_mul_grid(rows, f, gu, y)?)?;
            }
            Ok(())
        })?;
        b.ff_out
            .apply(blas, rows_view(&w.gated, s, 0, rows, f, f)?, mat(&w.o)?)?;
        if let Some(next) = self.blocks.get(layer + 1) {
            residual_norm(b.scale2, next.norm1)
        } else {
            residual(b.scale2)
        }
    }

    fn tile(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        w: &mut TileWork,
        z: &LatentVideo<'_>,
        (origins, first_frame): (&[(usize, usize)], usize),
        (raw, slot): (&CudaSlice<bf16>, usize),
    ) -> Result<()> {
        let spec = &self.spec;
        let active = origins.len();
        ensure!(active > 0 && active <= w.batch, "video tile batch capacity");
        ensure!(
            (slot + active) * w.pixels() <= raw.len(),
            "video raw tile capacity"
        );
        let p = w.patches;
        for (tile, &(row, col)) in origins.iter().enumerate() {
            ensure!(
                first_frame + w.frames <= z.frames
                    && row + w.height <= z.height
                    && col + w.width <= z.width,
                "video tile input capacity"
            );
            let target = pointer(&w.latent, s) + (2 * tile * p * spec.latent_channels) as u64;
            unsafe {
                s.launch_builder(&self.kernels.latent_rows)
                    .arg(&pointer(z.data, s))
                    .arg(&target)
                    .arg(&(spec.latent_channels as u32))
                    .arg(&(z.frames as u32))
                    .arg(&(z.height as u32))
                    .arg(&(z.width as u32))
                    .arg(&(first_frame as u32))
                    .arg(&(row as u32))
                    .arg(&(col as u32))
                    .arg(&(w.frames as u32))
                    .arg(&(w.height as u32))
                    .arg(&(w.width as u32))
                    .launch(flat(p * spec.latent_channels))?;
            }
        }
        self.project_tiles(
            (s, blas),
            w,
            active,
            (raw, slot),
            #[cfg(test)]
            |_, _| Ok(()),
        )
    }

    fn project_tiles(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut TileWork,
        active: usize,
        (raw, slot): (&CudaSlice<bf16>, usize),
        #[cfg(test)] mut observe: impl FnMut(&str, ImageRows<'_>) -> Result<()>,
    ) -> Result<()> {
        let spec = &self.spec;
        let p = w.patches;
        let latent = |data| {
            rows_view(
                data,
                s,
                0,
                active * p,
                spec.latent_channels,
                spec.latent_channels,
            )
        };
        self.post_quant
            .apply(blas, latent(&w.latent)?, latent(&w.latent_q)?)?;
        self.proj_in.apply(
            blas,
            latent(&w.latent_q)?,
            rows_view(&w.o, s, 0, active * p, spec.dim, spec.dim)?,
        )?;
        #[cfg(test)]
        observe("proj_in", (DecoderRows::Bf16(&w.o), 0, p, spec.dim))?;
        #[cfg(test)]
        if self.prefix_only {
            return Ok(());
        }
        let rows = active * w.tokens;
        unsafe {
            s.launch_builder(&self.kernels.append)
                .arg(&pointer(&w.o, s))
                .arg(&self.registers.ptr)
                .arg(&pointer(&w.x, s))
                .arg(&(active as u32))
                .arg(&(p as u32))
                .arg(&(spec.registers as u32))
                .arg(&(spec.dim as u32))
                .launch(flat(rows * spec.dim))?;
        }
        for layer in 0..self.blocks.len() {
            if let Some(tier) = &self.tier {
                tier.borrow_mut().ready()?.begin(layer, s)?;
            }
            self.block(
                s,
                blas,
                w,
                (layer, active),
                #[cfg(test)]
                &mut observe,
            )?;
            #[cfg(test)]
            if layer == 0 || layer + 1 == spec.layers {
                let role = if layer == 0 { "block0" } else { "block_last" };
                observe(role, (DecoderRows::F32(&w.x), 0, w.tokens, spec.dim))?;
            }
            if let Some(tier) = &self.tier {
                tier.borrow_mut().ready()?.end(layer, s)?;
            }
        }
        let common = Arc::clone(&self.kernels.common);
        fp16_store(self.kernels.fp16_store, s, &common, "norm_out", || {
            unsafe {
                s.launch_builder(&self.kernels.norm_out)
                    .arg(&pointer(&w.x, s))
                    .arg(&self.norm_out.0.ptr)
                    .arg(&self.norm_out.1.ptr)
                    .arg(&pointer(&w.norm, s))
                    .arg(&(rows as u32))
                    .arg(&(spec.dim as u32))
                    .arg(&spec.norm_eps)
                    .launch(ops::grid(rows, 256))?;
            }
            Ok(())
        })?;
        let width = spec.patch_width();
        self.proj_out.apply(
            blas,
            rows_view(&w.norm, s, 0, rows, spec.dim, spec.dim)?,
            rows_view(&w.patch_rows, s, 0, rows, width, width)?,
        )?;
        for tile in 0..active {
            let source = pointer(&w.patch_rows, s) + (2 * tile * w.tokens * width) as u64;
            let target = pointer(raw, s) + (2 * (slot + tile) * w.pixels()) as u64;
            unsafe {
                s.launch_builder(&self.kernels.patches)
                    .arg(&source)
                    .arg(&target)
                    .arg(&(w.frames as u32))
                    .arg(&(w.height as u32))
                    .arg(&(w.width as u32))
                    .arg(&(spec.out_channels as u32))
                    .arg(&(spec.temporal_ratio as u32))
                    .arg(&(spec.spatial_ratio as u32))
                    .launch(flat(w.pixels()))?;
            }
        }
        Ok(())
    }

    pub(crate) fn decode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        w: &mut TileWork,
        tiles: &VaeTiles,
        z: LatentVideo<'_>,
        out: &mut CudaSlice<bf16>,
    ) -> Result<DecodePlan> {
        let spec = &self.spec;
        let r = spec.spatial_ratio;
        let plan = DecodePlan::new(spec, z.frames)?;
        ensure!(
            plan.pad == 0,
            "padded latent lengths ({} pad frames) are not bound",
            plan.pad
        );
        let (chunk, overlap) = (spec.chunk_latents(), spec.overlap_latents());
        ensure!(
            w.frames == chunk + overlap
                && w.height * r == tiles.height
                && w.width * r == tiles.width,
            "tile work {}x{}x{} does not match the tile grid {}x{} px",
            w.frames,
            w.height,
            w.width,
            tiles.height,
            tiles.width
        );
        let height = z
            .height
            .checked_mul(r)
            .context("video stitch height overflow")?;
        let width = z
            .width
            .checked_mul(r)
            .context("video stitch width overflow")?;
        let stitch = VideoStitch::new(spec, tiles, [height, width], plan)?;
        ensure!(
            out.len() == stitch.output_words,
            "video stitch output extent mismatch"
        );
        let (rows, cols) = (&tiles.rows, &tiles.cols);
        let grid: Vec<u32> = rows
            .0
            .iter()
            .chain(&rows.1)
            .chain(&cols.0)
            .chain(&cols.1)
            .map(|&v| u32::try_from(v))
            .collect::<Result<_, _>>()?;
        let grid = s.clone_htod(&grid)?;
        let raw = s.alloc_zeros::<bf16>(stitch.raw_words)?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_vae_decode": {"chunks": plan.chunks, "tiles": tiles.count(), "tokens_per_tile": w.tokens,
                "frames": plan.frames, "raw_tile_bytes": 2 * raw.len(), "canvas_bytes": 0,
                "output_bytes": 2 * out.len()}})
            );
        }
        let origins: Vec<_> = rows
            .0
            .iter()
            .flat_map(|&row| cols.0.iter().map(move |&col| (row / r, col / r)))
            .collect();
        for i in 0..plan.chunks {
            let fp16_batch =
                super::Fp16StoreBatch::begin(self.kernels.fp16_store, s, "video_vae_decode")?;
            fp16_batch.arm(
                s,
                &[
                    (&self.kernels.vision, "vision"),
                    (&self.kernels.common, "common"),
                    (&self.kernels.act, "act"),
                ],
            )?;
            for (group, origins) in origins.chunks(w.batch).enumerate() {
                self.tile(
                    s,
                    blas,
                    w,
                    &z,
                    (origins, i * chunk),
                    (&raw, group * w.batch),
                )?;
            }
            fp16_store(
                self.kernels.fp16_store,
                s,
                &self.kernels.vision,
                "stitch",
                || stitch.launch(s, &self.kernels.video_stitch, &raw, &grid, out, i),
            )?;
            fp16_batch.finish(s)?;
        }
        Ok(plan)
    }
}

/// BF16 raw tile storage for one video clip.
pub(crate) fn decode_bytes(spec: &VaeSpec, tiles: &VaeTiles) -> Result<usize> {
    let latents = spec
        .chunk_latents()
        .checked_add(spec.overlap_latents())
        .context("video stitch latent extent overflow")?;
    [
        latents,
        spec.temporal_ratio,
        spec.out_channels,
        tiles.rows.0.len(),
        tiles.cols.0.len(),
        tiles.height,
        tiles.width,
        size_of::<bf16>(),
    ]
    .into_iter()
    .try_fold(1usize, |n, d| {
        n.checked_mul(d)
            .context("video stitch raw byte extent overflow")
    })
}

#[cfg(all(test, feature = "cuda"))]
#[path = "engine_minimax_h3_video_stitch_tests.rs"]
mod video_stitch_tests;

struct VideoStitch {
    grid: [u32; 2],
    tile: [u32; 2],
    canvas: [u32; 2],
    planes: u32,
    clip: u32,
    pre: u32,
    kept: u32,
    tail: u32,
    frames: u32,
    raw_words: usize,
    output_words: usize,
    clip_words: usize,
}

impl VideoStitch {
    fn new(spec: &VaeSpec, tiles: &VaeTiles, [h, w]: [usize; 2], plan: DecodePlan) -> Result<Self> {
        let raw_words = decode_bytes(spec, tiles)? / size_of::<bf16>();
        let pixels = h.checked_mul(w).context("video stitch canvas overflow")?;
        let clip = (spec.chunk_latents() + spec.overlap_latents()) * spec.temporal_ratio;
        let pre = spec.frame_pre_padding();
        let kept = (spec.chunk_latents() * spec.temporal_ratio)
            .checked_sub(pre)
            .context("video stitch pre-padding exceeds lead")?;
        let tail = if spec.token_drop == 0 {
            0
        } else {
            spec.frame_overlap()
        };
        ensure!(
            pixels > 0
                && raw_words > 0
                && kept > 0
                && tail <= kept
                && plan.pad == 0
                && plan
                    .chunks
                    .checked_mul(kept)
                    .and_then(|n| n.checked_add(tail))
                    == Some(plan.frames),
            "invalid video stitch frame layout"
        );
        let planes = spec.out_channels * clip;
        let clip_words = pixels
            .checked_mul(planes)
            .context("video stitch clip extent overflow")?;
        let output_words = pixels
            .checked_mul(spec.out_channels)
            .and_then(|n| n.checked_mul(plan.frames))
            .context("video stitch output extent overflow")?;
        Ok(Self {
            grid: [
                tiles.rows.0.len().try_into()?,
                tiles.cols.0.len().try_into()?,
            ],
            tile: [tiles.height.try_into()?, tiles.width.try_into()?],
            canvas: [h.try_into()?, w.try_into()?],
            planes: planes.try_into()?,
            clip: clip.try_into()?,
            pre: pre.try_into()?,
            kept: kept.try_into()?,
            tail: tail.try_into()?,
            frames: plan.frames.try_into()?,
            raw_words,
            output_words,
            clip_words,
        })
    }

    fn launch(
        &self,
        s: &Arc<CudaStream>,
        kernel: &CudaFunction,
        raw: &CudaSlice<bf16>,
        grid: &CudaSlice<u32>,
        out: &mut impl DevicePtrMut<bf16>,
        chunk: usize,
    ) -> Result<()> {
        let dst = u32::try_from(chunk)?
            .checked_mul(self.kept)
            .context("video stitch frame offset overflow")?;
        ensure!(
            u64::from(dst) + u64::from(self.kept) + u64::from(self.tail) <= u64::from(self.frames)
                && out.len() == self.output_words
                && raw.len() == self.raw_words
                && grid.len() == 2 * (self.grid[0] as usize + self.grid[1] as usize) - 2,
            "video stitch binding extent mismatch"
        );
        let (target, _hold) = out.device_ptr_mut(s);
        unsafe {
            s.launch_builder(kernel)
                .arg(raw)
                .arg(&target)
                .arg(grid)
                .arg(&self.grid[0])
                .arg(&self.grid[1])
                .arg(&self.planes)
                .arg(&self.tile[0])
                .arg(&self.tile[1])
                .arg(&self.canvas[0])
                .arg(&self.canvas[1])
                .arg(&self.clip)
                .arg(&self.pre)
                .arg(&self.kept)
                .arg(&self.tail)
                .arg(&dst)
                .arg(&self.frames)
                .launch(ops::grid(self.clip_words.div_ceil(256).min(65535), 256))?;
        }
        Ok(())
    }
}

/// A device latent video `[latent_channels, frames, height, width]` BF16.
pub(crate) struct LatentVideo<'a> {
    pub data: &'a CudaSlice<bf16>,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

pub(crate) struct TileWork {
    rope: CudaSlice<f32>,
    x: CudaSlice<f32>,
    norm: CudaSlice<bf16>,
    o: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attn: CudaSlice<bf16>,
    ff: CudaSlice<bf16>,
    gated: CudaSlice<bf16>,
    latent: CudaSlice<bf16>,
    latent_q: CudaSlice<bf16>,
    patch_rows: CudaSlice<bf16>,
    attention: Vec<(usize, Flash)>,
    frames: usize,
    height: usize,
    width: usize,
    patches: usize,
    tokens: usize,
    batch: usize,
    spec: VaeSpec,
}

impl TileWork {
    pub(crate) fn batch_bytes(
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        batch: usize,
        slots: usize,
    ) -> Result<usize> {
        Self::charged_bytes(spec, shape, batch, slots, 1, 0)
    }

    pub(super) fn charged_bytes(
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        batch: usize,
        slots: usize,
        page: usize,
        rgb_bytes: usize,
    ) -> Result<usize> {
        ensure!(page > 0, "invalid video allocation page");
        ensure!(batch > 0 && batch <= slots, "invalid video tile batch");
        let (f, h, w) = shape;
        ensure!(f > 0 && h > 0 && w > 0, "empty video tile");
        let p = (f as u128)
            .checked_mul(h as u128)
            .and_then(|n| n.checked_mul(w as u128))
            .context("video tile overflow")?;
        ensure!(
            p <= u32::MAX as u128,
            "video patch count exceeds layout capacity"
        );
        let t = p + spec.registers as u128 + 1;
        let rows = batch as u128 * t;
        let dim = rows * spec.dim as u128;
        let ffn = rows * spec.ffn as u128;
        let latent = 2 * batch as u128 * p * spec.latent_channels as u128;
        let charge = |n: u128| n.div_ceil(page as u128) * page as u128;
        let attention = [batch, slots % batch]
            .into_iter()
            .filter(|&n| n != 0)
            .map(|n| charge(4 * n as u128 * t * spec.heads as u128) + charge(4 * (n as u128 + 1)))
            .sum::<u128>();
        Ok(usize::try_from(
            charge(4 * t * spec.rope_dims as u128)
                + charge(4 * dim)
                + 6 * charge(2 * dim)
                + charge((4 * ffn).max(2 * rgb_bytes.div_ceil(2) as u128))
                + charge(2 * ffn)
                + 2 * charge(latent)
                + charge(2 * rows * spec.patch_width() as u128)
                + attention,
        )?)
    }

    pub(crate) fn bytes(spec: &VaeSpec, shape: (usize, usize, usize)) -> usize {
        Self::batch_bytes(spec, shape, 1, 1).expect("validated video tile extent")
    }

    pub(crate) fn new(
        s: &Arc<CudaStream>,
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        (batch, slots): (usize, usize),
    ) -> Result<Self> {
        Self::with_output(s, spec, shape, (batch, slots), (3, 0))
    }

    pub(super) fn with_output(
        s: &Arc<CudaStream>,
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        (batch, slots): (usize, usize),
        (axes, rgb_bytes): (usize, usize),
    ) -> Result<Self> {
        let bytes = Self::charged_bytes(spec, shape, batch, slots, 1, rgb_bytes)?;
        let (frames, height, width) = shape;
        let patches = frames * height * width;
        let tokens = patches + spec.registers + 1;
        let rows = batch * tokens;
        let n = rows * spec.dim;
        let latent = batch * patches * spec.latent_channels;
        let alloc = |elements| unsafe { s.alloc::<bf16>(elements) };
        let mut attention = Vec::with_capacity(2);
        for active in [batch, slots % batch].into_iter().filter(|&n| n > 0) {
            let rows = active * tokens;
            let score = Score::from_tokens(1.0 / (spec.head_dim as f32).sqrt(), None)?;
            let mut flash = Flash::new_with_score(
                s.clone(),
                rows,
                spec.heads,
                spec.heads,
                spec.head_dim,
                score,
                rows,
            )?;
            let offsets = (0..=active)
                .map(|tile| u32::try_from(tile * tokens))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            flash.bind_bf16_windows(&offsets, axes == 3)?;
            attention.push((active, flash));
        }
        let work = Self {
            rope: s.clone_htod(&rotary_table(spec, shape, axes, |x| x))?,
            x: unsafe { s.alloc::<f32>(n)? },
            norm: alloc(n)?,
            o: alloc(n)?,
            q: alloc(n)?,
            k: alloc(n)?,
            v: alloc(n)?,
            attn: alloc(n)?,
            ff: alloc((rows * 2 * spec.ffn).max(rgb_bytes.div_ceil(2)))?,
            gated: alloc(rows * spec.ffn)?,
            latent: alloc(latent)?,
            latent_q: alloc(latent)?,
            patch_rows: alloc(rows * spec.patch_width())?,
            attention,
            frames,
            height,
            width,
            patches,
            tokens,
            batch,
            spec: spec.clone(),
        };
        ensure!(
            work.allocated_bytes() == bytes,
            "video work differs from counted plan"
        );
        Ok(work)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn rgb_output(
        &mut self,
        bytes: usize,
    ) -> Result<cudarc::driver::CudaViewMut<'_, u8>> {
        // The final projection and all previous FFN reads precede RGB conversion on this stream.
        unsafe { self.ff.transmute_mut(bytes) }.context("decoder FFN storage is too small for RGB")
    }

    fn allocated_bytes(&self) -> usize {
        4 * (self.rope.len() + self.x.len())
            + 2 * [
                &self.norm,
                &self.o,
                &self.q,
                &self.k,
                &self.v,
                &self.attn,
                &self.ff,
                &self.gated,
                &self.latent,
                &self.latent_q,
                &self.patch_rows,
            ]
            .iter()
            .map(|v| v.len())
            .sum::<usize>()
            + self
                .attention
                .iter()
                .map(|(n, _)| 4 * (n * self.tokens * self.spec.heads + n + 1))
                .sum::<usize>()
    }

    fn pixels(&self) -> usize {
        self.spec.out_channels
            * self.frames
            * self.spec.temporal_ratio
            * self.height
            * self.spec.spatial_ratio
            * self.width
            * self.spec.spatial_ratio
    }
}

fn rotary_table<T: Clone>(
    spec: &VaeSpec,
    (frames, height, width): (usize, usize, usize),
    axes: usize,
    cast: impl Fn(f32) -> T,
) -> Vec<T> {
    let half = spec.rope_dims / 2;
    let freqs = half / axes;
    let step = (2 * axes) as f32 / spec.rope_dims as f32;
    let inv: Vec<f32> = (0..freqs)
        .map(|k| 1.0f32 / spec.rope_theta.powf(k as f32 * step))
        .collect();
    let coordinate = |i: usize, size: usize| 2.0f32 * ((i as f32 + 0.5) / size as f32) - 1.0;
    let turn = (2.0 * std::f64::consts::PI) as f32;
    let tokens = frames * height * width + spec.registers + 1;
    let mut table = vec![cast(0.0); tokens * spec.rope_dims];
    for (row, chunk) in table.chunks_mut(spec.rope_dims).enumerate() {
        if row >= frames * height * width {
            chunk[..half].fill(cast(1.0));
            continue;
        }
        let position = [row / (height * width), row / width % height, row % width];
        let sizes = [frames, height, width];
        for axis in 0..axes {
            let source = 3 - axes + axis;
            let x = coordinate(position[source], sizes[source]);
            for (k, inv) in inv.iter().enumerate() {
                let angle = turn * x * inv;
                chunk[axis * freqs + k] = cast(angle.cos());
                chunk[half + axis * freqs + k] = cast(angle.sin());
            }
        }
    }
    table
}

/// Select temporal index two from `[out, input, 3, k, k]` for a single frame.
fn single_frame_weight(weight: &[f32], out: usize, input: usize, k: usize) -> Vec<f32> {
    let taps = k * k;
    let mut sliced = Vec::with_capacity(out * input * taps);
    for outer in 0..out * input {
        let first = (outer * 3 + 2) * taps;
        sliced.extend_from_slice(&weight[first..first + taps]);
    }
    sliced
}

fn output_extent(size: usize, kernel: usize, stride: usize) -> usize {
    if stride == 1 {
        size
    } else if stride == 2 && size < 2 {
        0
    } else {
        (size + 1 - kernel) / stride + 1
    }
}

/// Nine dense `[out, input]` taps. Source index `(o * input + c) * 9 + j` becomes `(j * out + o) * input + c`.
fn pack_spatial_taps(sliced: &[f32], out: usize, input: usize, k: usize) -> Result<Vec<f32>> {
    let taps = k.checked_mul(k).context("tap count overflow")?;
    let plane = out.checked_mul(input).context("tap plane overflow")?;
    let count = plane.checked_mul(taps).context("tap weight overflow")?;
    ensure!(sliced.len() == count, "spatial tap slice length");
    let mut packed = vec![0f32; count];
    for o in 0..out {
        for c in 0..input {
            for j in 0..taps {
                packed[(j * out + o) * input + c] = sliced[(o * input + c) * taps + j];
            }
        }
    }
    Ok(packed)
}

/// Stride 1: `(out_rows + 2) * (width + 2) * channels`. Stride 2: `4 * (out_rows + 1) * (width / 2 + 1) * channels`.
fn tap_pad_elements(
    stride: usize,
    width: usize,
    channels: usize,
    out_rows: usize,
) -> Result<usize> {
    let (bands, across) = if stride == 1 {
        (out_rows.checked_add(2), width.checked_add(2))
    } else if stride == 2 {
        (
            out_rows.checked_add(1),
            width
                .checked_div(2)
                .and_then(|half| half.checked_add(1))
                .and_then(|half| half.checked_mul(4)),
        )
    } else {
        return Err(anyhow::anyhow!("tap stride {stride}"));
    };
    bands
        .and_then(|rows| across.and_then(|cols| rows.checked_mul(cols)))
        .and_then(|n| n.checked_mul(channels))
        .context("tap pad elements overflow")
}

fn tap_chunk_rows(
    workspace: usize,
    stride: usize,
    width: usize,
    channels: usize,
    out_rows: usize,
) -> Result<usize> {
    let one = tap_pad_elements(stride, width, channels, 1)?;
    let slack = if stride == 1 { 2 } else { 1 };
    let pitch = one / (1 + slack);
    ensure!(
        pitch > 0 && workspace / pitch > slack,
        "tap workspace holds no output row"
    );
    Ok((workspace / pitch - slack).min(out_rows))
}

/// Charges the F32 keyframe encoder's retained device bytes: one third of each `[out, input, 3, 3, 3]` weight (the
/// slice `Conv::load` keeps), every other tensor in full. The largest full `k = 3` weight coexists with them while it
/// loads and must fit on top. Returns the retained bytes.
fn charge_keyframe_encoder<'a>(
    budget: &mut super::H3Budget,
    shapes: impl Iterator<Item = &'a [usize]>,
) -> Result<usize> {
    let (mut retained, mut transient) = (0usize, 0usize);
    for shape in shapes {
        let full = shape
            .iter()
            .try_fold(4usize, |n, &d| n.checked_mul(d))
            .context("encoder tensor bytes overflow")?;
        let kept = if shape.len() == 5 && shape[2..] == [3, 3, 3] {
            transient = transient.max(full);
            full / 3
        } else {
            full
        };
        retained = retained
            .checked_add(kept)
            .context("encoder retained bytes overflow")?;
    }
    budget.charge_device("vae_encoder_weights", retained)?;
    budget.device_available_after("vae_encoder_weight_load", transient)?;
    Ok(retained)
}

/// A causal 3D convolution `[out, input, k, k, k]` with bias, published F32, applied to one frame.
struct Conv {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    out: usize,
    input: usize,
    kernel: usize,
}

/// Uploads one published F32 tensor of the F32 set by name and element count.
type LoadF32<'a> = dyn FnMut(&str, usize) -> Result<CudaSlice<f32>> + 'a;

impl Conv {
    fn load(
        s: &Arc<CudaStream>,
        load: &mut LoadF32<'_>,
        base: &str,
        (out, input, kernel): (usize, usize, usize),
    ) -> Result<Self> {
        ensure!(
            kernel == 1 || kernel == 3,
            "single-frame convolution kernel {kernel} unsupported"
        );
        let weight = load(&format!("{base}.weight"), out * input * kernel.pow(3))?;
        let weight = if kernel == 1 {
            weight
        } else {
            let sliced = single_frame_weight(&s.clone_dtoh(&weight)?, out, input, kernel);
            s.clone_htod(&pack_spatial_taps(&sliced, out, input, kernel)?)?
        };
        Ok(Self {
            weight,
            bias: load(&format!("{base}.bias"), out)?,
            out,
            input,
            kernel,
        })
    }

    /// Output extent of `size` input pixels: `size` at stride 1 (pad `k / 2` each side); at stride 2 the input carries
    /// one reflected row/column after it and no pad before, `(size + 1 - k) / 2 + 1`.
    fn extent(&self, size: usize, stride: usize) -> usize {
        output_extent(size, self.kernel, stride)
    }
}

struct GroupNorm {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

impl GroupNorm {
    fn load(load: &mut LoadF32<'_>, base: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            weight: load(&format!("{base}.weight"), channels)?,
            bias: load(&format!("{base}.bias"), channels)?,
        })
    }
}

struct Resnet {
    norm1: GroupNorm,
    conv1: Conv,
    norm2: GroupNorm,
    conv2: Conv,
    shortcut: Option<Conv>,
}

/// One encoder level: its resnets, then the stride-2 downsampling convolution when the level downsamples.
struct EncoderLevel {
    resnets: Vec<Resnet>,
    down: Option<Conv>,
}

struct EncoderKernels {
    pad: CudaFunction,
    group_norm: CudaFunction,
    bias_residual: CudaFunction,
    pixels: CudaFunction,
    stitch: CudaFunction,
    posterior: CudaFunction,
}

/// Image/video encoder and quant_conv weights, F32 and resident, for single frames.
pub(crate) struct KeyframeEncoder {
    spec: VaeSpec,
    image: bool,
    conv_in: Conv,
    levels: Vec<EncoderLevel>,
    norm_out: GroupNorm,
    conv_out: Conv,
    quant: Conv,
    /// `[pixel mean | pixel std]` and `[latents_mean | latents_std]`, F32.
    pixel_table: CudaSlice<f32>,
    latent_table: CudaSlice<f32>,
    kernels: EncoderKernels,
}

/// F32 mean/std at the posterior extent and normalized latents at the output extent, channel-major.
pub(crate) type KeyframeLatents = [CudaSlice<f32>; 3];

// Slice address -> device pointer while a tap graph is captured.
#[cfg(all(feature = "cuda", test))]
std::thread_local! {
    static TAP_PUBLISHED: std::cell::RefCell<std::collections::HashMap<usize, u64>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

#[cfg(all(feature = "cuda", test))]
struct TapPublished;

#[cfg(all(feature = "cuda", test))]
impl Drop for TapPublished {
    fn drop(&mut self) {
        TAP_PUBLISHED.with(|map| map.borrow_mut().clear());
    }
}

#[cfg(all(feature = "cuda", test))]
fn publish_tap_buffers(
    s: &Arc<CudaStream>,
    x: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    pad: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
) -> TapPublished {
    let published = TapPublished;
    for buffer in [x, weight, pad, y] {
        let key = std::ptr::from_ref(buffer) as usize;
        TAP_PUBLISHED.with(|map| map.borrow_mut().insert(key, pointer(buffer, s)));
    }
    published
}

#[cfg(all(feature = "cuda", test))]
fn tap_published<T>(b: &CudaSlice<T>) -> Result<Option<u64>> {
    let key = std::ptr::from_ref(b) as usize;
    TAP_PUBLISHED.with(|map| {
        let map = map.borrow();
        if map.is_empty() {
            Ok(None)
        } else {
            map.get(&key)
                .copied()
                .context("tap capture address was not published")
                .map(Some)
        }
    })
}

macro_rules! tap_address {
    ($b:expr, $s:expr) => {{
        #[cfg(all(feature = "cuda", test))]
        {
            if let Some(ptr) = tap_published($b)? {
                ptr
            } else {
                pointer($b, $s)
            }
        }
        #[cfg(not(all(feature = "cuda", test)))]
        {
            pointer($b, $s)
        }
    }};
}

fn tap_f32_view(
    b: &CudaSlice<f32>,
    s: &Arc<CudaStream>,
    offset: usize,
    shape: [u32; 2],
    stride: [u64; 2],
) -> Result<Tensor<f32, 2>> {
    #[cfg(all(feature = "cuda", test))]
    if let Some(base) = tap_published(b)? {
        ensure!(
            b.context() == s.context(),
            "tensor view belongs to a different CUDA context"
        );
        ensure!(offset < b.len(), "view offset outside allocation");
        let elements = shape
            .iter()
            .zip(&stride)
            .try_fold(1u64, |extent, (&n, &step)| {
                ensure!(n > 0, "zero view dimension");
                extent
                    .checked_add(
                        u64::from(n - 1)
                            .checked_mul(step)
                            .context("view stride overflow")?,
                    )
                    .context("view extent overflow")
            })?;
        ensure!(
            elements <= (b.len() - offset) as u64,
            "view exceeds allocation"
        );
        let bytes = elements.checked_mul(4).context("view byte overflow")?;
        let address = base
            .checked_add(
                u64::try_from(offset)?
                    .checked_mul(4)
                    .context("view offset overflow")?,
            )
            .context("view address overflow")?;
        return unsafe { Tensor::new(address, shape, stride, bytes) };
    }
    view(b, s, offset, shape, stride)
}

fn spatial_taps(
    (s, blas): (&Arc<CudaStream>, &Blas),
    pad_kernel: &CudaFunction,
    pad: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    (out, input): (usize, usize),
    (x, height, width, stride): (&CudaSlice<f32>, usize, usize, usize),
    y: &CudaSlice<f32>,
) -> Result<(usize, usize)> {
    ensure!(stride == 1 || stride == 2, "tap stride {stride}");
    ensure!(height >= 2 && width >= 2, "tap extent {height}x{width}");
    let out_h = output_extent(height, 3, stride);
    let out_w = output_extent(width, 3, stride);
    let plane = out.checked_mul(input).context("tap plane overflow")?;
    let taps = plane.checked_mul(9).context("tap weight overflow")?;
    let x_count = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(input))
        .context("tap activation overflow")?;
    let y_count = out_h
        .checked_mul(out_w)
        .and_then(|n| n.checked_mul(out))
        .context("tap output overflow")?;
    ensure!(
        weight.len() == taps && x_count <= x.len() && y_count <= y.len(),
        "tap buffers"
    );
    let x_bytes = u64::try_from(x.len())
        .ok()
        .and_then(|n| n.checked_mul(4))
        .context("tap activation bytes")?;
    let y_bytes = u64::try_from(y.len())
        .ok()
        .and_then(|n| n.checked_mul(4))
        .context("tap output bytes")?;
    ensure!(
        spans_disjoint(tap_address!(x, s), x_bytes, tap_address!(y, s), y_bytes)?,
        "tap activation overlaps output"
    );
    let mut row0 = 0usize;
    while row0 < out_h {
        let rows = tap_chunk_rows(pad.len(), stride, width, input, out_h - row0)?;
        let count = tap_pad_elements(stride, width, input, rows)?;
        ensure!(count <= pad.len(), "tap pad exceeds workspace");
        unsafe {
            s.launch_builder(pad_kernel)
                .arg(&tap_address!(x, s))
                .arg(&tap_address!(pad, s))
                .arg(&u32::try_from(input)?)
                .arg(&u32::try_from(height)?)
                .arg(&u32::try_from(width)?)
                .arg(&u32::try_from(stride)?)
                .arg(&u32::try_from(row0)?)
                .arg(&u32::try_from(rows)?)
                .launch(flat(count))?;
        }
        for ky in 0..3 {
            for kx in 0..3 {
                let j = ky * 3 + kx;
                if stride == 1 {
                    ensure!(kx + out_w <= width + 2, "tap row exceeds the reflect pad");
                } else {
                    ensure!(
                        kx / 2 + out_w <= width / 2 + 1,
                        "tap row exceeds the parity grid"
                    );
                }
                let (offset, batch_stride) = if stride == 1 {
                    let padded_w = width + 2;
                    ((ky * padded_w + kx) * input, padded_w * input)
                } else {
                    let grid_w = width / 2 + 1;
                    let grid_h = rows + 1;
                    let parity = (ky % 2) * 2 + (kx % 2);
                    (
                        ((parity * grid_h + ky / 2) * grid_w + kx / 2) * input,
                        grid_w * input,
                    )
                };
                let row_span = out_w.checked_mul(input).context("tap row span")?;
                let batch_span = (rows - 1)
                    .checked_mul(batch_stride)
                    .context("tap batch span")?;
                let covered = offset
                    .checked_add(batch_span)
                    .and_then(|n| n.checked_add(row_span))
                    .context("tap span overflow")?;
                ensure!(covered <= count, "tap gemm exceeds the pad");
                let x_ptr = tap_address!(pad, s)
                    .checked_add(u64::try_from(offset)? * 4)
                    .context("tap activation pointer")?;
                let y_ptr = tap_address!(y, s)
                    .checked_add(u64::try_from(row0)? * u64::try_from(out_w * out)? * 4)
                    .context("tap output pointer")?;
                unsafe {
                    blas.linear_f32_strided_batch(
                        tap_f32_view(
                            weight,
                            s,
                            j * plane,
                            [u32::try_from(out)?, u32::try_from(input)?],
                            [input as u64, 1],
                        )?,
                        (x_ptr, i64::try_from(batch_stride)?),
                        (y_ptr, i64::try_from(out_w * out)?),
                        (u32::try_from(rows)?, u32::try_from(out_w)?),
                        if j == 0 { 0.0 } else { 1.0 },
                    )?;
                }
            }
        }
        row0 += rows;
    }
    Ok((out_h, out_w))
}

impl KeyframeEncoder {
    pub(crate) fn new(
        d: &Device,
        spec: &VaeSpec,
        vae_dir: &Path,
        manifest: &TensorManifest,
        budget: &mut super::H3Budget,
    ) -> Result<Self> {
        Self::load(d, spec, vae_dir, manifest, false, budget)
    }

    fn load(
        d: &Device,
        spec: &VaeSpec,
        vae_dir: &Path,
        manifest: &TensorManifest,
        image: bool,
        budget: &mut super::H3Budget,
    ) -> Result<Self> {
        let s = &d.stream;
        let device_before = budget.device_remaining;
        let expected: std::collections::BTreeSet<_> = manifest
            .entries
            .keys()
            .filter(|name| name.starts_with("encoder.") || name.starts_with("quant_conv."))
            .cloned()
            .collect();
        let retained = charge_keyframe_encoder(
            budget,
            expected
                .iter()
                .map(|name| manifest.entries[name].shape.as_slice()),
        )?;
        ensure!(
            spec.in_channels == VAE_PIXEL_MEAN.len(),
            "{} input channels, pixel normalisation has {}",
            spec.in_channels,
            VAE_PIXEL_MEAN.len()
        );
        let vision = cubin::module(s.context(), "vision_ops")?;
        let kernels = EncoderKernels {
            pad: vision.load_function("encoder_tap_pad_f32")?,
            group_norm: vision.load_function("group_norm_silu_f32")?,
            bias_residual: vision.load_function("bias_residual_f32")?,
            pixels: vision.load_function(if image {
                "normalize_hwc_window_f32"
            } else {
                "normalize_u8_window_f32"
            })?,
            stitch: vision.load_function("tile_stitch_f32")?,
            posterior: vision.load_function(if image {
                "gaussian_posterior_crop_f32"
            } else {
                "gaussian_posterior_f32"
            })?,
        };
        let mut source = Source::new(vae_dir, manifest, d.info.arch.fp16_stored_half());
        let mut bytes = 0usize;
        let mut consumed = std::collections::BTreeSet::new();
        let load: &mut LoadF32<'_> = &mut |name: &str, elements: usize| {
            ensure!(
                consumed.insert(name.to_owned()),
                "duplicate encoder tensor {name}"
            );
            bytes += 4 * elements;
            source.tensor::<f32>(s, name, elements)
        };
        let first = spec.block_out_channels[0];
        let conv_in = Conv::load(s, load, "encoder.conv_in", (first, spec.in_channels, 3))?;
        let mut levels = Vec::with_capacity(spec.block_out_channels.len());
        let mut input = first;
        for (i, &out) in spec.block_out_channels.iter().enumerate() {
            let mut resnets = Vec::with_capacity(spec.layers_per_block);
            for j in 0..spec.layers_per_block {
                let base = format!("encoder.down_blocks.{i}.resnets.{j}");
                let channels = if j == 0 { input } else { out };
                resnets.push(Resnet {
                    norm1: GroupNorm::load(load, &format!("{base}.norm1"), channels)?,
                    conv1: Conv::load(s, load, &format!("{base}.conv1"), (out, channels, 3))?,
                    norm2: GroupNorm::load(load, &format!("{base}.norm2"), out)?,
                    conv2: Conv::load(s, load, &format!("{base}.conv2"), (out, out, 3))?,
                    shortcut: if channels == out {
                        None
                    } else {
                        Some(Conv::load(
                            s,
                            load,
                            &format!("{base}.conv_shortcut"),
                            (out, channels, 1),
                        )?)
                    },
                });
            }
            let down = if spec.spatial_factors[i] * spec.temporal_factors[i] > 1 {
                let base = format!("encoder.down_blocks.{i}.downsamplers.0.conv");
                Some(Conv::load(s, load, &base, (out, out, 3))?)
            } else {
                None
            };
            levels.push(EncoderLevel { resnets, down });
            input = out;
        }
        let latent2 = 2 * spec.latent_channels;
        let norm_out = GroupNorm::load(load, "encoder.norm_out", input)?;
        let conv_out = Conv::load(s, load, "encoder.conv_out", (latent2, input, 3))?;
        let quant = Conv::load(s, load, "quant_conv", (latent2, latent2, 1))?;
        ensure!(
            consumed == expected,
            "encoder partial loader tensor set differs"
        );
        let table =
            |a: &[f64], b: &[f64]| -> Vec<f32> { a.iter().chain(b).map(|&v| v as f32).collect() };
        let pixel_table = s.clone_htod(&table(&VAE_PIXEL_MEAN, &VAE_PIXEL_STD))?;
        let latent_table = s.clone_htod(
            &spec
                .latents_mean
                .iter()
                .chain(&spec.latents_std)
                .copied()
                .collect::<Vec<f32>>(),
        )?;
        s.synchronize()?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_vae_encoder_placement": {"mode": "resident", "loaded_bytes": bytes, "retained_bytes": retained,
                    "tensors":consumed.len(),"image":image,
                    "device_remaining_before_bytes": device_before, "device_remaining_after_bytes": budget.device_remaining, "total_bytes": budget.device_total}})
            );
        }
        Ok(Self {
            spec: spec.clone(),
            image,
            conv_in,
            levels,
            norm_out,
            conv_out,
            quant,
            pixel_table,
            latent_table,
            kernels,
        })
    }

    /// Every convolution with its stride, in execution order, with the input extent it sees for a `height x width`
    /// tile.
    fn convolutions(&self, (height, width): (usize, usize)) -> Vec<(&Conv, usize, usize, usize)> {
        let (mut h, mut w) = (height, width);
        let mut out = vec![(&self.conv_in, 1, h, w)];
        for level in &self.levels {
            for r in &level.resnets {
                out.push((&r.conv1, 1, h, w));
                out.push((&r.conv2, 1, h, w));
            }
            if let Some(down) = &level.down {
                out.push((down, 2, h, w));
                (h, w) = (down.extent(h, 2), down.extent(w, 2));
            }
        }
        out.push((&self.conv_out, 1, h, w));
        out
    }

    fn group_norm(
        &self,
        s: &Arc<CudaStream>,
        norm: &GroupNorm,
        x: &CudaSlice<f32>,
        y: &CudaSlice<f32>,
        (pixels, channels): (usize, usize),
    ) -> Result<()> {
        let groups = u32::try_from(self.spec.groups)?;
        unsafe {
            s.launch_builder(&self.kernels.group_norm)
                .arg(&pointer(x, s))
                .arg(&pointer(&norm.weight, s))
                .arg(&pointer(&norm.bias, s))
                .arg(&pointer(y, s))
                .arg(&(pixels as u64))
                .arg(&u32::try_from(channels)?)
                .arg(&groups)
                .arg(&self.spec.encoder_eps)
                .arg(&0u32)
                .arg(&0u32)
                .launch(LaunchConfig {
                    grid_dim: (groups, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn bias_residual(
        &self,
        s: &Arc<CudaStream>,
        (y, offset, count): (&CudaSlice<f32>, usize, usize),
        bias: &CudaSlice<f32>,
        residual: Option<&CudaSlice<f32>>,
        (channels, inner): (usize, usize),
    ) -> Result<()> {
        let target = pointer(y, s) + (offset * std::mem::size_of::<f32>()) as u64;
        let residual = residual.map_or(0, |r| pointer(r, s));
        unsafe {
            s.launch_builder(&self.kernels.bias_residual)
                .arg(&target)
                .arg(&pointer(bias, s))
                .arg(&residual)
                .arg(&(count as u64))
                .arg(&u32::try_from(channels)?)
                .arg(&(inner as u64))
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `y [out_h * out_w, out] = conv(x [h * w, input]) + bias (+ residual)`. Kernel 3 is nine strided F32
    /// GEMMs on a reflect pad (stride 1) or four parity grids (stride 2). Returns the output extent.
    fn conv(
        &self,
        (s, blas, pad): (&Arc<CudaStream>, &Blas, &CudaSlice<f32>),
        c: &Conv,
        (x, height, width, stride): (&CudaSlice<f32>, usize, usize, usize),
        y: &CudaSlice<f32>,
        residual: Option<&CudaSlice<f32>>,
    ) -> Result<(usize, usize)> {
        let (out_h, out_w) = (c.extent(height, stride), c.extent(width, stride));
        let pixels = out_h * out_w;
        ensure!(
            pixels * c.out <= y.len() && height * width * c.input <= x.len(),
            "convolution {height}x{width}x{} -> {out_h}x{out_w}x{} exceeds its buffers",
            c.input,
            c.out
        );
        if c.kernel == 1 {
            ensure!(stride == 1, "strided 1x1x1 convolution");
            blas.linear_f32(
                view(
                    &c.weight,
                    s,
                    0,
                    [u32::try_from(c.out)?, u32::try_from(c.input)?],
                    [c.input as u64, 1],
                )?,
                view(
                    x,
                    s,
                    0,
                    [u32::try_from(pixels)?, u32::try_from(c.input)?],
                    [c.input as u64, 1],
                )?,
                &mut TensorMut(view(
                    y,
                    s,
                    0,
                    [u32::try_from(pixels)?, u32::try_from(c.out)?],
                    [c.out as u64, 1],
                )?),
            )?;
        } else {
            spatial_taps(
                (s, blas),
                &self.kernels.pad,
                pad,
                &c.weight,
                (c.out, c.input),
                (x, height, width, stride),
                y,
            )?;
        }
        self.bias_residual(s, (y, 0, pixels * c.out), &c.bias, residual, (c.out, 1))?;
        Ok((out_h, out_w))
    }

    /// Encodes the tile at pixel `origin` of `frame` (`[in_channels, height, width]` u8) into moments slot `slot` of
    /// `moments` (`[slots, 2 * latent_channels, tile_h / r, tile_w / r]`, channel-major).
    fn tile<T: DeviceRepr>(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut EncodeWork,
        (frame, height, width): (&CudaSlice<T>, usize, usize),
        origin: (usize, usize),
        (moments, slot): (&CudaSlice<f32>, usize),
    ) -> Result<()> {
        let channels = self.spec.in_channels;
        let (mut h, mut wd) = (w.height, w.width);
        unsafe {
            s.launch_builder(&self.kernels.pixels)
                .arg(&pointer(frame, s))
                .arg(&pointer(&self.pixel_table, s))
                .arg(&pointer(&w.x, s))
                .arg(&u32::try_from(channels)?)
                .arg(&u32::try_from(height)?)
                .arg(&u32::try_from(width)?)
                .arg(&u32::try_from(origin.0)?)
                .arg(&u32::try_from(origin.1)?)
                .arg(&u32::try_from(h)?)
                .arg(&u32::try_from(wd)?)
                .launch(flat(h * wd * channels))?;
        }
        let ctx = (s, blas, &w.pad);
        self.conv(ctx, &self.conv_in, (&w.x, h, wd, 1), &w.y, None)?;
        std::mem::swap(&mut w.x, &mut w.y);
        for level in &self.levels {
            for r in &level.resnets {
                let px = h * wd;
                self.group_norm(s, &r.norm1, &w.x, &w.normed, (px, r.conv1.input))?;
                let ctx = (s, blas, &w.pad);
                self.conv(ctx, &r.conv1, (&w.normed, h, wd, 1), &w.hidden, None)?;
                self.group_norm(s, &r.norm2, &w.hidden, &w.normed, (px, r.conv1.out))?;
                let residual = match &r.shortcut {
                    Some(shortcut) => {
                        self.conv(ctx, shortcut, (&w.x, h, wd, 1), &w.shortcut, None)?;
                        &w.shortcut
                    }
                    None => &w.x,
                };
                self.conv(ctx, &r.conv2, (&w.normed, h, wd, 1), &w.y, Some(residual))?;
                std::mem::swap(&mut w.x, &mut w.y);
            }
            if let Some(down) = &level.down {
                let ctx = (s, blas, &w.pad);
                (h, wd) = self.conv(ctx, down, (&w.x, h, wd, 2), &w.y, None)?;
                std::mem::swap(&mut w.x, &mut w.y);
            }
        }
        let px = h * wd;
        self.group_norm(
            s,
            &self.norm_out,
            &w.x,
            &w.normed,
            (px, self.conv_out.input),
        )?;
        let ctx = (s, blas, &w.pad);
        self.conv(ctx, &self.conv_out, (&w.normed, h, wd, 1), &w.y, None)?;
        let q = &self.quant;
        let size = q.out * px;
        ensure!(
            (slot + 1) * size <= moments.len(),
            "moments slot {slot} out of range"
        );
        blas.linear_f32(
            view(
                &w.y,
                s,
                0,
                [u32::try_from(px)?, u32::try_from(q.input)?],
                [q.input as u64, 1],
            )?,
            view(
                &q.weight,
                s,
                0,
                [u32::try_from(q.out)?, u32::try_from(q.input)?],
                [q.input as u64, 1],
            )?,
            &mut TensorMut(view(
                moments,
                s,
                slot * size,
                [u32::try_from(q.out)?, u32::try_from(px)?],
                [px as u64, 1],
            )?),
        )?;
        self.bias_residual(s, (moments, slot * size, size), &q.bias, None, (q.out, px))
    }

    /// Encodes one u8 frame `[in_channels, height, width]` through `tiles`: posterior moments of every tile, stitched
    /// in latent space, then mean, std and normalised latents of the sample `mean + std * eps` rounded to F16, with
    /// `eps` `[latent_channels, height / r, width / r]` F32.
    pub(crate) fn encode(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut EncodeWork,
        tiles: &VaeTiles,
        (frame, height, width): (&CudaSlice<u8>, usize, usize),
        eps: &CudaSlice<f32>,
    ) -> Result<KeyframeLatents> {
        self.encode_frame(
            (s, blas),
            w,
            tiles,
            (frame, height, width),
            eps,
            [height, width],
        )
    }

    fn encode_frame<T: DeviceRepr>(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut EncodeWork,
        tiles: &VaeTiles,
        (frame, source_h, source_w): (&CudaSlice<T>, usize, usize),
        eps: &CudaSlice<f32>,
        [height, width]: [usize; 2],
    ) -> Result<KeyframeLatents> {
        let spec = &self.spec;
        let r = spec.spatial_ratio;
        ensure!(
            w.height == tiles.height
                && w.width == tiles.width
                && height.is_multiple_of(r)
                && width.is_multiple_of(r)
                && height <= source_h
                && width <= source_w
                && frame.len() == spec.in_channels * source_h * source_w,
            "encode work {}x{} / frame {height}x{width} do not match the tile grid {}x{}",
            w.height,
            w.width,
            tiles.height,
            tiles.width
        );
        let (lh, lw) = (height / r, width / r);
        let plane = lh * lw;
        let latent = spec.latent_channels;
        ensure!(
            eps.len() == latent * plane,
            "posterior noise holds {} values, not {}",
            eps.len(),
            latent * plane
        );
        let (rows, cols) = (&tiles.rows, &tiles.cols);
        let grid: Vec<u32> = rows
            .0
            .iter()
            .chain(&rows.1)
            .chain(&cols.0)
            .chain(&cols.1)
            .map(|&v| u32::try_from(v / r))
            .collect::<Result<_, _>>()?;
        let grid = s.clone_htod(&grid)?;
        let (th, tw) = (tiles.height / r, tiles.width / r);
        let moments = s.alloc_zeros::<f32>(tiles.count() * 2 * latent * th * tw)?;
        for (ti, &row) in rows.0.iter().enumerate() {
            for (tj, &col) in cols.0.iter().enumerate() {
                self.tile(
                    (s, blas),
                    w,
                    (frame, source_h, source_w),
                    (row, col),
                    (&moments, ti * cols.0.len() + tj),
                )?;
            }
        }
        let canvas = s.alloc_zeros::<f32>(2 * latent * plane)?;
        unsafe {
            s.launch_builder(&self.kernels.stitch)
                .arg(&pointer(&moments, s))
                .arg(&pointer(&canvas, s))
                .arg(&pointer(&grid, s))
                .arg(&(rows.0.len() as u32))
                .arg(&(cols.0.len() as u32))
                .arg(&u32::try_from(2 * latent)?)
                .arg(&u32::try_from(th)?)
                .arg(&u32::try_from(tw)?)
                .arg(&u32::try_from(lh)?)
                .arg(&u32::try_from(lw)?)
                .launch(flat(2 * latent * plane))?;
        }
        let out = [
            s.alloc_zeros::<f32>(latent * plane)?,
            s.alloc_zeros::<f32>(latent * plane)?,
            s.alloc_zeros::<f32>(
                latent
                    * if self.image {
                        (lh / 2 * 2) * (lw / 2 * 2)
                    } else {
                        plane
                    },
            )?,
        ];
        unsafe {
            let pointers = [
                pointer(&canvas, s),
                pointer(eps, s),
                pointer(&self.latent_table, s),
                pointer(&out[0], s),
                pointer(&out[1], s),
                pointer(&out[2], s),
            ];
            let channels = u32::try_from(latent)?;
            let dimensions = [
                u32::try_from(lh)?,
                u32::try_from(lw)?,
                u32::try_from(lh / 2 * 2)?,
                u32::try_from(lw / 2 * 2)?,
            ];
            let plane = plane as u64;
            let mut launch = s.launch_builder(&self.kernels.posterior);
            for p in &pointers {
                launch.arg(p);
            }
            launch.arg(&channels);
            if self.image {
                for d in &dimensions {
                    launch.arg(d);
                }
            } else {
                launch.arg(&plane);
            }
            launch.launch(flat(latent * plane as usize))?;
        }
        Ok(out)
    }
}

/// Activations of one encoder tile forward over `height x width` pixels, pixel-major `[pixels, channels]` F32, and
/// the 3×3 reflect pad: one output row at minimum, the largest pad of a released `VAE_TILE` at maximum.
pub(crate) struct EncodeWork {
    height: usize,
    width: usize,
    x: CudaSlice<f32>,
    y: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    hidden: CudaSlice<f32>,
    shortcut: CudaSlice<f32>,
    pad: CudaSlice<f32>,
}

impl EncodeWork {
    pub(crate) fn device_bytes(&self) -> usize {
        4 * (self.x.len()
            + self.y.len()
            + self.normed.len()
            + self.hidden.len()
            + self.shortcut.len()
            + self.pad.len())
    }

    pub(crate) fn new(
        s: &Arc<CudaStream>,
        encoder: &KeyframeEncoder,
        (height, width): (usize, usize),
    ) -> Result<Self> {
        Self::with_budget(s, encoder, (height, width), usize::MAX)
    }

    fn with_budget(
        s: &Arc<CudaStream>,
        encoder: &KeyframeEncoder,
        tile: (usize, usize),
        budget: usize,
    ) -> Result<Self> {
        Self::allocate(s, tile, Self::sizing(encoder, tile)?, budget)
    }

    fn sizing(
        encoder: &KeyframeEncoder,
        (height, width): (usize, usize),
    ) -> Result<(usize, [usize; 2])> {
        let activations = encoder
            .convolutions((height, width))
            .iter()
            .map(|(c, stride, h, w)| {
                (h * w * c.input).max(c.extent(*h, *stride) * c.extent(*w, *stride) * c.out)
            })
            .max()
            .context("encoder without convolutions")?;
        let spatial_pad = |tile: (usize, usize), one_row: bool| -> Result<usize> {
            let mut best = 0usize;
            let mut saw = false;
            for (c, stride, h, w) in encoder.convolutions(tile) {
                if c.kernel == 1 {
                    continue;
                }
                saw = true;
                let rows = if one_row { 1 } else { c.extent(h, stride) };
                best = best.max(tap_pad_elements(stride, w, c.input, rows)?);
            }
            ensure!(saw, "encoder without spatial convolutions");
            Ok(best)
        };
        let minimum = spatial_pad((height, width), true)?;
        let maximum = spatial_pad((height, width), false)?
            .min(spatial_pad((VAE_TILE, VAE_TILE), false)?)
            .max(minimum);
        Ok((activations, [minimum, maximum]))
    }

    fn allocate(
        s: &Arc<CudaStream>,
        (height, width): (usize, usize),
        (activations, [minimum, maximum]): (usize, [usize; 2]),
        budget: usize,
    ) -> Result<Self> {
        let fixed = 5 * activations * 4;
        let available = budget
            .checked_sub(fixed)
            .context("encoder budget holds no activation set")?;
        let workspace = maximum.min(available / 4);
        ensure!(
            workspace >= minimum,
            "encoder tap pad budget needs at least {} bytes",
            4 * minimum
        );
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"vae_encoder_work":{
                "activation_bytes":fixed,"pad_bytes":4 * workspace,"minimum_pad_bytes":4 * minimum,
                "budget":budget,"tile":[height,width]}})
            );
        }
        let buffer = || s.alloc_zeros::<f32>(activations);
        Ok(Self {
            height,
            width,
            x: buffer()?,
            y: buffer()?,
            normed: buffer()?,
            hidden: buffer()?,
            shortcut: buffer()?,
            pad: s.alloc_zeros::<f32>(workspace)?,
        })
    }
}

#[cfg(all(feature = "cuda", test))]
fn vae_f16_unfused(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    rows: usize,
    n: usize,
    k: usize,
    parts: (&[bf16], &[bf16], &[bf16]),
) -> Result<Vec<bf16>> {
    let (gu, weight, bias) = parts;
    let gate = k.checked_mul(2).context("vae f16 gate")?;
    ensure!(
        rows > 0 && gu.len() == rows * gate && weight.len() == n * k && bias.len() == n,
        "vae f16 unfused shape"
    );
    let s = Arc::clone(blas.stream());
    let gu_d = s.clone_htod(gu)?;
    let weight_d = s.clone_htod(weight)?;
    let bias_d = s.clone_htod(bias)?;
    let gated = s.alloc_zeros::<bf16>(rows * k)?;
    let y = s.alloc_zeros::<bf16>(rows * n)?;
    let bias_view = view(&bias_d, &s, 0, [u32::try_from(n)?], [1])?;
    let weight_view = vae_down_matrix(&s, &weight_d, n, k)?;
    blas.prepare_biased(
        u32::try_from(rows)?,
        u32::try_from(n)?,
        u32::try_from(k)?,
        bias_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let gu_ptr = pointer(&gu_d, &s);
    let gated_ptr = pointer(&gated, &s);
    let rows_i = i32::try_from(rows)?;
    let k_i = i32::try_from(k)?;
    unsafe {
        s.launch_builder(swiglu)
            .arg(&gu_ptr)
            .arg(&gated_ptr)
            .arg(&rows_i)
            .arg(&k_i)
            .arg(&3i32)
            .launch(ops::silu_mul_grid(rows, k, gu_ptr, gated_ptr)?)?;
    }
    let gated_view = vae_down_matrix(&s, &gated, rows, k)?;
    let mut y_view = TensorMut(vae_down_matrix(&s, &y, rows, n)?);
    blas.linear_biased(
        weight_view,
        bias_view,
        gated_view,
        &mut y_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    Ok(s.clone_dtoh(&y)?)
}

#[cfg(test)]
#[path = "engine_minimax_h3_vae_image_tests.rs"]
pub(crate) mod image_tests;

#[cfg(all(test, feature = "cuda"))]
struct VaeDownFixture {
    storage: Vec<CudaSlice<bf16>>,
    weights: VaeDownWeights,
}

#[cfg(test)]
#[path = "engine_minimax_h3_vae_vae_down_kind.rs"]
mod vae_down_kind;
