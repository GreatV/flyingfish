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
    ff_down: Option<CudaFunction>,
    ff_down_kind: VaeDownLaunch,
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
mod hoist_tests {
    use super::*;

    #[test]
    fn hoisted_pinned_window_rejects_nonfinite_f32_naming_the_tensor() -> Result<()> {
        let entry = crate::checkpoint::TensorEntry {
            dtype: safetensors::Dtype::F32,
            shape: vec![8],
            shard: "s".to_owned(),
            bytes: 32,
            load: true,
            data_start: 0,
            data_offsets: [0, 0],
            scope: crate::checkpoint::TensorScope::Text,
            layer: None,
            role: String::new(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        };
        let mut hoisted = vec![0u8; 32];
        hoisted[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let mut pinned = vec![0u8; 32];
        let error = hoisted_pinned_window(
            &crate::backend::setup::DeviceArchitecture::Cuda(89),
            "decoder.transformer_blocks.0.norm2.weight",
            &entry,
            &hoisted,
            &mut pinned,
        )
        .expect_err("nonfinite hoisted pinned F32 accepted");
        let text = format!("{error:#}");
        ensure!(
            text.contains("decoder.transformer_blocks.0.norm2.weight")
                && text.contains("nonfinite"),
            "error lacks the tensor name: {text}"
        );
        let finite = vec![0u8; 32];
        hoisted_pinned_window(
            &crate::backend::setup::DeviceArchitecture::Cuda(89),
            "decoder.transformer_blocks.0.norm2.weight",
            &entry,
            &finite,
            &mut pinned,
        )?;
        ensure!(pinned == finite, "hoisted pinned copy mismatch");
        Ok(())
    }

    #[test]
    fn hoist_admission_skips_where_the_arena_starves_the_pinned_tier() -> Result<()> {
        let total = 4_847_660_208usize;
        // Arena alone fits in remaining spendable host RAM, but arena + pinned tier does not.
        let constrained = total + 1;
        ensure!(
            constrained >= total && !hoist_fits(constrained, total)?,
            "constrained budget admitted the hoist"
        );
        ensure!(
            hoist_fits(total.saturating_mul(2), total)?,
            "healthy budget skipped the hoist"
        );
        Ok(())
    }
}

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
    let host = if sizes.iter().sum::<usize>() > device_budget {
        budget.host_remaining
    } else {
        0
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

#[cfg(feature = "cuda")]
const VAE_SWIGLU_DOWN_SMEM: u32 = 98_304;
#[cfg(all(feature = "cuda", test))]
const VAE_SWIGLU_DOWN_STAGES: u32 = 6;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VaeDownLaunch {
    Sm80Video,
    Sm80Image,
    Sm75Video,
    Sm75Image,
    Off,
}

fn vae_down_launch_kind(
    arch: &crate::backend::setup::DeviceArchitecture,
    dim: usize,
    ffn: usize,
) -> VaeDownLaunch {
    use crate::backend::setup::DeviceArchitecture;
    let video = dim == 2048 && ffn == 8192;
    let image = dim == 1024 && ffn == 4096;
    match arch {
        DeviceArchitecture::Cuda(75) if video => VaeDownLaunch::Sm75Video,
        DeviceArchitecture::Cuda(75) if image => VaeDownLaunch::Sm75Image,
        DeviceArchitecture::Cuda(sm) if *sm >= 80 && video => VaeDownLaunch::Sm80Video,
        DeviceArchitecture::Cuda(sm) if *sm >= 80 && image => VaeDownLaunch::Sm80Image,
        DeviceArchitecture::Cuda(_) | DeviceArchitecture::Hip(_) | DeviceArchitecture::Tpu(_) => {
            VaeDownLaunch::Off
        }
    }
}

#[cfg(any(test, feature = "cuda"))]
fn vae_down_symbol(kind: VaeDownLaunch) -> Option<&'static str> {
    match kind {
        VaeDownLaunch::Sm80Video => Some("vae_swiglu_down"),
        VaeDownLaunch::Sm80Image => Some("vae_swiglu_down_image"),
        VaeDownLaunch::Sm75Video => Some("vae_swiglu_down_f16"),
        VaeDownLaunch::Sm75Image => Some("vae_swiglu_down_image_f16"),
        VaeDownLaunch::Off => None,
    }
}

#[cfg(any(test, feature = "cuda"))]
fn vae_down_dynamic_smem(kind: VaeDownLaunch) -> u32 {
    match kind {
        VaeDownLaunch::Sm80Video | VaeDownLaunch::Sm80Image => 98_304,
        VaeDownLaunch::Sm75Video | VaeDownLaunch::Sm75Image => 32_768,
        VaeDownLaunch::Off => 0,
    }
}

#[cfg(any(test, feature = "cuda"))]
fn vae_down_block_threads(kind: VaeDownLaunch) -> u32 {
    match kind {
        VaeDownLaunch::Sm80Video
        | VaeDownLaunch::Sm80Image
        | VaeDownLaunch::Sm75Video
        | VaeDownLaunch::Sm75Image
        | VaeDownLaunch::Off => 256,
    }
}

#[cfg(any(test, feature = "cuda"))]
fn vae_down_grid(kind: VaeDownLaunch, rows: usize) -> Result<(u32, u32, u32)> {
    Ok(match kind {
        VaeDownLaunch::Sm80Video | VaeDownLaunch::Sm75Video => {
            (u32::try_from(rows)?.div_ceil(64), 16, 1)
        }
        VaeDownLaunch::Sm80Image | VaeDownLaunch::Sm75Image => {
            (u32::try_from(rows)?.div_ceil(64), 8, 1)
        }
        VaeDownLaunch::Off => (0, 0, 0),
    })
}

// Full tile rows, then one 64-row tile. Video tokens per 256 px tile are 1797. Image tokens are 261.
#[cfg(test)]
fn vae_down_shape_rows(dim: usize, ffn: usize) -> (usize, usize) {
    if dim == 2048 && ffn == 8192 {
        (1797, 64)
    } else if dim == 1024 && ffn == 4096 {
        (261, 64)
    } else {
        (0, 0)
    }
}

#[cfg(all(feature = "cuda", test))]
struct VaeDownWeights {
    ff_in_w: Tensor<bf16, 2>,
    ff_in_b: Tensor<bf16, 1>,
    ff_out_w: Tensor<bf16, 2>,
    ff_out_b: Tensor<bf16, 1>,
}

#[cfg(feature = "cuda")]
struct VaeDownCall {
    weight: Tensor<bf16, 2>,
    bias: Tensor<bf16, 1>,
    rows: usize,
    dim: usize,
    ffn: usize,
}

#[cfg(feature = "cuda")]
struct VaeDownSiblingArgs {
    gu: u64,
    weight: u64,
    bias: u64,
    y: u64,
    rows: usize,
    dim: usize,
    ffn: usize,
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

fn load_vae_swiglu_down(
    act: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    arch: &crate::backend::setup::DeviceArchitecture,
    dim: usize,
    ffn: usize,
) -> Result<Option<CudaFunction>> {
    let kind = vae_down_launch_kind(arch, dim, ffn);
    #[cfg(feature = "cuda")]
    {
        let Some(name) = vae_down_symbol(kind) else {
            return Ok(None);
        };
        use cudarc::driver::sys::CUfunction_attribute as FA;
        let function = act.load_function(name).context(name)?;
        let smem = vae_down_dynamic_smem(kind);
        let optin = crate::backend::cuda::optin_shared_bytes(stream.context())?;
        ensure!(
            optin >= usize::try_from(smem)?,
            "vae swiglu down opt-in shared memory {optin} < {smem}"
        );
        crate::backend::cuda::set_max_dynamic_shared_bytes(&function, smem)?;
        let local = function.get_attribute(FA::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        let active = function.occupancy_max_active_blocks_per_multiprocessor(
            256,
            usize::try_from(smem)?,
            None,
        )?;
        ensure!(local == 0, "vae swiglu down local memory {local} bytes");
        ensure!(active >= 1, "vae swiglu down achieved occupancy {active}");
        Ok(Some(function))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (act, stream, kind);
        Ok(None)
    }
}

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
fn vae_swiglu_down_occupancy(s: &Arc<CudaStream>, function: &CudaFunction) -> Result<()> {
    use cudarc::driver::sys::{CUdevice_attribute as DA, CUfunction_attribute as FA};
    let ctx = s.context();
    let major = u32::try_from(ctx.attribute(DA::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?)?;
    let minor = u32::try_from(ctx.attribute(DA::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?)?;
    let optin = crate::backend::cuda::optin_shared_bytes(ctx)?;
    ensure!(
        optin >= usize::try_from(VAE_SWIGLU_DOWN_SMEM)?,
        "vae_swiglu_down opt-in shared memory {optin} < {VAE_SWIGLU_DOWN_SMEM}"
    );
    let local = function.get_attribute(FA::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
    let regs = function.get_attribute(FA::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
    let smem = function.get_attribute(FA::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
    let active = function.occupancy_max_active_blocks_per_multiprocessor(
        256,
        usize::try_from(VAE_SWIGLU_DOWN_SMEM)?,
        None,
    )?;
    println!(
        "H3_VAE_SWIGLU_DOWN_OCCUPANCY sm={} threads=256 achieved_occupancy={active} regs={regs} smem={smem} dynamic={VAE_SWIGLU_DOWN_SMEM} local={local} stages={VAE_SWIGLU_DOWN_STAGES}",
        major * 10 + minor
    );
    ensure!(local == 0, "vae_swiglu_down local memory {local} bytes");
    ensure!(active >= 1, "vae_swiglu_down achieved occupancy {active}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn vae_swiglu_down_launch(
    s: &Arc<CudaStream>,
    function: &CudaFunction,
    gu: u64,
    weight: u64,
    bias: u64,
    y: u64,
    rows: usize,
) -> Result<()> {
    ensure!(
        rows > 0
            && rows <= i32::MAX as usize
            && gu != 0
            && weight != 0
            && bias != 0
            && y != 0
            && ((gu | weight | bias | y) & 15) == 0,
        "vae_swiglu_down launch"
    );
    let rows_i = i32::try_from(rows)?;
    let grid_x = u32::try_from(rows.div_ceil(64))?;
    unsafe {
        s.launch_builder(function)
            .arg(&gu)
            .arg(&weight)
            .arg(&bias)
            .arg(&y)
            .arg(&rows_i)
            .launch(LaunchConfig {
                grid_dim: (grid_x, 16, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: VAE_SWIGLU_DOWN_SMEM,
            })?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn vae_f16_launch(
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    kind: VaeDownLaunch,
    function: &CudaFunction,
    args: &VaeDownSiblingArgs,
) -> Result<()> {
    let (dim, ffn) = match kind {
        VaeDownLaunch::Sm75Video => (2048usize, 8192usize),
        VaeDownLaunch::Sm75Image => (1024usize, 4096usize),
        VaeDownLaunch::Sm80Video | VaeDownLaunch::Sm80Image | VaeDownLaunch::Off => {
            anyhow::bail!("vae_swiglu_down_f16 launch")
        }
    };
    ensure!(
        args.dim == dim
            && args.ffn == ffn
            && args.rows > 0
            && args.rows <= i32::MAX as usize
            && args.gu != 0
            && args.weight != 0
            && args.bias != 0
            && args.y != 0
            && ((args.gu | args.weight | args.bias | args.y) & 15) == 0,
        "vae_swiglu_down_f16 launch"
    );
    let rows_i = i32::try_from(args.rows)?;
    let (grid_x, grid_y, grid_z) = vae_down_grid(kind, args.rows)?;
    let smem = vae_down_dynamic_smem(kind);
    let threads = vae_down_block_threads(kind);
    fp16_store(true, s, module, "vae_swiglu_down", || {
        unsafe {
            s.launch_builder(function)
                .arg(&args.gu)
                .arg(&args.weight)
                .arg(&args.bias)
                .arg(&args.y)
                .arg(&rows_i)
                .launch(LaunchConfig {
                    grid_dim: (grid_x, grid_y, grid_z),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: smem,
                })?;
        }
        Ok(())
    })
}

#[cfg(feature = "cuda")]
fn launch_installed_ff_down(
    s: &Arc<CudaStream>,
    act: &Arc<CudaModule>,
    kind: VaeDownLaunch,
    fused: &CudaFunction,
    w: &TileWork,
    call: VaeDownCall,
) -> Result<()> {
    let (expect_dim, expect_ffn) = match kind {
        VaeDownLaunch::Sm80Video | VaeDownLaunch::Sm75Video => (2048usize, 8192usize),
        VaeDownLaunch::Sm80Image | VaeDownLaunch::Sm75Image => (1024usize, 4096usize),
        VaeDownLaunch::Off => anyhow::bail!("vae swiglu down launch kind"),
    };
    let dim_u = u32::try_from(expect_dim)?;
    let ffn_u = u32::try_from(expect_ffn)?;
    ensure!(
        call.dim == expect_dim
            && call.ffn == expect_ffn
            && call.weight.shape == [dim_u, ffn_u]
            && call.weight.stride == [u64::try_from(expect_ffn)?, 1]
            && call.bias.shape == [dim_u]
            && call.bias.stride == [1],
        "vae swiglu down weight layout"
    );
    let gu = rows_view(&w.ff, s, 0, call.rows, 2 * call.ffn, 2 * call.ffn)?;
    let y = rows_view(&w.o, s, 0, call.rows, call.dim, call.dim)?;
    if kind == VaeDownLaunch::Sm80Video {
        vae_swiglu_down_launch(
            s,
            fused,
            gu.ptr,
            call.weight.ptr,
            call.bias.ptr,
            y.ptr,
            call.rows,
        )
    } else {
        let args = VaeDownSiblingArgs {
            gu: gu.ptr,
            weight: call.weight.ptr,
            bias: call.bias.ptr,
            y: y.ptr,
            rows: call.rows,
            dim: call.dim,
            ffn: call.ffn,
        };
        if matches!(kind, VaeDownLaunch::Sm75Video | VaeDownLaunch::Sm75Image) {
            vae_f16_launch(s, act, kind, fused, &args)
        } else {
            vae_down_sibling_launch(s, kind, fused, args)
        }
    }
}

#[cfg(feature = "cuda")]
fn vae_down_sibling_launch(
    s: &Arc<CudaStream>,
    kind: VaeDownLaunch,
    fused: &CudaFunction,
    args: VaeDownSiblingArgs,
) -> Result<()> {
    ensure!(
        kind == VaeDownLaunch::Sm80Image
            && args.dim == 1024
            && args.ffn == 4096
            && args.rows > 0
            && args.rows <= i32::MAX as usize
            && args.gu != 0
            && args.weight != 0
            && args.bias != 0
            && args.y != 0
            && ((args.gu | args.weight | args.bias | args.y) & 15) == 0,
        "vae swiglu down image launch"
    );
    let (grid_x, grid_y, grid_z) = vae_down_grid(kind, args.rows)?;
    let rows_i = i32::try_from(args.rows)?;
    let config = LaunchConfig {
        grid_dim: (grid_x, grid_y, grid_z),
        block_dim: (vae_down_block_threads(kind), 1, 1),
        shared_mem_bytes: vae_down_dynamic_smem(kind),
    };
    unsafe {
        s.launch_builder(fused)
            .arg(&args.gu)
            .arg(&args.weight)
            .arg(&args.bias)
            .arg(&args.y)
            .arg(&rows_i)
            .launch(config)?;
    }
    Ok(())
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
    fused: &CudaFunction,
    weights: &VaeDownWeights,
    kind: VaeDownLaunch,
    rows: usize,
    control: bool,
) -> Result<VaeDownGate> {
    let dim = usize::try_from(weights.ff_out_w.shape[0])?;
    let ffn = usize::try_from(weights.ff_out_w.shape[1])?;
    let gate = ffn.checked_mul(2).context("vae swiglu down gate width")?;
    let gate_u = u32::try_from(gate)?;
    let dim_u = u32::try_from(dim)?;
    let ffn_u = u32::try_from(ffn)?;
    let image = dim == 1024 && ffn == 4096;
    ensure!(
        image && kind == VaeDownLaunch::Sm80Image,
        "vae swiglu down sibling shape"
    );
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
    let y_got = s.alloc_zeros::<bf16>(rows * dim)?;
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
    vae_down_sibling_launch(
        &s,
        kind,
        fused,
        VaeDownSiblingArgs {
            gu: gu_ptr,
            weight: weights.ff_out_w.ptr,
            bias: weights.ff_out_b.ptr,
            y: pointer(&y_got, &s),
            rows,
            dim,
            ffn,
        },
    )?;
    let (kernel_ulp, cublas_ulp) = vae_down_score_fp64(
        &s,
        VaeDownOracle {
            gated: &gated,
            y_kernel: &y_got,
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
        vae_down_sibling_launch(
            &s,
            kind,
            fused,
            VaeDownSiblingArgs {
                gu: gu_ptr,
                weight: pointer(&zero_w, &s),
                bias: weights.ff_out_b.ptr,
                y: pointer(&y_ctrl, &s),
                rows,
                dim,
                ffn,
            },
        )?;
        let (zero_diffs, control_nonfinite) = vae_down_diff_count(&s, &y_ref, &y_ctrl)?;
        ensure!(
            control_nonfinite == 0 && zero_diffs > 0,
            "vae swiglu down zero-weight control diffs={zero_diffs} nonfinite={control_nonfinite}"
        );
        println!(
            "H3_VAE_SWIGLU_DOWN_SIBLING_GATE control=zero_weight kind={kind:?} rows={rows} diffs={zero_diffs} FAIL_AS_REQUIRED"
        );
        control_diffs = Some(zero_diffs);
    }
    Ok(VaeDownGate {
        kernel_max_ulp: kernel_ulp.max_ulp,
        kernel_ulp_gt1: kernel_ulp.ulp_gt1,
        cublas_max_ulp: cublas_ulp.max_ulp,
        cublas_ulp_gt1: cublas_ulp.ulp_gt1,
        nonfinite: kernel_ulp.nonfinite + cublas_ulp.nonfinite,
        control_diffs,
    })
}

#[cfg(all(feature = "cuda", test))]
fn vae_swiglu_down_gate(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    fused: &CudaFunction,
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
    let y_got = s.alloc_zeros::<bf16>(rows * VAE_SWIGLU_DOWN_DIM)?;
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
    vae_swiglu_down_launch(
        &s,
        fused,
        gu_ptr,
        weights.ff_out_w.ptr,
        weights.ff_out_b.ptr,
        pointer(&y_got, &s),
        rows,
    )?;
    let (kernel_ulp, cublas_ulp) = vae_down_score_fp64(
        &s,
        VaeDownOracle {
            gated: &gated,
            y_kernel: &y_got,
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
        control_diffs = Some(vae_down_skip_control(blas, swiglu, fused, weights)?);
    }
    Ok(VaeDownGate {
        kernel_max_ulp: kernel_ulp.max_ulp,
        kernel_ulp_gt1: kernel_ulp.ulp_gt1,
        cublas_max_ulp: cublas_ulp.max_ulp,
        cublas_ulp_gt1: cublas_ulp.ulp_gt1,
        nonfinite: kernel_ulp.nonfinite + cublas_ulp.nonfinite,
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
    fused: &CudaFunction,
    weights: &VaeDownWeights,
) -> Result<usize> {
    let rows = 1usize;
    let s = Arc::clone(blas.stream());
    let gu_host: Vec<bf16> = (0..VAE_SWIGLU_DOWN_GATE).map(vae_down_pattern).collect();
    let gu = s.clone_htod(&gu_host)?;
    let mut gated = s.alloc_zeros::<bf16>(VAE_SWIGLU_DOWN_FFN)?;
    let y_ref = s.alloc_zeros::<bf16>(VAE_SWIGLU_DOWN_DIM)?;
    let y_fused = s.alloc_zeros::<bf16>(VAE_SWIGLU_DOWN_DIM)?;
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
    vae_swiglu_down_launch(
        &s,
        fused,
        gu_ptr,
        weights.ff_out_w.ptr,
        weights.ff_out_b.ptr,
        pointer(&y_fused, &s),
        rows,
    )?;
    let (kernel_ulp, cublas_ulp) = vae_down_score_fp64(
        &s,
        VaeDownOracle {
            gated: &gated,
            y_kernel: &y_fused,
            y_cublas: &y_ref,
            weight: weights.ff_out_w.ptr,
            bias: weights.ff_out_b.ptr,
            rows,
            n: VAE_SWIGLU_DOWN_DIM,
            k: VAE_SWIGLU_DOWN_FFN,
        },
    )?;
    let kernel_max_ulp = kernel_ulp.max_ulp;
    let kernel_ulp_gt1 = kernel_ulp.ulp_gt1;
    let cublas_max_ulp = cublas_ulp.max_ulp;
    let cublas_ulp_gt1 = cublas_ulp.ulp_gt1;
    let nonfinite = kernel_ulp.nonfinite + cublas_ulp.nonfinite;
    ensure!(
        kernel_ulp.nonfinite == 0
            && cublas_ulp.nonfinite == 0
            && kernel_max_ulp <= VAE_DOWN_FP64_MAX_BF16_ULP
            && cublas_max_ulp <= VAE_DOWN_FP64_MAX_BF16_ULP
            && kernel_ulp_gt1 == 0
            && cublas_ulp_gt1 == 0,
        "vae_swiglu_down skip-round setup kernel_max_ulp={kernel_max_ulp} kernel_ulp_gt1={kernel_ulp_gt1} cublas_max_ulp={cublas_max_ulp} cublas_ulp_gt1={cublas_ulp_gt1} nonfinite={nonfinite}"
    );
    let mut weight = vec![bf16::from_bits(0); VAE_SWIGLU_DOWN_DIM * VAE_SWIGLU_DOWN_FFN];
    unsafe {
        crate::backend::cuda::copy::dtoh_async(&mut weight, weights.ff_out_w.ptr, &s)?;
    }
    s.synchronize()?;
    let (row, skipped, best_ratio) = vae_down_skip_pick(&s, &gu, &gated, &y_fused, &weight, rows)?;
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
    let reference = s.clone_dtoh(&y_fused)?;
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
                ff_down: load_vae_swiglu_down(&act, s, &d.info.arch, spec.dim, spec.ffn)?,
                ff_down_kind: vae_down_launch_kind(&d.info.arch, spec.dim, spec.ffn),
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
                #[cfg(feature = "cuda")]
                if work.batch != cap {
                    return blas.prepare_biased_group(
                        (active * stride, cap * stride),
                        linear.weight.shape,
                        linear.bias,
                    );
                }
                linear.bind(blas, active * stride)
            };
            bind(&self.post_quant, work.patches)?;
            bind(&self.proj_in, work.patches)?;
            bind(&self.proj_out, work.tokens)?;
            for b in &self.blocks {
                for linear in [&b.q, &b.k, &b.v, &b.out, &b.ff_in] {
                    bind(linear, work.tokens)?;
                }
                if self.kernels.ff_down.is_none() {
                    bind(&b.ff_out, work.tokens)?;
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
        if let Some(fused) = self.kernels.ff_down.as_ref() {
            #[cfg(feature = "cuda")]
            {
                launch_installed_ff_down(
                    s,
                    &act,
                    self.kernels.ff_down_kind,
                    fused,
                    w,
                    VaeDownCall {
                        weight: b.ff_out.weight,
                        bias: b.ff_out.bias,
                        rows,
                        dim: spec.dim,
                        ffn: spec.ffn,
                    },
                )?;
            }
            #[cfg(not(feature = "cuda"))]
            {
                let kind = self.kernels.ff_down_kind;
                let _ = fused;
                anyhow::bail!("vae swiglu down launch without cuda: {kind:?}");
            }
        } else {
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
        }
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

#[cfg(test)]
pub(crate) mod image_tests {
    use super::*;
    use crate::backend::cuda::{closure::Closure, ops::Ops};
    use crate::checkpoint::MappedCheckpoint;
    use safetensors::{Dtype, SafeTensors};
    use std::{collections::BTreeMap, fs, path::PathBuf, rc::Rc};

    fn geometry() -> Result<VaeSpec> {
        Ok(
            crate::minimax_h3::ImageVaeSpec::parse(&serde_json::from_str(include_str!(
                "../../../tests/data/minimax-h3-image-vae-config.json"
            ))?)?
            .single_frame(),
        )
    }

    fn fp16_round(value: f32) -> half::f16 {
        half::f16::from_f32(value)
    }

    fn fp16_linear_blend(a: u16, b: u16, position: u32, extent: u32) -> u16 {
        let a = half::f16::from_bits(a);
        let b = half::f16::from_bits(b);
        let p = fp16_round(position as f32).to_f32();
        let w = fp16_round(p / extent as f32);
        let inv = fp16_round(fp16_round(1.0).to_f32() - w.to_f32());
        let left = fp16_round(a.to_f32() * inv.to_f32());
        let right = fp16_round(b.to_f32() * w.to_f32());
        fp16_round(left.to_f32() + right.to_f32()).to_bits()
    }

    #[test]
    fn frame_blend_fp16_matches_the_rounded_reference() {
        assert_eq!(fp16_linear_blend(0x3c00, 0x4000, 0, 4), 0x3c00);
        assert_eq!(fp16_linear_blend(0x3c00, 0x4000, 1, 2), 0x3e00);
        assert_eq!(fp16_linear_blend(0x3c00, 0x4000, 1, 3), 0x3d56);
    }

    #[test]
    fn keyframe_encoder_charges_retained_slices_and_checks_the_load_peak() -> Result<()> {
        let shapes: [&[usize]; 5] = [
            &[64, 48, 3, 3, 3],
            &[96, 64, 3, 3, 3],
            &[64, 64, 3, 3, 3],
            &[96, 96, 1, 1, 1],
            &[64],
        ];
        let full = 4 * (64 * 48 * 27 + 96 * 64 * 27 + 64 * 64 * 27 + 96 * 96 + 64);
        let retained = 4 * (64 * 48 * 9 + 96 * 64 * 9 + 64 * 64 * 9 + 96 * 96 + 64);
        let peak = 4 * 96 * 64 * 27;
        assert!(retained + peak < full);
        let total = 16 << 20;
        let budget = |remaining: usize| {
            super::super::H3Budget::from_measured(total / 16 + remaining, total, 1, 8 << 30)
        };
        let mut fits = budget(retained + peak)?;
        assert_eq!(
            charge_keyframe_encoder(&mut fits, shapes.into_iter())?,
            retained
        );
        assert_eq!(fits.device_remaining, peak);
        assert!(
            charge_keyframe_encoder(&mut budget(retained + peak - 1)?, shapes.into_iter()).is_err()
        );
        Ok(())
    }

    #[test]
    fn single_frame_weight_selects_the_last_temporal_slice() {
        let (out, input, k): (usize, usize, usize) = (2, 3, 3);
        let full: Vec<f32> = (0..out * input * k.pow(3)).map(|v| v as f32).collect();
        let sliced = single_frame_weight(&full, out, input, k);
        assert_eq!(sliced.len(), out * input * k * k);
        for outer in 0..out * input {
            for j in 0..k * k {
                assert_eq!(sliced[outer * k * k + j], full[(outer * 3 + 2) * k * k + j]);
            }
        }
        assert_ne!(sliced, full);
    }

    #[test]
    fn image_encoder_shapes_keep_noise_before_patch_crop() -> Result<()> {
        let spec = geometry()?;
        assert_eq!(
            image_encode_shape(&spec, [270, 286], 270 * 286 * 3, 24 * 16 * 17)?,
            ([256, 272], [16, 16])
        );
        assert!(image_encode_shape(&spec, [270, 286], 270 * 286 * 3, 24 * 16 * 16).is_err());
        assert_eq!(
            image_encode_shape(&spec, [32, 32], 32 * 32 * 3, 24 * 2 * 2)?,
            ([32, 32], [2, 2])
        );
        assert!(image_encode_shape(&spec, [31, 32], 31 * 32 * 3, 24 * 2).is_err());
        assert!(image_encode_shape(&spec, [usize::MAX, 32], 0, 0).is_err());
        Ok(())
    }

    #[test]
    fn image_workspace_respects_memory_and_launch_limits() -> Result<()> {
        let spec = geometry()?;
        let tiles = VaeTiles::released(&spec, 4096, 4096)?;
        let canvas = [4096, 4096];
        let full = ImageDecoder::work_size(&spec, &tiles, canvas, tiles.count())?;
        assert_eq!(tiles.count(), 441);
        assert_eq!(
            ImageDecoder::batch(&spec, &tiles, canvas, full, i32::MAX as usize)?,
            (441, full)
        );
        let serial = ImageDecoder::work_size(&spec, &tiles, canvas, 1)?;
        assert!(ImageDecoder::batch(&spec, &tiles, canvas, serial - 1, i32::MAX as usize).is_err());
        assert_eq!(
            ImageDecoder::batch(&spec, &tiles, canvas, serial, i32::MAX as usize)?,
            (1, serial)
        );
        assert!(ImageDecoder::batch(&spec, &tiles, canvas, full, 1).is_err());
        let (bounded, _) = ImageDecoder::batch(&spec, &tiles, canvas, full, 65535)?;
        assert_eq!(bounded, 7);
        assert!(ImageDecoder::batch(&spec, &tiles, canvas, full, 8351).is_err());
        assert_eq!(
            ImageDecoder::batch(&spec, &tiles, canvas, full, 8352)?,
            (1, serial)
        );

        Ok(())
    }

    fn tensor(file: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
        let value = file.tensor(name)?;
        ensure!(
            value.dtype() == Dtype::F32,
            "RUNNER_FAIL {name} fixture dtype"
        );
        Ok(value
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    fn score(
        label: &str,
        actual: &[f32],
        reference: &[f32],
        threshold: &serde_json::Value,
    ) -> Result<bool> {
        ensure!(
            !actual.is_empty() && actual.len() == reference.len(),
            "RUNNER_FAIL {label} lengths"
        );
        let (max_abs, rmse) = crate::verify::max_abs_rmse(label, actual, reference)?;
        let max_tau = threshold["max_abs"]
            .as_f64()
            .context("RUNNER_FAIL missing max_abs tau")?;
        let rmse_tau = threshold["rmse"]
            .as_f64()
            .context("RUNNER_FAIL missing rmse tau")?;
        ensure!(
            max_tau.is_finite() && rmse_tau.is_finite() && max_tau > 0.0 && rmse_tau > 0.0,
            "RUNNER_FAIL invalid taus"
        );
        let defect = max_abs > max_tau || rmse > rmse_tau;
        println!(
            "IMAGE_VAE_CELL {label} max_abs={max_abs:.10e} rmse={rmse:.10e} tau_max={max_tau:.10e} tau_rmse={rmse_tau:.10e} status={}",
            if defect { "DEFECT" } else { "PASS" }
        );
        Ok(defect)
    }

    fn path(key: &str) -> Result<PathBuf> {
        Ok(PathBuf::from(
            std::env::var_os(key).with_context(|| format!("{key} missing"))?,
        ))
    }

    #[test]
    #[ignore = "GPU; FF_MODEL, longest video capacity and forced BF16 streaming"]
    fn video_decoder_longest_capacity_gpu() -> Result<()> {
        let model = path("FF_MODEL")?;
        let spec = VaeSpec::read(&model)?;
        let component = model.join("vae");
        let manifest = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?
            .minimax_h3_vae_manifest(&spec)?;
        let runtime =
            std::env::temp_dir().join(format!("ff-video-capacity-{}", std::process::id()));
        fs::create_dir(&runtime)?;
        let result = (|| -> Result<()> {
            let d = Device::new(0)?;
            let s = &d.stream;
            let ops = Ops::new(&d.ctx)?;
            let mut blas = super::super::open_blas(
                &d,
                &ops,
                &runtime,
                Rc::new(Closure::new(false, "BF16 video capacity".into())),
            )?;
            let (height, width) = (576, 1856);
            let r = spec.spatial_ratio;
            let tiles = VaeTiles::released(&spec, height, width)?;
            let tile = (
                spec.chunk_latents() + spec.overlap_latents(),
                tiles.height / r,
                tiles.width / r,
            );
            for (frames, latent_frames, caller) in
                [(345, 102, "MiniMax-H3"), (362, 107, "HyperFlow")]
            {
                let plan = DecodePlan::new(&spec, latent_frames)?;
                ensure!(
                    plan.frames == frames && plan.pad == 0,
                    "RUNNER_FAIL longest frame layout"
                );
                let total = plan.chunks
                    * (spec.chunk_latents() * spec.temporal_ratio - spec.frame_pre_padding())
                    + tile.0 * spec.temporal_ratio
                    - spec.chunk_latents() * spec.temporal_ratio
                    - spec.frame_pre_padding();
                let count = spec.latent_channels * latent_frames * (height / r) * (width / r);
                let output_count = spec.out_channels * total * height * width;
                let scratch = decode_bytes(&spec, &tiles)?;
                let future =
                    TileWork::bytes(&spec, tile) + scratch + 2 * (count + output_count) + (1 << 30);
                for placement in [
                    super::super::Placement::Derived,
                    super::super::Placement::Streamed,
                ] {
                    let mut budget = super::super::H3Budget::sample(&d)?;
                    let mut decoder = VideoDecoder::new(
                        &d,
                        &spec,
                        &component,
                        &manifest,
                        (future, placement),
                        None,
                        &mut budget,
                    )?;
                    decoder.prefix_only = true;
                    let mut work = decoder.work(
                        &d,
                        &tiles,
                        (latent_frames, height / r, width / r),
                        &mut budget,
                    )?;
                    decoder.post_quant.bind(&mut blas, work.patches)?;
                    decoder.proj_in.bind(&mut blas, work.patches)?;
                    ensure!(
                        work.allocated_bytes()
                            == TileWork::batch_bytes(&spec, tile, work.batch, tiles.count())?,
                        "RUNNER_FAIL capacity workspace count"
                    );
                    let mut input: Vec<_> = (0..count)
                        .map(|i| bf16::from_f32(((i * 73 % 65521) as f32 - 32760.0) / 8192.0))
                        .collect();
                    if d.info.arch.fp16_stored_half() {
                        crate::tensors::bf16_table_to_runtime_half("video_latent", &mut input)?;
                    }
                    let input_device = s.clone_htod(&input)?;
                    let output = s.alloc_zeros::<bf16>(output_count)?;
                    let raw = s.alloc_zeros::<bf16>(tiles.count() * work.pixels())?;
                    ensure!(2 * raw.len() == scratch, "RUNNER_FAIL longest stitch count");
                    let first_frame = (plan.chunks - 1) * spec.chunk_latents();
                    let row = *tiles.rows.0.last().context("no tile rows")? / r;
                    let col = *tiles.cols.0.last().context("no tile columns")? / r;
                    decoder.tile(
                        s,
                        &blas,
                        &mut work,
                        &LatentVideo {
                            data: &input_device,
                            frames: latent_frames,
                            height: height / r,
                            width: width / r,
                        },
                        (&[(row, col)], first_frame),
                        (&raw, tiles.count() - 1),
                    )?;
                    let actual =
                        s.clone_dtoh(&work.latent.slice(..work.patches * spec.latent_channels))?;
                    let mut differing = 0;
                    for (i, value) in actual.iter().enumerate() {
                        let c = i % spec.latent_channels;
                        let token = i / spec.latent_channels;
                        let x = token % tile.2;
                        let y = token / tile.2 % tile.1;
                        let t = token / (tile.1 * tile.2);
                        let index =
                            ((c * latent_frames + first_frame + t) * (height / r) + row + y)
                                * (width / r)
                                + col
                                + x;
                        differing += usize::from(value.to_bits() != input[index].to_bits());
                    }
                    ensure!(
                        differing == 0,
                        "DEFECT longest last-tile BF16 gather {differing}"
                    );
                    let active = 2 * (input_device.len() + output.len() + raw.len())
                        + work.allocated_bytes();
                    println!(
                        "PASS VIDEO_BF16_CAPACITY caller={caller} frames={frames} latent=[1,24,{latent_frames},{},{}] canvas=[{height},{width}] placement={placement:?} linear={} attention={} activation_bytes={active} last_tile_differences={differing} transformer_forwards=0",
                        height / r,
                        width / r,
                        work.batch,
                        work.batch
                    );
                    drop((raw, output, input_device, work, decoder));
                    s.synchronize()?;
                }
            }
            Ok(())
        })();
        let cleanup = fs::remove_dir_all(&runtime);
        result?;
        cleanup?;
        Ok(())
    }

    #[test]
    #[ignore = "GPU; FF_MODEL, publisher BF16 prefix floors and FF_H3_CAPTURE"]
    fn video_decoder_prefix_capture_gpu() -> Result<()> {
        let (model, root, capture) = (
            path("FF_MODEL")?,
            path("FF_HYPERFLOW_COMPOSITION")?,
            path("FF_H3_CAPTURE")?,
        );
        let case = std::env::var("FF_HYPERFLOW_CASE")?;
        let frozen: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("BF16_VIDEO_REPLAY_FLOORS.json"))?)?;
        ensure!(
            matches!(case.as_str(), "text" | "first" | "last" | "both")
                && frozen["precision"] == "publisher-bf16"
                && frozen["formula"] == "max(2 * worst_valid_reference_pair, 1e-6)"
                && frozen["native_arrays_read"] == false
                && frozen["controls"]["replay"][&case] == true,
            "RUNNER_FAIL unqualified BF16 prefix floor"
        );
        let spec = VaeSpec::read(&model)?;
        let shape = (
            spec.chunk_latents() + spec.overlap_latents(),
            VAE_TILE / spec.spatial_ratio,
            VAE_TILE / spec.spatial_ratio,
        );
        ensure!(
            shape == (7, 16, 16) && spec.latent_channels == 24 && spec.dim == 2048,
            "RUNNER_FAIL prefix production shape"
        );
        let bytes = fs::read(root.join(format!(
            "arm-a/replay-a/{case}/decoder-video-input.safetensors"
        )))?;
        let input = SafeTensors::deserialize(&bytes)?;
        ensure!(
            input.tensor("value")?.shape() == [1, 24, 37, 48, 84],
            "RUNNER_FAIL prefix input shape"
        );
        let values = tensor(&input, "value")?;
        let runtime = std::env::temp_dir().join(format!("ff-video-prefix-{}", std::process::id()));
        fs::create_dir(&runtime)?;
        fs::create_dir_all(&capture)?;
        let result = (|| -> Result<()> {
            let device = Device::new(0)?;
            let s = &device.stream;
            let ops = Ops::new(&device.ctx)?;
            let mut blas = super::super::open_blas(
                &device,
                &ops,
                &runtime,
                Rc::new(Closure::new(false, "video decoder prefix capture".into())),
            )?;
            let component = model.join("vae");
            let manifest = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?
                .minimax_h3_vae_manifest(&spec)?;
            let mut budget = super::super::H3Budget::sample(&device)?;
            let mut decoder = VideoDecoder::new(
                &device,
                &spec,
                &component,
                &manifest,
                (
                    TileWork::bytes(&spec, shape),
                    super::super::Placement::Derived,
                ),
                None,
                &mut budget,
            )?;
            decoder.prefix_only = true;
            let mut work = TileWork::new(s, &spec, shape, (1, 1))?;
            decoder.bind(&mut blas, &work)?;
            let rounded = super::super::pipeline::video_latent_entry(
                &values,
                device.info.arch.fp16_stored_half(),
            )?;
            let input = s.clone_htod(&rounded)?;
            let raw = s.alloc_zeros::<bf16>(work.pixels())?;
            decoder.tile(
                s,
                &blas,
                &mut work,
                &LatentVideo {
                    data: &input,
                    frames: 37,
                    height: 48,
                    width: 84,
                },
                (&[(0, 0)], 0),
                (&raw, 0),
            )?;
            let mut defects = 0;
            for (name, shape, actual) in [
                ("packed", [work.patches, 24], s.clone_dtoh(&work.latent)?),
                (
                    "post_quant",
                    [work.patches, 24],
                    s.clone_dtoh(&work.latent_q)?,
                ),
                (
                    "proj_in",
                    [16, 2048],
                    s.clone_dtoh(&work.o.slice(..16 * 2048))?,
                ),
            ] {
                let actual: Vec<_> = actual.into_iter().map(bf16::to_f32).collect();
                let floor = &frozen["prefix"][format!("replay/{case}/{name}")];
                let tau_abs = floor["tau_abs"]
                    .as_f64()
                    .context("RUNNER_FAIL prefix abs floor")?;
                let tau_rmse = floor["tau_rmse"]
                    .as_f64()
                    .context("RUNNER_FAIL prefix RMSE floor")?;
                ensure!(
                    [tau_abs, tau_rmse]
                        .iter()
                        .all(|x| x.is_finite() && *x >= 1e-6),
                    "RUNNER_FAIL invalid taus for BF16 prefix {name}"
                );
                for arm in ["arm-a", "arm-b", "arm-c"] {
                    let bytes = fs::read(root.join(format!(
                        "{arm}/bf16-video/replay-a/{case}/{name}.safetensors"
                    )))?;
                    let expected = SafeTensors::deserialize(&bytes)?;
                    ensure!(
                        expected.tensor("value")?.shape() == shape,
                        "RUNNER_FAIL BF16 prefix {name} shape"
                    );
                    let expected = tensor(&expected, "value")?;
                    let (max_abs, rmse) = crate::verify::max_abs_rmse(name, &actual, &expected)?;
                    let pass = if name == "packed" {
                        actual
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(expected.iter().map(|x| x.to_bits()))
                    } else {
                        max_abs <= tau_abs && rmse <= tau_rmse
                    };
                    defects += usize::from(!pass);
                    println!(
                        "VIDEO_PREFIX_CELL {} boundary={name} ref={arm} max_abs={max_abs} rmse={rmse} tau_abs={tau_abs} tau_rmse={tau_rmse}",
                        if pass { "PASS" } else { "DEFECT" }
                    );
                }
                let file = capture.join(name).with_extension("safetensors");
                ensure!(!file.exists(), "RUNNER_FAIL prefix capture exists");
                let mut trace = crate::trace::Trace::default();
                trace.set_device(&device.info.name)?;
                trace.add("value".into(), shape.to_vec(), actual)?;
                trace.save(&file)?;
            }
            println!(
                "VIDEO_PREFIX_CAPTURE boundaries=3 comparisons=9 defects={defects} latent_channel_control=true transformer_forwards=0 input_bytes={} work_bytes={} raw_bytes={} blas_workspace_bytes={}",
                2 * values.len(),
                work.allocated_bytes(),
                2 * work.pixels(),
                blas.workspace_bytes()
            );
            ensure!(defects == 0, "DEFECT video BF16 prefix boundaries");
            Ok(())
        })();
        let cleanup = fs::remove_dir_all(&runtime);
        result?;
        cleanup?;
        Ok(())
    }

    fn input(root: &Path, name: &str, shape: [usize; 2]) -> Result<Vec<f32>> {
        let bytes = fs::read(root.join(format!("inputs/decode-{name}.safetensors")))?;
        let file = SafeTensors::deserialize(&bytes)?;
        ensure!(
            file.tensor("normalized_latent")?.shape() == [1, 24, shape[0] / 16, shape[1] / 16],
            "RUNNER_FAIL {name} input shape"
        );
        tensor(&file, "normalized_latent")
    }

    pub(crate) fn save_taps(
        path: &Path,
        taps: &BTreeMap<String, Vec<f32>>,
        reference: &SafeTensors<'_>,
    ) -> Result<()> {
        let bytes: BTreeMap<_, Vec<u8>> = taps
            .iter()
            .filter(|(name, _)| name.as_str() != "rgb")
            .map(|(name, values)| {
                (
                    name.as_str(),
                    values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect(),
                )
            })
            .collect();
        let views: BTreeMap<_, _> = bytes
            .iter()
            .map(|(name, data)| {
                Ok((
                    *name,
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        reference.tensor(name)?.shape().to_vec(),
                        data,
                    )?,
                ))
            })
            .collect::<Result<_>>()?;
        safetensors::tensor::serialize_to_file(views, None, path)?;
        Ok(())
    }

    fn reference_gate(root: &Path, model: &Path, runtime: &Path, capture: &Path) -> Result<()> {
        let spec = geometry()?;
        let component = model.join("vae_diffusers");
        let published = crate::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
            &fs::read(component.join("config.json"))?,
        )?)?;
        ensure!(
            published.single_frame() == spec,
            "RUNNER_FAIL published VAE differs from the frozen geometry"
        );
        let checkpoint = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?;
        let manifest = checkpoint.minimax_h3_image_vae_manifest(&published)?;
        ensure!(
            manifest.entries.len() == 511 && decoder_weight_bytes(&manifest) == 807_981_744,
            "RUNNER_FAIL VAE tensor census or decoder dtype inventory"
        );
        let frozen: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("FROZEN_DECODER_FLOORS.json"))?)?;
        ensure!(
            frozen["formula"] == "max(2*worst_valid_pair,1e-6)"
                && frozen["dtype"] == "BF16/F32"
                && frozen["precision_control"]["bf16_off_grid"] == 0
                && frozen["precision_control"]["old_f32_off_grid"]
                    .as_u64()
                    .is_some_and(|n| n != 0),
            "RUNNER_FAIL decoder floor formula"
        );
        let device = Device::new(0)?;
        #[cfg(feature = "cuda")]
        let sm = {
            let sm = cubin::capability(&device.ctx)?;
            ensure!(sm == 89, "RUNNER_FAIL VAE fixture has no sm{sm} arm");
            sm
        };
        #[cfg(feature = "rocm")]
        // Cross-GPU gate uses the frozen sm89 reference.
        let sm = 89u32;
        let s = &device.stream;
        let ops = Ops::new(&device.ctx)?;
        device.finish_upload()?;
        let mut blas = super::super::open_blas(
            &device,
            &ops,
            runtime,
            Rc::new(Closure::new(true, "image VAE gate".into())),
        )?;
        let mut budget = super::super::H3Budget::sample(&device)?;
        let decoder = ImageDecoder::new(&device, &spec, &component, &manifest, &mut budget)?;
        let mut defects = 0;
        let mut cells = 0;
        for (name, canvas) in [
            ("small", [128, 192]),
            ("overlap", [272, 304]),
            ("2048", [2048, 2048]),
            ("4096", [4096, 4096]),
        ] {
            let z = s.clone_htod(&input(root, name, canvas)?)?;
            let expected_bytes = fs::read(root.join(format!(
                "reference-sm{sm}/output/decode-{name}-canonical0.safetensors"
            )))?;
            let expected = SafeTensors::deserialize(&expected_bytes)?;
            for low in [false, true] {
                let (free, total) = device.ctx.mem_get_info()?;
                let live = device.workspace_budget(free, free, total / 16)?;
                let budget = if low {
                    let tiles = VaeTiles::released(&spec, canvas[0], canvas[1])?;
                    live.min(ImageDecoder::work_size(&spec, &tiles, canvas, 1)?)
                } else {
                    live
                };
                let mut work = decoder.work(&device, canvas, budget)?;
                decoder.core.bind(&mut blas, &work.core)?;
                if low {
                    ensure!(
                        work.core.batch == 1,
                        "RUNNER_FAIL serial budget did not force serial tiles"
                    );
                }
                let selected: std::collections::BTreeSet<_> =
                    [0, work.tiles.count() / 2, work.tiles.count() - 1]
                        .into_iter()
                        .collect();
                let mut taps = BTreeMap::new();
                decoder.launch(
                    s,
                    &blas,
                    &mut work,
                    &z,
                    |role, first, active, (data, offset, rows, width)| {
                        let role = if role == "block_last" {
                            "block23"
                        } else {
                            role
                        };
                        for &tile in &selected {
                            if (first..first + active).contains(&tile) {
                                let start = offset + (tile - first) * rows * width;
                                let end = start + rows * width;
                                let value: Vec<f32> = match data {
                                    DecoderRows::Bf16(data) => {
                                        let mut values = s.clone_dtoh(&data.slice(start..end))?;
                                        if matches!(role, "q0" | "k0") {
                                            for head in values.chunks_exact_mut(spec.head_dim) {
                                                let rstd = cpu_rms_rstd(head, spec.norm_eps);
                                                for value in head {
                                                    *value = bf16::from_f32(value.to_f32() * rstd);
                                                }
                                            }
                                        }
                                        values.into_iter().map(bf16::to_f32).collect()
                                    }
                                    DecoderRows::F32(data) => {
                                        s.clone_dtoh(&data.slice(start..end))?
                                    }
                                };
                                if role == "proj_in" {
                                    ensure!(
                                        value.iter().all(|&x| x.is_finite()
                                            && bf16::from_f32(x).to_f32().to_bits() == x.to_bits()),
                                        "image decoder ingress precision control failed"
                                    );
                                }
                                ensure!(
                                    taps.insert(format!("{role}.tile{tile}"), value).is_none(),
                                    "RUNNER_FAIL duplicate tap"
                                );
                            }
                        }
                        Ok(())
                    },
                )?;
                taps.insert("rgb".into(), s.clone_dtoh(&work.rgb)?);
                ensure!(
                    taps.len()
                        == expected
                            .names()
                            .iter()
                            .filter(|key| !key.starts_with("norm_out."))
                            .count(),
                    "RUNNER_FAIL missing boundary tap"
                );
                for (key, actual) in &taps {
                    defects += usize::from(score(
                        &format!("case={name} low={low} boundary={key}"),
                        actual,
                        &tensor(&expected, key)?,
                        &frozen["cases"][name][key],
                    )?);
                    cells += 1;
                }
                save_taps(
                    &capture.join(format!("{name}-{low}-{}.safetensors", std::process::id())),
                    &taps,
                    &expected,
                )?;
                if name == "2048" && !low {
                    super::super::capture_graph(s, false, || {
                        decoder.launch(s, &blas, &mut work, &z, |_, _, _, _| Ok(()))
                    })?
                    .launch()?;
                    let actual = s.clone_dtoh(&work.rgb)?;
                    let bits = actual
                        .iter()
                        .zip(&taps["rgb"])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    ensure!(
                        actual.iter().all(|v| v.is_finite()),
                        "RUNNER_FAIL image VAE graph nonfinite"
                    );
                    println!(
                        "IMAGE_VAE_GRAPH case=2048 linear={} attention={} tail={} bit_differences={bits} status={}",
                        work.core.batch,
                        work.core.batch,
                        work.tiles.count() % work.core.batch,
                        if bits == 0 { "PASS" } else { "DEFECT" }
                    );
                    defects += usize::from(bits != 0);
                }
            }
        }
        let canvas = [272, 304];
        let latent = input(root, "overlap", canvas)?;
        let z = s.clone_htod(&latent)?;
        let mut work = decoder.work(&device, canvas, usize::MAX)?;
        decoder.core.bind(&mut blas, &work.core)?;
        decoder.launch(s, &blas, &mut work, &z, |_, _, _, _| Ok(()))?;
        let resident = s.clone_dtoh(&work.rgb)?;
        drop(work);
        drop(decoder);
        let ([device_layers, source_layers], _, _) = decoder_layer_sizes(&manifest, spec.layers);
        let slots = 2 * device_layers
            .iter()
            .max()
            .context("RUNNER_FAIL no decoder layers")?;
        let source_bytes: usize = source_layers.iter().sum();
        for (name, host_bytes) in [("pinned", source_bytes), ("disk", 0)] {
            let plan = crate::prefill::DensePlacement::new(
                &device_layers,
                Some(&source_layers),
                slots,
                host_bytes,
            )?;
            ensure!(
                plan.resident_bytes == 0
                    && plan.host_bytes == host_bytes
                    && plan.disk_bytes == source_bytes - host_bytes,
                "RUNNER_FAIL image VAE {name} tier not forced"
            );
            let mut stage_budget = super::super::H3Budget::sample(&device)?;
            let work =
                ImageDecodeStage::prepare_work(&device, &spec, canvas, 0, &mut stage_budget)?;
            let mut stage = ImageDecodeStage::bind(
                &device,
                &mut blas,
                (&component, &spec, &manifest),
                work,
                plan,
                &stage_budget,
            )?;
            for request in 1..=2 {
                let output = stage.run(&device, &blas, &latent)?;
                ensure!(
                    output.len() == resident.len(),
                    "RUNNER_FAIL image VAE {name} output shape"
                );
                let diff = output
                    .iter()
                    .zip(&resident)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!(
                    "IMAGE_VAE_TIER tier={name} request={request} bit_differences={diff} source_bytes={source_bytes}"
                );
                defects += usize::from(diff != 0);
            }
        }
        println!(
            "{} IMAGE_VAE_DECODER cells={cells} graph_cells=1 tier_cells=4 control=F32_OFF_GRID defects={defects}",
            if defects == 0 { "PASS" } else { "FAIL" }
        );
        ensure!(
            defects == 0,
            "image VAE decoder has {defects} finite numerical defects"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_S0 frozen references, FF_H3_CAPTURE output"]
    fn image_decoder_matches_the_frozen_reference() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let root = path("FF_H3_S0")?;
        let model = path("FF_MODEL")?;
        let capture = path("FF_H3_CAPTURE")?;
        fs::create_dir_all(&capture)?;
        let runtime = std::env::temp_dir().join(format!("ff-image-vae-{}", std::process::id()));
        fs::create_dir(&runtime)?;
        let result = reference_gate(&root, &model, &runtime, &capture);
        fs::remove_dir_all(&runtime)?;
        result
    }

    #[test]
    #[ignore = "GPU; production and ragged im2col indexing"]
    fn causal_frame_im2col_matches_cpu_indexing_gpu() -> Result<()> {
        struct Case {
            name: &'static str,
            channels: usize,
            height: usize,
            width: usize,
            out_w: usize,
            kt: usize,
            k: usize,
            stride: usize,
            pad: usize,
            first: usize,
            rows: usize,
            layout: u32,
        }
        fn expected(case: &Case, x: &[f32]) -> Vec<f32> {
            let taps = case.k * case.k;
            let frame_cols = case.kt * taps;
            let cols = case.channels * frame_cols;
            let reflect = |i: isize, n: usize| {
                let n = n as isize;
                if i < 0 {
                    -i
                } else if i >= n {
                    2 * (n - 1) - i
                } else {
                    i
                }
            };
            let mut out = vec![0.0f32; case.rows * cols];
            for (i, value) in out.iter_mut().enumerate() {
                let r = i / cols;
                let col = i - r * cols;
                let c = col / frame_cols;
                let rem = col - c * frame_cols;
                if rem / taps + 1 < case.kt {
                    continue;
                }
                let j = rem % taps;
                let p = case.first + r;
                let (oy, ox) = (p / case.out_w, p % case.out_w);
                let iy = reflect(
                    (oy * case.stride + j / case.k) as isize - case.pad as isize,
                    case.height,
                ) as usize;
                let ix = reflect(
                    (ox * case.stride + j % case.k) as isize - case.pad as isize,
                    case.width,
                ) as usize;
                let pixel = iy * case.width + ix;
                *value = x[if case.layout == 1 {
                    c * case.height * case.width + pixel
                } else {
                    pixel * case.channels + c
                }];
            }
            out
        }
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let device = Device::new(0)?;
        let s = &device.stream;
        let kernel =
            cubin::module(&device.ctx, "vision_ops")?.load_function("causal_frame_im2col_f32")?;
        let run = |case: &Case, negative: bool| -> Result<(Vec<f32>, Vec<f32>)> {
            let taps = case.k * case.k;
            let cols = case.channels * case.kt * taps;
            let count = case.rows * cols;
            let mut x: Vec<f32> = (0..case.channels * case.height * case.width)
                .map(|i| ((i * 37 % 251) as f32 - 125.0) / 17.0)
                .collect();
            if negative {
                let center = 2 * case.channels;
                x[center] += 1.0;
            }
            let want = expected(case, &x);
            let input = s.clone_htod(&x)?;
            let mut output = s.clone_htod(&vec![-12345.5f32; count + 16])?;
            unsafe {
                s.launch_builder(&kernel)
                    .arg(&input)
                    .arg(&mut output)
                    .arg(&(case.channels as u32))
                    .arg(&(case.height as u32))
                    .arg(&(case.width as u32))
                    .arg(&(case.out_w as u32))
                    .arg(&(case.kt as u32))
                    .arg(&(case.k as u32))
                    .arg(&(case.stride as u32))
                    .arg(&(case.pad as u32))
                    .arg(&(case.first as u64))
                    .arg(&(case.rows as u32))
                    .arg(&case.layout)
                    .launch(flat(count))?;
            }
            let got = s.clone_dtoh(&output)?;
            ensure!(
                got[count..].iter().all(|&v| v == -12345.5),
                "guard overwrite"
            );
            let got = got[..count].to_vec();
            if got != want {
                let differences: Vec<usize> = got
                    .iter()
                    .zip(&want)
                    .enumerate()
                    .filter_map(|(i, (a, b))| (a.to_bits() != b.to_bits()).then_some(i))
                    .take(8)
                    .collect();
                anyhow::bail!(
                    "{} mismatches in {} at {differences:?}",
                    got.len(),
                    case.name
                );
            }
            Ok((got, want))
        };
        for kt in [3, 1] {
            for (name, layout) in [("production", 0), ("production-layout1", 1)] {
                run(
                    &Case {
                        name,
                        channels: 512,
                        height: 256,
                        width: 256,
                        out_w: 256,
                        kt,
                        k: 3,
                        stride: 1,
                        pad: 1,
                        first: 0,
                        rows: 1024,
                        layout,
                    },
                    false,
                )?;
            }
            for layout in [0, 1] {
                let ragged = Case {
                    name: "ragged",
                    channels: 3,
                    height: 5,
                    width: 7,
                    out_w: 7,
                    kt,
                    k: 3,
                    stride: 1,
                    pad: 1,
                    first: 2,
                    rows: 5,
                    layout,
                };
                let (base, _) = run(&ragged, false)?;
                let (negative, _) = run(&ragged, true)?;
                ensure!(
                    base != negative,
                    "one-pixel control did not change the output"
                );
            }
            for layout in [0, 1] {
                run(
                    &Case {
                        name: "stride2",
                        channels: 5,
                        height: 6,
                        width: 8,
                        out_w: 4,
                        kt,
                        k: 3,
                        stride: 2,
                        pad: 0,
                        first: 0,
                        rows: 12,
                        layout,
                    },
                    false,
                )?;
            }
        }
        run(
            &Case {
                name: "pointwise",
                channels: 7,
                height: 5,
                width: 7,
                out_w: 7,
                kt: 1,
                k: 1,
                stride: 1,
                pad: 0,
                first: 0,
                rows: 5,
                layout: 0,
            },
            false,
        )?;
        println!(
            "CAUSAL_FRAME_IM2COL_GATE PASS production=4 layouts=8 edge_cases=9 control=DIFFERS"
        );
        Ok(())
    }

    fn encoder_layouts(device: &Device, encoder: &KeyframeEncoder) -> Result<usize> {
        let s = &device.stream;
        let rgb: Vec<f32> = (0..60).map(|i| ((i * 37) % 251) as f32 / 8.0).collect();
        let pixels = s.clone_htod(&rgb)?;
        let norm = s.clone_htod(&vec![-12345.5f32; 18 + 64])?;
        let plane = 16 * 17;
        let count = 24 * plane;
        let moments = s.clone_htod(&vec![0f32; 2 * count])?;
        let noise: Vec<f32> = (0..count)
            .map(|i| ((i * 37) % 251) as f32 / 137.0 - 1.0)
            .collect();
        let eps = s.clone_htod(&noise)?;
        let mean = s.clone_htod(&vec![-12345.5f32; count + 64])?;
        let std = s.clone_htod(&vec![-12345.5f32; count + 64])?;
        let latent = s.clone_htod(&vec![-12345.5f32; 24 * 256 + 64])?;
        let launch = || -> Result<()> {
            unsafe {
                s.launch_builder(&encoder.kernels.pixels)
                    .arg(&pointer(&pixels, s))
                    .arg(&pointer(&encoder.pixel_table, s))
                    .arg(&(pointer(&norm, s) + 128))
                    .arg(&3u32)
                    .arg(&4u32)
                    .arg(&5u32)
                    .arg(&1u32)
                    .arg(&1u32)
                    .arg(&2u32)
                    .arg(&3u32)
                    .launch(flat(18))?;
                s.launch_builder(&encoder.kernels.posterior)
                    .arg(&pointer(&moments, s))
                    .arg(&pointer(&eps, s))
                    .arg(&pointer(&encoder.latent_table, s))
                    .arg(&(pointer(&mean, s) + 128))
                    .arg(&(pointer(&std, s) + 128))
                    .arg(&(pointer(&latent, s) + 128))
                    .arg(&24u32)
                    .arg(&16u32)
                    .arg(&17u32)
                    .arg(&16u32)
                    .arg(&16u32)
                    .launch(flat(count))?;
            }
            Ok(())
        };
        launch()?;
        let eager = [&norm, &mean, &std, &latent]
            .into_iter()
            .map(|b| s.clone_dtoh(b))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for values in &eager {
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "RUNNER_FAIL encoder layout nonfinite"
            );
            ensure!(
                values[..32]
                    .iter()
                    .chain(&values[values.len() - 32..])
                    .all(|v| *v == -12345.5),
                "RUNNER_FAIL encoder layout guard overwritten"
            );
        }
        let mut fractional_bits = 0usize;
        for y in 0..2 {
            for x in 0..3 {
                for c in 0..3 {
                    let v = rgb[((y + 1) * 5 + x + 1) * 3 + c] * (1f32 / 255.0);
                    let expected = (v - VAE_PIXEL_MEAN[c] as f32) / VAE_PIXEL_STD[c] as f32;
                    fractional_bits += (eager[0][32 + (y * 3 + x) * 3 + c].to_bits()
                        ^ expected.to_bits())
                    .count_ones() as usize;
                }
            }
        }
        let moment_errors = eager[1][32..32 + count]
            .iter()
            .filter(|v| **v != 0.0)
            .count()
            + eager[2][32..32 + count]
                .iter()
                .filter(|v| **v != 1.0)
                .count();
        let mut crop_bits = 0usize;
        for c in 0..24 {
            for y in 0..16 {
                for x in 0..16 {
                    let rounded = half::f16::from_f32(noise[(c * 16 + y) * 17 + x]).to_f32();
                    let expected =
                        (rounded - encoder.spec.latents_mean[c]) / encoder.spec.latents_std[c];
                    crop_bits += (eager[3][32 + (c * 16 + y) * 16 + x].to_bits()
                        ^ expected.to_bits())
                    .count_ones() as usize;
                }
            }
        }
        super::super::capture_graph(s, false, launch)?.launch()?;
        let mut graph_bits = 0usize;
        for (buffer, before) in [&norm, &mean, &std, &latent].into_iter().zip(eager) {
            let after = s.clone_dtoh(buffer)?;
            ensure!(
                after.iter().all(|v| v.is_finite()),
                "RUNNER_FAIL encoder layout graph nonfinite"
            );
            graph_bits += after
                .iter()
                .zip(before)
                .map(|(a, b)| (a.to_bits() ^ b.to_bits()).count_ones() as usize)
                .sum::<usize>();
        }
        let defects = [fractional_bits, moment_errors, crop_bits, graph_bits]
            .into_iter()
            .filter(|v| *v != 0)
            .count();
        println!(
            "{} IMAGE_VAE_ENCODER_LAYOUTS exports=2 fractional_rgb_bits={fractional_bits} mean_std_bad_values={moment_errors} posterior_crop_bits={crop_bits} graph_eager_bits={graph_bits} guards=true",
            if defects == 0 { "PASS" } else { "DEFECT" }
        );
        Ok(defects)
    }

    fn encoder_reference_gate(
        root: &Path,
        model: &Path,
        runtime: &Path,
        capture: &Path,
    ) -> Result<()> {
        let spec = geometry()?;
        let component = model.join("vae_diffusers");
        let published = crate::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
            &fs::read(component.join("config.json"))?,
        )?)?;
        ensure!(
            published.single_frame() == spec,
            "RUNNER_FAIL encoder published geometry differs"
        );
        let checkpoint = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?;
        let manifest = checkpoint.minimax_h3_image_vae_manifest(&published)?;
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        device.finish_upload()?;
        let blas = super::super::open_blas(
            &device,
            &ops,
            runtime,
            Rc::new(Closure::new(true, "image VAE encoder gate".into())),
        )?;
        let mut budget = super::super::H3Budget::sample(&device)?;
        let encoder =
            KeyframeEncoder::load(&device, &spec, &component, &manifest, true, &mut budget)?;
        let s = &device.stream;
        #[cfg(feature = "cuda")]
        let sm = {
            let sm = cubin::capability(&device.ctx)?;
            ensure!(
                [86, 89].contains(&sm),
                "RUNNER_FAIL encoder reference missing for sm{sm}"
            );
            sm
        };
        #[cfg(feature = "rocm")]
        // Cross-GPU gate uses the frozen sm89 reference.
        let sm = 89u32;
        let frozen: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("FROZEN_ENCODER_FLOORS.json"))?)?;
        let mut defects = encoder_layouts(&device, &encoder)?;
        let mut cells = 0;
        for (name, extent) in [
            ("edit0", [1536, 1024]),
            ("edit1", [1536, 1024]),
            ("crop", [270, 286]),
            ("landscape0", [1024, 1536]),
            ("landscape1", [1024, 1536]),
        ] {
            let input_bytes =
                fs::read(root.join(format!("encoder-inputs/encode-{name}.safetensors")))?;
            let input = SafeTensors::deserialize(&input_bytes)?;
            ensure!(
                input.tensor("rgb")?.shape() == [extent[0], extent[1], 3],
                "RUNNER_FAIL encoder RGB fixture shape"
            );
            let rgb = tensor(&input, "rgb")?;
            let noise = tensor(&input, "epsilon")?;
            let shape = image_encode_shape(&spec, extent, rgb.len(), noise.len())?;
            let pixels = s.clone_htod(&rgb)?;
            let eps = s.clone_htod(&noise)?;
            let tiles = VaeTiles::released(&spec, shape.0[0], shape.0[1])?;
            let expected_bytes = fs::read(root.join(format!(
                "reference-sm{sm}-cudnn/output/encode-{name}-canonical0.safetensors"
            )))?;
            let expected = SafeTensors::deserialize(&expected_bytes)?;
            for low in [false, true] {
                let (free, total) = device.ctx.mem_get_info()?;
                let available = device
                    .workspace_budget(free, free, total / 16)?
                    .checked_sub(image_encode_future(&spec, &tiles, shape.0, shape.1)?)
                    .context("RUNNER_FAIL encoder future memory budget")?;
                let budget = if low {
                    available.min(167_772_160 + (16 << 20))
                } else {
                    available
                };
                let mut work =
                    EncodeWork::with_budget(s, &encoder, (tiles.height, tiles.width), budget)?;
                ensure!(
                    !low || work.pad.len() * 4 <= 16 << 20,
                    "RUNNER_FAIL low encoder budget not forced"
                );
                ensure!(
                    EncodeWork::with_budget(
                        s,
                        &encoder,
                        (tiles.height, tiles.width),
                        5 * work.x.len() * 4 - 1
                    )
                    .is_err(),
                    "RUNNER_FAIL encoder accepted insufficient activation budget"
                );
                let outputs = encoder.encode_frame(
                    (s, &blas),
                    &mut work,
                    &tiles,
                    (&pixels, extent[0], extent[1]),
                    &eps,
                    shape.0,
                )?;
                let mut taps = BTreeMap::new();
                for (role, buffer) in ["mean", "std", "normalized_latent"]
                    .into_iter()
                    .zip(&outputs)
                {
                    let actual = s.clone_dtoh(buffer)?;
                    defects += usize::from(score(
                        &format!("encoder case={name} low={low} boundary={role}"),
                        &actual,
                        &tensor(&expected, role)?,
                        &frozen["cases"][name][role],
                    )?);
                    cells += 1;
                    taps.insert(role.to_owned(), actual);
                }
                save_taps(
                    &capture.join(format!(
                        "encoder-{name}-{low}-{}.safetensors",
                        std::process::id()
                    )),
                    &taps,
                    &expected,
                )?;
                println!(
                    "IMAGE_VAE_ENCODER_PLAN case={name} low={low} tiles={} pad_bytes={} output={:?}",
                    tiles.count(),
                    4 * work.pad.len(),
                    shape.1
                );
            }
            if name == "edit0" {
                let eps = s.clone_htod(&vec![0f32; noise.len()])?;
                let (free, total) = device.ctx.mem_get_info()?;
                let budget = device
                    .workspace_budget(free, free, total / 16)?
                    .checked_sub(image_encode_future(&spec, &tiles, shape.0, shape.1)?)
                    .context("RUNNER_FAIL control budget")?;
                let mut work =
                    EncodeWork::with_budget(s, &encoder, (tiles.height, tiles.width), budget)?;
                let [_, _, out] = encoder.encode_frame(
                    (s, &blas),
                    &mut work,
                    &tiles,
                    (&pixels, extent[0], extent[1]),
                    &eps,
                    shape.0,
                )?;
                let detected = score(
                    "encoder control=posterior_mode",
                    &s.clone_dtoh(&out)?,
                    &tensor(&expected, "normalized_latent")?,
                    &frozen["cases"][name]["normalized_latent"],
                )?;
                ensure!(detected, "RUNNER_FAIL posterior-mode control not detected");
                println!("IMAGE_VAE_ENCODER_CONTROL posterior_mode_detected=true status=PASS");
            }
        }
        println!(
            "{} IMAGE_VAE_ENCODER cells={cells} modes=2 control=FAIL_AS_REQUIRED defects={defects}",
            if defects == 0 { "PASS" } else { "FAIL" }
        );
        ensure!(
            defects == 0,
            "image VAE encoder has {defects} finite numerical defects"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_S0 encoder references, FF_H3_CAPTURE output"]
    fn image_encoder_matches_the_frozen_reference() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let root = path("FF_H3_S0")?;
        let model = path("FF_MODEL")?;
        let capture = path("FF_H3_CAPTURE")?;
        fs::create_dir_all(&capture)?;
        let runtime =
            std::env::temp_dir().join(format!("ff-image-vae-encoder-{}", std::process::id()));
        fs::create_dir(&runtime)?;
        let result = encoder_reference_gate(&root, &model, &runtime, &capture);
        fs::remove_dir_all(&runtime)?;
        result
    }

    fn cpu_rms_rstd(row: &[bf16], eps: f32) -> f32 {
        let dim = row.len();
        let active_warps = dim.div_ceil(32).min(8);
        let mut partials = [0.0f32; 8];
        for (w, partial) in partials.iter_mut().enumerate().take(active_warps) {
            let mut warp = [0.0f32; 32];
            for (lane, slot) in warp.iter_mut().enumerate() {
                let idx = w * 32 + lane;
                if idx < dim {
                    let x = row[idx].to_f32();
                    *slot = x * x;
                }
            }
            for step in [16usize, 8, 4, 2, 1] {
                for lane in 0..32 - step {
                    warp[lane] += warp[lane + step];
                }
            }
            *partial = warp[0];
        }
        let e0 = (partials[0] + partials[4]) + (partials[2] + partials[6]);
        let e1 = (partials[1] + partials[5]) + (partials[3] + partials[7]);
        1.0f32 / ((e0 + e1) / (dim as f32) + eps).sqrt()
    }

    /// `rms_rotary_pack_qkv_lanes_bf16` against `rms_rotary_pack_qkv_bf16` on the video (heads 32, dim 64, rotary
    /// 48, 2 x 1,797-token tiles), image (rotary 32) and a narrow odd shape (37 rows, 3 heads, dim 40, rotary 24, a
    /// partial last item group): q, k and v bit-identical, and the q/k outputs differ from their inputs.
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
    fn head_pack_lanes_match_the_shared_memory_kernel_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let s = &device.stream;
        let module = cubin::module(&device.ctx, "vision_ops")?;
        let fp16 = device.info.arch.fp16_stored_half();
        let mut pass = true;
        for (label, rows, tokens, heads, dim, rotary) in [
            ("video", 2 * 1797, 1797, 32, 64, 48),
            ("image", 2 * 261, 261, 32, 64, 32),
            ("narrow", 37, 37, 3, 40, 24),
        ] {
            let elements = rows * heads * dim;
            let mut state = 0x51ed_270bu32;
            let qkv: Vec<u16> = (0..3 * elements)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let v = ((state >> 20) as f32 - 2048.0) / 512.0;
                    if fp16 {
                        half::f16::from_f32(v).to_bits()
                    } else {
                        bf16::from_f32(v).to_bits()
                    }
                })
                .collect();
            let table: Vec<f32> = (0..tokens * rotary)
                .map(|i| ((i * 37 % 1009) as f32 / 1009.0 * std::f32::consts::TAU).sin())
                .collect();
            let (qkv_d, table_d) = (s.clone_htod(&qkv)?, s.clone_htod(&table)?);
            let run = |name: &str, per_block: usize| -> Result<Vec<u16>> {
                let function = module.load_function(name)?;
                let mut out = s.alloc_zeros::<u16>(3 * elements)?;
                {
                    let mut whole = out.slice_mut(..);
                    let (mut q, mut rest) = whole.split_at_mut(elements);
                    let (mut k, mut v) = rest.split_at_mut(elements);
                    unsafe {
                        s.launch_builder(&function)
                            .arg(&qkv_d)
                            .arg(&table_d)
                            .arg(&mut q)
                            .arg(&mut k)
                            .arg(&mut v)
                            .arg(&(rows as u32))
                            .arg(&(tokens as u32))
                            .arg(&(heads as u32))
                            .arg(&(dim as u32))
                            .arg(&(rotary as u32))
                            .arg(&1e-5f32)
                            .launch(ops::grid((rows * heads).div_ceil(per_block), 256))?;
                    }
                }
                let values = s.clone_dtoh(&out)?;
                Ok(values)
            };
            let old = run("rms_rotary_pack_qkv_bf16", 8)?;
            let new = run("rms_rotary_pack_qkv_lanes_bf16", 32)?;
            let differing = old.iter().zip(&new).filter(|(a, b)| a != b).count();
            let changed = new[..elements]
                .iter()
                .zip(&qkv[..elements])
                .any(|(a, b)| a != b);
            let ok = differing == 0 && changed;
            pass &= ok;
            println!(
                "H3_HEAD_PACK_LANES shape={label} fp16={fp16} values={} differing={differing} q_changed={changed} {}",
                new.len(),
                if ok { "PASS" } else { "FAIL" }
            );
        }
        ensure!(
            pass,
            "a head-pack shape differs from rms_rotary_pack_qkv_bf16"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU; CPU-reference parity (<=1 BF16 ULP Q/K, 0 ULP V) and negative control for rms_rotary_pack_qkv_bf16"]
    fn video_head_pack_fusion_matches_cpu_reference_bf16_gpu() -> Result<()> {
        struct Case {
            label: &'static str,
            rows: usize,
            tokens: usize,
            heads: usize,
            dim: usize,
            rotary: usize,
            eps: f32,
        }
        fn make_qkv(elements: usize) -> Vec<bf16> {
            (0..3 * elements)
                .map(|i| {
                    let sign = if (i.wrapping_mul(29) ^ (i >> 4)) & 1 == 0 {
                        1.0f32
                    } else {
                        -1.0f32
                    };
                    let mag = 1.0f32 + ((i.wrapping_mul(37).wrapping_add(11)) % 127) as f32 / 512.0;
                    bf16::from_f32(sign * mag)
                })
                .collect()
        }
        fn make_table(tokens: usize, rotary: usize) -> Vec<f32> {
            let half = rotary / 2;
            (0..tokens * rotary)
                .map(|i| {
                    let p = i % half;
                    let t = i / rotary;
                    let sign = if (p + t).is_multiple_of(3) {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    let angle = sign * ((((p * 17 + t * 13) % 37) + 1) as f32) * 0.005;
                    if (i / half).is_multiple_of(2) {
                        angle.cos()
                    } else {
                        angle.sin()
                    }
                })
                .collect()
        }
        fn cpu_head_pack_reference(qkv: &[bf16], table: &[f32], c: &Case) -> [Vec<bf16>; 3] {
            let elements = c.rows * c.heads * c.dim;
            let half = c.rotary / 2;
            let mut q_ref = vec![bf16::ZERO; elements];
            let mut k_ref = vec![bf16::ZERO; elements];
            let mut v_ref = vec![bf16::ZERO; elements];
            let mut norm = vec![bf16::ZERO; c.dim];
            for row in 0..c.rows {
                let t_row = &table[(row % c.tokens) * c.rotary..];
                for head in 0..c.heads {
                    let src = (row * c.heads + head) * c.dim;
                    let kv = (head * c.rows + row) * c.dim;
                    v_ref[kv..kv + c.dim]
                        .copy_from_slice(&qkv[2 * elements + src..2 * elements + src + c.dim]);
                    for (in_off, out, out_off) in
                        [(src, &mut q_ref, src), (elements + src, &mut k_ref, kv)]
                    {
                        let rstd = cpu_rms_rstd(&qkv[in_off..in_off + c.dim], c.eps);
                        for (dst, &src_v) in norm.iter_mut().zip(&qkv[in_off..in_off + c.dim]) {
                            *dst = bf16::from_f32(src_v.to_f32() * rstd);
                        }
                        for pair in 0..half {
                            let a = norm[pair].to_f32();
                            let b = norm[pair + half].to_f32();
                            let c_v = bf16::from_f32(t_row[pair]).to_f32();
                            let s_v = bf16::from_f32(t_row[pair + half]).to_f32();
                            let ac = bf16::from_f32(a * c_v).to_f32();
                            let bs = bf16::from_f32(b * s_v).to_f32();
                            let bc = bf16::from_f32(b * c_v).to_f32();
                            let a_s = bf16::from_f32(a * s_v).to_f32();
                            out[out_off + pair] = bf16::from_f32(ac - bs);
                            out[out_off + pair + half] = bf16::from_f32(bc + a_s);
                        }
                        out[out_off + c.rotary..out_off + c.dim]
                            .copy_from_slice(&norm[c.rotary..c.dim]);
                    }
                }
            }
            [q_ref, k_ref, v_ref]
        }
        fn bf16_ulp_diff(a: bf16, b: bf16) -> Result<u16> {
            ensure!(
                a.is_finite() && b.is_finite(),
                "C1 parity FAIL non-finite bf16: a={a} b={b}"
            );
            let map = |x: bf16| -> i32 {
                let bits = x.to_bits() as i32;
                if bits & 0x8000 != 0 {
                    0x8000 - (bits & 0x7fff)
                } else {
                    0x8000 + bits
                }
            };
            Ok((map(a) - map(b)).unsigned_abs() as u16)
        }
        fn run_fused(
            s: &Arc<CudaStream>,
            head_pack: &CudaFunction,
            c: &Case,
            qkv_host: &[bf16],
            table_host: &[f32],
        ) -> Result<[Vec<bf16>; 3]> {
            let elements = c.rows * c.heads * c.dim;
            let table_dev = s.clone_htod(table_host)?;
            let qkv_dev = s.clone_htod(qkv_host)?;
            let q_dev = s.alloc_zeros::<bf16>(elements)?;
            let k_dev = s.alloc_zeros::<bf16>(elements)?;
            let v_dev = s.alloc_zeros::<bf16>(elements)?;
            unsafe {
                s.launch_builder(head_pack)
                    .arg(&pointer(&qkv_dev, s))
                    .arg(&pointer(&table_dev, s))
                    .arg(&pointer(&q_dev, s))
                    .arg(&pointer(&k_dev, s))
                    .arg(&pointer(&v_dev, s))
                    .arg(&(c.rows as u32))
                    .arg(&(c.tokens as u32))
                    .arg(&(c.heads as u32))
                    .arg(&(c.dim as u32))
                    .arg(&(c.rotary as u32))
                    .arg(&c.eps)
                    .launch(ops::grid((c.rows * c.heads).div_ceil(8), 256))?;
            }
            Ok([
                s.clone_dtoh(&q_dev)?,
                s.clone_dtoh(&k_dev)?,
                s.clone_dtoh(&v_dev)?,
            ])
        }

        let device = Device::new(0)?;
        let s = &device.stream;
        let head_pack =
            cubin::module(&device.ctx, "vision_ops")?.load_function("rms_rotary_pack_qkv_bf16")?;
        let cases = [
            Case {
                label: "prod",
                rows: 50_316,
                tokens: 1_797,
                heads: 32,
                dim: 64,
                rotary: 48,
                eps: 1.0e-5,
            },
            Case {
                label: "ragged_tail_96",
                rows: 91,
                tokens: 13,
                heads: 7,
                dim: 96,
                rotary: 64,
                eps: 1.0e-6,
            },
        ];
        let names = ["q_out", "k_out", "v_out"];
        let max_ulps = [1u16, 1u16, 0u16];
        for c in &cases {
            let elements = c.rows * c.heads * c.dim;
            let qkv_host = make_qkv(elements);
            let table_host = make_table(c.tokens, c.rotary);
            let expected = cpu_head_pack_reference(&qkv_host, &table_host, c);
            let got = run_fused(s, &head_pack, c, &qkv_host, &table_host)?;
            let mut worst = [0u16; 3];
            let mut nz = [0usize; 3];
            for (ti, ((tensor_name, a), b)) in names
                .iter()
                .zip(got.iter())
                .zip(expected.iter())
                .enumerate()
            {
                let mut bad = Vec::new();
                for (i, (&ga, &eb)) in a.iter().zip(b.iter()).enumerate() {
                    let ulp = if ti == 2 {
                        u16::from(ga.to_bits() != eb.to_bits())
                    } else {
                        bf16_ulp_diff(ga, eb)?
                    };
                    if ulp > 0 {
                        nz[ti] += 1;
                        worst[ti] = worst[ti].max(ulp);
                    }
                    if ulp > max_ulps[ti] && bad.len() < 8 {
                        bad.push((i, ulp, ga.to_bits(), eb.to_bits()));
                    }
                }
                ensure!(
                    bad.is_empty(),
                    "C1 CPU-ref FAIL case={} tensor={} max_ulp={} limit={} first={:?}",
                    c.label,
                    tensor_name,
                    worst[ti],
                    max_ulps[ti],
                    bad
                );
            }
            println!(
                "PASS C1_CPU_REF case={} rows={} tokens={} heads={} dim={} rotary={} max_ulp={:?} nonzero_ulp={:?}",
                c.label, c.rows, c.tokens, c.heads, c.dim, c.rotary, worst, nz
            );
        }
        let prod = &cases[0];
        let elements = prod.rows * prod.heads * prod.dim;
        let qkv_host = make_qkv(elements);
        let table_host = make_table(prod.tokens, prod.rotary);
        let expected = cpu_head_pack_reference(&qkv_host, &table_host, prod);
        let mut perturbed = qkv_host;
        let (bad_row, bad_head, bad_d) = (17usize, 5usize, 3usize);
        let src_off = (bad_row * prod.heads + bad_head) * prod.dim + bad_d;
        for j in 0..3 {
            let idx = j * elements + src_off;
            perturbed[idx] = bf16::from_f32(perturbed[idx].to_f32() + 1.0);
        }
        let got = run_fused(s, &head_pack, prod, &perturbed, &table_host)?;
        let q_range = (bad_row * prod.heads + bad_head) * prod.dim
            ..(bad_row * prod.heads + bad_head + 1) * prod.dim;
        let kv_range = (bad_head * prod.rows + bad_row) * prod.dim
            ..(bad_head * prod.rows + bad_row + 1) * prod.dim;
        let ranges = [&q_range, &kv_range, &kv_range];
        let mut bad_counts = [0usize; 3];
        for (ti, ((tensor_name, a), b)) in names
            .iter()
            .zip(got.iter())
            .zip(expected.iter())
            .enumerate()
        {
            for (i, (&ga, &eb)) in a.iter().zip(b.iter()).enumerate() {
                let ulp = if ti == 2 {
                    u16::from(ga.to_bits() != eb.to_bits())
                } else {
                    bf16_ulp_diff(ga, eb)?
                };
                if ulp > max_ulps[ti] {
                    ensure!(
                        ranges[ti].contains(&i),
                        "C1 negative control FAIL tensor={} spilled outside [{bad_row}, {bad_head}] at idx={i} ulp={ulp}",
                        tensor_name
                    );
                    bad_counts[ti] += 1;
                }
            }
            ensure!(
                bad_counts[ti] > 0,
                "C1 negative control FAIL tensor={} missed perturbation",
                tensor_name
            );
        }
        println!(
            "PASS C1_NEGATIVE_CONTROL row={} head={} q_exceed={} k_exceed={} v_diff={}",
            bad_row, bad_head, bad_counts[0], bad_counts[1], bad_counts[2]
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved GPU window"]
    fn vae_residual_rms_fusion_matches_parent_gpu() -> Result<()> {
        let d = Device::new(0)?;
        let s = &d.stream;
        let vision = cubin::module(&d.ctx, "vision_ops")?;
        let residual = vision.load_function("scaled_residual_f32")?;
        let rms = vision.load_function("vision_rms_scale_f32")?;
        let fused = vision.load_function("scaled_residual_rms_f32")?;

        #[cfg(feature = "cuda")]
        {
            use cudarc::driver::sys::{CUdevice_attribute as DA, CUfunction_attribute as FA};
            let max_threads_sm = u32::try_from(
                d.ctx
                    .attribute(DA::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)?,
            )?;
            let local_bytes = fused.get_attribute(FA::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            let regs = fused.get_attribute(FA::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
            let smem = fused.get_attribute(FA::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
            let active_blocks =
                fused.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
            let active_warps = active_blocks * 8;
            println!(
                "H3_VAE_RESIDUAL_RMS_OCCUPANCY threads=256 active_blocks={active_blocks} active_warps={active_warps} regs={regs} smem={smem} local={local_bytes}"
            );
            ensure!(
                local_bytes == 0,
                "scaled_residual_rms_f32 spills to local memory ({local_bytes} B)"
            );
            ensure!(
                active_blocks * 256 >= max_threads_sm.min(1536),
                "scaled_residual_rms_f32 occupancy {active_warps} warps/SM below target on max_threads={max_threads_sm}"
            );
        }
        #[cfg(feature = "rocm")]
        {
            let local_bytes = fused.local_size_bytes()?;
            let smem = fused.shared_size_bytes()?;
            let active_blocks =
                fused.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
            println!(
                "H3_VAE_RESIDUAL_RMS_OCCUPANCY threads=256 active_blocks={active_blocks} smem={smem} local={local_bytes}"
            );
            ensure!(
                local_bytes == 0,
                "scaled_residual_rms_f32 spills to local memory ({local_bytes} B)"
            );
            ensure!(
                active_blocks > 0,
                "scaled_residual_rms_f32 has zero resident blocks"
            );
        }

        let cases = [
            ("video_prod", 50316usize, 2048usize, false),
            ("video_ragged", 17usize, 768usize, false),
            ("image_prod_f32out", 31581usize, 1024usize, true),
            ("image_ragged_f32out", 19usize, 512usize, true),
        ];
        for (label, rows, width, out_f32) in cases {
            let count = rows * width;
            let eps = 1.0e-6f32;
            let x_host: Vec<f32> = (0..count)
                .map(|i| (((i * 29 + 7) % 509) as f32 - 254.0) / 64.0)
                .collect();
            let delta_host: Vec<bf16> = (0..count)
                .map(|i| bf16::from_f32((((i * 43 + 11) % 389) as f32 - 194.0) / 128.0))
                .collect();
            let res_scale_host: Vec<f32> = (0..width)
                .map(|i| 0.25 + ((i * 17) % 61) as f32 / 64.0)
                .collect();
            let norm_scale_host: Vec<f32> = (0..width)
                .map(|i| 0.5 + ((i * 13 + 3) % 47) as f32 / 32.0)
                .collect();

            let x_ref = s.clone_htod(&x_host)?;
            let x_got = s.clone_htod(&x_host)?;
            let delta = s.clone_htod(&delta_host)?;
            let res_scale = s.clone_htod(&res_scale_host)?;
            let norm_scale = s.clone_htod(&norm_scale_host)?;
            let y_f32_ref = s.alloc_zeros::<f32>(if out_f32 { count } else { 1 })?;
            let y_bf16_ref = s.alloc_zeros::<bf16>(if out_f32 { 1 } else { count })?;
            let y_f32_got = s.alloc_zeros::<f32>(if out_f32 { count } else { 1 })?;
            let y_bf16_got = s.alloc_zeros::<bf16>(if out_f32 { 1 } else { count })?;

            let out_f32_ref_ptr = if out_f32 { pointer(&y_f32_ref, s) } else { 0 };
            let out_bf16_ref_ptr = if out_f32 { 0 } else { pointer(&y_bf16_ref, s) };
            let out_f32_got_ptr = if out_f32 { pointer(&y_f32_got, s) } else { 0 };
            let out_bf16_got_ptr = if out_f32 { 0 } else { pointer(&y_bf16_got, s) };
            let width_u = u32::try_from(width)?;
            let count_u = u64::try_from(count)?;
            let row_grid = ops::grid(rows, 256);

            unsafe {
                s.launch_builder(&residual)
                    .arg(&pointer(&x_ref, s))
                    .arg(&delta)
                    .arg(&res_scale)
                    .arg(&count_u)
                    .arg(&width_u)
                    .launch(flat(count))?;
                s.launch_builder(&rms)
                    .arg(&pointer(&x_ref, s))
                    .arg(&norm_scale)
                    .arg(&1u32)
                    .arg(&out_f32_ref_ptr)
                    .arg(&out_bf16_ref_ptr)
                    .arg(&width_u)
                    .arg(&eps)
                    .launch(row_grid)?;
                s.launch_builder(&fused)
                    .arg(&pointer(&x_got, s))
                    .arg(&delta)
                    .arg(&res_scale)
                    .arg(&norm_scale)
                    .arg(&out_f32_got_ptr)
                    .arg(&out_bf16_got_ptr)
                    .arg(&width_u)
                    .arg(&eps)
                    .launch(row_grid)?;
            }

            let res_ref_h = s.clone_dtoh(&x_ref)?;
            let res_got_h = s.clone_dtoh(&x_got)?;
            let res_diff = res_ref_h
                .iter()
                .zip(&res_got_h)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let out_diff = if out_f32 {
                let a = s.clone_dtoh(&y_f32_ref)?;
                let b = s.clone_dtoh(&y_f32_got)?;
                a.iter()
                    .zip(&b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count()
            } else {
                let a = s.clone_dtoh(&y_bf16_ref)?;
                let b = s.clone_dtoh(&y_bf16_got)?;
                a.iter()
                    .zip(&b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count()
            };
            ensure!(
                res_diff == 0 && out_diff == 0,
                "scaled_residual_rms_f32 mismatch on {label}: res_diff={res_diff} out_diff={out_diff}"
            );

            if label == "video_ragged" {
                let norm_ref_h = s.clone_dtoh(&y_bf16_ref)?;
                // Control A: perturb delta[row=7, col=13]; assert zero cross-row bleed.
                let (p_row, p_col) = (7usize, 13usize);
                let idx = p_row * width + p_col;
                let mut delta_mut_h = delta_host.clone();
                delta_mut_h[idx] = bf16::from_f32(delta_mut_h[idx].to_f32() + 1.0);
                let delta_mut = s.clone_htod(&delta_mut_h)?;
                let x_mut = s.clone_htod(&x_host)?;
                let y_mut = s.alloc_zeros::<bf16>(count)?;
                unsafe {
                    s.launch_builder(&fused)
                        .arg(&pointer(&x_mut, s))
                        .arg(&delta_mut)
                        .arg(&res_scale)
                        .arg(&norm_scale)
                        .arg(&0u64)
                        .arg(&pointer(&y_mut, s))
                        .arg(&width_u)
                        .arg(&eps)
                        .launch(row_grid)?;
                }
                let x_mut_h = s.clone_dtoh(&x_mut)?;
                let y_mut_h = s.clone_dtoh(&y_mut)?;
                let mut res_hit = 0usize;
                let mut res_bleed = 0usize;
                for (i, (a, b)) in res_ref_h.iter().zip(&x_mut_h).enumerate() {
                    if a.to_bits() != b.to_bits() {
                        if i == idx {
                            res_hit += 1;
                        } else {
                            res_bleed += 1;
                        }
                    }
                }
                let row_range = p_row * width..(p_row + 1) * width;
                let mut norm_hit = 0usize;
                let mut norm_bleed = 0usize;
                for (i, (a, b)) in norm_ref_h.iter().zip(&y_mut_h).enumerate() {
                    if a.to_bits() != b.to_bits() {
                        if row_range.contains(&i) {
                            norm_hit += 1;
                        } else {
                            norm_bleed += 1;
                        }
                    }
                }
                ensure!(
                    res_hit == 1 && res_bleed == 0 && norm_hit > 0 && norm_bleed == 0,
                    "delta control failed: res=({res_hit},{res_bleed}) norm=({norm_hit},{norm_bleed})"
                );

                // Control B: perturb norm_scale[col=13]; assert residual unchanged and norm differs only at col=13.
                let mut ns_mut_h = norm_scale_host.clone();
                ns_mut_h[p_col] += 0.5;
                let ns_mut = s.clone_htod(&ns_mut_h)?;
                let x_ns = s.clone_htod(&x_host)?;
                let y_ns = s.alloc_zeros::<bf16>(count)?;
                unsafe {
                    s.launch_builder(&fused)
                        .arg(&pointer(&x_ns, s))
                        .arg(&delta)
                        .arg(&res_scale)
                        .arg(&ns_mut)
                        .arg(&0u64)
                        .arg(&pointer(&y_ns, s))
                        .arg(&width_u)
                        .arg(&eps)
                        .launch(row_grid)?;
                }
                let x_ns_h = s.clone_dtoh(&x_ns)?;
                let y_ns_h = s.clone_dtoh(&y_ns)?;
                let ns_res_diff = res_ref_h
                    .iter()
                    .zip(&x_ns_h)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let mut col_hit = 0usize;
                let mut col_bleed = 0usize;
                for (i, (a, b)) in norm_ref_h.iter().zip(&y_ns_h).enumerate() {
                    if a.to_bits() != b.to_bits() {
                        if i % width == p_col {
                            col_hit += 1;
                        } else {
                            col_bleed += 1;
                        }
                    }
                }
                ensure!(
                    ns_res_diff == 0 && col_hit == rows && col_bleed == 0,
                    "norm_scale control failed: res_diff={ns_res_diff} col=({col_hit},{col_bleed})"
                );
                println!(
                    "H3_VAE_RESIDUAL_RMS_CONTROLS res_hit={res_hit}/{res_bleed} norm_row_hit={norm_hit}/{norm_bleed} col_hit={col_hit}/{col_bleed}"
                );
            }
            println!(
                "H3_VAE_RESIDUAL_RMS_PARITY case={label} rows={rows} width={width} out_f32={out_f32} res_diff={res_diff} out_diff={out_diff}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU; FF_MODEL, Derived vs Streamed full video decoder block parity"]
    fn video_decoder_streamed_matches_derived_gpu() -> Result<()> {
        let model = path("FF_MODEL")?;
        let spec = VaeSpec::read(&model)?;
        let component = model.join("vae");
        let manifest = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?
            .minimax_h3_vae_manifest(&spec)?;
        let shape = (
            spec.chunk_latents() + spec.overlap_latents(),
            VAE_TILE / spec.spatial_ratio,
            VAE_TILE / spec.spatial_ratio,
        );
        let count = spec.latent_channels * shape.0 * shape.1 * shape.2;
        let mut input_host: Vec<_> = (0..count)
            .map(|i| bf16::from_f32((((i * 73 + 17) % 65521) as f32 - 32760.0) / 8192.0))
            .collect();
        let runtime =
            std::env::temp_dir().join(format!("ff-video-streamed-{}", std::process::id()));
        fs::create_dir(&runtime)?;
        let result = (|| -> Result<()> {
            let d = Device::new(0)?;
            let s = &d.stream;
            let ops = Ops::new(&d.ctx)?;
            if d.info.arch.fp16_stored_half() {
                crate::tensors::bf16_table_to_runtime_half("video_latent", &mut input_host)?;
            }
            let mut blas = super::super::open_blas(
                &d,
                &ops,
                &runtime,
                Rc::new(Closure::new(false, "BF16 video full tile".into())),
            )?;
            let run = |blas: &mut Blas, placement| -> Result<Vec<bf16>> {
                let future = TileWork::bytes(&spec, shape) + (1 << 30);
                let mut budget = super::super::H3Budget::sample(&d)?;
                let decoder = VideoDecoder::new(
                    &d,
                    &spec,
                    &component,
                    &manifest,
                    (future, placement),
                    None,
                    &mut budget,
                )?;
                let mut work = TileWork::new(s, &spec, shape, (1, 1))?;
                decoder.bind(blas, &work)?;
                let input = s.clone_htod(&input_host)?;
                let raw = s.alloc_zeros::<bf16>(work.pixels())?;
                decoder.tile(
                    s,
                    blas,
                    &mut work,
                    &LatentVideo {
                        data: &input,
                        frames: shape.0,
                        height: shape.1,
                        width: shape.2,
                    },
                    (&[(0, 0)], 0),
                    (&raw, 0),
                )?;
                let out = s.clone_dtoh(&raw)?;
                drop((raw, input, work, decoder));
                s.synchronize()?;
                Ok(out)
            };
            let derived = run(&mut blas, super::super::Placement::Derived)?;
            let streamed = run(&mut blas, super::super::Placement::Streamed)?;
            let differing = derived
                .iter()
                .zip(&streamed)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "VIDEO_DERIVED_VS_STREAMED_FULL_TILE len={} differing={differing}",
                derived.len()
            );
            ensure!(
                differing == 0,
                "DEFECT Derived vs Streamed full-block parity mismatch: {differing} differing bits"
            );
            Ok(())
        })();
        let cleanup = fs::remove_dir_all(&runtime);
        result?;
        cleanup?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
    fn vae_swiglu_down_matches_biased_down_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let d = Device::new(0)?;
        let arch = &d.info.arch;
        let crate::backend::setup::DeviceArchitecture::Cuda(sm) = arch else {
            anyhow::bail!("vae_swiglu_down requires cuda sm >= 80, got {arch}");
        };
        ensure!(
            *sm >= 80,
            "vae_swiglu_down requires cuda sm >= 80, got {sm}"
        );
        let act = cubin::module(&d.ctx, "act")?;
        let swiglu = act.load_function("silu_mul")?;
        let fused = act
            .load_function("vae_swiglu_down")
            .context("vae_swiglu_down")?;
        crate::backend::cuda::set_max_dynamic_shared_bytes(&fused, VAE_SWIGLU_DOWN_SMEM)?;
        vae_swiglu_down_occupancy(&d.stream, &fused)?;
        let runtime = std::env::temp_dir().join(format!(
            "ff-vae-swiglu-down-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|stamp| stamp.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir(&runtime)?;
        let result = (|| -> Result<()> {
            let ops = Ops::new(&d.ctx)?;
            let mut blas = super::super::open_blas(
                &d,
                &ops,
                &runtime,
                Rc::new(Closure::new(false, "BF16 vae swiglu down".into())),
            )?;
            let fixture = vae_down_fixture(&d.stream)?;
            ensure!(fixture.storage.len() == 4, "vae_swiglu_down fixture");
            for (rows, control) in [
                (VAE_SWIGLU_DOWN_TAIL_ROWS, false),
                (VAE_SWIGLU_DOWN_FULL_ROWS, true),
            ] {
                let gate = vae_swiglu_down_gate(
                    &mut blas,
                    &swiglu,
                    &fused,
                    &fixture.weights,
                    rows,
                    control,
                )?;
                vae_down_accept_fp64(&gate, rows, "vae_swiglu_down")?;
                if control {
                    let diffs = gate
                        .control_diffs
                        .context("vae_swiglu_down skip-round control missing")?;
                    ensure!(
                        diffs > 0,
                        "vae_swiglu_down skip-round control matched the fused output"
                    );
                }
            }
            Ok(())
        })();
        let cleanup = fs::remove_dir_all(&runtime);
        result?;
        cleanup?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn vae_down_fixture(s: &Arc<CudaStream>) -> Result<VaeDownFixture> {
        let upload = |count: usize| -> Result<CudaSlice<bf16>> {
            let host: Vec<bf16> = (0..count).map(vae_down_pattern).collect();
            Ok(s.clone_htod(&host)?)
        };
        let ff_in_w = upload(VAE_SWIGLU_DOWN_GATE * VAE_SWIGLU_DOWN_DIM)?;
        let ff_in_b = upload(VAE_SWIGLU_DOWN_GATE)?;
        let ff_out_w = upload(VAE_SWIGLU_DOWN_DIM * VAE_SWIGLU_DOWN_FFN)?;
        let ff_out_b = upload(VAE_SWIGLU_DOWN_DIM)?;
        let weights = VaeDownWeights {
            ff_in_w: vae_down_matrix(s, &ff_in_w, VAE_SWIGLU_DOWN_GATE, VAE_SWIGLU_DOWN_DIM)?,
            ff_in_b: view(&ff_in_b, s, 0, [u32::try_from(VAE_SWIGLU_DOWN_GATE)?], [1])?,
            ff_out_w: vae_down_matrix(s, &ff_out_w, VAE_SWIGLU_DOWN_DIM, VAE_SWIGLU_DOWN_FFN)?,
            ff_out_b: view(&ff_out_b, s, 0, [u32::try_from(VAE_SWIGLU_DOWN_DIM)?], [1])?,
        };
        Ok(VaeDownFixture {
            storage: vec![ff_in_w, ff_in_b, ff_out_w, ff_out_b],
            weights,
        })
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn vae_down_nearest_bf16_round_bits() {
        assert_eq!(vae_down_nearest_bf16(1.0), 0x3f80);
        assert_eq!(vae_down_nearest_bf16(1.0 + 0.5 / 128.0), 0x3f80);
        let lo = bf16::from_bits(0x3f81).to_f64();
        let hi = bf16::from_bits(0x3f82).to_f64();
        assert_eq!(vae_down_nearest_bf16((lo + hi) / 2.0), 0x3f82);
        // Bits 0..31 of the f64 are dropped before the bf16 round.
        assert_eq!(
            vae_down_nearest_bf16(f64::from_bits((1023u64 << 52) | (1u64 << 44) | 1)),
            0x3f80
        );
        assert_eq!(vae_down_bf16_ulp_between(0x3f80, 0x3f81), 1);
        assert_eq!(vae_down_bf16_ulp_between(0x8001, 0x0001), 2);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
    fn vae_swiglu_down_image_matches_biased_down_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let d = Device::new(0)?;
        let arch = &d.info.arch;
        let crate::backend::setup::DeviceArchitecture::Cuda(sm) = arch else {
            anyhow::bail!("vae_swiglu_down_image requires cuda sm >= 80, got {arch}");
        };
        ensure!(
            *sm >= 80,
            "vae_swiglu_down_image requires cuda sm >= 80, got {sm}"
        );
        let act = cubin::module(&d.ctx, "act")?;
        let swiglu = act.load_function("silu_mul")?;
        let fused = act
            .load_function("vae_swiglu_down_image")
            .context("vae_swiglu_down_image")?;
        crate::backend::cuda::set_max_dynamic_shared_bytes(&fused, VAE_SWIGLU_DOWN_SMEM)?;
        vae_swiglu_down_occupancy(&d.stream, &fused)?;
        let runtime = std::env::temp_dir().join(format!(
            "ff-vae-swiglu-down-image-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|stamp| stamp.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir(&runtime)?;
        let result = (|| -> Result<()> {
            let ops = Ops::new(&d.ctx)?;
            let mut blas = super::super::open_blas(
                &d,
                &ops,
                &runtime,
                Rc::new(Closure::new(false, "BF16 vae swiglu down image".into())),
            )?;
            let upload = |count: usize| -> Result<CudaSlice<bf16>> {
                let host: Vec<bf16> = (0..count).map(vae_down_pattern).collect();
                Ok(d.stream.clone_htod(&host)?)
            };
            let dim = 1024usize;
            let ffn = 4096usize;
            let gate = ffn * 2;
            let ff_in_w = upload(gate * dim)?;
            let ff_in_b = upload(gate)?;
            let ff_out_w = upload(dim * ffn)?;
            let ff_out_b = upload(dim)?;
            let weights = VaeDownWeights {
                ff_in_w: vae_down_matrix(&d.stream, &ff_in_w, gate, dim)?,
                ff_in_b: view(&ff_in_b, &d.stream, 0, [u32::try_from(gate)?], [1])?,
                ff_out_w: vae_down_matrix(&d.stream, &ff_out_w, dim, ffn)?,
                ff_out_b: view(&ff_out_b, &d.stream, 0, [u32::try_from(dim)?], [1])?,
            };
            for (rows, control) in [(261usize, false), (64usize, true)] {
                let gate = vae_down_sibling_gate(
                    &mut blas,
                    &swiglu,
                    &fused,
                    &weights,
                    VaeDownLaunch::Sm80Image,
                    rows,
                    control,
                )?;
                vae_down_accept_fp64(&gate, rows, "vae_swiglu_down_image")?;
                if control {
                    let diffs = gate
                        .control_diffs
                        .context("vae_swiglu_down_image zero-weight control missing")?;
                    ensure!(
                        diffs > 0,
                        "vae_swiglu_down_image zero-weight control matched the fused output"
                    );
                }
            }
            Ok(())
        })();
        let cleanup = fs::remove_dir_all(&runtime);
        result?;
        cleanup?;
        Ok(())
    }

    // Pattern values are in [-2, 2].
    fn vae_f16_pattern_bits(i: usize) -> u16 {
        let mag = (((i.wrapping_mul(17).wrapping_add(5)) % 257) as i32 - 128) as f32 / 64.0;
        half::f16::from_f32(mag).to_bits()
    }

    fn vae_f16_out_of_range(v: f32) -> bool {
        !v.is_finite() || v > 65504.0 || v < -65504.0
    }

    fn vae_f16_ulp_between(a: u16, b: u16) -> u32 {
        fn ord(h: u16) -> i32 {
            let mag = (h & 0x7fff) as i32;
            if (h & 0x8000) != 0 { -mag } else { mag }
        }
        ord(a).abs_diff(ord(b))
    }

    fn vae_f16_nearest(x: f64) -> u16 {
        half::f16::from_f64(x).to_bits()
    }

    fn vae_f16_mode3_bits(g: u16, u: u16) -> u16 {
        let gv = f32::from(half::f16::from_bits(g));
        let uv = f32::from(half::f16::from_bits(u));
        let silu = uv / (1.0 + (-uv).exp());
        let silu_r = f32::from(half::f16::from_f32(silu));
        half::f16::from_f32(silu_r * gv).to_bits()
    }

    fn vae_f16_mode3_single_bits(g: u16, u: u16) -> u16 {
        let gv = f32::from(half::f16::from_bits(g));
        let uv = f32::from(half::f16::from_bits(u));
        let silu = uv / (1.0 + (-uv).exp());
        half::f16::from_f32(silu * gv).to_bits()
    }

    fn vae_f16_skip_pair() -> (u16, u16) {
        (0x3f00, 0x39ea)
    }

    #[test]
    fn vae_f16_round_bits_and_skip_pair() {
        assert_eq!(vae_f16_nearest(1.0), 0x3c00);
        let a = f64::from(half::f16::from_bits(0x3c00));
        let b = f64::from(half::f16::from_bits(0x3c01));
        let c = f64::from(half::f16::from_bits(0x3c02));
        assert_eq!(vae_f16_nearest((a + b) / 2.0), 0x3c00);
        assert_eq!(vae_f16_nearest((b + c) / 2.0), 0x3c02);
        assert_eq!(vae_f16_ulp_between(0x3c00, 0x3c01), 1);
        assert_eq!(vae_f16_ulp_between(0x8001, 0x0001), 2);
        assert!(!vae_f16_out_of_range(65504.0));
        assert!(!vae_f16_out_of_range(-65504.0));
        assert!(vae_f16_out_of_range(65536.0));
        assert!(vae_f16_out_of_range(f32::INFINITY));
        assert!(vae_f16_out_of_range(f32::NEG_INFINITY));
        assert!(vae_f16_out_of_range(f32::NAN));
        assert_eq!(half::f16::from_f32(1.0).to_bits(), 0x3c00);
        assert_eq!(half::f16::from_f32(2.0).to_bits(), 0x4000);
        assert_eq!(half::f16::from_f32(256.0).to_bits(), 0x5c00);
        assert_eq!(half::f16::from_f32(-1.0).to_bits(), 0xbc00);
        assert_eq!(half::f16::from_f32(65504.0).to_bits(), 0x7bff);
        assert_eq!(half::f16::from_f32(-65504.0).to_bits(), 0xfbff);
        assert_eq!(vae_f16_mode3_bits(0x3c00, 0x5c00), 0x5c00);
        assert_eq!(vae_f16_mode3_bits(0x3c00, 0x7bff), 0x7bff);
        assert_eq!(vae_f16_mode3_bits(0xbc00, 0x7bff), 0xfbff);
        assert!(!half::f16::from_bits(vae_f16_mode3_bits(0x4000, 0x7bff)).is_finite());
        let (g, u) = vae_f16_skip_pair();
        assert_ne!(vae_f16_mode3_bits(g, u), vae_f16_mode3_single_bits(g, u));
        for i in 0..64 {
            let v = f32::from(half::f16::from_bits(vae_f16_pattern_bits(i)));
            assert!((-2.0..=2.0).contains(&v), "{v}");
        }
    }

    #[cfg(feature = "cuda")]
    #[derive(Clone, Copy, Default)]
    struct VaeF16Score {
        max_ulp: u32,
        ulp_gt1: usize,
        nonfinite: usize,
    }

    #[cfg(feature = "cuda")]
    impl VaeF16Score {
        fn observe(&mut self, got: u16, oracle: u16) {
            let left = half::f16::from_bits(got);
            let right = half::f16::from_bits(oracle);
            if !left.is_finite() || !right.is_finite() {
                self.nonfinite += 1;
            }
            let ulp = vae_f16_ulp_between(got, oracle);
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

    #[cfg(feature = "cuda")]
    fn vae_f16_score(
        gu: &[bf16],
        weight: &[bf16],
        bias: &[bf16],
        y: &[bf16],
        rows: usize,
        n: usize,
        k: usize,
    ) -> Result<VaeF16Score> {
        ensure!(
            gu.len() == rows * 2 * k
                && weight.len() == n * k
                && bias.len() == n
                && y.len() == rows * n,
            "vae f16 fp64 shape"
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
                joins.push(scope.spawn(move || {
                    let mut score = VaeF16Score::default();
                    let mut act = vec![0u16; k];
                    for row in r0..r1 {
                        let base = row * 2 * k;
                        for i in 0..k {
                            act[i] = vae_f16_mode3_bits(
                                gu[base + i].to_bits(),
                                gu[base + k + i].to_bits(),
                            );
                        }
                        for col in 0..n {
                            let mut acc = f64::from(half::f16::from_bits(bias[col].to_bits()));
                            let w = &weight[col * k..(col + 1) * k];
                            for (term, coeff) in act.iter().zip(w) {
                                acc += f64::from(half::f16::from_bits(*term))
                                    * f64::from(half::f16::from_bits(coeff.to_bits()));
                            }
                            score.observe(
                                y[row * n + col].to_bits(),
                                half::f16::from_f64(acc).to_bits(),
                            );
                        }
                    }
                    score
                }));
            }
            for join in joins {
                parts.push(join.join().expect("vae f16 fp64 row"));
            }
        });
        Ok(parts
            .into_iter()
            .fold(VaeF16Score::default(), VaeF16Score::merge))
    }

    #[cfg(feature = "cuda")]
    fn vae_f16_open() -> Result<(Device, std::sync::Arc<CudaModule>)> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let path = std::env::var("FF_VAE_DOWN_F16_PTX").context("FF_VAE_DOWN_F16_PTX")?;
        let ptx =
            fs::read_to_string(&path).with_context(|| format!("FF_VAE_DOWN_F16_PTX {path}"))?;
        let device = Device::new(0)?;
        let module = device.ctx.load_module(cudarc::nvrtc::Ptx::from_src(ptx))?;
        let optin = crate::backend::cuda::optin_shared_bytes(device.stream.context())?;
        ensure!(
            optin >= 32_768,
            "vae f16 opt-in shared memory {optin} < 32768"
        );
        Ok((device, module))
    }

    #[cfg(feature = "cuda")]
    fn vae_f16_function(
        module: &std::sync::Arc<CudaModule>,
        name: &'static str,
    ) -> Result<CudaFunction> {
        let function = module.load_function(name).context(name)?;
        crate::backend::cuda::set_max_dynamic_shared_bytes(&function, 32_768)?;
        Ok(function)
    }

    #[cfg(feature = "cuda")]
    fn vae_f16_exec(
        s: &std::sync::Arc<CudaStream>,
        module: &std::sync::Arc<CudaModule>,
        kind: VaeDownLaunch,
        function: &CudaFunction,
        rows: usize,
        n: usize,
        io: (&[bf16], &[bf16], &[bf16]),
    ) -> Result<(Result<()>, Vec<bf16>)> {
        let (gu, weight, bias) = io;
        let (dim, ffn) = match kind {
            VaeDownLaunch::Sm75Video => (2048usize, 8192usize),
            VaeDownLaunch::Sm75Image => (1024usize, 4096usize),
            VaeDownLaunch::Sm80Video | VaeDownLaunch::Sm80Image | VaeDownLaunch::Off => {
                anyhow::bail!("vae_swiglu_down_f16 launch")
            }
        };
        ensure!(n == dim, "vae f16 n");
        let gu_d = s.clone_htod(gu)?;
        let weight_d = s.clone_htod(weight)?;
        let bias_d = s.clone_htod(bias)?;
        let y = s.alloc_zeros::<bf16>(rows * n)?;
        let launch = vae_f16_launch(
            s,
            module,
            kind,
            function,
            &VaeDownSiblingArgs {
                gu: pointer(&gu_d, s),
                weight: pointer(&weight_d, s),
                bias: pointer(&bias_d, s),
                y: pointer(&y, s),
                rows,
                dim,
                ffn,
            },
        );
        let host = s.clone_dtoh(&y)?;
        Ok((launch, host))
    }

    #[cfg(feature = "cuda")]
    fn vae_f16_accept(score: VaeF16Score, rows: usize, n: usize, k: usize) -> Result<()> {
        println!(
            "H3_VAE_SWIGLU_DOWN_F16 rows={rows} n={n} k={k} kernel_max_ulp={} kernel_ulp_gt1={} nonfinite={}",
            score.max_ulp, score.ulp_gt1, score.nonfinite
        );
        ensure!(
            score.nonfinite == 0
                && score.max_ulp <= VAE_DOWN_FP64_MAX_FP16_ULP
                && score.ulp_gt1 == 0,
            "vae f16 fp64 rows={rows} kernel_max_ulp={} kernel_ulp_gt1={} nonfinite={}",
            score.max_ulp,
            score.ulp_gt1,
            score.nonfinite
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn vae_f16_pattern_case(
        s: &std::sync::Arc<CudaStream>,
        module: &std::sync::Arc<CudaModule>,
        kind: VaeDownLaunch,
        function: &CudaFunction,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let gu: Vec<bf16> = (0..rows * 2 * k)
            .map(|i| bf16::from_bits(vae_f16_pattern_bits(i)))
            .collect();
        let weight: Vec<bf16> = (0..n * k)
            .map(|i| bf16::from_bits(vae_f16_pattern_bits(i.wrapping_add(1))))
            .collect();
        let bias: Vec<bf16> = (0..n)
            .map(|i| bf16::from_bits(vae_f16_pattern_bits(i.wrapping_add(3))))
            .collect();
        let (launch, y) = vae_f16_exec(s, module, kind, function, rows, n, (&gu, &weight, &bias))?;
        launch?;
        vae_f16_accept(
            vae_f16_score(&gu, &weight, &bias, &y, rows, n, k)?,
            rows,
            n,
            k,
        )
    }

    #[cfg(feature = "cuda")]
    fn vae_f16_filled(count: usize, bits: u16) -> Vec<bf16> {
        vec![bf16::from_bits(bits); count]
    }

    #[cfg(feature = "cuda")]
    fn vae_f16_pair_gu(k: usize, g: u16, u: u16) -> Vec<bf16> {
        let mut gu = vae_f16_filled(2 * k, 0);
        gu[0] = bf16::from_bits(g);
        gu[k] = bf16::from_bits(u);
        gu
    }

    #[cfg(feature = "cuda")]
    fn vae_f16_one_weight(n: usize, k: usize, term: u16) -> Vec<bf16> {
        let mut weight = vae_f16_filled(n * k, 0);
        weight[0] = bf16::from_bits(term);
        weight
    }

    #[cfg(feature = "cuda")]
    fn vae_f16_expect_fault(launch: Result<()>, site: &str, symbol: &str) -> Result<()> {
        let err = match launch {
            Err(err) => err,
            Ok(()) => anyhow::bail!("vae f16 {site} {symbol} stored without a fault"),
        };
        let msg = format!("{err:#}");
        ensure!(
            msg.contains("FP16 store of vae_swiglu_down is non-finite or above 65504"),
            "{msg}"
        );
        println!("H3_VAE_SWIGLU_DOWN_F16_OVERFLOW site={site} symbol={symbol} FAIL_AS_REQUIRED");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted; FF_VAE_DOWN_F16_PTX"]
    fn vae_swiglu_down_f16_matches_fp64_gpu() -> Result<()> {
        let (device, module) = vae_f16_open()?;
        let s = &device.stream;
        let function = vae_f16_function(&module, "vae_swiglu_down_f16")?;
        let (g, u) = vae_f16_skip_pair();
        let single = vae_f16_mode3_single_bits(g, u);
        let k = 8192usize;
        let n = 2048usize;
        let gu = vae_f16_pair_gu(k, g, u);
        let weight = vae_f16_one_weight(n, k, 0x3c00);
        let bias = vae_f16_filled(n, 0);
        let (launch, y) = vae_f16_exec(
            s,
            &module,
            VaeDownLaunch::Sm75Video,
            &function,
            1,
            n,
            (&gu, &weight, &bias),
        )?;
        launch?;
        vae_f16_accept(vae_f16_score(&gu, &weight, &bias, &y, 1, n, k)?, 1, n, k)?;
        let diffs = y
            .iter()
            .enumerate()
            .filter(|(i, got)| {
                let expect = if *i == 0 { single } else { 0 };
                got.to_bits() != expect
            })
            .count();
        println!("H3_VAE_SWIGLU_DOWN_F16 control=skip_round rows=1 diffs={diffs} FAIL_AS_REQUIRED");
        ensure!(
            diffs > 0,
            "vae f16 skip-round matched the single-round output"
        );
        for rows in [1797usize, 5391usize] {
            vae_f16_pattern_case(s, &module, VaeDownLaunch::Sm75Video, &function, rows, n, k)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted; FF_VAE_DOWN_F16_PTX"]
    fn vae_swiglu_down_image_f16_matches_fp64_gpu() -> Result<()> {
        let (device, module) = vae_f16_open()?;
        let function = vae_f16_function(&module, "vae_swiglu_down_image_f16")?;
        for rows in [64usize, 261usize] {
            vae_f16_pattern_case(
                &device.stream,
                &module,
                VaeDownLaunch::Sm75Image,
                &function,
                rows,
                1024,
                4096,
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted; FF_VAE_DOWN_F16_PTX"]
    fn vae_swiglu_down_f16_overflow_and_edges_gpu() -> Result<()> {
        let (device, module) = vae_f16_open()?;
        let s = &device.stream;
        for (kind, symbol, k, n) in [
            (
                VaeDownLaunch::Sm75Video,
                "vae_swiglu_down_f16",
                8192usize,
                2048usize,
            ),
            (
                VaeDownLaunch::Sm75Image,
                "vae_swiglu_down_image_f16",
                4096usize,
                1024usize,
            ),
        ] {
            let function = vae_f16_function(&module, symbol)?;
            let zero_w = vae_f16_filled(n * k, 0);
            let zero_b = vae_f16_filled(n, 0);
            let (launch, y) = vae_f16_exec(
                s,
                &module,
                kind,
                &function,
                1,
                n,
                (&vae_f16_pair_gu(k, 0x4000, 0x7bff), &zero_w, &zero_b),
            )?;
            vae_f16_expect_fault(launch, "mode3", symbol)?;
            ensure!(
                y.iter().all(|v| v.to_bits() == 0),
                "vae f16 mode3 overflow {symbol}"
            );
            let (launch, y) = vae_f16_exec(
                s,
                &module,
                kind,
                &function,
                1,
                n,
                (
                    &vae_f16_pair_gu(k, 0x3c00, 0x5c00),
                    &vae_f16_one_weight(n, k, 0x5c00),
                    &zero_b,
                ),
            )?;
            vae_f16_expect_fault(launch, "gemm", symbol)?;
            ensure!(
                y.iter()
                    .any(|v| !half::f16::from_bits(v.to_bits()).is_finite()),
                "vae f16 gemm overflow {symbol}"
            );
            for (site, g, u, bias_bits, expect) in [
                ("mode3", 0x3c00u16, 0x7bffu16, 0u16, 0u16),
                ("mode3", 0xbc00, 0x7bff, 0, 0),
                ("gemm", 0, 0, 0x7bff, 0x7bff),
                ("gemm", 0, 0, 0xfbff, 0xfbff),
            ] {
                let (launch, y) = vae_f16_exec(
                    s,
                    &module,
                    kind,
                    &function,
                    1,
                    n,
                    (
                        &vae_f16_pair_gu(k, g, u),
                        &zero_w,
                        &vae_f16_filled(n, bias_bits),
                    ),
                )?;
                launch?;
                ensure!(
                    y.iter().all(|v| v.to_bits() == expect),
                    "vae f16 edge {site} {symbol} bits={expect:04x}"
                );
                println!(
                    "H3_VAE_SWIGLU_DOWN_F16_EDGE site={site} symbol={symbol} bits={expect:04x} fault=0"
                );
            }
        }
        let function = vae_f16_function(&module, "vae_swiglu_down_f16")?;
        let dummy = s.alloc_zeros::<bf16>(8)?;
        let ptr = pointer(&dummy, s);
        let err = match vae_f16_launch(
            s,
            &module,
            VaeDownLaunch::Sm75Video,
            &function,
            &VaeDownSiblingArgs {
                gu: ptr,
                weight: ptr,
                bias: ptr,
                y: ptr,
                rows: 0,
                dim: 2048,
                ffn: 8192,
            },
        ) {
            Err(err) => err,
            Ok(()) => anyhow::bail!("vae f16 rows=0 launched"),
        };
        let msg = format!("{err:#}");
        ensure!(!msg.contains("FP16 store of"), "{msg}");
        Ok(())
    }

    /// Products are integers in `-4..4`. Each output sums at most `9 * 128 * 4 = 4608` of them, below `2^24`.
    const ENCODER_TAP_MAX_ABS: f32 = 0.0;

    fn encoder_tap_reflect(i: isize, n: usize) -> usize {
        let n = n as isize;
        if i < 0 {
            (-i) as usize
        } else if i >= n {
            (2 * (n - 1) - i) as usize
        } else {
            i as usize
        }
    }

    fn encoder_tap_activation(y: usize, x: usize, c: usize) -> f32 {
        ((y * 3 + x * 5 + c * 7) % 5) as f32
    }

    fn encoder_tap_weight(j: usize, o: usize, c: usize) -> f32 {
        ((j * 2 + o * 3 + c) % 3) as f32 - 1.0
    }

    fn encoder_tap_conv(
        x: &[f32],
        weight: &[f32],
        (height, width, input, out, stride): (usize, usize, usize, usize, usize),
        reflect: bool,
    ) -> Vec<f32> {
        let out_h = output_extent(height, 3, stride);
        let out_w = output_extent(width, 3, stride);
        let pad = if stride == 1 { 1isize } else { 0 };
        let mut y = vec![0f32; out_h * out_w * out];
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(out_h.max(1));
        let rows = out_h.div_ceil(workers);
        std::thread::scope(|scope| {
            for (band, dest) in y.chunks_mut(rows * out_w * out).enumerate() {
                let row0 = band * rows;
                scope.spawn(move || {
                    let nrows = dest.len() / (out_w * out);
                    for local in 0..nrows {
                        let oy = row0 + local;
                        for ox in 0..out_w {
                            for o in 0..out {
                                let mut acc = 0f64;
                                for ky in 0..3usize {
                                    for kx in 0..3usize {
                                        let iy0 = oy as isize * stride as isize + ky as isize - pad;
                                        let ix0 = ox as isize * stride as isize + kx as isize - pad;
                                        let sample = if reflect {
                                            Some((
                                                encoder_tap_reflect(iy0, height),
                                                encoder_tap_reflect(ix0, width),
                                            ))
                                        } else if iy0 < 0
                                            || ix0 < 0
                                            || iy0 >= height as isize
                                            || ix0 >= width as isize
                                        {
                                            None
                                        } else {
                                            Some((iy0 as usize, ix0 as usize))
                                        };
                                        let Some((iy, ix)) = sample else {
                                            continue;
                                        };
                                        let j = ky * 3 + kx;
                                        for c in 0..input {
                                            let a = x[(iy * width + ix) * input + c] as f64;
                                            let wt = weight[(o * input + c) * 9 + j] as f64;
                                            acc += a * wt;
                                        }
                                    }
                                }
                                dest[(local * out_w + ox) * out + o] = acc as f32;
                            }
                        }
                    }
                });
            }
        });
        y
    }

    #[test]
    fn encoder_tap_geometry_matches_the_reflect_pad() -> Result<()> {
        let (out, input) = (4usize, 3usize);
        let mut sliced = vec![0f32; out * input * 9];
        for o in 0..out {
            for c in 0..input {
                for j in 0..9 {
                    sliced[(o * input + c) * 9 + j] = encoder_tap_weight(j, o, c);
                }
            }
        }
        let packed = pack_spatial_taps(&sliced, out, input, 3)?;
        for o in 0..out {
            for c in 0..input {
                for j in 0..9 {
                    assert_eq!(
                        packed[(j * out + o) * input + c],
                        sliced[(o * input + c) * 9 + j]
                    );
                }
            }
        }
        assert_eq!((out * input * std::mem::size_of::<f32>()) % 16, 0);
        let (w, c) = (256usize, 128usize);
        assert_eq!((w + 2) * c - w * c, 2 * c);
        let ox = 3usize;
        assert_eq!(((ox + 1) * 2 - ox * 2) * c, 2 * c);
        assert_eq!((w / 2 + 1) * c - (w / 2) * c, c);
        assert_eq!(tap_pad_elements(1, w, c, w)?, 258 * 258 * c);
        assert_eq!(tap_pad_elements(2, w, c, w / 2)?, 4 * 129 * 129 * c);
        assert_eq!(tap_pad_elements(1, w, c, w)?, 8_520_192);
        assert_eq!(tap_pad_elements(1, w, c, w)? * 4, 34_080_768);
        assert_eq!(
            tap_pad_elements(1, w, c, w)?,
            tap_pad_elements(2, w, c, w / 2)?
        );
        assert_eq!(
            tap_chunk_rows(tap_pad_elements(1, w, c, w)?, 1, w, c, w)?,
            w
        );
        assert_eq!(
            tap_chunk_rows(tap_pad_elements(2, w, c, w / 2)?, 2, w, c, w / 2)?,
            w / 2
        );
        let one = tap_pad_elements(1, 7, 3, 1)?;
        assert_eq!(tap_chunk_rows(one, 1, 7, 3, 5)?, 1);
        assert!(tap_chunk_rows(one - 1, 1, 7, 3, 5).is_err());
        assert_eq!(
            tap_chunk_rows(tap_pad_elements(1, 7, 3, 5)?, 1, 7, 3, 5)?,
            5
        );
        assert_eq!(
            tap_chunk_rows(tap_pad_elements(2, w, c, 1)?, 2, w, c, w / 2)?,
            1
        );
        assert_eq!(output_extent(7, 3, 2), 3);
        assert_eq!(2 / 2 + output_extent(7, 3, 2), 7 / 2 + 1);
        assert_eq!(output_extent(5, 3, 2), 2);
        assert_eq!(2 / 2 + output_extent(5, 3, 2), 5 / 2 + 1);
        assert_eq!(output_extent(2, 3, 2), 1);
        assert_eq!(output_extent(1, 3, 2), 0);
        assert_eq!(output_extent(0, 3, 2), 0);
        assert_eq!(encoder_tap_reflect(-1, 7), 1);
        assert_eq!(encoder_tap_reflect(-1, 5), 1);
        assert_eq!(encoder_tap_reflect(256, 256), 254);
        assert_eq!(encoder_tap_reflect(257, 256), 253);
        assert_eq!(encoder_tap_reflect(4, 5), 4);
        assert_eq!(encoder_tap_reflect(5, 5), 3);
        let (ky, kx) = (0usize, 1usize);
        let border = (ky * (7 + 2) + kx) * 3 * std::mem::size_of::<f32>();
        assert_eq!(border % 4, 0);
        assert_eq!(border % 16, 12);
        let (h, width, channels, outputs) = (5usize, 7usize, 3usize, 4usize);
        let x: Vec<f32> = (0..h * width * channels)
            .map(|i| {
                let c = i % channels;
                let p = i / channels;
                encoder_tap_activation(p / width, p % width, c)
            })
            .collect();
        let weight: Vec<f32> = (0..outputs * channels * 9)
            .map(|i| {
                let j = i % 9;
                let oc = i / 9;
                encoder_tap_weight(j, oc / channels, oc % channels)
            })
            .collect();
        let reflected = encoder_tap_conv(&x, &weight, (h, width, channels, outputs, 1), true);
        let zeroed = encoder_tap_conv(&x, &weight, (h, width, channels, outputs, 1), false);
        assert_ne!(reflected[0].to_bits(), zeroed[0].to_bits());
        assert_ne!(reflected, zeroed);
        Ok(())
    }

    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
    fn encoder_tap_conv_matches_f64_reflect_oracle_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        let s = &device.stream;
        let runtime = std::env::temp_dir().join(format!("ff-encoder-tap-{}", std::process::id()));
        fs::create_dir(&runtime)?;
        let result = (|| {
            let blas = super::super::open_blas(
                &device,
                &ops,
                &runtime,
                Rc::new(Closure::new(false, "encoder taps".into())),
            )?;
            ensure!(
                std::sync::Arc::ptr_eq(s, blas.stream()),
                "tap stream is not the cuBLAS stream"
            );
            #[cfg(feature = "cuda")]
            let _f32_workspace = blas.bind_f32_workspace()?;
            let pad_kernel =
                cubin::module(&device.ctx, "vision_ops")?.load_function("encoder_tap_pad_f32")?;
            // Reflect and zero-pad differ only when a tap index falls outside the image.
            let mut pad_controls = 0usize;
            for (height, width, input, out, stride, one_row) in [
                (256usize, 256usize, 128usize, 128usize, 1usize, false),
                (256, 256, 128, 128, 2, false),
                (5, 7, 3, 4, 1, true),
                (2, 2, 3, 4, 2, false),
                (5, 7, 3, 4, 2, true),
            ] {
                let out_h = output_extent(height, 3, stride);
                let out_w = output_extent(width, 3, stride);
                let x: Vec<f32> = (0..height * width * input)
                    .map(|i| {
                        let c = i % input;
                        let p = i / input;
                        encoder_tap_activation(p / width, p % width, c)
                    })
                    .collect();
                let sliced: Vec<f32> = (0..out * input * 9)
                    .map(|i| {
                        let j = i % 9;
                        let oc = i / 9;
                        encoder_tap_weight(j, oc / input, oc % input)
                    })
                    .collect();
                let packed = pack_spatial_taps(&sliced, out, input, 3)?;
                let want = encoder_tap_conv(&x, &sliced, (height, width, input, out, stride), true);
                let pad_rows = if one_row { 1 } else { out_h };
                let pad_n = tap_pad_elements(stride, width, input, pad_rows)?;
                if one_row {
                    assert_eq!(tap_chunk_rows(pad_n, stride, width, input, out_h)?, 1);
                    assert!(out_h > 1);
                }
                let x_d = s.clone_htod(&x)?;
                let weight_d = s.clone_htod(&packed)?;
                let pad = s.alloc_zeros::<f32>(pad_n)?;
                let y_len = out_h * out_w * out;
                let mut y = s.alloc_zeros::<f32>(y_len)?;
                let sentinel = vec![f32::NAN; y_len];
                s.memcpy_htod(&sentinel, &mut y)?;
                s.synchronize()?;
                #[cfg(feature = "cuda")]
                s.context().synchronize()?;
                let graph = {
                    #[cfg(feature = "cuda")]
                    let _published = publish_tap_buffers(s, &x_d, &weight_d, &pad, &y);
                    super::super::capture_graph(s, false, || {
                        let (h, w) = spatial_taps(
                            (s, &blas),
                            &pad_kernel,
                            &pad,
                            &weight_d,
                            (out, input),
                            (&x_d, height, width, stride),
                            &y,
                        )?;
                        ensure!(h == out_h && w == out_w, "tap graph extent");
                        Ok(())
                    })?
                };
                graph.launch()?;
                let replayed = s.clone_dtoh(&y)?;
                s.memcpy_htod(&sentinel, &mut y)?;
                let (got_h, got_w) = spatial_taps(
                    (s, &blas),
                    &pad_kernel,
                    &pad,
                    &weight_d,
                    (out, input),
                    (&x_d, height, width, stride),
                    &y,
                )?;
                ensure!(got_h == out_h && got_w == out_w, "tap extent");
                let got = s.clone_dtoh(&y)?;
                let mut max_abs = 0f32;
                ensure!(got.len() == want.len(), "tap oracle length");
                for (a, b) in got.iter().zip(&want) {
                    ensure!(a.is_finite() && b.is_finite(), "tap non-finite");
                    max_abs = max_abs.max((a - b).abs());
                }
                ensure!(
                    max_abs <= ENCODER_TAP_MAX_ABS,
                    "tap max abs {max_abs} at {height}x{width} stride {stride}"
                );
                let zeroed =
                    encoder_tap_conv(&x, &sliced, (height, width, input, out, stride), false);
                if want
                    .iter()
                    .zip(&zeroed)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    ensure!(
                        got.iter()
                            .zip(&zeroed)
                            .any(|(a, b)| a.to_bits() != b.to_bits()),
                        "tap matched the zero-pad reference at {height}x{width} stride {stride}"
                    );
                    pad_controls += 1;
                }
                ensure!(
                    replayed.len() == got.len()
                        && replayed
                            .iter()
                            .zip(&got)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "tap graph differs at {height}x{width} stride {stride}"
                );
            }
            ensure!(pad_controls > 0, "tap zero-pad control did not run");
            Ok(())
        })();
        let cleanup = fs::remove_dir_all(&runtime);
        result?;
        cleanup?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn encoder_tap_pad_has_no_stack_or_spills() -> Result<()> {
        let cuobjdump = std::env::var_os("CUDA_HOME")
            .map(|home| std::path::Path::new(&home).join("bin/cuobjdump"))
            .filter(|path| path.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
        for &sm in cubin::arches() {
            let bytes = cubin::bytes("vision_ops", sm)
                .with_context(|| format!("vision_ops sm_{sm} missing"))?;
            let path = std::env::temp_dir().join(format!(
                "encoder-tap-pad-sm{sm}-{}.cubin",
                std::process::id()
            ));
            fs::write(&path, bytes)?;
            let resources = std::process::Command::new(&cuobjdump)
                .arg("-res-usage")
                .arg(&path)
                .output();
            let sass = std::process::Command::new(&cuobjdump)
                .arg("-sass")
                .arg(&path)
                .output();
            let _ = fs::remove_file(&path);
            let resources = resources.context("cuobjdump -res-usage")?;
            let sass = sass.context("cuobjdump -sass")?;
            ensure!(
                resources.status.success() && sass.status.success(),
                "cuobjdump sm_{sm} failed"
            );
            let usage = String::from_utf8_lossy(&resources.stdout);
            let marker = "Function encoder_tap_pad_f32:";
            let rest = usage
                .find(marker)
                .map(|start| &usage[start + marker.len()..])
                .context("encoder_tap_pad_f32 resources")?;
            let block = &rest[..rest.find("Function ").unwrap_or(rest.len())];
            let field = |name: &str| -> Result<u32> {
                block
                    .split_whitespace()
                    .find_map(|word| word.strip_prefix(name)?.parse().ok())
                    .with_context(|| format!("missing {name}"))
            };
            let (reg, stack, local) = (field("REG:")?, field("STACK:")?, field("LOCAL:")?);
            let listing = String::from_utf8_lossy(&sass.stdout);
            let smarker = "Function : encoder_tap_pad_f32\n";
            let body = listing
                .find(smarker)
                .map(|start| &listing[start + smarker.len()..])
                .context("encoder_tap_pad_f32 sass")?;
            let body = &body[..body.find("Function :").unwrap_or(body.len())];
            let spills = body
                .split_whitespace()
                .map(|word| word.trim_end_matches(';'))
                .filter(|word| {
                    *word == "STL"
                        || word.starts_with("STL.")
                        || *word == "LDL"
                        || word.starts_with("LDL.")
                })
                .count();
            println!(
                "ENCODER_TAP_PAD sm_{sm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                stack == 0 && local == 0 && spills == 0,
                "sm_{sm} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
struct VaeDownFixture {
    storage: Vec<CudaSlice<bf16>>,
    weights: VaeDownWeights,
}

#[cfg(test)]
mod vae_down_kind {
    use super::{
        VaeDownLaunch, vae_down_block_threads, vae_down_dynamic_smem, vae_down_grid,
        vae_down_launch_kind, vae_down_shape_rows, vae_down_symbol,
    };
    use crate::backend::setup::DeviceArchitecture;

    #[test]
    fn launch_kind_locks_symbol_grid_and_rejects_a_swapped_shape() {
        let cuda89 = DeviceArchitecture::Cuda(89);
        let cuda80 = DeviceArchitecture::Cuda(80);
        let cuda75 = DeviceArchitecture::Cuda(75);
        let cuda120 = DeviceArchitecture::Cuda(120);
        let hip = DeviceArchitecture::Hip("gfx1100".to_string());
        let tpu = DeviceArchitecture::Tpu("v4".to_string());
        assert_eq!(
            vae_down_launch_kind(&cuda89, 2048, 8192),
            VaeDownLaunch::Sm80Video
        );
        assert_eq!(
            vae_down_launch_kind(&cuda80, 1024, 4096),
            VaeDownLaunch::Sm80Image
        );
        assert_eq!(
            vae_down_launch_kind(&cuda120, 2048, 8192),
            VaeDownLaunch::Sm80Video
        );
        assert_eq!(
            vae_down_launch_kind(&cuda120, 1024, 4096),
            VaeDownLaunch::Sm80Image
        );
        assert_eq!(
            vae_down_launch_kind(&cuda75, 2048, 8192),
            VaeDownLaunch::Sm75Video
        );
        assert_eq!(
            vae_down_launch_kind(&cuda75, 1024, 4096),
            VaeDownLaunch::Sm75Image
        );
        assert_eq!(
            vae_down_launch_kind(&cuda75, 2048, 4096),
            VaeDownLaunch::Off
        );
        assert_eq!(
            vae_down_launch_kind(&cuda75, 1024, 8192),
            VaeDownLaunch::Off
        );
        assert_eq!(
            vae_down_launch_kind(&DeviceArchitecture::Cuda(70), 2048, 8192),
            VaeDownLaunch::Off
        );
        assert_eq!(
            vae_down_launch_kind(&DeviceArchitecture::Cuda(79), 2048, 8192),
            VaeDownLaunch::Off
        );
        assert_eq!(vae_down_launch_kind(&hip, 2048, 8192), VaeDownLaunch::Off);
        assert_eq!(vae_down_launch_kind(&hip, 1024, 4096), VaeDownLaunch::Off);
        assert_eq!(
            vae_down_launch_kind(&cuda89, 2048, 4096),
            VaeDownLaunch::Off
        );
        assert_eq!(vae_down_launch_kind(&hip, 1024, 8192), VaeDownLaunch::Off);
        assert_eq!(vae_down_launch_kind(&tpu, 2048, 8192), VaeDownLaunch::Off);
        assert_eq!(vae_down_launch_kind(&tpu, 1024, 4096), VaeDownLaunch::Off);
        assert_eq!(
            vae_down_symbol(VaeDownLaunch::Sm80Video),
            Some("vae_swiglu_down")
        );
        assert_eq!(
            vae_down_symbol(VaeDownLaunch::Sm80Image),
            Some("vae_swiglu_down_image")
        );
        assert_eq!(
            vae_down_symbol(VaeDownLaunch::Sm75Video),
            Some("vae_swiglu_down_f16")
        );
        assert_eq!(
            vae_down_symbol(VaeDownLaunch::Sm75Image),
            Some("vae_swiglu_down_image_f16")
        );
        assert_eq!(vae_down_symbol(VaeDownLaunch::Off), None);
        assert_eq!(vae_down_dynamic_smem(VaeDownLaunch::Sm80Video), 98_304);
        assert_eq!(vae_down_dynamic_smem(VaeDownLaunch::Sm80Image), 98_304);
        assert_eq!(vae_down_dynamic_smem(VaeDownLaunch::Sm75Video), 32_768);
        assert_eq!(vae_down_dynamic_smem(VaeDownLaunch::Sm75Image), 32_768);
        assert_eq!(vae_down_dynamic_smem(VaeDownLaunch::Off), 0);
        assert_eq!(vae_down_block_threads(VaeDownLaunch::Sm80Video), 256);
        assert_eq!(vae_down_block_threads(VaeDownLaunch::Sm80Image), 256);
        assert_eq!(vae_down_block_threads(VaeDownLaunch::Sm75Video), 256);
        assert_eq!(vae_down_block_threads(VaeDownLaunch::Sm75Image), 256);
        assert_eq!(vae_down_block_threads(VaeDownLaunch::Off), 256);
        assert_eq!(
            vae_down_grid(VaeDownLaunch::Sm80Video, 1797).expect("grid"),
            (29, 16, 1)
        );
        assert_eq!(
            vae_down_grid(VaeDownLaunch::Sm75Video, 1797).expect("grid"),
            (29, 16, 1)
        );
        assert_eq!(
            vae_down_grid(VaeDownLaunch::Sm80Image, 261).expect("grid"),
            (5, 8, 1)
        );
        assert_eq!(
            vae_down_grid(VaeDownLaunch::Sm75Image, 261).expect("grid"),
            (5, 8, 1)
        );
        assert_eq!(
            vae_down_grid(VaeDownLaunch::Off, 1797).expect("grid"),
            (0, 0, 0)
        );
        assert_eq!(vae_down_shape_rows(2048, 8192), (1797, 64));
        assert_eq!(vae_down_shape_rows(1024, 4096), (261, 64));
        assert_eq!(vae_down_shape_rows(2048, 4096), (0, 0));
    }
}
