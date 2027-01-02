use super::*;

pub(in crate::backend::gpu::models::minimax_h3) struct ImageWork {
    pub(super) core: TileWork,
    pub(super) tiles: VaeTiles,
    canvas: [usize; 2],
    grid: CudaSlice<u32>,
    raw: CudaSlice<bf16>,
    planar: CudaSlice<bf16>,
    pub(super) rgb: CudaSlice<f32>,
}

impl ImageWork {
    pub(in crate::backend::gpu::models::minimax_h3) fn visits(&self) -> usize {
        self.tiles.count().div_ceil(self.core.batch)
    }
}

#[cfg(test)]
pub(super) enum DecoderRows<'a> {
    Bf16(&'a CudaSlice<bf16>),
    F32(&'a CudaSlice<f32>),
}

#[cfg(test)]
pub(super) type ImageRows<'a> = (DecoderRows<'a>, usize, usize, usize);

pub(super) struct ImageDecoder {
    pub(super) core: VideoDecoder,
    latent_affine: (CudaSlice<f32>, CudaSlice<f32>),
    pixel_affine: (CudaSlice<f32>, CudaSlice<f32>),
    gather: CudaFunction,
    pixels: CudaFunction,
}

impl ImageDecoder {
    pub(super) fn new(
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

    pub(super) fn work_size(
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

    pub(super) fn batch(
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

    pub(super) fn work(
        &self,
        device: &Device,
        canvas: [usize; 2],
        budget: usize,
    ) -> Result<ImageWork> {
        Self::work_for(device, &self.core.spec, canvas, budget)
    }

    fn work_for(
        device: &Device,
        spec: &VaeSpec,
        canvas: [usize; 2],
        budget: usize,
    ) -> Result<ImageWork> {
        let (tiles, batch, bytes) = Self::work_shape(device, spec, canvas, budget)?;
        Self::allocate_work(device, spec, canvas, (tiles, batch, bytes))
    }

    fn work_shape(
        device: &Device,
        spec: &VaeSpec,
        canvas: [usize; 2],
        budget: usize,
    ) -> Result<(VaeTiles, usize, usize)> {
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
        let grid_limit = crate::backend::gpu::max_grid_dim(&device.ctx)?[0] as usize;
        let (batch, bytes) = Self::batch(spec, &tiles, canvas, budget, grid_limit)?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"image_vae_plan":{
                    "canvas":canvas,"tiles":tiles.count(),"tokens":tiles.height / spec.spatial_ratio * (tiles.width / spec.spatial_ratio) + spec.registers + 1,
                    "linear_batch":batch,"attention_batch":batch,"bytes":bytes,"workspace_budget":budget
                }})
            );
        }
        Ok((tiles, batch, bytes))
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn allocate_work(
        device: &Device,
        spec: &VaeSpec,
        canvas: [usize; 2],
        (tiles, batch, bytes): (VaeTiles, usize, usize),
    ) -> Result<ImageWork> {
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
            core: TileWork::with_output(
                s,
                spec,
                tile,
                (batch, tiles.count()),
                (2, 0),
                super::TilePad::NONE,
            )?,
            grid: s.clone_htod(&grid)?,
            raw: unsafe { s.alloc(raw)? },
            planar: unsafe { s.alloc(pixels)? },
            rgb: unsafe { s.alloc(pixels)? },
            tiles,
            canvas,
        };
        let actual = work.device_bytes();
        ensure!(
            actual == bytes,
            "image VAE workspace allocation {actual}/{bytes}"
        );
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

    pub(super) fn launch(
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
pub(super) const DECODER_RESIDENT_BLOCK_WEIGHT: &str = "norm1.weight";

pub(super) fn decoder_layer_names(manifest: &TensorManifest, depth: usize) -> Vec<Vec<String>> {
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

pub(in crate::backend::gpu::models::minimax_h3) fn decoder_layer_sizes(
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
pub(in crate::backend::gpu::models::minimax_h3) fn decoder_preload_ring_bytes(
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

pub(in crate::backend::gpu::models::minimax_h3) struct ImageDecodeStage {
    decoder: ImageDecoder,
    work: ImageWork,
}

impl ImageWork {
    pub(in crate::backend::gpu::models::minimax_h3) fn device_bytes(&self) -> usize {
        self.core.allocated_bytes()
            + 4 * (self.grid.len() + self.rgb.len())
            + 2 * (self.raw.len() + self.planar.len())
    }
}

impl ImageDecodeStage {
    pub(in crate::backend::gpu::models::minimax_h3) fn minimum_work(
        spec: &VaeSpec,
        canvas: [usize; 2],
    ) -> Result<usize> {
        let tiles = VaeTiles::released(spec, canvas[0], canvas[1])?;
        ImageDecoder::work_size(spec, &tiles, canvas, 1)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn price_work(
        device: &Device,
        spec: &VaeSpec,
        canvas: [usize; 2],
        later: usize,
        budget: &mut super::H3Budget,
    ) -> Result<(VaeTiles, usize, usize)> {
        let room = budget.device_available_after("image_vae_workspace", later)?;
        let room = room - room % budget.device_granularity;
        let plan = ImageDecoder::work_shape(device, spec, canvas, room)?;
        budget.charge_device("image_vae_workspace", plan.2)?;
        Ok(plan)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn allocate_work(
        device: &Device,
        spec: &VaeSpec,
        canvas: [usize; 2],
        plan: (VaeTiles, usize, usize),
    ) -> Result<ImageWork> {
        ImageDecoder::allocate_work(device, spec, canvas, plan)
    }

    #[cfg(test)]
    pub(in crate::backend::gpu::models::minimax_h3) fn prepare_work(
        device: &Device,
        spec: &VaeSpec,
        canvas: [usize; 2],
        later: usize,
        budget: &mut super::H3Budget,
    ) -> Result<ImageWork> {
        let plan = Self::price_work(device, spec, canvas, later, budget)?;
        Self::allocate_work(device, spec, canvas, plan)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn bind(
        device: &Device,
        blas: &mut Blas,
        (dir, spec, manifest): (&Path, &VaeSpec, &TensorManifest),
        work: ImageWork,
        plan: crate::generate::prefill::DensePlacement,
        budget: &super::H3Budget,
    ) -> Result<Self> {
        let loader = DecoderWeightLoad::with_plan(
            "image-vae",
            device,
            spec,
            dir,
            manifest,
            (plan, budget, blas.runtime()),
            &mut None,
        )?;
        let decoder = ImageDecoder::from_weights(device, spec, loader)?;
        decoder.core.bind(blas, &work.core)?;
        Ok(Self { decoder, work })
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn run(
        &mut self,
        device: &Device,
        blas: &Blas,
        latent: &[f32],
    ) -> Result<Vec<f32>> {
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

pub(in crate::backend::gpu::models::minimax_h3) fn image_vae_manifest(
    model: &Path,
) -> Result<(
    std::path::PathBuf,
    crate::models::minimax_h3::ImageVaeSpec,
    TensorManifest,
)> {
    let component = model.join("vae_diffusers");
    let config = component.join("config.json");
    let spec = crate::models::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
        &std::fs::read(&config).with_context(|| format!("read {}", config.display()))?,
    )?)?;
    let checkpoint = crate::format::checkpoint::MappedCheckpoint::open_component(
        &component,
        "diffusion_pytorch_model",
    )?;
    let manifest = checkpoint.minimax_h3_image_vae_manifest(&spec)?;
    Ok((component, spec, manifest))
}

pub(in crate::backend::gpu::models::minimax_h3) struct ImageEncodeStage {
    encoder: KeyframeEncoder,
    work: EncodeWork,
    tiles: VaeTiles,
    extent: [usize; 2],
    cache_enabled: bool,
    cache: Option<(Vec<u8>, Vec<f32>)>,
    #[cfg(test)]
    pub(in crate::backend::gpu::models::minimax_h3) encodes: usize,
}

pub(in crate::backend::gpu::models::minimax_h3) struct ImageEncodeSetup {
    tiles: VaeTiles,
    extent: [usize; 2],
    sizing: (usize, [usize; 2]),
    pub(in crate::backend::gpu::models::minimax_h3) transient_bytes: usize,
}

impl ImageEncodeSetup {
    pub(in crate::backend::gpu::models::minimax_h3) fn charge_weights(
        budget: &mut super::H3Budget,
        (dir, spec, manifest): (&Path, &VaeSpec, &TensorManifest),
    ) -> Result<usize> {
        let names = KeyframeEncoder::weight_names(manifest);
        let retained = KeyframeEncoder::charge_weights(budget, manifest, &names, spec)?;
        let alignment = crate::experts::disk::directory_alignment(dir)?;
        let mut staging = 0;
        let mut full = 0;
        for name in names {
            let entry = &manifest.entries[&name];
            staging = staging.max(crate::experts::disk::DiskReader::aligned_staging_bytes(
                entry.file_offset(&name, 0, entry.bytes)?,
                u64::try_from(entry.bytes)?,
                alignment,
            )?);
            if entry.shape.len() == 5 && entry.shape[2..] == [3, 3, 3] {
                full = full.max(entry.bytes);
            }
        }
        let mut loading = budget.clone();
        let host = staging
            .checked_add(full)
            .and_then(|n| n.checked_add(full / 3))
            .context("encoder host upload extent overflow")?;
        loading.charge_host("vae_encoder_weight_load", host)?;
        loading.charge_device("vae_encoder_weight_load", full)?;
        Ok(retained)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn new(
        spec: &VaeSpec,
        extent: [usize; 2],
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
        let tiles = VaeTiles::released(spec, frame[0], frame[1])?;
        let future = image_encode_future(spec, &tiles, frame, output)?;
        let transient_bytes = pixels
            .checked_add(noise)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(future))
            .context("resident image encoder transient extent overflow")?;
        let sizing = EncodeWork::sizing(spec, (tiles.height, tiles.width))?;
        Ok(Self {
            tiles,
            extent,
            sizing,
            transient_bytes,
        })
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn minimum_work(&self) -> usize {
        let (activations, [minimum_pad, _]) = self.sizing;
        4 * (5 * activations + minimum_pad)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn price_work(
        &self,
        later: usize,
        budget: &mut super::H3Budget,
    ) -> Result<usize> {
        let available = budget.device_available_after("resident_image_encoder_work", later)?;
        let available = available - available % budget.device_granularity;
        let bytes = EncodeWork::work_bytes(self.sizing, available)?;
        budget.charge_device("resident_image_encoder_work", bytes)?;
        Ok(bytes)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn load_weights(
        device: &Device,
        (dir, spec, manifest): (&Path, &VaeSpec, &TensorManifest),
        budget: &mut super::H3Budget,
    ) -> Result<KeyframeEncoder> {
        KeyframeEncoder::load(device, spec, dir, manifest, true, budget)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn bind(
        self,
        device: &Device,
        encoder: KeyframeEncoder,
        bytes: usize,
        cache_enabled: bool,
    ) -> Result<ImageEncodeStage> {
        let work = EncodeWork::allocate(
            &device.stream,
            (self.tiles.height, self.tiles.width),
            self.sizing,
            bytes,
        )?;
        ensure!(
            work.device_bytes() == bytes,
            "image encoder workspace differs from its admitted size"
        );
        Ok(ImageEncodeStage {
            encoder,
            work,
            tiles: self.tiles,
            extent: self.extent,
            cache_enabled,
            cache: None,
            #[cfg(test)]
            encodes: 0,
        })
    }
}

impl ImageEncodeStage {
    pub(in crate::backend::gpu::models::minimax_h3) fn run(
        &mut self,
        (device, blas): (&Device, &Blas),
        extent: [usize; 2],
        (rgb8, rgb): (&[u8], &[f32]),
        noise: &[f32],
    ) -> Result<(Vec<f32>, [usize; 2])> {
        ensure!(
            extent == self.extent,
            "reference extent {extent:?} differs from admitted {:?}",
            self.extent
        );
        ensure!(rgb8.len() == rgb.len(), "image VAE RGB8 extent mismatch");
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
        let noise = s.clone_htod(noise)?;
        let canvas = match self.cache.as_ref().filter(|(k, _)| k.as_slice() == rgb8) {
            Some((_, cached)) => s.clone_htod(cached)?,
            None => {
                self.cache = None;
                let pixels = s.clone_htod(rgb)?;
                #[cfg(test)]
                {
                    self.encodes += 1;
                }
                self.encoder.encode_canvas(
                    (s, blas),
                    &mut self.work,
                    &self.tiles,
                    (&pixels, extent[0], extent[1]),
                    shape.0,
                )?
            }
        };
        let [_, _, latents] = self.encoder.sample_posterior(s, &canvas, &noise, shape.0)?;
        let output = s.clone_dtoh(&latents)?;
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "image VAE encoder output is nonfinite"
        );
        if self.cache_enabled && self.cache.is_none() {
            self.cache = Some((rgb8.to_vec(), s.clone_dtoh(&canvas)?));
        }
        Ok((output, shape.1))
    }
}

/// Normalized F32 `[24, latent_h, latent_w]` to F32 `[height, width, 3]`, before clamp and quantization.
pub(in crate::backend::gpu::models::minimax_h3) fn decode_image_device(
    device: &Device,
    blas: &mut Blas,
    model: &Path,
    latent: &CudaSlice<f32>,
    extent: [usize; 2],
    budget: &mut super::H3Budget,
) -> Result<CudaSlice<f32>> {
    let component = model.join("vae_diffusers");
    let config = component.join("config.json");
    let spec = crate::models::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
        &std::fs::read(&config).with_context(|| format!("read {}", config.display()))?,
    )?)?;
    let checkpoint = crate::format::checkpoint::MappedCheckpoint::open_component(
        &component,
        "diffusion_pytorch_model",
    )?;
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
pub(in crate::backend::gpu::models::minimax_h3) fn encode_image_device(
    device: &Device,
    blas: &Blas,
    model: &Path,
    rgb: &CudaSlice<f32>,
    extent: [usize; 2],
    epsilon: &CudaSlice<f32>,
    budget: &mut super::H3Budget,
) -> Result<(CudaSlice<f32>, [usize; 2])> {
    let component = model.join("vae_diffusers");
    let published = crate::models::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
        &std::fs::read(component.join("config.json"))?,
    )?)?;
    let spec = published.single_frame();
    let shape = image_encode_shape(&spec, extent, rgb.len(), epsilon.len())?;
    let checkpoint = crate::format::checkpoint::MappedCheckpoint::open_component(
        &component,
        "diffusion_pytorch_model",
    )?;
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
    let canvas = encoder.encode_canvas(
        (&device.stream, blas),
        &mut work,
        &tiles,
        (rgb, extent[0], extent[1]),
        shape.0,
    )?;
    let [_, _, latents] = encoder.sample_posterior(&device.stream, &canvas, epsilon, shape.0)?;
    Ok((latents, shape.1))
}

pub(super) fn image_encode_shape(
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

pub(super) fn image_encode_future(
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
    let grid_limit = crate::backend::gpu::max_grid_dim(&device.ctx)?[0];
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
