use super::super::DenseTier;
use super::*;
use crate::backend::gpu::weights::SharedSlots;

#[cfg(test)]
pub(in crate::backend::gpu::models::minimax_h3) fn image_condition(
    model: &Path,
    options: &crate::models::minimax_h3::ImageRunOptions,
    prompt: &ConditionerPrompt,
) -> Result<Vec<bf16>> {
    let device = Device::new(options.device)?;
    let ops = Ops::new(&device.ctx)?;
    let mut blas = super::open_blas(
        &device,
        &ops,
        &options.runtime_dir,
        Rc::new(Closure::new(true, "MiniMax-H3-Image conditioner".into())),
    )?;
    let mut budget = H3Budget::sample(&device)?;
    condition_prompt(
        (&device, &mut blas, &mut budget),
        model,
        prompt,
        &options.runtime_dir,
    )
}

fn image_noise_draws(
    device: &Device,
    normal: &crate::backend::gpu::CudaFunction,
    seed: u64,
    count: usize,
) -> Result<Vec<f32>> {
    let draw = super::draw_normals(
        &device.stream,
        normal,
        (seed, crate::models::minimax_h3::STREAM_IMAGE_NOISE),
        count,
        256,
    )?;
    let out = device.stream.clone_dtoh(&draw)?;
    ensure!(
        out.len() == count && out.iter().all(|v| v.is_finite()),
        "non-finite image noise"
    );
    Ok(out)
}

#[derive(PartialEq)]
struct ImageShape {
    canvas: [usize; 2],
    latent: [usize; 2],
    output: [usize; 2],
    reference: Option<[usize; 2]>,
    grids: Vec<crate::media::vision_input::ImageGrid>,
    tags: Vec<u8>,
    pixels: usize,
}

impl ImageShape {
    fn check(&self, actual: &Self) -> Result<()> {
        ensure!(
            self == actual,
            "image request differs from admitted canvas {:?}, output {:?}, reference {:?}, text rows {}, and grids {:?}",
            self.canvas,
            self.output,
            self.reference,
            self.tags.len(),
            self.grids
        );
        Ok(())
    }

    fn layout(&self, spec: &ImageSpec) -> Result<ImageLayout> {
        let reference = self
            .reference
            .map(|[height, width]| {
                crate::models::minimax_h3::image_reference_latent_extent(spec, height, width)
            })
            .transpose()?;
        crate::models::minimax_h3::image_layout(
            spec,
            &self.tags,
            reference.as_slice(),
            self.latent[0],
            self.latent[1],
        )
    }
}

struct ImageInput {
    shape: ImageShape,
    prompt: ConditionerPrompt,
}

impl ImageInput {
    fn read(
        model: &Path,
        spec: &ImageSpec,
        request: &ImageRequest,
        tokenizer: (&Path, &crate::format::detok::Shared),
    ) -> Result<Self> {
        ensure!(
            !request.prompt.is_empty() && request.references.len() <= 1,
            "resident image requests require a prompt and at most one reference"
        );
        ensure!(
            request.expander.is_none(),
            "prompt expander is outside the resident workload"
        );
        let (height, width) = crate::models::minimax_h3::image_canvas(
            spec,
            request.height,
            request.width,
            request.min_generation_area,
        )?;
        let (lh, lw) = crate::models::minimax_h3::image_latent_extent(spec, height, width)?;
        let reference = request
            .references
            .first()
            .map(|reference| {
                crate::models::minimax_h3::image_vae_reference_size(
                    spec,
                    reference.image.width,
                    reference.image.height,
                )
                .map(|(width, height)| [height, width])
            })
            .transpose()?;
        let pres = crate::models::minimax_h3::image_presentation(
            model,
            spec,
            &request.prompt,
            &request.references,
            tokenizer,
        )?;
        let prompt = ConditionerPrompt {
            tokens: pres.token_ids,
            modality: pres.modality_ids,
            grids: pres.grids,
            pixels: pres.pixel_values,
        };
        Ok(Self {
            shape: ImageShape {
                canvas: [height, width],
                latent: [lh, lw],
                output: [request.height, request.width],
                reference,
                grids: prompt.grids.clone(),
                tags: pres.text_tags,
                pixels: prompt.pixels.len(),
            },
            prompt,
        })
    }
}

/// Peak host bytes held by one resident image request across sampling and decode.
fn image_request_host_bytes(
    image: &ImageSpec,
    spec: &H3Spec,
    shape: &ImageShape,
    layout: &ImageLayout,
) -> Result<usize> {
    let image_rows_bytes = layout
        .image_indices
        .len()
        .checked_mul(image.row_width())
        .and_then(|n| n.checked_mul(4))
        .context("image request rows host extent overflow")?;
    let text_bytes = layout
        .text_indices
        .len()
        .checked_mul(spec.text_dim)
        .and_then(|n| n.checked_mul(2))
        .context("image request text host extent overflow")?;
    let latent_bytes = shape.latent[0]
        .checked_mul(shape.latent[1])
        .and_then(|n| n.checked_mul(image.in_channels))
        .and_then(|n| n.checked_mul(4))
        .context("image request latent host extent overflow")?;
    let canvas_bytes = shape.canvas[0]
        .checked_mul(shape.canvas[1])
        .and_then(|n| n.checked_mul(12))
        .context("image request canvas host extent overflow")?;
    let rgb_bytes = shape.output[0]
        .checked_mul(shape.output[1])
        .and_then(|n| n.checked_mul(3))
        .context("image request rgb host extent overflow")?;
    let ref_bytes = shape.reference.map_or(Ok(0usize), |[h, w]| {
        h.checked_mul(w)
            .and_then(|n| n.checked_mul(12))
            .context("image request reference host extent overflow")
    })?;
    image_rows_bytes
        .checked_mul(2)
        .and_then(|n| n.checked_add(text_bytes))
        .and_then(|n| n.checked_add(latent_bytes))
        .and_then(|n| n.checked_add(canvas_bytes))
        .and_then(|n| n.checked_add(rgb_bytes))
        .and_then(|n| n.checked_add(ref_bytes))
        .context("image request host extent overflow")
}

pub(super) fn image_stage_floor(
    stages: [crate::generate::prefill::DenseStage<'_>; 3],
    workers: [usize; 2],
    page: usize,
    fixed: usize,
    unified: bool,
) -> Result<(usize, usize)> {
    let mapping = crate::generate::prefill::supply_mapping_bytes(stages, workers, page)?;
    let limits = (fixed, mapping, page);
    let tiers = crate::generate::prefill::stage_floors(!unified, stages, limits)?;
    let supply = if unified {
        crate::generate::prefill::pooled_supply_reserve(stages, (workers, page))?
    } else {
        0
    };
    Ok((
        mapping,
        tiers
            .checked_add(supply)
            .context("resident image pooled supply floor overflow")?,
    ))
}

pub(super) fn price_image_stages(
    stages: [crate::generate::prefill::DenseStage<'_>; 3],
    (device, host, page): (usize, usize, usize),
    rates: crate::generate::prefill::StageRates,
    workers: [usize; 2],
    unified: bool,
) -> Result<(
    crate::generate::prefill::PricedDense,
    [crate::generate::prefill::ReaderPrice; 4],
)> {
    let price = |device, host| {
        crate::generate::prefill::try_price_reader_counts(
            !unified,
            stages,
            (device, host, page),
            rates,
            0.0,
            workers,
            unified,
        )
    };
    if let Some(placed) = price(device, host)? {
        return Ok(placed);
    }
    // A fully resident tier gives a finite upper bound even when no host pages are available.
    let all_device = stages
        .iter()
        .flat_map(|stage| stage.device.iter())
        .try_fold(0usize, |sum, &bytes| {
            sum.checked_add(stored_allocation_bytes(bytes, page)?)
                .context("resident tier extent overflow")
        })?;
    let host_limited = price(device, usize::MAX)?.is_some();
    let (pool, available, mut high) = if host_limited {
        // On one pool host storage also fits inside the combined device limit.
        ("host", host, if unified { device } else { usize::MAX })
    } else {
        (
            if unified { "unified" } else { "device" },
            device,
            all_device,
        )
    };
    let mut low = available;
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        let fits = if host_limited {
            price(device, middle)?
        } else {
            price(middle, host)?
        };
        if fits.is_some() {
            high = middle;
        } else {
            low = middle;
        }
    }
    anyhow::bail!(
        "resident image admission phase=image_stages pool={pool} required={high} available={available} deficit={} bytes",
        high - available
    )
}

/// Image requests sharing one packed geometry and one set of loaded weights. A streamed stage
/// reads each disk layer once per visit of the requests given to `open`, and `render` serves
/// those requests, one each.
pub struct ImageSession {
    model: PathBuf,
    tokenizer: crate::format::detok::Shared,
    image: ImageSpec,
    spec: H3Spec,
    shape: ImageShape,
    layout: ImageLayout,
    d: Device,
    normal: crate::backend::gpu::CudaFunction,
    text: ConditionerStage,
    last: Option<condition::Conditioned>,
    reuse_text: bool,
    #[cfg(test)]
    pub(in crate::backend::gpu::models::minimax_h3) abort_after_conditioner: bool,
    dit: ImageDit,
    shared: Option<SharedSlots>,
    table: AdalnTable,
    adaln: AdalnPlan,
    schedule: ImageSchedule,
    kernels: BlockKernels,
    sample_blas: Blas,
    decode: ImageDecodeStage,
    decode_blas: Blas,
    encode: Option<(ImageEncodeStage, Blas)>,
}

#[cfg(test)]
impl ImageSession {
    pub(in crate::backend::gpu::models::minimax_h3) fn check_shared(
        &mut self,
        requests: usize,
        request_at: &impl Fn(usize) -> ImageRequest,
    ) -> Result<()> {
        let Some(pair) = &self.shared else {
            println!("H3_IMAGE_SHARED independent");
            return Ok(());
        };
        ensure!(!pair.keep_tag, "missing stale tag control");
        let text = &self.text.conditioner;
        text.tier
            .as_ref()
            .unwrap()
            .dense
            .check_shared_visits(text.forwards)?;
        ensure!(self.schedule.timesteps.len() == 6, "image DiT step count");
        self.dit
            .tier
            .as_ref()
            .unwrap()
            .dense
            .check_shared_visits(6 * requests)?;
        if requests == 8 {
            let abort = self.visit(
                "DiT",
                |s| (&mut s.shared, &mut s.dit.tier),
                |_| -> Result<()> { anyhow::bail!("interrupted visit") },
            );
            ensure!(abort.is_err(), "interrupted visit succeeded");
            let err = self
                .render(&request_at(8))
                .err()
                .context("interrupted upload was reused")?;
            ensure!(
                err.to_string()
                    .contains("shared upload pair still held by failed DiT"),
                "unexpected session error: {err}"
            );
            println!("H3_IMAGE_SHARED_ABORT rejected={err}");
        }
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn conditioner_counts(
        &self,
    ) -> Result<(usize, u64, usize)> {
        self.text.counts()
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn conditioner_tap(&self) -> Option<&[bf16]> {
        self.last.as_ref().map(|entry| entry.text.as_slice())
    }
}

impl ImageSession {
    pub fn open(
        model: &Path,
        options: &ImageRunOptions,
        requests: impl IntoIterator<Item = Result<ImageRequest>>,
    ) -> Result<Self> {
        use crate::backend::gpu::ops::common::CommonOpsRef;
        let image = ImageSpec::read(model)?;
        let dir = model.join("text_encoder");
        let tokenizer = crate::format::detok::Shared::load(&dir)?;
        let text_spec = crate::model_spec::ModelSpec::read(&dir)?;
        let image_token = text_spec
            .vision
            .as_ref()
            .context("text encoder without vision")?
            .image_token;
        let mut requests = requests.into_iter();
        let (shape, count, media) = {
            let first = requests
                .next()
                .context("resident image workload is empty")??;
            let ImageInput { shape, prompt } =
                ImageInput::read(model, &image, &first, (&dir, &tokenizer))?;
            let count = prompt.tokens.len();
            let media = if shape.reference.is_some() {
                LayerNormTower::request_bytes(
                    &text_spec,
                    &conditioner_vision_input(&prompt),
                    count,
                    false,
                )?
            } else {
                0
            };
            (shape, count, media)
        };
        let mut request_count = 1;
        for request in requests {
            let input = ImageInput::read(model, &image, &request?, (&dir, &tokenizer))?;
            shape.check(&input.shape)?;
            request_count += 1;
        }
        let spec = image.to_h3_spec();
        let schedule = ImageSchedule::published()?;
        let layout = shape.layout(&image)?;
        let plan = crate::models::minimax_h3::image_row_plan(&layout, &schedule)?;
        let adaln = AdalnPlan::from_tags(&layout.token_tags, &plan)?;
        let d = Device::new(options.device)?;
        let device_page = stored_allocation_granularity(&d)?;
        let (ops, sample) =
            Ops::with_sample_module(&d.ctx, crate::model_spec::SwigluRounding::Twice)?;
        let blas = |name: &str| {
            super::open_blas(
                &d,
                &ops,
                &options.runtime_dir,
                Rc::new(Closure::new(true, name.into())),
            )
        };
        let normal = bind_normal(&d, sample)?;
        let mut kernels = BlockKernels::new(&d)?;
        let mut decode_blas = blas("image VAE")?;
        let text_blas = blas("MiniMax-H3-Image conditioner")?;
        let mut sample_blas = blas("MiniMax-H3-Image")?;
        let encoder_blas = if shape.reference.is_some() {
            Some(blas("image VAE encoder")?)
        } else {
            None
        };
        let mut budget = H3Budget::sample(&d)?;
        let text_manifest = MappedCheckpoint::open_component(&dir, "model")?
            .minimax_h3_conditioner_manifest(&text_spec, TEXT_ENCODER_LAYER)?;
        let vision_bytes = if shape.reference.is_some() {
            MappedCheckpoint::open(&dir)?
                .manifest(&text_spec, LoadPolicy::VisionOnly)?
                .resident_bytes
        } else {
            0
        };
        budget.charge_device("vision_tower", vision_bytes)?;
        if vision_bytes != 0 {
            use crate::backend::gpu::weights::UPLOAD_CHUNK_BYTES;
            // The manifest loader holds one pageable read chunk and two pinned upload chunks.
            let mut loading = budget.clone();
            loading.charge_host(
                "vision_upload",
                3 * UPLOAD_CHUNK_BYTES
                    + crate::generate::prefill::pinned_host_overhead(2 * UPLOAD_CHUNK_BYTES),
            )?;
        }
        let entry_bytes = if request_count > 1 {
            condition::Conditioned::host_bytes(
                count,
                text_spec.hidden as usize,
                shape.grids.len(),
                shape.pixels,
            )?
        } else {
            0
        };
        let request_host_bytes = image_request_host_bytes(&image, &spec, &shape, &layout)?
            .checked_add(entry_bytes)
            .context("resident image host extent overflow")?;
        budget.charge_host("image_request_host", request_host_bytes)?;
        let (conditioner_layers, conditioner_largest) =
            Conditioner::layer_sizes(&text_manifest, TEXT_ENCODER_LAYER)?;
        let conditioner_fixed =
            Conditioner::resident_fixed_bytes(&d, &text_spec, (TEXT_ENCODER_LAYER, count))?;
        let sample_input_bytes = layout.image_indices.len() * image.row_width() * 4
            + layout.text_indices.len() * spec.text_dim * 2
            + layout.rows() * 2 * size_of::<u32>();
        let latents_bytes = shape.latent[0] * shape.latent[1] * image.in_channels * 4;
        let temporary = media.max(sample_input_bytes).max(latents_bytes);
        let (vae_dir, vae_spec, vae_manifest) = image_vae_manifest(model)?;
        let vae = vae_spec.single_frame();
        let ([decoder_layers, decoder_source], decoder_fixed, decoder_largest) =
            decoder_layer_sizes(&vae_manifest, vae.layers);
        let decoder_preload_ring =
            decoder_preload_ring_bytes(&d.info.arch, &vae_dir, &vae_manifest)?;
        let decoder_staging = *decoder_source
            .iter()
            .max()
            .context("image VAE has no decoder layers")?;
        let text = dense_supply_workers(&dir, &text_manifest, Some(&options.runtime_dir))?;
        let (disk_probe_bytes, disk, ring_workers) = (text.probe_bytes, text.rate, text.workers);
        let pcie = crate::backend::gpu::calibrate::pinned_h2d_rate(&d, Some(&options.runtime_dir))?;
        let device_fixed = stored_allocation_bytes(conditioner_fixed, device_page)?
            .checked_add(stored_allocation_bytes(decoder_fixed, device_page)?)
            .context("resident image fixed weights overflow")?;
        let transformer = model.join("transformer_diffusers");
        let manifest = MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?
            .minimax_h3_image_manifest(&image)?;
        let directories: [(&Path, &TensorManifest); 3] = [
            (&dir, &text_manifest),
            (&transformer, &manifest),
            (&vae_dir, &vae_manifest),
        ];
        let stage_rates = stage_read_rates((&options.runtime_dir, ring_workers), directories)?;
        let calibrations = stage_rates.calibrations;
        let stage_calibrations = calibration_report(directories.map(|(dir, _)| dir), calibrations);
        // The transformer's and the decoder's supplies run at their own directories' counts.
        let other_workers = [calibrations[1].workers, calibrations[2].workers];
        let rates = crate::generate::prefill::StageRates {
            pcie,
            disk: stage_rates.disk,
            readers: stage_rates.readers,
        };
        let mut encoder_load_budget = budget.clone();
        let mut encoder = match (shape.reference, encoder_blas) {
            (Some(extent), Some(blas)) => {
                ImageEncodeSetup::charge_weights(&mut budget, (&vae_dir, &vae, &vae_manifest))?;
                Some((ImageEncodeSetup::new(&vae, extent)?, blas))
            }
            (None, None) => None,
            _ => anyhow::bail!("resident image encoder handle mismatch"),
        };
        let encoder_remaining = budget.device_remaining;
        let (table_bytes, table_scratch) = AdalnTable::image_bytes(&spec, &adaln)?;
        budget.charge_device("adaln_table", table_bytes)?;
        budget.require_device(
            "adaln_table_build",
            stored_allocation_bytes(table_scratch, device_page)?,
        )?;
        let mut later = None;
        let bind_dit = ImageDit::place(
            (&d, &mut sample_blas, &mut budget),
            (&spec, &image),
            &layout,
            (&transformer, &manifest),
            // One supply serves every request of the session.
            (
                crate::generate::prefill::placement_visits(
                    schedule.timesteps.len(),
                    request_count,
                )?,
                options.low_precision_attention,
            ),
            &mut |budget, args, bind_ffn| {
                use crate::generate::prefill::DenseStage;
                use crate::generate::prefill::PricedDense;
                let fixed = device_fixed
                    .checked_add(stored_allocation_bytes(args.owned, device_page)?)
                    .context("resident image fixed weights overflow")?;
                let compute_floor =
                    attention_floor((layout.rows(), spec.heads * spec.head_dim), &d.info)?
                        + linear_floor(&spec, layout.rows(), &d.info)?;
                let dit_costs = stage_rates.dit_costs(&args.sizing.source_layers);
                let mut stages = [
                    DenseStage {
                        device: &conditioner_layers,
                        source: &conditioner_layers,
                        visits: 1,
                        load_scratch: conditioner_largest,
                        device_staging: 0,
                        fill_largest: &[],
                        fill_workers: 0,
                        resident_preload_bytes: 0,
                        compute_floor: 0.0,
                        read_cost: &[],
                    },
                    DenseStage {
                        device: &args.sizing.layers,
                        source: &args.sizing.source_layers,
                        visits: schedule.timesteps.len(),
                        load_scratch: args.sizing.largest,
                        device_staging: 0,
                        fill_largest: &args.sizing.fill_largest,
                        fill_workers: args.sizing.fill_workers,
                        resident_preload_bytes: 0,
                        compute_floor,
                        read_cost: &dit_costs,
                    },
                    DenseStage {
                        device: &decoder_layers,
                        source: &decoder_source,
                        visits: 1,
                        load_scratch: decoder_largest,
                        device_staging: decoder_staging,
                        fill_largest: &[],
                        fill_workers: 0,
                        resident_preload_bytes: decoder_preload_ring,
                        compute_floor: 0.0,
                        read_cost: &[],
                    },
                ];
                let encoder = encoder.take();
                let (encoder_work, encoder_transient) =
                    encoder.as_ref().map_or((0, 0), |(setup, _)| {
                        (setup.minimum_work(), setup.transient_bytes)
                    });
                let temporary =
                    stored_allocation_bytes(temporary.max(encoder_transient), device_page)?;
                let fixed_and_transient = fixed
                    .checked_add(temporary)
                    .context("resident image fixed and transient reserve overflow")?;
                // The supplies' mapping pages are device bytes the FFN plan, the encoder and the
                // decoder's work leave room for: they belong to the floors all three are chosen
                // within. On one pool their rings and read scratch are pool bytes and belong to
                // the same floors.
                let (supply_mapping, pending) = image_stage_floor(
                    stages,
                    other_workers,
                    device_page,
                    fixed_and_transient,
                    budget.unified_pool,
                )?;
                let decoder_floor = stored_allocation_bytes(
                    ImageDecodeStage::minimum_work(&vae, shape.canvas)?,
                    device_page,
                )?;
                let decoder_pending = pending
                    .checked_add(decoder_floor)
                    .context("resident image decoder floor overflow")?;
                let ffn_pending = decoder_pending
                    .checked_add(stored_allocation_bytes(encoder_work, device_page)?)
                    .context("resident image encoder floor overflow")?;
                let ffn = bind_ffn(budget, ffn_pending)?;
                let encode = encoder
                    .map(|(setup, blas)| -> Result<_> {
                        let bytes = setup.price_work(decoder_pending, budget)?;
                        Ok((setup, blas, bytes))
                    })
                    .transpose()?;
                let decoder_work =
                    ImageDecodeStage::price_work(&d, &vae, shape.canvas, pending, budget)?;
                let decoder_visits = decoder_work.0.count().div_ceil(decoder_work.1);
                stages[2].visits = decoder_visits;
                let device = budget.device_available_after("image_stages", fixed + temporary)?;
                let setup_host_bytes = budget.charge_setup_growth(request_host_bytes, || {
                    crate::backend::setup::host_memory(Path::new("/"))
                })?;
                let host_remaining = budget.host_remaining;
                let host = budget.host_tier_budget();
                // The placement is priced inside the device limit less the supplies' mapping pages.
                let room = device
                    .checked_sub(supply_mapping)
                    .context("resident image device room under the supplies' mapping pages")?;
                let host_room = if budget.unified_pool {
                    budget.host_remaining
                } else {
                    host
                };
                let (priced, prices) = price_image_stages(
                    stages,
                    (room, host_room, device_page),
                    rates,
                    other_workers,
                    budget.unified_pool,
                )?;
                // The supplies' mapping pages are device bytes the placement left room for: the budget
                // holds them from here, so no later charge takes that room.
                budget.charge_device_exact("image_supply_mapping", supply_mapping)?;
                let stages_device: usize = priced.device_bytes.iter().sum();
                budget.charge_device_exact(
                    "image_resident_stages",
                    fixed
                        .checked_add(stages_device)
                        .context("resident image stage device sum overflow")?,
                )?;
                budget.require_device("image_transient", temporary)?;
                let (priced_host, pinned_host, deferred_supply_scratch) =
                    priced_host_bytes(&stages, &priced)?;
                let pinned_host_overhead =
                    crate::generate::prefill::pinned_host_overhead(pinned_host);
                budget.charge_host(
                    "image_resident_stages",
                    priced_host
                        .checked_add(pinned_host_overhead)
                        .context("resident image stage host sum overflow")?,
                )?;
                let (stage_workers, priced_rates) = (priced.stage_workers, priced.rates);
                let PricedDense {
                    plans: [text, dit, decode],
                    device_bytes,
                    fill_seconds,
                    exposed_seconds,
                    decoder_resident_seconds,
                    decoder_streamed_seconds,
                    keeps_preload_ring,
                    ..
                } = priced;
                let (slot_bytes, saved) = if budget.unified_pool {
                    (0, 0)
                } else {
                    DenseStage::shared_upload(stages, &text, &dit, device_page)?
                };
                let dit_fill_bounce = args.sizing.fill_workers
                    * dit
                        .host
                        .iter()
                        .zip(&args.sizing.fill_largest)
                        .filter_map(|(&pinned, &largest)| pinned.then_some(largest))
                        .max()
                        .unwrap_or(0);
                let facts = PlacementFacts {
                    free_bytes: budget.device_remaining + budget.device_reserve,
                    total_bytes: budget.device_total,
                    owned_bytes: args.owned,
                    largest_bytes: args.sizing.largest,
                    host_available_bytes: Some(host_remaining),
                    device_budget: dit.resident_bytes + 2 * dit.slot_bytes,
                    host_budget: dit.host_bytes,
                };
                let mut plan_fields = match serde_json::json!({
                    "mode": "resident",
                    "budget": &budget,
                    "ffn": ffn.json(),
                    "canvas": shape.canvas, "packed_rows": layout.rows(),
                    "device_budget": device, "host_budget": host,
                    "request_host_bytes": request_host_bytes,
                    "pinned_host_overhead_bytes": pinned_host_overhead,
                    "deferred_supply_scratch_bytes": deferred_supply_scratch,
                    "dit_fill_bounce_bytes": dit_fill_bounce,
                    "decoder_preload_ring_bytes": if decode.resident_bytes > 0 { decoder_preload_ring } else { 0 },
                    "keeps_decoder_preload_ring": keeps_preload_ring,
                    "transient_device_bytes": temporary, "decoder_fixed_gpu_bytes": decoder_fixed,
                    "pcie_bytes_per_second": pcie, "disk_bytes_per_second": disk, "stage_read_bytes_per_second": rates.disk, "disk_probe_bytes": disk_probe_bytes, "disk_ring_workers": ring_workers,
                }) {
                    serde_json::Value::Object(map) => map,
                    _ => unreachable!(),
                };
                if let serde_json::Value::Object(extra) = serde_json::json!({
                    "reader_counts": crate::generate::prefill::READER_COUNTS, "conditioner_read_bytes_per_second": rates.readers,
                    "reader_prices": prices, "stage_workers": stage_workers,
                    "device_allocation_granularity": device_page,
                    "fill_seconds": fill_seconds, "exposed_seconds": exposed_seconds,
                    "dit_compute_floor_seconds": compute_floor,
                    "conditioner_charged_device_bytes": device_bytes[0],
                    "dit_charged_device_bytes": device_bytes[1],
                    "decoder_charged_device_bytes": device_bytes[2],
                    "decoder_resident_seconds": decoder_resident_seconds, "decoder_streamed_seconds": decoder_streamed_seconds,
                    "conditioner": &text, "dit": &dit, "decoder": &decode,
                    "dit_visits": schedule.timesteps.len(), "decoder_visits": decoder_visits,
                    "placement_inputs": placement_inputs(
                        &stages, (room, host_room, device_page), priced_rates, (0.0, stage_workers)),
                }) {
                    plan_fields.extend(extra);
                }
                // The json! literals above are at the macro's recursion limit.
                plan_fields.insert("stage_calibrations".to_owned(), stage_calibrations.clone());
                plan_fields.insert("supply_mapping_bytes".to_owned(), supply_mapping.into());
                plan_fields.insert("shared_slot_bytes".to_owned(), slot_bytes.into());
                plan_fields.insert("shared_slot_savings".to_owned(), saved.into());
                plan_fields.insert("setup_host_bytes".to_owned(), setup_host_bytes.into());
                plan_fields.insert("conditioner_entry_bytes".to_owned(), entry_bytes.into());
                eprintln!("{}", serde_json::json!({"h3_image_plan": plan_fields}));
                later = Some((
                    slot_bytes,
                    text,
                    stage_workers[0],
                    decode,
                    decoder_work,
                    encode,
                    temporary,
                    deferred_supply_scratch,
                ));
                Ok((dit, stage_workers[1], ffn, facts))
            },
        )?;
        let (
            slot_bytes,
            text_plan,
            text_workers,
            decode_plan,
            decoder_work,
            encode,
            temporary,
            deferred_supply_scratch,
        ) = later.context("resident image placement was not bound")?;
        let vision = if shape.reference.is_some() {
            let mut catalog =
                WeightCatalog::load_with_policy(&dir, &text_spec, &d, LoadPolicy::VisionOnly)?;
            ensure!(
                catalog.bytes == vision_bytes,
                "vision tower allocated {} bytes, admitted {vision_bytes}",
                catalog.bytes
            );
            let tower = LayerNormTower::from_catalog(
                &text_spec,
                &mut catalog,
                &d,
                CommonOpsRef::new(&d.ctx)?,
            )?;
            ensure!(
                catalog.tensors.is_empty(),
                "vision binding left unloaded owners"
            );
            d.finish_upload()?;
            Some(tower)
        } else {
            None
        };
        let encoder = encode
            .map(|(setup, blas, bytes)| -> Result<_> {
                let weights = ImageEncodeSetup::load_weights(
                    &d,
                    (&vae_dir, &vae, &vae_manifest),
                    &mut encoder_load_budget,
                )?;
                ensure!(
                    encoder_load_budget.device_remaining == encoder_remaining,
                    "encoder weight charge differs from admission"
                );
                Ok((setup, blas, bytes, weights))
            })
            .transpose()?;
        let table =
            AdalnTable::build(&d, &mut sample_blas, &transformer, &manifest, &spec, &adaln)?;
        ensure!(
            table.device_bytes() == table_bytes,
            "AdaLN table allocated {} bytes, admitted {table_bytes}",
            table.device_bytes()
        );
        let mut shared = SharedSlots::new(&d, slot_bytes)?;
        let mut dit = bind_dit(&d, &mut sample_blas, &mut budget, shared.as_mut())?;
        if let Some(pair) = &mut shared {
            pair.park(&mut dit.tier.as_mut().context("shared DiT tier missing")?.dense)?;
        }
        let encode = encoder
            .map(|(setup, blas, bytes, weights)| -> Result<_> {
                Ok((setup.bind(&d, weights, bytes)?, blas))
            })
            .transpose()?;
        let decoder_visits = decoder_work.0.count().div_ceil(decoder_work.1);
        let decoder_work = ImageDecodeStage::allocate_work(&d, &vae, shape.canvas, decoder_work)?;
        ensure!(
            decoder_work.visits() == decoder_visits,
            "decoder visit count differs from admission"
        );
        let mut conditioner = Conditioner::with_plan(
            (&d, &mut budget),
            &text_spec,
            (TEXT_ENCODER_LAYER, count, temporary),
            Source::new(&dir, &text_manifest, d.info.arch.fp16_stored_half()),
            (Placement::Derived, Some((text_plan, text_workers))),
            (request_count, shared.as_mut()),
            ring_workers,
        )?;
        if let Some(pair) = &mut shared {
            pair.park(
                &mut conditioner
                    .tier
                    .as_mut()
                    .context("shared conditioner tier missing")?
                    .dense,
            )?;
        }
        conditioner.prepare(&text_blas, count)?;
        let decode = ImageDecodeStage::bind(
            &d,
            &mut decode_blas,
            (&vae_dir, &vae, &vae_manifest),
            decoder_work,
            decode_plan,
            &budget,
        )?;
        if options.low_precision_attention {
            super::bind_low_precision(&d, &mut kernels, &mut dit.work, &mut dit.text_work, &spec)?;
        }
        d.finish_upload()?;
        let (free, _, _) = d.pool_memory()?;
        let required_device = budget
            .device_reserve
            .checked_add(temporary)
            .context("resident image device reserve overflow")?;
        ensure!(
            free >= required_device,
            "resident image setup needs {required_device} free device bytes for transient work and reserve, found {free}"
        );
        let host_free = budget.host_available_after_bind(free)?;
        let required_host = budget
            .host_reserve
            .checked_add(request_host_bytes)
            .context("resident image host reserve overflow")?;
        ensure!(
            host_free >= required_host,
            "resident image setup needs {required_host} available host bytes for request work and reserve, found {host_free}"
        );
        let steady_host = host_free.saturating_add(super::live_fill_bounce_bytes());
        let steady_required = required_host
            .checked_add(deferred_supply_scratch)
            .context("resident image steady host reserve overflow")?;
        ensure!(
            steady_host >= steady_required,
            "resident image steady state needs {steady_required} host bytes (reserve + request + {deferred_supply_scratch} deferred supply scratch), found {steady_host} (live_free={host_free})"
        );
        if budget.unified_pool {
            admit_pool(
                (free, steady_host),
                (required_device, request_host_bytes, deferred_supply_scratch),
                "image",
            )?;
        }
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_image_headroom": {
                    "host_free": host_free, "steady_host": steady_host, "steady_required": steady_required,
                }})
            );
        }
        let text = ConditionerStage {
            dir,
            spec: text_spec,
            manifest: text_manifest,
            vision,
            conditioner,
            blas: text_blas,
            image_token,
        };
        Ok(Self {
            model: model.to_path_buf(),
            tokenizer,
            image,
            spec,
            shape,
            layout,
            d,
            normal,
            text,
            last: None,
            reuse_text: request_count > 1,
            #[cfg(test)]
            abort_after_conditioner: false,
            dit,
            shared,
            table,
            adaln,
            schedule,
            kernels,
            sample_blas,
            decode,
            decode_blas,
            encode,
        })
    }

    fn visit<T>(
        &mut self,
        stage: &'static str,
        select: fn(&mut Self) -> (&mut Option<SharedSlots>, &mut Option<DenseTier>),
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let (slots, tier) = select(self);
        if let Some(pair) = slots {
            pair.enter(
                stage,
                &mut tier.as_mut().context("shared tier missing")?.dense,
            )?;
        }
        let value = run(self)?;
        let (slots, tier) = select(self);
        if let Some(pair) = slots {
            pair.park(&mut tier.as_mut().context("shared tier missing")?.dense)?;
        }
        Ok(value)
    }

    pub fn render(&mut self, request: &ImageRequest) -> Result<ImageLatents> {
        let stamp = || crate::backend::diagnostics_enabled().then(std::time::Instant::now);
        let start = stamp();
        if let Some(stage) = self.shared.as_ref().and_then(|pair| pair.active) {
            anyhow::bail!("shared upload pair still held by failed {stage} visit");
        }
        let mut entry = self.last.take();
        let take_time = start.map(|t| t.elapsed());
        let input = ImageInput::read(
            &self.model,
            &self.image,
            request,
            (&self.model.join("text_encoder"), &self.tokenizer),
        )?;
        self.shape.check(&input.shape)?;
        let (image, text) = image_render(
            request,
            &self.image.clone(),
            None,
            ImageStages::Resident(self, Some(input.prompt), &mut entry),
        )?;
        if self.reuse_text {
            let store = stamp();
            let mut entry = entry.context("missing image conditioner entry")?;
            entry.text = text;
            self.last = Some(entry);
            if let (Some(take), Some(store)) = (take_time, store) {
                let move_ns = (take + store.elapsed()).as_nanos();
                eprintln!(
                    "{}",
                    serde_json::json!({"h3_conditioner_entry": {"move_ns": move_ns}})
                );
            }
        }
        Ok(image)
    }
}

enum ImageStages<'a> {
    Single {
        model: &'a Path,
        options: &'a ImageRunOptions,
        prompt: String,
        device: Box<Device>,
        normal: crate::backend::gpu::CudaFunction,
        blas: Box<Blas>,
        budget: H3Budget,
    },
    Resident(
        &'a mut ImageSession,
        Option<ConditionerPrompt>,
        &'a mut Option<condition::Conditioned>,
    ),
}

impl ImageStages<'_> {
    /// A resident session charged `image_request_host_bytes` at open.
    fn charge_request_host(&mut self, live: &[usize]) -> Result<()> {
        if let Self::Single { budget, .. } = self {
            charge_request_host(budget, "image_request_host", live)?;
        }
        Ok(())
    }

    fn noise(&self, seed: u64, count: usize) -> Result<Vec<f32>> {
        match self {
            Self::Single { device, normal, .. } => image_noise_draws(device, normal, seed, count),
            Self::Resident(session, ..) => {
                image_noise_draws(&session.d, &session.normal, seed, count)
            }
        }
    }

    fn encode(
        &mut self,
        extent: [usize; 2],
        rgb: &[f32],
        epsilon: &[f32],
    ) -> Result<(Vec<f32>, [usize; 2])> {
        match self {
            Self::Single {
                model,
                device,
                blas,
                budget,
                ..
            } => {
                let ws_before = blas.workspace_bytes();
                let mut stage_budget = budget.clone();
                let out = image_encode_with_device(
                    (device.as_ref(), blas.as_ref(), &mut stage_budget),
                    model,
                    extent,
                    rgb,
                    epsilon,
                )?;
                budget.charge_device(
                    "image_encode_blas_workspace",
                    blas.workspace_bytes().saturating_sub(ws_before),
                )?;
                Ok(out)
            }
            Self::Resident(session, ..) => {
                let (stage, blas) = session
                    .encode
                    .as_mut()
                    .context("resident image encoder not admitted")?;
                stage.run(&session.d, blas, extent, rgb, epsilon)
            }
        }
    }

    fn condition(
        &mut self,
        spec: &ImageSpec,
        request: &ImageRequest,
        reference_extents: &[(usize, usize)],
        [lh, lw]: [usize; 2],
    ) -> Result<(ImageLayout, Vec<bf16>)> {
        let (layout, text) = match self {
            Self::Single {
                model,
                options,
                prompt,
                device,
                blas,
                budget,
                ..
            } => {
                let encoder = model.join("text_encoder");
                let tokenizer = crate::format::detok::Shared::load(&encoder)?;
                let pres = crate::models::minimax_h3::image_presentation(
                    model,
                    spec,
                    prompt,
                    &request.references,
                    (&encoder, &tokenizer),
                )?;
                let layout = crate::models::minimax_h3::image_layout(
                    spec,
                    &pres.text_tags,
                    reference_extents,
                    lh,
                    lw,
                )?;
                ensure!(
                    pres.token_ids.len() == pres.text_tags.len()
                        && pres.token_ids.len() == layout.text_indices.len(),
                    "image presentation rows"
                );
                let prompt = ConditionerPrompt {
                    tokens: pres.token_ids,
                    modality: pres.modality_ids,
                    grids: pres.grids,
                    pixels: pres.pixel_values,
                };
                let ws_before = blas.workspace_bytes();
                let mut stage_budget = budget.clone();
                let text = condition_prompt(
                    (device.as_ref(), blas.as_mut(), &mut stage_budget),
                    model,
                    &prompt,
                    &options.runtime_dir,
                )?;
                budget.charge_device(
                    "image_condition_blas_workspace",
                    blas.workspace_bytes().saturating_sub(ws_before),
                )?;
                (layout, text)
            }
            Self::Resident(session, input, entry) => {
                #[cfg(test)]
                {
                    let (reads, ready) = session
                        .text
                        .conditioner
                        .tier
                        .as_ref()
                        .map_or(Ok((0, 0)), |tier| tier.dense.read_counts())?;
                    println!("H3_IMAGE_CONDITIONER_LOOKUP reads={reads} ready_bytes={ready}");
                }
                let prompt = input.take().context("missing image conditioner prompt")?;
                let previous = entry.take();
                #[cfg(test)]
                if session.abort_after_conditioner
                    && let Some(pair) = &mut session.shared
                {
                    pair.keep_tag = true;
                }
                let mut next = session
                    .visit(
                        "conditioner",
                        |s| (&mut s.shared, &mut s.text.conditioner.tier),
                        |s| s.text.condition_last(&s.d, prompt, previous),
                    )
                    .context("resident image conditioner visit")?;
                #[cfg(test)]
                if std::mem::take(&mut session.abort_after_conditioner) {
                    anyhow::bail!("planted abort after image conditioner");
                }
                let text = std::mem::take(&mut next.text);
                **entry = Some(next);
                (session.layout.clone(), text)
            }
        };
        ensure!(
            text.len() == layout.text_indices.len() * spec.text_dim,
            "conditioner row width"
        );
        Ok((layout, text))
    }

    fn sample(&mut self, layout: &ImageLayout, rows: &[f32], text: &[bf16]) -> Result<Vec<f32>> {
        match self {
            Self::Single {
                model,
                options,
                device,
                blas,
                budget,
                ..
            } => {
                let ws_before = blas.workspace_bytes();
                let mut stage_budget = budget.clone();
                let out = image_sample_with_device(
                    (device.as_ref(), blas.as_mut(), &mut stage_budget),
                    model,
                    layout,
                    (rows, text),
                    (None, None),
                    options.low_precision_attention,
                )?;
                budget.charge_device(
                    "image_sample_blas_workspace",
                    blas.workspace_bytes().saturating_sub(ws_before),
                )?;
                Ok(out)
            }
            Self::Resident(session, ..) => session
                .visit(
                    "DiT",
                    |s| (&mut s.shared, &mut s.dit.tier),
                    |session| {
                        let context = BlockContext {
                            s: &session.d.stream,
                            blas: &session.sample_blas,
                            kernels: &session.kernels,
                            spec: &session.spec,
                            lora_scale: 1.0,
                        };
                        session.dit.sample_host(
                            &context,
                            (&session.table, &session.adaln),
                            &session.schedule,
                            (rows, text),
                            (None, None),
                        )
                    },
                )
                .context("resident image DiT visit"),
        }
    }

    fn decode(&mut self, extent: [usize; 2], values: &[f32]) -> Result<Vec<f32>> {
        match self {
            Self::Single {
                model,
                device,
                blas,
                budget,
                ..
            } => {
                let mut stage_budget = budget.clone();
                image_decode_with_device(
                    (device.as_ref(), blas.as_mut(), &mut stage_budget),
                    model,
                    extent,
                    values,
                )
            }
            Self::Resident(session, ..) => {
                session.decode.run(&session.d, &session.decode_blas, values)
            }
        }
    }
}

/// Normalised generated latent and the finished RGB8. One Philox draw on `STREAM_IMAGE_NOISE` is each
/// reference's posterior epsilon, the generated rows, then each reference's mix. `image_encode` returns before
/// the conditioner loads, and `image_sample` returns before `image_decode` loads the decoder. Reference rows are
/// `KEYFRAME_NOISE_AUG * latent + (1 - KEYFRAME_NOISE_AUG) * mix` on the cropped encoder latent. `rgb` is clamp,
/// truncation toward zero, then Lanczos-3 of the decoder canvas.
pub fn image_latents(
    model: &Path,
    options: &crate::models::minimax_h3::ImageRunOptions,
    request: &crate::models::minimax_h3::ImageRequest,
) -> Result<crate::models::minimax_h3::ImageLatents> {
    Ok(image_pass(model, options, request, None)?.0)
}

/// Production stages of [`image_latents`]. `supplied` is that Philox buffer when present. The second value is the conditioner.
pub(crate) fn image_pass(
    model: &Path,
    options: &crate::models::minimax_h3::ImageRunOptions,
    request: &crate::models::minimax_h3::ImageRequest,
    supplied: Option<&[f32]>,
) -> Result<(crate::models::minimax_h3::ImageLatents, Vec<bf16>)> {
    ensure!(!request.prompt.is_empty(), "image prompt is empty");
    let prompt = match &request.expander {
        Some(dir) => expand_prompt(dir, &request.prompt, options)?,
        None => request.prompt.clone(),
    };
    let spec = ImageSpec::read(model)?;
    let device = Device::new(options.device)?;
    let (ops, sample) =
        Ops::with_sample_module(&device.ctx, crate::model_spec::SwigluRounding::Twice)?;
    let normal = bind_normal(&device, sample)?;
    let blas = super::open_blas(
        &device,
        &ops,
        &options.runtime_dir,
        Rc::new(Closure::new(true, "MiniMax-H3-Image".into())),
    )?;
    let budget = H3Budget::sample(&device)?;
    image_render(
        request,
        &spec,
        supplied,
        ImageStages::Single {
            model,
            options,
            prompt,
            device: Box::new(device),
            normal,
            blas: Box::new(blas),
            budget,
        },
    )
}

fn image_render(
    request: &ImageRequest,
    spec: &ImageSpec,
    supplied: Option<&[f32]>,
    mut stages: ImageStages<'_>,
) -> Result<(ImageLatents, Vec<bf16>)> {
    let (canvas_h, canvas_w) = crate::models::minimax_h3::image_canvas(
        spec,
        request.height,
        request.width,
        request.min_generation_area,
    )?;
    let (latent_h, latent_w) =
        crate::models::minimax_h3::image_latent_extent(spec, canvas_h, canvas_w)?;
    let width = spec.row_width();
    let mut prepared = Vec::with_capacity(request.references.len());
    let mut noise_count = 0usize;
    for reference in &request.references {
        let pref = crate::models::minimax_h3::image_reference_vae_input(spec, &reference.image)?;
        noise_count = noise_count
            .checked_add(pref.posterior)
            .context("image noise count overflows")?;
        prepared.push(pref);
    }
    let generated_rows = (latent_h / spec.patch[1]) * (latent_w / spec.patch[2]);
    let generated_at = noise_count;
    noise_count = noise_count
        .checked_add(generated_rows * width)
        .context("image noise count overflows")?;
    let mix_at = noise_count;
    for pref in &prepared {
        noise_count = noise_count
            .checked_add(pref.cropped)
            .context("image noise count overflows")?;
    }
    let noise = match supplied {
        Some(values) => {
            ensure!(
                values.len() == noise_count && values.iter().all(|value| value.is_finite()),
                "image noise extent"
            );
            values.to_vec()
        }
        None => stages.noise(request.seed, noise_count)?,
    };
    let mut cursor = 0usize;
    let mut reference_rows = Vec::new();
    let mut reference_extents = Vec::with_capacity(prepared.len());
    let mut encoded = Vec::with_capacity(prepared.len());
    for pref in &prepared {
        let epsilon = &noise[cursor..cursor + pref.posterior];
        cursor += pref.posterior;
        let (latent, shape) = stages.encode(pref.extent, &pref.rgb_f32, epsilon)?;
        let [lat_h, lat_w] = pref.latent_extent;
        ensure!(
            shape == [lat_h, lat_w] && latent.len() == pref.cropped,
            "reference latent extent"
        );
        encoded.push(latent);
        reference_extents.push((lat_h, lat_w));
    }
    ensure!(cursor == generated_at, "posterior draw extent");
    let mut mix_cursor = mix_at;
    for (latent, pref) in encoded.iter().zip(&prepared) {
        let mix = &noise[mix_cursor..mix_cursor + pref.cropped];
        mix_cursor += pref.cropped;
        reference_rows.extend(
            crate::models::minimax_h3::mix_and_patchify_reference_latent(
                spec,
                latent,
                mix,
                pref.latent_extent,
            )?,
        );
    }
    ensure!(mix_cursor == noise.len(), "mix draw extent");
    stages.charge_request_host(&[
        std::mem::size_of_val(noise.as_slice()),
        prepared
            .iter()
            .map(|pref| std::mem::size_of_val(pref.rgb_f32.as_slice()))
            .sum(),
        encoded
            .iter()
            .map(|latent| std::mem::size_of_val(latent.as_slice()))
            .sum(),
        std::mem::size_of_val(reference_rows.as_slice()),
    ])?;
    let (layout, text) =
        stages.condition(spec, request, &reference_extents, [latent_h, latent_w])?;
    let generated = &noise[generated_at..mix_at];
    ensure!(
        reference_rows.len() == layout.reference_rows * width,
        "reference row count"
    );
    let mut rows = reference_rows.clone();
    rows.extend_from_slice(generated);
    stages.charge_request_host(&[
        std::mem::size_of_val(rows.as_slice()),
        std::mem::size_of_val(text.as_slice()),
    ])?;
    let sampled = stages.sample(&layout, &rows, &text)?;
    let prefix = layout.reference_rows * width;
    ensure!(
        sampled.len() == rows.len() && sampled[..prefix] == reference_rows[..],
        "sample moved a reference row"
    );
    let values = crate::models::minimax_h3::unpatchify_latents(
        &sampled[prefix..],
        (spec.in_channels, 1, latent_h, latent_w),
        spec.patch,
    );
    ensure!(
        values.len() == spec.in_channels * latent_h * latent_w,
        "unpatchified latent extent"
    );
    let canvas = stages.decode([latent_h, latent_w], &values)?;
    let rgb = crate::models::minimax_h3::image_rgb8(
        &canvas,
        [canvas_h, canvas_w],
        [request.height, request.width],
    )?;
    Ok((
        crate::models::minimax_h3::ImageLatents {
            channels: spec.in_channels,
            height: latent_h,
            width: latent_w,
            values,
            canvas_height: canvas_h,
            canvas_width: canvas_w,
            rgb,
        },
        text,
    ))
}
