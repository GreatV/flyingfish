use super::super::DenseTier;
use super::*;
use crate::backend::gpu::weights::SharedSlots;
use crate::models::minimax_h3::{IMAGE_MAX_SEQUENCE_LENGTH, TEXT_TAG};
use std::collections::BTreeMap;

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
        true,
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
pub(super) struct ImageShape {
    pub(super) canvas: [usize; 2],
    pub(super) latent: [usize; 2],
    pub(super) output: [usize; 2],
    pub(super) reference: Option<[usize; 2]>,
    pub(super) grids: Vec<crate::media::vision_input::ImageGrid>,
    pub(super) tags: Vec<u8>,
    pub(super) pixels: usize,
}

impl ImageShape {
    fn check(&self, actual: &Self) -> Result<()> {
        ensure!(
            self == actual
                || (self.reference.is_none()
                    && actual.reference.is_none()
                    && self.canvas == actual.canvas
                    && self.output == actual.output
                    && self.latent == actual.latent),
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
        if reference.is_none() {
            ensure!(
                (1..=IMAGE_MAX_SEQUENCE_LENGTH).contains(&prompt.tokens.len())
                    && prompt.tokens.len() == pres.text_tags.len()
                    && pres.text_tags.iter().all(|&tag| tag == TEXT_TAG)
                    && prompt.modality.iter().all(|&tag| tag == 0)
                    && prompt.grids.is_empty()
                    && prompt.pixels.is_empty(),
                "invalid pure text image request or unexpected image token"
            );
        }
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

fn image_item_bytes(request: &ImageRequest, path: &PathBuf) -> Result<usize> {
    let metadata = size_of::<(ImageRequest, PathBuf)>()
        + size_of::<(&ImageRequest, usize, (usize, usize))>()
        + size_of::<((usize, &ConditionerPrompt), usize, (usize, Vec<bf16>))>();
    let references = request.references.iter().try_fold(
        request.references.capacity() * size_of::<crate::models::minimax_h3::ImageReference>(),
        |n, r| n.checked_add(r.image.pixels.capacity()),
    );
    references
        .and_then(|n| metadata.checked_add(n))
        .and_then(|n| n.checked_add(request.prompt.capacity()))
        .and_then(|n| n.checked_add(path.capacity()))
        .context("image group metadata overflow")
}

pub(super) fn reference_cache_bytes(reference: Option<[usize; 2]>, c: usize) -> Result<usize> {
    let r = crate::models::minimax_h3::VAE_SPATIAL_RATIO;
    reference.map_or(Ok(0), |[h, w]| {
        let rgb = h.checked_mul(w).and_then(|p| p.checked_mul(3));
        let cv = (h / r)
            .checked_mul(w / r)
            .and_then(|p| p.checked_mul(8 * c));
        rgb.zip(cv)
            .and_then(|(a, b)| a.checked_add(b))
            .context("ref cache overflow")
    })
}

/// Peak host bytes held by one resident image request across sampling and decode.
pub(super) fn image_request_host_bytes(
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
            .and_then(|n| n.checked_mul(15))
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

#[derive(Clone, Copy, Default)]
pub(super) struct GroupDemand {
    pub(super) visits: usize,
    pub(super) peak: usize,
    distinct: usize,
    needs_visit: bool,
}

impl GroupDemand {
    // At offset k the previous group's final key is k+1 requests back.
    pub(super) fn record(&mut self, offset: usize, distance: usize) {
        if offset == 0 {
            self.distinct = 0;
            self.needs_visit = false;
        }
        if distance <= offset {
            return;
        }
        self.distinct += 1;
        self.peak = self.peak.max(self.distinct);
        if distance > offset + 1 && !self.needs_visit {
            self.visits += 1;
            self.needs_visit = true;
        }
    }
}

pub(super) fn edit_slot_bytes(
    residual: usize,
    merged: usize,
    taps: usize,
    page: usize,
) -> Result<usize> {
    stored_allocation_bytes(merged, page)?
        .checked_mul(taps)
        .and_then(|n| n.checked_add(residual))
        .context("image deepstack overflow")
}

pub(super) fn fit_image_group<T>(
    budget: &mut H3Budget,
    pending: usize,
    groups: &[GroupDemand],
    (item, entry, residual): (usize, usize, usize),
    mut place: impl FnMut(usize, usize, usize) -> Result<Option<T>>,
) -> Result<(usize, usize, T)> {
    for (index, group) in groups.iter().enumerate().rev() {
        let width = index + 1;
        let extra = group
            .peak
            .checked_sub(1)
            .context("empty image group demand")?;
        let cpu = entry
            .checked_mul(extra)
            .and_then(|n| n.checked_add(item.checked_mul(index)?))
            .context("image group host overflow")?;
        if cpu > budget.host_remaining {
            continue;
        }
        let gpu = stored_allocation_bytes(
            residual
                .checked_mul(extra)
                .context("image group device overflow")?,
            budget.device_granularity,
        )?;
        let mut candidate = budget.clone();
        candidate.charge_host("image_group", cpu)?;
        let Some(room) = candidate
            .device_remaining
            .checked_sub(pending)
            .and_then(|n| n.checked_sub(gpu))
        else {
            continue;
        };
        let host_room = if candidate.unified_pool {
            candidate.host_remaining
        } else {
            candidate.host_tier_budget()
        };
        if let Some(placed) = place(width, room, host_room)? {
            candidate.charge_device_exact("image_group", gpu)?;
            *budget = candidate;
            return Ok((width, cpu, placed));
        }
    }
    anyhow::bail!(
        "resident image cannot fit one request: required={pending} available={}",
        budget.device_remaining
    )
}

pub(super) fn price_image_stages(
    stages: [crate::generate::prefill::DenseStage<'_>; 3],
    (device, host, page): (usize, usize, usize),
    rates: crate::generate::prefill::StageRates,
    workers: [usize; 2],
    (unified, share): (bool, bool),
) -> Result<(
    crate::generate::prefill::PricedDense,
    [crate::generate::prefill::ReaderPrice; 4],
)> {
    let price = |device, host| {
        crate::generate::prefill::try_price_reader_counts(
            share,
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

const GROUP_LIMIT: usize = 16;

#[cfg(all(test, feature = "cuda"))]
type ImageTrace = (Vec<Vec<f32>>, serde_json::Value);

/// Image requests sharing a canvas and one set of loaded weights.
pub struct ImageSession {
    model: PathBuf,
    tokenizer: crate::format::detok::Shared,
    image: ImageSpec,
    spec: H3Spec,
    shape: ImageShape,
    lengths: BTreeMap<usize, usize>,
    layout: ImageLayout,
    d: Device,
    normal: crate::backend::gpu::CudaFunction,
    text: ConditionerStage,
    last: Option<condition::Conditioned>,
    reuse_text: bool,
    group_width: usize,
    group_slots: usize,
    visits_left: usize,
    request_count: usize,
    item_bytes: usize,
    #[cfg(test)]
    pub(in crate::backend::gpu::models::minimax_h3) reference_bits: Vec<Vec<u32>>,
    #[cfg(test)]
    pub(in crate::backend::gpu::models::minimax_h3) abort_after_conditioner: bool,
    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::gpu::models::minimax_h3) capture: Option<Vec<ImageTrace>>,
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
    #[cfg(feature = "cuda")]
    fn sample_captured(&mut self, rows: &[f32], text: &[bf16]) -> Result<Vec<f32>> {
        let mut steps = Vec::new();
        let out = self.sample_host(rows, text, Some(&mut steps))?;
        let n = self.layout.text_indices.len();
        let encoder = self.text.blas.bound_plan_receipt()?;
        let fixed: Vec<_> = encoder["lt"]
            .as_array()
            .context("encoder Lt plans")?
            .iter()
            .filter(|p| p["rows"] == n)
            .collect();
        ensure!(fixed.len() == 5, "L={n} encoder plans {}", fixed.len());
        let sample = self
            .sample_blas
            .projection_receipt(crate::backend::setup::LinearShape {
                rows: n,
                input: self.spec.text_dim,
                output: self.spec.hidden,
            })?;
        let main = self.dit.work.chunk;
        let refine = self.dit.text_work.chunk;
        let receipt = serde_json::json!({
            "encoder": fixed,
            "encoder_limit": self.text.blas.workspace_bytes(),
            "sample": sample,
            "blocks": [main, self.layout.rows() % main, refine, n % refine],
            "storage": self.dit.ffn_plan.storage.as_str(),
        });
        self.capture
            .as_mut()
            .context("missing image trace")?
            .push((steps, receipt));
        Ok(out)
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::models::minimax_h3) fn mixed_control(&mut self) -> Result<()> {
        self.dit
            .check_wrong_length(&self.d, &self.sample_blas, &self.spec, &self.layout)
    }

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

    pub(in crate::backend::gpu::models::minimax_h3) fn swap_edit_features(&mut self) {
        self.text.conditioner.swap_deepstack = true;
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn unified_pool(&self) -> Result<bool> {
        self.d.unified_pool()
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn check_group(
        &self,
        independent: bool,
        computations: usize,
    ) -> Result<()> {
        let c = &self.text.conditioner;
        ensure!(
            c.forwards == 1,
            "expected one conditioner traversal, got {}",
            c.forwards
        );
        if self.shape.reference.is_some() {
            assert_eq!((c.vision_calls, self.visits_left), (computations, 0));
            assert!(self.shared.as_ref().is_none_or(|p| p.active.is_none()));
        }
        ensure!(
            c.computations == computations,
            "expected {computations} distinct prompts, got {}",
            c.computations
        );
        let unified = self.unified_pool()?;
        let independent = unified || independent;
        ensure!(
            self.shared.is_none() == independent,
            "image upload mode not exercised"
        );
        let dense = &c
            .tier
            .as_ref()
            .context("missing streamed conditioner")?
            .dense;
        let (reads, ready) = dense.read_counts()?;
        let disk = dense
            .plan
            .slots
            .iter()
            .zip(&dense.plan.host)
            .filter(|(slot, host)| slot.is_some() && !**host)
            .count();
        let (ordinary, uploaded) = if unified {
            ensure!(
                dense.plan.host_bytes == 0 && !dense.plan.host.contains(&true),
                "unified conditioner retained a host tier"
            );
            let streamed = dense
                .plan
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| slot.is_some().then_some(i));
            ensure!(
                dense.in_place_layers().into_iter().eq(streamed),
                "in-place conditioner layers differ from disk layers"
            );
            (TEXT_ENCODER_LAYER - disk, 0)
        } else {
            (
                TEXT_ENCODER_LAYER,
                dense.plan.host_bytes + dense.plan.disk_bytes,
            )
        };
        ensure!(
            disk > 0 && reads == disk as u64 && ready == 0,
            "unexpected supply reads {reads}, expected {disk}, ready={ready}"
        );
        ensure!(
            dense.begins == ordinary
                && dense.ends == dense.begins
                && dense.uploaded_bytes == uploaded,
            "conditioner begins={} ends={} uploaded={} expected={uploaded}",
            dense.begins,
            dense.ends,
            dense.uploaded_bytes
        );
        if !independent {
            dense.check_shared_visits(1)?;
        }
        println!(
            "H3_IMAGE_GROUP_COUNTS independent={independent} visits={} computed={} begins={} ends={} reads={reads} ready={ready} uploaded={uploaded}",
            c.forwards, c.computations, dense.begins, dense.ends
        );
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

    pub(in crate::backend::gpu::models::minimax_h3) fn reference_encodes(&self) -> usize {
        self.encode.as_ref().map_or(0, |(stage, _)| stage.encodes)
    }
}

impl ImageSession {
    pub fn open(
        model: &Path,
        options: &ImageRunOptions,
        requests: impl IntoIterator<Item = Result<ImageRequest>>,
    ) -> Result<Self> {
        Self::open_for(
            model,
            options,
            requests
                .into_iter()
                .map(|r| r.map(|request| (request, PathBuf::new()))),
            1,
            #[cfg(test)]
            false,
        )
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn open_for(
        model: &Path,
        options: &ImageRunOptions,
        requests: impl IntoIterator<Item = Result<(ImageRequest, PathBuf)>>,
        limit: usize,
        #[cfg(test)] independent: bool,
    ) -> Result<Self> {
        use crate::backend::gpu::ops::common::CommonOpsRef;
        let image = ImageSpec::read(model)?;
        let dir = model.join("text_encoder");
        let tokenizer = crate::format::detok::Shared::load(&dir)?;
        let text_spec = crate::model_spec::ModelSpec::read(&dir)?;
        let vision_spec = text_spec
            .vision
            .as_ref()
            .context("text encoder without vision")?;
        let image_token = vision_spec.image_token;
        let mut requests = requests.into_iter();
        let (mut shape, count, media, first_prompt, mut item_bytes) = {
            let (first, path) = requests
                .next()
                .context("resident image workload is empty")?
                .context("group request 1")?;
            let ImageInput { shape, prompt } =
                ImageInput::read(model, &image, &first, (&dir, &tokenizer))
                    .context("group request 1")?;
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
            (
                shape,
                count,
                media,
                prompt,
                image_item_bytes(&first, &path)?,
            )
        };
        ensure!(
            (1..=GROUP_LIMIT).contains(&limit),
            "invalid image group limit"
        );
        let serial = limit == 1;
        let limit = if !serial && shape.reference.is_some() {
            let free = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
            let key =
                condition::Conditioned::host_bytes(count, 0, shape.grids.len(), shape.pixels)?;
            let spare = free.saturating_sub(crate::generate::prefill::host_reserve(free));
            ensure!(
                spare >= key,
                "image admission history requires {key} bytes, available {spare}"
            );
            limit.min(spare / key)
        } else {
            limit
        };
        let mut history = std::collections::VecDeque::with_capacity(limit);
        let mut lengths = BTreeMap::from([(count, 1usize)]);
        history.extend((!serial).then_some(first_prompt));
        let mut groups = [GroupDemand::default(); GROUP_LIMIT];
        for group in &mut groups[..limit] {
            group.record(0, usize::MAX);
        }
        let mut request_count = 1usize;
        for request in requests {
            let number = request_count
                .checked_add(1)
                .context("image request count overflow")?;
            let context = || {
                format!(
                    "admission request {}, group request {}",
                    number,
                    request_count % limit + 1
                )
            };
            let (request, path) = request.with_context(context)?;
            let input = ImageInput::read(model, &image, &request, (&dir, &tokenizer))
                .with_context(context)?;
            shape.check(&input.shape).with_context(context)?;
            let n = input.prompt.tokens.len();
            *lengths.entry(n).or_default() += 1;
            if n > shape.tags.len() {
                shape = input.shape;
            }
            item_bytes = item_bytes.max(image_item_bytes(&request, &path)?);
            let distance = history
                .iter()
                .position(|key| key.matches(&input.prompt))
                .map_or(usize::MAX, |i| i + 1);
            for (index, group) in groups[..limit].iter_mut().enumerate() {
                group.record(request_count % (index + 1), distance);
            }
            if !serial {
                history.truncate(limit - 1);
                history.push_front(input.prompt);
            }
            request_count = number;
        }
        drop(history);
        let count = shape.tags.len();
        let limit = limit.min(request_count);
        let groups = &groups[..limit];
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
        let single_host = image_request_host_bytes(&image, &spec, &shape, &layout)?;
        let ref_cache_bytes = reference_cache_bytes(
            shape.reference.filter(|_| request_count > 1),
            image.in_channels,
        )?;
        let mut request_host_bytes = single_host
            .checked_add(entry_bytes)
            .and_then(|n| n.checked_add(ref_cache_bytes))
            .context("resident image host extent overflow")?;
        let residual_bytes = count
            .checked_mul(text_spec.hidden as usize)
            .and_then(|n| n.checked_mul(2))
            .context("image conditioner residual overflow")?;
        if limit > 1 {
            let scratch = residual_bytes
                .checked_mul(2)
                .and_then(|n| n.checked_add(item_bytes))
                .context("image text staging overflow")?;
            request_host_bytes = request_host_bytes
                .checked_add(scratch)
                .context("image text host overflow")?;
        }
        if lengths.len() > 1 {
            let switch_bytes = layout.rows()
                * (size_of::<[f64; 3]>()
                    + 9
                    + 8 * schedule.timesteps.len()
                    + 12 * spec.rope_freq_dim);
            request_host_bytes = request_host_bytes
                .checked_add(switch_bytes)
                .context("mixed image layout size")?;
        }
        let mut group_slot_bytes = residual_bytes;
        if limit > 1 && shape.reference.is_some() {
            let features = shape.grids.iter().try_fold(0usize, |n, grid| {
                n.checked_add(grid.feature_rows(vision_spec.merge)?)
                    .context("image feature rows overflow")
            })?;
            let merged = features
                .checked_mul(2 * text_spec.hidden as usize)
                .context("image feature bytes overflow")?;
            group_slot_bytes = edit_slot_bytes(
                residual_bytes,
                merged,
                vision_spec.deepstack.len(),
                device_page,
            )?;
            request_host_bytes = request_host_bytes
                .checked_add(merged)
                .and_then(|n| n.checked_add(entry_bytes))
                .and_then(|n| n.checked_add(shape.pixels.checked_mul(2 * size_of::<f32>())?))
                .context("image vision staging overflow")?;
        }
        let mut group_width = limit;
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
        let text = ReadKind::Bounce.calibrate(&dir, &text_manifest, Some(&options.runtime_dir))?;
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
        let mut adaln_budget = budget.clone();
        let (table_bytes, table_scratch) = AdalnTable::image_bytes(&spec, &adaln)?;
        budget.charge_device("adaln_table", table_bytes)?;
        budget.require_device(
            "adaln_table_build",
            stored_allocation_bytes(table_scratch, device_page)?,
        )?;
        if lengths.len() > 1 {
            let section = text_spec
                .vision
                .as_ref()
                .and_then(|v| v.mrope_section)
                .context("missing image mRoPE section")?;
            let table = |n| -> Result<_> {
                let position = crate::media::vision_input::PositionPlan::text(n, n)?;
                crate::models::minimax_h3::mrope_table(
                    &position,
                    section,
                    text_spec.rope_theta,
                    text_spec.head_dim,
                )
            };
            let longest = table(count)?;
            for &n in lengths.keys().take(lengths.len() - 1) {
                let prefix = table(n)?;
                ensure!(
                    prefix
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(longest[..prefix.len()].iter().map(|x| x.to_bits())),
                    "image mRoPE prefix differs at L={n}"
                );
            }
        }
        let mut shorter = Vec::with_capacity(lengths.len() - 1);
        for (&n, _) in lengths.range(..count) {
            let fixed = Conditioner::resident_fixed_bytes(&d, &text_spec, (TEXT_ENCODER_LAYER, n))?;
            let reduction = (count - n) * (spec.text_dim * 2 + 8);
            let transient = (sample_input_bytes - reduction).max(latents_bytes);
            let device_delta = stored_allocation_bytes(conditioner_fixed, device_page)?
                - stored_allocation_bytes(fixed, device_page)?
                + stored_allocation_bytes(temporary, device_page)?
                - stored_allocation_bytes(transient, device_page)?;
            let host_delta = (count - n) * spec.text_dim * 2;
            shorter.push((n, device_delta, host_delta));
        }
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
            (&shorter, request_host_bytes - single_host),
            &mut |budget, args, bind_ffn| {
                use crate::generate::prefill::DenseStage;
                use crate::generate::prefill::PricedDense;
                let fixed = device_fixed
                    .checked_add(stored_allocation_bytes(args.owned, device_page)?)
                    .context("resident image fixed weights overflow")?;
                let floor = |rows| image_compute_floor(&spec, rows, &d);
                let compute_floor = if shorter.is_empty() {
                    floor(layout.rows())?
                } else {
                    lengths
                        .iter()
                        .try_fold(0.0, |sum, (&n, &visits)| -> Result<f64> {
                            Ok(sum + visits as f64 * floor(layout.image_indices.len() + n)?)
                        })?
                        / request_count as f64
                };
                let dit_costs = stage_rates.dit_costs(&args.sizing.source_layers);
                let mut stages = [
                    DenseStage {
                        device: &conditioner_layers,
                        source: &conditioner_layers,
                        visits: groups[group_width - 1].visits,
                        load_scratch: conditioner_largest,
                        device_staging: 0,
                        fill_largest: &[],
                        fill_workers: 0,
                        resident_preload_bytes: 0,
                        compute_floor: 0.0,
                        read_cost: &[],
                        in_place: budget.unified_pool && !d.info.arch.fp16_stored_half(),
                    },
                    DenseStage {
                        device: &args.sizing.layers,
                        source: &args.sizing.source_layers,
                        visits: crate::generate::prefill::placement_visits(
                            schedule.timesteps.len(),
                            request_count,
                        )?,
                        load_scratch: args.sizing.largest,
                        device_staging: 0,
                        fill_largest: &args.sizing.fill_largest,
                        fill_workers: args.sizing.fill_workers,
                        resident_preload_bytes: 0,
                        compute_floor,
                        read_cost: &dit_costs,
                        in_place: budget.unified_pool && args.sizing.native,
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
                        in_place: false,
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
                stages[2].visits =
                    crate::generate::prefill::placement_visits(decoder_visits, request_count)?;
                let setup_host_bytes = budget.charge_setup_growth(request_host_bytes, || {
                    crate::backend::setup::host_memory(Path::new("/"))
                })?;
                let share = !budget.unified_pool;
                #[cfg(test)]
                let share = share && !independent;
                let pending = fixed_and_transient
                    .checked_add(supply_mapping)
                    .context("image group reserve overflow")?;
                let unified = budget.unified_pool;
                let (width, extra_host, (priced, prices)) = fit_image_group(
                    budget,
                    pending,
                    groups,
                    (item_bytes, entry_bytes, group_slot_bytes),
                    |width, room, host_room| {
                        stages[0].visits = groups[width - 1].visits;
                        let limits = (room, host_room, device_page);
                        if width == 1 {
                            return price_image_stages(
                                stages,
                                limits,
                                rates,
                                other_workers,
                                (unified, share),
                            )
                            .map(Some);
                        }
                        crate::generate::prefill::try_price_reader_counts(
                            share,
                            stages,
                            limits,
                            rates,
                            0.0,
                            other_workers,
                            unified,
                        )
                    },
                )?;
                group_width = width;
                request_host_bytes = request_host_bytes
                    .checked_add(extra_host)
                    .context("image group request host overflow")?;
                let room = budget.device_available_after("image_stages", pending)?;
                let host_room = if unified {
                    budget.host_remaining
                } else {
                    budget.host_tier_budget()
                };
                let device = room + supply_mapping;
                let host_remaining = budget.host_remaining;
                let host = budget.host_tier_budget();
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
                let (slot_bytes, saved) = if !share {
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
                    "dit_visits": stages[1].visits, "decoder_visits": stages[2].visits,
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
                plan_fields.insert("group_width_limit".to_owned(), limit.into());
                plan_fields.insert("group_width".to_owned(), group_width.into());
                let slots = groups[group_width - 1].peak;
                plan_fields.insert("group_slots".to_owned(), slots.into());
                plan_fields.insert("group_extra_host_bytes".to_owned(), extra_host.into());
                plan_fields.insert(
                    "group_extra_device_bytes".to_owned(),
                    stored_allocation_bytes(group_slot_bytes * (slots - 1), device_page)?.into(),
                );
                plan_fields.insert("conditioner_visits".to_owned(), stages[0].visits.into());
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
                    setup_host_bytes,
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
            setup_host_bytes,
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
        adaln_budget.charge_host("resident_setup", setup_host_bytes)?;
        let table = AdalnTable::build_with_budget(
            &d,
            &mut sample_blas,
            &transformer,
            &manifest,
            &spec,
            &adaln,
            Some(&adaln_budget),
        )?;
        ensure!(
            table.device_bytes() == table_bytes,
            "AdaLN table allocated {} bytes, admitted {table_bytes}",
            table.device_bytes()
        );
        let mut shared = SharedSlots::new(&d, slot_bytes)?;
        let mut dit = bind_dit(&d, &mut sample_blas, &mut budget, shared.as_mut())?;
        if let Some(tier) = &mut dit.tier {
            tier.ready()?;
        }
        if let Some(pair) = &mut shared {
            pair.park(&mut dit.tier.as_mut().context("shared DiT tier missing")?.dense)?;
        }
        let encode = encoder
            .map(|(setup, blas, bytes, weights)| -> Result<_> {
                Ok((setup.bind(&d, weights, bytes, request_count > 1)?, blas))
            })
            .transpose()?;
        let decoder_visits = decoder_work.0.count().div_ceil(decoder_work.1);
        let decoder_work = ImageDecodeStage::allocate_work(&d, &vae, shape.canvas, decoder_work)?;
        ensure!(
            decoder_work.visits() == decoder_visits,
            "decoder visit count differs from admission"
        );
        let group = groups[group_width - 1];
        let mut conditioner = Conditioner::with_plan(
            (&d, &mut budget),
            &text_spec,
            (TEXT_ENCODER_LAYER, count, temporary),
            Source::new(&dir, &text_manifest, d.info.arch.fp16_stored_half()),
            (Placement::Derived, Some((text_plan, text_workers, false))),
            (group.visits, group.peak, shared.as_mut()),
            (ring_workers, false),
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
        for &n in lengths.keys() {
            let started = (!shorter.is_empty() && crate::backend::diagnostics_enabled())
                .then(std::time::Instant::now);
            conditioner
                .prepare(&text_blas, n)
                .with_context(|| format!("conditioner L={n}"))?;
            if let Some(t) = started {
                eprintln!(
                    "H3_IMAGE_LENGTH L={n} encoder_ns={}",
                    t.elapsed().as_nanos()
                );
            }
        }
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
            lengths,
            layout,
            d,
            normal,
            text,
            last: None,
            reuse_text: request_count > 1,
            group_width,
            group_slots: group.peak,
            visits_left: group.visits,
            request_count,
            item_bytes,
            #[cfg(test)]
            reference_bits: Vec::new(),
            #[cfg(test)]
            abort_after_conditioner: false,
            #[cfg(all(test, feature = "cuda"))]
            capture: None,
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

    /// The two iterators describe the same workload in output order.
    pub fn render_requests(
        model: &Path,
        options: &ImageRunOptions,
        workload: impl IntoIterator<Item = Result<(ImageRequest, PathBuf)>>,
        mut inputs: impl Iterator<Item = Result<(ImageRequest, PathBuf)>>,
        mut emit: impl FnMut(&Path, &ImageRequest, ImageLatents) -> Result<()>,
    ) -> Result<()> {
        let mut session = Self::open_for(
            model,
            options,
            workload,
            GROUP_LIMIT,
            #[cfg(test)]
            false,
        )?;
        let mut group = Vec::with_capacity(session.group_width);
        for start in (0..session.request_count).step_by(session.group_width) {
            group.clear();
            let count = session.group_width.min(session.request_count - start);
            for number in 1..=count {
                let item = inputs
                    .next()
                    .context("missing image request")
                    .and_then(|r| r)
                    .with_context(|| format!("group request {number}"))?;
                ensure!(
                    image_item_bytes(&item.0, &item.1)? <= session.item_bytes,
                    "group request {number} exceeds admitted metadata"
                );
                group.push(item);
            }
            let requests: Vec<_> = group.iter().map(|(r, _)| r).collect();
            session
                .render_group(&requests, |index, image, _| {
                    let (request, path) = &group[index];
                    emit(path, request, image)
                })
                .with_context(|| format!("image group starting at request {}", start + 1))?;
        }
        ensure!(
            session.visits_left == 0,
            "image workload changed at final group request {}: {} unused conditioner visits",
            (session.request_count - 1) % session.group_width + 1,
            session.visits_left
        );
        ensure!(
            inputs
                .next()
                .transpose()
                .context("unexpected group request 1")?
                .is_none(),
            "unexpected group request 1 after admitted image sequence"
        );
        Ok(())
    }

    pub fn render(&mut self, request: &ImageRequest) -> Result<ImageLatents> {
        let mut image = None;
        self.render_group(&[request], |_, output, _| {
            image = Some(output);
            Ok(())
        })?;
        image.context("missing rendered image")
    }

    fn sample_host(
        &mut self,
        rows: &[f32],
        text: &[bf16],
        steps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        let context = BlockContext {
            s: &self.d.stream,
            blas: &self.sample_blas,
            kernels: &self.kernels,
            spec: &self.spec,
            lora_scale: 1.0,
        };
        #[cfg(test)]
        if self.layout.reference_rows > 0 {
            self.reference_bits.push(
                rows[..self.layout.reference_rows * self.image.row_width()]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect(),
            );
        }
        self.dit.sample_host(
            &context,
            (&self.table, &self.adaln),
            &self.schedule,
            (rows, text),
            (steps, None),
        )
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn render_group(
        &mut self,
        requests: &[&ImageRequest],
        mut emit: impl FnMut(usize, ImageLatents, &[bf16]) -> Result<()>,
    ) -> Result<()> {
        use condition::Conditioned;
        if let Some(stage) = self.shared.as_ref().and_then(|pair| pair.active) {
            anyhow::bail!("shared upload pair still held by failed {stage} visit");
        }
        let start = crate::backend::diagnostics_enabled().then(std::time::Instant::now);
        let mut previous = self.last.take();
        ensure!(
            !requests.is_empty() && requests.len() <= self.group_width,
            "image group with {} requests exceeds admission of {}",
            requests.len(),
            self.group_width
        );
        let mut entries: Vec<Conditioned> = Vec::with_capacity(self.group_slots);
        let mut indices = Vec::with_capacity(requests.len());
        let mut misses = Vec::with_capacity(requests.len());
        let dir = self.model.join("text_encoder");
        for (index, request) in requests.iter().enumerate() {
            let context = || format!("group request {}", index + 1);
            let input =
                ImageInput::read(&self.model, &self.image, request, (&dir, &self.tokenizer))
                    .with_context(context)?;
            self.shape.check(&input.shape).with_context(context)?;
            let n = input.prompt.tokens.len();
            let mixed = self.lengths.len() > 1;
            let remaining = self.lengths.get_mut(&n).with_context(|| {
                format!("group request {} has unadmitted length {n}", index + 1)
            })?;
            if mixed {
                *remaining = remaining.checked_sub(1).with_context(|| {
                    format!(
                        "group request {} exceeds admitted frequency for L={n}",
                        index + 1
                    )
                })?;
            }
            let prompt = input.prompt;
            ensure!(
                self.shape.reference.is_some() || !prompt.tokens.contains(&self.text.image_token),
                "unexpected image token in group request {}",
                index + 1
            );
            if let Some(slot) = entries.iter().position(|e| e.prompt.matches(&prompt)) {
                indices.push(slot);
                continue;
            }
            let slot = entries.len();
            ensure!(
                slot < self.group_slots,
                "group request {} exceeds admitted prompt count",
                index + 1
            );
            indices.push(slot);
            if let Some(entry) = previous.take_if(|entry| entry.prompt.matches(&prompt)) {
                entries.push(entry);
            } else {
                misses.push((index + 1, slot));
                entries.push(Conditioned {
                    prompt,
                    text: Vec::new(),
                });
            }
        }
        drop(previous);
        let lookup = start.map(|t| t.elapsed().as_nanos());
        if let Some(&(first, _)) = misses.first() {
            ensure!(
                self.visits_left > 0,
                "group request {first} exceeds admitted conditioner visits"
            );
            let prompts: Vec<_> = misses
                .iter()
                .map(|&(n, i)| (n, &entries[i].prompt))
                .collect();
            #[cfg(test)]
            if self.abort_after_conditioner
                && let Some(pair) = &mut self.shared
            {
                pair.keep_tag = true;
            }
            let taps = self
                .visit(
                    "conditioner",
                    |s| (&mut s.shared, &mut s.text.conditioner.tier),
                    |s| s.text.run(&s.d, &prompts),
                )
                .with_context(|| {
                    format!(
                        "resident image conditioner for group requests {:?}",
                        prompts.iter().map(|p| p.0).collect::<Vec<_>>()
                    )
                })?;
            self.visits_left -= 1;
            #[cfg(test)]
            if std::mem::take(&mut self.abort_after_conditioner) {
                anyhow::bail!("planted abort after image conditioner, group request {first}");
            }
            ensure!(
                taps.len() == misses.len(),
                "conditioner tap count for group request {first}"
            );
            for (&(_, slot), tap) in misses.iter().zip(taps) {
                entries[slot].text = tap;
            }
        }
        if let (Some(t), Some(lookup_ns)) = (start, lookup) {
            eprintln!(
                "{}",
                serde_json::json!({"h3_conditioner_lookup": {
                    "hit": misses.is_empty(), "requests": requests.len(), "computed": misses.len(),
                    "lookup_ns": lookup_ns, "condition_ns": t.elapsed().as_nanos()
                }})
            );
        }
        let spec = self.image.clone();
        for (index, (&request, &slot)) in requests.iter().zip(&indices).enumerate() {
            let context = || format!("group request {}", index + 1);
            let entry = &mut entries[slot];
            let n = entry.prompt.tokens.len();
            if n != self.layout.text_indices.len() {
                let layout = crate::models::minimax_h3::image_layout(
                    &spec,
                    &self.shape.tags[..n],
                    &[],
                    self.shape.latent[0],
                    self.shape.latent[1],
                )
                .with_context(context)?;
                let rows = crate::models::minimax_h3::image_row_plan(&layout, &self.schedule)?;
                let adaln = AdalnPlan::from_tags(&layout.token_tags, &rows)?;
                ensure!(
                    adaln.timesteps == self.adaln.timesteps
                        && adaln.endpoints == self.adaln.endpoints
                        && adaln.pairs == self.adaln.pairs,
                    "image AdaLN table changed for L={n}"
                );
                self.dit
                    .change_layout(&self.d, &self.sample_blas, &self.spec, &layout)
                    .with_context(context)?;
                self.layout = layout;
                self.adaln = adaln;
            }
            let (image, text) = image_render(
                request,
                &spec,
                None,
                ImageStages::Resident(self, std::mem::take(&mut entry.text)),
            )
            .with_context(context)?;
            entry.text = text;
            emit(index, image, &entry.text).with_context(context)?;
        }
        if self.reuse_text {
            self.last = Some(entries.swap_remove(*indices.last().context("empty image group")?));
        }
        Ok(())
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
    Resident(&'a mut ImageSession, Vec<bf16>),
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
        pref: &crate::models::minimax_h3::ImageReferenceVaeInput,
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
                    pref.extent,
                    &pref.rgb_f32,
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
                stage.run(
                    (&session.d, blas),
                    pref.extent,
                    (&pref.rgb8, &pref.rgb_f32),
                    epsilon,
                )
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
                    true,
                )?;
                budget.charge_device(
                    "image_condition_blas_workspace",
                    blas.workspace_bytes().saturating_sub(ws_before),
                )?;
                (layout, text)
            }
            Self::Resident(session, text) => (session.layout.clone(), std::mem::take(text)),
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
                        #[cfg(all(test, feature = "cuda"))]
                        if session.capture.is_some() {
                            return session.sample_captured(rows, text);
                        }
                        session.sample_host(rows, text, None)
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
        let (latent, shape) = stages.encode(pref, epsilon)?;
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
            .map(|p| {
                std::mem::size_of_val(p.rgb_f32.as_slice())
                    + std::mem::size_of_val(p.rgb8.as_slice())
            })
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
