use super::super::storage::{FfnStorage, ffn_chunk};
use super::*;
use crate::backend::gpu::ops::blas::ProjectionPlans;
use crate::backend::gpu::weights::SharedSlots;
use std::collections::BTreeMap;

struct LengthPlan {
    projections: ProjectionPlans,
    ffn: BoundFfn,
}

#[derive(Default)]
struct ImageCapacity {
    main: [usize; 2],
    refiner: usize,
    workspace: usize,
}

impl ImageCapacity {
    fn include(&mut self, length: usize, plan: FfnPlan, limit: usize) {
        if plan.storage == FfnStorage::Owned {
            self.main[0] = self.main[0].max(plan.chunk);
        }
        if plan.storage != FfnStorage::FullAlias {
            self.main[1] = self.main[1].max(plan.chunk);
        }
        self.refiner = self.refiner.max(ffn_chunk(length));
        self.workspace = self.workspace.max(limit).max(plan.workspace);
    }

    fn require(
        &self,
        budget: &H3Budget,
        later: usize,
        primary_bytes: usize,
        ffn: usize,
    ) -> Result<()> {
        let extra = self
            .bytes(ffn)?
            .checked_sub(primary_bytes)
            .context("mixed image peak below primary")?;
        let charge = stored_allocation_bytes(extra, budget.device_granularity)?;
        budget.require_device(
            "mixed_image_ffn",
            later
                .checked_add(charge)
                .context("image reserve overflow")?,
        )
    }

    fn bytes(&self, ffn: usize) -> Result<usize> {
        let chunks = self.main[0] * 2 + self.main[1] + self.refiner * 3;
        chunks
            .checked_mul(ffn)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(self.workspace))
            .context("image FFN capacity overflow")
    }
}

#[cfg(test)]
#[test]
fn mixed_image_peak_requires_the_last_byte() -> Result<()> {
    let ffn = 14336;
    let mut peak = ImageCapacity::default();
    let mut plan = FfnPlan {
        chunk: 5121,
        storage: FfnStorage::HalfAlias,
        allocation: 5121 * ffn * 2,
        workspace: 0,
        tensor_cost: 0.0,
        launches: 3,
    };
    peak.include(1025, plan, 4 << 20);
    let primary = peak.bytes(ffn)?;
    plan.chunk = 5120;
    peak.include(1024, plan, 4 << 20);
    let extra = (1024 - 513) * ffn * 6;
    ensure!(
        peak.bytes(ffn)? - primary == extra,
        "missed non-monotone refiner chunk"
    );
    let later = 1 << 20;
    let total = 1 << 30;
    let exact = crate::generate::prefill::device_reserve(total) + later + extra;
    let pool = |n| H3Budget::from_pool(n, total, 1);
    peak.require(&pool(exact)?, later, primary, ffn)?;
    let error = peak
        .require(&pool(exact - 1)?, later, primary, ffn)
        .expect_err("missing mixed FFN peak");
    ensure!(
        error.to_string().contains("deficit=1 "),
        "capacity error {error:#}"
    );
    Ok(())
}

/// One image evaluation: patchified image rows `[image rows, 96]` in F32 (references first), text states
/// `[text rows, text_dim]` in BF16, and the AdaLN pair and timestep of every packed row.
pub(crate) struct ImageStepInputs<'a> {
    pub image: &'a CudaSlice<f32>,
    pub text: &'a CudaSlice<bf16>,
    pub row_pairs: &'a CudaSlice<u32>,
    pub row_timesteps: &'a CudaSlice<u32>,
}

/// Image transformer over one `[text | reference | generated]` layout. No audio projection and no LoRA. Six F32
/// `pdd_proj_out` heads; head `k` is evaluation `k`. The block matrices are placed by `DensePlacement`.
pub(crate) struct ImageDit {
    lengths: BTreeMap<usize, LengthPlan>,
    text_rows: usize,
    image_rows: usize,
    reference_rows: usize,
    row_width: usize,
    pub(in crate::backend::gpu::models::minimax_h3) wide: Option<ImageWide>,
    proj_in: [CudaSlice<f32>; 2],
    heads: Vec<[CudaSlice<f32>; 2]>,
    context: [CudaSlice<bf16>; 2],
    final_norm: CudaSlice<bf16>,
    pub(in crate::backend::gpu::models::minimax_h3) norm_out: CudaSlice<bf16>,
    refiners: Vec<BlockWeights>,
    pub(in crate::backend::gpu::models::minimax_h3) blocks: Vec<BlockWeights>,
    pub(in crate::backend::gpu::models::minimax_h3) tier: Option<DenseTier>,
    pub(crate) ffn_plan: FfnPlan,
    #[cfg(test)]
    pub(in crate::backend::gpu::models::minimax_h3) placement: PlacementFacts,
    pub(in crate::backend::gpu::models::minimax_h3) rotary: CudaSlice<bf16>,
    pub(in crate::backend::gpu::models::minimax_h3) x: CudaSlice<bf16>,
    pub(in crate::backend::gpu::models::minimax_h3) work: BlockWork,
    flash: Flash,
    text: CudaSlice<bf16>,
    pub(in crate::backend::gpu::models::minimax_h3) text_work: BlockWork,
    text_flash: Flash,
    scratch: CudaSlice<f32>,
    /// Velocity of every image row, `[image rows, 96]`, references first.
    pub velocity: CudaSlice<f32>,
    update: DitUpdateKernels,
}

pub(in crate::backend::gpu::models::minimax_h3) type ImageCaptured<'a> =
    (Option<&'a mut Vec<Vec<f32>>>, Option<&'a [Vec<f32>]>);

impl ImageDit {
    pub(crate) fn new(
        (d, blas, budget): (&Device, &mut Blas, &mut H3Budget),
        (spec, image): (&H3Spec, &ImageSpec),
        layout: &ImageLayout,
        (dir, manifest): (&Path, &TensorManifest),
        (placement, visits, low_precision_attention): (Placement, usize, bool),
    ) -> Result<Self> {
        let sample_transient = layout.image_indices.len() * image.row_width() * 4
            + layout.text_indices.len() * spec.text_dim * 2
            + layout.rows() * 2 * std::mem::size_of::<u32>();
        let runtime = blas.runtime().map(Path::to_owned);
        Self::place(
            (d, blas, budget),
            (spec, image),
            layout,
            (dir, manifest),
            (visits, low_precision_attention),
            (&[], 0),
            &mut |budget, args, bind_ffn| {
                choose_single_image_dit(
                    budget,
                    args,
                    bind_ffn,
                    (placement, visits, sample_transient),
                    || {
                        Ok((
                            crate::backend::gpu::calibrate::pinned_h2d_rate(d, runtime.as_deref())?,
                            super::super::pipeline::image_compute_floor(spec, args.rows, d)?,
                        ))
                    },
                )
            },
        )?(d, blas, budget, None)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn place<'a>(
        (d, blas, budget): (&Device, &mut Blas, &mut H3Budget),
        (spec, image): (&'a H3Spec, &'a ImageSpec),
        layout: &'a ImageLayout,
        (dir, manifest): (&'a Path, &'a TensorManifest),
        (visits, low_precision_attention): (usize, bool),
        // Text rows, reduction in fixed device reserves, reduction in request host bytes.
        (shorter, shared_host): (&[(usize, usize, usize)], usize),
        choose: &mut ImagePlacementChooser<'_>,
    ) -> Result<
        impl FnOnce(&Device, &mut Blas, &mut H3Budget, Option<&mut SharedSlots>) -> Result<Self>
        + use<'a>,
    > {
        use crate::backend::gpu::models::minimax_h3::launch::launch_extents;
        ensure!(
            image.to_h3_spec() == *spec,
            "image block geometry differs from the image spec"
        );
        let s = &d.stream;
        let text_rows = layout.text_indices.len();
        let image_rows = layout.image_indices.len();
        let rows = layout.rows();
        let reference_rows = layout.reference_rows;
        ensure!(
            text_rows > 0
                && image_rows > reference_rows
                && text_rows + image_rows == rows
                && layout
                    .text_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &row)| row as usize == i)
                && layout
                    .image_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &row)| row as usize == text_rows + i),
            "image layout is not [text | reference | generated]"
        );

        let (h, row_width) = (spec.hidden, image.row_width());
        launch_extents(spec, rows)?;
        let wide_residual = d.info.arch.fp16_stored_half();
        let work_bytes = |n| -> Result<u128> {
            let (values, packed) = BlockWork::attention_elements(spec, n)?;
            let work = (n as u128 * h as u128 + packed as u128 + values as u128) * 2;
            let residual = (n * h) as u128 * if wide_residual { 8 } else { 2 };
            Ok(work + residual + Flash::workspace(s, n, spec.heads, spec.head_dim, n)? as u128)
        };
        let norm_elems = 2 * h + 2 * spec.head_dim;
        let mut refiners = 0u128;
        for i in 0..spec.refiner_layers {
            let (_, matrices) = matrix_layout(
                manifest,
                &format!("token_refiner.refiner_blocks.{i}"),
                &LINEAR_ROLES,
            )?;
            refiners += 2 * (matrices as u128 + norm_elems as u128);
        }
        let workspace_before = blas.workspace_bytes();
        let mut before = budget.clone();
        if !shorter.is_empty() {
            before.release_host(shared_host)?;
        }
        let prepare = |budget: &mut H3Budget, text_rows: usize| -> Result<_> {
            let rows = image_rows + text_rows;
            for n in [rows, text_rows] {
                BlockWork::prepare_shapes::<false>(blas, spec, (n, ffn_chunk(n), 0, false))?;
            }
            let prepared_workspace = blas.workspace_bytes();
            let ws_growth = prepared_workspace - workspace_before;
            let weights = 4
                * ((h as u128) * (row_width as u128 + 1)
                    + image.pdd_heads as u128 * row_width as u128 * (h as u128 + 1))
                + 2 * h as u128 * (spec.text_dim as u128 + 3);
            let fixed = usize::try_from(
                weights
                    + refiners
                    + work_bytes(rows)?
                    + work_bytes(text_rows)?
                    + 4 * image_rows as u128 * (h as u128 + row_width as u128)
                    + 12 * rows as u128 * spec.rope_freq_dim as u128
                    + FfnPlan::allocation(ffn_chunk(text_rows), spec.ffn)? as u128
                    + if wide_residual { 12 } else { 0 }
                    + ws_growth as u128,
            )?;
            let initial_ffn = FfnPlan::allocation(ffn_chunk(rows), spec.ffn)?;
            budget.charge_device("image_dit_fixed", fixed)?;
            let initial_charge = budget.charge_device("image_dit_initial_ffn", initial_ffn)?;
            charge_low_precision_attention(
                budget,
                &d.info.arch,
                rows,
                spec.heads,
                low_precision_attention,
            )?;
            Ok((fixed, initial_ffn, initial_charge, prepared_workspace))
        };
        let (fixed, initial_ffn, initial_charge, prepared_workspace) = prepare(budget, text_rows)?;
        let ws_growth = prepared_workspace - workspace_before;
        let sizing = dense_sizing(dir, manifest, spec.layers, wide_residual)?;
        let owned = spec.layers * 2 * norm_elems + sizing.staging + sizing.transient;
        let supply = ReadKind::Bounce.calibrate(dir, manifest, blas.runtime())?;
        let ffn_profile = FfnBlockProfile::from_manifest(spec, manifest, 0, &d.info)?
            .with_visits(FfnBlockProfile::image_visits(visits, shorter));
        let mut lengths = BTreeMap::new();
        let mut capacity = ImageCapacity::default();
        let (plan, dit_workers, bound_ffn, placement_facts) = choose(
            budget,
            &ImagePlacementArgs {
                sizing: &sizing,
                owned,
                workers: supply.workers,
                disk: supply.rate,
                rows,
            },
            &mut |budget, later| {
                let price = |budget: &mut H3Budget,
                             later,
                             rows,
                             initial_charge,
                             prepared_workspace|
                 -> Result<BoundFfn> {
                    let (_, attention_elements) = BlockWork::attention_elements(spec, rows)?;
                    let room = budget.device_available_after("image_ffn", later)?;
                    let choices = BlockWork::ffn_choices_for::<false>(
                        (rows, 0, ffn_chunk(rows), attention_elements),
                        blas,
                        spec,
                        &ffn_profile,
                        usize::MAX,
                    )?;
                    #[cfg(feature = "rocm")]
                    let mut choices = choices;
                    #[cfg(feature = "rocm")]
                    if shorter.is_empty()
                        && blas.pad_ffn_input(spec.hidden, spec.ffn)
                        && let Some(p) = choices
                            .iter_mut()
                            .find(|p| p.chunk == rows && p.storage == FfnStorage::HalfAlias)
                    {
                        p.storage = FfnStorage::PaddedHalfAlias;
                        p.allocation = p.retained_bytes(spec.ffn)?;
                    }
                    let plan = FfnPlan::price_image(
                        choices,
                        budget,
                        later,
                        (spec.ffn, initial_charge, prepared_workspace),
                    )?;
                    Ok(BoundFfn {
                        rows,
                        plan,
                        workspace_budget: room,
                    })
                };
                if shorter.is_empty() {
                    return price(budget, later, rows, initial_charge, prepared_workspace);
                }
                let primary = if budget.unified_pool {
                    let mut independent = budget.clone();
                    independent.release_host(shared_host)?;
                    let selected = price(
                        &mut independent,
                        later,
                        rows,
                        initial_charge,
                        prepared_workspace,
                    )?;
                    FfnPlan::price_image(
                        vec![selected.plan],
                        budget,
                        later,
                        (spec.ffn, initial_charge, prepared_workspace),
                    )
                    .with_context(|| format!("image FFN L={text_rows}"))?;
                    selected
                } else {
                    price(budget, later, rows, initial_charge, prepared_workspace)?
                };
                capacity.include(text_rows, primary.plan, prepared_workspace);
                let primary_bytes = capacity.bytes(spec.ffn)?;
                for &(length, device_delta, host_delta) in shorter {
                    let started =
                        crate::backend::diagnostics_enabled().then(std::time::Instant::now);
                    let projections = Blas::empty_projections(workspace_before);
                    blas.exchange_projections(&projections);
                    let mut independent = before.clone();
                    independent.release_host(host_delta)?;
                    let pending = later
                        .checked_sub(device_delta)
                        .context("image length device reserve")?;
                    let (_, _, charge, limit) = prepare(&mut independent, length)
                        .with_context(|| format!("image setup L={length}"))?;
                    let ffn = price(
                        &mut independent,
                        pending,
                        image_rows + length,
                        charge,
                        limit,
                    )
                    .with_context(|| format!("image FFN L={length}"))?;
                    capacity.include(length, ffn.plan, limit);
                    capacity
                        .require(budget, later, primary_bytes, spec.ffn)
                        .with_context(|| format!("image FFN L={length}"))?;
                    blas.exchange_projections(&projections);
                    lengths.insert(length, LengthPlan { projections, ffn });
                    if let Some(t) = started {
                        eprintln!(
                            "H3_IMAGE_LENGTH L={length} price_ns={} ffn={}",
                            t.elapsed().as_nanos(),
                            ffn.json()
                        );
                    }
                }
                budget
                    .charge_device("mixed_image_ffn", capacity.bytes(spec.ffn)? - primary_bytes)?;
                lengths.insert(
                    text_rows,
                    LengthPlan {
                        projections: Blas::empty_projections(workspace_before),
                        ffn: primary,
                    },
                );
                Ok(primary)
            },
        )?;
        let expected_ffn = bound_ffn.plan.retained_bytes(spec.ffn)?;
        let bind = move |d: &Device, blas: &mut Blas, budget: &mut _, pair: Option<&mut _>| {
            ensure!(
                blas.workspace_bytes() == prepared_workspace,
                "image DiT workspace changed after admission"
            );
            let mut dit = Self::with_placement(
                (d, blas, budget),
                (spec, image),
                layout,
                (dir, manifest),
                (&sizing, &ffn_profile, visits, pair),
                (plan, dit_workers, bound_ffn, placement_facts),
                |actual, ffn| {
                    ensure!(
                        fixed - ws_growth == actual && initial_ffn == ffn,
                        "image DiT fixed storage allocated={actual} admitted={}, initial FFN allocated={ffn} admitted={initial_ffn}",
                        fixed - ws_growth
                    );
                    Ok(())
                },
            )?;
            ensure!(
                dit.work.ffn_device_bytes() == expected_ffn
                    && blas.workspace_bytes() == prepared_workspace.max(bound_ffn.plan.workspace),
                "image FFN storage or BLAS workspace differs from admission"
            );
            if !lengths.is_empty() {
                dit.lengths = lengths;
                dit.prepare_lengths(d, blas, spec, &ffn_profile, capacity)?;
            }
            Ok(dit)
        };
        Ok(bind)
    }

    fn with_placement(
        (d, blas, budget): (&Device, &mut Blas, &mut H3Budget),
        (spec, image): (&H3Spec, &ImageSpec),
        layout: &ImageLayout,
        (dir, manifest): (&Path, &TensorManifest),
        (sizing, ffn_profile, visits, shared): (
            &crate::backend::gpu::models::minimax_h3::placement::DenseSizing,
            &FfnBlockProfile,
            usize,
            Option<&mut SharedSlots>,
        ),
        (plan, dit_workers, bound_ffn, placement_facts): (
            crate::generate::prefill::DensePlacement,
            usize,
            BoundFfn,
            crate::backend::gpu::models::minimax_h3::placement::PlacementFacts,
        ),
        verify_fixed: impl FnOnce(usize, usize) -> Result<()>,
    ) -> Result<Self> {
        let s = &d.stream;
        let (h, row_width) = (spec.hidden, image.row_width());
        let (rows, text_rows, image_rows) = (
            layout.rows(),
            layout.text_indices.len(),
            layout.image_indices.len(),
        );
        let reference_rows = layout.reference_rows;
        let wide_residual = d.info.arch.fp16_stored_half();
        let name = |layer| format!("transformer_blocks.{layer}");
        let mut base = Source::new(dir, manifest, wide_residual);
        let proj_in = [
            base.tensor(s, "proj_in.weight", h * row_width)?,
            base.tensor(s, "proj_in.bias", h)?,
        ];
        let mut heads = Vec::with_capacity(image.pdd_heads);
        for head in 0..image.pdd_heads {
            let name = format!("pdd_proj_out.{head}");
            heads.push([
                base.tensor(s, &format!("{name}.weight"), row_width * h)?,
                base.tensor(s, &format!("{name}.bias"), row_width)?,
            ]);
        }
        let context = [
            base.tensor(s, "context_embedder.weight", h * spec.text_dim)?,
            base.tensor(s, "context_embedder.bias", h)?,
        ];
        let final_norm = base.tensor(s, "token_refiner.final_norm.weight", h)?;
        let norm_out = base.tensor(s, "norm_out.norm.weight", h)?;
        let refiners = (0..spec.refiner_layers)
            .map(|i| {
                BlockWeights::resident::<false>(
                    s,
                    spec,
                    0,
                    &format!("token_refiner.refiner_blocks.{i}"),
                    &mut base,
                    None,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if !wide_residual {
            blas.prepare_biased(
                u32::try_from(text_rows)?,
                u32::try_from(h)?,
                u32::try_from(spec.text_dim)?,
                vector(&context[1], s)?,
                LinearBiasMode::BeforeOutputRound,
            )?;
        }
        let mut work = BlockWork::new(s, spec, 0, rows)?;
        let mut text_work = BlockWork::new(s, spec, 0, text_rows)?;
        let wide_storage = if wide_residual {
            work.wide = Some(s.alloc_zeros::<f32>(rows * h)?);
            text_work.wide = Some(s.alloc_zeros::<f32>(text_rows * h)?);
            Some(ImageWide::new(s, rows * h, text_rows * h)?)
        } else {
            None
        };
        let flash = Flash::new(s.clone(), rows, spec.heads, spec.heads, spec.head_dim)?
            .with_full_single_probability()?;
        let text_flash = Flash::new(s.clone(), text_rows, spec.heads, spec.heads, spec.head_dim)?
            .with_full_single_probability()?;
        let x = s.alloc_zeros::<bf16>(if wide_residual { 0 } else { rows * h })?;
        let text = s.alloc_zeros::<bf16>(if wide_residual { 0 } else { text_rows * h })?;
        let scratch = s.alloc_zeros::<f32>(image_rows * h)?;
        let velocity = s.alloc_zeros::<f32>(image_rows * row_width)?;
        let rotary = upload_runtime_half(
            s,
            d.info.arch.fp16_stored_half(),
            "image_rotary",
            &rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids),
        )?;
        let fixed_non_ffn = (proj_in[0].len()
            + proj_in[1].len()
            + heads
                .iter()
                .map(|head| head[0].len() + head[1].len())
                .sum::<usize>()
            + scratch.len()
            + velocity.len())
            * 4
            + (context[0].len()
                + context[1].len()
                + final_norm.len()
                + norm_out.len()
                + x.len()
                + text.len()
                + rotary.len())
                * 2
            + refiners
                .iter()
                .map(BlockWeights::device_bytes)
                .sum::<usize>()
            + wide_storage.as_ref().map_or(0, ImageWide::device_bytes)
            + work.non_ffn_device_bytes()
            + text_work.device_bytes()
            + flash.allocated_bytes()
            + text_flash.allocated_bytes();
        verify_fixed(fixed_non_ffn, work.ffn_device_bytes())?;
        blas.bind_workspace(bound_ffn.plan.workspace)?;
        let residual = match &wide_storage {
            Some(wide) => (pointer(&wide.x, s), wide.x.len() * 4),
            None => (pointer(&x, s), x.len() * 2),
        };
        work.bind_ffn::<false>((s, blas), (spec, ffn_profile), bound_ffn.plan, residual)?;
        s.synchronize()?;
        #[cfg(not(test))]
        let _ = placement_facts;
        let tier = bind_layers(
            StageLayers {
                component: "dit",
                source_layers: &sizing.source_layers,
                roles: &LINEAR_ROLES,
                visits: Some(visits),
                workers: dit_workers,
                upload_slot: false,
                in_place: true,
                deferred_host: true,
            },
            (d, budget),
            &mut base,
            plan,
            shared,
            name,
        )?;
        let blocks = load_dense_blocks::<false>(
            (d, budget),
            spec,
            &sizing.layers,
            tier.as_ref(),
            &mut base,
            (0, None),
        )?;
        s.synchronize()?;
        require_resident_norms(s, &blocks, &norm_out, h)?;
        if wide_residual {
            super::platform::prepare_image_wide(blas, spec, text_rows, s, &context[1], &text_work)?;
        }
        #[cfg(feature = "cuda")]
        if !wide_residual {
            qualify_projections(&blocks, &refiners, &work, blas, &context[0], true)?;
        }
        Ok(Self {
            lengths: BTreeMap::new(),
            text_rows,
            image_rows,
            reference_rows,
            row_width,
            wide: wide_storage,
            proj_in,
            heads,
            context,
            final_norm,
            norm_out,
            refiners,
            blocks,
            tier,
            ffn_plan: bound_ffn.plan,
            #[cfg(test)]
            placement: placement_facts,
            rotary,
            x,
            work,
            flash,
            text,
            text_work,
            text_flash,
            scratch,
            velocity,
            update: DitUpdateKernels::load(s)?,
        })
    }

    fn prepare_lengths(
        &mut self,
        d: &Device,
        blas: &mut Blas,
        spec: &H3Spec,
        profile: &FfnBlockProfile,
        capacity: ImageCapacity,
    ) -> Result<()> {
        let s = &d.stream;
        self.work.reserve_image_ffn(s, spec.ffn, capacity.main)?;
        self.text_work
            .reserve_image_ffn(s, spec.ffn, [capacity.refiner; 2])?;
        ensure!(
            self.work.ffn_device_bytes() + self.text_work.ffn_device_bytes() + capacity.workspace
                == capacity.bytes(spec.ffn)?,
            "mixed image FFN storage differs from admission"
        );
        let primary = self.text_rows;
        let lengths: Vec<_> = self.lengths.range(..primary).map(|(&n, _)| n).collect();
        for n in lengths {
            let started = crate::backend::diagnostics_enabled().then(std::time::Instant::now);
            self.select_length(s, blas, spec, n)?;
            if self.wide.is_none() {
                blas.prepare_biased(
                    u32::try_from(n)?,
                    u32::try_from(spec.hidden)?,
                    u32::try_from(spec.text_dim)?,
                    vector(&self.context[1], s)?,
                    LinearBiasMode::BeforeOutputRound,
                )?;
            }
            blas.bind_workspace(self.ffn_plan.workspace)?;
            self.work
                .prepare_ffn::<false>(blas, spec, profile, self.ffn_plan)?;
            if self.wide.is_some() {
                platform::prepare_image_wide(blas, spec, n, s, &self.context[1], &self.text_work)?;
            }
            #[cfg(feature = "cuda")]
            if self.wide.is_none() {
                qualify_projections(
                    &self.blocks,
                    &self.refiners,
                    &self.work,
                    blas,
                    &self.context[0],
                    true,
                )?;
            }
            ensure!(
                blas.workspace_bytes() <= capacity.workspace,
                "image L={n} workspace exceeds admission by {} bytes",
                blas.workspace_bytes() - capacity.workspace
            );
            if let Some(t) = started {
                eprintln!(
                    "H3_IMAGE_LENGTH L={n} qualify_ns={}",
                    t.elapsed().as_nanos()
                );
            }
        }
        self.select_length(s, blas, spec, primary)
    }

    fn select_length(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        spec: &H3Spec,
        n: usize,
    ) -> Result<()> {
        let target = self
            .lengths
            .get(&n)
            .with_context(|| format!("image projection plan missing L={n}"))?;
        let ffn = target.ffn;
        ensure!(
            ffn.rows == self.image_rows + n,
            "image projection plan length mismatch L={n}"
        );
        self.work
            .image_views(s, spec, ffn.rows, ffn.plan.chunk, ffn.plan.storage)?;
        self.text_work
            .image_views(s, spec, n, ffn_chunk(n), FfnStorage::Owned)?;
        blas.exchange_projections(&self.lengths[&self.text_rows].projections);
        blas.exchange_projections(&target.projections);
        self.text_rows = n;
        self.ffn_plan = ffn.plan;
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn change_layout(
        &mut self,
        d: &Device,
        blas: &Blas,
        spec: &H3Spec,
        layout: &ImageLayout,
    ) -> Result<()> {
        let n = layout.text_indices.len();
        ensure!(
            layout.image_indices.len() == self.image_rows
                && layout.reference_rows == 0
                && self.reference_rows == 0
                && layout.position_ids.len() == n + self.image_rows
                && layout.position_ids[n][0] == n as f64,
            "invalid mixed image layout L={n}"
        );
        let mut table = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids);
        if d.info.arch.fp16_stored_half() {
            crate::format::tensors::bf16_table_to_runtime_half("image_rotary", &mut table)?;
        }
        ensure!(
            table.len() <= self.rotary.len(),
            "image rotary capacity L={n}"
        );
        self.select_length(&d.stream, blas, spec, n)?;
        d.stream
            .memcpy_htod(&table, &mut self.rotary.slice_mut(..table.len()))?;
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::gpu::models::minimax_h3) fn check_wrong_length(
        &mut self,
        d: &Device,
        blas: &Blas,
        spec: &H3Spec,
        layout: &ImageLayout,
    ) -> Result<()> {
        let (&short, _) = self
            .lengths
            .first_key_value()
            .context("missing shortest length")?;
        let (&long, _) = self
            .lengths
            .last_key_value()
            .context("missing longest length")?;
        ensure!(
            short != long && layout.text_indices.len() == short,
            "length control needs shortest layout"
        );
        let mut wrong = layout.clone();
        wrong.position_ids[short][0] = long as f64;
        let err = self
            .change_layout(d, blas, spec, &wrong)
            .expect_err("wrong image time accepted");
        ensure!(
            err.to_string().contains("invalid mixed image layout"),
            "image time control: {err:#}"
        );
        let mut wrong = self.lengths.remove(&long).context("missing longer plan")?;
        let plan = self
            .lengths
            .get_mut(&short)
            .context("missing shorter plan")?;
        std::mem::swap(plan, &mut wrong);
        let err = self
            .select_length(&d.stream, blas, spec, short)
            .expect_err("wrong projection length accepted");
        std::mem::swap(
            self.lengths
                .get_mut(&short)
                .context("missing shorter plan")?,
            &mut wrong,
        );
        self.lengths.insert(long, wrong);
        ensure!(
            err.to_string().contains("plan length mismatch"),
            "length control: {err:#}"
        );
        println!(
            "H3_IMAGE_MIXED_CONTROL time_rejected=true plan_rejected=true short={short} long={long}"
        );
        Ok(())
    }

    pub(crate) fn sample_host(
        &mut self,
        context: &BlockContext<'_>,
        modulation: (&AdalnTable, &AdalnPlan),
        schedule: &ImageSchedule,
        (rows, text): (&[f32], &[bf16]),
        captured: ImageCaptured<'_>,
    ) -> Result<Vec<f32>> {
        let mut image_rows = context.s.clone_htod(rows)?;
        let text = context.s.clone_htod(text)?;
        self.sample(
            context,
            modulation,
            schedule,
            &mut image_rows,
            &text,
            captured,
        )?;
        let out = context.s.clone_dtoh(&image_rows)?;
        ensure!(
            out.len() == rows.len() && out.iter().all(|v| v.is_finite()),
            "non-finite image sample"
        );
        Ok(out)
    }

    /// `x = r * x + (1 - r) * (x + sigma * v)` on the generated image rows. Reference rows stay put.
    pub(in crate::backend::gpu::models::minimax_h3) fn euler(
        &self,
        s: &Arc<CudaStream>,
        image: &CudaSlice<f32>,
        schedule: &ImageSchedule,
        k: usize,
    ) -> Result<()> {
        let width = self.row_width;
        let offset = self.reference_rows * width;
        let count = (self.image_rows - self.reference_rows) * width;
        ensure!(
            k + 1 < schedule.sigmas.len()
                && offset + count <= image.len()
                && offset + count <= self.velocity.len(),
            "image Euler extent"
        );
        let sigma = schedule.sigmas[k];
        let sigma_next = schedule.sigmas[k + 1];
        ensure!(sigma > 0.0 && sigma_next >= 0.0, "image sigma {sigma}");
        let ratio = sigma_next / sigma;
        unsafe {
            s.launch_builder(&self.update.euler)
                .arg(&(pointer(image, s) + 4 * offset as u64))
                .arg(&(pointer(&self.velocity, s) + 4 * offset as u64))
                .arg(&(count as u64))
                .arg(&sigma)
                .arg(&ratio)
                .arg(&(1.0f32 - ratio))
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// One evaluation. Head `head` writes the velocity of every image row into `self.velocity`.
    pub(crate) fn step(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        head: usize,
        inputs: &ImageStepInputs<'_>,
    ) -> Result<()> {
        if self.wide.is_some() {
            return self.step_wide(c, adaln, (pairs, timesteps), head, inputs);
        }
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (s, spec) = (c.s, c.spec);
        let h = spec.hidden;
        let (text_rows, image_rows, rows) = (
            self.text_rows,
            self.image_rows,
            self.text_rows + self.image_rows,
        );
        ensure!(
            head < self.heads.len()
                && inputs.image.len() == image_rows * self.row_width
                && inputs.text.len() == text_rows * spec.text_dim
                && inputs.row_pairs.len() == rows
                && inputs.row_timesteps.len() == rows,
            "image evaluation inputs differ from the layout"
        );
        let fp16_batch = Fp16StoreBatch::begin(c.kernels.fp16_store, s, "image_step")?;
        fp16_batch.arm(
            s,
            &[
                (&c.kernels.norm_module, "norm"),
                (&c.kernels.act_module, "act"),
                (&c.kernels.modulate_module, "modulate"),
                (&self.update.vision_ops, "vision_ops"),
            ],
        )?;
        c.blas.linear_biased(
            matrix(&self.context[0], s, h, spec.text_dim)?,
            vector(&self.context[1], s)?,
            matrix(inputs.text, s, text_rows, spec.text_dim)?,
            &mut TensorMut(matrix(&self.text, s, text_rows, h)?),
            LinearBiasMode::BeforeOutputRound,
        )?;
        for refiner in &self.refiners {
            block_forward::<false>(
                c,
                &mut self.text_flash,
                refiner,
                &Conditioning::Plain,
                &mut self.text,
                &mut self.text_work,
            )?;
        }
        c.kernels.rms_norm_f32(
            s,
            NormRows {
                input: pointer(&self.text, s),
                weight: pointer(&self.final_norm, s),
                output: pointer(&self.x, s),
                rows: text_rows,
                dim: h,
                threads: HIDDEN_NORM_THREADS,
                eps: spec.final_norm_eps,
            },
        )?;
        projection_product(
            s,
            c.blas,
            &self.proj_in,
            (inputs.image, 0),
            (&self.scratch, image_rows),
        )?;
        place_projection(
            s,
            &self.update.input_placement,
            &self.scratch,
            &self.proj_in[1],
            &self.x,
            [image_rows, 0, 0, text_rows],
            (c.kernels.fp16_store, &self.update.vision_ops),
        )?;
        let block_rows = 6 * h * pairs as usize;
        let head_rows = HeadRows::new(
            pointer(&self.scratch, s),
            self.scratch.len(),
            rows,
            text_rows,
            h,
        )?;
        let sources = Scale2Sources {
            head_rows,
            hidden: h,
            block_rows,
            pairs,
            timesteps,
            norm_eps: spec.norm_eps,
            final_eps: spec.final_norm_eps,
            table: pointer(&adaln.blocks, s),
            block_table_len: adaln.blocks.len(),
            norm_out_weight: pointer(&self.norm_out, s),
            norm_out_table: pointer(&adaln.norm_out, s),
            norm_table_len: adaln.norm_out.len(),
            row_pairs: pointer(inputs.row_pairs, s),
            row_timesteps: pointer(inputs.row_timesteps, s),
        };
        let fuse = fuse_cross_block(c.kernels);
        let mut fused_norm_out = false;
        self.work.skip_norm1 = false;
        for layer in 0..self.blocks.len() {
            let in_place = self.blocks[layer].is_in_place();
            if let Some(tier) = self.tier.as_mut() {
                if in_place {
                    let at = tier.ready()?.begin_in_place(layer)?;
                    self.blocks[layer].bind_in_place(at)?;
                } else {
                    tier.ready()?.begin(layer, s)?;
                }
            }
            let modulation = Modulation {
                table: &adaln.blocks,
                offset: layer * block_rows,
                entries: pairs,
                index: inputs.row_pairs,
            };
            let tail = if fuse {
                scale2_tail(&self.blocks, layer, &sources)?
            } else {
                None
            };
            fused_norm_out |= tail.as_ref().is_some_and(|tail| !tail.arms_norm1);
            let result = block_forward_tail::<false>(
                c,
                &mut self.flash,
                &self.blocks[layer],
                &Conditioning::Modulated {
                    rotary: &self.rotary,
                    modulation: &modulation,
                },
                &mut self.x,
                &mut self.work,
                tail,
            );
            if let Some(tier) = self.tier.as_mut() {
                if in_place {
                    self.blocks[layer].unbind_in_place()?;
                    tier.ready()?.end_in_place(layer, s)?;
                } else {
                    tier.ready()?.end(layer, s)?;
                }
            }
            result?;
        }
        if !fused_norm_out {
            ensure!(
                adaln.norm_out.len() == timesteps as usize * 2 * h,
                "output-norm table extent"
            );
            let table = pointer(&adaln.norm_out, s);
            let norm = GatedAddRms {
                x: pointer(&self.x, s),
                y: 0,
                gate: 0,
                gate_index: 0,
                gate_stride: 0,
                gate_entries: 0,
                weight: pointer(&self.norm_out, s),
                output: head_rows.ptr,
                shift: table,
                scale: table + 2 * h as u64,
                norm_index: pointer(inputs.row_timesteps, s),
                norm_stride: 2 * h,
                norm_entries: timesteps,
                rows,
                dim: h,
                eps: spec.final_norm_eps,
            };
            c.kernels.terminal_norm(s, &norm, head_rows, false)?;
        }
        projection(
            c.s,
            c.blas,
            &self.update.bias,
            &self.heads[head],
            (&self.scratch, 0),
            (&self.velocity, image_rows),
        )?;
        fp16_batch.finish(s)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn step_wide(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        head: usize,
        inputs: &ImageStepInputs<'_>,
    ) -> Result<()> {
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (s, spec) = (c.s, c.spec);
        let h = spec.hidden;
        let (text_rows, image_rows, rows) = (
            self.text_rows,
            self.image_rows,
            self.text_rows + self.image_rows,
        );
        ensure!(
            head < self.heads.len()
                && inputs.image.len() == image_rows * self.row_width
                && inputs.text.len() == text_rows * spec.text_dim
                && inputs.row_pairs.len() == rows
                && inputs.row_timesteps.len() == rows,
            "image evaluation inputs differ from the layout"
        );
        let fp16_batch = Fp16StoreBatch::begin(c.kernels.fp16_store, s, "image_step")?;
        fp16_batch.arm(
            s,
            &[
                (&c.kernels.norm_module, "norm"),
                (&c.kernels.act_module, "act"),
                (&c.kernels.modulate_module, "modulate"),
                (&self.update.vision_ops, "vision_ops"),
            ],
        )?;
        let (text_residual, packed, scale) = {
            let wide = self.wide.as_ref().context("sm75 F32 residual")?;
            (
                pointer(&wide.text, s),
                pointer(&wide.x, s),
                pointer(&wide.scale, s),
            )
        };
        let arm = |work: &mut BlockWork, residual: u64| -> Result<()> {
            let out = pointer(work.wide.as_ref().context("sm75 F32 output buffer")?, s);
            work.wide_launch = Some(WideResidual {
                x: residual,
                out,
                max_abs: scale,
                alpha: scale + 4,
                beta: scale + 8,
            });
            Ok(())
        };
        arm(&mut self.text_work, text_residual)?;
        c.blas.linear_biased_f32(
            matrix(&self.context[0], s, h, spec.text_dim)?,
            vector(&self.context[1], s)?,
            matrix(inputs.text, s, text_rows, spec.text_dim)?,
            &mut TensorMut(f32_matrix(text_residual, text_rows, h)?),
        )?;
        for refiner in &self.refiners {
            block_forward::<false>(
                c,
                &mut self.text_flash,
                refiner,
                &Conditioning::Plain,
                &mut self.text,
                &mut self.text_work,
            )?;
        }
        c.kernels.rms_f32_store(
            s,
            NormRows {
                input: text_residual,
                weight: pointer(&self.final_norm, s),
                output: packed,
                rows: text_rows,
                dim: h,
                threads: HIDDEN_NORM_THREADS,
                eps: spec.final_norm_eps,
            },
        )?;
        projection_product(
            s,
            c.blas,
            &self.proj_in,
            (inputs.image, 0),
            (&self.scratch, image_rows),
        )?;
        let wide = self.wide.as_ref().context("sm75 F32 residual")?;
        ensure!(rows <= wide.x.len() / h, "wide input projection extent");
        let dst = packed + 4 * (text_rows * h) as u64;
        projection_bias(
            s,
            &self.update.bias,
            &self.proj_in[1],
            &self.scratch,
            dst,
            image_rows,
        )?;
        arm(&mut self.work, packed)?;
        let block_rows = 6 * h * pairs as usize;
        let head_rows = HeadRows::new(
            pointer(&self.scratch, s),
            self.scratch.len(),
            rows,
            text_rows,
            h,
        )?;
        let sources = Scale2Sources {
            head_rows,
            hidden: h,
            block_rows,
            pairs,
            timesteps,
            norm_eps: spec.norm_eps,
            final_eps: spec.final_norm_eps,
            table: pointer(&adaln.blocks, s),
            block_table_len: adaln.blocks.len(),
            norm_out_weight: pointer(&self.norm_out, s),
            norm_out_table: pointer(&adaln.norm_out, s),
            norm_table_len: adaln.norm_out.len(),
            row_pairs: pointer(inputs.row_pairs, s),
            row_timesteps: pointer(inputs.row_timesteps, s),
        };
        let fuse = fuse_cross_block(c.kernels);
        let mut fused_norm_out = false;
        self.work.skip_norm1 = false;
        for layer in 0..self.blocks.len() {
            let in_place = self.blocks[layer].is_in_place();
            if let Some(tier) = self.tier.as_mut() {
                if in_place {
                    let at = tier.ready()?.begin_in_place(layer)?;
                    self.blocks[layer].bind_in_place(at)?;
                } else {
                    tier.ready()?.begin(layer, s)?;
                }
            }
            let modulation = Modulation {
                table: &adaln.blocks,
                offset: layer * block_rows,
                entries: pairs,
                index: inputs.row_pairs,
            };
            let tail = if fuse {
                scale2_tail(&self.blocks, layer, &sources)?
            } else {
                None
            };
            fused_norm_out |= tail.as_ref().is_some_and(|tail| !tail.arms_norm1);
            let result = block_forward_tail::<false>(
                c,
                &mut self.flash,
                &self.blocks[layer],
                &Conditioning::Modulated {
                    rotary: &self.rotary,
                    modulation: &modulation,
                },
                &mut self.x,
                &mut self.work,
                tail,
            );
            if let Some(tier) = self.tier.as_mut() {
                if in_place {
                    self.blocks[layer].unbind_in_place()?;
                    tier.ready()?.end_in_place(layer, s)?;
                } else {
                    tier.ready()?.end(layer, s)?;
                }
            }
            result?;
        }
        if !fused_norm_out {
            ensure!(
                adaln.norm_out.len() == timesteps as usize * 2 * h,
                "output-norm table extent"
            );
            let table = pointer(&adaln.norm_out, s);
            let norm = GatedAddRms {
                x: packed,
                y: 0,
                gate: 0,
                gate_index: 0,
                gate_stride: 0,
                gate_entries: 0,
                weight: pointer(&self.norm_out, s),
                output: head_rows.ptr,
                shift: table,
                scale: table + 2 * h as u64,
                norm_index: pointer(inputs.row_timesteps, s),
                norm_stride: 2 * h,
                norm_entries: timesteps,
                rows,
                dim: h,
                eps: spec.final_norm_eps,
            };
            c.kernels.terminal_norm(s, &norm, head_rows, true)?;
        }
        projection(
            c.s,
            c.blas,
            &self.update.bias,
            &self.heads[head],
            (&self.scratch, 0),
            (&self.velocity, image_rows),
        )?;
        fp16_batch.finish(s)?;
        Ok(())
    }

    /// Six published evaluations. `image` is updated in place on the generated rows; reference rows stay put.
    /// `captured.0`, when present, receives the generated rows after each Euler update.
    /// `captured.1`, when present, replaces `image` before evaluation k.
    pub(crate) fn sample(
        &mut self,
        c: &BlockContext<'_>,
        adaln: (&AdalnTable, &AdalnPlan),
        schedule: &ImageSchedule,
        image: &mut CudaSlice<f32>,
        text: &CudaSlice<bf16>,
        captured: ImageCaptured<'_>,
    ) -> Result<()> {
        let (mut trace, entering) = captured;
        let (table, plan) = adaln;
        ensure!(
            self.work.chunk == self.ffn_plan.chunk,
            "bound image FFN plan chunk {} differs from work chunk {}",
            self.ffn_plan.chunk,
            self.work.chunk
        );
        let s = c.s;
        ensure!(
            plan.row_pairs.len() == schedule.timesteps.len()
                && schedule.sigmas.len() == schedule.timesteps.len() + 1,
            "image plan and schedule differ"
        );
        if let Some(steps) = trace.as_deref() {
            ensure!(steps.is_empty(), "image step trace is not empty");
        }
        if let Some(steps) = entering {
            ensure!(
                steps.len() == plan.row_pairs.len()
                    && steps.iter().all(|rows| {
                        rows.len() == image.len() && rows.iter().all(|value| value.is_finite())
                    }),
                "image entering rows"
            );
        }
        let counts = (
            u32::try_from(plan.pairs.len())?,
            u32::try_from(plan.timesteps.len())?,
        );
        let rows = self.text_rows + self.image_rows;
        validate_step_indices(&plan.row_pairs, &plan.row_timesteps, rows)?;
        let mut row_pairs = s.alloc_zeros::<u32>(rows)?;
        let mut row_timesteps = s.alloc_zeros::<u32>(rows)?;
        for k in 0..plan.row_pairs.len() {
            if let Some(steps) = entering {
                s.memcpy_htod(&steps[k], image)?;
            }
            s.memcpy_htod(&plan.row_pairs[k], &mut row_pairs)?;
            s.memcpy_htod(&plan.row_timesteps[k], &mut row_timesteps)?;
            self.step(
                c,
                table,
                counts,
                k,
                &ImageStepInputs {
                    image,
                    text,
                    row_pairs: &row_pairs,
                    row_timesteps: &row_timesteps,
                },
            )?;
            self.euler(s, image, schedule, k)?;
            if let Some(steps) = trace.as_deref_mut() {
                let width = self.row_width;
                let offset = self.reference_rows * width;
                let count = (self.image_rows - self.reference_rows) * width;
                let full = s.clone_dtoh(image)?;
                ensure!(offset + count <= full.len(), "image step trace extent");
                let rows = full[offset..offset + count].to_vec();
                ensure!(rows.iter().all(|v| v.is_finite()), "non-finite image step");
                steps.push(rows);
            }
        }
        s.synchronize()?;
        Ok(())
    }
}

pub(in crate::backend::gpu::models::minimax_h3) fn validate_step_indices(
    row_pairs: &[Vec<u32>],
    row_timesteps: &[Vec<u32>],
    rows: usize,
) -> Result<()> {
    ensure!(
        row_pairs.len() == row_timesteps.len(),
        "step index table counts differ"
    );
    for (step, (pairs, timesteps)) in row_pairs.iter().zip(row_timesteps).enumerate() {
        ensure!(
            pairs.len() == rows && timesteps.len() == rows,
            "step {step} index extent differs from layout rows {rows}"
        );
    }
    Ok(())
}
