use super::{
    Arc, Architecture, Blas, BlockWeights, CommonOpsRef, Context, CudaSlice, CudaStream, Device,
    DevicePtr, EncodedImages, GeluMode, ImageGrid, ModelSpec, MultimodalInput, PatchGrid,
    PatchPacking, PatchPositionBindings, PositionPlan, PushKernelArg, QkvWeights, Result, Scratch,
    SegmentPack, Tensor, TensorMut, VisionAttnBindings, VisionAttnOps, VisionAttnPlan,
    VisionGeometry, VisionIo, VisionMergerBindings, VisionMergerOps, VisionMergerPlan,
    VisionPositions, VisionSpec, VisionWeights, WeightCatalog, bail, bf16, dense, dense_at, ensure,
    grid, size_of, split_projection_views, stage_view,
};

pub(in crate::backend::gpu) struct LayerNormTower {
    pub(super) model: ModelSpec,
    pub(super) geometry: VisionGeometry,
    pub(super) weights: VisionWeights,
    pub(super) io: Arc<VisionIo>,
    pub(super) common: CommonOpsRef,
}

pub(in crate::backend::gpu) struct VisionPrefix {
    pub(super) positions: PositionPlan,
    pixels: CudaSlice<f32>,
    packed: CudaSlice<bf16>,
    patch_output: CudaSlice<bf16>,
    pub(super) hidden: CudaSlice<bf16>,
    /// Q38: four corner indices `[4, rows]`; MiniCPM: one learned-table id per row.
    indices: CudaSlice<i32>,
    bilinear: Option<BilinearTables>,
}

/// Q38 bilinear position tables and their interpolation trace buffer.
pub(super) struct BilinearTables {
    pub(super) coefficients: CudaSlice<f32>,
    pub(super) values: Option<CudaSlice<f32>>,
}

impl BilinearTables {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        coefficients: &[f32],
        elements: usize,
        trace: bool,
    ) -> Result<Self> {
        Ok(Self {
            coefficients: stream.clone_htod(coefficients)?,
            values: trace.then(|| stream.alloc_zeros(elements)).transpose()?,
        })
    }

    pub(super) fn trace_values(&self) -> Result<&CudaSlice<f32>> {
        self.values
            .as_ref()
            .context("pos_embeds trace buffer missing")
    }
}

pub(in crate::backend::gpu) struct LayerNormRequest {
    pub(super) prefix: VisionPrefix,
    pub(super) packing: PatchPacking,
    norm: CudaSlice<bf16>,
    pub(super) projections: CudaSlice<bf16>,
    pub(super) q: CudaSlice<bf16>,
    pub(super) k: CudaSlice<bf16>,
    pub(super) v: CudaSlice<bf16>,
    core: CudaSlice<bf16>,
    delta: CudaSlice<bf16>,
    features: CudaSlice<bf16>,
    pub(super) scratch: CudaSlice<u8>,
    pub(super) attention: VisionAttnPlan,
    pub(super) down: Option<DownTower>,
    merger: VisionMergerPlan,
    /// One plan and `[features, output]` buffer per deepstack tap.
    deepstack: Vec<(VisionMergerPlan, CudaSlice<bf16>)>,
}

/// Stages that exist only when an insert merger divides the tower in two row extents.
pub(in crate::backend::gpu) struct DownTower {
    pub(super) packing: PatchPacking,
    pub(super) window_packing: PatchPacking,
    pub(super) attention: VisionAttnPlan,
    pub(super) window: VisionAttnPlan,
    /// `[tower_rows, hidden]` tower output after the insert.
    pub(super) hidden: CudaSlice<bf16>,
    /// `[rows, hidden]` patch rows in window order, carrying the window-attention residual.
    gathered: CudaSlice<bf16>,
    /// `[tower_rows, hidden]` mean of each window's four rows.
    mean: CudaSlice<bf16>,
    /// `[rows]` source patch row of each window-ordered row.
    window_indices: CudaSlice<i32>,
    /// `[tower_rows]` source tower row of each merger-group row (4 per output row).
    merge_indices: CudaSlice<i32>,
    /// `[tower_rows, hidden]` post-layernorm rows gathered into merger groups.
    grouped: CudaSlice<bf16>,
}

/// Attention packings of one request: the patch tower, and the post-insert and window stages when
/// the model has an insert merger.
pub(super) struct VisionPackings {
    pub(super) tower: PatchPacking,
    pub(super) down: Option<PatchPacking>,
    pub(super) window: Option<PatchPacking>,
}

impl VisionPackings {
    pub(super) fn new(geometry: &VisionGeometry, grids: &[ImageGrid]) -> Result<Self> {
        let tower = PatchPacking::build(
            &grids
                .iter()
                .map(|g| PatchGrid { h: g.h, w: g.w })
                .collect::<Vec<_>>(),
        )?;
        if geometry.insert_layer.is_none() {
            return Ok(Self {
                tower,
                down: None,
                window: None,
            });
        }
        let merge = geometry.spec.merge;
        ensure!(
            geometry.insert_scale == merge * merge,
            "unsupported insert downsample: {}",
            geometry.insert_scale
        );
        let down = PatchPacking::build(
            &grids
                .iter()
                .map(|g| PatchGrid {
                    h: g.h / merge,
                    w: g.w / merge,
                })
                .collect::<Vec<_>>(),
        )?;
        ensure!(
            down.real_rows() * merge * merge == tower.real_rows(),
            "insert merger row count mismatch"
        );
        let mut windows = 0usize;
        for g in grids {
            ensure!(
                g.h.is_multiple_of(merge * merge) && g.w.is_multiple_of(merge * merge),
                "vision patch grid {}x{} is not divisible by {}",
                g.h,
                g.w,
                merge * merge
            );
            windows += (g.h / merge) as usize * (g.w / merge) as usize;
        }
        let window = PatchPacking::windows(windows)?;
        ensure!(
            window.real_rows() == tower.real_rows(),
            "window packing row count mismatch"
        );
        Ok(Self {
            tower,
            down: Some(down),
            window: Some(window),
        })
    }

    fn v_rows(&self) -> u32 {
        let mut rows = self.tower.padded_rows();
        for packing in [self.down.as_ref(), self.window.as_ref()]
            .into_iter()
            .flatten()
        {
            rows = rows.max(packing.padded_rows());
        }
        rows
    }
}

pub(super) fn tower_bytes(
    geometry: &VisionGeometry,
    packings: &VisionPackings,
    trace: bool,
) -> Result<(usize, usize)> {
    let packing = &packings.tower;
    let rows = packing.real_rows() as usize;
    let spec = geometry.spec;
    let hidden = geometry.hidden() as usize;
    let output = geometry.output() as usize;
    let merge = spec.merge as usize;
    let mut attention = 0u64;
    for candidate in [
        Some(packing),
        packings.down.as_ref(),
        packings.window.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        let workspace = VisionAttnOps::workspace(&spec, candidate)?;
        ensure!(
            workspace.alignment == 256,
            "vision attention scratch alignment mismatch"
        );
        attention = attention.max(workspace.bytes);
    }
    let tower_rows = rows / geometry.insert_scale as usize;
    let merger = VisionMergerOps::workspace(&spec, u32::try_from(tower_rows)?)?;
    ensure!(
        merger.alignment == 256,
        "vision merger scratch alignment mismatch"
    );
    let scratch = usize::try_from(attention.max(merger.bytes))?;
    let output_rows = tower_rows / (merge * merge);
    let extra_rows = if packings.down.is_some() {
        3 * tower_rows
    } else {
        0
    };
    let gathered = usize::from(packings.down.is_some());
    let work_slots = 4 + usize::from(geometry.spec.rope) + gathered;
    let payload = [
        prefix_bytes(rows, geometry, trace)?,
        geometry
            .projection_words(rows)?
            .checked_mul(size_of::<bf16>())
            .context("vision projection byte overflow")?,
        rows.checked_mul(work_slots * hidden * 2)
            .context("tower work overflow")?,
        (packings.v_rows() as usize)
            .checked_mul(hidden * 2)
            .context("padded V overflow")?,
        extra_rows
            .checked_mul(hidden * 2)
            .context("insert buffer overflow")?,
        output_rows
            .checked_mul(output * 2 * (1 + geometry.deepstack.map_or(0, |taps| taps.len())))
            .context("merger output overflow")?,
        packing
            .images()
            .checked_mul(16)
            .and_then(|n| n.checked_add(8))
            .context("packing tables overflow")?,
        scratch,
    ]
    .into_iter()
    .try_fold(0usize, |sum, n| {
        sum.checked_add(n).context("vision allocation overflow")
    })?;
    Ok((payload, scratch))
}

pub(in crate::backend::gpu) fn record(
    trace: &mut Option<&mut crate::format::trace::Trace>,
    stream: &Arc<CudaStream>,
    name: &str,
    buffer: &CudaSlice<bf16>,
    width: u32,
    rows: u32,
) -> Result<()> {
    if let Some(t) = trace.as_deref_mut() {
        let mut values = stream.clone_dtoh(buffer)?;
        let count = rows as usize * width as usize;
        ensure!(
            count <= values.len() && buffer.len().is_multiple_of(width as usize),
            "trace extent exceeds its buffer"
        );
        values.truncate(count);
        t.add(
            name.into(),
            vec![rows as usize, width as usize],
            values.into_iter().map(bf16::to_f32).collect(),
        )?;
    }
    Ok(())
}

pub(super) fn check_vision_budget(bytes: usize, free: usize, reserve: usize) -> Result<()> {
    ensure!(
        free.checked_sub(reserve).is_some_and(|n| bytes <= n),
        "vision request exceeds memory budget: required={bytes} free={free} reserve={reserve}"
    );
    Ok(())
}

pub(super) fn prefix_bytes(rows: usize, geometry: &VisionGeometry, trace: bool) -> Result<usize> {
    ensure!(rows > 0, "empty vision prefix");
    let hidden_bytes = if geometry.insert_layer.is_none() && !trace {
        4
    } else {
        8
    };
    let projection_bytes = super::backend::PREFIX_PROJECTION_BYTES_PER_HIDDEN;
    rows.checked_mul(
        geometry.patch as usize * 6
            + geometry.hidden() as usize * (hidden_bytes + projection_bytes)
            + 4 * 8,
    )
    .context("vision prefix byte overflow")
}

/// One stage's split-QKV pack: the projection planes, the head-major destinations and the packing.
pub(super) struct SplitStage<'a> {
    pub(super) inputs: [Tensor<bf16, 2>; 3],
    pub(super) packing: &'a PatchPacking,
    pub(super) rows: u32,
    pub(super) padded: u32,
    pub(super) q: &'a Tensor<bf16, 3>,
    pub(super) k_out: u64,
    pub(super) v: &'a Tensor<bf16, 3>,
}

/// One tower pass over a fixed row extent: the patch rows before an insert merger, the merged rows after.
pub(super) struct BlockStage<'a> {
    pub(super) rows: u32,
    pub(super) padded: u32,
    pub(super) packing: &'a PatchPacking,
    pub(super) attention: &'a VisionAttnPlan,
    /// Residual stream the blocks read and write.
    pub(super) hidden: &'a CudaSlice<bf16>,
}

pub(super) struct BlockBuffers<'a> {
    norm: &'a CudaSlice<bf16>,
    pub(super) qkv: &'a CudaSlice<bf16>,
    pub(super) mlp: &'a CudaSlice<bf16>,
    q: &'a CudaSlice<bf16>,
    k: &'a CudaSlice<bf16>,
    v: &'a CudaSlice<bf16>,
    core: &'a CudaSlice<bf16>,
    delta: &'a CudaSlice<bf16>,
}

impl LayerNormRequest {
    pub(super) fn block_buffers(&self) -> BlockBuffers<'_> {
        BlockBuffers {
            norm: &self.norm,
            qkv: &self.projections,
            mlp: &self.projections,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            core: &self.core,
            delta: &self.delta,
        }
    }
}

pub(super) struct BlockRun<'a> {
    pub(super) stage: &'a BlockStage<'a>,
    pub(super) buffers: &'a BlockBuffers<'a>,
    pub(super) scratch: Scratch,
    pub(super) block: &'a BlockWeights,
    pub(super) index: usize,
}

impl LayerNormTower {
    /// Moves every deepstack tap one encoder block later.
    #[cfg(test)]
    pub(in crate::backend::gpu) fn shift_deepstack_taps(&mut self) -> Result<()> {
        let taps = self
            .geometry
            .deepstack
            .as_mut()
            .context("tower has no deepstack taps")?;
        for tap in taps {
            *tap += 1;
        }
        Ok(())
    }
    pub(in crate::backend::gpu) fn request_bytes(
        model: &ModelSpec,
        input: &MultimodalInput<'_>,
        capacity: usize,
        trace: bool,
    ) -> Result<usize> {
        input.validate(model, capacity)?;
        let geometry = VisionGeometry::from_model(model)?;
        let packings = VisionPackings::new(&geometry, input.grids)?;
        Ok(tower_bytes(&geometry, &packings, trace)?.0)
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn per_image_request_bytes(
        model: &ModelSpec,
        input: &MultimodalInput<'_>,
        capacity: usize,
    ) -> Result<usize> {
        ensure!(
            model
                .vision
                .as_ref()
                .is_some_and(|v| v.unified.is_none() && v.axial.is_none()),
            "per-image vision requires a LayerNorm tower"
        );
        let plan = input.validate(model, capacity)?;
        let geometry = VisionGeometry::from_model(model)?;
        let peak = input.grids.iter().try_fold(0usize, |m, &g| {
            Ok::<_, anyhow::Error>(
                m.max(tower_bytes(&geometry, &VisionPackings::new(&geometry, &[g])?, false)?.0),
            )
        })?;
        plan.feature_rows()
            .checked_mul(geometry.output() as usize * size_of::<bf16>())
            .and_then(|f| peak.checked_add(f))
            .context("per-image vision request bytes overflow")
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn encode_per_image(
        &self,
        (device, blas): (&Device, &mut Blas),
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
        reserve: usize,
    ) -> Result<EncodedImages> {
        ensure!(
            self.geometry.deepstack.is_none() && self.geometry.insert_layer.is_none(),
            "per-image vision encoding requires a flat LayerNorm tower"
        );
        let vision = self
            .model
            .vision
            .as_ref()
            .context("vision config missing")?;
        let patch_elems = vision.patch_elements(self.model.architecture)?;
        let (width, stream) = (self.geometry.output() as usize, &device.stream);
        let mut features = stream.alloc_zeros::<bf16>(positions.feature_rows() * width)?;
        let (mut pix_off, mut feat_off) = (0usize, 0usize);
        for grid in input.grids {
            let (patches, feat_rows) = (grid.patch_rows()?, grid.feature_rows(vision.merge)?);
            let mut ids = vec![vision.image_token; feat_rows + 2];
            (ids[0], ids[feat_rows + 1]) = (vision.start_token, vision.end_token);
            let mut mods = vec![1u8; feat_rows + 2];
            (mods[0], mods[feat_rows + 1]) = (0, 0);
            let single = MultimodalInput {
                input_ids: &ids,
                modality_ids: &mods,
                pixel_values: &input.pixel_values[pix_off..pix_off + patches * patch_elems],
                grids: std::slice::from_ref(grid),
                audio: &[],
            };
            let single_plan = single.validate(&self.model, ids.len())?;
            let req = self.prepare(device, blas, &single, single_plan, reserve, false)?;
            let enc = self.encode(stream, blas, req, None)?;
            stream.memcpy_dtod(
                &enc.features,
                &mut features.slice_mut(feat_off * width..(feat_off + feat_rows) * width),
            )?;
            stream.synchronize()?;
            (pix_off, feat_off) = (pix_off + patches * patch_elems, feat_off + feat_rows);
        }
        EncodedImages::new(positions, features, self.io.clone())
    }
    pub(in crate::backend::gpu) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
        reserve: usize,
        trace: bool,
    ) -> Result<LayerNormRequest> {
        let packings = VisionPackings::new(&self.geometry, input.grids)?;
        let packing = packings.tower.clone();
        ensure!(
            packing.real_rows() as usize == positions.patch_rows(),
            "patch packing/input mismatch"
        );
        let (bytes, scratch_bytes) = tower_bytes(&self.geometry, &packings, trace)?;
        let (free, _) = device.ctx.mem_get_info()?;
        check_vision_budget(bytes, free, reserve)?;
        let rows = packing.real_rows();
        let padded = packing.padded_rows();
        let geometry = self.geometry;
        let spec = geometry.spec;
        let hidden = geometry.hidden();
        let output = geometry.output();
        let merge = spec.merge;
        let tower_rows = rows / geometry.insert_scale;
        let s = &device.stream;
        let prefix = self.prepare_prefix(device, blas, input, positions, reserve, trace)?;
        let vrows = packings.v_rows();
        let norm = s.alloc_zeros(rows as usize * hidden as usize)?;
        let projections = s.alloc_zeros(geometry.projection_words(rows as usize)?)?;
        let q = s.alloc_zeros(rows as usize * hidden as usize)?;
        let k = s.alloc_zeros(if spec.rope {
            rows as usize * hidden as usize
        } else {
            0
        })?;
        let k_buf = if spec.rope { &k } else { &q };
        let v = s.alloc_zeros(vrows as usize * hidden as usize)?;
        let core = s.alloc_zeros(rows as usize * hidden as usize)?;
        let delta = s.alloc_zeros(rows as usize * hidden as usize)?;
        let features =
            s.alloc_zeros(tower_rows as usize / (merge * merge) as usize * output as usize)?;
        let scratch = s.alloc_zeros(scratch_bytes)?;
        let block_canonical = u32::try_from(super::CANONICAL_VISION_ROWS)?;
        let down_canonical = (block_canonical / self.geometry.insert_scale).max(1);
        for (index, block) in self.weights.blocks.iter().enumerate() {
            let (stage_rows, stage_canonical) = match self.geometry.insert_layer {
                Some(insert) if index as u32 > insert => (tower_rows, down_canonical),
                _ => (rows, block_canonical),
            };
            match &block.qkv {
                QkvWeights::Fused(weight) => {
                    weight.prepare_invariant(s, blas, stage_rows, stage_canonical)?
                }
                QkvWeights::Split(split) => {
                    for weight in [&split.q, &split.k, &split.v] {
                        weight.prepare_invariant(s, blas, stage_rows, stage_canonical)?;
                    }
                }
            }
            for weight in [&block.projection, &block.fc1, &block.fc2] {
                weight.prepare_invariant(s, blas, stage_rows, stage_canonical)?;
            }
        }
        let attention = VisionAttnOps::prepare(
            device,
            &spec,
            &packings.tower,
            VisionAttnBindings {
                q_in: dense(&q, s, [spec.hq, rows, spec.d])?,
                k_in: dense(k_buf, s, [spec.hq, rows, spec.d])?,
                v: stage_view(&v, s, [spec.hq, packing.padded_rows(), spec.d])?,
                o: TensorMut(dense(&core, s, [rows, spec.hq, spec.d])?),
            },
        )?;
        let down = match (
            packings.down.as_ref(),
            packings.window.as_ref(),
            self.weights.window.as_ref(),
        ) {
            (Some(down_packing), Some(window_packing), Some(window_weights)) => {
                let gathered = s.alloc_zeros(rows as usize * hidden as usize)?;
                let down_hidden = s.alloc_zeros(tower_rows as usize * hidden as usize)?;
                let mean = s.alloc_zeros(tower_rows as usize * hidden as usize)?;
                let down_attention = VisionAttnOps::prepare(
                    device,
                    &spec,
                    down_packing,
                    VisionAttnBindings {
                        q_in: stage_view(&q, s, [spec.hq, tower_rows, spec.d])?,
                        k_in: stage_view(k_buf, s, [spec.hq, tower_rows, spec.d])?,
                        v: stage_view(&v, s, [spec.hq, down_packing.padded_rows(), spec.d])?,
                        o: TensorMut(stage_view(&core, s, [tower_rows, spec.hq, spec.d])?),
                    },
                )?;
                let window_attention = VisionAttnOps::prepare(
                    device,
                    &spec,
                    window_packing,
                    VisionAttnBindings {
                        q_in: dense(&q, s, [spec.hq, rows, spec.d])?,
                        k_in: dense(k_buf, s, [spec.hq, rows, spec.d])?,
                        v: stage_view(&v, s, [spec.hq, window_packing.padded_rows(), spec.d])?,
                        o: TensorMut(dense(&core, s, [rows, spec.hq, spec.d])?),
                    },
                )?;
                for weight in [
                    &window_weights.q,
                    &window_weights.k,
                    &window_weights.v,
                    &window_weights.projection,
                ] {
                    weight.prepare_invariant(s, blas, rows, block_canonical)?;
                }
                for weight in [&window_weights.fc1, &window_weights.fc2] {
                    weight.prepare_invariant(s, blas, tower_rows, down_canonical)?;
                }
                let gather = crate::media::vision_input::window_gather(input.grids, merge)?;
                ensure!(
                    gather.indices.len() == rows as usize
                        && gather.cu_seqlens == window_packing.cu_seqlens().to_vec(),
                    "window gather and packing disagree"
                );
                let window_indices: Vec<i32> = gather
                    .indices
                    .iter()
                    .map(|&row| i32::try_from(row).context("window index exceeds i32"))
                    .collect::<Result<_>>()?;
                let window_indices = s.clone_htod(&window_indices)?;
                let row_grids: Vec<(u32, u32)> = input
                    .grids
                    .iter()
                    .map(|g| (g.h / merge, g.w / merge))
                    .collect();
                let groups = crate::media::vision_input::merge_groups(&row_grids, merge)?;
                ensure!(
                    groups.len() == tower_rows as usize,
                    "merger group map extent mismatch"
                );
                let merge_indices: Vec<i32> = groups
                    .iter()
                    .map(|&row| i32::try_from(row).context("merger group row exceeds i32"))
                    .collect::<Result<_>>()?;
                let merge_indices = s.clone_htod(&merge_indices)?;
                let grouped = s.alloc_zeros(tower_rows as usize * hidden as usize)?;
                Some(DownTower {
                    packing: down_packing.clone(),
                    window_packing: window_packing.clone(),
                    attention: down_attention,
                    window: window_attention,
                    hidden: down_hidden,
                    gathered,
                    mean,
                    window_indices,
                    merge_indices,
                    grouped,
                })
            }
            (None, None, None) => None,
            _ => bail!("insert merger packings and weights disagree"),
        };
        let m = &self.weights.merger;
        let merger_input = match down.as_ref() {
            Some(tower) => &tower.grouped,
            None => &prefix.hidden,
        };
        let norm_width = match spec.merger_norm {
            crate::backend::gpu::models::vision::binder::MergerNorm::PerPatch => hidden,
            crate::backend::gpu::models::vision::binder::MergerNorm::Grouped => spec.merger_fc1,
        };
        let merger = VisionMergerOps::prepare(
            &spec,
            VisionMergerBindings {
                x: stage_view(merger_input, s, [tower_rows, hidden])?,
                norm_w: dense(&m.norm.weight, s, [norm_width])?,
                norm_b: dense(&m.norm.bias, s, [norm_width])?,
                fc1_w: dense(&m.fc1.weight, s, m.fc1.shape)?,
                fc1_b: dense(&m.fc1.bias, s, [spec.merger_fc1])?,
                fc2_w: dense(&m.fc2.weight, s, m.fc2.shape)?,
                fc2_b: dense(&m.fc2.bias, s, [output])?,
                out: TensorMut(dense(&features, s, [tower_rows / (merge * merge), output])?),
            },
            self.common.clone(),
            blas,
        )?;
        ensure!(
            down.is_none() || self.weights.deepstack.is_empty(),
            "deepstack taps with an insert merger are not bound"
        );
        let grouped = crate::backend::gpu::models::vision::binder::VisionSpec {
            merger_norm: crate::backend::gpu::models::vision::binder::MergerNorm::Grouped,
            ..spec
        };
        let deepstack = self
            .weights
            .deepstack
            .iter()
            .map(|m| {
                let out = s.alloc_zeros(
                    tower_rows as usize / (merge * merge) as usize * output as usize,
                )?;
                let plan = VisionMergerOps::prepare(
                    &grouped,
                    VisionMergerBindings {
                        x: stage_view(&prefix.hidden, s, [tower_rows, hidden])?,
                        norm_w: dense(&m.norm.weight, s, [spec.merger_fc1])?,
                        norm_b: dense(&m.norm.bias, s, [spec.merger_fc1])?,
                        fc1_w: dense(&m.fc1.weight, s, m.fc1.shape)?,
                        fc1_b: dense(&m.fc1.bias, s, [spec.merger_fc1])?,
                        fc2_w: dense(&m.fc2.weight, s, m.fc2.shape)?,
                        fc2_b: dense(&m.fc2.bias, s, [output])?,
                        out: TensorMut(dense(&out, s, [tower_rows / (merge * merge), output])?),
                    },
                    self.common.clone(),
                    blas,
                )?;
                Ok((plan, out))
            })
            .collect::<Result<Vec<_>>>()?;
        s.synchronize()?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"vision_memory_plan": {
                    "rows":rows,"padded_rows":padded,"images":packing.images(),
                    "payload_bytes":bytes,"operator_scratch_bytes":scratch_bytes,"free_bytes":free,"reserve_bytes":reserve
                }})
            );
        }
        Ok(LayerNormRequest {
            prefix,
            packing,
            norm,
            projections,
            q,
            k,
            v,
            core,
            delta,
            features,
            scratch,
            attention,
            down,
            merger,
            deepstack,
        })
    }

    pub(in crate::backend::gpu) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        mut request: LayerNormRequest,
        mut trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<EncodedImages> {
        let launched = (|| -> Result<()> {
            self.run_prefix(stream, blas, &mut request.prefix, trace.is_some())?;
            let geometry = self.geometry;
            let spec = geometry.spec;
            let width = geometry.hidden();
            let rows = request.packing.real_rows();
            let tower_rows = rows / geometry.insert_scale;
            for (name, buffer, record_width, record_rows) in [
                (
                    "pixel_values_bf16",
                    &request.prefix.packed,
                    geometry.patch,
                    rows,
                ),
                (
                    "after_patch_embed",
                    &request.prefix.patch_output,
                    width,
                    rows,
                ),
                ("after_pos_add", &request.prefix.hidden, width, rows),
            ] {
                record(&mut trace, stream, name, buffer, record_width, record_rows)?;
            }
            if let (Some(t), Some(bilinear)) =
                (trace.as_deref_mut(), request.prefix.bilinear.as_ref())
            {
                t.add(
                    "pos_embeds".into(),
                    vec![rows as usize, width as usize],
                    stream.clone_dtoh(bilinear.trace_values()?)?,
                )?;
            }
            let (scratch_ptr, _hold) = request.scratch.device_ptr(stream);
            let scratch = || Scratch {
                ptr: scratch_ptr,
                bytes: request.scratch.len() as u64,
            };
            let buffers = request.block_buffers();
            let mut stage = BlockStage {
                rows,
                padded: request.packing.padded_rows(),
                packing: &request.packing,
                attention: &request.attention,
                hidden: &request.prefix.hidden,
            };
            for (index, block) in self.weights.blocks.iter().enumerate() {
                if let (Some(tower), Some(insert)) = (request.down.as_ref(), geometry.insert_layer)
                    && index == insert as usize + 1
                {
                    stage = BlockStage {
                        rows: tower_rows,
                        padded: tower.packing.padded_rows(),
                        packing: &tower.packing,
                        attention: &tower.attention,
                        hidden: &tower.hidden,
                    };
                }
                self.run_block(
                    stream,
                    blas,
                    BlockRun {
                        stage: &stage,
                        buffers: &buffers,
                        scratch: scratch(),
                        block,
                        index,
                    },
                    &mut trace,
                )?;
                if let Some(k) = geometry
                    .deepstack
                    .and_then(|taps| taps.iter().position(|&tap| tap as usize == index))
                {
                    let (plan, out) = request
                        .deepstack
                        .get(k)
                        .context("deepstack merger missing")?;
                    VisionMergerOps::run(plan, stream, blas, scratch())?;
                    record(
                        &mut trace,
                        stream,
                        &format!("deepstack_{k}_out"),
                        out,
                        geometry.output(),
                        rows / (spec.merge * spec.merge),
                    )?;
                }
                if Some(index as u32) == geometry.insert_layer {
                    let insert = u32::try_from(index)?;
                    record(
                        &mut trace,
                        stream,
                        &format!("vision_layer_{insert:02}_out"),
                        stage.hidden,
                        width,
                        rows,
                    )?;
                    self.run_insert(stream, blas, &request, &buffers, scratch())?;
                    record(
                        &mut trace,
                        stream,
                        "vit_merger_out",
                        &request
                            .down
                            .as_ref()
                            .context("insert stage missing")?
                            .hidden,
                        width,
                        tower_rows,
                    )?;
                }
            }
            if request.down.is_some() {
                let post_norm = self
                    .weights
                    .post_norm
                    .as_ref()
                    .context("post tower norm missing")?;
                let tower = request.down.as_ref().context("insert stage missing")?;
                self.common.norm.layer_norm(
                    stream,
                    dense(&tower.hidden, stream, [tower_rows, 1, width])?,
                    dense(&post_norm.weight, stream, [width])?,
                    dense(&post_norm.bias, stream, [width])?,
                    &mut TensorMut(dense_at(&request.norm, stream, [tower_rows, 1, width], 0)?),
                    spec.ln_eps,
                )?;
                record(
                    &mut trace,
                    stream,
                    "vision_tower_out",
                    &request.norm,
                    width,
                    tower_rows,
                )?;
                self.io.row_gather(
                    stream,
                    dense_at(&request.norm, stream, [tower_rows, width], 0)?,
                    dense(&tower.merge_indices, stream, [tower_rows])?,
                    &mut TensorMut(dense(&tower.grouped, stream, [tower_rows, width])?),
                    tower_rows,
                    width,
                )?;
            }
            VisionMergerOps::run(&request.merger, stream, blas, scratch())?;
            record(
                &mut trace,
                stream,
                "merger_out",
                &request.features,
                geometry.output(),
                tower_rows / (spec.merge * spec.merge),
            )?;
            Ok(())
        })();
        // All request allocations outlive asynchronous work, including the error path.
        let synchronized = stream.synchronize();
        launched?;
        synchronized?;
        let encoded =
            EncodedImages::new(request.prefix.positions, request.features, self.io.clone())?;
        let encoded =
            encoded.with_deepstack(request.deepstack.into_iter().map(|(_, out)| out).collect())?;
        Ok(encoded)
    }

    pub(super) fn run_block(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        run: BlockRun<'_>,
        trace: &mut Option<&mut crate::format::trace::Trace>,
    ) -> Result<()> {
        let stage = run.stage;
        let buffers = run.buffers;
        let block = run.block;
        let index = run.index;
        let geometry = self.geometry;
        let spec = geometry.spec;
        let width = geometry.hidden();
        let rows = stage.rows;
        let last = self.weights.blocks.len().saturating_sub(1);
        if index == last {
            record(trace, stream, "b25_out", stage.hidden, width, rows)?;
        }
        self.common.norm.layer_norm(
            stream,
            dense(stage.hidden, stream, [rows, 1, width])?,
            dense(&block.norm1.weight, stream, [width])?,
            dense(&block.norm1.bias, stream, [width])?,
            &mut TensorMut(stage_view(buffers.norm, stream, [rows, 1, width])?),
            spec.ln_eps,
        )?;
        if index == 0 || index == last {
            record(
                trace,
                stream,
                &format!("b{index}.norm1"),
                buffers.norm,
                width,
                rows,
            )?;
        }
        {
            let normed = stage_view(buffers.norm, stream, [rows, width])?;
            let q = stage_view(buffers.q, stream, [spec.hq, rows, spec.d])?;
            let v = stage_view(buffers.v, stream, [spec.hq, stage.padded, spec.d])?;
            match &block.qkv {
                QkvWeights::Fused(weight) => {
                    let k = stage_view(buffers.k, stream, [spec.hq, rows, spec.d])?;
                    weight.run(
                        stream,
                        blas,
                        normed,
                        &mut TensorMut(stage_view(buffers.qkv, stream, [rows, weight.shape[0]])?),
                    )?;
                    let input = stage_view(buffers.qkv, stream, [rows, weight.shape[0]])?;
                    let images = (0..stage.packing.images()).map(|image| {
                        let first = stage.packing.cu_seqlens()[image] as u32;
                        let n = stage.packing.cu_seqlens()[image + 1] as u32 - first;
                        [first, stage.packing.k_bases()[image] as u32, n]
                    });
                    self.io.pack_fused(stream, &input, [&q, &k, &v], images)?;
                }
                QkvWeights::Split(split) => {
                    let [q_out, k_out, v_out] =
                        split_projection_views(buffers.qkv, stream, rows, width)?;
                    split.q.run(stream, blas, normed, &mut TensorMut(q_out))?;
                    split.k.run(stream, blas, normed, &mut TensorMut(k_out))?;
                    split.v.run(stream, blas, normed, &mut TensorMut(v_out))?;
                    self.pack_split_stage(
                        stream,
                        SplitStage {
                            inputs: [q_out, k_out, v_out],
                            packing: stage.packing,
                            rows,
                            padded: stage.padded,
                            q: &q,
                            k_out: stage.attention.padded_key_ptr(&run.scratch),
                            v: &v,
                        },
                        &spec,
                    )?;
                }
            }
        }
        VisionAttnOps::run(stage.attention, stream, run.scratch)?;
        block.projection.run(
            stream,
            blas,
            stage_view(buffers.core, stream, [rows, width])?,
            &mut TensorMut(stage_view(buffers.delta, stream, [rows, width])?),
        )?;
        self.add_residual(
            stream,
            stage.hidden,
            buffers.delta,
            u64::from(rows) * u64::from(width),
        )?;
        self.common.norm.layer_norm(
            stream,
            dense(stage.hidden, stream, [rows, 1, width])?,
            dense(&block.norm2.weight, stream, [width])?,
            dense(&block.norm2.bias, stream, [width])?,
            &mut TensorMut(stage_view(buffers.norm, stream, [rows, 1, width])?),
            spec.ln_eps,
        )?;
        if index == 0 || index == last {
            record(
                trace,
                stream,
                &format!("b{index}.norm2"),
                buffers.norm,
                width,
                rows,
            )?;
        }
        block.fc1.run(
            stream,
            blas,
            stage_view(buffers.norm, stream, [rows, width])?,
            &mut TensorMut(stage_view(buffers.mlp, stream, [rows, geometry.mlp])?),
        )?;
        let mlp = stage_view(buffers.mlp, stream, [rows, 1, geometry.mlp])?;
        self.common
            .gate
            .gelu(stream, mlp, &mut TensorMut(mlp), GeluMode::Tanh)?;
        block.fc2.run(
            stream,
            blas,
            stage_view(buffers.mlp, stream, [rows, geometry.mlp])?,
            &mut TensorMut(stage_view(buffers.delta, stream, [rows, width])?),
        )?;
        self.add_residual(
            stream,
            stage.hidden,
            buffers.delta,
            u64::from(rows) * u64::from(width),
        )?;
        if index == 0 || index == last {
            record(
                trace,
                stream,
                &format!("block{index}_out"),
                stage.hidden,
                width,
                rows,
            )?;
        }
        Ok(())
    }

    /// Packs every image segment of one stage: three token-major planes into head-major Q,
    /// padded K and V.
    pub(super) fn pack_split_stage(
        &self,
        stream: &Arc<CudaStream>,
        stage: SplitStage<'_>,
        spec: &VisionSpec,
    ) -> Result<()> {
        let [q_in, k_in, v_in] = &stage.inputs;
        for segment in 0..stage.packing.images() {
            let first = stage.packing.cu_seqlens()[segment] as u32;
            let n = stage.packing.cu_seqlens()[segment + 1] as u32 - first;
            let key_first = stage.packing.k_bases()[segment] as u32;
            self.io.pack_split(
                stream,
                SegmentPack {
                    q_in,
                    k_in,
                    v_in,
                    q: stage.q,
                    k: stage.k_out,
                    v: stage.v,
                    rows: stage.rows,
                    padded: stage.padded,
                    first,
                    key_first,
                    n,
                },
                spec,
            )?;
        }
        Ok(())
    }

    /// Window-attention merger: gather patch rows into 2×2 windows, attend inside each window,
    /// flatten each window to one `4 · hidden` row, and add the window mean back.
    pub(super) fn run_insert(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: &LayerNormRequest,
        buffers: &BlockBuffers<'_>,
        scratch: Scratch,
    ) -> Result<()> {
        let tower = request.down.as_ref().context("insert stage missing")?;
        let window = self
            .weights
            .window
            .as_ref()
            .context("insert weights missing")?;
        let geometry = self.geometry;
        let spec = geometry.spec;
        let merge = spec.merge;
        let width = geometry.hidden();
        let rows = request.packing.real_rows();
        let tower_rows = rows / geometry.insert_scale;
        self.io.row_gather(
            stream,
            dense(&request.prefix.hidden, stream, [rows, width])?,
            dense(&tower.window_indices, stream, [rows])?,
            &mut TensorMut(dense(&tower.gathered, stream, [rows, width])?),
            rows,
            width,
        )?;
        self.common.norm.layer_norm(
            stream,
            dense(&tower.gathered, stream, [rows, 1, width])?,
            dense(&window.norm1.weight, stream, [width])?,
            dense(&window.norm1.bias, stream, [width])?,
            &mut TensorMut(dense(buffers.norm, stream, [rows, 1, width])?),
            spec.ln_eps,
        )?;
        let normed = dense(buffers.norm, stream, [rows, width])?;
        let [q_out, k_out, v_out] = split_projection_views(buffers.qkv, stream, rows, width)?;
        window.q.run(stream, blas, normed, &mut TensorMut(q_out))?;
        window.k.run(stream, blas, normed, &mut TensorMut(k_out))?;
        window.v.run(stream, blas, normed, &mut TensorMut(v_out))?;
        let q = dense(buffers.q, stream, [spec.hq, rows, spec.d])?;
        let v = stage_view(
            buffers.v,
            stream,
            [spec.hq, tower.window_packing.padded_rows(), spec.d],
        )?;
        self.pack_split_stage(
            stream,
            SplitStage {
                inputs: [q_out, k_out, v_out],
                packing: &tower.window_packing,
                rows,
                padded: tower.window_packing.padded_rows(),
                q: &q,
                k_out: tower.window.padded_key_ptr(&scratch),
                v: &v,
            },
            &spec,
        )?;
        VisionAttnOps::run(&tower.window, stream, scratch)?;
        window.projection.run(
            stream,
            blas,
            dense(buffers.core, stream, [rows, width])?,
            &mut TensorMut(dense(buffers.delta, stream, [rows, width])?),
        )?;
        self.add_residual(
            stream,
            &tower.gathered,
            buffers.delta,
            u64::from(rows) * u64::from(width),
        )?;
        self.io.row_mean(
            stream,
            dense(&tower.gathered, stream, [rows, width])?,
            &mut TensorMut(dense(&tower.mean, stream, [tower_rows, width])?),
            rows,
            width,
            merge * merge,
        )?;
        self.common.norm.layer_norm(
            stream,
            dense(
                &tower.gathered,
                stream,
                [tower_rows, 1, merge * merge * width],
            )?,
            dense(&window.pre_norm.weight, stream, [merge * merge * width])?,
            dense(&window.pre_norm.bias, stream, [merge * merge * width])?,
            &mut TensorMut(dense(
                buffers.norm,
                stream,
                [tower_rows, 1, merge * merge * width],
            )?),
            spec.ln_eps,
        )?;
        let grouped_mlp = geometry
            .mlp
            .checked_mul(geometry.insert_scale)
            .context("grouped vision MLP width overflow")?;
        let mlp = stage_view(buffers.mlp, stream, [tower_rows, grouped_mlp])?;
        window.fc1.run(
            stream,
            blas,
            dense(buffers.norm, stream, [tower_rows, merge * merge * width])?,
            &mut TensorMut(mlp),
        )?;
        let activations = stage_view(buffers.mlp, stream, [tower_rows, 1, grouped_mlp])?;
        self.common.gate.gelu(
            stream,
            activations,
            &mut TensorMut(activations),
            GeluMode::Tanh,
        )?;
        window.fc2.run(
            stream,
            blas,
            mlp,
            &mut TensorMut(dense(&tower.hidden, stream, [tower_rows, width])?),
        )?;
        self.add_residual(
            stream,
            &tower.hidden,
            &tower.mean,
            u64::from(tower_rows) * u64::from(width),
        )?;
        Ok(())
    }

    fn add_residual(
        &self,
        stream: &Arc<CudaStream>,
        hidden: &CudaSlice<bf16>,
        delta: &CudaSlice<bf16>,
        count: u64,
    ) -> Result<()> {
        ensure!(
            count > 0 && count <= hidden.len() as u64 && count <= delta.len() as u64,
            "vision residual shape mismatch"
        );
        let (h, _h) = hidden.device_ptr(stream);
        let (d, _d) = delta.device_ptr(stream);
        crate::backend::gpu::ops::common::run_fp16_fault(&self.io.fault, stream, || unsafe {
            stream
                .launch_builder(&self.io.residual)
                .arg(&h)
                .arg(&d)
                .arg(&count)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
            Ok(())
        })
    }

    pub(in crate::backend::gpu) fn ensure_supported(
        model: &ModelSpec,
        arch: &crate::backend::setup::DeviceArchitecture,
    ) -> Result<()> {
        ensure!(
            !arch.fp16_stored_half()
                || matches!(
                    model.architecture,
                    Architecture::Qwen35Text | Architecture::Qwen3Vl
                ),
            "MiniCPM-V LayerNormTower requires native BF16 support; device architecture {arch} uses FP16 stored half and has no calibrated MiniCPM-V gate yet"
        );
        Ok(())
    }

    pub(in crate::backend::gpu) fn from_catalog(
        model: &ModelSpec,
        catalog: &mut WeightCatalog,
        device: &Device,
        common: CommonOpsRef,
    ) -> Result<Self> {
        Self::ensure_supported(model, &device.info.arch)?;
        let geometry = VisionGeometry::from_model(model)?;
        let vision = model
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        let io = Arc::new(VisionIo::new(device, geometry.output())?);
        let weights = VisionWeights::take(catalog, geometry, vision, model.architecture)?;
        Ok(Self {
            model: model.clone(),
            geometry,
            weights,
            io,
            common,
        })
    }

    pub(in crate::backend::gpu) fn prepare_prefix(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
        reserve: usize,
        trace: bool,
    ) -> Result<VisionPrefix> {
        let rows = positions.patch_rows();
        let geometry = self.geometry;
        let bytes = prefix_bytes(rows, &geometry, trace)?;
        let (free, _) = device.ctx.mem_get_info()?;
        check_vision_budget(bytes, free, reserve)?;
        let row_count = u32::try_from(rows)?;
        let vision = self
            .model
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        let s = &device.stream;
        let (indices, bilinear) = match self.model.architecture {
            Architecture::Qwen35Text | Architecture::Qwen3Vl => {
                let tables =
                    VisionPositions::new(vision, self.model.architecture, input.grids, rows)?;
                let indices: Vec<_> = tables.bilinear_indices.into_iter().flatten().collect();
                let coefficients: Vec<_> = tables.bilinear_weights.into_iter().flatten().collect();
                (
                    s.clone_htod(&indices)?,
                    Some(BilinearTables::new(
                        s,
                        &coefficients,
                        rows * geometry.hidden() as usize,
                        trace,
                    )?),
                )
            }
            Architecture::MiniCpmV47 => {
                let ids = crate::media::vision_input::nearest_position_ids(
                    input.grids,
                    vision.position_side,
                )?;
                (s.clone_htod(&ids)?, None)
            }
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Flint
            | Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::Clover
            | Architecture::DiffusionGemma => {
                bail!("vision configuration requires a multimodal architecture")
            }
            Architecture::DeepseekV41 => {
                bail!("DeepSeek-V4.1 vision execution is not bound yet")
            }
        };
        let hidden = geometry.hidden() as usize;
        super::backend::prepare_prefix_patch(
            s,
            blas,
            &self.weights.patch,
            row_count,
            [geometry.hidden(), geometry.patch],
            bilinear.is_some(),
        )?;
        Ok(VisionPrefix {
            positions,
            pixels: s.clone_htod(input.pixel_values)?,
            packed: s.alloc_zeros(rows * geometry.patch as usize)?,
            patch_output: s.alloc_zeros(rows * hidden)?,
            hidden: s.alloc_zeros(rows * hidden)?,
            indices,
            bilinear,
        })
    }

    /// Computes only patch embedding and learned-position addition, not a full tower.
    pub(in crate::backend::gpu) fn run_prefix(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: &mut VisionPrefix,
        trace_patches: bool,
    ) -> Result<()> {
        let rows = u32::try_from(request.positions.patch_rows())?;
        let geometry = self.geometry;
        let packed = dense(&request.packed, stream, [rows, geometry.patch])?;
        match self.model.architecture {
            Architecture::Qwen35Text | Architecture::Qwen3Vl => {
                self.io.cast_patches(
                    stream,
                    dense(&request.pixels, stream, [rows, geometry.patch])?,
                    &mut TensorMut(packed),
                    geometry.patch,
                )?;
            }
            Architecture::MiniCpmV47 => {
                let vision = self
                    .model
                    .vision
                    .as_ref()
                    .context("vision configuration missing")?;
                self.io.patch_rows(
                    stream,
                    dense(&request.pixels, stream, [rows, geometry.patch])?,
                    &mut TensorMut(packed),
                    rows,
                    vision.channels,
                    vision.patch,
                )?;
            }
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Flint
            | Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::Clover
            | Architecture::DiffusionGemma => {
                bail!("vision configuration requires a multimodal architecture")
            }
            Architecture::DeepseekV41 => {
                bail!("DeepSeek-V4.1 vision execution is not bound yet")
            }
        }
        self.io.project_position(
            stream,
            blas,
            PatchPositionBindings {
                patch: &self.weights.patch,
                position: &self.weights.position,
                indices: &request.indices,
                bilinear: request.bilinear.as_ref(),
                packed: &request.packed,
                patch_output: &request.patch_output,
                hidden: &request.hidden,
                trace_patches,
            },
        )?;
        Ok(())
    }
}
