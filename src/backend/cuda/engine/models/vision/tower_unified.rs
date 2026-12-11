use super::{
    AffineWeights, Arc, Architecture, BiasedWeight, Blas, CommonOpsRef, Context, CudaSlice,
    CudaStream, Device, DevicePtr, EncodedImages, LinearBiasMode, LinearWeightRef, MultimodalInput,
    PositionPlan, PushKernelArg, Result, RmsMode, RmsOptions, SpliceRange, TensorMut,
    VisionEmbedOps, VisionIo, WeightCatalog, bf16, cubin, dense, dense_at, ensure, flat, record,
};

pub(in crate::backend::cuda::engine) struct UnifiedTower {
    vision: crate::model_spec::VisionConfig,
    norms: [AffineWeights; 3],
    patch: BiasedWeight,
    position: CudaSlice<bf16>,
    projection: CudaSlice<bf16>,
    ones: CudaSlice<bf16>,
    embed: VisionEmbedOps,
    common: CommonOpsRef,
    io: Arc<VisionIo>,
}

pub(in crate::backend::cuda::engine) struct UnifiedRequest {
    positions: PositionPlan,
    pixels: CudaSlice<f32>,
    patches: CudaSlice<bf16>,
    hidden: CudaSlice<bf16>,
    norm: CudaSlice<bf16>,
    projected: Option<CudaSlice<bf16>>,
    features: CudaSlice<bf16>,
    meta: CudaSlice<i32>,
}

impl UnifiedTower {
    pub(super) fn from_catalog(
        vision: &crate::model_spec::VisionConfig,
        catalog: &mut WeightCatalog,
        device: &Device,
        common: CommonOpsRef,
    ) -> Result<Self> {
        vision.validate(Architecture::Gemma4)?;
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "UnifiedTower requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        ensure!(
            vision.unified.is_some(),
            "unified vision configuration missing"
        );
        let h = vision.hidden;
        let patch = u32::try_from(vision.patch_elements(Architecture::Gemma4)?)?;
        let module = cubin::module(&device.ctx, "vision_ops")?;
        Ok(Self {
            vision: vision.clone(),
            norms: [
                AffineWeights::take(catalog, "model.vision_embedder.patch_ln1", patch)?,
                AffineWeights::take(catalog, "model.vision_embedder.patch_ln2", h)?,
                AffineWeights::take(catalog, "model.vision_embedder.pos_norm", h)?,
            ],
            patch: BiasedWeight::take(
                catalog,
                "model.vision_embedder.patch_dense",
                [h, patch],
                &[h as usize, patch as usize],
                LinearBiasMode::BeforeOutputRound,
            )?,
            position: catalog.take_bf16(
                "model.vision_embedder.pos_embedding",
                &[vision.position_side as usize, 2, h as usize],
            )?,
            projection: catalog.take_bf16(
                "model.embed_vision.embedding_projection.weight",
                &[vision.output as usize, h as usize],
            )?,
            ones: device.stream.clone_htod(&vec![bf16::ONE; h as usize])?,
            embed: VisionEmbedOps::bind(&module)?,
            common,
            io: Arc::new(VisionIo::from_vision_ops(device, &module, vision.output)?),
        })
    }

    pub(super) fn request_bytes(
        vision: &crate::model_spec::VisionConfig,
        plan: &PositionPlan,
    ) -> Result<usize> {
        let rows = plan.patch_rows() as u128;
        let patch = vision.patch_elements(Architecture::Gemma4)? as u128;
        let h = u128::from(vision.hidden);
        let projected = if plan.audio_slots().is_empty() {
            0
        } else {
            2 * rows * u128::from(vision.output)
        };
        usize::try_from(
            rows * (6 * patch + 4 * h)
                + projected
                + 2 * plan.feature_rows() as u128 * u128::from(vision.output)
                + 32,
        )
        .context("unified vision workspace exceeds host indexing")
    }

    pub(super) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
    ) -> Result<UnifiedRequest> {
        let rows = u32::try_from(positions.patch_rows())?;
        let h = self.vision.hidden;
        let patch = self.vision.patch_elements(Architecture::Gemma4)?;
        self.patch.prepare(&device.stream, blas, rows)?;
        blas.prepare_request_fixed(rows, self.vision.output, h)?;
        let s = &device.stream;
        Ok(UnifiedRequest {
            projected: if positions.audio_slots().is_empty() {
                None
            } else {
                Some(s.alloc_zeros(rows as usize * self.vision.output as usize)?)
            },
            features: s.alloc_zeros(positions.feature_rows() * self.vision.output as usize)?,
            positions,
            pixels: s.clone_htod(input.pixel_values)?,
            patches: s.alloc_zeros(rows as usize * patch)?,
            hidden: s.alloc_zeros(rows as usize * h as usize)?,
            norm: s.alloc_zeros(rows as usize * h as usize)?,
            meta: s.clone_htod(&[0, rows as i32, rows as i32, rows as i32, 0, 0, 0, 0])?,
        })
    }

    fn layer_norm(
        &self,
        stream: &Arc<CudaStream>,
        data: &CudaSlice<bf16>,
        rows: u32,
        index: usize,
    ) -> Result<()> {
        let width = u32::try_from(self.norms[index].weight.len())?;
        self.common.norm.layer_norm(
            stream,
            dense(data, stream, [rows, 1, width])?,
            dense(&self.norms[index].weight, stream, [width])?,
            dense(&self.norms[index].bias, stream, [width])?,
            &mut TensorMut(dense(data, stream, [rows, 1, width])?),
            1e-5,
        )
    }

    pub(super) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: UnifiedRequest,
        mut trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<EncodedImages> {
        use crate::backend::cuda::engine::contracts::RowDomain;
        use crate::backend::cuda::engine::contracts::SeqRef;
        let launched = (|| -> Result<()> {
            let rows = u32::try_from(request.positions.patch_rows())?;
            let h = self.vision.hidden;
            let patch = self.patch.shape[1];
            let count = u64::from(rows) * u64::from(patch);
            unsafe {
                stream
                    .launch_builder(&self.embed.affine)
                    .arg(&request.pixels)
                    .arg(&request.patches)
                    .arg(&count)
                    .arg(&0.0f32)
                    .arg(&1.0f32)
                    .launch(flat(count as usize))?;
            }
            self.layer_norm(stream, &request.patches, rows, 0)?;
            record(
                &mut trace,
                stream,
                "vision.patch_ln1",
                &request.patches,
                patch,
                rows,
            )?;
            self.patch.run(
                stream,
                blas,
                dense(&request.patches, stream, [rows, patch])?,
                &mut TensorMut(dense(&request.hidden, stream, [rows, h])?),
            )?;
            record(
                &mut trace,
                stream,
                "vision.patch_dense",
                &request.hidden,
                h,
                rows,
            )?;
            self.layer_norm(stream, &request.hidden, rows, 1)?;
            record(
                &mut trace,
                stream,
                "vision.patch_ln2",
                &request.hidden,
                h,
                rows,
            )?;
            for slot in request.positions.slots() {
                let offset = slot.patches.start * h as usize;
                let end = slot.patches.end * h as usize;
                unsafe {
                    stream
                        .launch_builder(&self.embed.position)
                        .arg(&request.hidden.slice(offset..end))
                        .arg(&self.position)
                        .arg(&request.hidden.slice(offset..end))
                        .arg(&slot.grid.h)
                        .arg(&slot.grid.w)
                        .arg(&h)
                        .arg(&self.vision.position_side)
                        .arg(&u64::from(h))
                        .arg(&(2 * u64::from(h)))
                        .launch(flat(slot.patches.len() * h as usize))?;
                }
            }
            record(
                &mut trace,
                stream,
                "vision.position",
                &request.hidden,
                h,
                rows,
            )?;
            self.layer_norm(stream, &request.hidden, rows, 2)?;
            record(
                &mut trace,
                stream,
                "vision.pos_norm",
                &request.hidden,
                h,
                rows,
            )?;
            let domain = RowDomain {
                meta: SeqRef {
                    ptr: request.meta.device_ptr(stream).0,
                },
                row_base: 0,
                row_capacity: rows,
            };
            self.common.norm.rms_with(
                stream,
                domain,
                dense(&request.hidden, stream, [rows, 1, h])?,
                dense(&self.ones, stream, [h])?,
                &mut TensorMut(dense(&request.norm, stream, [rows, 1, h])?),
                RmsOptions {
                    mode: RmsMode::Unrounded,
                    eps: self
                        .vision
                        .unified
                        .as_ref()
                        .context("unified config missing")?
                        .rms_eps,
                },
            )?;
            record(&mut trace, stream, "vision.rms", &request.norm, h, rows)?;
            let output = request.projected.as_ref().unwrap_or(&request.features);
            blas.linear_typed(
                crate::plan::op_contract::ExecutionPhase::Prefill,
                LinearWeightRef::Bf16(dense(&self.projection, stream, [self.vision.output, h])?),
                dense(&request.norm, stream, [rows, h])?,
                &mut TensorMut(dense_at(output, stream, [rows, self.vision.output], 0)?),
            )?;
            record(
                &mut trace,
                stream,
                "vision.features",
                output,
                self.vision.output,
                rows,
            )?;
            if request.projected.is_some() {
                for slot in request.positions.slots() {
                    self.io.splice(
                        stream,
                        dense(output, stream, [rows, self.vision.output])?,
                        &mut TensorMut(dense(
                            &request.features,
                            stream,
                            [
                                u32::try_from(request.positions.feature_rows())?,
                                self.vision.output,
                            ],
                        )?),
                        &SpliceRange {
                            chunk_rows: slot.features.clone(),
                            feature_rows: slot.patches.clone(),
                        },
                    )?;
                }
            }
            Ok(())
        })();
        // All request allocations outlive asynchronous work, including the error path.
        let synchronized = stream.synchronize();
        launched?;
        synchronized?;
        EncodedImages::new(request.positions, request.features, self.io.clone())
    }
}
