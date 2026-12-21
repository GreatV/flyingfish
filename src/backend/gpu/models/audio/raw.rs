use crate::backend::gpu::contracts::{RowDomain, SeqRef, TensorMut};
use crate::backend::gpu::models::vision::{EncodedImages, VisionIo, dense, dense_at, record};
use crate::backend::gpu::ops::blas::Blas;
#[cfg(feature = "cuda")]
use crate::backend::gpu::ops::common::grid;
use crate::backend::gpu::ops::common::{CommonOpsRef, RmsMode, RmsOptions, flat};
use crate::backend::gpu::ops::linear::LinearWeightRef;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, Device, DevicePtr, PushKernelArg, cubin,
};
use crate::media::vision_input::{MultimodalInput, PositionPlan, SpliceRange};
use crate::model_spec::{AudioConfig, ModelSpec};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub(in crate::backend::gpu) struct RawAudioEmbedder {
    config: crate::model_spec::RawAudioConfig,
    projection: CudaSlice<bf16>,
    pub(super) ones: CudaSlice<bf16>,
    cast: CudaFunction,
    norm: RawAudioNorm,
    io: Arc<VisionIo>,
}

enum RawAudioNorm {
    Bf16(CommonOpsRef),
    #[cfg(feature = "cuda")]
    Fp16 {
        rms: CudaFunction,
        norm_fault: crate::backend::gpu::ops::common::Fp16Fault,
        vision: Arc<crate::backend::gpu::CudaModule>,
    },
}

pub(super) enum RawAudioInput {
    Bf16 {
        samples: CudaSlice<f32>,
        meta: CudaSlice<i32>,
    },
    #[cfg(feature = "cuda")]
    Fp16 {
        samples: CudaSlice<bf16>,
        accumulator: CudaSlice<f32>,
    },
}

#[cfg(feature = "cuda")]
pub(super) fn raw_half_samples(samples: &[f32]) -> Result<Vec<bf16>> {
    samples
        .iter()
        .map(|&v| {
            ensure!(
                v.is_finite() && v.abs() <= half::f16::MAX.to_f32(),
                "audio.raw_samples exceeds finite FP16 range"
            );
            Ok(bf16::from_bits(half::f16::from_f32(v).to_bits()))
        })
        .collect()
}

pub(in crate::backend::gpu) struct RawAudioRequest {
    positions: PositionPlan,
    pub(super) input: RawAudioInput,
    norm: CudaSlice<bf16>,
    projected: Option<CudaSlice<bf16>>,
    rows: u32,
}

impl RawAudioEmbedder {
    pub(super) const PROJECTION: &'static str = "model.embed_audio.embedding_projection.weight";

    pub(in crate::backend::gpu) fn from_catalog(
        model: &ModelSpec,
        catalog: &mut WeightCatalog,
        device: &Device,
        common: CommonOpsRef,
    ) -> Result<Self> {
        let AudioConfig::Raw(config) = model.audio.as_ref().context("raw audio config missing")?
        else {
            anyhow::bail!("raw audio configuration required");
        };
        let projection = catalog.take_bf16(
            Self::PROJECTION,
            &[config.output as usize, config.frame as usize],
        )?;
        Self::new(config, device, common, projection)
    }

    pub(super) fn new(
        config: &crate::model_spec::RawAudioConfig,
        device: &Device,
        common: CommonOpsRef,
        projection: CudaSlice<bf16>,
    ) -> Result<Self> {
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let cast = cubin::bind(&vision, "vision_ops", "vision_affine_cast_bf16")?;
        #[cfg(feature = "cuda")]
        let (projection, norm, one) = if device.info.arch.fp16_stored_half() {
            let mut projection = projection;
            let mut words = device.stream.clone_dtoh(&projection)?;
            crate::format::tensors::bf16_table_to_runtime_half(Self::PROJECTION, &mut words)?;
            device.stream.memcpy_htod(&words, &mut projection)?;
            let norm = cubin::module(&device.ctx, "norm")?;
            let rms = cubin::bind(&norm, "norm", "rms_norm")?;
            let norm_fault =
                crate::backend::gpu::ops::common::fp16_fault(&device.ctx, &norm, "audio.raw_norm")?;
            (
                projection,
                RawAudioNorm::Fp16 {
                    rms,
                    norm_fault,
                    vision,
                },
                bf16::from_bits(half::f16::ONE.to_bits()),
            )
        } else {
            (projection, RawAudioNorm::Bf16(common), bf16::ONE)
        };
        #[cfg(not(feature = "cuda"))]
        let (norm, one) = (RawAudioNorm::Bf16(common), bf16::ONE);
        Ok(Self {
            config: config.clone(),
            projection,
            ones: device
                .stream
                .clone_htod(&vec![one; config.frame as usize])?,
            cast,
            norm,
            io: Arc::new(VisionIo::new(device, config.output)?),
        })
    }

    pub(in crate::backend::gpu) fn request_bytes(
        model: &ModelSpec,
        plan: &PositionPlan,
    ) -> Result<[usize; 2]> {
        let AudioConfig::Raw(config) = model.audio.as_ref().context("raw audio config missing")?
        else {
            anyhow::bail!("raw audio configuration required");
        };
        let rows = plan.audio_slots().iter().try_fold(0usize, |sum, slot| {
            sum.checked_add(slot.features.len())
                .context("raw audio rows overflow")
        })?;
        let projected = if plan.slots().is_empty() {
            0
        } else {
            2 * rows as u128 * u128::from(config.output)
        };
        let frame = rows as u128 * u128::from(config.frame);
        let output = rows as u128 * u128::from(config.output);
        Ok([
            usize::try_from(6 * frame + projected + 32)
                .context("raw BF16 audio workspace overflow")?,
            usize::try_from(4 * frame + 4 * output + projected)
                .context("raw FP16 audio workspace overflow")?,
        ])
    }

    pub(in crate::backend::gpu) fn empty_features(
        &self,
        device: &Device,
        positions: PositionPlan,
    ) -> Result<EncodedImages> {
        let features = device
            .stream
            .alloc_zeros(positions.feature_rows() * self.config.output as usize)?;
        EncodedImages::new(positions, features, self.io.clone())
    }

    pub(in crate::backend::gpu) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: &PositionPlan,
    ) -> Result<RawAudioRequest> {
        let mut samples = Vec::new();
        for clip in input.audio {
            for (frame, &valid) in clip
                .features
                .chunks_exact(self.config.frame as usize)
                .zip(clip.mask)
            {
                if valid {
                    samples.extend_from_slice(frame);
                }
            }
        }
        let rows = u32::try_from(samples.len() / self.config.frame as usize)?;
        ensure!(
            rows > 0
                && rows as usize
                    == positions
                        .audio_slots()
                        .iter()
                        .map(|s| s.features.len())
                        .sum::<usize>(),
            "raw audio packed row mismatch"
        );
        let s = &device.stream;
        let input = match &self.norm {
            RawAudioNorm::Bf16(_) => {
                blas.prepare_request_fixed(rows, self.config.output, self.config.frame)?;
                RawAudioInput::Bf16 {
                    samples: s.clone_htod(&samples)?,
                    meta: s.clone_htod(&[0, rows as i32, rows as i32, rows as i32, 0, 0, 0, 0])?,
                }
            }
            #[cfg(feature = "cuda")]
            RawAudioNorm::Fp16 { .. } => {
                let words = raw_half_samples(&samples)?;
                blas.prepare_wide_f32(
                    rows as usize,
                    self.config.output as usize,
                    self.config.frame as usize,
                    false,
                )?;
                RawAudioInput::Fp16 {
                    samples: s.clone_htod(&words)?,
                    accumulator: s.alloc_zeros(rows as usize * self.config.output as usize)?,
                }
            }
        };
        Ok(RawAudioRequest {
            positions: positions.clone(),
            input,
            norm: s.alloc_zeros(samples.len())?,
            projected: if positions.slots().is_empty() {
                None
            } else {
                Some(s.alloc_zeros(rows as usize * self.config.output as usize)?)
            },
            rows,
        })
    }

    pub(in crate::backend::gpu) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: RawAudioRequest,
        features: &CudaSlice<bf16>,
        mut trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<()> {
        let rows = request.rows;
        let width = self.config.frame;
        let output = request.projected.as_ref().unwrap_or(features);
        let weight = dense(&self.projection, stream, [self.config.output, width])?;
        let x = dense(&request.norm, stream, [rows, width])?;
        let shape = [rows, self.config.output];
        let y = dense_at(output, stream, shape, 0)?;
        match (&self.norm, &request.input) {
            (RawAudioNorm::Bf16(common), RawAudioInput::Bf16 { samples, meta }) => {
                let count = u64::from(rows) * u64::from(width);
                unsafe {
                    stream
                        .launch_builder(&self.cast)
                        .arg(samples)
                        .arg(&request.norm)
                        .arg(&count)
                        .arg(&0.0f32)
                        .arg(&1.0f32)
                        .launch(flat(count as usize))?;
                }
                let domain = RowDomain {
                    meta: SeqRef {
                        ptr: meta.device_ptr(stream).0,
                    },
                    row_base: 0,
                    row_capacity: rows,
                };
                common.norm.rms_with(
                    stream,
                    domain,
                    dense(&request.norm, stream, [rows, 1, width])?,
                    dense(&self.ones, stream, [width])?,
                    &mut TensorMut(dense(&request.norm, stream, [rows, 1, width])?),
                    RmsOptions {
                        mode: RmsMode::Unrounded,
                        eps: self.config.rms_eps,
                    },
                )?;
                blas.linear_typed(
                    crate::plan::op_contract::ExecutionPhase::Prefill,
                    LinearWeightRef::Bf16(weight),
                    x,
                    &mut TensorMut(y),
                )?;
            }
            #[cfg(feature = "cuda")]
            (
                RawAudioNorm::Fp16 {
                    rms,
                    norm_fault,
                    vision,
                },
                RawAudioInput::Fp16 {
                    samples,
                    accumulator,
                },
            ) => {
                crate::backend::gpu::ops::common::run_fp16_fault(norm_fault, stream, || unsafe {
                    stream
                        .launch_builder(rms)
                        .arg(samples)
                        .arg(&self.ones)
                        .arg(&request.norm)
                        .arg(&(rows as i32))
                        .arg(&(width as i32))
                        .arg(&self.config.rms_eps)
                        .launch(grid(rows as usize, 256))?;
                    Ok(())
                })?;
                blas.linear_wide_f32(
                    weight,
                    x,
                    &mut TensorMut(dense(accumulator, stream, shape)?),
                )?;
                crate::backend::gpu::cubin::prepare_fp16_store_at(true, stream, vision)?;
                let count = u64::from(rows) * u64::from(self.config.output);
                unsafe {
                    stream
                        .launch_builder(&self.cast)
                        .arg(accumulator)
                        .arg(&y.ptr)
                        .arg(&count)
                        .arg(&0.0f32)
                        .arg(&1.0f32)
                        .launch(flat(count as usize))?;
                }
                crate::backend::gpu::cubin::finish_fp16_store_at(
                    true,
                    stream,
                    vision,
                    "audio.features",
                )
                .context("audio.features FP16 projection range check")?;
            }
            #[cfg(feature = "cuda")]
            _ => anyhow::bail!("raw audio request physical dtype mismatch"),
        }
        self.record(
            &mut trace,
            stream,
            "audio.raw_norm",
            &request.norm,
            width,
            rows,
        )?;
        self.record(
            &mut trace,
            stream,
            "audio.features",
            output,
            self.config.output,
            rows,
        )?;
        if request.projected.is_some() {
            let mut first = 0;
            for slot in request.positions.audio_slots() {
                let end = first + slot.features.len();
                self.io.splice(
                    stream,
                    dense(output, stream, [rows, self.config.output])?,
                    &mut TensorMut(dense(
                        features,
                        stream,
                        [
                            u32::try_from(request.positions.feature_rows())?,
                            self.config.output,
                        ],
                    )?),
                    &SpliceRange {
                        chunk_rows: slot.features.clone(),
                        feature_rows: first..end,
                    },
                )?;
                first = end;
            }
        }
        stream.synchronize()?;
        Ok(())
    }

    fn record(
        &self,
        trace: &mut Option<&mut crate::format::trace::Trace>,
        stream: &Arc<CudaStream>,
        name: &str,
        data: &CudaSlice<bf16>,
        width: u32,
        rows: u32,
    ) -> Result<()> {
        match &self.norm {
            RawAudioNorm::Bf16(_) => record(trace, stream, name, data, width, rows),
            #[cfg(feature = "cuda")]
            RawAudioNorm::Fp16 { .. } => {
                if let Some(t) = trace.as_deref_mut() {
                    let count = rows as usize * width as usize;
                    ensure!(count <= data.len(), "raw audio trace extent exceeds buffer");
                    let words = stream.clone_dtoh(&data.slice(..count))?;
                    t.add(
                        name.into(),
                        vec![rows as usize, width as usize],
                        words
                            .into_iter()
                            .map(|v| half::f16::from_bits(v.to_bits()).to_f32())
                            .collect(),
                    )?;
                }
                Ok(())
            }
        }
    }
}
