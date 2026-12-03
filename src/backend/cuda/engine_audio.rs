use super::vision_runtime::{EncodedImages, VisionIo, dense, dense_at, record, stage_view};
use crate::backend::cuda::{
    Device,
    blas::Blas,
    contracts::{RowDomain, SeqRef, TensorMut},
    cubin,
    linear::{ClippedLinear, LinearBiasMode, LinearWeightRef},
    ops::{CommonOpsRef, RmsMode, RmsOptions, flat, grid},
    weights::WeightCatalog,
};
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::{
    model_spec::{AudioConfig, ModelSpec},
    vision_input::{AudioClip, MultimodalInput, PositionPlan, SpliceRange},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

fn active_frames(clip: &AudioClip<'_>) -> Result<usize> {
    clip.mask
        .iter()
        .rposition(|&valid| valid)
        .map(|last| last + 1)
        .context("audio clip has no valid frames")
}

pub(crate) fn relative_positions(rows: u32, width: u32) -> Result<Vec<bf16>> {
    ensure!(
        rows > 0 && width >= 4 && width.is_multiple_of(2),
        "relative position shape invalid"
    );
    let increment = -(10000_f64.ln() / f64::from(width / 2 - 1)) as f32;
    Ok((0..rows)
        .flat_map(|row| {
            (0..width).map(move |d| {
                let index = bf16::from_f32((d % (width / 2)) as f32).to_f32();
                let exponent = bf16::from_f32(index * increment).to_f32();
                let inverse = bf16::from_f32(exponent.exp()).to_f32();
                let position = bf16::from_f32((rows - 1 - row) as f32).to_f32();
                let phase = bf16::from_f32(position * inverse).to_f32();
                bf16::from_f32(if d < width / 2 {
                    phase.sin()
                } else {
                    phase.cos()
                })
            })
        })
        .collect())
}

struct FeedForward {
    pre: CudaSlice<bf16>,
    post: CudaSlice<bf16>,
    up: ClippedLinear,
    down: ClippedLinear,
}

struct Block {
    ff: [FeedForward; 2],
    pre_attention: CudaSlice<bf16>,
    post_attention: CudaSlice<bf16>,
    final_norm: CudaSlice<bf16>,
    projections: [ClippedLinear; 4],
    relative: CudaSlice<bf16>,
    scale: CudaSlice<bf16>,
    conv_pre: CudaSlice<bf16>,
    conv_norm: CudaSlice<bf16>,
    conv_start: ClippedLinear,
    conv_end: ClippedLinear,
    depthwise: CudaSlice<bf16>,
}

struct AudioOps {
    patch: CudaFunction,
    activation: CudaFunction,
    depthwise: CudaFunction,
    attention: CudaFunction,
    branch: CudaFunction,
    residual: CudaFunction,
    clamp: CudaFunction,
    layer_norm: CudaFunction,
    gather: CudaFunction,
}

pub(super) enum AudioRuntime {
    Encoder(Box<EncoderAudioRuntime>),
    Raw(Box<RawAudioEmbedder>),
}

pub(super) enum AudioRequest {
    Encoder(Box<EncoderAudioRequest>),
    Raw(Box<RawAudioRequest>),
}

impl AudioRuntime {
    pub(super) fn from_catalog(
        model: &ModelSpec,
        catalog: &mut WeightCatalog,
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
    ) -> Result<Self> {
        match model
            .audio
            .as_ref()
            .context("audio configuration missing")?
        {
            AudioConfig::Encoder(_) => Ok(Self::Encoder(Box::new(
                EncoderAudioRuntime::from_catalog(model, catalog, device, blas, common)?,
            ))),
            AudioConfig::Raw(_) => Ok(Self::Raw(Box::new(RawAudioEmbedder::from_catalog(
                model, catalog, device, common,
            )?))),
        }
    }

    pub(super) fn request_bytes(
        model: &ModelSpec,
        input: &MultimodalInput<'_>,
        positions: &PositionPlan,
        capacity: usize,
    ) -> Result<[usize; 2]> {
        match model
            .audio
            .as_ref()
            .context("audio configuration missing")?
        {
            AudioConfig::Encoder(_) => {
                Ok([EncoderAudioRuntime::request_bytes(model, input, capacity)?; 2])
            }
            AudioConfig::Raw(_) => RawAudioEmbedder::request_bytes(model, positions),
        }
    }

    pub(super) fn empty_features(
        &self,
        device: &Device,
        positions: PositionPlan,
    ) -> Result<EncodedImages> {
        match self {
            Self::Encoder(runtime) => runtime.empty_features(device, positions),
            Self::Raw(runtime) => runtime.empty_features(device, positions),
        }
    }

    pub(super) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: &PositionPlan,
    ) -> Result<AudioRequest> {
        match self {
            Self::Encoder(runtime) => Ok(AudioRequest::Encoder(Box::new(
                runtime.prepare(device, blas, input, positions)?,
            ))),
            Self::Raw(runtime) => Ok(AudioRequest::Raw(Box::new(
                runtime.prepare(device, blas, input, positions)?,
            ))),
        }
    }

    pub(super) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: AudioRequest,
        features: &CudaSlice<bf16>,
        trace: Option<&mut crate::trace::Trace>,
    ) -> Result<()> {
        match (self, request) {
            (Self::Encoder(runtime), AudioRequest::Encoder(request)) => {
                runtime.encode(stream, blas, *request, features, trace)
            }
            (Self::Raw(runtime), AudioRequest::Raw(request)) => {
                runtime.encode(stream, blas, *request, features, trace)
            }
            _ => anyhow::bail!("audio request belongs to a different frontend"),
        }
    }
}

pub(super) struct EncoderAudioRuntime {
    config: crate::model_spec::AudioEncoderConfig,
    width: u32,
    subsample: [(ClippedLinear, CudaSlice<bf16>); 2],
    input: ClippedLinear,
    blocks: Vec<Block>,
    output: ClippedLinear,
    output_bias: CudaSlice<bf16>,
    projection: ClippedLinear,
    ones: CudaSlice<bf16>,
    zeros: CudaSlice<bf16>,
    clip: [CudaSlice<bf16>; 2],
    common: CommonOpsRef,
    ops: AudioOps,
    io: Arc<VisionIo>,
}

struct Clip {
    input: CudaSlice<bf16>,
    masks: [CudaSlice<u8>; 3],
    indices: CudaSlice<i32>,
    meta: CudaSlice<i32>,
    frames: u32,
    feature_start: usize,
    valid: u32,
}

pub(super) struct EncoderAudioRequest {
    clips: Vec<Clip>,
    patch: CudaSlice<bf16>,
    subsample: [CudaSlice<bf16>; 2],
    hidden: CudaSlice<bf16>,
    norm: CudaSlice<bf16>,
    delta: CudaSlice<bf16>,
    qkv: [CudaSlice<bf16>; 3],
    core: CudaSlice<bf16>,
    expanded: CudaSlice<bf16>,
    activation: CudaSlice<bf16>,
    clipped: CudaSlice<bf16>,
    projected: CudaSlice<bf16>,
    embed_norm: CudaSlice<bf16>,
    features: CudaSlice<bf16>,
}

impl EncoderAudioRuntime {
    pub(super) fn from_catalog(
        model: &ModelSpec,
        catalog: &mut WeightCatalog,
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
    ) -> Result<Self> {
        let AudioConfig::Encoder(a) = model.audio.clone().context("audio configuration missing")?
        else {
            anyhow::bail!("encoder audio configuration required");
        };
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "Gemma4 audio encoder requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        let h = a.hidden;
        let s = &device.stream;
        let module = cubin::module(&device.ctx, "vision_ops")?;
        let common_module = cubin::module(&device.ctx, "q38_common")?;
        let ops = AudioOps {
            patch: module.load_function("masked_strided_patch_bf16")?,
            activation: module.load_function("activation_bf16")?,
            depthwise: module.load_function("causal_depthwise_conv_bf16")?,
            attention: cubin::module(&device.ctx, "attention")?
                .load_function("relative_window_attention_d128")?,
            branch: common_module.load_function("rms_scaled_branch_add")?,
            residual: cubin::module(&device.ctx, "q38_vision_io")?
                .load_function("q38_vision_residual")?,
            clamp: module.load_function("vision_clamp_bf16")?,
            layer_norm: common_module.load_function("q38_layer_norm")?,
            gather: module.load_function("vision_row_gather")?,
        };
        let p = if model.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            "audio_tower"
        } else {
            "model.audio_tower"
        };
        let mut subsample = Vec::new();
        for (index, input, output) in [
            (0, 1, a.subsample_channels[0]),
            (1, a.subsample_channels[0], a.subsample_channels[1]),
        ] {
            let name = format!("{p}.subsample_conv_projection.layer{index}");
            subsample.push((
                ClippedLinear {
                    weight: catalog.take_bf16(
                        &format!("{name}.conv.weight"),
                        &[output as usize, input as usize, 3, 3],
                    )?,
                    shape: [output, input * 9],
                    bounds: None,
                },
                catalog.take_bf16(&format!("{name}.norm.weight"), &[output as usize])?,
            ));
        }
        let relative_rows = (a.chunk + a.context_left - 1) / 2 + 1;
        let relative_input = relative_positions(relative_rows, h)?;
        let relative_input = s.clone_htod(&relative_input)?;
        let scratch = s.alloc_zeros(relative_rows as usize * h as usize)?;
        let mut blocks = Vec::new();
        for index in 0..a.layers {
            let prefix = format!("{p}.layers.{index}");
            let norm = |catalog: &mut WeightCatalog, name: &str| {
                catalog.take_bf16(&format!("{prefix}.{name}.weight"), &[h as usize])
            };
            let linear = |catalog: &mut WeightCatalog, name: &str, shape| {
                let name = format!("{prefix}.{name}");
                ClippedLinear::take(
                    catalog,
                    &format!("{name}.linear.weight"),
                    shape,
                    Some(&name),
                )
            };
            let mut ff = Vec::new();
            for i in 1..=2 {
                ff.push(FeedForward {
                    pre: norm(catalog, &format!("feed_forward{i}.pre_layer_norm"))?,
                    post: norm(catalog, &format!("feed_forward{i}.post_layer_norm"))?,
                    up: linear(catalog, &format!("feed_forward{i}.ffw_layer_1"), [h * 4, h])?,
                    down: linear(catalog, &format!("feed_forward{i}.ffw_layer_2"), [h, h * 4])?,
                });
            }
            let relative_weight = ClippedLinear::take(
                catalog,
                &format!("{prefix}.self_attn.relative_k_proj.weight"),
                [h, h],
                None,
            )?;
            relative_weight.prepare(blas, relative_rows)?;
            let relative = s.alloc_zeros(relative_rows as usize * h as usize)?;
            relative_weight.run(
                s,
                blas,
                &ops.clamp,
                stage_view(&relative_input, s, [relative_rows, h])?,
                TensorMut(stage_view(&scratch, s, [relative_rows, h])?),
                &mut TensorMut(stage_view(&relative, s, [relative_rows, h])?),
            )?;
            let scale_parameter = catalog.take_bf16(
                &format!("{prefix}.self_attn.per_dim_scale"),
                &[(h / a.heads) as usize],
            )?;
            let scale = s.alloc_zeros((h / a.heads) as usize)?;
            unsafe {
                s.launch_builder(&ops.activation)
                    .arg(&scale_parameter)
                    .arg(&scale)
                    .arg(&1u32)
                    .arg(&(h / a.heads))
                    .arg(&3i32)
                    .launch(flat((h / a.heads) as usize))?;
            }
            blocks.push(Block {
                ff: ff
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("audio FFN count"))?,
                pre_attention: norm(catalog, "norm_pre_attn")?,
                post_attention: norm(catalog, "norm_post_attn")?,
                final_norm: norm(catalog, "norm_out")?,
                projections: [
                    linear(catalog, "self_attn.q_proj", [h, h])?,
                    linear(catalog, "self_attn.k_proj", [h, h])?,
                    linear(catalog, "self_attn.v_proj", [h, h])?,
                    linear(catalog, "self_attn.post", [h, h])?,
                ],
                relative,
                scale,
                conv_pre: norm(catalog, "lconv1d.pre_layer_norm")?,
                conv_norm: norm(catalog, "lconv1d.conv_norm")?,
                conv_start: linear(catalog, "lconv1d.linear_start", [h * 2, h])?,
                conv_end: linear(catalog, "lconv1d.linear_end", [h, h])?,
                depthwise: catalog.take_bf16(
                    &format!("{prefix}.lconv1d.depthwise_conv1d.weight"),
                    &[h as usize, 1, a.conv_kernel as usize],
                )?,
            });
            s.synchronize()?;
        }
        let output = a.output;
        Ok(Self {
            input: ClippedLinear::take(
                catalog,
                &format!("{p}.subsample_conv_projection.input_proj_linear.weight"),
                [h, h],
                None,
            )?,
            output: ClippedLinear::take(
                catalog,
                &format!("{p}.output_proj.weight"),
                [output, h],
                None,
            )?,
            output_bias: catalog.take_bf16(&format!("{p}.output_proj.bias"), &[output as usize])?,
            projection: ClippedLinear::take(
                catalog,
                if model.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                    "embed_audio.embedding_projection.weight"
                } else {
                    "model.embed_audio.embedding_projection.weight"
                },
                [model.hidden, output],
                None,
            )?,
            ones: s.clone_htod(&vec![bf16::ONE; output as usize])?,
            zeros: s.alloc_zeros(a.subsample_channels[0].max(a.subsample_channels[1]) as usize)?,
            clip: [
                s.clone_htod(&[bf16::from_f32(-a.gradient_clip)])?,
                s.clone_htod(&[bf16::from_f32(a.gradient_clip)])?,
            ],
            config: a,
            width: model.hidden,
            subsample: subsample
                .try_into()
                .map_err(|_| anyhow::anyhow!("audio subsampler count"))?,
            blocks,
            common,
            ops,
            io: Arc::new(VisionIo::new(device, model.hidden)?),
        })
    }

    pub(super) fn request_bytes(
        model: &ModelSpec,
        input: &MultimodalInput<'_>,
        capacity: usize,
    ) -> Result<usize> {
        input.validate(model, capacity)?;
        let AudioConfig::Encoder(a) = model
            .audio
            .as_ref()
            .context("audio configuration missing")?
        else {
            anyhow::bail!("encoder audio configuration required");
        };
        let frames = input
            .audio
            .iter()
            .map(active_frames)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .context("audio request has no clips")?;
        let t1 = frames.div_ceil(2);
        let rows = t1.div_ceil(2);
        let c0 = a.subsample_channels[0] as usize;
        let c1 = a.subsample_channels[1] as usize;
        let patch = (t1 * 64 * 9).max(rows * 32 * c0 * 9);
        let working = patch
            + t1 * 64 * c0
            + rows * 32 * c1
            + rows
                * (11 * a.hidden as usize
                    + 8 * a.hidden as usize
                    + 2 * a.output as usize
                    + model.hidden as usize);
        let mut bytes = working.checked_mul(2).context("audio workspace overflow")?;
        for clip in input.audio {
            let frames = active_frames(clip)?;
            let resident =
                frames * 128 * 2 + frames + frames.div_ceil(2) + frames.div_ceil(4) * 5 + 32;
            bytes = bytes
                .checked_add(resident)
                .context("audio request overflow")?;
        }
        Ok(bytes)
    }

    pub(super) fn empty_features(
        &self,
        device: &Device,
        positions: PositionPlan,
    ) -> Result<EncodedImages> {
        let features = device.stream.alloc_zeros(
            positions
                .feature_rows()
                .checked_mul(self.width as usize)
                .context("media feature size overflow")?,
        )?;
        EncodedImages::new(positions, features, self.io.clone())
    }

    pub(super) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: &PositionPlan,
    ) -> Result<EncoderAudioRequest> {
        let s = &device.stream;
        let mut clips = Vec::new();
        for (clip, slot) in input.audio.iter().zip(positions.audio_slots()) {
            let frames = u32::try_from(active_frames(clip)?)?;
            let rows = frames.div_ceil(4);
            let masks = [1, 2, 4].map(|stride| {
                clip.mask
                    .iter()
                    .take(frames as usize)
                    .step_by(stride)
                    .map(|&v| u8::from(v))
                    .collect::<Vec<_>>()
            });
            let indices = masks[2]
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (v != 0).then_some(i as i32))
                .collect::<Vec<_>>();
            let valid = indices.len() as u32;
            ensure!(
                slot.features.len() == valid as usize,
                "audio slot extent mismatch"
            );
            clips.push(Clip {
                input: s.clone_htod(
                    &clip
                        .features
                        .iter()
                        .take(frames as usize * 128)
                        .copied()
                        .map(bf16::from_f32)
                        .collect::<Vec<_>>(),
                )?,
                masks: [
                    s.clone_htod(&masks[0])?,
                    s.clone_htod(&masks[1])?,
                    s.clone_htod(&masks[2])?,
                ],
                indices: s.clone_htod(&indices)?,
                meta: s.clone_htod(&[0, rows as i32, rows as i32, rows as i32, 0, 0, 0, 0])?,
                frames,
                feature_start: slot.features.start,
                valid,
            });
            self.subsample[0].0.prepare(blas, frames.div_ceil(2) * 64)?;
            self.subsample[1].0.prepare(blas, rows * 32)?;
            self.input.prepare(blas, rows)?;
            self.projection.prepare(blas, rows)?;
            blas.prepare_biased(
                rows,
                self.config.output,
                self.config.hidden,
                stage_view(&self.output_bias, s, [self.config.output])?,
                LinearBiasMode::BeforeOutputRound,
            )?;
            for block in &self.blocks {
                for ff in &block.ff {
                    ff.up.prepare(blas, rows)?;
                    ff.down.prepare(blas, rows)?;
                }
                for projection in &block.projections {
                    projection.prepare(blas, rows)?;
                }
                block.conv_start.prepare(blas, rows)?;
                block.conv_end.prepare(blas, rows)?;
            }
        }
        let frames = clips
            .iter()
            .map(|c| c.frames as usize)
            .max()
            .context("no audio clips")?;
        let t1 = frames.div_ceil(2);
        let rows = t1.div_ceil(2);
        let h = self.config.hidden as usize;
        let output = self.config.output as usize;
        let c0 = self.config.subsample_channels[0] as usize;
        let c1 = self.config.subsample_channels[1] as usize;
        Ok(EncoderAudioRequest {
            clips,
            patch: s.alloc_zeros((t1 * 64 * 9).max(rows * 32 * c0 * 9))?,
            subsample: [s.alloc_zeros(t1 * 64 * c0)?, s.alloc_zeros(rows * 32 * c1)?],
            hidden: s.alloc_zeros(rows * h)?,
            norm: s.alloc_zeros(rows * h)?,
            delta: s.alloc_zeros(rows * h)?,
            qkv: [
                s.alloc_zeros(rows * h)?,
                s.alloc_zeros(rows * h)?,
                s.alloc_zeros(rows * h)?,
            ],
            core: s.alloc_zeros(rows * h)?,
            expanded: s.alloc_zeros(rows * 4 * h)?,
            activation: s.alloc_zeros(rows * 4 * h)?,
            clipped: s.alloc_zeros(rows * 4 * h)?,
            projected: s.alloc_zeros(rows * output)?,
            embed_norm: s.alloc_zeros(rows * output)?,
            features: s.alloc_zeros(rows * self.width as usize)?,
        })
    }

    fn activate(
        &self,
        s: &Arc<CudaStream>,
        input: &CudaSlice<bf16>,
        output: &CudaSlice<bf16>,
        rows: u32,
        width: u32,
        mode: i32,
    ) -> Result<()> {
        unsafe {
            s.launch_builder(&self.ops.activation)
                .arg(input)
                .arg(output)
                .arg(&rows)
                .arg(&width)
                .arg(&mode)
                .launch(flat(rows as usize * width as usize))?;
        }
        Ok(())
    }

    fn clamp(
        &self,
        s: &Arc<CudaStream>,
        input: &CudaSlice<bf16>,
        output: &CudaSlice<bf16>,
        rows: u32,
    ) -> Result<()> {
        let count = u64::from(rows) * u64::from(self.config.hidden);
        unsafe {
            s.launch_builder(&self.ops.clamp)
                .arg(input)
                .arg(output)
                .arg(&count)
                .arg(&self.clip[0])
                .arg(&self.clip[1])
                .launch(flat(count as usize))?;
        }
        Ok(())
    }

    fn norm(
        &self,
        s: &Arc<CudaStream>,
        domain: RowDomain,
        input: &CudaSlice<bf16>,
        output: &CudaSlice<bf16>,
        weight: &CudaSlice<bf16>,
        width: u32,
    ) -> Result<()> {
        let rows = domain.row_capacity;
        self.common.norm.rms_with(
            s,
            domain,
            stage_view(input, s, [rows, 1, width])?,
            stage_view(weight, s, [width])?,
            &mut TensorMut(stage_view(output, s, [rows, 1, width])?),
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps: self.config.rms_eps,
            },
        )
    }

    fn branch(
        &self,
        s: &Arc<CudaStream>,
        work: &EncoderAudioRequest,
        weight: &CudaSlice<bf16>,
        rows: u32,
        scale: f32,
    ) -> Result<()> {
        unsafe {
            s.launch_builder(&self.ops.branch)
                .arg(&work.hidden)
                .arg(&work.delta)
                .arg(weight)
                .arg(&self.config.hidden)
                .arg(&self.config.rms_eps)
                .arg(&self.config.gradient_clip)
                .arg(&scale)
                .launch(grid(rows as usize, 256))?;
        }
        Ok(())
    }

    fn feed_forward(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        work: &EncoderAudioRequest,
        ff: &FeedForward,
        domain: RowDomain,
        mut trace: Option<(&mut crate::trace::Trace, &str)>,
    ) -> Result<()> {
        let rows = domain.row_capacity;
        let h = self.config.hidden;
        self.clamp(s, &work.hidden, &work.delta, rows)?;
        self.norm(s, domain, &work.delta, &work.norm, &ff.pre, h)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace(
                s,
                &mut Some(trace),
                &format!("{prefix}.pre"),
                &work.norm,
                rows,
                h,
            )?;
        }
        self.linear(s, blas, work, &ff.up, (&work.norm, &work.expanded), rows)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace(
                s,
                &mut Some(trace),
                &format!("{prefix}.up"),
                &work.expanded,
                rows,
                h * 4,
            )?;
        }
        self.activate(s, &work.expanded, &work.activation, rows, h * 4, 1)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace(
                s,
                &mut Some(trace),
                &format!("{prefix}.act"),
                &work.activation,
                rows,
                h * 4,
            )?;
        }
        self.linear(
            s,
            blas,
            work,
            &ff.down,
            (&work.activation, &work.delta),
            rows,
        )?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace(
                s,
                &mut Some(trace),
                &format!("{prefix}.down"),
                &work.delta,
                rows,
                h,
            )?;
        }
        self.branch(s, work, &ff.post, rows, self.config.residual_weight)
    }

    fn linear(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        work: &EncoderAudioRequest,
        weight: &ClippedLinear,
        buffers: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        rows: u32,
    ) -> Result<()> {
        let (input, output) = buffers;
        weight.run(
            s,
            blas,
            &self.ops.clamp,
            stage_view(input, s, [rows, weight.shape[1]])?,
            TensorMut(stage_view(&work.clipped, s, [rows, weight.shape[1]])?),
            &mut TensorMut(stage_view(output, s, [rows, weight.shape[0]])?),
        )
    }

    pub(super) fn encode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        work: EncoderAudioRequest,
        features: &CudaSlice<bf16>,
        mut trace: Option<&mut crate::trace::Trace>,
    ) -> Result<()> {
        let a = &self.config;
        let h = a.hidden;
        for (clip_index, clip) in work.clips.iter().enumerate() {
            let rows = clip.frames.div_ceil(4);
            let domain = RowDomain {
                meta: SeqRef {
                    ptr: clip.meta.device_ptr(s).0,
                },
                row_base: 0,
                row_capacity: rows,
            };
            for i in 0..2 {
                let (time, frequency, channels, input) = if i == 0 {
                    (clip.frames, 128u32, 1, &clip.input)
                } else {
                    (
                        clip.frames.div_ceil(2),
                        64,
                        a.subsample_channels[0],
                        &work.subsample[0],
                    )
                };
                let out_h = time.div_ceil(2);
                let out_rows = out_h * frequency.div_ceil(2);
                let width = a.subsample_channels[i];
                unsafe {
                    s.launch_builder(&self.ops.patch)
                        .arg(input)
                        .arg(&clip.masks[i])
                        .arg(&work.patch)
                        .arg(&time)
                        .arg(&frequency)
                        .arg(&channels)
                        .arg(&3u32)
                        .arg(&3u32)
                        .arg(&2u32)
                        .arg(&2u32)
                        .arg(&1u32)
                        .arg(&1u32)
                        .arg(&1u32)
                        .arg(&1u32)
                        .arg(&0u32)
                        .arg(&out_h)
                        .launch(flat(out_rows as usize * channels as usize * 9))?;
                }
                self.subsample[i].0.run(
                    s,
                    blas,
                    &self.ops.clamp,
                    stage_view(&work.patch, s, [out_rows, channels * 9])?,
                    TensorMut(stage_view(&work.patch, s, [out_rows, channels * 9])?),
                    &mut TensorMut(stage_view(&work.subsample[i], s, [out_rows, width])?),
                )?;
                unsafe {
                    s.launch_builder(&self.ops.layer_norm)
                        .arg(&work.subsample[i])
                        .arg(&self.subsample[i].1)
                        .arg(&self.zeros)
                        .arg(&work.subsample[i])
                        .arg(&out_rows)
                        .arg(&1u32)
                        .arg(&width)
                        .arg(&u64::from(width))
                        .arg(&u64::from(width))
                        .arg(&1u64)
                        .arg(&u64::from(width))
                        .arg(&u64::from(width))
                        .arg(&1u64)
                        .arg(&a.rms_eps)
                        .launch(grid(out_rows as usize, 256))?;
                }
                self.activate(
                    s,
                    &work.subsample[i],
                    &work.subsample[i],
                    out_rows,
                    width,
                    0,
                )?;
                Self::trace(
                    s,
                    &mut trace,
                    &format!("audio.{clip_index}.subsample{i}"),
                    &work.subsample[i],
                    out_rows,
                    width,
                )?;
            }
            self.linear(
                s,
                blas,
                &work,
                &self.input,
                (&work.subsample[1], &work.hidden),
                rows,
            )?;
            Self::trace(
                s,
                &mut trace,
                &format!("audio.{clip_index}.input"),
                &work.hidden,
                rows,
                h,
            )?;
            for (index, block) in self.blocks.iter().enumerate() {
                let prefix = format!("audio.{clip_index}.ff1");
                self.feed_forward(
                    s,
                    blas,
                    &work,
                    &block.ff[0],
                    domain,
                    if index == 0 {
                        trace.as_deref_mut().map(|trace| (trace, prefix.as_str()))
                    } else {
                        None
                    },
                )?;
                if index == 0 {
                    Self::trace(
                        s,
                        &mut trace,
                        &format!("audio.{clip_index}.ff1"),
                        &work.hidden,
                        rows,
                        h,
                    )?;
                }
                self.clamp(s, &work.hidden, &work.delta, rows)?;
                self.norm(s, domain, &work.delta, &work.norm, &block.pre_attention, h)?;
                for (projection, output) in block.projections[..3].iter().zip(&work.qkv) {
                    self.linear(s, blas, &work, projection, (&work.norm, output), rows)?;
                }
                let q_scale = (128_f64.powf(-0.5) / std::f64::consts::LN_2) as f32;
                let k_scale = (1_f64.exp().ln_1p() / std::f64::consts::LN_2) as f32;
                unsafe {
                    s.launch_builder(&self.ops.attention)
                        .arg(&work.qkv[0])
                        .arg(&work.qkv[1])
                        .arg(&work.qkv[2])
                        .arg(&block.relative)
                        .arg(&block.scale)
                        .arg(&clip.masks[2])
                        .arg(&work.core)
                        .arg(&rows)
                        .arg(&a.heads)
                        .arg(&a.chunk)
                        .arg(&a.context_left)
                        .arg(&q_scale)
                        .arg(&k_scale)
                        .arg(&a.logit_cap)
                        .arg(&a.invalid_logit)
                        .launch(LaunchConfig {
                            grid_dim: (rows, a.heads, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                self.linear(
                    s,
                    blas,
                    &work,
                    &block.projections[3],
                    (&work.core, &work.delta),
                    rows,
                )?;
                self.branch(s, &work, &block.post_attention, rows, 1.0)?;
                if index == 0 {
                    Self::trace(
                        s,
                        &mut trace,
                        &format!("audio.{clip_index}.attention"),
                        &work.hidden,
                        rows,
                        h,
                    )?;
                }
                self.norm(s, domain, &work.hidden, &work.norm, &block.conv_pre, h)?;
                self.linear(
                    s,
                    blas,
                    &work,
                    &block.conv_start,
                    (&work.norm, &work.expanded),
                    rows,
                )?;
                self.activate(s, &work.expanded, &work.activation, rows, h, 2)?;
                unsafe {
                    s.launch_builder(&self.ops.depthwise)
                        .arg(&work.activation)
                        .arg(&block.depthwise)
                        .arg(&work.core)
                        .arg(&rows)
                        .arg(&h)
                        .arg(&a.conv_kernel)
                        .launch(flat(rows as usize * h as usize))?;
                }
                self.clamp(s, &work.core, &work.delta, rows)?;
                self.norm(s, domain, &work.delta, &work.norm, &block.conv_norm, h)?;
                self.activate(s, &work.norm, &work.activation, rows, h, 1)?;
                self.linear(
                    s,
                    blas,
                    &work,
                    &block.conv_end,
                    (&work.activation, &work.delta),
                    rows,
                )?;
                unsafe {
                    s.launch_builder(&self.ops.residual)
                        .arg(&work.hidden)
                        .arg(&work.delta)
                        .arg(&(u64::from(rows) * u64::from(h)))
                        .launch(flat(rows as usize * h as usize))?;
                }
                self.feed_forward(s, blas, &work, &block.ff[1], domain, None)?;
                if index == 0 {
                    Self::trace(
                        s,
                        &mut trace,
                        &format!("audio.{clip_index}.ff2"),
                        &work.hidden,
                        rows,
                        h,
                    )?;
                }
                self.clamp(s, &work.hidden, &work.delta, rows)?;
                self.norm(s, domain, &work.delta, &work.hidden, &block.final_norm, h)?;
                Self::trace(
                    s,
                    &mut trace,
                    &format!("audio.{clip_index}.layer{index}"),
                    &work.hidden,
                    rows,
                    h,
                )?;
            }
            blas.linear_biased(
                stage_view(&self.output.weight, s, self.output.shape)?,
                stage_view(&self.output_bias, s, [a.output])?,
                stage_view(&work.hidden, s, [rows, h])?,
                &mut TensorMut(stage_view(&work.projected, s, [rows, a.output])?),
                LinearBiasMode::BeforeOutputRound,
            )?;
            Self::trace(
                s,
                &mut trace,
                &format!("audio.{clip_index}.tower"),
                &work.projected,
                rows,
                a.output,
            )?;
            self.norm(
                s,
                domain,
                &work.projected,
                &work.embed_norm,
                &self.ones,
                a.output,
            )?;
            self.linear(
                s,
                blas,
                &work,
                &self.projection,
                (&work.embed_norm, &work.features),
                rows,
            )?;
            Self::trace(
                s,
                &mut trace,
                &format!("audio.{clip_index}.features"),
                &work.features,
                rows,
                self.width,
            )?;
            let start = clip
                .feature_start
                .checked_mul(self.width as usize)
                .context("audio feature offset overflow")?;
            let end = start
                .checked_add(clip.valid as usize * self.width as usize)
                .context("audio feature extent overflow")?;
            ensure!(
                end <= features.len(),
                "audio feature output exceeds allocation"
            );
            unsafe {
                s.launch_builder(&self.ops.gather)
                    .arg(&work.features)
                    .arg(&clip.indices)
                    .arg(&features.slice(start..end))
                    .arg(&clip.valid)
                    .arg(&rows)
                    .arg(&self.width)
                    .launch(flat(clip.valid as usize * self.width as usize))?;
            }
        }
        s.synchronize()?;
        Ok(())
    }

    fn trace(
        s: &Arc<CudaStream>,
        trace: &mut Option<&mut crate::trace::Trace>,
        name: &str,
        data: &CudaSlice<bf16>,
        rows: u32,
        width: u32,
    ) -> Result<()> {
        if let Some(trace) = trace.as_mut() {
            let values = s.clone_dtoh(&data.slice(..rows as usize * width as usize))?;
            trace.add(
                name.into(),
                vec![rows as usize, width as usize],
                values.into_iter().map(bf16::to_f32).collect(),
            )?;
        }
        Ok(())
    }
}

pub(super) struct RawAudioEmbedder {
    config: crate::model_spec::RawAudioConfig,
    projection: CudaSlice<bf16>,
    ones: CudaSlice<bf16>,
    cast: CudaFunction,
    norm: RawAudioNorm,
    io: Arc<VisionIo>,
}

enum RawAudioNorm {
    Bf16(CommonOpsRef),
    #[cfg(feature = "cuda")]
    Fp16 {
        rms: CudaFunction,
        vision: Arc<crate::backend::gpu::CudaModule>,
    },
}

enum RawAudioInput {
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
fn raw_half_samples(samples: &[f32]) -> Result<Vec<bf16>> {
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

pub(super) struct RawAudioRequest {
    positions: PositionPlan,
    input: RawAudioInput,
    norm: CudaSlice<bf16>,
    projected: Option<CudaSlice<bf16>>,
    rows: u32,
}

impl RawAudioEmbedder {
    const PROJECTION: &'static str = "model.embed_audio.embedding_projection.weight";

    pub(super) fn from_catalog(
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

    fn new(
        config: &crate::model_spec::RawAudioConfig,
        device: &Device,
        common: CommonOpsRef,
        projection: CudaSlice<bf16>,
    ) -> Result<Self> {
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let cast = vision.load_function("vision_affine_cast_bf16")?;
        #[cfg(feature = "cuda")]
        let (projection, norm, one) = if device.info.arch.fp16_stored_half() {
            let mut projection = projection;
            let mut words = device.stream.clone_dtoh(&projection)?;
            crate::tensors::bf16_table_to_runtime_half(Self::PROJECTION, &mut words)?;
            device.stream.memcpy_htod(&words, &mut projection)?;
            let rms = cubin::module(&device.ctx, "norm")?.load_function("rms_norm")?;
            (
                projection,
                RawAudioNorm::Fp16 { rms, vision },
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

    pub(super) fn request_bytes(model: &ModelSpec, plan: &PositionPlan) -> Result<[usize; 2]> {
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

    pub(super) fn empty_features(
        &self,
        device: &Device,
        positions: PositionPlan,
    ) -> Result<EncodedImages> {
        let features = device
            .stream
            .alloc_zeros(positions.feature_rows() * self.config.output as usize)?;
        EncodedImages::new(positions, features, self.io.clone())
    }

    pub(super) fn prepare(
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

    pub(super) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: RawAudioRequest,
        features: &CudaSlice<bf16>,
        mut trace: Option<&mut crate::trace::Trace>,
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
                    crate::op_contract::ExecutionPhase::Prefill,
                    LinearWeightRef::Bf16(weight),
                    x,
                    &mut TensorMut(y),
                )?;
            }
            #[cfg(feature = "cuda")]
            (
                RawAudioNorm::Fp16 { rms, vision },
                RawAudioInput::Fp16 {
                    samples,
                    accumulator,
                },
            ) => {
                unsafe {
                    stream
                        .launch_builder(rms)
                        .arg(samples)
                        .arg(&self.ones)
                        .arg(&request.norm)
                        .arg(&(rows as i32))
                        .arg(&(width as i32))
                        .arg(&self.config.rms_eps)
                        .launch(grid(rows as usize, 256))?;
                }
                blas.linear_wide_f32(
                    weight,
                    x,
                    &mut TensorMut(dense(accumulator, stream, shape)?),
                )?;
                crate::backend::cuda::cubin::prepare_fp16_store_at(true, stream, vision)?;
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
                crate::backend::cuda::cubin::finish_fp16_store_at(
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
        trace: &mut Option<&mut crate::trace::Trace>,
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

#[cfg(all(test, feature = "cuda"))]
mod raw_tests {
    use super::*;
    use crate::vision_input::ImageGrid;

    #[test]
    fn raw_half_waveform_range_and_storage() -> Result<()> {
        let words = raw_half_samples(&[1.0, 0.5, -0.0, -65504.0, 65504.0])?;
        assert_eq!(
            words.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [0x3c00, 0x3800, 0x8000, 0xfbff, 0x7bff]
        );
        assert_eq!(words[0].to_f32() / words[1].to_f32(), 256.0);
        for value in [
            65505.0,
            -65505.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert!(raw_half_samples(&[1.0, value]).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an admitted GPU for raw waveform normalization, projection and splice"]
    fn raw_audio_norm_projection_and_splice_gpu() -> Result<()> {
        use crate::backend::cuda::{closure::Closure, ops::Ops};
        let spec = ModelSpec::gemma4(
            &serde_json::from_str(include_str!("../../../tests/data/gemma4-12b-config.json"))?,
            &serde_json::Value::Null,
        )?;
        let Some(AudioConfig::Raw(cfg)) = spec.audio.as_ref() else {
            anyhow::bail!("unified raw audio config missing")
        };
        let (frame, width) = (cfg.frame as usize, cfg.output as usize);
        assert_eq!((frame, width), (640, 3840));
        let device = Device::new(0)?;
        let s = &device.stream;
        let fp16 = device.info.arch.fp16_stored_half();
        let common = CommonOpsRef::new(&device.ctx)?;
        let mut blas = Blas::new(
            &device,
            &Ops::new(&device.ctx)?,
            &std::env::temp_dir(),
            std::rc::Rc::new(Closure::new(false, "raw audio gate".into())),
        )?;
        let mut weight = vec![bf16::ZERO; width * frame];
        for (out, row) in weight.chunks_exact_mut(frame).enumerate() {
            row[out * 37 % frame] = bf16::from_f32(if out % 2 == 0 { 1.0 } else { -0.5 });
        }
        let runtime = RawAudioEmbedder::new(cfg, &device, common.clone(), s.clone_htod(&weight)?)?;
        let physical = |v: f32| {
            if fp16 {
                half::f16::from_f32(v).to_f32()
            } else {
                bf16::from_f32(v).to_f32()
            }
        };
        let palette = [1.0, 0.5, -0.25, 2.0, -0.125, 0.125, -1.0];
        let samples: Vec<_> = (0..4 * frame)
            .map(|i| palette[(i * 37 + i / frame * 31) % 7])
            .collect();
        let clips = [
            AudioClip {
                features: &samples[..3 * frame],
                mask: &[true, false, true],
            },
            AudioClip {
                features: &samples[3 * frame..],
                mask: &[true],
            },
        ];
        let pixels = vec![0.5; 6912];
        let grids = [ImageGrid { t: 1, h: 1, w: 1 }];
        let mut expected_norm = Vec::new();
        let mut expected_features = Vec::new();
        for index in [0, 2, 3] {
            let x = &samples[index * frame..(index + 1) * frame];
            let second_moment = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / frame as f64;
            let rms = (second_moment + f64::from(cfg.rms_eps)).sqrt();
            let row: Vec<_> = x
                .iter()
                .map(|&v| physical((f64::from(v) / rms) as f32))
                .collect();
            expected_features.extend((0..width).map(|out| {
                physical(row[out * 37 % frame] * if out % 2 == 0 { 1.0 } else { -0.5 })
            }));
            expected_norm.extend(row);
        }
        assert_ne!(&expected_features[..width], &expected_features[2 * width..]);
        for mixed in [false, true] {
            let mut ids = vec![2, cfg.start_token, cfg.token, cfg.token, cfg.end_token];
            let mut modalities = vec![0, 0, 3, 3, 0];
            if mixed {
                ids.extend([255999, 258880, 258882]);
                modalities.extend([0, 1, 0]);
            }
            ids.extend([cfg.start_token, cfg.token, cfg.end_token, 5]);
            modalities.extend([0, 3, 0, 0]);
            let input = MultimodalInput {
                input_ids: &ids,
                modality_ids: &modalities,
                pixel_values: if mixed { &pixels } else { &[] },
                grids: if mixed { &grids } else { &[] },
                audio: &clips,
            };
            let plan = input.validate(&spec, 32)?;
            let projected = usize::from(mixed) * 2 * 3 * width;
            assert_eq!(
                RawAudioEmbedder::request_bytes(&spec, &plan)?,
                [
                    6 * 3 * frame + projected + 32,
                    4 * 3 * frame + 4 * 3 * width + projected
                ]
            );
            let guard = bf16::from_bits(0x4a37);
            let features = s.clone_htod(&vec![guard; plan.feature_rows() * width])?;
            let request = runtime.prepare(&device, &mut blas, &input, &plan)?;
            let mut trace = crate::trace::Trace::default();
            runtime.encode(s, &blas, request, &features, Some(&mut trace))?;
            assert_eq!(trace.values("audio.raw_norm")?, expected_norm);
            assert_eq!(trace.values("audio.features")?, expected_features);
            let actual = s.clone_dtoh(&features)?;
            let mut expected = Vec::new();
            for chunk in expected_features.chunks_exact(width) {
                expected.extend(chunk.iter().map(|&v| {
                    if fp16 {
                        half::f16::from_f32(v).to_bits()
                    } else {
                        bf16::from_f32(v).to_bits()
                    }
                }));
            }
            if mixed {
                expected.splice(
                    2 * width..2 * width,
                    std::iter::repeat_n(guard.to_bits(), width),
                );
            }
            assert_eq!(
                actual.into_iter().map(bf16::to_bits).collect::<Vec<_>>(),
                expected
            );
        }
        if fp16 {
            weight[0] = bf16::from_f32(65536.0);
            let err = RawAudioEmbedder::new(cfg, &device, common.clone(), s.clone_htod(&weight)?)
                .err()
                .context("accepted an overflowing projection weight")?;
            assert!(err.to_string().contains(RawAudioEmbedder::PROJECTION));
            weight.fill(bf16::ZERO);
            weight[0] = bf16::from_f32(65280.0);
            weight[1] = bf16::from_f32(225.0);
            let runtime = RawAudioEmbedder::new(cfg, &device, common, s.clone_htod(&weight)?)?;
            let full = vec![1.0; frame];
            let input = MultimodalInput {
                input_ids: &[cfg.start_token, cfg.token, cfg.end_token],
                modality_ids: &[0, 3, 0],
                pixel_values: &[],
                grids: &[],
                audio: &[AudioClip {
                    features: &full,
                    mask: &[true],
                }],
            };
            let plan = input.validate(&spec, 32)?;
            let request = runtime.prepare(&device, &mut blas, &input, &plan)?;
            let features = s.alloc_zeros(width)?;
            let err = runtime
                .encode(s, &blas, request, &features, None)
                .expect_err("65505 rounded to finite FP16");
            assert!(format!("{err:#}").contains("65504"));
        }
        println!(
            "PASS RAW_AUDIO_PHYSICAL frame={frame} output={width} physical_fp16={fp16} rows=3 clips=2 direct=true mixed=true"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires an admitted GPU for the Turing encoder audio refusal"]
    fn encoder_audio_refuses_fp16_stored_half_before_binding_weights_gpu() -> Result<()> {
        use crate::backend::cuda::{closure::Closure, ops::Ops};
        use crate::backend::setup::DeviceArchitecture;
        let spec = ModelSpec::gemma4(
            &serde_json::from_str(include_str!("../../../tests/data/gemma4-e2b-config.json"))?,
            &serde_json::Value::Null,
        )?;
        ensure!(
            matches!(spec.audio, Some(AudioConfig::Encoder(_))),
            "encoder audio config missing"
        );
        let device = Device::new(0)?;
        let mut blas = Blas::new(
            &device,
            &Ops::new(&device.ctx)?,
            &std::env::temp_dir(),
            std::rc::Rc::new(Closure::new(false, "encoder audio refusal".into())),
        )?;
        for (sm, refused) in [(75, true), (80, false), (89, false)] {
            let mut d = device.clone();
            d.info.arch = DeviceArchitecture::Cuda(sm);
            let mut catalog = WeightCatalog {
                dense: None,
                classic: None,
                linear_format: crate::model_spec::LinearFormat::Bf16,
                tensors: Default::default(),
                manifest: crate::checkpoint::TensorManifest {
                    entries: Default::default(),
                    resident_bytes: 0,
                },
                bytes: 0,
                upload_content_sha256: None,
                upload_hashed_bytes: None,
                load_wall_ms: 0.0,
            };
            let common = CommonOpsRef::new(&d.ctx)?;
            let error = match AudioRuntime::from_catalog(&spec, &mut catalog, &d, &mut blas, common)
            {
                Ok(_) => anyhow::bail!("sm{sm} bound encoder audio from an empty catalog"),
                Err(error) => format!("{error:#}"),
            };
            ensure!(
                error.contains("requires native BF16 support") == refused,
                "sm{sm}: {error}"
            );
        }
        println!("PASS ENCODER_AUDIO_SM75_REFUSAL sm75=refused sm80=passed sm89=passed");
        Ok(())
    }
}
