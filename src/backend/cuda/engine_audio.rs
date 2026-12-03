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
    model_spec::{AudioConfig, AudioEncoderConfig, ModelSpec},
    vision_input::{AudioClip, AudioSlot, MultimodalInput, PositionPlan, SpliceRange},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

const MAX_AUDIO_MASK_FRAMES: usize = 3000;

fn active_frames(clip: &AudioClip<'_>) -> Result<usize> {
    clip.mask
        .iter()
        .rposition(|&valid| valid)
        .map(|last| last + 1)
        .context("audio clip has no valid frames")
}

fn ensure_supported_encoder_arch(arch: &crate::backend::setup::DeviceArchitecture) -> Result<()> {
    ensure!(
        !arch.fp16_stored_half(),
        "Gemma4 audio encoder requires native BF16 support; device architecture {arch} uses FP16 stored half"
    );
    Ok(())
}

fn validate_encoder_config(a: &AudioEncoderConfig, model_hidden: u32) -> Result<(u32, u32)> {
    ensure!(
        a.heads > 0 && a.heads <= 65_535,
        "audio encoder heads {} outside valid grid range 1..=65535",
        a.heads
    );
    ensure!(
        a.heads.checked_mul(128) == Some(a.hidden),
        "audio encoder hidden {} must equal heads ({}) * 128",
        a.hidden,
        a.heads
    );
    ensure!(
        a.hidden.checked_mul(4).is_some(),
        "audio encoder expanded hidden overflow"
    );
    ensure!(
        a.output > 0 && model_hidden > 0 && a.conv_kernel > 0,
        "audio encoder dimensions must be positive"
    );
    ensure!(
        a.subsample_channels[0] > 0 && a.subsample_channels[1] > 0,
        "audio encoder subsample channels must be positive"
    );
    ensure!(
        a.subsample_channels[0].checked_mul(9).is_some(),
        "audio encoder subsample0 patch width overflow"
    );
    let input_width = a.subsample_channels[1]
        .checked_mul(32)
        .context("audio encoder input projection width overflow")?;
    ensure!(
        a.chunk > 0 && a.context_left >= 2 && a.context_right == 0,
        "audio encoder requires chunk > 0, context_left >= 2, context_right == 0"
    );
    let context = a
        .chunk
        .checked_add(a.context_left)
        .and_then(|n| n.checked_sub(1))
        .context("audio encoder attention context overflow")?;
    let relative_rows = context / 2 + 1;
    ensure!(
        context <= 32 && a.context_left - 1 <= relative_rows,
        "audio encoder attention context={context} exceeds kernel limit 32 or relative_rows={relative_rows}"
    );
    ensure!(
        a.rms_eps.is_finite() && a.rms_eps > 0.0,
        "audio encoder rms_eps must be finite and positive"
    );
    ensure!(
        a.logit_cap.is_finite() && a.logit_cap > 0.0,
        "audio encoder logit_cap must be finite and positive"
    );
    ensure!(
        a.invalid_logit.is_finite(),
        "audio encoder invalid_logit must be finite"
    );
    ensure!(
        a.gradient_clip.is_finite()
            && a.gradient_clip > 0.0
            && bf16::from_f32(a.gradient_clip).is_finite(),
        "audio encoder gradient_clip must be finite and positive in BF16"
    );
    ensure!(
        a.residual_weight.is_finite(),
        "audio encoder residual_weight must be finite"
    );
    Ok((relative_rows, input_width))
}

pub(crate) fn relative_positions(rows: u32, width: u32) -> Result<Vec<bf16>> {
    ensure!(
        rows > 0 && width >= 4 && width.is_multiple_of(2),
        "relative position shape invalid"
    );
    let half = (width / 2) as usize;
    let total = (rows as usize)
        .checked_mul(width as usize)
        .context("relative position table overflow")?;
    let increment = -(10000_f64.ln() / f64::from(width / 2 - 1)) as f32;
    let inverse: Vec<f32> = (0..half)
        .map(|d| {
            let index = bf16::from_f32(d as f32).to_f32();
            let exponent = bf16::from_f32(index * increment).to_f32();
            bf16::from_f32(exponent.exp()).to_f32()
        })
        .collect();
    let mut out = Vec::with_capacity(total);
    for row in 0..rows {
        let position = bf16::from_f32((rows - 1 - row) as f32).to_f32();
        for &inv in &inverse {
            let phase = bf16::from_f32(position * inv).to_f32();
            out.push(bf16::from_f32(phase.sin()));
        }
        for &inv in &inverse {
            let phase = bf16::from_f32(position * inv).to_f32();
            out.push(bf16::from_f32(phase.cos()));
        }
    }
    Ok(out)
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
    masks: CudaSlice<u8>,
    mask_offsets: [usize; 3],
    mask_lens: [usize; 3],
    meta_indices: CudaSlice<i32>,
    frames: u32,
    feature_start: usize,
    valid: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkspaceLayout {
    patch: usize,
    sub: usize,
    hidden: usize,
    norm: usize,
    delta: usize,
    expanded: usize,
    qkv: [usize; 3],
    core: usize,
    clipped: usize,
    projected: usize,
    features: usize,
    total_elems: usize,
}

impl WorkspaceLayout {
    fn compute(a: &AudioEncoderConfig, model_hidden: u32, max_frames: usize) -> Result<Self> {
        ensure!(max_frames > 0, "audio workspace requires positive frames");
        let align8 = |n: usize| -> Result<usize> {
            n.checked_next_multiple_of(8)
                .context("audio workspace alignment overflow")
        };
        let mul = |x: usize, y: usize| -> Result<usize> {
            x.checked_mul(y).context("audio workspace extent overflow")
        };
        let t1 = max_frames.div_ceil(2);
        let rows = t1.div_ceil(2);
        let h = a.hidden as usize;
        let output = a.output as usize;
        let width = model_hidden as usize;
        let c0 = a.subsample_channels[0] as usize;
        let c1 = a.subsample_channels[1] as usize;

        let patch0 = mul(mul(t1, 64)?, 9)?;
        let patch1 = mul(mul(mul(rows, 32)?, c0)?, 9)?;
        let patch_a = align8(patch0.max(patch1))?;
        let sub0_a = align8(mul(mul(t1, 64)?, c0)?)?;
        let sub1_a = align8(mul(mul(rows, 32)?, c1)?)?;
        let h_a = align8(mul(rows, h)?)?;
        let h4_a = align8(mul(mul(rows, 4)?, h)?)?;
        let out_a = align8(mul(rows, output)?)?;
        let feat_a = align8(mul(rows, width)?)?;

        let sub = patch_a.max(h_a);
        let phase_a_end = sub
            .checked_add(sub0_a.max(sub1_a))
            .context("audio phase-A workspace overflow")?;

        let hidden = 0usize;
        let norm = h_a;
        let delta = mul(2, h_a)?;
        let expanded = mul(3, h_a)?;
        let qkv = [mul(3, h_a)?, mul(4, h_a)?, mul(5, h_a)?];
        let core = mul(6, h_a)?;
        let clipped = mul(7, h_a)?;
        let phase_b_end = clipped
            .checked_add(h4_a)
            .context("audio phase-B workspace overflow")?;

        let projected = h_a;
        let features = projected
            .checked_add(out_a)
            .context("audio phase-C projected overflow")?;
        let phase_c_end = features
            .checked_add(feat_a)
            .context("audio phase-C workspace overflow")?;

        Ok(Self {
            patch: 0,
            sub,
            hidden,
            norm,
            delta,
            expanded,
            qkv,
            core,
            clipped,
            projected,
            features,
            total_elems: phase_a_end.max(phase_b_end).max(phase_c_end),
        })
    }

    fn total_bytes(self) -> Result<usize> {
        self.total_elems
            .checked_mul(size_of::<bf16>())
            .context("audio workspace byte overflow")
    }
}

#[derive(Default)]
struct ClipHostBuffers {
    input: Vec<bf16>,
    masks: Vec<u8>,
    meta_indices: Vec<i32>,
}

struct ClipHostMeta {
    frames: u32,
    rows: u32,
    valid: u32,
    mask_offsets: [usize; 3],
    mask_lens: [usize; 3],
}

fn prepare_clip_host(
    clip: &AudioClip<'_>,
    slot: &AudioSlot,
    feature_rows: usize,
    bufs: &mut ClipHostBuffers,
) -> Result<ClipHostMeta> {
    ensure!(
        clip.mask.len() <= MAX_AUDIO_MASK_FRAMES,
        "audio clip mask length {} exceeds limit {MAX_AUDIO_MASK_FRAMES}",
        clip.mask.len()
    );
    let expected_features = clip
        .mask
        .len()
        .checked_mul(128)
        .context("audio clip feature length overflow")?;
    ensure!(
        clip.features.len() == expected_features,
        "audio clip features length {} does not match mask length {} * 128",
        clip.features.len(),
        clip.mask.len()
    );
    let frames_usize = active_frames(clip)?;
    let frames = u32::try_from(frames_usize).context("audio clip frames exceed u32")?;
    let rows = frames.div_ceil(4);
    let rows_i32 = i32::try_from(rows).context("audio clip rows exceed i32")?;

    let feat_elems = frames_usize
        .checked_mul(128)
        .context("audio clip active features overflow")?;
    bufs.input.clear();
    bufs.input.reserve(feat_elems);
    for &v in &clip.features[..feat_elems] {
        let h = bf16::from_f32(v);
        ensure!(
            v.is_finite() && h.is_finite(),
            "audio clip contains non-finite feature"
        );
        bufs.input.push(h);
    }

    bufs.masks.clear();
    let mut mask_offsets = [0usize; 3];
    let mut mask_lens = [0usize; 3];
    for (idx, stride) in [1usize, 2, 4].into_iter().enumerate() {
        mask_offsets[idx] = bufs.masks.len();
        bufs.masks.extend(
            clip.mask[..frames_usize]
                .iter()
                .step_by(stride)
                .map(|&v| u8::from(v)),
        );
        mask_lens[idx] = bufs.masks.len() - mask_offsets[idx];
    }

    bufs.meta_indices.clear();
    bufs.meta_indices
        .extend_from_slice(&[0, rows_i32, rows_i32, rows_i32, 0, 0, 0, 0]);
    let m2_start = mask_offsets[2];
    let m2_end = m2_start + mask_lens[2];
    for (i, &v) in bufs.masks[m2_start..m2_end].iter().enumerate() {
        if v != 0 {
            bufs.meta_indices
                .push(i32::try_from(i).context("audio valid row index exceeds i32")?);
        }
    }
    let valid_usize = bufs.meta_indices.len() - 8;
    ensure!(valid_usize > 0, "audio clip has zero valid output rows");
    ensure!(
        slot.features.len() == valid_usize && slot.features.end <= feature_rows,
        "audio slot extent mismatch"
    );
    let valid = u32::try_from(valid_usize).context("audio valid rows exceed u32")?;
    Ok(ClipHostMeta {
        frames,
        rows,
        valid,
        mask_offsets,
        mask_lens,
    })
}

struct PendingUploadDrop<'a> {
    stream: &'a Arc<CudaStream>,
    buffers: Vec<CudaSlice<bf16>>,
}

impl Drop for PendingUploadDrop<'_> {
    fn drop(&mut self) {
        if !self.buffers.is_empty() {
            let _ = self.stream.synchronize();
        }
    }
}

struct StreamSyncGuard<'a> {
    stream: &'a Arc<CudaStream>,
    armed: bool,
}

impl Drop for StreamSyncGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

pub(super) struct EncoderAudioRequest {
    clips: Vec<Clip>,
    slab: CudaSlice<bf16>,
    layout: WorkspaceLayout,
}

impl EncoderAudioRuntime {
    pub(super) fn from_catalog(
        model: &ModelSpec,
        catalog: &mut WeightCatalog,
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
    ) -> Result<Self> {
        ensure_supported_encoder_arch(&device.info.arch)?;
        ensure!(
            Arc::ptr_eq(&device.stream, blas.stream()),
            "audio stream differs from BLAS stream"
        );
        let AudioConfig::Encoder(a) = model.audio.clone().context("audio configuration missing")?
        else {
            anyhow::bail!("encoder audio configuration required");
        };
        let (relative_rows, input_width) = validate_encoder_config(&a, model.hidden)?;
        let h = a.hidden;
        let head_dim = h / a.heads;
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
        let relative_input = relative_positions(relative_rows, h)?;
        let relative_input = s.clone_htod(&relative_input)?;
        let mut blocks = Vec::with_capacity(a.layers as usize);
        let mut pending = PendingUploadDrop {
            stream: s,
            buffers: Vec::with_capacity((a.layers as usize).saturating_mul(2)),
        };
        let rel_elems = (relative_rows as usize)
            .checked_mul(h as usize)
            .context("audio relative position extent overflow")?;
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
            if index == 0 {
                relative_weight.prepare(blas, relative_rows)?;
            }
            let scale_parameter = catalog.take_bf16(
                &format!("{prefix}.self_attn.per_dim_scale"),
                &[head_dim as usize],
            )?;
            let relative = unsafe { s.alloc::<bf16>(rel_elems)? };
            let scale = unsafe { s.alloc::<bf16>(head_dim as usize)? };
            let mut layer_sync = StreamSyncGuard {
                stream: s,
                armed: true,
            };
            let rel_view = stage_view(&relative, s, [relative_rows, h])?;
            relative_weight.run(
                s,
                blas,
                &ops.clamp,
                stage_view(&relative_input, s, [relative_rows, h])?,
                TensorMut(rel_view),
                &mut TensorMut(rel_view),
            )?;
            pending.buffers.push(relative_weight.weight);
            unsafe {
                s.launch_builder(&ops.activation)
                    .arg(&scale_parameter)
                    .arg(&scale)
                    .arg(&1u32)
                    .arg(&head_dim)
                    .arg(&3i32)
                    .launch(flat(head_dim as usize))?;
            }
            pending.buffers.push(scale_parameter);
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
            layer_sync.armed = false;
        }
        if !pending.buffers.is_empty() {
            s.synchronize()?;
            pending.buffers.clear();
        }
        let output = a.output;
        Ok(Self {
            input: ClippedLinear::take(
                catalog,
                &format!("{p}.subsample_conv_projection.input_proj_linear.weight"),
                [h, input_width],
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
        validate_encoder_config(a, model.hidden)?;
        let frames = input
            .audio
            .iter()
            .map(active_frames)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .context("audio request has no clips")?;
        let mut bytes = WorkspaceLayout::compute(a, model.hidden, frames)?.total_bytes()?;
        for clip in input.audio {
            let frames = active_frames(clip)?;
            let feat_bytes = frames
                .checked_mul(256)
                .context("audio clip feature byte overflow")?;
            let meta_bytes = frames
                .div_ceil(4)
                .checked_mul(5)
                .and_then(|n| n.checked_add(32))
                .context("audio clip metadata byte overflow")?;
            let resident = feat_bytes
                .checked_add(frames)
                .and_then(|n| n.checked_add(frames.div_ceil(2)))
                .and_then(|n| n.checked_add(meta_bytes))
                .context("audio clip resident byte overflow")?;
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
        ensure!(
            Arc::ptr_eq(&device.stream, blas.stream()),
            "audio prepare stream differs from BLAS stream"
        );
        let slots = positions.audio_slots();
        ensure!(
            !input.audio.is_empty() && input.audio.len() == slots.len(),
            "audio clip/slot count mismatch: clips={} slots={}",
            input.audio.len(),
            slots.len()
        );
        let s = &device.stream;
        let feature_rows = positions.feature_rows();
        let mut clips = Vec::with_capacity(input.audio.len());
        let mut host_bufs = ClipHostBuffers::default();
        let mut prepared_shapes: Vec<(u32, u32)> = Vec::new();
        for (clip, slot) in input.audio.iter().zip(slots) {
            let meta = prepare_clip_host(clip, slot, feature_rows, &mut host_bufs)?;
            clips.push(Clip {
                input: s.clone_htod(&host_bufs.input)?,
                masks: s.clone_htod(&host_bufs.masks)?,
                mask_offsets: meta.mask_offsets,
                mask_lens: meta.mask_lens,
                meta_indices: s.clone_htod(&host_bufs.meta_indices)?,
                frames: meta.frames,
                feature_start: slot.features.start,
                valid: meta.valid,
            });
            let shape_key = (meta.frames, meta.rows);
            if !prepared_shapes.contains(&shape_key) {
                prepared_shapes.push(shape_key);
                let sub0_rows = meta
                    .frames
                    .div_ceil(2)
                    .checked_mul(64)
                    .context("audio subsample0 rows overflow")?;
                let sub1_rows = meta
                    .rows
                    .checked_mul(32)
                    .context("audio subsample1 rows overflow")?;
                self.subsample[0].0.prepare(blas, sub0_rows)?;
                self.subsample[1].0.prepare(blas, sub1_rows)?;
                self.input.prepare(blas, meta.rows)?;
                self.projection.prepare(blas, meta.rows)?;
                blas.prepare_biased(
                    meta.rows,
                    self.config.output,
                    self.config.hidden,
                    stage_view(&self.output_bias, s, [self.config.output])?,
                    LinearBiasMode::BeforeOutputRound,
                )?;
                if let Some(block) = self.blocks.first() {
                    block.ff[0].up.prepare(blas, meta.rows)?;
                    block.ff[0].down.prepare(blas, meta.rows)?;
                    block.projections[0].prepare(blas, meta.rows)?;
                    block.conv_start.prepare(blas, meta.rows)?;
                }
            }
        }
        let frames = clips
            .iter()
            .map(|c| c.frames as usize)
            .max()
            .context("no audio clips")?;
        let layout = WorkspaceLayout::compute(&self.config, self.width, frames)?;
        let slab = unsafe { s.alloc::<bf16>(layout.total_elems)? };
        Ok(EncoderAudioRequest {
            clips,
            slab,
            layout,
        })
    }

    fn activate(
        &self,
        s: &Arc<CudaStream>,
        slab: &CudaSlice<bf16>,
        offsets: (usize, usize),
        dims: (u32, u32),
        mode: i32,
    ) -> Result<()> {
        let (rows, width) = dims;
        let out_elems = (rows as usize)
            .checked_mul(width as usize)
            .context("audio activation output extent overflow")?;
        let in_elems = if mode == 2 {
            out_elems
                .checked_mul(2)
                .context("audio GLU input extent overflow")?
        } else {
            out_elems
        };
        let in_end = offsets
            .0
            .checked_add(in_elems)
            .context("audio activation input offset overflow")?;
        let out_end = offsets
            .1
            .checked_add(out_elems)
            .context("audio activation output offset overflow")?;
        ensure!(
            in_end <= slab.len() && out_end <= slab.len(),
            "audio activation slice exceeds workspace slab"
        );
        unsafe {
            s.launch_builder(&self.ops.activation)
                .arg(&slab.slice(offsets.0..in_end))
                .arg(&slab.slice(offsets.1..out_end))
                .arg(&rows)
                .arg(&width)
                .arg(&mode)
                .launch(flat(out_elems))?;
        }
        Ok(())
    }

    fn clamp(
        &self,
        s: &Arc<CudaStream>,
        slab: &CudaSlice<bf16>,
        offsets: (usize, usize),
        rows: u32,
    ) -> Result<()> {
        let count = u64::from(rows) * u64::from(self.config.hidden);
        let elems = usize::try_from(count).context("audio clamp extent overflow")?;
        let in_end = offsets
            .0
            .checked_add(elems)
            .context("audio clamp input offset overflow")?;
        let out_end = offsets
            .1
            .checked_add(elems)
            .context("audio clamp output offset overflow")?;
        ensure!(
            in_end <= slab.len() && out_end <= slab.len(),
            "audio clamp slice exceeds workspace slab"
        );
        unsafe {
            s.launch_builder(&self.ops.clamp)
                .arg(&slab.slice(offsets.0..in_end))
                .arg(&slab.slice(offsets.1..out_end))
                .arg(&count)
                .arg(&self.clip[0])
                .arg(&self.clip[1])
                .launch(flat(elems))?;
        }
        Ok(())
    }

    fn norm(
        &self,
        s: &Arc<CudaStream>,
        domain: RowDomain,
        slab: &CudaSlice<bf16>,
        offsets: (usize, usize),
        weight: &CudaSlice<bf16>,
        width: u32,
    ) -> Result<()> {
        let rows = domain.row_capacity;
        self.common.norm.rms_with(
            s,
            domain,
            dense_at(slab, s, [rows, 1, width], offsets.0)?,
            stage_view(weight, s, [width])?,
            &mut TensorMut(dense_at(slab, s, [rows, 1, width], offsets.1)?),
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
        let elems = (rows as usize)
            .checked_mul(self.config.hidden as usize)
            .context("audio branch extent overflow")?;
        let h_end = work
            .layout
            .hidden
            .checked_add(elems)
            .context("audio branch hidden offset overflow")?;
        let d_end = work
            .layout
            .delta
            .checked_add(elems)
            .context("audio branch delta offset overflow")?;
        ensure!(
            h_end <= work.slab.len() && d_end <= work.slab.len(),
            "audio branch slice exceeds workspace slab"
        );
        unsafe {
            s.launch_builder(&self.ops.branch)
                .arg(&work.slab.slice(work.layout.hidden..h_end))
                .arg(&work.slab.slice(work.layout.delta..d_end))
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
        let l = work.layout;
        self.clamp(s, &work.slab, (l.hidden, l.delta), rows)?;
        self.norm(s, domain, &work.slab, (l.delta, l.norm), &ff.pre, h)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace_slab(
                s,
                &mut Some(trace),
                || format!("{prefix}.pre"),
                &work.slab,
                l.norm,
                (rows, h),
            )?;
        }
        self.linear(s, blas, work, &ff.up, (l.norm, l.expanded), rows)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace_slab(
                s,
                &mut Some(trace),
                || format!("{prefix}.up"),
                &work.slab,
                l.expanded,
                (rows, h * 4),
            )?;
        }
        self.activate(s, &work.slab, (l.expanded, l.expanded), (rows, h * 4), 1)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace_slab(
                s,
                &mut Some(trace),
                || format!("{prefix}.act"),
                &work.slab,
                l.expanded,
                (rows, h * 4),
            )?;
        }
        self.linear(s, blas, work, &ff.down, (l.expanded, l.delta), rows)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace_slab(
                s,
                &mut Some(trace),
                || format!("{prefix}.down"),
                &work.slab,
                l.delta,
                (rows, h),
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
        offsets: (usize, usize),
        rows: u32,
    ) -> Result<()> {
        let input_view = dense_at(&work.slab, s, [rows, weight.shape[1]], offsets.0)?;
        let scratch_view = if weight.bounds.is_some() {
            dense_at(&work.slab, s, [rows, weight.shape[1]], work.layout.clipped)?
        } else {
            input_view
        };
        weight.run(
            s,
            blas,
            &self.ops.clamp,
            input_view,
            TensorMut(scratch_view),
            &mut TensorMut(dense_at(&work.slab, s, [rows, weight.shape[0]], offsets.1)?),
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
        ensure!(
            Arc::ptr_eq(s, blas.stream()),
            "audio encode stream differs from BLAS stream"
        );
        let mut sync_guard = StreamSyncGuard {
            stream: s,
            armed: true,
        };
        let a = &self.config;
        let h = a.hidden;
        let l = work.layout;
        for (clip_index, clip) in work.clips.iter().enumerate() {
            let rows = clip.frames.div_ceil(4);
            let domain = RowDomain {
                meta: SeqRef {
                    ptr: clip.meta_indices.device_ptr(s).0,
                },
                row_base: 0,
                row_capacity: rows,
            };
            for i in 0..2 {
                let (time, frequency, channels, input) = if i == 0 {
                    (clip.frames, 128u32, 1, clip.input.slice(..))
                } else {
                    let t1 = clip.frames.div_ceil(2);
                    let sub0_elems = (t1 as usize)
                        .checked_mul(64)
                        .and_then(|n| n.checked_mul(a.subsample_channels[0] as usize))
                        .context("audio subsample0 extent overflow")?;
                    let sub0_end = l
                        .sub
                        .checked_add(sub0_elems)
                        .context("audio subsample0 offset overflow")?;
                    (
                        t1,
                        64,
                        a.subsample_channels[0],
                        work.slab.slice(l.sub..sub0_end),
                    )
                };
                let out_h = time.div_ceil(2);
                let out_rows = out_h
                    .checked_mul(frequency.div_ceil(2))
                    .context("audio subsample output rows overflow")?;
                let width = a.subsample_channels[i];
                let patch_elems = (out_rows as usize)
                    .checked_mul(channels as usize)
                    .and_then(|n| n.checked_mul(9))
                    .context("audio patch extent overflow")?;
                let mask_start = clip.mask_offsets[i];
                let mask_end = mask_start + clip.mask_lens[i];
                unsafe {
                    s.launch_builder(&self.ops.patch)
                        .arg(&input)
                        .arg(&clip.masks.slice(mask_start..mask_end))
                        .arg(&work.slab.slice(l.patch..l.patch + patch_elems))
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
                        .launch(flat(patch_elems))?;
                }
                let patch_view = dense_at(&work.slab, s, [out_rows, channels * 9], l.patch)?;
                self.subsample[i].0.run(
                    s,
                    blas,
                    &self.ops.clamp,
                    patch_view,
                    TensorMut(patch_view),
                    &mut TensorMut(dense_at(&work.slab, s, [out_rows, width], l.sub)?),
                )?;
                let sub_view = dense_at(&work.slab, s, [out_rows, 1, width], l.sub)?;
                self.common.norm.layer_norm(
                    s,
                    sub_view,
                    stage_view(&self.subsample[i].1, s, [width])?,
                    stage_view(&self.zeros, s, [width])?,
                    &mut TensorMut(sub_view),
                    a.rms_eps,
                )?;
                self.activate(s, &work.slab, (l.sub, l.sub), (out_rows, width), 0)?;
                Self::trace_slab(
                    s,
                    &mut trace,
                    || format!("audio.{clip_index}.subsample{i}"),
                    &work.slab,
                    l.sub,
                    (out_rows, width),
                )?;
            }
            self.linear(s, blas, &work, &self.input, (l.sub, l.hidden), rows)?;
            Self::trace_slab(
                s,
                &mut trace,
                || format!("audio.{clip_index}.input"),
                &work.slab,
                l.hidden,
                (rows, h),
            )?;
            let row_h_elems = (rows as usize)
                .checked_mul(h as usize)
                .context("audio hidden extent overflow")?;
            let m2_start = clip.mask_offsets[2];
            let m2_end = m2_start + clip.mask_lens[2];
            for (index, block) in self.blocks.iter().enumerate() {
                let prefix = if index == 0 && trace.is_some() {
                    Some(format!("audio.{clip_index}.ff1"))
                } else {
                    None
                };
                self.feed_forward(
                    s,
                    blas,
                    &work,
                    &block.ff[0],
                    domain,
                    trace.as_deref_mut().zip(prefix.as_deref()),
                )?;
                if index == 0 {
                    Self::trace_slab(
                        s,
                        &mut trace,
                        || format!("audio.{clip_index}.ff1"),
                        &work.slab,
                        l.hidden,
                        (rows, h),
                    )?;
                }
                self.clamp(s, &work.slab, (l.hidden, l.delta), rows)?;
                self.norm(
                    s,
                    domain,
                    &work.slab,
                    (l.delta, l.norm),
                    &block.pre_attention,
                    h,
                )?;
                for (projection, out_off) in block.projections[..3].iter().zip(l.qkv) {
                    self.linear(s, blas, &work, projection, (l.norm, out_off), rows)?;
                }
                let q_scale = (128_f64.powf(-0.5) / std::f64::consts::LN_2) as f32;
                let k_scale = (1_f64.exp().ln_1p() / std::f64::consts::LN_2) as f32;
                unsafe {
                    s.launch_builder(&self.ops.attention)
                        .arg(&work.slab.slice(l.qkv[0]..l.qkv[0] + row_h_elems))
                        .arg(&work.slab.slice(l.qkv[1]..l.qkv[1] + row_h_elems))
                        .arg(&work.slab.slice(l.qkv[2]..l.qkv[2] + row_h_elems))
                        .arg(&block.relative)
                        .arg(&block.scale)
                        .arg(&clip.masks.slice(m2_start..m2_end))
                        .arg(&work.slab.slice(l.core..l.core + row_h_elems))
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
                    (l.core, l.delta),
                    rows,
                )?;
                self.branch(s, &work, &block.post_attention, rows, 1.0)?;
                if index == 0 {
                    Self::trace_slab(
                        s,
                        &mut trace,
                        || format!("audio.{clip_index}.attention"),
                        &work.slab,
                        l.hidden,
                        (rows, h),
                    )?;
                }
                self.norm(
                    s,
                    domain,
                    &work.slab,
                    (l.hidden, l.norm),
                    &block.conv_pre,
                    h,
                )?;
                self.linear(
                    s,
                    blas,
                    &work,
                    &block.conv_start,
                    (l.norm, l.expanded),
                    rows,
                )?;
                self.activate(s, &work.slab, (l.expanded, l.norm), (rows, h), 2)?;
                unsafe {
                    s.launch_builder(&self.ops.depthwise)
                        .arg(&work.slab.slice(l.norm..l.norm + row_h_elems))
                        .arg(&block.depthwise)
                        .arg(&work.slab.slice(l.core..l.core + row_h_elems))
                        .arg(&rows)
                        .arg(&h)
                        .arg(&a.conv_kernel)
                        .launch(flat(row_h_elems))?;
                }
                self.clamp(s, &work.slab, (l.core, l.delta), rows)?;
                self.norm(
                    s,
                    domain,
                    &work.slab,
                    (l.delta, l.norm),
                    &block.conv_norm,
                    h,
                )?;
                self.activate(s, &work.slab, (l.norm, l.norm), (rows, h), 1)?;
                self.linear(s, blas, &work, &block.conv_end, (l.norm, l.delta), rows)?;
                unsafe {
                    s.launch_builder(&self.ops.residual)
                        .arg(&work.slab.slice(l.hidden..l.hidden + row_h_elems))
                        .arg(&work.slab.slice(l.delta..l.delta + row_h_elems))
                        .arg(&(u64::from(rows) * u64::from(h)))
                        .launch(flat(row_h_elems))?;
                }
                self.feed_forward(s, blas, &work, &block.ff[1], domain, None)?;
                if index == 0 {
                    Self::trace_slab(
                        s,
                        &mut trace,
                        || format!("audio.{clip_index}.ff2"),
                        &work.slab,
                        l.hidden,
                        (rows, h),
                    )?;
                }
                self.clamp(s, &work.slab, (l.hidden, l.delta), rows)?;
                self.norm(
                    s,
                    domain,
                    &work.slab,
                    (l.delta, l.hidden),
                    &block.final_norm,
                    h,
                )?;
                Self::trace_slab(
                    s,
                    &mut trace,
                    || format!("audio.{clip_index}.layer{index}"),
                    &work.slab,
                    l.hidden,
                    (rows, h),
                )?;
            }
            blas.linear_biased(
                stage_view(&self.output.weight, s, self.output.shape)?,
                stage_view(&self.output_bias, s, [a.output])?,
                dense_at(&work.slab, s, [rows, h], l.hidden)?,
                &mut TensorMut(dense_at(&work.slab, s, [rows, a.output], l.projected)?),
                LinearBiasMode::BeforeOutputRound,
            )?;
            Self::trace_slab(
                s,
                &mut trace,
                || format!("audio.{clip_index}.tower"),
                &work.slab,
                l.projected,
                (rows, a.output),
            )?;
            self.norm(
                s,
                domain,
                &work.slab,
                (l.projected, l.projected),
                &self.ones,
                a.output,
            )?;
            self.linear(
                s,
                blas,
                &work,
                &self.projection,
                (l.projected, l.features),
                rows,
            )?;
            Self::trace_slab(
                s,
                &mut trace,
                || format!("audio.{clip_index}.features"),
                &work.slab,
                l.features,
                (rows, self.width),
            )?;
            let start = clip
                .feature_start
                .checked_mul(self.width as usize)
                .context("audio feature offset overflow")?;
            let valid_elems = (clip.valid as usize)
                .checked_mul(self.width as usize)
                .context("audio valid feature extent overflow")?;
            let end = start
                .checked_add(valid_elems)
                .context("audio feature extent overflow")?;
            ensure!(
                end <= features.len(),
                "audio feature output exceeds allocation"
            );
            let feat_elems = (rows as usize)
                .checked_mul(self.width as usize)
                .context("audio gather input extent overflow")?;
            unsafe {
                s.launch_builder(&self.ops.gather)
                    .arg(&work.slab.slice(l.features..l.features + feat_elems))
                    .arg(&clip.meta_indices.slice(8..8 + clip.valid as usize))
                    .arg(&features.slice(start..end))
                    .arg(&clip.valid)
                    .arg(&rows)
                    .arg(&self.width)
                    .launch(flat(valid_elems))?;
            }
        }
        s.synchronize()?;
        sync_guard.armed = false;
        Ok(())
    }

    fn trace_slab(
        s: &Arc<CudaStream>,
        trace: &mut Option<&mut crate::trace::Trace>,
        name: impl FnOnce() -> String,
        slab: &CudaSlice<bf16>,
        offset: usize,
        dims: (u32, u32),
    ) -> Result<()> {
        if let Some(trace) = trace.as_mut() {
            let (rows, width) = dims;
            let count = (rows as usize)
                .checked_mul(width as usize)
                .context("audio trace extent overflow")?;
            let end = offset
                .checked_add(count)
                .context("audio trace offset overflow")?;
            ensure!(
                end <= slab.len(),
                "audio trace slice exceeds workspace slab"
            );
            let values = s.clone_dtoh(&slab.slice(offset..end))?;
            trace.add(
                name(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::setup::DeviceArchitecture;

    fn gemma4_audio_config() -> AudioEncoderConfig {
        AudioEncoderConfig {
            hidden: 1024,
            layers: 12,
            heads: 8,
            output: 1536,
            chunk: 12,
            context_left: 13,
            context_right: 0,
            conv_kernel: 5,
            subsample_channels: [128, 32],
            rms_eps: 1e-6,
            logit_cap: 50.0,
            invalid_logit: -1e9,
            gradient_clip: 1e10,
            residual_weight: 0.5,
            token: 0,
            start_token: 0,
            end_token: 0,
        }
    }

    #[test]
    fn sm75_encoder_arch_guard_rejects_fp16_stored_half_and_accepts_bf16_targets() -> Result<()> {
        assert!(ensure_supported_encoder_arch(&DeviceArchitecture::Cuda(75)).is_err());
        assert!(ensure_supported_encoder_arch(&DeviceArchitecture::Cuda(70)).is_err());
        for arch in [
            DeviceArchitecture::Cuda(80),
            DeviceArchitecture::Cuda(86),
            DeviceArchitecture::Cuda(89),
            DeviceArchitecture::Cuda(90),
            DeviceArchitecture::Cuda(120),
            DeviceArchitecture::Hip("gfx1100".to_owned()),
        ] {
            ensure_supported_encoder_arch(&arch)?;
        }
        Ok(())
    }

    #[test]
    fn validate_encoder_config_accepts_gemma4_and_rejects_every_mutant() -> Result<()> {
        let base = gemma4_audio_config();
        assert_eq!(validate_encoder_config(&base, 4096)?, (13, 1024));
        let mut custom_c1 = base.clone();
        custom_c1.subsample_channels = [128, 16];
        assert_eq!(validate_encoder_config(&custom_c1, 4096)?, (13, 512));

        let mutants: [fn(&mut AudioEncoderConfig); 16] = [
            |c| c.heads = 0,
            |c| c.heads = 16,
            |c| c.heads = 65_536,
            |c| c.chunk = 0,
            |c| c.context_left = 1,
            |c| {
                c.chunk = 20;
                c.context_left = 14;
            },
            |c| c.context_right = 1,
            |c| c.subsample_channels = [0, 32],
            |c| c.subsample_channels = [128, 0],
            |c| c.conv_kernel = 0,
            |c| c.output = 0,
            |c| c.rms_eps = 0.0,
            |c| c.logit_cap = -1.0,
            |c| c.invalid_logit = f32::NAN,
            |c| c.gradient_clip = f32::MAX,
            |c| c.residual_weight = f32::NAN,
        ];
        for mutate in mutants {
            let mut m = base.clone();
            mutate(&mut m);
            assert!(validate_encoder_config(&m, 4096).is_err());
        }
        assert!(validate_encoder_config(&base, 0).is_err());
        Ok(())
    }

    #[test]
    fn workspace_layout_proves_16b_alignment_phase_disjointness_and_vram_savings() -> Result<()> {
        let cfg = gemma4_audio_config();
        let disjoint = |a: (usize, usize), b: (usize, usize)| a.1 <= b.0 || b.1 <= a.0;
        for model_hidden in [1537u32, 2048, 4096, 5376] {
            for frames in [1usize, 2, 3, 4, 5, 100, 3000] {
                let lay = WorkspaceLayout::compute(&cfg, model_hidden, frames)?;
                for off in [
                    lay.patch,
                    lay.sub,
                    lay.hidden,
                    lay.norm,
                    lay.delta,
                    lay.expanded,
                    lay.qkv[0],
                    lay.qkv[1],
                    lay.qkv[2],
                    lay.core,
                    lay.clipped,
                    lay.projected,
                    lay.features,
                ] {
                    assert_eq!(off % 8, 0, "offset {off} not 16-byte aligned");
                }
                let t1 = frames.div_ceil(2);
                let rows = t1.div_ceil(2);
                let h = cfg.hidden as usize;
                let patch_rng = (
                    lay.patch,
                    lay.patch + (t1 * 64 * 9).max(rows * 32 * 128 * 9),
                );
                let sub0_rng = (lay.sub, lay.sub + t1 * 64 * 128);
                let sub1_rng = (lay.sub, lay.sub + rows * 32 * 32);
                let hidden_rng = (lay.hidden, lay.hidden + rows * h);
                let norm_rng = (lay.norm, lay.norm + rows * h);
                let delta_rng = (lay.delta, lay.delta + rows * h);
                let exp_rng = (lay.expanded, lay.expanded + rows * 4 * h);
                let q_rng = (lay.qkv[0], lay.qkv[0] + rows * h);
                let k_rng = (lay.qkv[1], lay.qkv[1] + rows * h);
                let v_rng = (lay.qkv[2], lay.qkv[2] + rows * h);
                let core_rng = (lay.core, lay.core + rows * h);
                let clip_rng = (lay.clipped, lay.clipped + rows * 4 * h);
                let proj_rng = (lay.projected, lay.projected + rows * cfg.output as usize);
                let feat_rng = (lay.features, lay.features + rows * model_hidden as usize);
                for rng in [
                    patch_rng, sub0_rng, sub1_rng, hidden_rng, norm_rng, delta_rng, exp_rng, q_rng,
                    k_rng, v_rng, core_rng, clip_rng, proj_rng, feat_rng,
                ] {
                    assert!(rng.1 <= lay.total_elems);
                }
                assert!(disjoint(patch_rng, sub0_rng));
                assert!(disjoint(patch_rng, sub1_rng));
                assert!(disjoint(sub1_rng, hidden_rng));
                assert!(disjoint(hidden_rng, norm_rng));
                assert!(disjoint(hidden_rng, delta_rng));
                assert!(disjoint(norm_rng, exp_rng));
                assert!(disjoint(exp_rng, clip_rng));
                assert!(disjoint(q_rng, k_rng));
                assert!(disjoint(k_rng, v_rng));
                assert!(disjoint(v_rng, core_rng));
                assert!(disjoint(hidden_rng, proj_rng));
                assert!(disjoint(proj_rng, feat_rng));
            }
        }
        let max_lay = WorkspaceLayout::compute(&cfg, 4096, 3000)?;
        assert_eq!(max_lay.total_bytes()?, 79_872_000);
        Ok(())
    }

    #[test]
    fn prepare_clip_host_packs_masks_indices_and_rejects_mutants() -> Result<()> {
        let mut mask = vec![false; 9];
        mask[0] = true;
        mask[8] = true;
        let features = vec![0.25f32; 9 * 128];
        let clip = AudioClip {
            features: &features,
            mask: &mask,
        };
        let slot = AudioSlot {
            tokens: 0..2,
            features: 1..3,
        };
        let mut bufs = ClipHostBuffers::default();
        let meta = prepare_clip_host(&clip, &slot, 4, &mut bufs)?;
        assert_eq!(meta.frames, 9);
        assert_eq!(meta.rows, 3);
        assert_eq!(meta.valid, 2);
        assert_eq!(meta.mask_lens, [9, 5, 3]);
        assert_eq!(&bufs.meta_indices[..8], &[0, 3, 3, 3, 0, 0, 0, 0]);
        assert_eq!(&bufs.meta_indices[8..], &[0, 2]);

        // Short feature slice rejected.
        let short = AudioClip {
            features: &features[..9 * 128 - 1],
            mask: &mask,
        };
        assert!(prepare_clip_host(&short, &slot, 4, &mut bufs).is_err());

        // Non-finite and BF16-overflowing features rejected.
        let mut nan_feat = features.clone();
        nan_feat[7] = f32::NAN;
        assert!(
            prepare_clip_host(
                &AudioClip {
                    features: &nan_feat,
                    mask: &mask
                },
                &slot,
                4,
                &mut bufs
            )
            .is_err()
        );
        let mut ovf_feat = features.clone();
        ovf_feat[7] = f32::MAX;
        assert!(
            prepare_clip_host(
                &AudioClip {
                    features: &ovf_feat,
                    mask: &mask
                },
                &slot,
                4,
                &mut bufs
            )
            .is_err()
        );

        // Zero valid rows (mask = [false, true] => step_by(4) is [false]) rejected.
        let zero_valid = AudioClip {
            features: &features[..2 * 128],
            mask: &[false, true],
        };
        let zero_slot = AudioSlot {
            tokens: 0..0,
            features: 0..0,
        };
        assert!(prepare_clip_host(&zero_valid, &zero_slot, 4, &mut bufs).is_err());

        // Slot length / out-of-range feature_rows rejected.
        assert!(prepare_clip_host(&clip, &slot, 2, &mut bufs).is_err());
        let bad_slot = AudioSlot {
            tokens: 0..1,
            features: 0..1,
        };
        assert!(prepare_clip_host(&clip, &bad_slot, 4, &mut bufs).is_err());

        // Mask > 3000 rejected.
        let long_mask = vec![true; 3001];
        assert!(
            prepare_clip_host(
                &AudioClip {
                    features: &[],
                    mask: &long_mask
                },
                &slot,
                4,
                &mut bufs
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn relative_positions_precomputed_matches_naive_formula_bit_for_bit() -> Result<()> {
        for (rows, width) in [(13u32, 1024u32), (1, 4), (5, 6)] {
            let fast = relative_positions(rows, width)?;
            let increment = -(10000_f64.ln() / f64::from(width / 2 - 1)) as f32;
            let naive: Vec<bf16> = (0..rows)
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
                .collect();
            assert_eq!(fast.len(), naive.len());
            for (a, b) in fast.iter().zip(&naive) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        assert!(relative_positions(0, 1024).is_err());
        assert!(relative_positions(13, 2).is_err());
        assert!(relative_positions(13, 5).is_err());
        Ok(())
    }
}
