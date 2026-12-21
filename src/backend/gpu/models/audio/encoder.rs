use super::{
    AudioOps, Block, FeedForward, MAX_AUDIO_MASK_FRAMES, active_frames,
    ensure_supported_encoder_arch, relative_positions, validate_encoder_config,
};
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::models::vision::{EncodedImages, VisionIo, stage_view};
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::{CommonOpsRef, flat};
use crate::backend::gpu::ops::linear::{ClippedLinear, LinearBiasMode};
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::{CudaSlice, CudaStream, Device, PushKernelArg, cubin};
use crate::media::vision_input::{AudioClip, AudioSlot, MultimodalInput, PositionPlan};
use crate::model_spec::{AudioConfig, AudioEncoderConfig, ModelSpec};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub(in crate::backend::gpu) struct EncoderAudioRuntime {
    pub(super) config: crate::model_spec::AudioEncoderConfig,
    pub(super) width: u32,
    pub(super) subsample: [(ClippedLinear, CudaSlice<bf16>); 2],
    pub(super) input: ClippedLinear,
    pub(super) blocks: Vec<Block>,
    pub(super) output: ClippedLinear,
    pub(super) output_bias: CudaSlice<bf16>,
    pub(super) projection: ClippedLinear,
    pub(super) ones: CudaSlice<bf16>,
    pub(super) zeros: CudaSlice<bf16>,
    pub(super) clip: [CudaSlice<bf16>; 2],
    pub(super) common: CommonOpsRef,
    pub(super) ops: AudioOps,
    io: Arc<VisionIo>,
}

pub(super) struct Clip {
    pub(super) input: CudaSlice<bf16>,
    pub(super) masks: CudaSlice<u8>,
    pub(super) mask_offsets: [usize; 3],
    pub(super) mask_lens: [usize; 3],
    pub(super) meta_indices: CudaSlice<i32>,
    pub(super) frames: u32,
    pub(super) feature_start: usize,
    pub(super) valid: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WorkspaceLayout {
    pub(super) patch: usize,
    pub(super) sub: usize,
    pub(super) hidden: usize,
    pub(super) norm: usize,
    pub(super) delta: usize,
    pub(super) expanded: usize,
    pub(super) qkv: [usize; 3],
    pub(super) core: usize,
    pub(super) clipped: usize,
    pub(super) projected: usize,
    pub(super) features: usize,
    pub(super) total_elems: usize,
}

impl WorkspaceLayout {
    pub(super) fn compute(
        a: &AudioEncoderConfig,
        model_hidden: u32,
        max_frames: usize,
    ) -> Result<Self> {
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

    pub(super) fn total_bytes(self) -> Result<usize> {
        self.total_elems
            .checked_mul(size_of::<bf16>())
            .context("audio workspace byte overflow")
    }
}

#[derive(Default)]
pub(super) struct ClipHostBuffers {
    pub(super) input: Vec<bf16>,
    pub(super) masks: Vec<u8>,
    pub(super) meta_indices: Vec<i32>,
}

pub(super) struct ClipHostMeta {
    pub(super) frames: u32,
    pub(super) rows: u32,
    pub(super) valid: u32,
    pub(super) mask_offsets: [usize; 3],
    pub(super) mask_lens: [usize; 3],
}

pub(super) fn prepare_clip_host(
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

pub(super) struct StreamSyncGuard<'a> {
    pub(super) stream: &'a Arc<CudaStream>,
    pub(super) armed: bool,
}

impl Drop for StreamSyncGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

pub(in crate::backend::gpu) struct EncoderAudioRequest {
    pub(super) clips: Vec<Clip>,
    pub(super) slab: CudaSlice<bf16>,
    pub(super) layout: WorkspaceLayout,
}

impl EncoderAudioRuntime {
    pub(in crate::backend::gpu) fn from_catalog(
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
        let attention = cubin::module(&device.ctx, "attention")?;
        let io = cubin::module(&device.ctx, "q38_vision_io")?;
        let ops = AudioOps {
            patch: cubin::bind(&module, "vision_ops", "masked_strided_patch_bf16")?,
            activation: cubin::bind(&module, "vision_ops", "activation_bf16")?,
            depthwise: cubin::bind(&module, "vision_ops", "causal_depthwise_conv_bf16")?,
            attention: cubin::bind(&attention, "attention", "relative_window_attention_d128")?,
            branch: cubin::bind(
                common.q38_common_module(),
                "q38_common",
                "rms_scaled_branch_add",
            )?,
            residual: cubin::bind(&io, "q38_vision_io", "q38_vision_residual")?,
            clamp: cubin::bind(&module, "vision_ops", "vision_clamp_bf16")?,
            gather: cubin::bind(&module, "vision_ops", "vision_row_gather")?,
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

    pub(in crate::backend::gpu) fn request_bytes(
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

    pub(in crate::backend::gpu) fn empty_features(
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

    pub(in crate::backend::gpu) fn prepare(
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
}
