//! Resident F32 bidirectional encoder and subpixel frame-classification head.
use super::super::super::Device;
use super::super::super::engine::contracts::Tensor;
use super::super::super::engine::contracts::TensorMut;
use super::super::super::engine::contracts::no_overlap;
use super::super::super::engine::contracts::view;
use super::super::super::engine::cubin;
use super::super::super::ops::attention::flash::F32Attention;
use super::super::super::ops::attention::flash::F32Mask;
use super::super::super::ops::blas;
use super::super::super::ops::common as ops;
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::PushKernelArg;
use crate::format::checkpoint::MappedCheckpoint;
use crate::media::audio::LogMel;
use crate::media::audio::LogMelBatch;
use crate::models::diarization::ChunkConfig;
use crate::models::diarization::DiarizationSpec;
use anyhow::{Context, Result, ensure};
use cudarc::cublas::{CudaBlas, sys as bs};
use std::{borrow::Cow, collections::HashMap, path::Path, sync::Arc};

struct Linear {
    weight: CudaSlice<f32>,
    bias: Option<CudaSlice<f32>>,
    shape: [u32; 2],
}

struct Norm {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

struct Layer {
    norm1: Norm,
    norm2: Norm,
    qkv: [Linear; 3],
    output: Linear,
    up: Linear,
    down: Linear,
}

enum EncoderEpilogue {
    Gelu,
    Residual(Tensor<f32, 2>),
}

struct Kernels {
    norm: CudaFunction,
    bias_gelu: CudaFunction,
    relu: CudaFunction,
    bias: CudaFunction,
    bias_residual: CudaFunction,
    rotary: CudaFunction,
    pad: CudaFunction,
    im2col: CudaFunction,
    pool: CudaFunction,
    gather: CudaFunction,
}

struct Workspace {
    features: CudaSlice<f32>,
    embeds: CudaSlice<f32>,
    input_embeds: CudaSlice<f32>,
    source: CudaSlice<f32>,
    hidden: CudaSlice<f32>,
    normalized: CudaSlice<f32>,
    qkv: [CudaSlice<f32>; 3],
    attention: CudaSlice<f32>,
    delta: CudaSlice<f32>,
    up: CudaSlice<f32>,
    projection: CudaSlice<f32>,
    padded: CudaSlice<f32>,
    columns: CudaSlice<f32>,
    subpixel: CudaSlice<f32>,
    classifier: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    probs: CudaSlice<f32>,
}

struct SpeakerState {
    cache: CudaSlice<f32>,
    fifo: CudaSlice<f32>,
    probs: Vec<f32>,
    cache_len: usize,
    fifo_len: usize,
    fifo_capacity: usize,
    update_period: usize,
    compressed: bool,
    initialized: bool,
}

pub struct CacheUpdate {
    pub source_embeds: Vec<f32>,
    pub source_probs: Vec<f32>,
    pub selected_indices: Vec<i32>,
    pub selected_embeds: Vec<f32>,
    pub selected_probs: Vec<f32>,
}

pub struct SpeakerSnapshot {
    pub cache: Vec<f32>,
    pub fifo: Vec<f32>,
    pub probs: Vec<f32>,
    pub cache_len: usize,
    pub fifo_len: usize,
    pub fifo_capacity: usize,
    pub update_period: usize,
    pub compressed: bool,
    pub initialized: bool,
}

pub struct Diarization {
    spec: DiarizationSpec,
    device: Device,
    stream: Arc<CudaStream>,
    initial_free: usize,
    initial_used: usize,
    device_budget: usize,
    blas: CudaBlas,
    kernels: Kernels,
    embedding: Linear,
    input_norm: Norm,
    layers: Vec<Layer>,
    final_norm: Norm,
    projection: Linear,
    convolution: Linear,
    dense: Linear,
    output: Linear,
    silence: CudaSlice<f32>,
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
    max_rows: u32,
    attention: F32Attention,
    workspace: Workspace,
    frontend: LogMel,
    states: [SpeakerState; 2],
    calls: [u64; 2],
}

fn upload(
    cp: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    name: &str,
    shape: &[usize],
) -> Result<CudaSlice<f32>> {
    let values = cp.f32_tensor(name, shape)?;
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "non-finite published tensor {name}"
    );
    Ok(stream.clone_htod(&values)?)
}

fn linear(
    cp: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    prefix: &str,
    shape: [u32; 2],
    biased: bool,
) -> Result<Linear> {
    Ok(Linear {
        weight: upload(
            cp,
            stream,
            &format!("{prefix}.weight"),
            &[shape[0] as usize, shape[1] as usize],
        )?,
        bias: biased
            .then(|| upload(cp, stream, &format!("{prefix}.bias"), &[shape[0] as usize]))
            .transpose()?,
        shape,
    })
}

fn norm(cp: &MappedCheckpoint, stream: &Arc<CudaStream>, prefix: &str, width: u32) -> Result<Norm> {
    Ok(Norm {
        weight: upload(cp, stream, &format!("{prefix}.weight"), &[width as usize])?,
        bias: upload(cp, stream, &format!("{prefix}.bias"), &[width as usize])?,
    })
}

fn matrix(
    x: &CudaSlice<f32>,
    stream: &Arc<CudaStream>,
    rows: u32,
    width: u32,
) -> Result<Tensor<f32, 2>> {
    view(x, stream, 0, [rows, width], [u64::from(width), 1])
}

fn copy_rows(
    stream: &Arc<CudaStream>,
    source: &CudaSlice<f32>,
    rows: std::ops::Range<usize>,
    width: usize,
    target: &mut CudaSlice<f32>,
) -> Result<()> {
    ensure!(
        width > 0
            && rows.start <= rows.end
            && rows.end <= source.len() / width
            && rows.len() <= target.len() / width,
        "diarization contiguous row extent"
    );
    if !rows.is_empty() {
        stream.memcpy_dtod(
            &source.slice(rows.start * width..rows.end * width),
            &mut target.slice_mut(..rows.len() * width),
        )?;
    }
    Ok(())
}

fn gather_rows(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    table: &CudaSlice<f32>,
    indices: &[i32],
    in_rows: u32,
    width: u32,
    destination: &mut CudaSlice<f32>,
) -> Result<()> {
    let rows = u32::try_from(indices.len())?;
    if indices.is_empty() {
        return Ok(());
    }
    ensure!(
        (rows as usize) * (width as usize) <= destination.len()
            && (in_rows as usize) * (width as usize) <= table.len(),
        "diarization gather extent"
    );
    let index = stream.clone_htod(indices)?;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(table)
            .arg(&index)
            .arg(&*destination)
            .arg(&rows)
            .arg(&in_rows)
            .arg(&width)
            .launch(ops::flat(indices.len() * width as usize))?;
    }
    Ok(())
}

fn topk_indices(values: &[f32], count: usize) -> Vec<usize> {
    let mut order: Vec<(f32, usize)> = values
        .iter()
        .copied()
        .enumerate()
        .map(|(index, value)| (value, index))
        .collect();
    order.select_nth_unstable_by(count - 1, |left, right| right.0.total_cmp(&left.0));
    order.truncate(count);
    order.into_iter().map(|(_, index)| index).collect()
}

fn boost_scores(scores: &mut [f32], frames: usize, speakers: usize, count: usize, boost: f32) {
    for speaker in 0..speakers {
        let column: Vec<f32> = (0..frames)
            .map(|row| scores[row * speakers + speaker])
            .collect();
        for row in topk_indices(&column, count) {
            scores[row * speakers + speaker] += boost;
        }
    }
}

fn select_indices(spec: &DiarizationSpec, probs: &[f32], frames: usize) -> Result<Vec<i32>> {
    let speakers = spec.speakers as usize;
    let capacity = spec.cache.frames as usize;
    let scored = frames + spec.cache.silence as usize;
    ensure!(
        probs.len() == frames * speakers && frames > capacity,
        "diarization compression extent"
    );
    let threshold = spec.cache.threshold;
    let half_log = 0.5f32.ln();
    let mut scores = vec![f32::NEG_INFINITY; frames * speakers];
    let mut positive_counts = vec![0usize; speakers];
    for row in 0..frames {
        let mut complements = vec![0.0f32; speakers];
        for speaker in 0..speakers {
            complements[speaker] = (1.0 - probs[row * speakers + speaker]).max(threshold).ln();
        }
        let complement_sum: f32 = complements.iter().sum();
        for speaker in 0..speakers {
            let probability = probs[row * speakers + speaker];
            let score =
                probability.max(threshold).ln() - complements[speaker] + complement_sum - half_log;
            let speech = probability > 0.5;
            let value = if speech { score } else { f32::NEG_INFINITY };
            scores[row * speakers + speaker] = value;
            positive_counts[speaker] += usize::from(value > 0.0);
        }
    }
    for row in 0..frames {
        for speaker in 0..speakers {
            let probability = probs[row * speakers + speaker];
            if positive_counts[speaker] >= spec.cache.positive as usize
                && probability > 0.5
                && scores[row * speakers + speaker] <= 0.0
            {
                scores[row * speakers + speaker] = f32::NEG_INFINITY;
            }
        }
    }
    for row in capacity..frames {
        for speaker in 0..speakers {
            scores[row * speakers + speaker] += spec.cache.latest_boost;
        }
    }
    boost_scores(
        &mut scores,
        frames,
        speakers,
        spec.cache.strong as usize,
        -2.0 * half_log,
    );
    boost_scores(
        &mut scores,
        frames,
        speakers,
        spec.cache.weak as usize,
        -half_log,
    );
    let sentinel = scored * speakers;
    let mut flat = vec![f32::NEG_INFINITY; sentinel];
    for row in 0..frames {
        for speaker in 0..speakers {
            flat[speaker * scored + row] = scores[row * speakers + speaker];
        }
    }
    for speaker in 0..speakers {
        flat[speaker * scored + frames] = f32::INFINITY;
    }
    let mut selected = topk_indices(&flat, capacity);
    for index in &mut selected {
        if flat[*index] == f32::NEG_INFINITY {
            *index = sentinel;
        }
    }
    selected.sort_unstable();
    Ok(selected
        .iter()
        .map(|&index| {
            if index == sentinel {
                frames as i32
            } else {
                (index % scored).min(frames) as i32
            }
        })
        .collect())
}

fn fifo_source_span(cache_len: usize, fifo_len: usize, chunk: usize) -> usize {
    cache_len + fifo_len + chunk
}

fn input_embedding_rows(max_rows: u32, max_positions: u32) -> u32 {
    max_rows.max(max_positions)
}

fn payload_key(embeds: &[f32], probs: &[f32]) -> Vec<u8> {
    let mut key = Vec::with_capacity((embeds.len() + probs.len()) * 4);
    for value in embeds.iter().chain(probs) {
        key.extend_from_slice(&value.to_le_bytes());
    }
    key
}

fn stack_features(features: &[f32], mel_bins: usize, factor: usize) -> Result<Cow<'_, [f32]>> {
    ensure!(
        mel_bins > 0 && factor > 0 && features.len().is_multiple_of(mel_bins),
        "diarization feature extent"
    );
    let width = mel_bins
        .checked_mul(factor)
        .context("diarization stack width overflow")?;
    let length = features
        .len()
        .checked_next_multiple_of(width)
        .context("diarization stacked feature count overflow")?;
    if length == features.len() {
        return Ok(Cow::Borrowed(features));
    }
    let mut padded = Vec::new();
    padded
        .try_reserve_exact(length)
        .context("allocating padded diarization features")?;
    padded.extend_from_slice(features);
    padded.resize(length, 0.0);
    Ok(Cow::Owned(padded))
}

fn require_prefix_mask(mask: &[bool]) -> Result<()> {
    if let Some(hole) = mask.iter().position(|flag| !flag) {
        ensure!(
            mask[hole..].iter().all(|flag| !flag),
            "diarization mask is not a padding prefix: first hole at frame {hole}"
        );
    }
    Ok(())
}

fn step_mask(
    mask: &[bool],
    mel_offset: usize,
    rows: usize,
    cached: usize,
    factor: usize,
) -> Vec<bool> {
    let mut output = vec![true; cached];
    for row in 0..rows {
        let mel = mel_offset + row * factor;
        output.push(mel < mask.len() && mask[mel]);
    }
    output
}

impl Diarization {
    pub(crate) fn spec(&self) -> &DiarizationSpec {
        &self.spec
    }

    pub fn load(directory: &Path, device: &Device) -> Result<Self> {
        let spec = DiarizationSpec::read(directory)?;
        let frontend = LogMel::new(spec.mel)?;
        let cp = MappedCheckpoint::open(directory)?;
        let (initial_free, total) = device.ctx.mem_get_info()?;
        let initial_used = device.memory_used()?;
        let device_budget =
            device.workspace_budget(initial_free, initial_used, total, total / 16)?;
        let stream = device.stream.clone();
        let blas = CudaBlas::new(stream.clone())?;
        unsafe {
            bs::cublasSetMathMode(
                *blas.handle(),
                bs::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
            )
            .result()?;
        }
        let h = spec.hidden;
        let i = spec.intermediate;
        let c = spec.head_hidden;
        let factor = spec.factor;
        let max_rows = spec.max_encoder_rows()?;
        let common = cubin::module(&device.ctx, "q38_common")?;
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let kernels = Kernels {
            norm: common.load_function("q38_layer_norm_f32")?,
            bias_gelu: vision.load_function("vision_bias_gelu_f32")?,
            relu: vision.load_function("activation_f32")?,
            bias: vision.load_function("vision_bias_f32")?,
            bias_residual: vision.load_function("bias_residual_f32")?,
            rotary: cubin::module(&device.ctx, "rope")?.load_function("partial_rotary_f32")?,
            pad: common.load_function("pad_rows_n_f32")?,
            im2col: common.load_function("conv_im2col_f32")?,
            pool: vision.load_function("sigmoid_avg_pool_f32")?,
            gather: vision.load_function("vision_row_gather_f32")?,
        };
        let embedding = linear(
            &cp,
            &stream,
            "model.audio_tower.embedder.projection",
            [h, factor * spec.mel.mel_bins],
            false,
        )?;
        let input_norm = norm(&cp, &stream, "model.audio_tower.input_layer_norm", h)?;
        let mut layers = Vec::with_capacity(spec.layers as usize);
        for index in 0..spec.layers {
            let prefix = format!("model.audio_tower.layers.{index}");
            layers.push(Layer {
                norm1: norm(&cp, &stream, &format!("{prefix}.layer_norm1"), h)?,
                norm2: norm(&cp, &stream, &format!("{prefix}.layer_norm2"), h)?,
                qkv: [
                    linear(
                        &cp,
                        &stream,
                        &format!("{prefix}.self_attn.q_proj"),
                        [h, h],
                        false,
                    )?,
                    linear(
                        &cp,
                        &stream,
                        &format!("{prefix}.self_attn.k_proj"),
                        [h, h],
                        false,
                    )?,
                    linear(
                        &cp,
                        &stream,
                        &format!("{prefix}.self_attn.v_proj"),
                        [h, h],
                        false,
                    )?,
                ],
                output: linear(
                    &cp,
                    &stream,
                    &format!("{prefix}.self_attn.o_proj"),
                    [h, h],
                    true,
                )?,
                up: linear(&cp, &stream, &format!("{prefix}.mlp.fc1"), [i, h], true)?,
                down: linear(&cp, &stream, &format!("{prefix}.mlp.fc2"), [h, i], true)?,
            });
        }
        let final_norm = norm(&cp, &stream, "model.audio_tower.layer_norm", h)?;
        let projection = linear(&cp, &stream, "model.proj", [c, h], true)?;
        let convolution = Linear {
            weight: upload(
                &cp,
                &stream,
                "model.upsampler.conv.weight",
                &[(factor * c) as usize, c as usize, 3],
            )?,
            bias: Some(upload(
                &cp,
                &stream,
                "model.upsampler.conv.bias",
                &[(factor * c) as usize],
            )?),
            shape: [factor * c, 3 * c],
        };
        let dense = linear(&cp, &stream, "classifier.dense", [c, c], true)?;
        let output = linear(
            &cp,
            &stream,
            "classifier.out_proj",
            [spec.speakers, c],
            true,
        )?;
        let silence = upload(&cp, &stream, "silence_embeds", &[h as usize])?;
        let dim = h / spec.heads;
        let mut cos = Vec::with_capacity((max_rows * dim) as usize);
        let mut sin = Vec::with_capacity((max_rows * dim) as usize);
        for position in 0..max_rows {
            for d in 0..dim {
                let inverse = 1.0f32
                    / spec
                        .rope_theta
                        .powf((2 * (d % (dim / 2))) as f32 / dim as f32);
                let angle = position as f32 * inverse;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let cos = stream.clone_htod(&cos)?;
        let sin = stream.clone_htod(&sin)?;
        let alloc = |width: u32| stream.alloc_zeros::<f32>((max_rows as usize) * (width as usize));
        let input_rows = input_embedding_rows(max_rows, spec.max_positions);
        let workspace = Workspace {
            features: stream.alloc_zeros(
                (input_rows as usize) * (factor as usize) * (spec.mel.mel_bins as usize),
            )?,
            embeds: alloc(h)?,
            input_embeds: stream.alloc_zeros((input_rows as usize) * (h as usize))?,
            source: stream.alloc_zeros(((max_rows + 1) as usize) * (h as usize))?,
            hidden: alloc(h)?,
            normalized: alloc(h)?,
            qkv: [alloc(h)?, alloc(h)?, alloc(h)?],
            attention: alloc(h)?,
            delta: alloc(h)?,
            up: alloc(i)?,
            projection: alloc(c)?,
            padded: stream.alloc_zeros(((max_rows + 2) * c) as usize)?,
            columns: alloc(3 * c)?,
            subpixel: alloc(factor * c)?,
            classifier: alloc(factor * c)?,
            logits: alloc(factor * spec.speakers)?,
            probs: alloc(spec.speakers)?,
        };
        let geometry = [spec.heads, max_rows, max_rows, dim, dim];
        let available = device.workspace_budget(initial_free, initial_used, initial_free, 0)?;
        let bytes = F32Attention::required_bytes(geometry)?.min(available);
        let attention = F32Attention::new(stream.clone(), geometry, bytes)?;
        let state = || -> Result<SpeakerState> {
            Ok(SpeakerState {
                cache: stream.alloc_zeros((spec.cache.frames as usize) * (h as usize))?,
                fifo: stream.alloc_zeros((spec.cache.fifo as usize) * (h as usize))?,
                probs: vec![0.0; (spec.cache.frames as usize) * (spec.speakers as usize)],
                cache_len: 0,
                fifo_len: 0,
                fifo_capacity: spec.cache.fifo as usize,
                update_period: spec.cache.update as usize,
                compressed: false,
                initialized: true,
            })
        };
        let states = [state()?, state()?];
        Ok(Self {
            spec,
            device: device.clone(),
            stream,
            initial_free,
            initial_used,
            device_budget,
            blas,
            kernels,
            embedding,
            input_norm,
            layers,
            final_norm,
            projection,
            convolution,
            dense,
            output,
            silence,
            cos,
            sin,
            max_rows,
            attention,
            workspace,
            frontend,
            states,
            calls: [0; 2],
        })
    }

    fn project(
        &self,
        input: Tensor<f32, 2>,
        weight: &Linear,
        destination: Tensor<f32, 2>,
    ) -> Result<()> {
        let w = matrix(
            &weight.weight,
            &self.stream,
            weight.shape[0],
            weight.shape[1],
        )?;
        blas::linear_f32_on(&self.blas, w, input, &mut TensorMut(destination))
    }

    fn apply_linear(
        &self,
        input: Tensor<f32, 2>,
        weight: &Linear,
        destination: Tensor<f32, 2>,
    ) -> Result<()> {
        self.project(input, weight, destination)?;
        if let Some(bias) = &weight.bias {
            unsafe {
                self.stream
                    .launch_builder(&self.kernels.bias)
                    .arg(&destination.ptr)
                    .arg(bias)
                    .arg(&destination.ptr)
                    .arg(&destination.shape[0])
                    .arg(&destination.shape[1])
                    .launch(ops::flat(
                        (destination.shape[0] as usize) * (destination.shape[1] as usize),
                    ))?;
            }
        }
        Ok(())
    }

    fn normalize(
        &self,
        input: Tensor<f32, 2>,
        weight: &Norm,
        output: Tensor<f32, 2>,
    ) -> Result<()> {
        ensure!(
            input.shape == output.shape,
            "diarization normalization extent"
        );
        let [rows, width] = input.shape;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.norm)
                .arg(&input.ptr)
                .arg(&weight.weight)
                .arg(&weight.bias)
                .arg(&output.ptr)
                .arg(&rows)
                .arg(&1u32)
                .arg(&width)
                .arg(&u64::from(width))
                .arg(&u64::from(width))
                .arg(&1u64)
                .arg(&u64::from(width))
                .arg(&u64::from(width))
                .arg(&1u64)
                .arg(&1e-5f32)
                .launch(ops::grid(rows as usize, 256))?;
        }
        Ok(())
    }

    fn encoder_projection(
        &self,
        input: Tensor<f32, 2>,
        weight: &Linear,
        destination: Tensor<f32, 2>,
        epilogue: EncoderEpilogue,
    ) -> Result<()> {
        let [rows, width] = destination.shape;
        let count = u64::from(rows) * u64::from(width);
        let bias = weight
            .bias
            .as_ref()
            .context("missing encoder projection bias")?;
        ensure!(
            destination.stride == [u64::from(width), 1] && bias.len() == width as usize,
            "diarization projection epilogue layout"
        );
        if matches!(epilogue, EncoderEpilogue::Gelu) {
            u32::try_from(count).context("diarization bias GELU extent overflow")?;
        }
        if let EncoderEpilogue::Residual(residual) = epilogue {
            ensure!(
                residual.shape == destination.shape && residual.stride == destination.stride,
                "diarization residual layout"
            );
            no_overlap(&residual, &destination, "residual", "projection")?;
        }
        self.project(input, weight, destination)?;
        unsafe {
            match epilogue {
                EncoderEpilogue::Gelu => {
                    self.stream
                        .launch_builder(&self.kernels.bias_gelu)
                        .arg(&destination.ptr)
                        .arg(bias)
                        .arg(&destination.ptr)
                        .arg(&rows)
                        .arg(&width)
                        .launch(ops::flat(count as usize))?;
                }
                EncoderEpilogue::Residual(residual) => {
                    self.stream
                        .launch_builder(&self.kernels.bias_residual)
                        .arg(&destination.ptr)
                        .arg(bias)
                        .arg(&residual.ptr)
                        .arg(&count)
                        .arg(&width)
                        .arg(&1u64)
                        .launch(ops::flat(count as usize))?;
                }
            }
        }
        Ok(())
    }

    fn relu(&self, values: Tensor<f32, 2>) -> Result<()> {
        let [rows, width] = values.shape;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.relu)
                .arg(&values.ptr)
                .arg(&values.ptr)
                .arg(&rows)
                .arg(&width)
                .arg(&0i32)
                .launch(ops::flat(rows as usize * width as usize))?;
        }
        Ok(())
    }

    fn rotary(&self, values: Tensor<f32, 2>) -> Result<()> {
        let rows = values.shape[0];
        let dim = self.spec.hidden / self.spec.heads;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.rotary)
                .arg(&values.ptr)
                .arg(&self.cos)
                .arg(&self.sin)
                .arg(&(rows as i32))
                .arg(&(self.spec.heads as i32))
                .arg(&(dim as i32))
                .arg(&(dim as i32))
                .launch(ops::flat((rows as usize) * (self.spec.hidden as usize) / 2))?;
        }
        Ok(())
    }

    fn pool_probs(&self, rows: u32, mask: &[bool]) -> Result<Vec<f32>> {
        let width = self.spec.speakers;
        ensure!(
            mask.len() == rows as usize,
            "diarization probability mask extent"
        );
        unsafe {
            self.stream
                .launch_builder(&self.kernels.pool)
                .arg(&self.workspace.logits)
                .arg(&self.workspace.probs)
                .arg(&rows)
                .arg(&width)
                .launch(ops::flat((rows as usize) * (width as usize)))?;
        }
        let count = (rows as usize) * (width as usize);
        let mut probs = self
            .stream
            .clone_dtoh(&self.workspace.probs.slice(..count))?;
        for (row, valid) in mask.iter().enumerate().take(rows as usize) {
            if !valid {
                let begin = row * width as usize;
                probs[begin..begin + width as usize].fill(0.0);
            }
        }
        Ok(probs)
    }

    fn grow_input_capacity(&mut self, rows: usize) -> Result<()> {
        let hidden = self.spec.hidden as usize;
        let width = self.spec.factor as usize * self.spec.mel.mel_bins as usize;
        let current =
            (self.workspace.input_embeds.len() / hidden).min(self.workspace.features.len() / width);
        if rows <= current {
            return Ok(());
        }
        let feature_count = rows
            .checked_mul(width)
            .context("diarization input feature count overflow")?;
        let embed_count = rows
            .checked_mul(hidden)
            .context("diarization input embedding count overflow")?;
        let bytes = feature_count
            .checked_add(embed_count)
            .and_then(|count| count.checked_mul(std::mem::size_of::<f32>()))
            .context("diarization input buffer bytes overflow")?;
        let available = self
            .device
            .workspace_budget(self.initial_free, self.initial_used, self.device_budget, 0)
            .context("diarization input buffer budget")?;
        ensure!(
            bytes <= available,
            "diarization input buffers need {bytes} bytes; device budget {available} bytes"
        );
        self.workspace.features = self.stream.alloc_zeros(feature_count)?;
        self.workspace.input_embeds = self.stream.alloc_zeros(embed_count)?;
        Ok(())
    }

    fn embed_features(&mut self, features: &[f32], rows: u32, offset: usize) -> Result<()> {
        let mel_bins = self.spec.mel.mel_bins as usize;
        let width = (self.spec.factor as usize) * mel_bins;
        let count = (rows as usize) * width;
        let hidden = self.spec.hidden as usize;
        ensure!(features.len() == count, "diarization feature extent");
        ensure!(
            offset + (rows as usize) * hidden <= self.workspace.embeds.len(),
            "diarization embedding extent"
        );
        self.stream
            .memcpy_htod(features, &mut self.workspace.features.slice_mut(..count))?;
        let input = view(
            &self.workspace.features,
            &self.stream,
            0,
            [rows, width as u32],
            [width as u64, 1],
        )?;
        let destination = view(
            &self.workspace.embeds,
            &self.stream,
            offset,
            [rows, self.spec.hidden],
            [u64::from(self.spec.hidden), 1],
        )?;
        self.apply_linear(input, &self.embedding, destination)?;
        self.calls[0] += 1;
        Ok(())
    }

    fn embed_all_features(&mut self, features: &[f32], rows: u32) -> Result<()> {
        let mel_bins = self.spec.mel.mel_bins as usize;
        let width = (self.spec.factor as usize) * mel_bins;
        let hidden = self.spec.hidden as usize;
        let total_rows = rows as usize;
        let count = total_rows * width;
        ensure!(features.len() == count, "diarization feature extent");
        ensure!(
            total_rows * hidden <= self.workspace.input_embeds.len(),
            "diarization input embedding extent"
        );
        if rows == 0 {
            self.calls[0] += 1;
            return Ok(());
        }
        self.stream
            .memcpy_htod(features, &mut self.workspace.features.slice_mut(..count))?;
        let tile_rows = (self.spec.offline.frames + self.spec.offline.right) as usize;
        for tile_start in (0..total_rows).step_by(tile_rows) {
            let tile = tile_rows.min(total_rows - tile_start);
            let tile_u32 = u32::try_from(tile)?;
            let input = view(
                &self.workspace.features,
                &self.stream,
                tile_start * width,
                [tile_u32, width as u32],
                [width as u64, 1],
            )?;
            let destination = view(
                &self.workspace.input_embeds,
                &self.stream,
                tile_start * hidden,
                [tile_u32, self.spec.hidden],
                [u64::from(self.spec.hidden), 1],
            )?;
            self.apply_linear(input, &self.embedding, destination)?;
        }
        self.calls[0] += 1;
        Ok(())
    }

    fn run_embeddings(
        &mut self,
        rows: u32,
        valid: u32,
        mask: &[bool],
        emitted_frames: std::ops::Range<usize>,
        update: Option<(usize, u32)>,
    ) -> Result<(Vec<f32>, Option<CacheUpdate>)> {
        self.calls[1] += 1;
        self.encode(rows, valid)?;
        self.classify(rows)?;
        let speakers = self.spec.speakers as usize;
        ensure!(
            emitted_frames.start <= emitted_frames.end
                && emitted_frames.end <= rows as usize * self.spec.factor as usize,
            "diarization emitted frame extent"
        );
        let logits = self.stream.clone_dtoh(
            &self
                .workspace
                .logits
                .slice(emitted_frames.start * speakers..emitted_frames.end * speakers),
        )?;
        let update = match update {
            Some((state, chunk)) => self.update_state(state, rows, chunk, mask)?,
            None => None,
        };
        Ok((logits, update))
    }

    fn update_state(
        &mut self,
        state_index: usize,
        rows: u32,
        num_chunk_frames: u32,
        mask: &[bool],
    ) -> Result<Option<CacheUpdate>> {
        ensure!(state_index < 2, "diarization state index");
        let hidden = self.spec.hidden as usize;
        let speakers = self.spec.speakers as usize;
        let capacity = self.spec.cache.frames as usize;
        let input_rows = rows as usize;
        ensure!(mask.len() == input_rows, "diarization update extent");
        let state = &self.states[state_index];
        let (cache_len, fifo_len, fifo_capacity, update_period) = (
            state.cache_len,
            state.fifo_len,
            state.fifo_capacity,
            state.update_period,
        );
        let chunk = num_chunk_frames as usize;
        let fifo_rows = fifo_len + chunk;
        let fifo_end = fifo_source_span(cache_len, fifo_len, chunk);
        ensure!(
            fifo_end <= input_rows && input_rows <= self.max_rows as usize,
            "diarization state window"
        );
        let num_popped = if fifo_rows <= fifo_capacity {
            0
        } else {
            update_period.max(fifo_rows - fifo_capacity).min(fifo_rows)
        };
        if num_popped == 0 {
            copy_rows(
                &self.stream,
                &self.workspace.embeds,
                cache_len..fifo_end,
                hidden,
                &mut self.states[state_index].fifo,
            )?;
            self.states[state_index].fifo_len = fifo_rows;
            self.states[state_index].initialized = true;
            return Ok(None);
        }
        let probs = self.pool_probs(rows, mask)?;
        let mut cache_probs = if state.compressed {
            state.probs[..cache_len * speakers].to_vec()
        } else {
            probs[..cache_len * speakers].to_vec()
        };
        cache_probs
            .extend_from_slice(&probs[cache_len * speakers..(cache_len + num_popped) * speakers]);
        let cache_rows = cache_len + num_popped;
        let fifo_begin = cache_len + num_popped;
        let mut result = None;
        if cache_rows > capacity {
            let source_bytes = cache_rows * hidden;
            let silence_begin = source_bytes;
            let silence_end = (cache_rows + 1) * hidden;
            ensure!(
                silence_end <= self.workspace.source.len(),
                "diarization compression extent"
            );
            self.stream.memcpy_dtod(
                &self.workspace.embeds.slice(..source_bytes),
                &mut self.workspace.source.slice_mut(..source_bytes),
            )?;
            self.stream.memcpy_dtod(
                &self.silence,
                &mut self.workspace.source.slice_mut(silence_begin..silence_end),
            )?;
            let source_embeds_full = self
                .stream
                .clone_dtoh(&self.workspace.source.slice(..silence_end))?;
            let source_embeds = source_embeds_full[..source_bytes].to_vec();
            let mut source_probs = cache_probs.clone();
            source_probs.resize((cache_rows + 1) * speakers, 0.0);
            let gather_indices = select_indices(&self.spec, &cache_probs, cache_rows)?;
            let mut selected_probs = Vec::with_capacity(capacity * speakers);
            for &index in &gather_indices {
                let row = index as usize;
                selected_probs
                    .extend_from_slice(&source_probs[row * speakers..(row + 1) * speakers]);
            }
            gather_rows(
                &self.stream,
                &self.kernels.gather,
                &self.workspace.source,
                &gather_indices,
                (cache_rows + 1) as u32,
                self.spec.hidden,
                &mut self.states[state_index].cache,
            )?;
            let selected_embeds = self
                .stream
                .clone_dtoh(&self.states[state_index].cache.slice(..capacity * hidden))?;
            let mut lookup = HashMap::new();
            for row in 0..=cache_rows {
                let key = payload_key(
                    &source_embeds_full[row * hidden..(row + 1) * hidden],
                    &source_probs[row * speakers..(row + 1) * speakers],
                );
                lookup.entry(key).or_insert(row as i32);
            }
            let mut selected_indices = Vec::with_capacity(capacity);
            for (embeds, probs) in selected_embeds
                .chunks_exact(hidden)
                .zip(selected_probs.chunks_exact(speakers))
            {
                let key = payload_key(embeds, probs);
                selected_indices.push(*lookup.get(&key).context("missing selected payload")?);
            }
            self.states[state_index].cache_len = capacity;
            self.states[state_index].probs = selected_probs.clone();
            self.states[state_index].compressed = true;
            result = Some(CacheUpdate {
                source_embeds,
                source_probs: cache_probs,
                selected_indices,
                selected_embeds,
                selected_probs,
            });
        } else {
            copy_rows(
                &self.stream,
                &self.workspace.embeds,
                0..cache_rows,
                hidden,
                &mut self.states[state_index].cache,
            )?;
            self.states[state_index].cache_len = cache_rows;
            self.states[state_index].probs.fill(0.0);
            let probability_len = cache_probs.len();
            ensure!(
                probability_len <= self.states[state_index].probs.len(),
                "diarization cache probability extent"
            );
            self.states[state_index].probs[..probability_len].copy_from_slice(&cache_probs);
        }
        copy_rows(
            &self.stream,
            &self.workspace.embeds,
            fifo_begin..fifo_end,
            hidden,
            &mut self.states[state_index].fifo,
        )?;
        self.states[state_index].fifo_len = fifo_end - fifo_begin;
        self.states[state_index].initialized = true;
        Ok(result)
    }

    pub fn configure(&mut self, state: usize, config: ChunkConfig) -> Result<()> {
        ensure!(state < 2, "diarization state index");
        let hidden = self.spec.hidden as usize;
        ensure!(
            (config.fifo as usize) * hidden <= self.states[state].fifo.len(),
            "diarization FIFO capacity"
        );
        self.stream.memset_zeros(&mut self.states[state].cache)?;
        self.stream.memset_zeros(&mut self.states[state].fifo)?;
        self.states[state].probs.fill(0.0);
        self.states[state].cache_len = 0;
        self.states[state].fifo_len = 0;
        self.states[state].fifo_capacity = config.fifo as usize;
        self.states[state].update_period = config.update as usize;
        self.states[state].compressed = false;
        self.states[state].initialized = true;
        Ok(())
    }

    pub fn call_counts(&self) -> (u64, u64) {
        (self.calls[0], self.calls[1])
    }

    pub fn reset_calls(&mut self) {
        self.calls = [0; 2];
    }

    pub fn state_counters(&self, state: usize) -> (usize, usize, bool) {
        let state = &self.states[state];
        (state.cache_len, state.fifo_len, state.compressed)
    }

    pub fn snapshot(&self, state: usize) -> Result<SpeakerSnapshot> {
        ensure!(state < 2, "diarization state index");
        let state = &self.states[state];
        Ok(SpeakerSnapshot {
            cache: self.stream.clone_dtoh(&state.cache)?,
            fifo: self.stream.clone_dtoh(&state.fifo)?,
            probs: state.probs.clone(),
            cache_len: state.cache_len,
            fifo_len: state.fifo_len,
            fifo_capacity: state.fifo_capacity,
            update_period: state.update_period,
            compressed: state.compressed,
            initialized: state.initialized,
        })
    }

    pub fn restore(&mut self, state: usize, snapshot: &SpeakerSnapshot) -> Result<()> {
        ensure!(state < 2, "diarization state index");
        self.stream.memset_zeros(&mut self.states[state].cache)?;
        self.stream.memset_zeros(&mut self.states[state].fifo)?;
        self.stream
            .memcpy_htod(&snapshot.cache, &mut self.states[state].cache)?;
        self.stream
            .memcpy_htod(&snapshot.fifo, &mut self.states[state].fifo)?;
        let count = snapshot.probs.len().min(self.states[state].probs.len());
        self.states[state].probs.fill(0.0);
        self.states[state].probs[..count].copy_from_slice(&snapshot.probs[..count]);
        self.states[state].cache_len = snapshot.cache_len;
        self.states[state].fifo_len = snapshot.fifo_len;
        self.states[state].fifo_capacity = snapshot.fifo_capacity;
        self.states[state].update_period = snapshot.update_period;
        self.states[state].compressed = snapshot.compressed;
        self.states[state].initialized = snapshot.initialized;
        Ok(())
    }

    pub fn update_cache(
        &mut self,
        state: usize,
        config: ChunkConfig,
        input_embeds: &[f32],
        logits: &[f32],
        mask: &[bool],
        num_chunk_frames: usize,
    ) -> Result<Option<CacheUpdate>> {
        ensure!(state < 2, "diarization state index");
        let hidden = self.spec.hidden as usize;
        let speakers = self.spec.speakers as usize;
        let factor = self.spec.factor as usize;
        let rows = input_embeds.len() / hidden;
        ensure!(
            input_embeds.len().is_multiple_of(hidden)
                && rows <= self.max_rows as usize
                && mask.len() == rows
                && logits.len() == rows * factor * speakers
                && num_chunk_frames <= rows,
            "diarization cache fixture extent"
        );
        self.states[state].fifo_capacity = config.fifo as usize;
        self.states[state].update_period = config.update as usize;
        self.stream.memcpy_htod(
            input_embeds,
            &mut self.workspace.embeds.slice_mut(..rows * hidden),
        )?;
        self.stream.memcpy_htod(
            logits,
            &mut self.workspace.logits.slice_mut(..rows * factor * speakers),
        )?;
        self.update_state(state, rows as u32, num_chunk_frames as u32, mask)
    }

    pub fn offline(
        &mut self,
        features: &[f32],
        mask: &[bool],
        state: usize,
    ) -> Result<(Vec<f32>, Vec<CacheUpdate>)> {
        ensure!(state < 2, "diarization state index");
        let config = self.spec.offline;
        self.configure(state, config)?;
        let mel_bins = self.spec.mel.mel_bins as usize;
        let factor = self.spec.factor as usize;
        let speakers = self.spec.speakers as usize;
        let hidden = self.spec.hidden as usize;
        let feature_frames = features.len() / mel_bins;
        ensure!(
            features.len().is_multiple_of(mel_bins) && mask.len() == feature_frames,
            "diarization offline features"
        );
        require_prefix_mask(mask)?;
        let num_embeds = feature_frames.div_ceil(factor);
        self.grow_input_capacity(num_embeds)?;
        let full_features = stack_features(features, mel_bins, factor)?;
        self.embed_all_features(&full_features, num_embeds as u32)?;
        let mut logits = Vec::with_capacity(feature_frames * speakers);
        let mut updates = Vec::new();
        let mut start = 0usize;
        while start < num_embeds {
            let chunk = (config.frames as usize).min(num_embeds - start);
            let end = start + chunk;
            let right = (config.right as usize).min(num_embeds - end);
            let chunk_rows = chunk + right;
            let (cache_len, fifo_len) = {
                let state = &self.states[state];
                (state.cache_len, state.fifo_len)
            };
            let cached = cache_len + fifo_len;
            let rows = cached + chunk_rows;
            ensure!(rows <= self.max_rows as usize, "diarization offline window");
            if cache_len > 0 {
                self.stream.memcpy_dtod(
                    &self.states[state].cache.slice(..cache_len * hidden),
                    &mut self.workspace.embeds.slice_mut(..cache_len * hidden),
                )?;
            }
            if fifo_len > 0 {
                self.stream.memcpy_dtod(
                    &self.states[state].fifo.slice(..fifo_len * hidden),
                    &mut self
                        .workspace
                        .embeds
                        .slice_mut(cache_len * hidden..cached * hidden),
                )?;
            }
            self.stream.memcpy_dtod(
                &self
                    .workspace
                    .input_embeds
                    .slice(start * hidden..(start + chunk_rows) * hidden),
                &mut self
                    .workspace
                    .embeds
                    .slice_mut(cached * hidden..(cached + chunk_rows) * hidden),
            )?;
            let chunk_mask = step_mask(mask, start * factor, chunk_rows, cached, factor);
            let valid = chunk_mask.iter().filter(|flag| **flag).count() as u32;
            let begin = cached * factor;
            let count = (chunk * factor).min(feature_frames - start * factor);
            let (step_logits, update) = self.run_embeddings(
                rows as u32,
                valid,
                &chunk_mask,
                begin..begin + count,
                Some((state, chunk as u32)),
            )?;
            logits.extend(step_logits);
            if let Some(update) = update {
                updates.push(update);
            }
            start = end;
        }
        Ok((logits, updates))
    }

    pub fn stream_step(
        &mut self,
        features: &[f32],
        mask: &[bool],
        config: ChunkConfig,
        last: bool,
        state: usize,
    ) -> Result<(Vec<f32>, Option<CacheUpdate>)> {
        ensure!(state < 2, "diarization state index");
        let mel_bins = self.spec.mel.mel_bins as usize;
        let factor = self.spec.factor as usize;
        let hidden = self.spec.hidden as usize;
        let feature_frames = features.len() / mel_bins;
        ensure!(
            features.len().is_multiple_of(mel_bins) && mask.len() == feature_frames,
            "diarization streaming features"
        );
        require_prefix_mask(mask)?;
        let num_embeds = feature_frames.div_ceil(factor);
        let lookahead = if last { 0 } else { config.right as usize };
        ensure!(num_embeds > lookahead, "diarization streaming lookahead");
        let chunk = num_embeds - lookahead;
        let (cache_len, fifo_len) = {
            let state = &self.states[state];
            (state.cache_len, state.fifo_len)
        };
        let cached = cache_len + fifo_len;
        let rows = cached + num_embeds;
        ensure!(
            rows <= self.max_rows as usize,
            "diarization streaming window"
        );
        if cache_len > 0 {
            self.stream.memcpy_dtod(
                &self.states[state].cache.slice(..cache_len * hidden),
                &mut self.workspace.embeds.slice_mut(..cache_len * hidden),
            )?;
        }
        if fifo_len > 0 {
            self.stream.memcpy_dtod(
                &self.states[state].fifo.slice(..fifo_len * hidden),
                &mut self
                    .workspace
                    .embeds
                    .slice_mut(cache_len * hidden..cached * hidden),
            )?;
        }
        let chunk_features = stack_features(features, mel_bins, factor)?;
        let chunk_mask = step_mask(mask, 0, num_embeds, cached, factor);
        self.embed_features(&chunk_features, num_embeds as u32, cached * hidden)?;
        let valid = chunk_mask.iter().filter(|flag| **flag).count() as u32;
        let begin = cached * factor;
        let count = (chunk * factor).min(feature_frames);
        self.run_embeddings(
            rows as u32,
            valid,
            &chunk_mask,
            begin..begin + count,
            Some((state, chunk as u32)),
        )
    }

    fn encode(&self, rows: u32, valid: u32) -> Result<()> {
        let h = self.spec.hidden;
        let hidden = matrix(&self.workspace.hidden, &self.stream, rows, h)?;
        let normalized = matrix(&self.workspace.normalized, &self.stream, rows, h)?;
        self.normalize(
            matrix(&self.workspace.embeds, &self.stream, rows, h)?,
            &self.input_norm,
            hidden,
        )?;
        for layer in &self.layers {
            self.normalize(hidden, &layer.norm1, normalized)?;
            for (weight, values) in layer.qkv.iter().zip(&self.workspace.qkv) {
                self.apply_linear(normalized, weight, matrix(values, &self.stream, rows, h)?)?;
            }
            self.rotary(matrix(&self.workspace.qkv[0], &self.stream, rows, h)?)?;
            self.rotary(matrix(&self.workspace.qkv[1], &self.stream, rows, h)?)?;
            let heads = self.spec.heads;
            let dim = h / heads;
            let head_view = |buffer| {
                view(
                    buffer,
                    &self.stream,
                    0,
                    [heads, rows, dim],
                    [u64::from(dim), u64::from(h), 1],
                )
            };
            self.attention.run_cublas(
                &self.blas,
                head_view(&self.workspace.qkv[0])?,
                head_view(&self.workspace.qkv[1])?,
                head_view(&self.workspace.qkv[2])?,
                &mut TensorMut(head_view(&self.workspace.attention)?),
                F32Mask {
                    causal: false,
                    valid_keys: valid,
                    query_base: 0,
                    window: 0,
                },
            )?;
            let delta = matrix(&self.workspace.delta, &self.stream, rows, h)?;
            self.encoder_projection(
                matrix(&self.workspace.attention, &self.stream, rows, h)?,
                &layer.output,
                delta,
                EncoderEpilogue::Residual(hidden),
            )?;
            self.normalize(delta, &layer.norm2, normalized)?;
            let up = matrix(
                &self.workspace.up,
                &self.stream,
                rows,
                self.spec.intermediate,
            )?;
            self.encoder_projection(normalized, &layer.up, up, EncoderEpilogue::Gelu)?;
            self.encoder_projection(up, &layer.down, hidden, EncoderEpilogue::Residual(delta))?;
        }
        self.normalize(hidden, &self.final_norm, normalized)
    }

    fn classify(&self, rows: u32) -> Result<()> {
        let c = self.spec.head_hidden;
        let projected = matrix(&self.workspace.projection, &self.stream, rows, c)?;
        self.apply_linear(
            matrix(
                &self.workspace.normalized,
                &self.stream,
                rows,
                self.spec.hidden,
            )?,
            &self.projection,
            projected,
        )?;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.pad)
                .arg(&projected.ptr)
                .arg(&self.workspace.padded)
                .arg(&i64::from(rows))
                .arg(&1i64)
                .arg(&i64::from(c))
                .launch(ops::flat(((rows + 2) * c) as usize))?;
            self.stream
                .launch_builder(&self.kernels.im2col)
                .arg(&self.workspace.padded)
                .arg(&self.workspace.columns)
                .arg(&i64::from(rows))
                .arg(&(c as i32))
                .arg(&3i32)
                .arg(&1i32)
                .launch(ops::flat((rows * c * 3) as usize))?;
        }
        self.apply_linear(
            matrix(&self.workspace.columns, &self.stream, rows, c * 3)?,
            &self.convolution,
            matrix(
                &self.workspace.subpixel,
                &self.stream,
                rows,
                c * self.spec.factor,
            )?,
        )?;
        let output_rows = rows * self.spec.factor;
        let subpixel = matrix(&self.workspace.subpixel, &self.stream, output_rows, c)?;
        self.relu(subpixel)?;
        let classified = matrix(&self.workspace.classifier, &self.stream, output_rows, c)?;
        self.apply_linear(subpixel, &self.dense, classified)?;
        self.relu(classified)?;
        self.apply_linear(
            classified,
            &self.output,
            matrix(
                &self.workspace.logits,
                &self.stream,
                output_rows,
                self.spec.speakers,
            )?,
        )
    }

    /// Includes the zero-padded final stack's subpixel rows.
    pub fn frame_logits(&mut self, features: &[f32], valid_frames: usize) -> Result<Vec<f32>> {
        let mel = self.spec.mel.mel_bins as usize;
        ensure!(
            !features.is_empty()
                && features.len().is_multiple_of(mel)
                && features.iter().all(|x| x.is_finite()),
            "invalid diarization mel features"
        );
        let frames = features.len() / mel;
        ensure!(
            valid_frames > 0 && valid_frames <= frames,
            "invalid diarization valid frames"
        );
        let rows = u32::try_from(frames.div_ceil(self.spec.factor as usize))
            .context("diarization rows overflow")?;
        ensure!(
            rows <= self.max_rows,
            "diarization window {rows} exceeds {}",
            self.max_rows
        );
        let padded = stack_features(features, mel, self.spec.factor as usize)?;
        self.embed_features(padded.as_ref(), rows, 0)?;
        let valid = u32::try_from(valid_frames.div_ceil(self.spec.factor as usize))?;
        let mask = vec![true; rows as usize];
        let (logits, _) = self.run_embeddings(
            rows,
            valid,
            &mask,
            0..rows as usize * self.spec.factor as usize,
            None,
        )?;
        Ok(logits)
    }

    pub fn attention_workspace_bytes(&self) -> usize {
        self.attention.workspace_bytes()
    }

    pub fn audio_features(
        &self,
        waveform: &[f32],
        centered: bool,
        last: bool,
    ) -> Result<LogMelBatch> {
        self.frontend.extract(&[waveform], false, centered, last)
    }
}

#[cfg(test)]
mod tests;
