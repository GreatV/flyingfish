//! Resident F32 bidirectional encoder and subpixel frame-classification head.
mod layers;
mod stream;

use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::Device;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash::F32Attention;
use crate::backend::gpu::ops::common as ops;
use crate::format::checkpoint::MappedCheckpoint;
use crate::media::audio::LogMel;
#[cfg(test)]
use crate::models::diarization::ChunkConfig;
use crate::models::diarization::DiarizationSpec;
use anyhow::{Context, Result, ensure};
use cudarc::cublas::{CudaBlas, sys as bs};
use std::{borrow::Cow, path::Path, sync::Arc};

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
}

#[cfg(test)]
mod tests;
