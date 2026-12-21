//! Haru's audio projectors and MeanFlow head on the device, in the published BF16.

mod ops;
mod run;

use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::cubin;
use crate::backend::gpu::engine::models::haru::codec::upload;
use crate::backend::gpu::engine::models::haru::codec::upload_groups;
use crate::backend::gpu::ops::blas::BatchedLinear;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::{CudaFunction, DevicePtr};
use crate::models::haru::HaruConfig;
use crate::models::haru::SCALAR_FEATURES;
use crate::models::haru::scalar_frequencies;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use half::bf16;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

/// The epsilon of the publisher's projector norm.
const PROJECTOR_EPS: f32 = 1e-6;

/// The four scalar embeddings, in the order the publisher adds them to the condition.
const SCALARS: [&str; 4] = ["t_embed", "dt_embed", "h_embed", "omega_embed"];

/// One of the two audio projectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projector {
    Model,
    User,
}

impl Projector {
    fn name(self) -> &'static str {
        match self {
            Self::Model => "model_audio_proj",
            Self::User => "user_audio_proj",
        }
    }

    /// The projector's block of the slots that hold both streams' rows.
    fn block(self) -> usize {
        match self {
            Self::Model => 0,
            Self::User => 1,
        }
    }
}

/// The audio side of a Haru checkpoint: the two projectors, the two latent scalars and the head.
fn is_audio(name: &str) -> bool {
    ["head.", "model_audio_proj.", "user_audio_proj."]
        .iter()
        .any(|prefix| name.starts_with(prefix))
        || name == "latent_scale"
        || name == "latent_bias"
}

/// The first address of column `column` of a BF16 slot, in bytes.
fn at(slot: &CudaSlice<bf16>, stream: &Arc<CudaStream>, column: usize) -> u64 {
    slot.device_ptr(stream).0 + (column * size_of::<bf16>()) as u64
}

/// A `[rows, columns]` matrix at a device address.
fn matrix_at(pointer: u64, rows: usize, columns: usize) -> Result<Tensor<bf16, 2>> {
    unsafe {
        Tensor::new(
            pointer,
            [rows as u32, columns as u32],
            [columns as u64, 1],
            (rows * columns * size_of::<bf16>()) as u64,
        )
    }
}

/// A `[rows, 1, columns]` tensor at a device address.
fn tensor_at(pointer: u64, rows: usize, columns: usize) -> Result<Tensor<bf16, 3>> {
    unsafe {
        Tensor::new(
            pointer,
            [rows as u32, 1, columns as u32],
            [columns as u64, columns as u64, 1],
            (rows * columns * size_of::<bf16>()) as u64,
        )
    }
}

/// A vector of `length` values at a device address.
fn vector_at(pointer: u64, length: usize) -> Result<Tensor<bf16, 1>> {
    unsafe {
        Tensor::new(
            pointer,
            [u32::try_from(length)?],
            [1],
            (length * size_of::<bf16>()) as u64,
        )
    }
}

/// A batch's operand on the device: `rows` rows of its columns from `pointer`, a batch `stride`
/// values apart, over `span` values of the allocation.
#[derive(Clone, Copy)]
struct Batch {
    pointer: u64,
    rows: usize,
    stride: u64,
    span: usize,
}

impl Batch {
    /// The operand as a `[count, rows, columns]` tensor.
    fn tensor(self, count: usize, columns: usize) -> Result<Tensor<bf16, 3>> {
        unsafe {
            Tensor::new(
                self.pointer,
                [
                    u32::try_from(count)?,
                    u32::try_from(self.rows)?,
                    u32::try_from(columns)?,
                ],
                [self.stride, u64::try_from(columns)?, 1],
                (self.span * size_of::<bf16>()) as u64,
            )
        }
    }
}

/// The published tensors a batched plan reads beside each other, each contiguous with its bits
/// unchanged: the four scalar embeddings' two layers in the publisher's order, a layer's gate
/// and up projections stacked, and the two projectors' layers and biases.
struct Pairs {
    scalar_fc1: CudaSlice<bf16>,
    scalar_fc2: CudaSlice<bf16>,
    gate_up: Vec<CudaSlice<bf16>>,
    projector_fc1: CudaSlice<bf16>,
    projector_fc2: CudaSlice<bf16>,
    projector_fc1_bias: CudaSlice<bf16>,
    projector_fc2_bias: CudaSlice<bf16>,
}

/// The rows of one call, a device slot each. The head's slots hold its rows; the projectors'
/// hold both streams' `widest` rows, the model's block and then the user's.
struct Scratch {
    /// A stream call's raw latents, F32.
    #[cfg(test)]
    latents: CudaSlice<f32>,
    /// The scaled latents of both streams.
    scaled: CudaSlice<bf16>,
    /// The projectors' first layer; the head's input rows at the start of the slot.
    hidden_a: CudaSlice<bf16>,
    hidden_b: CudaSlice<bf16>,
    /// Both streams' rows of a stream call, for a caller outside the session.
    #[cfg(test)]
    output: CudaSlice<bf16>,
    cond: CudaSlice<bf16>,
    /// The four scalars' values, then their features, their first layer and their embeddings.
    values: CudaSlice<bf16>,
    features: CudaSlice<bf16>,
    embed_first: CudaSlice<bf16>,
    embed: CudaSlice<bf16>,
    x: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    modulated: CudaSlice<bf16>,
    ada: CudaSlice<bf16>,
    /// A layer's gate rows, then its up rows.
    gate_up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    ffn: CudaSlice<bf16>,
    velocity: CudaSlice<bf16>,
    /// The head's noise going in and its sample coming out.
    sample: CudaSlice<bf16>,
    unscaled: CudaSlice<f32>,
}

impl Scratch {
    fn new(
        stream: &Arc<CudaStream>,
        rows: usize,
        widest: usize,
        hidden: usize,
        ffn: usize,
        latent: usize,
    ) -> Result<Self> {
        let head = |columns: usize| stream.alloc_zeros::<bf16>(columns * rows);
        let both = |columns: usize| stream.alloc_zeros::<bf16>(2 * columns * widest);
        let scalars = SCALARS.len();
        Ok(Self {
            #[cfg(test)]
            latents: stream.alloc_zeros::<f32>(latent * widest)?,
            scaled: both(latent)?,
            hidden_a: both(hidden)?,
            hidden_b: both(hidden)?,
            #[cfg(test)]
            output: both(hidden)?,
            cond: head(hidden)?,
            values: head(scalars)?,
            features: head(scalars * SCALAR_FEATURES)?,
            embed_first: head(scalars * hidden)?,
            embed: head(scalars * hidden)?,
            x: head(hidden)?,
            normed: head(hidden)?,
            modulated: head(hidden)?,
            ada: head(3 * hidden)?,
            gate_up: head(2 * ffn)?,
            act: head(ffn)?,
            ffn: head(hidden)?,
            velocity: head(latent)?,
            sample: head(latent)?,
            unscaled: stream.alloc_zeros::<f32>(latent * rows)?,
        })
    }
}

/// Haru's two audio projectors and its head on the device, bound for the head's `rows` and for
/// projector calls of `rows` and of every count of `spans`.
pub struct HaruAudio {
    stream: Arc<CudaStream>,
    common: CommonOpsRef,
    ops: Ops,
    scale_kernel: CudaFunction,
    scale_half_kernel: CudaFunction,
    unscale_kernel: CudaFunction,
    mask_kernel: CudaFunction,
    features_kernel: CudaFunction,
    silu_kernel: CudaFunction,
    silu_mul_kernel: CudaFunction,
    modulate_kernel: CudaFunction,
    gated_add_kernel: CudaFunction,
    blas: Blas,
    weights: BTreeMap<String, CudaSlice<bf16>>,
    pairs: Pairs,
    freqs: CudaSlice<f32>,
    /// `hidden` ones: the final norm has no weight.
    ones: CudaSlice<bf16>,
    /// The rows' metadata for the norms, one a row count a call takes.
    metas: BTreeMap<usize, CudaSlice<i32>>,
    /// The two streams' masks, `widest` a stream: the model's, then the user's.
    masks: CudaSlice<i32>,
    /// The rows' own indices: each row is its entry in the ada tables.
    index: CudaSlice<u32>,
    scratch: Scratch,
    /// The most rows a projector call takes: the streams' blocks of the slots.
    widest: usize,
    rows: usize,
    hidden: usize,
    ffn: usize,
    latent_dim: usize,
    layers: usize,
    latent_scale: f32,
    latent_bias: f32,
    interval_embed: f32,
    eps: f32,
    /// A gate's plant: the mask falls on the scaled latents, not on the projector's output.
    #[cfg(test)]
    mask_on_latents: bool,
    /// The last projection's rows of a stream call, before the mask.
    #[cfg(test)]
    unmasked: Vec<bf16>,
    /// A gate's taps of the head are written, into its tape.
    #[cfg(test)]
    taping: bool,
    #[cfg(test)]
    tape: CudaSlice<bf16>,
}

/// The rows' metadata of `rows` rows: every row valid and its own key.
fn meta(stream: &Arc<CudaStream>, rows: usize) -> Result<CudaSlice<i32>> {
    let meta = crate::plan::op_contract::SequenceMeta {
        prefix: 0,
        valid_rows: i32::try_from(rows)?,
        key_count: i32::try_from(rows)?,
        capacity: i32::try_from(rows)?,
        causal: 1,
        reserved: [0; 3],
    };
    Ok(stream.clone_htod(&[
        meta.prefix,
        meta.valid_rows,
        meta.key_count,
        meta.capacity,
        meta.causal,
        0,
        0,
        0,
    ])?)
}

impl HaruAudio {
    /// The projectors and the head of `config` from `dir` over `blas`: the head's plans for calls
    /// of `rows` rows, the projectors' for `rows` and for every count of `spans`.
    pub fn load(
        dir: &Path,
        config: &HaruConfig,
        device: &Device,
        mut blas: Blas,
        rows: usize,
        spans: &[usize],
    ) -> Result<Self> {
        ensure!(
            rows > 0,
            "a call of the projectors and the head holds one row at least"
        );
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "the Haru projectors and head are published in BF16, which this device does not store"
        );
        let stream = device.stream.clone();
        let common = CommonOpsRef::new(&device.ctx)?;
        let ops = Ops::new(&device.ctx)?;
        let module = cubin::module(&device.ctx, "q38_common")?;
        let scale_kernel = module.load_function("haru_latent_scale_f32")?;
        let scale_half_kernel = module.load_function("haru_latent_scale_half_bf16")?;
        let unscale_kernel = module.load_function("haru_latent_unscale_bf16")?;
        let mask_kernel = module.load_function("haru_mask_rows_bf16")?;
        let features_kernel = module.load_function("haru_scalar_features_bf16")?;
        let act = cubin::module(&device.ctx, "act")?;
        let silu_kernel = act.load_function("silu_bf16")?;
        let silu_mul_kernel = act.load_function("silu_mul_split")?;
        let modulate = cubin::module(&device.ctx, "modulate")?;
        let modulate_kernel = modulate.load_function("row_modulate")?;
        let gated_add_kernel = modulate.load_function("row_gated_add")?;
        let (hidden, ffn, layers) = (
            config.head.hidden as usize,
            config.head.ffn as usize,
            config.head.layers as usize,
        );
        let latent_dim = config.latent_dim as usize;
        let tensors: Vec<(String, Vec<usize>)> = config
            .census()?
            .iter()
            .filter(|(name, _)| is_audio(name))
            .map(|(name, (_, shape, _))| (name.clone(), shape.clone()))
            .collect();
        let shapes: BTreeMap<String, Vec<usize>> = tensors.iter().cloned().collect();
        let group = |names: &[String]| -> Result<Vec<(String, Vec<usize>)>> {
            names
                .iter()
                .map(|name| {
                    Ok((
                        name.clone(),
                        shapes
                            .get(name)
                            .with_context(|| format!("the checkpoint holds no tensor {name}"))?
                            .clone(),
                    ))
                })
                .collect()
        };
        let mut groups: Vec<Vec<(String, Vec<usize>)>> = Vec::new();
        for part in ["fc1.weight", "fc2.weight"] {
            groups.push(group(
                &SCALARS
                    .iter()
                    .map(|scalar| format!("head.{scalar}.{part}"))
                    .collect::<Vec<_>>(),
            )?);
        }
        for layer in 0..layers {
            groups.push(group(&[
                format!("head.layers.{layer}.ffn.gate_proj.weight"),
                format!("head.layers.{layer}.ffn.up_proj.weight"),
            ])?);
        }
        for part in ["fc1.weight", "fc2.weight", "fc1.bias", "fc2.bias"] {
            groups.push(group(&[
                format!("{}.{part}", Projector::Model.name()),
                format!("{}.{part}", Projector::User.name()),
            ])?);
        }
        let batched: BTreeSet<String> = groups
            .iter()
            .flatten()
            .map(|(name, _)| name.clone())
            .collect();
        ensure!(
            batched.len() == groups.iter().map(Vec::len).sum::<usize>(),
            "two batched groups name one tensor"
        );
        let singles: Vec<(String, Vec<usize>)> = tensors
            .iter()
            .filter(|(name, _)| !batched.contains(name))
            .cloned()
            .collect();
        let mut held = upload_groups(dir, &stream, &groups)?.into_iter();
        let mut pair = || {
            held.next()
                .context("a batched group is missing after the upload")
        };
        let pairs = Pairs {
            scalar_fc1: pair()?,
            scalar_fc2: pair()?,
            gate_up: (0..layers).map(|_| pair()).collect::<Result<Vec<_>>>()?,
            projector_fc1: pair()?,
            projector_fc2: pair()?,
            projector_fc1_bias: pair()?,
            projector_fc2_bias: pair()?,
        };
        ensure!(
            held.next().is_none(),
            "batched groups are left after the upload"
        );
        let weights: BTreeMap<String, CudaSlice<bf16>> = singles
            .iter()
            .map(|(name, _)| name.clone())
            .zip(upload(dir, &stream, &singles)?)
            .collect();
        let scalar = |name: &str| -> Result<f32> {
            let values = stream.clone_dtoh(
                weights
                    .get(name)
                    .with_context(|| format!("the checkpoint holds no tensor {name}"))?,
            )?;
            Ok(values[0].to_f32())
        };
        let latent_bias = scalar("latent_bias")?;
        let latent_scale = scalar("latent_scale")?;
        let widest = spans.iter().copied().max().unwrap_or(0).max(rows);
        let (fc1_bias, fc2_bias) = (
            pairs.projector_fc1_bias.device_ptr(&stream).0,
            pairs.projector_fc2_bias.device_ptr(&stream).0,
        );
        let mut metas = BTreeMap::new();
        for count in spans.iter().copied().chain([rows]).collect::<BTreeSet<_>>() {
            ensure!(count > 0, "a projector call holds one row at least");
            for (output, input, bias) in
                [(hidden, latent_dim, fc1_bias), (hidden, hidden, fc2_bias)]
            {
                let widest = i64::try_from(widest)?;
                blas.prepare_biased_batched(
                    BatchedLinear {
                        rows: count,
                        output,
                        input,
                        batch: 2,
                        offsets: [
                            i64::try_from(output * input)?,
                            widest * i64::try_from(input)?,
                            widest * i64::try_from(hidden)?,
                        ],
                        bias_stride: i64::try_from(output)?,
                    },
                    vector_at(bias, output)?,
                )?;
            }
            metas.insert(count, meta(&stream, count)?);
        }
        let freqs = stream.clone_htod(&scalar_frequencies())?;
        let ones = stream.clone_htod(&vec![bf16::from_f32(1.0); hidden])?;
        let index = stream.clone_htod(&(0..u32::try_from(widest)?).collect::<Vec<_>>())?;
        let masks = stream.alloc_zeros::<i32>(2 * widest)?;
        let scratch = Scratch::new(&stream, rows, widest, hidden, ffn, latent_dim)?;
        #[cfg(test)]
        let tape =
            stream.alloc_zeros::<bf16>(rows * hidden * (8 + 6 * layers) + 2 * rows * latent_dim)?;
        Ok(Self {
            stream,
            common,
            ops,
            scale_kernel,
            scale_half_kernel,
            unscale_kernel,
            mask_kernel,
            features_kernel,
            silu_kernel,
            silu_mul_kernel,
            modulate_kernel,
            gated_add_kernel,
            blas,
            weights,
            pairs,
            freqs,
            ones,
            metas,
            masks,
            index,
            scratch,
            widest,
            rows,
            hidden,
            ffn,
            latent_dim,
            layers,
            latent_scale,
            latent_bias,
            interval_embed: config.head.interval_embed,
            eps: config.head.norm_eps,
            #[cfg(test)]
            mask_on_latents: false,
            #[cfg(test)]
            unmasked: Vec::new(),
            #[cfg(test)]
            taping: false,
            #[cfg(test)]
            tape,
        })
    }
}
