//! Haru's audio projectors and MeanFlow head on the device, in the published BF16.

use super::super::super::super::Device;
use super::super::super::super::engine::contracts::RowDomain;
use super::super::super::super::engine::contracts::SeqRef;
use super::super::super::super::engine::contracts::Tensor;
use super::super::super::super::engine::contracts::TensorMut;
use super::super::super::super::engine::cubin;
use super::super::super::super::engine::models::haru::codec::matrix;
use super::super::super::super::engine::models::haru::codec::upload;
use super::super::super::super::engine::models::haru::codec::upload_groups;
use super::super::super::super::engine::models::haru::codec::vector;
use super::super::super::super::ops::blas::BatchedLinear;
use super::super::super::super::ops::blas::Blas;
use super::super::super::super::ops::common::CommonOpsRef;
use super::super::super::super::ops::common::Ops;
use super::super::super::super::ops::common::RmsMode;
use super::super::super::super::ops::common::RmsOptions;
use super::super::super::super::ops::common::flat;
use crate::backend::gpu::{CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use crate::models::haru::HaruConfig;
use crate::models::haru::SCALAR_FEATURES;
use crate::models::haru::scalar_frequencies;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView};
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

/// The device pieces one call uses: the stream, the kernels, the plans, the weights and the rows.
struct Site<'a> {
    stream: &'a Arc<CudaStream>,
    common: &'a CommonOpsRef,
    ops: &'a Ops,
    unscale_kernel: &'a CudaFunction,
    features_kernel: &'a CudaFunction,
    silu_kernel: &'a CudaFunction,
    silu_mul_kernel: &'a CudaFunction,
    modulate_kernel: &'a CudaFunction,
    gated_add_kernel: &'a CudaFunction,
    blas: &'a Blas,
    weights: &'a BTreeMap<String, CudaSlice<bf16>>,
    pairs: &'a Pairs,
    freqs: &'a CudaSlice<f32>,
    ones: &'a CudaSlice<bf16>,
    /// The call's rows, and their metadata's address.
    rows: usize,
    meta: u64,
    /// The most rows a projector call takes: the streams' blocks of the slots.
    widest: usize,
    /// The rows' own indices: each row is its entry in the ada tables.
    index: &'a CudaSlice<u32>,
    scratch: &'a mut Scratch,
    /// A gate's taps: on, and the values written so far.
    #[cfg(test)]
    taping: bool,
    #[cfg(test)]
    taped: usize,
    #[cfg(test)]
    tape: &'a mut CudaSlice<bf16>,
}

impl Site<'_> {
    fn weight(&self, name: &str) -> Result<&CudaSlice<bf16>> {
        self.weights
            .get(name)
            .with_context(|| format!("the checkpoint holds no tensor {name}"))
    }

    /// `y = x W^T`: `x [rows, input]` and the weight `[output, input]`.
    fn gemm(
        &self,
        weight: &CudaSlice<bf16>,
        shape: (usize, usize, usize),
        x: u64,
        y: u64,
    ) -> Result<()> {
        let (rows, output, input) = shape;
        self.blas.linear_bf16(
            matrix(weight, self.stream, output, input)?,
            matrix_at(x, rows, input)?,
            &mut TensorMut(matrix_at(y, rows, output)?),
        )
    }

    /// `y[b] = x[b] W[b]^T` over a strided batch of `count` matmuls: the weights `[count, output,
    /// input]` beside each other.
    fn gemm_batched(
        &self,
        weight: &CudaSlice<bf16>,
        (count, output, input): (usize, usize, usize),
        x: Batch,
        y: Batch,
    ) -> Result<()> {
        let weight = Batch {
            pointer: weight.device_ptr(self.stream).0,
            rows: output,
            stride: (output * input) as u64,
            span: count * output * input,
        };
        self.blas.linear_bf16_batched(
            weight.tensor(count, input)?,
            x.tensor(count, input)?,
            &mut TensorMut(y.tensor(count, output)?),
        )
    }

    /// `y[b] = x[b] W[b]^T + bias[b]` over the two projectors' batch, the bias before the BF16
    /// output round: the weights `[count, output, input]` and the biases `[count, output]`.
    fn gemm_projectors(
        &self,
        weight: &CudaSlice<bf16>,
        bias: &CudaSlice<bf16>,
        (output, input): (usize, usize),
        x: Batch,
        y: Batch,
    ) -> Result<()> {
        let count = weight.len() / (output * input);
        let widest = i64::try_from(self.widest)?;
        let shape = BatchedLinear {
            rows: x.rows,
            output,
            input,
            batch: count,
            offsets: [
                i64::try_from(output * input)?,
                widest * i64::try_from(input)?,
                widest * i64::try_from(output)?,
            ],
            bias_stride: i64::try_from(output)?,
        };
        let weight = Batch {
            pointer: weight.device_ptr(self.stream).0,
            rows: output,
            stride: (output * input) as u64,
            span: count * output * input,
        };
        self.blas.linear_biased_batched(
            shape,
            weight.tensor(count, input)?,
            vector_at(bias.device_ptr(self.stream).0, output)?,
            x.tensor(count, input)?,
            &mut TensorMut(y.tensor(count, output)?),
        )
    }

    /// The RMS norm of `x [rows, width]` into `y`.
    fn rms(
        &self,
        x: u64,
        weight: &CudaSlice<bf16>,
        y: u64,
        width: usize,
        options: RmsOptions,
    ) -> Result<()> {
        let rows = self.rows;
        let domain = RowDomain {
            meta: SeqRef { ptr: self.meta },
            row_base: 0,
            row_capacity: u32::try_from(rows)?,
        };
        self.common.norm.rms_with(
            self.stream,
            domain,
            tensor_at(x, rows, width)?,
            vector(weight, self.stream, width)?,
            &mut TensorMut(tensor_at(y, rows, width)?),
            options,
        )
    }

    /// `x += y` over `count` values.
    fn add(&self, x: u64, y: u64, count: usize) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(&self.ops.residual)
                .arg(&x)
                .arg(&y)
                .arg(&i32::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `y = x / scale - bias` in F32 over `count` values, from `x` of BF16 into `y` of F32.
    fn unscale(&self, x: u64, y: u64, scale: f32, bias: f32, count: usize) -> Result<()> {
        ensure!(scale != 0.0, "the latent scale is zero");
        unsafe {
            self.stream
                .launch_builder(self.unscale_kernel)
                .arg(&x)
                .arg(&scale)
                .arg(&bias)
                .arg(&y)
                .arg(&i64::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `x = silu(x)` over `count` values.
    fn silu(&self, x: u64, count: usize) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.silu_kernel)
                .arg(&x)
                .arg(&i64::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `y = bf16(silu(gate) * up)`, the product rounded twice.
    fn silu_mul(&self, gate: u64, up: u64, y: u64, count: usize) -> Result<()> {
        ensure!(
            count.is_multiple_of(8),
            "a silu product takes a multiple of 8 values, not {count}"
        );
        unsafe {
            self.stream
                .launch_builder(self.silu_mul_kernel)
                .arg(&gate)
                .arg(&up)
                .arg(&y)
                .arg(&i32::try_from(count)?)
                .arg(&0i32)
                .launch(flat(count / 8))?;
        }
        Ok(())
    }

    /// One row a grid row, `ceil(width / 256)` column blocks of 256 threads.
    fn row_launch(rows: usize, width: usize) -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(width.div_ceil(256))?, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }

    /// The features of the `rows` scalar values at `values`: a row of `SCALAR_FEATURES` each.
    fn features(&self, values: u64, features: u64, rows: usize) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.features_kernel)
                .arg(&values)
                .arg(self.freqs)
                .arg(&features)
                .arg(&i64::try_from(rows)?)
                .launch(flat(rows * SCALAR_FEATURES))?;
        }
        Ok(())
    }

    /// `y = bf16(bf16(x * bf16(1 + scale)) + shift)`: the table row of a row is the one at the
    /// row's own index, `stride` wide.
    fn modulate(
        &self,
        x: u64,
        table: (u64, u64),
        y: u64,
        (width, stride): (usize, usize),
    ) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.modulate_kernel)
                .arg(&x)
                .arg(&table.0)
                .arg(&table.1)
                .arg(&self.index.slice(..self.rows))
                .arg(&y)
                .arg(&i32::try_from(self.rows)?)
                .arg(&i32::try_from(width)?)
                .arg(&(stride as u64))
                .arg(&u32::try_from(self.rows)?)
                .launch(Self::row_launch(self.rows, width)?)?;
        }
        Ok(())
    }

    /// `x = bf16(x + bf16(gate * y))`: the gate's table row of a row is the one at the row's own
    /// index, `stride` wide.
    fn gated_add(&self, x: u64, y: u64, gate: u64, (width, stride): (usize, usize)) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.gated_add_kernel)
                .arg(&x)
                .arg(&y)
                .arg(&gate)
                .arg(&self.index.slice(..self.rows))
                .arg(&i32::try_from(self.rows)?)
                .arg(&i32::try_from(width)?)
                .arg(&(stride as u64))
                .arg(&u32::try_from(self.rows)?)
                .launch(Self::row_launch(self.rows, width)?)?;
        }
        Ok(())
    }

    /// A gate's tap: the slot's first `values` values go to the tape.
    #[cfg(test)]
    fn tap(&mut self, slot: fn(&Scratch) -> &CudaSlice<bf16>, values: usize) -> Result<()> {
        if self.taping {
            let offset = self.taped;
            self.taped += values;
            self.stream.memcpy_dtod(
                &slot(self.scratch).slice(..values),
                &mut self.tape.slice_mut(offset..offset + values),
            )?;
        }
        Ok(())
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

    fn site(&mut self, rows: usize) -> Result<Site<'_>> {
        let meta = self
            .metas
            .get(&rows)
            .with_context(|| format!("the norms' metadata of {rows} rows is not bound"))?
            .device_ptr(&self.stream)
            .0;
        Ok(Site {
            stream: &self.stream,
            common: &self.common,
            ops: &self.ops,
            unscale_kernel: &self.unscale_kernel,
            features_kernel: &self.features_kernel,
            silu_kernel: &self.silu_kernel,
            silu_mul_kernel: &self.silu_mul_kernel,
            modulate_kernel: &self.modulate_kernel,
            gated_add_kernel: &self.gated_add_kernel,
            blas: &self.blas,
            weights: &self.weights,
            pairs: &self.pairs,
            freqs: &self.freqs,
            ones: &self.ones,
            rows,
            meta,
            widest: self.widest,
            index: &self.index,
            scratch: &mut self.scratch,
            #[cfg(test)]
            taping: self.taping,
            #[cfg(test)]
            taped: 0,
            #[cfg(test)]
            tape: &mut self.tape,
        })
    }

    /// The four scalars' values of each row, as the head reads them: the time 0, the interval,
    /// 1, and `1 - 1 / guidance` of the row. A scalar's values of every row stand beside each
    /// other, the scalars in order.
    pub(in crate::backend::cuda) fn set_guidance(&mut self, guidance: &[f32]) -> Result<()> {
        ensure!(
            guidance.len() == self.rows,
            "the head takes a guidance a row of {} rows, not {}",
            self.rows,
            guidance.len()
        );
        ensure!(
            guidance
                .iter()
                .all(|value| value.is_finite() && *value > 0.0),
            "a head guidance is finite and above zero"
        );
        let values: Vec<bf16> = std::iter::repeat_n(bf16::from_f32(0.0), self.rows)
            .chain(std::iter::repeat_n(
                bf16::from_f32(self.interval_embed),
                self.rows,
            ))
            .chain(std::iter::repeat_n(bf16::from_f32(1.0), self.rows))
            .chain(
                guidance
                    .iter()
                    .map(|value| bf16::from_f32(1.0 - 1.0 / value)),
            )
            .collect();
        Ok(self.stream.memcpy_htod(&values, &mut self.scratch.values)?)
    }

    /// The head's input rows: the last step's final rows of the norm.
    pub(in crate::backend::cuda) fn set_hidden(&mut self, norm: &CudaView<'_, bf16>) -> Result<()> {
        ensure!(
            norm.len() == self.rows * self.hidden,
            "the head takes {} hidden values of {} rows, not {}",
            self.rows * self.hidden,
            self.rows,
            norm.len()
        );
        Ok(self
            .stream
            .memcpy_dtod(norm, &mut self.scratch.hidden_a.slice_mut(..norm.len()))?)
    }

    /// The head's noise going in: the slot a draw writes.
    pub(in crate::backend::cuda) fn noise_slot(&mut self) -> &mut CudaSlice<bf16> {
        &mut self.scratch.sample
    }

    /// The head's input rows: the decision reads them for the PAD and EOP cells.
    pub(in crate::backend::cuda) fn hidden_slot(&self) -> &CudaSlice<bf16> {
        &self.scratch.hidden_a
    }

    /// `scale_latents` of both streams' latents at `source`, in F32 with one rounding: `widest`
    /// rows a stream, the model's and then the user's, into `scaled`. A prefill span's latents.
    pub(in crate::backend::cuda) fn scale_span(&mut self, source: u64) -> Result<()> {
        let (bias, scale, latent, widest) = (
            self.latent_bias,
            self.latent_scale,
            self.latent_dim,
            self.widest,
        );
        let count = 2 * widest * latent;
        let target = at(&self.scratch.scaled, &self.stream, 0);
        unsafe {
            self.stream
                .launch_builder(&self.scale_half_kernel)
                .arg(&source)
                .arg(&bias)
                .arg(&scale)
                .arg(&target)
                .arg(&i64::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `scale_latents` of `rows` latents at `source` into the block of `block`'s stream, in F32
    /// with one rounding: `source` is BF16, or F32 when `float` is set.
    fn scale(&mut self, rows: usize, source: u64, block: usize, float: bool) -> Result<()> {
        let widest = self.widest;
        ensure!(
            rows > 0 && rows <= widest && block < 2,
            "a stream takes 1 to {widest} rows of the model's or the user's block, not {rows} of block {block}"
        );
        let (bias, scale, latent) = (self.latent_bias, self.latent_scale, self.latent_dim);
        let target = at(&self.scratch.scaled, &self.stream, block * widest * latent);
        let kernel = if float {
            &self.scale_kernel
        } else {
            &self.scale_half_kernel
        };
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(&source)
                .arg(&bias)
                .arg(&scale)
                .arg(&target)
                .arg(&i64::try_from(rows * latent)?)
                .launch(flat(rows * latent))?;
        }
        Ok(())
    }

    /// `scale_latents` of `rows` F32 latents at `source`: the publisher's model stream of a frame.
    pub(in crate::backend::cuda) fn scale_f32(
        &mut self,
        rows: usize,
        source: u64,
        block: usize,
    ) -> Result<()> {
        self.scale(rows, source, block, true)
    }

    /// `scale_latents` of `rows` BF16 latents at `source`: the publisher's user stream.
    pub(in crate::backend::cuda) fn scale_half(
        &mut self,
        rows: usize,
        source: u64,
        block: usize,
    ) -> Result<()> {
        self.scale(rows, source, block, false)
    }

    /// The two streams' masks of `rows` rows, a value a row: the model's, then the user's.
    pub(in crate::backend::cuda) fn set_masks(
        &mut self,
        model: &[i32],
        user: &[i32],
        rows: usize,
    ) -> Result<()> {
        let widest = self.widest;
        ensure!(
            model.len() == rows && user.len() == rows && rows <= widest,
            "the masks hold {} and {} values, not the {rows} rows of {widest}",
            model.len(),
            user.len()
        );
        self.stream
            .memcpy_htod(model, &mut self.masks.slice_mut(..rows))?;
        Ok(self
            .stream
            .memcpy_htod(user, &mut self.masks.slice_mut(widest..widest + rows))?)
    }

    /// `y = bf16(y * m)` over `[rows, width]` in place: the mask of `block`'s stream, 0 or 1 a
    /// row.
    pub(in crate::backend::cuda) fn mask(
        &mut self,
        y: u64,
        rows: usize,
        width: usize,
        block: usize,
    ) -> Result<()> {
        let first = block * self.widest;
        unsafe {
            self.stream
                .launch_builder(&self.mask_kernel)
                .arg(&y)
                .arg(&self.masks.slice(first..first + rows))
                .arg(&i64::try_from(rows)?)
                .arg(&i32::try_from(width)?)
                .launch(flat(rows * width))?;
        }
        Ok(())
    }

    /// Both projectors over the `rows` rows of `scaled`: `fc1`, the norm and `fc2`, the model's
    /// block and then the user's, into the two blocks of `out`, `widest` rows of `hidden` apart.
    pub(in crate::backend::cuda) fn project(&mut self, rows: usize, out: u64) -> Result<()> {
        let (hidden, latent, widest) = (self.hidden, self.latent_dim, self.widest);
        let site = self.site(rows)?;
        let stream = site.stream;
        let first = |slot: &CudaSlice<bf16>| at(slot, stream, 0);
        let block = |slot: &CudaSlice<bf16>, columns: usize| Batch {
            pointer: first(slot),
            rows,
            stride: (widest * columns) as u64,
            span: 2 * widest * columns,
        };
        site.gemm_projectors(
            &site.pairs.projector_fc1,
            &site.pairs.projector_fc1_bias,
            (hidden, latent),
            block(&site.scratch.scaled, latent),
            block(&site.scratch.hidden_a, hidden),
        )?;
        for projector in [Projector::Model, Projector::User] {
            let skip = projector.block() * widest * hidden;
            site.rms(
                at(&site.scratch.hidden_a, stream, skip),
                site.weight(&format!("{}.norm.weight", projector.name()))?,
                at(&site.scratch.hidden_b, stream, skip),
                hidden,
                RmsOptions {
                    mode: RmsMode::Unrounded,
                    eps: PROJECTOR_EPS,
                },
            )?;
        }
        site.gemm_projectors(
            &site.pairs.projector_fc2,
            &site.pairs.projector_fc2_bias,
            (hidden, hidden),
            block(&site.scratch.hidden_b, hidden),
            Batch {
                pointer: out,
                rows,
                stride: (widest * hidden) as u64,
                span: 2 * widest * hidden,
            },
        )
    }

    /// The head's last sample, in `sample_values`, unscaled in F32 into `unscaled_values`: the
    /// publisher's `x / latent_scale - latent_bias`.
    pub(in crate::backend::cuda) fn unscale_sample(&mut self) -> Result<()> {
        let (rows, latent, scale, bias) = (
            self.rows,
            self.latent_dim,
            self.latent_scale,
            self.latent_bias,
        );
        let site = self.site(rows)?;
        let stream = site.stream;
        let unscaled = site.scratch.unscaled.device_ptr(stream).0;
        site.unscale(
            at(&site.scratch.sample, stream, 0),
            unscaled,
            scale,
            bias,
            rows * latent,
        )
    }

    /// The last unscaled sample: the head's rows of `latent` F32 values.
    pub(in crate::backend::cuda) fn unscaled_values(&self) -> &CudaSlice<f32> {
        &self.scratch.unscaled
    }

    /// The head's last sample: the head's rows of `latent` values.
    #[cfg(test)]
    pub(crate) fn sample_values(&self) -> &CudaSlice<bf16> {
        &self.scratch.sample
    }

    /// A gate's force: the model's latents of the next position are `values`.
    #[cfg(test)]
    pub(crate) fn set_unscaled(&mut self, values: &[f32]) -> Result<()> {
        ensure!(
            values.len() == self.rows * self.latent_dim,
            "the unscaled latents take {} values of {} rows, not {}",
            self.latent_dim,
            self.rows,
            values.len()
        );
        Ok(self
            .stream
            .memcpy_htod(values, &mut self.scratch.unscaled)?)
    }

    /// The head over the rows its slots hold; the sample stays in its slot. The four scalar
    /// embeddings are one strided batch, their sums follow in the publisher's order; a layer's
    /// gate and up projections are one GEMM over their stacked weight.
    pub(in crate::backend::cuda) fn head(&mut self) -> Result<()> {
        let (rows, width, ffn, latent) = (self.rows, self.hidden, self.ffn, self.latent_dim);
        let (eps, layers) = (self.eps, self.layers);
        let scalars = SCALARS.len();
        #[cfg(test)]
        let mut site = self.site(rows)?;
        #[cfg(not(test))]
        let site = self.site(rows)?;
        let stream = site.stream;
        let first = |slot: &CudaSlice<bf16>| at(slot, stream, 0);
        let batch = |slot: &CudaSlice<bf16>, columns: usize| Batch {
            pointer: first(slot),
            rows,
            stride: (rows * columns) as u64,
            span: scalars * rows * columns,
        };
        site.gemm(
            site.weight("head.cond_proj.weight")?,
            (rows, width, width),
            first(&site.scratch.hidden_a),
            first(&site.scratch.cond),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.cond, rows * width)?;
        site.features(
            first(&site.scratch.values),
            first(&site.scratch.features),
            scalars * rows,
        )?;
        site.gemm_batched(
            &site.pairs.scalar_fc1,
            (scalars, width, SCALAR_FEATURES),
            batch(&site.scratch.features, SCALAR_FEATURES),
            batch(&site.scratch.embed_first, width),
        )?;
        site.silu(first(&site.scratch.embed_first), scalars * rows * width)?;
        site.gemm_batched(
            &site.pairs.scalar_fc2,
            (scalars, width, width),
            batch(&site.scratch.embed_first, width),
            batch(&site.scratch.embed, width),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.embed, scalars * rows * width)?;
        let cond = first(&site.scratch.cond);
        for scalar in 0..scalars {
            site.add(
                cond,
                at(&site.scratch.embed, stream, scalar * rows * width),
                rows * width,
            )?;
        }
        site.silu(cond, rows * width)?;
        site.gemm(
            site.weight("head.latent_proj.weight")?,
            (rows, width, latent),
            first(&site.scratch.sample),
            first(&site.scratch.x),
        )?;
        for layer in 0..layers {
            let name = format!("head.layers.{layer}");
            site.gemm(
                site.weight(&format!("{name}.ada.weight"))?,
                (rows, 3 * width, width),
                cond,
                first(&site.scratch.ada),
            )?;
            #[cfg(test)]
            site.tap(|scratch| &scratch.ada, rows * 3 * width)?;
            site.rms(
                first(&site.scratch.x),
                site.weight(&format!("{name}.norm.weight"))?,
                first(&site.scratch.normed),
                width,
                RmsOptions {
                    mode: RmsMode::Standard,
                    eps,
                },
            )?;
            let ada = first(&site.scratch.ada);
            site.modulate(
                first(&site.scratch.normed),
                (ada, ada + (width * size_of::<bf16>()) as u64),
                first(&site.scratch.modulated),
                (width, 3 * width),
            )?;
            #[cfg(test)]
            site.tap(|scratch| &scratch.modulated, rows * width)?;
            site.gemm(
                &site.pairs.gate_up[layer],
                (rows, 2 * ffn, width),
                first(&site.scratch.modulated),
                first(&site.scratch.gate_up),
            )?;
            for row in 0..rows {
                let stacked = at(&site.scratch.gate_up, stream, row * 2 * ffn);
                site.silu_mul(
                    stacked,
                    stacked + (ffn * size_of::<bf16>()) as u64,
                    at(&site.scratch.act, stream, row * ffn),
                    ffn,
                )?;
            }
            site.gemm(
                site.weight(&format!("{name}.ffn.down_proj.weight"))?,
                (rows, width, ffn),
                first(&site.scratch.act),
                first(&site.scratch.ffn),
            )?;
            #[cfg(test)]
            site.tap(|scratch| &scratch.ffn, rows * width)?;
            site.gated_add(
                first(&site.scratch.x),
                first(&site.scratch.ffn),
                ada + (2 * width * size_of::<bf16>()) as u64,
                (width, 3 * width),
            )?;
            #[cfg(test)]
            site.tap(|scratch| &scratch.x, rows * width)?;
        }
        site.gemm(
            site.weight("head.final.ada.weight")?,
            (rows, 2 * width, width),
            cond,
            first(&site.scratch.ada),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.ada, rows * 2 * width)?;
        site.rms(
            first(&site.scratch.x),
            site.ones,
            first(&site.scratch.normed),
            width,
            RmsOptions {
                mode: RmsMode::Standard,
                eps,
            },
        )?;
        let ada = first(&site.scratch.ada);
        site.modulate(
            first(&site.scratch.normed),
            (ada, ada + (width * size_of::<bf16>()) as u64),
            first(&site.scratch.modulated),
            (width, 2 * width),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.modulated, rows * width)?;
        site.gemm(
            site.weight("head.final.proj.weight")?,
            (rows, latent, width),
            first(&site.scratch.modulated),
            first(&site.scratch.velocity),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.velocity, rows * latent)?;
        // One step of the interval 1: `z = z + velocity`.
        site.add(
            first(&site.scratch.sample),
            first(&site.scratch.velocity),
            rows * latent,
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.sample, rows * latent)?;
        Ok(())
    }

    /// The head's taps of the last call, in the publisher's order: the condition, the four
    /// scalar embeddings, a layer's ada, modulated rows, FFN output and output, the final ada,
    /// its modulated rows, the velocity and the sample.
    #[cfg(test)]
    pub(crate) fn tape(&mut self) -> Result<Vec<Vec<bf16>>> {
        let (rows, width, latent) = (self.rows, self.hidden, self.latent_dim);
        let mut lengths = vec![rows * width];
        lengths.extend(std::iter::repeat_n(rows * width, SCALARS.len()));
        for _ in 0..self.layers {
            lengths.extend([rows * 3 * width, rows * width, rows * width, rows * width]);
        }
        lengths.extend([rows * 2 * width, rows * width, rows * latent, rows * latent]);
        let values = self.stream.clone_dtoh(&self.tape)?;
        ensure!(
            values.len() == lengths.iter().sum::<usize>(),
            "the tape holds {} values, not the head's {}",
            values.len(),
            lengths.iter().sum::<usize>()
        );
        let mut first = 0;
        Ok(lengths
            .into_iter()
            .map(|length| {
                let next = values[first..first + length].to_vec();
                first += length;
                next
            })
            .collect())
    }

    /// A gate's switch: the head's taps go to the tape.
    #[cfg(test)]
    pub(crate) fn tape_on(&mut self) {
        self.taping = true;
    }

    /// One projector over raw latents `[rows, latent]`, `rows` the largest count the projectors
    /// are bound for: the latents scaled in F32 and cast, `fc1`, the norm, `fc2`, and the output
    /// times the mask of its row (`bf16(y * mask)`, 0 or 1 a row) when a mask is given. The
    /// other projector runs over zeros and is not read.
    #[cfg(test)]
    pub fn stream(
        &mut self,
        projector: Projector,
        latents: &[f32],
        mask: Option<&[i32]>,
    ) -> Result<Vec<bf16>> {
        let (rows, hidden, latent) = (self.widest, self.hidden, self.latent_dim);
        ensure!(
            latents.len() == rows * latent,
            "a stream takes {} latents of {} rows, not {}",
            latent,
            rows,
            latents.len()
        );
        ensure!(
            mask.is_none_or(|mask| mask.len() == rows),
            "a stream's mask holds a value a row"
        );
        let (block, masked) = (projector.block(), mask.is_some());
        let masks: Vec<i32> = (0..2 * rows)
            .map(|index| match mask {
                Some(mask) if index / rows == block => mask[index % rows],
                _ => 0,
            })
            .collect();
        let source = self.scratch.latents.device_ptr(&self.stream).0;
        self.stream
            .memcpy_htod(latents, &mut self.scratch.latents)?;
        self.scale_f32(rows, source, block)?;
        self.stream.memcpy_htod(&masks, &mut self.masks)?;
        let (scaled, output) = (
            at(
                &self.scratch.scaled,
                &self.stream,
                block * self.widest * latent,
            ),
            at(&self.scratch.output, &self.stream, 0),
        );
        if self.mask_on_latents {
            self.mask(scaled, rows, latent, block)?;
        }
        self.project(rows, output)?;
        let rows_of = at(
            &self.scratch.output,
            &self.stream,
            block * self.widest * hidden,
        );
        let unmasked =
            self.stream.clone_dtoh(&self.scratch.output.slice(
                block * self.widest * hidden..block * self.widest * hidden + rows * hidden,
            ))?;
        if masked && !self.mask_on_latents {
            self.mask(rows_of, rows, hidden, block)?;
        }
        self.unmasked = unmasked;
        Ok(self.stream.clone_dtoh(
            &self
                .scratch
                .output
                .slice(block * self.widest * hidden..block * self.widest * hidden + rows * hidden),
        )?)
    }

    /// The rows of the last projection before the mask.
    #[cfg(test)]
    pub fn projector_output(&self) -> &[bf16] {
        &self.unmasked
    }

    /// The latents `normalized [rows, latent]` unscaled in F32, the publisher's form:
    /// `x / latent_scale - latent_bias`.
    #[cfg(test)]
    pub fn unscale(&mut self, normalized: &[bf16]) -> Result<Vec<f32>> {
        let (rows, latent) = (self.rows, self.latent_dim);
        ensure!(
            normalized.len() == rows * latent,
            "the unscale takes {} latents of {} rows, not {}",
            latent,
            rows,
            normalized.len()
        );
        let (scale, bias) = (self.latent_scale, self.latent_bias);
        self.stream
            .memcpy_htod(normalized, &mut self.scratch.sample)?;
        let site = self.site(rows)?;
        let unscaled = site.scratch.unscaled.device_ptr(site.stream).0;
        site.unscale(
            at(&site.scratch.sample, site.stream, 0),
            unscaled,
            scale,
            bias,
            rows * latent,
        )?;
        Ok(self.stream.clone_dtoh(&self.scratch.unscaled)?)
    }

    /// The head's sample over its rows: `hidden [rows, hidden]`, `noise [rows, latent]` and a
    /// guidance a row give the normalized latents. `taps` takes the rows of every stage in the
    /// publisher's order.
    #[cfg(test)]
    pub fn sample(
        &mut self,
        hidden: &[bf16],
        noise: &[bf16],
        guidance: &[f32],
        taps: Option<&mut Vec<Vec<bf16>>>,
    ) -> Result<Vec<bf16>> {
        ensure!(
            hidden.len() == self.rows * self.hidden && noise.len() == self.rows * self.latent_dim,
            "the head takes {} hidden and {} noise values of {} rows, not {} and {}",
            self.rows * self.hidden,
            self.rows * self.latent_dim,
            self.rows,
            hidden.len(),
            noise.len()
        );
        self.set_guidance(guidance)?;
        self.stream
            .memcpy_htod(hidden, &mut self.scratch.hidden_a.slice_mut(..hidden.len()))?;
        self.stream.memcpy_htod(noise, &mut self.scratch.sample)?;
        self.taping = taps.is_some();
        self.head()?;
        let sample = self.stream.clone_dtoh(&self.scratch.sample)?;
        if let Some(taps) = taps {
            *taps = self.tape()?;
        }
        Ok(sample)
    }

    /// A test's plant: the mask falls on the scaled latents, not on the projector's output.
    #[cfg(test)]
    pub fn plant_mask_on_latents(&mut self) {
        self.mask_on_latents = true;
    }

    /// A test's plant: the shift and the scale of one layer's ada change places.
    #[cfg(test)]
    pub fn swap_ada_thirds(&mut self, layer: usize) -> Result<()> {
        let weight = self
            .weights
            .get_mut(&format!("head.layers.{layer}.ada.weight"))
            .context("no ada of that layer")?;
        let stream = &self.stream;
        let mut rows: Vec<bf16> = stream.clone_dtoh(weight)?;
        let third = rows.len() / 3;
        for index in 0..third {
            rows.swap(index, index + third);
        }
        Ok(stream.memcpy_htod(&rows, weight)?)
    }
}
