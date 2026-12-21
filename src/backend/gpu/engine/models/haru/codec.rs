//! Haru's codec: the two causal convolution stacks of `crate::haru::CodecConfig`, with rows as
//! positions and columns as channels, in the published BF16.

mod load;
mod run;

use self::run::{CodecOps, Input, run, stack_rows};
use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::backend::gpu::{DevicePtr, PushKernelArg};
use crate::models::haru::CodecModule;
use crate::models::haru::HaruConfig;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView, CudaViewMut};
use half::bf16;
use safetensors::Dtype;
use std::path::Path;
use std::sync::Arc;

/// The publisher adds a Conv1d's or a Linear's bias before the BF16 output round.
pub(in crate::backend::gpu) const BIAS_MODE: LinearBiasMode = LinearBiasMode::BeforeOutputRound;

/// Rows `[rows, channels]` of a stack's slot `buffer`, from element `first`.
#[derive(Clone, Copy, Debug)]
struct Rows {
    buffer: usize,
    first: usize,
    rows: usize,
    channels: usize,
}

impl Rows {
    /// The first address of the rows, in bytes.
    fn pointer(&self, stack: &Stack, stream: &Arc<CudaStream>) -> u64 {
        stack.slots[self.buffer].device_ptr(stream).0 + (self.first * size_of::<bf16>()) as u64
    }

    /// The rows as a `[rows, 1, channels]` tensor.
    fn tensor(&self, stack: &Stack, stream: &Arc<CudaStream>) -> Result<Tensor<bf16, 3>> {
        let extent = (self.rows * self.channels * size_of::<bf16>()) as u64;
        unsafe {
            Tensor::new(
                self.pointer(stack, stream),
                [self.rows as u32, 1, self.channels as u32],
                [self.channels as u64, self.channels as u64, 1],
                extent,
            )
        }
    }

    /// The rows as a `[rows, columns]` matrix over their first `columns` channels.
    fn matrix(
        &self,
        stack: &Stack,
        stream: &Arc<CudaStream>,
        columns: usize,
    ) -> Result<Tensor<bf16, 2>> {
        ensure!(
            columns <= self.channels,
            "a matrix of {columns} columns over rows of {} channels",
            self.channels
        );
        let extent = (self.rows * columns * size_of::<bf16>()) as u64;
        unsafe {
            Tensor::new(
                self.pointer(stack, stream),
                [self.rows as u32, columns as u32],
                [columns as u64, 1],
                extent,
            )
        }
    }

    fn read(&self, stack: &Stack, stream: &Arc<CudaStream>) -> Result<Vec<bf16>> {
        let end = self.first + self.rows * self.channels;
        Ok(stream.clone_dtoh(&stack.slots[self.buffer].slice(self.first..end))?)
    }

    /// Copies the rows into `out` on the device.
    fn write(
        &self,
        stack: &Stack,
        stream: &Arc<CudaStream>,
        out: &mut CudaViewMut<bf16>,
    ) -> Result<()> {
        let end = self.first + self.rows * self.channels;
        ensure!(
            out.len() == self.rows * self.channels,
            "the codec's output holds {} values, not {}",
            out.len(),
            self.rows * self.channels
        );
        Ok(stream.memcpy_dtod(
            &stack.slots[self.buffer].slice(self.first..end),
            &mut out.slice_mut(..),
        )?)
    }
}

/// A block module's published weights on the device.
struct BlockWeights {
    norm: CudaSlice<bf16>,
    conv_weight: CudaSlice<bf16>,
    conv_bias: CudaSlice<bf16>,
    gamma: CudaSlice<bf16>,
    ffn_norm: CudaSlice<bf16>,
    fc1_weight: CudaSlice<bf16>,
    fc1_bias: CudaSlice<bf16>,
    fc2_weight: CudaSlice<bf16>,
    fc2_bias: CudaSlice<bf16>,
    ffn_gamma: CudaSlice<bf16>,
}

/// One module's published weights on the device.
enum Weights {
    Conv {
        weight: CudaSlice<bf16>,
        bias: CudaSlice<bf16>,
    },
    Transpose {
        weight: CudaSlice<bf16>,
        bias: CudaSlice<bf16>,
    },
    Block(Box<BlockWeights>),
}

/// One module's slots, for calls of the row counts the stack is bound for.
enum Buffers {
    /// A convolution reads `context + rows * stride` input rows, its state first.
    Conv {
        input: usize,
        state: usize,
        columns: usize,
        out: usize,
    },
    /// A transposed convolution reads and replaces its overlap state in a call.
    Transpose { out: usize, state: usize },
    /// A block updates its input rows in place; its depthwise convolution reads `context + rows`
    /// rows.
    Block {
        conv_input: usize,
        state: usize,
        mixed: usize,
        ffn_normed: usize,
        wide: usize,
        ffn: usize,
    },
}

/// One stack of the codec: its modules, their weights and their slots.
struct Stack {
    modules: Vec<CodecModule>,
    weights: Vec<Weights>,
    buffers: Vec<Buffers>,
    slots: Vec<CudaSlice<bf16>>,
    /// The rows' metadata for the norms, one a block.
    metas: Vec<Option<CudaSlice<i32>>>,
    /// Where each convolution and transposed convolution writes its output rows.
    writes: Vec<Option<Rows>>,
    /// The rows a call leaves after each module, in the modules' order.
    rows: Vec<usize>,
    traced: bool,
    /// The output rows of the modules of the last call, in order, when `traced`.
    outputs: Vec<Vec<bf16>>,
}

/// The published BF16 tensors of the checkpoint in `dir`, on the device, each checked against
/// its shape.
pub(in crate::backend::gpu) fn upload(
    dir: &Path,
    stream: &Arc<CudaStream>,
    tensors: &[(String, Vec<usize>)],
) -> Result<Vec<CudaSlice<bf16>>> {
    let singles: Vec<Vec<(String, Vec<usize>)>> =
        tensors.iter().map(|tensor| vec![tensor.clone()]).collect();
    upload_groups(dir, stream, &singles)
}

/// The published BF16 tensors of the checkpoint in `dir`, on the device, each checked against
/// its shape: the tensors of a group beside each other in one allocation, in the group's order.
pub(in crate::backend::gpu) fn upload_groups(
    dir: &Path,
    stream: &Arc<CudaStream>,
    groups: &[Vec<(String, Vec<usize>)>],
) -> Result<Vec<CudaSlice<bf16>>> {
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(dir)?;
    mapped.typed_headers()?;
    groups
        .iter()
        .map(|group| {
            let values: Vec<Vec<bf16>> = group
                .iter()
                .map(|(name, shape)| {
                    let shard = mapped
                        .index
                        .weight_map
                        .get(name)
                        .with_context(|| format!("codec tensor {name} is absent"))?;
                    let tensor = mapped.tensor_in_shard(shard, name)?;
                    ensure!(
                        tensor.dtype() == Dtype::BF16 && tensor.shape() == shape.as_slice(),
                        "codec tensor {name} is not BF16 of shape {shape:?}"
                    );
                    Ok(tensor
                        .data()
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|pair| bf16::from_bits(u16::from_le_bytes(*pair)))
                        .collect())
                })
                .collect::<Result<_>>()?;
            let mut slot = stream.alloc_zeros::<bf16>(values.iter().map(Vec::len).sum())?;
            let mut first = 0usize;
            for value in &values {
                stream.memcpy_htod(value, &mut slot.slice_mut(first..first + value.len()))?;
                first += value.len();
            }
            Ok(slot)
        })
        .collect()
}

/// A `[rows, columns]` matrix over a row-major tensor of that shape.
pub(in crate::backend::gpu) fn matrix(
    values: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    rows: usize,
    columns: usize,
) -> Result<Tensor<bf16, 2>> {
    ensure!(values.len() == rows * columns, "codec matrix extent");
    unsafe {
        Tensor::new(
            values.device_ptr(stream).0,
            [rows as u32, columns as u32],
            [columns as u64, 1],
            (rows * columns * size_of::<bf16>()) as u64,
        )
    }
}

pub(in crate::backend::gpu) fn vector(
    values: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    length: usize,
) -> Result<Tensor<bf16, 1>> {
    ensure!(values.len() == length, "codec vector extent");
    unsafe {
        Tensor::new(
            values.device_ptr(stream).0,
            [length as u32],
            [1],
            (length * size_of::<bf16>()) as u64,
        )
    }
}

/// Copies `values` elements of slot `from`, from element `from_first`, into slot `to` from
/// element `to_first`.
fn copy(
    slots: &mut [CudaSlice<bf16>],
    stream: &Arc<CudaStream>,
    from: usize,
    from_first: usize,
    to: usize,
    to_first: usize,
    values: usize,
) -> Result<()> {
    ensure!(from != to, "a codec copy needs two slots");
    let (source, target) = if from < to {
        let (left, right) = slots.split_at_mut(to);
        (&left[from], &mut right[0])
    } else {
        let (left, right) = slots.split_at_mut(from);
        (&right[0], &mut left[to])
    };
    Ok(stream.memcpy_dtod(
        &source.slice(from_first..from_first + values),
        &mut target.slice_mut(to_first..to_first + values),
    )?)
}

/// Haru's codec on the device, bound for calls that encode `samples` samples.
pub struct HaruCodec {
    ops: CodecOps,
    blas: Blas,
    encoder: Stack,
    decoder: Stack,
    samples: usize,
    latent_dim: usize,
    /// `latent_std / 0.8`: the factor the sample's scale multiplies its noise by.
    factor: f32,
}

impl HaruCodec {
    /// The codec of `config` from `dir` over `blas`: its encoder is bound for a call of
    /// `samples` samples and its decoder for the frames those samples make.
    pub fn load(
        dir: &Path,
        config: &HaruConfig,
        device: &Device,
        mut blas: Blas,
        samples: usize,
    ) -> Result<Self> {
        ensure!(samples > 0, "a codec call holds at least one sample");
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "the Haru codec is published in BF16, which this device does not store"
        );
        let stream = device.stream.clone();
        let common = CommonOpsRef::new(&device.ctx)?;
        let module = cubin::module(&device.ctx, "q38_common")?;
        let depthwise = module.load_function("causal_depthwise_rows_bf16")?;
        let im2col = module.load_function("conv_im2col_strided_bf16")?;
        let transpose = module.load_function("conv_transpose_overlap_bf16")?;
        let sample = module.load_function("haru_codec_sample_bf16")?;
        let gated_add = cubin::module(&device.ctx, "modulate")?.load_function("row_gated_add")?;
        let latent_dim = usize::try_from(config.latent_dim)?;
        let frame_samples = usize::try_from(config.codec.frame_samples())?;
        let encoder_modules = config.codec.encoder_modules(config.latent_dim);
        let decoder_modules = config.codec.decoder_modules(config.latent_dim);
        let encoder_rows = stack_rows(&encoder_modules, samples);
        let decoder_rows = stack_rows(&decoder_modules, samples.div_ceil(frame_samples));
        let widest = encoder_rows
            .iter()
            .chain(&decoder_rows)
            .copied()
            .max()
            .context("a codec stack without modules")?;
        let index = stream.alloc_zeros::<u32>(widest)?;
        let encoder = Stack::load(dir, &stream, &mut blas, encoder_modules, &encoder_rows)?;
        let decoder = Stack::load(dir, &stream, &mut blas, decoder_modules, &decoder_rows)?;
        Ok(Self {
            ops: CodecOps {
                stream,
                common,
                depthwise,
                im2col,
                transpose,
                gated_add,
                sample,
                index,
                eps: config.codec.norm_eps,
            },
            blas,
            encoder,
            decoder,
            samples,
            latent_dim,
            factor: (config.codec.latent_std / 0.8) as f32,
        })
    }

    /// Encodes `audio`: the `samples` samples the codec is bound for, F32 and cast to BF16 once.
    /// Returns the latent means, the frames of the clip a row of `latent_dim`.
    #[cfg(test)]
    pub fn encode(&mut self, audio: &[f32]) -> Result<Vec<bf16>> {
        let values = self.halves(audio)?;
        let rows = run(
            &self.ops,
            &mut self.blas,
            &mut self.encoder,
            Input::Host(&values),
            None,
        )?;
        rows.read(&self.encoder, &self.ops.stream)
    }

    /// Encodes `audio` into `mean`, the frames of the clip a row of `latent_dim`, on the device.
    pub fn encode_into(&mut self, audio: &[f32], mean: &mut CudaViewMut<bf16>) -> Result<()> {
        let values = self.halves(audio)?;
        let rows = run(
            &self.ops,
            &mut self.blas,
            &mut self.encoder,
            Input::Host(&values),
            None,
        )?;
        rows.write(&self.encoder, &self.ops.stream, mean)
    }

    /// Encodes the partial last frame of a clip (`1 .. samples` samples) into `mean`: every
    /// module zeroes the rows beyond `audio`'s samples so strided convolutions see the publisher's
    /// zero-padded tail, not the previous module's bias over padded rows.
    pub fn encode_tail_into(&mut self, audio: &[f32], mean: &mut CudaViewMut<bf16>) -> Result<()> {
        ensure!(
            !audio.is_empty() && audio.len() < self.samples,
            "a clip's tail holds 1..{} samples, not {}",
            self.samples,
            audio.len()
        );
        let mut values = vec![bf16::ZERO; self.samples];
        for (target, value) in values.iter_mut().zip(audio) {
            *target = bf16::from_f32(*value);
        }
        let rows = run(
            &self.ops,
            &mut self.blas,
            &mut self.encoder,
            Input::Host(&values),
            Some(audio.len()),
        )?;
        rows.write(&self.encoder, &self.ops.stream, mean)
    }

    /// Encodes the resident `audio`, the `samples` samples the codec is bound for as BF16, into
    /// `mean`: the encoder's whole path on the device.
    pub fn encode_device(
        &mut self,
        audio: &CudaView<'_, bf16>,
        mean: &mut CudaViewMut<bf16>,
    ) -> Result<()> {
        ensure!(
            audio.len() == self.samples,
            "the encoder is bound for {} samples, not {}",
            self.samples,
            audio.len()
        );
        let rows = run(
            &self.ops,
            &mut self.blas,
            &mut self.encoder,
            Input::Device(audio),
            None,
        )?;
        rows.write(&self.encoder, &self.ops.stream, mean)
    }

    /// `audio` cast to BF16 once: the `samples` samples the codec is bound for.
    fn halves(&self, audio: &[f32]) -> Result<Vec<bf16>> {
        ensure!(
            audio.len() == self.samples,
            "the encoder is bound for {} samples, not {}",
            self.samples,
            audio.len()
        );
        Ok(audio.iter().map(|value| bf16::from_f32(*value)).collect())
    }

    /// Decodes `latents`: the frames of the clip a row of `latent_dim`. Returns the audio, the
    /// clip's samples as rows of one channel.
    #[cfg(test)]
    pub fn decode(&mut self, latents: &[bf16]) -> Result<Vec<bf16>> {
        self.check_latents(latents.len())?;
        let rows = run(
            &self.ops,
            &mut self.blas,
            &mut self.decoder,
            Input::Host(latents),
            None,
        )?;
        rows.read(&self.decoder, &self.ops.stream)
    }

    /// Decodes the resident `latents` into `audio`, the clip's samples as rows of one channel,
    /// both on the device.
    pub fn decode_into(
        &mut self,
        latents: &CudaView<'_, bf16>,
        audio: &mut CudaViewMut<bf16>,
    ) -> Result<()> {
        self.check_latents(latents.len())?;
        let rows = run(
            &self.ops,
            &mut self.blas,
            &mut self.decoder,
            Input::Device(latents),
            None,
        )?;
        rows.write(&self.decoder, &self.ops.stream, audio)
    }

    fn check_latents(&self, count: usize) -> Result<()> {
        let frames = self.decoder.rows[0];
        ensure!(
            count == frames * self.latent_dim,
            "the decoder is bound for {} frames of {} latents, not {} values",
            frames,
            self.latent_dim,
            count
        );
        Ok(())
    }

    /// The publisher's sample on the device: `out` takes
    /// `mean + scale * (latent_std / 0.8) * noise` over the resident `mean [rows, latent]`,
    /// `noise` of the same shape and the one value of `scale`, three roundings in BF16.
    pub fn sample_into(
        &mut self,
        mean: &CudaView<'_, bf16>,
        scale: &CudaView<'_, bf16>,
        noise: &CudaView<'_, bf16>,
        out: &mut CudaViewMut<bf16>,
    ) -> Result<()> {
        let count = mean.len();
        ensure!(
            count > 0
                && count == noise.len()
                && count == out.len()
                && scale.len() == 1
                && count.is_multiple_of(self.latent_dim),
            "a sample takes one noise and one output value a mean of {} latents and one scale, not {}, {} and {}",
            self.latent_dim,
            count,
            noise.len(),
            scale.len()
        );
        unsafe {
            self.ops
                .stream
                .launch_builder(&self.ops.sample)
                .arg(mean)
                .arg(scale)
                .arg(&self.factor)
                .arg(noise)
                .arg(&mut *out)
                .arg(&i64::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// Zeros every state both stacks carry from a call to the next: the codec of a new conversation.
    pub fn reset(&mut self) -> Result<()> {
        let stream = self.ops.stream.clone();
        for stack in [&mut self.encoder, &mut self.decoder] {
            let states = stack
                .buffers
                .iter()
                .flat_map(|buffer| match buffer {
                    Buffers::Conv { state, .. }
                    | Buffers::Block { state, .. }
                    | Buffers::Transpose { state, .. } => vec![*state],
                })
                .collect::<Vec<_>>();
            for slot in states {
                stream.memset_zeros(&mut stack.slots[slot])?;
            }
        }
        Ok(())
    }

    /// Whether the modules' output rows of the calls to come are kept.
    #[cfg(test)]
    pub fn trace_modules(&mut self, traced: bool) {
        self.encoder.traced = traced;
        self.decoder.traced = traced;
    }

    /// The modules' output rows of the encoder's last call, in the modules' order.
    #[cfg(test)]
    pub fn encoder_outputs(&self) -> &[Vec<bf16>] {
        &self.encoder.outputs
    }

    /// The modules' output rows of the decoder's last call, in the modules' order.
    #[cfg(test)]
    pub fn decoder_outputs(&self) -> &[Vec<bf16>] {
        &self.decoder.outputs
    }

    /// The encoder's states after its last call, in the modules' order: a convolution's and a
    /// block's are the last rows of their input, a transposed convolution's the overlap rows of
    /// its output.
    #[cfg(test)]
    pub fn encoder_states(&self) -> Result<Vec<Vec<bf16>>> {
        self.states(true)
    }

    /// The decoder's states after its last call, in the modules' order.
    #[cfg(test)]
    pub fn decoder_states(&self) -> Result<Vec<Vec<bf16>>> {
        self.states(false)
    }

    /// Zeros the overlap state of the decoder's `index`-th transposed convolution: a gate's plant.
    #[cfg(test)]
    pub fn zero_overlap(&mut self, index: usize) -> Result<()> {
        let slot = self
            .decoder
            .buffers
            .iter()
            .filter_map(|buffer| match buffer {
                Buffers::Transpose { state, .. } => Some(*state),
                _ => None,
            })
            .nth(index)
            .with_context(|| format!("the decoder's transposed convolution {index}"))?;
        self.ops
            .stream
            .memset_zeros(&mut self.decoder.slots[slot])?;
        Ok(())
    }

    #[cfg(test)]
    fn states(&self, encoder: bool) -> Result<Vec<Vec<bf16>>> {
        let stack = if encoder {
            &self.encoder
        } else {
            &self.decoder
        };
        stack
            .buffers
            .iter()
            .zip(&stack.modules)
            .map(|(buffer, module)| {
                let (slot, rows, channels) = match buffer {
                    Buffers::Conv { state, .. } => (*state, module.context, module.channels.0),
                    Buffers::Transpose { state, .. } => (*state, module.stride, module.channels.1),
                    Buffers::Block { state, .. } => (*state, module.context, module.channels.1),
                };
                let end = rows as usize * channels as usize;
                Ok(self
                    .ops
                    .stream
                    .clone_dtoh(&stack.slots[slot].slice(..end))?)
            })
            .collect()
    }

    /// Rolls the taps of one block's depthwise kernel by one in device memory: a test's plant.
    #[cfg(test)]
    pub fn roll_depthwise(&mut self, encoder: bool, block: usize) -> Result<()> {
        let stack = if encoder {
            &mut self.encoder
        } else {
            &mut self.decoder
        };
        let Some(Weights::Block(weights)) = stack.weights.get_mut(block) else {
            anyhow::bail!("module {block} of the stack is not a block");
        };
        let conv_weight = &mut weights.conv_weight;
        let stream = &self.ops.stream;
        let mut taps: Vec<bf16> = stream.clone_dtoh(conv_weight)?;
        for channel in taps.as_chunks_mut::<7>().0 {
            channel.rotate_right(1);
        }
        stream.memcpy_htod(&taps, conv_weight)?;
        Ok(())
    }
}
