//! Haru's audio projectors and MeanFlow head on the device, in the published BF16.

use super::Device;
use super::blas::Blas;
use super::contracts::{RowDomain, SeqRef, Tensor, TensorMut};
use super::cubin;
use super::haru_codec::{BIAS_MODE, matrix, upload, vector};
use super::ops::{CommonOpsRef, Ops, RmsMode, RmsOptions, flat};
use crate::backend::gpu::{CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use crate::haru::{HaruConfig, SCALAR_FEATURES, scalar_frequencies};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use half::bf16;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// The epsilon of the publisher's projector norm.
const PROJECTOR_EPS: f32 = 1e-6;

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

/// The rows of one call, a device slot each.
struct Scratch {
    latents: CudaSlice<f32>,
    scaled: CudaSlice<bf16>,
    hidden_a: CudaSlice<bf16>,
    hidden_b: CudaSlice<bf16>,
    output: CudaSlice<bf16>,
    cond: CudaSlice<bf16>,
    embed: CudaSlice<bf16>,
    features: CudaSlice<bf16>,
    x: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    modulated: CudaSlice<bf16>,
    ada: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    ffn: CudaSlice<bf16>,
    velocity: CudaSlice<bf16>,
    sample: CudaSlice<bf16>,
    values: CudaSlice<bf16>,
    unscaled: CudaSlice<f32>,
}

impl Scratch {
    fn new(
        stream: &Arc<CudaStream>,
        rows: usize,
        hidden: usize,
        ffn: usize,
        latent: usize,
    ) -> Result<Self> {
        let slot = |columns: usize| stream.alloc_zeros::<bf16>(columns * rows);
        Ok(Self {
            latents: stream.alloc_zeros::<f32>(latent * rows)?,
            scaled: slot(latent)?,
            hidden_a: slot(hidden)?,
            hidden_b: slot(hidden)?,
            output: slot(hidden)?,
            cond: slot(hidden)?,
            embed: slot(hidden)?,
            features: slot(SCALAR_FEATURES)?,
            x: slot(hidden)?,
            normed: slot(hidden)?,
            modulated: slot(hidden)?,
            ada: slot(3 * hidden)?,
            gate: slot(ffn)?,
            up: slot(ffn)?,
            act: slot(ffn)?,
            ffn: slot(hidden)?,
            velocity: slot(latent)?,
            sample: slot(latent)?,
            values: slot(1)?,
            unscaled: stream.alloc_zeros::<f32>(latent * rows)?,
        })
    }
}

/// The device pieces one call uses: the stream, the kernels, the plans, the weights and the rows.
struct Site<'a> {
    stream: &'a Arc<CudaStream>,
    common: &'a CommonOpsRef,
    ops: &'a Ops,
    scale_kernel: &'a CudaFunction,
    unscale_kernel: &'a CudaFunction,
    mask_kernel: &'a CudaFunction,
    features_kernel: &'a CudaFunction,
    silu_kernel: &'a CudaFunction,
    silu_mul_kernel: &'a CudaFunction,
    modulate_kernel: &'a CudaFunction,
    gated_add_kernel: &'a CudaFunction,
    blas: &'a Blas,
    weights: &'a BTreeMap<String, CudaSlice<bf16>>,
    freqs: &'a CudaSlice<f32>,
    ones: &'a CudaSlice<bf16>,
    /// The rows' metadata, as an address.
    meta: u64,
    /// The rows' own indices: each row is its entry in the ada tables.
    index: &'a CudaSlice<u32>,
    /// The mask of the rows.
    masks: &'a CudaSlice<i32>,
    scratch: &'a mut Scratch,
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

    /// `y = x W^T + bias`: the bias before the BF16 output round.
    fn gemm_biased(
        &self,
        weight: &CudaSlice<bf16>,
        bias: &CudaSlice<bf16>,
        shape: (usize, usize, usize),
        x: u64,
        y: u64,
    ) -> Result<()> {
        let (rows, output, input) = shape;
        self.blas.linear_biased(
            matrix(weight, self.stream, output, input)?,
            vector(bias, self.stream, output)?,
            matrix_at(x, rows, input)?,
            &mut TensorMut(matrix_at(y, rows, output)?),
            BIAS_MODE,
        )
    }

    /// The RMS norm of `x [rows, width]` into `y`.
    fn rms(
        &self,
        x: u64,
        weight: &CudaSlice<bf16>,
        y: u64,
        rows: usize,
        width: usize,
        options: RmsOptions,
    ) -> Result<()> {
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

    /// `y = bf16(y * m)` over `[rows, width]` in place: the mask of a row is 0 or 1.
    fn mask(&self, y: u64, rows: usize, width: usize) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.mask_kernel)
                .arg(&y)
                .arg(&self.masks.slice(..rows))
                .arg(&i64::try_from(rows)?)
                .arg(&i32::try_from(width)?)
                .launch(flat(rows * width))?;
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

    /// `y = bf16(bf16(x * bf16(1 + scale)) + shift)`: the table row of a row is the one at the
    /// row's own index, `stride` wide.
    fn modulate(
        &self,
        x: u64,
        table: (u64, u64),
        y: u64,
        rows: usize,
        (width, stride): (usize, usize),
    ) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.modulate_kernel)
                .arg(&x)
                .arg(&table.0)
                .arg(&table.1)
                .arg(&self.index.slice(..rows))
                .arg(&y)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(width)?)
                .arg(&(stride as u64))
                .arg(&u32::try_from(rows)?)
                .launch(Self::row_launch(rows, width)?)?;
        }
        Ok(())
    }

    /// `x = bf16(x + bf16(gate * y))`: the gate's table row of a row is the one at the row's own
    /// index, `stride` wide.
    fn gated_add(
        &self,
        x: u64,
        y: u64,
        gate: u64,
        rows: usize,
        (width, stride): (usize, usize),
    ) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.gated_add_kernel)
                .arg(&x)
                .arg(&y)
                .arg(&gate)
                .arg(&self.index.slice(..rows))
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(width)?)
                .arg(&(stride as u64))
                .arg(&u32::try_from(rows)?)
                .launch(Self::row_launch(rows, width)?)?;
        }
        Ok(())
    }
}

/// A scalar's embedding, the publisher's form: the features of the value of each row, `fc1`,
/// SiLU and `fc2`. `slots` are the addresses of the features, of the first layer's output and
/// of the embedding.
fn scalar_embed(
    site: &Site<'_>,
    embed: &str,
    value: u64,
    slots: (u64, u64, u64),
    (rows, hidden): (usize, usize),
) -> Result<()> {
    let (features, first, out) = slots;
    unsafe {
        site.stream
            .launch_builder(site.features_kernel)
            .arg(&value)
            .arg(site.freqs)
            .arg(&features)
            .arg(&i64::try_from(rows)?)
            .launch(flat(rows * SCALAR_FEATURES))?;
    }
    site.gemm(
        site.weight(&format!("head.{embed}.fc1.weight"))?,
        (rows, hidden, SCALAR_FEATURES),
        features,
        first,
    )?;
    site.silu(first, rows * hidden)?;
    site.gemm(
        site.weight(&format!("head.{embed}.fc2.weight"))?,
        (rows, hidden, hidden),
        first,
        out,
    )
}

/// Haru's two audio projectors and its head on the device, bound for calls of `rows` rows.
pub struct HaruAudio {
    stream: Arc<CudaStream>,
    common: CommonOpsRef,
    ops: Ops,
    scale_kernel: CudaFunction,
    unscale_kernel: CudaFunction,
    mask_kernel: CudaFunction,
    features_kernel: CudaFunction,
    silu_kernel: CudaFunction,
    silu_mul_kernel: CudaFunction,
    modulate_kernel: CudaFunction,
    gated_add_kernel: CudaFunction,
    blas: Blas,
    weights: BTreeMap<String, CudaSlice<bf16>>,
    freqs: CudaSlice<f32>,
    /// `hidden` ones: the final norm has no weight.
    ones: CudaSlice<bf16>,
    /// The rows' metadata for the norms.
    meta: CudaSlice<i32>,
    /// The mask of the rows.
    masks: CudaSlice<i32>,
    /// The rows' own indices: each row is its entry in the ada tables.
    index: CudaSlice<u32>,
    scratch: Scratch,
    /// The last projection's output rows before the mask.
    unmasked: Vec<bf16>,
    rows: usize,
    hidden: usize,
    ffn: usize,
    latent_dim: usize,
    layers: usize,
    latent_scale: f32,
    latent_bias: f32,
    interval_embed: f32,
    eps: f32,
    #[cfg(test)]
    mask_on_latents: bool,
}

impl HaruAudio {
    /// The projectors and the head of `config` from `dir` over `blas`: their GEMM plans are
    /// bound for calls of `rows` rows.
    pub fn load(
        dir: &Path,
        config: &HaruConfig,
        device: &Device,
        mut blas: Blas,
        rows: usize,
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
        let weights: BTreeMap<String, CudaSlice<bf16>> = tensors
            .iter()
            .map(|(name, _)| name.clone())
            .zip(upload(dir, &stream, &tensors)?)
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
        let rows32 = u32::try_from(rows)?;
        let hidden32 = u32::try_from(hidden)?;
        for projector in [Projector::Model, Projector::User] {
            let name = projector.name();
            blas.prepare_biased(
                rows32,
                hidden32,
                u32::try_from(latent_dim)?,
                vector(
                    weights
                        .get(&format!("{name}.fc1.bias"))
                        .context("the projector's first bias")?,
                    &stream,
                    hidden,
                )?,
                BIAS_MODE,
            )?;
            blas.prepare_biased(
                rows32,
                hidden32,
                hidden32,
                vector(
                    weights
                        .get(&format!("{name}.fc2.bias"))
                        .context("the projector's second bias")?,
                    &stream,
                    hidden,
                )?,
                BIAS_MODE,
            )?;
        }
        for (output, input) in [
            (hidden, hidden),
            (hidden, latent_dim),
            (hidden, SCALAR_FEATURES),
            (3 * hidden, hidden),
            (ffn, hidden),
            (hidden, ffn),
            (2 * hidden, hidden),
            (latent_dim, hidden),
        ] {
            blas.prepare_fixed(rows32, u32::try_from(output)?, u32::try_from(input)?)?;
        }
        let freqs = stream.clone_htod(&scalar_frequencies())?;
        let ones = stream.clone_htod(&vec![bf16::from_f32(1.0); hidden])?;
        let index = stream.clone_htod(&(0..u32::try_from(rows)?).collect::<Vec<_>>())?;
        let meta = crate::op_contract::SequenceMeta {
            prefix: 0,
            valid_rows: i32::try_from(rows)?,
            key_count: i32::try_from(rows)?,
            capacity: i32::try_from(rows)?,
            causal: 1,
            reserved: [0; 3],
        };
        let meta = stream.clone_htod(&[
            meta.prefix,
            meta.valid_rows,
            meta.key_count,
            meta.capacity,
            meta.causal,
            0,
            0,
            0,
        ])?;
        let masks = stream.alloc_zeros::<i32>(rows)?;
        let scratch = Scratch::new(&stream, rows, hidden, ffn, latent_dim)?;
        Ok(Self {
            stream,
            common,
            ops,
            scale_kernel,
            unscale_kernel,
            mask_kernel,
            features_kernel,
            silu_kernel,
            silu_mul_kernel,
            modulate_kernel,
            gated_add_kernel,
            blas,
            weights,
            freqs,
            ones,
            meta,
            masks,
            index,
            scratch,
            unmasked: Vec::new(),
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
        })
    }

    fn site(&mut self) -> Site<'_> {
        Site {
            stream: &self.stream,
            common: &self.common,
            ops: &self.ops,
            scale_kernel: &self.scale_kernel,
            unscale_kernel: &self.unscale_kernel,
            mask_kernel: &self.mask_kernel,
            features_kernel: &self.features_kernel,
            silu_kernel: &self.silu_kernel,
            silu_mul_kernel: &self.silu_mul_kernel,
            modulate_kernel: &self.modulate_kernel,
            gated_add_kernel: &self.gated_add_kernel,
            blas: &self.blas,
            weights: &self.weights,
            freqs: &self.freqs,
            ones: &self.ones,
            meta: self.meta.device_ptr(&self.stream).0,
            index: &self.index,
            masks: &self.masks,
            scratch: &mut self.scratch,
        }
    }

    /// One projector over raw latents `[rows, latent]`: the latents scaled in F32 and cast,
    /// `fc1`, the norm, `fc2`, and the output times the mask of its row (`bf16(y * mask)`, 0 or 1
    /// a row) when a mask is given.
    pub fn stream(
        &mut self,
        projector: Projector,
        latents: &[f32],
        mask: Option<&[i32]>,
    ) -> Result<Vec<bf16>> {
        let (rows, hidden, latent) = (self.rows, self.hidden, self.latent_dim);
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
        #[cfg(test)]
        let mask_on_latents = self.mask_on_latents;
        #[cfg(not(test))]
        let mask_on_latents = false;
        let (bias, scale) = (self.latent_bias, self.latent_scale);
        if let Some(mask) = mask {
            self.stream.memcpy_htod(mask, &mut self.masks)?;
        }
        let site = self.site();
        let stream = site.stream;
        let first = |slot: &CudaSlice<bf16>| at(slot, stream, 0);
        stream.memcpy_htod(latents, &mut site.scratch.latents)?;
        let scaled = first(&site.scratch.scaled);
        unsafe {
            stream
                .launch_builder(site.scale_kernel)
                .arg(&site.scratch.latents)
                .arg(&bias)
                .arg(&scale)
                .arg(&scaled)
                .arg(&i64::try_from(rows * latent)?)
                .launch(flat(rows * latent))?;
        }
        if mask.is_some() && mask_on_latents {
            site.mask(scaled, rows, latent)?;
        }
        let name = projector.name();
        site.gemm_biased(
            site.weight(&format!("{name}.fc1.weight"))?,
            site.weight(&format!("{name}.fc1.bias"))?,
            (rows, hidden, latent),
            scaled,
            first(&site.scratch.hidden_a),
        )?;
        // The publisher's `torch.nn.RMSNorm` multiplies its weight in F32 and rounds the store once.
        site.rms(
            first(&site.scratch.hidden_a),
            site.weight(&format!("{name}.norm.weight"))?,
            first(&site.scratch.hidden_b),
            rows,
            hidden,
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps: PROJECTOR_EPS,
            },
        )?;
        let output = first(&site.scratch.output);
        site.gemm_biased(
            site.weight(&format!("{name}.fc2.weight"))?,
            site.weight(&format!("{name}.fc2.bias"))?,
            (rows, hidden, hidden),
            first(&site.scratch.hidden_b),
            output,
        )?;
        let unmasked = stream.clone_dtoh(&site.scratch.output)?;
        if mask.is_some() && !mask_on_latents {
            site.mask(output, rows, hidden)?;
        }
        let masked = stream.clone_dtoh(&site.scratch.output)?;
        self.unmasked = unmasked;
        Ok(masked)
    }

    /// The rows of the last projection before the mask.
    pub fn projector_output(&self) -> &[bf16] {
        &self.unmasked
    }

    /// The latents `normalized [rows, latent]` unscaled in F32, the publisher's form:
    /// `x / latent_scale - latent_bias`.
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
        let site = self.site();
        let stream = site.stream;
        stream.memcpy_htod(normalized, &mut site.scratch.sample)?;
        let unscaled = site.scratch.unscaled.device_ptr(stream).0;
        site.unscale(
            at(&site.scratch.sample, stream, 0),
            unscaled,
            scale,
            bias,
            rows * latent,
        )?;
        Ok(stream.clone_dtoh(&site.scratch.unscaled)?)
    }

    /// The head's sample over the bound rows: `hidden [rows, hidden]`, `noise [rows, latent]`
    /// and a guidance a row give the normalized latents. `taps` takes the rows of every stage
    /// in the publisher's order.
    pub fn sample(
        &mut self,
        hidden: &[bf16],
        noise: &[bf16],
        guidance: &[f32],
        mut taps: Option<&mut Vec<Vec<bf16>>>,
    ) -> Result<Vec<bf16>> {
        let (rows, width, ffn, latent) = (self.rows, self.hidden, self.ffn, self.latent_dim);
        ensure!(
            hidden.len() == rows * width && noise.len() == rows * latent && guidance.len() == rows,
            "the head takes {} hidden and {} noise values of {} rows and a guidance a row, not {}, {} and {}",
            rows * width,
            rows * latent,
            rows,
            hidden.len(),
            noise.len(),
            guidance.len()
        );
        let (eps, interval, layers) = (self.eps, self.interval_embed, self.layers);
        let site = self.site();
        let stream = site.stream;
        let first = |slot: &CudaSlice<bf16>| at(slot, stream, 0);
        stream.memcpy_htod(hidden, &mut site.scratch.hidden_a)?;
        stream.memcpy_htod(noise, &mut site.scratch.sample)?;
        let mut tap = |slot: &CudaSlice<bf16>, values: usize| -> Result<()> {
            if let Some(taps) = taps.as_deref_mut() {
                taps.push(stream.clone_dtoh(&slot.slice(..values))?);
            }
            Ok(())
        };
        site.gemm(
            site.weight("head.cond_proj.weight")?,
            (rows, width, width),
            first(&site.scratch.hidden_a),
            first(&site.scratch.cond),
        )?;
        tap(&site.scratch.cond, rows * width)?;
        // The four scalar embeddings, each added to the condition in the publisher's order.
        for name in ["t_embed", "dt_embed", "h_embed", "omega_embed"] {
            let scalars: Vec<bf16> = (0..rows)
                .map(|row| {
                    bf16::from_f32(match name {
                        "t_embed" => 0.0,
                        "dt_embed" => interval,
                        "h_embed" => 1.0,
                        _ => 1.0 - 1.0 / guidance[row],
                    })
                })
                .collect();
            stream.memcpy_htod(&scalars, &mut site.scratch.values)?;
            scalar_embed(
                &site,
                name,
                first(&site.scratch.values),
                (
                    first(&site.scratch.features),
                    first(&site.scratch.gate),
                    first(&site.scratch.embed),
                ),
                (rows, width),
            )?;
            tap(&site.scratch.embed, rows * width)?;
            site.add(
                first(&site.scratch.cond),
                first(&site.scratch.embed),
                rows * width,
            )?;
        }
        let cond = first(&site.scratch.cond);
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
            tap(&site.scratch.ada, rows * 3 * width)?;
            site.rms(
                first(&site.scratch.x),
                site.weight(&format!("{name}.norm.weight"))?,
                first(&site.scratch.normed),
                rows,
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
                rows,
                (width, 3 * width),
            )?;
            tap(&site.scratch.modulated, rows * width)?;
            site.gemm(
                site.weight(&format!("{name}.ffn.gate_proj.weight"))?,
                (rows, ffn, width),
                first(&site.scratch.modulated),
                first(&site.scratch.gate),
            )?;
            site.gemm(
                site.weight(&format!("{name}.ffn.up_proj.weight"))?,
                (rows, ffn, width),
                first(&site.scratch.modulated),
                first(&site.scratch.up),
            )?;
            site.silu_mul(
                first(&site.scratch.gate),
                first(&site.scratch.up),
                first(&site.scratch.act),
                rows * ffn,
            )?;
            site.gemm(
                site.weight(&format!("{name}.ffn.down_proj.weight"))?,
                (rows, width, ffn),
                first(&site.scratch.act),
                first(&site.scratch.ffn),
            )?;
            tap(&site.scratch.ffn, rows * width)?;
            site.gated_add(
                first(&site.scratch.x),
                first(&site.scratch.ffn),
                ada + (2 * width * size_of::<bf16>()) as u64,
                rows,
                (width, 3 * width),
            )?;
            tap(&site.scratch.x, rows * width)?;
        }
        site.gemm(
            site.weight("head.final.ada.weight")?,
            (rows, 2 * width, width),
            cond,
            first(&site.scratch.ada),
        )?;
        tap(&site.scratch.ada, rows * 2 * width)?;
        site.rms(
            first(&site.scratch.x),
            site.ones,
            first(&site.scratch.normed),
            rows,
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
            rows,
            (width, 2 * width),
        )?;
        tap(&site.scratch.modulated, rows * width)?;
        site.gemm(
            site.weight("head.final.proj.weight")?,
            (rows, latent, width),
            first(&site.scratch.modulated),
            first(&site.scratch.velocity),
        )?;
        tap(&site.scratch.velocity, rows * latent)?;
        // One step of the interval 1: `z = z + velocity`.
        site.add(
            first(&site.scratch.sample),
            first(&site.scratch.velocity),
            rows * latent,
        )?;
        tap(&site.scratch.sample, rows * latent)?;
        Ok(stream.clone_dtoh(&site.scratch.sample)?)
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
