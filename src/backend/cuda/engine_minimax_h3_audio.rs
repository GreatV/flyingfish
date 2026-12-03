//! MiniMax-H3 audio VAE decoder: dec_in_proj and the BigVGAN decoder, F32, on time-major rows `[T, C]` per stereo
//! channel.
use super::Source;
use crate::backend::cuda::{
    Device,
    blas::Blas,
    contracts::{TensorMut, view},
    cubin,
    ops::flat,
};
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::checkpoint::TensorManifest;
use crate::minimax_h3::{AUDIO_RESAMPLE_RATIO, AUDIO_RESAMPLE_TAPS, AudioVaeSpec};
use anyhow::{Context, Result, ensure};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{path::Path, sync::Arc};

/// Kernel of `conv_pre` and `conv_post` (model definition `MiniMaxH3AudioBigVGANDecoder`).
const EDGE_KERNEL: usize = 7;

/// Successful `capture_graph` calls made by `decode`. One decode records one channel body.
#[cfg(test)]
static GRAPH_CAPTURES: AtomicUsize = AtomicUsize::new(0);

// Field address -> device pointer, filled before `cuStreamBeginCapture` and swapped with the buffers.
#[cfg(feature = "cuda")]
std::thread_local! {
    static PUBLISHED: std::cell::RefCell<std::collections::HashMap<usize, u64>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

#[cfg(feature = "cuda")]
struct PublishedAddresses;

#[cfg(feature = "cuda")]
impl Drop for PublishedAddresses {
    fn drop(&mut self) {
        PUBLISHED.with(|map| map.borrow_mut().clear());
    }
}

#[cfg(feature = "cuda")]
fn slice_key<T>(b: &CudaSlice<T>) -> usize {
    std::ptr::from_ref(b) as usize
}

fn require_slice_stream<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> Result<()> {
    #[cfg(feature = "cuda")]
    ensure!(
        b.context() == s.context(),
        "audio capture slice belongs to a different CUDA context"
    );
    #[cfg(feature = "rocm")]
    b.check_stream(s)?;
    Ok(())
}

fn address<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> Result<u64> {
    require_slice_stream(b, s)?;
    #[cfg(feature = "cuda")]
    {
        let key = slice_key(b);
        let published = PUBLISHED.with(|map| {
            let map = map.borrow();
            if map.is_empty() {
                None
            } else {
                Some(map.get(&key).copied())
            }
        });
        if let Some(ptr) = published {
            return ptr.context("audio capture address was not published");
        }
    }
    Ok(b.device_ptr(s).0)
}

fn f32_view(
    b: &CudaSlice<f32>,
    s: &Arc<CudaStream>,
    shape: [u32; 2],
    stride: [u64; 2],
) -> Result<crate::backend::cuda::contracts::Tensor<f32, 2>> {
    require_slice_stream(b, s)?;
    #[cfg(feature = "cuda")]
    {
        let key = slice_key(b);
        let published = PUBLISHED.with(|map| {
            let map = map.borrow();
            if map.is_empty() {
                None
            } else {
                Some(map.get(&key).copied())
            }
        });
        if let Some(ptr) = published {
            let base = ptr.context("audio capture address was not published")?;
            let elements = shape
                .iter()
                .zip(&stride)
                .try_fold(1u64, |extent, (&n, &step)| {
                    ensure!(n > 0, "zero view dimension");
                    extent
                        .checked_add(
                            u64::from(n - 1)
                                .checked_mul(step)
                                .context("view stride overflow")?,
                        )
                        .context("view extent overflow")
                })?;
            ensure!(
                !b.is_empty() && elements <= b.len() as u64,
                "audio view exceeds allocation"
            );
            let bytes = elements.checked_mul(4).context("view byte overflow")?;
            return unsafe {
                crate::backend::cuda::contracts::Tensor::new(base, shape, stride, bytes)
            };
        }
    }
    view(b, s, 0, shape, stride)
}

fn copy_prefix(
    s: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    require_slice_stream(src, s)?;
    require_slice_stream(dst, s)?;
    #[cfg(feature = "cuda")]
    {
        let src_key = slice_key(src);
        let dst_key = slice_key(dst);
        let published = PUBLISHED.with(|map| {
            let map = map.borrow();
            if map.is_empty() {
                return Ok(None);
            }
            match (map.get(&src_key).copied(), map.get(&dst_key).copied()) {
                (Some(src_ptr), Some(dst_ptr)) => Ok(Some((src_ptr, dst_ptr))),
                _ => Err(anyhow::anyhow!(
                    "audio capture copy missing a published address"
                )),
            }
        })?;
        if let Some((src_ptr, dst_ptr)) = published {
            ensure!(
                n <= src.len() && n <= dst.len(),
                "audio copy length {n} exceeds the buffers"
            );
            let bytes = n.checked_mul(4).context("audio copy byte overflow")?;
            s.context().bind_to_thread()?;
            unsafe {
                crate::backend::cuda::copy::dtod_raw(dst_ptr, src_ptr, bytes, s)?;
            }
            return Ok(());
        }
    }
    s.memcpy_dtod(&src.slice(..n), &mut dst.slice_mut(..n))?;
    Ok(())
}

fn note_swap<T>(x: &CudaSlice<T>, y: &CudaSlice<T>) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let x_key = slice_key(x);
        let y_key = slice_key(y);
        PUBLISHED.with(|map| {
            let mut map = map.borrow_mut();
            if map.is_empty() {
                return Ok(());
            }
            match (map.get(&x_key).copied(), map.get(&y_key).copied()) {
                (Some(x_ptr), Some(y_ptr)) => {
                    map.insert(x_key, y_ptr);
                    map.insert(y_key, x_ptr);
                    Ok(())
                }
                _ => Err(anyhow::anyhow!(
                    "audio capture swap missing a published address"
                )),
            }
        })?;
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn publish_slice<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> Result<()> {
    require_slice_stream(b, s)?;
    let ptr = b.device_ptr(s).0;
    let key = slice_key(b);
    PUBLISHED.with(|map| map.borrow_mut().insert(key, ptr));
    Ok(())
}

#[cfg(feature = "cuda")]
fn publish_conv(c: &Conv, s: &Arc<CudaStream>) -> Result<()> {
    publish_slice(&c.weight, s)?;
    if let Some(bias) = &c.bias {
        publish_slice(bias, s)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn publish_activation(a: &Activation, s: &Arc<CudaStream>) -> Result<()> {
    publish_slice(&a.alpha, s)?;
    publish_slice(&a.beta, s)?;
    publish_slice(&a.up, s)?;
    publish_slice(&a.down, s)?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn publish_decoder(
    decoder: &AudioDecoder,
    s: &Arc<CudaStream>,
    w: &AudioWork,
    src: &CudaSlice<f32>,
    pcm: &CudaSlice<f32>,
) -> Result<()> {
    publish_slice(src, s)?;
    publish_slice(pcm, s)?;
    for buffer in [
        &w.a, &w.b, &w.c, &w.t, &w.acc, &w.act, &w.up, &w.padded, &w.columns,
    ] {
        publish_slice(buffer, s)?;
    }
    for conv in [&decoder.in_proj, &decoder.conv_pre, &decoder.conv_post] {
        publish_conv(conv, s)?;
    }
    publish_activation(&decoder.post, s)?;
    for level in &decoder.levels {
        publish_slice(&level.up.weight, s)?;
        publish_slice(&level.up.bias, s)?;
        for block in &level.blocks {
            for (first, second) in &block.convs {
                publish_conv(first, s)?;
                publish_conv(second, s)?;
            }
            for (first, second) in &block.activations {
                publish_activation(first, s)?;
                publish_activation(second, s)?;
            }
        }
    }
    Ok(())
}

/// A 1D convolution `[out, input, kernel]` at `dilation` with zero padding `dilation * (kernel - 1) / 2`; the weight
/// is the published one (weight-norm folded at load when the module is weight-normed).
struct Conv {
    weight: CudaSlice<f32>,
    bias: Option<CudaSlice<f32>>,
    out: usize,
    input: usize,
    kernel: usize,
    dilation: usize,
}

/// A weight-normed transposed 1D convolution, folded weight `[input, out * kernel]`.
struct ConvTranspose {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    input: usize,
    out: usize,
    kernel: usize,
    stride: usize,
}

/// Alias-free SnakeBeta: log-space `alpha`, `beta` `[channels]` and the stored up / down Kaiser filters.
struct Activation {
    alpha: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    up: CudaSlice<f32>,
    down: CudaSlice<f32>,
}

/// `AMPBlock1`: per dilation a (dilated conv, dilation-1 conv) pair, each conv preceded by its own activation.
struct AmpBlock {
    convs: Vec<(Conv, Conv)>,
    activations: Vec<(Activation, Activation)>,
}

struct Level {
    up: ConvTranspose,
    blocks: Vec<AmpBlock>,
}

struct AudioKernels {
    fold: CudaFunction,
    pad: CudaFunction,
    im2col: CudaFunction,
    transpose: CudaFunction,
    conv_transpose: CudaFunction,
    snake: CudaFunction,
    up: CudaFunction,
    down: CudaFunction,
    add_scale: CudaFunction,
    clamp: CudaFunction,
    bias_residual: CudaFunction,
}

/// Loads published F32 audio decoder tensors; weight-normed weights are folded `g * v / ||v||` per dim-0 row into
/// device memory once.
struct Loader<'a, 'b> {
    s: &'b Arc<CudaStream>,
    source: Source<'a>,
    fold: &'b CudaFunction,
    bytes: usize,
}

impl Loader<'_, '_> {
    fn f32(&mut self, name: &str, elements: usize) -> Result<CudaSlice<f32>> {
        self.bytes += 4 * elements;
        self.source.tensor::<f32>(self.s, name, elements)
    }

    /// `base.weight_v` `[rows, rest]` folded with `base.weight_g` `[rows]`.
    fn normed(&mut self, base: &str, rows: usize, rest: usize) -> Result<CudaSlice<f32>> {
        let g = self.f32(&format!("{base}.weight_g"), rows)?;
        let v = self.f32(&format!("{base}.weight_v"), rows * rest)?;
        let out = self.s.alloc_zeros::<f32>(rows * rest)?;
        unsafe {
            self.s
                .launch_builder(self.fold)
                .arg(&address(&g, self.s)?)
                .arg(&address(&v, self.s)?)
                .arg(&address(&out, self.s)?)
                .arg(&(rows as i64))
                .arg(&(rest as i64))
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(out)
    }

    fn conv(
        &mut self,
        base: &str,
        (out, input, kernel, dilation): (usize, usize, usize, usize),
        bias: bool,
    ) -> Result<Conv> {
        Ok(Conv {
            weight: self.normed(base, out, input * kernel)?,
            bias: if bias {
                Some(self.f32(&format!("{base}.bias"), out)?)
            } else {
                None
            },
            out,
            input,
            kernel,
            dilation,
        })
    }

    fn activation(&mut self, base: &str, channels: usize) -> Result<Activation> {
        Ok(Activation {
            alpha: self.f32(&format!("{base}.act.alpha"), channels)?,
            beta: self.f32(&format!("{base}.act.beta"), channels)?,
            up: self.f32(&format!("{base}.upsample.filter"), AUDIO_RESAMPLE_TAPS)?,
            down: self.f32(
                &format!("{base}.downsample.lowpass.filter"),
                AUDIO_RESAMPLE_TAPS,
            )?,
        })
    }
}

/// The audio VAE decoder side, F32 and resident.
pub(crate) struct AudioDecoder {
    spec: AudioVaeSpec,
    in_proj: Conv,
    conv_pre: Conv,
    levels: Vec<Level>,
    post: Activation,
    conv_post: Conv,
    kernels: AudioKernels,
    /// Activations resample around SnakeBeta (the definition); off only for the gate's control.
    alias_free: bool,
}

/// Per-channel scratch rows of one decode, each sized for the widest `[T, C]` (or im2col) extent of the decoder: `a`
/// holds a level's input, `b` / `c` an AMP block's running state, `t` a dilated conv's output, `acc` the block sum.
struct AudioWork {
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    c: CudaSlice<f32>,
    t: CudaSlice<f32>,
    acc: CudaSlice<f32>,
    act: CudaSlice<f32>,
    up: CudaSlice<f32>,
    padded: CudaSlice<f32>,
    columns: CudaSlice<f32>,
}

impl AudioDecoder {
    pub(crate) fn new(
        d: &Device,
        spec: &AudioVaeSpec,
        audio_dir: &Path,
        manifest: &TensorManifest,
        budget: &mut super::H3Budget,
    ) -> Result<Self> {
        let s = &d.stream;
        let device_before = budget.device_remaining;
        let q38 = cubin::module(s.context(), "q38_common")?;
        let vision = cubin::module(s.context(), "vision_ops")?;
        let kernels = AudioKernels {
            fold: q38.load_function("weight_norm_fold_f32")?,
            pad: q38.load_function("pad_rows_n_f32")?,
            im2col: q38.load_function("conv_im2col_f32")?,
            transpose: q38.load_function("transpose_f32")?,
            conv_transpose: q38.load_function("conv_transpose_rows_f32")?,
            snake: q38.load_function("snake_beta_rows_f32")?,
            up: q38.load_function("fir_upsample_rows_f32")?,
            down: q38.load_function("fir_downsample_rows_f32")?,
            add_scale: q38.load_function("add_scale_f32")?,
            clamp: q38.load_function("clamp_f32")?,
            bias_residual: vision.load_function("bias_residual_f32")?,
        };
        let mut load = Loader {
            s,
            source: Source::new(audio_dir, manifest, d.info.arch.fp16_stored_half()),
            fold: &kernels.fold,
            bytes: 0,
        };
        let (latent, lc) = (spec.latent_dim, spec.latent_channels);
        let in_proj = Conv {
            weight: load.f32("dec_in_proj.weight", latent * lc)?,
            bias: Some(load.f32("dec_in_proj.bias", latent)?),
            out: latent,
            input: lc,
            kernel: 1,
            dilation: 1,
        };
        let conv_pre = load.conv(
            "decoder.conv_pre",
            (spec.decoder_dim, latent, EDGE_KERNEL, 1),
            true,
        )?;
        let blocks = spec.resblock_kernels.len();
        let mut levels = Vec::with_capacity(spec.decoder_rates.len());
        let mut channels = spec.decoder_dim;
        for (i, (&rate, &kernel)) in spec
            .decoder_rates
            .iter()
            .zip(&spec.decoder_kernels)
            .enumerate()
        {
            let half = channels / 2;
            let base = format!("decoder.ups.{i}.0");
            let up = ConvTranspose {
                weight: load.normed(&base, channels, half * kernel)?,
                bias: load.f32(&format!("{base}.bias"), half)?,
                input: channels,
                out: half,
                kernel,
                stride: rate,
            };
            channels = half;
            let mut amp = Vec::with_capacity(blocks);
            for (j, (&k, dilations)) in spec
                .resblock_kernels
                .iter()
                .zip(&spec.resblock_dilations)
                .enumerate()
            {
                let block = format!("decoder.resblocks.{}", i * blocks + j);
                let mut convs = Vec::with_capacity(dilations.len());
                let mut activations = Vec::with_capacity(dilations.len());
                for (m, &dilation) in dilations.iter().enumerate() {
                    let geometry = (channels, channels, k, dilation);
                    convs.push((
                        load.conv(&format!("{block}.convs1.{m}"), geometry, true)?,
                        load.conv(
                            &format!("{block}.convs2.{m}"),
                            (channels, channels, k, 1),
                            true,
                        )?,
                    ));
                    activations.push((
                        load.activation(&format!("{block}.activations.{}", 2 * m), channels)?,
                        load.activation(&format!("{block}.activations.{}", 2 * m + 1), channels)?,
                    ));
                }
                amp.push(AmpBlock { convs, activations });
            }
            levels.push(Level { up, blocks: amp });
        }
        let post = load.activation("decoder.activation_post", channels)?;
        let conv_post = load.conv("decoder.conv_post", (1, channels, EDGE_KERNEL, 1), false)?;
        let bytes = load.bytes;
        drop(load);
        s.synchronize()?;
        budget.charge_device("audio_decoder", bytes)?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_audio_decoder_placement": {"mode": "resident", "published_bytes": bytes,
                    "device_remaining_before_bytes": device_before, "device_remaining_after_bytes": budget.device_remaining, "total_bytes": budget.device_total}})
            );
        }
        Ok(Self {
            spec: spec.clone(),
            in_proj,
            conv_pre,
            levels,
            post,
            conv_post,
            kernels,
            alias_free: true,
        })
    }

    /// Turns the activations' up / down resampling off (SnakeBeta alone), the gate's control.
    #[cfg(test)]
    pub(crate) fn without_resampling(mut self) -> Self {
        self.alias_free = false;
        self
    }

    /// Widest activation `[T, C]`, im2col and zero-padded extents (elements) of a decode of `frames` latent frames.
    fn extents(spec: &AudioVaeSpec, frames: usize) -> Result<(usize, usize, usize)> {
        let mut rows = frames;
        let mut widest = rows * spec.latent_dim.max(spec.latent_channels);
        let mut columns = rows * spec.latent_dim * EDGE_KERNEL;
        let mut padded = (rows + EDGE_KERNEL) * spec.latent_dim;
        let mut channels = spec.decoder_dim;
        let dilation = spec
            .resblock_dilations
            .iter()
            .flatten()
            .copied()
            .max()
            .context("audio decoder without resblock dilations")?;
        for &rate in &spec.decoder_rates {
            rows *= rate;
            channels /= 2;
            widest = widest.max(rows * channels);
            for &k in &spec.resblock_kernels {
                columns = columns.max(rows * channels * k);
                padded = padded.max((rows + dilation * (k - 1)) * channels);
            }
        }
        columns = columns.max(rows * channels * EDGE_KERNEL);
        padded = padded.max((rows + EDGE_KERNEL) * channels);
        Ok((widest, columns, padded))
    }

    /// Device bytes of a decode of `frames` latent frames: the scratch rows of `work` and the PCM output, F32.
    pub(crate) fn work_bytes(
        spec: &AudioVaeSpec,
        (channels, frames): (usize, usize),
    ) -> Result<usize> {
        let (widest, columns, padded) = Self::extents(spec, frames)?;
        Ok(4 * ((6 + AUDIO_RESAMPLE_RATIO) * widest
            + columns
            + padded
            + channels * frames * spec.hop()
            + spec.latent_channels * frames
            + frames * spec.hop()))
    }

    fn work(&self, s: &Arc<CudaStream>, frames: usize) -> Result<AudioWork> {
        let (widest, columns, padded) = Self::extents(&self.spec, frames)?;
        let buffer = |n: usize| s.alloc_zeros::<f32>(n);
        Ok(AudioWork {
            a: buffer(widest)?,
            b: buffer(widest)?,
            c: buffer(widest)?,
            t: buffer(widest)?,
            acc: buffer(widest)?,
            act: buffer(widest)?,
            up: buffer(AUDIO_RESAMPLE_RATIO * widest)?,
            padded: buffer(padded)?,
            columns: buffer(columns)?,
        })
    }

    fn bias(
        &self,
        s: &Arc<CudaStream>,
        y: &CudaSlice<f32>,
        (bias, residual): (&CudaSlice<f32>, Option<&CudaSlice<f32>>),
        (count, channels): (usize, usize),
    ) -> Result<()> {
        let residual = match residual {
            Some(r) => address(r, s)?,
            None => 0,
        };
        unsafe {
            s.launch_builder(&self.kernels.bias_residual)
                .arg(&address(y, s)?)
                .arg(&address(bias, s)?)
                .arg(&residual)
                .arg(&(count as u64))
                .arg(&u32::try_from(channels)?)
                .arg(&1u64)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `y [rows, out] = conv(x [rows, input]) + bias (+ residual)`: zero pad, im2col, one F32 GEMM against the folded
    /// `[out, input * kernel]` weight.
    fn conv(
        &self,
        (s, blas, w): (&Arc<CudaStream>, &Blas, &AudioWork),
        c: &Conv,
        (x, rows): (&CudaSlice<f32>, usize),
        y: &CudaSlice<f32>,
        residual: Option<&CudaSlice<f32>>,
    ) -> Result<()> {
        let k = c.input * c.kernel;
        let rows_u = u32::try_from(rows)?;
        let weight = f32_view(
            &c.weight,
            s,
            [u32::try_from(c.out)?, u32::try_from(k)?],
            [k as u64, 1],
        )?;
        let a = if c.kernel == 1 {
            x
        } else {
            let pad = c.dilation * (c.kernel - 1) / 2;
            let padded = (rows + 2 * pad) * c.input;
            ensure!(
                padded <= w.padded.len() && rows * k <= w.columns.len(),
                "conv1d {rows}x{} k{} d{} exceeds its workspace",
                c.input,
                c.kernel,
                c.dilation
            );
            unsafe {
                s.launch_builder(&self.kernels.pad)
                    .arg(&address(x, s)?)
                    .arg(&address(&w.padded, s)?)
                    .arg(&(rows as i64))
                    .arg(&(pad as i64))
                    .arg(&(c.input as i64))
                    .launch(flat(padded))?;
                s.launch_builder(&self.kernels.im2col)
                    .arg(&address(&w.padded, s)?)
                    .arg(&address(&w.columns, s)?)
                    .arg(&(rows as i64))
                    .arg(&i32::try_from(c.input)?)
                    .arg(&i32::try_from(c.kernel)?)
                    .arg(&i32::try_from(c.dilation)?)
                    .launch(flat(rows * k))?;
            }
            &w.columns
        };
        blas.linear_f32(
            weight,
            f32_view(a, s, [rows_u, u32::try_from(k)?], [k as u64, 1])?,
            &mut TensorMut(f32_view(
                y,
                s,
                [rows_u, u32::try_from(c.out)?],
                [c.out as u64, 1],
            )?),
        )?;
        match &c.bias {
            Some(bias) => self.bias(s, y, (bias, residual), (rows * c.out, c.out)),
            None => {
                ensure!(residual.is_none(), "residual on a bias-less convolution");
                Ok(())
            }
        }
    }

    /// `y [rows, C] = activation(x [rows, C])`: 2x Kaiser upsample, SnakeBeta, Kaiser lowpass downsample.
    fn activation(
        &self,
        (s, w): (&Arc<CudaStream>, &AudioWork),
        a: &Activation,
        (x, rows, channels): (&CudaSlice<f32>, usize, usize),
        y: &CudaSlice<f32>,
    ) -> Result<()> {
        let (ratio, taps) = (AUDIO_RESAMPLE_RATIO, AUDIO_RESAMPLE_TAPS);
        let snake = |x: &CudaSlice<f32>, y: &CudaSlice<f32>, count: usize| -> Result<()> {
            unsafe {
                s.launch_builder(&self.kernels.snake)
                    .arg(&address(x, s)?)
                    .arg(&address(&a.alpha, s)?)
                    .arg(&address(&a.beta, s)?)
                    .arg(&address(y, s)?)
                    .arg(&(count as i64))
                    .arg(&i32::try_from(channels)?)
                    .launch(flat(count))?;
            }
            Ok(())
        };
        if !self.alias_free {
            return snake(x, y, rows * channels);
        }
        let pad = taps / ratio - 1;
        let crop = pad * ratio + (taps - ratio) / 2;
        let crop_right = pad * ratio + (taps - ratio).div_ceil(2);
        ensure!(
            (rows + 2 * pad - 1) * ratio + taps - crop - crop_right == rows * ratio
                && rows * ratio * channels <= w.up.len(),
            "activation resampling of {rows} rows does not return {} rows",
            rows * ratio
        );
        let (left, right) = (taps / 2 - usize::from(taps % 2 == 0), taps / 2);
        let up_rows = rows * ratio;
        ensure!(
            (up_rows + left + right - taps) / ratio + 1 == rows,
            "lowpass of {up_rows} rows does not return {rows} rows"
        );
        unsafe {
            s.launch_builder(&self.kernels.up)
                .arg(&address(x, s)?)
                .arg(&address(&a.up, s)?)
                .arg(&address(&w.up, s)?)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(channels)?)
                .arg(&i32::try_from(taps)?)
                .arg(&i32::try_from(ratio)?)
                .arg(&i32::try_from(pad)?)
                .arg(&i32::try_from(crop)?)
                .arg(&(ratio as f32))
                .launch(flat(up_rows * channels))?;
        }
        snake(&w.up, &w.up, up_rows * channels)?;
        unsafe {
            s.launch_builder(&self.kernels.down)
                .arg(&address(&w.up, s)?)
                .arg(&address(&a.down, s)?)
                .arg(&address(y, s)?)
                .arg(&i32::try_from(up_rows)?)
                .arg(&i32::try_from(channels)?)
                .arg(&i32::try_from(taps)?)
                .arg(&i32::try_from(ratio)?)
                .arg(&i32::try_from(left)?)
                .arg(&i32::try_from(rows)?)
                .launch(flat(rows * channels))?;
        }
        Ok(())
    }

    /// One channel: `src` is `[latent_channels, frames]`, `pcm` is `[frames * hop]`.
    fn channel(
        &self,
        (s, blas, w): (&Arc<CudaStream>, &Blas, &mut AudioWork),
        src: &CudaSlice<f32>,
        pcm: &mut CudaSlice<f32>,
        frames: usize,
    ) -> Result<()> {
        let lc = self.spec.latent_channels;
        let samples = frames * self.spec.hop();
        unsafe {
            s.launch_builder(&self.kernels.transpose)
                .arg(&address(src, s)?)
                .arg(&address(&w.t, s)?)
                .arg(&(lc as i64))
                .arg(&(frames as i64))
                .launch(flat(lc * frames))?;
        }
        let mut rows = frames;
        self.conv((s, blas, &*w), &self.in_proj, (&w.t, rows), &w.b, None)?;
        self.conv((s, blas, &*w), &self.conv_pre, (&w.b, rows), &w.a, None)?;
        for level in &self.levels {
            let up = &level.up;
            unsafe {
                s.launch_builder(&self.kernels.conv_transpose)
                    .arg(&address(&w.a, s)?)
                    .arg(&address(&up.weight, s)?)
                    .arg(&address(&up.bias, s)?)
                    .arg(&address(&w.b, s)?)
                    .arg(&i32::try_from(rows)?)
                    .arg(&i32::try_from(up.input)?)
                    .arg(&i32::try_from(up.out)?)
                    .arg(&i32::try_from(up.kernel)?)
                    .arg(&i32::try_from(up.stride)?)
                    .arg(&i32::try_from((up.kernel - up.stride) / 2)?)
                    .arg(&0i32)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows * up.stride)?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            rows *= up.stride;
            let c = up.out;
            let count = rows * c;
            std::mem::swap(&mut w.a, &mut w.b);
            note_swap(&w.a, &w.b)?;
            let scale = (level.blocks.len() as f32).recip();
            for (j, block) in level.blocks.iter().enumerate() {
                let mut current = &w.a;
                for ((c1, c2), (a1, a2)) in block.convs.iter().zip(&block.activations) {
                    self.activation((s, &*w), a1, (current, rows, c), &w.act)?;
                    self.conv((s, blas, &*w), c1, (&w.act, rows), &w.t, None)?;
                    self.activation((s, &*w), a2, (&w.t, rows, c), &w.act)?;
                    let target = if std::ptr::eq(current, &w.b) {
                        &w.c
                    } else {
                        &w.b
                    };
                    self.conv((s, blas, &*w), c2, (&w.act, rows), target, Some(current))?;
                    current = target;
                }
                if j == 0 {
                    if std::ptr::eq(current, &w.a) {
                        copy_prefix(s, &w.a, &mut w.acc, count)?;
                    } else if std::ptr::eq(current, &w.b) {
                        copy_prefix(s, &w.b, &mut w.acc, count)?;
                    } else {
                        copy_prefix(s, &w.c, &mut w.acc, count)?;
                    }
                } else {
                    let factor = if j + 1 == level.blocks.len() {
                        scale
                    } else {
                        1.0
                    };
                    unsafe {
                        s.launch_builder(&self.kernels.add_scale)
                            .arg(&address(&w.acc, s)?)
                            .arg(&address(current, s)?)
                            .arg(&(count as i64))
                            .arg(&factor)
                            .launch(flat(count))?;
                    }
                }
            }
            std::mem::swap(&mut w.a, &mut w.acc);
            note_swap(&w.a, &w.acc)?;
        }
        let c = self
            .levels
            .last()
            .context("audio decoder without levels")?
            .up
            .out;
        self.activation((s, &*w), &self.post, (&w.a, rows, c), &w.act)?;
        ensure!(
            rows == samples,
            "decoded {rows} samples, expected {samples}"
        );
        self.conv((s, blas, &*w), &self.conv_post, (&w.act, rows), &w.b, None)?;
        unsafe {
            s.launch_builder(&self.kernels.clamp)
                .arg(&address(&w.b, s)?)
                .arg(&(samples as i64))
                .arg(&-1.0f32)
                .arg(&1.0f32)
                .launch(flat(samples))?;
        }
        copy_prefix(s, &w.b, pcm, samples)?;
        Ok(())
    }

    /// Decodes `latents` (`[channels, latent_channels, frames]` F32, the definition's denormalised decoder input; the
    /// stereo channels decode independently) into `[channels, 1, frames * hop]` F32 clamped to [-1, 1].
    pub(crate) fn decode(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        latents: &CudaSlice<f32>,
        shape: (usize, usize),
    ) -> Result<CudaSlice<f32>> {
        self.decode_with((s, blas), latents, shape, true)
    }

    #[cfg(test)]
    fn decode_eager(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        latents: &CudaSlice<f32>,
        shape: (usize, usize),
    ) -> Result<CudaSlice<f32>> {
        self.decode_with((s, blas), latents, shape, false)
    }

    /// `capture` records `channel` once, then replays that graph on each channel's latents.
    fn decode_with(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        latents: &CudaSlice<f32>,
        (channels, frames): (usize, usize),
        capture: bool,
    ) -> Result<CudaSlice<f32>> {
        let lc = self.spec.latent_channels;
        ensure!(
            channels > 0 && frames > 0 && latents.len() == channels * lc * frames,
            "audio latents hold {} values, not {channels} x {lc} x {frames}",
            latents.len()
        );
        ensure!(
            Arc::ptr_eq(s, blas.stream()),
            "audio decode stream is not the cuBLAS stream"
        );
        let samples = frames * self.spec.hop();
        #[cfg(feature = "cuda")]
        let _f32_workspace = capture.then(|| blas.bind_f32_workspace()).transpose()?;
        let mut out = s.alloc_zeros::<f32>(channels * samples)?;
        let mut w = self.work(s, frames)?;
        let mut src = s.alloc_zeros::<f32>(lc * frames)?;
        let mut pcm = s.alloc_zeros::<f32>(samples)?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_audio_decode": {"channels": channels, "frames": frames, "samples": samples,
                    "alias_free": self.alias_free, "work_bytes": Self::work_bytes(&self.spec, (channels, frames))?}})
            );
        }
        let graph = if capture {
            #[cfg(feature = "cuda")]
            let _published = PublishedAddresses;
            #[cfg(feature = "cuda")]
            publish_decoder(self, s, &w, &src, &pcm)?;
            let graph = super::capture_graph(s, false, || {
                self.channel((s, blas, &mut w), &src, &mut pcm, frames)
            })?;
            #[cfg(test)]
            {
                let _ = GRAPH_CAPTURES.fetch_add(1, Ordering::Relaxed);
            }
            Some(graph)
        } else {
            None
        };
        let replay = (|| -> Result<()> {
            for b in 0..channels {
                let start = b * lc * frames;
                s.memcpy_dtod(
                    &latents.slice(start..start + lc * frames),
                    &mut src.slice_mut(..lc * frames),
                )?;
                if let Some(graph) = &graph {
                    graph.launch()?;
                } else {
                    self.channel((s, blas, &mut w), &src, &mut pcm, frames)?;
                }
                let base = b * samples;
                s.memcpy_dtod(
                    &pcm.slice(..samples),
                    &mut out.slice_mut(base..base + samples),
                )?;
            }
            Ok(())
        })();
        let synced = if graph.is_some() {
            s.synchronize().context("synchronize audio graph replay")
        } else {
            Ok(())
        };
        replay.and(synced)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Activation, AmpBlock, AudioDecoder, AudioKernels, AudioVaeSpec, Conv, ConvTranspose,
        EDGE_KERNEL, GRAPH_CAPTURES, Level,
    };
    use crate::backend::cuda::Device;
    use crate::backend::cuda::closure::Closure;
    use crate::backend::cuda::cubin;
    use crate::backend::cuda::ops::Ops;
    use crate::minimax_h3::AUDIO_RESAMPLE_TAPS;
    use anyhow::{Result, ensure};
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    struct RemoveDir(std::path::PathBuf);
    impl Drop for RemoveDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn center_conv(
        s: &Arc<crate::backend::gpu::CudaStream>,
        (out, input, kernel, dilation): (usize, usize, usize, usize),
        bias: bool,
    ) -> Result<Conv> {
        let mut weight = vec![0f32; out * input * kernel];
        let tap = (kernel - 1) / 2;
        for o in 0..out.min(input) {
            weight[(o * input + o) * kernel + tap] = 1.0;
        }
        Ok(Conv {
            weight: s.clone_htod(&weight)?,
            bias: if bias {
                Some(s.clone_htod(&vec![0.01f32; out])?)
            } else {
                None
            },
            out,
            input,
            kernel,
            dilation,
        })
    }

    fn activation(s: &Arc<crate::backend::gpu::CudaStream>, channels: usize) -> Result<Activation> {
        let mut up = vec![0f32; AUDIO_RESAMPLE_TAPS];
        let mut down = vec![0f32; AUDIO_RESAMPLE_TAPS];
        up[0] = 0.01f32;
        up[AUDIO_RESAMPLE_TAPS / 2] = 0.5f32;
        down[0] = 0.01f32;
        down[AUDIO_RESAMPLE_TAPS / 2] = 1.0f32;
        Ok(Activation {
            alpha: s.clone_htod(&vec![0.1f32; channels])?,
            beta: s.clone_htod(&vec![0.25f32; channels])?,
            up: s.clone_htod(&up)?,
            down: s.clone_htod(&down)?,
        })
    }

    fn pair_block(
        s: &Arc<crate::backend::gpu::CudaStream>,
        channels: usize,
        dilations: [usize; 2],
    ) -> Result<AmpBlock> {
        let mut convs = Vec::with_capacity(dilations.len());
        let mut activations = Vec::with_capacity(dilations.len());
        for dilation in dilations {
            convs.push((
                center_conv(s, (channels, channels, 3, dilation), true)?,
                center_conv(s, (channels, channels, 3, 1), true)?,
            ));
            activations.push((activation(s, channels)?, activation(s, channels)?));
        }
        Ok(AmpBlock { convs, activations })
    }

    fn level(
        s: &Arc<crate::backend::gpu::CudaStream>,
        (input, out, stride, channels): (usize, usize, usize, usize),
    ) -> Result<Level> {
        let kernel = 4usize;
        Ok(Level {
            up: ConvTranspose {
                weight: s.clone_htod(&vec![0.05f32; input * out * kernel])?,
                bias: s.clone_htod(&vec![0.01f32; out])?,
                input,
                out,
                kernel,
                stride,
            },
            blocks: vec![
                pair_block(s, channels, [1, 3])?,
                pair_block(s, channels, [1, 1])?,
            ],
        })
    }

    fn halves_differ(values: &[f32]) -> bool {
        let n = values.len() / 2;
        values[..n] != values[n..]
    }

    fn same_bits(left: &[f32], right: &[f32]) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .zip(right)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    fn stereo_latents(latent_channels: usize, frames: usize) -> Vec<f32> {
        let n = latent_channels * frames;
        let mut host = vec![0f32; 2 * n];
        for (i, value) in host.iter_mut().enumerate() {
            let lane = i % n;
            *value = if i < n {
                (lane + 1) as f32 * 0.05
            } else {
                -((lane + 1) as f32) * 0.07
            };
        }
        host
    }

    /// Cold capture, eager replay, and a second capture at `frames + 1` match bit for bit.
    #[test]
    #[ignore = "requires the GPU"]
    fn audio_decoder_graph_matches_eager() -> Result<()> {
        let spec = AudioVaeSpec {
            encoder_dim: 4,
            encoder_rates: vec![2, 2],
            latent_dim: 2,
            latent_channels: 2,
            heads: 1,
            decoder_dim: 4,
            decoder_rates: vec![2, 2],
            decoder_kernels: vec![4, 4],
            resblock_kernels: vec![3, 3],
            resblock_dilations: vec![vec![1, 3], vec![1, 1]],
            sampling_rate: 8,
            latents_mean: vec![0.0, 0.0],
            latents_std: vec![1.0, 1.0],
        };
        let device = Device::new(0)?;
        let s = &device.stream;
        let q38 = cubin::module(s.context(), "q38_common")?;
        let vision = cubin::module(s.context(), "vision_ops")?;
        let kernels = AudioKernels {
            fold: q38.load_function("weight_norm_fold_f32")?,
            pad: q38.load_function("pad_rows_n_f32")?,
            im2col: q38.load_function("conv_im2col_f32")?,
            transpose: q38.load_function("transpose_f32")?,
            conv_transpose: q38.load_function("conv_transpose_rows_f32")?,
            snake: q38.load_function("snake_beta_rows_f32")?,
            up: q38.load_function("fir_upsample_rows_f32")?,
            down: q38.load_function("fir_downsample_rows_f32")?,
            add_scale: q38.load_function("add_scale_f32")?,
            clamp: q38.load_function("clamp_f32")?,
            bias_residual: vision.load_function("bias_residual_f32")?,
        };
        let decoder = AudioDecoder {
            spec: spec.clone(),
            in_proj: center_conv(s, (spec.latent_dim, spec.latent_channels, 1, 1), true)?,
            conv_pre: center_conv(s, (spec.decoder_dim, spec.latent_dim, EDGE_KERNEL, 1), true)?,
            levels: vec![
                level(s, (spec.decoder_dim, 2, 2, 2))?,
                level(s, (2, 1, 2, 1))?,
            ],
            post: activation(s, 1)?,
            conv_post: center_conv(s, (1, 1, EDGE_KERNEL, 1), true)?,
            kernels,
            alias_free: true,
        };
        ensure!(
            decoder.alias_free
                && decoder.levels.len() >= 2
                && decoder.levels.iter().all(|level| {
                    level.blocks.len() >= 2
                        && level.blocks.iter().all(|block| block.convs.len() >= 2)
                }),
            "graph fixture does not reach the FIR and swap paths"
        );
        let frames = 2usize;
        let latents = s.clone_htod(&stereo_latents(spec.latent_channels, frames))?;
        let latents_next = s.clone_htod(&stereo_latents(spec.latent_channels, frames + 1))?;
        let runtime =
            std::env::temp_dir().join(format!("ff-h3-audio-graph-{}", std::process::id()));
        std::fs::create_dir_all(&runtime)?;
        let _remove = RemoveDir(runtime.clone());
        let ops = Ops::new(&device.ctx)?;
        let blas = super::super::open_blas(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "h3 audio graph".into())),
        )?;
        GRAPH_CAPTURES.store(0, Ordering::Relaxed);
        let graphed = decoder.decode((s, &blas), &latents, (2, frames))?;
        ensure!(
            GRAPH_CAPTURES.load(Ordering::Relaxed) == 1,
            "cold decode captured {} graphs",
            GRAPH_CAPTURES.load(Ordering::Relaxed)
        );
        let eager = decoder.decode_eager((s, &blas), &latents, (2, frames))?;
        ensure!(
            GRAPH_CAPTURES.load(Ordering::Relaxed) == 1,
            "eager decode captured a graph"
        );
        let graphed_next = decoder.decode((s, &blas), &latents_next, (2, frames + 1))?;
        ensure!(
            GRAPH_CAPTURES.load(Ordering::Relaxed) == 2,
            "second decode captured {} graphs",
            GRAPH_CAPTURES.load(Ordering::Relaxed)
        );
        let eager_next = decoder.decode_eager((s, &blas), &latents_next, (2, frames + 1))?;
        ensure!(
            GRAPH_CAPTURES.load(Ordering::Relaxed) == 2,
            "eager decode captured a graph"
        );
        let graph_h = s.clone_dtoh(&graphed)?;
        let eager_h = s.clone_dtoh(&eager)?;
        let graph_next_h = s.clone_dtoh(&graphed_next)?;
        let eager_next_h = s.clone_dtoh(&eager_next)?;
        ensure!(
            same_bits(&graph_h, &eager_h) && same_bits(&graph_next_h, &eager_next_h),
            "graph replay differs from eager"
        );
        ensure!(
            graph_h.len() != graph_next_h.len()
                && graph_h.iter().all(|v| v.is_finite())
                && graph_next_h.iter().all(|v| v.is_finite())
                && halves_differ(&graph_h)
                && halves_differ(&graph_next_h),
            "stereo channels collapsed"
        );
        Ok(())
    }
}
