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
use crate::backend::setup::DeviceArchitecture;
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
    for buffer in [&w.a, &w.b, &w.c, &w.t, &w.acc, &w.act] {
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
    implicit: CudaFunction,
    transpose: CudaFunction,
    conv_transpose: CudaFunction,
    snake: CudaFunction,
    alias_free: CudaFunction,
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
    sm_count: usize,
    panel_cap: usize,
}

/// Per-channel scratch rows of one decode, each sized for the widest `[T, C]` of the decoder: `a` holds a level's
/// input, `b` / `c` an AMP block's running state, `t` a dilated conv's output, `acc` the block sum.
struct AudioWork {
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    c: CudaSlice<f32>,
    t: CudaSlice<f32>,
    acc: CudaSlice<f32>,
    act: CudaSlice<f32>,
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
        let sm_count = d.info.sms;
        ensure!(sm_count > 0, "audio decoder device has no multiprocessors");
        let static_shared = Self::transpose_static_shared(&d.info.arch);
        let panel_cap = Self::transpose_panel_cap(d.info.shared_bytes, static_shared)?;
        Self::require_decoder_panel_cap(panel_cap, d.info.shared_bytes, static_shared)?;
        let device_before = budget.device_remaining;
        let q38 = cubin::module(s.context(), "q38_common")?;
        let vision = cubin::module(s.context(), "vision_ops")?;
        let kernels = AudioKernels {
            fold: q38.load_function("weight_norm_fold_f32")?,
            implicit: q38.load_function("conv1d_implicit_rows_f32")?,
            transpose: q38.load_function("transpose_f32")?,
            conv_transpose: q38.load_function("conv_transpose_oc_rows_f32")?,
            snake: q38.load_function("snake_beta_rows_f32")?,
            alias_free: q38.load_function("alias_free_activation_rows_f32")?,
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
            sm_count,
            panel_cap,
        })
    }

    /// Turns the activations' up / down resampling off (SnakeBeta alone), the gate's control.
    #[cfg(test)]
    pub(crate) fn without_resampling(mut self) -> Self {
        self.alias_free = false;
        self
    }

    /// Widest activation `[T, C]` of a decode of `frames` latent frames.
    fn widest(spec: &AudioVaeSpec, frames: usize) -> usize {
        let mut rows = frames;
        let mut widest = rows * spec.latent_dim.max(spec.latent_channels);
        let mut channels = spec.decoder_dim;
        for &rate in &spec.decoder_rates {
            rows *= rate;
            channels /= 2;
            widest = widest.max(rows * channels);
        }
        widest
    }

    /// Device bytes of a decode of `frames` latent frames: six scratch rows, the channel latent, and both PCM buffers, F32.
    pub(crate) fn work_bytes(
        spec: &AudioVaeSpec,
        (channels, frames): (usize, usize),
    ) -> Result<usize> {
        let widest = Self::widest(spec, frames);
        Ok(4 * (6 * widest
            + channels * frames * spec.hop()
            + spec.latent_channels * frames
            + frames * spec.hop()))
    }

    fn work(&self, s: &Arc<CudaStream>, frames: usize) -> Result<AudioWork> {
        let widest = Self::widest(&self.spec, frames);
        let buffer = |n: usize| s.alloc_zeros::<f32>(n);
        Ok(AudioWork {
            a: buffer(widest)?,
            b: buffer(widest)?,
            c: buffer(widest)?,
            t: buffer(widest)?,
            acc: buffer(widest)?,
            act: buffer(widest)?,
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

    /// Static shared bytes of `conv_transpose_oc_rows_f32`: 1024 on CUDA sm >= 90, otherwise 0.
    fn transpose_static_shared(arch: &DeviceArchitecture) -> usize {
        match arch {
            DeviceArchitecture::Cuda(sm) if *sm >= 90 => 1024,
            _ => 0,
        }
    }

    /// `((shared_bytes - static_shared) / 4).min(12288)`.
    fn transpose_panel_cap(shared_bytes: usize, static_shared: usize) -> Result<usize> {
        ensure!(
            shared_bytes > static_shared,
            "transpose shared {shared_bytes} static {static_shared}"
        );
        Ok(((shared_bytes - static_shared) / 4).min(12288))
    }

    /// Production peak panel is 9216 floats.
    fn require_decoder_panel_cap(
        panel_cap: usize,
        shared_bytes: usize,
        static_shared: usize,
    ) -> Result<()> {
        ensure!(
            panel_cap >= 9216,
            "audio decoder transpose panel cap {panel_cap} shared {shared_bytes} static {static_shared}"
        );
        Ok(())
    }

    /// `time_tiles = (4 * sm_count).div_ceil(out).min(out_rows.div_ceil(256)).max(1)`.
    fn transpose_time_tiles(sm_count: usize, out: usize, out_rows: usize) -> Result<usize> {
        ensure!(
            sm_count > 0 && out > 0 && out_rows > 0,
            "transpose time tiles sm {sm_count} out {out} rows {out_rows}"
        );
        Ok(sm_count
            .checked_mul(4)
            .context("transpose sm tiles")?
            .div_ceil(out)
            .min(out_rows.div_ceil(256))
            .max(1))
    }

    /// `y [rows * stride, out]` from `x [rows, input]`, weight `[input, out * kernel]`, trim 0.
    /// Grid is `(out, time_tiles, 1)`, block `(256, 1, 1)`, dynamic shared `input * kernel * 4`.
    /// The panel length is at most `panel_cap` floats.
    fn launch_transpose_oc(
        s: &Arc<CudaStream>,
        kernel: &CudaFunction,
        up: &ConvTranspose,
        x: &CudaSlice<f32>,
        y: &CudaSlice<f32>,
        (rows, sm_count, panel_cap): (usize, usize, usize),
    ) -> Result<usize> {
        ensure!(
            rows > 0 && up.input > 0 && up.out > 0 && up.kernel > 0 && up.stride > 0,
            "transpose conv {rows} x {} -> {} kernel {} stride {}",
            up.input,
            up.out,
            up.kernel,
            up.stride
        );
        ensure!(
            up.kernel >= up.stride && (up.kernel - up.stride).is_multiple_of(2),
            "transpose conv trim-0 kernel {} stride {}",
            up.kernel,
            up.stride
        );
        let pad = (up.kernel - up.stride) / 2;
        ensure!(
            up.kernel - 2 * pad == up.stride,
            "transpose conv trim-0 pad {pad}"
        );
        let panel = up.input.checked_mul(up.kernel).context("transpose panel")?;
        ensure!(
            panel <= panel_cap,
            "transpose panel {panel} exceeds cap {panel_cap}"
        );
        let shared = u32::try_from(panel.checked_mul(4).context("transpose panel bytes")?)?;
        let out_rows = rows.checked_mul(up.stride).context("transpose out rows")?;
        let out_rows_i = i32::try_from(out_rows).context("transpose out rows")?;
        let pad_i = i32::try_from(pad).context("transpose pad")?;
        out_rows_i
            .checked_sub(1)
            .and_then(|last| last.checked_add(pad_i))
            .context("transpose t + pad")?;
        ensure!(
            !std::ptr::eq(x, y) && !std::ptr::eq(&up.weight, y) && !std::ptr::eq(&up.bias, y),
            "transpose conv aliases its output"
        );
        let x_n = rows
            .checked_mul(up.input)
            .context("transpose input extent")?;
        let y_n = out_rows
            .checked_mul(up.out)
            .context("transpose output extent")?;
        let w_n = up
            .input
            .checked_mul(up.out)
            .and_then(|n| n.checked_mul(up.kernel))
            .context("transpose weight extent")?;
        ensure!(
            x.len() >= x_n && y.len() >= y_n && up.weight.len() >= w_n && up.bias.len() >= up.out,
            "transpose conv exceeds its buffers"
        );
        let tiles = Self::transpose_time_tiles(sm_count, up.out, out_rows)?;
        let rows_i = i32::try_from(rows)?;
        let input_i = i32::try_from(up.input)?;
        let out_i = i32::try_from(up.out)?;
        let kernel_i = i32::try_from(up.kernel)?;
        let stride_i = i32::try_from(up.stride)?;
        unsafe {
            s.launch_builder(kernel)
                .arg(&address(x, s)?)
                .arg(&address(&up.weight, s)?)
                .arg(&address(&up.bias, s)?)
                .arg(&address(y, s)?)
                .arg(&rows_i)
                .arg(&input_i)
                .arg(&out_i)
                .arg(&kernel_i)
                .arg(&stride_i)
                .arg(&pad_i)
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(up.out)?, u32::try_from(tiles)?, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: shared,
                })?;
        }
        Ok(tiles)
    }

    fn conv_transpose(
        &self,
        s: &Arc<CudaStream>,
        up: &ConvTranspose,
        x: &CudaSlice<f32>,
        y: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        Self::launch_transpose_oc(
            s,
            &self.kernels.conv_transpose,
            up,
            x,
            y,
            (rows, self.sm_count, self.panel_cap),
        )?;
        Ok(())
    }

    /// `y [rows, out] = conv1d_implicit_rows_f32(x [rows, input], weight [out, input * kernel])`.
    /// A null bias stores the sum. Bias then residual use `__fadd_rn` in that order.
    fn conv_implicit(
        &self,
        s: &Arc<CudaStream>,
        c: &Conv,
        x: &CudaSlice<f32>,
        rows: usize,
        y: &CudaSlice<f32>,
        (bias, residual): (Option<&CudaSlice<f32>>, Option<&CudaSlice<f32>>),
    ) -> Result<()> {
        ensure!(
            rows > 0
                && c.kernel > 1
                && !c.kernel.is_multiple_of(2)
                && c.dilation > 0
                && c.input > 0
                && c.out > 0,
            "implicit conv1d {rows} x {} kernel {} dilation {}",
            c.input,
            c.kernel,
            c.dilation
        );
        ensure!(
            bias.is_some() || residual.is_none(),
            "residual on a bias-less convolution"
        );
        ensure!(
            !std::ptr::eq(x, y) && !std::ptr::eq(&c.weight, y),
            "implicit conv1d aliases its output"
        );
        if let Some(bias) = bias {
            ensure!(!std::ptr::eq(bias, y), "implicit conv1d aliases its output");
        }
        if let Some(residual) = residual {
            ensure!(
                !std::ptr::eq(residual, y),
                "implicit conv1d aliases its output"
            );
        }
        let rows_i = i32::try_from(rows)?;
        let input_i = i32::try_from(c.input)?;
        let out_i = i32::try_from(c.out)?;
        let kernel_i = i32::try_from(c.kernel)?;
        let dilation_i = i32::try_from(c.dilation)?;
        let span = dilation_i
            .checked_mul(kernel_i - 1)
            .context("conv1d halo span")?;
        let _ = rows_i.checked_add(span).context("conv1d halo rows")?;
        ensure!(
            rows_i <= i32::MAX - 31 && out_i <= i32::MAX - 31,
            "implicit conv1d tile {rows} x {}",
            c.out
        );
        let k_total = input_i
            .checked_mul(kernel_i)
            .context("conv1d reduced length")?;
        ensure!(
            f64::from(k_total) * 2f64.powi(-23) < 0.5,
            "implicit conv1d reduced length {k_total}"
        );
        let x_n = rows.checked_mul(c.input).context("conv1d input extent")?;
        let y_n = rows.checked_mul(c.out).context("conv1d output extent")?;
        let w_n = c
            .out
            .checked_mul(c.input)
            .and_then(|n| n.checked_mul(c.kernel))
            .context("conv1d weight extent")?;
        ensure!(
            x.len() >= x_n && y.len() >= y_n && c.weight.len() >= w_n,
            "implicit conv1d {rows} x {} -> {} kernel {} exceeds its buffers",
            c.input,
            c.out,
            c.kernel
        );
        if let Some(bias) = bias {
            ensure!(
                bias.len() >= c.out,
                "implicit conv1d bias {} channels {}",
                bias.len(),
                c.out
            );
        }
        if let Some(residual) = residual {
            ensure!(
                residual.len() >= y_n,
                "implicit conv1d residual {} values, {y_n} required",
                residual.len()
            );
        }
        let bias_ptr = match bias {
            Some(bias) => address(bias, s)?,
            None => 0u64,
        };
        let residual_ptr = match residual {
            Some(residual) => address(residual, s)?,
            None => 0u64,
        };
        unsafe {
            s.launch_builder(&self.kernels.implicit)
                .arg(&address(x, s)?)
                .arg(&address(&c.weight, s)?)
                .arg(&address(y, s)?)
                .arg(&rows_i)
                .arg(&input_i)
                .arg(&out_i)
                .arg(&kernel_i)
                .arg(&dilation_i)
                .arg(&bias_ptr)
                .arg(&residual_ptr)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows.div_ceil(32))?,
                        u32::try_from(c.out.div_ceil(32))?,
                        1,
                    ),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// `y [rows, out] = conv(x [rows, input]) + bias (+ residual)`. Kernel 1 is one F32 GEMM plus
    /// `bias_residual_f32`. A larger odd kernel adds bias and residual in its store.
    fn conv(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        c: &Conv,
        (x, rows): (&CudaSlice<f32>, usize),
        y: &CudaSlice<f32>,
        residual: Option<&CudaSlice<f32>>,
    ) -> Result<()> {
        if c.kernel == 1 {
            let k = c.input * c.kernel;
            let rows_u = u32::try_from(rows)?;
            let weight = f32_view(
                &c.weight,
                s,
                [u32::try_from(c.out)?, u32::try_from(k)?],
                [k as u64, 1],
            )?;
            blas.linear_f32(
                weight,
                f32_view(x, s, [rows_u, u32::try_from(k)?], [k as u64, 1])?,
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
        } else {
            self.conv_implicit(s, c, x, rows, y, (c.bias.as_ref(), residual))
        }
    }

    /// `y [rows, C] = activation(x [rows, C])`. Alias-free is one 12-tap ratio-2 upsample, SnakeBeta, and lowpass.
    fn activation(
        &self,
        s: &Arc<CudaStream>,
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
        ensure!(
            ratio == 2
                && taps == 12
                && rows > 0
                && channels > 0
                && rows <= (i32::MAX as usize - 516) / 2,
            "alias-free activation is 12 taps at ratio 2, got {taps} taps ratio {ratio} over {rows} x {channels}"
        );
        ensure!(
            !std::ptr::eq(x, y),
            "alias-free activation aliases its output"
        );
        let pad = taps / ratio - 1;
        let crop = pad * ratio + (taps - ratio) / 2;
        let crop_right = pad * ratio + (taps - ratio).div_ceil(2);
        ensure!(
            (rows + 2 * pad - 1) * ratio + taps - crop - crop_right == rows * ratio,
            "activation resampling of {rows} rows does not return {} rows",
            rows * ratio
        );
        let (left, right) = (taps / 2 - usize::from(taps.is_multiple_of(2)), taps / 2);
        let up_rows = rows * ratio;
        ensure!(
            (up_rows + left + right - taps) / ratio + 1 == rows,
            "lowpass of {up_rows} rows does not return {rows} rows"
        );
        unsafe {
            s.launch_builder(&self.kernels.alias_free)
                .arg(&address(x, s)?)
                .arg(&address(&a.up, s)?)
                .arg(&address(&a.down, s)?)
                .arg(&address(&a.alpha, s)?)
                .arg(&address(&a.beta, s)?)
                .arg(&address(y, s)?)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(channels)?)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows.div_ceil(256))?,
                        u32::try_from(channels)?,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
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
        self.conv((s, blas), &self.in_proj, (&w.t, rows), &w.b, None)?;
        self.conv((s, blas), &self.conv_pre, (&w.b, rows), &w.a, None)?;
        for level in &self.levels {
            let up = &level.up;
            self.conv_transpose(s, up, &w.a, &w.b, rows)?;
            rows *= up.stride;
            let c = up.out;
            let count = rows * c;
            std::mem::swap(&mut w.a, &mut w.b);
            note_swap(&w.a, &w.b)?;
            let scale = (level.blocks.len() as f32).recip();
            for (j, block) in level.blocks.iter().enumerate() {
                let mut current = &w.a;
                for ((c1, c2), (a1, a2)) in block.convs.iter().zip(&block.activations) {
                    self.activation(s, a1, (current, rows, c), &w.act)?;
                    self.conv((s, blas), c1, (&w.act, rows), &w.t, None)?;
                    self.activation(s, a2, (&w.t, rows, c), &w.act)?;
                    let target = if std::ptr::eq(current, &w.b) {
                        &w.c
                    } else {
                        &w.b
                    };
                    self.conv((s, blas), c2, (&w.act, rows), target, Some(current))?;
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
        self.activation(s, &self.post, (&w.a, rows, c), &w.act)?;
        ensure!(
            rows == samples,
            "decoded {rows} samples, expected {samples}"
        );
        self.conv((s, blas), &self.conv_post, (&w.act, rows), &w.b, None)?;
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
        EDGE_KERNEL, GRAPH_CAPTURES, Level, address, f32_view,
    };
    use crate::backend::cuda::Device;
    use crate::backend::cuda::closure::Closure;
    use crate::backend::cuda::contracts::TensorMut;
    use crate::backend::cuda::cubin;
    use crate::backend::cuda::ops::{Ops, flat};
    use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
    use crate::backend::setup::DeviceArchitecture;
    use crate::minimax_h3::{AUDIO_RESAMPLE_RATIO, AUDIO_RESAMPLE_TAPS};
    use anyhow::{Context, Result, ensure};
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
            implicit: q38.load_function("conv1d_implicit_rows_f32")?,
            transpose: q38.load_function("transpose_f32")?,
            conv_transpose: q38.load_function("conv_transpose_oc_rows_f32")?,
            snake: q38.load_function("snake_beta_rows_f32")?,
            alias_free: q38.load_function("alias_free_activation_rows_f32")?,
            add_scale: q38.load_function("add_scale_f32")?,
            clamp: q38.load_function("clamp_f32")?,
            bias_residual: vision.load_function("bias_residual_f32")?,
        };
        let sm_count = device.info.sms;
        ensure!(sm_count > 0, "audio decoder device has no multiprocessors");
        let panel_cap = AudioDecoder::transpose_panel_cap(
            device.info.shared_bytes,
            AudioDecoder::transpose_static_shared(&device.info.arch),
        )?;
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
            sm_count,
            panel_cap,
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

    fn published_audio_spec() -> AudioVaeSpec {
        AudioVaeSpec {
            encoder_dim: 64,
            encoder_rates: vec![2, 4, 4, 5, 5],
            latent_dim: 2048,
            latent_channels: 32,
            heads: 8,
            decoder_dim: 1024,
            decoder_rates: vec![5, 5, 2, 2, 2, 2, 2],
            decoder_kernels: vec![9, 9, 4, 4, 4, 4, 4],
            resblock_kernels: vec![3, 7, 11],
            resblock_dilations: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            sampling_rate: 32000,
            latents_mean: vec![0.0; 32],
            latents_std: vec![1.0; 32],
        }
    }

    /// Kernel>1 convs at `frames`: count, im2col elements, and pad elements.
    fn published_kernel_conv_counts(
        spec: &AudioVaeSpec,
        frames: usize,
    ) -> Result<(usize, usize, usize)> {
        let mut convs = 0usize;
        let mut im2col = 0usize;
        let mut pad = 0usize;
        let mut note = |rows: usize, input: usize, kernel: usize, dilation: usize| -> Result<()> {
            ensure!(
                kernel > 1 && !kernel.is_multiple_of(2) && dilation > 0 && input > 0,
                "kernel {kernel} dilation {dilation} input {input}"
            );
            let extra = dilation.checked_mul(kernel - 1).context("pad rows")?;
            let cols = rows
                .checked_mul(input)
                .and_then(|v| v.checked_mul(kernel))
                .context("im2col")?;
            let padded = rows
                .checked_add(extra)
                .and_then(|v| v.checked_mul(input))
                .context("pad")?;
            convs += 1;
            im2col = im2col.checked_add(cols).context("im2col sum")?;
            pad = pad.checked_add(padded).context("pad sum")?;
            Ok(())
        };
        let mut rows = frames;
        note(rows, spec.latent_dim, EDGE_KERNEL, 1)?;
        let mut channels = spec.decoder_dim;
        for &rate in &spec.decoder_rates {
            rows = rows.checked_mul(rate).context("rows")?;
            channels /= 2;
            for (&kernel, dilations) in spec.resblock_kernels.iter().zip(&spec.resblock_dilations) {
                for &dilation in dilations {
                    note(rows, channels, kernel, dilation)?;
                    note(rows, channels, kernel, 1)?;
                }
            }
        }
        note(rows, channels, EDGE_KERNEL, 1)?;
        Ok((convs, im2col, pad))
    }

    /// 207 latent frames, 2 channels: 127 activations, 153941760 inputs, 128 kernel>1 convs, 1080559872 im2col elements, 154597488 pad elements, work_bytes 33808896.
    #[test]
    fn alias_free_work_bytes_drops_the_upsample_buffer() -> Result<()> {
        let spec = published_audio_spec();
        let frames = 207usize;
        ensure!(spec.hop() == 800, "hop {}", spec.hop());
        ensure!(
            AUDIO_RESAMPLE_RATIO == 2 && AUDIO_RESAMPLE_TAPS == 12,
            "resample ratio {AUDIO_RESAMPLE_RATIO} taps {AUDIO_RESAMPLE_TAPS}"
        );
        ensure!(
            spec.resblock_kernels.len() == spec.resblock_dilations.len(),
            "resblock groups"
        );
        let mut per_level = 0usize;
        for dilations in &spec.resblock_dilations {
            per_level = per_level
                .checked_add(dilations.len().checked_mul(2).context("pairs")?)
                .context("pairs")?;
        }
        let mut rows = frames;
        let mut channels = spec.decoder_dim;
        let mut elements = 0usize;
        for &rate in &spec.decoder_rates {
            rows = rows.checked_mul(rate).context("rows")?;
            channels /= 2;
            let tile = per_level
                .checked_mul(rows)
                .and_then(|v| v.checked_mul(channels))
                .context("level elements")?;
            elements = elements.checked_add(tile).context("elements")?;
        }
        elements = elements
            .checked_add(rows.checked_mul(channels).context("post")?)
            .context("elements")?;
        let activations = per_level
            .checked_mul(spec.decoder_rates.len())
            .and_then(|v| v.checked_add(1))
            .context("activations")?;
        ensure!(
            activations == 127 && elements == 153_941_760 && rows == 165_600,
            "activations {activations} elements {elements} rows {rows}"
        );
        ensure!(
            rows.div_ceil(256) == 647,
            "post grid {}",
            rows.div_ceil(256)
        );
        let (convs, im2col, pad) = published_kernel_conv_counts(&spec, frames)?;
        ensure!(
            convs == 128 && im2col == 1_080_559_872 && pad == 154_597_488,
            "convs {convs} im2col {im2col} pad {pad}"
        );
        ensure!(
            AudioDecoder::work_bytes(&spec, (2, frames))? == 33_808_896,
            "work_bytes"
        );
        Ok(())
    }

    /// 63 residual convs at 207 frames. convs2 y read+write is 610467840 bytes. Kernel>1 bias fusion removes 127 launches and 1222631424 y bytes per channel.
    fn published_residual_shapes(
        spec: &AudioVaeSpec,
        frames: usize,
    ) -> Result<Vec<(usize, usize, usize)>> {
        let mut rows = frames;
        let mut channels = spec.decoder_dim;
        let mut shapes = Vec::new();
        for &rate in &spec.decoder_rates {
            rows = rows.checked_mul(rate).context("residual rows")?;
            channels /= 2;
            for (&kernel, dilations) in spec.resblock_kernels.iter().zip(&spec.resblock_dilations) {
                for _ in dilations {
                    shapes.push((rows, channels, kernel));
                }
            }
        }
        Ok(shapes)
    }

    /// Fusing every kernel>1 bias removes 127 launches and 1222631424 bytes of y traffic per channel.
    #[test]
    fn residual_epilogue_drops_bias_residual_traffic() -> Result<()> {
        let spec = published_audio_spec();
        let frames = 207usize;
        let shapes = published_residual_shapes(&spec, frames)?;
        ensure!(shapes.len() == 63, "residual convs {}", shapes.len());
        let levels = [
            (1035usize, 512usize),
            (5175, 256),
            (10350, 128),
            (20700, 64),
            (41400, 32),
            (82800, 16),
            (165600, 8),
        ];
        let mut elements = 0usize;
        for (i, &(rows, channels)) in levels.iter().enumerate() {
            for &kernel in [3usize, 7, 11].iter() {
                let n = shapes
                    .iter()
                    .filter(|shape| shape.0 == rows && shape.1 == channels && shape.2 == kernel)
                    .count();
                ensure!(n == 3, "level {i} kernel {kernel} count {n}");
            }
            elements = elements
                .checked_add(
                    rows.checked_mul(channels)
                        .and_then(|n| n.checked_mul(9))
                        .context("level elements")?,
                )
                .context("residual elements")?;
        }
        ensure!(elements == 76_308_480, "residual elements {elements}");
        let y_bytes = elements.checked_mul(8).context("residual bytes")?;
        ensure!(y_bytes == 610_467_840, "residual y bytes {y_bytes}");
        let conv_pre = frames
            .checked_mul(spec.decoder_dim)
            .and_then(|n| n.checked_mul(8))
            .context("conv_pre")?;
        ensure!(conv_pre == 1_695_744, "conv_pre {conv_pre}");
        let removed = y_bytes
            .checked_mul(2)
            .and_then(|n| n.checked_add(conv_pre))
            .context("removed bytes")?;
        ensure!(removed == 1_222_631_424, "removed y bytes {removed}");
        ensure!(
            removed.checked_mul(2).context("stereo")? == 2_445_262_848,
            "stereo removed bytes"
        );
        let launches = 1 + shapes.len() * 2;
        ensure!(launches == 127, "removed launches {launches}");
        ensure!(1 + shapes.len() * 2 + 1 == 128, "kernel>1 convs stay");
        let conv_post = 165_600usize * 8;
        ensure!(conv_post == 1_324_800, "conv_post {conv_post}");
        let in_proj = frames
            .checked_mul(spec.latent_dim)
            .and_then(|n| n.checked_mul(8))
            .context("in_proj")?;
        ensure!(in_proj == 3_391_488, "in_proj {in_proj}");
        ensure!(
            shapes
                .iter()
                .filter(|shape| **shape == (5175, 256, 11))
                .count()
                == 3,
            "5175 x 256 kernel 11"
        );
        Ok(())
    }

    /// shared_bytes 49152 and static 1024 yield cap 12032. 12033 is above that cap.
    #[test]
    fn transpose_panel_cap_reserves_sm90_static_shared() -> Result<()> {
        let cuda = |sm: u32| DeviceArchitecture::Cuda(sm);
        ensure!(
            AudioDecoder::transpose_static_shared(&cuda(75)) == 0
                && AudioDecoder::transpose_static_shared(&cuda(80)) == 0
                && AudioDecoder::transpose_static_shared(&cuda(86)) == 0
                && AudioDecoder::transpose_static_shared(&cuda(89)) == 0,
            "static shared below sm90"
        );
        ensure!(
            AudioDecoder::transpose_static_shared(&cuda(90)) == 1024
                && AudioDecoder::transpose_static_shared(&cuda(120)) == 1024,
            "static shared at sm90"
        );
        ensure!(
            AudioDecoder::transpose_static_shared(&DeviceArchitecture::Hip("gfx1100".into())) == 0
                && AudioDecoder::transpose_static_shared(&DeviceArchitecture::Tpu("v4".into()))
                    == 0,
            "static shared off CUDA"
        );
        let below = AudioDecoder::transpose_panel_cap(49_152, 0)?;
        let sm90 = AudioDecoder::transpose_panel_cap(49_152, 1024)?;
        ensure!(below == 12_288, "cap below sm90 {below}");
        ensure!(sm90 == 12_032, "cap at sm90 {sm90}");
        ensure!(sm90 < 12_033, "12033 exceeds the sm90 cap");
        ensure!(sm90 < 12_288, "12288 exceeds the sm90 cap");
        ensure!(12_288 <= below, "12288 fits below sm90");
        ensure!(9_216 <= sm90, "production peak fits sm90");
        ensure!(9_216 <= below, "production peak fits below sm90");
        ensure!(
            AudioDecoder::transpose_panel_cap(0, 0).is_err()
                && AudioDecoder::transpose_panel_cap(1_024, 1_024).is_err()
                && AudioDecoder::transpose_panel_cap(1_023, 1_024).is_err(),
            "shared_bytes must exceed static"
        );
        let small = AudioDecoder::transpose_panel_cap(32_768, 0)?;
        ensure!(small == 8_192, "small cap {small}");
        ensure!(
            AudioDecoder::require_decoder_panel_cap(small, 32_768, 0).is_err()
                && AudioDecoder::require_decoder_panel_cap(9_215, 49_152, 1_024).is_err()
                && AudioDecoder::require_decoder_panel_cap(9_216, 49_152, 1_024).is_ok()
                && AudioDecoder::require_decoder_panel_cap(sm90, 49_152, 1_024).is_ok(),
            "production cap floor 9216"
        );
        Ok(())
    }

    #[derive(Copy, Clone)]
    struct AliasFreeLaunch<'a> {
        s: &'a Arc<CudaStream>,
        x: &'a CudaSlice<f32>,
        up_filter: &'a CudaSlice<f32>,
        down_filter: &'a CudaSlice<f32>,
        alpha: &'a CudaSlice<f32>,
        beta: &'a CudaSlice<f32>,
        rows: usize,
        channels: usize,
    }

    fn alias_free_signal(rows: usize, channels: usize) -> Vec<f32> {
        let mut x = vec![0f32; rows * channels];
        for (t, row) in x.chunks_mut(channels).enumerate() {
            for (c, value) in row.iter_mut().enumerate() {
                let n = (t * 17 + c * 13 + 3) % 97;
                *value = (n as f32) * 0.015f32 - 0.4f32;
            }
        }
        x
    }

    fn alias_free_taps(seed: i32) -> Vec<f32> {
        (0..AUDIO_RESAMPLE_TAPS)
            .map(|k| ((k as i32 * seed + 5) % 19) as f32 * 0.02f32 - 0.11f32)
            .collect()
    }

    fn launch_alias_free_reference(
        launch: &AliasFreeLaunch<'_>,
        (up, snake, down): (&CudaFunction, &CudaFunction, &CudaFunction),
        up_buf: &CudaSlice<f32>,
        y: &CudaSlice<f32>,
    ) -> Result<()> {
        let AliasFreeLaunch {
            s,
            x,
            up_filter,
            down_filter,
            alpha,
            beta,
            rows,
            channels,
        } = *launch;
        let ratio = AUDIO_RESAMPLE_RATIO;
        let taps = AUDIO_RESAMPLE_TAPS;
        let pad = taps / ratio - 1;
        let crop = pad * ratio + (taps - ratio) / 2;
        let left = taps / 2 - usize::from(taps.is_multiple_of(2));
        let up_rows = rows * ratio;
        let scale = ratio as f32;
        unsafe {
            s.launch_builder(up)
                .arg(&address(x, s)?)
                .arg(&address(up_filter, s)?)
                .arg(&address(up_buf, s)?)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(channels)?)
                .arg(&i32::try_from(taps)?)
                .arg(&i32::try_from(ratio)?)
                .arg(&i32::try_from(pad)?)
                .arg(&i32::try_from(crop)?)
                .arg(&scale)
                .launch(flat(up_rows * channels))?;
            s.launch_builder(snake)
                .arg(&address(up_buf, s)?)
                .arg(&address(alpha, s)?)
                .arg(&address(beta, s)?)
                .arg(&address(up_buf, s)?)
                .arg(&i64::try_from(up_rows * channels)?)
                .arg(&i32::try_from(channels)?)
                .launch(flat(up_rows * channels))?;
            s.launch_builder(down)
                .arg(&address(up_buf, s)?)
                .arg(&address(down_filter, s)?)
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

    fn launch_alias_free_fused(
        launch: &AliasFreeLaunch<'_>,
        kernel: &CudaFunction,
        y: &CudaSlice<f32>,
    ) -> Result<()> {
        let AliasFreeLaunch {
            s,
            x,
            up_filter,
            down_filter,
            alpha,
            beta,
            rows,
            channels,
        } = *launch;
        unsafe {
            s.launch_builder(kernel)
                .arg(&address(x, s)?)
                .arg(&address(up_filter, s)?)
                .arg(&address(down_filter, s)?)
                .arg(&address(alpha, s)?)
                .arg(&address(beta, s)?)
                .arg(&address(y, s)?)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(channels)?)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows.div_ceil(256))?,
                        u32::try_from(channels)?,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Bitwise against fir_upsample, snake, and fir_downsample, including both edges and the 256-row seam.
    #[test]
    #[ignore = "requires the GPU"]
    fn alias_free_activation_matches_three_kernels() -> Result<()> {
        let device = Device::new(0)?;
        let s = &device.stream;
        let q38 = cubin::module(s.context(), "q38_common")?;
        let up = q38.load_function("fir_upsample_rows_f32")?;
        let snake = q38.load_function("snake_beta_rows_f32")?;
        let down = q38.load_function("fir_downsample_rows_f32")?;
        let fused = q38.load_function("alias_free_activation_rows_f32")?;
        let shapes = [
            (1usize, 3usize),
            (2, 3),
            (13, 8),
            (255, 5),
            (256, 5),
            (257, 5),
            (5175, 256),
        ];
        for (rows, channels) in shapes {
            let up_h = alias_free_taps(7);
            let down_h = alias_free_taps(3);
            let alpha_h: Vec<f32> = (0..channels)
                .map(|c| 0.02f32 + (c % 9) as f32 * 0.01f32)
                .collect();
            let beta_h: Vec<f32> = (0..channels)
                .map(|c| -0.15f32 + (c % 7) as f32 * 0.03f32)
                .collect();
            let x = s.clone_htod(&alias_free_signal(rows, channels))?;
            let up_filter = s.clone_htod(&up_h)?;
            let down_filter = s.clone_htod(&down_h)?;
            let alpha = s.clone_htod(&alpha_h)?;
            let beta = s.clone_htod(&beta_h)?;
            let up_buf = s.alloc_zeros::<f32>(rows * AUDIO_RESAMPLE_RATIO * channels)?;
            let y_ref = s.alloc_zeros::<f32>(rows * channels)?;
            let y_fused = s.alloc_zeros::<f32>(rows * channels)?;
            let launch = AliasFreeLaunch {
                s,
                x: &x,
                up_filter: &up_filter,
                down_filter: &down_filter,
                alpha: &alpha,
                beta: &beta,
                rows,
                channels,
            };
            launch_alias_free_reference(&launch, (&up, &snake, &down), &up_buf, &y_ref)?;
            launch_alias_free_fused(&launch, &fused, &y_fused)?;
            s.synchronize().context("alias-free reference")?;
            let reference = s.clone_dtoh(&y_ref)?;
            let got = s.clone_dtoh(&y_fused)?;
            ensure!(
                reference.len() == rows * channels
                    && reference.iter().all(|v| v.is_finite())
                    && reference.iter().any(|v| v.to_bits() != 0)
                    && same_bits(&got, &reference),
                "fused activation differs at {rows} x {channels}"
            );
            let mut down_bad = down_h.clone();
            down_bad[0] += 0.25f32;
            ensure!(
                down_bad[0].to_bits() != down_h[0].to_bits(),
                "lowpass control did not change"
            );
            let down_mut = s.clone_htod(&down_bad)?;
            let y_bad = s.alloc_zeros::<f32>(rows * channels)?;
            let mutated = AliasFreeLaunch {
                down_filter: &down_mut,
                ..launch
            };
            launch_alias_free_fused(&mutated, &fused, &y_bad)?;
            s.synchronize().context("alias-free control")?;
            let bad = s.clone_dtoh(&y_bad)?;
            ensure!(
                bad.iter().all(|v| v.is_finite()) && !same_bits(&bad, &reference),
                "changed lowpass tap matched at {rows} x {channels}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn cuobjdump_bin() -> std::path::PathBuf {
        if let Some(home) = std::env::var_os("CUDA_HOME") {
            let candidate = std::path::Path::new(&home).join("bin/cuobjdump");
            if candidate.is_file() {
                return candidate;
            }
        }
        std::path::PathBuf::from("cuobjdump")
    }

    #[cfg(feature = "cuda")]
    fn resource_field(block: &str, name: &str) -> Result<u32> {
        let mut words = block.split_whitespace();
        while let Some(word) = words.next() {
            if let Some(rest) = word.strip_prefix(name) {
                if !rest.is_empty() {
                    return rest.parse().with_context(|| format!("bad {name}"));
                }
                let next = words.next().with_context(|| format!("missing {name}"))?;
                return next.parse().with_context(|| format!("bad {name}"));
            }
        }
        anyhow::bail!("missing {name}")
    }

    #[cfg(feature = "cuda")]
    fn function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32, u32)> {
        let markers = [
            format!("Function {function}:"),
            format!("Function : {function}"),
        ];
        let rest = markers
            .iter()
            .find_map(|marker| dump.find(marker).map(|start| &dump[start + marker.len()..]))
            .with_context(|| format!("{function} resources"))?;
        let end = ["\nFunction ", "\nFunction :"]
            .iter()
            .filter_map(|marker| rest.find(marker))
            .min()
            .unwrap_or(rest.len());
        let block = &rest[..end];
        Ok((
            resource_field(block, "REG:")?,
            resource_field(block, "STACK:")?,
            resource_field(block, "SHARED:")?,
            resource_field(block, "LOCAL:")?,
        ))
    }

    /// STACK 0 and LOCAL 0. SHARED is 2096 below sm_90 and 3120 at sm_90 and above.
    #[cfg(feature = "cuda")]
    #[test]
    fn alias_free_activation_cubin_is_spill_free() -> Result<()> {
        let sms = cubin::arches();
        ensure!(!sms.is_empty(), "alias-free cubin missing");
        for &sm in sms {
            let bytes = cubin::bytes("q38_common", sm)
                .with_context(|| format!("q38_common cubin sm_{sm}"))?;
            let path =
                std::env::temp_dir().join(format!("alias-free-{}-{sm}.cubin", std::process::id()));
            std::fs::write(&path, bytes).context("alias-free cubin")?;
            let resources = std::process::Command::new(cuobjdump_bin())
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump resources")?;
            let _ = std::fs::remove_file(&path);
            let usage = String::from_utf8_lossy(&resources.stdout);
            let usage_err = String::from_utf8_lossy(&resources.stderr);
            ensure!(
                resources.status.success(),
                "cuobjdump resources sm_{sm} status {} {usage_err}",
                resources.status
            );
            let (reg, stack, shared, local) =
                function_resources(&usage, "alias_free_activation_rows_f32")
                    .with_context(|| format!("sm_{sm} alias_free_activation_rows_f32"))?;
            // sm_90 and sm_120 cuobjdump SHARED is 2096 + 1024.
            let shared_expect = if sm >= 90 { 3120 } else { 2096 };
            ensure!(
                stack == 0 && local == 0 && shared == shared_expect,
                "sm_{sm} alias_free_activation_rows_f32 REG={reg} STACK={stack} SHARED={shared} LOCAL={local}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "rocm")]
    fn rocm_llvm_bin(tool: &str) -> std::path::PathBuf {
        for var in ["HIP_HOME", "ROCM_PATH"] {
            if let Some(home) = std::env::var_os(var) {
                for rel in [format!("llvm/bin/{tool}"), format!("bin/{tool}")] {
                    let candidate = std::path::Path::new(&home).join(rel);
                    if candidate.is_file() {
                        return candidate;
                    }
                }
            }
        }
        if let Some(paths) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&paths) {
                let direct = dir.join(tool);
                if direct.is_file() {
                    return direct;
                }
                if let Some(parent) = dir.parent() {
                    let llvm = parent.join("llvm/bin").join(tool);
                    if llvm.is_file() {
                        return llvm;
                    }
                }
            }
        }
        std::path::PathBuf::from(tool)
    }

    #[cfg(feature = "rocm")]
    fn rocm_kernel_disasm<'a>(dump: &'a str, name: &str) -> Option<&'a str> {
        let marker = format!("<{name}>:\n");
        let start = dump.find(&marker)? + marker.len();
        let rest = &dump[start..];
        let end = rest
            .lines()
            .scan(0usize, |offset, line| {
                let pos = *offset;
                *offset += line.len() + 1;
                Some((pos, line))
            })
            .find(|(_, line)| line.ends_with(">:") && line.contains('<'))
            .map(|(pos, _)| pos)
            .unwrap_or(rest.len());
        Some(&rest[..end])
    }

    #[cfg(feature = "rocm")]
    fn rocm_segment_sizes(notes: &str, name: &str) -> Result<(u32, u32)> {
        let block = notes
            .split("\n  - .")
            .find(|chunk| {
                chunk
                    .lines()
                    .any(|line| line.trim().strip_prefix(".name:").map(str::trim) == Some(name))
            })
            .with_context(|| format!("{name} missing from llvm-readelf --notes"))?;
        let field = |key: &str| -> Result<u32> {
            block
                .lines()
                .find_map(|line| {
                    line.trim()
                        .strip_prefix(key)
                        .and_then(|rest| rest.trim().parse().ok())
                })
                .with_context(|| format!("missing {key} for {name}"))
        };
        Ok((
            field(".private_segment_fixed_size:")?,
            field(".group_segment_fixed_size:")?,
        ))
    }

    /// Private segment 0, no scratch loads or stores, group segment 2096.
    #[cfg(feature = "rocm")]
    #[test]
    fn alias_free_activation_hsaco_is_spill_free() -> Result<()> {
        let arches = cubin::rocm_arches();
        ensure!(!arches.is_empty(), "alias-free hsaco missing");
        for arch in arches {
            let bytes = cubin::rocm_bytes("q38_common", arch)
                .with_context(|| format!("q38_common hsaco {arch}"))?;
            let pid = std::process::id();
            let hsaco = std::env::temp_dir().join(format!("alias-free-{pid}-{arch}.hsaco"));
            let elf = std::env::temp_dir().join(format!("alias-free-{pid}-{arch}.elf"));
            std::fs::write(&hsaco, bytes).context("write alias-free hsaco")?;
            let unbundle = std::process::Command::new(rocm_llvm_bin("clang-offload-bundler"))
                .arg("--type=o")
                .arg(format!("--targets=hipv4-amdgcn-amd-amdhsa--{arch}"))
                .arg(format!("--input={}", hsaco.display()))
                .arg(format!("--output={}", elf.display()))
                .arg("--unbundle")
                .output()
                .context("clang-offload-bundler")?;
            let _ = std::fs::remove_file(&hsaco);
            ensure!(
                unbundle.status.success(),
                "clang-offload-bundler {arch} failed: {}",
                String::from_utf8_lossy(&unbundle.stderr)
            );
            let disasm = std::process::Command::new(rocm_llvm_bin("llvm-objdump"))
                .arg("--disassemble")
                .arg(format!("--mcpu={arch}"))
                .arg(&elf)
                .output()
                .context("llvm-objdump")?;
            let notes = std::process::Command::new(rocm_llvm_bin("llvm-readelf"))
                .arg("--notes")
                .arg(&elf)
                .output()
                .context("llvm-readelf")?;
            let _ = std::fs::remove_file(&elf);
            ensure!(
                disasm.status.success() && notes.status.success(),
                "llvm-objdump/llvm-readelf {arch} failed"
            );
            let disasm_text = String::from_utf8_lossy(&disasm.stdout);
            let notes_text = String::from_utf8_lossy(&notes.stdout);
            let body = rocm_kernel_disasm(&disasm_text, "alias_free_activation_rows_f32")
                .context("alias_free_activation_rows_f32 missing from llvm-objdump")?;
            let scratch =
                body.matches("scratch_load").count() + body.matches("scratch_store").count();
            let (private, group) =
                rocm_segment_sizes(&notes_text, "alias_free_activation_rows_f32")?;
            ensure!(
                private == 0 && scratch == 0 && group == 2096,
                "{arch} alias_free_activation_rows_f32 PRIV={private} GROUP={group} SCRATCH={scratch}"
            );
        }
        Ok(())
    }

    fn implicit_conv_products(
        x: &[f32],
        weight: &[f32],
        rows: usize,
        input: usize,
        out: usize,
        kernel: usize,
        dilation: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = input * kernel;
        let pad = dilation * (kernel - 1) / 2;
        let mut acc = vec![0f64; rows * out];
        let mut abs = vec![0f64; rows * out];
        for o in 0..out {
            for c in 0..input {
                for tap in 0..kernel {
                    let wv = f64::from(weight[o * n + c * kernel + tap]);
                    for t in 0..rows {
                        let src = t as isize + tap as isize * dilation as isize - pad as isize;
                        if src < 0 || src as usize >= rows {
                            continue;
                        }
                        let prod = f64::from(x[src as usize * input + c]) * wv;
                        let i = t * out + o;
                        acc[i] += prod;
                        abs[i] += prod.abs();
                    }
                }
            }
        }
        (acc, abs)
    }

    fn contraction_holds(y: &[f32], acc: &[f64], abs: &[f64], n: usize) -> Result<bool> {
        let nd = n as f64;
        let eps = 2f64.powi(-23);
        let gamma = (nd * eps) / (1.0 - nd * eps);
        ensure!(
            y.len() == acc.len() && y.len() == abs.len() && nd * eps < 0.5,
            "contraction lengths"
        );
        let mut holds = true;
        for i in 0..y.len() {
            ensure!(y[i].is_finite(), "non-finite output {i}");
            let inside = if abs[i] == 0.0 {
                acc[i] == 0.0 && y[i] == 0.0
            } else {
                (f64::from(y[i]) - acc[i]).abs() <= gamma * abs[i]
            };
            if !inside {
                holds = false;
            }
        }
        Ok(holds)
    }

    fn implicit_signal(
        rows: usize,
        input: usize,
        out: usize,
        kernel: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut x = vec![0f32; rows * input];
        for (t, row) in x.chunks_mut(input).enumerate() {
            for (c, value) in row.iter_mut().enumerate() {
                let n = (t * 17 + c * 13 + 3) % 97;
                *value = (n as f32) * 0.015f32 - 0.4f32;
            }
        }
        let n = input * kernel;
        let mut weight = vec![0f32; out * n];
        for (o, row) in weight.chunks_mut(n).enumerate() {
            for (r, value) in row.iter_mut().enumerate() {
                let m = (o * 19 + r * 11 + 5) % 89;
                *value = (m as f32) * 0.02f32 - 0.3f32;
            }
        }
        (x, weight)
    }

    fn launch_implicit(
        s: &Arc<CudaStream>,
        kernel_fn: &CudaFunction,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        y: &CudaSlice<f32>,
        (rows, input, out, kernel, dilation): (usize, usize, usize, usize, usize),
        (bias, residual): (u64, u64),
    ) -> Result<()> {
        unsafe {
            s.launch_builder(kernel_fn)
                .arg(&address(x, s)?)
                .arg(&address(weight, s)?)
                .arg(&address(y, s)?)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(input)?)
                .arg(&i32::try_from(out)?)
                .arg(&i32::try_from(kernel)?)
                .arg(&i32::try_from(dilation)?)
                .arg(&bias)
                .arg(&residual)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows.div_ceil(32))?,
                        u32::try_from(out.div_ceil(32))?,
                        1,
                    ),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// F64 product sum in ascending r. The rows=1 shape reads only the center tap. The 32/33 pair crosses the tile.
    #[test]
    #[ignore = "requires the GPU"]
    fn conv1d_implicit_matches_f64_products() -> Result<()> {
        let device = Device::new(0)?;
        let s = &device.stream;
        let q38 = cubin::module(s.context(), "q38_common")?;
        let implicit = q38.load_function("conv1d_implicit_rows_f32")?;
        let shapes = [
            (1usize, 1usize, 1usize, 3usize, 1usize),
            (2, 5, 4, 7, 3),
            (13, 8, 8, 11, 5),
            (32, 5, 64, 7, 1),
            (33, 5, 64, 7, 1),
            (207, 2048, 1024, 7, 1),
            (5175, 256, 256, 11, 5),
            (165600, 8, 1, 7, 1),
        ];
        for (rows, input, out, kernel, dilation) in shapes {
            let n = input * kernel;
            ensure!((n as f64) * 2f64.powi(-23) < 0.5, "reduced length {n}");
            let (x_h, w_h) = implicit_signal(rows, input, out, kernel);
            let x = s.clone_htod(&x_h)?;
            let weight = s.clone_htod(&w_h)?;
            let y = s.alloc_zeros::<f32>(rows * out)?;
            launch_implicit(
                s,
                &implicit,
                &x,
                &weight,
                &y,
                (rows, input, out, kernel, dilation),
                (0u64, 0u64),
            )?;
            s.synchronize().context("implicit conv")?;
            let got = s.clone_dtoh(&y)?;
            let (acc, abs) = implicit_conv_products(&x_h, &w_h, rows, input, out, kernel, dilation);
            if rows == 1 && input == 1 && out == 1 && kernel == 3 && dilation == 1 {
                let only = f64::from(x_h[0]) * f64::from(w_h[1]);
                ensure!(acc[0] == only && abs[0] == only.abs(), "rows=1 halo oracle");
            }
            ensure!(
                acc.iter().any(|v| *v != 0.0) && contraction_holds(&got, &acc, &abs, n)?,
                "implicit conv outside the contraction at {rows} x {input} -> {out} k{kernel} d{dilation}"
            );
            if rows == 32 && input == 5 && out == 64 && kernel == 7 && dilation == 1 {
                let mut w_bad = w_h.clone();
                w_bad[0] += 0.25f32;
                ensure!(w_bad[0].is_finite(), "control weight");
                let weight_bad = s.clone_htod(&w_bad)?;
                let y_bad = s.alloc_zeros::<f32>(rows * out)?;
                launch_implicit(
                    s,
                    &implicit,
                    &x,
                    &weight_bad,
                    &y_bad,
                    (rows, input, out, kernel, dilation),
                    (0u64, 0u64),
                )?;
                s.synchronize().context("implicit conv control")?;
                let bad = s.clone_dtoh(&y_bad)?;
                ensure!(
                    !contraction_holds(&bad, &acc, &abs, n)?,
                    "weight element 0 stayed inside the contraction"
                );
            }
        }
        let (rows, input, out, kernel, dilation) = (2usize, 5usize, 4usize, 7usize, 3usize);
        let n = input * kernel;
        let pad = dilation * (kernel - 1) / 2;
        let (x_h, w_h) = implicit_signal(rows, input, out, kernel);
        let x = s.clone_htod(&x_h)?;
        let weight = s.clone_htod(&w_h)?;
        let y = s.alloc_zeros::<f32>(rows * out)?;
        let padded_n = (rows + 2 * pad) * input;
        let padded = s.alloc_zeros::<f32>(padded_n)?;
        let columns = s.alloc_zeros::<f32>(rows * n)?;
        let pad_fn = q38.load_function("pad_rows_n_f32")?;
        let im2col = q38.load_function("conv_im2col_f32")?;
        unsafe {
            s.launch_builder(&pad_fn)
                .arg(&address(&x, s)?)
                .arg(&address(&padded, s)?)
                .arg(&(rows as i64))
                .arg(&(pad as i64))
                .arg(&(input as i64))
                .launch(flat(padded_n))?;
            s.launch_builder(&im2col)
                .arg(&address(&padded, s)?)
                .arg(&address(&columns, s)?)
                .arg(&(rows as i64))
                .arg(&i32::try_from(input)?)
                .arg(&i32::try_from(kernel)?)
                .arg(&i32::try_from(dilation)?)
                .launch(flat(rows * n))?;
        }
        let runtime = std::env::temp_dir().join(format!("ff-h3-audio-conv-{}", std::process::id()));
        std::fs::create_dir_all(&runtime)?;
        let _remove = RemoveDir(runtime.clone());
        let ops = Ops::new(&device.ctx)?;
        let blas = super::super::open_blas(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "h3 audio conv".into())),
        )?;
        ensure!(
            Arc::ptr_eq(s, blas.stream()),
            "conv stream is not the cuBLAS stream"
        );
        let rows_u = u32::try_from(rows)?;
        blas.linear_f32(
            f32_view(&weight, s, [out as u32, n as u32], [n as u64, 1])?,
            f32_view(&columns, s, [rows_u, n as u32], [n as u64, 1])?,
            &mut TensorMut(f32_view(&y, s, [rows_u, out as u32], [out as u64, 1])?),
        )?;
        s.synchronize().context("im2col gemm")?;
        let gemm = s.clone_dtoh(&y)?;
        let (acc, abs) = implicit_conv_products(&x_h, &w_h, rows, input, out, kernel, dilation);
        ensure!(
            contraction_holds(&gemm, &acc, &abs, n)?,
            "pad im2col gemm outside the contraction"
        );
        Ok(())
    }

    fn epilogue_bias(out: usize) -> Vec<f32> {
        (0..out).map(|o| (o as f32) * 0.01f32 - 0.05f32).collect()
    }

    fn epilogue_residual(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + 3) % 97) as f32 * 0.01f32 - 0.2f32)
            .collect()
    }

    fn launch_bias_residual(
        s: &Arc<CudaStream>,
        kernel: &CudaFunction,
        y: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        residual: u64,
        (count, channels): (usize, usize),
    ) -> Result<()> {
        unsafe {
            s.launch_builder(kernel)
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

    fn epilogue_pair(
        s: &Arc<CudaStream>,
        (implicit, bias_residual): (&CudaFunction, &CudaFunction),
        (x, weight, bias): (&CudaSlice<f32>, &CudaSlice<f32>, &CudaSlice<f32>),
        residual: Option<&CudaSlice<f32>>,
        (rows, input, out, kernel, dilation): (usize, usize, usize, usize, usize),
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = rows * out;
        let y = s.alloc_zeros::<f32>(n)?;
        let y_ref = s.alloc_zeros::<f32>(n)?;
        let residual_ptr = match residual {
            Some(residual) => address(residual, s)?,
            None => 0u64,
        };
        launch_implicit(
            s,
            implicit,
            x,
            weight,
            &y,
            (rows, input, out, kernel, dilation),
            (address(bias, s)?, residual_ptr),
        )?;
        launch_implicit(
            s,
            implicit,
            x,
            weight,
            &y_ref,
            (rows, input, out, kernel, dilation),
            (0u64, 0u64),
        )?;
        launch_bias_residual(s, bias_residual, &y_ref, bias, residual_ptr, (n, out))?;
        s.synchronize().context("implicit epilogue")?;
        Ok((s.clone_dtoh(&y)?, s.clone_dtoh(&y_ref)?))
    }

    fn epilogue_shape(
        s: &Arc<CudaStream>,
        kernels: (&CudaFunction, &CudaFunction),
        (rows, input, out, kernel, dilation): (usize, usize, usize, usize, usize),
        with_residual: bool,
    ) -> Result<()> {
        let (x_h, w_h) = implicit_signal(rows, input, out, kernel);
        let bias_h = epilogue_bias(out);
        let residual_h = epilogue_residual(rows * out);
        let x = s.clone_htod(&x_h)?;
        let weight = s.clone_htod(&w_h)?;
        let bias = s.clone_htod(&bias_h)?;
        let residual = s.clone_htod(&residual_h)?;
        let (fused, reference) = epilogue_pair(
            s,
            kernels,
            (&x, &weight, &bias),
            with_residual.then_some(&residual),
            (rows, input, out, kernel, dilation),
        )?;
        ensure!(
            same_bits(&fused, &reference),
            "epilogue {rows} x {input} -> {out} k{kernel} d{dilation} residual {with_residual}"
        );
        Ok(())
    }

    fn differs_on_channel(before: &[f32], after: &[f32], out: usize, channel: usize) -> bool {
        before.len() == after.len()
            && !before.is_empty()
            && before.len().is_multiple_of(out)
            && before
                .chunks(out)
                .zip(after.chunks(out))
                .any(|(left, right)| left[channel].to_bits() != right[channel].to_bits())
            && before
                .chunks(out)
                .zip(after.chunks(out))
                .all(|(left, right)| {
                    left.iter()
                        .zip(right)
                        .enumerate()
                        .all(|(o, (a, b))| o == channel || a.to_bits() == b.to_bits())
                })
    }

    fn differs_only_at(before: &[f32], after: &[f32], index: usize) -> bool {
        before.len() == after.len()
            && index < before.len()
            && before[index].to_bits() != after[index].to_bits()
            && before
                .iter()
                .zip(after)
                .enumerate()
                .all(|(i, (a, b))| i == index || a.to_bits() == b.to_bits())
    }

    /// Bias-only and bias-plus-residual stores match a null-bias conv followed by `bias_residual_f32`.
    #[test]
    #[ignore = "requires the GPU"]
    fn conv1d_implicit_epilogue_matches_bias_residual() -> Result<()> {
        let device = Device::new(0)?;
        let s = &device.stream;
        let q38 = cubin::module(s.context(), "q38_common")?;
        let vision = cubin::module(s.context(), "vision_ops")?;
        let implicit = q38.load_function("conv1d_implicit_rows_f32")?;
        let bias_residual = vision.load_function("bias_residual_f32")?;
        let kernels = (&implicit, &bias_residual);
        let (rows, input, out, kernel, dilation) = (33usize, 5usize, 40usize, 3usize, 1usize);
        let (x_h, w_h) = implicit_signal(rows, input, out, kernel);
        let bias_h = epilogue_bias(out);
        let n = rows * out;
        let residual_h = epilogue_residual(n);
        let x = s.clone_htod(&x_h)?;
        let weight = s.clone_htod(&w_h)?;
        let bias = s.clone_htod(&bias_h)?;
        let residual = s.clone_htod(&residual_h)?;
        let shape = (rows, input, out, kernel, dilation);
        let (fused_bias, ref_bias) = epilogue_pair(s, kernels, (&x, &weight, &bias), None, shape)?;
        ensure!(same_bits(&fused_bias, &ref_bias), "bias-only store");
        let (fused_both, ref_both) =
            epilogue_pair(s, kernels, (&x, &weight, &bias), Some(&residual), shape)?;
        ensure!(same_bits(&fused_both, &ref_both), "bias+residual store");
        let mut bias_p = bias_h;
        bias_p[0] += 0.25f32;
        ensure!(bias_p[0].is_finite(), "bias control");
        let bias_moved = s.clone_htod(&bias_p)?;
        let (fused_bias_p, ref_bias_p) =
            epilogue_pair(s, kernels, (&x, &weight, &bias_moved), None, shape)?;
        ensure!(
            same_bits(&fused_bias_p, &ref_bias_p)
                && differs_on_channel(&fused_bias, &fused_bias_p, out, 0),
            "bias perturbation"
        );
        let (fused_both_p, ref_both_p) = epilogue_pair(
            s,
            kernels,
            (&x, &weight, &bias_moved),
            Some(&residual),
            shape,
        )?;
        ensure!(
            same_bits(&fused_both_p, &ref_both_p)
                && differs_on_channel(&fused_both, &fused_both_p, out, 0),
            "bias perturbation on the residual store"
        );
        let mut residual_p = residual_h;
        let index = out + 2;
        residual_p[index] += 0.25f32;
        ensure!(residual_p[index].is_finite(), "residual control");
        let residual_moved = s.clone_htod(&residual_p)?;
        let (fused_bias_r, ref_bias_r) =
            epilogue_pair(s, kernels, (&x, &weight, &bias), None, shape)?;
        ensure!(
            same_bits(&fused_bias_r, &ref_bias_r) && same_bits(&fused_bias_r, &fused_bias),
            "residual perturbation moved the bias-only store"
        );
        let (fused_res_p, ref_res_p) = epilogue_pair(
            s,
            kernels,
            (&x, &weight, &bias),
            Some(&residual_moved),
            shape,
        )?;
        ensure!(
            same_bits(&fused_res_p, &ref_res_p)
                && differs_only_at(&fused_both, &fused_res_p, index),
            "residual perturbation"
        );
        epilogue_shape(s, kernels, (5175, 256, 256, 11, 1), false)?;
        epilogue_shape(s, kernels, (5175, 256, 256, 11, 1), true)?;
        let spec = published_audio_spec();
        for (rows, channels, kernel) in published_residual_shapes(&spec, 207)? {
            epilogue_shape(s, kernels, (rows, channels, channels, kernel, 1), true)?;
        }
        Ok(())
    }

    /// STACK 0 and LOCAL 0. SHARED is 4096 below sm_90 and 5120 at sm_90 and above.
    #[cfg(feature = "cuda")]
    #[test]
    fn conv1d_implicit_cubin_is_spill_free() -> Result<()> {
        let sms = cubin::arches();
        ensure!(!sms.is_empty(), "implicit conv cubin missing");
        for &sm in sms {
            let bytes = cubin::bytes("q38_common", sm)
                .with_context(|| format!("q38_common cubin sm_{sm}"))?;
            let path = std::env::temp_dir()
                .join(format!("conv1d-implicit-{}-{sm}.cubin", std::process::id()));
            std::fs::write(&path, bytes).context("implicit conv cubin")?;
            let resources = std::process::Command::new(cuobjdump_bin())
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump resources")?;
            let _ = std::fs::remove_file(&path);
            let usage = String::from_utf8_lossy(&resources.stdout);
            let usage_err = String::from_utf8_lossy(&resources.stderr);
            ensure!(
                resources.status.success(),
                "cuobjdump resources sm_{sm} status {} {usage_err}",
                resources.status
            );
            let (reg, stack, shared, local) =
                function_resources(&usage, "conv1d_implicit_rows_f32")
                    .with_context(|| format!("sm_{sm} conv1d_implicit_rows_f32"))?;
            // sm_90 and sm_120 cuobjdump SHARED is 4096 + 1024.
            let shared_expect = if sm >= 90 { 5120 } else { 4096 };
            ensure!(
                stack == 0 && local == 0 && shared == shared_expect,
                "sm_{sm} conv1d_implicit_rows_f32 REG={reg} STACK={stack} SHARED={shared} LOCAL={local}"
            );
        }
        Ok(())
    }

    /// Private segment 0, no scratch loads or stores, group segment 4096.
    #[cfg(feature = "rocm")]
    #[test]
    fn conv1d_implicit_hsaco_is_spill_free() -> Result<()> {
        let arches = cubin::rocm_arches();
        ensure!(!arches.is_empty(), "implicit conv hsaco missing");
        for arch in arches {
            let bytes = cubin::rocm_bytes("q38_common", arch)
                .with_context(|| format!("q38_common hsaco {arch}"))?;
            let pid = std::process::id();
            let hsaco = std::env::temp_dir().join(format!("conv1d-implicit-{pid}-{arch}.hsaco"));
            let elf = std::env::temp_dir().join(format!("conv1d-implicit-{pid}-{arch}.elf"));
            std::fs::write(&hsaco, bytes).context("write implicit conv hsaco")?;
            let unbundle = std::process::Command::new(rocm_llvm_bin("clang-offload-bundler"))
                .arg("--type=o")
                .arg(format!("--targets=hipv4-amdgcn-amd-amdhsa--{arch}"))
                .arg(format!("--input={}", hsaco.display()))
                .arg(format!("--output={}", elf.display()))
                .arg("--unbundle")
                .output()
                .context("clang-offload-bundler")?;
            let _ = std::fs::remove_file(&hsaco);
            ensure!(
                unbundle.status.success(),
                "clang-offload-bundler {arch} failed: {}",
                String::from_utf8_lossy(&unbundle.stderr)
            );
            let disasm = std::process::Command::new(rocm_llvm_bin("llvm-objdump"))
                .arg("--disassemble")
                .arg(format!("--mcpu={arch}"))
                .arg(&elf)
                .output()
                .context("llvm-objdump")?;
            let notes = std::process::Command::new(rocm_llvm_bin("llvm-readelf"))
                .arg("--notes")
                .arg(&elf)
                .output()
                .context("llvm-readelf")?;
            let _ = std::fs::remove_file(&elf);
            ensure!(
                disasm.status.success() && notes.status.success(),
                "llvm-objdump/llvm-readelf {arch} failed"
            );
            let disasm_text = String::from_utf8_lossy(&disasm.stdout);
            let notes_text = String::from_utf8_lossy(&notes.stdout);
            let body = rocm_kernel_disasm(&disasm_text, "conv1d_implicit_rows_f32")
                .context("conv1d_implicit_rows_f32 missing from llvm-objdump")?;
            let scratch =
                body.matches("scratch_load").count() + body.matches("scratch_store").count();
            let (private, group) = rocm_segment_sizes(&notes_text, "conv1d_implicit_rows_f32")?;
            ensure!(
                private == 0 && scratch == 0 && group == 4096,
                "{arch} conv1d_implicit_rows_f32 PRIV={private} GROUP={group} SCRATCH={scratch}"
            );
        }
        Ok(())
    }

    fn live_products(
        rows: usize,
        input: usize,
        out: usize,
        kernel: usize,
        stride: usize,
    ) -> Result<usize> {
        let pad = (kernel - stride) / 2;
        let mut taps = 0usize;
        for t in 0..rows * stride {
            let mut k = (t + pad) % stride;
            while k < kernel {
                let j = (t as isize + pad as isize - k as isize) / stride as isize;
                if j >= 0 && (j as usize) < rows {
                    taps = taps.checked_add(1).context("transpose taps")?;
                }
                k += stride;
            }
        }
        taps.checked_mul(input)
            .and_then(|n| n.checked_mul(out))
            .context("transpose products")
    }

    fn transpose_signal(
        rows: usize,
        input: usize,
        out: usize,
        kernel: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut x = vec![0f32; rows * input];
        for (i, value) in x.iter_mut().enumerate() {
            let n = (i * 17 + 3) % 97;
            *value = (n as f32) * 0.015f32 - 0.4f32;
        }
        let mut weight = vec![0f32; input * out * kernel];
        for (i, value) in weight.iter_mut().enumerate() {
            let n = (i * 13 + 5) % 89;
            *value = (n as f32) * 0.02f32 - 0.3f32;
        }
        let mut bias = vec![0f32; out];
        for (o, value) in bias.iter_mut().enumerate() {
            *value = (o as f32) * 0.01f32 - 0.05f32;
        }
        (x, weight, bias)
    }

    /// Host f32 mul then add, k then c, matching `__fmul_rn` then `__fadd_rn`.
    fn transpose_scalar(
        x: &[f32],
        w: &[f32],
        bias: &[f32],
        (rows, input, out, kernel, stride): (usize, usize, usize, usize, usize),
    ) -> Vec<f32> {
        let pad = (kernel - stride) / 2;
        let out_rows = rows * stride;
        let mut y = vec![0f32; out_rows * out];
        for t in 0..out_rows {
            for o in 0..out {
                let mut acc = 0f32;
                let tpad = t + pad;
                let mut k = tpad % stride;
                while k < kernel {
                    let j = (t as isize + pad as isize - k as isize) / stride as isize;
                    if j >= 0 && (j as usize) < rows {
                        let row = j as usize * input;
                        for c in 0..input {
                            acc += x[row + c] * w[(c * out + o) * kernel + k];
                        }
                    }
                    k += stride;
                }
                y[t * out + o] = acc + bias[o];
            }
        }
        y
    }

    fn launch_transpose_rows(
        s: &Arc<CudaStream>,
        rows_fn: &CudaFunction,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        y: &CudaSlice<f32>,
        (rows, input, out, kernel, stride): (usize, usize, usize, usize, usize),
    ) -> Result<()> {
        let pad = i32::try_from((kernel - stride) / 2)?;
        unsafe {
            s.launch_builder(rows_fn)
                .arg(&address(x, s)?)
                .arg(&address(w, s)?)
                .arg(&address(bias, s)?)
                .arg(&address(y, s)?)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(input)?)
                .arg(&i32::try_from(out)?)
                .arg(&i32::try_from(kernel)?)
                .arg(&i32::try_from(stride)?)
                .arg(&pad)
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows * stride)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn transpose_device(
        s: &Arc<CudaStream>,
        (panel, rows_fn): (&CudaFunction, &CudaFunction),
        (x_h, w_h, b_h): (&[f32], &[f32], &[f32]),
        (sms, panel_cap, rows, input, out, kernel, stride): (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
    ) -> Result<(Vec<f32>, Vec<f32>, usize)> {
        let x = s.clone_htod(x_h)?;
        let weight = s.clone_htod(w_h)?;
        let bias = s.clone_htod(b_h)?;
        let n = rows * stride * out;
        let y = s.alloc_zeros::<f32>(n)?;
        let y_rows = s.alloc_zeros::<f32>(n)?;
        let up = ConvTranspose {
            weight,
            bias,
            input,
            out,
            kernel,
            stride,
        };
        let tiles =
            AudioDecoder::launch_transpose_oc(s, panel, &up, &x, &y, (rows, sms, panel_cap))?;
        launch_transpose_rows(
            s,
            rows_fn,
            &x,
            &up.weight,
            &up.bias,
            &y_rows,
            (rows, input, out, kernel, stride),
        )?;
        s.synchronize().context("transpose conv")?;
        Ok((s.clone_dtoh(&y)?, s.clone_dtoh(&y_rows)?, tiles))
    }

    /// Issued weight bytes are one global load per product. Time tiles follow the sm_count formula.
    #[test]
    fn transpose_weight_loads_and_time_tiles() -> Result<()> {
        let spec = published_audio_spec();
        ensure!(
            spec.decoder_dim == 1024
                && spec.decoder_rates == [5, 5, 2, 2, 2, 2, 2]
                && spec.decoder_kernels == [9, 9, 4, 4, 4, 4, 4]
                && spec.hop() == 800,
            "published audio upsample spec"
        );
        let frames = 207usize;
        ensure!(frames * spec.hop() == 165600, "published latent frames");
        let frozen = [
            (
                207usize,
                1024usize,
                512usize,
                9usize,
                5usize,
                1035usize,
                18874368usize,
                3898605568usize,
                36864usize,
            ),
            (1035, 512, 256, 9, 5, 5175, 4718592, 4881645568, 18432),
            (5175, 256, 128, 4, 2, 10350, 524288, 2712928256, 4096),
            (10350, 128, 64, 4, 2, 20700, 131072, 1356529664, 2048),
            (20700, 64, 32, 4, 2, 41400, 32768, 678281216, 1024),
            (41400, 32, 16, 4, 2, 82800, 8192, 339144704, 512),
            (82800, 16, 8, 4, 2, 165600, 2048, 169573376, 256),
        ];
        let mut rows = frames;
        let mut channels = spec.decoder_dim;
        let mut unique = 0usize;
        let mut issued = 0usize;
        let mut products = 0usize;
        for (i, (&rate, &kernel)) in spec
            .decoder_rates
            .iter()
            .zip(&spec.decoder_kernels)
            .enumerate()
        {
            let (f_rows, f_in, f_out, f_k, f_stride, f_out_rows, f_uniq, f_iss, f_smem) = frozen[i];
            let half = channels / 2;
            ensure!(
                rows == f_rows
                    && channels == f_in
                    && half == f_out
                    && kernel == f_k
                    && rate == f_stride,
                "level {i} geometry"
            );
            let out_rows = rows * rate;
            ensure!(out_rows == f_out_rows, "level {i} out rows");
            let uniq = channels * half * kernel * 4;
            let panel = channels * kernel * 4;
            ensure!(
                uniq == f_uniq && panel == f_smem && panel <= 49152,
                "level {i} bytes"
            );
            let live = live_products(rows, channels, half, kernel, rate)?;
            ensure!(
                live.checked_mul(4).context("issued")? == f_iss,
                "level {i} issued weight"
            );
            unique += uniq;
            issued += f_iss;
            products += live;
            rows = out_rows;
            channels = half;
        }
        ensure!(
            unique == 24291328 && issued == 14036708352 && products == 3509177088,
            "transpose weight loads unique {unique} issued {issued} products {products}"
        );
        let ladders = [
            (128usize, [1usize, 2, 4, 8, 16, 32, 64], 32374784usize),
            (132, [2, 3, 5, 9, 17, 33, 66], 56668160),
            (40, [1, 1, 2, 3, 5, 10, 20], 25321472),
            (76, [1, 2, 3, 5, 10, 19, 38], 31100928),
        ];
        for (sm, tiles, bytes) in ladders {
            let mut sum = 0usize;
            for (level, expect) in frozen.iter().zip(tiles) {
                let got = AudioDecoder::transpose_time_tiles(sm, level.2, level.5)?;
                ensure!(got == expect, "sm {sm} out {} tiles {got}", level.2);
                sum += level.6 * got;
            }
            ensure!(sum == bytes, "sm {sm} reloaded weight bytes {sum}");
        }
        ensure!(
            AudioDecoder::transpose_time_tiles(0, 512, 1035).is_err(),
            "sm_count 0"
        );
        ensure!(
            AudioDecoder::transpose_time_tiles(128, 0, 1035).is_err(),
            "out 0"
        );
        ensure!(
            AudioDecoder::transpose_time_tiles(128, 512, 0).is_err(),
            "out rows 0"
        );
        let (x, w, bias) = transpose_signal(1, 4, 3, 9);
        let base = transpose_scalar(&x, &w, &bias, (1, 4, 3, 9, 5));
        let mut dead = w.clone();
        dead[0] += 0.25f32;
        ensure!(dead[0].is_finite(), "k=0 control weight");
        let stayed = transpose_scalar(&x, &dead, &bias, (1, 4, 3, 9, 5));
        ensure!(
            same_bits(&base, &stayed),
            "k=0 weight changed the rows=1 sum"
        );
        let mut live_w = w;
        live_w[2] += 0.25f32;
        ensure!(live_w[2].is_finite(), "k=2 control weight");
        let moved = transpose_scalar(&x, &live_w, &bias, (1, 4, 3, 9, 5));
        ensure!(
            !same_bits(&base, &moved),
            "k=2 weight left the rows=1 sum unchanged"
        );
        Ok(())
    }

    /// Rows=1 and stride 2 match the host scalar. The 300-row shape uses at least two time tiles.
    /// The seven published levels match `conv_transpose_rows_f32`.
    #[test]
    #[ignore = "requires the GPU"]
    fn conv_transpose_oc_matches_reference() -> Result<()> {
        let device = Device::new(0)?;
        let sms = device.info.sms;
        ensure!(sms > 0, "audio decoder device has no multiprocessors");
        let panel_cap = AudioDecoder::transpose_panel_cap(
            device.info.shared_bytes,
            AudioDecoder::transpose_static_shared(&device.info.arch),
        )?;
        let s = &device.stream;
        let q38 = cubin::module(s.context(), "q38_common")?;
        let panel = q38.load_function("conv_transpose_oc_rows_f32")?;
        let rows_fn = q38.load_function("conv_transpose_rows_f32")?;
        let kernels = (&panel, &rows_fn);
        let check_scalar =
            |rows: usize, input: usize, out: usize, kernel: usize, stride: usize| -> Result<()> {
                let (x, w, bias) = transpose_signal(rows, input, out, kernel);
                let scalar = transpose_scalar(&x, &w, &bias, (rows, input, out, kernel, stride));
                let (got, reference, tiles) = transpose_device(
                    s,
                    kernels,
                    (&x, &w, &bias),
                    (sms, panel_cap, rows, input, out, kernel, stride),
                )?;
                ensure!(
                    tiles == AudioDecoder::transpose_time_tiles(sms, out, rows * stride)?
                        && same_bits(&got, &scalar)
                        && same_bits(&got, &reference),
                    "transpose panel at {rows} x {input} -> {out} k{kernel} s{stride} tiles {tiles}"
                );
                Ok(())
            };
        check_scalar(1, 4, 3, 9, 5)?;
        check_scalar(2, 3, 5, 4, 2)?;
        let (x, w, bias) = transpose_signal(1, 4, 3, 9);
        let base = transpose_scalar(&x, &w, &bias, (1, 4, 3, 9, 5));
        let mut dead = w.clone();
        dead[0] += 0.25f32;
        let (got_dead, ref_dead, _) = transpose_device(
            s,
            kernels,
            (&x, &dead, &bias),
            (sms, panel_cap, 1, 4, 3, 9, 5),
        )?;
        ensure!(
            same_bits(&got_dead, &base) && same_bits(&ref_dead, &base),
            "k=0 weight changed the rows=1 sum"
        );
        let mut live = w;
        live[2] += 0.25f32;
        let moved = transpose_scalar(&x, &live, &bias, (1, 4, 3, 9, 5));
        ensure!(
            !same_bits(&moved, &base),
            "k=2 weight left the rows=1 sum unchanged"
        );
        let (got_live, ref_live, _) = transpose_device(
            s,
            kernels,
            (&x, &live, &bias),
            (sms, panel_cap, 1, 4, 3, 9, 5),
        )?;
        ensure!(
            same_bits(&got_live, &moved) && same_bits(&ref_live, &moved),
            "k=2 weight did not match the perturbed scalar"
        );
        let (rows, input, out, kernel, stride) = (300usize, 4usize, 2usize, 4usize, 2usize);
        let (x, w, bias) = transpose_signal(rows, input, out, kernel);
        let scalar = transpose_scalar(&x, &w, &bias, (rows, input, out, kernel, stride));
        let (got, reference, tiles) = transpose_device(
            s,
            kernels,
            (&x, &w, &bias),
            (sms, panel_cap, rows, input, out, kernel, stride),
        )?;
        ensure!(
            tiles >= 2
                && tiles == AudioDecoder::transpose_time_tiles(sms, out, rows * stride)?
                && same_bits(&got, &scalar)
                && same_bits(&got, &reference),
            "multi-tile transpose tiles {tiles}"
        );
        let levels = [
            (207usize, 1024usize, 512usize, 9usize, 5usize),
            (1035, 512, 256, 9, 5),
            (5175, 256, 128, 4, 2),
            (10350, 128, 64, 4, 2),
            (20700, 64, 32, 4, 2),
            (41400, 32, 16, 4, 2),
            (82800, 16, 8, 4, 2),
        ];
        for (rows, input, out, kernel, stride) in levels {
            let (x, w, bias) = transpose_signal(rows, input, out, kernel);
            let (got, reference, tiles) = transpose_device(
                s,
                kernels,
                (&x, &w, &bias),
                (sms, panel_cap, rows, input, out, kernel, stride),
            )?;
            ensure!(
                tiles == AudioDecoder::transpose_time_tiles(sms, out, rows * stride)?
                    && same_bits(&got, &reference),
                "production transpose {rows} x {input} -> {out} tiles {tiles}"
            );
        }
        Ok(())
    }

    /// STACK 0 and LOCAL 0. Static shared is 0 below sm_90.
    /// 2026-12-03 sm_90 cuobjdump SHARED is 1024. sm_90 and above reserve that 1024.
    #[cfg(feature = "cuda")]
    #[test]
    fn conv_transpose_oc_cubin_is_spill_free() -> Result<()> {
        let sms = cubin::arches();
        ensure!(!sms.is_empty(), "transpose panel cubin missing");
        for &sm in sms {
            let bytes = cubin::bytes("q38_common", sm)
                .with_context(|| format!("q38_common cubin sm_{sm}"))?;
            let path = std::env::temp_dir()
                .join(format!("transpose-oc-{}-{sm}.cubin", std::process::id()));
            std::fs::write(&path, bytes).context("transpose panel cubin")?;
            let resources = std::process::Command::new(cuobjdump_bin())
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump resources")?;
            let _ = std::fs::remove_file(&path);
            let usage = String::from_utf8_lossy(&resources.stdout);
            let usage_err = String::from_utf8_lossy(&resources.stderr);
            ensure!(
                resources.status.success(),
                "cuobjdump resources sm_{sm} status {} {usage_err}",
                resources.status
            );
            let (reg, stack, shared, local) =
                function_resources(&usage, "conv_transpose_oc_rows_f32")
                    .with_context(|| format!("sm_{sm} conv_transpose_oc_rows_f32"))?;
            // sm_90 cuobjdump SHARED is 1024 with STACK 0 and LOCAL 0. sm >= 90 reserves 1024.
            let shared_expect = if sm >= 90 { 1024 } else { 0 };
            ensure!(
                stack == 0 && local == 0 && shared == shared_expect,
                "sm_{sm} conv_transpose_oc_rows_f32 REG={reg} STACK={stack} SHARED={shared} LOCAL={local}"
            );
        }
        Ok(())
    }

    /// Private segment 0, group segment 0, no scratch loads or stores, on every compiled arch.
    #[cfg(feature = "rocm")]
    #[test]
    fn conv_transpose_oc_hsaco_is_spill_free() -> Result<()> {
        let arches = cubin::rocm_arches();
        ensure!(!arches.is_empty(), "transpose panel hsaco missing");
        for arch in arches {
            let bytes = cubin::rocm_bytes("q38_common", arch)
                .with_context(|| format!("q38_common hsaco {arch}"))?;
            let pid = std::process::id();
            let hsaco = std::env::temp_dir().join(format!("transpose-oc-{pid}-{arch}.hsaco"));
            let elf = std::env::temp_dir().join(format!("transpose-oc-{pid}-{arch}.elf"));
            std::fs::write(&hsaco, bytes).context("write transpose panel hsaco")?;
            let unbundle = std::process::Command::new(rocm_llvm_bin("clang-offload-bundler"))
                .arg("--type=o")
                .arg(format!("--targets=hipv4-amdgcn-amd-amdhsa--{arch}"))
                .arg(format!("--input={}", hsaco.display()))
                .arg(format!("--output={}", elf.display()))
                .arg("--unbundle")
                .output()
                .context("clang-offload-bundler")?;
            let _ = std::fs::remove_file(&hsaco);
            ensure!(
                unbundle.status.success(),
                "clang-offload-bundler {arch} failed: {}",
                String::from_utf8_lossy(&unbundle.stderr)
            );
            let disasm = std::process::Command::new(rocm_llvm_bin("llvm-objdump"))
                .arg("--disassemble")
                .arg(format!("--mcpu={arch}"))
                .arg(&elf)
                .output()
                .context("llvm-objdump")?;
            let notes = std::process::Command::new(rocm_llvm_bin("llvm-readelf"))
                .arg("--notes")
                .arg(&elf)
                .output()
                .context("llvm-readelf")?;
            let _ = std::fs::remove_file(&elf);
            ensure!(
                disasm.status.success() && notes.status.success(),
                "llvm-objdump/llvm-readelf {arch} failed"
            );
            let disasm_text = String::from_utf8_lossy(&disasm.stdout);
            let notes_text = String::from_utf8_lossy(&notes.stdout);
            let body = rocm_kernel_disasm(&disasm_text, "conv_transpose_oc_rows_f32")
                .context("conv_transpose_oc_rows_f32 missing from llvm-objdump")?;
            let scratch =
                body.matches("scratch_load").count() + body.matches("scratch_store").count();
            let (private, group) = rocm_segment_sizes(&notes_text, "conv_transpose_oc_rows_f32")?;
            ensure!(
                private == 0 && scratch == 0 && group == 0,
                "{arch} conv_transpose_oc_rows_f32 PRIV={private} GROUP={group} SCRATCH={scratch}"
            );
        }
        Ok(())
    }
}
