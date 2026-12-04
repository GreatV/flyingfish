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
#[path = "engine_minimax_h3_audio_tests.rs"]
mod tests;
