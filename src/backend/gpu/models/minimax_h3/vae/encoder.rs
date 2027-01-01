use super::*;

pub(super) fn rotary_table<T: Clone>(
    spec: &VaeSpec,
    (frames, height, width): (usize, usize, usize),
    axes: usize,
    cast: impl Fn(f32) -> T,
) -> Vec<T> {
    let half = spec.rope_dims / 2;
    let freqs = half / axes;
    let step = (2 * axes) as f32 / spec.rope_dims as f32;
    let inv: Vec<f32> = (0..freqs)
        .map(|k| 1.0f32 / spec.rope_theta.powf(k as f32 * step))
        .collect();
    let coordinate = |i: usize, size: usize| 2.0f32 * ((i as f32 + 0.5) / size as f32) - 1.0;
    let turn = (2.0 * std::f64::consts::PI) as f32;
    let tokens = frames * height * width + spec.registers + 1;
    let mut table = vec![cast(0.0); tokens * spec.rope_dims];
    for (row, chunk) in table.chunks_mut(spec.rope_dims).enumerate() {
        if row >= frames * height * width {
            chunk[..half].fill(cast(1.0));
            continue;
        }
        let position = [row / (height * width), row / width % height, row % width];
        let sizes = [frames, height, width];
        for axis in 0..axes {
            let source = 3 - axes + axis;
            let x = coordinate(position[source], sizes[source]);
            for (k, inv) in inv.iter().enumerate() {
                let angle = turn * x * inv;
                chunk[axis * freqs + k] = cast(angle.cos());
                chunk[half + axis * freqs + k] = cast(angle.sin());
            }
        }
    }
    table
}

/// Select temporal index two from `[out, input, 3, k, k]` for a single frame.
pub(super) fn single_frame_weight(weight: &[f32], out: usize, input: usize, k: usize) -> Vec<f32> {
    let taps = k * k;
    let mut sliced = Vec::with_capacity(out * input * taps);
    for outer in 0..out * input {
        let first = (outer * 3 + 2) * taps;
        sliced.extend_from_slice(&weight[first..first + taps]);
    }
    sliced
}

pub(super) fn output_extent(size: usize, kernel: usize, stride: usize) -> usize {
    if stride == 1 {
        size
    } else if stride == 2 && size < 2 {
        0
    } else {
        (size + 1 - kernel) / stride + 1
    }
}

/// Nine dense `[out, input]` taps. Source index `(o * input + c) * 9 + j` becomes `(j * out + o) * input + c`.
pub(super) fn pack_spatial_taps(
    sliced: &[f32],
    out: usize,
    input: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let taps = k.checked_mul(k).context("tap count overflow")?;
    let plane = out.checked_mul(input).context("tap plane overflow")?;
    let count = plane.checked_mul(taps).context("tap weight overflow")?;
    ensure!(sliced.len() == count, "spatial tap slice length");
    let mut packed = vec![0f32; count];
    for o in 0..out {
        for c in 0..input {
            for j in 0..taps {
                packed[(j * out + o) * input + c] = sliced[(o * input + c) * taps + j];
            }
        }
    }
    Ok(packed)
}

/// Stride 1: `(out_rows + 2) * (width + 2) * channels`. Stride 2: `4 * (out_rows + 1) * (width / 2 + 1) * channels`.
pub(super) fn tap_pad_elements(
    stride: usize,
    width: usize,
    channels: usize,
    out_rows: usize,
) -> Result<usize> {
    let (bands, across) = if stride == 1 {
        (out_rows.checked_add(2), width.checked_add(2))
    } else if stride == 2 {
        (
            out_rows.checked_add(1),
            width
                .checked_div(2)
                .and_then(|half| half.checked_add(1))
                .and_then(|half| half.checked_mul(4)),
        )
    } else {
        return Err(anyhow::anyhow!("tap stride {stride}"));
    };
    bands
        .and_then(|rows| across.and_then(|cols| rows.checked_mul(cols)))
        .and_then(|n| n.checked_mul(channels))
        .context("tap pad elements overflow")
}

pub(super) fn tap_chunk_rows(
    workspace: usize,
    stride: usize,
    width: usize,
    channels: usize,
    out_rows: usize,
) -> Result<usize> {
    let one = tap_pad_elements(stride, width, channels, 1)?;
    let slack = if stride == 1 { 2 } else { 1 };
    let pitch = one / (1 + slack);
    ensure!(
        pitch > 0 && workspace / pitch > slack,
        "tap workspace holds no output row"
    );
    Ok((workspace / pitch - slack).min(out_rows))
}

/// Charges the F32 keyframe encoder's retained device bytes: one third of each `[out, input, 3, 3, 3]` weight (the
/// slice `Conv::load` keeps), every other tensor in full. The largest full `k = 3` weight coexists with them while it
/// loads and must fit on top. Returns the retained bytes.
pub(super) fn charge_keyframe_encoder<'a>(
    budget: &mut super::H3Budget,
    shapes: impl Iterator<Item = &'a [usize]>,
) -> Result<usize> {
    let (mut retained, mut transient) = (0usize, 0usize);
    for shape in shapes {
        let full = shape
            .iter()
            .try_fold(4usize, |n, &d| n.checked_mul(d))
            .context("encoder tensor bytes overflow")?;
        let kept = if shape.len() == 5 && shape[2..] == [3, 3, 3] {
            transient = transient.max(full);
            full / 3
        } else {
            full
        };
        retained = retained
            .checked_add(kept)
            .context("encoder retained bytes overflow")?;
    }
    budget.charge_device("vae_encoder_weights", retained)?;
    budget.device_available_after("vae_encoder_weight_load", transient)?;
    Ok(retained)
}

/// A causal 3D convolution `[out, input, k, k, k]` with bias, published F32, applied to one frame.
struct Conv {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    out: usize,
    input: usize,
    kernel: usize,
}

/// Uploads one published F32 tensor of the F32 set by name and element count.
type LoadF32<'a> = dyn FnMut(&str, usize) -> Result<CudaSlice<f32>> + 'a;

impl Conv {
    fn load(
        s: &Arc<CudaStream>,
        load: &mut LoadF32<'_>,
        base: &str,
        (out, input, kernel): (usize, usize, usize),
    ) -> Result<Self> {
        ensure!(
            kernel == 1 || kernel == 3,
            "single-frame convolution kernel {kernel} unsupported"
        );
        let weight = load(&format!("{base}.weight"), out * input * kernel.pow(3))?;
        let weight = if kernel == 1 {
            weight
        } else {
            let sliced = single_frame_weight(&s.clone_dtoh(&weight)?, out, input, kernel);
            s.clone_htod(&pack_spatial_taps(&sliced, out, input, kernel)?)?
        };
        Ok(Self {
            weight,
            bias: load(&format!("{base}.bias"), out)?,
            out,
            input,
            kernel,
        })
    }

    /// Output extent of `size` input pixels: `size` at stride 1 (pad `k / 2` each side); at stride 2 the input carries
    /// one reflected row/column after it and no pad before, `(size + 1 - k) / 2 + 1`.
    fn extent(&self, size: usize, stride: usize) -> usize {
        output_extent(size, self.kernel, stride)
    }
}

struct GroupNorm {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

impl GroupNorm {
    fn load(load: &mut LoadF32<'_>, base: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            weight: load(&format!("{base}.weight"), channels)?,
            bias: load(&format!("{base}.bias"), channels)?,
        })
    }
}

struct Resnet {
    norm1: GroupNorm,
    conv1: Conv,
    norm2: GroupNorm,
    conv2: Conv,
    shortcut: Option<Conv>,
}

/// One encoder level: its resnets, then the stride-2 downsampling convolution when the level downsamples.
struct EncoderLevel {
    resnets: Vec<Resnet>,
    down: Option<Conv>,
}

pub(super) struct EncoderKernels {
    pad: CudaFunction,
    group_norm: CudaFunction,
    bias_residual: CudaFunction,
    pub(super) pixels: CudaFunction,
    stitch: CudaFunction,
    pub(super) posterior: CudaFunction,
    posterior_fault: crate::backend::gpu::ops::common::Fp16Fault,
}

/// Image/video encoder and quant_conv weights, F32 and resident, for single frames.
pub(crate) struct KeyframeEncoder {
    pub(super) spec: VaeSpec,
    image: bool,
    conv_in: Conv,
    levels: Vec<EncoderLevel>,
    norm_out: GroupNorm,
    conv_out: Conv,
    quant: Conv,
    /// `[pixel mean | pixel std]` and `[latents_mean | latents_std]`, F32.
    pub(super) pixel_table: CudaSlice<f32>,
    pub(super) latent_table: CudaSlice<f32>,
    pub(super) kernels: EncoderKernels,
}

/// F32 mean/std at the posterior extent and normalized latents at the output extent, channel-major.
pub(crate) type KeyframeLatents = [CudaSlice<f32>; 3];

// Slice address -> device pointer while a tap graph is captured.
#[cfg(all(feature = "cuda", test))]
std::thread_local! {
    static TAP_PUBLISHED: std::cell::RefCell<std::collections::HashMap<usize, u64>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

#[cfg(all(feature = "cuda", test))]
pub(super) struct TapPublished;

#[cfg(all(feature = "cuda", test))]
impl Drop for TapPublished {
    fn drop(&mut self) {
        TAP_PUBLISHED.with(|map| map.borrow_mut().clear());
    }
}

#[cfg(all(feature = "cuda", test))]
pub(super) fn publish_tap_buffers(
    s: &Arc<CudaStream>,
    x: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    pad: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
) -> TapPublished {
    let published = TapPublished;
    for buffer in [x, weight, pad, y] {
        let key = std::ptr::from_ref(buffer) as usize;
        TAP_PUBLISHED.with(|map| map.borrow_mut().insert(key, pointer(buffer, s)));
    }
    published
}

#[cfg(all(feature = "cuda", test))]
fn tap_published<T>(b: &CudaSlice<T>) -> Result<Option<u64>> {
    let key = std::ptr::from_ref(b) as usize;
    TAP_PUBLISHED.with(|map| {
        let map = map.borrow();
        if map.is_empty() {
            Ok(None)
        } else {
            map.get(&key)
                .copied()
                .context("tap capture address was not published")
                .map(Some)
        }
    })
}

macro_rules! tap_address {
    ($b:expr, $s:expr) => {{
        #[cfg(all(feature = "cuda", test))]
        {
            if let Some(ptr) = tap_published($b)? {
                ptr
            } else {
                pointer($b, $s)
            }
        }
        #[cfg(not(all(feature = "cuda", test)))]
        {
            pointer($b, $s)
        }
    }};
}

fn tap_f32_view(
    b: &CudaSlice<f32>,
    s: &Arc<CudaStream>,
    offset: usize,
    shape: [u32; 2],
    stride: [u64; 2],
) -> Result<Tensor<f32, 2>> {
    #[cfg(all(feature = "cuda", test))]
    if let Some(base) = tap_published(b)? {
        ensure!(
            b.context() == s.context(),
            "tensor view belongs to a different CUDA context"
        );
        ensure!(offset < b.len(), "view offset outside allocation");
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
            elements <= (b.len() - offset) as u64,
            "view exceeds allocation"
        );
        let bytes = elements.checked_mul(4).context("view byte overflow")?;
        let address = base
            .checked_add(
                u64::try_from(offset)?
                    .checked_mul(4)
                    .context("view offset overflow")?,
            )
            .context("view address overflow")?;
        return unsafe { Tensor::new(address, shape, stride, bytes) };
    }
    view(b, s, offset, shape, stride)
}

pub(super) fn spatial_taps(
    (s, blas): (&Arc<CudaStream>, &Blas),
    pad_kernel: &CudaFunction,
    pad: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    (out, input): (usize, usize),
    (x, height, width, stride): (&CudaSlice<f32>, usize, usize, usize),
    y: &CudaSlice<f32>,
) -> Result<(usize, usize)> {
    ensure!(stride == 1 || stride == 2, "tap stride {stride}");
    ensure!(height >= 2 && width >= 2, "tap extent {height}x{width}");
    let out_h = output_extent(height, 3, stride);
    let out_w = output_extent(width, 3, stride);
    let plane = out.checked_mul(input).context("tap plane overflow")?;
    let taps = plane.checked_mul(9).context("tap weight overflow")?;
    let x_count = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(input))
        .context("tap activation overflow")?;
    let y_count = out_h
        .checked_mul(out_w)
        .and_then(|n| n.checked_mul(out))
        .context("tap output overflow")?;
    ensure!(
        weight.len() == taps && x_count <= x.len() && y_count <= y.len(),
        "tap buffers"
    );
    let x_bytes = u64::try_from(x.len())
        .ok()
        .and_then(|n| n.checked_mul(4))
        .context("tap activation bytes")?;
    let y_bytes = u64::try_from(y.len())
        .ok()
        .and_then(|n| n.checked_mul(4))
        .context("tap output bytes")?;
    ensure!(
        spans_disjoint(tap_address!(x, s), x_bytes, tap_address!(y, s), y_bytes)?,
        "tap activation overlaps output"
    );
    let mut row0 = 0usize;
    while row0 < out_h {
        let rows = tap_chunk_rows(pad.len(), stride, width, input, out_h - row0)?;
        let count = tap_pad_elements(stride, width, input, rows)?;
        ensure!(count <= pad.len(), "tap pad exceeds workspace");
        unsafe {
            s.launch_builder(pad_kernel)
                .arg(&tap_address!(x, s))
                .arg(&tap_address!(pad, s))
                .arg(&u32::try_from(input)?)
                .arg(&u32::try_from(height)?)
                .arg(&u32::try_from(width)?)
                .arg(&u32::try_from(stride)?)
                .arg(&u32::try_from(row0)?)
                .arg(&u32::try_from(rows)?)
                .launch(flat(count))?;
        }
        for ky in 0..3 {
            for kx in 0..3 {
                let j = ky * 3 + kx;
                if stride == 1 {
                    ensure!(kx + out_w <= width + 2, "tap row exceeds the reflect pad");
                } else {
                    ensure!(
                        kx / 2 + out_w <= width / 2 + 1,
                        "tap row exceeds the parity grid"
                    );
                }
                let (offset, batch_stride) = if stride == 1 {
                    let padded_w = width + 2;
                    ((ky * padded_w + kx) * input, padded_w * input)
                } else {
                    let grid_w = width / 2 + 1;
                    let grid_h = rows + 1;
                    let parity = (ky % 2) * 2 + (kx % 2);
                    (
                        ((parity * grid_h + ky / 2) * grid_w + kx / 2) * input,
                        grid_w * input,
                    )
                };
                let row_span = out_w.checked_mul(input).context("tap row span")?;
                let batch_span = (rows - 1)
                    .checked_mul(batch_stride)
                    .context("tap batch span")?;
                let covered = offset
                    .checked_add(batch_span)
                    .and_then(|n| n.checked_add(row_span))
                    .context("tap span overflow")?;
                ensure!(covered <= count, "tap gemm exceeds the pad");
                let x_ptr = tap_address!(pad, s)
                    .checked_add(u64::try_from(offset)? * 4)
                    .context("tap activation pointer")?;
                let y_ptr = tap_address!(y, s)
                    .checked_add(u64::try_from(row0)? * u64::try_from(out_w * out)? * 4)
                    .context("tap output pointer")?;
                unsafe {
                    blas.linear_f32_strided_batch(
                        tap_f32_view(
                            weight,
                            s,
                            j * plane,
                            [u32::try_from(out)?, u32::try_from(input)?],
                            [input as u64, 1],
                        )?,
                        (x_ptr, i64::try_from(batch_stride)?),
                        (y_ptr, i64::try_from(out_w * out)?),
                        (u32::try_from(rows)?, u32::try_from(out_w)?),
                        if j == 0 { 0.0 } else { 1.0 },
                    )?;
                }
            }
        }
        row0 += rows;
    }
    Ok((out_h, out_w))
}

impl KeyframeEncoder {
    pub(crate) fn new(
        d: &Device,
        spec: &VaeSpec,
        vae_dir: &Path,
        manifest: &TensorManifest,
        budget: &mut super::H3Budget,
    ) -> Result<Self> {
        Self::load(d, spec, vae_dir, manifest, false, budget)
    }

    pub(super) fn weight_names(manifest: &TensorManifest) -> std::collections::BTreeSet<String> {
        manifest
            .entries
            .keys()
            .filter(|name| name.starts_with("encoder.") || name.starts_with("quant_conv."))
            .cloned()
            .collect()
    }

    pub(super) fn charge_weights(
        budget: &mut super::H3Budget,
        manifest: &TensorManifest,
        names: &std::collections::BTreeSet<String>,
        spec: &VaeSpec,
    ) -> Result<usize> {
        let normalisation = [
            VAE_PIXEL_MEAN.len() + VAE_PIXEL_STD.len(),
            spec.latents_mean.len() + spec.latents_std.len(),
        ];
        charge_keyframe_encoder(
            budget,
            names
                .iter()
                .map(|name| manifest.entries[name].shape.as_slice())
                .chain(normalisation.iter().map(std::slice::from_ref)),
        )
    }

    pub(super) fn load(
        d: &Device,
        spec: &VaeSpec,
        vae_dir: &Path,
        manifest: &TensorManifest,
        image: bool,
        budget: &mut super::H3Budget,
    ) -> Result<Self> {
        let s = &d.stream;
        let device_before = budget.device_remaining;
        let expected = Self::weight_names(manifest);
        let retained = Self::charge_weights(budget, manifest, &expected, spec)?;
        ensure!(
            spec.in_channels == VAE_PIXEL_MEAN.len(),
            "{} input channels, pixel normalisation has {}",
            spec.in_channels,
            VAE_PIXEL_MEAN.len()
        );
        let vision = cubin::module(s.context(), "vision_ops")?;
        let kernels = EncoderKernels {
            pad: vision.load_function("encoder_tap_pad_f32")?,
            group_norm: vision.load_function("group_norm_silu_f32")?,
            bias_residual: vision.load_function("bias_residual_f32")?,
            pixels: vision.load_function(if image {
                "normalize_hwc_window_f32"
            } else {
                "normalize_u8_window_f32"
            })?,
            stitch: vision.load_function("tile_stitch_f32")?,
            posterior: vision.load_function(if image {
                "gaussian_posterior_crop_f32"
            } else {
                "gaussian_posterior_f32"
            })?,
            posterior_fault: crate::backend::gpu::ops::common::fp16_fault(
                s.context(),
                &vision,
                "VAE posterior",
            )?,
        };
        let mut source = Source::new(vae_dir, manifest, d.info.arch.fp16_stored_half());
        let mut bytes = 0usize;
        let mut consumed = std::collections::BTreeSet::new();
        let load: &mut LoadF32<'_> = &mut |name: &str, elements: usize| {
            ensure!(
                consumed.insert(name.to_owned()),
                "duplicate encoder tensor {name}"
            );
            bytes += 4 * elements;
            source.tensor::<f32>(s, name, elements)
        };
        let first = spec.block_out_channels[0];
        let conv_in = Conv::load(s, load, "encoder.conv_in", (first, spec.in_channels, 3))?;
        let mut levels = Vec::with_capacity(spec.block_out_channels.len());
        let mut input = first;
        for (i, &out) in spec.block_out_channels.iter().enumerate() {
            let mut resnets = Vec::with_capacity(spec.layers_per_block);
            for j in 0..spec.layers_per_block {
                let base = format!("encoder.down_blocks.{i}.resnets.{j}");
                let channels = if j == 0 { input } else { out };
                resnets.push(Resnet {
                    norm1: GroupNorm::load(load, &format!("{base}.norm1"), channels)?,
                    conv1: Conv::load(s, load, &format!("{base}.conv1"), (out, channels, 3))?,
                    norm2: GroupNorm::load(load, &format!("{base}.norm2"), out)?,
                    conv2: Conv::load(s, load, &format!("{base}.conv2"), (out, out, 3))?,
                    shortcut: if channels == out {
                        None
                    } else {
                        Some(Conv::load(
                            s,
                            load,
                            &format!("{base}.conv_shortcut"),
                            (out, channels, 1),
                        )?)
                    },
                });
            }
            let down = if spec.spatial_factors[i] * spec.temporal_factors[i] > 1 {
                let base = format!("encoder.down_blocks.{i}.downsamplers.0.conv");
                Some(Conv::load(s, load, &base, (out, out, 3))?)
            } else {
                None
            };
            levels.push(EncoderLevel { resnets, down });
            input = out;
        }
        let latent2 = 2 * spec.latent_channels;
        let norm_out = GroupNorm::load(load, "encoder.norm_out", input)?;
        let conv_out = Conv::load(s, load, "encoder.conv_out", (latent2, input, 3))?;
        let quant = Conv::load(s, load, "quant_conv", (latent2, latent2, 1))?;
        ensure!(
            consumed == expected,
            "encoder partial loader tensor set differs"
        );
        let table =
            |a: &[f64], b: &[f64]| -> Vec<f32> { a.iter().chain(b).map(|&v| v as f32).collect() };
        let pixel_table = s.clone_htod(&table(&VAE_PIXEL_MEAN, &VAE_PIXEL_STD))?;
        let latent_table = s.clone_htod(
            &spec
                .latents_mean
                .iter()
                .chain(&spec.latents_std)
                .copied()
                .collect::<Vec<f32>>(),
        )?;
        s.synchronize()?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_vae_encoder_placement": {"mode": "resident", "loaded_bytes": bytes, "retained_bytes": retained,
                    "tensors":consumed.len(),"image":image,
                    "device_remaining_before_bytes": device_before, "device_remaining_after_bytes": budget.device_remaining, "total_bytes": budget.device_total}})
            );
        }
        Ok(Self {
            spec: spec.clone(),
            image,
            conv_in,
            levels,
            norm_out,
            conv_out,
            quant,
            pixel_table,
            latent_table,
            kernels,
        })
    }

    fn group_norm(
        &self,
        s: &Arc<CudaStream>,
        norm: &GroupNorm,
        x: &CudaSlice<f32>,
        y: &CudaSlice<f32>,
        (pixels, channels): (usize, usize),
    ) -> Result<()> {
        let groups = u32::try_from(self.spec.groups)?;
        unsafe {
            s.launch_builder(&self.kernels.group_norm)
                .arg(&pointer(x, s))
                .arg(&pointer(&norm.weight, s))
                .arg(&pointer(&norm.bias, s))
                .arg(&pointer(y, s))
                .arg(&(pixels as u64))
                .arg(&u32::try_from(channels)?)
                .arg(&groups)
                .arg(&self.spec.encoder_eps)
                .arg(&0u32)
                .arg(&0u32)
                .launch(LaunchConfig {
                    grid_dim: (groups, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn bias_residual(
        &self,
        s: &Arc<CudaStream>,
        (y, offset, count): (&CudaSlice<f32>, usize, usize),
        bias: &CudaSlice<f32>,
        residual: Option<&CudaSlice<f32>>,
        (channels, inner): (usize, usize),
    ) -> Result<()> {
        let target = pointer(y, s) + (offset * std::mem::size_of::<f32>()) as u64;
        let residual = residual.map_or(0, |r| pointer(r, s));
        unsafe {
            s.launch_builder(&self.kernels.bias_residual)
                .arg(&target)
                .arg(&pointer(bias, s))
                .arg(&residual)
                .arg(&(count as u64))
                .arg(&u32::try_from(channels)?)
                .arg(&(inner as u64))
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `y [out_h * out_w, out] = conv(x [h * w, input]) + bias (+ residual)`. Kernel 3 is nine strided F32
    /// GEMMs on a reflect pad (stride 1) or four parity grids (stride 2). Returns the output extent.
    fn conv(
        &self,
        (s, blas, pad): (&Arc<CudaStream>, &Blas, &CudaSlice<f32>),
        c: &Conv,
        (x, height, width, stride): (&CudaSlice<f32>, usize, usize, usize),
        y: &CudaSlice<f32>,
        residual: Option<&CudaSlice<f32>>,
    ) -> Result<(usize, usize)> {
        let (out_h, out_w) = (c.extent(height, stride), c.extent(width, stride));
        let pixels = out_h * out_w;
        ensure!(
            pixels * c.out <= y.len() && height * width * c.input <= x.len(),
            "convolution {height}x{width}x{} -> {out_h}x{out_w}x{} exceeds its buffers",
            c.input,
            c.out
        );
        if c.kernel == 1 {
            ensure!(stride == 1, "strided 1x1x1 convolution");
            blas.linear_f32(
                view(
                    &c.weight,
                    s,
                    0,
                    [u32::try_from(c.out)?, u32::try_from(c.input)?],
                    [c.input as u64, 1],
                )?,
                view(
                    x,
                    s,
                    0,
                    [u32::try_from(pixels)?, u32::try_from(c.input)?],
                    [c.input as u64, 1],
                )?,
                &mut TensorMut(view(
                    y,
                    s,
                    0,
                    [u32::try_from(pixels)?, u32::try_from(c.out)?],
                    [c.out as u64, 1],
                )?),
            )?;
        } else {
            spatial_taps(
                (s, blas),
                &self.kernels.pad,
                pad,
                &c.weight,
                (c.out, c.input),
                (x, height, width, stride),
                y,
            )?;
        }
        self.bias_residual(s, (y, 0, pixels * c.out), &c.bias, residual, (c.out, 1))?;
        Ok((out_h, out_w))
    }

    /// Encodes the tile at pixel `origin` of `frame` (`[in_channels, height, width]` u8) into moments slot `slot` of
    /// `moments` (`[slots, 2 * latent_channels, tile_h / r, tile_w / r]`, channel-major).
    fn tile<T: DeviceRepr>(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut EncodeWork,
        (frame, height, width): (&CudaSlice<T>, usize, usize),
        origin: (usize, usize),
        (moments, slot): (&CudaSlice<f32>, usize),
    ) -> Result<()> {
        let channels = self.spec.in_channels;
        let (mut h, mut wd) = (w.height, w.width);
        unsafe {
            s.launch_builder(&self.kernels.pixels)
                .arg(&pointer(frame, s))
                .arg(&pointer(&self.pixel_table, s))
                .arg(&pointer(&w.x, s))
                .arg(&u32::try_from(channels)?)
                .arg(&u32::try_from(height)?)
                .arg(&u32::try_from(width)?)
                .arg(&u32::try_from(origin.0)?)
                .arg(&u32::try_from(origin.1)?)
                .arg(&u32::try_from(h)?)
                .arg(&u32::try_from(wd)?)
                .launch(flat(h * wd * channels))?;
        }
        let ctx = (s, blas, &w.pad);
        self.conv(ctx, &self.conv_in, (&w.x, h, wd, 1), &w.y, None)?;
        std::mem::swap(&mut w.x, &mut w.y);
        for level in &self.levels {
            for r in &level.resnets {
                let px = h * wd;
                self.group_norm(s, &r.norm1, &w.x, &w.normed, (px, r.conv1.input))?;
                let ctx = (s, blas, &w.pad);
                self.conv(ctx, &r.conv1, (&w.normed, h, wd, 1), &w.hidden, None)?;
                self.group_norm(s, &r.norm2, &w.hidden, &w.normed, (px, r.conv1.out))?;
                let residual = match &r.shortcut {
                    Some(shortcut) => {
                        self.conv(ctx, shortcut, (&w.x, h, wd, 1), &w.shortcut, None)?;
                        &w.shortcut
                    }
                    None => &w.x,
                };
                self.conv(ctx, &r.conv2, (&w.normed, h, wd, 1), &w.y, Some(residual))?;
                std::mem::swap(&mut w.x, &mut w.y);
            }
            if let Some(down) = &level.down {
                let ctx = (s, blas, &w.pad);
                (h, wd) = self.conv(ctx, down, (&w.x, h, wd, 2), &w.y, None)?;
                std::mem::swap(&mut w.x, &mut w.y);
            }
        }
        let px = h * wd;
        self.group_norm(
            s,
            &self.norm_out,
            &w.x,
            &w.normed,
            (px, self.conv_out.input),
        )?;
        let ctx = (s, blas, &w.pad);
        self.conv(ctx, &self.conv_out, (&w.normed, h, wd, 1), &w.y, None)?;
        let q = &self.quant;
        let size = q.out * px;
        ensure!(
            (slot + 1) * size <= moments.len(),
            "moments slot {slot} out of range"
        );
        blas.linear_f32(
            view(
                &w.y,
                s,
                0,
                [u32::try_from(px)?, u32::try_from(q.input)?],
                [q.input as u64, 1],
            )?,
            view(
                &q.weight,
                s,
                0,
                [u32::try_from(q.out)?, u32::try_from(q.input)?],
                [q.input as u64, 1],
            )?,
            &mut TensorMut(view(
                moments,
                s,
                slot * size,
                [u32::try_from(q.out)?, u32::try_from(px)?],
                [px as u64, 1],
            )?),
        )?;
        self.bias_residual(s, (moments, slot * size, size), &q.bias, None, (q.out, px))
    }

    /// Encodes one u8 frame `[in_channels, height, width]` through `tiles`: posterior moments of every tile, stitched
    /// in latent space, then mean, std and normalised latents of the sample `mean + std * eps` rounded to F16, with
    /// `eps` `[latent_channels, height / r, width / r]` F32.
    pub(crate) fn encode(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut EncodeWork,
        tiles: &VaeTiles,
        (frame, height, width): (&CudaSlice<u8>, usize, usize),
        eps: &CudaSlice<f32>,
    ) -> Result<KeyframeLatents> {
        let canvas =
            self.encode_canvas((s, blas), w, tiles, (frame, height, width), [height, width])?;
        self.sample_posterior(s, &canvas, eps, [height, width])
    }

    pub(super) fn encode_canvas<T: DeviceRepr>(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut EncodeWork,
        tiles: &VaeTiles,
        (frame, source_h, source_w): (&CudaSlice<T>, usize, usize),
        [height, width]: [usize; 2],
    ) -> Result<CudaSlice<f32>> {
        let spec = &self.spec;
        let r = spec.spatial_ratio;
        ensure!(
            w.height == tiles.height
                && w.width == tiles.width
                && height.is_multiple_of(r)
                && width.is_multiple_of(r)
                && height <= source_h
                && width <= source_w
                && frame.len() == spec.in_channels * source_h * source_w,
            "encode work {}x{} / frame {height}x{width} do not match the tile grid {}x{}",
            w.height,
            w.width,
            tiles.height,
            tiles.width
        );
        let (lh, lw) = (height / r, width / r);
        let plane = lh * lw;
        let latent = spec.latent_channels;
        let (rows, cols) = (&tiles.rows, &tiles.cols);
        let grid: Vec<u32> = rows
            .0
            .iter()
            .chain(&rows.1)
            .chain(&cols.0)
            .chain(&cols.1)
            .map(|&v| u32::try_from(v / r))
            .collect::<Result<_, _>>()?;
        let grid = s.clone_htod(&grid)?;
        let (th, tw) = (tiles.height / r, tiles.width / r);
        let moments = s.alloc_zeros::<f32>(tiles.count() * 2 * latent * th * tw)?;
        for (ti, &row) in rows.0.iter().enumerate() {
            for (tj, &col) in cols.0.iter().enumerate() {
                self.tile(
                    (s, blas),
                    w,
                    (frame, source_h, source_w),
                    (row, col),
                    (&moments, ti * cols.0.len() + tj),
                )?;
            }
        }
        let canvas = s.alloc_zeros::<f32>(2 * latent * plane)?;
        unsafe {
            s.launch_builder(&self.kernels.stitch)
                .arg(&pointer(&moments, s))
                .arg(&pointer(&canvas, s))
                .arg(&pointer(&grid, s))
                .arg(&(rows.0.len() as u32))
                .arg(&(cols.0.len() as u32))
                .arg(&u32::try_from(2 * latent)?)
                .arg(&u32::try_from(th)?)
                .arg(&u32::try_from(tw)?)
                .arg(&u32::try_from(lh)?)
                .arg(&u32::try_from(lw)?)
                .launch(flat(2 * latent * plane))?;
        }
        Ok(canvas)
    }

    pub(super) fn sample_posterior(
        &self,
        s: &Arc<CudaStream>,
        canvas: &CudaSlice<f32>,
        eps: &CudaSlice<f32>,
        [height, width]: [usize; 2],
    ) -> Result<KeyframeLatents> {
        let (lh, lw) = (
            height / self.spec.spatial_ratio,
            width / self.spec.spatial_ratio,
        );
        let (plane, latent) = (lh * lw, self.spec.latent_channels);
        ensure!(
            canvas.len() == 2 * latent * plane && eps.len() == latent * plane,
            "posterior canvas/noise mismatch"
        );
        let out = [
            s.alloc_zeros::<f32>(latent * plane)?,
            s.alloc_zeros::<f32>(latent * plane)?,
            s.alloc_zeros::<f32>(
                latent
                    * if self.image {
                        (lh / 2 * 2) * (lw / 2 * 2)
                    } else {
                        plane
                    },
            )?,
        ];
        unsafe {
            let pointers = [
                pointer(canvas, s),
                pointer(eps, s),
                pointer(&self.latent_table, s),
                pointer(&out[0], s),
                pointer(&out[1], s),
                pointer(&out[2], s),
            ];
            let channels = u32::try_from(latent)?;
            let dimensions = [
                u32::try_from(lh)?,
                u32::try_from(lw)?,
                u32::try_from(lh / 2 * 2)?,
                u32::try_from(lw / 2 * 2)?,
            ];
            let plane = plane as u64;
            crate::backend::gpu::ops::common::run_fp16_fault(
                &self.kernels.posterior_fault,
                s,
                || {
                    let mut launch = s.launch_builder(&self.kernels.posterior);
                    for p in &pointers {
                        launch.arg(p);
                    }
                    launch.arg(&channels);
                    if self.image {
                        for d in &dimensions {
                            launch.arg(d);
                        }
                    } else {
                        launch.arg(&plane);
                    }
                    launch.launch(flat(latent * plane as usize))?;
                    Ok(())
                },
            )?;
        }
        Ok(out)
    }
}

/// Activations of one encoder tile forward over `height x width` pixels, pixel-major `[pixels, channels]` F32, and
/// the 3×3 reflect pad: one output row at minimum, the largest pad of a released `VAE_TILE` at maximum.
pub(crate) struct EncodeWork {
    height: usize,
    width: usize,
    pub(super) x: CudaSlice<f32>,
    y: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    hidden: CudaSlice<f32>,
    shortcut: CudaSlice<f32>,
    pub(super) pad: CudaSlice<f32>,
}

impl EncodeWork {
    pub(crate) fn device_bytes(&self) -> usize {
        4 * (self.x.len()
            + self.y.len()
            + self.normed.len()
            + self.hidden.len()
            + self.shortcut.len()
            + self.pad.len())
    }

    pub(crate) fn new(
        s: &Arc<CudaStream>,
        encoder: &KeyframeEncoder,
        (height, width): (usize, usize),
    ) -> Result<Self> {
        Self::with_budget(s, encoder, (height, width), usize::MAX)
    }

    pub(super) fn with_budget(
        s: &Arc<CudaStream>,
        encoder: &KeyframeEncoder,
        tile: (usize, usize),
        budget: usize,
    ) -> Result<Self> {
        Self::allocate(s, tile, Self::sizing(&encoder.spec, tile)?, budget)
    }

    pub(super) fn sizing(
        spec: &VaeSpec,
        (height, width): (usize, usize),
    ) -> Result<(usize, [usize; 2])> {
        let spatial = |(mut h, mut w): (usize, usize)| -> Result<(usize, usize, usize)> {
            let (mut activations, mut minimum, mut maximum) = (0, 0, 0);
            let mut visit =
                |input: usize, out: usize, stride: usize, h: usize, w: usize| -> Result<()> {
                    let (oh, ow) = (output_extent(h, 3, stride), output_extent(w, 3, stride));
                    let elements = |h: usize, w: usize, c: usize| {
                        h.checked_mul(w)
                            .and_then(|n| n.checked_mul(c))
                            .context("encoder activation extent overflow")
                    };
                    activations = activations
                        .max(elements(h, w, input)?)
                        .max(elements(oh, ow, out)?);
                    minimum = minimum.max(tap_pad_elements(stride, w, input, 1)?);
                    maximum = maximum.max(tap_pad_elements(stride, w, input, oh)?);
                    Ok(())
                };
            let mut input = spec.block_out_channels[0];
            visit(spec.in_channels, input, 1, h, w)?;
            for (i, &out) in spec.block_out_channels.iter().enumerate() {
                visit(input, out, 1, h, w)?;
                visit(out, out, 1, h, w)?;
                if spec.spatial_factors[i] * spec.temporal_factors[i] > 1 {
                    visit(out, out, 2, h, w)?;
                    (h, w) = (output_extent(h, 3, 2), output_extent(w, 3, 2));
                }
                input = out;
            }
            visit(input, 2 * spec.latent_channels, 1, h, w)?;
            Ok((activations, minimum, maximum))
        };
        let (activations, minimum, maximum) = spatial((height, width))?;
        let maximum = maximum.min(spatial((VAE_TILE, VAE_TILE))?.2).max(minimum);
        Ok((activations, [minimum, maximum]))
    }

    pub(super) fn work_bytes(
        (activations, [minimum, maximum]): (usize, [usize; 2]),
        budget: usize,
    ) -> Result<usize> {
        let fixed = activations
            .checked_mul(20)
            .context("encoder activation bytes overflow")?;
        let available = budget
            .checked_sub(fixed)
            .context("encoder budget holds no activation set")?;
        let workspace = maximum.min(available / 4);
        ensure!(
            workspace >= minimum,
            "encoder tap pad budget needs at least {} bytes",
            4 * minimum
        );
        Ok(fixed + 4 * workspace)
    }

    pub(super) fn allocate(
        s: &Arc<CudaStream>,
        (height, width): (usize, usize),
        (activations, [minimum, maximum]): (usize, [usize; 2]),
        budget: usize,
    ) -> Result<Self> {
        let fixed = activations
            .checked_mul(20)
            .context("encoder activation bytes overflow")?;
        let workspace = (Self::work_bytes((activations, [minimum, maximum]), budget)? - fixed) / 4;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"vae_encoder_work":{
                "activation_bytes":fixed,"pad_bytes":4 * workspace,"minimum_pad_bytes":4 * minimum,
                "budget":budget,"tile":[height,width]}})
            );
        }
        let buffer = || s.alloc_zeros::<f32>(activations);
        Ok(Self {
            height,
            width,
            x: buffer()?,
            y: buffer()?,
            normed: buffer()?,
            hidden: buffer()?,
            shortcut: buffer()?,
            pad: s.alloc_zeros::<f32>(workspace)?,
        })
    }
}
