use super::Device;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::verification::Shape;
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const REL_L2_BAR: f64 = 0.025;
const SYNTH_ROWS: usize = 37717;
const HEADS: usize = 56;

fn require_sm89(device: &Device) -> Result<()> {
    match &device.info.arch {
        DeviceArchitecture::Cuda(89) => Ok(()),
        other => bail_capability(other),
    }
}

fn bail_capability(arch: &DeviceArchitecture) -> Result<()> {
    anyhow::bail!("low-precision attention gate requires capability 89, found {arch}")
}

fn required_var(key: &str) -> Result<String> {
    std::env::var(key).with_context(|| format!("{key} missing"))
}

fn rel_l2(candidate: &[bf16], reference: &[bf16]) -> Result<f64> {
    ensure!(
        candidate.len() == reference.len() && !candidate.is_empty(),
        "attention output extent"
    );
    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    for (left, right) in candidate.iter().zip(reference) {
        let (left, right) = (f64::from(left.to_f32()), f64::from(right.to_f32()));
        ensure!(
            left.is_finite() && right.is_finite(),
            "non-finite attention output"
        );
        let delta = left - right;
        numerator += delta * delta;
        denominator += right * right;
    }
    ensure!(denominator > 0.0, "attention reference energy is zero");
    Ok((numerator / denominator).sqrt())
}

// Periods 17, 13, and 5. The row term is inside each of the first two 64-row tiles.
fn pattern(row: usize, head: usize, channel: usize) -> bf16 {
    let row_term = ((row % 17) as f32 - 8.0) * 0.05;
    let base = if row < 64 {
        1.0 + (channel % 13) as f32 * 0.05 + row_term
    } else if row < 128 {
        -0.75 - (channel % 13) as f32 * 0.04 + row_term
    } else {
        ((row % 17) as f32 - 8.0) * 0.002 + ((channel % 13) as f32 - 6.0) * 0.001
    };
    bf16::from_f32(base + (head % 5) as f32 * 0.01)
}

fn fill(rows: usize, heads: usize, head_major: bool) -> Vec<bf16> {
    let dim = super::DIM;
    let mut values = Vec::with_capacity(rows * heads * dim);
    for head in 0..heads {
        for row in 0..rows {
            for channel in 0..dim {
                values.push(pattern(row, head, channel));
            }
        }
    }
    if !head_major {
        let mut row_major = vec![bf16::from_f32(0.0); values.len()];
        for head in 0..heads {
            for row in 0..rows {
                for channel in 0..dim {
                    let source = (head * rows + row) * dim + channel;
                    let dest = (row * heads + head) * dim + channel;
                    row_major[dest] = values[source];
                }
            }
        }
        return row_major;
    }
    values
}

fn meta_field(meta: &str, key: &str) -> Result<usize> {
    meta.split_whitespace()
        .find_map(|item| item.strip_prefix(&format!("{key}=")))
        .with_context(|| format!("capture meta {key}"))?
        .parse()
        .with_context(|| format!("capture meta {key}"))
}

fn read_bf16(path: &Path, count: usize) -> Result<Vec<bf16>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(bytes.len() == count * 2, "capture byte count");
    let (chunks, rest) = bytes.as_chunks::<2>();
    ensure!(rest.is_empty(), "capture byte count");
    let mut values = Vec::with_capacity(count);
    for chunk in chunks {
        values.push(bf16::from_bits(u16::from_le_bytes(*chunk)));
    }
    Ok(values)
}

struct Captured {
    q: Vec<bf16>,
    k: Vec<bf16>,
    v: Vec<bf16>,
    heads: usize,
}

fn load_captured(root: &Path, rows: usize) -> Result<Captured> {
    let dir = root.join(rows.to_string());
    let meta = std::fs::read_to_string(dir.join("meta.txt"))
        .with_context(|| format!("read {}", dir.join("meta.txt").display()))?;
    let heads = meta_field(&meta, "heads")?;
    ensure!(meta_field(&meta, "rows")? == rows, "capture rows");
    ensure!(meta_field(&meta, "dim")? == super::DIM, "capture dim");
    ensure!(
        meta.contains("q=row-major")
            && meta.contains("k=head-major")
            && meta.contains("v=head-major"),
        "capture layout"
    );
    let count = rows * heads * super::DIM;
    Ok(Captured {
        q: read_bf16(&dir.join("q.bin"), count)?,
        k: read_bf16(&dir.join("k.bin"), count)?,
        v: read_bf16(&dir.join("v.bin"), count)?,
        heads,
    })
}

struct Layer<'a> {
    label: &'a str,
    rows: usize,
    heads: usize,
    q: &'a [bf16],
    k: &'a [bf16],
    v: &'a [bf16],
}

struct Quantized {
    q: CudaSlice<i8>,
    q_scale: CudaSlice<f32>,
    k: CudaSlice<i8>,
    k_scale: CudaSlice<f32>,
    v: CudaSlice<u8>,
    v_scale: CudaSlice<f32>,
    q_bar: Option<CudaSlice<f32>>,
    k_mean: CudaSlice<f32>,
}

struct AttentionArgs<'a> {
    fp8: bool,
    q: &'a CudaSlice<i8>,
    q_scale: &'a CudaSlice<f32>,
    k: &'a CudaSlice<i8>,
    k_scale: &'a CudaSlice<f32>,
    v_bf16: &'a CudaSlice<bf16>,
    v_e4m3: &'a CudaSlice<u8>,
    v_scale: &'a CudaSlice<f32>,
    q_bar: Option<&'a CudaSlice<f32>>,
    k_bf16: Option<&'a CudaSlice<bf16>>,
    k_mean: Option<&'a CudaSlice<f32>>,
    rows: usize,
    heads: usize,
}

struct Kernels {
    stream: Arc<CudaStream>,
    quant_q: CudaFunction,
    quant_q_block: CudaFunction,
    quant_k_mean: CudaFunction,
    quant_k: CudaFunction,
    quant_v: CudaFunction,
    pack_v: Option<CudaFunction>,
    fp8: CudaFunction,
    fp16: CudaFunction,
}

impl Kernels {
    fn load(device: &Device) -> Result<Self> {
        let module = crate::backend::gpu::cubin::module(&device.ctx, "lowp_attention")?;
        let fp8 = module.load_function("attention_lowp_d128_fp8")?;
        crate::backend::gpu::set_max_dynamic_shared_bytes(&fp8, super::FP8_SHARED)?;
        let fp16 = module.load_function("attention_lowp_d128_fp16")?;
        crate::backend::gpu::set_max_dynamic_shared_bytes(&fp16, super::FP16_SHARED)?;
        Ok(Self {
            stream: device.stream.clone(),
            quant_q: module.load_function("lowp_quantize_q_i8")?,
            quant_q_block: module.load_function("lowp_quantize_q_blockmean")?,
            quant_k_mean: module.load_function("lowp_k_channel_mean")?,
            quant_k: module.load_function("lowp_k_quantize_i8")?,
            quant_v: module.load_function("lowp_quantize_v_e4m3")?,
            pack_v: super::v_packer(device, &module)?,
            fp8,
            fp16,
        })
    }

    fn upload(&self, values: &[bf16]) -> Result<CudaSlice<bf16>> {
        #[cfg(feature = "cuda")]
        {
            Ok(self.stream.clone_htod(values)?)
        }
        #[cfg(not(feature = "cuda"))]
        self.stream.clone_htod(values)
    }

    fn bf16(
        &self,
        q: &CudaSlice<bf16>,
        k: &CudaSlice<bf16>,
        v: &CudaSlice<bf16>,
        rows: usize,
        heads: usize,
    ) -> Result<Vec<bf16>> {
        let mut flash = Flash::new(self.stream.clone(), rows, heads, heads, super::DIM)?
            .with_full_single_probability()?;
        let mut out = self.stream.alloc_zeros::<bf16>(q.len())?;
        flash.run(
            q,
            heads * super::DIM,
            k,
            v,
            &mut out,
            Shape {
                rows,
                start: 0,
                q_heads: heads,
                kv_heads: heads,
                capacity: rows,
                head_dim: super::DIM,
                causal: false,
                window_left: None,
            },
        )?;
        #[cfg(feature = "cuda")]
        {
            Ok(self.stream.clone_dtoh(&out)?)
        }
        #[cfg(not(feature = "cuda"))]
        self.stream.clone_dtoh(&out)
    }

    fn row_scales(
        &self,
        q: &CudaSlice<bf16>,
        k: &CudaSlice<bf16>,
        v: &CudaSlice<bf16>,
        rows: usize,
        heads: usize,
        block_mean: bool,
    ) -> Result<Quantized> {
        let vectors = rows * heads;
        let elements = vectors * super::DIM;
        let q_i8 = self.stream.alloc_zeros::<i8>(elements)?;
        let k_i8 = self.stream.alloc_zeros::<i8>(elements)?;
        let v_i8 = self.stream.alloc_zeros::<u8>(elements)?;
        let q_scale = self.stream.alloc_zeros::<f32>(vectors)?;
        let k_scale = self.stream.alloc_zeros::<f32>(vectors)?;
        let v_scale = self.stream.alloc_zeros::<f32>(vectors)?;
        let q_bar = if block_mean {
            Some(
                self.stream
                    .alloc_zeros::<f32>(super::q_bar_len(rows, heads)?)?,
            )
        } else {
            None
        };
        let k_mean = self.stream.alloc_zeros::<f32>(super::k_mean_len(heads)?)?;
        let rows_i = i32::try_from(rows)?;
        let heads_i = i32::try_from(heads)?;
        let vectors_i = i32::try_from(vectors)?;
        unsafe {
            if block_mean {
                let bar = q_bar.as_ref().context("q block mean")?;
                self.stream
                    .launch_builder(&self.quant_q_block)
                    .arg(q)
                    .arg(&q_i8)
                    .arg(&q_scale)
                    .arg(bar)
                    .arg(&rows_i)
                    .arg(&heads_i)
                    .launch(super::q_blockmean_launch(rows, heads)?)?;
            } else {
                self.stream
                    .launch_builder(&self.quant_q)
                    .arg(q)
                    .arg(&q_i8)
                    .arg(&q_scale)
                    .arg(&vectors_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(vectors.div_ceil(8))?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            self.stream
                .launch_builder(&self.quant_k_mean)
                .arg(k)
                .arg(&k_mean)
                .arg(&rows_i)
                .arg(&heads_i)
                .arg(&1i32)
                .launch(super::k_channel_mean_launch(heads)?)?;
            self.stream
                .launch_builder(&self.quant_k)
                .arg(k)
                .arg(&k_i8)
                .arg(&k_scale)
                .arg(&k_mean)
                .arg(&rows_i)
                .arg(&heads_i)
                .arg(&1i32)
                .launch(super::k_quantize_launch(rows, heads)?)?;
            self.stream
                .launch_builder(&self.quant_v)
                .arg(v)
                .arg(&v_i8)
                .arg(&v_scale)
                .arg(&vectors_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(vectors.div_ceil(8))?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(Quantized {
            q: q_i8,
            q_scale,
            k: k_i8,
            k_scale,
            v: v_i8,
            v_scale,
            q_bar,
            k_mean,
        })
    }

    fn attention(&self, args: &AttentionArgs<'_>) -> Result<Vec<bf16>> {
        let count = args.rows * args.heads * super::DIM;
        let mut out = self.stream.alloc_zeros::<bf16>(count)?;
        let rows_i = i32::try_from(args.rows)?;
        let heads_i = i32::try_from(args.heads)?;
        if args.fp8 {
            super::launch_fp8(
                &self.stream,
                &self.fp8,
                &super::Fp8Launch {
                    pack_v: self.pack_v.as_ref(),
                    q: args.q,
                    q_scale: args.q_scale,
                    k: args.k,
                    k_scale: args.k_scale,
                    v: args.v_e4m3,
                    v_scale: args.v_scale,
                    out: &out,
                    rows: args.rows,
                    heads: args.heads,
                    shared: super::FP8_SHARED,
                    tma: false,
                },
            )?;
        } else {
            unsafe {
                self.stream
                    .launch_builder(&self.fp16)
                    .arg(args.q)
                    .arg(args.q_scale)
                    .arg(args.k)
                    .arg(args.k_scale)
                    .arg(args.v_bf16)
                    .arg(&mut out)
                    .arg(args.q_bar.context("q block mean")?)
                    .arg(args.k_bf16.context("bf16 K")?)
                    .arg(args.k_mean.context("k mean")?)
                    .arg(&rows_i)
                    .arg(&heads_i)
                    .launch(super::attention_launch(
                        args.rows,
                        args.heads,
                        super::FP16_SHARED,
                    )?)?;
            }
        }
        #[cfg(feature = "cuda")]
        {
            Ok(self.stream.clone_dtoh(&out)?)
        }
        #[cfg(not(feature = "cuda"))]
        self.stream.clone_dtoh(&out)
    }
}

fn rows_slice(values: &[bf16], heads: usize, start: usize, end: usize) -> Vec<bf16> {
    let dim = super::DIM;
    let mut out = Vec::with_capacity((end - start) * heads * dim);
    for row in start..end {
        for head in 0..heads {
            let index = (row * heads + head) * dim;
            out.extend_from_slice(&values[index..index + dim]);
        }
    }
    out
}

fn bar_layer(kernels: &Kernels, layer: &Layer<'_>) -> Result<(f64, f64, f64, f64)> {
    let q_d = kernels.upload(layer.q)?;
    let k_d = kernels.upload(layer.k)?;
    let v_d = kernels.upload(layer.v)?;
    let bf16 = kernels.bf16(&q_d, &k_d, &v_d, layer.rows, layer.heads)?;
    let fp8_q = kernels.row_scales(&q_d, &k_d, &v_d, layer.rows, layer.heads, false)?;
    let fp16_q = kernels.row_scales(&q_d, &k_d, &v_d, layer.rows, layer.heads, true)?;
    let fp8 = kernels.attention(&AttentionArgs {
        fp8: true,
        q: &fp8_q.q,
        q_scale: &fp8_q.q_scale,
        k: &fp8_q.k,
        k_scale: &fp8_q.k_scale,
        v_bf16: &v_d,
        v_e4m3: &fp8_q.v,
        v_scale: &fp8_q.v_scale,
        q_bar: None,
        k_bf16: None,
        k_mean: None,
        rows: layer.rows,
        heads: layer.heads,
    })?;
    let fp16 = kernels.attention(&AttentionArgs {
        fp8: false,
        q: &fp16_q.q,
        q_scale: &fp16_q.q_scale,
        k: &fp16_q.k,
        k_scale: &fp16_q.k_scale,
        v_bf16: &v_d,
        v_e4m3: &fp16_q.v,
        v_scale: &fp16_q.v_scale,
        q_bar: fp16_q.q_bar.as_ref(),
        k_bf16: Some(&k_d),
        k_mean: Some(&fp16_q.k_mean),
        rows: layer.rows,
        heads: layer.heads,
    })?;
    let fp8_rel = rel_l2(&fp8, &bf16)?;
    let fp16_rel = rel_l2(&fp16, &bf16)?;
    let tail_start = (layer.rows / 64) * 64;
    let (tail_fp8, tail_fp16) = if tail_start < layer.rows {
        (
            rel_l2(
                &rows_slice(&fp8, layer.heads, tail_start, layer.rows),
                &rows_slice(&bf16, layer.heads, tail_start, layer.rows),
            )?,
            rel_l2(
                &rows_slice(&fp16, layer.heads, tail_start, layer.rows),
                &rows_slice(&bf16, layer.heads, tail_start, layer.rows),
            )?,
        )
    } else {
        (fp8_rel, fp16_rel)
    };
    let differ = fp8
        .iter()
        .zip(fp16.iter())
        .any(|(a, b)| a.to_bits() != b.to_bits());
    println!(
        "lowp_attention_bar label={} rows={} heads={} fp8_rel_l2={fp8_rel:.8} fp16_rel_l2={fp16_rel:.8} tail_fp8_rel_l2={tail_fp8:.8} tail_fp16_rel_l2={tail_fp16:.8} differ={differ}",
        layer.label, layer.rows, layer.heads
    );
    ensure!(differ, "fp8 and fp16 attention outputs match");
    Ok((fp8_rel, fp16_rel, tail_fp8, tail_fp16))
}

#[test]
#[ignore = "CUDA sm89; FF_LOWP_QKV"]
fn lowp_attention_bar() -> Result<()> {
    let device = Device::new(0)?;
    require_sm89(&device)?;
    let bound = super::bind(&device)?;
    let fp8_selected = super::lowp_pv_e4m3(&device.info.arch);
    let expect_shared = if fp8_selected {
        super::FP8_SHARED
    } else {
        super::FP16_SHARED
    };
    println!(
        "lowp_attention_setup registers={} local_bytes={} dynamic_shared_bytes={} resident_blocks={} fp8={}",
        bound.registers, bound.local_bytes, bound.shared, bound.resident_blocks, bound.fp8
    );
    ensure!(
        bound.fp8 == fp8_selected && bound.shared == expect_shared,
        "bind fp8 {} shared {} selector {fp8_selected} shared {expect_shared}",
        bound.fp8,
        bound.shared
    );
    let kernels = Kernels::load(&device)?;
    let root = PathBuf::from(required_var("FF_LOWP_QKV")?);
    let mut shipped = Vec::new();
    for rows in [SYNTH_ROWS, 7usize] {
        let captured = load_captured(&root, rows)?;
        let (fp8_rel, fp16_rel, _, _) = bar_layer(
            &kernels,
            &Layer {
                label: "captured",
                rows,
                heads: captured.heads,
                q: &captured.q,
                k: &captured.k,
                v: &captured.v,
            },
        )?;
        shipped.push(fp8_rel.max(fp16_rel));
        if rows == SYNTH_ROWS {
            let q_d = kernels.upload(&captured.q)?;
            let k_d = kernels.upload(&captured.k)?;
            let v_d = kernels.upload(&captured.v)?;
            let bf16 = kernels.bf16(&q_d, &k_d, &v_d, SYNTH_ROWS, captured.heads)?;
            let quantized =
                kernels.row_scales(&q_d, &k_d, &v_d, SYNTH_ROWS, captured.heads, false)?;
            let q_host = kernels.stream.clone_dtoh(&quantized.q_scale)?;
            let k_host = kernels.stream.clone_dtoh(&quantized.k_scale)?;
            let q_scale = kernels.stream.clone_htod(&neighbour_token_scales(
                &q_host,
                SYNTH_ROWS,
                captured.heads,
                false,
            ))?;
            let k_scale = kernels.stream.clone_htod(&neighbour_token_scales(
                &k_host,
                SYNTH_ROWS,
                captured.heads,
                true,
            ))?;
            let lowp = kernels.attention(&AttentionArgs {
                fp8: true,
                q: &quantized.q,
                q_scale: &q_scale,
                k: &quantized.k,
                k_scale: &k_scale,
                v_bf16: &v_d,
                v_e4m3: &quantized.v,
                v_scale: &quantized.v_scale,
                q_bar: None,
                k_bf16: None,
                k_mean: None,
                rows: SYNTH_ROWS,
                heads: captured.heads,
            })?;
            let rel = rel_l2(&lowp, &bf16)?;
            println!(
                "lowp_attention_index_control rows={SYNTH_ROWS} heads={} scale=r+1 rel_l2={rel:.8} bar={REL_L2_BAR}",
                captured.heads
            );
            ensure!(
                rel > REL_L2_BAR,
                "index control rel_l2 {rel} does not exceed {REL_L2_BAR}"
            );
        }
    }
    let q = fill(SYNTH_ROWS, HEADS, false);
    let k = fill(SYNTH_ROWS, HEADS, true);
    let v = fill(SYNTH_ROWS, HEADS, true);
    let (fp8_rel, fp16_rel, _, _) = bar_layer(
        &kernels,
        &Layer {
            label: "synthetic",
            rows: SYNTH_ROWS,
            heads: HEADS,
            q: &q,
            k: &k,
            v: &v,
        },
    )?;
    shipped.push(fp8_rel.max(fp16_rel));
    ensure!(
        shipped.iter().all(|value| *value <= REL_L2_BAR),
        "low-precision attention rel_l2 exceeds {REL_L2_BAR}"
    );
    Ok(())
}

// 2026-11-27. Q and K row scales are read from token r+1, wrapping.
// The replaced per-tensor control measured rel_l2 0.02278600.
fn neighbour_tile_q_bar(values: &[f32], tiles: usize, heads: usize) -> Vec<f32> {
    let dim = super::DIM;
    let mut out = vec![0.0f32; values.len()];
    for tile in 0..tiles {
        let source = (tile + 1) % tiles;
        for head in 0..heads {
            let from = (source * heads + head) * dim;
            let to = (tile * heads + head) * dim;
            out[to..to + dim].copy_from_slice(&values[from..from + dim]);
        }
    }
    out
}

fn neighbour_token_scales(scales: &[f32], rows: usize, heads: usize, head_major: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; scales.len()];
    if head_major {
        for head in 0..heads {
            for token in 0..rows {
                out[head * rows + token] = scales[head * rows + (token + 1) % rows];
            }
        }
    } else {
        for row in 0..rows {
            let source = (row + 1) % rows;
            for head in 0..heads {
                out[row * heads + head] = scales[source * heads + head];
            }
        }
    }
    out
}

#[cfg(feature = "cuda")]
fn host_k_quant(
    k: &[bf16],
    rows: usize,
    heads: usize,
    mean_center: i32,
) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let dim = super::DIM;
    let mut mean = vec![0.0f32; heads * dim];
    let mut scale = vec![0.0f32; heads * rows];
    let mut dst = vec![0i8; heads * rows * dim];
    for head in 0..heads {
        if mean_center != 0 {
            for channel in 0..dim {
                let mut sum = 0.0f32;
                for row in 0..rows {
                    sum += k[(head * rows + row) * dim + channel].to_f32();
                }
                mean[head * dim + channel] = sum / rows as f32;
            }
        }
        for row in 0..rows {
            let mut centered = [0.0f32; super::DIM];
            let mut maximum = f32::NEG_INFINITY;
            for channel in 0..dim {
                let value =
                    k[(head * rows + row) * dim + channel].to_f32() - mean[head * dim + channel];
                centered[channel] = value;
                maximum = maximum.max(value.abs());
            }
            let stored = maximum / 127.0;
            scale[head * rows + row] = stored;
            let divisor = stored.max(1.0e-12);
            for channel in 0..dim {
                let q = (centered[channel] / divisor)
                    .round_ties_even()
                    .clamp(-127.0, 127.0);
                dst[(head * rows + row) * dim + channel] = q as i8;
            }
        }
    }
    (dst, scale, mean)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn k_quantize_parallel_matches_channel_mean() -> Result<()> {
    let dim = super::DIM;
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = crate::backend::gpu::cubin::module(&device.ctx, "lowp_attention")?;
    let mean_fn = module.load_function("lowp_k_channel_mean")?;
    let quant_fn = module.load_function("lowp_k_quantize_i8")?;
    let fill = |rows: usize, heads: usize| {
        let mut k = vec![bf16::from_f32(0.0); rows * heads * dim];
        for head in 0..heads {
            for row in 0..rows {
                let scale = if row < 8 {
                    32.0f32
                } else if row < rows / 2 {
                    0.5f32
                } else {
                    0.03125f32
                };
                for channel in 0..dim {
                    let bias = (((head * 131 + channel * 17) % 19) as isize - 9) as f32 * 0.25;
                    let value =
                        bias + scale * (((row * 3 + channel * 7 + head * 11) as f32) * 0.017).sin();
                    k[(head * rows + row) * dim + channel] = bf16::from_f32(value);
                }
            }
        }
        k
    };
    for &rows in &[1usize, 31, 32, 64, 65, 80, 1025] {
        let heads = 2usize;
        let k = fill(rows, heads);
        for mean_center in [1i32, 0] {
            let (expect_i8, expect_scale, expect_mean) = host_k_quant(&k, rows, heads, mean_center);
            let k_d = s.clone_htod(&k)?;
            let dst = s.alloc_zeros::<i8>(k.len())?;
            let scale = s.alloc_zeros::<f32>(heads * rows)?;
            let mean = s.alloc_zeros::<f32>(heads * dim)?;
            let rows_i = i32::try_from(rows)?;
            let heads_i = i32::try_from(heads)?;
            unsafe {
                s.launch_builder(&mean_fn)
                    .arg(&k_d)
                    .arg(&mean)
                    .arg(&rows_i)
                    .arg(&heads_i)
                    .arg(&mean_center)
                    .launch(super::k_channel_mean_launch(heads)?)?;
                s.launch_builder(&quant_fn)
                    .arg(&k_d)
                    .arg(&dst)
                    .arg(&scale)
                    .arg(&mean)
                    .arg(&rows_i)
                    .arg(&heads_i)
                    .arg(&mean_center)
                    .launch(super::k_quantize_launch(rows, heads)?)?;
            }
            let got_i8 = s.clone_dtoh(&dst)?;
            let got_scale = s.clone_dtoh(&scale)?;
            let got_mean = s.clone_dtoh(&mean)?;
            ensure!(
                got_i8 == expect_i8
                    && got_scale.len() == expect_scale.len()
                    && got_scale
                        .iter()
                        .zip(&expect_scale)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                    && got_mean
                        .iter()
                        .zip(&expect_mean)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "parallel k quant differs from row-order channel mean rows={rows} mean_center={mean_center}"
            );
            if rows == 1025 && mean_center == 1 {
                let mut swapped = k.clone();
                for head in 0..heads {
                    let r0 = head * rows * dim;
                    let r1 = (head * rows + rows - 1) * dim;
                    for channel in 0..dim {
                        swapped.swap(r0 + channel, r1 + channel);
                    }
                }
                let sw_d = s.clone_htod(&swapped)?;
                let sw_mean = s.alloc_zeros::<f32>(heads * dim)?;
                unsafe {
                    s.launch_builder(&mean_fn)
                        .arg(&sw_d)
                        .arg(&sw_mean)
                        .arg(&rows_i)
                        .arg(&heads_i)
                        .arg(&mean_center)
                        .launch(super::k_channel_mean_launch(heads)?)?;
                }
                let got_sw = s.clone_dtoh(&sw_mean)?;
                ensure!(
                    got_sw
                        .iter()
                        .zip(&got_mean)
                        .any(|(a, b)| a.to_bits() != b.to_bits()),
                    "row-swap negative control did not change row-order FP32 mean"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn lowp_buffer_bytes_charge_before_placement() -> Result<()> {
    let fp8 = super::buffer_bytes(SYNTH_ROWS, HEADS, true)?;
    let fp16 = super::buffer_bytes(SYNTH_ROWS, HEADS, false)?;
    ensure!(
        fp8 == 836440864 && fp16 == 574553280,
        "low-precision buffer bytes fp8={fp8} fp16={fp16}"
    );
    let page = 2 * (1usize << 20);
    let gib = 1usize << 30;
    let mut budget = crate::backend::gpu::models::minimax_h3::H3Budget::from_measured(
        23 * gib,
        24 * gib,
        page,
        32 * gib,
    )?;
    for raw in [fp8, fp16] {
        let before = budget.device_remaining;
        let charged = budget.charge_device("low_precision_attention", raw)?;
        let rounded = raw.div_ceil(page) * page;
        ensure!(
            charged == rounded && budget.device_remaining == before - charged,
            "charge {charged} remaining {} raw {raw}",
            budget.device_remaining
        );
        budget.release_device(charged)?;
    }
    let rounded = fp8.div_ceil(page) * page;
    let drain = budget
        .device_remaining
        .checked_sub(rounded - 1)
        .context("short budget")?;
    budget.charge_device_exact("drain", drain)?;
    ensure!(
        budget
            .charge_device("low_precision_attention", fp8)
            .is_err(),
        "short remaining accepted the low-precision buffer"
    );
    Ok(())
}

fn assert_block_mean_query_live(
    kernels: &Kernels,
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    rows: usize,
    heads: usize,
) -> Result<()> {
    let q_d = kernels.upload(q)?;
    let k_d = kernels.upload(k)?;
    let v_d = kernels.upload(v)?;
    let quantized = kernels.row_scales(&q_d, &k_d, &v_d, rows, heads, true)?;
    let q_i8 = kernels.stream.clone_dtoh(&quantized.q)?;
    let q_scale = kernels.stream.clone_dtoh(&quantized.q_scale)?;
    let q_bar = kernels
        .stream
        .clone_dtoh(quantized.q_bar.as_ref().context("q bar")?)?;
    let dim = super::DIM;
    let tail = (rows / 64) * 64;
    let live = |start: usize, end: usize| {
        q_i8[start * heads * dim..end * heads * dim]
            .iter()
            .any(|value| *value != 0)
    };
    ensure!(live(0, 64), "first-tile q_i8 is zero");
    ensure!(live(64, 128), "second-tile q_i8 is zero");
    ensure!(live(tail, rows), "partial-tile q_i8 is zero");
    ensure!(
        q_scale.iter().any(|value| *value != 0.0),
        "block-mean q_scale is zero"
    );
    ensure!(
        q_scale[tail * heads..].iter().any(|value| *value != 0.0),
        "partial-tile q_scale is zero"
    );
    ensure!(q_bar.iter().any(|value| *value != 0.0), "q_bar is zero");
    let partial_scale = q_scale[tail * heads..]
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    println!(
        "lowp_attention_both_kernels block_mean q_i8_nonzero=1 q_bar_nonzero=1 partial_q_scale_max={partial_scale:.8}"
    );
    Ok(())
}

fn head_bits_equal(left: &[bf16], right: &[bf16], rows: usize, heads: usize, head: usize) -> bool {
    let dim = super::DIM;
    (0..rows).all(|row| {
        let index = (row * heads + head) * dim;
        left[index..index + dim]
            .iter()
            .zip(&right[index..index + dim])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    })
}

fn assert_head0_ignores_head1(
    kernels: &Kernels,
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    rows: usize,
    heads: usize,
) -> Result<()> {
    let dim = super::DIM;
    let mut perturbed = k.to_vec();
    for row in 0..rows {
        for channel in 0..dim {
            let index = (rows + row) * dim + channel;
            perturbed[index] = bf16::from_f32(perturbed[index].to_f32() + 0.5);
        }
    }
    let q_d = kernels.upload(q)?;
    let k_d = kernels.upload(k)?;
    let v_d = kernels.upload(v)?;
    let perturbed_d = kernels.upload(&perturbed)?;
    for block_mean in [false, true] {
        let run = |keys: &CudaSlice<bf16>| -> Result<Vec<bf16>> {
            let quantized = kernels.row_scales(&q_d, keys, &v_d, rows, heads, block_mean)?;
            kernels.attention(&AttentionArgs {
                fp8: !block_mean,
                q: &quantized.q,
                q_scale: &quantized.q_scale,
                k: &quantized.k,
                k_scale: &quantized.k_scale,
                v_bf16: &v_d,
                v_e4m3: &quantized.v,
                v_scale: &quantized.v_scale,
                q_bar: quantized.q_bar.as_ref(),
                k_bf16: block_mean.then_some(keys),
                k_mean: block_mean.then_some(&quantized.k_mean),
                rows,
                heads,
            })
        };
        let base = run(&k_d)?;
        let other = run(&perturbed_d)?;
        ensure!(
            head_bits_equal(&base, &other, rows, heads, 0),
            "head 0 changed when head 1 K changed block_mean={block_mean}"
        );
        ensure!(
            !head_bits_equal(&base, &other, rows, heads, 1),
            "head 1 ignored its own K block_mean={block_mean}"
        );
    }
    Ok(())
}

fn same_bits<T: Copy>(left: &[T], right: &[T], bits: impl Fn(T) -> u64) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| bits(*left) == bits(*right))
}

fn assert_fused_norm_matches(
    device: &Device,
    kernels: &Kernels,
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    rows: usize,
    heads: usize,
) -> Result<()> {
    let norm = crate::backend::gpu::cubin::module(&device.ctx, "norm")?;
    let rotary_q = norm.load_function("rmsnorm_rotary_q")?;
    let rotary_q_i8 = norm.load_function("rmsnorm_rotary_q_i8")?;
    let rotary_q_block = norm.load_function("rmsnorm_rotary_q_blockmean")?;
    let rotary_kv = norm.load_function("rmsnorm_rotary_kv")?;
    let rotary_kv_lowp = norm.load_function("rmsnorm_rotary_kv_lowp")?;
    let stream = &kernels.stream;
    let elements = rows * heads * super::DIM;
    let vectors = rows * heads;
    let rows_i = i32::try_from(rows)?;
    let heads_i = i32::try_from(heads)?;
    let vectors_i = i32::try_from(vectors)?;
    let dim = 128i32;
    let start = 0i32;
    let rotary = 8i32;
    let capacity = rows_i;
    let eps = 1.0e-6f32;
    let rotary_n = usize::try_from(rotary)?;
    let weight: Vec<bf16> = (0..super::DIM)
        .map(|channel| bf16::from_f32(0.5 + (channel % 17) as f32 * 0.01))
        .collect();
    let table: Vec<bf16> = (0..rows * rotary_n)
        .map(|index| bf16::from_f32(((index % 13) as f32 - 6.0) * 0.02))
        .collect();
    let weight_d = stream.clone_htod(&weight)?;
    let table_d = stream.clone_htod(&table)?;
    let x_q = kernels.upload(q)?;
    let x_k = kernels.upload(k)?;
    let x_v = kernels.upload(v)?;
    let quant = LaunchConfig {
        grid_dim: (u32::try_from(vectors.div_ceil(8))?, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut parent_q = stream.alloc_zeros::<bf16>(elements)?;
    unsafe {
        stream
            .launch_builder(&rotary_q)
            .arg(&x_q)
            .arg(&weight_d)
            .arg(&mut parent_q)
            .arg(&table_d)
            .arg(&start)
            .arg(&rows_i)
            .arg(&heads_i)
            .arg(&dim)
            .arg(&rotary)
            .arg(&capacity)
            .arg(&eps)
            .launch(super::rope_launch(rows, heads)?)?;
    }
    let parent_i8 = stream.alloc_zeros::<i8>(elements)?;
    let parent_scale = stream.alloc_zeros::<f32>(vectors)?;
    unsafe {
        stream
            .launch_builder(&kernels.quant_q)
            .arg(&parent_q)
            .arg(&parent_i8)
            .arg(&parent_scale)
            .arg(&vectors_i)
            .launch(quant)?;
    }
    let fused_i8 = stream.alloc_zeros::<i8>(elements)?;
    let fused_scale = stream.alloc_zeros::<f32>(vectors)?;
    unsafe {
        stream
            .launch_builder(&rotary_q_i8)
            .arg(&x_q)
            .arg(&weight_d)
            .arg(&fused_i8)
            .arg(&fused_scale)
            .arg(&table_d)
            .arg(&start)
            .arg(&rows_i)
            .arg(&heads_i)
            .arg(&dim)
            .arg(&rotary)
            .arg(&capacity)
            .arg(&eps)
            .launch(super::rope_launch(rows, heads)?)?;
    }
    let parent_i8_h = stream.clone_dtoh(&parent_i8)?;
    let fused_i8_h = stream.clone_dtoh(&fused_i8)?;
    ensure!(
        parent_i8_h == fused_i8_h && fused_i8_h.iter().any(|value| *value != 0),
        "rmsnorm_rotary_q_i8 differs from rmsnorm_rotary_q plus lowp_quantize_q_i8"
    );
    let parent_scale_h = stream.clone_dtoh(&parent_scale)?;
    let fused_scale_h = stream.clone_dtoh(&fused_scale)?;
    ensure!(
        same_bits(&parent_scale_h, &fused_scale_h, |value| {
            u64::from(value.to_bits())
        }),
        "rmsnorm_rotary_q_i8 scale differs"
    );
    let q_bar_len = super::q_bar_len(rows, heads)?;
    let parent_block = stream.alloc_zeros::<i8>(elements)?;
    let parent_block_scale = stream.alloc_zeros::<f32>(vectors)?;
    let parent_bar = stream.alloc_zeros::<f32>(q_bar_len)?;
    unsafe {
        stream
            .launch_builder(&kernels.quant_q_block)
            .arg(&parent_q)
            .arg(&parent_block)
            .arg(&parent_block_scale)
            .arg(&parent_bar)
            .arg(&rows_i)
            .arg(&heads_i)
            .launch(super::q_blockmean_launch(rows, heads)?)?;
    }
    let fused_block = stream.alloc_zeros::<i8>(elements)?;
    let fused_block_scale = stream.alloc_zeros::<f32>(vectors)?;
    let fused_bar = stream.alloc_zeros::<f32>(q_bar_len)?;
    unsafe {
        stream
            .launch_builder(&rotary_q_block)
            .arg(&x_q)
            .arg(&weight_d)
            .arg(&fused_block)
            .arg(&fused_block_scale)
            .arg(&fused_bar)
            .arg(&table_d)
            .arg(&start)
            .arg(&rows_i)
            .arg(&heads_i)
            .arg(&dim)
            .arg(&rotary)
            .arg(&capacity)
            .arg(&eps)
            .launch(super::q_blockmean_launch(rows, heads)?)?;
    }
    let parent_block_h = stream.clone_dtoh(&parent_block)?;
    let fused_block_h = stream.clone_dtoh(&fused_block)?;
    ensure!(
        parent_block_h == fused_block_h && fused_block_h.iter().any(|value| *value != 0),
        "rmsnorm_rotary_q_blockmean differs from rmsnorm_rotary_q plus lowp_quantize_q_blockmean"
    );
    let parent_block_scale_h = stream.clone_dtoh(&parent_block_scale)?;
    let fused_block_scale_h = stream.clone_dtoh(&fused_block_scale)?;
    let parent_bar_h = stream.clone_dtoh(&parent_bar)?;
    let fused_bar_h = stream.clone_dtoh(&fused_bar)?;
    ensure!(
        same_bits(&parent_block_scale_h, &fused_block_scale_h, |value| {
            u64::from(value.to_bits())
        }) && same_bits(&parent_bar_h, &fused_bar_h, |value| u64::from(
            value.to_bits()
        )) && fused_bar_h.iter().any(|value| value.to_bits() != 0),
        "rmsnorm_rotary_q_blockmean scale or q_bar differs"
    );
    let mut parent_k = stream.alloc_zeros::<bf16>(elements)?;
    let mut parent_v = stream.alloc_zeros::<bf16>(elements)?;
    unsafe {
        stream
            .launch_builder(&rotary_kv)
            .arg(&x_k)
            .arg(&weight_d)
            .arg(&x_v)
            .arg(&mut parent_k)
            .arg(&mut parent_v)
            .arg(&table_d)
            .arg(&start)
            .arg(&rows_i)
            .arg(&heads_i)
            .arg(&dim)
            .arg(&rotary)
            .arg(&capacity)
            .arg(&eps)
            .launch(super::rope_launch(rows, heads)?)?;
    }
    let launch_kv = |fp8: i32,
                     k_out: &mut CudaSlice<bf16>,
                     v_out: &mut CudaSlice<bf16>,
                     v_e4m3: &CudaSlice<u8>,
                     v_scale: &CudaSlice<f32>|
     -> Result<()> {
        unsafe {
            stream
                .launch_builder(&rotary_kv_lowp)
                .arg(&x_k)
                .arg(&weight_d)
                .arg(&x_v)
                .arg(k_out)
                .arg(v_out)
                .arg(v_e4m3)
                .arg(v_scale)
                .arg(&table_d)
                .arg(&start)
                .arg(&rows_i)
                .arg(&heads_i)
                .arg(&dim)
                .arg(&rotary)
                .arg(&capacity)
                .arg(&eps)
                .arg(&fp8)
                .launch(super::rope_launch(rows, heads)?)?;
        }
        Ok(())
    };
    let mut lowp_k = stream.alloc_zeros::<bf16>(elements)?;
    let mut lowp_v = stream.alloc_zeros::<bf16>(elements)?;
    let v_e4m3 = stream.alloc_zeros::<u8>(elements)?;
    let v_scale = stream.alloc_zeros::<f32>(vectors)?;
    launch_kv(0, &mut lowp_k, &mut lowp_v, &v_e4m3, &v_scale)?;
    let parent_k_h = stream.clone_dtoh(&parent_k)?;
    let parent_v_h = stream.clone_dtoh(&parent_v)?;
    let lowp_k_h = stream.clone_dtoh(&lowp_k)?;
    let lowp_v_h = stream.clone_dtoh(&lowp_v)?;
    ensure!(
        same_bits(&parent_k_h, &lowp_k_h, |value| u64::from(value.to_bits()))
            && same_bits(&parent_v_h, &lowp_v_h, |value| u64::from(value.to_bits())),
        "rmsnorm_rotary_kv_lowp fp8=0 differs from rmsnorm_rotary_kv"
    );
    let mut lowp_k = stream.alloc_zeros::<bf16>(elements)?;
    let mut lowp_v = stream.alloc_zeros::<bf16>(elements)?;
    let v_e4m3 = stream.alloc_zeros::<u8>(elements)?;
    let v_scale = stream.alloc_zeros::<f32>(vectors)?;
    launch_kv(1, &mut lowp_k, &mut lowp_v, &v_e4m3, &v_scale)?;
    let lowp_k_h = stream.clone_dtoh(&lowp_k)?;
    let lowp_v_h = stream.clone_dtoh(&lowp_v)?;
    let v_e4m3_h = stream.clone_dtoh(&v_e4m3)?;
    let v_scale_h = stream.clone_dtoh(&v_scale)?;
    let ref_e4m3 = stream.alloc_zeros::<u8>(elements)?;
    let ref_scale = stream.alloc_zeros::<f32>(vectors)?;
    unsafe {
        stream
            .launch_builder(&kernels.quant_v)
            .arg(&parent_v)
            .arg(&ref_e4m3)
            .arg(&ref_scale)
            .arg(&vectors_i)
            .launch(LaunchConfig {
                grid_dim: (u32::try_from(vectors.div_ceil(8))?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let ref_e4m3_h = stream.clone_dtoh(&ref_e4m3)?;
    let ref_scale_h = stream.clone_dtoh(&ref_scale)?;
    ensure!(
        same_bits(&parent_k_h, &lowp_k_h, |value| u64::from(value.to_bits()))
            && same_bits(&parent_v_h, &lowp_v_h, |value| u64::from(value.to_bits()))
            && v_e4m3_h == ref_e4m3_h
            && same_bits(&v_scale_h, &ref_scale_h, |value| u64::from(value.to_bits()))
            && v_e4m3_h.iter().any(|value| *value != 0),
        "rmsnorm_rotary_kv_lowp fp8=1 e4m3 differs from lowp_quantize_v_e4m3"
    );
    println!(
        "lowp_fused_norm rows={rows} heads={heads} q_i8=1 blockmean=1 kv=1 rotary={rotary} e4m3=1"
    );
    Ok(())
}

fn gain_rows(values: &[bf16], rows: usize, heads: usize, head_major: bool) -> Vec<bf16> {
    let dim = super::DIM;
    let mut out = values.to_vec();
    for token in 0..rows {
        let gain = (token + 1) as f32;
        for head in 0..heads {
            for channel in 0..dim {
                let index = if head_major {
                    (head * rows + token) * dim + channel
                } else {
                    (token * heads + head) * dim + channel
                };
                out[index] = bf16::from_f32(values[index].to_f32() * gain);
            }
        }
    }
    out
}

#[test]
#[ignore = "CUDA sm89, sm120 or sm121"]
fn lowp_attention_both_kernels() -> Result<()> {
    let device = Device::new(0)?;
    ensure!(
        matches!(device.info.arch, DeviceArchitecture::Cuda(89 | 120 | 121)),
        "generic lowp attention gate requires sm89, sm120 or sm121, found {}",
        device.info.arch
    );
    let bound = super::bind(&device)?;
    ensure!(
        bound.tma == device.info.arch.sm12x_family()
            && bound.fp8
            && bound.local_bytes == 0
            && bound.registers <= 160
            && bound.shared == super::FP8_SHARED,
        "bind tma={} fp8={} registers={} local={} shared={}",
        bound.tma,
        bound.fp8,
        bound.registers,
        bound.local_bytes,
        bound.shared
    );
    let kernels = Kernels::load(&device)?;
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::CUfunction_attribute as F;
        for (name, function) in [("fp8", &kernels.fp8), ("fp16", &kernels.fp16)] {
            let registers = function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
            let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            ensure!(
                local == 0 && registers <= 160,
                "{name} registers={registers} local={local}"
            );
        }
    }
    let (rows, heads) = (197usize, 2usize);
    let q = fill(rows, heads, false);
    let k = fill(rows, heads, true);
    let v = fill(rows, heads, true);
    let (fp8_rel, fp16_rel, tail_fp8, tail_fp16) = bar_layer(
        &kernels,
        &Layer {
            label: "both",
            rows,
            heads,
            q: &q,
            k: &k,
            v: &v,
        },
    )?;
    ensure!(
        rows / 64 >= 3 && rows % 64 != 0,
        "rows={rows} does not cover three full tiles and a partial tail"
    );
    ensure!(
        fp8_rel > 0.0 && fp8_rel <= REL_L2_BAR,
        "fp8 rel_l2 {fp8_rel} bar {REL_L2_BAR}"
    );
    ensure!(
        fp16_rel > 0.0 && fp16_rel <= REL_L2_BAR,
        "fp16 rel_l2 {fp16_rel} bar {REL_L2_BAR}"
    );
    ensure!(
        tail_fp8 <= REL_L2_BAR && tail_fp16 <= REL_L2_BAR,
        "tail fp8 {tail_fp8} fp16 {tail_fp16} bar {REL_L2_BAR}"
    );
    assert_block_mean_query_live(&kernels, &q, &k, &v, rows, heads)?;
    assert_head0_ignores_head1(&kernels, &q, &k, &v, rows, heads)?;
    assert_fused_norm_matches(&device, &kernels, &q, &k, &v, rows, heads)?;
    if bound.tma {
        let q_d = kernels.upload(&q)?;
        let k_d = kernels.upload(&k)?;
        let v_d = kernels.upload(&v)?;
        let flash = kernels.bf16(&q_d, &k_d, &v_d, rows, heads)?;
        let quantized = kernels.row_scales(&q_d, &k_d, &v_d, rows, heads, false)?;
        let run_tma = |qs: &CudaSlice<f32>, ks: &CudaSlice<f32>| -> Result<Vec<bf16>> {
            let out = kernels
                .stream
                .alloc_zeros::<bf16>(rows * heads * super::DIM)?;
            super::launch_fp8(
                &kernels.stream,
                &bound.attention,
                &super::Fp8Launch {
                    pack_v: bound.pack_v.as_ref(),
                    q: &quantized.q,
                    q_scale: qs,
                    k: &quantized.k,
                    k_scale: ks,
                    v: &quantized.v,
                    v_scale: &quantized.v_scale,
                    out: &out,
                    rows,
                    heads,
                    shared: bound.shared,
                    tma: true,
                },
            )?;
            kernels
                .stream
                .clone_dtoh(&out)
                .context("copy lowp TMA output")
        };
        let lowp = run_tma(&quantized.q_scale, &quantized.k_scale)?;
        let tma_rel = rel_l2(&lowp, &flash)?;
        let tail_start = (rows / 64) * 64;
        let tma_tail = rel_l2(
            &rows_slice(&lowp, heads, tail_start, rows),
            &rows_slice(&flash, heads, tail_start, rows),
        )?;
        let q_rot = kernels.stream.clone_htod(&neighbour_token_scales(
            &kernels.stream.clone_dtoh(&quantized.q_scale)?,
            rows,
            heads,
            false,
        ))?;
        let k_rot = kernels.stream.clone_htod(&neighbour_token_scales(
            &kernels.stream.clone_dtoh(&quantized.k_scale)?,
            rows,
            heads,
            true,
        ))?;
        let tma_ctl = rel_l2(&run_tma(&q_rot, &k_rot)?, &flash)?;
        ensure!(
            tma_rel > 0.0
                && tma_rel <= REL_L2_BAR
                && tma_tail <= REL_L2_BAR
                && tma_ctl > REL_L2_BAR,
            "tma rel_l2={tma_rel} tail={tma_tail} control={tma_ctl} bar={REL_L2_BAR}"
        );
        println!(
            "cuda_sm={} tma=1 cubin=lowp_attention_sm120 fp8_rel_l2={tma_rel:.8} tail_rel_l2={tma_tail:.8} control_rel_l2={tma_ctl:.8}",
            device.info.arch
        );
    }
    let q = gain_rows(&q, rows, heads, false);
    let k = gain_rows(&k, rows, heads, true);
    let v = gain_rows(&v, rows, heads, true);
    let q_d = kernels.upload(&q)?;
    let k_d = kernels.upload(&k)?;
    let v_d = kernels.upload(&v)?;
    let flash = kernels.bf16(&q_d, &k_d, &v_d, rows, heads)?;
    for block_mean in [false, true] {
        let quantized = kernels.row_scales(&q_d, &k_d, &v_d, rows, heads, block_mean)?;
        let q_host = kernels.stream.clone_dtoh(&quantized.q_scale)?;
        let k_host = kernels.stream.clone_dtoh(&quantized.k_scale)?;
        let q_rot = neighbour_token_scales(&q_host, rows, heads, false);
        let k_rot = neighbour_token_scales(&k_host, rows, heads, true);
        let q_scale = kernels.stream.clone_htod(&q_rot)?;
        let k_scale = kernels.stream.clone_htod(&k_rot)?;
        let q_bar_device = if block_mean {
            let host = kernels
                .stream
                .clone_dtoh(quantized.q_bar.as_ref().context("q bar")?)?;
            let rotated = neighbour_tile_q_bar(&host, rows.div_ceil(64), heads);
            Some(kernels.stream.clone_htod(&rotated)?)
        } else {
            None
        };
        let lowp = kernels.attention(&AttentionArgs {
            fp8: !block_mean,
            q: &quantized.q,
            q_scale: &q_scale,
            k: &quantized.k,
            k_scale: &k_scale,
            v_bf16: &v_d,
            v_e4m3: &quantized.v,
            v_scale: &quantized.v_scale,
            q_bar: q_bar_device.as_ref(),
            k_bf16: block_mean.then_some(&k_d),
            k_mean: block_mean.then_some(&quantized.k_mean),
            rows,
            heads,
        })?;
        let control = rel_l2(&lowp, &flash)?;
        println!(
            "lowp_attention_both_kernels rows={rows} heads={heads} block_mean={block_mean} control_rel_l2={control:.8}"
        );
        ensure!(
            control > REL_L2_BAR,
            "index control rel_l2 {control} does not exceed {REL_L2_BAR}"
        );
    }
    Ok(())
}

#[test]
fn lowp_capability_and_launch_guards() -> Result<()> {
    use DeviceArchitecture::Cuda;
    assert_eq!(super::attention_cubin(89), "lowp_attention");
    assert_eq!(super::attention_cubin(120), "lowp_attention_sm120");
    assert_eq!(super::attention_cubin(121), "lowp_attention_sm120");
    assert!(super::attention_uses_tma(120) && super::attention_uses_tma(121));
    assert!(!super::attention_uses_tma(89) && !super::attention_uses_tma(90));
    assert!(super::lowp_pv_e4m3(&Cuda(89)) && super::lowp_pv_e4m3(&Cuda(121)));
    assert!(!super::lowp_pv_e4m3(&Cuda(86)) && !super::lowp_pv_e4m3(&Cuda(75)));
    assert!(
        super::lowp_attention_supported(&Cuda(80)) && !super::lowp_attention_supported(&Cuda(75))
    );
    let launch = super::k_quantize_launch(37717, 56)?;
    let mean = super::k_channel_mean_launch(56)?;
    ensure!(
        launch.grid_dim == (590, 56, 1)
            && launch.block_dim == (128, 1, 1)
            && mean.grid_dim == (4, 56, 1)
            && mean.block_dim == (32, 1, 1),
        "k quant grid {:?} mean {:?}",
        launch.grid_dim,
        mean.grid_dim
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn lowp_attention_cubin_resources() -> Result<()> {
    use crate::test_support::sass::{cuobjdump_cubin, dump_cubin, function_resources};
    let built = crate::backend::gpu::cubin::arches();
    ensure!(!built.is_empty(), "lowp attention cubin missing");
    let want = [75, 80, 86, 89, 90, 120, 121];
    for sm in want {
        let Some(bytes) = crate::backend::gpu::cubin::bytes("lowp_attention", sm) else {
            println!("lowp_attention_cubin sm_{sm} not_in_build");
            continue;
        };
        let dump = cuobjdump_cubin(&format!("lowp-{sm}"), bytes, &["-res-usage"])?;
        ensure!(
            function_resources(&dump, "lowp_rel_l2_partial").is_err(),
            "sm_{sm} lowp_rel_l2_partial is still in the cubin"
        );
        for name in [
            "attention_lowp_d128_fp8",
            "attention_lowp_d128_fp16",
            "lowp_quantize_v_e4m3",
            "lowp_pack_v",
            "lowp_k_channel_mean",
        ] {
            let required = matches!(
                (name, sm),
                ("attention_lowp_d128_fp8", 89 | 90 | 120 | 121)
                    | ("attention_lowp_d128_fp16", 80 | 86 | 89 | 90 | 120 | 121)
                    | ("lowp_quantize_v_e4m3", 89 | 90 | 120 | 121)
                    | ("lowp_pack_v", 89)
                    | ("lowp_k_channel_mean", _)
            );
            let trap = sm == 75 && !matches!(name, "lowp_pack_v" | "lowp_k_channel_mean");
            match function_resources(&dump, name).ok() {
                Some((reg, stack, local)) => {
                    ensure!(
                        name != "lowp_pack_v" || sm == 89,
                        "unexpected {name} on sm_{sm}"
                    );
                    println!(
                        "lowp_attention_cubin sm_{sm} {name} REG={reg} STACK={stack} LOCAL={local}"
                    );
                    if trap {
                        ensure!(
                            reg == 4 && stack == 0 && local == 0,
                            "sm_{sm} {name} REG={reg} STACK={stack} LOCAL={local}"
                        );
                    } else if required {
                        ensure!(
                            reg > 4 && reg <= 160 && stack == 0 && local == 0,
                            "sm_{sm} {name} REG={reg} STACK={stack} LOCAL={local}"
                        );
                    }
                }
                None => {
                    println!("lowp_attention_cubin sm_{sm} {name} ABSENT");
                    ensure!(!required && !trap, "sm_{sm} {name} missing");
                }
            }
        }
    }
    if built.contains(&90) {
        ensure!(
            crate::backend::gpu::cubin::bytes("lowp_attention_sm90", 90).is_none(),
            "lowp_attention_sm90 is in the sm_90 build"
        );
        println!("lowp_attention_sm90 sm_90 ABSENT");
    }
    for sm in [120, 121].into_iter().filter(|sm| built.contains(sm)) {
        let Some(bytes) = crate::backend::gpu::cubin::bytes("lowp_attention_sm120", sm) else {
            anyhow::bail!("lowp_attention_sm120 missing from the sm_{sm} build");
        };
        let (sass, dump) = dump_cubin(&format!("lowp-sm120-{sm}"), bytes)?;
        let target = format!("code for sm_{sm}");
        ensure!(
            sass.contains(&target),
            "lowp_attention_sm120 missing native target {target}"
        );
        ensure!(
            sass.contains("IMMA.") && sass.contains("QMMA.") && sass.contains("UTMALDG."),
            "lowp_attention_sm120 sm_{sm} missing IMMA/QMMA/UTMALDG instructions"
        );
        let (reg, stack, local) = function_resources(&dump, "attention_lowp_d128_fp8")?;
        println!(
            "lowp_attention_sm120 sm_{sm} attention_lowp_d128_fp8 REG={reg} STACK={stack} LOCAL={local}"
        );
        ensure!(
            reg > 4 && reg <= 160 && stack == 0 && local == 0,
            "lowp_attention_sm120 REG={reg} STACK={stack} LOCAL={local}"
        );
    }
    Ok(())
}
