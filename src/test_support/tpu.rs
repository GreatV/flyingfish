use crate::backend::tpu::{TpuBuffer, TpuDevice, TpuExecutable, plan::TpuTopology};
use crate::models::minimax_h3::H3Spec;
use crate::models::minimax_h3::VaeSpec;
use crate::models::minimax_h3::VaeTiles;
use crate::numerics::verify;
use anyhow::{Context, Result, ensure};
use half::bf16;
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::Serialize;
use std::{
    env,
    fs::{self, File},
    ops::Range,
    path::{Path, PathBuf},
};

pub(crate) const HBM_RELEASE_SLACK_BYTES: i64 = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct TensorMetrics {
    pub elements: usize,
    pub max_abs: f64,
    pub mean_abs: f64,
    pub rmse: f64,
    pub rel_l2: f64,
    pub rel_max_abs: f64,
    pub cosine: f64,
}

impl TensorMetrics {
    pub(crate) fn within_rmse(&self, rmse_tol: f64, max_abs_tol: f64) -> bool {
        self.rmse <= rmse_tol && self.max_abs <= max_abs_tol
    }

    pub(crate) fn within_rel(&self, rel_l2_tol: f64, rel_max_abs_tol: f64) -> bool {
        self.rel_l2 <= rel_l2_tol && self.rel_max_abs <= rel_max_abs_tol
    }
}

pub(crate) fn metrics<A: verify::Scalar, B: verify::Scalar>(
    cand: &[A],
    reference: &[B],
) -> Result<TensorMetrics> {
    let m = verify::metrics("tpu.gate", cand, reference)?;
    let rel_max_abs = m.max_abs / m.peak_ref.max(1e-30);
    Ok(TensorMetrics {
        elements: cand.len(),
        max_abs: m.max_abs,
        mean_abs: m.mean_abs,
        rmse: m.rmse,
        rel_l2: m.rel_rmse,
        rel_max_abs,
        cosine: m.cosine,
    })
}

pub(crate) fn metrics_partitioned_bf16(
    cand: &[bf16],
    reference: &[bf16],
    rows: usize,
    cols: usize,
    outliers: &[usize],
) -> Result<(TensorMetrics, TensorMetrics)> {
    ensure!(
        cand.len() == rows * cols && reference.len() == rows * cols,
        "partitioned len mismatch"
    );
    let mut is_out = vec![false; cols];
    for &c in outliers {
        ensure!(c < cols, "outlier channel {c} >= {cols}");
        is_out[c] = true;
    }
    let mut bulk_a = Vec::with_capacity(rows * (cols - outliers.len()));
    let mut bulk_b = Vec::with_capacity(rows * (cols - outliers.len()));
    let mut out_a = Vec::with_capacity(rows * outliers.len());
    let mut out_b = Vec::with_capacity(rows * outliers.len());
    for (row_a, row_b) in cand.chunks_exact(cols).zip(reference.chunks_exact(cols)) {
        for ((&a, &b), &out) in row_a.iter().zip(row_b).zip(&is_out) {
            if out {
                out_a.push(a);
                out_b.push(b);
            } else {
                bulk_a.push(a);
                bulk_b.push(b);
            }
        }
    }
    Ok((metrics(&bulk_a, &bulk_b)?, metrics(&out_a, &out_b)?))
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ControlReport {
    pub name: String,
    pub rel_l2: f64,
    pub rel_max_abs: f64,
    pub min_expected_rel_l2: f64,
    pub failed_as_required: bool,
}

pub(crate) fn record_control(
    tag: &str,
    name: impl Into<String>,
    m: &TensorMetrics,
    tol: f64,
    mult: f64,
) -> ControlReport {
    let min_expected_rel_l2 = mult * tol;
    let ctrl = ControlReport {
        name: name.into(),
        rel_l2: m.rel_l2,
        rel_max_abs: m.rel_max_abs,
        min_expected_rel_l2,
        failed_as_required: m.rel_l2 > min_expected_rel_l2,
    };
    println!(
        "{tag} name={} rel_l2={:.6e} rel_max_abs={:.6e} min_expected={:.6e} mult_over_tol={:.2}x failed_as_required={}",
        ctrl.name,
        ctrl.rel_l2,
        ctrl.rel_max_abs,
        ctrl.min_expected_rel_l2,
        ctrl.rel_l2 / tol,
        ctrl.failed_as_required
    );
    ctrl
}

pub(crate) fn gate_out_dir() -> Option<PathBuf> {
    env::var_os("FF_TPU_GATE_OUT").map(PathBuf::from)
}

pub(crate) fn write_json_summary<T: Serialize>(
    out_dir: Option<&Path>,
    filename: &str,
    value: &T,
) -> Result<()> {
    if let Some(dir) = out_dir {
        fs::create_dir_all(dir)?;
        let path = dir.join(filename);
        fs::write(&path, serde_json::to_string_pretty(value)?)
            .with_context(|| format!("write {}", path.display()))?;
    }
    Ok(())
}

pub(crate) fn check_hbm_release(dev: &TpuDevice, before: i64, slack: i64) -> Result<(i64, bool)> {
    let after = dev.memory_stats()?.bytes_in_use;
    Ok((after, after.saturating_sub(before) <= slack))
}

pub(crate) fn exec_f32(
    exec: &TpuExecutable,
    inputs: &[&TpuBuffer],
    out_elems: usize,
    label: &str,
) -> Result<Vec<f32>> {
    exec.execute(inputs, &[out_elems * 4])?
        .pop()
        .with_context(|| format!("{label} returned zero outputs"))?
        .download_f32()
}

pub(crate) fn exec_bf16(
    exec: &TpuExecutable,
    inputs: &[&TpuBuffer],
    out_elems: usize,
    label: &str,
) -> Result<Vec<bf16>> {
    exec.execute(inputs, &[out_elems * 2])?
        .pop()
        .with_context(|| format!("{label} returned zero outputs"))?
        .download_bf16()
}

pub(crate) fn open_st_mmap(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // SAFETY: read-only memory map of an immutable fixture file.
    unsafe { MmapOptions::new().map(&file) }.with_context(|| format!("mmap {}", path.display()))
}

fn st_view<'a>(
    st: &SafeTensors<'a>,
    name: &str,
    dtype: Dtype,
    expected: Option<&[usize]>,
) -> Result<TensorView<'a>> {
    let v = st.tensor(name).with_context(|| format!("missing {name}"))?;
    ensure!(
        v.dtype() == dtype && expected.is_none_or(|shape| v.shape() == shape),
        "{name} dtype/shape {:?}/{:?} != {dtype:?}/{expected:?}",
        v.dtype(),
        v.shape()
    );
    Ok(v)
}

pub(crate) fn st_read_bf16(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<bf16>> {
    let v = st_view(st, name, Dtype::BF16, Some(shape))?;
    Ok(v.data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c))
        .collect())
}

pub(crate) fn st_read_bf16_any(st: &SafeTensors<'_>, name: &str) -> Result<Vec<bf16>> {
    let v = st_view(st, name, Dtype::BF16, None)?;
    Ok(v.data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c))
        .collect())
}

pub(crate) fn st_read_f32(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let v = st_view(st, name, Dtype::F32, Some(shape))?;
    Ok(v.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

pub(crate) fn st_read_f32_any(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let v = st_view(st, name, Dtype::F32, None)?;
    Ok(v.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

pub(crate) fn st_read_i32(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<i32>> {
    let v = st_view(st, name, Dtype::I32, Some(shape))?;
    Ok(v.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect())
}

pub(crate) fn st_read_i32_as_u8(
    st: &SafeTensors<'_>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<u8>> {
    st_read_i32(st, name, shape)?
        .into_iter()
        .map(|v| u8::try_from(v).with_context(|| format!("{name} u8 overflow: {v}")))
        .collect()
}

pub(crate) fn st_read_i32_as_u32(
    st: &SafeTensors<'_>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<u32>> {
    st_read_i32(st, name, shape)?
        .into_iter()
        .map(|v| u32::try_from(v).with_context(|| format!("{name} u32 overflow: {v}")))
        .collect()
}

pub(crate) fn st_read_u8(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
    Ok(st_view(st, name, Dtype::U8, Some(shape))?.data().to_vec())
}

pub(crate) fn st_read_f64_pos(
    st: &SafeTensors<'_>,
    name: &str,
    rows: usize,
) -> Result<Vec<[f64; 3]>> {
    let v = st_view(st, name, Dtype::F64, Some(&[rows, 3]))?;
    let flat: Vec<f64> = v
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    Ok(flat.as_chunks::<3>().0.to_vec())
}

pub(crate) fn slice_frames<T: Copy>(
    data: &[T],
    channels: usize,
    total_frames: usize,
    spatial_plane: usize,
    range: Range<usize>,
) -> Result<Vec<T>> {
    ensure!(range.start < range.end && range.end <= total_frames);
    let mut out = Vec::with_capacity(channels * range.len() * spatial_plane);
    for c in 0..channels {
        let a = (c * total_frames + range.start) * spatial_plane;
        let b = (c * total_frames + range.end) * spatial_plane;
        out.extend_from_slice(&data[a..b]);
    }
    Ok(out)
}

pub(crate) fn test_topology(
    chip_kind: &str,
    hbm_limit_bytes: u64,
    host_available_bytes: u64,
) -> TpuTopology {
    TpuTopology {
        chip_kind: chip_kind.into(),
        hbm_limit_bytes,
        hbm_baseline_used_bytes: 0,
        host_available_bytes,
        has_pinned_host: true,
        h2d_bytes_per_s: None,
    }
}

pub(crate) fn test_h3_spec() -> Result<H3Spec> {
    H3Spec::parse(&serde_json::from_str(include_str!(
        "../../tests/data/minimax-h3-transformer-config.json"
    ))?)
}

pub(crate) fn test_video_vae_spec() -> VaeSpec {
    VaeSpec {
        in_channels: 3,
        out_channels: 3,
        latent_channels: 24,
        block_out_channels: vec![128, 256, 512, 512],
        layers_per_block: 2,
        spatial_factors: vec![2, 2, 2, 2],
        temporal_factors: vec![1, 2, 2, 1],
        spatial_ratio: 16,
        temporal_ratio: 4,
        dim: 2048,
        layers: 36,
        heads: 32,
        head_dim: 64,
        registers: 4,
        ffn: 8192,
        rope_theta: 100.0,
        rope_dims: 48,
        norm_eps: 1e-5,
        clip_length: 17,
        token_drop: 3,
        groups: 32,
        encoder_eps: 1e-6,
        latents_mean: vec![0.0; 24],
        latents_std: vec![1.0; 24],
    }
}

pub(crate) fn naive_linear_blend_bf16(a: bf16, b: bf16, position: usize, extent: usize) -> bf16 {
    let p = bf16::from_f32(position as f32).to_f32();
    let w = bf16::from_f32(p / extent as f32);
    let inv = bf16::from_f32(1.0_f32 - w.to_f32());
    let ta = bf16::from_f32(a.to_f32() * inv.to_f32());
    let tb = bf16::from_f32(b.to_f32() * w.to_f32());
    bf16::from_f32(ta.to_f32() + tb.to_f32())
}

pub(crate) fn stitch_naive_bf16(
    tiles_data: &[bf16],
    tiles: &VaeTiles,
    channels: usize,
    [canvas_h, canvas_w]: [usize; 2],
    reverse: bool,
) -> Result<Vec<bf16>> {
    let rows = tiles.rows.0.len();
    let cols = tiles.cols.0.len();
    let tile_h = tiles.height;
    let tile_w = tiles.width;
    let tile_plane = tile_h * tile_w;
    let tile_size = channels * tile_plane;
    ensure!(tiles_data.len() == rows * cols * tile_size);
    let canvas_plane = canvas_h * canvas_w;
    let mut canvas = vec![bf16::ZERO; channels * canvas_plane];
    for y_out in 0..canvas_h {
        let mut r = 0usize;
        while r + 1 < rows && tiles.rows.0[r + 1] <= y_out {
            r += 1;
        }
        let y = y_out - tiles.rows.0[r];
        for x_out in 0..canvas_w {
            let mut c_tile = 0usize;
            while c_tile + 1 < cols && tiles.cols.0[c_tile + 1] <= x_out {
                c_tile += 1;
            }
            let x = x_out - tiles.cols.0[c_tile];
            let cur_tile = (r * cols + c_tile) * tile_size;
            for ch in 0..channels {
                let base = ch * tile_plane;
                let mut v = tiles_data[cur_tile + base + y * tile_w + x];
                if r > 0 && y < tiles.rows.1[r - 1] {
                    let above_y = y + tile_h - tiles.rows.1[r - 1];
                    let above_tile = ((r - 1) * cols + c_tile) * tile_size;
                    let a = tiles_data[above_tile + base + above_y * tile_w + x];
                    let (lhs, rhs) = if reverse { (v, a) } else { (a, v) };
                    v = naive_linear_blend_bf16(lhs, rhs, y, tiles.rows.1[r - 1]);
                }
                if c_tile > 0 && x < tiles.cols.1[c_tile - 1] {
                    let left_x = x + tile_w - tiles.cols.1[c_tile - 1];
                    let left_tile = (r * cols + c_tile - 1) * tile_size;
                    let a = tiles_data[left_tile + base + y * tile_w + left_x];
                    let (lhs, rhs) = if reverse { (v, a) } else { (a, v) };
                    v = naive_linear_blend_bf16(lhs, rhs, x, tiles.cols.1[c_tile - 1]);
                }
                canvas[ch * canvas_plane + y_out * canvas_w + x_out] = v;
            }
        }
    }
    Ok(canvas)
}

pub(crate) fn assert_f32_conv_highest(mlir: &str, expected_convs: usize) {
    let mut count = 0usize;
    for line in mlir.lines() {
        if !line.contains("stablehlo.convolution(") {
            continue;
        }
        assert!(
            line.contains(
                "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
            ),
            "F32 convolution missing HIGHEST precision: {line}"
        );
        count += 1;
    }
    assert_eq!(count, expected_convs, "F32 convolution count");
}

pub(crate) fn assert_dot_precisions(
    mlir: &str,
    expected_f32_highest: usize,
    expected_bf16_default: usize,
) {
    let mut f32_highest = 0usize;
    let mut bf16_default = 0usize;
    for line in mlir.lines() {
        if !line.contains("stablehlo.dot_general") {
            continue;
        }
        if line.contains("xf32>, tensor<") {
            assert!(
                line.contains("precision = [HIGHEST, HIGHEST]"),
                "F32 dot_general missing HIGHEST precision: {line}"
            );
            f32_highest += 1;
        } else if line.contains("xbf16>, tensor<") {
            assert!(
                line.contains("precision = [DEFAULT, DEFAULT]")
                    && line.contains("-> tensor<")
                    && line.trim_end().ends_with("xf32>"),
                "BF16 dot_general must use DEFAULT precision with f32 result: {line}"
            );
            bf16_default += 1;
        } else {
            panic!("unexpected dot_general operand dtype: {line}");
        }
    }
    assert_eq!(f32_highest, expected_f32_highest, "F32 HIGHEST dot count");
    assert_eq!(
        bf16_default, expected_bf16_default,
        "BF16 DEFAULT dot count"
    );
}
