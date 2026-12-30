use super::*;
use std::borrow::Cow;

pub(super) fn checked_pixels(width: usize, height: usize) -> Result<usize> {
    ensure!(width > 0 && height > 0, "image dimensions must be positive");
    let count = width
        .checked_mul(height)
        .context("image dimensions overflow")?;
    ensure!(
        count <= MAX_SOURCE_PIXELS,
        "decoded image exceeds pixel limit"
    );
    Ok(count)
}

/// Qwen3-VL `smart_resize` for `(t, h, w)` (`t == 1` image, `t >= 2` video with temporal factor 2).
fn smart_resize_frames(
    (t, mut h, mut w): (usize, usize, usize),
    (min_px, max_px): (usize, usize),
) -> Result<(usize, usize)> {
    if t > 1 && (h < 32 || w < 32) {
        let s = (32.0 / h as f64).max(32.0 / w as f64);
        (h, w) = ((h as f64 * s) as usize, (w as f64 * s) as usize);
    }
    ensure!(
        h.max(w) as f64 / h.min(w) as f64 <= 200.0,
        "image aspect ratio exceeds 200"
    );
    let tb = if t == 1 {
        1
    } else {
        (t as f64 / 2.0).round_ties_even() as usize * 2
    };
    let (hf, wf, tf) = (h as f64, w as f64, t as f64);
    let mut oh = (hf / 32.0).round_ties_even() as usize * 32;
    let mut ow = (wf / 32.0).round_ties_even() as usize * 32;
    if tb * oh * ow > max_px {
        let b = (tf * hf * wf / max_px as f64).sqrt();
        oh = ((hf / b / 32.0).floor() as usize * 32).max(32);
        ow = ((wf / b / 32.0).floor() as usize * 32).max(32);
    } else if tb * oh * ow < min_px {
        let b = (min_px as f64 / (tf * hf * wf)).sqrt();
        oh = (hf * b / 32.0).ceil() as usize * 32;
        ow = (wf * b / 32.0).ceil() as usize * 32;
    }
    ensure!(oh > 0 && ow > 0, "resized dimensions zero");
    Ok((oh, ow))
}

pub fn smart_resize(h: usize, w: usize, min_px: usize, max_px: usize) -> Result<(usize, usize)> {
    checked_pixels(w, h)?;
    ensure!(
        min_px > 0 && min_px <= max_px && max_px <= 16_777_216,
        "invalid image pixel budget"
    );
    let (oh, ow) = smart_resize_frames((1, h, w), (min_px, max_px))?;
    ensure!(oh * ow <= max_px, "resized image exceeds pixel budget");
    Ok((oh, ow))
}

/// Qwen3-VL video `smart_resize` (`factor = 32`, `temporal_factor = 2`, model definition).
pub fn video_smart_resize(
    shape: (usize, usize, usize),
    budget: (usize, usize),
) -> Result<(usize, usize)> {
    ensure!(
        shape.0 >= 2 && shape.1 > 0 && shape.2 > 0,
        "video_smart_resize requires at least 2 frames and positive spatial size, got {}x{}x{}",
        shape.0,
        shape.1,
        shape.2
    );
    smart_resize_frames(shape, budget)
}

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

pub(super) struct WeightTable {
    pub(super) spans: Vec<(usize, usize, usize)>,
    pub(super) values: Vec<f64>,
}

struct FixedWeightTable {
    spans: Vec<(usize, usize, usize)>,
    values: Vec<i32>,
}

/// Normalised separable weights flattened into one buffer + `(first, offset, len)` spans.
pub(super) fn coefficients_flat(
    input: usize,
    output: usize,
    (kernel, radius): (fn(f64) -> f64, f64),
) -> WeightTable {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = radius * filter_scale;
    let est_taps = ((2.0 * support).ceil() as usize + 2).min(input);
    let mut spans = Vec::with_capacity(output);
    let mut values = Vec::with_capacity(output.saturating_mul(est_taps));
    for out in 0..output {
        let center = (out as f64 + 0.5) * scale;
        let start = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let end = ((center + support + 0.5).floor() as usize).min(input);
        let offset = values.len();
        for i in start..end {
            values.push(kernel((i as f64 + 0.5 - center) / filter_scale));
        }
        let slice = &mut values[offset..];
        let sum: f64 = slice.iter().sum();
        for weight in slice.iter_mut() {
            *weight /= sum;
        }
        spans.push((start, offset, end - start));
    }
    WeightTable { spans, values }
}

fn coefficients_fixed22(
    input: usize,
    output: usize,
    filter: (fn(f64) -> f64, f64),
) -> FixedWeightTable {
    let table = coefficients_flat(input, output, filter);
    let values = table
        .values
        .into_iter()
        .map(|w| (w * 4194304.0).round() as i32)
        .collect();
    FixedWeightTable {
        spans: table.spans,
        values,
    }
}

fn resize_workers(pixels: usize, rows: usize) -> usize {
    if pixels >= 65_536 && rows >= 4 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(rows)
    } else {
        1
    }
}

fn hpass_f64_rows<const C: usize>(
    src: &[u8],
    dst: &mut [u8],
    (in_width, out_width): (usize, usize),
    weights: &WeightTable,
) {
    let in_row_bytes = in_width * C;
    let out_row_bytes = out_width * C;
    for (src_row, dst_row) in src
        .chunks_exact(in_row_bytes)
        .zip(dst.chunks_exact_mut(out_row_bytes))
    {
        for (x, &(first, offset, len)) in weights.spans.iter().enumerate() {
            let taps = &weights.values[offset..offset + len];
            let mut acc = [0.0f64; C];
            let mut p_off = first * C;
            for &w in taps {
                for (a, &px) in acc.iter_mut().zip(&src_row[p_off..p_off + C]) {
                    *a += w * f64::from(px);
                }
                p_off += C;
            }
            let out_off = x * C;
            for (d, &a) in dst_row[out_off..out_off + C].iter_mut().zip(&acc) {
                *d = a.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn hpass_fixed22_rows<const C: usize>(
    src: &[u8],
    dst: &mut [u8],
    (in_width, out_width): (usize, usize),
    weights: &FixedWeightTable,
) {
    let in_row_bytes = in_width * C;
    let out_row_bytes = out_width * C;
    for (src_row, dst_row) in src
        .chunks_exact(in_row_bytes)
        .zip(dst.chunks_exact_mut(out_row_bytes))
    {
        for (x, &(first, offset, len)) in weights.spans.iter().enumerate() {
            let taps = &weights.values[offset..offset + len];
            let mut acc = [1i64 << 21; C];
            let mut p_off = first * C;
            for &w in taps {
                let w64 = i64::from(w);
                for (a, &px) in acc.iter_mut().zip(&src_row[p_off..p_off + C]) {
                    *a += w64 * i64::from(px);
                }
                p_off += C;
            }
            let out_off = x * C;
            for (d, &a) in dst_row[out_off..out_off + C].iter_mut().zip(&acc) {
                *d = (a >> 22).clamp(0, 255) as u8;
            }
        }
    }
}

fn run_hpass_f64(
    src: &[u8],
    dst: &mut [u8],
    (height, in_width, out_width, channels): (usize, usize, usize, usize),
    weights: &WeightTable,
) {
    let run_slice = |s: &[u8], d: &mut [u8]| match channels {
        1 => hpass_f64_rows::<1>(s, d, (in_width, out_width), weights),
        2 => hpass_f64_rows::<2>(s, d, (in_width, out_width), weights),
        3 => hpass_f64_rows::<3>(s, d, (in_width, out_width), weights),
        4 => hpass_f64_rows::<4>(s, d, (in_width, out_width), weights),
        _ => unreachable!(),
    };
    let workers = resize_workers(height * out_width, height);
    if workers <= 1 {
        run_slice(src, dst);
        return;
    }
    let rows_per = height.div_ceil(workers);
    let in_chunk = rows_per * in_width * channels;
    let out_chunk = rows_per * out_width * channels;
    std::thread::scope(|scope| {
        for (s, d) in src.chunks(in_chunk).zip(dst.chunks_mut(out_chunk)) {
            scope.spawn(move || run_slice(s, d));
        }
    });
}

fn run_hpass_fixed22(
    src: &[u8],
    dst: &mut [u8],
    (height, in_width, out_width, channels): (usize, usize, usize, usize),
    weights: &FixedWeightTable,
) {
    let run_slice = |s: &[u8], d: &mut [u8]| match channels {
        1 => hpass_fixed22_rows::<1>(s, d, (in_width, out_width), weights),
        2 => hpass_fixed22_rows::<2>(s, d, (in_width, out_width), weights),
        3 => hpass_fixed22_rows::<3>(s, d, (in_width, out_width), weights),
        4 => hpass_fixed22_rows::<4>(s, d, (in_width, out_width), weights),
        _ => unreachable!(),
    };
    let workers = resize_workers(height * out_width, height);
    if workers <= 1 {
        run_slice(src, dst);
        return;
    }
    let rows_per = height.div_ceil(workers);
    let in_chunk = rows_per * in_width * channels;
    let out_chunk = rows_per * out_width * channels;
    std::thread::scope(|scope| {
        for (s, d) in src.chunks(in_chunk).zip(dst.chunks_mut(out_chunk)) {
            scope.spawn(move || run_slice(s, d));
        }
    });
}

/// Vertical pass with tap loop hoisted outside x into an L1-resident row accumulator
/// (exact left-to-right fold order, unit-stride auto-vectorizable reads).
fn run_vpass_f64(
    src: &[u8],
    dst: &mut [u8],
    (out_height, row_bytes): (usize, usize),
    weights: &WeightTable,
) {
    let run_slice = |start_y: usize, out_slice: &mut [u8]| {
        let mut acc = vec![0.0f64; row_bytes];
        for (local_y, out_row) in out_slice.chunks_exact_mut(row_bytes).enumerate() {
            let (first, offset, len) = weights.spans[start_y + local_y];
            acc.fill(0.0);
            for (i, &w) in weights.values[offset..offset + len].iter().enumerate() {
                let src_row = &src[(first + i) * row_bytes..(first + i + 1) * row_bytes];
                for (a, &px) in acc.iter_mut().zip(src_row) {
                    *a += w * f64::from(px);
                }
            }
            for (d, &a) in out_row.iter_mut().zip(&acc) {
                *d = a.round().clamp(0.0, 255.0) as u8;
            }
        }
    };
    let workers = resize_workers(out_height * row_bytes / 3, out_height);
    if workers <= 1 {
        run_slice(0, dst);
        return;
    }
    let rows_per = out_height.div_ceil(workers);
    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in dst.chunks_mut(rows_per * row_bytes).enumerate() {
            let start_y = chunk_idx * rows_per;
            scope.spawn(move || run_slice(start_y, out_chunk));
        }
    });
}

fn run_vpass_fixed22(
    src: &[u8],
    dst: &mut [u8],
    (out_height, row_bytes): (usize, usize),
    weights: &FixedWeightTable,
) {
    let run_slice = |start_y: usize, out_slice: &mut [u8]| {
        let mut acc = vec![0i64; row_bytes];
        for (local_y, out_row) in out_slice.chunks_exact_mut(row_bytes).enumerate() {
            let (first, offset, len) = weights.spans[start_y + local_y];
            acc.fill(1i64 << 21);
            for (i, &w) in weights.values[offset..offset + len].iter().enumerate() {
                let w64 = i64::from(w);
                let src_row = &src[(first + i) * row_bytes..(first + i + 1) * row_bytes];
                for (a, &px) in acc.iter_mut().zip(src_row) {
                    *a += w64 * i64::from(px);
                }
            }
            for (d, &a) in out_row.iter_mut().zip(&acc) {
                *d = (a >> 22).clamp(0, 255) as u8;
            }
        }
    };
    let workers = resize_workers(out_height * row_bytes / 3, out_height);
    if workers <= 1 {
        run_slice(0, dst);
        return;
    }
    let rows_per = out_height.div_ceil(workers);
    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in dst.chunks_mut(rows_per * row_bytes).enumerate() {
            let start_y = chunk_idx * rows_per;
            scope.spawn(move || run_slice(start_y, out_chunk));
        }
    });
}

// Tensor-resize parity bounds: resized u8 <= 2, FP32 <= 4/255 + 4*EPS, BF16 <= that + 1/256; else bit-exact.
pub(super) fn resize_bicubic(image: &RgbImage, width: usize, height: usize) -> Vec<u8> {
    resize_separable(image, width, height, (cubic, 2.0))
}

/// Lanczos-3 `sinc(x) sinc(x / 3)` for `|x| < 3`, else 0.
pub(super) fn lanczos(x: f64) -> f64 {
    let sinc = |v: f64| {
        if v == 0.0 {
            1.0
        } else {
            (std::f64::consts::PI * v).sin() / (std::f64::consts::PI * v)
        }
    };
    if x.abs() < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Separable resize with `filter` (kernel, radius): horizontal pass then vertical pass, each rounded to u8; an axis
/// of unchanged size avoids extra copies.
pub(super) fn resize_separable(
    image: &RgbImage,
    width: usize,
    height: usize,
    filter: (fn(f64) -> f64, f64),
) -> Vec<u8> {
    let horizontal: Cow<'_, [u8]> = if width == image.width {
        Cow::Borrowed(&image.pixels)
    } else {
        let weights = coefficients_flat(image.width, width, filter);
        let mut buffer = vec![0; width * image.height * 3];
        run_hpass_f64(
            &image.pixels,
            &mut buffer,
            (image.height, image.width, width, 3),
            &weights,
        );
        Cow::Owned(buffer)
    };
    if height == image.height {
        return horizontal.into_owned();
    }
    let weights = coefficients_flat(image.height, height, filter);
    let mut result = vec![0; width * height * 3];
    run_vpass_f64(&horizontal, &mut result, (height, width * 3), &weights);
    result
}

#[derive(Clone, Copy)]
pub enum ResizeRounding {
    F64,
    Fixed22,
}

/// Separable radius-3 Lanczos on interleaved u8 pixels.
pub fn resize_lanczos(
    input: &[u8],
    shape: [usize; 3],
    output: [usize; 2],
    rounding: ResizeRounding,
) -> Result<Vec<u8>> {
    let [height, width, channels] = shape;
    let [out_height, out_width] = output;
    ensure!(
        height > 0 && width > 0 && out_height > 0 && out_width > 0 && (1..=4).contains(&channels),
        "Lanczos dimensions/channels"
    );
    let count = |h: usize, w: usize| {
        h.checked_mul(w)
            .and_then(|n| n.checked_mul(channels))
            .context("Lanczos extent overflow")
    };
    ensure!(input.len() == count(height, width)?, "Lanczos input extent");
    if [height, width] == output {
        return Ok(input.to_vec());
    }
    let source: Cow<'_, [u8]> = if channels == 4 {
        let mut premul = input.to_vec();
        for p in premul.as_chunks_mut::<4>().0.iter_mut() {
            for c in 0..3 {
                p[c] = ((u32::from(p[c]) * u32::from(p[3]) + 127) / 255) as u8;
            }
        }
        Cow::Owned(premul)
    } else {
        Cow::Borrowed(input)
    };
    let horizontal: Cow<'_, [u8]> = if width == out_width {
        source
    } else {
        let mut target = vec![0; count(height, out_width)?];
        match rounding {
            ResizeRounding::F64 => {
                let weights = coefficients_flat(width, out_width, (lanczos, 3.0));
                run_hpass_f64(
                    &source,
                    &mut target,
                    (height, width, out_width, channels),
                    &weights,
                );
            }
            ResizeRounding::Fixed22 => {
                let weights = coefficients_fixed22(width, out_width, (lanczos, 3.0));
                run_hpass_fixed22(
                    &source,
                    &mut target,
                    (height, width, out_width, channels),
                    &weights,
                );
            }
        }
        Cow::Owned(target)
    };
    let mut target = if height == out_height {
        horizontal.into_owned()
    } else {
        let mut target = vec![0; count(out_height, out_width)?];
        let row_bytes = out_width * channels;
        match rounding {
            ResizeRounding::F64 => {
                let weights = coefficients_flat(height, out_height, (lanczos, 3.0));
                run_vpass_f64(&horizontal, &mut target, (out_height, row_bytes), &weights);
            }
            ResizeRounding::Fixed22 => {
                let weights = coefficients_fixed22(height, out_height, (lanczos, 3.0));
                run_vpass_fixed22(&horizontal, &mut target, (out_height, row_bytes), &weights);
            }
        }
        target
    };
    if channels == 4 {
        for p in target.as_chunks_mut::<4>().0.iter_mut() {
            if p[3] != 0 && p[3] != 255 {
                for c in 0..3 {
                    p[c] = (u32::from(p[c]) * 255 / u32::from(p[3])).min(255) as u8;
                }
            }
        }
    }
    Ok(target)
}
