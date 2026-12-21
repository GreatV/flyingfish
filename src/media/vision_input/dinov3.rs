use super::*;

/// DINOv3 2D axial RoPE table `[prefix_tokens + patches_h * patches_w, head_dim]` in F32 for
/// `rotary_prefix_kv`: the first `prefix_tokens` rows are identity `(cos=1, sin=0)`, and each patch
/// row holds `[cos_h(0..head_dim/4), cos_w(0..head_dim/4), sin_h(0..head_dim/4), sin_w(0..head_dim/4)]`.
pub fn dinov3_rope_table_f32(
    prefix_tokens: usize,
    patches_h: u32,
    patches_w: u32,
    head_dim: u32,
    rope_theta: f32,
) -> Result<Vec<f32>> {
    ensure!(
        patches_h > 0
            && patches_w > 0
            && head_dim > 0
            && head_dim.is_multiple_of(4)
            && rope_theta.is_finite()
            && rope_theta > 0.0,
        "invalid DINOv3 RoPE geometry"
    );
    let quarter = (head_dim / 4) as usize;
    let half = (head_dim / 2) as usize;
    let dim = head_dim as usize;
    let patches = usize::try_from(patches_h)?
        .checked_mul(usize::try_from(patches_w)?)
        .context("DINOv3 patch count overflow")?;
    let total_rows = prefix_tokens
        .checked_add(patches)
        .context("DINOv3 RoPE row count overflow")?;
    let mut table = Vec::with_capacity(
        total_rows
            .checked_mul(dim)
            .context("DINOv3 RoPE table size overflow")?,
    );
    let one = 1.0f32;
    let zero = 0.0f32;
    for _ in 0..prefix_tokens {
        table.extend(std::iter::repeat_n(one, half));
        table.extend(std::iter::repeat_n(zero, half));
    }
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|j| 1.0f32 / rope_theta.powf((4 * j) as f32 / head_dim as f32))
        .collect();
    let coords_h: Vec<f32> = (0..patches_h)
        .map(|i| 2.0f32 * ((i as f32 + 0.5f32) / patches_h as f32) - 1.0f32)
        .collect();
    let coords_w: Vec<f32> = (0..patches_w)
        .map(|i| 2.0f32 * ((i as f32 + 0.5f32) / patches_w as f32) - 1.0f32)
        .collect();
    let two_pi = 2.0f32 * std::f32::consts::PI;
    let mut cos_h = Vec::with_capacity(coords_h.len() * quarter);
    let mut sin_h = Vec::with_capacity(coords_h.len() * quarter);
    for &ch in &coords_h {
        for &freq in &inv_freq {
            let angle = two_pi * ch * freq;
            cos_h.push(angle.cos());
            sin_h.push(angle.sin());
        }
    }
    let mut cos_w = Vec::with_capacity(coords_w.len() * quarter);
    let mut sin_w = Vec::with_capacity(coords_w.len() * quarter);
    for &cw in &coords_w {
        for &freq in &inv_freq {
            let angle = two_pi * cw * freq;
            cos_w.push(angle.cos());
            sin_w.push(angle.sin());
        }
    }
    for hi in 0..coords_h.len() {
        let h_cos = &cos_h[hi * quarter..(hi + 1) * quarter];
        let h_sin = &sin_h[hi * quarter..(hi + 1) * quarter];
        for wi in 0..coords_w.len() {
            let w_cos = &cos_w[wi * quarter..(wi + 1) * quarter];
            let w_sin = &sin_w[wi * quarter..(wi + 1) * quarter];
            table.extend_from_slice(h_cos);
            table.extend_from_slice(w_cos);
            table.extend_from_slice(h_sin);
            table.extend_from_slice(w_sin);
        }
    }
    Ok(table)
}

pub fn dinov3_rope_table_bf16(
    prefix_tokens: usize,
    patches_h: u32,
    patches_w: u32,
    head_dim: u32,
    rope_theta: f32,
) -> Result<Vec<half::bf16>> {
    Ok(
        dinov3_rope_table_f32(prefix_tokens, patches_h, patches_w, head_dim, rope_theta)?
            .into_iter()
            .map(half::bf16::from_f32)
            .collect(),
    )
}

/// Normalizes an `F32` CHW `[3, height, width]` image by `(x - mean[c]) / std[c]` and packs it into
/// the `[3, side, rows * side]` layout consumed by `vision_patch_rows`.
pub fn dinov3_pack_normalized_chw(
    chw: &[f32],
    height: usize,
    width: usize,
    side: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>> {
    ensure!(
        height > 0
            && width > 0
            && side > 0
            && height.is_multiple_of(side)
            && width.is_multiple_of(side)
            && std.iter().all(|&s| s.is_finite() && s > 0.0)
            && mean.iter().all(|&m| m.is_finite()),
        "invalid DINOv3 image packing geometry"
    );
    let plane = height.checked_mul(width).context("image plane overflow")?;
    let total = plane.checked_mul(3).context("image size overflow")?;
    ensure!(chw.len() == total, "DINOv3 CHW input length mismatch");
    let patches_h = height / side;
    let patches_w = width / side;
    let rows = patches_h * patches_w;
    let mut packed = vec![0.0f32; total];
    for c in 0..3 {
        let m = mean[c];
        let s = std[c];
        for ih in 0..patches_h {
            for iw in 0..patches_w {
                let patch = ih * patches_w + iw;
                for ky in 0..side {
                    let y = ih * side + ky;
                    let src_row = (c * height + y) * width + iw * side;
                    let dst_row = ((c * side + ky) * rows + patch) * side;
                    for kx in 0..side {
                        packed[dst_row + kx] = (chw[src_row + kx] - m) / s;
                    }
                }
            }
        }
    }
    Ok(packed)
}

/// EXIF-oriented alpha bounding square, white composite and centered 1.2 padding.
pub fn prepare_rgba_white(
    input: &[u8],
    shape: [usize; 2],
    orientation: u8,
) -> Result<(Vec<u8>, [usize; 2])> {
    let [height, width] = shape;
    ensure!(
        height > 0
            && width > 0
            && height.checked_mul(width).and_then(|n| n.checked_mul(4)) == Some(input.len())
            && (1..=8).contains(&orientation),
        "RGBA extent/orientation"
    );
    let [h, w] = if orientation >= 5 {
        [width, height]
    } else {
        shape
    };
    let source = |x: usize, y: usize| {
        let (sx, sy) = match orientation {
            1 => (x, y),
            2 => (width - 1 - x, y),
            3 => (width - 1 - x, height - 1 - y),
            4 => (x, height - 1 - y),
            5 => (y, x),
            6 => (y, height - 1 - x),
            7 => (width - 1 - y, height - 1 - x),
            8 => (width - 1 - y, x),
            _ => unreachable!(),
        };
        &input[(sy * width + sx) * 4..][..4]
    };
    let mut bounds = [w, h, 0, 0];
    if orientation == 1 {
        for y in 0..h {
            let row = &input[y * width * 4..(y + 1) * width * 4];
            for (x, p) in row.as_chunks::<4>().0.iter().enumerate() {
                if p[3] != 0 {
                    bounds[0] = bounds[0].min(x);
                    bounds[1] = bounds[1].min(y);
                    bounds[2] = bounds[2].max(x + 1);
                    bounds[3] = bounds[3].max(y + 1);
                }
            }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                if source(x, y)[3] != 0 {
                    bounds[0] = bounds[0].min(x);
                    bounds[1] = bounds[1].min(y);
                    bounds[2] = bounds[2].max(x + 1);
                    bounds[3] = bounds[3].max(y + 1);
                }
            }
        }
    }
    let (left, top, crop_h, crop_w) = if bounds[2] == 0 {
        (0, 0, h, w)
    } else {
        let bh = bounds[3] - bounds[1];
        let bw = bounds[2] - bounds[0];
        let side = bh.max(bw);
        (
            bounds[0] as isize - ((side - bw) / 2) as isize,
            bounds[1] as isize - ((side - bh) / 2) as isize,
            side,
            side,
        )
    };
    let side = (crop_h.max(crop_w) as f64 * 1.2) as usize;
    let size = side
        .checked_mul(side)
        .and_then(|n| n.checked_mul(3))
        .context("prepared image extent overflow")?;
    let mut out = vec![255; size];
    let dx = (side - crop_w) / 2;
    let dy = (side - crop_h) / 2;
    let y_start = (-top).max(0) as usize;
    let y_end = ((h as isize - top).max(0) as usize).min(crop_h);
    let x_start = (-left).max(0) as usize;
    let x_end = ((w as isize - left).max(0) as usize).min(crop_w);
    if orientation == 1 {
        for y in y_start..y_end {
            let sy = (top + y as isize) as usize;
            let dst_row_off = (y + dy) * side;
            let src_row_off = sy * width;
            for x in x_start..x_end {
                let sx = (left + x as isize) as usize;
                let p = &input[(src_row_off + sx) * 4..][..4];
                let a = u32::from(p[3]);
                let bg = 255 * (255 - a) + 127;
                let dst = &mut out[(dst_row_off + x + dx) * 3..][..3];
                dst[0] = ((u32::from(p[0]) * a + bg) / 255) as u8;
                dst[1] = ((u32::from(p[1]) * a + bg) / 255) as u8;
                dst[2] = ((u32::from(p[2]) * a + bg) / 255) as u8;
            }
        }
    } else {
        for y in y_start..y_end {
            let sy = (top + y as isize) as usize;
            let dst_row_off = (y + dy) * side;
            for x in x_start..x_end {
                let sx = (left + x as isize) as usize;
                let p = source(sx, sy);
                let a = u32::from(p[3]);
                let bg = 255 * (255 - a) + 127;
                let dst = &mut out[(dst_row_off + x + dx) * 3..][..3];
                dst[0] = ((u32::from(p[0]) * a + bg) / 255) as u8;
                dst[1] = ((u32::from(p[1]) * a + bg) / 255) as u8;
                dst[2] = ((u32::from(p[2]) * a + bg) / 255) as u8;
            }
        }
    }
    Ok((out, [side, side]))
}

/// HWC F32 input to CHW F32 output; half-pixel coordinates and clamped edges.
pub fn resize_bilinear_chw_f32(
    input: &[f32],
    shape: [usize; 3],
    output: [usize; 2],
) -> Result<Vec<f32>> {
    let [height, width, channels] = shape;
    let [oh, ow] = output;
    ensure!(
        height > 0
            && width > 0
            && channels > 0
            && oh > 0
            && ow > 0
            && height
                .checked_mul(width)
                .and_then(|n| n.checked_mul(channels))
                == Some(input.len())
            && input.iter().all(|v| v.is_finite()),
        "bilinear F32 input extent/value"
    );
    let plane = oh.checked_mul(ow).context("bilinear F32 plane overflow")?;
    let count = plane
        .checked_mul(channels)
        .context("bilinear F32 output overflow")?;
    let scale_x = width as f32 / ow as f32;
    let scale_y = height as f32 / oh as f32;
    let x_table: Vec<(usize, usize, f32)> = (0..ow)
        .map(|x| {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).max(0.0);
            let ix = (sx as usize).min(width - 1);
            let fx = sx - ix as f32;
            let jx = (ix + 1).min(width - 1);
            (ix * channels, jx * channels, fx)
        })
        .collect();
    let y_table: Vec<(usize, usize, f32)> = (0..oh)
        .map(|y| {
            let sy = ((y as f32 + 0.5) * scale_y - 0.5).max(0.0);
            let iy = (sy as usize).min(height - 1);
            let fy = sy - iy as f32;
            let jy = (iy + 1).min(height - 1);
            (iy * width * channels, jy * width * channels, fy)
        })
        .collect();
    let mut out = vec![0.0f32; count];
    let fill_channel = |c: usize, out_plane: &mut [f32]| {
        for (y, dst_row) in out_plane.chunks_exact_mut(ow).enumerate() {
            let (iy_off, jy_off, fy) = y_table[y];
            let one_minus_fy = 1.0 - fy;
            let row_i = &input[iy_off..iy_off + width * channels];
            let row_j = &input[jy_off..jy_off + width * channels];
            for (dst, &(ix_off, jx_off, fx)) in dst_row.iter_mut().zip(&x_table) {
                let one_minus_fx = 1.0 - fx;
                let a = row_i[ix_off + c] * one_minus_fx + row_i[jx_off + c] * fx;
                let b = row_j[ix_off + c] * one_minus_fx + row_j[jx_off + c] * fx;
                *dst = a * one_minus_fy + b * fy;
            }
        }
    };
    let workers = if oh * ow >= 65_536 && channels >= 2 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(channels)
    } else {
        1
    };
    if workers <= 1 {
        for (c, out_plane) in out.chunks_exact_mut(plane).enumerate() {
            fill_channel(c, out_plane);
        }
    } else {
        let ch_per = channels.div_ceil(workers);
        std::thread::scope(|scope| {
            for (chunk_idx, chunk_planes) in out.chunks_mut(ch_per * plane).enumerate() {
                let start_c = chunk_idx * ch_per;
                scope.spawn(move || {
                    for (local_c, out_plane) in chunk_planes.chunks_exact_mut(plane).enumerate() {
                        fill_channel(start_c + local_c, out_plane);
                    }
                });
            }
        });
    }
    Ok(out)
}

/// HWC F32 bicubic resize with coefficient -0.75 and half-pixel coordinates (separable H+V, unit-stride over channels).
pub fn resize_bicubic_hwc_f32(
    input: &[f32],
    shape: [usize; 3],
    output: [usize; 2],
) -> Result<Vec<f32>> {
    let [height, width, channels] = shape;
    let [oh, ow] = output;
    ensure!(
        height > 0
            && width > 0
            && channels > 0
            && oh > 0
            && ow > 0
            && height
                .checked_mul(width)
                .and_then(|n| n.checked_mul(channels))
                == Some(input.len())
            && input.iter().all(|v| v.is_finite()),
        "bicubic F32 input extent/value"
    );
    let horiz_count = height
        .checked_mul(ow)
        .and_then(|n| n.checked_mul(channels))
        .context("bicubic F32 horizontal buffer overflow")?;
    let count = oh
        .checked_mul(ow)
        .and_then(|n| n.checked_mul(channels))
        .context("bicubic F32 output overflow")?;
    let coefficient = |v: f32| {
        let x = v.abs();
        if x <= 1.0 {
            (1.25 * x - 2.25) * x * x + 1.0
        } else if x < 2.0 {
            ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0
        } else {
            0.0
        }
    };
    let x_taps: Vec<([usize; 4], [f32; 4])> = (0..ow)
        .map(|x| {
            let sx = (x as f32 + 0.5) * (width as f32 / ow as f32) - 0.5;
            let ix = sx.floor() as isize;
            let idx = std::array::from_fn(|i| {
                (ix + i as isize - 1).clamp(0, width as isize - 1) as usize * channels
            });
            let w = std::array::from_fn(|i| coefficient(sx - (ix + i as isize - 1) as f32));
            (idx, w)
        })
        .collect();
    let y_taps: Vec<([usize; 4], [f32; 4])> = (0..oh)
        .map(|y| {
            let sy = (y as f32 + 0.5) * (height as f32 / oh as f32) - 0.5;
            let iy = sy.floor() as isize;
            let idx = std::array::from_fn(|i| {
                (iy + i as isize - 1).clamp(0, height as isize - 1) as usize * ow * channels
            });
            let w = std::array::from_fn(|i| coefficient(sy - (iy + i as isize - 1) as f32));
            (idx, w)
        })
        .collect();

    let in_row_len = width * channels;
    let out_row_len = ow * channels;
    let mut horiz = vec![0.0f32; horiz_count];
    let run_h = |src_rows: &[f32], dst_rows: &mut [f32]| {
        for (src_row, dst_row) in src_rows
            .chunks_exact(in_row_len)
            .zip(dst_rows.chunks_exact_mut(out_row_len))
        {
            for (dst_px, &(xs, wx)) in dst_row.chunks_exact_mut(channels).zip(&x_taps) {
                let s0 = &src_row[xs[0]..xs[0] + channels];
                let s1 = &src_row[xs[1]..xs[1] + channels];
                let s2 = &src_row[xs[2]..xs[2] + channels];
                let s3 = &src_row[xs[3]..xs[3] + channels];
                let (w0, w1, w2, w3) = (wx[0], wx[1], wx[2], wx[3]);
                for c in 0..channels {
                    let mut row = 0.0f32;
                    row += s0[c] * w0;
                    row += s1[c] * w1;
                    row += s2[c] * w2;
                    row += s3[c] * w3;
                    dst_px[c] = row;
                }
            }
        }
    };
    let h_workers = if horiz_count >= 262_144 && height >= 4 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(height)
    } else {
        1
    };
    if h_workers <= 1 {
        run_h(input, &mut horiz);
    } else {
        let rows_per = height.div_ceil(h_workers);
        std::thread::scope(|scope| {
            for (s, d) in input
                .chunks(rows_per * in_row_len)
                .zip(horiz.chunks_mut(rows_per * out_row_len))
            {
                scope.spawn(move || run_h(s, d));
            }
        });
    }

    let mut out = vec![0.0f32; count];
    let run_v = |start_y: usize, dst_rows: &mut [f32]| {
        for (local_y, dst_row) in dst_rows.chunks_exact_mut(out_row_len).enumerate() {
            let (ys, wy) = y_taps[start_y + local_y];
            let r0 = &horiz[ys[0]..ys[0] + out_row_len];
            let r1 = &horiz[ys[1]..ys[1] + out_row_len];
            let r2 = &horiz[ys[2]..ys[2] + out_row_len];
            let r3 = &horiz[ys[3]..ys[3] + out_row_len];
            let (w0, w1, w2, w3) = (wy[0], wy[1], wy[2], wy[3]);
            for i in 0..out_row_len {
                let mut val = 0.0f32;
                val += r0[i] * w0;
                val += r1[i] * w1;
                val += r2[i] * w2;
                val += r3[i] * w3;
                dst_row[i] = val;
            }
        }
    };
    let v_workers = if count >= 262_144 && oh >= 4 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(oh)
    } else {
        1
    };
    if v_workers <= 1 {
        run_v(0, &mut out);
    } else {
        let rows_per = oh.div_ceil(v_workers);
        std::thread::scope(|scope| {
            for (chunk_idx, dst_chunk) in out.chunks_mut(rows_per * out_row_len).enumerate() {
                let start_y = chunk_idx * rows_per;
                scope.spawn(move || run_v(start_y, dst_chunk));
            }
        });
    }
    Ok(out)
}

/// Alpha>204 bounding box, 1.1 square crop, transparent padding and black composite.
pub fn rgba_foreground_crop(
    input: &[u8],
    width: usize,
    height: usize,
) -> Result<(Vec<u8>, [usize; 2])> {
    ensure!(
        width > 0
            && height > 0
            && width.checked_mul(height).and_then(|n| n.checked_mul(4)) == Some(input.len()),
        "RGBA image extent"
    );
    ensure!(
        input.as_chunks::<4>().0.iter().any(|p| p[3] != 255),
        "RGBA input requires supplied alpha"
    );
    let max_side = width.max(height);
    let [h, w] = if max_side > 1024 {
        let scale = 1024.0 / max_side as f64;
        [
            ((height as f64 * scale) as usize).max(1),
            ((width as f64 * scale) as usize).max(1),
        ]
    } else {
        [height, width]
    };
    let pixels = crate::media::image::resize_lanczos(
        input,
        [height, width, 4],
        [h, w],
        crate::media::image::ResizeRounding::Fixed22,
    )?;
    let mut bounds = [w, h, 0, 0];
    let mut foreground = false;
    for (i, p) in pixels.as_chunks::<4>().0.iter().enumerate() {
        if p[3] > 204 {
            foreground = true;
            bounds[0] = bounds[0].min(i % w);
            bounds[1] = bounds[1].min(i / w);
            bounds[2] = bounds[2].max(i % w);
            bounds[3] = bounds[3].max(i / w);
        }
    }
    ensure!(foreground, "RGBA foreground is empty");
    let half =
        (((bounds[2] - bounds[0]).max(bounds[3] - bounds[1]) as f64 * 1.1) as usize / 2) as f64;
    let cx = (bounds[0] + bounds[2]) as f64 / 2.0;
    let cy = (bounds[1] + bounds[3]) as f64 / 2.0;
    let x0 = (cx - half).round_ties_even() as isize;
    let y0 = (cy - half).round_ties_even() as isize;
    let crop_w = ((cx + half).round_ties_even() as isize - x0) as usize;
    let crop_h = ((cy + half).round_ties_even() as isize - y0) as usize;
    ensure!(crop_w > 0 && crop_h > 0, "RGBA foreground crop is empty");
    let mut rgb = vec![
        0;
        crop_h
            .checked_mul(crop_w)
            .and_then(|n| n.checked_mul(3))
            .context("RGBA crop overflow")?
    ];
    for y in 0..crop_h {
        for x in 0..crop_w {
            let sx = x0 + x as isize;
            let sy = y0 + y as isize;
            if sx < 0 || sy < 0 || sx >= w as isize || sy >= h as isize {
                continue;
            }
            let p = &pixels[(sy as usize * w + sx as usize) * 4..][..4];
            for c in 0..3 {
                let value = (f32::from(p[c]) / 255.0) * (f32::from(p[3]) / 255.0);
                rgb[(y * crop_w + x) * 3 + c] = (value.clamp(0.0, 1.0) * 255.0) as u8;
            }
        }
    }
    Ok((rgb, [crop_h, crop_w]))
}
