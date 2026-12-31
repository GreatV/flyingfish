use super::*;

impl VideoDecoder {
    fn tiled_window(
        &self,
        rows: &[bf16],
        (len, height, width, c): Shape,
        (first, tiles, halo): (bool, usize, usize),
    ) -> Result<(Vec<f32>, usize, usize)> {
        let s = self.device.stream.clone();
        let p = self.config.patch;
        let out_c = self.config.out_channels;
        let row_cols = out_c * p * p;
        let (mut out, mut frames, mut hp, mut wp) = (Vec::new(), 0, 0, 0);
        self.for_each_tile(
            rows,
            (len, height, width, c),
            (first, tiles, halo),
            |conv_out, ts, crop| {
                let host: Vec<bf16> = s.clone_dtoh(&conv_out)?;
                let (f, th_p, tw_p) = (ts.0, ts.1, ts.2);
                let (h, w) = (th_p * p, tw_p * p);
                let mut pixels = vec![0f32; out_c * f * h * w];
                for ch in 0..out_c {
                    for t in 0..f {
                        for oy in 0..h {
                            for ox in 0..w {
                                let tok = (t * th_p + oy / p) * tw_p + ox / p;
                                let col = (ch * p + ox % p) * p + oy % p;
                                let bits = host[tok * row_cols + col].to_bits();
                                let v = if self.half {
                                    f32::from(half::f16::from_bits(bits))
                                } else {
                                    bf16::from_bits(bits).to_f32()
                                };
                                pixels[((ch * f + t) * h + oy) * w + ox] = v;
                            }
                        }
                    }
                }
                if tiles == 1 {
                    (out, frames, hp, wp) = (pixels, f, h, w);
                    return Ok(());
                }
                let (th, tw) = (crop.yb - crop.ya, crop.xb - crop.xa);
                let scale = h / th;
                ensure!(
                    h == th * scale && w == tw * scale,
                    "tile decode of {th} x {tw} returned {h} x {w}"
                );
                if out.is_empty() {
                    (frames, hp, wp) = (f, height * scale, width * scale);
                    out = vec![0f32; out_c * f * hp * wp];
                }
                ensure!(f == frames, "tiles decode {f} and {frames} frames");
                let n = (crop.x1 - crop.x0) * scale;
                for ch in 0..out_c {
                    for t in 0..f {
                        for y in crop.y0 * scale..crop.y1 * scale {
                            let src = ((ch * f + t) * h + y - crop.ya * scale) * w
                                + (crop.x0 - crop.xa) * scale;
                            let dst = ((ch * f + t) * hp + y) * wp + crop.x0 * scale;
                            out[dst..dst + n].copy_from_slice(&pixels[src..src + n]);
                        }
                    }
                }
                Ok(())
            },
        )?;
        Ok((out, frames, hp * wp))
    }

    fn decode(
        &self,
        latent: &[f32],
        (frames, height, width): (usize, usize, usize),
        mut emit: impl FnMut(usize, usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        let keep = 4 * frames - 3;
        let area = height * width * 16 * 16;
        self.decode_windows(latent, (frames, height, width), |rows, shape, win| {
            let (pixels, f, a) =
                self.tiled_window(rows, shape, (win.first, win.tiles, win.halo))?;
            ensure!(
                a == area && pixels.len() == 3 * f * a && f >= win.head + win.tail,
                "invalid video window shape"
            );
            let mut written = 0;
            for t in (win.head..f - win.tail).take(keep - win.frame) {
                for ch in 0..3 {
                    let src = (ch * f + t) * a;
                    emit(win.frame + written, ch, &pixels[src..src + a])?;
                }
                written += 1;
            }
            Ok(written)
        })
    }
}

#[test]
fn turbo_decoder_rejects_empty_channels() {
    let c = serde_json::json!({"decoder_block_out_channels": []});
    assert!(list(&c, "decoder_block_out_channels", Value::as_u64).is_err());
}

/// One 7-frame window of a 40 x 40 latent decoded whole and as 2 x 2 tiles with the counted
/// halo: every value within one BF16 unit, 2^-7 x max(|whole|, 2^-6), of the whole window
/// (tiles change the cuBLAS GEMM M); one latent pixel less of halo must exceed it at a seam.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TURBO"]
fn tiled_window_interiors_match_the_whole_window() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_TURBO").context("FF_MAGI2_TURBO missing")?,
    );
    let runtime = std::env::temp_dir().join(format!("ff-magi2-tiles-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let decoder = VideoDecoder::open(&dir, 0, &runtime)?;
        let (len, side, c) = (decoder.config.first_chunk, 40usize, MEAN.len());
        let mut state = 0x9E37_79B9u32;
        let mut rows: Vec<bf16> = (0..len * side * side * c)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bf16::from_f32(((state >> 24) as f32 - 128.0) / 64.0)
            })
            .collect();
        if decoder.half {
            crate::format::tensors::bf16_table_to_runtime_half("tile test latent", &mut rows)?;
        }
        let shape = (len, side, side, c);
        let halo = decoder.config.geometry().0;
        let (whole, ..) = decoder.tiled_window(&rows, shape, (true, 1, halo))?;
        let (tiled, ..) = decoder.tiled_window(&rows, shape, (true, 2, halo))?;
        let (short, ..) = decoder.tiled_window(&rows, shape, (true, 2, halo - 1))?;
        let beyond = |other: &[f32]| {
            whole
                .iter()
                .zip(other)
                .filter(|(w, o)| (*w - *o).abs() > 2f32.powi(-7) * w.abs().max(2f32.powi(-6)))
                .count()
        };
        let (differing, control) = (beyond(&tiled), beyond(&short));
        println!(
            "TURBOVAED_TILES halo={halo} values={} differing={differing} short_halo_differing={control} {}",
            whole.len(),
            if differing == 0 && control > 0 {
                "PASS"
            } else {
                "FAIL"
            }
        );
        ensure!(
            differing == 0,
            "{differing} tiled values exceed one BF16 unit of the whole window"
        );
        ensure!(
            control > 0,
            "a halo of {} matches: the gate does not discriminate",
            halo - 1
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&runtime)?;
    result
}

/// Official `config.json` + `model.safetensors` decode against the model-definition reference
/// (`out_bf16`, `out_f32` floor, `out_ctrl` negative control): stays within `2x` the BF16-vs-F32
/// floor while the control exceeds it.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TURBO, FF_MAGI2_TURBO_REF"]
fn decoder_matches_the_publisher_reference() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_TURBO").context("FF_MAGI2_TURBO missing")?,
    );
    let ref_path = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_TURBO_REF").context("FF_MAGI2_TURBO_REF missing")?,
    );
    let bytes = std::fs::read(&ref_path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let latent = crate::test_support::read_f32(&tensors, "latent")?;
    let shape = tensors.tensor("latent")?.shape().to_vec();
    ensure!(
        shape.len() == 4 && shape[0] == MEAN.len(),
        "shape {shape:?}"
    );
    let out_bf16 = crate::test_support::read_f32(&tensors, "out_bf16")?;
    let out_f32 = crate::test_support::read_f32(&tensors, "out_f32")?;
    let out_ctrl = crate::test_support::read_f32(&tensors, "out_ctrl")?;
    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let (d, n) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(d, n), (&x, &y)| {
            (
                d + (f64::from(x) - f64::from(y)).powi(2),
                n + f64::from(y).powi(2),
            )
        });
        (d / n).sqrt()
    };
    let floor = rel_l2(&out_bf16, &out_f32);
    let limit = (2.0 * floor).max(1e-3);
    let runtime = std::env::temp_dir().join(format!("ff-magi2-turbo-ref-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let decoded = (|| {
        let keep = 4 * shape[1] - 3;
        let mut out = vec![0f32; out_bf16.len()];
        VideoDecoder::open(&dir, 0, &runtime)?.decode(
            &latent,
            (shape[1], shape[2], shape[3]),
            |frame, ch, row| {
                let start = (ch * keep + frame) * row.len();
                out[start..start + row.len()].copy_from_slice(row);
                Ok(())
            },
        )?;
        Ok::<_, anyhow::Error>(out)
    })();
    std::fs::remove_dir_all(&runtime)?;
    let candidate = decoded?;
    ensure!(candidate.len() == out_bf16.len(), "output length mismatch");
    let rel = rel_l2(&candidate, &out_bf16);
    let ctrl = rel_l2(&out_ctrl, &out_bf16);
    let ok = candidate.iter().all(|v| v.is_finite()) && rel <= limit && ctrl > limit;
    println!(
        "MAGI2_TURBO_REF values={} rel_l2={rel:.4e} floor={floor:.4e} limit={limit:.4e} ctrl={ctrl:.4e} {}",
        candidate.len(),
        if ok { "PASS" } else { "FAIL" }
    );
    ensure!(
        ok,
        "TurboVAED decode rel_l2={rel:.4e} limit={limit:.4e} ctrl={ctrl:.4e}"
    );
    Ok(())
}

/// Verifies `conv3d_im2col_kt_bf16` matches CPU indexing bit-for-bit across all TurboVAED kernel
/// geometries, channel counts (`48..=512`), odd/even spatial sizes, non-zero `first` chunk
/// offsets, boundary zero padding, and a single-element perturbation negative control.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn conv3d_im2col_kt_bf16_matches_cpu_reference_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let kernel =
        cubin::module(&device.ctx, "vision_ops")?.load_function("conv3d_im2col_kt_bf16")?;
    let cases = [
        (
            48usize, 4usize, 5usize, 7usize, 3usize, 3usize, 11usize, 19usize,
        ),
        (64, 5, 9, 13, 3, 3, 37, 80),
        (128, 3, 7, 11, 1, 3, 17, 60),
        (256, 4, 6, 8, 3, 1, 29, 50),
        (512, 3, 4, 5, 3, 3, 7, 45),
    ];
    for (ch, depth, height, width, kt, k, first, rows) in cases {
        let total = depth * height * width;
        let mut src = vec![bf16::ZERO; total * ch];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = bf16::from_bits(((i.wrapping_mul(257).wrapping_add(13)) & 0xffff) as u16);
        }
        let taps = k * k;
        let frame_cols = kt * taps;
        let cols = ch * frame_cols;
        let (pad_t, pad_s) = ((kt / 2) as isize, (k / 2) as isize);
        let cpu_im2col = |buf: &[bf16]| -> Vec<u16> {
            let mut out = vec![0u16; rows * cols];
            for r in 0..rows {
                let p = first + r;
                let oz = (p / (height * width)) as isize;
                let rem = p % (height * width);
                let oy = (rem / width) as isize;
                let ox = (rem % width) as isize;
                for c in 0..ch {
                    for tap in 0..frame_cols {
                        let dt = (tap / taps) as isize;
                        let j = tap % taps;
                        let iz = oz + dt - pad_t;
                        let iy = oy + (j / k) as isize - pad_s;
                        let ix = ox + (j % k) as isize - pad_s;
                        let val = if iz >= 0
                            && iz < depth as isize
                            && iy >= 0
                            && iy < height as isize
                            && ix >= 0
                            && ix < width as isize
                        {
                            let pix = ((iz as usize) * height + iy as usize) * width + ix as usize;
                            buf[pix * ch + c].to_bits()
                        } else {
                            0u16
                        };
                        out[r * cols + c * frame_cols + tap] = val;
                    }
                }
            }
            out
        };
        let want = cpu_im2col(&src);
        let run = |buf: &[bf16]| -> Result<Vec<u16>> {
            let x_dev = s.clone_htod(buf)?;
            let a_dev = s.alloc_zeros::<bf16>(rows * cols)?;
            unsafe {
                s.launch_builder(&kernel)
                    .arg(&ptr(&x_dev, s))
                    .arg(&ptr(&a_dev, s))
                    .arg(&u32::try_from(ch)?)
                    .arg(&u32::try_from(depth)?)
                    .arg(&u32::try_from(height)?)
                    .arg(&u32::try_from(width)?)
                    .arg(&u32::try_from(kt)?)
                    .arg(&u32::try_from(k)?)
                    .arg(&(first as u64))
                    .arg(&u32::try_from(rows)?)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows.min(65_535))?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            Ok(s.clone_dtoh(&a_dev)?
                .into_iter()
                .map(bf16::to_bits)
                .collect())
        };
        let got = run(&src)?;
        ensure!(
            got == want,
            "im2col mismatch on ch={ch} depth={depth} h={height} w={width} kt={kt} k={k} first={first}"
        );
        // Negative control: flipping one in-window source element must change GPU output.
        let mut ctrl = src.clone();
        let idx = first * ch + ch / 2;
        ctrl[idx] = bf16::from_bits(ctrl[idx].to_bits() ^ 0x00ff);
        let got_ctrl = run(&ctrl)?;
        ensure!(got_ctrl != want, "im2col control did not change output");
        ensure!(got_ctrl == cpu_im2col(&ctrl), "im2col control mismatch");
    }
    Ok(())
}

/// Verifies `unpatchify_rgb8_width_major_bf16` matches CPU `((v*0.5+0.5).clamp(0,1)*255) as u8`
/// bit-for-bit across all 65,536 16-bit patterns (BF16 on sm80+, FP16 on sm75), spatial/temporal
/// crop bounds, pixel ordering, and NaN/+Inf/-Inf rejection.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn unpatchify_rgb8_width_major_bf16_matches_cpu_quantize_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let half = device.info.arch.fp16_stored_half();
    let kernel = cubin::module(&device.ctx, "vision_ops")?
        .load_function("unpatchify_rgb8_width_major_bf16")?;
    let widen = |bits: u16| -> f32 {
        if half {
            f32::from(half::f16::from_bits(bits))
        } else {
            bf16::from_bits(bits).to_f32()
        }
    };
    let cpu_q = |v: f32| -> u8 { ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8 };

    // 1. Exhaustive 65,536 16-bit pattern sweep (finite values match CPU quantize 0-bit-diff).
    let (frames, h, w, p) = (1usize, 16usize, 342usize, 2usize);
    let cols = 3 * p * p;
    let n_elem = frames * h * w * cols; // 65,664 >= 65,536
    let mut rows = vec![bf16::ZERO; n_elem];
    for bits in 0u32..65_536 {
        let b = bits as u16;
        rows[bits as usize] = if widen(b).is_finite() {
            bf16::from_bits(b)
        } else {
            bf16::ZERO
        };
    }
    let rows_dev = s.clone_htod(&rows)?;
    let rgb_dev = s.alloc_zeros::<u8>(n_elem)?;
    let flag_dev = s.alloc_zeros::<u32>(1)?;
    unsafe {
        s.launch_builder(&kernel)
            .arg(&ptr(&rows_dev, s))
            .arg(&ptr(&rgb_dev, s))
            .arg(&ptr(&flag_dev, s))
            .arg(&(frames as u32))
            .arg(&(h as u32))
            .arg(&(w as u32))
            .arg(&(p as u32))
            .arg(&0u32)
            .arg(&(frames as u32))
            .arg(&0u32)
            .arg(&((h * p) as u32))
            .arg(&0u32)
            .arg(&((w * p) as u32))
            .launch(flat(n_elem))?;
    }
    ensure!(
        s.clone_dtoh(&flag_dev)?[0] == 0,
        "finite sweep tripped nonfinite flag"
    );
    let got = s.clone_dtoh(&rgb_dev)?;
    let (out_h, out_w) = (h * p, w * p);
    for oy in 0..out_h {
        for ox in 0..out_w {
            let tok = (oy / p) * w + (ox / p);
            for c in 0..3 {
                let col = (c * p + (ox % p)) * p + (oy % p);
                let want = cpu_q(widen(rows[tok * cols + col].to_bits()));
                let actual = got[(oy * out_w + ox) * 3 + c];
                ensure!(
                    actual == want,
                    "bit sweep mismatch at ({oy},{ox},c={c}): got={actual} want={want}"
                );
            }
        }
    }

    // 2. Temporal + spatial crop & pixel ordering check (including [-2,-1,0,0.5,1,2] control).
    let (cf, ch_l, cw_l) = (4usize, 5usize, 7usize);
    let mut crop_rows = vec![bf16::ZERO; cf * ch_l * cw_l * cols];
    let probe = [-2.0f32, -1.0, 0.0, 0.5, 1.0, 2.0];
    for (i, slot) in crop_rows.iter_mut().enumerate() {
        let v = if i < probe.len() {
            probe[i]
        } else {
            ((i * 37 % 251) as f32 - 125.0) / 100.0
        };
        *slot = if half {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        };
    }
    let (t0, keep_t, y0, keep_h, x0, keep_w) = (1usize, 2usize, 3usize, 5usize, 2usize, 9usize);
    let c_dev = s.clone_htod(&crop_rows)?;
    let c_rgb = s.alloc_zeros::<u8>(keep_t * keep_h * keep_w * 3)?;
    let c_flag = s.alloc_zeros::<u32>(1)?;
    unsafe {
        s.launch_builder(&kernel)
            .arg(&ptr(&c_dev, s))
            .arg(&ptr(&c_rgb, s))
            .arg(&ptr(&c_flag, s))
            .arg(&(cf as u32))
            .arg(&(ch_l as u32))
            .arg(&(cw_l as u32))
            .arg(&(p as u32))
            .arg(&(t0 as u32))
            .arg(&(keep_t as u32))
            .arg(&(y0 as u32))
            .arg(&(keep_h as u32))
            .arg(&(x0 as u32))
            .arg(&(keep_w as u32))
            .launch(flat(keep_t * keep_h * keep_w * 3))?;
    }
    ensure!(s.clone_dtoh(&c_flag)?[0] == 0, "crop tripped nonfinite");
    let got_c = s.clone_dtoh(&c_rgb)?;
    for ft in 0..keep_t {
        for fy in 0..keep_h {
            for fx in 0..keep_w {
                let (ot, oy, ox) = (t0 + ft, y0 + fy, x0 + fx);
                let tok = (ot * ch_l + (oy / p)) * cw_l + (ox / p);
                for c in 0..3 {
                    let col = (c * p + (ox % p)) * p + (oy % p);
                    let want = cpu_q(widen(crop_rows[tok * cols + col].to_bits()));
                    let actual = got_c[((ft * keep_h + fy) * keep_w + fx) * 3 + c];
                    ensure!(actual == want, "crop mismatch at ({ft},{fy},{fx},c={c})");
                }
            }
        }
    }

    // 3. Negative controls: NaN, +Inf, -Inf must latch nonfinite flag.
    let bad_bits: [u16; 3] = if half {
        [0x7e00, 0x7c00, 0xfc00]
    } else {
        [0x7fc0, 0x7f80, 0xff80]
    };
    for bad in bad_bits {
        let mut bad_rows = crop_rows.clone();
        let bad_col = (x0 % p) * p + (y0 % p);
        bad_rows[((t0 * ch_l + (y0 / p)) * cw_l + (x0 / p)) * cols + bad_col] =
            bf16::from_bits(bad);
        let b_dev = s.clone_htod(&bad_rows)?;
        let b_flag = s.alloc_zeros::<u32>(1)?;
        unsafe {
            s.launch_builder(&kernel)
                .arg(&ptr(&b_dev, s))
                .arg(&ptr(&c_rgb, s))
                .arg(&ptr(&b_flag, s))
                .arg(&(cf as u32))
                .arg(&(ch_l as u32))
                .arg(&(cw_l as u32))
                .arg(&(p as u32))
                .arg(&(t0 as u32))
                .arg(&(keep_t as u32))
                .arg(&(y0 as u32))
                .arg(&(keep_h as u32))
                .arg(&(x0 as u32))
                .arg(&(keep_w as u32))
                .launch(flat(keep_t * keep_h * keep_w * 3))?;
        }
        ensure!(
            s.clone_dtoh(&b_flag)?[0] != 0,
            "non-finite bits 0x{bad:04x} went undetected"
        );
    }
    Ok(())
}
