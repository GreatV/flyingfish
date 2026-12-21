use super::{
    MUX_OUTPUT_LIMIT, MUX_TIMEOUT, ScratchFile, StdinWriter, tool_output_with_stdin, write_wav,
};
use anyhow::{Context, Result, ensure};
use std::{
    io::Write,
    path::Path,
    sync::{Condvar, Mutex},
};

pub(super) fn y4m_extents(
    width: usize,
    height: usize,
    frames: usize,
    video: &[u8],
) -> Result<(usize, usize)> {
    ensure!(
        width > 0 && height > 0 && width.is_multiple_of(2) && height.is_multiple_of(2),
        "Y4M dimensions must be positive and even"
    );
    let frame_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .context("Y4M frame extent overflow")?;
    let expected = frame_bytes
        .checked_mul(frames)
        .context("Y4M video extent overflow")?;
    ensure!(frames > 0 && video.len() == expected, "Y4M RGB extent");
    Ok((frame_bytes, width * height))
}

#[inline]
fn convert_y4m_pixel_pair(
    p0: &[u8; 6],
    p1: &[u8; 6],
    y0_pair: &mut [u8; 2],
    y1_pair: &mut [u8; 2],
    u_out: &mut u8,
    v_out: &mut u8,
) {
    let (r00, g00, b00) = (i32::from(p0[0]), i32::from(p0[1]), i32::from(p0[2]));
    let (r01, g01, b01) = (i32::from(p0[3]), i32::from(p0[4]), i32::from(p0[5]));
    let (r10, g10, b10) = (i32::from(p1[0]), i32::from(p1[1]), i32::from(p1[2]));
    let (r11, g11, b11) = (i32::from(p1[3]), i32::from(p1[4]), i32::from(p1[5]));
    y0_pair[0] = ((19595 * r00 + 38470 * g00 + 7471 * b00 + 32768) >> 16) as u8;
    y0_pair[1] = ((19595 * r01 + 38470 * g01 + 7471 * b01 + 32768) >> 16) as u8;
    y1_pair[0] = ((19595 * r10 + 38470 * g10 + 7471 * b10 + 32768) >> 16) as u8;
    y1_pair[1] = ((19595 * r11 + 38470 * g11 + 7471 * b11 + 32768) >> 16) as u8;
    let sr = r00 + r01 + r10 + r11;
    let sg = g00 + g01 + g10 + g11;
    let sb = b00 + b01 + b10 + b11;
    *u_out = (((-11058 * sr - 21710 * sg + 32768 * sb + 131072) >> 18) + 128).clamp(0, 255) as u8;
    *v_out = (((32768 * sr - 27439 * sg - 5329 * sb + 131072) >> 18) + 128).clamp(0, 255) as u8;
}

fn convert_y4m_row_pairs_scalar(
    rgb_rows: &[u8],
    width: usize,
    y_rows: &mut [u8],
    u_rows: &mut [u8],
    v_rows: &mut [u8],
) {
    let row_stride = width * 3;
    let chroma_width = width / 2;
    for (((rgb_pair, y_pair), u_row), v_row) in rgb_rows
        .chunks_exact(row_stride * 2)
        .zip(y_rows.chunks_exact_mut(width * 2))
        .zip(u_rows.chunks_exact_mut(chroma_width))
        .zip(v_rows.chunks_exact_mut(chroma_width))
    {
        let (rgb0, rgb1) = rgb_pair.split_at(row_stride);
        let (y0, y1) = y_pair.split_at_mut(width);
        for ((((p0, p1), y0_pair), y1_pair), (u_out, v_out)) in rgb0
            .as_chunks::<6>()
            .0
            .iter()
            .zip(rgb1.as_chunks::<6>().0)
            .zip(y0.as_chunks_mut::<2>().0)
            .zip(y1.as_chunks_mut::<2>().0)
            .zip(u_row.iter_mut().zip(v_row.iter_mut()))
        {
            convert_y4m_pixel_pair(p0, p1, y0_pair, y1_pair, u_out, v_out);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn convert_y4m_row_pairs_avx2(
    rgb_rows: &[u8],
    width: usize,
    y_rows: &mut [u8],
    u_rows: &mut [u8],
    v_rows: &mut [u8],
) {
    use std::arch::x86_64::*;
    let row_stride = width * 3;
    let chroma_width = width / 2;
    let pairs_vec = chroma_width / 8;
    let tail_start = pairs_vec * 8;
    unsafe {
        let cy_r = _mm256_set1_epi32(19595);
        let cy_g = _mm256_set1_epi32(38470);
        let cy_b = _mm256_set1_epi32(7471);
        let cy_rnd = _mm256_set1_epi32(32768);
        let cu_r = _mm256_set1_epi32(-11058);
        let cu_g = _mm256_set1_epi32(-21710);
        let cu_b = _mm256_set1_epi32(32768);
        let cv_r = _mm256_set1_epi32(32768);
        let cv_g = _mm256_set1_epi32(-27439);
        let cv_b = _mm256_set1_epi32(-5329);
        let c_rnd = _mm256_set1_epi32(131072);
        let c_128 = _mm256_set1_epi32(128);
        let c_0 = _mm256_setzero_si256();
        let c_255 = _mm256_set1_epi32(255);

        for (((rgb_pair, y_pair), u_row), v_row) in rgb_rows
            .chunks_exact(row_stride * 2)
            .zip(y_rows.chunks_exact_mut(width * 2))
            .zip(u_rows.chunks_exact_mut(chroma_width))
            .zip(v_rows.chunks_exact_mut(chroma_width))
        {
            let (rgb0, rgb1) = rgb_pair.split_at(row_stride);
            let (y0, y1) = y_pair.split_at_mut(width);
            for block in 0..pairs_vec {
                let p_off = block * 48;
                let y_off = block * 16;
                let uv_off = block * 8;
                let (mut r0e, mut g0e, mut b0e) = ([0i32; 8], [0i32; 8], [0i32; 8]);
                let (mut r0o, mut g0o, mut b0o) = ([0i32; 8], [0i32; 8], [0i32; 8]);
                let (mut r1e, mut g1e, mut b1e) = ([0i32; 8], [0i32; 8], [0i32; 8]);
                let (mut r1o, mut g1o, mut b1o) = ([0i32; 8], [0i32; 8], [0i32; 8]);
                for lane in 0..8 {
                    let i = p_off + lane * 6;
                    r0e[lane] = i32::from(rgb0[i]);
                    g0e[lane] = i32::from(rgb0[i + 1]);
                    b0e[lane] = i32::from(rgb0[i + 2]);
                    r0o[lane] = i32::from(rgb0[i + 3]);
                    g0o[lane] = i32::from(rgb0[i + 4]);
                    b0o[lane] = i32::from(rgb0[i + 5]);
                    r1e[lane] = i32::from(rgb1[i]);
                    g1e[lane] = i32::from(rgb1[i + 1]);
                    b1e[lane] = i32::from(rgb1[i + 2]);
                    r1o[lane] = i32::from(rgb1[i + 3]);
                    g1o[lane] = i32::from(rgb1[i + 4]);
                    b1o[lane] = i32::from(rgb1[i + 5]);
                }
                let vr0e = _mm256_loadu_si256(r0e.as_ptr().cast());
                let vg0e = _mm256_loadu_si256(g0e.as_ptr().cast());
                let vb0e = _mm256_loadu_si256(b0e.as_ptr().cast());
                let vr0o = _mm256_loadu_si256(r0o.as_ptr().cast());
                let vg0o = _mm256_loadu_si256(g0o.as_ptr().cast());
                let vb0o = _mm256_loadu_si256(b0o.as_ptr().cast());
                let vr1e = _mm256_loadu_si256(r1e.as_ptr().cast());
                let vg1e = _mm256_loadu_si256(g1e.as_ptr().cast());
                let vb1e = _mm256_loadu_si256(b1e.as_ptr().cast());
                let vr1o = _mm256_loadu_si256(r1o.as_ptr().cast());
                let vg1o = _mm256_loadu_si256(g1o.as_ptr().cast());
                let vb1o = _mm256_loadu_si256(b1o.as_ptr().cast());

                let vy0e = _mm256_srai_epi32::<16>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(cy_r, vr0e),
                        _mm256_mullo_epi32(cy_g, vg0e),
                    ),
                    _mm256_add_epi32(_mm256_mullo_epi32(cy_b, vb0e), cy_rnd),
                ));
                let vy0o = _mm256_srai_epi32::<16>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(cy_r, vr0o),
                        _mm256_mullo_epi32(cy_g, vg0o),
                    ),
                    _mm256_add_epi32(_mm256_mullo_epi32(cy_b, vb0o), cy_rnd),
                ));
                let vy1e = _mm256_srai_epi32::<16>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(cy_r, vr1e),
                        _mm256_mullo_epi32(cy_g, vg1e),
                    ),
                    _mm256_add_epi32(_mm256_mullo_epi32(cy_b, vb1e), cy_rnd),
                ));
                let vy1o = _mm256_srai_epi32::<16>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(cy_r, vr1o),
                        _mm256_mullo_epi32(cy_g, vg1o),
                    ),
                    _mm256_add_epi32(_mm256_mullo_epi32(cy_b, vb1o), cy_rnd),
                ));

                let y0_pack =
                    _mm256_packus_epi32(_mm256_or_si256(vy0e, _mm256_slli_epi32::<8>(vy0o)), c_0);
                let y0_lo = _mm_cvtsi128_si64(_mm256_castsi256_si128(y0_pack)) as u64;
                let y0_hi = _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(y0_pack)) as u64;
                y0[y_off..y_off + 8].copy_from_slice(&y0_lo.to_le_bytes());
                y0[y_off + 8..y_off + 16].copy_from_slice(&y0_hi.to_le_bytes());

                let y1_pack =
                    _mm256_packus_epi32(_mm256_or_si256(vy1e, _mm256_slli_epi32::<8>(vy1o)), c_0);
                let y1_lo = _mm_cvtsi128_si64(_mm256_castsi256_si128(y1_pack)) as u64;
                let y1_hi = _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(y1_pack)) as u64;
                y1[y_off..y_off + 8].copy_from_slice(&y1_lo.to_le_bytes());
                y1[y_off + 8..y_off + 16].copy_from_slice(&y1_hi.to_le_bytes());

                let sr =
                    _mm256_add_epi32(_mm256_add_epi32(vr0e, vr0o), _mm256_add_epi32(vr1e, vr1o));
                let sg =
                    _mm256_add_epi32(_mm256_add_epi32(vg0e, vg0o), _mm256_add_epi32(vg1e, vg1o));
                let sb =
                    _mm256_add_epi32(_mm256_add_epi32(vb0e, vb0o), _mm256_add_epi32(vb1e, vb1o));

                let vu = _mm256_min_epi32(
                    c_255,
                    _mm256_max_epi32(
                        c_0,
                        _mm256_add_epi32(
                            _mm256_srai_epi32::<18>(_mm256_add_epi32(
                                _mm256_add_epi32(
                                    _mm256_mullo_epi32(cu_r, sr),
                                    _mm256_mullo_epi32(cu_g, sg),
                                ),
                                _mm256_add_epi32(_mm256_mullo_epi32(cu_b, sb), c_rnd),
                            )),
                            c_128,
                        ),
                    ),
                );
                let vv = _mm256_min_epi32(
                    c_255,
                    _mm256_max_epi32(
                        c_0,
                        _mm256_add_epi32(
                            _mm256_srai_epi32::<18>(_mm256_add_epi32(
                                _mm256_add_epi32(
                                    _mm256_mullo_epi32(cv_r, sr),
                                    _mm256_mullo_epi32(cv_g, sg),
                                ),
                                _mm256_add_epi32(_mm256_mullo_epi32(cv_b, sb), c_rnd),
                            )),
                            c_128,
                        ),
                    ),
                );
                let u8_v = _mm256_packus_epi16(_mm256_packus_epi32(vu, c_0), c_0);
                let u_lo = _mm_cvtsi128_si32(_mm256_castsi256_si128(u8_v)) as u32;
                let u_hi = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(u8_v)) as u32;
                u_row[uv_off..uv_off + 4].copy_from_slice(&u_lo.to_le_bytes());
                u_row[uv_off + 4..uv_off + 8].copy_from_slice(&u_hi.to_le_bytes());

                let v8_v = _mm256_packus_epi16(_mm256_packus_epi32(vv, c_0), c_0);
                let v_lo = _mm_cvtsi128_si32(_mm256_castsi256_si128(v8_v)) as u32;
                let v_hi = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(v8_v)) as u32;
                v_row[uv_off..uv_off + 4].copy_from_slice(&v_lo.to_le_bytes());
                v_row[uv_off + 4..uv_off + 8].copy_from_slice(&v_hi.to_le_bytes());
            }
            if tail_start < chroma_width {
                for ((((p0, p1), y0_pair), y1_pair), (u_out, v_out)) in rgb0[tail_start * 6..]
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .zip(rgb1[tail_start * 6..].as_chunks::<6>().0)
                    .zip(y0[tail_start * 2..].as_chunks_mut::<2>().0)
                    .zip(y1[tail_start * 2..].as_chunks_mut::<2>().0)
                    .zip(u_row[tail_start..].iter_mut().zip(&mut v_row[tail_start..]))
                {
                    convert_y4m_pixel_pair(p0, p1, y0_pair, y1_pair, u_out, v_out);
                }
            }
        }
    }
}

/// Converts `2 * pair_rows` RGB rows into Y, U and V planes in one i32 pass.
fn convert_y4m_row_pairs(
    rgb_rows: &[u8],
    width: usize,
    y_rows: &mut [u8],
    u_rows: &mut [u8],
    v_rows: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if width >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified at runtime via is_x86_feature_detected.
        unsafe { convert_y4m_row_pairs_avx2(rgb_rows, width, y_rows, u_rows, v_rows) };
        return;
    }
    convert_y4m_row_pairs_scalar(rgb_rows, width, y_rows, u_rows, v_rows);
}

fn spawn_y4m_frame<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    rgb: &'env [u8],
    (width, height): (usize, usize),
    out: &'env mut [u8],
    workers: usize,
) {
    out[..6].copy_from_slice(b"FRAME\n");
    let pixels = width * height;
    let chroma_pixels = pixels / 4;
    let (y_plane, uv_planes) = out[6..].split_at_mut(pixels);
    let (u_plane, v_plane) = uv_planes.split_at_mut(chroma_pixels);
    let row_pairs = height / 2;
    let threads = workers.min(row_pairs);
    if threads <= 1 {
        convert_y4m_row_pairs(rgb, width, y_plane, u_plane, v_plane);
        return;
    }
    let base = row_pairs / threads;
    let extra = row_pairs % threads;
    let mut rgb_rest = rgb;
    let mut y_rest = y_plane;
    let mut u_rest = u_plane;
    let mut v_rest = v_plane;
    for index in 0..threads {
        let pairs = base + usize::from(index < extra);
        let (rgb_slice, next_rgb) = rgb_rest.split_at(pairs * width * 6);
        let (y_slice, next_y) = y_rest.split_at_mut(pairs * width * 2);
        let (u_slice, next_u) = u_rest.split_at_mut(pairs * (width / 2));
        let (v_slice, next_v) = v_rest.split_at_mut(pairs * (width / 2));
        rgb_rest = next_rgb;
        y_rest = next_y;
        u_rest = next_u;
        v_rest = next_v;
        scope.spawn(move || {
            convert_y4m_row_pairs(rgb_slice, width, y_slice, u_slice, v_slice);
        });
    }
}

fn convert_y4m_single_frame(rgb: &[u8], width: usize, pixels: usize, out: &mut [u8]) {
    out[..6].copy_from_slice(b"FRAME\n");
    let chroma_pixels = pixels / 4;
    let (y_plane, uv_planes) = out[6..].split_at_mut(pixels);
    let (u_plane, v_plane) = uv_planes.split_at_mut(chroma_pixels);
    convert_y4m_row_pairs(rgb, width, y_plane, u_plane, v_plane);
}

struct Y4mPoolState {
    next_frame: usize,
    abort: bool,
    free: Vec<Vec<u8>>,
    ready: Vec<(usize, Vec<u8>)>,
}

pub fn write_y4m(
    mut writer: impl Write,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frames: usize,
    video: &[u8],
) -> Result<()> {
    let (frame_bytes, pixels) = y4m_extents(width, height, frames, video)?;
    ensure!(fps.0 > 0 && fps.1 > 0, "invalid Y4M frame rate");
    writeln!(
        writer,
        "YUV4MPEG2 W{width} H{height} F{}:{} Ip A1:1 C420jpeg XCOLORRANGE=FULL",
        fps.0, fps.1
    )?;
    let frame_out_bytes = 6usize
        .checked_add(pixels)
        .and_then(|n| n.checked_add(pixels / 2))
        .context("Y4M output frame extent overflow")?;
    let workers = std::thread::available_parallelism()
        .context("detect available parallelism for Y4M write")?
        .get();
    if workers <= 1 {
        let mut out = vec![0u8; frame_out_bytes];
        for rgb in video.chunks_exact(frame_bytes) {
            convert_y4m_single_frame(rgb, width, pixels, &mut out);
            writer.write_all(&out)?;
        }
        return Ok(());
    }
    if frames == 1 {
        let mut out = vec![0u8; frame_out_bytes];
        std::thread::scope(|scope| {
            spawn_y4m_frame(scope, video, (width, height), &mut out, workers.min(8));
        });
        writer.write_all(&out)?;
        return Ok(());
    }
    // Persistent worker pool capped at 8 threads with a bounded 2x output ring.
    let convert_workers = (workers - 1).clamp(1, 8).min(frames);
    let slots = (convert_workers * 2).min(frames);
    let mut free = Vec::with_capacity(slots);
    for _ in 0..slots {
        free.push(vec![0u8; frame_out_bytes]);
    }
    let state = Mutex::new(Y4mPoolState {
        next_frame: 0,
        abort: false,
        free,
        ready: Vec::with_capacity(slots),
    });
    let cv_free = Condvar::new();
    let cv_ready = Condvar::new();
    std::thread::scope(|scope| -> Result<()> {
        for _ in 0..convert_workers {
            scope.spawn(|| {
                loop {
                    let (frame_idx, mut buf) = {
                        let mut guard = state.lock().expect("y4m pool mutex poisoned");
                        loop {
                            if guard.abort || guard.next_frame >= frames {
                                return;
                            }
                            if let Some(buf) = guard.free.pop() {
                                let idx = guard.next_frame;
                                guard.next_frame += 1;
                                break (idx, buf);
                            }
                            guard = cv_free.wait(guard).expect("y4m pool mutex poisoned");
                        }
                    };
                    let rgb = &video[frame_idx * frame_bytes..(frame_idx + 1) * frame_bytes];
                    convert_y4m_single_frame(rgb, width, pixels, &mut buf);
                    let mut guard = state.lock().expect("y4m pool mutex poisoned");
                    guard.ready.push((frame_idx, buf));
                    cv_ready.notify_one();
                }
            });
        }
        for want in 0..frames {
            let buf = {
                let mut guard = state.lock().expect("y4m pool mutex poisoned");
                loop {
                    if let Some(pos) = guard.ready.iter().position(|(idx, _)| *idx == want) {
                        break guard.ready.swap_remove(pos).1;
                    }
                    guard = cv_ready.wait(guard).expect("y4m pool mutex poisoned");
                }
            };
            if let Err(error) = writer.write_all(&buf) {
                let mut guard = state.lock().expect("y4m pool mutex poisoned");
                guard.abort = true;
                cv_free.notify_all();
                return Err(error.into());
            }
            let mut guard = state.lock().expect("y4m pool mutex poisoned");
            guard.free.push(buf);
            cv_free.notify_one();
        }
        Ok(())
    })
}

#[derive(Debug)]
pub struct Y4mVideo {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub frames: usize,
    pub video: Vec<u8>,
}

pub fn mux_mp4(
    output: &Path,
    video: Y4mVideo,
    audio: Option<(usize, usize, &[f32])>,
) -> Result<()> {
    mux_with_tool("ffmpeg", output, video, audio)
}

pub(super) fn mux_with_tool(
    tool: &str,
    output: &Path,
    video: Y4mVideo,
    audio: Option<(usize, usize, &[f32])>,
) -> Result<()> {
    let Y4mVideo {
        width,
        height,
        fps,
        frames,
        video,
    } = video;
    ensure!(
        output
            .extension()
            .is_some_and(|extension| extension == "mp4"),
        "MP4 output must end in .mp4"
    );
    ensure!(
        !output.exists(),
        "output already exists: {}",
        output.display()
    );
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    ensure!(parent.is_dir(), "MP4 parent directory is missing");
    let output_name = output.to_str().context("MP4 path is not UTF-8")?;
    y4m_extents(width, height, frames, &video)?;
    ensure!(fps.0 > 0 && fps.1 > 0, "invalid MP4 frame rate");
    let scratch = match audio {
        Some((rate, channels, samples)) => {
            let cap = samples.len().saturating_mul(2).saturating_add(44);
            let mut bytes = Vec::with_capacity(cap);
            write_wav(&mut bytes, rate, channels, samples)?;
            Some(ScratchFile::write_in(parent, &bytes, "wav")?)
        }
        None => None,
    };
    let mut args = vec![
        "-v".to_string(),
        "warning".to_string(),
        "-n".to_string(),
        "-f".to_string(),
        "yuv4mpegpipe".to_string(),
        "-color_range".to_string(),
        "jpeg".to_string(),
        "-colorspace".to_string(),
        "bt470bg".to_string(),
        "-i".to_string(),
        "pipe:0".to_string(),
    ];
    if let Some(scratch) = &scratch {
        args.push("-i".into());
        args.push(
            scratch
                .path()
                .to_str()
                .context("WAV scratch path is not UTF-8")?
                .to_string(),
        );
    }
    args.extend(["-map".into(), "0:v:0".into()]);
    if scratch.is_some() {
        args.extend(["-map".into(), "1:a:0".into(), "-c:a".into(), "aac".into()]);
    }
    args.extend([
        "-c:v".into(),
        "libx264".into(),
        "-preset".into(),
        "ultrafast".into(),
        "-crf".into(),
        "0".into(),
        "-vf".into(),
        "scale=in_range=full:out_range=full:in_color_matrix=bt601:out_color_matrix=bt601".into(),
        "-pix_fmt".into(),
        "yuvj420p".into(),
        "-color_range".into(),
        "jpeg".into(),
        "-colorspace".into(),
        "bt470bg".into(),
        "-color_primaries".into(),
        "bt470bg".into(),
        "-color_trc".into(),
        "bt709".into(),
        output_name.to_string(),
    ]);
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let input: StdinWriter =
        Box::new(move |writer| write_y4m(writer, width, height, fps, frames, &video));
    let result = tool_output_with_stdin(
        "MP4 mux",
        tool,
        &args,
        MUX_TIMEOUT,
        MUX_OUTPUT_LIMIT,
        Some(input),
        |_| Ok(()),
    )
    .and_then(|_| {
        ensure!(output.is_file(), "ffmpeg produced no MP4 output");
        Ok(())
    });
    drop(scratch);
    if result.is_err() {
        let _ = std::fs::remove_file(output);
    }
    result
}
