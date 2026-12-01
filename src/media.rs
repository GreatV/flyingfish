use anyhow::{Context, Result, bail, ensure};
use std::{
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

const MUX_TIMEOUT: Duration = Duration::from_secs(600);
const MUX_OUTPUT_LIMIT: usize = 64 * 1024;
static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) type StdinWriter = Box<dyn FnOnce(&mut dyn Write) -> Result<()> + Send>;

/// Last lines of a bounded stderr tail, each line capped; never the whole stream.
pub(crate) fn stderr_tail(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let mut lines: Vec<String> = text
        .lines()
        .rev()
        .take(8)
        .map(|line| line.chars().take(240).collect())
        .collect();
    lines.reverse();
    lines.join(" | ")
}

enum ToolExit {
    Status(std::process::ExitStatus),
    TimedOut,
    WaitFailed(String),
}

/// Runs one tool and keeps stdout under `limit` bytes.
pub(crate) fn tool_stdout(
    operation: &str,
    tool: &str,
    args: &[&str],
    timeout: Duration,
    limit: usize,
) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    tool_output(operation, tool, args, timeout, limit, |bytes| {
        output.extend_from_slice(bytes);
        Ok(())
    })?;
    Ok(output)
}

pub(crate) fn tool_output(
    operation: &str,
    tool: &str,
    args: &[&str],
    timeout: Duration,
    limit: usize,
    consume: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    tool_output_with_stdin(operation, tool, args, timeout, limit, None, consume)
}

fn tool_output_with_stdin(
    operation: &str,
    tool: &str,
    args: &[&str],
    timeout: Duration,
    limit: usize,
    stdin_writer: Option<StdinWriter>,
    mut consume: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut command = std::process::Command::new(tool);
    command
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if stdin_writer.is_some() {
        command.stdin(std::process::Stdio::piped());
    } else {
        command.stdin(std::process::Stdio::null());
    }
    let mut child = command.spawn().map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            anyhow::anyhow!("{operation} requires {tool} on PATH")
        } else {
            anyhow::Error::new(error).context(format!("run {tool}"))
        }
    })?;
    let mut stdout = child.stdout.take().context("tool stdout pipe missing")?;
    let stderr = child.stderr.take().context("tool stderr pipe missing")?;
    let child_stdin = stdin_writer
        .is_some()
        .then(|| child.stdin.take().context("tool stdin pipe missing"))
        .transpose()?;
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let (exit_tx, exit_rx) = std::sync::mpsc::channel::<ToolExit>();
    let waiter = std::thread::Builder::new()
        .name(format!("{tool}-wait"))
        .spawn(move || {
            let deadline = std::time::Instant::now() + timeout;
            let mut poll = Duration::from_millis(1);
            let exit = loop {
                match child.try_wait() {
                    Ok(Some(status)) => break ToolExit::Status(status),
                    Ok(None) => {}
                    Err(error) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break ToolExit::WaitFailed(error.to_string());
                    }
                }
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    let _ = child.kill();
                    let _ = child.wait();
                    break ToolExit::TimedOut;
                }
                match stop_rx.recv_timeout(poll.min(remaining)) {
                    Ok(()) => {
                        let _ = child.kill();
                        break child.wait().map_or_else(
                            |error| ToolExit::WaitFailed(error.to_string()),
                            ToolExit::Status,
                        );
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        poll = (poll * 2).min(Duration::from_millis(10));
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        std::thread::sleep(poll.min(remaining));
                        poll = (poll * 2).min(Duration::from_millis(10));
                    }
                }
            };
            let _ = exit_tx.send(exit);
        })
        .context("spawn tool waiter")?;
    let stdin = stdin_writer
        .zip(child_stdin)
        .map(|(writer, mut stdin)| {
            let stop = stop_tx.clone();
            std::thread::Builder::new()
                .name(format!("{tool}-stdin"))
                .spawn(move || {
                    let result = writer(&mut stdin);
                    drop(stdin);
                    if result.is_err() {
                        let _ = stop.send(());
                    }
                    result
                })
                .context("spawn tool stdin writer")
        })
        .transpose()?;
    let stderr_reader = std::thread::Builder::new()
        .name(format!("{tool}-stderr"))
        .spawn(move || {
            const TAIL_BYTES: usize = 64 * 1024;
            let mut buffer = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut stderr = stderr;
            loop {
                match stderr.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(read) => {
                        buffer.extend_from_slice(&chunk[..read]);
                        if buffer.len() > TAIL_BYTES {
                            let excess = buffer.len() - TAIL_BYTES;
                            buffer.drain(..excess);
                        }
                    }
                    Err(_) => break,
                }
            }
            buffer
        })
        .context("spawn tool stderr reader")?;
    let mut received = 0usize;
    let mut chunk = vec![0u8; limit.clamp(4096, 1 << 20)];
    let mut failure = None;
    loop {
        match stdout.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                if failure.is_none() && received.checked_add(read).is_none_or(|n| n > limit) {
                    failure = Some(anyhow::anyhow!(
                        "{tool} output exceeds the {limit}-byte limit"
                    ));
                    let _ = stop_tx.send(());
                }
                if failure.is_none() {
                    received += read;
                    if let Err(error) = consume(&chunk[..read]) {
                        failure = Some(error);
                        let _ = stop_tx.send(());
                    }
                }
            }
            Err(error) => {
                if failure.is_none() {
                    failure = Some(anyhow::anyhow!("read {tool} stdout: {error}"));
                }
                let _ = stop_tx.send(());
                break;
            }
        }
    }
    drop(stdout);
    let exit = exit_rx.recv().context("tool waiter stopped")?;
    let stderr = stderr_reader
        .join()
        .map_err(|_| anyhow::anyhow!("{tool} stderr reader panicked"))?;
    waiter
        .join()
        .map_err(|_| anyhow::anyhow!("{tool} waiter panicked"))?;
    if let Some(stdin) = stdin {
        match stdin.join() {
            Ok(Ok(())) => {}
            Ok(Err(error)) if failure.is_none() => failure = Some(error),
            Ok(Err(_)) => {}
            Err(_) if failure.is_none() => {
                failure = Some(anyhow::anyhow!("{tool} stdin writer panicked"));
            }
            Err(_) => {}
        }
    }
    if let Some(failure) = failure {
        return Err(failure);
    }
    match exit {
        ToolExit::TimedOut => bail!(
            "{tool} timed out after {} s and was killed",
            timeout.as_secs()
        ),
        ToolExit::WaitFailed(error) => bail!("wait for {tool}: {error}"),
        ToolExit::Status(status) => {
            if !status.success() {
                bail!("{tool} failed ({}): {}", status, stderr_tail(&stderr));
            }
        }
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) struct ScratchFile {
    path: PathBuf,
}

impl ScratchFile {
    pub(crate) fn write(bytes: &[u8], extension: &str) -> Result<Self> {
        Self::write_in(&std::env::temp_dir(), bytes, extension)
    }

    fn write_in(directory: &Path, bytes: &[u8], extension: &str) -> Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        ensure!(
            !extension.is_empty() && extension.bytes().all(|b| b.is_ascii_alphanumeric()),
            "invalid scratch extension"
        );
        for _ in 0..8 {
            let counter = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = directory.join(format!(
                "flyingfish-media-{}-{counter}.{extension}",
                std::process::id()
            ));
            let mut file = match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(file) => file,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(error)
                        .with_context(|| format!("create media scratch file {}", path.display()));
                }
            };
            if let Err(error) = file.write_all(bytes) {
                let _ = std::fs::remove_file(&path);
                return Err(error)
                    .with_context(|| format!("write media scratch file {}", path.display()));
            }
            return Ok(Self { path });
        }
        bail!(
            "could not create a media scratch file in {}",
            directory.display()
        )
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub fn write_png(writer: impl Write, width: usize, height: usize, rgb: &[u8]) -> Result<()> {
    write_png_color(writer, width, height, rgb, png::ColorType::Rgb)
}

/// RGBA PNG with the alpha channel retained (image-to-3D inputs carry the
/// removed background in alpha).
pub fn write_png_rgba(writer: impl Write, width: usize, height: usize, rgba: &[u8]) -> Result<()> {
    write_png_color(writer, width, height, rgba, png::ColorType::Rgba)
}

fn write_png_color(
    writer: impl Write,
    width: usize,
    height: usize,
    data: &[u8],
    color: png::ColorType,
) -> Result<()> {
    let width = u32::try_from(width).context("PNG width exceeds u32")?;
    let height = u32::try_from(height).context("PNG height exceeds u32")?;
    let channels = color.samples();
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(channels))
        .context("PNG extent overflow")?;
    ensure!(expected > 0 && data.len() == expected, "PNG pixel extent");
    let mut buffered = BufWriter::with_capacity(64 * 1024, writer);
    let mut encoder = png::Encoder::new(&mut buffered, width, height);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    // Selects fdeflate + single-pass Up filter (~10x faster on large RGB frames, lossless).
    encoder.set_compression(png::Compression::Fastest);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(data)?;
    writer.finish()?;
    buffered.flush()?;
    Ok(())
}

pub fn write_wav(
    writer: impl Write,
    sampling_rate: usize,
    channels: usize,
    samples: &[f32],
) -> Result<()> {
    let rate = u32::try_from(sampling_rate).context("WAV sampling rate exceeds u32")?;
    let channels = u16::try_from(channels).context("WAV channel count exceeds u16")?;
    ensure!(rate > 0 && channels > 0, "invalid WAV rate or channels");
    ensure!(
        !samples.is_empty() && samples.len().is_multiple_of(channels as usize),
        "WAV samples are not complete interleaved frames"
    );
    ensure!(
        samples.iter().all(|sample| sample.is_finite()),
        "WAV sample is not finite"
    );
    let data_bytes = samples
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .context("WAV data exceeds u32")?;
    let riff_bytes = 36u32
        .checked_add(data_bytes)
        .context("WAV RIFF size overflow")?;
    let block_align = channels
        .checked_mul(2)
        .context("WAV block align overflow")?;
    let byte_rate = rate
        .checked_mul(u32::from(block_align))
        .context("WAV byte rate overflow")?;
    let mut writer = std::io::BufWriter::new(writer);
    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_bytes.to_le_bytes())?;
    writer.write_all(b"WAVEfmt ")?;
    writer.write_all(&16u32.to_le_bytes())?;
    writer.write_all(&1u16.to_le_bytes())?;
    writer.write_all(&channels.to_le_bytes())?;
    writer.write_all(&rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&16u16.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&data_bytes.to_le_bytes())?;
    let mut pcm_chunk = [0u8; 8192];
    for chunk in samples.chunks(pcm_chunk.len() / 2) {
        let mut cursor = 0usize;
        for &sample in chunk {
            let quantized = (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            let bytes = quantized.to_le_bytes();
            pcm_chunk[cursor] = bytes[0];
            pcm_chunk[cursor + 1] = bytes[1];
            cursor += 2;
        }
        writer.write_all(&pcm_chunk[..cursor])?;
    }
    writer.flush()?;
    Ok(())
}

fn y4m_extents(width: usize, height: usize, frames: usize, video: &[u8]) -> Result<(usize, usize)> {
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
    // Persistent worker pool capped at 8 threads with a bounded 2x ring streams
    // frames in order without per-batch thread churn or core oversubscription.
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

fn mux_with_tool(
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

#[derive(Clone, Debug, serde::Serialize)]
pub struct TextSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Transcription {
    pub text: String,
    pub segments: Vec<TextSegment>,
    pub words: Vec<TextSegment>,
}

impl Transcription {
    pub fn whole_clip(text: String, seconds: f64) -> Result<Self> {
        ensure!(
            seconds.is_finite() && seconds >= 0.0,
            "invalid clip duration"
        );
        Ok(Self {
            text: text.clone(),
            segments: vec![TextSegment {
                start: 0.0,
                end: seconds,
                text,
            }],
            words: Vec::new(),
        })
    }
}

pub fn read_wav(mut reader: impl Read, expected_rate: u32) -> Result<Vec<f32>> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    ensure!(bytes.len() >= 12, "WAV header is truncated");
    ensure!(
        &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "invalid WAV header"
    );
    let mut offset = 12usize;
    let mut format = None;
    let mut data = None;
    while offset + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into()?) as usize;
        let body = offset + 8;
        let end = body
            .checked_add(size)
            .context("WAV chunk extent overflow")?;
        ensure!(end <= bytes.len(), "WAV chunk is truncated");
        match &bytes[offset..offset + 4] {
            b"fmt " => {
                ensure!(size >= 16, "short WAV format chunk");
                let encoding = u16::from_le_bytes(bytes[body..body + 2].try_into()?);
                let channels = u16::from_le_bytes(bytes[body + 2..body + 4].try_into()?);
                let rate = u32::from_le_bytes(bytes[body + 4..body + 8].try_into()?);
                let align = u16::from_le_bytes(bytes[body + 12..body + 14].try_into()?);
                let bits = u16::from_le_bytes(bytes[body + 14..body + 16].try_into()?);
                ensure!(channels == 1, "WAV must be mono");
                ensure!(
                    rate == expected_rate,
                    "WAV rate {rate} does not match model rate {expected_rate}; convert with: ffmpeg -i <input> -ar {expected_rate} -ac 1 <output>"
                );
                ensure!(
                    (encoding == 1 && matches!(bits, 16 | 24) || encoding == 3 && bits == 32),
                    "WAV must be PCM16, PCM24 or F32"
                );
                ensure!(align == channels * (bits / 8), "WAV block align mismatch");
                format = Some(bits);
            }
            b"data" => data = Some(body..end),
            _ => {}
        }
        offset = end.checked_add(size & 1).context("WAV padding overflow")?;
    }
    let bits = format.context("missing WAV format chunk")?;
    let data = data.context("missing WAV data chunk")?;
    let width = usize::from(bits / 8);
    ensure!(
        !data.is_empty() && data.len() % width == 0,
        "invalid WAV data extent"
    );
    bytes[data]
        .chunks_exact(width)
        .map(|sample| {
            Ok(match bits {
                16 => f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0,
                24 => {
                    let value = i32::from(sample[0])
                        | (i32::from(sample[1]) << 8)
                        | (i32::from(sample[2]) << 16);
                    ((value << 8) >> 8) as f32 / 8388608.0
                }
                32 => {
                    let value = f32::from_le_bytes(sample.try_into()?);
                    ensure!(value.is_finite(), "WAV F32 sample is not finite");
                    value
                }
                _ => bail!("unsupported WAV sample width"),
            })
        })
        .collect()
}

fn validate_segment(segment: &TextSegment) -> Result<()> {
    ensure!(
        segment.start.is_finite()
            && segment.end.is_finite()
            && segment.start >= 0.0
            && segment.end >= segment.start,
        "invalid text segment time range"
    );
    Ok(())
}

fn milliseconds(seconds: f64) -> Result<u64> {
    ensure!(seconds.is_finite() && seconds >= 0.0, "invalid timestamp");
    let millis = (seconds * 1000.0).round();
    ensure!(
        millis >= 0.0 && millis < u64::MAX as f64,
        "timestamp overflow"
    );
    Ok(millis as u64)
}

fn timestamp(seconds: f64, decimal: char) -> Result<String> {
    let millis = milliseconds(seconds)?;
    let hours = millis / 3_600_000;
    let minutes = millis / 60_000 % 60;
    let seconds = millis / 1000 % 60;
    let millis = millis % 1000;
    Ok(format!(
        "{hours:02}:{minutes:02}:{seconds:02}{decimal}{millis:03}"
    ))
}

pub fn write_srt(mut writer: impl Write, segments: &[TextSegment]) -> Result<()> {
    for (index, segment) in segments.iter().enumerate() {
        validate_segment(segment)?;
        writeln!(
            writer,
            "{}\n{} --> {}\n{}\n",
            index + 1,
            timestamp(segment.start, ',')?,
            timestamp(segment.end, ',')?,
            segment.text
        )?;
    }
    Ok(())
}

pub fn write_vtt(mut writer: impl Write, segments: &[TextSegment]) -> Result<()> {
    writer.write_all(b"WEBVTT\n\n")?;
    for segment in segments {
        validate_segment(segment)?;
        writeln!(
            writer,
            "{} --> {}\n{}\n",
            timestamp(segment.start, '.')?,
            timestamp(segment.end, '.')?,
            segment.text
        )?;
    }
    Ok(())
}

pub fn write_rttm(mut writer: impl Write, file_id: &str, segments: &[TextSegment]) -> Result<()> {
    ensure!(
        !file_id.is_empty() && !file_id.chars().any(char::is_whitespace),
        "RTTM file id must be one token"
    );
    for segment in segments {
        validate_segment(segment)?;
        ensure!(
            !segment.text.is_empty() && !segment.text.chars().any(char::is_whitespace),
            "RTTM speaker label must be one token"
        );
        writeln!(
            writer,
            "SPEAKER {file_id} 1 {:.3} {:.3} <NA> <NA> {} <NA> <NA>",
            segment.start,
            segment.end - segment.start,
            segment.text
        )?;
    }
    Ok(())
}

/// A triangle mesh for the mesh writers: row-major positions [rows, 3],
/// triangle indices [faces, 3], optional per-vertex RGB bytes [rows, 3] and
/// named extra per-vertex float channels [rows].
pub struct MeshWrite<'a> {
    pub positions: &'a [f32],
    pub triangles: &'a [i32],
    pub rgb: Option<&'a [u8]>,
    pub extras: &'a [(&'a str, &'a [f32])],
}

impl MeshWrite<'_> {
    fn rows(&self) -> Result<usize> {
        let rows = self.positions.len() / 3;
        ensure!(
            !self.positions.is_empty() && self.positions.len() == rows * 3,
            "mesh positions extent"
        );
        ensure!(
            self.triangles.len().is_multiple_of(3),
            "mesh triangle extent"
        );
        if let Some(rgb) = self.rgb {
            ensure!(rgb.len() == rows * 3, "mesh RGB extent");
        }
        for (name, values) in self.extras {
            ensure!(values.len() == rows, "mesh extra channel {name} extent");
        }
        Ok(rows)
    }
}

/// Binary little-endian PLY with float x y z, optional uchar red green blue
/// and named float extras, and uchar-count/int-index triangle lists. The
/// publisher's mesh export stores vertex colours as bytes scaled linearly
/// from the attribute values (o_voxel postprocess.py:281-284); no sRGB
/// conversion is applied here either.
pub fn write_ply(writer: impl Write, mesh: &MeshWrite<'_>) -> Result<()> {
    let rows = mesh.rows()?;
    let faces = mesh.triangles.len() / 3;
    let mut header = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {rows}\nproperty float x\nproperty float y\nproperty float z\n"
    );
    if mesh.rgb.is_some() {
        header.push_str("property uchar red\nproperty uchar green\nproperty uchar blue\n");
    }
    for (name, _) in mesh.extras {
        header.push_str(&format!("property float {name}\n"));
    }
    header.push_str(&format!(
        "element face {faces}\nproperty list uchar int vertex_index\nend_header\n"
    ));
    let mut writer = BufWriter::with_capacity(64 * 1024, writer);
    writer.write_all(header.as_bytes())?;
    let mut vertex = Vec::with_capacity(12 + 3 + 4 * mesh.extras.len());
    for row in 0..rows {
        vertex.clear();
        for value in &mesh.positions[row * 3..row * 3 + 3] {
            vertex.extend_from_slice(&value.to_le_bytes());
        }
        if let Some(rgb) = mesh.rgb {
            vertex.extend_from_slice(&rgb[row * 3..row * 3 + 3]);
        }
        for (_, values) in mesh.extras {
            vertex.extend_from_slice(&values[row].to_le_bytes());
        }
        writer.write_all(&vertex)?;
    }
    let mut face_buf = [0u8; 13];
    face_buf[0] = 3;
    for face in mesh.triangles.as_chunks::<3>().0 {
        face_buf[1..5].copy_from_slice(&face[0].to_le_bytes());
        face_buf[5..9].copy_from_slice(&face[1].to_le_bytes());
        face_buf[9..13].copy_from_slice(&face[2].to_le_bytes());
        writer.write_all(&face_buf)?;
    }
    writer.flush()?;
    Ok(())
}

/// OBJ with v x y z r g b (the common vertex-colour extension, RGB as [0, 1]
/// floats from the byte channels) and 1-based f v1 v2 v3 triangles. Extra
/// float channels have no OBJ slot and are not written.
pub fn write_obj(writer: impl Write, mesh: &MeshWrite<'_>) -> Result<()> {
    let rows = mesh.rows()?;
    let mut writer = BufWriter::with_capacity(64 * 1024, writer);
    for row in 0..rows {
        let [x, y, z] = [
            mesh.positions[row * 3],
            mesh.positions[row * 3 + 1],
            mesh.positions[row * 3 + 2],
        ];
        if let Some(rgb) = mesh.rgb {
            let [r, g, b] = [
                f32::from(rgb[row * 3]) / 255.0,
                f32::from(rgb[row * 3 + 1]) / 255.0,
                f32::from(rgb[row * 3 + 2]) / 255.0,
            ];
            writeln!(writer, "v {x} {y} {z} {r} {g} {b}")?;
        } else {
            writeln!(writer, "v {x} {y} {z}")?;
        }
    }
    for face in mesh.triangles.as_chunks::<3>().0 {
        let mut one_based = [0i32; 3];
        for (slot, &index) in one_based.iter_mut().zip(face) {
            ensure!(index >= 0, "negative OBJ face index {index}");
            *slot = index.checked_add(1).context("OBJ face index overflow")?;
        }
        writeln!(
            writer,
            "f {} {} {}",
            one_based[0], one_based[1], one_based[2]
        )?;
    }
    writer.flush()?;
    Ok(())
}

/// A triangle mesh read from a mesh file: row-major positions [rows, 3] and
/// triangle indices [faces, 3].
pub struct MeshRead {
    pub positions: Vec<f32>,
    pub triangles: Vec<i32>,
}

/// Reads the binary little-endian PLY layout `write_ply` emits (float x y z,
/// optional uchar red green blue, named float extras, uchar-count/int-index
/// triangle lists; extra vertex properties are skipped by size) and OBJ `v`
/// vertex and `f` triangle lines (other lines are ignored). Vertex colours
/// and extras are discarded.
pub fn read_mesh(bytes: &[u8], extension: &str) -> Result<MeshRead> {
    match extension {
        "ply" => read_ply(bytes),
        "obj" => read_obj(bytes),
        other => bail!("unsupported mesh extension {other:?}"),
    }
}

fn read_ply(bytes: &[u8]) -> Result<MeshRead> {
    let header_end = bytes
        .windows("end_header\n".len())
        .position(|window| window == b"end_header\n")
        .map(|position| position + "end_header\n".len())
        .context("PLY end_header missing")?;
    let header = std::str::from_utf8(&bytes[..header_end])?;
    ensure!(
        header.contains("format binary_little_endian 1.0"),
        "only binary little-endian PLY is supported"
    );
    let mut vertex_properties = 0usize;
    let mut leading_floats = 0usize;
    let mut vertex_bytes = 0usize;
    let mut faces = 0usize;
    let mut rows = 0usize;
    let mut in_vertices = false;
    for line in header.lines() {
        let words: Vec<_> = line.split_whitespace().collect();
        match (words.first().copied(), in_vertices) {
            (Some("element"), _) => {
                in_vertices = words.get(1).copied() == Some("vertex");
                if words.get(1).copied() == Some("face") {
                    faces = words
                        .get(2)
                        .and_then(|count| count.parse::<usize>().ok())
                        .context("PLY face count")?;
                }
                if in_vertices {
                    rows = words
                        .get(2)
                        .and_then(|count| count.parse::<usize>().ok())
                        .context("PLY vertex count")?;
                }
            }
            (Some("property"), true) => {
                let prop_bytes = match words.get(1).copied() {
                    Some("float") | Some("float32") => {
                        if vertex_properties < 3 {
                            leading_floats += 1;
                        }
                        4usize
                    }
                    Some("uchar") | Some("uint8") => 1,
                    Some("int") | Some("int32") => 4,
                    other => bail!("unsupported PLY property type {other:?}"),
                };
                vertex_properties += 1;
                vertex_bytes = vertex_bytes
                    .checked_add(prop_bytes)
                    .context("PLY vertex stride overflow")?;
            }
            _ => {}
        }
    }
    ensure!(
        vertex_properties >= 3 && leading_floats == 3 && vertex_bytes >= 12,
        "PLY vertex properties must begin with float x y z"
    );
    let mut body = &bytes[header_end..];
    let needed_vertex_bytes = rows
        .checked_mul(vertex_bytes)
        .context("PLY vertex byte count overflow")?;
    let needed_face_bytes = faces
        .checked_mul(13)
        .context("PLY face byte count overflow")?;
    let needed_total = needed_vertex_bytes
        .checked_add(needed_face_bytes)
        .context("PLY body size overflow")?;
    ensure!(
        body.len() >= needed_total,
        "truncated PLY body: need {needed_total} bytes, have {}",
        body.len()
    );
    let pos_len = rows.checked_mul(3).context("PLY position count overflow")?;
    let mut positions = Vec::with_capacity(pos_len);
    for _ in 0..rows {
        let row = body.get(..vertex_bytes).context("truncated PLY vertex")?;
        body = &body[vertex_bytes..];
        positions.extend(
            row[..12]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|value| f32::from_le_bytes(*value)),
        );
    }
    let tri_len = faces
        .checked_mul(3)
        .context("PLY triangle count overflow")?;
    let mut triangles = Vec::with_capacity(tri_len);
    for _ in 0..faces {
        let count = *body.first().context("truncated PLY face count")? as usize;
        ensure!(count == 3, "PLY face with {count} vertices");
        body = &body[1..];
        let face = body.get(..12).context("truncated PLY face")?;
        body = &body[12..];
        triangles.extend(
            face.as_chunks::<4>()
                .0
                .iter()
                .map(|value| i32::from_le_bytes(*value)),
        );
    }
    Ok(MeshRead {
        positions,
        triangles,
    })
}

fn read_obj(bytes: &[u8]) -> Result<MeshRead> {
    let text = std::str::from_utf8(bytes)?;
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => {
                let values: Vec<f32> = words
                    .take(3)
                    .map(|word| word.parse::<f32>())
                    .collect::<Result<_, _>>()
                    .context("OBJ vertex")?;
                ensure!(
                    values.len() == 3 && values.iter().all(|v| v.is_finite()),
                    "OBJ vertex requires 3 finite coordinates"
                );
                positions.extend(values);
            }
            Some("f") => {
                // Positive indices are 1-based; negative indices count back
                // from the vertex count at this face (OBJ relative
                // references). Polygons other than triangles are rejected,
                // not truncated.
                let rows = positions.len() / 3;
                let rows_i64 = i64::try_from(rows).context("OBJ vertex count overflow")?;
                let indices: Vec<i32> = words
                    .map(|word| {
                        word.split('/')
                            .next()
                            .and_then(|index| index.parse::<i32>().ok())
                            .context("OBJ face index")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                ensure!(
                    indices.len() == 3,
                    "OBJ face carries {} vertex references; only triangles are supported",
                    indices.len()
                );
                let resolved: Vec<i32> = indices
                    .iter()
                    .map(|&index| {
                        let zero_based = if index > 0 {
                            i64::from(index) - 1
                        } else {
                            rows_i64
                                .checked_add(i64::from(index))
                                .context("OBJ relative face index overflow")?
                        };
                        ensure!(
                            zero_based >= 0 && zero_based < rows_i64,
                            "OBJ face index {index} outside the {rows} defined vertices"
                        );
                        i32::try_from(zero_based).context("OBJ resolved face index exceeds i32")
                    })
                    .collect::<Result<_>>()?;
                triangles.extend(resolved);
            }
            _ => {}
        }
    }
    Ok(MeshRead {
        positions,
        triangles,
    })
}

#[cfg(test)]
mod tests {

    #[test]
    fn mesh_reader_round_trips_both_writers() -> Result<()> {
        // Same discriminating pattern as mesh_writers_round_trip: the RGB and
        // extra channels are skipped by size, so a stride error moves every
        // position after row 0, and the OBJ 1-based conversion moves the
        // cross-boundary faces.
        let rows = 10usize;
        let positions: Vec<f32> = (0..rows)
            .flat_map(|row| [row as f32 * 0.5, -(row as f32), (row as f32) + 0.25])
            .collect();
        let triangles: Vec<i32> = (0..rows - 2)
            .flat_map(|i| [i as i32, i as i32 + 1, 9])
            .collect();
        let rgb: Vec<u8> = (0..rows).flat_map(|row| [1 + row as u8, 2, 3]).collect();
        let extras_source: Vec<f32> = (0..rows).map(|row| row as f32 * 7.0).collect();
        let extras = [("quality", extras_source.as_slice())];
        let mesh = MeshWrite {
            positions: &positions,
            triangles: &triangles,
            rgb: Some(&rgb),
            extras: &extras,
        };
        for extension in ["ply", "obj"] {
            let mut bytes = Vec::new();
            if extension == "ply" {
                write_ply(&mut bytes, &mesh)?;
            } else {
                write_obj(&mut bytes, &mesh)?;
            }
            let read = read_mesh(&bytes, extension)?;
            assert_eq!(read.positions, positions, "{extension} positions");
            assert_eq!(read.triangles, triangles, "{extension} triangles");
        }
        let truncated = read_mesh(&positions_f32_bytes(), "ply");
        assert!(truncated.is_err(), "truncated PLY accepted");
        // Relative indices: f -3 -2 -1 after the rows so far addresses the
        // last three vertices; an index past the defined range errors.
        let relative = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf -3 -2 -1\nf 1 2 -4\n";
        let read = read_mesh(relative.as_bytes(), "obj")?;
        assert_eq!(read.positions.len(), 12, "relative OBJ positions");
        assert_eq!(read.triangles, vec![1, 2, 3, 0, 1, 0]);
        let out_of_range = read_mesh("v 0 0 0\nf 1 2 -3\n".as_bytes(), "obj");
        assert!(
            out_of_range.is_err(),
            "relative index past the vertices accepted"
        );
        let polygon = read_mesh(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3 4\n".as_bytes(),
            "obj",
        );
        assert!(polygon.is_err(), "non-triangular OBJ face accepted");
        let short = read_mesh("v 0 0 0\nv 1 0 0\nf 1 2\n".as_bytes(), "obj");
        assert!(short.is_err(), "two-reference OBJ face accepted");
        Ok(())
    }

    #[test]
    fn mesh_and_timestamp_guards_reject_malformed_inputs_and_y4m_avx2_is_bit_exact() -> Result<()> {
        // Oversized PLY vertex count must error before allocation.
        let huge_ply = b"ply\nformat binary_little_endian 1.0\nelement vertex 6148914691236517206\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nend_header\n";
        assert!(read_mesh(huge_ply, "ply").is_err());

        // PLY whose first 3 properties are not float/float32 must be rejected.
        let mut bad_order = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty uchar red\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nend_header\n".to_vec();
        bad_order.extend_from_slice(&[0u8; 13]);
        assert!(read_mesh(&bad_order, "ply").is_err());

        // OBJ vertex with < 3 coordinates or non-finite coordinate must fail.
        assert!(read_mesh(b"v 1.0 2.0\nv 3.0 4.0 5.0\n", "obj").is_err());
        assert!(read_mesh(b"v 1.0 NaN 3.0\n", "obj").is_err());
        assert!(read_mesh(b"v 0 0 0\nf -2147483648 1 1\n", "obj").is_err());

        // write_obj rejects negative and i32::MAX face indices.
        assert!(
            write_obj(
                Vec::new(),
                &MeshWrite {
                    positions: &[0.0, 0.0, 0.0],
                    triangles: &[-1, 0, 0],
                    rgb: None,
                    extras: &[],
                },
            )
            .is_err()
        );
        assert!(
            write_obj(
                Vec::new(),
                &MeshWrite {
                    positions: &[0.0, 0.0, 0.0],
                    triangles: &[i32::MAX, 0, 0],
                    rgb: None,
                    extras: &[],
                },
            )
            .is_err()
        );

        // milliseconds rejects 2^64 (u64::MAX as f64) instead of saturating.
        assert!(milliseconds((u64::MAX as f64) / 1000.0).is_err());

        // Multi-frame Y4M with AVX2-wide (64) and tail-carrying (18) widths matches serial byte-for-byte.
        for &(width, height, frames) in &[(64usize, 16usize, 17usize), (18, 6, 5), (20, 4, 1)] {
            let mut rgb = vec![0u8; width * height * 3 * frames];
            for (idx, byte) in rgb.iter_mut().enumerate() {
                *byte = ((idx.wrapping_mul(131) ^ (idx >> 5).wrapping_mul(17)) & 0xff) as u8;
            }
            // Inject extreme RGB corners on frame 0 to test clamp boundaries.
            let corners: [[u8; 3]; 5] = [
                [0, 0, 0],
                [255, 255, 255],
                [255, 0, 0],
                [0, 255, 0],
                [0, 0, 255],
            ];
            for (c_idx, rgb_c) in corners.iter().enumerate() {
                let off = c_idx * 3;
                rgb[off..off + 3].copy_from_slice(rgb_c);
            }
            let mut serial = Vec::new();
            let mut fast = Vec::new();
            write_y4m_serial(&mut serial, width, height, (24, 1), frames, &rgb)?;
            write_y4m(&mut fast, width, height, (24, 1), frames, &rgb)?;
            assert_eq!(fast, serial, "Y4M mismatch for {width}x{height}x{frames}");
        }

        // Fast PNG path preserves 64x64 RGB pixels losslessly.
        let mut img = vec![0u8; 64 * 64 * 3];
        for (idx, byte) in img.iter_mut().enumerate() {
            *byte = ((idx * 73 + 19) & 0xff) as u8;
        }
        let mut png_bytes = Vec::new();
        write_png(&mut png_bytes, 64, 64, &img)?;
        let mut dec = png::Decoder::new(Cursor::new(png_bytes));
        let mut reader = dec.read_info()?;
        let mut decoded = vec![0u8; reader.output_buffer_size().context("png buf")?];
        let info = reader.next_frame(&mut decoded)?;
        assert_eq!(&decoded[..info.buffer_size()], img.as_slice());
        Ok(())
    }

    fn positions_f32_bytes() -> Vec<u8> {
        b"ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\nend_header\n"
            .to_vec()
    }

    #[test]
    fn mesh_writers_round_trip() -> Result<()> {
        // The index pattern crosses a base boundary (row 0 and row 9 touch
        // both ends) so an OBJ off-by-one in the 1-based conversion moves a
        // vertex; the RGB channels are 1/2/3-distinct per row so a channel
        // swap changes every read; the extra channel carries row-index
        // values that expose a row stride error.
        let rows = 10usize;
        let positions: Vec<f32> = (0..rows)
            .flat_map(|row| [row as f32 * 0.5, -(row as f32), (row as f32) + 0.25])
            .collect();
        let triangles: Vec<i32> = (0..rows - 2)
            .flat_map(|i| [i as i32, i as i32 + 1, 9])
            .collect();
        let rgb: Vec<u8> = (0..rows).flat_map(|row| [1 + row as u8, 2, 3]).collect();
        let extras_source: Vec<f32> = (0..rows).map(|row| row as f32 * 7.0).collect();
        let extras = [("quality", extras_source.as_slice())];
        let mesh = MeshWrite {
            positions: &positions,
            triangles: &triangles,
            rgb: Some(&rgb),
            extras: &extras,
        };
        let mut ply = Vec::new();
        write_ply(&mut ply, &mesh)?;
        let text = String::from_utf8_lossy(&ply);
        assert!(text.starts_with(
            "ply
format binary_little_endian 1.0
element vertex 10
"
        ));
        assert!(text.contains(
            "property uchar red
property uchar green
property uchar blue
property float quality
"
        ));
        assert!(text.contains(
            "element face 8
property list uchar int vertex_index
end_header
"
        ));
        let header_end = ply.windows(10).position(|w| w == b"end_header").unwrap() + 11;
        let body = &ply[header_end..];
        // vertex 0: floats + rgb + extra, row stride 12 + 3 + 4 bytes
        assert_eq!(body.len(), rows * 19 + 8 * 13);
        // 0.0, 0.0, 0.25 as little-endian f32 bytes, then rgb, then extra
        assert_eq!(&body[0..12], &[0u8, 0, 0, 0, 0, 0, 0, 128, 0, 0, 128, 62]);
        assert_eq!(&body[12..15], &[1, 2, 3]);
        assert_eq!(&body[15..19], &[0u8, 0, 0, 0]);
        // vertex 9 exposes a stride or index error
        let v9 = &body[9 * 19..10 * 19];
        assert_eq!(&v9[0..4], &4.5f32.to_le_bytes());
        assert_eq!(&v9[12..15], &[10, 2, 3]);
        assert_eq!(&v9[15..19], &63.0f32.to_le_bytes());
        // face 0: count byte + three int indices, 1:1 with the input
        let faces = &body[rows * 19..];
        assert_eq!(faces[0], 3);
        assert_eq!(&faces[1..13], &[0u8, 0, 0, 0, 1, 0, 0, 0, 9, 0, 0, 0],);
        let mut obj = Vec::new();
        write_obj(&mut obj, &mesh)?;
        let obj_text = String::from_utf8(obj)?;
        let lines: Vec<&str> = obj_text.lines().collect();
        assert_eq!(lines.len(), rows + rows - 2);
        // vertex 10's colour line carries distinct r so a channel swap shows
        assert!(lines[9].starts_with("v 4.5 -9 9.25 0.039215688 0.007843138 0.011764706"));
        // the first face is 1-based: f 1 2 10, not f 0 1 9
        assert_eq!(lines[rows], "f 1 2 10");
        Ok(())
    }
    use super::*;
    use std::io::Cursor;

    fn test_dir(name: &str) -> Result<PathBuf> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "flyingfish-media-test-{}-{}-{}",
            std::process::id(),
            name,
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path)?;
        Ok(path)
    }

    #[test]
    fn png_round_trip_preserves_rgb8() -> Result<()> {
        let pixels = [255, 0, 0, 0, 128, 255];
        let mut bytes = Vec::new();
        write_png(&mut bytes, 2, 1, &pixels)?;
        let mut decoder = png::Decoder::new(Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info()?;
        let mut decoded = vec![0; reader.output_buffer_size().context("PNG buffer size")?];
        let info = reader.next_frame(&mut decoded)?;
        assert_eq!(info.color_type, png::ColorType::Rgb);
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        assert_eq!(&decoded[..info.buffer_size()], pixels);
        assert!(write_png(Vec::new(), 2, 1, &pixels[..5]).is_err());
        let mut valid = Vec::new();
        write_png(&mut valid, 2, 1, &pixels)?;
        struct FinalWriteFailure {
            bytes: Vec<u8>,
            limit: usize,
        }
        impl Write for FinalWriteFailure {
            fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
                if self.bytes.len() + buffer.len() > self.limit {
                    return Err(std::io::Error::other("injected final PNG write failure"));
                }
                self.bytes.extend_from_slice(buffer);
                Ok(buffer.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let error = write_png(
            &mut FinalWriteFailure {
                bytes: Vec::new(),
                limit: valid.len() - 4,
            },
            2,
            1,
            &pixels,
        )
        .expect_err("final PNG write failure must propagate")
        .to_string();
        assert!(
            error.contains("injected final PNG write failure"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn wav_round_trip_preserves_pcm16_samples() -> Result<()> {
        let samples = [-1.0, -0.5, 0.0, 0.5, 1.0, -1.0];
        let mut bytes = Vec::new();
        write_wav(&mut bytes, 48000, 2, &samples)?;
        assert_eq!(bytes.len(), 44 + samples.len() * 2);
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into()?), 48000);
        assert_eq!(u16::from_le_bytes(bytes[22..24].try_into()?), 2);
        assert_eq!(u32::from_le_bytes(bytes[40..44].try_into()?), 12);
        let decoded: Vec<i16> = bytes[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| i16::from_le_bytes(*bytes))
            .collect();
        assert_eq!(decoded, [-32768, -16384, 0, 16384, 32767, -32768]);
        for (sample, &quantized) in samples.iter().zip(&decoded) {
            let expected = if *sample == 1.0 {
                32767.0 / 32768.0
            } else {
                *sample
            };
            assert_eq!(f32::from(quantized) / 32768.0, expected);
        }
        assert!(write_wav(Vec::new(), 48000, 2, &[0.0]).is_err());
        assert!(write_wav(Vec::new(), 48000, 1, &[f32::NAN]).is_err());
        Ok(())
    }

    fn rgb_to_yuv(rgb: [i64; 3], shift: u32) -> [u8; 3] {
        let [r, g, b] = rgb;
        let rounding = 1i64 << (shift - 1);
        let quantize = |value: i64, offset: i64| {
            ((value + rounding) >> shift)
                .saturating_add(offset)
                .clamp(0, 255) as u8
        };
        [
            quantize(19595 * r + 38470 * g + 7471 * b, 0),
            quantize(-11058 * r - 21710 * g + 32768 * b, 128),
            quantize(32768 * r - 27439 * g - 5329 * b, 128),
        ]
    }

    fn write_y4m_serial(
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
        let chroma_pixels = pixels / 4;
        let mut y = Vec::with_capacity(pixels);
        let mut u = Vec::with_capacity(chroma_pixels);
        let mut v = Vec::with_capacity(chroma_pixels);
        for frame in 0..frames {
            let rgb = &video[frame * frame_bytes..(frame + 1) * frame_bytes];
            y.clear();
            u.clear();
            v.clear();
            for pixel in rgb.as_chunks::<3>().0 {
                y.push(
                    rgb_to_yuv(
                        [
                            i64::from(pixel[0]),
                            i64::from(pixel[1]),
                            i64::from(pixel[2]),
                        ],
                        16,
                    )[0],
                );
            }
            for row in (0..height).step_by(2) {
                for col in (0..width).step_by(2) {
                    let mut sum = [0i64; 3];
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let offset = ((row + dy) * width + col + dx) * 3;
                            for channel in 0..3 {
                                sum[channel] += i64::from(rgb[offset + channel]);
                            }
                        }
                    }
                    let yuv = rgb_to_yuv(sum, 18);
                    u.push(yuv[1]);
                    v.push(yuv[2]);
                }
            }
            writer.write_all(b"FRAME\n")?;
            writer.write_all(&y)?;
            writer.write_all(&u)?;
            writer.write_all(&v)?;
        }
        Ok(())
    }

    #[test]
    fn y4m_round_trip_preserves_frame_and_chroma_layout() -> Result<()> {
        assert_eq!(rgb_to_yuv([0; 3], 18), [0, 128, 128]);
        assert_eq!(rgb_to_yuv([1, 3, 7], 16), [3, 130, 127]);
        let red = [255, 0, 0];
        let green = [0, 255, 0];
        let mixed = [red, green, [0, 0, 255], [255, 255, 255]].concat();
        let video = [red.repeat(4), mixed].concat();
        let mut bytes = Vec::new();
        write_y4m(&mut bytes, 2, 2, (24, 1), 2, &video)?;
        let header = b"YUV4MPEG2 W2 H2 F24:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n";
        assert!(bytes.starts_with(header));
        let frame_bytes = 6 + 4 + 1 + 1;
        assert_eq!(bytes.len(), header.len() + 2 * frame_bytes);
        let first = &bytes[header.len()..header.len() + frame_bytes];
        assert_eq!(&first[..6], b"FRAME\n");
        assert_eq!(&first[6..10], [76; 4]);
        assert_eq!((first[10], first[11]), (85, 255));
        let second = &bytes[header.len() + frame_bytes..];
        assert_eq!(&second[..6], b"FRAME\n");
        let expected_y: Vec<u8> = [red, green, [0, 0, 255], [255, 255, 255]]
            .iter()
            .map(|pixel| {
                (0.299 * f64::from(pixel[0])
                    + 0.587 * f64::from(pixel[1])
                    + 0.114 * f64::from(pixel[2]))
                .round() as u8
            })
            .collect();
        assert_eq!(&second[6..10], expected_y);
        let mean = |channel: usize| {
            [red, green, [0, 0, 255], [255, 255, 255]]
                .iter()
                .map(|pixel| f64::from(pixel[channel]))
                .sum::<f64>()
                / 4.0
        };
        let (r, g, b) = (mean(0), mean(1), mean(2));
        assert_eq!(
            (second[10], second[11]),
            (
                (-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0).round() as u8,
                (0.5 * r - 0.418688 * g - 0.081312 * b + 128.0).round() as u8
            )
        );
        assert!(write_y4m(Vec::new(), 3, 2, (24, 1), 1, &[0; 18]).is_err());
        Ok(())
    }

    #[test]
    fn y4m_parallel_and_wav_buffered_match_serial_definition() -> Result<()> {
        let build_rgb = |width: usize, height: usize, frames: usize| -> Vec<u8> {
            let mut rgb = Vec::with_capacity(frames * width * height * 3);
            let corners: [[u8; 3]; 8] = [
                [0, 0, 0],
                [255, 255, 255],
                [255, 0, 0],
                [0, 255, 0],
                [0, 0, 255],
                [1, 127, 254],
                [254, 128, 1],
                [128, 0, 255],
            ];
            for frame in 0..frames {
                for row in 0..height {
                    for col in 0..width {
                        if row + 2 >= height && col + 2 >= width {
                            let idx = (frame + (row & 1) * 2 + (col & 1)) % corners.len();
                            rgb.extend_from_slice(&corners[idx]);
                        } else {
                            let base = frame * 131 + row * 73 + col * 37;
                            rgb.push((base % 256) as u8);
                            rgb.push(((base * 5 + 17) % 256) as u8);
                            rgb.push(((base * 11 + 83) % 256) as u8);
                        }
                    }
                }
            }
            rgb
        };
        // Odd chroma width and odd chroma height exercise subsampling edge boundaries and uneven thread splits.
        for &(width, height, frames) in &[
            (2, 2, 1),
            (14, 10, 1),
            (14, 10, 5),
            (14, 10, 37),
            (38, 26, 1),
            (38, 26, 37),
        ] {
            let rgb = build_rgb(width, height, frames);
            let mut expected = Vec::new();
            write_y4m_serial(&mut expected, width, height, (24, 1), frames, &rgb)?;
            let mut actual = Vec::new();
            write_y4m(&mut actual, width, height, (24, 1), frames, &rgb)?;
            assert_eq!(
                actual, expected,
                "Y4M mismatch for {width}x{height}x{frames}"
            );
            if (width, height, frames) == (14, 10, 1) {
                let mut mutant = actual.clone();
                let last = mutant.len() - 1;
                mutant[last] ^= 1;
                assert_ne!(mutant, expected, "edge-chroma mutant must be detected");
            }
        }
        // Odd pixel width or height are rejected by both parallel and serial encoders.
        for &(width, height) in &[(13, 10), (14, 9), (13, 9)] {
            let rgb = vec![0u8; width * height * 3];
            assert!(write_y4m(Vec::new(), width, height, (24, 1), 1, &rgb).is_err());
            assert!(write_y4m_serial(Vec::new(), width, height, (24, 1), 1, &rgb).is_err());
        }
        struct LimitedWriter {
            written: usize,
            limit: usize,
        }
        impl Write for LimitedWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.written + buf.len() > self.limit {
                    return Err(std::io::Error::other("injected Y4M write failure"));
                }
                self.written += buf.len();
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let multi = build_rgb(14, 10, 37);
        let err = write_y4m(
            LimitedWriter {
                written: 0,
                limit: 128,
            },
            14,
            10,
            (24, 1),
            37,
            &multi,
        )
        .expect_err("mid-stream Y4M write failure must propagate")
        .to_string();
        assert!(err.contains("injected Y4M write failure"), "{err}");

        // Buffered WAV output matches unbuffered per-sample PCM16 across multiple flushes.
        let mut samples = vec![-1.5f32, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, -0.25];
        samples.extend((0..50_000).map(|i| ((i * 37 % 4096) as f32 / 2048.0) - 1.0));
        let mut actual_wav = Vec::new();
        write_wav(&mut actual_wav, 48000, 2, &samples)?;
        let mut expected_wav = Vec::with_capacity(44 + samples.len() * 2);
        let data_bytes = (samples.len() * 2) as u32;
        expected_wav.extend_from_slice(b"RIFF");
        expected_wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        expected_wav.extend_from_slice(b"WAVEfmt ");
        expected_wav.extend_from_slice(&16u32.to_le_bytes());
        expected_wav.extend_from_slice(&1u16.to_le_bytes());
        expected_wav.extend_from_slice(&2u16.to_le_bytes());
        expected_wav.extend_from_slice(&48000u32.to_le_bytes());
        expected_wav.extend_from_slice(&(48000u32 * 4).to_le_bytes());
        expected_wav.extend_from_slice(&4u16.to_le_bytes());
        expected_wav.extend_from_slice(&16u16.to_le_bytes());
        expected_wav.extend_from_slice(b"data");
        expected_wav.extend_from_slice(&data_bytes.to_le_bytes());
        for &sample in &samples {
            let quantized = (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            expected_wav.extend_from_slice(&quantized.to_le_bytes());
        }
        assert_eq!(actual_wav, expected_wav);
        Ok(())
    }

    #[test]
    fn wav_reader_decodes_pcm16_pcm24_and_f32_with_chunk_padding() -> Result<()> {
        fn container(encoding: u16, bits: u16, rate: u32, data: &[u8]) -> Vec<u8> {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(b"RIFF");
            bytes.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
            bytes.extend_from_slice(b"WAVE");
            bytes.extend_from_slice(b"JUNK");
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&[0x7f, 0]);
            bytes.extend_from_slice(b"fmt ");
            bytes.extend_from_slice(&16u32.to_le_bytes());
            bytes.extend_from_slice(&encoding.to_le_bytes());
            bytes.extend_from_slice(&1u16.to_le_bytes());
            bytes.extend_from_slice(&rate.to_le_bytes());
            let align = bits / 8;
            bytes.extend_from_slice(&(rate * u32::from(align)).to_le_bytes());
            bytes.extend_from_slice(&align.to_le_bytes());
            bytes.extend_from_slice(&bits.to_le_bytes());
            bytes.extend_from_slice(b"data");
            bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
            bytes.extend_from_slice(data);
            bytes
        }

        let pcm16: Vec<_> = [-32768i16, 0, 32767]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let decoded = read_wav(Cursor::new(container(1, 16, 16000, &pcm16)), 16000)?;
        assert_eq!(decoded, [-1.0, 0.0, 32767.0 / 32768.0]);
        let pcm24: Vec<_> = [-8388608i32, 0, 8388607]
            .into_iter()
            .flat_map(|value| {
                let bytes = value.to_le_bytes();
                [bytes[0], bytes[1], bytes[2]]
            })
            .collect();
        let decoded = read_wav(Cursor::new(container(1, 24, 16000, &pcm24)), 16000)?;
        assert_eq!(decoded, [-1.0, 0.0, 8388607.0 / 8388608.0]);
        let f32_data: Vec<_> = [-1.0f32, 0.25, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let decoded = read_wav(Cursor::new(container(3, 32, 16000, &f32_data)), 16000)?;
        assert_eq!(decoded, [-1.0, 0.25, 1.0]);
        let nan = f32::NAN.to_le_bytes();
        assert!(read_wav(Cursor::new(container(3, 32, 16000, &nan)), 16000).is_err());
        let error = read_wav(Cursor::new(container(1, 16, 8000, &pcm16)), 16000)
            .expect_err("sample-rate mismatch must fail")
            .to_string();
        assert!(
            error.contains("ffmpeg") && error.contains("-ar 16000"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn timed_text_writers_preserve_timestamps_and_overlap() -> Result<()> {
        let segments = vec![
            TextSegment {
                start: 0.0,
                end: 1.25,
                text: "hello".into(),
            },
            TextSegment {
                start: 1.25,
                end: 2.5,
                text: "world".into(),
            },
        ];
        let mut srt = Vec::new();
        write_srt(&mut srt, &segments)?;
        assert_eq!(
            String::from_utf8(srt)?,
            "1\n00:00:00,000 --> 00:00:01,250\nhello\n\n2\n00:00:01,250 --> 00:00:02,500\nworld\n\n"
        );
        let mut vtt = Vec::new();
        write_vtt(&mut vtt, &segments)?;
        assert_eq!(
            String::from_utf8(vtt)?,
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.250\nhello\n\n00:00:01.250 --> 00:00:02.500\nworld\n\n"
        );
        let speakers = vec![
            TextSegment {
                start: 0.0,
                end: 2.0,
                text: "speaker_0".into(),
            },
            TextSegment {
                start: 1.0,
                end: 2.5,
                text: "speaker_1".into(),
            },
        ];
        let mut rttm = Vec::new();
        write_rttm(&mut rttm, "clip", &speakers)?;
        assert_eq!(
            String::from_utf8(rttm)?,
            "SPEAKER clip 1 0.000 2.000 <NA> <NA> speaker_0 <NA> <NA>\nSPEAKER clip 1 1.000 1.500 <NA> <NA> speaker_1 <NA> <NA>\n"
        );
        assert!(
            write_srt(
                Vec::new(),
                &[TextSegment {
                    start: f64::NAN,
                    end: 1.0,
                    text: "bad".into(),
                }]
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires ffmpeg on PATH"]
    fn mp4_mux_round_trip_decodes_video_and_audio() -> Result<()> {
        let directory = test_dir("mp4-round-trip")?;
        let output = directory.join("out.mp4");
        let (width, height, frames) = (4, 2, 2);
        let video: Vec<u8> = (0..frames)
            .flat_map(|frame| {
                let a = [frame as u8, (3 * frame) as u8, (7 * frame) as u8];
                let index = frame * 2 + 1;
                let b = [index as u8, (3 * index) as u8, (7 * index) as u8];
                [a, a, b, b, a, a, b, b].concat()
            })
            .collect();
        let audio: Vec<f32> = (0..480)
            .flat_map(|index| [index as f32 / 4800.0, -(index as f32) / 4800.0])
            .collect();
        let mut encoded = Vec::new();
        write_y4m(&mut encoded, width, height, (24, 1), frames, &video)?;
        let header_len = b"YUV4MPEG2 W4 H2 F24:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n".len();
        assert_eq!(
            &encoded[header_len + 6..header_len + 6 + 12],
            &[0, 0, 3, 3, 0, 0, 3, 3, 128, 130, 128, 127]
        );
        let raw_y4m = directory.join("input.y4m");
        std::fs::write(&raw_y4m, encoded)?;
        let raw_decoded = tool_stdout(
            "Y4M test decode",
            "ffmpeg",
            &[
                "-v",
                "error",
                "-i",
                raw_y4m.to_str().context("test Y4M path")?,
                "-map",
                "0:v:0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            Duration::from_secs(60),
            video.len() + 1,
        )?;
        assert_eq!(raw_decoded.len(), video.len());
        let raw_delta = raw_decoded
            .iter()
            .zip(&video)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .context("decoded Y4M is empty")?;
        assert!(raw_delta <= 2, "raw Y4M RGB max delta {raw_delta}");
        mux_mp4(
            &output,
            Y4mVideo {
                width,
                height,
                fps: (24, 1),
                frames,
                video: video.clone(),
            },
            Some((48000, 2, &audio)),
        )?;
        let output_text = output.to_str().context("test output path")?;
        let probe = tool_stdout(
            "MP4 test probe",
            "ffprobe",
            &[
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height",
                "-of",
                "json",
                output_text,
            ],
            Duration::from_secs(60),
            64 * 1024,
        )?;
        let probe: serde_json::Value = serde_json::from_slice(&probe)?;
        let streams = probe["streams"].as_array().context("probe streams")?;
        assert!(streams.iter().any(|stream| {
            stream["codec_type"] == "video"
                && stream["width"] == width
                && stream["height"] == height
        }));
        assert!(streams.iter().any(|stream| stream["codec_type"] == "audio"));
        let decoded = tool_stdout(
            "MP4 test decode",
            "ffmpeg",
            &[
                "-v",
                "error",
                "-i",
                output_text,
                "-map",
                "0:v:0",
                "-vf",
                "scale=in_range=full:out_range=full:in_color_matrix=bt601:out_color_matrix=bt601",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            Duration::from_secs(60),
            video.len() + 1,
        )?;
        assert_eq!(decoded.len(), video.len());
        let max_delta = decoded
            .iter()
            .zip(&video)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .context("decoded MP4 is empty")?;
        assert!(
            max_delta <= 2,
            "MP4 RGB max delta {max_delta}; decoded={decoded:?}; original={video:?}"
        );
        assert!(!directory.read_dir()?.any(|entry| {
            entry
                .expect("read test directory")
                .path()
                .extension()
                .is_some_and(|extension| extension == "wav")
        }));
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }

    #[test]
    fn failed_mp4_mux_removes_temporary_wav_and_partial_output() -> Result<()> {
        let directory = test_dir("mp4-failure")?;
        let output = directory.join("out.mp4");
        let error = mux_with_tool(
            "ffmpeg-not-on-path-kimi",
            &output,
            Y4mVideo {
                width: 2,
                height: 2,
                fps: (24, 1),
                frames: 1,
                video: vec![255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0],
            },
            Some((48000, 1, &[0.0; 48])),
        )
        .expect_err("missing ffmpeg must fail")
        .to_string();
        assert!(error.contains("MP4 mux requires ffmpeg-not-on-path-kimi on PATH"));
        assert_eq!(directory.read_dir()?.count(), 0);
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }
}
