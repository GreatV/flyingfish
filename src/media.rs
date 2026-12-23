pub mod audio;
pub mod image;
mod mesh;
mod video;
pub mod vision_input;

pub use self::mesh::{MeshRead, MeshWrite, read_mesh, write_obj, write_ply};
pub use self::video::{Y4mVideo, mux_mp4, write_y4m};
#[cfg(test)]
use self::video::{mux_with_tool, y4m_extents};
use anyhow::{Context, Result, bail, ensure};
use std::{
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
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

#[cfg(target_os = "linux")]
static THP_SPAWN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "linux")]
fn spawn_without_huge_pages(command: &mut std::process::Command) -> Result<std::process::Child> {
    let _lock = THP_SPAWN_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    // SAFETY: THP_SPAWN_LOCK serializes these prctl calls; the memory map made at exec inherits the flag.
    unsafe {
        let previous = libc::prctl(
            libc::PR_GET_THP_DISABLE,
            0 as libc::c_ulong,
            0 as libc::c_ulong,
            0 as libc::c_ulong,
            0 as libc::c_ulong,
        );
        if previous < 0 {
            return Err(std::io::Error::last_os_error()).context("read PR_GET_THP_DISABLE");
        }
        if previous != 1
            && libc::prctl(
                libc::PR_SET_THP_DISABLE,
                1 as libc::c_ulong,
                0 as libc::c_ulong,
                0 as libc::c_ulong,
                0 as libc::c_ulong,
            ) != 0
        {
            return Err(std::io::Error::last_os_error()).context("set PR_SET_THP_DISABLE");
        }
        let spawned = command.spawn();
        let restored = if previous != 1
            && libc::prctl(
                libc::PR_SET_THP_DISABLE,
                (previous & 1) as libc::c_ulong,
                (previous & 2) as libc::c_ulong,
                0 as libc::c_ulong,
                0 as libc::c_ulong,
            ) != 0
        {
            Err(std::io::Error::last_os_error()).context("restore PR_SET_THP_DISABLE")
        } else {
            Ok(())
        };
        if let Err(error) = restored {
            if let Ok(mut child) = spawned {
                let _ = child.kill();
                let _ = child.wait();
            }
            return Err(error);
        }
        spawned.map_err(anyhow::Error::new)
    }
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
    #[cfg(target_os = "linux")]
    let spawned = spawn_without_huge_pages(&mut command);
    #[cfg(not(target_os = "linux"))]
    let spawned = command.spawn().map_err(anyhow::Error::new);
    let mut child = spawned.map_err(|error| match error.downcast_ref::<std::io::Error>() {
        Some(io) if io.kind() == std::io::ErrorKind::NotFound => {
            anyhow::anyhow!("{operation} requires {tool} on PATH")
        }
        _ => error.context(format!("run {tool}")),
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
    // Lossless fdeflate with single-pass Up filter.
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

#[cfg(test)]
mod tests;
