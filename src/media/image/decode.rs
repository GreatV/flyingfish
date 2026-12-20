use super::resize::checked_pixels;
use super::*;
use crate::media::{ScratchFile, tool_output, tool_stdout};
use std::io::Cursor;

pub fn load_image(url: &str) -> Result<RgbImage> {
    let (bytes, mime) = load_encoded(url)?;
    decode_image(&bytes, Some(&mime))
}

const MAX_BASE64_LEN: usize = MAX_ENCODED_BYTES.div_ceil(3) * 4;

fn decode_base64_bounded(data: &str, label: &str) -> Result<Vec<u8>> {
    ensure!(
        data.len() <= MAX_BASE64_LEN,
        "encoded {label} exceeds byte limit"
    );
    let mut bytes = Vec::with_capacity(data.len().div_ceil(8).saturating_mul(6));
    base64::decode_config_buf(data, base64::STANDARD, &mut bytes)
        .with_context(|| format!("{label} data URL is not valid base64"))?;
    ensure!(
        bytes.len() <= MAX_ENCODED_BYTES,
        "encoded {label} exceeds byte limit"
    );
    Ok(bytes)
}

pub(super) fn load_encoded(url: &str) -> Result<(Vec<u8>, String)> {
    let (bytes, mime) = if url.starts_with("data:") {
        let (header, data) = url.split_once(',').context("invalid image data URL")?;
        let mime = header
            .strip_prefix("data:")
            .and_then(|h| h.strip_suffix(";base64"))
            .context("image data URL must use base64")?;
        ensure!(
            matches!(mime, "image/png" | "image/jpeg" | "image/jpg"),
            "only PNG and JPEG image URLs are supported"
        );
        (decode_base64_bounded(data, "image")?, mime.to_owned())
    } else {
        bail!("image URL must be a base64 data URL");
    };
    Ok((bytes, mime))
}

pub(super) fn load_encoded_video(url: &str) -> Result<Vec<u8>> {
    ensure!(
        url.starts_with("data:"),
        "video URL must be a base64 data URL"
    );
    let (header, data) = url.split_once(',').context("invalid video data URL")?;
    let mime = header
        .strip_prefix("data:")
        .and_then(|h| h.strip_suffix(";base64"))
        .context("video data URL must use base64")?;
    ensure!(mime == "video/mp4", "only MP4 video URLs are supported");
    decode_base64_bounded(data, "video")
}

pub(super) fn write_video_scratch(bytes: &[u8]) -> Result<ScratchVideo> {
    #[cfg(test)]
    if bytes == b"flyingfish-admission-probe-trap" {
        VIDEO_PROBE_TRAP_CALLS.fetch_add(1, Ordering::Relaxed);
        bail!("injected video probe failure");
    }
    ensure!(!bytes.is_empty(), "empty video container");
    ensure!(
        bytes.len() <= MAX_ENCODED_BYTES,
        "encoded video exceeds byte limit"
    );
    ScratchVideo::write(bytes, "mp4")
}

pub(super) fn probe_scratch_video(source: &ScratchVideo) -> Result<ProbedVideo> {
    let path = source
        .path()
        .to_str()
        .context("video scratch path is not UTF-8")?;
    let file = format!("file:{path}");
    let probe = tool_stdout(
        "video decoding",
        "ffprobe",
        &[
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-f",
            "mp4",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            &file,
        ],
        PROBE_TIMEOUT,
        MAX_ENCODED_BYTES,
    )
    .map_err(|error| redact_scratch(error, path))?;
    parse_probe(&probe)
}

/// Probes one MP4 container: frame geometry, rational rate and decoded frame count.
pub(super) fn probe_video(bytes: &[u8]) -> Result<(ScratchVideo, ProbedVideo)> {
    let source = write_video_scratch(bytes)?;
    let probed = probe_scratch_video(&source)?;
    Ok((source, probed))
}

/// Decodes every frame of one MP4 container through ffmpeg over a pipe.
pub fn decode_video(bytes: &[u8]) -> Result<DecodedVideo> {
    let (source, probed) = probe_video(bytes)?;
    let mut output = FrameOutput::new(&probed, &[], &[])?;
    decode_raw(&source, None, MAX_DECODED_VIDEO_BYTES, &mut output)?;
    let frames = output.finish()?;
    let count = frames.len();
    Ok(DecodedVideo {
        frames,
        metadata: probed.metadata_with_count(count)?,
    })
}

/// Decodes only the sampled frames of one probed container.
pub(super) fn decode_video_indices(
    source: &ScratchVideo,
    probed: &ProbedVideo,
    indices: &[usize],
) -> Result<Vec<RgbImage>> {
    ensure!(!indices.is_empty(), "video has no sampled frames");
    let frame_bytes = probed.frame_bytes()?;
    let mut unique = indices.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let select = unique
        .iter()
        .map(|index| format!("eq(n\\,{index})"))
        .collect::<Vec<_>>()
        .join("+");
    let filter = format!("select={select}");
    let mut output = FrameOutput::new(probed, indices, &unique)?;
    let decoded_bytes = unique.len() * frame_bytes;
    decode_raw(source, Some(&filter), decoded_bytes, &mut output)?;
    output.finish()
}

pub(super) struct FrameOutput {
    width: usize,
    height: usize,
    frame_bytes: usize,
    destinations: Vec<Vec<usize>>,
    frames: Vec<RgbImage>,
    received: usize,
}

impl FrameOutput {
    pub(super) fn new(probed: &ProbedVideo, indices: &[usize], unique: &[usize]) -> Result<Self> {
        let frame_bytes = probed.frame_bytes()?;
        let expected = indices
            .len()
            .checked_mul(frame_bytes)
            .context("decoded video byte count overflow")?;
        ensure!(
            frame_bytes > 0
                && frame_bytes <= MAX_DECODED_VIDEO_BYTES
                && expected <= MAX_DECODED_VIDEO_BYTES,
            "decoded video frame={frame_bytes} requested={expected} exceeds the {MAX_DECODED_VIDEO_BYTES}-byte limit or has zero dimensions"
        );
        let mut destinations = vec![Vec::new(); unique.len()];
        for (destination, index) in indices.iter().enumerate() {
            let frame = unique.binary_search(index).map_err(|_| {
                anyhow::anyhow!("sampled frame {index} missing from decoded indices")
            })?;
            destinations[frame].push(destination);
        }
        Ok(Self {
            width: probed.width as usize,
            height: probed.height as usize,
            frame_bytes,
            destinations,
            frames: indices
                .iter()
                .map(|_| RgbImage {
                    width: probed.width as usize,
                    height: probed.height as usize,
                    pixels: vec![0; frame_bytes],
                })
                .collect(),
            received: 0,
        })
    }

    pub(super) fn push(&mut self, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            let frame = self.received / self.frame_bytes;
            let offset = self.received % self.frame_bytes;
            let count = bytes.len().min(self.frame_bytes - offset);
            if self.destinations.is_empty() {
                if frame == self.frames.len() {
                    self.frames.push(RgbImage {
                        width: self.width,
                        height: self.height,
                        pixels: vec![0; self.frame_bytes],
                    });
                }
                self.frames[frame].pixels[offset..offset + count].copy_from_slice(&bytes[..count]);
            } else {
                let destinations = self
                    .destinations
                    .get(frame)
                    .context("ffmpeg selected more frames than requested")?;
                for &destination in destinations {
                    self.frames[destination].pixels[offset..offset + count]
                        .copy_from_slice(&bytes[..count]);
                }
            }
            self.received += count;
            bytes = &bytes[count..];
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<Vec<RgbImage>> {
        ensure!(
            self.received > 0
                && self.received.is_multiple_of(self.frame_bytes)
                && (self.destinations.is_empty()
                    || self.received / self.frame_bytes == self.destinations.len()),
            "ffmpeg produced {} bytes for {}-byte frames, expected_unique={:?}",
            self.received,
            self.frame_bytes,
            (!self.destinations.is_empty()).then_some(self.destinations.len())
        );
        Ok(self.frames)
    }

    #[cfg(test)]
    pub(super) fn rgb_owned_bytes(&self) -> usize {
        self.frames
            .iter()
            .map(|frame| frame.pixels.capacity())
            .sum()
    }
}

fn decode_raw(
    source: &ScratchVideo,
    filter: Option<&str>,
    limit: usize,
    output: &mut FrameOutput,
) -> Result<()> {
    let path = source
        .path()
        .to_str()
        .context("video scratch path is not UTF-8")?;
    let file = format!("file:{path}");
    let mut args = vec![
        "-v",
        "error",
        "-noautorotate",
        "-protocol_whitelist",
        "file",
        "-f",
        "mp4",
        "-i",
        &file,
        "-map",
        "0:v:0",
    ];
    if let Some(filter) = filter {
        args.push("-vf");
        args.push(filter);
    }
    args.extend([
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]);
    tool_output(
        "video decoding",
        "ffmpeg",
        &args,
        DECODE_TIMEOUT,
        limit,
        |bytes| output.push(bytes),
    )
    .map_err(|error| redact_scratch(error, path))
}

fn redact_scratch(error: anyhow::Error, path: &str) -> anyhow::Error {
    anyhow::anyhow!("{}", error.to_string().replace(path, "<video>"))
}

pub(super) type ScratchVideo = ScratchFile;

#[derive(Deserialize)]
struct ProbeReport {
    #[serde(default)]
    streams: Vec<ProbeStream>,
}

#[derive(Deserialize)]
struct ProbeStream {
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    nb_read_frames: Option<String>,
}

#[derive(Debug)]
pub(super) struct ProbedVideo {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) numerator: u64,
    pub(super) denominator: u64,
    pub(super) frames: usize,
}

impl ProbedVideo {
    pub(super) fn frame_bytes(&self) -> Result<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .context("video frame byte count overflow")
    }

    pub(super) fn metadata(&self) -> Result<VideoMetadata> {
        self.metadata_with_count(self.frames)
    }

    fn metadata_with_count(&self, frames: usize) -> Result<VideoMetadata> {
        ensure!(frames > 0, "video holds no frames");
        Ok(VideoMetadata {
            total_num_frames: frames,
            fps: self.numerator as f64 / self.denominator as f64,
            duration: video_duration(frames, self.numerator, self.denominator),
        })
    }
}

pub(super) fn parse_probe(bytes: &[u8]) -> Result<ProbedVideo> {
    let report: ProbeReport = serde_json::from_slice(bytes).context("parse ffprobe JSON")?;
    let stream = report
        .streams
        .first()
        .context("ffprobe reported no video stream")?;
    let width = stream.width.context("ffprobe reported no video width")?;
    let height = stream.height.context("ffprobe reported no video height")?;
    ensure!(
        width > 0 && height > 0,
        "ffprobe reported a zero frame dimension"
    );
    let rate = stream
        .avg_frame_rate
        .as_deref()
        .context("ffprobe reported no average frame rate")?;
    let (numerator, denominator) = rate
        .split_once('/')
        .with_context(|| format!("ffprobe average frame rate {rate} is not a fraction"))?;
    let numerator: u64 = numerator
        .parse()
        .with_context(|| format!("ffprobe average frame rate {rate} numerator"))?;
    let denominator: u64 = denominator
        .parse()
        .with_context(|| format!("ffprobe average frame rate {rate} denominator"))?;
    let fps = numerator as f64 / denominator as f64;
    ensure!(
        numerator > 0 && denominator > 0 && fps.is_finite() && fps > 0.0,
        "ffprobe average frame rate {rate} is not positive"
    );
    // Containers report an unknown frame count as "N/A".
    let frames = match stream.nb_read_frames.as_deref() {
        None | Some("N/A") => bail!("ffprobe reported no decoded frame count"),
        Some(text) => text
            .parse()
            .with_context(|| format!("parse ffprobe frame count {text}"))?,
    };
    ensure!(frames > 0, "ffprobe reported zero frames");
    Ok(ProbedVideo {
        width,
        height,
        numerator,
        denominator,
        frames,
    })
}

/// `float(Fraction(frames * denominator, numerator))`: the integer product converted to f64
/// and divided once; exact while `frames * denominator <= 2^53`.
pub(super) fn video_duration(frames: usize, numerator: u64, denominator: u64) -> f64 {
    (frames as u128 * denominator as u128) as f64 / numerator as f64
}

pub(super) enum ImageFormat {
    Png,
    Jpeg,
}

pub(super) fn image_format(bytes: &[u8], mime: Option<&str>) -> Result<ImageFormat> {
    ensure!(
        bytes.len() <= MAX_ENCODED_BYTES,
        "encoded image exceeds byte limit"
    );
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        ensure!(
            mime.is_none_or(|m| m == "image/png"),
            "image MIME does not match PNG data"
        );
        Ok(ImageFormat::Png)
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        ensure!(
            mime.is_none_or(|m| matches!(m, "image/jpeg" | "image/jpg")),
            "image MIME does not match JPEG data"
        );
        Ok(ImageFormat::Jpeg)
    } else {
        bail!("image is not PNG or JPEG");
    }
}

pub(super) fn image_dimensions(bytes: &[u8], mime: Option<&str>) -> Result<(usize, usize)> {
    let (width, height) = match image_format(bytes, mime)? {
        ImageFormat::Png => {
            let mut decoder = png::Decoder::new(Cursor::new(bytes));
            decoder.set_ignore_text_chunk(true);
            decoder.set_ignore_iccp_chunk(true);
            let reader = decoder.read_info()?;
            ensure!(
                reader.info().animation_control.is_none(),
                "animated PNG not supported"
            );
            (reader.info().width as usize, reader.info().height as usize)
        }
        ImageFormat::Jpeg => {
            let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(bytes));
            decoder.read_info()?;
            let info = decoder.info().context("JPEG has no image info")?;
            (usize::from(info.width), usize::from(info.height))
        }
    };
    checked_pixels(width, height)?;
    Ok((width, height))
}

/// RGBA decode with alpha retained; an image without an alpha channel is
/// the caller's error to name (image-to-3D inputs need the background
/// already removed, which lives in the alpha channel).
pub fn decode_image_rgba(bytes: &[u8], mime: Option<&str>) -> Result<(Vec<u8>, usize, usize)> {
    ensure!(
        matches!(image_format(bytes, mime)?, ImageFormat::Png),
        "image-to-3D input must be a PNG"
    );
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    let mut reader = decoder.read_info()?;
    ensure!(
        reader.info().animation_control.is_none(),
        "animated PNG not supported"
    );
    let (width, height) = (reader.info().width as usize, reader.info().height as usize);
    let count = checked_pixels(width, height)?;
    let (out_color, out_depth) = reader.output_color_type();
    ensure!(
        out_depth == png::BitDepth::Eight && out_color == png::ColorType::Rgba,
        "image-to-3D input has no alpha channel; background removal (RMBG-2.0) is not yet available"
    );
    let size = reader
        .output_buffer_size()
        .context("PNG output size overflow")?;
    ensure!(size <= count * 4, "unsupported PNG pixel depth");
    let mut bytes = vec![0u8; size];
    let info = reader.next_frame(&mut bytes)?;
    ensure!(
        info.bit_depth == png::BitDepth::Eight && info.color_type == png::ColorType::Rgba,
        "image-to-3D input has no alpha channel; background removal (RMBG-2.0) is not yet available"
    );
    ensure!(
        info.buffer_size() == count * 4,
        "PNG RGBA output size mismatch"
    );
    bytes.truncate(count * 4);
    Ok((bytes, width, height))
}

pub fn decode_image(bytes: &[u8], mime: Option<&str>) -> Result<RgbImage> {
    match image_format(bytes, mime)? {
        ImageFormat::Png => decode_png(bytes),
        ImageFormat::Jpeg => decode_jpeg(bytes),
    }
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    let mut reader = decoder.read_info()?;
    ensure!(
        reader.info().animation_control.is_none(),
        "animated PNG not supported"
    );
    let width = reader.info().width as usize;
    let height = reader.info().height as usize;
    let count = checked_pixels(width, height)?;
    let size = reader
        .output_buffer_size()
        .context("PNG output size overflow")?;
    ensure!(size <= count * 4, "unsupported PNG pixel depth");
    let mut buffer = vec![0; size];
    let output = reader.next_frame(&mut buffer)?;
    ensure!(
        output.bit_depth == png::BitDepth::Eight,
        "PNG must decode to 8-bit channels"
    );
    let channels = output.color_type.samples();
    let expected_bytes = count * channels;
    ensure!(
        output.buffer_size() == expected_bytes,
        "PNG output size mismatch"
    );
    let pixels = match output.color_type {
        png::ColorType::Rgb => {
            buffer.truncate(expected_bytes);
            buffer
        }
        png::ColorType::Rgba => {
            for i in 0..count {
                buffer.copy_within(i * 4..i * 4 + 3, i * 3);
            }
            buffer.truncate(count * 3);
            buffer
        }
        png::ColorType::Grayscale => {
            let mut pixels = Vec::with_capacity(count * 3);
            for &v in &buffer[..expected_bytes] {
                pixels.extend_from_slice(&[v; 3]);
            }
            pixels
        }
        png::ColorType::GrayscaleAlpha => {
            let mut pixels = Vec::with_capacity(count * 3);
            for p in buffer[..expected_bytes].as_chunks::<2>().0 {
                pixels.extend_from_slice(&[p[0]; 3]);
            }
            pixels
        }
        png::ColorType::Indexed => bail!("PNG palette was not expanded"),
    };
    Ok(RgbImage {
        width,
        height,
        pixels,
    })
}

fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage> {
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(bytes));
    decoder.read_info()?;
    let info = decoder.info().context("JPEG has no image info")?;
    let width = usize::from(info.width);
    let height = usize::from(info.height);
    let count = checked_pixels(width, height)?;
    let decoded = decoder.decode()?;
    let pixels = match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => decoded,
        jpeg_decoder::PixelFormat::L8 => decoded.into_iter().flat_map(|v| [v; 3]).collect(),
        jpeg_decoder::PixelFormat::CMYK32 => {
            let mut rgb = Vec::with_capacity(count * 3);
            for p in decoded.as_chunks::<4>().0 {
                for &c in &p[..3] {
                    rgb.push(((u32::from(255 - c) * u32::from(255 - p[3]) + 127) / 255) as u8);
                }
            }
            rgb
        }
        jpeg_decoder::PixelFormat::L16 => bail!("16-bit JPEG is not supported"),
    };
    ensure!(pixels.len() == count * 3, "JPEG output size mismatch");
    Ok(RgbImage {
        width,
        height,
        pixels,
    })
}
