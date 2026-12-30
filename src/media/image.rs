use crate::format::detok::Shared;
use crate::media::vision_input::ImageGrid;
use crate::media::vision_input::MultimodalInput;
use crate::model_spec::{Architecture, ModelSpec};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::path::Path;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

mod decode;
mod pack;
mod resize;

#[cfg(test)]
use decode::{FrameOutput, image_format, parse_probe, probe_video, video_duration};
use decode::{
    ProbedVideo, ScratchVideo, decode_video_indices, image_dimensions, load_encoded,
    load_encoded_video, probe_scratch_video, write_video_scratch,
};
pub use decode::{decode_image, decode_image_rgba, decode_video, load_image};
pub use pack::qwen_pack_video_frames;
use pack::{
    expand_mini_cpm, expand_qwen, mini_cpm_grids, mini_cpm_prepare_rgb, qwen_prepare_rgb,
    visual_unit_tokens,
};
pub(crate) use resize::checked_pixels;
pub use resize::{ResizeRounding, resize_lanczos, smart_resize, video_smart_resize};
#[cfg(test)]
use resize::{coefficients_flat, lanczos, resize_separable};
const MAX_ENCODED_BYTES: usize = 64 * 1024 * 1024;
const MAX_DECODED_VIDEO_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_SOURCE_PIXELS: usize = 4 * 16_777_216;
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);
const DECODE_TIMEOUT: Duration = Duration::from_secs(600);
#[cfg(test)]
pub(crate) static VIDEO_PROBE_TRAP_CALLS: AtomicU64 = AtomicU64::new(0);

pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// Decoded-video metadata: decode order, average fps and duration in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoMetadata {
    pub total_num_frames: usize,
    pub fps: f64,
    pub duration: f64,
}

impl VideoMetadata {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.total_num_frames > 0,
            "video metadata: zero total frames"
        );
        ensure!(
            self.fps.is_finite() && self.fps > 0.0,
            "video metadata: invalid fps {}",
            self.fps
        );
        ensure!(
            self.duration.is_finite() && self.duration > 0.0,
            "video metadata: invalid duration {}",
            self.duration
        );
        Ok(())
    }
}

/// Decoded video container: RGB frames in decode order and their metadata.
pub struct DecodedVideo {
    pub frames: Vec<RgbImage>,
    pub metadata: VideoMetadata,
}

/// `numpy.linspace(0, len - 1, count, dtype=int)` positions; the endpoint is exactly `len - 1`.
/// Frames sampled from decode order, stack_frames = 1 (model definition `sample_frames`).
pub fn sample_frame_indices(
    meta: &VideoMetadata,
    max_num_frames: usize,
    stack_frames: u32,
) -> Result<Vec<usize>> {
    ensure!(
        stack_frames == 1,
        "stack_frames {stack_frames} is not claimed; first support samples stack_frames = 1"
    );
    ensure!(max_num_frames > 0, "zero max_num_frames");
    meta.validate()?;
    let indices = if meta.duration > max_num_frames as f64 {
        // One sample per 0.1 s, then linspace-subsampled to max_num_frames; computed directly,
        // never allocated in proportion to the container duration.
        let count = (meta.duration / 0.1) as usize;
        let out = count.min(max_num_frames);
        let delta = if out > 1 {
            (count - 1) as f64 / (out - 1) as f64
        } else {
            0.0
        };
        let mut main = Vec::with_capacity(out);
        for k in 0..out {
            let position = if out == 1 {
                0
            } else if out == count {
                k
            } else if k + 1 == out {
                count - 1
            } else {
                (delta * k as f64) as usize
            };
            let index = ((position as f64 / 10.0) * meta.fps) as usize;
            main.push(index.min(meta.total_num_frames - 1));
        }
        main
    } else {
        let seconds = meta.duration.ceil() as usize;
        let mut main = Vec::with_capacity(seconds);
        for i in 0..seconds {
            let index = (i as f64 * meta.fps) as usize;
            ensure!(
                index < meta.total_num_frames,
                "video metadata: sampled frame {index} outside {} frames",
                meta.total_num_frames
            );
            main.push(index);
        }
        main
    };
    ensure!(!indices.is_empty(), "video sampling produced no frames");
    Ok(indices)
}

#[derive(Debug)]
pub struct PackedImage {
    pub grids: Vec<ImageGrid>,
    pub rows: u32,
    pub cols: u32,
    pub pixel_values: Vec<f32>,
}

/// Video processing options for the first support (stack_frames = 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoOptions {
    pub max_num_frames: usize,
    pub stack_frames: u32,
    /// Slice cap per frame; `None` uses the processor configuration's value.
    pub max_slice_nums: Option<usize>,
}

/// Prepared video: one packed entry per sampled frame, in sample order.
#[derive(Debug)]
pub struct PackedVideo {
    pub frames: Vec<PackedImage>,
}

/// A probed video, its sampled indices and options, before frame decoding.
#[derive(Debug)]
pub struct PlannedVideo {
    source: ScratchVideo,
    probed: ProbedVideo,
    indices: Vec<usize>,
    options: VideoOptions,
}

pub struct PlannedImage {
    bytes: Vec<u8>,
    mime: String,
    grids: Vec<ImageGrid>,
    rows: u32,
    cols: u32,
}

impl PlannedImage {
    fn feature_rows(&self, merge: u32) -> Result<usize> {
        self.grids.iter().try_fold(0usize, |total, grid| {
            total
                .checked_add(grid.feature_rows(merge)?)
                .context("image token count overflow")
        })
    }
}

fn patch_width(spec: &ModelSpec) -> Result<usize> {
    if spec.architecture == Architecture::LoopVl {
        return Ok(3 * 14 * 14);
    }
    spec.vision
        .as_ref()
        .context("image input requires a vision configuration")?
        .patch_elements(spec.architecture)
}

#[derive(Debug)]
pub struct PreparedInput {
    pub modality_ids: Vec<u8>,
    pub pixel_values: Vec<f32>,
    pub grids: Vec<ImageGrid>,
}

impl PreparedInput {
    pub fn save(&self, spec: &ModelSpec, ids: &[u32], path: &Path) -> Result<()> {
        let width = patch_width(spec)?;
        ensure!(
            self.pixel_values.len().is_multiple_of(width),
            "pixel_values length {} is not a multiple of the model's {width}-element patch",
            self.pixel_values.len()
        );
        let mut tensors = crate::format::tensors::Tensors::default();
        tensors.i64(
            "input_ids".into(),
            vec![ids.len()],
            &ids.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
        )?;
        tensors.i64(
            "modality_ids".into(),
            vec![self.modality_ids.len()],
            &self
                .modality_ids
                .iter()
                .map(|&v| i64::from(v))
                .collect::<Vec<_>>(),
        )?;
        let grids: Vec<_> = self
            .grids
            .iter()
            .flat_map(|g| [i64::from(g.t), i64::from(g.h), i64::from(g.w)])
            .collect();
        tensors.i64("image_grid_thw".into(), vec![self.grids.len(), 3], &grids)?;
        tensors.f32(
            "pixel_values_fp32".into(),
            vec![self.pixel_values.len() / width, width],
            &self.pixel_values,
        )?;
        tensors.save_new(
            path,
            [("format".into(), "flyingfish-image-input-v1".into())].into(),
        )
    }

    pub fn read(spec: &ModelSpec, path: &Path, ids: &[u32]) -> Result<Self> {
        let width = patch_width(spec)?;
        let bytes = std::fs::read(path)?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let integers = |name: &str| -> Result<Vec<i64>> {
            let tensor = tensors.tensor(name)?;
            ensure!(
                tensor.dtype() == safetensors::Dtype::I64,
                "{name} must be I64"
            );
            Ok(tensor
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|v| i64::from_le_bytes(*v))
                .collect())
        };
        ensure!(
            tensors.tensor("input_ids")?.shape() == [ids.len()],
            "input_ids shape mismatch"
        );
        ensure!(
            integers("input_ids")?
                .iter()
                .copied()
                .eq(ids.iter().map(|&v| i64::from(v))),
            "image tensor input_ids differ from generation input"
        );
        ensure!(
            tensors.tensor("modality_ids")?.shape() == [ids.len()],
            "modality_ids shape mismatch"
        );
        let modality_ids = integers("modality_ids")?
            .into_iter()
            .map(u8::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let grid = tensors.tensor("image_grid_thw")?;
        ensure!(
            grid.shape().len() == 2 && grid.shape()[1] == 3,
            "image_grid_thw must have shape [images,3]"
        );
        let values = integers("image_grid_thw")?;
        let grids = values
            .as_chunks::<3>()
            .0
            .iter()
            .map(|g| {
                Ok(ImageGrid {
                    t: u32::try_from(g[0])?,
                    h: u32::try_from(g[1])?,
                    w: u32::try_from(g[2])?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let pixels = tensors.tensor("pixel_values_fp32")?;
        ensure!(
            pixels.dtype() == safetensors::Dtype::F32 && pixels.shape().len() == 2,
            "pixel_values_fp32 must be F32 [patches,{width}]"
        );
        ensure!(
            pixels.shape()[1] == width,
            "pixel_values_fp32 row width {} does not match the model's {width}-element patch",
            pixels.shape()[1]
        );
        let pixel_values = pixels
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        Ok(Self {
            modality_ids,
            pixel_values,
            grids,
        })
    }

    pub fn input<'a>(&'a self, ids: &'a [u32]) -> MultimodalInput<'a> {
        MultimodalInput {
            audio: &[],
            input_ids: ids,
            modality_ids: &self.modality_ids,
            pixel_values: &self.pixel_values,
            grids: &self.grids,
        }
    }
}

#[derive(Clone, Deserialize)]
struct Size {
    shortest_edge: usize,
    longest_edge: usize,
}

#[derive(Clone, Deserialize)]
struct QwenConfig {
    size: Size,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
}

#[derive(Clone, Deserialize)]
struct MiniCpmConfig {
    max_slice_nums: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    mrope_mode: String,
}

#[derive(Clone)]
enum ImageConfig {
    Qwen(QwenConfig),
    MiniCpm(MiniCpmConfig),
}

struct CropView<'a> {
    pixels: &'a [u8],
    stride_px: usize,
    top: usize,
    left: usize,
    width: usize,
    height: usize,
}

/// `MiniCPMV4_6ImageProcessor.scale_resolution` defaults to 448.
const SCALE_RESOLUTION: usize = 448;

#[derive(Clone)]
struct ImageId {
    start: u32,
    end: u32,
    digits: [u32; 10],
}

impl ImageId {
    fn read(tokenizer: &Shared) -> Result<Self> {
        let mut digits = [0u32; 10];
        for (value, slot) in digits.iter_mut().enumerate() {
            *slot = tokenizer.token_id(&value.to_string())?;
        }
        Ok(Self {
            start: tokenizer.token_id("<image_id>")?,
            end: tokenizer.token_id("</image_id>")?,
            digits,
        })
    }

    fn tag(&self, index: usize) -> Vec<u32> {
        let mut ids = vec![self.start];
        for digit in index.to_string().bytes() {
            ids.push(self.digits[usize::from(digit - b'0')]);
        }
        ids.push(self.end);
        ids
    }
}

#[derive(Clone)]
pub struct Processor {
    spec: ModelSpec,
    config: ImageConfig,
    image_id: Option<ImageId>,
}

impl Processor {
    pub fn load(model: &Path, tokenizer: Option<&Shared>) -> Result<Option<Self>> {
        let spec = ModelSpec::read(model)?;
        let Some(vision) = spec.vision.as_ref() else {
            return Ok(None);
        };
        vision.validate(spec.architecture)?;
        let path = model.join("preprocessor_config.json");
        let config = match spec.architecture {
            Architecture::Qwen35Text | Architecture::Qwen3Vl => {
                let config: QwenConfig = if path.is_file() {
                    serde_json::from_reader(std::fs::File::open(&path)?)?
                } else {
                    let processor_path = model.join("processor_config.json");
                    let raw: serde_json::Value = serde_json::from_reader(
                        std::fs::File::open(&processor_path).with_context(|| {
                            format!("missing {:?} and {:?}", path, processor_path)
                        })?,
                    )?;
                    serde_json::from_value(
                        raw.get("image_processor")
                            .cloned()
                            .context("processor_config.json missing image_processor")?,
                    )?
                };
                ensure!(
                    config.patch_size == 16
                        && config.temporal_patch_size == 2
                        && config.merge_size == 2
                        && config.image_mean == [0.5; 3]
                        && config.image_std == [0.5; 3]
                        && config.size.shortest_edge == 65536
                        && config.size.longest_edge == 16777216,
                    "unsupported image processor configuration"
                );
                ImageConfig::Qwen(config)
            }
            Architecture::MiniCpmV47 => {
                let config: MiniCpmConfig = serde_json::from_reader(std::fs::File::open(&path)?)?;
                ensure!(
                    config.max_slice_nums == 9,
                    "unsupported max_slice_nums: {}",
                    config.max_slice_nums
                );
                ensure!(
                    config.image_mean == [0.5; 3],
                    "unsupported image_mean: {:?}",
                    config.image_mean
                );
                ensure!(
                    config.image_std == [0.5; 3],
                    "unsupported image_std: {:?}",
                    config.image_std
                );
                ensure!(
                    config.mrope_mode == "canvas",
                    "unsupported mrope_mode: {:?}",
                    config.mrope_mode
                );
                ImageConfig::MiniCpm(config)
            }
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Flint
            | Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::DeepseekV41
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::Clover
            | Architecture::DiffusionGemma => return Ok(None),
        };
        let image_id = match spec.architecture {
            Architecture::MiniCpmV47 => Some(ImageId::read(
                tokenizer.context("MiniCPM image ids require the tokenizer")?,
            )?),
            _ => None,
        };
        Ok(Some(Self {
            spec,
            config,
            image_id,
        }))
    }

    pub fn merge(&self) -> u32 {
        self.spec
            .vision
            .as_ref()
            .map(|vision| vision.merge)
            .unwrap_or(0)
    }

    /// Samples frames and packs their crops for one decoded video (stack_frames = 1).
    pub fn prepare_video(
        &self,
        frames: &[RgbImage],
        meta: &VideoMetadata,
        options: &VideoOptions,
    ) -> Result<PackedVideo> {
        ensure!(
            frames.len() == meta.total_num_frames,
            "decoded video holds {} frames, metadata reports {}",
            frames.len(),
            meta.total_num_frames
        );
        let mut size = None;
        for (index, frame) in frames.iter().enumerate() {
            let pixels = checked_pixels(frame.width, frame.height)?;
            ensure!(
                frame.pixels.len() == pixels * 3,
                "video frame {index} RGB byte count does not match its dimensions"
            );
            match size {
                None => size = Some((frame.width, frame.height)),
                Some(expected) => ensure!(
                    expected == (frame.width, frame.height),
                    "video frame {index} is {}x{}; frame 0 is {}x{}",
                    frame.width,
                    frame.height,
                    expected.0,
                    expected.1
                ),
            }
        }
        let indices = sample_frame_indices(meta, options.max_num_frames, options.stack_frames)?;
        let ImageConfig::MiniCpm(base) = &self.config else {
            bail!("video input requires the MiniCPM image configuration")
        };
        let mut config = base.clone();
        if let Some(max) = options.max_slice_nums {
            ensure!(max > 0, "zero max_slice_nums");
            config.max_slice_nums = max;
        }
        let mut packed = PackedVideo {
            frames: Vec::with_capacity(indices.len()),
        };
        for &index in &indices {
            packed
                .frames
                .push(mini_cpm_prepare_rgb(&self.spec, &frames[index], &config)?);
        }
        Ok(packed)
    }

    pub fn prepare_rgb(&self, image: &RgbImage) -> Result<PackedImage> {
        let count = checked_pixels(image.width, image.height)?;
        ensure!(
            image.pixels.len() == count * 3,
            "RGB byte count does not match dimensions"
        );
        match &self.config {
            ImageConfig::Qwen(config) => qwen_prepare_rgb(image, config),
            ImageConfig::MiniCpm(config) => mini_cpm_prepare_rgb(&self.spec, image, config),
        }
    }

    pub fn prepare_url(&self, url: &str) -> Result<PackedImage> {
        self.prepare_planned(self.plan_url(url)?)
    }

    /// Probes one MP4 data URL, samples its frames, and bounds them by the request token capacity.
    pub fn plan_video(
        &self,
        url: &str,
        options: VideoOptions,
        token_limit: usize,
    ) -> Result<PlannedVideo> {
        ensure!(
            options.stack_frames == 1,
            "stack_frames {} is not supported; first support requires stack_frames = 1",
            options.stack_frames
        );
        ensure!(options.max_num_frames > 0, "zero max_num_frames");
        ensure!(token_limit > 0, "zero video token capacity");
        let source = {
            let bytes = load_encoded_video(url)?;
            write_video_scratch(&bytes)?
        };
        let probed = probe_scratch_video(&source)?;
        self.plan_probed_video(source, probed, options, token_limit)
    }

    fn plan_probed_video(
        &self,
        source: ScratchVideo,
        probed: ProbedVideo,
        options: VideoOptions,
        token_limit: usize,
    ) -> Result<PlannedVideo> {
        let metadata = probed.metadata()?;
        let per_frame =
            self.frame_tokens(probed.width as usize, probed.height as usize, &options)?;
        let count = if metadata.duration > options.max_num_frames as f64 {
            ((metadata.duration / 0.1).floor() as usize).min(options.max_num_frames)
        } else {
            metadata.duration.ceil() as usize
        };
        let tokens = per_frame
            .checked_mul(count)
            .context("video token count overflow")?;
        ensure!(
            tokens <= token_limit,
            "video needs {tokens} tokens for {count} sampled frames; request capacity is {token_limit}"
        );
        let indices =
            sample_frame_indices(&metadata, options.max_num_frames, options.stack_frames)?;
        ensure!(
            indices.len() == count,
            "video sample count mismatch: planned {count}, got {}",
            indices.len()
        );
        Ok(PlannedVideo {
            source,
            probed,
            indices,
            options,
        })
    }

    /// Decodes the sampled frames of a planned video and packs them; runs after admission.
    pub fn prepare_planned_video(&self, planned: PlannedVideo) -> Result<PackedVideo> {
        let frames = decode_video_indices(&planned.source, &planned.probed, &planned.indices)?;
        self.pack_video_frames(&frames, &planned.options)
    }

    /// Expanded prompt tokens of one planned video: every sampled frame's visual unit.
    pub fn video_tokens(&self, video: &PlannedVideo) -> Result<usize> {
        let per = self.frame_tokens(
            video.probed.width as usize,
            video.probed.height as usize,
            &video.options,
        )?;
        per.checked_mul(video.indices.len())
            .context("video token count overflow")
    }

    fn frame_tokens(&self, width: usize, height: usize, options: &VideoOptions) -> Result<usize> {
        let vision = self
            .spec
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        let ImageConfig::MiniCpm(base) = &self.config else {
            bail!("video input requires the MiniCPM image configuration")
        };
        let mut config = base.clone();
        if let Some(max) = options.max_slice_nums {
            ensure!(max > 0, "zero max_slice_nums");
            config.max_slice_nums = max;
        }
        let (grids, rows, cols) =
            mini_cpm_grids(height, width, vision.patch as usize, config.max_slice_nums)?;
        visual_unit_tokens(vision, &grids, rows, cols, 0)
    }

    fn pack_video_frames(
        &self,
        frames: &[RgbImage],
        options: &VideoOptions,
    ) -> Result<PackedVideo> {
        let ImageConfig::MiniCpm(base) = &self.config else {
            bail!("video input requires the MiniCPM image configuration")
        };
        let mut config = base.clone();
        if let Some(max) = options.max_slice_nums {
            ensure!(max > 0, "zero max_slice_nums");
            config.max_slice_nums = max;
        }
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(frames.len());
        if workers <= 1 {
            let mut packed = PackedVideo {
                frames: Vec::with_capacity(frames.len()),
            };
            for frame in frames {
                packed
                    .frames
                    .push(mini_cpm_prepare_rgb(&self.spec, frame, &config)?);
            }
            return Ok(packed);
        }
        let mut results: Vec<Option<Result<PackedImage>>> =
            (0..frames.len()).map(|_| None).collect();
        let chunk = frames.len().div_ceil(workers);
        std::thread::scope(|scope| {
            for (frame_chunk, out_chunk) in frames.chunks(chunk).zip(results.chunks_mut(chunk)) {
                let spec = &self.spec;
                let cfg = &config;
                scope.spawn(move || {
                    for (frame, slot) in frame_chunk.iter().zip(out_chunk.iter_mut()) {
                        *slot = Some(mini_cpm_prepare_rgb(spec, frame, cfg));
                    }
                });
            }
        });
        let mut packed_frames = Vec::with_capacity(frames.len());
        for slot in results {
            packed_frames.push(slot.context("missing packed video frame")??);
        }
        Ok(PackedVideo {
            frames: packed_frames,
        })
    }

    pub fn plan_url(&self, url: &str) -> Result<PlannedImage> {
        let (bytes, mime) = load_encoded(url)?;
        let (width, height) = image_dimensions(&bytes, Some(&mime))?;
        match &self.config {
            ImageConfig::Qwen(config) => {
                let (height, width) = smart_resize(
                    height,
                    width,
                    config.size.shortest_edge,
                    config.size.longest_edge,
                )?;
                Ok(PlannedImage {
                    bytes,
                    mime,
                    grids: vec![ImageGrid {
                        t: 1,
                        h: (height / 16) as u32,
                        w: (width / 16) as u32,
                    }],
                    rows: 0,
                    cols: 0,
                })
            }
            ImageConfig::MiniCpm(config) => {
                let vision = self
                    .spec
                    .vision
                    .as_ref()
                    .context("vision configuration missing")?;
                let (grids, rows, cols) =
                    mini_cpm_grids(height, width, vision.patch as usize, config.max_slice_nums)?;
                Ok(PlannedImage {
                    bytes,
                    mime,
                    grids,
                    rows: rows as u32,
                    cols: cols as u32,
                })
            }
        }
    }

    pub fn prepare_planned(&self, image: PlannedImage) -> Result<PackedImage> {
        let packed = self.prepare_rgb(&decode_image(&image.bytes, Some(&image.mime))?)?;
        ensure!(
            packed.grids == image.grids && packed.rows == image.rows && packed.cols == image.cols,
            "decoded image grid differs from header"
        );
        Ok(packed)
    }

    pub fn image_tokens(&self, image: &PlannedImage, index: usize) -> Result<usize> {
        let vision = self
            .spec
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        match &self.config {
            ImageConfig::Qwen(_) => image.feature_rows(vision.merge),
            ImageConfig::MiniCpm(_) => {
                let thumb = *image.grids.first().context("image has no crops")?;
                let tag = self
                    .image_id
                    .as_ref()
                    .context("image-id tokens missing")?
                    .tag(index);
                let mut tokens = tag.len() + 2 + thumb.feature_rows(vision.merge)?;
                if image.rows > 0 && image.cols > 0 {
                    ensure!(
                        image.grids.len() == 1 + image.rows as usize * image.cols as usize,
                        "crop count does not match the slice grid"
                    );
                    let slice = *image
                        .grids
                        .get(1)
                        .context("sliced image lacks a slice crop")?;
                    let per_slice = slice.feature_rows(vision.merge)?;
                    tokens += image.rows as usize - 1;
                    tokens += image.rows as usize * image.cols as usize * (2 + per_slice);
                }
                Ok(tokens)
            }
        }
    }

    pub fn expanded_token_count(
        &self,
        ids: &[u32],
        images: &[PlannedImage],
        videos: &[PlannedVideo],
    ) -> Result<usize> {
        let vision = self
            .spec
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        let image_placeholders = ids.iter().filter(|&&id| id == vision.image_token).count();
        ensure!(
            image_placeholders == images.len(),
            "image placeholder count differs from supplied images"
        );
        let video_placeholders = ids.iter().filter(|&&id| id == vision.video_token).count();
        ensure!(
            video_placeholders == videos.len(),
            "video placeholder count differs from supplied videos"
        );
        let mut total = ids.len() - image_placeholders - video_placeholders;
        for (index, image) in images.iter().enumerate() {
            total = total
                .checked_add(self.image_tokens(image, index)?)
                .context("image token count overflow")?;
        }
        for video in videos {
            total = total
                .checked_add(self.video_tokens(video)?)
                .context("video token count overflow")?;
        }
        Ok(total)
    }

    pub fn expand(
        &self,
        ids: &[u32],
        images: Vec<PackedImage>,
        videos: Vec<PackedVideo>,
        capacity: usize,
    ) -> Result<(Vec<u32>, PreparedInput)> {
        let vision = self
            .spec
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        match &self.config {
            ImageConfig::Qwen(_) => expand_qwen(&self.spec, vision, ids, images, videos, capacity),
            ImageConfig::MiniCpm(_) => expand_mini_cpm(
                &self.spec,
                vision,
                self.image_id.as_ref().context("image-id tokens missing")?,
                ids,
                images,
                videos,
                capacity,
            ),
        }
    }
}

#[cfg(test)]
mod tests;
