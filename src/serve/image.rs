#[cfg(test)]
use crate::media::stderr_tail;
use crate::media::{ScratchFile, tool_output, tool_stdout};
use crate::model_spec::{Architecture, ModelSpec};
use crate::serve::detok::Shared;
use crate::vision_input::{ImageGrid, MultimodalInput};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::borrow::Cow;
use std::io::Cursor;
use std::path::Path;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const MAX_ENCODED_BYTES: usize = 64 * 1024 * 1024;
const MAX_DECODED_VIDEO_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_SOURCE_PIXELS: usize = 4 * 16_777_216;
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);
const DECODE_TIMEOUT: Duration = Duration::from_secs(600);
#[cfg(test)]
pub(super) static VIDEO_PROBE_TRAP_CALLS: AtomicU64 = AtomicU64::new(0);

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
        let mut tensors = crate::tensors::Tensors::default();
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

fn qwen_prepare_rgb(image: &RgbImage, config: &QwenConfig) -> Result<PackedImage> {
    let (height, width) = smart_resize(
        image.height,
        image.width,
        config.size.shortest_edge,
        config.size.longest_edge,
    )?;
    let resized = resize_bicubic(image, width, height);
    let gh = height / 16;
    let gw = width / 16;
    let group_rows = gh / 2;
    let group_cols = gw / 2;
    let lut: [f32; 256] = std::array::from_fn(|v| (v as f32 - 127.5) / 127.5);
    let patch_stride = 3 * 2 * 256;
    let group_row_stride = group_cols * 4 * patch_stride;
    let mut pixels = vec![0.0f32; width * height * 3 * 2];

    let fill_group_rows = |start_gy: usize, dst: &mut [f32]| {
        for (local_gy, row_out) in dst.chunks_exact_mut(group_row_stride).enumerate() {
            let group_y = start_gy + local_gy;
            for (group_x, gx_out) in row_out.chunks_exact_mut(4 * patch_stride).enumerate() {
                for merge_y in 0..2 {
                    for merge_x in 0..2 {
                        let m_idx = merge_y * 2 + merge_x;
                        let p_out = &mut gx_out[m_idx * patch_stride..(m_idx + 1) * patch_stride];
                        let (c0, rest) = p_out.split_at_mut(512);
                        let (c1, c2) = rest.split_at_mut(512);
                        let (r0, r1) = c0.split_at_mut(256);
                        let (g0, g1) = c1.split_at_mut(256);
                        let (b0, b1) = c2.split_at_mut(256);
                        let base_row = (group_y * 2 + merge_y) * 16;
                        let base_col = (group_x * 2 + merge_x) * 16;
                        for y in 0..16 {
                            let src_off = ((base_row + y) * width + base_col) * 3;
                            let src = &resized[src_off..src_off + 48];
                            let dst_off = y * 16;
                            for x in 0..16 {
                                r0[dst_off + x] = lut[usize::from(src[x * 3])];
                                g0[dst_off + x] = lut[usize::from(src[x * 3 + 1])];
                                b0[dst_off + x] = lut[usize::from(src[x * 3 + 2])];
                            }
                        }
                        r1.copy_from_slice(r0);
                        g1.copy_from_slice(g0);
                        b1.copy_from_slice(b0);
                    }
                }
            }
        }
    };

    let workers = if width * height >= 65_536 && group_rows >= 4 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(group_rows)
    } else {
        1
    };
    if workers <= 1 {
        fill_group_rows(0, &mut pixels);
    } else {
        let rows_per = group_rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (chunk_idx, dst_chunk) in pixels.chunks_mut(rows_per * group_row_stride).enumerate()
            {
                let start_gy = chunk_idx * rows_per;
                scope.spawn(move || fill_group_rows(start_gy, dst_chunk));
            }
        });
    }
    Ok(PackedImage {
        grids: vec![ImageGrid {
            t: 1,
            h: gh as u32,
            w: gw as u32,
        }],
        rows: 0,
        cols: 0,
        pixel_values: pixels,
    })
}

fn mini_cpm_prepare_rgb(
    spec: &ModelSpec,
    image: &RgbImage,
    config: &MiniCpmConfig,
) -> Result<PackedImage> {
    let vision = spec
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    let patch = vision.patch as usize;
    let (grids, rows, cols) =
        mini_cpm_grids(image.height, image.width, patch, config.max_slice_nums)?;
    let (source_h, source_w) = find_best_resize(
        image.height as f64,
        image.width as f64,
        SCALE_RESOLUTION,
        patch,
        rows == 0,
    );
    let source = resize_bicubic(image, source_w, source_h);
    let refine = if rows > 0 {
        let (refine_h, refine_w) = get_refine_size(
            image.height,
            image.width,
            rows,
            cols,
            SCALE_RESOLUTION,
            patch,
        )?;
        Some((
            resize_bicubic(image, refine_w, refine_h),
            refine_h,
            refine_w,
        ))
    } else {
        None
    };
    let mut crops = Vec::with_capacity(1 + rows * cols);
    crops.push(CropView {
        pixels: &source,
        stride_px: source_w,
        top: 0,
        left: 0,
        width: source_w,
        height: source_h,
    });
    if let Some((ref refine_pixels, refine_h, refine_w)) = refine {
        let patch_h = refine_h / rows;
        let patch_w = refine_w / cols;
        for row in 0..rows {
            for col in 0..cols {
                crops.push(CropView {
                    pixels: refine_pixels,
                    stride_px: refine_w,
                    top: row * patch_h,
                    left: col * patch_w,
                    width: patch_w,
                    height: patch_h,
                });
            }
        }
    }
    let patch_h = crops[0].height / patch;
    let patch_w = crops[0].width / patch;
    ensure!(
        crops[0].height == patch_h * patch && crops[0].width == patch_w * patch,
        "source resize is not patch aligned"
    );
    let pixel_values = pack_mini_cpm(&crops, patch, &config.image_mean, &config.image_std)?;
    Ok(PackedImage {
        grids,
        rows: rows as u32,
        cols: cols as u32,
        pixel_values,
    })
}

fn pack_mini_cpm(
    crops: &[CropView<'_>],
    patch: usize,
    mean: &[f32; 3],
    std: &[f32; 3],
) -> Result<Vec<f32>> {
    let total_patches: usize = crops.iter().try_fold(0usize, |total, crop| {
        let row = crop.height / patch;
        let col = crop.width / patch;
        total
            .checked_add(row.checked_mul(col).context("crop patch count overflow")?)
            .context("patch count overflow")
    })?;
    let row_stride = total_patches
        .checked_mul(patch)
        .context("packed row stride overflow")?;
    let channel_stride = row_stride
        .checked_mul(patch)
        .context("packed channel stride overflow")?;
    let total_elems = channel_stride
        .checked_mul(3)
        .context("packed element count overflow")?;
    let lut: [[f32; 256]; 3] = std::array::from_fn(|c| {
        std::array::from_fn(|v| ((v as f32) * (1.0 / 255.0) - mean[c]) / std[c])
    });
    let mut pixels = vec![0.0f32; total_elems];
    let (ch0, rest) = pixels.split_at_mut(channel_stride);
    let (ch1, ch2) = rest.split_at_mut(channel_stride);
    let mut patch_base = 0usize;
    for crop in crops {
        let cols = crop.width / patch;
        let rows = crop.height / patch;
        for py in 0..rows {
            let row_patch_base = patch_base + py * cols;
            for ky in 0..patch {
                let y = crop.top + py * patch + ky;
                let src_row_off = (y * crop.stride_px + crop.left) * 3;
                let src_row = &crop.pixels[src_row_off..src_row_off + crop.width * 3];
                let dst_base = ky * row_stride + row_patch_base * patch;
                let d0 = &mut ch0[dst_base..dst_base + crop.width];
                let d1 = &mut ch1[dst_base..dst_base + crop.width];
                let d2 = &mut ch2[dst_base..dst_base + crop.width];
                for (x, rgb) in src_row.as_chunks::<3>().0.iter().enumerate() {
                    d0[x] = lut[0][usize::from(rgb[0])];
                    d1[x] = lut[1][usize::from(rgb[1])];
                    d2[x] = lut[2][usize::from(rgb[2])];
                }
            }
        }
        patch_base += rows * cols;
    }
    Ok(pixels)
}

fn mini_cpm_grids(
    height: usize,
    width: usize,
    patch: usize,
    max_slice_nums: usize,
) -> Result<(Vec<ImageGrid>, usize, usize)> {
    checked_pixels(width, height)?;
    let sliced = get_sliced_grid(height, width, max_slice_nums, SCALE_RESOLUTION);
    let (source_h, source_w) = find_best_resize(
        height as f64,
        width as f64,
        SCALE_RESOLUTION,
        patch,
        sliced.is_none(),
    );
    let mut grids = vec![ImageGrid {
        t: 1,
        h: u32::try_from(source_h / patch).context("source grid overflows u32")?,
        w: u32::try_from(source_w / patch).context("source grid overflows u32")?,
    }];
    let (rows, cols) = sliced.unwrap_or((0, 0));
    if rows > 0 {
        let (refine_h, refine_w) =
            get_refine_size(height, width, rows, cols, SCALE_RESOLUTION, patch)?;
        let patch_h = refine_h / rows;
        let patch_w = refine_w / cols;
        ensure!(
            patch_h.is_multiple_of(patch) && patch_w.is_multiple_of(patch),
            "slice resize is not patch aligned"
        );
        let grid = ImageGrid {
            t: 1,
            h: u32::try_from(patch_h / patch).context("slice grid overflows u32")?,
            w: u32::try_from(patch_w / patch).context("slice grid overflows u32")?,
        };
        grids.extend(std::iter::repeat_n(grid, rows * cols));
    }
    Ok((grids, rows, cols))
}

fn ensure_divide(length: f64, divisor: usize) -> usize {
    let rounded = (length / divisor as f64).round_ties_even() as i64 * divisor as i64;
    rounded.max(divisor as i64) as usize
}

fn find_best_resize(
    height: f64,
    width: f64,
    scale_resolution: usize,
    patch_size: usize,
    allow_upscale: bool,
) -> (usize, usize) {
    let (mut height, mut width) = (height, width);
    if height * width > (scale_resolution * scale_resolution) as f64 || allow_upscale {
        let aspect_ratio = width / height;
        height = (scale_resolution as f64 / aspect_ratio.sqrt()).trunc();
        width = (height * aspect_ratio).trunc();
    }
    let align = patch_size * 4;
    (ensure_divide(height, align), ensure_divide(width, align))
}

fn get_refine_size(
    height: usize,
    width: usize,
    rows: usize,
    cols: usize,
    scale_resolution: usize,
    patch_size: usize,
) -> Result<(usize, usize)> {
    let refine_width = ensure_divide(width as f64, cols);
    let refine_height = ensure_divide(height as f64, rows);
    let (best_height, best_width) = find_best_resize(
        refine_height as f64 / rows as f64,
        refine_width as f64 / cols as f64,
        scale_resolution,
        patch_size,
        true,
    );
    Ok((best_height * rows, best_width * cols))
}

fn get_sliced_grid(
    height: usize,
    width: usize,
    max_slice_nums: usize,
    scale_resolution: usize,
) -> Option<(usize, usize)> {
    let log_ratio = (width as f64 / height as f64).ln();
    let ratio = (width * height) as f64 / (scale_resolution * scale_resolution) as f64;
    let multiple = (ratio.ceil() as usize).min(max_slice_nums);
    if multiple <= 1 {
        return None;
    }
    let mut best = (1usize, 1usize);
    let mut min_error = f64::INFINITY;
    for num_slices in [multiple.saturating_sub(1), multiple, multiple + 1] {
        if num_slices == 1 || num_slices > max_slice_nums {
            continue;
        }
        for num_rows in 1..=num_slices {
            if num_slices.is_multiple_of(num_rows) {
                let num_cols = num_slices / num_rows;
                let error = (log_ratio - (num_cols as f64 / num_rows as f64).ln()).abs();
                if error < min_error {
                    best = (num_rows, num_cols);
                    min_error = error;
                } else if error == min_error && num_rows > best.0 {
                    best = (num_rows, num_cols);
                }
            }
        }
    }
    Some(best)
}

struct VisualUnit<'a> {
    tag: &'a [u32],
    token: u32,
    modality: u8,
    unit: &'a PackedImage,
}

/// Expanded token count of one visual unit, start and end markers included.
fn visual_unit_tokens(
    vision: &crate::model_spec::VisionConfig,
    grids: &[ImageGrid],
    rows: usize,
    cols: usize,
    tag_len: usize,
) -> Result<usize> {
    let thumb = *grids.first().context("visual unit has no crops")?;
    let thumb_tokens = thumb.feature_rows(vision.merge)?;
    let mut len = tag_len
        .checked_add(2)
        .and_then(|n| n.checked_add(thumb_tokens))
        .context("visual token count overflow")?;
    if rows > 0 && cols > 0 {
        ensure!(
            grids.len() == 1 + rows * cols,
            "crop count does not match the slice grid"
        );
        let slice = *grids.get(1).context("sliced unit lacks a slice crop")?;
        let per_slice = slice.feature_rows(vision.merge)?;
        len = len
            .checked_add(rows - 1)
            .and_then(|n| n.checked_add(rows * cols * (2 + per_slice)))
            .context("visual token count overflow")?;
    } else {
        ensure!(grids.len() == 1, "unsliced unit carries slice crops");
    }
    Ok(len)
}

/// Emits one visual unit's placeholder block: tag, thumbnail run, then slice rows.
fn push_visual_unit(
    vision: &crate::model_spec::VisionConfig,
    markers: &crate::model_spec::MiniCpmVision,
    expanded: &mut Vec<u32>,
    modality_ids: &mut Vec<u8>,
    visual: VisualUnit<'_>,
    capacity: usize,
) -> Result<usize> {
    let unit = visual.unit;
    let thumb = *unit.grids.first().context("visual unit has no crops")?;
    let thumb_tokens = thumb.feature_rows(vision.merge)?;
    let slices = if unit.rows > 0 && unit.cols > 0 {
        let rows = unit.rows as usize;
        let cols = unit.cols as usize;
        ensure!(
            unit.grids.len() == 1 + rows * cols,
            "crop count does not match the slice grid"
        );
        let slice = *unit
            .grids
            .get(1)
            .context("sliced unit lacks a slice crop")?;
        Some((rows, cols, slice.feature_rows(vision.merge)?))
    } else {
        ensure!(unit.grids.len() == 1, "unsliced unit carries slice crops");
        None
    };
    let len = visual_unit_tokens(
        vision,
        &unit.grids,
        unit.rows as usize,
        unit.cols as usize,
        visual.tag.len(),
    )?;
    ensure!(
        expanded
            .len()
            .checked_add(len)
            .is_some_and(|n| n <= capacity),
        "visual tokens exceed request capacity"
    );
    expanded.extend_from_slice(visual.tag);
    modality_ids.extend(std::iter::repeat_n(0, visual.tag.len()));
    expanded.push(vision.start_token);
    modality_ids.push(0);
    expanded.extend(std::iter::repeat_n(visual.token, thumb_tokens));
    modality_ids.extend(std::iter::repeat_n(visual.modality, thumb_tokens));
    expanded.push(vision.end_token);
    modality_ids.push(0);
    if let Some((rows, cols, per_slice)) = slices {
        for row in 0..rows {
            if row > 0 {
                expanded.push(markers.newline_token);
                modality_ids.push(0);
            }
            for _ in 0..cols {
                expanded.push(markers.slice_start_token);
                modality_ids.push(0);
                expanded.extend(std::iter::repeat_n(visual.token, per_slice));
                modality_ids.extend(std::iter::repeat_n(visual.modality, per_slice));
                expanded.push(markers.slice_end_token);
                modality_ids.push(0);
            }
        }
    }
    Ok(len)
}

fn expand_qwen(
    spec: &ModelSpec,
    vision: &crate::model_spec::VisionConfig,
    ids: &[u32],
    images: Vec<PackedImage>,
    videos: Vec<PackedVideo>,
    capacity: usize,
) -> Result<(Vec<u32>, PreparedInput)> {
    ensure!(
        videos.is_empty(),
        "video input requires the MiniCPM image configuration"
    );
    let mut expanded = Vec::new();
    let mut prepared = PreparedInput {
        modality_ids: Vec::new(),
        pixel_values: Vec::new(),
        grids: Vec::new(),
    };
    let mut images = images.into_iter();
    for &id in ids {
        if id == vision.image_token {
            let image = images
                .next()
                .context("more image placeholders than supplied images")?;
            let grid = *image.grids.first().context("image has no crops")?;
            let features = grid.feature_rows(vision.merge)?;
            ensure!(
                expanded
                    .len()
                    .checked_add(features)
                    .is_some_and(|n| n <= capacity),
                "image tokens exceed request capacity"
            );
            expanded.extend(std::iter::repeat_n(id, features));
            prepared
                .modality_ids
                .extend(std::iter::repeat_n(1, features));
            prepared.grids.push(grid);
            prepared.pixel_values.extend(image.pixel_values);
        } else {
            ensure!(expanded.len() < capacity, "prompt exceeds request capacity");
            expanded.push(id);
            prepared.modality_ids.push(0);
        }
    }
    ensure!(
        images.next().is_none(),
        "image has no placeholder in rendered prompt"
    );
    prepared.input(&expanded).validate(spec, capacity)?;
    Ok((expanded, prepared))
}

fn expand_mini_cpm(
    spec: &ModelSpec,
    vision: &crate::model_spec::VisionConfig,
    image_id: &ImageId,
    ids: &[u32],
    images: Vec<PackedImage>,
    videos: Vec<PackedVideo>,
    capacity: usize,
) -> Result<(Vec<u32>, PreparedInput)> {
    let markers = vision
        .minicpm
        .as_ref()
        .context("MiniCPM vision configuration missing")?;
    let mut expanded = Vec::new();
    let mut prepared = PreparedInput {
        modality_ids: Vec::new(),
        pixel_values: Vec::new(),
        grids: Vec::new(),
    };
    let mut packed: Vec<Vec<f32>> = Vec::new();
    let mut packed_patches: Vec<usize> = Vec::new();
    let mut images = images.into_iter();
    let mut videos = videos.into_iter();
    let mut index = 0usize;
    for &id in ids {
        if id == vision.video_token {
            let video = videos
                .next()
                .context("more video placeholders than supplied videos")?;
            ensure!(!video.frames.is_empty(), "video has no frames");
            for frame in &video.frames {
                push_visual_unit(
                    vision,
                    markers,
                    &mut expanded,
                    &mut prepared.modality_ids,
                    VisualUnit {
                        tag: &[],
                        token: id,
                        modality: 2,
                        unit: frame,
                    },
                    capacity,
                )?;
            }
            for frame in &video.frames {
                packed_patches.push(frame.grids.iter().try_fold(0usize, |total, grid| {
                    total
                        .checked_add(grid.patch_rows()?)
                        .context("patch count overflow")
                })?);
            }
            prepared.grids.extend(
                video
                    .frames
                    .iter()
                    .flat_map(|frame| frame.grids.iter().copied()),
            );
            for frame in video.frames {
                packed.push(frame.pixel_values);
            }
        } else if id == vision.image_token {
            let image = images
                .next()
                .context("more image placeholders than supplied images")?;
            let tag = image_id.tag(index);
            index += 1;
            push_visual_unit(
                vision,
                markers,
                &mut expanded,
                &mut prepared.modality_ids,
                VisualUnit {
                    tag: &tag,
                    token: id,
                    modality: 1,
                    unit: &image,
                },
                capacity,
            )?;
            packed_patches.push(image.grids.iter().try_fold(0usize, |total, grid| {
                total
                    .checked_add(grid.patch_rows()?)
                    .context("patch count overflow")
            })?);
            prepared.grids.extend(image.grids);
            packed.push(image.pixel_values);
        } else {
            ensure!(expanded.len() < capacity, "prompt exceeds request capacity");
            expanded.push(id);
            prepared.modality_ids.push(0);
        }
    }
    ensure!(
        images.next().is_none(),
        "image has no placeholder in rendered prompt"
    );
    ensure!(
        videos.next().is_none(),
        "video has no placeholder in rendered prompt"
    );
    prepared.pixel_values = interleave_mini_cpm(&packed, &packed_patches, vision.patch as usize)?;
    prepared.input(&expanded).validate(spec, capacity)?;
    Ok((expanded, prepared))
}

fn interleave_mini_cpm(vectors: &[Vec<f32>], patches: &[usize], patch: usize) -> Result<Vec<f32>> {
    let total = patches.iter().try_fold(0usize, |total, &count| {
        total.checked_add(count).context("patch count overflow")
    })?;
    let expected = 3usize
        .checked_mul(patch)
        .and_then(|n| n.checked_mul(total))
        .and_then(|n| n.checked_mul(patch))
        .context("pixel count overflow")?;
    for (vector, &count) in vectors.iter().zip(patches) {
        ensure!(
            vector.len() == 3 * patch * count * patch,
            "image pixel count does not match its crops"
        );
    }
    let mut pixels = Vec::with_capacity(expected);
    for channel in 0..3 {
        for ky in 0..patch {
            for (vector, &count) in vectors.iter().zip(patches) {
                let row = count * patch;
                let start = (channel * patch + ky) * row;
                pixels.extend_from_slice(&vector[start..start + row]);
            }
        }
    }
    Ok(pixels)
}

fn checked_pixels(width: usize, height: usize) -> Result<usize> {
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

pub fn smart_resize(
    height: usize,
    width: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    checked_pixels(width, height)?;
    ensure!(
        height.max(width) as f64 / height.min(width) as f64 <= 200.0,
        "image aspect ratio exceeds 200"
    );
    ensure!(
        min_pixels > 0 && min_pixels <= max_pixels && max_pixels <= 16_777_216,
        "invalid image pixel budget"
    );
    let (h, w) = (height as f64, width as f64);
    let mut out_h = (h / 32.0).round_ties_even() as usize * 32;
    let mut out_w = (w / 32.0).round_ties_even() as usize * 32;
    if out_h * out_w > max_pixels {
        let beta = (h * w / max_pixels as f64).sqrt();
        out_h = ((h / beta / 32.0).floor() as usize * 32).max(32);
        out_w = ((w / beta / 32.0).floor() as usize * 32).max(32);
    } else if out_h * out_w < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        out_h = (h * beta / 32.0).ceil() as usize * 32;
        out_w = (w * beta / 32.0).ceil() as usize * 32;
    }
    ensure!(
        out_h > 0 && out_w > 0 && out_h * out_w <= max_pixels,
        "resized image exceeds pixel budget"
    );
    Ok((out_h, out_w))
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

struct WeightTable {
    spans: Vec<(usize, usize, usize)>,
    values: Vec<f64>,
}

struct FixedWeightTable {
    spans: Vec<(usize, usize, usize)>,
    values: Vec<i32>,
}

/// Normalised separable weights flattened into one buffer + `(first, offset, len)` spans.
fn coefficients_flat(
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
fn resize_bicubic(image: &RgbImage, width: usize, height: usize) -> Vec<u8> {
    resize_separable(image, width, height, (cubic, 2.0))
}

/// Lanczos-3 `sinc(x) sinc(x / 3)` for `|x| < 3`, else 0.
fn lanczos(x: f64) -> f64 {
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
fn resize_separable(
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

fn load_encoded(url: &str) -> Result<(Vec<u8>, String)> {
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

fn load_encoded_video(url: &str) -> Result<Vec<u8>> {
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

fn write_video_scratch(bytes: &[u8]) -> Result<ScratchVideo> {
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

fn probe_scratch_video(source: &ScratchVideo) -> Result<ProbedVideo> {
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
fn probe_video(bytes: &[u8]) -> Result<(ScratchVideo, ProbedVideo)> {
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
fn decode_video_indices(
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

struct FrameOutput {
    width: usize,
    height: usize,
    frame_bytes: usize,
    destinations: Vec<Vec<usize>>,
    frames: Vec<RgbImage>,
    received: usize,
}

impl FrameOutput {
    fn new(probed: &ProbedVideo, indices: &[usize], unique: &[usize]) -> Result<Self> {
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

    fn push(&mut self, mut bytes: &[u8]) -> Result<()> {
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

    fn finish(self) -> Result<Vec<RgbImage>> {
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
    fn rgb_owned_bytes(&self) -> usize {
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

type ScratchVideo = ScratchFile;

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
struct ProbedVideo {
    width: u32,
    height: u32,
    numerator: u64,
    denominator: u64,
    frames: usize,
}

impl ProbedVideo {
    fn frame_bytes(&self) -> Result<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .context("video frame byte count overflow")
    }

    fn metadata(&self) -> Result<VideoMetadata> {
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

fn parse_probe(bytes: &[u8]) -> Result<ProbedVideo> {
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
fn video_duration(frames: usize, numerator: u64, denominator: u64) -> f64 {
    (frames as u128 * denominator as u128) as f64 / numerator as f64
}

enum ImageFormat {
    Png,
    Jpeg,
}

fn image_format(bytes: &[u8], mime: Option<&str>) -> Result<ImageFormat> {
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

fn image_dimensions(bytes: &[u8], mime: Option<&str>) -> Result<(usize, usize)> {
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

#[cfg(test)]
#[path = "image_decode_image_rgba_tests.rs"]
mod decode_image_rgba_tests;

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

#[cfg(test)]
#[path = "image_tests.rs"]
mod tests;
