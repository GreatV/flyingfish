#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::generate;
use super::{
    AUDIO_CHANNELS, AUDIO_LATENTS_PER_SECOND, AUDIO_TAG, FPS, H3Spec, KEYFRAME_ENCODE_SEED,
    KEYFRAME_NOISE_AUG, MAX_GRID_POINTS, MAX_SECONDS, MIN_SECONDS, MODALITIES, ROPE_FRAME_RESCALE,
    ROPE_FRAMES_PER_LATENT, ROPE_SPATIAL_SCALE, STREAM_ANCHOR_NOISE, STREAM_AUDIO_ROWS,
    STREAM_POSTERIOR_EPS, STREAM_VIDEO_NOISE, TEXT_TAG, VAE_CLIP_FRAMES, VAE_CLIP_LATENTS,
    VAE_SPATIAL_RATIO, VAE_TILE, VAE_TILE_MIN_OVERLAP, VIDEO_TAG, VaeSpec, mix_temb, vae_tiles,
};
use anyhow::{Context, Result, bail, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeTiles {
    pub height: usize,
    pub width: usize,
    pub rows: (Vec<usize>, Vec<usize>),
    pub cols: (Vec<usize>, Vec<usize>),
}

impl VaeTiles {
    /// The released tiling (`VAE_TILE` px tiles, at least `VAE_TILE_MIN_OVERLAP` px overlap).
    pub fn released(spec: &VaeSpec, height: usize, width: usize) -> Result<Self> {
        let (tile_height, row_starts, row_overlaps) =
            vae_tiles(height, VAE_TILE, VAE_TILE_MIN_OVERLAP, spec.spatial_ratio)?;
        let (tile_width, col_starts, col_overlaps) =
            vae_tiles(width, VAE_TILE, VAE_TILE_MIN_OVERLAP, spec.spatial_ratio)?;
        Ok(Self {
            height: tile_height,
            width: tile_width,
            rows: (row_starts, row_overlaps),
            cols: (col_starts, col_overlaps),
        })
    }

    /// One tile over the whole frame (tiling off).
    pub fn whole(height: usize, width: usize) -> Self {
        Self {
            height,
            width,
            rows: (vec![0], Vec::new()),
            cols: (vec![0], Vec::new()),
        }
    }

    pub fn count(&self) -> usize {
        self.rows.0.len() * self.cols.0.len()
    }
}

/// Temporal decode plan of `latent_frames` latent frames: the latent tail repeated `pad` times, `chunks` decoded
/// chunks of `chunk_latents() + overlap_latents()` latent frames starting every `chunk_latents()`, and the output
/// frame count after the pad frames are cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub latent_frames: usize,
    pub pad: usize,
    pub chunks: usize,
    pub frames: usize,
}

impl DecodePlan {
    pub fn new(spec: &VaeSpec, latent_frames: usize) -> Result<Self> {
        let chunk = spec.chunk_latents();
        ensure!(latent_frames > 0, "empty latent video");
        let tokens = latent_frames + spec.token_drop;
        let pad = (chunk - tokens % chunk) % chunk;
        let chunks = (tokens + pad) / chunk - usize::from(spec.token_drop > 0);
        ensure!(
            chunks > 0,
            "{latent_frames} latent frames give no decode chunk"
        );
        let kept = chunk * spec.temporal_ratio - spec.frame_pre_padding();
        let tail = (chunk + spec.overlap_latents()) * spec.temporal_ratio
            - chunk * spec.temporal_ratio
            - spec.frame_pre_padding();
        let intra_tail = spec.clip_length % spec.temporal_ratio;
        let pad_frames: usize = (0..pad)
            .map(|k| {
                if intra_tail != 0 && (latent_frames + k).is_multiple_of(chunk) {
                    intra_tail
                } else {
                    spec.temporal_ratio
                }
            })
            .sum();
        let frames = (chunks * kept + if spec.token_drop > 0 { tail } else { 0 })
            .checked_sub(pad_frames)
            .context("pad frames exceed the decoded frames")?;
        Ok(Self {
            latent_frames,
            pad,
            chunks,
            frames,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub height: usize,
    pub width: usize,
    /// Frame count of the form `17 n + 5`.
    pub frames: usize,
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    /// Audio latents per channel.
    pub audio_latents: usize,
}

impl Geometry {
    /// Frames align to `17 n + 5`; H3 admits 5–15 seconds, HyperFlow up to 362 frames, at 24 fps.
    pub fn resolve(spec: &H3Spec, height: usize, width: usize, frames: usize) -> Result<Self> {
        let multiple = VAE_SPATIAL_RATIO * spec.patch[2];
        ensure!(
            height > 0
                && width > 0
                && height.is_multiple_of(multiple)
                && width.is_multiple_of(multiple),
            "canvas {height}x{width} is not a positive multiple of {multiple}"
        );
        ensure!(frames > 0, "frame count must be positive");
        let frames = frames
            .checked_add(
                (VAE_CLIP_LATENTS + VAE_CLIP_FRAMES - frames % VAE_CLIP_FRAMES) % VAE_CLIP_FRAMES,
            )
            .context("aligned video frame count overflow")?;
        let seconds = frames as f64 / f64::from(FPS);
        let maximum = if spec.is_hyperflow()? {
            MAX_SECONDS + 2.0 / f64::from(FPS)
        } else {
            MAX_SECONDS
        };
        ensure!(
            (MIN_SECONDS..=maximum).contains(&seconds),
            "aligned frame count {frames} is {seconds} s, outside [{MIN_SECONDS}, {maximum}]"
        );
        Ok(Self {
            height,
            width,
            frames,
            latent_frames: (frames - VAE_CLIP_LATENTS) / VAE_CLIP_FRAMES * VAE_CLIP_LATENTS + 2,
            latent_height: height / VAE_SPATIAL_RATIO,
            latent_width: width / VAE_SPATIAL_RATIO,
            audio_latents: (frames as f64 / f64::from(FPS) * AUDIO_LATENTS_PER_SECOND)
                .round_ties_even() as usize,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyframeAnchor {
    First,
    Last,
}

/// `[text | keyframe conditions | audio | video]` rows of one request.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedLayout {
    /// `[rows, 3]` `(t, h, w)` rotary coordinates.
    pub position_ids: Vec<[f64; 3]>,
    pub token_tags: Vec<u8>,
    /// Sequence rows of the video stream, conditioning rows first.
    pub video_indices: Vec<u32>,
    /// Sequence rows of the audio stream, channel-major.
    pub audio_indices: Vec<u32>,
    pub text_indices: Vec<u32>,
    pub condition_video_rows: usize,
}

impl PackedLayout {
    pub fn build(
        spec: &H3Spec,
        geometry: &Geometry,
        text_tags: &[u8],
        anchors: &[KeyframeAnchor],
    ) -> Result<Self> {
        ensure!(
            text_tags
                .iter()
                .all(|&tag| tag == TEXT_TAG || tag == VIDEO_TAG),
            "text rows carry a tag other than text or video"
        );
        let (patch_h, patch_w) = (spec.patch[1], spec.patch[2]);
        ensure!(
            geometry.latent_height.is_multiple_of(patch_h)
                && geometry.latent_width.is_multiple_of(patch_w),
            "latent canvas is not divisible by the patch"
        );
        let grid_h = geometry.latent_height / patch_h;
        let grid_w = geometry.latent_width / patch_w;
        let frame_rows = grid_h * grid_w;
        let text = text_tags.len();
        let condition = anchors.len() * frame_rows;
        let audio_rows = geometry.audio_latents * AUDIO_CHANNELS;
        let condition_start = text;
        let audio_start = condition_start + condition;
        let video_start = audio_start + audio_rows;
        let rows = video_start + geometry.latent_frames * frame_rows;
        u32::try_from(rows).context("packed sequence exceeds u32 rows")?;

        let sqrt_area = ((geometry.latent_height * geometry.latent_width) as f64).sqrt();
        let height_grid = spatial_grid(geometry.latent_height, patch_h, sqrt_area);
        let width_grid = spatial_grid(geometry.latent_width, patch_w, sqrt_area);
        let frame_grid: Vec<[f64; 2]> = height_grid
            .iter()
            .flat_map(|&h| width_grid.iter().map(move |&w| [h, w]))
            .collect();
        let origin = text as f64;
        let spans: Vec<f64> = (0..geometry.latent_frames)
            .map(|i| ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[i % ROPE_FRAMES_PER_LATENT.len()])
            .collect();

        let mut position_ids = vec![[0.0f64; 3]; rows];
        for (row, position) in position_ids.iter_mut().take(text).enumerate() {
            position[0] = row as f64;
        }
        for (index, anchor) in anchors.iter().enumerate() {
            let time = match anchor {
                KeyframeAnchor::First => origin,
                KeyframeAnchor::Last => origin + pairwise_sum(&spans) - ROPE_FRAME_RESCALE,
            };
            let start = condition_start + index * frame_rows;
            for (position, &[h, w]) in position_ids[start..start + frame_rows]
                .iter_mut()
                .zip(&frame_grid)
            {
                *position = [time, h, w];
            }
        }
        let (first_w, last_w) = (width_grid[0], width_grid[width_grid.len() - 1]);
        for (offset, position) in position_ids[audio_start..video_start]
            .iter_mut()
            .enumerate()
        {
            let latent = offset % geometry.audio_latents;
            let w = if offset < geometry.audio_latents {
                first_w
            } else {
                last_w
            };
            *position = [origin + latent as f64, 0.0, w];
        }
        let mut elapsed = 0.0f64;
        for (frame, span) in spans.iter().enumerate() {
            let start = video_start + frame * frame_rows;
            for (position, &[h, w]) in position_ids[start..start + frame_rows]
                .iter_mut()
                .zip(&frame_grid)
            {
                *position = [origin + elapsed, h, w];
            }
            elapsed += span;
        }

        let mut token_tags = text_tags.to_vec();
        token_tags.extend(std::iter::repeat_n(VIDEO_TAG, condition));
        token_tags.extend(std::iter::repeat_n(AUDIO_TAG, audio_rows));
        token_tags.extend(std::iter::repeat_n(VIDEO_TAG, rows - video_start));
        let range = |a: usize, b: usize| (a as u32..b as u32).collect::<Vec<_>>();
        let mut video_indices = range(condition_start, audio_start);
        video_indices.extend(range(video_start, rows));
        Ok(Self {
            position_ids,
            token_tags,
            video_indices,
            audio_indices: range(audio_start, video_start),
            text_indices: range(0, text),
            condition_video_rows: condition,
        })
    }

    pub fn rows(&self) -> usize {
        self.token_tags.len()
    }
}

/// `dim / patch` coordinates `(i * step + left) * 32`, `step = (left + ratio - left) / count`, `ratio = dim / sqrt_area`.
pub(super) fn spatial_grid(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let left = (1.0 - ratio) / 2.0;
    let count = dim / patch;
    let step = (left + ratio - left) / count as f64;
    (0..count)
        .map(|i| (i as f64 * step + left) * ROPE_SPATIAL_SCALE)
        .collect()
}

/// Pairwise f64 sum: sequential below 8 values, 8 interleaved accumulators up to 128, halves split at a multiple of 8.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        values.iter().fold(0.0, |sum, &v| sum + v)
    } else if n <= 128 {
        let mut lanes = [0.0f64; 8];
        lanes.copy_from_slice(&values[..8]);
        let blocked = n - n % 8;
        for chunk in values[8..blocked].as_chunks::<8>().0 {
            for (lane, &v) in lanes.iter_mut().zip(chunk) {
                *lane += v;
            }
        }
        let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for &v in &values[blocked..] {
            sum += v;
        }
        sum
    } else {
        let half = n / 2 - (n / 2) % 8;
        pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
    }
}

/// Rectified-flow grid: `linspace(1, 0, points)` through `s * x / (1 + (s - 1) * x)` in f32, consecutive duplicates
/// collapsed; one model evaluation at `t = 1 - sigma` per sigma except the terminal 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
}

impl Schedule {
    pub fn new(grid_points: usize, shift: f64) -> Result<Self> {
        ensure!(
            (2..=MAX_GRID_POINTS).contains(&grid_points),
            "sigma grid of {grid_points} points outside [2, {MAX_GRID_POINTS}]"
        );
        ensure!(
            shift.is_finite() && shift > 0.0,
            "shift must be finite and positive"
        );
        let step = (0.0f32 - 1.0f32) / (grid_points - 1) as f32;
        let half = grid_points / 2;
        let (scale, slope) = (shift as f32, (shift - 1.0) as f32);
        let mut sigmas: Vec<f32> = Vec::with_capacity(grid_points);
        for i in 0..grid_points {
            let base = if i < half {
                1.0f32 + step * i as f32
            } else {
                0.0f32 - step * (grid_points - i - 1) as f32
            };
            let sigma = scale * base / (slope * base + 1.0f32);
            if sigmas.last() != Some(&sigma) {
                sigmas.push(sigma);
            }
        }
        let timesteps = sigmas[..sigmas.len() - 1]
            .iter()
            .map(|&sigma| 1.0f32 - sigma)
            .collect();
        Ok(Self { sigmas, timesteps })
    }
}

/// One HyperFlow evaluation: `t = 1 - sigma_i`, `r = 1 - sigma_{i+1}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowStep {
    pub video_t: f32,
    pub video_r: f32,
    pub audio_t: f32,
    pub audio_r: f32,
    pub keyframe_t: f32,
    pub keyframe_r: f32,
    pub reference_t: f32,
    pub reference_r: f32,
}

/// 4, 6 or 8 steps. Raw decimals cast f64 to f32, then video shift 12 and audio shift 3 in f32.
pub(crate) fn hyperflow_schedules(steps: usize) -> Result<(Schedule, Schedule)> {
    let raw: &[f64] = match steps {
        4 => &[1.0, 0.681872, 0.205019, 0.036496, 0.0],
        6 => &[1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0],
        8 => &[
            1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0,
        ],
        _ => bail!("HyperFlow step count {steps} is not 4, 6 or 8"),
    };
    let schedule = |shift| {
        let sigmas = shifted_sigmas(raw, shift);
        let timesteps = sigmas[..steps].iter().map(|&sigma| 1.0 - sigma).collect();
        Schedule { sigmas, timesteps }
    };
    Ok((schedule(12.0), schedule(3.0)))
}

/// 4, 6 or 8 exact shifted grids, including each step's endpoint.
pub fn hyperflow_steps(steps: usize) -> Result<Vec<FlowStep>> {
    let (video, audio) = hyperflow_schedules(steps)?;
    let key = KEYFRAME_NOISE_AUG as f32;
    let mut out = Vec::with_capacity(steps);
    for index in 0..steps {
        out.push(FlowStep {
            video_t: video.timesteps[index],
            video_r: 1.0 - video.sigmas[index + 1],
            audio_t: audio.timesteps[index],
            audio_r: 1.0 - audio.sigmas[index + 1],
            keyframe_t: key,
            keyframe_r: key,
            reference_t: 1.0,
            reference_r: 1.0,
        });
    }
    Ok(out)
}

fn shifted_sigmas(raw: &[f64], shift: f32) -> Vec<f32> {
    raw.iter()
        .map(|&base| {
            let base = base as f32;
            shift * base / ((shift - 1.0) * base + 1.0)
        })
        .collect()
}

/// Distinct timesteps of one evaluation, ascending, and the index of every sequence row into them.
/// `endpoints` is parallel to `timesteps` for a HyperFlow `(t, r)` pair, and empty for one time.
#[derive(Clone, Debug, PartialEq)]
pub struct RowTimesteps {
    pub timesteps: Vec<f32>,
    pub endpoints: Vec<f32>,
    pub indices: Vec<u32>,
}

impl RowTimesteps {
    /// Text and generated video rows at `video`, generated audio rows at `audio`, conditioning video rows at
    /// `max(video, 0.999)`.
    pub fn build(layout: &PackedLayout, video: f32, audio: f32) -> Self {
        let mut rows = vec![video; layout.rows()];
        let condition = (video as f64).max(KEYFRAME_NOISE_AUG) as f32;
        for &row in &layout.video_indices[..layout.condition_video_rows] {
            rows[row as usize] = condition;
        }
        for &row in &layout.audio_indices {
            rows[row as usize] = audio;
        }
        let mut timesteps = rows.clone();
        timesteps.sort_by(f32::total_cmp);
        timesteps.dedup();
        let indices = rows
            .iter()
            .map(|t| timesteps.partition_point(|v| v < t) as u32)
            .collect();
        Self {
            timesteps,
            endpoints: Vec::new(),
            indices,
        }
    }

    /// Distinct `(t, r)` pairs, sorted by `t` then `r`.
    /// Text and generated video rows take the video pair. Generated audio rows take the audio pair.
    /// Conditioning video rows take the keyframe pair.
    pub fn hyperflow(layout: &PackedLayout, step: &FlowStep) -> Self {
        let mut pairs = vec![(step.video_t, step.video_r); layout.rows()];
        for &row in &layout.video_indices[..layout.condition_video_rows] {
            pairs[row as usize] = (step.keyframe_t, step.keyframe_r);
        }
        for &row in &layout.audio_indices {
            pairs[row as usize] = (step.audio_t, step.audio_r);
        }
        let mut unique = pairs.clone();
        unique.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        unique.dedup();
        let indices = pairs
            .iter()
            .map(|pair| {
                unique.partition_point(|v| {
                    v.0.total_cmp(&pair.0).then(v.1.total_cmp(&pair.1)).is_lt()
                }) as u32
            })
            .collect();
        Self {
            timesteps: unique.iter().map(|pair| pair.0).collect(),
            endpoints: unique.iter().map(|pair| pair.1).collect(),
            indices,
        }
    }

    pub fn adaln_indices(&self, layout: &PackedLayout) -> Vec<u32> {
        self.indices
            .iter()
            .zip(&layout.token_tags)
            .map(|(&index, &tag)| index * MODALITIES + u32::from(tag))
            .collect()
    }
}

/// One `RowTimesteps` per model evaluation; both grids must keep the same length after collapsing.
pub fn row_timestep_plan(
    layout: &PackedLayout,
    video: &Schedule,
    audio: &Schedule,
) -> Result<Vec<RowTimesteps>> {
    ensure!(
        video.timesteps.len() == audio.timesteps.len(),
        "video and audio grids collapse to {} and {} evaluations",
        video.timesteps.len(),
        audio.timesteps.len()
    );
    Ok(video
        .timesteps
        .iter()
        .zip(&audio.timesteps)
        .map(|(&v, &a)| RowTimesteps::build(layout, v, a))
        .collect())
}

/// Low-rank adapter: `rank` and the output scale `alpha / rank`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoraAdapter {
    pub rank: usize,
    pub scale: f32,
}

/// Every `(timestep, tag)` AdaLN pair addressed by any evaluation of a request, with per-evaluation row maps.
#[derive(Clone, Debug, PartialEq)]
pub struct AdalnPlan {
    /// Distinct timesteps over all evaluations, ascending. HyperFlow stores `t` here.
    pub timesteps: Vec<f32>,
    /// Endpoint `r` parallel to `timesteps`. Empty for a single-time plan.
    pub endpoints: Vec<f32>,
    /// `(index into timesteps, tag)` in ascending order.
    pub pairs: Vec<(u32, u8)>,
    /// Per evaluation, the pair of every sequence row.
    pub row_pairs: Vec<Vec<u32>>,
    /// Per evaluation, the index into `timesteps` of every sequence row.
    pub row_timesteps: Vec<Vec<u32>>,
}

impl AdalnPlan {
    pub fn build(layout: &PackedLayout, plan: &[RowTimesteps]) -> Result<Self> {
        Self::from_tags(&layout.token_tags, plan)
    }

    /// `(timestep, tag)` pairs addressed by `token_tags` over every evaluation in `plan`.
    /// A plan whose rows carry `endpoints` keys each row by `(t, r)`.
    pub fn from_tags(token_tags: &[u8], plan: &[RowTimesteps]) -> Result<Self> {
        if plan.iter().any(|step| !step.endpoints.is_empty()) {
            let (timesteps, endpoints, row_timesteps) = endpoint_rows(plan)?;
            return Ok(plan_from_rows(
                token_tags,
                timesteps,
                endpoints,
                row_timesteps,
            ));
        }
        let mut timesteps: Vec<f32> = plan
            .iter()
            .flat_map(|step| step.timesteps.clone())
            .collect();
        timesteps.sort_by(f32::total_cmp);
        timesteps.dedup();
        let global = |t: f32| timesteps.partition_point(|&v| v < t) as u32;
        let row_timesteps: Vec<Vec<u32>> = plan
            .iter()
            .map(|step| {
                let map: Vec<u32> = step.timesteps.iter().map(|&t| global(t)).collect();
                step.indices.iter().map(|&i| map[i as usize]).collect()
            })
            .collect();
        Ok(plan_from_rows(
            token_tags,
            timesteps,
            Vec::new(),
            row_timesteps,
        ))
    }
}

fn plan_from_rows(
    token_tags: &[u8],
    timesteps: Vec<f32>,
    endpoints: Vec<f32>,
    row_timesteps: Vec<Vec<u32>>,
) -> AdalnPlan {
    let mut pairs: Vec<(u32, u8)> = row_timesteps
        .iter()
        .flat_map(|rows| rows.iter().zip(token_tags).map(|(&t, &tag)| (t, tag)))
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    let row_pairs = row_timesteps
        .iter()
        .map(|rows| {
            rows.iter()
                .zip(token_tags)
                .map(|(&t, &tag)| pairs.partition_point(|&p| p < (t, tag)) as u32)
                .collect()
        })
        .collect();
    AdalnPlan {
        timesteps,
        endpoints,
        pairs,
        row_pairs,
        row_timesteps,
    }
}

/// Sorted distinct modality tags the plan's pairs address; one AdaLN weight block is read per tag.
pub fn adaln_tags(pairs: &[(u32, u8)]) -> Vec<u8> {
    let mut tags: Vec<u8> = pairs.iter().map(|&(_, tag)| tag).collect();
    tags.sort_unstable();
    tags.dedup();
    tags
}

/// Compact block index of `tag` among the plan's `tags`, erroring by name.
pub fn adaln_block(tags: &[u8], tag: u8) -> Result<usize> {
    tags.iter()
        .position(|&candidate| candidate == tag)
        .with_context(|| format!("adaln tag {tag} outside the plan's tag set"))
}

/// Flat element offset of pair `(t, tag)`'s `width` block in the compact table `[timesteps, tags.len() * width]`.
pub fn adaln_pair_offset(tags: &[u8], width: usize, t: u32, tag: u8) -> Result<usize> {
    Ok((t as usize * tags.len() + adaln_block(tags, tag)?) * width)
}

type EndpointRows = (Vec<f32>, Vec<f32>, Vec<Vec<u32>>);

fn endpoint_rows(plan: &[RowTimesteps]) -> Result<EndpointRows> {
    for step in plan {
        ensure!(
            step.endpoints.len() == step.timesteps.len(),
            "HyperFlow endpoints differ from its timesteps"
        );
    }
    let mut keys: Vec<(f32, f32)> = plan
        .iter()
        .flat_map(|step| {
            step.timesteps
                .iter()
                .copied()
                .zip(step.endpoints.iter().copied())
        })
        .collect();
    keys.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    keys.dedup();
    let global = |t: f32, r: f32| {
        keys.partition_point(|v| v.0.total_cmp(&t).then(v.1.total_cmp(&r)).is_lt()) as u32
    };
    let row_timesteps = plan
        .iter()
        .map(|step| {
            let map: Vec<u32> = step
                .timesteps
                .iter()
                .zip(&step.endpoints)
                .map(|(&t, &r)| global(t, r))
                .collect();
            step.indices.iter().map(|&i| map[i as usize]).collect()
        })
        .collect();
    Ok((
        keys.iter().map(|pair| pair.0).collect(),
        keys.iter().map(|pair| pair.1).collect(),
        row_timesteps,
    ))
}

/// The F32 time-embedder tensors (`time_embedder.linear_1/2`) the AdaLN input is computed from.
pub struct AdalnTimeEmbedder {
    pub linear_1_weight: Vec<f32>,
    pub linear_1_bias: Vec<f32>,
    pub linear_2_weight: Vec<f32>,
    pub linear_2_bias: Vec<f32>,
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// f32 `time_embedder(time_proj(t))`, `[timesteps, time_dim]`, before the AdaLN SiLU.
/// Sinusoid `[cos(t f_i), sin(t f_i)]`, `f_i = exp(-ln(10000) * i / half)` in f32; the two F32 linears accumulate in
/// f64 and round once.
fn time_embed(spec: &H3Spec, time: &AdalnTimeEmbedder, timesteps: &[f32]) -> Vec<f32> {
    let half = spec.freq_dim / 2;
    let log_period = -(10000.0f64.ln()) as f32;
    let frequencies: Vec<f32> = (0..half)
        .map(|i| (log_period * i as f32 / half as f32).exp())
        .collect();
    let mut x = Vec::with_capacity(timesteps.len() * spec.freq_dim);
    for &t in timesteps {
        x.extend(frequencies.iter().map(|&f| (t * f).cos()));
        x.extend(frequencies.iter().map(|&f| (t * f).sin()));
    }
    let hidden = f32_linear(
        &time.linear_1_weight,
        &time.linear_1_bias,
        &x,
        spec.freq_dim,
    );
    let hidden: Vec<f32> = hidden.into_iter().map(silu).collect();
    f32_linear(
        &time.linear_2_weight,
        &time.linear_2_bias,
        &hidden,
        spec.time_hidden,
    )
}

/// `silu(time_embedder(sinusoid(t)))` rounded to BF16, `[timesteps, time_dim]`: the input of every AdaLN projection.
pub fn adaln_input(spec: &H3Spec, time: &AdalnTimeEmbedder, timesteps: &[f32]) -> Vec<half::bf16> {
    time_embed(spec, time, timesteps)
        .into_iter()
        .map(|v| half::bf16::from_f32(silu(v)))
        .collect()
}

/// Pre-SiLU `mix_temb` lanes, `[timesteps, time_dim]`.
pub(crate) fn mixed_temb(
    spec: &H3Spec,
    current: &AdalnTimeEmbedder,
    endpoint: &AdalnTimeEmbedder,
    timesteps: &[f32],
    endpoints: &[f32],
    gate: f32,
) -> Result<Vec<f32>> {
    ensure!(
        timesteps.len() == endpoints.len() && gate.is_finite(),
        "HyperFlow temb extent"
    );
    let current = time_embed(spec, current, timesteps);
    let endpoint = time_embed(spec, endpoint, endpoints);
    ensure!(
        current.len() == endpoint.len() && current.iter().chain(&endpoint).all(|v| v.is_finite()),
        "HyperFlow temb is not finite"
    );
    Ok(current
        .into_iter()
        .zip(endpoint)
        .map(|(c, e)| mix_temb(c, e, gate))
        .collect())
}

/// SiLU of `mix_temb` on each f32 lane of the two time embedders, rounded to BF16.
pub fn mixed_adaln_input(
    spec: &H3Spec,
    current: &AdalnTimeEmbedder,
    endpoint: &AdalnTimeEmbedder,
    timesteps: &[f32],
    endpoints: &[f32],
    gate: f32,
) -> Result<Vec<half::bf16>> {
    Ok(
        mixed_temb(spec, current, endpoint, timesteps, endpoints, gate)?
            .into_iter()
            .map(|v| half::bf16::from_f32(silu(v)))
            .collect(),
    )
}

/// `x [rows, input] * weight[output, input]^T + bias`.
fn f32_linear(weight: &[f32], bias: &[f32], x: &[f32], input: usize) -> Vec<f32> {
    x.chunks_exact(input)
        .flat_map(|row| {
            weight
                .chunks_exact(input)
                .zip(bias)
                .map(|(w, &b)| {
                    (row.iter()
                        .zip(w)
                        .map(|(&a, &w)| f64::from(a) * f64::from(w))
                        .sum::<f64>()
                        + f64::from(b)) as f32
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// `[rows, 6 * rope_freq_dim]` BF16 rotary table: the cosines of each row's `3 * rope_freq_dim` angles, then their
/// sines. Angle `(axis, i)` is `f32(position[axis]) * inv_freq[i]` with `inv_freq[i] = 1 / theta^(2i / (2 *
/// rope_freq_dim))` in f32; axes in `(t, h, w)` order.
pub fn rotary_rows(
    rope_freq_dim: usize,
    rope_theta: f32,
    positions: &[[f64; 3]],
) -> Vec<half::bf16> {
    let width = 2 * rope_freq_dim;
    let inv_freq: Vec<f32> = (0..rope_freq_dim)
        .map(|i| 1.0f32 / rope_theta.powf((2 * i) as f32 / width as f32))
        .collect();
    let mut table = Vec::with_capacity(positions.len() * 3 * width);
    let mut angles = Vec::with_capacity(3 * rope_freq_dim);
    for position in positions {
        angles.clear();
        for &coordinate in position {
            angles.extend(inv_freq.iter().map(|&f| coordinate as f32 * f));
        }
        table.extend(angles.iter().map(|a| half::bf16::from_f32(a.cos())));
        table.extend(angles.iter().map(|a| half::bf16::from_f32(a.sin())));
    }
    table
}

pub fn rotary_table(spec: &H3Spec, layout: &PackedLayout) -> Vec<half::bf16> {
    rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids)
}

/// `[rows, head_dim]` f32 interleaved-mRoPE table of the Qwen3-VL conditioner: the cosines of each prompt row's
/// `head_dim / 2` angles, then their sines. Angle `j` is `f32(position[axis(j)]) * inv_freq[j]` with `inv_freq[j] =
/// 1 / f32(theta^(2j / head_dim))`, the power in f64.
pub fn mrope_table(
    plan: &crate::media::vision_input::PositionPlan,
    section: [u32; 3],
    theta: f32,
    head_dim: u32,
) -> Result<Vec<f32>> {
    let half = head_dim as usize / 2;
    ensure!(
        section.iter().sum::<u32>() as usize == half,
        "mRoPE section {section:?} does not cover head_dim {head_dim}"
    );
    let inv_freq: Vec<f32> = (0..half)
        .map(|j| 1.0f32 / f64::from(theta).powf(f64::from((2 * j) as f32 / head_dim as f32)) as f32)
        .collect();
    let rows = plan.prompt_rows();
    let mut table = Vec::with_capacity(rows * 2 * half);
    let mut angles = vec![0f32; half];
    for row in 0..rows {
        for (j, angle) in angles.iter_mut().enumerate() {
            *angle = plan.rotary_position(section, j, row)? as f32 * inv_freq[j];
        }
        table.extend(angles.iter().map(|a| a.cos()));
        table.extend(angles.iter().map(|a| a.sin()));
    }
    Ok(table)
}

/// Conditioner token ids, row tags, image grids `[t, h, w]`, Qwen3-VL pixel rows, and ordered keyframe anchors.
/// Each keyframe stores planar u8 pixels `[3, height, width]`.
/// `seed` is the request input from which the four normal draws are generated on device; the conditioning posterior
/// uses `KEYFRAME_ENCODE_SEED` instead. There is no recorded-draw path. Sampling: pixel frames, evaluation count and
/// the video / audio grid shifts.
#[derive(Clone, Debug, PartialEq)]
pub struct H3Request {
    pub token_ids: Vec<u32>,
    pub text_tags: Vec<u8>,
    pub grids: Vec<crate::media::vision_input::ImageGrid>,
    pub pixel_values: Vec<f32>,
    pub keyframes: Vec<(KeyframeAnchor, Vec<u8>)>,
    pub height: usize,
    pub width: usize,
    pub frames: usize,
    pub seed: u64,
    pub evaluations: usize,
    pub shifts: (f64, f64),
}

impl H3Request {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn geometry(&self, spec: &H3Spec) -> Result<Geometry> {
        let frame_bytes = self
            .height
            .checked_mul(self.width)
            .and_then(|n| n.checked_mul(3))
            .context("video keyframe extent overflow")?;
        ensure!(
            !self.token_ids.is_empty()
                && self.token_ids.len() == self.text_tags.len()
                && self.keyframes.len() <= 2
                && self.keyframes.len() == self.grids.len()
                && self.keyframes.iter().all(|(_, p)| p.len() == frame_bytes)
                && self.keyframes.windows(2).all(|pair| {
                    pair[0].0 == KeyframeAnchor::First && pair[1].0 == KeyframeAnchor::Last
                })
                && self.pixel_values.iter().all(|v| v.is_finite()),
            "video prompt, keyframes or image grids differ from their declared extents"
        );
        ensure!(
            !self.keyframes.is_empty() || self.pixel_values.is_empty(),
            "video without keyframes has image pixels"
        );
        Geometry::resolve(spec, self.height, self.width, self.frames)
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn layout(&self, spec: &H3Spec) -> Result<(Geometry, PackedLayout)> {
        let geometry = self.geometry(spec)?;
        let anchors = self
            .keyframes
            .iter()
            .map(|(anchor, _)| *anchor)
            .collect::<Vec<_>>();
        let layout = PackedLayout::build(spec, &geometry, &self.text_tags, &anchors)?;
        Ok((geometry, layout))
    }
}

/// Released canvas of MiniMax-H3 (model definition `canvas_short_edge` and `canvas_max_pixels`) and the aspect
/// ratios it was trained over.
const CANVAS_SHORT_EDGE: f64 = 768.0;
const CANVAS_MAX_PIXELS: f64 = 768.0 * 1344.0;
const CANVAS_ASPECT: (f64, f64) = (0.25, 4.0);

/// The canvas `(height, width)` of an aspect `aspect_width : aspect_height` (model definition `resolve_canvas_size`):
/// short edge 768, area capped at 768 * 1344, both axes rounded half to even to a multiple of the latent patch (32).
pub fn canvas_size(spec: &H3Spec, aspect_width: f64, aspect_height: f64) -> Result<(usize, usize)> {
    ensure!(
        aspect_width > 0.0 && aspect_height > 0.0,
        "aspect ratio {aspect_width}:{aspect_height} is not positive"
    );
    let ratio = aspect_width / aspect_height;
    ensure!(
        (CANVAS_ASPECT.0..=CANVAS_ASPECT.1).contains(&ratio),
        "aspect ratio {ratio} lies outside [{}, {}]",
        CANVAS_ASPECT.0,
        CANVAS_ASPECT.1
    );
    let (mut width, mut height) = if ratio >= 1.0 {
        (CANVAS_SHORT_EDGE * ratio, CANVAS_SHORT_EDGE)
    } else {
        (CANVAS_SHORT_EDGE, CANVAS_SHORT_EDGE / ratio)
    };
    let area = width * height;
    if area > CANVAS_MAX_PIXELS {
        let scale = (CANVAS_MAX_PIXELS / area).powf(0.5);
        (width, height) = (width * scale, height * scale);
    }
    let multiple = (VAE_SPATIAL_RATIO * spec.patch[2]) as f64;
    let snap = |v: f64| ((v / multiple).round_ties_even() * multiple).max(multiple) as usize;
    Ok((snap(height), snap(width)))
}

/// Token ids and row tags of an i2va / fl2va presentation (model definition encoders.py:283-301): per keyframe the
/// label `"<Picture {i}>: "` (text rows) and `<|vision_start|>`, `image_tokens[i]` x `<|image_pad|>`,
/// `<|vision_end|>` (video rows), then the prompt verbatim (text rows), all without special tokens.
pub fn presentation(
    tokenizer: &crate::format::detok::Shared,
    prompt: &str,
    image_tokens: &[usize],
) -> Result<(Vec<u32>, Vec<u8>)> {
    let (start, pad, end) = (
        tokenizer.token_id("<|vision_start|>")?,
        tokenizer.token_id("<|image_pad|>")?,
        tokenizer.token_id("<|vision_end|>")?,
    );
    let (mut ids, mut tags) = (Vec::new(), Vec::new());
    for (index, &count) in image_tokens.iter().enumerate() {
        let label = tokenizer.encode_chat(&format!("<Picture {}>: ", index + 1))?;
        tags.extend(std::iter::repeat_n(TEXT_TAG, label.len()));
        ids.extend(label);
        ids.push(start);
        ids.extend(std::iter::repeat_n(pad, count));
        ids.push(end);
        tags.extend(std::iter::repeat_n(VIDEO_TAG, count + 2));
    }
    let text = tokenizer.encode_chat(prompt)?;
    tags.extend(std::iter::repeat_n(TEXT_TAG, text.len()));
    ids.extend(text);
    Ok((ids, tags))
}

/// The four documented (seed, stream) pairs of one request, in the pipeline's draw order: conditioning posterior
/// eps, anchor noise, video noise, audio rows. The posterior uses the definition's fixed encode seed; the other three
/// use the request seed. Each pair is a distinct Philox counter range; no identity with the model definition's torch
/// generator is claimed.
pub fn noise_draws(seed: u64) -> [(u64, u64); 4] {
    [
        (KEYFRAME_ENCODE_SEED, STREAM_POSTERIOR_EPS),
        (seed, STREAM_ANCHOR_NOISE),
        (seed, STREAM_VIDEO_NOISE),
        (seed, STREAM_AUDIO_ROWS),
    ]
}

/// An i2va request from a prompt and a decoded keyframe image: the keyframe stretched onto the canvas of its own
/// aspect with Lanczos-3 (model definition before_encoder.py:141-144, PIL `resize(LANCZOS)`), its Qwen3-VL
/// `pixel_values` and grid through the text encoder's image processor, the presentation, the aligned frame count,
/// the request `seed` and sampling (evaluations, video / audio shifts). The conditioning posterior is seeded with
/// `KEYFRAME_ENCODE_SEED`, fixed independently of `seed` by the model definition.
pub fn prepare_i2va(
    model: &Path,
    prompt: &str,
    keyframe: &crate::media::image::RgbImage,
    (frames, seed): (usize, u64),
    (evaluations, shifts): (usize, (f64, f64)),
    tokenizer: (&Path, &crate::format::detok::Shared),
) -> Result<H3Request> {
    let spec = H3Spec::read(model)?;
    prepare_video(
        model,
        &spec,
        prompt,
        &[(KeyframeAnchor::First, keyframe)],
        ((frames, seed), (evaluations, shifts)),
        tokenizer,
    )
}

pub(crate) fn prepare_video(
    model: &Path,
    spec: &H3Spec,
    prompt: &str,
    keyframes: &[(KeyframeAnchor, &crate::media::image::RgbImage)],
    ((frames, seed), (evaluations, shifts)): ((usize, u64), (usize, (f64, f64))),
    tokenizer: (&Path, &crate::format::detok::Shared),
) -> Result<H3Request> {
    let encoder = model.join("text_encoder");
    ensure!(
        tokenizer.0 == encoder,
        "tokenizer loaded from {} but the request's text encoder is {}",
        tokenizer.0.display(),
        encoder.display()
    );
    ensure!(
        keyframes.len() <= 2
            && keyframes.windows(2).all(|pair| {
                pair[0].0 == KeyframeAnchor::First && pair[1].0 == KeyframeAnchor::Last
            }),
        "video keyframes must be first, last, or first followed by last"
    );
    let (aspect_width, aspect_height) = keyframes.first().map_or((16.0, 9.0), |(_, image)| {
        (image.width as f64, image.height as f64)
    });
    let (height, width) = canvas_size(spec, aspect_width, aspect_height)?;
    let geometry = Geometry::resolve(spec, height, width, frames)?;
    let mut grids = Vec::new();
    let mut pixel_values = Vec::new();
    let mut image_tokens = Vec::new();
    let mut pixels = Vec::with_capacity(keyframes.len());
    if !keyframes.is_empty() {
        let processor = crate::media::image::Processor::load(&encoder, None)?
            .context("MiniMax-H3 text encoder without an image processor")?;
        let merge = (processor.merge() * processor.merge()) as usize;
        for (index, &(anchor, image)) in keyframes.iter().enumerate() {
            let canvas = video_keyframe_canvas(image, [height, width], index > 0)?;
            let packed = processor.prepare_rgb(&canvas)?;
            image_tokens.extend(
                packed
                    .grids
                    .iter()
                    .map(|g| (g.t * g.h * g.w) as usize / merge),
            );
            grids.extend(packed.grids);
            pixel_values.extend(packed.pixel_values);
            let planes = (0..3)
                .flat_map(|c| canvas.pixels.iter().skip(c).step_by(3).copied())
                .collect();
            pixels.push((anchor, planes));
        }
    }
    let (token_ids, text_tags) = presentation(tokenizer.1, prompt, &image_tokens)?;
    Ok(H3Request {
        token_ids,
        text_tags,
        grids,
        pixel_values,
        keyframes: pixels,
        height,
        width,
        frames: geometry.frames,
        seed,
        evaluations,
        shifts,
    })
}

pub(super) fn video_keyframe_canvas(
    image: &crate::media::image::RgbImage,
    [height, width]: [usize; 2],
    cover: bool,
) -> Result<crate::media::image::RgbImage> {
    use crate::media::image::{ResizeRounding, RgbImage, resize_lanczos};
    ensure!(
        image.width > 0
            && image.height > 0
            && image
                .width
                .checked_mul(image.height)
                .and_then(|n| n.checked_mul(3))
                == Some(image.pixels.len())
            && height > 0
            && width > 0,
        "video keyframe RGB extent mismatch"
    );
    let [out_h, out_w] = if cover {
        let scale = (width as f64 / image.width as f64).max(height as f64 / image.height as f64);
        [
            height.max((image.height as f64 * scale).round_ties_even() as usize),
            width.max((image.width as f64 * scale).round_ties_even() as usize),
        ]
    } else {
        [height, width]
    };
    let resized = resize_lanczos(
        &image.pixels,
        [image.height, image.width, 3],
        [out_h, out_w],
        ResizeRounding::Fixed22,
    )?;
    if [out_h, out_w] == [height, width] {
        return Ok(RgbImage {
            width,
            height,
            pixels: resized,
        });
    }
    let (top, left) = ((out_h - height) / 2, (out_w - width) / 2);
    let mut pixels = Vec::with_capacity(height * width * 3);
    for y in top..top + height {
        let start = (y * out_w + left) * 3;
        pixels.extend_from_slice(&resized[start..start + width * 3]);
    }
    Ok(RgbImage {
        width,
        height,
        pixels,
    })
}

/// Generated media: u8 frames `[frames, height, width, 3]` and stereo PCM `[2, samples]` F32 at `sampling_rate`.
#[derive(Clone, Debug, PartialEq)]
pub struct H3Output {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub video: Vec<u8>,
    pub samples: usize,
    pub sampling_rate: usize,
    pub audio: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct MiniMaxH3I2vaRequest {
    pub model: PathBuf,
    pub lora: PathBuf,
    pub keyframe: PathBuf,
    pub prompt: String,
    pub frames: usize,
    pub seed: u64,
    pub gguf: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct HyperFlowH3Request {
    pub model: PathBuf,
    pub base_model: PathBuf,
    pub first_frame: Option<PathBuf>,
    pub last_frame: Option<PathBuf>,
    pub prompt: String,
    pub frames: usize,
    pub seed: u64,
}

pub fn is_hyperflow_model(model: &Path) -> Result<bool> {
    let mut family = None;
    for (component, hyperflow) in [
        ("transformer", false),
        ("fl2va_int8_convrot", true),
        ("fl2va_bf16", true),
    ] {
        let path = model.join(component).join("config.json");
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
        };
        let config =
            serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
        let actual = H3Spec::parse(&config)?.is_hyperflow()?;
        ensure!(
            actual == hyperflow,
            "video transformer class differs from its published component at {}",
            path.display()
        );
        ensure!(
            family.is_none() || family == Some(actual),
            "ambiguous video transformer components in {}",
            model.display()
        );
        family = Some(actual);
    }
    family.with_context(|| {
        format!(
            "video needs transformer/config.json, fl2va_int8_convrot/config.json or fl2va_bf16/config.json in {}",
            model.display()
        )
    })
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn read_video_keyframe(path: &Path) -> Result<crate::media::image::RgbImage> {
    crate::media::image::decode_image(
        &fs::read(path).with_context(|| format!("read keyframe {}", path.display()))?,
        None,
    )
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl MiniMaxH3I2vaRequest {
    pub fn prepare(&self, tokenizer: (&Path, &crate::format::detok::Shared)) -> Result<H3Request> {
        H3Spec::read(&self.model)?;
        let keyframe = read_video_keyframe(&self.keyframe)?;
        prepare_i2va(
            &self.model,
            &self.prompt,
            &keyframe,
            (self.frames, self.seed),
            (8, (6.0, 3.0)),
            tokenizer,
        )
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn run_minimax_h3_i2va(
    request: &MiniMaxH3I2vaRequest,
    tokenizer: (&Path, &crate::format::detok::Shared),
    options: crate::RunOptions,
    low_precision_attention: bool,
) -> Result<H3Output> {
    crate::backend::with_verbose(options.verbose, || {
        let prepared = request.prepare(tokenizer)?;
        generate(
            &request.model,
            &request.lora,
            &prepared,
            (options.device, &options.runtime_dir),
            request.gguf.as_deref(),
            low_precision_attention,
        )
    })
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl HyperFlowH3Request {
    pub fn prepare(&self, tokenizer: (&Path, &crate::format::detok::Shared)) -> Result<H3Request> {
        let bf16 = load_hyperflow_component(&self.model, "fl2va_bf16", false)?;
        let int8 = load_hyperflow_component(&self.model, "fl2va_int8_convrot", true)?;
        self.prepare_with_spec(
            layout_spec(&self.model, bf16.as_ref(), int8.as_ref())?,
            tokenizer,
        )
    }

    fn prepare_with_spec(
        &self,
        spec: &H3Spec,
        tokenizer: (&Path, &crate::format::detok::Shared),
    ) -> Result<H3Request> {
        let image = |path: &Option<PathBuf>| path.as_deref().map(read_video_keyframe).transpose();
        let (first, last) = (image(&self.first_frame)?, image(&self.last_frame)?);
        let anchors: Vec<_> = [
            (KeyframeAnchor::First, &first),
            (KeyframeAnchor::Last, &last),
        ]
        .into_iter()
        .filter_map(|(anchor, image)| image.as_ref().map(|image| (anchor, image)))
        .collect();
        prepare_video(
            &self.base_model,
            spec,
            &self.prompt,
            &anchors,
            ((self.frames, self.seed), (6, (12.0, 3.0))),
            tokenizer,
        )
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn load_hyperflow_component(
    model: &Path,
    name: &str,
    expect_quantized: bool,
) -> Result<Option<(PathBuf, H3Spec)>> {
    let component = model.join(name);
    let path = component.join("config.json");
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
    };
    let spec = H3Spec::parse(
        &serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?,
    )?;
    ensure!(spec.is_hyperflow()?, "{name} component is not HyperFlow");
    ensure!(
        spec.int8_convrot.is_some() == expect_quantized,
        "{name} quantization presence disagrees with component name"
    );
    Ok(Some((component, spec)))
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(super) fn select_hyperflow_component<'a>(
    model: &Path,
    bf16: Option<&'a (PathBuf, H3Spec)>,
    int8: Option<&'a (PathBuf, H3Spec)>,
    cuda: bool,
    prefer_bf16: impl FnOnce(&Path, &H3Spec) -> Result<bool>,
) -> Result<&'a Path> {
    if cuda {
        return int8.map(|(dir, _)| dir.as_path()).with_context(|| {
            format!(
                "CUDA HyperFlow requires fl2va_int8_convrot/config.json in {}",
                model.display()
            )
        });
    }
    match (bf16, int8) {
        (Some((bf16_dir, bf16_spec)), Some((int8_dir, _))) => {
            if prefer_bf16(bf16_dir, bf16_spec)? {
                Ok(bf16_dir.as_path())
            } else {
                Ok(int8_dir.as_path())
            }
        }
        (Some((dir, _)), None) | (None, Some((dir, _))) => Ok(dir.as_path()),
        (None, None) => bail!(
            "HyperFlow needs fl2va_int8_convrot/config.json or fl2va_bf16/config.json in {}",
            model.display()
        ),
    }
}

/// The transformer specification a HyperFlow request is laid out with: INT8 on CUDA, otherwise the
/// BF16 component when its checkpoint is present and INT8 otherwise.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn layout_spec<'a>(
    model: &Path,
    bf16: Option<&'a (PathBuf, H3Spec)>,
    int8: Option<&'a (PathBuf, H3Spec)>,
) -> Result<&'a H3Spec> {
    if cfg!(feature = "cuda") {
        return int8.map(|(_, spec)| spec).with_context(|| {
            format!(
                "CUDA HyperFlow requires fl2va_int8_convrot/config.json in {}",
                model.display()
            )
        });
    }
    bf16.or(int8).map(|(_, spec)| spec).with_context(|| {
        format!(
            "HyperFlow needs fl2va_int8_convrot/config.json or fl2va_bf16/config.json in {}",
            model.display()
        )
    })
}

/// The HyperFlow transformer component a resident video session of `model` opens on device `ordinal`
/// for requests laid out like `first`: the rule of the one-shot path, applied once.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn resident_hyperflow_component(
    (model, ordinal, first): (&Path, usize, &H3Request),
) -> Result<(PathBuf, H3Spec)> {
    let bf16 = load_hyperflow_component(model, "fl2va_bf16", false)?;
    let int8 = load_hyperflow_component(model, "fl2va_int8_convrot", true)?;
    let component = select_hyperflow_component(
        model,
        bf16.as_ref(),
        int8.as_ref(),
        cfg!(feature = "cuda"),
        |bf16_dir, bf16_spec| {
            let (geometry, _) = first.layout(bf16_spec)?;
            crate::backend::cuda::engine::models::minimax_h3::prefer_hyperflow_bf16(
                ordinal, bf16_spec, bf16_dir, &geometry,
            )
        },
    )?;
    let loaded = [bf16.as_ref(), int8.as_ref()]
        .into_iter()
        .flatten()
        .find(|(dir, _)| dir == component)
        .context("the selected HyperFlow component is not one of the loaded ones")?;
    Ok(loaded.clone())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn run_hyperflow_h3_video(
    request: &HyperFlowH3Request,
    tokenizer: (&Path, &crate::format::detok::Shared),
    options: crate::RunOptions,
    low_precision_attention: bool,
) -> Result<H3Output> {
    crate::backend::with_verbose(options.verbose, || {
        let bf16 = load_hyperflow_component(&request.model, "fl2va_bf16", false)?;
        let int8 = load_hyperflow_component(&request.model, "fl2va_int8_convrot", true)?;
        let cuda = cfg!(feature = "cuda");
        let spec = layout_spec(&request.model, bf16.as_ref(), int8.as_ref())?;
        let prepared = request.prepare_with_spec(spec, tokenizer)?;
        let component = select_hyperflow_component(
            &request.model,
            bf16.as_ref(),
            int8.as_ref(),
            cuda,
            |bf16_dir, bf16_spec| {
                let (geometry, _) = prepared.layout(bf16_spec)?;
                crate::backend::cuda::engine::models::minimax_h3::prefer_hyperflow_bf16(
                    options.device,
                    bf16_spec,
                    bf16_dir,
                    &geometry,
                )
            },
        )?;
        crate::backend::cuda::engine::models::minimax_h3::generate_hyperflow(
            &request.base_model,
            component,
            &prepared,
            (options.device, &options.runtime_dir),
            low_precision_attention,
        )
    })
}
