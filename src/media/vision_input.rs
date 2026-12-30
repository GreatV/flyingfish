//! CPU contracts for processor-packed static images and text mRoPE positions.
use crate::model_spec::{Architecture, ModelSpec};
use anyhow::{Context, Result, bail, ensure};
use std::ops::Range;

mod canvas;
mod dinov3;

pub use canvas::VisionPositions;
use canvas::mini_cpm_canvas;
pub use dinov3::{
    dinov3_pack_normalized_chw, dinov3_rope_table_bf16, dinov3_rope_table_f32, prepare_rgba_white,
    resize_bicubic_hwc_f32, resize_bilinear_chw_f32, rgba_foreground_crop,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGrid {
    pub t: u32,
    pub h: u32,
    pub w: u32,
}

impl ImageGrid {
    pub fn patch_rows(self) -> Result<usize> {
        ensure!(self.t == 1, "only static images (t=1) are supported");
        ensure!(
            self.h > 0 && self.w > 0 && self.h.is_multiple_of(2) && self.w.is_multiple_of(2),
            "image grid must have positive, merge-aligned height and width"
        );
        let rows = u64::from(self.h) * u64::from(self.w);
        ensure!(
            rows <= i32::MAX as u64 / 16,
            "image grid exceeds vision kernel index limits"
        );
        usize::try_from(rows).context("patch count exceeds host index range")
    }

    pub fn feature_rows(self, merge: u32) -> Result<usize> {
        let patches = self.patch_rows()?;
        ensure!(
            self.h.is_multiple_of(merge) && self.w.is_multiple_of(merge),
            "image grid is not merge aligned"
        );
        Ok(patches / (merge as usize * merge as usize))
    }
}

/// Patch rows reordered into square `window` blocks: window row-major, then row-major inside the window.
pub struct WindowGather {
    /// Source patch row of each gathered row, images concatenated in grid order.
    pub indices: Vec<u32>,
    /// One window-end entry per window, preceded by zero; every window is `window * window` rows.
    pub cu_seqlens: Vec<i32>,
}

#[inline]
fn is_bf16_finite(v: f32) -> bool {
    // Largest finite BF16 is 0x7F7F (f32 0x7F7F_0000); midpoint 0x7F7F_8000 rounds to even 0x7F80 (+Inf).
    (v.to_bits() & 0x7FFF_FFFF) < 0x7F7F_8000
}

/// Nearest-bucket ids into a `side × side` learned table: `bucketize(right=True)` of `i / extent`
/// against `(j + 1) / side`, flattened as `bucket_h * side + bucket_w`, image after image.
pub fn nearest_position_ids(grids: &[ImageGrid], side: u32) -> Result<Vec<i32>> {
    ensure!(side > 0, "zero position table side");
    ensure!(
        side <= 46340,
        "position table side exceeds the i32 id range"
    );
    let side_i32 = side as i32;
    let inv_side = f64::from(side);
    let compute_axis = |extent: u32| -> Vec<i32> {
        let mut out = Vec::with_capacity(extent as usize);
        let mut count = 0i32;
        for i in 0..extent {
            let value = i as f32 / extent as f32;
            while count < side_i32 {
                let boundary = ((count + 1) as f64 / inv_side) as f32;
                if boundary > value {
                    break;
                }
                count += 1;
            }
            out.push(count);
        }
        out
    };
    let mut ids = Vec::new();
    for grid in grids {
        ids.reserve(grid.patch_rows()?);
        let row_buckets = compute_axis(grid.h);
        let col_buckets = compute_axis(grid.w);
        for &rb in &row_buckets {
            let base = rb * side_i32;
            for &cb in &col_buckets {
                ids.push(base + cb);
            }
        }
    }
    Ok(ids)
}

/// Gathers every patch row into its `window × window` block, images concatenated in grid order.
pub fn window_gather(grids: &[ImageGrid], window: u32) -> Result<WindowGather> {
    ensure!(window > 0, "zero window size");
    let mut indices = Vec::new();
    let mut cu_seqlens = vec![0i32];
    let mut base = 0u32;
    for grid in grids {
        let patches = grid.patch_rows()?;
        ensure!(
            grid.h.is_multiple_of(window) && grid.w.is_multiple_of(window),
            "patch grid {}x{} is not window aligned",
            grid.h,
            grid.w
        );
        for window_row in 0..grid.h / window {
            for window_column in 0..grid.w / window {
                for row in 0..window {
                    for column in 0..window {
                        let patch = (window_row * window + row)
                            .checked_mul(grid.w)
                            .and_then(|column_index| {
                                column_index.checked_add(window_column * window + column)
                            })
                            .context("window patch index overflow")?;
                        indices.push(
                            base.checked_add(patch)
                                .context("window gather row overflow")?,
                        );
                    }
                }
                cu_seqlens.push(i32::try_from(indices.len())?);
            }
        }
        base = base
            .checked_add(u32::try_from(patches)?)
            .context("window gather row overflow")?;
    }
    Ok(WindowGather {
        indices,
        cu_seqlens,
    })
}

/// `merge × merge` row grouping over current row grids: `groups[merge²·r + j]` is the source row of
/// output row `r`, block `j = dh · merge + dw`, images concatenated in grid order.
pub fn merge_groups(grids: &[(u32, u32)], merge: u32) -> Result<Vec<u32>> {
    ensure!(merge > 0, "zero merge size");
    let merge = merge as usize;
    let mut groups = Vec::new();
    let mut base = 0u32;
    for &(rows, columns) in grids {
        ensure!(
            rows > 0
                && columns > 0
                && (rows as usize).is_multiple_of(merge)
                && (columns as usize).is_multiple_of(merge),
            "row grid is not merge aligned"
        );
        let (rows, columns) = (rows as usize, columns as usize);
        for group_row in 0..rows / merge {
            for group_column in 0..columns / merge {
                for dh in 0..merge {
                    for dw in 0..merge {
                        let row = (group_row * merge + dh)
                            .checked_mul(columns)
                            .and_then(|row| row.checked_add(group_column * merge + dw))
                            .context("merge group row overflow")?;
                        let row = u32::try_from(row).context("merge group row exceeds u32")?;
                        groups.push(base.checked_add(row).context("merge group row overflow")?);
                    }
                }
            }
        }
        base = base
            .checked_add(u32::try_from(
                rows.checked_mul(columns)
                    .context("merge group extent overflow")?,
            )?)
            .context("merge group row overflow")?;
    }
    Ok(groups)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSlot {
    pub tokens: Range<usize>,
    pub patches: Range<usize>,
    pub features: Range<usize>,
    pub grid: ImageGrid,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpliceRange {
    pub chunk_rows: Range<usize>,
    pub feature_rows: Range<usize>,
}

pub struct AudioClip<'a> {
    pub features: &'a [f32],
    pub mask: &'a [bool],
}

impl AudioClip<'_> {
    fn output_rows(&self, config: &crate::model_spec::AudioConfig) -> Result<usize> {
        let (frame, stride) = match config {
            crate::model_spec::AudioConfig::Raw(a) => (a.frame as usize, 1),
            crate::model_spec::AudioConfig::Encoder(_) => {
                ensure!(
                    self.mask.len() <= 3000,
                    "audio encoder input exceeds 3000 frames"
                );
                (128, 4)
            }
        };
        ensure!(
            !self.mask.is_empty()
                && self.mask.len().checked_mul(frame) == Some(self.features.len())
                && self.features.iter().all(|&v| is_bf16_finite(v)),
            "audio requires finite frame features and matching frame masks"
        );
        let rows = self
            .mask
            .iter()
            .step_by(stride)
            .filter(|&&valid| valid)
            .count();
        ensure!(rows > 0, "audio has no valid frames");
        Ok(rows)
    }
}

#[derive(Clone, Debug)]
pub struct AudioSlot {
    pub tokens: Range<usize>,
    pub features: Range<usize>,
}

pub struct MultimodalInput<'a> {
    pub input_ids: &'a [u32],
    /// 0 = text, 1 = image, 2 = video, 3 = audio.
    pub modality_ids: &'a [u8],
    /// Processor-packed rows: axial vision uses [patch_y, patch_x, channel]; other towers use their declared patch layout.
    pub pixel_values: &'a [f32],
    pub grids: &'a [ImageGrid],
    pub audio: &'a [AudioClip<'a>],
}

#[derive(Clone, Debug)]
pub struct PositionPlan {
    axes: [Vec<i32>; 3],
    slots: Vec<ImageSlot>,
    audio_slots: Vec<AudioSlot>,
    capacity: usize,
    rope_delta: i64,
    patch_rows: usize,
    feature_rows: usize,
}

impl PositionPlan {
    pub fn text(rows: usize, capacity: usize) -> Result<Self> {
        ensure!(
            rows > 0 && rows <= capacity && capacity <= i32::MAX as usize,
            "invalid text position extent"
        );
        let positions: Vec<_> = (0..rows).map(|p| p as i32).collect();
        Ok(Self {
            axes: [positions.clone(), positions.clone(), positions],
            slots: Vec::new(),
            audio_slots: Vec::new(),
            capacity,
            rope_delta: 0,
            patch_rows: 0,
            feature_rows: 0,
        })
    }

    pub fn axes(&self) -> [&[i32]; 3] {
        self.axes.each_ref().map(Vec::as_slice)
    }
    pub fn slots(&self) -> &[ImageSlot] {
        &self.slots
    }
    pub fn audio_slots(&self) -> &[AudioSlot] {
        &self.audio_slots
    }
    pub fn image_blocks(&self) -> Result<Vec<u32>> {
        let mut bounds = Vec::with_capacity(
            self.capacity
                .checked_mul(2)
                .context("image-block extent overflow")?,
        );
        for position in 0..self.capacity {
            let end = u32::try_from(position + 1)?;
            bounds.extend([end, end]);
        }
        for slot in &self.slots {
            let start = u32::try_from(slot.tokens.start)?;
            let end = u32::try_from(slot.tokens.end)?;
            for row in slot.tokens.clone() {
                bounds[2 * row..2 * row + 2].copy_from_slice(&[start, end]);
            }
        }
        Ok(bounds)
    }

    pub fn chunk_end(&self, start: usize, rows: usize, total: usize) -> Result<usize> {
        ensure!(rows > 0 && start < total, "invalid media prefill chunk");
        let mut end = start
            .checked_add(rows)
            .context("media prefill chunk overflow")?
            .min(total);
        for slot in &self.slots {
            ensure!(
                start <= slot.tokens.start || start >= slot.tokens.end,
                "media prefill starts inside an image block"
            );
            if slot.tokens.start < end && end < slot.tokens.end {
                end = slot.tokens.start;
            }
        }
        ensure!(
            end > start,
            "prefill workspace cannot fit a complete image block"
        );
        Ok(end)
    }
    pub fn rope_delta(&self) -> i64 {
        self.rope_delta
    }
    pub fn patch_rows(&self) -> usize {
        self.patch_rows
    }
    pub fn feature_rows(&self) -> usize {
        self.feature_rows
    }
    pub fn prompt_rows(&self) -> usize {
        self.axes[0].len()
    }

    /// Dense (T,H,W) rows for the prompt and every possible continuation slot.
    pub fn packed_axes(&self) -> Result<Vec<i32>> {
        let mut table = Vec::with_capacity(
            self.capacity
                .checked_mul(3)
                .context("axis table overflow")?,
        );
        for physical in 0..self.capacity {
            if physical < self.prompt_rows() {
                table.extend(self.axes.iter().map(|a| a[physical]));
            } else {
                table.extend([self.decode_position(physical)?; 3]);
            }
        }
        Ok(table)
    }

    pub fn chunk(&self, rows: Range<usize>) -> Result<[&[i32]; 3]> {
        ensure!(
            rows.start < rows.end && rows.end <= self.prompt_rows(),
            "position chunk outside prompt"
        );
        Ok(self.axes.each_ref().map(|a| &a[rows.clone()]))
    }

    pub fn splices(&self, rows: Range<usize>) -> Result<Vec<SpliceRange>> {
        self.chunk(rows.clone())?;
        Ok(self
            .slots
            .iter()
            .map(|slot| (&slot.tokens, &slot.features))
            .chain(
                self.audio_slots
                    .iter()
                    .map(|slot| (&slot.tokens, &slot.features)),
            )
            .filter_map(|(tokens, features)| {
                let start = rows.start.max(tokens.start);
                let end = rows.end.min(tokens.end);
                (start < end).then(|| {
                    let feature_start = features.start + start - tokens.start;
                    SpliceRange {
                        chunk_rows: start - rows.start..end - rows.start,
                        feature_rows: feature_start..feature_start + end - start,
                    }
                })
            })
            .collect())
    }

    pub fn decode_position(&self, physical_position: usize) -> Result<i32> {
        ensure!(
            physical_position >= self.prompt_rows() && physical_position < self.capacity,
            "decode position outside continuation capacity"
        );
        let position = i64::try_from(physical_position)?
            .checked_add(self.rope_delta)
            .context("mRoPE position overflow")?;
        ensure!(position >= 0, "negative mRoPE coordinate");
        i32::try_from(position).context("mRoPE coordinate exceeds device range")
    }

    pub fn rotary_position(
        &self,
        section: [u32; 3],
        frequency: usize,
        physical_position: usize,
    ) -> Result<i32> {
        let axis = Self::rotary_axis(section, frequency)?;
        if physical_position < self.prompt_rows() {
            Ok(self.axes[axis][physical_position])
        } else {
            self.decode_position(physical_position)
        }
    }

    /// Interleaved mRoPE axis of a rotary frequency: `h` at `f % 3 == 1` below `3 * section[1]`, `w` at
    /// `f % 3 == 2` below `3 * section[2]`, `t` otherwise, over `section.sum()` frequencies.
    pub fn rotary_axis(section: [u32; 3], frequency: usize) -> Result<usize> {
        let [t, h, w] = section.map(|n| n as usize);
        ensure!(frequency < t + h + w, "frequency outside the mRoPE section");
        Ok(if frequency % 3 == 1 && frequency < 3 * h {
            1
        } else if frequency % 3 == 2 && frequency < 3 * w {
            2
        } else {
            0
        })
    }
}

impl MultimodalInput<'_> {
    pub fn validate(&self, spec: &ModelSpec, capacity: usize) -> Result<PositionPlan> {
        ensure!(
            self.audio.is_empty() || spec.audio.is_some(),
            "audio input requires a supported audio encoder or embedder"
        );
        match spec.architecture {
            Architecture::Qwen35Text | Architecture::Qwen3Vl => self.validate_qwen(spec, capacity),
            Architecture::MiniCpmV47 => self.validate_minicpm(spec, capacity),
            Architecture::Gemma4 | Architecture::EmbeddingGemma2 => {
                self.validate_axial(spec, capacity)
            }
            Architecture::LoopVl => {
                self.validate_loopvl(spec.vocab, spec.max_position as usize, capacity)
            }
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Flint
            | Architecture::Glm5Next
            | Architecture::Clover
            | Architecture::DiffusionGemma => {
                bail!("packed images require a supported multimodal architecture")
            }
            Architecture::DeepseekV41 => {
                bail!("packed images require a supported multimodal architecture")
            }
        }
    }

    fn validate_axial(&self, spec: &ModelSpec, capacity: usize) -> Result<PositionPlan> {
        let vision = spec
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        vision.validate(spec.architecture)?;
        let soft_tokens = if let Some(axial) = &vision.axial {
            axial.soft_tokens
        } else {
            vision
                .unified
                .as_ref()
                .context("image embedding configuration missing")?
                .soft_tokens
        };
        ensure!(
            capacity <= spec.max_position as usize,
            "image capacity exceeds model positions"
        );
        let mut plan = PositionPlan::text(self.input_ids.len(), capacity)?;
        ensure!(
            self.modality_ids.len() == self.input_ids.len()
                && self.modality_ids.iter().all(|&m| matches!(m, 0 | 1 | 3))
                && self
                    .input_ids
                    .iter()
                    .all(|&id| id < spec.vocab && id != vision.video_token),
            "invalid image token or modality extent"
        );
        let mut cursor = 0;
        while cursor < self.input_ids.len() {
            let id = self.input_ids[cursor];
            if let Some(audio) = &spec.audio {
                if id == audio.tokens()[1] {
                    cursor = self.validate_audio_span(audio, cursor, &mut plan)?;
                    continue;
                }
                ensure!(
                    id != audio.tokens()[0] && id != audio.tokens()[2],
                    "audio token outside its delimited span"
                );
            }
            if id != vision.start_token {
                ensure!(
                    self.modality_ids[cursor] == 0
                        && id != vision.image_token
                        && id != vision.end_token,
                    "image token outside its delimited span"
                );
                cursor += 1;
                continue;
            }
            ensure!(
                self.modality_ids[cursor] == 0,
                "image start is not a text token"
            );
            let grid = *self
                .grids
                .get(plan.slots.len())
                .context("image span has no grid")?;
            ensure!(
                grid.t == 1
                    && grid.h > 0
                    && grid.w > 0
                    && grid.h.is_multiple_of(vision.merge)
                    && grid.w.is_multiple_of(vision.merge)
                    && grid.h <= vision.position_side
                    && grid.w <= vision.position_side,
                "image grid is outside pooling or position bounds"
            );
            let patches = usize::try_from(u64::from(grid.h) * u64::from(grid.w))?;
            let group = (vision.merge * vision.merge) as usize;
            let features = patches / group;
            ensure!(
                features <= soft_tokens as usize,
                "image exceeds soft-token budget"
            );
            let start = cursor + 1;
            let end = start.checked_add(features).context("image span overflow")?;
            ensure!(
                self.input_ids.get(end) == Some(&vision.end_token)
                    && self.modality_ids.get(end) == Some(&0)
                    && self.input_ids[start..end]
                        .iter()
                        .all(|&token| token == vision.image_token)
                    && self.modality_ids[start..end].iter().all(|&m| m == 1),
                "image placeholder count or delimiter mismatch"
            );
            let patch_end = plan
                .patch_rows
                .checked_add(patches)
                .context("image patch count overflow")?;
            let feature_end = plan
                .feature_rows
                .checked_add(features)
                .context("image feature count overflow")?;
            plan.slots.push(ImageSlot {
                tokens: start..end,
                patches: plan.patch_rows..patch_end,
                features: plan.feature_rows..feature_end,
                grid,
            });
            plan.patch_rows = patch_end;
            plan.feature_rows = feature_end;
            cursor = end + 1;
        }
        ensure!(
            plan.slots.len() == self.grids.len()
                && plan.audio_slots.len() == self.audio.len()
                && (!plan.slots.is_empty() || !plan.audio_slots.is_empty()),
            "media payload/span count mismatch"
        );
        let elements = plan
            .patch_rows
            .checked_mul(vision.patch_elements(spec.architecture)?)
            .context("image pixel extent overflow")?;
        ensure!(
            self.pixel_values.len() == elements
                && self
                    .pixel_values
                    .iter()
                    .all(|&v| is_bf16_finite(2.0 * (v - 0.5))),
            "image pixels require finite rescaled [patch,patch_y,patch_x,channel] values"
        );
        Ok(plan)
    }

    fn validate_audio_span(
        &self,
        audio: &crate::model_spec::AudioConfig,
        cursor: usize,
        plan: &mut PositionPlan,
    ) -> Result<usize> {
        let clip = self
            .audio
            .get(plan.audio_slots.len())
            .context("audio span has no clip")?;
        let count = clip.output_rows(audio)?;
        let start = cursor + 1;
        let end = start.checked_add(count).context("audio span overflow")?;
        ensure!(
            self.modality_ids[cursor] == 0
                && self.input_ids.get(end) == Some(&audio.tokens()[2])
                && self.modality_ids.get(end) == Some(&0)
                && self.input_ids[start..end]
                    .iter()
                    .all(|&id| id == audio.tokens()[0])
                && self.modality_ids[start..end].iter().all(|&m| m == 3),
            "audio placeholder count or delimiter mismatch"
        );
        let feature_end = plan
            .feature_rows
            .checked_add(count)
            .context("audio feature count overflow")?;
        plan.audio_slots.push(AudioSlot {
            tokens: start..end,
            features: plan.feature_rows..feature_end,
        });
        plan.feature_rows = feature_end;
        Ok(end + 1)
    }

    fn validate_loopvl(
        &self,
        vocab: u32,
        max_position: usize,
        capacity: usize,
    ) -> Result<PositionPlan> {
        let rows = self.input_ids.len();
        ensure!(
            rows > 0 && rows < capacity && capacity <= max_position,
            "LoopVL image prompt exceeds KV capacity"
        );
        ensure!(
            self.modality_ids.len() == rows && self.input_ids.iter().all(|&id| id < vocab),
            "LoopVL input ids or modality extent invalid"
        );
        ensure!(self.grids.len() == 1, "LoopVL requires one image grid");
        let grid = self.grids[0];
        let count = usize::try_from(u64::from(grid.h) * u64::from(grid.w))?;
        ensure!(
            grid.t == 1 && grid.h > 0 && grid.w > 0 && (1..=2048).contains(&count),
            "LoopVL image grid exceeds the 2048-row vision workspace"
        );
        ensure!(
            self.pixel_values.len() == count * 588
                && self.pixel_values.iter().all(|x| x.is_finite()),
            "LoopVL pixels require finite row-major [patch,3,14,14] values"
        );
        let begin = self
            .modality_ids
            .iter()
            .position(|&m| m == 1)
            .context("LoopVL image tokens missing")?;
        let end = begin
            .checked_add(count)
            .context("LoopVL image span overflow")?;
        ensure!(
            end < rows
                && self
                    .modality_ids
                    .iter()
                    .enumerate()
                    .all(|(i, &m)| m == u8::from((begin..end).contains(&i))),
            "LoopVL requires one contiguous image span followed by instruction tokens"
        );
        let mut plan = PositionPlan::text(rows, capacity)?;
        let next = begin + grid.h.max(grid.w) as usize;
        for p in begin..end {
            plan.axes[0][p] = i32::try_from(begin + (p - begin) / grid.w as usize)?;
            plan.axes[1][p] = i32::try_from(begin + (p - begin) % grid.w as usize)?;
        }
        for p in end..rows {
            let value = i32::try_from(next + p - end)?;
            plan.axes[0][p] = value;
            plan.axes[1][p] = value;
        }
        plan.rope_delta = next as i64 - end as i64;
        plan.patch_rows = count;
        plan.feature_rows = count;
        plan.slots.push(ImageSlot {
            tokens: begin..end,
            patches: 0..count,
            features: 0..count,
            grid,
        });
        Ok(plan)
    }

    fn validate_qwen(&self, spec: &ModelSpec, capacity: usize) -> Result<PositionPlan> {
        let vision = spec
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        vision.validate(spec.architecture)?;
        ensure!(
            capacity > 0 && capacity <= spec.max_position as usize,
            "invalid multimodal capacity"
        );
        let len = self.input_ids.len();
        ensure!(
            len > 0 && len <= capacity && self.modality_ids.len() == len,
            "token/modality extent mismatch"
        );
        ensure!(
            self.input_ids.iter().all(|&id| id < spec.vocab),
            "invalid token id"
        );
        ensure!(
            self.modality_ids.iter().all(|&m| m <= 2),
            "unsupported modality (only text/image/video)"
        );
        let has_video = self.modality_ids.contains(&2);
        let patch_rows = self.grids.iter().try_fold(0usize, |n, g| {
            n.checked_add(g.patch_rows()?)
                .context("packed patch count overflow")
        })?;
        let merge = vision.merge;
        let merge_sq = (merge as usize)
            .checked_mul(merge as usize)
            .context("vision merge area overflow")?;
        ensure!(
            patch_rows / merge_sq <= len,
            "more image features than prompt tokens"
        );
        let elements = patch_rows
            .checked_mul(vision.patch_elements(spec.architecture)?)
            .context("packed pixel size overflow")?;
        ensure!(
            self.pixel_values.len() == elements,
            "packed pixel element count mismatch: expected {elements}, got {}",
            self.pixel_values.len()
        );
        ensure!(
            self.pixel_values.iter().all(|&v| is_bf16_finite(v)),
            "nonfinite packed pixel or BF16 overflow"
        );

        let mut plan = PositionPlan {
            axes: std::array::from_fn(|_| Vec::with_capacity(len)),
            slots: Vec::new(),
            audio_slots: Vec::new(),
            capacity,
            rope_delta: 0,
            patch_rows,
            feature_rows: patch_rows / merge_sq,
        };
        let (mut cursor, mut current, mut patch, mut feature) = (0usize, 0i64, 0usize, 0usize);
        while cursor < len {
            let id = self.input_ids[cursor];
            if self.modality_ids[cursor] == 0 {
                ensure!(
                    id != vision.image_token && id != vision.video_token,
                    "visual placeholder is marked as text"
                );
                if !has_video {
                    if id == vision.start_token {
                        ensure!(
                            self.modality_ids.get(cursor + 1) == Some(&1),
                            "vision start must precede image slots"
                        );
                    }
                    if id == vision.end_token {
                        ensure!(
                            cursor > 0 && self.modality_ids[cursor - 1] == 1,
                            "vision end without image slots"
                        );
                    }
                }
                for axis in &mut plan.axes {
                    axis.push(i32::try_from(current)?);
                }
                current += 1;
                cursor += 1;
                continue;
            }
            let run = self.modality_ids[cursor];
            let expected_tok = if run == 1 {
                vision.image_token
            } else {
                vision.video_token
            };
            ensure!(
                id == expected_tok
                    && cursor > 0
                    && self.input_ids[cursor - 1] == vision.start_token,
                "visual run lacks its vision start"
            );
            let start = cursor;
            while cursor < len && self.modality_ids[cursor] == run {
                ensure!(
                    self.input_ids[cursor] == expected_tok,
                    "visual modality contains non-placeholder token"
                );
                cursor += 1;
            }
            ensure!(
                self.input_ids.get(cursor) == Some(&vision.end_token),
                "visual run lacks its vision end"
            );
            let grid = *self
                .grids
                .get(plan.slots.len())
                .context("image run has no corresponding grid")?;
            let patches = grid.patch_rows()?;
            let features = grid.feature_rows(vision.merge)?;
            ensure!(
                cursor - start == features,
                "image placeholder count does not match grid"
            );
            for row in 0..grid.h / merge {
                for col in 0..grid.w / merge {
                    for (axis, offset) in [0i64, i64::from(row), i64::from(col)]
                        .into_iter()
                        .enumerate()
                    {
                        plan.axes[axis].push(i32::try_from(current + offset)?);
                    }
                }
            }
            plan.slots.push(ImageSlot {
                tokens: start..cursor,
                patches: patch..patch + patches,
                features: feature..feature + features,
                grid,
            });
            patch += patches;
            feature += features;
            current += i64::from(grid.h.max(grid.w) / merge);
        }
        ensure!(
            plan.slots.len() == self.grids.len() && patch == patch_rows,
            "unused image grids/pixels"
        );
        ensure!(
            plan.axes.iter().all(|axis| axis.len() == len),
            "position count differs from prompt"
        );
        let max = plan
            .axes
            .iter()
            .flatten()
            .max()
            .context("empty positions")?;
        plan.rope_delta = i64::from(*max) + 1 - i64::try_from(len)?;
        Ok(plan)
    }

    fn validate_minicpm(&self, spec: &ModelSpec, capacity: usize) -> Result<PositionPlan> {
        let vision = spec
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        vision.validate(spec.architecture)?;
        let markers = vision
            .minicpm
            .as_ref()
            .context("MiniCPM vision configuration missing")?;
        let merge = vision.merge;
        ensure!(
            capacity > 0 && capacity <= spec.max_position as usize,
            "invalid multimodal capacity"
        );
        let len = self.input_ids.len();
        ensure!(
            len > 0 && len <= capacity && self.modality_ids.len() == len,
            "token/modality extent mismatch"
        );
        ensure!(
            self.input_ids.iter().all(|&id| id < spec.vocab),
            "invalid token id"
        );
        ensure!(
            self.modality_ids.iter().all(|&m| m <= 2),
            "unsupported modality (only text/image/video)"
        );
        let mut patch_rows = 0usize;
        let mut feature_rows = 0usize;
        for grid in self.grids {
            patch_rows = patch_rows
                .checked_add(grid.patch_rows()?)
                .context("packed patch count overflow")?;
            feature_rows = feature_rows
                .checked_add(grid.feature_rows(merge)?)
                .context("packed feature count overflow")?;
        }
        let elements = patch_rows
            .checked_mul(vision.patch_elements(spec.architecture)?)
            .context("packed pixel size overflow")?;
        ensure!(
            self.pixel_values.len() == elements,
            "packed pixel element count mismatch: expected {elements}, got {}",
            self.pixel_values.len()
        );
        ensure!(
            self.pixel_values.iter().all(|&v| is_bf16_finite(v)),
            "nonfinite packed pixel or BF16 overflow"
        );

        // One slot per image-token run; runs and crops are both in sequence order.
        let mut slots = Vec::new();
        let mut cursor = 0usize;
        let mut patch = 0usize;
        let mut feature = 0usize;
        let mut opened = false;
        while cursor < len {
            if self.modality_ids[cursor] == 0 {
                let id = self.input_ids[cursor];
                ensure!(
                    id != vision.image_token && id != vision.video_token,
                    "visual placeholder is marked as text"
                );
                cursor += 1;
                continue;
            }
            let start = cursor;
            let run = self.modality_ids[start];
            let token = if run == 1 {
                vision.image_token
            } else {
                ensure!(run == 2, "unsupported modality {run}");
                vision.video_token
            };
            while cursor < len && self.modality_ids[cursor] == run {
                ensure!(
                    self.input_ids[cursor] == token,
                    "visual modality contains non-placeholder token"
                );
                cursor += 1;
            }
            let grid = *self
                .grids
                .get(slots.len())
                .context("visual run has no corresponding grid")?;
            let patches = grid.patch_rows()?;
            let features = grid.feature_rows(merge)?;
            ensure!(
                cursor - start == features,
                "visual placeholder count does not match grid"
            );
            let before_idx = start
                .checked_sub(1)
                .context("image run lacks its opening marker")?;
            ensure!(
                self.modality_ids[before_idx] == 0,
                "image run opening marker has non-text modality"
            );
            let before = self.input_ids[before_idx];
            let close = if before == vision.start_token {
                opened = true;
                vision.end_token
            } else {
                ensure!(
                    before == markers.slice_start_token && opened,
                    "image run lacks its opening marker"
                );
                markers.slice_end_token
            };
            ensure!(
                self.input_ids.get(cursor) == Some(&close)
                    && self.modality_ids.get(cursor) == Some(&0),
                "image run lacks its closing marker"
            );
            slots.push(ImageSlot {
                tokens: start..cursor,
                patches: patch..patch + patches,
                features: feature..feature + features,
                grid,
            });
            patch += patches;
            feature += features;
        }
        ensure!(
            slots.len() == self.grids.len() && patch == patch_rows && feature == feature_rows,
            "unused image grids/pixels"
        );

        let (axes, rope_delta) = mini_cpm_canvas(
            self.input_ids,
            self.modality_ids,
            self.grids,
            vision,
            markers,
        )?;
        Ok(PositionPlan {
            axes,
            slots,
            audio_slots: Vec::new(),
            capacity,
            rope_delta,
            patch_rows,
            feature_rows,
        })
    }
}

#[cfg(test)]
mod tests;
