//! CPU contracts for processor-packed static images and text mRoPE positions.
use crate::model_spec::{Architecture, ModelSpec, VisionConfig};
use anyhow::{Context, Result, bail, ensure};
use std::ops::Range;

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
            self.input_ids
                .iter()
                .all(|&id| id < spec.vocab && id != vision.video_token),
            "invalid token or unsupported video token"
        );
        ensure!(
            self.modality_ids.iter().all(|&m| m <= 1),
            "unsupported modality (only text/image)"
        );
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
                    id != vision.image_token,
                    "image placeholder is marked as text"
                );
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
                for axis in &mut plan.axes {
                    axis.push(i32::try_from(current)?);
                }
                current += 1;
                cursor += 1;
                continue;
            }
            ensure!(
                id == vision.image_token
                    && cursor > 0
                    && self.input_ids[cursor - 1] == vision.start_token,
                "image run lacks its vision start"
            );
            let start = cursor;
            while cursor < len && self.modality_ids[cursor] == 1 {
                ensure!(
                    self.input_ids[cursor] == vision.image_token,
                    "image modality contains non-placeholder token"
                );
                cursor += 1;
            }
            ensure!(
                self.input_ids.get(cursor) == Some(&vision.end_token),
                "image run lacks its vision end"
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

struct VisualFrame {
    thumb: std::ops::Range<usize>,
    slices: Vec<std::ops::Range<usize>>,
    end: usize,
}

struct VisualGroup {
    start: usize,
    end: usize,
    frames: Vec<VisualFrame>,
}

fn mini_cpm_canvas(
    ids: &[u32],
    modality: &[u8],
    grids: &[ImageGrid],
    vision: &VisionConfig,
    markers: &crate::model_spec::MiniCpmVision,
) -> Result<([Vec<i32>; 3], i64)> {
    let marker_ids = [
        markers.slice_start_token,
        markers.slice_end_token,
        vision.start_token,
        vision.end_token,
        markers.newline_token,
    ];
    let is_marker = |id: u32| marker_ids.contains(&id);
    let merge = vision.merge;

    let mut groups: Vec<VisualGroup> = Vec::new();
    let mut open: Option<(usize, usize)> = None;
    let mut previous_end = 0usize;
    let mut cursor = 0usize;
    while cursor < ids.len() {
        let current = modality[cursor];
        let start = cursor;
        while cursor < ids.len() && modality[cursor] == current {
            cursor += 1;
        }
        if current == 0 {
            continue;
        }
        if let Some((g, f)) = open
            && start > 0
            && ids[start - 1] == markers.slice_start_token
        {
            groups[g].frames[f].slices.push(start..cursor);
            previous_end = cursor;
            continue;
        }
        let frame = VisualFrame {
            thumb: start..cursor,
            slices: Vec::new(),
            end: 0,
        };
        let adjacent =
            !groups.is_empty() && ids[previous_end..start - 1].iter().all(|&id| is_marker(id));
        if adjacent {
            groups
                .last_mut()
                .context("visual group missing")?
                .frames
                .push(frame);
        } else {
            groups.push(VisualGroup {
                start: start - 1,
                end: 0,
                frames: vec![frame],
            });
        }
        let g = groups.len() - 1;
        let f = groups[g].frames.len() - 1;
        open = Some((g, f));
        previous_end = cursor;
    }
    for group in &mut groups {
        for frame in &mut group.frames {
            let mut end = frame.slices.last().map_or(frame.thumb.end, |s| s.end);
            while end < ids.len() && is_marker(ids[end]) {
                end += 1;
            }
            frame.end = end;
        }
        group.end = group
            .frames
            .last()
            .context("visual group without frames")?
            .end;
    }

    let seq = ids.len();
    let mut pos = [vec![0i64; seq], vec![0i64; seq], vec![0i64; seq]];
    let fill_run = |pos: &mut [Vec<i64>; 3], range: std::ops::Range<usize>, base: i64| {
        for (offset, index) in range.enumerate() {
            let value = base + offset as i64;
            pos[0][index] = value;
            pos[1][index] = value;
            pos[2][index] = value;
        }
    };
    let mut grid_index = 0usize;
    let mut current_pos = 0i64;
    let mut current_idx = 0usize;
    for group in &groups {
        if group.start > current_idx {
            fill_run(&mut pos, current_idx..group.start, current_pos);
            current_pos += (group.start - current_idx) as i64;
        }
        let mut frame_cursor = group.start;
        for frame in &group.frames {
            let thumb = *grids.get(grid_index).context("missing thumbnail grid")?;
            grid_index += 1;
            let frame_start = frame.thumb.start - 1;
            if frame_start > frame_cursor {
                fill_run(&mut pos, frame_cursor..frame_start, current_pos);
                current_pos += (frame_start - frame_cursor) as i64 + 1;
            }
            let frame_end = frame.end.min(group.end);
            let canvas_origin = current_pos;
            let halo = (canvas_origin - 1).max(0);
            let (mut canvas_h, mut canvas_w) = (thumb.h / merge, thumb.w / merge);
            let (num_rows, num_cols, slice_h, slice_w) = if frame.slices.is_empty() {
                (0usize, 0usize, 0u32, 0u32)
            } else {
                let mut num_cols = frame.slices.len();
                for k in 0..frame.slices.len() - 1 {
                    if frame.slices[k + 1].start - frame.slices[k].end > 2 {
                        num_cols = k + 1;
                        break;
                    }
                }
                let mut num_rows = frame.slices.len() / num_cols;
                if num_rows * num_cols != frame.slices.len() {
                    num_rows = 1;
                    num_cols = frame.slices.len();
                }
                let first = *grids.get(grid_index).context("missing slice grid")?;
                (num_rows, num_cols, first.h / merge, first.w / merge)
            };
            if num_rows > 0 {
                canvas_h = num_rows as u32 * slice_h;
                canvas_w = num_cols as u32 * slice_w;
            }
            for axis in &mut pos {
                for value in &mut axis[frame_start..frame_end] {
                    *value = canvas_origin;
                }
            }
            pos[1][frame_start] = halo;
            pos[2][frame_start] = halo;
            if frame.thumb.end < frame_end {
                pos[1][frame.thumb.end] = canvas_origin + i64::from(canvas_h);
                pos[2][frame.thumb.end] = canvas_origin + i64::from(canvas_w);
            }
            vision_canvas_positions(
                &mut pos,
                CanvasPlacement {
                    origin: canvas_origin,
                    grid: thumb,
                    canvas: (canvas_h, canvas_w),
                    offset: (0, 0),
                    merge,
                    range: frame.thumb.clone(),
                },
            )?;
            for (k, slice) in frame.slices.iter().enumerate() {
                let h_off = (k / num_cols) as u32 * slice_h;
                let w_off = (k % num_cols) as u32 * slice_w;
                let grid = *grids.get(grid_index).context("missing slice grid")?;
                grid_index += 1;
                let slice_end_h = grid.h / merge;
                let slice_end_w = grid.w / merge;
                let marker = slice.start - 1;
                if marker >= frame_start {
                    pos[1][marker] = canvas_origin + i64::from(h_off);
                    pos[2][marker] = canvas_origin + i64::from(w_off);
                }
                if slice.end < frame_end {
                    pos[1][slice.end] = canvas_origin + i64::from(h_off + slice_end_h) - 1;
                    pos[2][slice.end] = canvas_origin + i64::from(w_off + slice_end_w) - 1;
                }
                vision_canvas_positions(
                    &mut pos,
                    CanvasPlacement {
                        origin: canvas_origin,
                        grid,
                        canvas: (0, 0),
                        offset: (h_off, w_off),
                        merge,
                        range: slice.clone(),
                    },
                )?;
            }
            for k in 0..frame.slices.len().saturating_sub(1) {
                let gap_start = frame.slices[k].end;
                let gap_end = frame.slices[k + 1].start;
                if gap_end - gap_start <= 2 {
                    continue;
                }
                let boundary_h = i64::from((k / num_cols + 1) as u32 * slice_h) - 1;
                let right_edge_w = i64::from(num_cols as u32 * slice_w);
                let [_, rows, columns] = &mut pos;
                for (h, w) in rows[gap_start + 1..gap_end - 1]
                    .iter_mut()
                    .zip(&mut columns[gap_start + 1..gap_end - 1])
                {
                    *h = canvas_origin + boundary_h;
                    *w = canvas_origin + right_edge_w;
                }
            }
            current_pos = canvas_origin + i64::from(canvas_h.max(canvas_w)) + 1;
            frame_cursor = frame_end;
        }
        if frame_cursor < group.end {
            fill_run(&mut pos, frame_cursor..group.end, current_pos);
            current_pos += (group.end - frame_cursor) as i64;
        }
        current_idx = group.end;
    }
    if current_idx < seq {
        fill_run(&mut pos, current_idx..seq, current_pos);
    }
    ensure!(
        grid_index == grids.len(),
        "unused image grids: {grid_index} of {}",
        grids.len()
    );
    let max = pos
        .iter()
        .flatten()
        .max()
        .copied()
        .context("empty positions")?;
    let rope_delta = max + 1 - seq as i64;
    let mut axes = [Vec::new(), Vec::new(), Vec::new()];
    for (axis, values) in pos.into_iter().enumerate() {
        axes[axis] = values
            .into_iter()
            .map(|value| i32::try_from(value).context("mRoPE coordinate exceeds device range"))
            .collect::<Result<Vec<_>>>()?;
    }
    Ok((axes, rope_delta))
}

struct CanvasPlacement {
    origin: i64,
    grid: ImageGrid,
    canvas: (u32, u32),
    offset: (u32, u32),
    merge: u32,
    range: std::ops::Range<usize>,
}

fn vision_canvas_positions(pos: &mut [Vec<i64>; 3], placement: CanvasPlacement) -> Result<()> {
    let llm_h = placement.grid.h / placement.merge;
    let llm_w = placement.grid.w / placement.merge;
    ensure!(
        placement.range.len() == llm_h as usize * llm_w as usize,
        "crop token count does not match its grid"
    );
    let canvas_h = if placement.canvas.0 == 0 {
        llm_h
    } else {
        placement.canvas.0
    };
    let canvas_w = if placement.canvas.1 == 0 {
        llm_w
    } else {
        placement.canvas.1
    };
    let hs = linspace_round(canvas_h - 1, llm_h as usize);
    let ws = linspace_round(canvas_w - 1, llm_w as usize);
    let mut index = placement.range.start;
    for &h in &hs {
        for &w in &ws {
            pos[0][index] = placement.origin;
            pos[1][index] = placement.origin + h + i64::from(placement.offset.0);
            pos[2][index] = placement.origin + w + i64::from(placement.offset.1);
            index += 1;
        }
    }
    Ok(())
}

fn linspace_round(end: u32, len: usize) -> Vec<i64> {
    if len <= 1 {
        return vec![0];
    }
    let step = end as f32 / (len - 1) as f32;
    (0..len)
        .map(|i| (i as f32 * step).round_ties_even() as i64)
        .collect()
}

#[derive(Clone, Debug)]
pub struct VisionPositions {
    pub coordinates: Vec<[i32; 2]>,
    /// Corner-major, matching the model helper's [4, patches] tensors.
    pub bilinear_indices: [Vec<i32>; 4],
    pub bilinear_weights: [Vec<f32>; 4],
}

impl VisionPositions {
    pub fn new(
        spec: &VisionConfig,
        architecture: Architecture,
        grids: &[ImageGrid],
        row_limit: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(
                architecture,
                Architecture::Qwen35Text | Architecture::Qwen3Vl
            ),
            "vision positions require the Qwen tower"
        );
        spec.validate(architecture)?;
        let total = grids.iter().try_fold(0usize, |n, g| {
            n.checked_add(g.patch_rows()?)
                .context("vision position size overflow")
        })?;
        ensure!(
            total > 0 && total <= row_limit,
            "vision positions exceed patch row budget"
        );
        let mut result = Self {
            coordinates: Vec::with_capacity(total),
            bilinear_indices: std::array::from_fn(|_| Vec::with_capacity(total)),
            bilinear_weights: std::array::from_fn(|_| Vec::with_capacity(total)),
        };
        let side = spec.position_side as i32;
        let coordinate = |i: u32, n: u32| {
            let end = (side - 1) as f32;
            let step = end / (n - 1) as f32;
            if i < n / 2 {
                step * i as f32
            } else {
                (-step).mul_add((n - 1 - i) as f32, end)
            }
        };
        // Qwen3-VL (transformers 5.21 model definition): `src = f32(i * (side - 1)) / (n - 1)` and per-axis weights
        // `max(0, 1 - |src - floor - k|)`, k in {0, 1}. Q38: the linspace coordinate and `1 - d` / `d` weights.
        let closed_form = architecture == Architecture::Qwen3Vl;
        let closed = |i: u32, n: u32| (i as f32 * (side - 1) as f32) / (n.max(2) - 1) as f32;
        let axis_table = |n: u32| -> Vec<(i32, i32, f32, f32)> {
            let near = |d: f32| (1.0 - d.abs()).max(0.0);
            (0..n)
                .map(|i| {
                    let v = if closed_form {
                        closed(i, n)
                    } else {
                        coordinate(i, n)
                    };
                    let f = v as i32;
                    let c = (f + 1).min(side - 1);
                    let d = v - f as f32;
                    let (w0, w1) = if closed_form {
                        (near(d), near(d - 1.0))
                    } else {
                        (1.0 - d, d)
                    };
                    (f, c, w0, w1)
                })
                .collect()
        };
        for grid in grids {
            let y_table = axis_table(grid.h);
            let x_table = axis_table(grid.w);
            for block_y in 0..grid.h / 2 {
                for block_x in 0..grid.w / 2 {
                    for dy in 0..2 {
                        let y = block_y * 2 + dy;
                        let y_i32 = i32::try_from(y)?;
                        let (hf, hc, h0, h1) = y_table[y as usize];
                        let hf_row = hf * side;
                        let hc_row = hc * side;
                        for dx in 0..2 {
                            let x = block_x * 2 + dx;
                            result.coordinates.push([y_i32, i32::try_from(x)?]);
                            let (wf, wc, w0, w1) = x_table[x as usize];
                            let indices = [hf_row + wf, hf_row + wc, hc_row + wf, hc_row + wc];
                            let weights = [h0 * w0, h0 * w1, h1 * w0, h1 * w1];
                            for k in 0..4 {
                                result.bilinear_indices[k].push(indices[k]);
                                result.bilinear_weights[k].push(weights[k]);
                            }
                        }
                    }
                }
            }
        }
        Ok(result)
    }
}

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

#[cfg(test)]
mod loopvl_tests {
    use super::*;

    #[test]
    fn loopvl_compact_positions_and_media_bounds() -> Result<()> {
        for (h, w) in [(19, 29), (34, 60)] {
            let count = h * w;
            let begin = 7;
            let rows = begin + count + 22;
            let tokens = vec![1; rows];
            let mut modality = vec![0; rows];
            modality[begin..begin + count].fill(1);
            let pixels = vec![0.25; count * 588];
            let grids = [ImageGrid {
                t: 1,
                h: h as u32,
                w: w as u32,
            }];
            let input = MultimodalInput {
                audio: &[],
                input_ids: &tokens,
                modality_ids: &modality,
                pixel_values: &pixels,
                grids: &grids,
            };
            let plan = input.validate_loopvl(65536, 8192, rows + 32)?;
            for p in 0..count {
                assert_eq!(plan.axes[0][begin + p], (begin + p / w) as i32);
                assert_eq!(plan.axes[1][begin + p], (begin + p % w) as i32);
            }
            assert_eq!(plan.axes[0][begin + count], (begin + h.max(w)) as i32);
            assert_eq!(plan.decode_position(rows)?, (begin + h.max(w) + 22) as i32);
            assert_eq!(plan.slots()[0].tokens, begin..begin + count);
            assert!(input.validate_loopvl(65536, 8192, rows).is_err());
            assert!(
                MultimodalInput {
                    audio: &[],
                    pixel_values: &pixels[..pixels.len() - 1],
                    ..input
                }
                .validate_loopvl(65536, 8192, rows + 32)
                .is_err()
            );
            let mut invalid_modality = modality.clone();
            invalid_modality[begin + count] = 1;
            assert!(
                MultimodalInput {
                    audio: &[],
                    modality_ids: &invalid_modality,
                    ..input
                }
                .validate_loopvl(65536, 8192, rows + 32)
                .is_err()
            );
        }
        Ok(())
    }

    fn delegate_grid(width: u32, height: u32, minimum: u32, maximum: u32) -> Result<(u32, u32)> {
        let aspect = f64::from(height) / f64::from(width);
        let raw_area = f64::from(width) * f64::from(height);
        let min_pixels = f64::from(minimum) * 14.0 * 14.0 * 1.5;
        let max_pixels = f64::from(maximum) * 14.0 * 14.0 * 0.95;
        let target = if raw_area > max_pixels {
            (max_pixels / 1.0).max(min_pixels)
        } else {
            raw_area
        };
        let aligned = |area: f64, ceil: bool| {
            let w = (area / aspect).sqrt();
            let h = w * aspect;
            let align = |v: f64| {
                let units = if ceil {
                    (v / 14.0).ceil()
                } else {
                    (v / 14.0).round_ties_even()
                };
                (units as u32).max(1) * 14
            };
            (align(h), align(w))
        };
        let (mut h, mut w) = aligned(target, false);
        if f64::from(h * w) < min_pixels {
            let w_min = (min_pixels / aspect).sqrt();
            let h_min = w_min * aspect;
            h = ((h_min / 14.0).ceil() as u32).max(1) * 14;
            w = ((w_min / 14.0).ceil() as u32).max(1) * 14;
        }
        Ok((h / 14, w / 14))
    }

    fn dynamic_grid(width: u32, height: u32, minimum: u32, maximum: u32) -> Result<(u32, u32)> {
        ensure!(width > 0 && height > 0, "image extent");
        ensure!(minimum > 0 && maximum >= minimum, "visual token budget");
        let mut delegate_min = ((f64::from(minimum) / 1.5).floor() as u32).max(1);
        let mut delegate_max = ((f64::from(maximum) / 0.95).ceil() as u32).max(delegate_min);
        for _ in 0..12 {
            let (gh, gw) = delegate_grid(width, height, delegate_min, delegate_max)?;
            let count = gh * gw;
            if (minimum..=maximum).contains(&count) {
                return Ok((gh, gw));
            }
            if count > maximum {
                delegate_max = delegate_min.max(
                    (f64::from(delegate_max) * f64::from(maximum) / f64::from(count) * 0.98).floor()
                        as u32,
                );
            } else {
                delegate_min = delegate_max.min(
                    (f64::from(delegate_min) * f64::from(minimum) / f64::from(count) * 1.02).ceil()
                        as u32,
                );
            }
        }
        bail!("dynamic visual token budget did not converge")
    }

    fn pack_2x3(input: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; 6 * 588];
        for patch in 0..6 {
            let pr = patch / 3;
            let pc = patch % 3;
            for channel in 0..3 {
                for y in 0..14 {
                    for x in 0..14 {
                        let source = channel * 28 * 42 + (pr * 14 + y) * 42 + pc * 14 + x;
                        let target = patch * 588 + channel * 196 + y * 14 + x;
                        output[target] = input[source];
                    }
                }
            }
        }
        output
    }

    #[test]
    fn loopvl_dynamic_grid_and_patch_packing() -> Result<()> {
        assert_eq!(dynamic_grid(406, 266, 256, 2048)?, (19, 29));
        assert_eq!(dynamic_grid(840, 476, 256, 2048)?, (34, 60));
        for &(w, h) in &[(17, 4099), (4099, 17), (28, 28)] {
            let (gh, gw) = dynamic_grid(w, h, 256, 2048)?;
            assert!((256..=2048).contains(&(gh * gw)));
        }
        assert!(dynamic_grid(0, 28, 256, 2048).is_err());
        let input: Vec<f32> = (0..3 * 28 * 42).map(|v| v as f32).collect();
        let packed = pack_2x3(&input);
        for patch in 0..6 {
            for channel in 0..3 {
                for y in 0..14 {
                    for x in 0..14 {
                        let source =
                            channel * 28 * 42 + (patch / 3 * 14 + y) * 42 + patch % 3 * 14 + x;
                        let target = patch * 588 + channel * 196 + y * 14 + x;
                        assert_eq!(packed[target], input[source]);
                    }
                }
            }
        }
        println!("PASS loopvl_dynamic_grid grids=19x29,34x60 patch_rows=6x588");
        Ok(())
    }

    #[test]
    fn dinov3_rope_table_matches_model_definition() -> Result<()> {
        let table = super::dinov3_rope_table_bf16(5, 64, 64, 64, 100.0)?;
        assert_eq!(table.len(), 4101 * 64);
        for row in 0..5 {
            for col in 0..32 {
                assert_eq!(table[row * 64 + col].to_bits(), 0x3f80);
            }
            for col in 32..64 {
                assert_eq!(table[row * 64 + col].to_bits(), 0x0000);
            }
        }
        let expected_row5_cos: [u16; 8] = [
            0x3f7f, 0xbd98, 0xbf72, 0xbf5c, 0xbec0, 0x3dd5, 0x3ee8, 0x3f2e,
        ];
        let expected_row5_sin: [u16; 8] = [
            0x3dc9, 0x3f7f, 0x3ea9, 0xbf02, 0xbf6d, 0xbf7f, 0xbf64, 0xbf3c,
        ];
        let expected_row4100_sin: [u16; 8] = [
            0xbdc9, 0xbf7f, 0xbea9, 0x3f02, 0x3f6d, 0x3f7f, 0x3f64, 0x3f3c,
        ];
        for i in 0..8 {
            assert_eq!(table[5 * 64 + i].to_bits(), expected_row5_cos[i]);
            assert_eq!(table[5 * 64 + 32 + i].to_bits(), expected_row5_sin[i]);
            assert_eq!(table[4100 * 64 + i].to_bits(), expected_row5_cos[i]);
            assert_eq!(table[4100 * 64 + 32 + i].to_bits(), expected_row4100_sin[i]);
        }
        let fnv1a64 = |items: &[half::bf16]| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for v in items {
                for b in v.to_bits().to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
            h
        };
        assert_eq!(fnv1a64(&table), 0x328d_0244_c944_5525);
        let wrong_theta = super::dinov3_rope_table_bf16(5, 64, 64, 64, 10000.0)?;
        assert_ne!(fnv1a64(&wrong_theta), 0x328d_0244_c944_5525);
        Ok(())
    }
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
    let pixels = crate::serve::image::resize_lanczos(
        input,
        [height, width, 4],
        [h, w],
        crate::serve::image::ResizeRounding::Fixed22,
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

#[cfg(test)]
mod resampling_tests {
    use super::*;

    #[test]
    #[ignore = "CPU definition fixtures; set FF_HI3D_IMAGE_FIXTURES"]
    fn hi3d_preparation_matches_definition() -> Result<()> {
        let root = std::path::PathBuf::from(
            std::env::var_os("FF_HI3D_IMAGE_FIXTURES").context("FF_HI3D_IMAGE_FIXTURES")?,
        );
        let frozen: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
        ensure!(
            frozen["scope"] == "encoder62_preparation37"
                && frozen["preparation"]
                    .as_object()
                    .is_some_and(|v| v.len() == 37),
            "complete preparation freeze required before candidate"
        );
        let source_bytes = std::fs::read(root.join("cpu-r2/inputs.safetensors"))?;
        let source = safetensors::SafeTensors::deserialize(&source_bytes)?;
        let anchor_bytes = std::fs::read(root.join("preparation-anchor.safetensors"))?;
        let anchor = safetensors::SafeTensors::deserialize(&anchor_bytes)?;
        let rows: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("selected-rows.json"))?)?;
        let read_f32 = |t: safetensors::tensor::TensorView<'_>| -> Result<Vec<f32>> {
            ensure!(
                t.dtype() == safetensors::Dtype::F32,
                "preparation tensor dtype"
            );
            Ok(t.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect())
        };
        let score = |name: &str, actual: &[f32], control: bool| -> Result<usize> {
            let mut defects = 0;
            let expected = read_f32(anchor.tensor(name)?)?;
            ensure!(
                expected.len() == actual.len() && actual.iter().all(|v| v.is_finite()),
                "preparation numeric extent/value"
            );
            let (max, sum) =
                actual
                    .iter()
                    .zip(&expected)
                    .fold((0f64, 0f64), |(max, sum), (&a, &b)| {
                        let d = f64::from(a) - f64::from(b);
                        (max.max(d.abs()), sum + d * d)
                    });
            for (metric, value) in [
                ("max_abs", max),
                ("rmse", (sum / actual.len() as f64).sqrt()),
            ] {
                let bound = frozen["preparation"][name]["bounds"][metric]
                    .as_f64()
                    .context("preparation frozen bound missing")?;
                let defect = if control {
                    value <= 10.0 * bound
                } else {
                    value > bound
                };
                defects += usize::from(defect);
                println!(
                    "N5_M2A_PREPARATION cell={name} metric={metric} value={value:.15e} bound={bound:.15e} control={control} result={}",
                    if defect { "DEFECT" } else { "PASS" }
                );
            }
            Ok(defects)
        };
        let mut defects = 0;
        let mut cases = 0;
        for name in anchor
            .names()
            .into_iter()
            .filter_map(|s| s.strip_suffix(".prepared"))
        {
            let rgba = source.tensor(&format!("{name}.rgba"))?;
            let orientation = source.tensor(&format!("{name}.orientation"))?;
            let orientation = u8::try_from(i32::from_le_bytes(orientation.data().try_into()?))?;
            let (rgb, shape) =
                prepare_rgba_white(rgba.data(), [rgba.shape()[0], rgba.shape()[1]], orientation)?;
            let expected = anchor.tensor(&format!("{name}.prepared"))?;
            ensure!(
                shape == expected.shape()[..2] && rgb.len() == expected.data().len(),
                "definition prepared extent mismatch {name}"
            );
            let mismatches = rgb
                .iter()
                .zip(expected.data())
                .filter(|(a, b)| a != b)
                .count();
            defects += usize::from(mismatches > 0);
            println!("N5_M2A_PREPARATION_EXACT cell={name}.prepared mismatches={mismatches}");
            let lanczos = crate::serve::image::resize_lanczos(
                &rgb,
                [shape[0], shape[1], 3],
                [224, 224],
                crate::serve::image::ResizeRounding::Fixed22,
            )?;
            let expected = anchor.tensor(&format!("{name}.lanczos"))?;
            ensure!(
                lanczos.len() == expected.data().len(),
                "definition Lanczos extent mismatch"
            );
            let mismatches = lanczos
                .iter()
                .zip(expected.data())
                .filter(|(a, b)| a != b)
                .count();
            defects += usize::from(mismatches > 0);
            println!("N5_M2A_PREPARATION_EXACT cell={name}.lanczos mismatches={mismatches}");
            let values = rgb
                .iter()
                .map(|&x| f32::from(x) / 255.0)
                .collect::<Vec<_>>();
            let values = resize_bilinear_chw_f32(&values, [shape[0], shape[1], 3], [756, 756])?;
            let key = format!("{name}.bilinear");
            let ids = rows[&key]
                .as_array()
                .context("bilinear sample rows missing")?;
            let selected = |swap: bool| -> Result<Vec<f32>> {
                let mut out = Vec::with_capacity(ids.len() * 3);
                for id in ids {
                    let id = usize::try_from(id.as_u64().context("bilinear sample row")?)?;
                    let index = if swap { id % 756 * 756 + id / 756 } else { id };
                    for c in 0..3 {
                        out.push(values[c * 756 * 756 + index]);
                    }
                }
                Ok(out)
            };
            defects += score(&key, &selected(false)?, false)?;
            if frozen["preparation"][&key]["control"]["affected"] == true {
                defects += score(&key, &selected(true)?, true)?;
            }
            cases += 1;
        }
        let position = read_f32(source.tensor("position.source")?)?;
        let resized = resize_bicubic_hwc_f32(&position[1024..], [37, 37, 1024], [54, 54])?;
        let mut selected = [Vec::new(), Vec::new()];
        for id in rows["position.bicubic"]
            .as_array()
            .context("position sample rows missing")?
        {
            let id = usize::try_from(id.as_u64().context("position sample row")?)?;
            for (swap, out) in selected.iter_mut().enumerate() {
                let index = if swap == 0 {
                    id
                } else {
                    id % 54 * 54 + id / 54
                };
                out.extend_from_slice(&resized[index * 1024..(index + 1) * 1024]);
            }
        }
        defects += score("position.bicubic", &selected[0], false)?;
        defects += score("position.bicubic", &selected[1], true)?;
        ensure!(cases == 12, "preparation cases unexecuted");
        println!(
            "N5_M2A_PREPARATION {} cases={cases} defects={defects} prepared_and_lanczos=exact_comparison spatial_lookup_control=true",
            if defects == 0 { "PASS" } else { "DEFECT" }
        );
        ensure!(defects == 0, "finite preparation candidate defects");
        Ok(())
    }

    #[test]
    #[ignore = "CPU publisher RGBA/Lanczos fixtures; set FF_PIXAL_CONDITIONING_ROOT"]
    fn pixal_preprocessing_matches_publisher_bytes() -> Result<()> {
        let root = std::path::PathBuf::from(
            std::env::var_os("FF_PIXAL_CONDITIONING_ROOT").context("FF_PIXAL_CONDITIONING_ROOT")?,
        );
        let bytes = std::fs::read(root.join("gate-inputs.safetensors"))?;
        let inputs = safetensors::SafeTensors::deserialize(&bytes)?;
        for name in ["cottage", "robot_crab"] {
            let rgba = inputs.tensor(&format!("{name}-rgba"))?;
            let (rgb, shape) = rgba_foreground_crop(rgba.data(), rgba.shape()[1], rgba.shape()[0])?;
            let expected = inputs.tensor(&format!("{name}-prepared"))?;
            ensure!(
                shape == expected.shape()[..2] && rgb == expected.data(),
                "publisher crop mismatch {name}"
            );
            for side in [512, 1024] {
                let resized = crate::serve::image::resize_lanczos(
                    &rgb,
                    [shape[0], shape[1], 3],
                    [side, side],
                    crate::serve::image::ResizeRounding::Fixed22,
                )?;
                let expected = inputs.tensor(&format!("{name}-rgb{side}"))?;
                let mismatches = resized
                    .iter()
                    .zip(expected.data())
                    .filter(|(a, b)| a != b)
                    .count();
                ensure!(
                    mismatches == 0,
                    "publisher RGB Lanczos mismatch {name}/{side}: {mismatches} bytes"
                );
            }
        }
        let expected = inputs.tensor("mv-image")?;
        for view in 0..4 {
            let rgba = inputs.tensor(&format!("mv-{view}-rgba"))?;
            let resized = crate::serve::image::resize_lanczos(
                rgba.data(),
                [rgba.shape()[0], rgba.shape()[1], 4],
                [512, 512],
                crate::serve::image::ResizeRounding::Fixed22,
            )?;
            let mut mismatches = 0;
            for (i, pixel) in resized.as_chunks::<4>().0.iter().enumerate() {
                for (c, &byte) in pixel[..3].iter().enumerate() {
                    let value = (f32::from(byte) / 255.0) * (f32::from(pixel[3]) / 255.0);
                    let offset = ((view * 512 * 512 + i) * 3 + c) * 4;
                    let golden =
                        f32::from_le_bytes(expected.data()[offset..offset + 4].try_into()?);
                    mismatches += usize::from(value.to_bits() != golden.to_bits());
                }
            }
            ensure!(
                mismatches == 0,
                "publisher multi-view alpha mismatch view={view}: {mismatches} values"
            );
        }
        println!(
            "PASS PIXAL_PREPROCESSING single_media=2 rgb_resizes=4 multi_media=4 mismatched_bytes=0 mismatched_f32_bits=0"
        );
        Ok(())
    }

    #[test]
    fn bf16_finiteness_separable_bicubic_and_extreme_aspect_crop_are_exact() -> Result<()> {
        // Exhaustive boundary verification of integer is_bf16_finite against half::bf16::from_f32.
        for bits in [
            0x0000_0000u32,
            0x8000_0000,
            0x0000_0001,
            0x7F7F_0000,
            0x7F7F_7FFE,
            0x7F7F_7FFF,
            0x7F7F_8000,
            0x7F7F_8001,
            0x7F7F_FFFF,
            0x7F80_0000,
            0x7FC0_0000,
            0xFF7F_7FFF,
            0xFF7F_8000,
            0xFF80_0000,
            0xFFC0_0000,
        ] {
            let v = f32::from_bits(bits);
            assert_eq!(
                is_bf16_finite(v),
                v.is_finite() && half::bf16::from_f32(v).is_finite(),
                "is_bf16_finite mismatch at 0x{bits:08x}"
            );
        }

        // Separable resize_bicubic_hwc_f32 matches direct 2D 4x4 formula bit-for-bit.
        let (h, w, c, oh, ow) = (17usize, 19usize, 32usize, 24usize, 23usize);
        let input: Vec<f32> = (0..h * w * c)
            .map(|i| ((i.wrapping_mul(37) % 199) as f32 - 99.0) * 0.01)
            .collect();
        let fast = resize_bicubic_hwc_f32(&input, [h, w, c], [oh, ow])?;
        let coeff = |v: f32| {
            let x = v.abs();
            if x <= 1.0 {
                (1.25 * x - 2.25) * x * x + 1.0
            } else if x < 2.0 {
                ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0
            } else {
                0.0
            }
        };
        let mut expected = vec![0.0f32; oh * ow * c];
        for y in 0..oh {
            let sy = (y as f32 + 0.5) * (h as f32 / oh as f32) - 0.5;
            let iy = sy.floor() as isize;
            let wy: [f32; 4] = std::array::from_fn(|i| coeff(sy - (iy + i as isize - 1) as f32));
            for x in 0..ow {
                let sx = (x as f32 + 0.5) * (w as f32 / ow as f32) - 0.5;
                let ix = sx.floor() as isize;
                let wx: [f32; 4] =
                    std::array::from_fn(|i| coeff(sx - (ix + i as isize - 1) as f32));
                for ch in 0..c {
                    let mut val = 0.0f32;
                    for (j, &cy) in wy.iter().enumerate() {
                        let yy = (iy + j as isize - 1).clamp(0, h as isize - 1) as usize;
                        let mut row = 0.0f32;
                        for (i, &cx) in wx.iter().enumerate() {
                            let xx = (ix + i as isize - 1).clamp(0, w as isize - 1) as usize;
                            row += input[(yy * w + xx) * c + ch] * cx;
                        }
                        val += row * cy;
                    }
                    expected[(y * ow + x) * c + ch] = val;
                }
            }
        }
        for (idx, (a, b)) in fast.iter().zip(&expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "bicubic bit mismatch at {idx}");
        }

        // Extreme 2048x1 aspect ratio must not truncate height to 0 in rgba_foreground_crop.
        let mut strip = vec![0u8; 2048 * 4];
        for x in 100..116 {
            strip[x * 4..x * 4 + 4].copy_from_slice(&[200, 100, 50, 255]);
        }
        let (_, [out_h, out_w]) = rgba_foreground_crop(&strip, 2048, 1)?;
        assert!(out_h > 0 && out_w > 0);
        Ok(())
    }
}
