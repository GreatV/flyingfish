use super::resize::{checked_pixels, resize_bicubic, smart_resize};
use super::*;

fn pack_qwen_pair(f0: &[u8], f1: &[u8], width: usize, height: usize) -> Vec<f32> {
    let (gh, gw) = (height / 16, width / 16);
    let (group_rows, group_cols) = (gh / 2, gw / 2);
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
                        let (base_row, base_col) =
                            ((group_y * 2 + merge_y) * 16, (group_x * 2 + merge_x) * 16);
                        for (t, src) in [(0usize, f0), (256, f1)] {
                            for y in 0..16 {
                                let (off, d) =
                                    (((base_row + y) * width + base_col) * 3, t + y * 16);
                                for x in 0..16 {
                                    let p = off + x * 3;
                                    for c in 0..3 {
                                        p_out[c * 512 + d + x] = lut[src[p + c] as usize];
                                    }
                                }
                            }
                        }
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
    pixels
}

pub(super) fn qwen_prepare_rgb(image: &RgbImage, config: &QwenConfig) -> Result<PackedImage> {
    let (h, w) = smart_resize(
        image.height,
        image.width,
        config.size.shortest_edge,
        config.size.longest_edge,
    )?;
    let resized = resize_bicubic(image, w, h);
    let grid = ImageGrid {
        t: 1,
        h: (h / 16) as u32,
        w: (w / 16) as u32,
    };
    Ok(PackedImage {
        grids: vec![grid],
        rows: 0,
        cols: 0,
        pixel_values: pack_qwen_pair(&resized, &resized, w, h),
    })
}

/// Packs `[n, h, w, 3]` u8 RGB frames (multiples of 32) into Qwen3-VL temporal pairs.
pub fn qwen_pack_video_frames(
    rgb: &[u8],
    (n, w, h): (usize, usize, usize),
) -> Result<(Vec<f32>, Vec<ImageGrid>)> {
    let fb = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(3))
        .with_context(|| format!("video frame byte size overflow for {w}x{h}"))?;
    let expected = n
        .checked_mul(fb)
        .with_context(|| format!("video buffer byte size overflow for {n}x{w}x{h}"))?;
    ensure!(
        n > 0 && w > 0 && h > 0 && w.is_multiple_of(32) && h.is_multiple_of(32),
        "qwen_pack_video_frames requires non-empty 32-aligned dimensions, got {n} frames of {w}x{h}"
    );
    ensure!(
        rgb.len() == expected,
        "qwen_pack_video_frames received {} bytes, expected {expected} for {n} frames of {w}x{h}",
        rgb.len()
    );
    let (pairs, grid) = (
        n.div_ceil(2),
        ImageGrid {
            t: 1,
            h: (h / 16) as u32,
            w: (w / 16) as u32,
        },
    );
    let mut pixels = Vec::with_capacity(pairs * w * h * 6);
    for p in 0..pairs {
        let (a, b) = (2 * p * fb, (2 * p + 1).min(n - 1) * fb);
        pixels.extend_from_slice(&pack_qwen_pair(&rgb[a..a + fb], &rgb[b..b + fb], w, h));
    }
    Ok((pixels, vec![grid; pairs]))
}

pub(super) fn mini_cpm_prepare_rgb(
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
        std::array::from_fn(|v| (v as f32 - mean[c] * 255.0) / (std[c] * 255.0))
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

pub(super) fn mini_cpm_grids(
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
pub(super) fn visual_unit_tokens(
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

pub(super) fn expand_qwen(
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

pub(super) fn expand_mini_cpm(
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
