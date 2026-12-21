use super::*;
use crate::model_spec::VisionConfig;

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

pub(super) fn mini_cpm_canvas(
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
        // transformers 5.21 vision_utils: src = f32(i * (side - 1)) / (n - 1), w_k = max(0, 1 - |src - floor - k|).
        let side = spec.position_side as i32;
        let axis_table = |n: u32| -> Vec<(i32, i32, f32, f32)> {
            let near = |d: f32| (1.0 - d.abs()).max(0.0);
            (0..n)
                .map(|i| {
                    let v = (i as f32 * (side - 1) as f32) / (n.max(2) - 1) as f32;
                    let f = v as i32;
                    let c = (f + 1).min(side - 1);
                    let d = v - f as f32;
                    (f, c, near(d), near(d - 1.0))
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
