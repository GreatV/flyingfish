use super::*;

/// Converts ImageNet-normalized BF16 `[3, frames, height, width]` video canvas to F32-denormalized
/// RGB8 `[frames, height, width, 3]` clamped to `[0, 1]`.
pub fn video_rgb8(canvas_bf16: &[bf16], frames: usize, extent: [usize; 2]) -> Result<Vec<u8>> {
    let [height, width] = extent;
    let frame_plane = height
        .checked_mul(width)
        .context("video_rgb8 spatial extent overflow")?;
    let plane = frames
        .checked_mul(frame_plane)
        .context("video_rgb8 frame extent overflow")?;
    let workers = if plane >= VIDEO_RGB8_PARALLEL_MIN_PLANE {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(32)
    } else {
        1
    };
    video_rgb8_with_workers(canvas_bf16, frames, extent, workers)
}

pub(super) fn video_rgb8_with_workers(
    canvas_bf16: &[bf16],
    frames: usize,
    extent: [usize; 2],
    workers: usize,
) -> Result<Vec<u8>> {
    let [height, width] = extent;
    let frame_plane = height
        .checked_mul(width)
        .context("video_rgb8 spatial extent overflow")?;
    let plane = frames
        .checked_mul(frame_plane)
        .context("video_rgb8 frame extent overflow")?;
    let total = plane
        .checked_mul(3)
        .context("video_rgb8 RGB buffer length overflow")?;
    ensure!(
        canvas_bf16.len() == total,
        "video_rgb8 input len {} != {total}",
        canvas_bf16.len(),
    );
    if plane == 0 {
        return Ok(Vec::new());
    }
    let mean = VAE_PIXEL_MEAN.map(|v| v as f32);
    let std = VAE_PIXEL_STD.map(|v| v as f32);
    let (r_plane, gb_planes) = canvas_bf16.split_at(plane);
    let (g_plane, b_plane) = gb_planes.split_at(plane);
    let mut rgb = vec![0u8; total];
    let workers = workers.clamp(1, plane);
    if workers <= 1 {
        convert_rgb8_chunk(r_plane, g_plane, b_plane, &mut rgb, mean, std)?;
    } else {
        let chunk_pixels = plane.div_ceil(workers);
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(workers);
            for (((rc, gc), bc), dst_c) in r_plane
                .chunks(chunk_pixels)
                .zip(g_plane.chunks(chunk_pixels))
                .zip(b_plane.chunks(chunk_pixels))
                .zip(rgb.chunks_mut(chunk_pixels * 3))
            {
                handles.push(scope.spawn(move || convert_rgb8_chunk(rc, gc, bc, dst_c, mean, std)));
            }
            for h in handles {
                h.join()
                    .map_err(|_| anyhow::anyhow!("video_rgb8 worker panicked"))??;
            }
            Ok(())
        })?;
    }
    Ok(rgb)
}

fn convert_rgb8_chunk(
    r: &[bf16],
    g: &[bf16],
    b: &[bf16],
    dst: &mut [u8],
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<()> {
    let (pixels, rem) = dst.as_chunks_mut::<3>();
    debug_assert!(
        rem.is_empty() && pixels.len() == r.len() && r.len() == g.len() && r.len() == b.len()
    );
    for (((&rv, &gv), &bv), out) in r.iter().zip(g).zip(b).zip(pixels) {
        let vr = rv.to_f32() * std[0] + mean[0];
        let vg = gv.to_f32() * std[1] + mean[1];
        let vb = bv.to_f32() * std[2] + mean[2];
        ensure!(
            vr.is_finite() && vg.is_finite() && vb.is_finite(),
            "video_rgb8 encountered non-finite pixel"
        );
        out[0] = (vr.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[1] = (vg.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[2] = (vb.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    Ok(())
}

fn bf16_chunk_is_finite(slice: &[bf16]) -> bool {
    slice.iter().all(|v| (v.to_bits() & 0x7f80) != 0x7f80)
}

pub(super) fn check_bf16_slice_finite(data: &[bf16], context: &str) -> Result<()> {
    let finite = if data.len() < PARALLEL_FINITE_MIN_ELEMS {
        bf16_chunk_is_finite(data)
    } else {
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(32);
        if workers <= 1 {
            bf16_chunk_is_finite(data)
        } else {
            let chunk_len = data.len().div_ceil(workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for chunk in data.chunks(chunk_len) {
                    handles.push(scope.spawn(move || bf16_chunk_is_finite(chunk)));
                }
                super::super::dit_block::join_bool_workers(handles, context)
            })?
        }
    };
    ensure!(finite, "{context} contains non-finite value");
    Ok(())
}

pub(super) fn validate_patches_bf16(patches_bf16: &[bf16], expected_len: usize) -> Result<()> {
    ensure!(
        patches_bf16.len() == expected_len,
        "video VAE patches_bf16 len {} != expected {expected_len}",
        patches_bf16.len()
    );
    check_bf16_slice_finite(patches_bf16, "video VAE post_exec output")
}

/// Unpatchifies `[lf*lh*lw, C*tr*sr*sr]` BF16 tile output into planar `[C * (lf*tr), lh*sr, lw*sr]` BF16,
/// skipping frames where `keep_frame(frame)` is `false`.
pub(super) fn unpatchify_video_tile_bf16_filtered(
    patches: &[bf16],
    planar: &mut [bf16],
    (lf, lh, lw): (usize, usize, usize),
    (channels, tr, sr): (usize, usize, usize),
    keep_frame: impl Fn(usize) -> bool,
) {
    let clip_frames = lf * tr;
    let tile_h = lh * sr;
    let tile_w = lw * sr;
    let tile_plane = tile_h * tile_w;
    let patch_w = channels * tr * sr * sr;
    let spatial_patch = sr * sr;
    for lt in 0..lf {
        for ly in 0..lh {
            for lx in 0..lw {
                let p_idx = (lt * lh + ly) * lw + lx;
                let mut src = p_idx * patch_w;
                for c in 0..channels {
                    for pt in 0..tr {
                        let frame = lt * tr + pt;
                        if !keep_frame(frame) {
                            src += spatial_patch;
                            continue;
                        }
                        let plane_base = (c * clip_frames + frame) * tile_plane;
                        for py in 0..sr {
                            let row_base = plane_base + (ly * sr + py) * tile_w + lx * sr;
                            planar[row_base..row_base + sr]
                                .copy_from_slice(&patches[src..src + sr]);
                            src += sr;
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn unpatchify_video_batch_filtered(
    batch_src: &[bf16],
    batch_dst: &mut [bf16],
    active: usize,
    latent: (usize, usize, usize),
    ratios: (usize, usize, usize),
    (pre, lead, has_token_drop): (usize, usize, bool),
) {
    if active == 0 {
        return;
    }
    let tile_patch_elems = batch_src.len() / active;
    let tile_elems = batch_dst.len() / active;
    if tile_patch_elems == 0 || tile_elems == 0 {
        return;
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(active)
        .min(32);
    if workers <= 1 {
        for (src_tile, dst_tile) in batch_src
            .chunks_exact(tile_patch_elems)
            .zip(batch_dst.chunks_exact_mut(tile_elems))
        {
            unpatchify_video_tile_bf16_filtered(src_tile, dst_tile, latent, ratios, |f| {
                (pre..lead).contains(&f) || (has_token_drop && f >= lead + pre)
            });
        }
    } else {
        let tiles_per_worker = active.div_ceil(workers);
        std::thread::scope(|scope| {
            for (src_grp, dst_grp) in batch_src
                .chunks(tiles_per_worker * tile_patch_elems)
                .zip(batch_dst.chunks_mut(tiles_per_worker * tile_elems))
            {
                scope.spawn(move || {
                    for (src_tile, dst_tile) in src_grp
                        .chunks_exact(tile_patch_elems)
                        .zip(dst_grp.chunks_exact_mut(tile_elems))
                    {
                        unpatchify_video_tile_bf16_filtered(
                            src_tile,
                            dst_tile,
                            latent,
                            ratios,
                            |f| (pre..lead).contains(&f) || (has_token_drop && f >= lead + pre),
                        );
                    }
                });
            }
        });
    }
}

#[derive(Clone, Copy)]
pub(in crate::backend::tpu) struct BlendWeights {
    inv: f32,
    w: f32,
}

impl BlendWeights {
    pub(in crate::backend::tpu) fn new(position: usize, extent: usize) -> Self {
        let p = bf16::from_f32(position as f32).to_f32();
        let w = bf16::from_f32(p / extent as f32);
        let inv = bf16::from_f32(1.0_f32 - w.to_f32());
        Self {
            inv: inv.to_f32(),
            w: w.to_f32(),
        }
    }

    #[cfg(test)]
    fn swapped(self) -> Self {
        Self {
            inv: self.w,
            w: self.inv,
        }
    }

    #[inline(always)]
    pub(in crate::backend::tpu) fn apply(self, a: bf16, b: bf16) -> bf16 {
        let ta = bf16::from_f32(a.to_f32() * self.inv);
        let tb = bf16::from_f32(b.to_f32() * self.w);
        bf16::from_f32(ta.to_f32() + tb.to_f32())
    }
}

#[derive(Clone, Copy)]
struct RowStitchInfo {
    r: usize,
    y: usize,
    above_y: usize,
    vert_blend: Option<BlendWeights>,
}

#[derive(Clone, Copy)]
struct ColStitchSegment {
    c_tile: usize,
    x_out_start: usize,
    x_local_start: usize,
    len: usize,
    left_x_start: usize,
    horiz_offset: Option<usize>,
}

#[derive(Clone, Copy)]
struct TilePlaneSource<'a> {
    raw_tiles: &'a [bf16],
    tile_stride: usize,
    plane_off: usize,
}

pub(super) struct SpatialStitchPlan {
    rows: usize,
    cols: usize,
    tile_w: usize,
    canvas_w: usize,
    row_info: Vec<RowStitchInfo>,
    col_segments: Vec<ColStitchSegment>,
    horiz_weights: Vec<BlendWeights>,
}

impl SpatialStitchPlan {
    pub(super) fn new(tiles: &VaeTiles, canvas_extent: [usize; 2]) -> Result<Self> {
        #[cfg(not(test))]
        {
            Self::build(tiles, canvas_extent)
        }
        #[cfg(test)]
        {
            Self::build(tiles, canvas_extent, false)
        }
    }

    #[cfg(test)]
    pub(super) fn new_reversed(tiles: &VaeTiles, canvas_extent: [usize; 2]) -> Result<Self> {
        Self::build(tiles, canvas_extent, true)
    }

    fn build(
        tiles: &VaeTiles,
        canvas_extent: [usize; 2],
        #[cfg(test)] reverse: bool,
    ) -> Result<Self> {
        let [canvas_h, canvas_w] = canvas_extent;
        let rows = tiles.rows.0.len();
        let cols = tiles.cols.0.len();
        let tile_h = tiles.height;
        let tile_w = tiles.width;
        let row_starts = &tiles.rows.0;
        let row_overlaps = &tiles.rows.1;
        let col_starts = &tiles.cols.0;
        let col_overlaps = &tiles.cols.1;
        super::super::minimax_h3::validate_stitch_axis(
            row_starts,
            row_overlaps,
            tile_h,
            canvas_h,
            "row",
        )?;
        super::super::minimax_h3::validate_stitch_axis(
            col_starts,
            col_overlaps,
            tile_w,
            canvas_w,
            "col",
        )?;

        let mut row_info = Vec::with_capacity(canvas_h);
        let mut r = 0usize;
        for y_out in 0..canvas_h {
            while r + 1 < rows && row_starts[r + 1] <= y_out {
                r += 1;
            }
            let y = y_out - row_starts[r];
            ensure!(
                y < tile_h,
                "canvas row {y_out} exceeds tile {r} height {tile_h} (start {})",
                row_starts[r]
            );
            let (above_y, vert_blend) = if r > 0 && y < row_overlaps[r - 1] {
                let ov = row_overlaps[r - 1];
                #[cfg(not(test))]
                let bw = BlendWeights::new(y, ov);
                #[cfg(test)]
                let bw = {
                    let w = BlendWeights::new(y, ov);
                    if reverse { w.swapped() } else { w }
                };
                (tile_h - ov + y, Some(bw))
            } else {
                (0, None)
            };
            row_info.push(RowStitchInfo {
                r,
                y,
                above_y,
                vert_blend,
            });
        }

        let mut col_segments = Vec::with_capacity(cols * 2);
        let mut horiz_weights = Vec::new();
        for c_tile in 0..cols {
            let x_out_begin = col_starts[c_tile];
            let x_out_end = if c_tile + 1 < cols {
                col_starts[c_tile + 1]
            } else {
                canvas_w
            };
            let span = x_out_end - x_out_begin;
            ensure!(
                span <= tile_w,
                "canvas column span {x_out_begin}..{x_out_end} exceeds tile width {tile_w}"
            );
            if c_tile > 0 {
                let ov = col_overlaps[c_tile - 1];
                let blend_len = ov.min(span);
                if blend_len > 0 {
                    let h_off = horiz_weights.len();
                    for x in 0..blend_len {
                        #[cfg(not(test))]
                        let bw = BlendWeights::new(x, ov);
                        #[cfg(test)]
                        let bw = {
                            let w = BlendWeights::new(x, ov);
                            if reverse { w.swapped() } else { w }
                        };
                        horiz_weights.push(bw);
                    }
                    col_segments.push(ColStitchSegment {
                        c_tile,
                        x_out_start: x_out_begin,
                        x_local_start: 0,
                        len: blend_len,
                        left_x_start: tile_w - ov,
                        horiz_offset: Some(h_off),
                    });
                }
                if blend_len < span {
                    col_segments.push(ColStitchSegment {
                        c_tile,
                        x_out_start: x_out_begin + blend_len,
                        x_local_start: blend_len,
                        len: span - blend_len,
                        left_x_start: 0,
                        horiz_offset: None,
                    });
                }
            } else {
                col_segments.push(ColStitchSegment {
                    c_tile: 0,
                    x_out_start: x_out_begin,
                    x_local_start: 0,
                    len: span,
                    left_x_start: 0,
                    horiz_offset: None,
                });
            }
        }

        Ok(Self {
            rows,
            cols,
            tile_w,
            canvas_w,
            row_info,
            col_segments,
            horiz_weights,
        })
    }

    fn canvas_h(&self) -> usize {
        self.row_info.len()
    }

    fn stitch_plane(
        &self,
        src: TilePlaneSource<'_>,
        dst: &mut [bf16],
        temporal: Option<(BlendWeights, &[bf16])>,
    ) {
        let canvas_w = self.canvas_w;
        match temporal {
            None => {
                for (&row, out_row) in self.row_info.iter().zip(dst.chunks_exact_mut(canvas_w)) {
                    self.stitch_row(row, src, out_row, None);
                }
            }
            Some((tb, prev_plane)) => {
                for ((&row, out_row), prev_row) in self
                    .row_info
                    .iter()
                    .zip(dst.chunks_exact_mut(canvas_w))
                    .zip(prev_plane.chunks_exact(canvas_w))
                {
                    self.stitch_row(row, src, out_row, Some((tb, prev_row)));
                }
            }
        }
    }

    fn stitch_row(
        &self,
        row: RowStitchInfo,
        src: TilePlaneSource<'_>,
        out_row: &mut [bf16],
        temporal: Option<(BlendWeights, &[bf16])>,
    ) {
        let cols = self.cols;
        let tile_w = self.tile_w;
        let r_base = row.r * cols;
        let y_off = src.plane_off + row.y * tile_w;

        for seg in &self.col_segments {
            let cur_start = (r_base + seg.c_tile) * src.tile_stride + y_off + seg.x_local_start;
            let cur = &src.raw_tiles[cur_start..cur_start + seg.len];
            let dst = &mut out_row[seg.x_out_start..seg.x_out_start + seg.len];

            match (row.vert_blend, seg.horiz_offset, temporal) {
                (None, None, None) => {
                    dst.copy_from_slice(cur);
                }
                (None, None, Some((tb, prev_row))) => {
                    let prev = &prev_row[seg.x_out_start..seg.x_out_start + seg.len];
                    for ((d, &p), &v) in dst.iter_mut().zip(prev).zip(cur) {
                        *d = tb.apply(p, v);
                    }
                }
                (Some(vb), None, None) => {
                    let above_start = ((row.r - 1) * cols + seg.c_tile) * src.tile_stride
                        + src.plane_off
                        + row.above_y * tile_w
                        + seg.x_local_start;
                    let above = &src.raw_tiles[above_start..above_start + seg.len];
                    for ((d, &a), &v) in dst.iter_mut().zip(above).zip(cur) {
                        *d = vb.apply(a, v);
                    }
                }
                (Some(vb), None, Some((tb, prev_row))) => {
                    let above_start = ((row.r - 1) * cols + seg.c_tile) * src.tile_stride
                        + src.plane_off
                        + row.above_y * tile_w
                        + seg.x_local_start;
                    let above = &src.raw_tiles[above_start..above_start + seg.len];
                    let prev = &prev_row[seg.x_out_start..seg.x_out_start + seg.len];
                    for (((d, &p), &a), &v) in dst.iter_mut().zip(prev).zip(above).zip(cur) {
                        *d = tb.apply(p, vb.apply(a, v));
                    }
                }
                (None, Some(h_off), None) => {
                    let left_start =
                        (r_base + seg.c_tile - 1) * src.tile_stride + y_off + seg.left_x_start;
                    let left = &src.raw_tiles[left_start..left_start + seg.len];
                    let hw = &self.horiz_weights[h_off..h_off + seg.len];
                    for (((d, &l), &v), &hb) in dst.iter_mut().zip(left).zip(cur).zip(hw) {
                        *d = hb.apply(l, v);
                    }
                }
                (None, Some(h_off), Some((tb, prev_row))) => {
                    let left_start =
                        (r_base + seg.c_tile - 1) * src.tile_stride + y_off + seg.left_x_start;
                    let left = &src.raw_tiles[left_start..left_start + seg.len];
                    let hw = &self.horiz_weights[h_off..h_off + seg.len];
                    let prev = &prev_row[seg.x_out_start..seg.x_out_start + seg.len];
                    for ((((d, &p), &l), &v), &hb) in
                        dst.iter_mut().zip(prev).zip(left).zip(cur).zip(hw)
                    {
                        *d = tb.apply(p, hb.apply(l, v));
                    }
                }
                (Some(vb), Some(h_off), None) => {
                    let above_start = ((row.r - 1) * cols + seg.c_tile) * src.tile_stride
                        + src.plane_off
                        + row.above_y * tile_w
                        + seg.x_local_start;
                    let above = &src.raw_tiles[above_start..above_start + seg.len];
                    let left_start =
                        (r_base + seg.c_tile - 1) * src.tile_stride + y_off + seg.left_x_start;
                    let left = &src.raw_tiles[left_start..left_start + seg.len];
                    let hw = &self.horiz_weights[h_off..h_off + seg.len];
                    for ((((d, &a), &l), &v), &hb) in
                        dst.iter_mut().zip(above).zip(left).zip(cur).zip(hw)
                    {
                        *d = hb.apply(l, vb.apply(a, v));
                    }
                }
                (Some(vb), Some(h_off), Some((tb, prev_row))) => {
                    let above_start = ((row.r - 1) * cols + seg.c_tile) * src.tile_stride
                        + src.plane_off
                        + row.above_y * tile_w
                        + seg.x_local_start;
                    let above = &src.raw_tiles[above_start..above_start + seg.len];
                    let left_start =
                        (r_base + seg.c_tile - 1) * src.tile_stride + y_off + seg.left_x_start;
                    let left = &src.raw_tiles[left_start..left_start + seg.len];
                    let hw = &self.horiz_weights[h_off..h_off + seg.len];
                    let prev = &prev_row[seg.x_out_start..seg.x_out_start + seg.len];
                    for (((((d, &p), &a), &l), &v), &hb) in dst
                        .iter_mut()
                        .zip(prev)
                        .zip(above)
                        .zip(left)
                        .zip(cur)
                        .zip(hw)
                    {
                        *d = tb.apply(p, hb.apply(l, vb.apply(a, v)));
                    }
                }
            }
        }
    }
}

pub(super) struct ClipStitchContext<'a> {
    pub(super) plan: &'a SpatialStitchPlan,
    pub(super) channels: usize,
    pub(super) clip_frames: usize,
    pub(super) tile_plane: usize,
    pub(super) pre: usize,
    pub(super) lead: usize,
    pub(super) kept: usize,
    pub(super) tail: usize,
    pub(super) fade: usize,
    pub(super) out_frames: usize,
    pub(super) has_token_drop: bool,
}

pub(super) struct ClipStitchStep {
    pub(super) clip_idx: usize,
    pub(super) chunks: usize,
    pub(super) do_temporal_blend: bool,
}

enum PlaneStitchJob<'a> {
    Direct {
        c: usize,
        src_f: usize,
        dst: &'a mut [bf16],
    },
    TemporalBlendAndRefill {
        c: usize,
        src_f: usize,
        weights: BlendWeights,
        dst: &'a mut [bf16],
        prev_tail: &'a mut [bf16],
        next_tail_src_f: Option<usize>,
    },
}

fn execute_plane_stitch_job(
    ctx: &ClipStitchContext<'_>,
    raw_tiles: &[bf16],
    tile_stride: usize,
    job: PlaneStitchJob<'_>,
) {
    match job {
        PlaneStitchJob::Direct { c, src_f, dst } => {
            let plane_off = (c * ctx.clip_frames + src_f) * ctx.tile_plane;
            ctx.plan.stitch_plane(
                TilePlaneSource {
                    raw_tiles,
                    tile_stride,
                    plane_off,
                },
                dst,
                None,
            );
        }
        PlaneStitchJob::TemporalBlendAndRefill {
            c,
            src_f,
            weights,
            dst,
            prev_tail,
            next_tail_src_f,
        } => {
            let plane_off = (c * ctx.clip_frames + src_f) * ctx.tile_plane;
            ctx.plan.stitch_plane(
                TilePlaneSource {
                    raw_tiles,
                    tile_stride,
                    plane_off,
                },
                dst,
                Some((weights, prev_tail)),
            );
            if let Some(tf) = next_tail_src_f {
                let tail_off = (c * ctx.clip_frames + tf) * ctx.tile_plane;
                ctx.plan.stitch_plane(
                    TilePlaneSource {
                        raw_tiles,
                        tile_stride,
                        plane_off: tail_off,
                    },
                    prev_tail,
                    None,
                );
            }
        }
    }
}

pub(super) fn fuse_clip_stitch_and_blend(
    ctx: &ClipStitchContext<'_>,
    step: ClipStitchStep,
    raw_tiles: &[bf16],
    prev_tail: &mut [bf16],
    output: &mut [bf16],
) -> Result<()> {
    let canvas_plane = ctx
        .plan
        .canvas_h()
        .checked_mul(ctx.plan.canvas_w)
        .context("fused stitch canvas_plane overflow")?;
    let tile_stride = ctx
        .channels
        .checked_mul(ctx.clip_frames)
        .and_then(|n| n.checked_mul(ctx.tile_plane))
        .context("fused stitch tile_stride overflow")?;
    let expected_raw = ctx
        .plan
        .rows
        .checked_mul(ctx.plan.cols)
        .and_then(|n| n.checked_mul(tile_stride))
        .context("fused stitch raw_tiles length overflow")?;
    ensure!(
        raw_tiles.len() == expected_raw,
        "fused stitch raw_tiles len {} != {expected_raw}",
        raw_tiles.len()
    );
    let channel_out_elems = ctx
        .out_frames
        .checked_mul(canvas_plane)
        .context("fused stitch channel output elems overflow")?;
    ensure!(
        channel_out_elems > 0 && canvas_plane > 0,
        "fused stitch output frame plane must be positive"
    );
    let expected_out = ctx
        .channels
        .checked_mul(channel_out_elems)
        .context("fused stitch output length overflow")?;
    ensure!(
        output.len() == expected_out,
        "fused stitch output len {} != {expected_out}",
        output.len()
    );
    let need_next_tail = ctx.has_token_drop && ctx.tail > 0 && step.clip_idx + 1 < step.chunks;
    let write_final_tail = ctx.has_token_drop && ctx.tail > 0 && step.clip_idx + 1 == step.chunks;
    let uses_tail = need_next_tail || write_final_tail;
    let use_prev_tail = step.do_temporal_blend || need_next_tail;
    ensure!(
        ctx.pre
            .checked_add(ctx.kept)
            .is_some_and(|n| n <= ctx.clip_frames)
            && (!uses_tail
                || ctx
                    .lead
                    .checked_add(ctx.pre)
                    .and_then(|n| n.checked_add(ctx.tail))
                    .is_some_and(|n| n <= ctx.clip_frames))
            && ctx.fade <= ctx.kept
            && (!use_prev_tail || ctx.fade <= ctx.tail),
        "fused stitch temporal bounds invalid"
    );
    let channel_tail_elems = ctx
        .tail
        .checked_mul(canvas_plane)
        .context("fused stitch channel tail elems overflow")?;
    if use_prev_tail {
        let expected_tail = ctx
            .channels
            .checked_mul(channel_tail_elems)
            .context("fused stitch prev_tail length overflow")?;
        ensure!(
            prev_tail.len() == expected_tail && channel_tail_elems > 0,
            "fused stitch prev_tail len {} != {expected_tail}",
            prev_tail.len()
        );
    }
    let dst_first = step
        .clip_idx
        .checked_mul(ctx.kept)
        .context("fused stitch dst_first overflow")?;
    let final_tail_first = step
        .chunks
        .checked_mul(ctx.kept)
        .context("fused stitch final_tail_first overflow")?;

    let job_cap = ctx
        .kept
        .checked_add(ctx.tail)
        .and_then(|n| n.checked_mul(ctx.channels))
        .context("fused stitch job capacity overflow")?;
    let mut jobs = Vec::with_capacity(job_cap);
    let mut prev_tail_iter = if use_prev_tail {
        Some(prev_tail.chunks_exact_mut(channel_tail_elems))
    } else {
        None
    };

    for (c, out_ch) in output.chunks_exact_mut(channel_out_elems).enumerate() {
        let prev_ch: &mut [bf16] = prev_tail_iter
            .as_mut()
            .and_then(Iterator::next)
            .unwrap_or_default();
        let kept_start = dst_first.min(ctx.out_frames);
        let kept_end = dst_first.saturating_add(ctx.kept).min(ctx.out_frames);
        let tail_start = final_tail_first.min(ctx.out_frames);
        let tail_end = final_tail_first
            .saturating_add(ctx.tail)
            .min(ctx.out_frames);
        let (_, after_kept_start) = out_ch.split_at_mut(kept_start * canvas_plane);
        let (kept_slice, after_kept_end) =
            after_kept_start.split_at_mut((kept_end - kept_start) * canvas_plane);
        let mut kept_planes = kept_slice.chunks_exact_mut(canvas_plane);
        let mut prev_planes = prev_ch.chunks_exact_mut(canvas_plane);

        if step.do_temporal_blend {
            for k in 0..ctx.fade {
                let prev_plane = prev_planes
                    .next()
                    .context("fused stitch prev_tail shorter than fade")?;
                let next_tail_src_f = need_next_tail.then_some(ctx.lead + ctx.pre + k);
                if let Some(dst_plane) = kept_planes.next() {
                    jobs.push(PlaneStitchJob::TemporalBlendAndRefill {
                        c,
                        src_f: ctx.pre + k,
                        weights: BlendWeights::new(k, ctx.fade),
                        dst: dst_plane,
                        prev_tail: prev_plane,
                        next_tail_src_f,
                    });
                } else if let Some(tf) = next_tail_src_f {
                    jobs.push(PlaneStitchJob::Direct {
                        c,
                        src_f: tf,
                        dst: prev_plane,
                    });
                }
            }
            for (offset, dst_plane) in kept_planes.enumerate() {
                jobs.push(PlaneStitchJob::Direct {
                    c,
                    src_f: ctx.pre + ctx.fade + offset,
                    dst: dst_plane,
                });
            }
            if need_next_tail {
                for (offset, prev_plane) in prev_planes.enumerate() {
                    jobs.push(PlaneStitchJob::Direct {
                        c,
                        src_f: ctx.lead + ctx.pre + ctx.fade + offset,
                        dst: prev_plane,
                    });
                }
            }
        } else {
            for (k, dst_plane) in kept_planes.enumerate() {
                jobs.push(PlaneStitchJob::Direct {
                    c,
                    src_f: ctx.pre + k,
                    dst: dst_plane,
                });
            }
            if need_next_tail {
                for (t, prev_plane) in prev_planes.enumerate() {
                    jobs.push(PlaneStitchJob::Direct {
                        c,
                        src_f: ctx.lead + ctx.pre + t,
                        dst: prev_plane,
                    });
                }
            }
        }
        if write_final_tail && tail_end > tail_start {
            let rel_start = (tail_start - kept_end) * canvas_plane;
            let rel_len = (tail_end - tail_start) * canvas_plane;
            let final_tail_slice = &mut after_kept_end[rel_start..rel_start + rel_len];
            for (t, dst_plane) in final_tail_slice.chunks_exact_mut(canvas_plane).enumerate() {
                jobs.push(PlaneStitchJob::Direct {
                    c,
                    src_f: ctx.lead + ctx.pre + t,
                    dst: dst_plane,
                });
            }
        }
    }

    if jobs.is_empty() {
        return Ok(());
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(jobs.len())
        .min(32);
    if workers <= 1 {
        for job in jobs {
            execute_plane_stitch_job(ctx, raw_tiles, tile_stride, job);
        }
    } else {
        let mut buckets: Vec<Vec<PlaneStitchJob<'_>>> = (0..workers)
            .map(|_| Vec::with_capacity(jobs.len().div_ceil(workers)))
            .collect();
        for (i, job) in jobs.into_iter().enumerate() {
            buckets[i % workers].push(job);
        }
        std::thread::scope(|scope| {
            for bucket in buckets {
                scope.spawn(move || {
                    for job in bucket {
                        execute_plane_stitch_job(ctx, raw_tiles, tile_stride, job);
                    }
                });
            }
        });
    }
    Ok(())
}
