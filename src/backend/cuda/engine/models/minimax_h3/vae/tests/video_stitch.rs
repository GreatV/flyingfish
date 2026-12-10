use super::super::*;
use crate::backend::cuda::engine::models::minimax_h3::H3Budget;
use crate::backend::cuda::moe::testing::capture;

fn spec() -> Result<VaeSpec> {
    VaeSpec::parse(&serde_json::from_str(include_str!(
        "../../../../../../../../tests/data/minimax-h3-vae-config.json"
    ))?)
}

#[test]
fn video_stitch_reserves_only_raw_tiles() -> Result<()> {
    let spec = spec()?;
    let tiles = VaeTiles::released(&spec, 768, 1344)?;
    let plan = DecodePlan::new(&spec, 37)?;
    let layout = VideoStitch::new(&spec, &tiles, [768, 1344], plan)?;
    assert_eq!(
        (
            layout.clip,
            layout.kept,
            layout.pre,
            layout.tail,
            layout.frames
        ),
        (28, 17, 3, 5, 124)
    );
    let bytes = decode_bytes(&spec, &tiles)?;
    assert_eq!(
        bytes,
        tiles.count() * tiles.height * tiles.width * 3 * 28 * 2
    );
    assert_eq!(
        (layout.clip + layout.tail) as usize * 3 * 768 * 1344 * 2,
        204_374_016
    );
    let mut budget = H3Budget::from_measured(8 << 30, 8 << 30, 1, 16 << 30)?;
    budget.device_remaining = bytes;
    assert_eq!(budget.device_available_after("video_vae_work", bytes)?, 0);
    budget.device_remaining -= 1;
    assert!(
        budget
            .device_available_after("video_vae_work", bytes)
            .is_err()
    );
    Ok(())
}

struct Reference<'a> {
    s: &'a Arc<CudaStream>,
    blend: CudaFunction,
    layout: &'a VideoStitch,
    canvases: Vec<CudaSlice<bf16>>,
}

impl Reference<'_> {
    fn assemble(&self, out: &mut CudaSlice<bf16>, chunks: usize, shifted: bool) -> Result<()> {
        let w = self.layout;
        let pixels = w.canvas[0] as usize * w.canvas[1] as usize;
        let clip = w.clip as usize;
        let kept = w.kept as usize;
        let pre = w.pre as usize;
        let tail = w.tail as usize;
        let planes = w.frames as usize;
        for i in 0..chunks {
            let from = &self.canvases[i % self.canvases.len()];
            let to_frame = i * kept;
            let overlap = if i == 0 { 0 } else { tail };
            if overlap > 0 {
                let prior = &self.canvases[(i - 1) % self.canvases.len()];
                let previous_first = (clip - tail - usize::from(shifted)) as u32;
                unsafe {
                    self.s
                        .launch_builder(&self.blend)
                        .arg(prior)
                        .arg(from)
                        .arg(&mut *out)
                        .arg(&3u32)
                        .arg(&w.tail)
                        .arg(&(pixels as u64))
                        .arg(&w.clip)
                        .arg(&previous_first)
                        .arg(&w.clip)
                        .arg(&w.pre)
                        .arg(&w.frames)
                        .arg(&(to_frame as u32))
                        .launch(flat(3 * tail * pixels))?;
                }
            }
            for channel in 0..3 {
                let a = (channel * clip + pre + overlap) * pixels;
                let b = (channel * planes + to_frame + overlap) * pixels;
                let len = (kept - overlap) * pixels;
                self.s
                    .memcpy_dtod(&from.slice(a..a + len), &mut out.slice_mut(b..b + len))?;
                if i + 1 == chunks {
                    let a = (channel * clip + clip - tail) * pixels;
                    let b = (channel * planes + to_frame + kept) * pixels;
                    self.s.memcpy_dtod(
                        &from.slice(a..a + tail * pixels),
                        &mut out.slice_mut(b..b + tail * pixels),
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires a video VAE GPU window"]
fn direct_video_stitch_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_H3_STITCH_WINDOW").as_deref() == Ok("granted"),
        "video stitch GPU window missing"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "vision_ops")?;
    let direct = module.load_function("video_tile_stitch_bf16")?;
    let legacy = module.load_function("tile_stitch_bf16")?;
    let spec = spec()?;
    let small = || VaeTiles {
        height: 13,
        width: 17,
        rows: (vec![0, 8], vec![5]),
        cols: (vec![0, 10], vec![7]),
    };
    for (tiles, hw, latent) in [
        (small(), [21, 27], 7),
        (small(), [21, 27], 37),
        (VaeTiles::released(&spec, 768, 1344)?, [768, 1344], 37),
    ] {
        let plan = DecodePlan::new(&spec, latent)?;
        let w = VideoStitch::new(&spec, &tiles, hw, plan)?;
        let table: Vec<u32> = tiles
            .rows
            .0
            .iter()
            .chain(&tiles.rows.1)
            .chain(&tiles.cols.0)
            .chain(&tiles.cols.1)
            .map(|&x| u32::try_from(x))
            .collect::<std::result::Result<_, _>>()?;
        let grid = s.clone_htod(&table)?;
        let mut raws = Vec::new();
        let mut canvases = Vec::new();
        for arm in 0..plan.chunks.min(2) {
            let host: Vec<_> = (0..w.raw_words)
                .map(|i| {
                    let f = (((i * 73 + arm * 997) % 65521) as f32 - 32760.0) / 8192.0;
                    if device.info.arch.fp16_stored_half() {
                        bf16::from_bits(half::f16::from_f32(f).to_bits())
                    } else {
                        bf16::from_f32(f)
                    }
                })
                .collect();
            let raw = s.clone_htod(&host)?;
            let mut canvas = s.alloc_zeros::<bf16>(w.clip_words)?;
            unsafe {
                s.launch_builder(&legacy)
                    .arg(&raw)
                    .arg(&mut canvas)
                    .arg(&grid)
                    .arg(&w.grid[0])
                    .arg(&w.grid[1])
                    .arg(&w.planes)
                    .arg(&w.tile[0])
                    .arg(&w.tile[1])
                    .arg(&w.canvas[0])
                    .arg(&w.canvas[1])
                    .launch(flat(w.clip_words))?;
            }
            raws.push(raw);
            canvases.push(canvas);
        }
        let reference = Reference {
            s,
            blend: module.load_function("frame_blend_bf16")?,
            layout: &w,
            canvases,
        };
        let mut expected = s.alloc_zeros::<bf16>(w.output_words)?;
        reference.assemble(&mut expected, plan.chunks, false)?;
        if hw == [21, 27] && plan.chunks > 1 {
            let mut mutant = s.alloc_zeros::<bf16>(w.output_words)?;
            reference.assemble(&mut mutant, plan.chunks, true)?;
            let seam = (w.kept as usize + 1) * hw[0] * hw[1];
            let end = seam + hw[0] * hw[1];
            let good = s.clone_dtoh(&expected.slice(seam..end))?;
            let wrong = s.clone_dtoh(&mutant.slice(seam..end))?;
            assert!(
                good.iter()
                    .zip(wrong)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            );
        }
        device.finish_upload()?;
        let pixels = hw[0] * hw[1];
        for graph in [false, true] {
            let guard = 128;
            let marker = bf16::from_bits(0x7fc1);
            let mut result = s.alloc_zeros::<bf16>(w.output_words + 2 * guard)?;
            let ends = vec![marker; guard];
            s.memcpy_htod(&ends, &mut result.slice_mut(..guard))?;
            s.memcpy_htod(&ends, &mut result.slice_mut(guard + w.output_words..))?;
            assert!(
                w.launch(
                    s,
                    &direct,
                    &raws[0],
                    &grid,
                    &mut result.slice_mut(guard..guard + w.output_words - 1),
                    0
                )
                .is_err()
            );
            let mut out = result.slice_mut(guard..guard + w.output_words);
            assert!(
                w.launch(s, &direct, &raws[0], &grid, &mut out, plan.chunks)
                    .is_err()
            );
            let mut run = || -> Result<()> {
                for i in 0..plan.chunks {
                    w.launch(s, &direct, &raws[i % raws.len()], &grid, &mut out, i)?;
                }
                Ok(())
            };
            if graph {
                capture(s, run)?.launch()?;
            } else {
                run()?;
            }
            let out = result.slice(guard..guard + w.output_words);
            for first in (0..w.output_words).step_by(pixels) {
                let actual = s.clone_dtoh(&out.slice(first..first + pixels))?;
                let oracle = s.clone_dtoh(&expected.slice(first..first + pixels))?;
                ensure!(
                    actual
                        .iter()
                        .zip(oracle)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "stitch word mismatch at plane {}",
                    first / pixels
                );
            }
            for border in [
                result.slice(..guard),
                result.slice(guard + w.output_words..),
            ] {
                assert!(
                    s.clone_dtoh(&border)?
                        .iter()
                        .all(|x| x.to_bits() == marker.to_bits())
                );
            }
            println!(
                "VIDEO_STITCH_PASS canvas={}x{} chunks={} frames={} graph={} words={} diffs=0",
                hw[0], hw[1], plan.chunks, w.frames, graph, w.output_words
            );
        }
    }
    Ok(())
}
