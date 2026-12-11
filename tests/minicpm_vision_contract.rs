use anyhow::{Context, Result, ensure};
use flyingfish::format::detok::Shared;
use flyingfish::media::image::PreparedInput;
use flyingfish::media::image::Processor;
use flyingfish::media::image::RgbImage;
use flyingfish::media::image::VideoMetadata;
use flyingfish::media::image::VideoOptions;
use flyingfish::media::image::sample_frame_indices;
use flyingfish::media::vision_input::ImageGrid;
use flyingfish::media::vision_input::merge_groups;
use flyingfish::media::vision_input::nearest_position_ids;
use flyingfish::media::vision_input::window_gather;
use flyingfish::model_spec::Architecture;
use flyingfish::model_spec::ModelSpec;
use safetensors::{Dtype, SafeTensors};
use std::path::PathBuf;

const CASES: [&str; 10] = [
    "no-slice-224",
    "wide-1xn",
    "tall-nx1",
    "grid-3x3",
    "aspect-20x1",
    "extreme-80x1",
    "odd-979x653",
    "odd-1000x700",
    "multi-two",
    "many-11",
];

/// Measured torchvision-vs-PIL preprocess floor: the largest `tv_vs_pil_diff.max_abs` over all
/// images in `FF_MINICPM_PREPROCESS_FLOOR`, plus 4·EPS for the f32 normalization.
fn pixel_tolerance() -> Result<f32> {
    let path = PathBuf::from(
        std::env::var_os("FF_MINICPM_PREPROCESS_FLOOR")
            .context("FF_MINICPM_PREPROCESS_FLOOR missing")?,
    );
    let floor: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    let images = floor["images"]
        .as_object()
        .context("preprocess floor has no images")?;
    ensure!(!images.is_empty(), "preprocess floor has no images");
    let mut worst = 0f64;
    for (name, image) in images {
        worst = worst.max(
            image["tv_vs_pil_diff"]["max_abs"]
                .as_f64()
                .with_context(|| format!("preprocess floor {name} max_abs"))?,
        );
    }
    Ok(worst as f32 + 4.0 * f32::EPSILON)
}

fn tensor_values<T, const N: usize>(
    tensors: &SafeTensors<'_>,
    name: &str,
    dtype: Dtype,
    convert: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let tensor = tensors.tensor(name)?;
    ensure!(tensor.dtype() == dtype, "{name} must be {dtype:?}");
    Ok(tensor
        .data()
        .as_chunks::<N>()
        .0
        .iter()
        .map(|v| convert(*v))
        .collect())
}

#[test]
#[ignore = "CPU-only external fixtures; set FF_MODEL, FF_MINICPM_FIXTURE_DIR and FF_MINICPM_PREPROCESS_FLOOR"]
fn processor_layout_pixels_and_canvas_match_reference() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let fixtures = PathBuf::from(
        std::env::var_os("FF_MINICPM_FIXTURE_DIR").context("FF_MINICPM_FIXTURE_DIR missing")?,
    );
    let pixel_tolerance = pixel_tolerance()?;
    let spec = ModelSpec::read(&model)?;
    ensure!(
        spec.architecture == Architecture::MiniCpmV47,
        "fixtures require the MiniCPM spec"
    );
    let tokenizer = Shared::load(&model)?;
    let processor =
        Processor::load(&model, Some(&tokenizer))?.context("MiniCPM image processor")?;
    let mut worst_pixels = 0.0_f32;
    for case in CASES {
        let path = fixtures.join(format!("{case}.safetensors"));
        let bytes = std::fs::read(&path).with_context(|| format!("open {}", path.display()))?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let count = usize::try_from(
            tensor_values(&tensors, "image_count", Dtype::I64, i64::from_le_bytes)?[0],
        )?;
        let widths = tensor_values(&tensors, "image_widths", Dtype::I64, i64::from_le_bytes)?;
        let heights = tensor_values(&tensors, "image_heights", Dtype::I64, i64::from_le_bytes)?;
        let mut images = Vec::with_capacity(count);
        for index in 0..count {
            let tensor = tensors.tensor(&format!("rgb_{index}"))?;
            ensure!(tensor.dtype() == Dtype::U8, "{case} rgb_{index} must be U8");
            let width = usize::try_from(widths[index])?;
            let height = usize::try_from(heights[index])?;
            ensure!(
                tensor.shape() == [height, width, 3],
                "{case} rgb_{index} shape"
            );
            images.push(processor.prepare_rgb(&RgbImage {
                width,
                height,
                pixels: tensor.data().to_vec(),
            })?);
        }
        let prompt: Vec<u32> =
            tensor_values(&tensors, "prompt_ids", Dtype::I64, i64::from_le_bytes)?
                .into_iter()
                .map(u32::try_from)
                .collect::<std::result::Result<_, _>>()?;
        let expected_ids: Vec<u32> =
            tensor_values(&tensors, "input_ids", Dtype::I64, i64::from_le_bytes)?
                .into_iter()
                .map(u32::try_from)
                .collect::<std::result::Result<_, _>>()?;
        let capacity = expected_ids.len() + 64;
        let (expanded, prepared) = processor.expand(&prompt, images, Vec::new(), capacity)?;
        assert_eq!(expanded, expected_ids, "{case} ids");

        let expected_modality: Vec<u8> = tensor_values(
            &tensors,
            "mm_token_type_ids",
            Dtype::I64,
            i64::from_le_bytes,
        )?
        .into_iter()
        .map(u8::try_from)
        .collect::<std::result::Result<_, _>>()?;
        assert_eq!(prepared.modality_ids, expected_modality, "{case} modality");

        let target_sizes = tensor_values(&tensors, "target_sizes", Dtype::I64, i64::from_le_bytes)?;
        let expected_grids: Vec<ImageGrid> = target_sizes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|size| {
                Ok(ImageGrid {
                    t: 1,
                    h: u32::try_from(size[0])?,
                    w: u32::try_from(size[1])?,
                })
            })
            .collect::<Result<_>>()?;
        assert_eq!(prepared.grids, expected_grids, "{case} grids");

        let reference = tensor_values(
            &tensors,
            "pixel_values_fp32",
            Dtype::F32,
            f32::from_le_bytes,
        )?;
        assert_eq!(
            prepared.pixel_values.len(),
            reference.len(),
            "{case} pixel count"
        );
        let mut worst = 0.0_f32;
        let mut differing = 0usize;
        for (actual, expected) in prepared.pixel_values.iter().zip(&reference) {
            worst = worst.max((actual - expected).abs());
            differing += usize::from(actual.to_bits() != expected.to_bits());
        }
        worst_pixels = worst_pixels.max(worst);
        println!(
            "{}",
            serde_json::json!({
                "case": case,
                "ids": expanded.len(),
                "crops": prepared.grids.len(),
                "pixels": reference.len(),
                "pixel_max_abs": worst,
                "pixel_different": differing,
            })
        );
        assert!(
            worst <= pixel_tolerance,
            "{case} pixel error {worst} exceeds the measured preprocess floor {pixel_tolerance}"
        );

        let plan = prepared.input(&expanded).validate(&spec, capacity)?;
        let positions = tensor_values(&tensors, "positions", Dtype::I64, i64::from_le_bytes)?;
        let len = expanded.len();
        ensure!(
            positions.len() == 3 * len,
            "{case} reference position count"
        );
        for axis in 0..3 {
            for row in 0..len {
                assert_eq!(
                    i64::from(plan.axes()[axis][row]),
                    positions[axis * len + row],
                    "{case} axis {axis} row {row}"
                );
            }
        }
        assert_eq!(
            plan.rope_delta(),
            tensor_values(&tensors, "rope_delta", Dtype::I64, i64::from_le_bytes)?[0],
            "{case} rope delta"
        );
        if case == CASES[0] {
            let run = prepared
                .modality_ids
                .iter()
                .position(|&m| m == 1)
                .context("no image tokens")?;
            let mut bad_ids = expanded.clone();
            let mut bad_modality = prepared.modality_ids.clone();
            bad_ids.remove(run);
            bad_modality.remove(run);
            let bad = PreparedInput {
                modality_ids: bad_modality,
                pixel_values: prepared.pixel_values.clone(),
                grids: prepared.grids.clone(),
            };
            assert!(
                bad.input(&bad_ids).validate(&spec, capacity).is_err(),
                "{case} short image run must be rejected"
            );
            let mut bad_ids = expanded.clone();
            bad_ids[run - 1] = 0;
            let bad = PreparedInput {
                modality_ids: prepared.modality_ids.clone(),
                pixel_values: prepared.pixel_values.clone(),
                grids: prepared.grids.clone(),
            };
            assert!(
                bad.input(&bad_ids).validate(&spec, capacity).is_err(),
                "{case} missing opening marker must be rejected"
            );
        }
    }
    println!("{{\"worst_pixel_max_abs\":{worst_pixels}}}");
    Ok(())
}

/// T10 video processor cases: (fixture prefix, decoded clip, max_slice_nums).
const VIDEO_CASES: [(&str, &str, usize); 4] = [
    ("football_4s_16x_s1", "football_4s", 1),
    ("football_4s_16x_s9", "football_4s", 9),
    ("boat_pan_4s_16x_s1", "boat_pan_4s", 1),
    ("sample_demo_1_16x_s1", "sample_demo_1", 1),
];

fn video_ref_dir() -> Result<PathBuf> {
    Ok(PathBuf::from(
        std::env::var_os("FF_VIDEO_REF_DIR").context("FF_VIDEO_REF_DIR missing")?,
    ))
}

fn i64_values(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<i64>> {
    tensor_values(tensors, name, Dtype::I64, i64::from_le_bytes)
}

fn i32_values(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<i32>> {
    tensor_values(tensors, name, Dtype::I32, i32::from_le_bytes)
}

fn u32_values(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<u32>> {
    i64_values(tensors, name)?
        .into_iter()
        .map(u32::try_from)
        .collect::<std::result::Result<_, _>>()
        .map_err(Into::into)
}

/// The pre-expansion prompt: the fixture ids with the video block replaced by one placeholder.
fn video_prompt(ids: &[u32], vision: &flyingfish::model_spec::VisionConfig) -> Result<Vec<u32>> {
    let markers = vision.minicpm.as_ref().context("MiniCPM markers missing")?;
    let first = ids
        .iter()
        .position(|&id| id == vision.video_token)
        .context("no video placeholder in the fixture ids")?;
    let start = ids[..first]
        .iter()
        .rposition(|&id| id == vision.start_token)
        .context("no video opening marker")?;
    let mut cursor = start;
    loop {
        ensure!(
            ids.get(cursor) == Some(&vision.start_token),
            "video frame has no opening marker"
        );
        cursor += 1;
        let mut thumb = 0usize;
        while cursor < ids.len() && ids[cursor] == vision.video_token {
            cursor += 1;
            thumb += 1;
        }
        ensure!(thumb > 0, "empty video frame run");
        ensure!(
            ids.get(cursor) == Some(&vision.end_token),
            "video frame has no end marker"
        );
        cursor += 1;
        loop {
            if ids.get(cursor) == Some(&markers.slice_start_token) {
                cursor += 1;
                let mut run = 0usize;
                while cursor < ids.len() && ids[cursor] == vision.video_token {
                    cursor += 1;
                    run += 1;
                }
                ensure!(run > 0, "empty video slice run");
                ensure!(
                    ids.get(cursor) == Some(&markers.slice_end_token),
                    "video slice has no end marker"
                );
                cursor += 1;
            } else if ids.get(cursor) == Some(&markers.newline_token)
                && ids.get(cursor + 1) == Some(&markers.slice_start_token)
            {
                cursor += 1;
            } else {
                break;
            }
        }
        if ids.get(cursor) != Some(&vision.start_token) {
            break;
        }
    }
    let mut prompt = ids[..start].to_vec();
    prompt.push(vision.video_token);
    prompt.extend_from_slice(&ids[cursor..]);
    Ok(prompt)
}

#[test]
#[ignore = "CPU-only external fixtures; set FF_MODEL, FF_VIDEO_REF_DIR and FF_MINICPM_PREPROCESS_FLOOR"]
fn video_processor_and_canvas_match_reference() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let pixel_tolerance = pixel_tolerance()?;
    let ref_dir = video_ref_dir()?;
    let spec = ModelSpec::read(&model)?;
    ensure!(
        spec.architecture == Architecture::MiniCpmV47,
        "fixtures require the MiniCPM spec"
    );
    let vision = spec
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    let tokenizer = Shared::load(&model)?;
    let processor =
        Processor::load(&model, Some(&tokenizer))?.context("MiniCPM image processor")?;
    let processor_bytes =
        std::fs::read(ref_dir.join("fixtures/video_processor_stack1.safetensors"))?;
    let processor_tensors = SafeTensors::deserialize(&processor_bytes)?;
    let frames_bytes = std::fs::read(ref_dir.join("fixtures/video_decoded_frames.safetensors"))?;
    let frames_tensors = SafeTensors::deserialize(&frames_bytes)?;
    let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(
        ref_dir.join("fixtures/video_decode_reference.json"),
    )?)?;
    for (case, clip, slice_nums) in VIDEO_CASES {
        let tensor = frames_tensors.tensor(&format!("{clip}_sampled_rgb"))?;
        ensure!(tensor.dtype() == Dtype::U8, "{case} sampled rgb dtype");
        let shape = tensor.shape();
        ensure!(
            shape.len() == 4 && shape[3] == 3,
            "{case} sampled rgb shape"
        );
        let (count, height, width) = (shape[0], shape[1], shape[2]);
        let plane = height * width * 3;
        let frames: Vec<RgbImage> = (0..count)
            .map(|index| RgbImage {
                width,
                height,
                pixels: tensor.data()[index * plane..(index + 1) * plane].to_vec(),
            })
            .collect();
        let video_meta = VideoMetadata {
            total_num_frames: count,
            fps: 1.0,
            duration: count as f64,
        };
        let options = VideoOptions {
            max_num_frames: count,
            stack_frames: 1,
            max_slice_nums: Some(slice_nums),
        };
        let direct = processor.prepare_video(&frames, &video_meta, &options)?;
        let ids = u32_values(&processor_tensors, &format!("{case}_input_ids"))?;
        let capacity = ids.len() + 64;
        let encoded = std::fs::read(ref_dir.join("inputs").join(format!("{clip}.mp4")))?;
        let url = format!("data:video/mp4;base64,{}", base64::encode(encoded));
        let planned = processor.plan_video(&url, options, capacity)?;
        let video = processor.prepare_planned_video(planned)?;
        assert_eq!(
            video.frames.len(),
            direct.frames.len(),
            "{case} decoded frames"
        );
        for (index, (actual, expected)) in video.frames.iter().zip(&direct.frames).enumerate() {
            assert_eq!(
                actual.grids, expected.grids,
                "{case} decoded frame {index} grids"
            );
            assert_eq!(
                actual.pixel_values, expected.pixel_values,
                "{case} decoded frame {index} pixels"
            );
        }
        assert_eq!(video.frames.len(), count, "{case} frames");
        let expected_grids = i32_values(&processor_tensors, &format!("{case}_grids_videos"))?;
        let expected_counts =
            i32_values(&processor_tensors, &format!("{case}_num_patches_per_frame"))?;
        let expected_sizes =
            i32_values(&processor_tensors, &format!("{case}_target_sizes_videos"))?;
        for (frame, grid) in video.frames.iter().zip(expected_grids.as_chunks::<2>().0) {
            assert_eq!(
                [frame.rows as i32, frame.cols as i32],
                *grid,
                "{case} frame grid"
            );
        }
        for (frame, crops) in video.frames.iter().zip(&expected_counts) {
            assert_eq!(frame.grids.len() as i32, *crops, "{case} crops per frame");
        }
        let ours: Vec<i32> = video
            .frames
            .iter()
            .flat_map(|frame| {
                frame
                    .grids
                    .iter()
                    .flat_map(|grid| [grid.h as i32, grid.w as i32])
            })
            .collect();
        assert_eq!(ours, expected_sizes, "{case} target sizes");
        let prompt = video_prompt(&ids, vision)?;
        let (expanded, prepared) = processor.expand(&prompt, Vec::new(), vec![video], capacity)?;
        assert_eq!(expanded, ids, "{case} ids");
        let modality: Vec<u8> =
            i64_values(&processor_tensors, &format!("{case}_mm_token_type_ids"))?
                .into_iter()
                .map(u8::try_from)
                .collect::<std::result::Result<_, _>>()?;
        assert_eq!(prepared.modality_ids, modality, "{case} modality");
        let reference_pixels = tensor_values(
            &processor_tensors,
            &format!("{case}_pixel_values_videos"),
            Dtype::F32,
            f32::from_le_bytes,
        )?;
        assert_eq!(
            prepared.pixel_values.len(),
            reference_pixels.len(),
            "{case} pixel count"
        );
        let mut worst = 0.0_f32;
        for (actual, expected) in prepared.pixel_values.iter().zip(&reference_pixels) {
            worst = worst.max((actual - expected).abs());
        }
        let pil_pixels = tensor_values(
            &processor_tensors,
            &format!("{case}_pixel_values_videos_pil"),
            Dtype::F32,
            f32::from_le_bytes,
        )?;
        let mut pil_floor = 0.0_f32;
        for (primary, pil) in reference_pixels.iter().zip(&pil_pixels) {
            pil_floor = pil_floor.max((primary - pil).abs());
        }
        assert!(
            pil_floor <= pixel_tolerance,
            "{case} PIL noise floor {pil_floor} exceeds the measured preprocess floor {pixel_tolerance}"
        );
        println!(
            "{}",
            serde_json::json!({
                "case": case,
                "ids": expanded.len(),
                "crops": prepared.grids.len(),
                "pixel_max_abs": worst,
                "pil_arm_max_abs": pil_floor,
            })
        );
        assert!(
            worst <= pixel_tolerance,
            "{case} pixel error {worst} exceeds the measured preprocess floor {pixel_tolerance}"
        );
        let clip_meta = &reference["clips"][clip]["ffprobe"];
        let real = VideoMetadata {
            total_num_frames: clip_meta["total_num_frames"]
                .as_u64()
                .context("clip total frames")? as usize,
            fps: clip_meta["fps"].as_f64().context("clip fps")?,
            duration: clip_meta["duration"].as_f64().context("clip duration")?,
        };
        let sampled = sample_frame_indices(&real, count, 1)?;
        let expected_indices: Vec<usize> =
            i64_values(&frames_tensors, &format!("{clip}_sampled_indices"))?
                .into_iter()
                .map(|value| value as usize)
                .collect();
        assert_eq!(sampled, expected_indices, "{case} sample indices");
    }
    Ok(())
}

#[test]
#[ignore = "CPU-only external fixtures; set FF_MODEL, FF_VIDEO_REF_DIR and FF_MINICPM_PREPROCESS_FLOOR"]
fn video_canvas_positions_match_reference() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let ref_dir = video_ref_dir()?;
    let spec = ModelSpec::read(&model)?;
    ensure!(
        spec.architecture == Architecture::MiniCpmV47,
        "fixtures require the MiniCPM spec"
    );
    let patch_elements = spec
        .vision
        .as_ref()
        .context("vision configuration missing")?
        .patch_elements(spec.architecture)?;
    let canvas_bytes = std::fs::read(ref_dir.join("fixtures/video_canvas_positions.safetensors"))?;
    let canvas = SafeTensors::deserialize(&canvas_bytes)?;
    let processor_bytes =
        std::fs::read(ref_dir.join("fixtures/video_processor_stack1.safetensors"))?;
    let processor_tensors = SafeTensors::deserialize(&processor_bytes)?;
    for case in [
        "synth_2f_64x48_s1",
        "synth_2f_640x480_s9",
        "synth_2f_1024x1024_s9",
        "synth_mixed_img_plus_2f_64x48_s1",
        "football_4s_16x_s1",
        "football_4s_16x_s9",
        "sample_demo_1_16x_s1",
        "boat_pan_4s_16x_s1",
    ] {
        let ids = u32_values(&canvas, &format!("{case}_input_ids"))?;
        let modality: Vec<u8> = i64_values(&canvas, &format!("{case}_mm_token_type_ids"))?
            .into_iter()
            .map(u8::try_from)
            .collect::<std::result::Result<_, _>>()?;
        let mut grids = Vec::new();
        if canvas.tensor(&format!("{case}_target_sizes")).is_ok() {
            let sizes = i32_values(&canvas, &format!("{case}_target_sizes"))?;
            for row in sizes.as_chunks::<2>().0 {
                grids.push(ImageGrid {
                    t: 1,
                    h: u32::try_from(row[0])?,
                    w: u32::try_from(row[1])?,
                });
            }
        }
        let video_sizes = if canvas
            .tensor(&format!("{case}_target_sizes_videos"))
            .is_ok()
        {
            i32_values(&canvas, &format!("{case}_target_sizes_videos"))?
        } else {
            i32_values(&processor_tensors, &format!("{case}_target_sizes_videos"))?
        };
        for row in video_sizes.as_chunks::<2>().0 {
            grids.push(ImageGrid {
                t: 1,
                h: u32::try_from(row[0])?,
                w: u32::try_from(row[1])?,
            });
        }
        let patch_rows: usize = grids
            .iter()
            .map(|grid| grid.h as usize * grid.w as usize)
            .sum();
        let grid_count = grids.len();
        let prepared = PreparedInput {
            modality_ids: modality,
            pixel_values: vec![0.0; patch_rows * patch_elements],
            grids,
        };
        let capacity = ids.len() + 64;
        let plan = prepared.input(&ids).validate(&spec, capacity)?;
        let positions = i64_values(&canvas, &format!("{case}_canvas_position_ids"))?;
        let len = ids.len();
        ensure!(positions.len() == 3 * len, "{case} position extent");
        for axis in 0..3 {
            for row in 0..len {
                assert_eq!(
                    i64::from(plan.axes()[axis][row]),
                    positions[axis * len + row],
                    "{case} axis {axis} row {row}"
                );
            }
        }
        let deltas = i64_values(&canvas, &format!("{case}_rope_deltas"))?;
        assert_eq!(plan.rope_delta(), deltas[0], "{case} rope delta");
        println!(
            "{}",
            serde_json::json!({
                "case": case,
                "seq": len,
                "grids": grid_count,
                "rope_delta": plan.rope_delta(),
            })
        );
    }
    Ok(())
}

/// Oracle: transformers 5.19 official modeling code (`get_vision_nearest_position_ids`,
/// `get_vision_window_index`, `MiniCPMV4_7Merger.forward` ordering).
#[test]
fn vision_bookkeeping_matches_the_model_definition() -> Result<()> {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/minicpm-vision-bookkeeping.json"))?;
    let side = fixture["side"].as_u64().context("side")? as u32;
    let window = fixture["window"].as_u64().context("window")? as u32;
    let cases = fixture["cases"].as_array().context("cases")?;
    assert!(!cases.is_empty(), "empty bookkeeping fixture");
    for case in cases {
        let grids: Vec<ImageGrid> = case["grids"]
            .as_array()
            .context("grids")?
            .iter()
            .map(|grid| {
                let grid = grid.as_array().context("grid")?;
                Ok(ImageGrid {
                    t: 1,
                    h: grid[0].as_u64().context("h")? as u32,
                    w: grid[1].as_u64().context("w")? as u32,
                })
            })
            .collect::<Result<_>>()?;
        let patch_rows: usize = grids.iter().map(|g| (g.h * g.w) as usize).sum();
        assert_eq!(
            patch_rows,
            case["patch_rows"].as_u64().context("patch_rows")? as usize,
            "patch rows {grids:?}"
        );
        assert_eq!(
            patch_rows / 4,
            case["tower_rows"].as_u64().context("tower_rows")? as usize
        );
        assert_eq!(
            patch_rows / 16,
            case["output_rows"].as_u64().context("output_rows")? as usize
        );

        let expected: Vec<i32> = case["pos_ids"]
            .as_array()
            .context("pos_ids")?
            .iter()
            .map(|id| Ok(i32::try_from(id.as_i64().context("pos id")?)?))
            .collect::<Result<_>>()?;
        assert_eq!(
            nearest_position_ids(&grids, side)?,
            expected,
            "nearest position ids {grids:?}"
        );

        let gather = window_gather(&grids, window)?;
        let expected_index: Vec<u32> = case["window_index"]
            .as_array()
            .context("window_index")?
            .iter()
            .map(|row| Ok(u32::try_from(row.as_u64().context("window row")?)?))
            .collect::<Result<_>>()?;
        assert_eq!(gather.indices, expected_index, "window order {grids:?}");
        let expected_cu: Vec<i32> = case["cu_window_seqlens"]
            .as_array()
            .context("cu_window_seqlens")?
            .iter()
            .map(|bound| Ok(i32::try_from(bound.as_i64().context("window bound")?)?))
            .collect::<Result<_>>()?;
        assert_eq!(gather.cu_seqlens, expected_cu, "window bounds {grids:?}");
        assert_eq!(
            gather.cu_seqlens.last().copied(),
            i32::try_from(patch_rows).ok(),
            "window bounds must span every patch row"
        );
        let mut seen = vec![false; patch_rows];
        for &row in &gather.indices {
            let row = row as usize;
            assert!(
                row < patch_rows && !seen[row],
                "window gather is not a permutation"
            );
            seen[row] = true;
        }
        let expected_mean: Vec<f64> = case["window_tag_mean"]
            .as_array()
            .context("window_tag_mean")?
            .iter()
            .map(|mean| mean.as_f64().context("window mean"))
            .collect::<Result<_>>()?;
        let span = (window * window) as usize;
        assert_eq!(expected_mean.len(), patch_rows / span);
        for (index, expected) in expected_mean.iter().enumerate() {
            let rows = &gather.indices[index * span..][..span];
            let mean = rows.iter().map(|&row| f64::from(row)).sum::<f64>() / span as f64;
            assert_eq!(mean, *expected, "window mean {index} of {grids:?}");
        }

        let row_grids: Vec<(u32, u32)> = grids.iter().map(|g| (g.h / 2, g.w / 2)).collect();
        let groups = merge_groups(&row_grids, 2)?;
        let expected_groups: Vec<u32> = case["merge_group_rows"]
            .as_array()
            .context("merge_group_rows")?
            .iter()
            .map(|row| Ok(u32::try_from(row.as_u64().context("merge row")?)?))
            .collect::<Result<_>>()?;
        assert_eq!(groups, expected_groups, "merge groups {grids:?}");
        assert_eq!(groups.len(), 4 * patch_rows / 16, "merge group count");
    }
    assert!(nearest_position_ids(&[], 0).is_err());
    assert!(
        window_gather(&[ImageGrid { t: 1, h: 5, w: 12 }], 2).is_err(),
        "odd window grid must be rejected"
    );
    assert!(
        merge_groups(&[(6, 12)], 4).is_err(),
        "unaligned merge grid must be rejected"
    );
    Ok(())
}
