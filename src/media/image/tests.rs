use super::*;
use crate::format::detok::Shared;

#[test]
fn lanczos_u8_matches_rgb_and_rgba_goldens() -> Result<()> {
    let mut state = 123456789u32;
    let rgb = RgbImage {
        width: 263,
        height: 263,
        pixels: (0..263 * 263 * 3)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect(),
    };
    let f64_pixels = resize_lanczos(&rgb.pixels, [263, 263, 3], [263, 97], ResizeRounding::F64)?;
    let fixed = resize_lanczos(
        &rgb.pixels,
        [263, 263, 3],
        [263, 97],
        ResizeRounding::Fixed22,
    )?;
    let differing = fixed
        .iter()
        .zip(&f64_pixels)
        .filter(|(a, b)| a != b)
        .count();
    ensure!(
        differing > 0,
        "Lanczos rounding control did not discriminate"
    );
    println!("PASS H3_LANCZOS_BYTES mismatched_bytes=0 fixed22_control_differences={differing}");
    let input: Vec<u8> = (0..7 * 11 * 3)
        .map(|i| ((i * 37 + 11) % 251) as u8)
        .collect();
    let expected: &[u8] = &[
        85, 80, 140, 177, 114, 95, 132, 183, 131, 96, 129, 184, 62, 117, 145, 114, 79, 120, 163,
        138, 100, 109, 169, 152, 83, 120, 169, 95, 96, 139, 157, 89, 91, 135, 170, 116, 86, 139,
        178, 74, 102, 138, 143, 74, 122, 170, 130, 75, 95, 170, 153, 118, 97, 172, 108, 77, 112,
        154, 104, 87, 138, 166, 96, 85, 132, 177, 174, 88, 135, 153, 78, 100, 117, 153, 76, 98,
        168, 139, 120, 94, 167, 182, 131, 111, 155, 119, 81, 81, 152, 116, 90, 135, 172, 164, 90,
        129, 155, 182, 94, 120, 159, 85, 77, 114, 159, 133, 97, 168, 168, 130, 94, 138, 182, 67,
        82, 155, 129, 110, 81, 151, 173, 96, 132, 149, 171, 96, 114, 155, 75, 72, 117, 164, 153,
        83, 111, 162, 145, 95, 137, 172, 141, 77, 139, 131, 96, 79, 154, 174, 119, 79, 127, 175,
        106, 111, 147, 175, 71, 112, 163, 133, 79, 114, 158, 160, 92, 110, 153, 154, 80, 129, 166,
        97, 81, 140, 149, 111, 86, 129, 170, 135, 104, 132, 187, 65, 120, 153, 118, 66, 117, 154,
        135, 72, 109, 169, 164,
    ];
    let actual = resize_lanczos(
        &input,
        [7, 11, 3],
        [13, 5],
        crate::media::image::ResizeRounding::Fixed22,
    )?;
    ensure!(
        actual == expected,
        "Lanczos 3-channel golden mismatch: {actual:?}"
    );
    ensure!(
        actual
            .iter()
            .zip(expected.iter().rev())
            .any(|(a, b)| a != b),
        "reversed-coordinate control did not discriminate"
    );
    let input: Vec<u8> = (0..7 * 11 * 4)
        .map(|i| ((i * 37 + 11) % 251) as u8)
        .collect();
    let expected: &[u8] = &[
        0, 35, 82, 65, 109, 153, 130, 135, 185, 85, 125, 102, 60, 118, 101, 88, 144, 95, 116, 136,
        59, 100, 135, 107, 109, 133, 121, 126, 148, 96, 137, 122, 52, 107, 104, 83, 136, 123, 129,
        144, 91, 136, 161, 161, 108, 102, 106, 110, 115, 107, 152, 157, 46, 101, 116, 83, 125, 157,
        144, 152, 83, 122, 151, 135, 102, 104, 99, 105, 128, 119, 161, 182, 73, 121, 139, 115, 124,
        137, 132, 137, 26, 60, 104, 76, 95, 131, 107, 109, 154, 123, 161, 180, 87, 134, 147, 142,
        130, 89, 104, 117, 48, 101, 144, 111, 99, 114, 121, 105, 134, 116, 153, 169, 72, 121, 135,
        113, 122, 116, 120, 129, 87, 130, 167, 158, 96, 86, 124, 100, 106, 106, 146, 160, 40, 93,
        115, 82, 115, 150, 138, 144, 133, 105, 142, 111, 80, 100, 115, 102, 129, 108, 151, 167, 68,
        117, 133, 111, 118, 116, 118, 125, 171, 41, 87, 67, 70, 126, 103, 101, 146, 118, 154, 172,
        82, 126, 139, 133, 120, 81, 97, 110, 89, 91, 137, 106, 79, 128, 106, 93, 117, 133, 146,
        160, 56, 96, 115, 95, 111, 125, 119, 128, 86, 120, 164, 163, 87, 122, 116, 96, 98, 134,
        139, 152, 33, 72, 109, 77, 105, 139, 132, 135, 128, 124, 165, 176, 78, 122, 118, 110, 125,
        116, 141, 157, 64, 108, 148, 110, 108, 99, 119, 113, 157, 124, 163, 176, 72, 122, 117, 119,
        144, 103, 143, 162, 79, 126, 164, 135, 111, 57, 104, 98,
    ];
    let actual = resize_lanczos(
        &input,
        [7, 11, 4],
        [13, 5],
        crate::media::image::ResizeRounding::Fixed22,
    )?;
    ensure!(
        actual == expected,
        "Lanczos 4-channel golden mismatch: {actual:?}"
    );
    ensure!(
        actual
            .iter()
            .zip(expected.iter().rev())
            .any(|(a, b)| a != b),
        "reversed-coordinate control did not discriminate"
    );
    println!("PASS lanczos_u8_reference rgb=exact rgba=exact reversed_coordinates=rejected");
    Ok(())
}
#[test]
fn image_input_files_use_the_model_patch_width() -> Result<()> {
    let root: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/data/minicpm-config.json"))?;
    let spec = ModelSpec::minicpm(
        &root,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let width = spec
        .vision
        .as_ref()
        .unwrap()
        .patch_elements(spec.architecture)?;
    assert_eq!(width, 588);
    let prepared = PreparedInput {
        modality_ids: vec![0, 1, 1, 0],
        pixel_values: (0..16 * width).map(|i| i as f32 / 1024.0).collect(),
        grids: vec![ImageGrid { t: 1, h: 4, w: 4 }],
    };
    let ids = [1u32, 2, 3, 4];
    let path =
        std::env::temp_dir().join(format!("ff-image-roundtrip-minicpm-{}", std::process::id()));
    prepared.save(&spec, &ids, &path)?;
    let replay = PreparedInput::read(&spec, &path, &ids)?;
    assert_eq!(replay.grids, prepared.grids);
    assert_eq!(replay.modality_ids, prepared.modality_ids);
    assert_eq!(replay.pixel_values, prepared.pixel_values);
    let qwen: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?;
    let qwen = ModelSpec::qwen(&qwen, &serde_json::Value::Null)?;
    assert!(PreparedInput::read(&qwen, &path, &ids).is_err());
    let mut mismatched = prepared;
    mismatched.pixel_values.pop();
    assert!(mismatched.save(&spec, &ids, &path).is_err());
    std::fs::remove_file(&path)?;
    Ok(())
}

#[test]
fn smart_resize_matches_qwen_grid_and_rejects_invalid_dimensions() -> Result<()> {
    assert_eq!(smart_resize(1024, 1024, 65536, 16777216)?, (1024, 1024));
    assert_eq!(smart_resize(1500, 900, 65536, 16777216)?, (1504, 896));
    assert_eq!(smart_resize(64, 64, 65536, 16777216)?, (256, 256));
    assert_eq!(smart_resize(80, 80, 1024, 16777216)?, (64, 64));
    assert!(smart_resize(0, 32, 65536, 16777216).is_err());
    assert!(smart_resize(1, 201, 65536, 16777216).is_err());
    Ok(())
}

#[test]
fn png_data_url_decodes_rgb_without_alpha_compositing() -> Result<()> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, 2, 1);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()?
            .write_image_data(&[255, 0, 0, 0, 0, 128, 255, 255])?;
    }
    let data = base64::encode(&bytes);
    let image = load_image(&format!("data:image/png;base64,{data}"))?;
    assert_eq!((image.width, image.height), (2, 1));
    assert_eq!(image.pixels, [255, 0, 0, 0, 128, 255]);
    assert!(load_image(&format!("data:image/jpeg;base64,{data}")).is_err());
    assert!(load_image("https://example.com/image.png").is_err());
    assert!(load_image("data:image/gif;base64,R0lGODlh").is_err());
    Ok(())
}

#[test]
#[ignore = "requires FF_JPEG_REFERENCE generated with Pillow"]
fn jpeg_rgb_gray_and_cmyk_match_reference() -> Result<()> {
    let path = std::env::var("FF_JPEG_REFERENCE")?;
    let cases: serde_json::Value = serde_json::from_reader(std::fs::File::open(path)?)?;
    for case in cases.as_array().context("JPEG cases")? {
        let file = case["file"].as_str().context("JPEG path")?;
        let image = decode_image(&std::fs::read(file)?, None)?;
        let expected = std::fs::read(case["rgb"].as_str().context("RGB path")?)?;
        assert_eq!(image.width as u64, case["width"].as_u64().unwrap());
        assert_eq!(image.height as u64, case["height"].as_u64().unwrap());
        assert_eq!(image.pixels, expected, "{file}");
    }
    Ok(())
}

#[test]
#[ignore = "requires FF_Q38_MODEL, FF_Q38_FIXTURE_DIR and FF_Q38_IMAGE_DIR"]
fn v5_processor_pixels_grid_and_ids() -> Result<()> {
    let model = std::env::var("FF_Q38_MODEL")?;
    let fixtures = std::env::var("FF_Q38_FIXTURE_DIR")?;
    let media = std::env::var("FF_Q38_IMAGE_DIR")?;
    let model = Path::new(&model);
    let processor = Processor::load(model, None)?.context("Qwen image processor")?;
    let tokenizer = Shared::load(Path::new(&model))?;
    let prompt = "<|vision_start|><|image_pad|><|vision_end|>Describe every text block and figure in this document image, then summarize its purpose.";
    for (name, file) in [
        ("img-report", "img1.png"),
        ("img-nonsquare", "img-nonsquare.png"),
        ("img-marker", "img-marker.png"),
        ("img-tiny", "img-tiny.png"),
    ] {
        let bytes = std::fs::read(Path::new(&fixtures).join(format!("{name}.safetensors")))?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let integers = |key: &str| -> Result<Vec<i64>> {
            Ok(tensors
                .tensor(key)?
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect())
        };
        let expected_grid = integers("image_grid_thw")?;
        let image = decode_image(&std::fs::read(Path::new(&media).join(file))?, None)?;
        let packed = processor.prepare_rgb(&image)?;
        assert_eq!(
            [
                packed.grids[0].t as i64,
                packed.grids[0].h as i64,
                packed.grids[0].w as i64
            ],
            expected_grid.as_slice(),
            "{name} grid"
        );
        let expected = tensors.tensor("pixel_values_fp32")?;
        let bf16 = tensors.tensor("pixel_values_bf16")?;
        let u8_values = tensors.tensor("pixel_values_uint8")?;
        assert_eq!(expected.shape(), [packed.grids[0].patch_rows()?, 1536]);
        let mut f32_max = 0.0_f32;
        let mut bf16_max = 0.0_f32;
        let mut bf16_different = 0;
        let mut u8_max = 0_u8;
        for (((actual, f32_bytes), bf16_bytes), &byte) in packed
            .pixel_values
            .iter()
            .zip(expected.data().as_chunks::<4>().0)
            .zip(bf16.data().as_chunks::<2>().0)
            .zip(u8_values.data())
        {
            let reference = f32::from_le_bytes(*f32_bytes);
            let reference_bf16 = half::bf16::from_bits(u16::from_le_bytes(*bf16_bytes));
            let actual_bf16 = half::bf16::from_f32(*actual);
            f32_max = f32_max.max((actual - reference).abs());
            bf16_max = bf16_max.max((actual_bf16.to_f32() - reference_bf16.to_f32()).abs());
            bf16_different += usize::from(actual_bf16.to_bits() != reference_bf16.to_bits());
            let actual_byte = ((actual + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            u8_max = u8_max.max(actual_byte.abs_diff(byte));
        }
        let resized = image.width != packed.grids[0].w as usize * 16
            || image.height != packed.grids[0].h as usize * 16;
        let tolerance = if resized {
            4.0 / 255.0 + 4.0 * f32::EPSILON
        } else {
            4.0 * f32::EPSILON
        };
        println!(
            "{}",
            serde_json::json!({"case":name,"grid":expected_grid,"resized":resized,"u8_max":u8_max,"fp32_max":f32_max,"bf16_max":bf16_max,"bf16_different":bf16_different,"fp32_tolerance":tolerance})
        );
        assert!(
            u8_max <= if resized { 2 } else { 0 },
            "{name} resized byte error"
        );
        assert!(f32_max <= tolerance, "{name} fp32 error");
        assert!(bf16_max <= tolerance + 1.0 / 256.0, "{name} bf16 error");
        if !resized {
            assert_eq!(bf16_different, 0, "{name} bf16 identity");
        }
        let ids = tokenizer.encode_chat(prompt)?;
        let (expanded, prepared) = processor.expand(&ids, vec![packed], Vec::new(), 4096)?;
        let expected_ids: Vec<_> = integers("input_ids")?
            .into_iter()
            .map(|i| i as u32)
            .collect();
        assert_eq!(expanded, expected_ids, "{name} processor IDs");
        assert_eq!(prepared.grids.len(), 1);
    }
    Ok(())
}

#[test]
fn video_sampling_matches_the_model_definition() -> Result<()> {
    let short = VideoMetadata {
        total_num_frames: 60,
        fps: 30.0,
        duration: 2.0,
    };
    assert_eq!(sample_frame_indices(&short, 8, 1)?, vec![0, 30]);
    let fraction = VideoMetadata {
        total_num_frames: 12,
        fps: 30.0,
        duration: 0.4,
    };
    assert_eq!(sample_frame_indices(&fraction, 8, 1)?, vec![0]);
    let nine = VideoMetadata {
        total_num_frames: 216,
        fps: 24.0,
        duration: 9.0,
    };
    assert_eq!(
        sample_frame_indices(&nine, 8, 1)?,
        vec![0, 28, 60, 91, 120, 151, 182, 213]
    );
    let exactly = VideoMetadata {
        total_num_frames: 3_840,
        fps: 30.0,
        duration: 128.0,
    };
    let indices = sample_frame_indices(&exactly, 128, 1)?;
    assert_eq!(indices.len(), 128);
    assert_eq!(&indices[..2], &[0, 30]);
    assert_eq!(&indices[126..], &[3_780, 3_810]);
    // The last linspace position is exactly len - 1: 407 s at 30 fps ends at frame 12207.
    let endpoint = VideoMetadata {
        total_num_frames: 12_210,
        fps: 30.0,
        duration: 407.0,
    };
    let indices = sample_frame_indices(&endpoint, 128, 1)?;
    assert_eq!(indices.len(), 128);
    assert_eq!(&indices[..4], &[0, 96, 192, 288]);
    assert_eq!(&indices[124..], &[11_916, 12_012, 12_108, 12_207]);
    assert_eq!(video_duration(3_000, 30_000, 1_001), 100.1);
    let ntsc = VideoMetadata {
        total_num_frames: 3_000,
        fps: 30_000.0 / 1_001.0,
        duration: video_duration(3_000, 30_000, 1_001),
    };
    assert_eq!(
        sample_frame_indices(&ntsc, 8, 1)?,
        vec![0, 425, 854, 1_282, 1_708, 2_136, 2_565, 2_994]
    );
    Ok(())
}

#[test]
fn sampling_bounds_a_huge_container_duration() -> Result<()> {
    let meta = VideoMetadata {
        total_num_frames: 30,
        fps: 30.0,
        duration: 1e12,
    };
    let indices = sample_frame_indices(&meta, 4, 1)?;
    assert_eq!(indices.len(), 4);
    assert!(indices.iter().all(|&index| index < 30), "{indices:?}");
    assert_eq!(indices[0], 0);
    let processor = video_processor()?;
    let probed = ProbedVideo {
        width: 1280,
        height: 720,
        numerator: 30,
        denominator: 1_000_000_000_000,
        frames: 30,
    };
    assert_eq!(probed.metadata()?.duration, 1e12);
    let error = processor
        .plan_probed_video(
            ScratchVideo::write(&[], "mp4")?,
            probed,
            VideoOptions {
                max_num_frames: u32::MAX as usize,
                stack_frames: 1,
                max_slice_nums: Some(1),
            },
            4096,
        )
        .unwrap_err();
    eprintln!(
        "PASS video_sample_capacity duration=1e12 max_num_frames={} error={error}",
        u32::MAX
    );
    Ok(())
}

#[test]
#[ignore = "requires FF_VIDEO_DECODE_REFERENCE and FF_VIDEO_CLIPS"]
fn video_selected_frames_match_the_full_decode_and_fixture8() -> Result<()> {
    let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(
        std::env::var_os("FF_VIDEO_DECODE_REFERENCE")
            .context("FF_VIDEO_DECODE_REFERENCE missing")?,
    )?)?;
    let clips = std::path::PathBuf::from(
        std::env::var_os("FF_VIDEO_CLIPS").context("FF_VIDEO_CLIPS missing")?,
    );
    let cases = reference["clips"].as_object().context("clips map")?;
    for (name, case) in cases {
        let bytes = std::fs::read(clips.join(case["file"].as_str().context("clip file")?))?;
        let (source, probed) = probe_video(&bytes)?;
        let metadata = probed.metadata()?;
        let pyav = &case["transformers_pyav"];
        assert_eq!(
            metadata.total_num_frames as u64,
            pyav["total_num_frames"]
                .as_u64()
                .context("pyav frame count")?,
            "{name} frames"
        );
        assert_eq!(
            metadata.fps,
            pyav["fps"].as_f64().context("pyav fps")?,
            "{name} fps"
        );
        assert_eq!(
            metadata.duration,
            pyav["duration"].as_f64().context("pyav duration")?,
            "{name} duration"
        );
        let expected: Vec<usize> = case["sampled_indices_max4_stack1"]
            .as_array()
            .context("sampled indices")?
            .iter()
            .map(|value| Ok(value.as_u64().context("index")? as usize))
            .collect::<Result<_>>()?;
        let sampled = sample_frame_indices(&metadata, 4, 1)?;
        assert_eq!(sampled, expected, "{name} sampled indices");
        let selected = decode_video_indices(&source, &probed, &sampled)?;
        let full = decode_video(&bytes)?.frames;
        assert_eq!(selected.len(), sampled.len(), "{name} selected count");
        for (frame, &index) in selected.iter().zip(&sampled) {
            let expected_frame = full
                .get(index)
                .with_context(|| format!("{name} frame {index}"))?;
            assert_eq!(frame.width, expected_frame.width, "{name} frame {index}");
            assert_eq!(frame.height, expected_frame.height, "{name} frame {index}");
            assert_eq!(
                frame.pixels, expected_frame.pixels,
                "{name} frame {index} pixels"
            );
        }
    }
    Ok(())
}

#[test]
fn selected_frame_stream_preserves_order_repeats_and_storage_bound() -> Result<()> {
    let probed = ProbedVideo {
        width: 1280,
        height: 720,
        numerator: 30,
        denominator: 1,
        frames: 3,
    };
    let indices = [2, 0, 2, 1];
    let frame_bytes = probed.frame_bytes()?;
    assert_ne!(frame_bytes % 251, 0);
    assert_ne!(frame_bytes % 4093, 0);
    let expected = indices.len() * frame_bytes;
    let mut output = FrameOutput::new(&probed, &indices, &[0, 1, 2])?;
    let mut peak = output.rgb_owned_bytes();
    let pattern = |offset: usize| ((offset * 37 + offset / frame_bytes * 11) % 251) as u8;
    for first in (0..3 * frame_bytes).step_by(4093) {
        let last = (first + 4093).min(3 * frame_bytes);
        let chunk = (first..last).map(pattern).collect::<Vec<_>>();
        output.push(&chunk)?;
        peak = peak.max(output.rgb_owned_bytes());
        assert!(
            peak <= expected + frame_bytes,
            "owned={peak} bound={}",
            expected + frame_bytes
        );
    }
    let frames = output.finish()?;
    for (frame, index) in frames.iter().zip(indices) {
        assert_eq!((frame.width, frame.height), (1280, 720));
        assert_eq!(frame.pixels.len(), frame_bytes);
        assert!(
            frame
                .pixels
                .iter()
                .enumerate()
                .all(|(i, &byte)| byte == pattern(index * frame_bytes + i))
        );
    }
    let mut short = FrameOutput::new(&probed, &[0], &[0])?;
    short.push(&[1, 2])?;
    assert!(short.finish().is_err());
    let mut excess = FrameOutput::new(&probed, &[0], &[0])?;
    assert!(excess.push(&vec![0; frame_bytes + 1]).is_err());
    eprintln!(
        "PASS frame_stream layout=[4,720,1280,3] unique=3 frame_bytes={frame_bytes} rgb_peak_bytes={peak} bound_bytes={}",
        expected + frame_bytes
    );
    Ok(())
}

fn build_ffmpeg_clip_to(path: &Path, source: &str, extra: &[&str]) -> Result<()> {
    let status = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-f", "lavfi", "-i", source])
        .args(extra)
        .args(["-pix_fmt", "yuv420p", "-c:v", "libx264", "-y"])
        .arg(path)
        .status()
        .context("run ffmpeg to build test clip")?;
    ensure!(status.success(), "ffmpeg failed to build test clip");
    Ok(())
}

fn build_ffmpeg_clip(source: &str, extra: &[&str]) -> Result<Vec<u8>> {
    let clip = ScratchVideo::write(&[], "mp4")?;
    build_ffmpeg_clip_to(clip.path(), source, extra)?;
    Ok(std::fs::read(clip.path())?)
}

#[test]
#[ignore = "requires system ffmpeg"]
fn video_selected_frames_preserve_repeated_low_fps_samples() -> Result<()> {
    let bytes = build_ffmpeg_clip("testsrc=size=64x48:rate=1/2", &["-frames:v", "2"])?;
    let (source, probed) = probe_video(&bytes)?;
    let metadata = probed.metadata()?;
    assert_eq!(metadata.total_num_frames, 2);
    assert_eq!(metadata.fps, 0.5);
    assert_eq!(metadata.duration, 4.0);
    let indices = sample_frame_indices(&metadata, 4, 1)?;
    assert_eq!(indices, [0, 0, 1, 1]);
    let selected = decode_video_indices(&source, &probed, &indices)?;
    let full = decode_video(&bytes)?;
    assert_eq!(selected.len(), 4);
    assert_ne!(full.frames[0].pixels, full.frames[1].pixels);
    for (frame, &index) in selected.iter().zip(&indices) {
        assert_eq!((frame.width, frame.height), (64, 48));
        assert_eq!(frame.pixels, full.frames[index].pixels);
    }
    assert_eq!(selected[0].pixels, selected[1].pixels);
    assert_eq!(selected[2].pixels, selected[3].pixels);
    let processor = video_processor()?;
    let packed = processor.pack_video_frames(
        &selected,
        &VideoOptions {
            max_num_frames: 4,
            stack_frames: 1,
            max_slice_nums: Some(1),
        },
    )?;
    assert_eq!(packed.frames.len(), 4);
    assert_eq!(packed.frames[0].pixel_values, packed.frames[1].pixel_values);
    assert_eq!(packed.frames[2].pixel_values, packed.frames[3].pixel_values);
    Ok(())
}

fn video_processor() -> Result<Processor> {
    let root: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/data/minicpm-config.json"))?;
    let spec = ModelSpec::minicpm(
        &root,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    Ok(Processor {
        spec,
        config: ImageConfig::MiniCpm(MiniCpmConfig {
            max_slice_nums: 9,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            mrope_mode: "canvas".into(),
        }),
        image_id: Some(ImageId {
            start: 100,
            end: 101,
            digits: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        }),
    })
}

fn constant_frame(width: usize, height: usize, level: u8) -> RgbImage {
    RgbImage {
        width,
        height,
        pixels: vec![level; width * height * 3],
    }
}

#[test]
fn video_frame_crops_pack_in_sample_order() -> Result<()> {
    let processor = video_processor()?;
    let patch = processor
        .spec
        .vision
        .as_ref()
        .unwrap()
        .patch_elements(processor.spec.architecture)?;
    let frames: Vec<RgbImage> = (0..4)
        .map(|i| constant_frame(64, 48, (i * 40) as u8))
        .collect();
    let meta = VideoMetadata {
        total_num_frames: 4,
        fps: 2.0,
        duration: 2.0,
    };
    let options = VideoOptions {
        max_num_frames: 2,
        stack_frames: 1,
        max_slice_nums: Some(1),
    };
    let packed = processor.prepare_video(&frames, &meta, &options)?;
    assert_eq!(packed.frames.len(), 2);
    let mut rows = 0usize;
    for frame in &packed.frames {
        assert_eq!((frame.rows, frame.cols), (0, 0));
        assert_eq!(frame.grids.len(), 1);
        rows += frame.grids[0].patch_rows()?;
    }
    let total: usize = packed
        .frames
        .iter()
        .map(|frame| frame.pixel_values.len())
        .sum();
    assert_eq!(total, rows * patch);
    assert_ne!(packed.frames[0].pixel_values, packed.frames[1].pixel_values);
    let sliced = VideoOptions {
        max_num_frames: 1,
        stack_frames: 1,
        max_slice_nums: Some(9),
    };
    let large = vec![constant_frame(640, 480, 77), constant_frame(640, 480, 12)];
    let meta = VideoMetadata {
        total_num_frames: 2,
        fps: 1.0,
        duration: 2.0,
    };
    let packed = processor.prepare_video(&large, &meta, &sliced)?;
    assert_eq!(packed.frames.len(), 1);
    assert_eq!(packed.frames[0].grids.len(), 3);
    assert_eq!(packed.frames[0].rows * packed.frames[0].cols, 2);
    let single = VideoMetadata {
        total_num_frames: 1,
        fps: 1.0,
        duration: 1.0,
    };
    let only = processor.prepare_video(&[constant_frame(640, 480, 77)], &single, &sliced)?;
    assert_eq!(packed.frames[0].pixel_values, only.frames[0].pixel_values);
    assert_eq!(packed.frames[0].grids, only.frames[0].grids);
    Ok(())
}

#[test]
fn video_pixels_interleave_like_the_same_frames_as_images() -> Result<()> {
    let processor = video_processor()?;
    let vision = processor.spec.vision.as_ref().unwrap();
    let frames = video_frames(2, 64, 48);
    let options = VideoOptions {
        max_num_frames: 2,
        stack_frames: 1,
        max_slice_nums: Some(1),
    };
    let video = processor.prepare_video(&frames, &video_meta(2), &options)?;
    let images = frames
        .iter()
        .map(|frame| processor.prepare_rgb(frame))
        .collect::<Result<Vec<_>>>()?;
    let (_, video_prepared) =
        processor.expand(&[vision.video_token], Vec::new(), vec![video], 4096)?;
    let (_, image_prepared) = processor.expand(
        &[vision.image_token, vision.image_token],
        images,
        Vec::new(),
        4096,
    )?;
    assert_eq!(video_prepared.pixel_values, image_prepared.pixel_values);
    assert_eq!(video_prepared.grids, image_prepared.grids);
    Ok(())
}

#[test]
fn video_preparation_validates_frames_metadata_and_scope() -> Result<()> {
    let sample_meta = VideoMetadata {
        total_num_frames: 60,
        fps: 30.0,
        duration: 2.0,
    };
    assert!(sample_frame_indices(&sample_meta, 8, 3).is_err());
    assert!(sample_frame_indices(&sample_meta, 0, 1).is_err());
    for bad in [
        VideoMetadata {
            total_num_frames: 0,
            ..sample_meta
        },
        VideoMetadata {
            fps: f64::NAN,
            ..sample_meta
        },
        VideoMetadata {
            duration: 0.0,
            ..sample_meta
        },
        VideoMetadata {
            total_num_frames: 10,
            ..sample_meta
        },
    ] {
        assert!(sample_frame_indices(&bad, 8, 1).is_err());
    }

    let processor = video_processor()?;
    let frames = vec![constant_frame(64, 48, 3)];
    let options = VideoOptions {
        max_num_frames: 1,
        stack_frames: 1,
        max_slice_nums: None,
    };
    let meta = VideoMetadata {
        total_num_frames: 2,
        fps: 1.0,
        duration: 2.0,
    };
    assert!(processor.prepare_video(&frames, &meta, &options).is_err());
    let meta = VideoMetadata {
        total_num_frames: 1,
        fps: 1.0,
        duration: 1.0,
    };
    let zero_slices = VideoOptions {
        max_num_frames: 1,
        stack_frames: 1,
        max_slice_nums: Some(0),
    };
    assert!(
        processor
            .prepare_video(&frames, &meta, &zero_slices)
            .is_err()
    );
    let mut bytes = video_frames(1, 64, 48);
    bytes[0].pixels.pop();
    assert!(processor.prepare_video(&bytes, &meta, &options).is_err());
    let mut mixed = video_frames(2, 64, 48);
    mixed[1] = constant_frame(64, 32, 5);
    assert!(
        processor
            .prepare_video(&mixed, &video_meta(2), &options)
            .is_err()
    );

    for probe in [
        serde_json::json!({"streams": []}),
        serde_json::json!({"streams": [{"height": 48, "avg_frame_rate": "10/1", "nb_read_frames": "3"}]}),
        serde_json::json!({"streams": [{"width": 64, "height": 0, "avg_frame_rate": "10/1", "nb_read_frames": "3"}]}),
        serde_json::json!({"streams": [{"width": 64, "height": 48, "nb_read_frames": "3"}]}),
        serde_json::json!({"streams": [{"width": 64, "height": 48, "avg_frame_rate": "0/0", "nb_read_frames": "3"}]}),
        serde_json::json!({"streams": [{"width": 64, "height": 48, "avg_frame_rate": "10", "nb_read_frames": "3"}]}),
        serde_json::json!({"streams": [{"width": 64, "height": 48, "avg_frame_rate": "10/1", "nb_read_frames": "0"}]}),
        serde_json::json!({"streams": [{"width": 64, "height": 48, "avg_frame_rate": "10/1", "nb_read_frames": "3x"}]}),
        serde_json::json!({"streams": [{"width": 64, "height": 48, "avg_frame_rate": "10/1", "nb_read_frames": "N/A"}]}),
        serde_json::json!({"streams": [{"width": 64, "height": 48, "avg_frame_rate": "10/1"}]}),
    ] {
        assert!(
            parse_probe(&serde_json::to_vec(&probe)?).is_err(),
            "{probe}"
        );
    }

    for url in [
        "https://example.com/video.mp4",
        "data:video/webm;base64,AAAA",
        "data:video/mp4,AAAA",
        "data:video/mp4;base64,!!!!",
    ] {
        assert!(load_encoded_video(url).is_err(), "{url}");
    }

    let vision = processor.spec.vision.as_ref().unwrap();
    assert!(
        processor
            .expand(&[vision.video_token], Vec::new(), Vec::new(), 4096)
            .is_err()
    );
    assert!(
        processor
            .expand(
                &[5],
                Vec::new(),
                vec![PackedVideo { frames: Vec::new() }],
                4096,
            )
            .is_err()
    );
    let video = processor.prepare_video(&frames, &meta, &options)?;
    let (expanded, mut prepared) =
        processor.expand(&[vision.video_token], Vec::new(), vec![video], 4096)?;
    let visual = prepared
        .modality_ids
        .iter()
        .position(|&m| m == 2)
        .context("no video modality")?;
    prepared.modality_ids[visual] = 3;
    assert!(
        prepared
            .input(&expanded)
            .validate(&processor.spec, 4096)
            .is_err()
    );
    Ok(())
}

fn video_frames(count: usize, width: usize, height: usize) -> Vec<RgbImage> {
    (0..count)
        .map(|i| constant_frame(width, height, (i * 37) as u8))
        .collect()
}

fn video_meta(count: usize) -> VideoMetadata {
    VideoMetadata {
        total_num_frames: count,
        fps: 1.0,
        duration: count as f64,
    }
}

#[test]
fn ffprobe_metadata_parses_geometry_rate_and_frame_count() -> Result<()> {
    let report = serde_json::json!({
        "streams": [{"width": 64, "height": 48, "avg_frame_rate": "30000/1001",
                     "nb_read_frames": "3"}],
    });
    let probed = parse_probe(&serde_json::to_vec(&report)?)?;
    assert_eq!((probed.width, probed.height), (64, 48));
    assert_eq!((probed.numerator, probed.denominator), (30000, 1001));
    assert_eq!(probed.frames, 3);
    Ok(())
}

#[test]
#[ignore = "requires system ffmpeg"]
fn video_decoding_uses_ffprobe_metadata_and_ffmpeg_frames() -> Result<()> {
    let bytes = build_ffmpeg_clip("testsrc=size=64x48:rate=10:duration=1.5", &[])?;
    let video = decode_video(&bytes)?;
    assert_eq!(video.frames.len(), 15);
    assert_eq!(video.metadata.total_num_frames, 15);
    assert_eq!(video.metadata.fps, 10.0);
    assert_eq!(video.metadata.duration, 1.5);
    assert_eq!((video.frames[0].width, video.frames[0].height), (64, 48));
    assert_eq!(video.frames[0].pixels.len(), 64 * 48 * 3);
    let processor = video_processor()?;
    let options = VideoOptions {
        max_num_frames: 4,
        stack_frames: 1,
        max_slice_nums: Some(1),
    };
    let packed = processor.prepare_video(&video.frames, &video.metadata, &options)?;
    assert_eq!(packed.frames.len(), 2);
    let vision = processor.spec.vision.as_ref().unwrap();
    let (expanded, _) = processor.expand(&[vision.video_token], Vec::new(), vec![packed], 4096)?;
    assert_eq!(
        expanded
            .iter()
            .filter(|&&id| id == vision.video_token)
            .count(),
        126
    );
    let ntsc_bytes = build_ffmpeg_clip("testsrc=size=64x48:rate=30000/1001", &["-frames:v", "30"])?;
    let ntsc = decode_video(&ntsc_bytes)?;
    assert_eq!(ntsc.metadata.total_num_frames, 30);
    assert_eq!(ntsc.metadata.fps, 30_000.0 / 1_001.0);
    assert_eq!(ntsc.metadata.duration, 1.001);
    assert!(decode_video(b"not a video container").is_err());
    Ok(())
}

#[test]
#[ignore = "requires system ffmpeg"]
fn video_request_matches_fixture4_token_counts() -> Result<()> {
    let bytes = build_ffmpeg_clip("testsrc=size=1280x720:rate=30:duration=3.1", &[])?;
    let url = format!("data:video/mp4;base64,{}", base64::encode(bytes));
    let processor = video_processor()?;
    let options = VideoOptions {
        max_num_frames: 128,
        stack_frames: 1,
        max_slice_nums: Some(1),
    };
    let planned = processor.plan_video(&url, options, 4096)?;
    assert_eq!(planned.indices, vec![0, 30, 60, 90]);
    let metadata = planned.probed.metadata()?;
    assert_eq!(metadata.total_num_frames, 93);
    assert_eq!(metadata.fps, 30.0);
    assert_eq!(metadata.duration, 3.1);
    assert_eq!((planned.probed.height, planned.probed.width), (720, 1280));
    let vision = processor.spec.vision.as_ref().unwrap();
    let (grids, rows, cols) = mini_cpm_grids(720, 1280, vision.patch as usize, 1)?;
    assert_eq!((grids[0].h, grids[0].w), (24, 44));
    assert_eq!((rows, cols), (0, 0));
    assert_eq!(processor.video_tokens(&planned)?, 272);
    let error = processor
        .plan_video(&url, options, processor.video_tokens(&planned)? - 1)
        .unwrap_err();
    eprintln!("PASS video_sample_capacity below_required error={error}");
    let packed = processor.prepare_planned_video(planned)?;
    assert_eq!(packed.frames.len(), 4);
    for frame in &packed.frames {
        assert_eq!((frame.grids.len(), frame.rows, frame.cols), (1, 0, 0));
        assert_eq!((frame.grids[0].h, frame.grids[0].w), (24, 44));
    }
    let ids = vec![5u32, 9, vision.video_token, 7];
    let (expanded, prepared) = processor.expand(&ids, Vec::new(), vec![packed], 4096)?;
    assert_eq!(expanded.len(), ids.len() - 1 + 272);
    assert_eq!(
        expanded
            .iter()
            .filter(|&&id| id == vision.video_token)
            .count(),
        264
    );
    assert_eq!(prepared.grids.len(), 4);
    Ok(())
}

fn ffprobe_report(path: &Path, entries: &str) -> Result<serde_json::Value> {
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            entries,
            "-of",
            "json",
        ])
        .arg(format!("file:{}", path.display()))
        .output()
        .context("run ffprobe")?;
    assert!(probe.status.success());
    serde_json::from_slice(&probe.stdout).context("parse ffprobe JSON")
}

#[test]
#[ignore = "requires system ffmpeg"]
fn video_decoding_keeps_variable_frame_timing() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("ff-video-vfr-{}", std::process::id()));
    std::fs::create_dir_all(&directory)?;
    let path = directory.join("vfr.mp4");
    build_ffmpeg_clip_to(
        &path,
        "testsrc=size=64x48:rate=30:duration=1",
        &[
            "-vf",
            "select='eq(n,0)+eq(n,1)+eq(n,5)+eq(n,6)+eq(n,7)+eq(n,13)'",
            "-fps_mode",
            "vfr",
        ],
    )?;
    let count = ffprobe_report(&path, "stream=nb_read_frames")?["streams"][0]["nb_read_frames"]
        .as_str()
        .context("nb_read_frames missing")?
        .parse::<usize>()?;
    assert_eq!(count, 6);
    let bytes = std::fs::read(&path)?;
    let reference = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-noautorotate", "-i"])
        .arg(format!("file:{}", path.display()))
        .args([
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
        .context("run ffmpeg passthrough decode")?;
    std::fs::remove_dir_all(&directory)?;
    assert!(reference.status.success());
    let video = decode_video(&bytes)?;
    assert_eq!(video.frames.len(), count);
    assert_eq!(video.metadata.fps, 15.0);
    assert_eq!(video.metadata.duration, 0.4);
    let decoded: Vec<u8> = video
        .frames
        .iter()
        .flat_map(|frame| frame.pixels.iter().copied())
        .collect();
    assert_eq!(decoded, reference.stdout);
    Ok(())
}

#[test]
#[ignore = "requires system ffmpeg"]
fn video_metadata_uses_the_decoded_count_over_the_header_duration() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("ff-video-header-{}", std::process::id()));
    std::fs::create_dir_all(&directory)?;
    let clip = directory.join("video.mp4");
    let audio = directory.join("audio.mkv");
    let padded = directory.join("padded.mp4");
    build_ffmpeg_clip_to(&clip, "testsrc=size=64x48:rate=30", &["-frames:v", "300"])?;
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            "12",
            "-c:a",
            "aac",
            "-y",
        ])
        .arg(&audio)
        .status()
        .context("run ffmpeg to build the 12 s audio track")?;
    assert!(status.success());
    let status = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&clip)
        .arg("-i")
        .arg(&audio)
        .args([
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-y",
        ])
        .arg(&padded)
        .status()
        .context("run ffmpeg to mux the padded container")?;
    assert!(status.success());
    let header = ffprobe_report(&padded, "format=duration")?["format"]["duration"]
        .as_str()
        .context("format duration missing")?
        .parse::<f64>()?;
    let bytes = std::fs::read(&padded)?;
    std::fs::remove_dir_all(&directory)?;
    let decoded = decode_video(&bytes)?;
    assert_eq!(decoded.metadata.total_num_frames, 300);
    assert_eq!(decoded.metadata.fps, 30.0);
    assert_eq!(decoded.metadata.duration, 10.0);
    assert!(
        header > decoded.metadata.duration,
        "header={header} decoded={}",
        decoded.metadata.duration
    );
    let indices = sample_frame_indices(&decoded.metadata, 128, 1)?;
    assert_eq!(indices, (0..10).map(|i| i * 30).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn video_placeholders_match_the_model_definition() -> Result<()> {
    let processor = video_processor()?;
    let vision = processor.spec.vision.as_ref().unwrap();
    let mut options = VideoOptions {
        max_num_frames: 2,
        stack_frames: 1,
        max_slice_nums: Some(1),
    };
    let frames = video_frames(2, 64, 48);
    let video = processor.prepare_video(&frames, &video_meta(2), &options)?;
    let (expanded, prepared) =
        processor.expand(&[vision.video_token], Vec::new(), vec![video], 4096)?;
    assert_eq!(expanded.len(), 130);
    assert_eq!(
        expanded
            .iter()
            .filter(|&&id| id == vision.video_token)
            .count(),
        126
    );
    let expected = [(0u8, 1usize), (2, 63), (0, 1), (0, 1), (2, 63), (0, 1)];
    let mut cursor = 0usize;
    for (modality, len) in expected {
        for &value in &prepared.modality_ids[cursor..cursor + len] {
            assert_eq!(value, modality);
        }
        cursor += len;
    }
    assert_eq!(cursor, 130);
    assert_eq!(prepared.grids.len(), 2);
    assert_eq!(prepared.pixel_values.len(), 2 * 28 * 36 * 588);
    options.max_slice_nums = Some(9);
    let square = video_frames(2, 1024, 1024);
    let video = processor.prepare_video(&square, &video_meta(2), &options)?;
    assert_eq!((video.frames[0].rows, video.frames[0].cols), (2, 3));
    let (expanded, _prepared) =
        processor.expand(&[vision.video_token], Vec::new(), vec![video], 16384)?;
    assert_eq!(expanded.len(), 878);
    assert_eq!(
        expanded
            .iter()
            .filter(|&&id| id == vision.video_token)
            .count(),
        848
    );
    Ok(())
}

#[test]
fn image_and_video_placeholders_expand_in_prompt_order() -> Result<()> {
    let processor = video_processor()?;
    let vision = processor.spec.vision.as_ref().unwrap();
    let image = processor.prepare_rgb(&constant_frame(64, 48, 9))?;
    let options = VideoOptions {
        max_num_frames: 2,
        stack_frames: 1,
        max_slice_nums: Some(1),
    };
    let video = processor.prepare_video(&video_frames(2, 64, 48), &video_meta(2), &options)?;
    let (expanded, prepared) = processor.expand(
        &[vision.image_token, vision.video_token],
        vec![image],
        vec![video],
        4096,
    )?;
    assert_eq!(expanded.len(), 198);
    let video_first = expanded
        .iter()
        .position(|&id| id == vision.video_token)
        .unwrap();
    assert!(expanded[..video_first].contains(&vision.image_token));
    assert_eq!(
        prepared.modality_ids.iter().filter(|&&m| m == 1).count(),
        63
    );
    assert_eq!(
        prepared.modality_ids.iter().filter(|&&m| m == 2).count(),
        126
    );
    assert_eq!(prepared.grids.len(), 3);
    let (_, prepared) = processor.expand(
        &[vision.video_token, vision.image_token],
        vec![processor.prepare_rgb(&constant_frame(64, 48, 9))?],
        vec![processor.prepare_video(&video_frames(2, 64, 48), &video_meta(2), &options)?],
        4096,
    )?;
    assert_eq!(prepared.grids.len(), 3);
    assert_eq!(prepared.modality_ids[1], 2);
    Ok(())
}

#[test]
fn video_canvas_positions_match_the_model_definition() -> Result<()> {
    let processor = video_processor()?;
    let vision = processor.spec.vision.as_ref().unwrap();
    let mut options = VideoOptions {
        max_num_frames: 2,
        stack_frames: 1,
        max_slice_nums: Some(1),
    };
    let video = processor.prepare_video(&video_frames(2, 64, 48), &video_meta(2), &options)?;
    let (expanded, prepared) =
        processor.expand(&[vision.video_token], Vec::new(), vec![video], 4096)?;
    let plan = prepared.input(&expanded).validate(&processor.spec, 4096)?;
    let axes = plan.axes();
    assert_eq!([axes[0][1], axes[1][1], axes[2][1]], [0, 0, 0]);
    assert_eq!([axes[0][66], axes[1][66], axes[2][66]], [10, 10, 10]);
    assert_eq!(plan.rope_delta(), -110);
    options.max_slice_nums = Some(9);
    let video = processor.prepare_video(&video_frames(2, 640, 480), &video_meta(2), &options)?;
    let (expanded, prepared) =
        processor.expand(&[vision.video_token], Vec::new(), vec![video], 8192)?;
    assert_eq!(expanded.len(), 418);
    let plan = prepared.input(&expanded).validate(&processor.spec, 8192)?;
    let axes = plan.axes();
    assert_eq!([axes[0][1], axes[1][1], axes[2][1]], [0, 0, 0]);
    assert_eq!([axes[0][66], axes[1][66], axes[2][66]], [0, 0, 0]);
    assert_eq!([axes[0][138], axes[1][138], axes[2][138]], [0, 0, 7]);
    assert_eq!([axes[0][210], axes[1][210], axes[2][210]], [15, 15, 15]);
    options.max_slice_nums = Some(1);
    let image = processor.prepare_rgb(&constant_frame(64, 48, 5))?;
    let video = processor.prepare_video(&video_frames(2, 64, 48), &video_meta(2), &options)?;
    let (expanded, prepared) = processor.expand(
        &[vision.image_token, vision.video_token],
        vec![image],
        vec![video],
        4096,
    )?;
    let plan = prepared.input(&expanded).validate(&processor.spec, 4096)?;
    let axes = plan.axes();
    assert_eq!([axes[0][69], axes[1][69], axes[2][69]], [13, 13, 13]);
    assert_eq!([axes[0][134], axes[1][134], axes[2][134]], [23, 23, 23]);
    Ok(())
}

#[test]
fn parallel_lanczos_and_header_guards_are_bit_exact_and_reject_bogus_headers() -> Result<()> {
    fn convolve(taps: &[f64], rounding: ResizeRounding, sample: impl Fn(usize) -> u8) -> u8 {
        match rounding {
            ResizeRounding::F64 => taps
                .iter()
                .enumerate()
                .map(|(i, &wt)| wt * f64::from(sample(i)))
                .sum::<f64>()
                .round()
                .clamp(0.0, 255.0) as u8,
            ResizeRounding::Fixed22 => (taps.iter().enumerate().fold(1i64 << 21, |s, (i, &wt)| {
                s + (wt * 4194304.0).round() as i64 * i64::from(sample(i))
            }) >> 22)
                .clamp(0, 255) as u8,
        }
    }

    assert!(mini_cpm_grids(0, 100, 14, 9).is_err());
    assert!(mini_cpm_grids(16384, 16384, 14, 9).is_err());
    assert!(image_format(&[0xff, 0xd8, 0xff, 0xe0], Some("image/webp")).is_err());
    assert!(image_format(&[0xff, 0xd8, 0xff, 0xe0], Some("image/jpeg")).is_ok());
    // Minimal 16384x16384 8-bit RGBA PNG (signature + IHDR + empty IDAT) exceeds MAX_SOURCE_PIXELS.
    let oversized_png: [u8; 45] = [
        0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0,
        64, 0, 0, 0, 64, 0, 8, 6, 0, 0, 0, 0xa9, 0xc8, 0x10, 0x84, 0, 0, 0, 0, b'I', b'D', b'A',
        b'T', 0x35, 0xaf, 0x06, 0x1e,
    ];
    assert!(decode_image_rgba(&oversized_png, None).is_err());

    let (h, w, oh, ow) = (260usize, 300usize, 272usize, 256usize);
    for channels in [3usize, 4] {
        let mut input = vec![0u8; h * w * channels];
        for (idx, b) in input.iter_mut().enumerate() {
            *b = ((idx.wrapping_mul(97) ^ (idx >> 4).wrapping_mul(29)) & 0xff) as u8;
        }
        for rounding in [ResizeRounding::F64, ResizeRounding::Fixed22] {
            let fast = resize_lanczos(&input, [h, w, channels], [oh, ow], rounding)?;
            let mut src = input.clone();
            if channels == 4 {
                for p in src.as_chunks_mut::<4>().0.iter_mut() {
                    for c in 0..3 {
                        p[c] = ((u32::from(p[c]) * u32::from(p[3]) + 127) / 255) as u8;
                    }
                }
            }
            let wt_h = coefficients_flat(w, ow, (lanczos, 3.0));
            let wt_v = coefficients_flat(h, oh, (lanczos, 3.0));
            let mut horiz = vec![0u8; h * ow * channels];
            for y in 0..h {
                for (x, &(first, off, len)) in wt_h.spans.iter().enumerate() {
                    let taps = &wt_h.values[off..off + len];
                    for c in 0..channels {
                        horiz[(y * ow + x) * channels + c] =
                            convolve(taps, rounding, |i| src[(y * w + first + i) * channels + c]);
                    }
                }
            }
            let mut serial = vec![0u8; oh * ow * channels];
            for (y, &(first, off, len)) in wt_v.spans.iter().enumerate() {
                let taps = &wt_v.values[off..off + len];
                for x in 0..ow {
                    for c in 0..channels {
                        serial[(y * ow + x) * channels + c] = convolve(taps, rounding, |i| {
                            horiz[((first + i) * ow + x) * channels + c]
                        });
                    }
                }
            }
            if channels == 4 {
                for p in serial.as_chunks_mut::<4>().0.iter_mut() {
                    if p[3] != 0 && p[3] != 255 {
                        for c in 0..3 {
                            p[c] = (u32::from(p[c]) * 255 / u32::from(p[3])).min(255) as u8;
                        }
                    }
                }
            }
            assert_eq!(fast, serial, "Lanczos mismatch channels={channels}");
        }
    }
    Ok(())
}

#[test]
fn bicubic_fixed_int16_matches_serial_formula_and_discriminates_from_f64() {
    let (h, w) = (119usize, 251usize);
    let mut pixels = Vec::with_capacity(h * w * 3);
    for y in 0..h {
        for x in 0..w {
            pixels.push(((x * 13 + y * 7) % 256) as u8);
            pixels.push(((x * 5 + y * 17 + 41) % 256) as u8);
            pixels.push(((x * 23 + y * 3 + 97) % 256) as u8);
        }
    }
    let img = RgbImage {
        width: w,
        height: h,
        pixels,
    };
    let axis_fixed = |table: &resize::WeightTable| -> (u32, Vec<i32>) {
        let max_w = table.values.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let shift = (0..=22u32)
            .rev()
            .find(|&s| (max_w * (1u64 << s) as f64) < 32767.5)
            .expect("normalised kernel weight exceeds int16 range");
        let scale = (1u64 << shift) as f64;
        let q = table
            .values
            .iter()
            .map(|&v| (v * scale).round() as i32)
            .collect();
        (shift, q)
    };
    for (ow, oh) in [(384usize, 192usize), (128, 64)] {
        let got = resize::resize_bicubic(&img, ow, oh);
        let wt_h = coefficients_flat(w, ow, (resize::cubic, 2.0));
        let wt_v = coefficients_flat(h, oh, (resize::cubic, 2.0));
        let (sh, qh) = axis_fixed(&wt_h);
        let (sv, qv) = axis_fixed(&wt_v);
        let mut h_fixed = vec![0u8; h * ow * 3];
        let mut h_f64 = vec![0u8; h * ow * 3];
        for y in 0..h {
            for (x, &(first, off, len)) in wt_h.spans.iter().enumerate() {
                for c in 0..3 {
                    let s_fix = (0..len).fold((1i64 << sh) >> 1, |a, i| {
                        a + i64::from(qh[off + i])
                            * i64::from(img.pixels[(y * w + first + i) * 3 + c])
                    });
                    h_fixed[(y * ow + x) * 3 + c] = (s_fix >> sh).clamp(0, 255) as u8;
                    let s_f64 = (0..len).fold(0.0f64, |a, i| {
                        a + wt_h.values[off + i]
                            * f64::from(img.pixels[(y * w + first + i) * 3 + c])
                    });
                    h_f64[(y * ow + x) * 3 + c] = s_f64.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let mut v_fixed = vec![0u8; oh * ow * 3];
        let mut v_f64 = vec![0u8; oh * ow * 3];
        for (y, &(first, off, len)) in wt_v.spans.iter().enumerate() {
            for x in 0..ow {
                for c in 0..3 {
                    let s_fix = (0..len).fold((1i64 << sv) >> 1, |a, i| {
                        a + i64::from(qv[off + i])
                            * i64::from(h_fixed[((first + i) * ow + x) * 3 + c])
                    });
                    v_fixed[(y * ow + x) * 3 + c] = (s_fix >> sv).clamp(0, 255) as u8;
                    let s_f64 = (0..len).fold(0.0f64, |a, i| {
                        a + wt_v.values[off + i] * f64::from(h_f64[((first + i) * ow + x) * 3 + c])
                    });
                    v_f64[(y * ow + x) * 3 + c] = s_f64.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        assert_eq!(got, v_fixed, "bicubic fixed-int16 mismatch {ow}x{oh}");
        let diffs = got.iter().zip(&v_f64).filter(|(a, b)| a != b).count();
        assert!(
            diffs > 0,
            "bicubic did not discriminate from f64 on {ow}x{oh}"
        );
    }
}

/// CPU gate: MiniCPM whole-image and sliced-image preprocessing matches `AutoImageProcessor`
/// (`MiniCPMV4_6ImageProcessor`, torchvision uint8 bicubic) with 0 bit diffs on source and refine.
#[test]
#[ignore = "requires FF_MINICPM_BICUBIC_REF"]
fn minicpm_whole_and_sliced_pixels_match_autoprocessor_bitwise() -> Result<()> {
    let ref_path = crate::test_support::env("FF_MINICPM_BICUBIC_REF")?;
    let bytes = std::fs::read(&ref_path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let processor = video_processor()?;
    let mut total_diffs = 0usize;
    let mut worst = 0.0f32;
    for (tag, expect_sliced) in [("whole", false), ("sliced", true)] {
        let rgb_t = tensors.tensor(&format!("{tag}_rgb"))?;
        let &[h, w, 3] = rgb_t.shape() else {
            anyhow::bail!("{tag}_rgb shape {:?}", rgb_t.shape());
        };
        let img = RgbImage {
            width: w,
            height: h,
            pixels: rgb_t.data().to_vec(),
        };
        let out = processor.prepare_rgb(&img)?;
        ensure!(
            (out.grids.len() > 1) == expect_sliced,
            "{tag}: unexpected grids {:?}",
            out.grids
        );
        let expected = crate::test_support::read_f32(&tensors, &format!("{tag}_pixels"))?;
        ensure!(
            out.pixel_values.len() == expected.len(),
            "{tag}: len {} != {}",
            out.pixel_values.len(),
            expected.len()
        );
        let src_patches = (out.grids[0].h * out.grids[0].w) as usize;
        let tot_patches: usize = out.grids.iter().map(|g| (g.h * g.w) as usize).sum();
        let row_stride = tot_patches * 14;
        let mut src_diffs = 0usize;
        let mut ref_diffs = 0usize;
        let mut max_abs = 0.0f32;
        for c in 0..3 {
            for ky in 0..14 {
                let base = (c * 14 + ky) * row_stride;
                for x in 0..row_stride {
                    let (a, b) = (out.pixel_values[base + x], expected[base + x]);
                    max_abs = max_abs.max((a - b).abs());
                    if a.to_bits() != b.to_bits() {
                        if x < src_patches * 14 {
                            src_diffs += 1;
                        } else {
                            ref_diffs += 1;
                        }
                    }
                }
            }
        }
        println!(
            "MINICPM_BICUBIC_BITWISE case={tag} crops={} elements={} src_diffs={src_diffs} refine_diffs={ref_diffs} max_abs={max_abs:.4e}",
            out.grids.len(),
            expected.len()
        );
        total_diffs += src_diffs + ref_diffs;
        worst = worst.max(max_abs);
    }
    ensure!(
        total_diffs == 0 && worst == 0.0,
        "MiniCPM pixel_values differ from AutoImageProcessor: total_diffs={total_diffs} max_abs={worst:.4e}"
    );
    Ok(())
}
