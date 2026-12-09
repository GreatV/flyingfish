/// Spatial tile grid of a pixel frame: tile height and width, and per axis the tile starts and neighbour overlaps.
#[cfg(test)]
#[test]
#[ignore = "CPU; FF_MODEL companion root, FF_HYPERFLOW_MODEL component, FF_H3_S0 reference fixtures"]
fn hyperflow_preparation_matches_the_published_capture() -> Result<()> {
    use crate::serve::image::RgbImage;
    use safetensors::{Dtype, SafeTensors};
    use sha2::Digest;
    let path = |name| {
        std::env::var_os(name)
            .map(std::path::PathBuf::from)
            .with_context(|| format!("{name} missing"))
    };
    let (model, component, root) = (
        path("FF_MODEL")?,
        path("FF_HYPERFLOW_MODEL")?,
        path("FF_H3_S0")?,
    );
    let arm = root.join("arm-a");
    let integrity: Value = serde_json::from_slice(&fs::read(arm.join("fixture-integrity.json"))?)?;
    let load = |file: &Path| -> Result<(Dtype, Vec<usize>, Vec<u8>)> {
        let relative = file
            .strip_prefix(&arm)?
            .to_str()
            .context("fixture path UTF8")?;
        let bytes = fs::read(file).with_context(|| format!("read {}", file.display()))?;
        let digest = format!("{:x}", sha2::Sha256::digest(&bytes));
        ensure!(
            integrity[relative]["fixture_sha256"].as_str() == Some(digest.as_str()),
            "RUNNER_FAIL fixture integrity {relative}"
        );
        let values = SafeTensors::deserialize(&bytes)?;
        ensure!(
            values.names() == ["value"],
            "RUNNER_FAIL fixture field count {relative}"
        );
        let value = values.tensor("value")?;
        Ok((value.dtype(), value.shape().to_vec(), value.data().to_vec()))
    };
    let difference = |a: &[u8], b: &[u8]| {
        a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(a, b)| a != b).count()
    };
    let spec = H3Spec::parse(&serde_json::from_slice(&fs::read(
        component.join("config.json"),
    )?)?)?;
    ensure!(
        spec.is_hyperflow()?,
        "RUNNER_FAIL HyperFlow component required"
    );
    let text_spec = crate::model_spec::ModelSpec::read(&model.join("text_encoder"))?;
    let vision = text_spec
        .vision
        .as_ref()
        .context("RUNNER_FAIL conditioner vision config")?;
    let pixel_width = vision.patch_elements(text_spec.architecture)?;
    let image = |height, width, offset| RgbImage {
        height,
        width,
        pixels: (0..height * width * 3)
            .map(|i| ((i * 73 + offset) % 251) as u8)
            .collect(),
    };
    let (first, last) = (image(273, 481, 17), image(389, 267, 83));
    let encoder = model.join("text_encoder");
    let tokenizer = crate::serve::detok::Shared::load(&encoder)?;
    let mut defects = 0;
    let mut fields = 0;
    for (case, anchors) in [
        ("text", vec![]),
        ("first", vec![(KeyframeAnchor::First, &first)]),
        ("last", vec![(KeyframeAnchor::Last, &first)]),
        (
            "both",
            vec![
                (KeyframeAnchor::First, &first),
                (KeyframeAnchor::Last, &last),
            ],
        ),
    ] {
        let request = prepare_video(
            &model,
            &spec,
            "A small animal walks beside a wooden bridge in warm daylight.",
            &anchors,
            ((124, 42), (6, (12.0, 3.0))),
            (&encoder, &tokenizer),
        )?;
        let geometry = Geometry::resolve(&spec, request.height, request.width, request.frames)?;
        let layout = PackedLayout::build(
            &spec,
            &geometry,
            &request.text_tags,
            &request
                .keyframes
                .iter()
                .map(|&(anchor, _)| anchor)
                .collect::<Vec<_>>(),
        )?;
        ensure!(
            (
                geometry.height,
                geometry.width,
                geometry.frames,
                geometry.latent_frames,
                geometry.latent_height,
                geometry.latent_width,
                geometry.audio_latents
            ) == (768, 1344, 124, 37, 48, 84, 207),
            "RUNNER_FAIL published production geometry differs"
        );
        let prepared = arm.join("prep").join(case);
        let source = arm.join("a").join(case);
        let mut compare = |name: &str,
                           file: &Path,
                           dtype: Dtype,
                           shape: Vec<usize>,
                           bytes: Vec<u8>|
         -> Result<()> {
            let (wanted_dtype, wanted_shape, wanted) = load(file)?;
            ensure!(
                wanted_dtype == dtype,
                "RUNNER_FAIL reference dtype {case}/{name}"
            );
            let different = difference(&bytes, &wanted);
            let bad = different != 0 || shape != wanted_shape;
            println!(
                "HYPERFLOW_PREPARATION case={case} field={name} shape={shape:?} reference_shape={wanted_shape:?} byte_differences={different} status={}",
                if bad { "DEFECT" } else { "PASS" }
            );
            defects += usize::from(bad);
            fields += 1;
            Ok(())
        };
        let integers = |values: &[i64]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        compare(
            "token_ids",
            &source.join("input_ids.safetensors"),
            Dtype::I64,
            vec![1, request.token_ids.len()],
            integers(
                &request
                    .token_ids
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect::<Vec<_>>(),
            ),
        )?;
        compare(
            "text_tags",
            &source.join("tags.safetensors"),
            Dtype::I64,
            vec![request.text_tags.len()],
            integers(
                &request
                    .text_tags
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect::<Vec<_>>(),
            ),
        )?;
        compare(
            "modality",
            &source.join("mm_token_type_ids.safetensors"),
            Dtype::I64,
            vec![1, request.token_ids.len()],
            integers(
                &request
                    .token_ids
                    .iter()
                    .map(|&v| i64::from(v == vision.image_token))
                    .collect::<Vec<_>>(),
            ),
        )?;
        for (index, (_, bytes)) in request.keyframes.iter().enumerate() {
            compare(
                &format!("keyframe{index}"),
                &prepared.join(format!("keyframe-{index}.safetensors")),
                Dtype::U8,
                vec![3, request.height, request.width],
                bytes.clone(),
            )?;
        }
        if !request.keyframes.is_empty() {
            compare(
                "grids",
                &source.join("image_grid_thw.safetensors"),
                Dtype::I64,
                vec![request.grids.len(), 3],
                integers(
                    &request
                        .grids
                        .iter()
                        .flat_map(|g| [i64::from(g.t), i64::from(g.h), i64::from(g.w)])
                        .collect::<Vec<_>>(),
                ),
            )?;
            let rows = request
                .grids
                .iter()
                .map(|g| (g.t * g.h * g.w) as usize)
                .sum::<usize>();
            compare(
                "model_pixels_bf16",
                &source.join("pixel_values.safetensors"),
                Dtype::F32,
                vec![rows, pixel_width],
                request
                    .pixel_values
                    .iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_f32().to_le_bytes())
                    .collect(),
            )?;
        } else {
            ensure!(
                request.grids.is_empty() && request.pixel_values.is_empty(),
                "RUNNER_FAIL text-only vision rows"
            );
        }
        compare(
            "positions",
            &source.join("position_ids.safetensors"),
            Dtype::F64,
            vec![layout.rows(), 3],
            layout
                .position_ids
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        )?;
        compare(
            "token_tags",
            &source.join("token_tags.safetensors"),
            Dtype::I64,
            vec![layout.rows()],
            integers(
                &layout
                    .token_tags
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect::<Vec<_>>(),
            ),
        )?;
        for (name, indices) in [
            ("video_indices", &layout.video_indices),
            ("audio_indices", &layout.audio_indices),
            ("text_indices", &layout.text_indices),
        ] {
            compare(
                name,
                &source.join(format!("{name}.safetensors")),
                Dtype::I64,
                vec![indices.len()],
                integers(&indices.iter().map(|&v| i64::from(v)).collect::<Vec<_>>()),
            )?;
        }
        let wanted_anchors: Vec<String> =
            serde_json::from_slice(&fs::read(prepared.join("anchors.json"))?)?;
        let actual_anchors = request
            .keyframes
            .iter()
            .map(|(anchor, _)| match anchor {
                KeyframeAnchor::First => "first",
                KeyframeAnchor::Last => "last",
            })
            .collect::<Vec<_>>();
        defects += usize::from(wanted_anchors != actual_anchors);
        let (_, _, expected_audio) = load(&source.join("audio_indices.safetensors"))?;
        let mut wrong_row = expected_audio.clone();
        wrong_row.rotate_left(8);
        ensure!(
            difference(&wrong_row, &expected_audio) != 0,
            "RUNNER_FAIL audio-index control not detected"
        );
        println!("HYPERFLOW_PREPARATION_CONTROL case={case} wrong_audio_row=FAIL_AS_REQUIRED");
    }
    println!(
        "{} HYPERFLOW_PREPARATION cases=4 fields={fields} controls=4 defects={defects} GPU_calls=0",
        if defects == 0 { "PASS" } else { "FAIL" }
    );
    ensure!(
        defects == 0,
        "HyperFlow preparation has {defects} finite exact-contract defects"
    );
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "CPU; FF_H3_S0 published PIL keyframe fixtures"]
fn video_keyframe_canvas_matches_the_published_pil_bytes() -> Result<()> {
    use crate::serve::image::{ResizeRounding, RgbImage, resize_lanczos};
    use safetensors::{Dtype, SafeTensors};
    use sha2::Digest;
    let root = std::path::PathBuf::from(std::env::var_os("FF_H3_S0").context("FF_H3_S0 missing")?)
        .join("arm-a");
    let integrity: Value = serde_json::from_slice(&fs::read(root.join("fixture-integrity.json"))?)?;
    let mut first_reference = Vec::new();
    for (index, (height, width, offset)) in [(273, 481, 17), (389, 267, 83)].into_iter().enumerate()
    {
        let image = RgbImage {
            height,
            width,
            pixels: (0..height * width * 3)
                .map(|i| ((i * 73 + offset) % 251) as u8)
                .collect(),
        };
        let file = format!("prep/both/keyframe-{index}.safetensors");
        let bytes = fs::read(root.join(&file))?;
        let digest = format!("{:x}", sha2::Sha256::digest(&bytes));
        ensure!(
            integrity[&file]["fixture_sha256"].as_str() == Some(digest.as_str()),
            "RUNNER_FAIL keyframe fixture integrity"
        );
        let tensors = SafeTensors::deserialize(&bytes)?;
        let expected = tensors.tensor("value")?;
        ensure!(
            expected.dtype() == Dtype::U8 && expected.shape() == [3, 768, 1344],
            "RUNNER_FAIL keyframe fixture layout"
        );
        let canvas = video_keyframe_canvas(&image, [768, 1344], index > 0)?;
        let actual: Vec<u8> = (0..3)
            .flat_map(|c| canvas.pixels.iter().skip(c).step_by(3).copied())
            .collect();
        let different = actual
            .iter()
            .zip(expected.data())
            .filter(|(a, b)| a != b)
            .count();
        println!("KEYFRAME_PIL_EXACT case={index} shape=[3,768,1344] byte_differences={different}");
        ensure!(
            actual.as_slice() == expected.data(),
            "shared MiniMax-H3 keyframe differs from published PIL bytes"
        );
        if index == 0 {
            first_reference.extend_from_slice(expected.data());
        }
    }
    let image: Vec<u8> = (0..273 * 481 * 3)
        .map(|i| ((i * 73 + 17) % 251) as u8)
        .collect();
    let old = resize_lanczos(&image, [273, 481, 3], [768, 1344], ResizeRounding::F64)?;
    let old: Vec<u8> = (0..3)
        .flat_map(|c| old.iter().skip(c).step_by(3).copied())
        .collect();
    let different = old
        .iter()
        .zip(&first_reference)
        .filter(|(a, b)| a != b)
        .count();
    ensure!(
        different > 0,
        "RUNNER_FAIL old keyframe coefficient control not detected"
    );
    println!(
        "PASS KEYFRAME_PIL_EXACT cases=2 byte_differences=0 old_F64_control=FAIL_AS_REQUIRED control_differences={different} GPU_calls=0"
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn video_keyframes_preserve_cover_crop_and_anchor_bounds() -> Result<()> {
    use crate::serve::image::RgbImage;
    for (height, width) in [(3, 5), (5, 3)] {
        let image = RgbImage {
            width,
            height,
            pixels: (0..height * width * 3)
                .map(|i| ((i * 17 + 3) % 251) as u8)
                .collect(),
        };
        let got = video_keyframe_canvas(&image, [3, 3], true)?;
        let mut expected = Vec::new();
        for y in (height - 3) / 2..(height - 3) / 2 + 3 {
            let first = (y * width + (width - 3) / 2) * 3;
            expected.extend_from_slice(&image.pixels[first..first + 9]);
        }
        assert_eq!(got.pixels, expected);
        assert_ne!(
            got.pixels,
            video_keyframe_canvas(&image, [3, 3], false)?.pixels
        );
    }
    assert!(
        video_keyframe_canvas(
            &RgbImage {
                width: usize::MAX,
                height: 2,
                pixels: vec![],
            },
            [3, 3],
            true,
        )
        .is_err()
    );
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    {
        let spec = H3Spec::parse(&serde_json::from_str(include_str!(
            "../tests/data/minimax-h3-transformer-config.json"
        ))?)?;
        for anchors in [
            vec![],
            vec![KeyframeAnchor::First],
            vec![KeyframeAnchor::Last],
            vec![KeyframeAnchor::First, KeyframeAnchor::Last],
        ] {
            let mut request = H3Request {
                token_ids: vec![7, 11],
                text_tags: vec![TEXT_TAG; 2],
                grids: vec![crate::vision_input::ImageGrid { t: 1, h: 2, w: 4 }; anchors.len()],
                pixel_values: vec![],
                keyframes: anchors.iter().map(|&a| (a, vec![0; 3 * 32 * 64])).collect(),
                height: 32,
                width: 64,
                frames: 124,
                seed: 42,
                evaluations: 6,
                shifts: (12.0, 3.0),
            };
            let (_, layout) = request.layout(&spec)?;
            assert_eq!(layout.condition_video_rows, 2 * anchors.len());
            if let Some(anchor) = anchors.first() {
                let time = layout.position_ids[layout.video_indices[0] as usize][0];
                assert_eq!(time == 2.0, *anchor == KeyframeAnchor::First);
                request.keyframes[0].1.pop();
                assert!(request.layout(&spec).is_err());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn hyperflow_component_selection_rejects_bf16_only_on_cuda() -> Result<()> {
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let root = Path::new("hyperflow-root");
    let bf16 = (root.join("fl2va_bf16"), spec.clone());
    let int8 = (root.join("fl2va_int8_convrot"), spec);
    let err = select_hyperflow_component(root, Some(&bf16), None, true, |_, _| {
        bail!("cuda must not probe fl2va_bf16")
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("fl2va_int8_convrot"), "{err}");
    assert_eq!(
        select_hyperflow_component(root, Some(&bf16), None, false, |_, _| Ok(false))?,
        bf16.0.as_path()
    );
    assert_eq!(
        select_hyperflow_component(root, Some(&bf16), Some(&int8), true, |_, _| {
            bail!("cuda must not probe fl2va_bf16")
        })?,
        int8.0.as_path()
    );
    assert_eq!(
        select_hyperflow_component(root, Some(&bf16), Some(&int8), false, |_, _| Ok(true))?,
        bf16.0.as_path()
    );
    assert_eq!(
        select_hyperflow_component(root, Some(&bf16), Some(&int8), false, |_, _| Ok(false))?,
        int8.0.as_path()
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn convrot_scratch_bytes_matches_i8_at_tensor_core_rows_and_f32_below() -> Result<()> {
    let k = 14_336usize;
    assert_eq!(convrot_scratch_bytes(37_717, 0)?, 0);
    // Below TENSOR_CORE_ROWS (17), upcast f32 buffer is rows * k * 4.
    assert_eq!(convrot_scratch_bytes(7, k)?, (7 * k * 4) as u64);
    assert_eq!(convrot_scratch_bytes(16, k)?, (16 * k * 4) as u64);
    // At 17 rows, still covers any sub-17 f32 tail (16 * k * 4 = 917_504 B > 17 * k).
    assert_eq!(convrot_scratch_bytes(17, k)?, (16 * k * 4) as u64);
    // At production 37_717 rows, i8 codes dominate: 540_710_912 B (reclaiming 1_622_132_736 B vs f32).
    assert_eq!(convrot_scratch_bytes(37_717, k)?, 540_710_912);
    assert_eq!(
        (37_717 * k * 4) as u64 - convrot_scratch_bytes(37_717, k)?,
        1_622_132_736
    );
    // Odd byte count rounds up to 4-byte f32 alignment.
    assert_eq!(convrot_scratch_bytes(65, 1)?, 68);
    Ok(())
}

#[cfg(test)]
#[test]
fn consolidated_image_host_helpers_match_geometry_and_adaln_compaction() -> Result<()> {
    let spec = ImageSpec {
        heads: 56,
        head_dim: 128,
        hidden: 5376,
        layers: 50,
        refiner_layers: 2,
        ffn: 14336,
        in_channels: 24,
        patch: [1, 2, 2],
        text_dim: 5120,
        freq_dim: 256,
        time_hidden: 5376,
        time_dim: 2688,
        rope_freq_dim: 16,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
        final_norm_eps: 1e-5,
        pdd_heads: 6,
    };
    let h3 = spec.to_h3_spec();
    assert_eq!(h3.hidden, spec.hidden);
    assert_eq!(h3.layers, spec.layers);
    assert_eq!(h3.audio_in_channels, 0);
    assert!(h3.hyperflow_gate.is_none());
    assert!(h3.int8_convrot.is_none());

    let tags = adaln_tags(&[(1, TEXT_TAG), (0, VIDEO_TAG), (0, TEXT_TAG)]);
    assert_eq!(tags, vec![VIDEO_TAG, TEXT_TAG]);
    assert_eq!(adaln_block(&tags, VIDEO_TAG)?, 0);
    assert_eq!(adaln_block(&tags, TEXT_TAG)?, 1);
    assert!(adaln_block(&tags, AUDIO_TAG).is_err());
    assert_eq!(adaln_pair_offset(&tags, 32256, 1, TEXT_TAG)?, 3 * 32256);

    let img = crate::serve::image::RgbImage {
        width: 64,
        height: 48,
        pixels: vec![127u8; 64 * 48 * 3],
    };
    let same = fitted_rgb(&img, 64, 48)?;
    assert_eq!(same.pixels, img.pixels);
    let prepared = image_reference_vae_input(&spec, &img)?;
    assert_eq!(prepared.extent[0] % VAE_SPATIAL_RATIO, 0);
    assert_eq!(prepared.extent[1] % VAE_SPATIAL_RATIO, 0);
    assert_eq!(
        prepared.rgb_f32.len(),
        prepared.extent[0] * prepared.extent[1] * 3
    );
    assert_eq!(
        prepared.posterior,
        (prepared.extent[0] / VAE_SPATIAL_RATIO)
            * (prepared.extent[1] / VAE_SPATIAL_RATIO)
            * spec.in_channels
    );
    assert_eq!(
        prepared.cropped,
        spec.in_channels * prepared.latent_extent[0] * prepared.latent_extent[1]
    );

    let [lat_h, lat_w] = [2usize, 4usize];
    let total = spec.in_channels * lat_h * lat_w;
    let latent: Vec<f32> = (0..total)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.25)
        .collect();
    let mix_noise: Vec<f32> = (0..total)
        .map(|i| (((i * 23 + 7) % 31) as f32 - 15.0) * 0.5)
        .collect();
    let rows = mix_and_patchify_reference_latent(&spec, &latent, &mix_noise, [lat_h, lat_w])?;
    let t = KEYFRAME_NOISE_AUG as f32;
    let expected_mixed: Vec<f32> = latent
        .iter()
        .zip(&mix_noise)
        .map(|(&v, &n)| t * v + (1.0 - t) * n)
        .collect();
    assert_eq!(
        rows,
        patchify_latents(
            &expected_mixed,
            (spec.in_channels, 1, lat_h, lat_w),
            spec.patch
        )
    );
    assert!(
        mix_and_patchify_reference_latent(&spec, &latent[..total - 1], &mix_noise, [lat_h, lat_w])
            .is_err()
    );
    let mut bad_latent = latent.clone();
    bad_latent[5] = f32::NAN;
    assert!(
        mix_and_patchify_reference_latent(&spec, &bad_latent, &mix_noise, [lat_h, lat_w]).is_err()
    );
    let mut bad_noise = mix_noise.clone();
    bad_noise[7] = f32::INFINITY;
    assert!(mix_and_patchify_reference_latent(&spec, &latent, &bad_noise, [lat_h, lat_w]).is_err());
    Ok(())
}
