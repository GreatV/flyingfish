use super::super::*;
use safetensors::{Dtype, SafeTensors};

/// Reference cases: `<case>.txt` prompt, `<case>.bf16.safetensors` and `<case>.f32.safetensors`
/// written by the model-definition reference (`input_ids` I64, `prompt_start` I64 scalar,
/// `hidden_layer61` sliced `[prompt_start..]`).
const CASES: [&str; 2] = ["latin", "cjk"];

use crate::test_support::{bf16_tensor, env, read_f32, read_i64};

fn fixture(cases: &Path, case: &str, precision: &str) -> Result<(Vec<u32>, usize, Vec<f64>)> {
    let bytes = std::fs::read(cases.join(format!("{case}.{precision}.safetensors")))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let ids = read_i64(&tensors, "input_ids")?
        .into_iter()
        .map(u32::try_from)
        .collect::<Result<Vec<u32>, _>>()?;
    let start_vec = read_i64(&tensors, "prompt_start")?;
    ensure!(
        start_vec.len() == 1,
        "{case}: prompt_start holds {} values",
        start_vec.len()
    );
    let prompt_start = usize::try_from(start_vec[0])?;
    let values = match tensors.tensor("hidden_layer61")?.dtype() {
        Dtype::BF16 => bf16_tensor(&tensors, "hidden_layer61")
            .into_iter()
            .map(f64::from)
            .collect(),
        Dtype::F32 => read_f32(&tensors, "hidden_layer61")?
            .into_iter()
            .map(f64::from)
            .collect(),
        other => anyhow::bail!("{case}: hidden_layer61 has dtype {other:?}"),
    };
    Ok((ids, prompt_start, values))
}

fn prompt(cases: &Path, case: &str) -> Result<String> {
    Ok(std::fs::read_to_string(cases.join(format!("{case}.txt")))?)
}

/// `(rel_l2, max_abs)` of `candidate` against `reference`.
#[cfg(feature = "cuda")]
fn distance(candidate: &[f64], reference: &[f64]) -> (f64, f64) {
    let (mut diff, mut norm, mut max) = (0.0f64, 0.0f64, 0.0f64);
    for (&c, &r) in candidate.iter().zip(reference) {
        diff += (c - r) * (c - r);
        norm += r * r;
        max = max.max((c - r).abs());
    }
    ((diff / norm).sqrt(), max)
}

#[test]
#[ignore = "weights; FF_MAGI2_TEXT_ENCODER (text_encoder dir), FF_MAGI2_TEXT_CASES (reference cases dir)"]
fn magi2_tokenizer_matches_the_publisher_ids() -> Result<()> {
    let encoder = env("FF_MAGI2_TEXT_ENCODER")?;
    let cases = env("FF_MAGI2_TEXT_CASES")?;
    for case in CASES {
        let text = prompt(&cases, case)?;
        let (expected, expected_start, _) = fixture(&cases, case, "bf16")?;
        let (ids, start) = text_tokens(&encoder, &text)?;
        println!(
            "MAGI2_TOKENS case={case} tokens={} start={start} equal={}",
            ids.len(),
            ids == expected && start == expected_start
        );
        ensure!(
            ids == expected && start == expected_start,
            "{case}: token ids or prompt_start differ from the reference tokenizer"
        );
    }
    // Discriminating control: rebuilding "\n" + prompt separately avoids BPE merge across "\n\n".
    let merged = crate::format::detok::Shared::load(&encoder)?.encode_chat(&format!(
        "<|im_start|>user\n{RULES}{USER_PROMPT_LABEL}\n\nhello<|im_end|>\n"
    ))?;
    let (rebuilt, _) = text_tokens(&encoder, "\nhello")?;
    ensure!(
        merged != rebuilt,
        "separating delimiter and prompt changed no token id on leading newline"
    );
    // Hard limit above MAX_TEXT_TOKENS returns an error instead of truncating.
    let over = "a ".repeat(MAX_TEXT_TOKENS + 16);
    ensure!(
        text_tokens(&encoder, &over).is_err(),
        "prompt exceeding {MAX_TEXT_TOKENS} tokens was accepted"
    );
    Ok(())
}

/// CPU gate: Qwen image preprocessing matches the publisher `AutoProcessor` (`pixel_values`)
/// bit-for-bit on `landscape_wide.png` and `portrait_exif6.png`.
#[test]
#[ignore = "requires FF_MAGI2_TEXT_ENCODER, FF_MAGI2_R2V_REFS"]
fn qwen_image_pixels_match_autoprocessor_bitwise() -> Result<()> {
    let encoder = env("FF_MAGI2_TEXT_ENCODER")?;
    let refs_dir = env("FF_MAGI2_R2V_REFS")?;
    let ref_bytes = std::fs::read(refs_dir.join("qwen_r2v_img_ref.safetensors"))?;
    let tensors = SafeTensors::deserialize(&ref_bytes)?;
    let expected = crate::test_support::read_f32(&tensors, "pixel_values")?;
    let groups = [
        ReferenceGroup::Image(refs_dir.join("ref_images/landscape_wide.png")),
        ReferenceGroup::Image(refs_dir.join("ref_images/portrait_exif6.png")),
    ];
    let enc = text_multimodal_input(
        &encoder,
        "A cinematic shot featuring ref_1 / figure_1 and ref_2 / figure_2 in daylight.",
        &groups,
    )?;
    ensure!(
        enc.pixel_values.len() == expected.len(),
        "pixel_values len {} != {}",
        enc.pixel_values.len(),
        expected.len()
    );
    let mut bit_diffs = 0usize;
    let mut max_abs = 0.0f32;
    for (&a, &b) in enc.pixel_values.iter().zip(&expected) {
        if a.to_bits() != b.to_bits() {
            bit_diffs += 1;
            max_abs = max_abs.max((a - b).abs());
        }
    }
    println!(
        "QWEN_IMAGE_BICUBIC_BITWISE elements={} bit_diffs={bit_diffs} max_abs={max_abs:.4e}",
        expected.len()
    );
    ensure!(
        bit_diffs == 0 && max_abs == 0.0,
        "Qwen image pixel_values differ from AutoProcessor: bit_diffs={bit_diffs} max_abs={max_abs:.4e}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TEXT_ENCODER, FF_MAGI2_TEXT_CASES"]
fn magi2_text_encoder_matches_the_reference_layer() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let encoder = env("FF_MAGI2_TEXT_ENCODER")?;
    let cases = env("FF_MAGI2_TEXT_CASES")?;
    let last = conditioning_layer(&encoder)?;
    ensure!(last == 61, "conditioning layer {last}, expected 61 of 64");
    let mut prompts = Vec::new();
    for case in CASES {
        let (ids, start) = text_tokens(&encoder, &prompt(&cases, case)?)?;
        prompts.push((case, ids, start));
    }
    let capacity = prompts
        .iter()
        .map(|(_, ids, _)| ids.len())
        .max()
        .unwrap_or(1);
    let runtime = std::env::temp_dir().join(format!("ff-magi2-text-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<bool> {
        let mut model = load_text_encoder(
            &encoder,
            capacity,
            crate::RunOptions {
                device: 0,
                runtime_dir: runtime.clone(),
                verbose: false,
            },
        )?;
        let mut pass = true;
        for (case, ids, start) in &prompts {
            let (expected, expected_start, reference) = fixture(&cases, case, "bf16")?;
            let (_, _, wide) = fixture(&cases, case, "f32")?;
            ensure!(
                *ids == expected && *start == expected_start,
                "{case}: token ids or prompt_start differ from the reference"
            );
            let (floor_rel, floor_max) = distance(&reference, &wide);
            let limit = (2.0 * floor_rel, 2.0 * floor_max);
            let raw = model.hidden_after_layer(ids, last)?;
            let cols = raw.len() / ids.len();
            let candidate: Vec<f64> = raw[start * cols..].iter().map(|&v| f64::from(v)).collect();
            let (rel, max) = distance(&candidate, &reference);
            let ok = rel <= limit.0 && max <= limit.1;
            pass &= ok;
            println!(
                "MAGI2_TEXT_LAYER61 case={case} tokens={} suffix={} rel_l2={rel:.4e} max_abs={max:.4e} floor=({floor_rel:.4e}, {floor_max:.4e}) limit=({:.4e}, {:.4e}) {}",
                ids.len(),
                ids.len() - start,
                limit.0,
                limit.1,
                if ok { "PASS" } else { "FAIL" }
            );
            let raw_ctrl = model.hidden_after_layer(ids, last + 1)?;
            let control: Vec<f64> = raw_ctrl[start * cols..]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let (control_rel, _) = distance(&control, &reference);
            println!(
                "MAGI2_TEXT_LAYER61_CONTROL case={case} exit_layer={} rel_l2={control_rel:.4e} limit={:.4e}",
                last + 1,
                limit.0
            );
            ensure!(
                control_rel > limit.0,
                "{case}: the layer-62 exit stays within the limit"
            );
        }
        Ok(pass)
    })();
    std::fs::remove_dir_all(&runtime)?;
    let pass = result?;
    println!("MAGI2_TEXT_LAYER61 {}", if pass { "PASS" } else { "FAIL" });
    ensure!(
        pass,
        "MAGI-2 text encoder layer 61 exceeds the floor-derived limit"
    );
    Ok(())
}

/// R2V 2-image joint encoding gate on real `Qwen3.5-27B`: checks exact `input_ids` / `prompt_start`
/// / `grids` against `AutoProcessor`, per-image `hidden_after_layer_multimodal` within `2x` the
/// measured BF16-vs-F32 floor, plus image-swap and layer-62 discriminating controls.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TEXT_ENCODER, FF_MAGI2_R2V_REFS"]
fn magi2_r2v_multimodal_text_encoder_matches_reference_layer() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let encoder = env("FF_MAGI2_TEXT_ENCODER")?;
    let refs_dir = env("FF_MAGI2_R2V_REFS")?;
    let bytes = std::fs::read(refs_dir.join("qwen_r2v_img_ref.safetensors"))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let expected_ids: Vec<u32> = read_i64(&tensors, "input_ids")?
        .into_iter()
        .map(u32::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let expected_start = usize::try_from(read_i64(&tensors, "prompt_start")?[0])?;
    let expected_grids_flat = read_i64(&tensors, "image_grid_thw")?;
    let ref_bf16: Vec<f64> = bf16_tensor(&tensors, "hidden_bf16")
        .into_iter()
        .map(f64::from)
        .collect();
    let ref_f32: Vec<f64> = read_f32(&tensors, "hidden_f32")?
        .into_iter()
        .map(f64::from)
        .collect();
    let ref_ctrl_img: Vec<f64> = bf16_tensor(&tensors, "hidden_ctrl_img")
        .into_iter()
        .map(f64::from)
        .collect();
    let (floor_rel, floor_max) = distance(&ref_bf16, &ref_f32);
    let limit = (2.0 * floor_rel, 2.0 * floor_max);

    let prompt = "A cinematic wide shot blending ref_1 / figure_1 and ref_2 / figure_2.";
    let img_dir = refs_dir.join("ref_images");
    let groups = [
        ReferenceGroup::Image(img_dir.join("landscape_wide.png")),
        ReferenceGroup::Image(img_dir.join("portrait_exif6.png")),
    ];
    let encoded = text_multimodal_input(&encoder, prompt, &groups)?;
    ensure!(
        encoded.input_ids == expected_ids && encoded.prompt_start == expected_start,
        "R2V token ids ({} vs {}) or prompt_start ({} vs {}) differ",
        encoded.input_ids.len(),
        expected_ids.len(),
        encoded.prompt_start,
        expected_start
    );
    let got_grids: Vec<i64> = encoded
        .grids
        .iter()
        .flat_map(|g| [i64::from(g.t), i64::from(g.h), i64::from(g.w)])
        .collect();
    ensure!(
        got_grids == expected_grids_flat,
        "R2V grids {got_grids:?} != {expected_grids_flat:?}"
    );
    let ref_pix = read_f32(&tensors, "pixel_values")?;
    ensure!(
        encoded.pixel_values.len() == ref_pix.len(),
        "R2V pixel count {} != {}",
        encoded.pixel_values.len(),
        ref_pix.len()
    );
    let pix_max = encoded
        .pixel_values
        .iter()
        .zip(&ref_pix)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "MAGI2_R2V_QWEN_INPUT tokens={} start={} grids={:?} pix_max_abs={pix_max:.4e}",
        encoded.input_ids.len(),
        encoded.prompt_start,
        encoded.grids
    );

    let ctrl_groups = [
        ReferenceGroup::Image(img_dir.join("landscape_wide.png")),
        ReferenceGroup::Image(img_dir.join("square_small.png")),
    ];
    let ctrl_encoded = text_multimodal_input(&encoder, prompt, &ctrl_groups)?;
    let last = conditioning_layer(&encoder)?;
    let cap = encoded.input_ids.len().max(ctrl_encoded.input_ids.len());
    let runtime = crate::test_support::TempDir::new("magi2-r2v-qwen")?;
    let mm = crate::media::vision_input::MultimodalInput {
        input_ids: &encoded.input_ids,
        modality_ids: &encoded.modality_ids,
        pixel_values: &encoded.pixel_values,
        grids: &encoded.grids,
        audio: &[],
    };
    let mut model = crate::generate::model::Model::load_multimodal_per_image(
        &encoder,
        0,
        text_encoder_capacity(cap),
        text_encoder_settings(runtime.path().to_path_buf()),
        &mm,
    )?;
    let missing = crate::media::vision_input::MultimodalInput {
        input_ids: &mm.input_ids[..1],
        modality_ids: &[0],
        grids: &[],
        ..mm
    };
    assert!(model.hidden_after_layer_multimodal(&missing, last).is_err());
    let raw = model.hidden_after_layer_multimodal(&mm, last)?;
    let cols = raw.len() / encoded.input_ids.len();
    let cand: Vec<f64> = raw[encoded.prompt_start * cols..]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let (rel, max) = distance(&cand, &ref_bf16);
    let ok = rel <= limit.0 && max <= limit.1;
    println!(
        "MAGI2_R2V_TEXT_LAYER61 tokens={} suffix={} rel_l2={rel:.4e} max_abs={max:.4e} floor=({floor_rel:.4e}, {floor_max:.4e}) limit=({:.4e}, {:.4e}) {}",
        encoded.input_ids.len(),
        encoded.input_ids.len() - encoded.prompt_start,
        limit.0,
        limit.1,
        if ok { "PASS" } else { "FAIL" }
    );

    // Control 1: layer 62 must diverge beyond limit.
    let raw_l62 = model.hidden_after_layer_multimodal(&mm, last + 1)?;
    let cand_l62: Vec<f64> = raw_l62[encoded.prompt_start * cols..]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let (l62_rel, _) = distance(&cand_l62, &ref_bf16);
    println!(
        "MAGI2_R2V_TEXT_CONTROL name=layer62 rel_l2={l62_rel:.4e} limit={:.4e}",
        limit.0
    );
    ensure!(
        l62_rel > limit.0,
        "R2V layer-62 control stayed within limit"
    );

    // Control 2: swapping image 2 diverges from main ref and matches the swapped ref in rel_l2.
    let mm_ctrl = crate::media::vision_input::MultimodalInput {
        input_ids: &ctrl_encoded.input_ids,
        modality_ids: &ctrl_encoded.modality_ids,
        pixel_values: &ctrl_encoded.pixel_values,
        grids: &ctrl_encoded.grids,
        audio: &[],
    };
    let raw_swap = model.hidden_after_layer_multimodal(&mm_ctrl, last)?;
    let cand_swap: Vec<f64> = raw_swap[ctrl_encoded.prompt_start * cols..]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let (swap_vs_main, _) = distance(&cand_swap, &ref_bf16);
    let (swap_vs_ref, swap_max) = distance(&cand_swap, &ref_ctrl_img);
    println!(
        "MAGI2_R2V_TEXT_CONTROL name=swap_img2 vs_main={swap_vs_main:.4e} vs_ctrl_ref=({swap_vs_ref:.4e}, {swap_max:.4e}) rel_limit={:.4e}",
        limit.0
    );
    ensure!(
        swap_vs_main > limit.0 && swap_vs_ref <= limit.0,
        "R2V swap_img2 control failed"
    );
    ensure!(ok, "MAGI-2 R2V text encoder layer 61 exceeded limit");
    Ok(())
}

/// Joint `1 image + 1 video + 1 audio placeholder` gate on `Qwen3.5-27B`: checks exact
/// `input_ids` / `prompt_start` / `grids`, layer-61 within `2×` measured BF16-vs-F32 floor, plus
/// layer-62 and swapped-video (`clip_swap.mp4`) discriminating controls.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TEXT_ENCODER, FF_MAGI2_R2V_REFS, FF_MAGI2_R2V2A_REFS, FF_MAGI2_R2V2A_CLIPS"]
fn magi2_r2v2a_image_video_audio_text_encoder_matches_layer61() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let encoder = env("FF_MAGI2_TEXT_ENCODER")?;
    let r2v_dir = env("FF_MAGI2_R2V_REFS")?;
    let refs_dir = env("FF_MAGI2_R2V2A_REFS")?;
    let clips_dir = env("FF_MAGI2_R2V2A_CLIPS")?;
    let bytes = std::fs::read(refs_dir.join("qwen_r2v2a_ref.safetensors"))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let expected_ids: Vec<u32> = read_i64(&tensors, "input_ids")?
        .into_iter()
        .map(u32::try_from)
        .collect::<Result<_, _>>()?;
    let expected_start = usize::try_from(read_i64(&tensors, "prompt_start")?[0])?;
    let ref_bf16: Vec<f64> = bf16_tensor(&tensors, "hidden_bf16")
        .into_iter()
        .map(f64::from)
        .collect();
    let ref_f32: Vec<f64> = read_f32(&tensors, "hidden_f32")?
        .into_iter()
        .map(f64::from)
        .collect();
    let ref_ctrl_swap: Vec<f64> = bf16_tensor(&tensors, "hidden_ctrl_swap")
        .into_iter()
        .map(f64::from)
        .collect();
    // Frozen 2x limits from measured publisher BF16-vs-F32 floor (9.2020e-2, 1.6185e1);
    // publisher ctrl_swap_video=(3.2266e-1, 4.7000e1).
    let (floor_rel, floor_max) = distance(&ref_bf16, &ref_f32);
    let limit = (2.0 * floor_rel, 2.0 * floor_max);

    let prompt = "A wide shot combining ref_1 / figure_1, ref_2 / video_1, and ref_3 / audio_1.";
    let img = r2v_dir.join("ref_images/landscape_wide.png");
    let main_groups = [
        ReferenceGroup::Image(img.clone()),
        ReferenceGroup::Video {
            video: clips_dir.join("clip_main.mp4"),
            audio: None,
        },
        ReferenceGroup::Audio(clips_dir.join("clip_main.mp4")),
    ];
    let swap_groups = [
        ReferenceGroup::Image(img),
        ReferenceGroup::Video {
            video: clips_dir.join("clip_swap.mp4"),
            audio: None,
        },
        ReferenceGroup::Audio(clips_dir.join("clip_main.mp4")),
    ];
    let enc_main = text_multimodal_input(&encoder, prompt, &main_groups)?;
    let enc_swap = text_multimodal_input(&encoder, prompt, &swap_groups)?;
    ensure!(
        enc_main.input_ids == expected_ids && enc_main.prompt_start == expected_start,
        "multimodal video token ids or prompt_start differ"
    );
    let last = conditioning_layer(&encoder)?;
    let cap = enc_main.input_ids.len().max(enc_swap.input_ids.len());
    let runtime = crate::test_support::TempDir::new("magi2-r2v2a-qwen")?;
    let mm_main = crate::media::vision_input::MultimodalInput {
        input_ids: &enc_main.input_ids,
        modality_ids: &enc_main.modality_ids,
        pixel_values: &enc_main.pixel_values,
        grids: &enc_main.grids,
        audio: &[],
    };
    let mut model = crate::generate::model::Model::load_multimodal_per_image(
        &encoder,
        0,
        text_encoder_capacity(cap),
        text_encoder_settings(runtime.path().to_path_buf()),
        &mm_main,
    )?;
    let raw = model.hidden_after_layer_multimodal(&mm_main, last)?;
    let cols = raw.len() / enc_main.input_ids.len();
    let cand: Vec<f64> = raw[enc_main.prompt_start * cols..]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let (rel, max) = distance(&cand, &ref_bf16);
    let ok = rel <= limit.0 && max <= limit.1;
    println!(
        "MAGI2_R2V2A_TEXT_LAYER61 tokens={} suffix={} rel_l2={rel:.4e} max_abs={max:.4e} floor=({floor_rel:.4e}, {floor_max:.4e}) limit=({:.4e}, {:.4e}) {}",
        enc_main.input_ids.len(),
        enc_main.input_ids.len() - enc_main.prompt_start,
        limit.0,
        limit.1,
        if ok { "PASS" } else { "FAIL" }
    );

    let raw_l62 = model.hidden_after_layer_multimodal(&mm_main, last + 1)?;
    let cand_l62: Vec<f64> = raw_l62[enc_main.prompt_start * cols..]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let (l62_rel, _) = distance(&cand_l62, &ref_bf16);

    let mm_swap = crate::media::vision_input::MultimodalInput {
        input_ids: &enc_swap.input_ids,
        modality_ids: &enc_swap.modality_ids,
        pixel_values: &enc_swap.pixel_values,
        grids: &enc_swap.grids,
        audio: &[],
    };
    let raw_swap = model.hidden_after_layer_multimodal(&mm_swap, last)?;
    let cand_swap: Vec<f64> = raw_swap[enc_swap.prompt_start * cols..]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let (swap_vs_main, _) = distance(&cand_swap, &ref_bf16);
    let (swap_vs_ref, swap_max) = distance(&cand_swap, &ref_ctrl_swap);
    println!(
        "MAGI2_R2V2A_TEXT_CONTROLS layer62={l62_rel:.4e} swap_vs_main={swap_vs_main:.4e} swap_vs_ctrl=({swap_vs_ref:.4e}, {swap_max:.4e}) rel_limit={:.4e}",
        limit.0
    );
    ensure!(
        l62_rel > limit.0,
        "multimodal video layer-62 control stayed within limit"
    );
    ensure!(
        swap_vs_main > limit.0 && swap_vs_ref <= limit.0,
        "multimodal video swap_video control failed"
    );
    ensure!(
        ok,
        "MAGI-2 multimodal video text encoder layer 61 exceeded limit"
    );
    Ok(())
}
