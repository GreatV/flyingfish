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
        let cap = text_encoder_capacity(capacity);
        let visits = prompts
            .iter()
            .map(|(_, ids, _)| 2 * ids.len().div_ceil(cap.min(1024)))
            .sum::<usize>()
            .max(1);
        let mut model = crate::generate::model::Model::load_layer_exit(
            &encoder,
            0,
            cap,
            (last + 1, visits),
            text_encoder_settings(runtime.clone()),
            None,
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

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TEXT_ENCODER, FF_MAGI2_TEXT_REF_BITS"]
fn magi2_text_one_shot_matches_frozen_bits_and_budget_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let encoder = env("FF_MAGI2_TEXT_ENCODER")?;
    let ref_path = env("FF_MAGI2_TEXT_REF_BITS")?;
    let prompt = std::env::var("FF_MAGI2_TEXT_PROMPT").unwrap_or_else(|_| {
        "固定镜头，白桌上一颗红色木球从左向右滚动，撞上蓝色木块，木块倒下，听到一次清脆的碰撞声。背景安静。"
            .to_string()
    });
    let last = conditioning_layer(&encoder)?;
    let (ids, start) = text_tokens(&encoder, &prompt)?;

    // Cold one-shot encode (fresh runtime_dir includes disk-rate calibration) + warm cached run.
    let runtime = crate::test_support::TempDir::new("magi2-text-oneshot")?;
    let t0 = std::time::Instant::now();
    let (ids1, start1, suffix_cold) = encode_text_with_refs(
        &encoder,
        &prompt,
        &[],
        crate::RunOptions {
            device: 0,
            runtime_dir: runtime.path().to_path_buf(),
            verbose: true,
        },
    )?;
    let cold_s = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let (_, _, suffix_warm) = encode_text_with_refs(
        &encoder,
        &prompt,
        &[],
        crate::RunOptions {
            device: 0,
            runtime_dir: runtime.path().to_path_buf(),
            verbose: false,
        },
    )?;
    let warm_s = t1.elapsed().as_secs_f64();
    ensure!(ids1 == ids && start1 == start, "token ids mismatch");
    ensure!(
        suffix_cold.len() == suffix_warm.len()
            && suffix_cold
                .iter()
                .zip(&suffix_warm)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "cold and warm one-shot features differ"
    );
    let raw_bytes: Vec<u8> = suffix_cold
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let expected = std::fs::read(&ref_path)?;
    ensure!(
        expected.len() == raw_bytes.len(),
        "ref length {} != candidate {}",
        expected.len(),
        raw_bytes.len()
    );
    let mut bit_diffs = 0usize;
    let mut sum_sq_err = 0f64;
    let mut sum_sq_ref = 0f64;
    let mut max_abs = 0f64;
    for (e, c) in expected
        .as_chunks::<2>()
        .0
        .iter()
        .zip(raw_bytes.as_chunks::<2>().0.iter())
    {
        if e != c {
            bit_diffs += 1;
        }
        let ev = f64::from(half::bf16::from_bits(u16::from_le_bytes(*e)).to_f32());
        let cv = f64::from(half::bf16::from_bits(u16::from_le_bytes(*c)).to_f32());
        let d = (cv - ev).abs();
        max_abs = max_abs.max(d);
        sum_sq_err += d * d;
        sum_sq_ref += ev * ev;
    }
    let rel_l2 = if sum_sq_ref > 0.0 {
        (sum_sq_err / sum_sq_ref).sqrt()
    } else {
        sum_sq_err.sqrt()
    };
    println!(
        "MAGI2_TEXT_ONESHOT rows={} cold_s={cold_s:.3} warm_s={warm_s:.3} bit_diffs={bit_diffs} rel_l2={rel_l2:.6e} max_abs={max_abs:.6e}",
        ids.len() - start
    );
    ensure!(
        bit_diffs == 0,
        "one-shot features have {bit_diffs} BF16 diffs"
    );
    ensure!(cold_s <= 15.0, "cold one-shot encode {cold_s:.3}s > 15.0s");

    // Negative control & guards: layer-60 diverges, >last / prefill / decode / capture error.
    let cap = text_encoder_capacity(ids.len());
    let mut guarded = crate::generate::model::Model::load_layer_exit(
        &encoder,
        0,
        cap,
        (last, 1),
        text_encoder_settings(runtime.path().to_path_buf()),
        None,
    )?;
    let ctrl = guarded.hidden_after_layer(&ids, last - 1)?;
    let cols = ctrl.len() / ids.len();
    let ctrl_diffs = ctrl[start * cols..]
        .iter()
        .zip(&suffix_cold)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "MAGI2_TEXT_ONESHOT_CTRL layer={} diffs={ctrl_diffs}",
        last - 1
    );
    ensure!(ctrl_diffs > 0, "layer-60 negative control matched layer-61");
    ensure!(
        guarded.hidden_after_layer(&ids, last + 1).is_err(),
        "expected >last error"
    );
    ensure!(
        guarded.prefill(&ids, None).is_err(),
        "expected prefill error"
    );
    ensure!(
        guarded.decode(false, None).is_err(),
        "expected decode error"
    );
    ensure!(guarded.capture().is_err(), "expected capture error");

    // Shifted-row negative control: reading embed_tokens shifted by one row must fail feature match.
    let spec = crate::model_spec::ModelSpec::read(&encoder)?;
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(&encoder)?;
    let manifest = mapped.manifest(&spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
    let (name, entry) = manifest
        .entries
        .iter()
        .find(|(n, e)| e.layer.is_none() && n.ends_with("embed_tokens.weight"))
        .context("embed_tokens missing")?;
    let base = entry.data_start + entry.data_offsets[0];
    let src = (
        encoder.join(&entry.shard),
        name.clone(),
        base,
        [entry.shape[0], entry.shape[1]],
    );
    let ok_rows =
        crate::backend::gpu::weights::WeightCatalog::gather_embed_rows(&src, &ids, false)?;
    let bad_src = (
        src.0.clone(),
        src.1.clone(),
        base + (cols * 2) as u64,
        src.3,
    );
    let bad_rows =
        crate::backend::gpu::weights::WeightCatalog::gather_embed_rows(&bad_src, &ids, false)?;
    let shift_diffs = ok_rows
        .iter()
        .zip(&bad_rows)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!("MAGI2_TEXT_EMBED_SHIFT_CTRL diffs={shift_diffs}");
    ensure!(shift_diffs > 0, "shifted embed row matched reference");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn gather_embed_rows_dedups_converts_fp16_and_rejects_nan_and_shift() -> Result<()> {
    let dir = crate::test_support::TempDir::new("magi2-embed-gather")?;
    let path = dir.path().join("embed.bin");
    let (vocab, hidden) = (8usize, 64usize);
    let mut table = Vec::with_capacity(vocab * hidden * 2);
    for r in 0..vocab {
        for c in 0..hidden {
            let bits = if r == 7 && c == 3 {
                0x7fc0u16
            } else {
                half::bf16::from_f32((r * 100 + c) as f32 * 0.01).to_bits()
            };
            table.extend_from_slice(&bits.to_le_bytes());
        }
    }
    std::fs::write(&path, &table)?;
    let src = (
        path,
        "embed_tokens.weight".to_string(),
        0u64,
        [vocab, hidden],
    );
    let ids = [3u32, 1, 3, 5, 1];
    let got = crate::backend::gpu::weights::WeightCatalog::gather_embed_rows(&src, &ids, false)?;
    for (pos, &id) in ids.iter().enumerate() {
        let base = id as usize * hidden * 2;
        for c in 0..hidden {
            let exp = u16::from_le_bytes([table[base + 2 * c], table[base + 2 * c + 1]]);
            assert_eq!(got[pos * hidden + c].to_bits(), exp);
        }
    }
    let fp16_rows =
        crate::backend::gpu::weights::WeightCatalog::gather_embed_rows(&src, &ids, true)?;
    assert_eq!(fp16_rows.len(), ids.len() * hidden);
    let shifted = (src.0.clone(), src.1.clone(), (hidden * 2) as u64, src.3);
    assert_ne!(
        crate::backend::gpu::weights::WeightCatalog::gather_embed_rows(&shifted, &ids, false)?,
        got
    );
    let nan_err = crate::backend::gpu::weights::WeightCatalog::gather_embed_rows(&src, &[7], false)
        .expect_err("expected NaN row rejection");
    assert!(format!("{nan_err:#}").contains("embed_tokens.weight"));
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
    let cap = text_encoder_capacity(cap);
    let visits = 2 * encoded.input_ids.len().div_ceil(cap.min(1024))
        + ctrl_encoded.input_ids.len().div_ceil(cap.min(1024));
    let mut model = crate::generate::model::Model::load_layer_exit(
        &encoder,
        0,
        cap,
        (last + 1, visits),
        text_encoder_settings(runtime.path().to_path_buf()),
        Some(&mm),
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
    let cap = text_encoder_capacity(cap);
    let visits = 2 * enc_main.input_ids.len().div_ceil(cap.min(1024))
        + enc_swap.input_ids.len().div_ceil(cap.min(1024));
    let mut model = crate::generate::model::Model::load_layer_exit(
        &encoder,
        0,
        cap,
        (last + 1, visits),
        text_encoder_settings(runtime.path().to_path_buf()),
        Some(&mm_main),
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
