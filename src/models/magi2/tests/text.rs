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
