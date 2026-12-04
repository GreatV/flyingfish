use super::*;
use anyhow::Context;
use safetensors::{Dtype, SafeTensors};

/// Final latent `rel_l2` limit: 2 × the publisher refiner's BF16-vs-F32 floor (1.7429e-2),
/// 2 steps on a 3x16x16 latent with 7 text and 5 negative rows.
const REFINE_LIMIT: f64 = 3.48e-2;

fn floats(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let t = tensors.tensor(name)?;
    ensure!(t.dtype() == Dtype::F32, "{name} is {:?}", t.dtype());
    Ok(t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn rel_l2(candidate: &[f32], reference: &[f32]) -> f64 {
    let (diff, norm) = candidate
        .iter()
        .zip(reference)
        .fold((0.0, 0.0), |(d, n), (&c, &r)| {
            let e = f64::from(c) - f64::from(r);
            (d + e * e, n + f64::from(r) * f64::from(r))
        });
    (diff / norm).sqrt()
}

/// The refiner's sampling from the publisher's start latent stays within the limit of the
/// publisher's BF16 final latent. Control: the text and negative rows swapped exceed it.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_REFINER (refiner dir), FF_MAGI2_REFINER_CONFIG (magi2_refiner.json), FF_MAGI2_REFINER_E2E (e2e-bf16.safetensors)"]
fn refine_matches_the_publisher_refiner() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let var = |key: &str| -> Result<std::path::PathBuf> {
        Ok(std::env::var_os(key)
            .with_context(|| format!("{key} missing"))?
            .into())
    };
    let config = var("FF_MAGI2_REFINER_CONFIG")?;
    let mut r = crate::magi2::RefinerConfig::read(&config)?;
    let bytes = std::fs::read(var("FF_MAGI2_REFINER_E2E")?)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let timesteps: Vec<i64> = tensors
        .tensor("timesteps")?
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect();
    ensure!(
        !timesteps.is_empty(),
        "RUNNER_FAIL refiner fixture has no timesteps"
    );
    r.steps = timesteps.len();
    ensure!(
        r.video_guidance == 2.0
            && FlowUniPc::new(r.steps, r.shift, 2)?.timesteps() == timesteps.as_slice(),
        "RUNNER_FAIL the refiner config differs from the fixture's schedule or guidance"
    );
    let shape = tensors.tensor("start_latent")?.shape().to_vec();
    ensure!(
        shape.len() == 5 && shape[0] == 1,
        "RUNNER_FAIL start latent shape {shape:?}"
    );
    let (z_dim, size) = (shape[1], [shape[2], shape[3], shape[4]]);
    let text = floats(&tensors, "text")?;
    let negative = floats(&tensors, "negative")?;
    let text_in = tensors.tensor("text")?.shape()[1];
    let start = floats(&tensors, "start_latent")?;
    let reference = floats(&tensors, "final_latent")?;
    let runtime = std::env::temp_dir().join(format!("ff-magi2-refine-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<(f64, f64)> {
        let refiner = Refiner::open(&var("FF_MAGI2_REFINER")?, &config, 0, &runtime)?;
        let run = |pair: (&[f32], &[f32])| {
            refine_latent((&refiner, &r), (start.clone(), size, z_dim), pair, text_in)
        };
        let candidate = run((&text, &negative))?;
        let swapped = run((&negative, &text))?;
        Ok((rel_l2(&candidate, &reference), rel_l2(&swapped, &reference)))
    })();
    std::fs::remove_dir_all(&runtime)?;
    let (rel, control) = result?;
    let pass = rel <= REFINE_LIMIT && control > REFINE_LIMIT;
    println!(
        "MAGI2_REFINE_E2E rel_l2={rel:.4e} limit={REFINE_LIMIT:.4e} control_swapped={control:.4e} {}",
        if pass { "PASS" } else { "FAIL" }
    );
    ensure!(
        pass,
        "the refined latent exceeds its limit or the swapped-text control stays within it"
    );
    Ok(())
}
