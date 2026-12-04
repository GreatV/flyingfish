use super::FlowUniPc;
use anyhow::{Context, Result, ensure};
use safetensors::SafeTensors;

/// Max over steps of the sample `rel_l2`: 2 × the publisher scheduler's F32-vs-F64 floor
/// (2.1171e-6, order 2, 100 steps, shift 7, 4096 values, seed 7).
const UNIPC_LIMIT: f64 = 4.234e-6;

fn floats(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    Ok(tensors
        .tensor(name)?
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// The largest per-step `rel_l2` of `order` steps over the fixture's velocities from its `x0`
/// against the fixture's samples.
fn worst(tensors: &SafeTensors<'_>, order: usize) -> Result<f64> {
    let x0 = floats(tensors, "x0")?;
    let velocities = floats(tensors, "velocities")?;
    let reference = floats(tensors, "samples")?;
    let mut unipc = FlowUniPc::new(100, 7.0, order)?;
    let sigmas = floats(tensors, "sigmas")?;
    ensure!(
        unipc.sigmas() == sigmas.as_slice(),
        "UniPC sigmas differ from the publisher's"
    );
    let timesteps: Vec<i64> = tensors
        .tensor("timesteps")?
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect();
    ensure!(
        unipc.timesteps() == timesteps.as_slice(),
        "UniPC timesteps differ from the publisher's"
    );
    let n = x0.len();
    let mut sample = x0;
    let mut worst = 0.0f64;
    for (k, &t) in timesteps.iter().enumerate() {
        sample = unipc.step(&velocities[k * n..(k + 1) * n], t, &sample)?;
        let r = &reference[k * n..(k + 1) * n];
        let (diff, norm) = sample.iter().zip(r).fold((0.0, 0.0), |(d, m), (&c, &r)| {
            let e = f64::from(c) - f64::from(r);
            (d + e * e, m + f64::from(r) * f64::from(r))
        });
        worst = worst.max((diff / norm).sqrt());
    }
    Ok(worst)
}

/// Order-2 UniPC over the publisher's fixed model outputs stays within the limit of the
/// publisher's F32 samples at every step. Control: order 1 exceeds it.
#[test]
#[ignore = "fixture; FF_MAGI2_UNIPC (the publisher scheduler's order2-f32.safetensors)"]
fn order2_matches_the_publisher_scheduler() -> Result<()> {
    let path = std::env::var_os("FF_MAGI2_UNIPC").context("FF_MAGI2_UNIPC missing")?;
    let bytes = std::fs::read(&path)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let candidate = worst(&tensors, 2)?;
    let control = worst(&tensors, 1)?;
    let pass = candidate <= UNIPC_LIMIT && control > UNIPC_LIMIT;
    println!(
        "MAGI2_UNIPC rel_l2={candidate:.4e} limit={UNIPC_LIMIT:.4e} control_order1={control:.4e} {}",
        if pass { "PASS" } else { "FAIL" }
    );
    ensure!(
        pass,
        "UniPC exceeds its limit or the order-1 control stays within it"
    );
    Ok(())
}
