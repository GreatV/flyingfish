use super::ImageEncoder;
use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};

/// Latent `rel_l2` limit: 2 × the publisher encoder's TF32-on vs TF32-off floor (4.2766e-4) at
/// 256x448.
const ENCODE_LIMIT: f64 = 8.56e-4;

fn values(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<f64>> {
    let t = tensors.tensor(name)?;
    Ok(match t.dtype() {
        Dtype::F32 => t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        Dtype::F64 => t
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect(),
        other => anyhow::bail!("fixture tensor {name} has dtype {other:?}"),
    })
}

fn rel_l2(candidate: &[f64], reference: &[f64]) -> f64 {
    let (diff, norm) = candidate
        .iter()
        .zip(reference)
        .fold((0.0, 0.0), |(d, n), (&c, &r)| {
            (d + (c - r) * (c - r), n + r * r)
        });
    (diff / norm).sqrt()
}

/// The Wan2.2 encoder's normalised latent mean of the publisher's 256x448 BF16 image stays within
/// the limit of the publisher's TF32-off latent. Control: the normalised log-variance half
/// exceeds it.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_WAN_VAE (the vae directory), FF_MAGI2_WAN_ENCODE (encode-cuda-tf32-off.safetensors)"]
fn encoder_matches_the_publisher_latent() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let var = |key: &str| std::env::var_os(key).with_context(|| format!("{key} missing"));
    let bytes = std::fs::read(var("FF_MAGI2_WAN_ENCODE")?)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let shape = tensors.tensor("image")?.shape().to_vec();
    ensure!(
        shape.len() == 5 && shape[..3] == [1, 3, 1],
        "RUNNER_FAIL image shape {shape:?}"
    );
    let (height, width) = (shape[3], shape[4]);
    let pixels: Vec<f32> = values(&tensors, "image")?
        .iter()
        .map(|&v| v as f32)
        .collect();
    let runtime = std::env::temp_dir().join(format!("ff-magi2-encode-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let encoded = (|| {
        ImageEncoder::open(std::path::Path::new(&var("FF_MAGI2_WAN_VAE")?), 0, &runtime)?
            .encode(&pixels, (height, width))
    })();
    std::fs::remove_dir_all(&runtime)?;
    let candidate: Vec<f64> = encoded?.iter().map(|&v| f64::from(v)).collect();
    let reference = values(&tensors, "latent")?;
    ensure!(
        candidate.len() == reference.len(),
        "latent holds {} values, not {}",
        candidate.len(),
        reference.len()
    );
    let rel = rel_l2(&candidate, &reference);
    let control = rel_l2(&candidate, &values(&tensors, "latent_log_var")?);
    let pass = rel <= ENCODE_LIMIT && control > ENCODE_LIMIT;
    println!(
        "MAGI2_WAN_ENCODE rel_l2={rel:.4e} limit={ENCODE_LIMIT:.4e} control_log_var={control:.4e} {}",
        if pass { "PASS" } else { "FAIL" }
    );
    ensure!(
        pass,
        "the encoded latent exceeds its limit or the log-variance control stays within it"
    );
    Ok(())
}

/// First-frame EXIF transpose + `resizecrop` + Lanczos + BF16 rounding matches the publisher's
/// `image` tensor in `FF_MAGI2_WAN_ENCODE` bit-for-bit (or within 1 BF16 ULP).
#[test]
#[ignore = "weights; FF_MAGI2_FIRST_FRAME (EXIF PNG), FF_MAGI2_WAN_ENCODE"]
fn first_frame_pixels_matches_publisher_preprocessing() -> Result<()> {
    let var = |key: &str| std::env::var_os(key).with_context(|| format!("{key} missing"));
    let png = std::fs::read(var("FF_MAGI2_FIRST_FRAME")?)?;
    let bytes = std::fs::read(var("FF_MAGI2_WAN_ENCODE")?)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let shape = tensors.tensor("image")?.shape().to_vec();
    ensure!(
        shape.len() == 5 && shape[..3] == [1, 3, 1],
        "shape {shape:?}"
    );
    let (height, width) = (shape[3], shape[4]);
    let expected: Vec<f32> = values(&tensors, "image")?
        .iter()
        .map(|&v| v as f32)
        .collect();
    let candidate = crate::models::magi2::first_frame_pixels(&png, (height, width))?;
    ensure!(candidate.len() == expected.len(), "pixel count mismatch");
    let max_abs = candidate
        .iter()
        .zip(&expected)
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
    let exact = candidate == expected;
    println!("MAGI2_FIRST_FRAME_PREP shape={height}x{width} exact={exact} max_abs={max_abs:.4e}");
    ensure!(
        max_abs <= 1.0 / 128.0,
        "first_frame_pixels max_abs={max_abs:.4e}"
    );
    Ok(())
}
