use super::*;

/// The sm80+ EAR-VAE decode with TF32 conv products against the same decoder with F32 products on
/// 17 latent rows: every sample finite, the outputs differ (the TF32 GEMMs ran), and
/// `rel_l2 <= 1e-2` (the frozen TF32-order bound, set before any run).
#[test]
#[ignore = "GPU sm80+; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_EAR_VAE, FF_MAGI2_AUDIO_STATS"]
fn tf32_decode_stays_within_the_tf32_bound_of_f32() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = std::path::PathBuf::from(std::env::var("FF_MAGI2_EAR_VAE")?);
    let stats = std::path::PathBuf::from(std::env::var("FF_MAGI2_AUDIO_STATS")?);
    let runtime = std::env::temp_dir().join(format!("ff-magi2-audio-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let mut decoder = AudioDecoder::open(&dir, &stats, 0, &runtime)?;
        ensure!(
            decoder.tf32,
            "the device is below sm80; the gate needs TF32"
        );
        let mut state = 0x7f4a_7c15u32;
        let latent: Vec<f32> = (0..LATENT_DIM * 17)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 24) as f32 - 128.0) / 128.0
            })
            .collect();
        let tf32 = decoder.decode(&latent)?;
        decoder.tf32 = false;
        let f32_out = decoder.decode(&latent)?;
        let (mut num, mut den) = (0f64, 0f64);
        for (&a, &b) in tf32.iter().zip(&f32_out) {
            num += (f64::from(a) - f64::from(b)).powi(2);
            den += f64::from(b).powi(2);
        }
        let rel = (num / den).sqrt();
        let finite = tf32.iter().all(|v| v.is_finite());
        let ok = finite && tf32.len() == f32_out.len() && rel > 0.0 && rel <= 1e-2;
        println!(
            "MAGI2_AUDIO_TF32 samples={} rel_l2={rel:.3e} finite={finite} {}",
            tf32.len(),
            if ok { "PASS" } else { "FAIL" }
        );
        ensure!(ok, "TF32 decode rel_l2 {rel:.3e} (finite={finite})");
        Ok(())
    })();
    std::fs::remove_dir_all(&runtime)?;
    result
}

/// EAR-VAE `.pyt` and `audio_latent_stats.safetensors` decode (denorm, 2-layer FP16-FA
/// transformer and 5-block Oobleck) against the model-definition reference: F32 mode within
/// `1e-3`, TF32 mode within `1e-2`, while both controls (`ctrl_no_tf`, `ctrl_no_stats`) exceed
/// `1e-2`.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_EAR_VAE, FF_MAGI2_AUDIO_STATS, FF_MAGI2_EAR_REF"]
fn decoder_matches_the_publisher_reference() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = std::path::PathBuf::from(std::env::var("FF_MAGI2_EAR_VAE")?);
    let stats = std::path::PathBuf::from(std::env::var("FF_MAGI2_AUDIO_STATS")?);
    let ref_path = std::path::PathBuf::from(std::env::var("FF_MAGI2_EAR_REF")?);
    let bytes = std::fs::read(&ref_path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let latent = crate::test_support::read_f32(&tensors, "latent")?;
    let tf_ref = crate::test_support::read_f32(&tensors, "tf_out")?;
    let reference = crate::test_support::read_f32(&tensors, "out")?;
    let ctrl_no_tf = crate::test_support::read_f32(&tensors, "ctrl_no_tf")?;
    let ctrl_no_stats = crate::test_support::read_f32(&tensors, "ctrl_no_stats")?;
    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let (d, n) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(d, n), (&x, &y)| {
            (
                d + (f64::from(x) - f64::from(y)).powi(2),
                n + f64::from(y).powi(2),
            )
        });
        (d / n).sqrt()
    };
    let runtime = std::env::temp_dir().join(format!("ff-magi2-ear-ref-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let mut decoder = AudioDecoder::open(&dir, &stats, 0, &runtime)?;
        let frames = latent.len() / LATENT_DIM;
        let mut denorm = vec![0f32; latent.len()];
        for (dst, src) in denorm
            .as_chunks_mut::<LATENT_DIM>()
            .0
            .iter_mut()
            .zip(latent.as_chunks::<LATENT_DIM>().0)
        {
            for c in 0..LATENT_DIM {
                dst[c] = src[c] * decoder.std[c] + decoder.mean[c];
            }
        }
        let tf_out = decoder.run_transformer(&decoder.device.stream, &denorm, frames)?;
        let rel_tf = rel_l2(&tf_out, &tf_ref);
        let out_tf32 = decoder.decode(&latent)?;
        decoder.tf32 = false;
        let out_f32 = decoder.decode(&latent)?;
        ensure!(
            out_tf32.len() == reference.len() && out_f32.len() == reference.len(),
            "output length mismatch"
        );
        let rel_tf32 = rel_l2(&out_tf32, &reference);
        let rel_f32 = rel_l2(&out_f32, &reference);
        let rel_no_tf = rel_l2(&ctrl_no_tf, &reference);
        let rel_no_stats = rel_l2(&ctrl_no_stats, &reference);
        let ok = out_tf32.iter().all(|v| v.is_finite())
            && out_f32.iter().all(|v| v.is_finite())
            && rel_tf <= 5e-4
            && rel_f32 <= 1e-3
            && rel_tf32 <= 1e-2
            && rel_no_tf > 1e-2
            && rel_no_stats > 1e-2;
        println!(
            "MAGI2_EAR_REF samples={} rel_tf={rel_tf:.4e} rel_f32={rel_f32:.4e} rel_tf32={rel_tf32:.4e} ctrl_no_tf={rel_no_tf:.4e} ctrl_no_stats={rel_no_stats:.4e} {}",
            out_f32.len(),
            if ok { "PASS" } else { "FAIL" }
        );
        ensure!(
            ok,
            "EAR-VAE ref rel_tf={rel_tf:.4e} rel_f32={rel_f32:.4e} rel_tf32={rel_tf32:.4e} ctrl_no_tf={rel_no_tf:.4e} ctrl_no_stats={rel_no_stats:.4e}"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&runtime)?;
    result
}
