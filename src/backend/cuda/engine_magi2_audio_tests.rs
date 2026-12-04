use super::*;

/// The sm80+ decode with TF32 conv products against the same decoder with F32 products on 25
/// latent rows: every sample finite, the outputs differ (the TF32 GEMMs ran), and
/// `rel_l2 <= 1e-2` (the frozen TF32-order bound, set before any run).
#[test]
#[ignore = "GPU sm80+; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_AUDIO"]
fn tf32_decode_stays_within_the_tf32_bound_of_f32() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let dir = std::path::PathBuf::from(std::env::var("FF_MAGI2_AUDIO")?);
    let runtime = std::env::temp_dir().join(format!("ff-magi2-audio-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let mut decoder = AudioDecoder::open(&dir, 0, &runtime)?;
        ensure!(
            decoder.tf32,
            "the device is below sm80; the gate needs TF32"
        );
        let mut state = 0x7f4a_7c15u32;
        let latent: Vec<f32> = (0..decoder.latent * 25)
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
