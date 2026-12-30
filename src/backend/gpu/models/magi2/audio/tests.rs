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
            decoder.core.tf32,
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
        decoder.core.tf32 = false;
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
                dst[c] = src[c] * decoder.core.std[c] + decoder.core.mean[c];
            }
        }
        let tf_out = decoder.run_transformer(&decoder.core.device.stream, &denorm, frames)?;
        let rel_tf = rel_l2(&tf_out, &tf_ref);
        let out_tf32 = decoder.decode(&latent)?;
        decoder.core.tf32 = false;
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

/// EAR-VAE encoder against frozen 4090 publisher TF32-vs-F32 floors (`ear_enc_ref.safetensors`):
/// exact-multiple `17*1024` (`2x = (7.9422e-2, 9.0283e-1)`) and non-multiple cross-chunk
/// `35*1024+513` (`2x = (8.2740e-2, 8.7284e-1)`), direct chunked (`chunk=16, halo=10`) vs
/// unchunked comparison, plus `halo=0`, `no_stats`, `log_var`, and truncated-tail controls.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_EAR_VAE, FF_MAGI2_AUDIO_STATS, FF_MAGI2_R2V2B_REFS"]
fn encoder_matches_publisher_handles_non_multiple_and_chunk_overlap() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = crate::test_support::env("FF_MAGI2_EAR_VAE")?;
    let stats = crate::test_support::env("FF_MAGI2_AUDIO_STATS")?;
    let refs = crate::test_support::env("FF_MAGI2_R2V2B_REFS")?;
    let bytes = std::fs::read(refs.join("ear_enc_ref.safetensors"))?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;

    let to_interleaved = |key: &str| -> Result<Vec<f32>> {
        let t = tensors.tensor(key)?;
        let s = t.shape()[1];
        let src = crate::test_support::read_f32(&tensors, key)?;
        let mut out = vec![0.0f32; 2 * s];
        for i in 0..s {
            out[2 * i] = src[i];
            out[2 * i + 1] = src[s + i];
        }
        Ok(out)
    };
    let rel_max = |a: &[f32], b: &[f32]| -> (f64, f64) {
        let (mut d, mut n, mut m) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let e = (f64::from(x) - f64::from(y)).abs();
            d += e * e;
            n += f64::from(y).powi(2);
            m = m.max(e);
        }
        ((d / n).sqrt(), m)
    };

    let w17 = to_interleaved("wave_17")?;
    let w35p = to_interleaved("wave_35p")?;
    let ref17_f32 = crate::test_support::read_f32(&tensors, "lat_17_f32")?;
    let ref35_f32 = crate::test_support::read_f32(&tensors, "lat_35p_f32")?;
    let ctrl_no_stats = crate::test_support::read_f32(&tensors, "ctrl_no_stats")?;
    let ctrl_log_var = crate::test_support::read_f32(&tensors, "ctrl_log_var")?;

    const FLOOR_35: (f64, f64) = (4.1370e-2, 4.3642e-1);
    const LIM_17: (f64, f64) = (7.9422e-2, 9.0283e-1);
    const LIM_35: (f64, f64) = (8.2740e-2, 8.7284e-1);

    let runtime = std::env::temp_dir().join(format!("ff-magi2-ear-enc-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let res = (|| -> Result<()> {
        let mut enc = AudioEncoder::open(&dir, &stats, 0, &runtime)?;
        let tf32_17 = enc.encode(&w17)?;
        let tf32_35_chunked = enc.encode_chunked(&w35p, 16, HALO_LATENTS)?;
        let tf32_35_full = enc.encode_chunked(&w35p, 35, 0)?;
        let tf32_35_no_halo = enc.encode_chunked(&w35p, 16, 0)?;

        enc.core.tf32 = false;
        let f32_17 = enc.encode(&w17)?;
        let f32_35_chunked = enc.encode_chunked(&w35p, 16, HALO_LATENTS)?;
        let f32_35_full = enc.encode_chunked(&w35p, 35, 0)?;
        let f32_35_no_halo = enc.encode_chunked(&w35p, 16, 0)?;
        let f32_35_trunc = enc.encode(&w35p[..35 * HOP * 2])?;

        ensure!(
            tf32_17.len() == 17 * LATENT_DIM
                && tf32_35_chunked.len() == 35 * LATENT_DIM
                && f32_35_chunked.len() == 35 * LATENT_DIM
        );
        let e17_f32 = rel_max(&f32_17, &ref17_f32);
        let e35_f32 = rel_max(&f32_35_chunked, &ref35_f32);
        let e17_tf32 = rel_max(&tf32_17, &ref17_f32);
        let e35_tf32 = rel_max(&tf32_35_chunked, &ref35_f32);
        let c_vs_f_f32 = rel_max(&f32_35_chunked, &f32_35_full);
        let c_vs_f_tf32 = rel_max(&tf32_35_chunked, &tf32_35_full);
        let ctrl_halo_f32 = rel_max(&f32_35_no_halo, &f32_35_full);
        let ctrl_halo_tf32 = rel_max(&tf32_35_no_halo, &tf32_35_full);
        let ctrl_tail_last = rel_max(
            &f32_35_trunc[34 * LATENT_DIM..],
            &ref35_f32[34 * LATENT_DIM..],
        );
        let c_nostats = rel_max(&ctrl_no_stats, &ref17_f32);
        let c_logvar = rel_max(&ctrl_log_var, &ref17_f32);

        println!(
            "MAGI2_EAR_ENC f32_17=({:.4e},{:.4e}) f32_35p=({:.4e},{:.4e}) tf32_17=({:.4e},{:.4e}) lim17=({:.4e},{:.4e}) tf32_35p=({:.4e},{:.4e}) lim35=({:.4e},{:.4e})",
            e17_f32.0,
            e17_f32.1,
            e35_f32.0,
            e35_f32.1,
            e17_tf32.0,
            e17_tf32.1,
            LIM_17.0,
            LIM_17.1,
            e35_tf32.0,
            e35_tf32.1,
            LIM_35.0,
            LIM_35.1
        );
        println!(
            "MAGI2_EAR_ENC_CHUNK chunk_vs_full_f32=({:.4e},{:.4e}) chunk_vs_full_tf32=({:.4e},{:.4e}) ctrl_halo0_f32=({:.4e},{:.4e}) ctrl_halo0_tf32=({:.4e},{:.4e}) ctrl_tail_last=({:.4e},{:.4e}) ctrl_nostats={:.4e} ctrl_logvar={:.4e}",
            c_vs_f_f32.0,
            c_vs_f_f32.1,
            c_vs_f_tf32.0,
            c_vs_f_tf32.1,
            ctrl_halo_f32.0,
            ctrl_halo_f32.1,
            ctrl_halo_tf32.0,
            ctrl_halo_tf32.1,
            ctrl_tail_last.0,
            ctrl_tail_last.1,
            c_nostats.0,
            c_logvar.0
        );
        ensure!(e17_f32.0 <= 1e-3 && e17_f32.1 <= 1e-2, "f32_17 {e17_f32:?}");
        ensure!(
            e35_f32.0 <= 1e-3 && e35_f32.1 <= 1e-2,
            "f32_35p {e35_f32:?}"
        );
        ensure!(
            e17_tf32.0 <= LIM_17.0 && e17_tf32.1 <= LIM_17.1,
            "tf32_17 {e17_tf32:?} > {LIM_17:?}"
        );
        ensure!(
            e35_tf32.0 <= LIM_35.0 && e35_tf32.1 <= LIM_35.1,
            "tf32_35p {e35_tf32:?} > {LIM_35:?}"
        );
        ensure!(
            c_vs_f_f32.0 <= 1e-4 && c_vs_f_tf32.0 <= FLOOR_35.0 && c_vs_f_tf32.1 <= FLOOR_35.1,
            "chunk vs full exceeded floor: f32={c_vs_f_f32:?} tf32={c_vs_f_tf32:?}"
        );
        ensure!(
            ctrl_halo_f32.0 > FLOOR_35.0 && ctrl_halo_tf32.0 > FLOOR_35.0,
            "halo=0 control did not fail: f32={ctrl_halo_f32:?} tf32={ctrl_halo_tf32:?}"
        );
        ensure!(
            ctrl_tail_last.0 > LIM_35.0 && c_nostats.0 > LIM_17.0 && c_logvar.0 > LIM_17.0,
            "discriminating control too small"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&runtime)?;
    res
}

/// Measures actual CUDA memory-pool `RESERVED_MEM_HIGH` during `AudioEncoder::open` + 30 s
/// (`1,323,000` stereo samples, non-1024-multiple) encode and checks it stays within
/// `audio_encoder_peak_bytes`.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_EAR_VAE, FF_MAGI2_AUDIO_STATS"]
fn audio_encoder_peak_reserved_stays_within_budget() -> Result<()> {
    use cudarc::driver::sys::{self, CUmemPool_attribute as A};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = crate::test_support::env("FF_MAGI2_EAR_VAE")?;
    let stats = crate::test_support::env("FF_MAGI2_AUDIO_STATS")?;
    let dev = Device::new(0)?;
    let mut pool = std::ptr::null_mut();
    unsafe {
        sys::cuDeviceGetDefaultMemPool(&mut pool, dev.ctx.cu_device()).result()?;
    }
    let read_attr = |attr| -> Result<u64> {
        let mut v = 0u64;
        unsafe {
            sys::cuMemPoolGetAttribute(pool, attr, (&mut v as *mut u64).cast()).result()?;
        }
        Ok(v)
    };
    let rt = crate::test_support::TempDir::new("magi2-ear-peak")?;
    let samples = 1_323_000usize;
    let budget = audio_encoder_peak_bytes(samples) as u64;
    let wave: Vec<f32> = (0..samples * 2)
        .map(|i| ((i % 251) as f32 - 125.0) / 1000.0)
        .collect();
    dev.stream.synchronize()?;
    let mut zero = 0u64;
    unsafe {
        sys::cuMemPoolTrimTo(pool, 0).result()?;
        sys::cuMemPoolSetAttribute(
            pool,
            A::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
            (&mut zero as *mut u64).cast(),
        )
        .result()?;
    }
    let base_used = read_attr(A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
    let rows = {
        let enc = AudioEncoder::open(&dir, &stats, 0, rt.path())?;
        let lat = enc.encode(&wave)?;
        enc.core.device.stream.synchronize()?;
        ensure!(
            lat.len() == (samples / HOP) * LATENT_DIM && lat.iter().all(|v| v.is_finite()),
            "30 s encode len={} (expected {})",
            lat.len(),
            (samples / HOP) * LATENT_DIM
        );
        lat.len() / LATENT_DIM
    };
    let high = read_attr(A::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?;
    let delta = high.saturating_sub(base_used);
    println!(
        "MAGI2_EAR_PEAK samples={samples} rows={rows} baseline_used={base_used} reserved_high={high} delta={delta} budget={budget}"
    );
    ensure!(
        delta <= budget,
        "audio encoder peak reserved delta {delta} exceeds budget {budget}"
    );
    Ok(())
}
