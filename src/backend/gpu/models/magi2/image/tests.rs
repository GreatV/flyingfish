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

/// Multi-frame Wan2.2 encoder gate: verifies 9-frame (`1+4+4`) and 5-frame (`1+4`) latents
/// within `2×` the publisher's measured TF32-vs-F32 floor, proves back-to-back encoding on one
/// `ImageEncoder` is bit-identical (`to_bits()`) to fresh encoders, and checks that zeroing frame 0
/// of the 9-frame clip perturbs latent frames 1 and 2 beyond the limit through causal cache flow.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_WAN_VAE, FF_MAGI2_R2V2A_REFS"]
fn wan22_multiframe_encode_matches_publisher_and_isolates_cache() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let vae_dir = crate::test_support::env("FF_MAGI2_WAN_VAE")?;
    let refs_dir = crate::test_support::env("FF_MAGI2_R2V2A_REFS")?;
    let bytes = std::fs::read(refs_dir.join("wan22_multiframe_ref.safetensors"))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let to_planar = |key: &str| -> Result<(Vec<f32>, (usize, usize, usize))> {
        let t = tensors.tensor(key)?;
        let [nf, h, w, c] = t.shape() else {
            anyhow::bail!("{key}: bad shape {:?}", t.shape());
        };
        ensure!(*c == 3, "{key}: channels != 3");
        let plane = nf * h * w;
        let mut out = vec![0.0f32; 3 * plane];
        for (p, rgb) in t.data().as_chunks::<3>().0.iter().enumerate() {
            for ch in 0..3 {
                out[ch * plane + p] = f32::from(rgb[ch]) / 127.5 - 1.0;
            }
        }
        Ok((out, (*nf, *h, *w)))
    };
    let (pix9, s9) = to_planar("clip9f_frames_u8")?;
    let (pix5, s5) = to_planar("clip5f_frames_u8")?;
    let ref9 = values(&tensors, "lat9_tf32")?;
    let ref9_f32 = values(&tensors, "lat9_f32")?;
    let ref5 = values(&tensors, "lat5_tf32")?;
    let ref5_f32 = values(&tensors, "lat5_f32")?;
    let dist = |a: &[f64], b: &[f64]| -> (f64, f64) {
        let max = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        (rel_l2(a, b), max)
    };
    let fl9 = dist(&ref9, &ref9_f32);
    let fl5 = dist(&ref5, &ref5_f32);
    let (lim9, lim5) = ((2.0 * fl9.0, 2.0 * fl9.1), (2.0 * fl5.0, 2.0 * fl5.1));

    let rt = crate::test_support::TempDir::new("magi2-wan22-mf")?;
    let enc = ImageEncoder::open(&vae_dir, 0, rt.path())?;
    let got9 = enc.encode_frames(&pix9, s9)?;
    let got5 = enc.encode_frames(&pix5, s5)?;
    let iso5 = ImageEncoder::open(&vae_dir, 0, rt.path())?.encode_frames(&pix5, s5)?;
    let iso9 = ImageEncoder::open(&vae_dir, 0, rt.path())?.encode_frames(&pix9, s9)?;
    let diff9 = got9
        .iter()
        .zip(&iso9)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let diff5 = got5
        .iter()
        .zip(&iso5)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();

    let got9_f64: Vec<f64> = got9.iter().map(|&v| f64::from(v)).collect();
    let got5_f64: Vec<f64> = got5.iter().map(|&v| f64::from(v)).collect();
    let d9 = dist(&got9_f64, &ref9);
    let d5 = dist(&got5_f64, &ref5);

    // Discriminating control: zeroing frame 0 of clip9f must perturb latent frames 1 and 2 beyond limit.
    let mut pix9_z0 = pix9.clone();
    let (nf9, h9, w9) = s9;
    for ch in 0..3 {
        let base = ch * nf9 * h9 * w9;
        pix9_z0[base..base + h9 * w9].fill(0.0);
    }
    let z0 = enc.encode_frames(&pix9_z0, s9)?;
    let plane9 = (h9 / 16) * (w9 / 16);
    let slice_frame = |buf: &[f64], t: usize| -> Vec<f64> {
        (0..super::Z_DIM)
            .flat_map(|c| {
                let off = (c * 3 + t) * plane9;
                buf[off..off + plane9].iter().copied()
            })
            .collect()
    };
    let z0_f64: Vec<f64> = z0.iter().map(|&v| f64::from(v)).collect();
    let d_z0_f1 = dist(&slice_frame(&z0_f64, 1), &slice_frame(&ref9, 1));
    let d_z0_f2 = dist(&slice_frame(&z0_f64, 2), &slice_frame(&ref9, 2));
    println!(
        "MAGI2_WAN22_MF clip9f=({:.4e},{:.4e}) lim=({:.4e},{:.4e}) clip5f=({:.4e},{:.4e}) lim=({:.4e},{:.4e}) iso_bits=({diff9},{diff5}) ctrl_zero_f0=(t1:{:.4e},t2:{:.4e})",
        d9.0, d9.1, lim9.0, lim9.1, d5.0, d5.1, lim5.0, lim5.1, d_z0_f1.0, d_z0_f2.0
    );
    ensure!(
        d9.0 <= lim9.0 && d9.1 <= lim9.1,
        "clip9f exceeded limit: {d9:?} > {lim9:?}"
    );
    ensure!(
        d5.0 <= lim5.0 && d5.1 <= lim5.1,
        "clip5f exceeded limit: {d5:?} > {lim5:?}"
    );
    ensure!(
        diff9 == 0 && diff5 == 0,
        "cache isolation bit diffs: ({diff9}, {diff5})"
    );
    ensure!(
        d_z0_f1.0 > lim9.0 && d_z0_f2.0 > lim9.0,
        "zero-frame0 control stayed within limit on latent frame 1 or 2: t1={d_z0_f1:?} t2={d_z0_f2:?}"
    );
    Ok(())
}

/// Empirical VRAM peak gate: asserts `RESERVED_MEM_HIGH - baseline_used <= encoder_peak_bytes`
/// on real `Wan2.2_VAE.pth` for a 512x2048 single image and a 9-frame (`1+4+4`, full 2-frame
/// causal caches) video at 512x896.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_WAN_VAE"]
fn wan22_encoder_peak_reserved_stays_within_budget() -> Result<()> {
    use cudarc::driver::sys::{self, CUmemPool_attribute as A};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let vae_dir = crate::test_support::env("FF_MAGI2_WAN_VAE")?;
    let dev = crate::backend::gpu::Device::new(0)?;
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
    let rt = crate::test_support::TempDir::new("magi2-wan22-peak")?;
    for (label, frames, chunk_t, h, w) in [
        ("img_512x2048", 1usize, 1usize, 512usize, 2048usize),
        ("vid_9f_512x896", 9usize, 4usize, 512usize, 896usize),
    ] {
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
        let baseline_used = read_attr(A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
        let pixels = vec![0.25f32; 3 * frames * h * w];
        {
            let enc = ImageEncoder::open(&vae_dir, 0, rt.path())?;
            let _ = enc.encode_frames(&pixels, (frames, h, w))?;
            enc.device.stream.synchronize()?;
        }
        let reserved_high = read_attr(A::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?;
        let delta = reserved_high.saturating_sub(baseline_used);
        let budget = super::encoder_peak_bytes(chunk_t, h, w) as u64;
        println!(
            "MAGI2_WAN22_PEAK label={label} baseline_used={baseline_used} reserved_high={reserved_high} delta={delta} budget={budget}"
        );
        ensure!(
            delta <= budget,
            "{label}: reserved peak delta {delta} exceeds encoder_peak_bytes {budget}"
        );
    }
    Ok(())
}
