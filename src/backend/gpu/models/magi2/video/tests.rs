use super::*;

#[test]
fn turbo_decoder_rejects_empty_channels() {
    let c = serde_json::json!({"decoder_block_out_channels": []});
    assert!(list(&c, "decoder_block_out_channels", Value::as_u64).is_err());
}

/// One 7-frame window of a 40 x 40 latent decoded whole and as 2 x 2 tiles with the counted
/// halo: every value within one BF16 unit, 2^-7 x max(|whole|, 2^-6), of the whole window
/// (tiles change the cuBLAS GEMM M); one latent pixel less of halo must exceed it at a seam.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TURBO"]
fn tiled_window_interiors_match_the_whole_window() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_TURBO").context("FF_MAGI2_TURBO missing")?,
    );
    let runtime = std::env::temp_dir().join(format!("ff-magi2-tiles-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let decoder = VideoDecoder::open(&dir, 0, &runtime)?;
        let (len, side, c) = (decoder.config.first_chunk, 40usize, MEAN.len());
        let mut state = 0x9E37_79B9u32;
        let mut rows: Vec<bf16> = (0..len * side * side * c)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bf16::from_f32(((state >> 24) as f32 - 128.0) / 64.0)
            })
            .collect();
        if decoder.half {
            crate::format::tensors::bf16_table_to_runtime_half("tile test latent", &mut rows)?;
        }
        let shape = (len, side, side, c);
        let halo = decoder.config.geometry().0;
        let (whole, ..) = decoder.tiled_window(&rows, shape, (true, 1, halo))?;
        let (tiled, ..) = decoder.tiled_window(&rows, shape, (true, 2, halo))?;
        let (short, ..) = decoder.tiled_window(&rows, shape, (true, 2, halo - 1))?;
        let beyond = |other: &[f32]| {
            whole
                .iter()
                .zip(other)
                .filter(|(w, o)| (*w - *o).abs() > 2f32.powi(-7) * w.abs().max(2f32.powi(-6)))
                .count()
        };
        let (differing, control) = (beyond(&tiled), beyond(&short));
        println!(
            "TURBOVAED_TILES halo={halo} values={} differing={differing} short_halo_differing={control} {}",
            whole.len(),
            if differing == 0 && control > 0 {
                "PASS"
            } else {
                "FAIL"
            }
        );
        ensure!(
            differing == 0,
            "{differing} tiled values exceed one BF16 unit of the whole window"
        );
        ensure!(
            control > 0,
            "a halo of {} matches: the gate does not discriminate",
            halo - 1
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&runtime)?;
    result
}

/// Official `config.json` + `model.safetensors` decode against the model-definition reference
/// (`out_bf16`, `out_f32` floor, `out_ctrl` negative control): stays within `2x` the BF16-vs-F32
/// floor while the control exceeds it.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TURBO, FF_MAGI2_TURBO_REF"]
fn decoder_matches_the_publisher_reference() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_TURBO").context("FF_MAGI2_TURBO missing")?,
    );
    let ref_path = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_TURBO_REF").context("FF_MAGI2_TURBO_REF missing")?,
    );
    let bytes = std::fs::read(&ref_path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let latent = crate::test_support::read_f32(&tensors, "latent")?;
    let shape = tensors.tensor("latent")?.shape().to_vec();
    ensure!(
        shape.len() == 4 && shape[0] == MEAN.len(),
        "shape {shape:?}"
    );
    let out_bf16 = crate::test_support::read_f32(&tensors, "out_bf16")?;
    let out_f32 = crate::test_support::read_f32(&tensors, "out_f32")?;
    let out_ctrl = crate::test_support::read_f32(&tensors, "out_ctrl")?;
    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let (d, n) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(d, n), (&x, &y)| {
            (
                d + (f64::from(x) - f64::from(y)).powi(2),
                n + f64::from(y).powi(2),
            )
        });
        (d / n).sqrt()
    };
    let floor = rel_l2(&out_bf16, &out_f32);
    let limit = (2.0 * floor).max(1e-3);
    let runtime = std::env::temp_dir().join(format!("ff-magi2-turbo-ref-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let decoded = (|| {
        let keep = 4 * shape[1] - 3;
        let mut out = vec![0f32; out_bf16.len()];
        VideoDecoder::open(&dir, 0, &runtime)?.decode(
            &latent,
            (shape[1], shape[2], shape[3]),
            |frame, ch, row| {
                let start = (ch * keep + frame) * row.len();
                out[start..start + row.len()].copy_from_slice(row);
                Ok(())
            },
        )?;
        Ok::<_, anyhow::Error>(out)
    })();
    std::fs::remove_dir_all(&runtime)?;
    let candidate = decoded?;
    ensure!(candidate.len() == out_bf16.len(), "output length mismatch");
    let rel = rel_l2(&candidate, &out_bf16);
    let ctrl = rel_l2(&out_ctrl, &out_bf16);
    let ok = candidate.iter().all(|v| v.is_finite()) && rel <= limit && ctrl > limit;
    println!(
        "MAGI2_TURBO_REF values={} rel_l2={rel:.4e} floor={floor:.4e} limit={limit:.4e} ctrl={ctrl:.4e} {}",
        candidate.len(),
        if ok { "PASS" } else { "FAIL" }
    );
    ensure!(
        ok,
        "TurboVAED decode rel_l2={rel:.4e} limit={limit:.4e} ctrl={ctrl:.4e}"
    );
    Ok(())
}
