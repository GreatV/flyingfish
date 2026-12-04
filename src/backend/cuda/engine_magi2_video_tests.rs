use super::*;

/// One 7-frame window of a 40 x 40 latent decoded whole and as 2 x 2 tiles with the counted
/// halo: every value within one BF16 unit, 2^-7 x max(|whole|, 2^-6), of the whole window
/// (tiles change the cuBLAS GEMM M); one latent pixel less of halo must exceed it at a seam.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TURBO"]
fn tiled_window_interiors_match_the_whole_window() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let dir = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_TURBO").context("FF_MAGI2_TURBO missing")?,
    );
    let runtime = std::env::temp_dir().join(format!("ff-magi2-tiles-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let decoder = VideoDecoder::open(&dir, "TurboV3-Wan22-TinyShallow_7_7.json", 0, &runtime)?;
        let (len, side, c) = (decoder.first_chunk, 40usize, MEAN.len());
        let mut state = 0x9E37_79B9u32;
        let mut rows: Vec<bf16> = (0..len * side * side * c)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bf16::from_f32(((state >> 24) as f32 - 128.0) / 64.0)
            })
            .collect();
        if decoder.half {
            crate::tensors::bf16_table_to_runtime_half("tile test latent", &mut rows)?;
        }
        let shape = (len, side, side, c);
        let halo = decoder.halo();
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
