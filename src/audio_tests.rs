use super::*;

#[test]
fn radix2_fft_matches_direct_transform() -> Result<()> {
    let fft = Radix2Fft::new(16)?;
    let input: Vec<f32> = (0..16)
        .map(|i| ((i * 37 + 11) % 101) as f32 / 64.0)
        .collect();
    let mut output = vec![0.0; 32];
    fft.run(&input, &mut output)?;
    for k in 0..16 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (n, &value) in input.iter().enumerate() {
            let angle = -2.0 * std::f64::consts::PI * (k * n) as f64 / 16.0;
            re += f64::from(value) * angle.cos();
            im += f64::from(value) * angle.sin();
        }
        ensure!(
            (f64::from(output[2 * k]) - re).abs() < 2e-5
                && (f64::from(output[2 * k + 1]) - im).abs() < 2e-5,
            "FFT bin {k} differs from direct transform"
        );
    }
    let two = Radix2Fft::new(2)?;
    let mut pair = [0.0; 4];
    two.run(&[-0.0, 0.0], &mut pair)?;
    assert_eq!(pair.map(f32::to_bits), [0, 0, (-0.0f32).to_bits(), 0]);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(two.run(&[1.0, invalid], &mut pair).is_err());
    }
    assert!(two.run(&[f32::MAX, f32::MAX], &mut pair).is_err());

    let mut impulses = [0.0; 512];
    impulses[0] = 1.0;
    impulses[256] = -2.0;
    let mut bins = [0.0; 1024];
    Radix2Fft::new(512)?.run(&impulses, &mut bins)?;
    for (k, &[re, im]) in bins.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(re, if k % 2 == 0 { -1.0 } else { 3.0 });
        assert_eq!(im, 0.0);
    }
    ensure!(
        Radix2Fft::new(1).is_err() && Radix2Fft::new(15).is_err(),
        "invalid FFT size accepted"
    );
    Ok(())
}

#[test]
fn one_sided_power_matches_full_fft() -> Result<()> {
    for n in [2, 16, 512] {
        let fft = Radix2Fft::new(n)?;
        let input: Vec<_> = (0..n)
            .map(|i| (((i * 37 + 11) % 101) as f32 - 40.0) / 64.0)
            .collect();
        let mut interleaved = vec![0.0; 2 * n];
        fft.run(&input, &mut interleaved)?;
        let expected: Vec<_> = interleaved.as_chunks::<2>().0[..n / 2 + 1]
            .iter()
            .map(|&[re, im]| {
                let magnitude = (re * re + im * im).sqrt();
                (magnitude * magnitude).to_bits()
            })
            .collect();
        let mut spectrum = vec![[0.0; 2]; n];
        fft.transform(&input, &mut spectrum)?;
        let mut power = vec![0.0; n / 2 + 1];
        write_one_sided_power(&spectrum, &mut power)?;
        assert!(
            power
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().copied())
        );
        spectrum.rotate_left(1);
        write_one_sided_power(&spectrum, &mut power)?;
        assert!(power.iter().map(|x| x.to_bits()).ne(expected));
    }

    let mut bins = [[-0.0, 0.0]; 4];
    let mut power = [1.0; 3];
    write_one_sided_power(&bins, &mut power)?;
    assert_eq!(power.map(f32::to_bits), [0; 3]);
    for index in [0, 2, 3] {
        for invalid in [f64::NAN, f64::INFINITY, f64::from(f32::MAX) * 2.0] {
            bins[index][1] = invalid;
            assert!(write_one_sided_power(&bins, &mut power).is_err());
            bins[index][1] = 0.0;
        }
    }
    Ok(())
}

#[test]
fn unnormalized_log_mel_keeps_the_frame_mean() -> Result<()> {
    let mel = LogMel::new(LogMelConfig {
        sampling_rate: 16000,
        n_fft: 512,
        win_length: 400,
        hop_length: 160,
        mel_bins: 128,
        preemphasis: 0.97,
        log_guard: 2.0f32.powi(-24),
        norm_eps: 1e-5,
    })?;
    let wave: Vec<f32> = (0..2560)
        .map(|index| {
            let centered = ((index * 73 + 19) % 257) as f32;
            let integer = (centered - 128.0) / 128.0;
            let tone = (2.0 * std::f64::consts::PI * index as f64 / 251.0).sin() as f32 * 0.25;
            integer + tone
        })
        .collect();
    let normalized = mel.extract(&[&wave], true, true, false)?;
    let logged = mel.extract(&[&wave], false, true, false)?;
    ensure!(
        normalized.frames == 17 && logged.frames == 17,
        "frame count"
    );
    ensure!(
        logged.mask.iter().filter(|flag| **flag).count() == 16,
        "valid frame count"
    );
    let mut logged_mean = 0.0f32;
    let mut normalized_mean = 0.0f32;
    for time in 0..16 {
        logged_mean += logged.features[time * 128];
        normalized_mean += normalized.features[time * 128];
        ensure!(
            logged.features[time * 128].is_finite(),
            "non-finite log mel"
        );
    }
    logged_mean /= 16.0;
    normalized_mean /= 16.0;
    let edge = mel.extract(&[&vec![0.1; 5520]], false, false, false)?;
    let tail = mel.extract(&[&vec![0.1; 2000]], false, false, true)?;
    let first = mel.extract(&[&vec![0.1; 4040]], false, true, false)?;
    ensure!(
        edge.frames == 32
            && edge.mask.iter().all(|value| *value)
            && tail.frames == 10
            && tail.mask.iter().all(|value| *value)
            && first.frames == 26
            && first.mask.iter().filter(|value| **value).count() == 25
            && mel
                .extract(&[&vec![0.1; 100]], false, false, false)
                .is_err()
            && mel.extract(&[&vec![0.1; 4040]], false, true, true).is_err(),
        "streaming log-mel frame counts changed"
    );
    ensure!(
        logged_mean.abs() > 1e-3 && normalized_mean.abs() < 1e-5,
        "normalize flag did not change the frame mean: log={logged_mean} normalized={normalized_mean}"
    );
    ensure!(
        logged.features[16 * 128..]
            .iter()
            .all(|value| *value == 0.0),
        "masked log-mel frame was not zeroed"
    );
    Ok(())
}

#[test]
fn with_filterbank_validates_config_and_50pct_overlap_and_sparse_parallel_is_bit_exact()
-> Result<()> {
    let base_cfg = LogMelConfig {
        sampling_rate: 16000,
        n_fft: 512,
        win_length: 400,
        hop_length: 160,
        mel_bins: 128,
        preemphasis: 0.97,
        log_guard: 2.0f32.powi(-24),
        norm_eps: 1e-5,
    };
    let win = vec![1.0f32; 400];
    let fb = vec![0.01f32; 128 * 257];
    assert!(
        LogMel::with_filterbank(
            LogMelConfig {
                hop_length: 0,
                ..base_cfg
            },
            win.clone(),
            fb.clone()
        )
        .is_err()
    );
    assert!(
        LogMel::with_filterbank(
            LogMelConfig {
                log_guard: 0.0,
                ..base_cfg
            },
            win.clone(),
            fb.clone()
        )
        .is_err()
    );
    assert!(
        LogMel::with_filterbank(
            LogMelConfig {
                norm_eps: 0.0,
                ..base_cfg
            },
            win,
            fb
        )
        .is_err()
    );

    // 50%-overlap STFT (n_fft=512, hop=256) must succeed when last=false and error when last=true.
    let half_overlap = LogMel::new(LogMelConfig {
        hop_length: 256,
        ..base_cfg
    })?;
    let wave50 = vec![0.25f32; 2048];
    let ok50 = half_overlap.extract(&[&wave50], true, false, false)?;
    assert_eq!(ok50.frames, 7);
    assert!(
        half_overlap
            .extract(&[&wave50], false, false, true)
            .is_err()
    );

    // Parallel (>256 frames) sparse-mel extraction must match direct dense serial definition bit-for-bit.
    let mel = LogMel::new(base_cfg)?;
    let long_wave: Vec<f32> = (0..48_000)
        .map(|i| (((i * 53 + 17) % 251) as f32 - 125.0) / 128.0)
        .collect();
    let batch = mel.extract(&[&long_wave], true, true, false)?;
    assert_eq!(batch.frames, 301);
    // Spot-check frame 0 and frame 299 against direct dense filterbank + Radix2Fft::run.
    let emph = preemphasize(&long_wave, base_cfg.preemphasis, 0);
    let unnorm = mel.extract(&[&long_wave], false, true, false)?;
    for check_t in [0usize, 150, 299] {
        let mut f = vec![0.0f32; 512];
        for (idx, dst) in f.iter_mut().enumerate() {
            let s = (check_t * 160 + idx)
                .checked_sub(256)
                .and_then(|p| emph.get(p).copied())
                .unwrap_or(0.0);
            *dst = s * mel.window[idx];
        }
        let mut spec = vec![0.0f32; 1024];
        mel.fft.run(&f, &mut spec)?;
        let mut pwr = vec![0.0f32; 257];
        for (b, slot) in pwr.iter_mut().enumerate() {
            let m = (spec[2 * b] * spec[2 * b] + spec[2 * b + 1] * spec[2 * b + 1]).sqrt();
            *slot = m * m;
        }
        for m in 0..128 {
            let mut acc = 0.0f32;
            for (&w, &p) in mel.filters[m * 257..(m + 1) * 257].iter().zip(&pwr) {
                acc = w.mul_add(p, acc);
            }
            let want = (acc + base_cfg.log_guard).ln();
            let got = unnorm.features[check_t * 128 + m];
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "bit mismatch t={check_t} m={m}"
            );
        }
    }
    Ok(())
}
