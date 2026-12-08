    const PRODUCT_FIXTURE_PERIOD: usize = 251;

    fn pattern_i8(a: usize, b: usize, p: usize, q: usize) -> i8 {
        (((a * p + b * q) % PRODUCT_FIXTURE_PERIOD) as i32 - 125) as i8
    }

    fn fixture(rows: usize, k: usize, n: usize) -> (Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>) {
        let mut codes = vec![0i8; rows * k];
        for row in 0..rows {
            for i in 0..k {
                codes[row * k + i] = pattern_i8(row, i, 17, 3);
            }
        }
        let mut qweight = vec![0i8; n * k];
        for col in 0..n {
            for i in 0..k {
                qweight[col * k + i] = pattern_i8(col, i, 23, 13);
            }
        }
        let scales = (0..rows)
            .map(|row| ((row * 5) % 7 + 1) as f32 * 1.0e-3)
            .collect();
        let wscale = (0..n).map(|col| (col % 5 + 1) as f32 * 1.0e-2).collect();
        (codes, scales, qweight, wscale)
    }

    fn bit_diff(got: &[bf16], expected: &[bf16]) -> usize {
        got.iter()
            .zip(expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
            + got.len().abs_diff(expected.len())
    }

    fn host_product(
        codes: &[i8],
        scales: &[f32],
        k: usize,
        qweight: &[i8],
        n: usize,
        wscale: &[f32],
    ) -> Result<Vec<bf16>> {
        let rows = scales.len();
        ensure!(
            codes.len() == rows * k && qweight.len() == n * k && wscale.len() == n && n > 0,
            "convrot product shape"
        );
        let mut y = vec![bf16::ZERO; rows * n];
        let threads = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .clamp(1, 8)
            .min(rows);
        let rows_per = rows.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut row0 = 0usize;
            for part in y.chunks_mut(rows_per * n) {
                let rows_here = part.len() / n;
                let start = row0;
                row0 += rows_here;
                scope.spawn(move || {
                    for r in 0..rows_here {
                        let row = start + r;
                        write_product_row(
                            &codes[row * k..(row + 1) * k],
                            qweight,
                            k,
                            scales[row],
                            wscale,
                            &mut part[r * n..(r + 1) * n],
                        );
                    }
                });
            }
        });
        Ok(y)
    }

    fn launch_product_at(
        device: &Device,
        codes: &[i8],
        scales: &[f32],
        qweight: &[i8],
        wscale: &[f32],
        k: usize,
        window: (u64, u64, ProductKernel),
    ) -> Result<Vec<bf16>> {
        let (weight_off, scale_off, product) = window;
        let n = wscale.len();
        let rows = scales.len();
        ensure!(
            rows > 0
                && k > 0
                && n > 0
                && codes.len() == rows * k
                && qweight.len() == n * k + weight_off as usize,
            "convrot product shape"
        );
        let off = usize::try_from(weight_off)?;
        let scale_extra = usize::try_from(scale_off)?;
        let stream = &device.stream;
        let codes_d = stream.clone_htod(codes)?;
        let scales_d = if scale_extra == 0 {
            stream.clone_htod(scales)?
        } else {
            let mut scale_buf = Vec::with_capacity(rows + scale_extra);
            scale_buf.extend_from_slice(scales);
            for i in 0..scale_extra {
                let row = rows + i;
                scale_buf.push(((row * 5) % 7 + 1) as f32 * 1.0e-3);
            }
            stream.clone_htod(&scale_buf)?
        };
        let weight_d = stream.clone_htod(&qweight[off..off + n * k])?;
        let wscale_d = stream.clone_htod(wscale)?;
        let y_d = stream.alloc_zeros::<bf16>(rows * n)?;
        let fns = load_convrot(&device.ctx)?;
        launch_product(
            stream,
            &fns,
            &ConvrotArgs {
                x: 0,
                qweight: weight_d.device_ptr(stream).0,
                wscale: wscale_d.device_ptr(stream).0,
                y: y_d.device_ptr(stream).0,
                codes: codes_d.device_ptr(stream).0,
                scales: scales_d.device_ptr(stream).0 + scale_off * 4,
                rows: i32::try_from(rows)?,
                k: i32::try_from(k)?,
                n: i32::try_from(n)?,
                group: 256,
                product,
                fuse_silu: false,
                rotate: None,
            },
        )?;
        stream.synchronize()?;
        stream.clone_dtoh(&y_d).context("convrot product download")
    }

    fn fixture_product_oracle<'a>(
        codes: &[i8],
        scales: &'a [f32],
        qweight: &[i8],
        wscale: &'a [f32],
        k: usize,
    ) -> impl Fn(&[bf16]) -> usize + use<'a> {
        let n = wscale.len();
        let period = PRODUCT_FIXTURE_PERIOD;
        // Codes and weight rows have period 251; scales are indexed by the original coordinates.
        let mut accumulators = Vec::with_capacity(period * period);
        for x in codes.chunks_exact(k).take(period) {
            for w in qweight.chunks_exact(k).take(period) {
                accumulators.push(
                    x.iter()
                        .zip(w)
                        .map(|(&a, &b)| i32::from(a) * i32::from(b))
                        .sum::<i32>(),
                );
            }
        }
        move |output: &[bf16]| {
            output
                .chunks_exact(n)
                .enumerate()
                .map(|(row, values)| {
                    let accumulators = &accumulators[row % period * period..][..period];
                    values
                        .iter()
                        .enumerate()
                        .filter(|&(col, value)| {
                            let acc = accumulators[col % period] as f32;
                            let expected = bf16::from_f32(acc * scales[row] * wscale[col]);
                            value.to_bits() != expected.to_bits()
                        })
                        .count()
                })
                .sum::<usize>()
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "sm12x GPU window; validates the prime, drain and first shared-slot reuse"]
    fn convrot_gate_up_one_barrier_panels() -> Result<()> {
        let device = Device::new(0)?;
        ensure!(device.info.arch.sm12x_family());
        for rows in [127usize, 128, 129] {
            for k in [64, 128, 192] {
                let n = 257;
                let (mut codes, scales, mut weights, wscale) = fixture(rows, k, n);
                let diff = fixture_product_oracle(&codes, &scales, &weights, &wscale, k);
                let stripes = u32::try_from(rows.div_ceil(128))?;
                let order = |one_barrier| ProductKernel::MFastStriped {
                    tiles: 1,
                    stripes,
                    one_barrier,
                    stages: 2,
                };
                for flag in [false, true] {
                    let output = launch_product_at(
                        &device,
                        &codes,
                        &scales,
                        &weights,
                        &wscale,
                        k,
                        (0, 0, order(flag)),
                    )?;
                    ensure!(
                        output.len() == rows * n && diff(&output) == 0,
                        "panel oracle rows={rows} k={k} one_barrier={flag}"
                    );
                }
                if k == 192 {
                    for row in codes.chunks_exact_mut(k).chain(weights.chunks_exact_mut(k)) {
                        row.copy_within(0..64, 128);
                    }
                    let stale = launch_product_at(
                        &device,
                        &codes,
                        &scales,
                        &weights,
                        &wscale,
                        k,
                        (0, 0, order(true)),
                    )?;
                    let changed = diff(&stale);
                    ensure!(changed > 0, "stale third panel matched at {rows} rows");
                    println!("CONVROT_STALE_PANEL rows={rows} k={k} n={n} changed={changed}");
                }
            }
        }
        let stages = m_fast_stage(&device.info).context("sm12x M-fast stages missing")?;
        let active = product_residency(&device, ProductKernel::MFastLdsm { stages })?
            .context("sm12x M-fast residency missing")?;
        let (sel_rows, sel_k, sel_n) = if matches!(
            gate_up_products(&device.info, active, [37_717, 0], (5376, 28_672), stages)[0],
            ProductKernel::MFastStriped {
                one_barrier: true,
                stages: 2,
                ..
            }
        ) {
            (37_717usize, 5376usize, 28_672usize)
        } else {
            let k = 1024usize;
            let n = (device.info.l2_bytes / k + 1024).next_multiple_of(256);
            let rows = (16usize..=512)
                .map(|m_tiles| m_tiles * 128)
                .find(|&rows| {
                    matches!(
                        gate_up_products(&device.info, active, [rows, 0], (k, n), stages)[0],
                        ProductKernel::MFastStriped {
                            one_barrier: true,
                            stages: 2,
                            ..
                        }
                    )
                })
                .with_context(|| {
                    format!(
                        "no sm12x one-barrier shape for l2={} sms={}",
                        device.info.l2_bytes, device.info.sms
                    )
                })?;
            (rows, k, n)
        };
        let [selected, tail] = gate_up_product_order(&device, [sel_rows, 0], (sel_k, sel_n))?;
        let ProductKernel::MFastStriped {
            tiles: sel_tiles,
            stripes: sel_stripes,
            one_barrier: true,
            stages: 2,
        } = selected
        else {
            anyhow::bail!("one-barrier gate requires a qualifying sm12x: {selected:?}");
        };
        ensure!(tail == ProductKernel::NFast);
        let (sel_codes, sel_scales, sel_weights, sel_wscale) = fixture(sel_rows, sel_k, sel_n);
        let sel_diff =
            fixture_product_oracle(&sel_codes, &sel_scales, &sel_weights, &sel_wscale, sel_k);
        let sel_out = launch_product_at(
            &device,
            &sel_codes,
            &sel_scales,
            &sel_weights,
            &sel_wscale,
            sel_k,
            (0, 0, selected),
        )?;
        let sel_differ = sel_diff(&sel_out);
        ensure!(
            sel_out.len() == sel_rows * sel_n && sel_differ == 0,
            "selected one-barrier oracle differs in {sel_differ} words"
        );
        println!(
            "CONVROT_SELECTED_ONE_BARRIER l2_bytes={} rows={sel_rows} k={sel_k} n={sel_n} tiles={sel_tiles} stripes={sel_stripes} words={} differ={sel_differ}",
            device.info.l2_bytes,
            sel_out.len()
        );
        let (rows, k, n) = (37_845, 5376, 28_672);
        let ragged = ProductKernel::MFastStriped {
            tiles: 60,
            stripes: 5,
            one_barrier: true,
            stages: 2,
        };
        let limits = crate::backend::cuda::max_grid_dim(&device.ctx)?;
        ragged.check_grid(&device.info.arch, rows, n, limits)?;
        ensure!(
            product_residency(&device, ragged)?.is_some()
                && 60 * 5 > rows.div_ceil(128) as u32
        );
        let (codes, scales, weights, wscale) = fixture(rows, k, n);
        let diff = fixture_product_oracle(&codes, &scales, &weights, &wscale, k);
        let output = launch_product_at(
            &device,
            &codes,
            &scales,
            &weights,
            &wscale,
            k,
            (0, 0, ragged),
        )?;
        let differ = diff(&output);
        ensure!(
            output.len() == rows * n && differ == 0,
            "ragged stripe oracle differs in {differ} words"
        );
        println!(
            "CONVROT_RAGGED_ONE_BARRIER rows={rows} k={k} n={n} tiles=60 stripes=5 words={} differ={differ}",
            output.len()
        );
        Ok(())
    }

    fn check_gate_up_product(device: &Device) -> Result<()> {
        let (rows, k, n) = (1509, 5376, 28672);
        let Some(stages) = m_fast_stage(&device.info) else {
            ensure!(
                gate_up_product_order(device, [rows, 1501], (k, n))?
                    == [
                        n_fast_product(device, rows, (k, n))?,
                        n_fast_product(device, 1501, (k, n))?,
                    ],
                "gate/up M-fast enabled without stage support on {}",
                device.info.arch
            );
            return Ok(());
        };
        let m_fast_kernel = ProductKernel::MFastLdsm { stages };
        let active =
            product_residency(device, m_fast_kernel)?.context("M-fast product residency")?;
        let expected_order = gate_up_products(&device.info, active, [rows, 1501], (k, n), stages);
        ensure!(
            gate_up_product_order(device, [rows, 1501], (k, n))? == expected_order,
            "gate/up M-fast selection mismatch on {}",
            device.info.arch
        );
        let small_tail = gate_up_product_order(device, [39_740, 42], (k, n))?[1];
        ensure!(
            small_tail == n_fast_product(device, 42, (k, n))?
                && !matches!(
                    small_tail,
                    ProductKernel::MFastLdsm { .. } | ProductKernel::MFastStriped { .. }
                ),
            "gate/up M-fast enabled below 2 M tiles: {small_tail:?}"
        );
        let (codes, scales, qweight, wscale) = fixture(rows, k, n);
        let diff = fixture_product_oracle(&codes, &scales, &qweight, &wscale, k);
        for (rows, m_fast) in [(rows, false), (rows, true), (1501, false), (1501, true)] {
            let output = launch_product_at(
                device,
                &codes[..rows * k],
                &scales[..rows],
                &qweight,
                &wscale,
                k,
                (
                    0,
                    0,
                    if m_fast {
                        m_fast_kernel
                    } else {
                        ProductKernel::NFast
                    },
                ),
            )?;
            ensure!(output.len() == rows * n, "convrot gate/up output extent");
            let differing = diff(&output);
            println!(
                "CONVROT_PRODUCT_GATE_UP rows={rows} k={k} n={n} m_fast={m_fast} differ={differing}"
            );
            ensure!(
                differing == 0,
                "convrot gate/up rows={rows} differs in {differing} elements"
            );
        }
        let mut shifted = wscale.clone();
        shifted.rotate_left(1);
        let output = launch_product_at(
            device,
            &codes,
            &scales,
            &qweight,
            &shifted,
            k,
            (0, 0, m_fast_kernel),
        )?;
        ensure!(output.len() == rows * n, "convrot gate/up control extent");
        let differing = diff(&output);
        println!("CONVROT_PRODUCT_GATE_UP_SCALE_COLUMN_SHIFT differ={differing}");
        ensure!(
            differing > 0,
            "shifted gate/up scales matched unshifted output"
        );
        Ok(())
    }

    fn check_product_tail(
        device: &Device,
        (rows, k, n): (usize, usize, usize),
        baseline: ProductKernel,
        product: ProductKernel,
        salt: usize,
    ) -> Result<(usize, usize)> {
        let (mut codes, mut scales, mut weights, wscale) = fixture(rows, k, n);
        weights.rotate_left(k * salt);
        let run = |codes: &[i8], scales: &[f32], order| {
            launch_product_at(device, codes, scales, &weights, &wscale, k, (0, 0, order))
        };
        let reference = run(&codes, &scales, baseline)?;
        let diff = bit_diff(&run(&codes, &scales, product)?, &reference);
        ensure!(
            diff == 0,
            "{product:?} k={k} n={n} differs in {diff} elements"
        );

        let tile = product.tile_dims(&device.info.arch).0 as usize;
        let start = rows / tile * tile;
        let wrong = start - tile;
        codes.copy_within(wrong * k..(wrong + rows - start) * k, start * k);
        scales.copy_within(wrong..wrong + rows - start, start);
        let shifted = run(&codes, &scales, product)?;
        ensure!(bit_diff(&shifted[..start * n], &reference[..start * n]) == 0);
        let moved_rows = shifted[start * n..]
            .chunks_exact(n)
            .zip(reference[start * n..].chunks_exact(n))
            .filter(|(a, b)| a != b)
            .count();
        ensure!(
            moved_rows == rows - start,
            "wrong tail changed {moved_rows} rows"
        );
        ensure!(shifted[start * n..] == reference[wrong * n..(wrong + rows - start) * n]);
        Ok((diff, moved_rows))
    }

    #[cfg(feature = "cuda")]
    fn check_pipelined_short_k(
        device: &Device,
        max_stage: u8,
        mut make_kernel: impl FnMut(u8, usize) -> ProductKernel,
    ) -> Result<()> {
        for stages in 2u8..=max_stage {
            for (rows, k, n) in [
                (85, 64, 500),
                (85, 128, 499),
                (85, 128, 500),
                (85, 192, 500),
                (257, 384, 512),
                (1100, 384, 500),
            ] {
                let kernel = make_kernel(stages, rows);
                let (mut codes, scales, qweight, wscale) = fixture(rows, k, n);
                let reference = launch_product_at(
                    device,
                    &codes,
                    &scales,
                    &qweight,
                    &wscale,
                    k,
                    (0, 0, ProductKernel::NFast),
                )?;
                let cand = launch_product_at(
                    device,
                    &codes,
                    &scales,
                    &qweight,
                    &wscale,
                    k,
                    (0, 0, kernel),
                )?;
                let diff = bit_diff(&cand, &reference);
                ensure!(
                    diff == 0,
                    "{kernel:?} rows={rows} k={k} n={n} differs in {diff} elements"
                );
                if k == 384 {
                    codes[64..128].rotate_left(16);
                    let shifted = launch_product_at(
                        device,
                        &codes,
                        &scales,
                        &qweight,
                        &wscale,
                        k,
                        (0, 0, kernel),
                    )?;
                    let first_row = bit_diff(&shifted[..n], &reference[..n]);
                    let total = bit_diff(&shifted, &reference);
                    ensure!(
                        first_row > 0 && first_row == total,
                        "{kernel:?} wrong K panel control row={first_row} total={total}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a reserved sm >= 75 GPU window; small fixture for compute-sanitizer"]
    fn convrot_n_fast_swizzle_racecheck_small_gpu() -> Result<()> {
        let device = Device::new(0)?;
        if !matches!(
            device.info.arch,
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 75
        ) {
            return Ok(());
        }
        let max_stage = n_fast_swizzle_stage(&device.info, 37_717, (5376, 7168))
            .context("expected swizzled N-fast stage on sm>=75")?;
        check_pipelined_short_k(&device, max_stage, |stages, _| {
            ProductKernel::NFastSwizzled { stages }
        })
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a reserved sm >= 80 GPU window; small fixture for compute-sanitizer"]
    fn convrot_m_fast_racecheck_small_gpu() -> Result<()> {
        let device = Device::new(0)?;
        if !matches!(
            device.info.arch,
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 80
        ) {
            return Ok(());
        }
        let max_stage =
            m_fast_stage(&device.info).context("expected pipelined M-fast stage on sm >= 80")?;
        check_pipelined_short_k(&device, max_stage, |stages, rows| {
            ProductKernel::MFastStriped {
                tiles: 1,
                stripes: u32::try_from(rows.div_ceil(128)).unwrap(),
                one_barrier: false,
                stages,
            }
        })
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a reserved sm >= 75 GPU window"]
    fn convrot_n_fast_swizzle_matches_stored_products() -> Result<()> {
        let device = Device::new(0)?;
        if !matches!(
            device.info.arch,
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 75
        ) {
            return Ok(());
        }
        let max_stage = n_fast_swizzle_stage(&device.info, 37_717, (5376, 7168))
            .context("expected swizzled N-fast stage on sm>=75")?;
        check_pipelined_short_k(&device, max_stage, |stages, _| {
            ProductKernel::NFastSwizzled { stages }
        })?;
        for (role, rows, k, n, salt, baseline) in [
            ("q", 37_717, 5376, 7168, 0, ProductKernel::NFastLdsm),
            ("k", 37_717, 5376, 7168, 1, ProductKernel::NFastLdsm),
            ("v", 37_717, 5376, 7168, 2, ProductKernel::NFastLdsm),
            ("out", 37_717, 7168, 5376, 0, ProductKernel::NFast),
            ("down_chunk", 18_859, 14336, 5376, 0, ProductKernel::NFast),
            ("down", 37_717, 14336, 5376, 0, ProductKernel::NFast),
        ] {
            let product = n_fast_product(&device, rows, (k, n))?;
            ensure!(
                product == ProductKernel::NFastSwizzled { stages: max_stage },
                "{role} selected {product:?} expected stages={max_stage}"
            );
            let (diff, moved) = check_product_tail(&device, (rows, k, n), baseline, product, salt)?;
            println!(
                "CONVROT_N_FAST_SWIZZLE role={role} stages={max_stage} rows={rows} k={k} n={n} differ={diff} wrong_tail_rows={moved}"
            );
        }
        Ok(())
    }

    fn check_gate_up_stripes(device: &Device) -> Result<()> {
        let Some(stages) = m_fast_stage(&device.info) else {
            return Ok(());
        };
        #[cfg(feature = "cuda")]
        if matches!(
            device.info.arch,
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 80
        ) {
            check_pipelined_short_k(device, stages, |s, _| ProductKernel::MFastLdsm {
                stages: s,
            })?;
            check_pipelined_short_k(device, stages, |s, r| ProductKernel::MFastStriped {
                tiles: 1,
                stripes: u32::try_from(r.div_ceil(128)).expect("stripes"),
                one_barrier: false,
                stages: s,
            })?;
        }
        let (rows, k, n) = (37_717, 5376, 28_672);
        let active = product_residency(device, ProductKernel::MFastLdsm { stages })?
            .context("M-fast stripe residency")?;
        let mut expected = gate_up_products(&device.info, active, [rows, 0], (k, n), stages)[0];
        if matches!(
            expected,
            ProductKernel::MFastStriped {
                one_barrier: true,
                ..
            }
        ) {
            expected.qualify_one_barrier(active, product_residency(device, expected)?);
        }
        let [selected, _] = gate_up_product_order(device, [rows, 0], (k, n))?;
        ensure!(
            selected == expected,
            "gate/up stripe selection mismatch on {}: got {selected:?} expected {expected:?}",
            device.info.arch
        );
        let forced = match selected {
            ProductKernel::MFastStriped { .. } => false,
            _ if matches!(&device.info.arch, crate::backend::setup::DeviceArchitecture::Hip(gfx) if gfx.starts_with("gfx11")) => {
                true
            }
            _ => return Ok(()),
        };
        let product = if forced {
            ProductKernel::MFastStriped {
                tiles: 59,
                stripes: 5,
                one_barrier: false,
                stages,
            }
        } else {
            selected
        };
        let ProductKernel::MFastStriped { tiles, stripes, .. } = product else {
            return Ok(());
        };
        if matches!(
            product,
            ProductKernel::MFastStriped {
                one_barrier: true,
                ..
            }
        ) {
            let (codes, scales, weights, wscale) = fixture(rows, k, n);
            let diff = fixture_product_oracle(&codes, &scales, &weights, &wscale, k);
            let baseline = ProductKernel::MFastStriped {
                tiles,
                stripes,
                one_barrier: false,
                stages,
            };
            for order in [baseline, product] {
                let output = launch_product_at(
                    device,
                    &codes,
                    &scales,
                    &weights,
                    &wscale,
                    k,
                    (0, 0, order),
                )?;
                ensure!(
                    output.len() == rows * n && diff(&output) == 0,
                    "production gate/up oracle {order:?}"
                );
            }
        }
        let (diff, moved_rows) =
            check_product_tail(device, (rows, k, n), ProductKernel::NFast, product, 0)?;
        println!(
            "CONVROT_GATE_UP_STRIPES tiles={tiles} stripes={stripes} rows={rows} k={k} n={n} forced={forced} differ={diff} wrong_tail_rows={moved_rows}"
        );
        let tile = product.tile_dims(&device.info.arch).0 as usize;
        let padded_rows = rows + tile;
        let (codes, scales, weights, wscale) = fixture(padded_rows, 64, 257);
        let padded = if forced {
            ProductKernel::MFastStriped {
                tiles: 60,
                stripes: 5,
                one_barrier: false,
                stages,
            }
        } else {
            gate_up_product_order(device, [padded_rows, 0], (k, n))?[0]
        };
        let narrow = |order| {
            launch_product_at(
                device,
                &codes,
                &scales,
                &weights,
                &wscale,
                64,
                (0, 0, order),
            )
        };
        let diff = bit_diff(&narrow(padded)?, &narrow(ProductKernel::NFast)?);
        ensure!(diff == 0, "partial final stripe differs in {diff} elements");
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved GPU window"]
    fn convrot_product_matches_host_int8() -> Result<()> {
        let device = Device::new(0)?;
        check_gate_up_product(&device)?;
        check_gate_up_stripes(&device)?;
        let (rows, k, n) = (1025, 2048, 2047);
        let selected = n_fast_product(&device, rows, (k, n))?;
        ensure!(n_fast_product(&device, 0, (k, n))? == ProductKernel::NFast);
        if matches!(
            device.info.arch,
            crate::backend::setup::DeviceArchitecture::Hip(_)
        ) {
            let wide = ProductKernel::NFastLdsm;
            let eligible = qkv_product_eligible(&device.info, rows, (k, n))
                && product_residency(&device, wide)?.is_some();
            ensure!(selected == if eligible { wide } else { ProductKernel::NFast });
        }
        let (codes, scales, weights, wscale) = fixture(rows, k, n);
        let diff = fixture_product_oracle(&codes, &scales, &weights, &wscale, k);
        let output = launch_product_at(
            &device,
            &codes,
            &scales,
            &weights,
            &wscale,
            k,
            (0, 0, selected),
        )?;
        let differ = diff(&output);
        ensure!(
            output.len() == rows * n && differ == 0,
            "ragged cached product differs in {differ} words"
        );
        println!(
            "CONVROT_CACHED_PRODUCT kernel={} rows={rows} k={k} n={n} words={} differ={differ}",
            selected.symbol_name_for(&device.info.arch),
            output.len()
        );
        let mut products = vec![ProductKernel::NFast, ProductKernel::NFastLdsm];
        if let Some(stages) = m_fast_stage(&device.info) {
            products.push(ProductKernel::MFastLdsm { stages });
        }
        for rows in [17usize, 20, 42] {
            for n in [2usize, 40] {
                let k = 256usize;
                let (codes, scales, qweight, wscale) = fixture(rows, k, n);
                let host = host_product(&codes, &scales, k, &qweight, n, &wscale)?;
                let serial = int8_product(&codes, &scales, k, &qweight, n, &wscale)?;
                let host_diff = bit_diff(&host, &serial);
                ensure!(
                    host_diff == 0,
                    "host product rows={rows} n={n} differ {host_diff}"
                );
                for &product in &products {
                    let got = launch_product_at(
                        &device,
                        &codes,
                        &scales,
                        &qweight,
                        &wscale,
                        k,
                        (0, 0, product),
                    )?;
                    let differ = bit_diff(&got, &host);
                    println!(
                        "CONVROT_PRODUCT kernel={} rows={rows} k={k} n={n} differ={differ}",
                        product.symbol_name_for(&device.info.arch)
                    );
                    ensure!(
                        differ == 0,
                        "convrot product kernel={} rows={rows} n={n} differ {differ}",
                        product.symbol_name_for(&device.info.arch)
                    );
                }
            }
        }
        let rows = 41_770usize;
        let k = 14_336usize;
        let n = 40usize;
        let (codes, scales, qweight, wscale) = fixture(rows, k, n);
        let host = host_product(&codes, &scales, k, &qweight, n, &wscale)?;
        let got = launch_product_at(
            &device,
            &codes,
            &scales,
            &qweight,
            &wscale,
            k,
            (0, 0, ProductKernel::NFast),
        )?;
        let differ = bit_diff(&got, &host);
        println!(
            "CONVROT_PRODUCT rows={rows} k={k} n={n} differ={differ} macs={}",
            rows * k * n
        );
        ensure!(differ == 0, "convrot product production differ {differ}");
        let mut extended = qweight.clone();
        extended.push(0x5a);
        let shifted = launch_product_at(
            &device,
            &codes,
            &scales,
            &extended,
            &wscale,
            k,
            (1, 0, ProductKernel::NFast),
        )?;
        let moved = bit_diff(&shifted, &host);
        println!("CONVROT_PRODUCT_K_OFFSET differ={moved}");
        ensure!(
            moved > 0,
            "one-int8 K offset matched the unshifted host product"
        );
        let scale_shifted = launch_product_at(
            &device,
            &codes,
            &scales,
            &qweight,
            &wscale,
            k,
            (0, 1, ProductKernel::NFast),
        )?;
        let scale_moved = bit_diff(&scale_shifted, &host);
        println!("CONVROT_PRODUCT_SCALE_INDEX differ={scale_moved}");
        ensure!(
            scale_moved > 0,
            "scale index off by one matched the host product"
        );
        Ok(())
    }

