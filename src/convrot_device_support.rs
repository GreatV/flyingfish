    const M1: [i16; 2] = [16484, 16398];

    const M16: [i16; 32] = [
        16484, 16398, -16336, -16045, -16089, -15970, -16076, -16099, -16997, -16278, 16435, 16585,
        -16278, -16477, -16356, 16681, 16678, 16796, 16521, 16572, -16230, -16464, -16395, 16690,
        16435, -16199, -16213, -15994, -16089, -16161, -16219, -16128,
    ];

    fn row(r: usize, i: usize) -> f32 {
        ((((r * 17 + i * 3) % 23) as f64) * 0.05 - 0.4) as f32
    }

    fn code(col: usize, i: usize) -> i8 {
        (((col * 13 + i * 5) % 255) as i16 - 127) as i8
    }

    fn activation(rows: usize, k: usize) -> Vec<f32> {
        (0..rows)
            .flat_map(|r| (0..k).map(move |i| row(r, i)))
            .collect()
    }

    fn weight(n: usize, k: usize) -> Vec<i8> {
        (0..n)
            .flat_map(|col| (0..k).map(move |i| code(col, i)))
            .collect()
    }

    fn wscale_row(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    0.0125f64 as f32
                } else {
                    0.03125f64 as f32
                }
            })
            .collect()
    }

    fn differ(y: &[bf16], expected: &[i16]) -> usize {
        let mismatched = y
            .iter()
            .zip(expected)
            .filter(|(got, want)| got.to_bits() as i16 != **want)
            .count();
        mismatched + y.len().abs_diff(expected.len())
    }

    struct Ran {
        y: Vec<bf16>,
        codes: Vec<i8>,
        scales: Vec<f32>,
    }

    #[derive(Clone, Copy)]
    struct HostLaunch<'a> {
        x: &'a [f32],
        k: usize,
        group: usize,
        qweight: &'a [i8],
        n: usize,
        wscale: &'a [f32],
        keep: bool,
    }

    struct HeldActivation {
        ptr: u64,
        host_bf16: Option<Vec<bf16>>,
        dev_f32: Option<crate::backend::gpu::CudaSlice<f32>>,
        dev_bf16: Option<crate::backend::gpu::CudaSlice<bf16>>,
    }

    impl HeldActivation {
        fn release(self) {
            let HeldActivation {
                host_bf16,
                dev_f32,
                dev_bf16,
                ptr: _,
            } = self;
            drop(host_bf16);
            drop(dev_f32);
            drop(dev_bf16);
        }
    }

    fn upload_activation(
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        x: &[f32],
        rows: usize,
    ) -> Result<HeldActivation> {
        if rows >= TENSOR_CORE_ROWS {
            let values: Vec<bf16> = x.iter().copied().map(bf16::from_f32).collect();
            let slice = stream.clone_htod(&values)?;
            let ptr = slice.device_ptr(stream).0;
            Ok(HeldActivation {
                ptr,
                host_bf16: Some(values),
                dev_f32: None,
                dev_bf16: Some(slice),
            })
        } else {
            let slice = stream.clone_htod(x)?;
            let ptr = slice.device_ptr(stream).0;
            Ok(HeldActivation {
                ptr,
                host_bf16: None,
                dev_f32: Some(slice),
                dev_bf16: None,
            })
        }
    }

    fn launch(
        device: &Device,
        x: &[f32],
        k: usize,
        group: usize,
        qweight: &[i8],
        n: usize,
        wscale: &[f32],
    ) -> Result<Vec<bf16>> {
        Ok(launch_kept(
            device,
            HostLaunch {
                x,
                k,
                group,
                qweight,
                n,
                wscale,
                keep: false,
            },
        )?
        .y)
    }

    fn launch_kept(device: &Device, input: HostLaunch<'_>) -> Result<Ran> {
        let rows = input.x.len() / input.k;
        let rotate = if rows >= TENSOR_CORE_ROWS {
            Some(derive_rotate_plan(device, input.k, input.group, false)?)
        } else {
            None
        };
        launch_kept_opt_plan(device, input, rotate)
    }

    fn launch_kept_plan(device: &Device, input: HostLaunch<'_>, plan: RotatePlan) -> Result<Ran> {
        launch_kept_opt_plan(device, input, Some(plan))
    }

    fn launch_kept_opt_plan(
        device: &Device,
        input: HostLaunch<'_>,
        rotate: Option<RotatePlan>,
    ) -> Result<Ran> {
        let HostLaunch {
            x,
            k,
            group,
            qweight,
            n,
            wscale,
            keep,
        } = input;
        ensure!(
            k > 0 && n > 0 && group > 0 && x.len().is_multiple_of(k),
            "convrot launch shape"
        );
        let rows = x.len() / k;
        let total = rows
            .checked_mul(n)
            .context("convrot launch rows overflow")?;
        ensure!(
            total <= i32::MAX as usize && k <= i32::MAX as usize && group <= i32::MAX as usize,
            "convrot launch extent"
        );
        let stream = &device.stream;
        let held = upload_activation(stream, x, rows)?;
        let weight_d = stream.clone_htod(qweight)?;
        let scale_d = stream.clone_htod(wscale)?;
        let y_d = stream.alloc_zeros::<bf16>(total)?;
        let codes = stream.alloc_zeros::<i8>(rows * k)?;
        let scales = stream.alloc_zeros::<f32>(rows)?;
        let fns = load_convrot(&device.ctx)?;
        launch_device(
            stream,
            &fns,
            &ConvrotArgs {
                x: held.ptr,
                qweight: weight_d.device_ptr(stream).0,
                wscale: scale_d.device_ptr(stream).0,
                y: y_d.device_ptr(stream).0,
                codes: codes.device_ptr(stream).0,
                scales: scales.device_ptr(stream).0,
                rows: i32::try_from(rows)?,
                k: i32::try_from(k)?,
                n: i32::try_from(n)?,
                group: i32::try_from(group)?,
                product: ProductKernel::NFast,
                fuse_silu: false,
                rotate,
            },
        )?;
        stream.synchronize()?;
        held.release();
        let y = stream.clone_dtoh(&y_d)?;
        let (codes, scales) = if keep {
            (stream.clone_dtoh(&codes)?, stream.clone_dtoh(&scales)?)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Ran { y, codes, scales })
    }

    fn emit(line: &str) {
        println!("{line}");
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }

    #[derive(Clone, Copy, Debug)]
    struct F64Distance {
        rotated_max_abs: f64,
        rotated_rmse: f64,
        code_mismatch_count: usize,
        code_mismatch_frac: f64,
        code_max_abs_diff: i32,
        non_tie_code_mismatch: usize,
        scale_max_rel_err: f64,
    }

    #[derive(Clone, Copy, Debug)]
    struct IncumbentBar {
        rotated_max_abs: f64,
        code_mismatch_count: usize,
        code_mismatch_frac: f64,
        scale_max_rel_err: f64,
    }

    impl IncumbentBar {
        const fn max_f64(a: f64, b: f64) -> f64 {
            if a >= b { a } else { b }
        }

        const fn max_with(self, oracle: Self) -> Self {
            Self {
                rotated_max_abs: Self::max_f64(self.rotated_max_abs, oracle.rotated_max_abs),
                code_mismatch_count: if self.code_mismatch_count >= oracle.code_mismatch_count {
                    self.code_mismatch_count
                } else {
                    oracle.code_mismatch_count
                },
                code_mismatch_frac: Self::max_f64(
                    self.code_mismatch_frac,
                    oracle.code_mismatch_frac,
                ),
                scale_max_rel_err: Self::max_f64(self.scale_max_rel_err, oracle.scale_max_rel_err),
            }
        }
    }

    // 2026-11-24 gate correction after first candidate run: bar = max(incumbent_mma, oracle_f32),
    // where oracle_f32 is the exact f64 Kronecker H4/2 definition rounded to f32 RN.
    // Moves only step_k5376 scale_rel (1.045093079238e-7 -> 1.1086593136772697e-7) due to row 24594
    // exact 25-bit halfway tie (-0x1.088357p+0); all other bars stay at incumbent MMA.
    const INCUMBENT_SYNTHETIC_BAR: IncumbentBar = IncumbentBar {
        rotated_max_abs: 0.0,
        code_mismatch_count: 0,
        code_mismatch_frac: 0.0,
        scale_max_rel_err: 4.907_208_338_175e-8,
    }
    .max_with(IncumbentBar {
        rotated_max_abs: 0.0,
        code_mismatch_count: 0,
        code_mismatch_frac: 0.0,
        scale_max_rel_err: 4.907_208_338_175e-8,
    });
    const INCUMBENT_STEP_K5376_BAR: IncumbentBar = IncumbentBar {
        rotated_max_abs: 8.940_696_716_309e-8,
        code_mismatch_count: 195,
        code_mismatch_frac: 195.0 / (37_717.0 * 5_376.0),
        scale_max_rel_err: 1.045_093_079_238e-7,
    }
    .max_with(IncumbentBar {
        rotated_max_abs: 5.960_464_477_539e-8,
        code_mismatch_count: 195,
        code_mismatch_frac: 195.0 / (37_717.0 * 5_376.0),
        scale_max_rel_err: 1.108_659_313_677_269_7e-7,
    });
    const INCUMBENT_STEP_K7168_BAR: IncumbentBar = IncumbentBar {
        rotated_max_abs: 5.215_406_417_847e-7,
        code_mismatch_count: 236,
        code_mismatch_frac: 236.0 / (37_717.0 * 7_168.0),
        scale_max_rel_err: 1.555_275_536_410e-7,
    }
    .max_with(IncumbentBar {
        rotated_max_abs: 2.384_185_791_016e-7,
        code_mismatch_count: 236,
        code_mismatch_frac: 236.0 / (37_717.0 * 7_168.0),
        scale_max_rel_err: 1.156_987_463_809e-7,
    });
    const INCUMBENT_STEP_K14336_BAR: IncumbentBar = IncumbentBar {
        rotated_max_abs: 2.338_886_260_987e-4,
        code_mismatch_count: 691,
        code_mismatch_frac: 691.0 / (37_717.0 * 14_336.0),
        scale_max_rel_err: 2.867_293_573_185e-7,
    }
    .max_with(IncumbentBar {
        rotated_max_abs: 1.454_353_332_520e-5,
        code_mismatch_count: 635,
        code_mismatch_frac: 635.0 / (37_717.0 * 14_336.0),
        scale_max_rel_err: 1.175_828_724_085e-7,
    });
    const INCUMBENT_STEP_K14336_SILU_BAR: IncumbentBar = INCUMBENT_STEP_K14336_BAR;

    fn hadamard_f64_table(group: usize) -> Vec<f64> {
        let mut table = vec![0.0f64; group * group];
        for col in 0..group {
            for r in 0..group {
                let mut sign = 1i32;
                let mut scale = 1.0f64;
                let mut n = group;
                let mut rr = r;
                let mut cc = col;
                while n > 1 {
                    n /= 4;
                    let rb = rr / n;
                    let cb = cc / n;
                    rr %= n;
                    cc %= n;
                    sign *= H4[rb][cb];
                    scale *= 0.5;
                }
                table[col * group + r] = f64::from(sign) * scale;
            }
        }
        table
    }

    fn f64_distance_bf16(
        x_bf16: &[bf16],
        rotated: &[f32],
        codes: &[i8],
        scales: &[f32],
        k: usize,
        group: usize,
        row_period: Option<usize>,
    ) -> Result<F64Distance> {
        ensure!(
            k > 0
                && power_of_four(group)
                && k.is_multiple_of(group)
                && x_bf16.len() == rotated.len()
                && x_bf16.len() == codes.len()
                && x_bf16.len().is_multiple_of(k),
            "convrot f64 distance shape"
        );
        let rows = x_bf16.len() / k;
        ensure!(scales.len() == rows, "convrot f64 distance scales");
        let table = hadamard_f64_table(group);
        let groups = k / group;
        let threads = std::thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(1)
            .clamp(1, 8)
            .min(rows.max(1));

        // When rows are periodic (synthetic fixtures), compute one period of exact f64 rows once.
        let (ref_rot, ref_codes, ref_scales, unique) = if let Some(period) = row_period {
            let unique = rows.min(period);
            let mut rr = vec![0.0f64; unique * k];
            let mut rc = vec![0i8; unique * k];
            let mut rs = vec![0.0f64; unique];
            let mut x_row = vec![0.0f64; k];
            for r in 0..unique {
                for (dst, &v) in x_row.iter_mut().zip(&x_bf16[r * k..(r + 1) * k]) {
                    *dst = f64::from(v.to_f32());
                }
                let out = &mut rr[r * k..(r + 1) * k];
                let mut peak = 0.0f64;
                for g in 0..groups {
                    let base = g * group;
                    for col in 0..group {
                        let mut sum = 0.0f64;
                        let hcol = &table[col * group..(col + 1) * group];
                        for i in 0..group {
                            sum += x_row[base + i] * hcol[i];
                        }
                        out[base + col] = sum;
                        peak = peak.max(sum.abs());
                    }
                }
                let scale = peak.max(1.0e-12) / 127.0;
                rs[r] = scale;
                for i in 0..k {
                    rc[r * k + i] = (out[i] / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            }
            (Some(rr), Some(rc), Some(rs), unique)
        } else {
            (None, None, None, 0)
        };

        let rows_per = rows.div_ceil(threads);
        let mut partials = vec![(0.0f64, 0.0f64, 0usize, 0i32, 0usize, 0.0f64, false); threads];
        std::thread::scope(|scope| {
            let table = table.as_slice();
            let ref_rot = ref_rot.as_deref();
            let ref_codes = ref_codes.as_deref();
            let ref_scales = ref_scales.as_deref();
            for (tid, slot) in partials.iter_mut().enumerate() {
                let start = tid * rows_per;
                let end = (start + rows_per).min(rows);
                if start >= end {
                    continue;
                }
                scope.spawn(move || {
                    let mut x_row = vec![0.0f64; k];
                    let mut out_row = vec![0.0f64; k];
                    let mut max_abs = 0.0f64;
                    let mut sum_sq = 0.0f64;
                    let mut code_mis = 0usize;
                    let mut code_max_diff = 0i32;
                    let mut non_tie = 0usize;
                    let mut scale_rel = 0.0f64;
                    let mut non_finite = false;
                    for r in start..end {
                        let got_rot = &rotated[r * k..(r + 1) * k];
                        let got_codes = &codes[r * k..(r + 1) * k];
                        let got_scale = f64::from(scales[r]);
                        if !got_scale.is_finite() {
                            non_finite = true;
                        }
                        let (want_rot, want_codes_opt, want_scale) = if let (
                            Some(rr),
                            Some(rc),
                            Some(rs),
                        ) =
                            (ref_rot, ref_codes, ref_scales)
                        {
                            let idx = r % unique;
                            (
                                &rr[idx * k..(idx + 1) * k],
                                Some(&rc[idx * k..(idx + 1) * k]),
                                rs[idx],
                            )
                        } else {
                            for (dst, &v) in x_row.iter_mut().zip(&x_bf16[r * k..(r + 1) * k]) {
                                *dst = f64::from(v.to_f32());
                            }
                            let mut peak = 0.0f64;
                            for g in 0..groups {
                                let base = g * group;
                                for col in 0..group {
                                    let mut sum = 0.0f64;
                                    let hcol = &table[col * group..(col + 1) * group];
                                    for i in 0..group {
                                        sum += x_row[base + i] * hcol[i];
                                    }
                                    out_row[base + col] = sum;
                                    peak = peak.max(sum.abs());
                                }
                            }
                            (out_row.as_slice(), None, peak.max(1.0e-12) / 127.0)
                        };
                        let srel = (got_scale - want_scale).abs() / want_scale;
                        if srel > scale_rel {
                            scale_rel = srel;
                        }
                        for i in 0..k {
                            let actual = got_rot[i];
                            if !actual.is_finite() {
                                non_finite = true;
                            }
                            let err = (f64::from(actual) - want_rot[i]).abs();
                            if err > max_abs {
                                max_abs = err;
                            }
                            sum_sq += err * err;
                            let scaled = want_rot[i] / want_scale;
                            let want_q = want_codes_opt.map_or_else(
                                || scaled.round_ties_even().clamp(-127.0, 127.0) as i8,
                                |rc| rc[i],
                            );
                            if got_codes[i] != want_q {
                                code_mis += 1;
                                let d = (i32::from(got_codes[i]) - i32::from(want_q)).abs();
                                if d > code_max_diff {
                                    code_max_diff = d;
                                }
                                let tie_margin = (scaled - (scaled.floor() + 0.5)).abs();
                                if d > 1 || tie_margin > 1.0e-4 {
                                    non_tie += 1;
                                }
                            }
                        }
                    }
                    *slot = (
                        max_abs,
                        sum_sq,
                        code_mis,
                        code_max_diff,
                        non_tie,
                        scale_rel,
                        non_finite,
                    );
                });
            }
        });
        let mut rotated_max_abs = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut code_mismatch_count = 0usize;
        let mut code_max_abs_diff = 0i32;
        let mut non_tie_code_mismatch = 0usize;
        let mut scale_max_rel_err = 0.0f64;
        for (ma, sq, cm, cd, nt, sr, nf) in partials {
            ensure!(!nf, "non-finite convrot rotated or scale value");
            rotated_max_abs = rotated_max_abs.max(ma);
            sum_sq += sq;
            code_mismatch_count += cm;
            code_max_abs_diff = code_max_abs_diff.max(cd);
            non_tie_code_mismatch += nt;
            scale_max_rel_err = scale_max_rel_err.max(sr);
        }
        let total = (rows * k) as f64;
        Ok(F64Distance {
            rotated_max_abs,
            rotated_rmse: (sum_sq / total).sqrt(),
            code_mismatch_count,
            code_mismatch_frac: code_mismatch_count as f64 / total,
            code_max_abs_diff,
            non_tie_code_mismatch,
            scale_max_rel_err,
        })
    }

    fn launch_fwht_probe(
        device: &Device,
        x_ptr: u64,
        (rows, k, group): (usize, usize, usize),
        fuse_silu: bool,
        mutant: i32,
    ) -> Result<(Vec<f32>, Vec<i8>, Vec<f32>)> {
        use crate::backend::gpu::{LaunchConfig, PushKernelArg};
        let stream = &device.stream;
        let fns = load_convrot(&device.ctx)?;
        let rotated_d = stream.alloc_zeros::<f32>(rows * k)?;
        let codes_d = stream.alloc_zeros::<i8>(rows * k)?;
        let scales_d = stream.alloc_zeros::<f32>(rows)?;
        let rows_i = i32::try_from(rows)?;
        let k_i = i32::try_from(k)?;
        let group_i = i32::try_from(group)?;
        let (function, threads, smem) = if group <= 256 {
            let chunks = k.div_ceil(256);
            let warps = chunks.div_ceil(4).clamp(1, 32);
            (
                &fns.fwht_probe[usize::from(fuse_silu)],
                u32::try_from(warps * 32)?,
                0u32,
            )
        } else {
            ensure!(!fuse_silu, "smem probe only tests non-silu");
            let need = u32::try_from(k * 4)?;
            (&fns.fwht_probe[2], 256u32, need)
        };
        unsafe {
            stream
                .launch_builder(function)
                .arg(&x_ptr)
                .arg(&rotated_d.device_ptr(stream).0)
                .arg(&codes_d.device_ptr(stream).0)
                .arg(&scales_d.device_ptr(stream).0)
                .arg(&rows_i)
                .arg(&k_i)
                .arg(&group_i)
                .arg(&mutant)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: smem,
                })?;
        }
        stream.synchronize()?;
        Ok((
            stream.clone_dtoh(&rotated_d)?,
            stream.clone_dtoh(&codes_d)?,
            stream.clone_dtoh(&scales_d)?,
        ))
    }

    fn check_within_bar(label: &str, dist: F64Distance, bar: IncumbentBar) -> Result<()> {
        emit(&format!(
            "CONVROT_FWHT_F64 label={label} rot_max={:.3e} (bar={:.3e}) rot_rmse={:.3e} codes={}/frac={:.3e} (bar={}/{:.3e}) max_cdiff={} non_tie={} scale_rel={:.3e} (bar={:.3e})",
            dist.rotated_max_abs,
            bar.rotated_max_abs,
            dist.rotated_rmse,
            dist.code_mismatch_count,
            dist.code_mismatch_frac,
            bar.code_mismatch_count,
            bar.code_mismatch_frac,
            dist.code_max_abs_diff,
            dist.non_tie_code_mismatch,
            dist.scale_max_rel_err,
            bar.scale_max_rel_err,
        ));
        ensure!(
            dist.rotated_max_abs <= bar.rotated_max_abs
                && dist.code_max_abs_diff <= 1
                && dist.non_tie_code_mismatch == 0
                && dist.code_mismatch_count <= bar.code_mismatch_count
                && dist.code_mismatch_frac <= bar.code_mismatch_frac
                && dist.scale_max_rel_err <= bar.scale_max_rel_err,
            "CONVROT_FWHT_F64 {label} exceeded incumbent bar: got {dist:?} vs {bar:?}"
        );
        Ok(())
    }

    fn check_planted_mutants(
        device: &Device,
        x_bf16: &[bf16],
        (rows, k, group): (usize, usize, usize),
        bar: IncumbentBar,
    ) -> Result<()> {
        let x_d = device.stream.clone_htod(x_bf16)?;
        let x_ptr = x_d.device_ptr(&device.stream).0;
        for (mutant, kind) in [(1i32, "stage_omitted"), (2i32, "sign_flipped")] {
            let (rot, codes, scales) =
                launch_fwht_probe(device, x_ptr, (rows, k, group), false, mutant)?;
            let dist = f64_distance_bf16(x_bf16, &rot, &codes, &scales, k, group, Some(23))?;
            emit(&format!(
                "CONVROT_FWHT_MUTANT kind={kind} group={group} rot_max={:.3e} codes={} non_tie={} scale_rel={:.3e}",
                dist.rotated_max_abs,
                dist.code_mismatch_count,
                dist.non_tie_code_mismatch,
                dist.scale_max_rel_err
            ));
            ensure!(
                dist.rotated_max_abs > bar.rotated_max_abs.max(1.0e-3)
                    && dist.code_mismatch_count > bar.code_mismatch_count,
                "planted mutant {kind} group={group} did not fail the gate"
            );
        }
        Ok(())
    }

    fn check_fwht_shape(
        device: &Device,
        (rows, k, n, group): (usize, usize, usize, usize),
        bar: IncumbentBar,
    ) -> Result<()> {
        let x = activation(rows, k);
        let qweight = weight(n, k);
        let wscale = wscale_row(n);
        let ran = launch_kept(
            device,
            HostLaunch {
                x: &x,
                k,
                group,
                qweight: &qweight,
                n,
                wscale: &wscale,
                keep: true,
            },
        )?;
        let host = host_product(&ran.codes, &ran.scales, k, &qweight, n, &wscale)?;
        let prod_diff = bit_diff(&ran.y, &host);
        ensure!(
            prod_diff == 0,
            "convrot product rows={rows} k={k} n={n} group={group} differ {prod_diff}"
        );
        let x_bf16: Vec<bf16> = x.iter().copied().map(bf16::from_f32).collect();
        let x_d = device.stream.clone_htod(&x_bf16)?;
        let (rot, p_codes, p_scales) = launch_fwht_probe(
            device,
            x_d.device_ptr(&device.stream).0,
            (rows, k, group),
            false,
            0,
        )?;
        ensure!(
            count_i8(&ran.codes, &p_codes) == 0 && count_f32(&ran.scales, &p_scales) == 0,
            "production FWHT diverged from mutant=0 probe rows={rows} k={k} group={group}"
        );
        let dist = f64_distance_bf16(&x_bf16, &rot, &ran.codes, &ran.scales, k, group, Some(23))?;
        check_within_bar(&format!("syn_m{rows}_k{k}_g{group}"), dist, bar)?;
        Ok(())
    }

    fn load_bf16_file(path: &std::path::Path, expected_elems: usize) -> Result<Vec<bf16>> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let (chunks, rest) = bytes.as_chunks::<2>();
        ensure!(
            rest.is_empty() && chunks.len() == expected_elems,
            "{} len {} != expected {}",
            path.display(),
            bytes.len(),
            expected_elems * 2
        );
        Ok(chunks
            .iter()
            .map(|b| bf16::from_bits(u16::from_le_bytes(*b)))
            .collect())
    }

    fn check_real_step_inputs(device: &Device, dir: &std::path::Path) -> Result<()> {
        let stream = &device.stream;
        let fns = load_convrot(&device.ctx)?;
        let rows = 37_717usize;
        let group = 256usize;
        let x_k14336_ref = load_bf16_file(&dir.join("x_k14336.bf16"), rows * 14_336)?;
        let cases = [
            (
                "step_k5376",
                "x_k5376.bf16",
                5376usize,
                false,
                INCUMBENT_STEP_K5376_BAR,
            ),
            (
                "step_k7168",
                "x_k7168.bf16",
                7168usize,
                false,
                INCUMBENT_STEP_K7168_BAR,
            ),
            (
                "step_k14336",
                "x_k14336.bf16",
                14336usize,
                false,
                INCUMBENT_STEP_K14336_BAR,
            ),
            (
                "step_k14336_silu",
                "gu_k14336.bf16",
                14336usize,
                true,
                INCUMBENT_STEP_K14336_SILU_BAR,
            ),
        ];
        for (label, file, k, fuse_silu, bar) in cases {
            let cols = k * (1 + usize::from(fuse_silu));
            let x_raw = load_bf16_file(&dir.join(file), rows * cols)?;
            let x_d = stream.clone_htod(&x_raw)?;
            let x_ptr = x_d.device_ptr(stream).0;
            let plan = derive_rotate_plan(device, k, group, fuse_silu)?;
            let codes_d = stream.alloc_zeros::<i8>(rows * k)?;
            let scales_d = stream.alloc_zeros::<f32>(rows)?;
            launch_rotate_quant(
                stream,
                &fns,
                &ConvrotArgs {
                    x: x_ptr,
                    qweight: 0,
                    wscale: 0,
                    y: 0,
                    codes: codes_d.device_ptr(stream).0,
                    scales: scales_d.device_ptr(stream).0,
                    rows: i32::try_from(rows)?,
                    k: i32::try_from(k)?,
                    n: 0,
                    group: i32::try_from(group)?,
                    product: ProductKernel::NFast,
                    fuse_silu,
                    rotate: Some(plan),
                },
            )?;
            stream.synchronize()?;
            let prod_codes = stream.clone_dtoh(&codes_d)?;
            let prod_scales = stream.clone_dtoh(&scales_d)?;
            let (rot, p_codes, p_scales) =
                launch_fwht_probe(device, x_ptr, (rows, k, group), fuse_silu, 0)?;
            ensure!(
                count_i8(&prod_codes, &p_codes) == 0 && count_f32(&prod_scales, &p_scales) == 0,
                "production FWHT diverged from probe on {label}"
            );
            let ref_in = if fuse_silu { &x_k14336_ref } else { &x_raw };
            let dist = f64_distance_bf16(ref_in, &rot, &prod_codes, &prod_scales, k, group, None)?;
            check_within_bar(label, dist, bar)?;
        }
        Ok(())
    }

