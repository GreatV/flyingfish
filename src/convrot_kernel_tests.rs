    #[test]
    #[ignore = "requires a reserved GPU window"]
    fn convrot_kernel_matches_the_definition() -> Result<()> {
        let device = Device::new(0)?;
        let group = 256usize;
        // Below 17 rows: convrot_linear stays bit-exact to the embedded definition.
        for (rows, expected) in [(1usize, &M1[..]), (16usize, &M16[..])] {
            let x = activation(rows, 256);
            let qweight = weight(2, 256);
            let wscale = wscale_row(2);
            let y = launch(&device, &x, 256, group, &qweight, 2, &wscale)?;
            let mismatched = differ(&y, expected);
            ensure!(
                mismatched == 0,
                "convrot M={rows} differing bits {mismatched}"
            );
        }
        for (rows, k, n, g) in [
            (17usize, 256usize, 2usize, 256usize),
            (20, 256, 2, 256),
            (256, 256, 2, 256),
            (17, 5376, 7168, 256),
            (17, 7168, 5376, 256),
            (17, 14336, 5376, 256),
            (20, 5376, 40, 256),
            (42, 5376, 40, 256),
            (20, 7168, 40, 1024),
        ] {
            check_fwht_shape(&device, (rows, k, n, g), INCUMBENT_SYNTHETIC_BAR)?;
        }
        // Production-scale synthetic row count + negative column-swap control.
        {
            let (rows, k, n) = (41_770usize, 5376usize, 40usize);
            let x = activation(rows, k);
            let qweight = weight(n, k);
            let wscale = wscale_row(n);
            let ran = launch_kept(
                &device,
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
            ensure!(
                bit_diff(&ran.y, &host) == 0,
                "production synthetic product diff"
            );
            let mut swapped = x;
            swapped.swap(0, 16);
            let mutant = launch(&device, &swapped, k, group, &qweight, n, &wscale)?;
            let mut_diff = bit_diff(&mutant, &ran.y);
            emit(&format!("CONVROT_FWHT_SWAP_MUTANT differ={mut_diff}"));
            ensure!(mut_diff > 0, "column swap reproduced the device product");
        }
        // Planted mutants (stage omitted & sign flipped) on both REG (group=256) and SMEM (group=1024).
        let x256: Vec<bf16> = activation(17, 256)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        check_planted_mutants(&device, &x256, (17, 256, 256), INCUMBENT_SYNTHETIC_BAR)?;
        let x1024: Vec<bf16> = activation(20, 7168)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        check_planted_mutants(&device, &x1024, (20, 7168, 1024), INCUMBENT_SYNTHETIC_BAR)?;

        // Doubled wscale and omitted-rotation negative controls.
        let (rows, k, n) = (17usize, 256usize, 2usize);
        let x = activation(rows, k);
        let qweight = weight(n, k);
        let wscale = wscale_row(n);
        let y = launch(&device, &x, k, group, &qweight, n, &wscale)?;
        let mut shifted = wscale.clone();
        shifted[0] *= 2.0;
        let scale_off = launch(&device, &x, k, group, &qweight, n, &shifted)?;
        ensure!(
            bit_diff(&scale_off, &y) > 0,
            "doubled wscale reproduced output"
        );
        let omitted = linear_omitting_rotation(&x, k, &qweight, n, &wscale)?;
        ensure!(
            bit_diff(&omitted, &y) > 0,
            "omitting rotation reproduced output"
        );

        // Real-step production-scale [37717, K] tensors for K in {5376, 7168, 14336} + fused SiLU.
        if let Ok(dir) = std::env::var("FF_HYPERFLOW_CONVROT_STEP_INPUTS") {
            check_real_step_inputs(&device, std::path::Path::new(&dir))?;
        }
        Ok(())
    }

    fn count_i8(got: &[i8], expected: &[i8]) -> usize {
        got.iter().zip(expected).filter(|(a, b)| a != b).count()
            + got.len().abs_diff(expected.len())
    }

    fn count_f32(got: &[f32], expected: &[f32]) -> usize {
        got.iter()
            .zip(expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
            + got.len().abs_diff(expected.len())
    }

    fn check_rotation_bits(
        base: &Ran,
        other: &Ran,
        (rows, k, n): (usize, usize, usize),
        label: &str,
    ) -> Result<()> {
        let codes = count_i8(&base.codes, &other.codes);
        let scales = count_f32(&base.scales, &other.scales);
        let y = bit_diff(&base.y, &other.y);
        println!(
            "CONVROT_FWHT_PARITY label={label} rows={rows} k={k} n={n} codes={codes} scales={scales} y={y}"
        );
        ensure!(
            codes == 0 && scales == 0 && y == 0,
            "ConvRot FWHT {label} differs rows={rows} k={k} codes={codes} scales={scales} y={y}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved GPU window"]
    fn convrot_fwht_variants_and_smem_agree() -> Result<()> {
        let device = Device::new(0)?;
        for (rows, k, n, group) in [
            (17usize, 256usize, 40usize, 256usize),
            (17, 256, 40, 64),
            (1501, 5376, 40, 256),
            (37_717, 5376, 40, 256),
            (37_717, 7168, 40, 256),
            (1501, 14_336, 40, 256),
        ] {
            let x = activation(rows, k);
            let qweight = weight(n, k);
            let wscale = wscale_row(n);
            let input = HostLaunch {
                x: &x,
                k,
                group,
                qweight: &qweight,
                n,
                wscale: &wscale,
                keep: true,
            };
            let derived = derive_rotate_plan(&device, k, group, false)?;
            let base = launch_kept_plan(&device, input, derived)?;
            let chunks = k.div_ceil(256);
            for chunks_per_warp in [1u8, 2, 4] {
                let warps = chunks.div_ceil(usize::from(chunks_per_warp));
                if warps > 32 {
                    continue;
                }
                let plan = RotatePlan::Register {
                    chunks_per_warp,
                    threads: u32::try_from(warps * 32)?,
                };
                if plan == derived {
                    continue;
                }
                let alt = launch_kept_plan(&device, input, plan)?;
                check_rotation_bits(
                    &base,
                    &alt,
                    (rows, k, n),
                    &format!("reg_c{chunks_per_warp}"),
                )?;
            }
            let smem_need = u32::try_from(k * 4)?;
            if smem_need <= fwht_max_dynamic_smem(device.info.optin_shared_bytes)? {
                let smem_plan = RotatePlan::Shared {
                    threads: 256,
                    smem_bytes: smem_need,
                };
                let alt = launch_kept_plan(&device, input, smem_plan)?;
                check_rotation_bits(&base, &alt, (rows, k, n), "smem")?;
            }
        }
        ensure!(
            derive_rotate_plan(&device, 5376, 128, false).is_err(),
            "derive_rotate_plan accepted non-power-of-4 group 128"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved GPU window"]
    fn convrot_silu_matches_separate_activation() -> Result<()> {
        use crate::backend::gpu::PushKernelArg;

        let device = Device::new(0)?;
        let stream = &device.stream;
        let fns = load_convrot(&device.ctx)?;
        let silu =
            crate::backend::cuda::cubin::module(&device.ctx, "act")?.load_function("silu_mul")?;
        let large_fused = device.ctx.mem_get_info()?.1 >= 32 << 30;
        let (k, n, group) = (14336usize, 5376usize, 256usize);
        let plan_plain = derive_rotate_plan(&device, k, group, false)?;
        let plan_silu = derive_rotate_plan(&device, k, group, true)?;
        let weight = stream.clone_htod(&salted_weight(n, k, 0))?;
        let scale = stream.clone_htod(&salted_wscale(n, 0))?;

        for rows in [17usize, 1509, 1501]
            .into_iter()
            .chain(large_fused.then_some(37_717))
        {
            let mut gu = vec![bf16::ZERO; rows * 2 * k];
            for (row, pair) in gu.chunks_exact_mut(2 * k).enumerate() {
                let (lower, upper) = pair.split_at_mut(k);
                for col in 0..k {
                    lower[col] = bf16::from_f32(((row * 13 + col * 71) % 251) as f32 / 32.0 - 4.0);
                    upper[col] = bf16::from_f32(((row * 37 + col * 41) % 127) as f32 / 16.0 - 4.0);
                }
            }
            let control = (rows - 1) * k + k - group;
            if rows == 1501 {
                let last = &mut gu[(rows - 1) * 2 * k..];
                last[k - group..k].fill(bf16::ZERO);
                last[2 * k - group..].fill(bf16::ZERO);
                last[k - group] = bf16::from_f32(3.25);
                last[2 * k - group] = bf16::from_f32(0.75);
            }

            let input = stream.clone_htod(&gu)?;
            let mut gated = stream.alloc_zeros::<bf16>(rows * k)?;
            let (gup, gap) = (input.device_ptr(stream).0, gated.device_ptr(stream).0);
            let cfg = crate::backend::cuda::ops::silu_mul_grid(rows, k, gup, gap)?;
            let rows_i = i32::try_from(rows)?;
            let k_i = i32::try_from(k)?;
            unsafe {
                stream
                    .launch_builder(&silu)
                    .arg(&gup)
                    .arg(&gap)
                    .arg(&rows_i)
                    .arg(&k_i)
                    .arg(&3i32)
                    .launch(cfg)?;
            }

            let run = |x, fuse_silu, plan| -> Result<Ran> {
                let codes = stream.alloc_zeros::<i8>((rows + 1) * k)?;
                let scales = stream.alloc_zeros::<f32>(rows + 1)?;
                let y = stream.alloc_zeros::<bf16>((rows + 1) * n)?;
                launch_device(
                    stream,
                    &fns,
                    &ConvrotArgs {
                        x,
                        qweight: weight.device_ptr(stream).0,
                        wscale: scale.device_ptr(stream).0,
                        y: y.device_ptr(stream).0,
                        codes: codes.device_ptr(stream).0,
                        scales: scales.device_ptr(stream).0,
                        rows: rows_i,
                        k: k_i,
                        n: i32::try_from(n)?,
                        group: i32::try_from(group)?,
                        product: ProductKernel::NFast,
                        fuse_silu,
                        rotate: Some(plan),
                    },
                )?;
                stream.synchronize()?;
                let ran = Ran {
                    y: stream.clone_dtoh(&y)?,
                    codes: stream.clone_dtoh(&codes)?,
                    scales: stream.clone_dtoh(&scales)?,
                };
                ensure!(
                    ran.codes[rows * k..].iter().all(|&v| v == 0)
                        && ran.scales[rows].to_bits() == 0
                        && ran.y[rows * n..].iter().all(|v| v.to_bits() == 0),
                    "ConvRot SiLU tail guard rows={rows} fused={fuse_silu}"
                );
                Ok(ran)
            };

            let separate = run(gap, false, plan_plain)?;
            let fused = run(gup, true, plan_silu)?;
            let codes = count_i8(&separate.codes, &fused.codes);
            let scales = count_f32(&separate.scales, &fused.scales);
            let y = bit_diff(&separate.y, &fused.y);
            println!("CONVROT_SILU rows={rows} k={k} n={n} codes={codes} scales={scales} y={y}");
            ensure!(
                codes == 0 && scales == 0 && y == 0,
                "fused SiLU rows={rows} differs"
            );

            if rows == 1501 {
                let actual = stream.clone_dtoh(&gated.slice(control..control + 1))?;
                ensure!(
                    actual == [bf16::from_f32(1.6484375)],
                    "SiLU control two-round value"
                );
                let (sep_rot, sep_p_codes, sep_p_scales) =
                    launch_fwht_probe(&device, gap, (rows, k, group), false, 0)?;
                ensure!(
                    count_i8(&separate.codes[..rows * k], &sep_p_codes) == 0
                        && count_f32(&separate.scales[..rows], &sep_p_scales) == 0,
                    "SiLU control probe diverged from production"
                );
                stream.memcpy_htod(
                    &[bf16::from_f32(1.65625)],
                    &mut gated.slice_mut(control..control + 1),
                )?;
                let (mut_rot, _, _) = launch_fwht_probe(&device, gap, (rows, k, group), false, 0)?;
                let differing = count_f32(&sep_rot, &mut_rot);
                let target = control..control + group;
                let inside = count_f32(&sep_rot[target.clone()], &mut_rot[target]);
                println!(
                    "CONVROT_SILU_ROUND_CONTROL rows={rows} differ={differing} inside={inside}"
                );
                ensure!(
                    differing == group && inside == group,
                    "one-round SiLU control escaped selected group"
                );
            }
        }
        Ok(())
    }

    fn salted_weight(n: usize, k: usize, salt: usize) -> Vec<i8> {
        (0..n)
            .flat_map(|col| (0..k).map(move |i| code(col + salt * n, i)))
            .collect()
    }

    fn salted_wscale(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|col| ((col + salt) % 5 + 1) as f32 * 1.0e-2)
            .collect()
    }

    fn per_product(
        device: &Device,
        fns: &ConvrotFns,
        x: &[f32],
        k: usize,
        group: usize,
        qweight: &[i8],
        wscale: &[f32],
    ) -> Result<(Vec<i8>, Vec<f32>, Vec<bf16>)> {
        let n = wscale.len();
        let rows = x.len() / k;
        let stream = &device.stream;
        let held = upload_activation(stream, x, rows)?;
        let weight_d = stream.clone_htod(qweight)?;
        let scale_d = stream.clone_htod(wscale)?;
        let y_d = stream.alloc_zeros::<bf16>(rows * n)?;
        let codes = stream.alloc_zeros::<i8>(rows * k)?;
        let scales = stream.alloc_zeros::<f32>(rows)?;
        let rotate = if rows >= TENSOR_CORE_ROWS {
            Some(derive_rotate_plan(device, k, group, false)?)
        } else {
            None
        };
        launch_device(
            stream,
            fns,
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
        Ok((
            stream.clone_dtoh(&codes)?,
            stream.clone_dtoh(&scales)?,
            stream.clone_dtoh(&y_d)?,
        ))
    }

    fn check_shared(
        device: &Device,
        fns: &ConvrotFns,
        rows: usize,
        k: usize,
        n: usize,
        product: ProductKernel,
        mutant: bool,
    ) -> Result<()> {
        let group = 256usize;
        let x = activation(rows, k);
        let stream = &device.stream;
        let held = upload_activation(stream, &x, rows)?;
        let codes_d = stream.alloc_zeros::<i8>(rows * k)?;
        let scales_d = stream.alloc_zeros::<f32>(rows)?;
        let rotate = derive_rotate_plan(device, k, group, false)?;
        launch_rotate_quant(
            stream,
            fns,
            &ConvrotArgs {
                x: held.ptr,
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
                fuse_silu: false,
                rotate: Some(rotate),
            },
        )?;
        stream.synchronize()?;
        held.release();
        let shared_codes: Vec<i8> = stream.clone_dtoh(&codes_d)?;
        let shared_scales: Vec<f32> = stream.clone_dtoh(&scales_d)?;
        let mut codes_differ = 0usize;
        let mut scales_differ = 0usize;
        let mut product_differ = [0usize; 3];
        let mut kept_y = None;
        let mut kept_weight = None;
        let mut kept_wscale = None;
        for (salt, differ) in product_differ.iter_mut().enumerate() {
            let qweight = salted_weight(n, k, salt);
            let wscale = salted_wscale(n, salt);
            let (codes, scales, y) = per_product(device, fns, &x, k, group, &qweight, &wscale)?;
            codes_differ += count_i8(&shared_codes, &codes);
            scales_differ += count_f32(&shared_scales, &scales);
            let weight_d = stream.clone_htod(&qweight)?;
            let wscale_d = stream.clone_htod(&wscale)?;
            let y_d = stream.alloc_zeros::<bf16>(rows * n)?;
            launch_product(
                stream,
                fns,
                &ConvrotArgs {
                    x: 0,
                    qweight: weight_d.device_ptr(stream).0,
                    wscale: wscale_d.device_ptr(stream).0,
                    y: y_d.device_ptr(stream).0,
                    codes: codes_d.device_ptr(stream).0,
                    scales: scales_d.device_ptr(stream).0,
                    rows: i32::try_from(rows)?,
                    k: i32::try_from(k)?,
                    n: i32::try_from(n)?,
                    group: i32::try_from(group)?,
                    product,
                    fuse_silu: false,
                    rotate: None,
                },
            )?;
            stream.synchronize()?;
            let shared_y: Vec<bf16> = stream.clone_dtoh(&y_d)?;
            *differ = bit_diff(&shared_y, &y);
            if mutant && salt == 0 {
                kept_y = Some(shared_y);
                kept_weight = Some(qweight);
                kept_wscale = Some(wscale);
            }
        }
        println!(
            "CONVROT_SHARED rows={rows} k={k} n={n} codes={codes_differ} scales={scales_differ} y0={} y1={} y2={}",
            product_differ[0], product_differ[1], product_differ[2]
        );
        ensure!(
            codes_differ == 0,
            "shared codes rows={rows} differ {codes_differ}"
        );
        ensure!(
            scales_differ == 0,
            "shared scales rows={rows} differ {scales_differ}"
        );
        ensure!(
            product_differ == [0, 0, 0],
            "shared products rows={rows} differ {product_differ:?}"
        );
        if !mutant {
            return Ok(());
        }
        let kept_y = kept_y.context("shared product")?;
        let kept_weight = kept_weight.context("shared weight")?;
        let kept_wscale = kept_wscale.context("shared wscale")?;
        let mut wrong = shared_codes;
        let packed = matches!(product, ProductKernel::NFastLdsm);
        if packed {
            wrong[..32].rotate_left(16);
        } else {
            wrong[0] = if wrong[0] < 0 { 127 } else { -127 };
        }
        let shifted = launch_product_at(
            device,
            &wrong,
            &shared_scales,
            &kept_weight,
            &kept_wscale,
            k,
            (0, 0, product),
        )?;
        let moved = bit_diff(&shifted, &kept_y);
        if packed {
            let row = bit_diff(&shifted[..n], &kept_y[..n]);
            println!("CONVROT_SHARED_LDSM_K_HALF_CONTROL differ={moved} first_row={row}");
            ensure!(
                moved > 0 && moved == row,
                "QKV K-half control must change only the first output row"
            );
        } else {
            println!("CONVROT_SHARED_MUTANT differ={moved}");
            ensure!(moved > 0, "one changed shared code matched the product");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved GPU window"]
    fn convrot_shared_quant_matches_per_product() -> Result<()> {
        let device = Device::new(0)?;
        let fns = load_convrot(&device.ctx)?;
        let k = 5_376usize;
        let n = 7_168usize;
        let expected_qkv = if let Some(stages) = n_fast_swizzle_stage(&device.info, 37_717, (k, n))
        {
            ProductKernel::NFastSwizzled { stages }
        } else if qkv_product_eligible(&device.info, 37_717, (k, n))
            && product_residency(&device, ProductKernel::NFastLdsm)?.is_some()
        {
            ProductKernel::NFastLdsm
        } else {
            ProductKernel::NFast
        };
        ensure!(
            n_fast_product(&device, 37_717, (k, n))? == expected_qkv,
            "QKV product selection mismatch on {}",
            device.info.arch
        );
        for rows in [17usize, 20, 42] {
            check_shared(&device, &fns, rows, k, n, ProductKernel::NFast, false)?;
        }
        check_shared(&device, &fns, 42, k, n, ProductKernel::NFastLdsm, false)?;
        check_shared(&device, &fns, 41_770, k, n, ProductKernel::NFast, true)?;
        check_shared(&device, &fns, 37_717, k, n, ProductKernel::NFastLdsm, true)?;
        if matches!(expected_qkv, ProductKernel::NFastSwizzled { .. }) {
            check_shared(&device, &fns, 37_717, k, n, expected_qkv, true)?;
        }
        Ok(())
    }
