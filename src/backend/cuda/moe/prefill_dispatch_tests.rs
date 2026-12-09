#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn moe_prefill_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    match std::env::var("FF_MOE_CHILD").as_deref() {
        Ok(
            mode @ ("stale" | "slot-generation" | "slot-valid" | "wave-count" | "compact-capacity"),
        ) => {
            return prefill_guard_child(mode);
        }
        Ok("dup") => return duplicate_ids_child(),
        Ok("oobpos") => return pos_of_oob_child(),
        Ok("k5c") => return k5c_seam_child(),
        _ => {}
    }
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let mut defects: Vec<String> = Vec::new();
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    // The 16384-row arm slices the same fixture, so its weights are the ones
    // every smaller-rows arm already scores against.
    let fx = reference::fixture(MoeDims::minicpm47(16384), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let gu_buf: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn_buf: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _g1) = gu_buf.device_ptr(s);
    let (dn_ptr, _g2) = dn_buf.device_ptr(s);
    let gu_stride = (2 * inter * hidden * 2) as u64;
    let dn_stride = (hidden * inter * 2) as u64;
    let main_gu: Vec<u64> = (0..experts)
        .map(|e| gu_ptr + e as u64 * gu_stride)
        .collect();
    let main_dn: Vec<u64> = (0..experts)
        .map(|e| dn_ptr + e as u64 * dn_stride)
        .collect();
    let main_slots = device_slots(
        s,
        main_gu.clone(),
        main_dn.clone(),
        vec![1u32; experts],
        vec![1u64; experts],
    )?;
    let scratch_bytes = prefill_scratch_bytes(16384, 16384, top_k, experts, hidden, inter, None)?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    let case = GpuCase {
        s,
        ops: &ops,
        fx: &fx,
        scratch: &scratch,
        shared: &shared,
        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
    };
    let flint_ops = PrefillOps::new_with_boundaries(
        &d.ctx,
        s,
        crate::model_spec::ExpertFormat::Bf16,
        crate::model_spec::SwigluRounding::Once,
        crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
    )?;
    let flint_scratch_bytes = prefill_scratch_bytes_mixed_with_boundary(
        512,
        512,
        top_k,
        experts,
        hidden,
        (inter, fx.dims.shared_inter),
        (
            None,
            crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
        ),
    )?;
    let flint_scratch_buf: CudaSlice<u8> = s.alloc_zeros(flint_scratch_bytes as usize)?;
    let (flint_scratch_ptr, _fgs) = flint_scratch_buf.device_ptr(s);
    let flint_scratch = Scratch {
        ptr: flint_scratch_ptr,
        bytes: flint_scratch_bytes,
    };
    let flint_case = GpuCase {
        s,
        ops: &flint_ops,
        fx: &fx,
        scratch: &flint_scratch,
        shared: &shared,
        routed_weight: crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
    };

    // The per-expert GEMM2 shape (n = m_e per expert, restored from the
    // per-assignment n=1 problems) is confirmed on device by every arm
    // below: they score the full path against the unchanged oracle under
    // the frozen tolerance.
    for rows in [1usize, 37, 512, 4096] {
        // Full-row reference compares run only at rows <= 37; above that the
        // debug-build host reference (about 0.1 GFLOP per row) exceeds the
        // GPU window, so checks sample rows and every arm still runs.
        let check: Vec<usize> = if rows <= 37 {
            (0..rows).collect()
        } else {
            sample_rows(rows)
        };
        let active = all_active(rows, top_k);
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "uniform",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
        if rows <= 512 {
            flint_case.run(
                Arm {
                    label: "uniform-flint-before",
                    rows,
                    ids: &ids,
                    active: &active,
                    weights: &weights,
                    check: &check,
                    gens: &gens,
                    slots: &main_slots,
                },
                &mut defects,
            )?;
        }
        let (ids, weights) = planted_skewed(rows, top_k);
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "skewed",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
        if rows == 4096 {
            let (ids, weights) = planted_hot(rows, experts, top_k);
            let gens = vec![1u64; rows * top_k];
            case.run(
                Arm {
                    label: "hot",
                    rows,
                    ids: &ids,
                    active: &active,
                    weights: &weights,
                    check: &check,
                    gens: &gens,
                    slots: &main_slots,
                },
                &mut defects,
            )?;
        }
        // Fixture-driven end-to-end: route_row ids/weights for every row at
        // rows <= 512, and for the coprime-stride sample at 4096.
        let sample = sample_rows(rows);
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            if rows <= 512 || sample.contains(&r) {
                let routed = reference::route_row(&fx, r);
                ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
                weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
            } else {
                for kk in 0..top_k {
                    ids[r * top_k + kk] = ((r * top_k + kk) % experts) as i32;
                    weights[r * top_k + kk] = bf16::from_f32(0.1);
                }
            }
        }
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "routed",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
    }

    // rows=16384: 131072 assignments drive the permute/scatter grids, the
    // count loop and the largest per-expert GEMM2 segments; 16-row coprime
    // sample checks like the 512/4096 arms.
    {
        let rows = 16384usize;
        let check = sample_rows(rows);
        let active = all_active(rows, top_k);
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "uniform",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
        let (ids, weights) = planted_skewed(rows, top_k);
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "skewed",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
    }

    // Flint geometry: routed experts use I=64 while the always-on shared
    // expert uses I=128. The old single-width path read past each routed
    // down-projection row.
    {
        let mut mixed_dims = MoeDims::new(2, 16, 4, 128, 64);
        mixed_dims.shared_inter = 128;
        let mixed = reference::fixture(mixed_dims, 11);
        let (mi, msi, mh, mk, me) = (
            mixed.dims.inter,
            mixed.dims.shared_inter,
            mixed.dims.hidden,
            mixed.dims.top_k,
            mixed.dims.experts,
        );
        let x_m = testing::upload_device(&d, mixed.x.clone())?;
        let gu_m = testing::upload_device(&d, mixed.gate_up.clone())?;
        let dn_m = testing::upload_device(&d, mixed.down.clone())?;
        let sg_m = testing::upload_device(&d, mixed.shared_gate.clone())?;
        let su_m = testing::upload_device(&d, mixed.shared_up.clone())?;
        let sd_m = testing::upload_device(&d, mixed.shared_down.clone())?;
        let seg_m = testing::upload_device(&d, mixed.shared_expert_gate.clone())?;
        d.finish_upload()?;
        let routed0 = reference::route_row(&mixed, 0);
        let routed1 = reference::route_row(&mixed, 1);
        let mut ids_host_m = routed0.ids.clone();
        ids_host_m.extend_from_slice(&routed1.ids);
        let mut weights_host_m = routed0.weights.clone();
        weights_host_m.extend_from_slice(&routed1.weights);
        let active_m = vec![1u32; 2 * mk];
        let generations_m = vec![1u64; me];
        let valid_m = vec![1u32; me];
        let gu_base_m = gu_m.device_ptr(s).0;
        let dn_base_m = dn_m.device_ptr(s).0;
        let gu_stride_m = (2 * mi * mh * 2) as u64;
        let dn_stride_m = (mh * mi * 2) as u64;
        let gu_table_m: Vec<u64> = (0..me)
            .map(|expert| gu_base_m + expert as u64 * gu_stride_m)
            .collect();
        let dn_table_m: Vec<u64> = (0..me)
            .map(|expert| dn_base_m + expert as u64 * dn_stride_m)
            .collect();
        let gu_table_dev = testing::upload(s, gu_table_m.clone())?;
        let dn_table_dev = testing::upload(s, dn_table_m.clone())?;
        let ids_m = testing::upload(s, ids_host_m.clone())?;
        let weights_m = testing::upload(s, weights_host_m.clone())?;
        let valid_dev_m = testing::upload(s, valid_m)?;
        let generations_dev_m = testing::upload(s, generations_m)?;
        let assignment_gen_m = testing::upload(s, vec![1u64; 2 * mk])?;
        let active_dev_m = testing::upload(s, active_m)?;
        let contributions_buf_m = testing::zeros::<bf16>(s, 2 * mk * mh)?;
        let done_buf_m = testing::zeros::<u32>(s, 2 * mk)?;
        let contributions_m = testing::view(
            &contributions_buf_m,
            s,
            [2, mk as u32, mh as u32],
            [(mk * mh) as u64, mh as u64, 1],
        )?;
        let done_m = testing::mut_view(&done_buf_m, s, [2, mk as u32], [mk as u64, 1])?;
        let scratch_bytes_m = prefill_scratch_bytes_mixed(2, 2, mk, me, mh, (mi, msi), None)?;
        let scratch_m = testing::zeros::<u8>(s, scratch_bytes_m as usize)?;
        let scratch_view_m = Scratch {
            ptr: scratch_m.device_ptr(s).0,
            bytes: scratch_bytes_m,
        };
        let y_m = testing::zeros::<bf16>(s, 2 * mh)?;
        let input_m = MoePrefill {
            expert_inter: mi as u32,
            x: testing::dense(&x_m, s, 2, mh as u32)?,
            ids: testing::dense(&ids_m, s, 2, mk as u32)?,
            active: testing::dense(&active_dev_m, s, 2, mk as u32)?,
            weights: testing::dense(&weights_m, s, 2, mk as u32)?,
            slots_gate_up: testing::view(&gu_table_dev, s, [me as u32], [1])?,
            slots_down: testing::view(&dn_table_dev, s, [me as u32], [1])?,
            slot_valid: testing::view(&valid_dev_m, s, [me as u32], [1])?,
            slot_generation: testing::view(&generations_dev_m, s, [me as u32], [1])?,
            assignment_gen: testing::dense(&assignment_gen_m, s, 2, mk as u32)?,
            slots_gate_up_host: &gu_table_m,
            slots_down_host: &dn_table_m,
            shared_gate: testing::dense(&sg_m, s, msi as u32, mh as u32)?,
            shared_up: testing::dense(&su_m, s, msi as u32, mh as u32)?,
            shared_down: testing::dense(&sd_m, s, mh as u32, msi as u32)?,
            shared_expert_gate: Some(testing::view(&seg_m, s, [mh as u32], [1])?),
            contributions: contributions_m,
            done: done_m,
            y: testing::dense_mut(&y_m, s, 2, mh as u32)?,
        };
        ops.prefill(s, input_m, &scratch_view_m)?;
        s.synchronize()?;
        let got_m = s.clone_dtoh(&y_m)?;
        let want_m = reference::moe_row_ids(
            &mixed,
            0,
            &routed0.ids,
            &routed0.weights,
            &(0..mk).collect::<Vec<_>>(),
            reference::Combine::Fp32,
        );
        let (diff_m, _) = crate::verify::max_abs_rmse(
            &format!("moe.prefill.mixed.i{mi}.s{msi}"),
            &got_m[..mh],
            &want_m,
        )?;
        let tol_m = reference::tolerance(&mixed, &[0])?;
        if diff_m > f64::from(tol_m) {
            defects.push(format!(
                "mixed prefill expert_inter={mi} shared_inter={msi} max_diff={diff_m:e} tol={tol_m:e}"
            ));
        } else {
            println!(
                "MOE_PREFILL_MIXED expert_inter={mi} shared_inter={msi} max_diff={diff_m:e} tol={tol_m:e} PASS"
            );
        }
    }

    // Partial-active cohort at rows=37: every 5th assignment inactive; the
    // reference computes exactly the kept choices of each row.
    {
        let rows = 37usize;
        let check: Vec<usize> = (0..rows).collect();
        let mut active = all_active(rows, top_k);
        for (a, v) in active.iter_mut().enumerate() {
            if a % 5 == 0 {
                *v = 0;
            }
        }
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            let routed = reference::route_row(&fx, r);
            ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
            weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
        }
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "partial-active",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
    }

    // All-inactive cohort at rows=2: active_total == 0 skips the routed
    // problems and the combine writes the gated shared expert only.
    {
        let rows = 2usize;
        let check: Vec<usize> = (0..rows).collect();
        let active = vec![0u32; rows * top_k];
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            let routed = reference::route_row(&fx, r);
            ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
            weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
        }
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "all-inactive",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
    }

    // Negative controls at rows=37 (uniform arm covers every expert, so
    // experts 3 and 17 receive rows).
    {
        let rows = 37usize;
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let active = all_active(rows, top_k);
        let gens = vec![1u64; rows * top_k];
        let tol = planted_noise(&fx, &ids, &weights, &active, &(0..rows).collect::<Vec<_>>())?
            .tolerance()?;
        let mut swapped_gu = main_gu.clone();
        let mut swapped_dn = main_dn.clone();
        swapped_gu.swap(3, 17);
        swapped_dn.swap(3, 17);
        let swapped = device_slots(
            s,
            swapped_gu,
            swapped_dn,
            vec![1u32; experts],
            vec![1u64; experts],
        )?;
        let diff = control_diff(&case, rows, &ids, &active, &weights, &gens, &swapped)?;
        anyhow::ensure!(
            diff > f64::from(tol),
            "swapped slot-table control was not detected: {diff:.6} <= {tol:.6}"
        );

        // Gate/up split off-by-one: every expert block of gate_up rolled by
        // one row.
        let mut rolled = fx.gate_up.clone();
        for e in 0..experts {
            let base = e * 2 * inter * hidden;
            for j in 0..2 * inter {
                let src = base + ((j + 1) % (2 * inter)) * hidden;
                let dst = base + j * hidden;
                rolled.copy_within(src..src + hidden, dst);
            }
        }
        let rolled_buf: CudaSlice<bf16> = s.clone_htod(rolled.as_slice())?;
        let (rolled_ptr, _gr) = rolled_buf.device_ptr(s);
        let rolled_slots = device_slots(
            s,
            (0..experts)
                .map(|e| rolled_ptr + e as u64 * gu_stride)
                .collect(),
            main_dn.clone(),
            vec![1u32; experts],
            vec![1u64; experts],
        )?;
        let diff = control_diff(&case, rows, &ids, &active, &weights, &gens, &rolled_slots)?;
        anyhow::ensure!(
            diff > f64::from(tol),
            "rolled gate/up split control was not detected: {diff:.6} <= {tol:.6}"
        );
    }

    // Eviction-reuse control: all assignments route to the hot expert, whose
    // weights move to a new device buffer scaled by 1.25 (bf16 round) with
    // the slot generation bumped to 2; the relaunch must read the replaced
    // weights. Each checked row has a measured combine-order spread and BF16 ulp bound.
    {
        let rows = 37usize;
        let (fx2, ids, weights) = eviction_fixture(&fx, rows);
        let check: Vec<usize> = (0..rows).collect();
        let active = all_active(rows, top_k);
        let tol_evict = planted_noise(&fx2, &ids, &weights, &active, &check)?.tolerance()?;
        let gens = vec![1u64; rows * top_k];
        let ev_case = GpuCase {
            s: case.s,
            ops: case.ops,
            fx: case.fx,
            scratch: case.scratch,
            shared: case.shared,
            routed_weight: case.routed_weight,
        };
        ev_case.run(
            Arm {
                label: "eviction-before",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
        let scale_block = |src: &[bf16], e: usize, rows_n: usize, width: usize| -> Vec<bf16> {
            let mut out = src[e * rows_n * width..(e + 1) * rows_n * width].to_vec();
            for v in &mut out {
                *v = bf16::from_f32(v.to_f32() * 1.25);
            }
            out
        };
        let hot_gu = scale_block(&fx.gate_up, HOT_EXPERT, 2 * inter, hidden);
        let hot_dn = scale_block(&fx.down, HOT_EXPERT, hidden, inter);
        let hot_gu_buf: CudaSlice<bf16> = s.clone_htod(&hot_gu)?;
        let hot_dn_buf: CudaSlice<bf16> = s.clone_htod(&hot_dn)?;
        let (hot_gu_ptr, _h1) = hot_gu_buf.device_ptr(s);
        let (hot_dn_ptr, _h2) = hot_dn_buf.device_ptr(s);
        let mut ev_gu = main_gu.clone();
        let mut ev_dn = main_dn.clone();
        ev_gu[HOT_EXPERT] = hot_gu_ptr;
        ev_dn[HOT_EXPERT] = hot_dn_ptr;
        // Only the replaced slot advances to generation 2; the snapshot each
        // assignment carries comes from the table observed at routing time.
        let mut ev_gen = vec![1u64; experts];
        ev_gen[HOT_EXPERT] = 2;
        let mut snapshot = vec![1u64; rows * top_k];
        for r in 0..rows {
            snapshot[r * top_k] = 2;
        }
        let evicted = device_slots(s, ev_gu, ev_dn, vec![1u32; experts], ev_gen)?;
        let case_bufs = case.bufs(rows, &ids, &active, &weights, &snapshot)?;
        let y_view = testing::dense_mut(&case_bufs.y, s, rows as u32, hidden as u32)?;
        let input = moe_input(s, case.fx, rows, &case_bufs, &evicted, case.shared, y_view)?;
        case.ops.prefill(s, input, case.scratch)?;
        s.synchronize()?;
        let y = s.clone_dtoh(&case_bufs.y)?;
        let all: Vec<usize> = (0..top_k).collect();
        let (mut new_diff, mut old_diff) = (0.0f32, 0.0f32);
        for row in 0..rows {
            let ids_row = &ids[row * top_k..(row + 1) * top_k];
            let weights_row = &weights[row * top_k..(row + 1) * top_k];
            let expected_new =
                reference::moe_row_ids(&fx2, row, ids_row, weights_row, &all, Combine::Fp32);
            let expected_old =
                reference::moe_row_ids(&fx, row, ids_row, weights_row, &all, Combine::Fp32);
            for c in 0..hidden {
                let got = y[row * hidden + c].to_f32();
                new_diff = new_diff.max((got - expected_new[c].to_f32()).abs());
                old_diff = old_diff.max((got - expected_old[c].to_f32()).abs());
            }
        }
        eprintln!(
            "moe_prefill eviction-reuse rows={rows} expert={HOT_EXPERT} generation=2 new-weight max_diff={new_diff:.6} old-weight max_diff={old_diff:.6} tol={tol_evict:.6}"
        );
        if new_diff > tol_evict {
            defects.push(format!(
                "eviction-reuse new-weight {new_diff:.6} > tol {tol_evict:.6}"
            ));
        }
        anyhow::ensure!(
            old_diff > tol_evict,
            "eviction-reuse matched the old weights: new {new_diff:.6} old {old_diff:.6} tol {tol_evict:.6}"
        );
    }

    // K2 duplicate-pos_of mutant: after a clean all-active contribute, the
    // real moe_scatter is re-launched over a planted pos_of where choice 1
    // of row 0 points at choice 0's Y_perm row; the joined output must move
    // beyond the frozen tolerance (two active assignments reading one
    // Y_perm row).
    {
        let rows = 37usize;
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let active = all_active(rows, top_k);
        let gens = vec![1u64; rows * top_k];
        let tol = planted_noise(&fx, &ids, &weights, &active, &(0..rows).collect::<Vec<_>>())?
            .tolerance()?;
        let combine_ops = CombineOps::new(&d.ctx)?;
        let ctx = GateCtx {
            s,
            ops: &ops,
            combine: &combine_ops,
            fx: &fx,
            slots: &main_slots,
            shared: &shared,
            scratch: &scratch,
        };
        let shared_out = capture_shared_out(&ctx, rows, &ids, &active, &weights, &gens)?;
        let cohort = CohortBufs {
            contributions: s.alloc_zeros(rows * top_k * hidden)?,
            done: s.alloc_zeros(rows * top_k)?,
        };
        let bufs = case_bufs(s, &fx, rows, &ids, &active, &weights, &gens)?;
        let input = contribute_input(s, &fx, rows, &bufs, &main_slots, &shared, &cohort)?;
        ops.prefill_contribute(s, input, &scratch)?;
        s.synchronize()?;
        let layout = prefill_layout(rows, rows, top_k, experts, hidden, inter, None)?;
        let mut pos_of = vec![0i32; rows * top_k];
        raw_dtoh(s, scratch.ptr + layout.pos_of, &mut pos_of)?;
        let planted = (pos_of[0], pos_of[1]);
        pos_of[1] = pos_of[0];
        raw_htod(s, scratch.ptr + layout.pos_of + 4, &pos_of[1..2])?;
        let module = cubin::module(&d.ctx, "moe_prefill")?;
        let scatter = module.load_function("moe_scatter")?;
        let (contributions_ptr, _gc) = cohort.contributions.device_ptr(s);
        let (weights_ptr, _gw) = bufs.weights.device_ptr(s);
        unsafe {
            s.launch_builder(&scatter)
                .arg(&(scratch.ptr + layout.y_perm))
                .arg(&weights_ptr)
                .arg(&(scratch.ptr + layout.pos_of))
                .arg(&(scratch.ptr + layout.compact_active))
                .arg(&contributions_ptr)
                .arg(&((rows * top_k) as i64))
                .arg(&(hidden as i64))
                .arg(&((rows * top_k) as i32))
                .launch(grid(rows * top_k, 256))?;
        }
        s.synchronize()?;
        let bits = join_combine(
            &ctx,
            rows,
            &bufs,
            &shared_out,
            &cohort.contributions,
            &cohort.done,
        )?;
        let mut row0_diff = 0.0f64;
        let mut max_diff = 0.0f64;
        for row in 0..rows {
            let expected = reference::moe_row_ids(
                &fx,
                row,
                &ids[row * top_k..(row + 1) * top_k],
                &weights[row * top_k..(row + 1) * top_k],
                &(0..top_k).collect::<Vec<_>>(),
                Combine::Fp32,
            );
            let got_row: Vec<bf16> = bits[row * hidden..(row + 1) * hidden]
                .iter()
                .copied()
                .map(bf16::from_bits)
                .collect();
            let (row_diff, _) = crate::verify::max_abs_rmse(
                &format!("moe.prefill.pos_of.r{row}"),
                &got_row,
                &expected,
            )?;
            if row == 0 {
                row0_diff = row_diff;
            }
            max_diff = max_diff.max(row_diff);
        }
        eprintln!(
            "moe_prefill K2 duplicate-pos_of rows={rows} planted pos_of[1]={} (was {}) row0 max_diff={row0_diff:.6} max_diff={max_diff:.6} tol={:.6}",
            planted.0, planted.1, tol
        );
        anyhow::ensure!(
            row0_diff > f64::from(tol) && max_diff > f64::from(tol),
            "duplicate pos_of was not detected: row0 {row0_diff:.6} max {max_diff:.6} <= tol {tol:.6}"
        );
    }

    // K4 two-cohort join, two partitions of the routed rows=37 input into
    // ONE caller-owned contributions/done pair plus one wrapper-style join
    // with the union mask. The FAIL predicate is the production cohort
    // form: split by expert id parity (every expert's rows wholly in one
    // cohort). The choice-parity split is reported only (first differing
    // word if any).
    {
        let rows = 37usize;
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            let routed = reference::route_row(&fx, r);
            ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
            weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
        }
        let gens = vec![1u64; rows * top_k];
        let combine_ops = CombineOps::new(&d.ctx)?;
        let ctx = GateCtx {
            s,
            ops: &ops,
            combine: &combine_ops,
            fx: &fx,
            slots: &main_slots,
            shared: &shared,
            scratch: &scratch,
        };
        let shared_out =
            capture_shared_out(&ctx, rows, &ids, &all_active(rows, top_k), &weights, &gens)?;
        let single = join_bits(
            &ctx,
            rows,
            &ids,
            &weights,
            &gens,
            &shared_out,
            &[all_active(rows, top_k)],
        )?;
        let mut by_expert = (vec![0u32; rows * top_k], vec![0u32; rows * top_k]);
        for (a, &id) in ids.iter().enumerate() {
            if id % 2 == 0 {
                by_expert.0[a] = 1;
            } else {
                by_expert.1[a] = 1;
            }
        }
        let expert_split = join_bits(
            &ctx,
            rows,
            &ids,
            &weights,
            &gens,
            &shared_out,
            &[by_expert.0, by_expert.1],
        )?;
        let expert_bad = single.iter().zip(&expert_split).position(|(a, b)| a != b);
        eprintln!(
            "moe_prefill K4 two-cohort join rows={rows} cohorts=expert-parity words={} first_differing_word={:?} (FAIL predicate)",
            single.len(),
            expert_bad
        );
        anyhow::ensure!(
            expert_bad.is_none(),
            "expert-parity two-cohort join is not bitwise equal to the single cohort: first differing word {expert_bad:?} of {}",
            single.len()
        );
        let mut even = vec![0u32; rows * top_k];
        let mut odd = vec![0u32; rows * top_k];
        for a in 0..rows * top_k {
            if a % 2 == 0 {
                even[a] = 1;
            } else {
                odd[a] = 1;
            }
        }
        let split = join_bits(&ctx, rows, &ids, &weights, &gens, &shared_out, &[even, odd])?;
        let first_bad = single.iter().zip(&split).position(|(a, b)| a != b);
        eprintln!(
            "moe_prefill K4 two-cohort join rows={rows} cohorts=choice-parity words={} first_differing_word={:?} (reported result, not a FAIL predicate)",
            single.len(),
            first_bad
        );
    }

    // K5c seam cell (child-isolated so a trap cannot cascade): two
    // contribute cohorts plus a CPU-completed choice set merged on host into
    // the caller-owned buffers, then prefill_finish — bitwise equal to the
    // wrapper.
    {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "moe_prefill_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(crate::test_support::GPU_WINDOW, "granted")
            .env("FF_MOE_CHILD", "k5c")
            .status()?;
        anyhow::ensure!(status.success(), "K5c seam child failed: {status:?}");
    }

    anyhow::ensure!(defects.is_empty(), "recorded defects: {defects:?}");
    Ok(())
}

/// True when the error chain reports the device-side trap's launch failure.
#[cfg(feature = "cuda")]
fn trap_launched(err: &anyhow::Error) -> bool {
    const MARKERS: [&str; 4] = [
        "illegal instruction",
        "launch failed",
        "unspecified launch failure",
        "assert",
    ];
    err.chain().any(|cause| {
        let text = cause.to_string().to_lowercase();
        MARKERS.iter().any(|marker| text.contains(marker))
    })
}

#[cfg(feature = "rocm")]
fn trap_launched(err: &anyhow::Error) -> bool {
    err.downcast_ref::<crate::backend::hip::RuntimeError>()
        .is_some_and(|error| error.status == 719)
}

/// Child shared setup: fixture-sized slot tables, shared expert buffers and
/// scratch. Returns the weight buffers so their device storage outlives the
/// launch.
struct ChildSetup {
    slots: DeviceSlots,
    shared: SharedBufs,
    scratch: Scratch,
    _weights: (CudaSlice<bf16>, CudaSlice<bf16>),
    _scratch_buf: CudaSlice<u8>,
}

fn child_setup(s: &Arc<CudaStream>, fx: &MoeFixture, generation: Vec<u64>) -> Result<ChildSetup> {
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let gu_ptr = {
        let (ptr, _guard) = gu.device_ptr(s);
        ptr
    };
    let dn_ptr = {
        let (ptr, _guard) = dn.device_ptr(s);
        ptr
    };
    let slots = device_slots(
        s,
        (0..experts)
            .map(|e| gu_ptr + e as u64 * (2 * inter * hidden * 2) as u64)
            .collect(),
        (0..experts)
            .map(|e| dn_ptr + e as u64 * (hidden * inter * 2) as u64)
            .collect(),
        vec![1u32; experts],
        generation,
    )?;
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    let scratch_bytes = prefill_scratch_bytes(
        fx.dims.rows,
        fx.dims.rows,
        top_k,
        experts,
        hidden,
        inter,
        None,
    )?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let scratch_ptr = {
        let (ptr, _guard) = scratch_buf.device_ptr(s);
        ptr
    };
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    Ok(ChildSetup {
        slots,
        shared,
        scratch,
        _weights: (gu, dn),
        _scratch_buf: scratch_buf,
    })
}

/// Invalid slot snapshots, validity and packed capacities trap before expert output writes.
fn prefill_guard_child(mode: &str) -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let fx = reference::fixture(MoeDims::new(8, 16, 4, 32, 16), 0);
    let (experts, top_k, hidden) = (fx.dims.experts, fx.dims.top_k, fx.dims.hidden);
    let rows = fx.dims.rows;
    let (ids, weights) = planted_uniform(rows, experts, top_k);
    let mut table_gen = vec![1u64; experts];
    table_gen[ids[0] as usize] = if mode == "slot-generation" { 0 } else { 2 };
    let mut snapshot: Vec<u64> = ids.iter().map(|&e| table_gen[e as usize]).collect();
    snapshot[0] = 1;
    let setup = child_setup(s, &fx, table_gen)?;
    if mode == "slot-valid" {
        let mut valid = vec![1u32; experts];
        valid[ids[0] as usize] = 2;
        raw_htod(s, setup.slots.valid.device_ptr(s).0, &valid)?;
    }
    let active = all_active(rows, top_k);
    let case_bufs = case_bufs(s, &fx, rows, &ids, &active, &weights, &snapshot)?;
    let cohort = CohortBufs {
        contributions: s.alloc_zeros(rows * top_k * hidden)?,
        done: s.alloc_zeros(rows * top_k)?,
    };
    let mut input = contribute_input(
        s,
        &fx,
        rows,
        &case_bufs,
        &setup.slots,
        &setup.shared,
        &cohort,
    )?;
    if mode != "stale" {
        input.mask_from_slots = true;
        input.assignment_gen = None;
    }
    if matches!(mode, "wave-count" | "compact-capacity") {
        let missing = if mode == "wave-count" { 1 } else { top_k };
        input.wave = Some((0, 0, (rows * top_k - missing) as u32));
    }
    match ops.prefill_contribute(s, input, &setup.scratch) {
        Ok(()) => anyhow::bail!("prefill guard {mode} did not trap"),
        Err(err) if trap_launched(&err) => std::process::exit(3),
        Err(err) => anyhow::bail!("prefill failed without the trap: {err:#}"),
    }
}

/// Duplicate expert ids within a row's active choices must trip the permute
/// guard. Exits 3 only on the trap's launch failure; every other outcome
/// fails the test (harness exit 101).
fn duplicate_ids_child() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let fx = reference::fixture(MoeDims::new(2, 16, 4, 32, 16), 0);
    let (experts, top_k, hidden) = (fx.dims.experts, fx.dims.top_k, fx.dims.hidden);
    let rows = fx.dims.rows;
    let (ids, weights) = planted_uniform(rows, experts, top_k);
    let mut dup = ids.clone();
    dup[1] = dup[0];
    let active = all_active(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let setup = child_setup(s, &fx, vec![1u64; experts])?;
    let case_bufs = case_bufs(s, &fx, rows, &dup, &active, &weights, &gens)?;
    let y: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    let y_view = testing::dense_mut(&y, s, rows as u32, hidden as u32)?;
    let input = moe_input(
        s,
        &fx,
        rows,
        &case_bufs,
        &setup.slots,
        &setup.shared,
        y_view,
    )?;
    match ops.prefill(s, input, &setup.scratch) {
        Ok(_event) => anyhow::bail!("duplicate ids did not trap"),
        Err(err) if trap_launched(&err) => std::process::exit(3),
        Err(err) => anyhow::bail!("prefill failed without the trap: {err:#}"),
    }
}

/// pos_of[0] planted to `assignments` (out of range) before a direct
/// moe_scatter relaunch over the cohort's scratch; the scatter's position
/// guard must trap. Exits 3 only on the trap's launch failure; every other
/// outcome fails the test (harness exit 101).
fn pos_of_oob_child() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let fx = reference::fixture(MoeDims::new(8, 16, 4, 32, 16), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let rows = fx.dims.rows;
    let (ids, weights) = planted_uniform(rows, experts, top_k);
    let active = all_active(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let setup = child_setup(s, &fx, vec![1u64; experts])?;
    let cohort = CohortBufs {
        contributions: s.alloc_zeros(rows * top_k * hidden)?,
        done: s.alloc_zeros(rows * top_k)?,
    };
    let bufs = case_bufs(s, &fx, rows, &ids, &active, &weights, &gens)?;
    let input = contribute_input(s, &fx, rows, &bufs, &setup.slots, &setup.shared, &cohort)?;
    ops.prefill_contribute(s, input, &setup.scratch)?;
    s.synchronize()?;
    let layout = prefill_layout(rows, rows, top_k, experts, hidden, inter, None)?;
    let planted = [(rows * top_k) as i32];
    raw_htod(s, setup.scratch.ptr + layout.pos_of, &planted)?;
    let module = cubin::module(&d.ctx, "moe_prefill")?;
    let scatter = module.load_function("moe_scatter")?;
    let (contributions_ptr, _gc) = cohort.contributions.device_ptr(s);
    let (weights_ptr, _gw) = bufs.weights.device_ptr(s);
    let launched = unsafe {
        s.launch_builder(&scatter)
            .arg(&(setup.scratch.ptr + layout.y_perm))
            .arg(&weights_ptr)
            .arg(&(setup.scratch.ptr + layout.pos_of))
            .arg(&(setup.scratch.ptr + layout.compact_active))
            .arg(&contributions_ptr)
            .arg(&((rows * top_k) as i64))
            .arg(&(hidden as i64))
            .arg(&((rows * top_k) as i32))
            .launch(grid(rows * top_k, 256))
    };
    let outcome = launched
        .and_then(|_| s.synchronize())
        .context("synchronize MoE guard control");
    eprintln!(
        "moe_prefill K2 out-of-range pos_of rows={rows} planted pos_of[0]={} assignments={}",
        planted[0],
        rows * top_k
    );
    match outcome {
        Ok(()) => anyhow::bail!("out-of-range pos_of did not trap"),
        Err(err) if trap_launched(&err) => std::process::exit(3),
        Err(err) => anyhow::bail!("scatter relaunch failed without the trap: {err:#}"),
    }
}

// Same isolation as the gate children: the parent makes no CUDA call.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_stale_generation_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    for mode in ["stale", "slot-generation", "slot-valid"] {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "moe_prefill_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(crate::test_support::GPU_WINDOW, "granted")
            .env("FF_MOE_CHILD", mode)
            .status()?;
        anyhow::ensure!(
            status.code() == Some(3),
            "slot guard {mode} child exit {:?} != 3 (trap not proven)",
            status.code()
        );
        println!("PASS prefill_slot_guard mode={mode} child_exit=3");
    }
    Ok(())
}

// Parent for the duplicate-ids child; no CUDA call in the parent.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_duplicate_ids_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "moe_prefill_gpu",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(crate::test_support::GPU_WINDOW, "granted")
        .env("FF_MOE_CHILD", "dup")
        .status()?;
    anyhow::ensure!(
        status.code() == Some(3),
        "duplicate-ids child exit {:?} != 3 (the permute trap was not proven)",
        status.code()
    );
    Ok(())
}

// Parent for the out-of-range pos_of child; no CUDA call in the parent.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_pos_of_bounds_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "moe_prefill_gpu",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(crate::test_support::GPU_WINDOW, "granted")
        .env("FF_MOE_CHILD", "oobpos")
        .status()?;
    anyhow::ensure!(
        status.code() == Some(3),
        "out-of-range pos_of child exit {:?} != 3 (the scatter trap was not proven)",
        status.code()
    );
    Ok(())
}

#[test]
fn stage_accounting_is_pinned() {
    assert_eq!(super::prefill::stage_host_pinned_bytes(), 69_988);
    assert_eq!(super::prefill::stage_device_bytes(), 69_736);
}

fn check_compact_dispatch(
    d: &crate::backend::cuda::Device,
    module: &Arc<crate::backend::gpu::CudaModule>,
    dimensions: (usize, usize, usize),
    live: usize,
    from_slots: bool,
) -> Result<()> {
    let s = &d.stream;
    let (rows, hidden, experts) = dimensions;
    let top_k = 8usize;
    let assignments = rows * top_k;
    let mut ids: Vec<i32> = (0..assignments)
        .map(|a| ((a / top_k * 13 + a % top_k * 17) % (experts - 1) + 1) as i32)
        .collect();
    let mut active = vec![0u32; assignments];
    if live == assignments {
        active.fill(1);
    } else {
        for i in 0..live {
            let a = (i * 37 % rows) * top_k + i % top_k;
            active[a] = 1;
            ids[a] = 0;
        }
    }
    let expected_indices: Vec<i32> = active
        .iter()
        .enumerate()
        .filter_map(|(a, &v)| (v != 0).then_some(a as i32))
        .collect();
    anyhow::ensure!(
        expected_indices.len() == live,
        "compact fixture cardinality"
    );
    let mut want_counts = vec![0i32; experts];
    for &a in &expected_indices {
        want_counts[ids[a as usize] as usize] += 1;
    }
    let mut want_offsets = vec![0i32; experts + 1];
    for e in 0..experts {
        want_offsets[e + 1] = want_offsets[e] + want_counts[e];
    }
    let values: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i / hidden * 37 + i % hidden * 11) % 127) as f32 / 64.0 - 1.0))
        .collect();
    let weights: Vec<bf16> = (0..assignments)
        .map(|a| bf16::from_f32((a % 29 + 1) as f32 / 32.0))
        .collect();
    let mut valid = vec![1u32; experts];
    if from_slots && live != assignments {
        valid.fill(0);
        valid[0] = u32::from(live > 0);
    }
    let ids_d = s.clone_htod(&ids)?;
    let active_d = s.clone_htod(&active)?;
    let valid_d = s.clone_htod(&valid)?;
    let generation = s.clone_htod(&vec![3u64; experts])?;
    let assignment_gen = s.clone_htod(&vec![if from_slots { 0u64 } else { 3u64 }; assignments])?;
    let weights_d = s.clone_htod(&weights)?;
    let x = s.clone_htod(&values)?;
    let state = s.alloc_zeros::<u32>(MAX_EXPERTS + 2)?;
    let counts = s.alloc_zeros::<i32>(experts)?;
    let offsets = s.alloc_zeros::<i32>(experts + 1)?;
    let cursor = s.alloc_zeros::<i32>(experts)?;
    let total = s.alloc_zeros::<i32>(1)?;
    let compact = s.alloc_zeros::<i32>(live.max(1))?;
    let done = s.alloc_zeros::<u32>(assignments)?;
    let pos_of = s.alloc_zeros::<i32>(assignments)?;
    let permuted = s.alloc_zeros::<bf16>(live.max(1) * hidden)?;
    let sentinel = bf16::from_f32(-4.0);
    let contributions = s.clone_htod(&vec![sentinel; assignments * hidden])?;
    let count = module.load_function("moe_count_scan")?;
    let permute = module.load_function("moe_permute")?;
    let scatter = module.load_function("moe_scatter")?;
    #[cfg(feature = "cuda")]
    let sms = d.ctx.attribute(
        cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    )? as usize;
    #[cfg(feature = "rocm")]
    let sms = d.ctx.properties.compute_units as usize;
    let limit = sms * count.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)? as usize;
    anyhow::ensure!(limit > 0, "compact count occupancy");
    let blocks = assignments.div_ceil(2048).max(1).min(limit);
    let copy_out = || -> Result<Vec<u16>> {
        if live > 0 {
            unsafe {
                s.launch_builder(&scatter)
                    .arg(&permuted.device_ptr(s).0)
                    .arg(&weights_d.device_ptr(s).0)
                    .arg(&pos_of.device_ptr(s).0)
                    .arg(&compact.device_ptr(s).0)
                    .arg(&contributions.device_ptr(s).0)
                    .arg(&(assignments as i64))
                    .arg(&(hidden as i64))
                    .arg(&(live as i32))
                    .launch(grid(live, 256))?;
            }
        }
        Ok(s.clone_dtoh(&contributions)?
            .iter()
            .map(|v| v.to_bits())
            .collect())
    };
    let mut first = None;
    for repeat in 0..3 {
        raw_htod(s, done.device_ptr(s).0, &vec![0u32; assignments])?;
        raw_htod(
            s,
            contributions.device_ptr(s).0,
            &vec![sentinel; assignments * hidden],
        )?;
        let exact = if repeat == 2 { -1i32 } else { live as i32 };
        unsafe {
            s.launch_builder(&count)
                .arg(&ids_d.device_ptr(s).0)
                .arg(&active_d.device_ptr(s).0)
                .arg(&valid_d.device_ptr(s).0)
                .arg(&generation.device_ptr(s).0)
                .arg(&assignment_gen.device_ptr(s).0)
                .arg(&done.device_ptr(s).0)
                .arg(&state.device_ptr(s).0)
                .arg(&compact.device_ptr(s).0)
                .arg(&counts.device_ptr(s).0)
                .arg(&total.device_ptr(s).0)
                .arg(&offsets.device_ptr(s).0)
                .arg(&cursor.device_ptr(s).0)
                .arg(&(assignments as i64))
                .arg(&(experts as i32))
                .arg(&(top_k as i32))
                .arg(&(live as i32))
                .arg(&exact)
                .arg(&i32::from(from_slots))
                .launch(grid(blocks, 256))?;
        }
        anyhow::ensure!(
            s.clone_dtoh(&counts)? == want_counts,
            "compact counts repeat={repeat}"
        );
        let actual_offsets = s.clone_dtoh(&offsets)?;
        anyhow::ensure!(
            actual_offsets == want_offsets,
            "compact offsets repeat={repeat}"
        );
        anyhow::ensure!(
            s.clone_dtoh(&cursor)? == want_offsets[..experts],
            "compact initial cursors"
        );
        if experts > 32 && want_offsets[32] > 0 {
            let within_group = actual_offsets[32] - want_counts[..32].iter().sum::<i32>();
            anyhow::ensure!(
                within_group == 0 && actual_offsets[32] != within_group,
                "expert 32 fails to distinguish a dropped group carry"
            );
        }
        anyhow::ensure!(
            s.clone_dtoh(&total)? == [live as i32],
            "compact active total"
        );
        anyhow::ensure!(
            s.clone_dtoh(&state)?.iter().all(|&v| v == 0),
            "compact retirement state reset"
        );
        let mut indices = s.clone_dtoh(&compact)?;
        indices.truncate(live);
        let mut sorted = indices.clone();
        sorted.sort_unstable();
        anyhow::ensure!(sorted == expected_indices, "compact membership/bijection");
        if repeat == 1 && live > 0 {
            indices.reverse();
            raw_htod(s, compact.device_ptr(s).0, &indices)?;
        }
        unsafe {
            s.launch_builder(&permute)
                .arg(&ids_d.device_ptr(s).0)
                .arg(&x.device_ptr(s).0)
                .arg(&offsets.device_ptr(s).0)
                .arg(&cursor.device_ptr(s).0)
                .arg(&valid_d.device_ptr(s).0)
                .arg(&generation.device_ptr(s).0)
                .arg(&assignment_gen.device_ptr(s).0)
                .arg(&compact.device_ptr(s).0)
                .arg(&total.device_ptr(s).0)
                .arg(&done.device_ptr(s).0)
                .arg(&pos_of.device_ptr(s).0)
                .arg(&permuted.device_ptr(s).0)
                .arg(&(rows as i32))
                .arg(&(top_k as i32))
                .arg(&(experts as i32))
                .arg(&(hidden as i64))
                .arg(&i32::from(from_slots))
                .launch(grid(if exact < 0 { assignments } else { live.max(1) }, 256))?;
        }
        let got = copy_out()?;
        anyhow::ensure!(s.clone_dtoh(&done)? == active, "compact done mask");
        for (a, &is_active) in active.iter().enumerate() {
            for c in 0..hidden {
                let expected = if is_active != 0 {
                    bf16::from_f32(values[a / top_k * hidden + c].to_f32() * weights[a].to_f32())
                } else {
                    sentinel
                };
                anyhow::ensure!(
                    got[a * hidden + c] == expected.to_bits(),
                    "compact scatter a={a} c={c} repeat={repeat}"
                );
            }
        }
        if let Some(ref previous) = first {
            anyhow::ensure!(&got == previous, "compact three-run output identity");
        } else {
            first = Some(got);
        }
    }
    if live == 3 && !from_slots && rows == 16320 {
        let inactive = active.iter().position(|&v| v == 0).unwrap();
        raw_htod(s, compact.device_ptr(s).0, &[inactive as i32])?;
        raw_htod(
            s,
            contributions.device_ptr(s).0,
            &vec![sentinel; assignments * hidden],
        )?;
        let corrupted = copy_out()?;
        let changed = corrupted
            .iter()
            .zip(first.as_ref().unwrap())
            .filter(|(a, b)| a != b)
            .count();
        anyhow::ensure!(changed > 0, "compact-index corruption was not detected");
        println!("PASS compact_index_control rows={rows} output_mismatches={changed}");
    }
    println!(
        "PASS compact_dispatch rows={rows} hidden={hidden} assignments={assignments} active={live} from_slots={from_slots} count_ctas={blocks} repeats=3 counts_offsets_bits=0 output_bits=0"
    );
    Ok(())
}

fn check_prefix_boundaries(
    d: &crate::backend::cuda::Device,
    module: &Arc<crate::backend::gpu::CudaModule>,
) -> Result<()> {
    for experts in [31, 32, 33, 255, 256, 257, 1023, 1024] {
        for from_slots in [false, true] {
            for live in [0, 4, 2056] {
                check_compact_dispatch(d, module, (257, 8, experts), live, from_slots)?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA GPU, include the sm_86 cubin for the warp scan on Ada"]
fn prefill_warp_prefix_gpu() -> Result<()> {
    use cudarc::nvrtc::Ptx;
    let d = crate::backend::cuda::Device::new(0)?;
    let arch = cubin::capability(&d.ctx)?;
    let sm = if arch == 89 { 86 } else { arch };
    let bytes = cubin::bytes("moe_prefill", sm)
        .with_context(|| format!("missing sm_{sm} prefill cubin"))?;
    let module = d.ctx.load_module(Ptx::from_binary(bytes.to_vec()))?;
    check_prefix_boundaries(&d, &module)?;
    eprintln!(
        "PASS sm_{sm} two-CTA prefix scan across eight expert extents with exact cursors and carry control"
    );
    Ok(())
}

/// Small frozen case for the prefill racecheck: rows=64, E=16, K=4, H=128,
/// I=64 exercises count/scan/permute/GEMMs/silu/scatter/shared_scale/
/// combine once each within a sanitizer budget.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_racecheck_small_gpu() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let module = cubin::module(&d.ctx, "moe_prefill")?;
    for (rows, hidden, active) in [
        (1, 128, 0),
        (257, 2048, 2056),
        (16320, 128, 3),
        (16320, 128, 400),
        (19, 260, 3),
    ] {
        for from_slots in [false, true] {
            check_compact_dispatch(&d, &module, (rows, hidden, 256), active, from_slots)?;
        }
    }
    let s = &d.stream;
    check_prefix_boundaries(&d, &module)?;
    let fx = reference::fixture(MoeDims::new(64, 16, 4, 128, 64), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _a) = gu.device_ptr(s);
    let (dn_ptr, _b) = dn.device_ptr(s);
    let table = testing::slots(
        s,
        experts,
        gu_ptr,
        (2 * inter * hidden * 2) as u64,
        dn_ptr,
        (hidden * inter * 2) as u64,
    )?;
    let sg: CudaSlice<bf16> = s.clone_htod(fx.shared_gate.as_slice())?;
    let su: CudaSlice<bf16> = s.clone_htod(fx.shared_up.as_slice())?;
    let sd: CudaSlice<bf16> = s.clone_htod(fx.shared_down.as_slice())?;
    let seg: CudaSlice<bf16> = s.clone_htod(fx.shared_expert_gate.as_slice())?;
    let scratch_bytes = prefill_scratch_bytes(64, 64, top_k, experts, hidden, inter, None)?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let (scratch_ptr, _c) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    let rows = fx.dims.rows;
    let (ids, weights) = planted_uniform(rows, experts, top_k);
    let active = all_active(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let x: CudaSlice<bf16> = s.clone_htod(fx.x.as_slice())?;
    let ids_buf: CudaSlice<i32> = s.clone_htod(&ids)?;
    let active_buf: CudaSlice<u32> = s.clone_htod(&active)?;
    let weights_buf: CudaSlice<bf16> = s.clone_htod(&weights)?;
    let gens_buf: CudaSlice<u64> = s.clone_htod(&gens)?;
    let contributions_buf: CudaSlice<bf16> = s.alloc_zeros(rows * top_k * hidden)?;
    let done_buf: CudaSlice<u32> = s.alloc_zeros(rows * top_k)?;
    let y: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    let y_view = testing::dense_mut(&y, s, rows as u32, hidden as u32)?;
    let input = MoePrefill {
        expert_inter: inter as u32,
        x: testing::dense(&x, s, rows as u32, hidden as u32)?,
        ids: testing::dense(&ids_buf, s, rows as u32, top_k as u32)?,
        active: testing::dense(&active_buf, s, rows as u32, top_k as u32)?,
        weights: testing::dense(&weights_buf, s, rows as u32, top_k as u32)?,
        assignment_gen: testing::dense(&gens_buf, s, rows as u32, top_k as u32)?,
        slots_gate_up: testing::view(&table.gate_up, s, [experts as u32], [1])?,
        slots_down: testing::view(&table.down, s, [experts as u32], [1])?,
        slot_valid: testing::view(&table.valid, s, [experts as u32], [1])?,
        slot_generation: testing::view(&table.generation, s, [experts as u32], [1])?,
        slots_gate_up_host: &gu_host_vecs(gu_ptr, experts, 2 * inter * hidden * 2).0,
        slots_down_host: &gu_host_vecs(dn_ptr, experts, hidden * inter * 2).1,
        shared_gate: testing::dense(&sg, s, inter as u32, hidden as u32)?,
        shared_up: testing::dense(&su, s, inter as u32, hidden as u32)?,
        shared_down: testing::dense(&sd, s, hidden as u32, inter as u32)?,
        shared_expert_gate: Some(testing::view(&seg, s, [hidden as u32], [1])?),
        contributions: testing::view(
            &contributions_buf,
            s,
            [rows as u32, top_k as u32, hidden as u32],
            [(top_k * hidden) as u64, hidden as u64, 1],
        )?,
        done: testing::mut_view(&done_buf, s, [rows as u32, top_k as u32], [top_k as u64, 1])?,
        y: y_view,
    };
    ops.prefill(s, input, &scratch)?;
    s.synchronize()?;
    Ok(())
}

fn gu_host_vecs(base: u64, experts: usize, stride: usize) -> (Vec<u64>, Vec<u64>) {
    let v: Vec<u64> = (0..experts as u64)
        .map(|e| base + e * stride as u64)
        .collect();
    (v.clone(), v)
}

// K5c mutant: a finish whose done bits were reset must fail the
// exactly-once combine check. Child runs contribute, zeroes one done bit,
// then prefill_finish; parent requires exit 3.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_reset_done_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    if std::env::var("FF_MOE_CHILD").as_deref() == Ok("resetdone") {
        let d = crate::backend::cuda::Device::new(0)?;
        let s = &d.stream;
        let fx = reference::fixture(MoeDims::minicpm47(8), 0);
        let (experts, top_k, hidden, inter) = (
            fx.dims.experts,
            fx.dims.top_k,
            fx.dims.hidden,
            fx.dims.inter,
        );
        let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
        let rows = fx.dims.rows;
        let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
        let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
        let (gu_ptr, _a) = gu.device_ptr(s);
        let (dn_ptr, _b) = dn.device_ptr(s);
        let gu_host: Vec<u64> = (0..experts as u64)
            .map(|e| gu_ptr + e * (2 * inter * hidden * 2) as u64)
            .collect();
        let dn_host: Vec<u64> = (0..experts as u64)
            .map(|e| dn_ptr + e * (hidden * inter * 2) as u64)
            .collect();
        let slots = device_slots(
            s,
            gu_host,
            dn_host,
            vec![1u32; experts],
            vec![1u64; experts],
        )?;
        let scratch_bytes = prefill_scratch_bytes(rows, rows, top_k, experts, hidden, inter, None)?;
        let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
        let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
        let scratch = Scratch {
            ptr: scratch_ptr,
            bytes: scratch_bytes,
        };
        let shared = SharedBufs {
            sg: s.clone_htod(fx.shared_gate.as_slice())?,
            su: s.clone_htod(fx.shared_up.as_slice())?,
            sd: s.clone_htod(fx.shared_down.as_slice())?,
            seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
        };
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let gens = vec![1u64; rows * top_k];
        let mut cohort = CohortBufs {
            contributions: s.alloc_zeros(rows * top_k * hidden)?,
            done: s.alloc_zeros(rows * top_k)?,
        };
        let bufs = case_bufs(
            s,
            &fx,
            rows,
            &ids,
            &all_active(rows, top_k),
            &weights,
            &gens,
        )?;
        let input = contribute_input(s, &fx, rows, &bufs, &slots, &shared, &cohort)?;
        ops.prefill_contribute(s, input, &scratch)?;
        s.synchronize()?;
        let mut host_d: Vec<u32> = s.clone_dtoh(&cohort.done)?;
        host_d[0] = 0;
        s.memcpy_htod(&host_d, &mut cohort.done)?;
        let y: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
        let union = case_bufs(
            s,
            &fx,
            rows,
            &ids,
            &all_active(rows, top_k),
            &weights,
            &gens,
        )?;
        let fin = MoePrefillFinish {
            expert_inter: fx.dims.inter as u32,
            x: testing::dense(&union.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&union.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&union.active, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &cohort.contributions,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            done: testing::view(
                &cohort.done,
                s,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?,
            experts: experts as u32,
            shared_gate: testing::dense(&shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&y, s, rows as u32, hidden as u32)?,
        };
        let outcome = ops
            .prefill_finish(s, fin, &scratch)
            .and_then(|_| s.synchronize().context("synchronize MoE guard control"));
        eprintln!("moe_prefill reset-done child outcome: {outcome:?}");
        let trapped = match &outcome {
            Err(err) => {
                let text = format!("{err:#}");
                text.contains("illegal")
                    || text.contains("assert")
                    || text.contains("unspecified launch failure")
                    || text.contains("launch failed")
            }
            Ok(_) => false,
        };
        if trapped {
            std::process::exit(3);
        }
        anyhow::bail!("reset done did not fail the combine discriminantly: {outcome:?}")
    }
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "prefill_reset_done_gpu",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(crate::test_support::GPU_WINDOW, "granted")
        .env("FF_MOE_CHILD", "resetdone")
        .status()?;
    anyhow::ensure!(!status.success(), "reset-done child exited successfully");
    anyhow::ensure!(
        status.code() == Some(3),
        "reset-done child must discriminate (exit 3), got {status:?}"
    );
    eprintln!(
        "moe_prefill reset-done child exit={:?} DETECTED",
        status.code()
    );
    Ok(())
}

/// K5c seam cell body, run via FF_MOE_CHILD=k5c.
fn k5c_seam_child() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let fx = reference::fixture(MoeDims::minicpm47(37), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let main_gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let main_dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _a) = main_gu.device_ptr(s);
    let (dn_ptr, _b) = main_dn.device_ptr(s);
    let main_slots = device_slots(
        s,
        (0..experts as u64)
            .map(|e| gu_ptr + e * (2 * inter * hidden * 2) as u64)
            .collect(),
        (0..experts as u64)
            .map(|e| dn_ptr + e * (hidden * inter * 2) as u64)
            .collect(),
        vec![1u32; experts],
        vec![1u64; experts],
    )?;
    let scratch_bytes = prefill_scratch_bytes(37, 37, top_k, experts, hidden, inter, None)?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    // Two contribute cohorts plus a CPU-completed choice set merged on host
    // into the same caller-owned buffers, then prefill_finish ==
    // the single wrapper run, bitwise.
    {
        let rows = 37usize;
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            let routed = reference::route_row(&fx, r);
            ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
            weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
        }
        let gens = vec![1u64; rows * top_k];
        let y_wrap: CudaSlice<bf16> = {
            let bufs = case_bufs(
                s,
                &fx,
                rows,
                &ids,
                &all_active(rows, top_k),
                &weights,
                &gens,
            )?;
            let y = s.alloc_zeros(rows * hidden)?;
            let y_view = testing::dense_mut(&y, s, rows as u32, hidden as u32)?;
            let input = moe_input(s, &fx, rows, &bufs, &main_slots, &shared, y_view)?;
            ops.prefill(s, input, &scratch)?;
            s.synchronize()?;
            y
        };
        let mask = |pred: &dyn Fn(usize) -> bool| -> Vec<u32> {
            (0..rows * top_k)
                .map(|a| if pred(a) { 1 } else { 0 })
                .collect()
        };
        let cpu_set = mask(&|a| a % 3 == 0);
        let even = mask(&|a| a % 3 != 0 && ids[a] % 2 == 0);
        let odd = mask(&|a| a % 3 != 0 && ids[a] % 2 == 1);
        let mut cohort = CohortBufs {
            contributions: s.alloc_zeros(rows * top_k * hidden)?,
            done: s.alloc_zeros(rows * top_k)?,
        };
        for active in [&even, &odd] {
            let bufs = case_bufs(s, &fx, rows, &ids, active, &weights, &gens)?;
            let input = contribute_input(s, &fx, rows, &bufs, &main_slots, &shared, &cohort)?;
            ops.prefill_contribute(s, input, &scratch)?;
            s.synchronize()?;
        }
        // CPU completion stand-in: a third contribute restricted to the CPU
        // set, its bits round-tripped through host memory into the caller
        // buffers.
        {
            let tmp = CohortBufs {
                contributions: s.alloc_zeros(rows * top_k * hidden)?,
                done: s.alloc_zeros(rows * top_k)?,
            };
            let bufs = case_bufs(s, &fx, rows, &ids, &cpu_set, &weights, &gens)?;
            let input = contribute_input(s, &fx, rows, &bufs, &main_slots, &shared, &tmp)?;
            ops.prefill_contribute(s, input, &scratch)?;
            s.synchronize()?;
            let tmp_c: Vec<bf16> = s.clone_dtoh(&tmp.contributions)?;
            let tmp_d: Vec<u32> = s.clone_dtoh(&tmp.done)?;
            let mut host_c: Vec<bf16> = s.clone_dtoh(&cohort.contributions)?;
            let mut host_d: Vec<u32> = s.clone_dtoh(&cohort.done)?;
            for (a, &m) in cpu_set.iter().enumerate() {
                if m == 1 {
                    host_d[a] = tmp_d[a];
                    host_c[a * hidden..(a + 1) * hidden]
                        .copy_from_slice(&tmp_c[a * hidden..(a + 1) * hidden]);
                }
            }
            s.memcpy_htod(&host_c, &mut cohort.contributions)?;
            s.memcpy_htod(&host_d, &mut cohort.done)?;
            s.synchronize()?;
        }
        let y_fin: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
        let fin = {
            let union = case_bufs(
                s,
                &fx,
                rows,
                &ids,
                &all_active(rows, top_k),
                &weights,
                &gens,
            )?;
            let y_view = testing::dense_mut(&y_fin, s, rows as u32, hidden as u32)?;
            MoePrefillFinish {
                expert_inter: fx.dims.inter as u32,
                x: testing::dense(&union.x, s, rows as u32, hidden as u32)?,
                ids: testing::dense(&union.ids, s, rows as u32, top_k as u32)?,
                final_active: testing::dense(&union.active, s, rows as u32, top_k as u32)?,
                contributions: testing::view(
                    &cohort.contributions,
                    s,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                )?,
                done: testing::view(
                    &cohort.done,
                    s,
                    [rows as u32, top_k as u32],
                    [top_k as u64, 1],
                )?,
                experts: fx.dims.experts as u32,
                shared_gate: testing::dense(&shared.sg, s, inter as u32, hidden as u32)?,
                shared_up: testing::dense(&shared.su, s, inter as u32, hidden as u32)?,
                shared_down: testing::dense(&shared.sd, s, hidden as u32, inter as u32)?,
                shared_expert_gate: Some(testing::view(&shared.seg, s, [hidden as u32], [1])?),
                y: y_view,
            }
        };
        ops.prefill_finish(s, fin, &scratch)?;
        s.synchronize()?;
        let wrap_bits: Vec<u16> = s.clone_dtoh(&y_wrap)?.iter().map(|v| v.to_bits()).collect();
        let fin_bits: Vec<u16> = s.clone_dtoh(&y_fin)?.iter().map(|v| v.to_bits()).collect();
        let first_bad = wrap_bits.iter().zip(&fin_bits).position(|(a, b)| a != b);
        eprintln!(
            "moe_prefill K5c seam rows={rows} cohorts=2+cpu words={} first_differing_word={:?}",
            wrap_bits.len(),
            first_bad
        );
        anyhow::ensure!(
            first_bad.is_none(),
            "K5c seam join is not bitwise equal to the wrapper: first differing word {first_bad:?} of {}",
            wrap_bits.len()
        );
    }
    Ok(())
}

#[test]
fn k5c_partition_is_disjoint_and_covers_all() {
    let top_k = 8usize;
    let rows = 37usize;
    let ids: Vec<i32> = (0..rows * top_k)
        .map(|a| ((a * 7 + 3) % 251) as i32)
        .collect();
    let cpu: Vec<bool> = (0..rows * top_k).map(|a| a % 3 == 0).collect();
    let even: Vec<bool> = (0..rows * top_k)
        .map(|a| a % 3 != 0 && ids[a] % 2 == 0)
        .collect();
    let odd: Vec<bool> = (0..rows * top_k)
        .map(|a| a % 3 != 0 && ids[a] % 2 == 1)
        .collect();
    for a in 0..rows * top_k {
        let n = cpu[a] as u8 + even[a] as u8 + odd[a] as u8;
        assert_eq!(n, 1, "assignment {a} covered {n} times");
    }
    // The host merge writes exactly the cpu rows: done word a and
    // contribution words [a*hidden, (a+1)*hidden).
    let hidden = 2048usize;
    let mut done = vec![0u32; rows * top_k];
    let mut contributions = vec![bf16::ZERO; rows * top_k * hidden];
    let tmp_d = vec![1u32; rows * top_k];
    let tmp_c = vec![bf16::ONE; rows * top_k * hidden];
    for (a, &m) in cpu.iter().enumerate() {
        if m {
            done[a] = tmp_d[a];
            contributions[a * hidden..(a + 1) * hidden]
                .copy_from_slice(&tmp_c[a * hidden..(a + 1) * hidden]);
        }
    }
    assert_eq!(
        done.iter().filter(|&&v| v == 1).count(),
        cpu.iter().filter(|&v| *v).count()
    );
    assert!(
        contributions
            .chunks(hidden)
            .enumerate()
            .all(|(a, c)| (c[0] == bf16::ONE) == cpu[a])
    );
}

/// H1 discriminator: three prefill calls queued back-to-back with no host
/// sync between them (the stage mirror is rewritten while earlier copies may
/// still be queued); the third output must equal three independent runs.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_stage_backtoback_gpu() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let fx = reference::fixture(MoeDims::minicpm47(8), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _a) = gu.device_ptr(s);
    let (dn_ptr, _b) = dn.device_ptr(s);
    let slots = device_slots(
        s,
        (0..experts as u64)
            .map(|e| gu_ptr + e * (2 * inter * hidden * 2) as u64)
            .collect(),
        (0..experts as u64)
            .map(|e| dn_ptr + e * (hidden * inter * 2) as u64)
            .collect(),
        vec![1u32; experts],
        vec![1u64; experts],
    )?;
    let scratch_bytes = prefill_scratch_bytes(
        fx.dims.rows,
        fx.dims.rows,
        top_k,
        experts,
        hidden,
        inter,
        None,
    )?;
    let mut scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let first = experts * 4;
    let end = first + d2h_window_words(experts) * 4;
    s.memcpy_htod(&vec![0xa5u8; end], &mut scratch_buf.slice_mut(..end))?;
    let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    let rows = fx.dims.rows;
    let (ids, weights) = planted_skewed(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let run_once = |y: &CudaSlice<bf16>| -> Result<()> {
        let bufs = case_bufs(
            s,
            &fx,
            rows,
            &ids,
            &all_active(rows, top_k),
            &weights,
            &gens,
        )?;
        let y_view = testing::dense_mut(y, s, rows as u32, hidden as u32)?;
        let input = moe_input(s, &fx, rows, &bufs, &slots, &shared, y_view)?;
        ops.prefill(s, input, &scratch)?;
        Ok(())
    };
    let mut queued: Vec<CudaSlice<bf16>> = Vec::new();
    for _ in 0..3 {
        let y = s.alloc_zeros(rows * hidden)?;
        run_once(&y)?;
        queued.push(y);
    }
    s.synchronize()?;
    let mut all_equal = true;
    for y in &queued {
        let a: Vec<u16> = s.clone_dtoh(y)?.iter().map(|v| v.to_bits()).collect();
        let b: Vec<u16> = s
            .clone_dtoh(&queued[0])?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        if a != b {
            all_equal = false;
        }
    }
    anyhow::ensure!(
        all_equal,
        "back-to-back prefill outputs diverged: the stage mirror was rewritten before a queued copy completed"
    );
    let bytes = s.clone_dtoh(&scratch_buf.slice(first..end))?;
    let mut words: Vec<i32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| i32::from_ne_bytes(*v))
        .collect();
    let mut wanted = vec![0i32; experts];
    for &id in &ids {
        wanted[id as usize] += 1;
    }
    let (counts, active) = read_count_window(&words, experts)?;
    anyhow::ensure!(
        counts == wanted && active == ids.len() as u64,
        "count readback differs"
    );
    anyhow::ensure!(
        words[1] == i32::from_ne_bytes([0xa5; 4]),
        "count padding overwritten"
    );
    words[0] += 1;
    anyhow::ensure!(
        read_count_window(&words, experts).is_err(),
        "mismatched scan sentinel accepted"
    );
    eprintln!(
        "PASS prefill back-to-back outputs and {}-byte count window",
        bytes.len()
    );
    Ok(())
}
