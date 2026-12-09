/// Packed and fixed waves agree for coprime spans at 256 and 2048 scratch rows.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_packed_waves_gpu() -> Result<()> {
    for mode in ["wave-count", "compact-capacity"] {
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
            "packed guard {mode} exit={status}"
        );
        println!("PASS prefill_packed_wave_count_control mode={mode} child_exit=3");
    }
    for wave_rows in [256, 2048] {
        prefill_packed_waves(wave_rows, false)?;
    }
    prefill_packed_waves(256, true)?;
    Ok(())
}

fn prefill_packed_waves(wave_rows: usize, grouped: bool) -> Result<()> {
    use crate::backend::cuda::contracts::view;
    use crate::experts::{
        catalogue::{ExpertGeometry, ExpertLayout},
        plan::{ServiceCell, ServiceTable},
        span::{SpanPlan, SpanRates},
    };
    use crate::model_spec::ExpertFormat;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let first_wave_rows = 2 * wave_rows;
    let rows = first_wave_rows + 257;
    let mut fx = reference::fixture(MoeDims::minicpm47(rows), 19);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    // Confirm consecutive rows of fx.x carry distinct signal.
    for r in 0..rows - 1 {
        anyhow::ensure!(
            fx.x[r * hidden..(r + 1) * hidden] != fx.x[(r + 1) * hidden..(r + 2) * hidden],
            "fixture rows {r} and {} are identical",
            r + 1
        );
    }
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: experts as u32,
        hidden: hidden as u32,
        intermediate: inter as u32,
        top_k: top_k as u32,
    };
    let slot_bytes = ExpertLayout::new(ExpertFormat::Bf16, &geometry)?.slot_bytes();
    let native_layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
    let fp8_slot = native_layout
        .fp8_slot()
        .ok_or_else(|| anyhow::anyhow!("native FP8 descriptor missing"))?;
    let mut native = vec![0u8; native_layout.slot_bytes() as usize * experts];
    let mut k_swapped_native = vec![0u8; native_layout.slot_bytes() as usize * experts];
    for (op_idx, (op, n, k, code_range, scale_range)) in [
        ("gate", inter, hidden, &fp8_slot.gate, &fp8_slot.gate_scale),
        ("up", inter, hidden, &fp8_slot.up, &fp8_slot.up_scale),
        ("down", hidden, inter, &fp8_slot.down, &fp8_slot.down_scale),
    ]
    .into_iter()
    .enumerate()
    {
        for e in 0..20 {
            let base = e * native_layout.slot_bytes() as usize;
            for row in 0..n {
                let scale =
                    bf16::from_f32(0.015625 * (1 + ((e * 5 + op_idx * 3 + row * 11) % 13)) as f32);
                let scale_at = base + scale_range.start as usize + row * 2;
                native[scale_at..scale_at + 2].copy_from_slice(&scale.to_le_bytes());
                k_swapped_native[scale_at..scale_at + 2].copy_from_slice(&scale.to_le_bytes());
                for col in 0..k {
                    let half = (col >> 5) & 1;
                    let mag =
                        1u8 + ((e * 17 + op_idx * 13 + row * 7 + col * 11 + half * 23) % 72) as u8;
                    let sign = if (e + row + col + half) % 3 == 0 {
                        0x80u8
                    } else {
                        0u8
                    };
                    let code = sign | mag;
                    native[base + code_range.start as usize + row * k + col] = code;
                    let value = crate::fp8::effective_weight(code, scale);
                    if op == "down" {
                        fx.down[(e * hidden + row) * inter + col] = value;
                    } else {
                        let offset = usize::from(op == "up") * inter;
                        fx.gate_up[(e * 2 * inter + offset + row) * hidden + col] = value;
                    }
                }
                for col in 0..k {
                    k_swapped_native[base + code_range.start as usize + row * k + col] =
                        native[base + code_range.start as usize + row * k + (col ^ 32)];
                }
            }
        }
    }
    anyhow::ensure!(
        k_swapped_native != native,
        "stage k-half swap control must perturb FP8 weight codes"
    );

    let mut cells = Vec::new();
    for workers in [1u32, 2] {
        for r in [1u32, 16, 256, 1024] {
            for exp in [1u32, 2] {
                cells.push(ServiceCell {
                    workers,
                    rows: r,
                    experts: exp,
                    seconds: f64::from(r) * 0.01 * f64::from(exp) / f64::from(workers),
                });
            }
        }
    }
    let service = ServiceTable::new("packed_wave_test", cells)?;
    let rates = SpanRates {
        cpu_row_limit: 16,
        service: &service,
        h2d_bytes_per_second: 1e10,
    };

    // Four resident and four staged choices per row; the final 257 rows contain tile boundaries.
    let mut ids = vec![0i32; rows * top_k];
    let mut weights = vec![bf16::ZERO; rows * top_k];
    let mut counts = vec![0u32; experts];
    const WAVE0_RESIDENT: [i32; 4] = [9, 12, 13, 14];
    for r in 0..rows {
        for c in 0..top_k {
            let expert = if c < 4 {
                if r < first_wave_rows {
                    if r < 11 && c == 0 {
                        10
                    } else if r < 11 && c == 1 {
                        11
                    } else {
                        WAVE0_RESIDENT[(r + c) & 3]
                    }
                } else {
                    let u = r - first_wave_rows;
                    match c {
                        0 => {
                            if u < 256 {
                                0
                            } else {
                                8
                            }
                        }
                        1 => {
                            if u < 65 {
                                1
                            } else if u < 129 {
                                2
                            } else if u < 162 {
                                3
                            } else if u < 194 {
                                4
                            } else if u < 225 {
                                5
                            } else if u < 242 {
                                6
                            } else {
                                7
                            }
                        }
                        2 => {
                            if u == 0 {
                                7
                            } else {
                                9
                            }
                        }
                        _ => 12,
                    }
                }
            } else {
                16 + ((r * 5 + (c - 4)) % 4) as i32
            };
            ids[r * top_k + c] = expert;
            counts[expert as usize] += 1;
            weights[r * top_k + c] =
                bf16::from_f32(0.0625 + 0.015625 * ((r * 13 + c * 7) % 11) as f32);
        }
    }
    anyhow::ensure!(
        counts[0..=8] == [256, 65, 64, 33, 32, 31, 17, 16, 1]
            && counts[10] == 11
            && counts[11] == 11
            && counts[16] > 16,
        "expected boundary expert counts [256,65,64,33,32,31,17,16,1] and lane16=11: counts={:?}",
        &counts[..20]
    );
    let mut resident = vec![false; experts];
    for flag in &mut resident[..15] {
        *flag = true;
    }
    let mut plan = SpanPlan::new(&geometry, slot_bytes, 2, 2)?
        .with_resident_group_size(if grouped { 4 } else { geometry.experts })?;
    plan.update(&counts, &resident, rows as u32, wave_rows as u32, &rates)?;
    plan.pack_waves(&counts, &ids)?;
    anyhow::ensure!(
        grouped
            || (plan.cohort_waves(0)?
                == [
                    (0, first_wave_rows as u32, (wave_rows * top_k) as u32),
                    (first_wave_rows as u32, 257, 1028),
                ]
                && plan.cohort_waves(1)?.len() == 1),
        "packed wave geometry differs at wave_rows={wave_rows}: c0={:?} c1={:?}",
        plan.cohort_waves(0)?,
        plan.cohort_waves(1)?
    );
    anyhow::ensure!(
        !grouped || plan.resident_cohort_count() == 4,
        "grouped fixture must execute four resident cohorts"
    );

    let mut cpu_arithmetic = vec![false; experts];
    cpu_arithmetic[10] = true;
    cpu_arithmetic[11] = true;
    anyhow::ensure!(
        cpu_arithmetic[10] && !cpu_arithmetic[0] && !cpu_arithmetic[8] && !cpu_arithmetic[16],
        "expected both lane16 (true) and tensor-core GEMM (false) in cpu_arithmetic"
    );

    let ops = PrefillOps::new(&d.ctx, s, ExpertFormat::Bf16)?;
    let fp8_ops = PrefillOps::new(&d.ctx, s, ExpertFormat::Fp8W8a16)?;
    let total_cohorts = plan.resident_cohort_count() + plan.cohort_count() as usize;
    let cohort_sets: Vec<Vec<u32>> = plan
        .resident_cohorts()
        .chain(plan.cohorts())
        .map(<[u32]>::to_vec)
        .collect();
    let multi_cohort_slots = |gu_addrs: &[u64], dn_addrs: &[u64]| -> Result<DeviceSlots> {
        let mut gu_all = vec![0u64; total_cohorts * experts];
        let mut dn_all = vec![0u64; total_cohorts * experts];
        let valid_all = vec![1u32; total_cohorts * experts];
        let gen_all = vec![1u64; total_cohorts * experts];
        for (cohort, set) in cohort_sets.iter().enumerate() {
            for e in 0..experts {
                let idx = cohort * experts + e;
                let src = if set.contains(&(e as u32)) {
                    e
                } else {
                    (e + cohort + 1) % experts
                };
                gu_all[idx] = gu_addrs[src];
                dn_all[idx] = dn_addrs[src];
            }
        }
        device_slots(s, gu_all, dn_all, valid_all, gen_all)
    };
    let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _a) = gu.device_ptr(s);
    let (dn_ptr, _b) = dn.device_ptr(s);
    let bf16_gu_addrs: Vec<u64> = (0..experts as u64)
        .map(|e| gu_ptr + e * (2 * inter * hidden * 2) as u64)
        .collect();
    let bf16_dn_addrs: Vec<u64> = (0..experts as u64)
        .map(|e| dn_ptr + e * (hidden * inter * 2) as u64)
        .collect();
    let slots = multi_cohort_slots(&bf16_gu_addrs, &bf16_dn_addrs)?;
    let native_buf: CudaSlice<u8> = s.clone_htod(&native)?;
    let (native_base, _nb) = native_buf.device_ptr(s);
    let native_addrs: Vec<u64> = (0..experts as u64)
        .map(|e| native_base + e * native_layout.slot_bytes())
        .collect();
    let fp8_slots = multi_cohort_slots(&native_addrs, &native_addrs)?;
    let k_swapped_buf: CudaSlice<u8> = s.clone_htod(&k_swapped_native)?;
    let (k_swapped_base, _ksb) = k_swapped_buf.device_ptr(s);
    let k_swapped_addrs: Vec<u64> = (0..experts as u64)
        .map(|e| k_swapped_base + e * native_layout.slot_bytes())
        .collect();
    let k_swapped_slots = multi_cohort_slots(&k_swapped_addrs, &k_swapped_addrs)?;
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    // Scratch holds wave_rows * top_k assignments and span-wide position indices.
    let scratch_bytes =
        prefill_scratch_bytes(wave_rows, rows, top_k, experts, hidden, inter, None)?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };

    let x_dev: CudaSlice<bf16> = s.clone_htod(&fx.x[..rows * hidden])?;
    let ids_dev: CudaSlice<i32> = s.clone_htod(&ids)?;
    let weights_dev: CudaSlice<bf16> = s.clone_htod(&weights)?;
    let gens_dev: CudaSlice<u64> = s.clone_htod(&vec![1u64; rows * top_k])?;
    let cohort_masks: Vec<CudaSlice<u32>> = cohort_sets
        .iter()
        .map(|set| {
            let mask: Vec<u32> = ids
                .iter()
                .map(|&e| u32::from(set.contains(&(e as u32))))
                .collect();
            s.clone_htod(&mask).context("upload MoE gate mask")
        })
        .collect::<Result<_>>()?;
    let copy_event = d.ctx.new_event(None)?;
    let reader_event = d.ctx.new_event(None)?;

    let run_waves = |run_ops: &PrefillOps,
                     run_slots: &DeviceSlots,
                     run_fp8_slot: Option<&crate::experts::catalogue::Fp8Slot>,
                     packed: bool,
                     shift_first_packed_wave: bool,
                     corrupt_cohort_offset: bool|
     -> Result<(Vec<u16>, Vec<u32>)> {
        let contributions: CudaSlice<bf16> = s.alloc_zeros(rows * top_k * hidden)?;
        let done: CudaSlice<u32> = s.alloc_zeros(rows * top_k)?;
        for (cohort, active_dev) in cohort_masks.iter().enumerate() {
            if cohort > 0 {
                copy_event.record(s)?;
            }
            let table_offset = if corrupt_cohort_offset && cohort == 1 {
                cohort * experts + experts
            } else {
                cohort * experts
            };
            let waves: Vec<(u32, u32, Option<u32>)> = if packed {
                plan.cohort_waves(cohort)?
                    .iter()
                    .map(|&(base, w_rows, active)| (base, w_rows, Some(active)))
                    .collect()
            } else {
                let fixed_rows = if wave_rows == 2048 { 16 } else { wave_rows };
                (0..rows as u32)
                    .step_by(fixed_rows)
                    .map(|base| (base, (fixed_rows as u32).min(rows as u32 - base), None))
                    .collect()
            };
            for (w_idx, (base, w_rows, wave_active)) in waves.into_iter().enumerate() {
                let x_base = if shift_first_packed_wave && cohort == 0 && w_idx == 1 {
                    base - 1
                } else {
                    base
                };
                let b = base as usize;
                run_ops.prefill_contribute(
                    s,
                    MoePrefillContribute {
                        mask_from_slots: false,
                        expert_inter: inter as u32,
                        cpu_arithmetic: &cpu_arithmetic,
                        fp8_slot: run_fp8_slot,
                        wave: wave_active.map(|a| (cohort, base, a)),
                        wait_copy: (cohort > 0 && w_idx == 0).then_some(&copy_event),
                        reader_event: Some(&reader_event),
                        x: view(
                            &x_dev,
                            s,
                            x_base as usize * hidden,
                            [w_rows, hidden as u32],
                            [hidden as u64, 1],
                        )?,
                        ids: view(
                            &ids_dev,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?,
                        weights: view(
                            &weights_dev,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?,
                        active: view(
                            active_dev,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?,
                        assignment_gen: Some(view(
                            &gens_dev,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?),
                        slots_gate_up: view(
                            &run_slots.gu_dev,
                            s,
                            table_offset,
                            [experts as u32],
                            [1],
                        )?,
                        slots_down: view(
                            &run_slots.dn_dev,
                            s,
                            table_offset,
                            [experts as u32],
                            [1],
                        )?,
                        slot_valid: view(&run_slots.valid, s, table_offset, [experts as u32], [1])?,
                        slot_generation: view(
                            &run_slots.generation,
                            s,
                            table_offset,
                            [experts as u32],
                            [1],
                        )?,
                        slots_gate_up_host: &run_slots.gu_host
                            [table_offset..table_offset + experts],
                        slots_down_host: &run_slots.dn_host[table_offset..table_offset + experts],
                        shared_gate: testing::dense(&shared.sg, s, inter as u32, hidden as u32)?,
                        shared_up: testing::dense(&shared.su, s, inter as u32, hidden as u32)?,
                        shared_down: testing::dense(&shared.sd, s, hidden as u32, inter as u32)?,
                        shared_expert_gate: Some(testing::view(
                            &shared.seg,
                            s,
                            [hidden as u32],
                            [1],
                        )?),
                        contributions: view(
                            &contributions,
                            s,
                            b * top_k * hidden,
                            [w_rows, top_k as u32, hidden as u32],
                            [(top_k * hidden) as u64, hidden as u64, 1],
                        )?,
                        done: TensorMut(view(
                            &done,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?),
                    },
                    &scratch,
                )?;
            }
        }
        s.synchronize()?;
        let bits = s
            .clone_dtoh(&contributions)?
            .into_iter()
            .map(|v| v.to_bits())
            .collect();
        let done_host = s.clone_dtoh(&done)?;
        Ok((bits, done_host))
    };

    let bf16_bits = if wave_rows == 256 {
        let (fixed_bits, fixed_done) = run_waves(&ops, &slots, None, false, false, false)?;
        let (packed_bits, packed_done) = run_waves(&ops, &slots, None, true, false, false)?;
        anyhow::ensure!(
            fixed_done.iter().all(|&d| d == 1) && packed_done.iter().all(|&d| d == 1),
            "incomplete done bits in fixed or packed wave run"
        );
        let diff_bits = fixed_bits
            .iter()
            .zip(&packed_bits)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "prefill_packed_waves_gpu bf16 rows={rows} cohorts={total_cohorts} c0_waves={} c1_waves={} diff_bits={diff_bits}",
            plan.cohort_waves(0)?.len(),
            plan.cohort_waves(1)?.len()
        );
        anyhow::ensure!(
            diff_bits == 0,
            "packed waves diverged from forced {wave_rows}-row waves: diff_bits={diff_bits}"
        );
        Some((fixed_bits, packed_bits))
    } else {
        None
    };

    let (fp8_fixed_bits, fp8_fixed_done) =
        run_waves(&fp8_ops, &fp8_slots, Some(fp8_slot), false, false, false)?;
    let (fp8_packed_bits, fp8_packed_done) =
        run_waves(&fp8_ops, &fp8_slots, Some(fp8_slot), true, false, false)?;
    anyhow::ensure!(
        fp8_fixed_done.iter().all(|&d| d == 1) && fp8_packed_done.iter().all(|&d| d == 1),
        "incomplete done bits in FP8 fixed or packed wave run"
    );
    let fp8_wave_diff = fp8_fixed_bits
        .iter()
        .zip(&fp8_packed_bits)
        .filter(|(a, b)| a != b)
        .count();
    let fp8_vs_bf16_diff = bf16_bits.as_ref().map(|(_, packed)| {
        fp8_packed_bits
            .iter()
            .zip(packed)
            .filter(|(a, b)| a != b)
            .count()
    });
    eprintln!(
        "prefill_packed_waves_gpu fp8 rows={rows} wave_rows={wave_rows} acts={:?} fp8_wave_diff_bits={fp8_wave_diff} fp8_vs_bf16_diff_bits={fp8_vs_bf16_diff:?}",
        &counts[0..=8]
    );
    anyhow::ensure!(
        fp8_wave_diff == 0 && fp8_vs_bf16_diff.is_none_or(|diff| diff == 0),
        "FP8 packed waves diverged: fp8_wave_diff={fp8_wave_diff} fp8_vs_bf16_diff={fp8_vs_bf16_diff:?}"
    );

    if let Some((fixed_bits, packed_bits)) = bf16_bits {
        // Control 0 (Step 2B): swap the two k-halves (col ^ 32) of each 64-K stage in FP8 codes; must FAIL (>0 differing bits).
        let (k_swapped_bits, _) = run_waves(
            &fp8_ops,
            &k_swapped_slots,
            Some(fp8_slot),
            true,
            false,
            false,
        )?;
        let k_swap_diff = fp8_packed_bits
            .iter()
            .zip(&k_swapped_bits)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "prefill_packed_waves_gpu fp8 stage k-half swap control k_swap_diff_bits={k_swap_diff} DETECTED"
        );
        anyhow::ensure!(
            k_swap_diff > 0,
            "FP8 stage k-half swap control was not detected"
        );

        if !grouped {
            // Control 1: plant an off-by-one wave base (shifted by 1 row); must FAIL (>0 differing bits).
            let (shifted_bits, _) = run_waves(&ops, &slots, None, true, true, false)?;
            let shifted_diff = fixed_bits
                .iter()
                .zip(&shifted_bits)
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "prefill_packed_waves_gpu off-by-one base control shifted_diff_bits={shifted_diff} DETECTED"
            );
            anyhow::ensure!(
                shifted_diff > 0,
                "off-by-one wave base control was not detected"
            );
        }

        // Control 3 (Step 2C): corrupted cohort slice offset (cohort * experts + experts); must FAIL (>0 differing bits).
        let (corrupted_cohort_bits, _) = run_waves(&ops, &slots, None, true, false, true)?;
        let cohort_offset_diff = packed_bits
            .iter()
            .zip(&corrupted_cohort_bits)
            .filter(|(a, b)| a != b)
            .count();
        let (fp8_corrupted_cohort_bits, _) =
            run_waves(&fp8_ops, &fp8_slots, Some(fp8_slot), true, false, true)?;
        let fp8_cohort_offset_diff = fp8_packed_bits
            .iter()
            .zip(&fp8_corrupted_cohort_bits)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "prefill_packed_waves_gpu cohort offset control bf16_diff_bits={cohort_offset_diff} fp8_diff_bits={fp8_cohort_offset_diff} DETECTED"
        );
        anyhow::ensure!(
            cohort_offset_diff > 0 && fp8_cohort_offset_diff > 0,
            "corrupted cohort slice offset control was not detected: bf16={cohort_offset_diff} fp8={fp8_cohort_offset_diff}"
        );
    }

    Ok(())
}

/// Deterministic unit-interval sample stream.
fn next_sample(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as f32) / 8388608.0 - 1.0
}

/// The routed sum of one row in the given expert order, FP32 per element.
fn routed_row_sum(
    contributions: &[bf16],
    row: usize,
    top_k: usize,
    hidden: usize,
    order: &[usize],
) -> Vec<f32> {
    let mut acc = vec![0.0f32; hidden];
    for &choice in order {
        let src = &contributions[(row * top_k + choice) * hidden..][..hidden];
        for d in 0..hidden {
            acc[d] += src[d].to_f32();
        }
    }
    acc
}

/// The fused combine group against the unfused kernel sequence: the shared
/// scale, the combine and the residual add read as one in-place launch.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn moe_combine_residual_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let combine = CombineOps::new(&d.ctx)?;
    let norm = cubin::module(&d.ctx, "norm")?;
    let residual_kernel = norm.load_function("residual")?;
    // The MiniCPM-V text tower MoE hidden extent and top_k.
    let (rows, top_k, hidden) = (512usize, 8usize, 2048usize);
    let count = rows * hidden;
    let mut state = 0x5eed_1234_u64;
    let mut samples = |n: usize| -> Vec<bf16> {
        (0..n)
            .map(|_| bf16::from_f32(next_sample(&mut state)))
            .collect()
    };
    let contributions_host = samples(rows * top_k * hidden);
    let shared_out_host = samples(count);
    let x_host = samples(count);
    let seg_host = samples(hidden);
    let residual_host = samples(count);
    let routed_host = samples(count);
    // Distinct expert ids per row, ascending order a permutation of the choices.
    let ids_host: Vec<i32> = (0..rows * top_k)
        .map(|i| ((i / top_k) * 7 + (i % top_k) * 13) as i32 % 256)
        .collect();
    // Every fifth choice of every row stays inactive.
    let active_host: Vec<u32> = (0..rows * top_k)
        .map(|i| u32::from((i / top_k + i % top_k) % 5 != 0))
        .collect();

    let contributions = testing::upload(s, contributions_host.clone())?;
    let shared_out = testing::upload(s, shared_out_host.clone())?;
    let x = testing::upload(s, x_host.clone())?;
    let seg = testing::upload(s, seg_host.clone())?;
    let routed_in = testing::upload(s, routed_host.clone())?;
    let ids = testing::upload(s, ids_host.clone())?;
    let active = testing::upload(s, active_host.clone())?;
    let done = testing::upload(s, active_host.clone())?;
    let contributions_view = testing::view(
        &contributions,
        s,
        [rows as u32, top_k as u32, hidden as u32],
        [(top_k * hidden) as u64, hidden as u64, 1],
    )?;
    let ids_view = testing::dense(&ids, s, rows as u32, top_k as u32)?;
    let active_view = testing::dense(&active, s, rows as u32, top_k as u32)?;
    let done_view = testing::dense(&done, s, rows as u32, top_k as u32)?;
    let shared_out_view = testing::dense(&shared_out, s, rows as u32, hidden as u32)?;
    let x_view = testing::dense(&x, s, rows as u32, hidden as u32)?;
    let seg_view = testing::view(&seg, s, [hidden as u32], [1])?;

    // The unfused sequence: the shared scale, the combine and the residual add.
    let scale: CudaSlice<bf16> = s.alloc_zeros(rows)?;
    let mut scale_view = testing::dense_mut(&scale, s, rows as u32, 1)?;
    combine.shared_scale(s, x_view, seg_view, &mut scale_view)?;
    let combined: CudaSlice<bf16> = s.alloc_zeros(count)?;
    combine.combine(
        s,
        &MoeCombine {
            ids: ids_view,
            final_active: active_view,
            done: done_view,
            contributions: contributions_view,
            shared_out: shared_out_view,
            x: x_view,
            shared_expert_gate: Some(seg_view),
            scale: Some(scale_view),
            y: testing::dense_mut(&combined, s, rows as u32, hidden as u32)?,
        },
    )?;
    let mut expected: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&residual_host, &mut expected)?;
    unsafe {
        s.launch_builder(&residual_kernel)
            .arg(&mut expected)
            .arg(&combined)
            .arg(&(i32::try_from(count)?))
            .launch(crate::backend::cuda::ops::flat(count))?;
    }
    s.synchronize()?;

    // The fused combine writes the residual in place.
    let mut fused: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&residual_host, &mut fused)?;
    combine.combine_residual(
        s,
        &MoeCombineResidual {
            ids: ids_view,
            final_active: active_view,
            done: done_view,
            contributions: contributions_view,
            shared_out: shared_out_view,
            x: x_view,
            shared_expert_gate: Some(seg_view),
            residual: Some(testing::dense_mut(&fused, s, rows as u32, hidden as u32)?),
            y_out: None,
        },
        1,
    )?;
    s.synchronize()?;
    let expected_host = s.clone_dtoh(&expected)?;
    let fused_host = s.clone_dtoh(&fused)?;
    let mismatches = expected_host
        .iter()
        .zip(&fused_host)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        mismatches == 0,
        "fused combine_residual differs from the unfused sequence in {mismatches} of {count} values"
    );

    // The fused peer join against the unfused join and residual add.
    let joined: CudaSlice<bf16> = s.alloc_zeros(count)?;
    combine.join_routed(
        s,
        &MoeJoinRouted {
            routed_in: testing::dense(&routed_in, s, rows as u32, hidden as u32)?,
            shared_out: shared_out_view,
            scale: Some(testing::dense(&scale, s, rows as u32, 1)?),
            y: testing::dense_mut(&joined, s, rows as u32, hidden as u32)?,
        },
    )?;
    let mut expected_join: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&residual_host, &mut expected_join)?;
    unsafe {
        s.launch_builder(&residual_kernel)
            .arg(&mut expected_join)
            .arg(&joined)
            .arg(&(i32::try_from(count)?))
            .launch(crate::backend::cuda::ops::flat(count))?;
    }
    let mut fused_join: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&residual_host, &mut fused_join)?;
    combine.join_routed_residual(
        s,
        &MoeJoinRoutedResidual {
            routed_in: testing::dense(&routed_in, s, rows as u32, hidden as u32)?,
            shared_out: shared_out_view,
            x: x_view,
            shared_expert_gate: Some(seg_view),
            residual: Some(testing::dense_mut(
                &fused_join,
                s,
                rows as u32,
                hidden as u32,
            )?),
            y_out: None,
        },
        1,
    )?;
    s.synchronize()?;
    let expected_join_host = s.clone_dtoh(&expected_join)?;
    let fused_join_host = s.clone_dtoh(&fused_join)?;
    let join_mismatches = expected_join_host
        .iter()
        .zip(&fused_join_host)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        join_mismatches == 0,
        "fused join_routed_residual differs from the unfused sequence in {join_mismatches} of {count} values"
    );

    // The routed sum against the ascending expert order on the host.
    let routed_out: CudaSlice<bf16> = s.alloc_zeros(count)?;
    combine.combine_routed_prefill(
        s,
        &MoeCombineRouted {
            ids: ids_view,
            final_active: active_view,
            done: done_view,
            contributions: contributions_view,
            routed_out: testing::dense_mut(&routed_out, s, rows as u32, hidden as u32)?,
        },
    )?;
    s.synchronize()?;
    let routed_host_bits = s.clone_dtoh(&routed_out)?;
    let mut descending_rows = 0usize;
    for row in 0..rows {
        let mut order: Vec<usize> = (0..top_k)
            .filter(|&choice| active_host[row * top_k + choice] == 1)
            .collect();
        order.sort_by_key(|&choice| ids_host[row * top_k + choice]);
        let ascending = routed_row_sum(&contributions_host, row, top_k, hidden, &order);
        let mut reverse = order.clone();
        reverse.reverse();
        let descending = routed_row_sum(&contributions_host, row, top_k, hidden, &reverse);
        let mut ascending_mismatch = 0usize;
        let mut descending_mismatch = 0usize;
        for ((got, ascending), descending) in routed_host_bits[row * hidden..(row + 1) * hidden]
            .iter()
            .zip(&ascending)
            .zip(&descending)
        {
            if got.to_bits() != bf16::from_f32(*ascending).to_bits() {
                ascending_mismatch += 1;
            }
            if got.to_bits() != bf16::from_f32(*descending).to_bits() {
                descending_mismatch += 1;
            }
        }
        anyhow::ensure!(
            ascending_mismatch == 0,
            "routed row {row} differs from the ascending oracle in {ascending_mismatch} of {hidden} values"
        );
        if descending_mismatch > 0 {
            descending_rows += 1;
        }
    }
    let _ = descending_rows;
    // Order sensitivity of the comparator itself: an adversarial row whose
    // FP32 routed sum rounds differently by accumulation order.
    {
        let mut adversarial = vec![bf16::ZERO; 4 * 2];
        let big = bf16::from_f32(16_777_216.0);
        for d in 0..2 {
            adversarial[d] = big;
            adversarial[2 + d] = bf16::from_f32(1.0);
            adversarial[4 + d] = bf16::from_f32(-big.to_f32());
            adversarial[6 + d] = bf16::from_f32(1.0);
        }
        let ascending = routed_row_sum(&adversarial, 0, 4, 2, &[0, 1, 2, 3]);
        let descending = routed_row_sum(&adversarial, 0, 4, 2, &[3, 2, 1, 0]);
        let differ = (0..2)
            .filter(|&d| ascending[d].to_bits() != descending[d].to_bits())
            .count();
        anyhow::ensure!(
            differ > 0,
            "the comparator cannot distinguish accumulation order (adversarial row identical)"
        );
    }

    // Negative control: a perturbed residual lane must move and leave the
    // other lanes untouched.
    let mut perturbed_host = residual_host.clone();
    perturbed_host[7] = bf16::from_f32(perturbed_host[7].to_f32() * 0.5 + 0.25);
    let mut perturbed: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&perturbed_host, &mut perturbed)?;
    combine.combine_residual(
        s,
        &MoeCombineResidual {
            ids: ids_view,
            final_active: active_view,
            done: done_view,
            contributions: contributions_view,
            shared_out: shared_out_view,
            x: x_view,
            shared_expert_gate: Some(seg_view),
            residual: Some(testing::dense_mut(
                &perturbed,
                s,
                rows as u32,
                hidden as u32,
            )?),
            y_out: None,
        },
        1,
    )?;
    s.synchronize()?;
    let perturbed_bits = s.clone_dtoh(&perturbed)?;
    let moved: Vec<usize> = (0..count)
        .filter(|&index| perturbed_bits[index].to_bits() != fused_host[index].to_bits())
        .collect();
    anyhow::ensure!(
        moved == vec![7],
        "the perturbed residual lane moved {moved:?} instead of the perturbed lane alone"
    );
    Ok(())
}

fn check_combine_residual_shape(
    s: &Arc<CudaStream>,
    combine: &CombineOps,
    dims: (usize, usize, usize),
    gated: bool,
    hidden_blocks: usize,
) -> Result<()> {
    use crate::backend::cuda::contracts::view;
    let (rows, top_k, hidden) = dims;
    let stride_x = hidden;
    let mut ids_h = Vec::with_capacity(rows * top_k);
    let mut active_h = Vec::with_capacity(rows * top_k);
    for r in 0..rows {
        for c in 0..top_k {
            ids_h.push(((r * 17 + c * 31 + 5) % 251) as i32);
            active_h.push(u32::from((r + c) % 5 != 0));
        }
    }
    let contrib_h: Vec<bf16> = (0..rows * top_k * hidden)
        .map(|i| bf16::from_f32(((i * 37 % 257) as f32 - 128.0) / 128.0))
        .collect();
    let shared_h: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i * 53 % 241) as f32 - 120.0) / 96.0))
        .collect();
    let x_padded_h: Vec<bf16> = (0..rows * stride_x)
        .map(|i| bf16::from_f32(((i * 71 % 233) as f32 - 116.0) / 64.0))
        .collect();
    let seg_h: Vec<bf16> = (0..hidden)
        .map(|i| bf16::from_f32(((i * 19 % 199) as f32 - 99.0) / 256.0))
        .collect();
    let res_init_h: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i * 43 % 229) as f32 - 114.0) / 32.0))
        .collect();

    let ids_d = s.clone_htod(&ids_h)?;
    let active_d = s.clone_htod(&active_h)?;
    let done_d = s.clone_htod(&active_h)?;
    let contrib_d = s.clone_htod(&contrib_h)?;
    let shared_d = s.clone_htod(&shared_h)?;
    let x_d = s.clone_htod(&x_padded_h)?;
    let seg_d = s.clone_htod(&seg_h)?;
    let x_view = view(
        &x_d,
        s,
        0,
        [rows as u32, hidden as u32],
        [stride_x as u64, 1],
    )?;
    let seg_view = testing::view(&seg_d, s, [hidden as u32], [1])?;

    let scale_d: CudaSlice<bf16> = s.alloc_zeros(rows)?;
    let mut scale_view = testing::dense_mut(&scale_d, s, rows as u32, 1)?;
    if gated {
        combine.shared_scale(s, x_view, seg_view, &mut scale_view)?;
    }
    let y_ref_d: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    combine.combine(
        s,
        &MoeCombine {
            ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
            done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &contrib_d,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
            x: x_view,
            shared_expert_gate: gated.then_some(seg_view),
            scale: gated.then_some(scale_view),
            y: testing::dense_mut(&y_ref_d, s, rows as u32, hidden as u32)?,
        },
    )?;
    s.synchronize()?;
    let y_ref = s.clone_dtoh(&y_ref_d)?;
    let res_ref: Vec<bf16> = res_init_h
        .iter()
        .zip(&y_ref)
        .map(|(&r, &y)| bf16::from_f32(r.to_f32() + y.to_f32()))
        .collect();

    {
        let res_d = s.clone_htod(&res_init_h)?;
        combine.combine_residual(
            s,
            &MoeCombineResidual {
                ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
                final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
                done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
                contributions: testing::view(
                    &contrib_d,
                    s,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                )?,
                shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
                x: x_view,
                shared_expert_gate: gated.then_some(seg_view),
                residual: Some(testing::dense_mut(&res_d, s, rows as u32, hidden as u32)?),
                y_out: None,
            },
            hidden_blocks as u32,
        )?;
        s.synchronize()?;
        let got_res = s.clone_dtoh(&res_d)?;
        let res_bad = got_res
            .iter()
            .zip(&res_ref)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if res_bad > 0 {
            let first = got_res
                .iter()
                .zip(&res_ref)
                .position(|(a, b)| a.to_bits() != b.to_bits())
                .unwrap();
            let scales = s.clone_dtoh(&scale_d)?;
            let zeros = s.alloc_zeros::<bf16>(rows * top_k * hidden)?;
            let ones = s.clone_htod(&vec![bf16::ONE; rows * hidden])?;
            let diagnostic = s.alloc_zeros::<bf16>(rows * hidden)?;
            combine.combine_residual(
                s,
                &MoeCombineResidual {
                    ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
                    final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
                    done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
                    contributions: testing::view(
                        &zeros,
                        s,
                        [rows as u32, top_k as u32, hidden as u32],
                        [(top_k * hidden) as u64, hidden as u64, 1],
                    )?,
                    shared_out: testing::dense(&ones, s, rows as u32, hidden as u32)?,
                    x: x_view,
                    shared_expert_gate: gated.then_some(seg_view),
                    residual: None,
                    y_out: Some(testing::dense_mut(
                        &diagnostic,
                        s,
                        rows as u32,
                        hidden as u32,
                    )?),
                },
                hidden_blocks as u32,
            )?;
            let scale_fused = s.clone_dtoh(&diagnostic)?;
            eprintln!(
                "COMBINE_DIAGNOSTIC row={} column={} initial={} y_ref={} actual={} expected={} scale_separate={} scale_fused={} scale_bit_differences={}",
                first / hidden,
                first % hidden,
                res_init_h[first],
                y_ref[first],
                got_res[first],
                res_ref[first],
                scales[first / hidden],
                scale_fused[first],
                scale_fused
                    .iter()
                    .enumerate()
                    .filter(|(i, value)| value.to_bits() != scales[*i / hidden].to_bits())
                    .count()
            );
        }
        anyhow::ensure!(
            res_bad == 0,
            "combine_residual mismatch hidden={hidden} gated={gated}: {res_bad}"
        );
    }

    {
        let y_fused_d = s.alloc_zeros(rows * hidden)?;
        combine.combine_residual(
            s,
            &MoeCombineResidual {
                ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
                final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
                done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
                contributions: testing::view(
                    &contrib_d,
                    s,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                )?,
                shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
                x: x_view,
                shared_expert_gate: gated.then_some(seg_view),
                residual: None,
                y_out: Some(testing::dense_mut(
                    &y_fused_d,
                    s,
                    rows as u32,
                    hidden as u32,
                )?),
            },
            hidden_blocks as u32,
        )?;
        s.synchronize()?;
        let got_y = s.clone_dtoh(&y_fused_d)?;
        let y_bad = got_y
            .iter()
            .zip(&y_ref)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        anyhow::ensure!(
            y_bad == 0,
            "combine_residual y_out mismatch hidden={hidden} gated={gated}: {y_bad}"
        );
    }

    let routed_d: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    combine.combine_routed_prefill(
        s,
        &MoeCombineRouted {
            ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
            done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &contrib_d,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            routed_out: testing::dense_mut(&routed_d, s, rows as u32, hidden as u32)?,
        },
    )?;
    let res_join_d = s.clone_htod(&res_init_h)?;
    combine.join_routed_residual(
        s,
        &MoeJoinRoutedResidual {
            routed_in: testing::dense(&routed_d, s, rows as u32, hidden as u32)?,
            shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
            x: x_view,
            shared_expert_gate: gated.then_some(seg_view),
            residual: Some(testing::dense_mut(
                &res_join_d,
                s,
                rows as u32,
                hidden as u32,
            )?),
            y_out: None,
        },
        hidden_blocks as u32,
    )?;
    s.synchronize()?;
    let join_res = s.clone_dtoh(&res_join_d)?;
    let join_res_bad = join_res
        .iter()
        .zip(&res_ref)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        join_res_bad == 0,
        "join_routed_residual mismatch hidden={hidden} gated={gated}: res={join_res_bad}"
    );

    let y_join_d = s.alloc_zeros(rows * hidden)?;
    combine.join_routed_residual(
        s,
        &MoeJoinRoutedResidual {
            routed_in: testing::dense(&routed_d, s, rows as u32, hidden as u32)?,
            shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
            x: x_view,
            shared_expert_gate: gated.then_some(seg_view),
            residual: None,
            y_out: Some(testing::dense_mut(
                &y_join_d,
                s,
                rows as u32,
                hidden as u32,
            )?),
        },
        hidden_blocks as u32,
    )?;
    s.synchronize()?;
    let join_y = s.clone_dtoh(&y_join_d)?;
    let join_y_bad = join_y
        .iter()
        .zip(&y_ref)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        join_y_bad == 0,
        "join_routed_residual y_out mismatch hidden={hidden} gated={gated}: {join_y_bad}"
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_combine_residual_and_routed_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let source: CudaSlice<bf16> = s.alloc_zeros(8)?;
    let mut destination: CudaSlice<bf16> = s.alloc_zeros(8)?;
    assert!(
        crate::backend::cuda::copy::columns(
            s,
            &source,
            &mut destination,
            crate::backend::cuda::copy::Rect {
                rows: 0,
                width: 8,
                src_pitch: 8,
                src_col: 0,
                dst_pitch: 8,
                dst_col: 0,
            },
        )
        .is_err()
    );
    let combine = CombineOps::new(&d.ctx)?;
    for dims in [(37, 8, 2048), (257, 8, 2048), (19, 8, 260)] {
        for gated in [true, false] {
            check_combine_residual_shape(s, &combine, dims, gated, 1)?;
            check_combine_residual_shape(s, &combine, dims, gated, dims.2.div_ceil(256))?;
        }
    }
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let rows = 37usize;
    let fx = reference::fixture(MoeDims::minicpm47(rows), 11);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let setup = child_setup(s, &fx, vec![1u64; experts])?;
    let mut ids = vec![0i32; rows * top_k];
    let mut weights = vec![bf16::ZERO; rows * top_k];
    for r in 0..rows {
        let routed = reference::route_row(&fx, r);
        ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
        weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
    }
    let active = all_active(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let cohort = CohortBufs {
        contributions: s.alloc_zeros(rows * top_k * hidden)?,
        done: s.alloc_zeros(rows * top_k)?,
    };
    let bufs = case_bufs(s, &fx, rows, &ids, &active, &weights, &gens)?;
    ops.prefill_contribute(
        s,
        contribute_input(s, &fx, rows, &bufs, &setup.slots, &setup.shared, &cohort)?,
        &setup.scratch,
    )?;
    let y_standalone: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    ops.prefill_finish(
        s,
        MoePrefillFinish {
            expert_inter: inter as u32,
            x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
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
            shared_gate: testing::dense(&setup.shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&setup.shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&setup.shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&setup.shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&y_standalone, s, rows as u32, hidden as u32)?,
        },
        &setup.scratch,
    )?;
    let res_init: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i * 61 % 251) as f32 - 125.0) / 32.0))
        .collect();
    let res_inplace = s.clone_htod(&res_init)?;
    ops.prefill_finish_residual(
        s,
        MoePrefillFinish {
            expert_inter: inter as u32,
            x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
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
            shared_gate: testing::dense(&setup.shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&setup.shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&setup.shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&setup.shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&res_inplace, s, rows as u32, hidden as u32)?,
        },
        &setup.scratch,
    )?;
    let routed_buf: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    ops.combine_routed(
        s,
        &MoeCombineRouted {
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
            done: testing::view(
                &cohort.done,
                s,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?,
            contributions: testing::view(
                &cohort.contributions,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            routed_out: testing::dense_mut(&routed_buf, s, rows as u32, hidden as u32)?,
        },
    )?;
    let res_routed = s.clone_htod(&res_init)?;
    ops.prefill_finish_routed_residual(
        s,
        MoePrefillFinish {
            expert_inter: inter as u32,
            x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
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
            shared_gate: testing::dense(&setup.shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&setup.shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&setup.shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&setup.shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&res_routed, s, rows as u32, hidden as u32)?,
        },
        testing::dense(&routed_buf, s, rows as u32, hidden as u32)?,
        &setup.scratch,
    )?;
    s.synchronize()?;
    let y_host = s.clone_dtoh(&y_standalone)?;
    let expected_res: Vec<bf16> = res_init
        .iter()
        .zip(&y_host)
        .map(|(&r, &y)| bf16::from_f32(r.to_f32() + y.to_f32()))
        .collect();
    let got_inplace = s.clone_dtoh(&res_inplace)?;
    let got_routed = s.clone_dtoh(&res_routed)?;
    let inplace_bad = got_inplace
        .iter()
        .zip(&expected_res)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let routed_bad = got_routed
        .iter()
        .zip(&expected_res)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        inplace_bad == 0 && routed_bad == 0,
        "prefill_finish residual mismatch inplace={inplace_bad} routed={routed_bad}"
    );
    let mut perturbed_init = res_init;
    perturbed_init[hidden + 7] = bf16::from_f32(perturbed_init[hidden + 7].to_f32() + 1.0);
    let res_perturbed = s.clone_htod(&perturbed_init)?;
    ops.prefill_finish_residual(
        s,
        MoePrefillFinish {
            expert_inter: inter as u32,
            x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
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
            shared_gate: testing::dense(&setup.shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&setup.shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&setup.shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&setup.shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&res_perturbed, s, rows as u32, hidden as u32)?,
        },
        &setup.scratch,
    )?;
    s.synchronize()?;
    let got_perturbed = s.clone_dtoh(&res_perturbed)?;
    let perturbed_diff = got_perturbed
        .iter()
        .zip(&expected_res)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        perturbed_diff == 1,
        "perturbed residual negative control expected 1 differing word, got {perturbed_diff}"
    );
    println!(
        "PASS prefill_combine_residual_and_routed rows={rows} hidden={hidden} inplace_bad=0 routed_bad=0 control_diff={perturbed_diff}"
    );
    Ok(())
}

#[test]
#[ignore = "GPU window; frozen Clover MoE reference required"]
fn clover_moe_fp32_residency_cohorts_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let fixture = reference::CloverMoeFixture::open()?;
    let device = crate::backend::cuda::Device::new(0)?;
    let mut defects = 0;
    for case in fixture.table["moe_cases"]
        .as_array()
        .context("MoE cases missing")?
    {
        defects += clover_layer_cohorts(&device, &fixture, case)?;
    }
    println!(
        "CLOVER_COHORTS {} cases={} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        fixture.table["moe_cases"].as_array().unwrap().len()
    );
    anyhow::ensure!(defects == 0, "Clover cohort defects={defects}");
    Ok(())
}

fn clover_layer_cohorts(
    device: &crate::backend::cuda::Device,
    fixture: &reference::CloverMoeFixture,
    case: &serde_json::Value,
) -> Result<usize> {
    use super::route::{BlockRouteBindings, BlockRoutePlan, RouteOps};
    use crate::cpu::expert_ffn::{
        Assignment, ExpertBoundaries, ExpertPool, ExpertWeights, Form, Job, Shape,
    };
    use crate::experts::{
        arena::HostBlocks,
        catalogue::{ExpertGeometry, ExpertLayout},
        plan::ParticipantTable,
    };
    use crate::model_spec::{ExpertFormat, RoutedWeightBoundary, SwigluRounding};
    use anyhow::ensure;
    let s = &device.stream;
    let tag = case["tag"].as_str().context("MoE tag missing")?;
    let weight_tag = case["weights_tag"]
        .as_str()
        .context("weights tag missing")?;
    let selected: Vec<usize> = case["experts"]
        .as_array()
        .context("experts missing")?
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 256,
        hidden: 2048,
        intermediate: 512,
        top_k: 8,
    };
    let layout = ExpertLayout::new(ExpertFormat::Bf16, &geometry)?;
    let slot_words = layout.slot_bytes() as usize / 2;
    let shape = Shape::new(2048, 512)?;
    let host = HostBlocks::new(selected.len() as u32, slot_words)?;
    let mut experts = Vec::new();
    for (compact, &expert) in selected.iter().enumerate() {
        let gu = fixture.bf16(&format!("{weight_tag}.expert{expert}.gate_up_proj"))?;
        let down = fixture.bf16(&format!("{weight_tag}.expert{expert}.down_proj"))?;
        ensure!(
            gu.len() == 2 * 512 * 2048 && down.len() == 2048 * 512,
            "Runner FAIL expert layout"
        );
        let mut claim = host.claim(compact as u32)?;
        let target = claim.slice()?;
        target[..gu.len()].copy_from_slice(&gu);
        target[gu.len()..].copy_from_slice(&down);
        experts.push(ExpertWeights::from_slot(
            shape,
            host.block_range(compact as u32)?,
            &layout,
        )?);
    }
    let x_host = fixture.bf16(&format!("{tag}.x"))?;
    ensure!(x_host.len() == 32 * 2048, "Runner FAIL production rows");
    let x = s.clone_htod(&x_host)?;
    let x_cpu = s.clone_dtoh(&x)?;
    ensure!(x_cpu == x_host, "Runner FAIL CPU cohort input transfer");
    let router = s.clone_htod(&fixture.bf16(&format!("{weight_tag}.gate.weight"))?)?;
    let logits = s.alloc_zeros::<bf16>(32 * 256)?;
    let valid = s.clone_htod(&[1i32; 32])?;
    let ids = s.alloc_zeros::<i32>(32 * 8)?;
    let weights = s.alloc_zeros::<f32>(32 * 8)?;
    let allowed = s.alloc_zeros::<u32>(256)?;
    let route_scratch = s.alloc_zeros::<u8>(32 * 256 * 4)?;
    let route = RouteOps::new(&device.ctx, s, 256, 32)?;
    route.logits_bf16(
        testing::dense(&x, s, 32, 2048)?,
        testing::dense(&router, s, 256, 2048)?,
        &mut testing::dense_mut(&logits, s, 32, 256)?,
    )?;
    let plan = BlockRoutePlan::prepare(
        &device.ctx,
        BlockRouteBindings {
            logits: testing::dense(&logits, s, 32, 256)?,
            valid: testing::view(&valid, s, [32], [1])?,
            ids: testing::dense_mut(&ids, s, 32, 8)?,
            weights: testing::dense_mut(&weights, s, 32, 8)?,
            allowed: testing::mut_view(&allowed, s, [256], [1])?,
        },
        Scratch {
            ptr: route_scratch.device_ptr(s).0,
            bytes: route_scratch.len() as u64,
        },
        case["top_p"].as_f64().map(|p| p as f32),
    )?;
    plan.run(s)?;
    let reference_logits = fixture.values(&format!("{tag}.logits"))?;
    let native_logits = s.clone_dtoh(&logits)?;
    let logit_bits_bad = native_logits
        .iter()
        .zip(&reference_logits)
        .filter(|(a, b)| a.to_bits() != bf16::from_f32(**b).to_bits())
        .count();
    let (logit_delta, _) = crate::verify::max_abs_rmse(
        &format!("moe.clover.{tag}.logits"),
        &native_logits,
        &reference_logits,
    )?;
    let mut margin = f32::INFINITY;
    let mut ties = 0;
    for row in reference_logits.as_chunks::<256>().0 {
        let mut ranked = row.to_vec();
        ranked.sort_by(|a, b| b.total_cmp(a));
        let gap = ranked[7] - ranked[8];
        margin = margin.min(gap);
        ties += usize::from(gap == 0.0);
    }
    println!(
        "CLOVER_LAYER_ROUTE_MARGIN tag={tag} logit_max_abs={logit_delta} logit_bits_bad={logit_bits_bad} top8_logit_gap_min={margin} boundary_ties={ties}"
    );
    let route_ids = s.clone_dtoh(&ids)?;
    let route_weights = s.clone_dtoh(&weights)?;
    ensure!(
        route_weights.iter().all(|w| w.is_finite()),
        "Runner FAIL nonfinite route"
    );
    let expected_ids = fixture.values(&format!("{tag}.ids"))?;
    let id_bad = route_ids
        .iter()
        .zip(&expected_ids)
        .filter(|(a, b)| **a != **b as i32)
        .count();
    println!(
        "CLOVER_LAYER_ROUTE {} tag={tag} ids_bad={id_bad}",
        if id_bad == 0 && logit_bits_bad == 0 {
            "PASS"
        } else {
            "DEFECT"
        }
    );
    if id_bad > 0 {
        return Ok(1);
    }
    let expected_weights = fixture.values(&format!("{tag}.weights"))?;
    let mut defects = usize::from(logit_bits_bad > 0)
        + usize::from(route_weights.iter().zip(&expected_weights).any(|(a, b)| {
            f64::from((a - b).abs())
                > fixture.table["route_atol"].as_f64().unwrap()
                    + fixture.table["route_rtol"].as_f64().unwrap() * f64::from(b.abs())
        }));
    let shared = SharedBufs {
        sg: s
            .clone_htod(&fixture.bf16(&format!("{weight_tag}.shared_expert.gate_proj.weight"))?)?,
        su: s.clone_htod(&fixture.bf16(&format!("{weight_tag}.shared_expert.up_proj.weight"))?)?,
        sd: s
            .clone_htod(&fixture.bf16(&format!("{weight_tag}.shared_expert.down_proj.weight"))?)?,
        seg: s.clone_htod(&fixture.bf16(&format!("{weight_tag}.shared_expert_gate.weight"))?)?,
    };
    let ops = PrefillOps::new_with_boundaries(
        &device.ctx,
        s,
        ExpertFormat::Bf16,
        SwigluRounding::Once,
        RoutedWeightBoundary::BeforeContributionBf16,
    )?;
    let combine = CombineOps::new(&device.ctx)?;
    let scratch_bytes = prefill_scratch_bytes_mixed_with_boundary(
        32,
        32,
        8,
        256,
        2048,
        (512, 512),
        (None, RoutedWeightBoundary::BeforeContributionBf16),
    )?;
    let scratch_buf = s.clone_htod(&vec![0xa5u8; scratch_bytes as usize + 256])?;
    let scratch = Scratch {
        ptr: scratch_buf.device_ptr(s).0,
        bytes: scratch_bytes,
    };
    let pool = ExpertPool::new_with_boundaries(
        2,
        shape,
        32,
        256,
        None,
        ExpertBoundaries {
            swiglu_rounding: SwigluRounding::Once,
            swiglu_limit: 0.0,
            routed_weight: RoutedWeightBoundary::BeforeContributionBf16,
        },
        ParticipantTable::uniform(32, 256, 2)?,
    )?;
    let final_active = s.clone_htod(&vec![1u32; 256])?;
    let mut baseline: Vec<bf16> = Vec::new();
    let mut cpu_baseline: Vec<bf16> = Vec::new();
    for mode in [
        "resident",
        "stream2",
        "stream3",
        "cpu",
        "mixed",
        "resident_cast",
        "cpu_cast",
    ] {
        let cast = mode.ends_with("cast");
        if cast && case["top_p"].as_f64().unwrap() < 0.1 {
            continue;
        }
        let use_cpu = mode == "cpu" || mode == "cpu_cast" || mode == "mixed";
        let host_route: Vec<f32> = route_weights
            .iter()
            .map(|w| {
                if cast {
                    bf16::from_f32(*w).to_f32()
                } else {
                    *w
                }
            })
            .collect();
        let mut cpu_mask = vec![0u32; 256];
        let mut assignments = Vec::new();
        for (choice, &expert) in route_ids.iter().enumerate() {
            let compact = selected
                .iter()
                .position(|e| *e == expert as usize)
                .context("Runner FAIL selected expert missing")?;
            if use_cpu && (mode != "mixed" || compact % 2 == 0) {
                assignments.push(Assignment {
                    row: (choice / 8) as u32,
                    choice: choice as u32,
                    expert: compact as u32,
                    weight: host_route[choice],
                });
                cpu_mask[choice] = 1;
            }
        }
        let mut cpu_output = vec![bf16::ZERO; 256 * 2048];
        if !assignments.is_empty() {
            pool.run(Job {
                form: Form::Lane16,
                arena: host.clone(),
                hidden: &x_cpu,
                rows: 32,
                experts: &experts,
                assignments: &assignments,
                out: &mut cpu_output,
            })?;
        }
        let mut initial = cpu_output;
        initial.extend_from_slice(&[bf16::from_f32(-991.0); 64]);
        let contributions = s.clone_htod(&initial)?;
        let mut initial_done = cpu_mask.clone();
        initial_done.extend_from_slice(&[991u32; 64]);
        let done = s.clone_htod(&initial_done)?;
        let active_weights = s.clone_htod(&host_route)?;
        let gpu_experts: Vec<usize> = selected
            .iter()
            .enumerate()
            .filter(|(i, _)| !use_cpu || (mode == "mixed" && i % 2 != 0))
            .map(|(_, e)| *e)
            .collect();
        let capacity = match mode {
            "stream2" | "mixed" => 2,
            "stream3" => 3,
            _ => gpu_experts.len().max(1),
        };
        let mut slots = s.alloc_zeros::<bf16>(capacity * slot_words)?;
        for (cohort, chunk) in gpu_experts.chunks(capacity).enumerate() {
            let generation = (cohort + 1) as u64;
            let mut gu = vec![0u64; 256];
            let mut dn = vec![0u64; 256];
            let mut live = vec![0u32; 256];
            let native_base = slots.device_ptr(s).0;
            for (slot, &expert) in chunk.iter().enumerate() {
                let compact = selected.iter().position(|e| *e == expert).unwrap();
                let lease = host.lease(&[compact as u32])?;
                s.memcpy_htod(
                    lease.read(compact as u32)?,
                    &mut slots.slice_mut(slot * slot_words..(slot + 1) * slot_words),
                )?;
                gu[expert] = native_base + (slot * slot_words * 2) as u64;
                dn[expert] = gu[expert] + layout.down_offset();
                live[expert] = 1;
            }
            let tables = device_slots(s, gu.clone(), dn.clone(), live, vec![generation; 256])?;
            let mask: Vec<u32> = route_ids
                .iter()
                .map(|e| u32::from(chunk.contains(&(*e as usize))))
                .collect();
            let active = s.clone_htod(&mask)?;
            let generations = s.clone_htod(&vec![generation; 256])?;
            ops.prefill_contribute(
                s,
                MoePrefillContribute {
                    mask_from_slots: false,
                    expert_inter: 512,
                    wave: Some((cohort, 0, mask.iter().sum())),
                    wait_copy: None,
                    reader_event: None,
                    cpu_arithmetic: &[true; 256],
                    fp8_slot: None,
                    x: testing::dense(&x, s, 32, 2048)?,
                    ids: testing::dense(&ids, s, 32, 8)?,
                    weights: testing::dense(&active_weights, s, 32, 8)?,
                    active: testing::dense(&active, s, 32, 8)?,
                    assignment_gen: Some(testing::dense(&generations, s, 32, 8)?),
                    slots_gate_up: testing::view(&tables.gu_dev, s, [256], [1])?,
                    slots_down: testing::view(&tables.dn_dev, s, [256], [1])?,
                    slot_valid: testing::view(&tables.valid, s, [256], [1])?,
                    slot_generation: testing::view(&tables.generation, s, [256], [1])?,
                    slots_gate_up_host: &gu,
                    slots_down_host: &dn,
                    shared_gate: testing::dense(&shared.sg, s, 512, 2048)?,
                    shared_up: testing::dense(&shared.su, s, 512, 2048)?,
                    shared_down: testing::dense(&shared.sd, s, 2048, 512)?,
                    shared_expert_gate: Some(testing::view(&shared.seg, s, [2048], [1])?),
                    contributions: testing::view(
                        &contributions,
                        s,
                        [32, 8, 2048],
                        [8 * 2048, 2048, 1],
                    )?,
                    done: testing::dense_mut(&done, s, 32, 8)?,
                },
                &scratch,
            )?;
            s.synchronize()?;
        }
        let routed = s.alloc_zeros::<bf16>(32 * 2048)?;
        combine.combine_routed_prefill(
            s,
            &MoeCombineRouted {
                ids: testing::dense(&ids, s, 32, 8)?,
                final_active: testing::dense(&final_active, s, 32, 8)?,
                done: testing::dense(&done, s, 32, 8)?,
                contributions: testing::view(
                    &contributions,
                    s,
                    [32, 8, 2048],
                    [8 * 2048, 2048, 1],
                )?,
                routed_out: testing::dense_mut(&routed, s, 32, 2048)?,
            },
        )?;
        let y = s.alloc_zeros::<bf16>(32 * 2048)?;
        ops.prefill_finish(
            s,
            MoePrefillFinish {
                expert_inter: 512,
                x: testing::dense(&x, s, 32, 2048)?,
                ids: testing::dense(&ids, s, 32, 8)?,
                final_active: testing::dense(&final_active, s, 32, 8)?,
                contributions: testing::view(
                    &contributions,
                    s,
                    [32, 8, 2048],
                    [8 * 2048, 2048, 1],
                )?,
                done: testing::dense(&done, s, 32, 8)?,
                experts: 256,
                shared_gate: testing::dense(&shared.sg, s, 512, 2048)?,
                shared_up: testing::dense(&shared.su, s, 512, 2048)?,
                shared_down: testing::dense(&shared.sd, s, 2048, 512)?,
                shared_expert_gate: Some(testing::view(&shared.seg, s, [2048], [1])?),
                y: testing::dense_mut(&y, s, 32, 2048)?,
            },
            &scratch,
        )?;
        let got = s.clone_dtoh(&contributions)?;
        let done_values = s.clone_dtoh(&done)?;
        let values = &got[..256 * 2048];
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Runner FAIL nonfinite contribution {tag} {mode}"
        );
        let guards = got[256 * 2048..]
            .iter()
            .all(|v| *v == bf16::from_f32(-991.0))
            && done_values[256..].iter().all(|v| *v == 991)
            && s.clone_dtoh(&scratch_buf)?[scratch_bytes as usize..]
                .iter()
                .all(|v| *v == 0xa5);
        let complete = done_values[..256].iter().all(|v| *v == 1);
        let zero_bad = host_route
            .iter()
            .enumerate()
            .filter(|(a, w)| {
                **w == 0.0
                    && values[a * 2048..(a + 1) * 2048]
                        .iter()
                        .any(|v| *v != bf16::ZERO)
            })
            .count();
        if cast {
            let original = if mode == "cpu_cast" {
                &cpu_baseline
            } else {
                &baseline
            };
            let changed = values
                .iter()
                .zip(original)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(changed == 0);
            println!("CLOVER_COHORT_CONTROL tag={tag} mode={mode} changed={changed}");
        } else {
            defects += usize::from(!guards || !complete || zero_bad != 0);
            println!(
                "CLOVER_COHORT_STRUCTURE tag={tag} mode={mode} capacity={capacity} cohorts={} cpu_assignments={} complete={complete} guards={guards} zero_bad={zero_bad}",
                gpu_experts.len().div_ceil(capacity),
                assignments.len()
            );
            for (metric, value) in [
                ("contributions", values.to_vec()),
                ("routed", s.clone_dtoh(&routed)?),
                ("output", s.clone_dtoh(&y)?),
            ] {
                let pass = fixture.score(tag, metric, &value, &case["bounds"][metric])?;
                defects += usize::from(!pass);
            }
            if mode == "resident" {
                baseline = values.to_vec();
            }
            if mode == "cpu" {
                cpu_baseline = values.to_vec();
            }
            if mode == "stream2" || mode == "stream3" {
                let equal = values
                    .iter()
                    .zip(&baseline)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                defects += usize::from(!equal);
                println!("CLOVER_COHORT_EQUAL tag={tag} mode={mode} resident_bit_equal={equal}");
            }
        }
    }
    Ok(defects)
}
