use super::super::super::ExpertHost;
#[cfg(feature = "cuda")]
use super::super::super::{HOST_MARK, Program};
use super::*;

/// Frozen before any run (2026-10-31 C2b): every tier path (all-GPU slots,
/// all-host arena, all-disk sources) reproduces the resident cohort's routed
/// output BIT-EQUAL — the staged copies preserve bytes, each expert's
/// grouped-GEMM problem is independent, the done bits accumulate; the
/// content-integrity control (one selected expert's arena block corrupted)
/// must break that equality.
#[test]
#[ignore = "requires coordinator-granted GPU window, FF_DIFFUSION_FIXTURES"]
fn diffusion_tiered_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    {
        use crate::backend::gpu::contracts::Scratch;
        use crate::backend::gpu::contracts::Tensor;
        use crate::backend::gpu::contracts::TensorMut;
        use crate::backend::gpu::contracts::view;
        use crate::backend::gpu::engine::{DISK_MARK, HOST_MARK, TieredCall, contribute_tiered};
        use crate::backend::gpu::ops::moe::PrefillOps;
        use crate::backend::gpu::ops::moe::combine::MoeCombineRouted;
        use crate::backend::gpu::ops::moe::prefill::MoePrefillContribute;
        let (bf, i64map, f32map) = load_moe_layer0()?;
        let bft = |n: &str| -> Result<&Vec<bf16>> {
            bf.get(n).with_context(|| format!("fixture {n} missing"))
        };
        let rows = 256usize;
        let hidden = 2816usize;
        let experts = 128usize;
        let top_k = 8usize;
        let expert_inter = 704usize;
        let gu_stride = 2 * expert_inter * hidden;
        let dn_stride = hidden * expert_inter;
        let slot_elems = gu_stride + dn_stride;
        let device = Device::new(0)?;
        let s = &device.stream;
        let ops = PrefillOps::new_with_boundaries(
            &device.ctx,
            s,
            crate::model_spec::ExpertFormat::Bf16,
            crate::model_spec::SwigluRounding::GeluTwice,
            crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
        )?;
        let scratch_bytes =
            crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes_mixed_with_boundary(
                rows,
                rows,
                top_k,
                experts,
                hidden,
                (expert_inter, expert_inter),
                (
                    None,
                    crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
                ),
            )?;
        let cohort_scratch = s.alloc_zeros::<u8>(scratch_bytes as usize)?;
        let x_experts = s.clone_htod(bft("x_experts")?)?;
        let ids_host: Vec<i32> = i64map["topk_ids"].iter().map(|v| *v as i32).collect();
        let ids = s.clone_htod(&ids_host)?;
        let route_weights = s.clone_htod(&f32map["topk_weights_f32"])?;
        let active = s.clone_htod(&vec![1u32; rows * top_k])?;
        let generation = s.clone_htod(&vec![0u64; rows * top_k])?;
        let mut slot_generation = s.clone_htod(&vec![0u64; experts])?;
        let mut contributions = s.alloc_zeros(rows * top_k * hidden)?;
        let mut done = s.alloc_zeros(rows * top_k)?;
        let shared_gate = s.clone_htod(&vec![bf16::ZERO; expert_inter * hidden])?;
        let shared_down = s.clone_htod(&vec![bf16::ZERO; hidden * expert_inter])?;
        // Planned staging below the 16-slot constant reproduces the
        // low-memory plan shape; waves must size by this count.
        let planned_staging_slots = 4usize;
        let mut staging_gu = s.alloc_zeros(planned_staging_slots * gu_stride)?;
        let mut staging_dn = s.alloc_zeros(planned_staging_slots * dn_stride)?;
        let mut wave_slots_gu = s.clone_htod(&vec![0u64; experts])?;
        let mut wave_slots_dn = s.clone_htod(&vec![0u64; experts])?;
        let mut wave_valid = s.clone_htod(&vec![0u32; experts])?;
        let valid_ones = s.clone_htod(&vec![1u32; experts])?;
        let mut wave_active = s.alloc_zeros(rows * top_k)?;
        let mut routed = s.alloc_zeros(rows * hidden)?;

        // Resident reference: one cohort over device-resident experts.
        let gate_up = s.clone_htod(bft("experts_gate_up_w")?)?;
        let down = s.clone_htod(bft("experts_down_w")?)?;
        {
            let (gu_base, _) = gate_up.device_ptr(s);
            let (dn_base, _) = down.device_ptr(s);
            let stride_gu = gu_stride * 2;
            let stride_dn = dn_stride * 2;
            let slots_gu_host: Vec<u64> = (0..experts)
                .map(|e| gu_base + e as u64 * stride_gu as u64)
                .collect();
            let slots_dn_host: Vec<u64> = (0..experts)
                .map(|e| dn_base + e as u64 * stride_dn as u64)
                .collect();
            let slots_gu = s.clone_htod(&slots_gu_host)?;
            let slots_dn = s.clone_htod(&slots_dn_host)?;
            let weights_view = unsafe {
                Tensor::<f32, 2>::new(
                    route_weights.device_ptr(s).0,
                    [rows as u32, top_k as u32],
                    [top_k as u64, 1],
                    (rows * top_k) as u64 * 4,
                )?
            };
            let contrib = unsafe {
                Tensor::<bf16, 3>::new(
                    contributions.device_ptr(s).0,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                    (rows * top_k * hidden) as u64 * 2,
                )?
            };
            let id_view = view(&ids, s, 0, [rows as u32, top_k as u32], [top_k as u64, 1])?;
            let active_view = view(
                &active,
                s,
                0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?;
            let shared = view(
                &shared_gate,
                s,
                0,
                [expert_inter as u32, hidden as u32],
                [hidden as u64, 1],
            )?;
            s.memset_zeros(&mut done)?;
            s.memset_zeros(&mut routed)?;
            let scratch = Scratch {
                ptr: cohort_scratch.device_ptr(s).0,
                bytes: scratch_bytes,
            };
            ops.prefill_contribute(
                s,
                MoePrefillContribute {
                    mask_from_slots: false,
                    expert_inter: expert_inter as u32,
                    wave: None,
                    wait_copy: None,
                    reader_event: None,
                    cpu_arithmetic: &vec![false; experts],
                    fp8_slot: None,
                    x: view(
                        &x_experts,
                        s,
                        0,
                        [rows as u32, hidden as u32],
                        [hidden as u64, 1],
                    )?,
                    ids: id_view,
                    weights: weights_view,
                    active: active_view,
                    assignment_gen: Some(view(
                        &generation,
                        s,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?),
                    slots_gate_up: view(&slots_gu, s, 0, [experts as u32], [1])?,
                    slots_down: view(&slots_dn, s, 0, [experts as u32], [1])?,
                    slot_valid: view(&valid_ones, s, 0, [experts as u32], [1])?,
                    slot_generation: view(&slot_generation, s, 0, [experts as u32], [1])?,
                    slots_gate_up_host: &slots_gu_host,
                    slots_down_host: &slots_dn_host,
                    shared_gate: shared,
                    shared_up: shared,
                    shared_down: view(
                        &shared_down,
                        s,
                        0,
                        [hidden as u32, expert_inter as u32],
                        [expert_inter as u64, 1],
                    )?,
                    shared_expert_gate: None,
                    contributions: contrib,
                    done: TensorMut(view(
                        &done,
                        s,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?),
                },
                &scratch,
            )?;
            let combine = MoeCombineRouted {
                ids: id_view,
                final_active: active_view,
                done: view(&done, s, 0, [rows as u32, top_k as u32], [top_k as u64, 1])?,
                contributions: contrib,
                routed_out: TensorMut(view(
                    &routed,
                    s,
                    0,
                    [rows as u32, hidden as u32],
                    [hidden as u64, 1],
                )?),
            };
            ops.combine_routed(s, &combine)?;
        }
        let resident_out = s.clone_dtoh(&routed)?;
        drop(gate_up);
        drop(down);

        // Tiered runs: forced all-slot, all-host and all-disk tier tables.
        let mut slot_bytes = Vec::with_capacity(experts * slot_elems);
        for e in 0..experts {
            slot_bytes
                .extend_from_slice(&bft("experts_gate_up_w")?[e * gu_stride..(e + 1) * gu_stride]);
            slot_bytes
                .extend_from_slice(&bft("experts_down_w")?[e * dn_stride..(e + 1) * dn_stride]);
        }
        let gpu_slots = s.clone_htod(&slot_bytes)?;
        let mut arena: Vec<Vec<bf16>> = Vec::with_capacity(experts);
        for e in 0..experts {
            let mut block = Vec::with_capacity(slot_elems);
            block.extend_from_slice(&bft("experts_gate_up_w")?[e * gu_stride..(e + 1) * gu_stride]);
            block.extend_from_slice(&bft("experts_down_w")?[e * dn_stride..(e + 1) * dn_stride]);
            arena.push(block);
        }
        let gu_source = bft("experts_gate_up_w")?;
        let dn_source = bft("experts_down_w")?;
        let disk: Vec<(*const u8, usize, *const u8, usize)> = (0..experts)
            .map(|e| {
                (
                    gu_source[e * gu_stride..].as_ptr() as *const u8,
                    gu_stride * 2,
                    dn_source[e * dn_stride..].as_ptr() as *const u8,
                    dn_stride * 2,
                )
            })
            .collect();
        let mut run_tiered = |gpu_slots: &crate::backend::gpu::CudaSlice<bf16>,
                              staging_gu: &mut crate::backend::gpu::CudaSlice<bf16>,
                              tiers: Vec<u32>,
                              arena: &ExpertHost,
                              disk: &[(*const u8, usize, *const u8, usize)],
                              routed: &mut crate::backend::gpu::CudaSlice<bf16>|
         -> Result<()> {
            s.memset_zeros(&mut done)?;
            s.memset_zeros(routed)?;
            let ids_host_snapshot = ids_host.clone();
            let scratch = Scratch {
                ptr: cohort_scratch.device_ptr(s).0,
                bytes: scratch_bytes,
            };
            contribute_tiered(TieredCall {
                ops: &ops,
                stream: s,
                scratch,
                gpu_slots,
                tiers: &tiers,
                host_arena: arena,
                disk_sources: disk,
                staging_gu,
                staging_dn: &mut staging_dn,
                staging_slots: planned_staging_slots,
                wave_slots_gu: &mut wave_slots_gu,
                wave_slots_dn: &mut wave_slots_dn,
                wave_valid: &mut wave_valid,
                wave_active: &mut wave_active,
                x_experts: &x_experts,
                ids: &ids,
                ids_host: &ids_host_snapshot,
                weights: &route_weights,
                generation: &generation,
                slot_generation: &mut slot_generation,
                shared_gate: &shared_gate,
                shared_down: &shared_down,
                contributions: &mut contributions,
                done: &mut done,
                rows,
                experts,
                top_k,
                hidden,
                expert_inter,
            })?;
            let ids_view = view(&ids, s, 0, [rows as u32, top_k as u32], [top_k as u64, 1])?;
            let active_view = view(
                &active,
                s,
                0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?;
            let contrib = unsafe {
                Tensor::<bf16, 3>::new(
                    contributions.device_ptr(s).0,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                    (rows * top_k * hidden) as u64 * 2,
                )?
            };
            let combine = MoeCombineRouted {
                ids: ids_view,
                final_active: active_view,
                done: view(&done, s, 0, [rows as u32, top_k as u32], [top_k as u64, 1])?,
                contributions: contrib,
                routed_out: TensorMut(view(
                    routed,
                    s,
                    0,
                    [rows as u32, hidden as u32],
                    [hidden as u64, 1],
                )?),
            };
            ops.combine_routed(s, &combine)?;
            Ok(())
        };
        let mut selected = ids_host.clone();
        selected.sort_unstable();
        selected.dedup();
        let reused = usize::try_from(
            *selected
                .get(planned_staging_slots)
                .context("fixture needs a third staged wave")?,
        )?;
        let tail: Vec<u32> = (0..experts as u32)
            .map(|e| {
                if e as usize <= reused {
                    HOST_MARK | e
                } else {
                    e
                }
            })
            .collect();
        #[cfg(not(feature = "cuda"))]
        let corrupt = {
            let mut blocks = arena.clone();
            for value in &mut blocks[reused][gu_stride..] {
                *value = bf16::from_f32(value.to_f32() * 2.0 + 1.0);
            }
            ExpertHost::Pageable(blocks)
        };
        let arena = ExpertHost::Pageable(arena);
        for (label, tiers) in [
            ("all_slots", (0..experts as u32).collect::<Vec<u32>>()),
            (
                "all_host",
                (0..experts as u32)
                    .map(|e| HOST_MARK | e)
                    .collect::<Vec<u32>>(),
            ),
            (
                "all_disk",
                (0..experts as u32)
                    .map(|e| DISK_MARK | e)
                    .collect::<Vec<u32>>(),
            ),
            (
                "mixed",
                (0..experts as u32)
                    .map(|e| match e % 3 {
                        0 => e,
                        1 => HOST_MARK | e,
                        _ => DISK_MARK | e,
                    })
                    .collect::<Vec<u32>>(),
            ),
        ] {
            run_tiered(
                &gpu_slots,
                &mut staging_gu,
                tiers,
                &arena,
                &disk,
                &mut routed,
            )?;
            let out = s.clone_dtoh(&routed)?;
            let differing = out
                .iter()
                .zip(&resident_out)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            if differing > 0 {
                let first = out
                    .iter()
                    .zip(&resident_out)
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                println!(
                    "TIERED_DEBUG {label} differing={differing} first={first:?} got={:?} want={:?}",
                    first.map(|at| out[at]),
                    first.map(|at| resident_out[at]),
                );
            }
            ensure!(
                differing == 0,
                "tiered {label} differs from the resident cohort on {differing} elements"
            );
            println!("TIERED {label} bit_equal=yes");
        }

        // Content-integrity control: one selected expert's arena block
        // corrupted must break the equality.
        #[cfg(feature = "cuda")]
        let (mut corrupt, tail, mut gpu_slots) = {
            let mut pinned =
                crate::backend::gpu::copy::pinned_zeros(&device.ctx, slot_bytes.len())?;
            pinned.as_mut_slice()?.copy_from_slice(&slot_bytes);
            let mut host = ExpertHost::Pinned {
                arena: pinned,
                compute: s.clone(),
                prefetch: Some(super::super::super::ExpertPrefetch::new(&device)?),
            };
            let mut bad = tail.clone();
            bad[usize::try_from(selected[1])?] = HOST_MARK | experts as u32;
            ensure!(
                run_tiered(&gpu_slots, &mut staging_gu, bad, &host, &disk, &mut routed).is_err(),
                "invalid pinned block after partial upload accepted"
            );
            for (label, tiers) in [
                (
                    "pinned",
                    (0..experts as u32).map(|e| HOST_MARK | e).collect(),
                ),
                ("pinned_tail", tail.clone()),
                ("pinned_resident", (0..experts as u32).collect()),
                ("pinned_reuse", tail.clone()),
            ] {
                run_tiered(
                    &gpu_slots,
                    &mut staging_gu,
                    tiers,
                    &host,
                    &disk,
                    &mut routed,
                )?;
                let out = s.clone_dtoh(&routed)?;
                ensure!(
                    out.iter()
                        .zip(&resident_out)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "tiered {label} differs from resident"
                );
                println!("TIERED {label} bit_equal=yes");
            }
            let mut gpu_slots = gpu_slots;
            let mut tiers: Vec<_> = (0..experts as u32).map(|id| HOST_MARK | id).collect();
            ensure!(selected.len() >= 11, "fixture needs eleven routed experts");
            for &id in &selected[..5] {
                tiers[id as usize] = id as u32;
            }
            host.place_first(
                0,
                &mut tiers,
                &selected[5..11],
                &mut gpu_slots,
                &mut staging_gu,
                slot_elems,
            )?;
            for (&outgoing, &incoming) in selected[..5].iter().zip(&selected[5..10]) {
                ensure!(
                    tiers[incoming as usize] == outgoing as u32
                        && tiers[outgoing as usize] == (HOST_MARK | incoming as u32),
                    "first-route exchange or tie order differs"
                );
            }
            let frozen = tiers.clone();
            host.place_first(
                0,
                &mut tiers,
                &selected[..5],
                &mut gpu_slots,
                &mut staging_gu,
                slot_elems,
            )?;
            ensure!(tiers == frozen, "later batch changed expert placement");
            let mut verify = |tiers: &[u32],
                              host: &ExpertHost,
                              gpu_slots: &crate::backend::gpu::CudaSlice<bf16>,
                              staging_gu: &mut crate::backend::gpu::CudaSlice<bf16>|
             -> Result<()> {
                run_tiered(
                    gpu_slots,
                    staging_gu,
                    tiers.to_vec(),
                    host,
                    &disk,
                    &mut routed,
                )?;
                let out = s.clone_dtoh(&routed)?;
                ensure!(
                    out.iter()
                        .zip(&resident_out)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "first-route output differs"
                );
                Ok(())
            };
            verify(&tiers, &host, &gpu_slots, &mut staging_gu)?;
            println!("TIERED first_route swaps=5 frozen=yes bit_equal=yes");
            let mut switched = frozen.clone();
            switched.swap(reused, selected[9] as usize);
            let mut ids = selected[5..10].to_vec();
            ids.extend([selected[0], selected[4], selected[4]]);
            for (prompt, expected) in [
                (ids.as_slice(), &switched),
                (ids.as_slice(), &switched),
                (&selected[4..5], &switched),
                (&selected[5..10], &frozen),
            ] {
                host.reset_placement()?;
                host.place_first(
                    0,
                    &mut tiers,
                    prompt,
                    &mut gpu_slots,
                    &mut staging_gu,
                    slot_elems,
                )?;
                ensure!(
                    &tiers == expected,
                    "reset exchange or resident tie order differs"
                );
                verify(&tiers, &host, &gpu_slots, &mut staging_gu)?;
            }
            println!("TIERED reset switch=1 repeat=0 sparse=0 return=1 bit_equal=yes");
            for steps in [32, 48] {
                for pass in 1..=steps {
                    host.begin_denoise_step(
                        steps,
                        steps + 1 - pass,
                        &mut tiers,
                        &mut gpu_slots,
                        &mut staging_gu,
                        (experts, slot_elems),
                    )?;
                    let opposite = if tiers == frozen {
                        ids.as_slice()
                    } else {
                        &selected[5..10]
                    };
                    host.place_first(
                        0,
                        &mut tiers,
                        opposite,
                        &mut gpu_slots,
                        &mut staging_gu,
                        slot_elems,
                    )?;
                    let expected = if steps == 48 && matches!(pass, 4..=11 | 24..) {
                        &switched
                    } else {
                        &frozen
                    };
                    ensure!(&tiers == expected, "placement differs at {pass} of {steps}");
                    if steps == 48 && matches!(pass, 4 | 12 | 24) {
                        verify(&tiers, &host, &gpu_slots, &mut staging_gu)?;
                    }
                }
            }
            println!("TIERED denoise refresh=4,12,24 short=0 bit_equal=yes");
            host.reset_placement()?;
            host.place_first(
                0,
                &mut tiers,
                &selected[5..10],
                &mut gpu_slots,
                &mut staging_gu,
                slot_elems,
            )?;
            ensure!(tiers == frozen, "post-canvas reset changed the return map");
            verify(&tiers, &host, &gpu_slots, &mut staging_gu)?;
            // Two four-expert layers backed by distinct blocks of the resident reference.
            let blocks = [5, 6, 0, 1, 7, 8, 2, 3].map(|i| selected[i] as usize);
            let initial = blocks.map(|id| tiers[id]);
            let mut split = initial;
            split.swap(1, 6);
            let mut map = initial;
            if let ExpertHost::Pinned {
                prefetch: Some(copy),
                ..
            } = &mut host
            {
                copy.history.resize(map.len(), (0, 0));
            }
            for steps in [48, 48, 32] {
                host.reset_placement()?;
                for pass in 1..=steps {
                    host.begin_denoise_step(
                        steps,
                        steps + 1 - pass,
                        &mut map,
                        &mut gpu_slots,
                        &mut staging_gu,
                        (4, slot_elems),
                    )?;
                    for (layer, local) in map.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let routes: &[i32] = match (pass, layer) {
                            (4, 0) => &[0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                            (5..=11, 0) => &[0],
                            (5..=11, 1) => &[0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3],
                            _ => &[0, 1],
                        };
                        host.place_first(
                            layer,
                            local,
                            routes,
                            &mut gpu_slots,
                            &mut staging_gu,
                            slot_elems,
                        )?;
                    }
                    let expected = if steps == 48 && (12..24).contains(&pass) {
                        split
                    } else {
                        initial
                    };
                    ensure!(
                        map == expected,
                        "pooled expert slot mismatch on pass {pass} of {steps}"
                    );
                    if matches!(pass, 12 | 24) {
                        for (id, slot) in blocks.into_iter().zip(map) {
                            tiers[id] = slot;
                        }
                        verify(&tiers, &host, &gpu_slots, &mut staging_gu)?;
                    }
                }
            }
            let mut wrong = tiers.clone();
            wrong.swap(blocks[0], blocks[4]);
            run_tiered(
                &gpu_slots,
                &mut staging_gu,
                wrong,
                &host,
                &disk,
                &mut routed,
            )?;
            let differing = s
                .clone_dtoh(&routed)?
                .iter()
                .zip(&resident_out)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(differing > 0, "wrong-layer slots undetected");
            println!(
                "TIERED pooled=2+2->1+3->2+2 repeat=yes short=0 bit_equal=yes wrong_layer={differing}"
            );
            host.reset_placement()?;
            host.place_first(
                0,
                &mut tiers,
                &selected[5..10],
                &mut gpu_slots,
                &mut staging_gu,
                slot_elems,
            )?;
            if let ExpertHost::Pinned { arena: pinned, .. } = &mut host {
                s.synchronize()?;
                let start = (tiers[reused] ^ HOST_MARK) as usize * slot_elems;
                // The promoted block occupied this host slot before the return exchange.
                let stale = selected[9] as usize * slot_elems;
                pinned.as_mut_slice()?[start + gu_stride..start + slot_elems]
                    .copy_from_slice(&slot_bytes[stale + gu_stride..stale + slot_elems]);
            }
            (host, tiers, gpu_slots)
        };
        run_tiered(
            &gpu_slots,
            &mut staging_gu,
            tail,
            &corrupt,
            &disk,
            &mut routed,
        )?;
        let control = s.clone_dtoh(&routed)?;
        let control_diff = control
            .iter()
            .zip(&resident_out)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            control_diff > 0,
            "corrupted arena expert undetected (expert {reused})"
        );
        println!("TIERED content_control differing={control_diff} detected");
        #[cfg(feature = "cuda")]
        {
            let mut bad = [0, 1, HOST_MARK, HOST_MARK | experts as u32];
            let before = bad;
            ensure!(
                corrupt
                    .place_first(
                        1,
                        &mut bad,
                        &[2, 3],
                        &mut gpu_slots,
                        &mut staging_gu,
                        slot_elems
                    )
                    .is_err(),
                "invalid second exchange accepted"
            );
            ensure!(bad == before, "partial placement published");
            ensure!(
                corrupt.reset_placement().is_err(),
                "reset accepted a partial exchange"
            );
            bad[3] = HOST_MARK | 1;
            ensure!(
                corrupt
                    .place_first(
                        0,
                        &mut bad,
                        &[0, 1],
                        &mut gpu_slots,
                        &mut staging_gu,
                        slot_elems
                    )
                    .is_err(),
                "poisoned placement reused"
            );
            println!("TIERED partial_exchange poison=yes unpublished=yes");
        }
        Ok(())
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    anyhow::bail!("CUDA feature required");
}

/// Engine-level trajectory gate on the frozen DG1 reference.
#[test]
#[ignore = "requires GPU window, FF_MODEL, FF_DIFFUSION_REFERENCE, FLYINGFISH_RUNTIME_DIR"]
fn diffusion_trajectory_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    {
        use crate::backend::{Settings, SpecBudget, TreeBuilder};
        let reference = std::path::PathBuf::from(
            std::env::var_os("FF_DIFFUSION_REFERENCE").context("FF_DIFFUSION_REFERENCE missing")?,
        );
        let frozen: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(reference.join("FROZEN.json"))?)?;
        ensure!(frozen["status"] == "FROZEN", "reference is not frozen");
        let canvas_bytes = std::fs::read(reference.join("canvas_p300.safetensors"))?;
        let canvas_file = SafeTensors::deserialize(&canvas_bytes)?;
        let pick = |name: &str| -> Result<safetensors::tensor::TensorView<'_>> {
            canvas_file
                .tensor(name)
                .with_context(|| format!("trajectory tensor {name} missing"))
        };
        let i64s = |name: &str| crate::test_support::read_i64(&canvas_file, name);
        let f32s = |name: &str| crate::test_support::read_f32(&canvas_file, name);

        let prompt: Vec<u32> = i64s("prompt_ids")?
            .iter()
            .map(|v| u32::try_from(*v).context("prompt id overflows u32"))
            .collect::<Result<_>>()?;
        let target =
            std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let settings = Settings {
            tree_builder: TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            runtime_dir: Some(std::path::PathBuf::from(
                std::env::var_os("FLYINGFISH_RUNTIME_DIR")
                    .context("FLYINGFISH_RUNTIME_DIR missing")?,
            )),
            prefix_cache: false,
            kv_format: crate::generate::kv::KvFormat::Bf16,
            device_budget_gib: Some(14),
        };
        let mut model =
            crate::backend::gpu::engine::Engine::load(&target, 0, 4096, None, settings)?;
        model.check_ready()?;
        model.reset()?;
        ensure!(
            model.generation_request(4097, false, false).is_err(),
            "overflowing canvas request must error at request time"
        );
        model.reset()?;

        // Teacher-forced step 48: canvas from the recorded initial ids,
        // soft = 0, draws injected per step.
        let canvas_ids48: Vec<u32> = i64s("step48_canvas_ids")?
            .iter()
            .map(|v| u32::try_from(*v).context("canvas id overflows u32"))
            .collect::<Result<_>>()?;
        let multinomial48: Vec<i32> = i64s("step48_multinomial_ids")?
            .iter()
            .map(|v| *v as i32)
            .collect();
        let next48: Vec<u32> = i64s("step48_next_canvas_ids")?
            .iter()
            .map(|v| u32::try_from(*v).context("canvas id overflows u32"))
            .collect::<Result<_>>()?;
        let renoise48: Vec<i32> = next48.iter().map(|v| *v as i32).collect();

        // Single-step replay: the gate replays exactly the first denoise
        // step (cur_step = N) with recorded draws; the full 48-step loop is
        // the production path and far too slow for a gated run.
        model.diffusion_single_step = true;
        let multinomial: &'static [i32] = Box::leak(multinomial48.clone().into_boxed_slice());
        let renoise: &'static [i32] = Box::leak(renoise48.clone().into_boxed_slice());
        model.diffusion_forced_draws = Some((multinomial, renoise));

        // Encoder pass over the prompt with the canvas init forced to the
        // recorded step-48 inputs: one teacher-forced denoise step.
        // Encoder hidden taps at 00/05/17/29 and
        // Chunk-1 probe: 256 rows in one pass (no staging, no chunking);
        // divergence here means the plain layer program, not the chunk path.
        {
            let s = model.stream_public();
            {
                let layers = model.diffusion_layer_count();
                let (_, r) = model.diffusion_runtime_public();
                let mut tap_bufs = Vec::with_capacity(layers);
                for _ in 0..layers {
                    tap_bufs.push(s.alloc_zeros::<bf16>(1)?);
                }
                r.tap_capture = Some(tap_bufs);
            }
            model.diffusion_encoder_chunk_public(&prompt[..256])?;
            let encoder_bytes = std::fs::read(reference.join("encoder_p300.safetensors"))?;
            let encoder_file = SafeTensors::deserialize(&encoder_bytes)?;
            let enc_pick = |name: &str| -> Result<Vec<bf16>> {
                Ok(encoder_file
                    .tensor(name)
                    .with_context(|| format!("encoder tensor {name} missing"))?
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| bf16::from_le_bytes(*b))
                    .collect())
            };
            let taps = model
                .diffusion_runtime_public()
                .1
                .tap_capture
                .take()
                .context("tap_capture missing after the chunk-1 probe")?;
            {
                let hidden = 2816usize;
                ensure!(
                    taps.len() == model.diffusion_layer_count(),
                    "tap_capture holds {} of {} layers",
                    taps.len(),
                    model.diffusion_layer_count()
                );
                for name in encoder_file
                    .names()
                    .into_iter()
                    .filter(|n| n.ends_with("_hidden_bf16"))
                {
                    let layer = fixture_layer(name)?;
                    let got = s.clone_dtoh(
                        taps.get(layer)
                            .with_context(|| format!("encoder tap {layer} not captured"))?,
                    )?;
                    let want_full = enc_pick(name)?;
                    let (mut dot, mut a, mut b, mut worst) = (0f64, 0f64, 0f64, 0f64);
                    for (g, w) in got.iter().zip(&want_full[..256 * hidden]) {
                        let (g, w) = (f64::from(g.to_f32()), f64::from(w.to_f32()));
                        dot += g * w;
                        a += g * g;
                        b += w * w;
                        worst = worst.max((g - w).abs());
                    }
                    let cosine = dot / (a.sqrt() * b.sqrt());
                    println!(
                        "LOCALIZE chunk1 layer_{layer:02} cosine={cosine:.6} max_abs={worst:.4}"
                    );
                    for band in 0..4 {
                        let (bc, bw) = bf16_cosine_max(
                            &got[band * 64 * hidden..(band + 1) * 64 * hidden],
                            &want_full[band * 64 * hidden..(band + 1) * 64 * hidden],
                        );
                        println!(
                            "LOCALIZE chunk1 layer_{layer:02} band{band} rows_{}..{} cosine={bc:.6} max_abs={bw:.4}",
                            band * 64,
                            band * 64 + 64
                        );
                    }
                }
            }
            model.reset()?;
        }
        {
            let s = model.stream_public();
            let layers = model.diffusion_layer_count();
            let mut tap_bufs = Vec::with_capacity(layers);
            for _ in 0..layers {
                tap_bufs.push(s.alloc_zeros::<bf16>(1)?);
            }
            model.diffusion_runtime_public().1.tap_capture = Some(tap_bufs);
        }
        model.diffusion_encoder_chunk_public(&prompt)?;
        {
            // Read the encoder taps BEFORE the canvas pass overwrites them.
            let s = model.stream_public();
            let encoder_bytes = std::fs::read(reference.join("encoder_p300.safetensors"))?;
            let encoder_file = SafeTensors::deserialize(&encoder_bytes)?;
            let enc_pick = |name: &str| -> Result<Vec<bf16>> {
                Ok(encoder_file
                    .tensor(name)
                    .with_context(|| format!("encoder tensor {name} missing"))?
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| bf16::from_le_bytes(*b))
                    .collect())
            };
            let taps = model
                .diffusion_runtime_public()
                .1
                .tap_capture
                .take()
                .context("tap_capture missing after the chunked pass")?;
            {
                // The taps hold the LAST encoder chunk's rows (positions
                // 256..299 for P=300); compare against the reference's
                // last-chunk rows. The fixture name drives the tap index.
                let tail_rows = 300usize - 256usize;
                let hidden = 2816usize;
                ensure!(
                    taps.len() == model.diffusion_layer_count(),
                    "tap_capture holds {} of {} layers",
                    taps.len(),
                    model.diffusion_layer_count()
                );
                let mut tail_results = Vec::new();
                for name in encoder_file
                    .names()
                    .into_iter()
                    .filter(|n| n.ends_with("_hidden_bf16"))
                {
                    let layer = fixture_layer(name)?;
                    let got = s.clone_dtoh(
                        taps.get(layer)
                            .with_context(|| format!("encoder tap {layer} not captured"))?,
                    )?;
                    let want_full = enc_pick(name)?;
                    let want = &want_full[256 * hidden..];
                    let (mut dot, mut a, mut b, mut worst) = (0f64, 0f64, 0f64, 0f64);
                    for (g, w) in got[..tail_rows * hidden].iter().zip(want) {
                        let (g, w) = (f64::from(g.to_f32()), f64::from(w.to_f32()));
                        dot += g * w;
                        a += g * g;
                        b += w * w;
                        worst = worst.max((g - w).abs());
                    }
                    let cosine = dot / (a.sqrt() * b.sqrt());
                    let peak = want[..tail_rows * hidden]
                        .iter()
                        .map(|v| f64::from(v.to_f32().abs()))
                        .fold(0f64, f64::max);
                    println!(
                        "LOCALIZE encoder layer_{layer:02} cosine={cosine:.6} max_abs={worst:.4} peak={peak:.4}"
                    );
                    tail_results.push((name.to_string(), cosine, worst));
                }
                // The discriminating gate: native diffusion_layer vs the
                // frozen bf16 tap, bounds from FROZEN.json under the same
                // fixture name; every layer prints before the first bound
                // failure (no early return).
                for (name, cosine, worst) in tail_results {
                    let Some(bound) = frozen["limits"]["encoder_p300"].get(&name) else {
                        continue;
                    };
                    ensure!(
                        worst <= bound["max_abs"].as_f64().context("tap max_abs bound")?
                            && (1.0 - cosine)
                                <= bound["cosine_defect"]
                                    .as_f64()
                                    .context("tap cosine bound")?,
                        "encoder {name} tap outside frozen bounds: max_abs={worst} cosine={cosine}"
                    );
                }
            }
        }
        {
            let (_, r) = model.diffusion_runtime_public();
            r.route_taps = Some(Vec::new());
        }
        model.canvas_step_forced(Some(&canvas_ids48), None)?;
        {
            // Router taps after the forced step-48 forward; the fixture name
            // carries the layer.
            let router_names = ["step48_layer00_router_ids", "step48_layer05_router_ids"];
            let taps = {
                let (_, r) = model.diffusion_runtime_public();
                r.route_taps
                    .take()
                    .context("canvas route taps were not recorded")?
            };
            let s = model.stream_public();
            ensure!(
                taps.len() == model.diffusion_layer_count(),
                "canvas route taps hold {} of {} layers",
                taps.len(),
                model.diffusion_layer_count()
            );
            for name in router_names {
                let layer = fixture_layer(name)?;
                let weights_name = name.replace("_router_ids", "_router_weights_f32");
                let want: Vec<i32> = i64s(name)?.iter().map(|v| *v as i32).collect();
                let want_w = f32s(&weights_name)?;
                let (_, ids_dev, weights_dev) = taps
                    .iter()
                    .find(|(l, _, _)| *l == layer)
                    .with_context(|| format!("router tap for layer {layer} not captured"))?;
                let got: Vec<i32> = s.clone_dtoh(ids_dev)?;
                let got_w: Vec<f32> = s.clone_dtoh(weights_dev)?;
                ensure!(
                    got.len() == want.len() && got_w.len() == want_w.len(),
                    "router tap {name}: ids {} vs {}, weights {} vs {}",
                    got.len(),
                    want.len(),
                    got_w.len(),
                    want_w.len()
                );
                let mut set_mism = 0usize;
                for row in 0..want.len() / 8 {
                    let mut g: Vec<i32> = got[row * 8..row * 8 + 8].to_vec();
                    let mut w: Vec<i32> = want[row * 8..row * 8 + 8].to_vec();
                    g.sort();
                    w.sort();
                    if g != w {
                        set_mism += 1;
                    }
                }
                let mut worst_w = 0f64;
                for (g, w) in got_w.iter().zip(&want_w) {
                    worst_w = worst_w.max((*g - *w).abs() as f64 / w.abs().max(1e-9) as f64);
                }
                println!(
                    "LOCALIZE router layer_{layer:02} id_set_mismatches={set_mism}/{} weights_worst_rel={worst_w:.6}",
                    want.len() / 8
                );
            }
        }
        // The forced step ran the full denoise loop with its own draws; the
        // trajectory compares one step: assert the engine's per-step tensors
        // against the frozen arm through the runtime buffers.
        {
            let s = model.stream_public();
            let (canvas, r) = model.diffusion_runtime_public();
            let vocab = 262_144usize;
            let limits = &frozen["limits"]["canvas_p300"];
            // logits (softcapped, pre-temperature) vs step48_logits_bf16_f32
            let got_logits = s.clone_dtoh(&r.logits)?;
            let want_logits = f32s("step48_logits_bf16_f32")?;
            ensure!(
                want_logits.len() == got_logits.len(),
                "logits fixture {} vs engine {} elements",
                want_logits.len(),
                got_logits.len()
            );
            let leg = &limits["step48_logits_bf16_f32"];
            let mut worst_abs = 0f64;
            let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
            for (g, w) in got_logits.iter().zip(&want_logits) {
                worst_abs = worst_abs.max((g - w).abs() as f64);
                dot += f64::from(*g) * f64::from(*w);
                a += f64::from(*g) * f64::from(*g);
                b += f64::from(*w) * f64::from(*w);
            }
            let cosine_defect = 1.0 - dot / (a.sqrt() * b.sqrt());
            ensure!(
                worst_abs <= leg["max_abs"].as_f64().context("max_abs bound")?
                    && cosine_defect <= leg["cosine_defect"].as_f64().context("cosine bound")?,
                "step48 logits outside frozen bounds: max_abs={worst_abs} cosine_defect={cosine_defect}"
            );
            println!(
                "TRAJECTORY step48_logits max_abs={worst_abs:.4} cosine_defect={cosine_defect:.6}"
            );
            // entropy within frozen max_abs
            let got_entropy = s.clone_dtoh(&r.entropies)?;
            let want_entropy = f32s("step48_entropy_bf16_f32")?;
            ensure!(
                want_entropy.len() == got_entropy.len(),
                "entropy fixture {} vs engine {} rows",
                want_entropy.len(),
                got_entropy.len()
            );
            let ent_bound = limits["step48_entropy_bf16_f32"]["max_abs"]
                .as_f64()
                .context("entropy bound")?;
            let ent_worst = got_entropy
                .iter()
                .zip(&want_entropy)
                .map(|(g, w)| (g - w).abs() as f64)
                .fold(0f64, f64::max);
            ensure!(
                ent_worst <= ent_bound,
                "step48 entropy outside frozen bound: {ent_worst}"
            );
            println!("TRAJECTORY step48_entropy max_abs={ent_worst:.6}");
            // accept mask mismatch count
            let got_accept: Vec<u8> = s.clone_dtoh(&r.accept_mask)?;
            // 2026-11-01: the frozen accept_mask is BOOL (1 byte); the f32s
            // read reinterpreted 4 bools per float and compared 64 of 256
            // positions.
            let want_accept: Vec<bool> = pick("step48_accept_mask")?
                .data()
                .iter()
                .map(|b| *b != 0)
                .collect();
            ensure!(
                want_accept.len() == got_accept.len(),
                "accept fixture {} vs engine {} rows",
                want_accept.len(),
                got_accept.len()
            );
            let allow = limits["step48_accept_mask"]["mismatch"]
                .as_f64()
                .context("accept mismatch bound")?;
            let mism = got_accept
                .iter()
                .zip(&want_accept)
                .filter(|(g, w)| (**g != 0) != **w)
                .count() as f64;
            ensure!(mism <= allow, "step48 accept mismatches {mism} > {allow}");
            println!("TRAJECTORY step48_accept mismatches={mism}/{allow}");
            // argmax ids with the frozen margin rule; the top2 fixture is
            // [rows, 2] = (top1, top2) descending (verified against
            // step48_logits), margin = top1 - top2 per row.
            let got_argmax: Vec<i32> = s.clone_dtoh(&r.argmax_cur)?;
            let want_argmax = i64s("step48_argmax_ids")?;
            let margin_cut = leg["margin_cut"].as_f64().context("margin cut")?;
            let top2 = f32s("step48_top2_bf16_f32")?;
            ensure!(
                want_argmax.len() == got_argmax.len() && top2.len() == 2 * want_argmax.len(),
                "argmax fixture {} vs engine {} rows, top2 {} elements",
                want_argmax.len(),
                got_argmax.len(),
                top2.len()
            );
            let arg_mism = got_argmax
                .iter()
                .zip(want_argmax.iter().zip(top2.as_chunks::<2>().0.iter()))
                .filter(|(g, (w, pair))| {
                    **g as i64 != **w && f64::from(pair[0] - pair[1]) > margin_cut
                })
                .count();
            ensure!(
                arg_mism == 0,
                "step48 argmax margins violated on {arg_mism} rows"
            );
            println!("TRAJECTORY step48_argmax margin_cut={margin_cut:.2} violations=0");
            let _ = (canvas, vocab);
        }
        let _ = (&multinomial48, &renoise48);
        println!("TRAJECTORY step48 PASS (bounds from FROZEN.json)");
        Ok(())
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    anyhow::bail!("CUDA feature required");
}

#[test]
#[ignore = "GPU; proves CPU Philox words/uniforms bit-match CUDA and Box-Muller normals match libdevice ULP bounds"]
fn philox_image_noise_cpu_matches_cuda_kernel_gpu() -> Result<()> {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    {
        use crate::backend::gpu::Device;
        use crate::backend::gpu::cubin;
        use crate::backend::gpu::ops::common as ops;
        use crate::models::minimax_h3::STREAM_IMAGE_NOISE;
        use crate::models::minimax_h3::image_noise_draw;
        use crate::models::minimax_h3::philox_uniform_f32;

        // 2026-11-26 correction: `philox_words` / `philox_uniform_f32` matches CUDA `philox_uniform_f32` at 0 differing bits;
        // Box-Muller normals use documented CUDA libdevice f32 bounds (`logf <= 1 ULP`, `sqrtf = 0`, `sinf`/`cosf <= 2 ULP`,
        // plus multiply rounding <= 0.5 ULP -> <= 4 ULP total) against host libm.
        const MAX_NORMAL_ULP: u32 = 4;
        const MAX_NORMAL_ABS: f64 = 2.0e-6;
        const MAX_NORMAL_REL_L2: f64 = 2.0e-7;

        let ulp_diff = |a: f32, b: f32| -> u32 {
            let ord = |x: f32| -> u32 {
                let u = x.to_bits();
                if (u & 0x8000_0000) != 0 {
                    !u
                } else {
                    u | 0x8000_0000
                }
            };
            ord(a).abs_diff(ord(b))
        };

        let dev = Device::new(0)?;
        let s = &dev.stream;
        let sample = cubin::module(&dev.ctx, "sample")?;
        let uniform_f32 = sample.load_function("philox_uniform_f32")?;
        let normal_f32 = sample.load_function("philox_normal_f32")?;

        // Production 2048x2048 H3-Image latent extent: 24 * 128 * 128 = 393,216 floats.
        let count = 24usize * 128 * 128;
        let seed = 42u64;
        let grid = ops::grid(count.div_ceil(4).div_ceil(256).max(1), 256);

        // 1. Exact 0-bit check on Philox words & [0, 1) uniforms.
        let cpu_u = philox_uniform_f32(seed, STREAM_IMAGE_NOISE, count);
        ensure!(cpu_u.len() == count, "CPU Philox uniform length mismatch");
        let gpu_u_buf = s.alloc_zeros::<f32>(count)?;
        unsafe {
            s.launch_builder(&uniform_f32)
                .arg(&seed)
                .arg(&STREAM_IMAGE_NOISE)
                .arg(&gpu_u_buf)
                .arg(&(count as i64))
                .launch(grid)?;
        }
        let gpu_u = s.clone_dtoh(&gpu_u_buf)?;
        let mut uniform_bit_diffs = 0usize;
        let mut first_u_diff = None;
        for (i, (&c, &g)) in cpu_u.iter().zip(&gpu_u).enumerate() {
            if c.to_bits() != g.to_bits() {
                uniform_bit_diffs += 1;
                if first_u_diff.is_none() {
                    first_u_diff = Some((i, c.to_bits(), g.to_bits()));
                }
            }
        }
        let neg_u = philox_uniform_f32(seed + 1, STREAM_IMAGE_NOISE, count);
        let neg_u_diffs = neg_u
            .iter()
            .zip(&gpu_u)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        // 2. Box-Muller standard normals against documented CUDA libdevice ULP bounds.
        let cpu_n = image_noise_draw(seed, count);
        ensure!(cpu_n.len() == count, "CPU Philox normal length mismatch");
        let gpu_n_buf = s.alloc_zeros::<f32>(count)?;
        unsafe {
            s.launch_builder(&normal_f32)
                .arg(&seed)
                .arg(&STREAM_IMAGE_NOISE)
                .arg(&gpu_n_buf)
                .arg(&(count as i64))
                .launch(grid)?;
        }
        let gpu_n = s.clone_dtoh(&gpu_n_buf)?;

        let mut normal_bit_diffs = 0usize;
        let mut max_ulp = 0u32;
        let mut max_abs = 0.0f64;
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        let mut first_n_diff = None;
        for (i, (&c, &g)) in cpu_n.iter().zip(&gpu_n).enumerate() {
            ensure!(
                c.is_finite() && g.is_finite(),
                "non-finite Philox normal at {i}"
            );
            let d = (f64::from(c) - f64::from(g)).abs();
            max_abs = max_abs.max(d);
            sq_err += d * d;
            sq_ref += f64::from(g) * f64::from(g);
            if c.to_bits() != g.to_bits() {
                normal_bit_diffs += 1;
                let ulp = ulp_diff(c, g);
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
                if first_n_diff.is_none() {
                    first_n_diff = Some((i, c, g, c.to_bits(), g.to_bits()));
                }
            }
        }
        let rel_l2 = (sq_err / sq_ref).sqrt();
        let neg_n = image_noise_draw(seed + 1, count);
        let neg_n_diffs = neg_n
            .iter()
            .zip(&gpu_n)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        println!(
            "PHILOX_IMAGE_CPU_VS_CUDA count={count} seed={seed} stream={STREAM_IMAGE_NOISE} uniform_bit_diffs={uniform_bit_diffs} uniform_neg_diffs={neg_u_diffs} normal_bit_diffs={normal_bit_diffs} max_ulp={max_ulp} max_abs={max_abs:.6e} rel_l2={rel_l2:.6e} first_normal_diff={first_n_diff:?} neg_seed_diffs={neg_n_diffs}"
        );
        ensure!(
            uniform_bit_diffs == 0,
            "CPU philox_uniform_f32 differed from CUDA on {uniform_bit_diffs}/{count} entries (first={first_u_diff:?})"
        );
        ensure!(
            neg_u_diffs > count - 64,
            "uniform negative control seed+1 only differed on {neg_u_diffs}/{count} entries"
        );
        ensure!(
            max_ulp <= MAX_NORMAL_ULP && max_abs <= MAX_NORMAL_ABS && rel_l2 <= MAX_NORMAL_REL_L2,
            "CPU image_noise_draw exceeded libdevice ULP bound vs CUDA philox_normal_f32: max_ulp={max_ulp} (limit {MAX_NORMAL_ULP}), max_abs={max_abs:.6e}, rel_l2={rel_l2:.6e}"
        );
        ensure!(
            neg_n_diffs == count,
            "normal negative control seed+1 differed on {neg_n_diffs}/{count} entries (expected {count})"
        );
        Ok(())
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    anyhow::bail!("CUDA feature required");
}

#[test]
#[ignore = "requires coordinator-granted GPU window"]
fn diffusion_resident_cohort_synthetic_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    use crate::backend::gpu::contracts::Scratch;
    use crate::backend::gpu::engine::{HOST_MARK, TieredCall, contribute_tiered};
    use crate::backend::gpu::ops::moe::PrefillOps;
    let rows_cap = 2usize;
    let top_k = 1usize;
    let experts = 2usize;
    let hidden = 8usize;
    let inter = 8usize;
    let gu_stride = 2 * inter * hidden;
    let dn_stride = hidden * inter;
    let slot_elems = gu_stride + dn_stride;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = PrefillOps::new_with_boundaries(
        &device.ctx,
        s,
        crate::model_spec::ExpertFormat::Bf16,
        crate::model_spec::SwigluRounding::GeluTwice,
        crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
    )?;
    let scratch_bytes =
        crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes_mixed_with_boundary(
            rows_cap,
            rows_cap,
            top_k,
            experts,
            hidden,
            (inter, inter),
            (
                None,
                crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
            ),
        )?;
    let cohort_scratch = s.alloc_zeros::<u8>(scratch_bytes as usize)?;
    let mut slot_bytes = Vec::with_capacity(experts * slot_elems);
    for fill in [1.0f32, 0.0f32] {
        slot_bytes.extend(std::iter::repeat_n(bf16::from_f32(fill), slot_elems));
    }
    let gpu_slots = s.clone_htod(&slot_bytes)?;
    let host_arena = ExpertHost::Pageable(vec![slot_bytes[slot_elems..].to_vec()]);
    let x_experts = s.clone_htod(&vec![bf16::from_f32(1.0); rows_cap * hidden])?;
    let mut ids = s.clone_htod(&vec![0i32; rows_cap * top_k])?;
    let weights = s.clone_htod(&vec![1.0f32; rows_cap * top_k])?;
    let mut generation = s.clone_htod(&vec![0u64; rows_cap * top_k])?;
    let mut slot_generation = s.clone_htod(&vec![0u64; experts])?;
    let mut contributions = s.alloc_zeros::<bf16>(rows_cap * top_k * hidden)?;
    let mut done = s.alloc_zeros::<u32>(rows_cap * top_k)?;
    let shared_gate = s.clone_htod(&vec![bf16::ZERO; inter * hidden])?;
    let shared_down = s.clone_htod(&vec![bf16::ZERO; hidden * inter])?;
    let mut staging_gu = s.alloc_zeros::<bf16>(gu_stride)?;
    let mut staging_dn = s.alloc_zeros::<bf16>(dn_stride)?;
    let mut wave_slots_gu = s.clone_htod(&vec![0u64; experts])?;
    let mut wave_slots_dn = s.clone_htod(&vec![0u64; experts])?;
    let mut wave_valid = s.clone_htod(&vec![0u32; experts])?;
    let mut wave_active = s.alloc_zeros::<u32>(rows_cap * top_k)?;
    let mut run = |rows: usize,
                   tiers: &[u32],
                   ids_host: &[i32],
                   ids_dev: &[i32],
                   gens: &[u64]|
     -> Result<(Vec<bf16>, Vec<u32>)> {
        ensure!(
            ids_dev.len() == rows * top_k && gens.len() == rows * top_k,
            "synthetic cohort shape"
        );
        s.memcpy_htod(ids_dev, &mut ids.slice_mut(..ids_dev.len()))?;
        s.memcpy_htod(gens, &mut generation.slice_mut(..gens.len()))?;
        s.memset_zeros(&mut contributions)?;
        s.memset_zeros(&mut done)?;
        let scratch = Scratch {
            ptr: cohort_scratch.device_ptr(s).0,
            bytes: scratch_bytes,
        };
        contribute_tiered(TieredCall {
            ops: &ops,
            stream: s,
            scratch,
            gpu_slots: &gpu_slots,
            tiers,
            host_arena: &host_arena,
            disk_sources: &[],
            staging_gu: &mut staging_gu,
            staging_dn: &mut staging_dn,
            staging_slots: 1,
            wave_slots_gu: &mut wave_slots_gu,
            wave_slots_dn: &mut wave_slots_dn,
            wave_valid: &mut wave_valid,
            wave_active: &mut wave_active,
            x_experts: &x_experts,
            ids: &ids,
            ids_host,
            weights: &weights,
            generation: &generation,
            slot_generation: &mut slot_generation,
            shared_gate: &shared_gate,
            shared_down: &shared_down,
            contributions: &mut contributions,
            done: &mut done,
            rows,
            experts,
            top_k,
            hidden,
            expert_inter: inter,
        })?;
        let contrib = s.clone_dtoh(&contributions.slice(..rows * top_k * hidden))?;
        let done_host = s.clone_dtoh(&done.slice(..rows * top_k))?;
        Ok((contrib, done_host))
    };
    let (resident, resident_done) = run(1, &[0u32, 1], &[], &[0], &[0])?;
    ensure!(resident_done == [1], "resident done {resident_done:?}");
    ensure!(
        resident.iter().any(|value| value.to_bits() != 0),
        "resident contribution is zero"
    );
    let (ignored_host, ignored_done) = run(1, &[0u32, 1], &[1], &[0], &[0])?;
    ensure!(ignored_done == [1], "ignored-host done {ignored_done:?}");
    ensure!(
        resident
            .iter()
            .zip(&ignored_host)
            .all(|(left, right)| left.to_bits() == right.to_bits()),
        "resident cohort read ids_host"
    );
    let (staged, staged_done) = run(1, &[0u32, HOST_MARK], &[1], &[1], &[0])?;
    ensure!(staged_done == [1], "staged done {staged_done:?}");
    ensure!(
        resident
            .iter()
            .zip(&staged)
            .any(|(left, right)| left.to_bits() != right.to_bits()),
        "staged host expert matched the resident expert"
    );
    let (kept, kept_done) = run(1, &[0u32, HOST_MARK], &[1], &[1], &[7])?;
    ensure!(kept_done == [1], "generation 7 done {kept_done:?}");
    ensure!(
        staged
            .iter()
            .zip(&kept)
            .all(|(left, right)| left.to_bits() == right.to_bits()),
        "assignment generation 7 changed the staged contribution"
    );
    let err = run(2, &[0u32, HOST_MARK], &[1, 1], &[1, 1], &[7, 9])
        .err()
        .context("disagreeing staged generations were accepted")?;
    ensure!(
        format!("{err:#}").contains("assignment generations disagree"),
        "unexpected staged generation error: {err:#}"
    );
    Ok(())
}

/// Ranks of the positions of a linear's input: a pseudo-random half of the positions carries rank 0..input / 2
/// (the plus values, in rank order), the other half rank input / 2..input (their negatives, in rank order); an
/// odd input leaves one position at `usize::MAX`.
#[cfg(feature = "cuda")]
fn mixed_ranks(input: usize) -> Vec<usize> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = state;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    let mut order: Vec<usize> = (0..input).collect();
    for i in (1..input).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let mut ranks = vec![usize::MAX; input];
    for (rank, &position) in order.iter().enumerate().take(input / 2 * 2) {
        ranks[position] = rank;
    }
    ranks
}

/// The largest m up to 7 for which every sum of the values 1 + h / 2^m over an input of this length is exact
/// in F32.
#[cfg(feature = "cuda")]
fn mixed_fraction_bits(input: usize) -> u32 {
    let mut bits = 7;
    while (input as u64) << (bits + 1) > 1u64 << 24 {
        bits -= 1;
    }
    bits
}

/// Every dense linear of the DiffusionGemma canvas path through the shared Lt plans at the model's shapes.
/// Setup binds one plan per row count (its wall time and heuristic calls are printed), and every plan over a
/// split K must reduce in the compute type. At `canvas` rows each linear then returns exactly zero for operands
/// whose exact F32 sum is zero: a pseudo-random half of the input positions carries the values and the other
/// half their negatives, so that a split of the input into three or more parts, reduced in BF16, leaves a
/// non-zero output. A split into two parts is not seen in a BF16 output: the two parts round symmetrically.
/// Last comes a one-hot-per-row product that a wrong row, column or leading dimension misreads.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FLYINGFISH_RUNTIME_DIR"]
fn diffusion_dense_linears_gpu() -> Result<()> {
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::engine::models::diffusion::load::{
        DenseLinears, prepare_dense_linears,
    };
    use crate::backend::gpu::engine::models::diffusion::tiered::{linear, linear_stored_weight};
    use crate::backend::gpu::ops::blas::Blas;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let runtime = std::path::PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    let canvas = usize::try_from(spec.canvas_length.context("canvas length missing")?)?;
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let ops = crate::backend::gpu::ops::common::Ops::new_with_swiglu_rounding(
        &device.ctx,
        spec.swiglu_rounding(),
    )?;
    let blas = Blas::new(
        &device,
        &ops,
        &runtime,
        std::rc::Rc::new(Closure::new(false, "Diffusion dense linears".into())),
    )?;
    let linears = DenseLinears::read(&spec)?.linears;
    let calls = blas.lt_heuristic_calls();
    let started = std::time::Instant::now();
    prepare_dense_linears(&blas, &spec, canvas)?;
    let wall_ms = started.elapsed().as_secs_f64() * 1e3;
    let calls = blas.lt_heuristic_calls() - calls;
    println!(
        "DIFFUSION_LINEAR_SETUP linears={} plans={} heuristic_calls={calls} wall_ms={wall_ms:.3}",
        linears.len(),
        linears.len() * canvas
    );
    ensure!(
        calls == linears.len() * canvas,
        "setup made {calls} heuristic calls for {} plans",
        linears.len() * canvas
    );
    let mut defects = 0usize;
    let plans = blas.lt_split_k_plans();
    let plans_pass = plans.0 == plans.1;
    defects += usize::from(!plans_pass);
    println!(
        "{} diffusion_linear_plans split_k={} compute_type={}",
        if plans_pass { "PASS" } else { "DEFECT" },
        plans.0,
        plans.1
    );
    for l in &linears {
        let (output, input) = (l.output, l.input);
        let run = |w: &crate::backend::gpu::CudaSlice<bf16>,
                   x: &crate::backend::gpu::CudaSlice<bf16>,
                   y: &mut crate::backend::gpu::CudaSlice<bf16>| {
            if l.stored {
                linear_stored_weight(&blas, w, x, y, canvas, output, input)
            } else {
                linear(&blas, w, x, y, canvas, output, input)
            }
        };
        let weight_of = |summand: &dyn Fn(usize, usize) -> f32| {
            (0..output * input)
                .map(|n| {
                    let (o, i) = if l.stored {
                        (n % output, n / output)
                    } else {
                        (n / input, n % input)
                    };
                    bf16::from_f32(summand(o, i))
                })
                .collect::<Vec<_>>()
        };
        // Reduction: the exact F32 sum of each output is zero. The values of an output are 1 + h / 2^m with h
        // below 2^m; a pseudo-random half of the input positions carries them and the other half their
        // negatives. Every partial sum is a multiple of 2^-m below 2^24 of them, exact in F32.
        let ranks = mixed_ranks(input);
        let half = input / 2;
        let bits = mixed_fraction_bits(input);
        let unit = 1.0 / (1u64 << bits) as f32;
        let mixed = |o: usize, i: usize| -> f32 {
            let rank = ranks[i];
            if rank == usize::MAX {
                return 0.0;
            }
            let (minus, r) = if rank >= half {
                (true, rank - half)
            } else {
                (false, rank)
            };
            let mut x = (o as u64)
                .wrapping_mul(0x0100_0000_01B3)
                .wrapping_add(r as u64 + 1);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let h = ((x ^ (x >> 31)) >> 33) & ((1u64 << bits) - 1);
            let value = 1.0 + h as f32 * unit;
            if minus { -value } else { value }
        };
        let w = s.clone_htod(&weight_of(&mixed))?;
        let x = s.clone_htod(&vec![bf16::ONE; canvas * input])?;
        let mut y = s.alloc_zeros::<bf16>(canvas * output)?;
        let result = run(&w, &x, &mut y);
        s.synchronize()?;
        let nonzeros = match result {
            Ok(()) => s
                .clone_dtoh(&y)?
                .iter()
                .filter(|v| v.to_f32() != 0.0)
                .count(),
            Err(error) => {
                println!(
                    "DEFECT diffusion_linear_cell output={output} input={input} stored={} error={error:#}",
                    l.stored
                );
                usize::MAX
            }
        };
        let reduction_pass = nonzeros == 0;
        defects += usize::from(!reduction_pass);
        println!(
            "{} diffusion_linear_reduction output={output} input={input} stored={} nonzeros={nonzeros}",
            if reduction_pass { "PASS" } else { "DEFECT" },
            l.stored
        );
        // Indexing: one hot input per row at a row-dependent column, a weight that varies along both extents.
        let column = |r: usize| (r * 13) % input;
        let varying = |o: usize, i: usize| ((o * 17 + i * 31) % 251 + 1) as f32;
        let w = s.clone_htod(&weight_of(&varying))?;
        let mut input_rows = vec![bf16::ZERO; canvas * input];
        for r in 0..canvas {
            input_rows[r * input + column(r)] = bf16::from_f32((r % 7 + 1) as f32);
        }
        let x = s.clone_htod(&input_rows)?;
        let result = run(&w, &x, &mut y);
        s.synchronize()?;
        let wrong = match result {
            Ok(()) => s.clone_dtoh(&y)?.chunks_exact(output).enumerate().fold(
                0usize,
                |wrong, (r, row)| {
                    let column = column(r);
                    row.iter().zip(0..output).fold(wrong, |wrong, (v, o)| {
                        let expected = bf16::from_f32((r % 7 + 1) as f32 * varying(o, column));
                        wrong + usize::from(*v != expected)
                    })
                },
            ),
            Err(error) => {
                println!(
                    "DEFECT diffusion_linear_cell output={output} input={input} stored={} error={error:#}",
                    l.stored
                );
                defects += 1;
                usize::MAX
            }
        };
        let index_pass = wrong == 0;
        defects += usize::from(!index_pass);
        println!(
            "{} diffusion_linear_index output={output} input={input} stored={} wrong={wrong}",
            if index_pass { "PASS" } else { "DEFECT" },
            l.stored
        );
    }
    ensure!(
        defects == 0,
        "DEFECT diffusion_dense_linears_gpu defects={defects}"
    );
    println!(
        "PASS diffusion_dense_linears_gpu linears={} plans={}",
        linears.len(),
        linears.len() * canvas
    );
    Ok(())
}

/// Registered host bytes per device byte that registering pinned host memory takes: 512 on an RTX 4090
/// (driver 595.112.07, CUDA 13.2), 2,097,152 B for each registered GiB from 1 GiB to 16 GiB, with the
/// memory pool's counters unchanged.
#[cfg(feature = "cuda")]
const REGISTERED_BYTES_PER_DEVICE_BYTE: u64 = 512;

/// Bytes the default memory pool reserves its segments in, on an RTX 4090 (driver 595.112.07, CUDA 13.2):
/// from an empty pool every reservation is a multiple of it, for single allocations of 2 MiB to 17.98 GB
/// and for sequences of two and three allocations.
#[cfg(feature = "cuda")]
const POOL_SEGMENT_BYTES: u64 = 33_554_432;

/// The device bytes the pool may reserve beyond the plan's allocations: each one rounded up to its
/// segment size.
#[cfg(feature = "cuda")]
fn pool_padding_bound(allocations: &[u64]) -> i128 {
    let segment = i128::from(POOL_SEGMENT_BYTES);
    allocations
        .iter()
        .copied()
        .map(|bytes| {
            let segments = bytes / POOL_SEGMENT_BYTES + u64::from(bytes % POOL_SEGMENT_BYTES != 0);
            i128::from(segments) * segment - i128::from(bytes)
        })
        .sum()
}

/// The device bytes a registration of `pinned_bytes` may take: the registered bytes at the measured
/// ratio, counted up to the allocation granularity; none without a registration.
#[cfg(feature = "cuda")]
fn registration_bound(pinned_bytes: u64, granularity: u64) -> Result<u64> {
    if pinned_bytes == 0 {
        return Ok(0);
    }
    let cost = pinned_bytes / REGISTERED_BYTES_PER_DEVICE_BYTE;
    cost.div_ceil(granularity)
        .checked_mul(granularity)
        .context("registration bound overflow")
}

/// A load with the device budget unset on real weights, DiffusionGemma through the canvas plan and
/// Clover through the block plan. The bytes the load took from the device beyond what the plan
/// counted are the memory pool's padding of the plan's step, bounded by each of the plan's allocations
/// rounded up to the pool's segment size, and the bytes outside the pool that the step's registrations
/// of pinned host memory take, bounded by their measured cost; the count exceeds the placed bytes by no
/// more than the same bounds. The load places nothing after the plan's last allocation.
// 2026-12-15 gate correction: the bound was the granularity times three allocations, 6,291,456 B, and the Clover load took 90,177,536 B beyond the count.
// 2026-12-15 second gate correction: the padding bound was one granule an allocation, 2,097,152 B on the block plan, and its step padded 4,194,304 B.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FLYINGFISH_RUNTIME_DIR"]
fn diffusion_plan_account_gpu() -> Result<()> {
    use crate::backend::{Settings, SpecBudget, TreeBuilder};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let target =
        std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(std::path::PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        )),
        prefix_cache: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        device_budget_gib: None,
    };
    let free = || -> Result<u64> {
        let (free, _) = cudarc::driver::CudaContext::new(0)?.mem_get_info()?;
        Ok(free as u64)
    };
    let before_load = free()?;
    let mut model = crate::backend::gpu::engine::Engine::load(&target, 0, 4096, None, settings)?;
    model.check_ready()?;
    model.reset()?;
    let after_load = free()?;
    let runtime = model
        .diffusion
        .as_ref()
        .context("diffusion runtime missing")?;
    let counted = runtime.plan_device_bytes;
    let free_after_plan = runtime.free_after_plan;
    let placed = before_load.saturating_sub(after_load);
    let residual = i128::from(placed) - i128::from(counted);
    // The load makes no device allocation after the plan's last one: the two readings are equal.
    let after_plan = i128::from(free_after_plan) - i128::from(after_load);
    let granularity = u64::try_from(model.device.allocation_granularity()?)?;
    let padding_bound = pool_padding_bound(&runtime.plan_allocation_bytes);
    let registration_bound =
        i128::from(registration_bound(runtime.pinned_host_bytes, granularity)?);
    // The pool's padding is its reserved bytes beyond its live bytes; the step's is their change.
    let padding = (i128::from(runtime.pool_after_plan.reserved)
        - i128::from(runtime.pool_after_plan.used))
        - (i128::from(runtime.pool_at_sensing.reserved) - i128::from(runtime.pool_at_sensing.used));
    let outside = residual - padding;
    if let Program::Gemma(state) = &runtime.program
        && let ExpertHost::Pinned {
            arena, prefetch, ..
        } = &state.expert_host
    {
        let blocks = state
            .expert_tier
            .iter()
            .filter(|&&tier| tier >= HOST_MARK)
            .count();
        let resident = state.expert_tier.len() - blocks;
        ensure!(
            prefetch.is_some()
                == (state.staging_dn.len() * 3 * resident
                    == super::super::super::STAGING_SLOTS * state.expert_gpu_slots.len()),
            "pinned expert prefetch placement mismatch"
        );
        ensure!(
            state.expert_disk.is_empty()
                && blocks > 0
                && resident > 0
                && arena.len() * resident == state.expert_gpu_slots.len() * blocks
                && outside == 0,
            "pinned host coverage or device registration accounting mismatch"
        );
    }
    println!(
        "DIFFUSION_PLAN_ACCOUNT before_load={before_load} free_after_plan={free_after_plan} after_load={after_load} placed={placed} counted={counted} residual={residual} after_plan={after_plan} granularity={granularity} allocations={} allocation_bytes={:?} padding_bound={padding_bound} pinned_host_bytes={} registration_bound={registration_bound} padding_step={padding} outside_step={outside}",
        runtime.plan_allocation_bytes.len(),
        runtime.plan_allocation_bytes,
        runtime.pinned_host_bytes
    );
    ensure!(
        padding <= padding_bound
            && outside <= registration_bound
            && residual >= -(padding_bound + registration_bound),
        "canvas plan placed {placed} B on the device and counted {counted} B: {padding} B of pool padding and {outside} B outside the pool after the sensing, against bounds of {padding_bound} B and {registration_bound} B"
    );
    ensure!(
        after_plan == 0,
        "canvas load placed {after_plan} B after the plan's last allocation"
    );
    println!("PASS diffusion_plan_account_gpu");
    Ok(())
}

/// Distance of a tap from its reference: the largest absolute difference, the root mean square
/// difference, the cosine, and the three largest differences with their index and both values.
struct TapDistance {
    max_abs: f64,
    rmse: f64,
    cosine: f64,
    largest: [(f64, usize, f32, f32); 3],
}

/// Spacing of two neighbouring BF16 values at the magnitude of `v`.
fn bf16_spacing(v: f32) -> f32 {
    let a = v.abs();
    if a == 0.0 || !a.is_finite() {
        return f32::NAN;
    }
    2.0f32.powi(
        if a < 2.0f32.powi(-126) {
            -126
        } else {
            a.log2().floor() as i32
        } - 7,
    )
}

fn tap_distance(got: &[bf16], want: &[bf16]) -> Result<TapDistance> {
    ensure!(
        !want.is_empty() && got.len() >= want.len(),
        "tap extent mismatch"
    );
    let (mut max_abs, mut sq, mut dot, mut gg, mut ww) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut largest = [(0.0f64, 0usize, 0.0f32, 0.0f32); 3];
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let (g, w) = (f64::from(g.to_f32()), f64::from(w.to_f32()));
        ensure!(
            g.is_finite() && w.is_finite(),
            "non-finite value at index {i}"
        );
        let d = (g - w).abs();
        max_abs = max_abs.max(d);
        sq += d * d;
        dot += g * w;
        gg += g * g;
        ww += w * w;
        if d > largest[2].0 {
            largest[2] = (d, i, g as f32, w as f32);
            if d > largest[1].0 {
                largest.swap(1, 2);
                if d > largest[0].0 {
                    largest.swap(0, 1);
                }
            }
        }
    }
    Ok(TapDistance {
        max_abs,
        rmse: (sq / want.len() as f64).sqrt(),
        cosine: if gg > 0.0 && ww > 0.0 {
            dot / (gg * ww).sqrt()
        } else {
            f64::NAN
        },
        largest,
    })
}

/// For a prompt whose every token is shifted, one minus the cosine to the reference must exceed that of
/// the forward run by this factor in every cell.
const CONTROL_FACTOR: f64 = 4.0;

/// Distance in the vocabulary by which every token of the control's prompt is moved.
const TOKEN_SHIFT: u32 = 1000;

/// Real-weights DiffusionGemma encoder tap gate against a frozen publisher reference
/// (`FF_DIFFUSION_REFERENCE/FROZEN.json` + `encoder_p300.safetensors`) with a shifted-prompt
/// discriminating control at every cell.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_DIFFUSION_REFERENCE, FLYINGFISH_RUNTIME_DIR"]
fn diffusion_encoder_reference_gpu() -> Result<()> {
    use crate::backend::{Settings, SpecBudget, TreeBuilder};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let reference = std::path::PathBuf::from(
        std::env::var_os("FF_DIFFUSION_REFERENCE").context("FF_DIFFUSION_REFERENCE missing")?,
    );
    let frozen: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference.join("FROZEN.json"))?)?;
    ensure!(frozen["status"] == "FROZEN", "reference is not frozen");
    let encoder_bytes = std::fs::read(reference.join("encoder_p300.safetensors"))?;
    let encoder_file = SafeTensors::deserialize(&encoder_bytes)?;
    let prompt: Vec<u32> = crate::test_support::read_i64(&encoder_file, "prompt_ids")?
        .iter()
        .map(|v| u32::try_from(*v).context("prompt id overflows u32"))
        .collect::<Result<_>>()?;
    ensure!(prompt.len() >= 256, "prompt shorter than 256 tokens");
    let target =
        std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(std::path::PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        )),
        prefix_cache: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        device_budget_gib: Some(14),
    };
    let mut model = crate::backend::gpu::engine::Engine::load(&target, 0, 4096, None, settings)?;
    model.check_ready()?;
    model.reset()?;

    let hidden = 2816usize;
    let s = model.stream_public();
    let capture_taps =
        |model: &mut crate::backend::gpu::engine::Engine, ids: &[u32]| -> Result<Vec<Vec<bf16>>> {
            let layers = model.diffusion_layer_count();
            {
                let (_, r) = model.diffusion_runtime_public();
                let mut tap_bufs = Vec::with_capacity(layers);
                for _ in 0..layers {
                    tap_bufs.push(s.alloc_zeros::<bf16>(1)?);
                }
                r.tap_capture = Some(tap_bufs);
            }
            model.diffusion_encoder_chunk_public(ids)?;
            let taps = model
                .diffusion_runtime_public()
                .1
                .tap_capture
                .take()
                .context("tap_capture missing")?;
            taps.iter()
                .map(|buf| {
                    let values = s.clone_dtoh(buf)?;
                    Ok(values)
                })
                .collect::<Result<Vec<_>>>()
        };

    let got_taps = capture_taps(&mut model, &prompt[..256])?;
    let mut defects = 0usize;
    let mut want_taps = Vec::new();
    let mut bounds_rmse = Vec::new();
    let mut forward_cosines = Vec::new();
    for layer in [0usize, 5, 17, 29] {
        let key = format!("layer_{layer:02}");
        let mut want: Vec<bf16> = encoder_file
            .tensor(&key)
            .with_context(|| format!("encoder tensor {key} missing"))?
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes(*b))
            .collect();
        let got = &got_taps[layer];
        ensure!(
            got.len() == 256 * hidden && want.len() >= 256 * hidden,
            "tap {key} extent mismatch"
        );
        want.truncate(256 * hidden);
        let d = tap_distance(got, &want)?;
        let bound_max = frozen["cells"][&key]["bound"]["max"]
            .as_f64()
            .with_context(|| format!("missing bound.max for {key}"))?;
        let bound_rmse = frozen["cells"][&key]["bound"]["rmse"]
            .as_f64()
            .with_context(|| format!("missing bound.rmse for {key}"))?;
        let pass = d.max_abs <= bound_max && d.rmse <= bound_rmse;
        defects += usize::from(!pass);
        println!(
            "{} diffusion_encoder_cell key={key} max={:.6} rmse={:.6} cos={:.6} bound_max={bound_max:.6} bound_rmse={bound_rmse:.6}",
            if pass { "PASS" } else { "DEFECT" },
            d.max_abs,
            d.rmse,
            d.cosine
        );
        for (rank, (diff, index, g, w)) in d.largest.iter().enumerate() {
            println!(
                "DIFFUSION_ENCODER_LARGEST key={key} rank={} row={} channel={} got={g} want={w} ulp={:.3}",
                rank + 1,
                index / hidden,
                index % hidden,
                *diff / f64::from(bf16_spacing(*w))
            );
        }
        want_taps.push(want);
        bounds_rmse.push(bound_rmse);
        forward_cosines.push(d.cosine);
    }

    // Discriminating control: for a prompt whose every token is shifted, one minus the cosine to the
    // reference exceeds that of the forward run by CONTROL_FACTOR in every cell. The rmse of that prompt
    // and of a reversed prompt over the cell's rmse bound is printed.
    let vocab = model.model_spec.vocab;
    ensure!(
        vocab > TOKEN_SHIFT,
        "vocabulary shorter than the token shift"
    );
    let shifted: Vec<u32> = prompt[..256]
        .iter()
        .map(|&id| (id + TOKEN_SHIFT) % vocab)
        .collect();
    model.reset()?;
    let ctrl_taps = capture_taps(&mut model, &shifted)?;
    model.reset()?;
    let reversed: Vec<u32> = prompt[..256].iter().rev().copied().collect();
    let reversed_taps = capture_taps(&mut model, &reversed)?;
    for (layer, ((want, bound_rmse), forward_cos)) in [0usize, 5, 17, 29].into_iter().zip(
        want_taps
            .iter()
            .zip(bounds_rmse.iter())
            .zip(forward_cosines.iter()),
    ) {
        let key = format!("layer_{layer:02}");
        let d = tap_distance(&ctrl_taps[layer], want)?;
        let ctrl_ok = 1.0 - d.cosine >= CONTROL_FACTOR * (1.0 - *forward_cos);
        defects += usize::from(!ctrl_ok);
        println!(
            "{} diffusion_encoder_control key={key} one_minus_cos={:.6} forward_one_minus_cos={:.6} factor={CONTROL_FACTOR}",
            if ctrl_ok { "PASS" } else { "DEFECT" },
            1.0 - d.cosine,
            1.0 - *forward_cos
        );
        let r = tap_distance(&reversed_taps[layer], want)?;
        println!(
            "DIFFUSION_ENCODER_WRONG_INPUT key={key} shifted_rmse={:.6} shifted_over_bound={:.3} reversed_rmse={:.6} reversed_over_bound={:.3}",
            d.rmse,
            d.rmse / *bound_rmse,
            r.rmse,
            r.rmse / *bound_rmse
        );
    }
    ensure!(
        defects == 0,
        "DEFECT diffusion_encoder_reference_gpu cells={defects}"
    );
    println!("PASS diffusion_encoder_reference_gpu");
    Ok(())
}
