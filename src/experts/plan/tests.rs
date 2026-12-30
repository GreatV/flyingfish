#[test]
fn block_cohorts_preserve_all_routes_with_bounded_tiers() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 40,
        experts: 256,
        hidden: 2048,
        intermediate: 512,
        top_k: 8,
    };
    let layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &geometry,
    )?;
    let slot = layout.slot_bytes();
    assert_eq!(slot, 6_291_456);
    for (device, host, copies) in [(18u64 << 30, 40u64 << 30, 2), (41 * slot, 16 * slot, 1)] {
        assert_eq!(
            staging_capacity(geometry, layout.clone(), 32, device, host, copies).is_err(),
            device / slot < 256
        );
        let (plan, admission) =
            cohort_capacity(geometry, layout.clone(), 32, device, host, copies, 256)?;
        assert_eq!(plan.span_rows, 32);
        assert_eq!(plan.wave_rows, 32);
        assert!(plan.slots_per_layer.iter().all(|&n| n > 0 && n < 256));
        assert!(plan.prefill_staging_slots > 0);
        assert!(u64::from(plan.slots_total() + plan.prefill_staging_slots) * slot <= device);
        assert!(plan.spare_blocks >= plan.prefill_staging_slots);
        assert!(u64::from(plan.host_blocks + plan.spare_blocks + 3 * copies.min(2)) * slot <= host);
        assert_eq!(
            u64::from(plan.slots_total() + plan.host_blocks) * slot + plan.disk_bytes,
            40 * 256 * slot
        );
        assert_eq!(admission.hard_cap(slot)?, plan.spare_blocks);
    }
    // Below one slot per layer the whole-tier host/disk plan admits;
    // an empty device errors.
    let (plan, _) = cohort_capacity(
        geometry,
        layout.clone(),
        32,
        40 * slot - 1,
        40 << 30,
        2,
        256,
    )?;
    assert!(plan.slots_per_layer.iter().all(|&n| n == 0));
    assert_eq!(plan.prefill_staging_slots, 39);
    // Host too small rejects at an admitted device size: 41 device slots
    // admit residency, but one slot of host after the 3*2*slot staging
    // IO cannot hold a host expert plus a live swap.
    assert!(cohort_capacity(geometry, layout.clone(), 32, 41 * slot, 7 * slot, 2, 256).is_err());
    assert!(cohort_capacity(geometry, layout, 32, 0, 40 << 30, 2, 256).is_err());
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 30,
        experts: 128,
        hidden: 2816,
        intermediate: 704,
        top_k: 8,
    };
    let layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &geometry,
    )?;
    let slot = layout.slot_bytes();
    for (available, staging, resident) in [(834u64, 16, 818), (32, 1, 31)] {
        let (plan, _) = cohort_capacity(
            geometry,
            layout.clone(),
            256,
            available * slot,
            40 << 30,
            2,
            16,
        )?;
        assert_eq!(plan.prefill_staging_slots, staging);
        assert_eq!(plan.slots_total(), resident);
        assert_eq!(u64::from(resident + staging) * slot, available * slot);
        assert_eq!(plan.span_rows, 256);
        let bytes = plan.host_blocks as usize * slot as usize;
        let mapped = crate::generate::prefill::pinned_mapping_bytes(1, bytes, 2 << 20, false);
        assert_eq!(mapped, bytes.div_ceil(512).next_multiple_of(2 << 20));
    }
    assert!(cohort_capacity(geometry, layout, 256, 834 * slot, 40 << 30, 2, 0).is_err());
    Ok(())
}

#[test]
fn native_staging_waves_follow_the_device_budget() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 3,
        layers: 42,
        experts: 288,
        hidden: 4096,
        intermediate: 2048,
        top_k: 8,
    };
    let layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Fp8W8a16Block {
            block: [128, 128],
            scale_dtype: safetensors::Dtype::F32,
        },
        &geometry,
    )?;
    let slot = layout.slot_bytes();
    assert_eq!(slot, 25_171_968);
    let host = 24u64 << 30;
    let (all, _) = staging_capacity(geometry, layout.clone(), 1, 42 * 8 * slot, host, 2)?;
    assert_eq!(all.prefill_staging_slots, 0);
    assert_eq!(all.slots_per_layer, vec![8; 42]);
    let (one_short, _) = staging_capacity(geometry, layout.clone(), 1, 42 * 8 * slot - 1, host, 2)?;
    assert_eq!(one_short.prefill_staging_slots, 8);
    assert_eq!(one_short.slots_total(), 40 * 8);
    assert_eq!(one_short.slots_per_layer[..40], [8; 40]);
    assert_eq!(one_short.slots_per_layer[40..], [0; 2]);
    let (pool_only, _) = staging_capacity(geometry, layout.clone(), 1, 8 * slot, host, 2)?;
    assert_eq!(pool_only.prefill_staging_slots, 8);
    assert_eq!(pool_only.slots_total(), 0);
    assert_eq!(
        pool_only.disk_bytes + u64::from(pool_only.host_blocks) * slot,
        42 * 288 * slot
    );
    let (wide, _) = staging_capacity(geometry, layout.clone(), 36, 8 * 288 * slot, host, 2)?;
    assert_eq!(wide.prefill_staging_slots, 288);
    assert_eq!(wide.slots_total(), 7 * 288);
    assert!(staging_capacity(geometry, layout.clone(), 1, 8 * slot - 1, host, 2).is_err());
    assert_eq!(staged_waves(geometry, 8, 311)?, 38);
    assert_eq!(staged_waves(geometry, 8, 42 * 8)?, 42);
    assert!(staged_waves(geometry, 8, 7).is_err());
    // GLM rows=4 hard cap, host-small bound, and deeper direct-IO ring accounting.
    let (capacity, admission) = staging_capacity(geometry, layout.clone(), 4, 80 << 30, host, 2)?;
    assert_eq!(capacity.spare_blocks, 32);
    assert_eq!(admission.hard_cap(slot)?, 32);
    assert!(capacity.slots_per_layer.iter().all(|&n| n >= 32));
    assert!(u64::from(capacity.slots_total()) * slot <= 80 << 30);
    assert!(u64::from(capacity.host_blocks + capacity.spare_blocks + 6) * slot <= host);
    assert!(staging_capacity(geometry, layout.clone(), 4, 80 << 30, 38 * slot, 2).is_err());
    let ring = 25_184_256u64;
    let (deeper, _) =
        staging_capacity_ring(geometry, layout.clone(), 4, 80 << 30, host, 2, (8, ring))?;
    assert_eq!(
        capacity.host_expert_bytes - deeper.host_expert_bytes,
        6 * ring
    );
    assert_eq!(capacity.host_blocks - deeper.host_blocks, 6);
    // One memory pool, at the readings of a GLM-5.3-Flash load on a 128 GB unified device: the
    // load's budget held 41,587,045,777 B after its workspace, the device side could take
    // 36,268,690,688 B and the host sensor read 80,183,136,256 B.
    let copy = (1, 8, ring);
    let stages = native_copy_stage_bytes(slot, copy)?;
    assert_eq!(stages, 251_805_696);
    let payload = |plan: &crate::experts::plan::Capacity| -> u64 {
        u64::from(
            plan.slots_total() + plan.prefill_staging_slots + plan.host_blocks + plan.spare_blocks,
        ) * slot
            + stages
    };
    // The pair the load took from the two sensors.
    let host_read = 80_183_136_256u64;
    let (split, _) = staging_capacity_ring(
        geometry,
        layout.clone(),
        4,
        36_268_690_688,
        host_read - host_read / 16,
        1,
        (8, ring),
    )?;
    assert_eq!(
        (split.slots_total(), split.host_blocks, split.spare_blocks),
        (1440, 2944, 32)
    );
    assert_eq!(payload(&split), 111_411_216_384);
    assert!(payload(&split) > 36_268_690_688 && payload(&split) > 41_587_045_777);
    let (one_device, one_host) = one_pool_staging_bytes(
        geometry,
        slot,
        4,
        Some(41_587_045_777),
        36_268_690_688,
        copy,
    )?;
    assert_eq!(one_device + one_host, 41_587_045_777);
    let (one, _) = staging_capacity_ring(
        geometry,
        layout.clone(),
        4,
        one_device,
        one_host,
        1,
        (8, ring),
    )?;
    assert_eq!(
        (
            one.slots_total(),
            one.prefill_staging_slots,
            one.host_blocks,
            one.spare_blocks
        ),
        (1609, 0, 1, 32)
    );
    assert_eq!(payload(&one), 41_584_177_152);
    assert!(payload(&one) <= 41_587_045_777);
    // The budget under the device room: the staging waves follow the budget.
    let (device, host) = one_pool_staging_bytes(
        geometry,
        slot,
        4,
        Some(22_823_134_810),
        52_134_743_296,
        copy,
    )?;
    assert_eq!(device + host, 22_823_134_810);
    let (small, _) =
        staging_capacity_ring(geometry, layout.clone(), 4, device, host, 1, (8, ring))?;
    assert_eq!(
        (
            small.slots_total(),
            small.prefill_staging_slots,
            small.host_blocks,
            small.spare_blocks
        ),
        (800, 32, 1, 32)
    );
    assert_eq!(payload(&small), 22_025_558_016);
    // The device room under the budget does not cut the budget: the budget is the reading of the
    // pool, and the device reading counts the page cache as used (a probe on a 128 GB device,
    // 2026-12-11: 30 GB allocated with the reading at 36,519,899,136 B, 53,846,773,760 B of cache
    // evicted).
    assert_eq!(
        one_pool_staging_bytes(
            geometry,
            slot,
            4,
            Some(41_587_045_777),
            36_519_899_136,
            copy
        )?,
        (one_device, one_host)
    );
    // The MTP attachment held once.
    let (device, host) = one_pool_staging_bytes(
        geometry,
        slot,
        4,
        Some(41_587_045_777 - 940_601_526),
        36_268_690_688 - 940_601_526,
        copy,
    )?;
    assert_eq!(device + host, 41_587_045_777 - 940_601_526);
    let (held, _) = staging_capacity_ring(geometry, layout.clone(), 4, device, host, 1, (8, ring))?;
    assert_eq!((held.slots_total(), payload(&held)), (1571, 40_627_642_368));
    // Every expert resident: the host tier keeps the copy stages alone.
    let every = 42 * 288 * slot + stages;
    assert_eq!(
        one_pool_staging_bytes(geometry, slot, 4, None, every, copy)?,
        (42 * 288 * slot, stages)
    );
    let (all, _) = staging_capacity_ring(
        geometry,
        layout.clone(),
        4,
        42 * 288 * slot,
        stages,
        1,
        (8, ring),
    )?;
    assert_eq!(
        (all.slots_per_layer, all.host_blocks, all.spare_blocks),
        (vec![288; 42], 0, 0)
    );
    // The floor: one wave, the copy stages, the swap blocks and one host block; below it errors.
    let floor = native_staging_floor(geometry, slot, 4, copy)?;
    assert_eq!(floor, (32 * slot, stages + 33 * slot));
    assert_eq!(native_staging_floor(geometry, slot, 8, copy)?.0, 64 * slot);
    assert_eq!(
        native_staging_floor(geometry, slot, 64, copy)?.0,
        288 * slot
    );
    assert!(
        one_pool_staging_bytes(
            geometry,
            slot,
            4,
            Some(32 * slot + stages + 33 * slot - 1),
            u64::MAX,
            copy
        )
        .is_err()
    );
    assert_eq!(
        one_pool_staging_bytes(
            geometry,
            slot,
            4,
            Some(32 * slot + stages + 33 * slot),
            u64::MAX,
            copy
        )?,
        (32 * slot, stages + 33 * slot)
    );
    FORCED_WAVES.set(Some(1));
    let (forced, _) = staging_capacity(geometry, layout, 1, 96 << 30, host, 2)?;
    FORCED_WAVES.set(None);
    assert_eq!(forced.prefill_staging_slots, 8);
    assert_eq!(forced.slots_total(), 0);
    Ok(())
}

#[test]
fn native_staging_floor_is_priced_before_the_workspace() -> Result<()> {
    use crate::generate::prefill::{WorkspaceBudget, WorkspaceRequest};
    let geometry = ExpertGeometry {
        first_layer: 3,
        layers: 42,
        experts: 288,
        hidden: 4096,
        intermediate: 2048,
        top_k: 8,
    };
    let slot = 25_171_968u64;
    let copy = (1, 8, 25_184_256u64);
    // The readings of a GLM-5.3-Flash load in a 100 GiB scope on a 128 GB unified device: the
    // pool sample after the weights and the workspace of a row (two rows 23,011,686,266 B, four
    // 46,023,372,532 B).
    let total = 129_452_814_336usize;
    let pool = 105_917_879_725usize;
    let row = 11_505_843_133usize;
    let workspace = |rows: usize| -> usize { row * rows };
    let solve = |free: usize, floor: &dyn Fn(usize) -> Result<usize>| -> Result<usize> {
        Ok(WorkspaceBudget::new(
            WorkspaceRequest {
                capacity: 8,
                requested: None,
                free_after_resident: free,
                total,
                alignment: 1,
                row_bytes: 1,
                fixed_transient_bytes: 0,
            },
            |rows| {
                workspace(rows)
                    .checked_add(floor(rows)?)
                    .context("priced workspace bytes overflow")
            },
            |rows| Ok(1usize << (usize::BITS - 1 - rows.leading_zeros())),
        )?
        .plan
        .chunk)
    };
    let none = |_: usize| Ok(0);
    let device_floor = |rows: usize| {
        usize::try_from(native_staging_floor(geometry, slot, rows as u32, copy)?.0)
            .context("expert floor exceeds the address space")
    };
    let whole_floor = |rows: usize| {
        let (floor_device, floor_host) = native_staging_floor(geometry, slot, rows as u32, copy)?;
        usize::try_from(
            floor_device
                .checked_add(floor_host)
                .context("expert floor overflow")?,
        )
        .context("expert floor exceeds the address space")
    };
    // Two pools price the workspace as today, beside the device floor.
    assert_eq!(solve(pool, &none)?, 8);
    assert_eq!(solve(pool, &device_floor)?, 8);
    // One pool prices it against the pool sample, beside the whole floor: eight rows, 64 live
    // slots, 65 host blocks and the copy stages.
    assert_eq!(solve(pool, &whole_floor)?, 8);
    assert_eq!(
        workspace(8) + whole_floor(8)?,
        92_046_745_064 + 129 * 25_171_968usize + 251_805_696
    );
    // Erratum of 2026-12-11: this test expected the lesser of the pool sample and the device
    // reading, pinned on a device reading lowered by the page cache. A probe on a 128 GB device
    // with one pool: with the device reading at 36,519,899,136 B beside 122,470,916 kB of host
    // memory available, an allocation of 30 GB succeeded and evicted 53,846,773,760 B of cache.
    // The pool sample prices the rows; the device reading is in the record alone. The request of
    // the eight rows is above the device reading and below the pool sample: eight rows are
    // planned, where the device reading alone would hold two.
    let probe_pool = 122_470_916 * 1024usize;
    let probe_device = 36_519_899_136usize;
    let request = workspace(8) + whole_floor(8)?;
    assert!(request > probe_device - total / 16);
    assert!(request <= probe_pool - total / 16);
    assert_eq!(solve(probe_pool, &whole_floor)?, 8);
    assert_eq!(solve(probe_device, &whole_floor)?, 2);
    // Boundary: workspace + one staging floor fits and stages; one byte less is refused at admission.
    let floor_1 = whole_floor(1)?;
    let exact_free = total / 16 + workspace(1) + floor_1 + 1;
    let admitted = WorkspaceBudget::new(
        WorkspaceRequest {
            capacity: 8,
            requested: None,
            free_after_resident: exact_free,
            total,
            alignment: 1,
            row_bytes: 1,
            fixed_transient_bytes: 0,
        },
        |rows| {
            workspace(rows)
                .checked_add(whole_floor(rows)?)
                .context("priced workspace bytes overflow")
        },
        |rows| Ok(1usize << (usize::BITS - 1 - rows.leading_zeros())),
    )?;
    assert_eq!(admitted.plan.chunk, 1);
    let workspace_only = admitted
        .planned_transient_bytes
        .checked_sub(floor_1)
        .context("workspace transient underflow")?;
    let pool_budget = u64::try_from(exact_free - total / 16 - workspace_only)?;
    let (staged_device, staged_host) =
        one_pool_staging_bytes(geometry, slot, 1, Some(pool_budget), 0, copy)?;
    assert!(staged_device + staged_host <= pool_budget);
    // Double-counting the floor (subtracting full planned_transient_bytes) would fail staging.
    let double_counted = u64::try_from(exact_free - total / 16 - admitted.planned_transient_bytes)?;
    assert!(one_pool_staging_bytes(geometry, slot, 1, Some(double_counted), 0, copy).is_err());
    assert!(solve(exact_free - 1, &whole_floor).is_err());
    Ok(())
}

#[test]
fn one_pool_budget_excludes_wave_slots_from_workspace_deduction() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 3,
        layers: 42,
        experts: 288,
        hidden: 4096,
        intermediate: 2048,
        top_k: 8,
    };
    let slot = 25_171_968u64;
    let copy = (1, 8, 25_184_256u64);
    let total = 129_452_814_336u64;
    let free = 90_179_574_210u64;
    let rows = 8u32;
    let live = (u64::from(rows) * u64::from(geometry.top_k)).min(u64::from(geometry.experts));
    let wave_slots = u64::from(geometry.layers) * live * slot;
    let non_slot_workspace = 736_515_721usize;
    let floor_bytes = usize::try_from(129 * slot + 251_805_696)?;
    let wave_slots_usize = usize::try_from(wave_slots)?;
    let planned_transient = non_slot_workspace + wave_slots_usize + floor_bytes;
    // Excluding floor + wave_slots via `one_pool_staging_budget` hands the full one-pool budget to staging.
    let pool_budget = super::staging::one_pool_staging_budget(
        usize::try_from(free)?,
        usize::try_from(total)?,
        planned_transient,
        floor_bytes + wave_slots_usize,
    )?;
    let (staged_device, staged_host) =
        one_pool_staging_bytes(geometry, slot, rows, Some(pool_budget), 0, copy)?;
    assert_eq!(pool_budget, 81_352_257_593);
    assert!(staged_device + staged_host <= pool_budget);
    // Excluding only floor_bytes (old code) double-counts wave_slots and shrinks staging by 67.66 GB.
    let double_counted = super::staging::one_pool_staging_budget(
        usize::try_from(free)?,
        usize::try_from(total)?,
        planned_transient,
        floor_bytes,
    )?;
    let (old_device, old_host) =
        one_pool_staging_bytes(geometry, slot, rows, Some(double_counted), 0, copy)?;
    assert_eq!(wave_slots, 67_662_249_984);
    assert_eq!(pool_budget - double_counted, wave_slots);
    assert!(staged_device > old_device + 60_000_000_000);
    assert!(old_device + old_host <= double_counted);
    Ok(())
}

#[test]
fn native_staging_capacity_bounds_real_expert_geometry() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 40,
        experts: 384,
        hidden: 5120,
        intermediate: 2304,
        top_k: 6,
    };
    let layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Fp4E2m1Block {
            block: [1, 32],
            scale_dtype: safetensors::Dtype::F8_E8M0,
        },
        &geometry,
    )?;
    let slot = layout.slot_bytes();
    let bytes = 32u64 << 30;
    let rows = staging_rows(geometry, 8, slot, bytes)?;
    assert_eq!(rows, 7);
    let (capacity, _) = staging_capacity(geometry, layout.clone(), rows, bytes, 24 << 30, 2)?;
    assert!(capacity.slots_per_layer.iter().all(|&n| n >= 6 * rows));
    let (short, _) = staging_capacity(geometry, layout.clone(), rows + 1, bytes, 24 << 30, 2)?;
    assert!(short.prefill_staging_slots > 0);
    assert!(short.slots_per_layer.contains(&0));
    assert_eq!(staging_rows(geometry, 8, slot, 40 * 6 * slot)?, 1);
    assert!(staging_rows(geometry, 8, slot, 40 * 6 * slot - 1).is_err());
    let mut zero_experts = geometry;
    zero_experts.experts = 0;
    assert!(staging_rows(zero_experts, 8, slot, 0).is_err());
    let (capacity, admission) =
        staging_capacity(geometry, layout.clone(), 16, 80 << 30, 24 << 30, 2)?;
    assert_eq!(capacity.spare_blocks, 96);
    assert_eq!(admission.hard_cap(slot)?, 96);
    assert!(capacity.slots_per_layer.iter().all(|&n| n >= 96));
    assert!(u64::from(capacity.slots_total()) * slot <= 80 << 30);
    assert!(u64::from(capacity.host_blocks + capacity.spare_blocks + 6) * slot <= 24 << 30);
    let ring = 18_825_216u64;
    let (deeper, _) = staging_capacity_ring(
        geometry,
        layout.clone(),
        16,
        80 << 30,
        24 << 30,
        2,
        (6, ring),
    )?;
    assert_eq!(
        capacity.host_expert_bytes - deeper.host_expert_bytes,
        4 * ring
    );
    assert_eq!(capacity.host_blocks - deeper.host_blocks, 4);
    let suffix = ExpertGeometry {
        layers: 3,
        experts: 128,
        top_k: 3,
        ..geometry
    };
    for rings in [[(2, 0); 2], [(6, ring), (3, ring)]] {
        let added_ring_bytes: u64 = rings
            .iter()
            .map(|&(depth, bytes)| u64::from(depth - 2) * bytes)
            .sum();
        for bytes in [48 * slot, 80 << 30] {
            let [(target, _), (draft, _)] = joint_staging_capacity(
                [geometry, suffix],
                layout.clone(),
                [8, 5],
                bytes,
                24 << 30,
                2,
                rings,
            )?;
            assert!(target.prefill_staging_slots >= 15);
            assert_eq!(draft.slots_total(), 0);
            assert_eq!(draft.prefill_staging_slots, 0);
            assert_eq!(draft.device_expert_bytes, 0);
            let draft_layout = SlotLayout::new(suffix, &draft)?;
            assert_eq!(draft_layout.allocation_bytes()?, 0);
            assert!(draft_layout.resident_slot(0, 0).is_err());
            assert!(draft_layout.staging_slot(0).is_err());
            let initial = vec![Vec::new(); suffix.layers as usize];
            TierLedger::new(draft_layout, draft.host_blocks, &initial)?.check()?;
            assert!(u64::from(target.slots_total() + target.prefill_staging_slots) * slot <= bytes);
            assert!(
                u64::from(
                    target.host_blocks
                        + target.spare_blocks
                        + draft.host_blocks
                        + draft.spare_blocks
                        + 12
                ) * slot
                    + added_ring_bytes
                    <= 24 << 30
            );
            assert_eq!(
                draft.disk_bytes,
                (384 - u64::from(draft.host_blocks)) * slot
            );
        }
        let required = 77 * slot + added_ring_bytes;
        for (host, fits) in [(required, true), (required - 1, false)] {
            assert_eq!(
                joint_staging_capacity(
                    [geometry, suffix],
                    layout.clone(),
                    [8, 5],
                    48 * slot,
                    host,
                    2,
                    rings,
                )
                .is_ok(),
                fits
            );
        }
    }
    assert!(
        joint_staging_capacity(
            [geometry, suffix],
            layout.clone(),
            [8, 5],
            48 * slot - 1,
            24 << 30,
            2,
            [(2, 0); 2],
        )
        .is_err()
    );
    let mut zero_k_target = geometry;
    zero_k_target.top_k = 0;
    let mut zero_k_draft = suffix;
    zero_k_draft.top_k = 0;
    assert!(
        joint_staging_capacity(
            [zero_k_target, zero_k_draft],
            layout,
            [8, 5],
            slot,
            24 << 30,
            2,
            [(2, 0); 2],
        )
        .is_err()
    );
    Ok(())
}

use super::*;

use crate::test_support::expert_geometry_8 as geometry;

fn service() -> ServiceTable {
    let mut cells = Vec::new();
    for workers in [1u32, 2] {
        for experts in 1..=2u32 {
            cells.push(ServiceCell {
                workers,
                rows: 1,
                experts,
                seconds: f64::from(experts) * (0.2 / f64::from(workers)),
            });
        }
    }
    ServiceTable::new("test", cells).unwrap()
}

fn frequency() -> Vec<Vec<f64>> {
    (0..2)
        .map(|layer| {
            (0..8)
                .map(|expert| 1.0 + f64::from(layer) + f64::from(7 - expert) * 0.5)
                .collect()
        })
        .collect()
}

fn reserves() -> Reserves {
    Reserves {
        device_fixed_bytes: 1_000,
        host_fixed_bytes: 100,
        residual_row_bytes: 16,
        normalized_row_bytes: 16,
        contribution_row_bytes: 32,
        done_row_bytes: 8,
        route_row_bytes: 40,
        prefill_staging_slots: 1,
        disk_ring_slots: 1,
    }
}

fn slot() -> u64 {
    crate::experts::catalogue::ExpertLayout::new(crate::model_spec::ExpertFormat::Bf16, &geometry())
        .unwrap()
        .slot_bytes()
}

fn inputs<'a>(service: &'a ServiceTable, reserves: &'a Reserves) -> PlanInputs<'a> {
    let geometry = geometry();
    let layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &geometry,
    )
    .unwrap();
    let slot = layout.slot_bytes();
    PlanInputs {
        geometry,
        layout,
        device_free_bytes: reserves.persistent_bytes(slot).unwrap() + 4 * slot,
        host_available_bytes: reserves.host_bytes(slot).unwrap() + 26 * slot,
        h2d_bytes_per_second: 1e9,
        d2h_bytes_per_second: 5e8,
        copy_engines: 2,
        disk_readers: 2,
        host_registration_bytes: u64::MAX,
        service,
        reserves,
        span_rows: 4,
        wave_rows: 2,
    }
}

#[test]
fn reserves_reduce_slots_and_over_reserve_names_the_quantity() {
    let service = service();
    let reserves = reserves();
    let inputs = inputs(&service, &reserves);
    let derived = capacity(&inputs, 0).unwrap();
    assert_eq!(derived.slots_per_layer, vec![2, 2]);
    assert_eq!(derived.host_blocks, 16);
    assert_eq!(derived.disk_bytes, 0);
    let tight = PlanInputs {
        device_free_bytes: reserves.persistent_bytes(slot()).unwrap() + 2 * slot() - 1,
        ..inputs.clone()
    };
    assert!(capacity(&tight, 0).is_err());
    let over = PlanInputs {
        device_free_bytes: reserves.persistent_bytes(slot()).unwrap() - 1,
        ..tight
    };
    assert!(capacity(&over, 0).is_err());
    assert!(capacity(&inputs, 28).is_err());

    // FP8 slot sizing and equal_slots u32 remainder overflow guard.
    let fp8_layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Fp8W8a16,
        &inputs.geometry,
    )
    .unwrap();
    let fp8_slot = fp8_layout.slot_bytes();
    assert_eq!(fp8_slot, 128);
    let fp8_inputs = PlanInputs {
        layout: fp8_layout,
        device_free_bytes: reserves.persistent_bytes(fp8_slot).unwrap() + 4 * fp8_slot,
        host_available_bytes: reserves.host_bytes(fp8_slot).unwrap() + 10 * fp8_slot,
        ..inputs
    };
    let fp8 = capacity(&fp8_inputs, 0).unwrap();
    assert_eq!(fp8.slot_bytes(), 128);
    assert_eq!(fp8.slots_per_layer, vec![2, 2]);
    assert_eq!(fp8.host_blocks, 9);
    assert_eq!(fp8.disk_bytes, 3 * 128);
    assert!(equal_slots(u64::from(u32::MAX) * 2 + 1, 2).is_err());
    assert_eq!(
        equal_slots(u64::from(u32::MAX) * 2, 2).unwrap(),
        vec![u32::MAX, u32::MAX]
    );
}

#[test]
fn pinned_is_decided_from_the_measured_registration() {
    let service = service();
    let reserves = reserves();
    let inputs = inputs(&service, &reserves);
    let arena_bytes = 16 * slot();
    let eligible = PlanInputs {
        host_registration_bytes: arena_bytes,
        ..inputs.clone()
    };
    assert!(capacity(&eligible, 0).unwrap().pinned);
    let short = PlanInputs {
        host_registration_bytes: arena_bytes - 1,
        ..inputs.clone()
    };
    assert!(!capacity(&short, 0).unwrap().pinned);
    let complete = PlanInputs {
        device_free_bytes: reserves.persistent_bytes(slot()).unwrap() + 8 * slot(),
        host_available_bytes: reserves.host_bytes(slot()).unwrap() + 16 * slot(),
        host_registration_bytes: 16 * slot(),
        ..inputs
    };
    let full = capacity(&complete, 0).unwrap();
    assert_eq!(full.host_blocks, 16);
    assert_eq!(full.spare_blocks, 0);
    assert!(full.pinned);
    for (host_available_bytes, host_registration_bytes) in [
        (
            complete.host_available_bytes - 1,
            complete.host_registration_bytes,
        ),
        (
            complete.host_available_bytes,
            complete.host_registration_bytes - 1,
        ),
    ] {
        let bounded = capacity(
            &PlanInputs {
                host_available_bytes,
                host_registration_bytes,
                ..complete.clone()
            },
            0,
        )
        .unwrap();
        assert_eq!(bounded.host_blocks, 11);
        assert_eq!(bounded.spare_blocks, 1);
        assert!(bounded.pinned);
    }
}

#[test]
fn host_blocks_cover_the_worst_case_span_borrow() {
    let service = service();
    let reserves = reserves();
    let inputs = inputs(&service, &reserves);
    let slot = slot();
    assert_eq!(span_borrow_slots(&reserves, slot, 4, 4).unwrap(), 3);
    assert_eq!(span_borrow_slots(&reserves, slot, 2, 4).unwrap(), 2);
    assert_eq!(span_borrow_slots(&reserves, slot, 8, 4).unwrap(), 3);
    assert!(span_borrow_slots(&reserves, slot, 0, 4).is_err());
    assert!(span_borrow_slots(&reserves, slot, 4, 0).is_err());
    let derived = capacity(&inputs, 0).unwrap();
    assert_eq!(derived.host_blocks, 16, "complete immutable host backing");
    assert_eq!(derived.spare_blocks, 0);
    assert_eq!(derived.disk_bytes, 0);
    assert_eq!(derived.disk_workers, 0);
    let partial = PlanInputs {
        host_available_bytes: reserves.host_bytes(slot).unwrap() + 14 * slot,
        ..inputs.clone()
    };
    let borrowed_disk = capacity(&partial, 0).unwrap();
    assert_eq!(borrowed_disk.host_blocks, 13);
    assert_eq!(borrowed_disk.disk_bytes, 0);
    assert_eq!(borrowed_disk.disk_workers, inputs.disk_readers);
    let no_readers = PlanInputs {
        disk_readers: 0,
        ..partial
    };
    assert!(capacity(&no_readers, 0).is_err());
    let small_host = PlanInputs {
        host_available_bytes: reserves.host_bytes(slot).unwrap() + 8 * slot,
        ..inputs.clone()
    };
    let small = capacity(&small_host, 0).unwrap();
    assert_eq!(small.host_blocks, 7, "host bytes below the headroom target");
    assert_eq!(small.disk_bytes, 5 * slot);

    // Fully resident capacity clamps to routed count under low and ample host headroom.
    let mut resident = PlanInputs {
        device_free_bytes: reserves.persistent_bytes(slot).unwrap() + 16 * slot + 4_096,
        host_available_bytes: reserves.host_bytes(slot).unwrap() + 2 * slot,
        ..inputs
    };
    let clamped = capacity(&resident, 0).unwrap();
    assert_eq!(clamped.slots_per_layer, vec![8, 8]);
    assert_eq!(clamped.host_blocks, 2);
    assert_eq!(clamped.disk_workers, resident.disk_readers);
    resident.host_available_bytes = reserves.host_bytes(slot).unwrap() + 16 * slot;
    resident.host_registration_bytes = 16 * slot;
    let ample = capacity(&resident, 0).unwrap();
    assert_eq!(ample.slots_per_layer, vec![8, 8]);
    assert_eq!(ample.host_blocks, 3);
    assert_eq!(ample.disk_workers, 0);
    assert!(ample.pinned);
}

#[test]
fn initial_residency_ranks_by_frequency_and_ties_by_id() {
    let frequency = vec![vec![0.0; 8], vec![1.0; 8]];
    let initial = initial_residency(&frequency, &[2, 3], &geometry()).unwrap();
    assert_eq!(initial[0], vec![0, 1]);
    assert_eq!(initial[1], vec![0, 1, 2]);
    let mut bad = frequency.clone();
    bad[1][2] = f64::NAN;
    assert!(initial_residency(&bad, &[2, 3], &geometry()).is_err());
    assert!(initial_residency(&frequency, &[2], &geometry()).is_err());
}

#[test]
fn service_table_interpolates_and_selects_workers() {
    let table = service();
    assert_eq!(table.seconds(1, 1, 1).unwrap(), 0.2);
    assert_eq!(table.seconds(1, 2, 1).unwrap(), 0.4);
    assert!(table.seconds(1, 3, 1).is_err());
    assert_eq!(table.worker_count().unwrap(), 2);
    let mut mixed = Vec::new();
    for (workers, experts, seconds) in [
        (1u32, 1u32, 0.10),
        (1, 2, 0.16),
        (1, 3, 0.24),
        (1, 4, 0.32),
        (2, 1, 0.08),
        (2, 2, 0.14),
        (2, 3, 0.15),
        (2, 4, 0.24),
        (4, 1, 0.14),
        (4, 2, 0.12),
        (4, 3, 0.16),
        (4, 4, 0.20),
    ] {
        mixed.push(ServiceCell {
            workers,
            rows: 1,
            experts,
            seconds,
        });
    }
    let mixed = ServiceTable::new("mixed", mixed).unwrap();
    assert_eq!(mixed.worker_count().unwrap(), 2);
    assert_eq!(mixed.pool_worker_count().unwrap(), 4);
    let participants = mixed.participant_table(1, 4).unwrap();
    assert_eq!(participants.worker_count(), 4);
    assert_eq!(participants.participant(1, 1).unwrap(), 2);
    assert_eq!(participants.participant(1, 2).unwrap(), 4);
    assert_eq!(participants.participant(1, 3).unwrap(), 2);
    assert_eq!(participants.participant(1, 4).unwrap(), 4);
    let extended = mixed.participant_table(4, 4).unwrap();
    assert_eq!(extended.participant(4, 1).unwrap(), 2);
    assert!(extended.participant(5, 1).is_err());
    assert!(
        ParticipantTable::uniform(2, 4, 2)
            .unwrap()
            .participant(3, 1)
            .is_err()
    );
    let nan = ServiceCell {
        workers: 1,
        rows: 1,
        experts: 1,
        seconds: f64::NAN,
    };
    assert!(ServiceTable::new("x", vec![nan]).is_err());
}

#[test]
fn f_seed_is_twelve_normalized_prefill_copies() {
    let geom = geometry();
    let scores = seed_scores(&frequency(), &geom).unwrap();
    for layer in &scores {
        let sum: f64 = layer.iter().sum();
        assert!((sum - F_SEED_SCALE * f64::from(geom.top_k)).abs() < 1e-9);
    }
    assert!(seed_scores(&[vec![0.0; 8], vec![0.0; 8]], &geom).is_err());
    let large = [vec![1e307; 8], vec![1e307; 8]];
    for layer in &seed_scores(&large, &geom).unwrap() {
        for &v in layer {
            assert!(v.is_finite() && (v - 3.0).abs() < 1e-12);
        }
    }
    assert!(seed_scores(&[vec![1e308; 8], vec![1.0; 8]], &geom).is_err());
}

#[test]
fn admission_budget_is_one_miss_per_layer_priced_by_the_copy_rates() {
    let geometry = geometry();
    let table = ServiceTable::new(
        "test",
        vec![
            ServiceCell {
                workers: 1,
                rows: 1,
                experts: 1,
                seconds: 0.0002,
            },
            ServiceCell {
                workers: 1,
                rows: 1,
                experts: 2,
                seconds: 0.0004,
            },
        ],
    )
    .unwrap();
    let budget = admission_budget(&geometry, &table, 1e9, 1e9, 2).unwrap();
    assert_eq!(budget, 400_000);
    assert_eq!(
        Admission {
            budget_bytes_per_token: budget
        }
        .hard_cap(slot())
        .unwrap(),
        400_000 / slot() as u32
    );
    let serial = admission_budget(&geometry, &table, 1e9, 1e9, 1).unwrap();
    assert_eq!(serial, 200_000);
    assert!(admission_budget(&geometry, &table, 0.0, 1e9, 2).is_err());
    assert!(admission_budget(&geometry, &table, 1e9, 1e9, 0).is_err());
    assert!(admission_budget(&geometry, &table, 1e24, 1e24, 2).is_err());
}

#[test]
fn select_span_picks_the_largest_feasible_and_breaks_ties_by_borrow() {
    let service = service();
    let reserves = reserves();
    let mut inputs = inputs(&service, &reserves);
    inputs.device_free_bytes = reserves.persistent_bytes(slot()).unwrap() + 4 * slot();
    let mut tight = reserves;
    tight.residual_row_bytes = 128;
    let candidates = vec![
        SpanCandidate {
            span_rows: 4,
            wave_rows: 2,
            reserves,
        },
        SpanCandidate {
            span_rows: 2,
            wave_rows: 2,
            reserves: tight,
        },
        SpanCandidate {
            span_rows: 2,
            wave_rows: 2,
            reserves,
        },
    ];
    let (index, capacity) = select_span(&inputs, 0, 4, &candidates).unwrap();
    assert_eq!(index, 2);
    assert_eq!(capacity.slots_total(), 4);
    assert!(select_span(&inputs, 0, 4, &candidates[..1]).is_err());
}

fn slot_layout(
    geometry: ExpertGeometry,
    slots_per_layer: Vec<u32>,
    host_blocks: u32,
) -> SlotLayout {
    let slot = slot();
    let capacity = Capacity {
        layout: crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Bf16,
            &geometry,
        )
        .unwrap(),
        span_rows: 4,
        wave_rows: 2,
        device_expert_bytes: slots_per_layer.iter().map(|&n| u64::from(n)).sum::<u64>() * slot,
        peer_expert_bytes: 0,
        host_expert_bytes: u64::from(host_blocks) * slot,
        gpu0_layers: geometry.layers,
        slots_per_layer,
        host_blocks,
        spare_blocks: 0,
        disk_bytes: 0,
        worker_count: 1,
        disk_workers: 0,
        prefill_staging_slots: 0,
        pinned: false,
    };
    SlotLayout::new(geometry, &capacity).unwrap()
}

#[test]
fn peer_capacity_splits_layers_and_prices_measured_hops() {
    let service = service();
    let reserves = reserves();
    let slot = slot();
    let mut inputs = inputs(&service, &reserves);
    inputs.device_free_bytes = reserves.persistent_bytes(slot).unwrap() + 11 * slot;
    let fast_prefill = [
        (8 * 1024 * 1024, 23e9, 23e9),
        (68 * 1024 * 1024, 23e9, 23e9),
    ];
    let peer = PeerInputs {
        device_free_bytes: 10 * slot,
        device_reserved_bytes: 2 * slot,
        decode_transfer: (4_096, 200e6, 200e6),
        prefill_transfers: &fast_prefill,
    };
    let derived = capacity_with_peer(&inputs, 0, Some(peer)).unwrap();
    assert_eq!(derived.gpu0_layers, 1);
    assert_eq!(derived.slots_per_layer, vec![8, 8]);
    assert_eq!(derived.gpu0_slots(), 8);
    assert_eq!(derived.peer_slots(), 8);
    assert_eq!(derived.disk_bytes, 0);
    let slow_decode = capacity_with_peer(
        &inputs,
        0,
        Some(PeerInputs {
            decode_transfer: (4_096, 100.0, 100.0),
            ..peer
        }),
    )
    .unwrap();
    assert_eq!(slow_decode.gpu0_layers, 2);
    assert_eq!(slow_decode.slots_per_layer, vec![6, 5]);
    assert_eq!(slow_decode.peer_slots(), 0);
    let slow_prefill = [
        (8 * 1024 * 1024, 100.0, 100.0),
        (68 * 1024 * 1024, 100.0, 100.0),
    ];
    let rejected = capacity_with_peer(
        &inputs,
        0,
        Some(PeerInputs {
            prefill_transfers: &slow_prefill,
            ..peer
        }),
    )
    .unwrap();
    assert_eq!(rejected.gpu0_layers, 2);
    assert_eq!(rejected.slots_per_layer, vec![6, 5]);
    assert_eq!(rejected.peer_slots(), 0);

    let a4000_geom = ExpertGeometry {
        first_layer: 0,
        layers: 40,
        experts: 256,
        top_k: 8,
        hidden: 2048,
        intermediate: 512,
    };
    let a4000_layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Fp8W8a16,
        &a4000_geom,
    )
    .unwrap();
    let fp8_slot = a4000_layout.slot_bytes();
    assert_eq!(fp8_slot, 3_151_872);
    let a4000_service = ServiceTable::new(
        "a4000-7950x",
        vec![
            ServiceCell {
                workers: 8,
                rows: 1,
                experts: 1,
                seconds: 0.00025,
            },
            ServiceCell {
                workers: 8,
                rows: 1,
                experts: 8,
                seconds: 0.002,
            },
        ],
    )
    .unwrap();
    let a4000_inputs = PlanInputs {
        geometry: a4000_geom,
        layout: a4000_layout,
        device_free_bytes: reserves.persistent_bytes(fp8_slot).unwrap() + 3_500 * fp8_slot,
        host_available_bytes: reserves.host_bytes(fp8_slot).unwrap() + 4_096 * fp8_slot,
        h2d_bytes_per_second: 26.82e9,
        d2h_bytes_per_second: 24.0e9,
        copy_engines: 2,
        disk_readers: 2,
        host_registration_bytes: 4_096 * fp8_slot,
        service: &a4000_service,
        reserves: &reserves,
        span_rows: 4096,
        wave_rows: 256,
    };
    let a4000_prefill = [
        (8 * 1024 * 1024, 5.1e9, 5.1e9),
        (68 * 1024 * 1024, 5.1e9, 5.1e9),
    ];
    let a4000_peer = PeerInputs {
        device_free_bytes: 19 * 256 * fp8_slot + 1_300_000_000,
        device_reserved_bytes: 1_300_000_000 + 128 * fp8_slot,
        decode_transfer: (4_096, 330e6, 330e6),
        prefill_transfers: &a4000_prefill,
    };
    let a4000 = capacity_with_peer(&a4000_inputs, 0, Some(a4000_peer)).unwrap();
    assert_eq!(a4000.gpu0_layers, 22);
    assert_eq!(a4000.gpu0_slots(), 3_500);
    assert_eq!(a4000.peer_slots(), 18 * 256);
    assert_eq!(a4000.slots_total(), 3_500 + 18 * 256);
    assert_eq!(a4000.disk_bytes, 0);
    assert!(a4000.slots_per_layer[..22].iter().all(|&s| s < 256));
    assert!(a4000.slots_per_layer[22..].iter().all(|&s| s == 256));

    let a4000_30g_inputs = PlanInputs {
        host_available_bytes: reserves.host_bytes(fp8_slot).unwrap() + 8_000 * fp8_slot,
        host_registration_bytes: 8_000 * fp8_slot,
        ..a4000_inputs.clone()
    };
    let a4000_30g = capacity_with_peer(&a4000_30g_inputs, 13, Some(a4000_peer)).unwrap();
    assert_eq!(a4000_30g.gpu0_layers, 22);
    assert_eq!(a4000_30g.host_blocks, 22 * 256);
    assert_eq!(a4000_30g.spare_blocks, 0);
    assert!(a4000_30g.pinned);
    let a4000_30g_ledger = TierLedger::empty(
        SlotLayout::new(a4000_geom, &a4000_30g).unwrap(),
        a4000_30g.host_blocks,
    )
    .unwrap();
    assert!(a4000_30g_ledger.has_full_host_backing());

    // 18 removed misses * 0.25 ms = 4.5 ms/tok; old single_gpu_misses (6740/256 * 0.25 ms) = 6.58 ms/tok.
    // At 28 MB/s bounce (18 * 8240 / 28e6 = 5.30 ms/tok), exact removed_misses rejects peer while old overcount would accept.
    let overpriced_partial = capacity_with_peer(
        &a4000_inputs,
        0,
        Some(PeerInputs {
            decode_transfer: (4_096, 28e6, 28e6),
            ..a4000_peer
        }),
    )
    .unwrap();
    assert_eq!(overpriced_partial.gpu0_layers, 40);
    assert_eq!(overpriced_partial.peer_slots(), 0);

    // Peer free memory below reserve or below one full peer layer selects the single-GPU plan.
    let peer_reserved = a4000_peer.device_reserved_bytes;
    let candidate = SpanCandidate {
        span_rows: a4000_inputs.span_rows,
        wave_rows: a4000_inputs.wave_rows,
        reserves,
    };
    let (_, single_gpu) =
        select_span(&a4000_inputs, 13, 4096, std::slice::from_ref(&candidate)).unwrap();
    assert_eq!((single_gpu.gpu0_layers, single_gpu.peer_slots()), (40, 0));
    for free_bytes in [peer_reserved - 1, peer_reserved + 255 * fp8_slot] {
        let (index, selected) = select_span_with_peer(
            &a4000_inputs,
            13,
            4096,
            std::slice::from_ref(&candidate),
            Some(PeerInputs {
                device_free_bytes: free_bytes,
                ..a4000_peer
            }),
        )
        .unwrap();
        assert_eq!(index, 0);
        assert_eq!(selected.gpu0_layers, single_gpu.gpu0_layers);
        assert_eq!(selected.peer_expert_bytes, 0);
        assert_eq!(selected.peer_slots(), 0);
        assert_eq!(selected.slots_per_layer, single_gpu.slots_per_layer);
        assert_eq!(selected.host_blocks, single_gpu.host_blocks);
        assert_eq!(selected.spare_blocks, single_gpu.spare_blocks);
        assert_eq!(selected.disk_bytes, single_gpu.disk_bytes);
        assert_eq!(selected.pinned, single_gpu.pinned);
        assert_eq!(
            SlotLayout::new(a4000_geom, &selected)
                .unwrap()
                .peer_resident_bytes(),
            0
        );
    }
    let (_, one_peer_layer) = select_span_with_peer(
        &a4000_inputs,
        13,
        4096,
        std::slice::from_ref(&candidate),
        Some(PeerInputs {
            device_free_bytes: peer_reserved + 256 * fp8_slot,
            ..a4000_peer
        }),
    )
    .unwrap();
    assert_eq!(
        (one_peer_layer.gpu0_layers, one_peer_layer.peer_slots()),
        (39, 256)
    );
}

fn ledger_for(
    geometry: ExpertGeometry,
    slots: Vec<u32>,
    host_blocks: u32,
    initial: &[Vec<u32>],
) -> TierLedger {
    TierLedger::new(
        slot_layout(geometry, slots, host_blocks),
        host_blocks,
        initial,
    )
    .unwrap()
}

#[test]
fn ledger_install_fills_empty_positions_in_layout_order() {
    let geometry = geometry();
    let layout = slot_layout(geometry, vec![2, 2], 5);
    let mut ledger = TierLedger::empty(layout, 5).unwrap();
    assert_eq!(ledger.empty_slot(0).unwrap(), Some(0));
    assert_eq!(ledger.install(0, 3).unwrap(), 0);
    assert_eq!(ledger.install(1, 3).unwrap(), 1);
    assert_eq!(ledger.install(0, 4).unwrap(), 2);
    assert_eq!(ledger.install(1, 4).unwrap(), 3);
    assert_eq!(ledger.empty_slot(0).unwrap(), None);
    assert!(ledger.install(0, 5).is_err());
    assert!(ledger.check().is_ok());
}

#[test]
fn ledger_borrow_takes_the_layout_physical_tail() {
    let geometry = geometry();
    let slot = slot();
    let initial = initial_residency(&frequency(), &[2, 2], &geometry).unwrap();
    let mut ledger = ledger_for(geometry, vec![2, 2], 2, &initial);
    // Rank-major layout assigns physical slots 0..3 across layers before borrowing.
    assert_eq!(ledger.slot(0, initial[0][0]).unwrap(), 0);
    assert_eq!(ledger.slot(1, initial[1][0]).unwrap(), 1);
    assert_eq!(ledger.slot(0, initial[0][1]).unwrap(), 2);
    assert_eq!(ledger.slot(1, initial[1][1]).unwrap(), 3);
    assert!(ledger.check().is_ok());
    let borrow = ledger.borrow_tail(2, 2).unwrap();
    let mut evicted = borrow.experts.clone();
    evicted.sort_unstable();
    assert_eq!(evicted, vec![(0, initial[0][1]), (1, initial[1][1])]);
    assert_eq!((borrow.to_host, borrow.to_disk), (2, 0));
    assert_eq!(borrow.d2h_bytes, 2 * slot);
    let before = ledger.unique_bytes().unwrap();
    assert!(ledger.borrow_tail(1, 2).is_err());
    assert_eq!(ledger.unique_bytes().unwrap(), before);
    assert_eq!(ledger.refill_tail().unwrap().len(), 2);
    assert!(ledger.check().is_ok());
    let again = ledger.borrow_tail(2, 2).unwrap();
    assert!(again.experts.is_empty());
    assert_eq!(ledger.refill_tail().unwrap().len(), 2);

    let mut starved = ledger_for(geometry, vec![2, 2], 0, &initial);
    let borrow = starved.borrow_tail(2, 0).unwrap();
    assert_eq!((borrow.to_host, borrow.to_disk), (0, 2));
    assert_eq!(borrow.disk_bytes, 2 * slot);
    assert!(starved.check().is_ok());

    // Borrowing an already-evicted tail slot leaves occupied positions untouched.
    let mut empty_tail = ledger_for(geometry, vec![2, 2], 5, &initial);
    empty_tail.evict_gpu(1, initial[1][1]).unwrap();
    let borrow = empty_tail.borrow_tail(1, 5).unwrap();
    assert!(borrow.experts.is_empty());
    assert_eq!((borrow.to_host, borrow.to_disk), (0, 0));
    assert_eq!(empty_tail.tier(0, initial[0][0]).unwrap(), Tier::Gpu);
    assert_eq!(empty_tail.tier(0, initial[0][1]).unwrap(), Tier::Gpu);
    assert_eq!(empty_tail.tier(1, initial[1][0]).unwrap(), Tier::Gpu);
    assert_eq!(empty_tail.refill_tail().unwrap().len(), 1);
    assert!(empty_tail.check().is_ok());

    // Borrowing retains every layer's first slot and rejects excess borrow atomically.
    let asym_initial = initial_residency(&frequency(), &[2, 1], &geometry).unwrap();
    let mut asym = ledger_for(geometry, vec![2, 1], 5, &asym_initial);
    let borrow = asym.borrow_tail(1, 5).unwrap();
    assert_eq!(borrow.experts, vec![(0, asym_initial[0][1])]);
    assert_eq!(asym.tier(0, asym_initial[0][0]).unwrap(), Tier::Gpu);
    assert_eq!(asym.tier(1, asym_initial[1][0]).unwrap(), Tier::Gpu);
    let before = asym.unique_bytes().unwrap();
    assert!(asym.borrow_tail(2, 5).is_err());
    assert_eq!(asym.unique_bytes().unwrap(), before);
    assert!(asym.check().is_ok());
}

#[test]
fn ledger_keeps_tiers_disjoint_and_bytes_exact() {
    let geometry = geometry();
    let slot = slot();
    let initial = initial_residency(&frequency(), &[2, 2], &geometry).unwrap();
    let mut ledger = ledger_for(geometry, vec![2, 2], 5, &initial);
    let routed = 16 * slot;
    assert_eq!(
        ledger.unique_bytes().unwrap() + ledger.disk_bytes().unwrap(),
        routed
    );
    assert_eq!(ledger.tier(0, initial[0][0]).unwrap(), Tier::Gpu);
    assert_eq!(ledger.tier(0, 7).unwrap(), Tier::Disk);
    ledger.admit_disk(0, 7, initial[0][0], true).unwrap();
    assert_eq!(ledger.tier(0, 7).unwrap(), Tier::Gpu);
    assert_eq!(ledger.tier(0, initial[0][0]).unwrap(), Tier::Host);
    ledger.admit_host(0, initial[0][0], initial[0][1]).unwrap();
    assert_eq!(ledger.tier(0, initial[0][0]).unwrap(), Tier::Gpu);
    assert_eq!(ledger.tier(0, initial[0][1]).unwrap(), Tier::Host);
    ledger.admit_disk(1, 7, initial[1][0], true).unwrap();
    assert_eq!(ledger.tier(1, 7).unwrap(), Tier::Gpu);
    assert_eq!(ledger.tier(1, initial[1][0]).unwrap(), Tier::Host);
    ledger.evict_gpu(0, 7).unwrap();
    assert_eq!(ledger.tier(0, 7).unwrap(), Tier::Disk);
    assert_eq!(
        ledger.unique_bytes().unwrap() + ledger.disk_bytes().unwrap(),
        routed
    );
    assert!(ledger.check().is_ok());
    assert!(ledger.admit_host(1, initial[1][1], initial[1][1]).is_err());
}

#[test]
fn joint_staging_supports_single_layer_draft_and_redistributes_surplus() -> Result<()> {
    let target = ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 16,
        hidden: 32,
        intermediate: 16,
        top_k: 4,
    };
    let draft = ExpertGeometry {
        layers: 1,
        experts: 16,
        top_k: 4,
        ..target
    };
    let layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &target,
    )?;
    let slot = layout.slot_bytes();
    assert_eq!(staging_rows(target, 5, slot, 2 * 16 * slot)?, 5);
    assert_eq!(staging_rows(target, 5, slot, 2 * 15 * slot)?, 3);
    let [(target_plan, _), (draft_plan, _)] = joint_staging_capacity(
        [target, draft],
        layout,
        [2, 1],
        (32 + 4) * slot,
        40 * slot,
        2,
        [(2, 0), (2, 0)],
    )?;
    assert_eq!(target_plan.slots_total(), 32);
    assert_eq!(target_plan.disk_bytes, 0);
    assert_eq!(draft_plan.slots_total(), 0);
    assert_eq!(draft_plan.prefill_staging_slots, 0);
    assert_eq!(draft_plan.host_blocks, 16);
    assert_eq!(draft_plan.disk_bytes, 0);
    Ok(())
}

#[test]
fn peer_capacity_clamps_peer_layers_to_headroom_and_caps_host_target() -> Result<()> {
    let service = service();
    let geom = ExpertGeometry {
        first_layer: 0,
        layers: 4,
        experts: 8,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    };
    let layout =
        crate::experts::catalogue::ExpertLayout::new(crate::model_spec::ExpertFormat::Bf16, &geom)?;
    let slot = layout.slot_bytes();
    let res = Reserves {
        device_fixed_bytes: 0,
        host_fixed_bytes: 0,
        residual_row_bytes: 15 * slot / 4,
        normalized_row_bytes: 0,
        contribution_row_bytes: 0,
        done_row_bytes: 0,
        route_row_bytes: 0,
        prefill_staging_slots: 0,
        disk_ring_slots: 0,
    };
    assert_eq!(span_borrow_slots(&res, slot, 4, 4)?, 15);
    let plan_inputs = PlanInputs {
        geometry: geom,
        layout,
        device_free_bytes: 19 * slot,
        host_available_bytes: 32 * slot,
        h2d_bytes_per_second: 1e9,
        d2h_bytes_per_second: 1e9,
        copy_engines: 2,
        disk_readers: 0,
        host_registration_bytes: u64::MAX,
        service: &service,
        reserves: &res,
        span_rows: 4,
        wave_rows: 2,
    };
    let prefill = [(1024, 1e12, 1e12)];
    let peer = PeerInputs {
        device_free_bytes: 24 * slot,
        device_reserved_bytes: 0,
        decode_transfer: (4096, 1e9, 1e9),
        prefill_transfers: &prefill,
    };
    let derived = capacity_with_peer(&plan_inputs, 0, Some(peer))?;
    assert_eq!(derived.gpu0_layers, 3);
    assert_eq!(derived.gpu0_slots(), 19);
    assert_eq!(derived.peer_slots(), 8);

    let small_res = Reserves {
        residual_row_bytes: 10 * slot / 4,
        ..res
    };
    assert_eq!(span_borrow_slots(&small_res, slot, 4, 4)?, 10);
    let full_host_inputs = PlanInputs {
        device_free_bytes: 4 * slot,
        host_available_bytes: 16 * slot,
        disk_readers: 0,
        ..inputs(&service, &small_res)
    };
    let cap = capacity(&full_host_inputs, 0)?;
    assert_eq!(cap.host_blocks, 16);
    assert_eq!(cap.disk_workers, 0);
    assert!(span_borrow_slots(&small_res, 0, 4, 4).is_err());
    Ok(())
}

#[test]
fn ledger_admit_host_and_borrow_tail_are_atomic_and_respect_new_copy_limit() -> Result<()> {
    let geom = geometry();
    let slot = slot();
    let initial = vec![vec![0, 1], vec![0, 1]];

    let mut backed = ledger_for(geom, vec![2, 2], 16, &initial);
    backed.place_host(0, 0)?;
    backed.place_host(0, 1)?;
    assert!(backed.admit_host(0, 0, 1).is_err());
    backed.check()?;

    let mut atomic = ledger_for(geom, vec![2, 2], 2, &initial);
    atomic.place_host(0, 2)?;
    assert!(atomic.borrow_tail(2, 2).is_err());
    atomic.check()?;
    assert_eq!(atomic.tier(0, 1)?, Tier::Gpu);
    assert_eq!(atomic.tier(1, 1)?, Tier::Gpu);

    let mut mixed = ledger_for(geom, vec![2, 2], 16, &initial);
    mixed.place_host(1, 1)?;
    let borrow = mixed.borrow_tail(2, 1)?;
    assert_eq!((borrow.to_host, borrow.to_disk), (2, 0));
    assert_eq!(borrow.d2h_bytes, slot);
    assert_eq!(borrow.write_back, vec![false, true]);
    mixed.check()?;
    Ok(())
}
