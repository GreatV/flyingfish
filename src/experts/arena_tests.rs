use super::*;
fn e2m1_capacity(geometry: ExpertGeometry, slots_per_layer: Vec<u32>) -> Result<Capacity> {
    let layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Fp4E2m1Block {
            block: [1, 32],
            scale_dtype: safetensors::Dtype::F8_E8M0,
        },
        &geometry,
    )?;
    let bytes = layout.slot_bytes();
    Ok(Capacity {
        layout,
        span_rows: 8,
        wave_rows: 2,
        device_expert_bytes: slots_per_layer.iter().map(|&n| u64::from(n)).sum::<u64>() * bytes,
        peer_expert_bytes: 0,
        gpu0_layers: geometry.layers,
        host_expert_bytes: 3 * bytes,
        slots_per_layer,
        host_blocks: 2,
        spare_blocks: 1,
        disk_bytes: 0,
        worker_count: 1,
        disk_workers: 0,
        prefill_staging_slots: 2,
        pinned: false,
    })
}

fn slot_capacity(geometry: ExpertGeometry, slots_per_layer: Vec<u32>) -> Result<Capacity> {
    let layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &geometry,
    )?;
    let bytes = layout.slot_bytes();
    Ok(Capacity {
        layout,
        span_rows: 8,
        wave_rows: 2,
        device_expert_bytes: slots_per_layer.iter().map(|&n| u64::from(n)).sum::<u64>() * bytes,
        peer_expert_bytes: 0,
        gpu0_layers: geometry.layers,
        host_expert_bytes: 3 * bytes,
        slots_per_layer,
        host_blocks: 2,
        spare_blocks: 1,
        disk_bytes: 0,
        worker_count: 1,
        disk_workers: 0,
        prefill_staging_slots: 2,
        pinned: false,
    })
}

#[test]
fn slot_layout_places_peer_layers_before_gpu0_tail() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 4,
        experts: 4,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    };
    let mut capacity = slot_capacity(geometry, vec![4, 4, 4, 4])?;
    let bytes = capacity.slot_bytes() as usize;
    capacity.gpu0_layers = 2;
    capacity.device_expert_bytes = 8 * bytes as u64;
    capacity.peer_expert_bytes = 8 * bytes as u64;
    let layout = SlotLayout::new(geometry, &capacity)?;
    assert_eq!(layout.peer_resident_bytes(), 8 * bytes);
    assert_eq!(layout.gpu0_resident_bytes(), 8 * bytes);
    assert_eq!(layout.resident_slot(2, 0)?, 0..bytes);
    assert_eq!(layout.resident_slot(3, 3)?, 7 * bytes..8 * bytes);
    assert_eq!(layout.resident_slot(0, 0)?, 8 * bytes..9 * bytes);
    assert_eq!(layout.resident_slot(1, 3)?, 15 * bytes..16 * bytes);
    assert_eq!(layout.borrowed_tail(2)?, 14 * bytes..16 * bytes);
    assert!(layout.borrowed_tail(9).is_err());
    Ok(())
}

#[test]
fn slot_layout_matches_ledger_tail_with_uneven_layers() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 3,
        experts: 8,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    };
    let capacity = slot_capacity(geometry, vec![3, 2, 2])?;
    let layout = SlotLayout::new(geometry, &capacity)?;
    let bytes = layout.slot_bytes();
    let order = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2)];
    for (physical, &(layer, rank)) in order.iter().enumerate() {
        assert_eq!(
            layout.resident_slot(layer, rank)?,
            physical * bytes..(physical + 1) * bytes
        );
    }
    assert!(layout.resident_slot(1, 2).is_err());
    assert_eq!(layout.staging_slot(0)?, 7 * bytes..8 * bytes);
    assert_eq!(layout.staging_slot(1)?, 8 * bytes..9 * bytes);
    assert!(layout.staging_slot(2).is_err());
    assert_eq!(layout.allocation_bytes()?, 9 * bytes);
    assert_eq!(layout.borrowed_tail(0)?, 7 * bytes..7 * bytes);
    assert_eq!(layout.borrowed_tail(2)?, 5 * bytes..7 * bytes);
    assert_eq!(layout.borrowed_tail(4)?, 3 * bytes..7 * bytes);
    assert!(layout.borrowed_tail(5).is_err());
    let initial = vec![vec![4, 1, 7], vec![2, 6], vec![5, 0]];
    let mut ledger = crate::experts::plan::TierLedger::new(layout, 0, &initial)?;
    let borrowed = ledger.borrow_tail(2, 0)?;
    assert_eq!(borrowed.experts, vec![(0, 7), (2, 0)]);
    assert_eq!(borrowed.disk_bytes, 2 * bytes as u64);
    ledger.check()?;
    Ok(())
}

#[test]
fn e2m1_slot_layout_validates_the_published_ranges() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 40,
        experts: 384,
        hidden: 5120,
        intermediate: 2304,
        top_k: 6,
    };
    let capacity = e2m1_capacity(geometry, crate::experts::plan::equal_slots(384, 40)?)?;
    assert_eq!(capacity.slot_bytes(), 18_800_640);
    let layout = SlotLayout::new(geometry, &capacity)?;
    assert_eq!(layout.slot_bytes(), 18_800_640);
    Ok(())
}

#[test]
fn native_slot_layout_prices_spares_and_rejects_out_of_bounds_extents() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 40,
        experts: 256,
        hidden: 2048,
        intermediate: 512,
        top_k: 8,
    };
    let mut capacity = slot_capacity(geometry, crate::experts::plan::equal_slots(2701, 40)?)?;
    let bytes = capacity.slot_bytes() as usize;
    assert_eq!(bytes, 6_291_456);
    assert_eq!(capacity.layout.down_offset(), 4_194_304);
    assert_eq!(bytes as u64 - 4_194_304, 2_097_152);
    let layout = SlotLayout::new(geometry, &capacity)?;
    assert_eq!(layout.resident_slot(20, 67)?, 2700 * bytes..2701 * bytes);
    assert!(layout.resident_slot(21, 67).is_err());
    assert_eq!(layout.borrowed_tail(429)?, 2272 * bytes..2701 * bytes);
    assert_eq!(layout.staging_slot(0)?.start, 2701 * bytes);
    assert_eq!(layout.allocation_bytes()?, 2703 * bytes);
    capacity.device_expert_bytes -= 1;
    assert!(SlotLayout::new(geometry, &capacity).is_err());
    capacity.device_expert_bytes += 1;
    capacity.host_expert_bytes -= 1;
    assert!(SlotLayout::new(geometry, &capacity).is_err());
    capacity.host_expert_bytes += 1;
    capacity.spare_blocks = u32::MAX;
    assert!(SlotLayout::new(geometry, &capacity).is_err());
    let mut suffix = slot_capacity(geometry, [vec![2u32; 3], vec![0u32; 37]].concat())?;
    assert!(SlotLayout::new(geometry, &suffix).is_ok());
    let gap = slot_capacity(
        geometry,
        [vec![2u32; 3], vec![0u32; 1], vec![2u32; 36]].concat(),
    )?;
    assert!(SlotLayout::new(geometry, &gap).is_err());
    suffix.prefill_staging_slots = 0;
    assert!(SlotLayout::new(geometry, &suffix).is_err());
    assert!(HostBlocks::new(2, usize::MAX / 2).is_err());
    Ok(())
}

#[test]
fn slot_events_keep_one_copy_and_one_reader_event() -> Result<()> {
    let mut events = SlotEvents::new(3);
    events.record_copy(&[0, 1, 2], 7)?;
    for slot in 0..3u32 {
        assert_eq!(events.copy_event(slot)?, Some(7));
    }
    for event in 8..1_008u64 {
        events.record_readers(&[0, 1, 2], event)?;
    }
    assert_eq!(events.reclaim(1)?, [Some(7), Some(1_007)]);
    assert_eq!(events.copy_event(1)?, None);
    assert_eq!(
        std::mem::size_of::<SlotLifetime>(),
        2 * std::mem::size_of::<Option<u64>>()
    );
    events.record_copy(&[0], 11)?;
    let error = events.record_readers(&[0, 9], 12).unwrap_err().to_string();
    assert!(error.contains("slot 9 outside"), "{error}");
    assert_eq!(
        events.reclaim(0)?,
        [Some(11), None],
        "a rejected batch leaves its valid slots unchanged"
    );
    let error = events.record_readers(&[1], 13).unwrap_err().to_string();
    assert!(error.contains("has no recorded copy to read"), "{error}");
    assert_eq!(events.reclaim(2)?, [Some(7), Some(1_007)]);
    Ok(())
}

#[test]
fn a_claim_fails_while_the_block_is_leased() -> Result<()> {
    let arena = HostBlocks::new(2, 4)?;
    let lease = arena.lease(&[0])?;
    let Err(error) = arena.claim(0) else {
        panic!("claim succeeded while leased");
    };
    let error = error.to_string();
    assert!(error.contains("host block 0 is busy"), "{error}");
    assert_eq!(arena.lease_count(0)?, 1);
    drop(lease);
    let mut claim = arena.claim(0)?;
    let values: Vec<bf16> = (0..4).map(|i| bf16::from_f32(i as f32)).collect();
    claim.slice()?.copy_from_slice(&values);
    drop(claim);
    let lease = arena.lease(&[0])?;
    assert_eq!(lease.read(0)?, values.as_slice());
    Ok(())
}

#[test]
fn concurrent_lease_release_preserves_the_reader_count() -> Result<()> {
    let arena = HostBlocks::new(1, 4)?;
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| -> Result<()> {
        let arena = &arena;
        let barrier = &barrier;
        let releasing = scope.spawn(move || -> Result<()> {
            for delay in 0..100_000 {
                let lease = arena.lease(&[0])?;
                barrier.wait();
                for _ in 0..delay % 64 {
                    std::hint::spin_loop();
                }
                drop(lease);
                barrier.wait();
            }
            Ok(())
        });
        for _ in 0..100_000 {
            barrier.wait();
            let lease = arena.lease(&[0])?;
            drop(lease);
            barrier.wait();
        }
        releasing
            .join()
            .map_err(|_| anyhow::anyhow!("lease-release thread panicked"))??;
        Ok(())
    })?;
    assert_eq!(arena.lease_count(0)?, 0);
    let claim = arena.claim(0)?;
    drop(claim);
    Ok(())
}

#[test]
fn a_lease_fails_while_the_block_is_claimed() -> Result<()> {
    let arena = HostBlocks::new(2, 4)?;
    let claim = arena.claim(1)?;
    let Err(error) = arena.lease(&[0, 1]) else {
        panic!("lease succeeded while claimed");
    };
    let error = error.to_string();
    assert!(error.contains("block 1 is writer-claimed"), "{error}");
    assert_eq!(arena.lease_count(0)?, 0);
    drop(claim);
    let lease = arena.lease(&[0, 1])?;
    assert_eq!(lease.read(1)?.len(), 4);
    assert!(lease.read(0).is_ok());
    Ok(())
}

#[test]
fn invalid_indices_leave_every_count_unchanged() -> Result<()> {
    let arena = HostBlocks::new(2, 4)?;
    assert!(arena.lease(&[0, 5]).is_err());
    assert_eq!(arena.lease_count(0)?, 0);
    assert_eq!(arena.lease_count(1)?, 0);
    assert!(arena.claim(9).is_err());
    let lease = arena.lease(&[1, 0, 1])?;
    assert_eq!(arena.lease_count(0)?, 1);
    assert_eq!(arena.lease_count(1)?, 1);
    assert!(lease.read(0).is_ok());
    assert!(lease.read(1).is_ok());
    drop(lease);
    assert_eq!(arena.lease_count(0)?, 0);
    assert_eq!(arena.lease_count(1)?, 0);
    Ok(())
}

#[test]
fn a_claim_exposes_only_its_block() -> Result<()> {
    let arena = HostBlocks::new(2, 4)?;
    let mut claim = arena.claim(0)?;
    assert_eq!(claim.slice()?.len(), 4);
    assert!(claim.pointer()? > 0);
    let second = arena.claim(1)?;
    assert!(arena.claim(0).is_err());
    drop(second);
    drop(claim);
    let other = arena.claim(1)?;
    drop(other);
    Ok(())
}

#[test]
fn borrowed_tail_rejects_underflow_when_resident_slots_below_gpu0_layers() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 6,
        experts: 8,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    };
    let pool_only = slot_capacity(geometry, vec![0; 6])?;
    let pool_layout = SlotLayout::new(geometry, &pool_only)?;
    assert_eq!(pool_layout.borrowed_tail(0)?, 0..0);
    assert!(pool_layout.borrowed_tail(1).is_err());

    let partial = slot_capacity(geometry, vec![2, 2, 0, 0, 0, 0])?;
    let partial_layout = SlotLayout::new(geometry, &partial)?;
    let end = partial_layout.gpu0_resident_bytes();
    assert_eq!(partial_layout.borrowed_tail(0)?, end..end);
    assert!(partial_layout.borrowed_tail(1).is_err());
    Ok(())
}

#[test]
fn slot_layout_rejects_internal_bounds_exceeding_slot_bytes() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 4,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    };
    let mut fused = slot_capacity(geometry, vec![2, 2])?;
    fused.layout = crate::experts::catalogue::ExpertLayout::Bf16Fused {
        slot_bytes: 192,
        gate_up_bytes: 192,
    };
    assert!(SlotLayout::new(geometry, &fused).is_err());

    let mut sep = slot_capacity(geometry, vec![2, 2])?;
    sep.layout = crate::experts::catalogue::ExpertLayout::Bf16Separate {
        slot_bytes: 192,
        matrix_bytes: 96,
    };
    assert!(SlotLayout::new(geometry, &sep).is_err());

    let mut fp8 = slot_capacity(geometry, vec![2, 2])?;
    fp8.layout =
        crate::experts::catalogue::ExpertLayout::Fp8W8a16(crate::experts::catalogue::Fp8Slot {
            gate: 0..256,
            up: 0..16,
            down: 16..32,
            gate_scale: 32..48,
            up_scale: 48..64,
            down_scale: 64..80,
        });
    assert!(SlotLayout::new(geometry, &fp8).is_err());

    // Overlapping sub-ranges within slot_bytes must be rejected.
    fp8.layout =
        crate::experts::catalogue::ExpertLayout::Fp8W8a16(crate::experts::catalogue::Fp8Slot {
            gate: 0..32,
            up: 16..48,
            down: 48..64,
            gate_scale: 64..80,
            up_scale: 80..96,
            down_scale: 96..112,
        });
    assert!(SlotLayout::new(geometry, &fp8).is_err());

    // Valid small FP8 geometry (up_scale aligned to 2 B, slot_bytes aligned to 16 B) succeeds.
    let small_geom = ExpertGeometry {
        hidden: 8,
        intermediate: 4,
        ..geometry
    };
    let mut small_fp8 = slot_capacity(small_geom, vec![2, 2])?;
    small_fp8.layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Fp8W8a16,
        &small_geom,
    )?;
    assert!(SlotLayout::new(small_geom, &small_fp8).is_ok());
    Ok(())
}

#[test]
fn host_blocks_lease_handles_contiguous_inline_and_spill_paths() -> Result<()> {
    let arena = HostBlocks::new(16, 4)?;
    let empty = arena.lease(&[])?;
    assert!(empty.read(0).is_err());
    drop(empty);

    let contig = arena.lease(&[2, 3, 4, 5, 6, 7, 8, 9, 10, 11])?;
    for b in 2..12u32 {
        assert_eq!(arena.lease_count(b)?, 1);
        assert_eq!(contig.read(b)?, &[bf16::ZERO; 4]);
    }
    assert!(contig.read(1).is_err());
    assert!(contig.read(12).is_err());
    drop(contig);

    let inline = arena.lease(&[7, 2, 7, 0, 2])?;
    assert_eq!(arena.lease_count(0)?, 1);
    assert_eq!(arena.lease_count(2)?, 1);
    assert_eq!(arena.lease_count(7)?, 1);
    assert!(inline.read(7).is_ok());
    assert!(inline.read(3).is_err());
    drop(inline);

    let claim = arena.claim(14)?;
    assert!(arena.lease(&[15, 1, 13, 3, 11, 5, 9, 7, 14, 1]).is_err());
    for b in [15, 1, 13, 3, 11, 5, 9, 7] {
        assert_eq!(arena.lease_count(b)?, 0);
    }
    drop(claim);

    let spill = arena.lease(&[15, 1, 13, 3, 11, 5, 9, 7, 14, 1])?;
    for b in [1, 3, 5, 7, 9, 11, 13, 14, 15] {
        assert_eq!(arena.lease_count(b)?, 1);
        assert!(spill.read(b).is_ok());
    }
    assert!(spill.read(2).is_err());
    drop(spill);
    for b in 0..16u32 {
        assert_eq!(arena.lease_count(b)?, 0);
    }
    Ok(())
}
