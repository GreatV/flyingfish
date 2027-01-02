use super::*;

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn dense_stage(device: &[usize]) -> DenseStage<'_> {
    DenseStage {
        device,
        source: device,
        visits: 1,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
        read_cost: &[],
        in_place: false,
    }
}

#[test]
fn kv_capacity_takes_only_what_the_weight_placement_leaves() -> Result<()> {
    // MiniCPM-V KV row: 10 full-attention layers x 2 KV heads x 256 x 4 B.
    let (row, tile, max_position) = (20_480, 256, 262_144);
    assert_eq!(
        kv_capacity(KvDemand::Request(4097), row, tile, max_position)?,
        4352
    );
    assert_eq!(
        kv_capacity(KvDemand::Request(262_144), row, tile, max_position)?,
        262_144
    );
    assert!(kv_capacity(KvDemand::Request(262_145), row, tile, max_position).is_err());
    let resident = |plan: &DensePlacement| plan.slots.iter().filter(|s| s.is_none()).count();
    // 64 layers of 380,000,000 B on 17 GB: 42 resident beside two slots, 280,000,000 B left.
    let budget = 17_000_000_000usize;
    let weights = DensePlacement::new(&[380_000_000; 64], None, budget, 0)?;
    assert_eq!(resident(&weights), 42);
    let left = budget - weights.resident_bytes - 2 * weights.slot_bytes;
    assert_eq!(left, 280_000_000);
    let minimum = tile;
    let remainder = |bytes| KvDemand::Remainder { bytes, minimum };
    let rows = kv_capacity(remainder(left), row, tile, max_position)?;
    assert_eq!(rows, 13_568);
    let beside = DensePlacement::new(&[380_000_000; 64], None, budget - rows * row, 0)?;
    assert_eq!(resident(&beside), 42);
    // Planted mutant: KV sized before the weights takes max_position rows and moves 14 layers.
    let first = kv_capacity(remainder(budget), row, tile, max_position)?;
    let moved = DensePlacement::new(&[380_000_000; 64], None, budget - first * row, 0)?;
    assert_eq!((first, resident(&moved)), (262_144, 28));
    assert!(kv_capacity(remainder(1_000_000), row, tile, max_position).is_err());
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn resident_stage_rates_select_different_decoder_tiers() -> Result<()> {
    let conditioner = [1200; 4];
    let dit = [800; 5];
    let decoder = [500; 4];
    let stages = [
        DenseStage {
            load_scratch: 1000,
            ..dense_stage(&conditioner)
        },
        DenseStage {
            visits: 6,
            load_scratch: 600,
            ..dense_stage(&dit)
        },
        DenseStage {
            load_scratch: 400,
            ..dense_stage(&decoder)
        },
    ];
    let slow_pcie = price_dense_stages(stages, (6032, 9000, 1), (1.0, 100.0), 2)?;
    assert!(slow_pcie.plans[2].slot_bytes > 0);
    assert!(slow_pcie.decoder_streamed_seconds < slow_pcie.decoder_resident_seconds);
    let slow_disk = price_dense_stages(stages, (6032, 9000, 1), (100.0, 1.0), 2)?;
    assert_eq!(slow_disk.plans[2].slot_bytes, 0);
    assert!(slow_disk.decoder_resident_seconds < slow_disk.decoder_streamed_seconds);
    assert!(price_dense_stages(stages, (1, 9000, 1), (1.0, 1.0), 2).is_err());
    let layer_bytes = [8; 4];
    let streamed = dense_stage(&layer_bytes);
    let full = price_dense_stages([streamed; 3], (72, 150, 4), (100.0, 1.0), 2)?;
    assert_eq!(full.device_bytes, [24; 3]);
    assert!(full.plans.iter().all(|plan| plan.host_bytes == 0));
    let mapped = price_dense_stages([streamed; 3], (76, 150, 4), (100.0, 1.0), 2)?;
    assert_eq!(mapped.device_bytes.iter().sum::<usize>(), 76);
    assert_eq!(
        mapped
            .plans
            .iter()
            .map(|plan| plan.host_bytes)
            .sum::<usize>(),
        8
    );
    let small = dense_stage(&[8]);
    let casting = DenseStage {
        source: &[160; 6],
        device_staging: 160,
        ..dense_stage(&[80; 6])
    };
    let stages = [small, small, casting];
    assert!(price_dense_stages(stages, (344, 319, 4), (100.0, 1.0), 2).is_err());
    let converted = price_dense_stages(stages, (344, 320, 4), (100.0, 1.0), 2)?;
    assert_eq!(converted.device_bytes, [8, 8, 328]);
    assert_eq!(converted.plans[2].slot_bytes, 80);
    assert_eq!(converted.plans[2].disk_bytes, 960);
    // All-host plan fits at 3000 host bytes and nowhere below.
    let three = DenseStage {
        load_scratch: 100,
        ..dense_stage(&[1000; 3])
    };
    let stages = [three, small, small];
    let equal = price_dense_stages(stages, (2021, 3000, 1), (1.0, 100.0), 4)?;
    assert_eq!(equal.plans[0].host_bytes, 3000);
    assert_eq!(equal.plans[0].disk_bytes, 0);
    assert!(
        price_dense_stages(stages, (2021, 2999, 1), (1.0, 100.0), 4).is_err(),
        "a host limit below the all-host plan placed a stage"
    );
    // Tie goes to the plan that pins the most; without mapping pages, disk-only fits in 3300 B.
    let tiny = dense_stage(&[1]);
    let stages = [three, tiny, tiny];
    let tied = price_dense_stages(stages, (2021, 3300, 1), (1.0, 100.0), 4)?;
    assert_eq!(
        (tied.plans[0].host_bytes, tied.plans[0].disk_bytes),
        (3000, 0)
    );
    let unmapped = price_dense_stages(stages, (2004, 3300, 1), (1.0, 100.0), 4)?;
    assert_eq!(
        (unmapped.plans[0].host_bytes, unmapped.plans[0].disk_bytes),
        (0, 3000)
    );
    assert!(
        price_dense_stages(stages, (2004, 3299, 1), (1.0, 100.0), 4).is_err(),
        "a host limit below the disk-only plan placed a stage without a mapping page"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn one_pool_pricing_pins_no_layer_and_holds_the_reserves_out_of_the_device_limit() -> Result<()> {
    let layer_bytes = [8; 4];
    let streamed = dense_stage(&layer_bytes);
    let price = |stages, device_limit| {
        try_price_dense_stages(
            false,
            stages,
            (device_limit, 150, 4),
            (100.0, 1.0),
            0.0,
            [2; 3],
            true,
        )
    };
    assert!(price([streamed; 3], 95)?.is_none());
    let resident = price([streamed; 3], 96)?.expect("one pool places the stages in 96 B");
    assert_eq!(resident.device_bytes, [32; 3]);
    assert!(
        resident
            .plans
            .iter()
            .all(|plan| plan.slot_bytes == 0 && plan.resident_bytes == 32)
    );
    // Wide stage (50x8 B): two slots + 16 B reserve + 32 B metadata + two 32 B resident stages = 136 B.
    let wide_bytes = [8; 50];
    let wide = dense_stage(&wide_bytes);
    let stages = [wide, streamed, streamed];
    assert!(price(stages, 135)?.is_none());
    let streamed_wide = price(stages, 136)?.expect("one pool places the stages in 136 B");
    assert_eq!(streamed_wide.device_bytes, [24, 32, 32]);
    assert_eq!(
        (
            streamed_wide.plans[0].slot_bytes,
            streamed_wide.plans[0].disk_bytes,
            streamed_wide.plans[0].resident_bytes
        ),
        (8, 400, 0)
    );
    assert!(
        streamed_wide
            .plans
            .iter()
            .all(|plan| plan.host_bytes == 0 && plan.host.iter().all(|&pinned| !pinned))
    );
    assert_eq!(streamed_wide.stage_workers, [2; 3]);
    let all = price(stages, 464)?.expect("one pool holds every layer resident in 464 B");
    assert_eq!(all.device_bytes, [400, 32, 32]);
    // Preload ring (24 B): 135 none, 136 resident without ring, 144 streamed decoder, 160 resident with ring.
    let ring = DenseStage {
        resident_preload_bytes: 24,
        ..streamed
    };
    let stages = [wide, streamed, ring];
    assert!(price(stages, 135)?.is_none());
    let dropped = price(stages, 136)?.expect("the stages fit without the ring");
    assert!(!dropped.keeps_preload_ring);
    assert_eq!(dropped.plans[2].resident_bytes, 32);
    let streamed_decoder = price(stages, 144)?.expect("the decoder streams and needs no ring");
    assert!(streamed_decoder.keeps_preload_ring);
    assert_eq!(streamed_decoder.plans[2].resident_bytes, 0);
    let kept = price(stages, 160)?.expect("the decoder keeps its ring in 160 B");
    assert!(kept.keeps_preload_ring);
    assert_eq!(kept.plans[2].resident_bytes, 32);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn one_pool_workspace_floors_leave_the_pricer_a_placement() -> Result<()> {
    let layer_bytes = [8; 50];
    let first = DenseStage {
        load_scratch: 6,
        ..dense_stage(&layer_bytes)
    };
    let second = DenseStage {
        device_staging: 12,
        ..dense_stage(&layer_bytes)
    };
    let third = DenseStage {
        load_scratch: 4,
        ..dense_stage(&layer_bytes)
    };
    let stages = [first, second, third];
    let other_workers = [3, 1];
    let workers = [READER_COUNTS[0], 3, 1];
    let page = 4;
    let pooled = pooled_supply_reserve(stages, (other_workers, page))?;
    assert_eq!(pooled, (14 + 32) + (36 + 32) + (12 + 32));
    let mapping = supply_mapping_bytes(stages, other_workers, page)?;
    assert_eq!(mapping, 48);
    let tiers = stage_floors(false, stages, (0, mapping, page))?;
    assert_eq!(tiers, 24 + 36 + 24 + 48);
    let bare = stage_floors(false, stages, (70, 0, page))?;
    assert_eq!(bare, 70 + 24 + 36 + 24);
    assert_eq!(
        stage_floors(false, stages, (70, mapping, page))?,
        bare + mapping
    );
    let price = |s, limit| {
        try_price_dense_stages(
            false,
            s,
            (limit, limit, page),
            (100.0, 1.0),
            0.0,
            workers,
            true,
        )
    };
    let least = 24 + 36 + 24 + 14 + 36 + 12 + 32;
    assert!(price(stages, least - 1)?.is_none());
    let placed = price(stages, least)?.expect("one pool places the stages in the least bytes");
    assert_eq!(placed.device_bytes, [24, 36, 24]);
    assert!(
        placed
            .plans
            .iter()
            .all(|plan| plan.slot_bytes == 8 && plan.resident_bytes == 0)
    );
    assert!(price(stages, tiers + pooled - mapping)?.is_some());
    let narrow = DenseStage {
        load_scratch: 6,
        ..dense_stage(&[8; 2])
    };
    assert_eq!(narrow.pooled_tier((1, page))?, 0);
    assert_eq!(
        DenseStage {
            resident_preload_bytes: 24,
            ..narrow
        }
        .pooled_tier((1, page))?,
        0
    );
    let narrow_stages = [narrow, second, third];
    let narrow_pooled = pooled_supply_reserve(narrow_stages, (other_workers, page))?;
    assert_eq!(narrow_pooled, (36 + 32) + (12 + 32));
    let narrow_least = 16 + 36 + 24 + 36 + 12 + 32;
    assert!(price(narrow_stages, narrow_least - 1)?.is_none());
    let placed =
        price(narrow_stages, narrow_least)?.expect("one pool places the narrow stage resident");
    assert_eq!(placed.device_bytes, [16, 36, 24]);
    assert_eq!(placed.plans[0].resident_bytes, 16);
    assert!(price(narrow_stages, 16 + 36 + 24 + narrow_pooled)?.is_some());
    // Optional decoder preload ring is omitted from the one-pool workspace floor.
    let decoder = DenseStage {
        load_scratch: 24,
        resident_preload_bytes: 40,
        ..dense_stage(&[8; 2])
    };
    let dec_stages = [first, second, decoder];
    assert_eq!(decoder.pooled_tier((1, page))?, 0);
    let dec_pooled = pooled_supply_reserve(dec_stages, (other_workers, page))?;
    assert_eq!(dec_pooled, (14 + 32) + (36 + 32));
    let dec_mapping = supply_mapping_bytes(dec_stages, other_workers, page)?;
    assert_eq!(dec_mapping, 48);
    let dec_tiers = stage_floors(false, dec_stages, (0, dec_mapping, page))?;
    assert_eq!(dec_tiers, 24 + 36 + 16 + 48);
    let dec_least = 24 + 36 + 16 + 14 + 36 + 32;
    assert!(price(dec_stages, dec_least - 1)?.is_none());
    let placed = price(dec_stages, dec_least)?.expect("decoder resident without ring");
    assert_eq!(placed.device_bytes, [24, 36, 16]);
    assert_eq!(placed.plans[2].resident_bytes, 16);
    assert!(!placed.keeps_preload_ring);
    let floor_budget = dec_tiers + dec_pooled - dec_mapping;
    assert_eq!(floor_budget, 190);
    let at_floor = price(dec_stages, floor_budget)?.expect("no-preload floor leaves placement");
    assert_eq!(at_floor.plans[2].resident_bytes, 16);
    assert!(!at_floor.keeps_preload_ring);
    assert!(
        price(dec_stages, dec_least + 40)?
            .expect("adding ring restores it")
            .keeps_preload_ring
    );
    // MiniMax-H3-Image decoder on GB10 (24 layers, 8 readers, 2 MiB page).
    let h3_dec_dev = [33_593_344usize; 24];
    let h3_dec_src = [67_174_400usize; 24];
    let h3_decoder = DenseStage {
        source: &h3_dec_src,
        load_scratch: 33_554_432,
        device_staging: 67_174_400,
        resident_preload_bytes: 25_182_208,
        ..dense_stage(&h3_dec_dev)
    };
    assert_eq!(h3_decoder.pooled_tier((8, 2_097_152))?, 710_934_528);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn resident_stage_interleaves_equal_streamed_layers() -> Result<()> {
    let bytes = 770_703_360usize;
    let layers = [bytes; 50];
    let stage = DenseStage {
        visits: 6,
        compute_floor: 0.0156,
        ..dense_stage(&layers)
    };
    let page = 2_097_152;
    let charged = bytes.div_ceil(page) * page;
    let limit = 40 * charged + 2 * (charged + page);
    let (_, mut plan) = stage
        .choices(limit, page)?
        .into_iter()
        .find(|(_, plan)| plan.resident_bytes == 40 * bytes)
        .expect("a 40-resident placement");
    let expected_streamed: Vec<usize> = (0..10).map(|j| 5 * j + 4).collect();
    let streamed: Vec<usize> = (0..50).filter(|&i| plan.slots[i].is_some()).collect();
    assert_eq!(streamed, expected_streamed);
    for &i in &streamed {
        plan.host[i] = true;
    }
    let rates = (12_320_461_881.227_264, 1.0);
    let spread = stage.price(&plan, rates, 0.0156, 2);
    let mut tail = DensePlacement {
        slots: vec![None; 50],
        host: vec![false; 50],
        ..plan.clone()
    };
    for (k, i) in (40..50).enumerate() {
        tail.slots[i] = Some(k % 2);
        tail.host[i] = true;
    }
    let suffix = stage.price(&tail, rates, 0.0156, 2);
    assert!(
        (spread - 9.284_742_551_689_54e-4).abs() < 1e-9,
        "spread waits {spread}"
    );
    assert!(
        (suffix - 2.253_827_794_041_356).abs() < 1e-9,
        "tail waits {suffix}"
    );
    // One-shot placement produces the same interleaved host placement and wait.
    let one_shot =
        DensePlacement::with_allocations(&layers, &layers, None, 42 * bytes, 10 * bytes, 0, 2)?;
    let one_shot_streamed: Vec<usize> = (0..50).filter(|&i| one_shot.slots[i].is_some()).collect();
    assert_eq!(one_shot_streamed, expected_streamed);
    assert!(one_shot_streamed.iter().all(|&i| one_shot.host[i]));
    assert_eq!(
        (
            one_shot.resident_bytes,
            one_shot.host_bytes,
            one_shot.slot_bytes,
            one_shot.disk_bytes
        ),
        (40 * bytes, 10 * bytes, bytes, 0)
    );
    assert!((stage.price(&one_shot, rates, 0.0156, 2) - 9.284_742_551_689_54e-4).abs() < 1e-9);
    // 31/50 majority-streamed keeps layer 0 resident so uploads hide behind 0.1 s compute.
    let majority_stage = DenseStage {
        compute_floor: 0.1,
        ..stage
    };
    let placed = |idxs: &[usize]| -> Result<DensePlacement> {
        let mut p = DensePlacement::new(&layers, None, 52 * bytes, 0)?;
        p.slots = vec![None; 50];
        p.host = vec![false; 50];
        for (k, &i) in idxs.iter().enumerate() {
            p.slots[i] = Some(k % 2);
            p.host[i] = true;
        }
        Ok(p)
    };
    let majority = spread_streamed(&layers, &(19..50).collect::<Vec<_>>());
    assert_eq!((majority[0], majority[30]), (1, 49));
    let layer_zero: Vec<usize> = (0..31).map(|j| (j + 1) * 50 / 31 - 1).collect();
    assert_eq!(layer_zero[0], 0);
    let kept = majority_stage.price(&placed(&majority)?, rates, 0.1, 2);
    let streamed_zero = majority_stage.price(&placed(&layer_zero)?, rates, 0.1, 2);
    assert!(kept < 1e-9, "spread waits {kept}");
    assert!(
        (streamed_zero - 6.0 * (bytes as f64 / rates.0)).abs() < 1e-9,
        "layer 0 streamed waits {streamed_zero}"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn a_stage_is_priced_by_its_own_read_rate() -> Result<()> {
    let stages = [dense_stage(&[1000; 3]); 3];
    let fills = |rates: StageRates| -> Result<[f64; 3]> {
        let priced = price_dense_stages(stages, (6100, 3000, 1), rates, 1)?;
        assert!(
            priced
                .plans
                .iter()
                .all(|plan| plan.disk_bytes == 3000 && plan.host_bytes == 0),
            "every layer stays on disk"
        );
        Ok(priced.fill_seconds)
    };
    let uniform = fills((1e12, 1000.0).into())?;
    assert!(
        uniform.iter().all(|&s| (s - 3.0).abs() < 1e-6),
        "{uniform:?}"
    );
    let own = fills(StageRates {
        pcie: 1e12,
        disk: [1000.0, 500.0, 2000.0],
        readers: [1000.0; 4],
    })?;
    let want = [3.0, 6.0, 1.5];
    assert!(
        own.iter().zip(want).all(|(&s, w)| (s - w).abs() < 1e-6),
        "{own:?}"
    );
    assert!(
        price_dense_stages(
            stages,
            (6100, 3000, 1),
            StageRates {
                pcie: 1.0,
                disk: [1.0, 0.0, 1.0],
                readers: [1.0; 4],
            },
            1,
        )
        .is_err(),
        "a stage without a positive read rate was priced"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn every_stage_holds_the_reserve_of_its_own_reader_count() -> Result<()> {
    let stage = DenseStage {
        load_scratch: 100,
        ..dense_stage(&[1000; 3])
    };
    let stages = [stage; 3];
    let price = |stage_workers: [usize; 3]| {
        try_price_dense_stages(
            false,
            stages,
            (6006, 7700, 1),
            (1e12, 1.0),
            0.0,
            stage_workers,
            false,
        )
    };
    for counts in [[1, 4, 4], [4, 1, 4], [4, 4, 1]] {
        let priced = price(counts)?.expect("one reader in one stage holds 7700 B");
        assert_eq!(priced.stage_workers, counts);
        assert!(
            priced
                .plans
                .iter()
                .all(|plan| plan.host_bytes == 0 && plan.disk_bytes == 3000),
            "{counts:?}: {:?}",
            priced.plans
        );
    }
    for counts in [[2, 4, 4], [4, 2, 4], [4, 4, 2]] {
        assert!(
            price(counts)?.is_none(),
            "{counts:?}: two readers in one stage hold more than 7700 B"
        );
    }
    assert!(
        price([0, 4, 4]).is_err(),
        "a stage without readers was priced"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn the_least_priced_reader_count_wins_and_one_within_the_margin_takes_fewer_readers() -> Result<()>
{
    let first = dense_stage(&[1000; 3]);
    let resident = dense_stage(&[1]);
    let stages = [first, resident, resident];
    let price = |s, device, host, readers: [f64; 4], other: [usize; 2]| {
        try_price_reader_counts(
            false,
            s,
            (device, host, 1),
            StageRates {
                pcie: 1e12,
                disk: [0.0, 1e9, 1e9],
                readers,
            },
            0.0,
            other,
            false,
        )
    };
    let seconds = |prices: &[ReaderPrice; 4]| {
        prices
            .iter()
            .map(|p| p.seconds.map(|s| (s * 1e6).round() / 1e6))
            .collect::<Vec<_>>()
    };
    // Equal rates, 4% inside 5% margin, 6.4% outside 5% margin, and single-reader host limit.
    for (host, readers, want_w0, want_secs) in [
        (3000, [1000.0; 4], 1, [Some(3.0); 4]),
        (
            3000,
            [960.0, 1000.0, 1000.0, 1000.0],
            1,
            [Some(3.125), Some(3.0), Some(3.0), Some(3.0)],
        ),
        (
            3000,
            [940.0, 1000.0, 1000.0, 1000.0],
            2,
            [Some(3.191489), Some(3.0), Some(3.0), Some(3.0)],
        ),
        (1000, [1000.0; 4], 1, [Some(3.0), None, None, None]),
    ] {
        let (priced, prices) = price(stages, 2004, host, readers, [4, 4])?.expect("fits");
        assert_eq!(priced.stage_workers, [want_w0, 4, 4]);
        assert_eq!(prices.map(|p| p.workers), [1, 2, 4, 8]);
        assert_eq!(seconds(&prices), want_secs);
    }
    assert!(price(stages, 2004, 999, [1000.0; 4], [4, 4])?.is_none());
    // Keeping the decoder preload ring beats a cheaper placement that drops it.
    let ring_stages = [
        dense_stage(&[1000; 4]),
        resident,
        DenseStage {
            resident_preload_bytes: 1500,
            ..dense_stage(&[1000])
        },
    ];
    let ring_readers = [500.0, 1000.0, 1000.0, 1000.0];
    let (priced, prices) =
        price(ring_stages, 3005, 3000, ring_readers, [4, 4])?.expect("one reader keeps the ring");
    assert_eq!(priced.stage_workers, [1, 4, 4]);
    assert!(priced.keeps_preload_ring);
    assert_eq!(seconds(&prices), [Some(8.0), Some(3.0), None, None]);
    let (priced, _) = price(ring_stages, 3005, 3000, ring_readers, [2, 1])?.expect("fits");
    assert_eq!(priced.stage_workers[1..], [2, 1]);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn the_supplies_mapping_pages_fit_the_recorded_edit_plan_at_every_decoder_count() -> Result<()> {
    // MiniMax-H3-Image resident edit (2048x2048, one reference image).
    let conditioner = [975_175_680; 50];
    let transformer = [770_703_360; 50];
    let transformer_fill = [308_281_344; 50];
    let decoder = [33_593_344; 24];
    let decoder_source = [67_174_400; 24];
    let stages = [
        DenseStage {
            load_scratch: 262_144_000,
            ..dense_stage(&conditioner)
        },
        DenseStage {
            visits: 6,
            load_scratch: 308_281_344,
            fill_largest: &transformer_fill,
            fill_workers: 8,
            compute_floor: 0.008_713_199_590_558_766,
            ..dense_stage(&transformer)
        },
        DenseStage {
            source: &decoder_source,
            load_scratch: 33_554_432,
            device_staging: 67_174_400,
            resident_preload_bytes: 37_773_312,
            ..dense_stage(&decoder)
        },
    ];
    let limits = (16_129_794_048, 41_925_820_416, 2_097_152);
    let rates = StageRates {
        pcie: 19_351_555_477.157_642,
        disk: [
            66_681_648.032_045_95,
            5_413_668_311.989_934,
            8_776_737_263.641_38,
        ],
        readers: [
            66_681_648.032_045_95,
            70_250_892.582_437_65,
            72_921_646.428_750_2,
            73_183_509.188_580_13,
        ],
    };
    let need = |priced: &PricedDense| {
        priced
            .device_bytes
            .iter()
            .zip(&priced.plans)
            .zip(priced.stage_workers)
            .map(|((&bytes, plan), workers)| {
                bytes + workers.min(plan.slots.iter().flatten().count()) * limits.2
            })
            .sum::<usize>()
    };
    for decoder_readers in [1, 2, 4, 8] {
        let held = supply_mapping_bytes(stages, [8, decoder_readers], limits.2)?;
        assert_eq!(
            held,
            (16 + decoder_readers.min(decoder.len())) * limits.2,
            "the supplies' mapping pages are not held at {decoder_readers} decoder readers"
        );
        let (priced, _) = try_price_reader_counts(
            false,
            stages,
            (limits.0 - held, limits.1, limits.2),
            rates,
            0.0,
            [8, decoder_readers],
            false,
        )?
        .with_context(|| format!("no placement at {decoder_readers} decoder readers"))?;
        assert!(
            need(&priced) <= limits.0,
            "{decoder_readers} decoder readers: the plan takes {} of {}",
            need(&priced),
            limits.0
        );
    }
    let (priced, _) = try_price_reader_counts(false, stages, limits, rates, 0.0, [8, 2], false)?
        .context("the recorded placement fits without the held pages")?;
    assert_eq!(
        priced.device_bytes,
        [13_723_762_688, 1_547_698_176, 855_638_016]
    );
    assert_eq!(need(&priced), 16_145_973_248);

    // 4090, two 1024² requests with one prompt.
    let mut image = stages;
    image[1].compute_floor = 0.021432147;
    image[1].visits = 12;
    image[2].visits = 2;
    image[2].resident_preload_bytes = 25_182_208;
    let rates = StageRates {
        pcie: 19.254e9,
        disk: [7.13e9, 6.538e9, 6.281e9],
        readers: [6.693e9, 6.587e9, 7.130e9, 7.256e9],
    };
    let limits = (19_360_653_312, 41_490_748_861, 2 << 20);
    let fixed = try_price_reader_counts(true, image, limits, rates, 0.0, [2, 2], false)?
        .context("4090 plan")?;
    assert_eq!(fixed.0.plans[1].disk_bytes, 0);
    assert_eq!(fixed.0.plans[0].host_bytes, 11 * conditioner[0]);
    let order = (true, false);
    let base = price_reader_order(order, image, limits, rates, 0.0, [2, 2], false)?
        .context("4090 original order")?;
    let snapshot = |(p, prices): (PricedDense, [ReaderPrice; 4])| {
        serde_json::json!([p.plans, p.device_bytes, p.stage_workers, prices])
    };
    let original = snapshot(fixed);
    assert_eq!(original, snapshot(base));
    image[1].fill_largest = &[32 << 20; 50];
    let split = try_price_reader_counts(true, image, limits, rates, 0.0, [2, 2], false)?
        .context("4090 segmented plan")?;
    let split = snapshot(split);
    for stage in [1, 2] {
        assert_eq!(split[0][stage], original[0][stage]);
    }
    // 4090 single image and edit, all streamed layers pinned.
    let choices = stages[1].choices(usize::MAX, limits.2)?;
    for resident in [25, 24] {
        let plan = stages[1].pin_layers(&choices[resident].1, 50 - resident);
        let (_, spread) = stages[1].price_pins(&plan, (rates.pcie, rates.disk[1]), 2);
        assert!(spread.is_none());
    }

    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn ring_worker_reserve_prices_the_spawned_slots_at_production_shapes() -> Result<()> {
    let conditioner = vec![505_054_494; 50];
    let dit = vec![505_054_494; 50];
    let decoder = vec![4_110_337; 393];
    let stages = |dit_visits: usize, dit_floor: f64| {
        [
            DenseStage {
                load_scratch: 262_144_000,
                ..dense_stage(&conditioner)
            },
            DenseStage {
                visits: dit_visits,
                load_scratch: 262_144_000,
                compute_floor: dit_floor,
                ..dense_stage(&dit)
            },
            DenseStage {
                load_scratch: 16_777_216,
                device_staging: 1_615_562_080,
                ..dense_stage(&decoder)
            },
        ]
    };
    let (device_limit, page) = (23_183_563_776usize, 2_097_152usize);
    let rates = (19.9e9, 2.0e9);
    let disk_layers = |plan: &DensePlacement| {
        plan.slots
            .iter()
            .zip(&plan.host)
            .filter(|(slot, host)| slot.is_some() && !**host)
            .count()
    };
    let host_layers = |plan: &DensePlacement| {
        plan.slots
            .iter()
            .zip(&plan.host)
            .filter(|(slot, host)| slot.is_some() && **host)
            .count()
    };
    let charge = |priced: &PricedDense, workers: usize| {
        priced
            .plans
            .iter()
            .zip(stages(40, 0.0))
            .map(|(plan, stage)| {
                if plan.slot_bytes == 0 {
                    0
                } else {
                    workers.min(disk_layers(plan))
                        * (plan.slot_bytes.max(stage.device_staging) + stage.load_scratch)
                }
            })
            .sum::<usize>()
    };
    let host_bytes = |priced: &PricedDense| {
        priced
            .plans
            .iter()
            .map(|plan| plan.host_bytes)
            .sum::<usize>()
    };
    let shape = |priced: &PricedDense| {
        priced
            .plans
            .iter()
            .map(|plan| (host_layers(plan), disk_layers(plan)))
            .collect::<Vec<_>>()
    };
    let place = |host: usize, workers: usize| {
        price_dense_stages(stages(40, 0.0), (device_limit, host, page), rates, workers)
    };
    let whole = place(31_313_378_628, 8)?;
    assert_eq!(shape(&whole), [(50, 0), (12, 0), (0, 0)]);
    assert_eq!(host_bytes(&whole), 31_313_378_628);
    assert_eq!((charge(&whole, 8), whole.plans[2].slot_bytes), (0, 0));
    let below = place(31_313_378_627, 2)?;
    assert!(disk_layers(&below.plans[0]) > 0 && host_bytes(&below) < 31_313_378_628);
    for (workers, disk, host, reserve) in [
        (2usize, 6usize, 28_283_051_664usize, 1_534_396_988usize),
        (8, 15, 23_737_561_218, 6_137_587_952),
    ] {
        let priced = place(28usize << 30, workers)?;
        assert_eq!(shape(&priced), [(50 - disk, disk), (12, 0), (0, 0)]);
        assert_eq!(
            (charge(&priced, workers), host_bytes(&priced)),
            (reserve, host)
        );
        let exact = place(reserve + host, workers)?;
        assert_eq!((shape(&exact), host_bytes(&exact)), (shape(&priced), host));
        let one_scratch = workers.min(disk) * 505_054_494 + 262_144_000;
        assert!(one_scratch < reserve);
        assert!(host_bytes(&place(one_scratch + host, workers)?) < host);
    }
    let floored = price_dense_stages(
        stages(40, 0.3),
        (device_limit, 28usize << 30, page),
        rates,
        8,
    )?;
    let tiers = shape(&floored);
    ensure!(
        tiers[0].1 == 0
            && tiers[1].0 == 0
            && tiers[1].1 > 0
            && floored.plans[1].slots[0].is_none()
            && floored.exposed_seconds[0] + floored.exposed_seconds[1] < 1.4,
        "DiT floor tiers={tiers:?} exposed={:?}",
        floored.exposed_seconds
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn compute_floor_prices_the_fill_the_compute_leaves_exposed() -> Result<()> {
    let exposed = |layers: &[usize], visits: usize, host: usize, compute: f64| -> Result<f64> {
        let stage = DenseStage {
            visits,
            ..dense_stage(layers)
        };
        let (_, plan) = stage.choices(usize::MAX, 1)?.remove(0);
        Ok(stage.price(&stage.pin_layers(&plan, host), (100.0, 1.0), compute, 2))
    };
    let four = [800usize; 4];
    assert_eq!(
        (exposed(&four, 6, 4, 0.0)?, exposed(&four, 6, 4, 20.0)?),
        (192.0, 48.0)
    );
    let two = [800usize; 2];
    assert_eq!(
        (exposed(&two, 5, 0, 0.0)?, exposed(&two, 5, 0, 1000.0)?),
        (8040.0, 4040.0)
    );
    let (once, six) = ([1000usize; 4], [1000usize; 4]);
    let (decoder_device, decoder_source) = ([5000usize; 1], [1usize; 1]);
    let stages = |floor: f64| {
        [
            dense_stage(&once),
            DenseStage {
                visits: 6,
                compute_floor: floor,
                ..dense_stage(&six)
            },
            DenseStage {
                source: &decoder_source,
                ..dense_stage(&decoder_device)
            },
        ]
    };
    let price = |floor: f64| price_dense_stages(stages(floor), (9212, 7000, 1), (1.0, 0.5), 2);
    let tiers_of = |priced: &PricedDense| -> Vec<(usize, usize)> {
        priced
            .plans
            .iter()
            .map(|plan| (plan.host_bytes, plan.disk_bytes))
            .collect()
    };
    assert_eq!(tiers_of(&price(0.0)?), [(1000, 3000), (3000, 1000), (0, 0)]);
    let floored = price(4000.0)?;
    assert_eq!(tiers_of(&floored), [(3000, 1000), (1000, 3000), (0, 0)]);
    assert_eq!(floored.plans[1].host, [true, false, false, false]);
    assert_eq!(floored.fill_seconds, [4000.0, 42_000.0, 0.0]);
    assert_eq!(floored.exposed_seconds, [4000.0, 6000.0, 0.0]);
    assert!(price(-1.0).is_err());

    let mut mixed = dense_stage(&[1000; 12]);
    mixed.visits = 6;
    mixed.compute_floor = 40.0;
    let stages = [dense_stage(&[1]), mixed, dense_stage(&[1])];
    let rates = (100.0, 10.0);
    let place = |host| price_dense_stages(stages, (2010, host, 1), rates, 2);
    let priced = place(8000)?;
    let plan = &priced.plans[1];
    let base = mixed.choices(2010, 1)?.remove(0).1;
    let prefix = mixed.pin_layers(&base, 6);
    assert_eq!((plan.host_bytes, plan.disk_bytes), (6000, 6000));
    assert_eq!(plan.host, [true, false].repeat(6));
    let wait = |p, r| mixed.price(p, r, mixed.compute_floor, 2);
    assert!(wait(plan, rates) < wait(&prefix, rates));
    assert_eq!(priced.exposed_seconds[1], wait(plan, rates));
    assert_eq!(place(7999)?.plans[1].host_bytes, 5000);
    assert!(place(1999).is_err());
    let limits = (2010, 8000, 1);
    let winner = try_price_reader_counts(false, stages, limits, rates.into(), 0.0, [2; 2], false)?;
    assert_eq!(winner.context("mixed tiers")?.0.plans[1].host, plan.host);
    let tied = (10.0, 1000.0);
    assert_eq!(wait(&prefix, tied), wait(plan, tied));
    assert!(mixed.price_pins(&prefix, tied, 2).1.is_none());
    mixed.read_cost = &[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0];
    assert!(mixed.price_pins(&prefix, rates, 2).1.is_none());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn stage_with_fewer_disk_layers_than_workers_pays_the_spawned_slots() -> Result<()> {
    let price = |layers: usize, source: usize, host: usize| {
        let device = vec![1000; layers];
        let host_layers = vec![source; layers];
        let tiny = [1usize; 1];
        let small = DenseStage {
            load_scratch: 1,
            ..dense_stage(&tiny)
        };
        let stages = [
            DenseStage {
                source: &host_layers,
                load_scratch: 100,
                ..dense_stage(&device)
            },
            small,
            small,
        ];
        price_dense_stages(stages, (2004 + layers, host, 1), (100.0, 1.0), 4)
            .map(|priced| (priced.plans[0].host_bytes, priced.plans[0].disk_bytes))
    };
    assert_eq!(price(3, 2000, 3300)?, (0, 6000));
    assert!(price(3, 2000, 3299).is_err());
    assert_eq!(price(3, 2000, 4200)?, (2000, 4000));
    assert_eq!(price(3, 2000, 4199)?, (0, 6000));
    assert_eq!(price(3, 1000, 3050)?, (3000, 0));
    assert!(price(3, 1000, 2999).is_err());
    assert_eq!(price(5, 2000, 4400)?, (0, 10000));
    assert!(price(5, 2000, 4399).is_err());
    Ok(())
}

#[test]
fn dense_media_reservation_preserves_device_capacity() -> Result<()> {
    let total = 16usize << 30;
    let fixed = 2usize << 30;
    let transient = 1usize << 30;
    let media = (512usize + 256 + 128) << 20;
    let layers = [256usize << 20; 48];
    let budget = DensePlacement::device_budget(total, total, fixed, transient, media)?;
    let plan = DensePlacement::new(&layers, None, budget, 4 << 30)?;
    assert!(plan.slot_bytes > 0);
    assert!(
        plan.resident_bytes + 2 * plan.slot_bytes + fixed + transient + media <= total - total / 16
    );
    let old_budget = DensePlacement::device_budget(total, total, fixed, transient, 0)?;
    let old = DensePlacement::new(&layers, None, old_budget, 4 << 30)?;
    assert_eq!(old.slot_bytes, 0);
    assert!(old.resident_bytes + fixed + transient + media > total - total / 16);
    assert!(DensePlacement::device_budget(total, total, fixed, transient, total).is_err());
    Ok(())
}

#[test]
fn dense_tiers_preserve_capacity_and_slot_bounds() -> Result<()> {
    for (layers, device, host) in [
        (
            (0..60)
                .map(|i| {
                    if i % 6 == 5 {
                        1_067_974_656
                    } else {
                        957_874_176
                    }
                })
                .collect(),
            18 << 30,
            32 << 30,
        ),
        (vec![13, 29, 17, 29, 13], 78, 17),
    ] {
        let plan = DensePlacement::new(&layers, None, device, host)?;
        assert!(plan.resident_bytes + 2 * plan.slot_bytes <= device);
        assert!(plan.host_bytes <= host);
        assert_eq!(
            plan.resident_bytes + plan.host_bytes + plan.disk_bytes,
            layers.iter().sum::<usize>()
        );
        let mut sequence = 0;
        for (i, slot) in plan.slots.iter().enumerate() {
            if let Some(slot) = slot {
                assert_eq!(*slot, sequence % 2);
                assert!(layers[i] <= plan.slot_bytes);
                sequence += 1;
            } else {
                assert!(!plan.host[i]);
            }
        }
        assert!(sequence > 0);
    }
    let resident = DensePlacement::new(&[13, 29, 17], None, 59, 0)?;
    assert_eq!(resident.slot_bytes, 0);
    assert!(DensePlacement::new(&[13, 29, 17], None, 25, 100).is_err());
    assert!(DensePlacement::new(&[usize::MAX, 1], None, usize::MAX, 0).is_err());
    assert!(DensePlacement::new(&[0], None, 1, 0).is_err());
    let two = DensePlacement::with_allocations(&[100; 10], &[100; 10], None, 800, 0, 0, 2)?;
    assert_eq!((two.resident_bytes, two.slot_bytes), (600, 100));
    assert!(DensePlacement::with_allocations(&[100; 10], &[100; 10], None, 800, 0, 0, 3).is_err());
    Ok(())
}

#[test]
fn dense_host_tiers_preserve_streamed_source_and_device_bytes() -> Result<()> {
    let layers = [10usize, 8, 6, 4];
    let host_layers = [10usize, 9, 7, 5];
    let device = 24usize;
    let host = 12usize;
    let plan = DensePlacement::new(&layers, Some(&host_layers), device, host)?;
    let total = layers.iter().sum::<usize>();
    let mut streamed_device = 0usize;
    let mut streamed_source = 0usize;
    for (i, slot) in plan.slots.iter().enumerate() {
        if slot.is_some() {
            streamed_device += layers[i];
            streamed_source += host_layers[i];
        }
    }
    assert!(plan.resident_bytes + 2 * plan.slot_bytes <= device);
    assert!(plan.resident_bytes > 0);
    assert_eq!(plan.resident_bytes + streamed_device, total);
    assert_eq!(plan.host_bytes + plan.disk_bytes, streamed_source);
    assert!(plan.host_bytes <= host);
    assert!(plan.disk_bytes > 0);
    for (i, &on_host) in plan.host.iter().enumerate() {
        if plan.slots[i].is_some() && !on_host {
            assert!(host_layers[i] > host - plan.host_bytes);
        }
    }
    assert!(plan.host[0]);
    assert!(!plan.host[1]);
    assert!(!plan.host[2]);
    assert_eq!(plan.host_bytes, 10);
    assert_eq!(plan.disk_bytes, 16);
    assert!(DensePlacement::new(&layers, Some(&host_layers[..3]), device, host).is_err());
    assert!(DensePlacement::new(&layers, Some(&[10, 9, 0, 5]), device, host).is_err());
    Ok(())
}

#[test]
fn dense_visit_count_keeps_a_reused_layer_on_the_host_tier() -> Result<()> {
    let layers = vec![100usize; 50];
    let device = 200usize;
    let host = 25 * 100;
    let today = DensePlacement::new(&layers, None, device, host)?;
    assert_eq!(today.host.iter().filter(|on| **on).count(), 25);
    let streamed = today
        .slots
        .iter()
        .zip(&layers)
        .filter_map(|(slot, bytes)| slot.is_some().then_some(*bytes))
        .sum::<usize>();
    let once_budget = DensePlacement::host_budget_for_visits(host, placement_visits(1, 1)?)?;
    assert_eq!(once_budget, 0);
    let once = DensePlacement::new(&layers, None, device, once_budget)?;
    assert_eq!(once.host_bytes, 0);
    assert!(once.host.iter().all(|on| !on));
    assert_eq!(once.disk_bytes, streamed);
    assert_eq!(once.slots, today.slots);
    assert_eq!(
        DensePlacement::host_budget_for_visits(host, placement_visits(6, 1)?)?,
        host
    );
    assert_eq!(
        DensePlacement::host_budget_for_visits(host, placement_visits(1, 4)?)?,
        host
    );
    Ok(())
}

#[test]
fn dense_prefill_chunk_order_rejects_a_swapped_predecessor() -> Result<()> {
    let mut expected = 0;
    for (start, rows) in [(0, 8192), (8192, 8128)] {
        expected = chunk_end(start, expected, rows, 16320)?;
    }
    assert_eq!(expected, 16320);
    assert!(chunk_end(8192, 0, 8128, 16320).is_err());
    assert!(chunk_end(0, 0, 16321, 16320).is_err());
    assert!(chunk_end(usize::MAX, usize::MAX, 1, usize::MAX).is_err());
    Ok(())
}

#[test]
fn dense_workspace_budget_fits_prompt_buffers_or_direct_rows() -> Result<()> {
    use crate::generate::kv::KvFormat;
    use crate::model_spec::LinearFormat;
    use crate::model_spec::ModelSpec;
    let root = serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?;
    let mut model = ModelSpec::qwen(&root, &serde_json::json!({}))?;
    model.linear_format = LinearFormat::fp8_block([128, 128], safetensors::Dtype::BF16)?;
    let direct = 384;
    let row_bytes = (1 << 20) + 4096;
    let total = 48usize << 30;
    let workspace = |rows: usize| Ok(4096 * rows);
    let select = |admitted: usize| Ok(admitted);
    let solve = |model: &ModelSpec, capacity: usize, requested: Option<usize>, rows: usize| {
        let request = WorkspaceRequest {
            capacity,
            requested,
            free_after_resident: total / 16 + rows * (row_bytes + 4096),
            total,
            alignment: 32,
            row_bytes,
            fixed_transient_bytes: 0,
        };
        let prompt = |chunk| dense_prompt_bytes(model, capacity, chunk, KvFormat::Bf16, direct);
        dense_workspace_budget(request, direct, workspace, select, prompt)
    };
    // Workspace-bound: 8192 rows admitted alone, 4096 beside the [2, 16384, 5120] BF16 prompt buffers.
    let prompt = 16384 * 5120 * 4;
    let (budget, bytes) = solve(&model, 16384, None, 8192)?;
    assert_eq!((budget.plan.chunk, bytes), (4096, prompt));
    assert_eq!(
        budget.planned_transient_bytes,
        4096 * row_bytes + prompt + 4096 * 4096
    );
    let (budget, bytes) = solve(&model, 16384, Some(4096), 8192)?;
    assert_eq!((budget.plan.chunk, bytes), (4096, prompt));
    assert!(solve(&model, 16384, Some(8192), 8192).is_err());
    // The chunk beside the prompt buffers falls to the direct rows: direct rows without them.
    let (budget, bytes) = solve(&model, 16384, None, 600)?;
    assert_eq!((budget.plan.chunk, bytes), (256, 0));
    assert_eq!(budget.planned_transient_bytes, 256 * row_bytes + 256 * 4096);
    // No row fits beside [2, 65536, 5120]: direct rows without them.
    let (budget, bytes) = solve(&model, 65536, None, 1000)?;
    assert_eq!((budget.plan.chunk, bytes), (256, 0));
    assert!(solve(&model, 65536, Some(512), 1000).is_err());
    // One chunk holds the capacity: no prompt buffers, the plain budget.
    let (budget, bytes) = solve(&model, 1024, None, 8192)?;
    assert_eq!((budget.plan.chunk, bytes), (1024, 0));
    assert_eq!(
        budget.planned_transient_bytes,
        1024 * row_bytes + 1024 * 4096
    );
    model.linear_format = LinearFormat::Bf16;
    let (budget, bytes) = solve(&model, 16384, None, 8192)?;
    assert_eq!((budget.plan.chunk, bytes), (8192, 0));
    Ok(())
}

#[test]
fn dense_prompt_buffers_preserve_exact_capacity_bounds() -> Result<()> {
    use crate::generate::kv::KvFormat;
    use crate::model_spec::LinearFormat;
    use crate::model_spec::ModelSpec;
    use crate::plan::gdn::GdnPolicy;
    use crate::plan::op_contract::GdnSpec;
    let root = serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?;
    let mut model = ModelSpec::qwen(&root, &serde_json::json!({}))?;
    model.linear_format = LinearFormat::fp8_block([128, 128], safetensors::Dtype::BF16)?;
    assert_eq!(model.hidden, 5120);
    let gdn = GdnSpec::from_model(&model)?;
    let row_bytes = crate::plan::work_layout::RowWorkSpec::new(&model)?.row_bytes()?;
    let direct_fp8 = prompt_direct_max_rows(
        &model.linear_format,
        #[cfg(feature = "cuda")]
        crate::backend::gpu::ops::blas::Blas::fp8_direct_rows(0),
        #[cfg(feature = "cuda")]
        || anyhow::bail!("FP8 block format must not query the per-channel bound"),
        #[cfg(feature = "cuda")]
        || anyhow::bail!("FP8 format must not query NVFP4 direct bound"),
    )?;
    for chunk in 1..=crate::generate::mtp::MAX_VERIFY_ROWS {
        assert_eq!(
            dense_prompt_bytes(&model, 1024, chunk, KvFormat::Bf16, direct_fp8)?,
            0
        );
    }
    for chunk in [8, 6, crate::plan::linear::MAX_SKINNY_ROWS] {
        assert_eq!(
            dense_prompt_bytes(&model, 1024, chunk, KvFormat::Bf16, direct_fp8)?,
            20_971_520
        );
    }
    model.linear_format = LinearFormat::Fp8E4m3Channel;
    for chunk in [8, 6, crate::plan::linear::MAX_SKINNY_ROWS] {
        assert_eq!(
            dense_prompt_bytes(&model, 1024, chunk, KvFormat::Bf16, direct_fp8)?,
            20_971_520,
            "per-channel FP8 takes the prompt plan"
        );
    }
    assert_eq!(
        dense_prompt_bytes(&model, 1024, 5, KvFormat::Bf16, direct_fp8)?,
        0
    );
    model.linear_format = LinearFormat::fp8_block([128, 128], safetensors::Dtype::BF16)?;
    for (capacity, expected) in [(1024, 20_971_520), (16384, 335_544_320)] {
        let chunk = capacity / 2;
        let bytes = dense_prompt_bytes(&model, capacity, chunk, KvFormat::Bf16, direct_fp8)?;
        assert_eq!(bytes, expected);
        assert_eq!(
            dense_prompt_bytes(&model, capacity, capacity, KvFormat::Bf16, direct_fp8)?,
            0
        );
        assert_eq!(
            dense_prompt_bytes(&model, capacity, chunk, KvFormat::Affine8, direct_fp8)?,
            0
        );
        let workspace = |rows| {
            Ok(usize::try_from(
                GdnPolicy::P2.workspace(&gdn, rows as u32)?.bytes,
            )?)
        };
        let fixed = bytes + 4096;
        let total = 48usize << 30;
        let live = fixed + row_bytes * chunk + workspace(chunk)?;
        let request = WorkspaceRequest {
            capacity,
            requested: Some(chunk),
            free_after_resident: total / 16 + live,
            total,
            alignment: 32,
            row_bytes,
            fixed_transient_bytes: fixed,
        };
        let budget = WorkspaceBudget::new(request, workspace, Ok)?;
        assert_eq!(budget.plan.chunk, chunk);
        assert_eq!(budget.plan.row_limit, chunk);
        assert_eq!(budget.planned_transient_bytes, live);
        assert!(
            WorkspaceBudget::new(
                WorkspaceRequest {
                    free_after_resident: request.free_after_resident - 1,
                    ..request
                },
                workspace,
                Ok
            )
            .is_err()
        );
    }
    assert!(dense_prompt_bytes(&model, usize::MAX, 32, KvFormat::Bf16, direct_fp8).is_err());
    assert!(dense_prompt_bytes(&model, 32, 33, KvFormat::Bf16, direct_fp8).is_err());
    model.linear_format = LinearFormat::Bf16;
    assert_eq!(
        dense_prompt_bytes(&model, 16384, 8192, KvFormat::Bf16, direct_fp8)?,
        0
    );
    model.linear_format = LinearFormat::NvFp4;
    #[cfg(feature = "cuda")]
    {
        let fp8_invariant = prompt_direct_max_rows(
            &LinearFormat::fp8_block([128, 128], safetensors::Dtype::BF16)?,
            crate::backend::gpu::ops::blas::Blas::fp8_direct_rows(
                crate::plan::linear::MAX_SKINNY_ROWS,
            ),
            || anyhow::bail!("FP8 block format must not query the per-channel bound"),
            || anyhow::bail!("FP8 format must not query NVFP4 direct bound"),
        )?;
        assert_eq!(fp8_invariant, crate::plan::linear::MAX_SKINNY_ROWS);
        let fp8_channel = prompt_direct_max_rows(
            &LinearFormat::Fp8E4m3Channel,
            crate::backend::gpu::ops::blas::Blas::fp8_direct_rows(0),
            || Ok(128),
            || anyhow::bail!("FP8 format must not query NVFP4 direct bound"),
        )?;
        assert_eq!(fp8_channel, 128);
        let nvfp4_sm89 = prompt_direct_max_rows(
            &model.linear_format,
            crate::backend::gpu::ops::blas::Blas::fp8_direct_rows(0),
            || anyhow::bail!("NVFP4 format must not query the per-channel bound"),
            || Ok(384),
        )?;
        assert_eq!(nvfp4_sm89, 384);
    }
    for (chunk, direct, expected) in [
        (384, 384, 0),
        (512, 384, 335_544_320),
        (8192, 384, 335_544_320),
        (128, 147, 0),
        (256, 147, 335_544_320),
    ] {
        assert_eq!(
            dense_prompt_bytes(&model, 16384, chunk, KvFormat::Bf16, direct)?,
            expected
        );
    }
    let root = serde_json::from_str(include_str!("../../../tests/data/minicpm-config.json"))?;
    let mut moe = ModelSpec::minicpm(&root, &serde_json::json!({"eos_token_id":[248044,248046]}))?;
    moe.linear_format = LinearFormat::Fp8E4m3Channel;
    assert_eq!(
        dense_prompt_bytes(&moe, 16384, 8192, KvFormat::Bf16, direct_fp8)?,
        0
    );
    let gdn = moe.linear_format.for_mixer(moe.layers[0].mixer);
    let attention = moe.linear_format.for_mixer(moe.layers[3].mixer);
    for (rows, bucket, direct) in [(223, 256, 223), (294, 512, 294), (385, 512, 512)] {
        assert_eq!(
            quant_linear_rows(&gdn, rows, bucket, 1..=5, || Ok(384))?,
            bucket
        );
        assert_eq!(
            quant_linear_rows(&attention, rows, bucket, 1..=5, || Ok(384))?,
            direct
        );
    }
    // Per-channel FP8 keeps rows unbucketed up to direct_rows, including non-power-of-two bounds.
    for direct in [128usize, 150] {
        for rows in [1usize, 17, direct] {
            let bucketed = rows.next_power_of_two().min(256);
            assert_eq!(
                quant_linear_rows(&LinearFormat::Fp8E4m3Channel, rows, bucketed, 1..=5, || Ok(
                    direct
                ))?,
                rows
            );
        }
        let above = direct + 1;
        let bucketed = above.next_power_of_two().min(256);
        assert_eq!(
            quant_linear_rows(
                &LinearFormat::Fp8E4m3Channel,
                above,
                bucketed,
                1..=5,
                || Ok(direct),
            )?,
            bucketed
        );
    }
    assert_eq!(
        quant_linear_rows(
            &LinearFormat::NvFp4.for_mixer(moe.layers[0].mixer),
            140,
            256,
            1..=147,
            || anyhow::bail!("NVFP4 must not query per-channel direct bound")
        )?,
        140
    );
    assert_eq!(
        quant_linear_rows(&LinearFormat::Bf16, 140, 256, 1..=147, || anyhow::bail!(
            "BF16 must not query per-channel direct bound"
        ))?,
        256
    );
    Ok(())
}

#[test]
fn budget_bounds_and_override() {
    let plan = Plan::budget(33024, None, 160000, 160000, 64, 4, 0).unwrap();
    assert_eq!(plan.chunk, 32768);
    assert!(plan.chunk * plan.row_bytes + plan.reserve_bytes <= plan.free_bytes);
    assert!(Plan::budget(33024, Some(33025), 160000, 160000, 64, 4, 0).is_err());
    assert_eq!(
        Plan::budget(33024, Some(33024), 160000, 160000, 64, 4, 0)
            .unwrap()
            .chunk,
        33024
    );
    let exact = Plan::budget(16, Some(16), 72, 128, 1, 4, 0).unwrap();
    assert_eq!(exact.row_limit, 16);
    assert!(Plan::budget(16, Some(16), 71, 128, 1, 4, 0).is_err());
    assert_eq!(
        Plan::budget(32768, None, 20000, 160000, 64, 4, 0)
            .unwrap()
            .chunk,
        2048
    );
    assert_eq!(
        Plan::budget(17, None, 160000, 160000, 64, 4, 0)
            .unwrap()
            .chunk,
        17
    );
    assert!(Plan::budget(32768, None, 10000, 160000, 64, 4, 0).is_err());
}

#[test]
fn classic_fixed_budget_shrinks_automatic_chunk() -> Result<()> {
    let capacity = 131072usize;
    let total = 48usize << 30;
    let hidden = 7168usize;
    let qkv = hidden + 2 * 1024;
    let intermediate = 22016usize;
    let row_bytes = (4 * hidden + qkv + 3 * intermediate) * 2 + 4 + 56 * 4;
    let embedding = 166912 * hidden * 2;
    let fixed_weights = 2 * embedding + 2 * hidden + 52 * 2 * 2 * hidden;
    let kv = capacity * 52 * 1024 * 4;
    let fixed = fixed_weights + kv;
    let old = Plan::budget(capacity, None, total, total, 128, row_bytes, 0)?;
    assert_eq!(old.chunk, capacity);
    assert!(old.chunk * row_bytes + fixed > total - total / 16);
    let plan = Plan::new(WorkspaceRequest {
        capacity,
        requested: None,
        free_after_resident: total,
        total,
        alignment: 128,
        row_bytes,
        fixed_transient_bytes: fixed,
    })?;
    assert_eq!(plan.chunk, 65536);
    assert!(plan.chunk * row_bytes + fixed <= total - total / 16);
    assert!(
        Plan::budget(
            capacity,
            Some(capacity),
            total,
            total,
            128,
            row_bytes,
            fixed
        )
        .is_err()
    );
    let below_minimum = total - total / 16 - row_bytes + 1;
    assert!(Plan::budget(capacity, None, total, total, 128, row_bytes, below_minimum).is_err());
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn one_pool_slow_bound_pins_transformer_resident_with_zero_host_tier() -> Result<()> {
    let conditioner = vec![975_175_680usize; 50];
    let dit = vec![770_703_360usize; 50];
    let decoder = vec![134_217_728usize; 36];
    let stages = [
        DenseStage {
            load_scratch: 262_144_000,
            ..dense_stage(&conditioner)
        },
        DenseStage {
            visits: 8,
            load_scratch: 262_144_000,
            compute_floor: 770_703_360.0 / 2.84e9,
            ..dense_stage(&dit)
        },
        DenseStage {
            load_scratch: 16_777_216,
            ..dense_stage(&decoder)
        },
    ];
    let page = 2_097_152usize;
    let stage_room = 32_000_000_000usize;
    let readers = [
        101_464_726.0,
        1_236_831_323.0,
        1_305_233_525.0,
        1_315_979_612.0,
    ];
    let tier_counts = |plan: &DensePlacement| {
        let resident = plan.slots.iter().filter(|slot| slot.is_none()).count();
        let host = plan
            .slots
            .iter()
            .zip(&plan.host)
            .filter(|(slot, host)| slot.is_some() && **host)
            .count();
        let disk = plan
            .slots
            .iter()
            .zip(&plan.host)
            .filter(|(slot, host)| slot.is_some() && !**host)
            .count();
        (resident, host, disk)
    };
    let (slow, _) = try_price_reader_counts(
        false,
        stages,
        (stage_room, stage_room, page),
        StageRates {
            pcie: 19.0e9,
            disk: [readers[3], 0.87e9, 11.8e9],
            readers,
        },
        0.0,
        [8, 8],
        true,
    )?
    .context("one-pool slow bound placement missing")?;
    let (own, _) = try_price_reader_counts(
        false,
        stages,
        (stage_room, stage_room, page),
        StageRates {
            pcie: 19.0e9,
            disk: [readers[3], 4.90e9, 11.8e9],
            readers,
        },
        0.0,
        [8, 8],
        true,
    )?
    .context("one-pool own-rate placement missing")?;
    let pinned_cond = tier_counts(&slow.plans[0]);
    let pinned_dit = tier_counts(&slow.plans[1]);
    let own_cond = tier_counts(&own.plans[0]);
    let own_dit = tier_counts(&own.plans[1]);
    assert_eq!(
        (pinned_cond.1, pinned_dit.1, own_cond.1, own_dit.1),
        (0, 0, 0, 0)
    );
    assert!(
        pinned_dit.0 > pinned_cond.0,
        "slow bound: dit={pinned_dit:?} cond={pinned_cond:?}"
    );
    assert!(
        !(own_dit.0 > own_cond.0),
        "own-rate control must fail pinned direction: dit={own_dit:?} cond={own_cond:?}"
    );
    assert!(
        own_dit.2 > 0 && pinned_dit.0 > own_dit.0 && pinned_dit.2 < own_dit.2,
        "slow bound did not shift transformer off disk: pinned={pinned_dit:?} own={own_dit:?}"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn pooled_supply_prices_shared_reads_through_compute() -> Result<()> {
    let conditioner = [975_175_680; 50];
    let dit = [770_703_360; 50];
    let image = [33_593_344; 24];
    let video = [134_295_552; 36];
    let readers = [490_310_806., 1_687_262_394., 1_575_595_706., 1_392_433_049.];
    for (is_video, room, floor, expected) in [
        (false, 45_495_865_445, 0.122739689, [40, 16, 0]),
        (false, 42_435_899_923, 0.236476453, [34, 27, 0]),
        (true, 33_467_595_398, 2.556186428, [37, 49, 0]),
    ] {
        let (visits, workers, decoder, staging, scratch, disk, readers) = if is_video {
            (
                [1, 8, 14],
                8,
                &video[..],
                268_566_528,
                134_217_728,
                [2_100_677_669., 1_875_776_178., 17_098_639_067.],
                [467_114_706., 2_100_677_669., 2_037_521_849., 1_700_607_076.],
            )
        } else {
            (
                [3, 18, 3],
                2,
                &image[..],
                67_174_400,
                33_554_432,
                [readers[1], 2_041_349_634., 1_899_871_233.],
                readers,
            )
        };
        let mut costs = [0; 50];
        if is_video {
            costs[..9].copy_from_slice(&[90, 89, 88, 90, 90, 90, 89, 87, 2]);
        }
        let source = vec![staging; decoder.len()];
        let stages = [
            DenseStage {
                visits: visits[0],
                load_scratch: 262_144_000,
                in_place: true,
                ..dense_stage(&conditioner)
            },
            DenseStage {
                visits: visits[1],
                load_scratch: 308_281_344,
                in_place: true,
                compute_floor: floor,
                read_cost: &costs,
                ..dense_stage(&dit)
            },
            DenseStage {
                source: &source,
                visits: visits[2],
                load_scratch: scratch,
                device_staging: staging,
                resident_preload_bytes: 25_182_208,
                ..dense_stage(decoder)
            },
        ];
        let (priced, _) = try_price_reader_counts(
            false,
            stages,
            (room, room, 2_097_152),
            StageRates {
                pcie: if is_video { 83.6356e9 } else { 82.2272e9 },
                disk,
                readers,
            },
            if is_video { 0.000031714078125 } else { 0.0 },
            [workers; 2],
            true,
        )?
        .context("pooled supply placement missing")?;
        assert_eq!(
            priced
                .plans
                .each_ref()
                .map(|plan| plan.slots.iter().flatten().count()),
            expected
        );
        assert_eq!(priced.stage_workers, [2, workers, workers]);
        assert!(priced.keeps_preload_ring);
        assert!((priced.exposed_seconds.iter().sum::<f64>() - priced.seconds()).abs() < 1e-8);
    }
    let padded = DenseStage {
        source: &[3, 1, 2],
        in_place: true,
        ..dense_stage(&[8; 3])
    };
    let (_, plan) = padded.choices(usize::MAX, 1)?.remove(0);
    assert_eq!(padded.price(&plan, (2.0, 1.0), 1.0, 2), 5.0);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn price_reuses_one_read_buffer_per_spawned_supply_worker() -> Result<()> {
    let layers = [1000usize; 13];
    let stage = dense_stage(&layers);
    let (_, base) = stage.choices(usize::MAX, 1)?.remove(0);
    let plan = stage.pin_layers(&base, 8);
    assert_eq!(stage.price(&plan, (2.0, 1.0), 0.0, 1), 10_500.0);
    assert_eq!(stage.price(&plan, (2.0, 1.0), 0.0, 2), 8_000.0);
    assert_eq!(stage.price(&plan, (2.0, 1.0), 0.0, 4), 6_500.0);
    assert_eq!(stage.price(&plan, (2.0, 1.0), 0.0, 8), 6_500.0);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn dense_stage_keeps_highest_cost_layers_resident_and_spreads_ties() -> Result<()> {
    let layers = [770_703_360usize; 50];
    let mut costs = [0u32; 50];
    for (layer, score) in [
        (30, 20),
        (19, 18),
        (40, 14),
        (16, 8),
        (39, 8),
        (4, 2),
        (7, 2),
    ] {
        costs[layer] = score;
    }
    let ranked = DenseStage {
        read_cost: &costs,
        ..dense_stage(&layers)
    };
    let even = dense_stage(&layers);
    let residents = |plan: &DensePlacement| -> Vec<usize> {
        plan.slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.is_none().then_some(i))
            .collect()
    };
    let page = 2 << 20;
    let pick = |stage: DenseStage<'_>, count: usize| -> Result<DensePlacement> {
        let choices = stage.choices(usize::MAX, page)?;
        Ok(choices[count].1.clone())
    };
    // Equal costs keep today's exact even spread.
    assert_eq!(residents(&pick(even, 2)?), vec![0, 25]);
    assert_eq!(residents(&pick(ranked, 2)?), vec![19, 30]);
    assert_eq!(residents(&pick(ranked, 3)?), vec![19, 30, 40]);
    // Tied cost 8 between layers 16 and 39 keeps 16 resident and streams 39.
    assert_eq!(residents(&pick(ranked, 4)?), vec![16, 19, 30, 40]);
    // Host pinning picks highest-cost streamed layers first.
    let base = pick(ranked, 0)?;
    let pinned_two = ranked.pin_layers(&base, 2);
    let pinned_ids: Vec<usize> = pinned_two
        .host
        .iter()
        .enumerate()
        .filter_map(|(i, &h)| h.then_some(i))
        .collect();
    assert_eq!(pinned_ids, vec![19, 30]);
    let pinned_three = ranked.pin_layers(&base, 3);
    assert!(pinned_three.host[40]);
    // Nonzero equal scores over mixed sizes match empty scores across all counts and host masks.
    let mixed = [
        400_000_000usize,
        600_000_000,
        400_000_000,
        800_000_000,
        600_000_000,
        400_000_000,
        800_000_000,
        600_000_000,
    ];
    let uniform_cost = [5u32; 8];
    let mixed_empty = dense_stage(&mixed);
    let mixed_equal = DenseStage {
        read_cost: &uniform_cost,
        ..dense_stage(&mixed)
    };
    let empty_choices = mixed_empty.choices(usize::MAX, page)?;
    let equal_choices = mixed_equal.choices(usize::MAX, page)?;
    assert_eq!(empty_choices.len(), equal_choices.len());
    for (a, b) in empty_choices.iter().zip(&equal_choices) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1.slots, b.1.slots);
        assert_eq!(a.1.host, b.1.host);
    }
    for k in 0..=mixed.len() {
        let base_e = &empty_choices[0].1;
        let base_q = &equal_choices[0].1;
        assert_eq!(
            mixed_empty.pin_layers(base_e, k).host,
            mixed_equal.pin_layers(base_q, k).host
        );
    }
    Ok(())
}

mod admission;
