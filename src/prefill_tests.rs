#[test]
fn kv_capacity_takes_only_what_the_weight_placement_leaves() -> anyhow::Result<()> {
    use super::{DensePlacement, KvDemand, kv_capacity};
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
fn resident_stage_rates_select_different_decoder_tiers() -> anyhow::Result<()> {
    use super::{DenseStage, price_dense_stages};
    let conditioner = [1200; 4];
    let dit = [800; 5];
    let decoder = [500; 4];
    let stages = [
        DenseStage {
            device: &conditioner,
            source: &conditioner,
            visits: 1,
            load_scratch: 1000,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        },
        DenseStage {
            device: &dit,
            source: &dit,
            visits: 6,
            load_scratch: 600,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        },
        DenseStage {
            device: &decoder,
            source: &decoder,
            visits: 1,
            load_scratch: 400,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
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
    let streamed = DenseStage {
        device: &layer_bytes,
        source: &layer_bytes,
        visits: 1,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
    };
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
    let small = DenseStage {
        device: &[8],
        source: &[8],
        ..streamed
    };
    let casting = DenseStage {
        device: &[80; 6],
        source: &[160; 6],
        device_staging: 160,
        ..streamed
    };
    let stages = [small, small, casting];
    assert!(price_dense_stages(stages, (344, 319, 4), (100.0, 1.0), 2).is_err());
    let converted = price_dense_stages(stages, (344, 320, 4), (100.0, 1.0), 2)?;
    assert_eq!(converted.device_bytes, [8, 8, 328]);
    assert_eq!(converted.plans[2].slot_bytes, 80);
    assert_eq!(converted.plans[2].disk_bytes, 960);
    // A pin that leaves the modelled time unchanged and holds less host memory stays a
    // choice: the all-host plan fits at 3000 host bytes and nowhere below.
    let three = DenseStage {
        device: &[1000; 3],
        source: &[1000; 3],
        visits: 1,
        load_scratch: 100,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
    };
    let stages = [three, small, small];
    let equal = price_dense_stages(stages, (2021, 3000, 1), (1.0, 100.0), 4)?;
    assert_eq!(equal.plans[0].host_bytes, 3000);
    assert_eq!(equal.plans[0].disk_bytes, 0);
    assert!(
        price_dense_stages(stages, (2021, 2999, 1), (1.0, 100.0), 4).is_err(),
        "a host limit below the all-host plan placed a stage"
    );
    // A tie goes to the plan that pins the most: beside two one-byte resident stages the
    // disk-only plan holds 3300 host bytes and fits as well.
    let tiny = DenseStage {
        device: &[1],
        source: &[1],
        visits: 1,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
    };
    let stages = [three, tiny, tiny];
    let tied = price_dense_stages(stages, (2021, 3300, 1), (1.0, 100.0), 4)?;
    assert_eq!(
        (tied.plans[0].host_bytes, tied.plans[0].disk_bytes),
        (3000, 0)
    );
    // Each pinned layer needs a device mapping page. At device limit 2004 the two slots
    // (2002 bytes) and the two resident bytes leave none, so the disk-only plan is the one
    // that fits, in 3300 host bytes exactly; one byte less places no stage.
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
/// One pool of host and device: no stage pins a layer, each supply's reserve, the pinned-page
/// metadata of its ring and the decoder's preload ring are held out of the device limit, and the
/// device tiers take what is left.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn one_pool_pricing_pins_no_layer_and_holds_the_reserves_out_of_the_device_limit()
-> anyhow::Result<()> {
    use super::{DenseStage, try_price_dense_stages};
    let layer_bytes = [8; 4];
    let streamed = DenseStage {
        device: &layer_bytes,
        source: &layer_bytes,
        visits: 1,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
    };
    let price = |stages, device_limit, one_pool| {
        try_price_dense_stages(
            stages,
            (device_limit, 150, 4),
            (100.0, 1.0),
            0.0,
            [2; 3],
            one_pool,
        )
    };
    // Two pools: two slots and their mapping page a stage take the 72 B, the three reserves
    // of 16 B the host's 150 B.
    let two = price([streamed; 3], 72, false)?.expect("two pools place the stages in 72 B");
    assert_eq!(two.device_bytes, [24; 3]);
    assert!(two.plans.iter().all(|plan| plan.slot_bytes == 8));
    // One pool: a streaming stage holds two slots, its two readers' reserve of 16 B and the
    // 32 B of metadata of that 16 B ring, 72 B; a resident stage 32 B. 72 B hold nothing, 95 B
    // hold nothing and 96 B hold every layer resident.
    assert!(price([streamed; 3], 72, true)?.is_none());
    assert!(price([streamed; 3], 95, true)?.is_none());
    let resident = price([streamed; 3], 96, true)?.expect("one pool places the stages in 96 B");
    assert_eq!(resident.device_bytes, [32; 3]);
    assert!(
        resident
            .plans
            .iter()
            .all(|plan| plan.slot_bytes == 0 && plan.resident_bytes == 32)
    );
    // A fifty-layer stage beside two four-layer stages: when every layer of the wide stage streams,
    // its two slots, its two readers' reserve of 16 B and the 32 B of metadata of its ring hold
    // 72 B and the others 32 B resident each, so 135 B hold nothing and 136 B hold that placement
    // with no layer pinned. Without the metadata 104 B would hold it.
    let wide_bytes = [8; 50];
    let wide = DenseStage {
        device: &wide_bytes,
        source: &wide_bytes,
        ..streamed
    };
    let stages = [wide, streamed, streamed];
    assert!(price(stages, 135, true)?.is_none());
    let streamed_wide = price(stages, 136, true)?.expect("one pool places the stages in 136 B");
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
    let all = price(stages, 464, true)?.expect("one pool holds every layer resident in 464 B");
    assert_eq!(all.device_bytes, [400, 32, 32]);
    // The decoder's preload ring is held out of the same bytes. With a resident decoder (32 B) the
    // 136 B placement has no room for 24 B of ring up to 143 B and 135 B hold nothing; from 144 B
    // to 159 B the decoder streams every layer and needs no ring (80 B of tiers, 32 B of reserves
    // and one 32 B of metadata for 48 B of rings together); from 160 B it stays resident beside
    // its ring.
    let ring = DenseStage {
        resident_preload_bytes: 24,
        ..streamed
    };
    let stages = [wide, streamed, ring];
    assert!(price(stages, 135, true)?.is_none());
    for limit in [136, 143] {
        let dropped = price(stages, limit, true)?.expect("the stages fit without the ring");
        assert!(!dropped.keeps_preload_ring);
        assert_eq!(dropped.plans[2].resident_bytes, 32);
    }
    for limit in [144, 159] {
        let streamed_decoder =
            price(stages, limit, true)?.expect("the decoder streams and needs no ring");
        assert!(streamed_decoder.keeps_preload_ring);
        assert_eq!(streamed_decoder.plans[2].resident_bytes, 0);
    }
    let kept = price(stages, 160, true)?.expect("the decoder keeps its ring in 160 B");
    assert!(kept.keeps_preload_ring);
    assert_eq!(kept.plans[2].resident_bytes, 32);
    Ok(())
}

/// The floors a resident session's workspaces are chosen within on one pool, the stage floors
/// and the pooled tiers, leave the pricer its least placement, and one byte below that placement
/// nothing fits.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn one_pool_workspace_floors_leave_the_pricer_a_placement() -> anyhow::Result<()> {
    use super::{
        DenseStage, READER_COUNTS, pooled_supply_reserve, stage_floors, supply_mapping_bytes,
        try_price_dense_stages,
    };
    let layer_bytes = [8; 50];
    let first = DenseStage {
        device: &layer_bytes,
        source: &layer_bytes,
        visits: 1,
        load_scratch: 6,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
    };
    let second = DenseStage {
        load_scratch: 0,
        device_staging: 12,
        ..first
    };
    let third = DenseStage {
        load_scratch: 4,
        ..first
    };
    let stages = [first, second, third];
    let other_workers = [3, 1];
    let workers = [READER_COUNTS[0], 3, 1];
    let page = 4;
    // The pooled tier of each stage: its whole supply at the reader count the floor takes, the
    // first stage at one reader (14 B and 32 B of metadata), the second at three (three of 12 B:
    // its staging of 12 B is above its 8 B slot) and the third at one (12 B), each with 32 B.
    let pooled = pooled_supply_reserve(stages, (other_workers, page))?;
    assert_eq!(pooled, (14 + 32) + (36 + 32) + (12 + 32));
    // Eight, three and one mapped slots of 4 B; two slots and their mapping page a stage, and
    // the second stage's staging of 12 B.
    let mapping = supply_mapping_bytes(stages, other_workers, page)?;
    assert_eq!(mapping, 48);
    let tiers = stage_floors(stages, (0, mapping, page))?;
    assert_eq!(tiers, 24 + 36 + 24 + 48);
    let price = |limit| {
        try_price_dense_stages(
            stages,
            (limit, limit, page),
            (100.0, 1.0),
            0.0,
            workers,
            true,
        )
    };
    // The least placement holds 84 B of tiers, reserves of 14, 36 and 12 B and one 32 B of
    // metadata for its 52 B of rings together. A resident layer costs 8 B more and frees no
    // reserve byte while 49 layers still stream.
    let least = 24 + 36 + 24 + 14 + 36 + 12 + 32;
    assert!(price(least - 1)?.is_none());
    let placed = price(least)?.expect("one pool places the stages in the least bytes");
    assert_eq!(placed.device_bytes, [24, 36, 24]);
    assert!(
        placed
            .plans
            .iter()
            .all(|plan| plan.slot_bytes == 8 && plan.resident_bytes == 0)
    );
    // The floors less the mapping pages hold that placement: a workspace chosen within the floors
    // leaves the pricer its supplies.
    assert!(price(tiers + pooled - mapping)?.is_some());
    // A stage whose two resident layers (16 B) hold less than its streaming supply floors nothing
    // beyond its tier, including when it carries an optional decoder preload ring.
    let narrow = DenseStage {
        device: &[8; 2],
        source: &[8; 2],
        ..first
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
    let stages = [narrow, second, third];
    let pooled = pooled_supply_reserve(stages, (other_workers, page))?;
    assert_eq!(pooled, (36 + 32) + (12 + 32));
    // With that stage first the pricer keeps its layers resident and streams the other two stages.
    let price_narrow = |limit| {
        try_price_dense_stages(
            stages,
            (limit, limit, page),
            (100.0, 1.0),
            0.0,
            workers,
            true,
        )
    };
    let least = 16 + 36 + 24 + 36 + 12 + 32;
    assert!(price_narrow(least - 1)?.is_none());
    let placed = price_narrow(least)?.expect("one pool places the narrow stage resident");
    assert_eq!(placed.device_bytes, [16, 36, 24]);
    assert_eq!(placed.plans[0].resident_bytes, 16);
    assert!(price_narrow(16 + 36 + 24 + pooled)?.is_some());
    Ok(())
}

/// On one pool the optional decoder preload ring is omitted from the workspace floor: when the
/// decoder's resident footprint is below its streaming supply, the floor holds zero preload bytes
/// and still leaves the pricer a legal no-preload placement (`keeps_preload_ring = false`).
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn one_pool_workspace_floors_omit_the_optional_preload_ring() -> anyhow::Result<()> {
    use super::{
        DenseStage, READER_COUNTS, pooled_supply_reserve, stage_floors, supply_mapping_bytes,
        try_price_dense_stages,
    };
    let layer_bytes = [8; 50];
    let first = DenseStage {
        device: &layer_bytes,
        source: &layer_bytes,
        visits: 1,
        load_scratch: 6,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
    };
    let second = DenseStage {
        load_scratch: 0,
        device_staging: 12,
        ..first
    };
    // Two 8 B layers fit resident in 16 B, below the 88 B streamed cost (24 B slots + 32 B reserve
    // + 32 B metadata). Its 40 B preload ring is optional and excluded from the mandatory floor.
    let decoder = DenseStage {
        device: &[8; 2],
        source: &[8; 2],
        load_scratch: 24,
        resident_preload_bytes: 40,
        ..first
    };
    let stages = [first, second, decoder];
    let other_workers = [3, 1];
    let workers = [READER_COUNTS[0], 3, 1];
    let page = 4;
    assert_eq!(decoder.pooled_tier((1, page))?, 0);
    let pooled = pooled_supply_reserve(stages, (other_workers, page))?;
    assert_eq!(pooled, (14 + 32) + (36 + 32));
    let mapping = supply_mapping_bytes(stages, other_workers, page)?;
    assert_eq!(mapping, 48);
    let tiers = stage_floors(stages, (0, mapping, page))?;
    assert_eq!(tiers, 24 + 36 + 16 + 48);
    let price = |limit| {
        try_price_dense_stages(
            stages,
            (limit, limit, page),
            (100.0, 1.0),
            0.0,
            workers,
            true,
        )
    };
    // Least placement without the preload ring: 76 B tiers + 50 B reserves + 32 B metadata = 158 B.
    let least = 24 + 36 + 16 + 14 + 36 + 32;
    assert!(price(least - 1)?.is_none());
    let placed = price(least)?.expect("one pool places the decoder resident without its ring");
    assert_eq!(placed.device_bytes, [24, 36, 16]);
    assert_eq!(placed.plans[2].resident_bytes, 16);
    assert!(!placed.keeps_preload_ring);
    // At the exact workspace floor less mapping (190 B), the no-preload placement fits while a
    // floor charging the 40 B preload ring would require 230 B and reject the session.
    let floor_budget = tiers + pooled - mapping;
    assert_eq!(floor_budget, 190);
    let at_floor = price(floor_budget)?.expect("the no-preload floor leaves a legal placement");
    assert_eq!(at_floor.plans[2].resident_bytes, 16);
    assert!(!at_floor.keeps_preload_ring);
    let with_ring = price(least + 40)?.expect("adding the 40 B preload ring restores it");
    assert!(with_ring.keeps_preload_ring);
    // Recorded MiniMax-H3-Image decoder geometry on GB10 (24 layers, 8 readers, 2 MiB page):
    // resident 855,638,016 B beats streamed 954,732,544 B; omitting the 25,182,208 B preload ring
    // gives 710,934,528 B above the 144,703,488 B tier instead of 736,116,736 B.
    let h3_dec_dev = [33_593_344usize; 24];
    let h3_dec_src = [67_174_400usize; 24];
    let h3_decoder = DenseStage {
        device: &h3_dec_dev,
        source: &h3_dec_src,
        visits: 1,
        load_scratch: 33_554_432,
        device_staging: 67_174_400,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 25_182_208,
        compute_floor: 0.0,
    };
    assert_eq!(h3_decoder.pooled_tier((8, 2_097_152))?, 710_934_528);
    Ok(())
}

/// The A100 t2i DiT stage (50 layers of 770,703,360 B, 6 visits, 12,320,461,881 B/s link, 15.6 ms a
/// layer) at the limit of 40 resident layers and 2 slots: the 10 streamed layers are every 5th
/// (4, 9, ..., 49), which waits 0.000928 s over the visits; the same 10 at the tail (the old
/// suffix order) waits 2.2538 s, as the profiled steps did.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn resident_stage_interleaves_equal_streamed_layers() -> anyhow::Result<()> {
    use super::{DensePlacement, DenseStage};
    let layers = [770_703_360usize; 50];
    let stage = DenseStage {
        device: &layers,
        source: &layers,
        visits: 6,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0156,
    };
    let page = 2_097_152;
    let charged = 770_703_360usize.div_ceil(page) * page;
    let limit = 40 * charged + 2 * (charged + page);
    let (_, mut plan) = stage
        .choices(limit, page)?
        .into_iter()
        .find(|(_, plan)| plan.resident_bytes == 40 * 770_703_360)
        .expect("a 40-resident placement");
    let streamed: Vec<usize> = (0..50).filter(|&i| plan.slots[i].is_some()).collect();
    assert_eq!(streamed, (0..10).map(|j| 5 * j + 4).collect::<Vec<_>>());
    for &i in &streamed {
        plan.host[i] = true;
    }
    let rates = (12_320_461_881.227_264, 1.0);
    let spread = stage.price(&plan, rates, 0.0156);
    let mut tail = DensePlacement {
        slots: vec![None; 50],
        host: vec![false; 50],
        ..plan.clone()
    };
    for (k, i) in (40..50).enumerate() {
        tail.slots[i] = Some(k % 2);
        tail.host[i] = true;
    }
    let suffix = stage.price(&tail, rates, 0.0156);
    assert!(
        (spread - 9.284_742_551_689_54e-4).abs() < 1e-9,
        "spread waits {spread}"
    );
    assert!(
        (suffix - 2.253_827_794_041_356).abs() < 1e-9,
        "tail waits {suffix}"
    );
    Ok(())
}

/// 31 of 50 equal host layers streamed (more than half) with 0.1 s of compute a layer, above the
/// 0.0626 s upload: the spread keeps layer 0 resident and every upload hides behind compute;
/// the rule that streams layer 0 waits one upload a visit.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn spread_keeps_layer_zero_resident_when_most_layers_stream() -> anyhow::Result<()> {
    use super::{DensePlacement, DenseStage, spread_streamed};
    let bytes = 770_703_360usize;
    let layers = [bytes; 50];
    let stage = DenseStage {
        device: &layers,
        source: &layers,
        visits: 6,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.1,
    };
    let placed = |streamed: &[usize]| {
        let mut plan = DensePlacement::new(&layers, None, 52 * bytes, 0)?;
        plan.slots = vec![None; 50];
        plan.host = vec![false; 50];
        for (k, &i) in streamed.iter().enumerate() {
            plan.slots[i] = Some(k % 2);
            plan.host[i] = true;
        }
        anyhow::Ok(plan)
    };
    let spread = spread_streamed(&layers, &(19..50).collect::<Vec<_>>());
    assert_eq!((spread[0], spread[30]), (1, 49));
    let layer_zero: Vec<usize> = (0..31).map(|j| (j + 1) * 50 / 31 - 1).collect();
    assert_eq!(layer_zero[0], 0);
    let rates = (12_320_461_881.227_264, 1.0);
    let kept = stage.price(&placed(&spread)?, rates, 0.1);
    let streamed_zero = stage.price(&placed(&layer_zero)?, rates, 0.1);
    let upload = bytes as f64 / rates.0;
    assert!(kept < 1e-9, "spread waits {kept}");
    assert!(
        (streamed_zero - 6.0 * upload).abs() < 1e-9,
        "layer 0 streamed waits {streamed_zero}"
    );
    Ok(())
}

/// The same A100 t2i layers through the one-shot placement (`with_allocations`, room for 40
/// resident layers and 2 slots, host room for the 10 streamed): the streamed layers are every 5th
/// (4, 9, ..., 49), all on the host, with the stage's spread wait of 0.000928 s; device, host and
/// slot bytes are those of the tail placement.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn one_shot_placement_interleaves_equal_streamed_layers() -> anyhow::Result<()> {
    use super::{DensePlacement, DenseStage};
    let layers = [770_703_360usize; 50];
    let plan = DensePlacement::with_allocations(
        &layers,
        &layers,
        None,
        42 * 770_703_360,
        10 * 770_703_360,
        0,
        2,
    )?;
    let streamed: Vec<usize> = (0..50).filter(|&i| plan.slots[i].is_some()).collect();
    assert_eq!(streamed, (0..10).map(|j| 5 * j + 4).collect::<Vec<_>>());
    assert!(streamed.iter().all(|&i| plan.host[i]));
    assert_eq!(
        (
            plan.resident_bytes,
            plan.host_bytes,
            plan.slot_bytes,
            plan.disk_bytes
        ),
        (40 * 770_703_360, 10 * 770_703_360, 770_703_360, 0)
    );
    let stage = DenseStage {
        device: &layers,
        source: &layers,
        visits: 6,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0156,
    };
    let wait = stage.price(&plan, (12_320_461_881.227_264, 1.0), 0.0156);
    assert!(
        (wait - 9.284_742_551_689_54e-4).abs() < 1e-9,
        "one-shot waits {wait}"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn a_stage_is_priced_by_its_own_read_rate() -> anyhow::Result<()> {
    use super::{DenseStage, StageRates, price_dense_stages};
    // Three streamed stages of three 1000 B layers, device room for their two slots each
    // (6006 B) and host bytes for their supplies alone (3 x 1000 B), so every layer is read.
    let stage = DenseStage {
        device: &[1000; 3],
        source: &[1000; 3],
        visits: 1,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
    };
    let stages = [stage; 3];
    let fills = |rates: StageRates| {
        let priced = price_dense_stages(stages, (6100, 3000, 1), rates, 1)?;
        assert!(
            priced
                .plans
                .iter()
                .all(|plan| plan.disk_bytes == 3000 && plan.host_bytes == 0),
            "every layer stays on disk"
        );
        Ok::<_, anyhow::Error>(priced.fill_seconds)
    };
    // 3000 B at 1000 B/s is 3 s in every stage.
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
fn every_stage_holds_the_reserve_of_its_own_reader_count() -> anyhow::Result<()> {
    use super::{DenseStage, try_price_dense_stages};
    // Three streamed stages of three 1000 B layers beside a 100 B load scratch: a reader
    // holds 1100 B, at most three a stage. The device holds their slots alone, so no layer
    // is pinned; 7700 host bytes hold one reader of one stage and three of the other two.
    let stage = DenseStage {
        device: &[1000; 3],
        source: &[1000; 3],
        visits: 1,
        load_scratch: 100,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
    };
    let stages = [stage; 3];
    let price = |stage_workers: [usize; 3]| {
        try_price_dense_stages(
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
    for counts in [[4; 3], [2, 4, 4], [4, 2, 4], [4, 4, 2]] {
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
fn the_least_priced_reader_count_wins_and_one_within_the_margin_takes_fewer_readers()
-> anyhow::Result<()> {
    use super::{DenseStage, READER_COUNTS, StageRates, try_price_reader_counts};
    // A streamed stage of three 1000 B layers before two resident one-byte stages: its
    // layers are read one after another, 3 s at 1000 B a second, and a reader holds 1000 B.
    let first = DenseStage {
        device: &[1000; 3],
        source: &[1000; 3],
        visits: 1,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
    };
    let resident = DenseStage {
        device: &[1],
        source: &[1],
        ..first
    };
    let stages = [first, resident, resident];
    let price = |host: usize, readers: [f64; 4]| {
        try_price_reader_counts(
            stages,
            (2004, host, 1),
            StageRates {
                pcie: 1e12,
                disk: [0.0, 1e9, 1e9],
                readers,
            },
            0.0,
            [4, 4],
            false,
        )
    };
    let seconds = |prices: &[super::ReaderPrice; 4]| {
        prices
            .iter()
            .map(|price| price.seconds.map(|seconds| (seconds * 1e6).round() / 1e6))
            .collect::<Vec<_>>()
    };
    assert_eq!(READER_COUNTS, [1, 2, 4, 8]);
    // Equal rates: every count prices the same and the fewest readers win.
    let (priced, prices) = price(3000, [1000.0; 4])?.expect("three readers fit 3000 B");
    assert_eq!(priced.stage_workers, [1, 4, 4]);
    assert_eq!(prices.map(|price| price.workers), [1, 2, 4, 8]);
    assert_eq!(seconds(&prices), [Some(3.0); 4]);
    // One reader at half the rate prices twice the least, outside the margin.
    let (priced, prices) =
        price(3000, [500.0, 1000.0, 1000.0, 1000.0])?.expect("three readers fit 3000 B");
    assert_eq!(priced.stage_workers, [2, 4, 4]);
    assert_eq!(
        seconds(&prices),
        [Some(6.0), Some(3.0), Some(3.0), Some(3.0)]
    );
    // One reader 4 percent above the least lies inside the 5 percent margin.
    let (priced, prices) =
        price(3000, [960.0, 1000.0, 1000.0, 1000.0])?.expect("three readers fit 3000 B");
    assert_eq!(priced.stage_workers, [1, 4, 4]);
    assert_eq!(
        seconds(&prices),
        [Some(3.125), Some(3.0), Some(3.0), Some(3.0)]
    );
    // One reader 6.4 percent above the least lies outside it.
    let (priced, prices) =
        price(3000, [940.0, 1000.0, 1000.0, 1000.0])?.expect("three readers fit 3000 B");
    assert_eq!(priced.stage_workers, [2, 4, 4]);
    assert_eq!(
        seconds(&prices),
        [Some(3.191489), Some(3.0), Some(3.0), Some(3.0)]
    );
    // Host bytes for one reader alone: one count fits. None at all: no placement.
    let (priced, prices) = price(1000, [1000.0; 4])?.expect("one reader fits 1000 B");
    assert_eq!(priced.stage_workers, [1, 4, 4]);
    assert_eq!(seconds(&prices), [Some(3.0), None, None, None]);
    assert!(price(999, [1000.0; 4])?.is_none());
    // The decoder's preload ring, 1500 B beside a resident 1000 B decoder layer, with the
    // first stage of four layers and 3000 host bytes. At one reader the stage holds 1000 B
    // and the ring fits beside its four layers read at 500 B a second (8 s). At two readers
    // the ring has no room beside the 2000 B reserve: the plan pins one layer, 3000 B, and
    // takes 3 s. At four and at eight readers nothing fits. The count that keeps the ring
    // comes before the cheaper one.
    let first = DenseStage {
        device: &[1000; 4],
        source: &[1000; 4],
        ..first
    };
    let stages = [
        first,
        resident,
        DenseStage {
            device: &[1000],
            source: &[1000],
            resident_preload_bytes: 1500,
            ..first
        },
    ];
    let (priced, prices) = try_price_reader_counts(
        stages,
        (3005, 3000, 1),
        StageRates {
            pcie: 1e12,
            disk: [0.0, 1e9, 1e9],
            readers: [500.0, 1000.0, 1000.0, 1000.0],
        },
        0.0,
        [4, 4],
        false,
    )?
    .expect("one reader keeps the ring");
    assert_eq!(priced.stage_workers, [1, 4, 4]);
    assert!(priced.keeps_preload_ring);
    assert_eq!(seconds(&prices), [Some(8.0), Some(3.0), None, None]);
    // The second and the third stage run at their own counts.
    let (priced, _) = try_price_reader_counts(
        stages,
        (3005, 3000, 1),
        StageRates {
            pcie: 1e12,
            disk: [0.0, 1e9, 1e9],
            readers: [500.0, 1000.0, 1000.0, 1000.0],
        },
        0.0,
        [2, 1],
        false,
    )?
    .expect("a placement fits at two and one reader");
    assert_eq!(priced.stage_workers[1..], [2, 1]);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn the_supplies_mapping_pages_fit_the_recorded_edit_plan_at_every_decoder_count()
-> anyhow::Result<()> {
    use super::{
        DenseStage, PricedDense, StageRates, supply_mapping_bytes, try_price_reader_counts,
    };
    use anyhow::Context;
    // The recorded inputs of a resident image edit session (MiniMax-H3-Image, a 2048 x 2048
    // canvas, one reference image): its stages, its limits and its transfer rates.
    let conditioner = [975_175_680; 50];
    let transformer = [770_703_360; 50];
    let transformer_fill = [308_281_344; 50];
    let decoder = [33_593_344; 24];
    let decoder_source = [67_174_400; 24];
    let stages = [
        DenseStage {
            device: &conditioner,
            source: &conditioner,
            visits: 1,
            load_scratch: 262_144_000,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        },
        DenseStage {
            device: &transformer,
            source: &transformer,
            visits: 6,
            load_scratch: 308_281_344,
            device_staging: 0,
            fill_largest: &transformer_fill,
            fill_workers: 8,
            resident_preload_bytes: 0,
            compute_floor: 0.008_713_199_590_558_766,
        },
        DenseStage {
            device: &decoder,
            source: &decoder_source,
            visits: 1,
            load_scratch: 33_554_432,
            device_staging: 67_174_400,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 37_773_312,
            compute_floor: 0.0,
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
    // The device bytes a plan takes: what it charges, which holds a mapping page a pinned
    // layer, and a mapping page a host slot of each supply, one a reader over the disk
    // layers the plan leaves the supply.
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
    // Without the held pages the plan at two decoder readers is the one the recorded session
    // failed to open: its charged bytes leave 2,695,168 B of the limit and the mapping pages
    // of its supplies take nine pages more.
    let (priced, _) = try_price_reader_counts(stages, limits, rates, 0.0, [8, 2], false)?
        .context("the recorded placement fits without the held pages")?;
    assert_eq!(
        priced.device_bytes,
        [13_723_762_688, 1_547_698_176, 855_638_016]
    );
    assert_eq!(need(&priced), 16_145_973_248);
    Ok(())
}

/// The floors a resident session chooses its workspaces within carry the supplies' mapping
/// pages over its base and the stages' tier floors.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn the_stage_floors_hold_the_supplies_mapping_pages() -> anyhow::Result<()> {
    use super::{DenseStage, stage_floors};
    let tensors = [1200; 4];
    fn stage<'a>(device: &'a [usize], source: &'a [usize]) -> DenseStage<'a> {
        DenseStage {
            device,
            source,
            visits: 1,
            load_scratch: 300,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        }
    }
    let stages = [
        stage(&tensors, &tensors),
        stage(&tensors, &tensors),
        stage(&tensors, &tensors),
    ];
    let page = 4096;
    let tier_floors = stages
        .iter()
        .map(|stage| stage.minimum_device_bytes(page))
        .collect::<anyhow::Result<Vec<_>>>()?
        .into_iter()
        .sum::<usize>();
    let bare = stage_floors(stages, (70, 0, page))?;
    assert_eq!(bare, 70 + tier_floors, "the floors without mapping pages");
    assert_eq!(
        stage_floors(stages, (70, 18 * page, page))?,
        bare + 18 * page,
        "the floors drop the supplies' mapping pages"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn ring_worker_reserve_prices_the_spawned_slots_at_production_shapes() -> anyhow::Result<()> {
    use super::{DensePlacement, DenseStage, PricedDense, price_dense_stages};
    use anyhow::ensure;
    // Cold text-to-image shapes: conditioner and DiT dense stages of 50 layers averaging
    // 505,054,494 B, decoder 393 tensors averaging 4,110,337 B with 1,615,562,080 B F32
    // staging, largest dense tensor 262,144,000 B, device budget 23,183,563,776 B; pinned
    // H2D 19.9 GB/s, disk 2.0 GB/s.
    let conditioner = vec![505_054_494; 50];
    let dit = vec![505_054_494; 50];
    let decoder = vec![4_110_337; 393];
    let stages = |dit_visits: usize, dit_floor: f64| {
        [
            DenseStage {
                device: &conditioner,
                source: &conditioner,
                visits: 1,
                load_scratch: 262_144_000,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
            DenseStage {
                device: &dit,
                source: &dit,
                visits: dit_visits,
                load_scratch: 262_144_000,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: dit_floor,
            },
            DenseStage {
                device: &decoder,
                source: &decoder,
                visits: 1,
                load_scratch: 16_777_216,
                device_staging: 1_615_562_080,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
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
    // Host bytes the supplies of a plan hold: min(workers, the stage's disk layers) slots,
    // each with one largest-tensor bounce buffer.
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
    // A pin that leaves the modelled time unchanged and holds less host memory stays a
    // choice. At 31,313,378,628 B of host budget every streamed layer is on the host tier,
    // the conditioner's 50 and the DiT's 12 beside 38 resident DiT layers, and no supply
    // spawns; one byte less leaves disk layers in the conditioner.
    let whole = place(31_313_378_628, 8)?;
    ensure!(
        shape(&whole) == [(50, 0), (12, 0), (0, 0)]
            && host_bytes(&whole) == 31_313_378_628
            && charge(&whole, 8) == 0
            && whole.plans[2].slot_bytes == 0,
        "the all-host plan at its own size: {:?} host={} charge={}",
        shape(&whole),
        host_bytes(&whole),
        charge(&whole, 8)
    );
    let below = place(31_313_378_627, 2)?;
    ensure!(
        disk_layers(&below.plans[0]) > 0 && host_bytes(&below) < 31_313_378_628,
        "one byte below the all-host plan keeps every streamed layer on the host tier: {:?}",
        shape(&below)
    );
    // 28 GiB of host budget leave the conditioner 6, 9 and 15 disk layers at 2, 4 and 8
    // workers; the DiT keeps 12 host layers and the decoder stays resident.
    for (workers, disk, host, reserve) in [
        (2usize, 6usize, 28_283_051_664usize, 1_534_396_988usize),
        (4, 9, 26_767_888_182, 3_068_793_976),
        (8, 15, 23_737_561_218, 6_137_587_952),
    ] {
        let priced = place(28usize << 30, workers)?;
        ensure!(
            shape(&priced) == [(50 - disk, disk), (12, 0), (0, 0)]
                && charge(&priced, workers) == reserve
                && host_bytes(&priced) == host,
            "workers {workers}: {:?} charge={} host={}",
            shape(&priced),
            charge(&priced, workers),
            host_bytes(&priced)
        );
        // The charge is what the plan's supply holds: a host budget of that charge and
        // the plan's own host tiers places the same tiers.
        let exact = place(reserve + host, workers)?;
        ensure!(
            shape(&exact) == shape(&priced) && host_bytes(&exact) == host,
            "workers {workers}: the plan's charge does not place its host tiers: {:?} host={}",
            shape(&exact),
            host_bytes(&exact)
        );
        // One scratch per streamed stage is below that charge and places fewer host tiers.
        let one_scratch = workers.min(disk) * 505_054_494 + 262_144_000;
        ensure!(
            one_scratch < reserve,
            "workers {workers}: one scratch per stage is not below the charge: {one_scratch} vs {reserve}"
        );
        let single = place(one_scratch + host, workers)?;
        ensure!(
            host_bytes(&single) < host,
            "workers {workers}: one scratch per stage places the full host tier: {} vs {host}",
            host_bytes(&single)
        );
    }
    // A DiT floor above every fill of its streamed layers, 300 ms against 25 ms of upload and
    // 278 ms from disk at these rates, leaves the DiT layer 0 resident, so its first streamed
    // fill follows compute and it keeps no host layer, and no conditioner layer on disk: the
    // device and the host tier go to the exposed stage.
    for workers in [2usize, 8] {
        let floored = price_dense_stages(
            stages(40, 0.3),
            (device_limit, 28usize << 30, page),
            rates,
            workers,
        )?;
        let tiers = shape(&floored);
        ensure!(
            tiers[0].1 == 0
                && tiers[1].0 == 0
                && tiers[1].1 > 0
                && floored.plans[1].slots[0].is_none(),
            "workers {workers}: the DiT floor did not move the tiers to the conditioner: {tiers:?}"
        );
        ensure!(
            floored.exposed_seconds[0] + floored.exposed_seconds[1] < 1.4,
            "workers {workers}: exposed {:?} against fill {:?}",
            floored.exposed_seconds,
            floored.fill_seconds
        );
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn compute_floor_prices_the_fill_the_compute_leaves_exposed() -> anyhow::Result<()> {
    use super::{DenseStage, price_dense_stages};
    use anyhow::ensure;
    // Layers of 800 bytes upload in 8 s at 100 B/s and read in 800 s at 1 B/s.
    let exposed = |layers: &[usize], visits: usize, host: usize, compute: f64| {
        let stage = DenseStage {
            device: layers,
            source: layers,
            visits,
            load_scratch: 0,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        };
        let (_, plan) = stage.choices(usize::MAX, 1)?.remove(0);
        Ok::<_, anyhow::Error>(stage.price(&stage.pin_layers(&plan, host), (100.0, 1.0), compute))
    };
    // Four host layers at six visits: twenty-four uploads, or one upload a visit under a floor
    // of 20 s.
    let four = [800usize; 4];
    ensure!(
        exposed(&four, 6, 4, 0.0)? == 192.0 && exposed(&four, 6, 4, 20.0)? == 48.0,
        "host layers: {} {}",
        exposed(&four, 6, 4, 0.0)?,
        exposed(&four, 6, 4, 20.0)?
    );
    // Two disk layers over two slots at five visits: the reads serialize at 800 s each and
    // the uploads overlap, or a visit costs its first read and upload under a floor of 1000 s.
    let two = [800usize; 2];
    ensure!(
        exposed(&two, 5, 0, 0.0)? == 8040.0 && exposed(&two, 5, 0, 1000.0)? == 4040.0,
        "disk layers: {} {}",
        exposed(&two, 5, 0, 0.0)?,
        exposed(&two, 5, 0, 1000.0)?
    );
    // Two stages of four 1000-byte layers at 1 B/s over PCIe and 0.5 B/s from disk, one
    // visited once and one six times, beside a decoder of one layer that fits only resident,
    // under a host budget of 7000 bytes: the tiers of one stage beside the other's two
    // supply slots of 1000 bytes.
    let (once, six) = ([1000usize; 4], [1000usize; 4]);
    let (decoder_device, decoder_source) = ([5000usize; 1], [1usize; 1]);
    let stages = |floor: f64| {
        [
            DenseStage {
                device: &once,
                source: &once,
                visits: 1,
                load_scratch: 0,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
            DenseStage {
                device: &six,
                source: &six,
                visits: 6,
                load_scratch: 0,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: floor,
            },
            DenseStage {
                device: &decoder_device,
                source: &decoder_source,
                visits: 1,
                load_scratch: 0,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
        ]
    };
    let price = |floor: f64| price_dense_stages(stages(floor), (9212, 7000, 1), (1.0, 0.5), 2);
    let tiers = |floor: f64| -> anyhow::Result<Vec<_>> {
        Ok(price(floor)?
            .plans
            .iter()
            .map(|plan| (plan.host_bytes, plan.disk_bytes))
            .collect())
    };
    // No floor: the six visits take three host layers, all the budget leaves beside one for
    // the stage visited once; their fourth layer costs the same from disk, its read under
    // the uploads before it.
    ensure!(
        tiers(0.0)? == [(1000, 3000), (3000, 1000), (0, 0)],
        "{:?}",
        tiers(0.0)?
    );
    // A floor above the six-visit stage's read and upload: its fill costs one upload a visit
    // from either tier, so the host tier goes to the stage visited once and it keeps its
    // first layer alone.
    let floored = price(4000.0)?;
    ensure!(
        tiers(4000.0)? == [(3000, 1000), (1000, 3000), (0, 0)]
            && floored.plans[1].host == [true, false, false, false],
        "{:?}",
        floored.plans
    );
    ensure!(
        floored.fill_seconds == [4000.0, 42_000.0, 0.0]
            && floored.exposed_seconds == [4000.0, 6000.0, 0.0],
        "fill {:?} exposed {:?}",
        floored.fill_seconds,
        floored.exposed_seconds
    );
    ensure!(
        price_dense_stages(stages(f64::NAN), (9212, 7000, 1), (1.0, 0.5), 2).is_err()
            && price_dense_stages(stages(-1.0), (9212, 7000, 1), (1.0, 0.5), 2).is_err(),
        "a floor that is not a nonnegative finite number placed a stage"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn stage_with_fewer_disk_layers_than_workers_pays_the_spawned_slots() -> anyhow::Result<()> {
    use super::{DenseStage, price_dense_stages};
    use anyhow::ensure;
    // Layers of 1000 device bytes stream through two slots at four ring workers; a worker
    // holds one slot and one 100-byte bounce buffer, 1100 bytes. The device limit leaves
    // one mapping page per host tier.
    let price = |layers: usize, source: usize, host: usize| {
        let device = vec![1000; layers];
        let host_layers = vec![source; layers];
        let tiny = [1usize; 1];
        let stages = [
            DenseStage {
                device: &device,
                source: &host_layers,
                visits: 1,
                load_scratch: 100,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
            DenseStage {
                device: &tiny,
                source: &tiny,
                visits: 1,
                load_scratch: 1,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
            DenseStage {
                device: &tiny,
                source: &tiny,
                visits: 1,
                load_scratch: 1,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
        ];
        price_dense_stages(stages, (2004 + layers, host, 1), (100.0, 1.0), 4)
            .map(|priced| (priced.plans[0].host_bytes, priced.plans[0].disk_bytes))
    };
    // Three disk layers at four workers: three slots, then two beside one host tier.
    ensure!(
        price(3, 2000, 3300)? == (0, 6000),
        "three disk layers do not pay exactly three slots: {:?}",
        price(3, 2000, 3300)
    );
    ensure!(
        price(3, 2000, 3299).is_err(),
        "three slots fit one byte short"
    );
    ensure!(
        price(3, 2000, 4200)? == (2000, 4000),
        "one host tier does not leave exactly two slots: {:?}",
        price(3, 2000, 4200)
    );
    ensure!(
        price(3, 2000, 4199)? == (0, 6000),
        "two slots beside a host tier fit one byte short: {:?}",
        price(3, 2000, 4199)
    );
    // A tier smaller than a worker's slot: pinning the last layers frees more than it holds.
    ensure!(
        price(3, 1000, 3050)? == (3000, 0),
        "the last host tiers are not reached behind a full reserve: {:?}",
        price(3, 1000, 3050)
    );
    ensure!(
        price(3, 1000, 2999).is_err(),
        "the last host tier fits one byte short"
    );
    // Five disk layers: every worker pays its slot.
    ensure!(
        price(5, 2000, 4400)? == (0, 10000),
        "four workers beside five disk layers do not pay four slots: {:?}",
        price(5, 2000, 4400)
    );
    ensure!(
        price(5, 2000, 4399).is_err(),
        "four slots fit one byte short"
    );
    Ok(())
}

use super::{
    Plan, WorkspaceBudget, WorkspaceRequest, chunk_end, dense_prompt_bytes, dense_workspace_budget,
    prompt_direct_max_rows, quant_linear_rows,
};

#[test]
fn two_streaming_slots_reject_a_third() -> anyhow::Result<()> {
    use super::DensePlacement;
    let two = DensePlacement::with_allocations(&[100; 10], &[100; 10], None, 800, 0, 0, 2)?;
    assert_eq!(two.resident_bytes, 600);
    assert_eq!(two.resident_bytes + 2 * two.slot_bytes, 800);
    assert!(DensePlacement::with_allocations(&[100; 10], &[100; 10], None, 800, 0, 0, 3).is_err());
    Ok(())
}

#[test]
fn dense_media_reservation_preserves_device_capacity() -> anyhow::Result<()> {
    use super::DensePlacement;
    let total = 16usize << 30;
    let fixed = 2usize << 30;
    let transient = 1usize << 30;
    let media_weights = 512usize << 20;
    let media_workspace = 256usize << 20;
    let request_buffers = 128usize << 20;
    let media = media_weights + media_workspace + request_buffers;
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
    eprintln!(
        "PASS dense_media_capacity total={total} media_weights={media_weights} media_workspace={media_workspace} request_buffers={request_buffers} resident={} slots={} old_omitted_media_control=detected",
        plan.resident_bytes,
        2 * plan.slot_bytes
    );
    Ok(())
}

#[test]
fn dense_tiers_preserve_capacity_and_slot_bounds() -> anyhow::Result<()> {
    use super::DensePlacement;
    for (layers, device, host) in [
        (vec![448_266_240; 48], 19 << 30, 4 << 30),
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
    Ok(())
}

#[test]
fn dense_host_tiers_preserve_streamed_source_and_device_bytes() -> anyhow::Result<()> {
    use super::DensePlacement;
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
fn dense_visit_count_keeps_a_reused_layer_on_the_host_tier() -> anyhow::Result<()> {
    use super::{DensePlacement, placement_visits};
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
    let once = DensePlacement::new(&layers, None, device, once_budget)?;
    assert_eq!(once_budget, 0);
    assert_eq!(once.host_bytes, 0);
    assert!(once.host.iter().all(|on| !on));
    assert_eq!(once.disk_bytes, streamed);
    assert_eq!(once.slots, today.slots);
    let multi_budget = DensePlacement::host_budget_for_visits(host, placement_visits(6, 1)?)?;
    let multi = DensePlacement::new(&layers, None, device, multi_budget)?;
    assert_eq!(multi.host, today.host);
    assert_eq!(multi.host_bytes, today.host_bytes);
    assert_eq!(multi.disk_bytes, today.disk_bytes);
    let resident_budget = DensePlacement::host_budget_for_visits(host, placement_visits(1, 4)?)?;
    let resident = DensePlacement::new(&layers, None, device, resident_budget)?;
    assert_eq!(resident.host, today.host);
    assert!(resident.host_bytes > 0);
    eprintln!(
        "PASS dense_visit_count once={} multi={} resident={}",
        once.host_bytes, multi.host_bytes, resident.host_bytes
    );
    Ok(())
}

#[test]
fn dense_prefill_chunk_order_rejects_a_swapped_predecessor() -> anyhow::Result<()> {
    let mut expected = 0;
    for (start, rows) in [(0, 8192), (8192, 8128)] {
        expected = chunk_end(start, expected, rows, 16320)?;
    }
    assert_eq!(expected, 16320);
    assert!(chunk_end(8192, 0, 8128, 16320).is_err());
    assert!(chunk_end(0, 0, 16321, 16320).is_err());
    assert!(chunk_end(usize::MAX, usize::MAX, 1, usize::MAX).is_err());
    println!(
        "PASS dense_prefill_chunk_order_control rows=16320 swapped_start=8192 expected_start=0 rejected=true"
    );
    Ok(())
}

#[test]
fn dense_workspace_budget_fits_prompt_buffers_or_direct_rows() -> anyhow::Result<()> {
    use crate::{
        kv::KvFormat,
        model_spec::{LinearFormat, ModelSpec},
    };
    let root = serde_json::from_str(include_str!("../tests/data/q38-config.json"))?;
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
fn dense_prompt_buffers_preserve_exact_capacity_bounds() -> anyhow::Result<()> {
    use crate::{
        gdn_plan::GdnPolicy,
        kv::KvFormat,
        model_spec::{LinearFormat, ModelSpec},
        op_contract::GdnSpec,
    };
    let root = serde_json::from_str(include_str!("../tests/data/q38-config.json"))?;
    let mut model = ModelSpec::qwen(&root, &serde_json::json!({}))?;
    model.linear_format = LinearFormat::fp8_block([128, 128], safetensors::Dtype::BF16)?;
    assert_eq!(model.hidden, 5120);
    let gdn = GdnSpec::from_model(&model)?;
    let row_bytes = crate::work_layout::RowWorkSpec::new(&model)?.row_bytes()?;
    let direct_fp8 = prompt_direct_max_rows(
        &model.linear_format,
        #[cfg(feature = "cuda")]
        crate::backend::cuda::blas::Blas::fp8_direct_rows(0),
        #[cfg(feature = "cuda")]
        || anyhow::bail!("FP8 block format must not query the per-channel bound"),
        #[cfg(feature = "cuda")]
        || anyhow::bail!("FP8 format must not query NVFP4 direct bound"),
    )?;
    for chunk in 1..=crate::mtp::MAX_VERIFY_ROWS {
        assert_eq!(
            dense_prompt_bytes(&model, 1024, chunk, KvFormat::Bf16, direct_fp8)?,
            0
        );
    }
    for chunk in [8, 6, crate::linear_plan::MAX_SKINNY_ROWS] {
        assert_eq!(
            dense_prompt_bytes(&model, 1024, chunk, KvFormat::Bf16, direct_fp8)?,
            20_971_520
        );
    }
    model.linear_format = LinearFormat::Fp8E4m3Channel;
    for chunk in [8, 6, crate::linear_plan::MAX_SKINNY_ROWS] {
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
    for (capacity, expected) in [(1024, 20_971_520), (4096, 83_886_080), (16384, 335_544_320)] {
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
        println!(
            "PASS dense_prompt_capacity capacity={capacity} chunk={chunk} layout=[2,{capacity},5120] prompt_bytes={bytes} planned_transient_bytes={live} boundary_minus_one_rejected=true"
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
            crate::backend::cuda::blas::Blas::fp8_direct_rows(crate::linear_plan::MAX_SKINNY_ROWS),
            || anyhow::bail!("FP8 block format must not query the per-channel bound"),
            || anyhow::bail!("FP8 format must not query NVFP4 direct bound"),
        )?;
        assert_eq!(fp8_invariant, crate::linear_plan::MAX_SKINNY_ROWS);
        let fp8_channel = prompt_direct_max_rows(
            &LinearFormat::Fp8E4m3Channel,
            crate::backend::cuda::blas::Blas::fp8_direct_rows(0),
            || Ok(128),
            || anyhow::bail!("FP8 format must not query NVFP4 direct bound"),
        )?;
        assert_eq!(fp8_channel, 128);
        let nvfp4_sm89 = prompt_direct_max_rows(
            &model.linear_format,
            crate::backend::cuda::blas::Blas::fp8_direct_rows(0),
            || anyhow::bail!("NVFP4 format must not query the per-channel bound"),
            || Ok(384),
        )?;
        assert_eq!(nvfp4_sm89, 384);
    }
    assert_eq!(
        dense_prompt_bytes(&model, 16384, 384, KvFormat::Bf16, 384)?,
        0
    );
    assert_eq!(
        dense_prompt_bytes(&model, 16384, 512, KvFormat::Bf16, 384)?,
        335_544_320
    );
    assert_eq!(
        dense_prompt_bytes(&model, 16384, 8192, KvFormat::Bf16, 384)?,
        335_544_320
    );
    assert_eq!(
        dense_prompt_bytes(&model, 16384, 128, KvFormat::Bf16, 147)?,
        0
    );
    assert_eq!(
        dense_prompt_bytes(&model, 16384, 256, KvFormat::Bf16, 147)?,
        335_544_320
    );
    let root = serde_json::from_str(include_str!("../tests/data/minicpm-config.json"))?;
    let mut moe = ModelSpec::minicpm(&root, &serde_json::json!({"eos_token_id":[248044,248046]}))?;
    moe.linear_format = LinearFormat::Fp8E4m3Channel;
    for capacity in [1024, 4096, 16384] {
        assert_eq!(
            dense_prompt_bytes(&moe, capacity, capacity / 2, KvFormat::Bf16, direct_fp8)?,
            0
        );
    }
    // Per-channel FP8 keeps rows unbucketed up to channel_direct_rows, including non-power-of-two
    // bounds (150 on A100, 152 on T4) where bucketing to 256 would outrun direct_rows.
    for direct in [128usize, 150, 152] {
        for rows in [1usize, 16, 17, 65, 127, 128, 129, direct] {
            if rows > direct {
                continue;
            }
            let bucketed = rows.next_power_of_two().min(256);
            assert_eq!(
                quant_linear_rows(&LinearFormat::Fp8E4m3Channel, rows, bucketed, 1..=5, || Ok(
                    direct
                ),)?,
                rows,
                "per-channel rows={rows} direct={direct} must stay unbucketed"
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
            bucketed,
            "per-channel rows={above} above direct={direct} takes bucketed rows"
        );
    }
    assert_eq!(
        quant_linear_rows(&LinearFormat::NvFp4, 140, 256, 1..=147, || anyhow::bail!(
            "NVFP4 must not query per-channel direct bound"
        ),)?,
        140
    );
    assert_eq!(
        quant_linear_rows(&LinearFormat::Bf16, 140, 256, 1..=147, || anyhow::bail!(
            "BF16 must not query per-channel direct bound"
        ),)?,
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
}

#[test]
fn memory_limit_and_small_sequence() {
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
fn classic_fixed_budget_shrinks_automatic_chunk() -> anyhow::Result<()> {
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
    let error =
        Plan::budget(capacity, None, total, total, 128, row_bytes, below_minimum).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("prefill workspace cannot fit one row")
    );
    println!(
        "PASS classic_fixed_budget capacity={capacity} total_gib=48 old_chunk={} chunk={} row_bytes={row_bytes} fixed_weights={fixed_weights} kv_bytes={kv} minimum_error_named=true",
        old.chunk, plan.chunk
    );
    Ok(())
}
