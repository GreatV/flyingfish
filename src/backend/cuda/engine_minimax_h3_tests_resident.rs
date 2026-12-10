#[test]
fn resident_dense_placement_charges_the_next_stage() -> Result<()> {
    let layers = [8; 3];
    let total = 256;
    let fixed = 4;
    let later = 32;
    let free = crate::prefill::device_reserve(total) + fixed + later + 16;
    let host_avail = (16usize << 30) + 32 + 8 + crate::prefill::pinned_host_overhead(4096);
    let mut budget = H3Budget::from_measured(free, total, 1, host_avail)?;
    budget.charge_host("prior", 12usize << 30)?;
    let (plan, facts) = super::plan_dense_layers(
        (&layers, &layers, 8, fixed, later),
        super::Placement::Derived,
        &budget,
        2,
        2,
        2,
    )?;
    assert_eq!(facts.device_budget, 16);
    assert_eq!(plan.resident_bytes, 0);
    assert_eq!(plan.host_bytes, 8);
    assert_eq!(plan.disk_bytes, 16);
    let mut short = H3Budget::from_measured(free - 1, total, 1, host_avail)?;
    short.charge_host("prior", 12usize << 30)?;
    assert!(
        super::plan_dense_layers(
            (&layers, &layers, 8, fixed, later),
            super::Placement::Derived,
            &short,
            2,
            2,
            2,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn one_shot_reserve_spawns_no_more_workers_than_disk_layers() -> Result<()> {
    use super::{Placement, plan_dense_layers};
    let gib = 1usize << 30;
    let layers = [gib; 50];
    let largest = 256 << 20;
    // 54 GiB free of 80 GiB is a 49 GiB device budget: 47 layers resident, 3 streamed in
    // two slots, so three of the eight supply workers are spawned.
    let (free, total) = (54 * gib, 80 * gib);
    let place = |host_avail: usize, visits: usize| {
        let budget = H3Budget::from_measured(free, total, 1, host_avail)?;
        plan_dense_layers(
            (&layers, &layers, largest, 0, 0),
            Placement::Derived,
            &budget,
            2,
            8,
            visits,
        )
    };
    let (plan, facts) = place(16 * gib, 1)?;
    assert_eq!(
        (
            facts.device_budget,
            plan.resident_bytes,
            plan.disk_bytes,
            plan.host_bytes
        ),
        (49 * gib, 47 * gib, 3 * gib, 0)
    );
    // At 16 GiB+ host RAM, host_reserve is 4 GiB, pinned_host_overhead is 32 B per 4 KiB page,
    // and staging for 3 spawned workers is 3 * (1 GiB + 256 MiB).
    let staging = 3 * (gib + largest);
    let spendable_of = |rem: usize| rem.saturating_sub(crate::prefill::pinned_host_overhead(rem));
    let host_at_16 = 16 * gib;
    let rem_16 = host_at_16 - crate::prefill::host_reserve(host_at_16);
    let (plan, facts) = place(host_at_16, 2)?;
    assert_eq!(
        (facts.host_budget, plan.host_bytes, plan.disk_bytes),
        (spendable_of(rem_16) - staging, 3 * gib, 0)
    );
    // Tight boundary on a 10 GiB host: host_reserve scales to 2.5 GiB (available / 4).
    let host_10 = 10 * gib;
    let rem_10 = host_10 - crate::prefill::host_reserve(host_10);
    let (plan, facts) = place(host_10, 2)?;
    assert_eq!(
        (facts.host_budget, plan.host_bytes, plan.disk_bytes),
        (spendable_of(rem_10) - staging, 3 * gib, 0)
    );
    // Invert `rem - rem.div_ceil(4096) * 32 == target`: `pages = target.div_ceil(4064)`.
    let rem_for_spendable = |target: usize| {
        let pages = target.div_ceil(4064);
        pages * 4096 - (pages * 4064 - target)
    };
    let exact_rem = rem_for_spendable(staging + gib);
    assert_eq!(spendable_of(exact_rem), staging + gib);
    let mut exact = H3Budget::from_measured(free, total, 1, 16 * gib)?;
    exact.charge_host("prior", exact.host_remaining - exact_rem)?;
    let (plan, facts) = plan_dense_layers(
        (&layers, &layers, largest, 0, 0),
        Placement::Derived,
        &exact,
        2,
        8,
        2,
    )?;
    assert_eq!((facts.host_budget, plan.host_bytes), (gib, gib));
    let floor_rem = rem_for_spendable(staging);
    assert_eq!(spendable_of(floor_rem), staging);
    let mut at_floor = H3Budget::from_measured(free, total, 1, 16 * gib)?;
    at_floor.charge_host("prior", at_floor.host_remaining - floor_rem)?;
    let (_, facts) = plan_dense_layers(
        (&layers, &layers, largest, 0, 0),
        Placement::Derived,
        &at_floor,
        2,
        8,
        2,
    )?;
    assert_eq!(facts.host_budget, 0);
    let mut under = H3Budget::from_measured(free, total, 1, 16 * gib)?;
    under.charge_host("prior", under.host_remaining - (floor_rem - 1))?;
    let error = plan_dense_layers(
        (&layers, &layers, largest, 0, 0),
        Placement::Derived,
        &under,
        2,
        8,
        2,
    )
    .err()
    .context("a host below staging + pinned overhead placed the layers")?
    .to_string();
    assert!(
        error.contains("need=4026531840 spendable=4026531839"),
        "{error}"
    );
    // Host remaining equal to raw staging without pinned-page metadata is rejected.
    let mut no_overhead = H3Budget::from_measured(free, total, 1, 16 * gib)?;
    no_overhead.charge_host("prior", no_overhead.host_remaining - staging)?;
    assert!(
        plan_dense_layers(
            (&layers, &layers, largest, 0, 0),
            Placement::Derived,
            &no_overhead,
            2,
            8,
            2,
        )
        .is_err()
    );
    Ok(())
}

/// One pool of host and device: a derived placement pins no layer, the host charge of its disk
/// supply is taken out of the device budget, and what the plan holds fits the pool. On two pools
/// the device bytes fit the device budget and the host bytes the host budget.
#[test]
fn one_pool_dense_placement_holds_no_host_tier_and_fits_the_pool() -> Result<()> {
    use super::{Placement, plan_dense_layers};
    let gib = 1usize << 30;
    let mib = 1usize << 20;
    let layers = [gib; 50];
    let largest = 256 << 20;
    let (free, total) = (54 * gib, 80 * gib);
    // The host bytes `charge_dense_placement` charges for a plan.
    let host_charge = |plan: &crate::prefill::DensePlacement| {
        let spawned = 8usize.min(
            plan.slots
                .iter()
                .zip(&plan.host)
                .filter(|(slot, host)| slot.is_some() && !**host)
                .count(),
        );
        plan.host_bytes
            + spawned * (plan.slot_bytes + largest)
            + crate::prefill::pinned_host_overhead(plan.host_bytes + spawned * plan.slot_bytes)
    };
    let device_bytes = |plan: &crate::prefill::DensePlacement| {
        plan.resident_bytes
            + plan
                .slots
                .iter()
                .flatten()
                .copied()
                .max()
                .map_or(0, |index| index + 1)
                * plan.slot_bytes
    };
    for visits in [1, 2, 50] {
        let budget = H3Budget::from_measured(free, total, 1, 64 * gib)?;
        let (plan, facts) = plan_dense_layers(
            (&layers, &layers, largest, 0, 0),
            Placement::Derived,
            &budget,
            2,
            8,
            visits,
        )?;
        assert_eq!(facts.device_budget, 49 * gib);
        assert!(device_bytes(&plan) <= facts.device_budget);
        assert!(
            host_charge(&plan) <= budget.host_remaining,
            "two pools, {visits} visits: {} host bytes of {}",
            host_charge(&plan),
            budget.host_remaining
        );
        // Two pools: one visit reads the three streamed layers from disk; more visits pin them.
        let streamed = 50 * gib - plan.resident_bytes;
        assert_eq!(
            (plan.host_bytes, plan.disk_bytes),
            if visits == 1 {
                (0, streamed)
            } else {
                (streamed, 0)
            }
        );
        let budget = H3Budget::from_pool(free, total, 1)?;
        assert_eq!(budget.host_tier_budget(), 0);
        let (plan, facts) = plan_dense_layers(
            (&layers, &layers, largest, 0, 0),
            Placement::Derived,
            &budget,
            2,
            8,
            visits,
        )?;
        assert_eq!(plan.host_bytes, 0);
        assert!(plan.host.iter().all(|&pinned| !pinned));
        // Eight readers hold a slot and a bounce buffer each: 10 GiB and 64 MiB of page metadata
        // come out of the 49 GiB, which leaves 36 layers resident beside two slots.
        let held = 10 * gib + 64 * mib;
        assert_eq!(host_charge(&plan), held);
        assert_eq!(facts.device_budget, 49 * gib - held);
        assert_eq!(
            (plan.resident_bytes, plan.disk_bytes, plan.slot_bytes),
            (36 * gib, 14 * gib, gib)
        );
        assert!(device_bytes(&plan) <= facts.device_budget);
        assert!(
            facts.device_budget + host_charge(&plan) <= budget.device_remaining,
            "one pool, {visits} visits"
        );
        assert_eq!(budget.device_remaining, budget.host_remaining);
    }
    Ok(())
}

#[test]
fn one_pool_budget_moves_both_remainings_together() -> Result<()> {
    let gib = 1usize << 30;
    let mut budget = H3Budget::from_pool(54 * gib, 80 * gib, 1)?;
    assert_eq!(
        (budget.device_reserve, budget.host_reserve),
        (5 * gib, 5 * gib)
    );
    assert_eq!(budget.host_tier_budget(), 0);
    let charged = budget.charge_device("stage", gib)?;
    assert_eq!(budget.device_remaining, budget.host_remaining);
    assert_eq!(budget.host_remaining, 48 * gib);
    budget.charge_host("pinned", gib)?;
    assert_eq!(
        (budget.device_remaining, budget.host_remaining),
        (47 * gib, 47 * gib)
    );
    budget.release_device(charged)?;
    budget.release_host(gib)?;
    assert_eq!(
        (budget.device_remaining, budget.host_remaining),
        (49 * gib, 49 * gib)
    );
    assert!(budget.release_host(1).is_err());
    assert!(budget.release_device(1).is_err());
    assert!(budget.charge_host("over", 49 * gib + 1).is_err());
    budget.charge_host("pinned", 38 * gib)?;
    budget.charge_device_exact("weights", 11 * gib)?;
    assert!(budget.charge_host("over", 1).is_err());
    assert!(budget.charge_device_exact("over", 1).is_err());
    assert!(budget.release_host(38 * gib + 1).is_err());
    assert!(budget.release_device(11 * gib + 1).is_err());
    budget.release_device(11 * gib)?;
    assert_eq!((budget.device_remaining, budget.host_remaining), (11 * gib, 11 * gib));
    budget.release_host(38 * gib)?;
    assert_eq!((budget.device_remaining, budget.host_remaining), (49 * gib, 49 * gib));
    assert!(H3Budget::from_pool(81 * gib, 80 * gib, 1).is_err());
    assert!(H3Budget::from_pool(5 * gib - 1, 80 * gib, 1).is_err());
    Ok(())
}

/// The budget as the device samples it: a derived plan over more bytes than the device holds
/// streams, and what it holds fits its pools, one or two. On one pool nothing is pinned.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn sampled_budget_streams_a_derived_plan_within_its_pools() -> Result<()> {
    use super::{Placement, plan_dense_layers};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let gib = 1usize << 30;
    let layers = [gib; 256];
    let largest = 256 << 20;
    let workers = 8;
    let budget = H3Budget::sample(&device)?;
    let (plan, facts) = plan_dense_layers(
        (&layers, &layers, largest, 0, 0),
        Placement::Derived,
        &budget,
        2,
        workers,
        4,
    )?;
    ensure!(
        plan.slot_bytes > 0 && plan.resident_bytes < layers.len() * gib,
        "256 GiB of layers did not stream"
    );
    let disk_layers = plan
        .slots
        .iter()
        .zip(&plan.host)
        .filter(|(slot, host)| slot.is_some() && !**host)
        .count();
    let spawned = workers.min(disk_layers);
    let used_slots = plan
        .slots
        .iter()
        .flatten()
        .copied()
        .max()
        .map_or(0, |index| index + 1);
    let device_bytes = plan.resident_bytes + used_slots * plan.slot_bytes;
    let host_bytes = plan.host_bytes
        + spawned * (plan.slot_bytes + largest)
        + crate::prefill::pinned_host_overhead(plan.host_bytes + spawned * plan.slot_bytes);
    let pinned = plan.host.iter().filter(|&&pinned| pinned).count();
    if device.unified_pool()? {
        ensure!(
            budget.unified_pool
                && plan.host_bytes == 0
                && pinned == 0
                && budget.device_remaining >= budget.host_remaining
                && host_bytes <= budget.host_remaining
                && device_bytes + host_bytes <= budget.device_remaining,
            "one pool: pinned {pinned} layers of {} B, device {device_bytes} B and host {host_bytes} B of {} B",
            plan.host_bytes,
            budget.device_remaining
        );
    } else {
        ensure!(
            !budget.unified_pool
                && device_bytes <= facts.device_budget
                && host_bytes <= budget.host_remaining,
            "two pools: device {device_bytes} B of {} and host {host_bytes} B of {}",
            facts.device_budget,
            budget.host_remaining
        );
    }
    eprintln!(
        "{}",
        serde_json::json!({"h3_sampled_budget": {
            "unified_pool": budget.unified_pool, "device_total": budget.device_total,
            "device_initial_free": budget.device_initial_free, "host_initial_available": budget.host_initial_available,
            "device_budget": facts.device_budget, "host_budget": facts.host_budget,
            "plan": &plan, "device_bytes": device_bytes, "host_bytes": host_bytes,
        }})
    );
    Ok(())
}

#[test]
fn h3_budget_deducts_reserves_once_and_rejects_underflow_or_over_release() -> Result<()> {
    let gib = 1usize << 30;
    let mib = 1usize << 20;
    let page = 2 * mib;
    let mut budget = H3Budget::from_measured(23 * gib, 24 * gib, page, 32 * gib)?;
    assert_eq!(budget.device_reserve, 24 * gib / 16);
    assert_eq!(budget.device_remaining, 23 * gib - 24 * gib / 16);
    assert_eq!(budget.host_reserve, 4 * gib);
    assert_eq!(budget.host_remaining, 28 * gib);

    // Granule rounding on charge_device and exact reversal on release_device.
    let charged = budget.charge_device("stage_a", 3 * mib)?;
    assert_eq!(charged, 4 * mib);
    assert_eq!(budget.device_remaining, budget.device_limit() - 4 * mib);
    budget.release_device(charged)?;
    assert_eq!(budget.device_remaining, budget.device_limit());

    // Over-release and underflow both return explicit errors.
    assert!(budget.release_device(1).is_err());
    assert!(
        budget
            .charge_device_exact("too_big", budget.device_limit() + 1)
            .is_err()
    );
    assert!(
        budget
            .device_available_after("pending", budget.device_limit() + 1)
            .is_err()
    );
    assert!(
        budget
            .require_device("req", budget.device_limit() + 1)
            .is_err()
    );

    budget.charge_host("tier", 10 * gib)?;
    assert_eq!(budget.host_remaining, 18 * gib);
    budget.release_host(10 * gib)?;
    assert_eq!(budget.host_remaining, 28 * gib);
    assert!(budget.release_host(1).is_err());
    assert!(budget.charge_host("too_big", 28 * gib + 1).is_err());

    // Sub-reserve initial readings error uniformly.
    assert!(H3Budget::from_measured(24 * gib / 16 - 1, 24 * gib, page, 32 * gib).is_err());
    assert!(H3Budget::from_measured(23 * gib, 24 * gib, page, gib - 1).is_err());
    // Host reserve scales on smaller hosts (12.7 GiB T4 -> available / 4) and clamps to [1 GiB, 4 GiB].
    let t4_host = 12 * gib + 700 * mib;
    let t4 = H3Budget::from_measured(14 * gib, 15 * gib, page, t4_host)?;
    assert_eq!(t4.host_reserve, t4_host / 4);
    assert_eq!(t4.host_remaining, t4_host - t4_host / 4);
    Ok(())
}

/// Offline replay of the recorded 2026-11-30 L4 E2 HyperFlow failure:
/// 1. One-shot and resident bind the identical `HalfAlias 39740 x 1` FFN plan from `H3Budget`
///    (replacing the old post-placement one-shot `FullAlias 19870 x 2` plan).
/// 2. Charging counted `video_request_host_bytes` against the single host budget drops the
///    conditioner from 42 to 41 pinned host layers, preventing the request-2 `< 4 GiB` breach.
/// 3. Charging the 4.85 GB VAE hoist against the same `H3Budget` rejects overcommit.
/// 4. On the recorded 4090 resident-image inputs, charging pinned-page metadata keeps
///    `host_reserve + request_host` free and reads no conditioner layer from disk.
#[cfg(feature = "cuda")]
#[test]
fn h3_l4_e2_offline_replay_unifies_ffn_and_prevents_host_reserve_breach() -> Result<()> {
    use crate::prefill::{DenseStage, StageRates, try_price_dense_stages};
    const PAGE: usize = 2 << 20;
    let device_total = 23_659_151_360usize;
    let device_reserve = crate::prefill::device_reserve(device_total);
    assert_eq!(device_reserve, 1_478_696_960);
    let host_initial = 52_995_047_424usize;
    let rgb_staging = 33_554_432usize;
    let rgb_bytes = 383_975_424usize;
    let rows = 39_740usize;
    let ffn_width = 14_336usize;
    let half_alias_alloc = rows * ffn_width * 2;
    assert_eq!(half_alias_alloc, 1_139_425_280);

    // Part 1: FFN selection on L4 — one-shot (before block placement) vs resident (before block placement)
    // vs legacy post-placement one-shot control (free=1_959_919_616 -> budget=481_222_656).
    let ffn_choices = [
        FfnPlan {
            chunk: 39_740,
            storage: FfnStorage::HalfAlias,
            allocation: half_alias_alloc,
            workspace: 0,
            tensor_cost: 0.42,
            launches: 4,
        },
        FfnPlan {
            chunk: 19_870,
            storage: FfnStorage::FullAlias,
            allocation: 0,
            workspace: 0,
            tensor_cost: 0.46,
            launches: 8,
        },
    ];
    let one_shot_budget =
        H3Budget::from_measured(23_200_000_000, device_total, PAGE, host_initial)?;
    let one_shot_ffn_headroom =
        one_shot_budget.device_available_after("video_ffn", 5_500_000_000)?;
    let resident_budget =
        H3Budget::from_measured(13_888_520_192, device_total, PAGE, host_initial)?;
    let resident_ffn_headroom =
        resident_budget.device_available_after("video_ffn", 5_498_732_544)?;
    let one_shot_ffn = FfnPlan::select(&ffn_choices, one_shot_ffn_headroom)?;
    let resident_ffn = FfnPlan::select(&ffn_choices, resident_ffn_headroom)?;
    assert_eq!(
        (one_shot_ffn.chunk, one_shot_ffn.storage),
        (39_740, FfnStorage::HalfAlias)
    );
    assert_eq!(
        (resident_ffn.chunk, resident_ffn.storage),
        (39_740, FfnStorage::HalfAlias)
    );
    // Legacy post-placement control picked FullAlias 19870 x 2 on 481_222_656 B headroom.
    let legacy_ffn = FfnPlan::select(&ffn_choices, 1_959_919_616 - device_reserve)?;
    assert_eq!(
        (legacy_ffn.chunk, legacy_ffn.storage),
        (19_870, FfnStorage::FullAlias)
    );

    // Part 2: Exact recorded L4 E2 resident stage tables and measured rates.
    let cond_layers = [975_175_680usize; 50];
    let dit_device = [
        392_167_424,
        318_767_104,
        473_956_352,
        392_167_424,
        90_177_536,
        392_167_424,
        92_274_688,
        88_080_384,
        85_983_232,
        127_926_272,
        90_177_536,
        90_177_536,
        127_926_272,
        127_926_272,
        127_926_272,
        205_520_896,
        130_023_424,
        132_120_576,
        392_167_424,
        320_864_256,
        90_177_536,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        392_167_424,
        434_110_464,
    ];
    let dit_source = [
        385_351_680,
        308_252_672,
        462_414_848,
        385_351_680,
        77_059_584,
        385_351_680,
        77_070_336,
        77_052_416,
        77_063_168,
        115_551_744,
        77_056_000,
        77_052_416,
        115_540_992,
        115_576_832,
        115_591_168,
        192_665_088,
        115_540_992,
        115_562_496,
        385_351_680,
        308_224_000,
        77_052_416,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        423_872_512,
    ];
    let dit_fill = [
        154_140_672,
        94_158_848,
        179_888_128,
        154_140_672,
        23_367_680,
        154_140_672,
        24_170_496,
        32_112_640,
        32_141_312,
        42_377_216,
        20_701_184,
        31_023_104,
        42_090_496,
        44_900_352,
        44_126_208,
        65_572_864,
        42_692_608,
        40_628_224,
        154_140_672,
        87_764_992,
        32_141_312,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
    ];
    let dec_device = [134_295_552usize; 36];
    let dec_source = [268_566_528usize; 36];
    let stages = [
        DenseStage {
            device: &cond_layers,
            source: &cond_layers,
            visits: 1,
            load_scratch: 262_144_000,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        },
        DenseStage {
            device: &dit_device,
            source: &dit_source,
            visits: 6,
            load_scratch: 179_888_128,
            device_staging: 0,
            fill_largest: &dit_fill,
            fill_workers: 6,
            resident_preload_bytes: 0,
            compute_floor: 0.747_455_929_682_217_7,
        },
        DenseStage {
            device: &dec_device,
            source: &dec_source,
            visits: 49,
            load_scratch: 134_217_728,
            device_staging: 268_566_528,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 25_182_208,
            compute_floor: 0.0,
        },
    ];
    let rates = StageRates {
        pcie: 12_299_969_382.630_52,
        disk: [
            300_621_239.273_252_1,
            3_501_908_113.893_031_6,
            3_632_086_943.671_22,
        ],
        readers: [300_621_239.273_252_1; 4],
    };
    let device_limit = 8_953_716_736usize;

    // Control (legacy uncounted request host and pinned-page overhead): pins 42 conditioner layers with
    // dit res=0 (slot 473_956_352), holding 48_522_035_200 B so adding request_host breaches 4 GiB.
    let legacy_host = host_initial - crate::prefill::host_reserve(host_initial) - rgb_staging;
    assert_eq!(legacy_host, 48_666_525_696);
    let legacy_priced = try_price_dense_stages(
        stages,
        (device_limit, legacy_host, PAGE),
        rates,
        0.000_031_110_703_125,
        [4, 4, 4],
        false,
    )?
    .context("legacy L4 E2 plan")?;
    let (legacy_held, _, _) = super::pipeline::priced_host_bytes(&stages, &legacy_priced)?;
    assert_eq!(
        legacy_priced.plans[0].host.iter().filter(|&&h| h).count(),
        42
    );
    assert_eq!(legacy_priced.plans[1].slot_bytes, 473_956_352);
    let request_host = rgb_bytes + 22_860_288;
    assert!(
        legacy_held + request_host > legacy_host,
        "legacy L4 E2 plan must breach host reserve once request_host is counted"
    );

    // Packet D: charge rgb_staging (+ pinned overhead), request_host, and pinned-page metadata cap
    // against H3Budget before pricing. Both the legacy 48.52 GB plan and the unpadded 48.19 GB plan
    // are impossible by construction; the solver drops conditioner pinned layers from 42 to 41.
    let mut budget = H3Budget::from_measured(device_total, device_total, PAGE, host_initial)?;
    budget.charge_host(
        "rgb_d2h_staging",
        rgb_staging + crate::prefill::pinned_host_overhead(rgb_staging),
    )?;
    budget.charge_host("video_request_host", request_host)?;
    let l4_host_budget = budget.spendable_pinned_host();
    assert!(
        legacy_held > l4_host_budget,
        "legacy L4 E2 plan must not fit Packet D host_budget"
    );
    let fixed_priced = try_price_dense_stages(
        stages,
        (device_limit, l4_host_budget, PAGE),
        rates,
        0.000_031_110_703_125,
        [4, 4, 4],
        false,
    )?
    .context("fixed L4 E2 plan")?;
    let (fixed_held, fixed_pinned, fixed_deferred) =
        super::pipeline::priced_host_bytes(&stages, &fixed_priced)?;
    let fixed_overhead = crate::prefill::pinned_host_overhead(fixed_pinned);
    assert_eq!(
        fixed_priced.plans[0].host.iter().filter(|&&h| h).count(),
        41
    );
    assert!(fixed_deferred > 0);
    assert!(
        fixed_held + fixed_overhead <= budget.host_remaining,
        "Packet D L4 E2 held ({fixed_held}) + pinned overhead ({fixed_overhead}) must fit host_remaining ({})",
        budget.host_remaining
    );
    budget.charge_host("resident_stages", fixed_held + fixed_overhead)?;
    // A second-reading 4.85 GB VAE hoist is impossible on the same budget.
    assert!(!vae::hoist_fits(budget.host_remaining, 4_847_660_208)?);
    assert!(
        budget
            .charge_host("video_vae_hoist", 4_847_660_208)
            .is_err()
    );

    // Part 4: Exact recorded 4090 resident-image replay (1024^2 t2i).
    // Without pinned_host_overhead, cond pins 41 layers leaving 10.3 MB slack; adding the measured
    // 268.9 MB pinned-page overhead drops request-2 host headroom to 4_094_685_184 B (< 4 GiB).
    let img_host_init = 46_705_209_344usize;
    let img_req_host = 58_267_648usize;
    let img_dev_limit = 19_462_168_576usize;
    let img_dit = [770_703_360usize; 50];
    let img_dit_fill = [308_281_344usize; 50];
    let img_dec_dev = [33_593_344usize; 24];
    let img_dec_src = [67_174_400usize; 24];
    let img_stages = [
        DenseStage {
            device: &cond_layers,
            source: &cond_layers,
            visits: 1,
            load_scratch: 262_144_000,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        },
        DenseStage {
            device: &img_dit,
            source: &img_dit,
            visits: 6,
            load_scratch: 308_281_344,
            device_staging: 0,
            fill_largest: &img_dit_fill,
            fill_workers: 8,
            resident_preload_bytes: 0,
            compute_floor: 0.002_838_204_792_870_905_6,
        },
        DenseStage {
            device: &img_dec_dev,
            source: &img_dec_src,
            visits: 1,
            load_scratch: 33_554_432,
            device_staging: 67_174_400,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 37_773_312,
            compute_floor: 0.0,
        },
    ];
    let img_rates = StageRates {
        pcie: 19_129_393_743.679_813,
        disk: [
            89_308_208.818_753_64,
            5_446_080_250.859_905,
            8_206_779_282.123_545,
        ],
        readers: [89_308_208.818_753_64; 4],
    };
    let mut img_budget = H3Budget::from_measured(device_total, device_total, PAGE, img_host_init)?;
    img_budget.charge_host("image_request_host", img_req_host)?;
    let unpadded_img = try_price_dense_stages(
        img_stages,
        (img_dev_limit, img_budget.host_remaining, PAGE),
        img_rates,
        0.0,
        [1, 2, 2],
        false,
    )?
    .context("unpadded 4090 resident-image plan")?;
    let (unpadded_held, unpadded_pinned, unpadded_deferred) =
        super::pipeline::priced_host_bytes(&img_stages, &unpadded_img)?;
    let measured_pinned_metadata = 268_894_208usize;
    assert_eq!(
        unpadded_img.plans[0].host.iter().filter(|&&h| h).count(),
        41
    );
    assert_eq!(unpadded_deferred, 683_671_552);
    assert_eq!(
        img_host_init - unpadded_held - measured_pinned_metadata,
        4_094_685_184
    );
    assert!(
        unpadded_held + measured_pinned_metadata > img_budget.host_remaining
            && unpadded_held + crate::prefill::pinned_host_overhead(unpadded_pinned)
                > img_budget.host_remaining,
        "2bbe46dfa unpadded 4090 resident-image plan must breach host reserve under measured metadata"
    );
    let img_host_limit = img_budget.spendable_pinned_host();
    let padded_img = try_price_dense_stages(
        img_stages,
        (img_dev_limit, img_host_limit, PAGE),
        img_rates,
        0.0,
        [1, 2, 2],
        false,
    )?
    .context("padded 4090 resident-image plan")?;
    let (padded_held, padded_pinned, padded_deferred) =
        super::pipeline::priced_host_bytes(&img_stages, &padded_img)?;
    let padded_overhead = crate::prefill::pinned_host_overhead(padded_pinned);
    assert!(padded_deferred > 0);
    assert!(
        padded_held + padded_overhead <= img_budget.host_remaining
            && img_host_init - padded_held - measured_pinned_metadata
                >= img_budget.host_reserve + img_req_host,
        "padded 4090 resident-image plan must hold host_reserve + request_host with pinned metadata charged"
    );
    img_budget.charge_host("image_resident_stages", padded_held + padded_overhead)?;
    let cond = &padded_img.plans[0];
    assert!(
        cond.slots
            .iter()
            .zip(&cond.host)
            .all(|(slot, &host)| slot.is_some() || !host),
        "a resident conditioner layer is also placed on the host tier"
    );
    let cond_res = cond.slots.iter().filter(|slot| slot.is_none()).count();
    let cond_host = cond.host.iter().filter(|&&h| h).count();
    // The conditioner reads no layer from the 89.3 MB/s drive.
    assert_eq!(cond_res + cond_host, cond_layers.len());
    assert!(padded_img.device_bytes.iter().sum::<usize>() <= img_dev_limit);
    Ok(())
}

#[test]
fn h3_offline_replay_4090_a4000_t4_deterministic() -> Result<()> {
    let gib = 1usize << 30;
    let mib = 1usize << 20;
    let page = 2 * mib;
    let layers = [384 * mib; 50];
    let largest = 128 * mib;
    let configs = [
        ("4090", 24 * gib, 24 * gib, 62 * gib),
        ("a4000", 15 * gib, 16 * gib, 30 * gib),
        ("t4", 14 * gib, 15 * gib, 12 * gib + 700 * mib),
    ];
    for (name, free, total, host_avail) in configs {
        let mut a = H3Budget::from_measured(free, total, page, host_avail)?;
        let mut b = H3Budget::from_measured(free, total, page, host_avail)?;
        a.charge_device("dit_fixed", 4 * gib)?;
        b.charge_device("dit_fixed", 4 * gib)?;
        let (plan_a, facts_a) = plan_dense_layers(
            (&layers, &layers, largest, 256 * mib, 32 * mib),
            Placement::Derived,
            &a,
            2,
            4,
            6,
        )?;
        let (plan_b, facts_b) = plan_dense_layers(
            (&layers, &layers, largest, 256 * mib, 32 * mib),
            Placement::Derived,
            &b,
            2,
            4,
            6,
        )?;
        assert_eq!(plan_a.slots, plan_b.slots, "{name}: slots diverged");
        assert_eq!(plan_a.host, plan_b.host, "{name}: host tier diverged");
        assert_eq!(
            (facts_a.device_budget, facts_a.host_budget),
            (facts_b.device_budget, facts_b.host_budget),
            "{name}: budgets diverged"
        );
    }
    Ok(())
}

/// The text encoder's measured rate at 1, 2, 4 and 8 readers on the gate's RTX 4090 (2.34, 3.78,
/// 4.40 and 4.90 GB/s): eight readers by the rule.
const GATE_READER_RATES: [f64; 4] = [
    2.3422747154454346e9,
    3.783433865042861e9,
    4.39992065191314e9,
    4.899416224419518e9,
];

fn check_resident_device_reserve(available: usize, total: usize) -> Result<usize> {
    let reserve = crate::prefill::device_reserve(total);
    ensure!(
        available >= reserve,
        "available device memory {available} B is below the resident device reserve {reserve} B"
    );
    Ok(reserve)
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE"]
fn resident_image_request_two_matches_fresh_and_bounds_allocations() -> Result<()> {
    use crate::minimax_h3::{ImageReference, ImageRequest, ImageRunOptions};
    use sha2::{Digest, Sha256};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    // FF_H3_IN_PLACE_ON_TWO_POOLS reads the disk-tier conditioner layers in place on a discrete
    // device too; there the supply slots stay registered. The switch is set before each render.
    let in_place_forced = std::env::var_os("FF_H3_IN_PLACE_ON_TWO_POOLS").is_some();
    println!("H3_IMAGE_RESIDENT_MODE in_place_on_two_pools={in_place_forced}");
    let model = image_e2e_env("FF_H3_IMAGE")?;
    let runtime = std::env::temp_dir().join(format!("ff-h3-resident-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let options = ImageRunOptions {
        device: 0,
        runtime_dir: runtime.clone(),
        low_precision_attention: false,
    };
    let result = (|| -> Result<()> {
        // A gate leg posts a bound for the text encoder's stage: its record is planted once,
        // before the first session opens, and the sessions' own probes can only lower it.
        let dir = model.join("text_encoder");
        let text_spec = crate::model_spec::ModelSpec::read(&dir)?;
        let text_manifest = MappedCheckpoint::open_component(&dir, "model")?
            .minimax_h3_conditioner_manifest(&text_spec, crate::minimax_h3::TEXT_ENCODER_LAYER)?;
        if let Some(bound) = posted_stage_bound()? {
            plant_stage_bound(&runtime, &dir, &text_manifest, (0.5, bound))?;
            println!("H3_IMAGE_STAGE_BOUND dir=text_encoder bound_bytes_per_second={bound}");
        }
        // Every stage's directory takes the text encoder's calibration of GATE_READER_RATES: one
        // count for the three stages, planted before the first render.
        for dir in ["text_encoder", "transformer_diffusers", "vae_diffusers"] {
            plant_reader_calibration(&runtime, &model.join(dir), GATE_READER_RATES)?;
        }
        for edit in [false, true] {
            let make_request = |right: bool| {
                let prompt = match (edit, right) {
                    (false, false) => "a red cube on a white table",
                    (false, true) => "a blue cube on a white table",
                    (true, false) => "replace the left half of <Picture 1> with a blue square",
                    (true, true) => "replace the right half of <Picture 1> with a blue square",
                };
                let mut request =
                    ImageRequest::new(prompt, 1024, 1024, 20261112 + u64::from(right));
                if edit {
                    let width = 1536;
                    let height = 1024;
                    let phase = usize::from(right) * 97;
                    let pixels = (0..width * height)
                        .flat_map(|i| {
                            let (x, y) = (i % width, i / width);
                            [
                                (3 * x + y + phase) as u8,
                                (x + 5 * y) as u8,
                                (7 * x + 11 * y) as u8,
                            ]
                        })
                        .collect();
                    request.references.push(ImageReference {
                        image: crate::serve::image::RgbImage {
                            width,
                            height,
                            pixels,
                        },
                    });
                }
                request
            };
            // The dense cuBLASLt selection is measured once per process, and two processes can select
            // different algorithms: measured on 2026-12-09, the edit projection {input 7168, output 5376,
            // rows 7189} took algorithm 5 in one process and 30 in another, and the edit digest followed
            // the algorithm (ade59cd1 against e7f3dd06), while under one set of selections the in-place
            // tier changed none of 755 digests. The gate's criterion is this in-process comparison: both
            // renders of one process under one runtime directory's selections. Digests of two processes
            // are equal only where the selections are pinned.
            if in_place_forced {
                crate::backend::cuda::weights::IN_PLACE_ON_TWO_POOLS
                    .store(false, std::sync::atomic::Ordering::SeqCst);
            }
            let default = super::image_latents(&model, &options, &make_request(true))?;
            let default_rgb = Sha256::digest(&default.rgb);
            let default_latent = Sha256::digest(
                default
                    .values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            println!(
                "H3_IMAGE_FRESH edit={edit} mode=default rgb_sha256={default_rgb:x} latent_sha256={default_latent:x}"
            );
            let fresh = if in_place_forced {
                crate::backend::cuda::weights::IN_PLACE_ON_TWO_POOLS
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                let forced = super::image_latents(&model, &options, &make_request(true))?;
                let forced_rgb = Sha256::digest(&forced.rgb);
                let forced_latent = Sha256::digest(
                    forced
                        .values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<u8>>(),
                );
                println!(
                    "H3_IMAGE_FRESH edit={edit} mode=in_place rgb_sha256={forced_rgb:x} latent_sha256={forced_latent:x}"
                );
                ensure!(
                    forced_rgb == default_rgb && forced_latent == default_latent,
                    "in-place fresh render differs from the default render of this process (edit={edit}): rgb {forced_rgb:x} against {default_rgb:x}, latent {forced_latent:x} against {default_latent:x}"
                );
                println!("H3_IMAGE_FRESH_MODE edit={edit} default_against_in_place IDENTICAL");
                forced
            } else {
                default
            };
            // The session is opened with the eight requests it renders: a streamed stage reads
            // each disk layer once per visit of the requests given at open.
            let request_at = |number: usize| {
                let mut request = make_request(number != 1);
                if edit && number == 3 {
                    request.references = make_request(false).references;
                }
                request
            };
            let workload = (1..=8).map(|number| Ok(request_at(number)));
            let mut resident = super::ImageSession::open(&model, &options, workload)?;
            let first = resident.render(&request_at(1))?;
            ensure!(
                first.rgb != fresh.rgb,
                "resident stale-request control matched the fresh output"
            );
            drop(first);
            let device = crate::backend::cuda::Device::new(0)?;
            let ctx = &device.ctx;
            let mut boundary_bytes = None;
            let mut latent_bits_exact = true;
            for request_number in 2..=8 {
                crate::backend::cuda::reset_default_mem_pool_peak(ctx)?;
                let got = resident.render(&request_at(request_number))?;
                if edit && request_number == 3 {
                    ensure!(
                        got.rgb != fresh.rgb,
                        "resident edit ignored the changed reference"
                    );
                } else {
                    ensure!(
                        got.rgb == fresh.rgb,
                        "resident request {request_number} RGB differs from the fresh request"
                    );
                    latent_bits_exact &= got
                        .values
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(fresh.values.iter().map(|v| v.to_bits()));
                }
                drop(got);
                ctx.synchronize()?;
                let (available, total, _) = device.pool_memory()?;
                let reserve = check_resident_device_reserve(available, total)
                    .with_context(|| format!("resident request {request_number}"))?;
                let (used, peak) = crate::backend::cuda::default_mem_pool_peak(ctx)?;
                ensure!(
                    peak <= u64::try_from(total - reserve)?,
                    "resident request {request_number} exhausted the device reserve: available={available}, pool_peak={peak}, total={total}"
                );
                ensure!(
                    boundary_bytes.is_none_or(|baseline| used == baseline),
                    "resident request {request_number} changed live allocation bytes: {used} vs {boundary_bytes:?}"
                );
                boundary_bytes = Some(used);
                let host_remaining = crate::backend::setup::host_memory(Path::new("/"))?;
                ensure!(
                    host_remaining >= 4 << 30,
                    "resident request {request_number} exhausted host headroom: {host_remaining}"
                );
                println!(
                    "H3_IMAGE_RESIDENT_BOUNDARY edit={edit} request={request_number} available={available} used={used} pool_peak={peak} host_remaining={host_remaining}"
                );
            }
            let mut outside = make_request(true);
            outside.width += 1;
            ensure!(
                resident.render(&outside).is_err(),
                "resident admitted a different output extent"
            );
            println!(
                "H3_IMAGE_RESIDENT PASS edit={edit} requests=8 request2_rgb_exact=true latent_bits_exact={latent_bits_exact} control=distinct"
            );
        }
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(runtime);
    result?;
    cleanup?;
    Ok(())
}

/// Resident non-HyperFlow video setup qualifies FF_IN against the prepared family plan.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_LORA"]
fn video_ff_in_qualification_uses_the_family_plan() -> Result<()> {
    use crate::backend::setup::{LinearShape, LtAlgorithm};
    crate::test_support::gpu_window("GPU window required")?;
    let path = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let model = path("FF_MODEL")?;
    let lora_path = path("FF_H3_LORA")?;
    let spec = H3Spec::read(&model)?;
    ensure!(!spec.is_hyperflow()?, "non-HyperFlow video");
    let geometry = Geometry::resolve(&spec, 768, 1344, 124)?;
    // 1023 text tokens, one first-frame anchor, 124 frames, 1344x768.
    let text = vec![TEXT_TAG; 1023];
    let layout = PackedLayout::build(&spec, &geometry, &text, &[KeyframeAnchor::First])?;
    let rows = layout.rows();
    ensure!(rows == 39741, "packed rows");
    let output = 2 * spec.ffn;
    let transformer = model.join("transformer");
    let base_checkpoint =
        MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?;
    let manifest = base_checkpoint.minimax_h3_manifest(&spec)?;
    let lora_dir = lora_path.parent().context("LoRA directory")?.to_owned();
    let stem = lora_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".safetensors"))
        .context("LoRA file stem")?;
    let lora_checkpoint = MappedCheckpoint::open_component(&lora_dir, stem)?;
    let (lora_manifest, adapter) = lora_checkpoint.minimax_h3_lora_manifest(&spec)?;
    let video_grid = Schedule::new(9, 6.0)?;
    let audio_grid = Schedule::new(9, 3.0)?;
    let plan = row_timestep_plan(&layout, &video_grid, &audio_grid)?;
    let adaln_plan = AdalnPlan::build(&layout, &plan)?;
    let device = Device::new(0)?;
    ensure!(
        !device.info.arch.fp16_stored_half(),
        "BF16 CUDA qualification"
    );
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let runtime = std::env::temp_dir().join(format!("ff-h3-video-qualify-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let mut blas = open_blas(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(true, "MiniMax-H3 video qualify".into())),
        )?;
        ensure!(blas.bf16_row_family(), "base FFN row family");
        let mut budget = H3Budget::sample(&device)?;
        let table = AdalnTable::build(
            &device,
            &mut blas,
            &transformer,
            &manifest,
            &spec,
            &adaln_plan,
        )?;
        budget.charge_device("adaln_table", table.device_bytes())?;
        let visits = crate::prefill::placement_visits(plan.len(), 1)?;
        let dit = crate::backend::with_verbose(true, || {
            Dit::new(
                &device,
                &mut blas,
                &spec,
                (adapter.rank, &layout, &table),
                (
                    Source::new(&transformer, &manifest, device.info.arch.fp16_stored_half()),
                    Some(Source::new(
                        &lora_dir,
                        &lora_manifest,
                        device.info.arch.fp16_stored_half(),
                    )),
                ),
                (Placement::Derived, visits),
                &mut budget,
            )
        })?;
        let chunk = dit.work.chunk;
        ensure!(dit.work.rows == rows, "bound FF_IN rows differ");
        let tail = rows % chunk;
        let shape = |rows| LinearShape {
            rows,
            output,
            input: spec.hidden,
        };
        let mut cached = BTreeMap::new();
        for entry in fs::read_dir(&runtime)? {
            let path = entry?.path();
            if !path
                .file_name()
                .and_then(|v| v.to_str())
                .is_some_and(|name| name.starts_with("dense-v1-") && name.ends_with(".json"))
            {
                continue;
            }
            let record: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
            let descriptor = &record["descriptor"];
            let found: LinearShape = serde_json::from_value(descriptor["shape"].clone())?;
            if found == shape(found.rows) {
                ensure!(
                    descriptor["family"] == true,
                    "cold ordinary FF_IN descriptor"
                );
                let winner: LtAlgorithm = serde_json::from_value(record["algorithm"].clone())?;
                ensure!(
                    cached.insert(found.rows, winner).is_none(),
                    "duplicate cold FF_IN descriptor"
                );
            }
        }
        let family = *cached
            .get(&chunk)
            .context("cold full FF_IN descriptor missing")?;
        for m in [chunk, tail].into_iter().filter(|&n| n > 0) {
            let copies = dit
                .work
                .dense_comparison_views(&device.stream, FF_IN, m, output)?;
            let input = rows_view(
                &dit.work.normed,
                &device.stream,
                0,
                m,
                spec.hidden,
                spec.hidden,
            )?;
            check_qualify_views(m, &input, dit.work.hidden, &copies)?;
            crate::backend::cuda::contracts::no_overlap(
                &copies[0],
                &copies[1],
                "reference stripe",
                "repeat stripe",
            )?;
            let stripe = usize::try_from(copies[0].span_bytes / 2)?;
            let words = m * output;
            let stripes = words.div_ceil(stripe);
            ensure!(
                copies[0].span_bytes == copies[1].span_bytes && stripe <= words,
                "FF_IN comparison capacity"
            );
            let selected = cached.remove(&m).context("cold FF_IN descriptor missing")?;
            let installed = blas.row_family_identity(shape(m))?;
            ensure!(
                installed == family
                    && blas.dense_parent_count(shape(m), true) == 1
                    && blas.dense_parent_count(shape(m), false) == 0,
                "FF_IN family binding at {m} rows"
            );
            println!(
                "H3_VIDEO_GATE_QUALIFY rows={rows} chunk={chunk} tail={tail} m={m} words={words} comparison_elements={stripe} stripes={stripes} selected={selected:?} installed={installed:?}"
            );
        }
        ensure!(cached.is_empty(), "unexpected cold FF_IN extent");
        ensure!(
            blas.dense_parent_count(
                LinearShape {
                    rows: dit.work.rows,
                    output: spec.hidden,
                    input: spec.heads * spec.head_dim,
                },
                false,
            ) == 1,
            "attention-out parent missing"
        );
        println!(
            "H3_VIDEO_GATE_QUALIFY PASS family_parent=1 ordinary_parent=0 attention_out_parent=1"
        );
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&runtime);
    result?;
    cleanup?;
    Ok(())
}

/// A 124-frame 1344x768 request with `phase`'s reference image first, `seed` and `text`.
#[cfg(feature = "cuda")]
fn video_gate_request(
    (base, spec): (&Path, &H3Spec),
    (phase, seed, schedule, text): (usize, u64, (usize, (f64, f64)), &str),
) -> Result<crate::minimax_h3::H3Request> {
    use crate::minimax_h3::prepare_video;
    let (width, height) = (1344, 768);
    let image = crate::serve::image::RgbImage {
        width,
        height,
        pixels: (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                [
                    ((3 * x + y + phase) % 251) as u8,
                    ((x + 5 * y) % 253) as u8,
                    ((7 * x + 11 * y) % 255) as u8,
                ]
            })
            .collect(),
    };
    let encoder = base.join("text_encoder");
    let tokenizer = crate::serve::detok::Shared::load(&encoder)?;
    prepare_video(
        base,
        spec,
        text,
        &[(KeyframeAnchor::First, &image)],
        ((124, seed), schedule),
        (&encoder, &tokenizer),
    )
}

/// The eight requests the resident video gate opens its session with: `prompt` with the
/// first reference image and seed, four times with another, once with another reference
/// image and once with another text.
#[cfg(feature = "cuda")]
fn video_gate_requests(
    (base, spec, schedule): (&Path, &H3Spec, (usize, (f64, f64))),
    prompt: &str,
) -> Result<[crate::minimax_h3::H3Request; 8]> {
    let make = |phase, seed, text| video_gate_request((base, spec), (phase, seed, schedule, text));
    let request_b = make(47, 379, prompt)?;
    Ok([
        make(0, 271, prompt)?,
        request_b.clone(),
        make(0, 379, prompt)?,
        request_b.clone(),
        request_b.clone(),
        request_b.clone(),
        make(47, 379, "a ship passing a stone pier")?,
        request_b,
    ])
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_VIDEO_MODEL, FF_H3_VIDEO_MODE, FF_H3_LORA or FF_HYPERFLOW_MODEL"]
fn resident_video_requests_match_fresh_and_bound_allocations() -> Result<()> {
    use crate::minimax_h3::H3Output;
    use cudarc::driver::sys::{self, CUmemPool_attribute as A};
    crate::test_support::gpu_window("GPU window required")?;
    let base = image_e2e_env("FF_H3_VIDEO_MODEL")?;
    let mode = std::env::var("FF_H3_VIDEO_MODE")?;
    let (model, companion, lora, schedule, spec) = match mode.as_str() {
        "minimax" => (
            base.clone(),
            None,
            Some(image_e2e_env("FF_H3_LORA")?),
            (8, (6.0, 3.0)),
            H3Spec::read(&base)?,
        ),
        "hyperflow" => {
            let component = image_e2e_env("FF_HYPERFLOW_MODEL")?;
            let spec = H3Spec::parse(&serde_json::from_slice(&std::fs::read(
                component.join("config.json"),
            )?)?)?;
            (
                component
                    .parent()
                    .context("HyperFlow model root")?
                    .to_path_buf(),
                Some(base.clone()),
                None,
                (6, (12.0, 3.0)),
                spec,
            )
        }
        _ => anyhow::bail!("FF_H3_VIDEO_MODE must be minimax or hyperflow"),
    };
    let prompt = "a boat passing a stone pier";
    let requests = video_gate_requests((&base, &spec, schedule), prompt)?;
    let runtime = std::env::temp_dir().join(format!("ff-h3-video-resident-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        // Every stage's directory takes the text encoder's calibration of GATE_READER_RATES: one
        // count for the three stages, planted before the render.
        let transformer = model.join(if companion.is_some() {
            "fl2va_int8_convrot"
        } else {
            "transformer"
        });
        let companion_model = companion.as_deref().unwrap_or(&model);
        for dir in [
            companion_model.join("text_encoder"),
            transformer.clone(),
            companion_model.join("vae"),
        ] {
            plant_reader_calibration(&runtime, &dir, GATE_READER_RATES)?;
        }
        let options = crate::RunOptions {
            device: 0,
            runtime_dir: runtime.clone(),
            verbose: true,
        };
        let request_b = &requests[1];
        let mut reference = if let Some(lora) = &lora {
            pipeline::run(&model, lora, request_b, (0, &runtime), None, false)?
        } else {
            pipeline::run_hyperflow(
                (&base, &model.join("fl2va_int8_convrot")),
                request_b,
                (0, &runtime),
                false,
            )?
        };
        reference.video_decoded = Default::default();
        let fresh = &reference.output;
        ensure!(
            (fresh.frames, fresh.height, fresh.width) == (124, 768, 1344)
                && fresh.video.len() == 124 * 768 * 1344 * 3
                && fresh.audio.len() == 2 * fresh.samples
                && fresh.audio.iter().all(|&sample| sample.is_finite()),
            "fresh video extent or PCM"
        );
        // A gate leg posts a bound for the transformer's stage: its record is planted before
        // the session opens, and the session's own probe can only lower it.
        let dit_manifest =
            MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?
                .minimax_h3_manifest(&spec)?;
        if let Some(bound) = posted_stage_bound()? {
            plant_stage_bound(&runtime, &transformer, &dit_manifest, (0.5, bound))?;
            println!(
                "H3_VIDEO_STAGE_BOUND mode={mode} dir=transformer bound_bytes_per_second={bound}"
            );
        }
        // The session is opened with the eight requests it renders: a streamed stage reads
        // each disk layer once per visit of the requests given at open.
        let mut session = VideoSession::open(
            (&model, companion.as_deref()),
            (lora.as_deref(), None),
            &options,
            requests.iter().cloned().map(Ok),
            false,
        )?;
        ensure!(
            session.render(&requests[0])?.video != fresh.video,
            "stale video request control"
        );
        let ctx = crate::backend::cuda::Device::new(0)?.ctx;
        let mut pool = std::ptr::null_mut();
        unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()? };
        let mut bytes = None;
        for request in 2..=8 {
            let mut peak = 0u64;
            unsafe {
                sys::cuMemPoolSetAttribute(
                    pool,
                    A::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                    (&mut peak as *mut u64).cast(),
                )
                .result()?;
            }
            let H3Output { video, audio, .. } = if request == 2 {
                session.render_with_reference(&requests[1], &reference)?
            } else {
                session.render(&requests[request - 1])?
            };
            ensure!(
                video.len() == fresh.video.len()
                    && audio.len() == fresh.audio.len()
                    && audio.iter().all(|&sample| sample.is_finite()),
                "resident video request {request} extent or PCM"
            );
            if request == 3 {
                ensure!(video != fresh.video, "video ignored changed reference");
            } else if request == 7 {
                ensure!(video != fresh.video, "video ignored changed text");
            } else {
                let rgb = video == fresh.video;
                let pcm = pipeline::same_f32_bits(&audio, &fresh.audio);
                if !rgb || !pcm {
                    let rgb_diff = video
                        .iter()
                        .zip(&fresh.video)
                        .filter(|(a, b)| a != b)
                        .count();
                    let pcm_diff = audio
                        .iter()
                        .zip(&fresh.audio)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    anyhow::bail!(
                        "resident video request {request} differs from fresh: RGB {rgb_diff}/{} PCM {pcm_diff}/{}",
                        video.len(),
                        audio.len()
                    );
                }
            }
            drop((video, audio));
            ctx.synchronize()?;
            let (free, total) = ctx.mem_get_info()?;
            let mut used = 0u64;
            unsafe {
                sys::cuMemPoolGetAttribute(
                    pool,
                    A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                    (&mut used as *mut u64).cast(),
                )
                .result()?;
                sys::cuMemPoolGetAttribute(
                    pool,
                    A::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                    (&mut peak as *mut u64).cast(),
                )
                .result()?;
            }
            let host = crate::backend::setup::host_memory(Path::new("/"))?;
            ensure!(
                free >= total / 16
                    && peak <= u64::try_from(total - total / 16)?
                    && bytes.is_none_or(|before| used == before)
                    && host >= 4 << 30,
                "resident video request {request} memory boundary: free={free} used={used} peak={peak} host={host}"
            );
            bytes = Some(used);
            println!(
                "H3_VIDEO_RESIDENT_BOUNDARY mode={mode} request={request} used={used} peak={peak} host={host}"
            );
            if request == 3 {
                let mut different = requests[1].clone();
                different.frames += 17;
                ensure!(
                    session.render(&different).is_err(),
                    "resident video admitted changed geometry"
                );
            }
        }
        println!(
            "H3_VIDEO_RESIDENT PASS mode={mode} requests=8 rgb_exact=true pcm_bits_exact=true media_control=distinct"
        );
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(runtime);
    result?;
    cleanup?;
    Ok(())
}

/// The bound in bytes a second that a gate leg posts in `FF_H3_STAGE_BOUND` (GB/s) for the
/// stage its plan turns on.
fn posted_stage_bound() -> Result<Option<f64>> {
    let Some(posted) = std::env::var_os("FF_H3_STAGE_BOUND") else {
        return Ok(None);
    };
    let posted = posted.to_str().context("FF_H3_STAGE_BOUND is not UTF-8")?;
    let bound: f64 = posted
        .parse()
        .with_context(|| format!("FF_H3_STAGE_BOUND {posted:?}"))?;
    ensure!(
        bound.is_finite() && bound > 0.0,
        "FF_H3_STAGE_BOUND {posted:?}"
    );
    Ok(Some(bound * 1e9))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_VIDEO_MODEL, FF_H3_LORA"]
fn resident_video_planted_slow_bound_pins_the_transformer_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let model = image_e2e_env("FF_H3_VIDEO_MODEL")?;
    let lora = image_e2e_env("FF_H3_LORA")?;
    let spec = H3Spec::read(&model)?;
    let open = |runtime: &Path| -> Result<(VideoSession, (usize, usize, usize))> {
        let options = crate::RunOptions {
            device: 0,
            runtime_dir: runtime.to_path_buf(),
            verbose: true,
        };
        let session = VideoSession::open(
            (&model, None),
            (Some(&lora), None),
            &options,
            [video_gate_request(
                (&model, &spec),
                (47, 379, (8, (6.0, 3.0)), "a boat passing a stone pier"),
            )?]
            .map(Ok),
            false,
        )?;
        let tiers = session
            .dit_tiers()
            .context("transformer without a streaming tier")?;
        Ok((session, tiers))
    };
    let planted =
        std::env::temp_dir().join(format!("ff-h3-video-slow-bound-{}", std::process::id()));
    let own = std::env::temp_dir().join(format!("ff-h3-video-own-rate-{}", std::process::id()));
    std::fs::create_dir(&planted)?;
    std::fs::create_dir(&own)?;
    let result = (|| -> Result<()> {
        // The transformer's record with a slow bound under the 2.84 GB/s its disk tier
        // needs, beside its file set as a probe of a slow drive writes it.
        let dir = model.join("transformer");
        let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
            .minimax_h3_manifest(&spec)?;
        plant_stage_bound(&planted, &dir, &manifest, (0.3, 0.87e9f64))?;
        // Every stage's directory takes the text encoder's calibration of GATE_READER_RATES
        // under each runtime directory: one count for the three stages.
        for runtime in [&planted, &own] {
            for name in ["text_encoder", "transformer", "vae"] {
                plant_reader_calibration(runtime, &model.join(name), GATE_READER_RATES)?;
            }
        }
        let (session, pinned) = open(&planted)?;
        // Frozen 2026-11-27 from the placement price on the gate's recorded MiniMax-H3
        // inputs and on host budgets 3 GB either side, at 1, 2, 4 and 8 readers: host 25 to
        // 49, disk 0 to 23, and more in host memory than on disk.
        ensure!(
            pinned.1 >= 25 && pinned.2 <= 23 && pinned.1 > pinned.2,
            "the planted bound left the transformer at (resident, host, disk) {pinned:?}"
        );
        drop(session);
        // Without the record the transformer streams when its own shards read the 2.84 GB/s
        // its disk tier needs: host 2 at most and disk 48 at least, at every reader count.
        let (session, streamed) = open(&own)?;
        ensure!(
            streamed.1 <= 2 && streamed.2 >= 48,
            "without the record the transformer is at (resident, host, disk) {streamed:?}"
        );
        drop(session);
        println!("H3_VIDEO_SLOW_BOUND PASS pinned={pinned:?} streamed={streamed:?}");
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(&planted).and_then(|()| std::fs::remove_dir_all(&own));
    result?;
    cleanup?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_VIDEO_MODEL, FF_H3_LORA"]
fn resident_video_planted_calibration_takes_the_priced_reader_count_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let model = image_e2e_env("FF_H3_VIDEO_MODEL")?;
    let lora = image_e2e_env("FF_H3_LORA")?;
    let spec = H3Spec::read(&model)?;
    let runtime = std::env::temp_dir().join(format!(
        "ff-h3-video-planted-readers-{}",
        std::process::id()
    ));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        // The text encoder's calibration as a run of 2026-11-29 kept it: eight readers by the
        // rule. The transformer's and the decoder's directories hold records that take four and
        // two readers by the rule: the transformer's supply runs at its own directory's count.
        let calibrated =
            plant_reader_calibration(&runtime, &model.join("text_encoder"), GATE_READER_RATES)?;
        let transformer_calibrated = plant_reader_calibration(
            &runtime,
            &model.join("transformer"),
            [1.52e9, 2.76e9, 3.31e9, 3.40e9],
        )?;
        let decoder_calibrated =
            plant_reader_calibration(&runtime, &model.join("vae"), [1.0e9, 1.9e9, 2.0e9, 2.0e9])?;
        ensure!(
            calibrated == 8 && transformer_calibrated == 4 && decoder_calibrated == 2,
            "the planted calibrations pick {calibrated}, {transformer_calibrated} and {decoder_calibrated} readers"
        );
        let options = crate::RunOptions {
            device: 0,
            runtime_dir: runtime.clone(),
            verbose: true,
        };
        let session = VideoSession::open(
            (&model, None),
            (Some(&lora), None),
            &options,
            [video_gate_request(
                (&model, &spec),
                (47, 379, (8, (6.0, 3.0)), "a boat passing a stone pier"),
            )?]
            .map(Ok),
            false,
        )?;
        let [
            (conditioner, conditioner_disk),
            (transformer, transformer_disk),
        ] = session.supply_readers();
        // The conditioner's supply runs the count the placement prices over the four prices its
        // plan line prints, below the eight its directory's record takes; the transformer's runs
        // at its own record's four.
        ensure!(
            (1..calibrated.min(conditioner_disk)).contains(&conditioner)
                && transformer == transformer_calibrated.min(transformer_disk),
            "the supplies spawned {conditioner} and {transformer} readers over {conditioner_disk} and {transformer_disk} disk layers at calibrations of {calibrated}, {transformer_calibrated} and {decoder_calibrated}"
        );
        println!(
            "H3_VIDEO_READER_COUNT PASS calibrated={calibrated} conditioner={conditioner}/{conditioner_disk} transformer={transformer}/{transformer_disk} transformer_calibrated={transformer_calibrated} decoder_calibrated={decoder_calibrated}"
        );
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(runtime);
    result?;
    cleanup?;
    Ok(())
}

/// Cells (a), (b) and (e). Cell (d) is the contract `image_rgb8` test. Cell (c) has no tau.
/// Captured generated noise is patchified into rows. Posterior epsilon and the reference mix stay NCHW.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE, FF_H3_IMAGE_E2E"]
fn image_e2e_matches_the_frozen_cells() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = image_e2e_env("FF_H3_IMAGE")?;
    let root = image_e2e_env("FF_H3_IMAGE_E2E")?;
    let spec = ImageSpec::read(&model)?;
    image_e2e_geometry(&spec)?;
    image_e2e_noise_equal(&root)?;
    let arm_a = root.join("arm-a");
    let arm_b = root.join("arm-b");
    let mut defects = Vec::new();
    image_e2e_run_teacher(&model, &spec, &arm_a, false, &mut defects)?;
    image_e2e_run_teacher(&model, &spec, &arm_a, true, &mut defects)?;
    let t2i_rgb = image_e2e_run_pass(&model, &arm_a, &arm_b, false, &mut defects)?;
    let edit_rgb = image_e2e_run_pass(&model, &arm_a, &arm_b, true, &mut defects)?;
    let t2i_control = image_e2e_run_control(&model, &arm_a, false)?;
    let edit_control = image_e2e_run_control(&model, &arm_a, true)?;
    let t2i_decision = image_e2e_rgb_decision(&mut defects, "t2i_rgb", t2i_rgb, t2i_control)?;
    let edit_decision = image_e2e_rgb_decision(&mut defects, "edit_rgb", edit_rgb, edit_control)?;
    ensure!(
        defects.is_empty(),
        "H3_IMAGE_E2E_GATE DEFECT cells outside the frozen taus: {defects:?}"
    );
    println!("H3_IMAGE_E2E_GATE PASS cells=a,b,e e_t2i={t2i_decision} e_edit={edit_decision}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window required"]
fn gguf_physical_slots_and_projection_io() -> Result<()> {
    use crate::backend::cuda::weights::DenseStreaming;
    use crate::checkpoint::TensorScope;

    let d = Device::new(0)?;
    let s = &d.stream;
    let fp16 = d.info.arch.fp16_stored_half();
    let word = |v| {
        if fp16 {
            half::f16::from_f32(v).to_bits()
        } else {
            bf16::from_f32(v).to_bits()
        }
    };
    let dir = std::env::temp_dir().join(format!("ff-gguf-half-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let _cleanup = BlockRuntime(dir.clone());
    let mut manifest = TensorManifest {
        entries: BTreeMap::new(),
        resident_bytes: 0,
    };
    let mut bytes = Vec::new();
    let mut add = |name: &str, layer: Option<u32>, shape: Vec<usize>, kind, raw: Vec<u8>| {
        let start = bytes.len();
        bytes.extend_from_slice(&raw);
        manifest.entries.insert(
            name.to_owned(),
            TensorEntry {
                shape,
                dtype: Dtype::BF16,
                shard: "words.gguf".to_owned(),
                load: true,
                bytes: raw.len(),
                data_start: 0,
                data_offsets: [start as u64, bytes.len() as u64],
                scope: TensorScope::Text,
                layer,
                role: name.to_owned(),
                scale_name: None,
                quant: Some(kind),
                swap_halves: false,
            },
        );
    };
    let finite: Vec<_> = (0..=u16::MAX).filter(|w| w & 0x7c00 != 0x7c00).collect();
    add(
        "finite",
        None,
        vec![finite.len()],
        GgmlType::F16,
        finite.iter().flat_map(|w| w.to_le_bytes()).collect(),
    );
    let kinds = [
        [GgmlType::F16, GgmlType::F16],
        [GgmlType::Bf16, GgmlType::Q4_0],
        [GgmlType::Q4_0, GgmlType::Q4_0],
    ];
    let mut order = vec![Vec::new(); 3];
    let mut reference = vec![Vec::new(); 3];
    let mut sizes = [0usize; 3];
    for (layer, pair) in kinds.into_iter().enumerate() {
        for (part, kind) in pair.into_iter().enumerate() {
            let name = format!("model.layers.{layer}.p{part}.weight");
            let value = if part == 0 {
                (layer + 1) as f32
            } else {
                -((layer + 1) as f32)
            };
            let dense: Vec<f32> = (0..1024)
                .map(|i| {
                    if i % 32 == 0 {
                        value
                    } else {
                        0.0f32.copysign(value)
                    }
                })
                .collect();
            let raw = if kind == GgmlType::Q4_0 {
                let mut block = [0x88u8; 18];
                block[..2].copy_from_slice(&half::f16::from_f32(value).to_le_bytes());
                block[2] = 0x89;
                block.repeat(32)
            } else if kind == GgmlType::F16 {
                dense
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                    .collect()
            } else {
                dense
                    .iter()
                    .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
                    .collect()
            };
            sizes[layer] += raw.len();
            add(&name, Some(layer as u32), vec![32, 32], kind, raw);
            reference[layer].extend(dense.into_iter().map(word));
            order[layer].push(name);
        }
    }
    bytes.resize(bytes.len().next_multiple_of(4096), 0);
    fs::write(dir.join("words.gguf"), &bytes)?;
    let mut source = Source::new(&dir, &manifest, fp16);
    let all = source.tensor::<bf16>(s, "finite", finite.len())?;
    ensure!(
        s.clone_dtoh(&all)?.into_iter().map(bf16::to_bits).eq(finite
            .iter()
            .map(|w| word(half::f16::from_bits(*w).to_f32()))),
        "resident finite F16 words"
    );
    for (layer, names) in order.iter().enumerate() {
        for (part, name) in names.iter().enumerate() {
            let weight = source.tensor::<bf16>(s, name, 1024)?;
            let actual = s.clone_dtoh(&weight)?;
            ensure!(
                actual
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(reference[layer][part * 1024..(part + 1) * 1024]
                        .iter()
                        .copied()),
                "resident {name}"
            );
        }
    }
    for pinned in [true, false] {
        let budget = if pinned { sizes.iter().sum() } else { 0 };
        let plan = crate::prefill::DensePlacement::with_allocations(
            &[4096; 3],
            &[4096; 3],
            Some(&sizes),
            8192,
            budget,
            0,
            2,
        )?;
        ensure!(
            plan.slots == [Some(0), Some(1), Some(0)] && plan.host == [pinned; 3],
            "GGUF fixture placement"
        );
        let mut tier = DenseStreaming::new(&dir, &manifest, plan, &d, Some(&order), None, 1)?;
        if pinned {
            for (i, names) in order.iter().enumerate() {
                let mut host = tier.host_layer(i)?.context("missing GGUF pinned layer")?;
                let mut requests = Vec::new();
                for name in names {
                    let entry = &manifest.entries[name];
                    let (dst, rest) = host.split_at_mut(entry.bytes);
                    requests.push(DirectRead {
                        name,
                        entry,
                        dest: dst.as_mut_ptr(),
                        dest_len: dst.len(),
                        cast: weight_fill_cast(fp16, entry),
                    });
                    host = rest;
                }
                source.reader.read_many_direct(&mut requests, 1)?;
            }
        }
        let mut rewrite_bytes = 0;
        for i in [0, 1, 2, 0] {
            tier.begin(i, s)?;
            if fp16 && !pinned && i == 1 {
                rewrite_bytes = sizes[i];
            }
            ensure!(
                tier.disk_rewrite_bytes() == rewrite_bytes,
                "unnecessary or missing disk rewrite for layer {i}"
            );
            let mut actual = vec![0u16; 2048];
            unsafe {
                crate::backend::cuda::copy::dtoh_async(&mut actual, tier.pointer(i, 0, 4096)?, s)?;
            }
            s.synchronize()?;
            tier.end(i, s)?;
            ensure!(
                actual == reference[i],
                "streamed layer {i} pinned={pinned} differs from source oracle"
            );
        }
    }
    let checker = GgufFp16Check::for_source(s, &source)?;
    ensure!(checker.is_some() == fp16, "GGUF FP16 checker selection");
    let weight = source.tensor::<bf16>(s, &order[0][0], 1024)?;
    let bias = s.alloc_zeros::<bf16>(32)?;
    let ops = Ops::new(&d.ctx)?;
    d.finish_upload()?;
    let mut blas = open_blas(
        &d,
        &ops,
        &dir,
        Rc::new(Closure::new(false, "GGUF projection".into())),
    )?;
    let mode = LinearBiasMode::BeforeOutputRound;
    let bias = vector(&bias, s)?;
    blas.prepare_biased(16, 32, 32, bias, mode)?;
    let y = s.alloc_zeros::<bf16>(16 * 32)?;
    let check_projection = |data: &CudaSlice<bf16>, operand: u16| -> Result<Vec<bf16>> {
        let mut host = vec![bf16::from_bits(0); 16 * 32];
        for row in host.as_chunks_mut::<32>().0 {
            row[0] = bf16::from_bits(operand);
        }
        let x = s.clone_htod(&host)?;
        let input = matrix(&x, s, 16, 32)?;
        let output = matrix(&y, s, 16, 32)?;
        let w = matrix(data, s, 32, 32)?;
        blas.linear_biased(w, bias, input, &mut TensorMut(output), mode)?;
        if let Some(check) = &checker {
            let tag = check.register(["tested.projection".to_owned()])?;
            s.memset_zeros(&mut *check.fault.borrow_mut())?;
            let graph = capture_graph(s, false, || check.scan(s, tag, input, output))?;
            graph.launch()?;
            check.finish(s)?;
        }
        Ok(s.clone_dtoh(&y)?)
    };
    ensure!(
        check_projection(&weight, word(1.0))?
            .iter()
            .all(|v| v.to_bits() == word(1.0)),
        "one-hot projection"
    );
    if fp16 {
        let raw = vec![bf16::from_bits(0x3f80); 1024];
        let mutant = s.clone_htod(&raw)?;
        ensure!(
            check_projection(&mutant, 0x3c00)?
                .iter()
                .all(|v| v.to_bits() == word(1.875)),
            "BF16-word control escaped"
        );
        let double = source.tensor::<bf16>(s, &order[1][0], 1024)?;
        for operand in [word(32768.0), 0x7e01] {
            let fault = check_projection(&double, operand)
                .expect_err("FP16 guard accepted an invalid projection");
            ensure!(
                fault.to_string().contains("tested.projection"),
                "wrong guard failure {fault}"
            );
        }
        ensure!(
            check_projection(&weight, word(1.0)).is_ok(),
            "FP16 fault leaked to next execution"
        );
    }
    println!(
        "GGUF_STORAGE_GATE_PASS fp16={fp16} finite=63488 slot_word_diffs=0 placements=resident,host,disk visits=0,1,2,0"
    );
    Ok(())
}
