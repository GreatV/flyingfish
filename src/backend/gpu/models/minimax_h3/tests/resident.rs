use super::*;

#[test]
fn resident_dense_placement_charges_the_next_stage() -> Result<()> {
    let layers = [8; 3];
    let total = 256;
    let fixed = 4;
    let later = 32;
    let free = crate::generate::prefill::device_reserve(total) + fixed + later + 16;
    let host_avail =
        (16usize << 30) + 32 + 8 + crate::generate::prefill::pinned_host_overhead(4096);
    let mut budget = H3Budget::from_measured(free, total, 1, host_avail)?;
    budget.charge_host("prior", 12usize << 30)?;
    let (plan, facts) = super::super::plan_dense_layers(
        (&layers, &layers, 8, fixed, later),
        super::super::Placement::Derived,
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
        super::super::plan_dense_layers(
            (&layers, &layers, 8, fixed, later),
            super::super::Placement::Derived,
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
    use super::super::Placement;
    use super::super::plan_dense_layers;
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
    let spendable_of =
        |rem: usize| rem.saturating_sub(crate::generate::prefill::pinned_host_overhead(rem));
    let host_at_16 = 16 * gib;
    let rem_16 = host_at_16 - crate::generate::prefill::host_reserve(host_at_16);
    let (plan, facts) = place(host_at_16, 2)?;
    assert_eq!(
        (facts.host_budget, plan.host_bytes, plan.disk_bytes),
        (spendable_of(rem_16) - staging, 3 * gib, 0)
    );
    // Tight boundary on a 10 GiB host: host_reserve scales to 2.5 GiB (available / 4).
    let host_10 = 10 * gib;
    let rem_10 = host_10 - crate::generate::prefill::host_reserve(host_10);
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
    use super::super::Placement;
    use super::super::plan_dense_layers;
    let gib = 1usize << 30;
    let mib = 1usize << 20;
    let layers = [gib; 50];
    let largest = 256 << 20;
    let (free, total) = (54 * gib, 80 * gib);
    // The host bytes `charge_dense_placement` charges for a plan.
    let host_charge = |plan: &crate::generate::prefill::DensePlacement| {
        let spawned = 8usize.min(
            plan.slots
                .iter()
                .zip(&plan.host)
                .filter(|(slot, host)| slot.is_some() && !**host)
                .count(),
        );
        plan.host_bytes
            + spawned * (plan.slot_bytes + largest)
            + crate::generate::prefill::pinned_host_overhead(
                plan.host_bytes + spawned * plan.slot_bytes,
            )
    };
    let device_bytes = |plan: &crate::generate::prefill::DensePlacement| {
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
    assert_eq!(
        (budget.device_remaining, budget.host_remaining),
        (11 * gib, 11 * gib)
    );
    budget.release_host(38 * gib)?;
    assert_eq!(
        (budget.device_remaining, budget.host_remaining),
        (49 * gib, 49 * gib)
    );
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
    use super::super::Placement;
    use super::super::plan_dense_layers;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let gib = 1usize << 30;
    let layers = [gib; 256];
    let largest = 256 << 20;
    let budget = H3Budget::sample(&device)?;
    let workers = (budget.spendable_pinned_host() / (gib + largest)).clamp(1, 8);
    let (plan, facts) = plan_dense_layers(
        (&layers, &layers, largest, 0, 0),
        Placement::Derived,
        &budget,
        2,
        workers,
        4,
    )?;
    ensure!(
        plan.resident_bytes > 0 && plan.slot_bytes > 0 && plan.resident_bytes < layers.len() * gib,
        "256 GiB of layers did not cover both resident and streamed sides"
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
        + crate::generate::prefill::pinned_host_overhead(
            plan.host_bytes + spawned * plan.slot_bytes,
        );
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
    use crate::generate::prefill::DenseStage;
    use crate::generate::prefill::StageRates;
    use crate::generate::prefill::try_price_dense_stages;
    const PAGE: usize = 2 << 20;
    let device_total = 23_659_151_360usize;
    let device_reserve = crate::generate::prefill::device_reserve(device_total);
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
            read_cost: &[],
            in_place: false,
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
            read_cost: &[],
            in_place: false,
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
            read_cost: &[],
            in_place: false,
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
    let legacy_host =
        host_initial - crate::generate::prefill::host_reserve(host_initial) - rgb_staging;
    assert_eq!(legacy_host, 48_666_525_696);
    let legacy_priced = try_price_dense_stages(
        false,
        stages,
        (device_limit, legacy_host, PAGE),
        rates,
        0.000_031_110_703_125,
        [4, 4, 4],
        false,
    )?
    .context("legacy L4 E2 plan")?;
    let (legacy_held, _, _) = crate::backend::gpu::models::minimax_h3::pipeline::priced_host_bytes(
        &stages,
        &legacy_priced,
    )?;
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
        rgb_staging + crate::generate::prefill::pinned_host_overhead(rgb_staging),
    )?;
    budget.charge_host("video_request_host", request_host)?;
    let l4_host_budget = budget.spendable_pinned_host();
    assert!(
        legacy_held > l4_host_budget,
        "legacy L4 E2 plan must not fit Packet D host_budget"
    );
    let fixed_priced = try_price_dense_stages(
        false,
        stages,
        (device_limit, l4_host_budget, PAGE),
        rates,
        0.000_031_110_703_125,
        [4, 4, 4],
        false,
    )?
    .context("fixed L4 E2 plan")?;
    let (fixed_held, fixed_pinned, fixed_deferred) =
        crate::backend::gpu::models::minimax_h3::pipeline::priced_host_bytes(
            &stages,
            &fixed_priced,
        )?;
    let fixed_overhead = crate::generate::prefill::pinned_host_overhead(fixed_pinned);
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

    // The 4090 video request and RGB staging are both pending at placement.
    let mut video = stages;
    video[1] = DenseStage {
        device: &[770_703_360; 50],
        source: &[770_703_360; 50],
        visits: 8,
        load_scratch: 308_281_344,
        fill_largest: &[33_554_432; 50],
        fill_workers: 8,
        compute_floor: 0.446_347_581_888_246_64,
        ..stages[1]
    };
    video[2].visits = 28;
    let initial = 47_008_436_224;
    let mut budget = H3Budget::from_measured(24_826_871_808, 25_304_104_960, PAGE, initial)?;
    let pending =
        406_835_712 + rgb_staging + crate::generate::prefill::pinned_host_overhead(rgb_staging);
    budget.charge_host("video_request_host", pending)?;
    let (host, growth) = budget.video_host_budget(pending, || Ok(46_492_434_432))?;
    let priced = try_price_dense_stages(
        false,
        video,
        (9_718_734_848, host, PAGE),
        StageRates {
            pcie: 19_257_781_358.846_63,
            disk: [
                5_634_519_359.244_911,
                5_775_402_466.994_406,
                5_547_927_292.015_066,
            ],
            readers: [5_634_519_359.244_911; 4],
        },
        0.000_030_721_937_5,
        [4, 8, 2],
        false,
    )?
    .context("4090 resident video placement")?;
    let (held, pinned, deferred) = super::super::pipeline::priced_host_bytes(&video, &priced)?;
    let charged = held + crate::generate::prefill::pinned_host_overhead(pinned);
    let needed = budget.host_reserve + pending + charged + 284_090_368;
    assert!(
        needed <= initial,
        "video steady state short by {} bytes",
        needed.saturating_sub(initial)
    );
    assert_eq!(growth, 516_001_792);
    assert_eq!(deferred, 3_514_826_752);
    assert!(priced.keeps_preload_ring);
    assert_eq!(priced.plans[0].host.iter().filter(|&&h| h).count(), 28);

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
            read_cost: &[],
            in_place: false,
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
            read_cost: &[],
            in_place: false,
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
            read_cost: &[],
            in_place: false,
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
        false,
        img_stages,
        (img_dev_limit, img_budget.host_remaining, PAGE),
        img_rates,
        0.0,
        [1, 2, 2],
        false,
    )?
    .context("unpadded 4090 resident-image plan")?;
    let (unpadded_held, unpadded_pinned, unpadded_deferred) =
        crate::backend::gpu::models::minimax_h3::pipeline::priced_host_bytes(
            &img_stages,
            &unpadded_img,
        )?;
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
            && unpadded_held + crate::generate::prefill::pinned_host_overhead(unpadded_pinned)
                > img_budget.host_remaining,
        "2bbe46dfa unpadded 4090 resident-image plan must breach host reserve under measured metadata"
    );
    let img_host_limit = img_budget.spendable_pinned_host();
    let padded_img = try_price_dense_stages(
        false,
        img_stages,
        (img_dev_limit, img_host_limit, PAGE),
        img_rates,
        0.0,
        [1, 2, 2],
        false,
    )?
    .context("padded 4090 resident-image plan")?;
    let (padded_held, padded_pinned, padded_deferred) =
        crate::backend::gpu::models::minimax_h3::pipeline::priced_host_bytes(
            &img_stages,
            &padded_img,
        )?;
    let padded_overhead = crate::generate::prefill::pinned_host_overhead(padded_pinned);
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

    let a4000 = |host, window| -> Result<_> {
        let mut stages = img_stages;
        let fill = [window; 50];
        stages[1].fill_largest = &fill;
        stages[1].visits = 48;
        stages[1].compute_floor = 0.04753540293803419;
        stages[2].visits = 8;
        stages[2].resident_preload_bytes = 25_182_208;
        let rates = StageRates {
            pcie: 26_826_880_413.793_96,
            disk: [2_855_874_209.47, 3_458_284_155.63, 3_573_843_739.33],
            readers: [2_855_874_209.47; 4],
        };
        let plan = try_price_dense_stages(
            true,
            stages,
            (11_698_380_800, host, PAGE),
            rates,
            0.0,
            [1, 2, 2],
            false,
        )?
        .context("A4000")?;
        assert!(plan.keeps_preload_ring);
        Ok(plan.plans[1].host.iter().filter(|&&h| h).count())
    };
    let window = budget_fill::fill_window_bytes(img_dit_fill[0], 4096)?;
    // At 21 pinned blocks the resident decoder retains its preload ring.
    let exact = 19_873_677_312;
    assert_eq!(a4000(19_926_602_277, window)?, 21);
    assert_eq!(a4000(exact, window)?, 21);
    assert_eq!(a4000(exact - 1, window)?, 20);
    assert_eq!(a4000(exact, img_dit_fill[0])?, 18);

    // The tight run's net deficit plus slack, then the two measured pre-placement losses.
    let mut stages = img_stages;
    stages[1].compute_floor = 0.021_432_146_989_402_698;
    let tight = (
        19_439_099_904,
        [1, 4, 2],
        19_552_888_771.406_47,
        [
            495_279_040.305_436_25,
            8_103_400_491.216_68,
            8_190_886_484.710_879,
        ],
    );
    let measured = (
        19_443_294_208,
        [1, 2, 2],
        19_713_726_238.434_265,
        [
            457_702_859.014_100_55,
            7_512_450_465.841_942,
            8_009_255_455.435_405,
        ],
    );
    for (initial, loss, spare, (device, workers, pcie, disk)) in [
        (46_797_451_264, 201_145_856, 81_610_240, tight),
        (47_052_500_992, 310_620_160, 234_690_560, measured),
        (47_052_525_568, 225_865_728, 234_715_136, measured),
    ] {
        let mut budget = H3Budget::from_measured(device_total, device_total, PAGE, initial)?;
        budget.charge_host("image_request_host", img_req_host)?;
        let cost = |budget: &H3Budget| -> Result<usize> {
            let priced = try_price_dense_stages(
                false,
                stages,
                (device, budget.host_tier_budget(), PAGE),
                StageRates {
                    pcie,
                    disk,
                    readers: [disk[0]; 4],
                },
                0.0,
                workers,
                false,
            )?
            .context("resident image placement")?;
            let (held, pinned, _) = super::super::pipeline::priced_host_bytes(&stages, &priced)?;
            Ok(held + crate::generate::prefill::pinned_host_overhead(pinned))
        };
        let opening = budget.host_remaining;
        let stale = cost(&budget)?;
        assert_eq!(opening - stale, spare);
        budget.charge_setup_growth(img_req_host, || Ok(initial as u64 + 1))?;
        assert_eq!(budget.host_remaining, opening);
        let live = || Ok((initial - loss) as u64);
        budget.charge_setup_growth(img_req_host, live)?;
        budget.charge_setup_growth(img_req_host, live)?;
        assert_eq!(budget.host_remaining, opening - loss);
        let selected = cost(&budget)?;
        assert!(selected <= opening - loss);
        if loss > spare {
            assert!(selected < stale);
        }
        if workers == [1, 4, 2] {
            assert_eq!(stale - (opening - loss), 119_535_616);
        }
    }
    let mut pool = H3Budget::from_pool(device_total, device_total, PAGE)?;
    let remaining = (pool.device_remaining, pool.host_remaining);
    pool.charge_setup_growth(0, || panic!("unified pool sampled discrete memory"))?;
    assert_eq!((pool.device_remaining, pool.host_remaining), remaining);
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
    let reserve = crate::generate::prefill::device_reserve(total);
    ensure!(
        available >= reserve,
        "available device memory {available} B is below the resident device reserve {reserve} B"
    );
    Ok(reserve)
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE"]
fn resident_edit_group_matches_independent() -> Result<()> {
    use crate::models::minimax_h3::{ImageReference, ImageRequest, ImageRunOptions, ImageSession};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = image_e2e_env("FF_H3_IMAGE")?;
    let runtime = crate::test_support::TempDir::new("ff-h3-edit")?;
    let options = ImageRunOptions {
        device: 0,
        runtime_dir: runtime.path().to_owned(),
        low_precision_attention: false,
    };
    for dir in ["text_encoder", "transformer_diffusers", "vae_diffusers"] {
        plant_reader_calibration(&runtime, &model.join(dir), GATE_READER_RATES)?;
    }
    let request = |index: usize| {
        let color = if index == 2 { "blue" } else { "red" };
        let mut req = ImageRequest::new(
            format!("a {color} cube on a white table"),
            1024,
            1024,
            41 + index.saturating_sub(2) as u64,
        );
        let phase = usize::from(index == 1) * 97;
        let pixels = (0..1024 * 1024)
            .flat_map(|p| {
                let (x, y) = (p % 1024, p / 1024);
                [
                    (3 * x + y + phase) as u8,
                    (x + 5 * y) as u8,
                    (7 * x + 11 * y) as u8,
                ]
            })
            .collect();
        req.references.push(ImageReference {
            image: crate::media::image::RgbImage {
                width: 1024,
                height: 1024,
                pixels,
            },
        });
        req
    };
    let png = |rgb: &[u8]| -> Result<_> {
        let mut buf = Vec::new();
        crate::media::write_png(&mut buf, 1024, 1024, rgb)?;
        Ok(buf)
    };
    let bits = |v: &[bf16]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut expected = Vec::new();
    let mut reference = Vec::new();
    for index in 0..5 {
        let mut single = ImageSession::open(&model, &options, [Ok(request(index))])?;
        single.render_group(&[&request(index)], |_, image, tap| {
            expected.push((bits(tap), image.values, png(&image.rgb)?));
            Ok(())
        })?;
        reference.append(&mut single.reference_bits);
    }
    assert!(reference.len() == 5 && !reference[0].is_empty() && reference[0] != reference[1]);
    assert!(expected[0].0 != expected[1].0 && expected[0].0 != expected[2].0);
    assert!(expected[0].0 == expected[3].0 && expected[0].2 != expected[3].2);
    let open = |n| {
        ImageSession::open_for(
            &model,
            &options,
            (0..n).map(|i| Ok((request(i), PathBuf::new()))),
            4,
            false,
        )
    };
    let inputs = [0, 1, 2, 3, 4].map(request);
    let refs = inputs.each_ref();
    let mut session = open(5)?;
    let mut done = 0;
    for group in refs.chunks(4) {
        session.render_group(group, |index, image, tap| {
            assert_eq!(index, done % 4);
            let (text, latent, bytes) = &expected[done];
            ensure!(bits(tap) == *text, "edit tap {done}");
            let actual = image.values.into_iter().map(f32::to_bits);
            ensure!(
                actual.eq(latent.iter().map(|x| x.to_bits())),
                "edit latent {done}"
            );
            ensure!(png(&image.rgb)? == *bytes, "edit PNG {done}");
            done += 1;
            Ok(())
        })?;
        session.check_group(false, 3)?;
    }
    assert!(done == 5 && session.reference_bits == reference);
    drop(session);
    let mut control = open(2)?;
    control.swap_edit_features();
    let mut detected = false;
    let err = control
        .render_group(&refs[..2], |_, _, tap| {
            detected = bits(tap) != expected[0].0;
            anyhow::bail!("stop after swapped edit")
        })
        .unwrap_err();
    ensure!(
        detected && format!("{err:#}").contains("stop after swapped edit"),
        "swapped features: {err:#}"
    );
    assert!(control.conditioner_tap().is_none());
    control.check_group(false, 2)?;
    println!(
        "H3_EDIT_GROUP PASS requests={done} towers=3 visits=1 tap=exact reference=exact latent=exact PNG=exact swapped_detected={detected}"
    );
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE"]
fn resident_edit_reference_cache_reuses_canvas_and_matches_fresh() -> Result<()> {
    use crate::models::minimax_h3::{ImageReference, ImageRequest, ImageRunOptions, ImageSession};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = image_e2e_env("FF_H3_IMAGE")?;
    let runtime = crate::test_support::TempDir::new("ff-h3-refcache")?;
    let options = ImageRunOptions {
        device: 0,
        runtime_dir: runtime.path().to_owned(),
        low_precision_attention: false,
    };
    for dir in ["text_encoder", "transformer_diffusers", "vae_diffusers"] {
        plant_reader_calibration(&runtime, &model.join(dir), GATE_READER_RATES)?;
    }
    let pixels_a: Vec<u8> = (0..1024 * 1024)
        .flat_map(|p| {
            let (x, y) = (p % 1024, p / 1024);
            [(3 * x + y) as u8, (x + 5 * y) as u8, (7 * x + 11 * y) as u8]
        })
        .collect();
    let mut pixels_b = pixels_a.clone();
    pixels_b[1024 * 512 * 3 + 512 * 3] ^= 1;
    let make = |pixels: &[u8], seed: u64| {
        let mut req = ImageRequest::new("a red cube on a white table", 1024, 1024, seed);
        req.references.push(ImageReference {
            image: crate::media::image::RgbImage {
                width: 1024,
                height: 1024,
                pixels: pixels.to_vec(),
            },
        });
        req
    };
    let png = |rgb: &[u8]| -> Result<_> {
        let mut buf = Vec::new();
        crate::media::write_png(&mut buf, 1024, 1024, rgb)?;
        Ok(buf)
    };
    let reqs = [
        make(&pixels_a, 41),
        make(&pixels_a, 42),
        make(&pixels_b, 42),
        make(&pixels_a, 43),
    ];
    let mut fresh = ImageSession::open(&model, &options, [Ok(make(&pixels_a, 42))])?;
    let fresh_out = fresh.render(&reqs[1])?;
    let fresh_ref = fresh.reference_bits[0].clone();
    let fresh_png = png(&fresh_out.rgb)?;
    assert_eq!(fresh.reference_encodes(), 1);
    drop(fresh);

    let mut session = ImageSession::open(
        &model,
        &options,
        [
            Ok(make(&pixels_a, 41)),
            Ok(make(&pixels_a, 42)),
            Ok(make(&pixels_b, 42)),
            Ok(make(&pixels_a, 43)),
        ],
    )?;
    let out1 = session.render(&reqs[0])?;
    assert_eq!(session.reference_encodes(), 1);
    let out2 = session.render(&reqs[1])?;
    assert_eq!(session.reference_encodes(), 1);
    let out3 = session.render(&reqs[2])?;
    assert_eq!(session.reference_encodes(), 2);
    let out4 = session.render(&reqs[3])?;
    assert_eq!(session.reference_encodes(), 3);

    ensure!(
        session.reference_bits[1] == fresh_ref,
        "cached reference_bits differ from fresh"
    );
    ensure!(
        out2.values
            .iter()
            .map(|x| x.to_bits())
            .eq(fresh_out.values.iter().map(|x| x.to_bits())),
        "cached latent differs from fresh"
    );
    ensure!(
        png(&out2.rgb)? == fresh_png,
        "cached PNG differs from fresh"
    );
    ensure!(
        session.reference_bits[0] != session.reference_bits[1] && out1.rgb != out2.rgb,
        "independent noise was not re-drawn on cache hit"
    );
    ensure!(
        session.reference_bits[2] != session.reference_bits[1],
        "1-byte pixel perturbation did not invalidate reference cache"
    );
    ensure!(
        session.reference_bits[3] != session.reference_bits[1] && out4.rgb != out2.rgb,
        "evicted reference re-encode did not draw fresh noise"
    );
    println!(
        "H3_EDIT_REFCACHE PASS encodes=3 hit_exact=true noise_independent=true pixel_flip_miss=true out3_rgb_diff={} evicted_miss=true",
        out3.rgb != out2.rgb
    );
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE"]
fn resident_image_group_matches_serial() -> Result<()> {
    use crate::models::minimax_h3::{ImageRequest, ImageRunOptions, ImageSession};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = image_e2e_env("FF_H3_IMAGE")?;
    let runtime = crate::test_support::TempDir::new("ff-h3-group")?;
    let options = ImageRunOptions {
        device: 0,
        runtime_dir: runtime.path().to_owned(),
        low_precision_attention: false,
    };
    for dir in ["text_encoder", "transformer_diffusers", "vae_diffusers"] {
        plant_reader_calibration(&runtime, &model.join(dir), GATE_READER_RATES)?;
    }
    let requests = || {
        [("red", 41), ("blue", 41), ("red", 42)].map(|(color, seed)| {
            ImageRequest::new(format!("a {color} cube on a white table"), 1024, 1024, seed)
        })
    };
    let mut serial = ImageSession::open(&model, &options, requests().into_iter().map(Ok))?;
    let mut expected = Vec::new();
    for request in requests() {
        let image = serial.render(&request)?;
        let tap = serial
            .conditioner_tap()
            .context("missing serial image tap")?
            .to_vec();
        expected.push((image, tap));
    }
    let (visits, reads, uploaded) = serial.conditioner_counts()?;
    println!("H3_IMAGE_SERIAL visits={visits} reads={reads} uploaded={uploaded}");
    ensure!(visits == 3, "serial control visits={visits}");
    let unified = serial.unified_pool()?;
    drop(serial);
    ensure!(
        expected[0].1 != expected[1].1
            && expected[0].1 == expected[2].1
            && expected[0].0.rgb != expected[2].0.rgb,
        "indistinct prompt or seed control"
    );
    let items = requests();
    let refs = items.each_ref();
    let modes: &[bool] = if unified { &[false] } else { &[false, true] };
    for &force_independent in modes {
        let workload = requests()
            .into_iter()
            .chain(requests().into_iter().step_by(2))
            .map(|r| Ok((r, PathBuf::new())));
        let mut session = ImageSession::open_for(&model, &options, workload, 3, force_independent)?;
        let mut completed = 0;
        session.render_group(&refs, |index, image, tap| {
            let (reference, text) = &expected[index];
            ensure!(index == completed, "out of order image");
            ensure!(
                tap.iter()
                    .map(|v| v.to_bits())
                    .eq(text.iter().map(|v| v.to_bits())),
                "conditioner tap changed"
            );
            ensure!(
                image
                    .values
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(reference.values.iter().map(|v| v.to_bits())),
                "latent bits changed"
            );
            ensure!(image.rgb == reference.rgb, "RGB changed");
            completed += 1;
            Ok(())
        })?;
        ensure!(completed == 3, "missing grouped outputs");
        session.check_group(force_independent, 2)?;
        let mut written = 0;
        let error = session
            .render_group(&[refs[0], refs[2]], |index, _, _| {
                ensure!(index == 0, "planted output failure");
                written += 1;
                Ok(())
            })
            .expect_err("missed output failure");
        ensure!(
            written == 1
                && session.conditioner_tap().is_none()
                && format!("{error:#}").contains("group request 2"),
            "group interruption: {error:#}"
        );
        session.check_group(force_independent, 2)?;
        let independent = unified || force_independent;
        println!(
            "H3_IMAGE_GROUP PASS independent={independent} requests={completed} tap_diff=0 latent_diff=0 rgb_diff=0 interrupted_after={written}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE"]
fn resident_image_mixed_lengths_match_independent() -> Result<()> {
    use crate::models::minimax_h3::{ImageLatents, ImageRequest, ImageRunOptions, ImageSession};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = image_e2e_env("FF_H3_IMAGE")?;
    let runtime = crate::test_support::TempDir::new("ff-h3-mixed")?;
    let options = ImageRunOptions {
        device: 0,
        runtime_dir: runtime.path().to_owned(),
        low_precision_attention: false,
    };
    for dir in ["text_encoder", "transformer_diffusers", "vae_diffusers"] {
        plant_reader_calibration(&runtime, &model.join(dir), GATE_READER_RATES)?;
    }
    let lengths = [1usize, 7, 13, 32, 64, 1023, 1024, 1025];
    let request = |n: usize| {
        let prompt = if n == 1 {
            "red".to_owned()
        } else {
            format!("a red cube on a white table{}", " blue".repeat(n - 7))
        };
        ImageRequest::new(prompt, 1024, 1024, 41 + n as u64)
    };
    let order: Vec<_> = lengths
        .into_iter()
        .chain(lengths.into_iter().rev())
        .chain([1])
        .collect();
    let mixed = || {
        ImageSession::open_for(
            &model,
            &options,
            order.iter().map(|&n| Ok((request(n), PathBuf::new()))),
            16,
            false,
        )
    };
    let png = |image: &ImageLatents| -> Result<_> {
        let mut bytes = Vec::new();
        crate::media::write_png(&mut bytes, 1024, 1024, &image.rgb)?;
        Ok(bytes)
    };
    let calibration = || -> Result<_> {
        let mut records = std::collections::BTreeMap::new();
        for entry in std::fs::read_dir(runtime.path())? {
            let path = entry?.path();
            let name = path
                .file_name()
                .context("missing filename")?
                .to_string_lossy();
            if name.ends_with(".json")
                && (name.starts_with("dense-v1-") || name.starts_with("row-family-v1-"))
            {
                records.insert(name.into_owned(), std::fs::read(path)?);
            }
        }
        Ok(records)
    };
    println!("H3_IMAGE_MIXED prime");
    drop(mixed()?);
    let frozen = calibration()?;
    ensure!(!frozen.is_empty(), "missing mixed calibration");
    let mut expected = std::collections::BTreeMap::new();
    for n in lengths {
        println!("H3_IMAGE_MIXED single L={n}");
        let mut session = ImageSession::open(&model, &options, [Ok(request(n))])?;
        session.capture = Some(Vec::new());
        session.render_group(&[&request(n)], |_, image, tap| {
            ensure!(
                tap.len() == n * 5120 && tap.iter().all(|v| v.is_finite()),
                "tokenizer or tap L={n}"
            );
            expected.insert(
                n,
                (
                    png(&image)?,
                    image.values,
                    tap.to_vec(),
                    Vec::new(),
                    serde_json::Value::Null,
                ),
            );
            Ok(())
        })?;
        let (steps, receipt) = session
            .capture
            .take()
            .and_then(|mut v| v.pop())
            .context("missing single trace")?;
        ensure!(
            steps.len() == 6 && steps.iter().all(|v| !v.is_empty()),
            "step count L={n}"
        );
        let item = expected.get_mut(&n).context("missing independent image")?;
        item.3 = steps;
        item.4 = receipt;
    }
    let mut control = None;
    let mut removed = 0;
    for (name, bytes) in &frozen {
        let record: serde_json::Value = serde_json::from_slice(bytes)?;
        if record["anchor_rows"] == 4097 {
            std::fs::remove_file(runtime.path().join(name))?;
            removed += 1;
            if record["descriptor"]["shape"]["rows"] == 4103 {
                control = Some((name, record));
            }
        }
    }
    println!("H3_IMAGE_MIXED warm removed={removed}");
    let mut session = mixed()?;
    let restored = calibration()?;
    ensure!(restored.len() == frozen.len(), "calibration count changed");
    for (name, bytes) in &frozen {
        let actual = restored.get(name).context("missing rebuilt record")?;
        if actual != bytes {
            let mut prior: serde_json::Value = serde_json::from_slice(bytes)?;
            let new: serde_json::Value = serde_json::from_slice(actual)?;
            ensure!(prior["anchor_rows"] == 4097, "rewrote {name}");
            prior["fill_seconds"] = new["fill_seconds"].clone();
            ensure!(prior == new, "anchor replay changed {name}");
        }
    }
    let same = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|v| v.to_bits())
            .eq(b.iter().map(|v| v.to_bits()))
    };
    let mut completed = 0;
    for group in order.chunks(16) {
        let items: Vec<_> = group.iter().map(|&n| request(n)).collect();
        let refs: Vec<_> = items.iter().collect();
        session.capture = Some(Vec::new());
        session.render_group(&refs, |index, image, tap| {
            let n = group[index];
            let (bytes, values, text, _, _) = &expected[&n];
            ensure!(
                tap.iter()
                    .map(|v| v.to_bits())
                    .eq(text.iter().map(|v| v.to_bits())),
                "tap bits L={n}"
            );
            ensure!(same(&image.values, values), "latent bits L={n}");
            ensure!(png(&image)? == *bytes, "PNG bytes L={n}");
            completed += 1;
            Ok(())
        })?;
        let traces = session.capture.take().context("missing group trace")?;
        ensure!(traces.len() == group.len(), "group trace count");
        for (&n, (steps, receipt)) in group.iter().zip(traces) {
            let (_, _, _, reference, plans) = &expected[&n];
            ensure!(
                plans == &receipt,
                "projection plans L={n} expected={plans} actual={receipt}"
            );
            ensure!(steps.len() == 6, "step count L={n}");
            for (step, (a, b)) in steps.iter().zip(reference).enumerate() {
                ensure!(same(a, b), "Euler bits L={n} step={step}");
            }
            println!(
                "H3_IMAGE_MIXED L={n} blocks={} plans_diff=0 tap_diff=0 steps_diff=0 latent_diff=0 png_diff=0",
                plans["blocks"]
            );
        }
        session.check_group(false, lengths.len())?;
    }
    session.mixed_control()?;
    ensure!(
        completed == order.len() && restored == calibration()?,
        "image count or calibration changed"
    );
    drop(session);
    let (name, prior) = control.context("missing L=7 anchor reuse")?;
    std::fs::remove_file(runtime.path().join(name))?;
    crate::backend::gpu::ops::blas::cuda::REJECT_ANCHOR.set(true);
    drop(ImageSession::open(&model, &options, [Ok(request(7))])?);
    let full: serde_json::Value =
        serde_json::from_slice(&std::fs::read(runtime.path().join(name))?)?;
    ensure!(
        full["anchor_rejection"][0] == prior["algorithm"]
            && full["anchor_rejection"][1] == "unsupported target plan"
            && full["anchor_rows"].is_null()
            && full["minimum_of"] == 5
            && full["medians_ms"].as_array().is_some_and(|v| v.len() > 1),
        "invalid anchor did not trigger full calibration"
    );
    println!("H3_IMAGE_MIXED rejected anchor L=7 recalibrated {name}");
    println!(
        "H3_IMAGE_MIXED PASS images={completed} lengths={} calibration={}",
        lengths.len(),
        frozen.len()
    );
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE"]
fn resident_image_request_two_matches_fresh_and_bounds_allocations() -> Result<()> {
    use crate::models::minimax_h3::ImageReference;
    use crate::models::minimax_h3::ImageRequest;
    use crate::models::minimax_h3::ImageRunOptions;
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
            .minimax_h3_conditioner_manifest(
                &text_spec,
                crate::models::minimax_h3::TEXT_ENCODER_LAYER,
            )?;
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
                        image: crate::media::image::RgbImage {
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
                crate::backend::gpu::weights::IN_PLACE_ON_TWO_POOLS
                    .store(false, std::sync::atomic::Ordering::SeqCst);
            }
            let (default, default_tap) =
                super::super::pipeline::image_pass(&model, &options, &make_request(true), None)?;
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
            let (fresh, fresh_tap) = if in_place_forced {
                crate::backend::gpu::weights::IN_PLACE_ON_TWO_POOLS
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                let (forced, forced_tap) = super::super::pipeline::image_pass(
                    &model,
                    &options,
                    &make_request(true),
                    None,
                )?;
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
                (forced, forced_tap)
            } else {
                (default, default_tap)
            };
            let request_at = |number: usize| {
                let mut request = make_request(true);
                match number {
                    1 => request.seed -= 1,
                    3 if edit => request.references = make_request(false).references,
                    3 | 7 => request.prompt = make_request(false).prompt,
                    _ => {}
                }
                request
            };
            let workload = (1..=8).map(|number| Ok(request_at(number)));
            let mut resident = super::super::ImageSession::open(&model, &options, workload)?;
            let first = resident.render(&request_at(1))?;
            resident.check_shared(1, &request_at)?;
            ensure!(
                first.rgb != fresh.rgb,
                "resident stale-request control matched the fresh output"
            );
            drop(first);
            let mut counts = resident.conditioner_counts()?;
            ensure!(counts.0 == 1, "first image skipped conditioning");
            let device = crate::backend::gpu::Device::new(0)?;
            let ctx = &device.ctx;
            let mut boundary_bytes = None;
            let mut latent_bits_exact = true;
            for request_number in 2..=8 {
                crate::backend::gpu::reset_default_mem_pool_peak(ctx)?;
                let got = resident.render(&request_at(request_number))?;
                resident.check_shared(request_number, &request_at)?;
                let after = resident.conditioner_counts()?;
                let tap = resident
                    .conditioner_tap()
                    .context("missing image conditioner tap")?;
                let same_tap = || {
                    tap.iter()
                        .map(|x| x.to_bits())
                        .eq(fresh_tap.iter().map(|x| x.to_bits()))
                };
                if request_number == 2 {
                    ensure!(
                        after == counts && same_tap(),
                        "image hit changed tap, forwards, reads or uploads"
                    );
                } else {
                    ensure!(
                        after.0 == counts.0 + 1,
                        "stale image conditioning on request {request_number}"
                    );
                }
                println!(
                    "H3_IMAGE_CONDITIONER edit={edit} request={request_number} forwards={} reads={} uploaded_bytes={}",
                    after.0, after.1, after.2
                );
                counts = after;
                if matches!(request_number, 3 | 7) {
                    ensure!(
                        !same_tap(),
                        "unchanged image conditioner tap at request {request_number}"
                    );
                    ensure!(
                        got.rgb != fresh.rgb,
                        "resident image ignored change at request {request_number}"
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
                let (used, peak) = crate::backend::gpu::default_mem_pool_peak(ctx)?;
                ensure!(
                    peak <= u64::try_from(total - reserve)?,
                    "resident request {request_number} exhausted the device reserve: available={available}, pool_peak={peak}, total={total}"
                );
                ensure!(
                    boundary_bytes.is_none_or(|baseline| used == baseline),
                    "resident request {request_number} changed live allocation bytes: {used} vs {boundary_bytes:?}"
                );
                boundary_bytes = Some(used);
                let host_remaining = crate::backend::setup::resident_headroom(
                    Path::new("/"),
                    device.info.arch == crate::backend::setup::DeviceArchitecture::Cuda(121),
                )?;
                ensure!(
                    host_remaining >= 4 << 30,
                    "resident request {request_number} exhausted host headroom: {host_remaining}"
                );
                println!(
                    "H3_IMAGE_RESIDENT_BOUNDARY edit={edit} request={request_number} available={available} used={used} pool_peak={peak} host_remaining={host_remaining}"
                );
                if request_number == 4 {
                    let mut outside = make_request(true);
                    outside.width += 1;
                    ensure!(
                        resident.render(&outside).is_err(),
                        "resident admitted a different output extent"
                    );
                    ensure!(
                        resident.conditioner_tap().is_none(),
                        "rejected shape retained image entry"
                    );
                }
                if request_number == 5 {
                    resident.abort_after_conditioner = true;
                    let aborted = resident.render(&request_at(7));
                    ensure!(
                        aborted.is_err() && !resident.abort_after_conditioner,
                        "missed image conditioner abort"
                    );
                    ensure!(
                        resident.conditioner_tap().is_none(),
                        "abort retained image entry"
                    );
                    let aborted_counts = resident.conditioner_counts()?;
                    ensure!(
                        aborted_counts.0 == counts.0 + 1,
                        "aborted text skipped conditioning"
                    );
                    counts = aborted_counts;
                }
            }
            ensure!(counts.0 == 8, "resident image forward count");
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

/// A 124-frame 1344x768 request with `phase`'s reference image first, `seed` and `text`.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn video_gate_request(
    (base, spec): (&Path, &H3Spec),
    (phase, seed, schedule, text): (usize, u64, (usize, (f64, f64)), &str),
) -> Result<crate::models::minimax_h3::H3Request> {
    use crate::models::minimax_h3::prepare_video;
    let (width, height) = (1344, 768);
    let image = crate::media::image::RgbImage {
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
    let tokenizer = crate::format::detok::Shared::load(&encoder)?;
    prepare_video(
        base,
        spec,
        text,
        &[(KeyframeAnchor::First, &image)],
        ((124, seed), schedule),
        (&encoder, &tokenizer),
    )
}

/// The first two requests differ only by seed. The third changes only the reference pixels.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn video_gate_requests(
    (base, spec, schedule): (&Path, &H3Spec, (usize, (f64, f64))),
    prompt: &str,
) -> Result<[crate::models::minimax_h3::H3Request; 8]> {
    let make = |phase, seed, text| video_gate_request((base, spec), (phase, seed, schedule, text));
    let request_b = make(47, 379, prompt)?;
    Ok([
        make(47, 271, prompt)?,
        request_b.clone(),
        make(0, 379, prompt)?,
        request_b.clone(),
        request_b.clone(),
        request_b.clone(),
        make(47, 379, "a ship passing a stone pier")?,
        request_b,
    ])
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_VIDEO_MODEL, FF_H3_VIDEO_MODE, FF_H3_LORA or FF_HYPERFLOW_MODEL"]
fn resident_video_requests_match_fresh_and_bound_allocations() -> Result<()> {
    use crate::models::minimax_h3::H3Output;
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
    // The HyperFlow gate names the component the session's rule picks for the device: the fresh
    // reference and the planted calibrations read that component.
    let transformer = if companion.is_some() {
        image_e2e_env("FF_HYPERFLOW_MODEL")?
    } else {
        model.join("transformer")
    };
    let prompt = "a boat passing a stone pier";
    let requests = video_gate_requests((&base, &spec, schedule), prompt)?;
    let runtime = std::env::temp_dir().join(format!("ff-h3-video-resident-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        // Every stage's directory takes the text encoder's calibration of GATE_READER_RATES: one
        // count for the three stages, planted before the render.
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
            pipeline::run_hyperflow((&base, &transformer), request_b, (0, &runtime), false)?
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
        let device = crate::backend::gpu::Device::new(0)?;
        let ctx = &device.ctx;
        let mut bytes = None;
        let tap = session.conditioner_tap()?.to_vec();
        let same_tap = |other: &[half::bf16]| {
            tap.iter()
                .map(|x| x.to_bits())
                .eq(other.iter().map(|x| x.to_bits()))
        };
        let mut counts = session.conditioner_counts()?;
        ensure!(counts.0 == 1, "first request skipped conditioning");
        for request in 2..=8 {
            crate::backend::gpu::reset_default_mem_pool_peak(ctx)?;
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
            let after = session.conditioner_counts()?;
            if request == 2 {
                ensure!(
                    after == counts && same_tap(session.conditioner_tap()?),
                    "same prompt changed tap, forwards, reads or uploads"
                );
            } else {
                ensure!(
                    after.0 == counts.0 + 1,
                    "request {request} reused stale conditioning"
                );
            }
            println!(
                "H3_VIDEO_CONDITIONER request={request} forwards={} reads={} uploaded_bytes={}",
                after.0, after.1, after.2
            );
            counts = after;
            if request == 3 {
                // A key omitting pixels would return the previous tap.
                ensure!(
                    requests[1].token_ids == requests[2].token_ids
                        && requests[1].grids == requests[2].grids
                        && !same_tap(session.conditioner_tap()?),
                    "pixel-blind key did not discriminate"
                );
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
            let (raw_free, _) = ctx.mem_get_info()?;
            let (available, total, _) = device.pool_memory()?;
            let reserve = check_resident_device_reserve(available, total).with_context(|| {
                format!("resident video request {request} memory boundary: raw_free={raw_free}")
            })?;
            let (used, peak) = crate::backend::gpu::default_mem_pool_peak(ctx)?;
            let host = crate::backend::setup::resident_headroom(
                Path::new("/"),
                device.info.arch == crate::backend::setup::DeviceArchitecture::Cuda(121),
            )?;
            ensure!(
                peak <= u64::try_from(total - reserve)?
                    && bytes.is_none_or(|before| used == before)
                    && host >= 4 << 30,
                "resident video request {request} memory boundary: raw_free={raw_free} available={available} used={used} peak={peak} host={host}"
            );
            bytes = Some(used);
            println!(
                "H3_VIDEO_RESIDENT_BOUNDARY mode={mode} request={request} used={used} peak={peak} host={host} raw_free={raw_free} available={available} reserve={reserve}"
            );
            if request == 4 {
                let mut different = requests[1].clone();
                different.frames += 17;
                ensure!(
                    session.render(&different).is_err(),
                    "resident video admitted changed geometry"
                );
                ensure!(
                    session.conditioner_tap().is_err(),
                    "rejected shape retained conditioner entry"
                );
            }
            if request == 5 {
                session.abort_after_conditioner = true;
                let aborted = session.render(&requests[6]);
                ensure!(
                    aborted.is_err() && !session.abort_after_conditioner,
                    "missed conditioner abort"
                );
                ensure!(
                    session.conditioner_tap().is_err(),
                    "abort retained conditioner entry"
                );
                let aborted_counts = session.conditioner_counts()?;
                ensure!(
                    aborted_counts.0 == counts.0 + 1,
                    "aborted text skipped conditioning"
                );
                counts = aborted_counts;
            }
        }
        println!(
            "H3_VIDEO_RESIDENT PASS mode={mode} component={} requests=8 rgb_exact=true pcm_bits_exact=true media_control=distinct",
            transformer
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("transformer")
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
fn one_pool_pinned_direction(
    dit: (usize, usize, usize),
    conditioner: (usize, usize, usize),
) -> bool {
    dit.0 > conditioner.0
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_VIDEO_MODEL, FF_H3_LORA"]
fn resident_video_planted_slow_bound_pins_the_transformer_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let model = image_e2e_env("FF_H3_VIDEO_MODEL")?;
    let lora = image_e2e_env("FF_H3_LORA")?;
    let spec = H3Spec::read(&model)?;
    let open = |runtime: &Path| -> Result<VideoSession> {
        let options = crate::RunOptions {
            device: 0,
            runtime_dir: runtime.to_path_buf(),
            verbose: true,
        };
        VideoSession::open(
            (&model, None),
            (Some(&lora), None),
            &options,
            [video_gate_request(
                (&model, &spec),
                (47, 379, (8, (6.0, 3.0)), "a boat passing a stone pier"),
            )?]
            .map(Ok),
            false,
        )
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
        let session = open(&planted)?;
        let unified_pool = session.unified_pool()?;
        let pinned_conditioner = session.conditioner_tiers();
        let pinned = if unified_pool {
            session.dit_tiers().unwrap_or((spec.layers, 0, 0))
        } else {
            session
                .dit_tiers()
                .context("transformer without a streaming tier")?
        };
        drop(session);
        if unified_pool {
            // 2026-12-12: One-pool form written after the sm121 unified-memory result. On one pool
            // `host_tier_budget()` is zero; the slow bound pins transformer layers in the single
            // resident pool instead of a pinned host tier, displacing conditioner layers to disk.
            ensure!(
                pinned.1 == 0 && pinned_conditioner.1 == 0,
                "one-pool slow bound populated a host tier: transformer={pinned:?} conditioner={pinned_conditioner:?}"
            );
            ensure!(
                one_pool_pinned_direction(pinned, pinned_conditioner),
                "the planted bound left one-pool transformer={pinned:?} conditioner={pinned_conditioner:?}"
            );
        } else {
            // Frozen 2026-11-27 from the placement price on the gate's recorded MiniMax-H3
            // inputs and on host budgets 3 GB either side, at 1, 2, 4 and 8 readers: host 25 to
            // 49, disk 0 to 23, and more in host memory than on disk.
            ensure!(
                pinned.1 >= 25 && pinned.2 <= 23 && pinned.1 > pinned.2,
                "the planted bound left the transformer at (resident, host, disk) {pinned:?}"
            );
        }
        // Without the record the transformer streams when its own shards read the 2.84 GB/s
        // its disk tier needs: host 2 at most and disk 48 at least, at every reader count.
        let session = open(&own)?;
        let streamed_conditioner = session.conditioner_tiers();
        let streamed = session
            .dit_tiers()
            .context("transformer without a streaming tier")?;
        drop(session);
        if unified_pool {
            ensure!(
                streamed.1 == 0 && streamed_conditioner.1 == 0,
                "one-pool own-rate arm populated a host tier: transformer={streamed:?} conditioner={streamed_conditioner:?}"
            );
            ensure!(
                !one_pool_pinned_direction(streamed, streamed_conditioner),
                "control failed: own-rate arm satisfied one-pool pinned direction transformer={streamed:?} conditioner={streamed_conditioner:?}"
            );
            ensure!(
                streamed.2 > 0 && pinned.0 > streamed.0 && pinned.2 < streamed.2,
                "one-pool slow bound did not shift transformer off disk: pinned={pinned:?} streamed={streamed:?}"
            );
            println!(
                "H3_VIDEO_SLOW_BOUND PASS pool=unified pinned={pinned:?} pinned_conditioner={pinned_conditioner:?} streamed={streamed:?} streamed_conditioner={streamed_conditioner:?} control=FAIL_AS_REQUIRED"
            );
        } else {
            ensure!(
                streamed.1 <= 2 && streamed.2 >= 48,
                "without the record the transformer is at (resident, host, disk) {streamed:?}"
            );
            println!("H3_VIDEO_SLOW_BOUND PASS pinned={pinned:?} streamed={streamed:?}");
        }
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
        // The text encoder and transformer both probe eight full windows.
        let calibrated =
            plant_reader_calibration(&runtime, &model.join("text_encoder"), GATE_READER_RATES)?;
        let transformer_calibrated =
            plant_reader_calibration(&runtime, &model.join("transformer"), GATE_READER_RATES)?;
        let decoder_calibrated =
            plant_reader_calibration(&runtime, &model.join("vae"), [1.0e9, 1.9e9, 2.0e9, 2.0e9])?;
        ensure!(
            calibrated == 8 && transformer_calibrated == 8 && decoder_calibrated == 2,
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
        let prices = session
            .reader_prices
            .context("missing conditioner reader prices")?;
        let ring = prices.iter().any(|p| p.ring == Some(true));
        let eligible = prices.iter().filter(|p| p.ring == Some(ring));
        let least = eligible
            .clone()
            .filter_map(|p| p.seconds)
            .min_by(f64::total_cmp)
            .context("no feasible conditioner reader count")?;
        let winner = eligible
            .filter(|p| p.seconds.is_some_and(|s| s <= 1.05 * least))
            .map(|p| p.workers)
            .min()
            .context("no conditioner reader count within 5%")?;
        let matches = |readers| {
            readers == winner.min(conditioner_disk)
                && transformer == transformer_calibrated.min(transformer_disk)
        };
        let wrong = if conditioner == 1 { 2 } else { 1 };
        ensure!(
            matches(conditioner) && !matches(wrong),
            "conditioner prices {prices:?} picked {winner}, the supplies spawned {conditioner} and {transformer} readers over {conditioner_disk} and {transformer_disk} disk layers at calibrations of {calibrated}, {transformer_calibrated} and {decoder_calibrated}"
        );
        println!(
            "H3_VIDEO_READER_COUNT PASS priced={winner} rejected={wrong} calibrated={calibrated} conditioner={conditioner}/{conditioner_disk} transformer={transformer}/{transformer_disk} transformer_calibrated={transformer_calibrated} decoder_calibrated={decoder_calibrated}"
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
    use crate::backend::gpu::weights::DenseStreaming;
    use crate::format::checkpoint::TensorScope;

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
        let plan = crate::generate::prefill::DensePlacement::with_allocations(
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
                        finite: None,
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
                crate::backend::gpu::copy::dtoh_async(&mut actual, tier.pointer(i, 0, 4096)?, s)?;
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
