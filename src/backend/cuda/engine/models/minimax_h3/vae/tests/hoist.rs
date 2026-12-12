use super::super::*;

#[test]
fn hoist_admission_skips_where_the_arena_starves_the_pinned_tier() -> Result<()> {
    let total = 4_847_660_208usize;
    // Arena alone fits in remaining spendable host RAM, but arena + pinned tier does not.
    let constrained = total + 1;
    ensure!(
        constrained >= total && !hoist_fits(constrained, total)?,
        "constrained budget admitted the hoist"
    );
    ensure!(
        hoist_fits(total.saturating_mul(2), total)?,
        "healthy budget skipped the hoist"
    );
    Ok(())
}

/// One pool: a forced stream keeps two block slots, takes its blocks from the disk tier and holds
/// the staging of its readers beside the slots, one reader a block at most, each reader a slot of
/// the published block and a bounce buffer of the largest published tensor; a device budget that
/// fits the slots and a staging sized by the narrowed block is refused; a derived placement that
/// cannot hold every block is still refused. Two pools: the streamed blocks are pinned in host
/// memory, that tier is the charge, and no block stays on disk.
#[test]
fn video_weight_plan_streams_from_disk_only_on_one_pool() -> Result<()> {
    use super::super::video_weight_plan;
    use crate::backend::cuda::engine::models::minimax_h3::Placement;
    use crate::generate::prefill::pinned_host_overhead;
    let mib = 1usize << 20;
    let gib = 1usize << 30;
    const BLOCKS: usize = 8;
    let block = 48 * mib;
    let sizes = [block; BLOCKS];
    // Every block is published as F32 and narrowed to BF16 on the device.
    let source = [2 * block; BLOCKS];
    let largest_source = 40 * mib;
    let blocks = sizes.len();
    let total = blocks * block;
    let staged = |readers: usize| {
        readers * (2 * block + largest_source) + pinned_host_overhead(readers * 2 * block)
    };
    let plan_of = |mode, free, workers, budget: &H3Budget| {
        video_weight_plan(
            (&sizes, &source, largest_source, mode, free, workers),
            budget,
        )
    };
    // One pool, forced stream: every block on disk, two slots, the staging of two readers.
    let pool = H3Budget::from_pool(4 * gib, 8 * gib, 1)?;
    let (plan, host) = plan_of(Placement::Streamed, 4 * gib, 2, &pool)?;
    assert_eq!(
        (
            plan.resident_bytes,
            plan.disk_bytes,
            plan.host_bytes,
            plan.slot_bytes
        ),
        (0, total, 0, block)
    );
    assert_eq!(
        plan.slots,
        (0..blocks).map(|i| Some(i % 2)).collect::<Vec<_>>()
    );
    assert_eq!(host, staged(2));
    // Eight readers spawn one a block.
    let (_, eight) = plan_of(Placement::Streamed, 4 * gib, 8, &pool)?;
    assert_eq!(eight, staged(8));
    // The slots and the staging fit together or the plan is refused.
    let tight = 2 * block + staged(2);
    assert!(plan_of(Placement::Streamed, tight, 2, &pool).is_ok());
    assert!(plan_of(Placement::Streamed, tight - 1, 2, &pool).is_err());
    assert!(plan_of(Placement::Streamed, 2 * block - 1, 2, &pool).is_err());
    // The staging of a reader sized by the narrowed block is below the published one, and the
    // device budget that fits it is refused.
    let narrowed = |readers: usize| readers * 2 * block + pinned_host_overhead(readers * block);
    assert!(staged(2) > narrowed(2));
    assert!(plan_of(Placement::Streamed, 2 * block + narrowed(2), 2, &pool).is_err());
    // One pool, derived: every block resident without a charge, one byte short refused.
    let (plan, host) = plan_of(Placement::Derived, total, 0, &pool)?;
    assert_eq!(
        (plan.resident_bytes, plan.disk_bytes, plan.slot_bytes),
        (total, 0, 0)
    );
    assert_eq!(host, 0);
    assert!(plan_of(Placement::Derived, total - 1, 0, &pool).is_err());
    // Two pools, forced stream: the blocks pinned in host memory, the tier is the charge.
    let two = H3Budget::from_measured(4 * gib, 8 * gib, 1, 16 * gib)?;
    let (plan, host) = plan_of(Placement::Streamed, 4 * gib, 2, &two)?;
    assert_eq!(
        (
            plan.resident_bytes,
            plan.disk_bytes,
            plan.host_bytes,
            plan.slot_bytes
        ),
        (0, 0, total, block)
    );
    assert_eq!(host, total);
    // Two pools with a host tier short of the blocks: disk bytes, refused.
    let short = H3Budget::from_measured(4 * gib, 8 * gib, 1, 1280 * mib)?;
    assert!(short.host_remaining < total);
    assert!(plan_of(Placement::Streamed, 4 * gib, 2, &short).is_err());
    Ok(())
}
