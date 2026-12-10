use super::*;

#[test]
fn tree_budget_limits_rows_depth_roots_and_physical_slots() {
    let parents = [-1, 0, 0, 1];
    let positions = [100, 101, 101, 102];
    let step = Step {
        rows: 4,
        input: Input::Ids,
        head: Head::All,
        mask: Mask::Tree {
            parents: &parents,
            positions: &positions,
        },
    };
    assert!(SpecBudget::Tree16.check_tree(step, 100, 104).is_ok());
    assert!(SpecBudget::Chain.check_tree(step, 100, 104).is_err());
    assert!(SpecBudget::Tree16.check_tree(step, 100, 103).is_err());
    let roots = [-1, 0, -1, 1];
    assert!(
        SpecBudget::Tree16
            .check_tree(
                Step {
                    mask: Mask::Tree {
                        parents: &roots,
                        positions: &positions
                    },
                    ..step
                },
                100,
                104
            )
            .is_err()
    );
    let chain: Vec<_> = (0..9).map(|i| i - 1).collect();
    let deep: Vec<_> = (100..109).collect();
    assert!(
        SpecBudget::Tree16
            .check_tree(
                Step {
                    rows: 9,
                    mask: Mask::Tree {
                        parents: &chain,
                        positions: &deep
                    },
                    ..step
                },
                100,
                128
            )
            .is_err()
    );
    assert_eq!(SpecBudget::Tree64.workspace_rows(8), 64);
    assert_eq!(SpecBudget::Tree64.workspace_rows(64), 64);
    assert_eq!(SpecBudget::Tree64.workspace_rows(256), 256);
    assert_eq!(SpecBudget::Chain.workspace_rows(8), 8);
}

#[test]
fn verification_accepts_128_rows_and_rejects_cycles() {
    let parents: Vec<i32> = (0..128).map(|i| i - 1).collect();
    let positions: Vec<usize> = (0..128).collect();
    let step = Step {
        rows: 128,
        input: Input::Ids,
        head: Head::All,
        mask: Mask::Tree {
            parents: &parents,
            positions: &positions,
        },
    };
    let declared = std::collections::BTreeSet::from([128]);
    assert!(step.check(128, 128, &declared).is_ok());
    assert!(step.check(127, 128, &declared).is_err());
    let mut invalid = parents.clone();
    invalid[64] = 64;
    assert!(
        Step {
            mask: Mask::Tree {
                parents: &invalid,
                positions: &positions
            },
            ..step
        }
        .check(128, 128, &declared)
        .is_err()
    );
}

#[test]
fn one_pool_needs_an_integrated_device_with_pageable_access_and_equal_totals() -> Result<()> {
    let gib = 1u64 << 30;
    // A discrete device stops at INTEGRATED = 0: its totals are never compared.
    assert!(!setup::unified_pool_from(
        (false, false, false),
        (24 * gib, 64 * gib)
    )?);
    // GB10: cuDeviceTotalMem and MemTotal are both 129453047808 B.
    assert!(setup::unified_pool_from(
        (true, true, true),
        (129_453_047_808, 129_453_047_808)
    )?);
    for (pageable_access, host_page_tables) in [(false, true), (true, false)] {
        assert!(
            setup::unified_pool_from(
                (true, pageable_access, host_page_tables),
                (129_453_047_808, 129_453_047_808),
            )
            .is_err()
        );
    }
    // Equal within a sixteenth.
    assert!(setup::unified_pool_from(
        (true, true, true),
        (120 * gib, 128 * gib)
    )?);
    assert!(setup::unified_pool_from((true, true, true), (119 * gib, 128 * gib)).is_err());
    // RTX 4090: 10501 MHz on 384 bits. GB10: 8533 MHz on 256 bits, its LPDDR5X data rate.
    assert_eq!(
        setup::memory_bytes_per_second((10_501_000, 384), false)?,
        1_008_096_000_000.0
    );
    assert_eq!(
        setup::memory_bytes_per_second((8_533_000, 256), true)?,
        273_056_000_000.0
    );
    assert_eq!(
        setup::memory_bytes_per_second((8_533_000, 256), false)?,
        546_112_000_000.0
    );
    assert!(setup::memory_bytes_per_second((0, 256), false).is_err());
    assert!(setup::memory_bytes_per_second((8_533_000, 0), true).is_err());
    Ok(())
}

#[test]
fn hip_pool_needs_an_integrated_device_with_registration_and_a_pool_within_memtotal() -> Result<()>
{
    let gib = 1u64 << 30;
    // A discrete HIP device stops at INTEGRATED = 0: its pool total is never compared.
    assert!(!setup::apu_pool_from((0, 1), (48 * gib, 64 * gib))?);
    assert!(!setup::apu_pool_from((0, 0), (96 * gib, 64 * gib))?);
    // gfx1151: hipMemGetInfo total 103079215104 B, MemTotal 131011128 kB.
    assert!(setup::apu_pool_from(
        (1, 1),
        (103_079_215_104, 131_011_128 * 1024)
    )?);
    assert!(setup::apu_pool_from((1, 0), (103_079_215_104, 131_011_128 * 1024)).is_err());
    assert!(setup::apu_pool_from((1, 1), (100 * gib, 64 * gib)).is_err());
    Ok(())
}

#[test]
fn hip_pool_memory_counts_one_physical_memory() -> Result<()> {
    let gib = 1usize << 30;
    // Pool free above host available: the device reaches what the host can give.
    assert_eq!(
        setup::apu_pool_memory(
            (90 * gib, 96 * gib),
            ((80 * gib) as u64, (125 * gib) as u64)
        )?,
        (80 * gib, 125 * gib, 0)
    );
    // Host available above pool free: the device reaches the free part of its pool.
    assert_eq!(
        setup::apu_pool_memory(
            (90 * gib, 96 * gib),
            ((120 * gib) as u64, (125 * gib) as u64)
        )?,
        (90 * gib, 125 * gib, 0)
    );
    assert!(
        setup::apu_pool_memory(
            (97 * gib, 96 * gib),
            ((120 * gib) as u64, (125 * gib) as u64)
        )
        .is_err()
    );
    assert!(
        setup::apu_pool_memory(
            (10 * gib, 96 * gib),
            ((120 * gib) as u64, (64 * gib) as u64)
        )
        .is_err()
    );
    Ok(())
}
