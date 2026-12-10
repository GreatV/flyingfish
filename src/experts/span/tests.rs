use super::*;
use crate::experts::plan::{ServiceCell, ServiceTable};

fn geometry() -> ExpertGeometry {
    ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 8,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    }
}

fn table() -> ServiceTable {
    let mut cells = Vec::new();
    for workers in [1u32, 2] {
        for rows in [1u32, 2, 4, 8] {
            for experts in [1u32, 2] {
                cells.push(ServiceCell {
                    workers,
                    rows,
                    experts,
                    seconds: f64::from(rows) * 0.01 * f64::from(experts) / f64::from(workers),
                });
            }
        }
    }
    ServiceTable::new("test", cells).unwrap()
}

#[test]
fn classes_follow_the_measured_copy_and_cpu_times() {
    let geometry = geometry();
    let counts = [4u32, 1, 1, 0, 2, 1, 0, 0];
    let resident = [true, false, false, false, false, false, false, false];
    let mut rates = SpanRates {
        cpu_row_limit: u32::MAX,
        service: &table(),
        h2d_bytes_per_second: 1e9,
    };
    // 192 B at 1 GB/s is 0.192 us, below every measured CPU cell here.
    let mut plan = planner(&geometry, 2, &rates).unwrap();
    plan.update(&counts, &resident, 4, 2, &rates).unwrap();
    let (res_ptr, stg_ptr, cpu_ptr) = (
        plan.resident().as_ptr(),
        plan.staged().as_ptr(),
        plan.cpu().as_ptr(),
    );
    assert_eq!(plan.resident(), &[0]);
    assert_eq!(plan.staged(), &[1, 2, 4, 5]);
    assert_eq!(
        plan.cohorts().collect::<Vec<_>>(),
        vec![&[1, 2][..], &[4, 5][..]]
    );
    assert_eq!(plan.cohort_count(), 2);
    assert!(plan.cpu().is_empty());
    assert_eq!(plan.streamed_bytes(), 4 * 192);
    assert_eq!(plan.waves(), 2);
    // Above the measured row window, the GPU class still wins when H2D is faster at the maximum.
    plan.update(&[0, 16, 0, 0, 0, 0, 0, 0], &[false; 8], 16, 2, &rates)
        .unwrap();
    assert_eq!(plan.staged(), &[1]);
    assert_eq!(plan.cohorts().collect::<Vec<_>>(), vec![&[1][..]]);
    assert!(plan.cpu().is_empty());
    // Shrinking and growing back reuses the plan buffers without reallocating.
    plan.update(&counts, &resident, 4, 2, &rates).unwrap();
    assert_eq!(plan.resident().as_ptr(), res_ptr);
    assert_eq!(plan.staged().as_ptr(), stg_ptr);
    assert_eq!(plan.cpu().as_ptr(), cpu_ptr);
    // 192 B at 100 B/s is 1.92 s, above every measured CPU cell here.
    rates.h2d_bytes_per_second = 100.0;
    let mut plan = planner(&geometry, 2, &rates).unwrap();
    plan.update(&counts, &resident, 4, 2, &rates).unwrap();
    assert!(plan.staged().is_empty());
    assert_eq!(plan.cohort_count(), 0);
    assert_eq!(plan.cpu(), &[1, 2, 4, 5]);
    assert_eq!(plan.streamed_bytes(), 0);
}

#[test]
fn expert_rows_interpolate_between_measured_cells() {
    let table = table();
    assert_eq!(table.rows_time(2, 1, 1).unwrap(), 0.02);
    assert_eq!(table.rows_time(3, 1, 1).unwrap(), 0.03);
    assert!(table.rows_time(16, 1, 1).is_err());
    assert!(table.rows_time(0, 1, 1).is_err());
    assert!(table.rows_time(10, 3, 1).is_err());
}

#[test]
fn staging_leases_pin_a_cohort_through_every_wave() -> Result<()> {
    assert!(StagingLeases::new(0).is_err());
    let mut leases = StagingLeases::new(3)?;
    assert!(leases.reset(0).is_err());
    assert!(leases.load(&[1], 1).is_err());
    leases.reset(2)?;
    assert!(leases.load(&[1, 2, 3, 4], 1).is_err());
    assert!(leases.load(&[], 1).is_err());
    assert!(leases.record_wave(0, 10).is_err());
    leases.load(&[7, 8, 9], 1)?;
    assert!(leases.load(&[4], 2).is_err());
    for slot in 0..3u32 {
        leases.record_wave(slot, 10 + u64::from(slot))?;
    }
    assert!(leases.release().is_err());
    for slot in 0..3u32 {
        leases.record_wave(slot, 20 + u64::from(slot))?;
    }
    assert!(leases.record_wave(0, 99).is_err());
    let waits = leases.release()?;
    assert_eq!(waits, &[20, 21, 22], "the last reader event per slot wins");
    let first_ptr = waits.as_ptr();
    assert!(leases.release().is_err());
    leases.reset(1)?;
    leases.load(&[1, 2], 30)?;
    assert!(leases.record_wave(2, 31).is_err());
    leases.record_wave(0, 32)?;
    leases.record_wave(1, 33)?;
    let waits = leases.release()?;
    assert_eq!(waits, &[32, 33]);
    assert_eq!(waits.as_ptr(), first_ptr);
    Ok(())
}

#[test]
fn prefetch_read_waits_for_a_free_ring_slot() -> Result<()> {
    assert!(Prefetch::new(0, 2).is_err());
    assert!(Prefetch::new(3, 2).is_err());
    let mut prefetch = Prefetch::new(2, 2)?;
    assert!(prefetch.request(0, 3, false, true).is_err());
    prefetch.request(0, 0, false, false)?;
    prefetch.request(0, 1, false, false)?;
    assert_eq!(prefetch.begin_read(), Some((0, 0)));
    prefetch.complete(0, 0, 5)?;
    assert_eq!(prefetch.begin_read(), Some((0, 1)));
    prefetch.complete(0, 1, 7)?;
    assert_eq!(prefetch.take(0, 0), Some(5));
    assert_eq!(prefetch.take(0, 0), None);
    assert_eq!(prefetch.take(0, 1), Some(7));
    assert!(prefetch.request(0, 2, false, false).is_err());
    assert_eq!(
        prefetch.request(0, 2, true, false)?,
        (Requested::Deferred, None),
        "the demand waits while both ring slots are taken"
    );
    assert_eq!(prefetch.begin_read(), None, "no ring slot is free");
    assert!(prefetch.release(5));
    assert!(!prefetch.release(5));
    assert_eq!(prefetch.begin_read(), Some((0, 2)));
    prefetch.complete(0, 2, 5)?;
    Ok(())
}

#[test]
fn prefetch_cancel_retires_only_non_demand_entries() -> Result<()> {
    let mut prefetch = Prefetch::new(1, 2)?;
    prefetch.request(0, 0, false, false)?;
    assert_eq!(prefetch.begin_read(), Some((0, 0)));
    prefetch.complete(0, 0, 5)?;
    assert_eq!(prefetch.cancel(0, 0)?, Retired::Loaded(5));
    assert!(prefetch.cancel(0, 0).is_err());
    prefetch.request(0, 1, false, false)?;
    assert_eq!(prefetch.cancel(0, 1)?, Retired::Queued);
    prefetch.request(0, 2, true, false)?;
    assert!(prefetch.cancel(0, 2).is_err());
    Ok(())
}

fn planner(
    geometry: &ExpertGeometry,
    staging_slots: u32,
    rates: &SpanRates<'_>,
) -> Result<SpanPlan> {
    let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        geometry,
    )?
    .slot_bytes();
    SpanPlan::new(
        geometry,
        slot_bytes,
        staging_slots,
        rates.service.worker_count()?,
    )
}

#[test]
fn resident_groups_preserve_packed_assignments() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 256,
        hidden: 2048,
        intermediate: 512,
        top_k: 8,
    };
    let service = ServiceTable::new(
        "resident_groups",
        [1, 16, 256, 1024]
            .into_iter()
            .map(|rows| ServiceCell {
                workers: 1,
                rows,
                experts: 1,
                seconds: f64::from(rows) * 1e-9,
            })
            .collect(),
    )?;
    let rates = SpanRates {
        service: &service,
        h2d_bytes_per_second: 1e9,
        cpu_row_limit: 16,
    };
    let mut counts = vec![0u32; 256];
    let ids: Vec<i32> = (0..769 * 8)
        .map(|choice| {
            let row = choice / 8;
            let expert = if choice % 8 == 7 && row < 48 {
                if row < 15 {
                    200
                } else if row < 31 {
                    201
                } else {
                    202
                }
            } else {
                (row * 17 + choice % 8 * 29) % 192
            };
            counts[expert] += 1;
            expert as i32
        })
        .collect();
    assert_eq!(&counts[200..203], &[15, 16, 17]);
    for resident_count in [0usize, 32, 33, 256] {
        let resident: Vec<bool> = (0..256).map(|e| e < resident_count).collect();
        let mut plan = planner(&geometry, 2, &rates)?.with_resident_group_size(32)?;
        let allocation = plan.cohort_offsets.as_ptr();
        plan.update(&counts, &resident, 769, 256, &rates)?;
        plan.pack_waves(&counts, &ids)?;
        assert_eq!(plan.cohort_offsets.as_ptr(), allocation);
        assert_eq!(
            plan.resident_cohort_count(),
            plan.resident().len().div_ceil(32).max(1)
        );
        let mut covered = vec![0u8; ids.len()];
        for (cohort, experts) in plan.resident_cohorts().enumerate().chain(
            plan.cohorts()
                .enumerate()
                .map(|(c, experts)| (c + plan.resident_cohort_count(), experts)),
        ) {
            for &(base, rows, active) in plan.cohort_waves(cohort)? {
                assert!(active > 0 && active <= 256 * 8);
                let mut actual = 0;
                for choice in base as usize * 8..(base + rows) as usize * 8 {
                    if experts.contains(&(ids[choice] as u32)) {
                        covered[choice] += 1;
                        actual += 1;
                    }
                }
                assert_eq!(active, actual);
            }
        }
        for (choice, &expert) in ids.iter().enumerate() {
            assert_eq!(
                covered[choice],
                u8::from(!plan.cpu().contains(&(expert as u32)))
            );
        }
    }
    Ok(())
}

#[test]
fn packed_waves_cover_cohort_assignments_within_active_capacity() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 256,
        hidden: 2048,
        intermediate: 512,
        top_k: 8,
    };
    let mut cells = Vec::new();
    for workers in [1u32, 2] {
        for rows in [1u32, 16, 256, 1024] {
            for experts in [1u32, 2] {
                cells.push(ServiceCell {
                    workers,
                    rows,
                    experts,
                    seconds: f64::from(rows) * 0.01 * f64::from(experts) / f64::from(workers),
                });
            }
        }
    }
    let service = ServiceTable::new("test_minicpm", cells)?;
    let rates = SpanRates {
        cpu_row_limit: 16,
        service: &service,
        h2d_bytes_per_second: 1e10,
    };
    let span_rows = 1024u32;
    let wave_rows = 256u32;
    let top_k = geometry.top_k as usize;
    let mut ids = Vec::with_capacity(span_rows as usize * top_k);
    let mut counts = vec![0u32; geometry.experts as usize];
    for r in 0..span_rows as usize {
        for c in 0..top_k {
            let expert = if c < 3 {
                // 3 choices per row in 0..16 (resident): 3072 total assignments (> 2048).
                ((r * 3 + c) % 16) as u32
            } else if c < 7 {
                // 4 choices per row in 16..32 (staged, > 16 rows each).
                16 + ((r * 5 + c * 3) % 16) as u32
            } else if r < 64 {
                // 1 choice per row in 32..40 on first 64 rows (8 rows each <= 16 -> CPU).
                32 + (r % 8) as u32
            } else {
                16 + ((r * 7 + 13) % 16) as u32
            };
            ids.push(expert as i32);
            counts[expert as usize] += 1;
        }
    }
    let mut resident = vec![false; geometry.experts as usize];
    for flag in &mut resident[..16] {
        *flag = true;
    }
    let mut plan = planner(&geometry, 2, &rates)?;
    plan.update(&counts, &resident, span_rows, wave_rows, &rates)?;
    plan.pack_waves(&counts, &ids)?;

    // Resident cohort (3072 assignments, 3 per row) splits on a row boundary into 2046 + 1026.
    let res_waves = plan.cohort_waves(0)?;
    assert_eq!(res_waves, &[(0, 682, 2046), (682, 342, 1026)]);

    let total_cohorts = 1 + plan.cohort_count() as usize;
    for cohort in 0..total_cohorts {
        let experts: Vec<u32> = if cohort == 0 {
            plan.resident().to_vec()
        } else {
            plan.cohorts().nth(cohort - 1).unwrap().to_vec()
        };
        let waves = plan.cohort_waves(cohort)?;
        assert!(!waves.is_empty(), "non-empty cohort {cohort} has no waves");
        let mut prev_end = 0u32;
        for (w_idx, &(base, rows, active)) in waves.iter().enumerate() {
            assert!(rows > 0, "cohort {cohort} wave {w_idx} has zero rows");
            assert!(
                active > 0 && active <= wave_rows * geometry.top_k,
                "cohort {cohort} wave {w_idx} active={active} outside 1..=2048"
            );
            if w_idx > 0 {
                assert!(
                    base >= prev_end,
                    "cohort {cohort} wave {w_idx} overlaps previous wave"
                );
            }
            prev_end = base + rows;
            assert!(prev_end <= span_rows);
        }
        for r in 0..span_rows {
            let row_ids = &ids[r as usize * top_k..(r as usize + 1) * top_k];
            let row_active = row_ids
                .iter()
                .filter(|&&e| experts.contains(&(e as u32)))
                .count();
            let covering: Vec<_> = waves
                .iter()
                .enumerate()
                .filter(|(_, (base, rows, _))| r >= *base && r < *base + *rows)
                .collect();
            if row_active > 0 {
                assert_eq!(
                    covering.len(),
                    1,
                    "cohort {cohort} row {r} with {row_active} assignments covered {} times",
                    covering.len()
                );
            } else {
                assert!(covering.len() <= 1);
            }
        }
        for &(base, rows, active) in waves {
            let start = base as usize * top_k;
            let end = (base + rows) as usize * top_k;
            let actual = ids[start..end]
                .iter()
                .filter(|&&e| experts.contains(&(e as u32)))
                .count() as u32;
            assert_eq!(actual, active, "cohort {cohort} wave ({base}, {rows})");
        }
    }

    let flint_geometry = ExpertGeometry {
        first_layer: 2,
        layers: 47,
        experts: 7,
        hidden: 2048,
        intermediate: 512,
        top_k: 6,
    };
    let mut flint_ids = Vec::with_capacity(8 * 6);
    let mut flint_counts = vec![0u32; flint_geometry.experts as usize];
    for row in 0..8u32 {
        for _ in 0..flint_geometry.top_k {
            let expert = u32::from(row > 0);
            flint_ids.push(expert as i32);
            flint_counts[expert as usize] += 1;
        }
    }
    let mut flint_resident = vec![false; flint_geometry.experts as usize];
    flint_resident[1] = true;
    let mut flint_plan = planner(&flint_geometry, 2, &rates)?;
    flint_plan.update(&flint_counts, &flint_resident, 8, 4, &rates)?;
    flint_plan.pack_waves(&flint_counts, &flint_ids)?;
    let flint_waves = flint_plan.cohort_waves(0)?;
    assert_eq!(flint_waves, &[(0, 4, 18), (4, 4, 24)]);
    assert!(
        flint_waves
            .iter()
            .all(|&(base, _, _)| (base * flint_geometry.top_k * 2).is_multiple_of(16)),
        "top-k-6 wave bases must keep BF16 choice rows 16-byte aligned"
    );

    for (top_k, span_rows, wave_rows, expected) in [
        (6u32, 1u32, 1u32, vec![(0u32, 1u32, 6u32)]),
        (6, 5, 4, vec![(0, 4, 24), (4, 1, 6)]),
    ] {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 1,
            experts: 8,
            hidden: 8,
            intermediate: 4,
            top_k,
        };
        let counts = [span_rows * top_k, 0, 0, 0, 0, 0, 0, 0];
        let resident = [true, false, false, false, false, false, false, false];
        let ids = vec![0i32; span_rows as usize * top_k as usize];
        let mut plan = planner(&geometry, 2, &rates)?;
        plan.update(&counts, &resident, span_rows, wave_rows, &rates)?;
        plan.pack_waves(&counts, &ids)?;
        assert_eq!(plan.cohort_waves(0)?, &expected[..]);
        assert!(
            expected
                .iter()
                .all(|&(base, _, _)| (base * top_k * 2).is_multiple_of(16)),
            "top-k-{top_k} wave bases must keep choice rows aligned"
        );
    }

    let span_16k = 16_320u32;
    let mut ids_16k = Vec::with_capacity(span_16k as usize * top_k);
    let mut counts_16k = vec![0u32; geometry.experts as usize];
    for r in 0..span_16k as usize {
        for c in 0..top_k {
            let expert = ((r * 13 + c * 31) % geometry.experts as usize) as u32;
            ids_16k.push(expert as i32);
            counts_16k[expert as usize] += 1;
        }
    }
    let mut resident_16k = vec![false; geometry.experts as usize];
    for flag in &mut resident_16k[..118] {
        *flag = true;
    }
    plan.update(&counts_16k, &resident_16k, span_16k, wave_rows, &rates)?;
    plan.pack_waves(&counts_16k, &ids_16k)?;
    assert!(!plan.cohort_waves(0)?.is_empty());
    Ok(())
}

#[test]
fn failed_update_with_earlier_class_change_preserves_plan() -> Result<()> {
    let geometry = geometry();
    let fast = SpanRates {
        cpu_row_limit: u32::MAX,
        service: &table(),
        h2d_bytes_per_second: 1e9,
    };
    let slow = SpanRates {
        cpu_row_limit: u32::MAX,
        service: &table(),
        h2d_bytes_per_second: 100.0,
    };
    let counts = [4u32, 1, 1, 0, 2, 1, 0, 0];
    let resident = [true, false, false, false, false, false, false, false];
    let mut plan = planner(&geometry, 2, &fast)?;
    plan.update(&counts, &resident, 4, 2, &fast)?;
    let snapshot = plan.clone();
    let mut wide = counts;
    wide[1] = 16;
    let flipped_resident = [false; 8];
    assert!(plan.update(&wide, &flipped_resident, 4, 2, &slow).is_err());
    assert_eq!(plan, snapshot);
    assert!(plan.update(&wide, &resident, 4, 2, &slow).is_err());
    assert_eq!(plan, snapshot);
    assert!(
        plan.update(&[0, 16, 0, 0, 0, 0, 0, 0], &flipped_resident, 16, 2, &slow)
            .is_err()
    );
    assert_eq!(plan, snapshot);
    Ok(())
}

#[test]
fn pack_waves_rejects_wave_rows_below_row_alignment_for_multi_wave_span() -> Result<()> {
    let mut zero_top_k = geometry();
    zero_top_k.top_k = 0;
    assert!(SpanPlan::new(&zero_top_k, 192, 2, 1).is_err());

    let flint = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 8,
        hidden: 8,
        intermediate: 4,
        top_k: 6,
    };
    let rates = SpanRates {
        cpu_row_limit: u32::MAX,
        service: &table(),
        h2d_bytes_per_second: 1e9,
    };
    let counts = [48u32, 0, 0, 0, 0, 0, 0, 0];
    let resident = [true, false, false, false, false, false, false, false];
    let ids = vec![0i32; 8 * 6];
    let mut plan = planner(&flint, 2, &rates)?;
    plan.update(&counts, &resident, 8, 2, &rates)?;
    assert!(plan.pack_waves(&counts, &ids).is_err());

    let zero = [0u32; 8];
    let no_resident = [false; 8];
    let mut extent_plan = planner(&geometry(), 2, &rates)?;
    assert!(
        extent_plan
            .update(&zero[..7], &no_resident, 4, 2, &rates)
            .is_err()
    );
    assert!(
        extent_plan
            .update(&zero, &no_resident[..7], 4, 2, &rates)
            .is_err()
    );
    assert!(
        extent_plan
            .update(&zero, &no_resident, 4, 8, &rates)
            .is_err()
    );
    extent_plan.update(&zero, &no_resident, 4, 2, &rates)?;
    assert!(
        extent_plan.resident().is_empty()
            && extent_plan.staged().is_empty()
            && extent_plan.cpu().is_empty()
    );
    assert_eq!(extent_plan.waves(), 2);
    Ok(())
}

#[test]
fn prefetch_preserves_demand_fifo_promotes_present_and_rejects_duplicate_slot() -> Result<()> {
    let mut fifo = Prefetch::new(3, 3)?;
    assert_eq!(fifo.request(0, 1, true, false)?.0, Requested::Queued);
    assert_eq!(fifo.request(0, 2, true, false)?.0, Requested::Queued);
    assert_eq!(fifo.begin_read(), Some((0, 1)));
    fifo.complete(0, 1, 10)?;
    assert_eq!(fifo.begin_read(), Some((0, 2)));
    assert!(fifo.complete(0, 2, 10).is_err());
    fifo.complete(0, 2, 11)?;

    let mut promo = Prefetch::new(2, 2)?;
    assert_eq!(promo.request(0, 10, false, false)?.0, Requested::Queued);
    assert_eq!(promo.request(0, 11, false, false)?.0, Requested::Queued);
    assert_eq!(promo.request(0, 11, true, false)?.0, Requested::Present);
    assert!(promo.cancel(0, 11).is_err());
    assert_eq!(promo.begin_read(), Some((0, 11)));
    promo.complete(0, 11, 20)?;
    assert_eq!(promo.begin_read(), Some((0, 10)));
    promo.complete(0, 10, 21)?;
    assert_eq!(promo.request(0, 10, true, false)?.0, Requested::Present);
    assert!(promo.cancel(0, 10).is_err());
    assert_eq!(
        promo.request(0, 12, true, false)?,
        (Requested::Deferred, None)
    );
    Ok(())
}
