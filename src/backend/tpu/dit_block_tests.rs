use super::*;
use crate::minimax_h3::{AUDIO_TAG, RowTimesteps, TEXT_TAG, VIDEO_TAG};

fn plan_for(timesteps: &[f32], tags: &[u8]) -> Result<AdalnPlan> {
    let rows: Vec<RowTimesteps> = timesteps
        .iter()
        .map(|&t| RowTimesteps {
            timesteps: vec![t],
            endpoints: Vec::new(),
            indices: vec![0; tags.len()],
        })
        .collect();
    AdalnPlan::from_tags(tags, &rows)
}

fn simulate_prefetch(
    placements: &[BlockPlacement],
    prefetch_depth: usize,
) -> Result<(usize, usize)> {
    let steps = plan_prefetch_schedule(placements, prefetch_depth)?;
    assert_eq!(steps.len(), placements.len());
    let mut live: Vec<usize> = Vec::new();
    let mut peak = 0usize;
    let mut overlaps = 0usize;
    for step in &steps {
        if let Some(b) = step.load_before {
            assert_eq!(b, step.block);
            assert!(!live.contains(&b));
            live.push(b);
        }
        if placements[step.block] != BlockPlacement::HbmResident {
            assert!(
                live.contains(&step.block),
                "block {} missing from HBM",
                step.block
            );
        }
        if let Some(nb) = step.prefetch_during {
            assert!(
                nb > step.block
                    && placements[nb] != BlockPlacement::HbmResident
                    && placements[step.block + 1..nb]
                        .iter()
                        .all(|&p| p == BlockPlacement::HbmResident),
                "block {} prefetches {nb}, not the next streamed block",
                step.block
            );
            assert!(!live.contains(&nb));
            live.push(nb);
            overlaps += 1;
        }
        peak = peak.max(live.len());
        if step.release_after {
            let pos = live
                .iter()
                .position(|&x| x == step.block)
                .with_context(|| format!("release_after block {} not live", step.block))?;
            live.remove(pos);
        }
    }
    assert!(live.is_empty(), "leaked staging slots: {live:?}");
    assert!(
        peak <= prefetch_depth,
        "peak {peak} > prefetch_depth {prefetch_depth}"
    );
    Ok((peak, overlaps))
}

#[test]
fn prefetch_schedule_bounds_staging_slots_across_tiers() -> Result<()> {
    // v5e1: 17 HBM + 33 PinnedHost, depth=2 -> all 33 streamed blocks overlapped (starting during block 16).
    let mut v5e1 = vec![BlockPlacement::HbmResident; 17];
    v5e1.extend(std::iter::repeat_n(BlockPlacement::PinnedHostStreamed, 33));
    let (peak, overlaps) = simulate_prefetch(&v5e1, 2)?;
    assert_eq!(peak, 2);
    assert_eq!(overlaps, 33);

    // 3-tier constrained host: 17 HBM + 20 PinnedHost + 13 DiskStreamed, depth=2.
    let mut three_tier = vec![BlockPlacement::HbmResident; 17];
    three_tier.extend(std::iter::repeat_n(BlockPlacement::PinnedHostStreamed, 20));
    three_tier.extend(std::iter::repeat_n(BlockPlacement::DiskStreamed, 13));
    let (peak3, overlaps3) = simulate_prefetch(&three_tier, 2)?;
    assert_eq!(peak3, 2);
    assert_eq!(overlaps3, 33);

    // The same tiers interleaved end-aligned with block 0 resident: every streamed block is still overlapped
    // within 2 slots. Control: the rule that streams block 0 overlaps 32.
    let mut spread = vec![BlockPlacement::HbmResident; 50];
    let mut block0_streamed = spread.clone();
    for (j, &tier) in three_tier[17..].iter().enumerate() {
        spread[49 - (32 - j) * 50 / 33] = tier;
        block0_streamed[(j + 1) * 50 / 33 - 1] = tier;
    }
    let (peak_s, overlaps_s) = simulate_prefetch(&spread, 2)?;
    assert_eq!(peak_s, 2);
    assert_eq!(overlaps_s, 33);
    assert_eq!(simulate_prefetch(&block0_streamed, 2)?.1, 32);

    // All-streamed (0 HBM) with depth=2: block 0 loads synchronously, 49 blocks overlap.
    let all_disk = vec![BlockPlacement::DiskStreamed; 50];
    let (peak_d, overlaps_d) = simulate_prefetch(&all_disk, 2)?;
    assert_eq!(peak_d, 2);
    assert_eq!(overlaps_d, 49);

    // Single-slot depth=1: zero overlaps, peak=1.
    let (peak1, overlaps1) = simulate_prefetch(&three_tier, 1)?;
    assert_eq!(peak1, 1);
    assert_eq!(overlaps1, 0);

    // All-resident depth=0: peak=0, overlaps=0; depth=0 with streamed blocks errors.
    let all_hbm = vec![BlockPlacement::HbmResident; 50];
    let (peak0, overlaps0) = simulate_prefetch(&all_hbm, 0)?;
    assert_eq!(peak0, 0);
    assert_eq!(overlaps0, 0);
    assert!(plan_prefetch_schedule(&v5e1, 0).is_err());
    Ok(())
}

#[test]
fn adaln_cache_derives_from_schedule_and_recomputes_on_key_change() -> Result<()> {
    let mut cache = TpuAdalnCache::default();
    let mut computes = 0usize;

    // 4-step schedule (not hard-coded 6), tags {image=0, text=1}.
    let p4 = plan_for(&[0.0, 0.3, 0.7, 0.9], &[TEXT_TAG, VIDEO_TAG])?;
    assert_eq!(p4.timesteps.len(), 4);
    assert_eq!(p4.pairs.len(), 8);
    assert!(cache.ensure_for_plan(&p4, |p| {
        computes += 1;
        Ok(vec![vec![bf16::from_f32(p.pairs.len() as f32)]])
    })?);
    assert_eq!(computes, 1);

    // Identical schedule and tags: cache hit, zero recomputation.
    assert!(!cache.ensure_for_plan(&p4, |_| {
        computes += 1;
        Ok(vec![])
    })?);
    assert_eq!(computes, 1);

    // Changed schedule length (6 steps): recompute trigger fires.
    let p6 = plan_for(&[0.0, 0.03, 0.11, 0.25, 0.47, 0.77], &[TEXT_TAG, VIDEO_TAG])?;
    assert!(cache.ensure_for_plan(&p6, |p| {
        computes += 1;
        Ok(vec![vec![bf16::from_f32(p.pairs.len() as f32)]])
    })?);
    assert_eq!(computes, 2);
    assert_eq!(cache.layer(0), Some(&[bf16::from_f32(12.0)][..]));

    // Same count (6 steps) with one altered timestep value: recompute trigger fires.
    let p6_alt = plan_for(&[0.0, 0.04, 0.11, 0.25, 0.47, 0.77], &[TEXT_TAG, VIDEO_TAG])?;
    assert!(cache.ensure_for_plan(&p6_alt, |_| {
        computes += 1;
        Ok(vec![vec![bf16::ONE]])
    })?);
    assert_eq!(computes, 3);

    // Same timesteps with added modality tag (audio=2): recompute trigger fires.
    let p6_audio = plan_for(
        &[0.0, 0.04, 0.11, 0.25, 0.47, 0.77],
        &[TEXT_TAG, VIDEO_TAG, AUDIO_TAG],
    )?;
    assert!(cache.ensure_for_plan(&p6_audio, |p| {
        computes += 1;
        Ok(vec![vec![bf16::from_f32(p.pairs.len() as f32)]])
    })?);
    assert_eq!(computes, 4);
    assert_eq!(cache.layer(0), Some(&[bf16::from_f32(18.0)][..]));
    Ok(())
}

#[test]
fn parallel_bf16_validator_checks_all_patterns_and_alignment() -> Result<()> {
    for bits in 0u16..=u16::MAX {
        let expected = bf16::from_bits(bits).is_finite();
        assert_eq!(check_bf16_bytes_finite(&bits.to_le_bytes()), expected);
    }

    // Multi-MiB buffer exercising parallel chunking, with planted non-finite values.
    let elems = PARALLEL_FINITE_MIN_BYTES / 2 + 12345;
    let mut raw = vec![0u8; elems * 2 + 1];
    for i in 0..elems {
        let b = bf16::from_f32((i % 251) as f32 * 0.125).to_le_bytes();
        raw[i * 2] = b[0];
        raw[i * 2 + 1] = b[1];
    }
    let aligned_slice = &raw[..elems * 2];
    let aligned_view = TensorView::new(Dtype::BF16, vec![elems], aligned_slice)?;
    let validated = validate_bf16_view_parallel(&aligned_view, "aligned", &[elems])?;
    assert!(!validated.is_aligned_copy());
    assert_eq!(validated.as_bytes().as_ptr(), aligned_slice.as_ptr());

    // Odd byte offset triggers data-driven aligned scratch copy with identical bytes.
    let mut odd_raw = [0u8; 66];
    let odd_off = usize::from((odd_raw.as_ptr() as usize).is_multiple_of(2));
    for i in 0..32 {
        let b = bf16::from_f32(i as f32).to_le_bytes();
        odd_raw[odd_off + i * 2] = b[0];
        odd_raw[odd_off + i * 2 + 1] = b[1];
    }
    let odd_slice = &odd_raw[odd_off..odd_off + 64];
    let odd_view = TensorView::new(Dtype::BF16, vec![32], odd_slice)?;
    let odd_validated = validate_bf16_view_parallel(&odd_view, "odd", &[32])?;
    assert!(odd_validated.is_aligned_copy());
    assert_eq!(odd_validated.as_bytes(), odd_slice);
    assert!((odd_validated.as_bytes().as_ptr() as usize).is_multiple_of(2));

    // Plant NaN at final element and +Inf in middle: parallel validator must reject both.
    let mut bad_end = aligned_slice.to_vec();
    let nan = bf16::NAN.to_le_bytes();
    bad_end[elems * 2 - 2] = nan[0];
    bad_end[elems * 2 - 1] = nan[1];
    let bad_end_view = TensorView::new(Dtype::BF16, vec![elems], &bad_end)?;
    assert!(validate_bf16_view_parallel(&bad_end_view, "bad_end", &[elems]).is_err());

    let mut bad_mid = aligned_slice.to_vec();
    let inf = bf16::INFINITY.to_le_bytes();
    let mid = (elems / 2) * 2;
    bad_mid[mid] = inf[0];
    bad_mid[mid + 1] = inf[1];
    let bad_mid_view = TensorView::new(Dtype::BF16, vec![elems], &bad_mid)?;
    assert!(validate_bf16_view_parallel(&bad_mid_view, "bad_mid", &[elems]).is_err());
    Ok(())
}

#[test]
fn adaln_tag_slice_validator_zero_copies_contiguous_and_rejects_nan() -> Result<()> {
    let width = 12usize;
    let time_dim = 8usize;
    let full_out = width * MODALITIES as usize;
    let mut w_raw = vec![0u8; full_out * time_dim * 2 + 1];
    let mut b_raw = vec![0u8; full_out * 2 + 1];
    for r in 0..full_out {
        let b_val = bf16::from_f32((r as f32) * 0.25 - 2.0).to_le_bytes();
        b_raw[r * 2] = b_val[0];
        b_raw[r * 2 + 1] = b_val[1];
        for c in 0..time_dim {
            let idx = r * time_dim + c;
            let w_val = bf16::from_f32(((r * 13 + c * 7) % 97) as f32 * 0.125).to_le_bytes();
            w_raw[idx * 2] = w_val[0];
            w_raw[idx * 2 + 1] = w_val[1];
        }
    }
    let w_aligned = &w_raw[..full_out * time_dim * 2];
    let b_aligned = &b_raw[..full_out * 2];
    let w_view = TensorView::new(Dtype::BF16, vec![full_out, time_dim], w_aligned)?;
    let b_view = TensorView::new(Dtype::BF16, vec![full_out], b_aligned)?;

    // Contiguous [0, 1] borrows zero-copy directly from aligned input bytes.
    let mut unaligned = Vec::new();
    let (w01, b01) = extract_tag_adaln_bytes(
        &w_view,
        &b_view,
        &[0, 1],
        (full_out, width, time_dim),
        "blk0",
        &mut unaligned,
    )?;
    assert!(!w01.is_aligned_copy() && !b01.is_aligned_copy());
    assert!(unaligned.is_empty());
    assert_eq!(w01.as_bytes().as_ptr(), w_aligned.as_ptr());
    assert_eq!(b01.as_bytes().as_ptr(), b_aligned.as_ptr());
    assert_eq!(w01.as_bytes(), &w_aligned[..2 * width * time_dim * 2]);
    assert_eq!(b01.as_bytes(), &b_aligned[..2 * width * 2]);

    // Contiguous [0, 1, 2] borrows full tensor zero-copy.
    let (w012, b012) = extract_tag_adaln_bytes(
        &w_view,
        &b_view,
        &[0, 1, 2],
        (full_out, width, time_dim),
        "blk0",
        &mut unaligned,
    )?;
    assert!(!w012.is_aligned_copy() && !b012.is_aligned_copy());
    assert_eq!(w012.as_bytes(), w_aligned);
    assert_eq!(b012.as_bytes(), b_aligned);

    // Non-contiguous [0, 2] compacts rows identically without marking unaligned.
    let (w02, b02) = extract_tag_adaln_bytes(
        &w_view,
        &b_view,
        &[0, 2],
        (full_out, width, time_dim),
        "blk0",
        &mut unaligned,
    )?;
    assert!(unaligned.is_empty());
    let tag_w_bytes = width * time_dim * 2;
    let tag_b_bytes = width * 2;
    assert_eq!(&w02.as_bytes()[..tag_w_bytes], &w_aligned[..tag_w_bytes]);
    assert_eq!(
        &w02.as_bytes()[tag_w_bytes..],
        &w_aligned[2 * tag_w_bytes..3 * tag_w_bytes]
    );
    assert_eq!(&b02.as_bytes()[..tag_b_bytes], &b_aligned[..tag_b_bytes]);
    assert_eq!(
        &b02.as_bytes()[tag_b_bytes..],
        &b_aligned[2 * tag_b_bytes..3 * tag_b_bytes]
    );

    // Odd byte offset triggers data-driven aligned scratch copy and records both tensor names.
    let mut w_odd_buf = vec![0u8; full_out * time_dim * 2 + 1];
    let mut b_odd_buf = vec![0u8; full_out * 2 + 1];
    let w_off = usize::from((w_odd_buf.as_ptr() as usize).is_multiple_of(2));
    let b_off = usize::from((b_odd_buf.as_ptr() as usize).is_multiple_of(2));
    w_odd_buf[w_off..w_off + full_out * time_dim * 2].copy_from_slice(w_aligned);
    b_odd_buf[b_off..b_off + full_out * 2].copy_from_slice(b_aligned);
    let w_odd_view = TensorView::new(
        Dtype::BF16,
        vec![full_out, time_dim],
        &w_odd_buf[w_off..w_off + full_out * time_dim * 2],
    )?;
    let b_odd_view = TensorView::new(
        Dtype::BF16,
        vec![full_out],
        &b_odd_buf[b_off..b_off + full_out * 2],
    )?;
    let (w_odd, b_odd) = extract_tag_adaln_bytes(
        &w_odd_view,
        &b_odd_view,
        &[0, 1],
        (full_out, width, time_dim),
        "blk_odd",
        &mut unaligned,
    )?;
    assert!(w_odd.is_aligned_copy() && b_odd.is_aligned_copy());
    assert_eq!(w_odd.as_bytes(), w01.as_bytes());
    assert_eq!(b_odd.as_bytes(), b01.as_bytes());
    assert_eq!(unaligned, ["blk_odd.weight", "blk_odd.bias"]);

    // Plant NaN in tag 2 (unaddressed by [0, 1]) vs tag 1 (addressed by [0, 1]).
    let nan = bf16::NAN.to_le_bytes();
    let mut w_nan_tag2 = w_aligned.to_vec();
    w_nan_tag2[2 * tag_w_bytes] = nan[0];
    w_nan_tag2[2 * tag_w_bytes + 1] = nan[1];
    let w_nan_tag2_view = TensorView::new(Dtype::BF16, vec![full_out, time_dim], &w_nan_tag2)?;
    assert!(
        extract_tag_adaln_bytes(
            &w_nan_tag2_view,
            &b_view,
            &[0, 1],
            (full_out, width, time_dim),
            "blk_nan2",
            &mut Vec::new(),
        )
        .is_ok()
    );
    assert!(
        extract_tag_adaln_bytes(
            &w_nan_tag2_view,
            &b_view,
            &[0, 2],
            (full_out, width, time_dim),
            "blk_nan2",
            &mut Vec::new(),
        )
        .is_err()
    );

    let mut w_nan_tag1 = w_aligned.to_vec();
    w_nan_tag1[tag_w_bytes + 4] = nan[0];
    w_nan_tag1[tag_w_bytes + 5] = nan[1];
    let w_nan_tag1_view = TensorView::new(Dtype::BF16, vec![full_out, time_dim], &w_nan_tag1)?;
    assert!(
        extract_tag_adaln_bytes(
            &w_nan_tag1_view,
            &b_view,
            &[0, 1],
            (full_out, width, time_dim),
            "blk_nan1",
            &mut Vec::new(),
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn async_hbm_dispatch_drains_at_first_streamed_block_and_step_end() -> Result<()> {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Op {
        Stage(usize),
        Await(usize),
        Exec(usize),
        Wait(usize),
        Release(usize),
    }

    struct TraceRunner<'a> {
        placements: &'a [BlockPlacement],
        ops: Vec<Op>,
    }

    impl StepRunner for TraceRunner<'_> {
        type Slot = usize;
        type Event = usize;

        fn is_hbm_resident(&self, block: usize) -> bool {
            self.placements[block] == BlockPlacement::HbmResident
        }

        fn record_block_tier(&self, block: usize, stats: &mut StackStepStats) {
            match self.placements[block] {
                BlockPlacement::HbmResident => stats.hbm_blocks_run += 1,
                BlockPlacement::PinnedHostStreamed => stats.pinned_blocks_run += 1,
                BlockPlacement::PageableHostStreamed => stats.pageable_blocks_run += 1,
                BlockPlacement::DiskStreamed => stats.disk_blocks_run += 1,
            }
        }

        fn stage_async(&mut self, block: usize) -> Result<usize> {
            self.ops.push(Op::Stage(block));
            Ok(block)
        }

        fn await_staged(&mut self, block: usize, slot: &usize) -> Result<()> {
            assert_eq!(*slot, block);
            self.ops.push(Op::Await(block));
            Ok(())
        }

        fn execute_async(&mut self, block: usize, staged: Option<&usize>) -> Result<usize> {
            if self.is_hbm_resident(block) {
                assert!(staged.is_none());
            } else {
                assert_eq!(staged, Some(&block));
            }
            self.ops.push(Op::Exec(block));
            Ok(block)
        }

        fn wait_event(&mut self, block: usize, event: usize) -> Result<()> {
            assert_eq!(event, block);
            self.ops.push(Op::Wait(block));
            Ok(())
        }

        fn release_staged(&mut self, block: usize, slot: usize) {
            assert_eq!(slot, block);
            self.ops.push(Op::Release(block));
        }
    }

    // Case 1: v6e1 split (38 HBM + 12 PinnedHost, depth=2).
    let mut v6 = vec![BlockPlacement::HbmResident; 38];
    v6.extend(std::iter::repeat_n(BlockPlacement::PinnedHostStreamed, 12));
    let sched_v6 = plan_prefetch_schedule(&v6, 2)?;
    let mut tr_v6 = TraceRunner {
        placements: &v6,
        ops: Vec::new(),
    };
    let st_v6 = run_step_schedule(&sched_v6, 2, &mut tr_v6)?;
    assert_eq!(st_v6.hbm_blocks_run, 38);
    assert_eq!(st_v6.pinned_blocks_run, 12);
    assert_eq!(st_v6.overlapped_prefetches, 12);
    assert_eq!(st_v6.peak_staging_slots, 2);

    let mut expected_v6 = vec![Op::Exec(0), Op::Stage(38)];
    expected_v6.extend((1..38).map(Op::Exec));
    expected_v6.extend((0..38).map(Op::Wait));
    for b in 38..50 {
        expected_v6.push(Op::Await(b));
        expected_v6.push(Op::Exec(b));
        if b + 1 < 50 {
            expected_v6.push(Op::Stage(b + 1));
        }
        expected_v6.push(Op::Wait(b));
        expected_v6.push(Op::Release(b));
    }
    assert_eq!(tr_v6.ops, expected_v6);

    // Case 2: All-HBM (50 HBM, depth=0) drains all 50 events FIFO at step end.
    let all_hbm = [BlockPlacement::HbmResident; 50];
    let sched_hbm = plan_prefetch_schedule(&all_hbm, 0)?;
    let mut tr_hbm = TraceRunner {
        placements: &all_hbm,
        ops: Vec::new(),
    };
    let st_hbm = run_step_schedule(&sched_hbm, 0, &mut tr_hbm)?;
    assert_eq!(st_hbm.hbm_blocks_run, 50);
    assert_eq!(st_hbm.peak_staging_slots, 0);
    let mut expected_hbm: Vec<Op> = (0..50).map(Op::Exec).collect();
    expected_hbm.extend((0..50).map(Op::Wait));
    assert_eq!(tr_hbm.ops, expected_hbm);

    // Case 3: All-streamed (50 DiskStreamed, depth=2) waits each block before release.
    let all_disk = [BlockPlacement::DiskStreamed; 50];
    let sched_disk = plan_prefetch_schedule(&all_disk, 2)?;
    let mut tr_disk = TraceRunner {
        placements: &all_disk,
        ops: Vec::new(),
    };
    let st_disk = run_step_schedule(&sched_disk, 2, &mut tr_disk)?;
    assert_eq!(st_disk.disk_blocks_run, 50);
    assert_eq!(st_disk.overlapped_prefetches, 49);
    assert_eq!(st_disk.peak_staging_slots, 2);
    assert_eq!(tr_disk.ops[0], Op::Stage(0));
    assert_eq!(tr_disk.ops[1], Op::Await(0));
    assert_eq!(tr_disk.ops[2], Op::Exec(0));
    assert_eq!(tr_disk.ops[3], Op::Stage(1));
    assert_eq!(tr_disk.ops[4], Op::Wait(0));
    assert_eq!(tr_disk.ops[5], Op::Release(0));
    assert_eq!(tr_disk.ops[tr_disk.ops.len() - 2], Op::Wait(49));
    assert_eq!(tr_disk.ops[tr_disk.ops.len() - 1], Op::Release(49));
    Ok(())
}

#[test]
fn select_dit_attention_plan_derives_head_chunk_and_q_tile_from_budget() -> Result<()> {
    let gib = 1024 * 1024 * 1024u64;
    assert_eq!(select_dit_attention_plan(519, 56, 15 * gib)?, (4, 0));
    assert_eq!(select_dit_attention_plan(1024, 56, 15 * gib)?, (4, 0));
    assert_eq!(select_dit_attention_plan(519, 42, 15 * gib)?, (3, 0));
    assert_eq!(select_dit_attention_plan(1024, 32, 4 * gib)?, (2, 0));
    assert_eq!(select_dit_attention_plan(3092, 56, 15 * gib)?, (2, 256));
    assert_eq!(select_dit_attention_plan(4160, 56, 15 * gib)?, (2, 256));
    assert_eq!(select_dit_attention_plan(4160, 56, 30 * gib)?, (2, 256));
    assert_eq!(select_dit_attention_plan(25_000, 42, 15 * gib)?, (2, 128));
    assert_eq!(select_dit_attention_plan(60_000, 42, 15 * gib)?, (1, 128));
    assert_eq!(select_dit_attention_plan(4160, 15, 15 * gib)?, (1, 256));
    assert!(select_dit_attention_plan(0, 56, 15 * gib).is_err());
    assert!(select_dit_attention_plan(4160, 0, 15 * gib).is_err());
    Ok(())
}
