use super::*;
use crate::test_support::tpu::test_topology;

const H3_IMAGE_LAYERS: usize = 50;
const H3_IMAGE_ACTIVE_BLOCK_BYTES: u64 = 770_725_376;
const V5E1_RECORDED_HBM_LIMIT: u64 = 16_909_336_064;
const V5E1_RECORDED_HOST_AVAIL: u64 = 42_181_884 * 1024;
const V5E1_RECORDED_PINNED_H2D_BPS: f64 = 13.18 * (GIB as f64);
const V6E1_HBM_LIMIT: u64 = 32 * GIB;
const V5E1_HYPERFLOW_BLOCK_BYTES: [u64; 47] = [
    385_617_408,
    320_230_912,
    474_851_840,
    385_617_408,
    90_396_160,
    385_617_408,
    93_607_424,
    88_561_152,
    94_983_680,
    131_683_840,
    88_102_400,
    91_772_416,
    131_225_088,
    130_307_584,
    133_518_848,
    207_377_920,
    128_472_576,
    133_977_600,
    385_617_408,
    322_983_424,
    85_349_888,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    385_617_408,
    424_589_824,
];

fn h3_image_footprint() -> ModelFootprint {
    // Persistent non-block HBM (~160 MiB: AdaLN tables, rotary, residual, norm_out/pdd)
    // plus head-chunked block executable peak (~1.4 GiB including 771 MB block weight args).
    ModelFootprint {
        persistent_hbm_bytes: 160 * MIB,
        compiled_block_peak_bytes: H3_IMAGE_ACTIVE_BLOCK_BYTES + 640 * MIB,
        compiled_block_weight_arg_bytes: H3_IMAGE_ACTIVE_BLOCK_BYTES,
        block_weight_bytes: vec![H3_IMAGE_ACTIVE_BLOCK_BYTES; H3_IMAGE_LAYERS],
    }
}

fn v5e1_topo(host_available_bytes: u64) -> TpuTopology {
    TpuTopology {
        h2d_bytes_per_s: Some(V5E1_RECORDED_PINNED_H2D_BPS),
        ..test_topology("TPU v5 lite", V5E1_RECORDED_HBM_LIMIT, host_available_bytes)
    }
}

#[test]
fn v5e1_plan_from_recorded_metrics_uses_hbm_and_pinned_host_without_disk_spill() -> Result<()> {
    let fp = h3_image_footprint();
    let v5e = v5e1_topo(V5E1_RECORDED_HOST_AVAIL);
    let plan = TpuPlacementPlan::derive(&v5e, &fp)?;
    assert_eq!(plan.blocks.len(), H3_IMAGE_LAYERS);
    assert_eq!(plan.prefetch_depth, 2);
    let resident = plan.count(BlockPlacement::HbmResident);
    let pinned = plan.count(BlockPlacement::PinnedHostStreamed);
    let disk = plan.count(BlockPlacement::DiskStreamed);
    assert!(
        (15..=18).contains(&resident),
        "unexpected v5e1 resident={resident}"
    );
    assert_eq!(resident + pinned, H3_IMAGE_LAYERS);
    assert_eq!(disk, 0);
    assert!(plan.hbm_peak_accounted_bytes() <= plan.usable_hbm_bytes);
    assert!(plan.host_staged_bytes <= plan.usable_host_bytes);
    // Adding one more resident block would cross hbm_weight_budget_bytes.
    assert!(plan.hbm_resident_bytes + H3_IMAGE_ACTIVE_BLOCK_BYTES > plan.hbm_weight_budget_bytes);
    assert!(plan.estimated_stream_s_per_step.is_some());

    // v6e1 32 GiB keeps the majority of H3-Image blocks resident with 0 disk spill.
    let v6e = TpuTopology {
        chip_kind: "TPU v6e".into(),
        hbm_limit_bytes: V6E1_HBM_LIMIT,
        ..v5e
    };
    let plan6 = TpuPlacementPlan::derive(&v6e, &fp)?;
    let res6 = plan6.count(BlockPlacement::HbmResident);
    let pin6 = plan6.count(BlockPlacement::PinnedHostStreamed);
    assert!((36..=42).contains(&res6), "unexpected v6e1 resident={res6}");
    assert!(pin6 > 0 && res6 + pin6 == H3_IMAGE_LAYERS);
    assert_eq!(plan6.count(BlockPlacement::DiskStreamed), 0);
    assert_eq!(plan6.prefetch_depth, 2);
    assert!(plan6.hbm_peak_accounted_bytes() <= plan6.usable_hbm_bytes);
    Ok(())
}

#[test]
fn constrained_host_ram_spills_overflow_blocks_to_disk() -> Result<()> {
    let topo = v5e1_topo(16 * GIB);
    let plan = TpuPlacementPlan::derive(&topo, &h3_image_footprint())?;
    let resident = plan.count(BlockPlacement::HbmResident);
    let pinned = plan.count(BlockPlacement::PinnedHostStreamed);
    let disk = plan.count(BlockPlacement::DiskStreamed);
    assert!(resident > 0, "expected resident blocks");
    assert!(pinned > 0, "expected pinned_host blocks");
    assert!(disk > 0, "expected disk-spilled blocks");
    assert_eq!(resident + pinned + disk, H3_IMAGE_LAYERS);
    assert!(plan.host_staged_bytes <= plan.usable_host_bytes);
    assert!(plan.host_staged_bytes + H3_IMAGE_ACTIVE_BLOCK_BYTES > plan.usable_host_bytes);
    let streamed = pinned + disk;
    let position = |j: usize| H3_IMAGE_LAYERS - 1 - (streamed - 1 - j) * H3_IMAGE_LAYERS / streamed;
    let expected: Vec<BlockPlacement> = (0..H3_IMAGE_LAYERS)
        .map(
            |block| match (0..streamed).find(|&j| position(j) == block) {
                Some(j) if j < pinned => BlockPlacement::PinnedHostStreamed,
                Some(_) => BlockPlacement::DiskStreamed,
                None => BlockPlacement::HbmResident,
            },
        )
        .collect();
    assert_eq!(plan.blocks, expected);
    assert_eq!(
        plan.blocks[H3_IMAGE_LAYERS - 1],
        BlockPlacement::DiskStreamed
    );
    assert_eq!(plan.blocks[0], BlockPlacement::HbmResident);
    Ok(())
}

#[test]
fn mixed_size_streamed_blocks_interleave_within_equal_size_groups() -> Result<()> {
    let topo = v5e1_topo(V5E1_RECORDED_HOST_AVAIL);
    // Recorded block bytes and compiled peak; 1200 MiB persistent bytes reproduce the recorded 31/16 split.
    let footprint = ModelFootprint {
        persistent_hbm_bytes: 1200 * MIB,
        compiled_block_peak_bytes: 5_795_990_528,
        compiled_block_weight_arg_bytes: 474_851_840,
        block_weight_bytes: V5E1_HYPERFLOW_BLOCK_BYTES.to_vec(),
    };
    let plan = TpuPlacementPlan::derive(&topo, &footprint)?;
    assert_eq!(plan.prefetch_depth, 2);
    assert_eq!(plan.count(BlockPlacement::HbmResident), 31);
    assert_eq!(plan.count(BlockPlacement::PinnedHostStreamed), 16);
    let tier_bytes = |blocks: &[BlockPlacement], tier: BlockPlacement| -> u64 {
        blocks
            .iter()
            .zip(V5E1_HYPERFLOW_BLOCK_BYTES)
            .filter(|&(&placement, _)| placement == tier)
            .map(|(_, bytes)| bytes)
            .sum()
    };
    let prefix: u64 = V5E1_HYPERFLOW_BLOCK_BYTES[..31].iter().sum();
    assert_eq!(plan.hbm_resident_bytes, prefix);
    assert_eq!(
        tier_bytes(&plan.blocks, BlockPlacement::HbmResident),
        plan.hbm_resident_bytes
    );
    assert_eq!(
        tier_bytes(&plan.blocks, BlockPlacement::PinnedHostStreamed),
        plan.host_staged_bytes
    );
    let streamed: Vec<usize> = (0..plan.blocks.len())
        .filter(|&i| plan.blocks[i] != BlockPlacement::HbmResident)
        .collect();
    assert_eq!(
        streamed,
        [
            3, 18, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 45, 46
        ]
    );
    let lead = |schedule: &[crate::backend::tpu::dit_block::PrefetchStep]| -> Vec<usize> {
        schedule
            .iter()
            .filter_map(|step| step.prefetch_during.map(|target| target - step.block))
            .collect()
    };
    let schedule = crate::backend::tpu::dit_block::plan_prefetch_schedule(&plan.blocks, 2)?;
    assert_eq!(
        lead(&schedule),
        [3, 15, 4]
            .into_iter()
            .chain([2; 11])
            .chain([1, 1])
            .collect::<Vec<_>>()
    );
    let mut crossed = plan.blocks.clone();
    crossed.swap(3, 20);
    assert_ne!(
        tier_bytes(&crossed, BlockPlacement::HbmResident),
        plan.hbm_resident_bytes
    );

    // Uniform 31/16 interleaved placement prefetches 3 blocks ahead across the middle span.
    let mut spread = vec![BlockPlacement::HbmResident; 47];
    for j in 0..16 {
        spread[46 - (15 - j) * 47 / 16] = BlockPlacement::PinnedHostStreamed;
    }
    let interleaved = crate::backend::tpu::dit_block::plan_prefetch_schedule(&spread, 2)?;
    assert_eq!(
        lead(&interleaved),
        [2].into_iter()
            .chain([3; 14])
            .chain([2])
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn all_resident_model_needs_zero_staging_slots_and_impossible_hbm_errors() -> Result<()> {
    let small = ModelFootprint {
        persistent_hbm_bytes: 160 * MIB,
        compiled_block_peak_bytes: H3_IMAGE_ACTIVE_BLOCK_BYTES + 640 * MIB,
        compiled_block_weight_arg_bytes: H3_IMAGE_ACTIVE_BLOCK_BYTES,
        block_weight_bytes: vec![H3_IMAGE_ACTIVE_BLOCK_BYTES; 8],
    };
    let topo = test_topology(
        "TPU v5 lite",
        V5E1_RECORDED_HBM_LIMIT,
        V5E1_RECORDED_HOST_AVAIL,
    );
    let plan = TpuPlacementPlan::derive(&topo, &small)?;
    assert_eq!(plan.prefetch_depth, 0);
    assert_eq!(plan.staging_hbm_bytes, 0);
    assert_eq!(plan.count(BlockPlacement::HbmResident), 8);

    let tiny_hbm = TpuTopology {
        hbm_limit_bytes: 1024 * MIB,
        ..topo
    };
    assert!(TpuPlacementPlan::derive(&tiny_hbm, &small).is_err());
    Ok(())
}

#[test]
fn host_cap_for_usable_bytes_forces_exact_disk_spill_on_v5e1_and_v6e1() -> Result<()> {
    let topo = TpuTopology {
        h2d_bytes_per_s: Some(V5E1_RECORDED_PINNED_H2D_BPS),
        ..test_topology("TPU v6e", V6E1_HBM_LIMIT, 169 * GIB)
    };
    let base = TpuPlacementPlan::derive(&topo, &h3_image_footprint())?;
    let host_blocks = base.count(BlockPlacement::PinnedHostStreamed)
        + base.count(BlockPlacement::PageableHostStreamed);
    assert!(host_blocks >= 3, "TPU v6e: host_blocks={host_blocks}");
    let target_usable = (host_blocks - 3) as u64 * H3_IMAGE_ACTIVE_BLOCK_BYTES;
    let cap = TpuTopology::host_cap_for_usable_bytes(target_usable);
    let forced_topo = TpuTopology {
        host_available_bytes: topo.host_available_bytes.min(cap),
        ..topo
    };
    let forced = TpuPlacementPlan::derive(&forced_topo, &h3_image_footprint())?;
    assert_eq!(forced.count(BlockPlacement::DiskStreamed), 3);
    assert_eq!(
        forced.count(BlockPlacement::HbmResident),
        base.count(BlockPlacement::HbmResident)
    );
    Ok(())
}

#[test]
fn host_streamed_conditioner_plan_uses_pinned_host_on_v6e1_and_spills_on_v5e1() -> Result<()> {
    let layer_bytes = 975_196_672u64;
    let cond_fp = ModelFootprint {
        persistent_hbm_bytes: 32 * MIB,
        compiled_block_peak_bytes: layer_bytes + 128 * MIB,
        compiled_block_weight_arg_bytes: layer_bytes,
        block_weight_bytes: vec![layer_bytes; 50],
    };
    let v6e1 = test_topology("TPU v6 lite", V6E1_HBM_LIMIT, 169 * GIB);
    let p6 = TpuPlacementPlan::derive_host_streamed(&v6e1, &cond_fp)?;
    assert_eq!(p6.prefetch_depth, 2);
    assert_eq!(p6.count(BlockPlacement::HbmResident), 0);
    assert_eq!(p6.count(BlockPlacement::PinnedHostStreamed), 50);
    assert_eq!(p6.count(BlockPlacement::DiskStreamed), 0);
    assert!(p6.hbm_peak_accounted_bytes() <= p6.usable_hbm_bytes);

    let v5e1 = v5e1_topo(V5E1_RECORDED_HOST_AVAIL);
    let p5 = TpuPlacementPlan::derive_host_streamed(&v5e1, &cond_fp)?;
    assert_eq!(p5.prefetch_depth, 2);
    assert_eq!(p5.count(BlockPlacement::HbmResident), 0);
    assert_eq!(p5.count(BlockPlacement::PinnedHostStreamed), 38);
    assert_eq!(p5.count(BlockPlacement::DiskStreamed), 12);
    assert!(p5.host_staged_bytes <= p5.usable_host_bytes);
    assert!(p5.host_staged_bytes + layer_bytes > p5.usable_host_bytes);
    Ok(())
}

#[test]
fn tpu_host_memory_respects_cgroup_v2_limit_below_memavailable() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "ff-tpu-cgroup-host-mem-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let proc_self = root.join("proc/self");
    let cgroup_leaf = root.join("sys/fs/cgroup/ff-tpu-scope");
    std::fs::create_dir_all(&proc_self)?;
    std::fs::create_dir_all(&cgroup_leaf)?;

    let result = (|| -> Result<()> {
        // Host MemAvailable = 64 GiB, cgroup v2 memory.max = 10 GiB with 0 charged.
        let mem_avail_kib = 64u64 * 1024 * 1024;
        let cgroup_cap = 10 * GIB;
        std::fs::write(
            root.join("proc/meminfo"),
            format!("MemTotal: {mem_avail_kib} kB\nMemAvailable: {mem_avail_kib} kB\n"),
        )?;
        std::fs::write(proc_self.join("cgroup"), "0::/ff-tpu-scope\n")?;
        std::fs::write(
            proc_self.join("mountinfo"),
            "29 24 0:26 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n",
        )?;
        std::fs::write(
            proc_self.join("limits"),
            "Limit Soft Limit Hard Limit Units\nMax resident set unlimited unlimited bytes\n",
        )?;
        std::fs::write(cgroup_leaf.join("memory.max"), format!("{cgroup_cap}\n"))?;
        std::fs::write(cgroup_leaf.join("memory.current"), "0\n")?;
        std::fs::write(cgroup_leaf.join("memory.stat"), "file 0\nshmem 0\n")?;

        let bounded = crate::backend::setup::host_memory(&root)?;
        assert_eq!(bounded, cgroup_cap);

        let topo_bounded = test_topology("TPU v5 lite", V5E1_RECORDED_HBM_LIMIT, bounded);
        let topo_unbounded = TpuTopology {
            host_available_bytes: 64 * GIB,
            ..topo_bounded.clone()
        };
        let plan_bounded = TpuPlacementPlan::derive(&topo_bounded, &h3_image_footprint())?;
        let plan_unbounded = TpuPlacementPlan::derive(&topo_unbounded, &h3_image_footprint())?;
        assert!(plan_bounded.host_staged_bytes <= plan_bounded.usable_host_bytes);
        assert!(plan_bounded.count(BlockPlacement::DiskStreamed) > 0);
        assert_eq!(plan_unbounded.count(BlockPlacement::DiskStreamed), 0);
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

#[test]
fn chip_profile_and_video_dit_plan_scale_v5e_vs_v6e_vmem_and_cut_kv_rereads() -> Result<()> {
    let v5e = TpuChipProfile::from_chip_kind("TPU v5 lite")?;
    assert_eq!(v5e.mxu_dim, 128);
    assert_eq!(v5e.vmem_bytes, 16 * MIB);
    assert_eq!(v5e.vmem_score_budget_bytes, 14 * MIB);

    let v6e = TpuChipProfile::from_chip_kind("TPU v6e")?;
    assert_eq!(v6e.mxu_dim, 256);
    assert_eq!(v6e.vmem_bytes, 32 * MIB);
    assert_eq!(v6e.vmem_score_budget_bytes, 28 * MIB);
    assert_eq!(TpuChipProfile::from_chip_kind("TPU v6 lite")?, v6e);
    assert!(TpuChipProfile::from_chip_kind("TPU v99 unknown").is_err());

    // Checked head_chunk divisor avoids crashes on non-power-of-two head counts (e.g. 56, 28, 12, 15).
    assert_eq!(largest_divisor_le(56, 4)?, 4);
    assert_eq!(largest_divisor_le(15, 8)?, 5);
    assert_eq!(largest_divisor_le(13, 8)?, 1);
    assert!(largest_divisor_le(0, 4).is_err());

    // 5s video (R=34000) on v5e and 14.375s video (R=106301) on v6e scale k_tile with VMEM.
    let p5_5s = select_video_dit_attention_plan(&v5e, 34_000, 56)?;
    assert_eq!(
        (p5_5s.head_chunk, p5_5s.q_tile, p5_5s.k_tile),
        (1, 1024, 1024)
    );
    assert_eq!(p5_5s.score_tile_bytes, 4 * MIB);

    let p6_14s = select_video_dit_attention_plan(&v6e, 106_301, 56)?;
    assert_eq!(
        (p6_14s.head_chunk, p6_14s.q_tile, p6_14s.k_tile),
        (1, 1024, 2048)
    );
    assert_eq!(p6_14s.score_tile_bytes, 8 * MIB);
    Ok(())
}

#[test]
fn video_vae_v6e_unlocks_qtile_256_and_streaming_batch_avoids_batch1_collapse() -> Result<()> {
    let v5e = TpuChipProfile::from_chip_kind("TPU v5 lite")?;
    let v6e = TpuChipProfile::from_chip_kind("TPU v6e")?;

    // v6e 28 MiB VMEM score budget unlocks q_tile=256 at B=14, tok=1797 (24.57 MiB <= 28 MiB).
    let vae_v6 = select_video_vae_qtiled_plan(&v6e, 14, 1797, 32)?;
    assert_eq!((vae_v6.head_chunk, vae_v6.q_tile), (1, 256));
    assert!(vae_v6.score_tile_bytes <= v6e.vmem_score_budget_bytes);

    // High-token batch on v5e steps down to q_tile=64 instead of overflowing 14 MiB VMEM at q_tile=128.
    let vae_v5_big = select_video_vae_qtiled_plan(&v5e, 14, 3500, 32)?;
    assert_eq!(vae_v5_big.q_tile, 64);
    assert!(vae_v5_big.score_tile_bytes <= v5e.vmem_score_budget_bytes);

    // Resident session with reserved HBM: weights (5.8 GiB) exceed 4 GiB remaining HBM -> blocks spill
    // to pinned host, yet streaming-aware tile_batch keeps batching instead of collapsing to 1.
    let single_blk = 160 * MIB;
    let total_w = single_blk * 36 + 64 * MIB;
    let b_stream = select_video_vae_tile_batch_streaming(
        &v6e,
        &VideoVaeTileBatchSpec {
            tile_count: 28,
            usable_hbm_bytes: 5 * GIB,
            total_weight_bytes: total_w,
            single_block_bytes: single_blk,
            fixed_weight_bytes: 64 * MIB,
            tokens: 1797,
            dim: 2048,
            heads: 32,
            ffn: 8192,
            qtiled: true,
        },
    )?;
    assert!(
        b_stream >= 2,
        "expected non-1 streaming tile_batch, got {b_stream}"
    );

    // Huge non-qtiled token counts saturate instead of wrapping u64 workspace estimates.
    let b_huge = select_video_vae_tile_batch_streaming(
        &v6e,
        &VideoVaeTileBatchSpec {
            tile_count: 8,
            usable_hbm_bytes: 5 * GIB,
            total_weight_bytes: 64 * MIB,
            single_block_bytes: 16 * MIB,
            fixed_weight_bytes: 16 * MIB,
            tokens: 1 << 30,
            dim: 2048,
            heads: 32,
            ffn: 8192,
            qtiled: false,
        },
    )?;
    assert_eq!(b_huge, 1);
    Ok(())
}
