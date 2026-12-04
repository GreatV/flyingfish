use super::*;
use crate::backend::tpu::{
    dit_block::active_h3_block_bytes_from_spec,
    plan::{ModelFootprint, TpuTopology},
    video_dit::{refiner_fits_pinned_host, video_refiner_weight_bytes},
};
use crate::minimax_h3::{KeyframeAnchor, TEXT_TAG};

#[test]
fn video_session_shape_rejects_mismatched_frames_text_or_shifts() -> Result<()> {
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let geom = Geometry::resolve(&spec, 768, 1344, 124)?;
    let tags = vec![TEXT_TAG; 1327];
    let layout = PackedLayout::build(&spec, &geom, &tags, &[KeyframeAnchor::First])?;
    let base = VideoSessionShape::from_parts(&geom, &layout, 8, (6.0, 3.0));
    assert!(base.check(&base).is_ok());

    let mut diff_frames = base.clone();
    diff_frames.frames = 141;
    assert!(base.check(&diff_frames).is_err());

    let mut diff_text = base.clone();
    diff_text.text_rows = 100;
    assert!(base.check(&diff_text).is_err());

    let mut diff_shifts = base.clone();
    diff_shifts.shifts = (12.0, 3.0);
    assert!(base.check(&diff_shifts).is_err());
    Ok(())
}

#[test]
fn require_no_disk_spill_rejects_refiner_spill_when_stack_fits_host() -> Result<()> {
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let block_bytes = active_h3_block_bytes_from_spec(&spec, 128);
    let refiner_bytes = video_refiner_weight_bytes(&spec, block_bytes);
    let footprint = ModelFootprint {
        persistent_hbm_bytes: 5_583_457_484 + 1_024 * 1_024 * 1_024,
        compiled_block_peak_bytes: 6_693_283_840,
        compiled_block_weight_arg_bytes: block_bytes,
        block_weight_bytes: vec![block_bytes; spec.layers],
    };
    let probe_topology = TpuTopology {
        chip_kind: "TPU v6 lite".into(),
        hbm_limit_bytes: 33_554_432_000,
        hbm_baseline_used_bytes: 0,
        host_available_bytes: 180 * 1024 * 1024 * 1024,
        has_pinned_host: true,
        h2d_bytes_per_s: None,
    };
    let full_plan = TpuPlacementPlan::derive(&probe_topology, &footprint)?;
    let stack_host_bytes = full_plan.host_staged_bytes;
    assert!(stack_host_bytes > 0);
    assert_eq!(full_plan.count(BlockPlacement::DiskStreamed), 0);

    // Host budget fits every streamed main-stack block, leaving less than `refiner_bytes`.
    let tight_topology = TpuTopology {
        host_available_bytes: TpuTopology::host_cap_for_usable_bytes(stack_host_bytes),
        ..probe_topology.clone()
    };
    let tight_plan = TpuPlacementPlan::derive(&tight_topology, &footprint)?;
    assert_eq!(tight_plan.count(BlockPlacement::DiskStreamed), 0);
    let refiner_pinned =
        refiner_fits_pinned_host(&tight_plan, tight_topology.has_pinned_host, refiner_bytes);
    assert!(!refiner_pinned);
    let err = validate_no_disk_spill(&tight_plan, !refiner_pinned)
        .expect_err("refiner falling to DiskStreamed must fail require_no_disk_spill")
        .to_string();
    assert!(err.contains("refiner_disk_streamed=true"), "{err}");

    // Expanding host budget to cover stack + refiner pins the refiner and passes.
    let ample_host = TpuTopology::host_cap_for_usable_bytes(stack_host_bytes + refiner_bytes);
    let ample_topology = TpuTopology {
        host_available_bytes: ample_host,
        ..probe_topology
    };
    let ample_plan = TpuPlacementPlan::derive(&ample_topology, &footprint)?;
    assert_eq!(ample_plan.count(BlockPlacement::DiskStreamed), 0);
    let ample_pinned =
        refiner_fits_pinned_host(&ample_plan, ample_topology.has_pinned_host, refiner_bytes);
    assert!(ample_pinned);
    validate_no_disk_spill(&ample_plan, !ample_pinned)?;
    Ok(())
}
