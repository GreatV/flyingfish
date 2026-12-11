use super::*;
use crate::backend::tpu::{
    dit_block::active_h3_block_bytes_from_spec,
    plan::{ModelFootprint, TpuTopology},
    video_dit::{refiner_fits_pinned_host, video_refiner_weight_bytes},
};
use crate::models::minimax_h3::KeyframeAnchor;
use crate::models::minimax_h3::TEXT_TAG;
use crate::test_support::tpu::{test_h3_spec, test_topology};

#[test]
fn video_session_shape_rejects_mismatched_frames_text_or_shifts() -> Result<()> {
    let spec = test_h3_spec()?;
    let geom = Geometry::resolve(&spec, 768, 1344, 124)?;
    let tags = vec![TEXT_TAG; 1327];
    let layout = PackedLayout::build(&spec, &geom, &tags, &[KeyframeAnchor::First])?;
    let base = VideoSessionShape::from_parts(&geom, &layout, 8, (6.0, 3.0));
    assert!(base.check(&base).is_ok());

    let mut diff_frames = base.clone();
    diff_frames.frames = 141;
    assert!(base.check(&diff_frames).is_err());
    Ok(())
}

#[test]
fn require_no_disk_spill_rejects_refiner_spill_when_stack_fits_host() -> Result<()> {
    let spec = test_h3_spec()?;
    let block_bytes = active_h3_block_bytes_from_spec(&spec, 128);
    let refiner_bytes = video_refiner_weight_bytes(&spec, block_bytes);
    let footprint = ModelFootprint {
        persistent_hbm_bytes: 5_583_457_484 + 1_024 * 1_024 * 1_024,
        compiled_block_peak_bytes: 6_693_283_840,
        compiled_block_weight_arg_bytes: block_bytes,
        block_weight_bytes: vec![block_bytes; spec.layers],
    };
    let probe_topology = test_topology("TPU v6 lite", 33_554_432_000, 180 * 1024 * 1024 * 1024);
    let full_plan = TpuPlacementPlan::derive(&probe_topology, &footprint)?;
    let stack_host_bytes = full_plan.host_staged_bytes;
    assert!(stack_host_bytes > 0);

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
    assert!(validate_no_disk_spill(&tight_plan, !refiner_pinned).is_err());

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
