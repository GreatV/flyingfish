use super::*;

#[test]
fn block_sequence_meta_sets_row_capacity_and_bounds_elements() -> Result<()> {
    let (elements, meta) = block_sequence_meta(32, 16)?;
    assert_eq!(elements, 512);
    assert_eq!(meta, [0, 32, 32, 32, 1, 0, 0, 0]);
    assert!(meta[3] >= meta[2] && meta[3] > 0);
    assert!(block_sequence_meta(32, (i32::MAX as u32 / 32) + 1).is_err());
    assert!(block_sequence_meta(0, 2048).is_err());
    assert!(block_sequence_meta(33, 2048).is_err());
    assert!(block_sequence_meta(16, 0).is_err());
    Ok(())
}

#[test]
fn causal_tail_action_and_resolution_enforce_width_and_preserve_cache() -> Result<()> {
    assert!(!causal_tail_action(5, 32)?);
    assert!(!causal_tail_action(5, 5)?);
    assert!(causal_tail_action(5, 3)?);
    assert!(causal_tail_action(0, 0).is_err());
    assert!(causal_tail_action(0, 33).is_err());
    let tail = (7u32, 99u32);
    assert_eq!(*resolve_tail_plan(Some(&tail), 7, "GDN")?, 99);
    assert!(resolve_tail_plan(Some(&tail), 5, "GDN").is_err());
    assert!(resolve_tail_plan::<u32>(None, 5, "MoE").is_err());
    Ok(())
}

#[test]
fn validate_clover_block_geometry_accepts_fixture_and_rejects_mismatches() -> Result<()> {
    let root: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/clover_config.json"))?;
    let generation: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/clover_generation_config.json"
    ))?;
    let base = crate::model_spec::ModelSpec::clover(&root, &generation)?;
    validate_clover_block_geometry(&base)?;

    let mut bad_hidden = base.clone();
    bad_hidden.hidden = 1024;
    assert!(validate_clover_block_geometry(&bad_hidden).is_err());

    let mut bad_heads = base.clone();
    bad_heads.q_heads = 8;
    assert!(validate_clover_block_geometry(&bad_heads).is_err());

    let mut bad_moe = base.clone();
    bad_moe.moe.as_mut().context("moe")?.experts = 128;
    assert!(validate_clover_block_geometry(&bad_moe).is_err());

    let mut empty_layers = base;
    empty_layers.layers.clear();
    assert!(validate_clover_block_geometry(&empty_layers).is_err());
    Ok(())
}

#[test]
fn residual_launch_items_and_generation_init_match_kernel_contracts() {
    assert_eq!(residual_launch_items(32 * 2048), 8192);
    assert_eq!(flat(residual_launch_items(32 * 2048)).grid_dim.0, 32);
    assert_eq!(residual_launch_items(15), 15);
    let init = block_moe_generation_init();
    assert_eq!(init.len(), 256);
    assert!(init.iter().all(|&g| g != 0));
}
