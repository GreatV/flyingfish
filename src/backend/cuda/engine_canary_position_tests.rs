use super::sinusoidal_rows;

#[test]
fn fixed_positions_are_split_and_scaled() {
    let table = sinusoidal_rows(1024, 1024).unwrap();
    assert_eq!(table.len(), 1024 * 1024);
    for column in 0..512 {
        assert_eq!(table[column], 0.0);
        assert_eq!(table[512 + column], 0.03125);
    }
    let row = &table[1024..2048];
    assert_eq!(row[0], 1f32.sin() / 32.0);
    assert_eq!(row[512], 1f32.cos() / 32.0);
    assert!(sinusoidal_rows(0, 1024).is_err());
    assert!(sinusoidal_rows(1025, 1024).is_err());
}

#[test]
#[ignore = "requires a CUDA device and published Canary weights"]
fn cache_scratch_follows_prefill() -> anyhow::Result<()> {
    use super::{Canary, Device};
    use anyhow::{Context, ensure};

    ensure!(std::env::var("FF_CANARY_GPU_WINDOW").as_deref() == Ok("granted"));
    let model = std::env::var_os("FF_CANARY_MODEL").context("missing Canary model")?;
    let engine = Canary::load(model.as_ref(), &Device::new(0)?)?;
    let encoder = vec![0.0; 376 * 1024];
    for prefill in [1, 9, 127, 128, 129, 1024] {
        let cache = engine.open_cache(&encoder, 375, prefill)?;
        let tile = prefill.min(128);
        assert_eq!(cache.self_attn.workspace_bytes(), tile * 73_728);
        assert_eq!(cache.cross_attn.workspace_bytes(), tile * 28_160);
    }
    Ok(())
}

#[test]
fn next_position_stops_at_1024() {
    assert!(super::require_prompt_length(0).is_err());
    assert!(super::require_prompt_length(1025).is_err());
    assert!(super::require_prompt_length(1).is_ok());
    assert!(super::require_prompt_length(1023).is_ok());
    assert!(super::require_prompt_length(1024).is_ok());
    assert!(super::require_step_position(1023).is_ok());
    assert!(super::require_step_position(1024).is_err());
}
