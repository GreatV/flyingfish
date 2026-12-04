use super::*;

#[test]
fn hoisted_pinned_window_rejects_nonfinite_f32_naming_the_tensor() -> Result<()> {
    let entry = crate::checkpoint::TensorEntry {
        dtype: safetensors::Dtype::F32,
        shape: vec![8],
        shard: "s".to_owned(),
        bytes: 32,
        load: true,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let mut hoisted = vec![0u8; 32];
    hoisted[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let mut pinned = vec![0u8; 32];
    let error = hoisted_pinned_window(
        &crate::backend::setup::DeviceArchitecture::Cuda(89),
        "decoder.transformer_blocks.0.norm2.weight",
        &entry,
        &hoisted,
        &mut pinned,
    )
    .expect_err("nonfinite hoisted pinned F32 accepted");
    let text = format!("{error:#}");
    ensure!(
        text.contains("decoder.transformer_blocks.0.norm2.weight") && text.contains("nonfinite"),
        "error lacks the tensor name: {text}"
    );
    let finite = vec![0u8; 32];
    hoisted_pinned_window(
        &crate::backend::setup::DeviceArchitecture::Cuda(89),
        "decoder.transformer_blocks.0.norm2.weight",
        &entry,
        &finite,
        &mut pinned,
    )?;
    ensure!(pinned == finite, "hoisted pinned copy mismatch");
    Ok(())
}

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
