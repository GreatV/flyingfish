/// The Qwen3.5 tower's out_hidden_size must equal the text hidden size
/// it feeds (derivation, not a pin): a mismatching tower is rejected,
/// a matching one is accepted alongside the Qwen3.8 tower.
#[test]
fn qwen35_vision_output_feeds_the_text_hidden() {
    let tower = |out_hidden: u32| {
        serde_json::json!({
            "text_config": {"hidden_size": 4096u32, "head_dim": 256u32},
            "image_token_id": 248056u32, "video_token_id": 248057u32,
            "vision_start_token_id": 248053u32, "vision_end_token_id": 248054u32,
            "vision_config": {
                "model_type": "qwen3_5_vision",
                "hidden_act": "gelu_pytorch_tanh",
                "num_position_embeddings": 2304u32,
                "depth": 27u32, "hidden_size": 1152u32, "num_heads": 16u32,
                "intermediate_size": 4304u32, "in_channels": 3u32,
                "patch_size": 16u32, "temporal_patch_size": 2u32,
                "spatial_merge_size": 2u32, "out_hidden_size": out_hidden,
                "deepstack_visual_indexes": []
            }
        })
    };
    let good = VisionConfig::from_root(&tower(4096)).expect("matching tower rejected");
    assert_eq!(good.expect("vision missing").output, 4096);
    let bad = VisionConfig::from_root(&tower(5120));
    assert!(bad.is_err(), "mismatching tower accepted");
}

use super::*;

#[test]
fn full_layer_rope_table_rotates_at_the_rotary_dim() -> Result<()> {
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../tests/data/diffusiongemma-26b-a4b-config.json"
    ))?;
    let spec = ModelSpec::diffusion_gemma(
        &root,
        &serde_json::json!({
            "max_denoising_steps": 48,
            "t_min": 0.4,
            "t_max": 0.8,
            "confidence_threshold": 0.005,
            "sampler_config": {"entropy_bound": 0.1},
            "pad_token_id": 0,
        }),
    )?;
    let full = spec
        .layers
        .iter()
        .find_map(|l| l.geometry.filter(|g| g.head_dim == 512))
        .context("full geometry missing")?;
    let table = full.rope.table(512, 8)?;
    // position 1, pair i: cos(inv_i) with the proportional form
    // inv_i = 1e6^(-i/256) (exponent over head_dim 512); pairs beyond
    // 64 hold cos(0)=1 (zero frequency).
    let inv = |i: usize| (1_000_000.0f64).powf(-(i as f64) / 256.0);
    for i in [0usize, 1, 17, 63] {
        let expect = inv(i).cos();
        let got = f64::from(table[512 + i].to_f32());
        ensure!(
            (got - expect).abs() < 1e-2,
            "full rope pair {i}: table cos {got} vs proportional form {expect}"
        );
    }
    // pair 0 has inv 1 under both forms and pair 63 differs by less
    // than the bf16 grid; the control checks the mid pairs where the
    // two forms separate by ~0.08.
    for i in [1usize, 17] {
        let got = f64::from(table[512 + i].to_f32());
        ensure!(
            (got - (1_000_000.0f64).powf(-(i as f64) / 64.0).cos()).abs() > 1e-3,
            "full rope pair {i}: table still matches the rotary-dim-exponent form"
        );
    }
    ensure!(
        table[512 + 64].to_f32() == 1.0,
        "pairs beyond the rotary dim must not rotate"
    );
    Ok(())
}
