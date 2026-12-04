use super::*;

fn config() -> Config {
    Config {
        model_type: "llama".into(),
        hidden_size: 7168,
        intermediate_size: 22016,
        num_hidden_layers: 52,
        num_attention_heads: 56,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 166912,
        max_position_embeddings: 524288,
        rms_norm_eps: 1e-5,
        rope_theta: 120000000.0,
        rope_scaling: None,
        hidden_act: "silu".into(),
        tie_word_embeddings: false,
        torch_dtype: "bfloat16".into(),
        eos_token_id: vec![166101],
        attention_bias: false,
        mlp_bias: false,
    }
}

#[test]
fn classic_fused_binding_pins_qkv_and_gate_up_order() -> Result<()> {
    let c = config();
    let fused = ClassicFused::new(&c, 7);
    fused.validate(7)?;
    assert_eq!(fused.qkv[0].1, vec![c.hidden_size, c.hidden_size]);
    assert_eq!(fused.qkv[1].1, vec![c.kv_dim(), c.hidden_size]);
    assert_eq!(fused.qkv[2].1, vec![c.kv_dim(), c.hidden_size]);
    assert_eq!(fused.gu[0].1, vec![c.intermediate_size, c.hidden_size]);
    assert_eq!(fused.gu[1].1, vec![c.intermediate_size, c.hidden_size]);
    Ok(())
}

#[test]
fn classic_fused_binding_rejects_swapped_orders() {
    let c = config();
    let mut swapped_qk = ClassicFused::new(&c, 3);
    swapped_qk.qkv.swap(0, 1);
    assert!(swapped_qk.validate(3).is_err(), "q/k swap must be rejected");
    let mut swapped_kv = ClassicFused::new(&c, 3);
    swapped_kv.qkv.swap(1, 2);
    assert!(swapped_kv.validate(3).is_err(), "k/v swap must be rejected");
    let mut swapped_gu = ClassicFused::new(&c, 3);
    swapped_gu.gu.swap(0, 1);
    assert!(
        swapped_gu.validate(3).is_err(),
        "gate/up swap must be rejected"
    );
    assert!(
        ClassicFused::new(&c, 3).validate(4).is_err(),
        "layer mismatch must be rejected"
    );
}
