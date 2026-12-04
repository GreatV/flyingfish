use crate::checkpoint::classic_layer_names;

#[test]
fn fused_order_pins_qkv_and_gate_up_halves() {
    let p = "model.layers.3";
    let correct = classic_layer_names(3);
    assert_eq!(
        correct,
        [
            format!("{p}.self_attn.q_proj.weight"),
            format!("{p}.self_attn.k_proj.weight"),
            format!("{p}.self_attn.v_proj.weight"),
            format!("{p}.mlp.gate_proj.weight"),
            format!("{p}.mlp.up_proj.weight"),
            format!("{p}.self_attn.o_proj.weight"),
            format!("{p}.mlp.down_proj.weight"),
        ]
    );
    assert_ne!(classic_layer_names(3), classic_layer_names(4));
}

#[test]
fn fused_order_swaps_change_the_binding() {
    let correct = classic_layer_names(3);
    for (x, y) in [(0, 1), (1, 2), (0, 2), (3, 4)] {
        let mut swapped = correct.clone();
        swapped.swap(x, y);
        assert_ne!(swapped, correct, "swap {x}/{y} must change the binding");
    }
}
