use super::*;
use crate::minimax_h3::H3Spec;
use std::collections::{BTreeMap, BTreeSet};

fn bare() -> H3Spec {
    H3Spec {
        hidden: 32,
        heads: 1,
        head_dim: 32,
        layers: 3,
        refiner_layers: 1,
        ffn: 16,
        in_channels: 4,
        audio_in_channels: 4,
        patch: [1, 2, 2],
        text_dim: 16,
        freq_dim: 8,
        time_hidden: 16,
        time_dim: 8,
        rope_freq_dim: 4,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
        final_norm_eps: 1e-5,
        hyperflow_gate: None,
        dropped_blocks: None,
        lowrank_ranks: None,
        int8_convrot: None,
    }
}

#[test]
fn hyperflow_expected_tensors_follow_the_role_table() -> Result<()> {
    let mini = minimax_h3_expected(&bare())?;
    ensure!(
        mini.contains_key("transformer_blocks.1.attn.to_q.weight")
            && mini.contains_key("transformer_blocks.0.attn.to_q.weight")
            && !mini.keys().any(|name| name.starts_with("endpoint_")),
        "MiniMax expected set changed"
    );
    let mut spec = bare();
    spec.hyperflow_gate = Some(0.25);
    ensure!(spec.is_hyperflow().is_err(), "partial HyperFlow fields");
    spec.dropped_blocks = Some(vec![1]);
    spec.lowrank_ranks = Some(BTreeMap::from([(
        "transformer_blocks.2.ff.net.2".to_owned(),
        2,
    )]));
    spec.int8_convrot = Some((
        256,
        BTreeSet::from(["transformer_blocks.0.attn.to_q".to_owned()]),
    ));
    let expected = minimax_h3_expected(&spec)?;
    ensure!(
        expected.get("transformer_blocks.0.attn.to_q.qweight")
            == Some(&(Dtype::I8, vec![32, 32], TensorScope::Text))
            && expected.get("transformer_blocks.0.attn.to_q.wscale")
                == Some(&(Dtype::F32, vec![32], TensorScope::Text))
            && !expected.contains_key("transformer_blocks.0.attn.to_q.weight"),
        "int8 role"
    );
    ensure!(
        expected.get("transformer_blocks.2.ff.net.2.down.weight")
            == Some(&(Dtype::BF16, vec![2, 16], TensorScope::Text))
            && expected.get("transformer_blocks.2.ff.net.2.up.weight")
                == Some(&(Dtype::BF16, vec![32, 2], TensorScope::Text))
            && !expected.contains_key("transformer_blocks.2.ff.net.2.weight"),
        "low-rank role"
    );
    ensure!(
        expected
            .keys()
            .all(|name| !name.starts_with("transformer_blocks.1.")),
        "dropped block tensors"
    );
    ensure!(
        expected.get("endpoint_time_embedder.linear_1.weight")
            == Some(&(Dtype::F32, vec![16, 8], TensorScope::Text))
            && expected.get("endpoint_time_embedder.linear_2.weight")
                == Some(&(Dtype::F32, vec![8, 16], TensorScope::Text))
            && expected.contains_key("endpoint_time_embedder.linear_1.bias")
            && expected.contains_key("endpoint_time_embedder.linear_2.bias"),
        "endpoint embedder"
    );
    ensure!(
        expected.get("token_refiner.refiner_blocks.0.attn.to_q.weight")
            == Some(&(Dtype::BF16, vec![32, 32], TensorScope::Text)),
        "refiner stays dense"
    );
    ensure!(spec.block_linears().len() == 18, "kept linears");
    Ok(())
}
