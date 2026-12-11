//! MAGI-2-preview checkpoint manifest builder.
use crate::format::checkpoint::{
    ExpectedTensor, LoadPolicy, MappedCheckpoint, TensorManifest, TensorScope, planned_bytes, put,
};
use anyhow::Result;
use safetensors::Dtype;
use std::collections::BTreeMap;

impl MappedCheckpoint {
    /// MAGI-2-preview transformer: F32 adapters, norms, mHC, sinks and routers, BF16 projections and experts.
    /// The raw router `expert_bias` is Dormant: the publisher's load replaces it with `expert_bias_ema`.
    pub fn magi2_preview_manifest(
        &self,
        spec: &crate::models::magi2::Magi2Spec,
    ) -> Result<TensorManifest> {
        let expected = magi2_preview_expected(spec)?;
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest(
            "MAGI-2-preview",
            expected,
            LoadPolicy::TextOnly,
            planned,
            None,
        )
    }
}

pub(crate) fn magi2_preview_expected(
    spec: &crate::models::magi2::Magi2Spec,
) -> Result<BTreeMap<String, ExpectedTensor>> {
    use Dtype::{BF16, F32};
    let (h, n) = (spec.hidden, spec.streams);
    let wide = n * h;
    let mut expected = BTreeMap::new();
    let mut add = |name: String, dtype, shape: Vec<usize>, scope| {
        put(&mut expected, name, dtype, shape, scope);
    };
    let text = TensorScope::Text;
    for (modality, channels) in [
        ("video", spec.video_in),
        ("audio", spec.audio_in),
        ("text", spec.text_in),
    ] {
        add(
            format!("pre_adapter.{modality}_embedder.weight"),
            F32,
            vec![wide, channels],
            text,
        );
        add(
            format!("pre_adapter.{modality}_embedder.bias"),
            F32,
            vec![wide],
            text,
        );
    }
    add(
        "pre_adapter.rope.bands".into(),
        F32,
        vec![spec.head_dim / 8],
        text,
    );
    for (modality, channels) in [("video", spec.video_in), ("audio", spec.audio_in)] {
        add(
            format!("post_adapter.final_norm_{modality}.weight"),
            F32,
            vec![wide],
            text,
        );
        add(
            format!("post_adapter.final_linear_{modality}.weight"),
            F32,
            vec![channels, wide],
            text,
        );
    }
    let q = spec.heads * spec.head_dim;
    let qkv = q + 2 * spec.kv_heads * spec.head_dim;
    let mix = 2 * n + n * n;
    for layer in 0..spec.layers {
        let p = format!("block.layers.{layer}");
        let m = spec.modalities(layer);
        for (name, dtype, shape) in [
            ("attention.pre_norm.weight", F32, vec![m * h]),
            ("attention.linear_g.weight", BF16, vec![m * spec.heads, h]),
            ("attention.linear_qkv.weight", BF16, vec![m * qkv, h]),
            ("attention.linear_proj.weight", BF16, vec![m * h, q]),
            ("attention.q_norm.weight", F32, vec![m * spec.head_dim]),
            ("attention.k_norm.weight", F32, vec![m * spec.head_dim]),
            ("attention.sinks", F32, vec![spec.sink_tokens, spec.heads]),
            ("mhc_norm.weight", F32, vec![m * wide]),
        ] {
            add(format!("{p}.{name}"), dtype, shape, text);
        }
        for site in ["attn", "mlp"] {
            for stage in ["pre", "post", "res"] {
                add(format!("{p}.mhc_alpha_{stage}_{site}"), F32, vec![1], text);
            }
            add(format!("{p}.mhc_bias_pre_{site}"), F32, vec![n], text);
            add(format!("{p}.mhc_bias_post_{site}"), F32, vec![n], text);
            add(format!("{p}.mhc_bias_res_{site}"), F32, vec![n, n], text);
            add(
                format!("{p}.mhc_phi_fused_{site}"),
                F32,
                vec![wide, mix],
                text,
            );
        }
        if !spec.moe.layers.contains(&layer) {
            let f = spec.dense_ffn;
            add(format!("{p}.mlp.pre_norm.weight"), F32, vec![m * h], text);
            add(
                format!("{p}.mlp.up_gate_proj.weight"),
                BF16,
                vec![m * 2 * f, h],
                text,
            );
            add(
                format!("{p}.mlp.down_proj.weight"),
                BF16,
                vec![m * h, f],
                text,
            );
            continue;
        }
        let moe = &spec.moe;
        let mm = crate::models::magi2::MODALITIES;
        let routed = moe.heads * moe.experts;
        let d_head = h / moe.heads;
        for (name, dtype, shape, scope) in [
            ("pre_norm.weight", F32, vec![mm * h], text),
            ("split_linear.weight", BF16, vec![h, h], text),
            ("merge_linear.weight", BF16, vec![h, h], text),
            (
                "shared_expert_fc1.weight",
                BF16,
                vec![2 * moe.shared_ffn, h],
                text,
            ),
            (
                "shared_expert_fc2.weight",
                BF16,
                vec![h, moe.shared_ffn],
                text,
            ),
            (
                "modality_specific_shared_expert_fc1.weight",
                BF16,
                vec![mm * 2 * moe.modality_ffn, h],
                text,
            ),
            (
                "modality_specific_shared_expert_fc2.weight",
                BF16,
                vec![mm * h, moe.modality_ffn],
                text,
            ),
            ("moe_mlp.gate", F32, vec![routed, d_head], text),
            (
                "moe_mlp.router.expert_bias",
                F32,
                vec![routed],
                TensorScope::Dormant,
            ),
            ("moe_mlp.router.expert_bias_ema", F32, vec![routed], text),
            (
                "moe_mlp.W_gate",
                BF16,
                vec![routed, d_head, moe.expert_ffn],
                text,
            ),
            (
                "moe_mlp.W_up",
                BF16,
                vec![routed, d_head, moe.expert_ffn],
                text,
            ),
            (
                "moe_mlp.W_down",
                BF16,
                vec![routed, moe.expert_ffn, d_head],
                text,
            ),
        ] {
            add(format!("{p}.mlp.{name}"), dtype, shape, scope);
        }
    }
    Ok(expected)
}
