//! MAGI-2 checkpoint manifest builder.
use crate::format::checkpoint::{
    ExpectedTensor, LoadPolicy, MappedCheckpoint, TensorManifest, TensorScope, planned_bytes, put,
};
use anyhow::Result;
use safetensors::Dtype;
use std::collections::BTreeMap;

impl MappedCheckpoint {
    /// MAGI-2 transformer: F32 adapters, norms, mHC, attention gates/sinks and routers;
    /// BF16 QKV/output projections, MLPs and routed experts.
    pub fn magi2_manifest(&self, spec: &crate::models::magi2::Magi2Spec) -> Result<TensorManifest> {
        let expected = magi2_expected(spec)?;
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest("MAGI-2", expected, LoadPolicy::TextOnly, planned, None)
    }
}

pub(crate) fn magi2_expected(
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
    for (modality, channels) in [("video", spec.video_in), ("audio", spec.audio_in)] {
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
            ("attention.linear_g.weight", F32, vec![m * spec.heads, h]),
            ("attention.linear_qkv.weight", BF16, vec![m * qkv, h]),
            ("attention.linear_proj.weight", BF16, vec![m * h, q]),
            ("attention.q_norm.weight", F32, vec![m * spec.head_dim]),
            ("attention.k_norm.weight", F32, vec![m * spec.head_dim]),
            ("attention.sinks", F32, vec![spec.heads]),
            ("mhc_attn.proj.weight", F32, vec![m * mix, wide]),
            ("mhc_attn.bias", F32, vec![mix]),
            ("mhc_mlp.proj.weight", F32, vec![m * mix, wide]),
            ("mhc_mlp.bias", F32, vec![mix]),
        ] {
            add(format!("{p}.{name}"), dtype, shape, text);
        }
        if !spec.moe.layers.contains(&layer) {
            let f = spec.dense_ffn;
            add(format!("{p}.mlp.pre_norm.weight"), F32, vec![m * h], text);
            add(
                format!("{p}.mlp.gate_up_proj.weight"),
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
        let mid = spec.moe_mid();
        let d_head = mid / moe.heads;
        for (name, dtype, shape) in [
            ("pre_norm.weight", F32, vec![mm * h]),
            ("split_linear.weight", BF16, vec![mid, h]),
            ("merge_linear.weight", BF16, vec![h, mid]),
            (
                "shared_gate_up_proj.weight",
                BF16,
                vec![2 * moe.shared_ffn, h],
            ),
            ("shared_down_proj.weight", BF16, vec![h, moe.shared_ffn]),
            (
                "modality_gate_up_proj.weight",
                BF16,
                vec![mm * 2 * moe.modality_ffn, h],
            ),
            (
                "modality_down_proj.weight",
                BF16,
                vec![mm * h, moe.modality_ffn],
            ),
            ("moe_mlp.router.weight", F32, vec![routed, d_head]),
            ("moe_mlp.router.expert_bias", F32, vec![routed]),
            (
                "moe_mlp.W_gate_up",
                BF16,
                vec![routed, 2 * moe.expert_ffn, d_head],
            ),
            ("moe_mlp.W_down", BF16, vec![routed, d_head, moe.expert_ffn]),
        ] {
            add(format!("{p}.mlp.{name}"), dtype, shape, text);
        }
    }
    Ok(expected)
}
