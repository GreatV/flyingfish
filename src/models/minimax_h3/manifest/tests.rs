use super::*;
use crate::format::checkpoint::*;
use crate::test_support::TempDir;
use anyhow::{Result, ensure};
use safetensors::{Dtype, tensor::TensorView};
use std::collections::{BTreeMap, BTreeSet};

const F32_NAMES: [&str; 18] = [
    "proj_in.bias",
    "proj_in.weight",
    "time_embedder.linear_1.bias",
    "time_embedder.linear_1.weight",
    "time_embedder.linear_2.bias",
    "time_embedder.linear_2.weight",
    "pdd_proj_out.0.bias",
    "pdd_proj_out.0.weight",
    "pdd_proj_out.1.bias",
    "pdd_proj_out.1.weight",
    "pdd_proj_out.2.bias",
    "pdd_proj_out.2.weight",
    "pdd_proj_out.3.bias",
    "pdd_proj_out.3.weight",
    "pdd_proj_out.4.bias",
    "pdd_proj_out.4.weight",
    "pdd_proj_out.5.bias",
    "pdd_proj_out.5.weight",
];

fn published() -> Result<crate::models::minimax_h3::ImageSpec> {
    crate::models::minimax_h3::ImageSpec::parse(&serde_json::from_str(include_str!(
        "../../../../tests/data/minimax-h3-image-transformer-config.json"
    ))?)
}

fn tiny() -> crate::models::minimax_h3::ImageSpec {
    crate::models::minimax_h3::ImageSpec {
        hidden: 32,
        heads: 1,
        head_dim: 32,
        layers: 1,
        refiner_layers: 1,
        ffn: 64,
        in_channels: 4,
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
        pdd_heads: 6,
    }
}

fn write_checkpoint(
    spec: &crate::models::minimax_h3::ImageSpec,
    drop_name: Option<&str>,
    extra: Option<&str>,
) -> Result<TempDir> {
    let dir = TempDir::new("flyingfish-h3-image")?;
    let expected = minimax_h3_image_expected(spec)?;
    let mut owned = Vec::new();
    for (name, (dtype, shape, _)) in &expected {
        if drop_name == Some(name.as_str()) {
            continue;
        }
        owned.push((
            name.clone(),
            vec![0u8; tensor_bytes(*dtype, shape)?],
            *dtype,
            shape.clone(),
        ));
    }
    if let Some(name) = extra {
        owned.push((name.to_owned(), vec![0u8; 4], Dtype::F32, vec![1]));
    }
    let views = owned
        .iter()
        .map(|(name, data, dtype, shape)| {
            Ok((name.as_str(), TensorView::new(*dtype, shape.clone(), data)?))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    safetensors::tensor::serialize_to_file(
        views,
        None,
        &dir.path().join("diffusion_pytorch_model.safetensors"),
    )?;
    Ok(dir)
}

#[test]
fn minimax_h3_image_expected_names_match_the_published_set() -> Result<()> {
    let spec = published()?;
    let expected = minimax_h3_image_expected(&spec)?;
    let f32_names = expected
        .iter()
        .filter(|(_, (dtype, _, _))| *dtype == Dtype::F32)
        .map(|(name, _)| name.as_str())
        .collect::<BTreeSet<_>>();
    let bf16 = expected
        .values()
        .filter(|(dtype, _, _)| *dtype == Dtype::BF16)
        .count();
    let dormant = expected
        .values()
        .filter(|(_, _, scope)| *scope == TensorScope::Dormant)
        .count();
    ensure!(
        expected.len() == 644
            && bf16 == 626
            && dormant == 100
            && f32_names == F32_NAMES.into_iter().collect::<BTreeSet<_>>()
            && !expected
                .keys()
                .any(|name| name.contains("audio") || name.starts_with("proj_out.")),
        "published image tensor set"
    );
    ensure!(
        expected["proj_in.weight"].1 == [5376, 96]
            && expected["pdd_proj_out.0.weight"].1 == [96, 5376]
            && expected["pdd_proj_out.5.weight"].1 == [96, 5376]
            && expected["transformer_blocks.0.adaln_proj.linear.weight"].1 == [96768, 2688]
            && expected["transformer_blocks.0.adaln_proj.linear.weight"].2 == TensorScope::Dormant
            && !expected.contains_key("token_refiner.refiner_blocks.0.adaln_proj.linear.weight"),
        "published image shapes"
    );
    Ok(())
}

#[test]
fn minimax_h3_image_manifest_rejects_a_missing_head_and_an_audio_key() -> Result<()> {
    let spec = tiny();
    let complete = write_checkpoint(&spec, None, None)?;
    let manifest = MappedCheckpoint::open_component(complete.path(), "diffusion_pytorch_model")?
        .minimax_h3_image_manifest(&spec)?;
    ensure!(
        manifest.entries.len() == 46
            && manifest.entries["pdd_proj_out.5.weight"].dtype == Dtype::F32
            && manifest.entries["pdd_proj_out.5.weight"].load
            && manifest.entries["transformer_blocks.0.adaln_proj.linear.weight"].scope
                == TensorScope::Dormant
            && !manifest.entries["transformer_blocks.0.adaln_proj.linear.weight"].load,
        "tiny image manifest"
    );
    let missing = write_checkpoint(&spec, Some("pdd_proj_out.5.weight"), None)?;
    ensure!(
        MappedCheckpoint::open_component(missing.path(), "diffusion_pytorch_model")?
            .minimax_h3_image_manifest(&spec)
            .is_err(),
        "accepted a checkpoint missing pdd_proj_out.5"
    );
    let audio = write_checkpoint(&spec, None, Some("audio_proj_in.weight"))?;
    ensure!(
        MappedCheckpoint::open_component(audio.path(), "diffusion_pytorch_model")?
            .minimax_h3_image_manifest(&spec)
            .is_err(),
        "accepted an audio projection"
    );
    Ok(())
}

#[test]
fn open_component_shards_skips_unneeded_shards_and_rejects_missing_active_shard() -> Result<()> {
    let dir = TempDir::new("flyingfish-shard-filter")?;
    let active_bytes = safetensors::serialize(
        [(
            "active.weight",
            TensorView::new(Dtype::BF16, vec![4], &[0u8; 8])?,
        )],
        None,
    )?;
    let dormant_bytes = safetensors::serialize(
        [(
            "dormant.weight",
            TensorView::new(Dtype::BF16, vec![4], &[0u8; 8])?,
        )],
        None,
    )?;
    std::fs::write(
        dir.path().join("model-00001-of-00002.safetensors"),
        active_bytes,
    )?;
    std::fs::write(
        dir.path().join("model-00002-of-00002.safetensors"),
        dormant_bytes,
    )?;
    let index = serde_json::json!({
        "weight_map": {
            "active.weight": "model-00001-of-00002.safetensors",
            "dormant.weight": "model-00002-of-00002.safetensors"
        }
    });
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&index)?,
    )?;

    let expected = BTreeMap::from([
        (
            "active.weight".to_owned(),
            (Dtype::BF16, vec![4], TensorScope::Text),
        ),
        (
            "dormant.weight".to_owned(),
            (Dtype::BF16, vec![4], TensorScope::Dormant),
        ),
    ]);
    let full = MappedCheckpoint::open_component(dir.path(), "model")?.assemble_manifest(
        "two shards",
        expected.clone(),
        LoadPolicy::TextOnly,
        8,
        None,
    )?;
    assert_eq!((full.entries.len(), full.resident_bytes), (2, 8));
    // Removing shard 2 succeeds when only shard 1 is requested; full open fails.
    std::fs::remove_file(dir.path().join("model-00002-of-00002.safetensors"))?;
    assert!(MappedCheckpoint::open_component(dir.path(), "model").is_err());
    let partial =
        MappedCheckpoint::open_component_shards(dir.path(), "model", |n| n == "active.weight")?;
    assert_eq!(partial.index.weight_map.len(), 2);
    assert_eq!(partial.tensor("active.weight")?.shape(), &[4]);
    assert!(partial.tensor("dormant.weight").is_err());
    assert!(
        partial
            .assemble_manifest("two shards", expected, LoadPolicy::TextOnly, 8, None)
            .is_err()
    );

    // Removing shard 1 fails even with the active filter.
    std::fs::remove_file(dir.path().join("model-00001-of-00002.safetensors"))?;
    assert!(
        MappedCheckpoint::open_component_shards(dir.path(), "model", |n| n == "active.weight")
            .is_err()
    );
    Ok(())
}

#[test]
fn q38_manifest_accepts_f32_only_for_gdn_a_log_and_norm_weight() -> Result<()> {
    let dir = TempDir::new("ff-q38-gdn-f32")?;
    let f32_bytes: Vec<u8> = [1.0f32, -2.0, 0.5, 0.25]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let a_log = "model.language_model.layers.0.linear_attn.A_log";
    let norm_w = "model.language_model.layers.0.linear_attn.norm.weight";
    let other = "model.language_model.layers.0.linear_attn.dt_bias";
    let write_shard = |file: &str, name: &str| -> Result<()> {
        let shard = safetensors::serialize(
            [(
                name.to_owned(),
                TensorView::new(Dtype::F32, vec![4], &f32_bytes)?,
            )],
            None,
        )?;
        std::fs::write(dir.path().join(file), shard)?;
        let index = serde_json::json!({ "weight_map": { name: file } });
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&index)?,
        )?;
        Ok(())
    };
    for allowed in [a_log, norm_w] {
        write_shard("model-00001-of-00001.safetensors", allowed)?;
        let expected = BTreeMap::from([(
            allowed.to_owned(),
            (Dtype::BF16, vec![4], TensorScope::Text),
        )]);
        let cp = MappedCheckpoint::open_component(dir.path(), "model")?;
        let manifest =
            cp.assemble_manifest("Q38", expected.clone(), LoadPolicy::TextOnly, 8, None)?;
        assert_eq!(manifest.entries[allowed].dtype, Dtype::F32);
        assert_eq!(manifest.resident_bytes, f32_bytes.len());
        assert!(
            cp.assemble_manifest("Qwen3", expected, LoadPolicy::TextOnly, 8, None)
                .is_err(),
            "non-Q38 manifest accepted F32 for {allowed}"
        );
    }
    write_shard("model-00001-of-00001.safetensors", other)?;
    let expected = BTreeMap::from([(other.to_owned(), (Dtype::BF16, vec![4], TensorScope::Text))]);
    assert!(
        MappedCheckpoint::open_component(dir.path(), "model")?
            .assemble_manifest("Q38", expected, LoadPolicy::TextOnly, 8, None)
            .is_err()
    );
    Ok(())
}

#[test]
fn hyperflow_expected_tensors_follow_the_role_table() -> Result<()> {
    let bare = crate::models::minimax_h3::H3Spec {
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
    };
    let mini = minimax_h3_expected(&bare)?;
    ensure!(
        mini.contains_key("transformer_blocks.1.attn.to_q.weight")
            && mini.contains_key("transformer_blocks.0.attn.to_q.weight")
            && !mini.keys().any(|name| name.starts_with("endpoint_")),
        "MiniMax expected set changed"
    );
    let mut spec = bare;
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
