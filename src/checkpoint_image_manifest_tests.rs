use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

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

fn published() -> Result<crate::minimax_h3::ImageSpec> {
    crate::minimax_h3::ImageSpec::parse(&serde_json::from_str(include_str!(
        "../tests/data/minimax-h3-image-transformer-config.json"
    ))?)
}

fn tiny() -> crate::minimax_h3::ImageSpec {
    crate::minimax_h3::ImageSpec {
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

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_checkpoint(
    spec: &crate::minimax_h3::ImageSpec,
    drop_name: Option<&str>,
    extra: Option<&str>,
) -> Result<Scratch> {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "flyingfish-h3-image-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir)?;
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
        &dir.join("diffusion_pytorch_model.safetensors"),
    )?;
    Ok(Scratch(dir))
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
    let manifest = MappedCheckpoint::open_component(&complete.0, "diffusion_pytorch_model")?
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
        MappedCheckpoint::open_component(&missing.0, "diffusion_pytorch_model")?
            .minimax_h3_image_manifest(&spec)
            .is_err(),
        "accepted a checkpoint missing pdd_proj_out.5"
    );
    let audio = write_checkpoint(&spec, None, Some("audio_proj_in.weight"))?;
    ensure!(
        MappedCheckpoint::open_component(&audio.0, "diffusion_pytorch_model")?
            .minimax_h3_image_manifest(&spec)
            .is_err(),
        "accepted an audio projection"
    );
    Ok(())
}

#[test]
fn open_component_shards_skips_unneeded_shards_and_rejects_missing_active_shard() -> Result<()> {
    let root = std::env::temp_dir().join(format!("flyingfish-shard-filter-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let dir = Scratch(root);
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
    std::fs::write(dir.0.join("model-00001-of-00002.safetensors"), active_bytes)?;
    std::fs::write(
        dir.0.join("model-00002-of-00002.safetensors"),
        dormant_bytes,
    )?;
    let index = serde_json::json!({
        "weight_map": {
            "active.weight": "model-00001-of-00002.safetensors",
            "dormant.weight": "model-00002-of-00002.safetensors"
        }
    });
    std::fs::write(
        dir.0.join("model.safetensors.index.json"),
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
    let full = MappedCheckpoint::open_component(&dir.0, "model")?.assemble_manifest(
        "two shards",
        expected.clone(),
        LoadPolicy::TextOnly,
        8,
        None,
    )?;
    assert_eq!((full.entries.len(), full.resident_bytes), (2, 8));
    // Removing shard 2 succeeds when only shard 1 is requested; full open fails.
    std::fs::remove_file(dir.0.join("model-00002-of-00002.safetensors"))?;
    assert!(MappedCheckpoint::open_component(&dir.0, "model").is_err());
    let partial =
        MappedCheckpoint::open_component_shards(&dir.0, "model", |n| n == "active.weight")?;
    assert_eq!(partial.index.weight_map.len(), 2);
    assert_eq!(partial.tensor("active.weight")?.shape(), &[4]);
    assert!(partial.tensor("dormant.weight").is_err());
    let error = partial
        .assemble_manifest("two shards", expected, LoadPolicy::TextOnly, 8, None)
        .expect_err("incomplete full manifest")
        .to_string();
    assert!(
        error.contains("dormant.weight") && error.contains("model-00002-of-00002.safetensors"),
        "{error}"
    );

    // Removing shard 1 fails even with the active filter.
    std::fs::remove_file(dir.0.join("model-00001-of-00002.safetensors"))?;
    assert!(
        MappedCheckpoint::open_component_shards(&dir.0, "model", |n| n == "active.weight").is_err()
    );
    Ok(())
}

#[test]
fn q38_manifest_accepts_f32_only_for_gdn_a_log_and_norm_weight() -> Result<()> {
    let root = std::env::temp_dir().join(format!("ff-q38-gdn-f32-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let dir = Scratch(root);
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
                safetensors::tensor::TensorView::new(Dtype::F32, vec![4], &f32_bytes)?,
            )],
            None,
        )?;
        std::fs::write(dir.0.join(file), shard)?;
        let index = serde_json::json!({ "weight_map": { name: file } });
        std::fs::write(
            dir.0.join("model.safetensors.index.json"),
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
        let cp = MappedCheckpoint::open_component(&dir.0, "model")?;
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
    let err = MappedCheckpoint::open_component(&dir.0, "model")?
        .assemble_manifest("Q38", expected, LoadPolicy::TextOnly, 8, None)
        .expect_err("Q38 manifest accepted F32 for non-override role")
        .to_string();
    assert!(err.contains(other), "{err}");
    Ok(())
}
