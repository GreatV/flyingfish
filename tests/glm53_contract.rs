use anyhow::{Context, Result};
use flyingfish::experts::catalogue::ExpertCatalogue;
use flyingfish::experts::catalogue::ExpertGeometry;
use flyingfish::experts::catalogue::ExpertLayout;
use flyingfish::experts::catalogue::ExpertRange;
use flyingfish::format::checkpoint::LoadPolicy;
use flyingfish::format::checkpoint::MappedCheckpoint;
use flyingfish::format::checkpoint::TensorScope;
use flyingfish::generate::model::HcPreSource;
use flyingfish::generate::model::HcStage;
use flyingfish::generate::model::HcStagePlan;
use flyingfish::generate::model::HcSublayer;
use flyingfish::generate::model::hc_pre_policy;
use flyingfish::generate::model::hc_stage_plan;
use flyingfish::model_spec::Architecture;
use flyingfish::model_spec::ExpertFormat;
use flyingfish::model_spec::FfnKind;
use flyingfish::model_spec::LinearFormat;
use flyingfish::model_spec::Mixer;
use flyingfish::model_spec::ModelSpec;
use flyingfish::model_spec::RoutedWeightBoundary;
use flyingfish::model_spec::RouterScore;
use flyingfish::model_spec::SwigluRounding;
use flyingfish::plan::work_layout::DsaRowLayout;
use flyingfish::plan::work_layout::RowWorkSpec;
use safetensors::SafeTensors;
use serde_json::{Value, json};
use std::{collections::BTreeSet, io::Write, path::Path};

fn spec() -> ModelSpec {
    let root: Value = serde_json::from_str(include_str!("data/glm53-flash-config.json")).unwrap();
    let generation = json!({"eos_token_id":[154820,154827,154829]});
    ModelSpec::glm5_next(&root, &generation).unwrap()
}

#[test]
fn glm53_normalizes_every_layer_and_fp8_format() {
    let spec = spec();
    assert_eq!(spec.architecture, Architecture::Glm5Next);
    assert_eq!(
        spec.linear_format,
        LinearFormat::fp8_block([128, 128], safetensors::Dtype::F32).unwrap()
    );
    assert_eq!(
        spec.expert_format,
        Some(ExpertFormat::Fp8W8a16Block {
            block: [128, 128],
            scale_dtype: safetensors::Dtype::F32,
        })
    );
    assert_eq!(spec.layers.len(), 45);
    assert_eq!(
        spec.layers
            .iter()
            .filter(|layer| layer.mixer == Mixer::FullAttention)
            .count(),
        11
    );
    assert_eq!(
        spec.layers
            .iter()
            .filter(|layer| layer.mixer == Mixer::Gdn)
            .count(),
        34
    );
    assert_eq!(spec.layers[43].state_index, 10);
    assert_eq!(spec.layers[44].state_index, 33);
    let glm = spec.glm5_next.as_ref().unwrap();
    assert_eq!(glm.dense_layers, 3);
    assert_eq!(glm.nextn_layers, 1);
    assert_eq!((glm.hc_mult, glm.hc_sinkhorn_iters), (4, 20));
    assert_eq!((glm.q_lora_rank, glm.kv_lora_rank), (1536, 512));
    assert_eq!((glm.index_heads, glm.index_head_dim), (32, 128));
    assert_eq!((glm.index_topk, glm.index_kpool), (2048, 4));
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!(moe.score, RouterScore::Sigmoid);
    assert_eq!(spec.swiglu_rounding(), SwigluRounding::ClampedTwice);
    assert_eq!(
        spec.routed_weight_boundary(),
        RoutedWeightBoundary::BeforeContributionBf16
    );
    assert_eq!((moe.experts, moe.experts_per_tok), (288, 8));
    assert_eq!(
        (moe.expert_intermediate, moe.shared_intermediate),
        (2048, 2048)
    );
    let geometry = ExpertGeometry::from_model(&spec).unwrap();
    assert_eq!(geometry.layers, 42);
    let layout = ExpertLayout::new(
        ExpertFormat::Fp8W8a16Block {
            block: [128, 128],
            scale_dtype: safetensors::Dtype::F32,
        },
        &geometry,
    )
    .unwrap();
    assert_eq!(layout.slot_bytes(), 25_171_968);
    let slot = layout.fp8_slot().unwrap();
    assert_eq!(slot.gate_scale.start, 25_165_824);
    assert_eq!(slot.up_scale.start, 25_167_872);
    assert_eq!(slot.down_scale.start, 25_169_920);
    assert_eq!(slot.down_scale.end, 25_171_968);
}

#[test]
fn glm53_uses_the_nine_stage_own_pre_hc_program() -> Result<()> {
    use flyingfish::generate::model::HcPreSource;
    use flyingfish::generate::model::HcStage;
    use flyingfish::generate::model::LayerProgram;
    use flyingfish::generate::model::LayerStage;
    use flyingfish::generate::model::hc_pre_policy;
    use flyingfish::generate::model::layer_program;
    let model = spec();
    let policy = hc_pre_policy(model.architecture)?;
    assert_eq!(
        (policy.attention, policy.ffn),
        (HcPreSource::Own, HcPreSource::Own)
    );
    for layer in 0..model.layers.len() {
        let LayerProgram::Hc(stages) = layer_program(&model, layer)? else {
            anyhow::bail!("GLM layer {layer} does not use the mHC program");
        };
        assert_eq!(stages.len(), 9);
        assert!(matches!(stages[0], LayerStage::Hc(HcStage::Pre)));
        assert!(matches!(stages[3], LayerStage::Hc(HcStage::Post)));
        assert!(matches!(stages[4], LayerStage::Hc(HcStage::Pre)));
        assert!(matches!(stages[7], LayerStage::Hc(HcStage::Post)));
    }
    Ok(())
}

#[test]
fn glm53_native_rows_cover_both_mixers_and_reject_extent_overflow() -> Result<()> {
    let model = spec();
    let gdn = flyingfish::plan::op_contract::GdnSpec::from_model(&model)?;
    assert_eq!((gdn.hk, gdn.hv, gdn.dk, gdn.dv), (64, 64, 128, 128));
    assert_eq!(gdn.rms_eps, 1e-5);
    assert_eq!(gdn.l2_eps, 1e-6);
    assert_eq!(gdn.conv_dim()?, 24576);
    assert_eq!(gdn.state_bytes()?, 4_194_304);
    assert_eq!(gdn.history_bytes()?, 294_912);
    assert!(
        flyingfish::plan::op_contract::GdnSpec { hk: 16, ..gdn }
            .validate()
            .is_err()
    );
    let mut slots = [0, 0];
    for (layer, plan) in model.layers.iter().enumerate() {
        let dsa = (layer + 1).is_multiple_of(4);
        let slot = usize::from(!dsa);
        assert_eq!(
            plan.mixer,
            if dsa {
                Mixer::FullAttention
            } else {
                Mixer::Gdn
            }
        );
        assert_eq!(plan.state_index, slots[slot]);
        assert_eq!(
            plan.ffn,
            if layer < 3 {
                FfnKind::Dense
            } else {
                FfnKind::Moe
            }
        );
        assert!(!plan.rope);
        slots[slot] += 1;
    }
    assert_eq!(slots, [11, 34]);
    let work = RowWorkSpec::new(&model)?;
    assert_eq!((work.hidden, work.intermediate), (4096, 12288));
    assert_eq!((work.projection, work.mixer, work.ab), (24576, 16384, 8256));
    assert!(work.extra_mixer);
    assert_eq!(work.row_bytes()?, 262276);
    for rows in [1, 2, 5, 31, 33, 65] {
        assert_eq!(
            RowWorkSpec::elements(rows, work.projection)?,
            rows * 3 * 64 * 128
        );
        let dsa = DsaRowLayout::new(&model, rows)?;
        let mut end = 0;
        for (range, width) in [
            (&dsa.query, 16384),
            (&dsa.query_residual, 1536),
            (&dsa.latent, 512),
            (&dsa.index_query, 4096),
            (&dsa.index_weights, 32),
            (&dsa.packed, 257),
        ] {
            assert_eq!(range.start, end);
            assert_eq!(range.len(), rows * width);
            assert_eq!(range.start * 2 % 16, 0);
            end = range.end;
        }
        assert_eq!(end, rows * 22817);
        assert!(end <= RowWorkSpec::elements(rows, work.projection)?);
    }
    assert!(DsaRowLayout::new(&model, 0).is_err());
    assert!(DsaRowLayout::new(&model, usize::MAX).is_err());
    let mut wider = model.clone();
    wider.glm5_next.as_mut().unwrap().q_lora_rank = 8192;
    assert_eq!(RowWorkSpec::new(&wider)?.projection, 29473);
    wider.glm5_next.as_mut().unwrap().q_lora_rank = u32::MAX;
    assert!(RowWorkSpec::new(&wider).is_err());
    let mut bad = model;
    bad.gdn.as_mut().unwrap().key_heads = u32::MAX;
    assert!(RowWorkSpec::new(&bad).is_err());
    assert!(RowWorkSpec::elements(usize::MAX, work.projection).is_err());
    println!(
        "PASS glm53_native_row_geometry layers=45 kda=34 dsa=11 row_bytes=262276 overflow_controls=3"
    );
    Ok(())
}

#[test]
fn glm53_rejects_unsupported_semantics() {
    let root: Value = serde_json::from_str(include_str!("data/glm53-flash-config.json")).unwrap();
    let generation = json!({"eos_token_id":[154820,154827,154829]});
    for (pointer, value) in [
        ("/text_config/index_kpool_compress", json!(false)),
        ("/text_config/indexer_types/0", json!("shared")),
        ("/text_config/mlp_layer_types/0", json!("sparse")),
        (
            "/text_config/linear_attn_config/gate_lower_bound",
            json!(1.0),
        ),
        ("/text_config/moe_router_dtype", json!("bfloat16")),
        ("/text_config/routed_scaling_factor", json!(1e100)),
        ("/text_config/rms_norm_eps", json!(1e-100)),
        ("/text_config/qk_rope_head_dim", json!(64)),
        ("/quantization_config/weight_block_size", json!([64, 128])),
    ] {
        let mut bad = root.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(
            ModelSpec::glm5_next(&bad, &generation).is_err(),
            "{pointer}"
        );
    }
    let mut bad = root;
    bad["quantization_config"]["unknown"] = Value::Null;
    assert!(ModelSpec::glm5_next(&bad, &generation).is_err());
}

fn write_checkpoint(
    real: &Path,
    root: &Path,
    rename: Option<(&str, &str)>,
    reshape: Option<(&str, &[usize])>,
) -> Result<()> {
    if root.exists() {
        std::fs::remove_dir_all(root)?;
    }
    std::fs::create_dir_all(root)?;
    for name in ["config.json", "generation_config.json"] {
        std::fs::copy(real.join(name), root.join(name))?;
    }
    let mut index: Value =
        serde_json::from_slice(&std::fs::read(real.join("model.safetensors.index.json"))?)?;
    let shards = index["weight_map"]
        .as_object()
        .context("weight_map missing")?
        .values()
        .map(|value| value.as_str().unwrap().to_owned())
        .collect::<BTreeSet<_>>();
    for shard in shards {
        let file = std::fs::File::open(real.join(&shard))?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let tensors = SafeTensors::deserialize(&map)?;
        let mut header = serde_json::Map::new();
        let mut extent = 0u64;
        for name in tensors.names() {
            let tensor = tensors.tensor(name)?;
            let output_name = rename
                .and_then(|(from, to)| (name == from).then_some(to))
                .unwrap_or(name);
            let shape = reshape
                .and_then(|(from, shape)| (name == from).then_some(shape))
                .unwrap_or(tensor.shape());
            let bytes = (tensor.dtype().bitsize() * shape.iter().product::<usize>() / 8) as u64;
            header.insert(
                output_name.into(),
                json!({
                    "dtype": tensor.dtype().to_string(),
                    "shape": shape,
                    "data_offsets": [extent, extent + bytes],
                }),
            );
            if output_name != name {
                let shard_name = index["weight_map"][name].as_str().unwrap().to_owned();
                index["weight_map"].as_object_mut().unwrap().remove(name);
                index["weight_map"][output_name] = Value::String(shard_name);
            }
            extent += bytes;
        }
        let serialized = serde_json::to_vec(&header)?;
        let mut out = std::fs::File::create(root.join(&shard))?;
        out.write_all(&(serialized.len() as u64).to_le_bytes())?;
        out.write_all(&serialized)?;
        out.set_len(8 + serialized.len() as u64 + extent)?;
    }
    std::fs::write(
        root.join("model.safetensors.index.json"),
        serde_json::to_vec(&index)?,
    )?;
    Ok(())
}

#[test]
#[ignore = "CPU-only official GLM-5.3 checkpoint header audit; set FF_MODEL"]
fn glm53_checkpoint_manifest_and_mutants() -> Result<()> {
    let real = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let spec = ModelSpec::read(&real)?;
    let mapped = MappedCheckpoint::open(&real)?;
    for (policy, bytes, text, mtp, vision) in [
        (LoadPolicy::TextOnly, 319_706_118_392usize, 74_001, 0, 0),
        (LoadPolicy::TextWithVision, 320_833_372_408, 74_001, 0, 347),
        (LoadPolicy::TextWithMtp, 327_199_517_560, 74_001, 1_760, 0),
        (LoadPolicy::VisionOnly, 1_127_254_016, 0, 0, 347),
        (LoadPolicy::MtpOnly, 7_493_399_168, 0, 1_760, 0),
    ] {
        let manifest = mapped.manifest(&spec, policy)?;
        assert_eq!(manifest.resident_bytes, bytes, "{policy:?}");
        assert_eq!(manifest.entries.len(), 76_108, "{policy:?}");
        for (scope, expected) in [
            (TensorScope::Text, text),
            (TensorScope::Mtp, mtp),
            (TensorScope::Vision, vision),
        ] {
            assert_eq!(
                manifest
                    .entries
                    .values()
                    .filter(|entry| entry.load && entry.scope == scope)
                    .count(),
                expected,
                "{policy:?} {scope:?}"
            );
        }
    }
    let text_manifest = mapped.manifest(&spec, LoadPolicy::TextOnly)?;
    let scale = &text_manifest.entries["model.language_model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv"];
    assert_eq!(scale.dtype, safetensors::Dtype::F32);
    assert_eq!(scale.shape, [16, 32]);
    let catalogue = ExpertCatalogue::from_manifest(
        &text_manifest,
        ExpertGeometry::from_model(&spec)?,
        ExpertFormat::Fp8W8a16Block {
            block: [128, 128],
            scale_dtype: safetensors::Dtype::F32,
        },
    )?;
    let ExpertRange::Fp8 {
        gate, down_scale, ..
    } = catalogue.range(0, 0)?
    else {
        anyhow::bail!("FP8 range expected");
    };
    let first =
        &text_manifest.entries["model.language_model.layers.3.mlp.experts.0.gate_proj.weight"];
    assert_eq!(gate.offset, first.data_start + first.data_offsets[0]);
    assert_eq!(down_scale.len, 2048);
    let ExpertRange::Fp8 { gate, .. } = catalogue.range(41, 287)? else {
        anyhow::bail!("FP8 range expected");
    };
    let last =
        &text_manifest.entries["model.language_model.layers.44.mlp.experts.287.gate_proj.weight"];
    assert_eq!(gate.offset, last.data_start + last.data_offsets[0]);
    drop(mapped);

    let root = std::env::temp_dir().join(format!("ff-glm53-manifest-{}", std::process::id()));
    let run = |rename: Option<(&str, &str)>,
               reshape: Option<(&str, &[usize])>|
     -> std::result::Result<String, String> {
        write_checkpoint(&real, &root, rename, reshape).map_err(|error| error.to_string())?;
        let spec = ModelSpec::read(&root).map_err(|error| error.to_string())?;
        let mapped = MappedCheckpoint::open(&root).map_err(|error| error.to_string())?;
        let result = mapped
            .manifest(&spec, LoadPolicy::TextOnly)
            .map(|manifest| manifest.resident_bytes.to_string())
            .map_err(|error| error.to_string());
        std::fs::remove_dir_all(&root).map_err(|error| error.to_string())?;
        result
    };
    assert_eq!(run(None, None).map_err(anyhow::Error::msg)?, "319706118392");
    let error = run(Some(("lm_head.weight", "lm_head_renamed.weight")), None)
        .map_err(anyhow::Error::msg)
        .unwrap_err();
    assert!(
        error.to_string().contains("lm_head_renamed.weight"),
        "{error}"
    );
    let error = run(
        None,
        Some((
            "model.language_model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv",
            &[15, 32],
        )),
    )
    .map_err(anyhow::Error::msg)
    .unwrap_err();
    assert!(
        error.to_string().contains("dtype/shape mismatch"),
        "{error}"
    );
    Ok(())
}

#[test]
fn glm53_hc_pre_policy_is_own_for_both_sublayers() {
    let spec = spec();
    let policy = hc_pre_policy(spec.architecture).unwrap();
    assert_eq!(policy.attention, HcPreSource::Own);
    assert_eq!(policy.ffn, HcPreSource::Own);
    assert_eq!(
        hc_stage_plan(0, HcStage::Pre, policy).unwrap(),
        HcStagePlan::Pre {
            sublayer: HcSublayer::Attention,
            source: HcPreSource::Own,
        }
    );
    assert_eq!(
        hc_stage_plan(4, HcStage::Pre, policy).unwrap(),
        HcStagePlan::Pre {
            sublayer: HcSublayer::Ffn,
            source: HcPreSource::Own,
        }
    );
    // The DeepSeek policy's carried attention source is the discriminating
    // cross-model control.
    assert_ne!(
        hc_stage_plan(0, HcStage::Pre, policy).unwrap(),
        hc_stage_plan(
            0,
            HcStage::Pre,
            hc_pre_policy(Architecture::DeepseekV41).unwrap()
        )
        .unwrap()
    );
    // Architectures without mHC name themselves.
    let error = hc_pre_policy(Architecture::Llama).unwrap_err().to_string();
    assert!(error.contains("Llama"), "{error}");
}
