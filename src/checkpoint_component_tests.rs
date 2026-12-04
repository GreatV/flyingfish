use super::glm5_next::*;
use super::*;

/// Counts and bytes of the published Qwen3.8-27B-FP8 vision and MTP tensors (vision 333 / 921,460,192 B,
/// MTP 22 / 477,199,744 B).
#[test]
fn q38_vision_and_mtp_census_is_derived_from_config() -> Result<()> {
    let mut spec = crate::model_spec::ModelSpec::qwen(
        &serde_json::from_str(include_str!("../tests/data/q38-config.json"))?,
        &serde_json::Value::Null,
    )?;
    let census = |spec: &crate::model_spec::ModelSpec| -> Result<[(usize, usize); 2]> {
        let mut expected = BTreeMap::new();
        MappedCheckpoint::qwen_vision_entries(
            spec,
            crate::model_spec::Architecture::Qwen35Text,
            &mut expected,
        )?;
        MappedCheckpoint::qwen35_mtp_entries(spec, &mut expected);
        let mut out = [(0, 0); 2];
        for (dtype, shape, scope) in expected.values() {
            let slot = &mut out[usize::from(*scope == TensorScope::Mtp)];
            slot.0 += 1;
            slot.1 += tensor_bytes(*dtype, shape)?;
        }
        Ok(out)
    };
    assert_eq!(census(&spec)?, [(333, 921_460_192), (22, 477_199_744)]);
    spec.mtp_layers = 0;
    assert_eq!(census(&spec)?, [(333, 921_460_192), (0, 0)]);
    Ok(())
}

#[test]
fn flat_llama_manifest_census_is_derived_from_config() -> Result<()> {
    let c = crate::config::Config {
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
    };
    let spec = crate::model_spec::ModelSpec::from_llama(&c)?;
    let mut expected = BTreeMap::new();
    MappedCheckpoint::text_entries(&spec, &mut expected)?;
    ensure!(
        expected.len() == 471,
        "flat Llama census: {} tensors",
        expected.len()
    );
    ensure!(
        expected["model.embed_tokens.weight"].1 == [166912, 7168]
            && expected["lm_head.weight"].1 == [166912, 7168],
        "untied embed and lm_head"
    );
    ensure!(
        expected["model.layers.0.self_attn.q_proj.weight"].1 == [7168, 7168],
        "q_proj out width is q_width, not 2*q_width"
    );
    ensure!(
        expected["model.layers.0.mlp.down_proj.weight"].1 == [7168, 22016],
        "down_proj stored layout"
    );
    ensure!(
        !expected
            .keys()
            .any(|k| k.contains("language_model") || k.contains("q_norm") || k.contains("k_norm")),
        "flat Llama has no language_model prefix or q/k norms"
    );
    ensure!(
        planned_bytes(&expected, LoadPolicy::TextOnly)? == 66237954048,
        "flat Llama published BF16 payload"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn classic_fused_order_rejects_swapped_groups() -> Result<()> {
    let layer = 3;
    let correct = classic_layer_names(layer).to_vec();
    validate_classic_order(layer, &correct)?;
    let mut qk = correct.clone();
    qk.swap(0, 1);
    assert!(
        validate_classic_order(layer, &qk).is_err(),
        "q/k swap must be rejected"
    );
    let mut kv = correct.clone();
    kv.swap(1, 2);
    assert!(
        validate_classic_order(layer, &kv).is_err(),
        "k/v swap must be rejected"
    );
    let mut gu = correct.clone();
    gu.swap(3, 4);
    assert!(
        validate_classic_order(layer, &gu).is_err(),
        "gate/up swap must be rejected"
    );
    let mut qv = correct.clone();
    qv.swap(0, 2);
    assert!(
        validate_classic_order(layer, &qv).is_err(),
        "q/v swap must be rejected"
    );
    assert!(
        validate_classic_order(layer + 1, &correct).is_err(),
        "layer mismatch must be rejected"
    );
    Ok(())
}

#[test]
fn music3_qwen3_manifest_geometry() -> Result<()> {
    let root = serde_json::from_str(include_str!("../tests/data/music3-qwen3-config.json"))?;
    let spec = crate::model_spec::ModelSpec::qwen3(&root)?;
    let mut expected = BTreeMap::new();
    MappedCheckpoint::text_entries(&spec, &mut expected)?;
    ensure!(
        expected.len() == 399 && planned_bytes(&expected, LoadPolicy::TextOnly)? == 17_168_951_296,
        "Qwen3 manifest census"
    );
    ensure!(
        expected["model.layers.0.self_attn.q_proj.weight"].1 == [4096, 4096]
            && expected["model.layers.0.self_attn.k_norm.weight"].1 == [128],
        "Qwen3 ungated Q/QK norm layout"
    );
    Ok(())
}

#[test]
#[ignore = "CPU-only published checkpoint; set FF_MODEL to Music3"]
fn music3_qwen3_manifest_rejects_missing_norm() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?)
        .join("language_model");
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    let mapped = MappedCheckpoint::open(&dir)?;
    mapped.manifest(&spec, LoadPolicy::TextOnly)?;
    let mut expected = BTreeMap::new();
    MappedCheckpoint::text_entries(&spec, &mut expected)?;
    expected
        .remove("model.layers.0.self_attn.q_norm.weight")
        .context("missing Q norm")?;
    let bytes = planned_bytes(&expected, LoadPolicy::TextOnly)?;
    ensure!(
        mapped
            .assemble_manifest(
                "Qwen3 norm control",
                expected,
                LoadPolicy::TextOnly,
                bytes,
                None
            )
            .is_err(),
        "Qwen3 missing Q norm was accepted"
    );
    println!("PASS music3_qwen3_manifest missing_norm_control=rejected");
    Ok(())
}

fn glm_consumer_roles(mixer: crate::model_spec::Mixer, dense: bool) -> Result<BTreeSet<String>> {
    let mut roles = BTreeSet::from([
        GLM_INPUT_LAYERNORM.to_owned(),
        GLM_POST_ATTENTION_LAYERNORM.to_owned(),
        format!("{GLM_HC_ATTN}{GLM_HC_FN_SUFFIX}"),
        format!("{GLM_HC_ATTN}{GLM_HC_BASE_SUFFIX}"),
        format!("{GLM_HC_ATTN}{GLM_HC_SCALE_SUFFIX}"),
        format!("{GLM_HC_FFN}{GLM_HC_FN_SUFFIX}"),
        format!("{GLM_HC_FFN}{GLM_HC_BASE_SUFFIX}"),
        format!("{GLM_HC_FFN}{GLM_HC_SCALE_SUFFIX}"),
    ]);
    match mixer {
        crate::model_spec::Mixer::FullAttention => roles.extend([
            GLM_DSA_Q_A_PROJ.to_owned(),
            format!("self_attn.{GLM_DSA_Q_A_NORM}"),
            GLM_DSA_Q_B_PROJ.to_owned(),
            GLM_DSA_KV_A_PROJ.to_owned(),
            format!("self_attn.{GLM_DSA_KV_A_NORM}"),
            GLM_DSA_KV_B_PROJ.to_owned(),
            GLM_ATTN_O_PROJ.to_owned(),
            GLM_DSA_INDEX_APE.to_owned(),
            GLM_DSA_INDEX_GATE.to_owned(),
            format!("self_attn.{GLM_DSA_INDEX_K_BIAS}"),
            format!("self_attn.{GLM_DSA_INDEX_K_NORM}"),
            GLM_DSA_INDEX_WEIGHTS_PROJ.to_owned(),
            GLM_DSA_INDEX_WK.to_owned(),
            GLM_DSA_INDEX_WQ_B.to_owned(),
        ]),
        crate::model_spec::Mixer::Gdn => {
            roles.extend([
                format!("self_attn.{GLM_ATTN_A_LOG}"),
                format!("self_attn.{GLM_ATTN_DT_BIAS}"),
                GLM_ATTN_B_PROJ.to_owned(),
                GLM_ATTN_F_A_PROJ.to_owned(),
                GLM_ATTN_F_B_PROJ.to_owned(),
                GLM_ATTN_G_A_PROJ.to_owned(),
                GLM_ATTN_G_B_PROJ.to_owned(),
                format!("self_attn.{}.weight", GLM_ATTN_K_CONV),
                GLM_ATTN_K_PROJ.to_owned(),
                GLM_ATTN_O_NORM.to_owned(),
                GLM_ATTN_O_PROJ.to_owned(),
                format!("self_attn.{}.weight", GLM_ATTN_Q_CONV),
                GLM_ATTN_Q_PROJ.to_owned(),
                GLM_ATTN_QV_PROJ.to_owned(),
                format!("self_attn.{}.weight", GLM_ATTN_V_CONV),
                GLM_ATTN_V_PROJ.to_owned(),
            ]);
        }
    }
    if dense {
        roles.extend([
            GLM_MLP_DOWN_PROJ.to_owned(),
            GLM_MLP_GATE_PROJ.to_owned(),
            GLM_MLP_GATE_UP_PROJ.to_owned(),
            GLM_MLP_UP_PROJ.to_owned(),
        ]);
    } else {
        roles.extend([
            GLM_MLP_GATE.to_owned(),
            GLM_MLP_SCORE_BIAS.to_owned(),
            GLM_MLP_SHARED_DOWN.to_owned(),
            GLM_MLP_SHARED_GATE.to_owned(),
            GLM_MLP_SHARED_UP.to_owned(),
        ]);
    }
    ensure!(!roles.is_empty(), "empty GLM consumer role census");
    Ok(roles)
}

fn validate_glm_roles(
    mixer: crate::model_spec::Mixer,
    dense: bool,
    roles: &BTreeSet<String>,
) -> Result<()> {
    let expected = match (mixer, dense) {
        (crate::model_spec::Mixer::FullAttention, false) => 27,
        (crate::model_spec::Mixer::FullAttention, true) => 26,
        (crate::model_spec::Mixer::Gdn, false) => 29,
        (crate::model_spec::Mixer::Gdn, true) => 28,
    };
    ensure!(
        roles.len() == expected,
        "GLM role count mixer={mixer:?} dense={dense}: {} != {expected}; roles={roles:?}",
        roles.len()
    );
    for role in [GLM_INPUT_LAYERNORM, GLM_POST_ATTENTION_LAYERNORM] {
        ensure!(roles.contains(role), "GLM norm role missing: {role}");
    }
    for role in [
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "post_per_layer_input_norm.weight",
    ] {
        ensure!(
            !roles.contains(role),
            "Gemma-only norm in GLM census: {role}"
        );
    }
    Ok(())
}

#[test]
fn glm_consumer_roles_exclude_conditional_gemma_norms() -> Result<()> {
    use crate::model_spec::Mixer;
    for mixer in [Mixer::FullAttention, Mixer::Gdn] {
        for dense in [false, true] {
            let roles = glm_consumer_roles(mixer, dense)?;
            println!("GLM_ROLE_CENSUS mixer={mixer:?} dense={dense} roles={roles:?}");
            validate_glm_roles(mixer, dense, &roles)?;
        }
    }
    let mut mutant = glm_consumer_roles(Mixer::FullAttention, true)?;
    mutant.remove(GLM_INPUT_LAYERNORM);
    mutant.insert("input_layernorm.weighX".to_owned());
    ensure!(
        validate_glm_roles(Mixer::FullAttention, true, &mutant).is_err(),
        "changed GLM suffix was accepted"
    );
    println!("GLM_ROLE_MUTANT changed_suffix=rejected");
    Ok(())
}

#[test]
#[ignore = "requires the published GLM safetensors index"]
fn glm_production_binding_index() -> Result<()> {
    let directory = std::env::var_os("FF_GLM_MODEL").context("FF_GLM_MODEL is required")?;
    let directory = Path::new(&directory);
    let spec = crate::model_spec::ModelSpec::read(directory)?;
    ensure!(
        spec.architecture == crate::model_spec::Architecture::Glm5Next,
        "GLM census architecture mismatch"
    );
    let index: Index = serde_json::from_slice(&std::fs::read(
        directory.join("model.safetensors.index.json"),
    )?)?;
    let mut inventory = BTreeMap::new();
    MappedCheckpoint::glm5_next_entries(&spec, &mut inventory)?;
    let mut requested = BTreeSet::new();
    let mut missing = Vec::new();
    let mut resolve = |name: String| {
        let fused = (name.ends_with(GLM_MLP_GATE_UP_PROJ)
            && index
                .weight_map
                .contains_key(&name.replace(GLM_MLP_GATE_UP_PROJ, GLM_MLP_GATE_PROJ))
            && index
                .weight_map
                .contains_key(&name.replace(GLM_MLP_GATE_UP_PROJ, GLM_MLP_UP_PROJ)))
            || (name.ends_with(GLM_ATTN_QV_PROJ)
                && index
                    .weight_map
                    .contains_key(&name.replace(GLM_ATTN_QV_PROJ, GLM_ATTN_Q_PROJ))
                && index
                    .weight_map
                    .contains_key(&name.replace(GLM_ATTN_QV_PROJ, GLM_ATTN_V_PROJ)));
        if requested.insert(name.clone()) && !index.weight_map.contains_key(&name) && !fused {
            missing.push(name);
        }
    };
    for role in [GLM_EMBED_TOKENS, GLM_LANGUAGE_NORM, GLM_LM_HEAD] {
        resolve(role.to_owned());
    }
    for (layer, plan) in spec.layers.iter().enumerate() {
        let prefix = format!("model.language_model.layers.{layer}.");
        for role in glm_consumer_roles(plan.mixer, plan.ffn == crate::model_spec::FfnKind::Dense)? {
            resolve(format!("{prefix}{role}"));
        }
        for (name, (_, _, scope)) in &inventory {
            if *scope == TensorScope::Text && name.starts_with(&prefix) {
                resolve(name.clone());
            }
        }
    }
    let first = missing.first().map_or("none", String::as_str);
    println!(
        "GLM_BINDING_CENSUS requested={} resolved={} missing={} first_missing={first} layers={} upload_bytes=0",
        requested.len(),
        requested.len() - missing.len(),
        missing.len(),
        spec.layers.len()
    );
    ensure!(
        missing.is_empty(),
        "GLM binding requests are missing from the official index: {first}"
    );
    Ok(())
}

#[test]
#[ignore = "requires the published GLM checkpoint"]
fn glm_published_native_storage() -> Result<()> {
    let root = std::env::var_os("FF_GLM_MODEL").context("FF_GLM_MODEL is required")?;
    let root = std::path::Path::new(&root);
    let spec = crate::model_spec::ModelSpec::read(root)?;
    let mapped = MappedCheckpoint::open(root)?;
    let manifest = mapped.manifest(&spec, LoadPolicy::TextOnly)?;
    let mut counts = [0usize; 2];
    for (name, entry) in &manifest.entries {
        if !entry.load || !entry.role.starts_with("hc_") {
            continue;
        }
        ensure!(
            entry.native_byte_storage(),
            "mHC native storage missing: {name}"
        );
        match entry.dtype {
            Dtype::BF16 => counts[0] += 1,
            Dtype::F32 => counts[1] += 1,
            dtype => anyhow::bail!("unexpected published mHC dtype {dtype:?}: {name}"),
        }
    }
    ensure!(
        counts == [90, 180],
        "published mHC census mismatch: {counts:?}"
    );
    println!("PASS glm_published_native_storage bf16_fn=90 f32=180 conversion=0");
    Ok(())
}

#[test]
fn glm_native_manifest_preserves_roles_and_projection_extents() -> Result<()> {
    let root = serde_json::from_str(include_str!("../tests/data/glm53-flash-config.json"))?;
    let mut spec = crate::model_spec::ModelSpec::glm5_next(&root, &serde_json::Value::Null)?;
    let mut tensors = BTreeMap::new();
    MappedCheckpoint::glm5_next_entries(&spec, &mut tensors)?;
    assert_eq!(tensors.len(), 75_761);
    for (scope, count, bytes) in [
        (TensorScope::Text, 74_001, 319_706_118_392usize),
        (TensorScope::Mtp, 1_760, 7_493_399_168),
    ] {
        let entries: Vec<_> = tensors.values().filter(|entry| entry.2 == scope).collect();
        assert_eq!(entries.len(), count);
        let total = entries.iter().try_fold(0usize, |sum, (dtype, shape, _)| {
            sum.checked_add(tensor_bytes(*dtype, shape)?)
                .context("manifest byte overflow")
        })?;
        assert_eq!(total, bytes);
    }
    let mut manifest = TensorManifest {
        entries: BTreeMap::new(),
        resident_bytes: 0,
    };
    for (name, (dtype, shape, scope)) in &tensors {
        let (layer, role) = split_layer_role(name)?;
        if !layer.is_some_and(|i| (i + 1).is_multiple_of(4)) || !role.starts_with("self_attn.") {
            continue;
        }
        let bytes = tensor_bytes(*dtype, shape)?;
        manifest.entries.insert(
            name.clone(),
            TensorEntry {
                dtype: *dtype,
                shape: shape.clone(),
                shard: "native.safetensors".into(),
                bytes,
                load: true,
                data_start: 0,
                data_offsets: [0, bytes as u64],
                scope: *scope,
                layer,
                role,
                scale_name: (*dtype == Dtype::F8_E4M3).then(|| format!("{}_scale_inv", name)),
                quant: None,
                swap_halves: false,
            },
        );
        manifest.resident_bytes += bytes;
    }
    for layer in (3..45).step_by(4) {
        let plan = crate::linear_plan::LayerDequantPlan::from_model(&manifest, layer, &spec)?;
        assert!(plan.slots.is_empty());
        assert_eq!(plan.bytes, 0);
        assert_eq!(
            manifest
                .entries
                .iter()
                .filter(
                    |(name, entry)| name.starts_with(&plan.prefix) && entry.dtype == Dtype::F8_E4M3
                )
                .count(),
            4
        );
        let admitted: Vec<_> = manifest
            .entries
            .iter()
            .filter(|(name, e)| name.starts_with(&plan.prefix) && e.is_linear_projection())
            .collect();
        assert_eq!(admitted.len(), 9);
        let old_suffix_count = admitted
            .iter()
            .filter(|(name, _)| name.ends_with(".weight"))
            .count();
        assert_eq!(old_suffix_count, 8);
        let gate = format!("{}self_attn.indexer.index_kpool_compress_gate", plan.prefix);
        assert!(manifest.entries[&gate].is_linear_projection());
        let entry = manifest.entries.remove(&gate).unwrap();
        assert!(crate::linear_plan::LayerDequantPlan::from_model(&manifest, layer, &spec).is_err());
        manifest.entries.insert(gate.clone(), entry);
        manifest.entries.get_mut(&gate).unwrap().shape.swap(0, 1);
        assert!(crate::linear_plan::LayerDequantPlan::from_model(&manifest, layer, &spec).is_err());
        manifest.entries.get_mut(&gate).unwrap().shape.swap(0, 1);
        manifest.entries.get_mut(&gate).unwrap().load = false;
        assert!(crate::linear_plan::LayerDequantPlan::from_model(&manifest, layer, &spec).is_err());
        manifest.entries.get_mut(&gate).unwrap().load = true;
    }
    println!(
        "PASS glm_dsa_native_binding layers=11 projections_per_layer=9 fp8_slots=4 old_suffix_control=8 missing_shape_unloaded_controls=33"
    );
    for (layer, role, dtype, shape) in [
        (2, "hc_attn_fn", Dtype::BF16, vec![24, 16384]),
        (2, "hc_attn_base", Dtype::F32, vec![24]),
        (2, "self_attn.q_proj.weight", Dtype::BF16, vec![8192, 4096]),
        (
            2,
            "self_attn.q_conv1d.weight",
            Dtype::BF16,
            vec![8192, 1, 4],
        ),
        (2, "self_attn.A_log", Dtype::F32, vec![64]),
        (2, "self_attn.dt_bias", Dtype::F32, vec![8192]),
        (
            3,
            "self_attn.q_a_proj.weight",
            Dtype::F8_E4M3,
            vec![1536, 4096],
        ),
        (
            3,
            "self_attn.q_a_proj.weight_scale_inv",
            Dtype::F32,
            vec![12, 32],
        ),
        (
            3,
            "self_attn.kv_b_proj.weight",
            Dtype::BF16,
            vec![32768, 512],
        ),
        (
            3,
            "self_attn.o_proj.weight",
            Dtype::F8_E4M3,
            vec![4096, 16384],
        ),
        (3, "mlp.gate.weight", Dtype::BF16, vec![288, 4096]),
        (3, "mlp.gate.e_score_correction_bias", Dtype::F32, vec![288]),
    ] {
        let name = format!("model.language_model.layers.{layer}.{role}");
        assert_eq!(tensors[&name], (dtype, shape, TensorScope::Text), "{name}");
        assert_eq!(split_layer_role(&name)?, (Some(layer), role.to_owned()));
    }
    let mut hc_native = 0;
    let mut old_dtype_control = 0;
    for (name, (dtype, shape, scope)) in &tensors {
        let (layer, role) = split_layer_role(name)?;
        if !role.starts_with("hc_") {
            continue;
        }
        let bytes = tensor_bytes(*dtype, shape)?;
        let entry = TensorEntry {
            dtype: *dtype,
            shape: shape.clone(),
            shard: "native.safetensors".into(),
            bytes,
            load: *scope == TensorScope::Text,
            data_start: 0,
            data_offsets: [0, bytes as u64],
            scope: *scope,
            layer,
            role,
            scale_name: None,
            quant: None,
            swap_halves: false,
        };
        assert!(
            entry.native_byte_storage(),
            "mHC native storage missing: {name}"
        );
        hc_native += 1;
        old_dtype_control += usize::from(*dtype == Dtype::BF16);
        if *dtype == Dtype::BF16 {
            let mut ordinary = entry;
            ordinary.role = "self_attn.q_proj.weight".into();
            assert!(
                !ordinary.native_byte_storage(),
                "ordinary BF16 changed storage"
            );
        }
    }
    assert_eq!(hc_native, 270);
    assert_eq!(old_dtype_control, 90);
    println!("PASS glm_hc_native_storage entries=270 bf16_fn=90 f32=180 old_dtype_control=90");
    spec.glm5_next.as_mut().unwrap().v_head_dim = 128;
    tensors.clear();
    MappedCheckpoint::glm5_next_dsa(&spec, "layer", &mut tensors, TensorScope::Text)?;
    assert_eq!(tensors["layer.self_attn.kv_b_proj.weight"].1, [24576, 512]);
    assert_eq!(tensors["layer.self_attn.o_proj.weight"].1, [4096, 8192]);
    spec.glm5_next.as_mut().unwrap().v_head_dim = u32::MAX;
    assert!(
        MappedCheckpoint::glm5_next_dsa(&spec, "layer", &mut tensors, TensorScope::Text).is_err()
    );
    spec.glm5_next.as_mut().unwrap().hc_mult = u32::MAX;
    assert!(MappedCheckpoint::glm5_next_entries(&spec, &mut tensors).is_err());
    println!(
        "PASS glm_native_manifest text=74001 mtp=1760 native_roles=12 asymmetric_value_control=true overflow_controls=2"
    );
    Ok(())
}

#[test]
fn cached_safetensors_offsets_survive_header_control() -> Result<()> {
    let path = std::env::temp_dir().join(format!("ff-cache-offsets-{}", std::process::id()));
    std::fs::create_dir(&path)?;
    let result = (|| -> Result<()> {
        let shard = "model.safetensors";
        let write = |header: &str, payload: &[u8]| -> Result<()> {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(payload);
            Ok(std::fs::write(path.join(shard), bytes)?)
        };
        let src = [0x34, 0x12, 0x00, 0x80, 0xfe, 0x76];
        let valid = r#"{"b":{"dtype":"U8","shape":[2],"data_offsets":[4,6]},"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"z":{"dtype":"U8","shape":[0],"data_offsets":[6,6]}}"#;
        write(valid, &src)?;
        let mut checkpoint = MappedCheckpoint::open(&path)?;
        assert_eq!(checkpoint.headers.len(), 1);
        let mut altered = memmap2::MmapMut::map_anon(checkpoint.maps[shard].len())?;
        altered.copy_from_slice(&checkpoint.maps[shard]);
        altered[8..8 + valid.len()].fill(b'!');
        checkpoint
            .maps
            .insert(shard.into(), altered.make_read_only()?);
        assert!(SafeTensors::deserialize(&checkpoint.maps[shard]).is_err());
        for _ in 0..3 {
            let a = checkpoint.tensor("a")?;
            assert_eq!(
                (a.dtype(), a.shape(), a.data()),
                (Dtype::BF16, &[2][..], &src[..4])
            );
            assert_eq!(checkpoint.tensor("b")?.data(), &src[4..]);
            assert!(checkpoint.tensor("z")?.data().is_empty());
            assert_eq!(checkpoint.component_tensors()?["a"].data, &src[..4]);
        }
        drop(checkpoint);
        let pair = r#"{"k":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]},"q":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let payload = [0x80, 0x3f, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40];
        write(pair, &payload)?;
        let mut checkpoint = MappedCheckpoint::open(&path)?;
        let mut altered = memmap2::MmapMut::map_anon(checkpoint.maps[shard].len())?;
        altered.copy_from_slice(&checkpoint.maps[shard]);
        altered[..8].fill(0);
        checkpoint
            .maps
            .insert(shard.into(), altered.make_read_only()?);
        let expected = ["q", "k"]
            .map(|name| (name.to_owned(), (Dtype::BF16, vec![2], TensorScope::Text)))
            .into();
        let manifest = checkpoint.assemble_manifest(
            "pair",
            expected,
            LoadPolicy::TextOnly,
            payload.len(),
            None,
        )?;
        let q = &manifest.entries["q"];
        let k = &manifest.entries["k"];
        assert_eq!(
            (q.data_start, k.data_start),
            ((8 + pair.len()) as u64, (8 + pair.len()) as u64)
        );
        assert_eq!((q.data_offsets, k.data_offsets), ([0, 4], [4, 8]));
        assert_eq!(checkpoint.tensor("q")?.data(), &payload[..4]);
        assert_eq!(checkpoint.tensor("k")?.data(), &payload[4..]);
        assert_ne!(checkpoint.tensor("k")?.data(), &payload[..4]);
        drop(checkpoint);
        for invalid in [
            r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
            r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
            r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}}"#,
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
        ] {
            write(invalid, &[0; 3])?;
            assert!(MappedCheckpoint::open(&path).is_err());
        }
        write(
            r#"{"x":{"dtype":"BF16","dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[7],
        )?;
        assert!(MappedCheckpoint::open(&path).is_err());
        write(
            r#"{"x":{"dtype":"C64","shape":[1],"data_offsets":[0,8]},"y":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#,
            &[0; 12],
        )?;
        let mixed = MappedCheckpoint::open(&path)?;
        let inventory = mixed.component_tensors()?;
        assert_eq!(inventory["x"].dtype, "C64");
        assert_eq!(inventory["x"].data.len(), 8);
        assert_eq!(inventory["y"].dtype, "F32");
        assert!(mixed.tensor("x").is_err() && mixed.tensor("y").is_err());
        Ok(())
    })();
    std::fs::remove_dir_all(path)?;
    result
}

#[test]
#[ignore = "requires the published Canary checkpoint"]
fn cached_canary_decoder_offsets_match_published() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var("FF_CANARY_MODEL")?);
    let checkpoint = MappedCheckpoint::open(&path)?;
    assert_eq!(checkpoint.headers.len(), 1);
    let map = &checkpoint.maps["model.safetensors"];
    let reference = SafeTensors::deserialize(map)?;
    let header = u64::from_le_bytes(map[..8].try_into()?);
    assert_eq!((header, reference.len()), (180_464, 1_507));
    let mut count = 0;
    for name in checkpoint
        .index
        .weight_map
        .keys()
        .filter(|n| n.starts_with("model.decoder.") || n.starts_with("proj_out."))
    {
        let actual = checkpoint.tensor(name)?;
        let want = reference.tensor(name)?;
        assert_eq!(
            (actual.dtype(), actual.shape(), actual.data().as_ptr_range()),
            (want.dtype(), want.shape(), want.data().as_ptr_range()),
            "{name}"
        );
        count += 1;
    }
    assert_eq!(count, 215);
    eprintln!(
        "CANARY_CACHED_HEADER_PASS lookups=215 tensors=1507 header_bytes={header} repeated_parses_removed=214 range_diffs=0"
    );
    Ok(())
}

#[test]
fn complex_checkpoint_ranges_are_checked() -> Result<()> {
    let make = |shape: usize, start: usize, stop: usize| -> Result<Vec<u8>> {
        let header = serde_json::to_vec(&serde_json::json!({
            "phases": {"dtype":"C64", "shape":[shape], "data_offsets":[start,stop]}
        }))?;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        for value in [0.0f32, 1.0, -1.0, 0.0] {
            bytes.extend(value.to_le_bytes());
        }
        Ok(bytes)
    };
    let bytes = make(2, 0, 16)?;
    let parse_checkpoint_header =
        |bytes: &[u8]| SafetensorsHeader::parse_map(bytes, HeaderPolicy::Checkpoint);
    let header = parse_checkpoint_header(&bytes)?;
    let tensors: BTreeMap<_, _> = header.published(&bytes).collect();
    assert_eq!(tensors["phases"].shape, [2]);
    assert_eq!(tensors["phases"].data.len(), 16);
    assert_eq!(
        f32::from_le_bytes(tensors["phases"].data[8..12].try_into()?),
        -1.0
    );
    assert!(parse_checkpoint_header(&make(2, 0, 8)?).is_err());
    assert!(parse_checkpoint_header(&make(2, 8, 24)?).is_err());
    assert!(parse_checkpoint_header(&make(usize::MAX, 0, 16)?).is_err());
    let root = std::env::temp_dir().join(format!("ff-indexed-packed-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let write_shard = |name: &str, dtype: &str, bytes: usize| -> Result<()> {
        let header = serde_json::to_vec(&serde_json::json!({
            name: {"dtype":dtype,"shape":[4],"data_offsets":[0,bytes]}
        }))?;
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend(header);
        data.resize(data.len() + bytes, 0);
        std::fs::write(root.join(format!("{name}.safetensors")), data)?;
        Ok(())
    };
    write_shard("packed", "F4", 2)?;
    write_shard("float8", "F8_E4M3", 4)?;
    std::fs::write(
        root.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({"weight_map":{
            "packed":"packed.safetensors","float8":"float8.safetensors"
        }}))?,
    )?;
    let checkpoint = MappedCheckpoint::open(&root)?;
    let tensors = checkpoint.component_tensors()?;
    assert_eq!(tensors["packed"].data.len(), 2);
    assert_eq!(tensors["float8"].data.len(), 4);
    drop(tensors);
    drop(checkpoint);
    write_shard("packed", "F4", 3)?;
    assert!(MappedCheckpoint::open(&root).is_err());
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn mtp_presence_comes_from_checkpoint_tensor_names() -> Result<()> {
    let root =
        std::env::temp_dir().join(format!("flyingfish-mtp-component-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let path = root.join("model.safetensors.index.json");
    std::fs::write(
        &path,
        br#"{"weight_map":{"model.layers.0.weight":"model.safetensors"}}"#,
    )?;
    assert!(!has_mtp_component(&root)?);
    std::fs::write(
        &path,
        br#"{"weight_map":{"mtp.fc.weight":"model.safetensors"}}"#,
    )?;
    std::fs::write(
        root.join("config.json"),
        include_str!("../tests/data/q38-config.json"),
    )?;
    assert!(has_mtp_component(&root)?);
    std::fs::write(
        root.join("config.json"),
        include_str!("../tests/data/deepseek41-flash-config.json"),
    )?;
    assert!(
        has_mtp_component(&root)?,
        "DeepSeek-V4.1 mtp.* tensors did not select the native MTP decode"
    );
    std::fs::write(
        &path,
        br#"{"weight_map":{"mtp.fc.weight":"a","mtp.fc.weight":"b"}}"#,
    )?;
    assert!(has_mtp_component(&root).is_err());
    std::fs::remove_dir_all(root)?;
    Ok(())
}

fn diffusion_gemma_spec() -> Result<crate::model_spec::ModelSpec> {
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../tests/data/diffusiongemma-26b-a4b-config.json"
    ))?;
    crate::model_spec::ModelSpec::diffusion_gemma(
        &root,
        &serde_json::json!({
            "eos_token_id": [1, 106, 50],
            "max_denoising_steps": 48,
            "t_min": 0.4,
            "t_max": 0.8,
            "confidence_threshold": 0.005,
            "sampler_config": {"entropy_bound": 0.1},
            "pad_token_id": 0,
        }),
    )
}

#[test]
fn diffusion_gemma_plan_matches_the_published_tensor_counts() -> Result<()> {
    let spec = diffusion_gemma_spec()?;
    ensure!(
        spec.canvas_length == Some(256)
            && spec.moe.as_ref().is_some_and(|moe| {
                moe.experts == 128
                    && moe.experts_per_tok == 8
                    && moe.expert_intermediate == 704
                    && moe.shared_intermediate == 2112
                    && !moe.shared_gate
            })
            && spec.layers.len() == 30
            && spec
                .layers
                .iter()
                .filter(|l| l.sliding_window.is_some())
                .count()
                == 25
            && spec.layers[5].geometry.as_ref().unwrap().kv_heads == Some(2)
            && spec.layers[0].geometry.as_ref().unwrap().kv_heads.is_none()
            && spec.layers[5].geometry.as_ref().unwrap().head_dim == 512
            && spec.layers[0].geometry.as_ref().unwrap().head_dim == 256
            && spec.eos == [1, 50, 106],
        "DiffusionGemma spec drift: {spec:?}"
    );
    let mut expected = BTreeMap::new();
    MappedCheckpoint::diffusion_gemma_entries(&spec, &mut expected)?;
    let count = |scope| expected.values().filter(|e| e.2 == scope).count();
    ensure!(
        count(TensorScope::Text) == 691
            && MappedCheckpoint::planned_bytes(&expected, LoadPolicy::TextOnly)?
                == 50_501_973_624usize,
        "DiffusionGemma plan: text={} resident={}",
        count(TensorScope::Text),
        MappedCheckpoint::planned_bytes(&expected, LoadPolicy::TextOnly)?,
    );
    for name in [
        "model.decoder.embed_tokens.weight",
        "model.decoder.self_conditioning.down_proj.weight",
        "model.decoder.layers.0.router.scale",
        "model.decoder.layers.0.router.per_expert_scale",
        "model.decoder.layers.0.experts.gate_up_proj",
        "model.decoder.layers.0.experts.down_proj",
        "model.decoder.layers.0.layer_scalar",
        "model.encoder.language_model.layers.29.layer_scalar",
        "model.decoder.layers.0.self_attn.v_proj.weight",
    ] {
        ensure!(
            expected.contains_key(name),
            "missing expected tensor {name}"
        );
    }
    for name in [
        "lm_head.weight",
        "model.encoder.language_model.embed_tokens.weight",
        "model.encoder.language_model.layers.0.mlp.up_proj.weight",
        "model.decoder.layers.5.self_attn.v_proj.weight",
        "model.decoder.layers.0.mlp.experts.gate_up_proj",
    ] {
        ensure!(
            !expected.contains_key(name),
            "tied or absent tensor must not be expected: {name}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "published checkpoint; set FF_MODEL; CPU only"]
fn published_diffusion_gemma_manifest_accounts_for_all_components() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    let checkpoint = MappedCheckpoint::open(&dir)?;
    let manifest = checkpoint.manifest(&spec, LoadPolicy::TextOnly)?;
    let count = |scope| {
        manifest
            .entries
            .values()
            .filter(|entry| entry.scope == scope)
            .count()
    };
    ensure!(
        manifest.entries.len() == 1047
            && count(TensorScope::Text) == 691
            && count(TensorScope::Vision) == 356
            && manifest.resident_bytes == 50_501_973_624usize
            && manifest
                .entries
                .values()
                .all(|e| e.load == (e.scope == TensorScope::Text)),
        "DiffusionGemma manifest: entries={} vision={} resident={}",
        manifest.entries.len(),
        count(TensorScope::Vision),
        manifest.resident_bytes
    );
    // Tier conservation (4595b03e form against the DiffusionGemma
    // manifest): every planned byte is accounted exactly once, both
    // capacity bounds hold, and the zero-expert-space control errors.
    for (device_gib, host_gib, compute_units) in [(22u64, 40u64, 128), (10, 8, 48), (3, 3, 16)] {
        let resources = crate::experts::plan::BlockResources {
            device_free_bytes: device_gib << 30,
            host_available_bytes: host_gib << 30,
            device_work_bytes: 512 << 20,
            host_work_bytes: 128 << 20,
            compute_units,
            copy_engines: 2,
            rows: 32,
            staging_slots_max: 16,
        };
        let plan = crate::experts::plan::BlockResidency::new(&spec, &manifest, resources)?;
        let slot = plan.experts.slot_bytes();
        let gpu = plan.device_fixed_bytes
            + plan.dense.resident_bytes as u64
            + 2 * plan.dense.slot_bytes as u64
            + u64::from(plan.experts.slots_total() + plan.experts.prefill_staging_slots) * slot;
        let host = plan.host_fixed_bytes
            + plan.dense.host_bytes as u64
            + u64::from(plan.experts.host_blocks + plan.experts.spare_blocks) * slot;
        ensure!(
            gpu <= resources.device_free_bytes && host <= resources.host_available_bytes,
            "DiffusionGemma model tier capacity exceeded"
        );
        let unique = plan.global_dense_bytes
            + plan.dense.resident_bytes as u64
            + plan.dense.host_bytes as u64
            + plan.dense.disk_bytes as u64
            + u64::from(plan.experts.slots_total() + plan.experts.host_blocks) * slot
            + plan.experts.disk_bytes;
        ensure!(
            unique == manifest.resident_bytes as u64,
            "DiffusionGemma model tier conservation"
        );
        let mut invalid = resources;
        invalid.device_free_bytes = plan.global_dense_bytes + resources.device_work_bytes;
        ensure!(
            crate::experts::plan::BlockResidency::new(&spec, &manifest, invalid).is_err(),
            "DiffusionGemma capacity control accepted zero expert space"
        );
    }
    let layer = "model.decoder.layers.0.experts.gate_up_proj".to_owned();
    type Mutation = fn(&mut BTreeMap<String, ExpectedTensor>, &str);
    let mutants: [(&str, Mutation); 3] = [
        ("missing", |e, name| {
            e.remove(name);
        }),
        ("shape", |e, name| {
            e.get_mut(name).expect("expected tensor").1[0] += 1;
        }),
        ("extra", |e, _| {
            put(
                e,
                "model.decoder.layers.0.extra.weight".into(),
                Dtype::BF16,
                vec![1],
                TensorScope::Text,
            );
        }),
    ];
    for (label, mutate) in mutants {
        let mut expected = checkpoint.diffusion_gemma_expected(&spec)?;
        mutate(&mut expected, &layer);
        let planned = MappedCheckpoint::planned_bytes(&expected, LoadPolicy::TextOnly)?;
        ensure!(
            checkpoint
                .assemble_manifest(
                    "DiffusionGemma",
                    expected,
                    LoadPolicy::TextOnly,
                    planned,
                    None,
                )
                .is_err(),
            "{label} mutant was accepted"
        );
    }
    Ok(())
}

#[test]
fn clover_manifest_counts_all_side_weights() -> Result<()> {
    let root = serde_json::from_str(include_str!("../tests/fixtures/clover_config.json"))?;
    let spec = crate::model_spec::ModelSpec::clover(
        &root,
        &serde_json::json!({"eos_token_id": [248046, 248044]}),
    )?;
    let mut expected = BTreeMap::new();
    MappedCheckpoint::text_entries(&spec, &mut expected)?;
    ensure!(expected.len() == 813, "Clover tensor count");
    ensure!(
        MappedCheckpoint::planned_bytes(&expected, LoadPolicy::TextOnly)? == 69_322_701_696,
        "Clover published BF16 payload"
    );
    for (suffix, shape, count) in [
        ("conv_right_weight", vec![8192, 1, 3], 30),
        ("bd_softmax_logit_scale", vec![32], 30),
        ("bd_softmax_history_bias", vec![32], 30),
        ("bd_softmax_history_c", vec![32], 30),
    ] {
        let entries: Vec<_> = expected
            .iter()
            .filter(|(name, _)| name.ends_with(suffix))
            .collect();
        ensure!(entries.len() == count, "Clover side tensor count: {suffix}");
        ensure!(
            entries
                .iter()
                .all(|(_, entry)| entry.0 == Dtype::BF16 && entry.1 == shape),
            "Clover side tensor layout: {suffix}"
        );
    }
    ensure!(
        spec.rotary_dim == 64 && spec.head_dim == 256 && spec.q_width == 4096,
        "Clover attention geometry"
    );
    let work = crate::work_layout::RowWorkSpec::new(&spec)?;
    ensure!(
        work.row_bytes()? == 6 * spec.hidden as usize + 4,
        "Clover common workspace contains only base rows"
    );
    Ok(())
}

#[test]
#[ignore = "CPU-only real checkpoint; set FF_MODEL to the pinned Clover directory"]
fn clover_manifest_matches_checkpoint_and_rejects_side_weight_mutants() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    ensure!(
        spec.architecture == crate::model_spec::Architecture::Clover,
        "expected Clover"
    );
    let checkpoint = MappedCheckpoint::open(&dir)?;
    let manifest = checkpoint.manifest(&spec, LoadPolicy::TextOnly)?;
    ensure!(
        manifest.entries.len() == 813 && manifest.resident_bytes == 69_322_701_696,
        "Clover manifest extent"
    );
    let catalogue = crate::experts::catalogue::ExpertCatalogue::from_manifest(
        &manifest,
        crate::experts::catalogue::ExpertGeometry::from_model(&spec)?,
        spec.expert_format.context("Clover expert format missing")?,
    )?;
    ensure!(
        catalogue.slot_bytes() == 6_291_456
            && catalogue.geometry().layers == 40
            && catalogue.geometry().experts == 256,
        "Clover native expert catalogue extent"
    );
    for (device_gib, host_gib, compute_units) in [(22u64, 40u64, 128), (10, 8, 48), (3, 3, 16)] {
        let resources = crate::experts::plan::BlockResources {
            device_free_bytes: device_gib << 30,
            host_available_bytes: host_gib << 30,
            device_work_bytes: 512 << 20,
            host_work_bytes: 128 << 20,
            compute_units,
            copy_engines: 2,
            rows: 32,
            staging_slots_max: spec.moe.as_ref().context("block MoE missing")?.experts,
        };
        let plan = crate::experts::plan::BlockResidency::new(&spec, &manifest, resources)?;
        let slot = plan.experts.slot_bytes();
        let gpu = plan.device_fixed_bytes
            + plan.dense.resident_bytes as u64
            + 2 * plan.dense.slot_bytes as u64
            + u64::from(plan.experts.slots_total() + plan.experts.prefill_staging_slots) * slot;
        let host = plan.host_fixed_bytes
            + plan.dense.host_bytes as u64
            + u64::from(plan.experts.host_blocks + plan.experts.spare_blocks) * slot;
        ensure!(
            gpu <= resources.device_free_bytes && host <= resources.host_available_bytes,
            "Clover model tier capacity exceeded"
        );
        let unique = plan.global_dense_bytes
            + plan.dense.resident_bytes as u64
            + plan.dense.host_bytes as u64
            + plan.dense.disk_bytes as u64
            + u64::from(plan.experts.slots_total() + plan.experts.host_blocks) * slot
            + plan.experts.disk_bytes;
        ensure!(
            unique == manifest.resident_bytes as u64,
            "Clover model tier conservation"
        );
        ensure!(
            plan.experts.span_rows == 32 && plan.experts.disk_bytes > 0,
            "Clover bounded tiers changed block extent or lost disk tier"
        );
        ensure!(
            (device_gib == 3) == (plan.dense.slot_bytes > 0),
            "Clover dense slot derivation"
        );
        let mut invalid = resources;
        invalid.device_free_bytes = plan.global_dense_bytes + resources.device_work_bytes;
        ensure!(
            crate::experts::plan::BlockResidency::new(&spec, &manifest, invalid).is_err(),
            "Clover capacity control accepted zero expert space"
        );
        println!(
            "PASS clover_model_capacity_fixture device_gib={device_gib} host_gib={host_gib} gpu_bytes={gpu} host_bytes={host} dense_slot_bytes={} unique_bytes={unique}",
            plan.dense.slot_bytes
        );
    }
    for mutation in 0..3 {
        let mut expected = BTreeMap::new();
        MappedCheckpoint::text_entries(&spec, &mut expected)?;
        let name = "model.layers.0.linear_attn.conv_right_weight";
        match mutation {
            0 => {
                expected
                    .remove(name)
                    .context("side weight missing from plan")?;
            }
            1 => {
                expected
                    .get_mut(name)
                    .context("side weight missing from plan")?
                    .1[2] += 1
            }
            _ => {
                put(
                    &mut expected,
                    "model.extra.weight".into(),
                    Dtype::BF16,
                    vec![1],
                    TensorScope::Text,
                );
            }
        }
        let planned = MappedCheckpoint::planned_bytes(&expected, LoadPolicy::TextOnly)?;
        ensure!(
            checkpoint
                .assemble_manifest("Clover", expected, LoadPolicy::TextOnly, planned, None)
                .is_err(),
            "Clover accepted side-weight mutant {mutation}"
        );
    }
    println!(
        "PASS clover_manifest tensors=813 bytes=69322701696 side_tensors=120 catalogue_slots=10240 controls=3"
    );
    Ok(())
}

fn gemma4_spec(text: &str, shared: Option<u32>) -> Result<crate::model_spec::ModelSpec> {
    let mut root: serde_json::Value = serde_json::from_str(text)?;
    if let Some(shared) = shared {
        root["text_config"]["num_kv_shared_layers"] = shared.into();
    }
    crate::model_spec::ModelSpec::gemma4(&root, &serde_json::json!({"eos_token_id": 1}))
}

#[test]
fn gemma4_plan_matches_the_published_tensor_counts() -> Result<()> {
    for (text, text_tensors, dormant, resident) in [
        (
            include_str!("../tests/data/gemma4-e2b-config.json"),
            600usize,
            60usize,
            9_257_138_758usize,
        ),
        (
            include_str!("../tests/data/gemma4-e4b-config.json"),
            719,
            54,
            14_926_026_836,
        ),
        (
            include_str!("../tests/data/gemma4-12b-config.json"),
            666,
            0,
            23_814_700_640,
        ),
        (
            include_str!("../tests/data/gemma4-31b-config.json"),
            832,
            0,
            61_394_690_680,
        ),
    ] {
        let spec = gemma4_spec(text, None)?;
        let mut expected = BTreeMap::new();
        MappedCheckpoint::gemma4_entries(&spec, &mut expected)?;
        let count = |scope| expected.values().filter(|e| e.2 == scope).count();
        ensure!(
            count(TensorScope::Text) + count(TensorScope::Dormant) == text_tensors
                && count(TensorScope::Dormant) == dormant
                && MappedCheckpoint::planned_bytes(&expected, LoadPolicy::TextOnly)? == resident,
            "Gemma 4 plan: text={} dormant={}",
            count(TensorScope::Text),
            count(TensorScope::Dormant)
        );
        ensure!(
            !expected.contains_key("lm_head.weight"),
            "tied head must not expect lm_head"
        );
        if spec.per_layer_input.is_none() {
            ensure!(
                !expected.keys().any(|key| key.contains("per_layer")),
                "large Gemma manifest contains per-layer input weights"
            );
            for (index, layer) in spec.layers.iter().enumerate() {
                let name = format!("model.language_model.layers.{index}.self_attn.v_proj.weight");
                ensure!(
                    expected.contains_key(&name) == layer.sliding_window.is_some(),
                    "shared projection binding: {name}"
                );
            }
            let vision = spec.vision.as_ref().context("large vision spec")?;
            let (vision_count, vision_bytes) = if vision.unified.is_some() {
                MappedCheckpoint::unified_vision_entries(vision, &mut expected)?;
                (10, 99_844_608)
            } else {
                MappedCheckpoint::axial_vision_entries(
                    vision,
                    "model.vision_tower",
                    "model.embed_vision.embedding_projection.weight",
                    &mut expected,
                )?;
                (356, 1_151_487_072)
            };
            ensure!(
                expected
                    .values()
                    .filter(|e| e.2 == TensorScope::Vision)
                    .count()
                    == vision_count
                    && MappedCheckpoint::planned_bytes(&expected, LoadPolicy::VisionOnly)?
                        == vision_bytes,
                "large vision manifest count or allocation size changed"
            );
            if spec.hidden == 5376 {
                let mut encoder_vision = vision.clone();
                encoder_vision.output = 2816;
                let mut encoder = BTreeMap::new();
                MappedCheckpoint::axial_vision_entries(
                    &encoder_vision,
                    "model.encoder.vision_tower",
                    "model.encoder.embed_vision.embedding_projection.weight",
                    &mut encoder,
                )?;
                ensure!(encoder.len() == 356
                    && encoder.contains_key("model.encoder.vision_tower.encoder.layers.26.self_attn.q_proj.linear.weight")
                    && encoder["model.encoder.embed_vision.embedding_projection.weight"].1 == [2816, 1152]
                    && MappedCheckpoint::planned_bytes(&encoder, LoadPolicy::VisionOnly)? == 1_145_588_832,
                    "shared axial manifest lost its binding prefix or output width");
            }
            continue;
        }
        MappedCheckpoint::axial_vision_entries(
            spec.vision.as_ref().context("vision spec")?,
            "model.vision_tower",
            "model.embed_vision.embedding_projection.weight",
            &mut expected,
        )?;
        let vision_bytes = if spec.hidden == 1536 {
            337_089_408
        } else {
            338_662_272
        };
        ensure!(
            expected
                .values()
                .filter(|e| e.2 == TensorScope::Vision)
                .count()
                == 659
                && MappedCheckpoint::planned_bytes(&expected, LoadPolicy::VisionOnly)?
                    == vision_bytes
                && MappedCheckpoint::planned_bytes(&expected, LoadPolicy::TextWithVision)?
                    == resident + vision_bytes,
            "vision manifest count or allocation size changed"
        );
        let mut shifted = BTreeMap::new();
        let moved = gemma4_spec(text, Some(3))?;
        MappedCheckpoint::gemma4_entries(&moved, &mut shifted)?;
        ensure!(
            shifted
                .values()
                .filter(|e| e.2 == TensorScope::Dormant)
                .count()
                == 9,
            "shared-layer count must move the Dormant set"
        );
    }
    Ok(())
}

#[test]
#[ignore = "CPU-only real checkpoint; set FF_MODEL to a Gemma 4 directory"]
fn gemma4_manifest_matches_the_checkpoint_and_rejects_mutants() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    let checkpoint = MappedCheckpoint::open(&dir)?;
    let manifest = checkpoint.manifest(&spec, LoadPolicy::TextOnly)?;
    if spec.vision.is_some() {
        let vision_manifest = checkpoint.manifest(&spec, LoadPolicy::VisionOnly)?;
        let expected_vision_bytes = match spec.hidden {
            1536 => 337_089_408,
            2560 => 338_662_272,
            3840 => 99_844_608,
            5376 => 1_151_487_072,
            hidden => bail!("unexpected vision hidden size {hidden}"),
        };
        ensure!(
            vision_manifest.resident_bytes == expected_vision_bytes
                && vision_manifest
                    .entries
                    .values()
                    .all(|e| e.load == (e.scope == TensorScope::Vision)),
            "vision allocation plan differs from published tensors"
        );
        let mut wrong_geometry = spec.clone();
        wrong_geometry
            .vision
            .as_mut()
            .context("vision spec")?
            .intermediate += 16;
        ensure!(
            checkpoint
                .manifest(&wrong_geometry, LoadPolicy::VisionOnly)
                .is_err(),
            "checkpoint-derived vision shapes hid a config/weight mismatch"
        );
    }
    if spec.audio.is_some() {
        let audio_manifest = checkpoint.manifest(&spec, LoadPolicy::AudioOnly)?;
        ensure!(
            audio_manifest.resident_bytes
                == match spec.hidden {
                    1536 => 614_368_768,
                    2560 => 617_514_496,
                    3840 => 4_915_200,
                    hidden => bail!("unexpected audio hidden size {hidden}"),
                }
                && audio_manifest.entries.values().filter(|e| e.load).count()
                    == if spec.hidden == 3840 { 1 } else { 752 }
                && audio_manifest
                    .entries
                    .values()
                    .all(|e| e.load == (e.scope == TensorScope::Audio)),
            "audio manifest residency differs from published shapes"
        );
        let mut wrong_audio = spec.clone();
        match wrong_audio.audio.as_mut().context("audio spec")? {
            crate::model_spec::AudioConfig::Encoder(a) => a.conv_kernel = 3,
            crate::model_spec::AudioConfig::Raw(a) => a.frame += 1,
        }
        ensure!(
            checkpoint
                .manifest(&wrong_audio, LoadPolicy::TextOnly)
                .is_err(),
            "checkpoint-derived audio shapes hid a wrong convolution kernel"
        );
    }
    let (total, vision, audio, dormant, resident) = match spec.hidden {
        1536 => (2011, 659, 752, 60, 9_257_138_758),
        2560 => (2130, 659, 752, 54, 14_926_026_836),
        3840 => (677, 10, 1, 0, 23_814_700_640),
        5376 => (1188, 356, 0, 0, 61_394_690_680),
        hidden => bail!("unexpected Gemma 4 hidden size {hidden}"),
    };
    let count = |scope| {
        manifest
            .entries
            .values()
            .filter(|entry| entry.scope == scope)
            .count()
    };
    ensure!(
        manifest.entries.len() == total
            && count(TensorScope::Vision) == vision
            && count(TensorScope::Audio) == audio
            && count(TensorScope::Dormant) == dormant
            && manifest.resident_bytes == resident
            && manifest
                .entries
                .values()
                .all(|e| e.load == (e.scope == TensorScope::Text)),
        "Gemma 4 manifest: entries={} vision={} audio={} dormant={} resident={}",
        manifest.entries.len(),
        count(TensorScope::Vision),
        count(TensorScope::Audio),
        count(TensorScope::Dormant),
        manifest.resident_bytes
    );
    let layer = format!("model.language_model.layers.{}.mlp.up_proj.weight", 3);
    type Mutation = fn(&mut BTreeMap<String, ExpectedTensor>, &str);
    let mutants: [(&str, Mutation); 3] = [
        ("missing", |e, name| {
            e.remove(name);
        }),
        ("shape", |e, name| {
            e.get_mut(name).expect("expected tensor").1[0] += 1;
        }),
        ("extra", |e, _| {
            put(
                e,
                "model.language_model.extra.weight".into(),
                Dtype::BF16,
                vec![1],
                TensorScope::Text,
            );
        }),
    ];
    for (label, mutate) in mutants {
        let mut expected = checkpoint.gemma4_expected(&spec)?;
        mutate(&mut expected, &layer);
        let planned = MappedCheckpoint::planned_bytes(&expected, LoadPolicy::TextOnly)?;
        ensure!(
            checkpoint
                .assemble_manifest("Gemma4", expected, LoadPolicy::TextOnly, planned, None)
                .is_err(),
            "{label} mutant was accepted"
        );
    }
    for (index, layout) in spec.layers.iter().enumerate() {
        let geometry = layout.geometry.context("Gemma 4 layer geometry missing")?;
        let plan = crate::linear_plan::LayerDequantPlan::from_manifest(
            &manifest,
            u32::try_from(index)?,
            spec.linear_format,
        )?;
        plan.validate_contiguous_pair(&manifest, "mlp.gate_proj.weight", "mlp.up_proj.weight")?;
        ensure!(
            plan.validate_contiguous_pair(
                &manifest,
                "self_attn.k_proj.weight",
                "self_attn.q_proj.weight",
            )
            .is_err(),
            "disjoint k_proj and q_proj accepted as contiguous on layer {index}"
        );
        let shared_projection = geometry.head_dim == 512 && spec.per_layer_input.is_none();
        if !geometry.kv_reader && !shared_projection {
            plan.validate_contiguous_pair(
                &manifest,
                "self_attn.q_proj.weight",
                "self_attn.v_proj.weight",
            )?;
        } else {
            ensure!(
                plan.validate_contiguous_pair(
                    &manifest,
                    "self_attn.q_proj.weight",
                    "self_attn.v_proj.weight",
                )
                .is_err(),
                "dormant or k_eq_v v_proj accepted on layer {index}"
            );
        }
    }
    Ok(())
}
