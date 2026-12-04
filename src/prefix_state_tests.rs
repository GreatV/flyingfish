use super::*;
use crate::model_spec::{GdnConfig, LayerPlan};

fn spec() -> ModelSpec {
    let mut layers = Vec::new();
    let mut attention_index = 0;
    let mut gdn_index = 0;
    for i in 0..4 {
        let attention = i % 2 == 1;
        layers.push(LayerPlan {
            geometry: None,
            mixer: if attention {
                Mixer::FullAttention
            } else {
                Mixer::Gdn
            },
            rope: attention,
            sliding_window: None,
            ffn: crate::model_spec::FfnKind::Dense,
            state_index: if attention {
                let x = attention_index;
                attention_index += 1;
                x
            } else {
                let x = gdn_index;
                gdn_index += 1;
                x
            },
        });
    }
    ModelSpec {
        abi_version: 1,
        architecture: Architecture::Qwen35Text,
        expert_format: None,
        mtp_layers: 1,
        hidden: 5120,
        intermediate: 17408,
        vocab: 248320,
        q_heads: 24,
        kv_heads: 4,
        head_dim: 256,
        q_width: 6144,
        max_position: 1024,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
        rotary_dim: 128,
        linear_format: crate::model_spec::LinearFormat::fp8_block(
            [128, 128],
            safetensors::Dtype::BF16,
        )
        .unwrap(),
        eos: vec![1],
        layers,
        moe: None,
        gdn: Some(GdnConfig {
            key_heads: 16,
            value_heads: 48,
            key_head_dim: 128,
            value_head_dim: 128,
            conv_kernel: 4,
        }),
        glm5_next: None,
        deepseek_v41: None,
        logit_softcap: None,
        per_layer_input: None,
        audio: None,
        canvas_length: None,
        diffusion: None,
        vision: None,
    }
}

fn identity(spec: &ModelSpec) -> PrefixIdentity {
    let mut identity =
        PrefixIdentity::new("test-model", "rev1", "test-tokenizer", "rope-v1", spec).unwrap();
    identity.hashed_weight_bytes = 1;
    identity
}

#[test]
fn compact_prefix_covers_typed_statistics_and_live_bf16() -> Result<()> {
    let mut spec = spec();
    spec.max_position = 4096;
    let format = crate::kv::KvFormat::Affine8;
    let mut identity = identity(&spec);
    identity.attention_kv_dtype = format.tag().into();
    let g = PrefixGeometry::new(&spec, 4096, 2305, 256, &identity)?;
    let mut builder = PrefixBuilder::new(g, boundary(&vec![7; 2305]))?;
    for layer in [1usize, 3] {
        for block in 0..2305usize.div_ceil(256) {
            let start = block * 256;
            let valid = (2305 - start).min(256);
            let n = builder.geometry.attention_block_bytes_at(start, valid)?;
            builder.add(
                PrefixRecordKind::AttentionKvBlock,
                layer,
                block,
                vec![19; n],
            )?;
        }
        builder.add(
            PrefixRecordKind::GdnS,
            layer - 1,
            0,
            vec![7; builder.geometry.gdn_s_bytes],
        )?;
        builder.add(
            PrefixRecordKind::GdnHistory,
            layer - 1,
            0,
            vec![11; builder.geometry.gdn_history_bytes],
        )?;
    }
    let snapshot = builder.finish()?;
    snapshot.verify_prefix(&vec![7; 2305])?;
    let g = PrefixGeometry::new(&spec, 4096, 2305, 256, &identity)?;
    g.verify_manifest(&snapshot.manifest)?;
    assert_eq!(g.attention_block_bytes_at(0, 256)?, 811008);
    assert!(PrefixGeometry::new(&spec, 4096, 2305, 127, &identity).is_err());
    let mut foreign = identity.clone();
    foreign.attention_kv_dtype = crate::kv::KvFormat::Bf16.tag().into();
    assert!(
        PrefixGeometry::new(&spec, 4096, 2305, 256, &foreign)?
            .verify_manifest(&snapshot.manifest)
            .is_err()
    );
    Ok(())
}

fn boundary(ids: &[u32]) -> PrefixBoundary {
    PrefixBoundary {
        prefix_tokens: ids.len(),
        last_token: *ids.last().unwrap(),
        last_input_kind: PrefixLastInputKind::PrefillChunk,
        pending_next_token: 77,
        token_ids_sha256: token_ids_sha256(ids).unwrap(),
        rope_context_sha256: sha256(b"text-rope"),
    }
}

fn geometry(spec: &ModelSpec, prefix: usize, block: usize) -> PrefixGeometry {
    PrefixGeometry::new(spec, 128, prefix, block, &identity(spec)).unwrap()
}

fn full_package() -> PrefixSnapshot {
    let spec = spec();
    let ids = [7u32, 8, 9, 10];
    let geometry = geometry(&spec, ids.len(), 2);
    let mut builder = PrefixBuilder::new(geometry, boundary(&ids)).unwrap();
    for layer in [1usize, 3] {
        for block in 0..2 {
            let valid = ids.len().min((block + 1) * 2) - block * 2;
            let bytes = vec![
                u8::try_from(block + layer).unwrap();
                builder.geometry.attention_block_bytes(valid).unwrap()
            ];
            builder
                .add(PrefixRecordKind::AttentionKvBlock, layer, block, bytes)
                .unwrap();
        }
    }
    for layer in [0usize, 2] {
        builder
            .add(
                PrefixRecordKind::GdnS,
                layer,
                0,
                vec![7; builder.geometry.gdn_s_bytes],
            )
            .unwrap();
        builder
            .add(
                PrefixRecordKind::GdnHistory,
                layer,
                0,
                vec![8; builder.geometry.gdn_history_bytes],
            )
            .unwrap();
    }
    builder.finish().unwrap()
}

#[test]
fn decode_committed_boundary_is_representable_and_verified() -> Result<()> {
    let spec = spec();
    let ids = [7u32, 8, 9, 10];
    let mut boundary = boundary(&ids);
    boundary.last_input_kind = PrefixLastInputKind::DecodeToken;
    let geometry = geometry(&spec, ids.len(), 2);
    let mut builder = PrefixBuilder::new(geometry, boundary)?;
    for layer in [1usize, 3] {
        for block in 0..2 {
            let valid = ids.len().min((block + 1) * 2) - block * 2;
            builder.add(
                PrefixRecordKind::AttentionKvBlock,
                layer,
                block,
                vec![9; builder.geometry.attention_block_bytes(valid)?],
            )?;
        }
    }
    for layer in [0usize, 2] {
        builder.add(
            PrefixRecordKind::GdnS,
            layer,
            0,
            vec![9; builder.geometry.gdn_s_bytes],
        )?;
        builder.add(
            PrefixRecordKind::GdnHistory,
            layer,
            0,
            vec![9; builder.geometry.gdn_history_bytes],
        )?;
    }
    let package = builder.finish()?;
    assert_eq!(
        package.manifest.boundary.last_input_kind,
        PrefixLastInputKind::DecodeToken
    );
    package.verify_prefix_and_pending_within_vocab(&ids, 77, 100)?;
    Ok(())
}

#[test]
fn geometry_counts_partial_blocks_and_exact_bytes() {
    let spec = spec();
    let geometry = geometry(&spec, 5, 2);
    assert_eq!(geometry.attention_layers, vec![1, 3]);
    assert_eq!(geometry.gdn_layers, vec![0, 2]);
    assert_eq!(
        geometry.attention_block_bytes(2).unwrap(),
        2 * 4 * 2 * 256 * 2
    );
    assert_eq!(
        geometry.total_state_bytes().unwrap(),
        2 * (2 * geometry.attention_block_bytes(2).unwrap()
            + geometry.attention_block_bytes(1).unwrap())
            + 2 * (geometry.gdn_s_bytes + geometry.gdn_history_bytes)
    );
}

#[test]
fn geometry_rejects_empty_block_and_full_capacity() {
    let spec = spec();
    assert!(PrefixGeometry::new(&spec, 128, 4, 0, &identity(&spec)).is_err());
    assert!(PrefixGeometry::new(&spec, 128, 128, 2, &identity(&spec)).is_err());
    let mut zero_block = full_package();
    zero_block.manifest.block_tokens = 0;
    assert!(zero_block.validate().is_err());
}

#[test]
fn prefix_cache_identity_uses_exact_upload_digest_and_single_file_layout() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "flyingfish-prefix-cache-identity-{}-{}",
        std::process::id(),
        line!()
    ));
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("config.json"), b"config")?;
    std::fs::write(root.join("model.safetensors"), b"weights")?;
    std::fs::write(root.join("tokenizer.json"), b"tokenizer")?;
    std::fs::write(root.join("tokenizer_config.json"), b"tokenizer-config")?;
    let spec = spec();
    let first = PrefixIdentity::from_prefix_cache(&root, "rope", &spec, "digest-a", 3)?;
    first.validate()?;
    let second = PrefixIdentity::from_prefix_cache(&root, "rope", &spec, "digest-b", 3)?;
    assert_ne!(first, second);
    assert_eq!(second.hashed_weight_bytes, 3);
    assert!(!root.join("model.safetensors.index.json").exists());
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn transfer_bytes_must_be_nonzero_and_aligned() {
    assert!(validate_transfer_bytes(16).is_ok());
    assert!(validate_transfer_bytes(0).is_err());
    assert!(validate_transfer_bytes(17).is_err());
}

#[test]
fn restored_logits_are_invalid_until_next_forward() {
    let mut cache = PrefixLogitsCache::default();
    assert!(cache.read().is_err());
    cache.mark_valid();
    assert!(cache.read().is_ok());
    cache.invalidate();
    let error = cache.read().unwrap_err().to_string();
    assert!(error.contains("decode logits are invalid"), "{error}");
}

#[test]
fn complete_package_and_prefix_identity_pass() {
    let package = full_package();
    package.validate().unwrap();
    package.verify_prefix(&[7, 8, 9, 10]).unwrap();
    package
        .verify_prefix_and_pending(&[7, 8, 9, 10], 77)
        .unwrap();
    assert!(
        package
            .verify_prefix_and_pending(&[7, 8, 9, 10], 78)
            .is_err()
    );
    assert!(package.verify_prefix(&[7, 8, 9, 11]).is_err());
    assert!(package.verify_prefix(&[7, 8, 10, 10]).is_err());
    let root = std::env::temp_dir().join(format!(
        "flyingfish-prefix-state-{}-{}",
        std::process::id(),
        line!()
    ));
    package.write_package(&root).unwrap();
    let loaded = PrefixSnapshot::read_package(&root).unwrap();
    assert_eq!(loaded.manifest, package.manifest);
    loaded.verify_prefix(&[7, 8, 9, 10]).unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn same_shape_foreign_identity_and_wrong_extent_fail_before_restore() -> Result<()> {
    let spec = spec();
    let package = full_package();
    let mut foreign_spec = spec.clone();
    foreign_spec.hidden += 1;
    let foreign = identity(&foreign_spec);
    assert_ne!(package.manifest.identity, foreign);
    assert!(
        PrefixGeometry::new(
            &spec,
            package.manifest.capacity,
            package.manifest.boundary.prefix_tokens,
            package.manifest.block_tokens,
            &foreign,
        )?
        .verify_manifest(&package.manifest)
        .is_err()
    );

    let mut wrong_extent = package.clone();
    wrong_extent.manifest.records[0].bytes += 1;
    let geometry = geometry(
        &spec,
        wrong_extent.manifest.boundary.prefix_tokens,
        wrong_extent.manifest.block_tokens,
    );
    let err = geometry
        .verify_manifest(&wrong_extent.manifest)
        .unwrap_err()
        .to_string();
    assert!(err.contains("byte extent"), "{err}");
    Ok(())
}

#[test]
fn boundary_rejects_wrong_last_id_pending_or_stale_sha() {
    let package = full_package();
    let mut wrong_last = package.clone();
    wrong_last.manifest.boundary.last_token = 11;
    assert!(wrong_last.verify_prefix(&[7, 8, 9, 10]).is_err());

    let mut wrong_pending = package.clone();
    wrong_pending.manifest.boundary.pending_next_token = 78;
    assert!(wrong_pending.validate().is_err());
    assert!(
        wrong_pending
            .verify_prefix_and_pending(&[7, 8, 9, 10], 78)
            .is_err()
    );

    let mut stale_sha = package.clone();
    stale_sha.manifest.boundary.token_ids_sha256 = sha256(b"stale-prefix");
    assert!(stale_sha.verify_prefix(&[7, 8, 9, 10]).is_err());
}

#[test]
fn out_of_vocabulary_prefix_or_pending_is_rejected_before_restore() {
    let package = full_package();
    assert!(
        package
            .verify_prefix_and_pending_within_vocab(&[7, 8, 9, 10], 77, 100)
            .is_ok()
    );
    assert!(
        package
            .verify_prefix_and_pending_within_vocab(&[7, 8, 9, 100], 77, 100)
            .is_err()
    );
    assert!(
        package
            .verify_prefix_and_pending_within_vocab(&[7, 8, 9, 10], 100, 100)
            .is_err()
    );
}

#[test]
fn package_write_and_read_validate_before_io_effects() -> Result<()> {
    let package = full_package();
    let mut invalid = package.clone();
    invalid.payloads[0][0] ^= 1;
    let absent = std::env::temp_dir().join(format!(
        "flyingfish-prefix-invalid-write-{}-{}",
        std::process::id(),
        line!()
    ));
    assert!(invalid.write_package(&absent).is_err());
    assert!(!absent.exists());

    let root = std::env::temp_dir().join(format!(
        "flyingfish-prefix-length-read-{}-{}",
        std::process::id(),
        line!()
    ));
    package.write_package(&root)?;
    let payload = root.join(&package.manifest.records[0].file);
    let mut bytes = std::fs::read(&payload)?;
    bytes.pop();
    std::fs::write(&payload, bytes)?;
    let err = PrefixSnapshot::read_package(&root).unwrap_err().to_string();
    assert!(err.contains("length mismatch"), "{err}");
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn record_identity_must_match_manifest_identity() {
    let mut package = full_package();
    package.manifest.records[0]
        .key
        .identity
        .model_id
        .push_str("-foreign");
    assert!(package.validate().is_err());
}

#[test]
fn missing_gdn_or_corrupt_payload_fails_before_restore() {
    let spec = spec();
    let ids = [7u32, 8, 9, 10];
    let geometry = geometry(&spec, ids.len(), 2);
    let mut builder = PrefixBuilder::new(geometry, boundary(&ids)).unwrap();
    for layer in [1usize, 3] {
        for block in 0..2 {
            let valid = ids.len().min((block + 1) * 2) - block * 2;
            builder
                .add(
                    PrefixRecordKind::AttentionKvBlock,
                    layer,
                    block,
                    vec![1; builder.geometry.attention_block_bytes(valid).unwrap()],
                )
                .unwrap();
        }
    }
    for layer in [0usize, 2] {
        builder
            .add(
                PrefixRecordKind::GdnS,
                layer,
                0,
                vec![1; builder.geometry.gdn_s_bytes],
            )
            .unwrap();
    }
    let err = builder.finish().unwrap_err().to_string();
    assert!(err.contains("coverage mismatch"), "{err}");

    let mut package = full_package();
    package.payloads[0][0] ^= 1;
    assert!(package.validate().is_err());
}

#[test]
fn verify_manifest_rejects_duplicates_tampered_keys_and_foreign_identity() -> Result<()> {
    let spec = spec();
    let package = full_package();
    let g = geometry(&spec, 4, 2);
    g.verify_manifest(&package.manifest)?;

    let mut dup = package.manifest.clone();
    dup.records[1] = dup.records[0].clone();
    assert!(g.verify_manifest(&dup).is_err());

    let mut tampered_key = package.manifest.clone();
    tampered_key.records[0].key.layer = 99;
    assert!(g.verify_manifest(&tampered_key).is_err());

    let mut tampered_file = package.manifest.clone();
    tampered_file.records[0].file = "attention/L99/B00000.bin".into();
    assert!(g.verify_manifest(&tampered_file).is_err());

    let mut foreign_manifest = package.manifest.clone();
    foreign_manifest.identity.model_id.push_str("-other");
    assert!(g.verify_manifest(&foreign_manifest).is_err());
    Ok(())
}

#[test]
fn compact_attention_block_bytes_requires_start_offset_and_valid_dim() -> Result<()> {
    let mut s = spec();
    s.max_position = 4096;
    let mut id = identity(&s);
    id.attention_kv_dtype = crate::kv::KvFormat::Affine8.tag().into();
    let g = PrefixGeometry::new(&s, 4096, 2305, 256, &id)?;
    assert!(g.attention_block_bytes(256).is_err());
    assert_eq!(g.attention_block_bytes_at(0, 256)?, 811_008);

    let mut bad_dim = s.clone();
    bad_dim.head_dim = 128;
    let bad_id = identity(&bad_dim);
    let mut bad_affine = bad_id;
    bad_affine.attention_kv_dtype = crate::kv::KvFormat::Affine8.tag().into();
    assert!(PrefixGeometry::new(&bad_dim, 4096, 2305, 256, &bad_affine).is_err());
    Ok(())
}

#[test]
fn validate_rejects_last_token_tamper_semicolon_injection_layout_and_duplicate_file() -> Result<()>
{
    let package = full_package();

    let mut bad_last = package.clone();
    bad_last.manifest.boundary.last_token ^= 1;
    assert!(bad_last.validate().is_err());

    let mut bad_layout = package.clone();
    bad_layout.manifest.identity.layer_layout = "custom".into();
    assert!(bad_layout.validate().is_err());

    let mut injected = package.clone();
    injected.manifest.boundary.token_ids_sha256 = "dead;pending=77;beef".into();
    assert!(injected.validate().is_err());

    let mut bad_spec_sha = package.clone();
    bad_spec_sha.manifest.identity.model_spec_sha256 = "not-a-sha".into();
    assert!(bad_spec_sha.validate().is_err());

    let mut bad_layer_count = package.clone();
    bad_layer_count.manifest.attention_layer_count += 1;
    assert!(bad_layer_count.validate().is_err());

    let mut dup_file = package.clone();
    let attn_idx = dup_file
        .manifest
        .records
        .iter()
        .position(|r| r.key.kind == PrefixRecordKind::AttentionKvBlock)
        .context("missing attention record")?;
    let mut clone_rec = dup_file.manifest.records[attn_idx].clone();
    clone_rec.key.valid_tokens = 1;
    clone_rec.key.token_end = clone_rec.key.token_start + 1;
    clone_rec.key_sha256 = sha256_canonical(&clone_rec.key)?;
    dup_file.manifest.total_state_bytes += clone_rec.bytes;
    dup_file.manifest.records.push(clone_rec);
    dup_file.payloads.push(dup_file.payloads[attn_idx].clone());
    let dup_err = dup_file.validate().unwrap_err().to_string();
    assert!(
        dup_err.contains("duplicate prefix receipt file path"),
        "{dup_err}"
    );

    let mut unaligned = package.clone();
    if let Some(rec) = unaligned
        .manifest
        .records
        .iter_mut()
        .find(|r| r.key.kind == PrefixRecordKind::AttentionKvBlock)
    {
        rec.key.token_start = 1;
        rec.key.token_end = 2;
        rec.key.valid_tokens = 1;
        rec.key_sha256 = sha256_canonical(&rec.key)?;
    }
    assert!(unaligned.validate().is_err());

    let mut zero_attn = package.clone();
    zero_attn.manifest.attention_layer_count = 0;
    assert!(zero_attn.validate().is_err());

    let mut zero_gdn = package.clone();
    zero_gdn.manifest.gdn_layer_count = 0;
    assert!(zero_gdn.validate().is_err());

    let mut overlap = package.clone();
    let attn_layer = overlap
        .manifest
        .records
        .iter()
        .find(|r| r.key.kind == PrefixRecordKind::AttentionKvBlock)
        .unwrap()
        .key
        .layer;
    let gdn_layer = overlap
        .manifest
        .records
        .iter()
        .find(|r| r.key.kind == PrefixRecordKind::GdnS)
        .unwrap()
        .key
        .layer;
    for rec in &mut overlap.manifest.records {
        if matches!(
            rec.key.kind,
            PrefixRecordKind::GdnS | PrefixRecordKind::GdnHistory
        ) && rec.key.layer == gdn_layer
        {
            rec.key.layer = attn_layer;
            rec.file = record_path(rec.key.kind, attn_layer, 0);
            rec.key_sha256 = sha256_canonical(&rec.key)?;
        }
    }
    assert!(
        overlap
            .validate()
            .unwrap_err()
            .to_string()
            .contains("overlap")
    );

    let mut bad_affine = package.clone();
    bad_affine.manifest.identity.attention_kv_dtype = crate::kv::KvFormat::Affine8.tag().into();
    bad_affine.manifest.block_tokens = 12;
    assert!(
        bad_affine
            .validate()
            .unwrap_err()
            .to_string()
            .contains("multiple")
    );
    Ok(())
}

#[test]
fn streaming_token_ids_sha256_matches_contiguous_encoding() -> Result<()> {
    let ids: Vec<u32> = (0..3000).map(|i| i * 17 + 3).collect();
    let mut flat = Vec::with_capacity(ids.len() * 4);
    for &t in &ids {
        flat.extend_from_slice(&t.to_le_bytes());
    }
    assert_eq!(token_ids_sha256(&ids)?, sha256(&flat));
    Ok(())
}
