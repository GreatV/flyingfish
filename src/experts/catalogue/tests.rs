use super::*;
use crate::format::checkpoint::TensorEntry;
use crate::format::checkpoint::TensorManifest;
use anyhow::bail;
use std::collections::BTreeMap;

pub(in crate::experts) fn tensor_entry(
    role: &str,
    dtype: safetensors::Dtype,
    shape: Vec<usize>,
    shard: &str,
    data_start: u64,
    offsets: [u64; 2],
) -> TensorEntry {
    TensorEntry {
        dtype,
        shape,
        shard: shard.into(),
        bytes: (offsets[1] - offsets[0]) as usize,
        load: true,
        data_start,
        data_offsets: offsets,
        scope: crate::format::checkpoint::TensorScope::Text,
        layer: None,
        role: role.into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    }
}

use crate::test_support::expert_geometry_4 as geometry;

pub(in crate::experts) fn bf16_manifest(
    geometry: ExpertGeometry,
    gate_shard: &str,
    down_shard: &str,
    data_start: u64,
) -> TensorManifest {
    let experts = u64::from(geometry.experts);
    let gate_up = experts * u64::from(geometry.intermediate) * u64::from(geometry.hidden) * 2 * 2;
    let down = experts * u64::from(geometry.hidden) * u64::from(geometry.intermediate) * 2;
    let mut entries = BTreeMap::new();
    for layer in 0..geometry.layers {
        let base = u64::from(layer) * (gate_up + down);
        entries.insert(
            format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj"),
            tensor_entry(
                "mlp.experts.gate_up_proj",
                safetensors::Dtype::BF16,
                vec![
                    geometry.experts as usize,
                    2 * geometry.intermediate as usize,
                    geometry.hidden as usize,
                ],
                gate_shard,
                data_start,
                [base, base + gate_up],
            ),
        );
        let down_start = if gate_shard == down_shard {
            base + gate_up
        } else {
            base
        };
        entries.insert(
            format!("model.language_model.layers.{layer}.mlp.experts.down_proj"),
            tensor_entry(
                "mlp.experts.down_proj",
                safetensors::Dtype::BF16,
                vec![
                    geometry.experts as usize,
                    geometry.hidden as usize,
                    geometry.intermediate as usize,
                ],
                down_shard,
                data_start,
                [down_start, down_start + down],
            ),
        );
    }
    TensorManifest {
        entries,
        resident_bytes: 0,
    }
}

fn manifest() -> TensorManifest {
    bf16_manifest(geometry(), "shard-0.safetensors", "shard-0.safetensors", 64)
}

/// FP8 manifest: per-expert 2-D weights and BF16 scales with distinct offsets per role.
pub(in crate::experts) fn fp8_manifest(
    geometry: ExpertGeometry,
    data_start: u64,
) -> TensorManifest {
    let hidden = geometry.hidden as usize;
    let intermediate = geometry.intermediate as usize;
    let mut entries = BTreeMap::new();
    let mut next = 0u64;
    for layer in 0..geometry.layers {
        for expert in 0..geometry.experts {
            let name = |role: &str| {
                format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{role}")
            };
            for (role, dtype, rows, cols) in [
                (
                    "gate_proj.weight",
                    safetensors::Dtype::F8_E4M3,
                    intermediate,
                    hidden,
                ),
                (
                    "up_proj.weight",
                    safetensors::Dtype::F8_E4M3,
                    intermediate,
                    hidden,
                ),
                (
                    "down_proj.weight",
                    safetensors::Dtype::F8_E4M3,
                    hidden,
                    intermediate,
                ),
                (
                    "gate_proj.weight_scale",
                    safetensors::Dtype::BF16,
                    intermediate,
                    1,
                ),
                (
                    "up_proj.weight_scale",
                    safetensors::Dtype::BF16,
                    intermediate,
                    1,
                ),
                (
                    "down_proj.weight_scale",
                    safetensors::Dtype::BF16,
                    hidden,
                    1,
                ),
            ] {
                let width = if dtype == safetensors::Dtype::BF16 {
                    2
                } else {
                    1
                };
                let len = (rows * cols * width) as u64;
                entries.insert(
                    name(role),
                    tensor_entry(
                        role,
                        dtype,
                        vec![rows, cols],
                        "fp8-0.safetensors",
                        data_start,
                        [next, next + len],
                    ),
                );
                next += len;
            }
        }
    }
    TensorManifest {
        entries,
        resident_bytes: 0,
    }
}

#[test]
fn slice_offsets_cover_each_expert_exactly() -> Result<()> {
    let invalid = ExpertGeometry {
        layers: 0,
        ..geometry()
    };
    assert!(ExpertLayout::new(ExpertFormat::Bf16, &invalid).is_err());
    let catalogue = ExpertCatalogue::from_manifest(&manifest(), geometry(), ExpertFormat::Bf16)?;
    let first = match catalogue.range(0, 0)? {
        ExpertRange::Bf16 { gate_up, down } => (gate_up, down),
        _ => bail!("BF16 catalogue produced an FP8 range"),
    };
    assert_eq!(first.0.offset, 64);
    assert_eq!(first.0.len, 2 * 4 * 8 * 2);
    assert_eq!(first.1.offset, 64 + 4 * (2 * 4 * 8 * 2));
    let last_gate = match catalogue.range(1, 3)? {
        ExpertRange::Bf16 { gate_up, .. } => gate_up.clone(),
        _ => bail!("BF16 range expected"),
    };
    assert_eq!(last_gate.offset + last_gate.len, 64 + 768 + 512);
    let layer = match catalogue.range(1, 1)? {
        ExpertRange::Bf16 { gate_up, .. } => gate_up.clone(),
        _ => bail!("BF16 range expected"),
    };
    assert_eq!(layer.offset, 64 + 768 + 128);
    assert_eq!(layer.shard.as_ref(), "shard-0.safetensors");
    assert_eq!(catalogue.slot_bytes(), 192);
    assert!(catalogue.range(2, 0).is_err());
    assert!(catalogue.range(0, 4).is_err());
    let mut text = manifest();
    text.entries = text
        .entries
        .into_iter()
        .map(|(name, entry)| (name.replace("model.language_model.", "model."), entry))
        .collect();
    let plain = ExpertCatalogue::from_manifest(&text, geometry(), ExpertFormat::Bf16)?;
    for (layer, expert) in [(0, 0), (1, 3)] {
        assert_eq!(plain.range(layer, expert)?, catalogue.range(layer, expert)?);
    }
    let (name, entry) = text.entries.pop_first().unwrap();
    text.entries
        .insert(name.replace("model.", "model.language_model."), entry);
    assert!(ExpertCatalogue::from_manifest(&text, geometry(), ExpertFormat::Bf16).is_err());
    Ok(())
}

fn block_manifest() -> TensorManifest {
    let mut entries = BTreeMap::new();
    for (name, mut entry) in fp8_manifest(geometry(), 64).entries {
        let name = if name.ends_with("weight_scale") {
            entry.dtype = safetensors::Dtype::F32;
            entry.role = entry.role.replace("weight_scale", "weight_scale_inv");
            entry.shape = vec![2, 2];
            entry.data_offsets[1] = entry.data_offsets[0] + 16;
            entry.bytes = 16;
            name.replace("weight_scale", "weight_scale_inv")
        } else {
            entry.shape = vec![256, 256];
            entry.data_offsets[1] = entry.data_offsets[0] + 65_536;
            entry.bytes = 65_536;
            name
        };
        entries.insert(name, entry);
    }
    TensorManifest {
        entries,
        resident_bytes: 0,
    }
}

#[test]
fn block_scale_ranges_match_native_layout() -> Result<()> {
    let square_geometry = ExpertGeometry {
        hidden: 256,
        intermediate: 256,
        ..geometry()
    };
    let catalogue = ExpertCatalogue::from_manifest(
        &block_manifest(),
        square_geometry,
        ExpertFormat::Fp8W8a16Block {
            block: [128, 128],
            scale_dtype: safetensors::Dtype::F32,
        },
    )?;
    assert_eq!(catalogue.slot_bytes(), 196_656);
    let layout = match catalogue.layout() {
        ExpertLayout::Fp8W8a16Block(slot, _) => slot,
        _ => bail!("block FP8 layout expected"),
    };
    assert_eq!(
        (layout.gate_scale.start, layout.gate_scale.end),
        (196_608, 196_624)
    );
    assert_eq!(
        (layout.up_scale.start, layout.up_scale.end),
        (196_624, 196_640)
    );
    assert_eq!(
        (layout.down_scale.start, layout.down_scale.end),
        (196_640, 196_656)
    );
    let ExpertRange::Fp8 { down_scale, .. } = catalogue.range(0, 1)? else {
        bail!("FP8 range expected");
    };
    assert_eq!(down_scale.len, 16);
    let e8m0 = ExpertLayout::new(
        ExpertFormat::Fp8W8a16Block {
            block: [32, 32],
            scale_dtype: safetensors::Dtype::F8_E8M0,
        },
        &square_geometry,
    )?;
    assert_eq!(e8m0.slot_bytes(), 196_800);
    let e8m0_scale = &e8m0.fp8_slot().unwrap().down_scale;
    assert_eq!(e8m0_scale.end - e8m0_scale.start, 64);
    let mut non_square_manifest = block_manifest();
    for (name, entry) in non_square_manifest.entries.iter_mut() {
        let down = name.contains("down_proj");
        if name.ends_with("weight_scale_inv") {
            entry.shape = if down { vec![8, 1] } else { vec![1, 4] };
            entry.bytes = if down { 32 } else { 16 };
        } else if name.ends_with("weight") {
            entry.shape = if down {
                vec![1024, 128]
            } else {
                vec![128, 1024]
            };
            entry.bytes = 131_072;
        }
        entry.data_offsets[1] = entry.data_offsets[0] + entry.bytes as u64;
    }
    let non_square_catalogue = ExpertCatalogue::from_manifest(
        &non_square_manifest,
        ExpertGeometry {
            hidden: 1024,
            intermediate: 128,
            ..square_geometry
        },
        ExpertFormat::Fp8W8a16Block {
            block: [128, 256],
            scale_dtype: safetensors::Dtype::F32,
        },
    )?;
    assert_eq!(non_square_catalogue.slot_bytes(), 393_280);
    let ExpertRange::Fp8 { down_scale, .. } = non_square_catalogue.range(0, 1)? else {
        bail!("FP8 range expected");
    };
    assert_eq!(down_scale.len, 32);
    let read_end = down_scale.offset + 32;
    assert!(read_end <= non_square_catalogue.slot_bytes());
    Ok(())
}

#[test]
fn fp8_ranges_use_the_per_expert_layout() -> Result<()> {
    let catalogue = ExpertCatalogue::from_manifest(
        &fp8_manifest(geometry(), 64),
        geometry(),
        ExpertFormat::Fp8W8a16,
    )?;
    assert_eq!(catalogue.slot_bytes(), 128);
    let layout = match catalogue.layout() {
        ExpertLayout::Fp8W8a16(slot) => slot,
        _ => bail!("FP8 layout expected"),
    };
    assert_eq!((layout.gate.start, layout.gate.end), (0, 32));
    assert_eq!((layout.up.start, layout.up.end), (32, 64));
    assert_eq!((layout.down.start, layout.down.end), (64, 96));
    assert_eq!((layout.gate_scale.start, layout.gate_scale.end), (96, 104));
    assert_eq!((layout.up_scale.start, layout.up_scale.end), (104, 112));
    assert_eq!((layout.down_scale.start, layout.down_scale.end), (112, 128));
    let range = catalogue.range(0, 1)?;
    let ExpertRange::Fp8 {
        gate,
        up,
        down,
        gate_scale,
        up_scale,
        down_scale,
    } = range
    else {
        bail!("FP8 range expected");
    };
    let expert = 128u64;
    assert_eq!(gate.offset, 64 + expert);
    assert_eq!(up.offset, 64 + expert + 32);
    assert_eq!(down.offset, 64 + expert + 64);
    assert_eq!(gate_scale.offset, 64 + expert + 96);
    assert_eq!(up_scale.offset, 64 + expert + 104);
    assert_eq!(down_scale.offset, 64 + expert + 112);
    assert_eq!(down_scale.len, 16);
    Ok(())
}

/// E2M1 manifest: packed `[rows, cols/2]` I8 codes and `[rows, cols/32]` E8M0 scales in emit order.
pub(in crate::experts) fn e2m1_manifest(
    geometry: ExpertGeometry,
    shard: &str,
    data_start: u64,
) -> TensorManifest {
    let rows = geometry.intermediate as usize;
    let cols = geometry.hidden as usize;
    let mut entries = BTreeMap::new();
    let mut next = 0u64;
    for layer in 0..geometry.layers {
        for expert in 0..geometry.experts {
            let name = |role: &str| format!("layers.{layer}.ffn.experts.{expert}.{role}");
            for (role, r, c, dtype) in [
                ("w1.weight", rows, cols / 2, safetensors::Dtype::I8),
                ("w3.weight", rows, cols / 2, safetensors::Dtype::I8),
                ("w2.weight", cols, rows / 2, safetensors::Dtype::I8),
                (
                    "w1.scale",
                    rows,
                    cols.div_ceil(32),
                    safetensors::Dtype::F8_E8M0,
                ),
                (
                    "w3.scale",
                    rows,
                    cols.div_ceil(32),
                    safetensors::Dtype::F8_E8M0,
                ),
                (
                    "w2.scale",
                    cols,
                    rows.div_ceil(32),
                    safetensors::Dtype::F8_E8M0,
                ),
            ] {
                let len = (r * c) as u64;
                entries.insert(
                    name(role),
                    tensor_entry(
                        role,
                        dtype,
                        vec![r, c],
                        shard,
                        data_start,
                        [next, next + len],
                    ),
                );
                next += len;
            }
        }
    }
    TensorManifest {
        entries,
        resident_bytes: 0,
    }
}

#[test]
fn e2m1_ranges_use_the_audited_deepseek_names() -> Result<()> {
    let geometry = geometry();
    let format = ExpertFormat::Fp4E2m1Block {
        block: [1, 32],
        scale_dtype: safetensors::Dtype::F8_E8M0,
    };
    let e2m1 = e2m1_manifest(geometry, "e2m1-0.safetensors", 64);
    let catalogue = ExpertCatalogue::from_manifest(&e2m1, geometry, format)?;
    // 16 code bytes x3 + 4/4/8 scale bytes.
    assert_eq!(catalogue.slot_bytes(), 64);
    assert_eq!(catalogue.layout().down_offset(), 32);
    assert_eq!(catalogue.layout().projection_bytes(), (40, 24));
    let ExpertRange::E2m1 {
        gate,
        up,
        down,
        gate_scale,
        up_scale,
        down_scale,
    } = catalogue.range(1, 2)?
    else {
        bail!("E2M1 range expected");
    };
    let base = 64 + (4 + 2) * 64;
    assert_eq!((gate.offset, gate.len), (base, 16));
    assert_eq!((up.offset, up.len), (base + 16, 16));
    assert_eq!((down.offset, down.len), (base + 32, 16));
    assert_eq!((gate_scale.offset, gate_scale.len), (base + 48, 4));
    assert_eq!((up_scale.offset, up_scale.len), (base + 52, 4));
    assert_eq!((down_scale.offset, down_scale.len), (base + 56, 8));
    assert_eq!(gate.shard.as_ref(), "e2m1-0.safetensors");
    let wrong_block = ExpertFormat::Fp4E2m1Block {
        block: [32, 32],
        scale_dtype: safetensors::Dtype::F8_E8M0,
    };
    assert!(ExpertCatalogue::from_manifest(&e2m1, geometry, wrong_block).is_err());
    let mut combined = e2m1;
    let staged = combined
        .entries
        .iter()
        .map(|(name, entry)| {
            let mut entry = entry.clone();
            entry.scope = crate::format::checkpoint::TensorScope::Mtp;
            entry.data_start += 10_000;
            (name.replacen("layers.", "mtp.", 1), entry)
        })
        .collect::<Vec<_>>();
    combined.entries.extend(staged);
    let staged = ExpertCatalogue::from_scope(
        &combined,
        geometry,
        format,
        crate::format::checkpoint::TensorScope::Mtp,
    )?;
    let ExpertRange::E2m1 { gate, .. } = staged.range(1, 2)? else {
        bail!("staged E2M1 range expected");
    };
    assert_eq!(gate.offset, base + 10_000);
    let target = ExpertCatalogue::from_manifest(&combined, geometry, format)?;
    let ExpertRange::E2m1 { gate, .. } = target.range(1, 2)? else {
        bail!("target E2M1 range expected");
    };
    assert_eq!(gate.offset, base);
    Ok(())
}

#[test]
fn catalogue_hardening_guards_prefix_bounds_scope_contiguous_and_interning() -> Result<()> {
    // 1. Unprefixed `layers.{l}.mlp.experts...` succeeds for BF16 fused and FP8, and interns shard Arc<str>.
    let mut bare_bf16 = manifest();
    bare_bf16.entries = bare_bf16
        .entries
        .into_iter()
        .map(|(name, entry)| (name.replace("model.language_model.", ""), entry))
        .collect();
    let cat_bf16 = ExpertCatalogue::from_manifest(&bare_bf16, geometry(), ExpertFormat::Bf16)?;
    let (ExpertRange::Bf16 { gate_up: a, .. }, ExpertRange::Bf16 { gate_up: b, .. }) =
        (cat_bf16.range(0, 0)?, cat_bf16.range(1, 3)?)
    else {
        bail!("BF16 range expected");
    };
    assert!(Arc::ptr_eq(&a.shard, &b.shard));

    let mut bare_fp8 = fp8_manifest(geometry(), 64);
    bare_fp8.entries = bare_fp8
        .entries
        .into_iter()
        .map(|(name, entry)| (name.replace("model.language_model.", ""), entry))
        .collect();
    let cat_fp8 = ExpertCatalogue::from_manifest(&bare_fp8, geometry(), ExpertFormat::Fp8W8a16)?;
    let (ExpertRange::Fp8 { gate: ga, .. }, ExpertRange::Fp8 { down_scale: db, .. }) =
        (cat_fp8.range(0, 0)?, cat_fp8.range(1, 3)?)
    else {
        bail!("FP8 range expected");
    };
    assert!(Arc::ptr_eq(&ga.shard, &db.shard));

    // 2. Odd hidden rejected for packed E2M1.
    let e2m1 = ExpertFormat::Fp4E2m1Block {
        block: [1, 32],
        scale_dtype: safetensors::Dtype::F8_E8M0,
    };
    assert!(
        ExpertLayout::new(
            e2m1,
            &ExpertGeometry {
                hidden: 9,
                ..geometry()
            }
        )
        .is_err()
    );

    // 3. Non-contiguous MoE layers rejected by ExpertGeometry::from_model.
    let mut model = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    assert!(ExpertGeometry::from_model(&model).is_ok());
    model.layers[1].ffn = crate::model_spec::FfnKind::Dense;
    assert!(ExpertGeometry::from_model(&model).is_err());

    // 4. Offset end overflow rejected cleanly in slice_ranges and native_entry.
    let mut ovf_bf16 = manifest();
    ovf_bf16
        .entries
        .get_mut("model.language_model.layers.0.mlp.experts.gate_up_proj")
        .unwrap()
        .data_start = u64::MAX - 8;
    assert!(ExpertCatalogue::from_manifest(&ovf_bf16, geometry(), ExpertFormat::Bf16).is_err());

    let mut ovf_fp8 = fp8_manifest(geometry(), 64);
    ovf_fp8
        .entries
        .get_mut("model.language_model.layers.0.mlp.experts.0.gate_proj.weight")
        .unwrap()
        .data_start = u64::MAX - 8;
    assert!(ExpertCatalogue::from_manifest(&ovf_fp8, geometry(), ExpertFormat::Fp8W8a16).is_err());

    // 5. Extra unreferenced routed tensor in scope is rejected.
    let mut extra = manifest();
    extra.entries.insert(
        "model.language_model.layers.0.mlp.experts.stray".into(),
        tensor_entry(
            "mlp.experts.stray",
            safetensors::Dtype::BF16,
            vec![1],
            "shard-0.safetensors",
            64,
            [0, 2],
        ),
    );
    assert!(ExpertCatalogue::from_manifest(&extra, geometry(), ExpertFormat::Bf16).is_err());

    // 6. Scope mismatch on fetched tensor is rejected even when another tensor covers the layer.
    let mut mixed_scope = manifest();
    mixed_scope
        .entries
        .get_mut("model.language_model.layers.0.mlp.experts.down_proj")
        .unwrap()
        .scope = crate::format::checkpoint::TensorScope::Mtp;
    assert!(ExpertCatalogue::from_manifest(&mixed_scope, geometry(), ExpertFormat::Bf16).is_err());

    // 7. Manifest shape, dtype, and missing-entry mismatches are rejected.
    let mut bad_shape = manifest();
    bad_shape
        .entries
        .get_mut("model.language_model.layers.1.mlp.experts.down_proj")
        .unwrap()
        .shape = vec![4, 4, 8];
    assert!(ExpertCatalogue::from_manifest(&bad_shape, geometry(), ExpertFormat::Bf16).is_err());

    let mut bad_dtype = manifest();
    bad_dtype
        .entries
        .get_mut("model.language_model.layers.0.mlp.experts.gate_up_proj")
        .unwrap()
        .dtype = safetensors::Dtype::F32;
    assert!(ExpertCatalogue::from_manifest(&bad_dtype, geometry(), ExpertFormat::Bf16).is_err());

    let mut bad_fp8_dtype = fp8_manifest(geometry(), 64);
    bad_fp8_dtype
        .entries
        .get_mut("model.language_model.layers.0.mlp.experts.2.gate_proj.weight_scale")
        .unwrap()
        .dtype = safetensors::Dtype::F32;
    assert!(
        ExpertCatalogue::from_manifest(&bad_fp8_dtype, geometry(), ExpertFormat::Fp8W8a16).is_err()
    );

    let mut bad_fp8_shape = fp8_manifest(geometry(), 64);
    bad_fp8_shape
        .entries
        .get_mut("model.language_model.layers.0.mlp.experts.0.gate_proj.weight")
        .unwrap()
        .shape = vec![8, 4];
    assert!(
        ExpertCatalogue::from_manifest(&bad_fp8_shape, geometry(), ExpertFormat::Fp8W8a16).is_err()
    );

    let mut missing_entry = fp8_manifest(geometry(), 64);
    missing_entry
        .entries
        .remove("model.language_model.layers.1.mlp.experts.3.down_proj.weight");
    assert!(
        ExpertCatalogue::from_manifest(&missing_entry, geometry(), ExpertFormat::Fp8W8a16).is_err()
    );
    Ok(())
}

#[test]
#[ignore = "CPU-only real checkpoint; set FF_MODEL"]
fn fp8_catalogue_matches_the_published_checkpoint() -> Result<()> {
    use std::os::unix::fs::FileExt;
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let model = ModelSpec::read(&dir)?;
    ensure!(
        model.expert_format == Some(ExpertFormat::Fp8W8a16),
        "FF_MODEL is not the FP8 checkpoint"
    );
    let geometry = ExpertGeometry::from_model(&model)?;
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(&dir)?;
    let manifest = mapped.manifest(&model, crate::format::checkpoint::LoadPolicy::TextOnly)?;
    let catalogue = ExpertCatalogue::from_manifest(
        &manifest,
        geometry,
        model.expert_format.context("MoE expert_format missing")?,
    )?;
    assert_eq!(catalogue.slot_bytes(), 3_151_872);
    for (layer, expert) in [(0u32, 0u32), (0, 255), (39, 0), (39, 255)] {
        let range = catalogue.range(layer, expert)?;
        let ExpertRange::Fp8 {
            gate,
            up,
            down,
            gate_scale,
            up_scale,
            down_scale,
        } = range
        else {
            bail!("FP8 range expected");
        };
        for (role, native) in [
            ("gate_proj.weight", gate),
            ("up_proj.weight", up),
            ("down_proj.weight", down),
            ("gate_proj.weight_scale", gate_scale),
            ("up_proj.weight_scale", up_scale),
            ("down_proj.weight_scale", down_scale),
        ] {
            let name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{role}");
            let entry = manifest.entries.get(&name).context("expert entry")?;
            assert_eq!(
                native.offset,
                entry.data_start + entry.data_offsets[0],
                "{name} offset"
            );
            assert_eq!(
                native.offset + native.len,
                entry.data_start + entry.data_offsets[1],
                "{name} end"
            );
            assert_eq!(native.shard.as_ref(), entry.shard.as_str(), "{name} shard");
            let file = std::fs::File::open(dir.join(native.shard.as_ref()))?;
            let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
            let tensors = safetensors::SafeTensors::deserialize(&map)?;
            let tensor = tensors.tensor(&name)?;
            let data = tensor.data();
            let head = &data[..64.min(data.len())];
            let mut read = vec![0u8; head.len()];
            file.read_exact_at(&mut read, native.offset)?;
            assert_eq!(read, head, "{name} head");
        }
    }
    Ok(())
}
