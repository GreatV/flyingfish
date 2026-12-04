use super::*;
use crate::gguf::GgmlType;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

struct SyntheticTensor {
    name: String,
    ggml_type: GgmlType,
    dims: Vec<u64>,
    bytes: Vec<u8>,
}

fn put_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn put_str(buf: &mut Vec<u8>, value: &str) {
    put_u64(buf, value.len() as u64);
    buf.extend_from_slice(value.as_bytes());
}

fn ggml_type_id(ggml_type: GgmlType) -> u32 {
    match ggml_type {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q4_0 => 2,
        GgmlType::Bf16 => 30,
        other => panic!("unsupported synthetic type {other:?}"),
    }
}

fn tensor_bytes(ggml_type: GgmlType, dims: &[u64]) -> Vec<u8> {
    let elements: u64 = dims.iter().product();
    let len = match ggml_type {
        GgmlType::F32 => elements * 4,
        GgmlType::F16 | GgmlType::Bf16 => elements * 2,
        GgmlType::Q4_0 => elements / 32 * 18,
        other => panic!("unsupported synthetic type {other:?}"),
    };
    (0..len).map(|i| (i % 251) as u8).collect()
}

fn write_gguf(path: &Path, tensors: &[SyntheticTensor]) -> Result<()> {
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    put_u32(&mut head, 3);
    put_u64(&mut head, tensors.len() as u64);
    put_u64(&mut head, 2);
    put_str(&mut head, "general.architecture");
    put_u32(&mut head, 8);
    put_str(&mut head, "minimax_h3");
    put_str(&mut head, "general.alignment");
    put_u32(&mut head, 4);
    put_u32(&mut head, 32);
    let mut infos = Vec::new();
    let mut offset = 0u64;
    for tensor in tensors {
        put_str(&mut infos, &tensor.name);
        put_u32(&mut infos, tensor.dims.len() as u32);
        for &dim in &tensor.dims {
            put_u64(&mut infos, dim);
        }
        put_u32(&mut infos, ggml_type_id(tensor.ggml_type));
        put_u64(&mut infos, offset);
        offset += tensor.bytes.len() as u64;
        offset = offset.div_ceil(32) * 32;
    }
    head.extend_from_slice(&infos);
    head.resize(head.len().div_ceil(32) * 32, 0);
    let mut file = head;
    for tensor in tensors {
        file.extend_from_slice(&tensor.bytes);
        let padded = tensor.bytes.len().div_ceil(32) * 32;
        file.resize(file.len() + padded - tensor.bytes.len(), 0);
    }
    std::fs::write(path, file)?;
    Ok(())
}

struct TempGguf(PathBuf);

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn temp_gguf(tensors: &[SyntheticTensor]) -> Result<TempGguf> {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "flyingfish-gguf-manifest-{}-{}.gguf",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    write_gguf(&path, tensors)?;
    Ok(TempGguf(path))
}

fn spec() -> crate::minimax_h3::H3Spec {
    crate::minimax_h3::H3Spec {
        hidden: 32,
        heads: 1,
        head_dim: 32,
        layers: 1,
        refiner_layers: 1,
        ffn: 64,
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

fn synthetic_tensors(spec: &crate::minimax_h3::H3Spec) -> Vec<SyntheticTensor> {
    let hidden = spec.hidden as u64;
    let width = (spec.heads * spec.head_dim) as u64;
    let video = spec.video_row_width() as u64;
    let audio = spec.audio_in_channels as u64;
    let text = spec.text_dim as u64;
    let freq = spec.freq_dim as u64;
    let time_hidden = spec.time_hidden as u64;
    let time_dim = spec.time_dim as u64;
    let ffn = spec.ffn as u64;
    let modulation = (6 * spec.hidden * crate::minimax_h3::MODALITIES as usize) as u64;
    let mut out = Vec::new();
    let mut push = |name: String, ggml_type: GgmlType, dims: Vec<u64>| {
        let bytes = tensor_bytes(ggml_type, &dims);
        out.push(SyntheticTensor {
            name,
            ggml_type,
            dims,
            bytes,
        });
    };
    push(
        "video_patch_proj.weight".into(),
        GgmlType::F32,
        vec![video, hidden],
    );
    push("video_patch_proj.bias".into(), GgmlType::F32, vec![hidden]);
    push(
        "audio_patch_proj.weight".into(),
        GgmlType::F32,
        vec![audio, hidden],
    );
    push("audio_patch_proj.bias".into(), GgmlType::F32, vec![hidden]);
    push(
        "condition_proj.weight".into(),
        GgmlType::Bf16,
        vec![text, hidden],
    );
    push("condition_proj.bias".into(), GgmlType::Bf16, vec![hidden]);
    push(
        "time_embedder.proj_in.weight".into(),
        GgmlType::F32,
        vec![freq, time_hidden],
    );
    push(
        "time_embedder.proj_in.bias".into(),
        GgmlType::F32,
        vec![time_hidden],
    );
    push(
        "time_embedder.proj_out.weight".into(),
        GgmlType::F32,
        vec![time_hidden, time_dim],
    );
    push(
        "time_embedder.proj_out.bias".into(),
        GgmlType::F32,
        vec![time_dim],
    );
    push(
        "final_layer.video_out.weight".into(),
        GgmlType::F32,
        vec![hidden, video],
    );
    push(
        "final_layer.video_out.bias".into(),
        GgmlType::F32,
        vec![video],
    );
    push(
        "final_layer.audio_out.weight".into(),
        GgmlType::F32,
        vec![hidden, audio],
    );
    push(
        "final_layer.audio_out.bias".into(),
        GgmlType::F32,
        vec![audio],
    );
    push(
        "final_layer.norm.weight".into(),
        GgmlType::Bf16,
        vec![hidden],
    );
    push(
        "final_layer.adaln_proj.linear.weight".into(),
        GgmlType::Bf16,
        vec![time_dim, 2 * hidden],
    );
    push(
        "final_layer.adaln_proj.linear.bias".into(),
        GgmlType::Bf16,
        vec![2 * hidden],
    );
    push(
        "token_refiner.final_norm.weight".into(),
        GgmlType::Bf16,
        vec![hidden],
    );
    for (prefix, layers, adaln) in [
        ("blocks.", spec.layers, true),
        ("token_refiner.blocks.", spec.refiner_layers, false),
    ] {
        for index in 0..layers {
            let block = format!("{prefix}{index}");
            push(
                format!("{block}.attn.qkv_proj.weight"),
                GgmlType::Q4_0,
                vec![hidden, 3 * width],
            );
            push(
                format!("{block}.attn.out_proj.weight"),
                GgmlType::Bf16,
                vec![width, hidden],
            );
            push(
                format!("{block}.mlp.fc1.weight"),
                GgmlType::Q4_0,
                vec![hidden, 2 * ffn],
            );
            push(
                format!("{block}.mlp.fc2.weight"),
                GgmlType::Bf16,
                vec![ffn, hidden],
            );
            push(
                format!("{block}.norm1.weight"),
                GgmlType::Bf16,
                vec![hidden],
            );
            push(
                format!("{block}.norm2.weight"),
                GgmlType::Bf16,
                vec![hidden],
            );
            push(
                format!("{block}.attn.q_norm.weight"),
                GgmlType::Bf16,
                vec![spec.head_dim as u64],
            );
            push(
                format!("{block}.attn.k_norm.weight"),
                GgmlType::Bf16,
                vec![spec.head_dim as u64],
            );
            if adaln {
                push(
                    format!("{block}.adaln_proj.linear.weight"),
                    GgmlType::Bf16,
                    vec![time_dim, modulation],
                );
                push(
                    format!("{block}.adaln_proj.linear.bias"),
                    GgmlType::Bf16,
                    vec![modulation],
                );
            }
        }
    }
    push(
        "rope.inv_freq".into(),
        GgmlType::F32,
        vec![spec.rope_freq_dim as u64],
    );
    out
}

#[test]
fn minimax_h3_gguf_manifest_maps_names_shapes_and_quants() -> Result<()> {
    let spec = spec();
    let file = temp_gguf(&synthetic_tensors(&spec))?;
    let gguf = crate::gguf::GgufFile::open(&file.0)?;
    let expected = minimax_h3_expected(&spec)?;
    let manifest = MappedCheckpoint::minimax_h3_gguf_manifest(&spec, &gguf)?;
    ensure!(
        manifest.entries.len() == expected.len(),
        "manifest has {} entries, expected {}",
        manifest.entries.len(),
        expected.len()
    );
    let entry = &manifest.entries["proj_in.weight"];
    ensure!(
        entry.shape == [spec.hidden, spec.video_row_width()]
            && entry.quant == Some(GgmlType::F32)
            && entry.data_offsets == [0, 32 * 16 * 4]
            && entry.shard == file.0.file_name().unwrap().to_str().unwrap(),
        "proj_in mapping: {entry:?}"
    );
    let q = &manifest.entries["transformer_blocks.0.attn.to_q.weight"];
    let k = &manifest.entries["transformer_blocks.0.attn.to_k.weight"];
    let v = &manifest.entries["transformer_blocks.0.attn.to_v.weight"];
    for entry in [q, k, v] {
        ensure!(
            entry.shape == [32, 32]
                && entry.quant == Some(GgmlType::Q4_0)
                && entry.bytes == 32 * 32 * 18 / 32
                && entry.data_offsets == [0, entry.bytes as u64],
            "fused qkv slice mapping: {entry:?}"
        );
    }
    ensure!(
        k.data_start - q.data_start == q.bytes as u64
            && v.data_start - k.data_start == q.bytes as u64,
        "fused qkv column ranges are not contiguous"
    );
    let fc1 = &manifest.entries["transformer_blocks.0.ff.net.0.proj.weight"];
    ensure!(
        fc1.shape == [2 * spec.ffn, spec.hidden]
            && fc1.quant == Some(GgmlType::Q4_0)
            && fc1.bytes == 32 * 128 * 18 / 32,
        "fused fc1 mapping: {fc1:?}"
    );
    ensure!(
        manifest
            .entries
            .contains_key("token_refiner.refiner_blocks.0.attn.to_k.weight")
            && manifest.entries.contains_key("norm_out.linear.weight")
            && manifest.entries["norm_out.linear.weight"].shape == [2 * spec.hidden, spec.time_dim]
            && !manifest.entries.contains_key("rope.inv_freq")
            && !manifest.entries["transformer_blocks.0.adaln_proj.linear.weight"].load,
        "fixed/refiner mapping mismatch"
    );
    let resident: usize = manifest
        .entries
        .values()
        .filter(|entry| entry.load)
        .map(|entry| entry.bytes)
        .sum();
    ensure!(
        manifest.resident_bytes == resident,
        "resident bytes {} != loaded entries {resident}",
        manifest.resident_bytes
    );
    Ok(())
}

#[test]
fn minimax_h3_gguf_manifest_rejects_unknown_tensor() -> Result<()> {
    let spec = spec();
    let mut tensors = synthetic_tensors(&spec);
    tensors.push(SyntheticTensor {
        name: "unknown.tensor".into(),
        ggml_type: GgmlType::F32,
        dims: vec![4],
        bytes: tensor_bytes(GgmlType::F32, &[4]),
    });
    let file = temp_gguf(&tensors)?;
    let gguf = crate::gguf::GgufFile::open(&file.0)?;
    ensure!(
        MappedCheckpoint::minimax_h3_gguf_manifest(&spec, &gguf).is_err(),
        "unknown GGUF tensor was accepted"
    );
    Ok(())
}

#[test]
fn minimax_h3_gguf_manifest_rejects_a_half_swapped_non_q4_fc1() -> Result<()> {
    let spec = spec();
    let mut tensors = synthetic_tensors(&spec);
    for tensor in &mut tensors {
        if tensor.name == "blocks.0.mlp.fc1.weight" {
            tensor.ggml_type = GgmlType::F16;
            tensor.bytes = tensor_bytes(GgmlType::F16, &tensor.dims);
        }
    }
    let file = temp_gguf(&tensors)?;
    let gguf = crate::gguf::GgufFile::open(&file.0)?;
    ensure!(
        MappedCheckpoint::minimax_h3_gguf_manifest(&spec, &gguf).is_err(),
        "an F16 fused fc1 with swap_halves was accepted"
    );
    Ok(())
}

#[test]
fn minimax_h3_gguf_manifest_rejects_a_pass_through_dtype_mismatch() -> Result<()> {
    let spec = spec();
    let mut tensors = synthetic_tensors(&spec);
    for tensor in &mut tensors {
        if tensor.name == "blocks.0.attn.out_proj.weight" {
            tensor.ggml_type = GgmlType::F32;
            tensor.bytes = tensor_bytes(GgmlType::F32, &tensor.dims);
        }
    }
    let file = temp_gguf(&tensors)?;
    let gguf = crate::gguf::GgufFile::open(&file.0)?;
    ensure!(
        MappedCheckpoint::minimax_h3_gguf_manifest(&spec, &gguf).is_err(),
        "an F32 source for the BF16 attn.out_proj was accepted"
    );
    Ok(())
}

#[test]
#[ignore = "FF_MODEL, FF_H3_GGUF"]
fn minimax_h3_gguf_manifest_matches_the_published_target() -> Result<()> {
    let model = std::env::var("FF_MODEL").context("FF_MODEL missing")?;
    let gguf_path = std::env::var("FF_H3_GGUF").context("FF_H3_GGUF missing")?;
    let spec = crate::minimax_h3::H3Spec::read(std::path::Path::new(&model))?;
    let gguf = crate::gguf::GgufFile::open(std::path::Path::new(&gguf_path))?;
    let manifest = MappedCheckpoint::minimax_h3_gguf_manifest(&spec, &gguf)?;
    ensure!(
        manifest.entries.len() == 638,
        "manifest has {} entries, expected 638",
        manifest.entries.len()
    );
    let proj_in = &manifest.entries["proj_in.weight"];
    ensure!(
        proj_in.quant == Some(GgmlType::Q4_0)
            && proj_in.shape == [spec.hidden, spec.video_row_width()]
            && !proj_in.swap_halves,
        "proj_in mapping: {proj_in:?}"
    );
    let fc1 = &manifest.entries["transformer_blocks.0.ff.net.0.proj.weight"];
    ensure!(
        fc1.swap_halves && fc1.quant == Some(GgmlType::Q4_0),
        "fused fc1 mapping: {fc1:?}"
    );
    for (name, shape) in [
        (
            "transformer_blocks.0.attn.to_q.weight",
            vec![spec.heads * spec.head_dim, spec.hidden],
        ),
        (
            "transformer_blocks.0.ff.net.2.weight",
            vec![spec.hidden, spec.ffn],
        ),
    ] {
        let entry = &manifest.entries[name];
        ensure!(
            entry.quant == Some(GgmlType::Q4_0) && entry.shape == shape,
            "{name} mapping: {entry:?}"
        );
    }
    let norm = &manifest.entries["transformer_blocks.0.norm1.weight"];
    ensure!(
        norm.quant == Some(GgmlType::F16) && norm.dtype == Dtype::BF16,
        "norm mapping: {norm:?}"
    );
    let adaln = &manifest.entries["transformer_blocks.0.adaln_proj.linear.weight"];
    ensure!(
        adaln.quant == Some(GgmlType::Q4_0) && !adaln.load,
        "packed adaln mapping: {adaln:?}"
    );
    let resident: usize = manifest
        .entries
        .values()
        .filter(|entry| entry.load)
        .map(|entry| entry.bytes)
        .sum();
    ensure!(
        manifest.resident_bytes == resident,
        "resident bytes {} != loaded entries {resident}",
        manifest.resident_bytes
    );
    Ok(())
}
