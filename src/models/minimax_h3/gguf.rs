use super::manifest::minimax_h3_expected;
use crate::format::checkpoint::{
    LoadPolicy, MappedCheckpoint, TensorEntry, TensorManifest, split_layer_role,
};
use anyhow::{Context, Result, bail, ensure};
use safetensors::Dtype;
use std::collections::BTreeMap;

impl MappedCheckpoint {
    /// MiniMax-H3 transformer weights from one community GGUF file. The expected set is `minimax_h3_expected`;
    /// every GGUF tensor is matched by name, checked against the official shape and stored type, and mapped to its
    /// official entry. `rope.inv_freq` has no official counterpart and is ignored; any other unknown tensor is an
    /// error, as is any expected tensor the GGUF does not produce.
    pub fn minimax_h3_gguf_manifest(
        spec: &crate::models::minimax_h3::H3Spec,
        gguf: &crate::format::gguf::GgufFile,
    ) -> Result<TensorManifest> {
        ensure!(
            !spec.is_hyperflow()?,
            "HyperFlow linears are not a GGUF Q4_0 map"
        );
        let expected = minimax_h3_expected(spec)?;
        let shard = gguf
            .path()
            .file_name()
            .and_then(|name| name.to_str())
            .context("GGUF path has no file name")?
            .to_owned();
        let mut entries = BTreeMap::new();
        let mut resident_bytes = 0usize;
        for tensor in gguf.tensors() {
            let (block_len, block_bytes) = ggml_block(tensor.ggml_type)?;
            let dims = &tensor.dims;
            let count = dims.iter().product::<u64>();
            let official: Vec<u64> = match gguf.orig_shape(&tensor.name) {
                Some(shape) => shape.iter().map(|&v| u64::from(v)).collect(),
                None => dims.iter().rev().copied().collect(),
            };
            ensure!(
                official.iter().product::<u64>() == count,
                "GGUF tensor {} official shape {official:?} does not cover {count} elements",
                tensor.name
            );
            let input = *official.last().context("GGUF official shape is empty")?;
            ensure!(
                input % block_len == 0,
                "GGUF tensor {} has input {input}, not a multiple of the {}-element {:?} block",
                tensor.name,
                block_len,
                tensor.ggml_type
            );
            let full_bytes = count / block_len * block_bytes;
            ensure!(
                full_bytes == tensor.nbytes as u64,
                "GGUF tensor {} stores {} B, its {count} elements require {full_bytes} B",
                tensor.name,
                tensor.nbytes
            );
            let base = gguf
                .data_start()
                .checked_add(tensor.offset)
                .context("GGUF tensor offset overflow")?;
            for map in map_gguf_tensor(spec, &tensor.name)? {
                let (dtype, shape, scope) = expected.get(&map.official).with_context(|| {
                    format!(
                        "GGUF tensor {} maps to unknown official tensor {}",
                        tensor.name, map.official
                    )
                })?;
                let (data_start, nbytes) = match map.range {
                    Some((start, end)) => {
                        ensure!(
                            official.len() == 2
                                && official[1] == shape[1] as u64
                                && official[0] == 3 * shape[0] as u64
                                && end <= official[0]
                                && start < end
                                && end - start == shape[0] as u64,
                            "GGUF tensor {} fused range {start}..{end} does not match official {} shape {shape:?}",
                            tensor.name,
                            map.official
                        );
                        let row_blocks = input / block_len;
                        let offset = start
                            .checked_mul(row_blocks)
                            .and_then(|n| n.checked_mul(block_bytes))
                            .context("GGUF tensor offset overflow")?;
                        let nbytes = (end - start)
                            .checked_mul(row_blocks)
                            .and_then(|n| n.checked_mul(block_bytes))
                            .context("GGUF tensor size overflow")?;
                        (
                            base.checked_add(offset)
                                .context("GGUF tensor offset overflow")?,
                            nbytes,
                        )
                    }
                    None => {
                        let matches = official.len() == shape.len()
                            && official
                                .iter()
                                .zip(shape)
                                .all(|(got, want)| *got == *want as u64);
                        ensure!(
                            matches,
                            "GGUF tensor {} official shape {official:?} does not match {} shape {shape:?}",
                            tensor.name,
                            map.official
                        );
                        (base, tensor.nbytes as u64)
                    }
                };
                ensure!(
                    !entries.contains_key(&map.official),
                    "GGUF tensor {} maps to already-produced official tensor {}",
                    tensor.name,
                    map.official
                );
                ensure!(
                    !map.swap_halves || tensor.ggml_type == crate::format::gguf::GgmlType::Q4_0,
                    "GGUF tensor {} stores the fused fc1 as {:?}, which has no half-swap path",
                    tensor.name,
                    tensor.ggml_type
                );
                let pass_through = match tensor.ggml_type {
                    crate::format::gguf::GgmlType::F32 => Some(Dtype::F32),
                    crate::format::gguf::GgmlType::Bf16 => Some(Dtype::BF16),
                    _ => None,
                };
                if let Some(stored) = pass_through {
                    ensure!(
                        stored == *dtype,
                        "GGUF tensor {} stores {:?} bytes for the {:?} tensor {}",
                        tensor.name,
                        tensor.ggml_type,
                        dtype,
                        map.official
                    );
                }
                let (layer, role) = split_layer_role(&map.official)?;
                let load = LoadPolicy::TextOnly.selects_tensor(*scope, &map.official);
                let nbytes = usize::try_from(nbytes)?;
                if load {
                    resident_bytes = resident_bytes
                        .checked_add(nbytes)
                        .context("resident size overflow")?;
                }
                entries.insert(
                    map.official.clone(),
                    TensorEntry {
                        dtype: *dtype,
                        shape: shape.clone(),
                        shard: shard.clone(),
                        bytes: nbytes,
                        load,
                        data_start,
                        data_offsets: [0, nbytes as u64],
                        scope: *scope,
                        layer,
                        role,
                        scale_name: None,
                        quant: Some(tensor.ggml_type),
                        swap_halves: map.swap_halves,
                    },
                );
            }
        }
        ensure!(
            entries.len() == expected.len(),
            "MiniMax-H3 GGUF manifest incomplete: expected {} official tensors, produced {}",
            expected.len(),
            entries.len()
        );
        Ok(TensorManifest {
            entries,
            resident_bytes,
        })
    }
}

/// One official tensor produced by a GGUF tensor.
struct GgufTensorMap {
    official: String,
    /// Row range `[start, end)` of the official `[out, in]` tensor; `None` for the whole tensor.
    range: Option<(u64, u64)>,
    /// The source rows are the two halves of the official tensor in the opposite order (fused gate+up).
    swap_halves: bool,
}

/// GGUF tensors with no official MiniMax-H3 counterpart.
const UNUSED_GGUF_TENSORS: &[&str] = &["rope.inv_freq"];

/// Community GGUF names to official MiniMax-H3 names. The GGUF data is the official row-major flat buffer; a 2-D
/// tensor's declared dims are `[ne0=in, ne1=out]` (or a packed `[64, N]`/`[256, N]` view with the original input
/// dim in `comfy.gguf.orig_shape.<name>`), so no transpose is needed. `blocks.{i}` is a transformer block,
/// `token_refiner.blocks.{i}` a refiner block. The fused `attn.qkv_proj` is `[3*inner, hidden]` with q, k, v
/// contiguous along rows; the fused `mlp.fc1` is `[2*ffn, hidden]` with the two halves in the opposite order to the
/// official `ff.net.0.proj`.
fn map_gguf_tensor(
    spec: &crate::models::minimax_h3::H3Spec,
    name: &str,
) -> Result<Vec<GgufTensorMap>> {
    let width = (spec.heads * spec.head_dim) as u64;
    let mut out = Vec::new();
    if UNUSED_GGUF_TENSORS.contains(&name) {
        return Ok(out);
    }
    for (weight, bias, official) in [
        (
            "video_patch_proj.weight",
            "video_patch_proj.bias",
            "proj_in",
        ),
        (
            "audio_patch_proj.weight",
            "audio_patch_proj.bias",
            "audio_proj_in",
        ),
        (
            "condition_proj.weight",
            "condition_proj.bias",
            "context_embedder",
        ),
        (
            "time_embedder.proj_in.weight",
            "time_embedder.proj_in.bias",
            "time_embedder.linear_1",
        ),
        (
            "time_embedder.proj_out.weight",
            "time_embedder.proj_out.bias",
            "time_embedder.linear_2",
        ),
        (
            "final_layer.video_out.weight",
            "final_layer.video_out.bias",
            "proj_out",
        ),
        (
            "final_layer.audio_out.weight",
            "final_layer.audio_out.bias",
            "audio_proj_out",
        ),
        (
            "final_layer.adaln_proj.linear.weight",
            "final_layer.adaln_proj.linear.bias",
            "norm_out.linear",
        ),
    ] {
        if name == weight {
            out.push(GgufTensorMap {
                official: format!("{official}.weight"),
                range: None,
                swap_halves: false,
            });
            return Ok(out);
        }
        if name == bias {
            out.push(GgufTensorMap {
                official: format!("{official}.bias"),
                range: None,
                swap_halves: false,
            });
            return Ok(out);
        }
    }
    match name {
        "final_layer.norm.weight" => {
            out.push(GgufTensorMap {
                official: "norm_out.norm.weight".into(),
                range: None,
                swap_halves: false,
            });
            return Ok(out);
        }
        "token_refiner.final_norm.weight" => {
            out.push(GgufTensorMap {
                official: "token_refiner.final_norm.weight".into(),
                range: None,
                swap_halves: false,
            });
            return Ok(out);
        }
        _ => {}
    }
    for (prefix, official, layers, adaln) in [
        ("blocks.", "transformer_blocks.", spec.layers, true),
        (
            "token_refiner.blocks.",
            "token_refiner.refiner_blocks.",
            spec.refiner_layers,
            false,
        ),
    ] {
        let Some(rest) = name.strip_prefix(prefix) else {
            continue;
        };
        let (index, suffix) = rest
            .split_once('.')
            .with_context(|| format!("GGUF block tensor {name} has no suffix"))?;
        let index: usize = index
            .parse()
            .with_context(|| format!("GGUF block index in {name}"))?;
        ensure!(
            index < layers,
            "GGUF block index {index} out of range in {name}"
        );
        let block = format!("{official}{index}");
        let mapped = match suffix {
            "attn.qkv_proj.weight" => {
                for (suffix, range) in [
                    ("to_q", (0, width)),
                    ("to_k", (width, 2 * width)),
                    ("to_v", (2 * width, 3 * width)),
                ] {
                    out.push(GgufTensorMap {
                        official: format!("{block}.attn.{suffix}.weight"),
                        range: Some(range),
                        swap_halves: false,
                    });
                }
                return Ok(out);
            }
            "attn.out_proj.weight" => format!("{block}.attn.to_out.0.weight"),
            "mlp.fc1.weight" => {
                out.push(GgufTensorMap {
                    official: format!("{block}.ff.net.0.proj.weight"),
                    range: None,
                    swap_halves: true,
                });
                return Ok(out);
            }
            "mlp.fc2.weight" => format!("{block}.ff.net.2.weight"),
            "norm1.weight" => format!("{block}.norm1.weight"),
            "norm2.weight" => format!("{block}.norm2.weight"),
            "attn.q_norm.weight" => format!("{block}.attn.norm_q.weight"),
            "attn.k_norm.weight" => format!("{block}.attn.norm_k.weight"),
            "adaln_proj.linear.weight" if adaln => {
                format!("{block}.adaln_proj.linear.weight")
            }
            "adaln_proj.linear.bias" if adaln => format!("{block}.adaln_proj.linear.bias"),
            _ => bail!("unknown MiniMax-H3 GGUF tensor {name}"),
        };
        out.push(GgufTensorMap {
            official: mapped,
            range: None,
            swap_halves: false,
        });
        return Ok(out);
    }
    bail!("unknown MiniMax-H3 GGUF tensor {name}")
}

/// `(block_len, block_bytes)` of a supported GGUF type; the block runs along `ne0`.
fn ggml_block(ggml_type: crate::format::gguf::GgmlType) -> Result<(u64, u64)> {
    match ggml_type {
        crate::format::gguf::GgmlType::F32 => Ok((1, 4)),
        crate::format::gguf::GgmlType::F16 | crate::format::gguf::GgmlType::Bf16 => Ok((1, 2)),
        crate::format::gguf::GgmlType::Q4_0 => Ok((32, 18)),
        other => bail!("unsupported MiniMax-H3 GGUF type {other:?}"),
    }
}

#[cfg(test)]
mod tests;
