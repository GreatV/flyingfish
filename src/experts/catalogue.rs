//! Native routed-expert byte ranges from the checkpoint manifest.
use crate::checkpoint::TensorManifest;
use crate::model_spec::{ExpertFormat, ModelSpec};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;
use std::ops::Range;
use std::sync::Arc;

/// Byte range of one native expert slice inside a shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeRange {
    pub shard: Arc<str>,
    pub offset: u64,
    pub len: u64,
}

/// One expert's native slices in one of the published checkpoint layouts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertRange {
    /// Fused BF16 `[E, 2I, H]` gate-up and `[E, H, I]` down slices.
    Bf16 {
        gate_up: NativeRange,
        down: NativeRange,
    },
    /// Three published per-expert BF16 tensors staged into one runtime gate-up/down slot.
    Bf16Separate {
        gate: NativeRange,
        up: NativeRange,
        down: NativeRange,
    },
    /// Per-expert 2-D E4M3 weights with BF16 per-output-channel scales.
    Fp8 {
        gate: NativeRange,
        up: NativeRange,
        down: NativeRange,
        gate_scale: NativeRange,
        up_scale: NativeRange,
        down_scale: NativeRange,
    },
    /// Per-expert 2-D E2M1 weights packed two codes per byte with one E8M0
    /// scale per 32 elements of each row.
    E2m1 {
        gate: NativeRange,
        up: NativeRange,
        down: NativeRange,
        gate_scale: NativeRange,
        up_scale: NativeRange,
        down_scale: NativeRange,
    },
}

/// Byte ranges of the six FP8 slices inside one expert slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fp8Slot {
    pub gate: Range<u64>,
    pub up: Range<u64>,
    pub down: Range<u64>,
    pub gate_scale: Range<u64>,
    pub up_scale: Range<u64>,
    pub down_scale: Range<u64>,
}

/// Byte ranges of the six E2M1 slices inside one expert slot: packed codes
/// `[rows, cols/2]` and per-row-per-32-column E8M0 scales.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct E2m1Slot {
    pub gate: Range<u64>,
    pub up: Range<u64>,
    pub down: Range<u64>,
    pub gate_scale: Range<u64>,
    pub up_scale: Range<u64>,
    pub down_scale: Range<u64>,
}

/// Per-expert native slot layout of the checkpoint format; every subsystem sizes from this.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertLayout {
    Bf16Fused { slot_bytes: u64, gate_up_bytes: u64 },
    Bf16Separate { slot_bytes: u64, matrix_bytes: u64 },
    Fp8W8a16(Fp8Slot),
    Fp8W8a16Block(Fp8Slot, crate::fp8::Fp8BlockScale),
    Fp4E2m1Block(E2m1Slot, crate::fp8::Fp8BlockScale),
}

impl ExpertLayout {
    pub fn new(format: ExpertFormat, geometry: &ExpertGeometry) -> Result<Self> {
        ensure!(
            geometry.layers > 0
                && geometry.experts > 0
                && geometry.hidden > 0
                && geometry.intermediate > 0
                && geometry.top_k > 0
                && geometry.top_k <= geometry.experts,
            "invalid native expert geometry {geometry:?}"
        );
        let intermediate = u64::from(geometry.intermediate);
        let hidden = u64::from(geometry.hidden);
        match format {
            ExpertFormat::Bf16 => {
                let gate_up = 2u64
                    .checked_mul(intermediate)
                    .and_then(|n| n.checked_mul(hidden))
                    .and_then(|n| n.checked_mul(2))
                    .context("gate-up expert slice overflow")?;
                let down = hidden
                    .checked_mul(intermediate)
                    .and_then(|n| n.checked_mul(2))
                    .context("down expert slice overflow")?;
                let slot_bytes = gate_up.checked_add(down).context("expert slot overflow")?;
                ensure!(
                    slot_bytes.is_multiple_of(16) && gate_up.is_multiple_of(16),
                    "native slot alignment: slot_bytes={slot_bytes} gate_up_bytes={gate_up}"
                );
                Ok(Self::Bf16Fused {
                    slot_bytes,
                    gate_up_bytes: gate_up,
                })
            }
            ExpertFormat::Bf16Separate => {
                let matrix = intermediate
                    .checked_mul(hidden)
                    .and_then(|n| n.checked_mul(2))
                    .context("separate BF16 expert matrix overflow")?;
                let slot_bytes = matrix
                    .checked_mul(3)
                    .context("separate BF16 expert slot overflow")?;
                ensure!(
                    slot_bytes.is_multiple_of(16) && matrix.is_multiple_of(16),
                    "separate BF16 slot alignment: slot_bytes={slot_bytes} matrix_bytes={matrix}"
                );
                Ok(Self::Bf16Separate {
                    slot_bytes,
                    matrix_bytes: matrix,
                })
            }
            ExpertFormat::Fp8W8a16 => {
                let weight = intermediate
                    .checked_mul(hidden)
                    .context("FP8 expert weight extent overflow")?;
                let gate = 0..weight;
                let up = weight..weight.checked_mul(2).context("FP8 up extent overflow")?;
                let down = up.end..weight.checked_mul(3).context("FP8 down extent overflow")?;
                let gate_scale = down.end
                    ..down
                        .end
                        .checked_add(
                            intermediate
                                .checked_mul(2)
                                .context("scale extent overflow")?,
                        )
                        .context("FP8 gate scale extent overflow")?;
                let up_scale = gate_scale.end
                    ..gate_scale
                        .end
                        .checked_add(
                            intermediate
                                .checked_mul(2)
                                .context("scale extent overflow")?,
                        )
                        .context("FP8 up scale extent overflow")?;
                let down_scale = up_scale.end
                    ..up_scale
                        .end
                        .checked_add(hidden.checked_mul(2).context("scale extent overflow")?)
                        .context("FP8 down scale extent overflow")?;
                ensure!(
                    weight.is_multiple_of(16) && down_scale.end.is_multiple_of(16),
                    "FP8 slot alignment: weight={weight} slot_bytes={}",
                    down_scale.end
                );
                Ok(Self::Fp8W8a16(Fp8Slot {
                    gate,
                    up,
                    down,
                    gate_scale,
                    up_scale,
                    down_scale,
                }))
            }
            ExpertFormat::Fp8W8a16Block { block, scale_dtype } => {
                let block_scale = crate::fp8::Fp8BlockScale::new(block, scale_dtype)?;
                let weight = intermediate
                    .checked_mul(hidden)
                    .context("FP8 expert weight extent overflow")?;
                let gate = 0..weight;
                let up = weight..weight.checked_mul(2).context("FP8 up extent overflow")?;
                let down = up.end..weight.checked_mul(3).context("FP8 down extent overflow")?;
                let scale_bytes =
                    block_scale.scale_bytes(intermediate as u32, hidden as u32)? as u64;
                let down_scale_bytes =
                    block_scale.scale_bytes(hidden as u32, intermediate as u32)? as u64;
                let gate_scale = down.end
                    ..down
                        .end
                        .checked_add(scale_bytes)
                        .context("FP8 gate scale extent overflow")?;
                let up_scale = gate_scale.end
                    ..gate_scale
                        .end
                        .checked_add(scale_bytes)
                        .context("FP8 up scale extent overflow")?;
                let down_scale = up_scale.end
                    ..up_scale
                        .end
                        .checked_add(down_scale_bytes)
                        .context("FP8 down scale extent overflow")?;
                ensure!(
                    weight.is_multiple_of(16) && down_scale.end.is_multiple_of(16),
                    "FP8 block slot alignment: weight={weight} slot_bytes={}",
                    down_scale.end
                );
                Ok(Self::Fp8W8a16Block(
                    Fp8Slot {
                        gate,
                        up,
                        down,
                        gate_scale,
                        up_scale,
                        down_scale,
                    },
                    block_scale,
                ))
            }
            ExpertFormat::Fp4E2m1Block { block, scale_dtype } => {
                ensure!(
                    block == [1, 32] && scale_dtype == safetensors::Dtype::F8_E8M0,
                    "E2M1 expert layout requires the published per-row-per-32-column E8M0 scales, got block {block:?} dtype {scale_dtype:?}"
                );
                ensure!(
                    hidden.is_multiple_of(2) && intermediate.is_multiple_of(2),
                    "E2M1 expert layout requires even hidden={hidden} and intermediate={intermediate}"
                );
                let block_scale = crate::fp8::Fp8BlockScale::new(block, scale_dtype)?;
                let gate_scale_bytes =
                    u64::try_from(block_scale.scale_bytes(intermediate as u32, hidden as u32)?)?;
                let up_scale_bytes = gate_scale_bytes;
                let down_scale_bytes =
                    u64::try_from(block_scale.scale_bytes(hidden as u32, intermediate as u32)?)?;
                let gate_bytes = intermediate
                    .checked_mul(hidden / 2)
                    .context("E2M1 gate code extent overflow")?;
                let up_bytes = gate_bytes;
                let down_bytes = hidden
                    .checked_mul(intermediate / 2)
                    .context("E2M1 down code extent overflow")?;
                let next = |start: u64, bytes: u64, what: &str| {
                    start
                        .checked_add(bytes)
                        .with_context(|| format!("E2M1 slot {what} extent overflow"))
                };
                let gate = 0..gate_bytes;
                let up = gate.end..next(gate.end, up_bytes, "up codes")?;
                let down = up.end..next(up.end, down_bytes, "down codes")?;
                let gate_scale = down.end..next(down.end, gate_scale_bytes, "gate scales")?;
                let up_scale = gate_scale.end..next(gate_scale.end, up_scale_bytes, "up scales")?;
                let down_scale = up_scale.end..next(up_scale.end, down_scale_bytes, "down scales")?;
                ensure!(
                    gate_bytes.is_multiple_of(16) && down_scale.end.is_multiple_of(16),
                    "E2M1 slot alignment: gate_bytes={gate_bytes} slot_bytes={}",
                    down_scale.end
                );
                Ok(Self::Fp4E2m1Block(
                    E2m1Slot {
                        gate,
                        up,
                        down,
                        gate_scale,
                        up_scale,
                        down_scale,
                    },
                    block_scale,
                ))
            }
        }
    }

    pub fn slot_bytes(&self) -> u64 {
        match self {
            Self::Bf16Fused { slot_bytes, .. } => *slot_bytes,
            Self::Bf16Separate { slot_bytes, .. } => *slot_bytes,
            Self::Fp8W8a16(slot) => slot.down_scale.end,
            Self::Fp8W8a16Block(slot, _) => slot.down_scale.end,
            Self::Fp4E2m1Block(slot, _) => slot.down_scale.end,
        }
    }

    pub fn projection_bytes(&self) -> (u64, u64) {
        match self {
            Self::Bf16Fused {
                slot_bytes,
                gate_up_bytes,
            } => (*gate_up_bytes, *slot_bytes - *gate_up_bytes),
            Self::Bf16Separate { matrix_bytes, .. } => (*matrix_bytes * 2, *matrix_bytes),
            Self::Fp8W8a16(slot) | Self::Fp8W8a16Block(slot, _) => (
                (slot.gate.end - slot.gate.start)
                    + (slot.up.end - slot.up.start)
                    + (slot.gate_scale.end - slot.gate_scale.start)
                    + (slot.up_scale.end - slot.up_scale.start),
                (slot.down.end - slot.down.start) + (slot.down_scale.end - slot.down_scale.start),
            ),
            Self::Fp4E2m1Block(slot, _) => (
                slot.gate.end - slot.gate.start + slot.up.end - slot.up.start + slot.gate_scale.end
                    - slot.gate_scale.start
                    + slot.up_scale.end
                    - slot.up_scale.start,
                slot.down.end - slot.down.start + slot.down_scale.end - slot.down_scale.start,
            ),
        }
    }

    pub fn down_offset(&self) -> u64 {
        match self {
            Self::Bf16Fused { gate_up_bytes, .. } => *gate_up_bytes,
            Self::Bf16Separate { matrix_bytes, .. } => matrix_bytes * 2,
            Self::Fp8W8a16(_) | Self::Fp8W8a16Block(..) => 0,
            Self::Fp4E2m1Block(slot, _) => slot.down.start,
        }
    }

    pub fn fp8_slot(&self) -> Option<&Fp8Slot> {
        match self {
            Self::Bf16Fused { .. } => None,
            Self::Bf16Separate { .. } => None,
            Self::Fp8W8a16(slot) => Some(slot),
            Self::Fp8W8a16Block(slot, _) => Some(slot),
            Self::Fp4E2m1Block(..) => None,
        }
    }
}

/// Routed-expert geometry of the text tower.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExpertGeometry {
    pub layers: u32,
    pub first_layer: u32,
    pub experts: u32,
    pub hidden: u32,
    pub intermediate: u32,
    pub top_k: u32,
}

impl ExpertGeometry {
    pub fn from_model(model: &ModelSpec) -> Result<Self> {
        let moe = model.moe.as_ref().context("model has no routed experts")?;
        let moe_layers = model
            .layers
            .iter()
            .filter(|layer| layer.ffn == crate::model_spec::FfnKind::Moe)
            .count();
        let layers = u32::try_from(moe_layers).context("MoE layer count exceeds u32")?;
        ensure!(
            layers > 0 && moe.experts > 0 && moe.experts_per_tok > 0,
            "expert geometry has a zero extent"
        );
        ensure!(
            moe.experts_per_tok <= moe.experts,
            "top_k {} exceeds the {} experts",
            moe.experts_per_tok,
            moe.experts
        );
        ensure!(
            model.hidden > 0 && moe.expert_intermediate > 0,
            "expert geometry has a zero dimension"
        );
        let first_index = model
            .layers
            .iter()
            .position(|layer| layer.ffn == crate::model_spec::FfnKind::Moe)
            .context("model has no routed experts")?;
        let end_index = first_index + moe_layers;
        ensure!(
            model.layers[first_index..end_index]
                .iter()
                .all(|layer| layer.ffn == crate::model_spec::FfnKind::Moe),
            "MoE layers must form a contiguous range starting at layer {first_index}"
        );
        Ok(Self {
            layers,
            first_layer: u32::try_from(first_index).context("MoE first layer exceeds u32")?,
            experts: moe.experts,
            hidden: model.hidden,
            intermediate: moe.expert_intermediate,
            top_k: moe.experts_per_tok,
        })
    }
}

/// Native ranges of every routable expert, flattened `layer * experts + expert`.
#[derive(Debug)]
pub struct ExpertCatalogue {
    geometry: ExpertGeometry,
    layout: ExpertLayout,
    ranges: Vec<ExpertRange>,
}

fn intern_shard<'a>(shards: &mut HashMap<&'a str, Arc<str>>, shard: &'a str) -> Arc<str> {
    if let Some(existing) = shards.get(shard) {
        return Arc::clone(existing);
    }
    let arc: Arc<str> = Arc::from(shard);
    shards.insert(shard, Arc::clone(&arc));
    arc
}

fn lookup_entry<'a>(
    manifest: &'a TensorManifest,
    name: &str,
    scope: crate::checkpoint::TensorScope,
) -> Result<&'a crate::checkpoint::TensorEntry> {
    let entry = manifest
        .entries
        .get(name)
        .with_context(|| format!("expert tensor missing: {name}"))?;
    ensure!(
        entry.scope == scope,
        "expert tensor {name} has scope {:?}, expected {scope:?}",
        entry.scope
    );
    Ok(entry)
}

fn slice_ranges<'a>(
    entry: &'a crate::checkpoint::TensorEntry,
    experts: u32,
    shape: &[usize],
    slice_bytes: u64,
    shards: &mut HashMap<&'a str, Arc<str>>,
) -> Result<Vec<NativeRange>> {
    ensure!(
        entry.dtype == safetensors::Dtype::BF16,
        "expert tensor {} is {:?}, expected BF16",
        entry.role,
        entry.dtype
    );
    ensure!(
        entry.shape == shape,
        "expert tensor {} has shape {:?}, expected {shape:?}",
        entry.role,
        entry.shape
    );
    let tensor_len = entry.data_offsets[1]
        .checked_sub(entry.data_offsets[0])
        .context("expert tensor offset underflow")?;
    let expected = u64::from(experts)
        .checked_mul(slice_bytes)
        .context("expert slice extent overflow")?;
    ensure!(
        tensor_len == expected,
        "expert tensor {} holds {tensor_len} bytes, expected {expected}",
        entry.role
    );
    let start = entry
        .data_start
        .checked_add(entry.data_offsets[0])
        .context("expert tensor start overflow")?;
    let tensor_end = entry
        .data_start
        .checked_add(entry.data_offsets[1])
        .context("expert tensor end overflow")?;
    let shard = intern_shard(shards, entry.shard.as_str());
    let mut ranges = Vec::with_capacity(experts as usize);
    for expert in 0..experts {
        let offset = u64::from(expert)
            .checked_mul(slice_bytes)
            .and_then(|n| n.checked_add(start))
            .context("expert slice offset overflow")?;
        let end = offset
            .checked_add(slice_bytes)
            .context("expert slice end overflow")?;
        ensure!(
            end <= tensor_end,
            "expert {expert} of {} exceeds the tensor",
            entry.role
        );
        ranges.push(NativeRange {
            shard: Arc::clone(&shard),
            offset,
            len: slice_bytes,
        });
    }
    ensure!(
        ranges
            .last()
            .is_some_and(|range| range.offset.checked_add(range.len) == Some(tensor_end)),
        "expert slices of {} do not end at the tensor end",
        entry.role
    );
    Ok(ranges)
}

/// One whole per-expert tensor as a native range, validated against its manifest dtype and shape.
fn native_entry<'a>(
    entry: &'a crate::checkpoint::TensorEntry,
    dtype: safetensors::Dtype,
    shape: &[usize],
    shards: &mut HashMap<&'a str, Arc<str>>,
) -> Result<NativeRange> {
    ensure!(
        entry.dtype == dtype,
        "expert tensor {} is {:?}, expected {dtype:?}",
        entry.role,
        entry.dtype
    );
    ensure!(
        entry.shape == shape,
        "expert tensor {} has shape {:?}, expected {shape:?}",
        entry.role,
        entry.shape
    );
    let len = entry.data_offsets[1]
        .checked_sub(entry.data_offsets[0])
        .context("expert tensor offset underflow")?;
    let elements = shape
        .iter()
        .try_fold(1u64, |n, &dim| n.checked_mul(dim as u64))
        .context("expert tensor extent overflow")?;
    let expected = elements
        .checked_mul(match dtype {
            safetensors::Dtype::BF16 => 2,
            safetensors::Dtype::F32 => 4,
            safetensors::Dtype::F8_E4M3 | safetensors::Dtype::F8_E8M0 | safetensors::Dtype::I8 => 1,
            other => anyhow::bail!("unsupported expert scale dtype {other:?}"),
        })
        .context("expert tensor byte extent overflow")?;
    ensure!(
        len == expected,
        "expert tensor {} holds {len} bytes, expected {expected}",
        entry.role
    );
    let offset = entry
        .data_start
        .checked_add(entry.data_offsets[0])
        .context("expert tensor start overflow")?;
    let end = offset
        .checked_add(len)
        .context("expert tensor end overflow")?;
    let tensor_end = entry
        .data_start
        .checked_add(entry.data_offsets[1])
        .context("expert tensor end overflow")?;
    ensure!(
        end == tensor_end,
        "expert tensor {} end {end} disagrees with manifest end {tensor_end}",
        entry.role
    );
    Ok(NativeRange {
        shard: intern_shard(shards, entry.shard.as_str()),
        offset,
        len,
    })
}

impl ExpertCatalogue {
    pub fn from_manifest(
        manifest: &TensorManifest,
        geometry: ExpertGeometry,
        format: ExpertFormat,
    ) -> Result<Self> {
        Self::from_scope(
            manifest,
            geometry,
            format,
            crate::checkpoint::TensorScope::Text,
        )
    }

    pub fn from_draft_manifest(manifest: &TensorManifest, target: &ModelSpec) -> Result<Self> {
        let ds = target
            .deepseek_v41
            .as_ref()
            .context("staged expert geometry missing")?;
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: ds.nextn_layers,
            experts: ds.dspark_experts,
            top_k: ds.dspark_experts_per_tok,
            ..ExpertGeometry::from_model(target)?
        };
        let format = target
            .expert_format
            .context("staged native expert format missing")?;
        ensure!(
            matches!(format, ExpertFormat::Fp4E2m1Block { .. }),
            "staged expert catalogue requires native E2M1"
        );
        Self::from_scope(
            manifest,
            geometry,
            format,
            crate::checkpoint::TensorScope::Mtp,
        )
    }

    fn from_scope(
        manifest: &TensorManifest,
        geometry: ExpertGeometry,
        format: ExpertFormat,
        scope: crate::checkpoint::TensorScope,
    ) -> Result<Self> {
        let layout = ExpertLayout::new(format, &geometry)?;
        let end_layer = geometry
            .first_layer
            .checked_add(geometry.layers)
            .context("expert checkpoint layer overflow")?;
        let total_experts = (geometry.layers as usize)
            .checked_mul(geometry.experts as usize)
            .context("expert catalogue count overflow")?;
        let first = manifest
            .entries
            .iter()
            .find_map(|(name, entry)| {
                (entry.scope == scope
                    && (name.contains(".mlp.experts.") || name.contains(".ffn.experts.")))
                .then_some(name.as_str())
            })
            .context("manifest has no routed expert tensors")?;
        let layer_prefix: &str = if scope == crate::checkpoint::TensorScope::Mtp {
            ensure!(
                first.starts_with("mtp."),
                "invalid staged expert namespace {first}"
            );
            "mtp."
        } else if let Some((prefix, _)) = first.split_once(".layers.") {
            match prefix {
                "model" => "model.layers.",
                "model.language_model" => "model.language_model.layers.",
                _ => anyhow::bail!("unsupported expert namespace {prefix}"),
            }
        } else {
            ensure!(
                first.starts_with("layers."),
                "invalid routed-expert layer name {first}"
            );
            "layers."
        };
        let mut seen = vec![false; geometry.layers as usize];
        let mut seen_count = 0usize;
        let mut layer_mismatch = false;
        let mut routed_count = 0usize;
        for (name, entry) in &manifest.entries {
            if entry.scope != scope
                || !(name.contains(".mlp.experts.") || name.contains(".ffn.experts."))
            {
                continue;
            }
            routed_count += 1;
            let layer_str = name
                .strip_prefix(layer_prefix)
                .and_then(|suffix| suffix.split('.').next())
                .with_context(|| format!("invalid routed-expert layer name {name}"))?;
            let layer_id = layer_str
                .parse::<u32>()
                .with_context(|| format!("routed-expert layer index overflow in {name}"))?;
            if layer_id >= geometry.first_layer && layer_id < end_layer {
                let slot = &mut seen[(layer_id - geometry.first_layer) as usize];
                if !*slot {
                    *slot = true;
                    seen_count += 1;
                }
            } else {
                layer_mismatch = true;
            }
        }
        if layer_mismatch || seen_count != geometry.layers as usize {
            let mut layer_ids = BTreeSet::new();
            for (name, entry) in &manifest.entries {
                if entry.scope == scope
                    && (name.contains(".mlp.experts.") || name.contains(".ffn.experts."))
                    && let Some(layer_id) = name
                        .strip_prefix(layer_prefix)
                        .and_then(|suffix| suffix.split('.').next())
                        .and_then(|s| s.parse::<u32>().ok())
                {
                    layer_ids.insert(layer_id);
                }
            }
            let expected_ids = (geometry.first_layer..end_layer).collect::<BTreeSet<_>>();
            anyhow::bail!("routed layer IDs {layer_ids:?} differ from geometry {expected_ids:?}");
        }
        let mut shards: HashMap<&str, Arc<str>> = HashMap::new();
        let mut name_buf = String::with_capacity(96);
        let mut ranges = Vec::with_capacity(total_experts);
        for layer in 0..geometry.layers {
            let checkpoint_layer = geometry.first_layer + layer;
            match layout {
                ExpertLayout::Bf16Fused { gate_up_bytes, .. } => {
                    let gate_shape = [
                        geometry.experts as usize,
                        2 * geometry.intermediate as usize,
                        geometry.hidden as usize,
                    ];
                    let down_shape = [
                        geometry.experts as usize,
                        geometry.hidden as usize,
                        geometry.intermediate as usize,
                    ];
                    name_buf.clear();
                    let _ = write!(
                        name_buf,
                        "{layer_prefix}{checkpoint_layer}.mlp.experts.gate_up_proj"
                    );
                    let gate = lookup_entry(manifest, &name_buf, scope)?;
                    name_buf.clear();
                    let _ = write!(
                        name_buf,
                        "{layer_prefix}{checkpoint_layer}.mlp.experts.down_proj"
                    );
                    let down = lookup_entry(manifest, &name_buf, scope)?;
                    let gate_ranges = slice_ranges(
                        gate,
                        geometry.experts,
                        &gate_shape,
                        gate_up_bytes,
                        &mut shards,
                    )?;
                    let down_ranges = slice_ranges(
                        down,
                        geometry.experts,
                        &down_shape,
                        layout.slot_bytes() - gate_up_bytes,
                        &mut shards,
                    )?;
                    ranges.extend(
                        gate_ranges
                            .into_iter()
                            .zip(down_ranges)
                            .map(|(gate_up, down)| ExpertRange::Bf16 { gate_up, down }),
                    );
                }
                ExpertLayout::Bf16Separate { .. } => {
                    let hidden = geometry.hidden as usize;
                    let intermediate = geometry.intermediate as usize;
                    for expert in 0..geometry.experts {
                        let mut weight = |role: &str, shape: &[usize]| {
                            name_buf.clear();
                            let _ = write!(
                                name_buf,
                                "{layer_prefix}{checkpoint_layer}.mlp.experts.{expert}.{role}"
                            );
                            let entry = lookup_entry(manifest, &name_buf, scope)?;
                            native_entry(entry, safetensors::Dtype::BF16, shape, &mut shards)
                                .with_context(|| format!("separate BF16 expert tensor {name_buf}"))
                        };
                        ranges.push(ExpertRange::Bf16Separate {
                            gate: weight("gate_proj.weight", &[intermediate, hidden])?,
                            up: weight("up_proj.weight", &[intermediate, hidden])?,
                            down: weight("down_proj.weight", &[hidden, intermediate])?,
                        });
                    }
                }
                ExpertLayout::Fp8W8a16(_) | ExpertLayout::Fp8W8a16Block(..) => {
                    let block_scale = match layout {
                        ExpertLayout::Fp8W8a16(_) => None,
                        ExpertLayout::Fp8W8a16Block(_, block_scale) => Some(block_scale),
                        _ => unreachable!(),
                    };
                    let scale_suffix = if block_scale.is_some() {
                        "weight_scale_inv"
                    } else {
                        "weight_scale"
                    };
                    let scale_dtype = block_scale.map_or(safetensors::Dtype::BF16, |d| d.dtype());
                    let hidden = geometry.hidden as usize;
                    let intermediate = geometry.intermediate as usize;
                    let gate_scale_shape = block_scale.map_or([intermediate, 1], |d| {
                        d.scale_shape(intermediate as u32, hidden as u32)
                    });
                    let down_scale_shape = block_scale.map_or([hidden, 1], |d| {
                        d.scale_shape(hidden as u32, intermediate as u32)
                    });
                    for expert in 0..geometry.experts {
                        let mut fetch = |role_prefix: &str,
                                         role_suffix: &str,
                                         dtype: safetensors::Dtype,
                                         shape: &[usize]| {
                            name_buf.clear();
                            let _ = write!(
                                name_buf,
                                "{layer_prefix}{checkpoint_layer}.mlp.experts.{expert}.{role_prefix}.{role_suffix}"
                            );
                            let entry = lookup_entry(manifest, &name_buf, scope)?;
                            native_entry(entry, dtype, shape, &mut shards)
                        };
                        ranges.push(ExpertRange::Fp8 {
                            gate: fetch(
                                "gate_proj",
                                "weight",
                                safetensors::Dtype::F8_E4M3,
                                &[intermediate, hidden],
                            )?,
                            up: fetch(
                                "up_proj",
                                "weight",
                                safetensors::Dtype::F8_E4M3,
                                &[intermediate, hidden],
                            )?,
                            down: fetch(
                                "down_proj",
                                "weight",
                                safetensors::Dtype::F8_E4M3,
                                &[hidden, intermediate],
                            )?,
                            gate_scale: fetch(
                                "gate_proj",
                                scale_suffix,
                                scale_dtype,
                                &gate_scale_shape,
                            )?,
                            up_scale: fetch(
                                "up_proj",
                                scale_suffix,
                                scale_dtype,
                                &gate_scale_shape,
                            )?,
                            down_scale: fetch(
                                "down_proj",
                                scale_suffix,
                                scale_dtype,
                                &down_scale_shape,
                            )?,
                        });
                    }
                }
                ExpertLayout::Fp4E2m1Block(_, block_scale) => {
                    let hidden = geometry.hidden as usize;
                    let intermediate = geometry.intermediate as usize;
                    let scale_dtype = block_scale.dtype();
                    let w1_scale_shape =
                        block_scale.scale_shape(intermediate as u32, hidden as u32);
                    let w2_scale_shape =
                        block_scale.scale_shape(hidden as u32, intermediate as u32);
                    for expert in 0..geometry.experts {
                        let mut native =
                            |role_prefix: &str,
                             role_suffix: &str,
                             dtype: safetensors::Dtype,
                             shape: &[usize]| {
                                name_buf.clear();
                                let _ = write!(
                                    name_buf,
                                    "{layer_prefix}{checkpoint_layer}.ffn.experts.{expert}.{role_prefix}.{role_suffix}"
                                );
                                let entry = lookup_entry(manifest, &name_buf, scope)?;
                                native_entry(entry, dtype, shape, &mut shards)
                                    .with_context(|| format!("E2M1 expert tensor {name_buf}"))
                            };
                        ranges.push(ExpertRange::E2m1 {
                            gate: native(
                                "w1",
                                "weight",
                                safetensors::Dtype::I8,
                                &[intermediate, hidden / 2],
                            )?,
                            up: native(
                                "w3",
                                "weight",
                                safetensors::Dtype::I8,
                                &[intermediate, hidden / 2],
                            )?,
                            down: native(
                                "w2",
                                "weight",
                                safetensors::Dtype::I8,
                                &[hidden, intermediate / 2],
                            )?,
                            gate_scale: native("w1", "scale", scale_dtype, &w1_scale_shape)?,
                            up_scale: native("w3", "scale", scale_dtype, &w1_scale_shape)?,
                            down_scale: native("w2", "scale", scale_dtype, &w2_scale_shape)?,
                        });
                    }
                }
            }
        }
        let expected_tensors = match layout {
            ExpertLayout::Bf16Fused { .. } => (geometry.layers as usize)
                .checked_mul(2)
                .context("expected routed tensor count overflow")?,
            ExpertLayout::Bf16Separate { .. } => total_experts
                .checked_mul(3)
                .context("expected routed tensor count overflow")?,
            ExpertLayout::Fp8W8a16(_)
            | ExpertLayout::Fp8W8a16Block(..)
            | ExpertLayout::Fp4E2m1Block(..) => total_experts
                .checked_mul(6)
                .context("expected routed tensor count overflow")?,
        };
        ensure!(
            routed_count == expected_tensors,
            "manifest has {routed_count} routed expert tensors in scope {scope:?}, expected {expected_tensors}"
        );
        Ok(Self {
            geometry,
            layout,
            ranges,
        })
    }

    pub fn geometry(&self) -> ExpertGeometry {
        self.geometry
    }

    pub fn layout(&self) -> &ExpertLayout {
        &self.layout
    }

    pub fn slot_bytes(&self) -> u64 {
        self.layout.slot_bytes()
    }

    pub fn range(&self, layer: u32, expert: u32) -> Result<&ExpertRange> {
        ensure!(
            layer < self.geometry.layers,
            "expert layer {layer} outside {}",
            self.geometry.layers
        );
        ensure!(
            expert < self.geometry.experts,
            "expert {expert} outside {}",
            self.geometry.experts
        );
        Ok(&self.ranges[layer as usize * self.geometry.experts as usize + expert as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{TensorEntry, TensorManifest};
    use anyhow::bail;
    use std::collections::BTreeMap;

    fn entry(role: &str, shape: Vec<usize>, shard: &str, start: u64, len: u64) -> TensorEntry {
        TensorEntry {
            dtype: safetensors::Dtype::BF16,
            shape,
            shard: shard.into(),
            bytes: len as usize,
            load: true,
            data_start: 64,
            data_offsets: [start, start + len],
            scope: crate::checkpoint::TensorScope::Text,
            layer: None,
            role: role.into(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        }
    }

    fn typed(
        role: &str,
        dtype: safetensors::Dtype,
        shape: Vec<usize>,
        shard: &str,
        start: u64,
        len: u64,
    ) -> TensorEntry {
        TensorEntry {
            dtype,
            ..entry(role, shape, shard, start, len)
        }
    }

    fn geometry() -> ExpertGeometry {
        ExpertGeometry {
            first_layer: 0,
            layers: 2,
            experts: 4,
            hidden: 8,
            intermediate: 4,
            top_k: 2,
        }
    }

    fn manifest() -> TensorManifest {
        let gate = (4 * 8 * 8 * 2) as u64;
        let down = (4 * 8 * 4 * 2) as u64;
        let mut entries = BTreeMap::new();
        for layer in 0..2u32 {
            let gate_start = u64::from(layer) * (gate + down);
            entries.insert(
                format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj"),
                entry(
                    "mlp.experts.gate_up_proj",
                    vec![4, 8, 8],
                    "shard-0.safetensors",
                    gate_start,
                    gate,
                ),
            );
            entries.insert(
                format!("model.language_model.layers.{layer}.mlp.experts.down_proj"),
                entry(
                    "mlp.experts.down_proj",
                    vec![4, 8, 4],
                    "shard-0.safetensors",
                    gate_start + gate,
                    down,
                ),
            );
        }
        TensorManifest {
            entries,
            resident_bytes: 0,
        }
    }

    /// FP8 manifest: per-expert 2-D weights and BF16 scales with distinct offsets per role.
    fn fp8_manifest() -> TensorManifest {
        let hidden = 8u64;
        let intermediate = 4u64;
        let mut entries = BTreeMap::new();
        let mut next = 0u64;
        for layer in 0..2u32 {
            for expert in 0..4u32 {
                let name = |role: &str| {
                    format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{role}")
                };
                for (role, rows, cols, dtype) in [
                    (
                        "gate_proj.weight",
                        intermediate,
                        hidden,
                        safetensors::Dtype::F8_E4M3,
                    ),
                    (
                        "up_proj.weight",
                        intermediate,
                        hidden,
                        safetensors::Dtype::F8_E4M3,
                    ),
                    (
                        "down_proj.weight",
                        hidden,
                        intermediate,
                        safetensors::Dtype::F8_E4M3,
                    ),
                ] {
                    let len = rows * cols;
                    entries.insert(
                        name(role),
                        typed(
                            role,
                            dtype,
                            vec![rows as usize, cols as usize],
                            "fp8-0.safetensors",
                            next,
                            len,
                        ),
                    );
                    next += len;
                }
                for (role, rows) in [
                    ("gate_proj.weight_scale", intermediate),
                    ("up_proj.weight_scale", intermediate),
                    ("down_proj.weight_scale", hidden),
                ] {
                    let len = rows * 2;
                    entries.insert(
                        name(role),
                        typed(
                            role,
                            safetensors::Dtype::BF16,
                            vec![rows as usize, 1],
                            "fp8-0.safetensors",
                            next,
                            len,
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
        for bad in [
            ExpertGeometry {
                first_layer: 0,
                layers: 0,
                ..geometry()
            },
            ExpertGeometry {
                experts: 0,
                ..geometry()
            },
            ExpertGeometry {
                hidden: 0,
                ..geometry()
            },
            ExpertGeometry {
                intermediate: 0,
                ..geometry()
            },
            ExpertGeometry {
                top_k: 0,
                ..geometry()
            },
        ] {
            for format in [ExpertFormat::Bf16, ExpertFormat::Fp8W8a16] {
                assert!(ExpertLayout::new(format, &bad).is_err(), "{bad:?}");
            }
        }
        let catalogue =
            ExpertCatalogue::from_manifest(&manifest(), geometry(), ExpertFormat::Bf16)?;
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
        assert_eq!(catalogue.geometry(), geometry());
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
        for layer in 0..2 {
            for expert in 0..4 {
                assert_eq!(plain.range(layer, expert)?, catalogue.range(layer, expert)?);
            }
        }
        let (name, entry) = text.entries.pop_first().unwrap();
        text.entries
            .insert(name.replace("model.", "model.language_model."), entry);
        assert!(ExpertCatalogue::from_manifest(&text, geometry(), ExpertFormat::Bf16).is_err());
        Ok(())
    }

    fn block_manifest() -> TensorManifest {
        let mut entries = BTreeMap::new();
        for (name, mut entry) in fp8_manifest().entries {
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
        let mut bad = block_manifest();
        let name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv";
        bad.entries.get_mut(name).unwrap().dtype = safetensors::Dtype::BF16;
        let error = ExpertCatalogue::from_manifest(
            &bad,
            square_geometry,
            ExpertFormat::Fp8W8a16Block {
                block: [128, 128],
                scale_dtype: safetensors::Dtype::F32,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("expected F32"), "{error}");
        Ok(())
    }

    #[test]
    fn fp8_ranges_use_the_per_expert_layout() -> Result<()> {
        let catalogue =
            ExpertCatalogue::from_manifest(&fp8_manifest(), geometry(), ExpertFormat::Fp8W8a16)?;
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

    /// E2M1 manifest: the audited DeepSeek-V4.1 names `layers.{l}.ffn.experts.
    /// {e}.w{1,3}.{weight,scale}` with packed `[rows, cols/2]` I8 codes and
    /// `[rows, cols/32]` E8M0 scales, in emit order.
    fn e2m1_manifest() -> TensorManifest {
        let mut entries = BTreeMap::new();
        let mut next = 0u64;
        for layer in 0..2u32 {
            for expert in 0..4u32 {
                let name = |role: &str| format!("layers.{layer}.ffn.experts.{expert}.{role}");
                for (role, rows, cols, dtype) in [
                    ("w1.weight", 4usize, 4usize, safetensors::Dtype::I8),
                    ("w3.weight", 4, 4, safetensors::Dtype::I8),
                    ("w2.weight", 8, 2, safetensors::Dtype::I8),
                    ("w1.scale", 4, 1, safetensors::Dtype::F8_E8M0),
                    ("w3.scale", 4, 1, safetensors::Dtype::F8_E8M0),
                    ("w2.scale", 8, 1, safetensors::Dtype::F8_E8M0),
                ] {
                    let len = (rows * cols) as u64;
                    entries.insert(
                        name(role),
                        typed(
                            role,
                            dtype,
                            vec![rows, cols],
                            "e2m1-0.safetensors",
                            next,
                            len,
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
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 2,
            experts: 4,
            hidden: 8,
            intermediate: 4,
            top_k: 2,
        };
        let format = ExpertFormat::Fp4E2m1Block {
            block: [1, 32],
            scale_dtype: safetensors::Dtype::F8_E8M0,
        };
        let catalogue = ExpertCatalogue::from_manifest(&e2m1_manifest(), geometry, format)?;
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
        let mut wrong_dtype = e2m1_manifest();
        wrong_dtype
            .entries
            .get_mut("layers.0.ffn.experts.0.w1.weight")
            .unwrap()
            .dtype = safetensors::Dtype::BF16;
        let error = ExpertCatalogue::from_manifest(&wrong_dtype, geometry, format).unwrap_err();
        assert!(format!("{error:#}").contains("expected I8"), "{error}");
        let mut missing = e2m1_manifest();
        missing.entries.remove("layers.1.ffn.experts.3.w2.scale");
        let error = ExpertCatalogue::from_manifest(&missing, geometry, format).unwrap_err();
        assert!(format!("{error:#}").contains("w2.scale"), "{error}");
        let wrong_block = ExpertFormat::Fp4E2m1Block {
            block: [32, 32],
            scale_dtype: safetensors::Dtype::F8_E8M0,
        };
        let error =
            ExpertCatalogue::from_manifest(&e2m1_manifest(), geometry, wrong_block).unwrap_err();
        assert!(format!("{error:#}").contains("E8M0"), "{error}");
        let mut combined = e2m1_manifest();
        let staged = combined
            .entries
            .iter()
            .map(|(name, entry)| {
                let mut entry = entry.clone();
                entry.scope = crate::checkpoint::TensorScope::Mtp;
                entry.data_start += 10_000;
                (name.replacen("layers.", "mtp.", 1), entry)
            })
            .collect::<Vec<_>>();
        combined.entries.extend(staged);
        let staged = ExpertCatalogue::from_scope(
            &combined,
            geometry,
            format,
            crate::checkpoint::TensorScope::Mtp,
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
    fn manifest_mismatches_name_the_tensor() -> Result<()> {
        let mut bad = manifest();
        let name = "model.language_model.layers.1.mlp.experts.down_proj";
        bad.entries.get_mut(name).unwrap().shape = vec![4, 4, 8];
        let error =
            ExpertCatalogue::from_manifest(&bad, geometry(), ExpertFormat::Bf16).unwrap_err();
        assert!(
            format!("{error:#}").contains("mlp.experts.down_proj"),
            "{error}"
        );
        let mut bad = manifest();
        bad.entries
            .remove("model.language_model.layers.0.mlp.experts.gate_up_proj");
        let error =
            ExpertCatalogue::from_manifest(&bad, geometry(), ExpertFormat::Bf16).unwrap_err();
        assert!(format!("{error:#}").contains("gate_up_proj"), "{error}");
        let mut bad = manifest();
        let name = "model.language_model.layers.0.mlp.experts.gate_up_proj";
        bad.entries.get_mut(name).unwrap().dtype = safetensors::Dtype::F32;
        let error =
            ExpertCatalogue::from_manifest(&bad, geometry(), ExpertFormat::Bf16).unwrap_err();
        assert!(format!("{error:#}").contains("expected BF16"), "{error}");
        let mut bad = fp8_manifest();
        let name = "model.language_model.layers.0.mlp.experts.2.gate_proj.weight_scale";
        bad.entries.get_mut(name).unwrap().dtype = safetensors::Dtype::F32;
        let error =
            ExpertCatalogue::from_manifest(&bad, geometry(), ExpertFormat::Fp8W8a16).unwrap_err();
        assert!(format!("{error:#}").contains("weight_scale"), "{error}");
        let mut bad = fp8_manifest();
        bad.entries
            .remove("model.language_model.layers.1.mlp.experts.3.down_proj.weight");
        let error =
            ExpertCatalogue::from_manifest(&bad, geometry(), ExpertFormat::Fp8W8a16).unwrap_err();
        assert!(format!("{error:#}").contains("down_proj.weight"), "{error}");
        let mut bad = manifest();
        bad.entries
            .remove("model.language_model.layers.0.mlp.experts.gate_up_proj");
        let error =
            ExpertCatalogue::from_manifest(&bad, geometry(), ExpertFormat::Fp8W8a16).unwrap_err();
        assert!(format!("{error:#}").contains("gate_proj.weight"), "{error}");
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

        let mut bare_fp8 = fp8_manifest();
        bare_fp8.entries = bare_fp8
            .entries
            .into_iter()
            .map(|(name, entry)| (name.replace("model.language_model.", ""), entry))
            .collect();
        let cat_fp8 =
            ExpertCatalogue::from_manifest(&bare_fp8, geometry(), ExpertFormat::Fp8W8a16)?;
        let (ExpertRange::Fp8 { gate: ga, .. }, ExpertRange::Fp8 { down_scale: db, .. }) =
            (cat_fp8.range(0, 0)?, cat_fp8.range(1, 3)?)
        else {
            bail!("FP8 range expected");
        };
        assert!(Arc::ptr_eq(&ga.shard, &db.shard));

        // 2. Odd hidden/intermediate rejected for packed E2M1.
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
        assert!(
            ExpertLayout::new(
                e2m1,
                &ExpertGeometry {
                    intermediate: 5,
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

        let mut ovf_fp8 = fp8_manifest();
        ovf_fp8
            .entries
            .get_mut("model.language_model.layers.0.mlp.experts.0.gate_proj.weight")
            .unwrap()
            .data_start = u64::MAX - 8;
        assert!(
            ExpertCatalogue::from_manifest(&ovf_fp8, geometry(), ExpertFormat::Fp8W8a16).is_err()
        );

        // 5. Extra unreferenced routed tensor in scope is rejected.
        let mut extra = manifest();
        extra.entries.insert(
            "model.language_model.layers.0.mlp.experts.stray".into(),
            entry("mlp.experts.stray", vec![1], "shard-0.safetensors", 0, 2),
        );
        assert!(ExpertCatalogue::from_manifest(&extra, geometry(), ExpertFormat::Bf16).is_err());

        // 6. Scope mismatch on fetched tensor is rejected even when another tensor covers the layer.
        let mut mixed_scope = manifest();
        mixed_scope
            .entries
            .get_mut("model.language_model.layers.0.mlp.experts.down_proj")
            .unwrap()
            .scope = crate::checkpoint::TensorScope::Mtp;
        assert!(
            ExpertCatalogue::from_manifest(&mixed_scope, geometry(), ExpertFormat::Bf16).is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "CPU-only real checkpoint; set FF_MODEL"]
    fn catalogue_matches_the_published_checkpoint() -> Result<()> {
        use std::os::unix::fs::FileExt;
        let dir =
            std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let model = ModelSpec::read(&dir)?;
        ensure!(
            model.expert_format == Some(ExpertFormat::Bf16),
            "FF_MODEL is not the BF16 checkpoint"
        );
        let geometry = ExpertGeometry::from_model(&model)?;
        assert_eq!(
            (
                geometry.layers,
                geometry.experts,
                geometry.hidden,
                geometry.intermediate,
                geometry.top_k
            ),
            (40, 256, 2048, 512, 8)
        );
        let mapped = crate::checkpoint::MappedCheckpoint::open(&dir)?;
        let manifest = mapped.manifest(&model, crate::checkpoint::LoadPolicy::TextOnly)?;
        let catalogue = ExpertCatalogue::from_manifest(
            &manifest,
            geometry,
            model.expert_format.context("MoE expert_format missing")?,
        )?;
        assert_eq!(catalogue.slot_bytes(), 6_291_456);
        for (layer, expert) in [(0u32, 0u32), (0, 255), (39, 0), (39, 255)] {
            let range = catalogue.range(layer, expert)?;
            let gate_up = match range {
                ExpertRange::Bf16 { gate_up, .. } => gate_up,
                _ => bail!("BF16 range expected"),
            };
            let file = std::fs::File::open(dir.join(gate_up.shard.as_ref()))?;
            let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
            let tensors = safetensors::SafeTensors::deserialize(&map)?;
            let name = format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj");
            let tensor = tensors.tensor(&name)?;
            let data = tensor.data();
            let slice = expert as usize * gate_up.len as usize;
            let mut head = [0u8; 64];
            file.read_exact_at(&mut head, gate_up.offset)?;
            assert_eq!(
                &head[..],
                &data[slice..slice + 64],
                "layer {layer} expert {expert}"
            );
            let entry = manifest.entries.get(&name).context("gate-up entry")?;
            if expert == 255 {
                assert_eq!(
                    gate_up.offset + gate_up.len,
                    entry.data_start + entry.data_offsets[1]
                );
            }
        }
        Ok(())
    }

    /// Expert-only manifest of the published FP8 checkpoint, built from the shard headers.
    fn fp8_expert_manifest(
        dir: &std::path::Path,
        geometry: &ExpertGeometry,
    ) -> Result<TensorManifest> {
        use crate::checkpoint::{Index, TensorEntry};
        let index: Index =
            serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
        let mut maps: BTreeMap<String, (memmap2::Mmap, u64)> = BTreeMap::new();
        for shard in index.weight_map.values() {
            if maps.contains_key(shard) {
                continue;
            }
            let file = std::fs::File::open(dir.join(shard))?;
            let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
            let hlen = u64::from_le_bytes(map[..8].try_into()?);
            maps.insert(shard.clone(), (map, 8 + hlen));
        }
        let mut views = BTreeMap::new();
        for (shard, (map, _)) in &maps {
            views.insert(shard.as_str(), safetensors::SafeTensors::deserialize(map)?);
        }
        let mut entries = BTreeMap::new();
        for layer in 0..geometry.layers {
            for expert in 0..geometry.experts {
                for role in [
                    "gate_proj.weight",
                    "up_proj.weight",
                    "down_proj.weight",
                    "gate_proj.weight_scale",
                    "up_proj.weight_scale",
                    "down_proj.weight_scale",
                ] {
                    let name =
                        format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{role}");
                    let shard = index
                        .weight_map
                        .get(&name)
                        .with_context(|| format!("index entry missing: {name}"))?;
                    let (map, data_start) = &maps[shard];
                    let tensor = views[shard.as_str()].tensor(&name)?;
                    let file_offset = (tensor.data().as_ptr() as usize)
                        .checked_sub(map.as_ptr() as usize)
                        .context("tensor outside mapping")?
                        as u64;
                    let start = file_offset
                        .checked_sub(*data_start)
                        .context("tensor overlaps header")?;
                    let end = start + tensor.data().len() as u64;
                    entries.insert(
                        name,
                        TensorEntry {
                            dtype: tensor.dtype(),
                            shape: tensor.shape().to_vec(),
                            shard: shard.clone(),
                            bytes: tensor.data().len(),
                            load: true,
                            data_start: *data_start,
                            data_offsets: [start, end],
                            scope: crate::checkpoint::TensorScope::Text,
                            layer: Some(layer),
                            role: role.into(),
                            scale_name: None,
                            quant: None,
                            swap_halves: false,
                        },
                    );
                }
            }
        }
        Ok(TensorManifest {
            entries,
            resident_bytes: 0,
        })
    }

    #[test]
    #[ignore = "CPU-only real checkpoint; set FF_MODEL"]
    fn fp8_catalogue_matches_the_published_checkpoint() -> Result<()> {
        use std::os::unix::fs::FileExt;
        let dir =
            std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let model = ModelSpec::read(&dir)?;
        ensure!(
            model.expert_format == Some(ExpertFormat::Fp8W8a16),
            "FF_MODEL is not the FP8 checkpoint"
        );
        let geometry = ExpertGeometry::from_model(&model)?;
        let manifest = fp8_expert_manifest(&dir, &geometry)?;
        let catalogue = ExpertCatalogue::from_manifest(
            &manifest,
            geometry,
            model.expert_format.context("MoE expert_format missing")?,
        )?;
        assert_eq!(catalogue.slot_bytes(), 3_151_872);
        assert_eq!(
            catalogue.layout(),
            &ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?
        );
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
                let name =
                    format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{role}");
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
}
