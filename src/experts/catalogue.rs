//! Native routed-expert byte ranges from the checkpoint manifest.
use crate::format::checkpoint::TensorManifest;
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
    Fp8W8a16Block(Fp8Slot, crate::numerics::fp8::Fp8BlockScale),
    Fp4E2m1Block(E2m1Slot, crate::numerics::fp8::Fp8BlockScale),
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
                let block_scale = crate::numerics::fp8::Fp8BlockScale::new(block, scale_dtype)?;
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
                let block_scale = crate::numerics::fp8::Fp8BlockScale::new(block, scale_dtype)?;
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
    scope: crate::format::checkpoint::TensorScope,
) -> Result<&'a crate::format::checkpoint::TensorEntry> {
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
    entry: &'a crate::format::checkpoint::TensorEntry,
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
    entry: &'a crate::format::checkpoint::TensorEntry,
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
    /// Each item spans adjacent slots of both fused BF16 planes.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn fused_batches(
        geometry: ExpertGeometry,
        width: u32,
        planes: &[[&crate::format::checkpoint::TensorEntry; 2]],
    ) -> Result<Self> {
        ensure!(
            width > 0
                && geometry.experts.is_multiple_of(width)
                && geometry.layers as usize == planes.len(),
            "invalid fused batch width {width} or layer count"
        );
        let layout = ExpertLayout::new(ExpertFormat::Bf16, &geometry)?;
        let gate = layout.down_offset();
        let stride = layout.slot_bytes();
        let (n, h, i) = (
            geometry.experts as usize,
            geometry.hidden as usize,
            geometry.intermediate as usize,
        );
        let geometry = ExpertGeometry {
            experts: geometry.experts / width,
            ..geometry
        };
        let multiply = |v: u64| {
            v.checked_mul(u64::from(width))
                .context("fused batch overflow")
        };
        let layout = ExpertLayout::Bf16Fused {
            slot_bytes: multiply(stride)?,
            gate_up_bytes: multiply(gate)?,
        };
        let mut shards = HashMap::new();
        let mut ranges = Vec::new();
        for &[a, b] in planes {
            let up = slice_ranges(
                a,
                geometry.experts,
                &[n, 2 * i, h],
                multiply(gate)?,
                &mut shards,
            )?;
            let down = slice_ranges(
                b,
                geometry.experts,
                &[n, h, i],
                multiply(stride - gate)?,
                &mut shards,
            )?;
            ranges.extend(
                up.into_iter()
                    .zip(down)
                    .map(|(gate_up, down)| ExpertRange::Bf16 { gate_up, down }),
            );
        }
        Ok(Self {
            geometry,
            layout,
            ranges,
        })
    }

    pub fn from_manifest(
        manifest: &TensorManifest,
        geometry: ExpertGeometry,
        format: ExpertFormat,
    ) -> Result<Self> {
        Self::from_scope(
            manifest,
            geometry,
            format,
            crate::format::checkpoint::TensorScope::Text,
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
            crate::format::checkpoint::TensorScope::Mtp,
        )
    }

    fn from_scope(
        manifest: &TensorManifest,
        geometry: ExpertGeometry,
        format: ExpertFormat,
        scope: crate::format::checkpoint::TensorScope,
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
        let layer_prefix: &str = if scope == crate::format::checkpoint::TensorScope::Mtp {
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
pub(in crate::experts) mod tests;
