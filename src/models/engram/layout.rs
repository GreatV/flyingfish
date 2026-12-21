use super::{ENGRAM_HEAD_DIM, ENGRAM_NATIVE_ROW_BYTES, ENGRAM_SCALES};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::format::checkpoint::{TensorEntry, TensorManifest};
use anyhow::{Context, Result, ensure};
use safetensors::Dtype;
use std::path::PathBuf;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct NativeTensorLayout {
    pub(super) shard: PathBuf,
    pub(super) offset: u64,
    pub(super) bytes: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeTableLayout {
    pub layer_id: u32,
    pub layer_index: usize,
    pub rows: u64,
    pub head_dim: usize,
    pub scales: usize,
    pub(super) weight: NativeTensorLayout,
    pub(super) scale: NativeTensorLayout,
}

impl NativeTableLayout {
    pub fn from_manifest(
        manifest: &TensorManifest,
        layer_ids: &[u32],
        layer_index: usize,
        head_dim: usize,
        scales: usize,
    ) -> Result<Self> {
        ensure!(
            head_dim == ENGRAM_HEAD_DIM && scales == ENGRAM_SCALES,
            "engram native table requires head_dim={ENGRAM_HEAD_DIM} scales={ENGRAM_SCALES}, got {head_dim}/{scales}"
        );
        let layer_id = *layer_ids
            .get(layer_index)
            .context("engram layer id is missing")?;
        let prefix = format!("layers.{layer_id}.engram.embed");
        let weight = manifest
            .entries
            .get(&format!("{prefix}.weight"))
            .with_context(|| format!("manifest tensor {prefix}.weight is missing"))?;
        let scale = manifest
            .entries
            .get(&format!("{prefix}.scale"))
            .with_context(|| format!("manifest tensor {prefix}.scale is missing"))?;
        let rows = Self::rows(weight, scale, head_dim, scales)?;
        Self::validate_tensor(weight, Dtype::F8_E4M3, &[rows as usize, head_dim])?;
        Self::validate_tensor(scale, Dtype::F8_E8M0, &[rows as usize, scales])?;
        Ok(Self {
            layer_id,
            layer_index,
            rows,
            head_dim,
            scales,
            weight: NativeTensorLayout {
                shard: PathBuf::from(&weight.shard),
                offset: weight
                    .data_start
                    .checked_add(weight.data_offsets[0])
                    .context("engram weight disk offset overflows")?,
                bytes: weight.bytes as u64,
            },
            scale: NativeTensorLayout {
                shard: PathBuf::from(&scale.shard),
                offset: scale
                    .data_start
                    .checked_add(scale.data_offsets[0])
                    .context("engram scale disk offset overflows")?,
                bytes: scale.bytes as u64,
            },
        })
    }

    fn rows(
        weight: &TensorEntry,
        scale: &TensorEntry,
        head_dim: usize,
        scales: usize,
    ) -> Result<u64> {
        let weight_rows = weight
            .shape
            .first()
            .copied()
            .context("engram weight shape has no rows")?;
        let scale_rows = scale
            .shape
            .first()
            .copied()
            .context("engram scale shape has no rows")?;
        ensure!(
            weight.shape.len() == 2
                && scale.shape.len() == 2
                && weight.shape[1] == head_dim
                && scale.shape[1] == scales
                && weight_rows > 0
                && weight_rows == scale_rows,
            "engram table shapes differ: weight={:?} scale={:?}",
            weight.shape,
            scale.shape
        );
        u64::try_from(weight_rows).context("engram table rows exceed u64")
    }

    fn validate_tensor(entry: &TensorEntry, dtype: Dtype, shape: &[usize]) -> Result<()> {
        ensure!(
            entry.dtype == dtype && entry.shape == shape,
            "engram tensor dtype/shape differs: expected {dtype:?} {shape:?}, got {:?} {:?}",
            entry.dtype,
            entry.shape
        );
        let expected_bytes = shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim as u64))
            .context("engram tensor shape byte extent overflows")?;
        ensure!(
            expected_bytes == entry.bytes as u64,
            "engram tensor shape extent {expected_bytes} differs from {} bytes",
            entry.bytes
        );
        let extent = entry.data_offsets[1]
            .checked_sub(entry.data_offsets[0])
            .context("engram tensor data extent underflows")?;
        ensure!(
            extent == entry.bytes as u64,
            "engram tensor extent {extent} differs from {} bytes",
            entry.bytes
        );
        Ok(())
    }

    pub(super) fn native_offset(&self, row: u64) -> Result<(u64, u64)> {
        ensure!(row < self.rows, "engram row {row} is outside {}", self.rows);
        let weight = self
            .weight
            .offset
            .checked_add(
                row.checked_mul(self.head_dim as u64)
                    .context("engram weight row offset overflows")?,
            )
            .context("engram weight offset overflows")?;
        let scale = self
            .scale
            .offset
            .checked_add(
                row.checked_mul(self.scales as u64)
                    .context("engram scale row offset overflows")?,
            )
            .context("engram scale offset overflows")?;
        Ok((weight, scale))
    }
}

/// Largest single direct read; longer merged spans are split.
pub(super) const DIRECT_SPAN_MAX: u64 = 64 << 10;

impl NativeTableLayout {
    /// Reads native records (256 weight bytes then 8 scale bytes each) into a flat buffer.
    pub(super) fn read_rows_into(
        &self,
        reader: &SpanReader,
        rows: &[u64],
        buffer: &mut AlignedBytes,
        output: &mut Vec<u8>,
    ) -> Result<usize> {
        let total_bytes = rows
            .len()
            .checked_mul(ENGRAM_NATIVE_ROW_BYTES)
            .context("engram read buffer extent overflows")?;
        output.clear();
        output.resize(total_bytes, 0);
        if rows.is_empty() {
            return Ok(0);
        }
        let mut weight_pairs = Vec::with_capacity(rows.len());
        let mut scale_pairs = Vec::with_capacity(rows.len());
        let weight_item = self.head_dim as u64;
        let scale_item = self.scales as u64;
        let weight_end = self
            .weight
            .offset
            .checked_add(self.weight.bytes)
            .context("engram weight source overflow")?;
        let scale_end = self
            .scale
            .offset
            .checked_add(self.scale.bytes)
            .context("engram scale source overflow")?;
        for &row in rows {
            let (weight_offset, scale_offset) = self.native_offset(row)?;
            ensure!(
                weight_offset >= self.weight.offset
                    && weight_offset
                        .checked_add(weight_item)
                        .is_some_and(|end| end <= weight_end),
                "engram request outside native tensor"
            );
            ensure!(
                scale_offset >= self.scale.offset
                    && scale_offset
                        .checked_add(scale_item)
                        .is_some_and(|end| end <= scale_end),
                "engram request outside native tensor"
            );
            weight_pairs.push((weight_offset, weight_item));
            scale_pairs.push((scale_offset, scale_item));
        }
        let mut spans = 0;
        for (pairs, destination) in [
            (weight_pairs.as_slice(), 0usize),
            (scale_pairs.as_slice(), ENGRAM_HEAD_DIM),
        ] {
            spans += reader.read_spans(pairs, DIRECT_SPAN_MAX, buffer, |index, bytes| {
                let record_start = index * ENGRAM_NATIVE_ROW_BYTES;
                let dst_start = record_start + destination;
                let dst_end = dst_start
                    .checked_add(bytes.len())
                    .context("engram destination overflow")?;
                ensure!(
                    dst_end <= record_start + ENGRAM_NATIVE_ROW_BYTES,
                    "engram record extent differs"
                );
                output[dst_start..dst_end].copy_from_slice(bytes);
                Ok(())
            })?;
        }
        Ok(spans)
    }

    #[cfg(test)]
    pub(super) fn read_rows(
        &self,
        reader: &SpanReader,
        rows: &[u64],
        buffer: &mut AlignedBytes,
    ) -> Result<(Vec<Vec<u8>>, usize)> {
        let mut flat = Vec::new();
        let spans = self.read_rows_into(reader, rows, buffer, &mut flat)?;
        let out = flat
            .as_chunks::<ENGRAM_NATIVE_ROW_BYTES>()
            .0
            .iter()
            .map(|row| row.to_vec())
            .collect();
        Ok((out, spans))
    }
}
