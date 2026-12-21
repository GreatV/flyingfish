use super::cache::{CacheKey, LFU_MAX_CAPACITY, NativeLfu};
use super::layout::{DIRECT_SPAN_MAX, NativeTableLayout};
use super::{
    ENGRAM_HEAD_DIM, ENGRAM_NATIVE_ROW_BYTES, ENGRAM_SCALES, EngramHashSetup, NgramHistory,
};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::format::checkpoint::TensorManifest;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Serialize)]
pub struct PrepareReport {
    pub generation: u64,
    pub start_position: u32,
    pub rows: usize,
    pub requested_lookup_rows: usize,
    pub unique_table_rows: usize,
    pub cache_hits: usize,
    pub misses: usize,
    pub direct_row_reads: usize,
    pub direct_spans: usize,
}

pub struct EngramTicket {
    generation: u64,
    layer_ids: Vec<u32>,
    start_position: u32,
    rows: usize,
    text_mask: Vec<bool>,
    hashes: Vec<Vec<u64>>,
    records: Vec<Vec<u8>>,
    active_generation: Arc<AtomicU64>,
}

pub struct EngramNativeRows<'a> {
    pub generation: u64,
    pub layer_id: u32,
    pub start_position: u32,
    pub rows: usize,
    pub width: usize,
    pub text_mask: &'a [bool],
    pub hashes: &'a [u64],
    pub records: &'a [u8],
}

impl EngramTicket {
    pub fn take(&self, layer_id: u32) -> Result<EngramNativeRows<'_>> {
        let current = self.active_generation.load(Ordering::SeqCst);
        ensure!(
            current == self.generation,
            "engram ticket generation {current} supersedes request generation {}",
            self.generation
        );
        let layer = self
            .layer_ids
            .iter()
            .position(|id| *id == layer_id)
            .with_context(|| format!("engram layer {layer_id} is not in the ticket"))?;
        let width = self.hashes[layer]
            .len()
            .checked_div(self.rows)
            .context("engram ticket has no rows")?;
        Ok(EngramNativeRows {
            generation: self.generation,
            layer_id,
            start_position: self.start_position,
            rows: self.rows,
            width,
            text_mask: &self.text_mask,
            hashes: &self.hashes[layer],
            records: &self.records[layer],
        })
    }
}

impl EngramNativeRows<'_> {
    pub fn record(&self, row: usize, hash_column: usize) -> Result<&[u8]> {
        ensure!(
            row < self.rows,
            "engram output row {row} is outside {}",
            self.rows
        );
        ensure!(
            hash_column < self.width,
            "engram hash column {hash_column} is outside {}",
            self.width
        );
        let start = row
            .checked_mul(self.width)
            .and_then(|offset| offset.checked_add(hash_column))
            .and_then(|index| index.checked_mul(ENGRAM_NATIVE_ROW_BYTES))
            .context("engram record offset overflows")?;
        let end = start
            .checked_add(ENGRAM_NATIVE_ROW_BYTES)
            .context("engram record extent overflows")?;
        self.records
            .get(start..end)
            .context("engram record slice out of bounds")
    }
}

pub struct EngramService {
    pub(super) history: NgramHistory,
    pub(super) tables: Vec<NativeTableLayout>,
    direct: Vec<SpanReader>,
    buffers: Vec<AlignedBytes>,
    pub(super) cache: NativeLfu,
    generation: Arc<AtomicU64>,
    scratch_order: Vec<(u64, u32)>,
    scratch_miss_rows: Vec<Vec<u64>>,
    scratch_miss_targets: Vec<Vec<u32>>,
    scratch_miss_spans: Vec<Vec<(u32, u32)>>,
    scratch_read: Vec<u8>,
    scratch_saved: Vec<(i64, bool)>,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) struct HistoryCheckpoint {
    values: Vec<(i64, bool)>,
    start: usize,
    rows: usize,
    #[cfg(feature = "cuda")]
    generation: u64,
    valid: bool,
}

#[cfg(any(feature = "cuda", test))]
impl HistoryCheckpoint {
    pub(crate) fn new(rows: usize) -> Result<Self> {
        ensure!((1..=4).contains(&rows), "engram checkpoint row capacity");
        Ok(Self {
            values: vec![(0, false); rows],
            start: 0,
            rows: 0,
            #[cfg(feature = "cuda")]
            generation: 0,
            valid: false,
        })
    }

    pub(super) fn save(&mut self, history: &NgramHistory, start: usize, rows: usize) -> Result<()> {
        self.valid = false;
        ensure!(
            rows > 0
                && rows <= self.values.len()
                && start
                    .checked_add(rows)
                    .is_some_and(|end| end <= history.compressed.len()),
            "engram checkpoint range"
        );
        for i in 0..rows {
            self.values[i] = (
                history.compressed[start + i],
                history.initialized[start + i],
            );
        }
        self.start = start;
        self.rows = rows;
        self.valid = true;
        Ok(())
    }

    pub(super) fn select(&mut self, history: &mut NgramHistory, accepted: usize) -> Result<()> {
        ensure!(
            self.valid
                && accepted <= self.rows
                && self
                    .start
                    .checked_add(self.rows)
                    .is_some_and(|end| end <= history.compressed.len()),
            "engram checkpoint prefix"
        );
        for i in accepted..self.rows {
            (
                history.compressed[self.start + i],
                history.initialized[self.start + i],
            ) = self.values[i];
        }
        history.high_water = history.high_water.max(self.start + self.rows);
        self.rows = accepted;
        Ok(())
    }
}

impl EngramService {
    #[cfg(feature = "cuda")]
    pub(crate) fn save_history(
        &self,
        checkpoint: &mut HistoryCheckpoint,
        start: usize,
        rows: usize,
    ) -> Result<()> {
        checkpoint.save(&self.history, start, rows)?;
        checkpoint.generation = self.generation.load(Ordering::SeqCst);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn select_history(
        &mut self,
        checkpoint: &mut HistoryCheckpoint,
        accepted: usize,
    ) -> Result<()> {
        let current = self.generation.load(Ordering::SeqCst);
        ensure!(
            checkpoint.generation == current,
            "stale engram checkpoint generation"
        );
        let next = current
            .checked_add(1)
            .context("engram request generation exhausted")?;
        checkpoint.select(&mut self.history, accepted)?;
        self.generation.store(next, Ordering::SeqCst);
        checkpoint.generation = next;
        Ok(())
    }

    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(crate) fn write_history(&self, output: &mut impl std::io::Write) -> Result<()> {
        for (&value, &initialized) in self
            .history
            .compressed
            .iter()
            .zip(&self.history.initialized)
        {
            output.write_all(&value.to_le_bytes())?;
            output.write_all(&[u8::from(initialized)])?;
        }
        Ok(())
    }

    pub fn open(
        model_dir: &Path,
        manifest: &TensorManifest,
        setup: EngramHashSetup,
        capacity_rows: usize,
        history_capacity: usize,
    ) -> Result<Self> {
        Self::open_with_direct(
            model_dir,
            manifest,
            setup,
            capacity_rows,
            history_capacity,
            true,
        )
    }

    pub(super) fn open_with_direct(
        model_dir: &Path,
        manifest: &TensorManifest,
        setup: EngramHashSetup,
        capacity_rows: usize,
        history_capacity: usize,
        use_direct: bool,
    ) -> Result<Self> {
        setup.validate_model(model_dir)?;
        ensure!(
            capacity_rows > 0 && capacity_rows <= LFU_MAX_CAPACITY,
            "engram LFU capacity {capacity_rows} outside 1..={LFU_MAX_CAPACITY}"
        );
        let layer_ids = setup.layer_ids.clone();
        let layer_rows = setup.layer_rows()?;
        let layer_count = layer_ids.len();
        let mut tables = Vec::with_capacity(layer_count);
        let mut direct = Vec::with_capacity(layer_count);
        let mut buffers = Vec::with_capacity(layer_count);
        let mut probe = Vec::with_capacity(ENGRAM_NATIVE_ROW_BYTES);
        for layer_index in 0..layer_count {
            let table = NativeTableLayout::from_manifest(
                manifest,
                &layer_ids,
                layer_index,
                ENGRAM_HEAD_DIM,
                ENGRAM_SCALES,
            )?;
            ensure!(
                table.rows == u64::from(layer_rows[layer_index]),
                "engram layer {} manifest rows {} differ from hash buckets {}",
                layer_ids[layer_index],
                table.rows,
                layer_rows[layer_index]
            );
            ensure!(
                table.weight.shard == table.scale.shard,
                "engram layer {} weight and scale shards differ",
                layer_ids[layer_index]
            );
            let reader = SpanReader::open(&model_dir.join(&table.weight.shard), use_direct)?;
            let alignment =
                usize::try_from(reader.alignment).context("engram alignment exceeds usize")?;
            let span_bytes =
                usize::try_from(DIRECT_SPAN_MAX).context("engram span exceeds usize")?;
            let buffer_bytes = alignment
                .checked_mul(2)
                .and_then(|pad| span_bytes.checked_add(pad))
                .context("engram direct buffer size overflow")?;
            let mut buffer = AlignedBytes::new(buffer_bytes, alignment)?;
            table.read_rows_into(&reader, &[0], &mut buffer, &mut probe)?;
            ensure!(
                probe.len() == ENGRAM_NATIVE_ROW_BYTES,
                "engram row-0 probe differs"
            );
            tables.push(table);
            direct.push(reader);
            buffers.push(buffer);
        }
        let history = NgramHistory::new(setup, history_capacity)?;
        Ok(Self {
            history,
            tables,
            direct,
            buffers,
            cache: NativeLfu::new(capacity_rows),
            generation: Arc::new(AtomicU64::new(0)),
            scratch_order: Vec::new(),
            scratch_miss_rows: vec![Vec::new(); layer_count],
            scratch_miss_targets: vec![Vec::new(); layer_count],
            scratch_miss_spans: vec![Vec::new(); layer_count],
            scratch_read: Vec::new(),
            scratch_saved: Vec::new(),
        })
    }

    pub fn reset(&mut self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.history.reset();
    }

    pub fn prepare(
        &mut self,
        input_ids: &[u32],
        start_position: u32,
        text_mask: Option<&[bool]>,
    ) -> Result<(EngramTicket, PrepareReport)> {
        let generation = self.generation.load(Ordering::SeqCst);
        let rows = input_ids.len();
        let width = self.history.setup.hash_width();
        let expected_hashes = rows
            .checked_mul(width)
            .context("engram lookup count overflows")?;
        u32::try_from(expected_hashes).context("engram lookup count exceeds u32")?;
        let record_bytes = expected_hashes
            .checked_mul(ENGRAM_NATIVE_ROW_BYTES)
            .context("engram record buffer overflows")?;
        let start = usize::try_from(start_position).context("engram position exceeds usize")?;
        let end = start
            .checked_add(rows)
            .context("engram request extent overflows")?;
        let prev_high_water = self.history.high_water;
        self.scratch_saved.clear();
        if end <= self.history.compressed.len() {
            self.scratch_saved.reserve(rows);
            for pos in start..end {
                self.scratch_saved
                    .push((self.history.compressed[pos], self.history.initialized[pos]));
            }
        }
        let hashes = self.history.prepare(input_ids, start_position, text_mask)?;
        let layer_count = self.tables.len();
        let prepare_body = (|| -> Result<(Vec<Vec<u8>>, [usize; 4])> {
            let mut records = Vec::with_capacity(layer_count);
            for layer in &hashes {
                ensure!(layer.len() == expected_hashes, "engram hash extent differs");
                records.push(vec![0; record_bytes]);
            }
            for miss_rows in &mut self.scratch_miss_rows {
                miss_rows.clear();
            }
            for miss_targets in &mut self.scratch_miss_targets {
                miss_targets.clear();
            }
            for miss_spans in &mut self.scratch_miss_spans {
                miss_spans.clear();
            }
            let mut requested = 0usize;
            let mut hits = 0usize;
            for (layer, row_hashes) in hashes.iter().enumerate() {
                if rows == 1 {
                    requested += row_hashes.len();
                    for (col, &row) in row_hashes.iter().enumerate() {
                        let key = CacheKey { layer, row };
                        if let Some(native) = self.cache.get(key)? {
                            copy_record(&mut records[layer], col, native)?;
                            hits += 1;
                        } else {
                            let t_start = self.scratch_miss_targets[layer].len() as u32;
                            self.scratch_miss_rows[layer].push(row);
                            self.scratch_miss_targets[layer].push(col as u32);
                            self.scratch_miss_spans[layer].push((t_start, t_start + 1));
                        }
                    }
                } else {
                    self.scratch_order.clear();
                    self.scratch_order.extend(
                        row_hashes
                            .iter()
                            .enumerate()
                            .map(|(idx, &row)| (row, idx as u32)),
                    );
                    self.scratch_order.sort_unstable_by_key(|&(row, _)| row);
                    let mut cursor = 0usize;
                    while cursor < self.scratch_order.len() {
                        let row = self.scratch_order[cursor].0;
                        let mut next = cursor + 1;
                        while next < self.scratch_order.len() && self.scratch_order[next].0 == row {
                            next += 1;
                        }
                        requested += 1;
                        let key = CacheKey { layer, row };
                        if let Some(native) = self.cache.get(key)? {
                            for &(_, logical_index) in &self.scratch_order[cursor..next] {
                                copy_record(&mut records[layer], logical_index as usize, native)?;
                            }
                            hits += 1;
                        } else {
                            let t_start = self.scratch_miss_targets[layer].len() as u32;
                            self.scratch_miss_rows[layer].push(row);
                            for &(_, logical_index) in &self.scratch_order[cursor..next] {
                                self.scratch_miss_targets[layer].push(logical_index);
                            }
                            let t_end = self.scratch_miss_targets[layer].len() as u32;
                            self.scratch_miss_spans[layer].push((t_start, t_end));
                        }
                        cursor = next;
                    }
                }
            }
            let miss_count: usize = self.scratch_miss_rows.iter().map(Vec::len).sum();
            let mut spans = 0usize;
            for (layer, layer_records) in records.iter_mut().enumerate() {
                if self.scratch_miss_rows[layer].is_empty() {
                    continue;
                }
                let reads = self.tables[layer].read_rows_into(
                    &self.direct[layer],
                    &self.scratch_miss_rows[layer],
                    &mut self.buffers[layer],
                    &mut self.scratch_read,
                )?;
                spans += reads;
                for (miss_index, &(t_start, t_end)) in
                    self.scratch_miss_spans[layer].iter().enumerate()
                {
                    let rec_start = miss_index * ENGRAM_NATIVE_ROW_BYTES;
                    let native = &self.scratch_read[rec_start..rec_start + ENGRAM_NATIVE_ROW_BYTES];
                    for &logical_index in
                        &self.scratch_miss_targets[layer][t_start as usize..t_end as usize]
                    {
                        copy_record(layer_records, logical_index as usize, native)?;
                    }
                }
            }
            for (layer, layer_records) in records.iter().enumerate() {
                for (&row, &(t_start, _)) in self.scratch_miss_rows[layer]
                    .iter()
                    .zip(&self.scratch_miss_spans[layer])
                {
                    let first_target = self.scratch_miss_targets[layer][t_start as usize] as usize;
                    let rec_start = first_target * ENGRAM_NATIVE_ROW_BYTES;
                    let native = &layer_records[rec_start..rec_start + ENGRAM_NATIVE_ROW_BYTES];
                    self.cache.insert_slice(CacheKey { layer, row }, native)?;
                }
            }
            Ok((records, [requested, hits, miss_count, spans]))
        })();
        let (records, [requested, hits, miss_count, spans]) = match prepare_body {
            Ok(values) => values,
            Err(err) => {
                for (offset, &(compressed, initialized)) in self.scratch_saved.iter().enumerate() {
                    self.history.compressed[start + offset] = compressed;
                    self.history.initialized[start + offset] = initialized;
                }
                self.history.high_water = prev_high_water;
                return Err(err);
            }
        };
        let mask = text_mask.map_or_else(|| vec![true; rows], <[bool]>::to_vec);
        let ticket = EngramTicket {
            generation,
            layer_ids: self.tables.iter().map(|table| table.layer_id).collect(),
            start_position,
            rows,
            text_mask: mask,
            hashes,
            records,
            active_generation: Arc::clone(&self.generation),
        };
        let report = PrepareReport {
            generation,
            start_position,
            rows,
            requested_lookup_rows: expected_hashes * layer_count,
            unique_table_rows: requested,
            cache_hits: hits,
            misses: miss_count,
            direct_row_reads: miss_count,
            direct_spans: spans,
        };
        Ok((ticket, report))
    }
}

fn copy_record(output: &mut [u8], index: usize, native: &[u8]) -> Result<()> {
    let start = index
        .checked_mul(ENGRAM_NATIVE_ROW_BYTES)
        .context("engram output offset overflows")?;
    let end = start
        .checked_add(ENGRAM_NATIVE_ROW_BYTES)
        .context("engram output extent overflows")?;
    ensure!(
        end <= output.len() && native.len() == ENGRAM_NATIVE_ROW_BYTES,
        "engram output record extent differs"
    );
    output[start..end].copy_from_slice(native);
    Ok(())
}
