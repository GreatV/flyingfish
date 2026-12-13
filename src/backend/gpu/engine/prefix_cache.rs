use super::Engine;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::backend::gpu::CudaContext;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::backend::gpu::CudaSlice;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::backend::gpu::CudaStream;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::backend::gpu::PinnedHostSlice;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::backend::gpu::copy;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::PrefixBoundary;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::PrefixBuilder;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::PrefixGeometry;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::PrefixLastInputKind;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::PrefixRecordKind;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::PrefixRestoreReceipt;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::PrefixSaveReceipt;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::PrefixSnapshot;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::sha256;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::token_ids_sha256;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::validate_transfer_bytes;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::media::vision_input::PositionPlan;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use anyhow::{Context, Result, ensure};
#[cfg(any(feature = "cuda", feature = "rocm"))]
use std::{sync::Arc, time::Instant};

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub struct TextPrefixSaveRequest<'a> {
    pub prefix_ids: &'a [u32],
    pub block_tokens: usize,
    pub transfer_bytes: usize,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub struct TextPrefixRestoreIntent<'a> {
    pub prefix_ids: &'a [u32],
    pub pending_next_token: u32,
    pub transfer_bytes: usize,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub struct TextPrefixSaveOutput {
    pub snapshot: PrefixSnapshot,
    pub receipt: PrefixSaveReceipt,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn pinned_transfer_ring(
    ctx: &Arc<CudaContext>,
    transfer_bytes: usize,
) -> Result<PinnedHostSlice<u8>> {
    validate_transfer_bytes(transfer_bytes)?;
    Ok(unsafe { ctx.alloc_pinned_with_flags::<u8>(transfer_bytes, 0)? })
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(in crate::backend::gpu) fn dtoh_pinned_chunks<T: crate::backend::gpu::DeviceRepr>(
    stream: &Arc<CudaStream>,
    source: &CudaSlice<T>,
    source_element_offset: usize,
    bytes: usize,
    ring: &mut PinnedHostSlice<u8>,
    out: &mut Vec<u8>,
) -> Result<()> {
    ensure!(!ring.is_empty(), "empty prefix D2H staging buffer");
    let mut source_byte_offset = source_element_offset
        .checked_mul(std::mem::size_of::<T>())
        .context("prefix D2H source offset overflow")?;
    let mut left = bytes;
    while left > 0 {
        let chunk = left.min(ring.len());
        copy::dtoh_bytes(stream, source, source_byte_offset, ring, 0, chunk)?;
        stream.synchronize()?;
        out.extend_from_slice(&ring.as_slice()?[..chunk]);
        source_byte_offset += chunk;
        left -= chunk;
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(in crate::backend::gpu) fn htod_pinned_chunks<T: crate::backend::gpu::DeviceRepr>(
    stream: &Arc<CudaStream>,
    destination: &mut CudaSlice<T>,
    destination_element_offset: usize,
    bytes: &[u8],
    ring: &mut PinnedHostSlice<u8>,
) -> Result<()> {
    ensure!(!ring.is_empty(), "empty prefix H2D staging buffer");
    let base = destination_element_offset
        .checked_mul(std::mem::size_of::<T>())
        .context("prefix H2D destination offset overflow")?;
    let mut offset = 0usize;
    while offset < bytes.len() {
        let chunk = (bytes.len() - offset).min(ring.len());
        {
            let destination = ring.as_mut_slice()?;
            destination[..chunk].copy_from_slice(&bytes[offset..offset + chunk]);
        }
        copy::htod_bytes(
            stream,
            destination,
            base.checked_add(offset)
                .context("prefix H2D destination extent overflow")?,
            ring,
            0,
            chunk,
        )?;
        stream.synchronize()?;
        offset += chunk;
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) fn text_rope_context_sha256(capacity: usize) -> Result<String> {
    let axes = PositionPlan::text(1, capacity)?.packed_axes()?;
    let mut bytes = Vec::with_capacity(axes.len() * 4);
    for axis in axes {
        bytes.extend_from_slice(&axis.to_le_bytes());
    }
    Ok(sha256(&bytes))
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
type PrefixAttentionTensors = Vec<(usize, Vec<Vec<u8>>, Vec<Vec<u8>>)>;

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn prefix_attention_host_tensors(
    snapshot: &PrefixSnapshot,
    head_dim: usize,
) -> Result<PrefixAttentionTensors> {
    let prefix_tokens = snapshot.manifest.boundary.prefix_tokens;
    let block_tokens = snapshot.manifest.block_tokens;
    let prefix_bytes = prefix_tokens * head_dim * 2;
    let mut by_layer = std::collections::BTreeMap::new();
    for (receipt, payload) in snapshot.records() {
        if receipt.key.kind != PrefixRecordKind::AttentionKvBlock {
            continue;
        }
        let segment_bytes = receipt.key.valid_tokens * head_dim * 2;
        ensure!(
            !payload.is_empty() && payload.len() % (2 * segment_bytes) == 0,
            "malformed attention payload extent"
        );
        let kv_heads = payload.len() / (2 * segment_bytes);
        let entry = by_layer
            .entry(receipt.key.layer)
            .or_insert_with(|| (vec![Vec::new(); kv_heads], vec![Vec::new(); kv_heads]));
        ensure!(
            entry.0.len() == kv_heads && entry.1.len() == kv_heads,
            "attention head count changes inside a prefix snapshot"
        );
        for tensor in [&mut entry.0, &mut entry.1] {
            if tensor.iter().any(|x| x.is_empty()) {
                tensor.iter_mut().for_each(|x| x.resize(prefix_bytes, 0));
            }
        }
        let block = receipt.key.token_start / block_tokens;
        let destination_offset = block * block_tokens * head_dim * 2;
        let tensors: [&mut Vec<Vec<u8>>; 2] = [entry.0.as_mut(), entry.1.as_mut()];
        for (tensor_index, tensor) in tensors.into_iter().enumerate() {
            for (head, destination) in tensor.iter_mut().enumerate() {
                let payload_offset = tensor_index * kv_heads * segment_bytes + head * segment_bytes;
                destination[destination_offset..destination_offset + segment_bytes]
                    .copy_from_slice(&payload[payload_offset..payload_offset + segment_bytes]);
            }
        }
    }
    Ok(by_layer
        .into_iter()
        .map(|(layer, (k, v))| (layer, k, v))
        .collect())
}

impl Engine {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn save_text_prefix(
        &mut self,
        request: TextPrefixSaveRequest<'_>,
    ) -> Result<TextPrefixSaveOutput> {
        ensure!(
            self.model_spec.architecture != crate::model_spec::Architecture::Glm5Next,
            "GLM DSA prefix persistence is not bound"
        );
        let started = Instant::now();
        self.closure.assert_ready()?;
        ensure!(!self.poisoned, "cannot save a poisoned engine prefix");
        ensure!(self.qwen.is_some(), "text prefix save requires Qwen3.8");
        ensure!(
            self.images.is_none(),
            "multimodal prefix save is unsupported"
        );
        ensure!(
            self.spec.as_ref().is_none_or(|spec| spec.active_rows == 0),
            "cannot save during a speculative transaction"
        );
        let prefix_identity = self
            .prefix_identity
            .clone()
            .context("prefix save requires --prefix-cache at engine load")?;
        let identity_load_ms = self.prefix_identity_load_ms;
        let prefix = request.prefix_ids.len();
        ensure!(
            prefix > 0 && prefix == self.position,
            "prefix boundary mismatch"
        );
        ensure!(
            self.committed_prefix_ids.len() == prefix,
            "engine committed token count differs from requested prefix"
        );
        ensure!(
            self.committed_prefix_ids.as_slice() == request.prefix_ids,
            "prefix token ids differ from the engine-committed sequence"
        );
        ensure!(
            request
                .prefix_ids
                .iter()
                .all(|token| (*token as usize) < self.config.vocab_size),
            "prefix token outside vocabulary"
        );
        self.device.stream.synchronize()?;
        let sequence = self
            .state
            .sequence
            .as_ref()
            .context("Qwen sequence metadata missing")?;
        let sequence = self.device.stream.clone_dtoh(sequence)?;
        ensure!(
            sequence
                == [
                    prefix as i32,
                    1,
                    prefix as i32 + 1,
                    self.capacity as i32,
                    1,
                    0,
                    0,
                    0
                ],
            "device sequence metadata differs from committed text prefix"
        );
        let last_token = request
            .prefix_ids
            .last()
            .copied()
            .context("prefix token ids are empty")?;
        let pending_next_token = self.token()?;
        self.pending_token = Some(pending_next_token);
        ensure!(
            (pending_next_token as usize) < self.config.vocab_size,
            "pending prefix token outside vocabulary"
        );
        let last_input_kind = self
            .last_input_kind
            .context("engine has no committed text input source")?;
        match last_input_kind {
            PrefixLastInputKind::PrefillChunk => {
                let resident_ids = self.device.stream.clone_dtoh(&self.work.ids)?;
                ensure!(
                    self.resident_ids_len > 0,
                    "engine has no resident prefill ids to audit"
                );
                let last_input_index = self.resident_ids_len - 1;
                ensure!(
                    resident_ids.get(last_input_index).copied() == Some(last_token),
                    "last prefix input differs from the resident last submitted chunk"
                );
            }
            PrefixLastInputKind::DecodeToken => {
                ensure!(
                    self.committed_prefix_ids.last().copied() == Some(last_token),
                    "last prefix input differs from the committed decode token"
                );
            }
        }
        let geometry = PrefixGeometry::new(
            &self.model_spec,
            self.capacity,
            prefix,
            request.block_tokens,
            &prefix_identity,
        )?;
        let boundary = PrefixBoundary {
            prefix_tokens: prefix,
            last_token,
            last_input_kind,
            pending_next_token,
            token_ids_sha256: token_ids_sha256(request.prefix_ids)?,
            rope_context_sha256: text_rope_context_sha256(self.capacity)?,
        };
        let builder = PrefixBuilder::new(geometry, boundary)?;
        let mut ring = pinned_transfer_ring(&self.device.ctx, request.transfer_bytes)?;
        let result = self.save_text_prefix_into(builder, &mut ring);
        if result.is_err() {
            self.poisoned = true;
            self.device.stream.synchronize()?;
        }
        let snapshot = result?;
        let receipt = PrefixSaveReceipt {
            prefix_tokens: prefix,
            state_root: snapshot.manifest.state_root.clone(),
            total_state_bytes: snapshot.manifest.total_state_bytes,
            transfer_bytes: request.transfer_bytes,
            identity_load_ms,
            identity_hashed_bytes: prefix_identity.hashed_weight_bytes,
            wall_ms: started.elapsed().as_secs_f64() * 1000.0,
        };
        Ok(TextPrefixSaveOutput { snapshot, receipt })
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn save_text_prefix_into(
        &mut self,
        mut builder: PrefixBuilder,
        ring: &mut PinnedHostSlice<u8>,
    ) -> Result<PrefixSnapshot> {
        let stream = self.device.stream.clone();
        let capacity = self.capacity;
        let dim = self.model_spec.head_dim as usize;
        let block_tokens = builder.geometry.block_tokens;
        let prefix_tokens = builder.geometry.prefix_tokens;
        for (physical, layer) in self.model_spec.layers.iter().enumerate() {
            match layer.mixer {
                crate::model_spec::Mixer::FullAttention => {
                    let state_index = layer.state_index as usize;
                    let kv = &mut self.state.kv[state_index];
                    if kv.compact.is_some() {
                        let c = kv.compact.as_ref().context("compact cache missing")?;
                        ensure!(
                            stream.clone_dtoh(&c.cursor)?
                                == [
                                    prefix_tokens as i32,
                                    crate::generate::kv::sealed_until(prefix_tokens) as i32,
                                    0,
                                    0
                                ],
                            "prefix cache has an uncommitted compact cursor"
                        );
                        for block in 0..prefix_tokens.div_ceil(block_tokens) {
                            let start = block * block_tokens;
                            let end = prefix_tokens.min(start + block_tokens);
                            let payload = kv.compact_prefix_block(
                                start..end,
                                prefix_tokens,
                                &stream,
                                ring,
                                None,
                            )?;
                            builder.add(
                                PrefixRecordKind::AttentionKvBlock,
                                physical,
                                block,
                                payload,
                            )?;
                        }
                        continue;
                    }
                    let prefix_bytes = prefix_tokens * dim * 2;
                    let mut resident = [
                        Vec::with_capacity(builder.geometry.kv_heads * prefix_bytes),
                        Vec::with_capacity(builder.geometry.kv_heads * prefix_bytes),
                    ];
                    for tensor in [&kv.k, &kv.v] {
                        let tensor_index = usize::from(std::ptr::eq(tensor, &kv.v));
                        for head in 0..builder.geometry.kv_heads {
                            let source_element_offset = head * capacity * dim;
                            dtoh_pinned_chunks(
                                &stream,
                                tensor,
                                source_element_offset,
                                prefix_bytes,
                                ring,
                                &mut resident[tensor_index],
                            )?;
                        }
                    }
                    for block in 0..prefix_tokens.div_ceil(block_tokens) {
                        let token_start = block * block_tokens;
                        let valid = (prefix_tokens - token_start).min(block_tokens);
                        let segment_bytes = valid * dim * 2;
                        let mut payload =
                            Vec::with_capacity(builder.geometry.attention_block_bytes(valid)?);
                        for tensor in &resident {
                            for head in 0..builder.geometry.kv_heads {
                                let source_offset = head * prefix_bytes + token_start * dim * 2;
                                payload.extend_from_slice(
                                    &tensor[source_offset..source_offset + segment_bytes],
                                );
                            }
                        }
                        builder.add(
                            PrefixRecordKind::AttentionKvBlock,
                            physical,
                            block,
                            payload,
                        )?;
                    }
                    drop(resident);
                }
                crate::model_spec::Mixer::Gdn => {
                    let state_index = layer.state_index as usize;
                    let state = &self.state.gdn[state_index];
                    let mut s = Vec::with_capacity(builder.geometry.gdn_s_bytes);
                    dtoh_pinned_chunks(
                        &stream,
                        &state.s,
                        0,
                        builder.geometry.gdn_s_bytes,
                        ring,
                        &mut s,
                    )?;
                    builder.add(PrefixRecordKind::GdnS, physical, 0, s)?;
                    let mut history = Vec::with_capacity(builder.geometry.gdn_history_bytes);
                    dtoh_pinned_chunks(
                        &stream,
                        &state.history,
                        0,
                        builder.geometry.gdn_history_bytes,
                        ring,
                        &mut history,
                    )?;
                    builder.add(PrefixRecordKind::GdnHistory, physical, 0, history)?;
                }
            }
        }
        builder.finish()
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn restore_text_prefix(
        &mut self,
        snapshot: &PrefixSnapshot,
        intent: TextPrefixRestoreIntent<'_>,
    ) -> Result<PrefixRestoreReceipt> {
        ensure!(
            self.model_spec.architecture != crate::model_spec::Architecture::Glm5Next,
            "GLM DSA prefix persistence is not bound"
        );
        let started = Instant::now();
        validate_transfer_bytes(intent.transfer_bytes)?;
        snapshot.verify_prefix_and_pending_within_vocab(
            intent.prefix_ids,
            intent.pending_next_token,
            self.config.vocab_size,
        )?;
        self.closure.assert_ready()?;
        ensure!(!self.poisoned, "cannot restore into a poisoned engine");
        ensure!(self.qwen.is_some(), "text prefix restore requires Qwen3.8");
        ensure!(
            self.images.is_none(),
            "multimodal prefix restore is unsupported"
        );
        ensure!(
            self.spec.as_ref().is_none_or(|spec| spec.active_rows == 0),
            "cannot restore during a speculative transaction"
        );
        let prefix_identity = self
            .prefix_identity
            .clone()
            .context("prefix restore requires --prefix-cache at engine load")?;
        let identity_load_ms = self.prefix_identity_load_ms;
        ensure!(
            snapshot.manifest.identity == prefix_identity,
            "prefix snapshot identity differs from the loaded engine"
        );
        let geometry = PrefixGeometry::new(
            &self.model_spec,
            self.capacity,
            snapshot.manifest.boundary.prefix_tokens,
            snapshot.manifest.block_tokens,
            &prefix_identity,
        )?;
        geometry.verify_manifest(&snapshot.manifest)?;
        ensure!(
            snapshot.manifest.boundary.rope_context_sha256
                == text_rope_context_sha256(self.capacity)?,
            "prefix rope context differs from this engine"
        );
        let ring = pinned_transfer_ring(&self.device.ctx, intent.transfer_bytes)?;
        self.device.stream.synchronize()?;
        self.logits_cache.invalidate();
        self.poisoned = true;
        #[cfg(feature = "cuda")]
        if let Some(chain) = self.mtp.as_mut() {
            chain.invalidate_verify();
        }
        let result = self.restore_text_prefix_from(snapshot, intent.prefix_ids, ring);
        if let Err(error) = result {
            self.device.stream.synchronize()?;
            return Err(error);
        }
        #[cfg(feature = "cuda")]
        {
            self.mtp_epoch = self
                .mtp_epoch
                .checked_add(1)
                .context("MTP state epoch exhausted")?;
        }
        if let Some(spec) = self.spec.as_mut() {
            spec.active_rows = 0;
            spec.verify_schedule = spec.cold_verify_schedule;
        }
        self.poisoned = false;
        // It remains invalid until the restored pending token is actually run.
        Ok(PrefixRestoreReceipt {
            prefix_tokens: snapshot.manifest.boundary.prefix_tokens,
            state_root: snapshot.manifest.state_root.clone(),
            total_state_bytes: snapshot.manifest.total_state_bytes,
            transfer_bytes: intent.transfer_bytes,
            identity_load_ms,
            identity_hashed_bytes: prefix_identity.hashed_weight_bytes,
            wall_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn restore_text_prefix_from(
        &mut self,
        snapshot: &PrefixSnapshot,
        prefix_ids: &[u32],
        mut ring: PinnedHostSlice<u8>,
    ) -> Result<()> {
        let stream = self.device.stream.clone();
        let capacity = self.capacity;
        let dim = self.model_spec.head_dim as usize;
        let compact = crate::generate::kv::KvFormat::from_tag(
            &snapshot.manifest.identity.attention_kv_dtype,
        )? != crate::generate::kv::KvFormat::Bf16;
        let attention_tensors = if compact {
            Vec::new()
        } else {
            prefix_attention_host_tensors(snapshot, dim)?
        };
        if compact {
            let prefix = snapshot.manifest.boundary.prefix_tokens;
            for (receipt, payload) in snapshot.records() {
                if receipt.key.kind != PrefixRecordKind::AttentionKvBlock {
                    continue;
                }
                let layer = &self.model_spec.layers[receipt.key.layer];
                self.state.kv[layer.state_index as usize].compact_prefix_block(
                    receipt.key.token_start..receipt.key.token_end,
                    prefix,
                    &stream,
                    &mut ring,
                    Some(payload),
                )?;
            }
        }
        for (physical, k_heads, v_heads) in attention_tensors {
            let layer = self
                .model_spec
                .layers
                .get(physical)
                .with_context(|| format!("prefix layer {physical} outside model"))?;
            ensure!(
                matches!(layer.mixer, crate::model_spec::Mixer::FullAttention),
                "prefix K/V record maps to a non-attention layer"
            );
            let kv = &mut self.state.kv[layer.state_index as usize];
            for (head, bytes) in k_heads.iter().enumerate() {
                htod_pinned_chunks(&stream, &mut kv.k, head * capacity * dim, bytes, &mut ring)?;
            }
            for (head, bytes) in v_heads.iter().enumerate() {
                htod_pinned_chunks(&stream, &mut kv.v, head * capacity * dim, bytes, &mut ring)?;
            }
        }
        for (receipt, payload) in snapshot.records() {
            if receipt.key.kind == PrefixRecordKind::AttentionKvBlock {
                continue;
            }
            let physical = receipt.key.layer;
            let layer = self
                .model_spec
                .layers
                .get(physical)
                .with_context(|| format!("prefix layer {physical} outside model"))?;
            let state_index = layer.state_index as usize;
            match receipt.key.kind {
                PrefixRecordKind::AttentionKvBlock => continue,
                PrefixRecordKind::GdnS => {
                    ensure!(
                        matches!(layer.mixer, crate::model_spec::Mixer::Gdn),
                        "prefix S record maps to a non-GDN layer"
                    );
                    htod_pinned_chunks(
                        &stream,
                        &mut self.state.gdn[state_index].s,
                        0,
                        payload,
                        &mut ring,
                    )?;
                }
                PrefixRecordKind::GdnHistory => {
                    ensure!(
                        matches!(layer.mixer, crate::model_spec::Mixer::Gdn),
                        "prefix history record maps to a non-GDN layer"
                    );
                    htod_pinned_chunks(
                        &stream,
                        &mut self.state.gdn[state_index].history,
                        0,
                        payload,
                        &mut ring,
                    )?;
                }
            }
        }
        let prefix = snapshot.manifest.boundary.prefix_tokens;
        let last_input_kind = snapshot.manifest.boundary.last_input_kind;
        stream.synchronize()?;
        self.state
            .set_sequence(&stream, prefix as u32, 1, self.workspace_rows as u32)?;
        self.reset_qwen_positions()?;
        stream.memcpy_htod(&[prefix as i32], &mut self.work.position)?;
        stream.memcpy_htod(&[prefix as i32 + 1], &mut self.work.length)?;
        let resident_len = match last_input_kind {
            PrefixLastInputKind::PrefillChunk => {
                let resident_len = prefix.min(self.chunk);
                let resident_ids_start = prefix - resident_len;
                stream.memcpy_htod(
                    &prefix_ids[resident_ids_start..],
                    &mut self.work.ids.slice_mut(..resident_len),
                )?;
                resident_len
            }
            // The committed decode input is host-audited; the next prefill
            // overwrites work.ids before it can be consumed.
            PrefixLastInputKind::DecodeToken => self.resident_ids_len.min(self.chunk),
        };
        self.set_token(snapshot.manifest.boundary.pending_next_token)?;
        self.position = prefix;
        for kv in &self.state.kv {
            if let Some(c) = &kv.compact {
                c.cursor_mode(
                    c.view(&kv.k, &kv.v, &stream),
                    self.state.seq_ref(&stream)?,
                    2,
                    &stream,
                )?;
            }
        }
        self.committed_prefix_ids = prefix_ids.to_vec();
        self.resident_ids_len = resident_len;
        self.last_input_kind = Some(last_input_kind);
        stream.synchronize()?;
        Ok(())
    }
}
