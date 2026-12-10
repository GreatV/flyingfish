use super::*;

impl StagedDraft {
    pub(crate) fn propose(
        &mut self,
        anchor: u32,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        compute: Compute<'_>,
        trace: Option<&mut crate::tools::trace::Trace>,
        forced: Option<&[u32]>,
    ) -> Result<Vec<u32>> {
        ensure!(
            (anchor as usize) < self.config.vocab_size,
            "staged anchor outside vocabulary"
        );
        let mut ids = vec![self.config.mask_token_id; self.config.block_size];
        ids[0] = anchor;
        self.stream.memcpy_htod(&ids, &mut self.ids)?;
        self.stream
            .memcpy_htod(&[i32::try_from(start)?], &mut self.position)?;
        self.body(start, target, compute, trace, forced)?;
        self.proposals()
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda) fn propose_joint(
        &mut self,
        owner: &mut super::super::super::super::moe::Slots,
        anchor: u32,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        compute: Compute<'_>,
        (graph, depth): (bool, Option<usize>),
    ) -> Result<Vec<u32>> {
        #[cfg(test)]
        let depth = if SUPPLY_CENSUS.with(|records| records.borrow().is_some()) {
            None
        } else {
            depth
        };
        let selection = depth.map_or(MarkovRows::Full(None), MarkovRows::Prefix);
        let count = selection.count(self.config.block_size)?;
        ensure!(
            (anchor as usize) < self.config.vocab_size,
            "staged anchor outside vocabulary"
        );
        let mut ids = vec![self.config.mask_token_id; self.config.block_size];
        ids[0] = anchor;
        self.stream.memcpy_htod(&ids, &mut self.ids)?;
        self.stream
            .memcpy_htod(&[i32::try_from(start)?], &mut self.position)?;
        let mut slots = self
            .slots
            .take()
            .context("staged joint expert service missing")?;
        let result = (|| {
            if !slots.request_open {
                slots.begin_staging_request()?;
            }
            slots.begin_token()?;
            let executed = slots.with_shared_pool(owner, |tier| {
                #[cfg(feature = "cuda")]
                if graph {
                    ensure!(
                        self.graphs.len() == self.config.num_hidden_layers
                            && depth.is_none_or(|d| d == self.captured_depth),
                        "staged graph inventory missing"
                    );
                    for (stage, (prefix, suffix)) in self.graphs.iter().enumerate() {
                        prefix.launch()?;
                        self.ffn
                            .service_tier(&self.stream, self.config.block_size, stage, tier)?;
                        #[cfg(test)]
                        let suffix = if depth.is_none() && stage + 1 == self.graphs.len() {
                            self.diagnostic_suffix
                                .as_ref()
                                .context("missing full staged suffix")?
                        } else {
                            suffix
                        };
                        #[cfg(not(test))]
                        ensure!(
                            depth.is_some(),
                            "production joint graph requires a bound depth"
                        );
                        suffix.launch()?;
                        tier.record_all_readers(&self.stream)?;
                    }
                    return Ok(());
                }
                #[cfg(feature = "rocm")]
                ensure!(!graph, "staged segmented graphs require CUDA");
                self.body_tier(start, target, compute, None, selection, Some(tier))
            });
            let completed = slots.finish_token();
            executed?;
            completed
        })();
        self.slots = Some(slots);
        result?;
        let proposals = self.read_proposals(count)?;
        #[cfg(test)]
        if SUPPLY_CENSUS.with(|records| records.borrow().is_some()) {
            census_record(serde_json::json!({
                "kind": "draft_block", "position": start, "anchor": anchor,
                "tokens": self.stream.clone_dtoh(&self.tokens)?,
                "confidence": self.stream.clone_dtoh(&self.confidences)?,
            }));
        }
        Ok(proposals)
    }

    pub(crate) fn propose_device(
        &mut self,
        anchor: &CudaSlice<u32>,
        position: &CudaSlice<i32>,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        compute: Compute<'_>,
    ) -> Result<()> {
        self.stream
            .memcpy_dtod(&anchor.slice(..1), &mut self.ids.slice_mut(..1))?;
        self.stream.memcpy_dtod(position, &mut self.position)?;
        self.body(start, target, compute, None, None)
    }

    pub(crate) fn proposals(&mut self) -> Result<Vec<u32>> {
        self.read_proposals(self.config.block_size)
    }

    fn read_proposals(&mut self, rows: usize) -> Result<Vec<u32>> {
        if let Some(half) = &self.half_head {
            ensure!(
                self.stream.clone_dtoh(&half.fault)?[0] == 0,
                "staged head activation exceeds finite FP16 range"
            );
        }
        self.host_confidence.resize(rows, 0.0);
        self.stream
            .memcpy_dtoh(&self.confidences.slice(..rows), &mut self.host_confidence)?;
        if self.host_confidence.iter().any(|v| !v.is_finite()) {
            let fault = self.stream.clone_dtoh(&self.proposal_fault)?[0];
            ensure!(fault != 1, "staged device anchor outside vocabulary");
            if let Some(row) = fault.checked_sub(2) {
                anyhow::bail!("nonfinite staged proposal score at row {row}");
            }
            anyhow::bail!("staged confidence is nonfinite");
        }
        let values = self.stream.clone_dtoh(&self.tokens.slice(1..1 + rows))?;
        Ok(values)
    }

    pub(crate) fn confidences(&self) -> Vec<f32> {
        self.host_confidence.clone()
    }

    pub(crate) fn copy_proposals(
        &self,
        ids: &mut crate::backend::gpu::CudaViewMut<'_, u32>,
    ) -> Result<()> {
        self.stream.memcpy_dtod(&self.tokens.slice(1..), ids)?;
        Ok(())
    }

    pub(crate) fn reset_setup(&mut self) -> Result<()> {
        if let Some(slots) = &mut self.slots
            && slots.request_open
        {
            slots.end_request()?;
        }
        for ring in &mut self.rings {
            self.stream.memset_zeros(&mut ring.codes)?;
            self.stream.memset_zeros(&mut ring.scales)?;
        }
        self.stream.memcpy_htod(
            &vec![self.config.mask_token_id; self.config.block_size],
            &mut self.ids,
        )?;
        self.stream.memset_zeros(&mut self.position)?;
        Ok(())
    }

    pub(crate) fn grow(&mut self, rows: usize) -> Result<()> {
        ensure!(
            rows >= self.rows && rows <= self.capacity,
            "staged workspace growth bound"
        );
        if rows == self.rows {
            return Ok(());
        }
        let (h, width, capture) = (
            self.config.hidden_size,
            self.mixer.geometry.head_dim,
            self.config.capture_width(),
        );
        self.mixer.grow(&self.stream, rows)?;
        self.ffn.grow(&self.stream, rows, None)?;
        self.main = self.stream.alloc_zeros(rows * h)?;
        self.main_codes = self.stream.alloc_zeros(rows * capture)?;
        self.main_scales = self.stream.alloc_zeros(rows * capture / 32)?;
        self.kv = self.stream.alloc_zeros(rows * width)?;
        self.positions = self.stream.alloc_zeros(rows * 3)?;
        self.rows = rows;
        Ok(())
    }

    pub(crate) fn checkpoint_kv(&mut self, start: usize) -> Result<()> {
        let g = &self.mixer.geometry;
        ensure!(start < self.capacity, "staged checkpoint position");
        for (ring, saved) in self.rings.iter().zip(&mut self.checkpoint) {
            copy_ring_rows(
                &self.stream,
                ring,
                saved,
                (start, 0),
                4.min(self.capacity - start),
                g.head_dim,
            )?;
        }
        Ok(())
    }

    pub(crate) fn restore_kv(&mut self, start: usize, accepted: usize) -> Result<()> {
        let g = &self.mixer.geometry;
        ensure!(
            accepted <= 4 && start < self.capacity,
            "staged restore prefix"
        );
        for (ring, saved) in self.rings.iter_mut().zip(&self.checkpoint) {
            copy_ring_rows(
                &self.stream,
                saved,
                ring,
                (accepted, start + accepted),
                4.min(self.capacity - start).saturating_sub(accepted),
                g.head_dim,
            )?;
        }
        Ok(())
    }

    pub(crate) fn state_bits(&self, start: usize, rows: usize, output: &mut Vec<u8>) -> Result<()> {
        ensure!(
            rows > 0
                && start
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.capacity),
            "staged state range"
        );
        let g = &self.mixer.geometry;
        for ring in &self.rings {
            for row in start..start + rows {
                let slot = row % g.window;
                output.extend(
                    self.stream.clone_dtoh(
                        &ring.codes.slice(slot * g.head_dim..(slot + 1) * g.head_dim),
                    )?,
                );
                let d = g.head_dim / 32;
                output.extend(
                    self.stream
                        .clone_dtoh(&ring.scales.slice(slot * d..(slot + 1) * d))?,
                );
            }
        }
        Ok(())
    }
}

impl DeepseekMixer {
    pub(super) fn seed(
        &self,
        s: &Arc<CudaStream>,
        compute: &Compute<'_>,
        (layer, ring): (usize, &LatentRing),
        quantized: (Tensor<u8, 2>, Tensor<u8, 2>),
        qkv: &mut CudaSlice<bf16>,
        seq: SeqRef,
    ) -> Result<()> {
        let g = &self.geometry;
        let rows = quantized.0.shape[0] as usize;
        ensure!(
            rows > 0 && rows <= self.rows && rows <= g.window && qkv.len() >= rows * g.head_dim,
            "canonical KV seed extent"
        );
        ensure!(
            ring.codes.len() == g.window * g.head_dim
                && ring.scales.len() == g.window * g.head_dim / 32,
            "canonical KV ring extent"
        );
        let w = self
            .weights
            .get(layer)
            .and_then(Option::as_ref)
            .context("canonical KV weights missing")?;
        self.project::<true>(
            s,
            compute.blas,
            &w.wkv,
            quantized,
            TensorMut(view(
                qkv,
                s,
                0,
                [rows as u32, g.head_dim as u32],
                [g.head_dim as u64, 1],
            )?),
        )?;
        let kv = view(
            qkv,
            s,
            0,
            [rows as u32, 1, g.head_dim as u32],
            [g.head_dim as u64, g.head_dim as u64, 1],
        )?;
        self.common.norm.rms_with(
            s,
            RowDomain {
                meta: seq,
                row_base: 0,
                row_capacity: rows as u32,
            },
            kv,
            weight_view::<bf16, 1>(&w.kv_norm, s, [g.head_dim as u32], "canonical KV norm")?,
            &mut TensorMut(kv),
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps: self.eps,
            },
        )?;
        let mut fwd = TensorMut(view(
            &self.rotary_fwd,
            s,
            0,
            [rows as u32, g.rotary as u32],
            [g.rotary as u64, 1],
        )?);
        let mut inv = TensorMut(view(
            &self.rotary_inv,
            s,
            0,
            [rows as u32, g.rotary as u32],
            [g.rotary as u64, 1],
        )?);
        compute.ops.rope_pair_rows(
            s,
            view(&self.inv_freq[layer], s, 0, [(g.rotary / 2) as u32], [1])?,
            Position::Sequence { meta: seq, row: 0 },
            rows,
            &mut fwd,
            &mut inv,
        )?;
        compute.ops.rope_pair_tail(s, &mut TensorMut(kv), fwd.0)?;
        self.ops.ring_write(
            s,
            view(
                qkv,
                s,
                0,
                [rows as u32, g.head_dim as u32],
                [g.head_dim as u64, 1],
            )?,
            Position::Sequence { meta: seq, row: 0 },
            &mut TensorMut(view(
                &ring.codes,
                s,
                0,
                [g.window as u32, g.head_dim as u32],
                [g.head_dim as u64, 1],
            )?),
            &mut TensorMut(view(
                &ring.scales,
                s,
                0,
                [g.window as u32, (g.head_dim / 32) as u32],
                [(g.head_dim / 32) as u64, 1],
            )?),
        )?;
        Ok(())
    }
}
