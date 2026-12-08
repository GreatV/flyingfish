use super::*;

impl Engine {
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_prefill_all(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(!ids.is_empty(), "Gemma 4 prefill requires token IDs");
        self.device.stream.memcpy_htod(ids, &mut self.work.ids)?;
        self.run_step(
            crate::backend::Step {
                rows: ids.len(),
                input: crate::backend::Input::Ids,
                head: Head::All,
                mask: crate::backend::Mask::Causal,
            },
            None,
        )?;
        self.position += ids.len();
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        if self.qwen.is_some() && self.position < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                1,
                self.workspace_rows as u32,
            )?;
        }
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_prefill_trace(
        &mut self,
        ids: &[u32],
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        ensure!(!ids.is_empty(), "Gemma 4 prefill requires token IDs");
        self.device.stream.memcpy_htod(ids, &mut self.work.ids)?;
        self.run_step(
            crate::backend::Step {
                rows: ids.len(),
                input: crate::backend::Input::Ids,
                head: Head::All,
                mask: crate::backend::Mask::Causal,
            },
            Some(Target {
                trace,
                prefix: "",
                skip: 0,
            }),
        )?;
        self.position += ids.len();
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        if self.qwen.is_some() && self.position < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                1,
                self.workspace_rows as u32,
            )?;
        }
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_vision_trace(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
        identities: &[u32],
        trace: &mut crate::trace::Trace,
        features_only: bool,
    ) -> Result<()> {
        trace.set_device(&self.device.info.name)?;
        if features_only {
            self.gemma_media_features_trace(input, trace)?;
            self.gemma_prefill_all(identities)?;
        } else {
            self.prepare_multimodal(input, Some(trace))?;
            self.gemma_prefill_trace(identities, trace)?;
        }
        let q = self.qwen.as_ref().context("Gemma runtime missing")?;
        ensure!(
            q.vision_encode_calls == usize::from(!input.grids.is_empty())
                && q.audio_encode_calls
                    == if matches!(
                        self.model_spec.audio,
                        Some(crate::model_spec::AudioConfig::Raw(_))
                    ) {
                        usize::from(!input.audio.is_empty())
                    } else {
                        input.audio.len()
                    },
            "media encoder call counts differ from the requested modalities"
        );
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    fn gemma_media_features_trace(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        self.prepare_multimodal(input, None)?;
        let images = self.images.as_ref().context("media features missing")?;
        let values = self.device.stream.clone_dtoh(&images.features)?;
        let width = self.model_spec.hidden as usize;
        trace.add(
            "media_features".into(),
            vec![values.len() / width, width],
            media_feature_values(&values, self.device.info.arch.fp16_stored_half()),
        )
    }

    #[cfg(test)]
    pub(crate) fn gemma_encoder_calls(&self) -> Result<(usize, usize)> {
        let q = self.qwen.as_ref().context("Gemma runtime missing")?;
        Ok((q.vision_encode_calls, q.audio_encode_calls))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_decode_trace(
        &mut self,
        token: u32,
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        self.set_token(token)?;
        self.run_decode_step(Some(Target {
            trace,
            prefix: "",
            skip: 0,
        }))?;
        self.position += 1;
        self.pending_token = Some(self.token()?);
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_rope_table(&self, full: bool, positions: &[usize]) -> Result<Vec<bf16>> {
        self.qwen
            .as_ref()
            .context("Gemma 4 runtime missing")?
            .gemma_rope_table(&self.device.stream, full, positions, self.capacity)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_position(&self) -> Result<(usize, i32)> {
        Ok((
            self.position,
            self.device.stream.clone_dtoh(&self.work.position)?[0],
        ))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_hidden_state(&self) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let h = self.model_spec.hidden as usize;
        Ok((
            self.device.stream.clone_dtoh(&self.work.x.slice(..h))?,
            self.device.stream.clone_dtoh(&self.work.n.slice(..h))?,
        ))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_exit_probe(
        &mut self,
        x: &[bf16],
        branch: &[bf16],
    ) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let hidden = self.model_spec.hidden as usize;
        ensure!(
            self.model_spec.per_layer_input.is_none()
                && !x.is_empty()
                && x.len() == branch.len()
                && x.len().is_multiple_of(hidden),
            "invalid no-PLE layer-exit probe"
        );
        let rows = x.len() / hidden;
        self.device
            .stream
            .memcpy_htod(x, &mut self.work.x.slice_mut(..x.len()))?;
        self.device
            .stream
            .memcpy_htod(branch, &mut self.work.out.slice_mut(..branch.len()))?;
        self.run_operator(
            crate::backend::Operator::NextNorm,
            0,
            crate::backend::Step {
                rows,
                input: crate::backend::Input::Ids,
                head: Head::None,
                mask: crate::backend::Mask::Causal,
            },
            &mut None,
        )?;
        Ok((
            self.device
                .stream
                .clone_dtoh(&self.work.x.slice(..x.len()))?,
            self.device
                .stream
                .clone_dtoh(&self.work.n.slice(..x.len()))?,
        ))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_all_logits(&self, row: usize) -> Result<Vec<bf16>> {
        self.qwen
            .as_ref()
            .context("Gemma 4 runtime missing")?
            .gemma_logits(&self.device.stream, row, self.model_spec.vocab as usize)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_linear_plan_receipt(&self) -> Result<serde_json::Value> {
        self.blas.bound_plan_receipt()
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_workspace(&self, rows: usize, capacity: usize) -> Result<usize> {
        qwen::Runtime::workspace(
            &self.model_spec,
            rows,
            capacity,
            crate::gdn_plan::GdnPolicy::P2,
            1,
            Some(&self.device.stream),
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_scratch_len(&self) -> usize {
        self.qwen
            .as_ref()
            .map_or(0, |runtime| runtime.scratch.len())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_layers_probe(
        &mut self,
        ids: &[u32],
        input: &[bf16],
        layers: usize,
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        let width = self.model_spec.hidden as usize;
        ensure!(
            !ids.is_empty()
                && input.len() == ids.len() * width
                && layers > 0
                && layers <= self.config.num_hidden_layers
                && self.position + ids.len() <= self.capacity,
            "Gemma layer probe extent"
        );
        let token = self.position != 0;
        if token {
            ensure!(ids.len() == 1, "cached layer probe requires one token");
            self.set_token(ids[0])?;
            self.ensure_decode()?;
        } else {
            self.device
                .stream
                .memcpy_htod(ids, &mut self.work.ids.slice_mut(..ids.len()))?;
        }
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        self.state.set_sequence(
            &self.device.stream,
            self.position as u32,
            u32::try_from(ids.len())?,
            self.workspace_rows as u32,
        )?;
        let step = crate::backend::Step {
            rows: ids.len(),
            input: if token {
                crate::backend::Input::Token
            } else {
                crate::backend::Input::Ids
            },
            head: Head::None,
            mask: crate::backend::Mask::Causal,
        };
        let prefix = if trace.all_layers { "" } else { "layer_rule_a" };
        let boundaries_only = trace.all_layers;
        let mut target = Some(Target {
            trace,
            prefix,
            skip: 0,
        });
        if boundaries_only {
            self.run_operator(crate::backend::Operator::Embed, 0, step, &mut None)?;
            trace_value(
                &mut target,
                &self.device.stream,
                "embed",
                &self.work.x,
                ids.len(),
                width,
            )?;
        } else {
            self.run_operator(crate::backend::Operator::Embed, 0, step, &mut target)?;
        }
        self.device
            .stream
            .memcpy_htod(input, &mut self.work.x.slice_mut(..input.len()))?;
        for layer in 0..layers {
            if boundaries_only {
                self.run_layer(layer, step, &mut None)?;
                trace_value(
                    &mut target,
                    &self.device.stream,
                    &layer.to_string(),
                    &self.work.x,
                    ids.len(),
                    width,
                )?;
            } else {
                self.run_layer(layer, step, &mut target)?;
            }
        }
        self.position += ids.len();
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        if self.position < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                1,
                self.workspace_rows as u32,
            )?;
        }
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_media_prefix_probe(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
        fixed: &[bf16],
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        ensure!(
            self.config.num_hidden_layers == 6,
            "media prefix depth differs"
        );
        trace.set_device(&self.device.info.name)?;
        self.gemma_media_features_trace(input, trace)?;
        let identities: Vec<_> = input
            .input_ids
            .iter()
            .zip(input.modality_ids)
            .map(|(id, modality)| if matches!(modality, 1 | 3) { 0 } else { *id })
            .collect();
        self.gemma_layers_probe(&identities, fixed, 6, trace)?;
        ensure!(
            self.gemma_encoder_calls()? == (1, 0),
            "prefix media call count differs"
        );
        Ok(())
    }
}
