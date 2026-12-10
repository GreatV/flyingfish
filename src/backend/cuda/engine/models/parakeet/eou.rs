use super::*;

impl ParakeetEncoder {
    pub fn eou_stream(&self) -> Result<EouStream> {
        let conformer = &self.conformer;
        ensure!(
            conformer.chunk_size == 2
                && conformer.left_chunks == 35
                && conformer.layers == 17
                && conformer.hidden == 512
                && conformer.heads == 8
                && conformer.conv_kernel == 9
                && conformer.depthwise_left == 8
                && !conformer.conv_batch_norm
                && !conformer.convolution_bias
                && self.blocks.len() == 17,
            "EOU streaming session requires the published EOU encoder"
        );
        // Two history generations and two pending two-row updates per layer.
        let width = conformer.hidden as usize;
        let history_rows = (conformer.left_chunks * conformer.chunk_size) as usize;
        let cache_words = self.blocks.len()
            * (2 * (history_rows + conformer.depthwise_left as usize) + 4)
            * width;
        // Two full pre-stride [25, 128, 256] feature planes bound transient step scratch.
        let scratch_words = 2 * 25 * 128 * 256;
        let key_rows = history_rows + conformer.chunk_size as usize;
        self.prepare_position_slots(
            &[key_rows as u32],
            (cache_words + scratch_words) * size_of::<f32>() + key_rows,
        )?;
        let mut hidden_rows = Vec::with_capacity(17);
        let mut depthwise = Vec::with_capacity(17);
        for _ in 0..17 {
            hidden_rows.push(self.stream.alloc_zeros(0)?);
            depthwise.push(self.stream.alloc_zeros(8 * 512)?);
        }
        Ok(EouStream {
            hidden_rows,
            depthwise,
            cache_len: 0,
            mask: self.stream.clone_htod(&vec![1u8; 72])?,
        })
    }

    /// One streaming step: `window` is the mel window (9 frames at a fresh
    /// session start, 25 frames afterwards = 9 lookback + 16 chunk frames; a
    /// post-<EOU> step keeps the steady-state window), returning the two
    /// query rows of this step.
    fn eou_layer_step(
        &self,
        index: usize,
        input: &CudaSlice<f32>,
        session: &EouStream,
        positions: &PositionRows<'_>,
        valid: usize,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>, CudaSlice<f32>)> {
        let block = self.blocks.get(index).context("EOU layer outside range")?;
        let rows = 2u32;
        let width = self.conformer.hidden as usize;
        ensure!(
            input.len() == rows as usize * width,
            "EOU streaming layer input"
        );
        let feed_forward =
            |hidden: &mut CudaSlice<f32>, ff: &FeedForward, scale: f32| -> Result<()> {
                let normalized = self.normalize(hidden, rows, &ff.norm)?;
                let expanded = self.linear(&normalized, rows, &ff.up)?;
                let activated = self.activate(&expanded, rows, width as u32 * 4, 1)?;
                let delta = self.linear(&activated, rows, &ff.down)?;
                self.residual(hidden, &delta, scale)
            };
        let mut hidden = input.try_clone()?;
        feed_forward(&mut hidden, &block.ff1, 0.5)?;
        let attention_input = self.normalize(&hidden, rows, &block.attention_norm)?;
        let cached = session.cache_len;
        let key_rows = (cached + rows as usize) as u32;
        let relative = positions.for_layer(self, index, key_rows)?;
        let mut keys_input = self.stream.alloc_zeros(key_rows as usize * width)?;
        self.copy_device(
            &session.hidden_rows[index],
            0,
            &mut keys_input,
            0,
            cached * width,
        )?;
        self.copy_device(
            &attention_input,
            0,
            &mut keys_input,
            cached * width,
            rows as usize * width,
        )?;
        let q_full = self.linear(&keys_input, key_rows, &block.attention.q)?;
        let k = self.linear(&keys_input, key_rows, &block.attention.k)?;
        let v = self.linear(&keys_input, key_rows, &block.attention.v)?;
        let core = self.stream.alloc_zeros(rows as usize * width)?;
        let valid_keys = cached as u32 + valid as u32;
        self.attend(AttentionLaunch {
            q: q_full.slice(cached * width..),
            k: &k,
            v: &v,
            relative: &relative,
            bias_u: &block.attention.bias_u,
            bias_v: &block.attention.bias_v,
            mask: &session.mask,
            output: &core,
            rows,
            key_rows,
            query_offset: cached as i64,
            kv_offset: 0,
            right_chunks: 1,
            valid_keys,
            lanes: 1,
            left_slide: 0,
        })?;
        let delta = self.linear(&core, rows, &block.attention.o)?;
        self.residual(&mut hidden, &delta, 1.0)?;
        let conv_normalized = self.normalize(&hidden, rows, &block.convolution.norm)?;
        let expanded = self.linear(&conv_normalized, rows, &block.convolution.pointwise1)?;
        let mut activated = self.activate(&expanded, rows, self.conformer.hidden, 2)?;
        if valid < rows as usize {
            let mut zeros = self.stream.alloc_zeros(rows as usize * width)?;
            self.copy_device(&activated, 0, &mut zeros, 0, valid * width)?;
            activated = zeros;
        }
        let launch_rows = if cached == 0 { rows } else { 8 + rows };
        let convolved = self.stream.alloc_zeros(launch_rows as usize * width)?;
        if launch_rows == 8 + rows {
            let mut joined = self.stream.alloc_zeros(launch_rows as usize * width)?;
            self.copy_device(&session.depthwise[index], 0, &mut joined, 0, 8 * width)?;
            self.copy_device(&activated, 0, &mut joined, 8 * width, rows as usize * width)?;
            self.launch_depthwise(
                &joined,
                &block.convolution.depthwise,
                &session.mask,
                &convolved,
                launch_rows,
                1,
            )?;
        } else {
            self.launch_depthwise(
                &activated,
                &block.convolution.depthwise,
                &session.mask,
                &convolved,
                launch_rows,
                1,
            )?;
        }
        let kept = if launch_rows == 8 + rows {
            let mut rows_kept = self.stream.alloc_zeros(rows as usize * width)?;
            self.copy_device(
                &convolved,
                8 * width,
                &mut rows_kept,
                0,
                rows as usize * width,
            )?;
            rows_kept
        } else {
            convolved
        };
        let normalized = self.normalize_pair(
            &kept,
            rows,
            &block.convolution.conv_weight,
            &block.convolution.conv_bias,
        )?;
        let conv_activated = self.activate(&normalized, rows, self.conformer.hidden, 1)?;
        let delta = self.linear(&conv_activated, rows, &block.convolution.pointwise2)?;
        self.residual(&mut hidden, &delta, 1.0)?;
        feed_forward(&mut hidden, &block.ff2, 0.5)?;
        let output = self.normalize(&hidden, rows, &block.output_norm)?;
        Ok((output, attention_input, activated))
    }

    /// Runs one streaming step over the mel window; the returned rows are the
    /// two query rows `[2, hidden]` (the second is the new row).
    pub fn eou_encode_step(
        &self,
        session: &mut EouStream,
        window: &[f32],
        valid: usize,
    ) -> Result<EouStep> {
        let hidden = self.eou_encode_step_device(session, window, valid)?;
        Ok(EouStep {
            rows: self.stream.clone_dtoh(&hidden)?,
        })
    }

    pub(crate) fn eou_encode_step_device(
        &self,
        session: &mut EouStream,
        window: &[f32],
        valid: usize,
    ) -> Result<CudaSlice<f32>> {
        let width = self.conformer.hidden as usize;
        ensure!(
            window.len() == 9 * 128 || window.len() == 25 * 128,
            "EOU streaming window frames {}",
            window.len() / 128
        );
        ensure!(
            valid > 0 || session.cache_len > 0,
            "EOU streaming step has no valid rows and no cache"
        );
        ensure!(
            window.iter().all(|value| value.is_finite()),
            "EOU streaming window is non-finite"
        );
        let frames = window.len() / 128;
        let subsampled = self.subsample_device(window, frames)?;
        let raw_rows = subsampled.hidden.len() / width;
        let drop = (frames - 9) / 8;
        ensure!(
            raw_rows == drop + 2,
            "EOU streaming pre-encode rows {raw_rows} with drop {drop}"
        );
        let mut query = self.stream.alloc_zeros(2 * width)?;
        self.copy_device(&subsampled.hidden, drop * width, &mut query, 0, 2 * width)?;
        let key_rows = session.cache_len + 2;
        let positions = self.position_rows(key_rows as u32, || {
            Ok(Cow::Owned(
                self.stream
                    .clone_htod(&relative_positions(key_rows, width)?)?,
            ))
        })?;
        let mut hidden = query;
        let mut next_attention_rows = Vec::with_capacity(17);
        let mut next_conv_rows = Vec::with_capacity(17);
        for index in 0..self.blocks.len() {
            let (output, attention_input, conv_input) =
                self.eou_layer_step(index, &hidden, session, &positions, valid)?;
            hidden = output;
            next_attention_rows.push(attention_input);
            next_conv_rows.push(conv_input);
        }
        let keep = (session.cache_len + 1).min(70);
        for index in 0..self.blocks.len() {
            // The retained prefix and the new final row cover the allocation.
            let mut cache = unsafe { self.stream.alloc(keep * width)? };
            let combined = session.cache_len + 1;
            let skip = combined - keep;
            self.copy_device(
                &session.hidden_rows[index],
                skip * width,
                &mut cache,
                0,
                (keep - 1) * width,
            )?;
            self.copy_device(
                &next_attention_rows[index],
                0,
                &mut cache,
                (keep - 1) * width,
                width,
            )?;
            session.hidden_rows[index] = cache;
            let mut depthwise = if session.cache_len == 0 {
                self.stream.alloc_zeros(8 * width)?
            } else {
                // Seven retained rows and the new final row cover the warm cache.
                let mut history = unsafe { self.stream.alloc(8 * width)? };
                self.copy_device(&session.depthwise[index], width, &mut history, 0, 7 * width)?;
                history
            };
            self.copy_device(&next_conv_rows[index], 0, &mut depthwise, 7 * width, width)?;
            session.depthwise[index] = depthwise;
        }
        session.cache_len = keep;
        Ok(hidden)
    }

    /// Resets the streaming session after an <EOU>: both caches restart; the
    /// window cadence continues from the stream position.
    pub fn eou_stream_reset(&self, session: &mut EouStream) -> Result<()> {
        let width = self.conformer.hidden as usize;
        for index in 0..session.hidden_rows.len() {
            session.hidden_rows[index] = self.stream.alloc_zeros(0)?;
            session.depthwise[index] = self.stream.alloc_zeros(8 * width)?;
        }
        session.cache_len = 0;
        Ok(())
    }
}
